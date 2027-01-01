/*
Licensed under the MIT License.
*/

// Recognizes the Semeion handwritten digits.
// Usage: cmain --semeion <file> <hidden neurons> <epochs> <learning rate>

#include "semeion.h"
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N_INPUTS 256
#define N_OUTPUTS 10
#define ITEM_SIZE (N_INPUTS + N_OUTPUTS)
// Keeps the sizes network_init multiplies well inside uint32_t.
#define MAX_HIDDEN 1000

// Each item is 256 pixels followed by 10 outputs, one for each digit.
typedef struct Data {
  double *items;
  size_t *order;
  size_t count;
} Data;

static const double *item(const Data *data, size_t i) {
  return data->items + data->order[i] * ITEM_SIZE;
}

// Parses all of text as a count, or returns 0.
static int parse_count(const char *text, uint32_t *value) {
  char *end;
  unsigned long parsed;
  if (text[0] < '0' || text[0] > '9') {
    return 0;
  }

  errno = 0;
  parsed = strtoul(text, &end, 10);
  if (errno != 0 || *end != '\0' || parsed > UINT32_MAX) {
    return 0;
  }

  *value = (uint32_t)parsed;
  return 1;
}

// Parses all of text as a number, or returns 0.
static int parse_number(const char *text, double *value) {
  char *end;
  errno = 0;
  *value = strtod(text, &end);
  return errno == 0 && end != text && *end == '\0';
}

// Reads one item per line, skipping empty lines. Returns 0 after printing
// what is wrong.
static int read_data(const char *path, Data *data) {
  FILE *file = fopen(path, "r");
  char *line = NULL;
  size_t line_size = 0;
  size_t capacity = 0;
  size_t line_number = 0;
  int ok = 1;

  data->items = NULL;
  data->order = NULL;
  data->count = 0;
  if (file == NULL) {
    fprintf(stderr, "Cannot read %s: %s\n", path, strerror(errno));
    return 0;
  }

  while (ok && getline(&line, &line_size, file) != -1) {
    double numbers[ITEM_SIZE];
    size_t found = 0;
    char *p = line;
    line_number++;
    for (;;) {
      char *end;
      double value;
      while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') {
        p++;
      }

      if (*p == '\0') {
        break;
      }

      value = strtod(p, &end);
      if (end == p) {
        fprintf(stderr, "%s, line %zu: not a number\n", path, line_number);
        ok = 0;
        break;
      }

      if (found < ITEM_SIZE) {
        numbers[found] = value;
      }

      found++;
      p = end;
    }

    if (!ok || found == 0) {
      continue;
    }

    if (found != ITEM_SIZE) {
      fprintf(stderr, "%s, line %zu: expected %d numbers, found %zu\n", path,
              line_number, ITEM_SIZE, found);
      ok = 0;
      break;
    }

    if (data->count == capacity) {
      double *items;
      capacity = capacity == 0 ? 2048 : capacity * 2;
      items = realloc(data->items, capacity * ITEM_SIZE * sizeof(*items));
      if (items == NULL) {
        fprintf(stderr, "Out of memory\n");
        ok = 0;
        break;
      }

      data->items = items;
    }

    memcpy(data->items + data->count * ITEM_SIZE, numbers, sizeof(numbers));
    data->count++;
  }

  if (ok && ferror(file)) {
    fprintf(stderr, "Cannot read %s: %s\n", path, strerror(errno));
    ok = 0;
  }

  if (ok && data->count == 0) {
    fprintf(stderr, "%s has no data\n", path);
    ok = 0;
  }

  if (ok) {
    data->order = malloc(data->count * sizeof(*data->order));
    if (data->order == NULL) {
      fprintf(stderr, "Out of memory\n");
      ok = 0;
    } else {
      for (size_t i = 0; i < data->count; i++) {
        data->order[i] = i;
      }
    }
  }

  free(line);
  fclose(file);
  return ok;
}

// The same shuffle as the other implementations, so they learn the same
// weights.
static void shuffle(Data *data, RandFcn rand) {
  for (size_t i = 0; i < data->count; i++) {
    size_t j = (size_t)(rand() * (double)data->count);
    size_t swap = data->order[i];
    data->order[i] = data->order[j];
    data->order[j] = swap;
  }
}

// The index of the largest output, taking the last one on a tie.
static size_t max_output(const double *output) {
  size_t best = 0;
  for (size_t i = 1; i < N_OUTPUTS; i++) {
    if (output[i] >= output[best]) {
      best = i;
    }
  }

  return best;
}

static void print_accuracy(Network *network, const Data *data) {
  size_t correct = 0;
  double confidence = 0.0;
  for (size_t i = 0; i < data->count; i++) {
    const double *input = item(data, i);
    size_t digit;
    network_predict(network, input);
    digit = max_output(network->output);
    confidence += network->output[digit];
    if (digit == max_output(input + N_INPUTS)) {
      correct++;
    }
  }

  printf("accuracy: %.3f %% (%zu/%zu), avg confidence: %.3f %%\n",
         (double)correct / (double)data->count * 100.0, correct, data->count,
         confidence / (double)data->count * 100.0);
}

int semeion_main(int argc, char **argv, RandFcn rand) {
  uint32_t n_hidden;
  uint32_t epochs;
  double lr;
  Data data;
  Network network = {0};
  Trainer trainer = {0};
  const double *shown;
  size_t best;

  if (argc != 4) {
    fprintf(stderr, "Usage: cmain --semeion <file> <hidden neurons> <epochs> "
                    "<learning rate>\n");
    return 1;
  }

  if (!parse_count(argv[1], &n_hidden)) {
    fprintf(stderr, "Invalid hidden neurons: %s\n", argv[1]);
    return 1;
  }

  if (n_hidden < 1 || n_hidden > MAX_HIDDEN) {
    fprintf(stderr, "Hidden neurons must be 1 to %d\n", MAX_HIDDEN);
    return 1;
  }

  if (!parse_count(argv[2], &epochs)) {
    fprintf(stderr, "Invalid epochs: %s\n", argv[2]);
    return 1;
  }

  if (!parse_number(argv[3], &lr)) {
    fprintf(stderr, "Invalid learning rate: %s\n", argv[3]);
    return 1;
  }

  if (!read_data(argv[0], &data)) {
    free(data.items);
    return 1;
  }

  network_init(&network, N_INPUTS, n_hidden, N_OUTPUTS, rand);
  trainer_init(&trainer, &network);
  for (uint32_t epoch = 0; epoch < epochs; epoch++) {
    shuffle(&data, rand);
    for (size_t i = 0; i < data.count; i++) {
      const double *input = item(&data, i);
      trainer_train(&trainer, &network, input, input + N_INPUTS, lr);
    }

    print_accuracy(&network, &data);
  }

  // predict an item
  shown = item(&data, data.count > 10 ? 10 : data.count - 1);
  for (size_t i = 0; i < N_INPUTS; i++) {
    putchar(shown[i] >= 0.5 ? '*' : ' ');
    if (i % 16 == 15) {
      putchar('\n');
    }
  }

  network_predict(&network, shown);
  best = max_output(network.output);
  printf("Prediction (output from network for the above input):\n");
  for (size_t i = 0; i < N_OUTPUTS; i++) {
    printf("%zu: %6.3f %%%s\n", i, network.output[i] * 100.0,
           i == best ? " <-- best prediction" : "");
  }

  trainer_free(&trainer);
  network_free(&network);
  free(data.items);
  free(data.order);
  return 0;
}
