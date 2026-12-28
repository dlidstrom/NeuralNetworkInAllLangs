// Licensed under the MIT License.
//
// Learns to recognize the Semeion handwritten digits.
// Usage: digits <file> <hidden neurons> <epochs> <learning rate>

#include "Neural.HC"

#define N_INPUTS 256
#define N_OUTPUTS 10
#define ITEM_SIZE (N_INPUTS + N_OUTPUTS)
#define MAX_HIDDEN 1000

U8 *usage = "Usage: digits <file> <hidden neurons> <epochs> <learning rate>";
U8 *bad_data = "The file does not look like Semeion data";

F64 *items;                     // each item is the inputs, then the targets
I64 *order;                     // the item numbers, shuffled
I64 n_items;

I32 Fail(U8 *message)
{
  "%s\n", message;
  return 1;
}

// Returns the number that makes up all of text, or clears *ok.
F64 ParseArgument(U8 *text, Bool *ok)
{
  U8 *end;
  F64 value = strtod(text, &end);
  if (end == text || *end != '\0')
    *ok = FALSE;
  return value;
}

Bool IsSpace(U8 c)
{
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

// Reads the items: 256 pixels and 10 targets each, separated by spaces or
// line breaks. Returns an error message, or NULL.
U8 *ReadItems(U8 *path)
{
  I64 size, lines = 1, values = 0, i;
  U8 *data = FileRead(path, &size), *p, *end;
  if (!data)
    return "Cannot read the file";
  for (i = 0; i < size; i++)
    if (data[i] == '\n')
      lines++;
  items = MAlloc(lines * ITEM_SIZE * sizeof(F64));
  n_items = 0;
  p = data;
  while (TRUE) {
    while (IsSpace(*p))
      p++;
    if (*p == '\0')
      break;
    if (n_items == lines)
      return bad_data;
    items[n_items * ITEM_SIZE + values] = strtod(p, &end);
    if (end == p)
      return bad_data;
    p = end;
    if (++values == ITEM_SIZE) {
      values = 0;
      n_items++;
    }
  }
  Free(data);
  if (values != 0 || n_items == 0)
    return bad_data;
  order = MAlloc(n_items * sizeof(I64));
  for (i = 0; i < n_items; i++)
    order[i] = i;
  return NULL;
}

F64 *Item(I64 i)
{
  return &items[order[i] * ITEM_SIZE];
}

// Shuffles the item order, as the other implementations do.
U0 Shuffle()
{
  I64 i, j, swap;
  for (i = 0; i < n_items; i++) {
    j = (SimpleRand() * n_items(F64))(I64);
    swap = order[i];
    order[i] = order[j];
    order[j] = swap;
  }
}

// The index of the largest value, the last one on a tie.
I64 Argmax(F64 *values)
{
  I64 best = 0, i;
  for (i = 1; i < N_OUTPUTS; i++)
    if (values[i] >= values[best])
      best = i;
  return best;
}

U0 ReportAccuracy(Network *n)
{
  I64 i, correct = 0, predicted;
  F64 confidence = 0.0, *item;
  for (i = 0; i < n_items; i++) {
    item = Item(i);
    NetworkPredict(n, item);
    predicted = Argmax(n->output);
    confidence += n->output[predicted];
    if (predicted == Argmax(&item[N_INPUTS]))
      correct++;
  }
  "accuracy: ";
  PrintFixed(correct(F64) / n_items(F64) * 100.0, 0, 3);
  " %% (%d/%d), avg confidence: ", correct, n_items;
  PrintFixed(confidence / n_items(F64) * 100.0, 0, 3);
  " %%\n";
}

I32 Main(I32 argc, U8 **argv)
{
  Network n;
  Bool ok = TRUE;
  I64 hidden, epochs, i, j, best;
  F64 hidden_arg, epochs_arg, rate, *item;
  U8 *error;
  if (argc != 5)
    return Fail(usage);
  hidden_arg = ParseArgument(argv[2], &ok);
  epochs_arg = ParseArgument(argv[3], &ok);
  rate = ParseArgument(argv[4], &ok);
  if (!ok || epochs_arg < 0.0 || epochs_arg > 1000000.0)
    return Fail(usage);
  if (hidden_arg < 1.0 || hidden_arg > MAX_HIDDEN)
    return Fail("Hidden neurons must be 1 to 1000");
  hidden = hidden_arg(I64);
  epochs = epochs_arg(I64);
  error = ReadItems(argv[1]);
  if (error)
    return Fail(error);

  NetworkInit(&n, N_INPUTS, hidden, N_OUTPUTS);
  for (i = 0; i < epochs; i++) {
    Shuffle;
    for (j = 0; j < n_items; j++) {
      item = Item(j);
      NetworkTrain(&n, item, &item[N_INPUTS], rate);
    }
    ReportAccuracy(&n);
  }

  // Show one digit, and what the network makes of it.
  if (n_items > 10)
    item = Item(10);
  else
    item = Item(n_items - 1);
  for (i = 0; i < N_INPUTS; i++) {
    if (item[i] < 0.5)
      " ";
    else
      "*";
    if (i % 16 == 15)
      "\n";
  }
  NetworkPredict(&n, item);
  best = Argmax(n.output);
  "Prediction (output from network for the above input):\n";
  for (i = 0; i < N_OUTPUTS; i++) {
    "%d: ", i;
    PrintFixed(n.output[i] * 100.0, 6, 3);
    " %%";
    if (i == best)
      " <-- best prediction";
    "\n";
  }
  return 0;
}
