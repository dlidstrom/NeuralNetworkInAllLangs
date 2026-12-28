// Licensed under the MIT License.
//
// A fully connected network with one hidden layer and sigmoid activation,
// trained by stochastic gradient descent (backpropagation).

#include "Rand.HC"

class Network
{
  I64 n_inputs, n_hidden, n_outputs;
  F64 *weights_hidden;          // n_inputs * n_hidden, row by row
  F64 *biases_hidden;           // n_hidden
  F64 *weights_output;          // n_hidden * n_outputs, row by row
  F64 *biases_output;           // n_outputs
  F64 *hidden;                  // n_hidden
  F64 *output;                  // n_outputs
  F64 *grad_hidden;             // n_hidden
  F64 *grad_output;             // n_outputs
};

F64 Sigmoid(F64 f)
{
  return 1.0 / (1.0 + exp(-f));
}

F64 SigmoidPrim(F64 f)
{
  return f * (1.0 - f);
}

F64 *NewF64s(I64 count)
{
  return CAlloc(count * sizeof(F64));
}

// The weights start at rand() - 0.5 and the biases at zero.
U0 NetworkInit(Network *n, I64 n_inputs, I64 n_hidden, I64 n_outputs)
{
  I64 i;
  n->n_inputs = n_inputs;
  n->n_hidden = n_hidden;
  n->n_outputs = n_outputs;
  n->weights_hidden = NewF64s(n_inputs * n_hidden);
  n->biases_hidden = NewF64s(n_hidden);
  n->weights_output = NewF64s(n_hidden * n_outputs);
  n->biases_output = NewF64s(n_outputs);
  n->hidden = NewF64s(n_hidden);
  n->output = NewF64s(n_outputs);
  n->grad_hidden = NewF64s(n_hidden);
  n->grad_output = NewF64s(n_outputs);
  for (i = 0; i < n_inputs * n_hidden; i++)
    n->weights_hidden[i] = SimpleRand() - 0.5;
  for (i = 0; i < n_hidden * n_outputs; i++)
    n->weights_output[i] = SimpleRand() - 0.5;
}

U0 NetworkPredict(Network *n, F64 *input)
{
  I64 r, c;
  F64 sum;
  for (c = 0; c < n->n_hidden; c++) {
    sum = 0.0;
    for (r = 0; r < n->n_inputs; r++)
      sum += input[r] * n->weights_hidden[r * n->n_hidden + c];
    n->hidden[c] = Sigmoid(sum + n->biases_hidden[c]);
  }
  for (c = 0; c < n->n_outputs; c++) {
    sum = 0.0;
    for (r = 0; r < n->n_hidden; r++)
      sum += n->hidden[r] * n->weights_output[r * n->n_outputs + c];
    n->output[c] = Sigmoid(sum + n->biases_output[c]);
  }
}

U0 NetworkTrain(Network *n, F64 *input, F64 *target, F64 rate)
{
  I64 r, c;
  F64 sum;
  NetworkPredict(n, input);
  for (c = 0; c < n->n_outputs; c++)
    n->grad_output[c] =
      (n->output[c] - target[c]) * SigmoidPrim(n->output[c]);
  for (r = 0; r < n->n_hidden; r++) {
    sum = 0.0;
    for (c = 0; c < n->n_outputs; c++)
      sum += n->grad_output[c] * n->weights_output[r * n->n_outputs + c];
    n->grad_hidden[r] = sum * SigmoidPrim(n->hidden[r]);
  }
  for (r = 0; r < n->n_hidden; r++)
    for (c = 0; c < n->n_outputs; c++)
      n->weights_output[r * n->n_outputs + c] -=
        rate * n->grad_output[c] * n->hidden[r];
  for (r = 0; r < n->n_inputs; r++)
    for (c = 0; c < n->n_hidden; c++)
      n->weights_hidden[r * n->n_hidden + c] -=
        rate * n->grad_hidden[c] * input[r];
  for (c = 0; c < n->n_outputs; c++)
    n->biases_output[c] -= rate * n->grad_output[c];
  for (c = 0; c < n->n_hidden; c++)
    n->biases_hidden[c] -= rate * n->grad_hidden[c];
}

// Prints x like printf("%*.*f", width, decimals, x). The runtime's own
// formatter rounds some halves differently from C, so the digits are made
// here: scale, round to the nearest integer, then write it out.
U0 PrintFixed(F64 x, I64 width, I64 decimals)
{
  U8 text[64];
  I64 i, length = 0, digits;
  Bool negative = x < 0.0;
  F64 scale = 1.0;
  if (negative)
    x = -x;
  for (i = 0; i < decimals; i++)
    scale *= 10.0;
  digits = lrint(x * scale);
  for (i = 0; i < decimals; i++) {
    text[length++] = '0' + digits % 10;
    digits /= 10;
  }
  if (decimals > 0)
    text[length++] = '.';
  do {
    text[length++] = '0' + digits % 10;
    digits /= 10;
  } while (digits > 0);
  if (negative)
    text[length++] = '-';
  for (i = length; i < width; i++)
    " ";
  while (length > 0)
    "%c", text[--length];
}
