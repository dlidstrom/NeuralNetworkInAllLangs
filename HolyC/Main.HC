// Licensed under the MIT License.
//
// Teaches a network XOR, XNOR, OR, AND, NOR and NAND.

#include "Neural.HC"

#define ITERS 4000

F64 inputs[8] = {
  0.0, 0.0,
  0.0, 1.0,
  1.0, 0.0,
  1.0, 1.0
};

// XOR XNOR OR AND NOR NAND
F64 outputs[24] = {
  0.0, 1.0, 0.0, 0.0, 1.0, 1.0,
  1.0, 0.0, 1.0, 0.0, 0.0, 1.0,
  1.0, 0.0, 1.0, 0.0, 0.0, 1.0,
  0.0, 1.0, 1.0, 1.0, 0.0, 0.0
};

// Prints count values, each like " %9.6f", then a newline.
U0 PrintRow(F64 *values, I64 count)
{
  I64 i;
  for (i = 0; i < count; i++) {
    " ";
    PrintFixed(values[i], 9, 6);
  }
  "\n";
}

I32 Main()
{
  Network n;
  I64 i, j, k;
  NetworkInit(&n, 2, 2, 6);
  for (i = 0; i < ITERS; i++) {
    k = i % 4;
    NetworkTrain(&n, &inputs[k * 2], &outputs[k * 6], 1.0);
  }

  "Result after %d iterations\n", ITERS;
  "        XOR  XNOR    OR   AND   NOR  NAND\n";
  for (k = 0; k < 4; k++) {
    NetworkPredict(&n, &inputs[k * 2]);
    PrintFixed(inputs[k * 2], 0, 0);
    ",";
    PrintFixed(inputs[k * 2 + 1], 0, 0);
    " =";
    for (j = 0; j < 6; j++) {
      " ";
      PrintFixed(n.output[j], 0, 3);
    }
    "\n";
  }

  "weights hidden:\n";
  PrintRow(n.weights_hidden, 2);
  PrintRow(&n.weights_hidden[2], 2);
  "biases hidden:\n";
  PrintRow(n.biases_hidden, 2);
  "weights output:\n";
  PrintRow(n.weights_output, 6);
  PrintRow(&n.weights_output[6], 6);
  "biases output:\n";
  PrintRow(n.biases_output, 6);
  return 0;
}
