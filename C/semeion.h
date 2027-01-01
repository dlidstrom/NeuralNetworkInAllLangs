/*
Licensed under the MIT License.
*/

#if !defined(SEMEION_H)
#define SEMEION_H

#include "neural.h"

// Learns to recognize the Semeion handwritten digits. The arguments are
// <file> <hidden neurons> <epochs> <learning rate>. Returns the exit status.
int semeion_main(int argc, char **argv, RandFcn rand);

#endif
