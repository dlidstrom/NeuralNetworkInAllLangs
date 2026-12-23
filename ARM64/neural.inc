// Licensed under the MIT License.
//
// Layout of a network. The counts are 32-bit. Every array holds doubles
// and is provided by the caller, sized as noted.
        .equ    NET_N_INPUTS, 0
        .equ    NET_N_HIDDEN, 4
        .equ    NET_N_OUTPUTS, 8
        .equ    NET_WEIGHTS_HIDDEN, 16  // n_inputs * n_hidden, row by row
        .equ    NET_BIASES_HIDDEN, 24   // n_hidden
        .equ    NET_WEIGHTS_OUTPUT, 32  // n_hidden * n_outputs, row by row
        .equ    NET_BIASES_OUTPUT, 40   // n_outputs
        .equ    NET_HIDDEN, 48          // n_hidden
        .equ    NET_OUTPUT, 56          // n_outputs
        .equ    NET_GRAD_HIDDEN, 64     // n_hidden
        .equ    NET_GRAD_OUTPUT, 72     // n_outputs
        .equ    NET_SIZE, 80
