; Licensed under the MIT License.
;
; Layout of a network. The counts are 32-bit. Every array holds doubles
; and is provided by the caller, sized as noted.
NET_N_INPUTS        equ 0
NET_N_HIDDEN        equ 4
NET_N_OUTPUTS       equ 8
NET_WEIGHTS_HIDDEN  equ 16      ; n_inputs * n_hidden, row by row
NET_BIASES_HIDDEN   equ 24      ; n_hidden
NET_WEIGHTS_OUTPUT  equ 32      ; n_hidden * n_outputs, row by row
NET_BIASES_OUTPUT   equ 40      ; n_outputs
NET_HIDDEN          equ 48      ; n_hidden
NET_OUTPUT          equ 56      ; n_outputs
NET_GRAD_HIDDEN     equ 64      ; n_hidden
NET_GRAD_OUTPUT     equ 72      ; n_outputs
NET_SIZE            equ 80
