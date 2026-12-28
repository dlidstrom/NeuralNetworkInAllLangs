// Licensed under the MIT License.
//
// Teaches a network XOR, XNOR, OR, AND, NOR and NAND.

        .include "common.inc"
        .include "neural.inc"
        .include "io.inc"
        .global _start

        .equ    ITERS, 4000

        .data
        .balign 8
network:
        .word   2, 2, 6, 0
        .quad   weights_hidden, biases_hidden, weights_output, biases_output
        .quad   hidden, output, grad_hidden, grad_output

        .section .rodata
        .balign 8
inputs:
        .double 0.0, 0.0
        .double 0.0, 1.0
        .double 1.0, 0.0
        .double 1.0, 1.0
outputs:                        // XOR XNOR OR AND NOR NAND
        .double 0.0, 1.0, 0.0, 0.0, 1.0, 1.0
        .double 1.0, 0.0, 1.0, 0.0, 0.0, 1.0
        .double 1.0, 0.0, 1.0, 0.0, 0.0, 1.0
        .double 0.0, 1.0, 1.0, 1.0, 0.0, 0.0

        .bss
        .balign 8
weights_hidden: .skip   2 * 2 * 8
biases_hidden:  .skip   2 * 8
weights_output: .skip   2 * 6 * 8
biases_output:  .skip   6 * 8
hidden:         .skip   2 * 8
output:         .skip   6 * 8
grad_hidden:    .skip   2 * 8
grad_output:    .skip   6 * 8

        .text
_start:
        ADDR    x0, network
        ADDR    x1, simple_rand
        bl      network_init

        mov     w19, 0
        mov     w21, 48                 // bytes of outputs per case
.Ltrain:
        and     w20, w19, 3
        ADDR    x1, inputs
        add     x1, x1, x20, lsl 4
        ADDR    x2, outputs
        umaddl  x2, w20, w21, x2
        ADDR    x0, network
        fmov    d0, 1.0
        bl      network_train
        add     w19, w19, 1
        cmp     w19, ITERS
        b.lo    .Ltrain

        PRINT   "Result after "
        mov     x0, ITERS
        bl      print_uint
        PRINT   " iterations\n        XOR  XNOR    OR   AND   NOR  NAND\n"
        mov     w19, 0
.Lcase:
        ADDR    x20, inputs
        add     x20, x20, x19, lsl 4
        ADDR    x0, network
        mov     x1, x20
        bl      network_predict
        ldr     d0, [x20]
        mov     w0, 0
        mov     w1, 0
        bl      print_fixed
        PRINT   ","
        ldr     d0, [x20, 8]
        mov     w0, 0
        mov     w1, 0
        bl      print_fixed
        PRINT   " ="
        mov     w21, 0
.Lcase_output:
        PRINT   " "
        ADDR    x9, output
        ldr     d0, [x9, x21, lsl 3]
        mov     w0, 0
        mov     w1, 3
        bl      print_fixed
        add     w21, w21, 1
        cmp     w21, 6
        b.lo    .Lcase_output
        PRINT   "\n"
        add     w19, w19, 1
        cmp     w19, 4
        b.lo    .Lcase

        PRINT   "weights hidden:\n"
        ADDR    x0, weights_hidden
        mov     w1, 2
        bl      print_row
        ADDR    x0, weights_hidden + 2 * 8
        mov     w1, 2
        bl      print_row
        PRINT   "biases hidden:\n"
        ADDR    x0, biases_hidden
        mov     w1, 2
        bl      print_row
        PRINT   "weights output:\n"
        ADDR    x0, weights_output
        mov     w1, 6
        bl      print_row
        ADDR    x0, weights_output + 6 * 8
        mov     w1, 6
        bl      print_row
        PRINT   "biases output:\n"
        ADDR    x0, biases_output
        mov     w1, 6
        bl      print_row
        mov     w0, 0
        bl      exit

// Prints w1 doubles from x0, each like " %9.6f", then a newline.
print_row:
        stp     x29, x30, [sp, -32]!
        mov     x29, sp
        stp     x19, x20, [sp, 16]
        mov     x19, x0
        mov     w20, w1
.Lrow_next:
        cbz     w20, .Lrow_done
        PRINT   " "
        ldr     d0, [x19], 8
        mov     w0, 9
        mov     w1, 6
        bl      print_fixed
        sub     w20, w20, 1
        b       .Lrow_next
.Lrow_done:
        PRINT   "\n"
        ldp     x19, x20, [sp, 16]
        ldp     x29, x30, [sp], 32
        ret
