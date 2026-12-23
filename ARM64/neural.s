// Licensed under the MIT License.
//
// A fully connected network with one hidden layer and sigmoid activation.
// AArch64, standard procedure call convention, so these can be called
// from C.
//
//   network_init(network, rand)        rand returns a double in d0
//   network_predict(network, input)    the result is in the network's output
//   network_train(network, input, target, learning rate in d0)
//
// See neural.inc for the layout of a network.

        .include "common.inc"
        .include "neural.inc"

        .global network_init, network_predict, network_train

        .section .rodata
        .balign 8
exp_max:
        .double 709.0
exp_min:
        .double -708.0
inv_ln2:
        .quad   0x3FF71547652B82FE
ln2_hi:
        .quad   0x3FE62E42FEE00000
ln2_lo:
        .quad   0x3DEA39EF35793C76
exp_series:                     // Taylor series of e ** r, 1/13! down to 1/0!
        .quad   0x3DE6124613A86D09, 0x3E21EED8EFF8D898, 0x3E5AE64567F544E4
        .quad   0x3E927E4FB7789F5C, 0x3EC71DE3A556C734, 0x3EFA01A01A01A01A
        .quad   0x3F2A01A01A01A01A, 0x3F56C16C16C16C17, 0x3F81111111111111
        .quad   0x3FA5555555555555, 0x3FC5555555555555, 0x3FE0000000000000
        .quad   0x3FF0000000000000, 0x3FF0000000000000

        .text

// d0 = e ** d0, as 2 ** k * e ** r with |r| <= ln(2) / 2.
// Clobbers x9 to x12, d1 and d2.
exp:
        ADDR    x9, exp_max
        ldp     d1, d2, [x9]            // exp_max, exp_min
        fcmp    d0, d1
        b.gt    .Lexp_overflow
        fcmp    d0, d2
        b.lt    .Lexp_underflow
        ldp     d1, d2, [x9, inv_ln2 - exp_max]
        fmul    d1, d0, d1
        fcvtns  x10, d1                 // k, rounded to the nearest
        scvtf   d1, x10
        fmul    d2, d1, d2
        fsub    d0, d0, d2
        ldr     d2, [x9, ln2_lo - exp_max]
        fmul    d1, d1, d2
        fsub    d0, d0, d1              // r
        add     x11, x9, exp_series - exp_max
        ldr     d1, [x11], 8
        mov     w12, 13
.Lexp_series:
        ldr     d2, [x11], 8
        fmul    d1, d1, d0
        fadd    d1, d1, d2
        subs    w12, w12, 1
        b.ne    .Lexp_series
        add     x10, x10, 1023
        lsl     x10, x10, 52
        fmov    d0, x10                 // 2 ** k
        fmul    d0, d0, d1
        ret
.Lexp_overflow:
        mov     x10, 0x7FF0000000000000
        fmov    d0, x10                 // infinity
        ret
.Lexp_underflow:
        movi    d0, 0
        ret

// d0 = 1 / (1 + e ** -d0). Clobbers x9 to x12, d1 and d2.
sigmoid:
        stp     x29, x30, [sp, -16]!
        mov     x29, sp
        fneg    d0, d0
        bl      exp
        fmov    d1, 1.0
        fadd    d0, d0, d1
        fdiv    d0, d1, d0
        ldp     x29, x30, [sp], 16
        ret

// Fills w21 doubles at x22 with rand() - 0.5, where x20 is rand.
        .macro  RANDOMIZE
1:      cbz     w21, 2f
        blr     x20
        fmov    d1, 0.5
        fsub    d0, d0, d1
        str     d0, [x22], 8
        sub     w21, w21, 1
        b       1b
2:
        .endm

// Sets w10 doubles at x9 to zero.
        .macro  ZERO
1:      cbz     w10, 2f
        str     xzr, [x9], 8
        sub     w10, w10, 1
        b       1b
2:
        .endm

network_init:
        stp     x29, x30, [sp, -48]!
        mov     x29, sp
        stp     x19, x20, [sp, 16]
        stp     x21, x22, [sp, 32]
        mov     x19, x0
        mov     x20, x1
        ldp     w21, w9, [x19, NET_N_INPUTS]
        mul     w21, w21, w9
        ldr     x22, [x19, NET_WEIGHTS_HIDDEN]
        RANDOMIZE
        ldp     w21, w9, [x19, NET_N_HIDDEN]
        mul     w21, w21, w9
        ldr     x22, [x19, NET_WEIGHTS_OUTPUT]
        RANDOMIZE
        ldr     x9, [x19, NET_BIASES_HIDDEN]
        ldr     w10, [x19, NET_N_HIDDEN]
        ZERO
        ldr     x9, [x19, NET_BIASES_OUTPUT]
        ldr     w10, [x19, NET_N_OUTPUTS]
        ZERO
        ldp     x21, x22, [sp, 32]
        ldp     x19, x20, [sp, 16]
        ldp     x29, x30, [sp], 48
        ret

// One layer: for each column c, out[c] = sigmoid(sum of in[r] * w[r][c],
// plus bias[c]). The inputs are at x20; the arguments are the offsets of
// the weights, biases, outputs, number of rows and number of columns.
        .macro  LAYER weights, biases, outputs, rows, columns
        mov     w21, 0                  // c
1:      ldr     w9, [x19, \columns]
        cmp     w21, w9
        b.hs    4f
        movi    d0, 0
        ldr     x22, [x19, \weights]
        add     x22, x22, x21, lsl 3
        lsl     x24, x9, 3              // bytes per row
        mov     w23, 0                  // r
2:      ldr     w9, [x19, \rows]
        cmp     w23, w9
        b.hs    3f
        ldr     d1, [x20, x23, lsl 3]
        ldr     d2, [x22]
        fmul    d1, d1, d2
        fadd    d0, d0, d1
        add     x22, x22, x24
        add     w23, w23, 1
        b       2b
3:      ldr     x9, [x19, \biases]
        ldr     d1, [x9, x21, lsl 3]
        fadd    d0, d0, d1
        bl      sigmoid
        ldr     x9, [x19, \outputs]
        str     d0, [x9, x21, lsl 3]
        add     w21, w21, 1
        b       1b
4:
        .endm

network_predict:
        stp     x29, x30, [sp, -64]!
        mov     x29, sp
        stp     x19, x20, [sp, 16]
        stp     x21, x22, [sp, 32]
        stp     x23, x24, [sp, 48]
        mov     x19, x0
        mov     x20, x1
        LAYER   NET_WEIGHTS_HIDDEN, NET_BIASES_HIDDEN, NET_HIDDEN, NET_N_INPUTS, NET_N_HIDDEN
        ldr     x20, [x19, NET_HIDDEN]
        LAYER   NET_WEIGHTS_OUTPUT, NET_BIASES_OUTPUT, NET_OUTPUT, NET_N_HIDDEN, NET_N_OUTPUTS
        ldp     x23, x24, [sp, 48]
        ldp     x21, x22, [sp, 32]
        ldp     x19, x20, [sp, 16]
        ldp     x29, x30, [sp], 64
        ret

// weights[r][c] -= rate * grad[c] * in[r], for w3 rows and w4 columns.
// The weights are at x5, the gradients at x6 and the inputs at x7.
        .macro  UPDATE_WEIGHTS
        mov     w12, 0                  // r
1:      cmp     w12, w3
        b.hs    4f
        mov     w13, 0                  // c
2:      cmp     w13, w4
        b.hs    3f
        ldr     d1, [x6, x13, lsl 3]
        fmul    d0, d8, d1
        ldr     d1, [x7, x12, lsl 3]
        fmul    d0, d0, d1
        ldr     d1, [x5, x13, lsl 3]
        fsub    d1, d1, d0
        str     d1, [x5, x13, lsl 3]
        add     w13, w13, 1
        b       2b
3:      add     x5, x5, x4, lsl 3
        add     w12, w12, 1
        b       1b
4:
        .endm

// biases[c] -= rate * grad[c], for w4 biases at x5 and gradients at x6.
        .macro  UPDATE_BIASES
        mov     w13, 0
1:      cmp     w13, w4
        b.hs    2f
        ldr     d1, [x6, x13, lsl 3]
        fmul    d0, d8, d1
        ldr     d1, [x5, x13, lsl 3]
        fsub    d1, d1, d0
        str     d1, [x5, x13, lsl 3]
        add     w13, w13, 1
        b       1b
2:
        .endm

// One step of stochastic gradient descent (backpropagation).
network_train:
        stp     x29, x30, [sp, -48]!
        mov     x29, sp
        stp     x19, x20, [sp, 16]
        str     x21, [sp, 32]
        str     d8, [sp, 40]
        mov     x19, x0
        mov     x20, x1                 // input
        mov     x21, x2                 // target
        fmov    d8, d0                  // learning rate
        bl      network_predict
        fmov    d7, 1.0

        // grad_output[c] = (output[c] - target[c]) * output[c] * (1 - output[c])
        ldr     x9, [x19, NET_OUTPUT]
        ldr     x10, [x19, NET_GRAD_OUTPUT]
        ldr     w11, [x19, NET_N_OUTPUTS]
        mov     w12, 0
.Lgrad_output:
        cmp     w12, w11
        b.hs    .Lgrad_output_done
        ldr     d0, [x9, x12, lsl 3]
        ldr     d2, [x21, x12, lsl 3]
        fsub    d1, d0, d2
        fsub    d2, d7, d0
        fmul    d0, d0, d2
        fmul    d1, d1, d0
        str     d1, [x10, x12, lsl 3]
        add     w12, w12, 1
        b       .Lgrad_output
.Lgrad_output_done:

        // grad_hidden[r] = sum of grad_output[c] * weights_output[r][c],
        // times hidden[r] * (1 - hidden[r])
        ldr     x13, [x19, NET_HIDDEN]
        ldr     x14, [x19, NET_GRAD_HIDDEN]
        ldr     x15, [x19, NET_WEIGHTS_OUTPUT]
        ldr     w3, [x19, NET_N_HIDDEN]
        mov     w12, 0
.Lgrad_hidden:
        cmp     w12, w3
        b.hs    .Lgrad_hidden_done
        movi    d0, 0
        mov     w4, 0
.Lgrad_hidden_sum:
        cmp     w4, w11
        b.hs    .Lgrad_hidden_sum_done
        ldr     d1, [x10, x4, lsl 3]
        ldr     d2, [x15, x4, lsl 3]
        fmul    d1, d1, d2
        fadd    d0, d0, d1
        add     w4, w4, 1
        b       .Lgrad_hidden_sum
.Lgrad_hidden_sum_done:
        ldr     d1, [x13, x12, lsl 3]
        fsub    d2, d7, d1
        fmul    d1, d1, d2
        fmul    d0, d0, d1
        str     d0, [x14, x12, lsl 3]
        add     x15, x15, x11, lsl 3
        add     w12, w12, 1
        b       .Lgrad_hidden
.Lgrad_hidden_done:

        // weights_output[r][c] -= rate * grad_output[c] * hidden[r]
        ldr     w3, [x19, NET_N_HIDDEN]
        ldr     w4, [x19, NET_N_OUTPUTS]
        ldr     x5, [x19, NET_WEIGHTS_OUTPUT]
        mov     x6, x10
        mov     x7, x13
        UPDATE_WEIGHTS

        // weights_hidden[r][c] -= rate * grad_hidden[c] * input[r]
        ldr     w3, [x19, NET_N_INPUTS]
        ldr     w4, [x19, NET_N_HIDDEN]
        ldr     x5, [x19, NET_WEIGHTS_HIDDEN]
        mov     x6, x14
        mov     x7, x20
        UPDATE_WEIGHTS

        // biases -= rate * gradient
        ldr     w4, [x19, NET_N_OUTPUTS]
        ldr     x5, [x19, NET_BIASES_OUTPUT]
        mov     x6, x10
        UPDATE_BIASES
        ldr     w4, [x19, NET_N_HIDDEN]
        ldr     x5, [x19, NET_BIASES_HIDDEN]
        mov     x6, x14
        UPDATE_BIASES

        ldr     d8, [sp, 40]
        ldr     x21, [sp, 32]
        ldp     x19, x20, [sp, 16]
        ldp     x29, x30, [sp], 48
        ret
