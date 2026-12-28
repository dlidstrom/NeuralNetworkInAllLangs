// Licensed under the MIT License.
//
// The simple random number generator shared by all languages. The 32-bit
// multiply wraps around, just as it does in the other implementations.

        .include "common.inc"
        .global simple_rand

        .data
        .balign 4
current:
        .word   1

        .text

// d0 = the next random number, between 0 and 1.
simple_rand:
        ADDR    x9, current
        ldr     w10, [x9]
        mov     w11, 16807
        mul     w10, w10, w11
        mov     w11, 2147483647
        udiv    w12, w10, w11
        msub    w10, w12, w11, w10      // the remainder
        str     w10, [x9]
        ucvtf   d0, w10
        ucvtf   d1, w11
        fdiv    d0, d0, d1
        ret
