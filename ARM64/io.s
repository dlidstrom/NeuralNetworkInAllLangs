// Licensed under the MIT License.
//
// Output and number parsing, using Linux system calls only.

        .include "common.inc"
        .global print, print_char, print_fixed, print_uint, flush, exit
        .global parse_number, skip_space

        .equ    OUT_SIZE, 65536
        .equ    SYS_WRITE, 64
        .equ    SYS_EXIT, 93

        .section .rodata
        .balign 8
pow10:
        .double 1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10
        .double 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18

        .bss
        .balign 4
out_length:
        .skip   4
out_buffer:
        .skip   OUT_SIZE

        .text

// Buffers x1 bytes from x0 for standard output.
print:
        ADDR    x9, out_length
        ldr     w10, [x9]
        add     x11, x10, x1
        cmp     x11, OUT_SIZE
        b.ls    .Lprint_copy
        stp     x29, x30, [sp, -32]!
        mov     x29, sp
        stp     x0, x1, [sp, 16]
        bl      flush
        ldp     x0, x1, [sp, 16]
        ldp     x29, x30, [sp], 32
        ADDR    x9, out_length
        mov     w10, 0
.Lprint_copy:
        ADDR    x11, out_buffer
        add     x11, x11, x10
        add     w10, w10, w1
        str     w10, [x9]
.Lprint_byte:
        cbz     x1, .Lprint_done
        ldrb    w12, [x0], 1
        strb    w12, [x11], 1
        sub     x1, x1, 1
        b       .Lprint_byte
.Lprint_done:
        ret

// Prints the character in w0.
print_char:
        stp     x29, x30, [sp, -32]!
        mov     x29, sp
        strb    w0, [sp, 16]
        add     x0, sp, 16
        mov     x1, 1
        bl      print
        ldp     x29, x30, [sp], 32
        ret

// Prints d0 like printf("%*.*f", w0, w1, d0), with up to 18 decimals.
print_fixed:
        stp     x29, x30, [sp, -96]!    // the text goes in the 80 bytes above
        mov     x29, sp
        mov     w3, w0                  // width
        mov     w4, w1                  // decimals
        mov     w5, 0                   // negative?
        fcmp    d0, 0.0
        b.ge    .Lfixed_positive
        mov     w5, 1
        fneg    d0, d0
.Lfixed_positive:
        ADDR    x9, pow10
        ldr     d1, [x9, x4, lsl 3]
        fmul    d0, d0, d1
        fcvtns  x6, d0                  // rounded to the nearest
        add     x7, sp, 96              // digits go backwards from here
        mov     x8, 10
        mov     w10, w4
.Lfixed_fraction:
        cbz     w10, .Lfixed_point
        udiv    x11, x6, x8
        msub    x12, x11, x8, x6
        mov     x6, x11
        add     w12, w12, '0'
        strb    w12, [x7, -1]!
        sub     w10, w10, 1
        b       .Lfixed_fraction
.Lfixed_point:
        cbz     w4, .Lfixed_whole
        mov     w12, '.'
        strb    w12, [x7, -1]!
.Lfixed_whole:
        udiv    x11, x6, x8
        msub    x12, x11, x8, x6
        mov     x6, x11
        add     w12, w12, '0'
        strb    w12, [x7, -1]!
        cbnz    x6, .Lfixed_whole
        cbz     w5, .Lfixed_pad
        mov     w12, '-'
        strb    w12, [x7, -1]!
.Lfixed_pad:
        add     x9, sp, 96
        sub     x1, x9, x7              // the length so far
        mov     w12, ' '
.Lfixed_pad_more:
        cmp     w1, w3
        b.ge    .Lfixed_emit
        cmp     w1, 60
        b.ge    .Lfixed_emit
        strb    w12, [x7, -1]!
        add     w1, w1, 1
        b       .Lfixed_pad_more
.Lfixed_emit:
        mov     x0, x7
        bl      print
        ldp     x29, x30, [sp], 96
        ret

// Prints x0 as a whole number.
print_uint:
        scvtf   d0, x0
        mov     w0, 0
        mov     w1, 0
        b       print_fixed

// Writes out everything buffered so far.
flush:
        ADDR    x9, out_length
        ldr     w2, [x9]
        ADDR    x1, out_buffer
.Lflush_next:
        cbz     w2, .Lflush_done
        mov     x0, 1                   // standard output
        mov     x8, SYS_WRITE
        svc     0
        cmp     x0, 0
        b.le    .Lflush_done
        add     x1, x1, x0
        sub     w2, w2, w0
        b       .Lflush_next
.Lflush_done:
        str     wzr, [x9]
        ret

// Flushes the output and exits with code w0.
exit:
        mov     w19, w0                 // this never returns
        bl      flush
        mov     w0, w19
        mov     x8, SYS_EXIT
        svc     0

// Parses a number such as 42 or 0.5 at x0. Returns it in d0 and the
// count of digits in w1 (0 if there is no number), with x0 just past it.
parse_number:
        mov     x9, 0                   // the digits as a whole number
        mov     w10, 0                  // digits
        mov     w11, 0                  // digits after the point
        mov     w12, 0                  // seen the point?
        mov     x14, 10
.Lparse_next:
        ldrb    w13, [x0]
        cmp     w13, '.'
        b.ne    .Lparse_digit
        cbnz    w12, .Lparse_done
        mov     w12, 1
        add     x0, x0, 1
        b       .Lparse_next
.Lparse_digit:
        sub     w13, w13, '0'
        cmp     w13, 9
        b.hi    .Lparse_done
        cmp     w10, 18
        b.hs    .Lparse_too_long
        madd    x9, x9, x14, x13
        add     w10, w10, 1
        add     w11, w11, w12
        add     x0, x0, 1
        b       .Lparse_next
.Lparse_done:
        scvtf   d0, x9
        ADDR    x9, pow10
        ldr     d1, [x9, x11, lsl 3]
        fdiv    d0, d0, d1
        mov     w1, w10
        ret
.Lparse_too_long:
        mov     w1, 0
        ret

// Moves x0 past any spaces, tabs and line breaks.
skip_space:
        ldrb    w9, [x0]
        cmp     w9, ' '
        b.eq    .Lskip
        sub     w9, w9, 9
        cmp     w9, 4
        b.hi    .Lskip_done
.Lskip:
        add     x0, x0, 1
        b       skip_space
.Lskip_done:
        ret
