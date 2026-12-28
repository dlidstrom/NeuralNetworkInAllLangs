// Licensed under the MIT License.
//
// Learns to recognize the Semeion handwritten digits.
// Usage: digits <file> <hidden neurons> <epochs> <learning rate>

        .include "common.inc"
        .include "neural.inc"
        .include "io.inc"
        .global _start

        .equ    N_INPUTS, 256
        .equ    N_OUTPUTS, 10
        .equ    MAX_HIDDEN, 64
        .equ    MAX_ITEMS, 2000
        .equ    ITEM_SIZE, (N_INPUTS + N_OUTPUTS) * 8
        .equ    FILE_SIZE, 8 * 1024 * 1024
        .equ    AT_FDCWD, -100
        .equ    SYS_OPENAT, 56
        .equ    SYS_CLOSE, 57
        .equ    SYS_READ, 63

        .data
        .balign 8
network:
        .word   N_INPUTS, 0, N_OUTPUTS, 0
        .quad   weights_hidden, biases_hidden, weights_output, biases_output
        .quad   hidden, output, grad_hidden, grad_output

        .section .rodata
        .balign 8
hundred:
        .double 100.0

        .bss
        .balign 8
items:          .skip   MAX_ITEMS * ITEM_SIZE   // inputs, then targets
order:          .skip   MAX_ITEMS * 4           // shuffled item numbers
n_items:        .skip   4
epochs:         .skip   4
learning_rate:  .skip   8
confidence:     .skip   8
weights_hidden: .skip   N_INPUTS * MAX_HIDDEN * 8
biases_hidden:  .skip   MAX_HIDDEN * 8
weights_output: .skip   MAX_HIDDEN * N_OUTPUTS * 8
biases_output:  .skip   N_OUTPUTS * 8
hidden:         .skip   MAX_HIDDEN * 8
output:         .skip   N_OUTPUTS * 8
grad_hidden:    .skip   MAX_HIDDEN * 8
grad_output:    .skip   N_OUTPUTS * 8
file_data:      .skip   FILE_SIZE + 1

// dest = the address of item number index. Clobbers x9 and x10.
        .macro  ITEM_ADDRESS dest, index
        mov     w9, ITEM_SIZE
        ADDR    x10, items
        umaddl  \dest, \index, w9, x10
        .endm

        .text
_start:
        ldr     x9, [sp]                // argc, then the arguments
        cmp     x9, 5
        b.ne    usage
        ldr     x0, [sp, 24]
        bl      parse_argument
        fcvtzs  w0, d0
        cmp     w0, 1
        b.lt    bad_hidden
        cmp     w0, MAX_HIDDEN
        b.gt    bad_hidden
        ADDR    x9, network
        str     w0, [x9, NET_N_HIDDEN]
        ldr     x0, [sp, 32]
        bl      parse_argument
        fcvtzs  w0, d0
        ADDR    x9, epochs
        str     w0, [x9]
        ldr     x0, [sp, 40]
        bl      parse_argument
        ADDR    x9, learning_rate
        str     d0, [x9]
        ldr     x0, [sp, 16]
        bl      read_items

        ADDR    x0, network
        ADDR    x1, simple_rand
        bl      network_init
        ADDR    x9, order
        ADDR    x10, n_items
        ldr     w10, [x10]
        mov     w11, 0
.Lnumber:
        str     w11, [x9, x11, lsl 2]
        add     w11, w11, 1
        cmp     w11, w10
        b.lo    .Lnumber

        mov     w19, 0
.Lepoch:
        ADDR    x9, epochs
        ldr     w9, [x9]
        cmp     w19, w9
        b.hs    .Lshow_one
        bl      shuffle
        bl      train_all
        bl      report_accuracy
        add     w19, w19, 1
        b       .Lepoch

.Lshow_one:
        ADDR    x9, n_items
        ldr     w9, [x9]
        mov     w0, 10
        cmp     w0, w9
        b.lo    .Lpicked
        sub     w0, w9, 1
.Lpicked:
        ADDR    x9, order
        ldr     w0, [x9, x0, lsl 2]
        ITEM_ADDRESS x20, w0
        fmov    d8, 0.5
        mov     w19, 0
.Lpixel:
        ldr     d0, [x20, x19, lsl 3]
        fcmp    d0, d8
        mov     w0, ' '
        b.lt    .Lblank
        mov     w0, '*'
.Lblank:
        bl      print_char
        add     w19, w19, 1
        tst     w19, 15
        b.ne    .Lsame_row
        PRINT   "\n"
.Lsame_row:
        cmp     w19, N_INPUTS
        b.lo    .Lpixel

        ADDR    x0, network
        mov     x1, x20
        bl      network_predict
        ADDR    x0, output
        bl      argmax
        mov     w21, w0
        PRINT   "Prediction (output from network for the above input):\n"
        ADDR    x9, hundred
        ldr     d9, [x9]
        mov     w19, 0
.Ldigit:
        add     w0, w19, '0'
        bl      print_char
        PRINT   ": "
        ADDR    x9, output
        ldr     d0, [x9, x19, lsl 3]
        fmul    d0, d0, d9
        mov     w0, 6
        mov     w1, 3
        bl      print_fixed
        PRINT   " %"
        cmp     w19, w21
        b.ne    .Lnot_best
        PRINT   " <-- best prediction"
.Lnot_best:
        PRINT   "\n"
        add     w19, w19, 1
        cmp     w19, N_OUTPUTS
        b.lo    .Ldigit
        mov     w0, 0
        bl      exit

usage:
        PRINT   "Usage: digits <file> <hidden neurons> <epochs> <learning rate>\n"
        b       fail
bad_hidden:
        PRINT   "Hidden neurons must be 1 to 64\n"
        b       fail
cannot_read:
        PRINT   "Cannot read the file\n"
        b       fail
too_big:
        PRINT   "The file is too large\n"
        b       fail
too_many:
        PRINT   "The file has too many items\n"
        b       fail
bad_data:
        PRINT   "The file does not look like Semeion data\n"
fail:
        mov     w0, 1
        bl      exit

// d0 = the number at x0, which must be the whole argument.
parse_argument:
        stp     x29, x30, [sp, -16]!
        mov     x29, sp
        bl      parse_number
        cbz     w1, usage
        ldrb    w9, [x0]
        cbnz    w9, usage
        ldp     x29, x30, [sp], 16
        ret

// Reads the file named at x0 into items and n_items. Each item is 256
// pixels and 10 targets, separated by spaces or line breaks.
read_items:
        stp     x29, x30, [sp, -48]!
        mov     x29, sp
        stp     x19, x20, [sp, 16]
        stp     x21, x22, [sp, 32]
        mov     x1, x0
        mov     x0, AT_FDCWD
        mov     x2, 0                   // read only
        mov     x3, 0
        mov     x8, SYS_OPENAT
        svc     0
        tbnz    x0, 63, cannot_read
        mov     x19, x0                 // the file
        mov     x20, 0                  // bytes read
.Lread:
        mov     x2, FILE_SIZE
        subs    x2, x2, x20
        b.eq    too_big
        mov     x0, x19
        ADDR    x1, file_data
        add     x1, x1, x20
        mov     x8, SYS_READ
        svc     0
        tbnz    x0, 63, cannot_read
        cbz     x0, .Lread_all
        add     x20, x20, x0
        b       .Lread
.Lread_all:
        mov     x0, x19
        mov     x8, SYS_CLOSE
        svc     0
        ADDR    x0, file_data
        strb    wzr, [x0, x20]
        ADDR    x21, items
        mov     w22, 0                  // items
.Litem:
        mov     w20, 0                  // values in this item
.Lvalue:
        bl      skip_space
        ldrb    w9, [x0]
        cbz     w9, .Lend
        cbnz    w20, .Lparse
        cmp     w22, MAX_ITEMS
        b.hs    too_many
.Lparse:
        bl      parse_number
        cbz     w1, bad_data
        str     d0, [x21, x20, lsl 3]
        add     w20, w20, 1
        cmp     w20, N_INPUTS + N_OUTPUTS
        b.lo    .Lvalue
        add     x21, x21, ITEM_SIZE
        add     w22, w22, 1
        b       .Litem
.Lend:
        cbnz    w20, bad_data
        cbz     w22, bad_data
        ADDR    x9, n_items
        str     w22, [x9]
        ldp     x21, x22, [sp, 32]
        ldp     x19, x20, [sp, 16]
        ldp     x29, x30, [sp], 48
        ret

// Shuffles the item order, as the other implementations do.
shuffle:
        stp     x29, x30, [sp, -32]!
        mov     x29, sp
        str     x19, [sp, 16]
        mov     w19, 0
.Lshuffle_next:
        ADDR    x9, n_items
        ldr     w9, [x9]
        cmp     w19, w9
        b.hs    .Lshuffle_done
        bl      simple_rand
        ADDR    x9, n_items
        ldr     w9, [x9]
        scvtf   d1, w9
        fmul    d0, d0, d1
        fcvtzs  w0, d0
        ADDR    x9, order
        ldr     w10, [x9, x19, lsl 2]
        ldr     w11, [x9, x0, lsl 2]
        str     w11, [x9, x19, lsl 2]
        str     w10, [x9, x0, lsl 2]
        add     w19, w19, 1
        b       .Lshuffle_next
.Lshuffle_done:
        ldr     x19, [sp, 16]
        ldp     x29, x30, [sp], 32
        ret

// Trains on every item once, in the shuffled order.
train_all:
        stp     x29, x30, [sp, -32]!
        mov     x29, sp
        str     x19, [sp, 16]
        mov     w19, 0
.Ltrain_next:
        ADDR    x9, n_items
        ldr     w9, [x9]
        cmp     w19, w9
        b.hs    .Ltrain_done
        ADDR    x9, order
        ldr     w0, [x9, x19, lsl 2]
        ITEM_ADDRESS x1, w0
        add     x2, x1, N_INPUTS * 8
        ADDR    x0, network
        ADDR    x9, learning_rate
        ldr     d0, [x9]
        bl      network_train
        add     w19, w19, 1
        b       .Ltrain_next
.Ltrain_done:
        ldr     x19, [sp, 16]
        ldp     x29, x30, [sp], 32
        ret

// w0 = the index of the largest of 10 doubles at x0 (the last one on a
// tie), and d0 = its value. Clobbers x9, x10 and d1.
argmax:
        mov     x9, x0
        mov     w0, 0
        ldr     d0, [x9]
        mov     w10, 1
.Largmax_next:
        cmp     w10, N_OUTPUTS
        b.hs    .Largmax_done
        ldr     d1, [x9, x10, lsl 3]
        fcmp    d1, d0
        b.lt    .Largmax_smaller
        fmov    d0, d1
        mov     w0, w10
.Largmax_smaller:
        add     w10, w10, 1
        b       .Largmax_next
.Largmax_done:
        ret

// Prints the accuracy and average confidence over all items.
report_accuracy:
        stp     x29, x30, [sp, -48]!
        mov     x29, sp
        stp     x19, x20, [sp, 16]
        stp     x21, x22, [sp, 32]
        mov     w19, 0
        mov     w20, 0                  // correct
        ADDR    x9, confidence
        str     xzr, [x9]
.Lreport_next:
        ADDR    x9, n_items
        ldr     w9, [x9]
        cmp     w19, w9
        b.hs    .Lreport_print
        ADDR    x9, order
        ldr     w0, [x9, x19, lsl 2]
        ITEM_ADDRESS x21, w0
        ADDR    x0, network
        mov     x1, x21
        bl      network_predict
        ADDR    x0, output
        bl      argmax
        ADDR    x9, confidence
        ldr     d1, [x9]
        fadd    d0, d0, d1
        str     d0, [x9]
        mov     w22, w0
        add     x0, x21, N_INPUTS * 8
        bl      argmax
        cmp     w0, w22
        b.ne    .Lreport_wrong
        add     w20, w20, 1
.Lreport_wrong:
        add     w19, w19, 1
        b       .Lreport_next
.Lreport_print:
        PRINT   "accuracy: "
        ADDR    x9, n_items
        ldr     w9, [x9]
        scvtf   d0, w20
        scvtf   d1, w9
        fdiv    d0, d0, d1
        ADDR    x9, hundred
        ldr     d1, [x9]
        fmul    d0, d0, d1
        mov     w0, 0
        mov     w1, 3
        bl      print_fixed
        PRINT   " % ("
        mov     w0, w20
        bl      print_uint
        PRINT   "/"
        ADDR    x9, n_items
        ldr     w0, [x9]
        bl      print_uint
        PRINT   "), avg confidence: "
        ADDR    x9, confidence
        ldr     d0, [x9]
        ADDR    x9, n_items
        ldr     w9, [x9]
        scvtf   d1, w9
        fdiv    d0, d0, d1
        ADDR    x9, hundred
        ldr     d1, [x9]
        fmul    d0, d0, d1
        mov     w0, 0
        mov     w1, 3
        bl      print_fixed
        PRINT   " %\n"
        ldp     x21, x22, [sp, 32]
        ldp     x19, x20, [sp, 16]
        ldp     x29, x30, [sp], 48
        ret
