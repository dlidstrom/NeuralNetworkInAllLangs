// Licensed under the MIT License.

// ADDR register, symbol puts the address of a symbol in a register.
        .macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
        .endm
