// Licensed under the MIT License.

// PRINT "text" writes the text. Clobbers the registers a call may.
        .macro  PRINT text
        .pushsection .rodata
.Ltext\@:
        .ascii  "\text"
        .set    .Llength\@, . - .Ltext\@
        .popsection
        ADDR    x0, .Ltext\@
        mov     x1, .Llength\@
        bl      print
        .endm
