; Licensed under the MIT License.

        extern print, print_char, print_fixed, print_uint, flush, exit
        extern parse_number, skip_space

; PRINT "text", 10 writes the text, here with a newline.
%macro PRINT 1+
        [section .rodata]
%%text: db %1
%%len:  equ $ - %%text
        __SECT__
        lea     rsi, [%%text]
        mov     edx, %%len
        call    print
%endmacro
