; Licensed under the MIT License.
;
; The simple random number generator shared by all languages. The 32-bit
; multiply wraps around, just as it does in the other implementations.

        default rel
        global simple_rand

        section .data
current:    dd 1

        section .rodata
p:          dq 2147483647.0

        section .text

; xmm0 = the next random number, between 0 and 1.
simple_rand:
        mov     eax, [current]
        imul    eax, eax, 16807
        xor     edx, edx
        mov     ecx, 2147483647
        div     ecx
        mov     [current], edx
        cvtsi2sd xmm0, rdx
        divsd   xmm0, [p]
        ret
