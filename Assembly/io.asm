; Licensed under the MIT License.
;
; Output and number parsing, using Linux system calls only.

        default rel
        global print, print_char, print_fixed, print_uint, flush, exit
        global parse_number, skip_space

OUT_SIZE    equ 65536

        section .rodata
        align 16
sign_mask:  dq 0x8000000000000000, 0
pow10:      dq 1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10
            dq 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18

        section .bss
out_buffer: resb OUT_SIZE
out_length: resd 1

        section .text

; Buffers rdx bytes from rsi for standard output.
print:
        mov     eax, [out_length]
        lea     rcx, [rax + rdx]
        cmp     rcx, OUT_SIZE
        jbe     .copy
        push    rsi
        push    rdx
        call    flush
        pop     rdx
        pop     rsi
        xor     eax, eax
.copy:
        lea     rdi, [out_buffer]
        add     rdi, rax
        mov     rcx, rdx
        rep movsb
        add     [out_length], edx
        ret

; Prints the character in dil.
print_char:
        push    rdi
        mov     rsi, rsp
        mov     edx, 1
        call    print
        pop     rdi
        ret

; Prints xmm0 like printf("%*.*f", edi, esi, xmm0), with up to 18 decimals.
print_fixed:
        sub     rsp, 72
        mov     r8d, edi                ; width
        mov     r9d, esi                ; decimals
        xor     r10d, r10d              ; negative?
        xorpd   xmm1, xmm1
        ucomisd xmm0, xmm1
        jae     .positive
        mov     r10d, 1
        xorpd   xmm0, [sign_mask]
.positive:
        lea     rax, [pow10]
        mulsd   xmm0, [rax + r9 * 8]
        cvtsd2si rax, xmm0              ; rounded to the nearest
        lea     rdi, [rsp + 64]         ; digits go backwards from here
        mov     ecx, 10
        mov     r11d, r9d
.fraction:
        test    r11d, r11d
        jz      .point
        xor     edx, edx
        div     rcx
        add     dl, '0'
        dec     rdi
        mov     [rdi], dl
        dec     r11d
        jmp     .fraction
.point:
        test    r9d, r9d
        jz      .whole
        dec     rdi
        mov     byte [rdi], '.'
.whole:
        xor     edx, edx
        div     rcx
        add     dl, '0'
        dec     rdi
        mov     [rdi], dl
        test    rax, rax
        jnz     .whole
        test    r10d, r10d
        jz      .pad
        dec     rdi
        mov     byte [rdi], '-'
.pad:
        lea     rdx, [rsp + 64]
        sub     rdx, rdi
.pad_more:
        cmp     edx, r8d
        jge     .emit
        cmp     edx, 60
        jge     .emit
        dec     rdi
        mov     byte [rdi], ' '
        inc     edx
        jmp     .pad_more
.emit:
        mov     rsi, rdi
        call    print
        add     rsp, 72
        ret

; Prints rdi as a whole number.
print_uint:
        cvtsi2sd xmm0, rdi
        xor     edi, edi
        xor     esi, esi
        jmp     print_fixed

; Writes out everything buffered so far.
flush:
        lea     rsi, [out_buffer]
        mov     edx, [out_length]
.next:
        test    edx, edx
        jz      .done
        mov     eax, 1                  ; write
        mov     edi, 1                  ; standard output
        syscall
        test    rax, rax
        jle     .done
        add     rsi, rax
        sub     edx, eax
        jmp     .next
.done:
        mov     dword [out_length], 0
        ret

; Flushes the output and exits with code edi.
exit:
        push    rdi
        call    flush
        pop     rdi
        mov     eax, 60                 ; exit
        syscall

; Parses a number such as 42 or 0.5 at rsi. Returns it in xmm0 and the
; count of digits in eax (0 if there is no number), with rsi just past it.
parse_number:
        xor     eax, eax                ; the digits as a whole number
        xor     ecx, ecx                ; digits
        xor     r8d, r8d                ; digits after the point
        xor     r9d, r9d                ; seen the point?
.next:
        movzx   edx, byte [rsi]
        cmp     dl, '.'
        jne     .digit
        test    r9d, r9d
        jnz     .done
        mov     r9d, 1
        inc     rsi
        jmp     .next
.digit:
        sub     edx, '0'
        cmp     edx, 9
        ja      .done
        cmp     ecx, 18
        jae     .too_long
        imul    rax, rax, 10
        add     rax, rdx
        inc     ecx
        add     r8d, r9d
        inc     rsi
        jmp     .next
.done:
        cvtsi2sd xmm0, rax
        lea     rax, [pow10]
        divsd   xmm0, [rax + r8 * 8]
        mov     eax, ecx
        ret
.too_long:
        xor     eax, eax
        ret

; Moves rsi past any spaces, tabs and line breaks.
skip_space:
        movzx   eax, byte [rsi]
        cmp     al, ' '
        je      .skip
        sub     eax, 9
        cmp     eax, 4
        ja      .done
.skip:
        inc     rsi
        jmp     skip_space
.done:
        ret
