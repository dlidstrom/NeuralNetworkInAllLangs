; Licensed under the MIT License.
;
; Teaches a network XOR, XNOR, OR, AND, NOR and NAND.

        default rel
%include "neural.inc"
%include "io.inc"
        extern network_init, network_predict, network_train, simple_rand
        global _start

ITERS   equ 4000

        section .data
network:
        dd 2, 2, 6, 0
        dq weights_hidden, biases_hidden, weights_output, biases_output
        dq hidden, output, grad_hidden, grad_output

        section .rodata
one:    dq 1.0
inputs: dq 0.0, 0.0
        dq 0.0, 1.0
        dq 1.0, 0.0
        dq 1.0, 1.0
outputs:                        ; XOR XNOR OR AND NOR NAND
        dq 0.0, 1.0, 0.0, 0.0, 1.0, 1.0
        dq 1.0, 0.0, 1.0, 0.0, 0.0, 1.0
        dq 1.0, 0.0, 1.0, 0.0, 0.0, 1.0
        dq 0.0, 1.0, 1.0, 1.0, 0.0, 0.0

        section .bss
weights_hidden: resq 2 * 2
biases_hidden:  resq 2
weights_output: resq 2 * 6
biases_output:  resq 6
hidden:         resq 2
output:         resq 6
grad_hidden:    resq 2
grad_output:    resq 6

        section .text
_start:
        lea     rdi, [network]
        lea     rsi, [simple_rand]
        call    network_init

        xor     ebx, ebx
.train:
        mov     r12d, ebx
        and     r12d, 3
        mov     eax, r12d
        shl     eax, 4
        lea     rsi, [inputs]
        add     rsi, rax
        imul    eax, r12d, 48
        lea     rdx, [outputs]
        add     rdx, rax
        lea     rdi, [network]
        movsd   xmm0, [one]
        call    network_train
        inc     ebx
        cmp     ebx, ITERS
        jb      .train

        PRINT   "Result after "
        mov     edi, ITERS
        call    print_uint
        PRINT   " iterations", 10, "        XOR  XNOR    OR   AND   NOR  NAND", 10
        xor     ebx, ebx
.case:
        mov     eax, ebx
        shl     eax, 4
        lea     r12, [inputs]
        add     r12, rax
        lea     rdi, [network]
        mov     rsi, r12
        call    network_predict
        movsd   xmm0, [r12]
        xor     edi, edi
        xor     esi, esi
        call    print_fixed
        PRINT   ","
        movsd   xmm0, [r12 + 8]
        xor     edi, edi
        xor     esi, esi
        call    print_fixed
        PRINT   " ="
        xor     r13d, r13d
.case_output:
        PRINT   " "
        lea     rax, [output]
        movsd   xmm0, [rax + r13 * 8]
        xor     edi, edi
        mov     esi, 3
        call    print_fixed
        inc     r13d
        cmp     r13d, 6
        jb      .case_output
        PRINT   10
        inc     ebx
        cmp     ebx, 4
        jb      .case

        PRINT   "weights hidden:", 10
        lea     rsi, [weights_hidden]
        mov     ecx, 2
        call    print_row
        lea     rsi, [weights_hidden + 2 * 8]
        mov     ecx, 2
        call    print_row
        PRINT   "biases hidden:", 10
        lea     rsi, [biases_hidden]
        mov     ecx, 2
        call    print_row
        PRINT   "weights output:", 10
        lea     rsi, [weights_output]
        mov     ecx, 6
        call    print_row
        lea     rsi, [weights_output + 6 * 8]
        mov     ecx, 6
        call    print_row
        PRINT   "biases output:", 10
        lea     rsi, [biases_output]
        mov     ecx, 6
        call    print_row
        xor     edi, edi
        call    exit

; Prints ecx doubles from rsi, each like " %9.6f", then a newline.
print_row:
        push    rbx
        push    r12
        push    r13
        mov     rbx, rsi
        mov     r12d, ecx
.next:
        test    r12d, r12d
        jz      .done
        PRINT   " "
        movsd   xmm0, [rbx]
        mov     edi, 9
        mov     esi, 6
        call    print_fixed
        add     rbx, 8
        dec     r12d
        jmp     .next
.done:
        PRINT   10
        pop     r13
        pop     r12
        pop     rbx
        ret
