; Licensed under the MIT License.
;
; A fully connected network with one hidden layer and sigmoid activation.
; x86-64, System V calling convention, so these can be called from C.
;
;   network_init(network, rand)        rand returns a double in xmm0
;   network_predict(network, input)    the result is in the network's output
;   network_train(network, input, target, learning rate in xmm0)
;
; See neural.inc for the layout of a network.

        default rel
%include "neural.inc"

        global network_init, network_predict, network_train

        section .rodata
        align 16
sign_mask:  dq 0x8000000000000000, 0
one:        dq 1.0
half:       dq 0.5
exp_max:    dq 709.0
exp_min:    dq -708.0
inv_ln2:    dq 0x3FF71547652B82FE
ln2_hi:     dq 0x3FE62E42FEE00000
ln2_lo:     dq 0x3DEA39EF35793C76
infinity:   dq 0x7FF0000000000000
exp_series:                     ; Taylor series of e ** r, 1/13! down to 1/0!
        dq 0x3DE6124613A86D09, 0x3E21EED8EFF8D898, 0x3E5AE64567F544E4
        dq 0x3E927E4FB7789F5C, 0x3EC71DE3A556C734, 0x3EFA01A01A01A01A
        dq 0x3F2A01A01A01A01A, 0x3F56C16C16C16C17, 0x3F81111111111111
        dq 0x3FA5555555555555, 0x3FC5555555555555, 0x3FE0000000000000
        dq 0x3FF0000000000000, 0x3FF0000000000000

        section .text

; xmm0 = e ** xmm0, as 2 ** k * e ** r with |r| <= ln(2) / 2.
; Clobbers rax, rcx, rdx, xmm1 and xmm2.
exp:
        ucomisd xmm0, [exp_max]
        ja      .overflow
        ucomisd xmm0, [exp_min]
        jb      .underflow
        movsd   xmm1, xmm0
        mulsd   xmm1, [inv_ln2]
        cvtsd2si rax, xmm1              ; k
        cvtsi2sd xmm1, rax
        movsd   xmm2, xmm1
        mulsd   xmm2, [ln2_hi]
        subsd   xmm0, xmm2
        mulsd   xmm1, [ln2_lo]
        subsd   xmm0, xmm1              ; r
        lea     rcx, [exp_series]
        movsd   xmm1, [rcx]
        mov     edx, 13
.series:
        add     rcx, 8
        mulsd   xmm1, xmm0
        addsd   xmm1, [rcx]
        dec     edx
        jnz     .series
        add     rax, 1023
        shl     rax, 52
        movq    xmm0, rax               ; 2 ** k
        mulsd   xmm0, xmm1
        ret
.overflow:
        movsd   xmm0, [infinity]
        ret
.underflow:
        xorpd   xmm0, xmm0
        ret

; xmm0 = 1 / (1 + e ** -xmm0). Clobbers rax, rcx, rdx, xmm1 and xmm2.
sigmoid:
        xorpd   xmm0, [sign_mask]
        call    exp
        addsd   xmm0, [one]
        movsd   xmm1, [one]
        divsd   xmm1, xmm0
        movsd   xmm0, xmm1
        ret

; Fills r14d doubles at rbx with rand() - 0.5, where r13 is rand.
%macro RANDOMIZE 0
%%next:
        test    r14d, r14d
        jz      %%done
        call    r13
        subsd   xmm0, [half]
        movsd   [rbx], xmm0
        add     rbx, 8
        dec     r14d
        jmp     %%next
%%done:
%endmacro

network_init:
        push    rbx
        push    r12
        push    r13
        push    r14
        push    r15
        mov     r12, rdi
        mov     r13, rsi
        mov     r14d, [r12 + NET_N_INPUTS]
        imul    r14d, [r12 + NET_N_HIDDEN]
        mov     rbx, [r12 + NET_WEIGHTS_HIDDEN]
        RANDOMIZE
        mov     r14d, [r12 + NET_N_HIDDEN]
        imul    r14d, [r12 + NET_N_OUTPUTS]
        mov     rbx, [r12 + NET_WEIGHTS_OUTPUT]
        RANDOMIZE
        xor     eax, eax
        mov     rdi, [r12 + NET_BIASES_HIDDEN]
        mov     ecx, [r12 + NET_N_HIDDEN]
        rep stosq
        mov     rdi, [r12 + NET_BIASES_OUTPUT]
        mov     ecx, [r12 + NET_N_OUTPUTS]
        rep stosq
        pop     r15
        pop     r14
        pop     r13
        pop     r12
        pop     rbx
        ret

; One layer: for each column c, out[c] = sigmoid(sum of in[r] * w[r][c],
; plus bias[c]). %1 = the inputs, then the offsets of the weights, biases,
; outputs, number of rows and number of columns.
%macro LAYER 6
        mov     r13, %1
        xor     r14d, r14d              ; c
%%column:
        cmp     r14d, [r12 + %6]
        jae     %%done
        xorpd   xmm0, xmm0
        mov     rbx, [r12 + %2]
        lea     rbx, [rbx + r14 * 8]
        mov     ecx, [r12 + %6]
        shl     rcx, 3                  ; bytes per row
        xor     r15d, r15d              ; r
%%row:
        cmp     r15d, [r12 + %5]
        jae     %%sum
        movsd   xmm1, [r13 + r15 * 8]
        mulsd   xmm1, [rbx]
        addsd   xmm0, xmm1
        add     rbx, rcx
        inc     r15d
        jmp     %%row
%%sum:
        mov     rax, [r12 + %3]
        addsd   xmm0, [rax + r14 * 8]
        call    sigmoid
        mov     rax, [r12 + %4]
        movsd   [rax + r14 * 8], xmm0
        inc     r14d
        jmp     %%column
%%done:
%endmacro

network_predict:
        push    rbx
        push    r12
        push    r13
        push    r14
        push    r15
        mov     r12, rdi
        LAYER   rsi, NET_WEIGHTS_HIDDEN, NET_BIASES_HIDDEN, NET_HIDDEN, NET_N_INPUTS, NET_N_HIDDEN
        LAYER   [r12 + NET_HIDDEN], NET_WEIGHTS_OUTPUT, NET_BIASES_OUTPUT, NET_OUTPUT, NET_N_HIDDEN, NET_N_OUTPUTS
        pop     r15
        pop     r14
        pop     r13
        pop     r12
        pop     rbx
        ret

; One step of stochastic gradient descent (backpropagation).
network_train:
        push    rbx
        push    r12
        push    r13
        push    r14
        push    r15
        sub     rsp, 16
        movsd   [rsp], xmm0             ; learning rate
        mov     r12, rdi
        mov     r13, rsi                ; input
        mov     r14, rdx                ; target
        call    network_predict

        ; grad_output[c] = (output[c] - target[c]) * output[c] * (1 - output[c])
        mov     r8, [r12 + NET_OUTPUT]
        mov     r9, [r12 + NET_GRAD_OUTPUT]
        mov     ecx, [r12 + NET_N_OUTPUTS]
        xor     eax, eax
.grad_output:
        cmp     eax, ecx
        jae     .grad_output_done
        movsd   xmm0, [r8 + rax * 8]
        movsd   xmm1, xmm0
        subsd   xmm1, [r14 + rax * 8]
        movsd   xmm2, [one]
        subsd   xmm2, xmm0
        mulsd   xmm0, xmm2
        mulsd   xmm1, xmm0
        movsd   [r9 + rax * 8], xmm1
        inc     eax
        jmp     .grad_output
.grad_output_done:

        ; grad_hidden[r] = sum of grad_output[c] * weights_output[r][c],
        ; times hidden[r] * (1 - hidden[r])
        mov     r8, [r12 + NET_HIDDEN]
        mov     r10, [r12 + NET_GRAD_HIDDEN]
        mov     r11, [r12 + NET_WEIGHTS_OUTPUT]
        xor     eax, eax
.grad_hidden:
        cmp     eax, [r12 + NET_N_HIDDEN]
        jae     .grad_hidden_done
        xorpd   xmm0, xmm0
        xor     edx, edx
.grad_hidden_sum:
        cmp     edx, ecx
        jae     .grad_hidden_sum_done
        movsd   xmm1, [r9 + rdx * 8]
        mulsd   xmm1, [r11 + rdx * 8]
        addsd   xmm0, xmm1
        inc     edx
        jmp     .grad_hidden_sum
.grad_hidden_sum_done:
        movsd   xmm1, [r8 + rax * 8]
        movsd   xmm2, [one]
        subsd   xmm2, xmm1
        mulsd   xmm1, xmm2
        mulsd   xmm0, xmm1
        movsd   [r10 + rax * 8], xmm0
        lea     r11, [r11 + rcx * 8]
        inc     eax
        jmp     .grad_hidden
.grad_hidden_done:

        ; weights_output[r][c] -= rate * grad_output[c] * hidden[r]
        mov     r11, [r12 + NET_WEIGHTS_OUTPUT]
        xor     eax, eax
.update_output:
        cmp     eax, [r12 + NET_N_HIDDEN]
        jae     .update_output_done
        xor     edx, edx
.update_output_row:
        cmp     edx, ecx
        jae     .update_output_next
        movsd   xmm0, [rsp]
        mulsd   xmm0, [r9 + rdx * 8]
        mulsd   xmm0, [r8 + rax * 8]
        movsd   xmm1, [r11 + rdx * 8]
        subsd   xmm1, xmm0
        movsd   [r11 + rdx * 8], xmm1
        inc     edx
        jmp     .update_output_row
.update_output_next:
        lea     r11, [r11 + rcx * 8]
        inc     eax
        jmp     .update_output
.update_output_done:

        ; weights_hidden[r][c] -= rate * grad_hidden[c] * input[r]
        mov     r11, [r12 + NET_WEIGHTS_HIDDEN]
        mov     ecx, [r12 + NET_N_HIDDEN]
        xor     eax, eax
.update_hidden:
        cmp     eax, [r12 + NET_N_INPUTS]
        jae     .update_hidden_done
        xor     edx, edx
.update_hidden_row:
        cmp     edx, ecx
        jae     .update_hidden_next
        movsd   xmm0, [rsp]
        mulsd   xmm0, [r10 + rdx * 8]
        mulsd   xmm0, [r13 + rax * 8]
        movsd   xmm1, [r11 + rdx * 8]
        subsd   xmm1, xmm0
        movsd   [r11 + rdx * 8], xmm1
        inc     edx
        jmp     .update_hidden_row
.update_hidden_next:
        lea     r11, [r11 + rcx * 8]
        inc     eax
        jmp     .update_hidden
.update_hidden_done:

        ; biases -= rate * gradient
        mov     r11, [r12 + NET_BIASES_OUTPUT]
        mov     ecx, [r12 + NET_N_OUTPUTS]
        xor     eax, eax
.update_biases_output:
        cmp     eax, ecx
        jae     .update_biases_output_done
        movsd   xmm0, [rsp]
        mulsd   xmm0, [r9 + rax * 8]
        movsd   xmm1, [r11 + rax * 8]
        subsd   xmm1, xmm0
        movsd   [r11 + rax * 8], xmm1
        inc     eax
        jmp     .update_biases_output
.update_biases_output_done:
        mov     r11, [r12 + NET_BIASES_HIDDEN]
        mov     ecx, [r12 + NET_N_HIDDEN]
        xor     eax, eax
.update_biases_hidden:
        cmp     eax, ecx
        jae     .update_biases_hidden_done
        movsd   xmm0, [rsp]
        mulsd   xmm0, [r10 + rax * 8]
        movsd   xmm1, [r11 + rax * 8]
        subsd   xmm1, xmm0
        movsd   [r11 + rax * 8], xmm1
        inc     eax
        jmp     .update_biases_hidden
.update_biases_hidden_done:

        add     rsp, 16
        pop     r15
        pop     r14
        pop     r13
        pop     r12
        pop     rbx
        ret
