; Licensed under the MIT License.
;
; Learns to recognize the Semeion handwritten digits.
; Usage: digits <file> <hidden neurons> <epochs> <learning rate>

        default rel
%include "neural.inc"
%include "io.inc"
        extern network_init, network_predict, network_train, simple_rand
        global _start

N_INPUTS    equ 256
N_OUTPUTS   equ 10
MAX_HIDDEN  equ 64
MAX_ITEMS   equ 2000
ITEM_SIZE   equ (N_INPUTS + N_OUTPUTS) * 8
FILE_SIZE   equ 8 * 1024 * 1024

        section .data
network:
        dd N_INPUTS, 0, N_OUTPUTS, 0
        dq weights_hidden, biases_hidden, weights_output, biases_output
        dq hidden, output, grad_hidden, grad_output

        section .rodata
half:       dq 0.5
hundred:    dq 100.0

        section .bss
file_data:      resb FILE_SIZE + 1
items:          resb MAX_ITEMS * ITEM_SIZE      ; inputs, then targets
order:          resd MAX_ITEMS                  ; shuffled item numbers
n_items:        resd 1
epochs:         resd 1
learning_rate:  resq 1
confidence:     resq 1
weights_hidden: resq N_INPUTS * MAX_HIDDEN
biases_hidden:  resq MAX_HIDDEN
weights_output: resq MAX_HIDDEN * N_OUTPUTS
biases_output:  resq N_OUTPUTS
hidden:         resq MAX_HIDDEN
output:         resq N_OUTPUTS
grad_hidden:    resq MAX_HIDDEN
grad_output:    resq N_OUTPUTS

; rsi = the address of item number eax.
%macro ITEM_ADDRESS 0
        imul    rax, rax, ITEM_SIZE
        lea     rsi, [items]
        add     rsi, rax
%endmacro

        section .text
_start:
        cmp     qword [rsp], 5
        jne     usage
        mov     rsi, [rsp + 24]
        call    parse_argument
        cvttsd2si eax, xmm0
        cmp     eax, 1
        jl      bad_hidden
        cmp     eax, MAX_HIDDEN
        jg      bad_hidden
        mov     [network + NET_N_HIDDEN], eax
        mov     rsi, [rsp + 32]
        call    parse_argument
        cvttsd2si eax, xmm0
        mov     [epochs], eax
        mov     rsi, [rsp + 40]
        call    parse_argument
        movsd   [learning_rate], xmm0
        mov     rdi, [rsp + 16]
        call    read_items

        lea     rdi, [network]
        lea     rsi, [simple_rand]
        call    network_init
        xor     eax, eax
        lea     rcx, [order]
.number:
        mov     [rcx + rax * 4], eax
        inc     eax
        cmp     eax, [n_items]
        jb      .number

        xor     r12d, r12d
.epoch:
        cmp     r12d, [epochs]
        jae     .show_one
        call    shuffle
        call    train_all
        call    report_accuracy
        inc     r12d
        jmp     .epoch

.show_one:
        mov     eax, 10
        cmp     eax, [n_items]
        jb      .picked
        mov     eax, [n_items]
        dec     eax
.picked:
        lea     rcx, [order]
        mov     eax, [rcx + rax * 4]
        ITEM_ADDRESS
        mov     r13, rsi
        xor     ebx, ebx
.pixel:
        movsd   xmm0, [r13 + rbx * 8]
        ucomisd xmm0, [half]
        mov     edi, ' '
        jb      .blank
        mov     edi, '*'
.blank:
        call    print_char
        inc     ebx
        test    ebx, 15
        jnz     .same_row
        PRINT   10
.same_row:
        cmp     ebx, N_INPUTS
        jb      .pixel

        lea     rdi, [network]
        mov     rsi, r13
        call    network_predict
        lea     rdi, [output]
        call    argmax
        mov     r12d, eax
        PRINT   "Prediction (output from network for the above input):", 10
        xor     ebx, ebx
.digit:
        lea     edi, [rbx + '0']
        call    print_char
        PRINT   ": "
        lea     rax, [output]
        movsd   xmm0, [rax + rbx * 8]
        mulsd   xmm0, [hundred]
        mov     edi, 6
        mov     esi, 3
        call    print_fixed
        PRINT   " %"
        cmp     ebx, r12d
        jne     .not_best
        PRINT   " <-- best prediction"
.not_best:
        PRINT   10
        inc     ebx
        cmp     ebx, N_OUTPUTS
        jb      .digit
        xor     edi, edi
        call    exit

usage:
        PRINT   "Usage: digits <file> <hidden neurons> <epochs> <learning rate>", 10
        jmp     fail
bad_hidden:
        PRINT   "Hidden neurons must be 1 to 64", 10
        jmp     fail
cannot_read:
        PRINT   "Cannot read the file", 10
        jmp     fail
too_big:
        PRINT   "The file is too large", 10
        jmp     fail
too_many:
        PRINT   "The file has too many items", 10
        jmp     fail
bad_data:
        PRINT   "The file does not look like Semeion data", 10
fail:
        mov     edi, 1
        call    exit

; xmm0 = the number at rsi, which must be the whole argument.
parse_argument:
        call    parse_number
        test    eax, eax
        jz      usage
        cmp     byte [rsi], 0
        jne     usage
        ret

; Reads the file named at rdi into items and n_items. Each item is 256
; pixels and 10 targets, separated by spaces or line breaks.
read_items:
        push    rbx
        push    r12
        push    r13
        push    r14
        push    r15
        mov     eax, 2                  ; open
        xor     esi, esi                ; read only
        xor     edx, edx
        syscall
        test    rax, rax
        js      cannot_read
        mov     r12, rax
        xor     ebx, ebx                ; bytes read
.read:
        mov     edx, FILE_SIZE
        sub     rdx, rbx
        jz      too_big
        xor     eax, eax                ; read
        mov     rdi, r12
        lea     rsi, [file_data]
        add     rsi, rbx
        syscall
        test    rax, rax
        js      cannot_read
        jz      .read_all
        add     rbx, rax
        jmp     .read
.read_all:
        mov     eax, 3                  ; close
        mov     rdi, r12
        syscall
        lea     rsi, [file_data]
        mov     byte [rsi + rbx], 0
        lea     r14, [items]
        xor     r15d, r15d
.item:
        xor     ebx, ebx
.value:
        call    skip_space
        cmp     byte [rsi], 0
        je      .end
        test    ebx, ebx
        jnz     .parse
        cmp     r15d, MAX_ITEMS
        jae     too_many
.parse:
        call    parse_number
        test    eax, eax
        jz      bad_data
        movsd   [r14 + rbx * 8], xmm0
        inc     ebx
        cmp     ebx, N_INPUTS + N_OUTPUTS
        jb      .value
        add     r14, ITEM_SIZE
        inc     r15d
        jmp     .item
.end:
        test    ebx, ebx
        jnz     bad_data
        test    r15d, r15d
        jz      bad_data
        mov     [n_items], r15d
        pop     r15
        pop     r14
        pop     r13
        pop     r12
        pop     rbx
        ret

; Shuffles the item order, as the other implementations do.
shuffle:
        push    rbx
        xor     ebx, ebx
.next:
        cmp     ebx, [n_items]
        jae     .done
        call    simple_rand
        cvtsi2sd xmm1, dword [n_items]
        mulsd   xmm0, xmm1
        cvttsd2si eax, xmm0
        lea     rcx, [order]
        mov     edx, [rcx + rbx * 4]
        mov     r8d, [rcx + rax * 4]
        mov     [rcx + rbx * 4], r8d
        mov     [rcx + rax * 4], edx
        inc     ebx
        jmp     .next
.done:
        pop     rbx
        ret

; Trains on every item once, in the shuffled order.
train_all:
        push    rbx
        xor     ebx, ebx
.next:
        cmp     ebx, [n_items]
        jae     .done
        lea     rcx, [order]
        mov     eax, [rcx + rbx * 4]
        ITEM_ADDRESS
        lea     rdx, [rsi + N_INPUTS * 8]
        lea     rdi, [network]
        movsd   xmm0, [learning_rate]
        call    network_train
        inc     ebx
        jmp     .next
.done:
        pop     rbx
        ret

; eax = the index of the largest of 10 doubles at rdi (the last one on a
; tie), and xmm0 = its value. Clobbers rdx and xmm1.
argmax:
        xor     eax, eax
        movsd   xmm0, [rdi]
        mov     edx, 1
.next:
        cmp     edx, N_OUTPUTS
        jae     .done
        movsd   xmm1, [rdi + rdx * 8]
        ucomisd xmm1, xmm0
        jb      .smaller
        movsd   xmm0, xmm1
        mov     eax, edx
.smaller:
        inc     edx
        jmp     .next
.done:
        ret

; Prints the accuracy and average confidence over all items.
report_accuracy:
        push    rbx
        push    r12
        push    r13
        xor     ebx, ebx
        xor     r12d, r12d              ; correct
        xorpd   xmm0, xmm0
        movsd   [confidence], xmm0
.next:
        cmp     ebx, [n_items]
        jae     .print
        lea     rcx, [order]
        mov     eax, [rcx + rbx * 4]
        ITEM_ADDRESS
        mov     r13, rsi
        lea     rdi, [network]
        call    network_predict
        lea     rdi, [output]
        call    argmax
        addsd   xmm0, [confidence]
        movsd   [confidence], xmm0
        mov     r9d, eax
        lea     rdi, [r13 + N_INPUTS * 8]
        call    argmax
        cmp     eax, r9d
        jne     .wrong
        inc     r12d
.wrong:
        inc     ebx
        jmp     .next
.print:
        PRINT   "accuracy: "
        cvtsi2sd xmm0, r12
        cvtsi2sd xmm1, dword [n_items]
        divsd   xmm0, xmm1
        mulsd   xmm0, [hundred]
        xor     edi, edi
        mov     esi, 3
        call    print_fixed
        PRINT   " % ("
        mov     edi, r12d
        call    print_uint
        PRINT   "/"
        mov     edi, [n_items]
        call    print_uint
        PRINT   "), avg confidence: "
        movsd   xmm0, [confidence]
        cvtsi2sd xmm1, dword [n_items]
        divsd   xmm0, xmm1
        mulsd   xmm0, [hundred]
        xor     edi, edi
        mov     esi, 3
        call    print_fixed
        PRINT   " %", 10
        pop     r13
        pop     r12
        pop     rbx
        ret
