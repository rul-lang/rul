# Software fused multiply-add for x86_64 CPUs without FMA3.
#
# Computes x * y + z with a single round-to-nearest-even, using general purpose
# registers only. NaN results follow the hardware `vfmadd` rules: the first NaN
# among x, y, z (quieted) wins, and invalid operations give the default NaN.
#
#   in:       rdi = x, rsi = y, rdx = z (IEEE-754 binary64 bit patterns)
#   out:      rax
#   clobbers: rax rbx rcx rdx rsi rdi r8-r13, flags
#
# Position independent, no data references, no stack use, falls through at the end.
# The assembled bytes are embedded in `aot_fma.rs`; a test there reassembles this
# file with GNU `as` and compares the two.
    .intel_syntax noprefix
    .text

    mov     r8, rdx                         # r8 = z
    mov     r11, 0x7FF0000000000000
    mov     rax, rdi
    and     rax, r11
    cmp     rax, r11
    je      .Lspecial
    mov     rax, rsi
    and     rax, r11
    cmp     rax, r11
    je      .Lspecial
    mov     rax, r8
    and     rax, r11
    cmp     rax, r11
    je      .Lspecial

    mov     r9, rdi
    xor     r9, rsi
    shr     r9, 63                          # r9 = sign of the product
    mov     rax, rdi
    add     rax, rax
    jz      .Lzero_product
    mov     rax, rsi
    add     rax, rax
    jz      .Lzero_product

    mov     r10, 0x000FFFFFFFFFFFFF
    mov     rcx, rdi                        # decompose x: rbx = mantissa, r12 = exponent
    shr     rcx, 52
    and     ecx, 0x7FF
    mov     rbx, rdi
    and     rbx, r10
    test    ecx, ecx
    jz      .Lx_subnormal
    bts     rbx, 52
    jmp     .Lx_done
.Lx_subnormal:
    mov     ecx, 1
.Lx_done:
    mov     r12d, ecx
    mov     rcx, rsi                        # decompose y: rax = mantissa
    shr     rcx, 52
    and     ecx, 0x7FF
    mov     rax, rsi
    and     rax, r10
    test    ecx, ecx
    jz      .Ly_subnormal
    bts     rax, 52
    jmp     .Ly_done
.Ly_subnormal:
    mov     ecx, 1
.Ly_done:
    lea     r12d, [r12 + rcx - 2150]        # exponent of the integer product
    mul     rbx                             # rdx:rax = exact product (at most 106 bits)

    # Normalize the product so that its top bit is bit 125.
    test    rdx, rdx
    jz      .Lp_low
    bsr     rcx, rdx
    add     ecx, 64
    jmp     .Lp_msb
.Lp_low:
    bsr     rcx, rax
.Lp_msb:
    neg     ecx
    add     ecx, 125                        # left shift, 20..125
    sub     r12d, ecx
    cmp     ecx, 64
    jb      .Lp_short
    mov     rdx, rax
    xor     eax, eax
    sub     ecx, 64
    shl     rdx, cl
    jmp     .Lp_done
.Lp_short:
    shld    rdx, rax, cl
    shl     rax, cl
.Lp_done:
    mov     r11, rdx                        # A = r11:r10, exponent r12d, sign r9
    mov     r10, rax

    mov     rax, r8
    add     rax, rax
    jz      .Lround                         # z is zero: round the product alone

    mov     rcx, r8                         # decompose z
    shr     rcx, 52
    and     ecx, 0x7FF
    mov     rax, 0x000FFFFFFFFFFFFF
    and     rax, r8
    test    ecx, ecx
    jz      .Lz_subnormal
    bts     rax, 52
    jmp     .Lz_done
.Lz_subnormal:
    mov     ecx, 1
.Lz_done:
    lea     r13d, [rcx - 1075]
    bsr     rcx, rax
    neg     ecx
    add     ecx, 125                        # left shift, 73..125
    sub     r13d, ecx
    sub     ecx, 64
    shl     rax, cl
    mov     rdx, rax                        # B = rdx:rax, exponent r13d, sign r8
    xor     eax, eax
    shr     r8, 63

    # Keep the operand with the larger magnitude in A.
    cmp     r13d, r12d
    jg      .Lswap
    jl      .Lordered
    cmp     rdx, r11
    ja      .Lswap
    jb      .Lordered
    cmp     rax, r10
    jbe     .Lordered
.Lswap:
    xchg    rdx, r11
    xchg    rax, r10
    xchg    r13d, r12d
    xchg    r8, r9
.Lordered:
    mov     ecx, r12d
    sub     ecx, r13d                       # alignment distance, >= 0
    jz      .Laligned
    cmp     ecx, 128
    jb      .Lalign_in_range
    mov     eax, 1                          # B only contributes a sticky bit
    xor     edx, edx
    jmp     .Laligned
.Lalign_in_range:
    xor     esi, esi                        # rsi collects the bits shifted out
    cmp     ecx, 64
    jb      .Lalign_short
    mov     rsi, rax
    mov     rax, rdx
    xor     edx, edx
    sub     ecx, 64
    jz      .Lalign_sticky
.Lalign_short:
    mov     rdi, rax
    shrd    rax, rdx, cl
    shr     rdx, cl
    neg     ecx                             # cl = 64 - distance (mod 64)
    shl     rdi, cl
    or      rsi, rdi
.Lalign_sticky:
    test    rsi, rsi
    jz      .Laligned
    or      rax, 1
.Laligned:
    cmp     r8, r9
    jne     .Lsubtract
    add     r10, rax
    adc     r11, rdx
    jmp     .Lround
.Lsubtract:
    sub     r10, rax
    sbb     r11, rdx
    mov     rax, r10
    or      rax, r11
    jz      .Ldone                          # exact cancellation gives +0 (rax = 0)

    # Round S = r11:r10, value S * 2^r12d, sign r9. S is not zero.
.Lround:
    test    r11, r11
    jz      .Ls_low
    bsr     rcx, r11
    add     ecx, 64
    jmp     .Ls_msb
.Ls_low:
    bsr     rcx, r10
.Ls_msb:
    lea     ebx, [r12 + rcx + 1022]         # exponent field minus one
    test    ebx, ebx
    js      .Lsubnormal_result
    sub     ecx, 52                         # right shift for a normal result
    jmp     .Lshift
.Lsubnormal_result:
    xor     ebx, ebx
    mov     ecx, -1074
    sub     ecx, r12d
.Lshift:
    test    ecx, ecx
    jg      .Lshift_right
    neg     ecx
    mov     rax, r10
    shl     rax, cl
    jmp     .Lpack
.Lshift_right:
    xor     eax, eax
    cmp     ecx, 127
    jg      .Lpack                          # below half of the smallest subnormal
    dec     ecx                             # keep one guard bit
    xor     esi, esi
    cmp     ecx, 64
    jb      .Lg_short
    mov     rsi, r10
    mov     r10, r11
    xor     r11d, r11d
    sub     ecx, 64
.Lg_short:
    mov     rdi, r10
    shrd    r10, r11, cl
    mov     rdx, -1
    shl     rdx, cl
    not     rdx                             # mask of the cl low bits
    and     rdi, rdx
    or      rsi, rdi                        # rsi != 0 means sticky
    mov     rax, r10
    shr     rax, 1                          # rax = truncated mantissa
    test    r10b, 1
    jz      .Lpack
    test    rsi, rsi
    jnz     .Lround_up
    test    al, 1
    jz      .Lpack
.Lround_up:
    inc     rax
.Lpack:
    shl     rbx, 52
    add     rax, rbx                        # a mantissa carry moves into the exponent
    mov     rdx, 0x7FF0000000000000
    cmp     rax, rdx
    jb      .Lsign
    mov     rax, rdx                        # overflow to infinity
.Lsign:
    shl     r9, 63
    or      rax, r9
    jmp     .Ldone

.Lzero_product:                             # r9 = product sign, r8 = z
    mov     rax, r8
    add     rax, rax
    jnz     .Lreturn_z
    mov     rax, r9
    shl     rax, 63
    and     rax, r8                         # -0 only when both are -0
    jmp     .Ldone
.Lreturn_z:
    mov     rax, r8
    jmp     .Ldone

.Lspecial:                                  # at least one operand is inf or NaN
    mov     r10, 0xFFE0000000000000
    mov     rax, rdi
    add     rax, rax
    cmp     rax, r10
    mov     rax, rdi
    ja      .Lquiet
    mov     rax, rsi
    add     rax, rax
    cmp     rax, r10
    mov     rax, rsi
    ja      .Lquiet
    mov     rax, r8
    add     rax, rax
    cmp     rax, r10
    mov     rax, r8
    ja      .Lquiet
    mov     rax, rdi
    add     rax, rax
    cmp     rax, r10
    je      .Linf_product                   # x is infinite
    mov     rax, rsi
    add     rax, rax
    cmp     rax, r10
    je      .Linf_product                   # y is infinite
    mov     rax, r8                         # only z is infinite
    jmp     .Ldone
.Linf_product:
    mov     rax, rdi
    add     rax, rax
    jz      .Linvalid                       # 0 * inf
    mov     rax, rsi
    add     rax, rax
    jz      .Linvalid
    mov     rax, rdi
    xor     rax, rsi
    shr     rax, 63
    shl     rax, 63
    or      rax, r11                        # signed infinity of the product
    mov     rdx, r8
    add     rdx, rdx
    cmp     rdx, r10
    jne     .Ldone
    cmp     rax, r8
    je      .Ldone
.Linvalid:                                  # inf - inf, 0 * inf
    mov     rax, 0xFFF8000000000000
    jmp     .Ldone
.Lquiet:
    bts     rax, 51
.Ldone:
