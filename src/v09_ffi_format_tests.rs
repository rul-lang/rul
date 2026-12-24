//! Milestone 5a (`v0.9`) Test Suite: `CAP_FFI`, Section 5c (`RLFF` v1),
//! Bounds- & Typestate-Checked FFI Opcodes (`FfiBuf = 0x91`, `FfiCall = 0x92`),
//! Single-Pass $O(N)$ Verifier Trust-Boundary Enforcement, and Multi-Module Linking.

use crate::aot::compile_to_elf64_bytes;
use crate::bytecode::{
    FfiBufMode, FfiImport, FfiMetadata, FfiParamKind, FfiRetKind, NodeFrame, Opcode,
    RulFormatError, RulProgram, CAP_DIVERGE, CAP_FFI, CAP_NONE, CAP_OS_IO_MASK, CAP_TASK,
    FFI_META_MAGIC, MAX_FFI_META_BYTES,
};
use crate::engine::{execute_tier0_interpreter, ExecError};
use crate::linker::{link_modules, LinkError, LinkOptions};
use crate::transpiler::{assemble_rul, disassemble_rl, program_to_rul};
use crate::verifier::{verify_module, verify_program, VerifyErrorKind};

fn make_import(
    lib_idx: u16,
    sym: &str,
    params_slice: &[FfiParamKind],
    ret: FfiRetKind,
) -> FfiImport {
    let mut params = [FfiParamKind::I64; 6];
    for (dst, &src) in params.iter_mut().zip(params_slice.iter()) {
        *dst = src;
    }
    FfiImport {
        lib_idx,
        sym: sym.to_owned(),
        arity: u8::try_from(params_slice.len()).unwrap_or(0),
        params,
        ret,
        import_flags: 0,
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "AC-1 thoroughly validates CAP_FFI, 105-opcode ISA, RLFF v1 codec, hash domain separation, negative wire corruption, and lossless .rul round-trip"
)]
fn test_v09_ffi_section5c_codec_hash_and_rul_roundtrip() -> Result<(), String> {
    // 1. Capability bit layout and 105-opcode ISA numbering.
    assert_eq!(CAP_FFI, 0x400);
    assert_ne!(CAP_OS_IO_MASK & CAP_FFI, 0);
    assert_eq!(CAP_OS_IO_MASK & CAP_TASK, 0);
    assert_eq!(Opcode::FfiBuf as u8, 0x91);
    assert_eq!(Opcode::FfiCall as u8, 0x92);
    assert_eq!(Opcode::from_u8(0x91), Ok(Opcode::FfiBuf));
    assert_eq!(Opcode::from_u8(0x92), Ok(Opcode::FfiCall));
    assert!(Opcode::FfiBuf.is_ffi_op());
    assert!(Opcode::FfiCall.is_ffi_op());
    assert!(Opcode::FfiBuf.is_structured_or_local());
    assert!(Opcode::FfiCall.is_structured_or_local());
    assert!(!Opcode::SysCpuCount.is_ffi_op());

    let total_opcodes = (0u8..=u8::MAX)
        .filter(|&b| Opcode::from_u8(b).is_ok())
        .count();
    assert_eq!(total_opcodes, 105, "v0.9 ISA must have exactly 105 opcodes");

    // 2. Empty ffi_meta preserves exact v0.8.0 binary layout and graph_hash.
    let v08_rul = "\
cap 0x0
node $a = ConstI64 i64x1 const_i64=40
node $b = ConstI64 i64x1 const_i64=2
node $s = Add i64x1 a=$a b=$b
output $s
";
    let p_empty = assemble_rul(v08_rul).map_err(|e| format!("assemble empty ffi: {e}"))?;
    assert!(p_empty.ffi_meta.is_empty());
    let bytes_empty = p_empty.to_rl_bytes();
    assert_eq!(bytes_empty.get(48..64), Some([0u8; 16].as_slice()));
    let decoded_empty =
        RulProgram::from_rl_bytes(&bytes_empty).map_err(|e| format!("decode empty: {e}"))?;
    assert_eq!(decoded_empty, p_empty);

    // Non-zero trailing reserved byte in RulHeader[52..64] must fail with InvalidReservedHeader.
    for byte_pos in 52..64 {
        let mut corrupted = bytes_empty.clone();
        if let Some(b) = corrupted.get_mut(byte_pos) {
            *b = 0x5A;
        }
        assert_eq!(
            RulProgram::from_rl_bytes(&corrupted),
            Err(RulFormatError::InvalidReservedHeader),
            "header byte {byte_pos} must be rejected as non-zero reserved"
        );
    }

    // 3. Full RLFF v1 encode/decode covering canonical SONAMEs, 0..=6 arities, all param & ret kinds.
    let meta = FfiMetadata {
        libs: vec![
            "libc.so.6".to_owned(),
            "libsqlite3.so.0".to_owned(),
            "libcrypto.so.3".to_owned(),
            "libm.so.6".to_owned(),
        ],
        imports: vec![
            make_import(0, "getpid", &[], FfiRetKind::I64),
            make_import(0, "strlen", &[FfiParamKind::PtrNul], FfiRetKind::I64),
            make_import(
                1,
                "sqlite3_open_v2",
                &[
                    FfiParamKind::PtrNul,
                    FfiParamKind::PtrMut,
                    FfiParamKind::I64,
                    FfiParamKind::PtrRo,
                ],
                FfiRetKind::I64,
            ),
            make_import(
                2,
                "EVP_Digest",
                &[
                    FfiParamKind::PtrRo,
                    FfiParamKind::I64,
                    FfiParamKind::PtrMut,
                    FfiParamKind::PtrMut,
                    FfiParamKind::I64,
                    FfiParamKind::I64,
                ],
                FfiRetKind::I64,
            ),
            make_import(
                3,
                "fma",
                &[FfiParamKind::F64, FfiParamKind::F64, FfiParamKind::F64],
                FfiRetKind::F64,
            ),
            make_import(0, "srand", &[FfiParamKind::I64], FfiRetKind::Void),
        ],
    };
    let wire = meta.to_bytes().map_err(|e| format!("encode RLFF: {e}"))?;
    assert_eq!(wire.get(0..4), Some(FFI_META_MAGIC.as_slice()));
    assert_eq!(wire.get(4), Some(&1));
    assert_eq!(wire.get(5), Some(&0));
    assert_eq!(wire.get(6..8), Some(&4u16.to_le_bytes()[..]));
    assert_eq!(wire.get(8..10), Some(&6u16.to_le_bytes()[..]));
    assert_eq!(wire.get(10..12), Some(&[0u8, 0u8][..]));
    let decoded_meta = FfiMetadata::from_bytes(&wire).map_err(|e| format!("decode RLFF: {e}"))?;
    assert_eq!(decoded_meta, meta);

    // 4. Hash domain separation (0xD7) and Section 5c header length encoding.
    let mut p_with_ffi = p_empty.clone();
    p_with_ffi.capability_mask = CAP_FFI;
    p_with_ffi.ffi_meta = wire.clone();
    assert_ne!(
        p_with_ffi.compute_graph_hash(),
        p_empty.compute_graph_hash(),
        "non-empty Section 5c must change graph_hash via 0xD7 domain separation"
    );
    let ffi_rl_bytes = p_with_ffi.to_rl_bytes();
    let expected_len_bytes = u32::try_from(wire.len()).unwrap_or(0).to_le_bytes();
    assert_eq!(
        ffi_rl_bytes.get(48..52),
        Some(expected_len_bytes.as_slice())
    );
    assert_eq!(ffi_rl_bytes.get(52..64), Some([0u8; 12].as_slice()));
    assert_eq!(
        RulProgram::from_rl_bytes(&ffi_rl_bytes),
        Ok(p_with_ffi.clone())
    );

    // Flipping a byte inside Section 5c must fail HashMismatch.
    let mut flipped = ffi_rl_bytes.clone();
    if let Some(last) = flipped.last_mut() {
        *last ^= 0x01;
    }
    assert!(matches!(
        RulProgram::from_rl_bytes(&flipped),
        Err(RulFormatError::HashMismatch { .. })
    ));

    // Oversized ffi_meta_bytes (> MAX_FFI_META_BYTES) in header must fail SectionTooLarge.
    let mut oversized = ffi_rl_bytes.clone();
    if let Some(dst) = oversized.get_mut(48..52) {
        dst.copy_from_slice(&(MAX_FFI_META_BYTES + 1).to_le_bytes());
    }
    assert_eq!(
        RulProgram::from_rl_bytes(&oversized),
        Err(RulFormatError::SectionTooLarge)
    );

    // 5. Lossless `.rul` <-> `.rl` round-trip covering `cap FFI`, `ffi`, `FfiBuf`, `FfiCall`, `CallArg(proof=1)`, and `disassemble_rl`.
    let rul_src = r#"
cap FFI
ffi 0 lib="libc.so.6" sym="getpid" params=none ret=i64
ffi 1 lib="libc.so.6" sym="strlen" params=ptr_nul ret=i64
ffi 2 lib="libm.so.6" sym="fma" params=f64,f64,f64 ret=f64
ffi 3 lib="libcrypto.so.3" sym="EVP_Digest" params=ptr_ro,i64,ptr_mut,ptr_mut,i64,i64 ret=i64
ffi 4 lib="libc.so.6" sym="srand" params=i64 ret=void
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=0 hi=64 witness=u8:plain
proof 3 rule=region_decl target=2 lo=0 hi=16 witness=i64:plain
proof 4 rule=func_sig target=0 lo=0 hi=0 witness=i64
node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $len8 = ConstI64 i64x1 const_i64=8
node $len1 = ConstI64 i64x1 const_i64=1
node $fa = ConstF64 f64x1 const=2.0
node $fb = ConstF64 f64x1 const=3.0
node $fc = ConstF64 f64x1 const=4.0
node $pid = FfiCall i64x1 a=0 b=none c=none d=none
node $l0 = RegionLease u8x1 a=0 b=0
node $bnul = FfiBuf i64x1 a=0 b=ptr_nul c=$z d=$len8
node $slen = FfiCall i64x1 a=1 b=$bnul c=none d=none
node $bro = FfiBuf i64x1 a=0 b=ptr_ro c=$z d=$len8
node $bmut1 = FfiBuf i64x1 a=1 b=ptr_mut c=$z d=$len8
node $bmut2 = FfiBuf i64x1 a=2 b=ptr_mut c=$z d=$len1
node $ca = CallArg i64x1 proof=1 a=$bmut2 b=$z c=$z
node $dig = FfiCall i64x1 a=3 b=$bro c=$len8 d=$bmut1
node $u0 = RegionEndLease u8x1 a=0 b=0
node $fv = FfiCall f64x1 a=2 b=$fa c=$fb d=$fc
node $vv = FfiCall i64x1 a=4 b=$pid c=none d=none
node $sum1 = Add i64x1 a=$pid b=$slen
node $sum2 = Add i64x1 a=$sum1 b=$dig
node $sum3 = Add i64x1 a=$sum2 b=$vv
node $ret = Return i64x1 a=$sum3 b=0
node $end = End i64x1 a=0 b=0
output $f0
"#;
    let p1 = assemble_rul(rul_src).map_err(|e| format!("assemble rul_src: {e}"))?;
    verify_program(&p1).map_err(|e| format!("verify rul_src: {e}"))?;
    let b1 = p1.to_rl_bytes();
    let p1_dec = RulProgram::from_rl_bytes(&b1).map_err(|e| format!("decode b1: {e}"))?;
    assert_eq!(p1_dec, p1);
    let rul_decompiled = program_to_rul(&p1_dec);
    assert!(rul_decompiled.contains("ffi 0 lib=\"libc.so.6\" sym=\"getpid\" params=none ret=i64"));
    assert!(rul_decompiled.contains("ffi 3 lib=\"libcrypto.so.3\" sym=\"EVP_Digest\" params=ptr_ro,i64,ptr_mut,ptr_mut,i64,i64 ret=i64"));
    assert!(rul_decompiled.contains("FfiBuf"));
    assert!(rul_decompiled.contains("FfiCall"));
    let p2 = assemble_rul(&rul_decompiled).map_err(|e| format!("reassemble rul: {e}"))?;
    assert_eq!(
        p2.to_rl_bytes(),
        b1,
        ".rul <-> .rl round-trip must be byte-for-byte identical"
    );

    let disasm = disassemble_rl(&p1);
    for kw in [
        "FfiMeta=",
        "FFI[0]:",
        "libc.so.6",
        "EVP_Digest",
        "FfiBuf",
        "FfiCall",
    ] {
        assert!(
            disasm.contains(kw),
            "disassemble_rl missing {kw}:\n{disasm}"
        );
    }

    // 6. Negative RLFF v1 wire format checks.
    // 6a. Bad magic.
    let mut bad_magic = wire.clone();
    if let Some(b) = bad_magic.get_mut(3) {
        *b = b'X';
    }
    assert!(matches!(
        FfiMetadata::from_bytes(&bad_magic),
        Err(RulFormatError::InvalidFfiMetadata(_))
    ));

    // 6b. Unsupported version.
    let mut bad_ver = wire.clone();
    if let Some(b) = bad_ver.get_mut(4) {
        *b = 2;
    }
    assert!(matches!(
        FfiMetadata::from_bytes(&bad_ver),
        Err(RulFormatError::InvalidFfiMetadata(_))
    ));

    // 6c. Non-zero reserved header bytes (5, 10, 11).
    for pos in [5usize, 10, 11] {
        let mut bad_res = wire.clone();
        if let Some(b) = bad_res.get_mut(pos) {
            *b = 1;
        }
        assert!(matches!(
            FfiMetadata::from_bytes(&bad_res),
            Err(RulFormatError::InvalidFfiMetadata(_))
        ));
    }

    // 6d. Trailing bytes.
    let mut trailing = wire.clone();
    trailing.push(0);
    assert!(matches!(
        FfiMetadata::from_bytes(&trailing),
        Err(RulFormatError::InvalidFfiMetadata(_))
    ));

    // 6e. Truncated header.
    assert!(matches!(
        FfiMetadata::from_bytes(wire.get(..8).unwrap_or(&[])),
        Err(RulFormatError::InvalidFfiMetadata(_))
    ));

    // 6f. Unsafe library names.
    let long_lib = "a".repeat(129);
    let bad_libs: [&str; 9] = [
        "",
        &long_lib,
        "/lib/x86_64-linux-gnu/libc.so.6",
        "../libc.so.6",
        "lib..so.6",
        ".hidden.so",
        "libc.so\0.6",
        "libc .so.6",
        "libc.so.6\n",
    ];
    for bad_lib in bad_libs {
        let bad_meta = FfiMetadata {
            libs: vec![bad_lib.to_owned()],
            imports: vec![make_import(0, "foo", &[], FfiRetKind::Void)],
        };
        assert!(
            matches!(
                bad_meta.to_bytes(),
                Err(RulFormatError::InvalidFfiMetadata(_))
            ),
            "expected unsafe SONAME {bad_lib:?} to be rejected"
        );
    }

    // 6g. Invalid C symbol identifiers.
    let long_sym = "x".repeat(129);
    let bad_syms: [&str; 7] = [
        "", &long_sym, "9abc", "foo-bar", "foo.bar", "foo bar", "foo$1",
    ];
    for bad_sym in bad_syms {
        let bad_meta = FfiMetadata {
            libs: vec!["libc.so.6".to_owned()],
            imports: vec![make_import(0, bad_sym, &[], FfiRetKind::Void)],
        };
        assert!(
            matches!(
                bad_meta.to_bytes(),
                Err(RulFormatError::InvalidFfiMetadata(_))
            ),
            "expected invalid C symbol {bad_sym:?} to be rejected"
        );
    }

    // 6h. Arity > 6 on wire & in struct.
    let mut bad_arity = make_import(0, "foo", &[], FfiRetKind::Void);
    bad_arity.arity = 7;
    assert!(matches!(
        (FfiMetadata {
            libs: vec!["libc.so.6".to_owned()],
            imports: vec![bad_arity],
        })
        .to_bytes(),
        Err(RulFormatError::InvalidFfiMetadata(_))
    ));

    // 6i. Duplicate (lib, sym) within a single module (both wire and .rul).
    let dup_meta = FfiMetadata {
        libs: vec!["libc.so.6".to_owned()],
        imports: vec![
            make_import(0, "strlen", &[FfiParamKind::PtrNul], FfiRetKind::I64),
            make_import(0, "strlen", &[FfiParamKind::PtrNul], FfiRetKind::I64),
        ],
    };
    assert!(matches!(
        dup_meta.to_bytes(),
        Err(RulFormatError::InvalidFfiMetadata(_))
    ));
    let dup_rul = "\
cap FFI
ffi 0 lib=\"libc.so.6\" sym=\"strlen\" params=ptr_nul ret=i64
ffi 1 lib=\"libc.so.6\" sym=\"strlen\" params=ptr_nul ret=i64
node $z = ConstI64 i64x1 const_i64=0
output $z
";
    assert!(assemble_rul(dup_rul).is_err());

    // 6j. Raw wire with invalid param discriminant & non-zero unused param slot.
    let simple_wire = FfiMetadata {
        libs: vec!["libc.so.6".to_owned()],
        imports: vec![make_import(0, "getpid", &[], FfiRetKind::I64)],
    }
    .to_bytes()
    .map_err(|e| format!("encode simple_wire: {e}"))?;
    // Lib entry: 2 + 9 = 11 bytes -> import starts at 12 + 11 = 23.
    // Import layout: [0..2] lib_idx, [2] arity, [3] ret_kind, [4..10] params[0..6].
    let mut bad_unused_param = simple_wire.clone();
    if let Some(b) = bad_unused_param.get_mut(23 + 4) {
        *b = 2; // non-zero unused param slot for arity 0
    }
    assert!(matches!(
        FfiMetadata::from_bytes(&bad_unused_param),
        Err(RulFormatError::InvalidFfiMetadata(_))
    ));
    let mut bad_ret = simple_wire;
    if let Some(b) = bad_ret.get_mut(23 + 3) {
        *b = 9;
    }
    assert!(matches!(
        FfiMetadata::from_bytes(&bad_ret),
        Err(RulFormatError::InvalidFfiMetadata(_))
    ));

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "AC-2 tests capability gating, Columnar Kernel rejection, TaskSpawn transitive FFI isolation, FfiBuf typestate/non-escaping/aliasing, and Slice 1 execution stubs"
)]
fn test_v09_ffi_verifier_typestate_aliasing_and_task_isolation() -> Result<(), String> {
    // 1. Missing CAP_FFI when ffi_meta is non-empty (even with no FfiCall nodes).
    let no_cap_meta = "\
cap 0x0
ffi 0 lib=\"libc.so.6\" sym=\"getpid\" params=none ret=i64
node $z = ConstI64 i64x1 const_i64=0
output $z
";
    let p_no_cap_meta = assemble_rul(no_cap_meta).map_err(|e| format!("assemble: {e}"))?;
    assert!(matches!(
        verify_program(&p_no_cap_meta).map_err(|e| e.kind),
        Err(VerifyErrorKind::MissingCapability {
            required: CAP_FFI,
            ..
        })
    ));
    assert!(matches!(
        verify_module(&p_no_cap_meta).map_err(|e| e.kind),
        Err(VerifyErrorKind::MissingCapability {
            required: CAP_FFI,
            ..
        })
    ));

    // 2. Missing CAP_FFI on FfiBuf / FfiCall nodes directly.
    let no_cap_buf = "\
cap 0x0
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $b = FfiBuf i64x1 a=0 b=ptr_mut c=$z d=$z
output $z
";
    let p_no_cap_buf = assemble_rul(no_cap_buf).map_err(|e| format!("assemble: {e}"))?;
    assert!(matches!(
        verify_program(&p_no_cap_buf).map_err(|e| e.kind),
        Err(VerifyErrorKind::MissingCapability {
            required: CAP_FFI,
            ..
        })
    ));

    // 3. FfiBuf / FfiCall forbidden inside Columnar Kernel Func.
    let col_kernel_ffi = "\
cap FFI
ffi 0 lib=\"libc.so.6\" sym=\"getpid\" params=none ret=i64
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=f64:plain
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=f64
node $f0 = Func f64x1 a=0 b=0
node $col = RegionColumn f64x8 a=0 b=none
node $pid = FfiCall i64x1 a=0 b=none c=none d=none
node $sum = ReduceSum f64x1 a=$col b=0
node $ret = Return f64x1 a=$sum b=0
node $end = End f64x1 a=0 b=0
output $f0
";
    let p_col = assemble_rul(col_kernel_ffi).map_err(|e| format!("assemble: {e}"))?;
    assert!(matches!(
        verify_program(&p_col).map_err(|e| e.kind),
        Err(VerifyErrorKind::InvalidControlFlow(_))
    ));

    // 4. Shared read-only FFI aliasing (PtrRo + PtrNul on same Leased U8 slot) is ALLOWED,
    //    and main using FFI while spawning a PURE worker is ALLOWED.
    let valid_main_plus_pure_worker = "\
cap FFI|TASK|DIVERGE
ffi 0 lib=\"libc.so.6\" sym=\"memcmp_pair\" params=ptr_ro,ptr_nul,i64 ret=i64
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof 2 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 3 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 4 rule=func_region_effect func=0 slot=none pre=owned post=owned
proof 5 rule=func_region_effect func=1 slot=0 pre=owned post=owned
node $w = Func i64x1 a=0 b=0
node $arg = LocalGet i64x1 a=0 b=0
node $one = ConstI64 i64x1 const_i64=1
node $res = Add i64x1 a=$arg b=$one
node $wret = Return i64x1 a=$res b=0
node $wend = End i64x1 a=0 b=0
node $main = Func i64x1 a=1 b=0
node $z = ConstI64 i64x1 const_i64=0
node $n8 = ConstI64 i64x1 const_i64=8
node $h = TaskSpawn i64x1 a=0 b=$n8 c=none
node $wr = TaskJoin i64x1 a=$h b=0
node $l0 = RegionLease u8x1 a=0 b=0
node $b1 = FfiBuf i64x1 a=0 b=ptr_ro c=$z d=$n8
node $b2 = FfiBuf i64x1 a=0 b=ptr_nul c=$z d=$n8
node $c1 = FfiCall i64x1 a=0 b=$b1 c=$b2 d=$n8
node $c2 = FfiCall i64x1 a=0 b=$b1 c=$b2 d=$n8
node $u0 = RegionEndLease u8x1 a=0 b=0
node $tot = Add i64x1 a=$wr b=$c1
node $tot2 = Add i64x1 a=$tot b=$c2
node $mret = Return i64x1 a=$tot2 b=0
node $mend = End i64x1 a=0 b=0
output $main
";
    let p_ok = assemble_rul(valid_main_plus_pure_worker).map_err(|e| format!("assemble: {e}"))?;
    verify_program(&p_ok).map_err(|e| format!("verify valid_main_plus_pure_worker: {e}"))?;

    // Milestone 5b: AOT compiles to dynamic ELF64, and Tier 0 fails closed on the
    // empty region's out-of-bounds FfiBuf slice before entering any foreign C symbol.
    let (elf_ok, _report) =
        compile_to_elf64_bytes(&p_ok).map_err(|e| format!("AOT compile p_ok: {e}"))?;
    assert!(elf_ok.len() > 120);
    assert!(matches!(
        execute_tier0_interpreter(&p_ok, &[]),
        Err(ExecError::RegionBoundsOutOfRange { .. })
    ));

    // 5. TaskSpawn worker FFI isolation: direct, transitive 2-hop, and via CallIndirect CallTable.
    // 5a. Direct FfiCall in worker.
    let worker_direct_ffi = "\
cap FFI|TASK|DIVERGE
ffi 0 lib=\"libc.so.6\" sym=\"getpid\" params=none ret=i64
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
node $w = Func i64x1 a=0 b=0
node $p = FfiCall i64x1 a=0 b=none c=none d=none
node $wr = Return i64x1 a=$p b=0
node $we = End i64x1 a=0 b=0
node $main = Func i64x1 a=1 b=0
node $h = TaskSpawn i64x1 a=0 b=none c=none
node $j = TaskJoin i64x1 a=$h b=0
node $mr = Return i64x1 a=$j b=0
node $me = End i64x1 a=0 b=0
output $main
";
    let p_w_direct = assemble_rul(worker_direct_ffi).map_err(|e| format!("assemble: {e}"))?;
    assert_eq!(
        verify_program(&p_w_direct).map_err(|e| e.kind),
        Err(VerifyErrorKind::FfiInTaskWorker { func_id: 0 })
    );

    // 5b. Transitive 2-hop: worker (func 1) calls helper (func 0) which calls FfiCall.
    let worker_transitive_ffi = "\
cap FFI|TASK|DIVERGE
ffi 0 lib=\"libc.so.6\" sym=\"getpid\" params=none ret=i64
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 3 rule=func_sig target=2 lo=0 hi=0 witness=i64
node $helper = Func i64x1 a=0 b=0
node $p = FfiCall i64x1 a=0 b=none c=none d=none
node $hr = Return i64x1 a=$p b=0
node $he = End i64x1 a=0 b=0
node $worker = Func i64x1 a=1 b=0
node $r = Call i64x1 a=0 b=none c=none
node $wr = Return i64x1 a=$r b=0
node $we = End i64x1 a=0 b=0
node $main = Func i64x1 a=2 b=0
node $h = TaskSpawn i64x1 a=1 b=none c=none
node $j = TaskJoin i64x1 a=$h b=0
node $mr = Return i64x1 a=$j b=0
node $me = End i64x1 a=0 b=0
output $main
";
    let p_w_trans = assemble_rul(worker_transitive_ffi).map_err(|e| format!("assemble: {e}"))?;
    assert_eq!(
        verify_program(&p_w_trans).map_err(|e| e.kind),
        Err(VerifyErrorKind::FfiInTaskWorker { func_id: 1 })
    );

    // 5c. Transitive via CallIndirect (CallTable containing an FFI-calling function).
    let worker_indirect_ffi = "\
cap FFI|TASK|DIVERGE
ffi 0 lib=\"libc.so.6\" sym=\"getpid\" params=none ret=i64
call_table 0 funcs=0,1
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 4 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 5 rule=func_sig target=3 lo=0 hi=0 witness=i64
node $pure_f = Func i64x1 a=0 b=0
node $c0 = ConstI64 i64x1 const_i64=7
node $r0 = Return i64x1 a=$c0 b=0
node $e0 = End i64x1 a=0 b=0
node $ffi_f = Func i64x1 a=1 b=0
node $p1 = FfiCall i64x1 a=0 b=none c=none d=none
node $r1 = Return i64x1 a=$p1 b=0
node $e1 = End i64x1 a=0 b=0
node $worker = Func i64x1 a=2 b=0
node $idx = ConstI64 i64x1 const_i64=0
node $ci = CallIndirect i64x1 table=0 idx=$idx b=none c=none
node $rw = Return i64x1 a=$ci b=0
node $ew = End i64x1 a=0 b=0
node $main = Func i64x1 a=3 b=0
node $h = TaskSpawn i64x1 a=2 b=none c=none
node $j = TaskJoin i64x1 a=$h b=0
node $rm = Return i64x1 a=$j b=0
node $em = End i64x1 a=0 b=0
output $main
";
    let p_w_ind = assemble_rul(worker_indirect_ffi).map_err(|e| format!("assemble: {e}"))?;
    assert_eq!(
        verify_program(&p_w_ind).map_err(|e| e.kind),
        Err(VerifyErrorKind::FfiInTaskWorker { func_id: 2 })
    );

    // 6. FfiBuf typestate, element type, role, and non-escaping enforcement.
    // 6a. PtrRo requires Leased (Owned must fail).
    let ptr_ro_on_owned = "\
cap FFI
ffi 0 lib=\"libc.so.6\" sym=\"strlen\" params=ptr_ro ret=i64
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $b = FfiBuf i64x1 a=0 b=ptr_ro c=$z d=$z
node $r = FfiCall i64x1 a=0 b=$b c=none d=none
output $r
";
    assert!(matches!(
        verify_program(&assemble_rul(ptr_ro_on_owned).map_err(|e| e.to_string())?)
            .map_err(|e| e.kind),
        Err(VerifyErrorKind::RegionTypestateMismatch { .. })
    ));

    // 6b. PtrNul requires U8 (I64 must fail).
    let ptr_nul_on_i64 = "\
cap FFI
ffi 0 lib=\"libc.so.6\" sym=\"strlen\" params=ptr_nul ret=i64
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=i64:plain
node $z = ConstI64 i64x1 const_i64=0
node $l = RegionLease i64x1 a=0 b=0
node $b = FfiBuf i64x1 a=0 b=ptr_nul c=$z d=$z
node $r = FfiCall i64x1 a=0 b=$b c=none d=none
node $u = RegionEndLease i64x1 a=0 b=0
output $r
";
    assert!(matches!(
        verify_program(&assemble_rul(ptr_nul_on_i64).map_err(|e| e.to_string())?)
            .map_err(|e| e.kind),
        Err(VerifyErrorKind::ElementTypeMismatch { .. })
    ));

    // 6c. PtrMut forbids Input role.
    let ptr_mut_on_input = "\
cap FFI
ffi 0 lib=\"libc.so.6\" sym=\"fill\" params=ptr_mut ret=void
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:input
node $z = ConstI64 i64x1 const_i64=0
node $b = FfiBuf i64x1 a=0 b=ptr_mut c=$z d=$z
node $r = FfiCall i64x1 a=0 b=$b c=none d=none
output $r
";
    assert!(matches!(
        verify_program(&assemble_rul(ptr_mut_on_input).map_err(|e| e.to_string())?)
            .map_err(|e| e.kind),
        Err(VerifyErrorKind::InvalidFfiUse(_))
    ));

    // 6d. PtrMut forbids F64 element type.
    let ptr_mut_on_f64 = "\
cap FFI
ffi 0 lib=\"libc.so.6\" sym=\"fill\" params=ptr_mut ret=void
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=f64:plain
node $z = ConstI64 i64x1 const_i64=0
node $b = FfiBuf i64x1 a=0 b=ptr_mut c=$z d=$z
node $r = FfiCall i64x1 a=0 b=$b c=none d=none
output $r
";
    assert!(matches!(
        verify_program(&assemble_rul(ptr_mut_on_f64).map_err(|e| e.to_string())?)
            .map_err(|e| e.kind),
        Err(VerifyErrorKind::ElementTypeMismatch { .. })
    ));

    // 6e. PtrMut forbids Leased region.
    let ptr_mut_on_leased = "\
cap FFI
ffi 0 lib=\"libc.so.6\" sym=\"fill\" params=ptr_mut ret=void
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $l = RegionLease u8x1 a=0 b=0
node $b = FfiBuf i64x1 a=0 b=ptr_mut c=$z d=$z
node $r = FfiCall i64x1 a=0 b=$b c=none d=none
node $u = RegionEndLease u8x1 a=0 b=0
output $r
";
    assert!(matches!(
        verify_program(&assemble_rul(ptr_mut_on_leased).map_err(|e| e.to_string())?)
            .map_err(|e| e.kind),
        Err(VerifyErrorKind::MutationUnderLiveLease { slot: 0 })
    ));

    // 6f. PtrMut allows Output U8 region.
    let ptr_mut_on_output = "\
cap FFI
ffi 0 lib=\"libc.so.6\" sym=\"fill\" params=ptr_mut ret=void
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:output
node $z = ConstI64 i64x1 const_i64=0
node $b = FfiBuf i64x1 a=0 b=ptr_mut c=$z d=$z
node $r = FfiCall i64x1 a=0 b=$b c=none d=none
output $r
";
    verify_program(&assemble_rul(ptr_mut_on_output).map_err(|e| e.to_string())?)
        .map_err(|e| format!("PtrMut on Output U8 should succeed: {e}"))?;

    // 6g. FfiBuf escaping into LocalSet, Return, BrIf, Add, or output_node must all fail.
    let escape_local = "\
cap FFI
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $b = FfiBuf i64x1 a=0 b=ptr_mut c=$z d=$z
node $ls = LocalSet i64x1 a=0 b=$b
output $z
";
    assert!(matches!(
        verify_program(&assemble_rul(escape_local).map_err(|e| e.to_string())?).map_err(|e| e.kind),
        Err(VerifyErrorKind::InvalidFfiUse(_))
    ));

    let escape_return = "\
cap FFI
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
node $f = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $b = FfiBuf i64x1 a=0 b=ptr_mut c=$z d=$z
node $r = Return i64x1 a=$b b=0
node $e = End i64x1 a=0 b=0
output $f
";
    assert!(matches!(
        verify_program(&assemble_rul(escape_return).map_err(|e| e.to_string())?)
            .map_err(|e| e.kind),
        Err(VerifyErrorKind::InvalidFfiUse(_))
    ));

    let escape_branch = "\
cap FFI
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $b = FfiBuf i64x1 a=0 b=ptr_mut c=$z d=$z
node $blk = Block i64x1 a=0 b=0
node $br = BrIf i64x1 a=$b b=0
node $end = End i64x1 a=0 b=0
output $z
";
    assert!(matches!(
        verify_program(&assemble_rul(escape_branch).map_err(|e| e.to_string())?)
            .map_err(|e| e.kind),
        Err(VerifyErrorKind::InvalidFfiUse(_))
    ));

    let escape_output = "\
cap FFI
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $b = FfiBuf i64x1 a=0 b=ptr_mut c=$z d=$z
output $b
";
    assert!(matches!(
        verify_program(&assemble_rul(escape_output).map_err(|e| e.to_string())?)
            .map_err(|e| e.kind),
        Err(VerifyErrorKind::InvalidFfiUse(_))
    ));

    // 6h. FfiBuf invalidated before FfiCall: EndLease, Grow, and Drop+New.
    let stale_after_end_lease = "\
cap FFI
ffi 0 lib=\"libc.so.6\" sym=\"strlen\" params=ptr_ro ret=i64
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $l = RegionLease u8x1 a=0 b=0
node $b = FfiBuf i64x1 a=0 b=ptr_ro c=$z d=$z
node $u = RegionEndLease u8x1 a=0 b=0
node $r = FfiCall i64x1 a=0 b=$b c=none d=none
output $r
";
    assert!(matches!(
        verify_program(&assemble_rul(stale_after_end_lease).map_err(|e| e.to_string())?)
            .map_err(|e| e.kind),
        Err(VerifyErrorKind::RegionTypestateMismatch { .. })
    ));

    let stale_after_grow = "\
cap FFI
ffi 0 lib=\"libc.so.6\" sym=\"fill\" params=ptr_mut ret=void
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $b = FfiBuf i64x1 a=0 b=ptr_mut c=$z d=$z
node $g = RegionGrow i64x1 a=0 b=$one
node $r = FfiCall i64x1 a=0 b=$b c=none d=none
output $r
";
    assert!(matches!(
        verify_program(&assemble_rul(stale_after_grow).map_err(|e| e.to_string())?)
            .map_err(|e| e.kind),
        Err(VerifyErrorKind::InvalidFfiUse(_))
    ));

    let stale_after_drop_new = "\
cap FFI
ffi 0 lib=\"libc.so.6\" sym=\"fill\" params=ptr_mut ret=void
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $n8 = ConstI64 i64x1 const_i64=8
node $b = FfiBuf i64x1 a=0 b=ptr_mut c=$z d=$n8
node $dr = RegionDrop u8x1 a=0 b=0
node $rn = RegionNew u8x1 a=0 b=$n8
node $r = FfiCall i64x1 a=0 b=$b c=none d=none
output $r
";
    assert!(matches!(
        verify_program(&assemble_rul(stale_after_drop_new).map_err(|e| e.to_string())?)
            .map_err(|e| e.kind),
        Err(VerifyErrorKind::InvalidFfiUse(_))
    ));

    // 6i. Loop back-edge FfiBuf invalidation regressions: an outer-scope FfiBuf cannot be
    //     consumed across a Loop boundary (which would bypass forward-pass epoch checks via
    //     Drop+New, EndLease+Grow+Lease, EndLease+Store+Lease, Grow, or RegionNew before Br).
    // 6i-1. Outer PtrMut FfiBuf + Loop { FfiCall; RegionDrop; RegionNew; Br 0 }.
    let loop_outer_drop_new = "\
cap FFI|DIVERGE
ffi 0 lib=\"libc.so.6\" sym=\"fill\" params=ptr_mut ret=void
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $n8 = ConstI64 i64x1 const_i64=8
node $b = FfiBuf i64x1 a=0 b=ptr_mut c=$z d=$n8
node $lp = Loop i64x1 a=0 b=0
node $r = FfiCall i64x1 a=0 b=$b c=none d=none
node $dr = RegionDrop u8x1 a=0 b=0
node $rn = RegionNew u8x1 a=0 b=$n8
node $br = Br i64x1 a=0 b=0
node $le = End i64x1 a=0 b=0
output $z
";
    assert!(matches!(
        verify_program(&assemble_rul(loop_outer_drop_new).map_err(|e| e.to_string())?)
            .map_err(|e| e.kind),
        Err(VerifyErrorKind::InvalidFfiUse(_))
    ));

    // 6i-2. Outer PtrRo FfiBuf + Loop { FfiCall; EndLease; RegionGrow; Lease; Br 0 }.
    let loop_outer_end_lease_grow_lease = "\
cap FFI|DIVERGE
ffi 0 lib=\"libc.so.6\" sym=\"strlen\" params=ptr_ro ret=i64
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $l0 = RegionLease u8x1 a=0 b=0
node $b = FfiBuf i64x1 a=0 b=ptr_ro c=$z d=$one
node $lp = Loop i64x1 a=0 b=0
node $r = FfiCall i64x1 a=0 b=$b c=none d=none
node $u0 = RegionEndLease u8x1 a=0 b=0
node $g = RegionGrow i64x1 a=0 b=$one
node $l1 = RegionLease u8x1 a=0 b=0
node $br = Br i64x1 a=0 b=0
node $le = End i64x1 a=0 b=0
node $uf = RegionEndLease u8x1 a=0 b=0
output $z
";
    assert!(matches!(
        verify_program(&assemble_rul(loop_outer_end_lease_grow_lease).map_err(|e| e.to_string())?)
            .map_err(|e| e.kind),
        Err(VerifyErrorKind::InvalidFfiUse(_))
    ));

    // 6i-3. Outer PtrMut FfiBuf + Block/Loop { FfiCall; RegionGrow; BrIf 1; Br 0 } (p1).
    let loop_outer_grow = "\
cap FFI|DIVERGE
ffi 0 lib=\"libc.so.6\" sym=\"fill\" params=ptr_mut ret=void
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $b = FfiBuf i64x1 a=0 b=ptr_mut c=$z d=$one
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 a=0 b=0
node $r = FfiCall i64x1 a=0 b=$b c=none d=none
node $g = RegionGrow i64x1 a=0 b=$one
node $cond = CmpEq maskx1 a=$z b=$one
node $exit = BrIf i64x1 a=$cond b=1
node $br = Br i64x1 a=0 b=0
node $le = End i64x1 a=0 b=0
node $be = End i64x1 a=0 b=0
output $z
";
    assert!(matches!(
        verify_program(&assemble_rul(loop_outer_grow).map_err(|e| e.to_string())?)
            .map_err(|e| e.kind),
        Err(VerifyErrorKind::InvalidFfiUse(_))
    ));

    // 6i-4. Outer PtrNul FfiBuf + Block/Loop { FfiCall; EndLease; RegionStore; Lease; BrIf 1; Br 0 } (p2).
    let loop_outer_ptr_nul_store_re_lease = "\
cap FFI|DIVERGE
ffi 0 lib=\"libc.so.6\" sym=\"strlen\" params=ptr_nul ret=i64
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $byte = Cast u8x1 a=$one b=0
node $l0 = RegionLease u8x1 a=0 b=0
node $b = FfiBuf i64x1 a=0 b=ptr_nul c=$z d=$one
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 a=0 b=0
node $r = FfiCall i64x1 a=0 b=$b c=none d=none
node $u0 = RegionEndLease u8x1 a=0 b=0
node $st = RegionStore u8x1 a=0 b=$z c=$byte
node $l1 = RegionLease u8x1 a=0 b=0
node $cond = CmpEq maskx1 a=$z b=$one
node $exit = BrIf i64x1 a=$cond b=1
node $br = Br i64x1 a=0 b=0
node $le = End i64x1 a=0 b=0
node $be = End i64x1 a=0 b=0
node $uf = RegionEndLease u8x1 a=0 b=0
output $z
";
    assert!(matches!(
        verify_program(
            &assemble_rul(loop_outer_ptr_nul_store_re_lease).map_err(|e| e.to_string())?
        )
        .map_err(|e| e.kind),
        Err(VerifyErrorKind::InvalidFfiUse(_))
    ));

    // 6i-5. Outer PtrMut FfiBuf (len 8) + Block/Loop { FfiCall; RegionNew len 1; BrIf 1; Br 0 } (p3).
    let loop_outer_recreate_smaller = "\
cap FFI|DIVERGE
ffi 0 lib=\"libc.so.6\" sym=\"fill\" params=ptr_mut ret=void
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $n8 = ConstI64 i64x1 const_i64=8
node $b = FfiBuf i64x1 a=0 b=ptr_mut c=$z d=$n8
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 a=0 b=0
node $r = FfiCall i64x1 a=0 b=$b c=none d=none
node $rn = RegionNew u8x1 a=0 b=$one
node $cond = CmpEq maskx1 a=$z b=$one
node $exit = BrIf i64x1 a=$cond b=1
node $br = Br i64x1 a=0 b=0
node $le = End i64x1 a=0 b=0
node $be = End i64x1 a=0 b=0
output $z
";
    assert!(matches!(
        verify_program(&assemble_rul(loop_outer_recreate_smaller).map_err(|e| e.to_string())?)
            .map_err(|e| e.kind),
        Err(VerifyErrorKind::InvalidFfiUse(_))
    ));

    // 6i-6. Nested loop: FfiBuf in outer Loop L1 cannot be consumed in inner Loop L2.
    let loop_nested_outer_buf = "\
cap FFI|DIVERGE
ffi 0 lib=\"libc.so.6\" sym=\"fill\" params=ptr_mut ret=void
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $lp1 = Loop i64x1 a=0 b=0
node $b = FfiBuf i64x1 a=0 b=ptr_mut c=$z d=$one
node $lp2 = Loop i64x1 a=0 b=0
node $r = FfiCall i64x1 a=0 b=$b c=none d=none
node $g = RegionGrow i64x1 a=0 b=$one
node $br2 = Br i64x1 a=0 b=0
node $e2 = End i64x1 a=0 b=0
node $br1 = Br i64x1 a=0 b=0
node $e1 = End i64x1 a=0 b=0
output $z
";
    assert!(matches!(
        verify_program(&assemble_rul(loop_nested_outer_buf).map_err(|e| e.to_string())?)
            .map_err(|e| e.kind),
        Err(VerifyErrorKind::InvalidFfiUse(_))
    ));

    // 6i-7. Mutation inside a completed Loop still invalidates a pre-loop FfiBuf used after End.
    let stale_after_mutating_loop = "\
cap FFI|DIVERGE
ffi 0 lib=\"libc.so.6\" sym=\"fill\" params=ptr_mut ret=void
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $b = FfiBuf i64x1 a=0 b=ptr_mut c=$z d=$one
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 a=0 b=0
node $g = RegionGrow i64x1 a=0 b=$one
node $cond = CmpEq maskx1 a=$z b=$one
node $exit = BrIf i64x1 a=$cond b=1
node $br = Br i64x1 a=0 b=0
node $le = End i64x1 a=0 b=0
node $be = End i64x1 a=0 b=0
node $r = FfiCall i64x1 a=0 b=$b c=none d=none
output $r
";
    assert!(matches!(
        verify_program(&assemble_rul(stale_after_mutating_loop).map_err(|e| e.to_string())?)
            .map_err(|e| e.kind),
        Err(VerifyErrorKind::InvalidFfiUse(_))
    ));

    // 6i-8. Positive: recreating FfiBuf inside the Loop before FfiCall is valid even if
    //       RegionGrow runs later in the same loop iteration (every iteration re-derives FfiBuf).
    let valid_in_loop_ffi_buf_and_grow = "\
cap FFI|DIVERGE
ffi 0 lib=\"libc.so.6\" sym=\"fill\" params=ptr_mut ret=void
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 a=0 b=0
node $b = FfiBuf i64x1 a=0 b=ptr_mut c=$z d=$one
node $r = FfiCall i64x1 a=0 b=$b c=none d=none
node $g = RegionGrow i64x1 a=0 b=$one
node $cond = CmpEq maskx1 a=$z b=$one
node $exit = BrIf i64x1 a=$cond b=1
node $br = Br i64x1 a=0 b=0
node $le = End i64x1 a=0 b=0
node $be = End i64x1 a=0 b=0
output $z
";
    verify_program(&assemble_rul(valid_in_loop_ffi_buf_and_grow).map_err(|e| e.to_string())?)
        .map_err(|e| format!("valid_in_loop_ffi_buf_and_grow should succeed: {e}"))?;

    // 6i-9. Positive: outer FfiBuf used AFTER a non-mutating Loop at the same loop depth is valid.
    let valid_outer_ffi_buf_across_pure_loop = "\
cap FFI|DIVERGE
ffi 0 lib=\"libc.so.6\" sym=\"fill\" params=ptr_mut ret=void
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $b = FfiBuf i64x1 a=0 b=ptr_mut c=$z d=$one
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 a=0 b=0
node $cond = CmpEq maskx1 a=$z b=$z
node $exit = BrIf i64x1 a=$cond b=1
node $br = Br i64x1 a=0 b=0
node $le = End i64x1 a=0 b=0
node $be = End i64x1 a=0 b=0
node $r = FfiCall i64x1 a=0 b=$b c=none d=none
output $r
";
    verify_program(&assemble_rul(valid_outer_ffi_buf_across_pure_loop).map_err(|e| e.to_string())?)
        .map_err(|e| format!("valid_outer_ffi_buf_across_pure_loop should succeed: {e}"))?;

    // 6j. Cross-call invalidation: pre-call FfiBuf descriptors on a leased slot in the callee's
    //     footprint are invalidated across Call, even when the callee only retakes the lease.
    let stale_after_call_leased_footprint = "\
cap FFI
ffi 0 lib=\"libc.so.6\" sym=\"strlen\" params=ptr_ro ret=i64
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 4 rule=func_region_effect func=0 slot=0 pre=leased post=leased
proof 5 rule=func_region_effect func=1 slot=0 pre=owned post=owned
node $helper = Func i64x1 a=0 b=0
node $h1 = ConstI64 i64x1 const_i64=1
node $hu = RegionEndLease u8x1 a=0 b=0
node $hl = RegionLease u8x1 a=0 b=0
node $hr = Return i64x1 a=$h1 b=0
node $he = End i64x1 a=0 b=0
node $main = Func i64x1 a=1 b=0
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $ml = RegionLease u8x1 a=0 b=0
node $mb = FfiBuf i64x1 a=0 b=ptr_ro c=$z d=$one
node $mc = Call i64x1 a=0 b=none c=none
node $mr = FfiCall i64x1 a=0 b=$mb c=none d=none
node $mu = RegionEndLease u8x1 a=0 b=0
node $mret = Return i64x1 a=$mr b=0
node $mend = End i64x1 a=0 b=0
output $main
";
    assert!(matches!(
        verify_program(
            &assemble_rul(stale_after_call_leased_footprint).map_err(|e| e.to_string())?
        )
        .map_err(|e| e.kind),
        Err(VerifyErrorKind::InvalidFfiUse(_))
    ));
    // The callee may not reallocate the inherited slot while it holds no lease on it.
    let grow_inherited = stale_after_call_leased_footprint.replace(
        "node $hl = RegionLease",
        "node $hg = RegionGrow i64x1 a=0 b=$h1\nnode $hl = RegionLease",
    );
    assert!(matches!(
        verify_program(&assemble_rul(&grow_inherited).map_err(|e| e.to_string())?)
            .map_err(|e| e.kind),
        Err(VerifyErrorKind::InvalidRegionEffect { func_id: 0, .. })
    ));

    // 7. Static non-aliasing check for mutable FFI slices (including across CallArg proof=1).
    // 7a. Two PtrMut arguments targeting the same slot (args 0 & 1).
    let alias_mut_mut = "\
cap FFI
ffi 0 lib=\"libc.so.6\" sym=\"copy_mut\" params=ptr_mut,ptr_mut ret=void
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $n8 = ConstI64 i64x1 const_i64=8
node $b1 = FfiBuf i64x1 a=0 b=ptr_mut c=$z d=$n8
node $b2 = FfiBuf i64x1 a=0 b=ptr_mut c=$n8 d=$n8
node $r = FfiCall i64x1 a=0 b=$b1 c=$b2 d=none
output $r
";
    assert_eq!(
        verify_program(&assemble_rul(alias_mut_mut).map_err(|e| e.to_string())?)
            .map_err(|e| e.kind),
        Err(VerifyErrorKind::FfiAliasingViolation { slot: 0 })
    );

    // 7b. Aliasing between arg 0 and arg 4 (via CallArg proof=1).
    let alias_across_callarg = "\
cap FFI
ffi 0 lib=\"libc.so.6\" sym=\"six_arg\" params=ptr_mut,i64,i64,i64,ptr_mut,i64 ret=i64
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $n8 = ConstI64 i64x1 const_i64=8
node $b1 = FfiBuf i64x1 a=0 b=ptr_mut c=$z d=$n8
node $b2 = FfiBuf i64x1 a=0 b=ptr_mut c=$n8 d=$n8
node $ca = CallArg i64x1 proof=1 a=$z b=$b2 c=$z
node $r = FfiCall i64x1 a=0 b=$b1 c=$z d=$z
output $r
";
    assert_eq!(
        verify_program(&assemble_rul(alias_across_callarg).map_err(|e| e.to_string())?)
            .map_err(|e| e.kind),
        Err(VerifyErrorKind::FfiAliasingViolation { slot: 0 })
    );

    // 8. FfiCall signature / CallArg mismatches: scalar for pointer, wrong mode, wrong ret lane, CallArg proof=0.
    let scalar_for_ptr = "\
cap FFI
ffi 0 lib=\"libc.so.6\" sym=\"strlen\" params=ptr_nul ret=i64
node $z = ConstI64 i64x1 const_i64=0
node $r = FfiCall i64x1 a=0 b=$z c=none d=none
output $r
";
    assert!(matches!(
        verify_program(&assemble_rul(scalar_for_ptr).map_err(|e| e.to_string())?)
            .map_err(|e| e.kind),
        Err(VerifyErrorKind::InvalidFfiUse(_))
    ));

    let wrong_buf_mode = "\
cap FFI
ffi 0 lib=\"libc.so.6\" sym=\"strlen\" params=ptr_nul ret=i64
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $l = RegionLease u8x1 a=0 b=0
node $b = FfiBuf i64x1 a=0 b=ptr_ro c=$z d=$z
node $r = FfiCall i64x1 a=0 b=$b c=none d=none
node $u = RegionEndLease u8x1 a=0 b=0
output $r
";
    assert!(matches!(
        verify_program(&assemble_rul(wrong_buf_mode).map_err(|e| e.to_string())?)
            .map_err(|e| e.kind),
        Err(VerifyErrorKind::InvalidFfiUse(_))
    ));

    let wrong_ret_lane = "\
cap FFI
ffi 0 lib=\"libm.so.6\" sym=\"sin\" params=f64 ret=f64
node $x = ConstF64 f64x1 const=1.0
node $r = FfiCall i64x1 a=0 b=$x c=none d=none
output $r
";
    assert!(matches!(
        verify_program(&assemble_rul(wrong_ret_lane).map_err(|e| e.to_string())?)
            .map_err(|e| e.kind),
        Err(VerifyErrorKind::ElementTypeMismatch { .. })
    ));

    let bad_callarg_proof0 = "\
cap FFI
ffi 0 lib=\"libc.so.6\" sym=\"four\" params=i64,i64,i64,i64 ret=i64
node $z = ConstI64 i64x1 const_i64=0
node $ca = CallArg i64x1 proof=0 a=$z b=none
node $r = FfiCall i64x1 a=0 b=$z c=$z d=$z
output $r
";
    assert!(matches!(
        verify_program(&assemble_rul(bad_callarg_proof0).map_err(|e| e.to_string())?)
            .map_err(|e| e.kind),
        Err(VerifyErrorKind::InvalidControlFlow(_))
    ));

    let unknown_ffi_id = "\
cap FFI
ffi 0 lib=\"libc.so.6\" sym=\"getpid\" params=none ret=i64
node $r = FfiCall i64x1 a=1 b=none c=none d=none
output $r
";
    assert_eq!(
        verify_program(&assemble_rul(unknown_ffi_id).map_err(|e| e.to_string())?)
            .map_err(|e| e.kind),
        Err(VerifyErrorKind::UnknownFfiImport(1))
    );

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "AC-3 verifies multi-module FFI import deduplication, Stage 8 FfiCall/FfiBuf relocation, CAP_FFI escalation checks, ConflictingFfiImport, and cross-module TaskSpawn FFI rejection"
)]
fn test_v09_ffi_linker_dedup_relocation_and_conflict() -> Result<(), String> {
    // Module A: imports strlen (ffi 0), sin (ffi 1), EVP_Digest (ffi 2, 6 args with CallArg proof=1);
    // exports regions `buf_a0` (slot 0) and `buf_a1` (slot 1) and function `mod_a_work`.
    let mod_a_rul = r#"
cap FFI
export func mod_a_work 0
export region buf_a0 0
export region buf_a1 1
ffi 0 lib="libc.so.6" sym="strlen" params=ptr_nul ret=i64
ffi 1 lib="libm.so.6" sym="sin" params=f64 ret=f64
ffi 2 lib="libcrypto.so.3" sym="EVP_Digest" params=ptr_ro,i64,ptr_mut,i64,i64,i64 ret=i64
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=0 hi=64 witness=u8:plain
proof 3 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 4 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 5 rule=func_region_effect func=0 slot=1 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $n8 = ConstI64 i64x1 const_i64=8
node $x = ConstF64 f64x1 const=1.5
node $l0 = RegionLease u8x1 a=0 b=0
node $bnul = FfiBuf i64x1 a=0 b=ptr_nul c=$z d=$n8
node $s1 = FfiCall i64x1 a=0 b=$bnul c=none d=none
node $bro = FfiBuf i64x1 a=0 b=ptr_ro c=$z d=$n8
node $bmut = FfiBuf i64x1 a=1 b=ptr_mut c=$z d=$n8
node $ca = CallArg i64x1 proof=1 a=$z b=$z c=$z
node $s2 = FfiCall i64x1 a=2 b=$bro c=$n8 d=$bmut
node $u0 = RegionEndLease u8x1 a=0 b=0
node $sv = FfiCall f64x1 a=1 b=$x c=none d=none
node $tot = Add i64x1 a=$s1 b=$s2
node $ret = Return i64x1 a=$tot b=0
node $end = End i64x1 a=0 b=0
output $f0
"#;

    // Module B: imports sin (ffi 0 — same as A's ffi 1!), memcpy_buf (ffi 1 — new!);
    // exports regions `buf_b0`/`buf_b1`, channel `ch_b`, and `mod_b_work`.
    let mod_b_rul = r#"
cap FFI|TASK
export func mod_b_work 0
export region buf_b0 0
export region buf_b1 1
export chan ch_b 0
chan 0 cap=4 kind=i64
ffi 0 lib="libm.so.6" sym="sin" params=f64 ret=f64
ffi 1 lib="libc.so.6" sym="memcpy_buf" params=ptr_mut,ptr_ro,i64 ret=void
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=0 hi=64 witness=u8:plain
proof 3 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 4 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 5 rule=func_region_effect func=0 slot=1 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $n4 = ConstI64 i64x1 const_i64=4
node $x = ConstF64 f64x1 const=0.5
node $sv = FfiCall f64x1 a=0 b=$x c=none d=none
node $l1 = RegionLease u8x1 a=1 b=0
node $dst = FfiBuf i64x1 a=0 b=ptr_mut c=$z d=$n4
node $src = FfiBuf i64x1 a=1 b=ptr_ro c=$z d=$n4
node $mc = FfiCall i64x1 a=1 b=$dst c=$src d=$n4
node $u1 = RegionEndLease u8x1 a=1 b=0
node $cs = ChanTrySend i64x1 a=0 b=$mc
node $ret = Return i64x1 a=$cs b=0
node $end = End i64x1 a=0 b=0
output $f0
"#;

    // Entry module: imports `mod_a_work`, `mod_b_work`, their regions (in permuted local slots!),
    // and also imports `("libc.so.6", "strlen")` as its own local ffi 0 (deduplicated with A's ffi 0!).
    let mod_entry_rul = r#"
cap FFI|TASK|DIVERGE
import func mod_a_work 0
import func mod_b_work 1
import region buf_a0 1
import region buf_a1 2
import region buf_b0 3
import region buf_b1 4
ffi 0 lib="libc.so.6" sym="strlen" params=ptr_nul ret=i64
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=0 hi=64 witness=u8:plain
proof 3 rule=region_decl target=2 lo=0 hi=64 witness=u8:plain
proof 4 rule=region_decl target=3 lo=0 hi=64 witness=u8:plain
proof 5 rule=region_decl target=4 lo=0 hi=64 witness=u8:plain
proof 6 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 7 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 8 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 9 rule=func_sig target=3 lo=0 hi=0 witness=i64
proof 10 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 11 rule=func_region_effect func=0 slot=2 pre=owned post=owned
proof 12 rule=func_region_effect func=1 slot=3 pre=owned post=owned
proof 13 rule=func_region_effect func=1 slot=4 pre=owned post=owned
proof 14 rule=func_region_effect func=2 slot=none pre=owned post=owned
proof 15 rule=func_region_effect func=3 slot=0 pre=owned post=owned
proof 16 rule=func_region_effect func=3 slot=1 pre=owned post=owned
proof 17 rule=func_region_effect func=3 slot=2 pre=owned post=owned
proof 18 rule=func_region_effect func=3 slot=3 pre=owned post=owned
proof 19 rule=func_region_effect func=3 slot=4 pre=owned post=owned
node $pure_worker = Func i64x1 a=2 b=0
node $c = ConstI64 i64x1 const_i64=42
node $wr = Return i64x1 a=$c b=0
node $we = End i64x1 a=0 b=0
node $main = Func i64x1 a=3 b=0
node $z = ConstI64 i64x1 const_i64=0
node $n4 = ConstI64 i64x1 const_i64=4
node $h = TaskSpawn i64x1 a=2 b=none c=none
node $wj = TaskJoin i64x1 a=$h b=0
node $ra = Call i64x1 a=0 b=none c=none
node $rb = Call i64x1 a=1 b=none c=none
node $l0 = RegionLease u8x1 a=0 b=0
node $bn = FfiBuf i64x1 a=0 b=ptr_nul c=$z d=$n4
node $sl = FfiCall i64x1 a=0 b=$bn c=none d=none
node $u0 = RegionEndLease u8x1 a=0 b=0
node $s1 = Add i64x1 a=$wj b=$ra
node $s2 = Add i64x1 a=$s1 b=$rb
node $s3 = Add i64x1 a=$s2 b=$sl
node $mr = Return i64x1 a=$s3 b=0
node $me = End i64x1 a=0 b=0
output $main
"#;

    let ma = assemble_rul(mod_a_rul).map_err(|e| format!("assemble mod_a: {e}"))?;
    let mb = assemble_rul(mod_b_rul).map_err(|e| format!("assemble mod_b: {e}"))?;
    let me = assemble_rul(mod_entry_rul).map_err(|e| format!("assemble mod_entry: {e}"))?;

    // Link successfully and inspect deduplicated Section 5c + relocated FfiCall/FfiBuf operands.
    let report = link_modules(
        &[ma.clone(), mb.clone(), me.clone()],
        &LinkOptions::default(),
    )
    .map_err(|e| format!("link_modules failed: {e}"))?;
    assert_eq!(report.capability_mask, CAP_FFI | CAP_TASK | CAP_DIVERGE);
    let linked_ffi = report
        .program
        .decode_ffi_meta()
        .map_err(|e| format!("decode linked ffi_meta: {e}"))?;
    assert_eq!(
        linked_ffi.libs,
        vec![
            "libc.so.6".to_owned(),
            "libm.so.6".to_owned(),
            "libcrypto.so.3".to_owned(),
        ],
        "SONAME table must be deduplicated across linked modules"
    );
    assert_eq!(
        linked_ffi.imports.len(),
        4,
        "expected 4 unique deduplicated FFI imports (strlen, sin, EVP_Digest, memcpy_buf)"
    );
    let linked_syms: Vec<&str> = linked_ffi.imports.iter().map(|i| i.sym.as_str()).collect();
    assert_eq!(
        linked_syms,
        vec!["strlen", "sin", "EVP_Digest", "memcpy_buf"]
    );

    // Verify Stage 8 preserved CallArg(proof_idx == 1) and relocated FfiCall ffi_id to 0..4.
    let call_arg_count = report
        .program
        .nodes
        .iter()
        .filter(|n| n.opcode == Opcode::CallArg && n.proof_idx == 1)
        .count();
    assert_eq!(
        call_arg_count, 1,
        "CallArg(proof=1) must survive Stage 8 relocation untouched"
    );

    let mut seen_ffi_ids = Vec::new();
    for frame in &report.program.nodes {
        if frame.opcode == Opcode::FfiCall {
            let (fid, _) = frame.decode_in_a_u16_pair();
            seen_ffi_ids.push(fid);
        }
    }
    seen_ffi_ids.sort_unstable();
    seen_ffi_ids.dedup();
    assert_eq!(
        seen_ffi_ids,
        vec![0, 1, 2, 3],
        "every deduplicated global FFI import id (0..4) must be referenced after relocation"
    );

    // Linked executable must round-trip losslessly through .rl and .rul and pass verify_program.
    let linked_bytes = report.program.to_rl_bytes();
    let linked_dec =
        RulProgram::from_rl_bytes(&linked_bytes).map_err(|e| format!("decode linked: {e}"))?;
    assert_eq!(linked_dec, report.program);
    let linked_rul = program_to_rul(&linked_dec);
    let linked_re = assemble_rul(&linked_rul).map_err(|e| format!("reassemble linked: {e}"))?;
    assert_eq!(linked_re.to_rl_bytes(), linked_bytes);
    verify_program(&linked_re).map_err(|e| format!("reverify linked: {e}"))?;

    // 2. Capability escalation rejection: entry lacks CAP_FFI while dependency requests CAP_FFI.
    let pure_entry_rul = "\
cap 0x0
import func mod_a_work 0
import region buf_a0 0
import region buf_a1 1
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=0 hi=64 witness=u8:plain
proof 3 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 4 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 5 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 6 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 7 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 8 rule=func_region_effect func=1 slot=1 pre=owned post=owned
node $main = Func i64x1 a=1 b=0
node $r = Call i64x1 a=0 b=none c=none
node $mr = Return i64x1 a=$r b=0
node $me = End i64x1 a=0 b=0
output $main
";
    let pure_entry = assemble_rul(pure_entry_rul).map_err(|e| format!("assemble: {e}"))?;
    assert!(matches!(
        link_modules(&[ma.clone(), pure_entry.clone()], &LinkOptions::default()),
        Err(LinkError::CapabilityEscalation {
            module_index: 0,
            module_cap: CAP_FFI,
            allowed_cap: CAP_NONE,
        })
    ));
    // Explicit `--cap` omitting CAP_FFI also fails closed.
    assert!(matches!(
        link_modules(
            &[ma.clone(), mb.clone(), me.clone()],
            &LinkOptions {
                entry_export: None,
                capability_mask: Some(CAP_TASK | CAP_DIVERGE),
            },
        ),
        Err(LinkError::CapabilityEscalation { .. })
    ));

    // 3. Conflicting FFI signatures for the same (lib, sym) across modules.
    let conflict_param_rul = "\
cap FFI
export func conflict_fn 0
ffi 0 lib=\"libc.so.6\" sym=\"strlen\" params=ptr_ro ret=i64
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $r = Return i64x1 a=$z b=0
node $e = End i64x1 a=0 b=0
output $f0
";
    let mod_conflict_param =
        assemble_rul(conflict_param_rul).map_err(|e| format!("assemble conflict: {e}"))?;
    assert!(matches!(
        link_modules(
            &[ma.clone(), mb.clone(), mod_conflict_param, me.clone()],
            &LinkOptions::default()
        ),
        Err(LinkError::ConflictingFfiImport {
            ref lib,
            ref sym,
            first_module: 0,
            second_module: 2,
        }) if lib == "libc.so.6" && sym == "strlen"
    ));

    let conflict_ret_rul = "\
cap FFI
export func conflict_ret 0
ffi 0 lib=\"libm.so.6\" sym=\"sin\" params=f64 ret=i64
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $r = Return i64x1 a=$z b=0
node $e = End i64x1 a=0 b=0
output $f0
";
    let mod_conflict_ret =
        assemble_rul(conflict_ret_rul).map_err(|e| format!("assemble conflict ret: {e}"))?;
    assert!(matches!(
        link_modules(
            &[ma.clone(), mb.clone(), mod_conflict_ret, me.clone()],
            &LinkOptions::default()
        ),
        Err(LinkError::ConflictingFfiImport {
            ref lib,
            ref sym,
            first_module: 0,
            second_module: 2,
        }) if lib == "libm.so.6" && sym == "sin"
    ));

    // 4. Cross-module transitive TaskSpawn FFI rejection:
    //    `mod_entry_bad_worker` imports `mod_a_work` (which executes FFI) and spawns a worker that calls it.
    let bad_worker_entry_rul = "\
cap FFI|TASK|DIVERGE
import func mod_a_work 0
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 3 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 4 rule=func_region_effect func=0 slot=none pre=owned post=owned
proof 5 rule=func_region_effect func=1 slot=none pre=owned post=owned
proof 6 rule=func_region_effect func=2 slot=none pre=owned post=owned
node $w = Func i64x1 a=1 b=0
node $c = Call i64x1 a=0 b=none c=none
node $wr = Return i64x1 a=$c b=0
node $we = End i64x1 a=0 b=0
node $main = Func i64x1 a=2 b=0
node $h = TaskSpawn i64x1 a=1 b=none c=none
node $j = TaskJoin i64x1 a=$h b=0
node $mr = Return i64x1 a=$j b=0
node $me = End i64x1 a=0 b=0
output $main
";
    // Use a self-contained FFI exporter with empty region footprint so the only violation is FfiInTaskWorker.
    let ffi_helper_mod_rul = "\
cap FFI
export func mod_a_work 0
ffi 0 lib=\"libc.so.6\" sym=\"getpid\" params=none ret=i64
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=func_region_effect func=0 slot=none pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $p = FfiCall i64x1 a=0 b=none c=none d=none
node $r = Return i64x1 a=$p b=0
node $e = End i64x1 a=0 b=0
output $f0
";
    let m_helper = assemble_rul(ffi_helper_mod_rul).map_err(|e| format!("assemble helper: {e}"))?;
    let m_bad_worker =
        assemble_rul(bad_worker_entry_rul).map_err(|e| format!("assemble bad worker: {e}"))?;
    verify_module(&m_bad_worker).map_err(|e| format!("verify_module bad worker: {e}"))?;
    assert!(matches!(
        link_modules(&[m_helper, m_bad_worker], &LinkOptions::default()),
        Err(LinkError::LinkedVerifyFailed(diag)) if matches!(diag.kind, VerifyErrorKind::FfiInTaskWorker { .. })
    ));

    // 5. Sanity-check raw NodeFrame encoding matches the exact 16-byte bit layout specification.
    let buf_frame = NodeFrame {
        opcode: Opcode::FfiBuf,
        type_lane: crate::bytecode::TypeLane::I64_SCALAR,
        schedule: crate::bytecode::ScheduleHint::fused_simd(0),
        proof_idx: 0,
        token_op: crate::bytecode::TokenOp::PURE,
        in_a: NodeFrame::encode_u16_pair(5, FfiBufMode::PtrMut as u16),
        in_b: NodeFrame::encode_u16_pair(1, 2),
    };
    let raw_buf = buf_frame.to_bytes();
    assert_eq!(raw_buf.len(), 16);
    assert_eq!(NodeFrame::from_bytes(&raw_buf), Ok(buf_frame));

    Ok(())
}
