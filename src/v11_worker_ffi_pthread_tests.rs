//! Milestone 7 Slice 2 (`v1-1-worker-ffi-pthread-2`):
//! Section 5c (`RLFF` v2) `worker_safe=true` wire codec, canonical `.rl` `minor = 1` gate,
//! single-pass $O(N + E)$ verifier FFI reachability split, linker non-escalation, POSIX
//! `pthread_create`/`pthread_join` worker TLS lifecycle on `x86_64` & `AArch64` (`ET_EXEC` and
//! `ET_DYN` `.so`), multi-threaded `AF_UNIX` `Tier 0` FFI bridge, concurrent multi-worker
//! `SQLite3` WAL + OpenSSL `SHA-256` parity, and `ET_DYN` worker trap/leak isolation.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::aot::{
    compile_ffi_bridge_worker_elf64_for_target, compile_rl_to_executable,
    compile_shared_lib_elf64_bytes_for_target, compile_shared_lib_elf64_for_target,
    compile_to_elf64_bytes_for_target, generate_c_header, run_compiled_structured_executable,
    AotTarget, AOT_EXIT_CAST_ERR, AOT_EXIT_CONTRACT_FAILED, AOT_EXIT_GATHER_OOB,
};
use crate::bytecode::{
    FfiImport, FfiMetadata, FfiParamKind, FfiRetKind, RulFormatError, RulProgram, CAP_DIVERGE,
    CAP_FFI, CAP_TASK, FFI_IMPORT_WORKER_SAFE, FFI_META_VERSION, FFI_META_VERSION_V2,
    MAX_FFI_ARITY, RL_MAGIC, RL_MAGIC_V1_1, RUL_ABI_OK,
};
use crate::diagnostics::diagnose_verify_error;
use crate::engine::{
    execute_tier0_export_call, execute_tier0_with_io, RuntimeValue, Tier0ExportArg, Tier0IoEnv,
};
use crate::linker::{link_modules, link_shared_modules, LinkError, LinkOptions};
use crate::transpiler::{assemble_rls, disassemble_rl, program_to_rls};
use crate::verifier::{verify_program, verify_shared_library, VerifyErrorKind};

static V11_WFFI_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Result<Self, String> {
        let seq = V11_WFFI_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("rul_v11_wffi_{tag}_{}_{seq}", std::process::id()));
        fs::create_dir_all(&dir).map_err(|e| format!("create_dir_all {}: {e}", dir.display()))?;
        Ok(Self(dir))
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, String> {
    let arr: [u8; 2] = buf
        .get(off..off + 2)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("u16 OOB at {off}"))?;
    Ok(u16::from_le_bytes(arr))
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, String> {
    let arr: [u8; 4] = buf
        .get(off..off + 4)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("u32 OOB at {off}"))?;
    Ok(u32::from_le_bytes(arr))
}

fn read_u64_le(buf: &[u8], off: usize) -> Result<u64, String> {
    let arr: [u8; 8] = buf
        .get(off..off + 8)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("u64 OOB at {off}"))?;
    Ok(u64::from_le_bytes(arr))
}

fn read_cstr(buf: &[u8], off: usize) -> Result<String, String> {
    let tail = buf.get(off..).ok_or_else(|| format!("cstr OOB at {off}"))?;
    let end = tail
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| format!("unterminated cstr at {off}"))?;
    let slice = tail
        .get(..end)
        .ok_or_else(|| format!("cstr slice OOB at {off}"))?;
    String::from_utf8(slice.to_vec()).map_err(|e| format!("invalid utf8 cstr at {off}: {e}"))
}

fn scalar_i64(rv: &RuntimeValue) -> Result<i64, String> {
    match rv {
        RuntimeValue::TypedScalar(ts) =>
        {
            #[expect(clippy::cast_possible_wrap, reason = "exact 64-bit i64 bit pattern")]
            Ok(ts.bits as i64)
        }
        other => Err(format!("expected TypedScalar, got {other:?}")),
    }
}

fn parse_elf64_dynamic_imports(
    elf: &[u8],
    expected_e_type: u16,
    expected_e_machine: u16,
    expected_reloc_type: u64,
    base_vaddr: u64,
) -> Result<(Vec<String>, Vec<String>, bool), String> {
    if elf.get(0..4) != Some(&[0x7F, b'E', b'L', b'F']) {
        return Err("bad ELF magic".to_owned());
    }
    let e_type = read_u16_le(elf, 16)?;
    let e_machine = read_u16_le(elf, 18)?;
    if e_type != expected_e_type || e_machine != expected_e_machine {
        return Err(format!(
            "unexpected e_type={e_type} (exp {expected_e_type}) / e_machine={e_machine} (exp {expected_e_machine})"
        ));
    }
    let e_phoff = usize::try_from(read_u64_le(elf, 32)?).map_err(|e| e.to_string())?;
    let e_phentsize = usize::from(read_u16_le(elf, 54)?);
    let e_phnum = usize::from(read_u16_le(elf, 56)?);

    let mut has_interp = false;
    let mut dynamic_span: Option<(usize, usize)> = None;
    for i in 0..e_phnum {
        let base = e_phoff + i * e_phentsize;
        let p_type = read_u32_le(elf, base)?;
        let p_offset = usize::try_from(read_u64_le(elf, base + 8)?).map_err(|e| e.to_string())?;
        let p_vaddr = read_u64_le(elf, base + 16)?;
        let p_filesz = usize::try_from(read_u64_le(elf, base + 32)?).map_err(|e| e.to_string())?;
        let p_align = read_u64_le(elf, base + 48)?;
        if p_type == 3 {
            has_interp = true;
        } else if p_type == 2 {
            dynamic_span = Some((p_offset, p_filesz));
        } else if p_type == 1 && expected_e_machine == 183 {
            if p_align != 0x1_0000 {
                return Err(format!(
                    "AArch64 PT_LOAD p_align expected 0x10000, got {p_align:#x}"
                ));
            }
            if (p_vaddr & 0xFFFF) != ((p_offset as u64) & 0xFFFF) {
                return Err(format!(
                    "AArch64 PT_LOAD 64 KiB congruence violated (off={p_offset:#x}, vaddr={p_vaddr:#x})"
                ));
            }
        }
    }

    let Some((doff, dlen)) = dynamic_span else {
        return Ok((Vec::new(), Vec::new(), has_interp));
    };

    let mut needed_offs: Vec<u64> = Vec::new();
    let mut dt_strtab: Option<u64> = None;
    let mut dt_strsz: Option<u64> = None;
    let mut dt_symtab: Option<u64> = None;
    let mut dt_rela: Option<u64> = None;
    let mut dt_relasz: Option<u64> = None;
    let mut cur = doff;
    while cur + 16 <= doff + dlen {
        let tag = read_u64_le(elf, cur)?;
        let val = read_u64_le(elf, cur + 8)?;
        cur += 16;
        match tag {
            0 => break,
            1 => needed_offs.push(val),
            5 => dt_strtab = Some(val),
            6 => dt_symtab = Some(val),
            7 => dt_rela = Some(val),
            8 => dt_relasz = Some(val),
            10 => dt_strsz = Some(val),
            _ => {}
        }
    }

    let strtab_off = usize::try_from(
        dt_strtab
            .ok_or_else(|| "missing DT_STRTAB".to_owned())?
            .checked_sub(base_vaddr)
            .ok_or_else(|| "DT_STRTAB below base_vaddr".to_owned())?,
    )
    .map_err(|e| e.to_string())?;
    let strsz = usize::try_from(dt_strsz.ok_or_else(|| "missing DT_STRSZ".to_owned())?)
        .map_err(|e| e.to_string())?;
    let dynstr = elf
        .get(strtab_off..strtab_off + strsz)
        .ok_or_else(|| ".dynstr OOB".to_owned())?;

    let mut sonames = Vec::new();
    for off in needed_offs {
        sonames.push(read_cstr(
            dynstr,
            usize::try_from(off).map_err(|e| e.to_string())?,
        )?);
    }

    let mut reloc_syms = Vec::new();
    if let (Some(rela_va), Some(relasz), Some(symtab_va)) = (dt_rela, dt_relasz, dt_symtab) {
        let rela_off = usize::try_from(
            rela_va
                .checked_sub(base_vaddr)
                .ok_or_else(|| "DT_RELA below base_vaddr".to_owned())?,
        )
        .map_err(|e| e.to_string())?;
        let symtab_off = usize::try_from(
            symtab_va
                .checked_sub(base_vaddr)
                .ok_or_else(|| "DT_SYMTAB below base_vaddr".to_owned())?,
        )
        .map_err(|e| e.to_string())?;
        let count = usize::try_from(relasz / 24).map_err(|e| e.to_string())?;
        for i in 0..count {
            let r_info = read_u64_le(elf, rela_off + i * 24 + 8)?;
            let r_type = r_info & 0xFFFF_FFFF;
            if r_type != expected_reloc_type {
                return Err(format!(
                    "reloc #{i} expected type {expected_reloc_type}, got {r_type}"
                ));
            }
            let sym_idx = usize::try_from(r_info >> 32).map_err(|e| e.to_string())?;
            let st_name = usize::try_from(read_u32_le(elf, symtab_off + sym_idx * 24)?)
                .map_err(|e| e.to_string())?;
            reloc_syms.push(read_cstr(dynstr, st_name)?);
        }
    }

    Ok((sonames, reloc_syms, has_interp))
}

fn compile_and_run_c_host(
    dir: &std::path::Path,
    tag: &str,
    c_src: &str,
    args: &[&str],
) -> Result<String, String> {
    let c_path = dir.join(format!("{tag}.c"));
    let bin_path = dir.join(if cfg!(windows) {
        format!("{tag}.exe")
    } else {
        tag.to_owned()
    });
    fs::write(&c_path, c_src).map_err(|e| format!("write C host {tag}: {e}"))?;
    let cc_candidates: &[&str] = if cfg!(windows) {
        &["clang", "gcc", "cc"]
    } else {
        &["cc", "clang", "gcc"]
    };
    let mut cc_out_opt = None;
    for &cc in cc_candidates {
        let mut cmd = Command::new(cc);
        cmd.arg("-O2")
            .arg("-Wall")
            .arg("-Wextra")
            .arg("-Werror")
            .arg(&c_path)
            .arg("-o")
            .arg(&bin_path);
        if !cfg!(windows) {
            cmd.arg("-ldl").arg("-lpthread");
        }
        if let Ok(out) = cmd.output() {
            cc_out_opt = Some(out);
            break;
        }
    }
    let cc_out = cc_out_opt.ok_or_else(|| format!("no C compiler found for {tag}"))?;
    if !cc_out.status.success() {
        return Err(format!(
            "cc failed for {tag}:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&cc_out.stdout),
            String::from_utf8_lossy(&cc_out.stderr)
        ));
    }
    let run_out = Command::new(&bin_path)
        .args(args)
        .output()
        .map_err(|e| format!("run C host {tag}: {e}"))?;
    if !run_out.status.success() {
        return Err(format!(
            "C host {tag} exited with {:?}:\nstdout: {}\nstderr: {}",
            run_out.status,
            String::from_utf8_lossy(&run_out.stdout),
            String::from_utf8_lossy(&run_out.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&run_out.stdout).into_owned())
}

// =========================================================================
// AC-1: RLFF v2 Wire Codec, Canonical minor = 1 Gate, .rls, Verifier & Linker
// =========================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "AC-1 thoroughly verifies RLFF v1/v2 wire codec, canonical minor=1 gate, .rls roundtrip, O(N+E) verifier FFI split, and linker non-escalation"
)]
fn test_v11_rlff_v2_codec_verifier_and_linker() -> Result<(), String> {
    // 1. Pinned version constants & minimal-version encoding (RLFF v1 vs RLFF v2).
    assert_eq!(FFI_META_VERSION, 1);
    assert_eq!(FFI_META_VERSION_V2, 2);
    assert_eq!(FFI_IMPORT_WORKER_SAFE, 0x0001);

    let imp_main = FfiImport {
        lib_idx: 0,
        sym: "abs".to_owned(),
        arity: 1,
        params: [FfiParamKind::I64; MAX_FFI_ARITY],
        ret: FfiRetKind::I64,
        import_flags: 0,
    };
    let imp_ws = FfiImport {
        lib_idx: 0,
        sym: "labs".to_owned(),
        arity: 1,
        params: [FfiParamKind::I64; MAX_FFI_ARITY],
        ret: FfiRetKind::I64,
        import_flags: FFI_IMPORT_WORKER_SAFE,
    };
    assert!(!imp_main.is_worker_safe());
    assert!(imp_ws.is_worker_safe());

    let meta_v1 = FfiMetadata {
        libs: vec!["libc.so.6".to_owned()],
        imports: vec![imp_main.clone()],
    };
    let bytes_v1 = meta_v1.to_bytes().map_err(|e| format!("encode v1: {e}"))?;
    assert_eq!(bytes_v1.get(0..5), Some(b"RLFF\x01".as_slice()));
    assert_eq!(bytes_v1.len(), 12 + (2 + 9) + (12 + 3));
    assert_eq!(
        FfiMetadata::from_bytes(&bytes_v1).map_err(|e| format!("decode v1: {e}"))?,
        meta_v1
    );

    let meta_v2 = FfiMetadata {
        libs: vec!["libc.so.6".to_owned()],
        imports: vec![imp_main.clone(), imp_ws.clone()],
    };
    let bytes_v2 = meta_v2.to_bytes().map_err(|e| format!("encode v2: {e}"))?;
    assert_eq!(bytes_v2.get(0..5), Some(b"RLFF\x02".as_slice()));
    // 12B hdr + (2+9)B lib + (14+3)B "abs" + (14+4)B "labs"
    assert_eq!(bytes_v2.len(), 12 + 11 + 17 + 18);
    assert_eq!(
        FfiMetadata::from_bytes(&bytes_v2).map_err(|e| format!("decode v2: {e}"))?,
        meta_v2
    );

    // Unknown import_flags bits must fail closed in both to_bytes() and from_bytes().
    for bad_flags in [0x0002u16, 0x0003, 0x8000, 0xFFFF] {
        let mut bad_meta = meta_v2.clone();
        if let Some(first) = bad_meta.imports.first_mut() {
            first.import_flags = bad_flags;
        }
        assert!(matches!(
            bad_meta.to_bytes(),
            Err(RulFormatError::InvalidFfiMetadata(_))
        ));
    }
    let mut bad_wire_flags = bytes_v2.clone();
    // Second import's import_flags lies at 12 + 11 + 17 + 10 = 50..52.
    if let Some(fl) = bad_wire_flags.get_mut(50..52) {
        fl.copy_from_slice(&0x0002u16.to_le_bytes());
    }
    assert!(matches!(
        FfiMetadata::from_bytes(&bad_wire_flags),
        Err(RulFormatError::InvalidFfiMetadata(_))
    ));

    // Non-canonical RLFF v2 with all-zero import_flags must fail closed with InvalidFfiMetadata.
    let mut all_zero_v2 = bytes_v2.clone();
    if let Some(fl) = all_zero_v2.get_mut(50..52) {
        fl.copy_from_slice(&0u16.to_le_bytes());
    }
    assert!(matches!(
        FfiMetadata::from_bytes(&all_zero_v2),
        Err(RulFormatError::InvalidFfiMetadata(_))
    ));

    // 2. Canonical `.rl` minor = 1 container equivalence & lossless `.rls` syntax roundtrip.
    let rls_v1 = r#"
cap FFI
ffi 0 lib="libc.so.6" sym="abs" params=i64 ret=i64 worker_safe=false
node $x = ConstI64 i64x1 const_i64=-5
node $r = FfiCall i64x1 a=0 b=$x c=none d=none
output $r
"#;
    let prog_v1 = assemble_rls(rls_v1).map_err(|e| format!("assemble rls_v1: {e}"))?;
    assert!(!prog_v1.uses_rlff_v2());
    assert!(!prog_v1.requires_v1_1_container());
    let rl_v1 = prog_v1.to_rl_bytes();
    assert_eq!(rl_v1.get(0..8), Some(&RL_MAGIC[..]));
    let printed_v1 = program_to_rls(&prog_v1);
    assert!(!printed_v1.contains("worker_safe"));
    assert!(!disassemble_rl(&prog_v1).contains("[worker_safe]"));
    // Stamping minor = 1 onto pure v1.0 RLFF v1 image must fail with BadMagic before HashMismatch.
    let mut bad_minor1 = rl_v1.clone();
    if let Some(m) = bad_minor1.get_mut(0..8) {
        m.copy_from_slice(&RL_MAGIC_V1_1);
    }
    assert_eq!(
        RulProgram::from_rl_bytes(&bad_minor1),
        Err(RulFormatError::BadMagic)
    );

    let rls_v2 = r#"
cap FFI
ffi 0 lib="libc.so.6" sym="abs" params=i64 ret=i64 worker_safe=true
node $x = ConstI64 i64x1 const_i64=-9
node $r = FfiCall i64x1 a=0 b=$x c=none d=none
output $r
"#;
    let prog_v2 = assemble_rls(rls_v2).map_err(|e| format!("assemble rls_v2: {e}"))?;
    assert!(prog_v2.uses_rlff_v2());
    assert!(prog_v2.requires_v1_1_container());
    assert!(prog_v2.export_meta.is_empty());
    let rl_v2 = prog_v2.to_rl_bytes();
    assert_eq!(rl_v2.get(0..8), Some(&RL_MAGIC_V1_1[..]));
    let decoded_v2 = RulProgram::from_rl_bytes(&rl_v2).map_err(|e| format!("decode rl_v2: {e}"))?;
    assert_eq!(decoded_v2, prog_v2);
    let printed_v2 = program_to_rls(&prog_v2);
    assert!(printed_v2.contains("worker_safe=true"));
    assert!(disassemble_rl(&prog_v2).contains("[worker_safe]"));
    let reassembled_v2 =
        assemble_rls(&printed_v2).map_err(|e| format!("reassemble printed_v2: {e}"))?;
    assert_eq!(reassembled_v2.to_rl_bytes(), rl_v2);

    // Stamping minor = 0 onto RLFF v2 image must fail with BadMagic before HashMismatch.
    let mut bad_minor0 = rl_v2;
    if let Some(m) = bad_minor0.get_mut(0..8) {
        m.copy_from_slice(&RL_MAGIC);
    }
    assert_eq!(
        RulProgram::from_rl_bytes(&bad_minor0),
        Err(RulFormatError::BadMagic)
    );

    // Reject duplicate worker_safe and invalid booleans in .rls.
    assert!(assemble_rls(
        "cap FFI\nffi 0 lib=\"libc.so.6\" sym=\"abs\" params=i64 ret=i64 worker_safe=true worker_safe=false\nnode $a = ConstI64 i64x1 const_i64=1\noutput $a\n"
    )
    .is_err());
    assert!(assemble_rls(
        "cap FFI\nffi 0 lib=\"libc.so.6\" sym=\"abs\" params=i64 ret=i64 worker_safe=yes\nnode $a = ConstI64 i64x1 const_i64=1\noutput $a\n"
    )
    .is_err());

    // 3. Verifier O(N + E) FFI split:
    //    3a. Worker calling FfiBuf (ptr_nul) + worker_safe=true FfiCall directly,
    //        transitively, and via CallTable MUST verify cleanly.
    let ok_worker_rls = r#"
cap TASK|DIVERGE|FFI
ffi 0 lib="libc.so.6" sym="strlen" params=ptr_nul ret=i64 worker_safe=true
ffi 1 lib="libc.so.6" sym="abs" params=i64 ret=i64

call_table 0 funcs=0

proof 2 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof 3 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 5 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 6 rule=func_region_effect func=0 slot=0 pre=owned post=moved
proof 7 rule=func_region_effect func=1 slot=0 pre=owned post=moved
proof 8 rule=func_region_effect func=2 slot=none pre=owned post=owned

node $f0 = Func i64x1 a=0 b=0
node $p0 = LocalGet i64x1 a=0 b=0
node $c8 = ConstI64 i64x1 const_i64=8
node $mk = RegionNew u8x1 a=0 b=$c8
node $z0 = ConstI64 i64x1 const_i64=0
node $b0_i = ConstI64 i64x1 const_i64=65
node $b0 = Cast u8x1 a=$b0_i b=0
node $z1 = ConstI64 i64x1 const_i64=1
node $nul = Cast u8x1 a=$z0 b=0
node $s0 = RegionStore u8x1 a=0 b=$z0 c=$b0
node $s1 = RegionStore u8x1 a=0 b=$z1 c=$nul
node $ls = RegionLease u8x1 a=0 b=0
node $len2 = ConstI64 i64x1 const_i64=2
node $buf = FfiBuf i64x1 a=0 b=ptr_nul c=$z0 d=$len2
node $slen = FfiCall i64x1 a=0 b=$buf c=none d=none
node $el = RegionEndLease u8x1 a=0 b=0
node $dr = RegionDrop u8x1 a=0 b=0
node $sum0 = Add i64x1 a=$slen b=$p0
node $end0 = End i64x1 a=$sum0 b=1

node $f1 = Func i64x1 a=1 b=0
node $warg = LocalGet i64x1 a=0 b=0
node $tidx = ConstI64 i64x1 const_i64=0
node $ind = CallIndirect i64x1 table=0 idx=$tidx b=$warg c=none
node $end1 = End i64x1 a=$ind b=1

node $f2 = Func i64x1 a=2 b=0
node $v = ConstI64 i64x1 const_i64=41
node $h = TaskSpawn i64x1 a=1 b=$v c=none
node $jr = TaskJoin i64x1 a=$h b=0
node $m = FfiCall i64x1 a=1 b=$jr c=none d=none
node $end2 = End i64x1 a=$m b=1
output $f2
"#;
    let ok_worker_prog =
        assemble_rls(ok_worker_rls).map_err(|e| format!("assemble ok_worker_rls: {e}"))?;
    verify_program(&ok_worker_prog).map_err(|e| format!("verify ok_worker_rls: {e:?}"))?;

    //    3b. CallTable-indirect main-only FfiCall in worker MUST fail with RUL-E064.
    let bad_direct = ok_worker_rls.replace("worker_safe=true", "worker_safe=false");
    let bad_direct_prog =
        assemble_rls(&bad_direct).map_err(|e| format!("assemble bad_direct: {e}"))?;
    let err_direct = verify_program(&bad_direct_prog).err().ok_or_else(|| {
        "expected FfiInTaskWorker on CallTable-indirect main-only FfiCall".to_owned()
    })?;
    assert!(matches!(
        err_direct.kind,
        VerifyErrorKind::FfiInTaskWorker { func_id: 1 }
    ));
    let diag_direct = diagnose_verify_error(&bad_direct_prog, &err_direct);
    assert_eq!(diag_direct.code, "RUL-E064");
    assert!(diag_direct.repair_hint.contains("worker_safe=true"));
    assert!(diag_direct.example_fix.contains("worker_safe=true"));

    // Mixed worker calling BOTH worker_safe=true (id=0) AND main-only (id=1) transitively -> MUST reject!
    let bad_mixed_rls = r#"
cap TASK|DIVERGE|FFI
ffi 0 lib="libc.so.6" sym="abs" params=i64 ret=i64 worker_safe=true
ffi 1 lib="libc.so.6" sym="labs" params=i64 ret=i64

proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 3 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 4 rule=func_region_effect func=0 slot=none pre=owned post=owned
proof 5 rule=func_region_effect func=1 slot=none pre=owned post=owned
proof 6 rule=func_region_effect func=2 slot=none pre=owned post=owned

node $f0 = Func i64x1 a=0 b=0
node $a0 = LocalGet i64x1 a=0 b=0
node $r0 = FfiCall i64x1 a=1 b=$a0 c=none d=none
node $e0 = End i64x1 a=$r0 b=1

node $f1 = Func i64x1 a=1 b=0
node $a1 = LocalGet i64x1 a=0 b=0
node $ok = FfiCall i64x1 a=0 b=$a1 c=none d=none
node $tr = Call i64x1 a=0 b=$ok c=none
node $e1 = End i64x1 a=$tr b=1

node $f2 = Func i64x1 a=2 b=0
node $c = ConstI64 i64x1 const_i64=-7
node $h = TaskSpawn i64x1 a=1 b=$c c=none
node $j = TaskJoin i64x1 a=$h b=0
node $e2 = End i64x1 a=$j b=1
output $f2
"#;
    let bad_mixed_prog =
        assemble_rls(bad_mixed_rls).map_err(|e| format!("assemble bad_mixed: {e}"))?;
    let err_mixed = verify_program(&bad_mixed_prog)
        .err()
        .ok_or_else(|| "expected FfiInTaskWorker on mixed transitive main-only FFI".to_owned())?;
    assert!(matches!(
        err_mixed.kind,
        VerifyErrorKind::FfiInTaskWorker { func_id: 1 }
    ));

    // 4. Linker deduplication & ConflictingFfiImport on mismatched worker_safe flags.
    let mod_lib_ws = assemble_rls(
        r#"
cap FFI
export func helper::abs 0
ffi 0 lib="libc.so.6" sym="abs" params=i64 ret=i64 worker_safe=true
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_region_effect func=0 slot=none pre=owned post=owned
node $f = Func i64x1 a=0 b=0
node $x = LocalGet i64x1 a=0 b=0
node $r = FfiCall i64x1 a=0 b=$x c=none d=none
node $end = End i64x1 a=$r b=1
output $f
"#,
    )
    .map_err(|e| format!("assemble mod_lib_ws: {e}"))?;

    let mod_app_ws = assemble_rls(
        r#"
cap TASK|DIVERGE|FFI
import func helper::abs 0
export func app::main 1
ffi 0 lib="libc.so.6" sym="abs" params=i64 ret=i64 worker_safe=true
c_export 0 func=1 sym="rul_app_abs" params=none ret=i64
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 3 rule=func_region_effect func=0 slot=none pre=owned post=owned
proof 4 rule=func_region_effect func=1 slot=none pre=owned post=owned
node $f = Func i64x1 a=1 b=0
node $v = ConstI64 i64x1 const_i64=-42
node $h = TaskSpawn i64x1 a=0 b=$v c=none
node $j = TaskJoin i64x1 a=$h b=0
node $end = End i64x1 a=$j b=1
output $f
"#,
    )
    .map_err(|e| format!("assemble mod_app_ws: {e}"))?;

    let mod_app_main_only = assemble_rls(
        r#"
cap TASK|DIVERGE|FFI
import func helper::abs 0
export func app::main 1
ffi 0 lib="libc.so.6" sym="abs" params=i64 ret=i64
c_export 0 func=1 sym="rul_app_abs" params=none ret=i64
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 3 rule=func_region_effect func=0 slot=none pre=owned post=owned
proof 4 rule=func_region_effect func=1 slot=none pre=owned post=owned
node $f = Func i64x1 a=1 b=0
node $v = ConstI64 i64x1 const_i64=-42
node $h = TaskSpawn i64x1 a=0 b=$v c=none
node $j = TaskJoin i64x1 a=$h b=0
node $end = End i64x1 a=$j b=1
output $f
"#,
    )
    .map_err(|e| format!("assemble mod_app_main_only: {e}"))?;

    // Matching worker_safe=true deduplicates cleanly in both link_modules & link_shared_modules.
    let linked_exec = link_modules(
        &[mod_lib_ws.clone(), mod_app_ws.clone()],
        &LinkOptions {
            entry_export: Some("app::main".to_owned()),
            capability_mask: Some(CAP_TASK | CAP_DIVERGE | CAP_FFI),
        },
    )
    .map_err(|e| format!("link_modules matching worker_safe: {e}"))?;
    assert!(linked_exec.program.uses_rlff_v2());
    let decoded_linked_ffi = linked_exec
        .program
        .decode_ffi_meta()
        .map_err(|e| format!("decode linked ffi: {e}"))?;
    assert_eq!(decoded_linked_ffi.imports.len(), 1);
    assert!(decoded_linked_ffi
        .imports
        .first()
        .is_some_and(FfiImport::is_worker_safe));

    let linked_so = link_shared_modules(
        &[mod_lib_ws.clone(), mod_app_ws],
        Some(CAP_TASK | CAP_DIVERGE | CAP_FFI),
    )
    .map_err(|e| format!("link_shared_modules matching worker_safe: {e}"))?;
    verify_shared_library(&linked_so.program).map_err(|e| format!("verify linked_so: {e:?}"))?;

    // Mismatched worker_safe across modules MUST fail closed with ConflictingFfiImport!
    let conflict_exec = link_modules(
        &[mod_lib_ws.clone(), mod_app_main_only.clone()],
        &LinkOptions {
            entry_export: Some("app::main".to_owned()),
            capability_mask: Some(CAP_TASK | CAP_DIVERGE | CAP_FFI),
        },
    );
    assert!(matches!(
        conflict_exec,
        Err(LinkError::ConflictingFfiImport {
            ref lib,
            ref sym,
            first_module: 0,
            second_module: 1,
        }) if lib == "libc.so.6" && sym == "abs"
    ));

    let conflict_so = link_shared_modules(
        &[mod_app_main_only, mod_lib_ws],
        Some(CAP_TASK | CAP_DIVERGE | CAP_FFI),
    );
    assert!(matches!(
        conflict_so,
        Err(LinkError::ConflictingFfiImport {
            ref lib,
            ref sym,
            first_module: 0,
            second_module: 1,
        }) if lib == "libc.so.6" && sym == "abs"
    ));

    Ok(())
}

// =========================================================================
// AC-2: pthread TLS Isolation, Concurrent 4-Worker SQLite3 WAL + SHA-256
//       (`Tier 0 == ET_EXEC == dlopen(ET_DYN .so)`), ET_DYN Worker Traps & Leaks
// =========================================================================

/// Builds a program spawning 8 concurrent `pthread` workers that each fetch `__errno_location()`,
/// write a distinct sentinel into `*errno`, synchronize across a two-channel barrier so all 8
/// threads overlap simultaneously, read back `*errno` to verify zero cross-thread clobbering, and
/// return `1` on intact TLS. Main verifies all 8 `errno` pointers are pairwise distinct and every
/// worker preserved its exact `errno`, returning `1008` on full pass.
fn build_tls_errno_isolation_program(with_c_export: bool) -> Result<RulProgram, String> {
    let export_line = if with_c_export {
        "c_export 0 func=1 sym=\"rul_tls_errno_test\" params=none ret=i64\n"
    } else {
        ""
    };
    let errno_sym = if cfg!(target_os = "macos") {
        "__error"
    } else if cfg!(target_os = "windows") {
        "_errno"
    } else {
        "__errno_location"
    };
    let rls = format!(
        r#"
cap TASK|DIVERGE|FFI
ffi 0 lib="libc.so.6" sym="{errno_sym}" params=none ret=i64 worker_safe=true
ffi 1 lib="libc.so.6" sym="memcpy" params=i64,ptr_ro,i64 ret=i64 worker_safe=true
ffi 2 lib="libc.so.6" sym="memmove" params=ptr_mut,i64,i64 ret=i64 worker_safe=true
{export_line}
chan 0 cap=16 kind=i64
chan 1 cap=16 kind=i64

proof 3 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof 4 rule=region_decl target=1 lo=0 hi=64 witness=i64:plain
proof 5 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 6 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 7 rule=func_region_effect func=0 slot=0 pre=owned post=moved
proof 8 rule=func_region_effect func=1 slot=1 pre=owned post=moved

node $f0 = Func i64x1 a=0 b=0
node $wid = LocalGet i64x1 a=0 b=0
node $c8 = ConstI64 i64x1 const_i64=8
node $mk0 = RegionNew u8x1 a=0 b=$c8
node $eptr = FfiCall i64x1 a=0 b=none c=none d=none
node $k100 = ConstI64 i64x1 const_i64=100
node $sent = Add i64x1 a=$k100 b=$wid
node $sent_u8 = Cast u8x1 a=$sent b=0
node $z0 = ConstI64 i64x1 const_i64=0
node $z0_u8 = Cast u8x1 a=$z0 b=0
node $z1 = ConstI64 i64x1 const_i64=1
node $z2 = ConstI64 i64x1 const_i64=2
node $z3 = ConstI64 i64x1 const_i64=3
node $st0 = RegionStore u8x1 a=0 b=$z0 c=$sent_u8
node $st1 = RegionStore u8x1 a=0 b=$z1 c=$z0_u8
node $st2 = RegionStore u8x1 a=0 b=$z2 c=$z0_u8
node $st3 = RegionStore u8x1 a=0 b=$z3 c=$z0_u8
node $ls0 = RegionLease u8x1 a=0 b=0
node $c4 = ConstI64 i64x1 const_i64=4
node $bro = FfiBuf i64x1 a=0 b=ptr_ro c=$z0 d=$c4
node $wr = FfiCall i64x1 a=1 b=$eptr c=$bro d=$c4
node $el0 = RegionEndLease u8x1 a=0 b=0
node $snd = ChanSend i64x1 a=0 b=$eptr
node $go = ChanRecv i64x1 a=1 b=0
node $stz = RegionStore u8x1 a=0 b=$z0 c=$z0_u8
node $bmut = FfiBuf i64x1 a=0 b=ptr_mut c=$z0 d=$c4
node $rd = FfiCall i64x1 a=2 b=$bmut c=$eptr d=$c4
node $got_u8 = RegionLoad u8x1 a=0 b=$z0
node $got = Cast i64x1 a=$got_u8 b=0
node $dr0 = RegionDrop u8x1 a=0 b=0
node $one = ConstI64 i64x1 const_i64=1
node $setok0 = LocalSet i64x1 a=1 b=$z0
node $eq = CmpEq maskx1 a=$got b=$sent
node $if0 = If i64x1 a=$eq b=0
node $setok1 = LocalSet i64x1 a=1 b=$one
node $eif0 = End i64x1 a=0 b=0
node $ok = LocalGet i64x1 a=1 b=0
node $end0 = End i64x1 a=$ok b=1

node $f1 = Func i64x1 a=1 b=0
node $c16 = ConstI64 i64x1 const_i64=16
node $mk1 = RegionNew i64x1 a=1 b=$c16
node $n8 = ConstI64 i64x1 const_i64=8
node $z = ConstI64 i64x1 const_i64=0
node $one1 = ConstI64 i64x1 const_i64=1
node $seti0 = LocalSet i64x1 a=0 b=$z
node $blk_sp = Block i64x1 a=0 b=0
node $lp_sp = Loop i64x1 a=0 b=0
node $i0 = LocalGet i64x1 a=0 b=0
node $lt0 = CmpLt maskx1 a=$i0 b=$n8
node $done0 = MaskNot maskx1 a=$lt0 b=0
node $br0 = BrIf i64x1 a=$done0 b=1
node $wid1 = Add i64x1 a=$i0 b=$one1
node $h = TaskSpawn i64x1 a=0 b=$wid1 c=none
node $sh = RegionStore i64x1 a=1 b=$i0 c=$h
node $ni0 = Add i64x1 a=$i0 b=$one1
node $seti1 = LocalSet i64x1 a=0 b=$ni0
node $cont0 = Br i64x1 a=0 b=0
node $end_sp = End i64x1 a=0 b=0
node $end_bsp = End i64x1 a=0 b=0

node $seti2 = LocalSet i64x1 a=0 b=$z
node $blk_rc = Block i64x1 a=0 b=0
node $lp_rc = Loop i64x1 a=0 b=0
node $i1 = LocalGet i64x1 a=0 b=0
node $lt1 = CmpLt maskx1 a=$i1 b=$n8
node $done1 = MaskNot maskx1 a=$lt1 b=0
node $br1 = BrIf i64x1 a=$done1 b=1
node $rc = ChanRecv i64x1 a=0 b=0
node $ptr = ChanRecvVal i64x1 a=0 b=0
node $idx_p = Add i64x1 a=$i1 b=$n8
node $sp = RegionStore i64x1 a=1 b=$idx_p c=$ptr
node $ni1 = Add i64x1 a=$i1 b=$one1
node $seti3 = LocalSet i64x1 a=0 b=$ni1
node $cont1 = Br i64x1 a=0 b=0
node $end_rc = End i64x1 a=0 b=0
node $end_brc = End i64x1 a=0 b=0

node $cl1 = ChanClose i64x1 a=1 b=0

node $setsum0 = LocalSet i64x1 a=1 b=$z
node $seti4 = LocalSet i64x1 a=0 b=$z
node $blk_jn = Block i64x1 a=0 b=0
node $lp_jn = Loop i64x1 a=0 b=0
node $i2 = LocalGet i64x1 a=0 b=0
node $lt2 = CmpLt maskx1 a=$i2 b=$n8
node $done2 = MaskNot maskx1 a=$lt2 b=0
node $br2 = BrIf i64x1 a=$done2 b=1
node $hv = RegionLoad i64x1 a=1 b=$i2
node $jr = TaskJoin i64x1 a=$hv b=0
node $s_cur = LocalGet i64x1 a=1 b=0
node $s_nxt = Add i64x1 a=$s_cur b=$jr
node $setsum1 = LocalSet i64x1 a=1 b=$s_nxt
node $ni2 = Add i64x1 a=$i2 b=$one1
node $seti5 = LocalSet i64x1 a=0 b=$ni2
node $cont2 = Br i64x1 a=0 b=0
node $end_jn = End i64x1 a=0 b=0
node $end_bjn = End i64x1 a=0 b=0

node $setuniq0 = LocalSet i64x1 a=2 b=$one1
node $seti6 = LocalSet i64x1 a=0 b=$z
node $blk_u1 = Block i64x1 a=0 b=0
node $lp_u1 = Loop i64x1 a=0 b=0
node $iu = LocalGet i64x1 a=0 b=0
node $ltu = CmpLt maskx1 a=$iu b=$n8
node $doneu = MaskNot maskx1 a=$ltu b=0
node $bru = BrIf i64x1 a=$doneu b=1
node $pi_idx = Add i64x1 a=$iu b=$n8
node $pi = RegionLoad i64x1 a=1 b=$pi_idx
node $j_init = Add i64x1 a=$iu b=$one1
node $setj0 = LocalSet i64x1 a=3 b=$j_init
node $blk_u2 = Block i64x1 a=0 b=0
node $lp_u2 = Loop i64x1 a=0 b=0
node $ju = LocalGet i64x1 a=3 b=0
node $ltj = CmpLt maskx1 a=$ju b=$n8
node $donej = MaskNot maskx1 a=$ltj b=0
node $brj = BrIf i64x1 a=$donej b=1
node $pj_idx = Add i64x1 a=$ju b=$n8
node $pj = RegionLoad i64x1 a=1 b=$pj_idx
node $same = CmpEq maskx1 a=$pi b=$pj
node $ifu = If i64x1 a=$same b=0
node $setuniq1 = LocalSet i64x1 a=2 b=$z
node $eifu = End i64x1 a=0 b=0
node $nj = Add i64x1 a=$ju b=$one1
node $setj1 = LocalSet i64x1 a=3 b=$nj
node $contj = Br i64x1 a=0 b=0
node $end_u2 = End i64x1 a=0 b=0
node $end_bu2 = End i64x1 a=0 b=0
node $niu = Add i64x1 a=$iu b=$one1
node $seti7 = LocalSet i64x1 a=0 b=$niu
node $contu = Br i64x1 a=0 b=0
node $end_u1 = End i64x1 a=0 b=0
node $end_bu1 = End i64x1 a=0 b=0

node $dr1 = RegionDrop i64x1 a=1 b=0
node $uniq = LocalGet i64x1 a=2 b=0
node $k1000 = ConstI64 i64x1 const_i64=1000
node $u1000 = Mul i64x1 a=$uniq b=$k1000
node $sum_ok = LocalGet i64x1 a=1 b=0
node $ans = Add i64x1 a=$u1000 b=$sum_ok
node $end1 = End i64x1 a=$ans b=1
output $f1
"#
    );
    assemble_rls(&rls).map_err(|e| format!("assemble tls_errno: {e}"))
}

/// Builds a concurrent 4-worker `SQLite3` (`libsqlite3.so.0` WAL + `busy_timeout`) + OpenSSL
/// `SHA-256` (`libcrypto.so.3`) program (`with_c_export == false` for standalone `ET_EXEC` /
/// `Tier 0`, `with_c_export == true` for `ET_DYN` `.so` / `execute_tier0_export_call`).
fn build_concurrent_sqlite_sha256_program(
    db_path: &str,
    with_c_export: bool,
) -> Result<RulProgram, String> {
    let mut db_path_hex = String::new();
    for &b in db_path.as_bytes() {
        let _ = std::fmt::Write::write_fmt(&mut db_path_hex, format_args!("{b:02x}"));
    }
    db_path_hex.push_str("00");
    let db_path_len = db_path.len() + 1;

    let setup_sql = "PRAGMA journal_mode=WAL; CREATE TABLE IF NOT EXISTS hashes(wid INTEGER PRIMARY KEY, digest INTEGER); DELETE FROM hashes;";
    let mut setup_hex = String::new();
    for &b in setup_sql.as_bytes() {
        let _ = std::fmt::Write::write_fmt(&mut setup_hex, format_args!("{b:02x}"));
    }
    setup_hex.push_str("00");
    let setup_len = setup_sql.len() + 1;

    let ins_sql = "INSERT INTO hashes(wid, digest) VALUES(?1, ?2);";
    let mut ins_hex = String::new();
    for &b in ins_sql.as_bytes() {
        let _ = std::fmt::Write::write_fmt(&mut ins_hex, format_args!("{b:02x}"));
    }
    ins_hex.push_str("00");
    let ins_len = ins_sql.len() + 1;

    let sel_sql = "SELECT SUM(digest) + COUNT(*) * 1000000 FROM hashes;";
    let mut sel_hex = String::new();
    for &b in sel_sql.as_bytes() {
        let _ = std::fmt::Write::write_fmt(&mut sel_hex, format_args!("{b:02x}"));
    }
    sel_hex.push_str("00");
    let sel_len = sel_sql.len() + 1;

    let export_line = if with_c_export {
        "c_export 0 func=1 sym=\"rul_sqlite_sha256_workers\" params=none ret=i64\n"
    } else {
        ""
    };

    // SQLITE_OPEN_READWRITE (2) | SQLITE_OPEN_CREATE (4) | SQLITE_OPEN_FULLMUTEX (0x00010000) = 65542
    let rls = format!(
        r#"
cap TASK|DIVERGE|FFI
ffi 0 lib="libsqlite3.so.0" sym="sqlite3_open_v2" params=ptr_nul,ptr_mut,i64,ptr_ro ret=i64 worker_safe=true
ffi 1 lib="libsqlite3.so.0" sym="sqlite3_busy_timeout" params=i64,i64 ret=i64 worker_safe=true
ffi 2 lib="libsqlite3.so.0" sym="sqlite3_exec" params=i64,ptr_nul,ptr_ro,ptr_ro,ptr_ro ret=i64 worker_safe=true
ffi 3 lib="libsqlite3.so.0" sym="sqlite3_prepare_v2" params=i64,ptr_nul,i64,ptr_mut,ptr_ro ret=i64 worker_safe=true
ffi 4 lib="libsqlite3.so.0" sym="sqlite3_bind_int64" params=i64,i64,i64 ret=i64 worker_safe=true
ffi 5 lib="libsqlite3.so.0" sym="sqlite3_step" params=i64 ret=i64 worker_safe=true
ffi 6 lib="libsqlite3.so.0" sym="sqlite3_column_int64" params=i64,i64 ret=i64 worker_safe=true
ffi 7 lib="libsqlite3.so.0" sym="sqlite3_finalize" params=i64 ret=i64 worker_safe=true
ffi 8 lib="libsqlite3.so.0" sym="sqlite3_close" params=i64 ret=i64 worker_safe=true
ffi 9 lib="libcrypto.so.3" sym="SHA256" params=ptr_ro,i64,ptr_mut ret=i64 worker_safe=true
{export_line}
data seg 0 hex "{db_path_hex}"
data seg 1 hex "{setup_hex}"
data seg 2 hex "{ins_hex}"
data seg 3 hex "{sel_hex}"
chan 0 cap=16 kind=i64

proof 6 rule=region_decl target=0 lo=0 hi=256 witness=u8:plain
proof 7 rule=region_decl target=1 lo=0 hi=64 witness=u8:plain
proof 8 rule=region_decl target=2 lo=0 hi=16 witness=i64:plain
proof 9 rule=region_decl target=3 lo=0 hi=16 witness=i64:plain
proof 10 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 11 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 12 rule=func_region_effect func=0 slot=0 pre=owned post=moved
proof 13 rule=func_region_effect func=0 slot=1 pre=owned post=moved
proof 14 rule=func_region_effect func=0 slot=2 pre=owned post=moved
proof 15 rule=func_region_effect func=1 slot=0 pre=owned post=moved
proof 16 rule=func_region_effect func=1 slot=2 pre=owned post=moved
proof 17 rule=func_region_effect func=1 slot=3 pre=owned post=moved

node $f0 = Func i64x1 a=0 b=0
node $wid = LocalGet i64x1 a=0 b=0
node $c256 = ConstI64 i64x1 const_i64=256
node $c64 = ConstI64 i64x1 const_i64=64
node $c4 = ConstI64 i64x1 const_i64=4
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $two = ConstI64 i64x1 const_i64=2
node $neg1 = ConstI64 i64x1 const_i64=-1
node $mk0 = RegionNew u8x1 a=0 b=$c256
node $mk1 = RegionNew u8x1 a=1 b=$c64
node $mk2 = RegionNew i64x1 a=2 b=$c4

node $b0_i = ConstI64 i64x1 const_i64=82
node $b1_i = ConstI64 i64x1 const_i64=85
node $b2_i = ConstI64 i64x1 const_i64=76
node $b3_i = ConstI64 i64x1 const_i64=45
node $b4_i = ConstI64 i64x1 const_i64=48
node $b5_i = Add i64x1 a=$b4_i b=$wid
node $b0 = Cast u8x1 a=$b0_i b=0
node $b1 = Cast u8x1 a=$b1_i b=0
node $b2 = Cast u8x1 a=$b2_i b=0
node $b3 = Cast u8x1 a=$b3_i b=0
node $b5 = Cast u8x1 a=$b5_i b=0
node $i0 = ConstI64 i64x1 const_i64=0
node $i1 = ConstI64 i64x1 const_i64=1
node $i2 = ConstI64 i64x1 const_i64=2
node $i3 = ConstI64 i64x1 const_i64=3
node $i4 = ConstI64 i64x1 const_i64=4
node $p0 = RegionStore u8x1 a=0 b=$i0 c=$b0
node $p1 = RegionStore u8x1 a=0 b=$i1 c=$b1
node $p2 = RegionStore u8x1 a=0 b=$i2 c=$b2
node $p3 = RegionStore u8x1 a=0 b=$i3 c=$b3
node $p4 = RegionStore u8x1 a=0 b=$i4 c=$b5
node $c5 = ConstI64 i64x1 const_i64=5
node $c32 = ConstI64 i64x1 const_i64=32
node $ls_in = RegionLease u8x1 a=0 b=0
node $in_buf = FfiBuf i64x1 a=0 b=ptr_ro c=$z d=$c5
node $dig_buf = FfiBuf i64x1 a=1 b=ptr_mut c=$z d=$c32
node $sha_ret = FfiCall i64x1 a=9 b=$in_buf c=$c5 d=$dig_buf
node $el_in = RegionEndLease u8x1 a=0 b=0

node $d0_u = RegionLoad u8x1 a=1 b=$i0
node $d1_u = RegionLoad u8x1 a=1 b=$i1
node $d2_u = RegionLoad u8x1 a=1 b=$i2
node $d3_u = RegionLoad u8x1 a=1 b=$i3
node $d0 = Cast i64x1 a=$d0_u b=0
node $d1 = Cast i64x1 a=$d1_u b=0
node $d2 = Cast i64x1 a=$d2_u b=0
node $d3 = Cast i64x1 a=$d3_u b=0
node $sh8 = ConstI64 i64x1 const_i64=8
node $sh16 = ConstI64 i64x1 const_i64=16
node $sh24 = ConstI64 i64x1 const_i64=24
node $t1 = Shl i64x1 a=$d1 b=$sh8
node $t2 = Shl i64x1 a=$d2 b=$sh16
node $t3 = Shl i64x1 a=$d3 b=$sh24
node $tag01 = BitOr i64x1 a=$d0 b=$t1
node $tag23 = BitOr i64x1 a=$t2 b=$t3
node $tag = BitOr i64x1 a=$tag01 b=$tag23

node $plen = ConstI64 i64x1 const_i64={db_path_len}
node $setp = LocalSet i64x1 a=1 b=$z
node $blk_cp = Block i64x1 a=0 b=0
node $lp_cp = Loop i64x1 a=0 b=0
node $ci = LocalGet i64x1 a=1 b=0
node $clt = CmpLt maskx1 a=$ci b=$plen
node $cdone = MaskNot maskx1 a=$clt b=0
node $cbr = BrIf i64x1 a=$cdone b=1
node $cb = ConstDataLoad u8x1 a=0 b=$ci
node $cs = RegionStore u8x1 a=0 b=$ci c=$cb
node $cni = Add i64x1 a=$ci b=$one
node $setp2 = LocalSet i64x1 a=1 b=$cni
node $ccont = Br i64x1 a=0 b=0
node $end_cp = End i64x1 a=0 b=0
node $end_bcp = End i64x1 a=0 b=0

node $ls_path = RegionLease u8x1 a=0 b=0
node $null_ro = FfiBuf i64x1 a=0 b=ptr_ro c=$neg1 d=$z
node $path_buf = FfiBuf i64x1 a=0 b=ptr_nul c=$z d=$plen
node $db_out = FfiBuf i64x1 a=2 b=ptr_mut c=$z d=$one
node $oflags = ConstI64 i64x1 const_i64=65542
node $ca_open = CallArg i64x1 proof=1 a=$null_ro b=none c=none
node $orc = FfiCall i64x1 a=0 b=$path_buf c=$db_out d=$oflags
node $el_path = RegionEndLease u8x1 a=0 b=0
node $db = RegionLoad i64x1 a=2 b=$z
node $tmo = ConstI64 i64x1 const_i64=5000
node $brc = FfiCall i64x1 a=1 b=$db c=$tmo d=none

node $ilen = ConstI64 i64x1 const_i64={ins_len}
node $seti = LocalSet i64x1 a=1 b=$z
node $blk_ci = Block i64x1 a=0 b=0
node $lp_ci = Loop i64x1 a=0 b=0
node $ii = LocalGet i64x1 a=1 b=0
node $ilt = CmpLt maskx1 a=$ii b=$ilen
node $idone = MaskNot maskx1 a=$ilt b=0
node $ibr = BrIf i64x1 a=$idone b=1
node $ib = ConstDataLoad u8x1 a=2 b=$ii
node $is = RegionStore u8x1 a=0 b=$ii c=$ib
node $ini = Add i64x1 a=$ii b=$one
node $seti2 = LocalSet i64x1 a=1 b=$ini
node $icont = Br i64x1 a=0 b=0
node $end_ci = End i64x1 a=0 b=0
node $end_bci = End i64x1 a=0 b=0

node $ls_ins = RegionLease u8x1 a=0 b=0
node $null_ro2 = FfiBuf i64x1 a=0 b=ptr_ro c=$neg1 d=$z
node $ins_buf = FfiBuf i64x1 a=0 b=ptr_nul c=$z d=$ilen
node $stmt_out = FfiBuf i64x1 a=2 b=ptr_mut c=$one d=$one
node $ca_prep = CallArg i64x1 proof=1 a=$stmt_out b=$null_ro2 c=none
node $prc = FfiCall i64x1 a=3 b=$db c=$ins_buf d=$neg1
node $el_ins = RegionEndLease u8x1 a=0 b=0
node $stmt = RegionLoad i64x1 a=2 b=$one
node $b1rc = FfiCall i64x1 a=4 b=$stmt c=$one d=$wid
node $b2rc = FfiCall i64x1 a=4 b=$stmt c=$two d=$tag
node $src = FfiCall i64x1 a=5 b=$stmt c=none d=none
node $frc = FfiCall i64x1 a=7 b=$stmt c=none d=none
node $crc = FfiCall i64x1 a=8 b=$db c=none d=none

node $snd = ChanSend i64x1 a=0 b=$tag
node $dr0 = RegionDrop u8x1 a=0 b=0
node $dr1 = RegionDrop u8x1 a=1 b=0
node $dr2 = RegionDrop i64x1 a=2 b=0
node $end0 = End i64x1 a=$src b=1

node $f1 = Func i64x1 a=1 b=0
node $m256 = ConstI64 i64x1 const_i64=256
node $m8 = ConstI64 i64x1 const_i64=8
node $mz = ConstI64 i64x1 const_i64=0
node $m1 = ConstI64 i64x1 const_i64=1
node $m4 = ConstI64 i64x1 const_i64=4
node $mneg1 = ConstI64 i64x1 const_i64=-1
node $mmk0 = RegionNew u8x1 a=0 b=$m256
node $mmk2 = RegionNew i64x1 a=2 b=$m8
node $mmk3 = RegionNew i64x1 a=3 b=$m8

node $mplen = ConstI64 i64x1 const_i64={db_path_len}
node $msetp = LocalSet i64x1 a=0 b=$mz
node $mblk_cp = Block i64x1 a=0 b=0
node $mlp_cp = Loop i64x1 a=0 b=0
node $mci = LocalGet i64x1 a=0 b=0
node $mclt = CmpLt maskx1 a=$mci b=$mplen
node $mcdone = MaskNot maskx1 a=$mclt b=0
node $mcbr = BrIf i64x1 a=$mcdone b=1
node $mcb = ConstDataLoad u8x1 a=0 b=$mci
node $mcs = RegionStore u8x1 a=0 b=$mci c=$mcb
node $mcni = Add i64x1 a=$mci b=$m1
node $msetp2 = LocalSet i64x1 a=0 b=$mcni
node $mccont = Br i64x1 a=0 b=0
node $mend_cp = End i64x1 a=0 b=0
node $mend_bcp = End i64x1 a=0 b=0

node $mls_p = RegionLease u8x1 a=0 b=0
node $mnull1 = FfiBuf i64x1 a=0 b=ptr_ro c=$mneg1 d=$mz
node $mpbuf = FfiBuf i64x1 a=0 b=ptr_nul c=$mz d=$mplen
node $mdb_out = FfiBuf i64x1 a=2 b=ptr_mut c=$mz d=$m1
node $moflags = ConstI64 i64x1 const_i64=65542
node $mca_open = CallArg i64x1 proof=1 a=$mnull1 b=none c=none
node $morc = FfiCall i64x1 a=0 b=$mpbuf c=$mdb_out d=$moflags
node $mel_p = RegionEndLease u8x1 a=0 b=0
node $mdb = RegionLoad i64x1 a=2 b=$mz
node $mtmo = ConstI64 i64x1 const_i64=5000
node $mbrc = FfiCall i64x1 a=1 b=$mdb c=$mtmo d=none

node $mslen = ConstI64 i64x1 const_i64={setup_len}
node $msets = LocalSet i64x1 a=0 b=$mz
node $mblk_cs = Block i64x1 a=0 b=0
node $mlp_cs = Loop i64x1 a=0 b=0
node $msi = LocalGet i64x1 a=0 b=0
node $mslt = CmpLt maskx1 a=$msi b=$mslen
node $msdone = MaskNot maskx1 a=$mslt b=0
node $msbr = BrIf i64x1 a=$msdone b=1
node $msb = ConstDataLoad u8x1 a=1 b=$msi
node $mss = RegionStore u8x1 a=0 b=$msi c=$msb
node $msni = Add i64x1 a=$msi b=$m1
node $msets2 = LocalSet i64x1 a=0 b=$msni
node $mscont = Br i64x1 a=0 b=0
node $mend_cs = End i64x1 a=0 b=0
node $mend_bcs = End i64x1 a=0 b=0

node $mls_s = RegionLease u8x1 a=0 b=0
node $mnull2 = FfiBuf i64x1 a=0 b=ptr_ro c=$mneg1 d=$mz
node $msbuf = FfiBuf i64x1 a=0 b=ptr_nul c=$mz d=$mslen
node $mca_ex = CallArg i64x1 proof=1 a=$mnull2 b=$mnull2 c=none
node $merc = FfiCall i64x1 a=2 b=$mdb c=$msbuf d=$mnull2
node $mel_s = RegionEndLease u8x1 a=0 b=0

node $msetw = LocalSet i64x1 a=0 b=$mz
node $mblk_sp = Block i64x1 a=0 b=0
node $mlp_sp = Loop i64x1 a=0 b=0
node $wi = LocalGet i64x1 a=0 b=0
node $wlt = CmpLt maskx1 a=$wi b=$m4
node $wdone = MaskNot maskx1 a=$wlt b=0
node $wbr = BrIf i64x1 a=$wdone b=1
node $wid_val = Add i64x1 a=$wi b=$m1
node $wh = TaskSpawn i64x1 a=0 b=$wid_val c=none
node $ws = RegionStore i64x1 a=3 b=$wi c=$wh
node $wni = Add i64x1 a=$wi b=$m1
node $msetw2 = LocalSet i64x1 a=0 b=$wni
node $wcont = Br i64x1 a=0 b=0
node $mend_sp = End i64x1 a=0 b=0
node $mend_bsp = End i64x1 a=0 b=0

node $msetcsum = LocalSet i64x1 a=1 b=$mz
node $msetr = LocalSet i64x1 a=0 b=$mz
node $mblk_rc = Block i64x1 a=0 b=0
node $mlp_rc = Loop i64x1 a=0 b=0
node $ri = LocalGet i64x1 a=0 b=0
node $rlt = CmpLt maskx1 a=$ri b=$m4
node $rdone = MaskNot maskx1 a=$rlt b=0
node $rbr = BrIf i64x1 a=$rdone b=1
node $cr = ChanRecv i64x1 a=0 b=0
node $cv = ChanRecvVal i64x1 a=0 b=0
node $cs_cur = LocalGet i64x1 a=1 b=0
node $cs_nxt = Add i64x1 a=$cs_cur b=$cv
node $msetcsum2 = LocalSet i64x1 a=1 b=$cs_nxt
node $rni = Add i64x1 a=$ri b=$m1
node $msetr2 = LocalSet i64x1 a=0 b=$rni
node $rcont = Br i64x1 a=0 b=0
node $mend_rc = End i64x1 a=0 b=0
node $mend_brc = End i64x1 a=0 b=0

node $msetj = LocalSet i64x1 a=0 b=$mz
node $mblk_jn = Block i64x1 a=0 b=0
node $mlp_jn = Loop i64x1 a=0 b=0
node $ji = LocalGet i64x1 a=0 b=0
node $jlt = CmpLt maskx1 a=$ji b=$m4
node $jdone = MaskNot maskx1 a=$jlt b=0
node $jbr = BrIf i64x1 a=$jdone b=1
node $jh = RegionLoad i64x1 a=3 b=$ji
node $jr = TaskJoin i64x1 a=$jh b=0
node $jni = Add i64x1 a=$ji b=$m1
node $msetj2 = LocalSet i64x1 a=0 b=$jni
node $jcont = Br i64x1 a=0 b=0
node $mend_jn = End i64x1 a=0 b=0
node $mend_bjn = End i64x1 a=0 b=0

node $mqlen = ConstI64 i64x1 const_i64={sel_len}
node $msetq = LocalSet i64x1 a=0 b=$mz
node $mblk_cq = Block i64x1 a=0 b=0
node $mlp_cq = Loop i64x1 a=0 b=0
node $qi = LocalGet i64x1 a=0 b=0
node $qlt = CmpLt maskx1 a=$qi b=$mqlen
node $qdone = MaskNot maskx1 a=$qlt b=0
node $qbr = BrIf i64x1 a=$qdone b=1
node $qb = ConstDataLoad u8x1 a=3 b=$qi
node $qs = RegionStore u8x1 a=0 b=$qi c=$qb
node $qni = Add i64x1 a=$qi b=$m1
node $msetq2 = LocalSet i64x1 a=0 b=$qni
node $qcont = Br i64x1 a=0 b=0
node $mend_cq = End i64x1 a=0 b=0
node $mend_bcq = End i64x1 a=0 b=0

node $mls_q = RegionLease u8x1 a=0 b=0
node $mnull3 = FfiBuf i64x1 a=0 b=ptr_ro c=$mneg1 d=$mz
node $mqbuf = FfiBuf i64x1 a=0 b=ptr_nul c=$mz d=$mqlen
node $mstmt_out = FfiBuf i64x1 a=2 b=ptr_mut c=$m1 d=$m1
node $mca_qp = CallArg i64x1 proof=1 a=$mstmt_out b=$mnull3 c=none
node $mqprc = FfiCall i64x1 a=3 b=$mdb c=$mqbuf d=$mneg1
node $mel_q = RegionEndLease u8x1 a=0 b=0
node $mstmt = RegionLoad i64x1 a=2 b=$m1
node $mqsrc = FfiCall i64x1 a=5 b=$mstmt c=none d=none
node $db_sum = FfiCall i64x1 a=6 b=$mstmt c=$mz d=none
node $mqfrc = FfiCall i64x1 a=7 b=$mstmt c=none d=none
node $mcrc = FfiCall i64x1 a=8 b=$mdb c=none d=none

node $chan_sum = LocalGet i64x1 a=1 b=0
node $k4m = ConstI64 i64x1 const_i64=4000000
node $exp_db = Add i64x1 a=$chan_sum b=$k4m
node $setans0 = LocalSet i64x1 a=2 b=$mneg1
node $ok_eq = CmpEq maskx1 a=$db_sum b=$exp_db
node $if_ok = If i64x1 a=$ok_eq b=0
node $setans1 = LocalSet i64x1 a=2 b=$db_sum
node $eif_ok = End i64x1 a=0 b=0
node $final_ans = LocalGet i64x1 a=2 b=0
node $mdr0 = RegionDrop u8x1 a=0 b=0
node $mdr2 = RegionDrop i64x1 a=2 b=0
node $mdr3 = RegionDrop i64x1 a=3 b=0
node $mend = End i64x1 a=$final_ans b=1
output $f1
"#
    );
    assemble_rls(&rls).map_err(|e| format!("assemble concurrent_sqlite_sha256: {e}"))
}

/// Builds an `ET_DYN` shared library using `TaskSpawn`/`TaskJoin` (with empty `ffi_meta`, testing
/// D-3 automatic `pthread` lowering in `.so`) exposing normal worker join, worker traps `70`/`71`/`73`,
/// parent trap with an unjoined live worker, and normal return with unjoined live workers.
fn build_et_dyn_worker_trap_and_cleanup_lib() -> Result<RulProgram, String> {
    let rls = r#"
cap TASK|DIVERGE
c_export 0 func=5 sym="rul_worker_sum" params=i64 ret=i64
c_export 1 func=6 sym="rul_worker_trap70" params=none ret=i64
c_export 2 func=7 sym="rul_worker_trap71" params=none ret=i64
c_export 3 func=8 sym="rul_worker_trap73" params=none ret=i64
c_export 4 func=9 sym="rul_parent_trap_live_worker" params=none ret=i64
c_export 5 func=10 sym="rul_unjoined_workers_ok" params=none ret=i64

chan 0 cap=8 kind=i64

proof 2 rule=region_decl target=0 lo=0 hi=64 witness=i64:plain
proof 3 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 5 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 6 rule=func_sig target=3 lo=0 hi=0 witness=i64
proof 7 rule=func_sig target=4 lo=0 hi=0 witness=i64
proof 8 rule=func_sig target=5 lo=1 hi=i64 witness=i64
proof 9 rule=func_sig target=6 lo=0 hi=0 witness=i64
proof 10 rule=func_sig target=7 lo=0 hi=0 witness=i64
proof 11 rule=func_sig target=8 lo=0 hi=0 witness=i64
proof 12 rule=func_sig target=9 lo=0 hi=0 witness=i64
proof 13 rule=func_sig target=10 lo=0 hi=0 witness=i64

proof 14 rule=func_region_effect func=0 slot=0 pre=owned post=moved
proof 15 rule=func_region_effect func=1 slot=none pre=owned post=owned
proof 16 rule=func_region_effect func=2 slot=0 pre=owned post=moved
proof 17 rule=func_region_effect func=3 slot=none pre=owned post=owned
proof 18 rule=func_region_effect func=4 slot=0 pre=owned post=moved
proof 19 rule=func_region_effect func=5 slot=none pre=owned post=owned
proof 20 rule=func_region_effect func=6 slot=none pre=owned post=owned
proof 21 rule=func_region_effect func=7 slot=none pre=owned post=owned
proof 22 rule=func_region_effect func=8 slot=none pre=owned post=owned
proof 23 rule=func_region_effect func=9 slot=none pre=owned post=owned
proof 24 rule=func_region_effect func=10 slot=none pre=owned post=owned

node $f0 = Func i64x1 a=0 b=0
node $a0 = LocalGet i64x1 a=0 b=0
node $c4 = ConstI64 i64x1 const_i64=4
node $mk0 = RegionNew i64x1 a=0 b=$c4
node $z0 = ConstI64 i64x1 const_i64=0
node $sq = Mul i64x1 a=$a0 b=$a0
node $st0 = RegionStore i64x1 a=0 b=$z0 c=$sq
node $ld0 = RegionLoad i64x1 a=0 b=$z0
node $dr0 = RegionDrop i64x1 a=0 b=0
node $e0 = End i64x1 a=$ld0 b=1

node $f1 = Func i64x1 a=1 b=0
node $zf1 = ConstF64 f64x1 const=0.0
node $nan1 = Div f64x1 a=$zf1 b=$zf1
node $ca70 = AssertContract f64x1 a=$nan1 b=0
node $z1 = ConstI64 i64x1 const_i64=0
node $e1 = End i64x1 a=$z1 b=1

node $f2 = Func i64x1 a=2 b=0
node $c2_i = ConstI64 i64x1 const_i64=2
node $mk2 = RegionNew i64x1 a=0 b=$c2_i
node $oob = ConstI64 i64x1 const_i64=99
node $bad_ld = RegionLoad i64x1 a=0 b=$oob
node $dr2 = RegionDrop i64x1 a=0 b=0
node $e2 = End i64x1 a=$bad_ld b=1

node $f3 = Func i64x1 a=3 b=0
node $zf = ConstF64 f64x1 const=0.0
node $nan = Div f64x1 a=$zf b=$zf
node $bad_cast = Cast i64x1 a=$nan b=0
node $e3 = End i64x1 a=$bad_cast b=1

node $f4 = Func i64x1 a=4 b=0
node $c8 = ConstI64 i64x1 const_i64=8
node $mk4 = RegionNew i64x1 a=0 b=$c8
node $rc4 = ChanRecv i64x1 a=0 b=0
node $dr4 = RegionDrop i64x1 a=0 b=0
node $e4 = End i64x1 a=$rc4 b=1

node $f5 = Func i64x1 a=5 b=0
node $base = LocalGet i64x1 a=0 b=0
node $one = ConstI64 i64x1 const_i64=1
node $two = ConstI64 i64x1 const_i64=2
node $v1 = Add i64x1 a=$base b=$one
node $v2 = Add i64x1 a=$base b=$two
node $h1 = TaskSpawn i64x1 a=0 b=$v1 c=none
node $h2 = TaskSpawn i64x1 a=0 b=$v2 c=none
node $j1 = TaskJoin i64x1 a=$h1 b=0
node $j2 = TaskJoin i64x1 a=$h2 b=0
node $sum5 = Add i64x1 a=$j1 b=$j2
node $e5 = End i64x1 a=$sum5 b=1

node $f6 = Func i64x1 a=6 b=0
node $h6 = TaskSpawn i64x1 a=1 b=none c=none
node $j6 = TaskJoin i64x1 a=$h6 b=0
node $e6 = End i64x1 a=$j6 b=1

node $f7 = Func i64x1 a=7 b=0
node $h7 = TaskSpawn i64x1 a=2 b=none c=none
node $j7 = TaskJoin i64x1 a=$h7 b=0
node $e7 = End i64x1 a=$j7 b=1

node $f8 = Func i64x1 a=8 b=0
node $h8 = TaskSpawn i64x1 a=3 b=none c=none
node $j8 = TaskJoin i64x1 a=$h8 b=0
node $e8 = End i64x1 a=$j8 b=1

node $f9 = Func i64x1 a=9 b=0
node $h9 = TaskSpawn i64x1 a=4 b=none c=none
node $zf9 = ConstF64 f64x1 const=0.0
node $nan9 = Div f64x1 a=$zf9 b=$zf9
node $tr9 = AssertContract f64x1 a=$nan9 b=0
node $z9 = ConstI64 i64x1 const_i64=0
node $e9 = End i64x1 a=$z9 b=1

node $f10 = Func i64x1 a=10 b=0
node $h10a = TaskSpawn i64x1 a=4 b=none c=none
node $h10b = TaskSpawn i64x1 a=4 b=none c=none
node $k42 = ConstI64 i64x1 const_i64=42
node $e10 = End i64x1 a=$k42 b=1
output $f10
"#;
    assemble_rls(rls).map_err(|e| format!("assemble et_dyn_worker_trap: {e}"))
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "AC-2 verifies static SYS_clone preservation, 8-worker pthread TLS isolation, 4-worker SQLite3 WAL + OpenSSL SHA-256 parity across Tier0/ET_EXEC/ET_DYN, and 100-call zero-leak worker trap isolation"
)]
fn test_v11_worker_ffi_pthread_tls_sqlite_sha256_and_so_traps() -> Result<(), String> {
    let dir = TempDirGuard::new("ac2")?;
    let host_target = AotTarget::host();

    // 1. Pure non-FFI ET_EXEC with TaskSpawn preserves 100% static zero-libc SYS_clone on Linux
    //    (0 PT_INTERP, 0 PT_DYNAMIC), or valid Mach-O 64 on macOS.
    let static_task_prog = assemble_rls(
        r#"
cap TASK|DIVERGE
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 3 rule=func_region_effect func=0 slot=none pre=owned post=owned
proof 4 rule=func_region_effect func=1 slot=none pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $a = LocalGet i64x1 a=0 b=0
node $one = ConstI64 i64x1 const_i64=1
node $s = Add i64x1 a=$a b=$one
node $e0 = End i64x1 a=$s b=1
node $f1 = Func i64x1 a=1 b=0
node $v = ConstI64 i64x1 const_i64=41
node $h = TaskSpawn i64x1 a=0 b=$v c=none
node $j = TaskJoin i64x1 a=$h b=0
node $e1 = End i64x1 a=$j b=1
output $f1
"#,
    )
    .map_err(|e| format!("assemble static_task_prog: {e}"))?;
    let (static_elf, _) = compile_to_elf64_bytes_for_target(&static_task_prog, host_target)
        .map_err(|e| format!("compile static_task_prog: {e}"))?;
    match host_target {
        AotTarget::X86_64Linux | AotTarget::AArch64Linux => {
            let (host_machine, host_reloc, host_exec_base) = match host_target {
                AotTarget::X86_64Linux => (62u16, 6u64, 0x0040_0000u64),
                AotTarget::AArch64Linux => (183u16, 1025u64, 0x0040_0000u64),
                AotTarget::AArch64Macos | AotTarget::X86_64Windows => (183u16, 0u64, 0u64),
            };
            let (s_libs, s_syms, s_interp) = parse_elf64_dynamic_imports(
                &static_elf,
                2,
                host_machine,
                host_reloc,
                host_exec_base,
            )?;
            assert!(!s_interp, "pure non-FFI ET_EXEC must have zero PT_INTERP");
            assert!(
                s_libs.is_empty(),
                "pure non-FFI ET_EXEC must have zero DT_NEEDED"
            );
            assert!(
                s_syms.is_empty(),
                "pure non-FFI ET_EXEC must have zero dynamic relocs"
            );
        }
        AotTarget::AArch64Macos => {
            let info = crate::aot_macos::validate_macho64_image(
                &static_elf,
                false,
                "v11_static_task_macos",
            )?;
            assert_eq!(info.loaded_dylibs, vec!["/usr/lib/libSystem.B.dylib"]);
        }
        AotTarget::X86_64Windows => {
            crate::aot_windows::validate_pe64_image(&static_elf, false, "v11_static_task_windows")?;
            let imports = crate::aot_windows::list_pe64_imports(&static_elf)?;
            assert!(
                imports
                    .iter()
                    .any(|(d, _)| d.eq_ignore_ascii_case("kernel32.dll")),
                "Windows PE32+ must import kernel32.dll"
            );
        }
    }

    // 2. Per-thread `libc` TLS isolation (`__errno_location()` across 8 concurrent workers):
    //    `Tier 0 == ET_EXEC == dlopen(ET_DYN .so)` -> 1008.
    let tls_exec_prog = build_tls_errno_isolation_program(false)?;
    let tls_so_prog = build_tls_errno_isolation_program(true)?;
    verify_program(&tls_exec_prog).map_err(|e| format!("verify tls_exec: {e:?}"))?;
    verify_shared_library(&tls_so_prog).map_err(|e| format!("verify tls_so: {e:?}"))?;

    let t0_tls = execute_tier0_with_io(
        &tls_exec_prog,
        &[],
        &Tier0IoEnv {
            args: &[],
            stdin: b"",
            cwd: None,
        },
    )
    .map_err(|e| format!("Tier 0 tls_exec failed: {e}"))?;
    assert_eq!(t0_tls.exit_code, 0);
    let t0_tls_val = scalar_i64(
        &t0_tls
            .report
            .ok_or_else(|| "Tier 0 tls missing report".to_owned())?
            .output,
    )?;
    assert_eq!(
        t0_tls_val, 1008,
        "Tier 0 8-worker TLS isolation expected 1008 (unique TLS blocks + zero errno clobber)"
    );

    let tls_exe_path = dir.0.join("tls_errno.elf");
    compile_rl_to_executable(&tls_exec_prog, &tls_exe_path)
        .map_err(|e| format!("compile tls_errno.elf: {e}"))?;
    let tls_aot_out = run_compiled_structured_executable(&tls_exe_path, b"")
        .map_err(|e| format!("run tls_errno.elf: {e}"))?;
    let aot_tls_val = i64::from_le_bytes(
        tls_aot_out
            .get(0..8)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| format!("tls_errno.elf stdout len {} != 8", tls_aot_out.len()))?,
    );
    assert_eq!(aot_tls_val, 1008);

    let t0_so_tls = execute_tier0_export_call(&tls_so_prog, "rul_tls_errno_test", &mut [])
        .map_err(|e| format!("Tier 0 export tls_so failed: {e}"))?;
    assert_eq!(t0_so_tls.status, RUL_ABI_OK);
    assert_eq!(t0_so_tls.bits, 1008);

    let so_ext = host_target.shared_lib_extension();
    let tls_so_path = dir.0.join(format!("libtls_errno.{so_ext}"));
    compile_shared_lib_elf64_for_target(&tls_so_prog, &tls_so_path, host_target)
        .map_err(|e| format!("compile libtls_errno.so: {e}"))?;

    // 3. Concurrent 4-worker SQLite3 WAL + OpenSSL SHA-256 pipeline across Tier 0 == ET_EXEC == ET_DYN .so.
    let db_t0 = dir.0.join("wal_t0.sqlite");
    let db_aot = dir.0.join("wal_aot.sqlite");
    let db_so = dir.0.join("wal_so.sqlite");
    let db_t0_so = dir.0.join("wal_t0_so.sqlite");

    let prog_t0 = build_concurrent_sqlite_sha256_program(
        db_t0.to_str().ok_or_else(|| "utf8 db_t0".to_owned())?,
        false,
    )?;
    let prog_aot = build_concurrent_sqlite_sha256_program(
        db_aot.to_str().ok_or_else(|| "utf8 db_aot".to_owned())?,
        false,
    )?;
    let prog_t0_so = build_concurrent_sqlite_sha256_program(
        db_t0_so
            .to_str()
            .ok_or_else(|| "utf8 db_t0_so".to_owned())?,
        true,
    )?;
    let prog_so = build_concurrent_sqlite_sha256_program(
        db_so.to_str().ok_or_else(|| "utf8 db_so".to_owned())?,
        true,
    )?;
    verify_program(&prog_t0).map_err(|e| format!("verify sqlite_sha256: {e:?}"))?;
    verify_shared_library(&prog_so).map_err(|e| format!("verify sqlite_sha256 so: {e:?}"))?;

    let t0_sq = execute_tier0_with_io(
        &prog_t0,
        &[],
        &Tier0IoEnv {
            args: &[],
            stdin: b"",
            cwd: None,
        },
    )
    .map_err(|e| format!("Tier 0 sqlite_sha256 failed: {e}"))?;
    assert_eq!(t0_sq.exit_code, 0);
    let t0_sq_val = scalar_i64(
        &t0_sq
            .report
            .ok_or_else(|| "Tier 0 sqlite_sha256 missing report".to_owned())?
            .output,
    )?;
    assert!(
        t0_sq_val > 4_000_000,
        "expected valid SQLite3+SHA256 sum > 4_000_000, got {t0_sq_val}"
    );

    let sq_exe_path = dir.0.join("sqlite_sha256.elf");
    compile_rl_to_executable(&prog_aot, &sq_exe_path)
        .map_err(|e| format!("compile sqlite_sha256.elf: {e}"))?;
    let sq_aot_out = run_compiled_structured_executable(&sq_exe_path, b"")
        .map_err(|e| format!("run sqlite_sha256.elf: {e}"))?;
    let aot_sq_val = i64::from_le_bytes(
        sq_aot_out
            .get(0..8)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| format!("sqlite_sha256.elf stdout len {} != 8", sq_aot_out.len()))?,
    );
    assert_eq!(
        aot_sq_val, t0_sq_val,
        "Tier 0 vs standalone ET_EXEC SQLite3 WAL + SHA-256 mismatch"
    );

    let t0_so_sq = execute_tier0_export_call(&prog_t0_so, "rul_sqlite_sha256_workers", &mut [])
        .map_err(|e| format!("Tier 0 export sqlite_sha256 failed: {e}"))?;
    assert_eq!(t0_so_sq.status, RUL_ABI_OK);
    #[expect(clippy::cast_possible_wrap, reason = "exact i64 return bit pattern")]
    let t0_so_sq_val = t0_so_sq.bits as i64;
    assert_eq!(t0_so_sq_val, t0_sq_val);

    let sq_so_path = dir.0.join(format!("libsqlite_sha256.{so_ext}"));
    compile_shared_lib_elf64_for_target(&prog_so, &sq_so_path, host_target)
        .map_err(|e| format!("compile libsqlite_sha256.so: {e}"))?;

    // 4. ET_DYN worker trap isolation (`70`, `71`, `73`) & unjoined live worker cleanup (Tier 0 + C dlopen 100x leak check).
    let trap_so_prog = build_et_dyn_worker_trap_and_cleanup_lib()?;
    verify_shared_library(&trap_so_prog).map_err(|e| format!("verify trap_so: {e:?}"))?;

    let t0_sum = execute_tier0_export_call(
        &trap_so_prog,
        "rul_worker_sum",
        &mut [Tier0ExportArg::I64(5)],
    )
    .map_err(|e| format!("Tier 0 rul_worker_sum: {e}"))?;
    assert_eq!(t0_sum.status, RUL_ABI_OK);
    assert_eq!(t0_sum.bits, 6 * 6 + 7 * 7);

    let t0_t70 = execute_tier0_export_call(&trap_so_prog, "rul_worker_trap70", &mut [])
        .map_err(|e| format!("Tier 0 rul_worker_trap70: {e}"))?;
    assert_eq!(t0_t70.status, AOT_EXIT_CONTRACT_FAILED);
    assert_eq!(t0_t70.reserved, 0);
    assert_eq!(t0_t70.bits, 0);

    let t0_t71 = execute_tier0_export_call(&trap_so_prog, "rul_worker_trap71", &mut [])
        .map_err(|e| format!("Tier 0 rul_worker_trap71: {e}"))?;
    assert_eq!(t0_t71.status, AOT_EXIT_GATHER_OOB);
    assert_eq!(t0_t71.bits, 0);

    let t0_t73 = execute_tier0_export_call(&trap_so_prog, "rul_worker_trap73", &mut [])
        .map_err(|e| format!("Tier 0 rul_worker_trap73: {e}"))?;
    assert_eq!(t0_t73.status, AOT_EXIT_CAST_ERR);
    assert_eq!(t0_t73.bits, 0);

    let t0_ptrap = execute_tier0_export_call(&trap_so_prog, "rul_parent_trap_live_worker", &mut [])
        .map_err(|e| format!("Tier 0 rul_parent_trap_live_worker: {e}"))?;
    assert_eq!(t0_ptrap.status, AOT_EXIT_CONTRACT_FAILED);
    assert_eq!(t0_ptrap.bits, 0);

    let t0_unjoined = execute_tier0_export_call(&trap_so_prog, "rul_unjoined_workers_ok", &mut [])
        .map_err(|e| format!("Tier 0 rul_unjoined_workers_ok: {e}"))?;
    assert_eq!(t0_unjoined.status, RUL_ABI_OK);
    assert_eq!(t0_unjoined.bits, 42);

    let trap_so_path = dir.0.join(format!("libworker_traps.{so_ext}"));
    compile_shared_lib_elf64_for_target(&trap_so_prog, &trap_so_path, host_target)
        .map_err(|e| format!("compile libworker_traps.so: {e}"))?;
    let trap_hdr_path = dir.0.join("worker_traps.h");
    let hdr_text =
        generate_c_header(&trap_so_prog).map_err(|e| format!("generate_c_header: {e}"))?;
    fs::write(&trap_hdr_path, hdr_text).map_err(|e| format!("write header: {e}"))?;

    let c_host = r#"
#ifdef _WIN32
#include <windows.h>
#define dlopen(p, f) ((void *)LoadLibraryA(p))
#define dlsym(h, s) ((void *)GetProcAddress((HMODULE)(h), (s)))
#define dlclose(h) FreeLibrary((HMODULE)(h))
#define dlerror() "LoadLibraryA/GetProcAddress failed"
#define usleep(us) Sleep(((us) + 999) / 1000)
#else
#include <dlfcn.h>
#include <unistd.h>
#endif
#include <inttypes.h>
#ifdef __APPLE__
#include <mach/mach.h>
#include <mach/mach_vm.h>
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct rul_abi_result_t {
    int32_t  status;
    uint32_t reserved;
    uint64_t bits;
} rul_abi_result_t;

typedef rul_abi_result_t (*fn0_t)(void);
typedef rul_abi_result_t (*fn1_i64_t)(int64_t);

static int count_proc_maps_lines(void) {
#ifdef _WIN32
    DWORD hcnt = 0;
    if (!GetProcessHandleCount(GetCurrentProcess(), &hcnt)) return 1;
    return (int)hcnt;
#elif defined(__APPLE__)
    mach_vm_address_t addr = 0;
    mach_vm_size_t size = 0;
    int count = 0;
    for (;;) {
        vm_region_basic_info_data_64_t info;
        mach_msg_type_number_t info_cnt = VM_REGION_BASIC_INFO_COUNT_64;
        mach_port_t obj = MACH_PORT_NULL;
        kern_return_t kr = mach_vm_region(
            mach_task_self(),
            &addr,
            &size,
            VM_REGION_BASIC_INFO_64,
            (vm_region_info_t)&info,
            &info_cnt,
            &obj);
        if (kr != KERN_SUCCESS) break;
        if (obj != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), obj);
        count++;
        if (addr + size < addr) break;
        addr += size;
    }
    return count;
#else
    FILE *f = fopen("/proc/self/maps", "r");
    if (!f) return -1;
    int count = 0;
    char buf[512];
    while (fgets(buf, sizeof(buf), f)) {
        count++;
    }
    fclose(f);
    return count;
#endif
}

static int read_proc_threads(void) {
#ifdef _WIN32
    return 1;
#elif defined(__APPLE__)
    thread_act_array_t list = NULL;
    mach_msg_type_number_t count = 0;
    if (task_threads(mach_task_self(), &list, &count) != KERN_SUCCESS) return -1;
    for (mach_msg_type_number_t i = 0; i < count; i++) {
        mach_port_deallocate(mach_task_self(), list[i]);
    }
    if (list && count > 0) {
        vm_deallocate(
            mach_task_self(),
            (vm_address_t)list,
            (vm_size_t)count * sizeof(thread_act_t));
    }
    return (int)count;
#else
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char buf[256];
    int threads = -1;
    while (fgets(buf, sizeof(buf), f)) {
        if (strncmp(buf, "Threads:", 8) == 0) {
            threads = atoi(buf + 8);
            break;
        }
    }
    fclose(f);
    return threads;
#endif
}

static int wait_proc_threads_settled(int max_wait_ms, int expected_threads) {
    int threads = read_proc_threads();
    for (int waited = 0; waited < max_wait_ms && threads > expected_threads; waited++) {
        usleep(1000);
        threads = read_proc_threads();
    }
    return threads;
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: host <tls.so> <sqlite.so> <traps.so> <expected_sqlite_val>\n");
        return 2;
    }
    int64_t exp_sq = strtoll(argv[4], NULL, 10);

    void *h_tls = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h_tls) { fprintf(stderr, "dlopen tls: %s\n", dlerror()); return 3; }
    fn0_t f_tls = (fn0_t)dlsym(h_tls, "rul_tls_errno_test");
    if (!f_tls) { fprintf(stderr, "dlsym tls: %s\n", dlerror()); return 4; }
    rul_abi_result_t r_tls = f_tls();
    if (r_tls.status != 0 || r_tls.reserved != 0 || r_tls.bits != 1008ULL) {
        fprintf(stderr, "tls failed: status=%d res=%u bits=%" PRIu64 "\n", r_tls.status, r_tls.reserved, r_tls.bits);
        return 5;
    }

    void *h_sq = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    if (!h_sq) { fprintf(stderr, "dlopen sq: %s\n", dlerror()); return 6; }
    fn0_t f_sq = (fn0_t)dlsym(h_sq, "rul_sqlite_sha256_workers");
    if (!f_sq) { fprintf(stderr, "dlsym sq: %s\n", dlerror()); return 7; }
    rul_abi_result_t r_sq = f_sq();
    if (r_sq.status != 0 || r_sq.reserved != 0 || (int64_t)r_sq.bits != exp_sq) {
        fprintf(stderr, "sqlite_sha256 mismatch: status=%d res=%u got=%" PRId64 " exp=%" PRId64 "\n",
                r_sq.status, r_sq.reserved, (int64_t)r_sq.bits, exp_sq);
        return 8;
    }

    void *h_tr = dlopen(argv[3], RTLD_NOW | RTLD_LOCAL);
    if (!h_tr) { fprintf(stderr, "dlopen tr: %s\n", dlerror()); return 9; }
    fn1_i64_t f_sum = (fn1_i64_t)dlsym(h_tr, "rul_worker_sum");
    fn0_t f_t70 = (fn0_t)dlsym(h_tr, "rul_worker_trap70");
    fn0_t f_t71 = (fn0_t)dlsym(h_tr, "rul_worker_trap71");
    fn0_t f_t73 = (fn0_t)dlsym(h_tr, "rul_worker_trap73");
    fn0_t f_ptrap = (fn0_t)dlsym(h_tr, "rul_parent_trap_live_worker");
    fn0_t f_unj = (fn0_t)dlsym(h_tr, "rul_unjoined_workers_ok");
    if (!f_sum || !f_t70 || !f_t71 || !f_t73 || !f_ptrap || !f_unj) {
        fprintf(stderr, "dlsym trap exports failed\n");
        return 10;
    }

    for (int w = 0; w < 5; w++) {
        rul_abi_result_t r = f_sum(5);
        if (r.status != 0 || r.bits != 85ULL) return 11;
        r = f_t70();
        if (r.status != 70 || r.reserved != 0 || r.bits != 0) return 12;
        r = f_t71();
        if (r.status != 71 || r.reserved != 0 || r.bits != 0) return 13;
        r = f_t73();
        if (r.status != 73 || r.reserved != 0 || r.bits != 0) return 14;
        r = f_ptrap();
        if (r.status != 70 || r.reserved != 0 || r.bits != 0) return 15;
        r = f_unj();
        if (r.status != 0 || r.reserved != 0 || r.bits != 42ULL) return 16;
    }

    int threads_before = wait_proc_threads_settled(200, 1);
    int maps_before = count_proc_maps_lines();

    for (int i = 0; i < 100; i++) {
        rul_abi_result_t r;
        switch (i % 6) {
            case 0:
                r = f_sum(5);
                if (r.status != 0 || r.reserved != 0 || r.bits != 85ULL) return 20;
                break;
            case 1:
                r = f_t70();
                if (r.status != 70 || r.reserved != 0 || r.bits != 0) return 21;
                break;
            case 2:
                r = f_t71();
                if (r.status != 71 || r.reserved != 0 || r.bits != 0) return 22;
                break;
            case 3:
                r = f_t73();
                if (r.status != 73 || r.reserved != 0 || r.bits != 0) return 23;
                break;
            case 4:
                r = f_ptrap();
                if (r.status != 70 || r.reserved != 0 || r.bits != 0) return 24;
                break;
            default:
                r = f_unj();
                if (r.status != 0 || r.reserved != 0 || r.bits != 42ULL) return 25;
                break;
        }
    }

    int threads_after = wait_proc_threads_settled(200, threads_before);
    int maps_after = count_proc_maps_lines();

#ifdef __APPLE__
    if (threads_before < 1 || threads_after > threads_before) {
#else
    if (threads_before != 1 || threads_after != 1) {
#endif
        fprintf(stderr, "thread leak detected: before=%d after=%d\n", threads_before, threads_after);
        return 30;
    }
    if (maps_before <= 0 || maps_after <= 0 || maps_after > maps_before + 4) {
        fprintf(stderr, "mmap VMA leak detected: before=%d after=%d\n", maps_before, maps_after);
        return 31;
    }

    dlclose(h_tr);
    dlclose(h_sq);
    dlclose(h_tls);
    printf("OK maps=%d->%d threads=%d->%d sq=%" PRId64 "\n",
           maps_before, maps_after, threads_before, threads_after, (int64_t)r_sq.bits);
    return 0;
}
"#;
    let exp_sq_str = t0_sq_val.to_string();
    let stdout = compile_and_run_c_host(
        &dir.0,
        "v11_worker_host",
        c_host,
        &[
            tls_so_path
                .to_str()
                .ok_or_else(|| "utf8 tls_so".to_owned())?,
            sq_so_path.to_str().ok_or_else(|| "utf8 sq_so".to_owned())?,
            trap_so_path
                .to_str()
                .ok_or_else(|| "utf8 trap_so".to_owned())?,
            &exp_sq_str,
        ],
    )?;
    assert!(
        stdout.starts_with("OK "),
        "unexpected C host output: {stdout}"
    );
    Ok(())
}

/// Regression test for `ET_DYN` epilogue `TaskSlot` generation increment (ABA prevention):
/// while the `ET_DYN` epilogue sweeps and frees slot 0 (Worker A), live Worker B reclaims slot 0
/// with a new Worker C and attempts `TaskJoin(stale_h_a)`. Because the epilogue increments `gen`
/// before publishing `Free`, `TaskJoin(stale_h_a)` must return `-3` (`-ESRCH`) rather than
/// hijacking Worker C (`777`).
#[test]
fn test_v11_et_dyn_epilogue_gen_aba_regression() -> Result<(), String> {
    let dir = TempDirGuard::new("ac2_aba")?;
    let host_target = AotTarget::host();
    let aba_prog = assemble_rls(
        r#"
cap TASK|DIVERGE
c_export 0 func=3 sym="rul_epilogue_gen_aba_guard" params=none ret=i64
chan 0 cap=4 kind=i64

proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 3 rule=func_sig target=2 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=3 lo=0 hi=0 witness=i64
proof 5 rule=func_region_effect func=0 slot=none pre=owned post=owned
proof 6 rule=func_region_effect func=1 slot=none pre=owned post=owned
proof 7 rule=func_region_effect func=2 slot=none pre=owned post=owned
proof 8 rule=func_region_effect func=3 slot=none pre=owned post=owned

node $f0 = Func i64x1 a=0 b=0
node $rc0 = ChanRecv i64x1 a=0 b=0
node $k111 = ConstI64 i64x1 const_i64=111
node $e0 = End i64x1 a=$k111 b=1

node $f1 = Func i64x1 a=1 b=0
node $z1 = ConstI64 i64x1 const_i64=0
node $one1 = ConstI64 i64x1 const_i64=1
node $lim1 = ConstI64 i64x1 const_i64=20000
node $set1 = LocalSet i64x1 a=0 b=$z1
node $b1 = Block i64x1 a=0 b=0
node $l1 = Loop i64x1 a=0 b=0
node $i1 = LocalGet i64x1 a=0 b=0
node $lt1 = CmpLt maskx1 a=$i1 b=$lim1
node $done1 = MaskNot maskx1 a=$lt1 b=0
node $br1 = BrIf i64x1 a=$done1 b=1
node $ni1 = Add i64x1 a=$i1 b=$one1
node $set1b = LocalSet i64x1 a=0 b=$ni1
node $cont1 = Br i64x1 a=0 b=0
node $el1 = End i64x1 a=0 b=0
node $eb1 = End i64x1 a=0 b=0
node $k777 = ConstI64 i64x1 const_i64=777
node $e1 = End i64x1 a=$k777 b=1

node $f2 = Func i64x1 a=2 b=0
node $rc2 = ChanRecv i64x1 a=0 b=0
node $z2 = ConstI64 i64x1 const_i64=0
node $one2 = ConstI64 i64x1 const_i64=1
node $max_try = ConstI64 i64x1 const_i64=256
node $mask16 = ConstI64 i64x1 const_i64=65535
node $neg3 = ConstI64 i64x1 const_i64=-3
node $exp777 = ConstI64 i64x1 const_i64=777
node $zf2 = ConstF64 f64x1 const=0.0
node $ha = LocalGet i64x1 a=0 b=0
node $slot_a = BitAnd i64x1 a=$ha b=$mask16
node $set_try = LocalSet i64x1 a=1 b=$z2
node $set_hit = LocalSet i64x1 a=2 b=$z2
node $b2 = Block i64x1 a=0 b=0
node $l2 = Loop i64x1 a=0 b=0
node $it2 = LocalGet i64x1 a=1 b=0
node $lt2 = CmpLt maskx1 a=$it2 b=$max_try
node $done2 = MaskNot maskx1 a=$lt2 b=0
node $br2 = BrIf i64x1 a=$done2 b=1
node $hc = TaskSpawn i64x1 a=1 b=none c=none
node $slot_c = BitAnd i64x1 a=$hc b=$mask16
node $is_s0 = CmpEq maskx1 a=$slot_c b=$slot_a
node $if_s0 = If i64x1 a=$is_s0 b=0
node $stale_j = TaskJoin i64x1 a=$ha b=0
node $stale_ok = CmpEq maskx1 a=$stale_j b=$neg3
node $stale_bad = MaskNot maskx1 a=$stale_ok b=0
node $if_sb = If i64x1 a=$stale_bad b=0
node $nan_sb = Div f64x1 a=$zf2 b=$zf2
node $tr_sb = AssertContract f64x1 a=$nan_sb b=0
node $eif_sb = End i64x1 a=0 b=0
node $cres_s0 = TaskJoin i64x1 a=$hc b=0
node $c_ok = CmpEq maskx1 a=$cres_s0 b=$exp777
node $c_bad = MaskNot maskx1 a=$c_ok b=0
node $if_cb = If i64x1 a=$c_bad b=0
node $nan_cb = Div f64x1 a=$zf2 b=$zf2
node $tr_cb = AssertContract f64x1 a=$nan_cb b=0
node $eif_cb = End i64x1 a=0 b=0
node $set_hit1 = LocalSet i64x1 a=2 b=$one2
node $br_done = Br i64x1 a=2 b=0
node $else_s0 = Else i64x1 a=0 b=0
node $cres_other = TaskJoin i64x1 a=$hc b=0
node $eif_s0 = End i64x1 a=0 b=0
node $nit2 = Add i64x1 a=$it2 b=$one2
node $set_try2 = LocalSet i64x1 a=1 b=$nit2
node $cont2 = Br i64x1 a=0 b=0
node $el2 = End i64x1 a=0 b=0
node $eb2 = End i64x1 a=0 b=0
node $hit_v = LocalGet i64x1 a=2 b=0
node $hit_miss = CmpEq maskx1 a=$hit_v b=$z2
node $if_miss = If i64x1 a=$hit_miss b=0
node $nan_miss = Div f64x1 a=$zf2 b=$zf2
node $tr_miss = AssertContract f64x1 a=$nan_miss b=0
node $eif_miss = End i64x1 a=0 b=0
node $e2 = End i64x1 a=$z2 b=1

node $f3 = Func i64x1 a=3 b=0
node $h_a = TaskSpawn i64x1 a=0 b=none c=none
node $h_b = TaskSpawn i64x1 a=2 b=$h_a c=none
node $k42 = ConstI64 i64x1 const_i64=42
node $e3 = End i64x1 a=$k42 b=1
output $f3
"#,
    )
    .map_err(|e| format!("assemble aba_prog: {e}"))?;

    verify_shared_library(&aba_prog).map_err(|e| format!("verify aba_prog: {e:?}"))?;

    let t0_res = execute_tier0_export_call(&aba_prog, "rul_epilogue_gen_aba_guard", &mut [])
        .map_err(|e| format!("Tier 0 aba_prog failed: {e}"))?;
    assert_eq!(t0_res.status, RUL_ABI_OK);
    assert_eq!(t0_res.bits, 42);

    let aba_ext = host_target.shared_lib_extension();
    let aba_so_path = dir.0.join(format!("libepilogue_aba.{aba_ext}"));
    compile_shared_lib_elf64_for_target(&aba_prog, &aba_so_path, host_target)
        .map_err(|e| format!("compile libepilogue_aba: {e}"))?;

    let c_host = r#"
#ifdef _WIN32
#include <windows.h>
#define dlopen(p, f) ((void *)LoadLibraryA(p))
#define dlsym(h, s) ((void *)GetProcAddress((HMODULE)(h), (s)))
#define dlclose(h) FreeLibrary((HMODULE)(h))
#define dlerror() "LoadLibraryA/GetProcAddress failed"
#else
#include <dlfcn.h>
#endif
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

typedef struct rul_abi_result_t {
    int32_t  status;
    uint32_t reserved;
    uint64_t bits;
} rul_abi_result_t;

typedef rul_abi_result_t (*fn0_t)(void);

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 3; }
    fn0_t fn = (fn0_t)dlsym(h, "rul_epilogue_gen_aba_guard");
    if (!fn) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 4; }
    for (int i = 0; i < 30; i++) {
        rul_abi_result_t r = fn();
        if (r.status != 0 || r.reserved != 0 || r.bits != 42ULL) {
            fprintf(stderr, "iter=%d failed: status=%d res=%u bits=%" PRIu64 "\n",
                    i, r.status, r.reserved, r.bits);
            return 10;
        }
    }
    dlclose(h);
    printf("ABA_OK\n");
    return 0;
}
"#;
    let out = compile_and_run_c_host(
        &dir.0,
        "v11_aba_host",
        c_host,
        &[aba_so_path
            .to_str()
            .ok_or_else(|| "utf8 aba_so".to_owned())?],
    )?;
    assert_eq!(out.trim(), "ABA_OK");
    Ok(())
}

// =========================================================================
// AC-3: Cross-Architecture AArch64 `ET_EXEC` + `ET_DYN` `RLFF` v2 `pthread`
//       ELF64 & GOT Verification (+ Native Execution on `aarch64`)
// =========================================================================

#[test]
fn test_v11_worker_ffi_aarch64_elf64() -> Result<(), String> {
    let dir = TempDirGuard::new("ac3_a64")?;
    let db_path = dir.0.join("a64_wal.sqlite");
    let db_str = db_path.to_str().ok_or_else(|| "utf8 a64 db".to_owned())?;

    // 1. AArch64 dynamic ET_EXEC with RLFF v2 (`libsqlite3.so.0` + `libcrypto.so.3` + `pthread_create`/`pthread_join`).
    let exec_prog = build_concurrent_sqlite_sha256_program(db_str, false)?;
    let (a64_exec, _) = compile_to_elf64_bytes_for_target(&exec_prog, AotTarget::AArch64Linux)
        .map_err(|e| format!("AArch64 ET_EXEC compile: {e}"))?;
    let (exec_libs, exec_syms, exec_interp) =
        parse_elf64_dynamic_imports(&a64_exec, 2, 183, 1025, 0x0040_0000)?;
    assert!(exec_interp, "AArch64 RLFF v2 ET_EXEC must carry PT_INTERP");
    for req_lib in [
        "libsqlite3.so.0",
        "libcrypto.so.3",
        "libpthread.so.0",
        "libc.so.6",
    ] {
        assert!(
            exec_libs.iter().any(|l| l == req_lib),
            "AArch64 ET_EXEC missing DT_NEEDED {req_lib} in {exec_libs:?}"
        );
    }
    for req_sym in [
        "sqlite3_open_v2",
        "SHA256",
        "pthread_create",
        "pthread_join",
    ] {
        assert!(
            exec_syms.iter().any(|s| s == req_sym),
            "AArch64 ET_EXEC missing R_AARCH64_GLOB_DAT {req_sym} in {exec_syms:?}"
        );
    }

    // 2. AArch64 dynamic ET_DYN `.so` with RLFF v2 + TaskSpawn/TaskJoin.
    let so_prog = build_concurrent_sqlite_sha256_program(db_str, true)?;
    let (a64_so, _) = compile_shared_lib_elf64_bytes_for_target(&so_prog, AotTarget::AArch64Linux)
        .map_err(|e| format!("AArch64 ET_DYN compile: {e}"))?;
    let (so_libs, so_syms, so_interp) = parse_elf64_dynamic_imports(&a64_so, 3, 183, 1025, 0)?;
    assert!(!so_interp, "AArch64 ET_DYN .so must NOT carry PT_INTERP");
    for req_lib in [
        "libsqlite3.so.0",
        "libcrypto.so.3",
        "libpthread.so.0",
        "libc.so.6",
    ] {
        assert!(
            so_libs.iter().any(|l| l == req_lib),
            "AArch64 ET_DYN missing DT_NEEDED {req_lib} in {so_libs:?}"
        );
    }
    for req_sym in [
        "sqlite3_open_v2",
        "SHA256",
        "pthread_create",
        "pthread_join",
    ] {
        assert!(
            so_syms.iter().any(|s| s == req_sym),
            "AArch64 ET_DYN missing R_AARCH64_GLOB_DAT {req_sym} in {so_syms:?}"
        );
    }

    // 3. AArch64 ET_DYN `.so` with TaskSpawn/TaskJoin and EMPTY `ffi_meta` (D-3) still links pthread_create/pthread_join!
    let trap_so_prog = build_et_dyn_worker_trap_and_cleanup_lib()?;
    assert!(trap_so_prog.ffi_meta.is_empty());
    let (a64_trap_so, _) =
        compile_shared_lib_elf64_bytes_for_target(&trap_so_prog, AotTarget::AArch64Linux)
            .map_err(|e| format!("AArch64 trap ET_DYN compile: {e}"))?;
    let (t_libs, t_syms, t_interp) = parse_elf64_dynamic_imports(&a64_trap_so, 3, 183, 1025, 0)?;
    assert!(!t_interp);
    assert!(t_libs.iter().any(|l| l == "libpthread.so.0"));
    assert!(t_libs.iter().any(|l| l == "libc.so.6"));
    assert!(t_syms.iter().any(|s| s == "pthread_create"));
    assert!(t_syms.iter().any(|s| s == "pthread_join"));

    // 4. AArch64 Tier 0 multi-threaded AF_UNIX FFI bridge worker links pthread_create & pthread_detach.
    let decoded_ffi = exec_prog
        .decode_ffi_meta()
        .map_err(|e| format!("decode ffi_meta: {e}"))?;
    let bridge_elf =
        compile_ffi_bridge_worker_elf64_for_target(&decoded_ffi, AotTarget::AArch64Linux)
            .map_err(|e| format!("AArch64 bridge compile: {e}"))?;
    let (b_libs, b_syms, b_interp) =
        parse_elf64_dynamic_imports(&bridge_elf, 2, 183, 1025, 0x0040_0000)?;
    assert!(b_interp);
    assert!(b_libs.iter().any(|l| l == "libpthread.so.0"));
    assert!(b_libs.iter().any(|l| l == "libc.so.6"));
    assert!(b_syms.iter().any(|s| s == "pthread_create"));
    assert!(b_syms.iter().any(|s| s == "pthread_detach"));

    // 5. Pure non-FFI AArch64 ET_EXEC with TaskSpawn stays 100% static zero-libc SYS_clone.
    let static_task = assemble_rls(
        r#"
cap TASK|DIVERGE
proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 3 rule=func_region_effect func=0 slot=none pre=owned post=owned
proof 4 rule=func_region_effect func=1 slot=none pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $c = ConstI64 i64x1 const_i64=7
node $e0 = End i64x1 a=$c b=1
node $f1 = Func i64x1 a=1 b=0
node $h = TaskSpawn i64x1 a=0 b=none c=none
node $j = TaskJoin i64x1 a=$h b=0
node $e1 = End i64x1 a=$j b=1
output $f1
"#,
    )
    .map_err(|e| format!("assemble static_task: {e}"))?;
    let (a64_static, _) = compile_to_elf64_bytes_for_target(&static_task, AotTarget::AArch64Linux)
        .map_err(|e| format!("AArch64 static_task compile: {e}"))?;
    let (st_libs, st_syms, st_interp) =
        parse_elf64_dynamic_imports(&a64_static, 2, 183, 1025, 0x0040_0000)?;
    assert!(!st_interp);
    assert!(st_libs.is_empty());
    assert!(st_syms.is_empty());

    // 6. Native Linux AArch64 execution verification when running on an `aarch64` Linux host.
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        let a64_exe_path = dir.0.join("a64_sqlite_sha256.elf");
        compile_rl_to_executable(&exec_prog, &a64_exe_path)
            .map_err(|e| format!("native AArch64 compile: {e}"))?;
        let out_bytes = run_compiled_structured_executable(&a64_exe_path, b"")
            .map_err(|e| format!("native AArch64 run: {e}"))?;
        let a64_val = i64::from_le_bytes(
            out_bytes
                .get(0..8)
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| format!("native AArch64 stdout len {} != 8", out_bytes.len()))?,
        );
        let t0_res = execute_tier0_with_io(
            &exec_prog,
            &[],
            &Tier0IoEnv {
                args: &[],
                stdin: b"",
                cwd: None,
            },
        )
        .map_err(|e| format!("native AArch64 Tier 0: {e}"))?;
        let t0_val = scalar_i64(
            &t0_res
                .report
                .ok_or_else(|| "native AArch64 Tier 0 missing report".to_owned())?
                .output,
        )?;
        assert_eq!(a64_val, t0_val);
        assert!(a64_val > 4_000_000);
    }

    Ok(())
}
