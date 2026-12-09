//! Milestone 5b (`v0.9`) Test Suite: Zero-LLVM Dynamic `ELF64` AOT Backend &
//! Zero-Unsafe Out-of-Process `Tier 0` FFI Bridge across `libc.so.6`, `libm.so.6`,
//! `libcrypto.so.3`, and `libsqlite3.so.0`.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::aot::{
    compile_rl_to_executable, compile_to_elf64_bytes_for_target, run_compiled_executable_with_io,
    run_compiled_structured_executable, AotError, AotTarget, AOT_EXIT_GATHER_OOB,
};
use crate::bytecode::RulProgram;
use crate::engine::{execute_tier0_with_io, ExecError, RuntimeValue, Tier0IoEnv};
use crate::linker::{link_modules, LinkOptions};
use crate::transpiler::assemble_rls;
use crate::verifier::verify_program;

static FFI_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempFileGuard(PathBuf);

impl TempFileGuard {
    fn new(tag: &str, ext: &str) -> Self {
        let seq = FFI_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "rul_v09_ffi_{tag}_{}_{seq}.{ext}",
            std::process::id()
        ));
        let _ = fs::remove_file(&p);
        Self(p)
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, String> {
    let slice = bytes
        .get(off..off.saturating_add(2))
        .ok_or_else(|| format!("read_u16_le OOB at {off}"))?;
    let arr: [u8; 2] = slice
        .try_into()
        .map_err(|_e| format!("read_u16_le len at {off}"))?;
    Ok(u16::from_le_bytes(arr))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, String> {
    let slice = bytes
        .get(off..off.saturating_add(4))
        .ok_or_else(|| format!("read_u32_le OOB at {off}"))?;
    let arr: [u8; 4] = slice
        .try_into()
        .map_err(|_e| format!("read_u32_le len at {off}"))?;
    Ok(u32::from_le_bytes(arr))
}

fn read_u64_le(bytes: &[u8], off: usize) -> Result<u64, String> {
    let slice = bytes
        .get(off..off.saturating_add(8))
        .ok_or_else(|| format!("read_u64_le OOB at {off}"))?;
    let arr: [u8; 8] = slice
        .try_into()
        .map_err(|_e| format!("read_u64_le len at {off}"))?;
    Ok(u64::from_le_bytes(arr))
}

fn read_cstr_from(buf: &[u8], off: usize) -> Result<String, String> {
    let tail = buf
        .get(off..)
        .ok_or_else(|| format!("cstr offset {off} out of bounds"))?;
    let end = tail
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| format!("unterminated cstr at offset {off}"))?;
    let raw = tail
        .get(..end)
        .ok_or_else(|| format!("cstr slice OOB at {off}"))?;
    String::from_utf8(raw.to_vec()).map_err(|e| format!("invalid utf8 cstr: {e}"))
}

fn scalar_bits(rv: &RuntimeValue) -> Result<u64, String> {
    match rv {
        RuntimeValue::Scalar(v) => Ok(v.to_bits()),
        RuntimeValue::TypedScalar(ts) => Ok(ts.bits),
        other => Err(format!("expected scalar RuntimeValue, got {other:?}")),
    }
}

fn run_tier0_and_aot_scalar(
    program: &RulProgram,
    tag: &str,
    stdin: &[u8],
) -> Result<(u64, Vec<u8>), String> {
    let t0 = execute_tier0_with_io(
        program,
        &[],
        &Tier0IoEnv {
            args: &[],
            stdin,
            cwd: None,
        },
    )
    .map_err(|e| format!("{tag}: Tier 0 failed: {e}"))?;
    assert_eq!(t0.exit_code, 0, "{tag}: Tier 0 exit_code != 0");
    let rep = t0
        .report
        .ok_or_else(|| format!("{tag}: Tier 0 missing report"))?;
    let t0_bits = scalar_bits(&rep.output)?;
    let t0_out_bytes = rep.output_bytes.unwrap_or_default();

    let exe = TempFileGuard::new(tag, "elf");
    compile_rl_to_executable(program, &exe.0)
        .map_err(|e| format!("{tag}: AOT compile failed: {e}"))?;
    let aot_stdout = run_compiled_structured_executable(&exe.0, stdin)
        .map_err(|e| format!("{tag}: AOT exec failed: {e}"))?;

    if !t0_out_bytes.is_empty()
        || program.proofs.iter().any(|p| {
            p.rule_kind == crate::bytecode::ProofRuleKind::RegionDecl
                && crate::bytecode::ProofEntry::decode_region_decl_witness(p.witness_node)
                    .is_some_and(|(_, role)| role == crate::bytecode::RegionRole::Output)
        })
    {
        assert_eq!(
            aot_stdout, t0_out_bytes,
            "{tag}: output region bytes mismatch between Tier 0 and ELF64 AOT"
        );
    } else {
        let expected_le = t0_bits.to_le_bytes();
        assert_eq!(
            aot_stdout.as_slice(),
            expected_le.as_slice(),
            "{tag}: scalar 8-byte stdout mismatch between Tier 0 ({t0_bits:#x}) and ELF64 AOT"
        );
    }
    Ok((t0_bits, aot_stdout))
}

fn assert_bounds_trap_tier0_and_aot(
    program: &RulProgram,
    tag: &str,
    stdin: &[u8],
) -> Result<(), String> {
    let t0 = execute_tier0_with_io(
        program,
        &[],
        &Tier0IoEnv {
            args: &[],
            stdin,
            cwd: None,
        },
    );
    assert!(
        matches!(t0, Err(ExecError::RegionBoundsOutOfRange { .. })),
        "{tag}: expected Tier 0 RegionBoundsOutOfRange, got {t0:?}"
    );

    let exe = TempFileGuard::new(tag, "elf");
    compile_rl_to_executable(program, &exe.0)
        .map_err(|e| format!("{tag}: AOT compile failed: {e}"))?;
    let aot_io = run_compiled_executable_with_io(&exe.0, &[], stdin, None);
    assert!(
        matches!(aot_io, Err(AotError::GatherOutOfBounds)),
        "{tag}: expected run_compiled_executable_with_io Err(AotError::GatherOutOfBounds), got {aot_io:?}"
    );
    let aot_struct = run_compiled_structured_executable(&exe.0, stdin);
    assert!(
        matches!(aot_struct, Err(AotError::GatherOutOfBounds)),
        "{tag}: expected AotError::GatherOutOfBounds, got {aot_struct:?}"
    );
    // Directly confirm the raw OS exit status is ISA trap code 71 with empty stdout.
    let mut attempt = 0u32;
    let mut child = loop {
        match std::process::Command::new(&exe.0)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
        {
            Ok(c) => break c,
            Err(e) if e.raw_os_error() == Some(26) && attempt < 200 => {
                attempt += 1;
                std::thread::sleep(std::time::Duration::from_micros(250));
            }
            Err(e) => return Err(format!("{tag}: spawn raw AOT binary failed: {e}")),
        }
    };
    if let Some(mut child_in) = child.stdin.take() {
        use std::io::Write as _;
        let _ = child_in.write_all(stdin);
    }
    let raw_out = child
        .wait_with_output()
        .map_err(|e| format!("{tag}: wait raw AOT binary failed: {e}"))?;
    assert_eq!(
        raw_out.status.code(),
        Some(AOT_EXIT_GATHER_OOB),
        "{tag}: expected raw OS exit status 71, got {:?}",
        raw_out.status.code()
    );
    assert!(
        raw_out.stdout.is_empty(),
        "{tag}: fail-closed AOT trap must not emit stdout bytes"
    );
    Ok(())
}

/// Generates `.rls` instructions that populate a `U8` region `slot` from a constant byte slice
/// starting at offset `0`.
fn rls_write_u8_literal(prefix: &str, slot: usize, bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut s = String::new();
    for (i, &b) in bytes.iter().enumerate() {
        let _ = writeln!(s, "node ${prefix}_i{i} = ConstI64 i64x1 const_i64={i}");
        let _ = writeln!(s, "node ${prefix}_c{i} = ConstI64 i64x1 const_i64={b}");
        let _ = writeln!(s, "node ${prefix}_v{i} = Cast u8x1 a=${prefix}_c{i} b=0");
        let _ = writeln!(
            s,
            "node ${prefix}_s{i} = RegionStore u8x1 a={slot} b=${prefix}_i{i} c=${prefix}_v{i}"
        );
    }
    s
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "AC-1 inspects static vs dynamic ELF64 headers, PT_INTERP, PT_DYNAMIC, DT_NEEDED, .dynsym, .dynstr, .rela.dyn R_X86_64_GLOB_DAT, const_data coexistence, and ABI register preservation"
)]
fn test_v09_ffi_elf64_dynamic_headers_and_static_preservation() -> Result<(), String> {
    // 1. Non-FFI programs (with and without const_data) must stay 100% static ET_EXEC with
    //    zero PT_INTERP (3) and zero PT_DYNAMIC (2) program headers.
    let static_plain = "\
cap 0x0
node $a = ConstI64 i64x1 const_i64=20
node $b = ConstI64 i64x1 const_i64=22
node $s = Add i64x1 a=$a b=$b
output $s
";
    let p_static = assemble_rls(static_plain).map_err(|e| format!("assemble static: {e}"))?;
    let (elf_static, _) =
        compile_to_elf64_bytes_for_target(&p_static, crate::aot::AotTarget::X86_64Linux)
            .map_err(|e| format!("compile static: {e}"))?;
    assert_eq!(elf_static.get(0..4), Some(b"\x7fELF".as_slice()));
    assert_eq!(read_u16_le(&elf_static, 16)?, 2, "static e_type == ET_EXEC");
    assert_eq!(
        read_u16_le(&elf_static, 56)?,
        1,
        "static plain e_phnum == 1"
    );
    assert_eq!(read_u32_le(&elf_static, 64)?, 1, "only PT_LOAD");

    let static_rodata = "\
cap 0x0
data seg 0 \"hello\"
node $len = ConstDataLen i64x1 a=0 b=0
output $len
";
    let p_static_ro =
        assemble_rls(static_rodata).map_err(|e| format!("assemble static_ro: {e}"))?;
    let (elf_static_ro, _) =
        compile_to_elf64_bytes_for_target(&p_static_ro, crate::aot::AotTarget::X86_64Linux)
            .map_err(|e| format!("compile static_ro: {e}"))?;
    assert_eq!(
        read_u16_le(&elf_static_ro, 56)?,
        2,
        "static const_data e_phnum == 2"
    );
    for i in 0..2usize {
        let p_type = read_u32_le(&elf_static_ro, 64 + i * 56)?;
        assert_eq!(p_type, 1, "static ELF must only contain PT_LOAD headers");
    }

    // 2. CAP_FFI program with multiple SONAMEs + const_data must emit a valid dynamic ELF64 with
    //    PT_PHDR, PT_INTERP, PT_LOAD(RX), PT_LOAD(R const_data), PT_LOAD(RW .dynamic+.got),
    //    PT_DYNAMIC, PT_GNU_STACK, DT_NEEDED, .dynsym, .dynstr, and R_X86_64_GLOB_DAT relocations.
    let dyn_rls = "\
cap FFI
data seg 0 \"hello\\0\"
ffi 0 lib=\"libc.so.6\" sym=\"strlen\" params=ptr_nul ret=i64
ffi 1 lib=\"libm.so.6\" sym=\"hypot\" params=f64,f64 ret=f64
ffi 2 lib=\"libcrypto.so.3\" sym=\"SHA256\" params=ptr_ro,i64,ptr_mut ret=void
ffi 3 lib=\"libsqlite3.so.0\" sym=\"sqlite3_libversion_number\" params=none ret=i64
proof 1 rule=region_decl target=0 lo=6 hi=64 witness=u8:plain
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $n6 = ConstI64 i64x1 const_i64=6
node $i0 = ConstI64 i64x1 const_i64=0
node $i1 = ConstI64 i64x1 const_i64=1
node $i2 = ConstI64 i64x1 const_i64=2
node $i3 = ConstI64 i64x1 const_i64=3
node $i4 = ConstI64 i64x1 const_i64=4
node $i5 = ConstI64 i64x1 const_i64=5
node $c0 = ConstDataLoad u8x1 a=0 b=$i0
node $c1 = ConstDataLoad u8x1 a=0 b=$i1
node $c2 = ConstDataLoad u8x1 a=0 b=$i2
node $c3 = ConstDataLoad u8x1 a=0 b=$i3
node $c4 = ConstDataLoad u8x1 a=0 b=$i4
node $c5 = ConstDataLoad u8x1 a=0 b=$i5
node $w0 = RegionStore u8x1 a=0 b=$i0 c=$c0
node $w1 = RegionStore u8x1 a=0 b=$i1 c=$c1
node $w2 = RegionStore u8x1 a=0 b=$i2 c=$c2
node $w3 = RegionStore u8x1 a=0 b=$i3 c=$c3
node $w4 = RegionStore u8x1 a=0 b=$i4 c=$c4
node $w5 = RegionStore u8x1 a=0 b=$i5 c=$c5
node $live1 = ConstI64 i64x1 const_i64=100
node $live2 = ConstI64 i64x1 const_i64=200
node $live3 = ConstI64 i64x1 const_i64=300
node $live4 = ConstI64 i64x1 const_i64=400
node $live5 = ConstI64 i64x1 const_i64=500
node $live6 = ConstI64 i64x1 const_i64=600
node $l0 = RegionLease u8x1 a=0 b=0
node $b0 = FfiBuf i64x1 a=0 b=ptr_nul c=$z d=$n6
node $slen = FfiCall i64x1 a=0 b=$b0 c=none d=none
node $u0 = RegionEndLease u8x1 a=0 b=0
node $f3 = ConstF64 f64x1 const=3.0
node $f4 = ConstF64 f64x1 const=4.0
node $hyp = FfiCall f64x1 a=1 b=$f3 c=$f4 d=none
node $hyp_i = Cast i64x1 a=$hyp b=0
node $sqlv = FfiCall i64x1 a=3 b=none c=none d=none
node $sql_pos = CmpGt maskx1 a=$sqlv b=$z
node $sql_ok = Cast i64x1 a=$sql_pos b=0
node $s1 = Add i64x1 a=$slen b=$hyp_i
node $s2 = Add i64x1 a=$s1 b=$sql_ok
node $s3 = Add i64x1 a=$s2 b=$live1
node $s4 = Add i64x1 a=$s3 b=$live2
node $s5 = Add i64x1 a=$s4 b=$live3
node $s6 = Add i64x1 a=$s5 b=$live4
node $s7 = Add i64x1 a=$s6 b=$live5
node $s8 = Add i64x1 a=$s7 b=$live6
node $ret = Return i64x1 a=$s8 b=0
node $end = End i64x1 a=0 b=0
output $f0
";
    let p_dyn = assemble_rls(dyn_rls).map_err(|e| format!("assemble dyn_rls: {e}"))?;
    verify_program(&p_dyn).map_err(|e| format!("verify dyn_rls: {e}"))?;
    let (elf_dyn, _) = compile_to_elf64_bytes_for_target(&p_dyn, AotTarget::X86_64Linux)
        .map_err(|e| format!("compile dyn_rls x86_64: {e}"))?;

    assert_eq!(elf_dyn.get(0..4), Some(b"\x7fELF".as_slice()));
    assert_eq!(read_u16_le(&elf_dyn, 16)?, 2, "e_type == ET_EXEC");
    assert_eq!(read_u16_le(&elf_dyn, 18)?, 0x3E, "e_machine == EM_X86_64");
    let phoff = usize::try_from(read_u64_le(&elf_dyn, 32)?).map_err(|e| e.to_string())?;
    let phentsize = usize::from(read_u16_le(&elf_dyn, 54)?);
    let phnum = usize::from(read_u16_le(&elf_dyn, 56)?);
    assert_eq!(phoff, 64);
    assert_eq!(phentsize, 56);
    assert_eq!(phnum, 7, "dynamic ELF with const_data must have 7 Phdrs");

    let mut interp_slice: Option<(usize, usize)> = None;
    let mut dynamic_slice: Option<(usize, usize)> = None;
    let mut rw_load_vaddr_range: Option<(u64, u64)> = None;
    let mut load_count = 0usize;
    let mut has_phdr = false;
    let mut has_gnu_stack = false;
    for i in 0..phnum {
        let base = phoff + i * phentsize;
        let p_type = read_u32_le(&elf_dyn, base)?;
        let p_flags = read_u32_le(&elf_dyn, base + 4)?;
        let p_offset =
            usize::try_from(read_u64_le(&elf_dyn, base + 8)?).map_err(|e| e.to_string())?;
        let p_vaddr = read_u64_le(&elf_dyn, base + 16)?;
        let p_filesz =
            usize::try_from(read_u64_le(&elf_dyn, base + 32)?).map_err(|e| e.to_string())?;
        match p_type {
            6 => has_phdr = true,
            3 => interp_slice = Some((p_offset, p_filesz)),
            2 => dynamic_slice = Some((p_offset, p_filesz)),
            0x6474_E551 => {
                has_gnu_stack = true;
                assert_eq!(p_flags, 6, "PT_GNU_STACK must be non-executable RW");
            }
            1 => {
                load_count += 1;
                if p_flags == 6 {
                    rw_load_vaddr_range = Some((p_vaddr, p_vaddr.saturating_add(p_filesz as u64)));
                }
            }
            other => return Err(format!("unexpected p_type {other:#x}")),
        }
    }
    assert!(has_phdr, "missing PT_PHDR");
    assert!(has_gnu_stack, "missing PT_GNU_STACK");
    assert_eq!(
        load_count, 3,
        "expected RX text, R rodata, RW dyn+got PT_LOADs"
    );

    let (interp_off, interp_len) = interp_slice.ok_or("missing PT_INTERP")?;
    assert_eq!(
        elf_dyn.get(interp_off..interp_off + interp_len),
        Some(b"/lib64/ld-linux-x86-64.so.2\0".as_slice()),
        "PT_INTERP must be /lib64/ld-linux-x86-64.so.2"
    );

    let (dyn_off, dyn_len) = dynamic_slice.ok_or("missing PT_DYNAMIC")?;
    let mut dt_needed = Vec::new();
    let mut dt_strtab: Option<u64> = None;
    let mut dt_symtab: Option<u64> = None;
    let mut dt_strsz: Option<u64> = None;
    let mut dt_syment: Option<u64> = None;
    let mut dt_hash: Option<u64> = None;
    let mut dt_rela: Option<u64> = None;
    let mut dt_relasz: Option<u64> = None;
    let mut dt_relaent: Option<u64> = None;
    let mut saw_dt_null = false;
    let mut cursor = dyn_off;
    while cursor < dyn_off + dyn_len {
        let tag = read_u64_le(&elf_dyn, cursor)?;
        let val = read_u64_le(&elf_dyn, cursor + 8)?;
        cursor += 16;
        match tag {
            0 => {
                saw_dt_null = true;
                break;
            }
            1 => dt_needed.push(val),
            4 => dt_hash = Some(val),
            5 => dt_strtab = Some(val),
            6 => dt_symtab = Some(val),
            7 => dt_rela = Some(val),
            8 => dt_relasz = Some(val),
            9 => dt_relaent = Some(val),
            10 => dt_strsz = Some(val),
            11 => dt_syment = Some(val),
            _ => {}
        }
    }
    assert!(saw_dt_null, "PT_DYNAMIC missing DT_NULL terminator");
    assert!(dt_hash.is_some(), "missing DT_HASH");
    assert_eq!(dt_syment, Some(24), "DT_SYMENT must be 24");
    assert_eq!(dt_relaent, Some(24), "DT_RELAENT must be 24");
    assert_eq!(
        dt_relasz,
        Some(4 * 24),
        "DT_RELASZ must cover all 4 imports"
    );

    let base_vaddr = 0x0040_0000u64;
    let strtab_off = usize::try_from(dt_strtab.ok_or("missing DT_STRTAB")? - base_vaddr)
        .map_err(|e| e.to_string())?;
    let strsz = usize::try_from(dt_strsz.ok_or("missing DT_STRSZ")?).map_err(|e| e.to_string())?;
    let dynstr = elf_dyn
        .get(strtab_off..strtab_off + strsz)
        .ok_or(".dynstr OOB")?;
    let mut needed_names = Vec::new();
    for off in dt_needed {
        needed_names.push(read_cstr_from(
            dynstr,
            usize::try_from(off).map_err(|e| e.to_string())?,
        )?);
    }
    assert_eq!(
        needed_names,
        vec![
            "libc.so.6",
            "libm.so.6",
            "libcrypto.so.3",
            "libsqlite3.so.0"
        ],
        "DT_NEEDED SONAMEs must match Section 5c"
    );

    let symtab_off = usize::try_from(dt_symtab.ok_or("missing DT_SYMTAB")? - base_vaddr)
        .map_err(|e| e.to_string())?;
    let expected_syms = ["strlen", "hypot", "SHA256", "sqlite3_libversion_number"];
    for (idx, expected) in expected_syms.iter().enumerate() {
        let entry = symtab_off + (idx + 1) * 24;
        let st_name = usize::try_from(read_u32_le(&elf_dyn, entry)?).map_err(|e| e.to_string())?;
        let st_info = elf_dyn.get(entry + 4).copied().ok_or("st_info OOB")?;
        let st_shndx = read_u16_le(&elf_dyn, entry + 6)?;
        assert_eq!(st_info, 0x12, "dynsym must be STB_GLOBAL | STT_FUNC");
        assert_eq!(st_shndx, 0, "dynsym must be SHN_UNDEF");
        assert_eq!(read_cstr_from(dynstr, st_name)?, *expected);
    }

    let rela_off = usize::try_from(dt_rela.ok_or("missing DT_RELA")? - base_vaddr)
        .map_err(|e| e.to_string())?;
    let (rw_lo, rw_hi) = rw_load_vaddr_range.ok_or("missing RW PT_LOAD")?;
    for k in 0..4usize {
        let entry = rela_off + k * 24;
        let r_offset = read_u64_le(&elf_dyn, entry)?;
        let r_info = read_u64_le(&elf_dyn, entry + 8)?;
        assert!(
            r_offset >= rw_lo && r_offset + 8 <= rw_hi,
            "R_X86_64_GLOB_DAT target {r_offset:#x} must lie inside RW PT_LOAD [{rw_lo:#x}, {rw_hi:#x})"
        );
        assert_eq!(
            r_info & 0xFFFF_FFFF,
            6,
            "relocation type must be R_X86_64_GLOB_DAT (6)"
        );
        assert_eq!(
            r_info >> 32,
            (k + 1) as u64,
            "relocation sym index mismatch"
        );
    }

    // 2b. Symmetric AArch64 dynamic ELF64 structural check (`EM_AARCH64 = 183`,
    //     `PT_INTERP = "/lib/ld-linux-aarch64.so.1\0"`, `p_align = 0x10000`, `R_AARCH64_GLOB_DAT = 1025`).
    let (elf_a64, _) = compile_to_elf64_bytes_for_target(&p_dyn, AotTarget::AArch64Linux)
        .map_err(|e| format!("compile dyn_rls aarch64: {e}"))?;
    assert_eq!(elf_a64.get(0..4), Some(b"\x7fELF".as_slice()));
    assert_eq!(read_u16_le(&elf_a64, 16)?, 2, "aarch64 e_type == ET_EXEC");
    assert_eq!(
        read_u16_le(&elf_a64, 18)?,
        183,
        "aarch64 e_machine == EM_AARCH64"
    );
    let a64_phoff = usize::try_from(read_u64_le(&elf_a64, 32)?).map_err(|e| e.to_string())?;
    let a64_phentsize = usize::from(read_u16_le(&elf_a64, 54)?);
    let a64_phnum = usize::from(read_u16_le(&elf_a64, 56)?);
    assert_eq!(a64_phoff, 64);
    assert_eq!(a64_phentsize, 56);
    assert_eq!(
        a64_phnum, 8,
        "aarch64 dynamic ELF with const_data must have 8 Phdrs (PHDR, INTERP, R, RX, R-rodata, RW, DYNAMIC, GNU_STACK)"
    );

    let mut a64_interp: Option<(usize, usize)> = None;
    let mut a64_dyn: Option<(usize, usize)> = None;
    let mut a64_rw_range: Option<(u64, u64)> = None;
    let mut a64_loads = 0usize;
    let mut a64_has_phdr = false;
    let mut a64_has_gnu_stack = false;
    for i in 0..a64_phnum {
        let base = a64_phoff + i * a64_phentsize;
        let p_type = read_u32_le(&elf_a64, base)?;
        let p_flags = read_u32_le(&elf_a64, base + 4)?;
        let p_offset =
            usize::try_from(read_u64_le(&elf_a64, base + 8)?).map_err(|e| e.to_string())?;
        let p_vaddr = read_u64_le(&elf_a64, base + 16)?;
        let p_filesz =
            usize::try_from(read_u64_le(&elf_a64, base + 32)?).map_err(|e| e.to_string())?;
        let p_align = read_u64_le(&elf_a64, base + 48)?;
        match p_type {
            6 => a64_has_phdr = true,
            3 => a64_interp = Some((p_offset, p_filesz)),
            2 => a64_dyn = Some((p_offset, p_filesz)),
            0x6474_E551 => {
                a64_has_gnu_stack = true;
                assert_eq!(p_flags, 6, "aarch64 PT_GNU_STACK must be non-executable RW");
            }
            1 => {
                a64_loads += 1;
                assert_eq!(
                    p_align, 0x1_0000,
                    "aarch64 PT_LOAD must use 64 KiB p_align for 4K/64K kernel compatibility"
                );
                assert_eq!(
                    p_vaddr & 0xFFFF,
                    (p_offset as u64) & 0xFFFF,
                    "aarch64 PT_LOAD p_vaddr and p_offset must be congruent mod 64 KiB"
                );
                if p_flags == 6 {
                    a64_rw_range = Some((p_vaddr, p_vaddr.saturating_add(p_filesz as u64)));
                }
            }
            other => return Err(format!("unexpected aarch64 p_type {other:#x}")),
        }
    }
    assert!(a64_has_phdr, "aarch64 missing PT_PHDR");
    assert!(a64_has_gnu_stack, "aarch64 missing PT_GNU_STACK");
    assert_eq!(
        a64_loads, 4,
        "aarch64 expected R hdr, RX text, R rodata, RW dyn+got PT_LOADs"
    );
    let (a64_ioff, a64_ilen) = a64_interp.ok_or("aarch64 missing PT_INTERP")?;
    assert_eq!(
        elf_a64.get(a64_ioff..a64_ioff + a64_ilen),
        Some(b"/lib/ld-linux-aarch64.so.1\0".as_slice()),
        "aarch64 PT_INTERP must be /lib/ld-linux-aarch64.so.1"
    );

    let (a64_doff, a64_dlen) = a64_dyn.ok_or("aarch64 missing PT_DYNAMIC")?;
    let mut a64_needed = Vec::new();
    let mut a64_strtab: Option<u64> = None;
    let mut a64_symtab: Option<u64> = None;
    let mut a64_strsz: Option<u64> = None;
    let mut a64_rela: Option<u64> = None;
    let mut a64_relasz: Option<u64> = None;
    let mut a64_cur = a64_doff;
    while a64_cur < a64_doff + a64_dlen {
        let tag = read_u64_le(&elf_a64, a64_cur)?;
        let val = read_u64_le(&elf_a64, a64_cur + 8)?;
        a64_cur += 16;
        match tag {
            0 => break,
            1 => a64_needed.push(val),
            5 => a64_strtab = Some(val),
            6 => a64_symtab = Some(val),
            7 => a64_rela = Some(val),
            8 => a64_relasz = Some(val),
            10 => a64_strsz = Some(val),
            _ => {}
        }
    }
    assert_eq!(a64_relasz, Some(4 * 24));
    let a64_str_off = usize::try_from(a64_strtab.ok_or("aarch64 missing DT_STRTAB")? - base_vaddr)
        .map_err(|e| e.to_string())?;
    let a64_str_sz =
        usize::try_from(a64_strsz.ok_or("aarch64 missing DT_STRSZ")?).map_err(|e| e.to_string())?;
    let a64_dynstr = elf_a64
        .get(a64_str_off..a64_str_off + a64_str_sz)
        .ok_or("aarch64 .dynstr OOB")?;
    let mut a64_needed_names = Vec::new();
    for off in a64_needed {
        a64_needed_names.push(read_cstr_from(
            a64_dynstr,
            usize::try_from(off).map_err(|e| e.to_string())?,
        )?);
    }
    assert_eq!(
        a64_needed_names,
        vec![
            "libc.so.6",
            "libm.so.6",
            "libcrypto.so.3",
            "libsqlite3.so.0"
        ]
    );
    let a64_sym_off = usize::try_from(a64_symtab.ok_or("aarch64 missing DT_SYMTAB")? - base_vaddr)
        .map_err(|e| e.to_string())?;
    for (idx, expected) in expected_syms.iter().enumerate() {
        let entry = a64_sym_off + (idx + 1) * 24;
        let st_name = usize::try_from(read_u32_le(&elf_a64, entry)?).map_err(|e| e.to_string())?;
        assert_eq!(read_cstr_from(a64_dynstr, st_name)?, *expected);
    }
    let a64_rela_off = usize::try_from(a64_rela.ok_or("aarch64 missing DT_RELA")? - base_vaddr)
        .map_err(|e| e.to_string())?;
    let (a64_rw_lo, a64_rw_hi) = a64_rw_range.ok_or("aarch64 missing RW PT_LOAD")?;
    for k in 0..4usize {
        let entry = a64_rela_off + k * 24;
        let r_offset = read_u64_le(&elf_a64, entry)?;
        let r_info = read_u64_le(&elf_a64, entry + 8)?;
        assert!(
            r_offset >= a64_rw_lo && r_offset + 8 <= a64_rw_hi,
            "R_AARCH64_GLOB_DAT target {r_offset:#x} must lie inside RW PT_LOAD [{a64_rw_lo:#x}, {a64_rw_hi:#x})"
        );
        assert_eq!(
            r_info & 0xFFFF_FFFF,
            1025,
            "aarch64 relocation type must be R_AARCH64_GLOB_DAT (1025)"
        );
        assert_eq!(
            r_info >> 32,
            (k + 1) as u64,
            "aarch64 relocation sym index mismatch"
        );
    }

    // 3. Execute the dynamic program across Tier 0 == ELF64 AOT:
    //    strlen("hello")=5 + hypot(3,4)=5 + (sqlite3_libversion_number() > 0)=1 + (100..600)=2100 = 2111.
    let (bits, _) = run_tier0_and_aot_scalar(&p_dyn, "ac1_dyn_exec", &[])?;
    assert_eq!(bits, 2111u64);
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "AC-2 tests libc strlen/memcmp/snprintf, libm hypot/fma/ldexp, libcrypto SHA256 (empty/small/64KiB), NULL sentinels, and all bounds/PtrNul fail-closed traps across Tier 0 == ELF64 AOT"
)]
fn test_v09_ffi_libc_libm_libcrypto_and_bounds_traps_tier0_vs_aot() -> Result<(), String> {
    // 1. libc.so.6: strlen (empty, non-zero offset), memcmp (equal, diff, empty non-NULL, NULL/NULL len 0),
    //    snprintf (variadic with I64 + F64 + PtrMut + PtrNul, PLUS snprintf(NULL, 0, ...) PtrMut NULL probe!),
    //    and srand (Void return -> 0).
    let hello_writes = rls_write_u8_literal("h", 0, b"XXhello\0");
    let cmp_a_writes = rls_write_u8_literal("ca", 1, b"abcde");
    let cmp_b_writes = rls_write_u8_literal("cb", 2, b"abcdf");
    let fmt_writes = rls_write_u8_literal("f", 3, b"n=%ld x=%.2f\0");
    let libc_rls = format!(
        r#"
cap FFI
ffi 0 lib="libc.so.6" sym="strlen" params=ptr_nul ret=i64
ffi 1 lib="libc.so.6" sym="memcmp" params=ptr_ro,ptr_ro,i64 ret=i64
ffi 2 lib="libc.so.6" sym="snprintf" params=ptr_mut,i64,ptr_nul,i64,f64 ret=i64
ffi 3 lib="libc.so.6" sym="srand" params=i64 ret=void
proof 1 rule=region_decl target=0 lo=8 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=5 hi=64 witness=u8:plain
proof 3 rule=region_decl target=2 lo=5 hi=64 witness=u8:plain
proof 4 rule=region_decl target=3 lo=13 hi=64 witness=u8:plain
proof 5 rule=region_decl target=4 lo=0 hi=64 witness=u8:output
proof 6 rule=region_decl target=5 lo=0 hi=16 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $neg1 = ConstI64 i64x1 const_i64=-1
node $n1 = ConstI64 i64x1 const_i64=1
node $n2 = ConstI64 i64x1 const_i64=2
node $n4 = ConstI64 i64x1 const_i64=4
node $n5 = ConstI64 i64x1 const_i64=5
node $n6 = ConstI64 i64x1 const_i64=6
node $n7 = ConstI64 i64x1 const_i64=7
node $n13 = ConstI64 i64x1 const_i64=13
node $n32 = ConstI64 i64x1 const_i64=32
node $val42 = ConstI64 i64x1 const_i64=42
node $fval = ConstF64 f64x1 const=3.25
{hello_writes}
{cmp_a_writes}
{cmp_b_writes}
{fmt_writes}
node $o_init = RegionNew u8x1 a=4 b=$n32
node $l0 = RegionLease u8x1 a=0 b=0
node $l1 = RegionLease u8x1 a=1 b=0
node $l2 = RegionLease u8x1 a=2 b=0
node $l3 = RegionLease u8x1 a=3 b=0
node $l5 = RegionLease u8x1 a=5 b=0
node $bh = FfiBuf i64x1 a=0 b=ptr_nul c=$n2 d=$n6
node $bempty_nul = FfiBuf i64x1 a=0 b=ptr_nul c=$n7 d=$n1
node $len_hello = FfiCall i64x1 a=0 b=$bh c=none d=none
node $len_empty = FfiCall i64x1 a=0 b=$bempty_nul c=none d=none
node $ba4 = FfiBuf i64x1 a=1 b=ptr_ro c=$z d=$n4
node $bb4 = FfiBuf i64x1 a=2 b=ptr_ro c=$z d=$n4
node $cmp_eq = FfiCall i64x1 a=1 b=$ba4 c=$bb4 d=$n4
node $ba5 = FfiBuf i64x1 a=1 b=ptr_ro c=$z d=$n5
node $bb5 = FfiBuf i64x1 a=2 b=ptr_ro c=$z d=$n5
node $cmp_lt = FfiCall i64x1 a=1 b=$ba5 c=$bb5 d=$n5
node $bnull_ro = FfiBuf i64x1 a=5 b=ptr_ro c=$neg1 d=$z
node $cmp_null0 = FfiCall i64x1 a=1 b=$bnull_ro c=$bnull_ro d=$z
node $bempty_ro = FfiBuf i64x1 a=5 b=ptr_ro c=$z d=$z
node $cmp_empty0 = FfiCall i64x1 a=1 b=$bempty_ro c=$bempty_ro d=$z
node $bfmt = FfiBuf i64x1 a=3 b=ptr_nul c=$z d=$n13
node $bnull_mut = FfiBuf i64x1 a=4 b=ptr_mut c=$neg1 d=$z
node $ca_probe = CallArg i64x1 proof=1 a=$val42 b=$fval c=none
node $probe_len = FfiCall i64x1 a=2 b=$bnull_mut c=$z d=$bfmt
node $bout = FfiBuf i64x1 a=4 b=ptr_mut c=$z d=$n32
node $ca_fmt = CallArg i64x1 proof=1 a=$val42 b=$fval c=none
node $written = FfiCall i64x1 a=2 b=$bout c=$n32 d=$bfmt
node $void_r = FfiCall i64x1 a=3 b=$val42 c=none d=none
node $u5 = RegionEndLease u8x1 a=5 b=0
node $u3 = RegionEndLease u8x1 a=3 b=0
node $u2 = RegionEndLease u8x1 a=2 b=0
node $u1 = RegionEndLease u8x1 a=1 b=0
node $u0 = RegionEndLease u8x1 a=0 b=0
node $idx20 = ConstI64 i64x1 const_i64=20
node $idx21 = ConstI64 i64x1 const_i64=21
node $idx22 = ConstI64 i64x1 const_i64=22
node $idx23 = ConstI64 i64x1 const_i64=23
node $idx24 = ConstI64 i64x1 const_i64=24
node $idx25 = ConstI64 i64x1 const_i64=25
node $idx26 = ConstI64 i64x1 const_i64=26
node $idx27 = ConstI64 i64x1 const_i64=27
node $u_lh = Cast u8x1 a=$len_hello b=0
node $u_le = Cast u8x1 a=$len_empty b=0
node $u_eq = Cast u8x1 a=$cmp_eq b=0
node $lt_eq = CmpEq maskx1 a=$cmp_lt b=$z
node $lt_nz = MaskNot maskx1 a=$lt_eq b=0
node $lt_i = Cast i64x1 a=$lt_nz b=0
node $lt_b = Cast u8x1 a=$lt_i b=0
node $u_n0 = Cast u8x1 a=$cmp_null0 b=0
node $u_e0 = Cast u8x1 a=$cmp_empty0 b=0
node $u_pl = Cast u8x1 a=$probe_len b=0
node $u_wr = Cast u8x1 a=$written b=0
node $st20 = RegionStore u8x1 a=4 b=$idx20 c=$u_lh
node $st21 = RegionStore u8x1 a=4 b=$idx21 c=$u_le
node $st22 = RegionStore u8x1 a=4 b=$idx22 c=$u_eq
node $st23 = RegionStore u8x1 a=4 b=$idx23 c=$lt_b
node $st24 = RegionStore u8x1 a=4 b=$idx24 c=$u_n0
node $st25 = RegionStore u8x1 a=4 b=$idx25 c=$u_e0
node $st26 = RegionStore u8x1 a=4 b=$idx26 c=$u_pl
node $st27 = RegionStore u8x1 a=4 b=$idx27 c=$u_wr
output $void_r
"#
    );
    let p_libc = assemble_rls(&libc_rls).map_err(|e| format!("assemble libc_rls: {e}"))?;
    #[cfg(target_os = "linux")]
    {
        let (void_bits, out_bytes) = run_tier0_and_aot_scalar(&p_libc, "ac2_libc", &[])?;
        assert_eq!(void_bits, 0);
        assert_eq!(out_bytes.get(0..12), Some(b"n=42 x=3.25\0".as_slice()));
        assert_eq!(out_bytes.get(20), Some(&5)); // strlen("hello") == 5
        assert_eq!(out_bytes.get(21), Some(&0)); // strlen("") == 0
        assert_eq!(out_bytes.get(22), Some(&0)); // memcmp("abcd", "abcd", 4) == 0
        assert_eq!(out_bytes.get(23), Some(&1)); // memcmp("abcde", "abcdf", 5) != 0
        assert_eq!(out_bytes.get(24), Some(&0)); // memcmp(NULL, NULL, 0) == 0
        assert_eq!(out_bytes.get(25), Some(&0)); // memcmp(empty, empty, 0) == 0
        assert_eq!(out_bytes.get(26), Some(&11)); // snprintf(NULL, 0, ...) == 11
        assert_eq!(out_bytes.get(27), Some(&11)); // snprintf(buf, 32, ...) == 11
    }
    #[cfg(not(target_os = "linux"))]
    {
        // On macOS ARM64 variadic `snprintf(...)` uses stack args; on Windows `ucrtbase.dll` does
        // not export `snprintf` as a bare symbol. Verify non-variadic `strlen`, `memcmp` (including
        // NULL/empty), and `srand` natively on non-Linux hosts.
        let _ = p_libc;
        let mac_libc_rls = format!(
            r#"
cap FFI
ffi 0 lib="libc.so.6" sym="strlen" params=ptr_nul ret=i64
ffi 1 lib="libc.so.6" sym="memcmp" params=ptr_ro,ptr_ro,i64 ret=i64
ffi 2 lib="libc.so.6" sym="srand" params=i64 ret=void
proof 1 rule=region_decl target=0 lo=8 hi=64 witness=u8:plain
proof 2 rule=region_decl target=1 lo=5 hi=64 witness=u8:plain
proof 3 rule=region_decl target=2 lo=5 hi=64 witness=u8:plain
proof 4 rule=region_decl target=4 lo=0 hi=64 witness=u8:output
proof 5 rule=region_decl target=5 lo=0 hi=16 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $neg1 = ConstI64 i64x1 const_i64=-1
node $n1 = ConstI64 i64x1 const_i64=1
node $n2 = ConstI64 i64x1 const_i64=2
node $n4 = ConstI64 i64x1 const_i64=4
node $n5 = ConstI64 i64x1 const_i64=5
node $n6 = ConstI64 i64x1 const_i64=6
node $n7 = ConstI64 i64x1 const_i64=7
node $n32 = ConstI64 i64x1 const_i64=32
node $val42 = ConstI64 i64x1 const_i64=42
{hello_writes}
{cmp_a_writes}
{cmp_b_writes}
node $o_init = RegionNew u8x1 a=4 b=$n32
node $l0 = RegionLease u8x1 a=0 b=0
node $l1 = RegionLease u8x1 a=1 b=0
node $l2 = RegionLease u8x1 a=2 b=0
node $l5 = RegionLease u8x1 a=5 b=0
node $bh = FfiBuf i64x1 a=0 b=ptr_nul c=$n2 d=$n6
node $bempty_nul = FfiBuf i64x1 a=0 b=ptr_nul c=$n7 d=$n1
node $len_hello = FfiCall i64x1 a=0 b=$bh c=none d=none
node $len_empty = FfiCall i64x1 a=0 b=$bempty_nul c=none d=none
node $ba4 = FfiBuf i64x1 a=1 b=ptr_ro c=$z d=$n4
node $bb4 = FfiBuf i64x1 a=2 b=ptr_ro c=$z d=$n4
node $cmp_eq = FfiCall i64x1 a=1 b=$ba4 c=$bb4 d=$n4
node $ba5 = FfiBuf i64x1 a=1 b=ptr_ro c=$z d=$n5
node $bb5 = FfiBuf i64x1 a=2 b=ptr_ro c=$z d=$n5
node $cmp_lt = FfiCall i64x1 a=1 b=$ba5 c=$bb5 d=$n5
node $bnull_ro = FfiBuf i64x1 a=5 b=ptr_ro c=$neg1 d=$z
node $cmp_null0 = FfiCall i64x1 a=1 b=$bnull_ro c=$bnull_ro d=$z
node $bempty_ro = FfiBuf i64x1 a=5 b=ptr_ro c=$z d=$z
node $cmp_empty0 = FfiCall i64x1 a=1 b=$bempty_ro c=$bempty_ro d=$z
node $void_r = FfiCall i64x1 a=2 b=$val42 c=none d=none
node $u5 = RegionEndLease u8x1 a=5 b=0
node $u2 = RegionEndLease u8x1 a=2 b=0
node $u1 = RegionEndLease u8x1 a=1 b=0
node $u0 = RegionEndLease u8x1 a=0 b=0
node $idx20 = ConstI64 i64x1 const_i64=20
node $idx21 = ConstI64 i64x1 const_i64=21
node $idx22 = ConstI64 i64x1 const_i64=22
node $idx23 = ConstI64 i64x1 const_i64=23
node $idx24 = ConstI64 i64x1 const_i64=24
node $idx25 = ConstI64 i64x1 const_i64=25
node $u_lh = Cast u8x1 a=$len_hello b=0
node $u_le = Cast u8x1 a=$len_empty b=0
node $u_eq = Cast u8x1 a=$cmp_eq b=0
node $lt_eq = CmpEq maskx1 a=$cmp_lt b=$z
node $lt_nz = MaskNot maskx1 a=$lt_eq b=0
node $lt_i = Cast i64x1 a=$lt_nz b=0
node $lt_b = Cast u8x1 a=$lt_i b=0
node $u_n0 = Cast u8x1 a=$cmp_null0 b=0
node $u_e0 = Cast u8x1 a=$cmp_empty0 b=0
node $st20 = RegionStore u8x1 a=4 b=$idx20 c=$u_lh
node $st21 = RegionStore u8x1 a=4 b=$idx21 c=$u_le
node $st22 = RegionStore u8x1 a=4 b=$idx22 c=$u_eq
node $st23 = RegionStore u8x1 a=4 b=$idx23 c=$lt_b
node $st24 = RegionStore u8x1 a=4 b=$idx24 c=$u_n0
node $st25 = RegionStore u8x1 a=4 b=$idx25 c=$u_e0
output $void_r
"#
        );
        let p_mac =
            assemble_rls(&mac_libc_rls).map_err(|e| format!("assemble mac_libc_rls: {e}"))?;
        let (void_bits, out_bytes) = run_tier0_and_aot_scalar(&p_mac, "ac2_libc_mac", &[])?;
        assert_eq!(void_bits, 0);
        assert_eq!(out_bytes.get(20), Some(&5));
        assert_eq!(out_bytes.get(21), Some(&0));
        assert_eq!(out_bytes.get(22), Some(&0));
        assert_eq!(out_bytes.get(23), Some(&1));
        assert_eq!(out_bytes.get(24), Some(&0));
        assert_eq!(out_bytes.get(25), Some(&0));
    }

    // 2. libm.so.6: hypot(3.0, 4.0) = 5.0, fma(2.5, 4.0, 1.25) = 11.25, ldexp(1.5, 4) = 24.0
    //    (mixed F64 + I64 arguments!). Total = 5.0 + 11.25 + 24.0 = 40.25.
    let libm_rls = r#"
cap FFI
ffi 0 lib="libm.so.6" sym="hypot" params=f64,f64 ret=f64
ffi 1 lib="libm.so.6" sym="fma" params=f64,f64,f64 ret=f64
ffi 2 lib="libm.so.6" sym="ldexp" params=f64,i64 ret=f64
node $f3 = ConstF64 f64x1 const=3.0
node $f4 = ConstF64 f64x1 const=4.0
node $f25 = ConstF64 f64x1 const=2.5
node $f125 = ConstF64 f64x1 const=1.25
node $f15 = ConstF64 f64x1 const=1.5
node $exp4 = ConstI64 i64x1 const_i64=4
node $h = FfiCall f64x1 a=0 b=$f3 c=$f4 d=none
node $m = FfiCall f64x1 a=1 b=$f25 c=$f4 d=$f125
node $l = FfiCall f64x1 a=2 b=$f15 c=$exp4 d=none
node $s1 = Add f64x1 a=$h b=$m
node $s2 = Add f64x1 a=$s1 b=$l
output $s2
"#;
    let p_libm = assemble_rls(libm_rls).map_err(|e| format!("assemble libm_rls: {e}"))?;
    let (libm_bits, _) = run_tier0_and_aot_scalar(&p_libm, "ac2_libm", &[])?;
    assert_eq!(f64::from_bits(libm_bits), 40.25);

    // 3. libcrypto.so.3: SHA256 over empty (0B), small ("abc", 3B), and 64 KiB (65536B) payloads
    //    read via Input region and written into PtrMut U8 Output region.
    let sha256_rls = r#"
cap FFI
ffi 0 lib="libcrypto.so.3" sym="SHA256" params=ptr_ro,i64,ptr_mut ret=void
proof 1 rule=region_decl target=0 lo=0 hi=65536 witness=u8:input
proof 2 rule=region_decl target=1 lo=32 hi=32 witness=u8:output
node $z = ConstI64 i64x1 const_i64=0
node $n32 = ConstI64 i64x1 const_i64=32
node $in_len = RegionLen i64x1 a=0 b=0
node $l0 = RegionLease u8x1 a=0 b=0
node $bin = FfiBuf i64x1 a=0 b=ptr_ro c=$z d=$in_len
node $bout = FfiBuf i64x1 a=1 b=ptr_mut c=$z d=$n32
node $rc = FfiCall i64x1 a=0 b=$bin c=$in_len d=$bout
node $u0 = RegionEndLease u8x1 a=0 b=0
output $rc
"#;
    let p_sha = assemble_rls(sha256_rls).map_err(|e| format!("assemble sha256_rls: {e}"))?;
    let (_, sha_empty) = run_tier0_and_aot_scalar(&p_sha, "ac2_sha256_empty", b"")?;
    let expected_empty: [u8; 32] = [
        0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f, 0xb9,
        0x24, 0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b, 0x78, 0x52,
        0xb8, 0x55,
    ];
    assert_eq!(sha_empty.as_slice(), expected_empty.as_slice());

    let (_, sha_abc) = run_tier0_and_aot_scalar(&p_sha, "ac2_sha256_abc", b"abc")?;
    let expected_abc: [u8; 32] = [
        0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22,
        0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00,
        0x15, 0xad,
    ];
    assert_eq!(sha_abc.as_slice(), expected_abc.as_slice());

    // 64 KiB all-zero payload: well-known SHA-256 of 65536 zero bytes =
    // de2f256064a0af797747c2b97505dc0b9f3df0de4f489eac731c23ae9ca9cc31.
    let payload_64k = vec![0u8; 65_536];
    let (_, sha_64k) = run_tier0_and_aot_scalar(&p_sha, "ac2_sha256_64k_zero", &payload_64k)?;
    let expected_64k_zero: [u8; 32] = [
        0xde, 0x2f, 0x25, 0x60, 0x64, 0xa0, 0xaf, 0x79, 0x77, 0x47, 0xc2, 0xb9, 0x75, 0x05, 0xdc,
        0x0b, 0x9f, 0x3d, 0xf0, 0xde, 0x4f, 0x48, 0x9e, 0xac, 0x73, 0x1c, 0x23, 0xae, 0x9c, 0xa9,
        0xcc, 0x31,
    ];
    assert_eq!(sha_64k.as_slice(), expected_64k_zero.as_slice());

    // Also test a non-zero 64 KiB binary pattern (all byte values 0..=255) for Tier 0 == AOT equivalence.
    let pattern_64k: Vec<u8> = (0..65_536usize)
        .map(|i| u8::try_from((i.wrapping_mul(31).wrapping_add(7)) & 0xFF).unwrap_or(0))
        .collect();
    let (_, sha_pat) = run_tier0_and_aot_scalar(&p_sha, "ac2_sha256_64k_pat", &pattern_64k)?;
    assert_eq!(sha_pat.len(), 32);
    assert_ne!(sha_pat.as_slice(), expected_64k_zero.as_slice());

    // 4. Fail-closed bounds and PtrNul traps (Tier 0: RegionBoundsOutOfRange; AOT: exit 71 BEFORE C entry).
    //    (a) PtrRo bounds traps: negative len, off=-2/len=0, off=-1/len=1, off+len overflow, off+len > len.
    let ptr_ro_trap_cases: [(&str, i64, i64); 5] = [
        ("ptr_ro_neg_len", 0, -1),
        ("ptr_ro_neg2_off", -2, 0),
        ("ptr_ro_neg1_len1", -1, 1),
        ("ptr_ro_overflow", i64::MAX, 1),
        ("ptr_ro_oob", 5, 4),
    ];
    for (name, off, len) in ptr_ro_trap_cases {
        let rls = format!(
            r#"
cap FFI
ffi 0 lib="libc.so.6" sym="memcmp" params=ptr_ro,ptr_ro,i64 ret=i64
proof 1 rule=region_decl target=0 lo=8 hi=8 witness=u8:plain
node $off = ConstI64 i64x1 const_i64={off}
node $len = ConstI64 i64x1 const_i64={len}
node $z = ConstI64 i64x1 const_i64=0
node $l0 = RegionLease u8x1 a=0 b=0
node $b = FfiBuf i64x1 a=0 b=ptr_ro c=$off d=$len
node $r = FfiCall i64x1 a=0 b=$b c=$b d=$z
node $u0 = RegionEndLease u8x1 a=0 b=0
output $r
"#
        );
        let prog = assemble_rls(&rls).map_err(|e| format!("assemble {name}: {e}"))?;
        assert_bounds_trap_tier0_and_aot(&prog, name, &[])?;
    }

    //    (b) PtrMut I64 element-count OOB (`len=3` on 2-element I64 region) + negative len.
    let ptr_mut_i64_oob = r#"
cap FFI
ffi 0 lib="libc.so.6" sym="memset" params=ptr_mut,i64,i64 ret=i64
proof 1 rule=region_decl target=0 lo=2 hi=2 witness=i64:plain
node $z = ConstI64 i64x1 const_i64=0
node $n3 = ConstI64 i64x1 const_i64=3
node $b = FfiBuf i64x1 a=0 b=ptr_mut c=$z d=$n3
node $r = FfiCall i64x1 a=0 b=$b c=$z d=$z
output $r
"#;
    let p_mut_oob =
        assemble_rls(ptr_mut_i64_oob).map_err(|e| format!("assemble ptr_mut_i64_oob: {e}"))?;
    assert_bounds_trap_tier0_and_aot(&p_mut_oob, "ptr_mut_i64_oob", &[])?;

    //    (c) PtrNul traps: NULL sentinel (-1, 0), len == 0, missing trailing NUL, interior NUL.
    let ptr_nul_cases: [(&str, &[u8], i64, i64); 4] = [
        ("ptr_nul_null_sentinel", b"abc\0", -1, 0),
        ("ptr_nul_zero_len", b"abc\0", 0, 0),
        ("ptr_nul_missing_trailing", b"abcd", 0, 4),
        ("ptr_nul_interior_nul", b"a\0b\0", 0, 4),
    ];
    for (name, input_bytes, off, len) in ptr_nul_cases {
        let rls = format!(
            r#"
cap FFI
ffi 0 lib="libc.so.6" sym="strlen" params=ptr_nul ret=i64
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=u8:input
node $off = ConstI64 i64x1 const_i64={off}
node $len = ConstI64 i64x1 const_i64={len}
node $l0 = RegionLease u8x1 a=0 b=0
node $b = FfiBuf i64x1 a=0 b=ptr_nul c=$off d=$len
node $r = FfiCall i64x1 a=0 b=$b c=none d=none
node $u0 = RegionEndLease u8x1 a=0 b=0
output $r
"#
        );
        let prog = assemble_rls(&rls).map_err(|e| format!("assemble {name}: {e}"))?;
        assert_bounds_trap_tier0_and_aot(&prog, name, input_bytes)?;
    }

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "AC-3 links a multi-module CAP_FFI SQLite3 program and verifies both :memory: and temp-file sessions across Tier 0 == ELF64 AOT"
)]
fn test_v09_ffi_sqlite3_stateful_handles_tier0_vs_aot() -> Result<(), String> {
    // Module A (`sqlite_helper`): exports `insert_row(db, id, amount)` using sqlite3_prepare_v2 (5 args),
    // sqlite3_bind_int64, sqlite3_bind_text (5 args), sqlite3_step, sqlite3_finalize, and a shared
    // I64 handle scratch region `stmt_slot` + U8 SQL/label buffer `sql_buf`.
    let insert_sql = b"INSERT INTO items(id, label, amount) VALUES(?, ?, ?)\0";
    let label_bytes = b"rul-row";
    let mut mod_a_writes = rls_write_u8_literal("ins", 1, insert_sql);
    let label_off = insert_sql.len();
    for (i, &b) in label_bytes.iter().enumerate() {
        use std::fmt::Write as _;
        let pos = label_off + i;
        let _ = writeln!(
            mod_a_writes,
            "node $lbl_i{i} = ConstI64 i64x1 const_i64={pos}"
        );
        let _ = writeln!(
            mod_a_writes,
            "node $lbl_c{i} = ConstI64 i64x1 const_i64={b}"
        );
        let _ = writeln!(mod_a_writes, "node $lbl_v{i} = Cast u8x1 a=$lbl_c{i} b=0");
        let _ = writeln!(
            mod_a_writes,
            "node $lbl_s{i} = RegionStore u8x1 a=1 b=$lbl_i{i} c=$lbl_v{i}"
        );
    }
    let insert_sql_len = insert_sql.len() - 1;
    let label_len = label_bytes.len();
    let mod_a_rls = format!(
        r#"
cap FFI
export func insert_row 0
export region stmt_slot 0
export region helper_buf 1
export region null_mut_slot 2
ffi 0 lib="libsqlite3.so.0" sym="sqlite3_prepare_v2" params=i64,ptr_ro,i64,ptr_mut,ptr_mut ret=i64
ffi 1 lib="libsqlite3.so.0" sym="sqlite3_bind_int64" params=i64,i64,i64 ret=i64
ffi 2 lib="libsqlite3.so.0" sym="sqlite3_bind_text" params=i64,i64,ptr_ro,i64,i64 ret=i64
ffi 3 lib="libsqlite3.so.0" sym="sqlite3_step" params=i64 ret=i64
ffi 4 lib="libsqlite3.so.0" sym="sqlite3_finalize" params=i64 ret=i64
proof 1 rule=region_decl target=0 lo=1 hi=4 witness=i64:plain
proof 2 rule=region_decl target=1 lo=128 hi=256 witness=u8:plain
proof 3 rule=region_decl target=2 lo=0 hi=4 witness=u8:plain
proof 4 rule=func_sig target=0 lo=3 hi=i64,i64,i64 witness=i64
proof 5 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 6 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 7 rule=func_region_effect func=0 slot=2 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $db = LocalGet i64x1 a=0 b=0
node $id = LocalGet i64x1 a=1 b=0
node $amt = LocalGet i64x1 a=2 b=0
node $z = ConstI64 i64x1 const_i64=0
node $neg1 = ConstI64 i64x1 const_i64=-1
node $n1 = ConstI64 i64x1 const_i64=1
node $n2 = ConstI64 i64x1 const_i64=2
node $n3 = ConstI64 i64x1 const_i64=3
node $sql_len = ConstI64 i64x1 const_i64={insert_sql_len}
node $lbl_off = ConstI64 i64x1 const_i64={label_off}
node $lbl_len = ConstI64 i64x1 const_i64={label_len}
{mod_a_writes}
node $l1 = RegionLease u8x1 a=1 b=0
node $bsql = FfiBuf i64x1 a=1 b=ptr_ro c=$z d=$sql_len
node $bstmt = FfiBuf i64x1 a=0 b=ptr_mut c=$z d=$n1
node $bnull = FfiBuf i64x1 a=2 b=ptr_mut c=$neg1 d=$z
node $ca_prep = CallArg i64x1 proof=1 a=$bstmt b=$bnull c=none
node $rc_prep = FfiCall i64x1 a=0 b=$db c=$bsql d=$sql_len
node $stmt = RegionLoad i64x1 a=0 b=$z
node $rc_b1 = FfiCall i64x1 a=1 b=$stmt c=$n1 d=$id
node $blbl = FfiBuf i64x1 a=1 b=ptr_ro c=$lbl_off d=$lbl_len
node $ca_bt = CallArg i64x1 proof=1 a=$lbl_len b=$neg1 c=none
node $rc_b2 = FfiCall i64x1 a=2 b=$stmt c=$n2 d=$blbl
node $rc_b3 = FfiCall i64x1 a=1 b=$stmt c=$n3 d=$amt
node $rc_step = FfiCall i64x1 a=3 b=$stmt c=none d=none
node $rc_fin = FfiCall i64x1 a=4 b=$stmt c=none d=none
node $u1 = RegionEndLease u8x1 a=1 b=0
node $s1 = Add i64x1 a=$rc_prep b=$rc_b1
node $s2 = Add i64x1 a=$s1 b=$rc_b2
node $s3 = Add i64x1 a=$s2 b=$rc_b3
node $s4 = Add i64x1 a=$s3 b=$rc_step
node $s5 = Add i64x1 a=$s4 b=$rc_fin
node $ret = Return i64x1 a=$s5 b=0
node $end = End i64x1 a=0 b=0
output $f0
"#
    );
    let mod_a = assemble_rls(&mod_a_rls).map_err(|e| format!("assemble mod_a: {e}"))?;

    // Module B (`main`): reads NUL-terminated DB path from Input region (slot 0), opens DB via
    // sqlite3_open_v2, creates table, calls `insert_row` 3 times (amounts 100, 250, 650 => SUM=1000),
    // queries `SELECT SUM(amount), COUNT(*) FROM items` + `SELECT label FROM items WHERE id = 2`
    // (verifying sqlite3_column_int64, sqlite3_column_bytes, sqlite3_column_blob != 0),
    // finalizes statements, closes DB via sqlite3_close_v2, and returns a packed checksum:
    //   sum_amount * 1000 + row_count * 100 + label_bytes * 10 + blob_nonnull
    //   = 1000 * 1000 + 3 * 100 + 7 * 10 + 1 = 1_000_371 (when all rc checks succeed).
    let create_sql = b"CREATE TABLE items(id INTEGER, label TEXT, amount INTEGER)";
    let sum_sql = b"SELECT SUM(amount), COUNT(*) FROM items";
    let lbl_sql = b"SELECT label FROM items WHERE id = 2";
    let off_create = 0usize;
    let off_sum = create_sql.len();
    let off_lbl = off_sum + sum_sql.len();
    let mut main_sql_all = Vec::new();
    main_sql_all.extend_from_slice(create_sql);
    main_sql_all.extend_from_slice(sum_sql);
    main_sql_all.extend_from_slice(lbl_sql);
    let main_sql_writes = rls_write_u8_literal("msql", 2, &main_sql_all);
    let len_create = create_sql.len();
    let len_sum = sum_sql.len();
    let len_lbl = lbl_sql.len();

    let mod_b_rls = format!(
        r#"
cap FFI
import func insert_row 0
import region stmt_slot 3
import region helper_buf 4
import region null_mut_slot 5
ffi 0 lib="libsqlite3.so.0" sym="sqlite3_open_v2" params=ptr_nul,ptr_mut,i64,ptr_ro ret=i64
ffi 1 lib="libsqlite3.so.0" sym="sqlite3_prepare_v2" params=i64,ptr_ro,i64,ptr_mut,ptr_mut ret=i64
ffi 2 lib="libsqlite3.so.0" sym="sqlite3_step" params=i64 ret=i64
ffi 3 lib="libsqlite3.so.0" sym="sqlite3_column_int64" params=i64,i64 ret=i64
ffi 4 lib="libsqlite3.so.0" sym="sqlite3_column_bytes" params=i64,i64 ret=i64
ffi 5 lib="libsqlite3.so.0" sym="sqlite3_column_blob" params=i64,i64 ret=i64
ffi 6 lib="libsqlite3.so.0" sym="sqlite3_finalize" params=i64 ret=i64
ffi 7 lib="libsqlite3.so.0" sym="sqlite3_close_v2" params=i64 ret=i64
proof 1 rule=region_decl target=0 lo=0 hi=512 witness=u8:input
proof 2 rule=region_decl target=1 lo=2 hi=4 witness=i64:plain
proof 3 rule=region_decl target=2 lo=256 hi=512 witness=u8:plain
proof 4 rule=region_decl target=3 lo=1 hi=4 witness=i64:plain
proof 5 rule=region_decl target=4 lo=128 hi=256 witness=u8:plain
proof 6 rule=region_decl target=5 lo=0 hi=4 witness=u8:plain
proof 7 rule=func_sig target=0 lo=3 hi=i64,i64,i64 witness=i64
proof 8 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 9 rule=func_region_effect func=0 slot=3 pre=owned post=owned
proof 10 rule=func_region_effect func=0 slot=4 pre=owned post=owned
proof 11 rule=func_region_effect func=0 slot=5 pre=owned post=owned
proof 12 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 13 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 14 rule=func_region_effect func=1 slot=2 pre=owned post=owned
proof 15 rule=func_region_effect func=1 slot=3 pre=owned post=owned
proof 16 rule=func_region_effect func=1 slot=4 pre=owned post=owned
proof 17 rule=func_region_effect func=1 slot=5 pre=owned post=owned
node $main = Func i64x1 a=1 b=0
node $z = ConstI64 i64x1 const_i64=0
node $neg1 = ConstI64 i64x1 const_i64=-1
node $n1 = ConstI64 i64x1 const_i64=1
node $n2 = ConstI64 i64x1 const_i64=2
node $n3 = ConstI64 i64x1 const_i64=3
node $flags = ConstI64 i64x1 const_i64=6
node $a100 = ConstI64 i64x1 const_i64=100
node $a250 = ConstI64 i64x1 const_i64=250
node $a650 = ConstI64 i64x1 const_i64=650
node $k1000 = ConstI64 i64x1 const_i64=1000
node $k10 = ConstI64 i64x1 const_i64=10
node $k10000000 = ConstI64 i64x1 const_i64=10000000
node $oc = ConstI64 i64x1 const_i64={off_create}
node $lc = ConstI64 i64x1 const_i64={len_create}
node $os = ConstI64 i64x1 const_i64={off_sum}
node $ls = ConstI64 i64x1 const_i64={len_sum}
node $ol = ConstI64 i64x1 const_i64={off_lbl}
node $ll = ConstI64 i64x1 const_i64={len_lbl}
{main_sql_writes}
node $path_len = RegionLen i64x1 a=0 b=0
node $l0 = RegionLease u8x1 a=0 b=0
node $bpath = FfiBuf i64x1 a=0 b=ptr_nul c=$z d=$path_len
node $bdb = FfiBuf i64x1 a=1 b=ptr_mut c=$z d=$n1
node $bvfs_null = FfiBuf i64x1 a=0 b=ptr_ro c=$neg1 d=$z
node $ca_open = CallArg i64x1 proof=1 a=$bvfs_null b=none c=none
node $rc_open = FfiCall i64x1 a=0 b=$bpath c=$bdb d=$flags
node $u0 = RegionEndLease u8x1 a=0 b=0
node $db = RegionLoad i64x1 a=1 b=$z

node $l2 = RegionLease u8x1 a=2 b=0
node $bcreate = FfiBuf i64x1 a=2 b=ptr_ro c=$oc d=$lc
node $bstmt = FfiBuf i64x1 a=1 b=ptr_mut c=$n1 d=$n1
node $btail_null = FfiBuf i64x1 a=5 b=ptr_mut c=$neg1 d=$z
node $ca_cr = CallArg i64x1 proof=1 a=$bstmt b=$btail_null c=none
node $rc_cr_p = FfiCall i64x1 a=1 b=$db c=$bcreate d=$lc
node $st_cr = RegionLoad i64x1 a=1 b=$n1
node $rc_cr_s = FfiCall i64x1 a=2 b=$st_cr c=none d=none
node $rc_cr_f = FfiCall i64x1 a=6 b=$st_cr c=none d=none
node $u2a = RegionEndLease u8x1 a=2 b=0

node $ca_ins1 = CallArg i64x1 a=$a100 b=none
node $r_ins1 = Call i64x1 a=0 b=$db c=$n1
node $ca_ins2 = CallArg i64x1 a=$a250 b=none
node $r_ins2 = Call i64x1 a=0 b=$db c=$n2
node $ca_ins3 = CallArg i64x1 a=$a650 b=none
node $r_ins3 = Call i64x1 a=0 b=$db c=$n3

node $l2b = RegionLease u8x1 a=2 b=0
node $bsum = FfiBuf i64x1 a=2 b=ptr_ro c=$os d=$ls
node $bstmt2 = FfiBuf i64x1 a=1 b=ptr_mut c=$n1 d=$n1
node $btail2 = FfiBuf i64x1 a=5 b=ptr_mut c=$neg1 d=$z
node $ca_sum = CallArg i64x1 proof=1 a=$bstmt2 b=$btail2 c=none
node $rc_sum_p = FfiCall i64x1 a=1 b=$db c=$bsum d=$ls
node $st_sum = RegionLoad i64x1 a=1 b=$n1
node $rc_sum_s = FfiCall i64x1 a=2 b=$st_sum c=none d=none
node $col_sum = FfiCall i64x1 a=3 b=$st_sum c=$z d=none
node $col_cnt = FfiCall i64x1 a=3 b=$st_sum c=$n1 d=none
node $rc_sum_f = FfiCall i64x1 a=6 b=$st_sum c=none d=none

node $blbl = FfiBuf i64x1 a=2 b=ptr_ro c=$ol d=$ll
node $bstmt3 = FfiBuf i64x1 a=1 b=ptr_mut c=$n1 d=$n1
node $btail3 = FfiBuf i64x1 a=5 b=ptr_mut c=$neg1 d=$z
node $ca_lbl = CallArg i64x1 proof=1 a=$bstmt3 b=$btail3 c=none
node $rc_lbl_p = FfiCall i64x1 a=1 b=$db c=$blbl d=$ll
node $st_lbl = RegionLoad i64x1 a=1 b=$n1
node $rc_lbl_s = FfiCall i64x1 a=2 b=$st_lbl c=none d=none
node $col_bytes = FfiCall i64x1 a=4 b=$st_lbl c=$z d=none
node $col_blob = FfiCall i64x1 a=5 b=$st_lbl c=$z d=none
node $rc_lbl_f = FfiCall i64x1 a=6 b=$st_lbl c=none d=none
node $u2b = RegionEndLease u8x1 a=2 b=0

node $rc_close = FfiCall i64x1 a=7 b=$db c=none d=none

node $blob_z = CmpEq maskx1 a=$col_blob b=$z
node $blob_ok_m = MaskNot maskx1 a=$blob_z b=0
node $blob_ok = Cast i64x1 a=$blob_ok_m b=0
node $p1 = Mul i64x1 a=$col_sum b=$k1000
node $p2 = Mul i64x1 a=$col_cnt b=$a100
node $p3 = Mul i64x1 a=$col_bytes b=$k10
node $v1 = Add i64x1 a=$p1 b=$p2
node $v2 = Add i64x1 a=$v1 b=$p3
node $v3 = Add i64x1 a=$v2 b=$blob_ok
node $rc_sum1 = Add i64x1 a=$rc_open b=$rc_cr_p
node $rc_sum2 = Add i64x1 a=$rc_sum1 b=$rc_cr_s
node $rc_sum3 = Add i64x1 a=$rc_sum2 b=$rc_cr_f
node $rc_sum4 = Add i64x1 a=$rc_sum3 b=$r_ins1
node $rc_sum5 = Add i64x1 a=$rc_sum4 b=$r_ins2
node $rc_sum6 = Add i64x1 a=$rc_sum5 b=$r_ins3
node $rc_sum7 = Add i64x1 a=$rc_sum6 b=$rc_sum_p
node $rc_sum8 = Add i64x1 a=$rc_sum7 b=$rc_sum_s
node $rc_sum9 = Add i64x1 a=$rc_sum8 b=$rc_sum_f
node $rc_sum10 = Add i64x1 a=$rc_sum9 b=$rc_lbl_p
node $rc_sum11 = Add i64x1 a=$rc_sum10 b=$rc_lbl_s
node $rc_sum12 = Add i64x1 a=$rc_sum11 b=$rc_lbl_f
node $rc_sum13 = Add i64x1 a=$rc_sum12 b=$rc_close
node $rc_hi = Mul i64x1 a=$rc_sum13 b=$k10000000
node $final = Add i64x1 a=$rc_hi b=$v3
node $ret = Return i64x1 a=$final b=0
node $end = End i64x1 a=0 b=0
output $main
"#
    );
    let mod_b = assemble_rls(&mod_b_rls).map_err(|e| format!("assemble mod_b: {e}"))?;

    // Link Module A + Module B into a single verified multi-module program.
    let link_report = link_modules(&[mod_a, mod_b], &LinkOptions::default())
        .map_err(|e| format!("link sqlite3 modules: {e}"))?;
    let linked = link_report.program;
    verify_program(&linked).map_err(|e| format!("verify linked sqlite3 program: {e}"))?;
    let linked_meta = linked
        .decode_ffi_meta()
        .map_err(|e| format!("decode linked ffi_meta: {e}"))?;
    assert_eq!(linked_meta.libs, vec!["libsqlite3.so.0"]);
    assert_eq!(
        linked_meta.imports.len(),
        10,
        "10 unique libsqlite3.so.0 imports must be deduplicated across modules"
    );

    // Expected checksum:
    //   rc_sum:
    //     rc_open=0, rc_cr_p=0, rc_cr_s=101 (SQLITE_DONE), rc_cr_f=0,
    //     r_ins1=101, r_ins2=101, r_ins3=101,
    //     rc_sum_p=0, rc_sum_s=100 (SQLITE_ROW), rc_sum_f=0,
    //     rc_lbl_p=0, rc_lbl_s=100 (SQLITE_ROW), rc_lbl_f=0,
    //     rc_close=0
    //     => rc_sum13 = 101*4 + 100*2 = 604
    //   v3 = 1000*1000 + 3*100 + 7*10 + 1 = 1_000_371
    //   final = 604 * 10_000_000 + 1_000_371 = 6_041_000_371
    let expected_result = 6_041_000_371u64;

    // 1. In-memory (`:memory:`) SQLite session across Tier 0 == ELF64 AOT.
    let (mem_bits, _) = run_tier0_and_aot_scalar(&linked, "ac3_sqlite_mem", b":memory:\0")?;
    assert_eq!(mem_bits, expected_result);

    // 2. Temp-file SQLite session across Tier 0 == ELF64 AOT (using separate temp DB files so both
    //    Tier 0 and AOT execute CREATE TABLE + INSERT + SELECT cleanly on real on-disk SQLite files).
    let db_t0 = TempFileGuard::new("sqlite_t0", "db");
    let db_aot = TempFileGuard::new("sqlite_aot", "db");
    let mut path_t0 = db_t0.0.to_string_lossy().into_owned().into_bytes();
    path_t0.push(0);
    let mut path_aot = db_aot.0.to_string_lossy().into_owned().into_bytes();
    path_aot.push(0);

    let t0_file = execute_tier0_with_io(
        &linked,
        &[],
        &Tier0IoEnv {
            args: &[],
            stdin: &path_t0,
            cwd: None,
        },
    )
    .map_err(|e| format!("ac3_sqlite_file Tier 0 failed: {e}"))?;
    assert_eq!(t0_file.exit_code, 0);
    let t0_file_bits = scalar_bits(&t0_file.report.ok_or("missing Tier 0 report")?.output)?;
    assert_eq!(t0_file_bits, expected_result);
    assert!(
        fs::metadata(&db_t0.0).map_or(0, |m| m.len()) >= 4096,
        "Tier 0 SQLite session must persist a real SQLite database file on disk"
    );

    let exe = TempFileGuard::new("ac3_sqlite_file", "elf");
    compile_rl_to_executable(&linked, &exe.0)
        .map_err(|e| format!("ac3_sqlite_file AOT compile failed: {e}"))?;
    let aot_io = run_compiled_executable_with_io(&exe.0, &[], &path_aot, None)
        .map_err(|e| format!("ac3_sqlite_file AOT exec failed: {e}"))?;
    assert_eq!(aot_io.exit_code, 0);
    assert_eq!(
        aot_io.stdout.as_slice(),
        expected_result.to_le_bytes().as_slice(),
        "Temp-file SQLite session stdout must match Tier 0 byte-for-byte"
    );
    assert!(
        fs::metadata(&db_aot.0).map_or(0, |m| m.len()) >= 4096,
        "AOT SQLite session must persist a real SQLite database file on disk"
    );

    Ok(())
}
