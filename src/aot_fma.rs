//! `x86_64` FMA emission with a CPU check and a software path.
//!
//! `Opcode::Fma` is a single-rounding operation, so it cannot be lowered to
//! `mul` + `add` on CPUs without FMA3. Profiles that guarantee FMA3 get the bare
//! `vfmadd*` instruction. Every other profile gets, at each FMA site:
//!
//! ```text
//!   test [gate], USABLE ; jz stub
//!   vfmadd*
//! back:
//! ```
//!
//! and, after the program's code ([`finish`]):
//!
//! ```text
//! stub:  test [gate], PROBED ; jnz soft
//!        call probe                      ; CPUID / XGETBV -> [gate]
//!        test [gate], USABLE ; jnz native
//! soft:  operands to the stack; call kernel once per lane; jmp back
//! probe: shared
//! kernel: shared integer FMA (`aot_fma_x86_64.s`)
//! ```
//!
//! The gate is the cached feature word in the `r15` context for structured
//! programs, and a zero-initialized stack slot for flat columnar programs.
//! Both paths clobber RFLAGS only; the software path preserves every GPR.

use std::cell::{Cell, RefCell};

use crate::aot::{patch_rel32, AotError};

/// Gate bit: the CPU features have been probed.
pub(crate) const PROBED: u8 = 0x1;
/// Gate bit: FMA3 is present and the OS saves YMM state.
pub(crate) const USABLE: u8 = 0x4;
/// `rbp`-relative gate slot of the flat columnar frame (between the `Abs` mask
/// and the first node slot).
pub(crate) const FRAME_GATE_DISP: i32 = -80;

/// Where the running program finds out whether it may execute `vfmadd*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FmaGate {
    /// The target CPU profile guarantees FMA3.
    Native,
    /// `[r15 + SC_CPU_FEATURES_OFF]`.
    Context,
    /// `[rbp + FRAME_GATE_DISP]`.
    Frame,
}

/// One FMA operand, in `x * y + z` order.
#[derive(Debug, Clone, Copy)]
pub(crate) enum FmaSrc {
    /// XMM / YMM register number.
    Reg(u8),
    /// `[rbp + disp]`.
    Rbp(i32),
    /// The qword on top of the stack (scalar only).
    StackTop,
}

thread_local! {
    static GATE: Cell<FmaGate> = const { Cell::new(FmaGate::Context) };
    static FORCE_SOFTWARE: Cell<bool> = const { Cell::new(false) };
    static SITES: RefCell<Vec<Site>> = const { RefCell::new(Vec::new()) };
}

/// A checked FMA site waiting for its out-of-line stub.
#[derive(Debug, Clone, Copy)]
struct Site {
    /// Offset of the `jz rel32` field in the buffer the site was emitted into.
    jz_field: usize,
    native_len: usize,
    gate: FmaGate,
    dst: u8,
    srcs: [FmaSrc; 3],
    lanes: u8,
}

/// Restores the enclosing pass' gate and pending sites when dropped.
pub(crate) struct FmaGateGuard {
    gate: FmaGate,
    sites: Vec<Site>,
}

impl FmaGateGuard {
    /// Selects the gate for one code generation pass. `static_fma` is the target
    /// profile's guarantee; `checked` is the gate to use without it. The pass
    /// must call [`finish`] on its code buffer.
    pub(crate) fn enter(static_fma: bool, checked: FmaGate) -> Self {
        let gate = if static_fma && !force_software() {
            FmaGate::Native
        } else {
            checked
        };
        Self {
            gate: GATE.with(|g| g.replace(gate)),
            sites: SITES.with(RefCell::take),
        }
    }
}

impl Drop for FmaGateGuard {
    fn drop(&mut self) {
        GATE.with(|g| g.set(self.gate));
        SITES.with(|s| s.replace(std::mem::take(&mut self.sites)));
    }
}

/// Number of pending sites; pass it to [`relocate`] after appending a buffer.
pub(crate) fn mark() -> usize {
    SITES.with(|s| s.borrow().len())
}

/// Moves the sites recorded since `mark` by `base` bytes, for code emitted into a
/// temporary buffer that was appended at `base`.
pub(crate) fn relocate(mark: usize, base: usize) {
    SITES.with(|s| {
        for site in s.borrow_mut().iter_mut().skip(mark) {
            site.jz_field = site.jz_field.saturating_add(base);
        }
    });
}

/// Test hook: makes programs compiled on this thread take the software path even
/// on CPUs with FMA3.
#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn test_force_software_fma(on: bool) {
    FORCE_SOFTWARE.with(|f| f.set(on));
}

pub(crate) fn force_software() -> bool {
    FORCE_SOFTWARE.with(Cell::get)
}

/// Whether the current pass guards its FMA sites with a CPU check.
pub(crate) fn checks_cpu() -> bool {
    GATE.with(Cell::get) != FmaGate::Native
}

/// Flat columnar prologue: zeroes the frame gate so the first runtime check
/// probes the CPU. Emits nothing when neither the FMA gate nor the columnar
/// AVX/AVX2 gate requires a runtime check.
pub(crate) fn emit_frame_gate_init(code: &mut Vec<u8>, force_init: bool) {
    if force_init || GATE.with(Cell::get) == FmaGate::Frame {
        code.extend_from_slice(&[0x48, 0xC7, 0x85]); // mov qword [rbp + disp32], 0
        code.extend_from_slice(&FRAME_GATE_DISP.to_le_bytes());
        code.extend_from_slice(&[0; 4]);
    }
}

/// Emits one scalar (`lanes == 1`) or packed (`lanes == 4`) FMA: `dst = x * y + z`.
/// `native` is the already encoded `vfmadd*` instruction.
pub(crate) fn emit_fma(code: &mut Vec<u8>, dst: u8, srcs: [FmaSrc; 3], lanes: u8, native: &[u8]) {
    let gate = GATE.with(Cell::get);
    if gate != FmaGate::Native {
        emit_test_gate(code, gate, USABLE);
        code.extend_from_slice(&[0x0F, 0x84]); // jz stub
        let site = Site {
            jz_field: code.len(),
            native_len: native.len(),
            gate,
            dst,
            srcs,
            lanes,
        };
        code.extend_from_slice(&[0; 4]);
        SITES.with(|s| s.borrow_mut().push(site));
    }
    code.extend_from_slice(native);
}

/// Emits the out-of-line stubs, the shared probes and the shared kernel after the
/// program's code, and links every pending site to them.
pub(crate) fn finish(code: &mut Vec<u8>) -> Result<(), AotError> {
    let sites = SITES.with(RefCell::take);
    if sites.is_empty() {
        return Ok(());
    }
    let mut probe_calls = Vec::with_capacity(sites.len());
    let mut kernel_calls = Vec::with_capacity(sites.len());
    for site in &sites {
        let field = site.jz_field;
        let unpatched = field
            .checked_sub(2)
            .and_then(|start| code.get(start..field + 4));
        if unpatched != Some(&[0x0F, 0x84, 0, 0, 0, 0]) {
            return Err(AotError::UnsupportedGraph("lost FMA check site"));
        }
        let native = field + 4;
        let stub = code.len();
        patch_rel32(code, field, stub)?;

        emit_test_gate(code, site.gate, PROBED);
        code.extend_from_slice(&[0x0F, 0x85]); // jnz soft
        let soft_field = emit_rel32(code);
        emit_lea_rsp(code, -STACK_SKIP);
        code.push(0xE8); // call probe
        probe_calls.push((emit_rel32(code), site.gate));
        emit_lea_rsp(code, STACK_SKIP);
        emit_test_gate(code, site.gate, USABLE);
        code.extend_from_slice(&[0x0F, 0x85]); // jnz native
        let native_field = emit_rel32(code);
        patch_rel32(code, native_field, native)?;

        let soft = code.len();
        patch_rel32(code, soft_field, soft)?;
        kernel_calls.push(emit_software(code, site)?);
        code.push(0xE9); // jmp back
        let back_field = emit_rel32(code);
        patch_rel32(code, back_field, native + site.native_len)?;
    }

    for gate in [FmaGate::Context, FmaGate::Frame] {
        if probe_calls.iter().any(|&(_, g)| g == gate) {
            let probe = code.len();
            emit_probe(code, gate);
            for &(field, _) in probe_calls.iter().filter(|&&(_, g)| g == gate) {
                patch_rel32(code, field, probe)?;
            }
        }
    }
    let kernel = code.len();
    code.extend_from_slice(&SOFT_FMA_KERNEL);
    code.push(0xC3); // ret
    for field in kernel_calls {
        patch_rel32(code, field, kernel)?;
    }
    Ok(())
}

/// Fails if the current pass is about to return code with sites that [`finish`]
/// has not linked: their `jz` would fall through into `vfmadd*`.
pub(crate) fn ensure_linked() -> Result<(), AotError> {
    if mark() == 0 {
        Ok(())
    } else {
        Err(AotError::UnsupportedGraph("unlinked FMA check site"))
    }
}

/// Appends an empty rel32 field and returns its offset.
fn emit_rel32(code: &mut Vec<u8>) -> usize {
    let field = code.len();
    code.extend_from_slice(&[0; 4]);
    field
}

/// `test byte [gate], mask`, always 8 bytes.
fn emit_test_gate(code: &mut Vec<u8>, gate: FmaGate, mask: u8) {
    if gate == FmaGate::Frame {
        code.push(0x90); // nop: same length as the REX form
        code.extend_from_slice(&[0xF6, 0x85]); // test byte [rbp + disp32], imm8
        code.extend_from_slice(&FRAME_GATE_DISP.to_le_bytes());
    } else {
        code.extend_from_slice(&[0x41, 0xF6, 0x87]); // test byte [r15 + disp32], imm8
        code.extend_from_slice(&crate::aot::SC_CPU_FEATURES_OFF.to_le_bytes());
    }
    code.push(mask);
}

/// Stack skipped before pushing, so data below `rsp` is never overwritten.
const STACK_SKIP: i32 = 256;

fn emit_lea_rsp(code: &mut Vec<u8>, delta: i32) {
    code.extend_from_slice(&[0x48, 0x8D, 0xA4, 0x24]); // lea rsp, [rsp + disp32]
    code.extend_from_slice(&delta.to_le_bytes());
}

/// Subroutine: runs the CPU probe and stores the feature word in the gate slot.
fn emit_probe(code: &mut Vec<u8>, gate: FmaGate) {
    code.extend_from_slice(&[0x50, 0x53, 0x51, 0x52, 0x41, 0x53]); // push rax, rbx, rcx, rdx, r11
    crate::aot::emit_x86_64_cpu_feature_mask(code);
    if gate == FmaGate::Frame {
        code.extend_from_slice(&[0x4C, 0x89, 0x9D]); // mov [rbp + disp32], r11
        code.extend_from_slice(&FRAME_GATE_DISP.to_le_bytes());
    } else {
        code.extend_from_slice(&[0x4D, 0x89, 0x9F]); // mov [r15 + disp32], r11
        code.extend_from_slice(&crate::aot::SC_CPU_FEATURES_OFF.to_le_bytes());
    }
    code.extend_from_slice(&[0x41, 0x5B, 0x5A, 0x59, 0x5B, 0x58]); // pop r11, rdx, rcx, rbx, rax
    code.push(0xC3); // ret
}

/// Operand copies: `x`, `y`, `z` (32 bytes each), then the lane byte offset.
const AREA_BYTES: i32 = 112;
const LANE_SLOT: u8 = 96;
/// `push` of the 12 registers the kernel or this wrapper clobbers.
const SAVED_BYTES: i32 = 96;

/// `movsd` / `vmovupd` between a vector register and `[rsp + disp8]`.
fn emit_vec_rsp(code: &mut Vec<u8>, store: bool, reg: u8, disp: u8, lanes: u8) {
    let opcode = if store { 0x11 } else { 0x10 };
    if lanes == 1 {
        code.push(0xF2);
        if reg >= 8 {
            code.push(0x44); // REX.R
        }
        code.push(0x0F);
    } else {
        let r_inv = if reg < 8 { 0x80 } else { 0x00 };
        code.extend_from_slice(&[0xC4, r_inv | 0x61, 0x7D]); // VEX.256.66.0F
    }
    code.extend_from_slice(&[opcode, 0x44 | ((reg & 7) << 3), 0x24, disp]);
}

/// `mov rax, [rsp + disp32]` / `mov rax, [rbp + disp32]` then `mov [rsp + slot], rax`.
fn emit_copy_qword(code: &mut Vec<u8>, from_rbp: bool, disp: i32, slot: u8) {
    if from_rbp {
        code.extend_from_slice(&[0x48, 0x8B, 0x85]);
    } else {
        code.extend_from_slice(&[0x48, 0x8B, 0x84, 0x24]);
    }
    code.extend_from_slice(&disp.to_le_bytes());
    code.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, slot]);
}

/// Computes one site in software. Returns the offset of the kernel `call` field.
fn emit_software(code: &mut Vec<u8>, site: &Site) -> Result<usize, AotError> {
    let Site {
        dst, srcs, lanes, ..
    } = *site;
    emit_lea_rsp(code, -STACK_SKIP);
    // push rax, rbx, rcx, rdx, rsi, rdi, r8, r9, r10, r11, r12, r13
    code.extend_from_slice(&[0x50, 0x53, 0x51, 0x52, 0x56, 0x57]);
    code.extend_from_slice(&[0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53]);
    code.extend_from_slice(&[0x41, 0x54, 0x41, 0x55]);
    emit_lea_rsp(code, -AREA_BYTES);

    for (src, base) in srcs.into_iter().zip([0u8, 32, 64]) {
        match src {
            FmaSrc::Reg(reg) => emit_vec_rsp(code, true, reg, base, lanes),
            FmaSrc::Rbp(disp) => {
                for lane in 0..lanes {
                    let offset = lane * 8;
                    emit_copy_qword(code, true, disp + i32::from(offset), base + offset);
                }
            }
            FmaSrc::StackTop => {
                emit_copy_qword(code, false, AREA_BYTES + SAVED_BYTES + STACK_SKIP, base);
            }
        }
    }

    // mov qword [rsp + LANE_SLOT], 0
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, LANE_SLOT, 0, 0, 0, 0]);
    let loop_start = code.len();
    code.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, LANE_SLOT]); // mov rcx, [lane]
    code.extend_from_slice(&[0x48, 0x8B, 0x3C, 0x0C]); // mov rdi, [rsp + rcx]
    code.extend_from_slice(&[0x48, 0x8B, 0x74, 0x0C, 32]); // mov rsi, [rsp + rcx + 32]
    code.extend_from_slice(&[0x48, 0x8B, 0x54, 0x0C, 64]); // mov rdx, [rsp + rcx + 64]
    code.push(0xE8); // call kernel (uses no stack)
    let kernel_field = emit_rel32(code);
    code.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, LANE_SLOT]); // mov rcx, [lane]
    code.extend_from_slice(&[0x48, 0x89, 0x04, 0x0C]); // mov [rsp + rcx], rax
    code.extend_from_slice(&[0x48, 0x83, 0x44, 0x24, LANE_SLOT, 8]); // add qword [lane], 8
    code.extend_from_slice(&[0x48, 0x83, 0x7C, 0x24, LANE_SLOT, lanes * 8]); // cmp qword [lane], end
    code.extend_from_slice(&[0x0F, 0x82]); // jb loop_start
    let back_field = emit_rel32(code);
    patch_rel32(code, back_field, loop_start)?;

    emit_vec_rsp(code, false, dst, 0, lanes);
    emit_lea_rsp(code, AREA_BYTES);
    // pop r13, r12, r11, r10, r9, r8, rdi, rsi, rdx, rcx, rbx, rax
    code.extend_from_slice(&[0x41, 0x5D, 0x41, 0x5C]);
    code.extend_from_slice(&[0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58]);
    code.extend_from_slice(&[0x5F, 0x5E, 0x5A, 0x59, 0x5B, 0x58]);
    emit_lea_rsp(code, STACK_SKIP);
    Ok(kernel_field)
}

/// Machine code of `aot_fma_x86_64.s`.
pub(crate) const SOFT_FMA_KERNEL: [u8; 814] = [
    0x49, 0x89, 0xD0, 0x49, 0xBB, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xF0, 0x7F, 0x48, 0x89, 0xF8,
    0x4C, 0x21, 0xD8, 0x4C, 0x39, 0xD8, 0x0F, 0x84, 0x81, 0x02, 0x00, 0x00, 0x48, 0x89, 0xF0, 0x4C,
    0x21, 0xD8, 0x4C, 0x39, 0xD8, 0x0F, 0x84, 0x72, 0x02, 0x00, 0x00, 0x4C, 0x89, 0xC0, 0x4C, 0x21,
    0xD8, 0x4C, 0x39, 0xD8, 0x0F, 0x84, 0x63, 0x02, 0x00, 0x00, 0x49, 0x89, 0xF9, 0x49, 0x31, 0xF1,
    0x49, 0xC1, 0xE9, 0x3F, 0x48, 0x89, 0xF8, 0x48, 0x01, 0xC0, 0x0F, 0x84, 0x2E, 0x02, 0x00, 0x00,
    0x48, 0x89, 0xF0, 0x48, 0x01, 0xC0, 0x0F, 0x84, 0x22, 0x02, 0x00, 0x00, 0x49, 0xBA, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x00, 0x48, 0x89, 0xF9, 0x48, 0xC1, 0xE9, 0x34, 0x81, 0xE1, 0xFF,
    0x07, 0x00, 0x00, 0x48, 0x89, 0xFB, 0x4C, 0x21, 0xD3, 0x85, 0xC9, 0x74, 0x07, 0x48, 0x0F, 0xBA,
    0xEB, 0x34, 0xEB, 0x05, 0xB9, 0x01, 0x00, 0x00, 0x00, 0x41, 0x89, 0xCC, 0x48, 0x89, 0xF1, 0x48,
    0xC1, 0xE9, 0x34, 0x81, 0xE1, 0xFF, 0x07, 0x00, 0x00, 0x48, 0x89, 0xF0, 0x4C, 0x21, 0xD0, 0x85,
    0xC9, 0x74, 0x07, 0x48, 0x0F, 0xBA, 0xE8, 0x34, 0xEB, 0x05, 0xB9, 0x01, 0x00, 0x00, 0x00, 0x45,
    0x8D, 0xA4, 0x0C, 0x9A, 0xF7, 0xFF, 0xFF, 0x48, 0xF7, 0xE3, 0x48, 0x85, 0xD2, 0x74, 0x09, 0x48,
    0x0F, 0xBD, 0xCA, 0x83, 0xC1, 0x40, 0xEB, 0x04, 0x48, 0x0F, 0xBD, 0xC8, 0xF7, 0xD9, 0x83, 0xC1,
    0x7D, 0x41, 0x29, 0xCC, 0x83, 0xF9, 0x40, 0x72, 0x0D, 0x48, 0x89, 0xC2, 0x31, 0xC0, 0x83, 0xE9,
    0x40, 0x48, 0xD3, 0xE2, 0xEB, 0x07, 0x48, 0x0F, 0xA5, 0xC2, 0x48, 0xD3, 0xE0, 0x49, 0x89, 0xD3,
    0x49, 0x89, 0xC2, 0x4C, 0x89, 0xC0, 0x48, 0x01, 0xC0, 0x0F, 0x84, 0xD1, 0x00, 0x00, 0x00, 0x4C,
    0x89, 0xC1, 0x48, 0xC1, 0xE9, 0x34, 0x81, 0xE1, 0xFF, 0x07, 0x00, 0x00, 0x48, 0xB8, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x00, 0x4C, 0x21, 0xC0, 0x85, 0xC9, 0x74, 0x07, 0x48, 0x0F, 0xBA,
    0xE8, 0x34, 0xEB, 0x05, 0xB9, 0x01, 0x00, 0x00, 0x00, 0x44, 0x8D, 0xA9, 0xCD, 0xFB, 0xFF, 0xFF,
    0x48, 0x0F, 0xBD, 0xC8, 0xF7, 0xD9, 0x83, 0xC1, 0x7D, 0x41, 0x29, 0xCD, 0x83, 0xE9, 0x40, 0x48,
    0xD3, 0xE0, 0x48, 0x89, 0xC2, 0x31, 0xC0, 0x49, 0xC1, 0xE8, 0x3F, 0x45, 0x39, 0xE5, 0x7F, 0x0E,
    0x7C, 0x17, 0x4C, 0x39, 0xDA, 0x77, 0x07, 0x72, 0x10, 0x4C, 0x39, 0xD0, 0x76, 0x0B, 0x4C, 0x87,
    0xDA, 0x49, 0x92, 0x45, 0x87, 0xE5, 0x4D, 0x87, 0xC8, 0x44, 0x89, 0xE1, 0x44, 0x29, 0xE9, 0x74,
    0x40, 0x81, 0xF9, 0x80, 0x00, 0x00, 0x00, 0x72, 0x09, 0xB8, 0x01, 0x00, 0x00, 0x00, 0x31, 0xD2,
    0xEB, 0x2F, 0x31, 0xF6, 0x83, 0xF9, 0x40, 0x72, 0x0D, 0x48, 0x89, 0xC6, 0x48, 0x89, 0xD0, 0x31,
    0xD2, 0x83, 0xE9, 0x40, 0x74, 0x12, 0x48, 0x89, 0xC7, 0x48, 0x0F, 0xAD, 0xD0, 0x48, 0xD3, 0xEA,
    0xF7, 0xD9, 0x48, 0xD3, 0xE7, 0x48, 0x09, 0xFE, 0x48, 0x85, 0xF6, 0x74, 0x04, 0x48, 0x83, 0xC8,
    0x01, 0x4D, 0x39, 0xC8, 0x75, 0x08, 0x49, 0x01, 0xC2, 0x49, 0x11, 0xD3, 0xEB, 0x12, 0x49, 0x29,
    0xC2, 0x49, 0x19, 0xD3, 0x4C, 0x89, 0xD0, 0x4C, 0x09, 0xD8, 0x0F, 0x84, 0x5E, 0x01, 0x00, 0x00,
    0x4D, 0x85, 0xDB, 0x74, 0x09, 0x49, 0x0F, 0xBD, 0xCB, 0x83, 0xC1, 0x40, 0xEB, 0x04, 0x49, 0x0F,
    0xBD, 0xCA, 0x41, 0x8D, 0x9C, 0x0C, 0xFE, 0x03, 0x00, 0x00, 0x85, 0xDB, 0x78, 0x05, 0x83, 0xE9,
    0x34, 0xEB, 0x0A, 0x31, 0xDB, 0xB9, 0xCE, 0xFB, 0xFF, 0xFF, 0x44, 0x29, 0xE1, 0x85, 0xC9, 0x7F,
    0x0A, 0xF7, 0xD9, 0x4C, 0x89, 0xD0, 0x48, 0xD3, 0xE0, 0xEB, 0x4E, 0x31, 0xC0, 0x83, 0xF9, 0x7F,
    0x7F, 0x47, 0xFF, 0xC9, 0x31, 0xF6, 0x83, 0xF9, 0x40, 0x72, 0x0C, 0x4C, 0x89, 0xD6, 0x4D, 0x89,
    0xDA, 0x45, 0x31, 0xDB, 0x83, 0xE9, 0x40, 0x4C, 0x89, 0xD7, 0x4D, 0x0F, 0xAD, 0xDA, 0x48, 0xC7,
    0xC2, 0xFF, 0xFF, 0xFF, 0xFF, 0x48, 0xD3, 0xE2, 0x48, 0xF7, 0xD2, 0x48, 0x21, 0xD7, 0x48, 0x09,
    0xFE, 0x4C, 0x89, 0xD0, 0x48, 0xD1, 0xE8, 0x41, 0xF6, 0xC2, 0x01, 0x74, 0x0C, 0x48, 0x85, 0xF6,
    0x75, 0x04, 0xA8, 0x01, 0x74, 0x03, 0x48, 0xFF, 0xC0, 0x48, 0xC1, 0xE3, 0x34, 0x48, 0x01, 0xD8,
    0x48, 0xBA, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xF0, 0x7F, 0x48, 0x39, 0xD0, 0x72, 0x03, 0x48,
    0x89, 0xD0, 0x49, 0xC1, 0xE1, 0x3F, 0x4C, 0x09, 0xC8, 0xE9, 0xB0, 0x00, 0x00, 0x00, 0x4C, 0x89,
    0xC0, 0x48, 0x01, 0xC0, 0x75, 0x0F, 0x4C, 0x89, 0xC8, 0x48, 0xC1, 0xE0, 0x3F, 0x4C, 0x21, 0xC0,
    0xE9, 0x99, 0x00, 0x00, 0x00, 0x4C, 0x89, 0xC0, 0xE9, 0x91, 0x00, 0x00, 0x00, 0x49, 0xBA, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0xE0, 0xFF, 0x48, 0x89, 0xF8, 0x48, 0x01, 0xC0, 0x4C, 0x39, 0xD0,
    0x48, 0x89, 0xF8, 0x77, 0x74, 0x48, 0x89, 0xF0, 0x48, 0x01, 0xC0, 0x4C, 0x39, 0xD0, 0x48, 0x89,
    0xF0, 0x77, 0x66, 0x4C, 0x89, 0xC0, 0x48, 0x01, 0xC0, 0x4C, 0x39, 0xD0, 0x4C, 0x89, 0xC0, 0x77,
    0x58, 0x48, 0x89, 0xF8, 0x48, 0x01, 0xC0, 0x4C, 0x39, 0xD0, 0x74, 0x10, 0x48, 0x89, 0xF0, 0x48,
    0x01, 0xC0, 0x4C, 0x39, 0xD0, 0x74, 0x05, 0x4C, 0x89, 0xC0, 0xEB, 0x42, 0x48, 0x89, 0xF8, 0x48,
    0x01, 0xC0, 0x74, 0x29, 0x48, 0x89, 0xF0, 0x48, 0x01, 0xC0, 0x74, 0x21, 0x48, 0x89, 0xF8, 0x48,
    0x31, 0xF0, 0x48, 0xC1, 0xE8, 0x3F, 0x48, 0xC1, 0xE0, 0x3F, 0x4C, 0x09, 0xD8, 0x4C, 0x89, 0xC2,
    0x48, 0x01, 0xD2, 0x4C, 0x39, 0xD2, 0x75, 0x16, 0x4C, 0x39, 0xC0, 0x74, 0x11, 0x48, 0xB8, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0xF8, 0xFF, 0xEB, 0x05, 0x48, 0x0F, 0xBA, 0xE8, 0x33,
];

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
mod tests {
    use super::SOFT_FMA_KERNEL;
    use std::process::Command;

    /// The embedded bytes must be what GNU `as` produces from the checked-in source.
    #[test]
    fn kernel_bytes_match_assembly_source() -> Result<(), Box<dyn std::error::Error>> {
        let dir = std::env::temp_dir().join(format!("rul-softfma-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let obj = dir.join("k.o");
        let bin = dir.join("k.bin");
        let src = concat!(env!("CARGO_MANIFEST_DIR"), "/src/aot_fma_x86_64.s");
        let assembled = Command::new("as")
            .arg("--64")
            .arg("-o")
            .arg(&obj)
            .arg(src)
            .status();
        let Ok(status) = assembled else {
            std::fs::remove_dir_all(&dir)?;
            return Ok(()); // no GNU binutils on this machine
        };
        assert!(status.success(), "as failed on {src}");
        let status = Command::new("objcopy")
            .args(["-O", "binary", "-j", ".text"])
            .arg(&obj)
            .arg(&bin)
            .status()?;
        assert!(status.success(), "objcopy failed");
        let bytes = std::fs::read(&bin)?;
        std::fs::remove_dir_all(&dir)?;
        assert_eq!(bytes, SOFT_FMA_KERNEL);
        Ok(())
    }
}
