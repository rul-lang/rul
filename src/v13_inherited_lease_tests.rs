//! Issue #124: a slot a function declares `pre=leased, post=leased` is its caller's read lease.
//! The function may end and retake the lease, but neither it nor a callee may write the slot.

use crate::engine::{execute_tier0_interpreter, RuntimeValue};
use crate::linker::{link_modules, LinkError, LinkOptions};
use crate::transpiler::assemble_rul;
use crate::verifier::{
    verify_module, verify_program, verify_shared_library, VerifyDiagnostic, VerifyErrorKind,
};

const CAPS: &str = "cap STDIO|FS_READ|NET|TASK|DIVERGE|FFI\n";
const REJECTED: &str = "cannot write a slot declared pre=leased, post=leased";

const END_LEASE: &str = "node $end = RegionEndLease u8x1 a=0 b=0";
const LEASE: &str = "node $again = RegionLease u8x1 a=0 b=0";
const STORE: &str = "node $st = RegionStore u8x1 a=0 b=$z c=$byte";
const LOAD: &str = "node $ld = RegionLoad u8x1 a=0 b=$z";
const OWNED: &str = "pre=owned post=owned";
const LEASED: &str = "pre=leased post=leased";

/// One function: the typestate it declares on slot 0 and on slot 1, and its body.
struct F {
    slot0: &'static str,
    slot1: Option<&'static str>,
    body: String,
}

fn f(slot0: &'static str, body: impl Into<String>) -> F {
    F {
        slot0,
        slot1: None,
        body: body.into(),
    }
}

fn call(id: usize) -> String {
    format!("node $c = Call i64x1 a={id} b=none c=none")
}

/// Ends the inherited lease, runs `op`, and retakes the lease.
fn end_around(op: &str) -> String {
    format!("{END_LEASE}\n{op}\n{LEASE}")
}

/// Appends `_{id}` to every `$label` in `body`, since node labels are program-global.
fn suffix_labels(body: &str, id: usize) -> String {
    let mut out = String::with_capacity(body.len());
    let mut in_label = false;
    for c in body.chars().chain(['\n']) {
        if in_label && !(c.is_ascii_alphanumeric() || c == '_') {
            out.push_str(&format!("_{id}"));
            in_label = false;
        }
        in_label |= c == '$';
        out.push(c);
    }
    out
}

/// Assembles `funcs` as func ids `0..n` over region slots 0 and 1 of element type `elem`, then
/// an entry function that touches no region (an entry may not start with a leased slot).
fn functions(caps: &str, elem: &str, header: &str, funcs: &[F]) -> String {
    let mut src = format!(
        "{caps}{header}\
         proof 1 rule=region_decl target=0 lo=0 hi=64 witness={elem}:plain\n\
         proof 2 rule=region_decl target=1 lo=0 hi=64 witness={elem}:plain\n\
         proof 3 rule=loop_bound target=0 lo=0 hi=4 witness=0\n\
         proof 4 rule=chan_decl target=0 lo=4 hi=64 witness=1281\n"
    );
    let main_id = funcs.len();
    for id in 0..=main_id {
        src.push_str(&format!(
            "proof {} rule=func_sig target={id} lo=0 hi=0 witness=i64\n",
            id + 5
        ));
    }
    for (id, func) in funcs.iter().enumerate() {
        src.push_str(&format!(
            "proof func_region_effect func={id} slot=0 {}\n",
            func.slot0
        ));
        if let Some(slot1) = func.slot1 {
            src.push_str(&format!(
                "proof func_region_effect func={id} slot=1 {slot1}\n"
            ));
        }
    }
    src.push_str(&format!(
        "proof func_region_effect func={main_id} slot=none\n"
    ));
    for (id, func) in funcs.iter().enumerate() {
        let body = format!(
            "node $z = ConstI64 i64x1 const_i64=0\nnode $one = ConstI64 i64x1 const_i64=1\n\
             node $byte = Cast u8x1 a=$one\n{}\nnode $ret = Return i64x1 a=$one b=0",
            func.body
        );
        src.push_str(&format!("node $f{id} = Func i64x1 a={id} b=0\n"));
        src.push_str(&suffix_labels(&body, id));
        src.push_str(&format!("node $fe{id} = End i64x1 a=0 b=0\n"));
    }
    src.push_str(&format!(
        "node $main = Func i64x1 a={main_id} b=0\n\
         node $mz = ConstI64 i64x1 const_i64=0\n\
         node $mr = Return i64x1 a=$mz b=0\n\
         node $me = End i64x1 a=0 b=0\n\
         output $main\n"
    ));
    src
}

fn program(funcs: &[F]) -> String {
    functions(CAPS, "u8", "", funcs)
}

fn verify(src: &str) -> Result<Result<(), VerifyDiagnostic>, String> {
    let prog = assemble_rul(src).map_err(|e| format!("assemble: {e}\n{src}"))?;
    Ok(verify_program(&prog).map(|_| ()))
}

fn assert_accepted(label: &str, src: &str) -> Result<(), String> {
    verify(src)?.map_err(|d| format!("{label}: expected accept, got {d:?}\n{src}"))
}

/// The rejection must come from the inherited-lease rule in function `func_id`.
fn assert_inherited_write(
    label: &str,
    func_id: u16,
    result: Result<(), VerifyDiagnostic>,
) -> Result<(), String> {
    match result.map_err(|d| d.kind) {
        Err(VerifyErrorKind::InvalidRegionEffect {
            func_id: got,
            reason,
        }) if got == func_id && reason.starts_with(REJECTED) => Ok(()),
        other => Err(format!(
            "{label}: expected inherited-slot write rejection in func {func_id}, got {other:?}"
        )),
    }
}

fn assert_rejected(label: &str, func_id: u16, src: &str) -> Result<(), String> {
    assert_inherited_write(label, func_id, verify(src)?).map_err(|e| format!("{e}\n{src}"))
}

/// One operation that writes, reallocates or moves slot 0 while the function owns it.
struct WriteOp {
    name: &'static str,
    elem: &'static str,
    body: &'static str,
}

const fn op(name: &'static str, body: &'static str) -> WriteOp {
    WriteOp {
        name,
        elem: "u8",
        body,
    }
}

/// Every opcode that can write a region the function already owns. `RegionMove` and `ChanRecv`
/// destinations need an empty slot, which an inherited slot only becomes after one of these.
const WRITE_OPS: &[WriteOp] = &[
    op("RegionStore", STORE),
    op("RegionNew", "node $rn = RegionNew u8x1 a=0 b=$one"),
    op("RegionGrow", "node $rg = RegionGrow i64x1 a=0 b=$one"),
    op("RegionFree", "node $rf = RegionFree u8x1 a=0 b=0"),
    op("RegionDrop", "node $rd = RegionDrop u8x1 a=0 b=0"),
    op("RegionMove", "node $mv = RegionMove u8x1 a=0 b=1"),
    op("FfiBuf PtrMut", "node $fb = FfiBuf i64x1 a=0 b=ptr_mut c=$z d=$one"),
    op("SysArgv", "node $sy = SysArgv i64x1 a=$z b=0 c=$z d=$one"),
    op("SysRead", "node $sy = SysRead i64x1 a=$z b=0 c=$z d=$one"),
    WriteOp {
        name: "SysStat",
        elem: "i64",
        body: "node $sy = SysStat i64x1 a=$z b=none c=0 d=$z",
    },
    op("SysGetsockname", "node $sy = SysGetsockname i64x1 a=$z b=0 c=$z d=$z"),
    op("SysAccept", "node $sy = SysAccept i64x1 a=$z b=0 c=$z d=$z"),
    op(
        "SysRecvFrom buffer",
        "node $ca = CallArg i64x1 a=none b=none c=none\nnode $sy = SysRecvFrom i64x1 a=$z b=0 c=$z d=$one",
    ),
    op(
        "SysRecvFrom address",
        "node $ca = CallArg i64x1 a=0 b=$z c=$one\nnode $sy = SysRecvFrom i64x1 a=$z b=1 c=$z d=$one",
    ),
    WriteOp {
        name: "SysEpollWait",
        elem: "i64",
        body: "node $ca = CallArg i64x1 a=$one b=$z\nnode $sy = SysEpollWait i64x1 a=$z b=0 c=$z",
    },
    op("ChanSend", "node $cs = ChanSend i64x1 a=0 b=0"),
    op("ChanTrySend", "node $cs = ChanTrySend i64x1 a=0 b=0"),
];

#[test]
fn test_issue124_every_write_to_an_inherited_slot_is_rejected() -> Result<(), String> {
    let mut failures = Vec::new();
    for case in WRITE_OPS {
        // The lease nodes carry the region's element type.
        let retake =
            |op: &str| end_around(op).replace("Lease u8x1", &format!("Lease {}x1", case.elem));
        // Slot 1 is a live second buffer, except as the empty destination of RegionMove.
        let is_move = case.name == "RegionMove";
        let slot1_pre = if is_move {
            "pre=moved post=moved"
        } else {
            OWNED
        };
        let build = |funcs: &[F]| functions(CAPS, case.elem, "", funcs);
        // The snippet itself is valid where the function owns the slot (the Return path only
        // checks masks, so ops that empty slot 0 need no contract change to reach that point).
        let direct = F {
            slot0: LEASED,
            slot1: Some(slot1_pre),
            body: retake(case.body),
        };
        failures.extend(assert_rejected(case.name, 0, &build(&[direct])).err());

        let outer = F {
            slot0: LEASED,
            slot1: Some(slot1_pre),
            body: retake(&call(0)),
        };
        let post_slot0 = if ["RegionDrop", "RegionMove", "ChanSend"].contains(&case.name) {
            "pre=owned post=moved"
        } else {
            OWNED
        };
        let helper = F {
            slot0: post_slot0,
            slot1: Some(if is_move {
                "pre=moved post=owned"
            } else {
                OWNED
            }),
            body: case.body.to_owned(),
        };
        failures.extend(
            assert_rejected(
                &format!("{} via helper", case.name),
                1,
                &build(&[helper, outer]),
            )
            .err(),
        );
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("\n---\n"))
    }
}

#[test]
fn test_issue124_column_store_in_callee_rejected() -> Result<(), String> {
    // A columnar kernel cannot also lease or call, so it can only be reached as a callee.
    let kernel = f(
        OWNED,
        "node $x = RegionColumn f64x4 a=0 b=none\nnode $cst = RegionColumnStore f64x4 a=0 b=none c=$x",
    );
    let outer = f(
        LEASED,
        "node $end = RegionEndLease f64x1 a=0 b=0\nnode $c = Call i64x1 a=0 b=none c=none\nnode $again = RegionLease f64x1 a=0 b=0",
    );
    let src = functions("cap DIVERGE\n", "f64", "", &[kernel, outer]);
    assert_rejected("RegionColumnStore", 1, &src)
}

#[test]
fn test_issue124_worker_writes_its_own_region_not_the_lender_slot() -> Result<(), String> {
    // The worker allocates and writes slot 0 in its own region table; the spawner holds the
    // same slot as an inherited lease, and `main` must still read its own byte afterwards.
    let src = "\
cap TASK|DIVERGE
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 4 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof func_region_effect func=0 slot=0 pre=moved post=owned
proof func_region_effect func=1 slot=0 pre=leased post=leased
proof func_region_effect func=2 slot=0 pre=owned post=owned
node $w = Func i64x1 a=0 b=0
node $wn = ConstI64 i64x1 const_i64=8
node $wz = ConstI64 i64x1 const_i64=0
node $wv = ConstI64 i64x1 const_i64=90
node $wb = Cast u8x1 a=$wv
node $wr = RegionNew u8x1 a=0 b=$wn
node $ws = RegionStore u8x1 a=0 b=$wz c=$wb
node $wl = RegionLoad u8x1 a=0 b=$wz
node $wx = Cast i64x1 a=$wl
node $wret = Return i64x1 a=$wx b=0
node $we = End i64x1 a=0 b=0
node $h = Func i64x1 a=1 b=0
node $hz = ConstI64 i64x1 const_i64=0
node $th = TaskSpawn i64x1 a=0 b=none c=none
node $tj = TaskJoin i64x1 a=$th b=0
node $hk = ConstI64 i64x1 const_i64=1000
node $hl = RegionLoad u8x1 a=0 b=$hz
node $hx = Cast i64x1 a=$hl
node $hm = Mul i64x1 a=$hx b=$hk
node $hs = Add i64x1 a=$hm b=$tj
node $hret = Return i64x1 a=$hs b=0
node $he = End i64x1 a=0 b=0
node $main = Func i64x1 a=2 b=0
node $n = ConstI64 i64x1 const_i64=8
node $z = ConstI64 i64x1 const_i64=0
node $av = ConstI64 i64x1 const_i64=65
node $ab = Cast u8x1 a=$av
node $rn = RegionNew u8x1 a=0 b=$n
node $st = RegionStore u8x1 a=0 b=$z c=$ab
node $ml = RegionLease u8x1 a=0 b=0
node $c = Call i64x1 a=1 b=none c=none
node $mu = RegionEndLease u8x1 a=0 b=0
node $k = ConstI64 i64x1 const_i64=1000000
node $ld = RegionLoad u8x1 a=0 b=$z
node $x = Cast i64x1 a=$ld
node $m = Mul i64x1 a=$x b=$k
node $r = Add i64x1 a=$m b=$c
node $ret = Return i64x1 a=$r b=0
node $me = End i64x1 a=0 b=0
output $main
";
    let prog = assemble_rul(src).map_err(|e| format!("assemble: {e}"))?;
    verify_program(&prog).map_err(|d| format!("spawning under an inherited lease: {d:?}"))?;
    let report = execute_tier0_interpreter(&prog, &[]).map_err(|e| format!("tier0: {e}"))?;
    // main's byte after the call, the byte the spawner saw, and the worker's own byte.
    match report.output {
        RuntimeValue::TypedScalar(ts) if ts.bits == 65_065_090 => Ok(()),
        other => Err(format!("expected 65065090, got {other:?}")),
    }
}

#[test]
fn test_issue124_writes_through_callees_rejected() -> Result<(), String> {
    let writer = || f(OWNED, STORE);
    let one = [writer(), f(LEASED, end_around(&call(0)))];
    assert_rejected("one level", 1, &program(&one))?;

    let two = [writer(), f(OWNED, call(0)), f(LEASED, end_around(&call(1)))];
    assert_rejected("two levels", 2, &program(&two))?;

    let consuming = [
        f("pre=leased post=owned", format!("{END_LEASE}\n{STORE}")),
        f(LEASED, format!("{}\n{LEASE}", call(0))),
    ];
    assert_rejected("leased->owned helper", 1, &program(&consuming))?;

    let forward = [f(LEASED, end_around(&call(1))), writer()];
    assert_rejected("forward call", 0, &program(&forward))?;

    let recursive = [f(LEASED, end_around(&call(1))), f(OWNED, call(1))];
    assert_rejected("recursive callee", 0, &program(&recursive))?;

    let indirect = "node $c = CallIndirect i64x1 table=0 idx=$z b=none c=none";
    let table = |funcs: &[F]| functions(CAPS, "u8", "call_table 0 funcs=0\n", funcs);
    let verified = [writer(), f(LEASED, end_around(indirect))];
    assert_rejected("indirect", 1, &table(&verified))?;

    // Table target not yet verified at the call site.
    let forward_table = [f(LEASED, end_around(indirect)), writer()];
    let src = functions(CAPS, "u8", "call_table 0 funcs=1\n", &forward_table);
    assert_rejected("forward indirect", 0, &src)?;

    let no_diverge = [writer(), f(LEASED, end_around(&call(0)))];
    let src = functions("cap NONE\n", "u8", "", &no_diverge);
    assert_rejected("without CAP_DIVERGE", 1, &src)
}

#[test]
fn test_issue124_writes_in_branch_and_loop_rejected() -> Result<(), String> {
    let cond = "node $cond = CmpEq maskx1 a=$z b=$one\nnode $if = If i64x1 a=$cond b=0";
    let endif = "node $endif = End i64x1 a=0 b=0";
    let branch = format!("{cond}\n{}\n{endif}", end_around(STORE));
    assert_rejected("inside If", 0, &program(&[f(LEASED, branch)]))?;
    let else_arm = format!(
        "{cond}\nnode $el = Else i64x1 a=0 b=0\n{}\n{endif}",
        end_around(STORE)
    );
    assert_rejected("inside Else", 0, &program(&[f(LEASED, else_arm)]))?;
    let looped = format!(
        "node $lp = Loop i64x1 proof=3 a=0 b=0\n{}\nnode $endlp = End i64x1 a=0 b=0",
        end_around(STORE)
    );
    assert_rejected("inside Loop", 0, &program(&[f(LEASED, looped)]))
}

#[test]
fn test_issue124_c_export_buf_ro_cannot_write() -> Result<(), String> {
    let header = "c_export 0 func=0 sym=\"rul_issue124\" params=buf_ro(0) ret=i64\n";
    let verify_shared = |body: String| -> Result<Result<(), VerifyDiagnostic>, String> {
        let src = functions("cap NONE\n", "u8", header, &[f(LEASED, body)]);
        let prog = assemble_rul(&src).map_err(|e| format!("assemble: {e}\n{src}"))?;
        Ok(verify_shared_library(&prog).map(|_| ()))
    };
    assert_inherited_write("c_export", 0, verify_shared(end_around(STORE))?)?;
    verify_shared(end_around(LOAD))?.map_err(|d| format!("read-only export: {d:?}"))
}

#[test]
fn test_issue124_read_only_and_unrelated_writes_accepted() -> Result<(), String> {
    assert_accepted("plain read", &program(&[f(LEASED, LOAD)]))?;
    assert_accepted("EndLease -> Lease", &program(&[f(LEASED, end_around(""))]))?;

    let reader = || f(OWNED, LOAD);
    let around = [reader(), f(LEASED, end_around(&call(0)))];
    assert_accepted("EndLease -> read-only callee -> Lease", &program(&around))?;

    let two = [reader(), f(OWNED, call(0)), f(LEASED, end_around(&call(1)))];
    assert_accepted("two read-only levels", &program(&two))?;

    let indirect = "node $c = CallIndirect i64x1 table=0 idx=$z b=none c=none";
    let table = [reader(), f(LEASED, end_around(indirect))];
    let src = functions(CAPS, "u8", "call_table 0 funcs=0\n", &table);
    assert_accepted("read-only indirect", &src)?;

    let leased_callee = [f(LEASED, LOAD), f(LEASED, call(0))];
    assert_accepted("leased->leased callee", &program(&leased_callee))?;
    let forward_leased = [f(LEASED, call(1)), f(LEASED, LOAD)];
    assert_accepted("forward leased->leased callee", &program(&forward_leased))?;

    let consuming = f("pre=leased post=owned", format!("{END_LEASE}\n{STORE}"));
    assert_accepted("leased->owned public contract", &program(&[consuming]))?;

    let owner = f(OWNED, format!("{LEASE}\n{END_LEASE}\n{STORE}"));
    assert_accepted("owner writes after its own lease", &program(&[owner]))?;

    let other_slot = F {
        slot0: LEASED,
        slot1: Some(OWNED),
        body: "node $st = RegionStore u8x1 a=1 b=$z c=$byte".to_owned(),
    };
    assert_accepted("write to a slot not inherited", &program(&[other_slot]))
}

#[test]
fn test_issue124_imported_writer_is_rejected_at_link() -> Result<(), String> {
    let assemble = |src: String| assemble_rul(&src).map_err(|e| format!("assemble: {e}\n{src}"));
    let library = |body: &str| {
        assemble(format!(
            "cap NONE\n\
             export func lib::touch 0\n\
             export region lib::buf 0\n\
             proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain\n\
             proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64\n\
             proof func_region_effect func=0 slot=0 {OWNED}\n\
             node $f = Func i64x1 a=0 b=0\n\
             node $z = ConstI64 i64x1 const_i64=0\n\
             node $one = ConstI64 i64x1 const_i64=1\n\
             node $byte = Cast u8x1 a=$one\n\
             {body}\n\
             node $ret = Return i64x1 a=$z b=0\n\
             node $fe = End i64x1 a=0 b=0\n\
             output $f\n"
        ))
    };
    let app = assemble(format!(
        "cap NONE\n\
         import func lib::touch 0\n\
         import region lib::buf 0\n\
         export func app::main 2\n\
         proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain\n\
         proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64\n\
         proof 3 rule=func_sig target=1 lo=0 hi=0 witness=i64\n\
         proof 4 rule=func_sig target=2 lo=0 hi=0 witness=i64\n\
         proof func_region_effect func=0 slot=0 {OWNED}\n\
         proof func_region_effect func=1 slot=0 {LEASED}\n\
         proof func_region_effect func=2 slot=0 {OWNED}\n\
         node $wrap = Func i64x1 a=1 b=0\n\
         {END_LEASE}\n\
         node $c = Call i64x1 a=0 b=none c=none\n\
         {LEASE}\n\
         node $wr = Return i64x1 a=$c b=0\n\
         node $we = End i64x1 a=0 b=0\n\
         node $main = Func i64x1 a=2 b=0\n\
         node $n = ConstI64 i64x1 const_i64=8\n\
         node $rn = RegionNew u8x1 a=0 b=$n\n\
         node $ml = RegionLease u8x1 a=0 b=0\n\
         node $mc = Call i64x1 a=1 b=none c=none\n\
         node $mu = RegionEndLease u8x1 a=0 b=0\n\
         node $mr = Return i64x1 a=$mc b=0\n\
         node $me = End i64x1 a=0 b=0\n\
         output $main\n"
    ))?;
    verify_module(&app).map_err(|d| format!("importing module must pass module check: {d:?}"))?;

    let reader = library("node $ld = RegionLoad u8x1 a=0 b=$z")?;
    link_modules(&[reader, app.clone()], &LinkOptions::default())
        .map_err(|e| format!("read-only import must link: {e}"))?;

    let writer = library("node $st = RegionStore u8x1 a=0 b=$z c=$byte")?;
    match link_modules(&[writer, app], &LinkOptions::default()) {
        Err(LinkError::LinkedVerifyFailed(diag)) => {
            assert_inherited_write("linked writer", 1, Err(diag))
        }
        other => Err(format!(
            "expected LinkedVerifyFailed, got {:?}",
            other.map(|_| ())
        )),
    }
}
