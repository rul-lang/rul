//! End-to-end CLI tests for `rul optimize`, `rul build --optimize`, and `rul link --optimize`.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#![deny(clippy::panic)]
#![deny(clippy::indexing_slicing)]

use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn temp_dir(tag: &str) -> Result<PathBuf, String> {
    let dir = std::env::temp_dir().join(format!("rul_cli_opt_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    Ok(dir)
}

#[test]
fn test_cli_optimize_build_and_link_flags() -> Result<(), String> {
    let rul_bin = env!("CARGO_BIN_EXE_rul");
    let dir = temp_dir("e2e")?;

    let src_rul = "\
cap NONE
proof 1 rule=func_sig target=0 lo=0 hi=none witness=i64
node $fn = Func i64x1 a=0 b=0
node $a1 = ConstI64 i64x1 const_i64=10
node $a2 = ConstI64 i64x1 const_i64=10
node $a3 = ConstI64 i64x1 const_i64=10
node $dead = Mul i64x1 a=$a1 b=$a2
node $s1 = Add i64x1 a=$a1 b=$a2
node $s2 = Add i64x1 a=$s1 b=$a3
node $end = End i64x1 a=$s2 b=1
output $fn
";
    let in_rul = dir.join("prog.rul");
    let out_rl = dir.join("prog_opt.rl");
    let out_rul = dir.join("prog_opt.rul");
    let exe_out = dir.join("prog_opt_bin");
    fs::write(&in_rul, src_rul).map_err(|e| e.to_string())?;

    // 1. `rul optimize <in.rul> -o <out.rl> --json`
    let opt_rl_cmd = Command::new(rul_bin)
        .args([
            "optimize",
            in_rul.to_str().ok_or("utf8")?,
            "-o",
            out_rl.to_str().ok_or("utf8")?,
            "--json",
        ])
        .output()
        .map_err(|e| e.to_string())?;
    assert!(
        opt_rl_cmd.status.success(),
        "rul optimize -o .rl failed: {}",
        String::from_utf8_lossy(&opt_rl_cmd.stderr)
    );
    let stdout_json = String::from_utf8_lossy(&opt_rl_cmd.stdout);
    assert!(stdout_json.contains("\"status\":\"ok\""));
    assert!(stdout_json.contains("\"pooled_constants\":2"));
    assert!(stdout_json.contains("\"eliminated_dead_nodes\":1"));
    assert!(out_rl.exists());

    // 2. `rul optimize <out.rl> -o <out.rul> --compact`
    let opt_rul_cmd = Command::new(rul_bin)
        .args([
            "optimize",
            out_rl.to_str().ok_or("utf8")?,
            "-o",
            out_rul.to_str().ok_or("utf8")?,
            "--compact",
        ])
        .output()
        .map_err(|e| e.to_string())?;
    assert!(
        opt_rul_cmd.status.success(),
        "rul optimize -o .rul --compact failed: {}",
        String::from_utf8_lossy(&opt_rul_cmd.stderr)
    );
    assert!(out_rul.exists());

    // 3. `rul build --optimize -o <exe> <in.rul>` and execute!
    let build_cmd = Command::new(rul_bin)
        .args([
            "build",
            "--optimize",
            "-o",
            exe_out.to_str().ok_or("utf8")?,
            in_rul.to_str().ok_or("utf8")?,
        ])
        .output()
        .map_err(|e| e.to_string())?;
    assert!(
        build_cmd.status.success(),
        "rul build --optimize failed: {}",
        String::from_utf8_lossy(&build_cmd.stderr)
    );
    let val = rul::aot::run_compiled_scalar_executable(&exe_out)
        .map_err(|e| e.to_string())?
        .to_bits();
    assert_eq!(val, 30);

    // 4. `rul link -O <mod_a> <mod_b> -o <linked.rl> --json`
    let mod_a = dir.join("mod_a.rul");
    let mod_b = dir.join("mod_b.rul");
    let linked_rl = dir.join("linked_opt.rl");
    fs::write(
        &mod_a,
        "\
cap NONE
export func helper::triple 0
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
node $fn = Func i64x1 a=0 b=0
node $x = LocalGet i64x1 a=0
node $c1 = ConstI64 i64x1 const_i64=3
node $c2 = ConstI64 i64x1 const_i64=3
node $dead = Add i64x1 a=$c1 b=$c2
node $p = Mul i64x1 a=$x b=$c1
node $end = End i64x1 a=$p b=1
output $fn
",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        &mod_b,
        "\
cap NONE
import func helper::triple 0
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=none witness=i64
node $fn = Func i64x1 a=1 b=0
node $v1 = ConstI64 i64x1 const_i64=14
node $v2 = ConstI64 i64x1 const_i64=14
node $r = Call i64x1 a=0 b=$v1 c=none
node $sum = Add i64x1 a=$r b=$v2
node $end = End i64x1 a=$sum b=1
output $fn
",
    )
    .map_err(|e| e.to_string())?;

    let link_cmd = Command::new(rul_bin)
        .args([
            "link",
            "-O",
            mod_a.to_str().ok_or("utf8")?,
            mod_b.to_str().ok_or("utf8")?,
            "-o",
            linked_rl.to_str().ok_or("utf8")?,
            "--json",
        ])
        .output()
        .map_err(|e| e.to_string())?;
    assert!(
        link_cmd.status.success(),
        "rul link -O failed: {}",
        String::from_utf8_lossy(&link_cmd.stderr)
    );
    let link_json = String::from_utf8_lossy(&link_cmd.stdout);
    assert!(link_json.contains("\"status\":\"ok\""));
    let linked_prog =
        rul::suite10::load_rl_file(linked_rl.to_str().ok_or("utf8")?).map_err(|e| e.to_string())?;
    let t0 =
        rul::engine::execute_tier0_interpreter(&linked_prog, &[]).map_err(|e| e.to_string())?;
    assert_eq!(
        t0.output,
        rul::engine::RuntimeValue::TypedScalar(rul::engine::TypedScalar::i64(56))
    );

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn test_cli_optimize_and_build_reject_dead_verify_errors() -> Result<(), String> {
    let rul_bin = env!("CARGO_BIN_EXE_rul");
    let dir = temp_dir("reject_dead_err")?;

    let uninit_rul = dir.join("dead_uninit.rul");
    fs::write(
        &uninit_rul,
        "\
cap NONE
proof 1 rule=func_sig target=0 lo=0 hi=none witness=i64
node $fn = Func i64x1 a=0 b=0
node $bad = LocalGet i64x1 a=7
node $ret = ConstI64 i64x1 const_i64=1
node $end = End i64x1 a=$ret b=1
output $fn
",
    )
    .map_err(|e| e.to_string())?;

    let mismatch_rul = dir.join("dead_mismatch.rul");
    fs::write(
        &mismatch_rul,
        "\
cap NONE
proof 1 rule=func_sig target=0 lo=0 hi=none witness=i64
node $fn = Func i64x1 a=0 b=0
node $ci = ConstI64 i64x1 const_i64=1
node $cf = ConstF64 f64x1 const=2.0
node $bad = Add i64x1 a=$ci b=$cf
node $end = End i64x1 a=$ci b=1
output $fn
",
    )
    .map_err(|e| e.to_string())?;

    let shared_uninit_rul = dir.join("dead_shared_uninit.rul");
    fs::write(
        &shared_uninit_rul,
        "\
cap NONE
c_export 0 func=0 sym=\"bad_fn\" params=i64 ret=i64
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
node $fn = Func i64x1 a=0 b=0
node $x = LocalGet i64x1 a=0
node $bad = LocalGet i64x1 a=7
node $end = End i64x1 a=$x b=1
output $fn
",
    )
    .map_err(|e| e.to_string())?;

    for (label, path) in [("uninit", &uninit_rul), ("mismatch", &mismatch_rul)] {
        let out_rl = dir.join(format!("{label}.rl"));
        let opt_cmd = Command::new(rul_bin)
            .args([
                "optimize",
                path.to_str().ok_or("utf8")?,
                "-o",
                out_rl.to_str().ok_or("utf8")?,
                "--json",
            ])
            .output()
            .map_err(|e| e.to_string())?;
        assert!(
            !opt_cmd.status.success(),
            "rul optimize must reject dead verify error ({label}), got stdout={} stderr={}",
            String::from_utf8_lossy(&opt_cmd.stdout),
            String::from_utf8_lossy(&opt_cmd.stderr)
        );
        assert!(
            !out_rl.exists(),
            "must not emit output .rl on invalid input"
        );

        let out_exe = dir.join(format!("{label}_bin"));
        let build_cmd = Command::new(rul_bin)
            .args([
                "build",
                "--optimize",
                "-o",
                out_exe.to_str().ok_or("utf8")?,
                path.to_str().ok_or("utf8")?,
            ])
            .output()
            .map_err(|e| e.to_string())?;
        assert!(
            !build_cmd.status.success(),
            "rul build --optimize must reject dead verify error ({label}), got stdout={} stderr={}",
            String::from_utf8_lossy(&build_cmd.stdout),
            String::from_utf8_lossy(&build_cmd.stderr)
        );
        assert!(
            !out_exe.exists(),
            "must not emit native binary on invalid input"
        );
    }

    let out_so = dir.join("libbad.so");
    let build_shared_cmd = Command::new(rul_bin)
        .args([
            "build",
            "--shared",
            "--optimize",
            "-o",
            out_so.to_str().ok_or("utf8")?,
            shared_uninit_rul.to_str().ok_or("utf8")?,
        ])
        .output()
        .map_err(|e| e.to_string())?;
    assert!(
        !build_shared_cmd.status.success(),
        "rul build --shared --optimize must reject dead verify error, got stdout={} stderr={}",
        String::from_utf8_lossy(&build_shared_cmd.stdout),
        String::from_utf8_lossy(&build_shared_cmd.stderr)
    );
    assert!(
        !out_so.exists(),
        "must not emit shared library on invalid input"
    );

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
