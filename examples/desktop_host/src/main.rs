//! Reference "Thin Native Rust Desktop Shell + Verified Rul Core" host (RFC §4.1).
//!
//! Enforces `#![forbid(unsafe_code)]` and zero-panic Clippy lints while dynamically loading:
//! 1. A compiled Verified Rul Desktop Core shared library (`.so`/`.dylib`/`.dll`) linking
//!    `desktop_core.rls` with `stdlib/{slab, json_tape, http_client, ws_frame}.rls`,
//! 2. A hot-compiled `CAP_NONE` Customer AI Rule Plugin shared library (`rul_ai_eval_rule`), and
//! 3. An optional faulty AI Rule Plugin demonstrating fail-closed `status = 72` trap isolation
//!    across the C-ABI boundary without crashing or corrupting host or core state.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#![deny(clippy::panic)]
#![deny(clippy::indexing_slicing)]

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use abi_bridge::{LoadedRulLib, RUL_ABI_OK, RUL_TRAP_INT_DIV_ERR};

#[derive(Debug, Clone, PartialEq, Eq)]
struct HostArgs {
    core_lib: PathBuf,
    plugin_lib: PathBuf,
    faulty_plugin_lib: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WorkspaceSummary {
    live_count: i64,
    total_cents: i64,
    top_id: i64,
    top_priority: i64,
}

fn parse_args<I>(args: I) -> Result<HostArgs, String>
where
    I: IntoIterator<Item = String>,
{
    let mut iter = args.into_iter();
    let _prog = iter.next();
    let mut core_lib: Option<PathBuf> = None;
    let mut plugin_lib: Option<PathBuf> = None;
    let mut faulty_plugin_lib: Option<PathBuf> = None;

    while let Some(flag) = iter.next() {
        match flag.as_str() {
            "--core" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "missing path after --core".to_owned())?;
                core_lib = Some(PathBuf::from(val));
            }
            "--plugin" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "missing path after --plugin".to_owned())?;
                plugin_lib = Some(PathBuf::from(val));
            }
            "--faulty-plugin" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "missing path after --faulty-plugin".to_owned())?;
                faulty_plugin_lib = Some(PathBuf::from(val));
            }
            other => {
                return Err(format!("unknown argument '{other}'"));
            }
        }
    }

    let core_lib = core_lib.ok_or_else(|| {
        "usage: desktop_host --core <lib> --plugin <lib> [--faulty-plugin <lib>]".to_owned()
    })?;
    let plugin_lib = plugin_lib.ok_or_else(|| {
        "usage: desktop_host --core <lib> --plugin <lib> [--faulty-plugin <lib>]".to_owned()
    })?;

    Ok(HostArgs {
        core_lib,
        plugin_lib,
        faulty_plugin_lib,
    })
}

fn decode_summary(buf: &[u8]) -> Result<WorkspaceSummary, String> {
    let read_i64 = |off: usize| -> Result<i64, String> {
        let bytes: [u8; 8] = buf
            .get(off..off + 8)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| format!("summary buffer too short at offset {off}"))?;
        Ok(i64::from_le_bytes(bytes))
    };
    Ok(WorkspaceSummary {
        live_count: read_i64(0)?,
        total_cents: read_i64(8)?,
        top_id: read_i64(16)?,
        top_priority: read_i64(24)?,
    })
}

fn unmask_ws_text_frame(frame: &[u8]) -> Result<String, String> {
    let b0 = *frame
        .first()
        .ok_or_else(|| "empty WebSocket frame".to_owned())?;
    let b1 = *frame
        .get(1)
        .ok_or_else(|| "truncated WebSocket frame".to_owned())?;
    if b0 != 0x81 {
        return Err(format!("expected FIN+TEXT (0x81), got {b0:#04x}"));
    }
    if (b1 & 0x80) == 0 {
        return Err("expected masked WebSocket frame".to_owned());
    }
    let len7 = usize::from(b1 & 0x7F);
    let (mask_off, plen) = if len7 <= 125 {
        (2usize, len7)
    } else if len7 == 126 {
        let hi = *frame
            .get(2)
            .ok_or_else(|| "truncated 16-bit WS length".to_owned())?;
        let lo = *frame
            .get(3)
            .ok_or_else(|| "truncated 16-bit WS length".to_owned())?;
        (4usize, usize::from(u16::from_be_bytes([hi, lo])))
    } else {
        return Err("unexpected 64-bit WS frame length in desktop demo".to_owned());
    };
    let mask = frame
        .get(mask_off..mask_off + 4)
        .ok_or_else(|| "truncated WS mask key".to_owned())?;
    let payload_off = mask_off + 4;
    let masked = frame
        .get(payload_off..payload_off + plen)
        .ok_or_else(|| "truncated WS payload".to_owned())?;
    let mut unmasked = Vec::with_capacity(plen);
    for (idx, &b) in masked.iter().enumerate() {
        let m = *mask
            .get(idx & 3)
            .ok_or_else(|| "mask index out of bounds".to_owned())?;
        unmasked.push(b ^ m);
    }
    String::from_utf8(unmasked).map_err(|e| format!("invalid UTF-8 WS payload: {e}"))
}

fn run_host(args: &HostArgs) -> Result<(), String> {
    let core = LoadedRulLib::open(&args.core_lib)?;
    let plugin = LoadedRulLib::open(&args.plugin_lib)?;

    // 1. Apply JSON UI workspace command via Rul Desktop Core (`json_tape` + `slab` `GenHandle`s).
    let cmd_json = br#"{"items":[{"id":101,"amount_cents":50000,"priority":3},{"id":102,"amount_cents":25000,"priority":1},{"id":103,"amount_cents":75000,"priority":2}],"delete_id":102}"#;
    let mut summary_buf = [0u8; 64];
    let cmd_res =
        core.call_buf_ro_buf_mut("rul_core_apply_json_cmd", cmd_json, &mut summary_buf)?;
    let total_ret = cmd_res.as_i64().ok_or_else(|| {
        format!(
            "rul_core_apply_json_cmd failed with status {}",
            cmd_res.status
        )
    })?;
    let summary = decode_summary(&summary_buf)?;
    if total_ret != 125_000
        || summary.live_count != 2
        || summary.total_cents != 125_000
        || summary.top_id != 101
        || summary.top_priority != 3
    {
        return Err(format!(
            "unexpected workspace summary: ret={total_ret}, {summary:?}"
        ));
    }

    // 2. Serialize HTTP/1.1 sync POST request via `http_client`.
    let sync_payload = br#"{"workspace":"alpha","live":2,"total_cents":125000}"#;
    let mut http_wire = vec![0u8; 1024];
    let http_res =
        core.call_buf_ro_buf_mut_i64("rul_core_build_http_sync", sync_payload, &mut http_wire, 1)?;
    let http_len_i64 = http_res.as_i64().ok_or_else(|| {
        format!(
            "rul_core_build_http_sync failed with status {}",
            http_res.status
        )
    })?;
    let http_len = usize::try_from(http_len_i64)
        .map_err(|_| format!("negative HTTP wire length {http_len_i64}"))?;
    let http_slice = http_wire
        .get(..http_len)
        .ok_or_else(|| format!("HTTP wire length {http_len} exceeds buffer"))?;
    let http_text =
        std::str::from_utf8(http_slice).map_err(|e| format!("non-UTF-8 HTTP request: {e}"))?;
    if !http_text.starts_with("POST /v1/sync HTTP/1.1\r\nHost: sync.local\r\n")
        || !http_text.contains("Content-Type: application/json\r\n")
        || !http_text.contains("Connection: keep-alive\r\n\r\n")
        || !http_text.ends_with(r#"{"workspace":"alpha","live":2,"total_cents":125000}"#)
    {
        return Err(format!("unexpected serialized HTTP request:\n{http_text}"));
    }

    // 3. Parse chunked HTTP/1.1 200 OK response & encode masked RFC 6455 WebSocket live-sync frame.
    let chunked_http_resp = concat!(
        "HTTP/1.1 200 OK\r\n",
        "Content-Type: application/json\r\n",
        "Transfer-Encoding: chunked\r\n",
        "\r\n",
        "10;ext=1\r\n",
        "{\"sync\":\"ok\",\"v\"\r\n",
        "4\r\n",
        ":12}\r\n",
        "0\r\n",
        "X-Checksum: verified\r\n",
        "\r\n"
    );
    let mut ws_wire = vec![0u8; 1024];
    let mask_key: i64 = 0x37FA_213D;
    let ws_res = core.call_buf_ro_buf_mut_i64(
        "rul_core_parse_http_and_wrap_ws",
        chunked_http_resp.as_bytes(),
        &mut ws_wire,
        mask_key,
    )?;
    let ws_len_i64 = ws_res.as_i64().ok_or_else(|| {
        format!(
            "rul_core_parse_http_and_wrap_ws failed with status {}",
            ws_res.status
        )
    })?;
    let ws_len = usize::try_from(ws_len_i64)
        .map_err(|_| format!("negative WS frame length {ws_len_i64}"))?;
    let ws_slice = ws_wire
        .get(..ws_len)
        .ok_or_else(|| format!("WS frame length {ws_len} exceeds buffer"))?;
    let ws_payload_text = unmask_ws_text_frame(ws_slice)?;
    if ws_payload_text != r#"{"sync":"ok","v":12}"# {
        return Err(format!("unexpected WS unmasked payload: {ws_payload_text}"));
    }

    // 4. Execute hot-compiled CAP_NONE Customer AI Rule Plugin.
    let ai_res = plugin.call_i64_i64(
        "rul_ai_eval_rule",
        summary.total_cents,
        summary.top_priority,
    )?;
    let ai_score = ai_res
        .as_i64()
        .ok_or_else(|| format!("valid AI plugin failed with status {}", ai_res.status))?;
    let expected_score = summary.total_cents * 3 + 15_000;
    if ai_score != expected_score {
        return Err(format!(
            "AI plugin score mismatch: got {ai_score}, expected {expected_score}"
        ));
    }

    // 5. Optional faulty AI plugin trap-72 isolation check + post-trap host & core health check.
    let mut isolated_trap_status: i32 = 0;
    if let Some(faulty_path) = &args.faulty_plugin_lib {
        let faulty = LoadedRulLib::open(faulty_path)?;
        let trap_res = faulty.call_i64_i64("rul_ai_eval_rule", summary.total_cents, 0)?;
        if trap_res.status != RUL_TRAP_INT_DIV_ERR || trap_res.bits != 0 {
            return Err(format!(
                "expected isolated trap status={RUL_TRAP_INT_DIV_ERR}, bits=0; got {trap_res:?}"
            ));
        }
        isolated_trap_status = trap_res.status;

        // Re-run both desktop_core and the healthy AI plugin after the trap to prove zero corruption.
        let mut verify_summary = [0u8; 64];
        let re_core =
            core.call_buf_ro_buf_mut("rul_core_apply_json_cmd", cmd_json, &mut verify_summary)?;
        if re_core.status != RUL_ABI_OK || re_core.as_i64() != Some(125_000) {
            return Err(format!("post-trap desktop_core call failed: {re_core:?}"));
        }
        let re_ai = plugin.call_i64_i64(
            "rul_ai_eval_rule",
            summary.total_cents,
            summary.top_priority,
        )?;
        if re_ai.status != RUL_ABI_OK || re_ai.as_i64() != Some(expected_score) {
            return Err(format!("post-trap AI plugin call failed: {re_ai:?}"));
        }
    }

    println!(
        "DESKTOP_HOST_OK live={} total_cents={} top_id={} top_priority={} http_wire_bytes={} ws_frame_bytes={} ws_payload={} ai_score={} isolated_trap={}",
        summary.live_count,
        summary.total_cents,
        summary.top_id,
        summary.top_priority,
        http_len,
        ws_len,
        ws_payload_text,
        ai_score,
        isolated_trap_status
    );
    Ok(())
}

fn main() -> ExitCode {
    match parse_args(env::args()).and_then(|args| run_host(&args)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("DESKTOP_HOST_ERR: {msg}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{decode_summary, parse_args, unmask_ws_text_frame, WorkspaceSummary};

    #[test]
    fn test_parse_args_and_summary_decode() {
        let parsed = parse_args([
            "desktop_host".to_owned(),
            "--core".to_owned(),
            "libcore.so".to_owned(),
            "--plugin".to_owned(),
            "libai.so".to_owned(),
            "--faulty-plugin".to_owned(),
            "libbad.so".to_owned(),
        ]);
        assert!(parsed.is_ok());

        let mut buf = [0u8; 32];
        let vals = [2_i64, 125_000_i64, 101_i64, 3_i64];
        for (i, v) in vals.iter().enumerate() {
            if let Some(dst) = buf.get_mut(i * 8..i * 8 + 8) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
        }
        assert_eq!(
            decode_summary(&buf),
            Ok(WorkspaceSummary {
                live_count: 2,
                total_cents: 125_000,
                top_id: 101,
                top_priority: 3,
            })
        );
    }

    #[test]
    fn test_unmask_ws_text_frame() {
        let mask = [0x37u8, 0xFA, 0x21, 0x3D];
        let plain = b"Hello";
        let mut frame = vec![0x81u8, 0x80 | 5];
        frame.extend_from_slice(&mask);
        for (i, &b) in plain.iter().enumerate() {
            if let Some(&m) = mask.get(i & 3) {
                frame.push(b ^ m);
            }
        }
        assert_eq!(unmask_ws_text_frame(&frame), Ok("Hello".to_owned()));
    }
}
