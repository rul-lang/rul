//! Shared `ETXTBSY` (`os error 26`) retry helper for test subprocess execution.
//!
//! On Linux, when one test thread writes and closes a freshly built executable or
//! mock script while another test thread concurrently `fork()`s a child process,
//! the forked child briefly inherits the writable file descriptor until its own
//! `exec()`. Executing the newly written file during that window fails with
//! `ETXTBSY` (`ErrorKind::ExecutableFileBusy` / raw OS error `26`). All other
//! errors are returned immediately without retrying.

use std::io;
#[cfg(unix)]
use std::path::Path;
use std::process::{Child, Command, ExitStatus, Output};
use std::time::Duration;

/// Maximum number of retries on transient `ETXTBSY` (`MAX_ETXTBSY_RETRIES + 1` total attempts).
const MAX_ETXTBSY_RETRIES: usize = 20;

/// Per-retry backoff cap in milliseconds (total worst-case wait ~155 ms across 20 retries).
const MAX_BACKOFF_MS: u64 = 10;

pub(crate) fn is_etxtbsy(err: &io::Error) -> bool {
    #[cfg(unix)]
    {
        err.kind() == io::ErrorKind::ExecutableFileBusy || err.raw_os_error() == Some(26)
    }
    #[cfg(not(unix))]
    {
        err.kind() == io::ErrorKind::ExecutableFileBusy
    }
}

fn retry_on_etxtbsy_with_delay<T>(
    mut op: impl FnMut() -> io::Result<T>,
    mut sleep_fn: impl FnMut(Duration),
) -> io::Result<T> {
    let mut attempt = 0usize;
    loop {
        match op() {
            Ok(value) => return Ok(value),
            Err(err) if is_etxtbsy(&err) && attempt < MAX_ETXTBSY_RETRIES => {
                attempt += 1;
                let delay_ms = (attempt as u64).min(MAX_BACKOFF_MS);
                sleep_fn(Duration::from_millis(delay_ms));
            }
            Err(err) => return Err(err),
        }
    }
}

/// Calls [`Command::spawn`], retrying with bounded backoff only on `ETXTBSY`.
#[allow(dead_code)]
pub(crate) fn spawn_retry_etxtbsy(cmd: &mut Command) -> io::Result<Child> {
    retry_on_etxtbsy_with_delay(|| cmd.spawn(), std::thread::sleep)
}

/// Calls [`Command::output`], retrying with bounded backoff only on `ETXTBSY`.
#[allow(dead_code)]
pub(crate) fn output_retry_etxtbsy(cmd: &mut Command) -> io::Result<Output> {
    retry_on_etxtbsy_with_delay(|| cmd.output(), std::thread::sleep)
}

/// Calls [`Command::status`], retrying with bounded backoff only on `ETXTBSY`.
#[allow(dead_code)]
pub(crate) fn status_retry_etxtbsy(cmd: &mut Command) -> io::Result<ExitStatus> {
    retry_on_etxtbsy_with_delay(|| cmd.status(), std::thread::sleep)
}

/// Runs `bash -c "ulimit -s <kb> && exec \"$1\"" _ <exe>`, retrying only when
/// either `bash` spawn or `bash`'s `exec` hits transient `ETXTBSY`.
#[cfg(unix)]
#[allow(dead_code)]
pub(crate) fn output_ulimit_stack_retry_etxtbsy(
    ulimit_s_kb: u32,
    exe: &Path,
) -> io::Result<Output> {
    let ulimit_cmd = format!("ulimit -s {ulimit_s_kb} && exec \"$1\"");
    let mut attempt = 0usize;
    loop {
        let mut cmd = Command::new("bash");
        cmd.arg("-c").arg(&ulimit_cmd).arg("_").arg(exe);
        let out = output_retry_etxtbsy(&mut cmd)?;
        let bash_etxtbsy = out.status.code() == Some(126)
            && String::from_utf8_lossy(&out.stderr).contains("Text file busy");
        if bash_etxtbsy && attempt < MAX_ETXTBSY_RETRIES {
            attempt += 1;
            let delay_ms = (attempt as u64).min(MAX_BACKOFF_MS);
            std::thread::sleep(Duration::from_millis(delay_ms));
            continue;
        }
        return Ok(out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retries_only_on_etxtbsy_and_bounds_attempts() {
        // 1. Transient ETXTBSY recovers once the busy condition clears.
        let mut calls = 0usize;
        let mut sleeps = 0usize;
        let res = retry_on_etxtbsy_with_delay(
            || {
                calls += 1;
                if calls < 4 {
                    Err(io::Error::from(io::ErrorKind::ExecutableFileBusy))
                } else {
                    Ok(42u32)
                }
            },
            |_| sleeps += 1,
        );
        assert_eq!(res.ok(), Some(42));
        assert_eq!(calls, 4);
        assert_eq!(sleeps, 3);

        // 2. Persistent ETXTBSY stops at MAX_ETXTBSY_RETRIES and returns the error.
        let mut calls = 0usize;
        let mut sleeps = 0usize;
        let res: io::Result<()> = retry_on_etxtbsy_with_delay(
            || {
                calls += 1;
                Err(io::Error::from(io::ErrorKind::ExecutableFileBusy))
            },
            |_| sleeps += 1,
        );
        assert!(res.is_err());
        assert_eq!(calls, MAX_ETXTBSY_RETRIES + 1);
        assert_eq!(sleeps, MAX_ETXTBSY_RETRIES);

        // 3. Non-ETXTBSY errors fail immediately with zero retries.
        let mut calls = 0usize;
        let mut sleeps = 0usize;
        let res: io::Result<()> = retry_on_etxtbsy_with_delay(
            || {
                calls += 1;
                Err(io::Error::from(io::ErrorKind::NotFound))
            },
            |_| sleeps += 1,
        );
        assert_eq!(res.err().map(|e| e.kind()), Some(io::ErrorKind::NotFound));
        assert_eq!(calls, 1);
        assert_eq!(sleeps, 0);
    }
}
