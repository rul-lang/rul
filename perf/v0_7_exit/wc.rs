#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::env;
use std::ffi::OsStr;
use std::fs::File;
use std::io::{self, ErrorKind, Read, Write};
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
use std::process;

fn os_str_bytes(s: &OsStr) -> Cow<'_, [u8]> {
    #[cfg(unix)]
    {
        Cow::Borrowed(s.as_bytes())
    }
    #[cfg(not(unix))]
    {
        Cow::Owned(s.to_string_lossy().into_owned().into_bytes())
    }
}

fn err_errno(err: &io::Error) -> i32 {
    err.raw_os_error().unwrap_or(5)
}

fn write_errno_stderr(path_bytes: &[u8], errno: i32) {
    let mut stderr = io::stderr().lock();
    let _ = stderr.write_all(b"wc: ");
    let _ = stderr.write_all(path_bytes);
    let _ = write!(stderr, ": errno {errno}\n");
}

fn is_posix_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C)
}

fn count_reader<R: Read>(
    reader: &mut R,
    buf: &mut [u8],
    path_bytes: &[u8],
) -> Option<(u64, u64, u64)> {
    let mut lines = 0u64;
    let mut words = 0u64;
    let mut bytes = 0u64;
    let mut in_word = false;

    loop {
        match reader.read(buf) {
            Ok(0) => return Some((lines, words, bytes)),
            Ok(n) => {
                bytes += n as u64;
                for &b in &buf[..n] {
                    if b == b'\n' {
                        lines += 1;
                    }
                    if is_posix_space(b) {
                        in_word = false;
                    } else if !in_word {
                        in_word = true;
                        words += 1;
                    }
                }
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => {
                write_errno_stderr(path_bytes, err_errno(&e));
                return None;
            }
        }
    }
}

fn write_counts(
    stdout: &mut impl Write,
    lines: u64,
    words: u64,
    bytes: u64,
    label: Option<&[u8]>,
) {
    let _ = write!(stdout, "{lines} {words} {bytes}");
    if let Some(lbl) = label {
        let _ = stdout.write_all(b" ");
        let _ = stdout.write_all(lbl);
    }
    let _ = stdout.write_all(b"\n");
}

fn main() {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let mut buf = vec![0u8; 65536];
    let mut stdout = io::stdout().lock();

    if args.is_empty() {
        let mut stdin = io::stdin().lock();
        if let Some((l, w, b)) = count_reader(&mut stdin, &mut buf, b"-") {
            write_counts(&mut stdout, l, w, b, None);
            process::exit(0);
        } else {
            process::exit(1);
        }
    }

    let mut had_err = false;
    let mut tot_l = 0u64;
    let mut tot_w = 0u64;
    let mut tot_b = 0u64;

    for arg in &args {
        let path_bytes = os_str_bytes(arg);
        match File::open(arg) {
            Ok(mut file) => {
                if let Some((l, w, b)) = count_reader(&mut file, &mut buf, &path_bytes) {
                    tot_l += l;
                    tot_w += w;
                    tot_b += b;
                    write_counts(&mut stdout, l, w, b, Some(&path_bytes));
                } else {
                    had_err = true;
                }
            }
            Err(e) => {
                write_errno_stderr(&path_bytes, err_errno(&e));
                had_err = true;
            }
        }
    }

    if args.len() >= 2 {
        write_counts(&mut stdout, tot_l, tot_w, tot_b, Some(b"total"));
    }

    process::exit(if had_err { 1 } else { 0 });
}
