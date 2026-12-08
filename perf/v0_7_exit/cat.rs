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
    let _ = stderr.write_all(b"cat: ");
    let _ = stderr.write_all(path_bytes);
    let _ = write!(stderr, ": errno {errno}\n");
}

fn copy_stream<R: Read, W: Write>(
    reader: &mut R,
    writer: &mut W,
    buf: &mut [u8],
    path_bytes: &[u8],
) -> bool {
    loop {
        match reader.read(buf) {
            Ok(0) => return true,
            Ok(n) => {
                if writer.write_all(&buf[..n]).is_err() {
                    return false;
                }
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => {
                write_errno_stderr(path_bytes, err_errno(&e));
                return false;
            }
        }
    }
}

fn main() {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let mut buf = vec![0u8; 65536];
    let mut stdout = io::stdout().lock();

    if args.is_empty() {
        let mut stdin = io::stdin().lock();
        if copy_stream(&mut stdin, &mut stdout, &mut buf, b"-") {
            process::exit(0);
        } else {
            process::exit(1);
        }
    }

    let mut had_err = false;
    for arg in &args {
        let path_bytes = os_str_bytes(arg);
        match File::open(arg) {
            Ok(mut file) => {
                if !copy_stream(&mut file, &mut stdout, &mut buf, &path_bytes) {
                    had_err = true;
                }
            }
            Err(e) => {
                write_errno_stderr(&path_bytes, err_errno(&e));
                had_err = true;
            }
        }
    }

    process::exit(if had_err { 1 } else { 0 });
}
