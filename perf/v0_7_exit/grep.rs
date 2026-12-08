#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::env;
use std::ffi::OsStr;
use std::fs::File;
use std::io::{self, BufWriter, ErrorKind, Read, Write};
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

fn write_errno_stderr(stdout: &mut BufWriter<io::StdoutLock<'_>>, path_bytes: &[u8], errno: i32) {
    let _ = stdout.flush();
    let mut stderr = io::stderr().lock();
    let _ = stderr.write_all(b"grep: ");
    let _ = stderr.write_all(path_bytes);
    let _ = write!(stderr, ": errno {errno}\n");
}

fn contains_substr(hay: &[u8], pat: &[u8]) -> bool {
    if pat.is_empty() {
        return true;
    }
    if pat.len() > hay.len() {
        return false;
    }
    let first = pat[0];
    let last_idx = pat.len() - 1;
    let last = pat[last_idx];
    let limit = hay.len() - pat.len() + 1;
    for i in 0..limit {
        if hay[i] == first && hay[i + last_idx] == last {
            let mut ok = true;
            for j in 1..last_idx {
                if hay[i + j] != pat[j] {
                    ok = false;
                    break;
                }
            }
            if ok {
                return true;
            }
        }
    }
    false
}

fn emit_line(
    stdout: &mut BufWriter<io::StdoutLock<'_>>,
    prefix: Option<&[u8]>,
    raw_line: &[u8],
) {
    if let Some(p) = prefix {
        let _ = stdout.write_all(p);
        let _ = stdout.write_all(b":");
    }
    let _ = stdout.write_all(raw_line);
}

fn search_reader<R: Read>(
    reader: &mut R,
    buf: &mut [u8],
    carry: &mut Vec<u8>,
    pat: &[u8],
    pat_has_nl: bool,
    prefix: Option<&[u8]>,
    path_bytes: &[u8],
    stdout: &mut BufWriter<io::StdoutLock<'_>>,
    any_match: &mut bool,
    had_err: &mut bool,
) {
    carry.clear();
    loop {
        let n = match reader.read(buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => {
                write_errno_stderr(stdout, path_bytes, err_errno(&e));
                *had_err = true;
                carry.clear();
                return;
            }
        };

        let mut pos = 0usize;
        if !carry.is_empty() {
            if let Some(nl) = buf[..n].iter().position(|&b| b == b'\n') {
                carry.extend_from_slice(&buf[..=nl]);
                let content = &carry[..carry.len() - 1];
                let matched = if pat.is_empty() {
                    !carry.is_empty()
                } else if pat_has_nl {
                    false
                } else {
                    contains_substr(content, pat)
                };
                if matched {
                    *any_match = true;
                    emit_line(stdout, prefix, carry);
                }
                carry.clear();
                pos = nl + 1;
            } else {
                carry.extend_from_slice(&buf[..n]);
                continue;
            }
        }

        let slice = &buf[pos..n];
        if let Some(last_nl_rel) = slice.iter().rposition(|&b| b == b'\n') {
            let complete = &slice[..=last_nl_rel];
            if pat.is_empty() {
                if !complete.is_empty() {
                    *any_match = true;
                    if prefix.is_none() {
                        let _ = stdout.write_all(complete);
                    } else {
                        let mut ls = 0usize;
                        while ls < complete.len() {
                            let nl = complete[ls..]
                                .iter()
                                .position(|&b| b == b'\n')
                                .map_or(complete.len(), |d| ls + d + 1);
                            emit_line(stdout, prefix, &complete[ls..nl]);
                            ls = nl;
                        }
                    }
                }
            } else if !pat_has_nl {
                let mut ls = 0usize;
                while ls < complete.len() {
                    let nl = complete[ls..]
                        .iter()
                        .position(|&b| b == b'\n')
                        .map_or(complete.len() - 1, |d| ls + d);
                    let content = &complete[ls..nl];
                    if contains_substr(content, pat) {
                        *any_match = true;
                        emit_line(stdout, prefix, &complete[ls..=nl]);
                    }
                    ls = nl + 1;
                }
            }
            let rem = &slice[last_nl_rel + 1..];
            if !rem.is_empty() {
                carry.extend_from_slice(rem);
            }
        } else if !slice.is_empty() {
            carry.extend_from_slice(slice);
        }
    }

    if !carry.is_empty() {
        let matched = if pat.is_empty() {
            true
        } else if pat_has_nl {
            false
        } else {
            contains_substr(carry, pat)
        };
        if matched {
            *any_match = true;
            emit_line(stdout, prefix, carry);
        }
        carry.clear();
    }
}

fn main() {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.is_empty() {
        let _ = io::stderr().lock().write_all(b"grep: missing pattern\n");
        process::exit(2);
    }

    let pat = os_str_bytes(&args[0]).into_owned();
    let pat_has_nl = pat.contains(&b'\n');
    let files = &args[1..];
    let show_prefix = files.len() >= 2;

    let mut buf = vec![0u8; 65536];
    let mut carry = Vec::new();
    let stdout_raw = io::stdout();
    let mut stdout = BufWriter::with_capacity(65536, stdout_raw.lock());
    let mut any_match = false;
    let mut had_err = false;

    if files.is_empty() {
        let mut stdin = io::stdin().lock();
        search_reader(
            &mut stdin,
            &mut buf,
            &mut carry,
            &pat,
            pat_has_nl,
            None,
            b"-",
            &mut stdout,
            &mut any_match,
            &mut had_err,
        );
    } else {
        for arg in files {
            let path_bytes = os_str_bytes(arg);
            let prefix = if show_prefix { Some(path_bytes.as_ref()) } else { None };
            match File::open(arg) {
                Ok(mut file) => {
                    search_reader(
                        &mut file,
                        &mut buf,
                        &mut carry,
                        &pat,
                        pat_has_nl,
                        prefix,
                        &path_bytes,
                        &mut stdout,
                        &mut any_match,
                        &mut had_err,
                    );
                }
                Err(e) => {
                    write_errno_stderr(&mut stdout, &path_bytes, err_errno(&e));
                    had_err = true;
                }
            }
        }
    }

    let _ = stdout.flush();
    if had_err {
        process::exit(2);
    } else if any_match {
        process::exit(0);
    } else {
        process::exit(1);
    }
}
