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

const MAX_EXACT_F64_INT: i64 = 9_007_199_254_740_992; // 2^53

fn err_errno(err: &io::Error) -> i32 {
    err.raw_os_error().unwrap_or(5)
}

fn write_errno_stderr(path_bytes: &[u8], errno: i32) {
    let mut stderr = io::stderr().lock();
    let _ = stderr.write_all(b"csv_agg: ");
    let _ = stderr.write_all(path_bytes);
    let _ = write!(stderr, ": errno {errno}\n");
}

fn fail_malformed(line_no: u64) -> ! {
    let _ = write!(io::stderr().lock(), "csv_agg: malformed line {line_no}\n");
    process::exit(1);
}

fn fmt_cents(cents: i64) -> String {
    let neg = cents < 0;
    let abs_c = if neg { -cents } else { cents };
    let dollars = abs_c / 100;
    let rem = abs_c % 100;
    if neg {
        format!("-{dollars}.{rem:02}")
    } else {
        format!("{dollars}.{rem:02}")
    }
}

fn parse_row(line: &[u8]) -> Option<(bool, i64, i64)> {
    let mut p = 0usize;
    let n = line.len();
    if p >= n {
        return None;
    }

    // Field 1: signed integer id
    if line[p] == b'-' {
        p += 1;
    }
    let mut id_digits = 0usize;
    while p < n && line[p].is_ascii_digit() {
        id_digits += 1;
        p += 1;
    }
    if id_digits == 0 || p >= n || line[p] != b',' {
        return None;
    }
    p += 1;

    // Field 2: flag in {'0', '1'}
    if p + 1 >= n || line[p + 1] != b',' {
        return None;
    }
    let flag = match line[p] {
        b'0' => false,
        b'1' => true,
        _ => return None,
    };
    p += 2;

    // Field 3: signed/unsigned price with optional .D or .DD -> integer cents
    if p >= n {
        return None;
    }
    let neg = if line[p] == b'-' {
        p += 1;
        true
    } else {
        false
    };
    let mut dollars = 0i64;
    let mut p_digits = 0usize;
    while p < n && line[p].is_ascii_digit() {
        if dollars > 9_007_199_254_740 {
            return None;
        }
        dollars = dollars * 10 + i64::from(line[p] - b'0');
        p_digits += 1;
        p += 1;
    }
    if p_digits == 0 || p >= n {
        return None;
    }
    let frac = if line[p] == b'.' {
        p += 1;
        if p >= n || !line[p].is_ascii_digit() {
            return None;
        }
        let d1 = i64::from(line[p] - b'0');
        p += 1;
        if p >= n {
            return None;
        }
        if line[p] == b',' {
            p += 1;
            d1 * 10
        } else if line[p].is_ascii_digit() {
            let d2 = i64::from(line[p] - b'0');
            p += 1;
            if p >= n || line[p] != b',' {
                return None;
            }
            p += 1;
            d1 * 10 + d2
        } else {
            return None;
        }
    } else if line[p] == b',' {
        p += 1;
        0
    } else {
        return None;
    };
    let abs_cents = dollars * 100 + frac;
    if abs_cents > MAX_EXACT_F64_INT {
        return None;
    }
    let cents = if neg { -abs_cents } else { abs_cents };

    // Field 4: non-negative integer qty
    let mut qty = 0i64;
    let mut q_digits = 0usize;
    while p < n {
        let c = line[p];
        if !c.is_ascii_digit() {
            return None;
        }
        if qty > 900_719_925_474_099 {
            return None;
        }
        qty = qty * 10 + i64::from(c - b'0');
        q_digits += 1;
        p += 1;
    }
    if q_digits == 0 || qty > MAX_EXACT_F64_INT {
        return None;
    }

    Some((flag, cents, qty))
}

fn main() {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.len() != 1 {
        let _ = io::stderr()
            .lock()
            .write_all(b"csv_agg: usage: csv_agg <file.csv>\n");
        process::exit(2);
    }

    let path_os = &args[0];
    let path_bytes = os_str_bytes(path_os);
    let mut file = match File::open(path_os) {
        Ok(f) => f,
        Err(e) => {
            write_errno_stderr(&path_bytes, err_errno(&e));
            process::exit(1);
        }
    };

    let mut readbuf = vec![0u8; 131_072];
    let mut carry_len = 0usize;
    let mut line_no = 1u64;
    let mut got_header = false;

    let mut prices: Vec<f64> = Vec::with_capacity(4096);
    let mut qtys: Vec<f64> = Vec::with_capacity(4096);
    let mut flags: Vec<bool> = Vec::with_capacity(4096);

    loop {
        if readbuf.len() < carry_len + 65536 {
            readbuf.resize(carry_len + 65536, 0);
        }
        let nr = match file.read(&mut readbuf[carry_len..carry_len + 65536]) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => {
                write_errno_stderr(&path_bytes, err_errno(&e));
                process::exit(1);
            }
        };

        let total = carry_len + nr;
        let mut pos = 0usize;
        while pos < total {
            let Some(rel_nl) = readbuf[pos..total].iter().position(|&b| b == b'\n') else {
                break;
            };
            let nl = pos + rel_nl;
            let le = if nl > pos && readbuf[nl - 1] == b'\r' {
                nl - 1
            } else {
                nl
            };
            let line = &readbuf[pos..le];
            if line_no == 1 {
                if line != b"id,flag,price,qty" {
                    fail_malformed(1);
                }
                got_header = true;
            } else if let Some((flag, cents, qty)) = parse_row(line) {
                prices.push(cents as f64);
                qtys.push(qty as f64);
                flags.push(flag);
            } else {
                fail_malformed(line_no);
            }
            line_no += 1;
            pos = nl + 1;
        }

        let rem = total - pos;
        if rem > 0 && pos > 0 {
            readbuf.copy_within(pos..total, 0);
        }
        carry_len = rem;
    }

    if carry_len > 0 {
        let le = if readbuf[carry_len - 1] == b'\r' {
            carry_len - 1
        } else {
            carry_len
        };
        let line = &readbuf[..le];
        if line_no == 1 {
            if line != b"id,flag,price,qty" {
                fail_malformed(1);
            }
            got_header = true;
        } else if let Some((flag, cents, qty)) = parse_row(line) {
            prices.push(cents as f64);
            qtys.push(qty as f64);
            flags.push(flag);
        } else {
            fail_malformed(line_no);
        }
    }

    if !got_header {
        fail_malformed(1);
    }

    let n = prices.len();
    if n == 0 {
        let _ = io::stdout()
            .lock()
            .write_all(b"rows=0 active_rev=0.00 min_price=0.00 max_price=0.00\n");
        process::exit(0);
    }

    let mut revs = vec![0.0_f64; n];
    let mut acc = [0.0_f64; 8];
    let mut min_p = f64::INFINITY;
    let mut max_p = f64::NEG_INFINITY;
    for i in 0..n {
        let p = prices[i];
        let act = if flags[i] { p * qtys[i] } else { 0.0 };
        revs[i] = act;
        acc[i & 7] += act;
        if p < min_p {
            min_p = p;
        }
        if p > max_p {
            max_p = p;
        }
    }
    let active_rev = (((acc[0] + acc[1]) + (acc[2] + acc[3])) + (acc[4] + acc[5]))
        + (acc[6] + acc[7]);
    // Prevent dead-store elimination of `revs` so the columnar materialization matches `RegionColumnStore`.
    let _ = std::hint::black_box(revs.last());

    let out = format!(
        "rows={n} active_rev={} min_price={} max_price={}\n",
        fmt_cents(active_rev as i64),
        fmt_cents(min_p as i64),
        fmt_cents(max_p as i64),
    );
    let _ = io::stdout().lock().write_all(out.as_bytes());
    process::exit(0);
}
