//! Minimal zero-dependency cross-OS C-ABI dynamic loader for Rul Section 5d (`RLFX` v1)
//! shared libraries (`.so` on Linux, `.dylib` on macOS, `.dll` on Windows).
//!
//! All `unsafe` FFI code is strictly confined to this crate so the desktop host binary
//! (`desktop_host`) can enforce `#![forbid(unsafe_code)]`.

#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#![deny(clippy::panic)]
#![deny(clippy::indexing_slicing)]
#![deny(clippy::undocumented_unsafe_blocks)]

use std::ffi::{c_void, CString};
use std::path::Path;

/// Canonical Rul C-ABI status code: normal completion (`RUL_ABI_OK`).
pub const RUL_ABI_OK: i32 = 0;
/// Canonical Rul ISA trap code: checked integer division by zero or `i64::MIN / -1`.
pub const RUL_TRAP_INT_DIV_ERR: i32 = 72;

/// Read-only byte/element slice descriptor matching C `rul_slice_t`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RulSlice {
    /// Non-null pointer to caller-owned immutable bytes (or null when `byte_len == 0`).
    pub ptr: *const c_void,
    /// Byte length of the slice.
    pub byte_len: usize,
}

/// Mutable byte/element slice descriptor matching C `rul_slice_mut_t`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RulSliceMut {
    /// Non-null pointer to caller-owned mutable bytes (or null when `byte_len == 0`).
    pub ptr: *mut c_void,
    /// Byte length of the mutable slice.
    pub byte_len: usize,
}

/// 16-byte C-ABI return envelope matching C `rul_abi_result_t`.
///
/// Returned in `(rax, rdx)` on Linux `x86_64`, `(x0, x1)` on `AArch64` (Linux/macOS),
/// and via Win64 hidden `sret` pointer in `rcx` on `x86_64-windows`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RulAbiResult {
    /// `0` = OK, `70..=76` = isolated Rul ISA trap, `< 0` = ABI argument error.
    pub status: i32,
    /// Reserved padding (always `0`).
    pub reserved: u32,
    /// `i64` or IEEE-754 `f64` return bit pattern (`0` on `void` or trap).
    pub bits: u64,
}

impl RulAbiResult {
    /// Interprets `bits` as a signed 64-bit integer when `status == RUL_ABI_OK`.
    #[must_use]
    pub const fn as_i64(self) -> Option<i64> {
        if self.status == RUL_ABI_OK {
            Some(self.bits.cast_signed())
        } else {
            None
        }
    }
}

#[cfg(unix)]
mod os {
    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    const RTLD_NOW: c_int = 2;
    #[cfg(target_os = "macos")]
    const RTLD_LOCAL: c_int = 4;
    #[cfg(not(target_os = "macos"))]
    const RTLD_LOCAL: c_int = 0;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn dlerror() -> *const c_char;
    }

    fn last_dlerror() -> String {
        // SAFETY: `dlerror` returns either NULL or a valid NUL-terminated static C string
        // describing the most recent dynamic-loader error on this thread.
        let err = unsafe { dlerror() };
        if err.is_null() {
            "unknown dlopen/dlsym error".to_owned()
        } else {
            // SAFETY: Non-null pointer returned by `dlerror` is a valid NUL-terminated C string.
            unsafe { CStr::from_ptr(err) }
                .to_string_lossy()
                .into_owned()
        }
    }

    pub fn open_lib(path: &Path) -> Result<*mut c_void, String> {
        let c_path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| format!("library path contains interior NUL: {}", path.display()))?;
        // SAFETY: `c_path.as_ptr()` is a valid NUL-terminated path string; flags are valid POSIX `dlopen` flags.
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            return Err(format!(
                "dlopen({}) failed: {}",
                path.display(),
                last_dlerror()
            ));
        }
        Ok(handle)
    }

    pub fn lookup_sym(handle: *mut c_void, sym: &CString) -> Result<*mut c_void, String> {
        // SAFETY: `handle` is an open `dlopen` handle and `sym` is a valid NUL-terminated C string.
        let ptr = unsafe { dlsym(handle, sym.as_ptr()) };
        if ptr.is_null() {
            return Err(format!(
                "dlsym({}) failed: {}",
                sym.to_string_lossy(),
                last_dlerror()
            ));
        }
        Ok(ptr)
    }

    pub fn close_lib(handle: *mut c_void) {
        if !handle.is_null() {
            // SAFETY: `handle` was returned by `dlopen` and is closed exactly once on `Drop`.
            let _ = unsafe { dlclose(handle) };
        }
    }
}

#[cfg(windows)]
mod os {
    use std::ffi::{c_char, c_void, CString};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
        fn GetLastError() -> u32;
    }

    pub fn open_lib(path: &Path) -> Result<*mut c_void, String> {
        let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
        if wide.contains(&0) {
            return Err(format!(
                "library path contains interior NUL: {}",
                path.display()
            ));
        }
        wide.push(0);
        // SAFETY: `wide` is a valid NUL-terminated UTF-16 path buffer live for the duration of `LoadLibraryW`.
        let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
        if handle.is_null() {
            // SAFETY: `GetLastError` is always safe to call to query the calling thread's Win32 error code.
            let code = unsafe { GetLastError() };
            return Err(format!(
                "LoadLibraryW({}) failed with Win32 error {code}",
                path.display()
            ));
        }
        Ok(handle)
    }

    pub fn lookup_sym(handle: *mut c_void, sym: &CString) -> Result<*mut c_void, String> {
        // SAFETY: `handle` is an open `HMODULE` and `sym` is a valid NUL-terminated ASCII symbol name.
        let ptr = unsafe { GetProcAddress(handle, sym.as_ptr()) };
        if ptr.is_null() {
            // SAFETY: `GetLastError` is always safe to call to query the calling thread's Win32 error code.
            let code = unsafe { GetLastError() };
            return Err(format!(
                "GetProcAddress({}) failed with Win32 error {code}",
                sym.to_string_lossy()
            ));
        }
        Ok(ptr)
    }

    pub fn close_lib(handle: *mut c_void) {
        if !handle.is_null() {
            // SAFETY: `handle` was returned by `LoadLibraryW` and is freed exactly once on `Drop`.
            let _ = unsafe { FreeLibrary(handle) };
        }
    }
}

/// Safe RAII handle to a dynamically loaded Rul Section 5d (`RLFX` v1) shared library.
pub struct LoadedRulLib {
    handle: *mut c_void,
}

impl LoadedRulLib {
    /// Opens a compiled Rul `.so` / `.dylib` / `.dll` shared library from disk.
    ///
    /// # Errors
    /// Returns a diagnostic string if the OS dynamic loader fails to open the library.
    pub fn open(path: &Path) -> Result<Self, String> {
        let handle = os::open_lib(path)?;
        Ok(Self { handle })
    }

    fn resolve_raw(&self, sym: &str) -> Result<*mut c_void, String> {
        let c_sym =
            CString::new(sym).map_err(|_| format!("symbol name contains interior NUL: {sym}"))?;
        os::lookup_sym(self.handle, &c_sym)
    }

    /// Invokes a Rul C-ABI export with signature `(i64, i64) -> rul_abi_result_t`.
    ///
    /// # Errors
    /// Returns an error if `sym` cannot be resolved in the loaded shared library.
    pub fn call_i64_i64(&self, sym: &str, a: i64, b: i64) -> Result<RulAbiResult, String> {
        let raw = self.resolve_raw(sym)?;
        // SAFETY: The caller requests a Rul Section 5d `RLFX` export matching
        // `rul_abi_result_t sym(int64_t, int64_t)` which executes inside a trap-isolated
        // Rul landing pad returning `RulAbiResult` by value according to the platform C ABI.
        let func: extern "C" fn(i64, i64) -> RulAbiResult = unsafe { std::mem::transmute(raw) };
        Ok(func(a, b))
    }

    /// Invokes a Rul C-ABI export with signature `(buf_ro, buf_mut) -> rul_abi_result_t`.
    ///
    /// # Errors
    /// Returns an error if `sym` cannot be resolved in the loaded shared library.
    pub fn call_buf_ro_buf_mut(
        &self,
        sym: &str,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<RulAbiResult, String> {
        let raw = self.resolve_raw(sym)?;
        let s_in = RulSlice {
            ptr: input.as_ptr().cast::<c_void>(),
            byte_len: input.len(),
        };
        let mut s_out = RulSliceMut {
            ptr: output.as_mut_ptr().cast::<c_void>(),
            byte_len: output.len(),
        };
        // SAFETY: `s_in` and `s_out` point to disjoint live Rust slices (`&[u8]` and `&mut [u8]`)
        // for the full duration of the C-ABI call, matching `rul_abi_result_t sym(const rul_slice_t *, rul_slice_mut_t *)`.
        let func: extern "C" fn(*const RulSlice, *mut RulSliceMut) -> RulAbiResult =
            unsafe { std::mem::transmute(raw) };
        Ok(func(&raw const s_in, &raw mut s_out))
    }

    /// Invokes a Rul C-ABI export with signature `(buf_ro, buf_mut, i64) -> rul_abi_result_t`.
    ///
    /// # Errors
    /// Returns an error if `sym` cannot be resolved in the loaded shared library.
    pub fn call_buf_ro_buf_mut_i64(
        &self,
        sym: &str,
        input: &[u8],
        output: &mut [u8],
        arg: i64,
    ) -> Result<RulAbiResult, String> {
        let raw = self.resolve_raw(sym)?;
        let s_in = RulSlice {
            ptr: input.as_ptr().cast::<c_void>(),
            byte_len: input.len(),
        };
        let mut s_out = RulSliceMut {
            ptr: output.as_mut_ptr().cast::<c_void>(),
            byte_len: output.len(),
        };
        // SAFETY: `s_in` and `s_out` point to disjoint live Rust slices (`&[u8]` and `&mut [u8]`)
        // for the full duration of the C-ABI call, matching
        // `rul_abi_result_t sym(const rul_slice_t *, rul_slice_mut_t *, int64_t)`.
        let func: extern "C" fn(*const RulSlice, *mut RulSliceMut, i64) -> RulAbiResult =
            unsafe { std::mem::transmute(raw) };
        Ok(func(&raw const s_in, &raw mut s_out, arg))
    }
}

impl Drop for LoadedRulLib {
    fn drop(&mut self) {
        os::close_lib(self.handle);
        self.handle = std::ptr::null_mut();
    }
}

#[cfg(test)]
mod tests {
    use super::{
        LoadedRulLib, RulAbiResult, RulSlice, RulSliceMut, RUL_ABI_OK, RUL_TRAP_INT_DIV_ERR,
    };
    use std::path::Path;

    #[test]
    fn test_rul_abi_struct_layouts_match_c_header() {
        assert_eq!(std::mem::size_of::<RulAbiResult>(), 16);
        assert_eq!(std::mem::align_of::<RulAbiResult>(), 8);
        assert_eq!(std::mem::size_of::<RulSlice>(), 16);
        assert_eq!(std::mem::size_of::<RulSliceMut>(), 16);

        let ok = RulAbiResult {
            status: RUL_ABI_OK,
            reserved: 0,
            bits: (-42_i64).cast_unsigned(),
        };
        assert_eq!(ok.as_i64(), Some(-42));

        let trap = RulAbiResult {
            status: RUL_TRAP_INT_DIV_ERR,
            reserved: 0,
            bits: 0,
        };
        assert_eq!(trap.as_i64(), None);
    }

    #[test]
    fn test_open_missing_library_fails_closed() {
        let res = LoadedRulLib::open(Path::new("/nonexistent_rul_v12_library_path.so"));
        assert!(res.is_err());
    }
}
