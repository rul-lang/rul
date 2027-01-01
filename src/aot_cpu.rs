//! Deploy-time target CPU profiles, safe host capability detection, and AOT compilation options.
//!
//! Keeps `.rl v1.0` completely frozen while allowing `rul build` and `rul run` to opt into
//! static host-CPU specialization (`--target-cpu=native` or explicit microarchitecture profiles).
//! Default compilation uses [`TargetCpu::Baseline`] with all static specializations disabled,
//! producing identical portable binaries to baseline builds.

use std::fmt;

use crate::aot::AotTarget;

/// Target CPU specialization profile for native AOT code generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TargetCpu {
    /// Portable baseline codegen (default): emits identical portable binaries with runtime dispatch
    /// where applicable and zero host-specific static assumptions.
    #[default]
    Baseline,
    /// Detect the host CPU's supported ISA extensions at compile time and emit direct hardware
    /// instructions. Fail-closed when cross-compiling (`target != AotTarget::host()`).
    Native,
    /// Explicit `x86-64-v3` microarchitecture profile (`AVX2`, `BMI1`, `BMI2`, `SSSE3`, `SSE4.1`,
    /// `POPCNT`, `LZCNT`; without `SHA-NI` or `AVX-512`).
    X86_64V3,
    /// Explicit `x86-64-v3+sha` microarchitecture profile (`x86-64-v3` plus `SHA-NI`).
    X86_64V3Sha,
    /// Explicit `x86-64-v4` microarchitecture profile (`x86-64-v3` plus `AVX-512F/BW/VL`).
    X86_64V4,
    /// Explicit `x86-64-v4+sha` microarchitecture profile (`x86-64-v4` plus `SHA-NI`).
    X86_64V4Sha,
    /// Explicit `armv8.2-a+crypto` AArch64 profile (`NEON`, `ARMv8 SHA2 Crypto`, `CRC32`, `LSE`).
    Armv82ACrypto,
}

impl TargetCpu {
    /// Parses a CLI/API target CPU profile string (case-insensitive).
    ///
    /// # Errors
    /// Returns a human-readable diagnostic if `raw` does not name a supported profile.
    pub fn parse(raw: &str) -> Result<Self, String> {
        if raw.eq_ignore_ascii_case("baseline") || raw.eq_ignore_ascii_case("portable") {
            Ok(Self::Baseline)
        } else if raw.eq_ignore_ascii_case("native") {
            Ok(Self::Native)
        } else if raw.eq_ignore_ascii_case("x86-64-v3") || raw.eq_ignore_ascii_case("x86_64-v3") {
            Ok(Self::X86_64V3)
        } else if raw.eq_ignore_ascii_case("x86-64-v3+sha")
            || raw.eq_ignore_ascii_case("x86_64-v3+sha")
            || raw.eq_ignore_ascii_case("x86-64-v3+shani")
        {
            Ok(Self::X86_64V3Sha)
        } else if raw.eq_ignore_ascii_case("x86-64-v4") || raw.eq_ignore_ascii_case("x86_64-v4") {
            Ok(Self::X86_64V4)
        } else if raw.eq_ignore_ascii_case("x86-64-v4+sha")
            || raw.eq_ignore_ascii_case("x86_64-v4+sha")
            || raw.eq_ignore_ascii_case("x86-64-v4+shani")
        {
            Ok(Self::X86_64V4Sha)
        } else if raw.eq_ignore_ascii_case("armv8.2-a+crypto")
            || raw.eq_ignore_ascii_case("armv8-a+crypto")
        {
            Ok(Self::Armv82ACrypto)
        } else {
            Err(format!(
                "unknown target CPU `{raw}` (expected `baseline`/`portable`, `native`, `x86-64-v3`, `x86-64-v3+sha`, `x86-64-v4`, `x86-64-v4+sha`, or `armv8.2-a+crypto`)"
            ))
        }
    }

    /// Returns the canonical lowercase profile identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Native => "native",
            Self::X86_64V3 => "x86-64-v3",
            Self::X86_64V3Sha => "x86-64-v3+sha",
            Self::X86_64V4 => "x86-64-v4",
            Self::X86_64V4Sha => "x86-64-v4+sha",
            Self::Armv82ACrypto => "armv8.2-a+crypto",
        }
    }

    /// Resolves this profile into concrete static [`AotCpuFeatures`] for `target`.
    ///
    /// Fails closed when:
    /// - `Self::Native` is requested for a cross-compile target (`target != AotTarget::host()`), or
    ///   on an unsupported host architecture (e.g. `wasm32`).
    /// - An explicit x86_64 profile is combined with an AArch64 target (or vice versa).
    ///
    /// # Errors
    /// Returns a human-readable error message on any target/profile mismatch.
    pub fn resolve_features(self, target: AotTarget) -> Result<AotCpuFeatures, String> {
        match self {
            Self::Baseline => Ok(AotCpuFeatures::baseline()),
            Self::Native => {
                let host = AotTarget::host();
                if target != host {
                    return Err(format!(
                        "`--target-cpu=native` cannot be used when cross-compiling (host target is `{host}`, requested target is `{target}`); pass `baseline` or an explicit profile for `{target}`"
                    ));
                }
                AotCpuFeatures::detect_host_checked(target)
            }
            Self::X86_64V3 => {
                if !target.is_x86_64() {
                    return Err(format!(
                        "target CPU profile `{}` requires an x86_64 target, got `{target}`",
                        self.as_str()
                    ));
                }
                Ok(AotCpuFeatures::x86_64_v3())
            }
            Self::X86_64V3Sha => {
                if !target.is_x86_64() {
                    return Err(format!(
                        "target CPU profile `{}` requires an x86_64 target, got `{target}`",
                        self.as_str()
                    ));
                }
                Ok(AotCpuFeatures {
                    sha_ni: true,
                    ..AotCpuFeatures::x86_64_v3()
                })
            }
            Self::X86_64V4 => {
                if !target.is_x86_64() {
                    return Err(format!(
                        "target CPU profile `{}` requires an x86_64 target, got `{target}`",
                        self.as_str()
                    ));
                }
                Ok(AotCpuFeatures::x86_64_v4())
            }
            Self::X86_64V4Sha => {
                if !target.is_x86_64() {
                    return Err(format!(
                        "target CPU profile `{}` requires an x86_64 target, got `{target}`",
                        self.as_str()
                    ));
                }
                Ok(AotCpuFeatures {
                    sha_ni: true,
                    ..AotCpuFeatures::x86_64_v4()
                })
            }
            Self::Armv82ACrypto => {
                if !target.is_aarch64() {
                    return Err(format!(
                        "target CPU profile `{}` requires an AArch64 target, got `{target}`",
                        self.as_str()
                    ));
                }
                Ok(AotCpuFeatures::armv8_2a_crypto())
            }
        }
    }
}

impl fmt::Display for TargetCpu {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Static CPU ISA capability set assumed available on the target deployment machine.
///
/// When all fields are `false` ([`AotCpuFeatures::baseline()`]), code generation emits the
/// portable baseline binary with runtime dispatch where applicable.
#[expect(
    clippy::struct_excessive_bools,
    reason = "explicit flat ISA feature flags keep AOT codegen checks branch-clear and serde-free"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AotCpuFeatures {
    /// `x86_64` AVX (256-bit floating-point SIMD).
    pub avx: bool,
    /// `x86_64` AVX2 (256-bit integer SIMD).
    pub avx2: bool,
    /// `x86_64` BMI1 (`tzcnt`, `andn`, `blsi`, `blsr`).
    pub bmi1: bool,
    /// `x86_64` BMI2 (`rorx`, `shlx`, `shrx`, `sarx`).
    pub bmi2: bool,
    /// `x86_64` FMA3 (`vfmadd*`). Without it `Opcode::Fma` checks the CPU at run time.
    pub fma: bool,
    /// `x86_64` SHA-NI (`sha256rnds2`, `sha256msg1`, `sha256msg2`).
    pub sha_ni: bool,
    /// `x86_64` SSSE3 (`palignr`, `pshufb`).
    pub ssse3: bool,
    /// `x86_64` SSE4.1 (`pinsrd`, `pextrd`).
    pub sse4_1: bool,
    /// `x86_64` `POPCNT`.
    pub popcnt: bool,
    /// `x86_64` `LZCNT`.
    pub lzcnt: bool,
    /// `x86_64` AVX-512 Foundation (`AVX512F`).
    pub avx512f: bool,
    /// `x86_64` AVX-512 Byte and Word (`AVX512BW`).
    pub avx512bw: bool,
    /// `x86_64` AVX-512 Vector Length Extensions (`AVX512VL`).
    pub avx512vl: bool,
    /// `AArch64` Advanced SIMD (`NEON`).
    pub arm_neon: bool,
    /// `AArch64` ARMv8 SHA-256 Crypto extensions (`sha256h`, `sha256h2`, `sha256su0`, `sha256su1`).
    pub arm_sha2: bool,
    /// `AArch64` CRC32 instructions.
    pub arm_crc: bool,
    /// `AArch64` Large System Extensions (atomic LSE).
    pub arm_lse: bool,
}

impl AotCpuFeatures {
    /// Returns the portable baseline feature set (all static specializations disabled).
    #[must_use]
    pub const fn baseline() -> Self {
        Self {
            avx: false,
            avx2: false,
            bmi1: false,
            bmi2: false,
            fma: false,
            sha_ni: false,
            ssse3: false,
            sse4_1: false,
            popcnt: false,
            lzcnt: false,
            avx512f: false,
            avx512bw: false,
            avx512vl: false,
            arm_neon: false,
            arm_sha2: false,
            arm_crc: false,
            arm_lse: false,
        }
    }

    /// Returns the standard `x86-64-v3` static feature set.
    #[must_use]
    pub const fn x86_64_v3() -> Self {
        Self {
            avx: true,
            avx2: true,
            bmi1: true,
            bmi2: true,
            fma: true,
            ssse3: true,
            sse4_1: true,
            popcnt: true,
            lzcnt: true,
            ..Self::baseline()
        }
    }

    /// Returns the standard `x86-64-v4` static feature set (`x86-64-v3` + `AVX512F/BW/VL`).
    #[must_use]
    pub const fn x86_64_v4() -> Self {
        Self {
            avx512f: true,
            avx512bw: true,
            avx512vl: true,
            ..Self::x86_64_v3()
        }
    }

    /// Returns the `armv8.2-a+crypto` static feature set.
    #[must_use]
    pub const fn armv8_2a_crypto() -> Self {
        Self {
            arm_neon: true,
            arm_sha2: true,
            arm_crc: true,
            arm_lse: true,
            ..Self::baseline()
        }
    }

    /// Safely detects the host CPU's ISA features using 100% safe `std::arch` macros
    /// (`#![forbid(unsafe_code)]`, zero external crates).
    ///
    /// Returns [`Self::baseline()`] on host architectures other than `x86_64` and `aarch64`.
    #[must_use]
    pub fn detect_host() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                avx: std::arch::is_x86_feature_detected!("avx"),
                avx2: std::arch::is_x86_feature_detected!("avx2"),
                bmi1: std::arch::is_x86_feature_detected!("bmi1"),
                bmi2: std::arch::is_x86_feature_detected!("bmi2"),
                fma: std::arch::is_x86_feature_detected!("fma"),
                sha_ni: std::arch::is_x86_feature_detected!("sha"),
                ssse3: std::arch::is_x86_feature_detected!("ssse3"),
                sse4_1: std::arch::is_x86_feature_detected!("sse4.1"),
                popcnt: std::arch::is_x86_feature_detected!("popcnt"),
                lzcnt: std::arch::is_x86_feature_detected!("lzcnt"),
                avx512f: std::arch::is_x86_feature_detected!("avx512f"),
                avx512bw: std::arch::is_x86_feature_detected!("avx512bw"),
                avx512vl: std::arch::is_x86_feature_detected!("avx512vl"),
                ..Self::baseline()
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self {
                arm_neon: std::arch::is_aarch64_feature_detected!("neon"),
                arm_sha2: std::arch::is_aarch64_feature_detected!("sha2"),
                arm_crc: std::arch::is_aarch64_feature_detected!("crc"),
                arm_lse: std::arch::is_aarch64_feature_detected!("lse"),
                ..Self::baseline()
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self::baseline()
        }
    }

    /// Detects host CPU features for `--target-cpu=native`, failing closed on unsupported hosts.
    fn detect_host_checked(target: AotTarget) -> Result<Self, String> {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            let feats = Self::detect_host();
            feats.validate_for_target(target)?;
            Ok(feats)
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Err(format!(
                "`--target-cpu=native` is not supported on this host architecture (target `{target}`); pass `baseline` or an explicit profile"
            ))
        }
    }

    /// Returns `true` when any `x86_64` feature flag is set.
    #[must_use]
    pub const fn has_any_x86_64(self) -> bool {
        self.avx
            || self.avx2
            || self.bmi1
            || self.bmi2
            || self.fma
            || self.sha_ni
            || self.ssse3
            || self.sse4_1
            || self.popcnt
            || self.lzcnt
            || self.avx512f
            || self.avx512bw
            || self.avx512vl
    }

    /// Returns `true` when any `AArch64` feature flag is set.
    #[must_use]
    pub const fn has_any_aarch64(self) -> bool {
        self.arm_neon || self.arm_sha2 || self.arm_crc || self.arm_lse
    }

    /// Returns `true` when no static specialization flags are enabled.
    #[must_use]
    pub const fn is_baseline(self) -> bool {
        !self.has_any_x86_64() && !self.has_any_aarch64()
    }

    /// Validates that all enabled feature flags belong to `target`'s architecture.
    ///
    /// # Errors
    /// Returns an error if `x86_64` flags are set for an `AArch64` target or vice versa.
    pub fn validate_for_target(self, target: AotTarget) -> Result<(), String> {
        if target.is_x86_64() && self.has_any_aarch64() {
            return Err(format!(
                "AArch64 CPU features (`{}`) are incompatible with x86_64 target `{target}`",
                self.canonical_summary()
            ));
        }
        if target.is_aarch64() && self.has_any_x86_64() {
            return Err(format!(
                "x86_64 CPU features (`{}`) are incompatible with AArch64 target `{target}`",
                self.canonical_summary()
            ));
        }
        Ok(())
    }

    /// Returns `true` when static x86_64 SHA-NI can be emitted without runtime dispatch.
    ///
    /// Note that Rul's SHA-NI emitter also relies on `SSSE3` (`palignr`) and `SSE4.1` (`pinsrd`/`pextrd`),
    /// which every x86_64 CPU implementing SHA-NI supports; requiring `sha_ni` explicitly while
    /// checking that host/profile sets `sha_ni` keeps the gate clean and deterministic.
    #[must_use]
    pub const fn static_x86_sha_ni(self) -> bool {
        self.sha_ni
    }

    /// Returns a deterministic, sorted comma-separated list of enabled feature names,
    /// or `"baseline"` when all flags are false.
    #[must_use]
    pub fn canonical_summary(self) -> String {
        let mut names: Vec<&'static str> = Vec::with_capacity(17);
        if self.arm_crc {
            names.push("arm_crc");
        }
        if self.arm_lse {
            names.push("arm_lse");
        }
        if self.arm_neon {
            names.push("arm_neon");
        }
        if self.arm_sha2 {
            names.push("arm_sha2");
        }
        if self.avx {
            names.push("avx");
        }
        if self.avx2 {
            names.push("avx2");
        }
        if self.avx512bw {
            names.push("avx512bw");
        }
        if self.avx512f {
            names.push("avx512f");
        }
        if self.avx512vl {
            names.push("avx512vl");
        }
        if self.bmi1 {
            names.push("bmi1");
        }
        if self.bmi2 {
            names.push("bmi2");
        }
        if self.fma {
            names.push("fma");
        }
        if self.lzcnt {
            names.push("lzcnt");
        }
        if self.popcnt {
            names.push("popcnt");
        }
        if self.sha_ni {
            names.push("sha_ni");
        }
        if self.sse4_1 {
            names.push("sse4.1");
        }
        if self.ssse3 {
            names.push("ssse3");
        }
        if names.is_empty() {
            "baseline".to_owned()
        } else {
            names.join(",")
        }
    }
}

impl fmt::Display for AotCpuFeatures {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.canonical_summary())
    }
}

/// Complete options controlling native AOT compilation target and CPU specialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AotCompileOptions {
    /// Target OS/architecture binary format (`x86_64`, `aarch64`, `aarch64-macos`, `x86_64-windows`).
    pub target: AotTarget,
    /// Target CPU specialization profile (defaults to [`TargetCpu::Baseline`]).
    pub target_cpu: TargetCpu,
    /// Optional explicit CPU feature override (takes precedence over `target_cpu` when `Some`,
    /// still validated against `target`). Useful for deterministic cross-platform testing.
    pub cpu_features_override: Option<AotCpuFeatures>,
}

impl Default for AotCompileOptions {
    fn default() -> Self {
        Self::for_target(AotTarget::host())
    }
}

impl AotCompileOptions {
    /// Creates portable baseline compilation options for `target`.
    #[must_use]
    pub const fn for_target(target: AotTarget) -> Self {
        Self {
            target,
            target_cpu: TargetCpu::Baseline,
            cpu_features_override: None,
        }
    }

    /// Creates compilation options for `target` with `target_cpu`.
    #[must_use]
    pub const fn with_target_cpu(target: AotTarget, target_cpu: TargetCpu) -> Self {
        Self {
            target,
            target_cpu,
            cpu_features_override: None,
        }
    }

    /// Creates compilation options with an explicit [`AotCpuFeatures`] override.
    #[must_use]
    pub const fn with_features(
        target: AotTarget,
        target_cpu: TargetCpu,
        features: AotCpuFeatures,
    ) -> Self {
        Self {
            target,
            target_cpu,
            cpu_features_override: Some(features),
        }
    }

    /// Resolves and validates the effective [`AotCpuFeatures`] for `self.target`.
    ///
    /// # Errors
    /// Returns a human-readable error if the profile or feature override is incompatible with `self.target`.
    pub fn resolve_features(self) -> Result<AotCpuFeatures, String> {
        if let Some(features) = self.cpu_features_override {
            features.validate_for_target(self.target)?;
            Ok(features)
        } else {
            self.target_cpu.resolve_features(self.target)
        }
    }
}

/// Formats a 32-byte SHA-256 digest as a deterministic 64-character lowercase hexadecimal string.
#[must_use]
pub fn format_sha256_hex(digest: &[u8; 32]) -> String {
    #[inline]
    const fn nibble_to_hex(n: u8) -> u8 {
        if n < 10 {
            b'0' + n
        } else {
            b'a' + (n - 10)
        }
    }
    let mut out = String::with_capacity(64);
    for &b in digest {
        out.push(char::from(nibble_to_hex(b >> 4)));
        out.push(char::from(nibble_to_hex(b & 0x0F)));
    }
    out
}
