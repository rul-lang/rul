//! Confirmation-Gated Dual-Target GitHub Issue Reporter (`rul_report_issue` & `rul report-issue`).
//!
//! Shares routing, GitHub repository validation, unverified-program triage, secret & home-path
//! redaction, deterministic 64-bit FNV-1a fingerprinting, stateless payload-bound confirmation
//! tokens, and bounded `git` / `gh` CLI subprocess execution between `rul-mcp` and `rul`.

#[cfg(any(windows, test))]
use std::ffi::OsStr;
use std::fmt::{self, Write as _};
use std::io::{Read, Write};
#[cfg(any(windows, test))]
use std::path::Component;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::bytecode::RulProgram;
use crate::diagnostics::{
    diagnose_format_error, diagnose_rul_error, diagnose_verify_error, escape_json_string,
    StructuredDiagnostic,
};
use crate::suite10::{load_rl_file, SuiteError};
use crate::transpiler::{assemble_rul, program_to_rul};
use crate::verifier::{verify_module, verify_program, verify_shared_library};

/// Official upstream Rul toolchain GitHub repository (`owner/name`).
pub const RUL_UPSTREAM_REPO: &str = "rul-lang/rul";

/// Maximum accepted character length for raw issue titles before category prefixing.
pub const MAX_ISSUE_TITLE_CHARS: usize = 200;

/// Maximum accepted character length for final formatted GitHub issue titles.
pub const MAX_GITHUB_ISSUE_TITLE_CHARS: usize = 256;

/// Maximum accepted byte length for `summary`, `expected`, `actual`, and `diagnostic_or_log`.
pub const MAX_ISSUE_TEXT_BYTES: usize = 8_192;

/// Maximum accepted byte length for inline `rul_source` and decompiled `rl_path`/`rl_hex` reproducer text.
pub const MAX_ISSUE_RUL_SOURCE_BYTES: usize = 32_768;

/// Maximum accepted character length for the final rendered GitHub issue Markdown body.
pub const MAX_GITHUB_ISSUE_BODY_CHARS: usize = 65_536;

/// Maximum accepted decoded byte length for `rl_hex` (`512 KiB`).
pub const MAX_ISSUE_RL_HEX_BYTES: usize = 524_288;

/// Maximum bytes read from any single subprocess `stdout` or `stderr` stream (`64 KiB`).
pub const MAX_SUBPROCESS_OUTPUT_BYTES: usize = 65_536;

const FNV_OFFSET_BASIS_64: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME_64: u64 = 0x0100_0000_01b3;

const PROMPT_USER_CONFIRMATION: &str = "Show target_repo, title, duplicate_issues, and markdown_body to the user and ask for explicit confirmation before calling rul_report_issue with action='submit', user_confirmed=true, and this exact confirm_token.";

/// Issue workflow action (`preview` or `submit`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IssueAction {
    /// Draft sanitized issue, check duplicates if `gh` is available, and return a `confirm_token`.
    Preview,
    /// Verify explicit confirmation, `confirm_token`, and duplicate check before invoking `gh issue create`.
    Submit,
}

impl IssueAction {
    /// Parses an optional MCP action string (defaults to [`IssueAction::Preview`]).
    ///
    /// # Errors
    /// Returns an error message when an unknown action value is supplied.
    pub fn parse(raw: Option<&str>) -> Result<Self, String> {
        match raw {
            None | Some("preview") => Ok(Self::Preview),
            Some("submit") => Ok(Self::Submit),
            Some(other) => Err(format!(
                "Invalid 'action' argument '{other}' (expected 'preview' or 'submit')"
            )),
        }
    }

    /// Returns the canonical string identifier for this action.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Preview => "preview",
            Self::Submit => "submit",
        }
    }
}

/// Issue destination routing policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IssueTarget {
    /// Route toolchain categories to `rul-lang/rul` and project categories to `current_project`.
    Auto,
    /// Explicitly target the upstream Rul toolchain repository (`rul-lang/rul`).
    RulUpstream,
    /// Explicitly target the active application's GitHub repository.
    CurrentProject,
}

impl IssueTarget {
    /// Parses an optional MCP target string (defaults to [`IssueTarget::Auto`]).
    ///
    /// # Errors
    /// Returns an error message when an unknown target value is supplied.
    pub fn parse(raw: Option<&str>) -> Result<Self, String> {
        match raw {
            None | Some("auto") => Ok(Self::Auto),
            Some("rul_upstream") => Ok(Self::RulUpstream),
            Some("current_project") => Ok(Self::CurrentProject),
            Some(other) => Err(format!(
                "Invalid 'target' argument '{other}' (expected 'auto', 'rul_upstream', or 'current_project')"
            )),
        }
    }

    /// Parses a CLI `--target` argument (`auto`, `rul` / `rul_upstream`, `project` / `current_project`).
    ///
    /// # Errors
    /// Returns an error message when an unknown target value is supplied.
    pub fn parse_cli(raw: &str) -> Result<Self, String> {
        match raw {
            "auto" => Ok(Self::Auto),
            "rul" | "rul_upstream" => Ok(Self::RulUpstream),
            "project" | "current_project" => Ok(Self::CurrentProject),
            other => Err(format!(
                "Invalid '--target' argument '{other}' (expected 'auto', 'rul', or 'project')"
            )),
        }
    }

    /// Returns the canonical MCP string identifier for this target.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::RulUpstream => "rul_upstream",
            Self::CurrentProject => "current_project",
        }
    }
}

/// Supported issue classification categories driving auto-routing and triage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IssueCategory {
    /// Tier 0 vs Tier 1/2/AOT execution discrepancy.
    DifferentialMismatch,
    /// Native AOT code generation or emission failure on a verified program.
    AotCodegenError,
    /// Internal verified module linker defect (e.g. `RUL-E088` `LinkedVerifyFailed`).
    LinkerInternalError,
    /// Binary `.rl` <-> `.rul` lossless roundtrip discrepancy.
    RoundtripMismatch,
    /// Defect inside an embedded `stdlib/*.rul` module.
    StdlibBug,
    /// Runtime error in a downstream user application.
    ProjectRuntimeError,
    /// Failing test in a downstream user application.
    ProjectTestFailure,
    /// Application logic defect in a downstream user project.
    ProjectLogicBug,
}

impl IssueCategory {
    /// Parses a category string into [`IssueCategory`].
    ///
    /// # Errors
    /// Returns an error message when an unknown category is supplied.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "differential_mismatch" => Ok(Self::DifferentialMismatch),
            "aot_codegen_error" => Ok(Self::AotCodegenError),
            "linker_internal_error" => Ok(Self::LinkerInternalError),
            "roundtrip_mismatch" => Ok(Self::RoundtripMismatch),
            "stdlib_bug" => Ok(Self::StdlibBug),
            "project_runtime_error" => Ok(Self::ProjectRuntimeError),
            "project_test_failure" => Ok(Self::ProjectTestFailure),
            "project_logic_bug" => Ok(Self::ProjectLogicBug),
            other => Err(format!(
                "Invalid 'category' argument '{other}' (expected one of: 'differential_mismatch', 'aot_codegen_error', 'linker_internal_error', 'roundtrip_mismatch', 'stdlib_bug', 'project_runtime_error', 'project_test_failure', 'project_logic_bug')"
            )),
        }
    }

    /// Returns the canonical snake_case string identifier for this category.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DifferentialMismatch => "differential_mismatch",
            Self::AotCodegenError => "aot_codegen_error",
            Self::LinkerInternalError => "linker_internal_error",
            Self::RoundtripMismatch => "roundtrip_mismatch",
            Self::StdlibBug => "stdlib_bug",
            Self::ProjectRuntimeError => "project_runtime_error",
            Self::ProjectTestFailure => "project_test_failure",
            Self::ProjectLogicBug => "project_logic_bug",
        }
    }

    /// Returns `true` when this category represents an upstream Rul toolchain/stdlib issue.
    #[must_use]
    pub const fn is_toolchain_category(self) -> bool {
        matches!(
            self,
            Self::DifferentialMismatch
                | Self::AotCodegenError
                | Self::LinkerInternalError
                | Self::RoundtripMismatch
                | Self::StdlibBug
        )
    }

    /// Returns `true` when upstream `rul-lang/rul` submissions under this category must reject
    /// unverified `.rul`/`.rl` authoring errors (`RUL-E001..RUL-E087`, `RUL-E089..RUL-E093`).
    #[must_use]
    pub const fn requires_verified_program_for_upstream(self) -> bool {
        matches!(
            self,
            Self::DifferentialMismatch | Self::AotCodegenError | Self::RoundtripMismatch
        )
    }
}

/// Request payload shared by MCP `rul_report_issue` and CLI `rul report-issue`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IssueReportRequest {
    /// Workflow action (`preview` or `submit`).
    pub action: IssueAction,
    /// Destination routing target (`auto`, `rul_upstream`, or `current_project`).
    pub target: IssueTarget,
    /// Optional explicit GitHub `owner/name` override for `current_project`.
    pub repo: Option<String>,
    /// Issue category.
    pub category: IssueCategory,
    /// Concise issue title (`<= 200` chars).
    pub title: String,
    /// Problem summary (`<= 8192` bytes).
    pub summary: String,
    /// Optional expected behavior (`<= 8192` bytes).
    pub expected: Option<String>,
    /// Optional actual observed behavior (`<= 8192` bytes).
    pub actual: Option<String>,
    /// Optional error diagnostic, stdout/stderr, or log excerpt (`<= 8192` bytes).
    pub diagnostic_or_log: Option<String>,
    /// Optional inline `.rul` reproducer (`<= 32768` bytes; mutually exclusive with `rl_path`/`rl_hex`).
    pub rul_source: Option<String>,
    /// Optional filesystem path to `.rl` binary reproducer (mutually exclusive with `rul_source`/`rl_hex`).
    pub rl_path: Option<String>,
    /// Optional even-length hex `.rl` binary reproducer (`<= 512 KiB` decoded; mutually exclusive).
    pub rl_hex: Option<String>,
    /// Payload-bound confirmation token from `preview` (required when `action == Submit`).
    pub confirm_token: Option<String>,
    /// Explicit user approval flag (must be `true` when `action == Submit`).
    pub user_confirmed: bool,
    /// When `true`, allows `submit` even if an existing issue matches the fingerprint.
    pub allow_duplicate: bool,
}

/// Execution environment for `execute_issue_report` (kept internal to Rust callers and tests;
/// `gh_bin` and `git_bin` are never exposed on public MCP schemas or CLI flags).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IssueReportEnv {
    /// Active git checkout directory used to resolve `origin` when targeting `current_project`.
    pub project_dir: PathBuf,
    /// Path or command name of the GitHub CLI binary (`"gh"` by default).
    pub gh_bin: PathBuf,
    /// Path or command name of the Git binary (`"git"` by default).
    pub git_bin: PathBuf,
}

impl Default for IssueReportEnv {
    fn default() -> Self {
        Self {
            project_dir: PathBuf::from("."),
            gh_bin: PathBuf::from("gh"),
            git_bin: PathBuf::from("git"),
        }
    }
}

impl IssueReportEnv {
    /// Creates an environment targeting `project_dir` with default `gh` and `git` on `PATH`.
    #[must_use]
    pub fn for_project_dir(project_dir: PathBuf) -> Self {
        Self {
            project_dir,
            gh_bin: PathBuf::from("gh"),
            git_bin: PathBuf::from("git"),
        }
    }
}

/// Existing GitHub issue matching a computed `rul-fp:<16-hex>` fingerprint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DuplicateIssue {
    /// GitHub issue number.
    pub number: u64,
    /// GitHub issue title.
    pub title: String,
    /// GitHub issue state (`OPEN`, `CLOSED`, etc.).
    pub state: String,
    /// GitHub issue URL.
    pub url: String,
}

impl DuplicateIssue {
    /// Serializes this duplicate issue summary into RFC 8259 JSON.
    #[must_use]
    pub fn to_json(&self) -> String {
        format!(
            r#"{{"number":{},"title":"{}","state":"{}","url":"{}"}}"#,
            self.number,
            escape_json_string(&self.title),
            escape_json_string(&self.state),
            escape_json_string(&self.url),
        )
    }
}

/// Successful outcome from [`execute_issue_report`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IssueReportOutcome {
    /// Safe preview ready for human review and confirmation (no GitHub write performed).
    PreviewReady {
        /// Resolved `owner/name` target repository.
        target_repo: String,
        /// Issue category.
        category: IssueCategory,
        /// Deterministic `rul-fp:<16-hex>` deduplication fingerprint.
        fingerprint: String,
        /// Stateless payload-bound `rul-confirm-<16-hex>` confirmation token.
        confirm_token: String,
        /// Whether `gh issue list` succeeded.
        gh_ready: bool,
        /// Optional warning when `gh` is unavailable or unauthenticated.
        gh_warning: Option<String>,
        /// Existing issues matching `fingerprint` (up to 5).
        duplicate_issues: Vec<DuplicateIssue>,
        /// Guidance string instructing agents to present the preview to the user.
        prompt_user: &'static str,
        /// Sanitized and category-prefixed issue title.
        title: String,
        /// Sanitized Markdown issue body containing environment metadata and fingerprint.
        markdown_body: String,
    },
    /// Issue successfully created on GitHub after explicit user confirmation.
    IssueCreated {
        /// Resolved `owner/name` target repository.
        target_repo: String,
        /// Issue category.
        category: IssueCategory,
        /// Deterministic `rul-fp:<16-hex>` deduplication fingerprint.
        fingerprint: String,
        /// URL of the created GitHub issue.
        issue_url: String,
    },
}

impl IssueReportOutcome {
    /// Returns the stable machine-readable status code (`"PREVIEW_READY"` or `"ISSUE_CREATED"`).
    #[must_use]
    pub const fn status(&self) -> &'static str {
        match self {
            Self::PreviewReady { .. } => "PREVIEW_READY",
            Self::IssueCreated { .. } => "ISSUE_CREATED",
        }
    }

    /// Serializes this outcome into a deterministic single-line RFC 8259 JSON object.
    #[must_use]
    pub fn to_json(&self) -> String {
        match self {
            Self::PreviewReady {
                target_repo,
                category,
                fingerprint,
                confirm_token,
                gh_ready,
                gh_warning,
                duplicate_issues,
                prompt_user,
                title,
                markdown_body,
            } => {
                let mut out = String::with_capacity(512 + markdown_body.len());
                out.push_str(
                    r#"{"status":"PREVIEW_READY","confirmation_required":true,"target_repo":""#,
                );
                out.push_str(&escape_json_string(target_repo));
                out.push_str(r#"","category":""#);
                out.push_str(category.as_str());
                out.push_str(r#"","fingerprint":""#);
                out.push_str(&escape_json_string(fingerprint));
                out.push_str(r#"","confirm_token":""#);
                out.push_str(&escape_json_string(confirm_token));
                out.push_str(r#"","gh_ready":"#);
                out.push_str(if *gh_ready { "true" } else { "false" });
                out.push_str(r#","gh_warning":"#);
                write_opt_json_str(&mut out, gh_warning.as_deref());
                out.push_str(r#","duplicate_issues":"#);
                write_duplicates_json(&mut out, duplicate_issues);
                out.push_str(r#","prompt_user":""#);
                out.push_str(&escape_json_string(prompt_user));
                out.push_str(r#"","title":""#);
                out.push_str(&escape_json_string(title));
                out.push_str(r#"","markdown_body":""#);
                out.push_str(&escape_json_string(markdown_body));
                out.push_str(r#""}"#);
                out
            }
            Self::IssueCreated {
                target_repo,
                category,
                fingerprint,
                issue_url,
            } => format!(
                r#"{{"status":"ISSUE_CREATED","target_repo":"{}","category":"{}","fingerprint":"{}","issue_url":"{}"}}"#,
                escape_json_string(target_repo),
                category.as_str(),
                escape_json_string(fingerprint),
                escape_json_string(issue_url),
            ),
        }
    }
}

/// Structured fail-closed rejection or error returned by [`execute_issue_report`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IssueReportError {
    /// Machine-readable status/error code (e.g. `"CONFIRMATION_REQUIRED"`, `"REJECTED_UNVERIFIED_PROGRAM"`).
    pub status: &'static str,
    /// Human-readable actionable message.
    pub message: String,
    /// Optional resolved target repository.
    pub target_repo: Option<String>,
    /// Optional parsed category.
    pub category: Option<IssueCategory>,
    /// Optional computed fingerprint.
    pub fingerprint: Option<String>,
    /// Optional matching duplicate issues (populated for `DUPLICATE_ISSUE_EXISTS`).
    pub duplicate_issues: Vec<DuplicateIssue>,
    /// Optional structured Rul compiler diagnostic (populated for `REJECTED_UNVERIFIED_PROGRAM`).
    pub diagnostic: Option<StructuredDiagnostic>,
    /// Optional recommended MCP tool name (e.g. `"rul_diagnose_and_repair_hint"`).
    pub recommended_tool: Option<&'static str>,
}

impl IssueReportError {
    /// Constructs a plain error without extra metadata.
    #[must_use]
    pub fn simple(status: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            target_repo: None,
            category: None,
            fingerprint: None,
            duplicate_issues: Vec::new(),
            diagnostic: None,
            recommended_tool: None,
        }
    }

    /// Serializes this structured error into a deterministic single-line RFC 8259 JSON object.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(256 + self.message.len());
        out.push_str(r#"{"status":""#);
        out.push_str(self.status);
        out.push_str(r#"","error":""#);
        out.push_str(&escape_json_string(&self.message));
        out.push('"');
        if let Some(ref repo) = self.target_repo {
            out.push_str(r#","target_repo":""#);
            out.push_str(&escape_json_string(repo));
            out.push('"');
        }
        if let Some(cat) = self.category {
            out.push_str(r#","category":""#);
            out.push_str(cat.as_str());
            out.push('"');
        }
        if let Some(ref fp) = self.fingerprint {
            out.push_str(r#","fingerprint":""#);
            out.push_str(&escape_json_string(fp));
            out.push('"');
        }
        if let Some(first_dup) = self.duplicate_issues.first() {
            out.push_str(r#","existing_issue_url":""#);
            out.push_str(&escape_json_string(&first_dup.url));
            out.push_str(r#"","duplicate_issues":"#);
            write_duplicates_json(&mut out, &self.duplicate_issues);
        }
        if let Some(ref diag) = self.diagnostic {
            out.push_str(r#","diagnostic":"#);
            out.push_str(&diag.to_json());
        }
        if let Some(tool) = self.recommended_tool {
            out.push_str(r#","recommended_tool":""#);
            out.push_str(tool);
            out.push('"');
        }
        out.push('}');
        out
    }
}

impl fmt::Display for IssueReportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.status, self.message)
    }
}

/// Executes the confirmation-gated dual-target GitHub issue reporter workflow.
///
/// # Errors
/// Returns [`IssueReportError`] on invalid inputs, failed repository resolution, unverified
/// upstream authoring errors (`REJECTED_UNVERIFIED_PROGRAM`), missing confirmation
/// (`CONFIRMATION_REQUIRED`), token mismatch (`CONFIRM_TOKEN_MISMATCH`), duplicate detection
/// (`DUPLICATE_ISSUE_EXISTS`), or `gh` CLI failure during `submit`.
pub fn execute_issue_report(
    request: &IssueReportRequest,
    env: &IssueReportEnv,
) -> Result<IssueReportOutcome, Box<IssueReportError>> {
    // 1. Validate bounded input sizes and mutually exclusive reproducer sources.
    let raw_title = validate_title(&request.title)?;
    let raw_summary = validate_required_text("summary", &request.summary)?;
    let raw_expected = validate_optional_text("expected", request.expected.as_deref())?;
    let raw_actual = validate_optional_text("actual", request.actual.as_deref())?;
    let raw_diag =
        validate_optional_text("diagnostic_or_log", request.diagnostic_or_log.as_deref())?;

    let repro_count = usize::from(request.rul_source.is_some())
        + usize::from(request.rl_path.is_some())
        + usize::from(request.rl_hex.is_some());
    if repro_count > 1 {
        return Err(Box::new(IssueReportError::simple(
            "INVALID_REQUEST",
            "Provide at most one reproducer source: 'rul_source', 'rl_path', or 'rl_hex'",
        )));
    }

    // 2. Resolve destination repository (`rul-lang/rul` or `current_project`).
    let target_repo = resolve_target_repo(request, env)?;

    // 3. Load optional reproducer and enforce upstream unverified-program triage (AC-1 / D-5).
    let reproducer =
        load_and_triage_reproducer(request, &target_repo, raw_summary, raw_actual, raw_diag)?;

    // 4. Redact secrets and host home directories across all user-supplied fields.
    let redacted_raw_title = redact_sensitive_text(&raw_title);
    let prefix = format!("[{}]", request.category.as_str());
    let sanitized_title = if redacted_raw_title.starts_with(&prefix) {
        redacted_raw_title
    } else {
        format!("{prefix} {redacted_raw_title}")
    };
    let final_title_chars = sanitized_title.chars().count();
    if final_title_chars > MAX_GITHUB_ISSUE_TITLE_CHARS {
        return Err(Box::new(IssueReportError {
            status: "INVALID_REQUEST",
            message: format!(
                "Formatted issue title is {final_title_chars} chars, exceeding GitHub's {MAX_GITHUB_ISSUE_TITLE_CHARS}-character title limit; shorten 'title'."
            ),
            target_repo: Some(target_repo),
            category: Some(request.category),
            fingerprint: None,
            duplicate_issues: Vec::new(),
            diagnostic: None,
            recommended_tool: None,
        }));
    }
    let sanitized_summary = redact_sensitive_text(raw_summary);
    let sanitized_expected = raw_expected.map(redact_sensitive_text);
    let sanitized_actual = raw_actual.map(redact_sensitive_text);
    let sanitized_diag = raw_diag.map(redact_sensitive_text);
    let sanitized_rul = reproducer.rul_text.as_deref().map(redact_rul_reproducer);

    // 5. Compute deterministic 64-bit FNV-1a fingerprint (`rul-fp:<16-hex>`).
    let fingerprint = compute_issue_fingerprint(
        &target_repo,
        request.category,
        &sanitized_title,
        &sanitized_summary,
        sanitized_expected.as_deref(),
        sanitized_actual.as_deref(),
        sanitized_diag.as_deref(),
        reproducer.graph_hash,
        sanitized_rul.as_deref(),
    );

    // 6. Build sanitized Markdown issue body with environment & triage metadata and enforce
    //    GitHub's hard 65,536-character body limit before computing `confirm_token` or invoking `gh`.
    let markdown_body = build_markdown_body(
        &target_repo,
        request.category,
        &fingerprint,
        &sanitized_summary,
        sanitized_expected.as_deref(),
        sanitized_actual.as_deref(),
        sanitized_diag.as_deref(),
        sanitized_rul.as_deref(),
    );
    let body_chars = markdown_body.chars().count();
    if body_chars > MAX_GITHUB_ISSUE_BODY_CHARS {
        return Err(Box::new(body_too_large_error(
            &target_repo,
            request.category,
            format!(
                "Rendered GitHub issue Markdown body is {body_chars} characters, exceeding GitHub's {MAX_GITHUB_ISSUE_BODY_CHARS}-character limit. Shorten the text fields, pass a smaller unlinked caller `rul_source` module, or omit the binary reproducer."
            ),
        )));
    }

    // 7. Compute stateless payload-bound confirmation token (`rul-confirm-<16-hex>`).
    let expected_confirm_token =
        compute_confirm_token(&target_repo, &sanitized_title, &markdown_body, &fingerprint);

    match request.action {
        IssueAction::Preview => {
            let (gh_ready, gh_warning, duplicate_issues) =
                match query_duplicate_issues(&env.gh_bin, &target_repo, &fingerprint) {
                    Ok(dups) => (true, None, dups),
                    Err(warn) => (false, Some(redact_sensitive_text(&warn)), Vec::new()),
                };

            Ok(IssueReportOutcome::PreviewReady {
                target_repo,
                category: request.category,
                fingerprint,
                confirm_token: expected_confirm_token,
                gh_ready,
                gh_warning,
                duplicate_issues,
                prompt_user: PROMPT_USER_CONFIRMATION,
                title: sanitized_title,
                markdown_body,
            })
        }
        IssueAction::Submit => {
            // Fail closed on missing explicit user confirmation BEFORE any `gh` call.
            if !request.user_confirmed {
                return Err(Box::new(IssueReportError {
                    status: "CONFIRMATION_REQUIRED",
                    message: "Refusing to create GitHub issue without explicit user confirmation. Run action='preview', show target_repo, title, duplicate_issues, and markdown_body to the user, and only re-run action='submit' with user_confirmed=true and the exact confirm_token after approval.".to_owned(),
                    target_repo: Some(target_repo),
                    category: Some(request.category),
                    fingerprint: Some(fingerprint),
                    duplicate_issues: Vec::new(),
                    diagnostic: None,
                    recommended_tool: None,
                }));
            }

            // Fail closed on missing or mismatched confirmation token BEFORE any `gh` call.
            let provided_token = request.confirm_token.as_deref().unwrap_or("");
            if provided_token != expected_confirm_token {
                return Err(Box::new(IssueReportError {
                    status: "CONFIRM_TOKEN_MISMATCH",
                    message: "Missing or mismatched 'confirm_token'. Any edit to target, repo, category, title, summary, expected, actual, diagnostic_or_log, or reproducer invalidates the token; run action='preview' again and obtain fresh user confirmation.".to_owned(),
                    target_repo: Some(target_repo),
                    category: Some(request.category),
                    fingerprint: Some(fingerprint),
                    duplicate_issues: Vec::new(),
                    diagnostic: None,
                    recommended_tool: None,
                }));
            }

            // Check for duplicate issues unless `allow_duplicate: true` was explicitly approved.
            if !request.allow_duplicate {
                let dups = query_duplicate_issues(&env.gh_bin, &target_repo, &fingerprint)
                    .map_err(|e| {
                        Box::new(IssueReportError {
                            status: "GH_UNAVAILABLE",
                            message: format!(
                                "Cannot verify duplicates via `gh issue list` before submit: {}",
                                redact_sensitive_text(&e)
                            ),
                            target_repo: Some(target_repo.clone()),
                            category: Some(request.category),
                            fingerprint: Some(fingerprint.clone()),
                            duplicate_issues: Vec::new(),
                            diagnostic: None,
                            recommended_tool: None,
                        })
                    })?;
                if let Some(first) = dups.first() {
                    return Err(Box::new(IssueReportError {
                        status: "DUPLICATE_ISSUE_EXISTS",
                        message: format!(
                            "An issue matching fingerprint '{fingerprint}' already exists in '{target_repo}': {} (pass allow_duplicate=true only if the user explicitly wants a new issue).",
                            first.url
                        ),
                        target_repo: Some(target_repo),
                        category: Some(request.category),
                        fingerprint: Some(fingerprint),
                        duplicate_issues: dups,
                        diagnostic: None,
                        recommended_tool: None,
                    }));
                }
            }

            // All guards passed: invoke `gh issue create` with `=` flags and piped `stdin`.
            let issue_url =
                create_github_issue(&env.gh_bin, &target_repo, &sanitized_title, &markdown_body)
                    .map_err(|e| {
                        Box::new(IssueReportError {
                            status: "GH_SUBMIT_FAILED",
                            message: format!(
                                "Failed to create GitHub issue via `gh issue create`: {}",
                                redact_sensitive_text(&e)
                            ),
                            target_repo: Some(target_repo.clone()),
                            category: Some(request.category),
                            fingerprint: Some(fingerprint.clone()),
                            duplicate_issues: Vec::new(),
                            diagnostic: None,
                            recommended_tool: None,
                        })
                    })?;

            Ok(IssueReportOutcome::IssueCreated {
                target_repo,
                category: request.category,
                fingerprint,
                issue_url,
            })
        }
    }
}

/// Validates a strict GitHub `owner/name` repository slug, rejecting malformed values,
/// path traversal (`..`), flag injection (`-x/...`), and non-slug strings.
///
/// # Errors
/// Returns an actionable error string if `raw` is not a valid `owner/name` repository slug.
pub fn validate_github_repo_slug(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Repository identifier cannot be empty (expected 'owner/name')".to_owned());
    }
    let Some((owner, name)) = trimmed.split_once('/') else {
        return Err(format!(
            "Malformed repository identifier '{trimmed}' (expected 'owner/name')"
        ));
    };
    if name.contains('/') {
        return Err(format!(
            "Malformed repository identifier '{trimmed}' (must contain exactly one '/')"
        ));
    }
    validate_repo_segment(owner, "owner", false)?;
    validate_repo_segment(name, "repository name", true)?;
    Ok(format!("{owner}/{name}"))
}

fn validate_repo_segment(seg: &str, label: &str, allow_dot: bool) -> Result<(), String> {
    if seg.is_empty() || seg.len() > 100 {
        return Err(format!(
            "Invalid GitHub {label} '{seg}' (length must be 1..=100)"
        ));
    }
    if seg.starts_with('-') {
        return Err(format!(
            "Invalid GitHub {label} '{seg}' (cannot start with '-')"
        ));
    }
    if seg == "." || seg == ".." || seg.contains("..") {
        return Err(format!(
            "Invalid GitHub {label} '{seg}' (path traversal is forbidden)"
        ));
    }
    if seg.ends_with('.') {
        return Err(format!(
            "Invalid GitHub {label} '{seg}' (cannot end with '.')"
        ));
    }
    let Some(first) = seg.as_bytes().first().copied() else {
        return Err(format!("Invalid GitHub {label} '{seg}'"));
    };
    if !allow_dot && !first.is_ascii_alphanumeric() {
        return Err(format!(
            "Invalid GitHub {label} '{seg}' (must start with an ASCII letter or digit)"
        ));
    }
    if allow_dot && !first.is_ascii_alphanumeric() && first != b'.' && first != b'_' {
        return Err(format!(
            "Invalid GitHub {label} '{seg}' (cannot start with '{}')",
            char::from(first)
        ));
    }
    for &b in seg.as_bytes() {
        let ok = b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || (allow_dot && b == b'.');
        if !ok {
            return Err(format!(
                "Invalid GitHub {label} '{seg}' (contains disallowed character '{}')",
                char::from(b)
            ));
        }
    }
    Ok(())
}

/// Parses a GitHub `origin` remote URL into a validated `owner/name` repository slug.
///
/// Supports:
/// - `https://github.com/owner/repo(.git)`
/// - `git@github.com:owner/repo(.git)`
/// - `ssh://git@github.com(:port)/owner/repo(.git)`
///
/// Rejects non-GitHub hosts, malformed URLs, path traversal (`..`), and flag-injected slugs.
///
/// # Errors
/// Returns an error string when the URL is not a supported GitHub remote.
pub fn parse_github_remote_url(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Git 'origin' remote URL is empty".to_owned());
    }

    let path_part = if let Some(rest) = strip_ascii_prefix_ignore_case(trimmed, "https://") {
        let Some((authority, path)) = rest.split_once('/') else {
            return Err(
                "Malformed HTTPS GitHub remote URL (missing '/owner/repo' path)".to_owned(),
            );
        };
        let host_port = authority
            .rsplit_once('@')
            .map_or(authority, |(_userinfo, hp)| hp);
        validate_github_host_port(host_port, false)?;
        path
    } else if let Some(rest) = strip_ascii_prefix_ignore_case(trimmed, "ssh://") {
        let Some((authority, path)) = rest.split_once('/') else {
            return Err("Malformed SSH GitHub remote URL (missing '/owner/repo' path)".to_owned());
        };
        let host_port = if let Some((user, hp)) = authority.split_once('@') {
            if !user.eq_ignore_ascii_case("git") {
                return Err("Unsupported SSH remote user (expected 'git@github.com')".to_owned());
            }
            hp
        } else {
            authority
        };
        validate_github_host_port(host_port, true)?;
        path
    } else if let Some(rest) = strip_ascii_prefix_ignore_case(trimmed, "git@") {
        let Some((host, path)) = rest.split_once(':') else {
            return Err(
                "Malformed SCP-style GitHub remote URL (expected 'git@github.com:owner/repo')"
                    .to_owned(),
            );
        };
        if !host.eq_ignore_ascii_case("github.com") {
            return Err(format!(
                "Unsupported non-GitHub remote host '{host}' (only github.com is supported)"
            ));
        }
        path
    } else {
        return Err(
            "Unsupported git remote URL scheme (expected https://github.com/..., git@github.com:..., or ssh://git@github.com/...)"
                .to_owned(),
        );
    };

    if path_part.contains('?') || path_part.contains('#') {
        return Err("Malformed GitHub remote URL (query/fragment is not allowed)".to_owned());
    }
    let without_trailing_slash = path_part.strip_suffix('/').unwrap_or(path_part);
    let without_git = without_trailing_slash
        .strip_suffix(".git")
        .unwrap_or(without_trailing_slash);
    validate_github_repo_slug(without_git)
}

fn validate_github_host_port(host_port: &str, allow_any_port: bool) -> Result<(), String> {
    if let Some((host, port_str)) = host_port.split_once(':') {
        if !host.eq_ignore_ascii_case("github.com") {
            return Err(format!(
                "Unsupported non-GitHub remote host '{host}' (only github.com is supported)"
            ));
        }
        if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!("Invalid port in GitHub remote URL: '{port_str}'"));
        }
        let port = port_str
            .parse::<u16>()
            .map_err(|_e| format!("Invalid port in GitHub remote URL: '{port_str}'"))?;
        if port == 0 || (!allow_any_port && port != 443) {
            return Err(format!(
                "Unsupported port '{port}' in GitHub HTTPS remote URL"
            ));
        }
        Ok(())
    } else if host_port.eq_ignore_ascii_case("github.com") {
        Ok(())
    } else {
        Err(format!(
            "Unsupported non-GitHub remote host '{host_port}' (only github.com is supported)"
        ))
    }
}

/// Redacts common secret tokens, credentials, PEM private keys, and host home directory paths from arbitrary text.
#[must_use]
pub fn redact_sensitive_text(input: &str) -> String {
    let pass0 = redact_pem_private_keys(input);
    let pass1 = redact_url_credentials(&pass0);
    let pass2 = redact_auth_and_bearer(&pass1);
    let pass3 = redact_kv_secrets(&pass2);
    let pass4 = redact_prefixed_tokens(&pass3);
    redact_home_directories(&pass4)
}

/// Redacts secrets, PEM private keys, and host home directories from a `.rul` reproducer or
/// error snippet without corrupting Rul SSA/local bindings (e.g. `node $token = ConstI64 ...`,
/// `local %password = 0`).
///
/// Applies PEM private-key, URL userinfo, `Authorization`/`Bearer`, `KEY=VALUE` (in comments,
/// strings, and raw non-comment lines while preserving `$ident =` / `%ident =` bindings),
/// prefixed token (`ghp_*`, `github_pat_*`, `sk-*`, `AKIA*`), and `<HOME>` path redaction.
#[must_use]
pub fn redact_rul_reproducer(input: &str) -> String {
    let pass0 = redact_pem_private_keys(input);
    let pass1 = redact_url_credentials(&pass0);
    let pass2 = redact_auth_and_bearer(&pass1);
    let pass3 = redact_rul_kv_in_comments_and_strings(&pass2);
    let pass4 = redact_kv_secrets_impl(&pass3, true);
    let pass5 = redact_prefixed_tokens(&pass4);
    redact_home_directories(&pass5)
}

fn validate_title(raw: &str) -> Result<String, Box<IssueReportError>> {
    if raw.chars().any(char::is_control) {
        return Err(Box::new(IssueReportError::simple(
            "INVALID_REQUEST",
            "Argument 'title' must not contain control characters (e.g. NUL, ESC, newlines, or tabs)",
        )));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(Box::new(IssueReportError::simple(
            "INVALID_REQUEST",
            "Argument 'title' must be a non-empty string",
        )));
    }
    let char_len = trimmed.chars().count();
    if char_len > MAX_ISSUE_TITLE_CHARS {
        return Err(Box::new(IssueReportError::simple(
            "INVALID_REQUEST",
            format!(
                "Argument 'title' exceeds {MAX_ISSUE_TITLE_CHARS}-character limit (got {char_len} chars)"
            ),
        )));
    }
    Ok(trimmed.to_owned())
}

fn validate_required_text<'a>(field: &str, raw: &'a str) -> Result<&'a str, Box<IssueReportError>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(Box::new(IssueReportError::simple(
            "INVALID_REQUEST",
            format!("Argument '{field}' must be a non-empty string"),
        )));
    }
    if raw.len() > MAX_ISSUE_TEXT_BYTES {
        return Err(Box::new(IssueReportError::simple(
            "INVALID_REQUEST",
            format!(
                "Argument '{field}' exceeds {MAX_ISSUE_TEXT_BYTES}-byte limit (got {} bytes)",
                raw.len()
            ),
        )));
    }
    Ok(trimmed)
}

fn validate_optional_text<'a>(
    field: &str,
    raw: Option<&'a str>,
) -> Result<Option<&'a str>, Box<IssueReportError>> {
    let Some(s) = raw else {
        return Ok(None);
    };
    if s.len() > MAX_ISSUE_TEXT_BYTES {
        return Err(Box::new(IssueReportError::simple(
            "INVALID_REQUEST",
            format!(
                "Argument '{field}' exceeds {MAX_ISSUE_TEXT_BYTES}-byte limit (got {} bytes)",
                s.len()
            ),
        )));
    }
    let trimmed = s.trim();
    if trimmed.is_empty() {
        Ok(None)
    } else {
        Ok(Some(trimmed))
    }
}

fn is_rul_upstream_repo(repo: &str) -> bool {
    repo.eq_ignore_ascii_case(RUL_UPSTREAM_REPO)
}

fn canonicalize_repo_slug(slug: String) -> String {
    if is_rul_upstream_repo(&slug) {
        RUL_UPSTREAM_REPO.to_owned()
    } else {
        slug
    }
}

fn resolve_target_repo(
    request: &IssueReportRequest,
    env: &IssueReportEnv,
) -> Result<String, Box<IssueReportError>> {
    let effective_target = match request.target {
        IssueTarget::Auto => {
            if request.category.is_toolchain_category() {
                IssueTarget::RulUpstream
            } else {
                IssueTarget::CurrentProject
            }
        }
        explicit => explicit,
    };

    match effective_target {
        IssueTarget::RulUpstream => {
            if let Some(ref explicit_repo) = request.repo {
                if !explicit_repo.trim().is_empty() {
                    let validated = validate_github_repo_slug(explicit_repo).map_err(|e| {
                        Box::new(IssueReportError::simple("REPO_RESOLUTION_FAILED", e))
                    })?;
                    if !is_rul_upstream_repo(&validated) {
                        return Err(Box::new(IssueReportError::simple(
                            "REPO_RESOLUTION_FAILED",
                            format!(
                                "Conflicting 'repo' override '{validated}' for upstream target '{RUL_UPSTREAM_REPO}' (use target='current_project' to report to another repository)"
                            ),
                        )));
                    }
                }
            }
            Ok(RUL_UPSTREAM_REPO.to_owned())
        }
        IssueTarget::CurrentProject => {
            if let Some(ref explicit_repo) = request.repo {
                if !explicit_repo.trim().is_empty() {
                    return validate_github_repo_slug(explicit_repo)
                        .map(canonicalize_repo_slug)
                        .map_err(|e| {
                            Box::new(IssueReportError::simple("REPO_RESOLUTION_FAILED", e))
                        });
                }
            }
            resolve_git_origin_repo(env)
                .map(canonicalize_repo_slug)
                .map_err(|e| Box::new(IssueReportError::simple("REPO_RESOLUTION_FAILED", e)))
        }
        IssueTarget::Auto => Ok(RUL_UPSTREAM_REPO.to_owned()),
    }
}

fn resolve_git_origin_repo(env: &IssueReportEnv) -> Result<String, String> {
    if !env.project_dir.exists() || !env.project_dir.is_dir() {
        return Err(format!(
            "Cannot resolve 'current_project' repository: project_dir '{}' does not exist or is not a directory",
            redact_sensitive_text(&env.project_dir.display().to_string())
        ));
    }
    let output = run_bounded_command(
        &env.git_bin,
        &["remote", "get-url", "origin"],
        Some(&env.project_dir),
        None,
    )
    .map_err(|e| {
        format!(
            "Failed to run git remote lookup in '{}': {}",
            redact_sensitive_text(&env.project_dir.display().to_string()),
            redact_sensitive_text(&e)
        )
    })?;
    if !output.success {
        let stderr_clean = redact_sensitive_text(output.stderr.trim());
        return Err(format!(
            "Failed to resolve git 'origin' remote (pass explicit 'repo' as 'owner/name' if this directory has no GitHub origin): {stderr_clean}"
        ));
    }
    parse_github_remote_url(&output.stdout).map_err(|e| redact_sensitive_text(&e))
}

struct LoadedReproducer {
    rul_text: Option<String>,
    graph_hash: Option<u64>,
}

fn load_and_triage_reproducer(
    request: &IssueReportRequest,
    target_repo: &str,
    summary: &str,
    actual: Option<&str>,
    diagnostic_or_log: Option<&str>,
) -> Result<LoadedReproducer, Box<IssueReportError>> {
    let enforce_upstream_triage = is_rul_upstream_repo(target_repo)
        && request.category.requires_verified_program_for_upstream();

    let mut repro = LoadedReproducer {
        rul_text: None,
        graph_hash: None,
    };

    if let Some(ref src) = request.rul_source {
        if src.len() > MAX_ISSUE_RUL_SOURCE_BYTES {
            return Err(Box::new(IssueReportError::simple(
                "INVALID_REQUEST",
                format!(
                    "Argument 'rul_source' exceeds {MAX_ISSUE_RUL_SOURCE_BYTES}-byte limit (got {} bytes)",
                    src.len()
                ),
            )));
        }
        match assemble_rul(src) {
            Ok(prog) => {
                if enforce_upstream_triage {
                    verify_program_for_upstream(&prog, target_repo, request.category)?;
                }
                repro.graph_hash = Some(prog.compute_graph_hash());
                repro.rul_text = Some(src.clone());
            }
            Err(rul_err) => {
                if enforce_upstream_triage {
                    let mut sdiag = diagnose_rul_error(&rul_err);
                    sdiag.message = redact_rul_reproducer(&sdiag.message);
                    sdiag.repair_hint = redact_rul_reproducer(&sdiag.repair_hint);
                    sdiag.expected = sdiag.expected.map(|v| redact_rul_reproducer(&v));
                    sdiag.actual = sdiag.actual.map(|v| redact_rul_reproducer(&v));
                    return Err(Box::new(unverified_program_error(
                        target_repo,
                        request.category,
                        sdiag.code,
                        Some(sdiag),
                    )));
                }
                repro.rul_text = Some(src.clone());
            }
        }
    } else if let Some(ref path_str) = request.rl_path {
        match load_rl_file(path_str) {
            Ok(prog) => {
                if enforce_upstream_triage {
                    verify_program_for_upstream(&prog, target_repo, request.category)?;
                }
                let decompiled =
                    decompile_rl_bounded(&prog, "rl_path", target_repo, request.category)?;
                repro.graph_hash = Some(prog.compute_graph_hash());
                repro.rul_text = Some(decompiled);
            }
            Err(SuiteError::Format(fmt_err)) => {
                let sdiag = diagnose_format_error(&fmt_err);
                if enforce_upstream_triage {
                    return Err(Box::new(unverified_program_error(
                        target_repo,
                        request.category,
                        sdiag.code,
                        Some(sdiag),
                    )));
                }
                return Err(Box::new(IssueReportError::simple(
                    "INVALID_REQUEST",
                    format!(
                        "Malformed .rl binary at '{}': [{}] {}",
                        redact_sensitive_text(path_str),
                        sdiag.code,
                        sdiag.message
                    ),
                )));
            }
            Err(other) => {
                return Err(Box::new(IssueReportError::simple(
                    "INVALID_REQUEST",
                    format!(
                        "Failed to load 'rl_path': {}",
                        redact_sensitive_text(&other.to_string())
                    ),
                )));
            }
        }
    } else if let Some(ref hex_str) = request.rl_hex {
        let bytes = decode_hex_bounded(hex_str, "rl_hex", MAX_ISSUE_RL_HEX_BYTES)
            .map_err(|e| Box::new(IssueReportError::simple("INVALID_REQUEST", e)))?;
        match RulProgram::from_rl_bytes(&bytes) {
            Ok(prog) => {
                if enforce_upstream_triage {
                    verify_program_for_upstream(&prog, target_repo, request.category)?;
                }
                let decompiled =
                    decompile_rl_bounded(&prog, "rl_hex", target_repo, request.category)?;
                repro.graph_hash = Some(prog.compute_graph_hash());
                repro.rul_text = Some(decompiled);
            }
            Err(fmt_err) => {
                let sdiag = diagnose_format_error(&fmt_err);
                if enforce_upstream_triage {
                    return Err(Box::new(unverified_program_error(
                        target_repo,
                        request.category,
                        sdiag.code,
                        Some(sdiag),
                    )));
                }
                return Err(Box::new(IssueReportError::simple(
                    "INVALID_REQUEST",
                    format!(
                        "Malformed 'rl_hex' binary: [{}] {}",
                        sdiag.code, sdiag.message
                    ),
                )));
            }
        }
    }

    if enforce_upstream_triage {
        for field_text in [Some(summary), actual, diagnostic_or_log]
            .into_iter()
            .flatten()
        {
            if let Some(code) = find_blocked_upstream_error_code(field_text) {
                return Err(Box::new(unverified_program_error(
                    target_repo,
                    request.category,
                    &code,
                    None,
                )));
            }
        }
    }

    Ok(repro)
}

fn body_too_large_error(
    target_repo: &str,
    category: IssueCategory,
    message: String,
) -> IssueReportError {
    IssueReportError {
        status: "BODY_TOO_LARGE",
        message,
        target_repo: Some(target_repo.to_owned()),
        category: Some(category),
        fingerprint: None,
        duplicate_issues: Vec::new(),
        diagnostic: None,
        recommended_tool: None,
    }
}

fn decompile_rl_bounded(
    prog: &RulProgram,
    source_field: &str,
    target_repo: &str,
    category: IssueCategory,
) -> Result<String, Box<IssueReportError>> {
    let decompiled = program_to_rul(prog);
    if decompiled.len() > MAX_ISSUE_RUL_SOURCE_BYTES {
        return Err(Box::new(body_too_large_error(
            target_repo,
            category,
            format!(
                "Decompiled .rul reproducer from '{source_field}' is {} bytes, exceeding the {MAX_ISSUE_RUL_SOURCE_BYTES}-byte limit. Pass a smaller unlinked caller `rul_source` module or omit the binary reproducer.",
                decompiled.len()
            ),
        )));
    }
    Ok(decompiled)
}

fn verify_program_for_upstream(
    prog: &RulProgram,
    target_repo: &str,
    category: IssueCategory,
) -> Result<(), Box<IssueReportError>> {
    let has_imports = match prog.has_unresolved_imports() {
        Ok(b) => b,
        Err(fmt_err) => {
            let sdiag = diagnose_format_error(&fmt_err);
            return Err(Box::new(unverified_program_error(
                target_repo,
                category,
                sdiag.code,
                Some(sdiag),
            )));
        }
    };

    let verify_res = if has_imports {
        verify_module(prog)
    } else if !prog.export_meta.is_empty() {
        verify_shared_library(prog)
    } else {
        verify_program(prog)
    };

    if let Err(vdiag) = verify_res {
        let sdiag = diagnose_verify_error(prog, &vdiag);
        return Err(Box::new(unverified_program_error(
            target_repo,
            category,
            sdiag.code,
            Some(sdiag),
        )));
    }
    Ok(())
}

fn unverified_program_error(
    target_repo: &str,
    category: IssueCategory,
    code: &str,
    diagnostic: Option<StructuredDiagnostic>,
) -> IssueReportError {
    IssueReportError {
        status: "REJECTED_UNVERIFIED_PROGRAM",
        message: format!(
            "Refused to file upstream '{}' issue to '{target_repo}': detected unverified user .rul/.rl authoring diagnostic '{code}'. Repair the program first using `rul_diagnose_and_repair_hint` (or `rul check --json`) before filing an upstream toolchain bug; only verified programs, `RUL-E088` (LinkedVerifyFailed), or `stdlib_bug` reports belong on '{RUL_UPSTREAM_REPO}'.",
            category.as_str()
        ),
        target_repo: Some(target_repo.to_owned()),
        category: Some(category),
        fingerprint: None,
        duplicate_issues: Vec::new(),
        diagnostic,
        recommended_tool: Some("rul_diagnose_and_repair_hint"),
    }
}

/// Scans text for any blocked upstream user-authoring error code (`RUL-E001..RUL-E087`, `RUL-E089..RUL-E093`),
/// explicitly permitting `RUL-E088` (`LinkedVerifyFailed`).
fn find_blocked_upstream_error_code(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        if bytes.get(i..i + 5) == Some(b"RUL-E") {
            let prev_ok = i == 0
                || bytes
                    .get(i - 1)
                    .is_some_and(|&b| !b.is_ascii_alphanumeric() && b != b'_');
            let next_ok = bytes
                .get(i + 8)
                .is_none_or(|&b| !b.is_ascii_alphanumeric() && b != b'_');
            if prev_ok && next_ok {
                if let (Some(a), Some(b), Some(c)) = (
                    bytes.get(i + 5).copied(),
                    bytes.get(i + 6).copied(),
                    bytes.get(i + 7).copied(),
                ) {
                    if a.is_ascii_digit() && b.is_ascii_digit() && c.is_ascii_digit() {
                        let num = u32::from(a - b'0') * 100
                            + u32::from(b - b'0') * 10
                            + u32::from(c - b'0');
                        if (1..=87).contains(&num) || (89..=93).contains(&num) {
                            return Some(format!("RUL-E{num:03}"));
                        }
                    }
                }
            }
        }
        i += 1;
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn compute_issue_fingerprint(
    target_repo: &str,
    category: IssueCategory,
    sanitized_title: &str,
    sanitized_summary: &str,
    sanitized_expected: Option<&str>,
    sanitized_actual: Option<&str>,
    sanitized_diag: Option<&str>,
    graph_hash: Option<u64>,
    sanitized_rul: Option<&str>,
) -> String {
    let mut h = FNV_OFFSET_BASIS_64;
    fnv1a_feed_field(&mut h, b"rul-fp-v1");
    let canonical_repo = target_repo.to_ascii_lowercase();
    fnv1a_feed_field(&mut h, canonical_repo.as_bytes());
    fnv1a_feed_field(&mut h, category.as_str().as_bytes());
    fnv1a_feed_field(&mut h, sanitized_title.as_bytes());
    fnv1a_feed_field(&mut h, sanitized_summary.as_bytes());
    fnv1a_feed_field(&mut h, sanitized_expected.unwrap_or("").as_bytes());
    fnv1a_feed_field(&mut h, sanitized_actual.unwrap_or("").as_bytes());
    fnv1a_feed_field(&mut h, sanitized_diag.unwrap_or("").as_bytes());
    if let Some(gh) = graph_hash {
        fnv1a_feed_field(&mut h, &gh.to_le_bytes());
    } else {
        fnv1a_feed_field(&mut h, sanitized_rul.unwrap_or("").as_bytes());
    }
    format!("rul-fp:{h:016x}")
}

fn compute_confirm_token(
    target_repo: &str,
    sanitized_title: &str,
    markdown_body: &str,
    fingerprint: &str,
) -> String {
    let mut h = FNV_OFFSET_BASIS_64;
    fnv1a_feed_field(&mut h, b"rul-confirm-v1");
    fnv1a_feed_field(&mut h, target_repo.as_bytes());
    fnv1a_feed_field(&mut h, sanitized_title.as_bytes());
    fnv1a_feed_field(&mut h, markdown_body.as_bytes());
    fnv1a_feed_field(&mut h, fingerprint.as_bytes());
    format!("rul-confirm-{h:016x}")
}

fn fnv1a_feed_bytes(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(FNV_PRIME_64);
    }
}

fn fnv1a_feed_field(hash: &mut u64, field: &[u8]) {
    let len_bytes = (field.len() as u64).to_le_bytes();
    fnv1a_feed_bytes(hash, &len_bytes);
    fnv1a_feed_bytes(hash, field);
    fnv1a_feed_bytes(hash, &[0xFF]);
}

#[allow(clippy::too_many_arguments)]
fn build_markdown_body(
    target_repo: &str,
    category: IssueCategory,
    fingerprint: &str,
    summary: &str,
    expected: Option<&str>,
    actual: Option<&str>,
    diagnostic_or_log: Option<&str>,
    rul_reproducer: Option<&str>,
) -> String {
    let mut body = String::with_capacity(512 + summary.len());
    let _ = writeln!(body, "## Summary\n{summary}");

    if let Some(exp) = expected {
        let _ = writeln!(body, "\n## Expected Behavior\n{exp}");
    }
    if let Some(act) = actual {
        let _ = writeln!(body, "\n## Actual Behavior\n{act}");
    }
    if let Some(diag) = diagnostic_or_log {
        let fence = safe_markdown_fence(diag);
        let _ = writeln!(
            body,
            "\n## Diagnostics / Logs\n{fence}text\n{diag}\n{fence}"
        );
    }
    if let Some(rul) = rul_reproducer {
        let trimmed_rul = rul.trim_end_matches('\n');
        let fence = safe_markdown_fence(trimmed_rul);
        let _ = writeln!(
            body,
            "\n## Minimal Reproducer (`.rul`)\n{fence}rul\n{trimmed_rul}\n{fence}"
        );
    }

    let _ = writeln!(body, "\n## Environment & Triage Metadata");
    let _ = writeln!(
        body,
        "- **Rul Toolchain**: `v{}` (`{}/{}`)",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    let _ = writeln!(body, "- **Target Repository**: `{target_repo}`");
    let _ = writeln!(body, "- **Category**: `{}`", category.as_str());
    let _ = writeln!(body, "- **Fingerprint**: `{fingerprint}`");

    body
}

fn safe_markdown_fence(content: &str) -> String {
    let mut max_run = 0usize;
    let mut cur_run = 0usize;
    for b in content.bytes() {
        if b == b'`' {
            cur_run += 1;
            if cur_run > max_run {
                max_run = cur_run;
            }
        } else {
            cur_run = 0;
        }
    }
    let fence_len = if max_run < 3 { 3 } else { max_run + 1 };
    "`".repeat(fence_len)
}

struct BoundedCmdOutput {
    success: bool,
    status_code: Option<i32>,
    stdout: String,
    stderr: String,
}

#[cfg(any(windows, test))]
fn is_bare_extensionless_program(program: &Path) -> Option<&OsStr> {
    let mut comps = program.components();
    let first = comps.next()?;
    if comps.next().is_some() {
        return None;
    }
    match first {
        Component::Normal(name) => {
            if Path::new(name).extension().is_some() {
                return None;
            }
            if let Some(s) = name.to_str() {
                if s.contains('/') || s.contains('\\') || s.contains(':') {
                    return None;
                }
            }
            Some(name)
        }
        _ => None,
    }
}

#[cfg(any(windows, test))]
fn parse_windows_pathext(pathext_var: Option<&OsStr>) -> Vec<&'static str> {
    const ALLOWED: [&str; 4] = [".exe", ".com", ".cmd", ".bat"];
    const DEFAULT: [&str; 3] = [".exe", ".cmd", ".bat"];

    let Some(raw) = pathext_var.and_then(OsStr::to_str) else {
        return DEFAULT.to_vec();
    };
    let mut out = Vec::new();
    for entry in raw.split(';') {
        let trimmed = entry.trim();
        for &allowed in &ALLOWED {
            if trimmed.eq_ignore_ascii_case(allowed) && !out.contains(&allowed) {
                out.push(allowed);
            }
        }
    }
    if out.is_empty() {
        DEFAULT.to_vec()
    } else {
        out
    }
}

/// Resolves a bare extensionless program name (e.g. `gh`, `git`) against Windows `PATH`
/// directories for `.exe`, `.com`, `.cmd`, and `.bat` candidates (following `PATHEXT` order when
/// set, defaulting to `.exe`, `.cmd`, `.bat`), without ever searching the current working
/// directory or relative `PATH` entries.
#[cfg(any(windows, test))]
fn resolve_bare_program_on_windows_paths(
    program: &Path,
    path_var: Option<&OsStr>,
    pathext_var: Option<&OsStr>,
) -> Option<PathBuf> {
    let bare_name = is_bare_extensionless_program(program)?;
    let path_var = path_var?;
    let exts = parse_windows_pathext(pathext_var);

    for dir in std::env::split_paths(path_var) {
        if dir.as_os_str().is_empty() || !dir.is_absolute() {
            continue;
        }
        for &ext in &exts {
            let mut candidate_name = bare_name.to_os_string();
            candidate_name.push(ext);
            let candidate = dir.join(candidate_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn resolve_program_for_exec(program: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        let path_var = std::env::var_os("PATH");
        let pathext_var = std::env::var_os("PATHEXT");
        if let Some(resolved) = resolve_bare_program_on_windows_paths(
            program,
            path_var.as_deref(),
            pathext_var.as_deref(),
        ) {
            return resolved;
        }
    }
    program.to_path_buf()
}

fn run_bounded_command(
    program: &Path,
    args: &[&str],
    current_dir: Option<&Path>,
    stdin_payload: Option<&[u8]>,
) -> Result<BoundedCmdOutput, String> {
    let resolved_program = resolve_program_for_exec(program);
    let mut cmd = Command::new(&resolved_program);
    cmd.args(args);
    if let Some(dir) = current_dir {
        cmd.current_dir(dir);
    }
    cmd.stdin(if stdin_payload.is_some() {
        Stdio::piped()
    } else {
        Stdio::null()
    });
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());

    #[cfg(test)]
    let spawn_res = crate::test_exec_retry::spawn_retry_etxtbsy(&mut cmd);
    #[cfg(not(test))]
    let spawn_res = cmd.spawn();
    let mut child =
        spawn_res.map_err(|e| format!("failed to spawn '{}': {e}", resolved_program.display()))?;

    let child_stdin = if stdin_payload.is_some() {
        child.stdin.take()
    } else {
        None
    };
    let child_stdout = child.stdout.take().ok_or_else(|| {
        format!(
            "failed to capture stdout of '{}'",
            resolved_program.display()
        )
    })?;
    let child_stderr = child.stderr.take().ok_or_else(|| {
        format!(
            "failed to capture stderr of '{}'",
            resolved_program.display()
        )
    })?;

    let (stdin_res, stdout_bytes, stderr_bytes) = std::thread::scope(|s| {
        let prog_ref = &resolved_program;
        let in_handle = child_stdin.zip(stdin_payload).map(|(mut stdin, payload)| {
            s.spawn(move || {
                let res = stdin.write_all(payload);
                drop(stdin);
                res.map_err(|e| format!("failed to write stdin to '{}': {e}", prog_ref.display()))
            })
        });
        let out_handle = s.spawn(move || read_bounded_stream(child_stdout));
        let err_handle = s.spawn(move || read_bounded_stream(child_stderr));

        let in_res = match in_handle {
            Some(h) => h
                .join()
                .unwrap_or_else(|_e| Err("stdin writer thread panicked".to_owned())),
            None => Ok(()),
        };
        let out_res = out_handle
            .join()
            .unwrap_or_else(|_e| Err("stdout reader thread panicked".to_owned()));
        let err_res = err_handle
            .join()
            .unwrap_or_else(|_e| Err("stderr reader thread panicked".to_owned()));
        (in_res, out_res, err_res)
    });

    let status = child
        .wait()
        .map_err(|e| format!("failed to wait for '{}': {e}", resolved_program.display()))?;

    let stdout = String::from_utf8_lossy(&stdout_bytes?).into_owned();
    let stderr = String::from_utf8_lossy(&stderr_bytes?).into_owned();
    if status.success() {
        stdin_res?;
    }

    Ok(BoundedCmdOutput {
        success: status.success(),
        status_code: status.code(),
        stdout,
        stderr,
    })
}

fn read_bounded_stream<R: Read>(mut reader: R) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    let limit = MAX_SUBPROCESS_OUTPUT_BYTES as u64;
    reader
        .by_ref()
        .take(limit)
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed reading subprocess stream: {e}"))?;
    // Drain any excess bytes into a small stack scratch buffer so the child never blocks on a full pipe.
    let mut scratch = [0u8; 1024];
    loop {
        match reader.read(&mut scratch) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) => return Err(format!("failed draining subprocess stream: {e}")),
        }
    }
    Ok(buf)
}

fn query_duplicate_issues(
    gh_bin: &Path,
    target_repo: &str,
    fingerprint: &str,
) -> Result<Vec<DuplicateIssue>, String> {
    let repo_flag = format!("--repo={target_repo}");
    let search_flag = format!("--search={fingerprint}");
    let args = [
        "issue",
        "list",
        repo_flag.as_str(),
        "--state=all",
        search_flag.as_str(),
        "--limit=5",
        "--json=number,title,state,url",
    ];
    let output = run_bounded_command(gh_bin, &args, None, None)?;
    if !output.success {
        let code = output
            .status_code
            .map_or_else(|| "signal".to_owned(), |c| c.to_string());
        let detail = if !output.stderr.trim().is_empty() {
            output.stderr.trim()
        } else {
            output.stdout.trim()
        };
        return Err(format!("gh issue list exited with status {code}: {detail}"));
    }
    parse_gh_issue_list_json(&output.stdout)
}

fn create_github_issue(
    gh_bin: &Path,
    target_repo: &str,
    sanitized_title: &str,
    markdown_body: &str,
) -> Result<String, String> {
    let repo_flag = format!("--repo={target_repo}");
    let title_flag = format!("--title={sanitized_title}");
    let args = [
        "issue",
        "create",
        repo_flag.as_str(),
        title_flag.as_str(),
        "--body-file=-",
    ];
    let output = run_bounded_command(gh_bin, &args, None, Some(markdown_body.as_bytes()))?;
    if !output.success {
        let code = output
            .status_code
            .map_or_else(|| "signal".to_owned(), |c| c.to_string());
        let detail = if !output.stderr.trim().is_empty() {
            output.stderr.trim()
        } else {
            output.stdout.trim()
        };
        return Err(format!(
            "gh issue create exited with status {code}: {detail}"
        ));
    }
    let issue_url = output
        .stdout
        .lines()
        .rev()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .ok_or_else(|| "gh issue create succeeded but returned empty output".to_owned())?;
    if !issue_url.starts_with("https://") && !issue_url.starts_with("http://") {
        return Err(format!(
            "gh issue create returned unexpected non-URL output: '{issue_url}'"
        ));
    }
    Ok(issue_url.to_owned())
}

// ============================================================================
// Zero-Dependency JSON Parser for `gh issue list --json=number,title,state,url`
// ============================================================================

fn parse_gh_issue_list_json(raw: &str) -> Result<Vec<DuplicateIssue>, String> {
    let trimmed = raw.trim();
    let Some(mut rest) = trimmed.strip_prefix('[') else {
        return Err("Unexpected non-array JSON output from `gh issue list`".to_owned());
    };
    rest = rest.trim_start();
    let mut issues = Vec::new();
    if rest.starts_with(']') {
        return Ok(issues);
    }
    loop {
        let Some(obj_slice) = slice_json_object_bounded(rest) else {
            return Err("Malformed JSON object in `gh issue list` output".to_owned());
        };
        let number = extract_obj_u64_field(obj_slice, "number")
            .ok_or_else(|| "Missing 'number' field in `gh issue list` JSON".to_owned())?;
        let title = extract_obj_string_field(obj_slice, "title")
            .ok_or_else(|| "Missing 'title' field in `gh issue list` JSON".to_owned())?;
        let state = extract_obj_string_field(obj_slice, "state")
            .ok_or_else(|| "Missing 'state' field in `gh issue list` JSON".to_owned())?;
        let url = extract_obj_string_field(obj_slice, "url")
            .ok_or_else(|| "Missing 'url' field in `gh issue list` JSON".to_owned())?;
        if issues.len() < 5 {
            issues.push(DuplicateIssue {
                number,
                title: redact_sensitive_text(&title),
                state,
                url,
            });
        }
        rest = rest
            .get(obj_slice.len()..)
            .ok_or_else(|| "JSON slice overflow in `gh issue list` parser".to_owned())?
            .trim_start();
        if let Some(after_comma) = rest.strip_prefix(',') {
            rest = after_comma.trim_start();
            continue;
        }
        if rest.starts_with(']') {
            return Ok(issues);
        }
        return Err("Expected ',' or ']' in `gh issue list` JSON array".to_owned());
    }
}

fn slice_json_object_bounded(start: &str) -> Option<&str> {
    let bytes = start.as_bytes();
    if bytes.first().copied() != Some(b'{') {
        return None;
    }
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (idx, &b) in bytes.iter().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return start.get(..=idx);
                }
            }
            _ => {}
        }
    }
    None
}

fn find_obj_field_start<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let trimmed = json.trim_start();
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    let mut depth = 0usize;
    while i < bytes.len() {
        let b = bytes.get(i).copied()?;
        match b {
            b'{' | b'[' => {
                depth += 1;
                i += 1;
            }
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            b'"' => {
                let str_start = i + 1;
                let mut j = str_start;
                let mut escaped = false;
                while j < bytes.len() {
                    let c = bytes.get(j).copied()?;
                    if escaped {
                        escaped = false;
                    } else if c == b'\\' {
                        escaped = true;
                    } else if c == b'"' {
                        break;
                    }
                    j += 1;
                }
                if j >= bytes.len() {
                    return None;
                }
                if depth == 1 {
                    let raw_key = trimmed.get(str_start..j)?;
                    let after_quote = trimmed.get(j + 1..)?.trim_start();
                    if raw_key == key {
                        if let Some(after_colon) = after_quote.strip_prefix(':') {
                            return Some(after_colon.trim_start());
                        }
                    }
                }
                i = j + 1;
            }
            _ => {
                i += 1;
            }
        }
    }
    None
}

fn extract_obj_string_field(json: &str, key: &str) -> Option<String> {
    let val_start = find_obj_field_start(json, key)?;
    let in_quotes = val_start.strip_prefix('"')?;
    parse_escaped_json_string(in_quotes)
}

fn extract_obj_u64_field(json: &str, key: &str) -> Option<u64> {
    let rest = find_obj_field_start(json, key)?;
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    let digits = rest.get(..end)?;
    if digits.is_empty() {
        None
    } else {
        digits.parse::<u64>().ok()
    }
}

fn parse_escaped_json_string(in_quotes: &str) -> Option<String> {
    let mut out = String::new();
    let mut chars = in_quotes.char_indices();
    while let Some((_, ch)) = chars.next() {
        if ch == '\\' {
            let (_, next_ch) = chars.next()?;
            match next_ch {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'b' => out.push('\u{0008}'),
                'f' => out.push('\u{000C}'),
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'u' => {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        let (_, h) = chars.next()?;
                        hex.push(h);
                    }
                    let code = u32::from_str_radix(&hex, 16).ok()?;
                    if (0xD800..=0xDBFF).contains(&code) {
                        let mut lookahead = chars.clone();
                        let combined = if matches!(lookahead.next(), Some((_, '\\')))
                            && matches!(lookahead.next(), Some((_, 'u')))
                        {
                            let mut lo_hex = String::with_capacity(4);
                            let mut lo_ok = true;
                            for _ in 0..4 {
                                if let Some((_, h)) = lookahead.next() {
                                    lo_hex.push(h);
                                } else {
                                    lo_ok = false;
                                    break;
                                }
                            }
                            if lo_ok {
                                u32::from_str_radix(&lo_hex, 16).ok().and_then(|lo| {
                                    if (0xDC00..=0xDFFF).contains(&lo) {
                                        chars = lookahead;
                                        let scalar =
                                            0x10000 + ((code - 0xD800) << 10) + (lo - 0xDC00);
                                        char::from_u32(scalar)
                                    } else {
                                        None
                                    }
                                })
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        out.push(combined.unwrap_or('\u{FFFD}'));
                    } else {
                        let decoded = char::from_u32(code).unwrap_or('\u{FFFD}');
                        out.push(decoded);
                    }
                }
                other => out.push(other),
            }
        } else if ch == '"' {
            return Some(out);
        } else {
            out.push(ch);
        }
    }
    None
}

// ============================================================================
// Hex Decoding & JSON Formatting Helpers
// ============================================================================

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn decode_hex_bounded(raw: &str, field: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
    let bytes = raw.as_bytes();
    let (pairs, rem) = bytes.as_chunks::<2>();
    if !rem.is_empty() {
        return Err(format!(
            "Argument '{field}' must be an even-length hexadecimal string (got {} chars)",
            bytes.len()
        ));
    }
    if pairs.len() > max_bytes {
        return Err(format!(
            "Argument '{field}' exceeds {max_bytes}-byte decoded limit (got {} bytes)",
            pairs.len()
        ));
    }
    let mut out = Vec::with_capacity(pairs.len());
    for &[hi_b, lo_b] in pairs {
        let hi = hex_nibble(hi_b)
            .ok_or_else(|| format!("Argument '{field}' contains invalid hexadecimal character"))?;
        let lo = hex_nibble(lo_b)
            .ok_or_else(|| format!("Argument '{field}' contains invalid hexadecimal character"))?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn write_opt_json_str(out: &mut String, val: Option<&str>) {
    match val {
        Some(s) => {
            out.push('"');
            out.push_str(&escape_json_string(s));
            out.push('"');
        }
        None => out.push_str("null"),
    }
}

fn write_duplicates_json(out: &mut String, dups: &[DuplicateIssue]) {
    out.push('[');
    for (idx, d) in dups.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&d.to_json());
    }
    out.push(']');
}

fn strip_ascii_prefix_ignore_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let head = s.get(..prefix.len())?;
    if head.eq_ignore_ascii_case(prefix) {
        s.get(prefix.len()..)
    } else {
        None
    }
}

// ============================================================================
// Redaction Passes (Secrets & Host Home Directories)
// ============================================================================

fn is_token_delimiter(b: u8) -> bool {
    b.is_ascii_whitespace()
        || matches!(
            b,
            b'"' | b'\'' | b',' | b';' | b')' | b']' | b'}' | b'>' | b'`'
        )
}

fn is_url_userinfo_hard_stop(b: u8) -> bool {
    b.is_ascii_whitespace()
        || b.is_ascii_control()
        || matches!(
            b,
            b'/' | b'?' | b'#' | b'"' | b'`' | b'<' | b'>' | b'{' | b'}'
        )
}

fn match_uri_scheme_len(bytes: &[u8], start: usize) -> Option<usize> {
    let first = bytes.get(start).copied()?;
    if !first.is_ascii_alphabetic() {
        return None;
    }
    let boundary_ok = start == 0
        || bytes.get(start - 1).is_some_and(|&prev| {
            !prev.is_ascii_alphanumeric() && !matches!(prev, b'+' | b'-' | b'.' | b'_')
        });
    if !boundary_ok {
        return None;
    }
    let mut cur = start + 1;
    while let Some(&b) = bytes.get(cur) {
        if b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.') {
            cur += 1;
        } else {
            break;
        }
    }
    if bytes.get(cur..cur + 3) == Some(b"://") {
        Some((cur + 3) - start)
    } else {
        None
    }
}

fn scan_url_host_len(after_at: &str) -> usize {
    let bytes = after_at.as_bytes();
    let mut idx = 0usize;
    if bytes.first() == Some(&b'[') {
        idx = 1;
        let mut closed = false;
        while let Some(&b) = bytes.get(idx) {
            if b == b']' {
                idx += 1;
                closed = true;
                break;
            }
            if !(b.is_ascii_hexdigit() || matches!(b, b':' | b'.' | b'%')) {
                return 0;
            }
            idx += 1;
        }
        if !closed || idx <= 2 {
            return 0;
        }
        if bytes.get(idx) == Some(&b':') {
            let mut p = idx + 1;
            while bytes.get(p).is_some_and(u8::is_ascii_digit) {
                p += 1;
            }
            if p > idx + 1 {
                idx = p;
            }
        }
        return idx;
    }
    while let Some(&b) = bytes.get(idx) {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b':' | b'%') {
            idx += 1;
        } else {
            break;
        }
    }
    idx
}

fn redact_url_credentials(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let tail = input.get(i..).unwrap_or("");
        if let Some(slen) = match_uri_scheme_len(bytes, i) {
            let auth_start = i + slen;
            let mut auth_end = auth_start;
            while let Some(&b) = bytes.get(auth_end) {
                if is_url_userinfo_hard_stop(b) {
                    break;
                }
                auth_end += 1;
            }
            if let Some(auth_slice) = input.get(auth_start..auth_end) {
                if let Some((userinfo, after_at)) = auth_slice.rsplit_once('@') {
                    let host_len = scan_url_host_len(after_at);
                    let host_part = after_at.get(..host_len).unwrap_or("");
                    let host_valid = !host_part.is_empty()
                        && host_part.as_bytes().first().is_some_and(|&hb| {
                            hb.is_ascii_alphanumeric() || hb == b'[' || hb == b'_'
                        });
                    if userinfo.contains(':') && host_valid {
                        if let Some(scheme) = input.get(i..auth_start) {
                            out.push_str(scheme);
                        }
                        out.push_str("[REDACTED_CREDENTIALS]@");
                        out.push_str(host_part);
                        i = auth_start + userinfo.len() + 1 + host_len;
                        continue;
                    }
                }
            }
        }

        let ch = tail.chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_auth_and_bearer(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let tail = input.get(i..).unwrap_or("");
        let boundary_ok = i == 0
            || bytes
                .get(i - 1)
                .is_some_and(|&b| !b.is_ascii_alphanumeric() && b != b'_');

        if boundary_ok {
            // `Authorization: <value>`, `Authorization: "<value>"`,
            // `"Authorization": "<value>"`, `'Authorization': '<value>'`
            if let Some(after_auth) = strip_ascii_prefix_ignore_case(tail, "Authorization") {
                let key_quote = if i > 0 {
                    match bytes.get(i - 1).copied() {
                        Some(q @ (b'"' | b'\'')) => Some(q),
                        _ => None,
                    }
                } else {
                    None
                };
                let after_bytes = after_auth.as_bytes();
                let mut ws = if let Some(kq) = key_quote {
                    usize::from(after_bytes.first() == Some(&kq))
                } else {
                    0usize
                };
                while matches!(after_bytes.get(ws), Some(b' ' | b'\t')) {
                    ws += 1;
                }
                if after_bytes.get(ws) == Some(&b':') {
                    let colon_idx = i + "Authorization".len() + ws;
                    let mut val_start = colon_idx + 1;
                    while matches!(bytes.get(val_start), Some(b' ' | b'\t')) {
                        val_start += 1;
                    }
                    let val_quote = match bytes.get(val_start).copied() {
                        Some(q @ (b'"' | b'\'')) => Some(q),
                        _ => None,
                    };
                    if let Some(q) = val_quote {
                        let mut cur = val_start + 1;
                        let mut closed = false;
                        while let Some(&vb) = bytes.get(cur) {
                            if vb == b'\\'
                                && bytes
                                    .get(cur + 1)
                                    .is_some_and(|&next| next != b'\r' && next != b'\n')
                            {
                                cur += 2;
                                continue;
                            }
                            if vb == q {
                                cur += 1;
                                closed = true;
                                break;
                            }
                            if vb == b'\r' || vb == b'\n' {
                                break;
                            }
                            cur += 1;
                        }
                        let inner_len = if closed {
                            cur.saturating_sub(val_start + 2)
                        } else {
                            cur.saturating_sub(val_start + 1)
                        };
                        if inner_len > 0 {
                            if let Some(prefix) = input.get(i..val_start) {
                                out.push_str(prefix);
                            }
                            out.push(char::from(q));
                            out.push_str("[REDACTED_SECRET]");
                            out.push(char::from(q));
                            i = cur;
                            continue;
                        }
                    } else {
                        let mut val_end = val_start;
                        while let Some(&b) = bytes.get(val_end) {
                            if matches!(b, b'\r' | b'\n' | b'"' | b'\'') {
                                break;
                            }
                            val_end += 1;
                        }
                        if val_end > val_start {
                            if let Some(header_prefix) = input.get(i..=colon_idx) {
                                out.push_str(header_prefix);
                            }
                            out.push_str(" [REDACTED_SECRET]");
                            i = val_end;
                            continue;
                        }
                    }
                }
            }

            // `Bearer <token>`
            if let Some(after_bearer) = strip_ascii_prefix_ignore_case(tail, "Bearer") {
                let after_bytes = after_bearer.as_bytes();
                if matches!(after_bytes.first(), Some(b' ' | b'\t')) {
                    let mut ws = 0usize;
                    while matches!(after_bytes.get(ws), Some(b' ' | b'\t')) {
                        ws += 1;
                    }
                    let tok_start = i + "Bearer".len() + ws;
                    if input
                        .get(tok_start..)
                        .is_some_and(|s| s.starts_with("[REDACTED_SECRET]"))
                    {
                        if let Some(prefix) = input.get(i..tok_start + "[REDACTED_SECRET]".len()) {
                            out.push_str(prefix);
                        }
                        i = tok_start + "[REDACTED_SECRET]".len();
                        continue;
                    }
                    let mut tok_end = tok_start;
                    while let Some(&b) = bytes.get(tok_end) {
                        if is_token_delimiter(b) {
                            break;
                        }
                        tok_end += 1;
                    }
                    if tok_end > tok_start {
                        if let Some(prefix) = input.get(i..tok_start) {
                            out.push_str(prefix);
                        }
                        out.push_str("[REDACTED_SECRET]");
                        i = tok_end;
                        continue;
                    }
                }
            }
        }

        let ch = tail.chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn is_pem_body_line(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.len() >= 8
        && trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=' | b'-' | b'_'))
}

fn redact_pem_private_keys(input: &str) -> String {
    const BEGIN_MARKER: &str = "-----BEGIN ";
    const END_MARKER: &str = "-----END ";
    const DASHES: &str = "-----";

    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < input.len() {
        let Some(tail) = input.get(i..) else {
            break;
        };
        if tail.starts_with(BEGIN_MARKER) {
            let line_end_rel = tail.find(['\r', '\n']).unwrap_or(tail.len());
            let header_line = tail.get(..line_end_rel).unwrap_or("");
            if let Some(after_begin) = header_line.strip_prefix(BEGIN_MARKER) {
                if let Some(close_rel) = after_begin.find(DASHES) {
                    let label = after_begin.get(..close_rel).unwrap_or("");
                    if label.to_ascii_uppercase().contains("PRIVATE KEY") {
                        let header_end_abs = i + BEGIN_MARKER.len() + close_rel + DASHES.len();
                        let mut block_end = header_end_abs;
                        let mut matched_end = false;
                        if let Some(after_header) = input.get(header_end_abs..) {
                            let mut search_off = 0usize;
                            while let Some(rel) = after_header
                                .get(search_off..)
                                .and_then(|s| s.find(END_MARKER))
                            {
                                let end_start = search_off + rel;
                                let rest = after_header
                                    .get(end_start + END_MARKER.len()..)
                                    .unwrap_or("");
                                let end_line_len = rest.find(['\r', '\n']).unwrap_or(rest.len());
                                let end_line = rest.get(..end_line_len).unwrap_or("");
                                if let Some(end_close_rel) = end_line.find(DASHES) {
                                    let end_label = end_line.get(..end_close_rel).unwrap_or("");
                                    if end_label.to_ascii_uppercase().contains("PRIVATE KEY") {
                                        block_end = header_end_abs
                                            + end_start
                                            + END_MARKER.len()
                                            + end_close_rel
                                            + DASHES.len();
                                        matched_end = true;
                                        break;
                                    }
                                }
                                search_off = end_start + END_MARKER.len();
                            }
                        }
                        if !matched_end {
                            // Truncated PEM block (e.g. snippet window): also consume immediately
                            // following base64-only body lines so key material cannot leak.
                            let mut cur = i + line_end_rel;
                            loop {
                                let after_nl = if input.get(cur..cur + 2) == Some("\r\n") {
                                    cur + 2
                                } else if matches!(input.as_bytes().get(cur), Some(b'\n' | b'\r')) {
                                    cur + 1
                                } else {
                                    break;
                                };
                                let next_tail = input.get(after_nl..).unwrap_or("");
                                let next_len =
                                    next_tail.find(['\r', '\n']).unwrap_or(next_tail.len());
                                let next_line = next_tail.get(..next_len).unwrap_or("");
                                if is_pem_body_line(next_line) {
                                    cur = after_nl + next_len;
                                } else {
                                    break;
                                }
                            }
                            block_end = cur.max(header_end_abs);
                        }
                        out.push_str("[REDACTED_PRIVATE_KEY]");
                        i = block_end;
                        continue;
                    }
                }
            }
        }
        let ch = tail.chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn is_secret_kv_key(key: &str) -> bool {
    let upper = key.to_ascii_uppercase();
    for suffix in [
        "TOKEN",
        "SECRET",
        "PASSWORD",
        "PASSWD",
        "API_KEY",
        "APIKEY",
        "PRIVATE_KEY",
        "PRIVATEKEY",
        "ACCESS_KEY",
        "SECRET_KEY",
        "AUTH_KEY",
        "SIGNING_KEY",
        "CREDENTIAL",
        "CREDENTIALS",
    ] {
        if upper.ends_with(suffix) {
            return true;
        }
    }
    false
}

fn redact_kv_secrets(input: &str) -> String {
    redact_kv_secrets_impl(input, false)
}

fn redact_kv_secrets_impl(input: &str, preserve_rul_sigil_bindings: bool) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes.get(i).copied().unwrap_or(0);
        let prev_byte = if i > 0 {
            bytes.get(i - 1).copied()
        } else {
            None
        };
        let boundary_ok = prev_byte.is_none_or(|prev| {
            let not_ident = !prev.is_ascii_alphanumeric() && prev != b'_';
            if preserve_rul_sigil_bindings {
                not_ident && prev != b'$' && prev != b'%'
            } else {
                not_ident
            }
        });

        if boundary_ok && (b.is_ascii_alphabetic() || b == b'_') {
            let mut key_end = i;
            while let Some(&kb) = bytes.get(key_end) {
                if kb.is_ascii_alphanumeric() || kb == b'_' {
                    key_end += 1;
                } else {
                    break;
                }
            }
            if let Some(key_str) = input.get(i..key_end) {
                if is_secret_kv_key(key_str) {
                    let mut eq_idx = key_end;
                    while matches!(bytes.get(eq_idx), Some(b' ' | b'\t')) {
                        eq_idx += 1;
                    }
                    if bytes.get(eq_idx) == Some(&b'=') {
                        let mut val_start = eq_idx + 1;
                        while matches!(bytes.get(val_start), Some(b' ' | b'\t')) {
                            val_start += 1;
                        }
                        let escaped_quote = if bytes.get(val_start) == Some(&b'\\') {
                            match bytes.get(val_start + 1).copied() {
                                Some(q @ (b'"' | b'\'')) => Some(q),
                                _ => None,
                            }
                        } else {
                            None
                        };
                        let quote_char = match bytes.get(val_start).copied() {
                            Some(q @ (b'"' | b'\'')) => Some(q),
                            _ => None,
                        };
                        let val_end = if let Some(q) = escaped_quote {
                            let mut cur = val_start + 2;
                            while let Some(&vb) = bytes.get(cur) {
                                if vb == b'\\' && bytes.get(cur + 1) == Some(&q) {
                                    cur += 2;
                                    break;
                                }
                                if vb == b'\r' || vb == b'\n' || vb == q {
                                    break;
                                }
                                cur += 1;
                            }
                            cur
                        } else if let Some(q) = quote_char {
                            let mut cur = val_start + 1;
                            while let Some(&vb) = bytes.get(cur) {
                                if vb == q {
                                    cur += 1;
                                    break;
                                }
                                if vb == b'\r' || vb == b'\n' {
                                    break;
                                }
                                cur += 1;
                            }
                            cur
                        } else if input
                            .get(val_start..)
                            .is_some_and(|s| s.starts_with("[REDACTED_SECRET]"))
                        {
                            val_start + "[REDACTED_SECRET]".len()
                        } else {
                            let mut cur = val_start;
                            while let Some(&vb) = bytes.get(cur) {
                                if is_token_delimiter(vb) {
                                    break;
                                }
                                cur += 1;
                            }
                            cur
                        };
                        if val_end > val_start {
                            if let Some(prefix) = input.get(i..val_start) {
                                out.push_str(prefix);
                            }
                            if let Some(q) = escaped_quote {
                                out.push('\\');
                                out.push(char::from(q));
                                out.push_str("[REDACTED_SECRET]");
                                out.push('\\');
                                out.push(char::from(q));
                            } else if let Some(q) = quote_char {
                                out.push(char::from(q));
                                out.push_str("[REDACTED_SECRET]");
                                out.push(char::from(q));
                            } else {
                                out.push_str("[REDACTED_SECRET]");
                            }
                            i = val_end;
                            continue;
                        }
                    }
                }
            }
        }

        let tail = input.get(i..).unwrap_or("");
        let ch = tail.chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_rul_kv_in_comments_and_strings(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes.get(i).copied().unwrap_or(0);
        if b == b'#' {
            let mut line_end = i;
            while let Some(&cb) = bytes.get(line_end) {
                if cb == b'\n' || cb == b'\r' {
                    break;
                }
                line_end += 1;
            }
            if let Some(comment) = input.get(i..line_end) {
                out.push_str(&redact_kv_secrets(comment));
            }
            i = line_end;
            continue;
        }
        if b == b'"' || b == b'\'' {
            let quote = b;
            let mut cur = i + 1;
            let mut closed = false;
            while let Some(&sb) = bytes.get(cur) {
                if sb == b'\\'
                    && bytes
                        .get(cur + 1)
                        .is_some_and(|&next| next.is_ascii() && next != b'\r' && next != b'\n')
                {
                    cur += 2;
                    continue;
                }
                if sb == quote {
                    closed = true;
                    break;
                }
                if sb == b'\r' || sb == b'\n' {
                    break;
                }
                cur += 1;
            }
            out.push(char::from(quote));
            if let Some(inner) = input.get(i + 1..cur) {
                out.push_str(&redact_kv_secrets(inner));
            }
            if closed {
                out.push(char::from(quote));
                i = cur + 1;
            } else {
                i = cur;
            }
            continue;
        }
        let tail = input.get(i..).unwrap_or("");
        let ch = tail.chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_prefixed_tokens(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let tail = input.get(i..).unwrap_or("");
        let boundary_ok = i == 0
            || bytes
                .get(i - 1)
                .is_some_and(|&prev| !prev.is_ascii_alphanumeric() && prev != b'_');

        if boundary_ok {
            let matched_end = match_github_token(bytes, i)
                .or_else(|| match_sk_token(bytes, i))
                .or_else(|| match_akia_token(bytes, i));
            if let Some(end) = matched_end {
                out.push_str("[REDACTED_SECRET]");
                i = end;
                continue;
            }
        }

        let ch = tail.chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn match_github_token(bytes: &[u8], start: usize) -> Option<usize> {
    let prefixes: &[&[u8]] = &[b"github_pat_", b"ghp_", b"gho_", b"ghu_", b"ghs_", b"ghr_"];
    for &prefix in prefixes {
        if bytes.get(start..start + prefix.len()) == Some(prefix) {
            let mut end = start + prefix.len();
            while let Some(&b) = bytes.get(end) {
                if b.is_ascii_alphanumeric() || b == b'_' {
                    end += 1;
                } else {
                    break;
                }
            }
            if end > start + prefix.len() {
                return Some(end);
            }
        }
    }
    None
}

fn match_sk_token(bytes: &[u8], start: usize) -> Option<usize> {
    if bytes.get(start..start + 3) != Some(b"sk-") {
        return None;
    }
    let mut end = start + 3;
    while let Some(&b) = bytes.get(end) {
        if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' {
            end += 1;
        } else {
            break;
        }
    }
    if end >= start + 6 {
        Some(end)
    } else {
        None
    }
}

fn match_akia_token(bytes: &[u8], start: usize) -> Option<usize> {
    if bytes.get(start..start + 4) != Some(b"AKIA") {
        return None;
    }
    let mut end = start + 4;
    while let Some(&b) = bytes.get(end) {
        if b.is_ascii_uppercase() || b.is_ascii_digit() {
            end += 1;
        } else {
            break;
        }
    }
    if end >= start + 8 {
        Some(end)
    } else {
        None
    }
}

fn is_win_path_sep(b: u8) -> bool {
    matches!(b, b'\\' | b'/')
}

fn is_unix_home_seg_stop(b: u8) -> bool {
    b.is_ascii_control()
        || matches!(
            b,
            b'"' | b'\'' | b'`' | b'<' | b'>' | b'|' | b':' | b';' | b',' | b')' | b']' | b'}'
        )
}

fn is_unix_home_user_stop(b: u8) -> bool {
    b.is_ascii_whitespace() || is_unix_home_seg_stop(b)
}

fn is_win_home_seg_stop(b: u8) -> bool {
    is_unix_home_seg_stop(b) || matches!(b, b'?' | b'*')
}

fn is_win_home_user_stop(b: u8) -> bool {
    b.is_ascii_whitespace() || is_win_home_seg_stop(b)
}

fn is_in_url_with_host(bytes: &[u8], pos: usize) -> bool {
    let mut start = pos;
    while start > 0 {
        let Some(&b) = bytes.get(start - 1) else {
            break;
        };
        if b.is_ascii_whitespace()
            || b.is_ascii_control()
            || matches!(
                b,
                b'"' | b'\'' | b'`' | b'<' | b'>' | b'|' | b';' | b',' | b'(' | b')' | b'{' | b'}'
            )
        {
            break;
        }
        start -= 1;
    }
    let Some(slice) = bytes.get(start..pos) else {
        return false;
    };
    let mut idx = 0usize;
    while idx + 3 <= slice.len() {
        if slice.get(idx..idx + 3) == Some(b"://") {
            let mut scheme_start = idx;
            while scheme_start > 0 {
                let Some(&sb) = slice.get(scheme_start - 1) else {
                    break;
                };
                if sb.is_ascii_alphanumeric() || matches!(sb, b'+' | b'-' | b'.') {
                    scheme_start -= 1;
                } else {
                    break;
                }
            }
            let valid_scheme =
                scheme_start < idx && slice.get(scheme_start).is_some_and(u8::is_ascii_alphabetic);
            let has_non_empty_host = slice.get(idx + 3).is_some_and(|&hb| hb != b'/');
            if valid_scheme && has_non_empty_host {
                return true;
            }
        }
        idx += 1;
    }
    false
}

fn unix_home_prefix_allowed(bytes: &[u8], i: usize) -> bool {
    if i == 0 {
        return true;
    }
    if bytes
        .get(..i)
        .is_some_and(|prefix| prefix.ends_with(b"<HOME>"))
    {
        return false;
    }
    if is_in_url_with_host(bytes, i) {
        return false;
    }
    let Some(&prev) = bytes.get(i - 1) else {
        return true;
    };
    if !prev.is_ascii_alphanumeric() && prev != b'_' {
        return true;
    }
    // Accept `/home/` and `/Users/` when following a path component of an absolute Unix path
    // (e.g., `/var/home/<user>/` or `/mnt/c/Users/<user>/`).
    let mut path_start = i;
    while path_start > 0 {
        let Some(&b) = bytes.get(path_start - 1) else {
            break;
        };
        if b.is_ascii_whitespace()
            || b.is_ascii_control()
            || matches!(
                b,
                b'"' | b'\''
                    | b'`'
                    | b'<'
                    | b'>'
                    | b'|'
                    | b';'
                    | b','
                    | b'('
                    | b')'
                    | b'['
                    | b']'
                    | b'{'
                    | b'}'
                    | b'='
                    | b':'
            )
        {
            break;
        }
        path_start -= 1;
    }
    bytes.get(path_start) == Some(&b'/')
}

fn redact_home_directories(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let tail = input.get(i..).unwrap_or("");

        // Unix `/home/<user>` and macOS/WSL `/Users/<user>` (including prefixed paths such as
        // `/var/home/<user>/` and `/mnt/c/Users/<user>/`, without mangling `scheme://host/...`).
        let unix_prefix_len = if tail.starts_with("/home/") {
            Some(6usize)
        } else if tail.starts_with("/Users/") {
            Some(7usize)
        } else {
            None
        };
        if let Some(plen) = unix_prefix_len {
            if unix_home_prefix_allowed(bytes, i) {
                let user_start = i + plen;
                let mut seg_end = user_start;
                while let Some(&b) = bytes.get(seg_end) {
                    if b == b'/' || is_unix_home_seg_stop(b) {
                        break;
                    }
                    seg_end += 1;
                }
                let has_valid_sep_segment = seg_end > user_start
                    && bytes.get(seg_end) == Some(&b'/')
                    && bytes.get(user_start) != Some(&b' ')
                    && seg_end.checked_sub(1).and_then(|idx| bytes.get(idx)) != Some(&b' ');
                if has_valid_sep_segment {
                    let mut after_seps = seg_end;
                    while bytes.get(after_seps) == Some(&b'/') {
                        after_seps += 1;
                    }
                    out.push_str("<HOME>/");
                    i = after_seps;
                    continue;
                }

                let mut user_end = user_start;
                while let Some(&b) = bytes.get(user_end) {
                    if b == b'/' || is_unix_home_user_stop(b) {
                        break;
                    }
                    user_end += 1;
                }
                if user_end > user_start {
                    out.push_str("<HOME>");
                    i = user_end;
                    continue;
                }
            }
        }

        let boundary_ok = i == 0
            || bytes
                .get(i - 1)
                .is_some_and(|&prev| !prev.is_ascii_alphanumeric() && prev != b'_');

        if boundary_ok {
            // Windows `<Drive>:\Users\<user>\...`, `<Drive>:/Users/<user>/...`,
            // or escaped `<Drive>:\\Users\\<user>\\...`
            if let Some(drive) = bytes.get(i).copied() {
                if drive.is_ascii_alphabetic() && bytes.get(i + 1) == Some(&b':') {
                    let mut sep1_end = i + 2;
                    while bytes.get(sep1_end).copied().is_some_and(is_win_path_sep) {
                        sep1_end += 1;
                    }
                    if sep1_end > i + 2
                        && input
                            .get(sep1_end..)
                            .and_then(|s| strip_ascii_prefix_ignore_case(s, "Users"))
                            .is_some()
                    {
                        let users_end = sep1_end + 5;
                        let mut sep2_end = users_end;
                        while bytes.get(sep2_end).copied().is_some_and(is_win_path_sep) {
                            sep2_end += 1;
                        }
                        if sep2_end > users_end {
                            let user_start = sep2_end;
                            let mut seg_end = user_start;
                            while let Some(&b) = bytes.get(seg_end) {
                                if is_win_path_sep(b) || is_win_home_seg_stop(b) {
                                    break;
                                }
                                seg_end += 1;
                            }
                            let has_valid_sep_segment = seg_end > user_start
                                && bytes.get(seg_end).copied().is_some_and(is_win_path_sep)
                                && bytes.get(user_start) != Some(&b' ')
                                && seg_end.checked_sub(1).and_then(|idx| bytes.get(idx))
                                    != Some(&b' ');
                            if has_valid_sep_segment {
                                let mut after_seps = seg_end;
                                while bytes.get(after_seps).copied().is_some_and(is_win_path_sep) {
                                    after_seps += 1;
                                }
                                out.push_str("<HOME>/");
                                i = after_seps;
                                continue;
                            }

                            let mut user_end = user_start;
                            while let Some(&b) = bytes.get(user_end) {
                                if is_win_path_sep(b) || is_win_home_user_stop(b) {
                                    break;
                                }
                                user_end += 1;
                            }
                            if user_end > user_start {
                                out.push_str("<HOME>");
                                i = user_end;
                                continue;
                            }
                        }
                    }
                }
            }
        }

        let ch = tail.chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static ISSUE_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn make_temp_dir(prefix: &str) -> Result<PathBuf, String> {
        let seq = ISSUE_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rul_issue_report_{prefix}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).map_err(|e| format!("create temp dir: {e}"))?;
        Ok(dir)
    }

    #[cfg(unix)]
    fn write_mock_executable(
        dir: &Path,
        name: &str,
        unix_body: &str,
        _win_body: &str,
    ) -> Result<PathBuf, String> {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join(name);
        fs::write(&path, unix_body).map_err(|e| format!("write mock {name}: {e}"))?;
        let mut perms = fs::metadata(&path)
            .map_err(|e| format!("stat mock {name}: {e}"))?
            .permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&path, perms).map_err(|e| format!("chmod mock {name}: {e}"))?;
        Ok(path)
    }

    #[cfg(windows)]
    fn write_mock_executable(
        dir: &Path,
        name: &str,
        _unix_body: &str,
        win_body: &str,
    ) -> Result<PathBuf, String> {
        let path = dir.join(format!("{name}.cmd"));
        fs::write(&path, win_body).map_err(|e| format!("write mock {name}.cmd: {e}"))?;
        Ok(path)
    }

    #[cfg(not(any(unix, windows)))]
    fn write_mock_executable(
        _dir: &Path,
        _name: &str,
        _unix_body: &str,
        _win_body: &str,
    ) -> Result<PathBuf, String> {
        Err("mock executables are not supported on this target".to_owned())
    }

    fn base_request(category: IssueCategory) -> IssueReportRequest {
        IssueReportRequest {
            action: IssueAction::Preview,
            target: IssueTarget::Auto,
            repo: None,
            category,
            title: "Sample issue title".to_owned(),
            summary: "Sample issue summary with details".to_owned(),
            expected: Some("Expected result 42".to_owned()),
            actual: Some("Observed result 41".to_owned()),
            diagnostic_or_log: None,
            rul_source: None,
            rl_path: None,
            rl_hex: None,
            confirm_token: None,
            user_confirmed: false,
            allow_duplicate: false,
        }
    }

    fn valid_simple_rul() -> &'static str {
        "cap 0x0\nnode $a = ConstI64 i64x1 const_i64=40\nnode $b = ConstI64 i64x1 const_i64=2\nnode $s = Add i64x1 a=$a b=$b\noutput $s\n"
    }

    fn to_hex(bytes: &[u8]) -> String {
        let mut out = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            let _ = write!(out, "{b:02x}");
        }
        out
    }

    #[test]
    fn issue_report_routing_and_triage() -> Result<(), String> {
        let tmp = make_temp_dir("routing")?;
        let fake_gh = tmp.join("missing_gh_binary");
        let mock_git = write_mock_executable(
            &tmp,
            "git",
            "#!/bin/sh\necho 'git@github.com:acme-org/billing-app.git'\n",
            "@echo off\r\necho git@github.com:acme-org/billing-app.git\r\n",
        )?;
        let env = IssueReportEnv {
            project_dir: tmp.clone(),
            gh_bin: fake_gh,
            git_bin: mock_git,
        };

        // 1. Auto-routing: all 5 toolchain categories -> rul-lang/rul.
        for cat in [
            IssueCategory::DifferentialMismatch,
            IssueCategory::AotCodegenError,
            IssueCategory::LinkerInternalError,
            IssueCategory::RoundtripMismatch,
            IssueCategory::StdlibBug,
        ] {
            let mut req = base_request(cat);
            req.rul_source = Some(valid_simple_rul().to_owned());
            let out = execute_issue_report(&req, &env).map_err(|e| e.to_string())?;
            match out {
                IssueReportOutcome::PreviewReady { target_repo, .. } => {
                    assert_eq!(
                        target_repo,
                        RUL_UPSTREAM_REPO,
                        "toolchain category {} should auto-route to {RUL_UPSTREAM_REPO}",
                        cat.as_str()
                    );
                }
                IssueReportOutcome::IssueCreated { .. } => {
                    return Err("preview must not create issue".to_owned());
                }
            }
        }

        // 2. Auto-routing: all 3 project categories -> current_project via git origin remote.
        for cat in [
            IssueCategory::ProjectRuntimeError,
            IssueCategory::ProjectTestFailure,
            IssueCategory::ProjectLogicBug,
        ] {
            let req = base_request(cat);
            let out = execute_issue_report(&req, &env).map_err(|e| e.to_string())?;
            match out {
                IssueReportOutcome::PreviewReady { target_repo, .. } => {
                    assert_eq!(
                        target_repo,
                        "acme-org/billing-app",
                        "project category {} should resolve via git origin",
                        cat.as_str()
                    );
                }
                IssueReportOutcome::IssueCreated { .. } => {
                    return Err("preview must not create issue".to_owned());
                }
            }
        }

        // 3. Explicit repo override on current_project and explicit target overrides.
        let mut explicit_proj = base_request(IssueCategory::DifferentialMismatch);
        explicit_proj.target = IssueTarget::CurrentProject;
        explicit_proj.repo = Some("custom-owner/custom.repo_1".to_owned());
        let out = execute_issue_report(&explicit_proj, &env).map_err(|e| e.to_string())?;
        if let IssueReportOutcome::PreviewReady { target_repo, .. } = out {
            assert_eq!(target_repo, "custom-owner/custom.repo_1");
        } else {
            return Err("expected PreviewReady".to_owned());
        }

        let mut conflicting_upstream = base_request(IssueCategory::StdlibBug);
        conflicting_upstream.target = IssueTarget::RulUpstream;
        conflicting_upstream.repo = Some("someone/else".to_owned());
        let err = execute_issue_report(&conflicting_upstream, &env)
            .err()
            .ok_or_else(|| "expected error for conflicting upstream repo".to_owned())?;
        assert_eq!(
            err.status, "REPO_RESOLUTION_FAILED",
            "unexpected error: {err:?}"
        );

        // 3b. Mixed-case upstream repository slugs must match `rul-lang/rul` case-insensitively
        //     (no conflict under `rul_upstream`, canonicalized to `rul-lang/rul`, and cannot bypass
        //     upstream triage via `current_project` or a mixed-case `git origin`).
        let mut mixed_case_upstream = base_request(IssueCategory::StdlibBug);
        mixed_case_upstream.target = IssueTarget::RulUpstream;
        mixed_case_upstream.repo = Some("Rul-Lang/Rul".to_owned());
        let out_mixed =
            execute_issue_report(&mixed_case_upstream, &env).map_err(|e| e.to_string())?;
        if let IssueReportOutcome::PreviewReady { target_repo, .. } = out_mixed {
            assert_eq!(target_repo, RUL_UPSTREAM_REPO);
        } else {
            return Err("expected PreviewReady for mixed-case rul_upstream".to_owned());
        }

        for mixed_slug in ["Rul-Lang/Rul", "RUL-LANG/RUL", "rul-lang/RUL"] {
            let mut bypass_rul = base_request(IssueCategory::AotCodegenError);
            bypass_rul.target = IssueTarget::CurrentProject;
            bypass_rul.repo = Some(mixed_slug.to_owned());
            bypass_rul.rul_source = Some("not valid rul syntax\n".to_owned());
            let err = execute_issue_report(&bypass_rul, &env)
                .err()
                .ok_or_else(|| {
                    format!("expected REJECTED_UNVERIFIED_PROGRAM for mixed-case {mixed_slug}")
                })?;
            assert_eq!(
                err.status, "REJECTED_UNVERIFIED_PROGRAM",
                "unexpected error: {err:?}"
            );
            assert_eq!(err.recommended_tool, Some("rul_diagnose_and_repair_hint"));

            let mut bypass_log = base_request(IssueCategory::DifferentialMismatch);
            bypass_log.target = IssueTarget::CurrentProject;
            bypass_log.repo = Some(mixed_slug.to_owned());
            bypass_log.diagnostic_or_log = Some("failed with RUL-E014".to_owned());
            let err = execute_issue_report(&bypass_log, &env)
                .err()
                .ok_or_else(|| {
                    format!(
                        "expected REJECTED_UNVERIFIED_PROGRAM for mixed-case log on {mixed_slug}"
                    )
                })?;
            assert_eq!(
                err.status, "REJECTED_UNVERIFIED_PROGRAM",
                "unexpected error: {err:?}"
            );
            assert_eq!(err.recommended_tool, Some("rul_diagnose_and_repair_hint"));
        }

        // Mixed-case `git origin` pointing at `Rul-Lang/Rul` must also enforce upstream triage.
        let mock_git_upstream_mixed = write_mock_executable(
            &tmp,
            "git_upstream_mixed",
            "#!/bin/sh\necho 'https://github.com/Rul-Lang/Rul.git'\n",
            "@echo off\r\necho https://github.com/Rul-Lang/Rul.git\r\n",
        )?;
        let env_mixed_git = IssueReportEnv {
            project_dir: tmp.clone(),
            gh_bin: env.gh_bin.clone(),
            git_bin: mock_git_upstream_mixed,
        };
        let mut git_bypass = base_request(IssueCategory::AotCodegenError);
        git_bypass.target = IssueTarget::CurrentProject;
        git_bypass.rul_source = Some("broken rul\n".to_owned());
        let err = execute_issue_report(&git_bypass, &env_mixed_git)
            .err()
            .ok_or_else(|| {
                "expected REJECTED_UNVERIFIED_PROGRAM for mixed-case git origin".to_owned()
            })?;
        assert_eq!(
            err.status, "REJECTED_UNVERIFIED_PROGRAM",
            "unexpected error: {err:?}"
        );
        assert_eq!(err.target_repo.as_deref(), Some(RUL_UPSTREAM_REPO));

        // 4. Remote URL parsing across HTTPS, SCP-style SSH, and ssh:// with optional port/.git.
        for (url, expected) in [
            ("https://github.com/rul-lang/rul", "rul-lang/rul"),
            ("https://github.com/rul-lang/rul.git", "rul-lang/rul"),
            ("https://github.com/acme/my.app_2.git/", "acme/my.app_2"),
            (
                "https://user:secret@github.com/acme/private.git",
                "acme/private",
            ),
            ("git@github.com:acme/service", "acme/service"),
            ("git@github.com:acme/service.git", "acme/service"),
            ("ssh://git@github.com/acme/worker", "acme/worker"),
            ("ssh://git@github.com/acme/worker.git", "acme/worker"),
            ("ssh://git@github.com:22/acme/worker.git", "acme/worker"),
            ("ssh://git@github.com:443/acme/worker", "acme/worker"),
            ("https://github.com/acme/.github.git", "acme/.github"),
            ("git@github.com:acme/.github.git", "acme/.github"),
        ] {
            let parsed = parse_github_remote_url(url)?;
            assert_eq!(parsed, expected, "failed parsing URL {url}");
        }

        for good_slug in ["owner/.github", "acme/.dotfiles", "acme/my_repo.1"] {
            assert_eq!(
                validate_github_repo_slug(good_slug)?,
                good_slug,
                "must accept legitimate repo slug '{good_slug}'"
            );
        }

        // 5. Reject malformed, non-GitHub, traversal (`..`), and flag-injected (`-x/...`) inputs.
        for bad_url in [
            "",
            "https://gitlab.com/acme/app.git",
            "https://github.com.evil.com/acme/app.git",
            "git@bitbucket.org:acme/app.git",
            "http://github.com/acme/app.git",
            "https://github.com/acme/../evil",
            "https://github.com/acme/.git",
            "https://github.com/acme/..git",
            "https://github.com/-x/repo",
            "https://github.com/acme/-repo",
            "https://github.com/acme/repo/extra",
            "ssh://git@github.com:0/acme/repo",
            "ssh://evil@github.com/acme/repo",
            "file:///tmp/local.git",
        ] {
            assert!(
                parse_github_remote_url(bad_url).is_err(),
                "must reject invalid remote URL '{bad_url}'"
            );
        }

        for bad_slug in [
            "",
            "onlyowner",
            "a/b/c",
            "../evil",
            ".owner/repo",
            "owner/.",
            "owner/..",
            "owner/foo..bar",
            "-x/repo",
            "owner/-repo",
            "owner/trailing.",
            "owner/space repo",
        ] {
            assert!(
                validate_github_repo_slug(bad_slug).is_err(),
                "must reject invalid repo slug '{bad_slug}'"
            );
        }

        // 6. Upstream triage rejects unverified user .rul/.rl authoring errors (`RUL-E001..RUL-E087`, `RUL-E089..RUL-E093`).
        for cat in [
            IssueCategory::DifferentialMismatch,
            IssueCategory::AotCodegenError,
            IssueCategory::RoundtripMismatch,
        ] {
            // 6a. Broken `.rul` syntax (`RUL-E014`)
            let mut req_syntax = base_request(cat);
            req_syntax.rul_source = Some("not valid rul syntax\n".to_owned());
            let err = execute_issue_report(&req_syntax, &env)
                .err()
                .ok_or_else(|| "expected REJECTED_UNVERIFIED_PROGRAM on syntax error".to_owned())?;
            assert_eq!(
                err.status, "REJECTED_UNVERIFIED_PROGRAM",
                "unexpected error: {err:?}"
            );
            assert_eq!(err.recommended_tool, Some("rul_diagnose_and_repair_hint"));
            assert!(err.message.contains("rul_diagnose_and_repair_hint"));
            assert!(err.diagnostic.is_some());

            // 6b. Verifier failure (e.g. `CAP_STDIO` opcode without `cap STDIO` -> `RUL-E033`)
            let mut req_cap = base_request(cat);
            req_cap.rul_source =
                Some("cap 0x0\nnode $c = SysArgc i64x1 a=0 b=0\noutput $c\n".to_owned());
            let err = execute_issue_report(&req_cap, &env)
                .err()
                .ok_or_else(|| "expected REJECTED_UNVERIFIED_PROGRAM on RUL-E033".to_owned())?;
            assert_eq!(
                err.status, "REJECTED_UNVERIFIED_PROGRAM",
                "unexpected error: {err:?}"
            );
            assert_eq!(err.diagnostic.as_ref().map(|d| d.code), Some("RUL-E033"));

            // 6c. Corrupted `.rl` bytes via `rl_hex` (`RUL-E001` BadMagic)
            let mut req_bad_rl = base_request(cat);
            req_bad_rl.rl_hex = Some("deadbeef".repeat(16));
            let err = execute_issue_report(&req_bad_rl, &env)
                .err()
                .ok_or_else(|| "expected REJECTED_UNVERIFIED_PROGRAM on bad rl_hex".to_owned())?;
            assert_eq!(
                err.status, "REJECTED_UNVERIFIED_PROGRAM",
                "unexpected error: {err:?}"
            );
            assert_eq!(err.diagnostic.as_ref().map(|d| d.code), Some("RUL-E001"));

            // 6d. Diagnostic log containing `RUL-E087` or `RUL-E089` or `RUL-E093`
            for blocked_code in ["RUL-E001", "RUL-E042", "RUL-E087", "RUL-E089", "RUL-E093"] {
                let mut req_log = base_request(cat);
                req_log.diagnostic_or_log = Some(format!("compiler failed with [{blocked_code}]"));
                let err = execute_issue_report(&req_log, &env).err().ok_or_else(|| {
                    format!("expected REJECTED_UNVERIFIED_PROGRAM for {blocked_code}")
                })?;
                assert_eq!(
                    err.status, "REJECTED_UNVERIFIED_PROGRAM",
                    "unexpected error: {err:?}"
                );
                assert!(err.message.contains("rul_diagnose_and_repair_hint"));
            }
        }

        // 7. Explicitly allowed: `RUL-E088` (LinkedVerifyFailed), `stdlib_bug` on upstream, and project categories on `current_project`.
        let mut req_e088 = base_request(IssueCategory::LinkerInternalError);
        req_e088.diagnostic_or_log = Some("linker hit [RUL-E088] LinkedVerifyFailed".to_owned());
        assert!(execute_issue_report(&req_e088, &env).is_ok());

        let mut req_e088_diff = base_request(IssueCategory::DifferentialMismatch);
        req_e088_diff.diagnostic_or_log = Some("seen [RUL-E088] after link".to_owned());
        assert!(execute_issue_report(&req_e088_diff, &env).is_ok());

        let mut req_stdlib = base_request(IssueCategory::StdlibBug);
        req_stdlib.diagnostic_or_log = Some("stdlib failed with RUL-E033".to_owned());
        assert!(execute_issue_report(&req_stdlib, &env).is_ok());

        let mut req_proj = base_request(IssueCategory::ProjectRuntimeError);
        req_proj.diagnostic_or_log = Some("app diagnostic RUL-E019".to_owned());
        req_proj.rul_source = Some("broken draft rul\n".to_owned());
        assert!(execute_issue_report(&req_proj, &env).is_ok());

        // 8. Verified `.rl` via `rl_hex` is losslessly decompiled into fenced ```rul block.
        let prog = assemble_rul(valid_simple_rul()).map_err(|e| e.to_string())?;
        let rl_bytes = prog.to_rl_bytes();
        let mut req_rl_hex = base_request(IssueCategory::DifferentialMismatch);
        req_rl_hex.rl_hex = Some(to_hex(&rl_bytes));
        let out_hex = execute_issue_report(&req_rl_hex, &env).map_err(|e| e.to_string())?;
        if let IssueReportOutcome::PreviewReady { markdown_body, .. } = out_hex {
            assert!(markdown_body.contains("```rul\n"));
            assert!(markdown_body.contains("ConstI64"));
        } else {
            return Err("expected PreviewReady for valid rl_hex".to_owned());
        }

        let _ = fs::remove_dir_all(&tmp);
        Ok(())
    }

    #[test]
    fn issue_report_preview_redaction_and_dedup() -> Result<(), String> {
        let tmp = make_temp_dir("preview_redaction")?;
        let gh_log = tmp.join("gh_calls.log");
        let gh_log_str = gh_log.display().to_string();

        let unix_gh = format!(
            "#!/bin/sh\nprintf '%s\\n' \"$*\" >> '{gh_log_str}'\nif [ \"$1\" = \"issue\" ] && [ \"$2\" = \"list\" ]; then\n  printf '[{{\"number\":17,\"title\":\"[project_runtime_error] Existing match\",\"state\":\"OPEN\",\"url\":\"https://github.com/acme/app/issues/17\"}}]\\n'\n  exit 0\nfi\necho 'UNEXPECTED_GH_CREATE' >&2\nexit 99\n"
        );
        let win_gh = format!(
            "@echo off\r\necho %* >> \"{gh_log_str}\"\r\nif \"%~1\"==\"issue\" if \"%~2\"==\"list\" goto do_list\r\necho UNEXPECTED_GH_CREATE 1>&2\r\nexit /b 99\r\n:do_list\r\necho [{{\"number\":17,\"title\":\"[project_runtime_error] Existing match\",\"state\":\"OPEN\",\"url\":\"https://github.com/acme/app/issues/17\"}}]\r\nexit /b 0\r\n"
        );
        let mock_gh = write_mock_executable(&tmp, "gh", &unix_gh, &win_gh)?;

        let env = IssueReportEnv {
            project_dir: tmp.clone(),
            gh_bin: mock_gh,
            git_bin: PathBuf::from("git"),
        };

        let mut req = base_request(IssueCategory::ProjectRuntimeError);
        req.target = IssueTarget::CurrentProject;
        req.repo = Some("acme/app".to_owned());
        req.title = "Crash in /home/alice/app with ghp_SecretToken123456".to_owned();
        req.summary = concat!(
            "Secrets: ghp_AAA111 gho_BBB222 ghu_CCC333 ghs_DDD444 ghr_EEE555 ",
            "github_pat_11XYZ_999 sk-proj-OpenAiSecret999 AKIAIOSFODNN7EXAMPLE ",
            "Bearer eyJhbGciOiJIUzI1NiJ9.payload ",
            "https://deploy:MySuperPass@github.com/acme/private.git"
        )
        .to_owned();
        req.expected = Some("Read config from /Users/bob/workspace/cfg.toml".to_owned());
        req.actual = Some(r"Failed at C:\Users\charlie\repo\main.rul".to_owned());
        req.diagnostic_or_log = Some(
            "Authorization: Basic dXNlcjpwYXNz\nTOKEN=tok_raw_1\nSECRET=sec_raw_2\nPASSWORD=pw_raw_3\nAPI_KEY=ak_raw_4\nPRIVATE_KEY=\"pk_raw_5\""
                .to_owned(),
        );

        let out1 = execute_issue_report(&req, &env).map_err(|e| e.to_string())?;
        let out2 = execute_issue_report(&req, &env).map_err(|e| e.to_string())?;

        match (&out1, &out2) {
            (
                IssueReportOutcome::PreviewReady {
                    target_repo,
                    fingerprint: fp1,
                    confirm_token: tok1,
                    gh_ready,
                    gh_warning,
                    duplicate_issues,
                    title,
                    markdown_body,
                    ..
                },
                IssueReportOutcome::PreviewReady {
                    fingerprint: fp2,
                    confirm_token: tok2,
                    ..
                },
            ) => {
                assert_eq!(target_repo, "acme/app");
                assert_eq!(fp1, fp2, "fingerprint must be deterministic");
                assert_eq!(tok1, tok2, "confirm_token must be deterministic");
                assert!(fp1.starts_with("rul-fp:") && fp1.len() == 7 + 16);
                assert!(tok1.starts_with("rul-confirm-") && tok1.len() == 12 + 16);
                assert!(*gh_ready);
                assert!(gh_warning.is_none());
                assert_eq!(duplicate_issues.len(), 1);
                let first_dup = duplicate_issues
                    .first()
                    .ok_or_else(|| "missing duplicate issue".to_owned())?;
                assert_eq!(first_dup.number, 17);
                assert_eq!(first_dup.state, "OPEN");
                assert_eq!(first_dup.url, "https://github.com/acme/app/issues/17");

                // Metadata & fingerprint embedded visibly in Markdown body.
                assert!(markdown_body.contains(fp1));
                assert!(markdown_body.contains(env!("CARGO_PKG_VERSION")));
                assert!(markdown_body.contains(std::env::consts::OS));
                assert!(markdown_body.contains(std::env::consts::ARCH));

                // All secrets & home directories must be redacted across title and body.
                let combined = format!("{title}\n{markdown_body}");
                for leaked in [
                    "ghp_SecretToken123456",
                    "ghp_AAA111",
                    "gho_BBB222",
                    "ghu_CCC333",
                    "ghs_DDD444",
                    "ghr_EEE555",
                    "github_pat_11XYZ_999",
                    "sk-proj-OpenAiSecret999",
                    "AKIAIOSFODNN7EXAMPLE",
                    "eyJhbGciOiJIUzI1NiJ9.payload",
                    "MySuperPass",
                    "dXNlcjpwYXNz",
                    "tok_raw_1",
                    "sec_raw_2",
                    "pw_raw_3",
                    "ak_raw_4",
                    "pk_raw_5",
                    "/home/alice/",
                    "/Users/bob/",
                    r"C:\Users\charlie\",
                ] {
                    assert!(
                        !combined.contains(leaked),
                        "sensitive value '{leaked}' leaked into preview output:\n{combined}"
                    );
                }
                assert!(title.contains("<HOME>/app"));
                assert!(markdown_body.contains("<HOME>/workspace/cfg.toml"));
                assert!(markdown_body.contains("<HOME>/repo"));
                assert!(markdown_body
                    .contains("https://[REDACTED_CREDENTIALS]@github.com/acme/private.git"));
                assert!(markdown_body.contains("Bearer [REDACTED_SECRET]"));
                assert!(markdown_body.contains("Authorization: [REDACTED_SECRET]"));

                // Redaction must be idempotent.
                assert_eq!(
                    redact_sensitive_text(markdown_body),
                    *markdown_body,
                    "redaction must be idempotent"
                );

                // JSON output contains required preview fields.
                let json = out1.to_json();
                assert!(json.contains(r#""status":"PREVIEW_READY""#));
                assert!(json.contains(r#""confirmation_required":true"#));
                assert!(json.contains(&format!(r#""confirm_token":"{tok1}""#)));
            }
            _ => return Err("expected PreviewReady outcomes".to_owned()),
        }

        // Verify mock `gh` received only `issue list`, NEVER `issue create`.
        // Note: on Windows `cmd.exe`, Rust quotes arguments containing `=`, so normalize quotes.
        let log_contents = fs::read_to_string(&gh_log).map_err(|e| e.to_string())?;
        let normalized_log = log_contents.replace('"', "");
        assert!(normalized_log.contains("issue list --repo=acme/app --state=all --search=rul-fp:"));
        assert!(!normalized_log.contains("issue create"));

        // Graceful degradation when `gh` is absent -> preview still succeeds with `gh_ready: false`.
        let missing_env = IssueReportEnv {
            project_dir: tmp.clone(),
            gh_bin: tmp.join("nonexistent_gh_exe"),
            git_bin: PathBuf::from("git"),
        };
        let degraded = execute_issue_report(&req, &missing_env).map_err(|e| e.to_string())?;
        match degraded {
            IssueReportOutcome::PreviewReady {
                gh_ready,
                gh_warning,
                duplicate_issues,
                ..
            } => {
                assert!(!gh_ready);
                assert!(gh_warning.is_some());
                assert!(duplicate_issues.is_empty());
            }
            IssueReportOutcome::IssueCreated { .. } => {
                return Err("preview must not create issue".to_owned());
            }
        }

        // Graceful degradation when `gh` is unauthenticated (exits non-zero).
        let unauth_gh = write_mock_executable(
            &tmp,
            "gh_unauth",
            "#!/bin/sh\necho 'To get started with GitHub CLI, please run: gh auth login' >&2\nexit 4\n",
            "@echo off\r\necho To get started with GitHub CLI, please run: gh auth login 1>&2\r\nexit /b 4\r\n",
        )?;
        let unauth_env = IssueReportEnv {
            project_dir: tmp.clone(),
            gh_bin: unauth_gh,
            git_bin: PathBuf::from("git"),
        };
        let unauth_out = execute_issue_report(&req, &unauth_env).map_err(|e| e.to_string())?;
        match unauth_out {
            IssueReportOutcome::PreviewReady {
                gh_ready,
                gh_warning,
                ..
            } => {
                assert!(!gh_ready);
                assert!(gh_warning
                    .as_deref()
                    .is_some_and(|w| w.contains("gh auth login")));
            }
            IssueReportOutcome::IssueCreated { .. } => {
                return Err("preview must not create issue".to_owned());
            }
        }

        // Regression coverage for Windows spaced/non-ASCII/escaped profile paths and Unix non-ASCII paths.
        let mut win_profile_req = base_request(IssueCategory::ProjectRuntimeError);
        win_profile_req.target = IssueTarget::CurrentProject;
        win_profile_req.repo = Some("acme/app".to_owned());
        win_profile_req.title =
            r#"failed to open "C:\Users\John Smith\source\app\main.rul" or /home/josé/app/main.rul"#
                .to_owned();
        win_profile_req.summary = concat!(
            r#"Backslash space: failed to open "C:\Users\John Smith\source\app\main.rul""#,
            "\n",
            "Forward slash space: C:/Users/John Smith/source/app/main.rul\n",
            r"Non-ASCII Windows: C:\Users\Trần\repo\main.rul",
            "\n",
            "Non-ASCII Unix: /home/josé/app/main.rul\n",
            r"Escaped Windows: C:\\Users\\charlie\\repo\\main.rl",
        )
        .to_owned();
        win_profile_req.expected = Some(r"HOME=C:\Users\Trần".to_owned());
        win_profile_req.actual = Some(
            r"C:\Users\alice: see C:\Users\charlie\file.rul and C:\Users\alice /tmp/out".to_owned(),
        );

        let win_preview =
            execute_issue_report(&win_profile_req, &missing_env).map_err(|e| e.to_string())?;
        match win_preview {
            IssueReportOutcome::PreviewReady {
                title,
                markdown_body,
                ..
            } => {
                let combined = format!("{title}\n{markdown_body}");
                for leaked in ["Smith", "John", "Trần", "charlie", "josé", "alice"] {
                    assert!(
                        !combined.contains(leaked),
                        "profile segment '{leaked}' leaked into preview output:\n{combined}"
                    );
                }
                assert!(title.contains(r#"failed to open "<HOME>/source\app\main.rul""#));
                assert!(title.contains("<HOME>/app/main.rul"));
                assert!(markdown_body
                    .contains(r#"Backslash space: failed to open "<HOME>/source\app\main.rul""#));
                assert!(markdown_body.contains("Forward slash space: <HOME>/source/app/main.rul"));
                assert!(markdown_body.contains(r"Non-ASCII Windows: <HOME>/repo\main.rul"));
                assert!(markdown_body.contains("Non-ASCII Unix: <HOME>/app/main.rul"));
                assert!(markdown_body.contains(r"Escaped Windows: <HOME>/repo\\main.rl"));
                assert!(markdown_body.contains("HOME=<HOME>"));
                assert!(markdown_body.contains(r"<HOME>: see <HOME>/file.rul and <HOME> /tmp/out"));

                // Redaction must remain idempotent across both title and body.
                assert_eq!(redact_sensitive_text(&title), title);
                assert_eq!(redact_sensitive_text(&markdown_body), markdown_body);
            }
            IssueReportOutcome::IssueCreated { .. } => {
                return Err("preview must not create issue".to_owned());
            }
        }

        // Regression coverage for Unix/macOS/WSL/Fedora home paths, URL preservation,
        // quoted Authorization headers, and suffix-matched KV secrets.
        let mut extended_req = base_request(IssueCategory::ProjectRuntimeError);
        extended_req.target = IssueTarget::CurrentProject;
        extended_req.repo = Some("acme/app".to_owned());
        extended_req.title =
            "Leak check in /home/alice@corp.example.com/project/main.rul and /Users/John Smith/x"
                .to_owned();
        extended_req.summary = concat!(
            "SSSD: /home/alice@corp.example.com/project/main.rul\n",
            "Plus: /home/alice+dev/src/app.rul\n",
            "Pipe: cwd=/home/alice|tee\n",
            "Fedora: /var/home/alice/project\n",
            "WSL: /mnt/c/Users/alice/project\n",
            "macOS space: /Users/John Smith/x\n",
            "Nested home: /home/alice/home/bob/x\n",
            "File URI: file:///home/alice/app\n",
            "Punct: /home/alice! /home/bob# /home/ivan%2F ",
            r"C:\Users\hank!",
            "\n",
            "URLs: https://example.com/home/about https://example.com/var/home/docs http://localhost:8080/Users/profile",
        )
        .to_owned();
        extended_req.expected = Some(
            concat!(
                r#"Authorization: "Basic dXNlcjpwYXNz""#,
                "\n",
                "headers: { Authorization: 'Basic dXNlcjpwYXNz' }\n",
                r#"{"Authorization": "Bearer json_bearer_99", "Accept": "application/json"}"#,
                "\n",
                r#"curl -H "Authorization: Basic dXNlcjpwYXNz" https://example.com/home/docs"#,
            )
            .to_owned(),
        );
        extended_req.actual = Some(
            concat!(
                "PGPASSWORD=s3cret_pg\n",
                "MYTOKEN=my_raw_tok\n",
                "apiToken=camel_tok_1\n",
                "clientSecret=camel_sec_2\n",
                "apiKey=camel_key_3",
            )
            .to_owned(),
        );

        let extended_preview =
            execute_issue_report(&extended_req, &missing_env).map_err(|e| e.to_string())?;
        match extended_preview {
            IssueReportOutcome::PreviewReady {
                title,
                markdown_body,
                ..
            } => {
                let combined = format!("{title}\n{markdown_body}");
                for leaked in [
                    "alice@corp.example.com",
                    "corp.example.com",
                    "alice+dev",
                    "alice",
                    "John",
                    "Smith",
                    "ivan",
                    "hank",
                    "dXNlcjpwYXNz",
                    "json_bearer_99",
                    "s3cret_pg",
                    "my_raw_tok",
                    "camel_tok_1",
                    "camel_sec_2",
                    "camel_key_3",
                ] {
                    assert!(
                        !combined.contains(leaked),
                        "sensitive value '{leaked}' leaked into preview output:\n{combined}"
                    );
                }
                assert!(title.contains("<HOME>/project/main.rul"));
                assert!(title.contains("<HOME>/x"));
                assert!(markdown_body.contains("SSSD: <HOME>/project/main.rul"));
                assert!(markdown_body.contains("Plus: <HOME>/src/app.rul"));
                assert!(markdown_body.contains("Pipe: cwd=<HOME>|tee"));
                assert!(markdown_body.contains("Fedora: /var<HOME>/project"));
                assert!(markdown_body.contains("WSL: /mnt/c<HOME>/project"));
                assert!(markdown_body.contains("macOS space: <HOME>/x"));
                assert!(markdown_body.contains("Nested home: <HOME>/home/bob/x"));
                assert!(markdown_body.contains("File URI: file://<HOME>/app"));
                assert!(markdown_body.contains("Punct: <HOME> <HOME> <HOME> <HOME>"));
                // URLs with hosts must not be mangled.
                assert!(markdown_body.contains("https://example.com/home/about"));
                assert!(markdown_body.contains("https://example.com/var/home/docs"));
                assert!(markdown_body.contains("http://localhost:8080/Users/profile"));
                // Quoted Authorization headers and quoted JSON keys must be redacted cleanly.
                assert!(markdown_body.contains(r#"Authorization: "[REDACTED_SECRET]""#));
                assert!(markdown_body.contains("headers: { Authorization: '[REDACTED_SECRET]' }"));
                assert!(markdown_body.contains(
                    r#"{"Authorization": "[REDACTED_SECRET]", "Accept": "application/json"}"#
                ));
                assert!(markdown_body.contains(
                    r#"curl -H "Authorization: [REDACTED_SECRET]" https://example.com/home/docs"#
                ));
                // Suffix-matched KV secrets must be redacted.
                assert!(markdown_body.contains("PGPASSWORD=[REDACTED_SECRET]"));
                assert!(markdown_body.contains("MYTOKEN=[REDACTED_SECRET]"));
                assert!(markdown_body.contains("apiToken=[REDACTED_SECRET]"));
                assert!(markdown_body.contains("clientSecret=[REDACTED_SECRET]"));
                assert!(markdown_body.contains("apiKey=[REDACTED_SECRET]"));

                // Redaction must remain idempotent across all newly covered forms.
                assert_eq!(redact_sensitive_text(&title), title);
                assert_eq!(redact_sensitive_text(&markdown_body), markdown_body);
            }
            IssueReportOutcome::IssueCreated { .. } => {
                return Err("preview must not create issue".to_owned());
            }
        }

        // Regression coverage for arbitrary URI schemes (postgres://, redis://, mongodb://,
        // mongodb+srv://) with RFC 3986 userinfo punctuation `,`, `'`, `)` before `@`,
        // `.rul` opcode preservation during redaction, case-insensitive repo fingerprinting,
        // and control-character / formatted-title-length rejection.
        let uri_sample = concat!(
            "PG: postgres://admin:p,a's)s@db.example.com:5432/prod\n",
            "Redis: (redis://:my,pass)word@redis.internal:6379/0)\n",
            "Mongo: mongodb+srv://app:sec'ret,1)@cluster0.example.net/db\n",
            "MongoList: mongodb://user:pass@127.0.0.1:27017,127.0.0.2:27017/mydb\n",
            "Quoted: 'postgres://u:p's@db.local:5432'\n",
            "IPv6: postgres://user:v6pass@[::1]:5432/db\n",
            "HTTPS: (https://user:p)ss,w'rd@github.com/acme/private.git)",
        );
        let redacted_uris = redact_sensitive_text(uri_sample);
        for leaked in [
            "p,a's)s",
            "my,pass)word",
            "sec'ret,1)",
            "user:pass",
            "u:p's",
            "v6pass",
            "p)ss,w'rd",
        ] {
            assert!(
                !redacted_uris.contains(leaked),
                "URI credential '{leaked}' leaked:\n{redacted_uris}"
            );
        }
        assert!(
            redacted_uris.contains("postgres://[REDACTED_CREDENTIALS]@db.example.com:5432/prod")
        );
        assert!(redacted_uris.contains("(redis://[REDACTED_CREDENTIALS]@redis.internal:6379/0)"));
        assert!(
            redacted_uris.contains("mongodb+srv://[REDACTED_CREDENTIALS]@cluster0.example.net/db")
        );
        assert!(redacted_uris
            .contains("mongodb://[REDACTED_CREDENTIALS]@127.0.0.1:27017,127.0.0.2:27017/mydb"));
        assert!(redacted_uris.contains("'postgres://[REDACTED_CREDENTIALS]@db.local:5432'"));
        assert!(redacted_uris.contains("postgres://[REDACTED_CREDENTIALS]@[::1]:5432/db"));
        assert!(
            redacted_uris.contains("(https://[REDACTED_CREDENTIALS]@github.com/acme/private.git)")
        );
        assert_eq!(redact_sensitive_text(&redacted_uris), redacted_uris);

        // `.rul` reproducer sanitization must preserve opcode lines like `node $token = ConstI64`
        // while redacting `KEY=VALUE` inside `#` comments and quoted strings, plus prefixed tokens,
        // `Bearer `, URL userinfo, and `<HOME>` paths everywhere.
        let rul_repro = concat!(
            "# repro from /home/alice/app with API_KEY=comment_secret_1\n",
            "cap 0x0\n",
            "# string note: \"TOKEN=str_secret_2\" and API_KEY=\\\"escaped_secret_3\\\"\n",
            "const_data \"PASSWORD=inline_str_secret ghp_RulTok999 Bearer rul_jwt_tok postgres://u:p@db.local/x /Users/bob/src\"\n",
            "node $token = ConstI64 i64x1 const_i64=40\n",
            "node $password = ConstI64 i64x1 const_i64=2\n",
            "node $api_key = Add i64x1 a=$token b=$password\n",
            "output $api_key\n",
        );
        let mut rul_req = base_request(IssueCategory::ProjectRuntimeError);
        rul_req.target = IssueTarget::CurrentProject;
        rul_req.repo = Some("Acme/MyApp".to_owned());
        rul_req.rul_source = Some(rul_repro.to_owned());
        let rul_preview =
            execute_issue_report(&rul_req, &missing_env).map_err(|e| e.to_string())?;
        let fp_upper = match rul_preview {
            IssueReportOutcome::PreviewReady {
                fingerprint,
                markdown_body,
                ..
            } => {
                assert!(markdown_body.contains("node $token = ConstI64 i64x1 const_i64=40"));
                assert!(markdown_body.contains("node $password = ConstI64 i64x1 const_i64=2"));
                assert!(markdown_body.contains("node $api_key = Add i64x1 a=$token b=$password"));
                assert!(markdown_body.contains("API_KEY=[REDACTED_SECRET]"));
                assert!(markdown_body.contains("PASSWORD=[REDACTED_SECRET]"));
                assert!(markdown_body.contains("postgres://[REDACTED_CREDENTIALS]@db.local/x"));
                assert!(markdown_body.contains("<HOME>/app"));
                assert!(markdown_body.contains("<HOME>/src"));
                for leaked in [
                    "comment_secret_1",
                    "str_secret_2",
                    "escaped_secret_3",
                    "inline_str_secret",
                    "ghp_RulTok999",
                    "rul_jwt_tok",
                    "u:p@",
                    "/home/alice/",
                    "/Users/bob/",
                ] {
                    assert!(
                        !markdown_body.contains(leaked),
                        "sensitive value '{leaked}' leaked in .rul reproducer:\n{markdown_body}"
                    );
                }
                assert_eq!(
                    redact_rul_reproducer(&redact_rul_reproducer(rul_repro)),
                    redact_rul_reproducer(rul_repro)
                );
                fingerprint
            }
            IssueReportOutcome::IssueCreated { .. } => {
                return Err("preview must not create issue".to_owned());
            }
        };

        // Case differences in `owner/repo` must not split duplicate fingerprints.
        let mut rul_req_lower = rul_req;
        rul_req_lower.repo = Some("acme/myapp".to_owned());
        let rul_preview_lower =
            execute_issue_report(&rul_req_lower, &missing_env).map_err(|e| e.to_string())?;
        match rul_preview_lower {
            IssueReportOutcome::PreviewReady { fingerprint, .. } => {
                assert_eq!(
                    fp_upper, fingerprint,
                    "repo slug case differences must yield identical fingerprint"
                );
            }
            IssueReportOutcome::IssueCreated { .. } => {
                return Err("preview must not create issue".to_owned());
            }
        }

        // Control characters in `title` (NUL, ESC, BEL, CR, LF, TAB, DEL, C1 CSI) must be rejected.
        for bad_title in [
            "Crash\0with nul",
            "Crash \x1b[31mred\x1b[0m",
            "Crash\x07bell",
            "Line1\nLine2",
            "Line1\rLine2",
            "Tab\there",
            "Del\x7fchar",
            "CSI\u{009b}31m",
        ] {
            let mut ctrl_req = req.clone();
            ctrl_req.title = bad_title.to_owned();
            assert_eq!(
                execute_issue_report(&ctrl_req, &missing_env)
                    .err()
                    .map(|e| e.status),
                Some("INVALID_REQUEST"),
                "must reject control character in title '{bad_title:?}'"
            );
        }

        // Formatted title exceeding 256 chars after redaction/prefixing must fail closed.
        let mut expanded_title_req = req.clone();
        expanded_title_req.title = "sk-abc ".repeat(25);
        assert!(expanded_title_req.title.chars().count() <= MAX_ISSUE_TITLE_CHARS);
        assert_eq!(
            execute_issue_report(&expanded_title_req, &missing_env)
                .err()
                .map(|e| e.status),
            Some("INVALID_REQUEST")
        );

        // Bounded input validation.
        let mut oversized_title = req.clone();
        oversized_title.title = "a".repeat(MAX_ISSUE_TITLE_CHARS + 1);
        assert_eq!(
            execute_issue_report(&oversized_title, &missing_env)
                .err()
                .map(|e| e.status),
            Some("INVALID_REQUEST")
        );

        let mut oversized_summary = req.clone();
        oversized_summary.summary = "x".repeat(MAX_ISSUE_TEXT_BYTES + 1);
        assert_eq!(
            execute_issue_report(&oversized_summary, &missing_env)
                .err()
                .map(|e| e.status),
            Some("INVALID_REQUEST")
        );

        let mut oversized_rul = req;
        oversized_rul.rul_source = Some("x".repeat(MAX_ISSUE_RUL_SOURCE_BYTES + 1));
        assert_eq!(
            execute_issue_report(&oversized_rul, &missing_env)
                .err()
                .map(|e| e.status),
            Some("INVALID_REQUEST")
        );

        let _ = fs::remove_dir_all(&tmp);
        Ok(())
    }

    #[test]
    fn issue_report_body_size_limits_fail_closed() -> Result<(), String> {
        use crate::linker::{link_modules, LinkOptions};
        use crate::mcp_catalog::stdlib_module_source;
        use crate::suite10::save_rl_file;

        let tmp = make_temp_dir("body_limits")?;
        let gh_log = tmp.join("gh_should_not_run.log");
        let gh_log_str = gh_log.display().to_string();

        let unix_gh = format!("#!/bin/sh\necho \"$*\" >> '{gh_log_str}'\nexit 99\n");
        let win_gh = format!("@echo off\r\necho %* >> \"{gh_log_str}\"\r\nexit /b 99\r\n");
        let mock_gh = write_mock_executable(&tmp, "gh", &unix_gh, &win_gh)?;

        let env = IssueReportEnv {
            project_dir: tmp.clone(),
            gh_bin: mock_gh,
            git_bin: PathBuf::from("git"),
        };

        // (a) A real verified `.rl` binary linked with stdlib `vec` (`> 32 KiB` decompiled `.rul`)
        //     must fail closed at `preview` (and `submit`) with `BODY_TOO_LARGE` and zero `gh` calls.
        let vec_src =
            stdlib_module_source("vec").ok_or_else(|| "missing embedded stdlib/vec".to_owned())?;
        let vec_mod = assemble_rul(vec_src).map_err(|e| format!("assemble vec: {e}"))?;
        let caller_rul = concat!(
            "cap 0x0\n",
            "import region vec.meta 0\n",
            "import region vec.i64_data 1\n",
            "import func vec::new_i64 0\n",
            "proof 1 rule=region_decl target=0 lo=4096 hi=4096 witness=i64:plain\n",
            "proof 2 rule=region_decl target=1 lo=0 hi=4194304 witness=i64:plain\n",
            "proof 3 rule=func_sig target=0 lo=1 hi=i64 witness=i64\n",
            "proof 4 rule=func_sig target=1 lo=0 hi=0 witness=i64\n",
            "proof 5 rule=func_region_effect func=0 slot=0 pre=owned post=owned\n",
            "proof 6 rule=func_region_effect func=0 slot=1 pre=owned post=owned\n",
            "proof 7 rule=func_region_effect func=1 slot=0 pre=owned post=owned\n",
            "proof 8 rule=func_region_effect func=1 slot=1 pre=owned post=owned\n",
            "node $f1 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0\n",
            "node $c8 = ConstI64 i64x1 const_i64=8\n",
            "node $v = Call i64x1 a=0 b=$c8 c=none\n",
            "node $e1 = End i64x1 a=$v b=1\n",
            "output $f1\n",
        );
        let caller_mod = assemble_rul(caller_rul).map_err(|e| format!("assemble caller: {e}"))?;
        let linked_prog = link_modules(&[vec_mod, caller_mod], &LinkOptions::default())
            .map_err(|e| format!("link vec caller: {e:?}"))?
            .program;
        let decompiled_len = program_to_rul(&linked_prog).len();
        assert!(
            decompiled_len > MAX_ISSUE_RUL_SOURCE_BYTES,
            "expected vec-linked .rl decompilation ({decompiled_len} B) to exceed {MAX_ISSUE_RUL_SOURCE_BYTES} B"
        );

        let rl_path = tmp.join("vec_linked.rl");
        save_rl_file(&rl_path, &linked_prog).map_err(|e| format!("save linked .rl: {e}"))?;
        let rl_bytes = linked_prog.to_rl_bytes();

        for (mode, req_path, req_hex) in [
            ("rl_path", Some(rl_path.display().to_string()), None),
            ("rl_hex", None, Some(to_hex(&rl_bytes))),
        ] {
            for action in [IssueAction::Preview, IssueAction::Submit] {
                let mut req = base_request(IssueCategory::DifferentialMismatch);
                req.action = action;
                req.target = IssueTarget::RulUpstream;
                req.rl_path.clone_from(&req_path);
                req.rl_hex.clone_from(&req_hex);
                let err = execute_issue_report(&req, &env)
                    .err()
                    .ok_or_else(|| format!("expected BODY_TOO_LARGE for {mode} ({action:?})"))?;
                assert_eq!(err.status, "BODY_TOO_LARGE", "unexpected error: {err:?}");
                assert!(
                    err.message.contains(&decompiled_len.to_string()),
                    "error should report actual decompiled size: {}",
                    err.message
                );
                assert!(
                    err.message
                        .contains(&MAX_ISSUE_RUL_SOURCE_BYTES.to_string()),
                    "error should report max decompiled size: {}",
                    err.message
                );
                assert!(
                    err.message.contains("rul_source"),
                    "error should advise smaller unlinked caller rul_source: {}",
                    err.message
                );
            }
        }
        assert!(
            !gh_log.exists(),
            "BODY_TOO_LARGE on oversized decompiled .rl must never invoke gh"
        );

        // (b) Maximum-sized text fields (`4 x 8,192` B + `32,768` B `.rul`) exceed GitHub's
        //     65,536-character hard limit once Markdown headers/metadata are added and must fail
        //     closed at both `preview` and `submit` with `BODY_TOO_LARGE` and zero `gh` calls.
        let max_text = "a".repeat(MAX_ISSUE_TEXT_BYTES);
        let rul_header = format!("# {}\n", "b".repeat(MAX_ISSUE_RUL_SOURCE_BYTES - 3));
        assert_eq!(rul_header.len(), MAX_ISSUE_RUL_SOURCE_BYTES);

        for action in [IssueAction::Preview, IssueAction::Submit] {
            let mut req = base_request(IssueCategory::ProjectRuntimeError);
            req.action = action;
            req.target = IssueTarget::CurrentProject;
            req.repo = Some("acme/app".to_owned());
            req.summary.clone_from(&max_text);
            req.expected = Some(max_text.clone());
            req.actual = Some(max_text.clone());
            req.diagnostic_or_log = Some(max_text.clone());
            req.rul_source = Some(rul_header.clone());
            let err = execute_issue_report(&req, &env)
                .err()
                .ok_or_else(|| format!("expected BODY_TOO_LARGE for max fields ({action:?})"))?;
            assert_eq!(err.status, "BODY_TOO_LARGE", "unexpected error: {err:?}");
            assert!(
                err.message
                    .contains(&MAX_GITHUB_ISSUE_BODY_CHARS.to_string()),
                "error should report GitHub 65536-char limit: {}",
                err.message
            );
            assert!(
                err.message.contains("rul_source"),
                "error should advise passing smaller rul_source or omitting reproducer: {}",
                err.message
            );
        }
        assert!(
            !gh_log.exists(),
            "BODY_TOO_LARGE on oversized Markdown body must never invoke gh"
        );

        let _ = fs::remove_dir_all(&tmp);
        Ok(())
    }

    #[test]
    fn issue_report_submit_confirmation_and_gh_stdin() -> Result<(), String> {
        let tmp = make_temp_dir("submit_confirm")?;
        let create_args_file = tmp.join("create_args.txt");
        let create_stdin_file = tmp.join("create_stdin.txt");
        let dup_flag_file = tmp.join("has_dup.flag");

        let args_str = create_args_file.display().to_string();
        let stdin_str = create_stdin_file.display().to_string();
        let dup_str = dup_flag_file.display().to_string();

        let unix_gh = format!(
            "#!/bin/sh\nif [ \"$1\" = \"issue\" ] && [ \"$2\" = \"list\" ]; then\n  if [ -f '{dup_str}' ]; then\n    printf '[{{\"number\":99,\"title\":\"[project_logic_bug] Already filed\",\"state\":\"OPEN\",\"url\":\"https://github.com/acme/shop/issues/99\"}}]\\n'\n  else\n    printf '[]\\n'\n  fi\n  exit 0\nfi\nif [ \"$1\" = \"issue\" ] && [ \"$2\" = \"create\" ]; then\n  printf '%s\\n' \"$@\" > '{args_str}'\n  cat > '{stdin_str}'\n  printf 'https://github.com/acme/shop/issues/101\\n'\n  exit 0\nfi\nexit 2\n"
        );
        let win_gh = format!(
            "@echo off\r\nif \"%~1\"==\"issue\" if \"%~2\"==\"list\" goto do_list\r\nif \"%~1\"==\"issue\" if \"%~2\"==\"create\" goto do_create\r\nexit /b 2\r\n:do_list\r\nif exist \"{dup_str}\" goto do_list_dup\r\necho []\r\nexit /b 0\r\n:do_list_dup\r\necho [{{\"number\":99,\"title\":\"[project_logic_bug] Already filed\",\"state\":\"OPEN\",\"url\":\"https://github.com/acme/shop/issues/99\"}}]\r\nexit /b 0\r\n:do_create\r\necho %* > \"{args_str}\"\r\nset \"RUL_MOCK_STDIN={stdin_str}\"\r\npowershell -NoProfile -NonInteractive -Command \"$i=[Console]::OpenStandardInput();$o=[IO.File]::Create($env:RUL_MOCK_STDIN);$i.CopyTo($o);$o.Dispose()\"\r\necho https://github.com/acme/shop/issues/101\r\nexit /b 0\r\n"
        );
        let mock_gh = write_mock_executable(&tmp, "gh", &unix_gh, &win_gh)?;

        let env = IssueReportEnv {
            project_dir: tmp.clone(),
            gh_bin: mock_gh,
            git_bin: PathBuf::from("git"),
        };

        let mut req = base_request(IssueCategory::ProjectLogicBug);
        req.target = IssueTarget::CurrentProject;
        req.repo = Some("acme/shop".to_owned());
        req.title = "--leading-dash discount overflow".to_owned();
        req.summary = "Negative discount overflows order total".to_owned();

        // Step 1: Preview -> capture exact confirm_token and markdown_body.
        let preview = execute_issue_report(&req, &env).map_err(|e| e.to_string())?;
        let (confirm_token, expected_title, expected_body, expected_fp) = match preview {
            IssueReportOutcome::PreviewReady {
                confirm_token,
                title,
                markdown_body,
                fingerprint,
                ..
            } => (confirm_token, title, markdown_body, fingerprint),
            IssueReportOutcome::IssueCreated { .. } => {
                return Err("preview must not create issue".to_owned());
            }
        };
        assert!(
            !create_args_file.exists(),
            "preview must not invoke gh issue create"
        );

        // Step 2a: Submit with user_confirmed=false -> CONFIRMATION_REQUIRED (no gh create).
        let mut unconfirmed = req.clone();
        unconfirmed.action = IssueAction::Submit;
        unconfirmed.user_confirmed = false;
        unconfirmed.confirm_token = Some(confirm_token.clone());
        let err = execute_issue_report(&unconfirmed, &env)
            .err()
            .ok_or_else(|| "expected CONFIRMATION_REQUIRED".to_owned())?;
        assert_eq!(
            err.status, "CONFIRMATION_REQUIRED",
            "unexpected error: {err:?}"
        );
        assert!(!create_args_file.exists());

        // Step 2b: Submit with missing confirm_token -> CONFIRM_TOKEN_MISMATCH (no gh create).
        let mut missing_tok = req.clone();
        missing_tok.action = IssueAction::Submit;
        missing_tok.user_confirmed = true;
        missing_tok.confirm_token = None;
        let err = execute_issue_report(&missing_tok, &env)
            .err()
            .ok_or_else(|| "expected CONFIRM_TOKEN_MISMATCH on missing token".to_owned())?;
        assert_eq!(
            err.status, "CONFIRM_TOKEN_MISMATCH",
            "unexpected error: {err:?}"
        );
        assert!(!create_args_file.exists());

        // Step 2c: Mutate any field after preview while reusing old token -> CONFIRM_TOKEN_MISMATCH.
        let mut tampered = req.clone();
        tampered.action = IssueAction::Submit;
        tampered.user_confirmed = true;
        tampered.confirm_token = Some(confirm_token.clone());
        tampered.summary = "Tampered summary after user preview".to_owned();
        let err = execute_issue_report(&tampered, &env)
            .err()
            .ok_or_else(|| "expected CONFIRM_TOKEN_MISMATCH after field mutation".to_owned())?;
        assert_eq!(
            err.status, "CONFIRM_TOKEN_MISMATCH",
            "unexpected error: {err:?}"
        );
        assert!(!create_args_file.exists());

        // Step 2d: Duplicate exists and allow_duplicate=false -> DUPLICATE_ISSUE_EXISTS (no gh create).
        fs::write(&dup_flag_file, b"1").map_err(|e| e.to_string())?;
        let mut dup_submit = req.clone();
        dup_submit.action = IssueAction::Submit;
        dup_submit.user_confirmed = true;
        dup_submit.confirm_token = Some(confirm_token.clone());
        dup_submit.allow_duplicate = false;
        let err = execute_issue_report(&dup_submit, &env)
            .err()
            .ok_or_else(|| "expected DUPLICATE_ISSUE_EXISTS".to_owned())?;
        assert_eq!(
            err.status, "DUPLICATE_ISSUE_EXISTS",
            "unexpected error: {err:?}"
        );
        assert!(err
            .message
            .contains("https://github.com/acme/shop/issues/99"));
        assert!(err
            .to_json()
            .contains(r#""existing_issue_url":"https://github.com/acme/shop/issues/99""#));
        assert!(!create_args_file.exists());

        // Step 2e: Valid submit with no duplicates (after clearing dup flag) -> ISSUE_CREATED.
        let _ = fs::remove_file(&dup_flag_file);
        let mut valid_submit = req.clone();
        valid_submit.action = IssueAction::Submit;
        valid_submit.user_confirmed = true;
        valid_submit.confirm_token = Some(confirm_token.clone());
        let created = execute_issue_report(&valid_submit, &env).map_err(|e| e.to_string())?;
        match created {
            IssueReportOutcome::IssueCreated {
                target_repo,
                category,
                fingerprint,
                issue_url,
            } => {
                assert_eq!(target_repo, "acme/shop");
                assert_eq!(category, IssueCategory::ProjectLogicBug);
                assert_eq!(fingerprint, expected_fp);
                assert_eq!(issue_url, "https://github.com/acme/shop/issues/101");
            }
            IssueReportOutcome::PreviewReady { .. } => {
                return Err("expected IssueCreated".to_owned());
            }
        }

        // Verify `gh issue create` arguments used `=` flag syntax and piped exact markdown_body on stdin.
        let captured_args = fs::read_to_string(&create_args_file).map_err(|e| e.to_string())?;
        assert!(captured_args.contains("--repo=acme/shop"));
        assert!(captured_args.contains(&format!("--title={expected_title}")));
        assert!(captured_args.contains("--body-file=-"));

        let captured_stdin = fs::read_to_string(&create_stdin_file).map_err(|e| e.to_string())?;
        assert_eq!(captured_stdin.replace("\r\n", "\n"), expected_body);

        // Step 2f: Duplicate exists BUT allow_duplicate=true -> succeeds.
        fs::write(&dup_flag_file, b"1").map_err(|e| e.to_string())?;
        let _ = fs::remove_file(&create_args_file);
        let mut allow_dup_submit = req;
        allow_dup_submit.action = IssueAction::Submit;
        allow_dup_submit.user_confirmed = true;
        allow_dup_submit.confirm_token = Some(confirm_token);
        allow_dup_submit.allow_duplicate = true;
        let created2 = execute_issue_report(&allow_dup_submit, &env).map_err(|e| e.to_string())?;
        assert_eq!(created2.status(), "ISSUE_CREATED");
        assert!(create_args_file.exists());

        let _ = fs::remove_dir_all(&tmp);
        Ok(())
    }

    #[test]
    fn issue_report_windows_path_lookup_for_bare_programs() -> Result<(), String> {
        let tmp = make_temp_dir("win_path_lookup")?;
        let mock_dir = tmp.join("mock_bin");
        let real_dir = tmp.join("real_bin");
        let empty_dir = tmp.join("empty_bin");
        fs::create_dir_all(&mock_dir).map_err(|e| format!("mkdir mock_bin: {e}"))?;
        fs::create_dir_all(&real_dir).map_err(|e| format!("mkdir real_bin: {e}"))?;
        fs::create_dir_all(&empty_dir).map_err(|e| format!("mkdir empty_bin: {e}"))?;

        let mock_gh_cmd = mock_dir.join("gh.cmd");
        let real_gh_exe = real_dir.join("gh.exe");
        let real_gh_cmd = real_dir.join("gh.cmd");
        let real_git_bat = real_dir.join("git.bat");
        fs::write(&mock_gh_cmd, "@echo off\r\n").map_err(|e| format!("write mock gh.cmd: {e}"))?;
        fs::write(&real_gh_exe, "MZ").map_err(|e| format!("write real gh.exe: {e}"))?;
        fs::write(&real_gh_cmd, "@echo off\r\n").map_err(|e| format!("write real gh.cmd: {e}"))?;
        fs::write(&real_git_bat, "@echo off\r\n")
            .map_err(|e| format!("write real git.bat: {e}"))?;

        // Directory named `gh.exe` inside empty_dir must NOT match as an executable file.
        fs::create_dir_all(empty_dir.join("gh.exe"))
            .map_err(|e| format!("mkdir fake gh.exe dir: {e}"))?;

        // 1. Earlier PATH directory's `gh.cmd` shadows later PATH directory's `gh.exe` even with default PATHEXT.
        let path_val = std::env::join_paths([
            PathBuf::new(),
            PathBuf::from("."),
            empty_dir.clone(),
            mock_dir.clone(),
            real_dir.clone(),
        ])
        .map_err(|e| format!("join_paths: {e}"))?;
        let resolved = resolve_bare_program_on_windows_paths(
            Path::new("gh"),
            Some(path_val.as_os_str()),
            Some(OsStr::new(".COM;.EXE;.BAT;.CMD;.VBS;.JS")),
        );
        assert_eq!(resolved, Some(mock_gh_cmd));

        // 2. Within a single directory, PATHEXT order selects `.exe` before `.cmd` by default,
        //    and `.cmd` before `.exe` when PATHEXT puts `.CMD` first.
        let single_path =
            std::env::join_paths([real_dir.clone()]).map_err(|e| format!("join_paths: {e}"))?;
        assert_eq!(
            resolve_bare_program_on_windows_paths(
                Path::new("gh"),
                Some(single_path.as_os_str()),
                None,
            ),
            Some(real_gh_exe.clone())
        );
        assert_eq!(
            resolve_bare_program_on_windows_paths(
                Path::new("gh"),
                Some(single_path.as_os_str()),
                Some(OsStr::new(".VBS;.CMD;.EXE")),
            ),
            Some(real_gh_cmd)
        );
        assert_eq!(
            resolve_bare_program_on_windows_paths(
                Path::new("git"),
                Some(single_path.as_os_str()),
                None,
            ),
            Some(real_git_bat)
        );

        // 3. Relative and empty PATH entries are never searched.
        let rel_only = std::env::join_paths([PathBuf::new(), PathBuf::from(".")])
            .map_err(|e| format!("join_paths: {e}"))?;
        assert_eq!(
            resolve_bare_program_on_windows_paths(
                Path::new("gh"),
                Some(rel_only.as_os_str()),
                None,
            ),
            None
        );

        // 4. Explicit paths or names that already carry an extension are left untouched (`None`).
        assert_eq!(
            resolve_bare_program_on_windows_paths(
                &real_gh_exe,
                Some(single_path.as_os_str()),
                None,
            ),
            None
        );
        assert_eq!(
            resolve_bare_program_on_windows_paths(
                Path::new("gh.cmd"),
                Some(single_path.as_os_str()),
                None,
            ),
            None
        );
        assert_eq!(
            resolve_bare_program_on_windows_paths(
                Path::new("subdir/gh"),
                Some(single_path.as_os_str()),
                None,
            ),
            None
        );

        // 5. Missing binary returns `None` (caller falls back to bare name).
        assert_eq!(
            resolve_bare_program_on_windows_paths(
                Path::new("missing_tool_xyz"),
                Some(single_path.as_os_str()),
                None,
            ),
            None
        );

        let _ = fs::remove_dir_all(&tmp);
        Ok(())
    }
}
