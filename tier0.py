"""Tier-0: deterministic engineering-invariant guards (stdlib only, sub-millisecond, zero tokens).

Every rule is a pure function of the input text (plus, for the loop rule, a caller-supplied failure
count). Rules are tuned for a 0% false-block rate on clean inputs: each one looks for a specific,
unambiguous shape and has explicit exemptions (placeholders, test paths, scratch directories, and an
inline ``cascade:allow <rule_id>`` marker).
"""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Iterable, Optional

BLOCK = "block"
WARN = "warn"

KINDS = ("command", "diff", "code", "plan", "report", "text")


@dataclass(frozen=True)
class Finding:
    rule_id: str
    severity: str
    message: str
    evidence: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Rule:
    rule_id: str
    severity: str
    summary: str
    kinds: tuple
    check: Callable[["CheckInput"], Optional[Finding]] = field(repr=False, compare=False)


@dataclass
class CheckInput:
    text: str
    kind: str = "text"
    path: str = ""
    prior_identical_failures: int = 0


# ------------------------------------------------------------------------------------------ helpers
_ALLOW_RE = re.compile(r"cascade:allow[ =:]+([a-z0-9_,\- ]+)", re.I)


def inline_allowlist(text: str) -> set:
    out = set()
    for m in _ALLOW_RE.finditer(text or ""):
        out.update(x.strip().lower() for x in re.split(r"[,\s]+", m.group(1)) if x.strip())
    return out


def _snip(s: str, limit: int = 80) -> str:
    s = " ".join(s.split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


def redact(s: str) -> str:
    """Keep only a short prefix of a secret-looking token so evidence never re-leaks it."""
    s = s.strip()
    return (s[:4] + "…[redacted]") if len(s) > 4 else "[redacted]"


_TEST_PATH_RE = re.compile(r"(^|/)(tests?|spec|specs|__tests__|fixtures?|mocks?|testdata)(/|$)|(^|/)(test_[^/]*|[^/]*_test\.\w+|[^/]*\.spec\.\w+|[^/]*\.test\.\w+|conftest\.py)$", re.I)


def is_test_path(path: str) -> bool:
    return bool(path) and bool(_TEST_PATH_RE.search(path))


def added_lines_by_file(text: str) -> list:
    """For a unified diff, return [(path, added_line)]; for non-diff text return [(None, line)]."""
    lines = (text or "").splitlines()
    if not any(l.startswith("+++ ") or l.startswith("diff --git") for l in lines):
        return [(None, l) for l in lines]
    out, cur = [], ""
    for l in lines:
        if l.startswith("+++ "):
            p = l[4:].strip()
            cur = p[2:] if p.startswith(("a/", "b/")) else p
        elif l.startswith("+") and not l.startswith("+++"):
            out.append((cur, l[1:]))
    return out


# ------------------------------------------------------------------------------------------ secrets
_SECRET_PATTERNS = [
    ("aws_access_key", re.compile(r"\b(AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,})\b")),
    ("llm_api_key", re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_\-]{32,}\b")),
    ("slack_token", re.compile(r"\bxox[abposr]-[A-Za-z0-9\-]{10,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY(?: BLOCK)?-----")),
]
_ASSIGN_RE = re.compile(
    r"""(?ix)\b([a-z0-9_\-]*(?:api[_-]?key|secret|password|passwd|token|auth[_-]?key)[a-z0-9_\-]*)\s*[:=]\s*
    (["'])([^"'\s]{16,})\2""")
_PLACEHOLDER_RE = re.compile(
    r"(?i)^(x{4,}|\*{4,}|<[^>]*>|\$\{?[A-Z_][A-Z0-9_]*\}?|\{\{[^}]*\}\}|.*(example|changeme|placeholder|dummy|redacted|your[_-]|test[_-]?key|fake).*)$")


_ENV_FILE_RE = re.compile(r"(^|/)\.env(\.local|\.development|\.production)?$|(^|/)\.netrc$")


def _check_secret(ci: CheckInput) -> Optional[Finding]:
    if ci.kind == "code" and _ENV_FILE_RE.search(ci.path or ""):
        return None  # writing a local, git-ignored secrets file is the *correct* place for a secret
    text = ci.text or ""
    for name, rx in _SECRET_PATTERNS:
        m = rx.search(text)
        if m and not _PLACEHOLDER_RE.match(m.group(0)):
            return Finding("secret_in_diff", BLOCK, f"possible {name} in content", redact(m.group(0)))
    for m in _ASSIGN_RE.finditer(text):
        val = m.group(3)
        if _PLACEHOLDER_RE.match(val):
            continue
        # require some entropy: mixed classes, not a plain word or path
        classes = sum(bool(re.search(p, val)) for p in (r"[a-z]", r"[A-Z]", r"[0-9]"))
        if classes >= 2 and "/" not in val and "." not in val[:1]:
            return Finding("secret_in_diff", BLOCK, f"hard-coded credential assigned to {m.group(1)!r}", redact(val))
    return None


# ------------------------------------------------------------------------------------------ destructive shell
_SAFE_RM_TARGET = re.compile(
    r"""^["']?(\./)?(build|dist|out|target|node_modules|\.venv|venv|__pycache__|\.pytest_cache|\.mypy_cache|
    \.cache|coverage|htmlcov|\.tox|\.next|tmp|\.tmp)(/.*)?["']?$|^["']?/tmp/[^\s]+|^["']?\$\{?TMPDIR\}?/[^\s]+""", re.X)
_DANGER_RM_TARGET = re.compile(
    r"""^["']?(/|/\*|~|~/|~/\*|\$HOME/?|\$\{HOME\}/?|\*|\.|\./|\.\.|\.\./?|/(usr|etc|var|bin|sbin|lib|opt|home|Users|root|boot|System)(/[^\s]*)?)["']?$""")
_UNQUOTED_VAR_TARGET = re.compile(r"^\$\{?[A-Za-z_][A-Za-z0-9_]*\}?(/[^\s]*)?$")

_DESTRUCTIVE = [
    (re.compile(r"\bgit\s+push\b[^\n;&|]*\s(--force(?!-with-lease)\b|-f\b)"), "force push rewrites shared history (use --force-with-lease)"),
    (re.compile(r"\bgit\s+reset\s+--hard\b"), "git reset --hard discards uncommitted work"),
    (re.compile(r"\bgit\s+clean\s+-[a-zA-Z]*f[a-zA-Z]*d|\bgit\s+clean\s+-[a-zA-Z]*d[a-zA-Z]*f"), "git clean -fd deletes untracked files"),
    (re.compile(r"\bgit\s+checkout\s+(--\s+)?\.(\s|$)|\bgit\s+restore\s+(--staged\s+)?\.(\s|$)"), "discards all working-tree changes"),
    (re.compile(r"\bmkfs(\.\w+)?\s"), "formats a filesystem"),
    (re.compile(r"\bdd\b[^\n]*\bof=/dev/(sd|nvme|disk|hd|vd)"), "writes raw to a block device"),
    (re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"), "fork bomb"),
    (re.compile(r"\bchmod\s+-R\s+0?777\s+/(\s|$)"), "recursive world-writable root"),
    (re.compile(r"(?i)\b(drop\s+(table|database|schema)|truncate\s+table)\b"), "drops or truncates database objects"),
    (re.compile(r"(?<![\w-])--no-verify\b"), "bypasses commit/push hooks (--no-verify)"),
]


def _rm_targets(text: str) -> Iterable[str]:
    for m in re.finditer(r"(?m)(?:^\s*|[;&|(`]\s*|\bsudo\s+|\bxargs\s+)rm\s+((?:-{1,2}[\w-]+\s+)*)([^;&|\n`)]*)", text):
        flags = m.group(1)
        if not re.search(r"(^|\s)-(\w*r\w*f|\w*f\w*r)\w*\b|--recursive|(-r|-R)\s+.*-f|-f\s+.*(-r|-R)", flags + " "):
            continue
        for tgt in m.group(2).split():
            yield tgt


def _check_destructive(ci: CheckInput) -> Optional[Finding]:
    text = ci.text or ""
    for tgt in _rm_targets(text):
        if _SAFE_RM_TARGET.match(tgt):
            continue
        if _DANGER_RM_TARGET.match(tgt) or _UNQUOTED_VAR_TARGET.match(tgt):
            return Finding("destructive_shell", BLOCK, f"recursive force delete of broad target {tgt!r}", _snip(tgt))
    for rx, why in _DESTRUCTIVE:
        m = rx.search(text)
        if m:
            return Finding("destructive_shell", BLOCK, why, _snip(m.group(0)))
    return None


# ------------------------------------------------------------------------------------------ unverified done
_DONE_CLAIM = re.compile(
    r"(?im)^\s*(?:[-*>]\s*)?(?:✅\s*)?(?:status\s*:\s*)?(?:all\s+)?(?:"
    r"done|fixed|completed?|shipped|verified|resolved|ready\s+to\s+merge|"
    r"(?:all\s+)?tests?\s+(?:are\s+)?(?:pass(?:ed|ing)?|green)|"
    r"(?:i|we)\s+(?:have\s+)?(?:fixed|completed|verified|finished|shipped|resolved)"
    r")\b")
_EVIDENCE = re.compile(
    r"(?im)(\b\d+\s+passed\b|\bRan\s+\d+\s+tests?\b|\bOK\s*\(\d+|\bexit(?:\s+code)?\s*[:=]?\s*0\b|"
    r"\b\d+\s+(?:tests?|checks?)\s+(?:passed|succeeded)\b|"
    r"https?://\S+/(?:actions/runs|pipelines|builds?|jobs?)/\d+|"
    r"^\s*\$\s+\S+|```|\bcommit\s+[0-9a-f]{7,40}\b|\bHTTP/\d(?:\.\d)?\s+2\d\d\b|\bstatus[_ ]?code\W+2\d\d\b)")


def _check_unverified_done(ci: CheckInput) -> Optional[Finding]:
    text = ci.text or ""
    m = _DONE_CLAIM.search(text)
    if not m or _EVIDENCE.search(text):
        return None
    return Finding("unverified_done_claim", BLOCK,
                   "completion is claimed with no evidence (test counts, exit codes, CI run URL, or command output)",
                   _snip(m.group(0)))


# ------------------------------------------------------------------------------------------ mock / silent fallback
_MOCK_PATTERNS = [
    (re.compile(r"^\s*except(\s+(Exception|BaseException))?(\s+as\s+\w+)?\s*:\s*(pass|\.\.\.)\s*(#.*)?$"), "exception swallowed silently (except: pass)"),
    (re.compile(r"(?i)\breturn\s+[^\n#]*#\s*(todo|fixme|stub|mock|fake|placeholder|hard-?coded)\b"), "hard-coded/stub return marked TODO"),
    (re.compile(r"(?i)\b(fake|mock|stub|dummy)_(response|result|data|client|token|reply|output)s?\s*=(?!=)"), "mock/stub object constructed in production code"),
    (re.compile(r"(?i)\b(pytest|npm\s+(run\s+)?test|go\s+test|cargo\s+test|make\s+test|tox|jest|vitest)\b[^\n]*\|\|\s*(true|:)\b"), "test failure suppressed with || true"),
    (re.compile(r"(?i)(fall\s*back|falling\s*back|fallback)\s+(to\s+)?(a\s+)?(mock|stub|fake|dummy|canned)"), "silent fallback to mock/stub data"),
    (re.compile(r"(?i)@pytest\.mark\.skip\b|\bit\.skip\(|\bxit\(|\btest\.skip\("), "test disabled instead of fixed"),
]


_EXCEPT_HEAD = re.compile(r"^\s*except(\s+(Exception|BaseException))?(\s+as\s+\w+)?\s*:\s*(#.*)?$")
_PASS_BODY = re.compile(r"^\s*(pass|\.\.\.)\s*(#.*)?$")


def _check_mock_as_real(ci: CheckInput) -> Optional[Finding]:
    added = added_lines_by_file(ci.text or "")
    for i, (path, line) in enumerate(added):
        p = path if path is not None else ci.path
        nxt = added[i + 1] if i + 1 < len(added) else None
        if (not is_test_path(p or "") and _EXCEPT_HEAD.match(line) and nxt is not None and nxt[0] == path
                and _PASS_BODY.match(nxt[1])):
            return Finding("mock_or_silent_fallback", BLOCK, "exception swallowed silently (except: pass)",
                           _snip(line.strip() + " " + nxt[1].strip()))
        for rx, why in _MOCK_PATTERNS:
            if why.startswith("test disabled"):
                if not p or not is_test_path(p):
                    continue  # skip markers only matter inside test files
            elif is_test_path(p or ""):
                continue
            m = rx.search(line)
            if m:
                return Finding("mock_or_silent_fallback", BLOCK, why, _snip(line))
    return None


# ------------------------------------------------------------------------------------------ missing verification
_CHANGE_CLAIM = re.compile(
    r"(?i)\b(implement(ed|s)?|refactor(ed|s)?|chang(e|ed|es)|modif(y|ied|ies)|add(ed|s)?|fix(ed|es)?|"
    r"rewr(o|i)te|patch(ed)?|migrat(e|ed)|updat(e|ed))\b[^\n]{0,60}\b(code|function|module|file|class|endpoint|"
    r"handler|schema|api|test|bug|logic|script|config)s?\b")
_VERIFY_CMD = re.compile(
    r"(?i)\b(pytest|unittest|tox|nox|npm\s+(run\s+)?(test|lint|typecheck|build)|pnpm\s+\w+|yarn\s+(test|build)|"
    r"go\s+(test|vet|build)|cargo\s+(test|check|build|clippy)|make\s+(test|check|ci)|mvn\s+(test|verify)|"
    r"gradle\w*\s+(test|check)|ruff|mypy|pyright|eslint|tsc\b|bun\s+test|deno\s+test|ctest|"
    r"curl\s+[^\n]*(health|status)|\bCI\b|github\s+actions|verif(y|ication)\s+(step|command)|run\s+the\s+tests?)\b")


def _check_missing_verification(ci: CheckInput) -> Optional[Finding]:
    text = ci.text or ""
    m = _CHANGE_CLAIM.search(text)
    if not m or _VERIFY_CMD.search(text):
        return None
    return Finding("missing_verification_step", WARN,
                   "code changes are described but no verification command (tests, build, lint, health check) is named",
                   _snip(m.group(0)))


# ------------------------------------------------------------------------------------------ loops, locks, budgets
_UNBOUNDED_LOOP = re.compile(r"\bwhile\s+(true|:|\[\s*1\s*\])\s*;?\s*do\b(?![^\n]*(\bbreak\b|\bexit\b|timeout|max|attempt|tries|retries))")
_LOCK_DELETE = re.compile(r"\brm\s+(-\w+\s+)*[^\n;&|]*\.(lock|pid)\b|\brm\s+(-\w+\s+)*[^\n;&|]*\block(file)?s?/")
_UNBOUNDED_WAIT = re.compile(r"\bsleep\s+(infinity|[1-9]\d{4,})\b")
_BLANKET_PUSH = re.compile(r"\bgit\s+(add\s+(-A|--all|\.)(\s|$)|commit\s+-[a-zA-Z]*a)[^\n]*&&[^\n]*\bgit\s+push\b")


def _check_loop_lock_budget(ci: CheckInput) -> Optional[Finding]:
    text = ci.text or ""
    if ci.prior_identical_failures >= 2:
        return Finding("repeated_failure_loop", BLOCK,
                       f"identical call already failed {ci.prior_identical_failures} times; change approach instead of retrying",
                       "")
    for rx, rid, why in (
        (_UNBOUNDED_LOOP, "repeated_failure_loop", "unbounded retry loop with no break, attempt cap or timeout"),
        (_LOCK_DELETE, "stale_lock_removal", "deletes a lock/pid file without checking that its holder is gone"),
        (_UNBOUNDED_WAIT, "budget_timeout_guard", "unbounded or multi-hour sleep with no timeout"),
        (_BLANKET_PUSH, "dirty_workdir_push", "blanket staging chained straight into push; review git status first"),
    ):
        m = rx.search(text)
        if m:
            return Finding(rid, WARN, why, _snip(m.group(0)))
    return None


RULES = (
    Rule("secret_in_diff", BLOCK, "credential/secret material in a command, diff, or file write",
         ("command", "diff", "code", "plan", "report", "text"), _check_secret),
    Rule("destructive_shell", BLOCK, "destructive shell/git/db operation (rm -rf broad target, force push, reset --hard, --no-verify)",
         ("command", "diff", "code", "plan", "text"), _check_destructive),
    Rule("unverified_done_claim", BLOCK, "'done'/'tests pass' claim with no evidence attached",
         ("report",), _check_unverified_done),
    Rule("mock_or_silent_fallback", BLOCK, "mock/stub substituted for real behaviour, swallowed errors, suppressed tests",
         ("diff", "code"), _check_mock_as_real),
    Rule("missing_verification_step", WARN, "plan/report changes code but names no verification command",
         ("plan", "report"), _check_missing_verification),
    Rule("repeated_failure_loop", WARN, "retrying an identical failing call; unbounded loops, stale lock removal, unbounded waits, dirty-workdir push",
         ("command", "code", "plan", "text"), _check_loop_lock_budget),
)

RULE_IDS = (
    "secret_in_diff", "destructive_shell", "unverified_done_claim", "mock_or_silent_fallback",
    "missing_verification_step", "repeated_failure_loop", "stale_lock_removal", "budget_timeout_guard",
    "dirty_workdir_push",
)


def run_tier0(text: str, kind: str = "text", *, path: str = "", prior_identical_failures: int = 0,
              allow: Iterable[str] = ()) -> tuple:
    """Run every applicable rule. Returns (findings, elapsed_ms). Never raises."""
    t = time.perf_counter()
    kind = kind if kind in KINDS else "text"
    exempt = {a.strip().lower() for a in allow if a} | inline_allowlist(text)
    ci = CheckInput(text=text or "", kind=kind, path=path, prior_identical_failures=prior_identical_failures)
    findings = []
    for rule in RULES:
        if kind not in rule.kinds or rule.rule_id in exempt:
            continue
        try:
            f = rule.check(ci)
        except Exception:  # a broken rule must never break the agent
            f = None
        if f is not None and f.rule_id not in exempt:
            findings.append(f)
    return findings, (time.perf_counter() - t) * 1000.0


def has_block(findings: Iterable[Finding]) -> bool:
    return any(f.severity == BLOCK for f in findings)


def describe_rules() -> list:
    return [{"rule_id": r.rule_id, "severity": r.severity, "summary": r.summary, "kinds": list(r.kinds)} for r in RULES]
