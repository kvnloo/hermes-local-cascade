"""local-cascade: Tier-0 deterministic guards -> Tier-1 local SLM B=4 vote -> Tier-2 escalation.

Wiring for Hermes Agent's ``register(ctx)`` plugin contract. Multi-profile and
``plugins.isolation: host`` safe:

* settings are read through ``ctx.get_config`` on every call (never cached);
* telemetry is keyed by ``ctx.profile_name`` read per call; nothing caches a home directory;
* ``os.environ`` is never read for credentials or mutated;
* every hook is fail-open: an internal error is counted and the tool call proceeds.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

from .cascade import Cascade, CascadeConfig
from .telemetry import Telemetry, fingerprint, merge
from .tier0 import _DONE_CLAIM, BLOCK, describe_rules, run_tier0

__all__ = ["register", "MODES", "load_config", "extract_tool_text", "TOOL_SCHEMA", "LocalCascadePlugin"]
__version__ = "0.1.0"

logger = logging.getLogger(__name__)

MODES = ("shadow", "advise", "enforce")
DEFAULTS = {
    "mode": "advise",
    "slm_base_url": "http://127.0.0.1:11531/v1",
    "slm_health_url": "http://127.0.0.1:11531/health",
    "slm_model": "auto",
    "batch_n": 4,
    "escalation_threshold": 0.75,
    "memguard_max_wait_s": 2.0,
    "allow_rules": [],
    "allow_remote_slm": False,
}

TOOL_SCHEMA = {
    "name": "cascade_preflight",
    "description": (
        "Run a local pre-flight review (deterministic Tier-0 guards, then a local SLM B=4 majority/"
        "verifier vote) on a plan, diff, or completion report BEFORE declaring work done or spending a "
        "frontier review turn. Returns verdict PASS | ADVISE | BLOCK | ESCALATE with findings; "
        "ESCALATE means a stronger reviewer should look."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "The plan, unified diff, command, or completion report."},
            "kind": {"type": "string", "enum": ["plan", "diff", "report", "command", "code", "text"],
                     "description": "What the text is (default: report)."},
            "tier1": {"type": "boolean", "description": "Also run the local SLM vote (default true)."},
        },
        "required": ["text"],
    },
}

_RISKY_TOOL = re.compile(r"(?i)(terminal|shell|bash|exec|command|run_|process|write|patch|edit|apply|git|file|code)")
_READONLY_TOOL = re.compile(r"(?i)^(read|search|list|get|view|find|grep|glob|fetch|browse|cat)_|_(read|list|search|status)$")
_TEXT_KEYS = ("command", "cmd", "script", "code", "content", "patch", "diff", "new_string", "new_str",
              "replacement", "text", "input")


def extract_tool_text(tool_name: str, args: Any) -> tuple:
    """Return (text, kind, path) for a risky tool call, or ("", "", "") to skip it."""
    name = str(tool_name or "")
    if not isinstance(args, dict) or name == "cascade_preflight":
        return "", "", ""
    if _READONLY_TOOL.search(name) or not _RISKY_TOOL.search(name):
        return "", "", ""
    parts = [args[k] for k in _TEXT_KEYS if isinstance(args.get(k), str) and args.get(k)]
    if not parts:
        return "", "", ""
    low = name.lower()
    if re.search(r"terminal|shell|bash|command|process|git|run_", low):
        kind = "command"
    elif re.search(r"patch|diff|apply", low):
        kind = "diff"
    else:
        kind = "code"
    path = str(args.get("path") or args.get("file_path") or args.get("filename") or "")
    return "\n".join(parts), kind, path


def _as_float(v, default):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _as_int(v, default):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def load_config(ctx) -> dict:
    """Read every setting fresh from ``plugins.entries.<id>.settings`` (no caching)."""
    raw = {}
    for k, d in DEFAULTS.items():
        try:
            raw[k] = ctx.get_config(k, d)
        except Exception:
            raw[k] = d
    mode = str(raw["mode"] or "advise").strip().lower()
    allow = raw.get("allow_rules") or []
    if isinstance(allow, str):
        allow = [a for a in re.split(r"[,\s]+", allow) if a]
    return {
        "mode": mode if mode in MODES else "advise",
        "slm_base_url": str(raw["slm_base_url"] or DEFAULTS["slm_base_url"]),
        "slm_health_url": str(raw["slm_health_url"] or ""),
        "slm_model": str(raw["slm_model"] or "auto"),
        "batch_n": max(0, min(16, _as_int(raw["batch_n"], 4))),
        "escalation_threshold": max(0.0, min(1.0, _as_float(raw["escalation_threshold"], 0.75))),
        "memguard_max_wait_s": max(0.0, min(30.0, _as_float(raw["memguard_max_wait_s"], 2.0))),
        "allow_rules": tuple(str(a).lower() for a in allow) if isinstance(allow, (list, tuple)) else (),
        "allow_remote_slm": bool(raw.get("allow_remote_slm")),
    }


def _result_failed(result: Any) -> bool:
    obj = result
    if isinstance(result, str):
        s = result.strip()
        if s.startswith("{"):
            try:
                obj = json.loads(s)
            except ValueError:
                obj = None
        else:
            return bool(re.match(r"(?i)^(error|traceback|fatal)\b", s))
    if isinstance(obj, dict):
        ec = obj.get("exit_code", obj.get("returncode"))
        if isinstance(ec, int) and ec != 0:
            return True
        if obj.get("success") is False or obj.get("ok") is False:
            return True
        if obj.get("error"):
            return True
    return False


class LocalCascadePlugin:
    def __init__(self, ctx, *, cascade_factory=None) -> None:
        self.ctx = ctx
        self.telemetry = Telemetry()
        self._cascade_factory = cascade_factory or (lambda cfg: Cascade(cfg))

    # ------------------------------------------------------------------ per-call context
    def profile(self) -> str:
        try:
            return str(self.ctx.profile_name or "default")
        except Exception:
            return "default"

    def config(self) -> dict:
        return load_config(self.ctx)

    def cascade(self, cfg: Optional[dict] = None) -> Cascade:
        cfg = cfg or self.config()
        cc = CascadeConfig(**{k: v for k, v in cfg.items() if k != "mode"})
        return self._cascade_factory(cc)

    # ------------------------------------------------------------------ hooks
    def pre_tool_call(self, tool_name: str = "", args: Any = None, task_id: str = "", **_: Any):
        prof = "default"
        try:
            prof = self.profile()
            text, kind, path = extract_tool_text(tool_name, args)
            if not text:
                return None
            cfg = self.config()
            prior = self.telemetry.failures(prof, task_id, fingerprint(tool_name, text))
            findings, _ms = run_tier0(text, kind, path=path, prior_identical_failures=prior,
                                      allow=cfg["allow_rules"])
            self.telemetry.inc(prof, "tier0_checks")
            if not findings:
                return None
            self.telemetry.inc(prof, "tier0_catches")
            blocking = [f for f in findings if f.severity == BLOCK]
            msg = "local-cascade: " + "; ".join(f"[{f.rule_id}] {f.message}" for f in findings)
            mode = cfg["mode"]
            if mode == "shadow":
                logger.info("%s (shadow mode, not acting)", msg)
                return None
            if mode == "enforce" and blocking:
                self.telemetry.inc(prof, "tier0_blocks")
                return {"action": "block", "message": msg + " (cascade:allow <rule_id> to exempt)"}
            if blocking or mode == "enforce":
                self.telemetry.inc(prof, "tier0_approvals")
                return {"action": "approve", "message": msg}
            logger.info("%s (advisory)", msg)
            return None
        except Exception:  # fail open: never break the agent because of this plugin
            logger.debug("local-cascade pre_tool_call failed open", exc_info=True)
            self.telemetry.inc(prof, "internal_errors")
            return None

    def post_tool_call(self, tool_name: str = "", args: Any = None, result: Any = None, task_id: str = "",
                       **_: Any) -> None:
        prof = "default"
        try:
            prof = self.profile()
            self.telemetry.inc(prof, "tool_calls_seen")
            text, _kind, _path = extract_tool_text(tool_name, args)
            if text:
                self.telemetry.record_result(prof, task_id, fingerprint(tool_name, text), _result_failed(result))
        except Exception:
            self.telemetry.inc(prof, "internal_errors")

    def on_session_end(self, session_id: str = "", **_: Any) -> None:
        prof = self.profile()
        try:
            delta = self.telemetry.flush(prof)
            if not any(delta.values()):
                return
            state = self.ctx.state
            state.set("lifetime", merge(state.get("lifetime", {}) or {}, delta))
        except Exception:
            logger.debug("local-cascade telemetry flush failed", exc_info=True)

    def stats(self) -> dict:
        prof = self.profile()
        lifetime = {}
        try:
            lifetime = self.ctx.state.get("lifetime", {}) or {}
        except Exception:
            pass
        return {"profile": prof, "session": self.telemetry.snapshot(prof),
                "lifetime": merge(lifetime, self.telemetry.snapshot(prof))}

    # ------------------------------------------------------------------ tool
    def preflight(self, text: str, kind: str = "report", tier1: bool = True) -> dict:
        prof = self.profile()
        cfg = self.config()
        res = self.cascade(cfg).run(text, kind, use_tier1=tier1)
        self.telemetry.inc(prof, "preflight_runs")
        self.telemetry.inc(prof, "tier0_checks")
        if res["tier0"]["findings"]:
            self.telemetry.inc(prof, "tier0_catches")
        t1 = res.get("tier1") or {}
        if t1:
            self.telemetry.inc(prof, "tier1_runs")
            self.telemetry.inc(prof, "tier1_votes", int(t1.get("lanes_valid", 0) or 0))
        if res["verdict"] == "ESCALATE":
            self.telemetry.inc(prof, "escalations")
        if res["verdict"] in ("BLOCK", "ESCALATE", "ADVISE") and _DONE_CLAIM.search(text or ""):
            self.telemetry.inc(prof, "false_green_saves")
        self.telemetry.inc(prof, "frontier_tokens_saved_est", int(res.get("frontier_tokens_saved_est", 0)))
        res["mode"] = cfg["mode"]
        res["recommendation"] = {
            "PASS": "Local checks passed; a frontier review turn can be skipped.",
            "ADVISE": "Passed with warnings; address the findings or note why they do not apply.",
            "BLOCK": "Fix the findings before declaring done.",
            "ESCALATE": "Request a frontier/human review: " + (res.get("escalate_reason") or "uncertain"),
        }.get(res["verdict"], "")
        return res

    def tool_handler(self, args: Any, **_: Any) -> str:
        try:
            args = args if isinstance(args, dict) else {}
            text = str(args.get("text") or "")
            if not text.strip():
                return json.dumps({"error": "text is required"})
            return json.dumps(self.preflight(text, str(args.get("kind") or "report"),
                                             bool(args.get("tier1", True))))
        except Exception as e:
            self.telemetry.inc(self.profile(), "internal_errors")
            return json.dumps({"error": f"cascade_preflight failed: {type(e).__name__}"})

    # ------------------------------------------------------------------ /cascade and `hermes cascade`
    def status_text(self) -> str:
        cfg = self.config()
        return "\n".join([
            f"local-cascade {__version__} (profile: {self.profile()})",
            f"  mode: {cfg['mode']}",
            f"  slm: {cfg['slm_base_url']} model={cfg['slm_model']} B={cfg['batch_n']}",
            f"  health: {cfg['slm_health_url'] or '(disabled)'} max_wait={cfg['memguard_max_wait_s']}s",
            f"  escalation_threshold: {cfg['escalation_threshold']}",
            f"  allow_rules: {', '.join(cfg['allow_rules']) or '(none)'}",
        ])

    def rules_text(self) -> str:
        return "\n".join(f"{r['rule_id']:<26} {r['severity']:<5} {r['summary']}" for r in describe_rules())

    def stats_text(self) -> str:
        s = self.stats()
        return f"profile: {s['profile']}\n" + "\n".join(
            f"  {k:<26} session={s['session'].get(k, 0):<8} lifetime={s['lifetime'].get(k, 0)}" for k in s["session"])

    def slash_command(self, raw_args: str = "", **_: Any) -> str:
        try:
            parts = (raw_args or "").split()
            sub = parts[0].lower() if parts else "status"
            if sub == "status":
                return self.status_text()
            if sub == "rules":
                return self.rules_text()
            if sub == "stats":
                return self.stats_text()
            if sub == "mode":
                if len(parts) < 2:
                    return f"mode: {self.config()['mode']} (choose: {' | '.join(MODES)})"
                new = parts[1].lower()
                if new not in MODES:
                    return f"unknown mode {new!r}; choose: {' | '.join(MODES)}"
                self.ctx.set_config("mode", new)
                return f"local-cascade mode set to {new}"
            return "usage: /cascade status | mode <shadow|advise|enforce> | rules | stats"
        except Exception as e:
            return f"local-cascade error: {type(e).__name__}"

    def cli_setup(self, subparser) -> None:
        subs = subparser.add_subparsers(dest="cascade_command")
        subs.add_parser("status", help="Show mode and SLM settings")
        chk = subs.add_parser("check", help="Run the cascade on text (use '-' to read stdin)")
        chk.add_argument("text", nargs="*", help="Text to check")
        chk.add_argument("--kind", default="report", choices=["plan", "diff", "report", "command", "code", "text"])
        chk.add_argument("--tier0-only", action="store_true", help="Skip the local SLM vote")
        subs.add_parser("rules", help="List Tier-0 rules")
        subs.add_parser("stats", help="Show telemetry counters")
        subparser.set_defaults(func=self.cli_handler)

    def cli_handler(self, args) -> int:
        sub = getattr(args, "cascade_command", None) or "status"
        if sub == "check":
            import sys
            words = list(getattr(args, "text", []) or [])
            text = sys.stdin.read() if words == ["-"] else " ".join(words)
            res = self.preflight(text, getattr(args, "kind", "report"), not getattr(args, "tier0_only", False))
            print(json.dumps(res, indent=2))
            return 0 if res["verdict"] in ("PASS", "ADVISE") else 1
        print({"status": self.status_text, "rules": self.rules_text, "stats": self.stats_text}.get(
            sub, self.status_text)())
        return 0


def register(ctx) -> LocalCascadePlugin:
    plugin = LocalCascadePlugin(ctx)
    ctx.register_hook("pre_tool_call", plugin.pre_tool_call)
    ctx.register_hook("post_tool_call", plugin.post_tool_call)
    ctx.register_hook("on_session_end", plugin.on_session_end)
    ctx.register_tool(name="cascade_preflight", toolset="local_cascade", schema=TOOL_SCHEMA,
                      handler=plugin.tool_handler, description=TOOL_SCHEMA["description"])
    ctx.register_command("cascade", plugin.slash_command,
                         description="Local cascade: status | mode <shadow|advise|enforce> | rules | stats",
                         args_hint="<status|mode|rules|stats>")
    ctx.register_cli_command(name="cascade", help="Local Tier-0/Tier-1 review cascade",
                             setup_fn=plugin.cli_setup, handler_fn=plugin.cli_handler,
                             description="status | check <text> | rules | stats")
    return plugin
