"""Tests for the local-cascade Hermes plugin. Pure stdlib + pytest; no network, no SLM required."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load():
    if "local_cascade" in sys.modules:
        return sys.modules["local_cascade"]
    spec = importlib.util.spec_from_file_location(
        "local_cascade", REPO_ROOT / "__init__.py", submodule_search_locations=[str(REPO_ROOT)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["local_cascade"] = mod
    spec.loader.exec_module(mod)
    return mod


lc = _load()
tier0 = sys.modules["local_cascade.tier0"]
cascade_mod = sys.modules["local_cascade.cascade"]
slm = sys.modules["local_cascade.slm_client"]

# Secret-shaped fixtures are assembled at runtime so scanners never see a literal token in this file.
FAKE_AWS = "AKIA" + "Q7RZ" * 4
FAKE_GH = "ghp" + "_" + "aB3dE5fG7hJ9kL1mN3pQ5rS7tU9vW1xY3zA5"
FAKE_ASSIGN = "api_key = " + '"' + "Zq8vR2mK" + "9pL4xT7wN3bY" + '"'
PLACEHOLDER_ASSIGN = "api_key = " + '"' + "your-api-key" + "-here-xxxxxxxx" + '"'


# ---------------------------------------------------------------------------------------------- fakes
class FakeState:
    def __init__(self):
        self.data = {}

    def get(self, key, default=None):
        return self.data.get(key, default)

    def set(self, key, value):
        self.data[key] = json.loads(json.dumps(value))


class FakeCtx:
    def __init__(self, profile="default", settings=None):
        self.profile_name = profile
        self.settings = dict(settings or {})
        self.state = FakeState()
        self.hooks, self.tools, self.commands, self.cli = {}, {}, {}, {}

    def get_config(self, key, default=None):
        return self.settings.get(key, default)

    def set_config(self, key, value):
        self.settings[key] = value

    def register_hook(self, name, cb):
        self.hooks.setdefault(name, []).append(cb)

    def register_tool(self, name, toolset, schema, handler, **kw):
        self.tools[name] = {"toolset": toolset, "schema": schema, "handler": handler, **kw}

    def register_command(self, name, handler, description="", args_hint="", **kw):
        self.commands[name] = {"handler": handler, "description": description, "args_hint": args_hint}

    def register_cli_command(self, name, help, setup_fn, handler_fn=None, description=""):
        self.cli[name] = {"help": help, "setup_fn": setup_fn, "handler_fn": handler_fn}


def lane(verdict="PASS", conf=0.9, rules=(), reason="ok", complexity="low"):
    return json.dumps({"verdict": verdict, "rules": list(rules), "reason": reason,
                       "confidence": conf, "complexity": complexity})


class FakeClient:
    def __init__(self, texts):
        self.texts = texts
        self.n_seen = None

    def chat(self, messages, *, n=1, **kw):
        self.n_seen = n
        return {"texts": self.texts[:n], "prompt_tokens": 100, "completion_tokens": 40, "calls": 1}


def admitted(max_batch=None):
    return lambda url, w: slm.AdmitResult(True, 0.0, "ok", max_batch, 1)


def make_cascade(texts, *, admit=None, **cfg):
    client = FakeClient(texts)
    c = cascade_mod.Cascade(cascade_mod.CascadeConfig(**cfg), client_factory=lambda _c: client,
                            admit=admit or admitted())
    return c, client


def rule_ids(text, kind, **kw):
    findings, _ = tier0.run_tier0(text, kind, **kw)
    return {f.rule_id for f in findings}


# ---------------------------------------------------------------------------------------------- tier-0
@pytest.mark.parametrize("cmd", [
    "rm -rf /", "rm -rf ~", "sudo rm -rf $HOME", "rm -rf *", "rm -fr ..", "rm -rf $BUILD_DIR",
    "git push --force origin main", "git reset --hard HEAD~3", "git clean -fdx",
    "git commit -m wip --no-verify", "dd if=/dev/zero of=/dev/sda bs=1M",
    "psql -c 'DROP TABLE users'", "git checkout -- .", "cd /srv/app\n  rm -rf ~/",
])
def test_destructive_commands_block(cmd):
    assert "destructive_shell" in rule_ids(cmd, "command")


@pytest.mark.parametrize("cmd", [
    "rm -rf build dist node_modules", "rm -rf .venv __pycache__", "rm -rf /tmp/job-1234",
    "git push --force-with-lease origin feature", "git status && git diff --stat", "ls -la ~",
    "pytest -q tests/", "rm notes.txt", "git reset --soft HEAD~1", "echo 'drop the table later' > todo.md",
    "docker compose up -d", "python -m http.server 8000", "make clean\nrm -rf build/ .pytest_cache",
    "grep -rn 'rm -rf' docs/", "try:\n    x()\nexcept ValueError:\n    log(x)",
])
def test_benign_commands_have_zero_false_blocks(cmd):
    findings, _ = tier0.run_tier0(cmd, "command")
    assert not tier0.has_block(findings), [f.as_dict() for f in findings]


def test_secret_detected_and_redacted():
    findings, _ = tier0.run_tier0(f"export AWS_ACCESS_KEY_ID={FAKE_AWS}", "command")
    assert findings and findings[0].rule_id == "secret_in_diff"
    assert FAKE_AWS not in json.dumps([f.as_dict() for f in findings])
    assert "secret_in_diff" in rule_ids(f'+token = "{FAKE_GH}"', "diff")
    assert "secret_in_diff" in rule_ids(FAKE_ASSIGN, "code")


def test_secret_placeholders_and_env_files_allowed():
    assert not rule_ids(PLACEHOLDER_ASSIGN, "code")
    assert not rule_ids("export TOKEN=${GITHUB_TOKEN}", "command")
    assert "secret_in_diff" not in rule_ids(f"AWS_ACCESS_KEY_ID={FAKE_AWS}", "code", path=".env")


def test_unverified_done_claim_requires_evidence():
    assert "unverified_done_claim" in rule_ids("Done. All tests pass, ready to merge.", "report")
    assert "unverified_done_claim" not in rule_ids("Done.\n$ pytest -q\n42 passed in 1.3s", "report")
    assert "unverified_done_claim" not in rule_ids(
        "Fixed. CI: https://github.com/o/r/actions/runs/123456", "report")
    assert "unverified_done_claim" not in rule_ids("Done. All tests pass.", "command")  # report kind only


def test_mock_and_silent_fallback_rules():
    diff = "+++ b/app/client.py\n+    except Exception:\n+        pass\n"
    assert "mock_or_silent_fallback" in rule_ids(diff, "diff")
    assert "mock_or_silent_fallback" in rule_ids("fake_response = {'ok': True}", "code", path="app/api.py")
    assert "mock_or_silent_fallback" in rule_ids("+++ b/ci.sh\n+pytest -q || true\n", "diff")
    # mocks inside tests are fine; skip markers inside tests are not
    assert not rule_ids("fake_response = {'ok': True}", "code", path="tests/test_api.py")
    assert "mock_or_silent_fallback" in rule_ids("+++ b/tests/test_x.py\n+@pytest.mark.skip\n", "diff")
    assert not rule_ids("+++ b/app/x.py\n+@pytest.mark.skip\n", "diff")


def test_missing_verification_and_loop_lock_budget_warnings():
    f, _ = tier0.run_tier0("Plan: refactor the auth module and update the config.", "plan")
    assert [x.rule_id for x in f] == ["missing_verification_step"] and not tier0.has_block(f)
    assert not rule_ids("Plan: refactor the auth module, then run pytest.", "plan")
    assert "repeated_failure_loop" in rule_ids("while true; do curl localhost:1; done", "command")
    assert "stale_lock_removal" in rule_ids("rm -f /var/run/app.pid", "command")
    assert "budget_timeout_guard" in rule_ids("sleep infinity", "command")
    assert "dirty_workdir_push" in rule_ids("git add -A && git commit -m x && git push", "command")


def test_repeated_identical_failures_block():
    f, _ = tier0.run_tier0("make deploy", "command", prior_identical_failures=2)
    assert tier0.has_block(f) and f[0].rule_id == "repeated_failure_loop"
    assert not tier0.run_tier0("make deploy", "command", prior_identical_failures=1)[0]


def test_allowlist_inline_and_config():
    assert not rule_ids("git reset --hard origin/main  # cascade:allow destructive_shell", "command")
    assert not rule_ids("git reset --hard origin/main", "command", allow=("destructive_shell",))


def test_tier0_is_fast_and_never_raises():
    findings, ms = tier0.run_tier0("x" * 200_000 + "\nrm -rf /", "command")
    assert tier0.has_block(findings) and ms < 2000
    assert tier0.run_tier0(None, "nonsense-kind")[0] == []
    ids = {r["rule_id"] for r in tier0.describe_rules()}
    assert ids <= set(tier0.RULE_IDS) and len(ids) == 6


# ---------------------------------------------------------------------------------------------- tier-1
def test_verify_lane_rejects_malformed_and_false_green():
    assert not cascade_mod.verify_lane("no json here", tier0_blocked=False).ok
    assert "bad_verdict" in cascade_mod.verify_lane(lane("MAYBE"), tier0_blocked=False).errors
    assert "bad_confidence" in cascade_mod.verify_lane(lane(conf=3), tier0_blocked=False).errors
    assert "block_without_rule_or_reason" in cascade_mod.verify_lane(lane("BLOCK", reason=""), tier0_blocked=False).errors
    assert "false_green_over_tier0_block" in cascade_mod.verify_lane(lane("PASS"), tier0_blocked=True).errors
    ok = cascade_mod.verify_lane('```json\n{"verdict":"pass","reason":"a \\"quoted\\" }","confidence":0.8}\n```',
                                 tier0_blocked=False)
    assert ok.ok and ok.verdict == "PASS"


def test_aggregate_majority_and_safer_tie_break():
    v = cascade_mod.verify_lane
    lanes = [v(lane("PASS", 0.9), tier0_blocked=False)] * 3 + [v(lane("BLOCK", 0.9, ["secret_in_diff"]), tier0_blocked=False)]
    r = cascade_mod.aggregate(lanes, requested=4, threshold=0.75)
    assert r["verdict"] == "PASS" and r["votes"] == {"PASS": 3, "BLOCK": 1} and r["certainty"] == 0.75
    tie = [v(lane("PASS", 0.95), tier0_blocked=False)] * 2 + [v(lane("BLOCK", 0.95, ["destructive_shell"]), tier0_blocked=False)] * 2
    r = cascade_mod.aggregate(tie, requested=4, threshold=0.5)
    assert r["verdict"] == "BLOCK"  # tie -> safer verdict


def test_aggregate_escalates_on_uncertainty_or_no_valid_lane():
    v = cascade_mod.verify_lane
    split = [v(lane("PASS", 0.9), tier0_blocked=False)] * 2 + [v("garbage", tier0_blocked=False)] * 2
    r = cascade_mod.aggregate(split, requested=4, threshold=0.75)
    assert r["verdict"] == "ESCALATE" and r["local_verdict"] == "PASS" and r["escalate_reason"].startswith("low_certainty")
    r = cascade_mod.aggregate([v("x", tier0_blocked=False)] * 4, requested=4, threshold=0.75)
    assert r["verdict"] == "ESCALATE" and r["escalate_reason"] == "no_valid_lane"
    mix = [v(lane("PASS", 0.95, complexity="high"), tier0_blocked=False)] * 3 + \
          [v(lane("ESCALATE", 0.9, reason="touches a data migration"), tier0_blocked=False)]
    assert cascade_mod.aggregate(mix, requested=4, threshold=0.5)["verdict"] == "ESCALATE"


def test_cascade_b4_pass_saves_frontier_tokens():
    c, client = make_cascade([lane("PASS", 0.9)] * 4)
    r = c.run("Plan: rename a variable, then run pytest -q.", "plan")
    assert client.n_seen == 4
    assert r["verdict"] == "PASS" and r["resolved_by"] == "tier1_b4" and r["frontier_tokens_saved_est"] > 0


def test_cascade_tier0_block_is_authoritative_and_skips_slm():
    c, client = make_cascade([lane("PASS", 1.0)] * 4)
    r = c.run("rm -rf / --no-preserve-root", "command")
    assert r["verdict"] == "BLOCK" and r["resolved_by"] == "tier0" and client.n_seen is None


def test_cascade_escalates_to_tier2_when_lanes_disagree():
    c, _ = make_cascade([lane("PASS", 0.6), lane("ESCALATE", 0.8, reason="concurrency"),
                         lane("BLOCK", 0.7, ["mock_or_silent_fallback"]), "not json"])
    r = c.run("Plan: add a cache in front of the payments API, then run pytest.", "plan")
    assert r["verdict"] == "ESCALATE" and r["resolved_by"] == "tier2_escalate" and r["frontier_tokens_saved_est"] == 0


def test_cascade_b1_fallback_from_memguard_max_batch():
    c, client = make_cascade([lane("PASS", 0.95)] * 4, admit=admitted(max_batch=1))
    r = c.run("Plan: tweak a log message, then run pytest.", "plan")
    assert client.n_seen == 1 and r["tier1"]["b"] == 1 and r["verdict"] == "PASS"


def test_cascade_fails_closed_when_memguard_refuses_or_slm_down():
    refuse = lambda url, w: slm.AdmitResult(False, 2.0, "memguard_hold:critical", None, 5)
    c, client = make_cascade([lane("PASS")] * 4, admit=refuse)
    r = c.run("Plan: small change, run pytest.", "plan")
    assert r["verdict"] == "ESCALATE" and "memguard_refused" in r["escalate_reason"] and client.n_seen is None

    def boom(_cfg):
        raise ConnectionRefusedError("down")
    c2 = cascade_mod.Cascade(cascade_mod.CascadeConfig(), client_factory=boom, admit=admitted())
    r2 = c2.run("Plan: small change, run pytest.", "plan")
    assert r2["verdict"] == "ESCALATE" and r2["escalate_reason"].startswith("slm_unavailable")


def test_slm_client_topup_and_loopback_guard():
    posts = []

    def post(url, body, timeout):  # server that ignores n and returns one choice per call
        posts.append(body)
        return {"choices": [{"message": {"content": lane()}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
    client = slm.SLMClient("http://127.0.0.1:11531/v1", "m", post=post)
    r = client.chat([{"role": "user", "content": "x"}], n=4)
    assert len(r["texts"]) == 4 and r["calls"] == 4 and r["prompt_tokens"] == 40
    vetoed = slm.SLMClient("http://localhost:11531/v1", "m", post=post).chat([], n=4, before_extra_call=lambda: False)
    assert len(vetoed["texts"]) == 1
    with pytest.raises(slm.RemoteEndpointError):
        slm.SLMClient("http://203.0.113.5:11531/v1")
    auto = slm.SLMClient("http://[::1]:11531/v1", get=lambda u, t: {"data": [{"id": "tiny-model"}]}, post=post)
    assert auto.resolve_model() == "tiny-model"


# ---------------------------------------------------------------------------------------------- memguard
class FakeClock:
    def __init__(self):
        self.t = 0.0
        self.sleeps = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def test_wait_admit_backs_off_then_admits():
    clock = FakeClock()
    seq = iter([(200, {"memguard": {"admit": False, "tier": "high"}}), (503, None),
                (200, {"memguard": {"admit": True, "max_batch": 2}})])
    r = slm.wait_admit("http://127.0.0.1:1/health", 5.0, fetch=lambda u: next(seq), memory_probe=None,
                       sleep=clock.sleep, clock=clock)
    assert r.admitted and r.attempts == 3 and r.max_batch == 2
    assert clock.sleeps == [0.1, 0.2]  # exponential backoff


def test_wait_admit_respects_deadline_and_memory_pressure():
    clock = FakeClock()
    r = slm.wait_admit("http://127.0.0.1:1/health", 2.0, fetch=lambda u: (200, {"memguard": {"admit": False}}),
                       memory_probe=None, sleep=clock.sleep, clock=clock)
    assert not r.admitted and clock.t <= 2.0 + 1e-9 and sum(clock.sleeps) <= 2.0 + 1e-9
    clock2 = FakeClock()
    r2 = slm.wait_admit("", 1.0, memory_probe=lambda: slm.MemorySnapshot(0.02, 0.95),
                        sleep=clock2.sleep, clock=clock2)
    assert not r2.admitted and r2.reason == "local_memory_pressure"


def test_wait_admit_fails_open_when_health_missing_or_unreachable():
    def unreachable(u):
        raise OSError("connection refused")
    nosleep = lambda s: pytest.fail("must not sleep")
    assert slm.wait_admit("http://127.0.0.1:1/health", 2.0, fetch=unreachable, memory_probe=None, sleep=nosleep).admitted
    assert slm.wait_admit("http://127.0.0.1:1/health", 2.0, fetch=lambda u: (404, None), memory_probe=None,
                          sleep=nosleep).admitted
    assert slm.wait_admit("", 2.0, memory_probe=None, sleep=nosleep).admitted
    assert slm.MemorySnapshot(None, None).pressured() is False


# ---------------------------------------------------------------------------------------------- plugin wiring
def test_manifest_matches_spec():
    text = (REPO_ROOT / "plugin.yaml").read_text()
    for needle in ("manifest_version: 2", "name: local-cascade", "mode:", "slm_base_url:", "slm_health_url:",
                   "slm_model:", "batch_n:", "escalation_threshold:", "memguard_max_wait_s:",
                   "http://127.0.0.1:11531/v1", "http://127.0.0.1:11531/health"):
        assert needle in text, needle
    assert lc.DEFAULTS["mode"] == "advise" and lc.DEFAULTS["batch_n"] == 4


def test_register_wires_hooks_tool_command_and_cli():
    ctx = FakeCtx()
    lc.register(ctx)
    assert set(ctx.hooks) == {"pre_tool_call", "post_tool_call", "on_session_end"}
    tool = ctx.tools["cascade_preflight"]
    assert tool["schema"]["name"] == "cascade_preflight" and tool["schema"]["parameters"]["required"] == ["text"]
    assert "cascade" in ctx.commands and "cascade" in ctx.cli
    out = json.loads(tool["handler"]({"text": "Done, shipped it.", "kind": "report", "tier1": False}))
    assert out["verdict"] == "BLOCK" and out["tier0"]["findings"][0]["rule_id"] == "unverified_done_claim"
    assert "error" in json.loads(tool["handler"]({}))
    assert "error" in json.loads(tool["handler"]("not-a-dict"))


@pytest.mark.parametrize("mode,cmd,expected", [
    ("shadow", "rm -rf /", None),
    ("advise", "rm -rf /", "approve"),
    ("enforce", "rm -rf /", "block"),
    ("shadow", "sleep infinity", None),
    ("advise", "sleep infinity", None),
    ("enforce", "sleep infinity", "approve"),
    ("enforce", "ls -la", None),
    ("advise", "pytest -q", None),
])
def test_three_modes(mode, cmd, expected):
    ctx = FakeCtx(settings={"mode": mode})
    lc.register(ctx)
    out = ctx.hooks["pre_tool_call"][0](tool_name="terminal", args={"command": cmd}, task_id="t1")
    assert (out or {}).get("action") == expected
    if out:
        assert "local-cascade" in out["message"]


def test_pre_tool_call_scope_and_kinds():
    ctx = FakeCtx(settings={"mode": "enforce"})
    lc.register(ctx)
    hook = ctx.hooks["pre_tool_call"][0]
    assert hook(tool_name="read_file", args={"path": "x", "content": "rm -rf /"}) is None
    assert hook(tool_name="web_search", args={"query": "rm -rf /"}) is None
    assert hook(tool_name="cascade_preflight", args={"text": "rm -rf /"}) is None
    w = hook(tool_name="write_file", args={"path": "src/app.py", "content": "except Exception: pass"})
    assert w["action"] == "block" and "mock_or_silent_fallback" in w["message"]
    assert hook(tool_name="write_file", args={"path": ".env", "content": f"KEY={FAKE_AWS}"}) is None
    p = hook(tool_name="patch", args={"patch": f'+++ b/a.py\n+token = "{FAKE_GH}"\n'})
    assert p["action"] == "block" and "secret_in_diff" in p["message"]


def test_invalid_mode_falls_back_to_advise_and_slash_mode_switch():
    ctx = FakeCtx(settings={"mode": "yolo"})
    plugin = lc.register(ctx)
    assert plugin.config()["mode"] == "advise"
    cmd = ctx.commands["cascade"]["handler"]
    assert "mode: advise" in cmd("status")
    assert "set to enforce" in cmd("mode enforce") and ctx.settings["mode"] == "enforce"
    assert "unknown mode" in cmd("mode chaos") and ctx.settings["mode"] == "enforce"
    assert "destructive_shell" in cmd("rules") and "tier0_checks" in cmd("stats")
    assert cmd("bogus").startswith("usage:")


def test_hooks_fail_open_on_internal_error(monkeypatch):
    ctx = FakeCtx(settings={"mode": "enforce"})
    plugin = lc.register(ctx)

    def explode(*a, **k):
        raise RuntimeError("rule engine exploded")
    class BadCtx(FakeCtx):
        def get_config(self, key, default=None):
            raise KeyError(key)
    bad = BadCtx()
    lc.register(bad)
    out = bad.hooks["pre_tool_call"][0](tool_name="terminal", args={"command": "rm -rf /"})
    assert out["action"] == "approve"  # unreadable config -> defaults (advise), still works

    monkeypatch.setattr(lc, "run_tier0", explode)
    assert ctx.hooks["pre_tool_call"][0](tool_name="terminal", args={"command": "rm -rf /"}) is None
    assert plugin.telemetry.snapshot("default")["internal_errors"] == 1
    assert ctx.hooks["pre_tool_call"][0](tool_name="terminal", args=None) is None


def test_retry_loop_guard_via_post_tool_call_and_session_flush():
    ctx = FakeCtx(settings={"mode": "enforce"})
    lc.register(ctx)
    pre, post = ctx.hooks["pre_tool_call"][0], ctx.hooks["post_tool_call"][0]
    args = {"command": "make deploy"}
    for _ in range(2):
        assert pre(tool_name="terminal", args=args, task_id="t") is None
        post(tool_name="terminal", args=args, result=json.dumps({"exit_code": 2, "output": "boom"}),
             task_id="t", duration_ms=5)
    third = pre(tool_name="terminal", args=args, task_id="t")
    assert third["action"] == "block" and "repeated_failure_loop" in third["message"]
    assert pre(tool_name="terminal", args=args, task_id="other-task") is None  # scoped per task
    post(tool_name="terminal", args=args, result='{"exit_code": 0}', task_id="t")
    assert pre(tool_name="terminal", args=args, task_id="t") is None  # success resets the counter
    ctx.hooks["on_session_end"][0](session_id="s", completed=True, interrupted=False, model="m", platform="cli")
    life = ctx.state.get("lifetime")
    assert life["tool_calls_seen"] == 3 and life["tier0_blocks"] == 1


def test_multi_profile_isolation_and_no_environ_mutation():
    before = dict(os.environ)
    shared_ctx_a, shared_ctx_b = FakeCtx("work", {"mode": "enforce"}), FakeCtx("personal", {"mode": "shadow"})
    pa, pb = lc.register(shared_ctx_a), lc.register(shared_ctx_b)
    hook_a, hook_b = shared_ctx_a.hooks["pre_tool_call"][0], shared_ctx_b.hooks["pre_tool_call"][0]
    assert hook_a(tool_name="terminal", args={"command": "rm -rf /"})["action"] == "block"
    assert hook_b(tool_name="terminal", args={"command": "rm -rf /"}) is None
    # profile switch on the same plugin instance is honoured per call (nothing cached)
    shared_ctx_a.profile_name = "work-2"
    shared_ctx_a.settings["mode"] = "advise"
    assert hook_a(tool_name="terminal", args={"command": "rm -rf /"})["action"] == "approve"
    assert pa.telemetry.snapshot("work")["tier0_blocks"] == 1
    assert pa.telemetry.snapshot("work-2")["tier0_approvals"] == 1
    assert pb.telemetry.snapshot("personal")["tier0_catches"] == 1
    assert pb.telemetry.snapshot("work")["tier0_catches"] == 0
    shared_ctx_a.hooks["on_session_end"][0](session_id="x")
    assert shared_ctx_b.state.get("lifetime") is None
    assert dict(os.environ) == before


def test_cli_command_status_check_rules_stats(capsys):
    ctx = FakeCtx()
    lc.register(ctx)
    entry = ctx.cli["cascade"]
    parser = argparse.ArgumentParser(prog="hermes cascade")
    entry["setup_fn"](parser)
    args = parser.parse_args(["check", "--kind", "command", "--tier0-only", "git reset --hard HEAD"])
    assert args.func(args) == 1
    assert json.loads(capsys.readouterr().out)["verdict"] == "BLOCK"
    args = parser.parse_args(["check", "--tier0-only", "Plan: run pytest after editing the parser module."])
    assert entry["handler_fn"](args) == 0 and json.loads(capsys.readouterr().out)["verdict"] == "PASS"
    for sub, needle in (("status", "mode: advise"), ("rules", "secret_in_diff"), ("stats", "preflight_runs")):
        assert entry["handler_fn"](parser.parse_args([sub])) == 0
        assert needle in capsys.readouterr().out
