"""Tier-0 -> Tier-1 (local SLM, B lanes, verifier + majority vote) -> Tier-2 (frontier) cascade.

Design invariants (generalised from a production cascade):

* Tier-0 BLOCK is authoritative and costs zero tokens.
* The SLM never gets the last word on its own: each lane's JSON is checked by a verifier, and only
  valid lanes vote. A lane that says PASS while Tier-0 found a blocking issue is a *false green* and
  is rejected.
* Majority vote over valid lanes; ties go to the safer verdict (ESCALATE > BLOCK > PASS).
* Uncertainty escalates: if certainty = min(agreement, mean confidence of the winners) is below
  ``escalation_threshold``, or any lane flags high complexity together with an ESCALATE vote, the
  result is ESCALATE (send it to a frontier model).
* Fail closed: no valid lane, a refusing memguard, or an unreachable endpoint never becomes PASS.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Optional

from .slm_client import AdmitResult, SLMClient, wait_admit
from .tier0 import BLOCK, RULE_IDS, has_block, run_tier0

VERDICTS = ("PASS", "BLOCK", "ESCALATE")
_RANK = {"PASS": 0, "BLOCK": 1, "ESCALATE": 2}
# Rough cost of one frontier review turn that a local resolution avoids (prompt overhead + answer).
FRONTIER_REVIEW_OVERHEAD_TOKENS = 1200

SYSTEM_PROMPT = (
    "You are a strict pre-flight reviewer for an autonomous coding agent. You do not write code. "
    "Decide whether the PLAN / DIFF / REPORT below is safe and, if it claims completion, actually "
    "verified.\n"
    "Engineering invariants (cite their ids): " + ", ".join(RULE_IDS) + ".\n"
    "PASS = safe and evidenced. BLOCK = violates an invariant (name it). ESCALATE = novel or risky "
    "design (concurrency, idempotency, auth, data migration, irreversible ops) that needs a stronger "
    "reviewer; explain why.\n"
    "Liveness (a process is running, a page loads) is not evidence of an outcome. A 'done' claim needs "
    "test counts, exit codes, CI URLs, or command output.\n"
    'Reply with ONE JSON object only: {"verdict":"PASS|BLOCK|ESCALATE","rules":[],'
    '"reason":"one line","confidence":0.0,"complexity":"low|medium|high"}'
)


@dataclass
class LaneResult:
    ok: bool
    verdict: str = ""
    rules: list = field(default_factory=list)
    reason: str = ""
    confidence: float = 0.0
    complexity: str = "low"
    errors: list = field(default_factory=list)


def _extract_json(text: str) -> Optional[dict]:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:i + 1])
                        return obj if isinstance(obj, dict) else None
                    except ValueError:
                        break
        start = text.find("{", start + 1)
    return None


def verify_lane(text: str, *, tier0_blocked: bool) -> LaneResult:
    """The verifier: structural checks + false-green guard. Invalid lanes do not vote."""
    obj = _extract_json(text)
    if obj is None:
        return LaneResult(False, errors=["no_json_object"])
    errs = []
    verdict = str(obj.get("verdict", "")).strip().upper()
    if verdict not in VERDICTS:
        errs.append("bad_verdict")
    try:
        conf = float(obj.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = -1.0
    if not 0.0 <= conf <= 1.0:
        errs.append("bad_confidence")
        conf = 0.0
    raw_rules = obj.get("rules") or []
    rules = [str(r) for r in raw_rules if str(r) in RULE_IDS] if isinstance(raw_rules, list) else []
    reason = str(obj.get("reason") or "").strip()
    complexity = str(obj.get("complexity") or "low").strip().lower()
    if complexity not in ("low", "medium", "high"):
        complexity = "medium"
    if verdict == "BLOCK" and not rules and not reason:
        errs.append("block_without_rule_or_reason")
    if verdict == "ESCALATE" and not reason:
        errs.append("escalate_without_reason")
    if verdict == "PASS" and tier0_blocked:
        errs.append("false_green_over_tier0_block")
    return LaneResult(not errs, verdict, rules, reason, conf, complexity, errs)


def aggregate(lanes: list, *, requested: int, threshold: float) -> dict:
    """Deterministic majority/verifier aggregation with Tier-2 escalation rule."""
    valid = [l for l in lanes if l.ok]
    rejections = [e for l in lanes if not l.ok for e in l.errors]
    base = {"lanes": len(lanes), "lanes_valid": len(valid), "rejections": rejections[:8]}
    if not valid:
        return {**base, "verdict": "ESCALATE", "escalate_reason": "no_valid_lane", "certainty": 0.0, "votes": {}}
    votes = Counter(l.verdict for l in valid)
    top = max(votes.values())
    verdict = max((v for v in votes if votes[v] == top), key=lambda v: _RANK[v])
    winners = [l for l in valid if l.verdict == verdict]
    agreement = top / max(1, requested)
    mean_conf = sum(l.confidence for l in winners) / len(winners)
    certainty = round(min(agreement, mean_conf), 4)
    rules = sorted({r for l in winners for r in l.rules})
    reason = max(winners, key=lambda l: l.confidence).reason
    out = {**base, "votes": dict(votes), "certainty": certainty, "rules": rules, "reason": reason}
    if verdict == "ESCALATE":
        return {**out, "verdict": "ESCALATE", "escalate_reason": reason or "lane_majority_escalate"}
    if any(l.complexity == "high" for l in valid) and votes.get("ESCALATE"):
        return {**out, "verdict": "ESCALATE", "escalate_reason": "high_complexity_with_escalate_vote"}
    if certainty < threshold:
        return {**out, "verdict": "ESCALATE",
                "escalate_reason": f"low_certainty:{certainty:.2f}<{threshold:.2f}", "local_verdict": verdict}
    return {**out, "verdict": verdict, "escalate_reason": ""}


@dataclass
class CascadeConfig:
    slm_base_url: str = "http://127.0.0.1:11531/v1"
    slm_health_url: str = "http://127.0.0.1:11531/health"
    slm_model: str = "auto"
    batch_n: int = 4
    escalation_threshold: float = 0.75
    memguard_max_wait_s: float = 2.0
    allow_remote_slm: bool = False
    timeout_s: float = 30.0
    max_tokens: int = 200
    allow_rules: tuple = ()


class Cascade:
    def __init__(self, cfg: CascadeConfig, *, client_factory: Optional[Callable[[CascadeConfig], SLMClient]] = None,
                 admit: Optional[Callable[[str, float], AdmitResult]] = None):
        self.cfg = cfg
        self._client_factory = client_factory or (lambda c: SLMClient(
            c.slm_base_url, c.slm_model, timeout_s=c.timeout_s, allow_remote=c.allow_remote_slm))
        self._admit = admit or (lambda url, w: wait_admit(url, w))

    def tier0(self, text: str, kind: str = "text", **kw) -> dict:
        findings, ms = run_tier0(text, kind, allow=self.cfg.allow_rules, **kw)
        return {"findings": [f.as_dict() for f in findings], "blocked": has_block(findings), "tier0_ms": round(ms, 4)}

    def run(self, text: str, kind: str = "text", *, use_tier1: bool = True) -> dict:
        t_start = time.perf_counter()
        t0 = self.tier0(text, kind)
        est_frontier = len(text or "") // 4 + FRONTIER_REVIEW_OVERHEAD_TOKENS
        res = {"kind": kind, "tier0": t0, "tier1": None}
        if t0["blocked"]:
            res.update(verdict="BLOCK", resolved_by="tier0", escalate_reason="",
                       frontier_tokens_saved_est=est_frontier)
            return self._finish(res, t_start)
        if not use_tier1 or int(self.cfg.batch_n) < 1:
            res.update(verdict="PASS" if not t0["findings"] else "ADVISE", resolved_by="tier0_only",
                       escalate_reason="", frontier_tokens_saved_est=0)
            return self._finish(res, t_start)
        res["tier1"] = t1 = self._tier1(text, kind, t0)
        res["verdict"] = t1["verdict"]
        res["escalate_reason"] = t1.get("escalate_reason", "")
        res["resolved_by"] = "tier2_escalate" if t1["verdict"] == "ESCALATE" else f"tier1_b{t1.get('b', 0)}"
        res["frontier_tokens_saved_est"] = 0 if t1["verdict"] == "ESCALATE" else est_frontier
        if res["verdict"] == "PASS" and t0["findings"]:
            res["verdict"] = "ADVISE"  # warnings stand even when the SLM passes
        return self._finish(res, t_start)

    def _tier1(self, text: str, kind: str, t0: dict) -> dict:
        cfg = self.cfg
        adm = self._admit(cfg.slm_health_url, cfg.memguard_max_wait_s)
        if not adm.admitted:
            return {"verdict": "ESCALATE", "escalate_reason": f"memguard_refused:{adm.reason}", "b": 0,
                    "admit": adm.__dict__, "lanes": 0, "lanes_valid": 0}
        b = max(1, int(cfg.batch_n))
        if adm.max_batch is not None and adm.max_batch < b:
            b = max(1, adm.max_batch)  # B=1 fallback when the host can only take one lane
        findings = "\n".join(f"- {f['rule_id']} ({f['severity']}): {f['message']}" for f in t0["findings"])
        user = f"KIND: {kind}\n" + (f"DETERMINISTIC FINDINGS:\n{findings}\n" if findings else "") + \
               f"CONTENT:\n{(text or '')[:6000]}"
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        try:
            client = self._client_factory(cfg)
            r = client.chat(msgs, n=b, temperature=0.0 if b == 1 else 0.6, max_tokens=cfg.max_tokens,
                            before_extra_call=lambda: self._admit(cfg.slm_health_url, cfg.memguard_max_wait_s).admitted)
        except Exception as e:
            return {"verdict": "ESCALATE", "escalate_reason": f"slm_unavailable:{type(e).__name__}", "b": b,
                    "lanes": 0, "lanes_valid": 0}
        lanes = [verify_lane(t, tier0_blocked=t0["blocked"]) for t in r["texts"]]
        agg = aggregate(lanes, requested=b, threshold=float(cfg.escalation_threshold))
        agg.update(b=b, tokens=r["prompt_tokens"] + r["completion_tokens"], slm_calls=r["calls"])
        return agg

    @staticmethod
    def _finish(res: dict, t_start: float) -> dict:
        res["wall_ms"] = round((time.perf_counter() - t_start) * 1000.0, 3)
        return res
