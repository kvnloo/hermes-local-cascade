"""Per-profile, in-process telemetry and failure tracking.

State is keyed by the profile name read *per call*; nothing caches a global home directory, so one
process serving several profiles keeps their counters apart. Counters are flushed into the plugin's
profile-scoped durable state at session end.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict

COUNTERS = (
    "tool_calls_seen", "tier0_checks", "tier0_catches", "tier0_blocks", "tier0_approvals",
    "tier1_runs", "tier1_votes", "escalations", "false_green_saves", "frontier_tokens_saved_est",
    "preflight_runs", "internal_errors",
)

_MAX_FAILURE_KEYS = 512


def fingerprint(tool_name: str, text: str) -> str:
    norm = " ".join((text or "").split())
    return hashlib.sha256(f"{tool_name}\x00{norm}".encode("utf-8", "replace")).hexdigest()[:16]


class Telemetry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict = {}
        self._failures: "OrderedDict[tuple, int]" = OrderedDict()

    def _bucket(self, profile: str) -> dict:
        b = self._counters.get(profile)
        if b is None:
            b = self._counters[profile] = {k: 0 for k in COUNTERS}
        return b

    def inc(self, profile: str, key: str, n: int = 1) -> None:
        with self._lock:
            b = self._bucket(profile)
            b[key] = b.get(key, 0) + int(n)

    def snapshot(self, profile: str) -> dict:
        with self._lock:
            return dict(self._bucket(profile))

    def flush(self, profile: str) -> dict:
        with self._lock:
            b = dict(self._bucket(profile))
            self._counters[profile] = {k: 0 for k in COUNTERS}
            return b

    # -------------------------------------------------- identical-failure tracking (retry-loop guard)
    def failures(self, profile: str, task_id: str, fp: str) -> int:
        with self._lock:
            return self._failures.get((profile, task_id or "", fp), 0)

    def record_result(self, profile: str, task_id: str, fp: str, failed: bool) -> None:
        key = (profile, task_id or "", fp)
        with self._lock:
            if failed:
                self._failures[key] = self._failures.get(key, 0) + 1
                self._failures.move_to_end(key)
                while len(self._failures) > _MAX_FAILURE_KEYS:
                    self._failures.popitem(last=False)
            else:
                self._failures.pop(key, None)


def merge(a: dict, b: dict) -> dict:
    out = {k: int(a.get(k, 0) or 0) for k in COUNTERS}
    for k in COUNTERS:
        out[k] += int(b.get(k, 0) or 0)
    return out
