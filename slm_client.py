"""Minimal stdlib client for a local OpenAI-compatible SLM server, plus memguard admission.

Works with any server that speaks ``POST {base}/chat/completions`` (Ollama, vLLM, llama.cpp server,
MLX-based servers, LM Studio). The optional health endpoint may report
``{"memguard": {"admit": false, "tier": "...", "max_batch": N}}``; when it does not admit, the
client backs off with bounded exponential delays (``wait_admit``) and never retries into a refusing
host. A local RAM/swap probe adds the same protection when the server has no memguard of its own.
"""

from __future__ import annotations

import ipaddress
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional

_LOOPBACK_NAMES = {"localhost", "localhost.localdomain", "ip6-localhost"}


class RemoteEndpointError(ValueError):
    """Raised when a non-loopback SLM URL is configured without allow_remote."""


def is_loopback_url(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").strip("[]").lower()
    if host in _LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


# ------------------------------------------------------------------------------------------ memory probe
@dataclass(frozen=True)
class MemorySnapshot:
    available_ratio: Optional[float]  # MemAvailable / MemTotal
    swap_used_ratio: Optional[float]

    def pressured(self, min_available_ratio: float = 0.08, max_swap_used_ratio: float = 0.90) -> bool:
        if self.available_ratio is not None and self.available_ratio < min_available_ratio:
            return True
        if self.swap_used_ratio is not None and self.swap_used_ratio > max_swap_used_ratio and (
                self.available_ratio is None or self.available_ratio < 0.20):
            return True
        return False


def _linux_meminfo(path: str = "/proc/meminfo") -> MemorySnapshot:
    vals = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            k, _, rest = line.partition(":")
            parts = rest.split()
            if parts and parts[0].isdigit():
                vals[k.strip()] = int(parts[0])
    total, avail = vals.get("MemTotal"), vals.get("MemAvailable")
    st, sf = vals.get("SwapTotal"), vals.get("SwapFree")
    return MemorySnapshot(avail / total if total and avail is not None else None,
                          (st - sf) / st if st and sf is not None else None)


def _darwin_snapshot(run=subprocess.run) -> MemorySnapshot:
    def out(cmd):
        return run(cmd, capture_output=True, text=True, timeout=1.0, check=False).stdout
    total = int(out(["sysctl", "-n", "hw.memsize"]).strip() or 0)
    vm = out(["vm_stat"])
    page = 4096
    first = vm.splitlines()[0] if vm else ""
    if "page size of" in first:
        try:
            page = int(first.split("page size of")[1].split()[0])
        except (IndexError, ValueError):
            pass
    pages = {}
    for line in vm.splitlines()[1:]:
        k, _, v = line.partition(":")
        v = v.strip().rstrip(".")
        if v.isdigit():
            pages[k.strip()] = int(v)
    free = sum(pages.get(k, 0) for k in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"))
    avail = (free * page / total) if total else None
    sw = out(["sysctl", "-n", "vm.swapusage"])  # "total = 2048.00M  used = 1024.00M  free = ..."
    swap = None
    try:
        tot = float(sw.split("total =")[1].split("M")[0])
        used = float(sw.split("used =")[1].split("M")[0])
        swap = used / tot if tot > 0 else None
    except (IndexError, ValueError):
        pass
    return MemorySnapshot(avail, swap)


def local_memory_snapshot() -> MemorySnapshot:
    """Best-effort RAM/swap snapshot; unknown fields are None (never raises)."""
    try:
        if sys.platform.startswith("linux") and os.path.exists("/proc/meminfo"):
            return _linux_meminfo()
        if sys.platform == "darwin":
            return _darwin_snapshot()
    except Exception:
        pass
    return MemorySnapshot(None, None)


# ------------------------------------------------------------------------------------------ admission
@dataclass
class AdmitResult:
    admitted: bool
    waited_s: float
    reason: str
    max_batch: Optional[int] = None
    attempts: int = 0


def fetch_health(url: str, timeout: float = 1.0) -> tuple:
    """Return (status_code, parsed_json_or_None). Connection failures raise urllib.error.URLError."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310 - loopback enforced by caller
            body = r.read(65536).decode("utf-8", "replace")
            status = getattr(r, "status", 200)
    except urllib.error.HTTPError as e:
        status = e.code
        try:
            body = e.read(65536).decode("utf-8", "replace")
        except Exception:
            body = ""
    try:
        return status, json.loads(body) if body else None
    except ValueError:
        return status, None


def wait_admit(health_url: str, max_wait_s: float = 2.0, *,
               fetch: Callable[[str], tuple] = fetch_health,
               memory_probe: Optional[Callable[[], MemorySnapshot]] = local_memory_snapshot,
               sleep: Callable[[float], None] = time.sleep,
               clock: Callable[[], float] = time.monotonic,
               initial_delay_s: float = 0.1, max_delay_s: float = 1.0) -> AdmitResult:
    """Bounded exponential backoff until the host admits SLM work.

    * ``memguard.admit == false`` or HTTP 503 -> wait and retry, up to ``max_wait_s`` total.
    * local RAM/swap pressure -> same.
    * no health URL, 404, unreachable, or non-JSON -> admitted (the endpoint is optional; a dead
      server fails fast on the chat call instead).
    Never sleeps past the deadline; returns admitted=False when the budget is spent.
    """
    start = clock()
    deadline = start + max(0.0, float(max_wait_s))
    delay = max(0.0, initial_delay_s)
    attempts = 0
    while True:
        attempts += 1
        reason, admit, max_batch = "ok", True, None
        if memory_probe is not None:
            try:
                snap = memory_probe()
                if snap.pressured():
                    admit, reason = False, "local_memory_pressure"
            except Exception:
                pass
        if admit and health_url:
            try:
                status, body = fetch(health_url)
                mg = (body or {}).get("memguard") if isinstance(body, dict) else None
                if status == 503:
                    admit, reason = False, "health_503"
                elif isinstance(mg, dict):
                    if mg.get("max_batch") is not None:
                        try:
                            max_batch = int(mg["max_batch"])
                        except (TypeError, ValueError):
                            max_batch = None
                    if mg.get("admit", True) is False:
                        admit, reason = False, f"memguard_hold:{mg.get('tier', 'unknown')}"
                elif status >= 400:
                    reason = f"health_http_{status}_ignored"
            except Exception as e:  # unreachable health endpoint is not a refusal
                reason = f"health_unreachable:{type(e).__name__}"
        if admit:
            return AdmitResult(True, clock() - start, reason, max_batch, attempts)
        now = clock()
        if now >= deadline:
            return AdmitResult(False, now - start, reason, max_batch, attempts)
        sleep(min(delay, max(0.0, deadline - now)))
        delay = min(max(delay * 2, 0.05), max_delay_s)


# ------------------------------------------------------------------------------------------ chat client
class SLMClient:
    """OpenAI-compatible chat client. Loopback-only unless ``allow_remote`` is set."""

    def __init__(self, base_url: str, model: str = "auto", *, timeout_s: float = 30.0,
                 allow_remote: bool = False, post: Optional[Callable[[str, dict, float], dict]] = None,
                 get: Optional[Callable[[str, float], dict]] = None):
        if not allow_remote and not is_loopback_url(base_url):
            raise RemoteEndpointError("slm_base_url must be loopback (set allow_remote_slm to override)")
        self.base_url = base_url.rstrip("/")
        self.model = model or "auto"
        self.timeout_s = timeout_s
        self._post = post or _http_post
        self._get = get or _http_get
        self.calls = 0

    def resolve_model(self) -> str:
        if self.model and self.model != "auto":
            return self.model
        try:
            data = self._get(self.base_url + "/models", min(self.timeout_s, 5.0))
            ids = [m.get("id") for m in (data or {}).get("data", []) if isinstance(m, dict) and m.get("id")]
            if ids:
                self.model = ids[0]
                return self.model
        except Exception:
            pass
        return "default"

    def chat(self, messages: list, *, n: int = 1, temperature: float = 0.0, max_tokens: int = 256,
             seed: int = 7, before_extra_call: Optional[Callable[[], bool]] = None) -> dict:
        """Return {texts, prompt_tokens, completion_tokens, calls}. Servers that ignore ``n`` are
        topped up one sequential call at a time; ``before_extra_call`` (memguard) may veto each."""
        model = self.resolve_model()
        texts, pt, ct, calls = [], 0, 0, 0
        while len(texts) < n and calls < n:
            if calls and before_extra_call is not None and not before_extra_call():
                break
            body = {"model": model, "messages": messages, "n": n - len(texts), "temperature": temperature,
                    "max_tokens": max_tokens, "seed": seed + calls, "stream": False}
            r = self._post(self.base_url + "/chat/completions", body, self.timeout_s)
            calls += 1
            self.calls += 1
            texts += [((c or {}).get("message") or {}).get("content") or "" for c in (r or {}).get("choices", [])]
            u = (r or {}).get("usage") or {}
            pt += int(u.get("prompt_tokens") or 0)
            ct += int(u.get("completion_tokens") or 0)
        return {"texts": texts[:n], "prompt_tokens": pt, "completion_tokens": ct, "calls": calls}


def _http_post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - loopback enforced in SLMClient
        return json.loads(r.read().decode("utf-8"))


def _http_get(url: str, timeout: float) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310
        return json.loads(r.read().decode("utf-8"))
