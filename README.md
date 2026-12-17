# hermes-local-cascade

A [Hermes Agent](https://github.com/NousResearch/hermes-agent) plugin that reviews risky tool calls,
plans, diffs and "done" reports **locally** before they cost a frontier turn or do damage.

- **Tier-0** — deterministic engineering guards, around 0.01 ms per check, zero tokens.
- **Tier-1** — a local small language model (SLM) on any OpenAI-compatible server (Ollama, vLLM,
  llama.cpp, LM Studio, MLX servers). B=4 lanes vote by majority; a verifier rejects malformed or
  false-green answers. Admission backs off when RAM or swap is under pressure.
- **Tier-2** — anything uncertain is *escalated*, never silently passed.

Pure Python standard library. No dependencies. MIT.

```bash
hermes plugins install https://github.com/kvnloo/hermes-local-cascade
```

## Architecture

```
 tool call / plan / diff / report
              │
              ▼
 ┌──────────────────────────────┐  BLOCK (authoritative, 0 tokens)
 │ Tier-0  deterministic rules  │─────────────────────────────────────► block / approval gate
 │  ~0.01 ms, never raises      │
 └──────────────┬───────────────┘
                │ no blocking finding
                ▼
 ┌──────────────────────────────┐  memguard refuses / server down
 │ wait_admit  (health + local  │─────────────────────────────────────► ESCALATE (fail closed)
 │ RAM/swap, bounded backoff)   │
 └──────────────┬───────────────┘
                │ admitted (max_batch may force B=1)
                ▼
 ┌──────────────────────────────┐
 │ Tier-1  local SLM, B lanes   │  lane → verifier ─┐
 │  temperature 0.6 (B>1)       │  lane → verifier ─┼─► majority vote, ties → safer verdict
 │  JSON verdict per lane       │  lane → verifier ─┤   certainty = min(agreement, mean conf)
 └──────────────────────────────┘  lane → verifier ─┘
                │
      certainty ≥ threshold ──► PASS / BLOCK resolved locally (frontier tokens saved)
      certainty <  threshold ──► ESCALATE → Tier-2 (frontier model or human)
```

Invariants:

1. A Tier-0 BLOCK can never be overruled by the SLM. A lane that says PASS over a Tier-0 block is
   rejected as `false_green_over_tier0_block`.
2. Only lanes that pass the verifier vote: valid JSON, a known verdict, confidence in [0, 1], and a
   rule or reason for BLOCK/ESCALATE.
3. Fail closed. No valid lane, an unreachable SLM or a memguard refusal gives **ESCALATE**, never PASS.
4. Hooks fail open. An internal error in the plugin never blocks the agent. It is counted as
   `internal_errors` and the call proceeds.
5. The SLM endpoint must be loopback unless `allow_remote_slm: true`.

## Tier-0 rules

| rule | severity | catches |
|---|---|---|
| `secret_in_diff` | block | credentials in commands, diffs or file writes (AWS, GitHub, LLM API keys, Slack, Google, private keys, high-entropy assignments). `.env` writes are exempt. |
| `destructive_shell` | block | `rm -rf` on broad targets, force push without lease, `reset --hard`, `clean -fd`, `checkout .`, `mkfs`, raw `dd`, `DROP`/`TRUNCATE`, hook bypass flags |
| `unverified_done_claim` | block | "done / fixed / tests pass" reports with no evidence (test counts, exit codes, CI URL, command output) |
| `mock_or_silent_fallback` | block | `except: pass`, stub returns marked TODO, mock objects in production paths, `pytest \|\| true`, "fall back to mock", skip markers added to tests |
| `missing_verification_step` | warn | plans or reports that change code but name no test, build, lint or health check |
| `repeated_failure_loop` | block/warn | the same call has already failed twice in this task (block); unbounded `while true` retry loops (warn) |
| `stale_lock_removal` | warn | deleting `.lock` or `.pid` files without checking the holder |
| `budget_timeout_guard` | warn | `sleep infinity` or multi-hour waits with no timeout |
| `dirty_workdir_push` | warn | `git add -A && … git push` with no review step |

To exempt a rule on one call, add `cascade:allow <rule_id>` inline. To exempt it everywhere, add it
to the `allow_rules` setting.

## Modes

| mode | Tier-0 BLOCK finding | Tier-0 WARN finding |
|---|---|---|
| `shadow` | logged and counted only | logged |
| `advise` (default) | sent to the human approval gate (`action: approve`) | logged |
| `enforce` | vetoed (`action: block`) | sent to the human approval gate |

Tier-1 never vetoes a tool call by itself. It runs on demand through the `cascade_preflight` tool and
the `hermes cascade check` command, where its verdict is advisory and Tier-0 stays authoritative.

## Configuration

Settings live under `plugins.entries.local-cascade.settings` and are re-read on every call, so they
are safe to change per profile.

| key | default | description |
|---|---|---|
| `mode` | `advise` | `shadow` \| `advise` \| `enforce` |
| `slm_base_url` | `http://127.0.0.1:11531/v1` | OpenAI-compatible base URL of the local SLM |
| `slm_health_url` | `http://127.0.0.1:11531/health` | optional; `{"memguard":{"admit":false}}` or HTTP 503 causes backoff. Empty disables it. |
| `slm_model` | `auto` | model id, or `auto` for the first id from `GET /models` |
| `batch_n` | `4` | Tier-1 lanes (B). `1` gives a single greedy lane; `0` gives Tier-0 only |
| `escalation_threshold` | `0.75` | minimum certainty to resolve locally |
| `memguard_max_wait_s` | `2.0` | maximum total backoff before Tier-1 is skipped (ESCALATE) |
| `allow_rules` | `[]` | rule ids to exempt (optional) |
| `allow_remote_slm` | `false` | permit a non-loopback SLM URL (optional) |

The health endpoint may also report `memguard.max_batch`. When the host can only take one lane, the
cascade drops to B=1 instead of queueing.

## Surfaces

- **Hooks:**
  - `pre_tool_call` inspects mutating tools (terminal, shell, write, patch, edit, execute_code, git).
  - `post_tool_call` tracks identical failing calls per task, which feeds the retry-loop guard.
  - `on_session_end` flushes counters into the profile's plugin state.
- **Tool:** `cascade_preflight(text, kind=report|plan|diff|command|code|text, tier1=true)` returns
  JSON with the verdict, findings, Tier-1 votes and a recommendation. Ask the agent to call it
  before it claims a task is done.
- **Slash command:** `/cascade status | mode <shadow|advise|enforce> | rules | stats`
- **CLI:** `hermes cascade status | check <text|-> [--kind K] [--tier0-only] | rules | stats`. The
  `check` subcommand exits 1 on BLOCK or ESCALATE.

## Benchmark methodology

The numbers below are generic results from a private evaluation of this architecture. They are not
a guarantee for your model or workload, so re-run the method on your own data.

- **Corpus:** labelled agent artifacts (plans, diffs, completion reports, shell commands) drawn from
  real coding-agent sessions. Each one is labelled PASS, BLOCK or ESCALATE by a frontier reviewer
  and spot-checked by hand. Benign *controls* (look-alike but safe commands and reports) measure
  false blocks.
- **Arms:**
  - Tier-0 alone;
  - raw SLM with B=1 and greedy decoding;
  - the full cascade: Tier-0, then B=4 at temperature 0.6, the verifier, majority vote and the
    escalation threshold.
- **Metrics:**
  - **false-green rate:** a BLOCK or ESCALATE item resolved as PASS — the costly error;
  - **false-block rate** on controls;
  - escalation rate;
  - tokens per item;
  - p50 latency, with memguard admission recorded alongside.

| arm | false-green | notes |
|---|---|---|
| Tier-0 only | n/a | median about 0.01 ms per check, **0 false blocks** on controls |
| raw SLM, B=1 | 16.7% | cheapest Tier-1, but too optimistic |
| cascade, B=4 + verifier | **2.8%** | uncertain items escalate instead of passing |

Recommended policy: **Tier-0 authoritative, Tier-1 advisory.** Let Tier-0 gate tool calls and use the
Tier-1 verdict to decide whether a frontier review turn is needed.

## Development

```bash
python -m pytest tests -q                                    # tests (stdlib + pytest only)
PRIVACY_SCAN_EXTRA='["term"]' python scripts/privacy_scan.py # privacy scan, prints file:line only
```

CI runs pytest on Python 3.10 and 3.12, gitleaks over history and the working tree, and the privacy
scan with private terms supplied from a repository secret.

## License

MIT
