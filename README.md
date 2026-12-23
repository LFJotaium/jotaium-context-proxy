# Jotaium's Context Proxy

> **I was the leading brain of this project, but all of the typed below is AI type shi, READ THE CODE AND USE IT ON YOUR OWN, I did test the token efficiency and it did return good results, but I still haven't tested it on the long run**

A lightweight local HTTP proxy and agent lifecycle hook toolkit built to solve the **Prompt Prefix Cache vs. Context Bloat** paradox in coding agents.

---

## Why I Built This (The Problem in Plain English)

Modern LLM APIs (Anthropic, OpenAI, Gemini) give you a **90% discount (`0.1×`)** on cached prompt prefixes — **but only if your prompt stays byte-for-byte identical from token 1.**

That puts coding agents in a nasty trap:
- **Delete an old error log or outdated file from Turn 3?** You shatter the prefix cache and pay **full price (`1.0×`)** to re-process Turns 4–30.
- **Leave all the junk in forever?** You pay `0.1×` rent on hundreds of thousands of dead tokens on *every single tool call*, and the model's reasoning degrades.

When I inspected real multi-hour coding sessions (500K–830K token prompts), **human messages + assistant reasoning were only 3.5%–8.9% of the prompt.** Over **75% of the prompt** was historical dead weight: superseded file reads, old full-file writes, old edit diffs, and giant terminal outputs.

**Jotaium's Context Proxy** sits cleanly between your coding agent and the LLM API (or hooks straight into your agent's tool lifecycle) to keep the `0.1×` cache intact while stripping dead weight only when the math actually pays off.

---

## How It Works (3 Stages + Agent Hooks)

### Stage 1 — The Observer (`--stage 1`)
Zero-mutation transparent proxy for **Anthropic (`/v1/messages`)** and **OpenAI (`/v1/chat/completions`)** (supports both streaming SSE and JSON).
- Computes **byte-exact rolling SHA-256 prefix hashes** (ignoring rolling Anthropic `cache_control` marker moves so there are zero false breaks).
- Pinpoints the exact message/block where a cache miss happened and calculates the exact `0.9×` miss penalty.
- Flags five classes of dead weight: `edited_file`, `superseded_file_read`, `stale_error_log`, `stale_tool_output`, and `duplicate_block`.

### Stage 2 — Stability Layout + Append-Only `<PATCH>` (`--stage 2`)
- Pins stable files in the prompt prefix so the `0.1×` cache stays unbroken.
- Shields in-place file mutations and compresses repeated file reads (scoped by exact `(path, start_line, end_line, byte_offset)`) into compact unified `<PATCH>` diffs or 1-line `status="unchanged"` stubs.
- Enforces safety gates (aborts diffing if a patch exceeds 72% of raw file size or similarity is too low).

### Stage 3 — Compaction + Virtual Memory Swap (`--stage 3`)
- Triggers a clean prefix rebuild **only when the math pays off**:
  - **Free TTL piggyback**: when the provider's ~5-minute cache TTL has already expired (so you were going to pay `1.0×` anyway!).
  - **Dead-weight threshold**: when reclaimable bloat exceeds 40% of the prompt.
- Keeps the last `N` messages (default `12`), all human prompts, and all assistant prose completely untouched so reasoning stays sharp.
- Swaps old bulky tool payloads out to deterministic local files (`.cache/<session>/<filepath>/`), leaving a 1-line `[SWAPPED: ...]` pointer stub so the agent can pull any old file or log back if it ever needs it.
- Freezes the compacted prefix so the very next turn immediately resumes **100% `0.1×` cache hits**.

### Bonus Built-Ins
- **Pre-flight Hard USD Budget Cap** (`--max-spend-usd`): blocks requests with `HTTP 429` *before* calling upstream so runaway agent loops can never burn through your balance.
- **Native Agent Lifecycle Hooks** (`context-proxy hook post-tool-use | pre-invocation | post-invocation`):
  - Deduplicates repeated file reads into `<PATCH>` / `unchanged` stubs, archives bulky `2,400+` token command outputs, auto-evicts files on edit failures, expires stale stubs after 60 steps, and automatically resets tracked file state on `/compact` (zero post-compact amnesia).
  - Surfaces zero-token inline alerts when cache TTL expires or bloat crosses 40%.
- **Per-Prompt Token Scorecard & Dark-Mode HTML Dashboard** (`context-proxy stats`): shows **Supposed to Read vs. Actually Read** for every prompt, broken down cleanly between `hooks` and `/compact` savings.

---

## Real Results (No Cherry-Picked Estimates)

### 1. Stage 1 vs. Stage 2 vs. Stage 3 Replay Benchmark
Replayed on real coding-agent transcripts (honestly billing `1.0×` on every compaction rebuild, protecting the last 12 messages):

| Workload | Turns | Final Prompt (S1 → S3) | Billed Cost Reduction (S3 vs S1) |
|---|---:|---:|---:|
| Synthetic In-Place File Mutation | 7 | Cache breaks `3 → 0` | **`-58.5%`** |
| Synthetic Tool Re-Read Loop | 6 | `-58.4%` prompt size | **`-54.5%`** |
| Real Session A (0 idle gaps) | 56 | `-51.2%` prompt size | **`-33.0%`** |
| Real Session B (6 TTL gaps) | 238 | `832K → 159K` tok | **`-74.8%`** |
| Real Session C (5 TTL gaps) | 158 | `612K → 114K` tok | **`-63.8%`** |
| Real Session D (15 TTL gaps) | 343 | `566K → 148K` tok | **`-70.4%`** |

### 2. Controlled Live A/B Test (Hooks OFF vs. Hooks ON)
Same 6 real codebase analysis prompts, same model, exact same 12 turns:
- **Uncached Input Tokens**: **`-29.6%`** (`94,591 → 66,627`)
- **Cached Input Tokens**: **`-22.9%`** (`552,925 → 426,517`)
- **Total Billed Token-Equivalents**: **`-25.3%`** (`156,731 → 117,098`)
- **Fallback Re-reads**: **`0`**

### 3. Real TTL-Triggered `/compact` in Live Use
- Prompt size dropped **`370,087 → 45,205` tokens (`-87.8%`)**, cutting per-turn cache rent by **`8.2×`** and saving **~3.28M raw input tokens** across the next 10 model calls alone.

---

## Quickstart

```bash
git clone https://github.com/LFJotaium/jotaium-context-proxy.git
cd jotaium-context-proxy

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[tokenizer,dev]"

# Run the full test suite (38 tests)
pytest -q
```

### Run the Local HTTP Proxy (Anthropic & OpenAI)

```bash
# Start Stage 3 proxy with a hard $1.00 spend cap
context-proxy serve --stage 3 --port 8787 --keep-recent 12 --max-spend-usd 1.00

# Point your coding agent at the proxy:
export ANTHROPIC_BASE_URL=http://127.0.0.1:8787
export OPENAI_BASE_URL=http://127.0.0.1:8787/v1
```

### Offline Tools, Benchmarks & Token Scorecard

```bash
# Built-in mock simulation (zero API spend)
context-proxy demo

# Stage 1 vs 2 vs 3 benchmark on any real transcript
context-proxy benchmark --transcript /path/to/transcript_full.jsonl

# Replay a transcript against ground-truth API cache stats
context-proxy replay-transcript /path/to/transcript_full.jsonl

# Generate a per-prompt "Supposed to Read vs Actually Read" table + HTML dashboard
context-proxy stats --last 5 --html logs/token_report.html

# Inspect proxy JSONL turn logs
context-proxy inspect logs/turns.jsonl
```

### Live Observer Endpoints

While `context-proxy serve` is running:
- `GET http://127.0.0.1:8787/_observer/health`
- `GET http://127.0.0.1:8787/_observer/sessions`
- `GET http://127.0.0.1:8787/_observer/sessions/<session_id>`
- `GET http://127.0.0.1:8787/_observer/recent`
- `GET http://127.0.0.1:8787/_observer/budget`

---

## Project Layout

```text
src/context_proxy/
├── app.py          # FastAPI transparent streaming/JSON proxy & observer API
├── stage2.py       # Stability layout, mutation shielding & append-only <PATCH>
├── stage3.py       # TTL/bloat compaction & deterministic .cache/ virtual memory swap
├── prefix.py       # Byte-exact rolling SHA-256 prefix diff & miss penalty math
├── dead_weight.py  # Stale file/log/tool bloat detector
├── hooks.py        # Native PostToolUse / PreInvocation / PostInvocation lifecycle hooks
├── stats.py        # Per-prompt Supposed-vs-Actual token ledger & HTML dashboard
├── budget.py       # Pre-flight hard USD spend cap (HTTP 429 guard)
├── parsers.py      # Anthropic & OpenAI canonical parsers + SSE usage tap
├── benchmark.py    # Stage 1 vs 2 vs 3 A/B/C replay benchmark runner
├── replay.py       # Ground-truth transcript cache replay tool
└── cli.py          # Unified CLI entrypoint
```

## License

MIT — built by **Jotaium**.
