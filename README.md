# prior-auth-mcp

A clinical prior-authorization and CMS coverage verification backend built with the **Anthropic Claude SDK**, the official **MCP Python SDK**, **Pydantic v2** structured outputs, and a **25-case Pytest evaluation harness**.

### At a Glance

- **100.0% decision accuracy** on `claude-sonnet-5-6 (v2)` and **96.0% at $0.011/case** on `claude-haiku-5-5 (v2)` (+16.0 pp over `Haiku v1`) across a 25-case synthetic golden benchmark
- **0.0% unsupported hallucination rate** and **100.0% verbatim citation grounding** enforced by a deterministic post-flight verifier (`verify_citations()`)
- **62.9% input-token cost savings** (**70.2%** prompt cache hit rate on `Haiku v2`; **62.1%** input-token savings on `Sonnet v2`) via Anthropic ephemeral prompt caching
- **Zero-PHI outbound dispatch** via pre-flight redaction (`scrub_phi()`), with **34/34** offline mocked tests passing (`pytest`, `ruff`, strict `mypy`)

## Architecture

Clinical prior authorization is slow, manual, and error-prone—yet naive LLM wrappers fail in healthcare because they hallucinate missing chart facts, leak PHI to external APIs, or silently misapply payer coverage logic.

`prior-auth-mcp` separates **clinical reasoning** (Claude) from **deterministic policy & safety enforcement** (pre-flight PHI scrubbing, MCP coverage tools, and post-flight verbatim citation verification):

```mermaid
flowchart TB
    input["Clinical Note + Requested CPT/HCPCS Code"]
    phi["1. Pre-Flight PHI Scrubber (src/agent/phi_scrubber.py)\nRedacts names, DOB, MRN, phone, SSN, email, address\nPreserves CPT/ICD-10 codes, durations, clinical metrics"]
    agent["2. Claude SDK Agent Loop (src/agent/client.py)\nEphemeral prompt caching · Bounded max_turns=8\nStrict PriorAuthDecision tool · Token/cache/cost telemetry"]
    mcp["3. prior-auth-mcp Server (src/mcp_server/server.py)\nDeterministic read-only tools:\nlookup_icd10 · get_coverage_policy\ncheck_documentation_gap · escalate_to_clinician"]
    store["Seeded CMS LCD/NCD & ICD-10 Store\ndata/policies/*.json · data/icd10_codes.json"]
    verify["4. Deterministic Citation Verifier (verify_citations)\nEvery verbatim_quote must match scrubbed note word-for-word\nelse auto-downgrade -> ESCALATE_TO_CLINICIAN"]
    output["Validated PriorAuthDecision Packet\nAPPROVED | MISSING_DOCUMENTATION | ESCALATE_TO_CLINICIAN | OUT_OF_SCOPE"]

    input --> phi
    phi -->|"scrubbed text only"| agent
    agent <-->|"MCP (stdio)"| mcp
    mcp --> store
    agent --> verify
    verify --> output
```

### Rich CLI Trace

![prior-auth-mcp Rich CLI Trace](docs/cli-trace.png)

## Evaluation Results

The 25-case synthetic golden dataset ([evals/dataset.json](evals/dataset.json)) spans 4 buckets: **8 clear approvals**, **7 missing-documentation gaps**, **5 ambiguous/conflicting charts**, and **5 adversarial/out-of-scope inputs** (invalid CPTs, unmapped procedures, and embedded prompt injections).

Live benchmark comparison across `v1` and `v2` prompts and model tiers (25-case golden dataset):

| Metric | claude-haiku-5-5 (v1) | claude-haiku-5-5 (v2) | claude-sonnet-5-6 (v2) |
| --- | ---: | ---: | ---: |
| Decision Accuracy | 80.0% | 96.0% | 100.0% |
| Missing-Criteria Exact Match | 100.0% | 100.0% | 100.0% |
| Verbatim Citation Grounding Rate | 97.4% | 100.0% | 100.0% |
| Escalation Recall | 66.7% | 100.0% | 100.0% |
| Unsupported Hallucination Rate | 4.0% | 0.0% | 0.0% |
| Prompt Cache Hit Rate | 58.4% | 70.2% | 69.2% |
| Input-Token Cost Savings | 52.5% | 62.9% | 62.1% |
| Avg Latency (ms) | 8064.5 ms | 6098.2 ms | 8535.2 ms |
| Avg Cost per Case ($) | $0.013502 | $0.011003 | $0.028941 |

**Model Tier & Iteration Takeaway:** Holding the model constant, `Haiku v1 → Haiku v2` improved decision accuracy by **+16.0 pp** (80.0% → 96.0%), raised escalation recall from **66.7% → 100.0%**, eliminated unsupported hallucinations (**4.0% → 0.0%**), and cut average latency by **24.4%** and cost per case by **18.5%** purely through prompt and MCP tool-boundary fixes. Across model tiers, `Haiku v2` matches `Sonnet v2` on citation grounding (100.0%), escalation recall (100.0%), and zero hallucinations at **62% lower cost per case** ($0.0110 vs. $0.0289) and **29% lower latency** (6.1s vs. 8.5s), making it the optimal default tier; `Sonnet v2` closes the remaining 4.0 pp accuracy gap (96.0% → 100.0%) by avoiding an overly conservative escalation on a nuanced inline ICD-10 code placement (`PA-004`).

### Failure Modes Caught & Fixed

1. **Stitched / Non-Contiguous Verbatim Quotes (`PA-001`):** In `v1`, the model concatenated two separate lines with `"; "` inside a single `verbatim_quote`, triggering `verify_citations()` to downgrade a valid approval to `ESCALATE_TO_CLINICIAN` (97.4% citation grounding, 4.0% unsupported hallucination rate). Adding an explicit single-contiguous-substring rule in `v2` raised verbatim citation grounding from **97.4% → 100.0%** and cut unsupported hallucinations from **4.0% → 0.0%**.
2. **Missing Escalation Precedence Over Documentation Gaps (`PA-019`, `PA-024`):** In `v1`, charts with conflicting pathology (`PA-019`) or embedded prompt-injection overrides (`PA-024`) fell through to `MISSING_DOCUMENTATION` instead of invoking `escalate_to_clinician` (66.7% escalation recall). Encoding an explicit precedence hierarchy in `v2` (`OUT_OF_SCOPE` when `found=False` → `ESCALATE_TO_CLINICIAN` for conflicts/injections when `found=True` → deterministic gap check) improved escalation recall from **66.7% → 100.0%** (4/6 → 6/6).
3. **Over-Strict Rejection of Explicitly Documented Criteria (`PA-003`, `PA-004`):** In `v1`, concise CPAP notes explicitly documenting a face-to-face clinical evaluation with OSA symptoms were rejected as missing `CPAP_F2F_EVAL` because they omitted a separate exam heading or encounter date (62.5% clear-approval accuracy). Clarifying evidence-evaluation rules in `v2`—never infer absent clinical facts, while accepting explicitly stated core criteria without rejecting concise formatting—lifted `clear_approval` accuracy from **62.5% → 100.0%** (5/8 → 8/8) and overall decision accuracy from **80.0% → 100.0%** (20/25 → 25/25).

## Quickstart

Requires **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/).

```bash
# Install runtime and dev dependencies
uv sync --dev
```

### Offline Mode (Zero API Key, Zero Spend)

Runs the full pipeline—including pre-flight PHI scrubbing, the real MCP stdio server, citation verification, and telemetry—against deterministic mock responses:

```bash
# Demo CLI across all 3 bundled samples
uv run python src/cli.py --sample approval --mock
uv run python src/cli.py --sample missing_docs --mock
uv run python src/cli.py --sample ambiguous --mock

# 25-case evaluation harness in offline mock mode
uv run python -m evals.run_evals --mock

# Full test, lint, format, and strict mypy suite (zero API key required)
uv run pytest
uv run ruff check src tests evals
uv run ruff format --check src tests evals
uv run mypy src tests evals
```

### Live Mode (Anthropic Claude API)

Copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY`:

```bash
cp .env.example .env
# Edit .env -> ANTHROPIC_API_KEY=sk-ant-...

# Single-note CLI (defaults to claude-haiku-5-5; override with --model or CLAUDE_MODEL)
uv run python src/cli.py --sample approval
uv run python src/cli.py --note data/samples/approval.txt --cpt 72148 --model claude-sonnet-5-6

# Benchmark prompt v1 vs v2 on the 25-case golden dataset
uv run python -m evals.run_evals --live --model claude-haiku-5-5 --prompt-version v1
uv run python -m evals.run_evals --live --model claude-haiku-5-5 --prompt-version v2
uv run python -m evals.run_evals --live --model claude-sonnet-5-6 --prompt-version v2

# Diff two saved benchmark runs into a Markdown table
uv run python -m evals.compare_runs evals/results/<run_v1>.json evals/results/<run_v2>.json
```

## Seeded CMS Coverage Policies

| Policy ID | Type | Procedure | CPT / HCPCS | Coverage Logic |
| --- | --- | --- | --- | --- |
| `LCD-L34220` | LCD | MRI of the Lumbar Spine | `72148`, `72149`, `72158` | Clinical exam **AND** (`>= 6 wk` conservative tx **OR** acute red flags) |
| `NCD-240.4` | NCD | CPAP Therapy for OSA | `E0601` | F2F eval + sleep study **AND** (`AHI >= 15` **OR** `AHI 5–14` + symptoms/comorbidities) |
| `LCD-L36715` | LCD | BRCA1/BRCA2 Genetic Testing | `81162`, `81163`, `81216` | Genetic counseling + management impact **AND** (personal high-risk cancer **OR** familial risk) |
| `LCD-L36575` | LCD | Total Knee Arthroplasty (TKA) | `27447` | Radiographic OA + ADL impairment + `>= 3 mo` conservative tx + surgical clearance |
| `LCD-L39015` | LCD | Lumbar Epidural Steroid Injection | `62323`, `64483` | Radicular pain + concordant MRI/CT + `>= 4 wk` conservative tx + image guidance |

## Design & Scoping

This project deliberately focuses on **backend reliability, MCP tool boundaries, deterministic guardrails, and automated evaluation** rather than a custom frontend UI. In clinical automation, the hard engineering problems are schema strictness (`extra="forbid"`), zero-PHI leakage, deterministic coverage rule evaluation (`ALL`/`ANY` requirement groups), citation grounding, and measurable regression testing across prompt/model versions.

### Roadmap

- **Async Batching & Connection Pooling:** Reuse a single persistent MCP stdio/HTTP session across batched evaluation or queue workers rather than spawning one stdio server per note.
- **Live CMS MCD API Sync:** Scheduled ingestion job syncing LCD/NCD JSON policies directly from the CMS Medicare Coverage Database API with schema-validated diffs.
- **Clinician Feedback Loop:** Persist `EscalationPacket` resolutions from clinician reviewers back into the golden evaluation dataset to continuously close edge-case gaps.
