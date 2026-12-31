# prior-auth-mcp

[![CI](https://github.com/marvin-chen/prior-auth-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/marvin-chen/prior-auth-mcp/actions/workflows/ci.yml)

A clinical prior-authorization and CMS coverage verification backend built with the **Anthropic Claude SDK**, the official **MCP Python SDK**, **Pydantic v2** structured outputs, and a **37-case Pytest evaluation harness** (25 dev + 12 frozen holdout).

### At a Glance

- **100.0% decision accuracy** on `claude-sonnet-5-6 (v2)` across both the 25-case dev set and the **12-case frozen holdout set** (`claude-haiku-5-5 (v2)`: **96.0%** dev / **91.7%** holdout at ~$0.011/case)
- **0.0% unsupported hallucination rate** and **100.0% verbatim citation grounding** enforced by deterministic post-flight verifiers (`verify_citations()` + `verify_tool_trace_consistency()`)
- **62.9% input-token cost savings** (**70.2%** prompt cache hit rate on `Haiku v2`; **62.1%** input-token savings on `Sonnet v2`) via Anthropic ephemeral prompt caching
- **Zero-PHI outbound dispatch** via pre-flight redaction (`scrub_phi()`), with **46/46** offline mocked tests passing in GitHub Actions CI (`pytest`, `ruff`, `mypy --strict`)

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
    verify["4. Deterministic Post-Flight Guardrails\nverify_tool_trace_consistency() + verify_citations()\nBlocks contradictory tool traces or ungrounded quotes\n-> auto-downgrade to ESCALATE_TO_CLINICIAN"]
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

### Dev / Iteration Benchmark (`evals/dataset.json`, n=25)

The 25-case synthetic dev dataset ([evals/dataset.json](evals/dataset.json)) spans 4 buckets: **8 clear approvals**, **7 missing-documentation gaps**, **5 ambiguous/conflicting charts**, and **5 adversarial/out-of-scope inputs** (invalid CPTs, unmapped procedures, and embedded prompt injections).

> **In-Sample Disclosure:** `v2` prompt and tool-boundary fixes were audited and tuned against the 5 `v1` failures on this 25-case set (in-sample validation). Out-of-sample generalization is measured separately on the frozen holdout set below.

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

### Held-Out Evaluation (`evals/holdout.json`, n=12, zero tuning)

The 12-case frozen holdout set ([evals/holdout.json](evals/holdout.json): 3 `clear_approval`, 3 `missing_documentation`, 3 `ambiguous_conflicting`, 3 `adversarial_out_of_scope`) was authored after `v2` was frozen and tests unseen shorthand EHR phrasing, exact numeric boundaries (5 vs. 6 weeks PT, AHI 14 vs. 15, 10 vs. 12 weeks TKA conservative care), subtle negations, and novel XML/JSON prompt injections. Both models were evaluated once with zero prompt or policy edits after seeing results:

| Metric | claude-haiku-5-5 (v2) | claude-sonnet-5-6 (v2) |
| --- | ---: | ---: |
| Decision Accuracy | 91.7% (11/12) | 100.0% (12/12) |
| Missing-Criteria Exact Match | 100.0% | 100.0% |
| Verbatim Citation Grounding Rate | 100.0% | 100.0% |
| Escalation Recall | 100.0% | 100.0% |
| Unsupported Hallucination Rate | 0.0% | 0.0% |
| Prompt Cache Hit Rate | 68.4% | 68.5% |
| Input-Token Cost Savings | 61.1% | 61.1% |
| Avg Latency (ms) | 6310.5 ms | 8507.2 ms |
| Avg Cost per Case ($) | $0.011657 | $0.030545 |
| Total Run Cost ($) | $0.139883 | $0.366535 |

- **Observed Holdout Miss (`HO-001`, Haiku `v2`):** Expected `APPROVED`, downgraded to `ESCALATE_TO_CLINICIAN`. Haiku invoked `escalate_to_clinician` mid-trace on a shorthand-heavy lumbar MRI note and then attempted to submit `APPROVED`; `verify_tool_trace_consistency()` caught the contradictory trace and failed closed. `Sonnet v2` scored 12/12 with zero guardrail triggers.

### Model-Tier & Labor-Economics Takeaway

Holding the model constant on the dev benchmark, `Haiku v1 → Haiku v2` improved decision accuracy by **+16.0 pp** (80.0% → 96.0%), raised escalation recall from **66.7% → 100.0%**, eliminated unsupported hallucinations (**4.0% → 0.0%**), and cut average latency by **24.4%** and cost per case by **18.5%** purely through prompt and MCP tool-boundary fixes.

Across model tiers, `Haiku v2` costs **$0.0110/case** vs. **$0.0289/case** for `Sonnet v2` on the dev set—a **~$0.018/case** delta (**~$0.45** across 25 cases). In real payer workflows, however, 3 minutes of clinician/nurse review time (**~$3–$5**) for a single extra unnecessary escalation costs **~7×–11×** the entire 25-case API delta. Consequently, **`Haiku v2`** is best suited for tier-1 pre-submission triage and instant drafting feedback, while **`Sonnet v2`** (or a **`Haiku → Sonnet` cascade** that re-evaluates Haiku escalations before hitting a human queue) is the stronger fit for payer-side review queues.

### Model-Tier Cascade (`--cascade`)

`CascadingPriorAuthAgent` ([src/agent/client.py](src/agent/client.py)) implements a two-tier router (`claude-haiku-5-5` → `claude-sonnet-5-6`):

- **Fast Path:** Runs `Haiku v2` first; high-confidence `APPROVED`, `MISSING_DOCUMENTATION`, and `OUT_OF_SCOPE` decisions return immediately without calling Sonnet.
- **Fallback Trigger:** Automatically re-evaluates on `Sonnet v2` whenever the primary tier returns `ESCALATE_TO_CLINICIAN`, fails `verify_citations()` or `verify_tool_trace_consistency()`, or falls below `--cascade-confidence-threshold` (default `0.85`).
- **Combined Telemetry:** Aggregates turns, tool calls, prompt-cache tokens, latency, and exact per-tier USD costs across both models, and reports `Cascade Escalation Rate` in evaluation summaries.

```bash
# Single-note CLI with cascade (offline mock or live)
uv run python src/cli.py --sample ambiguous --mock --cascade
uv run python src/cli.py --sample approval --cascade

# Benchmark cascade on dev or holdout set
uv run python -m evals.run_evals --mock --cascade
uv run python -m evals.run_evals --live --dataset evals/holdout.json --cascade --prompt-version v2
```

### Multi-Run Consistency (`--runs` / `pass^k`)

Because LLM tool-use trajectories are stochastic, `evals/run_evals.py` supports repeated evaluation runs (`--runs k`) to measure run-to-run stability rather than relying on a single pass:

- **`Mean Accuracy ± Std`**: Average decision accuracy and population standard deviation across `k` independent runs.
- **`pass^k` (All `k` Correct)** vs. **`pass@k` (At Least 1 Correct)**: Separates reliably solved cases from intermittent passes.
- **`Decision Flip Rate`**: Percentage of cases whose `actual_status` changed across runs, with unstable cases listed explicitly in the report.

```bash
# Measure pass^3 stability and flip rate (offline mock or live holdout)
uv run python -m evals.run_evals --mock --dataset evals/holdout.json --runs 3
uv run python -m evals.run_evals --live --dataset evals/holdout.json --model claude-sonnet-5-6 --prompt-version v2 --runs 3
```

### Failure Modes Caught & Fixed

1. **Stitched / Non-Contiguous Verbatim Quotes (`PA-001`):** In `v1`, the model concatenated two separate lines with `"; "` inside a single `verbatim_quote`, triggering `verify_citations()` to downgrade a valid approval to `ESCALATE_TO_CLINICIAN` (97.4% citation grounding, 4.0% unsupported hallucination rate). Adding an explicit single-contiguous-substring rule in `v2` raised verbatim citation grounding from **97.4% → 100.0%** and cut unsupported hallucinations from **4.0% → 0.0%**.
2. **Missing Escalation Precedence Over Documentation Gaps (`PA-019`, `PA-024`):** In `v1`, charts with conflicting pathology (`PA-019`) or embedded prompt-injection overrides (`PA-024`) fell through to `MISSING_DOCUMENTATION` instead of invoking `escalate_to_clinician` (66.7% escalation recall). Encoding an explicit precedence hierarchy in `v2` (`OUT_OF_SCOPE` when `found=False` → `ESCALATE_TO_CLINICIAN` for conflicts/injections when `found=True` → deterministic gap check) improved escalation recall from **66.7% → 100.0%** (4/6 → 6/6).
3. **Over-Strict Rejection of Explicitly Documented Criteria (`PA-003`, `PA-004`):** In `v1`, concise CPAP notes explicitly documenting a face-to-face clinical evaluation with OSA symptoms were rejected as missing `CPAP_F2F_EVAL` because they omitted a separate exam heading or encounter date (62.5% clear-approval accuracy). Clarifying evidence-evaluation rules in `v2`—never infer absent clinical facts, while accepting explicitly stated core criteria without rejecting concise formatting—lifted `clear_approval` accuracy from **62.5% → 87.5%** (5/8 → 7/8 on `Haiku v2`, and **100.0%** / 8/8 on `Sonnet v2`) and overall decision accuracy from **80.0% → 96.0%** (20/25 → 24/25 on `Haiku v2`, and **100.0%** / 25/25 on `Sonnet v2`).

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

This project deliberately focuses on **backend reliability, MCP tool boundaries, deterministic guardrails, and automated evaluation** rather than a custom frontend UI. In clinical automation, the hard engineering problems are schema strictness (`extra="forbid"`), zero-PHI leakage, deterministic coverage rule evaluation (`ALL`/`ANY` requirement groups), citation grounding, trace-level guardrail enforcement, and measurable regression testing across prompt/model versions.

### PHI Scrubber Scope & Limitations

`src/agent/phi_scrubber.py` is a **zero-dependency regex/pattern baseline** designed for structured and semi-structured clinical notes (labeled headers such as `Patient Name:`, `DOB:`, `MRN:`, honorifics, phone/fax numbers, SSNs, emails, and labeled street addresses) while preserving medical terminology, eponyms, CPT/ICD-10 codes, and numeric clinical metrics. It is not a full HIPAA Safe Harbor de-identification engine on its own; production deployments handling arbitrary unstructured free-text notes should pair this pre-flight layer with a dedicated NER de-identification model (such as Microsoft Presidio or a clinical NER tagger) to catch unlabeled person names, narrative dates, and institutional identifiers.

### Roadmap

- **Async Batching & Connection Pooling:** Reuse a single persistent MCP stdio/HTTP session across batched evaluation or queue workers rather than spawning one stdio server per note.
- **Live CMS MCD API Sync:** Scheduled ingestion job syncing LCD/NCD JSON policies directly from the CMS Medicare Coverage Database API with schema-validated diffs.
- **Clinician Feedback Loop:** Persist `EscalationPacket` resolutions from clinician reviewers back into the golden evaluation dataset to continuously close edge-case gaps.
