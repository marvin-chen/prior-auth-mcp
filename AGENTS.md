# AGENTS.md — `prior-auth-mcp`

This document defines the architecture, coding conventions, safety guardrails, and verification workflow for `prior-auth-mcp`.

## 1. Mission & Non-Negotiable Safety Invariants

`prior-auth-mcp` evaluates de-identified clinical notes against real CMS Local/National Coverage Determinations (LCDs/NCDs) for requested CPT/HCPCS procedures and outputs a strictly typed prior-authorization decision packet.

1. **Zero Hallucination**: Never infer or fabricate missing clinical facts (e.g., conservative therapy duration, imaging findings, AHI scores). Missing mandatory facts must produce `MISSING_DOCUMENTATION`.
2. **Verbatim Citation Grounding**: Every entry in `PriorAuthDecision.met_criteria` must include a `verbatim_quote` that appears word-for-word in the (scrubbed) clinical note.
3. **Pre-Flight PHI Scrubbing**: All clinical text must pass through `agent.phi_scrubber.scrub_phi()` before any outbound LLM API call. Raw PHI must never be logged or persisted in redaction metadata.
4. **Deterministic Policy Evaluation**: Coverage criteria checks (`check_documentation_gap`) and code lookups (`lookup_icd10`, `get_coverage_policy`) execute deterministically inside the MCP server—never solely in LLM free text.
5. **Explicit Escalation & Clean Refusal**:
   - Ambiguous, contradictory, or clinically complex notes must invoke `escalate_to_clinician` and return `ESCALATE_TO_CLINICIAN`.
   - Invalid or unmapped CPT/HCPCS codes must refuse cleanly with `OUT_OF_SCOPE`.

## 2. Repository Structure

```text
.
├── .env.example                      # Env var template (ANTHROPIC_API_KEY, CLAUDE_MODEL)
├── AGENTS.md                         # Architecture, conventions, and verification commands
├── README.md                         # Project overview
├── pyproject.toml                    # Dependencies, hatchling build, pytest/ruff/mypy config
├── data/
│   ├── icd10_codes.json              # ICD-10-CM lookup table
│   ├── policies/                     # Structured CMS LCD/NCD coverage policy JSON files
│   │   ├── lcd_l34220_lumbar_mri.json
│   │   ├── ncd_240_4_cpap_osa.json
│   │   ├── lcd_l36715_brca_testing.json
│   │   ├── lcd_l36575_total_knee_arthroplasty.json
│   │   └── lcd_l39015_lumbar_esi.json
│   └── samples/                      # Sample clinical notes for CLI demos
│       ├── approval.txt
│       ├── missing_docs.txt
│       └── ambiguous.txt
├── src/
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── schemas.py                # Strict Pydantic v2 models & citation grounding check
│   │   ├── phi_scrubber.py           # Pre-flight regex/pattern PHI scrubber
│   │   ├── telemetry.py              # Prompt caching helpers, token/cost estimation, RunTelemetry
│   │   └── client.py                 # MCP-connected Claude tool-use loop, citation verifier, mock client
│   ├── mcp_server/
│   │   ├── __init__.py
│   │   ├── store.py                  # Deterministic local JSON policy & ICD-10 repository
│   │   └── server.py                 # Official MCP Python SDK server exposing 4 read-only tools
│   └── cli.py                        # Demo-ready Rich CLI (--sample, --note, --mock, --model)
├── tests/
│   ├── test_schemas.py               # Unit tests for Pydantic v2 models & invariants
│   ├── test_phi_scrubber.py          # Unit tests for PHI redaction & clinical-term preservation
│   ├── test_mcp_server.py            # Unit tests for MCP server tools & policy gap engine
│   └── test_agent_loop.py            # Mocked integration tests for agent loop, guardrails, and CLI
└── evals/
    ├── __init__.py
    ├── dataset.json                  # 25-case synthetic golden evaluation dataset (8/7/5/5)
    ├── run_evals.py                  # Offline (--mock) & live (--live) eval runner + metrics
    ├── compare_runs.py               # Markdown diff table generator for saved eval runs
    └── test_evals.py                 # Pytest evaluation harness & metric unit tests
```

## 3. Component Boundaries

- **`src/agent/schemas.py`**: Source of truth for all Pydantic v2 data contracts (`DecisionStatus`, `CriterionEvidence`, `MissingCriterion`, `PriorAuthDecision`, `PolicyCriterion`, `RequirementGroup`, `CoveragePolicy`, `ICD10Code`, `DocumentationGapResult`, `EscalationPacket`). All models use `ConfigDict(extra="forbid")` to catch schema drift immediately.
- **`src/agent/phi_scrubber.py`**: Pure, deterministic pre-flight PHI scrubber redacting patient/provider names (in labeled headers and honorifics), DOBs, phone/fax numbers, MRNs/account/member IDs, SSNs, emails, and labeled street addresses while preserving medical terminology, eponyms, CPT/HCPCS codes, ICD-10 codes, lab metrics, and therapy durations.
- **`src/agent/telemetry.py`**: Anthropic ephemeral prompt-caching helpers (`build_cached_system_prompt`, `apply_tool_cache_control`), `ToolCallTrace`, `RunTelemetry`, `TelemetryAccumulator`, and per-model cost estimation (`claude-haiku-5-5`, `claude-sonnet-5-6`, etc.).
- **`src/agent/client.py`**: `PriorAuthAgent` connecting to `src/mcp_server/server.py` over stdio via `mcp.ClientSession`, pre-flight PHI scrubbing, bounded multi-step Anthropic tool-use loop (`max_turns=8`), strict `PriorAuthDecision` structured output, deterministic `verify_citations()` downgrade guardrail, and offline `MockAnthropicClient`.
- **`src/cli.py`**: Rich CLI supporting `--sample approval|missing_docs|ambiguous`, `--note <path> --cpt <code>`, `--model`, `--max-turns`, and offline `--mock` mode (loads `.env` via `python-dotenv`).
- **`src/mcp_server/store.py`**: Loads and validates `data/policies/*.json` and `data/icd10_codes.json` through Pydantic schemas at startup and provides deterministic lookup & rule-evaluation methods.
- **`src/mcp_server/server.py`**: Official `mcp` Python SDK v2 (`MCPServer`) server exposing exactly 4 read-only/deterministic tools:
  1. `lookup_icd10(query: str)`
  2. `get_coverage_policy(cpt_code: str)`
  3. `check_documentation_gap(policy_id: str, met_criteria_ids: list[str])`
  4. `escalate_to_clinician(reason: str, missing_fields: list[str])`

## 4. Coding Conventions

- **Python 3.11+**: Use modern typing (`list[str]`, `str | None`, `StrEnum`, `Literal`).
- **Strict Typing**: All functions and methods must have full type annotations and pass `mypy --strict` (with `pydantic.mypy`).
- **Immutability & Validation**: Use Pydantic v2 models with `extra="forbid"` at every boundary. Validate invariants (e.g., `APPROVED` cannot have `missing_criteria`; `ESCALATE_TO_CLINICIAN` must have `escalation_reason`) inside model validators.
- **No Silent Failures**: Return structured results (`found=False`, `unrecognized_criteria_ids`, etc.) from MCP tools rather than crashing tool loops on invalid user/model inputs.
- **Testability**: Keep tool business logic cleanly testable both directly and via the `MCPServer` tool registry (`await mcp.call_tool(...)`).

## 5. Verification Commands

Run all commands via `uv` scoped to project directories:

```bash
# Sync environment (creates/updates .venv)
uv sync --dev

# Run full test & eval suite (offline, zero API key)
uv run pytest

# Lint & formatting check
uv run ruff check src tests evals
uv run ruff format --check src tests evals

# Strict static type checking
uv run mypy src tests evals

# Offline demo CLI (zero API key, zero spend; exercises real MCP stdio server)
uv run python src/cli.py --sample approval --mock
uv run python src/cli.py --sample missing_docs --mock
uv run python src/cli.py --sample ambiguous --mock

# Live CLI (requires ANTHROPIC_API_KEY in .env or environment)
uv run python src/cli.py --sample approval
uv run python src/cli.py --note data/samples/approval.txt --cpt 72148 --model claude-sonnet-5-6

# 25-case evaluation harness (offline mock vs live benchmark)
uv run python -m evals.run_evals --mock
uv run python -m evals.run_evals --live --model claude-haiku-5-5 --prompt-version v1
uv run python -m evals.run_evals --live --model claude-sonnet-5-6 --prompt-version v2
uv run python -m evals.compare_runs evals/results/<run_a>.json evals/results/<run_b>.json
```
