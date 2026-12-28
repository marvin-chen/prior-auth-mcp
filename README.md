# prior-auth-mcp

A Python backend for clinical prior-authorization and CMS coverage verification built with the **Anthropic Claude SDK**, the official **MCP Python SDK**, **Pydantic v2** structured outputs, and a **Pytest** evaluation harness.

Given a de-identified clinical note and a requested CPT/HCPCS procedure code, the agent queries deterministic MCP tools for CMS coverage criteria and ICD-10-CM codes, verifies medical necessity without fabricating missing facts, and returns a strictly typed decision packet (`APPROVED`, `MISSING_DOCUMENTATION`, `ESCALATE_TO_CLINICIAN`, or `OUT_OF_SCOPE`) with verbatim citations from the clinical note.

## Safety Invariants

1. **Zero Hallucination:** Missing mandatory clinical facts (e.g., conservative therapy duration, sleep study AHI, radiographic grade) must return `MISSING_DOCUMENTATION` rather than being inferred.
2. **Verbatim Citation Grounding:** Every entry in `PriorAuthDecision.met_criteria` carries a `verbatim_quote` validated programmatically against the scrubbed clinical note (`all_citations_grounded()`).
3. **Pre-Flight PHI Scrubbing:** All clinical text passes through `agent.phi_scrubber.scrub_phi()` before any outbound LLM call. Audit metadata records spans and category counts only—never raw PHI.
4. **Deterministic Policy Evaluation:** Coverage criteria checks (`ALL` and `ANY` pathway logic) and ICD-10 lookups execute deterministically in the MCP server rather than in LLM free text.
5. **Explicit Escalation & Clean Refusal:** Ambiguous or conflicting notes invoke `escalate_to_clinician` (`ESCALATE_TO_CLINICIAN`); invalid or unmapped CPT/HCPCS codes refuse cleanly (`OUT_OF_SCOPE`).

## Architecture

```text
Clinical Note + CPT/HCPCS Code
        │
        ▼
┌────────────────────────────┐
│ Pre-Flight PHI Scrubber    │  src/agent/phi_scrubber.py
│ (Redacts names, DOB, MRN,  │  Preserves CPT/ICD-10 codes,
│  phone, SSN, email, addr)  │  durations, and clinical metrics
└─────────────┬──────────────┘
              │
              ▼
┌────────────────────────────┐      MCP (stdio)      ┌──────────────────────────────┐
│ Claude Agent Loop [Phase 2]│ ◄───────────────────► │ prior-auth-mcp Server        │
│ + Prompt Caching           │                       │ src/mcp_server/server.py     │
│ + Strict Pydantic Output   │                       │                              │
└─────────────┬──────────────┘                       │ Tools:                       │
              │                                      │ • lookup_icd10               │
              ▼                                      │ • get_coverage_policy        │
┌────────────────────────────┐                       │ • check_documentation_gap    │
│ PriorAuthDecision Packet   │  src/agent/schemas.py │ • escalate_to_clinician      │
│ (Pydantic v2 + Grounding)  │                       └──────────────┬───────────────┘
└────────────────────────────┘                                      │
                                                                    ▼
                                                     ┌──────────────────────────────┐
                                                     │ CMS Policies & ICD-10 Store  │
                                                     │ data/policies/*.json         │
                                                     │ data/icd10_codes.json        │
                                                     └──────────────────────────────┘
```

## Seeded CMS Coverage Policies

| Policy ID | Type | Procedure | CPT / HCPCS Codes | Coverage Logic |
| --- | --- | --- | --- | --- |
| `LCD-L34220` | LCD | MRI of the Lumbar Spine | `72148`, `72149`, `72158` | Clinical exam **AND** (`>= 6 weeks` conservative therapy **OR** acute red flags) |
| `NCD-240.4` | NCD | CPAP Therapy for Obstructive Sleep Apnea | `E0601` | Face-to-face eval + sleep study **AND** (`AHI >= 15` **OR** `AHI 5–14` with symptoms/comorbidities) |
| `LCD-L36715` | LCD | BRCA1 and BRCA2 Genetic Testing | `81162`, `81163`, `81216` | Genetic counseling + management impact **AND** (personal high-risk cancer **OR** familial risk/variant) |
| `LCD-L36575` | LCD | Total Knee Arthroplasty (TKA) | `27447` | Radiographic OA + ADL limitation + `>= 3 months` conservative tx + surgical clearance |
| `LCD-L39015` | LCD | Lumbar Epidural Steroid Injection | `62323`, `64483` | Radicular pain + concordant MRI/CT + `>= 4 weeks` conservative tx (or acute severe) + image guidance |

## MCP Tools

Exposed via the official `mcp` Python SDK v2 (`MCPServer`) in `src/mcp_server/server.py`:

- `lookup_icd10(query: str)` — Validates and searches ICD-10-CM codes by exact code (dot/case-insensitive), prefix, or clinical keywords.
- `get_coverage_policy(cpt_code: str)` — Returns the structured CMS LCD/NCD criteria and requirement groups for a CPT/HCPCS code, or a clean out-of-scope response for invalid/unmapped codes.
- `check_documentation_gap(policy_id: str, met_criteria_ids: list[str])` — Deterministically evaluates `ALL` and `ANY` requirement groups and reports missing criteria, unsatisfied groups, and unrecognized criterion IDs.
- `escalate_to_clinician(reason: str, missing_fields: list[str])` — Generates a structured human-in-the-loop `EscalationPacket` for ambiguous or contradictory clinical charts.

## Quickstart

Requires **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/).

```bash
# Install runtime and dev dependencies
uv sync --dev

# Run unit & MCP integration tests
uv run pytest tests

# Lint & formatting checks
uv run ruff check src tests
uv run ruff format --check src tests

# Strict static type checking (mypy --strict + pydantic.mypy)
uv run mypy src tests

# Run the MCP server over stdio
uv run prior-auth-mcp-server
```

## Project Layout

```text
.
├── AGENTS.md                         # Architecture, guardrails, and verification workflow
├── pyproject.toml                    # Project metadata, dependencies, and tool config
├── data/
│   ├── icd10_codes.json              # ICD-10-CM lookup table
│   └── policies/                     # Structured CMS LCD/NCD JSON policy files
├── src/
│   ├── agent/
│   │   ├── schemas.py                # Strict Pydantic v2 models & citation grounding check
│   │   └── phi_scrubber.py           # Pre-flight deterministic PHI scrubber
│   └── mcp_server/
│       ├── store.py                  # Policy/ICD-10 loader & deterministic gap engine
│       └── server.py                 # MCPServer exposing 4 read-only tools
└── tests/
    ├── test_schemas.py               # Schema invariant & citation grounding tests
    ├── test_phi_scrubber.py          # PHI redaction & clinical-preservation tests
    └── test_mcp_server.py            # Policy store & MCP tool integration tests
```

## Roadmap

- **Phase 1 (Complete):** Project scaffold, `AGENTS.md`, strict Pydantic v2 schemas, pre-flight PHI scrubber, 5 seeded CMS LCD/NCD policies + ICD-10 table, MCP v2 server with 4 deterministic tools, and unit/integration test suite.
- **Phase 2 (Next):** CMS policy ingestion/seeding script (`scripts/fetch_cms_policies.py`), Anthropic SDK agentic tool-use loop with prompt caching & token/latency telemetry (`src/agent/client.py`), and single-note CLI demo (`src/cli.py`).
- **Phase 3 (Planned):** 25-case synthetic golden evaluation dataset (`evals/dataset.json`) and Pytest evaluation harness (`evals/test_evals.py`) reporting Decision Accuracy, Citation Grounding Rate, Escalation Recall, and Latency/Token Cost.
