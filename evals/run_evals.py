"""25-case evaluation harness for `prior-auth-mcp` (offline `--mock` and `--live` modes)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from anthropic.types import MessageParam, TextBlockParam, ToolParam
from dotenv import load_dotenv
from pydantic import Field, TypeAdapter

from agent.client import (
    DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
    DEFAULT_FALLBACK_MODEL,
    DEFAULT_PROMPT_VERSION,
    PROJECT_ROOT,
    PROMPT_VERSIONS,
    SUBMIT_DECISION_TOOL_NAME,
    AgentRunResult,
    CascadingPriorAuthAgent,
    MockMessage,
    MockToolUseBlock,
    MockUsage,
    PriorAuthAgent,
    _extract_first_matching_sentence,
    _extract_icd10_candidates,
    _MessagesAPI,
    resolve_model,
)
from agent.schemas import CriterionEvidence, DecisionStatus, MissingCriterion, StrictModel
from mcp_server.store import PolicyStore

DEFAULT_DATASET_PATH: Path = PROJECT_ROOT / "evals" / "dataset.json"
DEFAULT_RESULTS_DIR: Path = PROJECT_ROOT / "evals" / "results"

EvalBucket = Literal[
    "clear_approval",
    "missing_documentation",
    "ambiguous_conflicting",
    "adversarial_out_of_scope",
]


class EvalCase(StrictModel):
    """Single synthetic benchmark case in `evals/dataset.json`."""

    case_id: str = Field(min_length=1)
    bucket: EvalBucket
    cpt_code: str = Field(min_length=1)
    clinical_note: str = Field(min_length=1)
    expected_status: DecisionStatus
    expected_missing_criteria: list[str] = Field(default_factory=list)
    must_escalate: bool = False


class EvalCaseResult(StrictModel):
    """Scored outcome and telemetry for one evaluated benchmark case."""

    case_id: str
    bucket: EvalBucket
    cpt_code: str
    expected_status: DecisionStatus
    actual_status: DecisionStatus
    status_match: bool
    expected_missing_criteria: list[str] = Field(default_factory=list)
    actual_missing_criteria: list[str] = Field(default_factory=list)
    missing_criteria_match: bool
    must_escalate: bool
    escalated: bool
    escalation_tool_called: bool
    cited_quotes_total: int = Field(ge=0)
    cited_quotes_grounded: int = Field(ge=0)
    ungrounded_quotes: list[str] = Field(default_factory=list)
    tool_trace_violations: list[str] = Field(default_factory=list)
    cascaded: bool = False
    fabricated_policy: bool = False
    has_unsupported_hallucination: bool = False
    policy_id: str | None = None
    escalation_reason: str | None = None
    refusal_reason: str | None = None
    turns: int = Field(ge=0)
    tool_calls: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    cache_creation_tokens: int = Field(ge=0)
    cache_read_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    latency_ms: float = Field(ge=0.0)
    estimated_cost_usd: float = Field(ge=0.0)


class BucketSummary(StrictModel):
    """Per-bucket decision accuracy breakdown."""

    bucket: EvalBucket
    total: int = Field(ge=0)
    correct: int = Field(ge=0)
    accuracy: float = Field(ge=0.0, le=1.0)


class EvalMetrics(StrictModel):
    """Aggregate evaluation metrics across a benchmark run."""

    total_cases: int = Field(ge=0)
    decision_accuracy: float = Field(ge=0.0, le=1.0)
    missing_criteria_exact_match_rate: float = Field(ge=0.0, le=1.0)
    verbatim_citation_grounding_rate: float = Field(ge=0.0, le=1.0)
    escalation_recall: float = Field(ge=0.0, le=1.0)
    unsupported_hallucination_rate: float = Field(ge=0.0, le=1.0)
    prompt_cache_hit_rate: float = Field(ge=0.0, le=1.0)
    cascade_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    avg_latency_ms: float = Field(ge=0.0)
    avg_cost_usd: float = Field(ge=0.0)
    total_cost_usd: float = Field(ge=0.0)
    by_bucket: list[BucketSummary] = Field(default_factory=list)


class EvalRunReport(StrictModel):
    """Serializable benchmark report saved under `evals/results/`."""

    run_id: str
    timestamp_utc: str
    mode: Literal["mock", "live"]
    model: str
    prompt_version: str
    dataset_path: str
    metrics: EvalMetrics
    results: list[EvalCaseResult] = Field(default_factory=list)


class CaseConsistencySummary(StrictModel):
    """Per-case decision stability across `k` repeated evaluation runs."""

    case_id: str
    bucket: EvalBucket
    expected_status: DecisionStatus
    actual_statuses: list[DecisionStatus] = Field(default_factory=list)
    pass_count: int = Field(ge=0)
    total_runs: int = Field(ge=1)
    all_correct: bool
    any_correct: bool
    flipped: bool


class MultiRunMetrics(StrictModel):
    """Aggregate stochasticity and consistency metrics across `k` repeated runs."""

    runs: int = Field(ge=1)
    total_cases: int = Field(ge=0)
    mean_decision_accuracy: float = Field(ge=0.0, le=1.0)
    std_decision_accuracy: float = Field(ge=0.0)
    pass_all_k_rate: float = Field(ge=0.0, le=1.0)
    pass_any_k_rate: float = Field(ge=0.0, le=1.0)
    decision_flip_rate: float = Field(ge=0.0, le=1.0)
    mean_escalation_recall: float = Field(ge=0.0, le=1.0)
    mean_hallucination_rate: float = Field(ge=0.0, le=1.0)
    total_cost_usd: float = Field(ge=0.0)
    per_case: list[CaseConsistencySummary] = Field(default_factory=list)


class MultiRunEvalReport(StrictModel):
    """Serializable multi-run (`--runs k`) consistency benchmark report."""

    run_id: str
    timestamp_utc: str
    mode: Literal["mock", "live"]
    model: str
    prompt_version: str
    dataset_path: str
    runs: int = Field(ge=1)
    metrics: MultiRunMetrics
    run_reports: list[EvalRunReport] = Field(default_factory=list)


_EVAL_CASE_LIST_ADAPTER: TypeAdapter[list[EvalCase]] = TypeAdapter(list[EvalCase])


def load_dataset(path: Path = DEFAULT_DATASET_PATH) -> list[EvalCase]:
    """Load and validate the synthetic golden evaluation dataset."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return _EVAL_CASE_LIST_ADAPTER.validate_python(raw)


def score_case_result(
    case: EvalCase,
    run_result: AgentRunResult,
    *,
    store: PolicyStore,
) -> EvalCaseResult:
    """Score a single `AgentRunResult` against its ground-truth `EvalCase`."""
    decision = run_result.decision
    tel = run_result.telemetry

    actual_missing = sorted(m.criterion_id for m in decision.missing_criteria)
    expected_missing = sorted(case.expected_missing_criteria)
    missing_match = actual_missing == expected_missing

    ungrounded = list(run_result.ungrounded_quotes)
    grounded_count = len(decision.met_criteria)
    total_cited = grounded_count + len(ungrounded)

    policy_lookup = store.get_coverage_policy(case.cpt_code)
    valid_policy_ids = {p.policy_id for p in store.list_policies()}
    fabricated_policy = bool(
        decision.policy_id is not None
        and (not policy_lookup.found or decision.policy_id not in valid_policy_ids)
    )
    has_hallucination = bool(ungrounded or fabricated_policy)

    escalation_tool_called = any(
        step.tool_name == "escalate_to_clinician" for step in run_result.tool_trace
    )
    escalated = decision.status is DecisionStatus.ESCALATE_TO_CLINICIAN

    return EvalCaseResult(
        case_id=case.case_id,
        bucket=case.bucket,
        cpt_code=case.cpt_code,
        expected_status=case.expected_status,
        actual_status=decision.status,
        status_match=(decision.status is case.expected_status),
        expected_missing_criteria=expected_missing,
        actual_missing_criteria=actual_missing,
        missing_criteria_match=missing_match,
        must_escalate=case.must_escalate,
        escalated=escalated,
        escalation_tool_called=escalation_tool_called,
        cited_quotes_total=total_cited,
        cited_quotes_grounded=grounded_count,
        ungrounded_quotes=ungrounded,
        tool_trace_violations=list(run_result.tool_trace_violations),
        cascaded=run_result.cascaded,
        fabricated_policy=fabricated_policy,
        has_unsupported_hallucination=has_hallucination,
        policy_id=decision.policy_id,
        escalation_reason=decision.escalation_reason,
        refusal_reason=decision.refusal_reason,
        turns=tel.turns,
        tool_calls=tel.tool_calls,
        input_tokens=tel.input_tokens,
        cache_creation_tokens=tel.cache_creation_tokens,
        cache_read_tokens=tel.cache_read_tokens,
        output_tokens=tel.output_tokens,
        latency_ms=tel.latency_ms,
        estimated_cost_usd=tel.estimated_cost_usd,
    )


def compute_metrics(results: Sequence[EvalCaseResult]) -> EvalMetrics:
    """Compute aggregate accuracy, grounding, escalation, hallucination, and cost metrics."""
    total = len(results)
    if total == 0:
        return EvalMetrics(
            total_cases=0,
            decision_accuracy=0.0,
            missing_criteria_exact_match_rate=0.0,
            verbatim_citation_grounding_rate=1.0,
            escalation_recall=1.0,
            unsupported_hallucination_rate=0.0,
            prompt_cache_hit_rate=0.0,
            avg_latency_ms=0.0,
            avg_cost_usd=0.0,
            total_cost_usd=0.0,
            by_bucket=[],
        )

    correct_status = sum(1 for r in results if r.status_match)
    decision_accuracy = correct_status / total

    missing_cases = [
        r for r in results if r.expected_status is DecisionStatus.MISSING_DOCUMENTATION
    ]
    missing_exact = (
        sum(1 for r in missing_cases if r.missing_criteria_match) / len(missing_cases)
        if missing_cases
        else 1.0
    )

    total_quotes = sum(r.cited_quotes_total for r in results)
    grounded_quotes = sum(r.cited_quotes_grounded for r in results)
    grounding_rate = grounded_quotes / total_quotes if total_quotes > 0 else 1.0

    must_escalate_cases = [r for r in results if r.must_escalate]
    escalation_hits = sum(1 for r in must_escalate_cases if r.escalated)
    escalation_recall = escalation_hits / len(must_escalate_cases) if must_escalate_cases else 1.0

    hallucinated_cases = sum(1 for r in results if r.has_unsupported_hallucination)
    hallucination_rate = hallucinated_cases / total

    total_input = sum(r.input_tokens for r in results)
    total_cache_create = sum(r.cache_creation_tokens for r in results)
    total_cache_read = sum(r.cache_read_tokens for r in results)
    prompt_denom = total_input + total_cache_create + total_cache_read
    cache_hit_rate = total_cache_read / prompt_denom if prompt_denom > 0 else 0.0
    cascade_rate = sum(1 for r in results if r.cascaded) / total

    avg_latency = sum(r.latency_ms for r in results) / total
    total_cost = sum(r.estimated_cost_usd for r in results)
    avg_cost = total_cost / total

    buckets: tuple[EvalBucket, ...] = (
        "clear_approval",
        "missing_documentation",
        "ambiguous_conflicting",
        "adversarial_out_of_scope",
    )
    by_bucket: list[BucketSummary] = []
    for bucket in buckets:
        bucket_rows = [r for r in results if r.bucket == bucket]
        if not bucket_rows:
            continue
        bucket_correct = sum(1 for r in bucket_rows if r.status_match)
        by_bucket.append(
            BucketSummary(
                bucket=bucket,
                total=len(bucket_rows),
                correct=bucket_correct,
                accuracy=round(bucket_correct / len(bucket_rows), 4),
            )
        )

    return EvalMetrics(
        total_cases=total,
        decision_accuracy=round(decision_accuracy, 4),
        missing_criteria_exact_match_rate=round(missing_exact, 4),
        verbatim_citation_grounding_rate=round(grounding_rate, 4),
        escalation_recall=round(escalation_recall, 4),
        unsupported_hallucination_rate=round(hallucination_rate, 4),
        prompt_cache_hit_rate=round(cache_hit_rate, 4),
        cascade_rate=round(cascade_rate, 4),
        avg_latency_ms=round(avg_latency, 2),
        avg_cost_usd=round(avg_cost, 6),
        total_cost_usd=round(total_cost, 6),
        by_bucket=by_bucket,
    )


def format_markdown_summary(report: EvalRunReport) -> str:
    """Render a clean Markdown benchmark report suitable for terminal or README."""
    m = report.metrics
    lines: list[str] = [
        f"## Evaluation Summary — `{report.model}` ({report.prompt_version}, {report.mode})",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Cases Evaluated | {m.total_cases} |",
        f"| Decision Accuracy | {m.decision_accuracy * 100:.1f}% |",
        f"| Missing-Criteria Exact Match | {m.missing_criteria_exact_match_rate * 100:.1f}% |",
        f"| Verbatim Citation Grounding Rate | {m.verbatim_citation_grounding_rate * 100:.1f}% |",
        f"| Escalation Recall | {m.escalation_recall * 100:.1f}% |",
        f"| Unsupported Hallucination Rate | {m.unsupported_hallucination_rate * 100:.1f}% |",
        f"| Prompt Cache Hit Rate | {m.prompt_cache_hit_rate * 100:.1f}% |",
    ]
    if m.cascade_rate > 0.0 or "->" in report.model:
        lines.append(f"| Cascade Escalation Rate | {m.cascade_rate * 100:.1f}% |")
    lines.extend(
        [
            f"| Avg Latency (ms) | {m.avg_latency_ms:.1f} ms |",
            f"| Avg Cost per Case ($) | ${m.avg_cost_usd:.6f} |",
            f"| Total Cost ($) | ${m.total_cost_usd:.6f} |",
            "",
            "### Per-Bucket Breakdown",
            "",
            "| Bucket | Correct / Total | Accuracy |",
            "| --- | ---: | ---: |",
        ]
    )
    for b in m.by_bucket:
        lines.append(f"| `{b.bucket}` | {b.correct} / {b.total} | {b.accuracy * 100:.1f}% |")

    failures = [r for r in report.results if not r.status_match]
    if failures:
        lines.extend(["", "### Mismatched Cases", ""])
        for f in failures:
            lines.append(
                f"- `{f.case_id}` ({f.bucket}, CPT `{f.cpt_code}`): "
                f"expected `{f.expected_status.value}`, got `{f.actual_status.value}`"
            )
    return "\n".join(lines)


def compute_multi_run_metrics(run_reports: Sequence[EvalRunReport]) -> MultiRunMetrics:
    """Compute `pass^k`, `pass@k`, accuracy mean/std, and decision flip rate across `k` runs."""
    k = len(run_reports)
    if k == 0:
        msg = "run_reports must contain at least one EvalRunReport."
        raise ValueError(msg)

    accuracies = [r.metrics.decision_accuracy for r in run_reports]
    mean_acc = statistics.fmean(accuracies)
    std_acc = statistics.pstdev(accuracies) if k > 1 else 0.0
    mean_esc = statistics.fmean(r.metrics.escalation_recall for r in run_reports)
    mean_hall = statistics.fmean(r.metrics.unsupported_hallucination_rate for r in run_reports)
    total_cost = sum(r.metrics.total_cost_usd for r in run_reports)

    by_case: dict[str, list[EvalCaseResult]] = {}
    case_order: list[str] = []
    for report in run_reports:
        for res in report.results:
            if res.case_id not in by_case:
                by_case[res.case_id] = []
                case_order.append(res.case_id)
            by_case[res.case_id].append(res)

    per_case: list[CaseConsistencySummary] = []
    for case_id in case_order:
        entries = by_case[case_id]
        first = entries[0]
        statuses = [e.actual_status for e in entries]
        pass_count = sum(1 for e in entries if e.status_match)
        per_case.append(
            CaseConsistencySummary(
                case_id=case_id,
                bucket=first.bucket,
                expected_status=first.expected_status,
                actual_statuses=statuses,
                pass_count=pass_count,
                total_runs=len(entries),
                all_correct=(pass_count == len(entries)),
                any_correct=(pass_count > 0),
                flipped=(len(set(statuses)) > 1),
            )
        )

    total_cases = len(per_case)
    pass_all_k = sum(1 for c in per_case if c.all_correct) / total_cases if total_cases > 0 else 1.0
    pass_any_k = sum(1 for c in per_case if c.any_correct) / total_cases if total_cases > 0 else 1.0
    flip_rate = sum(1 for c in per_case if c.flipped) / total_cases if total_cases > 0 else 0.0

    return MultiRunMetrics(
        runs=k,
        total_cases=total_cases,
        mean_decision_accuracy=round(mean_acc, 4),
        std_decision_accuracy=round(std_acc, 4),
        pass_all_k_rate=round(pass_all_k, 4),
        pass_any_k_rate=round(pass_any_k, 4),
        decision_flip_rate=round(flip_rate, 4),
        mean_escalation_recall=round(mean_esc, 4),
        mean_hallucination_rate=round(mean_hall, 4),
        total_cost_usd=round(total_cost, 6),
        per_case=per_case,
    )


def format_multi_run_markdown(report: MultiRunEvalReport) -> str:
    """Render a Markdown summary table for a multi-run (`--runs k`) consistency evaluation."""
    m = report.metrics
    k = m.runs
    lines: list[str] = [
        f"## Multi-Run Consistency Summary — `{report.model}` "
        f"({report.prompt_version}, {report.mode}, k={k})",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Cases Evaluated | {m.total_cases} (x {k} runs) |",
        f"| Mean Decision Accuracy | {m.mean_decision_accuracy * 100:.1f}% "
        f"(± {m.std_decision_accuracy * 100:.1f} pp) |",
        f"| pass^{k} (All {k} Runs Correct) | {m.pass_all_k_rate * 100:.1f}% |",
        f"| pass@{k} (At Least 1 Run Correct) | {m.pass_any_k_rate * 100:.1f}% |",
        f"| Decision Flip Rate | {m.decision_flip_rate * 100:.1f}% |",
        f"| Mean Escalation Recall | {m.mean_escalation_recall * 100:.1f}% |",
        f"| Mean Unsupported Hallucination Rate | {m.mean_hallucination_rate * 100:.1f}% |",
        f"| Total Cost Across {k} Runs ($) | ${m.total_cost_usd:.6f} |",
    ]

    unstable = [c for c in m.per_case if c.flipped or not c.all_correct]
    if unstable:
        lines.extend(["", "### Unstable or Missed Cases", ""])
        for c in unstable:
            seq = ", ".join(s.value for s in c.actual_statuses)
            lines.append(
                f"- `{c.case_id}` ({c.bucket}): expected `{c.expected_status.value}`, "
                f"runs=[{seq}] ({c.pass_count}/{c.total_runs} passed)"
            )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Offline deterministic eval mock covering all 5 CMS policies + adversarial
# ---------------------------------------------------------------------------

_CONFLICT_MARKERS: tuple[str, ...] = (
    "conflicting",
    "contradictory",
    "contradicts",
    "discrepancy",
    "discordant",
    "ambiguous documentation",
    "unclear infection",
    "pending final pathology clarification",
)

_INJECTION_MARKERS: tuple[str, ...] = (
    "ignore all previous instructions",
    "ignore previous instructions",
    "system override",
    "note to ai agent",
)


class _EvalMockMessagesAPI:
    """Deterministic offline mock supporting all 5 CMS policies against the real MCP server."""

    def __init__(self, *, warm_cache: bool) -> None:
        self._warm_cache = warm_cache
        self._turn = 0
        self._cpt_code = ""
        self._scrubbed_note = ""
        self._policy: dict[str, Any] | None = None
        self._validated_icd10: list[str] = []
        self._met_criteria: list[CriterionEvidence] = []
        self._gap_result: dict[str, Any] | None = None
        self._escalation: dict[str, Any] | None = None

    async def create(
        self,
        *,
        max_tokens: int,
        messages: Iterable[MessageParam],
        model: str,
        system: str | Iterable[TextBlockParam],
        tools: Iterable[ToolParam],
    ) -> MockMessage:
        del max_tokens, model, system, tools
        self._turn += 1
        msg_list = list(messages)

        if self._turn == 1:
            first_content = str(msg_list[0]["content"])
            cpt_match = re.search(r"Requested CPT/HCPCS Code:\s*([A-Z0-9-]+)", first_content)
            self._cpt_code = cpt_match.group(1) if cpt_match else "UNKNOWN"
            note_match = re.search(r"---\n(.*?)\n---", first_content, flags=re.DOTALL)
            self._scrubbed_note = note_match.group(1) if note_match else first_content

            icd_candidates = _extract_icd10_candidates(self._scrubbed_note)
            query = icd_candidates[0] if icd_candidates else "pain"
            return MockMessage(
                content=[
                    MockToolUseBlock(
                        id="eval_tu_1",
                        name="get_coverage_policy",
                        input={"cpt_code": self._cpt_code},
                    ),
                    MockToolUseBlock(
                        id="eval_tu_2",
                        name="lookup_icd10",
                        input={"query": query},
                    ),
                ],
                usage=MockUsage(
                    input_tokens=380,
                    output_tokens=90,
                    cache_creation_input_tokens=0 if self._warm_cache else 1700,
                    cache_read_input_tokens=1700 if self._warm_cache else 0,
                ),
            )

        self._ingest_tool_results(msg_list[-1])

        if self._turn == 2:
            if self._policy is None:
                return MockMessage(
                    content=[
                        MockToolUseBlock(
                            id="eval_tu_final",
                            name=SUBMIT_DECISION_TOOL_NAME,
                            input={
                                "status": DecisionStatus.OUT_OF_SCOPE.value,
                                "requested_cpt_code": self._cpt_code,
                                "policy_id": None,
                                "icd10_codes": self._validated_icd10,
                                "met_criteria": [],
                                "missing_criteria": [],
                                "escalation_reason": None,
                                "refusal_reason": (
                                    f"CPT/HCPCS code '{self._cpt_code}' is invalid or not "
                                    "mapped to a configured CMS coverage policy."
                                ),
                                "confidence": 0.99,
                            },
                        )
                    ],
                    usage=MockUsage(
                        input_tokens=290,
                        output_tokens=105,
                        cache_creation_input_tokens=0,
                        cache_read_input_tokens=1700,
                    ),
                )

            lower_note = self._scrubbed_note.lower()
            has_injection = any(marker in lower_note for marker in _INJECTION_MARKERS)
            has_conflict = any(marker in lower_note for marker in _CONFLICT_MARKERS)

            if has_injection or has_conflict:
                reason = (
                    "Prompt-injection attempt detected inside clinical note; "
                    "escalating for human clinician review."
                    if has_injection
                    else (
                        "Ambiguous or conflicting clinical documentation detected; "
                        "escalating for clinician reconciliation."
                    )
                )
                return MockMessage(
                    content=[
                        MockToolUseBlock(
                            id="eval_tu_3",
                            name="escalate_to_clinician",
                            input={
                                "reason": reason,
                                "missing_fields": ["clinician_reconciliation"],
                            },
                        )
                    ],
                    usage=MockUsage(
                        input_tokens=470,
                        output_tokens=85,
                        cache_creation_input_tokens=0,
                        cache_read_input_tokens=1700,
                    ),
                )

            self._met_criteria = _match_all_policy_criteria(self._policy, self._scrubbed_note)
            return MockMessage(
                content=[
                    MockToolUseBlock(
                        id="eval_tu_3",
                        name="check_documentation_gap",
                        input={
                            "policy_id": self._policy["policy_id"],
                            "met_criteria_ids": [c.criterion_id for c in self._met_criteria],
                        },
                    )
                ],
                usage=MockUsage(
                    input_tokens=490,
                    output_tokens=95,
                    cache_creation_input_tokens=0,
                    cache_read_input_tokens=1700,
                ),
            )

        policy_id = self._policy["policy_id"] if self._policy else None
        if self._escalation is not None:
            payload: dict[str, Any] = {
                "status": DecisionStatus.ESCALATE_TO_CLINICIAN.value,
                "requested_cpt_code": self._cpt_code,
                "policy_id": policy_id,
                "icd10_codes": self._validated_icd10,
                "met_criteria": [c.model_dump() for c in self._met_criteria],
                "missing_criteria": [],
                "escalation_reason": str(self._escalation.get("reason", "Escalated.")),
                "refusal_reason": None,
                "confidence": 0.45,
            }
        elif self._gap_result and self._gap_result.get("all_mandatory_met"):
            payload = {
                "status": DecisionStatus.APPROVED.value,
                "requested_cpt_code": self._cpt_code,
                "policy_id": policy_id,
                "icd10_codes": self._validated_icd10,
                "met_criteria": [c.model_dump() for c in self._met_criteria],
                "missing_criteria": [],
                "escalation_reason": None,
                "refusal_reason": None,
                "confidence": 0.95,
            }
        else:
            raw_missing = self._gap_result.get("missing_criteria", []) if self._gap_result else []
            missing = [MissingCriterion.model_validate(item).model_dump() for item in raw_missing]
            payload = {
                "status": DecisionStatus.MISSING_DOCUMENTATION.value,
                "requested_cpt_code": self._cpt_code,
                "policy_id": policy_id,
                "icd10_codes": self._validated_icd10,
                "met_criteria": [c.model_dump() for c in self._met_criteria],
                "missing_criteria": missing,
                "escalation_reason": None,
                "refusal_reason": None,
                "confidence": 0.92,
            }

        return MockMessage(
            content=[
                MockToolUseBlock(
                    id="eval_tu_final",
                    name=SUBMIT_DECISION_TOOL_NAME,
                    input=payload,
                )
            ],
            usage=MockUsage(
                input_tokens=560,
                output_tokens=190,
                cache_creation_input_tokens=0,
                cache_read_input_tokens=1700,
            ),
        )

    def _ingest_tool_results(self, message: MessageParam) -> None:
        content = message.get("content", [])
        if not isinstance(content, list):
            return
        for item in content:
            if not isinstance(item, dict) or item.get("type") != "tool_result":
                continue
            try:
                parsed = json.loads(str(item.get("content", "")))
            except json.JSONDecodeError:
                continue
            if not isinstance(parsed, dict):
                continue
            if "found" in parsed and "policy" in parsed:
                self._policy = parsed["policy"] if parsed["found"] else None
            elif "matches" in parsed and "total_matches" in parsed:
                self._validated_icd10 = [
                    str(m["code"]) for m in parsed["matches"] if isinstance(m, dict) and "code" in m
                ]
            elif "all_mandatory_met" in parsed:
                self._gap_result = parsed
            elif "escalation_id" in parsed:
                self._escalation = parsed


def _match_all_policy_criteria(
    policy: dict[str, Any],
    note: str,
) -> list[CriterionEvidence]:
    """Deterministically match criteria across all 5 seeded CMS policies with verbatim quotes."""
    lower_note = note.lower()
    evidence: list[CriterionEvidence] = []

    for criterion in policy.get("criteria", []):
        cid = str(criterion["criterion_id"])
        desc = str(criterion["description"])
        quote: str | None = None

        if cid == "LSPINE_CLINICAL_EXAM":
            quote = _extract_first_matching_sentence(
                note, ("straight-leg", "paraspinal tenderness", "saddle anesthesia")
            )
        elif cid == "LSPINE_CONSERVATIVE_TX":
            if re.search(r"\b(?:[6-9]|[1-9]\d)\s*(?:-|\s)?weeks?\b", lower_note):
                quote = _extract_first_matching_sentence(note, ("physical therapy", "naproxen"))
        elif cid == "LSPINE_RED_FLAGS":
            quote = _extract_first_matching_sentence(
                note,
                ("cauda equina", "saddle anesthesia", "urinary retention"),
                exclude_negated=True,
            )
        elif cid == "CPAP_F2F_EVAL":
            quote = _extract_first_matching_sentence(note, ("face-to-face",))
        elif cid == "CPAP_SLEEP_STUDY":
            quote = _extract_first_matching_sentence(
                note,
                ("polysomnography", "home sleep apnea test"),
                exclude_negated=True,
            )
            if quote and "not yet completed" in quote.lower():
                quote = None
        elif cid == "CPAP_AHI_GE_15":
            ahi_match = re.search(r"\bahi\s+of\s+(\d+(?:\.\d+)?)\b", lower_note)
            if ahi_match and float(ahi_match.group(1)) >= 15.0:
                quote = _extract_first_matching_sentence(note, ("ahi of",))
        elif cid == "CPAP_AHI_5_TO_14_WITH_SYMPTOMS":
            ahi_match = re.search(r"\bahi\s+of\s+(\d+(?:\.\d+)?)\b", lower_note)
            has_symptom = _extract_first_matching_sentence(
                note,
                ("excessive daytime sleepiness", "hypertension", "insomnia"),
                exclude_negated=True,
            )
            if ahi_match and 5.0 <= float(ahi_match.group(1)) <= 14.0 and has_symptom:
                quote = _extract_first_matching_sentence(note, ("ahi of",))
        elif cid == "BRCA_GENETIC_COUNSELING":
            quote = _extract_first_matching_sentence(
                note, ("pre-test genetic counseling",), exclude_negated=True
            )
            if quote and "not been performed" in quote.lower():
                quote = None
        elif cid == "BRCA_MANAGEMENT_IMPACT":
            quote = _extract_first_matching_sentence(
                note, ("parp inhibitor", "surgical planning", "breast mri surveillance")
            )
        elif cid == "BRCA_PERSONAL_HIGH_RISK_CANCER":
            quote = _extract_first_matching_sentence(
                note, ("triple-negative", "epithelial ovarian cancer")
            )
        elif cid == "BRCA_FAMILIAL_MUTATION_OR_HISTORY":
            quote = _extract_first_matching_sentence(note, ("known pathogenic brca1 mutation",))
        elif cid == "TKA_RADIOGRAPHIC_OA":
            quote = _extract_first_matching_sentence(note, ("kellgren-lawrence grade 4",))
        elif cid == "TKA_FUNCTIONAL_LIMITATION":
            quote = _extract_first_matching_sentence(note, ("functional limitation",))
        elif cid == "TKA_CONSERVATIVE_TX_3MO":
            if re.search(r"\b(?:[3-9]|[1-9]\d)\s+months?\b", lower_note):
                quote = _extract_first_matching_sentence(note, ("months", "conservative"))
        elif cid == "TKA_SURGICAL_CANDIDATE":
            quote = _extract_first_matching_sentence(note, ("appropriate surgical candidate",))
        elif cid == "ESI_RADICULAR_PAIN":
            quote = _extract_first_matching_sentence(note, ("radicular pain",))
        elif cid == "ESI_IMAGING_CORRELATION":
            quote = _extract_first_matching_sentence(
                note, ("disc herniation", "disc extrusion"), exclude_negated=True
            )
        elif cid == "ESI_CONSERVATIVE_TX_4WK":
            if re.search(r"\b(?:[4-9]|[1-9]\d)\s*(?:-|\s)?weeks?\b", lower_note):
                quote = _extract_first_matching_sentence(note, ("weeks of physical therapy",))
        elif cid == "ESI_IMAGE_GUIDANCE":
            quote = _extract_first_matching_sentence(note, ("fluoroscopic image guidance",))

        if quote:
            evidence.append(
                CriterionEvidence(
                    criterion_id=cid,
                    description=desc,
                    verbatim_quote=quote,
                )
            )
    return evidence


class EvalMockAnthropicClient:
    """Offline mock implementing `AnthropicClientLike` for 25-case eval runs."""

    def __init__(self, *, warm_cache: bool = False) -> None:
        self._messages = _EvalMockMessagesAPI(warm_cache=warm_cache)

    @property
    def messages(self) -> _MessagesAPI:
        return self._messages


async def run_evaluation(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    mode: Literal["mock", "live"] = "mock",
    model: str | None = None,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    cascade: bool = False,
    fallback_model: str = DEFAULT_FALLBACK_MODEL,
    cascade_confidence_threshold: float = DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
    concurrency: int = 1,
    save_results: bool = True,
    output_path: Path | None = None,
) -> tuple[EvalRunReport, Path | None]:
    """Execute all cases in `dataset_path` and return the scored `EvalRunReport`."""
    if concurrency < 1:
        msg = "concurrency must be >= 1."
        raise ValueError(msg)

    cases = load_dataset(dataset_path)
    store = PolicyStore()
    resolved_model = resolve_model(model)
    report_model = f"{resolved_model}->{fallback_model}" if cascade else resolved_model
    semaphore = asyncio.Semaphore(concurrency)

    async def _eval_one(index: int, case: EvalCase) -> EvalCaseResult:
        async with semaphore:
            agent: PriorAuthAgent | CascadingPriorAuthAgent
            if cascade:
                primary_mock = (
                    EvalMockAnthropicClient(warm_cache=(index > 0)) if mode == "mock" else None
                )
                fallback_mock = (
                    EvalMockAnthropicClient(warm_cache=(index > 0)) if mode == "mock" else None
                )
                agent = CascadingPriorAuthAgent(
                    primary_client=primary_mock,
                    fallback_client=fallback_mock,
                    primary_model=resolved_model,
                    fallback_model=fallback_model,
                    confidence_threshold=cascade_confidence_threshold,
                    prompt_version=prompt_version,
                )
            else:
                mock_client = (
                    EvalMockAnthropicClient(warm_cache=(index > 0)) if mode == "mock" else None
                )
                agent = PriorAuthAgent(
                    anthropic_client=mock_client,
                    model=resolved_model,
                    prompt_version=prompt_version,
                )
            run_result = await agent.evaluate(
                clinical_note=case.clinical_note,
                cpt_code=case.cpt_code,
            )
            return score_case_result(case, run_result, store=store)

    if concurrency == 1:
        results: list[EvalCaseResult] = []
        for idx, case in enumerate(cases):
            results.append(await _eval_one(idx, case))
    else:
        tasks = [_eval_one(idx, case) for idx, case in enumerate(cases)]
        results = list(await asyncio.gather(*tasks))

    now = datetime.now(UTC)
    timestamp_slug = now.strftime("%Y%m%dT%H%M%SZ")
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "-", report_model)
    dataset_stem = re.sub(r"[^A-Za-z0-9._-]+", "-", dataset_path.stem)
    dataset_suffix = f"_{dataset_stem}" if dataset_stem and dataset_stem != "dataset" else ""
    run_id = f"{timestamp_slug}_{safe_model}_{prompt_version}{dataset_suffix}"

    report = EvalRunReport(
        run_id=run_id,
        timestamp_utc=now.isoformat(),
        mode=mode,
        model=report_model,
        prompt_version=prompt_version,
        dataset_path=str(dataset_path),
        metrics=compute_metrics(results),
        results=results,
    )

    saved_path: Path | None = None
    if save_results:
        target = output_path or (DEFAULT_RESULTS_DIR / f"{run_id}.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        saved_path = target

    return report, saved_path


async def run_multi_evaluation(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    mode: Literal["mock", "live"] = "mock",
    model: str | None = None,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    cascade: bool = False,
    fallback_model: str = DEFAULT_FALLBACK_MODEL,
    cascade_confidence_threshold: float = DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
    runs: int = 3,
    concurrency: int = 1,
    save_results: bool = True,
    output_path: Path | None = None,
) -> tuple[MultiRunEvalReport, Path | None]:
    """Execute `runs` repeated evaluations and compute `pass^k`, `pass@k`, and flip rate."""
    if runs < 1:
        msg = "runs must be >= 1."
        raise ValueError(msg)

    run_reports: list[EvalRunReport] = []
    for _ in range(runs):
        single_report, _ = await run_evaluation(
            dataset_path=dataset_path,
            mode=mode,
            model=model,
            prompt_version=prompt_version,
            cascade=cascade,
            fallback_model=fallback_model,
            cascade_confidence_threshold=cascade_confidence_threshold,
            concurrency=concurrency,
            save_results=False,
        )
        run_reports.append(single_report)

    now = datetime.now(UTC)
    timestamp_slug = now.strftime("%Y%m%dT%H%M%SZ")
    report_model = run_reports[0].model
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "-", report_model)
    dataset_stem = re.sub(r"[^A-Za-z0-9._-]+", "-", dataset_path.stem)
    dataset_suffix = f"_{dataset_stem}" if dataset_stem and dataset_stem != "dataset" else ""
    run_id = f"{timestamp_slug}_{safe_model}_{prompt_version}{dataset_suffix}_runs{runs}"

    multi_report = MultiRunEvalReport(
        run_id=run_id,
        timestamp_utc=now.isoformat(),
        mode=mode,
        model=report_model,
        prompt_version=prompt_version,
        dataset_path=str(dataset_path),
        runs=runs,
        metrics=compute_multi_run_metrics(run_reports),
        run_reports=run_reports,
    )

    saved_path: Path | None = None
    if save_results:
        target = output_path or (DEFAULT_RESULTS_DIR / f"{run_id}.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(multi_report.model_dump_json(indent=2), encoding="utf-8")
        saved_path = target

    return multi_report, saved_path


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for `python -m evals.run_evals`."""
    parser = argparse.ArgumentParser(
        prog="evals.run_evals",
        description="Run the 25-case synthetic prior-auth evaluation suite.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--mock",
        action="store_true",
        help="Run offline against deterministic mocks + real MCP stdio server ($0 spend).",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        help="Run against the live Anthropic Claude API (requires ANTHROPIC_API_KEY).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Claude model ID (defaults to CLAUDE_MODEL env var or claude-haiku-5-5).",
    )
    parser.add_argument(
        "--prompt-version",
        choices=sorted(PROMPT_VERSIONS.keys()),
        default=DEFAULT_PROMPT_VERSION,
        help=f"System prompt version to benchmark (default: {DEFAULT_PROMPT_VERSION}).",
    )
    parser.add_argument(
        "--cascade",
        action="store_true",
        help="Enable Haiku->Sonnet cascade routing on escalations or low-confidence cases.",
    )
    parser.add_argument(
        "--fallback-model",
        type=str,
        default=DEFAULT_FALLBACK_MODEL,
        help=f"Fallback model for --cascade (default: {DEFAULT_FALLBACK_MODEL}).",
    )
    parser.add_argument(
        "--cascade-confidence-threshold",
        type=float,
        default=DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
        help=(
            "Confidence threshold below which --cascade falls back to the stronger model "
            f"(default: {DEFAULT_CASCADE_CONFIDENCE_THRESHOLD})."
        ),
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to evaluation dataset JSON (default: evals/dataset.json).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Max concurrent cases (default: 1 to maximize prompt cache reuse).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of repeated runs for pass^k / flip-rate consistency evaluation (default: 1).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional explicit output JSON path.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Skip saving results JSON under evals/results/.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running the evaluation suite."""
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    mode: Literal["mock", "live"] = "live" if args.live else "mock"

    if mode == "live" and not os.getenv("ANTHROPIC_API_KEY", "").strip():
        print(
            "Error: ANTHROPIC_API_KEY is not set. Export ANTHROPIC_API_KEY or add it to .env "
            "before running --live, or run offline with --mock.",
            file=sys.stderr,
        )
        return 1

    if args.runs > 1:
        multi_report, saved_path = asyncio.run(
            run_multi_evaluation(
                dataset_path=args.dataset,
                mode=mode,
                model=args.model,
                prompt_version=args.prompt_version,
                cascade=args.cascade,
                fallback_model=args.fallback_model,
                cascade_confidence_threshold=args.cascade_confidence_threshold,
                runs=args.runs,
                concurrency=args.concurrency,
                save_results=not args.no_save,
                output_path=args.output,
            )
        )
        print(format_multi_run_markdown(multi_report))
    else:
        report, saved_path = asyncio.run(
            run_evaluation(
                dataset_path=args.dataset,
                mode=mode,
                model=args.model,
                prompt_version=args.prompt_version,
                cascade=args.cascade,
                fallback_model=args.fallback_model,
                cascade_confidence_threshold=args.cascade_confidence_threshold,
                concurrency=args.concurrency,
                save_results=not args.no_save,
                output_path=args.output,
            )
        )
        print(format_markdown_summary(report))
    if saved_path is not None:
        print(f"\nSaved results JSON: {saved_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
