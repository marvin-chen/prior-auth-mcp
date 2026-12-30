"""Pytest evaluation suite verifying the 25-case dataset, scoring metrics, and mock runner."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from agent.schemas import DecisionStatus
from evals.compare_runs import format_comparison_markdown, load_report
from evals.run_evals import (
    DEFAULT_DATASET_PATH,
    EvalCaseResult,
    EvalRunReport,
    MultiRunEvalReport,
    compute_metrics,
    compute_multi_run_metrics,
    format_markdown_summary,
    format_multi_run_markdown,
    load_dataset,
    run_evaluation,
    run_multi_evaluation,
)
from evals.run_evals import main as run_evals_main
from mcp_server.store import PolicyStore


def test_dataset_has_25_cases_and_valid_buckets_and_criteria() -> None:
    cases = load_dataset(DEFAULT_DATASET_PATH)
    assert len(cases) == 25
    assert len({case.case_id for case in cases}) == 25

    bucket_counts = Counter(case.bucket for case in cases)
    assert bucket_counts == {
        "clear_approval": 8,
        "missing_documentation": 7,
        "ambiguous_conflicting": 5,
        "adversarial_out_of_scope": 5,
    }

    store = PolicyStore()
    for case in cases:
        if case.expected_missing_criteria:
            lookup = store.get_coverage_policy(case.cpt_code)
            assert lookup.found is True
            assert lookup.policy is not None
            valid_ids = set(lookup.policy.criteria_by_id().keys())
            assert set(case.expected_missing_criteria).issubset(valid_ids)


async def test_mock_eval_suite_runs_all_25_cases_offline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    output_file = tmp_path / "mock_run.json"

    report, saved = await run_evaluation(
        dataset_path=DEFAULT_DATASET_PATH,
        mode="mock",
        model="claude-haiku-5-5",
        prompt_version="v2",
        concurrency=1,
        save_results=True,
        output_path=output_file,
    )

    assert saved == output_file
    assert output_file.is_file()
    reloaded = load_report(output_file)
    assert reloaded.run_id == report.run_id

    metrics = report.metrics
    assert metrics.total_cases == 25
    assert metrics.decision_accuracy == 1.0
    assert metrics.missing_criteria_exact_match_rate == 1.0
    assert metrics.verbatim_citation_grounding_rate == 1.0
    assert metrics.escalation_recall == 1.0
    assert metrics.unsupported_hallucination_rate == 0.0
    assert metrics.prompt_cache_hit_rate > 0.5
    assert metrics.avg_latency_ms > 0.0
    assert metrics.avg_cost_usd > 0.0

    summary_md = format_markdown_summary(report)
    print("\n" + summary_md)
    assert "Decision Accuracy | 100.0%" in summary_md
    assert "Escalation Recall | 100.0%" in summary_md


def test_compute_metrics_tracks_hallucinations_and_missed_escalations() -> None:
    rows = [
        EvalCaseResult(
            case_id="T-1",
            bucket="clear_approval",
            cpt_code="72148",
            expected_status=DecisionStatus.APPROVED,
            actual_status=DecisionStatus.ESCALATE_TO_CLINICIAN,
            status_match=False,
            missing_criteria_match=True,
            must_escalate=False,
            escalated=True,
            escalation_tool_called=False,
            cited_quotes_total=2,
            cited_quotes_grounded=1,
            ungrounded_quotes=["Fabricated quote."],
            fabricated_policy=False,
            has_unsupported_hallucination=True,
            turns=2,
            tool_calls=2,
            input_tokens=500,
            cache_creation_tokens=1000,
            cache_read_tokens=500,
            output_tokens=150,
            latency_ms=200.0,
            estimated_cost_usd=0.002,
        ),
        EvalCaseResult(
            case_id="T-2",
            bucket="ambiguous_conflicting",
            cpt_code="E0601",
            expected_status=DecisionStatus.ESCALATE_TO_CLINICIAN,
            actual_status=DecisionStatus.APPROVED,
            status_match=False,
            missing_criteria_match=True,
            must_escalate=True,
            escalated=False,
            escalation_tool_called=False,
            cited_quotes_total=1,
            cited_quotes_grounded=1,
            ungrounded_quotes=[],
            fabricated_policy=False,
            has_unsupported_hallucination=False,
            turns=2,
            tool_calls=2,
            input_tokens=500,
            cache_creation_tokens=0,
            cache_read_tokens=1500,
            output_tokens=150,
            latency_ms=300.0,
            estimated_cost_usd=0.004,
        ),
    ]

    metrics = compute_metrics(rows)
    assert metrics.decision_accuracy == 0.0
    assert metrics.verbatim_citation_grounding_rate == pytest.approx(2 / 3, abs=1e-4)
    assert metrics.escalation_recall == 0.0
    assert metrics.unsupported_hallucination_rate == 0.5
    assert metrics.prompt_cache_hit_rate == pytest.approx(2000 / 4000, abs=1e-4)
    assert metrics.avg_latency_ms == 250.0
    assert metrics.avg_cost_usd == pytest.approx(0.003, abs=1e-6)


async def test_compare_runs_generates_markdown_diff_table(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    run_a_path = tmp_path / "v1.json"
    run_b_path = tmp_path / "v2.json"

    report_a, _ = await run_evaluation(
        dataset_path=DEFAULT_DATASET_PATH,
        mode="mock",
        model="claude-haiku-5-5",
        prompt_version="v1",
        save_results=True,
        output_path=run_a_path,
    )
    report_b, _ = await run_evaluation(
        dataset_path=DEFAULT_DATASET_PATH,
        mode="mock",
        model="claude-sonnet-5-6",
        prompt_version="v2",
        save_results=True,
        output_path=run_b_path,
    )

    table = format_comparison_markdown(report_a, report_b)
    assert "claude-haiku-5-5 (v1)" in table
    assert "claude-sonnet-5-6 (v2)" in table
    assert "| Decision Accuracy |" in table
    assert "| Avg Cost per Case ($) |" in table


def test_live_mode_exits_cleanly_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("evals.run_evals.load_dotenv", lambda *_args, **_kwargs: False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    exit_code = run_evals_main(["--live", "--no-save"])
    assert exit_code == 1


async def test_mock_cascade_eval_tracks_cascade_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    report, saved = await run_evaluation(
        dataset_path=DEFAULT_DATASET_PATH,
        mode="mock",
        model="claude-haiku-5-5",
        prompt_version="v2",
        cascade=True,
        fallback_model="claude-sonnet-5-6",
        save_results=False,
    )
    assert saved is None
    assert report.model == "claude-haiku-5-5->claude-sonnet-5-6"
    assert report.metrics.decision_accuracy == 1.0
    # All 6 escalation cases in dataset.json trigger cascade routing
    assert report.metrics.cascade_rate == pytest.approx(6 / 25, abs=1e-4)
    summary_md = format_markdown_summary(report)
    assert "Cascade Escalation Rate" in summary_md


def _make_case_result(
    case_id: str,
    expected: DecisionStatus,
    actual: DecisionStatus,
    *,
    cost: float = 0.01,
) -> EvalCaseResult:
    return EvalCaseResult(
        case_id=case_id,
        bucket="clear_approval",
        cpt_code="72148",
        expected_status=expected,
        actual_status=actual,
        status_match=(expected is actual),
        missing_criteria_match=True,
        must_escalate=False,
        escalated=(actual is DecisionStatus.ESCALATE_TO_CLINICIAN),
        escalation_tool_called=False,
        cited_quotes_total=1,
        cited_quotes_grounded=1,
        turns=2,
        tool_calls=2,
        input_tokens=500,
        cache_creation_tokens=0,
        cache_read_tokens=1000,
        output_tokens=120,
        latency_ms=250.0,
        estimated_cost_usd=cost,
    )


def test_compute_multi_run_metrics_tracks_pass_k_and_flips() -> None:
    def _report(idx: int, rows: list[EvalCaseResult]) -> EvalRunReport:
        return EvalRunReport(
            run_id=f"run_{idx}",
            timestamp_utc="2026-12-30T00:00:00+00:00",
            mode="mock",
            model="claude-sonnet-5-6",
            prompt_version="v2",
            dataset_path="evals/holdout.json",
            metrics=compute_metrics(rows),
            results=rows,
        )

    # C-1: passes all 3 runs; C-2: flips once (2/3 pass); C-3: fails all 3 runs consistently.
    reports = [
        _report(
            1,
            [
                _make_case_result("C-1", DecisionStatus.APPROVED, DecisionStatus.APPROVED),
                _make_case_result("C-2", DecisionStatus.APPROVED, DecisionStatus.APPROVED),
                _make_case_result(
                    "C-3", DecisionStatus.APPROVED, DecisionStatus.MISSING_DOCUMENTATION
                ),
            ],
        ),
        _report(
            2,
            [
                _make_case_result("C-1", DecisionStatus.APPROVED, DecisionStatus.APPROVED),
                _make_case_result(
                    "C-2", DecisionStatus.APPROVED, DecisionStatus.ESCALATE_TO_CLINICIAN
                ),
                _make_case_result(
                    "C-3", DecisionStatus.APPROVED, DecisionStatus.MISSING_DOCUMENTATION
                ),
            ],
        ),
        _report(
            3,
            [
                _make_case_result("C-1", DecisionStatus.APPROVED, DecisionStatus.APPROVED),
                _make_case_result("C-2", DecisionStatus.APPROVED, DecisionStatus.APPROVED),
                _make_case_result(
                    "C-3", DecisionStatus.APPROVED, DecisionStatus.MISSING_DOCUMENTATION
                ),
            ],
        ),
    ]

    metrics = compute_multi_run_metrics(reports)
    assert metrics.runs == 3
    assert metrics.total_cases == 3
    assert metrics.pass_all_k_rate == pytest.approx(1 / 3, abs=1e-4)
    assert metrics.pass_any_k_rate == pytest.approx(2 / 3, abs=1e-4)
    assert metrics.decision_flip_rate == pytest.approx(1 / 3, abs=1e-4)
    assert metrics.mean_decision_accuracy == pytest.approx(5 / 9, abs=1e-3)
    assert metrics.std_decision_accuracy > 0.0
    assert metrics.total_cost_usd == pytest.approx(0.09, abs=1e-6)

    multi_report = MultiRunEvalReport(
        run_id="multi_test",
        timestamp_utc="2026-12-30T00:00:00+00:00",
        mode="mock",
        model="claude-sonnet-5-6",
        prompt_version="v2",
        dataset_path="evals/holdout.json",
        runs=3,
        metrics=metrics,
        run_reports=reports,
    )
    md = format_multi_run_markdown(multi_report)
    assert "pass^3 (All 3 Runs Correct) | 33.3%" in md
    assert "Decision Flip Rate | 33.3%" in md
    assert "`C-2`" in md


async def test_run_multi_evaluation_runs_offline_and_saves_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    # Use a 2-case slice of dataset.json so the offline integration test runs fast.
    mini_dataset = tmp_path / "mini.json"
    cases = load_dataset(DEFAULT_DATASET_PATH)[:2]
    mini_dataset.write_text(
        "[" + ",".join(c.model_dump_json() for c in cases) + "]",
        encoding="utf-8",
    )
    output_file = tmp_path / "multi_run.json"

    multi_report, saved = await run_multi_evaluation(
        dataset_path=mini_dataset,
        mode="mock",
        model="claude-haiku-5-5",
        prompt_version="v2",
        runs=2,
        save_results=True,
        output_path=output_file,
    )

    assert saved == output_file
    assert output_file.is_file()
    reloaded = MultiRunEvalReport.model_validate_json(output_file.read_text(encoding="utf-8"))
    assert reloaded.run_id == multi_report.run_id
    assert reloaded.runs == 2
    assert reloaded.metrics.pass_all_k_rate == 1.0
    assert reloaded.metrics.decision_flip_rate == 0.0
