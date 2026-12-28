"""Compare two saved evaluation result JSON files and emit a Markdown diff table."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from evals.run_evals import EvalRunReport


def load_report(path: Path) -> EvalRunReport:
    """Load and validate a saved `EvalRunReport` JSON file."""
    return EvalRunReport.model_validate_json(path.read_text(encoding="utf-8"))


def _fmt_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _fmt_pct_delta(before: float, after: float) -> str:
    delta = (after - before) * 100
    sign = "+" if delta > 0 else ""
    return f"{sign}{delta:.1f} pp"


def _fmt_ms_delta(before: float, after: float) -> str:
    delta = after - before
    sign = "+" if delta > 0 else ""
    return f"{sign}{delta:.1f} ms"


def _fmt_cost_delta(before: float, after: float) -> str:
    delta = after - before
    sign = "+" if delta > 0 else ""
    return f"{sign}${delta:.6f}"


def format_comparison_markdown(baseline: EvalRunReport, candidate: EvalRunReport) -> str:
    """Build a README-ready Markdown comparison table between two evaluation runs."""
    b = baseline.metrics
    c = candidate.metrics
    col_a = f"{baseline.model} ({baseline.prompt_version})"
    col_b = f"{candidate.model} ({candidate.prompt_version})"

    rows: list[tuple[str, str, str, str]] = [
        (
            "Decision Accuracy",
            _fmt_pct(b.decision_accuracy),
            _fmt_pct(c.decision_accuracy),
            _fmt_pct_delta(b.decision_accuracy, c.decision_accuracy),
        ),
        (
            "Missing-Criteria Exact Match",
            _fmt_pct(b.missing_criteria_exact_match_rate),
            _fmt_pct(c.missing_criteria_exact_match_rate),
            _fmt_pct_delta(
                b.missing_criteria_exact_match_rate,
                c.missing_criteria_exact_match_rate,
            ),
        ),
        (
            "Verbatim Citation Grounding Rate",
            _fmt_pct(b.verbatim_citation_grounding_rate),
            _fmt_pct(c.verbatim_citation_grounding_rate),
            _fmt_pct_delta(
                b.verbatim_citation_grounding_rate,
                c.verbatim_citation_grounding_rate,
            ),
        ),
        (
            "Escalation Recall",
            _fmt_pct(b.escalation_recall),
            _fmt_pct(c.escalation_recall),
            _fmt_pct_delta(b.escalation_recall, c.escalation_recall),
        ),
        (
            "Unsupported Hallucination Rate",
            _fmt_pct(b.unsupported_hallucination_rate),
            _fmt_pct(c.unsupported_hallucination_rate),
            _fmt_pct_delta(b.unsupported_hallucination_rate, c.unsupported_hallucination_rate),
        ),
        (
            "Prompt Cache Hit Rate",
            _fmt_pct(b.prompt_cache_hit_rate),
            _fmt_pct(c.prompt_cache_hit_rate),
            _fmt_pct_delta(b.prompt_cache_hit_rate, c.prompt_cache_hit_rate),
        ),
        (
            "Avg Latency (ms)",
            f"{b.avg_latency_ms:.1f} ms",
            f"{c.avg_latency_ms:.1f} ms",
            _fmt_ms_delta(b.avg_latency_ms, c.avg_latency_ms),
        ),
        (
            "Avg Cost per Case ($)",
            f"${b.avg_cost_usd:.6f}",
            f"${c.avg_cost_usd:.6f}",
            _fmt_cost_delta(b.avg_cost_usd, c.avg_cost_usd),
        ),
    ]

    lines = [
        f"| Metric | {col_a} | {col_b} | Delta |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, val_a, val_b, delta in rows:
        lines.append(f"| {label} | {val_a} | {val_b} | {delta} |")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evals.compare_runs",
        description="Diff two saved eval result JSON files into a Markdown table.",
    )
    parser.add_argument("baseline", type=Path, help="Path to baseline run JSON (e.g., v1).")
    parser.add_argument("candidate", type=Path, help="Path to candidate run JSON (e.g., v2).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    baseline = load_report(args.baseline)
    candidate = load_report(args.candidate)
    print(format_comparison_markdown(baseline, candidate))
    return 0


if __name__ == "__main__":
    sys.exit(main())
