"""Demo-ready Rich CLI for `prior-auth-mcp` with live and offline `--mock` modes."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from dotenv import load_dotenv
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from agent.client import (
    DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
    DEFAULT_FALLBACK_MODEL,
    DEFAULT_MAX_TURNS,
    PROJECT_ROOT,
    AgentRunResult,
    CascadingPriorAuthAgent,
    MockAnthropicClient,
    PriorAuthAgent,
    resolve_model,
)
from agent.schemas import DecisionStatus

SAMPLES_DIR: Path = PROJECT_ROOT / "data" / "samples"

SAMPLE_REGISTRY: dict[str, tuple[Path, str]] = {
    "approval": (SAMPLES_DIR / "approval.txt", "72148"),
    "missing_docs": (SAMPLES_DIR / "missing_docs.txt", "72148"),
    "ambiguous": (SAMPLES_DIR / "ambiguous.txt", "E0601"),
}

STATUS_STYLES: dict[DecisionStatus, str] = {
    DecisionStatus.APPROVED: "bold green",
    DecisionStatus.MISSING_DOCUMENTATION: "bold yellow",
    DecisionStatus.ESCALATE_TO_CLINICIAN: "bold magenta",
    DecisionStatus.OUT_OF_SCOPE: "bold red",
}


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="prior-auth-cli",
        description=(
            "Evaluate a clinical note against CMS LCD/NCD coverage policies via MCP + Claude."
        ),
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--note",
        type=Path,
        help="Path to a plain-text clinical note file.",
    )
    source_group.add_argument(
        "--sample",
        choices=sorted(SAMPLE_REGISTRY.keys()),
        help="Run one of the bundled sample notes (approval | missing_docs | ambiguous).",
    )
    parser.add_argument(
        "--cpt",
        type=str,
        default=None,
        help="Requested CPT/HCPCS code (required with --note; optional override with --sample).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Claude model override (defaults to CLAUDE_MODEL env var or claude-haiku-5-5).",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=DEFAULT_MAX_TURNS,
        help=f"Maximum agent tool-use turns (default: {DEFAULT_MAX_TURNS}).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run offline using a deterministic mocked Claude client against the real MCP server.",
    )
    parser.add_argument(
        "--cascade",
        action="store_true",
        help="Enable Haiku->Sonnet cascade routing on escalations or low-confidence results.",
    )
    parser.add_argument(
        "--fallback-model",
        type=str,
        default=DEFAULT_FALLBACK_MODEL,
        help=f"Fallback Claude model for --cascade (default: {DEFAULT_FALLBACK_MODEL}).",
    )
    parser.add_argument(
        "--cascade-confidence-threshold",
        type=float,
        default=DEFAULT_CASCADE_CONFIDENCE_THRESHOLD,
        help=(
            "Confidence threshold below which --cascade escalates to fallback model "
            f"(default: {DEFAULT_CASCADE_CONFIDENCE_THRESHOLD})."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Also print the raw PriorAuthDecision JSON payload.",
    )
    return parser


def render_run_result(
    result: AgentRunResult,
    *,
    console: Console,
    source_label: str,
    mock_mode: bool,
    emit_json: bool = False,
) -> None:
    """Render the 4-part scannable CLI trace using Rich."""
    mode_badge = (
        "[bold cyan]MOCK (OFFLINE)[/bold cyan]" if mock_mode else "[bold green]LIVE[/bold green]"
    )
    console.print(
        Panel(
            f"[bold]prior-auth-mcp[/bold]  |  Mode: {mode_badge}  |  "
            f"Model: [bold]{result.telemetry.model}[/bold]\n"
            f"Source: [dim]{source_label}[/dim]  |  "
            f"Requested CPT/HCPCS: [bold]{result.decision.requested_cpt_code}[/bold]",
            box=box.ROUNDED,
            border_style="blue",
        )
    )

    # 1. PHI Redaction Summary (never displays raw PHI)
    scrub = result.scrub_result
    if scrub.had_phi:
        counts_str = ", ".join(
            f"{category}: {count}" for category, count in sorted(scrub.redaction_counts.items())
        )
        phi_body = (
            f"[bold green]PASS[/bold green] — Scrubbed [bold]{len(scrub.redactions)}[/bold] PHI "
            f"span(s) before LLM dispatch ({counts_str})."
        )
    else:
        phi_body = "[bold green]PASS[/bold green] — No PHI patterns detected in input note."
    console.print(
        Panel(
            phi_body,
            title="[bold]1. Pre-Flight PHI Redaction Summary[/bold]",
            border_style="cyan",
            box=box.ROUNDED,
        )
    )

    # 2. Step-by-step MCP Tool Calls
    tool_table = Table(
        title="2. MCP Tool Call Trace",
        box=box.SIMPLE_HEAVY,
        show_lines=False,
        expand=True,
    )
    tool_table.add_column("Turn", justify="right", style="dim", width=5)
    tool_table.add_column("Tool", style="bold cyan", no_wrap=True)
    tool_table.add_column("Arguments", style="white")
    tool_table.add_column("Result Summary", style="green")
    tool_table.add_column("ms", justify="right", style="dim", width=8)

    if result.tool_trace:
        for step in result.tool_trace:
            args_str = json.dumps(step.arguments, separators=(",", ":"))
            summary_style = "bold red" if step.is_error else "green"
            tool_table.add_row(
                str(step.turn),
                step.tool_name,
                args_str,
                Text(step.result_summary, style=summary_style),
                f"{step.latency_ms:.1f}",
            )
    else:
        tool_table.add_row("-", "[dim]No MCP tools invoked[/dim]", "-", "-", "-")

    console.print(tool_table)

    # 3. Final PriorAuthDecision Packet with Verbatim Quotes
    decision = result.decision
    status_style = STATUS_STYLES.get(decision.status, "bold white")
    citation_badge = (
        "[bold green]VERIFIED (100% verbatim)[/bold green]"
        if result.citations_verified
        else (
            f"[bold red]FAILED ({len(result.ungrounded_quotes)} "
            "ungrounded -> downgraded)[/bold red]"
        )
    )

    icd10_display = ", ".join(decision.icd10_codes) if decision.icd10_codes else "None"
    lines: list[str] = [
        f"[bold]Status:[/bold] [{status_style}]{decision.status.value}[/{status_style}]    "
        f"[bold]Confidence:[/bold] {decision.confidence:.2f}    "
        f"[bold]Citations:[/bold] {citation_badge}",
        f"[bold]CPT/HCPCS:[/bold] {decision.requested_cpt_code}    "
        f"[bold]Policy ID:[/bold] {decision.policy_id or 'None'}    "
        f"[bold]ICD-10:[/bold] {icd10_display}",
    ]

    if decision.met_criteria:
        lines.append("\n[bold green]Met Criteria (Verbatim Quotes):[/bold green]")
        for item in decision.met_criteria:
            lines.append(f"  • [bold]{item.criterion_id}[/bold] — {item.description}")
            lines.append(f'    [italic cyan]"{item.verbatim_quote}"[/italic cyan]')

    if decision.missing_criteria:
        lines.append("\n[bold yellow]Missing Criteria:[/bold yellow]")
        for missing in decision.missing_criteria:
            group_tag = f" [{missing.group_id}]" if missing.group_id else ""
            lines.append(
                f"  • [bold]{missing.criterion_id}[/bold]{group_tag} — {missing.description}"
            )
            lines.append(f"    [dim]Required: {missing.required_documentation}[/dim]")

    if decision.escalation_reason:
        lines.append(
            f"\n[bold magenta]Escalation Reason:[/bold magenta] {decision.escalation_reason}"
        )

    if decision.refusal_reason:
        lines.append(f"\n[bold red]Refusal Reason:[/bold red] {decision.refusal_reason}")

    console.print(
        Panel(
            "\n".join(lines),
            title="[bold]3. Final PriorAuthDecision Packet[/bold]",
            border_style=status_style.replace("bold ", ""),
            box=box.ROUNDED,
        )
    )

    # 4. Telemetry Footer
    tel = result.telemetry
    cascade_note = (
        f"\n[bold cyan]Cascade:[/bold cyan] Triggered ({result.cascade_reason})"
        if result.cascaded
        else ""
    )
    footer = (
        f"Model: [bold]{tel.model}[/bold]  |  "
        f"Turns: [bold]{tel.turns}[/bold]  |  "
        f"MCP Tools: [bold]{tel.tool_calls}[/bold]  |  "
        f"Tokens (in/cache_w/cache_r/out): "
        f"[bold]{tel.input_tokens}[/bold] / "
        f"[bold]{tel.cache_creation_tokens}[/bold] / "
        f"[bold]{tel.cache_read_tokens}[/bold] / "
        f"[bold]{tel.output_tokens}[/bold]  |  "
        f"Latency: [bold]{tel.latency_ms:.0f} ms[/bold]  |  "
        f"Est. Cost: [bold]${tel.estimated_cost_usd:.6f}[/bold]"
        f"{cascade_note}"
    )
    console.print(
        Panel(
            footer,
            title="[bold]4. Run Telemetry[/bold]",
            border_style="dim",
            box=box.ROUNDED,
        )
    )

    if emit_json:
        console.print_json(decision.model_dump_json(indent=2))


def run_cli(argv: Sequence[str] | None = None, console: Console | None = None) -> int:
    """Execute the CLI synchronously and return a process exit code."""
    load_dotenv()
    out = console or Console()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.sample is not None:
        note_path, default_cpt = SAMPLE_REGISTRY[args.sample]
        cpt_code: str = (args.cpt or default_cpt).strip().upper()
        source_label = f"sample:{args.sample} ({note_path.name})"
    else:
        note_path = args.note
        if not args.cpt:
            out.print(
                Panel(
                    "[bold red]Missing required argument:[/bold red] `--cpt` is required when "
                    "passing `--note`.",
                    border_style="red",
                )
            )
            return 2
        cpt_code = str(args.cpt).strip().upper()
        source_label = str(note_path)

    if not note_path.is_file():
        out.print(
            Panel(
                f"[bold red]Clinical note file not found:[/bold red] {note_path}",
                border_style="red",
            )
        )
        return 1

    if not args.mock and not os.getenv("ANTHROPIC_API_KEY", "").strip():
        out.print(
            Panel(
                "[bold red]ANTHROPIC_API_KEY is not set.[/bold red]\n\n"
                "To run a live evaluation against the Anthropic API:\n"
                "  1. Copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY=sk-ant-...`, or\n"
                "  2. Export it in your shell: `export ANTHROPIC_API_KEY=sk-ant-...`\n\n"
                "To run an offline demo with zero API key and zero spend, "
                "pass [bold cyan]--mock[/bold cyan]:\n"
                "  `uv run python src/cli.py --sample approval --mock`",
                title="[bold red]API Key Required for Live Mode[/bold red]",
                border_style="red",
            )
        )
        return 1

    clinical_note = note_path.read_text(encoding="utf-8")
    resolved_model = resolve_model(args.model)
    agent: PriorAuthAgent | CascadingPriorAuthAgent
    if args.cascade:
        agent = CascadingPriorAuthAgent(
            primary_client=MockAnthropicClient() if args.mock else None,
            fallback_client=MockAnthropicClient() if args.mock else None,
            primary_model=resolved_model,
            fallback_model=args.fallback_model,
            confidence_threshold=args.cascade_confidence_threshold,
            max_turns=args.max_turns,
        )
    else:
        agent = PriorAuthAgent(
            anthropic_client=MockAnthropicClient() if args.mock else None,
            model=resolved_model,
            max_turns=args.max_turns,
        )

    result = asyncio.run(agent.evaluate(clinical_note=clinical_note, cpt_code=cpt_code))
    render_run_result(
        result,
        console=out,
        source_label=source_label,
        mock_mode=bool(args.mock),
        emit_json=bool(args.emit_json),
    )
    return 0


def main() -> None:
    """CLI entrypoint."""
    sys.exit(run_cli())


if __name__ == "__main__":
    main()
