"""reproduce diagnose command implementation."""

from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from reproduce_helper.diagnoser.error_diagnoser import (
    DiagnosisReport,
    diagnose_error_log,
)


_SEVERITY_STYLE = {
    "error": "bold red",
    "warning": "yellow",
    "info": "dim",
}


def run_diagnose(
    error_log: str,
    console: Console,
    use_llm: bool = False,
) -> DiagnosisReport:
    """Diagnose errors from a failed reproduction attempt.

    Args:
        error_log: Path to a log file containing error output.
        console: Rich console for output.
        use_llm: Whether to use LLM for unrecognised patterns (future).

    Returns:
        DiagnosisReport with all findings.
    """
    log_path = Path(error_log)
    log_text = log_path.read_text(errors="replace")

    if not log_text.strip():
        console.print("[yellow]Log file is empty.[/yellow]")
        return DiagnosisReport()

    console.print(f"Analysing [bold]{log_path.name}[/bold] "
                  f"({len(log_text)} chars, "
                  f"{len(log_text.splitlines())} lines) ...")

    report = diagnose_error_log(log_text)

    # ── Print diagnoses ──────────────────────────────────────
    if report.diagnoses:
        table = Table(title="Diagnosed Issues", show_lines=True)
        table.add_column("#", style="dim", width=3)
        table.add_column("Severity", width=8)
        table.add_column("Pattern", style="cyan", width=24)
        table.add_column("Message")

        for i, d in enumerate(report.diagnoses, 1):
            sev_style = _SEVERITY_STYLE.get(d.severity, "")
            table.add_row(
                str(i),
                f"[{sev_style}]{d.severity.upper()}[/{sev_style}]",
                d.pattern_name,
                d.message,
            )
        console.print(table)

        # Suggestions panel
        suggestions = []
        for i, d in enumerate(report.diagnoses, 1):
            suggestions.append(f"[bold]{i}.[/bold] {d.suggestion}")
        console.print(Panel(
            "\n".join(suggestions),
            title="Suggested Fixes",
            border_style="green",
        ))
    else:
        console.print("[green]No known error patterns detected.[/green]")

    # ── Unmatched errors ─────────────────────────────────────
    if report.unmatched_errors:
        console.print(f"\n[yellow]⚠ {len(report.unmatched_errors)} "
                      f"unrecognized error-like line(s):[/yellow]")
        for line in report.unmatched_errors[:5]:
            console.print(f"  [dim]{line[:120]}[/dim]")

        if use_llm:
            console.print("[dim]LLM diagnosis not yet implemented.[/dim]")

    # ── Summary ──────────────────────────────────────────────
    n_err = sum(1 for d in report.diagnoses if d.severity == "error")
    n_warn = sum(1 for d in report.diagnoses if d.severity == "warning")
    console.print(f"\n[bold]Summary:[/bold] {n_err} error(s), {n_warn} warning(s)")

    return report
