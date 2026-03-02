"""reproduce-helper CLI entry point."""

import click
from rich.console import Console

from reproduce_helper import __version__

console = Console()


@click.group()
@click.version_option(version=__version__, prog_name="reproduce-helper")
@click.pass_context
def main(ctx: click.Context) -> None:
    """reproduce-helper: Reproduce ML paper code in minutes, not days."""
    ctx.ensure_object(dict)
    ctx.obj["console"] = console


@main.command()
@click.argument("path", type=click.Path(exists=True), default=".")
@click.option("--strict", is_flag=True, help="Enable time-anchor based resolution.")
@click.option("--dev-date", type=str, default=None, help="Override dev date (ISO 8601).")
@click.option("--no-time-constraint", is_flag=True, help="Skip time anchor filtering.")
@click.pass_context
def scan(ctx: click.Context, path: str, strict: bool, dev_date: str | None,
         no_time_constraint: bool) -> None:
    """Scan a repository and generate a reproduction diagnostic report."""
    con = ctx.obj["console"]
    con.print(f"[bold cyan]reproduce-helper v{__version__}[/bold cyan]")
    con.print(f"Scanning [bold]{path}[/bold] ...")

    from reproduce_helper.commands.scan_cmd import run_scan
    run_scan(
        path=path,
        console=con,
        strict=strict,
        dev_date=dev_date,
        no_time_constraint=no_time_constraint,
    )


@main.command()
@click.argument("path", type=click.Path(exists=True), default=".")
@click.option("--combo", type=int, default=None, help="Select a known combo by index.")
@click.option(
    "--format", "fmt",
    type=click.Choice(["shell", "dockerfile", "conda"]),
    default="shell",
    help="Output format.",
)
@click.option("--strict", is_flag=True, help="Use PyPI-resolved pinned versions.")
@click.option("--offline", is_flag=True, help="Generate offline-capable bundle.")
@click.pass_context
def generate(ctx: click.Context, path: str, combo: int | None, fmt: str,
             strict: bool, offline: bool) -> None:
    """Generate an install script or Dockerfile for reproduction."""
    con = ctx.obj["console"]
    con.print(f"[bold cyan]reproduce-helper v{__version__}[/bold cyan]")
    con.print(f"Generating install script for [bold]{path}[/bold] ...")

    from reproduce_helper.commands.generate_cmd import run_generate
    run_generate(path=path, console=con, combo_index=combo, fmt=fmt,
                 strict=strict, offline=offline)


@main.command()
@click.argument("error_log", type=click.Path(exists=True))
@click.option("--llm", is_flag=True, help="Use LLM for unrecognized errors (requires API key).")
@click.pass_context
def diagnose(ctx: click.Context, error_log: str, llm: bool) -> None:
    """Diagnose errors from a failed reproduction attempt."""
    con = ctx.obj["console"]
    con.print(f"[bold cyan]reproduce-helper v{__version__}[/bold cyan]")

    from reproduce_helper.commands.diagnose_cmd import run_diagnose
    run_diagnose(error_log=error_log, console=con, use_llm=llm)


@main.command(name="export")
@click.argument("path", type=click.Path(exists=True), default=".")
@click.option(
    "--format", "fmt",
    type=click.Choice(["dockerfile", "uv-lock", "conda-yml", "requirements"]),
    default="dockerfile",
)
@click.option("--offline", is_flag=True, help="Bundle all wheels into a tarball.")
@click.pass_context
def export_env(ctx: click.Context, path: str, fmt: str, offline: bool) -> None:
    """Export the current working environment for sharing."""
    con = ctx.obj["console"]
    con.print(f"[bold cyan]reproduce-helper v{__version__}[/bold cyan]")

    from reproduce_helper.commands.export_cmd import run_export
    run_export(path=path, console=con, fmt=fmt, offline=offline)


@main.command(name="report-env")
@click.pass_context
def report_env(ctx: click.Context) -> None:
    """Report your verified environment to the community database."""
    con = ctx.obj["console"]
    con.print(f"[bold cyan]reproduce-helper v{__version__}[/bold cyan]")

    from reproduce_helper.commands.report_cmd import run_report
    run_report(console=con)


if __name__ == "__main__":
    main()
