"""reproduce scan command implementation."""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from reproduce_helper.scanner.config_parser import scan_config_files
from reproduce_helper.scanner.config_cleaner import clean_dependencies
from reproduce_helper.scanner.import_scanner import scan_imports
from reproduce_helper.scanner.cuda_ext_detector import detect_cuda_extensions
from reproduce_helper.scanner.hardware_detector import detect_hardware
from reproduce_helper.resolver.combo_matcher import match_combos
from reproduce_helper.resolver.time_anchor import estimate_time_anchor, TimeAnchor
from reproduce_helper.resolver.pypi_resolver import resolve_batch, ResolvedVersion


def run_scan(
    path: str,
    console: Console,
    strict: bool = False,
    dev_date: str | None = None,
    no_time_constraint: bool = False,
) -> dict:
    """Run the full scan pipeline and print the report.

    Args:
        path: Root directory of the project to scan.
        console: Rich console for output.
        strict: Enable time-anchored PyPI version resolution.
        dev_date: Override dev date (ISO 8601) for time anchor.
        no_time_constraint: Disable time anchor filtering entirely.

    Returns:
        Scan result dict for programmatic use.
    """
    root = Path(path).resolve()
    result: dict = {"project": str(root), "warnings": []}
    step_total = 7 if strict else 5

    # ── Step 1: Hardware detection ────────────────────────────
    console.print(f"\n[bold]Step 1/{step_total}:[/bold] Detecting hardware ...")
    hw = detect_hardware()
    result["hardware"] = {
        "gpus": [{"name": g.name, "memory_mib": g.memory_mib, "compute": g.compute_capability}
                 for g in hw.gpus],
        "driver": hw.driver_version,
        "max_cuda": hw.max_supported_cuda,
        "python": hw.python_version,
        "torch": hw.torch_version,
    }

    if hw.has_gpu:
        console.print(f"  GPU: {hw.gpus[0].name} × {len(hw.gpus)}, "
                       f"Driver {hw.driver_version}, Max CUDA {hw.max_supported_cuda}")
    else:
        console.print("  [yellow]No GPU detected[/yellow]")

    # ── Step 2: Parse config files ────────────────────────────
    console.print(f"\n[bold]Step 2/{step_total}:[/bold] Parsing dependency config files ...")
    parse_result = scan_config_files(root)
    result["config_files"] = parse_result.config_files_found
    result["is_pip_freeze"] = parse_result.is_pip_freeze
    result["python_requires"] = parse_result.python_requires

    if parse_result.config_files_found:
        console.print(f"  Found: {', '.join(parse_result.config_files_found)}")
    else:
        console.print("  [yellow]No config files found![/yellow]")
        result["warnings"].append("No dependency config files found")

    if parse_result.is_pip_freeze:
        console.print("  [yellow]⚠ requirements.txt looks like pip freeze output[/yellow]")

    for w in parse_result.warnings:
        console.print(f"  [yellow]⚠ {w}[/yellow]")
        result["warnings"].append(w)

    # ── Step 3: Scan imports ──────────────────────────────────
    console.print(f"\n[bold]Step 3/{step_total}:[/bold] Scanning Python imports ...")
    imported_packages, _ = scan_imports(root)
    console.print(f"  Found {len(imported_packages)} third-party imports")
    result["imported_packages"] = sorted(imported_packages)

    # ── Step 4: Clean dependencies ────────────────────────────
    console.print(f"\n[bold]Step 4/{step_total}:[/bold] Cleaning dependencies ...")
    clean = clean_dependencies(parse_result.dependencies, imported_packages)
    result["deps"] = {
        "core": [{"name": d.name, "spec": d.specifier, "source": d.source}
                 for d in clean.core_deps],
        "removed_system": len(clean.removed_system),
        "removed_nvidia": len(clean.removed_nvidia),
        "removed_meta": len(clean.removed_meta),
        "removed_indirect": len(clean.removed_indirect),
        "commented": [d.name for d in clean.commented_deps],
    }
    console.print(f"  Core deps: {len(clean.core_deps)}, "
                   f"Removed: {clean.total_removed} "
                   f"(sys={len(clean.removed_system)}, "
                   f"nvidia={len(clean.removed_nvidia)}, "
                   f"meta={len(clean.removed_meta)}, "
                   f"indirect={len(clean.removed_indirect)})")

    # ── Step 5: Detect CUDA extensions + match combos ─────────
    console.print(f"\n[bold]Step 5/{step_total}:[/bold] Matching CUDA extensions ...")
    cuda_exts = detect_cuda_extensions(clean.core_deps)
    result["cuda_extensions"] = [e.meta.name for e in cuda_exts]

    if cuda_exts:
        console.print(f"  CUDA extensions: {', '.join(e.meta.name for e in cuda_exts)}")

    # Extract torch version from deps
    torch_version = None
    for dep in clean.core_deps:
        if dep.name.lower() == "torch" and dep.pinned_version:
            torch_version = dep.pinned_version
            break

    match_result = match_combos(
        cuda_exts,
        torch_version=torch_version or hw.torch_version,
        max_cuda=hw.max_supported_cuda,
        python_version=hw.python_version,
    )

    result["combo_matches"] = [
        {"name": c.name, "score": c.score, "torch": c.torch_version,
         "cuda": c.cuda_tag, "packages": c.packages}
        for c in match_result.combo_matches[:5]
    ]
    result["matrix_matches"] = [
        {"torch": m.torch_version, "cuda": m.cuda_versions}
        for m in match_result.matrix_matches
    ]

    for w in match_result.warnings:
        result["warnings"].append(w)
        console.print(f"  [yellow]⚠ {w}[/yellow]")

    # ── Step 6 (strict): Time anchor estimation ──────────────
    anchor: TimeAnchor | None = None
    if strict:
        console.print(f"\n[bold]Step 6/{step_total}:[/bold] Estimating development time window ...")
        if dev_date:
            try:
                override_dt = datetime.fromisoformat(dev_date)
                anchor = TimeAnchor(latest=override_dt, confidence="high",
                                    sources=["user-override"])
                console.print(f"  Using user-specified date: [bold]{dev_date}[/bold]")
            except ValueError:
                console.print(f"  [red]Invalid date format: {dev_date}[/red]")
                result["warnings"].append(f"Invalid --dev-date: {dev_date}")
        elif no_time_constraint:
            console.print("  [dim]Time constraint disabled by --no-time-constraint[/dim]")
        else:
            anchor = estimate_time_anchor(root)
            if anchor.anchor_date:
                console.print(f"  Time window: {_fmt_dt(anchor.earliest)} → {_fmt_dt(anchor.latest)}"
                               f"  (confidence: {anchor.confidence})")
                console.print(f"  Sources: {', '.join(anchor.sources)}")
            else:
                console.print("  [yellow]Could not estimate development date[/yellow]")
                result["warnings"].append("No time anchor available")

        result["time_anchor"] = {
            "earliest": _fmt_dt(anchor.earliest) if anchor else None,
            "latest": _fmt_dt(anchor.latest) if anchor else None,
            "confidence": anchor.confidence if anchor else None,
            "sources": anchor.sources if anchor else [],
        }

    # ── Step 7 (strict): PyPI version resolution ────────────
    resolved_versions: list[ResolvedVersion] = []
    if strict:
        console.print(f"\n[bold]Step 7/{step_total}:[/bold] Resolving versions from PyPI ...")

        # Build (name, specifier) pairs from core deps
        # Skip packages already in combos (torch, cuda exts) — they're resolved by combo_matcher
        cuda_ext_names = {e.meta.name for e in cuda_exts}
        packages_to_resolve = []
        for dep in clean.core_deps:
            norm = dep.name.lower().replace("_", "-")
            if norm == "torch" or norm in cuda_ext_names:
                continue
            packages_to_resolve.append((dep.name, dep.specifier))

        if packages_to_resolve:
            anchor_dt = None
            if anchor and not no_time_constraint:
                anchor_dt = anchor.anchor_date
            python_ver = hw.python_version

            console.print(f"  Resolving {len(packages_to_resolve)} packages "
                          f"(anchor: {_fmt_dt(anchor_dt) if anchor_dt else 'none'}) ...")

            try:
                resolved_versions = asyncio.run(resolve_batch(
                    packages_to_resolve,
                    python_version=python_ver,
                    anchor_date=anchor_dt,
                ))
            except Exception as e:
                console.print(f"  [red]PyPI resolution error: {e}[/red]")
                result["warnings"].append(f"PyPI resolution failed: {e}")

            resolved_ok = sum(1 for r in resolved_versions if r.resolved_version)
            resolved_fail = sum(1 for r in resolved_versions if r.error)
            console.print(f"  Resolved: {resolved_ok}, Failed: {resolved_fail}")
        else:
            console.print("  [dim]No packages to resolve (all covered by combos)[/dim]")

        result["resolved_versions"] = [
            {
                "package": r.package,
                "version": r.resolved_version,
                "reason": r.reason,
                "error": r.error,
            }
            for r in resolved_versions
        ]

    # ── Print summary ─────────────────────────────────────────
    _print_summary(console, result, match_result, resolved_versions, strict)

    return result


def _fmt_dt(dt: datetime | None) -> str:
    """Format datetime for display, or return 'unknown'."""
    if dt is None:
        return "unknown"
    return dt.strftime("%Y-%m-%d")


def _print_summary(console: Console, result: dict, match_result,
                    resolved: list[ResolvedVersion], strict: bool) -> None:
    """Print a rich summary table."""
    console.print()

    # Core deps table
    table = Table(title="Core Dependencies", show_lines=False)
    table.add_column("Package", style="cyan")
    table.add_column("Specifier", style="green")
    table.add_column("Source", style="dim")

    for dep in result["deps"]["core"][:30]:
        table.add_row(dep["name"], dep["spec"] or "(any)", dep["source"])

    if len(result["deps"]["core"]) > 30:
        table.add_row("...", f"+{len(result['deps']['core'])-30} more", "")

    console.print(table)

    # Resolved versions table (strict mode)
    if strict and resolved:
        res_table = Table(title="PyPI Resolved Versions", show_lines=False)
        res_table.add_column("Package", style="cyan")
        res_table.add_column("Resolved", style="bold green")
        res_table.add_column("Strategy", style="dim")

        for r in resolved:
            if r.resolved_version:
                res_table.add_row(r.package, r.resolved_version, r.reason)
            else:
                res_table.add_row(r.package, f"[red]FAILED[/red]",
                                  r.error[:60] if r.error else "")

        console.print(res_table)

    # Best combo
    if match_result.combo_matches:
        best = match_result.best_combo
        console.print(Panel(
            f"[bold green]{best.name}[/bold green]\n"
            f"Torch {best.torch_version} | CUDA {best.cuda_tag} | "
            f"Score: {best.score:.1f}\n"
            f"Packages: {', '.join(f'{k}=={v}' for k, v in best.packages.items())}\n"
            f"{best.install_notes}",
            title="Best Matching Combo",
        ))

    if result["warnings"]:
        console.print(f"\n[yellow]⚠ {len(result['warnings'])} warning(s)[/yellow]")

    console.print("\n[dim]Run [bold]reproduce generate[/bold] to create install script.[/dim]")
