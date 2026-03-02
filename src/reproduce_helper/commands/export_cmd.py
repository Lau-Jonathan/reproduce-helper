"""reproduce export command implementation."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console

from reproduce_helper.scanner.hardware_detector import detect_hardware


def _freeze_packages() -> list[str]:
    """Run pip freeze and return list of pinned requirements."""
    try:
        out = subprocess.run(
            ["pip", "freeze", "--local"],
            capture_output=True, text=True, timeout=30,
        )
        if out.returncode == 0:
            return [l.strip() for l in out.stdout.splitlines() if l.strip() and "==" in l]
    except Exception:
        pass
    return []


def _export_requirements(out_dir: Path, console: Console) -> Path:
    """Export pip freeze output to requirements.txt."""
    pkgs = _freeze_packages()
    path = out_dir / "requirements-lock.txt"
    path.write_text(
        f"# Frozen by reproduce-helper at "
        f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}\n"
        + "\n".join(pkgs) + "\n"
    )
    console.print(f"  → {len(pkgs)} packages frozen to {path}")
    return path


def _export_conda_yml(out_dir: Path, console: Console) -> Path:
    """Export conda environment.yml (best-effort)."""
    try:
        out = subprocess.run(
            ["conda", "env", "export", "--no-builds"],
            capture_output=True, text=True, timeout=60,
        )
        if out.returncode == 0:
            path = out_dir / "environment-lock.yml"
            path.write_text(out.stdout)
            console.print(f"  → Conda environment exported to {path}")
            return path
    except FileNotFoundError:
        pass

    console.print("[yellow]conda not available — exporting pip freeze instead[/yellow]")
    return _export_requirements(out_dir, console)


def _export_dockerfile(out_dir: Path, console: Console) -> Path:
    """Generate a Dockerfile that reproduces the current environment."""
    from reproduce_helper.generator.dockerfile_gen import (
        DockerfileConfig,
        render_dockerfile,
    )

    hw = detect_hardware()
    pkgs = _freeze_packages()

    config = DockerfileConfig(
        cuda_version="12.1.0",
        python_version=".".join((hw.python_version or "3.10").split(".")[:2]),
        torch_install_cmd="pip install torch",
        cuda_ext_installs=[],
        pip_packages=pkgs,
    )
    content = render_dockerfile(config)
    path = out_dir / "Dockerfile"
    path.write_text(content)
    console.print(f"  → Dockerfile written to {path}")
    return path


def _export_uv_lock(out_dir: Path, console: Console) -> Path:
    """Run uv lock and copy lockfile."""
    try:
        result = subprocess.run(
            ["uv", "pip", "freeze"],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode == 0:
            path = out_dir / "uv-freeze.txt"
            path.write_text(
                f"# Exported by reproduce-helper via uv at "
                f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}\n"
                + result.stdout
            )
            console.print(f"  → uv freeze exported to {path}")
            return path
    except FileNotFoundError:
        pass

    console.print("[yellow]uv not available — falling back to pip freeze[/yellow]")
    return _export_requirements(out_dir, console)


_EXPORTERS = {
    "requirements": _export_requirements,
    "conda-yml": _export_conda_yml,
    "dockerfile": _export_dockerfile,
    "uv-lock": _export_uv_lock,
}


def run_export(
    path: str,
    console: Console,
    fmt: str = "dockerfile",
    offline: bool = False,
) -> Path | None:
    """Export the current environment for sharing.

    Args:
        path: Project root directory.
        console: Rich console for output.
        fmt: Export format ('requirements', 'conda-yml', 'dockerfile', 'uv-lock').
        offline: If True, additionally download wheels (future feature).

    Returns:
        Path to the exported file, or None on failure.
    """
    root = Path(path).resolve()
    out_dir = root / ".reproduce"
    out_dir.mkdir(exist_ok=True)

    exporter = _EXPORTERS.get(fmt)
    if not exporter:
        console.print(f"[red]Unknown format: {fmt}[/red]")
        return None

    console.print(f"Exporting environment ({fmt}) ...")
    result_path = exporter(out_dir, console)

    if offline:
        console.print("[dim]Offline wheel bundling not yet implemented.[/dim]")

    console.print(f"[green]✓ Export complete → {result_path}[/green]")
    return result_path
