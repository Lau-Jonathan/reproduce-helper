"""reproduce generate command implementation."""

from __future__ import annotations

import asyncio
from pathlib import Path

from rich.console import Console

from reproduce_helper.scanner.config_parser import scan_config_files
from reproduce_helper.scanner.config_cleaner import clean_dependencies
from reproduce_helper.scanner.import_scanner import scan_imports
from reproduce_helper.scanner.cuda_ext_detector import detect_cuda_extensions
from reproduce_helper.scanner.hardware_detector import detect_hardware
from reproduce_helper.resolver.combo_matcher import match_combos, ComboMatch
from reproduce_helper.resolver.time_anchor import estimate_time_anchor
from reproduce_helper.resolver.pypi_resolver import resolve_batch, ResolvedVersion
from reproduce_helper.generator.dockerfile_gen import (
    build_config_from_combo,
    build_config_from_matrix,
    render_dockerfile,
    write_dockerfile,
)
from reproduce_helper.generator.script_gen import ScriptConfig, write_install_script


def run_generate(
    path: str,
    console: Console,
    combo_index: int | None = None,
    fmt: str = "shell",
    strict: bool = False,
    offline: bool = False,
) -> None:
    """Generate install script or Dockerfile.

    Args:
        path: Project root directory.
        console: Rich console for output.
        combo_index: Manually select a known combo by index.
        fmt: Output format ('shell', 'dockerfile', 'conda').
        strict: Use time-anchored PyPI resolution for pinned versions.
        offline: Generate offline-capable bundle (future).
    """
    root = Path(path).resolve()

    # Re-run scan pipeline (lightweight)
    console.print("[bold]Scanning project...[/bold]")
    hw = detect_hardware()
    parse_result = scan_config_files(root)
    imported, _ = scan_imports(root)
    clean = clean_dependencies(parse_result.dependencies, imported)
    cuda_exts = detect_cuda_extensions(clean.core_deps)

    # Get torch version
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

    # Collect pip packages (non-torch, non-cuda-ext), with dedup
    cuda_ext_names = {e.meta.name for e in cuda_exts}
    combo_pkg_names = set()
    best = match_result.best_combo
    if best:
        combo_pkg_names = {k.lower().replace("_", "-") for k in best.packages}

    seen_names: set[str] = set()
    pip_pkgs: list[str] = []
    for dep in clean.core_deps:
        norm = dep.name.lower().replace("_", "-")
        if norm == "torch" or norm in cuda_ext_names or norm in combo_pkg_names:
            continue
        if norm in seen_names:
            continue
        seen_names.add(norm)
        spec = f"{dep.name}{dep.specifier}" if dep.specifier else dep.name
        pip_pkgs.append(spec)

    # ── strict mode: resolve with PyPI ────────────────────────
    resolved_map: dict[str, str] = {}   # package_name → pinned version
    if strict:
        console.print("[bold]Resolving versions from PyPI (strict mode)...[/bold]")
        anchor = estimate_time_anchor(root)
        anchor_dt = anchor.anchor_date

        packages_to_resolve = []
        for dep in clean.core_deps:
            norm = dep.name.lower().replace("_", "-")
            if norm == "torch" or norm in cuda_ext_names:
                continue
            packages_to_resolve.append((dep.name, dep.specifier))

        if packages_to_resolve:
            try:
                results = asyncio.run(resolve_batch(
                    packages_to_resolve,
                    python_version=hw.python_version,
                    anchor_date=anchor_dt,
                ))
                for r in results:
                    if r.resolved_version:
                        resolved_map[r.package] = r.resolved_version
                console.print(f"  Pinned {len(resolved_map)}/{len(packages_to_resolve)} packages")
            except Exception as e:
                console.print(f"  [red]PyPI resolution failed: {e}[/red]")

        # Override pip_pkgs with resolved versions
        if resolved_map:
            pip_pkgs = []
            for dep in clean.core_deps:
                norm = dep.name.lower().replace("_", "-")
                if norm == "torch" or norm in cuda_ext_names:
                    continue
                if dep.name in resolved_map:
                    pip_pkgs.append(f"{dep.name}=={resolved_map[dep.name]}")
                else:
                    spec = f"{dep.name}{dep.specifier}" if dep.specifier else dep.name
                    pip_pkgs.append(spec)

    python_minor = ".".join((hw.python_version or "3.10").split(".")[:2])
    output_dir = root / ".reproduce"
    output_dir.mkdir(exist_ok=True)

    if fmt == "dockerfile":
        _generate_dockerfile(console, match_result, cuda_exts, pip_pkgs,
                             python_minor, combo_index, output_dir)
    else:
        _generate_script(console, match_result, cuda_exts, pip_pkgs,
                         python_minor, combo_index, output_dir)


def _generate_dockerfile(console, match_result, cuda_exts, pip_pkgs,
                          python_minor, combo_index, output_dir):
    """Generate a Dockerfile."""
    best = match_result.best_combo
    if best:
        config = build_config_from_combo(best, pip_packages=pip_pkgs,
                                          python_version=python_minor)
    elif match_result.matrix_matches:
        mm = match_result.matrix_matches[0]
        cuda_ver = mm.cuda_versions[0] if mm.cuda_versions else "12.1"
        config = build_config_from_matrix(mm, cuda_ver, pip_packages=pip_pkgs,
                                           python_version=python_minor)
    else:
        console.print("[red]No matching PyTorch/CUDA combination found.[/red]")
        return

    path = write_dockerfile(config, output_dir / "Dockerfile")
    console.print(f"[green]✓ Dockerfile written to {path}[/green]")
    console.print("[dim]Build: docker build -t reproduce-env .reproduce/[/dim]")


def _generate_script(console, match_result, cuda_exts, pip_pkgs,
                      python_minor, combo_index, output_dir):
    """Generate an install.sh script."""
    best = match_result.best_combo
    config = ScriptConfig(python_cmd=f"python{python_minor}")

    if best:
        # Derive torch install from version + cuda tag
        torch_ver = best.packages.get("torch", best.torch_version)
        cuda_tag = best.cuda_tag
        config.torch_install_cmd = (
            f"pip install torch=={torch_ver} "
            f"--index-url https://download.pytorch.org/whl/{cuda_tag}"
        )
        # Add CUDA ext installs
        for pkg, ver in best.packages.items():
            if pkg in ("torch", "triton"):
                continue
            config.cuda_ext_installs.append(
                f"pip install --no-cache-dir {pkg}=={ver}"
            )
    elif match_result.matrix_matches:
        mm = match_result.matrix_matches[0]
        cuda_ver = mm.cuda_versions[0] if mm.cuda_versions else "12.1"
        cmd = mm.install_cmd.get(cuda_ver, "")
        if cmd:
            config.torch_install_cmd = cmd

    config.pip_packages = pip_pkgs
    path = write_install_script(config, output_dir / "install.sh")
    console.print(f"[green]✓ Install script written to {path}[/green]")
    console.print(f"[dim]Run: bash {path}[/dim]")
