"""reproduce report-env command implementation."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from reproduce_helper.scanner.hardware_detector import detect_hardware, HardwareReport


def run_report(console: Console) -> dict:
    """Report verified environment to community database.

    For now, prints a full hardware / software report via Rich.
    Community upload will be implemented in a later checkpoint.

    Returns:
        dict with hardware+software info for programmatic use.
    """
    console.print("[bold]Detecting environment ...[/bold]")
    hw: HardwareReport = detect_hardware()

    info: dict = {
        "gpus": [],
        "driver_version": hw.driver_version,
        "max_cuda_version": hw.max_supported_cuda,
        "python_version": hw.python_version,
        "torch_version": hw.torch_version,
        "gcc_version": hw.gcc_version,
        "has_gpu": hw.has_gpu,
    }

    # ── GPU table ────────────────────────────────────────────
    if hw.gpus:
        gpu_table = Table(title="GPU Information", show_lines=False)
        gpu_table.add_column("Index", style="dim", width=5)
        gpu_table.add_column("Name", style="cyan")
        gpu_table.add_column("Memory (MiB)", style="green")
        gpu_table.add_column("Compute Capability", style="yellow")

        for i, g in enumerate(hw.gpus):
            gpu_table.add_row(str(i), g.name, str(g.memory_mib), g.compute_capability)
            info["gpus"].append({
                "name": g.name,
                "memory_mib": g.memory_mib,
                "compute_capability": g.compute_capability,
            })
        console.print(gpu_table)
    else:
        console.print("[yellow]No GPUs detected[/yellow]")

    # ── Software table ───────────────────────────────────────
    sw_table = Table(title="Software Environment", show_lines=False)
    sw_table.add_column("Item", style="cyan", width=20)
    sw_table.add_column("Value", style="green")

    sw_table.add_row("NVIDIA Driver", hw.driver_version or "[dim]not detected[/dim]")
    sw_table.add_row("Max CUDA", hw.max_supported_cuda or "[dim]unknown[/dim]")
    sw_table.add_row("Python", hw.python_version or "[dim]unknown[/dim]")
    sw_table.add_row("PyTorch", hw.torch_version or "[dim]not installed[/dim]")
    sw_table.add_row("GCC", hw.gcc_version or "[dim]not installed[/dim]")

    console.print(sw_table)

    # ── Summary panel ────────────────────────────────────────
    summary_lines = []
    if hw.has_gpu:
        summary_lines.append(
            f"✓ {len(hw.gpus)} GPU(s) detected ({hw.gpus[0].name})"
        )
    else:
        summary_lines.append("✗ No GPU detected")

    if hw.torch_version:
        summary_lines.append(f"✓ PyTorch {hw.torch_version} installed")
    else:
        summary_lines.append("✗ PyTorch not found")

    if hw.max_supported_cuda:
        summary_lines.append(f"✓ CUDA support up to {hw.max_supported_cuda}")
    else:
        summary_lines.append("✗ No CUDA support detected")

    console.print(Panel(
        "\n".join(summary_lines),
        title="Environment Summary",
        border_style="blue",
    ))

    console.print("[dim]Community environment reporting is planned for a future release.[/dim]")

    return info
