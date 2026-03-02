"""Pattern-based error diagnoser for ML reproduction failures.

Matches common error patterns from pip install, torch import, CUDA runtime,
compilation, etc. and provides actionable fix suggestions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class Diagnosis:
    """A single error diagnosis."""
    pattern_name: str
    severity: str = "error"       # "error", "warning", "info"
    message: str = ""             # human-readable description
    suggestion: str = ""          # actionable fix
    matched_text: str = ""        # the text that matched


@dataclass
class DiagnosisReport:
    """Full diagnosis report from an error log."""
    diagnoses: list[Diagnosis] = field(default_factory=list)
    unmatched_errors: list[str] = field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        return any(d.severity == "error" for d in self.diagnoses)


# ── Error patterns ───────────────────────────────────────────────────────────
# Each pattern: (name, regex, severity, message_template, suggestion_template)
# Templates can use {match} for the full match and {g1}, {g2} for groups.

ERROR_PATTERNS: list[tuple[str, str, str, str, str]] = [
    # ── CUDA / GPU errors ────────────────────────────────────
    (
        "cuda_oom",
        r"CUDA out of memory\. Tried to allocate ([\d.]+ [KMGT]iB)",
        "error",
        "GPU out of memory — tried to allocate {g1}",
        "Reduce batch size, enable gradient checkpointing, or use mixed precision (fp16/bf16).",
    ),
    (
        "cuda_arch_mismatch",
        r"CUDA error: no kernel image is available for execution on the device",
        "error",
        "PyTorch was compiled for a different GPU architecture than yours.",
        "Reinstall PyTorch with the correct CUDA version for your GPU. Check compute capability.",
    ),
    (
        "cuda_driver_too_old",
        r"CUDA driver version is insufficient for CUDA runtime version",
        "error",
        "Your NVIDIA driver is too old for the CUDA toolkit version PyTorch was built with.",
        "Update NVIDIA driver, or install an older PyTorch compiled against an older CUDA.",
    ),
    (
        "cuda_not_available",
        r"(?:AssertionError: Torch not compiled with CUDA enabled|torch\.cuda\.is_available\(\) returns? False)",
        "error",
        "PyTorch CPU-only build detected, but CUDA is required.",
        "Install PyTorch with CUDA support: pip install torch --index-url https://download.pytorch.org/whl/cu121",
    ),
    (
        "nccl_error",
        r"NCCL error|RuntimeError: NCCL",
        "error",
        "NCCL communication error (multi-GPU / distributed training).",
        "Try setting NCCL_DEBUG=INFO. Check that all GPUs are visible and network is configured.",
    ),

    # ── Compilation errors ───────────────────────────────────
    (
        "nvcc_not_found",
        r"(?:nvcc: not found|nvcc fatal|which: no nvcc in)",
        "error",
        "CUDA compiler (nvcc) not found.",
        "Install CUDA toolkit or set CUDA_HOME to your CUDA installation directory.",
    ),
    (
        "gcc_version_mismatch",
        r"#error -- unsupported GNU version.*later than (\d+)",
        "error",
        "GCC version too new for CUDA toolkit (max supported: {g1}).",
        "Install an older GCC (e.g. gcc-{g1}) or update CUDA toolkit.",
    ),
    (
        "ninja_not_found",
        r"RuntimeError:.*ninja.*not found|ninja: error: loading 'build.ninja'",
        "error",
        "ninja build tool not found (needed for CUDA extension compilation).",
        "Install ninja: pip install ninja  OR  apt install ninja-build",
    ),
    (
        "cpp_compilation_error",
        r"error: command '(?:gcc|g\+\+|c\+\+|cc)' failed",
        "error",
        "C/C++ compilation failed during pip install.",
        "Install build dependencies: apt install build-essential python3-dev",
    ),
    (
        "nvcc_compile_fail",
        r"error: command '.*nvcc' failed with exit code \d+",
        "error",
        "CUDA compilation failed (nvcc returned an error).",
        "Check CUDA toolkit version matches PyTorch. Ensure CUDA_HOME is set. "
        "Try installing a pre-built wheel instead of compiling from source.",
    ),
    (
        "wheel_build_fail",
        r"ERROR: Could not build wheels for ([^\s,]+)",
        "error",
        "Failed to build wheel for '{g1}'.",
        "Try installing a pre-built wheel, or install build deps: "
        "pip install setuptools wheel ninja. Check that CUDA toolkit and torch versions match.",
    ),

    # ── pip / package errors ─────────────────────────────────
    (
        "version_conflict",
        r"(?:ERROR: pip's dependency resolver|ResolutionImpossible|CONFLICTING|incompatible)",
        "error",
        "Dependency version conflict detected.",
        "Run `reproduce scan` to analyze deps, or try `pip install --no-deps` then fix manually.",
    ),
    (
        "no_matching_distribution",
        r"ERROR: No matching distribution found for ([^\s]+)",
        "error",
        "Package or version '{g1}' not found on PyPI.",
        "Check package name spelling. It may need a special index URL or be installed from source.",
    ),
    (
        "build_isolation_failure",
        r"(?:--no-build-isolation|build backend.*requires|PEP 517)",
        "warning",
        "Build isolation issue — package may need special install flags.",
        "Try: pip install <package> --no-build-isolation",
    ),

    # ── Import errors ────────────────────────────────────────
    (
        "module_not_found",
        r"ModuleNotFoundError: No module named '([^']+)'",
        "error",
        "Missing Python module: '{g1}'",
        "Install the missing package. Check import name → PyPI name mapping (e.g. cv2 → opencv-python).",
    ),
    (
        "symbol_not_found",
        r"ImportError: .*(?:undefined symbol|cannot open shared object|libcudart\.so)",
        "error",
        "Shared library or symbol not found — likely a CUDA/torch ABI mismatch.",
        "Reinstall the package with matching torch+CUDA versions. Check LD_LIBRARY_PATH.",
    ),

    # ── flash-attn / mamba specific ──────────────────────────
    (
        "flash_attn_build_fail",
        r"(?:flash_attn|flash-attn).*(?:error|failed|Error)",
        "error",
        "flash-attn build/install failed.",
        "Use pre-built wheel: pip install flash-attn --no-build-isolation. "
        "Ensure torch + CUDA versions match. Check https://github.com/Dao-AILab/flash-attention/releases",
    ),
    (
        "mamba_build_fail",
        r"(?:mamba_ssm|mamba-ssm|causal.conv1d).*(?:error|failed|Error)",
        "error",
        "mamba-ssm or causal-conv1d build failed.",
        "Install matching pre-built wheels. Ensure torch + CUDA versions match. "
        "See https://github.com/state-spaces/mamba/releases",
    ),
    (
        "nvidia_smi_not_found",
        r"nvidia-smi:.*(?:not found|command not found)",
        "error",
        "nvidia-smi not found — NVIDIA driver may not be installed.",
        "Install NVIDIA driver. In Docker, ensure --gpus all flag is used.",
    ),
]


def diagnose_error_log(log_text: str) -> DiagnosisReport:
    """Analyze an error log and return diagnoses.

    Args:
        log_text: Raw text from a failed build/run log.

    Returns:
        DiagnosisReport with matched patterns and suggestions.
    """
    report = DiagnosisReport()
    matched_lines: set[int] = set()

    for name, pattern, severity, msg_tmpl, sugg_tmpl in ERROR_PATTERNS:
        for m in re.finditer(pattern, log_text, re.IGNORECASE | re.MULTILINE):
            # Format templates with groups
            groups = m.groups()
            fmt = {"match": m.group(0)}
            for i, g in enumerate(groups, 1):
                fmt[f"g{i}"] = g or ""

            report.diagnoses.append(Diagnosis(
                pattern_name=name,
                severity=severity,
                message=msg_tmpl.format(**fmt),
                suggestion=sugg_tmpl.format(**fmt),
                matched_text=m.group(0)[:200],
            ))

    # Collect unmatched error-like lines
    for line in log_text.splitlines():
        line_stripped = line.strip()
        if any(kw in line_stripped.lower() for kw in ("error", "fatal", "failed", "traceback")):
            if not any(re.search(pat, line_stripped, re.IGNORECASE) for _, pat, *_ in ERROR_PATTERNS):
                if line_stripped and len(line_stripped) > 10:
                    report.unmatched_errors.append(line_stripped[:200])

    # Deduplicate unmatched
    report.unmatched_errors = list(dict.fromkeys(report.unmatched_errors))[:10]

    return report
