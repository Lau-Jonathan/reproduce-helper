"""Match project deps + hardware to known-good package combos.

Strategy:
1. Load cuda_matrix.json for PyTorch ↔ CUDA compatibility
2. Load known_combos.yaml for verified multi-package combos
3. Given detected CUDA ext packages + hardware, find best matching combo
4. Fall back to cuda_matrix.json for basic PyTorch+CUDA resolution
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import yaml
from packaging.version import Version

from reproduce_helper.scanner.config_parser import ParsedDep
from reproduce_helper.scanner.cuda_ext_detector import CudaExtInfo


# ────────────────────────────────────────────────────────────────
# Data loading
# ────────────────────────────────────────────────────────────────

def _data_dir() -> Path:
    """Return the path to the bundled data directory."""
    return Path(__file__).resolve().parent.parent / "data"


def load_cuda_matrix() -> dict:
    """Load cuda_matrix.json."""
    path = _data_dir() / "cuda_matrix.json"
    return json.loads(path.read_text())


def load_known_combos() -> list[dict]:
    """Load known_combos.yaml and return the combos list."""
    path = _data_dir() / "known_combos.yaml"
    data = yaml.safe_load(path.read_text())
    return data.get("combos", [])


# ────────────────────────────────────────────────────────────────
# Data types
# ────────────────────────────────────────────────────────────────

@dataclass
class ComboMatch:
    """A matched known-good combination."""
    name: str
    torch_version: str
    cuda_tag: str               # e.g. "cu121"
    python_versions: list[str]
    packages: dict[str, str]    # package name → version
    install_notes: str = ""
    score: float = 0.0          # higher = better match
    notes: str = ""


@dataclass
class MatrixMatch:
    """A PyTorch ↔ CUDA match from the matrix (no ext packages)."""
    torch_version: str
    cuda_versions: list[str]
    python_versions: list[str]
    install_cmd: dict[str, str]  # cuda_ver → pip install command


@dataclass
class MatchResult:
    """Result of the matching process."""
    combo_matches: list[ComboMatch] = field(default_factory=list)
    matrix_matches: list[MatrixMatch] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def best_combo(self) -> ComboMatch | None:
        if self.combo_matches:
            return max(self.combo_matches, key=lambda c: c.score)
        return None


# ────────────────────────────────────────────────────────────────
# Combo matching logic
# ────────────────────────────────────────────────────────────────

def _cuda_tag_to_version(tag: str) -> str:
    """Convert 'cu121' → '12.1', 'cu118' → '11.8'."""
    digits = tag.replace("cu", "")
    if len(digits) == 3:
        return f"{digits[0:2]}.{digits[2]}"
    elif len(digits) == 2:
        return f"{digits[0]}.{digits[1]}"
    return digits


def _version_to_cuda_tag(ver: str) -> str:
    """Convert '12.1' → 'cu121', '11.8' → 'cu118'."""
    parts = ver.split(".")
    return f"cu{''.join(parts[:2])}"


def _score_combo(
    combo: dict,
    cuda_exts: list[CudaExtInfo],
    torch_version: str | None,
    max_cuda: str | None,
    python_version: str | None,
) -> float:
    """Score a combo against project requirements. Higher = better."""
    score = 0.0
    combo_packages = combo.get("packages", {})

    # 1. Count how many requested CUDA ext packages are covered
    for ext in cuda_exts:
        pkg_name = ext.dep.name.lower().replace("_", "-")
        if pkg_name in combo_packages:
            score += 10.0
            # Bonus if version matches
            if ext.requested_version and combo_packages[pkg_name] == ext.requested_version:
                score += 5.0

    # 2. Torch version match
    if torch_version:
        combo_torch = combo.get("torch", "")
        if combo_torch == torch_version:
            score += 8.0
        elif combo_torch.startswith(torch_version.rsplit(".", 1)[0]):
            # Same minor version (2.5.x)
            score += 4.0

    # 3. CUDA compatibility with hardware
    if max_cuda:
        combo_cuda_ver = _cuda_tag_to_version(combo.get("cuda", ""))
        try:
            if Version(combo_cuda_ver) <= Version(max_cuda):
                score += 3.0
            else:
                score -= 20.0  # penalize: CUDA too new for driver
        except Exception:
            pass

    # 4. Python compatibility
    if python_version:
        py_minor = ".".join(python_version.split(".")[:2])
        if py_minor in combo.get("python", []):
            score += 2.0
        else:
            score -= 10.0  # penalize: Python not supported

    return score


def match_combos(
    cuda_exts: list[CudaExtInfo],
    torch_version: str | None = None,
    max_cuda: str | None = None,
    python_version: str | None = None,
) -> MatchResult:
    """Find known-good combos and matrix matches for the project.

    Args:
        cuda_exts: Detected CUDA extension packages.
        torch_version: Requested PyTorch version (e.g. "2.5.1"), if known.
        max_cuda: Maximum CUDA version supported by driver (e.g. "12.4").
        python_version: Current Python version (e.g. "3.10.13").

    Returns:
        MatchResult with scored combos and matrix fallbacks.
    """
    result = MatchResult()

    # ── Phase 1: Known combos ────────────────────────────────
    if cuda_exts:
        combos = load_known_combos()
        for combo in combos:
            score = _score_combo(combo, cuda_exts, torch_version, max_cuda, python_version)
            if score > 0:
                result.combo_matches.append(ComboMatch(
                    name=combo.get("name", ""),
                    torch_version=combo.get("torch", ""),
                    cuda_tag=combo.get("cuda", ""),
                    python_versions=combo.get("python", []),
                    packages=combo.get("packages", {}),
                    install_notes=combo.get("install_notes", ""),
                    score=score,
                    notes=combo.get("notes", ""),
                ))

        # Sort by score descending
        result.combo_matches.sort(key=lambda c: c.score, reverse=True)

    # ── Phase 2: Matrix fallback for PyTorch ─────────────────
    if torch_version:
        matrix = load_cuda_matrix()
        pytorch_data = matrix.get("pytorch", {})

        if torch_version in pytorch_data:
            entry = pytorch_data[torch_version]
            # Filter CUDA versions compatible with driver
            cuda_vers = entry.get("cuda", [])
            if max_cuda:
                cuda_vers = [c for c in cuda_vers
                             if _safe_version_le(c, max_cuda)]
            if cuda_vers:
                result.matrix_matches.append(MatrixMatch(
                    torch_version=torch_version,
                    cuda_versions=cuda_vers,
                    python_versions=entry.get("python", []),
                    install_cmd=entry.get("install_cmd", {}),
                ))
            else:
                result.warnings.append(
                    f"PyTorch {torch_version} requires CUDA {entry.get('cuda')}, "
                    f"but driver only supports up to CUDA {max_cuda}"
                )
        else:
            # Try to find closest version
            available = sorted(pytorch_data.keys(),
                               key=lambda v: _safe_version(v), reverse=True)
            result.warnings.append(
                f"PyTorch {torch_version} not in matrix. "
                f"Available: {', '.join(available[:5])}"
            )

    return result


def _safe_version(v: str) -> Version:
    """Parse version, returning Version('0') on failure."""
    try:
        return Version(v)
    except Exception:
        return Version("0")


def _safe_version_le(a: str, b: str) -> bool:
    """Check if version a <= version b, safely."""
    try:
        return Version(a) <= Version(b)
    except Exception:
        return False


def get_torch_install_cmd(
    torch_version: str,
    cuda_version: str,
) -> str | None:
    """Get the pip install command for a specific PyTorch+CUDA combo."""
    matrix = load_cuda_matrix()
    entry = matrix.get("pytorch", {}).get(torch_version, {})
    return entry.get("install_cmd", {}).get(cuda_version)
