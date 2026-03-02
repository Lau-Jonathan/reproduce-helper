"""Detect CUDA extension packages (flash-attn, mamba-ssm, deepspeed, etc.).

These packages have pre-built wheels tied to specific torch+CUDA+Python combos.
Normal pip resolution fails badly because the constraint space is implicit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from reproduce_helper.scanner.config_parser import ParsedDep


# Packages that ship binary CUDA extensions and need special handling.
# Maps normalized-name → metadata.
CUDA_EXT_PACKAGES: dict[str, "CudaExtMeta"] = {}


@dataclass
class CudaExtMeta:
    """Metadata about a CUDA extension package."""
    name: str                           # canonical pip name
    needs_torch: bool = True            # requires PyTorch at build/run time
    needs_no_build_isolation: bool = False  # must pass --no-build-isolation
    co_deps: list[str] = field(default_factory=list)  # e.g. causal-conv1d for mamba-ssm
    wheel_tag_format: str = ""          # e.g. "cu{cuda_short}torch{torch_short}"
    notes: str = ""


def _register(meta: CudaExtMeta) -> None:
    CUDA_EXT_PACKAGES[meta.name] = meta


# ── Register known CUDA ext packages ────────────────────────────────────────
_register(CudaExtMeta(
    name="flash-attn",
    needs_no_build_isolation=True,
    wheel_tag_format="cu{cuda_short}torch{torch_short}",
    notes="Pre-built wheels exist on PyPI for specific torch+CUDA combos.",
))

_register(CudaExtMeta(
    name="mamba-ssm",
    needs_no_build_isolation=True,
    co_deps=["causal-conv1d"],
    wheel_tag_format="cu{cuda_short}torch{torch_short}",
    notes="Requires matching causal-conv1d version.",
))

_register(CudaExtMeta(
    name="causal-conv1d",
    needs_no_build_isolation=True,
    wheel_tag_format="cu{cuda_short}torch{torch_short}",
))

_register(CudaExtMeta(
    name="deepspeed",
    needs_no_build_isolation=False,
    notes="Compiles CUDA ops JIT at first use. Needs matching CUDA toolkit + GCC.",
))

_register(CudaExtMeta(
    name="xformers",
    needs_no_build_isolation=False,
    wheel_tag_format="cu{cuda_short}torch{torch_short}",
    notes="Pre-built wheels on pytorch.org index for each CUDA+torch combo.",
))

_register(CudaExtMeta(
    name="bitsandbytes",
    needs_no_build_isolation=False,
    notes="Since 0.41+ ships multi-CUDA wheels. Older versions needed manual CUDA_HOME.",
))

_register(CudaExtMeta(
    name="apex",
    needs_no_build_isolation=True,
    notes="NVIDIA Apex. Usually install from source with --cuda_ext.",
))

_register(CudaExtMeta(
    name="triton",
    needs_no_build_isolation=False,
    notes="Often bundled with PyTorch 2.x wheels. Standalone install rarely needed.",
))


@dataclass
class CudaExtInfo:
    """Info about a detected CUDA extension in the project deps."""
    dep: ParsedDep
    meta: CudaExtMeta
    requested_version: str | None = None  # from specifier ==x.y.z


def detect_cuda_extensions(deps: list[ParsedDep]) -> list[CudaExtInfo]:
    """Identify CUDA extension packages among parsed dependencies.

    Returns list of CudaExtInfo for each detected CUDA ext package.
    """
    results: list[CudaExtInfo] = []
    for dep in deps:
        norm = dep.name.lower().replace("_", "-")
        if norm in CUDA_EXT_PACKAGES:
            meta = CUDA_EXT_PACKAGES[norm]
            results.append(CudaExtInfo(
                dep=dep,
                meta=meta,
                requested_version=dep.pinned_version,
            ))
    return results


def get_co_deps(ext: CudaExtInfo) -> list[str]:
    """Return co-dependency package names for a CUDA ext."""
    return list(ext.meta.co_deps)


def needs_special_install(ext: CudaExtInfo) -> bool:
    """Whether this package needs special install flags."""
    return ext.meta.needs_no_build_isolation or bool(ext.meta.wheel_tag_format)
