"""Tests for reproduce_helper.scanner.cuda_ext_detector."""

from __future__ import annotations

import pytest

from reproduce_helper.scanner.config_parser import ParsedDep
from reproduce_helper.scanner.cuda_ext_detector import (
    CUDA_EXT_PACKAGES,
    CudaExtInfo,
    CudaExtMeta,
    detect_cuda_extensions,
    get_co_deps,
    needs_special_install,
)


# ────────────────────────────────────────────────────────────────
# Registry
# ────────────────────────────────────────────────────────────────

class TestRegistry:
    def test_flash_attn_registered(self):
        assert "flash-attn" in CUDA_EXT_PACKAGES
        meta = CUDA_EXT_PACKAGES["flash-attn"]
        assert meta.needs_no_build_isolation is True

    def test_mamba_ssm_registered(self):
        assert "mamba-ssm" in CUDA_EXT_PACKAGES
        meta = CUDA_EXT_PACKAGES["mamba-ssm"]
        assert "causal-conv1d" in meta.co_deps

    def test_deepspeed_registered(self):
        assert "deepspeed" in CUDA_EXT_PACKAGES
        meta = CUDA_EXT_PACKAGES["deepspeed"]
        assert meta.needs_no_build_isolation is False

    def test_xformers_registered(self):
        assert "xformers" in CUDA_EXT_PACKAGES

    def test_bitsandbytes_registered(self):
        assert "bitsandbytes" in CUDA_EXT_PACKAGES

    def test_causal_conv1d_registered(self):
        assert "causal-conv1d" in CUDA_EXT_PACKAGES

    def test_all_have_names(self):
        for name, meta in CUDA_EXT_PACKAGES.items():
            assert meta.name == name


# ────────────────────────────────────────────────────────────────
# detect_cuda_extensions
# ────────────────────────────────────────────────────────────────

class TestDetectCudaExtensions:
    def test_flash_attn_detected(self):
        deps = [ParsedDep(name="flash-attn", specifier="==2.5.9")]
        exts = detect_cuda_extensions(deps)
        assert len(exts) == 1
        assert exts[0].meta.name == "flash-attn"
        assert exts[0].requested_version == "2.5.9"

    def test_underscore_name_detected(self):
        deps = [ParsedDep(name="flash_attn", specifier="==2.5.9")]
        exts = detect_cuda_extensions(deps)
        assert len(exts) == 1
        assert exts[0].meta.name == "flash-attn"

    def test_mamba_ssm_detected(self):
        deps = [ParsedDep(name="mamba-ssm", specifier=">=2.0")]
        exts = detect_cuda_extensions(deps)
        assert len(exts) == 1
        assert exts[0].requested_version is None  # not pinned

    def test_no_version_pin(self):
        deps = [ParsedDep(name="deepspeed")]
        exts = detect_cuda_extensions(deps)
        assert len(exts) == 1
        assert exts[0].requested_version is None

    def test_normal_package_not_detected(self):
        deps = [
            ParsedDep(name="numpy"),
            ParsedDep(name="torch"),
            ParsedDep(name="transformers"),
        ]
        exts = detect_cuda_extensions(deps)
        assert len(exts) == 0

    def test_mixed_deps(self):
        deps = [
            ParsedDep(name="numpy"),
            ParsedDep(name="flash-attn", specifier="==2.5.9"),
            ParsedDep(name="torch", specifier="==2.3.0"),
            ParsedDep(name="mamba-ssm", specifier="==2.2.4"),
            ParsedDep(name="transformers"),
        ]
        exts = detect_cuda_extensions(deps)
        assert len(exts) == 2
        names = {e.meta.name for e in exts}
        assert names == {"flash-attn", "mamba-ssm"}

    def test_empty_deps(self):
        assert detect_cuda_extensions([]) == []


# ────────────────────────────────────────────────────────────────
# get_co_deps / needs_special_install
# ────────────────────────────────────────────────────────────────

class TestHelpers:
    def test_co_deps_mamba(self):
        deps = [ParsedDep(name="mamba-ssm")]
        exts = detect_cuda_extensions(deps)
        assert get_co_deps(exts[0]) == ["causal-conv1d"]

    def test_co_deps_flash_attn_empty(self):
        deps = [ParsedDep(name="flash-attn")]
        exts = detect_cuda_extensions(deps)
        assert get_co_deps(exts[0]) == []

    def test_needs_special_install_flash_attn(self):
        deps = [ParsedDep(name="flash-attn")]
        exts = detect_cuda_extensions(deps)
        assert needs_special_install(exts[0]) is True

    def test_needs_special_install_deepspeed(self):
        deps = [ParsedDep(name="deepspeed")]
        exts = detect_cuda_extensions(deps)
        # DeepSpeed: no --no-build-isolation, but no wheel_tag_format either
        assert needs_special_install(exts[0]) is False

    def test_needs_special_install_xformers(self):
        deps = [ParsedDep(name="xformers")]
        exts = detect_cuda_extensions(deps)
        # xformers has wheel_tag_format → True
        assert needs_special_install(exts[0]) is True
