"""Tests for reproduce_helper.resolver.combo_matcher."""

from __future__ import annotations

import pytest

from reproduce_helper.scanner.config_parser import ParsedDep
from reproduce_helper.scanner.cuda_ext_detector import detect_cuda_extensions
from reproduce_helper.resolver.combo_matcher import (
    ComboMatch,
    MatrixMatch,
    MatchResult,
    _cuda_tag_to_version,
    _version_to_cuda_tag,
    load_cuda_matrix,
    load_known_combos,
    match_combos,
    get_torch_install_cmd,
)


# ────────────────────────────────────────────────────────────────
# Data loading
# ────────────────────────────────────────────────────────────────

class TestDataLoading:
    def test_cuda_matrix_loads(self):
        matrix = load_cuda_matrix()
        assert "pytorch" in matrix
        assert "cuda_driver_min" in matrix
        # Spot check a known entry
        assert "2.5.1" in matrix["pytorch"]
        assert "12.4" in matrix["pytorch"]["2.5.1"]["cuda"]

    def test_known_combos_loads(self):
        combos = load_known_combos()
        assert isinstance(combos, list)
        assert len(combos) > 0
        # Each combo should have required fields
        for combo in combos:
            assert "name" in combo
            assert "torch" in combo
            assert "cuda" in combo
            assert "packages" in combo


# ────────────────────────────────────────────────────────────────
# Utility functions
# ────────────────────────────────────────────────────────────────

class TestUtilities:
    def test_cuda_tag_to_version(self):
        assert _cuda_tag_to_version("cu121") == "12.1"
        assert _cuda_tag_to_version("cu118") == "11.8"
        assert _cuda_tag_to_version("cu124") == "12.4"

    def test_version_to_cuda_tag(self):
        assert _version_to_cuda_tag("12.1") == "cu121"
        assert _version_to_cuda_tag("11.8") == "cu118"
        assert _version_to_cuda_tag("12.4") == "cu124"

    def test_roundtrip(self):
        for tag in ("cu121", "cu118", "cu124", "cu126"):
            ver = _cuda_tag_to_version(tag)
            assert _version_to_cuda_tag(ver) == tag


# ────────────────────────────────────────────────────────────────
# match_combos — combo matching
# ────────────────────────────────────────────────────────────────

class TestMatchCombos:
    def test_flash_attn_matched(self):
        deps = [ParsedDep(name="flash-attn", specifier="==2.7.3")]
        exts = detect_cuda_extensions(deps)
        result = match_combos(
            exts,
            torch_version="2.5.1",
            max_cuda="12.4",
            python_version="3.10.13",
        )
        assert len(result.combo_matches) > 0
        best = result.best_combo
        assert best is not None
        assert "flash-attn" in best.packages
        assert best.packages["flash-attn"] == "2.7.3"

    def test_mamba_ssm_matched(self):
        deps = [ParsedDep(name="mamba-ssm", specifier="==2.2.4")]
        exts = detect_cuda_extensions(deps)
        result = match_combos(
            exts,
            torch_version="2.5.1",
            max_cuda="12.4",
            python_version="3.10",
        )
        assert len(result.combo_matches) > 0
        best = result.best_combo
        assert best is not None
        assert "mamba-ssm" in best.packages
        # Should also include causal-conv1d
        assert "causal-conv1d" in best.packages

    def test_no_cuda_exts_no_combos(self):
        """Without CUDA ext packages, no combos should be returned."""
        result = match_combos([], torch_version="2.5.1", max_cuda="12.4")
        assert result.combo_matches == []

    def test_old_torch_matches_old_combo(self):
        deps = [ParsedDep(name="mamba-ssm", specifier="==1.2.2")]
        exts = detect_cuda_extensions(deps)
        result = match_combos(
            exts,
            torch_version="2.1.0",
            max_cuda="12.1",
            python_version="3.10",
        )
        best = result.best_combo
        assert best is not None
        assert best.torch_version == "2.1.0"
        assert best.packages["mamba-ssm"] == "1.2.2"

    def test_driver_too_old_penalized(self):
        """If driver only supports CUDA 11.8, cu124 combos should be penalized."""
        deps = [ParsedDep(name="flash-attn", specifier="==2.7.3")]
        exts = detect_cuda_extensions(deps)
        result = match_combos(
            exts,
            torch_version="2.5.1",
            max_cuda="11.8",
            python_version="3.10",
        )
        # cu121 and cu124 combos should be penalized
        for combo in result.combo_matches:
            cuda_ver = _cuda_tag_to_version(combo.cuda_tag)
            if cuda_ver > "11.8":
                assert combo.score < 10  # heavily penalized

    def test_score_ordering(self):
        """Best combo should have highest score."""
        deps = [ParsedDep(name="flash-attn", specifier="==2.7.3")]
        exts = detect_cuda_extensions(deps)
        result = match_combos(
            exts,
            torch_version="2.5.1",
            max_cuda="12.4",
            python_version="3.10",
        )
        if len(result.combo_matches) > 1:
            scores = [c.score for c in result.combo_matches]
            assert scores == sorted(scores, reverse=True)


# ────────────────────────────────────────────────────────────────
# match_combos — matrix fallback
# ────────────────────────────────────────────────────────────────

class TestMatrixFallback:
    def test_torch_in_matrix(self):
        result = match_combos([], torch_version="2.5.1", max_cuda="12.4")
        assert len(result.matrix_matches) == 1
        mm = result.matrix_matches[0]
        assert mm.torch_version == "2.5.1"
        assert "12.4" in mm.cuda_versions

    def test_torch_cuda_filtered_by_driver(self):
        """Only CUDA versions ≤ max_cuda should appear."""
        result = match_combos([], torch_version="2.5.1", max_cuda="12.1")
        mm = result.matrix_matches[0]
        for cv in mm.cuda_versions:
            from packaging.version import Version
            assert Version(cv) <= Version("12.1")

    def test_torch_not_in_matrix_warning(self):
        result = match_combos([], torch_version="99.99.99")
        assert any("not in matrix" in w for w in result.warnings)

    def test_cuda_too_old_warning(self):
        result = match_combos([], torch_version="2.5.1", max_cuda="10.0")
        assert any("driver only supports" in w for w in result.warnings)


# ────────────────────────────────────────────────────────────────
# get_torch_install_cmd
# ────────────────────────────────────────────────────────────────

class TestGetTorchInstallCmd:
    def test_known_combo(self):
        cmd = get_torch_install_cmd("2.5.1", "12.4")
        assert cmd is not None
        assert "torch==2.5.1" in cmd
        assert "cu124" in cmd

    def test_unknown_version(self):
        cmd = get_torch_install_cmd("99.0.0", "12.4")
        assert cmd is None

    def test_unknown_cuda(self):
        cmd = get_torch_install_cmd("2.5.1", "99.9")
        assert cmd is None


# ────────────────────────────────────────────────────────────────
# MatchResult
# ────────────────────────────────────────────────────────────────

class TestMatchResult:
    def test_best_combo_empty(self):
        r = MatchResult()
        assert r.best_combo is None

    def test_best_combo_selects_highest(self):
        r = MatchResult(combo_matches=[
            ComboMatch(name="a", torch_version="2.5.1", cuda_tag="cu121",
                       python_versions=["3.10"], packages={}, score=5.0),
            ComboMatch(name="b", torch_version="2.5.1", cuda_tag="cu124",
                       python_versions=["3.10"], packages={}, score=15.0),
        ])
        assert r.best_combo is not None
        assert r.best_combo.name == "b"
