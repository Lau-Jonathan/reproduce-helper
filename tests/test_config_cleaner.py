"""Tests for reproduce_helper.scanner.config_cleaner."""

from __future__ import annotations

import pytest

from reproduce_helper.scanner.config_parser import ParsedDep
from reproduce_helper.scanner.config_cleaner import (
    CleanResult,
    clean_dependencies,
    _normalize_name,
    SYSTEM_PKG_BLOCKLIST,
    NVIDIA_PKG_PREFIXES,
    META_PKG_BLOCKLIST,
)


# ────────────────────────────────────────────────────────────────
# _normalize_name
# ────────────────────────────────────────────────────────────────

class TestNormalizeName:
    def test_lowercase(self):
        assert _normalize_name("Torch") == "torch"

    def test_underscore_to_dash(self):
        assert _normalize_name("flash_attn") == "flash-attn"

    def test_already_normalized(self):
        assert _normalize_name("numpy") == "numpy"

    def test_mixed(self):
        assert _normalize_name("Mamba_SSM") == "mamba-ssm"


# ────────────────────────────────────────────────────────────────
# System package removal
# ────────────────────────────────────────────────────────────────

class TestSystemPackageRemoval:
    def test_dbus_removed(self):
        deps = [ParsedDep(name="dbus-python", specifier="==1.3.2")]
        result = clean_dependencies(deps)
        assert len(result.removed_system) == 1
        assert result.core_deps == []

    def test_pygobject_removed(self):
        deps = [ParsedDep(name="PyGObject", specifier="==3.42")]
        result = clean_dependencies(deps)
        assert len(result.removed_system) == 1

    def test_normal_package_kept(self):
        deps = [ParsedDep(name="numpy", specifier=">=1.24")]
        result = clean_dependencies(deps)
        assert len(result.core_deps) == 1
        assert result.total_removed == 0


# ────────────────────────────────────────────────────────────────
# Nvidia package removal
# ────────────────────────────────────────────────────────────────

class TestNvidiaPackageRemoval:
    def test_nvidia_cublas_removed(self):
        deps = [ParsedDep(name="nvidia-cublas-cu12", specifier="==12.1")]
        result = clean_dependencies(deps)
        assert len(result.removed_nvidia) == 1

    def test_nvidia_nccl_removed(self):
        deps = [ParsedDep(name="nccl", specifier="==2.18")]
        result = clean_dependencies(deps)
        assert len(result.removed_nvidia) == 1

    def test_triton_removed(self):
        deps = [ParsedDep(name="triton", specifier="==2.1.0")]
        result = clean_dependencies(deps)
        assert len(result.removed_nvidia) == 1

    def test_cuda_python_removed(self):
        deps = [ParsedDep(name="cuda-python", specifier="==12.0")]
        result = clean_dependencies(deps)
        assert len(result.removed_nvidia) == 1


# ────────────────────────────────────────────────────────────────
# Meta / build tool removal
# ────────────────────────────────────────────────────────────────

class TestMetaPackageRemoval:
    def test_pip_removed(self):
        deps = [ParsedDep(name="pip", specifier="==23.0")]
        result = clean_dependencies(deps)
        assert len(result.removed_meta) == 1

    def test_setuptools_removed(self):
        deps = [ParsedDep(name="setuptools", specifier="==68.0")]
        result = clean_dependencies(deps)
        assert len(result.removed_meta) == 1

    def test_wheel_removed(self):
        deps = [ParsedDep(name="wheel", specifier="==0.40")]
        result = clean_dependencies(deps)
        assert len(result.removed_meta) == 1

    def test_pkg_resources_removed(self):
        deps = [ParsedDep(name="pkg-resources", specifier="==0.0.0")]
        result = clean_dependencies(deps)
        assert len(result.removed_meta) == 1

    def test_certifi_removed(self):
        deps = [ParsedDep(name="certifi", specifier="==2023.7")]
        result = clean_dependencies(deps)
        assert len(result.removed_meta) == 1


# ────────────────────────────────────────────────────────────────
# Commented deps
# ────────────────────────────────────────────────────────────────

class TestCommentedDeps:
    def test_commented_dep_separated(self):
        deps = [
            ParsedDep(name="torch", specifier="==2.0", is_commented=True),
            ParsedDep(name="numpy", specifier=">=1.24"),
        ]
        result = clean_dependencies(deps)
        assert len(result.commented_deps) == 1
        assert result.commented_deps[0].name == "torch"
        assert len(result.core_deps) == 1
        assert result.core_deps[0].name == "numpy"


# ────────────────────────────────────────────────────────────────
# Indirect deps (import-based filtering)
# ────────────────────────────────────────────────────────────────

class TestIndirectDeps:
    def test_without_import_data_keeps_all(self):
        """When imported_names is None, no indirect filtering."""
        deps = [
            ParsedDep(name="numpy"),
            ParsedDep(name="charset-normalizer"),
        ]
        result = clean_dependencies(deps, imported_names=None)
        assert len(result.core_deps) == 2
        assert len(result.removed_indirect) == 0

    def test_with_import_data_removes_unimported(self):
        deps = [
            ParsedDep(name="numpy"),
            ParsedDep(name="charset-normalizer"),
            ParsedDep(name="idna"),
        ]
        imported = {"numpy"}
        result = clean_dependencies(deps, imported_names=imported)
        assert len(result.core_deps) == 1
        assert result.core_deps[0].name == "numpy"
        assert len(result.removed_indirect) == 2


# ────────────────────────────────────────────────────────────────
# Mixed / Integration
# ────────────────────────────────────────────────────────────────

class TestMixedCleaning:
    def test_full_pip_freeze_cleanup(self):
        """Simulate cleaning a pip freeze dump."""
        deps = [
            # Core deps
            ParsedDep(name="torch", specifier="==2.1.0"),
            ParsedDep(name="numpy", specifier="==1.24.1"),
            ParsedDep(name="transformers", specifier="==4.35.0"),
            # System
            ParsedDep(name="dbus-python", specifier="==1.3.2"),
            ParsedDep(name="PyGObject", specifier="==3.42"),
            # Nvidia
            ParsedDep(name="nvidia-cublas-cu12", specifier="==12.1"),
            ParsedDep(name="nvidia-cuda-nvrtc-cu12", specifier="==12.1"),
            ParsedDep(name="triton", specifier="==2.1.0"),
            # Meta
            ParsedDep(name="pip", specifier="==23.0"),
            ParsedDep(name="setuptools", specifier="==68.0"),
            ParsedDep(name="wheel", specifier="==0.40"),
            # Commented
            ParsedDep(name="flash-attn", specifier="==2.3", is_commented=True),
        ]
        result = clean_dependencies(deps)

        core_names = {d.name for d in result.core_deps}
        assert core_names == {"torch", "numpy", "transformers"}
        assert len(result.removed_system) == 2
        assert len(result.removed_nvidia) == 3
        assert len(result.removed_meta) == 3
        assert len(result.commented_deps) == 1
        assert result.total_removed == 8

    def test_total_removed_counts_correctly(self):
        deps = [
            ParsedDep(name="pip"),
            ParsedDep(name="dbus-python"),
            ParsedDep(name="nvidia-cublas-cu12"),
        ]
        result = clean_dependencies(deps)
        assert result.total_removed == 3
        assert result.core_deps == []

    def test_indirect_with_other_removals(self):
        """Indirect filtering should work alongside blocklist filtering."""
        deps = [
            ParsedDep(name="torch"),                   # imported → keep
            ParsedDep(name="charset-normalizer"),       # not imported → indirect
            ParsedDep(name="nvidia-cublas-cu12"),       # nvidia → removed before indirect check
            ParsedDep(name="pip"),                      # meta → removed before indirect check
        ]
        imported = {"torch"}
        result = clean_dependencies(deps, imported_names=imported)
        assert len(result.core_deps) == 1
        assert result.core_deps[0].name == "torch"
        assert len(result.removed_nvidia) == 1
        assert len(result.removed_meta) == 1
        assert len(result.removed_indirect) == 1
