"""Tests for the export command."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch, MagicMock
import subprocess

import pytest
from rich.console import Console

from reproduce_helper.commands.export_cmd import (
    run_export,
    _freeze_packages,
    _export_requirements,
    _export_conda_yml,
    _export_uv_lock,
)


@pytest.fixture
def console():
    return Console(quiet=True)


@pytest.fixture
def project_dir(tmp_path):
    """A minimal project directory."""
    (tmp_path / "main.py").write_text("import torch\n")
    return tmp_path


# ── _freeze_packages ─────────────────────────────────────────────────────────

class TestFreezePackages:
    @patch("reproduce_helper.commands.export_cmd.subprocess.run")
    def test_returns_pinned_packages(self, mock_run):
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="torch==2.1.0\nnumpy==1.24.0\n",
        )
        pkgs = _freeze_packages()
        assert "torch==2.1.0" in pkgs
        assert "numpy==1.24.0" in pkgs

    @patch("reproduce_helper.commands.export_cmd.subprocess.run")
    def test_filters_non_pinned_lines(self, mock_run):
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="torch==2.1.0\n-e /some/path\ngit+https://...\n",
        )
        pkgs = _freeze_packages()
        assert len(pkgs) == 1
        assert pkgs[0] == "torch==2.1.0"

    @patch("reproduce_helper.commands.export_cmd.subprocess.run")
    def test_returns_empty_on_failure(self, mock_run):
        mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="error")
        pkgs = _freeze_packages()
        assert pkgs == []

    @patch("reproduce_helper.commands.export_cmd.subprocess.run",
           side_effect=FileNotFoundError)
    def test_returns_empty_when_pip_missing(self, mock_run):
        pkgs = _freeze_packages()
        assert pkgs == []


# ── _export_requirements ─────────────────────────────────────────────────────

class TestExportRequirements:
    @patch("reproduce_helper.commands.export_cmd._freeze_packages",
           return_value=["torch==2.1.0", "numpy==1.24.0"])
    def test_writes_requirements_file(self, mock_freeze, console, tmp_path):
        path = _export_requirements(tmp_path, console)
        assert path.exists()
        content = path.read_text()
        assert "torch==2.1.0" in content
        assert "numpy==1.24.0" in content
        assert "reproduce-helper" in content  # comment header

    @patch("reproduce_helper.commands.export_cmd._freeze_packages", return_value=[])
    def test_writes_even_if_empty(self, mock_freeze, console, tmp_path):
        path = _export_requirements(tmp_path, console)
        assert path.exists()


# ── _export_conda_yml ────────────────────────────────────────────────────────

class TestExportCondaYml:
    @patch("reproduce_helper.commands.export_cmd.subprocess.run")
    def test_exports_conda_env(self, mock_run, console, tmp_path):
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="name: base\ndependencies:\n  - python=3.10\n",
        )
        path = _export_conda_yml(tmp_path, console)
        assert path.name == "environment-lock.yml"
        assert "python=3.10" in path.read_text()

    @patch("reproduce_helper.commands.export_cmd.subprocess.run",
           side_effect=FileNotFoundError)
    @patch("reproduce_helper.commands.export_cmd._freeze_packages",
           return_value=["torch==2.1.0"])
    def test_falls_back_to_pip_freeze(self, mock_freeze, mock_run, console, tmp_path):
        path = _export_conda_yml(tmp_path, console)
        assert path.name == "requirements-lock.txt"


# ── _export_uv_lock ─────────────────────────────────────────────────────────

class TestExportUvLock:
    @patch("reproduce_helper.commands.export_cmd.subprocess.run")
    def test_exports_uv_freeze(self, mock_run, console, tmp_path):
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="torch==2.1.0\nnumpy==1.24.0\n",
        )
        path = _export_uv_lock(tmp_path, console)
        assert path.name == "uv-freeze.txt"
        assert "torch==2.1.0" in path.read_text()

    @patch("reproduce_helper.commands.export_cmd.subprocess.run",
           side_effect=FileNotFoundError)
    @patch("reproduce_helper.commands.export_cmd._freeze_packages",
           return_value=["torch==2.1.0"])
    def test_falls_back_to_pip_freeze(self, mock_freeze, mock_run, console, tmp_path):
        path = _export_uv_lock(tmp_path, console)
        assert path.name == "requirements-lock.txt"


# ── run_export integration ───────────────────────────────────────────────────

class TestRunExport:
    @patch("reproduce_helper.commands.export_cmd._freeze_packages",
           return_value=["torch==2.1.0"])
    def test_export_requirements(self, mock_freeze, console, project_dir):
        result = run_export(str(project_dir), console, fmt="requirements")
        assert result is not None
        assert result.exists()
        assert (project_dir / ".reproduce" / "requirements-lock.txt").exists()

    @patch("reproduce_helper.commands.export_cmd._freeze_packages",
           return_value=["torch==2.1.0"])
    @patch("reproduce_helper.commands.export_cmd.detect_hardware")
    def test_export_dockerfile(self, mock_hw, mock_freeze, console, project_dir):
        from reproduce_helper.scanner.hardware_detector import HardwareReport
        mock_hw.return_value = HardwareReport(
            gpus=[], driver_version="", max_supported_cuda="",
            python_version="3.10.12", torch_version="", gcc_version="",
        )
        result = run_export(str(project_dir), console, fmt="dockerfile")
        assert result is not None
        assert result.exists()
        assert "FROM" in result.read_text()

    def test_unknown_format(self, console, project_dir):
        result = run_export(str(project_dir), console, fmt="unknown-format")
        assert result is None
