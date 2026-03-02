"""Tests for the diagnose command."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from rich.console import Console

from reproduce_helper.commands.diagnose_cmd import run_diagnose
from reproduce_helper.diagnoser.error_diagnoser import DiagnosisReport


@pytest.fixture
def console():
    """Quiet Rich console for testing."""
    return Console(quiet=True)


@pytest.fixture
def tmp_log(tmp_path):
    """Helper to write a temporary log file."""
    def _write(content: str) -> str:
        p = tmp_path / "error.log"
        p.write_text(content)
        return str(p)
    return _write


class TestDiagnoseCmd:
    def test_empty_log_returns_empty_report(self, console, tmp_log):
        path = tmp_log("")
        report = run_diagnose(path, console)
        assert isinstance(report, DiagnosisReport)
        assert len(report.diagnoses) == 0

    def test_cuda_oom_detected(self, console, tmp_log):
        path = tmp_log("CUDA out of memory. Tried to allocate 2.00 GiB")
        report = run_diagnose(path, console)
        assert report.has_errors
        assert any(d.pattern_name == "cuda_oom" for d in report.diagnoses)

    def test_multiple_errors(self, console, tmp_log):
        path = tmp_log(
            "CUDA out of memory. Tried to allocate 1.00 GiB\n"
            "ModuleNotFoundError: No module named 'transformers'\n"
        )
        report = run_diagnose(path, console)
        assert len(report.diagnoses) >= 2

    def test_returns_report_for_warnings(self, console, tmp_log):
        path = tmp_log("--no-build-isolation might help")
        report = run_diagnose(path, console)
        assert any(d.severity == "warning" for d in report.diagnoses)

    def test_use_llm_flag_accepted(self, console, tmp_log):
        path = tmp_log("CustomError: something")
        # Should not raise even with use_llm=True (LLM not yet implemented)
        report = run_diagnose(path, console, use_llm=True)
        assert isinstance(report, DiagnosisReport)

    def test_large_log_file(self, console, tmp_log):
        # Generate a big log
        lines = ["pip installing package..."] * 1000
        lines.append("ModuleNotFoundError: No module named 'scipy'")
        path = tmp_log("\n".join(lines))
        report = run_diagnose(path, console)
        assert any(d.pattern_name == "module_not_found" for d in report.diagnoses)

    def test_unicode_in_log(self, console, tmp_log):
        path = tmp_log("安装失败！CUDA out of memory. Tried to allocate 3.00 GiB")
        report = run_diagnose(path, console)
        assert any(d.pattern_name == "cuda_oom" for d in report.diagnoses)

    def test_clean_log_no_diagnoses(self, console, tmp_log):
        path = tmp_log("Successfully installed torch-2.1.0\nDone!\n")
        report = run_diagnose(path, console)
        assert len(report.diagnoses) == 0
        assert not report.has_errors
