"""Tests for the report-env command."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from rich.console import Console

from reproduce_helper.commands.report_cmd import run_report
from reproduce_helper.scanner.hardware_detector import HardwareReport, GPUInfo


@pytest.fixture
def console():
    return Console(quiet=True)


def _make_hw(
    gpus=None,
    driver="535.129.03",
    max_cuda="12.2",
    python="3.10.12",
    torch="2.1.0",
    gcc="11.4.0",
) -> HardwareReport:
    if gpus is None:
        gpus = [GPUInfo(name="NVIDIA A100", memory_mib=81920, compute_capability="8.0")]
    return HardwareReport(
        gpus=gpus,
        driver_version=driver,
        max_supported_cuda=max_cuda,
        python_version=python,
        torch_version=torch,
        gcc_version=gcc,
    )


class TestRunReport:
    @patch("reproduce_helper.commands.report_cmd.detect_hardware")
    def test_returns_dict(self, mock_hw, console):
        mock_hw.return_value = _make_hw()
        info = run_report(console)
        assert isinstance(info, dict)
        assert info["has_gpu"] is True
        assert info["driver_version"] == "535.129.03"

    @patch("reproduce_helper.commands.report_cmd.detect_hardware")
    def test_gpu_info_populated(self, mock_hw, console):
        mock_hw.return_value = _make_hw()
        info = run_report(console)
        assert len(info["gpus"]) == 1
        assert info["gpus"][0]["name"] == "NVIDIA A100"
        assert info["gpus"][0]["memory_mib"] == 81920

    @patch("reproduce_helper.commands.report_cmd.detect_hardware")
    def test_no_gpu(self, mock_hw, console):
        mock_hw.return_value = _make_hw(gpus=[], driver="", max_cuda="")
        info = run_report(console)
        assert info["has_gpu"] is False
        assert len(info["gpus"]) == 0

    @patch("reproduce_helper.commands.report_cmd.detect_hardware")
    def test_no_torch(self, mock_hw, console):
        mock_hw.return_value = _make_hw(torch=None)
        info = run_report(console)
        assert info["torch_version"] is None

    @patch("reproduce_helper.commands.report_cmd.detect_hardware")
    def test_multiple_gpus(self, mock_hw, console):
        gpus = [
            GPUInfo(name="NVIDIA A100", memory_mib=81920, compute_capability="8.0"),
            GPUInfo(name="NVIDIA A100", memory_mib=81920, compute_capability="8.0"),
            GPUInfo(name="NVIDIA A100", memory_mib=81920, compute_capability="8.0"),
            GPUInfo(name="NVIDIA A100", memory_mib=81920, compute_capability="8.0"),
        ]
        mock_hw.return_value = _make_hw(gpus=gpus)
        info = run_report(console)
        assert len(info["gpus"]) == 4

    @patch("reproduce_helper.commands.report_cmd.detect_hardware")
    def test_all_fields_present(self, mock_hw, console):
        mock_hw.return_value = _make_hw()
        info = run_report(console)
        required_keys = {"gpus", "driver_version", "max_cuda_version",
                         "python_version", "torch_version", "gcc_version", "has_gpu"}
        assert required_keys.issubset(info.keys())
