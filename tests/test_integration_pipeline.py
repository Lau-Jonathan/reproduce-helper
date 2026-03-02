"""Integration tests for scan + generate commands with strict/resolve mode.

These tests mock hardware detection and PyPI calls to test the full
pipeline without network access.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch, MagicMock, AsyncMock

import pytest
from rich.console import Console

from reproduce_helper.commands.scan_cmd import run_scan
from reproduce_helper.commands.generate_cmd import run_generate
from reproduce_helper.scanner.hardware_detector import HardwareReport, GPUInfo
from reproduce_helper.resolver.pypi_resolver import ResolvedVersion
from reproduce_helper.resolver.time_anchor import TimeAnchor


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def console():
    return Console(quiet=True)


def _fake_hw() -> HardwareReport:
    return HardwareReport(
        gpus=[GPUInfo(name="NVIDIA A100", memory_mib=81920, compute_capability="8.0")],
        driver_version="535.129.03",
        max_supported_cuda="12.2",
        python_version="3.10.12",
        torch_version="2.1.0",
        gcc_version="11.4.0",
    )


@pytest.fixture
def project_dir(tmp_path):
    """A minimal ML project with requirements.txt and a .py file."""
    req = tmp_path / "requirements.txt"
    req.write_text(
        "torch==2.1.0\n"
        "transformers>=4.30\n"
        "numpy>=1.24\n"
        "accelerate\n"
        "datasets\n"
    )
    main_py = tmp_path / "train.py"
    main_py.write_text(
        "import torch\n"
        "import transformers\n"
        "import numpy as np\n"
        "import accelerate\n"
        "import datasets\n"
    )
    return tmp_path


@pytest.fixture
def cuda_project_dir(tmp_path):
    """A project that uses flash-attn."""
    req = tmp_path / "requirements.txt"
    req.write_text(
        "torch==2.1.0\n"
        "flash-attn>=2.3\n"
        "transformers>=4.30\n"
    )
    main_py = tmp_path / "model.py"
    main_py.write_text(
        "import torch\n"
        "from flash_attn import flash_attn_func\n"
        "import transformers\n"
    )
    return tmp_path


def _make_resolved(pkg: str, ver: str, reason: str = "best match") -> ResolvedVersion:
    return ResolvedVersion(
        package=pkg,
        resolved_version=ver,
        reason=reason,
    )


# ── scan_cmd non-strict tests (regression) ───────────────────────────────────

class TestScanNonStrict:
    @patch("reproduce_helper.commands.scan_cmd.detect_hardware")
    def test_basic_scan(self, mock_hw, console, project_dir):
        mock_hw.return_value = _fake_hw()
        result = run_scan(str(project_dir), console)

        assert result["project"] == str(project_dir)
        assert "requirements.txt" in result["config_files"]
        assert len(result["deps"]["core"]) >= 4  # torch + transformers + numpy + accelerate
        assert "time_anchor" not in result  # not in strict mode
        assert "resolved_versions" not in result

    @patch("reproduce_helper.commands.scan_cmd.detect_hardware")
    def test_returns_hardware_info(self, mock_hw, console, project_dir):
        mock_hw.return_value = _fake_hw()
        result = run_scan(str(project_dir), console)
        assert result["hardware"]["python"] == "3.10.12"
        assert result["hardware"]["max_cuda"] == "12.2"


# ── scan_cmd strict tests ────────────────────────────────────────────────────

class TestScanStrict:
    @patch("reproduce_helper.commands.scan_cmd.resolve_batch")
    @patch("reproduce_helper.commands.scan_cmd.estimate_time_anchor")
    @patch("reproduce_helper.commands.scan_cmd.detect_hardware")
    def test_strict_integrates_time_anchor(self, mock_hw, mock_anchor,
                                            mock_resolve, console, project_dir):
        mock_hw.return_value = _fake_hw()
        mock_anchor.return_value = TimeAnchor(
            earliest=datetime(2024, 1, 1, tzinfo=timezone.utc),
            latest=datetime(2024, 6, 15, tzinfo=timezone.utc),
            confidence="high",
            sources=["git-log"],
        )

        async def fake_resolve(*a, **kw):
            return [
                _make_resolved("transformers", "4.35.0"),
                _make_resolved("numpy", "1.24.4"),
                _make_resolved("accelerate", "0.25.0"),
                _make_resolved("datasets", "2.16.0"),
            ]
        mock_resolve.side_effect = fake_resolve

        result = run_scan(str(project_dir), console, strict=True)

        assert "time_anchor" in result
        assert result["time_anchor"]["confidence"] == "high"
        assert "resolved_versions" in result
        assert len(result["resolved_versions"]) >= 3

        # Check that resolved versions have data
        by_pkg = {r["package"]: r for r in result["resolved_versions"]}
        assert by_pkg["transformers"]["version"] == "4.35.0"
        assert by_pkg["numpy"]["version"] == "1.24.4"

    @patch("reproduce_helper.commands.scan_cmd.resolve_batch")
    @patch("reproduce_helper.commands.scan_cmd.estimate_time_anchor")
    @patch("reproduce_helper.commands.scan_cmd.detect_hardware")
    def test_strict_with_dev_date_override(self, mock_hw, mock_anchor,
                                            mock_resolve, console, project_dir):
        mock_hw.return_value = _fake_hw()

        async def fake_resolve(*a, **kw):
            return [_make_resolved("transformers", "4.30.0")]
        mock_resolve.side_effect = fake_resolve

        result = run_scan(str(project_dir), console, strict=True,
                         dev_date="2024-03-01")

        assert result["time_anchor"]["sources"] == ["user-override"]
        # estimate_time_anchor should NOT be called when user provides date
        mock_anchor.assert_not_called()

    @patch("reproduce_helper.commands.scan_cmd.resolve_batch")
    @patch("reproduce_helper.commands.scan_cmd.estimate_time_anchor")
    @patch("reproduce_helper.commands.scan_cmd.detect_hardware")
    def test_strict_no_time_constraint(self, mock_hw, mock_anchor,
                                        mock_resolve, console, project_dir):
        mock_hw.return_value = _fake_hw()

        async def fake_resolve(*a, **kw):
            return [_make_resolved("transformers", "4.40.0", "latest")]
        mock_resolve.side_effect = fake_resolve

        result = run_scan(str(project_dir), console, strict=True,
                         no_time_constraint=True)

        # Time anchor should be None when --no-time-constraint
        assert result["time_anchor"]["confidence"] is None

    @patch("reproduce_helper.commands.scan_cmd.resolve_batch")
    @patch("reproduce_helper.commands.scan_cmd.estimate_time_anchor")
    @patch("reproduce_helper.commands.scan_cmd.detect_hardware")
    def test_strict_resolve_failure_warns(self, mock_hw, mock_anchor,
                                          mock_resolve, console, project_dir):
        mock_hw.return_value = _fake_hw()
        mock_anchor.return_value = TimeAnchor(
            latest=datetime(2024, 6, 1, tzinfo=timezone.utc),
            confidence="medium",
            sources=["file-mtime"],
        )

        async def fail_resolve(*a, **kw):
            raise ConnectionError("No network")
        mock_resolve.side_effect = fail_resolve

        result = run_scan(str(project_dir), console, strict=True)

        # Should have a warning about resolution failure, not crash
        assert any("resolution failed" in w.lower() or "pypi" in w.lower()
                   for w in result["warnings"])

    @patch("reproduce_helper.commands.scan_cmd.resolve_batch")
    @patch("reproduce_helper.commands.scan_cmd.estimate_time_anchor")
    @patch("reproduce_helper.commands.scan_cmd.detect_hardware")
    def test_strict_invalid_dev_date(self, mock_hw, mock_anchor,
                                      mock_resolve, console, project_dir):
        mock_hw.return_value = _fake_hw()

        async def fake_resolve(*a, **kw):
            return []
        mock_resolve.side_effect = fake_resolve

        result = run_scan(str(project_dir), console, strict=True,
                         dev_date="not-a-date")

        assert any("Invalid" in w for w in result["warnings"])

    @patch("reproduce_helper.commands.scan_cmd.resolve_batch")
    @patch("reproduce_helper.commands.scan_cmd.estimate_time_anchor")
    @patch("reproduce_helper.commands.scan_cmd.detect_hardware")
    def test_strict_cuda_exts_skipped_in_resolve(self, mock_hw, mock_anchor,
                                                   mock_resolve, console,
                                                   cuda_project_dir):
        """CUDA ext packages (flash-attn) should not be sent to PyPI resolver."""
        mock_hw.return_value = _fake_hw()
        mock_anchor.return_value = TimeAnchor(
            latest=datetime(2024, 6, 1, tzinfo=timezone.utc),
            confidence="medium", sources=["git-log"],
        )

        captured_packages = []

        async def capture_resolve(packages, **kw):
            captured_packages.extend(packages)
            return [_make_resolved(p, "1.0.0") for p, _ in packages]
        mock_resolve.side_effect = capture_resolve

        run_scan(str(cuda_project_dir), console, strict=True)

        resolved_names = [p[0].lower() for p in captured_packages]
        assert "flash-attn" not in resolved_names
        assert "torch" not in resolved_names
        # transformers should be resolved
        assert "transformers" in resolved_names


# ── generate_cmd non-strict (regression) ─────────────────────────────────────

class TestGenerateNonStrict:
    @patch("reproduce_helper.commands.generate_cmd.detect_hardware")
    def test_generates_shell_script(self, mock_hw, console, project_dir):
        mock_hw.return_value = _fake_hw()
        run_generate(str(project_dir), console, fmt="shell")

        script = project_dir / ".reproduce" / "install.sh"
        assert script.exists()
        content = script.read_text()
        assert "pip install" in content

    @patch("reproduce_helper.commands.generate_cmd.detect_hardware")
    def test_generates_dockerfile(self, mock_hw, console, project_dir):
        mock_hw.return_value = _fake_hw()
        run_generate(str(project_dir), console, fmt="dockerfile")

        df = project_dir / ".reproduce" / "Dockerfile"
        assert df.exists()
        content = df.read_text()
        assert "FROM" in content


# ── generate_cmd strict ──────────────────────────────────────────────────────

class TestGenerateStrict:
    @patch("reproduce_helper.commands.generate_cmd.resolve_batch")
    @patch("reproduce_helper.commands.generate_cmd.estimate_time_anchor")
    @patch("reproduce_helper.commands.generate_cmd.detect_hardware")
    def test_strict_pins_versions(self, mock_hw, mock_anchor, mock_resolve,
                                   console, project_dir):
        mock_hw.return_value = _fake_hw()
        mock_anchor.return_value = TimeAnchor(
            latest=datetime(2024, 6, 1, tzinfo=timezone.utc),
            confidence="high", sources=["git-log"],
        )

        async def fake_resolve(packages, **kw):
            return [
                _make_resolved("transformers", "4.35.2"),
                _make_resolved("numpy", "1.24.4"),
                _make_resolved("accelerate", "0.25.0"),
                _make_resolved("datasets", "2.16.0"),
            ]
        mock_resolve.side_effect = fake_resolve

        run_generate(str(project_dir), console, fmt="shell", strict=True)

        script = project_dir / ".reproduce" / "install.sh"
        content = script.read_text()
        # Should have pinned versions, not loose specifiers
        assert "transformers==4.35.2" in content
        assert "numpy==1.24.4" in content

    @patch("reproduce_helper.commands.generate_cmd.resolve_batch")
    @patch("reproduce_helper.commands.generate_cmd.estimate_time_anchor")
    @patch("reproduce_helper.commands.generate_cmd.detect_hardware")
    def test_strict_dockerfile_has_pinned(self, mock_hw, mock_anchor,
                                           mock_resolve, console, project_dir):
        mock_hw.return_value = _fake_hw()
        mock_anchor.return_value = TimeAnchor(
            latest=datetime(2024, 6, 1, tzinfo=timezone.utc),
            confidence="high", sources=["git-log"],
        )

        async def fake_resolve(packages, **kw):
            return [_make_resolved("transformers", "4.35.0"),
                    _make_resolved("numpy", "1.24.4"),
                    _make_resolved("accelerate", "0.25.0"),
                    _make_resolved("datasets", "2.16.0")]
        mock_resolve.side_effect = fake_resolve

        run_generate(str(project_dir), console, fmt="dockerfile", strict=True)

        df = project_dir / ".reproduce" / "Dockerfile"
        content = df.read_text()
        assert "transformers==4.35.0" in content

    @patch("reproduce_helper.commands.generate_cmd.resolve_batch")
    @patch("reproduce_helper.commands.generate_cmd.estimate_time_anchor")
    @patch("reproduce_helper.commands.generate_cmd.detect_hardware")
    def test_strict_resolve_failure_falls_back(self, mock_hw, mock_anchor,
                                                mock_resolve, console,
                                                project_dir):
        """If PyPI resolution fails, generate should still produce output
        using the original specifiers."""
        mock_hw.return_value = _fake_hw()
        mock_anchor.return_value = TimeAnchor(
            latest=datetime(2024, 6, 1, tzinfo=timezone.utc),
            confidence="medium", sources=["file-mtime"],
        )

        async def fail(*a, **kw):
            raise ConnectionError("offline")
        mock_resolve.side_effect = fail

        run_generate(str(project_dir), console, fmt="shell", strict=True)

        script = project_dir / ".reproduce" / "install.sh"
        assert script.exists()
        content = script.read_text()
        # Should still have packages (unresolved, with original specs)
        assert "transformers" in content


# ── scan result JSON-serialisable ────────────────────────────────────────────

class TestScanResultSerializable:
    @patch("reproduce_helper.commands.scan_cmd.detect_hardware")
    def test_result_is_json_serializable(self, mock_hw, console, project_dir):
        mock_hw.return_value = _fake_hw()
        result = run_scan(str(project_dir), console)
        # Should not raise
        serialized = json.dumps(result)
        assert '"project"' in serialized

    @patch("reproduce_helper.commands.scan_cmd.resolve_batch")
    @patch("reproduce_helper.commands.scan_cmd.estimate_time_anchor")
    @patch("reproduce_helper.commands.scan_cmd.detect_hardware")
    def test_strict_result_is_json_serializable(self, mock_hw, mock_anchor,
                                                  mock_resolve, console,
                                                  project_dir):
        mock_hw.return_value = _fake_hw()
        mock_anchor.return_value = TimeAnchor(
            latest=datetime(2024, 6, 1, tzinfo=timezone.utc),
            confidence="high", sources=["git-log"],
        )

        async def fake_resolve(packages, **kw):
            return [_make_resolved(p, "1.0.0") for p, _ in packages]
        mock_resolve.side_effect = fake_resolve

        result = run_scan(str(project_dir), console, strict=True)
        serialized = json.dumps(result)
        assert '"resolved_versions"' in serialized
