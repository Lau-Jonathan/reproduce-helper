"""Grey (canary/smoke) tests — simulate real-world production workflows.

These tests mock external dependencies (hardware, network, filesystem) to
exercise the full pipeline: scan → generate → diagnose in realistic scenarios.

Scenario categories:
  A. Project archetypes (transformer, SSM/mamba, diffusion, minimal)
  B. GPU hardware variants (A100, V100, RTX 3090/4090, no GPU)
  C. Failure & edge-case scenarios
  D. Strict-mode + time-anchor workflows
  E. End-to-end user journeys
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from unittest.mock import patch
from datetime import datetime, timezone

import pytest

from reproduce_helper.scanner.hardware_detector import HardwareReport, GPUInfo
from reproduce_helper.resolver.time_anchor import TimeAnchor
from reproduce_helper.resolver.pypi_resolver import ResolvedVersion
from reproduce_helper.commands.scan_cmd import run_scan
from reproduce_helper.commands.generate_cmd import run_generate
from reproduce_helper.commands.diagnose_cmd import run_diagnose

from rich.console import Console
import io


# ── Helpers ──────────────────────────────────────────────────────────────────

def _con() -> Console:
    return Console(file=io.StringIO(), width=120)


def _hw(
    gpu_name: str = "NVIDIA GeForce RTX 4090",
    gpu_memory: int = 24564,
    compute: str = "8.9",
    driver: str = "535.129.03",
    max_cuda: str = "12.2",
    python: str = "3.10.12",
    gpu_count: int = 1,
) -> HardwareReport:
    gpus = [
        GPUInfo(name=gpu_name, memory_mib=gpu_memory,
                compute_capability=compute)
        for _ in range(gpu_count)
    ]
    return HardwareReport(
        gpus=gpus, driver_version=driver, max_supported_cuda=max_cuda,
        python_version=python, torch_version="not installed",
        gcc_version="11.4.0",
    )


# GPU presets
HW_A100 = lambda: _hw("NVIDIA A100 80GB PCIe", 81920, "8.0", "535.129.03", "12.2")
HW_V100 = lambda: _hw("Tesla V100-SXM2-32GB", 32768, "7.0", "470.199.02", "11.4")
HW_RTX3090 = lambda: _hw("NVIDIA GeForce RTX 3090", 24576, "8.6", "525.125.06", "12.0")
HW_RTX4090 = lambda: _hw()
HW_NO_GPU = lambda: HardwareReport(
    gpus=[], driver_version="", max_supported_cuda="",
    python_version="3.10.12", torch_version="not installed", gcc_version="11.4.0",
)

PATCH_HW = "reproduce_helper.commands.scan_cmd.detect_hardware"
PATCH_ANCHOR = "reproduce_helper.commands.scan_cmd.estimate_time_anchor"
PATCH_RESOLVE = "reproduce_helper.commands.scan_cmd.resolve_batch"


def _proj(tmp_path: Path, files: dict[str, str]) -> Path:
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(content))
    return tmp_path


def _anchor(y=2023, m1=6, m2=9) -> TimeAnchor:
    return TimeAnchor(
        earliest=datetime(y, m1, 1, tzinfo=timezone.utc),
        latest=datetime(y, m2, 1, tzinfo=timezone.utc),
        confidence="high",
        sources=["git"],
    )


# ═══════════════════════════════════════════════════════════════════════════
# A. PROJECT ARCHETYPE SCENARIOS
# ═══════════════════════════════════════════════════════════════════════════

class TestTransformerProject:
    """HuggingFace transformer repo with flash-attn."""

    @pytest.fixture
    def proj(self, tmp_path):
        return _proj(tmp_path, {
            "requirements.txt": "torch>=2.0\ntransformers==4.36.0\nflash-attn>=2.3.0\nwandb\n",
            "train.py": "import torch\nfrom flash_attn import flash_attn_func\nimport wandb\n",
        })

    @patch(PATCH_HW)
    def test_scan_detects_flash_attn(self, mock_hw, proj):
        mock_hw.return_value = HW_A100()
        result = run_scan(str(proj), _con())
        assert "flash-attn" in result["cuda_extensions"]

    @patch(PATCH_HW)
    def test_generate_includes_flash_attn(self, mock_hw, proj):
        mock_hw.return_value = HW_A100()
        run_generate(str(proj), _con(), fmt="script")
        script = (proj / ".reproduce" / "install.sh").read_text()
        assert "flash-attn" in script
        assert "torch" in script


class TestMambaSSMProject:
    """SSM model with mamba-ssm + causal-conv1d via ## comments in requirements.txt."""

    @pytest.fixture
    def proj(self, tmp_path):
        return _proj(tmp_path, {
            "requirements.txt": """\
                torch==2.1.0
                einops
                ## mamba-ssm==1.2.2
                ## causal-conv1d==1.2.0
            """,
            "model.py": "import torch\nfrom mamba_ssm import Mamba\n",
        })

    @patch(PATCH_HW)
    def test_scan_finds_commented_deps(self, mock_hw, proj):
        mock_hw.return_value = HW_RTX4090()
        result = run_scan(str(proj), _con())
        commented = result["deps"]["commented"]
        # commented is a flat list of package name strings
        assert "mamba-ssm" in commented
        assert "causal-conv1d" in commented

    @patch(PATCH_HW)
    def test_generate_has_torch(self, mock_hw, proj):
        mock_hw.return_value = HW_RTX4090()
        run_generate(str(proj), _con(), fmt="script")
        script = (proj / ".reproduce" / "install.sh").read_text()
        # commented deps are excluded from install by design; torch is present
        assert "torch" in script


class TestDiffusionProject:
    """Diffusion model with xformers."""

    @pytest.fixture
    def proj(self, tmp_path):
        return _proj(tmp_path, {
            "requirements.txt": "torch>=2.0\ndiffusers==0.24.0\nxformers>=0.0.22\nnumpy\n",
            "gen.py": "import torch\nimport xformers\n",
        })

    @patch(PATCH_HW)
    def test_scan_detects_xformers(self, mock_hw, proj):
        mock_hw.return_value = HW_RTX3090()
        result = run_scan(str(proj), _con())
        assert "xformers" in result["cuda_extensions"]

    @patch(PATCH_HW)
    def test_generate_dockerfile(self, mock_hw, proj):
        mock_hw.return_value = HW_RTX3090()
        run_generate(str(proj), _con(), fmt="dockerfile")
        df = (proj / ".reproduce" / "Dockerfile").read_text()
        assert "nvidia/cuda" in df
        assert "pip install" in df


class TestMinimalSetupPy:
    """Project with only setup.py."""

    @pytest.fixture
    def proj(self, tmp_path):
        return _proj(tmp_path, {
            "setup.py": """\
                from setuptools import setup
                setup(
                    name="my-model",
                    install_requires=["torch>=1.12", "numpy", "scipy>=1.7"],
                )
            """,
            "model.py": "import torch\nimport numpy\n",
        })

    @patch(PATCH_HW)
    def test_setup_py_deps_parsed(self, mock_hw, proj):
        mock_hw.return_value = HW_RTX4090()
        result = run_scan(str(proj), _con())
        names = [d["name"] for d in result["deps"]["core"]]
        assert "torch" in names
        assert "numpy" in names


# ═══════════════════════════════════════════════════════════════════════════
# B. GPU HARDWARE VARIANTS
# ═══════════════════════════════════════════════════════════════════════════

class TestCrossGPU:
    @pytest.fixture
    def proj(self, tmp_path):
        return _proj(tmp_path, {
            "requirements.txt": "torch>=2.0\nflash-attn>=2.3.0\n",
            "t.py": "import torch\nfrom flash_attn import flash_attn_func\n",
        })

    @patch(PATCH_HW)
    def test_a100(self, mock_hw, proj):
        mock_hw.return_value = HW_A100()
        result = run_scan(str(proj), _con())
        assert result["hardware"]["max_cuda"] == "12.2"
        assert result["hardware"]["gpus"][0]["compute"] == "8.0"

    @patch(PATCH_HW)
    def test_v100(self, mock_hw, proj):
        mock_hw.return_value = HW_V100()
        result = run_scan(str(proj), _con())
        assert result["hardware"]["max_cuda"] == "11.4"
        assert result["hardware"]["gpus"][0]["compute"] == "7.0"

    @patch(PATCH_HW)
    def test_no_gpu(self, mock_hw, proj):
        mock_hw.return_value = HW_NO_GPU()
        result = run_scan(str(proj), _con())
        assert result["hardware"]["gpus"] == []
        names = [d["name"] for d in result["deps"]["core"]]
        assert "torch" in names

    @patch(PATCH_HW)
    def test_multi_gpu(self, mock_hw, proj):
        mock_hw.return_value = _hw(
            "NVIDIA A100 80GB PCIe", 81920, "8.0",
            "535.129.03", "12.2", gpu_count=4,
        )
        result = run_scan(str(proj), _con())
        assert len(result["hardware"]["gpus"]) == 4


# ═══════════════════════════════════════════════════════════════════════════
# C. EDGE CASES
# ═══════════════════════════════════════════════════════════════════════════

class TestEmptyProject:
    @patch(PATCH_HW)
    def test_no_crash(self, mock_hw, tmp_path):
        mock_hw.return_value = HW_RTX4090()
        result = run_scan(str(tmp_path), _con())
        assert result["deps"]["core"] == []

    @patch(PATCH_HW)
    def test_generates_minimal_script(self, mock_hw, tmp_path):
        mock_hw.return_value = HW_RTX4090()
        run_generate(str(tmp_path), _con(), fmt="script")
        script = (tmp_path / ".reproduce" / "install.sh").read_text()
        assert "#!/usr/bin/env bash" in script
        assert "pip install --upgrade pip" in script


class TestConflictingVersions:
    @pytest.fixture
    def proj(self, tmp_path):
        return _proj(tmp_path, {
            "requirements.txt": "torch==2.0.0\nnumpy==1.24\n",
            "environment.yml": """\
                name: env
                dependencies:
                  - pip:
                    - torch==2.1.0
                    - numpy==1.25
            """,
            "main.py": "import torch\nimport numpy\n",
        })

    @patch(PATCH_HW)
    def test_collects_both_sources(self, mock_hw, proj):
        mock_hw.return_value = HW_RTX4090()
        result = run_scan(str(proj), _con())
        names = [d["name"] for d in result["deps"]["core"]]
        assert "torch" in names


class TestPyprojectOnly:
    @pytest.fixture
    def proj(self, tmp_path):
        return _proj(tmp_path, {
            "pyproject.toml": """\
                [build-system]
                requires = ["setuptools"]
                build-backend = "setuptools.backends._legacy:_Backend"

                [project]
                name = "my-model"
                dependencies = [
                    "torch>=2.0",
                    "transformers>=4.30",
                    "bitsandbytes>=0.40",
                ]
            """,
            "src/model.py": "import torch\nimport transformers\nimport bitsandbytes\n",
        })

    @patch(PATCH_HW)
    def test_deps_parsed(self, mock_hw, proj):
        mock_hw.return_value = HW_RTX4090()
        result = run_scan(str(proj), _con())
        names = [d["name"] for d in result["deps"]["core"]]
        assert "torch" in names
        assert "transformers" in names

    @patch(PATCH_HW)
    def test_bitsandbytes_is_cuda_ext(self, mock_hw, proj):
        mock_hw.return_value = HW_RTX4090()
        result = run_scan(str(proj), _con())
        assert "bitsandbytes" in result["cuda_extensions"]


# ═══════════════════════════════════════════════════════════════════════════
# D. STRICT MODE + TIME-ANCHOR
# ═══════════════════════════════════════════════════════════════════════════

class TestStrictMode:
    @pytest.fixture
    def proj(self, tmp_path):
        return _proj(tmp_path, {
            "requirements.txt": "numpy>=1.20\nscipy>=1.7\nmatplotlib\n",
            "main.py": "import numpy\nimport scipy\nimport matplotlib\n",
        })

    @patch(PATCH_RESOLVE)
    @patch(PATCH_ANCHOR)
    @patch(PATCH_HW)
    def test_resolves_versions(self, mock_hw, mock_anchor, mock_resolve, proj):
        mock_hw.return_value = HW_RTX4090()
        mock_anchor.return_value = _anchor()
        mock_resolve.return_value = [
            ResolvedVersion(package="numpy", resolved_version="1.24.4", specifier=">=1.20"),
            ResolvedVersion(package="scipy", resolved_version="1.11.4", specifier=">=1.7"),
            ResolvedVersion(package="matplotlib", resolved_version="3.7.5"),
        ]
        result = run_scan(str(proj), _con(), strict=True)
        assert "resolved_versions" in result
        assert len(result["resolved_versions"]) == 3

    @patch(PATCH_RESOLVE)
    @patch(PATCH_ANCHOR)
    @patch(PATCH_HW)
    def test_dev_date_override(self, mock_hw, mock_anchor, mock_resolve, proj):
        mock_hw.return_value = HW_RTX4090()
        mock_anchor.return_value = _anchor(2023, 3, 3)
        mock_resolve.return_value = [
            ResolvedVersion(package="numpy", resolved_version="1.24.2", specifier=">=1.20"),
            ResolvedVersion(package="scipy", resolved_version="1.10.1", specifier=">=1.7"),
            ResolvedVersion(package="matplotlib", resolved_version="3.7.1"),
        ]
        result = run_scan(str(proj), _con(), strict=True, dev_date="2023-03-15")
        assert "time_anchor" in result

    @patch("reproduce_helper.commands.generate_cmd.resolve_batch")
    @patch("reproduce_helper.commands.generate_cmd.estimate_time_anchor")
    @patch("reproduce_helper.commands.generate_cmd.detect_hardware")
    def test_strict_generate_pins(self, mock_hw, mock_anchor, mock_resolve, proj):
        mock_hw.return_value = HW_RTX4090()
        mock_anchor.return_value = _anchor()
        # resolve_batch is async, the generate_cmd wraps it in asyncio.run()
        import asyncio
        mock_resolve.return_value = [
            ResolvedVersion(package="numpy", resolved_version="1.24.4", specifier=">=1.20"),
            ResolvedVersion(package="scipy", resolved_version="1.11.4", specifier=">=1.7"),
            ResolvedVersion(package="matplotlib", resolved_version="3.7.5"),
        ]
        run_generate(str(proj), _con(), fmt="script", strict=True)
        script = (proj / ".reproduce" / "install.sh").read_text()
        assert "numpy==1.24.4" in script
        assert "scipy==1.11.4" in script
        assert "matplotlib==3.7.5" in script


# ═══════════════════════════════════════════════════════════════════════════
# E. END-TO-END JOURNEYS
# ═══════════════════════════════════════════════════════════════════════════

class TestFullJourney:
    """scan → generate → simulate error → diagnose."""

    @pytest.fixture
    def proj(self, tmp_path):
        return _proj(tmp_path, {
            "requirements.txt": "torch>=2.0\nflash-attn>=2.3.0\ntransformers==4.36.0\n",
            "train.py": "import torch\nfrom flash_attn import flash_attn_func\n",
        })

    @patch(PATCH_HW)
    def test_scan_generate_diagnose(self, mock_hw, proj, tmp_path):
        mock_hw.return_value = HW_A100()

        # 1. Scan
        result = run_scan(str(proj), _con())
        assert "hardware" in result
        names = [d["name"] for d in result["deps"]["core"]]
        assert "torch" in names

        # 2. Generate
        run_generate(str(proj), _con(), fmt="script")
        script_path = proj / ".reproduce" / "install.sh"
        assert script_path.exists()

        # 3. Simulate OOM error
        err = tmp_path / "error.log"
        err.write_text("RuntimeError: CUDA out of memory. Tried to allocate 8.00 GiB\n")

        # 4. Diagnose
        report = run_diagnose(str(err), Console(file=io.StringIO()))
        assert report.has_errors
        assert any(d.pattern_name == "cuda_oom" for d in report.diagnoses)

    @patch(PATCH_HW)
    def test_journey_build_fail(self, mock_hw, proj, tmp_path):
        mock_hw.return_value = HW_RTX4090()
        run_generate(str(proj), _con(), fmt="script")

        err = tmp_path / "build.log"
        err.write_text(
            "Building wheel for flash-attn (setup.py) ... error\n"
            "ERROR: Could not build wheels for flash-attn\n"
            "error: command '/usr/local/cuda-12.1/bin/nvcc' failed with exit code 1\n"
        )
        report = run_diagnose(str(err), Console(file=io.StringIO()))
        names = {d.pattern_name for d in report.diagnoses}
        assert "flash_attn_build_fail" in names or "wheel_build_fail" in names
        assert "nvcc_compile_fail" in names


class TestJourneyDockerfile:
    @pytest.fixture
    def proj(self, tmp_path):
        return _proj(tmp_path, {
            "requirements.txt": "torch>=2.1\ndeepspeed\ntransformers\n",
            "train.py": "import torch\nimport deepspeed\n",
        })

    @patch(PATCH_HW)
    def test_dockerfile_layers(self, mock_hw, proj):
        mock_hw.return_value = HW_A100()
        run_generate(str(proj), _con(), fmt="dockerfile")
        df = (proj / ".reproduce" / "Dockerfile").read_text()
        assert "FROM nvidia/cuda" in df
        assert "apt-get" in df
        assert "COPY . /workspace/" in df


class TestDiagnoseVariety:
    """Test diagnoser against mixed error logs."""

    def test_complex_multi_error(self, tmp_path):
        log = tmp_path / "complex.log"
        log.write_text(textwrap.dedent("""\
            Collecting flash-attn==2.5.0
              Building wheel for flash-attn (setup.py) ... error
              error: command '/usr/bin/nvcc' failed with exit code 1
            ERROR: Could not build wheels for flash-attn
            Training started...
            RuntimeError: CUDA out of memory. Tried to allocate 12.00 GiB
        """))
        report = run_diagnose(str(log), Console(file=io.StringIO()))
        names = {d.pattern_name for d in report.diagnoses}
        assert "cuda_oom" in names
        assert "nvcc_compile_fail" in names or "flash_attn_build_fail" in names

    def test_symbol_import_error(self, tmp_path):
        log = tmp_path / "import.log"
        log.write_text(
            "ImportError: .../selective_scan_cuda.cpython-310.so: undefined symbol: _ZN\n"
        )
        report = run_diagnose(str(log), Console(file=io.StringIO()))
        assert any(d.pattern_name == "symbol_not_found" for d in report.diagnoses)

    def test_driver_and_nvidia_smi(self, tmp_path):
        log = tmp_path / "driver.log"
        log.write_text(
            "RuntimeError: CUDA driver version is insufficient for CUDA runtime version\n"
            "nvidia-smi: command not found\n"
        )
        report = run_diagnose(str(log), Console(file=io.StringIO()))
        names = {d.pattern_name for d in report.diagnoses}
        assert "cuda_driver_too_old" in names
        assert "nvidia_smi_not_found" in names


# ═══════════════════════════════════════════════════════════════════════════
# F. SERIALIZATION
# ═══════════════════════════════════════════════════════════════════════════

class TestSerializability:
    @patch(PATCH_HW)
    def test_scan_result_json(self, mock_hw, tmp_path):
        _proj(tmp_path, {
            "requirements.txt": "torch>=2.0\nnumpy\n",
            "m.py": "import torch\n",
        })
        mock_hw.return_value = HW_RTX4090()
        result = run_scan(str(tmp_path), _con())
        s = json.dumps(result, indent=2)
        p = json.loads(s)
        assert "hardware" in p
        assert "deps" in p

    @patch(PATCH_RESOLVE)
    @patch(PATCH_ANCHOR)
    @patch(PATCH_HW)
    def test_strict_result_json(self, mock_hw, mock_anchor, mock_resolve, tmp_path):
        _proj(tmp_path, {"requirements.txt": "numpy>=1.20\n", "m.py": "import numpy\n"})
        mock_hw.return_value = HW_RTX4090()
        mock_anchor.return_value = _anchor()
        mock_resolve.return_value = [
            ResolvedVersion(package="numpy", resolved_version="1.24.4", specifier=">=1.20"),
        ]
        result = run_scan(str(tmp_path), _con(), strict=True)
        s = json.dumps(result, indent=2)
        p = json.loads(s)
        assert "resolved_versions" in p
        assert "time_anchor" in p
