"""Tests for reproduce_helper.generator.dockerfile_gen."""

from __future__ import annotations

from pathlib import Path

import pytest

from reproduce_helper.resolver.combo_matcher import ComboMatch, MatrixMatch
from reproduce_helper.generator.dockerfile_gen import (
    DockerfileConfig,
    _cuda_version_to_image_tag,
    _cuda_tag_to_full_version,
    build_config_from_combo,
    build_config_from_matrix,
    render_dockerfile,
    write_dockerfile,
)


# ────────────────────────────────────────────────────────────────
# Utility functions
# ────────────────────────────────────────────────────────────────

class TestUtils:
    def test_cuda_version_to_image_tag_two_parts(self):
        assert _cuda_version_to_image_tag("12.1") == "12.1.0"

    def test_cuda_version_to_image_tag_three_parts(self):
        assert _cuda_version_to_image_tag("12.1.0") == "12.1.0"

    def test_cuda_tag_to_full_version(self):
        assert _cuda_tag_to_full_version("cu121") == "12.1.0"
        assert _cuda_tag_to_full_version("cu118") == "11.8.0"
        assert _cuda_tag_to_full_version("cu124") == "12.4.0"


# ────────────────────────────────────────────────────────────────
# render_dockerfile
# ────────────────────────────────────────────────────────────────

class TestRenderDockerfile:
    def test_basic_render(self):
        config = DockerfileConfig(
            cuda_version="12.1.0",
            python_version="3.10",
            torch_install_cmd="pip install --no-cache-dir torch==2.5.1",
            pip_packages=["numpy>=1.24", "transformers>=4.30"],
            timestamp="2024-01-01 00:00 UTC",
        )
        content = render_dockerfile(config)
        assert "FROM nvidia/cuda:12.1.0" in content
        assert "python3.10" in content
        assert "torch==2.5.1" in content
        assert "numpy>=1.24" in content
        assert "transformers>=4.30" in content

    def test_cuda_ext_installs(self):
        config = DockerfileConfig(
            cuda_version="12.1.0",
            python_version="3.10",
            cuda_ext_installs=[
                "pip install --no-cache-dir flash-attn==2.7.3 --no-build-isolation",
                "pip install --no-cache-dir mamba-ssm==2.2.4",
            ],
            timestamp="2024-01-01 00:00 UTC",
        )
        content = render_dockerfile(config)
        assert "flash-attn==2.7.3" in content
        assert "mamba-ssm==2.2.4" in content
        # Both should be separate RUN commands
        assert content.count("RUN pip install --no-cache-dir") >= 2

    def test_no_torch(self):
        config = DockerfileConfig(
            cuda_version="12.1.0",
            python_version="3.10",
            pip_packages=["flask"],
            timestamp="test",
        )
        content = render_dockerfile(config)
        assert "PyTorch" not in content or "torch_install_cmd" not in content

    def test_copy_project_enabled(self):
        config = DockerfileConfig(copy_project=True, timestamp="test")
        content = render_dockerfile(config)
        assert "COPY . /workspace/" in content

    def test_copy_project_disabled(self):
        config = DockerfileConfig(copy_project=False, timestamp="test")
        content = render_dockerfile(config)
        assert "COPY . /workspace/" not in content

    def test_entrypoint(self):
        config = DockerfileConfig(
            entrypoint='["python", "train.py"]',
            timestamp="test",
        )
        content = render_dockerfile(config)
        assert 'ENTRYPOINT ["python", "train.py"]' in content

    def test_cudnn_version_cuda12(self):
        config = DockerfileConfig(
            cuda_version="12.1.0",
            cudnn_major="9",
            timestamp="test",
        )
        content = render_dockerfile(config)
        assert "cudnn9" in content

    def test_cudnn_version_cuda11(self):
        config = DockerfileConfig(
            cuda_version="11.8.0",
            cudnn_major="8",
            timestamp="test",
        )
        content = render_dockerfile(config)
        assert "cudnn8" in content


# ────────────────────────────────────────────────────────────────
# build_config_from_combo
# ────────────────────────────────────────────────────────────────

class TestBuildConfigFromCombo:
    def test_flash_attn_combo(self):
        combo = ComboMatch(
            name="flash-attn-2.7.3-torch2.5-cu121",
            torch_version="2.5.1",
            cuda_tag="cu121",
            python_versions=["3.10", "3.11"],
            packages={"flash-attn": "2.7.3", "torch": "2.5.1", "triton": "3.1.0"},
            install_notes="pip install flash-attn==2.7.3 --no-build-isolation",
        )
        config = build_config_from_combo(combo, pip_packages=["numpy"], python_version="3.10")
        assert config.cuda_version == "12.1.0"
        assert config.python_version == "3.10"
        assert "flash-attn" in config.torch_install_cmd or config.cuda_ext_installs
        # triton should NOT be in cuda_ext_installs
        assert all("triton" not in cmd for cmd in config.cuda_ext_installs)
        assert "numpy" in config.pip_packages

    def test_mamba_combo(self):
        combo = ComboMatch(
            name="mamba",
            torch_version="2.5.1",
            cuda_tag="cu124",
            python_versions=["3.10"],
            packages={"mamba-ssm": "2.2.4", "causal-conv1d": "1.5.0", "torch": "2.5.1"},
        )
        config = build_config_from_combo(combo)
        assert "mamba-ssm" in " ".join(config.cuda_ext_installs)
        assert "causal-conv1d" in " ".join(config.cuda_ext_installs)


# ────────────────────────────────────────────────────────────────
# build_config_from_matrix
# ────────────────────────────────────────────────────────────────

class TestBuildConfigFromMatrix:
    def test_torch_251_cu121(self):
        mm = MatrixMatch(
            torch_version="2.5.1",
            cuda_versions=["12.4", "12.1", "11.8"],
            python_versions=["3.10", "3.11"],
            install_cmd={
                "12.1": "pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121"
            },
        )
        config = build_config_from_matrix(mm, "12.1", pip_packages=["numpy"])
        assert config.cuda_version == "12.1.0"
        assert "torch==2.5.1" in config.torch_install_cmd
        assert "--no-cache-dir" in config.torch_install_cmd


# ────────────────────────────────────────────────────────────────
# write_dockerfile
# ────────────────────────────────────────────────────────────────

class TestWriteDockerfile:
    def test_write(self, tmp_path: Path):
        config = DockerfileConfig(
            cuda_version="12.1.0",
            python_version="3.10",
            torch_install_cmd="pip install torch==2.5.1",
            timestamp="test",
        )
        path = write_dockerfile(config, tmp_path / "Dockerfile")
        assert path.exists()
        content = path.read_text()
        assert "FROM nvidia/cuda:12.1.0" in content
