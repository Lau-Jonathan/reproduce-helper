"""Tests for reproduce_helper.generator.script_gen."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from reproduce_helper.generator.script_gen import (
    ScriptConfig,
    render_install_script,
    write_install_script,
)


# ────────────────────────────────────────────────────────────────
# render_install_script
# ────────────────────────────────────────────────────────────────

class TestRenderInstallScript:
    def test_basic_render(self):
        config = ScriptConfig(
            python_cmd="python3.10",
            torch_install_cmd="pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121",
            pip_packages=["numpy>=1.24", "transformers"],
            timestamp="2024-01-01 00:00 UTC",
        )
        content = render_install_script(config)
        assert "#!/usr/bin/env bash" in content
        assert "set -euo pipefail" in content
        assert "python3.10" in content
        assert "torch==2.5.1" in content
        assert "numpy>=1.24" in content
        assert "transformers" in content

    def test_venv_creation(self):
        config = ScriptConfig(venv_dir=".myenv", timestamp="test")
        content = render_install_script(config)
        assert '.myenv' in content
        assert "venv" in content

    def test_cuda_ext_installs(self):
        config = ScriptConfig(
            cuda_ext_installs=[
                "pip install flash-attn==2.7.3 --no-build-isolation",
                "pip install mamba-ssm==2.2.4",
            ],
            timestamp="test",
        )
        content = render_install_script(config)
        assert "flash-attn==2.7.3" in content
        assert "mamba-ssm==2.2.4" in content

    def test_no_torch(self):
        config = ScriptConfig(
            pip_packages=["flask"],
            timestamp="test",
        )
        content = render_install_script(config)
        # "Step 3: Install PyTorch" should not appear if no torch cmd
        assert "torch" not in content.lower() or "verify" in content.lower()

    def test_verify_cmd(self):
        config = ScriptConfig(
            verify_cmd='python -c "import torch; print(torch.__version__)"',
            timestamp="test",
        )
        content = render_install_script(config)
        assert "Verify with" in content

    def test_no_verify_cmd(self):
        config = ScriptConfig(verify_cmd="", timestamp="test")
        content = render_install_script(config)
        assert "Verify with" not in content


# ────────────────────────────────────────────────────────────────
# write_install_script
# ────────────────────────────────────────────────────────────────

class TestWriteInstallScript:
    def test_writes_file(self, tmp_path: Path):
        config = ScriptConfig(
            python_cmd="python3.10",
            torch_install_cmd="pip install torch==2.5.1",
            timestamp="test",
        )
        path = write_install_script(config, tmp_path / "install.sh")
        assert path.exists()
        content = path.read_text()
        assert "#!/usr/bin/env bash" in content

    def test_executable_permissions(self, tmp_path: Path):
        config = ScriptConfig(timestamp="test")
        path = write_install_script(config, tmp_path / "install.sh")
        assert os.access(path, os.X_OK)

    def test_full_content(self, tmp_path: Path):
        config = ScriptConfig(
            python_cmd="python3.10",
            torch_install_cmd="pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121",
            cuda_ext_installs=["pip install flash-attn==2.7.3 --no-build-isolation"],
            pip_packages=["numpy", "transformers"],
            timestamp="test",
        )
        path = write_install_script(config, tmp_path / "install.sh")
        content = path.read_text()
        assert "torch==2.5.1" in content
        assert "flash-attn==2.7.3" in content
        assert "numpy" in content
        assert "Installation complete" in content
