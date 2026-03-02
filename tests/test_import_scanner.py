"""Tests for reproduce_helper.scanner.import_scanner."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from reproduce_helper.scanner.import_scanner import (
    IMPORT_TO_PACKAGE,
    _STDLIB_MODULES,
    _normalize_import,
    scan_imports,
)


# ────────────────────────────────────────────────────────────────
# _normalize_import
# ────────────────────────────────────────────────────────────────

class TestNormalizeImport:
    def test_known_mapping(self):
        assert _normalize_import("cv2") == "opencv-python"
        assert _normalize_import("PIL") == "pillow"
        assert _normalize_import("sklearn") == "scikit-learn"
        assert _normalize_import("yaml") == "pyyaml"
        assert _normalize_import("bs4") == "beautifulsoup4"

    def test_unknown_uses_dash(self):
        """Unknown imports have underscores replaced with dashes."""
        assert _normalize_import("my_package") == "my-package"

    def test_already_clean(self):
        assert _normalize_import("numpy") == "numpy"

    def test_flash_attn(self):
        assert _normalize_import("flash_attn") == "flash-attn"

    def test_mamba_ssm(self):
        assert _normalize_import("mamba_ssm") == "mamba-ssm"


# ────────────────────────────────────────────────────────────────
# _STDLIB_MODULES
# ────────────────────────────────────────────────────────────────

class TestStdlibModules:
    def test_common_stdlib_present(self):
        for mod in ("os", "sys", "json", "re", "math", "collections", "pathlib",
                     "datetime", "typing", "functools", "itertools", "subprocess",
                     "logging", "copy", "hashlib", "io"):
            assert mod in _STDLIB_MODULES, f"{mod} not in _STDLIB_MODULES"

    def test_third_party_not_in_stdlib(self):
        for mod in ("numpy", "torch", "transformers", "flask", "click"):
            assert mod not in _STDLIB_MODULES


# ────────────────────────────────────────────────────────────────
# scan_imports
# ────────────────────────────────────────────────────────────────

class TestScanImports:
    def test_simple_imports(self, tmp_path: Path):
        (tmp_path / "main.py").write_text(textwrap.dedent("""\
            import numpy
            import torch
            import os
            import sys
        """))
        pkgs, _ = scan_imports(tmp_path)
        assert "numpy" in pkgs
        assert "torch" in pkgs
        # stdlib should be excluded
        assert "os" not in pkgs
        assert "sys" not in pkgs

    def test_from_imports(self, tmp_path: Path):
        (tmp_path / "main.py").write_text(textwrap.dedent("""\
            from transformers import AutoModel
            from torch.nn import Module
            from pathlib import Path
        """))
        pkgs, _ = scan_imports(tmp_path)
        assert "transformers" in pkgs
        assert "torch" in pkgs
        assert "pathlib" not in pkgs  # stdlib

    def test_dotted_imports(self, tmp_path: Path):
        (tmp_path / "main.py").write_text(textwrap.dedent("""\
            import torch.nn.functional
            import transformers.models.bert
        """))
        pkgs, _ = scan_imports(tmp_path)
        assert "torch" in pkgs
        assert "transformers" in pkgs

    def test_relative_imports_ignored(self, tmp_path: Path):
        (tmp_path / "pkg").mkdir()
        (tmp_path / "pkg" / "__init__.py").write_text("")
        (tmp_path / "pkg" / "sub.py").write_text(textwrap.dedent("""\
            from . import utils
            from ..other import helper
        """))
        pkgs, _ = scan_imports(tmp_path)
        # relative imports should NOT appear
        assert "utils" not in pkgs
        assert "other" not in pkgs

    def test_known_mapping_applied(self, tmp_path: Path):
        (tmp_path / "main.py").write_text(textwrap.dedent("""\
            import cv2
            from PIL import Image
            import sklearn
        """))
        pkgs, _ = scan_imports(tmp_path)
        assert "opencv-python" in pkgs
        assert "pillow" in pkgs
        assert "scikit-learn" in pkgs

    def test_skips_excluded_dirs(self, tmp_path: Path):
        """Files in __pycache__, .git, venv should be ignored."""
        cache_dir = tmp_path / "__pycache__"
        cache_dir.mkdir()
        (cache_dir / "cached.py").write_text("import evil_package\n")

        venv_dir = tmp_path / "venv"
        venv_dir.mkdir()
        (venv_dir / "activate.py").write_text("import venv_internal\n")

        (tmp_path / "main.py").write_text("import numpy\n")

        pkgs, _ = scan_imports(tmp_path)
        assert "numpy" in pkgs
        assert "evil-package" not in pkgs
        assert "venv-internal" not in pkgs

    def test_syntax_error_skipped(self, tmp_path: Path):
        """Files with syntax errors should be skipped, not crash."""
        (tmp_path / "bad.py").write_text("def broken(\n")
        (tmp_path / "good.py").write_text("import numpy\n")
        pkgs, _ = scan_imports(tmp_path)
        assert "numpy" in pkgs

    def test_empty_project(self, tmp_path: Path):
        pkgs, _ = scan_imports(tmp_path)
        assert pkgs == set()

    def test_no_py_files(self, tmp_path: Path):
        (tmp_path / "README.md").write_text("# Hello\n")
        (tmp_path / "data.json").write_text("{}\n")
        pkgs, _ = scan_imports(tmp_path)
        assert pkgs == set()

    def test_underscore_normalization(self, tmp_path: Path):
        (tmp_path / "main.py").write_text(textwrap.dedent("""\
            import flash_attn
            import mamba_ssm
            import causal_conv1d
        """))
        pkgs, _ = scan_imports(tmp_path)
        assert "flash-attn" in pkgs
        assert "mamba-ssm" in pkgs
        assert "causal-conv1d" in pkgs

    def test_nested_files(self, tmp_path: Path):
        """Imports from nested subdirectories should be collected."""
        sub = tmp_path / "src" / "model"
        sub.mkdir(parents=True)
        (sub / "net.py").write_text("import einops\n")
        (sub / "data.py").write_text("import pandas\n")
        (tmp_path / "train.py").write_text("import torch\n")
        pkgs, _ = scan_imports(tmp_path)
        assert "einops" in pkgs
        assert "pandas" in pkgs
        assert "torch" in pkgs

    def test_ml_project_imports(self, tmp_path: Path):
        """Simulate a typical ML project file."""
        (tmp_path / "train.py").write_text(textwrap.dedent("""\
            import os
            import sys
            import json
            import argparse
            from pathlib import Path

            import torch
            import torch.nn as nn
            from torch.utils.data import DataLoader
            import numpy as np
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from datasets import load_dataset
            import wandb
            from tqdm import tqdm
            import deepspeed
            from flash_attn import flash_attn_func
            from mamba_ssm import Mamba
            import einops
        """))
        pkgs, _ = scan_imports(tmp_path)
        # All third-party should be present
        for expected in ("torch", "numpy", "transformers", "datasets",
                         "wandb", "tqdm", "deepspeed", "flash-attn",
                         "mamba-ssm", "einops"):
            assert expected in pkgs, f"{expected} not found"
        # All stdlib should be absent
        for stdlib in ("os", "sys", "json", "argparse", "pathlib"):
            assert stdlib not in pkgs
