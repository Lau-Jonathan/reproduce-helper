"""Tests for reproduce_helper.scanner.config_parser."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from reproduce_helper.scanner.config_parser import (
    ParsedDep,
    ParseResult,
    _parse_requirement_line,
    parse_requirements_txt,
    _is_pip_freeze,
    parse_pyproject_toml,
    parse_setup_cfg,
    parse_environment_yml,
    parse_setup_py_imports,
    scan_config_files,
)


# ────────────────────────────────────────────────────────────────
# _parse_requirement_line
# ────────────────────────────────────────────────────────────────

class TestParseRequirementLine:
    """Unit tests for _parse_requirement_line."""

    def test_simple_package(self):
        dep = _parse_requirement_line("numpy", "req")
        assert dep is not None
        assert dep.name == "numpy"
        assert dep.specifier == ""

    def test_pinned_version(self):
        dep = _parse_requirement_line("torch==2.1.0", "req")
        assert dep is not None
        assert dep.name == "torch"
        assert dep.specifier == "==2.1.0"
        assert dep.pinned_version == "2.1.0"

    def test_version_range(self):
        dep = _parse_requirement_line("transformers>=4.30,<5.0", "req")
        assert dep is not None
        assert dep.name == "transformers"
        assert ">=4.30" in dep.specifier
        assert "<5.0" in dep.specifier
        assert dep.pinned_version is None

    def test_extras(self):
        dep = _parse_requirement_line("uvicorn[standard]>=0.20", "req")
        assert dep is not None
        assert dep.name == "uvicorn"
        assert "standard" in dep.extras

    def test_empty_line(self):
        assert _parse_requirement_line("", "req") is None

    def test_comment_line(self):
        assert _parse_requirement_line("# this is a comment", "req") is None

    def test_double_hash_commented_dep(self):
        dep = _parse_requirement_line("## torch==2.0.0", "req")
        assert dep is not None
        assert dep.name == "torch"
        assert dep.is_commented is True

    def test_dash_r_ignored(self):
        assert _parse_requirement_line("-r base.txt", "req") is None

    def test_editable_ignored(self):
        assert _parse_requirement_line("-e git+https://github.com/user/repo", "req") is None

    def test_git_url_ignored(self):
        assert _parse_requirement_line("git+https://github.com/user/repo", "req") is None

    def test_http_url_ignored(self):
        assert _parse_requirement_line("https://download.pytorch.org/some.whl", "req") is None

    def test_inline_comment(self):
        dep = _parse_requirement_line("flask>=2.0  # web framework", "req")
        assert dep is not None
        assert dep.name == "flask"

    def test_source_preserved(self):
        dep = _parse_requirement_line("requests", "requirements.txt")
        assert dep is not None
        assert dep.source == "requirements.txt"

    def test_invalid_requirement(self):
        assert _parse_requirement_line("this is not valid req!!!!", "req") is None


# ────────────────────────────────────────────────────────────────
# parse_requirements_txt
# ────────────────────────────────────────────────────────────────

class TestParseRequirementsTxt:
    """Tests for parse_requirements_txt."""

    def test_basic_file(self, tmp_path: Path):
        req = tmp_path / "requirements.txt"
        req.write_text(textwrap.dedent("""\
            numpy>=1.24
            torch==2.1.0
            # a comment
            transformers>=4.30
        """))
        deps = parse_requirements_txt(req)
        assert len(deps) == 3
        names = {d.name for d in deps}
        assert names == {"numpy", "torch", "transformers"}

    def test_pip_freeze_style(self, tmp_path: Path):
        """File with many == pins should be detectable as pip freeze output."""
        req = tmp_path / "requirements.txt"
        lines = [f"pkg-{i}=={i}.0.0" for i in range(20)]
        req.write_text("\n".join(lines))
        deps = parse_requirements_txt(req)
        assert len(deps) == 20
        assert _is_pip_freeze(deps) is True

    def test_non_freeze_file(self, tmp_path: Path):
        req = tmp_path / "requirements.txt"
        req.write_text(textwrap.dedent("""\
            numpy
            torch>=2.0
            transformers
        """))
        deps = parse_requirements_txt(req)
        assert _is_pip_freeze(deps) is False  # too few deps

    def test_with_dash_r(self, tmp_path: Path):
        """Lines like -r base.txt should be skipped."""
        req = tmp_path / "requirements.txt"
        req.write_text(textwrap.dedent("""\
            -r base.txt
            flask>=2.0
        """))
        deps = parse_requirements_txt(req)
        assert len(deps) == 1
        assert deps[0].name == "flask"

    def test_commented_out_deps(self, tmp_path: Path):
        req = tmp_path / "requirements.txt"
        req.write_text(textwrap.dedent("""\
            numpy>=1.24
            ## torch==2.0.0
        """))
        deps = parse_requirements_txt(req)
        assert len(deps) == 2
        commented = [d for d in deps if d.is_commented]
        assert len(commented) == 1
        assert commented[0].name == "torch"


# ────────────────────────────────────────────────────────────────
# _is_pip_freeze
# ────────────────────────────────────────────────────────────────

class TestIsPipFreeze:
    def test_many_pins_is_freeze(self):
        deps = [ParsedDep(name=f"pkg{i}", specifier="==1.0") for i in range(10)]
        assert _is_pip_freeze(deps) is True

    def test_few_deps_is_not_freeze(self):
        deps = [ParsedDep(name="a", specifier="==1.0")]
        assert _is_pip_freeze(deps) is False

    def test_mixed_is_not_freeze(self):
        deps = [
            ParsedDep(name=f"pkg{i}", specifier="==1.0") for i in range(3)
        ] + [
            ParsedDep(name=f"other{i}", specifier=">=1.0") for i in range(7)
        ]
        assert _is_pip_freeze(deps) is False

    def test_empty(self):
        assert _is_pip_freeze([]) is False


# ────────────────────────────────────────────────────────────────
# parse_pyproject_toml
# ────────────────────────────────────────────────────────────────

class TestParsePyprojectToml:
    def test_pep621_deps(self, tmp_path: Path):
        toml_file = tmp_path / "pyproject.toml"
        toml_file.write_text(textwrap.dedent("""\
            [project]
            name = "my-project"
            requires-python = ">=3.10"
            dependencies = [
                "numpy>=1.24",
                "torch>=2.0",
            ]

            [project.optional-dependencies]
            dev = ["pytest>=7.0", "ruff"]
        """))
        deps, py_req = parse_pyproject_toml(toml_file)
        assert py_req == ">=3.10"
        names = {d.name for d in deps}
        assert "numpy" in names
        assert "torch" in names
        assert "pytest" in names
        assert "ruff" in names
        # Check source attribution
        dev_deps = [d for d in deps if "[dev]" in d.source]
        assert len(dev_deps) == 2

    def test_no_deps_section(self, tmp_path: Path):
        toml_file = tmp_path / "pyproject.toml"
        toml_file.write_text(textwrap.dedent("""\
            [build-system]
            requires = ["setuptools"]
        """))
        deps, py_req = parse_pyproject_toml(toml_file)
        assert deps == []
        assert py_req == ""


# ────────────────────────────────────────────────────────────────
# parse_setup_cfg
# ────────────────────────────────────────────────────────────────

class TestParseSetupCfg:
    def test_basic_setup_cfg(self, tmp_path: Path):
        cfg = tmp_path / "setup.cfg"
        cfg.write_text(textwrap.dedent("""\
            [options]
            python_requires = >=3.8
            install_requires =
                requests>=2.28
                click>=8.0
        """))
        deps, py_req = parse_setup_cfg(cfg)
        assert py_req == ">=3.8"
        assert len(deps) == 2
        names = {d.name for d in deps}
        assert names == {"requests", "click"}

    def test_empty_setup_cfg(self, tmp_path: Path):
        cfg = tmp_path / "setup.cfg"
        cfg.write_text("[metadata]\nname = myproject\n")
        deps, py_req = parse_setup_cfg(cfg)
        assert deps == []
        assert py_req == ""


# ────────────────────────────────────────────────────────────────
# parse_environment_yml
# ────────────────────────────────────────────────────────────────

class TestParseEnvironmentYml:
    def test_basic_env_yml(self, tmp_path: Path):
        yml = tmp_path / "environment.yml"
        yml.write_text(textwrap.dedent("""\
            name: myenv
            dependencies:
              - python=3.10.13
              - numpy=1.24.1=py310h00413c5_0
              - pip:
                - torch==2.1.0
                - transformers>=4.30
        """))
        deps, warnings = parse_environment_yml(yml)
        names = {d.name for d in deps}
        # python is skipped (it's in the exclusion list)
        assert "python" not in names
        # conda dep: numpy
        assert "numpy" in names
        # pip deps
        assert "torch" in names
        assert "transformers" in names

    def test_prefix_warning(self, tmp_path: Path):
        yml = tmp_path / "environment.yml"
        yml.write_text(textwrap.dedent("""\
            name: myenv
            prefix: /home/user/anaconda3/envs/myenv
            dependencies:
              - numpy=1.24
        """))
        deps, warnings = parse_environment_yml(yml)
        assert any("prefix" in w for w in warnings)

    def test_conda_build_hash_stripped(self, tmp_path: Path):
        yml = tmp_path / "environment.yml"
        yml.write_text(textwrap.dedent("""\
            name: test
            dependencies:
              - scipy=1.11.4=py310hb13e2d0_0
        """))
        deps, warnings = parse_environment_yml(yml)
        assert len(deps) == 1
        assert deps[0].name == "scipy"
        assert deps[0].specifier == "==1.11.4"

    def test_invalid_yaml(self, tmp_path: Path):
        yml = tmp_path / "environment.yml"
        yml.write_text("just a plain string, not a dict")
        deps, warnings = parse_environment_yml(yml)
        assert deps == []
        assert len(warnings) == 1

    def test_skip_meta_conda_deps(self, tmp_path: Path):
        yml = tmp_path / "environment.yml"
        yml.write_text(textwrap.dedent("""\
            name: myenv
            dependencies:
              - pip=23.0
              - setuptools=68.0
              - wheel=0.40
              - certifi=2023.7
              - scipy=1.11
        """))
        deps, _ = parse_environment_yml(yml)
        names = {d.name for d in deps}
        assert "pip" not in names
        assert "setuptools" not in names
        assert "wheel" not in names
        assert "certifi" not in names
        assert "scipy" in names


# ────────────────────────────────────────────────────────────────
# parse_setup_py_imports
# ────────────────────────────────────────────────────────────────

class TestParseSetupPy:
    def test_basic_setup_py(self, tmp_path: Path):
        sp = tmp_path / "setup.py"
        sp.write_text(textwrap.dedent("""\
            from setuptools import setup

            setup(
                name="my-project",
                install_requires=[
                    "numpy>=1.24",
                    "torch>=2.0",
                    "transformers",
                ],
            )
        """))
        deps = parse_setup_py_imports(sp)
        assert deps == ["numpy>=1.24", "torch>=2.0", "transformers"]

    def test_no_install_requires(self, tmp_path: Path):
        sp = tmp_path / "setup.py"
        sp.write_text("from setuptools import setup\nsetup(name='test')\n")
        deps = parse_setup_py_imports(sp)
        assert deps == []


# ────────────────────────────────────────────────────────────────
# scan_config_files (integration)
# ────────────────────────────────────────────────────────────────

class TestScanConfigFiles:
    def test_requirements_only(self, tmp_path: Path):
        (tmp_path / "requirements.txt").write_text("numpy>=1.24\ntorch==2.1.0\n")
        result = scan_config_files(tmp_path)
        assert "requirements.txt" in result.config_files_found
        assert len(result.dependencies) == 2

    def test_pyproject_only(self, tmp_path: Path):
        (tmp_path / "pyproject.toml").write_text(textwrap.dedent("""\
            [project]
            name = "test"
            requires-python = ">=3.10"
            dependencies = ["click>=8.0"]
        """))
        result = scan_config_files(tmp_path)
        assert "pyproject.toml" in result.config_files_found
        assert result.python_requires == ">=3.10"
        assert len(result.dependencies) == 1

    def test_all_config_files(self, tmp_path: Path):
        """Project with multiple config files — all should be parsed."""
        (tmp_path / "requirements.txt").write_text("requests>=2.28\n")
        (tmp_path / "pyproject.toml").write_text(textwrap.dedent("""\
            [project]
            name = "test"
            dependencies = ["flask>=2.0"]
        """))
        (tmp_path / "setup.cfg").write_text(textwrap.dedent("""\
            [options]
            install_requires =
                click>=8.0
        """))
        (tmp_path / "setup.py").write_text(textwrap.dedent("""\
            from setuptools import setup
            setup(
                install_requires=["rich>=13.0"],
            )
        """))
        result = scan_config_files(tmp_path)
        assert len(result.config_files_found) == 4
        names = {d.name for d in result.dependencies}
        assert names >= {"requests", "flask", "click", "rich"}

    def test_pip_freeze_detection(self, tmp_path: Path):
        lines = [f"pkg-{i}=={i}.0.0" for i in range(20)]
        (tmp_path / "requirements.txt").write_text("\n".join(lines))
        result = scan_config_files(tmp_path)
        assert result.is_pip_freeze is True
        assert any("pip freeze" in w for w in result.warnings)

    def test_empty_project(self, tmp_path: Path):
        result = scan_config_files(tmp_path)
        assert result.dependencies == []
        assert result.config_files_found == []

    def test_environment_yml(self, tmp_path: Path):
        (tmp_path / "environment.yml").write_text(textwrap.dedent("""\
            name: test
            dependencies:
              - scipy=1.11
              - pip:
                - torch==2.1.0
        """))
        result = scan_config_files(tmp_path)
        assert "environment.yml" in result.config_files_found
        names = {d.name for d in result.dependencies}
        assert "scipy" in names
        assert "torch" in names

    def test_commented_deps_warning(self, tmp_path: Path):
        (tmp_path / "requirements.txt").write_text("numpy\n## torch==2.0\n")
        result = scan_config_files(tmp_path)
        assert any("commented-out" in w for w in result.warnings)
