"""Parse various Python dependency config files.

Supports: requirements.txt, pyproject.toml, setup.py (partial), setup.cfg,
          environment.yml / environment.yaml
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    try:
        import tomllib  # type: ignore[import-not-found]
    except ImportError:
        import tomli as tomllib  # type: ignore[no-redef,import-untyped]

import yaml
from packaging.requirements import Requirement, InvalidRequirement


@dataclass
class ParsedDep:
    """A single parsed dependency."""
    name: str
    specifier: str = ""     # e.g. ">=1.0,<2.0" or "==1.2.3"
    source: str = ""        # which file it came from
    is_commented: bool = False  # was it commented out?
    extras: list[str] = field(default_factory=list)

    @property
    def pinned_version(self) -> str | None:
        """Return the exact version if pinned with ==, else None."""
        if self.specifier.startswith("=="):
            return self.specifier[2:].strip()
        return None


@dataclass
class ParseResult:
    """Result of parsing all config files in a project."""
    dependencies: list[ParsedDep] = field(default_factory=list)
    python_requires: str = ""        # e.g. ">=3.10"
    config_files_found: list[str] = field(default_factory=list)
    is_pip_freeze: bool = False      # whether requirements.txt looks like pip freeze output
    warnings: list[str] = field(default_factory=list)


def _parse_requirement_line(line: str, source: str) -> ParsedDep | None:
    """Parse a single pip requirement line."""
    line = line.strip()
    if not line:
        return None
    # Handle commented-out deps (## or #dep) — must check BEFORE generic # comment
    if line.startswith("##"):
        inner = line.lstrip("#").strip()
        if inner:
            dep = _parse_requirement_line(inner, source)
            if dep:
                dep.is_commented = True
                return dep
        return None
    # Handle -r, --requirement, -e, --index-url, etc.
    if line.startswith(("-r ", "--", "-e ", "-f ", "git+", "http://", "https://")):
        return None
    # Handle inline comments
    line = line.split("#")[0].strip()
    if not line:
        return None
    try:
        req = Requirement(line)
        return ParsedDep(
            name=req.name,
            specifier=str(req.specifier),
            source=source,
            extras=list(req.extras),
        )
    except InvalidRequirement:
        return None


def parse_requirements_txt(path: Path) -> list[ParsedDep]:
    """Parse a requirements.txt file."""
    deps: list[ParsedDep] = []
    source = str(path.name)
    for line in path.read_text(errors="replace").splitlines():
        dep = _parse_requirement_line(line, source)
        if dep:
            deps.append(dep)
    return deps


def _is_pip_freeze(deps: list[ParsedDep]) -> bool:
    """Heuristic: if >60% of deps are exact pins (==), likely a pip freeze dump."""
    if len(deps) < 5:
        return False
    pinned = sum(1 for d in deps if d.pinned_version and not d.is_commented)
    return pinned / len(deps) > 0.6


def parse_pyproject_toml(path: Path) -> tuple[list[ParsedDep], str]:
    """Parse pyproject.toml and return (deps, python_requires)."""
    data = tomllib.loads(path.read_text(errors="replace"))
    deps: list[ParsedDep] = []
    source = "pyproject.toml"

    # PEP 621 dependencies
    for dep_str in data.get("project", {}).get("dependencies", []):
        dep = _parse_requirement_line(dep_str, source)
        if dep:
            deps.append(dep)

    # Optional dependencies (extras)
    for group, items in data.get("project", {}).get("optional-dependencies", {}).items():
        for dep_str in items:
            dep = _parse_requirement_line(dep_str, f"{source}[{group}]")
            if dep:
                deps.append(dep)

    python_req = data.get("project", {}).get("requires-python", "")
    return deps, python_req


def parse_setup_cfg(path: Path) -> tuple[list[ParsedDep], str]:
    """Parse setup.cfg [options] section."""
    import configparser
    cfg = configparser.ConfigParser()
    cfg.read(str(path))
    deps: list[ParsedDep] = []
    source = "setup.cfg"

    install_requires = cfg.get("options", "install_requires", fallback="")
    for line in install_requires.strip().splitlines():
        dep = _parse_requirement_line(line, source)
        if dep:
            deps.append(dep)

    python_req = cfg.get("options", "python_requires", fallback="")
    return deps, python_req


def parse_environment_yml(path: Path) -> tuple[list[ParsedDep], list[str]]:
    """Parse conda environment.yml.

    Returns (pip_deps, warnings).
    """
    data = yaml.safe_load(path.read_text(errors="replace"))
    if not isinstance(data, dict):
        return [], ["environment.yml: failed to parse as YAML"]

    deps: list[ParsedDep] = []
    warnings: list[str] = []
    source = str(path.name)

    # Check for hardcoded prefix
    if data.get("prefix"):
        warnings.append(f"environment.yml contains hardcoded prefix: {data['prefix']}")

    for item in data.get("dependencies", []):
        if isinstance(item, dict) and "pip" in item:
            for pip_dep in item["pip"]:
                dep = _parse_requirement_line(pip_dep, f"{source}(pip)")
                if dep:
                    deps.append(dep)
        elif isinstance(item, str):
            # conda dep: "numpy==1.24.1" or "python=3.10.13=h955ad1f_0"
            # Strip build hash after second =
            parts = item.split("=")
            if len(parts) >= 2:
                name = parts[0].strip()
                version = parts[1].strip()
                # Skip conda-only meta deps
                if name in ("python", "pip", "setuptools", "wheel", "certifi", "ca-certificates"):
                    continue
                deps.append(ParsedDep(
                    name=name,
                    specifier=f"=={version}" if version else "",
                    source=f"{source}(conda)",
                ))
    return deps, warnings


def parse_setup_py_imports(path: Path) -> list[str]:
    """Extract install_requires from setup.py via regex (best-effort, no exec)."""
    text = path.read_text(errors="replace")
    deps: list[str] = []

    # Match install_requires=[...] block
    m = re.search(r"install_requires\s*=\s*\[([^\]]*)\]", text, re.DOTALL)
    if m:
        block = m.group(1)
        for item in re.findall(r"""['"]([^'"]+)['"]""", block):
            deps.append(item)
    return deps


def scan_config_files(project_path: str | Path) -> ParseResult:
    """Scan a project directory for all dependency config files.

    Returns a unified ParseResult.
    """
    root = Path(project_path)
    result = ParseResult()

    # 1. requirements*.txt
    for req_file in sorted(root.glob("requirements*.txt")):
        result.config_files_found.append(str(req_file.name))
        deps = parse_requirements_txt(req_file)
        result.dependencies.extend(deps)
        if _is_pip_freeze(deps) and "requirements.txt" in req_file.name:
            result.is_pip_freeze = True
            result.warnings.append(
                f"{req_file.name} appears to be a pip freeze dump "
                f"({sum(1 for d in deps if d.pinned_version)}/{len(deps)} exact pins)"
            )

    # 2. pyproject.toml
    pyproject = root / "pyproject.toml"
    if pyproject.exists():
        result.config_files_found.append("pyproject.toml")
        deps, py_req = parse_pyproject_toml(pyproject)
        result.dependencies.extend(deps)
        if py_req:
            result.python_requires = py_req

    # 3. setup.cfg
    setup_cfg = root / "setup.cfg"
    if setup_cfg.exists():
        result.config_files_found.append("setup.cfg")
        deps, py_req = parse_setup_cfg(setup_cfg)
        result.dependencies.extend(deps)
        if py_req and not result.python_requires:
            result.python_requires = py_req

    # 4. setup.py (regex only, no exec)
    setup_py = root / "setup.py"
    if setup_py.exists():
        result.config_files_found.append("setup.py")
        raw_deps = parse_setup_py_imports(setup_py)
        for dep_str in raw_deps:
            dep = _parse_requirement_line(dep_str, "setup.py")
            if dep:
                result.dependencies.extend([dep])

    # 5. environment.yml / environment.yaml
    for yml_name in ("environment.yml", "environment.yaml"):
        yml = root / yml_name
        if yml.exists():
            result.config_files_found.append(yml_name)
            deps, warns = parse_environment_yml(yml)
            result.dependencies.extend(deps)
            result.warnings.extend(warns)

    # Check for commented-out deps
    commented = [d for d in result.dependencies if d.is_commented]
    if commented:
        names = ", ".join(d.name for d in commented)
        result.warnings.append(f"Found commented-out dependencies: {names}")

    return result
