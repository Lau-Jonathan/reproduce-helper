"""Clean parsed dependencies: remove system packages, nvidia packages, indirect deps."""

from __future__ import annotations

from dataclasses import dataclass, field

from reproduce_helper.scanner.config_parser import ParsedDep


# ── Blocklists ──────────────────────────────────────────────────────────────

# System / OS-level packages that appear in pip freeze but can't be pip-installed
SYSTEM_PKG_BLOCKLIST: set[str] = {
    # dbus / desktop
    "dbus-python", "pygobject", "secretstorage", "jeepney",
    "distro-info", "python-apt", "unattended-upgrades",
    "command-not-found", "ubuntu-pro-client", "ufw",
    "system-service", "systemd-python",
    # Distro internals
    "distlib", "distro",
    # SSH/network system tools
    "ssh-import-id", "netifaces",
    # Ubuntu-specific
    "ubuntu-advantage-tools", "python-debian",
}

# nvidia-* pip packages bundled with PyTorch wheels — installing separately breaks things
NVIDIA_PKG_PREFIXES: tuple[str, ...] = (
    "nvidia-",
    "cuda-",
    "nccl",
    "triton",  # often bundled with PyTorch 2.x
)

# Meta / build tool packages that are not real runtime deps
META_PKG_BLOCKLIST: set[str] = {
    "pip", "setuptools", "wheel", "distribute",
    "pkg-resources", "pkg_resources",
    "certifi", "ca-certificates",
}


@dataclass
class CleanResult:
    """Result of dependency cleaning."""
    core_deps: list[ParsedDep] = field(default_factory=list)
    removed_system: list[ParsedDep] = field(default_factory=list)
    removed_nvidia: list[ParsedDep] = field(default_factory=list)
    removed_meta: list[ParsedDep] = field(default_factory=list)
    removed_indirect: list[ParsedDep] = field(default_factory=list)
    commented_deps: list[ParsedDep] = field(default_factory=list)

    @property
    def total_removed(self) -> int:
        return (
            len(self.removed_system)
            + len(self.removed_nvidia)
            + len(self.removed_meta)
            + len(self.removed_indirect)
        )


def _normalize_name(name: str) -> str:
    """Normalize package name for comparison: lowercase, replace - and _ with -."""
    return name.lower().replace("_", "-")


def clean_dependencies(
    deps: list[ParsedDep],
    imported_names: set[str] | None = None,
) -> CleanResult:
    """Clean a list of parsed dependencies.

    Args:
        deps: Raw parsed dependencies.
        imported_names: Set of normalized package names that are actually imported
                       in the source code.  If provided, packages not in this set
                       (and not known to be indirect runtime deps) are flagged as
                       indirect.

    Returns:
        CleanResult with categorized deps.
    """
    result = CleanResult()

    for dep in deps:
        norm = _normalize_name(dep.name)

        # 0. Commented-out deps
        if dep.is_commented:
            result.commented_deps.append(dep)
            continue

        # 1. System packages
        if norm in {_normalize_name(s) for s in SYSTEM_PKG_BLOCKLIST}:
            result.removed_system.append(dep)
            continue

        # 2. nvidia-* / cuda-* packages
        if any(norm.startswith(p) for p in NVIDIA_PKG_PREFIXES):
            result.removed_nvidia.append(dep)
            continue

        # 3. Meta / build tools
        if norm in {_normalize_name(m) for m in META_PKG_BLOCKLIST}:
            result.removed_meta.append(dep)
            continue

        # 4. Indirect deps (if import data available)
        if imported_names is not None:
            # Check if package or any of its known aliases is imported
            if norm not in imported_names:
                result.removed_indirect.append(dep)
                continue

        result.core_deps.append(dep)

    return result
