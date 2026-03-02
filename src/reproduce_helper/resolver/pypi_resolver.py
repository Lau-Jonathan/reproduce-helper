"""PyPI version resolver: query the PyPI JSON API to find compatible versions.

Resolves package versions that:
1. Existed at the time anchor date
2. Are compatible with Python version and platform
3. Respect version specifiers from requirements
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import httpx
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version, InvalidVersion


PYPI_JSON_URL = "https://pypi.org/pypi/{package}/json"
PYPI_TIMEOUT = 15.0


@dataclass
class PyPIRelease:
    """A single release version from PyPI."""
    version: str
    upload_date: datetime | None = None
    requires_python: str = ""
    has_wheel: bool = False
    yanked: bool = False


@dataclass
class ResolvedVersion:
    """Result of resolving a single package."""
    package: str
    resolved_version: str | None = None
    specifier: str = ""               # original requirement specifier
    release_date: datetime | None = None
    candidates: list[str] = field(default_factory=list)  # considered versions
    reason: str = ""                  # why this version was chosen
    error: str = ""                   # if resolution failed


async def fetch_pypi_releases(
    package: str,
    client: httpx.AsyncClient | None = None,
) -> list[PyPIRelease]:
    """Fetch all releases for a package from PyPI.

    Returns list of PyPIRelease sorted by upload date (newest first).
    """
    url = PYPI_JSON_URL.format(package=package)
    close_client = False
    if client is None:
        client = httpx.AsyncClient(timeout=PYPI_TIMEOUT)
        close_client = True

    try:
        resp = await client.get(url)
        if resp.status_code == 404:
            return []
        resp.raise_for_status()
        data = resp.json()
    except (httpx.HTTPError, Exception):
        return []
    finally:
        if close_client:
            await client.aclose()

    releases: list[PyPIRelease] = []
    for ver_str, files in data.get("releases", {}).items():
        if not files:
            continue
        try:
            Version(ver_str)  # validate it's PEP 440
        except InvalidVersion:
            continue

        # Get earliest upload date for this version
        upload_dates = []
        has_wheel = False
        yanked = False
        requires_python = ""
        for f in files:
            if f.get("upload_time_iso_8601"):
                try:
                    dt = datetime.fromisoformat(
                        f["upload_time_iso_8601"].replace("Z", "+00:00")
                    )
                    upload_dates.append(dt)
                except (ValueError, TypeError):
                    pass
            if f.get("packagetype") == "bdist_wheel":
                has_wheel = True
            if f.get("yanked"):
                yanked = True
            if f.get("requires_python") and not requires_python:
                requires_python = f["requires_python"]

        earliest_upload = min(upload_dates) if upload_dates else None

        releases.append(PyPIRelease(
            version=ver_str,
            upload_date=earliest_upload,
            requires_python=requires_python,
            has_wheel=has_wheel,
            yanked=yanked,
        ))

    # Sort by upload date (newest first), then by version as tiebreaker
    releases.sort(
        key=lambda r: (r.upload_date or datetime.min.replace(tzinfo=timezone.utc)),
        reverse=True,
    )
    return releases


def filter_releases(
    releases: list[PyPIRelease],
    specifier: str = "",
    python_version: str | None = None,
    before_date: datetime | None = None,
    include_yanked: bool = False,
) -> list[PyPIRelease]:
    """Filter PyPI releases by specifier, Python, and time constraints.

    Args:
        releases: All releases for a package.
        specifier: PEP 440 version specifier (e.g. ">=1.0,<2.0").
        python_version: e.g. "3.10" — filter out releases that don't support it.
        before_date: Only include releases uploaded before this date.
        include_yanked: Whether to include yanked versions.

    Returns:
        Filtered list, still sorted newest-first.
    """
    result: list[PyPIRelease] = []

    spec = SpecifierSet(specifier) if specifier else SpecifierSet()

    for rel in releases:
        # Skip yanked
        if rel.yanked and not include_yanked:
            continue

        # Check version specifier
        try:
            ver = Version(rel.version)
        except InvalidVersion:
            continue
        if not spec.contains(ver):
            continue

        # Check Python compatibility
        if python_version and rel.requires_python:
            try:
                py_spec = SpecifierSet(rel.requires_python)
                if not py_spec.contains(Version(python_version)):
                    continue
            except Exception:
                pass  # can't parse requires_python, don't filter

        # Check time constraint
        if before_date and rel.upload_date:
            if rel.upload_date > before_date:
                continue

        result.append(rel)

    return result


async def resolve_version(
    package: str,
    specifier: str = "",
    python_version: str | None = None,
    anchor_date: datetime | None = None,
    client: httpx.AsyncClient | None = None,
) -> ResolvedVersion:
    """Resolve the best version for a package given constraints.

    Strategy (progressive relaxation):
    1. If exact pin (==x.y.z), verify it exists. Done.
    2. Filter by specifier + Python + before anchor_date → pick newest.
    3. If no match, relax time constraint → pick newest matching specifier.
    4. If still no match, just pick the newest non-yanked release.
    """
    result = ResolvedVersion(package=package, specifier=specifier)

    releases = await fetch_pypi_releases(package, client)
    if not releases:
        result.error = f"Package '{package}' not found on PyPI"
        return result

    # Phase 1: exact pin
    if specifier.startswith("=="):
        exact_ver = specifier[2:].strip()
        for rel in releases:
            if rel.version == exact_ver and not rel.yanked:
                result.resolved_version = exact_ver
                result.release_date = rel.upload_date
                result.reason = "exact pin"
                return result
        result.error = f"Pinned version {exact_ver} not found or yanked"
        return result

    # Phase 2: specifier + Python + time
    candidates = filter_releases(releases, specifier, python_version, anchor_date)
    result.candidates = [r.version for r in candidates[:10]]
    if candidates:
        best = candidates[0]  # newest matching all constraints
        result.resolved_version = best.version
        result.release_date = best.upload_date
        result.reason = "best match (specifier + python + time)"
        return result

    # Phase 3: relax time constraint
    candidates = filter_releases(releases, specifier, python_version)
    if candidates:
        best = candidates[0]
        result.resolved_version = best.version
        result.release_date = best.upload_date
        result.reason = "relaxed time constraint"
        return result

    # Phase 4: relax everything, just newest non-yanked
    candidates = filter_releases(releases)
    if candidates:
        best = candidates[0]
        result.resolved_version = best.version
        result.release_date = best.upload_date
        result.reason = "latest available (all constraints relaxed)"
        return result

    result.error = "No suitable version found"
    return result


async def resolve_batch(
    packages: list[tuple[str, str]],  # [(name, specifier), ...]
    python_version: str | None = None,
    anchor_date: datetime | None = None,
    max_concurrent: int = 5,
) -> list[ResolvedVersion]:
    """Resolve multiple packages concurrently.

    Args:
        packages: List of (package_name, version_specifier) tuples.
        python_version: Python version constraint.
        anchor_date: Time anchor for version selection.
        max_concurrent: Max concurrent PyPI requests.

    Returns:
        List of ResolvedVersion results.
    """
    sem = asyncio.Semaphore(max_concurrent)

    async def _resolve_one(
        name: str, spec: str, client: httpx.AsyncClient
    ) -> ResolvedVersion:
        async with sem:
            return await resolve_version(name, spec, python_version, anchor_date, client)

    async with httpx.AsyncClient(timeout=PYPI_TIMEOUT) as client:
        tasks = [_resolve_one(name, spec, client) for name, spec in packages]
        return await asyncio.gather(*tasks)
