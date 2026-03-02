"""Time-anchor extraction for reproducible version resolution.

Determines *when* the project was likely developed, so we can pick
package versions that existed at that time.  Sources (in priority order):

1. Explicit pin dates from requirements (==x.y.z → look up PyPI release date)
2. Git log timestamps (last commit, first commit)
3. File mtime as last resort
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


@dataclass
class TimeAnchor:
    """Estimated time window when the project was actively developed."""
    earliest: datetime | None = None   # first commit / oldest signal
    latest: datetime | None = None     # last commit / newest signal
    confidence: str = "low"            # "high", "medium", "low"
    sources: list[str] = field(default_factory=list)  # how we determined this

    @property
    def midpoint(self) -> datetime | None:
        if self.earliest and self.latest:
            delta = self.latest - self.earliest
            return self.earliest + delta / 2
        return self.latest or self.earliest

    @property
    def anchor_date(self) -> datetime | None:
        """The best single date to use for version resolution.

        Prefer latest (= most recent development activity).
        """
        return self.latest or self.earliest


def extract_git_dates(project_path: str | Path) -> tuple[datetime | None, datetime | None]:
    """Extract first and last commit dates from git log.

    Returns (first_commit_date, last_commit_date).
    """
    root = Path(project_path)
    if not (root / ".git").exists():
        return None, None

    def _run_git(args: list[str]) -> str | None:
        try:
            result = subprocess.run(
                ["git"] + args,
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0:
                return result.stdout.strip()
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass
        return None

    # Last commit date
    last_raw = _run_git(["log", "-1", "--format=%aI"])
    last_date = _parse_iso(last_raw) if last_raw else None

    # First commit date (oldest)
    first_raw = _run_git(["log", "--reverse", "--format=%aI", "--max-count=1"])
    first_date = _parse_iso(first_raw) if first_raw else None

    return first_date, last_date


def _parse_iso(s: str) -> datetime | None:
    """Parse ISO 8601 date string to datetime."""
    try:
        return datetime.fromisoformat(s)
    except (ValueError, TypeError):
        return None


def extract_file_mtime(project_path: str | Path) -> datetime | None:
    """Get the most recent mtime of .py files in the project."""
    root = Path(project_path)
    latest_mtime = 0.0
    for py in root.rglob("*.py"):
        try:
            mt = py.stat().st_mtime
            if mt > latest_mtime:
                latest_mtime = mt
        except OSError:
            continue
    if latest_mtime > 0:
        return datetime.fromtimestamp(latest_mtime, tz=timezone.utc)
    return None


def estimate_time_anchor(project_path: str | Path) -> TimeAnchor:
    """Estimate the project's development time window."""
    anchor = TimeAnchor()

    # 1. Git dates (highest confidence)
    first_commit, last_commit = extract_git_dates(project_path)
    if first_commit and last_commit:
        anchor.earliest = first_commit
        anchor.latest = last_commit
        anchor.confidence = "high"
        anchor.sources.append("git-log")
        return anchor

    # 2. File mtime (low confidence)
    mtime = extract_file_mtime(project_path)
    if mtime:
        anchor.latest = mtime
        anchor.confidence = "low"
        anchor.sources.append("file-mtime")

    return anchor


def validate_anchor_with_pypi(
    anchor: TimeAnchor,
    package_dates: dict[str, datetime],
) -> TimeAnchor:
    """Cross-validate time anchor with PyPI release dates.

    If pinned package versions have release dates that cluster around
    a different time than the git anchor, adjust.

    Args:
        anchor: Current time anchor estimate.
        package_dates: {package_name: release_datetime} from PyPI API.

    Returns:
        Possibly adjusted TimeAnchor.
    """
    if not package_dates:
        return anchor

    dates = sorted(package_dates.values())
    earliest_pkg = dates[0]
    latest_pkg = dates[-1]

    new_anchor = TimeAnchor(
        earliest=anchor.earliest,
        latest=anchor.latest,
        confidence=anchor.confidence,
        sources=list(anchor.sources),
    )

    # If no git dates, use package dates
    if not anchor.latest:
        new_anchor.latest = latest_pkg
        new_anchor.earliest = earliest_pkg
        new_anchor.confidence = "medium"
        new_anchor.sources.append("pypi-release-dates")
        return new_anchor

    # If git dates exist, cross-validate
    if anchor.latest and latest_pkg:
        delta = abs((anchor.latest - latest_pkg).days)
        if delta > 365:
            # Large discrepancy: package pins are much older/newer than git
            new_anchor.sources.append(f"pypi-cross-validate(delta={delta}d)")
            # Use the more recent of the two as the anchor
            if latest_pkg > anchor.latest:
                new_anchor.latest = latest_pkg
                new_anchor.confidence = "medium"
            # If packages are older, keep git date but note it
        else:
            new_anchor.sources.append("pypi-cross-validate(consistent)")

    return new_anchor
