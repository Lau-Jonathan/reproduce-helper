"""Tests for reproduce_helper.resolver.time_anchor."""

from __future__ import annotations

import subprocess
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from reproduce_helper.resolver.time_anchor import (
    TimeAnchor,
    extract_git_dates,
    extract_file_mtime,
    estimate_time_anchor,
    validate_anchor_with_pypi,
    _parse_iso,
)


# ────────────────────────────────────────────────────────────────
# _parse_iso
# ────────────────────────────────────────────────────────────────

class TestParseIso:
    def test_valid_iso(self):
        dt = _parse_iso("2024-06-15T10:30:00+00:00")
        assert dt is not None
        assert dt.year == 2024
        assert dt.month == 6

    def test_invalid(self):
        assert _parse_iso("not-a-date") is None

    def test_none(self):
        assert _parse_iso(None) is None


# ────────────────────────────────────────────────────────────────
# extract_git_dates
# ────────────────────────────────────────────────────────────────

class TestExtractGitDates:
    def test_no_git_dir(self, tmp_path: Path):
        first, last = extract_git_dates(tmp_path)
        assert first is None
        assert last is None

    def test_with_git(self, tmp_path: Path):
        # Create a fake .git dir and mock subprocess
        (tmp_path / ".git").mkdir()

        mock_result_last = MagicMock()
        mock_result_last.returncode = 0
        mock_result_last.stdout = "2024-06-15T10:00:00+00:00"

        mock_result_first = MagicMock()
        mock_result_first.returncode = 0
        mock_result_first.stdout = "2024-01-01T08:00:00+00:00"

        with patch("subprocess.run", side_effect=[mock_result_last, mock_result_first]):
            first, last = extract_git_dates(tmp_path)

        assert last is not None
        assert last.year == 2024
        assert last.month == 6
        assert first is not None
        assert first.month == 1

    def test_git_command_fails(self, tmp_path: Path):
        (tmp_path / ".git").mkdir()
        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stdout = ""

        with patch("subprocess.run", return_value=mock_result):
            first, last = extract_git_dates(tmp_path)

        assert first is None
        assert last is None


# ────────────────────────────────────────────────────────────────
# extract_file_mtime
# ────────────────────────────────────────────────────────────────

class TestExtractFileMtime:
    def test_with_py_files(self, tmp_path: Path):
        (tmp_path / "a.py").write_text("pass")
        (tmp_path / "b.py").write_text("pass")
        result = extract_file_mtime(tmp_path)
        assert result is not None
        assert isinstance(result, datetime)

    def test_no_py_files(self, tmp_path: Path):
        (tmp_path / "readme.md").write_text("hello")
        result = extract_file_mtime(tmp_path)
        assert result is None

    def test_empty_dir(self, tmp_path: Path):
        result = extract_file_mtime(tmp_path)
        assert result is None


# ────────────────────────────────────────────────────────────────
# estimate_time_anchor
# ────────────────────────────────────────────────────────────────

class TestEstimateTimeAnchor:
    def test_from_git(self, tmp_path: Path):
        (tmp_path / ".git").mkdir()
        d1 = "2024-01-01T00:00:00+00:00"
        d2 = "2024-12-01T00:00:00+00:00"
        mock1 = MagicMock(returncode=0, stdout=d2)
        mock2 = MagicMock(returncode=0, stdout=d1)

        with patch("subprocess.run", side_effect=[mock1, mock2]):
            anchor = estimate_time_anchor(tmp_path)

        assert anchor.confidence == "high"
        assert "git-log" in anchor.sources
        assert anchor.latest.month == 12
        assert anchor.earliest.month == 1

    def test_from_mtime(self, tmp_path: Path):
        (tmp_path / "test.py").write_text("pass")
        anchor = estimate_time_anchor(tmp_path)
        assert anchor.confidence == "low"
        assert "file-mtime" in anchor.sources
        assert anchor.latest is not None


# ────────────────────────────────────────────────────────────────
# TimeAnchor properties
# ────────────────────────────────────────────────────────────────

class TestTimeAnchorProperties:
    def test_midpoint(self):
        a = TimeAnchor(
            earliest=datetime(2024, 1, 1, tzinfo=timezone.utc),
            latest=datetime(2024, 7, 1, tzinfo=timezone.utc),
        )
        mid = a.midpoint
        assert mid is not None
        assert mid.month in (3, 4)  # roughly April

    def test_midpoint_no_earliest(self):
        a = TimeAnchor(latest=datetime(2024, 7, 1, tzinfo=timezone.utc))
        assert a.midpoint == a.latest

    def test_anchor_date(self):
        a = TimeAnchor(
            earliest=datetime(2024, 1, 1, tzinfo=timezone.utc),
            latest=datetime(2024, 7, 1, tzinfo=timezone.utc),
        )
        assert a.anchor_date == a.latest

    def test_anchor_date_no_latest(self):
        a = TimeAnchor(earliest=datetime(2024, 1, 1, tzinfo=timezone.utc))
        assert a.anchor_date == a.earliest


# ────────────────────────────────────────────────────────────────
# validate_anchor_with_pypi
# ────────────────────────────────────────────────────────────────

class TestValidateAnchorWithPypi:
    def test_empty_package_dates(self):
        anchor = TimeAnchor(latest=datetime(2024, 6, 1, tzinfo=timezone.utc))
        result = validate_anchor_with_pypi(anchor, {})
        assert result.latest == anchor.latest

    def test_no_git_dates_uses_pypi(self):
        anchor = TimeAnchor()
        pkg_dates = {
            "torch": datetime(2024, 3, 1, tzinfo=timezone.utc),
            "numpy": datetime(2024, 5, 1, tzinfo=timezone.utc),
        }
        result = validate_anchor_with_pypi(anchor, pkg_dates)
        assert result.confidence == "medium"
        assert "pypi-release-dates" in result.sources
        assert result.latest.month == 5

    def test_consistent_dates(self):
        anchor = TimeAnchor(
            latest=datetime(2024, 6, 1, tzinfo=timezone.utc),
            confidence="high",
            sources=["git-log"],
        )
        pkg_dates = {
            "torch": datetime(2024, 5, 15, tzinfo=timezone.utc),
        }
        result = validate_anchor_with_pypi(anchor, pkg_dates)
        assert "consistent" in result.sources[-1]

    def test_large_discrepancy_adjusts(self):
        anchor = TimeAnchor(
            latest=datetime(2022, 1, 1, tzinfo=timezone.utc),
            confidence="high",
            sources=["git-log"],
        )
        pkg_dates = {
            "torch": datetime(2024, 6, 1, tzinfo=timezone.utc),
        }
        result = validate_anchor_with_pypi(anchor, pkg_dates)
        assert result.latest.year == 2024  # adjusted to newer package date
        assert result.confidence == "medium"
