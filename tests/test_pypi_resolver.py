"""Tests for reproduce_helper.resolver.pypi_resolver."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from reproduce_helper.resolver.pypi_resolver import (
    PyPIRelease,
    ResolvedVersion,
    fetch_pypi_releases,
    filter_releases,
    resolve_version,
    resolve_batch,
)


# ── Fixtures ─────────────────────────────────────────────────────

def _make_releases() -> list[PyPIRelease]:
    """Create a set of fake releases for testing filtering."""
    return [
        PyPIRelease(
            version="2.0.0",
            upload_date=datetime(2024, 6, 1, tzinfo=timezone.utc),
            requires_python=">=3.9",
            has_wheel=True,
        ),
        PyPIRelease(
            version="1.5.0",
            upload_date=datetime(2024, 3, 1, tzinfo=timezone.utc),
            requires_python=">=3.8",
            has_wheel=True,
        ),
        PyPIRelease(
            version="1.0.0",
            upload_date=datetime(2023, 6, 1, tzinfo=timezone.utc),
            requires_python=">=3.7",
            has_wheel=True,
        ),
        PyPIRelease(
            version="0.9.0",
            upload_date=datetime(2023, 1, 1, tzinfo=timezone.utc),
            requires_python=">=3.7",
            has_wheel=False,
            yanked=True,
        ),
    ]


FAKE_PYPI_RESPONSE = {
    "releases": {
        "1.0.0": [
            {
                "upload_time_iso_8601": "2023-06-01T00:00:00Z",
                "packagetype": "bdist_wheel",
                "yanked": False,
                "requires_python": ">=3.7",
            }
        ],
        "1.5.0": [
            {
                "upload_time_iso_8601": "2024-03-01T00:00:00Z",
                "packagetype": "bdist_wheel",
                "yanked": False,
                "requires_python": ">=3.8",
            }
        ],
        "2.0.0": [
            {
                "upload_time_iso_8601": "2024-06-01T00:00:00Z",
                "packagetype": "bdist_wheel",
                "yanked": False,
                "requires_python": ">=3.9",
            }
        ],
    }
}


# ────────────────────────────────────────────────────────────────
# filter_releases
# ────────────────────────────────────────────────────────────────

class TestFilterReleases:
    def test_no_constraints(self):
        rels = _make_releases()
        filtered = filter_releases(rels)
        # Should exclude yanked by default
        assert len(filtered) == 3

    def test_include_yanked(self):
        rels = _make_releases()
        filtered = filter_releases(rels, include_yanked=True)
        assert len(filtered) == 4

    def test_specifier(self):
        rels = _make_releases()
        filtered = filter_releases(rels, specifier=">=1.0,<2.0")
        assert len(filtered) == 2
        versions = {r.version for r in filtered}
        assert versions == {"1.0.0", "1.5.0"}

    def test_exact_pin(self):
        rels = _make_releases()
        filtered = filter_releases(rels, specifier="==1.5.0")
        assert len(filtered) == 1
        assert filtered[0].version == "1.5.0"

    def test_before_date(self):
        rels = _make_releases()
        cutoff = datetime(2024, 1, 1, tzinfo=timezone.utc)
        filtered = filter_releases(rels, before_date=cutoff)
        assert all(r.upload_date <= cutoff for r in filtered)
        assert len(filtered) == 1  # only 1.0.0

    def test_python_version_filter(self):
        rels = _make_releases()
        # Python 3.8 should filter out 2.0.0 (requires >=3.9)
        filtered = filter_releases(rels, python_version="3.8")
        versions = {r.version for r in filtered}
        assert "2.0.0" not in versions
        assert "1.5.0" in versions
        assert "1.0.0" in versions

    def test_combined_constraints(self):
        rels = _make_releases()
        filtered = filter_releases(
            rels,
            specifier=">=1.0",
            python_version="3.9",
            before_date=datetime(2024, 4, 1, tzinfo=timezone.utc),
        )
        versions = {r.version for r in filtered}
        assert versions == {"1.0.0", "1.5.0"}


# ────────────────────────────────────────────────────────────────
# fetch_pypi_releases (mocked)
# ────────────────────────────────────────────────────────────────

class TestFetchPypiReleases:
    @pytest.mark.asyncio
    async def test_successful_fetch(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = FAKE_PYPI_RESPONSE
        mock_resp.raise_for_status = MagicMock()

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.get = AsyncMock(return_value=mock_resp)

        releases = await fetch_pypi_releases("fake-package", client=mock_client)

        assert len(releases) == 3
        # Should be sorted newest first
        assert releases[0].version == "2.0.0"
        assert releases[-1].version == "1.0.0"

    @pytest.mark.asyncio
    async def test_package_not_found(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 404

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.get = AsyncMock(return_value=mock_resp)

        releases = await fetch_pypi_releases("nonexistent-pkg", client=mock_client)
        assert releases == []

    @pytest.mark.asyncio
    async def test_network_error(self):
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.get = AsyncMock(side_effect=httpx.ConnectError("timeout"))

        releases = await fetch_pypi_releases("pkg", client=mock_client)
        assert releases == []


# ────────────────────────────────────────────────────────────────
# resolve_version (mocked)
# ────────────────────────────────────────────────────────────────

class TestResolveVersion:
    @pytest.mark.asyncio
    async def test_exact_pin_found(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = FAKE_PYPI_RESPONSE
        mock_resp.raise_for_status = MagicMock()

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.get = AsyncMock(return_value=mock_resp)

        result = await resolve_version("pkg", "==1.5.0", client=mock_client)
        assert result.resolved_version == "1.5.0"
        assert result.reason == "exact pin"

    @pytest.mark.asyncio
    async def test_exact_pin_not_found(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = FAKE_PYPI_RESPONSE
        mock_resp.raise_for_status = MagicMock()

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.get = AsyncMock(return_value=mock_resp)

        result = await resolve_version("pkg", "==9.9.9", client=mock_client)
        assert result.resolved_version is None
        assert "not found" in result.error

    @pytest.mark.asyncio
    async def test_version_range_with_time(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = FAKE_PYPI_RESPONSE
        mock_resp.raise_for_status = MagicMock()

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.get = AsyncMock(return_value=mock_resp)

        result = await resolve_version(
            "pkg", ">=1.0",
            anchor_date=datetime(2024, 4, 1, tzinfo=timezone.utc),
            client=mock_client,
        )
        # Should pick 1.5.0 (newest before April 2024)
        assert result.resolved_version == "1.5.0"
        assert "best match" in result.reason

    @pytest.mark.asyncio
    async def test_relaxes_time_if_needed(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = FAKE_PYPI_RESPONSE
        mock_resp.raise_for_status = MagicMock()

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.get = AsyncMock(return_value=mock_resp)

        result = await resolve_version(
            "pkg", ">=2.0",
            anchor_date=datetime(2023, 1, 1, tzinfo=timezone.utc),  # before 2.0.0 exists
            client=mock_client,
        )
        # Should relax time constraint and find 2.0.0
        assert result.resolved_version == "2.0.0"
        assert "relaxed" in result.reason

    @pytest.mark.asyncio
    async def test_package_not_found(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 404

        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.get = AsyncMock(return_value=mock_resp)

        result = await resolve_version("nonexistent", client=mock_client)
        assert "not found" in result.error


# ────────────────────────────────────────────────────────────────
# resolve_batch (mocked)
# ────────────────────────────────────────────────────────────────

class TestResolveBatch:
    @pytest.mark.asyncio
    async def test_batch_resolve(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = FAKE_PYPI_RESPONSE
        mock_resp.raise_for_status = MagicMock()

        with patch("reproduce_helper.resolver.pypi_resolver.httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.get = AsyncMock(return_value=mock_resp)
            instance.aclose = AsyncMock()
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            results = await resolve_batch(
                [("pkg-a", ">=1.0"), ("pkg-b", "==1.5.0")],
                python_version="3.10",
            )

        assert len(results) == 2
        assert all(isinstance(r, ResolvedVersion) for r in results)
