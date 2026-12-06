"""Split shared storage: the census and the federation handshake read the
published DB, and never fall back to the legacy shared location.

When MNEMOSYNE_SHARED_PUBLISHED_DB_PATH / MNEMOSYNE_SHARED_INBOX_DB_PATH are
in use, agents read only the published (verified) DB and write only to the
inbox. The fleet census and the handshake resolve the shared surface through
``fleet_census.shared_db_path``; it must return the published DB, and a
half-configured split (inbox set, published unset) must fail loudly rather
than quietly read ``MNEMOSYNE_SHARED_DB_PATH`` or ``<root>/mnemosyne/data/shared``.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from mnemosyne.core import federation_handshake as fh
from mnemosyne.core import fleet_census


@pytest.fixture
def clean_env(monkeypatch):
    for name in (
        fleet_census.FLEET_ROOT_ENV,
        "MNEMOSYNE_SHARED_DB_PATH",
        fleet_census.SHARED_PUBLISHED_ENV,
        fleet_census.SHARED_INBOX_ENV,
        "MNEMOSYNE_HOME",
        "MNEMOSYNE_FLEET_CENSUS",
        fh.HANDSHAKE_ENV,
        fh.PROBE_TIMEOUT_ENV,
        fh.TOTAL_BUDGET_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_published_path_wins_over_the_legacy_override(tmp_path, clean_env):
    published = tmp_path / "published" / "mnemosyne.db"
    clean_env.setenv("MNEMOSYNE_SHARED_DB_PATH", str(tmp_path / "legacy.db"))
    clean_env.setenv(fleet_census.SHARED_PUBLISHED_ENV, str(published))
    clean_env.setenv(fleet_census.SHARED_INBOX_ENV, str(tmp_path / "inbox.db"))
    assert fleet_census.shared_db_path(tmp_path) == published


def test_half_configured_split_refuses_instead_of_falling_back(tmp_path, clean_env):
    clean_env.setenv("MNEMOSYNE_SHARED_DB_PATH", str(tmp_path / "legacy.db"))
    clean_env.setenv(fleet_census.SHARED_INBOX_ENV, str(tmp_path / "inbox.db"))
    with pytest.raises(fleet_census.SharedPathsUnset):
        fleet_census.shared_db_path(tmp_path)


def test_without_split_the_legacy_resolution_is_unchanged(tmp_path, clean_env):
    assert fleet_census.shared_db_path(tmp_path) == (
        tmp_path / "mnemosyne" / "data" / "shared" / "mnemosyne.db"
    )
    clean_env.setenv("MNEMOSYNE_SHARED_DB_PATH", str(tmp_path / "legacy.db"))
    assert fleet_census.shared_db_path(tmp_path) == tmp_path / "legacy.db"


def test_census_reports_the_published_db(tmp_path, clean_env):
    root = tmp_path / "fleet"
    root.mkdir()
    published = tmp_path / "published" / "mnemosyne.db"
    clean_env.setenv(fleet_census.SHARED_PUBLISHED_ENV, str(published))
    clean_env.setenv(fleet_census.SHARED_INBOX_ENV, str(tmp_path / "inbox.db"))
    report = fleet_census.census(root=root, banks=[])
    assert Path(report["shared_db"]) == published


def test_handshake_scope_fails_closed_on_a_half_configured_split(tmp_path, clean_env):
    root = tmp_path / "fleet"
    home = root / "mnemosyne" / "data" / "mnemosyne.db"
    home.parent.mkdir(parents=True)
    clean_env.setenv(fleet_census.SHARED_INBOX_ENV, str(tmp_path / "inbox.db"))
    candidates, failures = fh._probe_scope(
        home, fleet_root=root, banks=None, shared_db=None, root_db=None,
    )
    assert candidates == []
    assert [f["error_class"] for f in failures] == ["scope_error"]
    assert fleet_census.SHARED_PUBLISHED_ENV in failures[0]["error_message"]
