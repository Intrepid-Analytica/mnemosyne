"""Split shared storage through the MCP tools.

With ``MNEMOSYNE_SHARED_PUBLISHED_DB_PATH`` and
``MNEMOSYNE_SHARED_INBOX_DB_PATH`` set, agents read only the published DB
(opened read-only) and write only to the inbox; shared deletes and edits are
refused. Real temporary DBs and the public dispatcher; nothing is mocked.
"""

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from mnemosyne.core.beam import BeamMemory
from mnemosyne.core.config import ENV_VAR_MAP
from mnemosyne.mcp_tools import _TOOL_HANDLERS, handle_tool_call

PUBLISHED_ENV = "MNEMOSYNE_SHARED_PUBLISHED_DB_PATH"
INBOX_ENV = "MNEMOSYNE_SHARED_INBOX_DB_PATH"
PUBLISHED_FACT = "Surface meta: the published fact about pelicans"

# How every MCP tool reaches shared storage under the split. A new tool fails
# test_every_tool_is_classified until it is added here.
ROUTES = {
    "mnemosyne_shared_recall": "read_published",
    "mnemosyne_shared_stats": "read_published",
    "mnemosyne_shared_remember": "write_inbox",
    "mnemosyne_shared_forget": "refused",
    "mnemosyne_validate": "refused",  # store="surface"; private store unchanged
}
PRIVATE_ONLY = {
    "mnemosyne_remember", "mnemosyne_batch", "mnemosyne_recall",
    "mnemosyne_sleep", "mnemosyne_stats", "mnemosyne_invalidate",
    "mnemosyne_get", "mnemosyne_remember_media", "mnemosyne_triple_add",
    "mnemosyne_triple_query", "mnemosyne_remember_canonical",
    "mnemosyne_recall_canonical", "mnemosyne_forget_canonical",
    "mnemosyne_scratchpad_write", "mnemosyne_scratchpad_read",
    "mnemosyne_scratchpad_clear", "mnemosyne_export", "mnemosyne_update",
    "mnemosyne_forget", "mnemosyne_import", "mnemosyne_diagnose",
    "mnemosyne_graph_query", "mnemosyne_graph_link",
    "mnemosyne_hygiene_audit", "mnemosyne_hygiene_clean",
}


def _file_state(path: Path):
    """Byte hashes of the DB and its WAL, so any write shows.

    A missing WAL and an empty one both hold no frames, so both read as None.
    """
    state = {}
    for p in (path, Path(str(path) + "-wal")):
        data = p.read_bytes() if p.exists() else b""
        state[p.name] = hashlib.sha256(data).hexdigest() if data else None
    return state


def _rows(path: Path):
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as conn:
        return conn.execute(
            "SELECT id, content, veracity FROM working_memory ORDER BY id"
        ).fetchall()


@pytest.fixture
def split(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOSYNE_NO_EMBEDDINGS", "1")
    legacy = tmp_path / "legacy" / "mnemosyne.db"
    monkeypatch.setenv("MNEMOSYNE_SHARED_DB_PATH", str(legacy))
    published = tmp_path / "published" / "mnemosyne.db"
    inbox = tmp_path / "inbox" / "mnemosyne.db"
    published.parent.mkdir()
    writer = BeamMemory(session_id="publisher", db_path=published)
    writer.remember(PUBLISHED_FACT, source="publisher", scope="global",
                    memory_id="sf_published")
    writer.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    writer.conn.close()
    monkeypatch.setenv(PUBLISHED_ENV, str(published))
    monkeypatch.setenv(INBOX_ENV, str(inbox))
    return {"published": published, "inbox": inbox, "legacy": legacy}


def test_every_tool_is_classified():
    assert set(_TOOL_HANDLERS) == set(ROUTES) | PRIVATE_ONLY
    assert not set(ROUTES) & PRIVATE_ONLY


def _calls():
    for name in sorted(_TOOL_HANDLERS):
        if name == "mnemosyne_validate":
            for action in ("attest", "update", "invalidate", "delete"):
                yield name, {"memory_id": "sf_published", "action": action,
                             "store": "surface", "new_content": "edited"}
        else:
            yield name, {"content": "a fact about herons", "query": "pelicans",
                         "memory_id": "sf_published", "subject": "s",
                         "predicate": "p", "object": "o", "key": "k",
                         "value": "v"}


def test_no_tool_changes_the_published_db(split):
    before_state, before_rows = _file_state(split["published"]), _rows(split["published"])
    for name, arguments in _calls():
        try:
            handle_tool_call(name, arguments)
        except Exception:
            pass  # a refused or malformed call is fine; a write is not
        assert _file_state(split["published"]) == before_state, name
    assert _rows(split["published"]) == before_rows
    assert not split["legacy"].exists()


def test_shared_recall_reads_only_the_published_db(split):
    handle_tool_call("mnemosyne_shared_remember", {"content": "inbox-only heron fact"})
    found = handle_tool_call("mnemosyne_shared_recall", {"query": "pelicans"})
    assert [r["id"] for r in found["results"]] == ["sf_published"]
    assert found["published_db"] == str(split["published"])
    missed = handle_tool_call("mnemosyne_shared_recall", {"query": "heron"})
    assert missed["count"] == 0


def test_shared_remember_queues_in_the_inbox_with_its_veracity(split):
    out = handle_tool_call("mnemosyne_shared_remember",
                           {"content": "herons nest in colonies", "veracity": "stated"})
    assert out["status"] == "pending_verification"
    assert [(r[0], r[2]) for r in _rows(split["inbox"])] == [(out["memory_id"], "stated")]
    assert [r[0] for r in _rows(split["published"])] == ["sf_published"]


def test_an_unverified_inbox_fact_outlives_the_working_memory_ttl(split):
    # Inbox rows wait for the verifier, so the working-memory trim that every
    # remember() runs must not delete them, however old they are.
    first = handle_tool_call("mnemosyne_shared_remember",
                             {"content": "herons nest in colonies"})
    with closing(sqlite3.connect(split["inbox"])) as conn, conn:
        conn.execute("UPDATE working_memory SET timestamp = ? WHERE id = ?",
                     ("2020-01-01T00:00:00", first["memory_id"]))
    handle_tool_call("mnemosyne_shared_remember", {"content": "egrets wade"})
    assert first["memory_id"] in [r[0] for r in _rows(split["inbox"])]


@pytest.mark.parametrize("action", ["attest", "update", "invalidate", "delete"])
def test_shared_edits_and_deletes_are_owner_only(split, action):
    before = _rows(split["published"])
    out = handle_tool_call("mnemosyne_validate", {
        "memory_id": "sf_published", "action": action, "store": "surface",
        "new_content": "edited"})
    assert out["error"] == "owner_only"
    forget = handle_tool_call("mnemosyne_shared_forget", {"memory_id": "sf_published"})
    assert forget["error"] == "owner_only"
    assert _rows(split["published"]) == before


def test_shared_stats_reports_both_dbs(split):
    handle_tool_call("mnemosyne_shared_remember", {"content": "herons nest in colonies"})
    out = handle_tool_call("mnemosyne_shared_stats", {})
    assert out["published"]["working"]["total"] == 1
    assert out["inbox"]["working"]["total"] == 1


def test_a_missing_published_db_reads_as_empty_and_is_not_created(split):
    split["published"].unlink()
    out = handle_tool_call("mnemosyne_shared_recall", {"query": "pelicans"})
    assert (out["count"], out["published"]) == (0, False)
    assert handle_tool_call("mnemosyne_shared_stats", {})["published"] == {"exists": False}
    assert not split["published"].exists()


@pytest.mark.parametrize("missing", [PUBLISHED_ENV, INBOX_ENV])
def test_a_half_configured_split_refuses_every_shared_tool(split, monkeypatch, missing):
    monkeypatch.delenv(missing)
    calls = [
        ("mnemosyne_shared_remember", {"content": "herons nest in colonies"}),
        ("mnemosyne_shared_recall", {"query": "pelicans"}),
        ("mnemosyne_shared_forget", {"memory_id": "sf_published"}),
        ("mnemosyne_shared_stats", {}),
        ("mnemosyne_validate", {"memory_id": "sf_published", "action": "attest",
                                "store": "surface"}),
    ]
    for name, arguments in calls:
        assert handle_tool_call(name, arguments)["error"] == "shared_paths_unset", name
    assert not split["legacy"].exists()
    assert not split["inbox"].exists()


def test_the_split_paths_are_config_keys():
    assert ENV_VAR_MAP["shared_published_db_path"] == PUBLISHED_ENV
    assert ENV_VAR_MAP["shared_inbox_db_path"] == INBOX_ENV
