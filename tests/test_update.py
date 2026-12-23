from pathlib import Path

import pytest

from asktherbi import db, update
from asktherbi.embed import HashEmbedder

PAGE = (Path(__file__).parent / "fixtures" / "rbi_notification.html").read_bytes()


class FakeClient:
    def __init__(self, top, rss=True):
        self.top, self.rss, self.pages = top, rss, []

    def get(self, url, suffix, use_cache=True):
        if suffix == ".xml":
            return f"<link>NotificationUser.aspx?Id={self.top}</link>".encode() if self.rss else None
        self.pages.append(url)
        return PAGE


def test_only_newer_notifications_are_fetched():
    client = FakeClient(top=103)
    docs = update.fetch_new(client, {"rbi-101": {}, "sebi-999999": {}})
    assert [d.id for d in docs] == ["rbi-102", "rbi-103"] and len(client.pages) == 2


def test_nothing_new_makes_no_page_requests():
    client = FakeClient(top=103)
    assert update.fetch_new(client, {"rbi-103": {}}) == [] and client.pages == []


def test_a_blocked_feed_is_an_error():
    with pytest.raises(RuntimeError):
        update.fetch_new(FakeClient(1, rss=False), {"rbi-1": {}})


def test_a_long_gap_is_capped():
    assert len(update.fetch_new(FakeClient(top=500), {"rbi-100": {}}, cap=5)) == 5


def test_manifest_round_trip_and_repeat_load(tmp_path, conn):
    docs = update.fetch_new(FakeClient(top=102), {"rbi-101": {}})
    path = tmp_path / "m.jsonl"
    update.write_manifest({d.id: update.entry(d) for d in docs}, path)
    held = update.read_manifest(path)
    assert list(held) == ["rbi-102"] and "text" not in held["rbi-102"]
    assert update.fetch_new(FakeClient(top=102), held) == []
    emb = HashEmbedder()
    db.create_schema(conn, emb.dim)
    assert db.load_circulars(conn, docs, emb)["loaded"] == 1
    assert db.load_circulars(conn, docs, emb)["skipped"] == 1


def test_the_database_decides_what_is_new_and_the_manifest_only_when_it_is_empty():
    manifest = {"rbi-103": {}, "sebi-9": {}}
    assert update.already_held(["rbi-101", "sebi-9"], manifest) == {"rbi-101": {}}
    assert update.already_held([], manifest) == manifest
