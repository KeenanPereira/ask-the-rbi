"""Weekly update: load RBI notifications that are newer than the ones already held.

`data/manifest.jsonl` lists every circular seen (metadata and a hash, no text).
RBI ids only go up, so "new" means an id above the highest one in the manifest.
Running it twice adds nothing the second time.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .fetch import RBI_PAGE, RBI_RSS, newest_rbi_id
from .models import Circular
from .parse import parse_rbi_notification

MANIFEST = Path("data/manifest.jsonl")
MAX_NEW = 80  # a cap, so a broken feed cannot start a long crawl


def entry(d: Circular) -> dict:
    return {"id": d.id, "source": d.source, "ref_no": d.ref_no, "issued_on": d.issued_on,
            "title": d.title, "url": d.url, "hash": d.content_hash[:16]}


def read_manifest(path: Path = MANIFEST) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return {(r := json.loads(line))["id"]: r for line in f if line.strip()}


def write_manifest(rows: dict[str, dict], path: Path = MANIFEST) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    key = lambda r: (r["source"], int(r["id"].rsplit("-", 1)[-1]))
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in sorted(rows.values(), key=key))


def newest_held(ids: Iterable[str]) -> int:
    return max((int(i.split("-")[1]) for i in ids if i.startswith("rbi-")), default=0)


def already_held(in_database: Iterable[str], manifest: dict[str, dict]) -> dict[str, dict]:
    """What this database already has. The manifest stands in when the database is empty.

    GitHub commits a longer manifest every week. A PC that pulls it does not have those
    circulars yet, so its own database decides what is new. The weekly job starts with
    an empty database, so there the manifest decides.
    """
    ids = [i for i in in_database if i.startswith("rbi-")]
    return {i: {} for i in ids} if ids else manifest


def fetch_new(client, held: dict[str, dict], cap: int = MAX_NEW) -> list[Circular]:
    """New notifications, oldest first. Raises if the feed cannot be read, so a block is loud."""
    rss = client.get(RBI_RSS, ".xml", use_cache=False)
    if rss is None:
        raise RuntimeError("the RBI feed did not answer")
    top = newest_rbi_id(rss.decode("utf-8-sig", errors="replace"))
    start = newest_held(held)
    if not start:
        raise RuntimeError("the manifest holds no RBI circulars: run `fetch` first")
    docs = []
    for nid in range(start + 1, min(top, start + cap) + 1):
        url = RBI_PAGE.format(id=nid)
        body = client.get(url, ".html")
        doc = parse_rbi_notification(body.decode("utf-8", errors="replace"), url, f"rbi-{nid}") if body else None
        if doc:
            docs.append(doc)
    return docs
