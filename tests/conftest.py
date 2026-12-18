import os
import shutil
import tempfile
from pathlib import Path

import pytest

from asktherbi.models import read_jsonl

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).parent / "fixtures"
SAMPLE = ROOT / "data" / "sample" / "circulars.sample.jsonl"


@pytest.fixture(scope="session")
def sample_docs():
    return list(read_jsonl(SAMPLE))


@pytest.fixture(scope="session")
def database_url():
    """DATABASE_URL in CI (pgvector service container), a throwaway pgserver locally."""
    url = os.environ.get("DATABASE_URL")
    if url:
        yield url
        return
    pgserver = pytest.importorskip("pgserver", reason="no DATABASE_URL and pgserver not installed")
    tmp = Path(tempfile.mkdtemp(prefix="asktherbi-pg-"))
    server = pgserver.get_server(tmp)
    try:
        yield server.get_uri()
    finally:
        server.cleanup()
        shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture()
def conn(database_url):
    """A connection to an empty schema. Tables are dropped before and after each test."""
    import psycopg

    with psycopg.connect(database_url) as c:
        c.execute("DROP TABLE IF EXISTS chunks, documents CASCADE")
        c.commit()
        yield c
        c.rollback()
        c.execute("DROP TABLE IF EXISTS chunks, documents CASCADE")
        c.commit()
