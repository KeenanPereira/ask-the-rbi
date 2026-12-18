"""Download recent RBI notifications and SEBI circulars, politely.

Sources (official pages only):
  RBI   https://www.rbi.org.in/notifications_rss.xml  -> newest notification id
        https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=<id>&Mode=0
  SEBI  https://www.sebi.gov.in/sebiweb/home/HomeAction.do?doListing=yes&sid=1&ssid=7&smid=0
        each circular page, then the PDF it embeds

Manners: one request at a time, a pause between requests, an honest User-Agent,
every response cached on disk so a rerun asks the site for nothing it already
has. Anything that answers with an error or a bot check is skipped, never retried
around.
"""
from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path

import httpx

from .models import Circular
from .parse import parse_rbi_notification, parse_sebi_listing, parse_sebi_page, pdf_to_text

USER_AGENT = "ask-the-rbi/0.1 (personal research project; github.com/KeenanPereira/ask-the-rbi)"
RBI_RSS = "https://www.rbi.org.in/notifications_rss.xml"
RBI_PAGE = "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id={id}&Mode=0"
SEBI_LISTING = "https://www.sebi.gov.in/sebiweb/home/HomeAction.do?doListing=yes&sid=1&ssid=7&smid=0"
SEBI_ALLOWED_PDF = re.compile(r"^https://www\.sebi\.gov\.in/sebi_data/attachdocs/[\w\-/]+\.pdf$", re.I)


class PoliteClient:
    def __init__(self, cache_dir: Path, delay: float = 2.0):
        self.cache_dir = cache_dir
        self.delay = delay
        self.requests_made = 0
        self._last = 0.0
        self._http = httpx.Client(
            headers={"User-Agent": USER_AGENT}, timeout=60, follow_redirects=True
        )

    def get(self, url: str, suffix: str, use_cache: bool = True) -> bytes | None:
        """Body of `url`, or None if the site said no. Cached by URL."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / (hashlib.sha1(url.encode()).hexdigest()[:16] + suffix)
        if use_cache and path.exists():
            return path.read_bytes()
        wait = self.delay - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        try:
            r = self._http.get(url)
        except httpx.HTTPError:
            return None
        finally:
            self._last = time.monotonic()
            self.requests_made += 1
        if r.status_code != 200:
            return None
        path.write_bytes(r.content)
        return r.content


def newest_rbi_id(rss_xml: str) -> int:
    ids = [int(x) for x in re.findall(r"NotificationUser\.aspx\?Id=(\d+)", rss_xml)]
    if not ids:
        raise ValueError("no notification ids in the RBI feed")
    return max(ids)


def fetch_rbi(client: PoliteClient, count: int) -> list[Circular]:
    rss = client.get(RBI_RSS, ".xml", use_cache=False)
    if rss is None:
        return []
    top = newest_rbi_id(rss.decode("utf-8-sig", errors="replace"))
    docs = []
    for nid in range(top, top - count, -1):
        url = RBI_PAGE.format(id=nid)
        body = client.get(url, ".html")
        if body is None:
            continue
        doc = parse_rbi_notification(body.decode("utf-8", errors="replace"), url, f"rbi-{nid}")
        if doc:
            docs.append(doc)
    return docs


def fetch_sebi(client: PoliteClient, limit: int) -> list[Circular]:
    listing = client.get(SEBI_LISTING, ".html", use_cache=False)
    if listing is None:
        return []
    docs = []
    for url in parse_sebi_listing(listing.decode("utf-8", errors="replace"), SEBI_LISTING)[:limit]:
        page = client.get(url, ".html")
        if page is None:
            continue
        meta = parse_sebi_page(page.decode("utf-8", errors="replace"), url)
        if not meta["id"] or not SEBI_ALLOWED_PDF.match(meta["pdf_url"]):
            continue
        pdf = client.get(meta["pdf_url"], ".pdf")
        if pdf is None or not pdf.startswith(b"%PDF"):
            continue
        try:
            text = pdf_to_text(pdf)
        except Exception:
            continue
        if len(text) < 200:  # a scanned PDF: no text layer, and no OCR in this project
            continue
        docs.append(
            Circular(
                id=meta["id"],
                source="SEBI",
                title=meta["title"],
                ref_no=meta["ref_no"],
                issued_on=meta["issued_on"],
                url=url,
                text=text,
            )
        )
    return docs
