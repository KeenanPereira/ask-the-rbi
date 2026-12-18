"""Turn regulator pages and PDFs into plain text plus a little metadata.

Nothing here touches the network, so it is all unit-tested from fixtures.
"""
from __future__ import annotations

import io
import re
from datetime import datetime
from urllib.parse import urljoin

from bs4 import BeautifulSoup

RBI_REF = re.compile(r"RBI/\d{4}-\d{2,4}/\d+")
LONG_DATE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(\d{1,2}),\s*(\d{4})\b"
)
# Gazette style, used by FEMA notifications: "the 04th December, 2026"
GAZETTE_DATE = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s+"
    r"(January|February|March|April|May|June|July|August|September|October|November|December),?\s+(\d{4})\b"
)
FEMA_REF = re.compile(r"FEMA[\w.()\-]*/\d{4}-RB")
PAGE_FOOTER = re.compile(r"^Page \d+ of \d+$", re.I)
BLOCK_TAGS = ("p", "tr", "li", "h1", "h2", "h3", "h4", "h5", "div")


def parse_date(text: str) -> str:
    """'September 18, 2026' or 'Dec 15, 2026' -> '2026-09-18'. '' if no date."""
    text = re.sub(r"\s+", " ", text.strip())
    for fmt in ("%B %d, %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            pass
    found = []
    m = LONG_DATE.search(text)
    if m:
        found.append((m.start(), f"{m.group(2)} {m.group(1)} {m.group(3)}"))
    m = GAZETTE_DATE.search(text)
    if m:
        found.append((m.start(), " ".join(m.groups())))
    if not found:
        return ""
    # the first date on the page is the issue date; later ones cite older circulars
    try:
        return datetime.strptime(min(found)[1], "%d %B %Y").date().isoformat()
    except ValueError:
        return ""


def clean_text(text: str) -> str:
    """Normalise whitespace but keep paragraph breaks, which the chunker uses."""
    text = text.replace("\xa0", " ").replace("\r", "").replace("\u200b", "")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    out: list[str] = []
    for ln in lines:
        if ln:
            out.append(ln)
        elif out and out[-1] != "":
            out.append("")
    return "\n".join(out).strip()


def _block_text(node) -> str:
    """Text of an HTML fragment with one line per block element."""
    for br in node.find_all("br"):
        br.replace_with("\n")
    for cell in node.find_all(("td", "th")):
        cell.insert_after(" ")  # keep table cells apart: "Tier 1" "9%" not "Tier 19%"
    for tag in node.find_all(BLOCK_TAGS):
        tag.insert_before("\n\n")
        tag.insert_after("\n\n")
    return clean_text(node.get_text())


def parse_rbi_notification(html: str, url: str, doc_id: str):
    """Parse one RBI notification page. Returns None when the id has no notification."""
    from .models import Circular

    soup = BeautifulSoup(html, "html.parser")
    body = soup.select_one("table.tablebg table.td") or soup.select_one("table.td")
    if body is None:
        return None
    title = ""
    for cell in soup.select("table.tablebg td.tableheader"):
        b = cell.find("b")
        if b and b.get_text(strip=True):
            title = re.sub(r"\s+", " ", b.get_text(" ", strip=True))
            break
    text = _block_text(body)
    if not title or len(text) < 200:
        return None
    head = text[:600]
    ref = RBI_REF.search(head) or FEMA_REF.search(head)
    return Circular(
        id=doc_id,
        source="RBI",
        title=title,
        ref_no=ref.group(0) if ref else "",
        issued_on=parse_date(head),
        url=url,
        text=text,
    )


def parse_sebi_listing(html: str, base_url: str) -> list[str]:
    """Circular page links on a SEBI listing page, in page order, no repeats."""
    soup = BeautifulSoup(html, "html.parser")
    seen: dict[str, None] = {}
    for a in soup.find_all("a", href=True):
        href = urljoin(base_url, a["href"])
        if re.search(r"/legal/circulars/[^/]+/[^/]+_\d+\.html$", href):
            seen.setdefault(href, None)
    return list(seen)


def parse_sebi_page(html: str, url: str) -> dict:
    """Title, date, circular number and PDF link from one SEBI circular page."""
    soup = BeautifulSoup(html, "html.parser")
    date_el = soup.select_one(".date_value h5")
    ref = ""
    id_area = soup.select_one(".id_area")
    if id_area:
        spans = [s.get_text(" ", strip=True) for s in id_area.find_all("span")]
        if len(spans) >= 2:
            ref = spans[-1].replace("\u200b", "").strip()
    pdf_url = ""
    title = ""
    frame = soup.find("iframe", src=True)
    if frame:
        m = re.search(r"file=(https?://[^'\"&]+\.pdf)", frame["src"], flags=re.I)
        if m:
            pdf_url = m.group(1)
        title = frame.get("title", "").strip()
    if not title:
        h1 = soup.find("h1")
        title = h1.get_text(" ", strip=True) if h1 else ""
    m = re.search(r"_(\d+)\.html$", url)
    return {
        "id": f"sebi-{m.group(1)}" if m else "",
        "title": re.sub(r"\s+", " ", title),
        "issued_on": parse_date(date_el.get_text()) if date_el else "",
        "ref_no": ref,
        "pdf_url": pdf_url,
    }


def pdf_to_text(data: bytes) -> str:
    """Text of a PDF, page by page. Scanned PDFs come back empty (no OCR here)."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = []
    for page in reader.pages:
        raw = page.extract_text() or ""
        pages.append(_unwrap_pdf_lines(raw))
    return clean_text("\n\n".join(pages))


def _unwrap_pdf_lines(raw: str) -> str:
    """PDF text breaks a line at the page margin. Join those, keep real paragraphs.

    A new paragraph starts after a blank line, or at a line that looks like a
    numbered clause ("3.", "3.1", "(a)", "i.").
    """
    clause = re.compile(r"^(\(?[0-9]{1,3}(\.[0-9]{1,3})*[.)]|\(?[a-zA-Z]{1,4}[.)])\s")
    paras: list[str] = []
    cur: list[str] = []
    for ln in raw.replace("\r", "").split("\n"):
        ln = re.sub(r"\s+", " ", ln).strip()
        if PAGE_FOOTER.match(ln):
            continue
        if not ln:
            if cur:
                paras.append(" ".join(cur))
                cur = []
            continue
        if cur and clause.match(ln) and cur[-1].endswith((".", ":", ";")):
            paras.append(" ".join(cur))
            cur = []
        cur.append(ln)
    if cur:
        paras.append(" ".join(cur))
    return "\n\n".join(paras)
