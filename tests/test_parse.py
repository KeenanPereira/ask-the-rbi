from pathlib import Path

from asktherbi.fetch import SEBI_ALLOWED_PDF, newest_rbi_id
from asktherbi.parse import (
    _unwrap_pdf_lines,
    clean_text,
    parse_date,
    parse_rbi_notification,
    parse_sebi_listing,
    parse_sebi_page,
)

FIX = Path(__file__).parent / "fixtures"


def read(name):
    return (FIX / name).read_text(encoding="utf-8")


def test_parse_date_formats():
    assert parse_date("September 18, 2026") == "2026-09-18"
    assert parse_date("Dec 15, 2026") == "2026-12-15"
    assert parse_date("issued on  March 3,2025 by") == "2025-03-03"
    assert parse_date("MUMBAI, the 04th December, 2026") == "2026-12-04"
    # the first date wins: later ones usually cite an older circular
    assert parse_date("the 4th December, 2026 ... amends rules dated October 17, 2019") == "2026-12-04"
    assert parse_date("no date here") == ""


def test_clean_text_keeps_paragraphs_drops_noise():
    assert clean_text("a \t b\xa0c\r\n\n\n\n  d  \n") == "a b c\n\nd"


def test_rbi_notification_metadata_and_body():
    doc = parse_rbi_notification(read("rbi_notification.html"), "https://example.org/n?Id=1", "rbi-1")
    assert doc.source == "RBI" and doc.id == "rbi-1"
    assert doc.title == "Test Bank (Paper Clips) Directions, 2026"
    assert doc.ref_no == "RBI/2026-27/999"
    assert doc.issued_on == "2026-09-18"
    assert "more than 500 paper clips" in doc.text
    # site chrome outside the notification table is left out
    assert "Home" not in doc.text and "2025 2024" not in doc.text
    # table cells stay apart
    assert "Tier 19%" not in doc.text and "Tier 1 9%" in doc.text
    # <br> becomes a line break, so the reference and department numbers stay apart
    assert "RBI/2026-27/999\nDOR.TEST" in doc.text


def test_rbi_page_without_a_notification_is_none():
    assert parse_rbi_notification(read("rbi_missing.html"), "u", "rbi-0") is None


def test_sebi_listing_links_are_absolute_unique_and_only_circulars():
    links = parse_sebi_listing(read("sebi_listing.html"), "https://www.sebi.gov.in/sebiweb/home/x.do")
    assert links == [
        "https://www.sebi.gov.in/legal/circulars/dec-2026/first-test-circular_100001.html",
        "https://www.sebi.gov.in/legal/circulars/dec-2026/second-test-circular_100002.html",
    ]


def test_sebi_page_metadata():
    meta = parse_sebi_page(
        read("sebi_circular.html"),
        "https://www.sebi.gov.in/legal/circulars/dec-2026/first-test-circular_100001.html",
    )
    assert meta == {
        "id": "sebi-100001",
        "title": "First test circular",
        "issued_on": "2026-12-15",
        "ref_no": "HO/00/TEST/1/2026",
        "pdf_url": "https://www.sebi.gov.in/sebi_data/attachdocs/dec-2026/1234567890.pdf",
    }
    assert SEBI_ALLOWED_PDF.match(meta["pdf_url"])


def test_pdf_allowlist_rejects_other_hosts():
    assert not SEBI_ALLOWED_PDF.match("https://evil.example/sebi_data/attachdocs/x.pdf")
    assert not SEBI_ALLOWED_PDF.match("https://www.sebi.gov.in/js/x.pdf")


def test_unwrap_pdf_lines_joins_wrapped_lines_and_splits_clauses():
    raw = "Page 1 of 2\n1. Banks shall keep a\nregister of clips.\n2. The register shall be\naudited yearly.\n\nYours faithfully"
    assert _unwrap_pdf_lines(raw) == (
        "1. Banks shall keep a register of clips.\n\n"
        "2. The register shall be audited yearly.\n\n"
        "Yours faithfully"
    )


def test_newest_rbi_id_from_feed():
    xml = "<link>https://www.rbi.org.in/scripts/NotificationUser.aspx?Id=13790&amp;Mode=0</link>" \
          "<link>https://www.rbi.org.in/scripts/NotificationUser.aspx?Id=13793&amp;Mode=0</link>"
    assert newest_rbi_id(xml) == 13793
