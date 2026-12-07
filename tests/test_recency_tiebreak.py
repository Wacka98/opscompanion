"""RECENCY_TIEBREAK: milliseconds only when memories share a second."""
from opscompanion.memory_store import format_recency
from opscompanion.settings import enabled

NEW, OLD, OTHER = "Main category is moveis_decoracao", "Main category is beleza_saude", "Team covers SP"
DATES = {
    NEW: "2026-12-07T14:14:08.901234+00:00",
    OLD: "2026-12-07T14:14:08.412000+00:00",
    OTHER: "2026-12-07T14:10:00+00:00",
}


def old_format(hits, dates):
    return "\n".join(f"- [{dates.get(h, '')[:19].replace('T', ' ')} UTC] {h}" for h in hits)


def test_off_matches_old_format():
    hits = [NEW, OLD, OTHER]
    assert format_recency(hits, DATES) == old_format(hits, DATES)


def test_tie_shows_milliseconds_only_for_tied_hits():
    out = format_recency([NEW, OLD, OTHER], DATES, tiebreak=True).splitlines()
    assert out[0] == f"- [2026-12-07 14:14:08.901 UTC] {NEW}"
    assert out[1] == f"- [2026-12-07 14:14:08.412 UTC] {OLD}"
    assert out[2] == f"- [2026-12-07 14:10:00 UTC] {OTHER}"


def test_no_tie_unchanged():
    hits = [NEW, OTHER]
    assert format_recency(hits, DATES, tiebreak=True) == old_format(hits, DATES)


def test_whole_second_time_shows_000():
    dates = {NEW: "2026-12-07T14:14:08.500000+00:00", OLD: "2026-12-07T14:14:08+00:00"}
    out = format_recency([NEW, OLD], dates, tiebreak=True).splitlines()
    assert out[1] == f"- [2026-12-07 14:14:08.000 UTC] {OLD}"


def test_missing_date_left_blank():
    assert format_recency([NEW], {}, tiebreak=True) == f"- [ UTC] {NEW}"


def test_recency_tiebreak_off_by_default(monkeypatch):
    monkeypatch.delenv("RECENCY_TIEBREAK", raising=False)
    assert not enabled("RECENCY_TIEBREAK")
