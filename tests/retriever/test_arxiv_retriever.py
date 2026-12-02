"""Tests for ArxivRetriever."""

import os
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import feedparser

from zotero_arxiv_daily.retriever.arxiv_retriever import (
    ArxivRetriever,
    _extract_paper_id,
    _run_with_hard_timeout,
    build_search_query,
)
import zotero_arxiv_daily.retriever.arxiv_retriever as arxiv_retriever


def _sleep_and_return(value: str, delay_seconds: float) -> str:
    time.sleep(delay_seconds)
    return value


def _raise_runtime_error() -> None:
    raise RuntimeError("boom")


def _use_state_file(monkeypatch, tmp_path) -> str:
    """Point the retriever's window state at a per-test path."""
    state_path = str(tmp_path / "arxiv_window_state.txt")
    monkeypatch.setattr(ArxivRetriever, "_state_file_path", lambda self: state_path)
    return state_path


def test_arxiv_retriever(config, mock_feedparser, monkeypatch, tmp_path):
    _use_state_file(monkeypatch, tmp_path)
    monkeypatch.setattr("zotero_arxiv_daily.retriever.base.sleep", lambda _: None)

    # Default fixture: primary categories cs.AI / cs.CV are kept, the pure
    # cs.CL entry is dropped as a non-cross-list, and the duplicated id is
    # de-duplicated.
    expected_titles = {"AI Paper One", "Vision Paper Two"}

    # Skip file downloads in convert_to_paper
    monkeypatch.setattr(arxiv_retriever, "extract_text_from_html", lambda paper: None)
    monkeypatch.setattr(arxiv_retriever, "extract_text_from_pdf", lambda paper: None)
    monkeypatch.setattr(arxiv_retriever, "extract_text_from_tar", lambda paper: None)

    retriever = ArxivRetriever(config)
    papers = retriever.retrieve_papers()

    assert set(p.title for p in papers) == expected_titles
    # Categories come from the fixture tags (no arxiv.Client involved)
    categories_by_title = {
        e.title: [t["term"] for t in e.tags] for e in mock_feedparser.entries
    }
    assert all(p.categories == categories_by_title[p.title] for p in papers)


def test_run_with_hard_timeout_returns_value():
    result = _run_with_hard_timeout(
        _sleep_and_return, ("done", 0.01), timeout=1, operation="test op", paper_title="paper"
    )
    assert result == "done"


def test_run_with_hard_timeout_returns_none_on_timeout(monkeypatch):
    warnings: list[str] = []
    monkeypatch.setattr(arxiv_retriever, "logger", SimpleNamespace(warning=warnings.append))
    result = _run_with_hard_timeout(
        _sleep_and_return, ("done", 1.0), timeout=0.01, operation="test op", paper_title="paper"
    )
    assert result is None
    assert "timed out" in warnings[0]


def test_run_with_hard_timeout_returns_none_on_failure(monkeypatch):
    warnings: list[str] = []
    monkeypatch.setattr(arxiv_retriever, "logger", SimpleNamespace(warning=warnings.append))
    result = _run_with_hard_timeout(
        _raise_runtime_error, (), timeout=1, operation="test op", paper_title="paper"
    )
    assert result is None
    assert "boom" in warnings[0]


def test_clean_abstract():
    raw_with_prefix = (
        "arXiv:2609.22090v1 Announce Type: new \n"
        "Abstract: An LLM producing the response pattern associated with a human psychological effect..."
    )
    assert arxiv_retriever._clean_abstract(raw_with_prefix) == (
        "An LLM producing the response pattern associated with a human psychological effect..."
    )

    raw_plain = "Simple abstract without prefix."
    assert arxiv_retriever._clean_abstract(raw_plain) == "Simple abstract without prefix."

    raw_with_html_and_inner_abstract = (
        "<p>arXiv:2609.22090v1 Announce Type: new \n"
        "Abstract: In this work, we introduce Abstract: A Benchmark for evaluation.</p>"
    )
    assert arxiv_retriever._clean_abstract(raw_with_html_and_inner_abstract) == (
        "In this work, we introduce Abstract: A Benchmark for evaluation."
    )

    raw_with_inequalities = (
        "<p>arXiv:2609.22090v1 Announce Type: new \n"
        "Abstract: We prove that x < y > 0 and 0 < a < b under condition C.</p>"
    )
    assert arxiv_retriever._clean_abstract(raw_with_inequalities) == (
        "We prove that x < y > 0 and 0 < a < b under condition C."
    )

    raw_with_br = (
        "<p>arXiv:2609.22090v1 Announce Type: new<br>Abstract: This is the body after br tags.</p>"
    )
    assert arxiv_retriever._clean_abstract(raw_with_br) == "This is the body after br tags."


def test_parse_entry_time():
    from datetime import datetime, timezone
    import time
    st = time.strptime("2026-09-23 12:30:45", "%Y-%m-%d %H:%M:%S")
    dt = arxiv_retriever._parse_entry_time(st)
    assert dt == datetime(2026, 9, 23, 12, 30, 45, tzinfo=timezone.utc)
    assert arxiv_retriever._parse_entry_time(None) == datetime.min.replace(tzinfo=timezone.utc)


def test_extract_authors():
    entry_with_author = SimpleNamespace(author="Alice, Bob, Charlie")
    authors = arxiv_retriever._extract_authors(entry_with_author)
    assert [a.name for a in authors] == ["Alice", "Bob", "Charlie"]

    entry_with_authors_list = SimpleNamespace(
        author="",
        authors=[{"name": "David"}, {"name": "Eva"}]
    )
    authors_from_list = arxiv_retriever._extract_authors(entry_with_authors_list)
    assert [a.name for a in authors_from_list] == ["David", "Eva"]

    entry_empty = SimpleNamespace(author="")
    authors_empty = arxiv_retriever._extract_authors(entry_empty)
    assert [a.name for a in authors_empty] == ["Unknown"]


def test_entry_to_arxiv_result():
    import time
    st = time.strptime("2026-09-23 12:00:00", "%Y-%m-%d %H:%M:%S")
    entry = SimpleNamespace(
        id="oai:arXiv.org:2609.22090v1",
        title="  Recognition, Simulation, \n and Refusal  ",
        author="Joy Bose",
        summary="arXiv:2609.22090v1 Announce Type: new \nAbstract: Test summary.",
        link="https://arxiv.org/abs/2609.22090",
        tags=[{"term": "cs.AI"}, {"term": "cs.CL"}],
        published_parsed=st,
        updated_parsed=st,
        arxiv_comment="10 pages",
        arxiv_journal_ref="Nature",
        arxiv_doi="10.1234/test",
    )
    result = arxiv_retriever._entry_to_arxiv_result(entry)
    assert result.title == "Recognition, Simulation, and Refusal"
    assert [a.name for a in result.authors] == ["Joy Bose"]
    assert result.summary == "Test summary."
    assert result.entry_id == "https://arxiv.org/abs/2609.22090"
    assert result.pdf_url == "https://arxiv.org/pdf/2609.22090v1"
    assert result.source_url() == "https://arxiv.org/src/2609.22090v1"
    assert result.get_short_id() == "2609.22090"
    assert result.primary_category == "cs.AI"
    assert result.categories == ["cs.AI", "cs.CL"]
    assert result.comment == "10 pages"
    assert result.journal_ref == "Nature"
    assert result.doi == "10.1234/test"
    assert result.published.year == 2026
    assert result.published.hour == 12
    assert result.updated.year == 2026
    assert result.updated.hour == 12
    assert len(result.links) == 3

    # Verify authoritative arxiv_primary_category takes precedence over category list order
    entry_with_primary = SimpleNamespace(
        id="oai:arXiv.org:2609.22090v1",
        title="Title",
        author="Author",
        summary="Summary",
        link="https://arxiv.org/abs/2609.22090",
        tags=[{"term": "cs.AI"}, {"term": "cs.LG"}],
        arxiv_primary_category={"term": "cs.LG"},
    )
    result_with_primary = arxiv_retriever._entry_to_arxiv_result(entry_with_primary)
    assert result_with_primary.primary_category == "cs.LG"

    # Verify Atom's arxiv_journal_reference field is mapped to journal_ref
    entry_with_journal_ref = SimpleNamespace(
        id="oai:arXiv.org:2609.22090v1",
        title="Title",
        author="Author",
        summary="Summary",
        link="https://arxiv.org/abs/2609.22090",
        arxiv_journal_reference="Phys. Rev. Lett. 120, 012345 (2025)",
    )
    result_with_journal_ref = arxiv_retriever._entry_to_arxiv_result(entry_with_journal_ref)
    assert result_with_journal_ref.journal_ref == "Phys. Rev. Lett. 120, 012345 (2025)"


def test_retrieve_raw_papers_cross_list(config, mock_feedparser, monkeypatch, tmp_path):
    _use_state_file(monkeypatch, tmp_path)
    monkeypatch.setattr(config.source.arxiv, "include_cross_list", True)
    retriever = ArxivRetriever(config)
    raw = retriever._retrieve_raw_papers()

    # With cross-lists included, the cs.CL-primary entry tagged cs.AI joins
    # the two primary-category entries; the pure cs.CL entry stays excluded.
    expected_titles = {"AI Paper One", "Vision Paper Two", "Cross-Listed Paper Four"}
    assert set(r.title for r in raw) == expected_titles


def test_retrieve_raw_papers_debug_mode(config, mock_feedparser, monkeypatch, tmp_path):
    _use_state_file(monkeypatch, tmp_path)
    monkeypatch.setattr(config.executor, "debug", True)
    monkeypatch.setattr(config.source.arxiv, "include_cross_list", True)
    retriever = ArxivRetriever(config)
    raw = retriever._retrieve_raw_papers()
    assert len(raw) <= 10


def test_retrieve_raw_papers_retries_on_http_failure(config, mock_feedparser, monkeypatch, tmp_path):
    _use_state_file(monkeypatch, tmp_path)
    monkeypatch.setattr(arxiv_retriever, "sleep", lambda _: None)
    calls = []

    def mock_parse_flaky(url):
        calls.append(url)
        if len(calls) < 2:
            return SimpleNamespace(
                status=500,
                feed=SimpleNamespace(title="Server Error"),
                entries=[],
                bozo=False,
            )
        return mock_feedparser

    monkeypatch.setattr(arxiv_retriever.feedparser, "parse", mock_parse_flaky)
    retriever = ArxivRetriever(config)
    raw = retriever._retrieve_raw_papers()
    # One API call failed then succeeded, plus the RSS merge call
    assert len(calls) == 3
    assert any("export.arxiv.org" in c for c in calls)
    assert any("rss.arxiv.org" in c for c in calls)
    assert len(raw) > 0


def test_build_search_query():
    start = datetime(2026, 11, 27, 23, 0, 0, tzinfo=timezone.utc)
    end = datetime(2026, 11, 28, 23, 0, 0, tzinfo=timezone.utc)
    query = build_search_query(["cs.AI", "cs.LG"], start, end)
    assert query == (
        "(cat:cs.AI OR cat:cs.LG) AND submittedDate:[202611272300 TO 202611282300]"
    )


def test_extract_paper_id():
    assert _extract_paper_id("oai:arXiv.org:2611.31347") == "2611.31347"
    assert _extract_paper_id("http://arxiv.org/abs/2611.00001v1") == "2611.00001v1"
    assert _extract_paper_id("https://arxiv.org/abs/2609.22090") == "2609.22090"
    assert _extract_paper_id("garbage-id") == "garbage-id"


def test_entry_to_arxiv_result_api_style_id():
    entry = SimpleNamespace(
        id="http://arxiv.org/abs/2611.00001v1",
        title="AI Paper One",
        author="Alice Alpha, Bob Beta",
        summary="Abstract one.",
        link="http://arxiv.org/abs/2611.00001v1",
        tags=[{"term": "cs.AI"}],
        arxiv_primary_category={"term": "cs.AI"},
    )
    result = arxiv_retriever._entry_to_arxiv_result(entry)
    assert result.entry_id == "http://arxiv.org/abs/2611.00001v1"
    assert result.pdf_url == "https://arxiv.org/pdf/2611.00001v1"
    assert result.source_url() == "https://arxiv.org/src/2611.00001v1"
    assert result.primary_category == "cs.AI"
    assert [a.name for a in result.authors] == ["Alice Alpha", "Bob Beta"]


def test_window_state_roundtrip(config, mock_feedparser, monkeypatch, tmp_path):
    state_path = _use_state_file(monkeypatch, tmp_path)
    monkeypatch.setattr("zotero_arxiv_daily.retriever.base.sleep", lambda _: None)

    # Missing state file -> fresh state with the default lookback window
    retriever = ArxivRetriever(config)
    state = retriever._read_state()
    assert state == {}
    query_start = retriever._query_start(state)
    now = datetime.now(timezone.utc)
    assert now - query_start > timedelta(days=6)

    # After marking papers as sent, the next retriever excludes them
    from zotero_arxiv_daily.protocol import Paper

    retriever.mark_sent([
        Paper(source="arxiv", title="AI Paper One", authors=[], abstract="",
              url="https://arxiv.org/abs/2611.00001v1"),
    ])
    assert os.path.exists(state_path)

    second = ArxivRetriever(config)
    raw = second._retrieve_raw_papers()
    # The sent paper is excluded; the other primary-category entry remains
    assert set(r.title for r in raw) == {"Vision Paper Two"}


def test_mark_sent_empty_papers_persists_state(config, monkeypatch, tmp_path):
    state_path = _use_state_file(monkeypatch, tmp_path)
    retriever = ArxivRetriever(config)
    retriever.mark_sent([])
    assert os.path.exists(state_path)



def test_api_failure_falls_back_to_rss(config, mock_feedparser, monkeypatch, tmp_path):
    _use_state_file(monkeypatch, tmp_path)
    monkeypatch.setattr(arxiv_retriever, "sleep", lambda _: None)

    def mock_parse_api_blocked(url):
        if "export.arxiv.org" in url:
            return SimpleNamespace(status=403, entries=[], bozo=False)
        if "rss.arxiv.org" in url:
            return mock_feedparser
        raise AssertionError(f"unexpected url {url}")

    monkeypatch.setattr(arxiv_retriever.feedparser, "parse", mock_parse_api_blocked)
    retriever = ArxivRetriever(config)
    raw = retriever._retrieve_raw_papers()
    assert set(r.title for r in raw) == {"AI Paper One", "Vision Paper Two"}


def test_both_sources_failing_raises(config, mock_feedparser, monkeypatch, tmp_path):
    _use_state_file(monkeypatch, tmp_path)
    monkeypatch.setattr(arxiv_retriever, "sleep", lambda _: None)

    def mock_parse_all_blocked(url):
        return SimpleNamespace(status=403, entries=[], bozo=False)

    monkeypatch.setattr(arxiv_retriever.feedparser, "parse", mock_parse_all_blocked)
    import pytest

    retriever = ArxivRetriever(config)
    with pytest.raises(Exception):
        retriever._retrieve_raw_papers()
