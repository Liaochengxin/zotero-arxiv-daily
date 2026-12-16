"""Tests for the GitHub retrievers: pure helpers, API mapping, sent-state."""

from pathlib import Path

from zotero_arxiv_daily.retriever.github_retriever import (
    compose_repo_abstract,
    parse_trending_html,
)

FIXTURE_DIR = Path(__file__).resolve().parent


def test_parse_trending_html_extracts_owner_repo():
    page = (FIXTURE_DIR / "github_trending_example.html").read_text()
    assert parse_trending_html(page) == ["owner1/repo-one", "owner2/repo.two"]


def test_parse_trending_html_empty_page():
    assert parse_trending_html("<html><body></body></html>") == []


def test_compose_repo_abstract_combines_description_and_readme():
    result = compose_repo_abstract("Short description", "# Title\nReadme body")
    assert result == "Short description\n\n# Title\nReadme body"


def test_compose_repo_abstract_truncates_to_4000_chars():
    result = compose_repo_abstract("", "x" * 5000)
    assert len(result) == 4000


def test_compose_repo_abstract_description_only_fallback():
    assert compose_repo_abstract("Only description", "") == "Only description"
    assert compose_repo_abstract("", "") == ""
