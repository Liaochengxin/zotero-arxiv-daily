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


import pytest

from zotero_arxiv_daily.retriever.github_retriever import fetch_readme


class FakeResponse:
    def __init__(self, json_data=None, status_code=200, text=""):
        self._json = json_data
        self.status_code = status_code
        self.text = text

    def json(self):
        if self._json is None:
            raise ValueError("no json")
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def make_github_config(config, **overrides):
    """Fill source.github defaults on a conftest ``config`` fixture copy."""
    gh = {
        "enabled": True,
        "token": "ghp_fake",
        "search_queries": ["topic:python"],
        "search_min_stars": 5,
        "search_created_since_days": 7,
        "trending_languages": ["python"],
        "min_score": 1.0,
        "max_repo_num": 10,
    }
    gh.update(overrides)
    config.source.github = gh
    return config


@pytest.fixture()
def github_config(config):
    return make_github_config(config)


def test_fetch_readme_decodes_base64(monkeypatch):
    import base64
    import zotero_arxiv_daily.retriever.github_retriever as gh_mod

    content = base64.b64encode("# Cool\nDoes science".encode()).decode()
    seen = {}

    def fake_get(url, headers=None, timeout=None):
        seen["url"] = url
        seen["accept"] = headers["Accept"]
        return FakeResponse(json_data={"content": content})

    monkeypatch.setattr(gh_mod.requests, "get", fake_get)
    text = fetch_readme("owner/repo", {"Accept": "application/vnd.github+json"})
    assert text == "# Cool\nDoes science"
    assert seen["url"] == "https://api.github.com/repos/owner/repo/readme"
    assert seen["accept"] == "application/vnd.github+json"


def test_fetch_readme_returns_none_on_404(monkeypatch):
    import zotero_arxiv_daily.retriever.github_retriever as gh_mod

    monkeypatch.setattr(
        gh_mod.requests, "get",
        lambda url, headers=None, timeout=None: FakeResponse(status_code=404),
    )
    assert fetch_readme("owner/missing", {}) is None


def test_fetch_readme_returns_none_on_request_error(monkeypatch):
    import zotero_arxiv_daily.retriever.github_retriever as gh_mod

    def boom(url, headers=None, timeout=None):
        raise ConnectionError("down")

    monkeypatch.setattr(gh_mod.requests, "get", boom)
    assert fetch_readme("owner/repo", {}) is None


def test_mark_sent_persists_and_seen_filters(tmp_path, monkeypatch, github_config):
    from zotero_arxiv_daily.protocol import Paper
    from zotero_arxiv_daily.retriever.github_retriever import GithubSearchRetriever

    monkeypatch.chdir(tmp_path)  # keep .github/state out of the repo tree
    retriever = GithubSearchRetriever(github_config)
    paper = Paper(source="github_search", title="owner/repo", authors=[],
                  abstract="d", url="https://github.com/owner/repo")
    assert retriever._seen("owner/repo") is False
    retriever.mark_sent([paper])
    assert retriever._seen("owner/repo") is True
    state_path = tmp_path / ".github" / "state" / "github_sent.json"
    assert state_path.exists()


def test_sent_state_shared_between_modes(tmp_path, monkeypatch, github_config):
    from zotero_arxiv_daily.protocol import Paper
    from zotero_arxiv_daily.retriever.github_retriever import (
        GithubSearchRetriever,
        GithubTrendingRetriever,
    )

    monkeypatch.chdir(tmp_path)
    search = GithubSearchRetriever(github_config)
    trending = GithubTrendingRetriever(github_config)
    paper = Paper(source="github_search", title="owner/repo", authors=[],
                  abstract="d", url="https://github.com/owner/repo")
    search.mark_sent([paper])
    assert trending._seen("owner/repo") is True
