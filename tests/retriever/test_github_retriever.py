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


def test_search_retriever_queries_and_filters(monkeypatch, github_config, tmp_path):
    import zotero_arxiv_daily.retriever.github_retriever as gh_mod
    from zotero_arxiv_daily.retriever.github_retriever import GithubSearchRetriever

    monkeypatch.chdir(tmp_path)
    calls = []

    def fake_get(url, params=None, headers=None, timeout=None):
        calls.append((url, params))
        return FakeResponse(json_data={"items": [
            {"full_name": "a/one", "stargazers_count": 10, "description": "one",
             "html_url": "https://github.com/a/one", "topics": ["ml"]},
            {"full_name": "a/two", "stargazers_count": 2, "description": "low stars",
             "html_url": "https://github.com/a/two", "topics": []},
            {"full_name": "a/one", "stargazers_count": 10, "description": "dup",
             "html_url": "https://github.com/a/one", "topics": []},
        ]})

    monkeypatch.setattr(gh_mod.requests, "get", fake_get)
    monkeypatch.setattr(gh_mod, "fetch_readme", lambda name, headers: None)
    retriever = GithubSearchRetriever(github_config)
    raw = retriever._retrieve_raw_papers()
    assert [r["full_name"] for r in raw] == ["a/one"]
    url, params = calls[0]
    assert url == "https://api.github.com/search/repositories"
    assert "created:>" in params["q"] and "topic:python" in params["q"]
    assert params["sort"] == "stars"

    papers = [retriever.convert_to_paper(r) for r in raw]
    assert papers[0].source == "github_search"
    assert papers[0].title == "a/one"
    assert papers[0].abstract == "one"
    assert papers[0].stars == 10
    assert papers[0].categories == ["ml"]


def test_search_retriever_skips_seen_repos(monkeypatch, github_config, tmp_path):
    import zotero_arxiv_daily.retriever.github_retriever as gh_mod
    from zotero_arxiv_daily.protocol import Paper
    from zotero_arxiv_daily.retriever.github_retriever import GithubSearchRetriever

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gh_mod.requests, "get", lambda url, params=None, headers=None, timeout=None:
                        FakeResponse(json_data={"items": [
                            {"full_name": "old/repo", "stargazers_count": 9,
                             "description": "", "html_url": "", "topics": []}]}))
    retriever = GithubSearchRetriever(github_config)
    retriever.mark_sent([Paper(source="github_search", title="old/repo", authors=[],
                               abstract="", url="")])
    assert retriever._retrieve_raw_papers() == []


def test_search_retriever_continues_after_query_failure(monkeypatch, github_config, tmp_path):
    import zotero_arxiv_daily.retriever.github_retriever as gh_mod
    from zotero_arxiv_daily.retriever.github_retriever import GithubSearchRetriever

    github_config.source.github.search_queries = ["topic:ok", "topic:boom"]
    monkeypatch.chdir(tmp_path)
    # _get_json retries with 10s sleeps; neutralize them to keep the test fast.
    monkeypatch.setattr(gh_mod.time, "sleep", lambda s: None)

    def fake_get(url, params=None, headers=None, timeout=None):
        if "topic:boom" in params["q"]:
            raise RuntimeError("rate limited")
        return FakeResponse(json_data={"items": [
            {"full_name": "b/fine", "stargazers_count": 9,
             "description": "", "html_url": "", "topics": []}]})

    monkeypatch.setattr(gh_mod.requests, "get", fake_get)
    retriever = GithubSearchRetriever(github_config)
    raw = retriever._retrieve_raw_papers()
    assert [r["full_name"] for r in raw] == ["b/fine"]


def test_trending_retriever_scrapes_and_resolves_metadata(monkeypatch, github_config, tmp_path):
    import zotero_arxiv_daily.retriever.github_retriever as gh_mod
    from zotero_arxiv_daily.retriever.github_retriever import GithubTrendingRetriever

    monkeypatch.chdir(tmp_path)
    page = (FIXTURE_DIR / "github_trending_example.html").read_text()

    def fake_get(url, params=None, headers=None, timeout=None):
        if url.startswith("https://github.com/trending"):
            return FakeResponse(status_code=200, text=page)
        return FakeResponse(json_data={
            "full_name": "owner1/repo-one", "stargazers_count": 100,
            "description": "desc", "html_url": "https://github.com/owner1/repo-one",
            "topics": ["science"],
        })

    monkeypatch.setattr(gh_mod.requests, "get", fake_get)
    monkeypatch.setattr(gh_mod, "fetch_readme", lambda name, headers: None)
    retriever = GithubTrendingRetriever(github_config)
    raw = retriever._retrieve_raw_papers()
    assert raw == [{"full_name": "owner1/repo-one"}, {"full_name": "owner2/repo.two"}]
    paper = retriever.convert_to_paper(raw[0])
    assert paper.source == "github_trending"
    assert paper.title == "owner1/repo-one"
    assert paper.stars == 100


def test_trending_retriever_degrades_on_scrape_failure(monkeypatch, github_config, tmp_path):
    import zotero_arxiv_daily.retriever.github_retriever as gh_mod
    from zotero_arxiv_daily.retriever.github_retriever import GithubTrendingRetriever

    monkeypatch.chdir(tmp_path)

    def fake_get(url, params=None, headers=None, timeout=None):
        raise RuntimeError("blocked")

    monkeypatch.setattr(gh_mod.requests, "get", fake_get)
    retriever = GithubTrendingRetriever(github_config)
    assert retriever._retrieve_raw_papers() == []
