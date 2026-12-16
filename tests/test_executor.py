"""Tests for zotero_arxiv_daily.executor: normalize_path_patterns, filter_corpus, fetch_zotero_corpus, E2E."""

from datetime import datetime

import numpy as np
import pytest
from omegaconf import OmegaConf

from zotero_arxiv_daily.executor import Executor, max_pool_rerank, normalize_path_patterns
from zotero_arxiv_daily.protocol import CorpusPaper, Paper
from zotero_arxiv_daily.reranker.base import BaseReranker


# ---------------------------------------------------------------------------
# normalize_path_patterns — migrated from test_include_path.py
# ---------------------------------------------------------------------------


def test_normalize_path_patterns_rejects_single_string_for_include_path():
    with pytest.raises(TypeError, match="config.zotero.include_path must be a list"):
        normalize_path_patterns("2026/survey/**", "include_path")


def test_normalize_path_patterns_accepts_list_config_for_include_path():
    include_path = OmegaConf.create(["2026/survey/**", "2026/reading-group/**"])
    assert normalize_path_patterns(include_path, "include_path") == [
        "2026/survey/**",
        "2026/reading-group/**",
    ]


def test_normalize_path_patterns_rejects_single_string_for_ignore_path():
    with pytest.raises(TypeError, match="config.zotero.ignore_path must be a list"):
        normalize_path_patterns("archive/**", "ignore_path")


def test_normalize_path_patterns_accepts_list_config_for_ignore_path():
    ignore_path = OmegaConf.create(["archive/**", "2025/**"])
    assert normalize_path_patterns(ignore_path, "ignore_path") == ["archive/**", "2025/**"]


def test_normalize_path_patterns_accepts_empty_list():
    assert normalize_path_patterns([], "ignore_path") == []


def test_normalize_path_patterns_accepts_none():
    assert normalize_path_patterns(None, "include_path") is None


# ---------------------------------------------------------------------------
# filter_corpus — migrated from test_include_path.py
# ---------------------------------------------------------------------------


def _make_executor(include_patterns=None, ignore_patterns=None):
    executor = Executor.__new__(Executor)
    executor.include_path_patterns = normalize_path_patterns(include_patterns, "include_path") if include_patterns else None
    executor.ignore_path_patterns = normalize_path_patterns(ignore_patterns, "ignore_path") if ignore_patterns else None
    return executor


def test_filter_corpus_matches_any_path_against_any_pattern():
    executor = _make_executor(include_patterns=["2026/survey/**", "2026/reading-group/**"])
    corpus = [
        CorpusPaper(title="Survey Paper", abstract="", added_date=datetime(2026, 1, 1), paths=["2026/survey/topic-a", "archive/misc"]),
        CorpusPaper(title="Reading Group Paper", abstract="", added_date=datetime(2026, 1, 2), paths=["notes/inbox", "2026/reading-group/week-1"]),
        CorpusPaper(title="Excluded Paper", abstract="", added_date=datetime(2026, 1, 3), paths=["2025/other/topic"]),
    ]
    filtered = executor.filter_corpus(corpus)
    assert [p.title for p in filtered] == ["Survey Paper", "Reading Group Paper"]


def test_filter_corpus_excludes_papers_matching_ignore_path():
    executor = _make_executor(ignore_patterns=["archive/**", "2025/**"])
    corpus = [
        CorpusPaper(title="Active Paper", abstract="", added_date=datetime(2026, 1, 1), paths=["2026/survey/topic-a"]),
        CorpusPaper(title="Archived Paper", abstract="", added_date=datetime(2026, 1, 2), paths=["archive/misc"]),
        CorpusPaper(title="Old Paper", abstract="", added_date=datetime(2026, 1, 3), paths=["2025/other/topic"]),
    ]
    filtered = executor.filter_corpus(corpus)
    assert [p.title for p in filtered] == ["Active Paper"]


def test_filter_corpus_ignore_path_takes_precedence_over_include_path():
    executor = _make_executor(include_patterns=["2026/**"], ignore_patterns=["2026/ignore/**"])
    corpus = [
        CorpusPaper(title="Included Paper", abstract="", added_date=datetime(2026, 1, 1), paths=["2026/survey/topic-a"]),
        CorpusPaper(title="Ignored Paper", abstract="", added_date=datetime(2026, 1, 2), paths=["2026/ignore/topic-b"]),
    ]
    filtered = executor.filter_corpus(corpus)
    assert [p.title for p in filtered] == ["Included Paper"]


def test_filter_corpus_no_filters_returns_all():
    executor = _make_executor()
    corpus = [
        CorpusPaper(title="Paper A", abstract="", added_date=datetime(2026, 1, 1), paths=["foo"]),
        CorpusPaper(title="Paper B", abstract="", added_date=datetime(2026, 1, 2), paths=["bar"]),
    ]
    filtered = executor.filter_corpus(corpus)
    assert filtered == corpus


# ---------------------------------------------------------------------------
# fetch_zotero_corpus
# ---------------------------------------------------------------------------


def test_fetch_zotero_corpus(config, monkeypatch):
    from tests.canned_responses import make_stub_zotero_client

    stub_zot = make_stub_zotero_client()
    monkeypatch.setattr("zotero_arxiv_daily.executor.zotero.Zotero", lambda *a, **kw: stub_zot)

    executor = Executor.__new__(Executor)
    executor.config = config
    corpus = executor.fetch_zotero_corpus()

    assert len(corpus) == 2
    assert corpus[0].title == "Stub Paper 1"
    assert "survey/topic-a" in corpus[0].paths[0]


def test_fetch_zotero_corpus_paper_with_zero_collections(config, monkeypatch):
    from tests.canned_responses import make_stub_zotero_client

    items = [
        {
            "data": {
                "title": "No Collection Paper",
                "abstractNote": "Abstract.",
                "dateAdded": "2026-03-01T00:00:00Z",
                "collections": [],
            }
        }
    ]
    stub_zot = make_stub_zotero_client(items=items)
    monkeypatch.setattr("zotero_arxiv_daily.executor.zotero.Zotero", lambda *a, **kw: stub_zot)

    executor = Executor.__new__(Executor)
    executor.config = config
    corpus = executor.fetch_zotero_corpus()

    assert len(corpus) == 1
    assert corpus[0].paths == []


# ---------------------------------------------------------------------------
# E2E: Executor.run()
# ---------------------------------------------------------------------------


def test_run_end_to_end(config, monkeypatch, tmp_path):
    """Full pipeline: Zotero fetch -> filter -> retrieve -> rerank -> TLDR -> email."""
    import smtplib

    from omegaconf import open_dict

    from tests.canned_responses import (
        make_sample_corpus,
        make_sample_paper,
        make_stub_openai_client,
        make_stub_smtp,
        make_stub_zotero_client,
    )

    # Config: source=["arxiv"], reranker="api", send_empty=false
    with open_dict(config):
        config.executor.source = ["arxiv"]
        config.executor.reranker = "api"
        config.executor.send_empty = False

    # 1. Stub pyzotero
    stub_zot = make_stub_zotero_client()
    monkeypatch.setattr("zotero_arxiv_daily.executor.zotero.Zotero", lambda *a, **kw: stub_zot)

    # 2. Stub OpenAI (for reranker + TLDR/affiliations)
    stub_client = make_stub_openai_client()
    monkeypatch.setattr("zotero_arxiv_daily.executor.OpenAI", lambda **kw: stub_client)
    monkeypatch.setattr("zotero_arxiv_daily.reranker.api.OpenAI", lambda **kw: stub_client)
    retrieved = [
        make_sample_paper(title="E2E Paper 1", score=None),
        make_sample_paper(title="E2E Paper 2", score=None),
    ]

    # Import to register the arxiv retriever
    import zotero_arxiv_daily.retriever.arxiv_retriever  # noqa: F401

    from zotero_arxiv_daily.retriever.base import registered_retrievers

    monkeypatch.setattr(
        registered_retrievers["arxiv"],
        "retrieve_papers",
        lambda self: retrieved,
    )
    # Keep mark_sent from writing state files into the repository working tree
    monkeypatch.setattr(
        registered_retrievers["arxiv"],
        "_state_file_path",
        lambda self: str(tmp_path / "arxiv_window_state.json"),
    )

    # 4. Stub SMTP
    sent = []
    monkeypatch.setattr(smtplib, "SMTP", make_stub_smtp(sent))

    # 5. Stub sleep (reranker/retriever)
    monkeypatch.setattr("zotero_arxiv_daily.retriever.base.sleep", lambda _: None)

    # 6. Run
    executor = Executor(config)
    executor.run()

    # Assertions
    assert len(sent) == 1, "Email should have been sent"
    _, _, email_body = sent[0]
    assert "text/html" in email_body


def test_run_no_papers_send_empty_false(config, monkeypatch):
    """When no papers are found and send_empty=false, no email is sent."""
    import smtplib

    from omegaconf import open_dict

    from tests.canned_responses import make_stub_openai_client, make_stub_smtp, make_stub_zotero_client

    with open_dict(config):
        config.executor.source = ["arxiv"]
        config.executor.reranker = "api"
        config.executor.send_empty = False

    stub_zot = make_stub_zotero_client()
    monkeypatch.setattr("zotero_arxiv_daily.executor.zotero.Zotero", lambda *a, **kw: stub_zot)

    stub_client = make_stub_openai_client()
    monkeypatch.setattr("zotero_arxiv_daily.executor.OpenAI", lambda **kw: stub_client)
    monkeypatch.setattr("zotero_arxiv_daily.reranker.api.OpenAI", lambda **kw: stub_client)

    import zotero_arxiv_daily.retriever.arxiv_retriever  # noqa: F401

    from zotero_arxiv_daily.retriever.base import registered_retrievers

    monkeypatch.setattr(registered_retrievers["arxiv"], "retrieve_papers", lambda self: [])

    sent = []
    monkeypatch.setattr(smtplib, "SMTP", make_stub_smtp(sent))
    monkeypatch.setattr("zotero_arxiv_daily.retriever.base.sleep", lambda _: None)

    executor = Executor(config)
    executor.run()

    assert len(sent) == 0, "No email should be sent when no papers and send_empty=false"


def test_run_no_papers_send_empty_true(config, monkeypatch, tmp_path):
    """When no papers are found and send_empty=true, empty email is sent."""
    import smtplib

    from omegaconf import open_dict

    from tests.canned_responses import make_stub_openai_client, make_stub_smtp, make_stub_zotero_client

    with open_dict(config):
        config.executor.source = ["arxiv"]
        config.executor.reranker = "api"
        config.executor.send_empty = True

    stub_zot = make_stub_zotero_client()
    monkeypatch.setattr("zotero_arxiv_daily.executor.zotero.Zotero", lambda *a, **kw: stub_zot)

    stub_client = make_stub_openai_client()
    monkeypatch.setattr("zotero_arxiv_daily.executor.OpenAI", lambda **kw: stub_client)
    monkeypatch.setattr("zotero_arxiv_daily.reranker.api.OpenAI", lambda **kw: stub_client)

    import zotero_arxiv_daily.retriever.arxiv_retriever  # noqa: F401

    from zotero_arxiv_daily.retriever.base import registered_retrievers

    monkeypatch.setattr(registered_retrievers["arxiv"], "retrieve_papers", lambda self: [])
    # Keep mark_sent from writing state files into the repository working tree
    monkeypatch.setattr(
        registered_retrievers["arxiv"],
        "_state_file_path",
        lambda self: str(tmp_path / "arxiv_window_state.json"),
    )

    sent = []
    monkeypatch.setattr(smtplib, "SMTP", make_stub_smtp(sent))
    monkeypatch.setattr("zotero_arxiv_daily.retriever.base.sleep", lambda _: None)

    executor = Executor(config)
    executor.run()

    assert len(sent) == 1, "Email should be sent even with no papers when send_empty=true"
    _, _, body = sent[0]
    assert "text/html" in body


# ---------------------------------------------------------------------------
# fetch_stars_corpus — GitHub stars as a second interest corpus
# ---------------------------------------------------------------------------


import copy
import json


class FakeResponse:
    def __init__(self, json_data=None, status_code=200):
        self._json = json_data
        self.status_code = status_code

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def make_executor(config, monkeypatch, tmp_path, **github_overrides):
    """Build an Executor with a github-enabled config, cwd in tmp_path."""
    from tests.retriever.test_github_retriever import make_github_config

    monkeypatch.chdir(tmp_path)
    cfg = make_github_config(copy.deepcopy(config), **github_overrides)
    cfg.executor.source = ["arxiv"]
    return Executor(cfg)


def _fake_star(full_name, starred_at, pushed_at, description="desc"):
    return {
        "starred_at": starred_at,
        "repo": {"full_name": full_name, "description": description, "pushed_at": pushed_at},
    }


def test_fetch_stars_corpus_builds_and_caches(config, monkeypatch, tmp_path):
    import zotero_arxiv_daily.executor as exec_mod

    executor = make_executor(config, monkeypatch, tmp_path)
    pages = {
        1: [_fake_star("a/one", "2026-12-01T00:00:00Z", "2026-12-10T00:00:00Z"),
            _fake_star("a/two", "2026-11-20T00:00:00Z", "2026-12-09T00:00:00Z")],
        2: [],
    }
    readme_calls = []

    def fake_get(url, params=None, headers=None, timeout=None):
        if url.endswith("/user/starred"):
            return FakeResponse(json_data=pages[params["page"]])
        readme_calls.append(url)
        return FakeResponse(json_data={"content": __import__("base64").b64encode(b"readme text").decode()})

    monkeypatch.setattr(exec_mod.requests, "get", fake_get)
    monkeypatch.setattr(exec_mod, "sleep", lambda _: None)
    corpus = executor.fetch_stars_corpus()
    assert len(corpus) == 2
    assert corpus[0].title == "a/one"
    assert corpus[0].abstract == "desc\n\nreadme text"
    assert corpus[0].paths == ["github-stars"]
    assert len(readme_calls) == 2

    # Second run: cache hit, no README fetches
    corpus2 = executor.fetch_stars_corpus()
    assert len(readme_calls) == 2
    assert corpus2[0].abstract == corpus[0].abstract


def test_fetch_stars_corpus_reembeds_pushed_repo(config, monkeypatch, tmp_path):
    import zotero_arxiv_daily.executor as exec_mod

    executor = make_executor(config, monkeypatch, tmp_path)
    star_v1 = _fake_star("a/one", "2026-12-01T00:00:00Z", "2026-12-10T00:00:00Z")
    star_v2 = _fake_star("a/one", "2026-12-01T00:00:00Z", "2026-12-15T00:00:00Z")
    pages = {1: [star_v1], 2: []}
    readme_calls = []

    def fake_get(url, params=None, headers=None, timeout=None):
        if url.endswith("/user/starred"):
            return FakeResponse(json_data=pages[params["page"]])
        readme_calls.append(url)
        return FakeResponse(json_data={"content": __import__("base64").b64encode(b"r").decode()})

    monkeypatch.setattr(exec_mod.requests, "get", fake_get)
    monkeypatch.setattr(exec_mod, "sleep", lambda _: None)
    executor.fetch_stars_corpus()
    pages[1] = [star_v2]
    executor.fetch_stars_corpus()
    assert len(readme_calls) == 2  # re-fetched because pushed_at changed


def test_fetch_stars_corpus_disabled_without_token(config, monkeypatch, tmp_path):
    executor = make_executor(config, monkeypatch, tmp_path, token=None)
    assert executor.fetch_stars_corpus() == []


def test_fetch_stars_corpus_transient_readme_failure_not_cached(config, monkeypatch, tmp_path):
    """A None README (404 or transient error) yields a description-only
    abstract for this run but is never written to the cache, so the next
    run re-attempts the fetch."""
    import zotero_arxiv_daily.executor as exec_mod

    executor = make_executor(config, monkeypatch, tmp_path)
    pages = {1: [_fake_star("a/one", "2026-12-01T00:00:00Z", "2026-12-10T00:00:00Z")], 2: []}

    def fake_get(url, params=None, headers=None, timeout=None):
        return FakeResponse(json_data=pages[params["page"]])

    monkeypatch.setattr(exec_mod.requests, "get", fake_get)
    monkeypatch.setattr(exec_mod, "sleep", lambda _: None)
    readme_attempts = []

    def failing_readme(full_name, headers):
        readme_attempts.append(full_name)
        return None

    monkeypatch.setattr(exec_mod, "fetch_readme", failing_readme)

    corpus = executor.fetch_stars_corpus()
    assert len(readme_attempts) == 1
    assert corpus[0].abstract == "desc"  # description-only fallback for this run

    cache_file = tmp_path / ".github" / "state" / "github_stars_cache.json"
    assert cache_file.exists()
    assert "a/one" not in json.loads(cache_file.read_text())

    # Next run re-attempts the fetch because nothing was cached
    executor.fetch_stars_corpus()
    assert len(readme_attempts) == 2


# ---------------------------------------------------------------------------
# max_pool_rerank
# ---------------------------------------------------------------------------


class ScriptedReranker(BaseReranker):
    """Returns a fixed similarity matrix per corpus, in call order."""

    def __init__(self, matrices):
        self.matrices = list(matrices)

    def get_similarity_score(self, s1, s2):
        return self.matrices.pop(0)


def _paper(title):
    return Paper(source="github_search", title=title, authors=[], abstract="a", url="")


def _corpus_paper(title):
    return CorpusPaper(title=title, abstract="c", added_date=datetime(2026, 1, 1), paths=["p"])


def test_max_pool_rerank_takes_best_score_per_candidate():
    # Single-item corpora: time-decay weight is exactly [1.0], so score = 10 * sim.
    # Corpus 1 favors b/one; corpus 2 favors a/two.
    r1 = np.array([[0.9], [0.1]])  # candidates x corpus1
    r2 = np.array([[0.2], [0.95]])  # candidates x corpus2
    reranker = ScriptedReranker([r1, r2])
    candidates = [_paper("b/one"), _paper("a/two")]
    corpora = [[_corpus_paper("x")], [_corpus_paper("z")]]
    ranked = max_pool_rerank(candidates, corpora, reranker)
    scores = {p.title: p.score for p in ranked}
    assert scores["b/one"] == pytest.approx(9.0)  # max(9.0, 2.0)
    assert scores["a/two"] == pytest.approx(9.5)  # max(1.0, 9.5)
    assert ranked[0].title == "a/two"


def test_max_pool_rerank_skips_empty_corpus():
    r1 = np.array([[0.5, 0.5], [0.5, 0.5]])
    reranker = ScriptedReranker([r1])
    candidates = [_paper("b/one"), _paper("a/two")]
    ranked = max_pool_rerank(candidates, [[], [_corpus_paper("x"), _corpus_paper("y")]], reranker)
    assert len(ranked) == 2


def test_max_pool_rerank_min_score_filter():
    r1 = np.array([[0.01, 0.01], [0.9, 0.9]])
    reranker = ScriptedReranker([r1])
    candidates = [_paper("weak"), _paper("strong")]
    ranked = max_pool_rerank(candidates, [[_corpus_paper("x"), _corpus_paper("y")]], reranker, min_score=4.0)
    assert [p.title for p in ranked] == ["strong"]


def test_max_pool_rerank_empty_candidates():
    reranker = ScriptedReranker([])
    assert max_pool_rerank([], [[_corpus_paper("x")]], reranker) == []


# ---------------------------------------------------------------------------
# Executor.run() — GitHub search/trending flow
# ---------------------------------------------------------------------------


class StubGithubRetriever:
    def __init__(self, papers):
        self._papers = papers
        self.name = "github_search"
        self.sent = []

    def retrieve_papers(self):
        return list(self._papers)

    def mark_sent(self, papers):
        self.sent.extend(papers)


def test_run_delivers_github_sections_and_marks_sent(config, monkeypatch, tmp_path):
    import zotero_arxiv_daily.executor as exec_mod

    executor = make_executor(config, monkeypatch, tmp_path)
    monkeypatch.setattr(exec_mod.Executor, "fetch_zotero_corpus",
                        lambda self: [_corpus_paper("zotero source")])
    monkeypatch.setattr(exec_mod.Executor, "filter_corpus", lambda self, c: c)
    monkeypatch.setattr(exec_mod.Executor, "fetch_stars_corpus",
                        lambda self: [_corpus_paper("starred source")])

    repo = Paper(source="github_search", title="a/one", authors=[], abstract="repo desc",
                 url="https://github.com/a/one", stars=10)
    stub = StubGithubRetriever([repo])
    executor.retrievers = {"github_search": stub}
    executor.reranker = ScriptedReranker([np.array([[0.9]]), np.array([[0.9]])])

    tldrs = []
    monkeypatch.setattr(Paper, "generate_tldr",
                        lambda self, client, params: tldrs.append(self.title) or "tldr")
    sent_html = {}
    monkeypatch.setattr(exec_mod, "send_email", lambda cfg, html: sent_html.update(html=html))

    executor.run()

    assert "GitHub &middot; picked for you" in sent_html["html"]
    assert repo.score == pytest.approx(9.0)  # max over two single-item corpora: 10 * 0.9
    assert tldrs == ["a/one"]
    assert [p.title for p in stub.sent] == ["a/one"]


def test_run_skips_github_when_disabled(config, monkeypatch, tmp_path):
    import zotero_arxiv_daily.executor as exec_mod

    executor = make_executor(config, monkeypatch, tmp_path, enabled=False, token=None)
    monkeypatch.setattr(exec_mod.Executor, "fetch_zotero_corpus",
                        lambda self: [_corpus_paper("zotero source")])
    monkeypatch.setattr(exec_mod.Executor, "filter_corpus", lambda self, c: c)

    stub = StubGithubRetriever([_paper("a/one")])
    executor.retrievers = {"github_search": stub}
    executor.reranker = ScriptedReranker([np.array([[0.5]])])
    star_calls = []
    monkeypatch.setattr(exec_mod.Executor, "fetch_stars_corpus",
                        lambda self: star_calls.append(1) or [])
    retrieve_calls = []
    monkeypatch.setattr(stub, "retrieve_papers",
                        lambda: retrieve_calls.append(1) or list(stub._papers))
    monkeypatch.setattr(Paper, "generate_tldr", lambda self, client, params: "tldr")
    monkeypatch.setattr(Paper, "generate_affiliations", lambda self, client, params: None)
    emails = []
    monkeypatch.setattr(exec_mod, "send_email", lambda cfg, html: emails.append(html))

    executor.run()  # non-empty corpus, but GitHub disabled → no stars fetch, no repos
    assert star_calls == []
    assert retrieve_calls == []
    assert emails == []  # zero papers + zero repos + send_empty=false → no email


def test_run_routes_trending_repos_to_trending_section(config, monkeypatch, tmp_path):
    import zotero_arxiv_daily.executor as exec_mod

    executor = make_executor(config, monkeypatch, tmp_path)
    monkeypatch.setattr(exec_mod.Executor, "fetch_zotero_corpus",
                        lambda self: [_corpus_paper("zotero source")])
    monkeypatch.setattr(exec_mod.Executor, "filter_corpus", lambda self, c: c)
    monkeypatch.setattr(exec_mod.Executor, "fetch_stars_corpus", lambda self: [])

    repo = Paper(source="github_trending", title="t/rend", authors=[], abstract="repo desc",
                 url="https://github.com/t/rend", stars=42)
    stub = StubGithubRetriever([repo])
    stub.name = "github_trending"
    executor.retrievers = {"github_trending": stub}
    executor.reranker = ScriptedReranker([np.array([[0.9]])])

    monkeypatch.setattr(Paper, "generate_tldr", lambda self, client, params: "tldr")
    sent_html = {}
    monkeypatch.setattr(exec_mod, "send_email", lambda cfg, html: sent_html.update(html=html))

    executor.run()

    html = sent_html["html"]
    assert "GitHub &middot; trending today" in html
    assert "GitHub &middot; picked for you" not in html
    # Rendered exactly once as a repo link (anchor text); the raw title also
    # appears inside the href URL. Absence from the papers section is implied
    # by "picked for you" (the only other section) not being in the email.
    assert html.count(">t/rend</a>") == 1
    assert [p.title for p in stub.sent] == ["t/rend"]


# ---------------------------------------------------------------------------
# GitHub failure degradation — stars fetch and run()-level errors never abort
# ---------------------------------------------------------------------------


def test_fetch_stars_corpus_first_page_failure_returns_empty(config, monkeypatch, tmp_path):
    import zotero_arxiv_daily.executor as exec_mod

    executor = make_executor(config, monkeypatch, tmp_path)

    def failing_get(url, params=None, headers=None, timeout=None):
        raise RuntimeError("HTTP 401")

    monkeypatch.setattr(exec_mod.requests, "get", failing_get)
    assert executor.fetch_stars_corpus() == []


def test_fetch_stars_corpus_keeps_partial_pages_on_failure(config, monkeypatch, tmp_path):
    import zotero_arxiv_daily.executor as exec_mod

    executor = make_executor(config, monkeypatch, tmp_path)

    def fake_get(url, params=None, headers=None, timeout=None):
        if url.endswith("/user/starred"):
            if params["page"] == 1:
                return FakeResponse(json_data=[
                    _fake_star("a/one", "2026-12-01T00:00:00Z", "2026-12-10T00:00:00Z")
                ])
            raise RuntimeError("rate limited")
        return FakeResponse(json_data={
            "content": __import__("base64").b64encode(b"readme text").decode()
        })

    monkeypatch.setattr(exec_mod.requests, "get", fake_get)
    monkeypatch.setattr(exec_mod, "sleep", lambda _: None)
    corpus = executor.fetch_stars_corpus()
    assert len(corpus) == 1  # page 1 kept despite page 2 failing
    assert corpus[0].title == "a/one"
    # Cache write still happens for whatever was fetched
    cache_file = tmp_path / ".github" / "state" / "github_stars_cache.json"
    assert "a/one" in json.loads(cache_file.read_text())


def test_run_continues_papers_when_github_flow_raises(config, monkeypatch, tmp_path):
    import zotero_arxiv_daily.executor as exec_mod

    executor = make_executor(config, monkeypatch, tmp_path)
    monkeypatch.setattr(exec_mod.Executor, "fetch_zotero_corpus",
                        lambda self: [_corpus_paper("zotero source")])
    monkeypatch.setattr(exec_mod.Executor, "filter_corpus", lambda self, c: c)

    def failing_stars(self):
        raise RuntimeError("GitHub API down")

    monkeypatch.setattr(exec_mod.Executor, "fetch_stars_corpus", failing_stars)

    paper = Paper(source="arxiv", title="real paper", authors=[], abstract="a", url="u")
    paper_stub = StubGithubRetriever([paper])
    gh_stub = StubGithubRetriever([_paper("a/one")])
    executor.retrievers = {"arxiv": paper_stub, "github_search": gh_stub}
    executor.reranker = ScriptedReranker([np.array([[0.9]])])

    monkeypatch.setattr(Paper, "generate_tldr", lambda self, client, params: "tldr")
    monkeypatch.setattr(Paper, "generate_affiliations", lambda self, client, params: None)
    sent_html = {}
    monkeypatch.setattr(exec_mod, "send_email", lambda cfg, html: sent_html.update(html=html))

    executor.run()  # must not raise

    assert "real paper" in sent_html["html"]  # papers email went out
    assert "GitHub &middot; picked for you" not in sent_html["html"]
