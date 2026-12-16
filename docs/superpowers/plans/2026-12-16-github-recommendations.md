# GitHub Recommendations Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add GitHub repository recommendations (search-mode + trending-mode) to the daily email, anchored to the Zotero corpus and the user's GitHub stars.

**Architecture:** Two new retriever plugins (`github_search`, `github_trending`) sharing one base class and one `source.github` config node. `Executor` gains `fetch_stars_corpus()` (GitHub stars as a second `CorpusPaper` corpus with a README-text cache) and a `max_pool_rerank()` helper that scores GitHub candidates per corpus and keeps the best score. `render_email` gains two optional sections. Paper behavior is unchanged.

**Tech Stack:** Python 3, requests, hydra/OmegaConf, pytest with monkeypatch + SimpleNamespace stubs (no unittest.mock, per `tests/conftest.py`).

**Spec:** `docs/superpowers/specs/2026-12-16-github-recommendations-design.md`

**Conventions:**
- Run tests with `uv run pytest <path> -v` (slow tests are excluded by default).
- End every commit message with `Co-Authored-By: Claude Code <noreply@anthropic.com>`.
- Tests that touch `.github/state/` must `monkeypatch.chdir(tmp_path)` so state files land in the temp dir, never in the repo tree (see commit `1b339e2`).
- All GitHub calls are read-only; the token comes from `config.source.github.token` (env `GH_PAT`).

**Note on the plan's cache:** the API reranker re-embeds corpus abstracts every run (Zotero abstracts included) — that is existing behavior. The stars cache therefore caches fetched **README text**, keyed by `owner/name` + `pushed_at`, avoiding daily README HTTP fetches. Embeddings follow the normal reranker path.

---

### Task 1: Config node and `Paper.stars` field

**Files:**
- Modify: `config/base.yaml` (add `source.github` after the `chemrxiv` block)
- Modify: `src/zotero_arxiv_daily/protocol.py` (add `stars` field to `Paper`)
- Test: `tests/test_protocol.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_protocol.py`:

```python
def test_paper_stars_defaults_to_none():
    from zotero_arxiv_daily.protocol import Paper

    paper = Paper(source="github_search", title="owner/repo", authors=[],
                  abstract="d", url="https://github.com/owner/repo")
    assert paper.stars is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_protocol.py::test_paper_stars_defaults_to_none -v`
Expected: FAIL — `AttributeError: 'Paper' object has no attribute 'stars'`

- [ ] **Step 3: Add the `stars` field**

In `src/zotero_arxiv_daily/protocol.py`, add to the `Paper` dataclass after `categories`:

```python
    stars: Optional[int] = None
```

- [ ] **Step 4: Add the `source.github` config node**

In `config/base.yaml`, inside `source:` after the `chemrxiv:` block:

```yaml
  github:
    enabled: true # Whether to enable GitHub repository recommendations. Requires token.
    token: null # A GitHub personal access token (classic, read:user scope) for repo search, trending metadata and your starred repos. Injected in Actions as ${oc.env:GH_PAT,null}. Example: ghp_xxx
    search_queries: [] # GitHub search qualifiers for new repos, combined with created:>{date}. Example: ["topic:high-energy-physics", "topic:machine-learning language:python"]
    search_min_stars: 5 # Minimum stars for search-mode repos. Example: 10
    search_created_since_days: 7 # Search window: repos created within the last N days. Example: 3
    trending_languages: [] # Languages to fetch from github.com/trending (daily). Example: ["python", "" ] — empty string means the language-less page. Empty list disables trending mode.
    min_score: 1.0 # Reranker score (0-10) below which GitHub repos are dropped. Example: 1.5
    max_repo_num: 10 # Maximum repos per GitHub email section. Example: 5
```

- [ ] **Step 5: Verify config composes**

Run: `uv run pytest tests/test_main.py -v`
Expected: PASS (default.yaml composes base + custom; the new node has no `???` so it cannot break composition).

- [ ] **Step 6: Run the new protocol test**

Run: `uv run pytest tests/test_protocol.py::test_paper_stars_defaults_to_none -v`
Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add config/base.yaml src/zotero_arxiv_daily/protocol.py tests/test_protocol.py
git commit -m "feat(github): add source.github config node and Paper.stars field

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 2: Pure helpers — abstract composition and trending parser

**Files:**
- Create: `src/zotero_arxiv_daily/retriever/github_retriever.py`
- Create: `tests/retriever/github_trending_example.html`
- Test: `tests/retriever/test_github_retriever.py`

- [ ] **Step 1: Create the trending fixture**

Create `tests/retriever/github_trending_example.html`:

```html
<!DOCTYPE html>
<html>
<body>
<main>
  <nav><a href="/trending/python">Trending</a></nav>
  <article class="Box-row">
    <h2><a href="/owner1/repo-one">Repo One</a></h2>
    <p>Description one</p>
  </article>
  <article class="Box-row">
    <h2 class="h3"><a href="/owner2/repo.two">Repo Two</a></h2>
  </article>
  <article class="Box-row">
    <h2><a href="/owner1/repo-one">Repo One (duplicate)</a></h2>
  </article>
</main>
</body>
</html>
```

- [ ] **Step 2: Write the failing tests**

Create `tests/retriever/test_github_retriever.py`:

```python
"""Tests for the GitHub retrievers: pure helpers, API mapping, sent-state."""

import os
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
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/retriever/test_github_retriever.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'zotero_arxiv_daily.retriever.github_retriever'`

- [ ] **Step 4: Implement the module with the pure helpers**

Create `src/zotero_arxiv_daily/retriever/github_retriever.py`. Task 2 only needs the helpers; the retriever classes come in Tasks 3–5 and are appended to this file:

```python
"""GitHub repository retrievers.

Two registered modes share one ``source.github`` config node and one sent-state
file: ``github_search`` (Search API, on-profile) and ``github_trending``
(github.com/trending scrape, discovery). A repo delivered by either mode is
never delivered again.
"""

import base64
import re
from html.parser import HTMLParser


def compose_repo_abstract(description: str, readme: str) -> str:
    """Combine repo description and README into the text used as the paper abstract."""
    parts = [p for p in (description, readme) if p]
    return "\n\n".join(parts)[:4000]


class _TrendingParser(HTMLParser):
    """Extract ``owner/name`` from anchors inside h2 tags on github.com/trending."""

    def __init__(self):
        super().__init__()
        self.repos: list[str] = []
        self._h2_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag == "h2":
            self._h2_depth += 1
        elif tag == "a" and self._h2_depth:
            href = dict(attrs).get("href") or ""
            if re.fullmatch(r"/[\w.-]+/[\w.-]+", href):
                name = href.lstrip("/")
                if name not in self.repos:
                    self.repos.append(name)

    def handle_endtag(self, tag):
        if tag == "h2" and self._h2_depth:
            self._h2_depth -= 1


def parse_trending_html(page_html: str) -> list[str]:
    parser = _TrendingParser()
    parser.feed(page_html)
    return parser.repos
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/retriever/test_github_retriever.py -v`
Expected: PASS (5 tests)

- [ ] **Step 6: Commit**

```bash
git add src/zotero_arxiv_daily/retriever/github_retriever.py tests/retriever/github_trending_example.html tests/retriever/test_github_retriever.py
git commit -m "feat(github): add repo abstract composition and trending page parser

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 3: README fetch, retriever base class and sent-state

**Files:**
- Modify: `src/zotero_arxiv_daily/retriever/github_retriever.py` (append)
- Modify: `src/zotero_arxiv_daily/retriever/__init__.py` if it imports submodules explicitly (check; the registry import in `base.py` typically pulls all modules — follow however `chemrxiv_retriever` is imported)
- Test: `tests/retriever/test_github_retriever.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/retriever/test_github_retriever.py`:

```python
import pytest
from types import SimpleNamespace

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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/retriever/test_github_retriever.py -v`
Expected: FAIL on the new imports — `ImportError: cannot import name 'fetch_readme'`

- [ ] **Step 3: Implement base class, README fetch and sent-state**

Append to `src/zotero_arxiv_daily/retriever/github_retriever.py`:

```python
import json
import os
import time
from datetime import datetime, timedelta, timezone

import requests
from loguru import logger

from .base import BaseRetriever, register_retriever
from ..protocol import Paper

GITHUB_API = "https://api.github.com"
STATE_DIR = os.path.join(".github", "state")


def fetch_readme(full_name: str, headers: dict) -> str | None:
    """Fetch a repo README as text; None if missing or the request fails."""
    try:
        resp = requests.get(
            f"{GITHUB_API}/repos/{full_name}/readme",
            headers={**headers, "Accept": "application/vnd.github+json"},
            timeout=60,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        return base64.b64decode(data["content"]).decode("utf-8", errors="replace")
    except Exception as exc:
        logger.warning(f"Failed to fetch README of {full_name}: {exc}")
        return None


class GithubRetrieverBase(BaseRetriever):
    """Shared plumbing for both GitHub modes.

    Both read the single ``source.github`` config node and share one sent-state
    file so a repo surfaced by either mode is never delivered twice.
    """

    config_node = "github"

    def __init__(self, config):
        self.config = config
        self.retriever_config = getattr(config.source, self.config_node)
        self._headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {self.retriever_config.token}",
            "User-Agent": "zotero-arxiv-daily",
        }

    def _get_json(self, url: str, params: dict | None = None) -> dict:
        retry_num, delay_time = 3, 10
        for i in range(retry_num):
            try:
                response = requests.get(url, params=params, headers=self._headers, timeout=60)
                response.raise_for_status()
                return response.json()
            except Exception as exc:
                if i == retry_num - 1:
                    logger.warning(f"GitHub request failed permanently: {url}: {exc}")
                    raise
                logger.warning(f"GitHub request failed: {exc}. Retry in {delay_time} seconds.")
                time.sleep(delay_time)

    def _convert_repo(self, repo: dict) -> Paper:
        full_name = repo["full_name"]
        readme = fetch_readme(full_name, self._headers)
        url = repo.get("html_url") or f"https://github.com/{full_name}"
        return Paper(
            source=self.name,
            title=full_name,
            authors=[],
            abstract=compose_repo_abstract(repo.get("description") or "", readme or ""),
            url=url,
            pdf_url=url,
            categories=list(repo.get("topics") or []),
            stars=repo.get("stargazers_count"),
        )

    def _state_file_path(self) -> str:
        configured = self.retriever_config.get("sent_state_file", None)
        if configured:
            return configured
        return os.path.join(STATE_DIR, "github_sent.json")

    def _read_state(self) -> dict:
        path = self._state_file_path()
        if os.path.exists(path):
            try:
                with open(path) as file:
                    state = json.load(file)
                if isinstance(state, dict):
                    return state
            except Exception as exc:
                logger.warning(f"Invalid GitHub sent-state file {path}: {exc}")
        return {}

    def _seen(self, full_name: str) -> bool:
        return full_name in (self._read_state().get("sent_ids") or {})

    def mark_sent(self, papers: list[Paper]) -> None:
        if not papers:
            return
        path = self._state_file_path()
        state = self._read_state()
        sent_ids = state.get("sent_ids") or {}
        for p in papers:
            sent_ids[p.title] = datetime.now(timezone.utc).date().isoformat()
        state["sent_ids"] = sent_ids
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as file:
            json.dump(state, file)


@register_retriever("github_search")
class GithubSearchRetriever(GithubRetrieverBase):
    """New repos matching configured search qualifiers, ranked by stars."""

    def convert_to_paper(self, raw_paper: dict) -> Paper:
        return self._convert_repo(raw_paper)


@register_retriever("github_trending")
class GithubTrendingRetriever(GithubRetrieverBase):
    """Repos on the github.com/trending daily page for configured languages."""

    def convert_to_paper(self, raw_paper: dict) -> Paper:
        repo = self._get_json(f"{GITHUB_API}/repos/{raw_paper['full_name']}")
        return self._convert_repo(repo)
```

- [ ] **Step 4: Ensure the module is imported so the registry picks it up**

Check how retriever modules get imported (open `src/zotero_arxiv_daily/retriever/__init__.py`). If it lists explicit module imports, add:

```python
from . import github_retriever  # noqa: F401
```

If instead it imports each retriever class, follow that style, e.g.:

```python
from .github_retriever import GithubSearchRetriever, GithubTrendingRetriever
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/retriever/test_github_retriever.py -v`
Expected: PASS (10 tests)

- [ ] **Step 6: Commit**

```bash
git add src/zotero_arxiv_daily/retriever/ tests/retriever/test_github_retriever.py
git commit -m "feat(github): add retriever base class, README fetch and shared sent-state

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 4: Search-mode retrieval

**Files:**
- Modify: `src/zotero_arxiv_daily/retriever/github_retriever.py`
- Test: `tests/retriever/test_github_retriever.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/retriever/test_github_retriever.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/retriever/test_github_retriever.py -k search -v`
Expected: FAIL with `AttributeError: 'GithubSearchRetriever' object has no attribute '_retrieve_raw_papers'`

- [ ] **Step 3: Implement `_retrieve_raw_papers` on the search retriever**

Replace the `GithubSearchRetriever` body with:

```python
@register_retriever("github_search")
class GithubSearchRetriever(GithubRetrieverBase):
    """New repos matching configured search qualifiers, ranked by stars."""

    def _retrieve_raw_papers(self) -> list[dict]:
        since = (
            datetime.now(timezone.utc)
            - timedelta(days=self.retriever_config.search_created_since_days)
        ).date().isoformat()
        min_stars = self.retriever_config.search_min_stars
        repos: list[dict] = []
        seen: set[str] = set()
        for query in self.retriever_config.search_queries:
            try:
                result = self._get_json(
                    f"{GITHUB_API}/search/repositories",
                    params={
                        "q": f"created:>{since} {query}",
                        "sort": "stars",
                        "order": "desc",
                        "per_page": 30,
                    },
                )
            except Exception:
                continue  # degradation: one failed query must not kill the run
            for repo in result.get("items", []):
                name = repo.get("full_name")
                if not name or name in seen:
                    continue
                if repo.get("stargazers_count", 0) < min_stars:
                    continue
                if self._seen(name):
                    continue
                seen.add(name)
                repos.append(repo)
        return repos

    def convert_to_paper(self, raw_paper: dict) -> Paper:
        return self._convert_repo(raw_paper)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/retriever/test_github_retriever.py -v`
Expected: PASS (13 tests)

- [ ] **Step 5: Commit**

```bash
git add src/zotero_arxiv_daily/retriever/github_retriever.py tests/retriever/test_github_retriever.py
git commit -m "feat(github): implement search-mode retrieval via GitHub Search API

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 5: Trending-mode retrieval

**Files:**
- Modify: `src/zotero_arxiv_daily/retriever/github_retriever.py`
- Test: `tests/retriever/test_github_retriever.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/retriever/test_github_retriever.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/retriever/test_github_retriever.py -k trending -v`
Expected: FAIL — `AttributeError: ... no attribute '_retrieve_raw_papers'`

- [ ] **Step 3: Implement `_retrieve_raw_papers` on the trending retriever**

Replace the `GithubTrendingRetriever` body with:

```python
@register_retriever("github_trending")
class GithubTrendingRetriever(GithubRetrieverBase):
    """Repos on the github.com/trending daily page for configured languages."""

    def _retrieve_raw_papers(self) -> list[dict]:
        repos: list[dict] = []
        seen: set[str] = set()
        for language in self.retriever_config.trending_languages:
            base = f"https://github.com/trending/{language}" if language else "https://github.com/trending"
            try:
                resp = requests.get(
                    base,
                    params={"since": "daily"},
                    headers={"User-Agent": "zotero-arxiv-daily"},
                    timeout=60,
                )
                resp.raise_for_status()
            except Exception as exc:
                logger.warning(f"Failed to fetch GitHub trending ({language or 'all'}): {exc}; skipping")
                continue
            for name in parse_trending_html(resp.text):
                if name in seen or self._seen(name):
                    continue
                seen.add(name)
                repos.append({"full_name": name})
        return repos

    def convert_to_paper(self, raw_paper: dict) -> Paper:
        repo = self._get_json(f"{GITHUB_API}/repos/{raw_paper['full_name']}")
        return self._convert_repo(repo)
```

- [ ] **Step 4: Run the full retriever test module**

Run: `uv run pytest tests/retriever/ -v`
Expected: PASS (all retriever tests, new and existing)

- [ ] **Step 5: Commit**

```bash
git add src/zotero_arxiv_daily/retriever/github_retriever.py tests/retriever/test_github_retriever.py
git commit -m "feat(github): implement trending-mode retrieval with graceful degradation

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 6: Stars corpus with README-text cache

**Files:**
- Modify: `src/zotero_arxiv_daily/executor.py` (add imports, helpers, `fetch_stars_corpus`)
- Test: `tests/test_executor.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_executor.py`:

```python
import copy


class FakeResponse:
    def __init__(self, json_data=None, status_code=200):
        self._json = json_data
        self.status_code = status_code

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def make_executor(monkeypatch, tmp_path, **github_overrides):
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


def test_fetch_stars_corpus_builds_and_caches(monkeypatch, tmp_path):
    import zotero_arxiv_daily.executor as exec_mod

    executor = make_executor(monkeypatch, tmp_path)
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


def test_fetch_stars_corpus_reembeds_pushed_repo(monkeypatch, tmp_path):
    import zotero_arxiv_daily.executor as exec_mod

    executor = make_executor(monkeypatch, tmp_path)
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
    executor.fetch_stars_corpus()
    pages[1] = [star_v2]
    executor.fetch_stars_corpus()
    assert len(readme_calls) == 2  # re-fetched because pushed_at changed


def test_fetch_stars_corpus_disabled_without_token(monkeypatch, tmp_path):
    executor = make_executor(monkeypatch, tmp_path, token=None)
    assert executor.fetch_stars_corpus() == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_executor.py -k stars -v`
Expected: FAIL with `AttributeError: 'Executor' object has no attribute 'fetch_stars_corpus'`

- [ ] **Step 3: Implement `fetch_stars_corpus`**

In `src/zotero_arxiv_daily/executor.py`, add imports at the top:

```python
import os
import json
from time import sleep
from .retriever.github_retriever import compose_repo_abstract, fetch_readme, GITHUB_API
```

(`sleep` may already be imported — dedupe.) Add methods to `Executor`:

```python
    def _github_config(self):
        return getattr(self.config.source, "github", None)

    def _github_enabled(self) -> bool:
        gh = self._github_config()
        if gh is None or not gh.get("enabled", True):
            return False
        if not gh.get("token", None):
            logger.warning("source.github.token is empty; GitHub recommendations disabled")
            return False
        return True

    def _read_json_state(self, path: str) -> dict:
        if os.path.exists(path):
            try:
                with open(path) as file:
                    state = json.load(file)
                if isinstance(state, dict):
                    return state
            except Exception as exc:
                logger.warning(f"Invalid state file {path}: {exc}")
        return {}

    def _write_json_state(self, path: str, state: dict) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as file:
            json.dump(state, file)

    def _stars_cache_path(self) -> str:
        return os.path.join(".github", "state", "github_stars_cache.json")

    def fetch_stars_corpus(self) -> list[CorpusPaper]:
        """Fetch the user's starred repos as a second interest corpus.

        README text is cached in a JSON state file keyed by full_name and the
        repo's last-push date, so unchanged stars are not re-fetched daily.
        Embeddings themselves follow the normal per-run reranker path.
        """
        gh = self._github_config()
        if not self._github_enabled():
            return []
        headers = {
            "Accept": "application/vnd.github.star+json",
            "Authorization": f"Bearer {gh.token}",
            "User-Agent": "zotero-arxiv-daily",
        }
        stars = []
        page = 1
        while True:
            resp = requests.get(
                f"{GITHUB_API}/user/starred",
                params={"per_page": 100, "page": page},
                headers=headers,
                timeout=60,
            )
            resp.raise_for_status()
            batch = resp.json()
            if not batch:
                break
            stars.extend(batch)
            page += 1
        cache_path = self._stars_cache_path()
        cache = self._read_json_state(cache_path)
        corpus = []
        for star in stars:
            repo = star["repo"]
            full_name = repo["full_name"]
            pushed_at = repo.get("pushed_at")
            cached = cache.get(full_name)
            if cached and cached.get("pushed_at") == pushed_at:
                abstract = cached["abstract"]
            else:
                readme = fetch_readme(full_name, headers)
                abstract = compose_repo_abstract(repo.get("description") or "", readme or "")
                cache[full_name] = {"pushed_at": pushed_at, "abstract": abstract}
                sleep(0.5)
            starred_at = star.get("starred_at")
            if starred_at:
                added_date = datetime.strptime(starred_at, "%Y-%m-%dT%H:%M:%SZ")
            else:
                added_date = datetime.now()
            corpus.append(CorpusPaper(
                title=full_name,
                abstract=abstract,
                added_date=added_date,
                paths=["github-stars"],
            ))
        self._write_json_state(cache_path, cache)
        logger.info(f"Fetched {len(corpus)} starred repos as GitHub corpus")
        return corpus
```

`requests` and `datetime` are already imported in executor.py; `CorpusPaper` is already imported.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_executor.py -v`
Expected: PASS (all executor tests)

- [ ] **Step 5: Commit**

```bash
git add src/zotero_arxiv_daily/executor.py tests/test_executor.py
git commit -m "feat(executor): fetch GitHub stars as second interest corpus with text cache

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 7: Max-pool reranking

**Files:**
- Modify: `src/zotero_arxiv_daily/executor.py` (add module-level `max_pool_rerank`)
- Test: `tests/test_executor.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_executor.py`:

```python
import numpy as np

from zotero_arxiv_daily.executor import max_pool_rerank
from zotero_arxiv_daily.protocol import Paper
from zotero_arxiv_daily.reranker.base import BaseReranker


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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_executor.py -k max_pool -v`
Expected: FAIL with `ImportError: cannot import name 'max_pool_rerank'`

- [ ] **Step 3: Implement `max_pool_rerank`**

Add at module level in `src/zotero_arxiv_daily/executor.py` (after `normalize_path_patterns`):

```python
def max_pool_rerank(
    candidates: list[Paper],
    corpora: list[list[CorpusPaper]],
    reranker,
    min_score: float | None = None,
) -> list[Paper]:
    """Score candidates against each corpus independently, keep the best score.

    BaseReranker.rerank is a time-decay weighted mean over a single corpus;
    merging corpora would dilute single-interest hits, so we max-pool instead.
    """
    if len(candidates) == 0:
        return []
    best_scores = {p.title: float("-inf") for p in candidates}
    for corpus in corpora:
        if len(corpus) == 0:
            continue
        reranker.rerank(candidates, corpus)  # sets p.score in place
        for p in candidates:
            best_scores[p.title] = max(best_scores[p.title], p.score)
    for p in candidates:
        p.score = best_scores[p.title]
    ranked = sorted(candidates, key=lambda x: x.score, reverse=True)
    if min_score is not None:
        ranked = [p for p in ranked if p.score >= min_score]
    return ranked
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_executor.py -k max_pool -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add src/zotero_arxiv_daily/executor.py tests/test_executor.py
git commit -m "feat(executor): add max-pool reranking across multiple interest corpora

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 8: Email sections for repos

**Files:**
- Modify: `src/zotero_arxiv_daily/construct_email.py`
- Test: `tests/test_construct_email.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_construct_email.py` (follow its existing paper-factory style; if it has a `make_paper` helper, reuse it, else define):

```python
def _repo_paper(title, stars=42):
    from zotero_arxiv_daily.protocol import Paper

    return Paper(source="github_search", title=title, authors=[],
                 abstract="desc", url=f"https://github.com/{title}",
                 tldr="A repo TLDR.", score=7.5, categories=["science"], stars=stars)


def test_render_email_includes_github_sections():
    from zotero_arxiv_daily.construct_email import render_email

    html = render_email(
        [],
        gh_picked=[_repo_paper("a/one")],
        gh_trending=[_repo_paper("b/two", stars=7)],
    )
    assert "GitHub · picked for you" in html
    assert "GitHub · trending today" in html
    assert '<a href="https://github.com/a/one">a/one</a>' in html
    assert "42" in html  # star count
    assert "A repo TLDR." in html
    assert "science" in html  # topics


def test_render_email_omits_empty_github_sections():
    from zotero_arxiv_daily.construct_email import render_email

    html = render_email([], gh_picked=[_repo_paper("a/one")], gh_trending=[])
    assert "trending today" not in html
    assert "picked for you" in html


def test_render_email_papers_only_unchanged():
    from zotero_arxiv_daily.construct_email import render_email
    from zotero_arxiv_daily.protocol import Paper

    paper = Paper(source="arxiv", title="A paper", authors=["X Y"], abstract="abs",
                  url="https://arxiv.org/abs/1", pdf_url="https://arxiv.org/pdf/1",
                  tldr="tldr", score=7.0, categories=["cs.AI"])
    html = render_email([paper])
    assert "GitHub" not in html
    assert "A paper" in html


def test_render_email_all_empty_returns_empty_block():
    from zotero_arxiv_daily.construct_email import render_email

    html = render_email([], gh_picked=[], gh_trending=[])
    assert "No Papers Today" in html
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_construct_email.py -v`
Expected: FAIL — `render_email() got an unexpected keyword argument 'gh_picked'`

- [ ] **Step 3: Implement the repo block and extend `render_email`**

In `src/zotero_arxiv_daily/construct_email.py`, add after `get_block_html`:

```python
def get_repo_block_html(
    title: str,
    rate: str,
    tldr: str,
    repo_url: str,
    stars,
    topics: str,
    badge: str,
):
    block_template = """
    <table border="0" cellpadding="0" cellspacing="0" width="100%" style="font-family: Arial, sans-serif; border: 1px solid #ddd; border-radius: 8px; padding: 16px; background-color: #f0f4f8;">
    <tr>
        <td style="font-size: 18px; font-weight: bold; color: #333;">
            <a href="{repo_url}" style="color: #0366d6; text-decoration: none;">{title}</a>
            <span style="font-size: 12px; color: #888; font-weight: normal;">&#11088; {stars} &middot; {badge}</span>
        </td>
    </tr>
    <tr>
        <td style="font-size: 13px; color: #666; padding: 4px 0;">
            {topics}
        </td>
    </tr>
    <tr>
        <td style="font-size: 14px; color: #333; padding: 8px 0;">
            <strong>Relevance:</strong> {rate}
        </td>
    </tr>
    <tr>
        <td style="font-size: 14px; color: #333; padding: 8px 0;">
            <strong>TLDR:</strong> {tldr}
        </td>
    </tr>
    </table>
    """
    return block_template.format(
        title=title,
        rate=rate,
        tldr=tldr,
        repo_url=repo_url,
        stars="?" if stars is None else stars,
        topics=topics,
        badge=badge,
    )
```

Change `render_email` to:

```python
def render_email(papers: list[Paper], gh_picked: list[Paper] | None = None,
                 gh_trending: list[Paper] | None = None) -> str:
    gh_picked = gh_picked or []
    gh_trending = gh_trending or []
    parts = []
    if len(papers) == 0 and not gh_picked and not gh_trending:
        return framework.replace("__CONTENT__", get_empty_html())

    for p in papers:
        # ... existing per-paper block code, unchanged ...
```

Then after the papers loop appends paper blocks, add the repo sections before the final `content = ...` line:

```python
    for header, repos, badge in (
        ("GitHub &middot; picked for you", gh_picked, "picked for you"),
        ("GitHub &middot; trending today", gh_trending, "trending"),
    ):
        if not repos:
            continue
        parts.append(
            '<h2 style="font-family: Arial, sans-serif; color: #333;">{}</h2>'.format(header)
        )
        for p in repos:
            rate = round(p.score, 1) if p.score is not None else "Unknown"
            topics = ", ".join(p.categories or [])
            parts.append(get_repo_block_html(
                p.title, rate, p.tldr, p.url, p.stars, topics, badge,
            ))

    content = '<br>' + '</br><br>'.join(parts) + '</br>'
    return framework.replace('__CONTENT__', content)
```

Note: the existing empty-papers early return (`if len(papers) == 0: return ...`) must be replaced by the combined emptiness check shown above, and the existing `content = ...` / `return ...` lines must not be duplicated.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_construct_email.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/zotero_arxiv_daily/construct_email.py tests/test_construct_email.py
git commit -m "feat(email): render GitHub picked-for-you and trending sections

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 9: Wire the GitHub flow into `Executor.run`

**Files:**
- Modify: `src/zotero_arxiv_daily/executor.py` (`run`)
- Test: `tests/test_executor.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_executor.py`:

```python
class StubGithubRetriever:
    def __init__(self, papers):
        self._papers = papers
        self.name = "github_search"
        self.sent = []

    def retrieve_papers(self):
        return list(self._papers)

    def mark_sent(self, papers):
        self.sent.extend(papers)


def test_run_delivers_github_sections_and_marks_sent(monkeypatch, tmp_path):
    import zotero_arxiv_daily.executor as exec_mod
    from zotero_arxiv_daily.construct_email import render_email

    executor = make_executor(monkeypatch, tmp_path)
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


def test_run_skips_github_when_disabled(monkeypatch, tmp_path):
    import zotero_arxiv_daily.executor as exec_mod

    executor = make_executor(monkeypatch, tmp_path, enabled=False, token=None)
    monkeypatch.setattr(exec_mod.Executor, "fetch_zotero_corpus", lambda self: [])
    monkeypatch.setattr(exec_mod.Executor, "filter_corpus", lambda self, c: c)

    stub = StubGithubRetriever([])
    executor.retrievers = {"github_search": stub}
    star_calls = []
    monkeypatch.setattr(exec_mod.Executor, "fetch_stars_corpus",
                        lambda self: star_calls.append(1) or [])
    monkeypatch.setattr(exec_mod, "send_email", lambda cfg, html: None)

    executor.run()  # no corpus → early return before github flow
    assert star_calls == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_executor.py -k run_ -v`
Expected: FAIL — run() ignores `github_search` sources (no sections in email).

- [ ] **Step 3: Replace `Executor.run`**

```python
    def run(self):
        corpus = self.fetch_zotero_corpus()
        corpus = self.filter_corpus(corpus)
        if len(corpus) == 0:
            logger.error(f"No zotero papers found. Please check your zotero settings:\n{self.config.zotero}")
            return
        paper_sources = [s for s in self.retrievers if not s.startswith("github")]
        github_sources = [s for s in self.retrievers if s.startswith("github")]
        all_papers = []
        for source in paper_sources:
            retriever = self.retrievers[source]
            logger.info(f"Retrieving {source} papers...")
            papers = retriever.retrieve_papers()
            if len(papers) == 0:
                logger.info(f"No {source} papers found")
                continue
            logger.info(f"Retrieved {len(papers)} {source} papers")
            all_papers.extend(papers)
        logger.info(f"Total {len(all_papers)} papers retrieved from paper sources")
        reranked_papers = []
        gh_picked: list[Paper] = []
        gh_trending: list[Paper] = []
        if len(all_papers) > 0:
            logger.info("Reranking papers...")
            reranked_papers = self.reranker.rerank(all_papers, corpus)
            reranked_papers = reranked_papers[:self.config.executor.max_paper_num]
            logger.info("Generating TLDR and affiliations...")
            for p in tqdm(reranked_papers):
                p.generate_tldr(self.openai_client, self.config.llm)
                p.generate_affiliations(self.openai_client, self.config.llm)
        github_sections = {"github_search": gh_picked, "github_trending": gh_trending}
        if github_sources and self._github_enabled():
            stars_corpus = self.fetch_stars_corpus()
            for source in github_sources:
                candidates = self.retrievers[source].retrieve_papers()
                if len(candidates) == 0:
                    logger.info(f"No {source} repos found")
                    continue
                corpora = [corpus]
                if len(stars_corpus) > 0:
                    corpora.append(stars_corpus)
                ranked = max_pool_rerank(
                    candidates,
                    corpora,
                    self.reranker,
                    min_score=self.config.source.github.get("min_score", 1.0),
                )
                ranked = ranked[: self.config.source.github.get("max_repo_num", 10)]
                logger.info(f"Generating TLDRs for {len(ranked)} {source} repos...")
                for p in ranked:
                    p.generate_tldr(self.openai_client, self.config.llm)
                github_sections[source].extend(ranked)
                all_papers.extend(ranked)
        elif github_sources:
            logger.info("GitHub sources configured but disabled (no token or enabled=false); skipping")
        if len(reranked_papers) == 0 and not gh_picked and not gh_trending:
            if not self.config.executor.send_empty:
                logger.info("No new papers or repos found. No email will be sent.")
                return
        logger.info("Sending email...")
        email_content = render_email(reranked_papers, gh_picked=gh_picked, gh_trending=gh_trending)
        send_email(self.config, email_content)
        # Record retrieved papers as sent only after the email is out, so a
        # failed run re-retrieves the same papers next time instead of skipping them.
        for source, retriever in self.retrievers.items():
            if hasattr(retriever, "mark_sent"):
                retriever.mark_sent([p for p in all_papers if p.source == source])
        logger.info("Email sent successfully")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_executor.py -v`
Expected: PASS

- [ ] **Step 5: Run the full suite**

Run: `uv run pytest`
Expected: PASS, no regressions.

- [ ] **Step 6: Commit**

```bash
git add src/zotero_arxiv_daily/executor.py tests/test_executor.py
git commit -m "feat(executor): wire GitHub search/trending flow into daily run

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 10: Env interpolation, workflow secret, docs

**Files:**
- Modify: `config/base.yaml` (token interpolation)
- Modify: `.github/workflows/main.yml` (both env blocks)
- Modify: `README.md` (new source section, if README documents sources — check first)

- [ ] **Step 1: Interpolate the token from the environment**

In `config/base.yaml`, change the github token line to:

```yaml
    token: ${oc.env:GH_PAT,null} # A GitHub personal access token (classic, read:user scope). Set as the GH_PAT Actions secret.
```

Verify: `uv run pytest tests/test_main.py -v` — PASS (env var absent ⇒ null; retrievers are only constructed when listed in `executor.source`, and the enabled-check guards use).

- [ ] **Step 2: Add GH_PAT to the workflow**

In `.github/workflows/main.yml`, add to **both** env blocks that already list `OPENAI_API_KEY`:

```yaml
          GH_PAT: ${{ secrets.GH_PAT }}
```

- [ ] **Step 3: Document the source**

If `README.md` documents the source list, add a short section: GitHub recommendations need a classic PAT with `read:user` scope stored as the `GH_PAT` secret; `source.github.search_queries` controls the on-profile feed, `trending_languages` the discovery feed. If README does not document sources, skip (the base.yaml comments carry the documentation).

- [ ] **Step 4: Full suite + config smoke check**

Run: `uv run pytest && uv run python -c "from hydra import compose, initialize_config_dir; from hydra.core.global_hydra import GlobalHydra; GlobalHydra.instance().clear(); import os; os.environ['GH_PAT']='x'; ctx=initialize_config_dir(config_dir='config', version_base=None); cfg=compose(config_name='default'); assert cfg.source.github.token=='x'; print('ok')"`
Expected: PASS, `ok`

- [ ] **Step 5: Commit**

```bash
git add config/base.yaml .github/workflows/main.yml README.md
git commit -m "feat(github): wire GH_PAT secret through workflow and document the source

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Post-implementation checklist

- [ ] `uv run pytest` green.
- [ ] Real-run smoke test (user-driven): set `GH_PAT` locally in `.env`, set `executor.source=[github_search,github_trending]` in `config/custom.yaml`, `executor.debug=true`, run `uv run src/zotero_arxiv_daily/main.py`, confirm email renders three sections and `.github/state/github_sent.json` + `github_stars_cache.json` appear.
- [ ] Add `GH_PAT` secret on GitHub and commit the advanced state files as usual.
- [ ] First real run embeds all stars via the reranker (one-time heavy API day); steady-state days only fetch READMEs for new/pushed stars.
