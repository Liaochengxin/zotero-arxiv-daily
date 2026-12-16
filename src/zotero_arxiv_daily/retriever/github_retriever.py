"""GitHub repository retrievers.

Two registered modes share one ``source.github`` config node and one sent-state
file: ``github_search`` (Search API, on-profile) and ``github_trending``
(github.com/trending scrape, discovery). A repo delivered by either mode is
never delivered again.
"""

import base64
import json
import os
import re
import time
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser

import requests
from loguru import logger

from ..protocol import Paper
from .base import BaseRetriever, register_retriever

GITHUB_API = "https://api.github.com"
STATE_DIR = os.path.join(".github", "state")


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

    def _retrieve_raw_papers(self) -> list:
        """Overridden by each mode; abstract in BaseRetriever but left concrete
        here so sent-state handling is testable on its own."""
        raise NotImplementedError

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
