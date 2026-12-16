"""GitHub repository retrievers.

Two registered modes share one ``source.github`` config node and one sent-state
file: ``github_search`` (Search API, on-profile) and ``github_trending``
(github.com/trending scrape, discovery). A repo delivered by either mode is
never delivered again.
"""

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
