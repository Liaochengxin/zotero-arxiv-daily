from .base import BaseRetriever, register_retriever
import arxiv
from arxiv import Result as ArxivResult
from ..protocol import Paper
from ..utils import extract_markdown_from_pdf, extract_tex_code_from_tar
import calendar
from datetime import datetime, timedelta, timezone
import hashlib
import json
import multiprocessing
import os
from queue import Empty
import re
from tempfile import TemporaryDirectory
import time
from time import sleep
from typing import Any, Callable, TypeVar
from urllib.parse import quote_plus
from loguru import logger
import requests
import feedparser
from tqdm import tqdm

T = TypeVar("T")

DOWNLOAD_TIMEOUT = (10, 60)
PDF_EXTRACT_TIMEOUT = 180
TAR_EXTRACT_TIMEOUT = 180

API_PAGE_SIZE = 100
MAX_RAW_PAPERS = 2000
RETRY_NUM = 5
RETRY_DELAY_SECONDS = 5
# The export API's submittedDate index lags a few days behind real-time
# submissions; the lookback must comfortably exceed that lag.
LOOKBACK_DAYS = 7
PRUNE_SLACK_DAYS = 7
STATE_DIR = os.path.join(".github", "state")

HTML_TAG_PATTERN = re.compile(
    r"</?(?:p|a|span|div|b|i|strong|em|br|hr|h[1-6]|ul|ol|li|sub|sup|table|tr|td|th)\b(?:\s+[^>]*)?/?>",
    flags=re.IGNORECASE,
)
ARXIV_HEADER_PATTERN = re.compile(
    r"^(?:arxiv:\s*\S+(?:\s+\[[^\]]*\])?)?\s*(?:announce\s+type:\s*[\w-]+)?\s*(?:abstract:\s*)?",
    flags=re.IGNORECASE,
)


def _download_file(url: str, path: str) -> None:
    with requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT) as response:
        response.raise_for_status()
        with open(path, "wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)


def _run_in_subprocess(
    result_queue: Any,
    func: Callable[..., T | None],
    args: tuple[Any, ...],
) -> None:
    try:
        result_queue.put(("ok", func(*args)))
    except Exception as exc:
        result_queue.put(("error", f"{type(exc).__name__}: {exc}"))


def _run_with_hard_timeout(
    func: Callable[..., T | None],
    args: tuple[Any, ...],
    *,
    timeout: float,
    operation: str,
    paper_title: str,
) -> T | None:
    start_methods = multiprocessing.get_all_start_methods()
    context = multiprocessing.get_context("fork" if "fork" in start_methods else start_methods[0])
    result_queue = context.Queue()
    process = context.Process(target=_run_in_subprocess, args=(result_queue, func, args))
    process.start()

    try:
        status, payload = result_queue.get(timeout=timeout)
    except Empty:
        if process.is_alive():
            process.kill()
        process.join(5)
        result_queue.close()
        result_queue.join_thread()
        logger.warning(f"{operation} timed out for {paper_title} after {timeout} seconds")
        return None

    process.join(5)
    result_queue.close()
    result_queue.join_thread()

    if status == "ok":
        return payload

    logger.warning(f"{operation} failed for {paper_title}: {payload}")
    return None


def _extract_text_from_pdf_worker(pdf_url: str) -> str:
    with TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "paper.pdf")
        _download_file(pdf_url, path)
        return extract_markdown_from_pdf(path)


def _extract_text_from_html_worker(html_url: str) -> str | None:
    import trafilatura

    downloaded = trafilatura.fetch_url(html_url)
    if downloaded is None:
        raise ValueError(f"Failed to download HTML from {html_url}")
    text = trafilatura.extract(downloaded, include_comments=False, include_tables=False)
    if not text:
        raise ValueError(f"No text extracted from {html_url}")
    return text


def _extract_text_from_tar_worker(source_url: str, paper_id: str, paper_title: str | None = None) -> str | None:
    with TemporaryDirectory() as temp_dir:
        path = os.path.join(temp_dir, "paper.tar.gz")
        _download_file(source_url, path)
        file_contents = extract_tex_code_from_tar(path, paper_id, paper_title=paper_title)
        if not file_contents or "all" not in file_contents:
            raise ValueError("Main tex file not found.")
        return file_contents["all"]


def _clean_abstract(summary_raw: str) -> str:
    cleaned = HTML_TAG_PATTERN.sub(" ", summary_raw).strip()
    cleaned = ARXIV_HEADER_PATTERN.sub("", cleaned).strip()
    cleaned = re.sub(r"^abstract:\s*", "", cleaned, flags=re.IGNORECASE).strip()
    return " ".join(cleaned.split())


def _extract_authors(entry: Any) -> list[ArxivResult.Author]:
    author_str = getattr(entry, "author", "") or ""
    if not author_str and hasattr(entry, "authors") and entry.authors:
        author_str = ", ".join(
            a.get("name", "") if isinstance(a, dict) else getattr(a, "name", str(a))
            for a in entry.authors
        )
    author_names = [a.strip() for a in author_str.split(",") if a.strip()]
    if not author_names:
        author_names = ["Unknown"]
    return [ArxivResult.Author(name=name) for name in author_names]


def _parse_entry_time(struct_time: Any) -> datetime:
    if struct_time:
        try:
            return datetime.fromtimestamp(calendar.timegm(struct_time), tz=timezone.utc)
        except Exception:
            pass
    return datetime.min.replace(tzinfo=timezone.utc)


def _extract_paper_id(raw_id: str) -> str:
    """Extract the bare arXiv id (e.g. 2611.12345v1) from RSS or API entry ids."""
    if raw_id.startswith("oai:arXiv.org:"):
        return raw_id.removeprefix("oai:arXiv.org:")
    match = re.search(r"arxiv\.org/abs/([^\s?#]+)", raw_id)
    if match:
        return match.group(1)
    return raw_id


def _versionless_paper_id(raw_id: str) -> str:
    """Version-insensitive paper id used for de-duplication across sources."""
    return re.sub(r"v\d+$", "", _extract_paper_id(raw_id))


def build_search_query(categories: list[str], window_start: datetime, window_end: datetime) -> str:
    """Build an arXiv API query filtering by categories and submission window."""
    cat_clause = " OR ".join(f"cat:{category}" for category in categories)
    time_clause = (
        f"submittedDate:[{window_start:%Y%m%d%H%M} TO {window_end:%Y%m%d%H%M}]"
    )
    return f"({cat_clause}) AND {time_clause}"


def _entry_to_arxiv_result(entry: Any) -> ArxivResult:
    raw_id = getattr(entry, "id", "") or ""
    paper_id = _extract_paper_id(raw_id)
    title_raw = getattr(entry, "title", "") or ""
    title = " ".join(title_raw.split())

    authors = _extract_authors(entry)
    summary = _clean_abstract(getattr(entry, "summary", "") or "")

    link = getattr(entry, "link", "") or f"https://arxiv.org/abs/{paper_id}"
    pdf_url = f"https://arxiv.org/pdf/{paper_id}"
    source_url = f"https://arxiv.org/src/{paper_id}"

    tags = getattr(entry, "tags", []) or []
    categories = [
        t.get("term") for t in tags
        if isinstance(t, dict) and t.get("term")
    ]
    # Prefer Atom's authoritative arxiv:primary_category field, with fallback to first category
    primary_category = ""
    arxiv_primary = getattr(entry, "arxiv_primary_category", None)
    if isinstance(arxiv_primary, dict):
        primary_category = arxiv_primary.get("term", "") or ""
    elif hasattr(arxiv_primary, "term"):
        primary_category = getattr(arxiv_primary, "term", "") or ""
    elif isinstance(arxiv_primary, str):
        primary_category = arxiv_primary

    if not primary_category and categories:
        primary_category = categories[0]

    published = _parse_entry_time(getattr(entry, "published_parsed", None))
    updated = _parse_entry_time(getattr(entry, "updated_parsed", None))
    comment = getattr(entry, "arxiv_comment", "") or ""
    journal_ref = getattr(entry, "arxiv_journal_reference", "") or getattr(entry, "arxiv_journal_ref", "") or ""
    doi = getattr(entry, "arxiv_doi", "") or ""

    links = [
        ArxivResult.Link(href=link, rel="alternate"),
        ArxivResult.Link(href=pdf_url, title="pdf", rel="related"),
        ArxivResult.Link(href=source_url, title="source", rel="related"),
    ]

    return ArxivResult(
        entry_id=link,
        updated=updated,
        published=published,
        title=title,
        authors=authors,
        summary=summary,
        comment=comment,
        journal_ref=journal_ref,
        doi=doi,
        primary_category=primary_category,
        categories=categories,
        links=links,
    )


@register_retriever("arxiv")
class ArxivRetriever(BaseRetriever):
    def __init__(self, config):
        super().__init__(config)
        if self.config.source.arxiv.category is None:
            raise ValueError("category must be specified for arxiv.")

    def _state_file_path(self) -> str:
        configured = self.retriever_config.get("window_state_file", None)
        if configured:
            return str(configured)
        # Distinct default per category set so multiple arXiv-based configs
        # (e.g. AI and HEP) keep independent state.
        digest = hashlib.sha256(
            ",".join(sorted(self.retriever_config.category)).encode("utf-8")
        ).hexdigest()[:8]
        return os.path.join(STATE_DIR, f"arxiv_window_{digest}.json")

    def _read_state(self) -> dict:
        path = self._state_file_path()
        if os.path.exists(path):
            try:
                with open(path) as file:
                    state = json.load(file)
                if isinstance(state, dict):
                    return state
            except Exception as exc:
                logger.warning(f"Invalid arxiv retrieval state file {path}: {exc}")
        else:
            logger.info(f"No arxiv retrieval state file at {path}; starting fresh")
        return {}

    def _sent_ids(self, state: dict) -> dict[str, str]:
        return state.get("sent_ids") or {}

    def mark_sent(self, papers: list[Paper]) -> None:
        """Record retrieved papers as sent and prune stale entries.

        Called by the executor only after the email was sent successfully, so a
        failed run re-retrieves the same papers next time instead of skipping them.
        """
        state = self._read_state()
        sent_ids = self._sent_ids(state)
        now = datetime.now(timezone.utc)
        for paper in papers:
            paper_id = _versionless_paper_id(paper.url)
            sent_ids[paper_id] = now.date().isoformat()
        # Drop entries older than the lookback window plus slack; they can no
        # longer be returned by the query anyway.
        stale_before = (now - timedelta(days=LOOKBACK_DAYS + PRUNE_SLACK_DAYS)).date().isoformat()
        sent_ids = {pid: date for pid, date in sent_ids.items() if date >= stale_before}
        state["sent_ids"] = sent_ids
        state.pop("query_since", None)
        path = self._state_file_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as file:
            json.dump(state, file)
        logger.info(f"Recorded {len(papers)} sent papers in {path} ({len(sent_ids)} tracked)")

    def _query_start(self, state: dict) -> datetime:
        # One-shot start override for the first run after a fresh setup.
        if since := state.get("query_since"):
            try:
                start = datetime.fromisoformat(since)
                if start.tzinfo is None:
                    start = start.replace(tzinfo=timezone.utc)
                logger.info(f"Using query_since override from state: {start.isoformat()}")
                return start
            except Exception as exc:
                logger.warning(f"Invalid query_since in state file: {exc}")
        return datetime.now(timezone.utc) - timedelta(days=LOOKBACK_DAYS)

    def _fetch_entries(self, query: str) -> list[Any]:
        entries: list[Any] = []
        start_index = 0
        while True:
            url = (
                "https://export.arxiv.org/api/query?"
                f"search_query={quote_plus(query)}"
                f"&start={start_index}&max_results={API_PAGE_SIZE}"
                "&sortBy=submittedDate&sortOrder=descending"
            )
            page = None
            for attempt in range(RETRY_NUM):
                page = feedparser.parse(url)
                status = getattr(page, "status", None)
                bozo = getattr(page, "bozo", False)
                bozo_exc = getattr(page, "bozo_exception", None)
                is_http_error = status is not None and status >= 400
                is_parser_error = bool(bozo and not getattr(page, "entries", None))

                if not is_http_error and not is_parser_error:
                    break

                error_msg = f"status={status}" if status is not None else f"bozo_exception={bozo_exc}"
                if attempt < RETRY_NUM - 1:
                    logger.warning(
                        f"Failed to fetch arxiv API page at start={start_index} ({error_msg}), "
                        f"retrying in {RETRY_DELAY_SECONDS}s..."
                    )
                    sleep(RETRY_DELAY_SECONDS)
            else:
                status = getattr(page, "status", None)
                bozo_exc = getattr(page, "bozo_exception", None)
                raise RuntimeError(
                    f"Failed to fetch arxiv API results after {RETRY_NUM} attempts "
                    f"(start={start_index}, status={status}, bozo_exception={bozo_exc})"
                )

            page_entries = getattr(page, "entries", None) or []
            if not page_entries:
                break
            entries.extend(page_entries)
            if len(page_entries) < API_PAGE_SIZE:
                break
            start_index += API_PAGE_SIZE
            if start_index >= MAX_RAW_PAPERS:
                logger.warning(
                    f"Window contains more than {MAX_RAW_PAPERS} submissions; "
                    "truncating retrieval to the most recent ones."
                )
                break
        return entries

    def _retrieve_raw_papers(self) -> list[ArxivResult]:
        categories = list(self.retriever_config.category)
        include_cross_list = self.retriever_config.get("include_cross_list", False)
        state = self._read_state()
        query_start = self._query_start(state)
        query_end = datetime.now(timezone.utc)

        query = build_search_query(categories, query_start, query_end)
        logger.info(
            f"Querying arXiv submissions in [{query_start.isoformat()}, {query_end.isoformat()}]"
        )
        # arXiv occasionally blocks GitHub Actions runner IPs (403), so both
        # sources are best-effort: API is the complete backfill, RSS keeps
        # same-day coverage. Only when both fail does the run fail.
        entries = []
        try:
            entries = self._fetch_entries(query)
        except Exception as exc:
            logger.warning(f"arXiv API backfill failed (continuing with RSS only): {exc}")
        try:
            entries = entries + self._fetch_rss_entries()
        except Exception as exc:
            if not entries:
                raise
            logger.warning(f"Failed to fetch arxiv RSS feed (continuing with API results): {exc}")

        sent_ids = self._sent_ids(state)
        allowed_categories = set(categories)
        raw_papers = []
        seen_paper_ids = set()
        for entry in entries:
            result = _entry_to_arxiv_result(entry)
            paper_id = _versionless_paper_id(getattr(entry, "id", "") or "")
            if paper_id in seen_paper_ids or paper_id in sent_ids:
                continue
            seen_paper_ids.add(paper_id)
            if include_cross_list:
                if not (set(result.categories) & allowed_categories):
                    continue
            elif result.primary_category not in allowed_categories:
                continue
            raw_papers.append(result)

        if self.config.executor.debug:
            raw_papers = raw_papers[:10]

        logger.info(f"Retrieved {len(raw_papers)} raw papers not sent before")
        return raw_papers

    def _fetch_rss_entries(self) -> list[Any]:
        categories = list(self.retriever_config.category)
        include_cross_list = self.retriever_config.get("include_cross_list", False)
        query = '+'.join(categories)
        rss_url = f"https://rss.arxiv.org/atom/{query}"

        feed = None
        for attempt in range(RETRY_NUM):
            feed = feedparser.parse(rss_url)
            status = getattr(feed, "status", None)
            bozo = getattr(feed, "bozo", False)
            bozo_exc = getattr(feed, "bozo_exception", None)
            feed_meta = getattr(feed, "feed", None)
            title = getattr(feed_meta, "title", "") if feed_meta else ""

            if title and "Feed error for query" in title:
                raise Exception(f"Invalid ARXIV_QUERY: {query}.")

            is_http_error = status is not None and status >= 400
            is_parser_error = bool(bozo and not getattr(feed, "entries", None))
            has_valid_feed = bool(feed_meta and title and not is_http_error and not is_parser_error)

            if has_valid_feed:
                break

            error_msg = f"status={status}" if status is not None else f"bozo_exception={bozo_exc}"
            if attempt < RETRY_NUM - 1:
                logger.warning(
                    f"Failed to fetch valid arxiv RSS feed ({error_msg}), retrying in {RETRY_DELAY_SECONDS}s..."
                )
                sleep(RETRY_DELAY_SECONDS)
        else:
            raise RuntimeError(
                f"Failed to fetch valid arxiv RSS feed from {rss_url} after {RETRY_NUM} attempts "
                f"(status={getattr(feed, 'status', None)}, bozo_exception={getattr(feed, 'bozo_exception', None)})"
            )

        allowed_announce_types = {"new", "cross"} if include_cross_list else {"new"}
        return [
            i for i in feed.entries
            if i.get("arxiv_announce_type", "new") in allowed_announce_types
        ]

    def convert_to_paper(self, raw_paper: ArxivResult) -> Paper:
        title = raw_paper.title
        authors = [a.name for a in raw_paper.authors]
        abstract = raw_paper.summary
        pdf_url = raw_paper.pdf_url
        full_text = extract_text_from_tar(raw_paper)
        if full_text is None:
            full_text = extract_text_from_html(raw_paper)
        if full_text is None:
            full_text = extract_text_from_pdf(raw_paper)
        return Paper(
            source=self.name,
            title=title,
            authors=authors,
            abstract=abstract,
            url=raw_paper.entry_id,
            pdf_url=pdf_url,
            full_text=full_text,
            categories=raw_paper.categories,
        )


def extract_text_from_html(paper: ArxivResult) -> str | None:
    html_url = paper.entry_id.replace("/abs/", "/html/")
    try:
        return _extract_text_from_html_worker(html_url)
    except Exception as exc:
        logger.warning(f"HTML extraction failed for {paper.title}: {exc}")
        return None


def extract_text_from_pdf(paper: ArxivResult) -> str | None:
    if paper.pdf_url is None:
        logger.warning(f"No PDF URL available for {paper.title}")
        return None
    return _run_with_hard_timeout(
        _extract_text_from_pdf_worker,
        (paper.pdf_url,),
        timeout=PDF_EXTRACT_TIMEOUT,
        operation="PDF extraction",
        paper_title=paper.title,
    )


def extract_text_from_tar(paper: ArxivResult) -> str | None:
    source_url = paper.source_url()
    if source_url is None:
        logger.warning(f"No source URL available for {paper.title}")
        return None
    return _run_with_hard_timeout(
        _extract_text_from_tar_worker,
        (source_url, paper.entry_id, paper.title),
        timeout=TAR_EXTRACT_TIMEOUT,
        operation="Tar extraction",
        paper_title=paper.title,
    )
