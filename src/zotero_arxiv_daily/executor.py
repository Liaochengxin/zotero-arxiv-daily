from loguru import logger
from pyzotero import zotero
from omegaconf import DictConfig, ListConfig
from .utils import glob_match
from .retriever import get_retriever_cls
from .retriever.github_retriever import compose_repo_abstract, fetch_readme, GITHUB_API
from .protocol import CorpusPaper, Paper
import json
import os
import random
import requests
from datetime import datetime
from time import sleep
from .reranker import get_reranker_cls
from .construct_email import render_email
from .utils import send_email
from openai import OpenAI
from tqdm import tqdm


def normalize_path_patterns(patterns: list[str] | ListConfig | None, config_key: str) -> list[str] | None:
    if patterns is None:
        return None

    if not isinstance(patterns, (list, ListConfig)):
        raise TypeError(
            f"config.zotero.{config_key} must be a list of glob patterns or null, "
            'for example ["2026/survey/**"]. Single strings are not supported.'
        )

    if any(not isinstance(pattern, str) for pattern in patterns):
        raise TypeError(f"config.zotero.{config_key} must contain only glob pattern strings.")

    return list(patterns)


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
    # Initialized to -inf: if every corpus is empty, scores stay -inf and
    # min_score will drop all candidates.
    # titles are assumed unique among candidates (owner/name for repos)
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


class Executor:
    def __init__(self, config:DictConfig):
        self.config = config
        self.include_path_patterns = normalize_path_patterns(config.zotero.include_path, "include_path")
        self.ignore_path_patterns = normalize_path_patterns(config.zotero.ignore_path, "ignore_path")
        self.retrievers = {
            source: get_retriever_cls(source)(config) for source in config.executor.source
        }
        self.reranker = get_reranker_cls(config.executor.reranker)(config)
        self.openai_client = OpenAI(api_key=config.llm.api.key, base_url=config.llm.api.base_url)
    def fetch_zotero_corpus(self) -> list[CorpusPaper]:
        logger.info("Fetching zotero corpus")
        zot = zotero.Zotero(self.config.zotero.user_id, 'user', self.config.zotero.api_key)
        collections = zot.everything(zot.collections())
        collections = {c['key']:c for c in collections}
        corpus = zot.everything(zot.items(itemType='conferencePaper || journalArticle || preprint'))
        corpus = [c for c in corpus if c['data']['abstractNote'] != '']
        def get_collection_path(col_key:str) -> str:
            if p := collections[col_key]['data']['parentCollection']:
                return get_collection_path(p) + '/' + collections[col_key]['data']['name']
            else:
                return collections[col_key]['data']['name']
        for c in corpus:
            paths = [get_collection_path(col) for col in c['data']['collections']]
            c['paths'] = paths
        logger.info(f"Fetched {len(corpus)} zotero papers")
        return [CorpusPaper(
            title=c['data']['title'],
            abstract=c['data']['abstractNote'],
            added_date=datetime.strptime(c['data']['dateAdded'], '%Y-%m-%dT%H:%M:%SZ'),
            paths=c['paths']
        ) for c in corpus]
    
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
        max_pages = 100  # ~10k stars; guards against a misbehaving endpoint
        while page <= max_pages:
            try:
                resp = requests.get(
                    f"{GITHUB_API}/user/starred",
                    params={"per_page": 100, "page": page},
                    headers=headers,
                    timeout=60,
                )
                resp.raise_for_status()
                batch = resp.json()
            except Exception as exc:
                # Stars fetch failure must never abort the run: keep whatever
                # pages were collected so far (a partial corpus beats no
                # corpus); a first-page failure leaves stars empty -> [].
                logger.warning(f"GitHub stars fetch failed at page {page}: {exc}; using {len(stars)} stars collected so far")
                break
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
                sleep(0.5)
                abstract = compose_repo_abstract(repo.get("description") or "", readme or "")
                # fetch_readme returns None for both legit 404s and transient
                # errors; only cache README-backed abstracts so a transient
                # failure is retried on the next run instead of persisting.
                if readme is not None:
                    cache[full_name] = {"pushed_at": pushed_at, "abstract": abstract}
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

    def filter_corpus(self, corpus:list[CorpusPaper]) -> list[CorpusPaper]:
        if self.include_path_patterns:
            logger.info(f"Selecting zotero papers matching include_path: {self.include_path_patterns}")
            corpus = [
                c for c in corpus
                if any(
                    glob_match(path, pattern)
                    for path in c.paths
                    for pattern in self.include_path_patterns
                )
            ]
        if self.ignore_path_patterns:
            logger.info(f"Excluding zotero papers matching ignore_path: {self.ignore_path_patterns}")
            corpus = [
                c for c in corpus
                if not any(
                    glob_match(path, pattern)
                    for path in c.paths
                    for pattern in self.ignore_path_patterns
                )
            ]
        if self.include_path_patterns or self.ignore_path_patterns:
            samples = random.sample(corpus, min(5, len(corpus)))
            samples = '\n'.join([c.title + ' - ' + '\n'.join(c.paths) for c in samples])
            logger.info(f"Selected {len(corpus)} zotero papers:\n{samples}\n...")
        return corpus

    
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
            try:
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
            except Exception as exc:
                # Any GitHub-mode failure (expired PAT, rate limit, ...) must
                # never affect the papers section: degrade to papers-only.
                logger.warning(f"GitHub recommendation flow failed: {exc}; continuing papers-only")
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
