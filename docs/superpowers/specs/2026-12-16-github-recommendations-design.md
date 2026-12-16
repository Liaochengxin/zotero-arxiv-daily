# GitHub Project Recommendations — Design

Date: 2026-12-16
Status: Approved (conversation design, pending implementation)

## Goal

Extend zotero-arxiv-daily so the daily email also recommends GitHub repositories,
anchored to two interest profiles: the user's Zotero library (research interests)
and their GitHub stars (developer interests). One email per day, three sections:
papers, "GitHub · picked for you", "GitHub · trending today".

## Non-goals

- No other platforms (HN, Product Hunt) in this iteration. The retriever plugin
  system already admits them later.
- No auto-derivation of search queries from the corpus. Queries are explicit
  config, seeded once.
- No change to paper recommendation behavior: paper scores, ordering, and email
  section must remain byte-identical to today.

## Architecture

```
Executor
├─ fetch_zotero_corpus()            (unchanged)
├─ fetch_stars_corpus()             (new: GitHub API, cached embeddings)
├─ retrievers = {arxiv, bioRxiv, medRxiv, chemRxiv, github}
│     github: search mode + trending mode
├─ rerank:
│     papers      → vs Zotero corpus                          (unchanged)
│     gh_search   → vs Zotero ⊕ stars, max-pooled             (new)
│     gh_trending → vs Zotero ⊕ stars, max-pooled             (new)
└─ email: [Papers] [GitHub: picked for you] [GitHub: trending]   (renderer change)
```

Why per-corpus scoring: `BaseReranker.rerank` uses time-decay weighted-mean
similarity over one corpus. Merging hundreds of starred repos into the Zotero
corpus would swamp the recency weighting and dilute single-interest hits. The
reranker itself stays untouched; callers combine per-corpus scores.

## Components

### 1. GitHub retriever — `src/zotero_arxiv_daily/retriever/github_retriever.py`

Registered via `@register_retriever("github")`, implements the standard
`BaseRetriever` interface. `_retrieve_raw_papers()` runs two modes:

- **Search mode** (on-profile): `GET /search/repositories`
  with `q=created:>YYYY-MM-DD <query>&sort=stars`, one request per configured
  query, authenticated with the user's PAT. Filters results by
  `min_stars`. Deduplicates repos across queries.
- **Trending mode** (discovery): fetch
  `https://github.com/trending/<language>?since=daily` per configured language
  and extract `owner/name` from the HTML with a stdlib `html.parser`-based
  extractor (no new dependency). Trending gives no creation date, so repos are
  filtered only by the seen-state and score threshold.

`convert_to_paper()` maps a repo to the existing `Paper`:
- `title` = `owner/name`
- `abstract` = repo description + README body (fetched via
  `GET /repos/{owner}/{repo}/readme`, base64-decoded, truncated to 4000 chars;
  README fetch failure falls back to description only)
- stars and topics stored in metadata for email rendering
- returns `None` for repos already recorded in the sent-state (same dedup
  mechanism papers use)

### 2. Stars corpus — `Executor.fetch_stars_corpus()`

- `GET /users/{owner}/starred`, paginated (`per_page=100`), with the
  `application/vnd.github.star+json` accept header to get `starred_at`.
- Each star becomes a `CorpusPaper(title=owner/name,
  abstract=description+README-truncated, added_date=starred_at)` so the
  existing time-decay weighting applies verbatim: recently starred repos weigh
  more.
- **Embedding cache**: a JSON state file next to the existing sent-state file
  (outside the repo tree), keyed by `owner/name`, storing the repo's last-push
  date and the rendered abstract text. A star is re-embedded only when its push
  date changed. First run embeds all stars once; steady-state runs embed only
  new/changed stars.

### 3. Score combination

For each GitHub candidate: `score = max(sim_score vs Zotero corpus,
sim_score vs stars corpus)`, computed by calling the existing reranker once per
corpus and max-pooling the two scores. A repo hitting either interest surfaces
at full strength. Candidates below `min_score` are dropped (mainly filters
trending noise). Papers use the current single-corpus call, unchanged.

### 4. Email rendering

`construct_email.render_email` gains two optional sections rendered after the
papers section:

- **GitHub · picked for you** — search-mode survivors, reranked
- **GitHub · trending today** — trending-mode survivors, reranked

Each entry: repo full name (linked), star count, source badge, LLM TLDR via the
existing `generate_tldr` path. Sections with no survivors are omitted.

### 5. Configuration (`config/base.yaml`, overrides in `custom.yaml`)

```yaml
source:
  github:
    enabled: ${oc.env:ENABLE_GITHUB,true}
    token: ${oc.env:GH_PAT,null}
    search_queries:            # explicit, user-curated
      - "topic:high-energy-physics"
      - "topic:machine-learning language:python"
    search_min_stars: 5
    search_created_since_days: 7
    trending_languages: ["python"]
    min_score: 1.0             # reranker scale: 0–10
```

Token scope: classic PAT, `read:user` (read-only). Passed as the Actions secret
`GH_PAT` — deliberately not `GITHUB_TOKEN`, which Actions reserves. Missing
token + `enabled` ⇒ GitHub retriever logs a warning and is skipped entirely;
the email degrades to papers-only.

## Error handling

Same philosophy as the arXiv degradation fix: one source failing never kills
the email.

- Trending scrape failure or HTML layout change → log warning, omit trending
  section, search results still delivered.
- Search API rate limit / 5xx → bounded retry with backoff, then skip that query.
- Stars fetch or README fetch failure → fall back to description-only text or
  skip the star; never abort the run.
- Any GitHub-mode failure never affects the papers section.

## Testing

Stub-based, no network, matching the existing suite conventions:

- Trending HTML parsing against a fixture HTML file.
- Search/stars/README endpoint mapping from fixture JSON (mock client).
- `convert_to_paper`: description+README composition, truncation, README
  fallback, seen-state dedup.
- Score max-pooling: candidate matching only one corpus gets that corpus's
  score, not a diluted mean.
- Embedding cache: new star embeds; unchanged star is a cache hit; pushed
  star re-embeds.
- Email: sections render in order, empty sections omitted, papers section
  unchanged.
- Missing-token degradation path.

## Ops

- New Actions secret: `GH_PAT` (classic PAT, `read:user`).
- Workflow env: pass `GH_PAT` alongside existing secrets.
- First run embeds all stars (one-time LLM/embedding API cost, a few hundred
  repos); steady-state cost is candidates + changed stars only.

## Milestones

1. Stars corpus + cache + score max-pooling (backend, testable headless).
2. GitHub retriever: search mode, then trending mode.
3. Email sections + TLDR for repos.
4. Config, workflow secret wiring, docs.
