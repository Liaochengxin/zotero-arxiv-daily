"""Tests for zotero_arxiv_daily.construct_email: render_email, get_stars, get_block_html."""

from zotero_arxiv_daily.construct_email import render_email, get_stars, get_block_html, get_empty_html
from tests.canned_responses import make_sample_paper


def test_render_email_with_papers():
    papers = [make_sample_paper(score=7.5, tldr="A great paper.", affiliations=["MIT"])]
    html = render_email(papers)
    assert "Sample Paper Title" in html
    assert "A great paper." in html
    assert "MIT" in html


def test_render_email_empty_list():
    html = render_email([])
    assert "No Papers Today" in html


def test_render_email_author_truncation():
    authors = [f"Author {i}" for i in range(10)]
    paper = make_sample_paper(authors=authors, score=7.0, tldr="ok")
    html = render_email([paper])
    assert "Author 0" in html
    assert "Author 1" in html
    assert "Author 2" in html
    assert "..." in html
    assert "Author 8" in html
    assert "Author 9" in html
    # Middle authors should be truncated
    assert "Author 5" not in html


def test_render_email_affiliation_truncation():
    affiliations = [f"Uni {i}" for i in range(8)]
    paper = make_sample_paper(affiliations=affiliations, score=7.0, tldr="ok")
    html = render_email([paper])
    assert "Uni 0" in html
    assert "Uni 4" in html
    assert "..." in html
    assert "Uni 7" not in html


def test_render_email_no_affiliations():
    paper = make_sample_paper(affiliations=None, score=7.0, tldr="ok")
    html = render_email([paper])
    assert "Unknown Affiliation" in html


def test_get_stars_low_score():
    assert get_stars(5.0) == ""
    assert get_stars(6.0) == ""


def test_get_stars_high_score():
    stars = get_stars(8.0)
    assert stars.count("full-star") == 5


def test_get_stars_mid_score():
    stars = get_stars(7.0)
    assert "star" in stars
    assert stars.count("full-star") + stars.count("half-star") > 0


def test_get_block_html_contains_all_fields():
    html = get_block_html("Title", "Auth", "3.5", "Summary", "http://pdf.url", "MIT")
    assert "Title" in html
    assert "Auth" in html
    assert "3.5" in html
    assert "Summary" in html
    assert "http://pdf.url" in html
    assert "MIT" in html


def test_get_empty_html():
    html = get_empty_html()
    assert "No Papers Today" in html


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
    assert "GitHub &middot; picked for you" in html
    assert "GitHub &middot; trending today" in html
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
