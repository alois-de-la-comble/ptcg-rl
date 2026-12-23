"""Both languages have a static catalogue, a current search index and working links."""

import importlib.util
import re
from functools import cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("build_docs_index", ROOT / "scripts" / "build_docs_index.py")
builder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(builder)
DOCS = builder.DOCS_DIR


@pytest.mark.parametrize("language", builder.LANGUAGES)
def test_the_search_index_and_the_home_page_are_current(language):
    """After changing a doc run uv run python scripts/build_docs_index.py."""
    index = builder.build(language)
    search = builder.localized("search-index.js", language)
    home = (DOCS / builder.localized("index.html", language)).read_text()
    assert f'src="{search}"' in home
    assert (DOCS / search).read_text() == builder.render(index)
    assert home == builder.render_home(index, home)


@pytest.mark.parametrize("language", builder.LANGUAGES)
def test_the_home_page_lists_every_doc_without_a_script(language):
    home = (DOCS / builder.localized("index.html", language)).read_text()
    home = re.sub(r"<script.*?</script>", "", home, flags=re.S)
    for doc in builder.DOCS:
        file = builder.localized(doc["file"], language)
        assert f'href="{builder.doc_url(file)}"' in home, file


def test_every_doc_is_listed_in_both_languages():
    files = {path.relative_to(DOCS).as_posix() for path in DOCS.rglob("*") if path.suffix in (".html", ".md")}
    pages = ["index.html", *(doc["file"] for doc in builder.DOCS)]
    assert files == {builder.localized(file, language) for file in pages for language in builder.LANGUAGES}


@cache
def _anchors(path: Path) -> set[str]:
    if path.suffix == ".md":
        return {section["anchor"] for section in builder.markdown_sections(path)}
    return set(re.findall(r'\sid="([^"]+)"', path.read_text())) | {""}


def test_the_links_between_docs_land_on_a_section():
    for path in [*DOCS.rglob("*.html"), *DOCS.rglob("*.md"), *ROOT.glob("PLAN*.md"), *ROOT.glob("README*.md")]:
        text = path.read_text()
        if path.suffix == ".html":
            links = re.findall(r'(?:href|src)="([^"]+)"', text)
        else:
            links = re.findall(r"\]\(([^)\s]+)\)", re.sub(r"```.*?```", "", text, flags=re.S))
        for link in links:
            file, _, anchor = link.partition("#")
            if file.startswith(builder.GITHUB):
                target = DOCS / file.removeprefix(builder.GITHUB)
            elif re.match(r"[a-z]+:", file):
                continue
            else:
                target = (path.parent / file).resolve() if file else path
            if target.is_relative_to(DOCS) or target.suffix == ".md":
                assert target.is_file(), (path, link)
                if anchor:
                    assert anchor in _anchors(target), (path, link)


def test_translations_link_both_ways_and_keep_examples():
    for file in ["index.html", "../PLAN.md", "../README.md", *(doc["file"] for doc in builder.DOCS)]:
        en = DOCS / file
        fr = DOCS / builder.localized(file, "fr")
        if en.suffix == ".html":
            for page, other, language in [(en, fr, "en"), (fr, en, "fr")]:
                assert f'<html lang="{language}">' in page.read_text()
                assert f'href="{other.name}"' in page.read_text()
            assert _anchors(en) == _anchors(fr), file
            pattern = r"<pre\b.*?</pre>"
        else:
            assert f"[Français]({fr.name})" in en.read_text()
            assert f"[English]({en.name})" in fr.read_text()
            assert re.findall(r"^#+ ", en.read_text(), re.M) == re.findall(r"^#+ ", fr.read_text(), re.M), file
            pattern = r"^```.*?^```"
        assert re.findall(pattern, en.read_text(), re.M | re.S) == re.findall(pattern, fr.read_text(), re.M | re.S), file


def test_markdown_anchors_follow_github():
    assert builder.github_slug("1. The environment") == "1-the-environment"
    assert builder.github_slug("8. Suivre l’entraînement") == "8-suivre-lentraînement"
    assert builder.github_slug("Observations after a game against the agent (29/11/2026)") == (
        "observations-after-a-game-against-the-agent-29112026"
    )
    assert builder.github_slug("A second reference opponent: greedy_v2 (30/11/2026)") == (
        "a-second-reference-opponent-greedy_v2-30112026"
    )
