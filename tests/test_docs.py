"""The docs home page: its index is current, lists every doc, and its links land on a real section."""

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("build_docs_index", ROOT / "scripts" / "build_docs_index.py")
builder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(builder)


def test_the_search_index_and_the_home_page_are_current():
    """After changing a doc: uv run python scripts/build_docs_index.py"""
    index = builder.build()
    assert builder.INDEX.read_text() == builder.render(index)
    home = builder.HOME.read_text()
    assert home == builder.render_home(index, home)


def test_the_home_page_lists_every_doc_without_a_script():
    home = re.sub(r"<script.*?</script>", "", builder.HOME.read_text(), flags=re.S)
    for doc in builder.DOCS:
        assert f'href="{builder.doc_url(doc["file"])}"' in home, doc["file"]


def test_every_doc_is_listed():
    files = {path.name for path in builder.DOCS_DIR.iterdir() if path.suffix in (".html", ".md")} - {"index.html"}
    assert files == {doc["file"] for doc in builder.DOCS}


def _anchors(file: str) -> set[str]:
    path = builder.DOCS_DIR / file
    if path.suffix == ".md":
        return {section["anchor"] for section in builder.markdown_sections(path)}
    return set(re.findall(r'\sid="([^"]+)"', path.read_text())) | {""}


def test_the_links_between_docs_land_on_a_section():
    links = [link for _, link in (step for task in builder.TASKS for step in task["steps"])]
    for path in builder.DOCS_DIR.glob("*.html"):
        links += [href for href in re.findall(r'href="([^"]+)"', path.read_text()) if not re.match(r"[a-z]+:|#", href)]
    links += [href.removeprefix(builder.GITHUB) for href in re.findall(r'href="([^"]+)"', "".join(
        path.read_text() for path in builder.DOCS_DIR.glob("*.html"))) if href.startswith(builder.GITHUB)]
    for path in builder.DOCS_DIR.glob("*.md"):  # relative links between Markdown docs
        links += [href for href in re.findall(r"\]\(([^)\s]+)\)", path.read_text()) if not re.match(r"[a-z]+:|#|\.\./", href)]
    for link in links:
        file, _, anchor = link.partition("#")
        assert (builder.DOCS_DIR / file).is_file(), link
        if file != "search-index.js":
            assert anchor in _anchors(file), link


def test_markdown_anchors_follow_github():
    assert builder.github_slug("1. The environment") == "1-the-environment"
    assert builder.github_slug("Observations after a game against the agent (29/11/2026)") == (
        "observations-after-a-game-against-the-agent-29112026"
    )
    assert builder.github_slug("A second reference opponent: greedy_v2 (30/11/2026)") == (
        "a-second-reference-opponent-greedy_v2-30112026"
    )
