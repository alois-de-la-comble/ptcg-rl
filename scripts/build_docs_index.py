"""Build the docs home page's lists and its search index from the docs themselves.

    uv run python scripts/build_docs_index.py

Run it after adding or changing a doc (tests/test_docs.py fails until both are current). A new doc
also needs an entry in DOCS below, and can be added to the TASKS it helps with.

It writes the paths by task and the list of every doc into docs/index.html itself, so that they show
in any viewer, even one that runs no script. The search needs docs/search-index.js: a script, not
JSON, so that the page also searches when opened from the disk.
HTML docs are split at their <section id=...> elements, Markdown docs at their ## and ### headings.
Markdown docs open on GitHub, which renders them; their anchors follow GitHub's rule.
"""

from __future__ import annotations

import json
import re
import unicodedata
from html import escape
from html.parser import HTMLParser
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"
INDEX = DOCS_DIR / "search-index.js"
HOME = DOCS_DIR / "index.html"
GITHUB = "https://github.com/alois-de-la-comble/ptcg-rl/blob/main/docs/"

# kind: learn (tutorials and explainers), do (step-by-step guides), look up (reference),
# notes (design notes and measurements, written as the work went).
DOCS = [
    {
        "file": "walkthrough.html",
        "title": "Walkthrough",
        "summary": "A guided tour: play a game, drive the engine from Python, write an agent, follow the heuristic agent through one decision, and measure whether a change helps.",
        "kind": "learn",
        "icon": "🧭",
    },
    {
        "file": "engine.html",
        "title": "Le moteur de jeu",
        "summary": "How the game engine works: it asks questions, hides what a player can't see, keeps randomness under control, and how we know its rules are right.",
        "kind": "learn",
        "icon": "⚙️",
        "language": "fr",
    },
    {
        "file": "ppo.html",
        "title": "Learning by playing: PPO",
        "summary": "How a network learns the game from wins and losses alone, one idea at a time, then how training is built here and how it compares with Deep Monte Carlo and AlphaZero.",
        "kind": "learn",
        "icon": "🧠",
    },
    {
        "file": "training-on-ubuntu.md",
        "title": "Training on Ubuntu",
        "summary": "From a fresh Ubuntu machine with an NVIDIA GPU to a trained network: record greedy's games, clone greedy, run PPO, watch it train, play against it.",
        "kind": "do",
        "icon": "🖥️",
    },
    {
        "file": "publishing-models.md",
        "title": "Sharing trained models",
        "summary": "Trained a model? Upload it to the Hugging Face Hub, open a pull request, and anyone can pick it in the browser. Also how models are downloaded.",
        "kind": "do",
        "icon": "📦",
    },
    {
        "file": "build-play.md",
        "title": "Distribuer le jeu avec les modèles entraînés",
        "summary": "Build and test the browser game on Windows, macOS and Linux, then publish the archives with a Git tag.",
        "kind": "do",
        "icon": "🚀",
        "language": "fr",
    },
    {
        "file": "rulings.md",
        "title": "Rulings",
        "summary": "The rulings the engine applies, for the general rules and for each card where the text leaves room.",
        "kind": "look up",
        "icon": "📜",
    },
    {
        "file": "heuristic.md",
        "title": "The heuristic agent",
        "summary": "Design of greedy: the position evaluation Φ, the turn planner, the opponent model, then the tuning, the sweeps and the notes from games against it.",
        "kind": "notes",
        "icon": "♟️",
    },
    {
        "file": "rl-memo.md",
        "title": "Reinforcement learning memo",
        "summary": "The environment, the benchmarks, the traps found, the trainer, the warm start and the speedups, with their measurements.",
        "kind": "notes",
        "icon": "📈",
    },
]

KINDS = [
    ("learn", "Learn", "Tutorials and explainers: why things work the way they do, with examples from the deck."),
    ("do", "Do", "Step-by-step guides."),
    ("look up", "Look up", "Reference."),
    ("notes", "Design notes and measurements", "Written as the work went: decisions, experiments and their numbers."),
]

# What a reader may want to do, and where to go, in order. Links are doc files with an optional
# anchor, checked by tests/test_docs.py.
TASKS = [
    {
        "title": "Play against the agent",
        "summary": "Start the browser game and pick an opponent.",
        "icon": "🎮",
        "steps": [
            ["Start the game in your browser", "walkthrough.html#play"],
            ["Play a model someone trained", "publishing-models.md#playing-a-shared-model"],
            ["Play a network you trained yourself", "training-on-ubuntu.md#9-playing-against-it"],
        ],
    },
    {
        "title": "Understand the game engine",
        "summary": "How a game runs, what each player sees, and why the rules can be trusted.",
        "icon": "⚙️",
        "steps": [
            ["Drive the engine from Python", "walkthrough.html#engine"],
            ["The engine explained (French)", "engine.html"],
            ["Rulings the engine applies", "rulings.md"],
        ],
    },
    {
        "title": "See how the heuristic agent decides",
        "summary": "greedy, the hand-written agent that is also the network's teacher.",
        "icon": "♟️",
        "steps": [
            ["How greedy decides", "walkthrough.html#greedy"],
            ["The evaluation Φ", "walkthrough.html#phi"],
            ["Design and measurements", "heuristic.md"],
        ],
    },
    {
        "title": "Learn how the network learns",
        "summary": "Reinforcement learning from scratch, with examples from the deck.",
        "icon": "🧠",
        "steps": [
            ["Why learn by playing", "ppo.html#why"],
            ["The loop in this repository", "ppo.html#loop"],
            ["What was measured", "rl-memo.md#8-the-ppo-trainer-and-how-long-training-should-take"],
        ],
    },
    {
        "title": "Train a network",
        "summary": "Record, clone, then PPO on a GPU machine.",
        "icon": "🏋️",
        "steps": [
            ["Why there is a warm start", "ppo.html#details"],
            ["The step-by-step guide", "training-on-ubuntu.md"],
            ["Watching it train", "training-on-ubuntu.md#8-watching-it-train"],
        ],
    },
    {
        "title": "Share your trained model",
        "summary": "Upload it to the Hugging Face Hub and open a pull request: everyone can play it.",
        "icon": "📦",
        "steps": [
            ["Why it works this way", "publishing-models.md#why-it-works-this-way"],
            ["Share your model, step by step", "publishing-models.md#sharing-your-model"],
            ["Open the pull request", "publishing-models.md#4-open-a-pull-request"],
        ],
    },
    {
        "title": "Write an agent or change the code",
        "summary": "The agent interface, and how to tell whether a change helps.",
        "icon": "🛠️",
        "steps": [
            ["Write an agent", "walkthrough.html#agent"],
            ["Measure a change", "walkthrough.html#measure"],
            ["Speed and reproducibility", "walkthrough.html#speed"],
        ],
    },
]


def plain(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


# ------------------------------------------------------------------------------------------- HTML


class _HtmlSections(HTMLParser):
    """Splits a page at its <section id> elements; the header before them is the intro."""

    SKIP_TAGS = {"script", "style", "svg", "nav", "footer", "button"}
    SKIP_CLASSES = {"eyebrow", "n"}  # the breadcrumb above the title, the number before an h2

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.sections = [{"anchor": "", "heading": "", "subheadings": [], "text": []}]
        self.skip_tag: str | None = None  # inside this element, nothing is indexed
        self.skip_nesting = 0
        self.heading: list[str] | None = None
        self.heading_tag = ""

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if self.skip_tag is not None:
            self.skip_nesting += tag == self.skip_tag
            return
        if tag in self.SKIP_TAGS or self.SKIP_CLASSES & set((attrs.get("class") or "").split()):
            self.skip_tag, self.skip_nesting = tag, 1
        elif tag == "section" and attrs.get("id"):
            self.sections.append({"anchor": attrs["id"], "heading": "", "subheadings": [], "text": []})
        elif tag in ("h1", "h2", "h3"):
            self.heading, self.heading_tag = [], tag

    def handle_endtag(self, tag):
        if self.skip_tag is not None:
            if tag == self.skip_tag:
                self.skip_nesting -= 1
                if self.skip_nesting == 0:
                    self.skip_tag = None
            return
        if tag == self.heading_tag and self.heading is not None:
            text, section = plain("".join(self.heading)), self.sections[-1]
            if tag == "h1" or (tag == "h2" and not section["heading"]):
                section["heading"] = section["heading"] or text
            else:
                section["subheadings"].append(text)
            self.heading = None

    def handle_data(self, data):
        if self.skip_tag is not None or self.lasttag in ("title", "head"):
            return
        if self.heading is not None:
            self.heading.append(data)
        else:
            self.sections[-1]["text"].append(data)


def html_sections(path: Path) -> list[dict]:
    parser = _HtmlSections()
    parser.feed(path.read_text())
    return [
        {"anchor": s["anchor"], "heading": s["heading"], "subheadings": s["subheadings"], "text": plain(" ".join(s["text"]))}
        for s in parser.sections
    ]


# --------------------------------------------------------------------------------------- Markdown


def github_slug(heading: str) -> str:
    """The anchor GitHub gives a heading: lower case, punctuation dropped, spaces to hyphens."""
    kept = (ch for ch in heading.lower() if ch.isalnum() or ch in "-_ " or unicodedata.category(ch).startswith("M"))
    return "".join(kept).replace(" ", "-")


def markdown_text(text: str) -> str:
    """Markdown as plain text: links keep their words, code and emphasis lose their marks."""
    text = re.sub(r"```.*?```", lambda match: match.group(0).strip("`"), text, flags=re.S)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[`*_|]|^#+ |^\s*[-:| ]+$", " ", text, flags=re.M)
    return plain(text)


def markdown_sections(path: Path) -> list[dict]:
    sections = [{"anchor": "", "heading": "", "subheadings": [], "text": []}]
    seen: dict[str, int] = {}
    fenced = False
    for line in path.read_text().splitlines():
        if line.startswith("```"):
            fenced = not fenced
        match = None if fenced else re.match(r"^(#{1,3}) (.+)$", line)
        if match is None:
            sections[-1]["text"].append(line)
            continue
        heading = markdown_text(match.group(2))
        slug = github_slug(heading)
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        if len(match.group(1)) == 1:
            sections[0]["heading"] = heading
        else:
            sections.append({"anchor": slug if not count else f"{slug}-{count}", "heading": heading, "subheadings": [], "text": []})
    return [{**s, "text": markdown_text("\n".join(s["text"]))} for s in sections]


# ------------------------------------------------------------------------------------------ index


def doc_url(file: str, anchor: str = "") -> str:
    """Where a link to a doc goes: HTML pages next to the home page, Markdown on GitHub."""
    base = file if file.endswith(".html") else GITHUB + file
    return f"{base}#{anchor}" if anchor else base


def build() -> dict:
    docs, sections = [], []
    for doc in DOCS:
        path = DOCS_DIR / doc["file"]
        parts = html_sections(path) if path.suffix == ".html" else markdown_sections(path)
        words = sum(len(part["text"].split()) for part in parts)
        docs.append(doc | {"url": doc_url(doc["file"]), "minutes": max(1, round(words / 220)), "language": doc.get("language", "en")})
        for part in parts:
            if not part["text"] and not part["heading"]:
                continue
            sections.append({
                "doc": doc["file"],
                "heading": part["heading"] if part["anchor"] else doc["title"],
                "subheadings": part["subheadings"],
                "url": doc_url(doc["file"], part["anchor"]),
                "text": part["text"],
            })
    tasks = [task | {"steps": [[label, doc_url(*link.split("#", 1))] for label, link in task["steps"]]} for task in TASKS]
    return {"docs": docs, "tasks": tasks, "sections": sections}


def render(index: dict) -> str:
    return (
        "// Built by scripts/build_docs_index.py from the files of docs/: don't edit it by hand.\n"
        f"window.DOCS_INDEX = {json.dumps(index, ensure_ascii=False, indent=1)};\n"
    )


# ------------------------------------------------------------------------------------ home page


def tasks_html(index: dict) -> str:
    cards = []
    for task in index["tasks"]:
        steps = "".join(f'<li><a href="{escape(url)}">{escape(label)}</a></li>' for label, url in task["steps"])
        cards.append(
            f'      <div class="card task"><span class="icon" aria-hidden="true">{task["icon"]}</span>'
            f'<h4>{escape(task["title"])}</h4><p>{escape(task["summary"])}</p><ol>{steps}</ol></div>'
        )
    return '    <div class="grid">\n' + "\n".join(cards) + "\n    </div>"


def catalogue_html(index: dict) -> str:
    groups = []
    for kind, title, about in KINDS:
        cards = []
        for doc in (doc for doc in index["docs"] if doc["kind"] == kind):
            pills = [f'<span class="pill">{doc["minutes"]} min read</span>']
            if doc["language"] == "fr":
                pills.append('<span class="pill fr">en français</span>')
            if doc["file"].endswith(".md"):
                pills.append('<span class="pill">on GitHub</span>')
            parts = [s for s in index["sections"] if s["doc"] == doc["file"] and s["url"] != doc["url"]]
            items = "".join(f'<li><a href="{escape(s["url"])}">{escape(s["heading"])}</a></li>' for s in parts)
            sections = f'<details><summary>{len(parts)} sections</summary><ul>{items}</ul></details>' if parts else ""
            cards.append(
                f'        <div class="card doc"><span class="icon" aria-hidden="true">{doc["icon"]}</span>'
                f'<h4><a href="{escape(doc["url"])}">{escape(doc["title"])}</a></h4><p>{escape(doc["summary"])}</p>'
                f'<div class="meta">{"".join(pills)}</div>{sections}</div>'
            )
        if cards:
            groups.append(
                f'    <h3>{escape(title)}</h3>\n    <p class="sub">{escape(about)}</p>\n'
                '    <div class="grid">\n' + "\n".join(cards) + "\n    </div>"
            )
    return "\n".join(groups)


def render_home(index: dict, page: str) -> str:
    """The home page with its generated parts replaced."""
    for name, html in (("tasks", tasks_html(index)), ("catalogue", catalogue_html(index))):
        pattern = re.compile(rf"(<!-- generated:{name} [^>]*-->\n).*?(\s*<!-- /generated:{name} -->)", re.S)
        if not pattern.search(page):
            raise ValueError(f"docs/index.html has no generated:{name} markers")
        page = pattern.sub(lambda match: match.group(1) + html + match.group(2), page)
    return page


def main() -> None:
    index = build()
    INDEX.write_text(render(index))
    HOME.write_text(render_home(index, HOME.read_text()))
    print(f"{INDEX.relative_to(DOCS_DIR.parent)} and {HOME.relative_to(DOCS_DIR.parent)}: "
          f"{len(index['docs'])} docs, {len(index['sections'])} sections")


if __name__ == "__main__":
    main()
