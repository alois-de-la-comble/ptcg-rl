"""Build the docs home page's lists and its search index from the docs themselves.

    uv run python scripts/build_docs_index.py

Run it after adding or changing a doc (tests/test_docs.py fails until both are current). Keep each English page
next to its .fr translation. List the pair in DOCS and optionally link it from TASKS.

It writes the paths by task and the list of every doc into both home pages, so that they show
in any viewer, even one that runs no script. Each language has its own JavaScript index so that search also
works when the page is opened from disk.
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
LANGUAGES = ("en", "fr")
GITHUB = "https://github.com/alois-de-la-comble/ptcg-rl/blob/main/docs/"

# kind: learn (tutorials and explainers), do (step-by-step guides), look up (reference),
# notes (design notes and measurements, written as the work went).
DOCS = [
    {
        "file": "walkthrough.html",
        "kind": "learn",
        "icon": "🧭",
        "en": ("Walkthrough", "A guided tour: play a game, drive the engine from Python, write an agent, follow the heuristic agent through one decision, and measure whether a change helps."),
        "fr": ("Visite guidée", "Jouez une partie, pilotez le moteur en Python, écrivez un agent, suivez une décision de l’heuristique et mesurez les effets d’une modification."),
    },
    {
        "file": "puzzles.html",
        "kind": "do",
        "icon": "🧩",
        "en": ("Five puzzles to play", "Try Cursed Eyes, see how simulations rank the four targets and generate five puzzles from your own checkpoint."),
        "fr": ("Cinq puzzles à jouer", "Essayez Cursed Eyes, comparez les quatre cibles en simulation et générez cinq puzzles à partir de votre checkpoint."),
    },
    {
        "file": "engine.html",
        "kind": "learn",
        "icon": "⚙️",
        "en": ("The game engine", "How the engine asks questions, hides private information and controls randomness, and how we test the rules."),
        "fr": ("Le moteur de jeu", "Comment le moteur pose des questions, masque les informations privées et contrôle le hasard. Comment vérifier qu’il applique les règles."),
    },
    {
        "file": "ppo.html",
        "kind": "learn",
        "icon": "🧠",
        "en": ("Learning by playing: PPO", "How a network learns the game from wins and losses alone, one idea at a time, then how training is built here and how it compares with Deep Monte Carlo and AlphaZero."),
        "fr": ("Apprendre en jouant avec PPO", "Comment un réseau apprend à jouer à partir des victoires et des défaites. Suivez l’entraînement pas à pas et comparez PPO, Deep Monte Carlo et AlphaZero."),
    },
    {
        "file": "advanced-rl.html",
        "kind": "learn",
        "icon": "🔬",
        "en": ("Advanced concepts of reinforcement learning", "Training data, hidden information, rewards, critic diagnostics, rollout bias and self-play evaluation, with examples from the card game."),
        "fr": ("Notions avancées d’apprentissage par renforcement", "Données d’entraînement, information cachée, récompenses, diagnostic du critique, biais des simulations et évaluation en autojeu, avec des exemples du jeu."),
    },
    {
        "file": "bank.html",
        "kind": "notes",
        "icon": "🎯",
        "en": ("Archived experiment · The bank of hard positions", "How training finds mistakes and tests alternative moves on fresh deals. Compare replaying hard positions with teaching one verified preference after PPO."),
        "fr": ("Expérience archivée · La banque de positions difficiles", "Comment repérer les erreurs et tester d’autres coups sur de nouvelles donnes. Comparez le rejeu de positions difficiles et l’apprentissage d’une préférence vérifiée après PPO."),
    },
    {
        "file": "adding-a-deck.md",
        "kind": "do",
        "icon": "🃏",
        "en": ("Adding a deck", "Import a tournament list, document rulings, test new effects and prepare the deck for human play and heuristic evaluation."),
        "fr": ("Ajouter un deck", "Importez une liste de tournoi, documentez les règles, testez les effets et préparez le deck pour le jeu et l’évaluation de l’heuristique."),
    },
    {
        "file": "decks/flygon_ex.md",
        "kind": "notes",
        "icon": "📒",
        "en": ("Flygon EX implementation notes", "Follow the import, rules and strategy decisions for Steffen From’s 2007 deck."),
        "fr": ("Journal d’intégration de Flygon EX", "Suivez l’import, les décisions d’arbitrage et les choix de stratégie pour le deck de Steffen From en 2007."),
    },
    {
        "file": "training-on-ubuntu.md",
        "kind": "do",
        "icon": "🖥️",
        "en": ("Training on Ubuntu", "From a fresh Ubuntu machine with an NVIDIA GPU to a trained network: record greedy's games, clone greedy, run PPO, watch it train, play against it."),
        "fr": ("Entraîner un agent sur Ubuntu", "Depuis une installation neuve avec un GPU NVIDIA, enregistrez les parties de greedy, clonez-le, lancez PPO, suivez l’entraînement et jouez contre le réseau."),
    },
    {
        "file": "publishing-models.md",
        "kind": "do",
        "icon": "📦",
        "en": ("Sharing trained models", "Trained a model? Upload it to the Hugging Face Hub, open a pull request, and anyone can pick it in the browser. Also how models are downloaded."),
        "fr": ("Partager un modèle entraîné", "Publiez votre modèle sur le Hub Hugging Face et ouvrez une pull request pour le proposer dans le navigateur. Découvrez aussi comment le jeu télécharge les modèles."),
    },
    {
        "file": "build-play.md",
        "kind": "do",
        "icon": "🚀",
        "en": ("Distributing the game with trained models", "Build and test the browser game on Windows, macOS and Linux, then publish the archives with a Git tag."),
        "fr": ("Distribuer le jeu avec les modèles entraînés", "Créez et testez les archives du jeu pour Windows, macOS et Linux, puis publiez-les avec un tag Git."),
    },
    {
        "file": "bank/README.md",
        "kind": "notes",
        "icon": "🧪",
        "en": ("Archived bank experiments", "Run the replay and supervised preference experiments, reproduce their controls and interpret the logs."),
        "fr": ("Expériences archivées sur la banque de positions difficiles", "Lancez les expériences de rejeu et d’apprentissage supervisé des préférences, reproduisez les expériences témoins et interprétez les journaux."),
    },
    {
        "file": "rulings.md",
        "kind": "look up",
        "icon": "📜",
        "en": ("Rulings", "The rulings the engine applies, for the general rules and for each card where the text leaves room."),
        "fr": ("Décisions d’arbitrage", "Les règles générales et les décisions prises carte par carte lorsque le texte laisse place à l’interprétation."),
    },
    {
        "file": "heuristic.md",
        "kind": "notes",
        "icon": "♟️",
        "en": ("The heuristic agent", "Design of greedy: the position evaluation Φ, the turn planner, the opponent model, then the tuning, the sweeps and the notes from games against it."),
        "fr": ("L’agent heuristique", "La conception de greedy, de l’évaluation de position Φ à la planification du tour et au modèle adverse. Réglages, essais et observations après les parties."),
    },
    {
        "file": "rl-memo.md",
        "kind": "notes",
        "icon": "📈",
        "en": ("Reinforcement learning memo", "The environment, the benchmarks, the traps found, the trainer, the warm start and the speedups, with their measurements."),
        "fr": ("Mémo sur l’apprentissage par renforcement", "L’environnement, les mesures de performance, les pièges, l’entraîneur, le démarrage par imitation et les gains de vitesse mesurés."),
    },
    {
        "file": "multi-deck-moe.md",
        "kind": "notes",
        "icon": "🧪",
        "en": ("Can one model master several decks?", "Compare a mixture of experts (MoE) with a wider dense network. Test transfer, asymmetric matchups and a winning combination against Flygon."),
        "fr": ("Un seul modèle peut-il maîtriser plusieurs decks ?", "Comparer un mélange d’experts (MoE) à un réseau dense élargi. Tester le transfert, les matchups asymétriques et une combinaison gagnante contre Flygon."),
    },
    {
        "file": "deck-search.md",
        "kind": "notes",
        "icon": "🧬",
        "en": ("Discovering decks by measuring transfer between variants", "How quickly does a pilot adapt when cards change? Compare inherited policies, shared PPO and individual training before selecting lists against the metagame."),
        "fr": ("Découvrir un deck en mesurant le transfert entre variantes", "À quelle vitesse un pilote s’adapte-t-il quand les cartes changent ? Comparer l’héritage des poids, le PPO partagé et individuel avant de sélectionner les listes contre le metagame."),
    },
]

KINDS = {
    "learn": {
        "en": ("Learn", "Tutorials and explainers: why things work the way they do, with examples from the deck."),
        "fr": ("Apprendre", "Tutoriels et explications illustrés par des exemples tirés du deck."),
    },
    "do": {
        "en": ("Do", "Step-by-step guides."),
        "fr": ("Passer à la pratique", "Guides pas à pas."),
    },
    "look up": {
        "en": ("Look up", "Reference."),
        "fr": ("Consulter les règles", "Référence."),
    },
    "notes": {
        "en": ("Design notes and measurements", "Written as the work went: decisions, experiments and their numbers."),
        "fr": ("Notes de conception et mesures", "Décisions, expériences et résultats consignés au fil du projet."),
    },
}


def localized(file: str, language: str) -> str:
    path = Path(file)
    return file if language == "en" else path.with_suffix(f".{language}{path.suffix}").as_posix()


def step(link: str, en: str, fr: str, *, fr_anchor: str | None = None) -> dict:
    """HTML translations share ids. GitHub generates a new slug for each translated heading."""
    file, _, anchor = link.partition("#")
    return {"file": file, "en": (en, anchor), "fr": (fr, fr_anchor if fr_anchor is not None else anchor)}


TASKS = [
    {
        "icon": "🎮",
        "en": ("Play a game or solve puzzles", "Pick an opponent or take over a single decision."),
        "fr": ("Jouer une partie ou résoudre des puzzles", "Choisissez un adversaire ou prenez la main sur une seule décision."),
        "steps": [
            step("walkthrough.html#play", "Start the game in your browser", "Démarrer une partie dans le navigateur"),
            step("puzzles.html#play", "Play five Absolutions puzzles", "Jouer les cinq puzzles d’Absolutions"),
            step("publishing-models.md#playing-a-shared-model", "Play a model someone trained", "Affronter un modèle partagé", fr_anchor="jouer-contre-un-modèle-partagé"),
            step("training-on-ubuntu.md#9-playing-against-it", "Play a network you trained yourself", "Affronter votre propre réseau", fr_anchor="9-jouer-contre-le-modèle"),
        ],
    },
    {
        "icon": "⚙️",
        "en": ("Understand the game engine", "How a game runs, what each player sees, and why the rules can be trusted."),
        "fr": ("Comprendre le moteur de jeu", "Comment se déroule une partie, ce que voit chaque joueur et comment vérifier les règles."),
        "steps": [
            step("walkthrough.html#engine", "Drive the engine from Python", "Piloter le moteur en Python"),
            step("engine.html", "The engine explained", "Comprendre le moteur pas à pas"),
            step("adding-a-deck.md", "Add a tournament deck", "Ajouter un deck de tournoi"),
            step("rulings.md", "Rulings the engine applies", "Consulter les décisions d’arbitrage"),
        ],
    },
    {
        "icon": "♟️",
        "en": ("See how the heuristic agent decides", "greedy, the hand-written agent that is also the network's teacher."),
        "fr": ("Suivre une décision de l’agent heuristique", "Découvrez greedy, l’agent écrit à la main qui sert aussi de professeur au réseau."),
        "steps": [
            step("walkthrough.html#greedy", "How greedy decides", "Comprendre les choix de greedy"),
            step("walkthrough.html#phi", "The evaluation Φ", "Étudier la fonction d’évaluation Φ"),
            step("heuristic.md", "Design and measurements", "Consulter les choix de conception et les mesures"),
        ],
    },
    {
        "icon": "🧠",
        "en": ("Learn how the network learns", "Reinforcement learning from scratch, with examples from the deck."),
        "fr": ("Comprendre comment le réseau apprend", "Découvrez les bases de l’apprentissage par renforcement à partir de situations de jeu."),
        "steps": [
            step("ppo.html#why", "Why learn by playing", "Pourquoi apprendre en jouant"),
            step("ppo.html#loop", "The loop in this repository", "La boucle d’entraînement du projet"),
            step("puzzles.html#selection", "How the generator selects puzzles", "Comment le générateur choisit les puzzles"),
            step("advanced-rl.html", "Advanced RL concepts", "Notions avancées"),
            step("rl-memo.md#8-the-ppo-trainer-and-how-long-training-should-take", "What was measured", "Résultats mesurés", fr_anchor="8-lentraîneur-ppo-et-la-durée-estimée-de-lentraînement"),
        ],
    },
    {
        "icon": "🏋️",
        "en": ("Train a network", "Record, clone, then PPO on a GPU machine."),
        "fr": ("Entraîner un réseau", "Enregistrez des parties, clonez greedy puis lancez PPO sur une machine équipée d’un GPU."),
        "steps": [
            step("ppo.html#details", "Why there is a warm start", "Pourquoi démarrer par imitation"),
            step("training-on-ubuntu.md", "The step-by-step guide", "Suivre le guide pas à pas"),
            step("training-on-ubuntu.md#8-watching-it-train", "Watching it train", "Suivre l’entraînement", fr_anchor="8-suivre-lentraînement"),
        ],
    },
    {
        "icon": "📦",
        "en": ("Share your trained model", "Upload it to the Hugging Face Hub and open a pull request: everyone can play it."),
        "fr": ("Partager votre modèle", "Publiez-le sur le Hub Hugging Face et ouvrez une pull request pour que chacun puisse l’affronter."),
        "steps": [
            step("publishing-models.md#why-it-works-this-way", "Why it works this way", "Comprendre le fonctionnement", fr_anchor="pourquoi-ce-fonctionnement"),
            step("publishing-models.md#sharing-your-model", "Share your model, step by step", "Partager un modèle pas à pas", fr_anchor="partager-votre-modèle"),
            step("publishing-models.md#4-open-a-pull-request", "Open the pull request", "Ouvrir une pull request", fr_anchor="4-ouvrir-une-pull-request"),
        ],
    },
    {
        "icon": "🛠️",
        "en": ("Write an agent or change the code", "The agent interface, and how to tell whether a change helps."),
        "fr": ("Écrire un agent ou modifier le code", "Découvrez l’interface des agents et mesurez les effets d’une modification."),
        "steps": [
            step("walkthrough.html#agent", "Write an agent", "Écrire un agent"),
            step("walkthrough.html#measure", "Measure a change", "Mesurer une amélioration"),
            step("walkthrough.html#speed", "Speed and reproducibility", "Vitesse et reproductibilité"),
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
        if line.startswith(("**English** / [Français](", "[English](")) and "Français" in line:
            continue
        if line.startswith("```"):
            fenced = not fenced
        match = None if fenced else re.match(r"^(#{1,3}) (.+)$", line)
        if match is None:
            sections[-1]["text"].append(line)
            continue
        # Keep underscores inside code identifiers such as greedy_v2 in GitHub anchors.
        heading = plain(re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", match.group(2)).replace("`", "").replace("*", ""))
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


def build(language: str = "en") -> dict:
    docs, sections = [], []
    for doc in DOCS:
        file = localized(doc["file"], language)
        title, summary = doc[language]
        path = DOCS_DIR / file
        parts = html_sections(path) if path.suffix == ".html" else markdown_sections(path)
        words = sum(len(part["text"].split()) for part in parts)
        docs.append({
            "file": file, "title": title, "summary": summary, "kind": doc["kind"], "icon": doc["icon"],
            "url": doc_url(file), "minutes": max(1, round(words / 220)), "language": language,
        })
        for part in parts:
            if not part["text"] and not part["heading"]:
                continue
            sections.append({
                "doc": file,
                "heading": part["heading"] if part["anchor"] else title,
                "subheadings": part["subheadings"],
                "url": doc_url(file, part["anchor"]),
                "text": part["text"],
            })
    tasks = []
    for task in TASKS:
        title, summary = task[language]
        steps = []
        for item in task["steps"]:
            label, anchor = item[language]
            steps.append([label, doc_url(localized(item["file"], language), anchor)])
        tasks.append({"title": title, "summary": summary, "icon": task["icon"], "steps": steps})
    return {"language": language, "docs": docs, "tasks": tasks, "sections": sections}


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
    language = index["language"]
    minutes, github = ("min de lecture", "sur GitHub") if language == "fr" else ("min read", "on GitHub")
    for kind, labels in KINDS.items():
        title, about = labels[language]
        cards = []
        for doc in (doc for doc in index["docs"] if doc["kind"] == kind):
            pills = [f'<span class="pill">{doc["minutes"]} {minutes}</span>']
            if doc["file"].endswith(".md"):
                pills.append(f'<span class="pill">{github}</span>')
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
    for language in LANGUAGES:
        index = build(language)
        search = DOCS_DIR / localized("search-index.js", language)
        home = DOCS_DIR / localized("index.html", language)
        search.write_text(render(index))
        home.write_text(render_home(index, home.read_text()))
        print(f"{search.name} and {home.name} — {len(index['docs'])} docs, {len(index['sections'])} sections")


if __name__ == "__main__":
    main()
