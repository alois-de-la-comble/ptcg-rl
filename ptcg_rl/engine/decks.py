"""Deck lists, in data/decks/<name>.json, and matchups between them.

A deck's `name` is its file name without .json ("absolutions"): the id that scripts, agents,
data/models.json and the web page use. Its `title` is the name players know it by ("Absolutions").

A deck file:

    {"title": "Absolutions", "player": "Tom Roos", "event": "World Championships 2007 — Masters, 1st place",
     "format": "DX-DP", "source": "<url of the list>",
     "cards": [{"count": 4, "id": "ex16-92", "name": "Absol ex"}, ...]}

Cards are found by `id` in data/cards.json (scripts/add_deck_cards.py adds a deck and its cards). A
matchup is written "deck:against", the deck of the first player named then the deck it plays.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache

from .carddb import DATA_DIR, card_db

DECKS_DIR = DATA_DIR / "decks"
DECK_SIZE = 60
DEFAULT_DECK = "absolutions"


@dataclass(frozen=True)
class Deck:
    name: str  # file name without .json: the deck's id
    title: str  # the name players know it by
    cards: tuple[str, ...]  # the 60 card names, in list order
    player: str = ""
    event: str = ""
    format: str = ""
    source: str = ""

    def __repr__(self) -> str:
        return f"Deck({self.name})"


def deck_names() -> list[str]:
    """The decks a game can use: data/decks/<name>.json."""
    return sorted(path.stem for path in DECKS_DIR.glob("*.json"))


@cache
def load_deck(name: str = DEFAULT_DECK) -> Deck:
    path = DECKS_DIR / f"{name}.json"
    if not path.exists():
        raise ValueError(f"unknown deck {name!r}; known decks: {', '.join(deck_names())}")
    data = json.loads(path.read_text())
    name_by_id = {card_def.id: card_def.name for card_def in card_db().values()}
    missing = [entry["id"] for entry in data["cards"] if entry["id"] not in name_by_id]
    if missing:
        raise ValueError(f"deck {name!r} has cards missing from data/cards.json: {missing}")
    cards = tuple(name_by_id[entry["id"]] for entry in data["cards"] for _ in range(entry["count"]))
    if len(cards) != DECK_SIZE:
        raise ValueError(f"deck {name!r} has {len(cards)} cards, not {DECK_SIZE}")
    return Deck(name, data["title"], cards, data.get("player", ""), data.get("event", ""), data.get("format", ""), data.get("source", ""))


def parse_matchup(text: str) -> tuple[str, str]:
    """"absolutions:flygon_ex" -> ("absolutions", "flygon_ex"), both decks checked to exist."""
    deck, separator, against = text.partition(":")
    if not separator or not deck or not against:
        raise ValueError(f"a matchup is deck:against, got {text!r}")
    for name in (deck, against):
        if name not in deck_names():
            raise ValueError(f"unknown deck {name!r}; known decks: {', '.join(deck_names())}")
    return deck, against


MIRROR = (DEFAULT_DECK, DEFAULT_DECK)


def matchup_argument(text: str) -> tuple[str, str]:
    """`parse_matchup` for argparse's `type=`: an unknown deck shows the known ones."""
    import argparse

    try:
        return parse_matchup(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None
