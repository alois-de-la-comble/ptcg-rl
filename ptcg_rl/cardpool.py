"""Add a deck and its cards to the card pool (scripts/add_deck_cards.py).

A decklist is the text ptcglegends.com copies with its "copy" button, one line per card:

    Pokémon:
    3 Flygon ex LM 87
    2 Nidoqueen δ DF 7
    Trainers:
    4 Rare Candy HP 90
    Energy:
    1 Basic Lightning Energy PK 106

Each line is a count, a name, a set code and a number. The set code and the number give the card's
pokemontcg.io id ("LM 87" -> "ex12-87"). The cards missing from data/cards.json are fetched from
pokemontcg.io, kept with the fields the engine reads, and the list is written to
data/decks/<name>.json. Card names come from pokemontcg.io ("Basic Lightning Energy" is
"Lightning Energy" there), so the engine, the decks and the vocabulary use one spelling.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Callable

from .engine.carddb import DATA_DIR
from .engine.decks import DECK_SIZE, DECKS_DIR

CARDS_FILE = DATA_DIR / "cards.json"
API = "https://api.pokemontcg.io/v2/cards"

# Set codes of the EX and Diamond & Pearl eras (as ptcglegends writes them) -> pokemontcg.io set ids.
SET_IDS = {
    "RS": "ex1", "SS": "ex2", "DR": "ex3", "MA": "ex4", "HL": "ex5", "RG": "ex6", "TRR": "ex7", "DX": "ex8",
    "EM": "ex9", "UF": "ex10", "DS": "ex11", "LM": "ex12", "HP": "ex13", "CG": "ex14", "DF": "ex15", "PK": "ex16",
    "DP": "dp1", "MT": "dp2", "SW": "dp3", "GE": "dp4", "MD": "dp5", "LA": "dp6", "SF": "dp7",
}
SECTION_HEADERS = {"pokémon:", "pokemon:", "trainers:", "trainer:", "energy:", "energies:"}
# The fields of a pokemontcg.io card that data/cards.json keeps (carddb._parse_card reads them).
KEPT_FIELDS = (
    "id", "name", "supertype", "subtypes", "hp", "types", "evolvesFrom", "rules", "abilities", "attacks",
    "weaknesses", "resistances", "retreatCost", "convertedRetreatCost",
)
BASIC_ENERGY_TYPES = ("Grass", "Fire", "Water", "Lightning", "Psychic", "Fighting", "Darkness", "Metal")


@dataclass(frozen=True)
class Entry:
    count: int
    name: str  # as the decklist writes it
    card_id: str  # pokemontcg.io id, e.g. "ex12-87"


def parse_decklist(text: str) -> list[Entry]:
    entries = []
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line or line.lower() in SECTION_HEADERS:
            continue
        match = re.fullmatch(r"(\d+)\s+(.+?)\s+([A-Z]{2,3})\s+(\d+[a-z]?)", line)
        if not match:
            raise ValueError(f"line {number}: expected '<count> <name> <set code> <number>', got {line!r}")
        count, name, set_code, card_number = match.groups()
        if set_code not in SET_IDS:
            raise ValueError(f"line {number}: unknown set code {set_code!r}; known: {', '.join(SET_IDS)}")
        entries.append(Entry(int(count), name, f"{SET_IDS[set_code]}-{card_number}"))
    total = sum(entry.count for entry in entries)
    if total != DECK_SIZE:
        raise ValueError(f"the list has {total} cards, not {DECK_SIZE}")
    return entries


def fetch_from_api(card_ids: list[str]) -> dict[str, dict]:
    """The pokemontcg.io cards with these ids, by id."""
    query = "(" + " OR ".join(f"id:{card_id}" for card_id in card_ids) + ")"
    url = f"{API}?{urllib.parse.urlencode({'q': query, 'pageSize': 250})}"
    request = urllib.request.Request(url, headers={"User-Agent": "ptcg-rl add_deck_cards"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return {card["id"]: card for card in json.load(response)["data"]}


def pool_card(raw: dict, name: str | None = None) -> dict:
    """A pokemontcg.io card as data/cards.json keeps it, optionally under another name."""
    card = {field: raw[field] for field in KEPT_FIELDS if field in raw}
    if name is not None:
        card["name"] = name
    card["set"] = {"id": raw["set"]["id"], "name": raw["set"]["name"]}
    card["number"] = raw["number"]
    card["image"] = raw.get("images", {}).get("large", "")
    if raw["supertype"] == "Energy" and "Basic" in raw.get("subtypes", []):
        provided = [energy_type for energy_type in BASIC_ENERGY_TYPES if raw["name"].startswith(energy_type)]
        if provided:
            card["provides"] = provided
    return card


def add_deck(
    text: str,
    details: dict[str, str],
    *,
    renames: dict[str, str] | None = None,
    fetch: Callable[[list[str]], dict[str, dict]] = fetch_from_api,
    cards: dict[str, dict] | None = None,
) -> tuple[dict[str, dict], dict, list[str]]:
    """(the new data/cards.json content, the deck file's content, the ids added).

    `details`: title, player, event, format, source. `renames`: {card id: name} for a printing
    whose name another card of the pool already has ("Eevee (DF)")."""
    renames = renames or {}
    cards = dict(json.loads(CARDS_FILE.read_text()) if cards is None else cards)
    entries = parse_decklist(text)
    missing = sorted({entry.card_id for entry in entries} - set(cards))
    added = []
    if missing:
        fetched = fetch(missing)
        not_found = [card_id for card_id in missing if card_id not in fetched]
        if not_found:
            raise ValueError(f"pokemontcg.io has no card with the ids {not_found}")
        ids_by_name = {card["name"]: card_id for card_id, card in cards.items()}
        for card_id in missing:
            card = pool_card(fetched[card_id], renames.get(card_id))
            if card["name"] in ids_by_name:
                raise ValueError(
                    f"{card_id} is named {card['name']!r}, like {ids_by_name[card['name']]} already in the pool: "
                    f"rename it, e.g. --rename {card_id}=\"{card['name']} ({card['set']['name']})\""
                )
            cards[card_id] = card
            ids_by_name[card["name"]] = card_id
            added.append(card_id)
    deck = {
        "title": details["title"],
        **{key: details[key] for key in ("player", "event", "format", "source") if details.get(key)},
        "cards": [{"count": entry.count, "id": entry.card_id, "name": cards[entry.card_id]["name"]} for entry in entries],
    }
    return dict(sorted(cards.items())), deck, added


def save(cards: dict[str, dict], name: str, deck: dict) -> None:
    CARDS_FILE.write_text(json.dumps(cards, indent=2, ensure_ascii=False) + "\n")
    DECKS_DIR.mkdir(exist_ok=True)
    (DECKS_DIR / f"{name}.json").write_text(json.dumps(deck, indent=2, ensure_ascii=False) + "\n")
