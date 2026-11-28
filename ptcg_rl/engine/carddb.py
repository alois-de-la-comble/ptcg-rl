"""Static card data, loaded from data/cards.json (pokemontcg.io export)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

TYPE_CODES = {
    "Lightning": "L",
    "Psychic": "P",
    "Darkness": "D",
    "Water": "W",
    "Colorless": "C",
    "Fighting": "F",
    "Metal": "M",
    "Fire": "R",
    "Grass": "G",
}
# Every energy type except Colorless. A unit providing all of them can pay any cost.
ALL_TYPES = frozenset(t for t in TYPE_CODES.values() if t != "C")


@dataclass(frozen=True)
class AttackDef:
    name: str
    cost: tuple[str, ...]  # type codes, e.g. ("L", "C")
    damage: int  # printed base damage ("60+" -> 60, "" -> 0)
    text: str


@dataclass(frozen=True)
class CardDef:
    id: str
    name: str
    supertype: str  # "Pokemon" | "Trainer" | "Energy"
    subtypes: frozenset[str]
    image: str
    hp: int = 0
    type: str | None = None
    evolves_from: str | None = None
    attacks: tuple[AttackDef, ...] = ()
    power: str | None = None  # Poké-Power name
    body: str | None = None  # Poké-Body name
    weakness: str | None = None
    resistance: str | None = None
    resistance_value: int = 0
    retreat: int = 0
    provides: str | None = None  # basic energy type code

    # --- Pokémon ---
    @property
    def is_pokemon(self) -> bool:
        return self.supertype == "Pokemon"

    @property
    def is_basic_pokemon(self) -> bool:
        return self.is_pokemon and "Basic" in self.subtypes

    @property
    def stage(self) -> int:
        if "Stage 2" in self.subtypes:
            return 2
        if "Stage 1" in self.subtypes:
            return 1
        return 0

    @property
    def is_evolution(self) -> bool:
        return self.is_pokemon and self.stage > 0

    @property
    def is_ex(self) -> bool:
        return "ex" in self.subtypes

    @property
    def is_delta(self) -> bool:
        return "δ" in self.name

    @property
    def has_power_or_body(self) -> bool:
        return self.power is not None or self.body is not None

    @property
    def prize_value(self) -> int:
        return 2 if self.is_ex else 1

    # --- Trainers ---
    @property
    def is_trainer(self) -> bool:
        return self.supertype == "Trainer"

    @property
    def is_supporter(self) -> bool:
        return self.is_trainer and "Supporter" in self.subtypes

    @property
    def is_stadium(self) -> bool:
        return self.is_trainer and "Stadium" in self.subtypes

    @property
    def is_item(self) -> bool:
        return self.is_trainer and not self.is_supporter and not self.is_stadium

    # --- Energy ---
    @property
    def is_energy(self) -> bool:
        return self.supertype == "Energy"

    @property
    def is_basic_energy(self) -> bool:
        return self.is_energy and "Basic" in self.subtypes

    def __repr__(self) -> str:
        return f"CardDef({self.name})"


def _damage(raw: str) -> int:
    m = re.match(r"\d+", raw or "")
    return int(m.group()) if m else 0


def _parse(raw: dict) -> CardDef:
    supertype = "Pokemon" if raw["supertype"].startswith("Pok") else raw["supertype"]
    kw: dict = dict(
        id=raw["id"],
        name=raw["name"],
        supertype=supertype,
        subtypes=frozenset(raw.get("subtypes", [])),
        image=raw.get("image", ""),
    )
    if supertype == "Pokemon":
        kw.update(
            hp=int(raw["hp"]),
            type=TYPE_CODES[raw["types"][0]],
            evolves_from=raw.get("evolvesFrom"),
            attacks=tuple(
                AttackDef(a["name"], tuple(TYPE_CODES[c] for c in a["cost"]), _damage(a.get("damage", "")), a.get("text", ""))
                for a in raw.get("attacks", [])
            ),
            retreat=len(raw.get("retreatCost", [])),
        )
        for ab in raw.get("abilities", []):
            if ab["type"] == "Poké-Power":
                kw["power"] = ab["name"]
            elif ab["type"] == "Poké-Body":
                kw["body"] = ab["name"]
        if raw.get("weaknesses"):
            kw["weakness"] = TYPE_CODES[raw["weaknesses"][0]["type"]]
        if raw.get("resistances"):
            r = raw["resistances"][0]
            kw["resistance"] = TYPE_CODES[r["type"]]
            kw["resistance_value"] = abs(int(r["value"]))
    elif supertype == "Energy" and raw.get("provides"):
        kw["provides"] = TYPE_CODES[raw["provides"][0]]
    return CardDef(**kw)


@cache
def card_db() -> dict[str, CardDef]:
    """All card definitions, keyed by card name (names are unique in this card pool)."""
    raw = json.loads((DATA_DIR / "cards.json").read_text())
    defs = [_parse(c) for c in raw.values()]
    return {d.name: d for d in defs}


@cache
def load_deck(name: str = "destiny") -> tuple[str, ...]:
    """The 60 card names of a deck list in data/deck_<name>.json."""
    deck = json.loads((DATA_DIR / f"deck_{name}.json").read_text())
    by_id = {d.id: d.name for d in card_db().values()}
    names = tuple(by_id[c["id"]] for c in deck["cards"] for _ in range(c["count"]))
    assert len(names) == 60, len(names)
    return names
