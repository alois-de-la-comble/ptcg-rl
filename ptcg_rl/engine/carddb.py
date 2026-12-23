"""Static card data, loaded from data/cards.json (pokemontcg.io export)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from functools import cache, cached_property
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
ALL_TYPES = frozenset(code for code in TYPE_CODES.values() if code != "C")


@dataclass(frozen=True)
class AttackDef:
    name: str
    cost: tuple[str, ...]  # type codes, e.g. ("L", "C")
    damage: int  # printed base damage ("60+" -> 60, "" -> 0)
    text: str
    damage_plus: bool = False  # distinguish a printed "40+" from a fixed "40"


@dataclass(frozen=True)
class CardDef:
    """A card's printed data. The derived flags below are computed on first use, then cached:
    the engine reads them in its innermost loops."""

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
    weaknesses: tuple[str, ...] = ()
    resistances: tuple[tuple[str, int], ...] = ()  # (type, damage prevented), in printed order
    retreat: int = 0
    provides: str | None = None  # basic energy type code

    @cached_property
    def resistance_by_type(self) -> dict[str, int]:
        return dict(self.resistances)

    # Compatibility with the frozen Absolutions agents greedy_v1 and greedy_v2.
    @cached_property
    def weakness(self) -> str | None:
        return self.weaknesses[0] if self.weaknesses else None

    @cached_property
    def resistance(self) -> str | None:
        return self.resistances[0][0] if self.resistances else None

    @cached_property
    def resistance_value(self) -> int:
        return self.resistances[0][1] if self.resistances else 0

    # --- Pokémon ---
    @cached_property
    def is_pokemon(self) -> bool:
        return self.supertype == "Pokemon"

    @cached_property
    def is_basic_pokemon(self) -> bool:
        return self.is_pokemon and "Basic" in self.subtypes

    @cached_property
    def stage(self) -> int:
        if "Stage 2" in self.subtypes:
            return 2
        if "Stage 1" in self.subtypes:
            return 1
        return 0

    @cached_property
    def is_evolution(self) -> bool:
        return self.is_pokemon and self.stage > 0

    @cached_property
    def is_ex(self) -> bool:
        return "ex" in self.subtypes

    @cached_property
    def is_delta(self) -> bool:
        return "δ" in self.name

    @cached_property
    def has_power_or_body(self) -> bool:
        return self.power is not None or self.body is not None

    @cached_property
    def prize_value(self) -> int:
        return 2 if self.is_ex else 1

    # --- Trainers ---
    @cached_property
    def is_trainer(self) -> bool:
        return self.supertype == "Trainer"

    @cached_property
    def is_supporter(self) -> bool:
        return self.is_trainer and "Supporter" in self.subtypes

    @cached_property
    def is_stadium(self) -> bool:
        return self.is_trainer and "Stadium" in self.subtypes

    @cached_property
    def is_item(self) -> bool:
        return self.is_trainer and not self.is_supporter and not self.is_stadium

    # --- Energy ---
    @cached_property
    def is_energy(self) -> bool:
        return self.supertype == "Energy"

    @cached_property
    def is_basic_energy(self) -> bool:
        return self.is_energy and "Basic" in self.subtypes

    def __repr__(self) -> str:
        return f"CardDef({self.name})"


def _parse_damage(raw: str) -> int:
    match = re.match(r"\d+", raw or "")
    return int(match.group()) if match else 0


def _parse_attack(raw: dict) -> AttackDef:
    cost = tuple(TYPE_CODES[energy_type] for energy_type in raw["cost"])
    damage = raw.get("damage") or ""
    return AttackDef(raw["name"], cost, _parse_damage(damage), raw.get("text", ""), damage_plus=damage.endswith("+"))


def _parse_card(raw: dict) -> CardDef:
    supertype = "Pokemon" if raw["supertype"].startswith("Pok") else raw["supertype"]
    fields: dict = dict(
        id=raw["id"],
        name=raw["name"],
        supertype=supertype,
        subtypes=frozenset(raw.get("subtypes", [])),
        image=raw.get("image", ""),
    )
    if supertype == "Pokemon":
        fields.update(
            hp=int(raw["hp"]),
            type=TYPE_CODES[raw["types"][0]],
            evolves_from=raw.get("evolvesFrom"),
            attacks=tuple(_parse_attack(attack) for attack in raw.get("attacks", [])),
            retreat=len(raw.get("retreatCost", [])),
            weaknesses=tuple(TYPE_CODES[w["type"]] for w in raw.get("weaknesses", [])),
            resistances=tuple((TYPE_CODES[r["type"]], abs(int(r["value"]))) for r in raw.get("resistances", [])),
        )
        for ability in raw.get("abilities", []):
            if ability["type"] == "Poké-Power":
                fields["power"] = ability["name"]
            elif ability["type"] == "Poké-Body":
                fields["body"] = ability["name"]
    elif supertype == "Energy" and raw.get("provides"):
        fields["provides"] = TYPE_CODES[raw["provides"][0]]
    return CardDef(**fields)


@cache
def card_db() -> dict[str, CardDef]:
    """All card definitions, keyed by card name.

    The engine, the heuristic and the network's vocabulary know a card by its name, so two cards of the
    pool can't share one. When two decks play two printings of the same name, the second one gets a
    suffix in data/cards.json ("Eevee (DF)"), and is a different card everywhere."""
    raw_cards = json.loads((DATA_DIR / "cards.json").read_text())
    card_defs = [_parse_card(raw) for raw in raw_cards.values()]
    by_name: dict[str, CardDef] = {}
    for card_def in card_defs:
        if card_def.name in by_name:
            raise ValueError(
                f"two cards are named {card_def.name!r} in data/cards.json ({by_name[card_def.name].id} and {card_def.id}): "
                "give one of them a suffix, e.g. \"Eevee (DF)\""
            )
        by_name[card_def.name] = card_def
    # The API omits the delta marker in evolvesFrom. Use the actual pool key.
    for name, card in by_name.items():
        if card.evolves_from and card.evolves_from not in by_name and card.evolves_from + " δ" in by_name:
            by_name[name] = replace(card, evolves_from=card.evolves_from + " δ")
    return by_name
