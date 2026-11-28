"""What attached energy provides, and whether it pays a cost."""

from __future__ import annotations

from .carddb import ALL_TYPES
from .state import Card, PokemonSlot

COLORLESS = frozenset({"C"})

# Pokémon cards that can be attached as Special Energy.
POKEMON_AS_ENERGY = {"Holon's Castform", "Holon's Voltorb"}


def is_special_energy(card: Card) -> bool:
    d = card.defn
    return (d.is_energy and not d.is_basic_energy) or d.name in POKEMON_AS_ENERGY


def card_units(card: Card, slot: PokemonSlot) -> list[frozenset[str]]:
    """Energy units provided by one attached card. Each unit is the set of types it can pay."""
    d = card.defn
    if d.is_basic_energy:
        return [frozenset({d.provides})]
    if d.name == "Multi Energy":
        # Provides Colorless if the Pokémon has any *other* Special Energy (two Multi cancel each other).
        if any(is_special_energy(e) for e in slot.energies if e is not card):
            return [COLORLESS]
        return [ALL_TYPES]
    if d.name == "Holon's Castform":
        return [ALL_TYPES, ALL_TYPES]
    if d.name == "Holon's Voltorb":
        return [COLORLESS]
    raise ValueError(f"{d.name} is not an energy")


def units(slot: PokemonSlot) -> list[frozenset[str]]:
    return [u for e in slot.energies for u in card_units(e, slot)]


def can_pay(available: list[frozenset[str]], cost: list[str] | tuple[str, ...]) -> bool:
    typed = sorted((c for c in cost if c != "C"))
    n_colorless = len(cost) - len(typed)
    if len(available) < len(cost):
        return False

    def assign(i: int, used: frozenset[int]) -> bool:
        if i == len(typed):
            return len(available) - len(used) >= n_colorless
        for j, u in enumerate(available):
            if j not in used and typed[i] in u:
                if assign(i + 1, used | {j}):
                    return True
        return False

    return assign(0, frozenset())


def provides_type(card: Card, slot: PokemonSlot, t: str) -> bool:
    return any(t in u for u in card_units(card, slot))
