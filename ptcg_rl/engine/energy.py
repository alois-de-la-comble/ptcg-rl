"""What attached energy provides, and whether it pays a cost.

An energy unit is the set of type codes it can pay for; a basic Lightning Energy is
one unit {"L"}, Holon's Castform is two units that can each pay any type.

A basic Energy card provides one unit of its type. Every other card that can be attached as Energy
(Special Energy, Pokémon played as Energy) says what it provides with an ENERGY_UNITS hook in its set's
file (cards/), and its other rules with the hooks of registry.py.
"""

from __future__ import annotations

from .carddb import CardDef, card_db
from .registry import DAMAGE_MODIFIERS, ENERGY_UNITS, POKEMON_AS_ENERGY
from .state import Card, PokemonSlot

COLORLESS = frozenset({"C"})

__all__ = [
    "COLORLESS", "POKEMON_AS_ENERGY", "attack_damage_bonus", "can_attach_as_energy", "can_pay", "card_energy_units",
    "darkness_energy_bonus", "energy_units_from_names", "is_special_energy", "is_special_energy_name", "provides_type",
    "slot_energy_units",
]


def can_attach_as_energy(card_def: CardDef) -> bool:
    return card_def.is_energy or card_def.name in POKEMON_AS_ENERGY


def is_special_energy_name(name: str) -> bool:
    """Any card attached as Energy that is not a basic Energy card."""
    if name in POKEMON_AS_ENERGY:
        return True
    card_def = card_db()[name]
    return card_def.is_energy and not card_def.is_basic_energy


def is_special_energy(card: Card) -> bool:
    card_def = card.definition
    return (card_def.is_energy and not card_def.is_basic_energy) or card_def.name in POKEMON_AS_ENERGY


def _basic_unit(card_def: CardDef) -> list[frozenset[str]]:
    return [frozenset({card_def.provides})]


def _hook(name: str):
    hook = ENERGY_UNITS.get(name)
    if hook is None:
        raise ValueError(f"{name} is not an energy")
    return hook


def card_energy_units(card: Card, slot: PokemonSlot) -> list[frozenset[str]]:
    """Energy units provided by one card attached to `slot`."""
    card_def = card.definition
    if card_def.is_basic_energy:
        return _basic_unit(card_def)
    return _hook(card.name)([other.name for other in slot.energies if other is not card])


def slot_energy_units(slot: PokemonSlot) -> list[frozenset[str]]:
    """Energy units provided by every card attached to `slot`."""
    return [unit for energy in slot.energies for unit in card_energy_units(energy, slot)]


def energy_units_from_names(energy_names: list[str]) -> list[frozenset[str]]:
    """`slot_energy_units` for a Pokémon described by the names of its attached cards (an observation)."""
    definitions = card_db()
    units: list[frozenset[str]] = []
    for index, name in enumerate(energy_names):
        card_def = definitions[name]
        if card_def.is_basic_energy:
            units.append(frozenset({card_def.provides}))
        else:
            units.extend(_hook(name)([*energy_names[:index], *energy_names[index + 1 :]]))
    return units


def attack_damage_bonus(attacker_definition: CardDef, attached_names) -> int:
    """Extra damage an attack does to the Defending Pokémon, before Weakness and Resistance, from the cards
    attached to the attacker (Darkness Energy). The caller only adds it if the attack does damage at all."""
    bonus = 0
    for name in attached_names:
        modifier = DAMAGE_MODIFIERS.get(name)
        if modifier is not None:
            bonus += modifier(attacker_definition)
    return bonus


# The name the frozen heuristic (heuristic_v2) imports.
darkness_energy_bonus = attack_damage_bonus


def can_pay(available: list[frozenset[str]], cost: list[str] | tuple[str, ...]) -> bool:
    """Whether the units in `available` can pay `cost` (a list of type codes, "C" = any type)."""
    if len(available) < len(cost):  # the usual reason an attack is not available: check it first
        return False
    typed_cost = sorted(code for code in cost if code != "C")
    colorless_count = len(cost) - len(typed_cost)

    def assign(cost_index: int, used: frozenset[int]) -> bool:
        """Backtracking: give each typed cost a distinct unit, then check enough units remain for Colorless."""
        if cost_index == len(typed_cost):
            return len(available) - len(used) >= colorless_count
        for unit_index, unit in enumerate(available):
            if unit_index not in used and typed_cost[cost_index] in unit:
                if assign(cost_index + 1, used | {unit_index}):
                    return True
        return False

    return assign(0, frozenset())


def provides_type(card: Card, slot: PokemonSlot, energy_type: str) -> bool:
    return any(energy_type in unit for unit in card_energy_units(card, slot))

