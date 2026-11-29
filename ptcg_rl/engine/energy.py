"""What attached energy provides, and whether it pays a cost.

An energy unit is the set of type codes it can pay for; a basic Lightning Energy is
one unit {"L"}, Holon's Castform is two units that can each pay any type.
"""

from __future__ import annotations

from .carddb import ALL_TYPES, CardDef, card_db
from .state import Card, PokemonSlot

COLORLESS = frozenset({"C"})

# Pokémon cards that can be attached as Special Energy.
POKEMON_AS_ENERGY = {"Holon's Castform", "Holon's Voltorb"}
# Special Energy cards that provide one unit of their type, like a basic Energy (their other effects are elsewhere).
TYPED_SPECIAL_ENERGY = {"Darkness Energy"}
DARKNESS_ENERGY_BONUS = 10  # per Darkness Energy card on a Darkness attacker, to the Active, before Weakness and Resistance


def can_attach_as_energy(card_def: CardDef) -> bool:
    return card_def.is_energy or card_def.name in POKEMON_AS_ENERGY


def is_special_energy(card: Card) -> bool:
    card_def = card.definition
    return (card_def.is_energy and not card_def.is_basic_energy) or card_def.name in POKEMON_AS_ENERGY


def card_energy_units(card: Card, slot: PokemonSlot) -> list[frozenset[str]]:
    """Energy units provided by one card attached to `slot`."""
    card_def = card.definition
    if card_def.is_basic_energy or card_def.name in TYPED_SPECIAL_ENERGY:
        return [frozenset({card_def.provides})]
    if card_def.name == "Multi Energy":
        # Provides Colorless if the Pokémon has any *other* Special Energy (two Multi cancel each other).
        if any(is_special_energy(other) for other in slot.energies if other is not card):
            return [COLORLESS]
        return [ALL_TYPES]
    if card_def.name == "Holon's Castform":
        return [ALL_TYPES, ALL_TYPES]
    if card_def.name == "Holon's Voltorb":
        return [COLORLESS]
    raise ValueError(f"{card_def.name} is not an energy")


def slot_energy_units(slot: PokemonSlot) -> list[frozenset[str]]:
    """Energy units provided by every card attached to `slot`."""
    return [unit for energy in slot.energies for unit in card_energy_units(energy, slot)]


def energy_units_from_names(energy_names: list[str]) -> list[frozenset[str]]:
    """`slot_energy_units` for a Pokémon described by the names of its attached cards (an observation)."""
    definitions = card_db()
    special_count = sum(
        1 for name in energy_names if name in POKEMON_AS_ENERGY or not definitions[name].is_basic_energy
    )
    units: list[frozenset[str]] = []
    for name in energy_names:
        card_def = definitions[name]
        if card_def.is_basic_energy or name in TYPED_SPECIAL_ENERGY:
            units.append(frozenset({card_def.provides}))
        elif name == "Multi Energy":
            units.append(COLORLESS if special_count > 1 else ALL_TYPES)
        elif name == "Holon's Castform":
            units.extend((ALL_TYPES, ALL_TYPES))
        elif name == "Holon's Voltorb":
            units.append(COLORLESS)
        else:
            raise ValueError(f"{name} is not an energy")
    return units


def darkness_energy_bonus(attacker_definition: CardDef, energy_names) -> int:
    """Extra damage the attack does to the Active Pokémon (compendium: only if it does damage at all;
    only for a Darkness Pokémon or one with "Dark" in its name; each Darkness Energy card counts)."""
    if attacker_definition.type != "D" and "Dark" not in attacker_definition.name:
        return 0
    return DARKNESS_ENERGY_BONUS * sum(1 for name in energy_names if name == "Darkness Energy")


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
