"""EX Emerald (ex9): the cards of this set that the decks of data/decks/ play."""

from __future__ import annotations

from ..registry import damage_modifier, energy_units, trainer

DARK = [frozenset({"D"})]
DARKNESS_ENERGY_BONUS = 10  # per Darkness Energy card on a Darkness attacker, to the Active, before Weakness and Resistance

# ---------------------------------------------------------------- Trainers


@trainer("Scott")
def scott(game, player, card):
    found = yield from game.search_deck(
        player,
        lambda candidate: candidate.definition.is_supporter or candidate.definition.is_stadium,
        3,
        "Scott: choose a Supporter or Stadium card",
        source="Scott",
    )
    game.add_to_hand(player, found)


# ---------------------------------------------------------------- Energy


@energy_units("Darkness Energy")
def darkness_energy(others):
    return DARK


@damage_modifier("Darkness Energy")
def darkness_energy_bonus(attacker):
    """Compendium: only if the attack does damage at all (the caller checks); only for a Darkness Pokémon or
    one with "Dark" in its name; each Darkness Energy card counts."""
    if attacker.type != "D" and "Dark" not in attacker.name:
        return 0
    return DARKNESS_ENERGY_BONUS
