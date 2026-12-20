"""EX Dragon Frontiers (ex15): the cards of this set that the decks of data/decks/ play."""

from __future__ import annotations

from ..registry import attack, cost_modifier, trainer
from .common import choose_opponent_pokemon, has_another_card

# ---------------------------------------------------------------- Pokémon


@attack("Rayquaza ex δ", "Special Circuit")
def special_circuit(attack_context):
    target = yield from choose_opponent_pokemon(attack_context, "Special Circuit")
    attack_context.damage(target, 50 if target.definition.has_power_or_body else 30)


@cost_modifier("Rage Aura")
def rage_aura(cost, prizes_left, opponent_prizes_left, opponent_pokemon):
    """No Colorless Energy in its attack costs while its owner has more prizes left than the opponent."""
    if prizes_left > opponent_prizes_left:
        return [energy_type for energy_type in cost if energy_type != "C"]
    return cost


@attack("Lickitung δ", "Lap Up")
def lap_up(attack_context):
    attack_context.game.draw(attack_context.player, 2)


@attack("Lickitung δ", "Delta Mind")
def delta_mind(attack_context):
    target = yield from choose_opponent_pokemon(attack_context, "Delta Mind")
    attack_context.place_counters(target, 3 if target.definition.is_delta else 1)


# ---------------------------------------------------------------- Trainers


@trainer("Holon Mentor", playable=has_another_card)
def holon_mentor(game, player, card):
    yield from game.discard_from_hand(player, "Holon Mentor: discard a card", source="Holon Mentor")
    found = yield from game.search_deck(
        player,
        lambda candidate: candidate.definition.is_basic_pokemon and candidate.definition.hp <= 100,
        3,
        "Holon Mentor: choose a Basic Pokémon (100 HP or less)",
        source="Holon Mentor",
    )
    game.add_to_hand(player, found)
