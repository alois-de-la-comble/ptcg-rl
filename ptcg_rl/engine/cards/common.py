"""Helpers shared by the effects of several sets."""

from __future__ import annotations


def choose_opponent_pokemon(attack_context, attack_name: str):
    """The attacking player chooses 1 of the opponent's Pokémon (Active or Benched) for `attack_name`."""
    prompt = f"{attack_name}: choose 1 of your opponent's Pokémon"
    return attack_context.game.choose_slot(attack_context.player.index, attack_context.opponent.in_play(), prompt, source=attack_name)


def has_another_card(game, player, card) -> bool:
    """Discard-cost Supporters need another card in hand to discard."""
    return len(player.hand) >= 2


def is_holon_supporter(card) -> bool:
    return card.definition.is_supporter and "Holon" in card.name
