"""EX Crystal Guardians (ex14): the cards of this set that the decks of data/decks/ play."""

from __future__ import annotations

from ..registry import attack, cost_modifier, trainer

# ---------------------------------------------------------------- Jirachi ex


@attack("Jirachi ex", "Shield Beam")
def shield_beam(attack_context):
    attack_context.damage(attack_context.defender, 30)
    attack_context.opponent.powers_locked_turn = attack_context.game.turn + 1


@cost_modifier("Star Light")
def star_light(cost, prizes_left, opponent_prizes_left, opponent_pokemon):
    """One Colorless less if the opponent has a Pokémon-ex or a Stage 2 Pokémon in play."""
    if any(pokemon.is_ex or pokemon.stage == 2 for pokemon in opponent_pokemon):
        if "C" in cost:
            cost.remove("C")
    return cost


# ---------------------------------------------------------------- Trainers


@trainer("Windstorm", playable=lambda game, player, card: game.stadium is not None)
def windstorm(game, player, card):
    # Only Stadiums can be in play in this deck, and there is at most one.
    stadium = game.stadium
    game.stadium = None
    game.players[stadium.owner].discard.append(stadium)
    game.log_message(f"  Windstorm discards {stadium.name}")
