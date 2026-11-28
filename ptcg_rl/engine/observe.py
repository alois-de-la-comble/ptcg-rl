"""What one player is allowed to see. Agents only ever get this view."""

from __future__ import annotations

from .state import PlayerState, PokemonSlot


def _pokemon_view(slot: PokemonSlot | None) -> dict | None:
    if slot is None:
        return None
    definition = slot.definition
    return {
        "name": definition.name,
        "stack": [card.name for card in slot.stack],
        "hp": definition.hp,
        "damage": slot.damage,
        "energies": [card.name for card in slot.energies],
        "condition": slot.rotation,
        "poisoned": slot.poisoned,
        "burned": slot.burned,
        "protected": slot.protected_turn >= 0,
    }


def _public_view(player: PlayerState) -> dict:
    """What both players see of `player`'s side."""
    return {
        "active": _pokemon_view(player.active),
        "bench": [_pokemon_view(slot) for slot in player.bench],
        "discard": [card.name for card in player.discard],
        "supporter_zone": [card.name for card in player.supporter_zone],
        "hand_count": len(player.hand),
        "deck_count": len(player.deck),
        "prizes_count": len(player.prizes),
    }


def observe(game, player: int) -> dict:
    """The game as seen by `player`: their own hand and flags, public information for the opponent."""
    viewer, opponent = game.players[player], game.players[1 - player]
    mine = _public_view(viewer)
    mine.update(
        hand=[card.name for card in viewer.hand],
        energy_attached=viewer.energy_attached,
        supporter_played=viewer.supporter_played,
        stadium_played=viewer.stadium_played,
        retreated=viewer.retreated,
    )
    theirs = _public_view(opponent)
    if game.phase == "setup":  # Pokémon are placed face down during setup
        theirs["active"] = None
        theirs["bench"] = []
    decision = game.pending
    return {
        "player": player,
        "phase": game.phase,
        "turn": game.turn,
        "current": game.current,
        "first_player": game.first_player,
        "winner": game.winner,
        "stadium": None if game.stadium is None else {"name": game.stadium.name, "owner": game.stadium.owner},
        "bench_limit": game.bench_limit(),
        "me": mine,
        "opponent": theirs,
        "decision": None if decision is None or decision.player != player else _decision_view(decision),
    }


def _decision_view(decision) -> dict:
    """The pending question, without the engine-internal payload of its options."""
    return {
        "kind": decision.kind,
        "prompt": decision.prompt,
        "options": [
            {"kind": option.kind, "label": option.label, "card": option.card, "target": option.target}
            for option in decision.options
        ],
    }
