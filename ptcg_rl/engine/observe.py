"""What one player is allowed to see. Agents only ever get this view."""

from __future__ import annotations

from collections import Counter

from .rules import NO_ATTACK, NO_RETREAT, PROTECTED
from .state import PlayerState, PokemonSlot


def _pokemon_view(slot: PokemonSlot | None, turn: int) -> dict | None:
    if slot is None:
        return None
    definition = slot.definition
    return {
        "name": definition.name,
        "stack": [card.name for card in slot.stack],
        "hp": definition.hp,
        "damage": slot.damage,
        "attached": [card.name for card in slot.attached],
        "power_used": slot.power_used_turn == turn,
        "no_retreat": slot.has_effect(NO_RETREAT, turn),
        "no_attack": slot.has_effect(NO_ATTACK, turn),
        "energies": [card.name for card in slot.energies],
        "condition": slot.rotation,
        "poisoned": slot.poisoned,
        "burned": slot.burned,
        # Agility: attacks can't affect it during this turn or the next one.
        "protected": slot.effects.get(PROTECTED, -1) >= turn,
        "turn_played": slot.turn_played,  # game turn its Basic was put into play (0 = setup)
        "turn_evolved": slot.turn_evolved,  # -1 if never evolved
    }


def _public_view(game, player: PlayerState) -> dict:
    """What both players see of `player`'s side. The turn flags are those of the player's current or
    most recent turn: during your turn, the opponent's flags tell what they did last turn."""
    return {
        # Deck lists are open (docs/rulings.md): each player knows which deck the other plays.
        "deck": game.decks[player.index].name,
        "active": _pokemon_view(player.active, game.turn),
        "bench": [_pokemon_view(slot, game.turn) for slot in player.bench],
        "discard": [card.name for card in player.discard],
        "supporter_zone": [card.name for card in player.supporter_zone],
        "limbo": [card.name for card in game.limbo if card.owner == player.index],
        "hand_count": len(player.hand),
        "deck_count": len(player.deck),
        "prizes_count": len(player.prizes),
        "energy_attached": player.energy_attached,
        "supporter_played": player.supporter_played,
        "stadium_played": player.stadium_played,
        "retreated": player.retreated,
        "powers_locked": player.powers_locked_turn >= game.turn,  # Shield Beam, now or during their next turn
    }


def _name_counts(cards: list) -> Counter:
    """{card name: count}. A count, never a list: a list in zone order would leak the order of the deck."""
    return Counter([card.name for card in cards])


def observe(game, player: int) -> dict:
    """The game as seen by `player`: their own hand, public information for the opponent, and what each
    player can deduce from the public decklists. "Unseen" cards are those the viewer cannot locate:
    their own deck and prizes; the opponent's deck, prizes and the hand cards they did not show."""
    viewer, opponent = game.players[player], game.players[1 - player]
    mine = _public_view(game, viewer)
    mine.update(
        hand=[card.name for card in viewer.hand],
        deck_top=[card.name for card in viewer.deck_top],
        unseen_cards=_name_counts([*viewer.deck, *viewer.prizes]),
        # Known once the player has looked through their deck; the deck is then unseen_cards - prize_cards.
        prize_cards=_name_counts(viewer.prizes) if viewer.has_searched_deck else None,
    )
    theirs = _public_view(game, opponent)
    theirs.update(
        known_hand=[card.name for card in opponent.hand if card.shown],
        unseen_cards=_name_counts([*(card for card in opponent.hand if not card.shown), *opponent.deck, *opponent.prizes]),
    )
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
        "decision": None if decision is None or decision.player != player else _decision_view(decision, game.turn_ending),
    }


def _decision_view(decision, turn_ending: bool) -> dict:
    """The pending question, without the engine-internal payload of its options.

    Besides the human-readable prompt and labels, the structured fields say what a label would: which
    effect asks (`source`), which Pokémon it is about (`subject`), and per option the attack's name, the
    zone a card comes from when there is a choice of zones, and the number of a count."""
    return {
        "kind": decision.kind,
        **({"turn_ending": turn_ending} if decision.kind == "promote" else {}),
        "prompt": decision.prompt,
        "source": decision.source,
        "subject": decision.subject,
        "options": [_option_view(option) for option in decision.options],
    }


def _option_view(option) -> dict:
    view = {"kind": option.kind, "label": option.label, "card": option.card, "target": option.target}
    if option.kind == "attack":
        view["attack"] = option.value[1].name  # option.card is the card the attack is printed on
    elif option.kind == "count":
        view["count"] = option.value
    elif isinstance(option.value, tuple) and option.value and isinstance(option.value[0], str):
        view["zone"] = option.value[0]  # Holon Transceiver: ("deck" | "discard", name)
    return view
