"""Diamond & Pearl (dp1): the cards of this set that the decks of data/decks/ play."""

from __future__ import annotations

from ..registry import trainer


@trainer("Super Scoop Up")
def super_scoop_up(game, player, card):
    if not game.flip("Super Scoop Up"):
        return
    # The Active can only be returned if a Benched Pokémon can replace it (see docs/rulings.md).
    choices = list(player.bench) + ([player.active] if player.bench else [])
    if not choices:
        return
    returned = yield from game.choose_slot(player.index, choices, "Super Scoop Up: return 1 of your Pokémon to your hand", source="Super Scoop Up")
    was_active = returned is player.active
    game.remove_slot(returned)
    game.add_to_hand(player, returned.all_cards())
    game.log_message(f"  {returned.name} and its attached cards return to P{player.index}'s hand")
    if was_active:
        yield from game.promote_new_active(player)
