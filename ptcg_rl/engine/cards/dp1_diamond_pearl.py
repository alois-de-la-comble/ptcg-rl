"""Diamond & Pearl (dp1): the cards of this set that the decks of data/decks/ play."""

from __future__ import annotations

from ..registry import ATTACHED_TRAINERS, damage_modifier, end_of_turn, trainer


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


ATTACHED_TRAINERS.add("PlusPower")


@trainer("PlusPower")
def pluspower(game, player, card):
    slot = yield from game.choose_slot(player.index, player.in_play(), "PlusPower: attach to a Pokémon", source=card.name)
    game.limbo.remove(card)
    slot.attached.append(card)


@damage_modifier("PlusPower")
def pluspower_damage(attacker):
    return 10


@end_of_turn("PlusPower")
def discard_pluspower(game, slot, card):
    slot.attached.remove(card)
    game.players[slot.owner].discard.append(card)


def _switch(game, player, source):
    if player.bench:
        chosen = yield from game.choose_slot(player.index, player.bench, f"{source}: choose a new Active", source=source)
        game.switch(player, chosen)


@trainer("Switch", playable=lambda game, player, card: bool(player.bench))
def switch(game, player, card):
    yield from _switch(game, player, card.name)


@trainer("Warp Point", playable=lambda game, player, card: bool(player.bench or game.opponent(player).bench))
def warp_point(game, player, card):
    yield from _switch(game, game.opponent(player), card.name)
    yield from _switch(game, player, card.name)
