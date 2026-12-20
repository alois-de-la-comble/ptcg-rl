"""EX Deoxys."""

from ..decisions import Option
from ..registry import attack, power


@attack("Slugma", "Collect")
def collect(ctx):
    ctx.game.draw(ctx.player, 1)


@power("Magcargo", usable=lambda game, player, slot: bool(player.deck))
def smooth_over(game, player, slot):
    # Do not log or reveal which card was selected.
    player.has_searched_deck = True
    card = yield from game.choose_card(player.index, player.deck, "Smooth Over: put a card on top", kind="search", source="Smooth Over", private=True)
    player.deck.remove(card)
    game.shuffle(player)
    player.deck.append(card)
    player.deck_top.append(card)


@attack("Magcargo", "Knock Over")
def knock_over(ctx):
    ctx.damage(ctx.defender, 10)
    game = ctx.game
    if game.stadium is not None:
        options = [Option("use", "Discard Stadium"), Option("skip", "Keep Stadium")]
        choice = yield from game.ask(ctx.player.index, "choose_card", options, "Knock Over: discard Stadium?", source="Knock Over")
        if choice.kind == "use":
            game.players[game.stadium.owner].discard.append(game.stadium)
            game.stadium = None
