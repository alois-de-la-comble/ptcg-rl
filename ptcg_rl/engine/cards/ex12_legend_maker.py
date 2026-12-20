"""EX Legend Maker (ex12): the cards of this set that the decks of data/decks/ play."""

from __future__ import annotations

from ..carddb import ALL_TYPES
from ..energy import COLORLESS
from ..registry import (
    BASIC_STAGE,
    CAN_ATTACH,
    attack,
    attack_sources,
    bench_limit,
    energy_units,
    on_attach_from_hand,
    on_evolve_from_hand,
    trainer,
)

GIANT_STUMP_BENCH = 3

# ---------------------------------------------------------------- Mew ex


@attack("Mew ex", "Power Move")
def power_move(attack_context):
    game, player, attacker = attack_context.game, attack_context.player, attack_context.attacker
    found = yield from game.search_deck(player, lambda card: card.definition.is_energy and (card.name not in CAN_ATTACH or CAN_ATTACH[card.name](attacker)), 1, "Power Move: choose an Energy card to attach", source="Power Move")
    for energy in found:
        attacker.energies.append(energy)
        game.log_message(f"  {energy.name} attached to {attacker.name}")
    if player.bench and attacker is player.active:
        new_active = yield from game.choose_slot(
            player.index, list(player.bench), "Power Move: switch with a Benched Pokémon?", allow_none=True, none_label="Don't switch", source="Power Move"
        )
        if new_active is not None:
            game.switch(player, new_active)


@attack_sources("Versatile")
def versatile(own, in_play):
    """Mew ex can use the attacks of every Pokémon in play, both sides."""
    sources = [own]
    for definition in in_play:
        if definition not in sources:
            sources.append(definition)
    return sources


# ---------------------------------------------------------------- Giant Stump

bench_limit("Giant Stump", GIANT_STUMP_BENCH)


@trainer("Giant Stump")
def giant_stump(game, player, card):
    for each_player in (player, game.opponent(player)):  # the player who played it discards first
        while len(each_player.bench) > GIANT_STUMP_BENCH:
            discarded = yield from game.choose_slot(
                each_player.index, list(each_player.bench), "Giant Stump: discard a Benched Pokémon", kind="discard_bench", source="Giant Stump"
            )
            game.discard_slot(discarded)
            game.log_message(f"  P{each_player.index} discards {discarded.name} (Giant Stump)")


BASIC_STAGE["Flygon ex"] = "Trapinch δ"


@on_evolve_from_hand("Flygon ex")
def emerge_charge(game, player, slot):
    for _ in range(2):
        cards = [c for c in player.discard if c.definition.is_energy]
        if not cards:
            break
        chosen = yield from game.choose_discard(player, cards, "Emerge Charge", optional=True, subject=game.position(slot))
        if chosen is None:
            break
        slot.energies.append(chosen)


@attack("Flygon ex", "Reactive Blast")
def reactive_blast(ctx):
    react = [card for card in ctx.attacker.energies if card.name == "React Energy"]
    count = 0
    if react:
        count = yield from ctx.game.choose_count(ctx.player.index, len(react), "Reactive Blast: discard how many React Energy?", source="Reactive Blast")
        for card in react[:count]:
            ctx.attacker.energies.remove(card)
            ctx.player.discard.append(card)
    ctx.damage(ctx.defender, 40 + 30 * count)


@energy_units("Rainbow Energy")
def rainbow(others):
    return [ALL_TYPES]


@on_attach_from_hand("Rainbow Energy")
def rainbow_counter(game, player, card, slot):
    slot.damage += 10


@energy_units("React Energy")
def react(others):
    return [COLORLESS]
