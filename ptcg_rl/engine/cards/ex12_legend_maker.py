"""EX Legend Maker (ex12): the cards of this set that the decks of data/decks/ play."""

from __future__ import annotations

from ..registry import attack, attack_sources, bench_limit, trainer

GIANT_STUMP_BENCH = 3

# ---------------------------------------------------------------- Mew ex


@attack("Mew ex", "Power Move")
def power_move(attack_context):
    game, player, attacker = attack_context.game, attack_context.player, attack_context.attacker
    found = yield from game.search_deck(player, lambda card: card.definition.is_energy, 1, "Power Move: choose an Energy card to attach", source="Power Move")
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
