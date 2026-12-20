"""EX Power Keepers (ex16): the cards of this set that the decks of data/decks/ play."""

from __future__ import annotations

from ..carddb import ALL_TYPES
from ..energy import COLORLESS, is_special_energy_name
from ..registry import attack, energy_units, on_bench_from_hand
from ..rules import PROTECTED

# ---------------------------------------------------------------- Pokémon


@attack("Absol ex", "Psychic Pulse")
def psychic_pulse(attack_context):
    attack_context.damage(attack_context.defender, 30)
    for benched in list(attack_context.opponent.bench):
        if benched.damage > 0:
            attack_context.damage(benched, 10)


@attack("Jolteon ★", "Agility")
def agility(attack_context):
    attack_context.damage(attack_context.defender, 40)
    if attack_context.game.flip("Agility"):
        attack_context.game.until_next_turn(attack_context.attacker, PROTECTED)


@on_bench_from_hand("Absol ex")
def cursed_eyes(game, player, slot):
    opponent = game.opponent(player)
    damaged = [pokemon for pokemon in opponent.in_play() if pokemon.damage > 0]
    if not damaged or len(opponent.in_play()) < 2:
        return
    source = yield from game.choose_slot(
        player.index, damaged, "Cursed Eyes: move damage counters from", allow_none=True, none_label="Don't use Cursed Eyes", kind="use_power", source="Cursed Eyes"
    )
    if source is None:
        return
    destination = yield from game.choose_slot(
        player.index, [pokemon for pokemon in opponent.in_play() if pokemon is not source],
        "Cursed Eyes: move them to",
        source="Cursed Eyes",
        subject=game.position(source),
    )
    moved = min(3, source.counters)  # fewer than 3 counters: move all of them (compendium, Feb 2007)
    source.damage -= 10 * moved
    destination.damage += 10 * moved
    game.log_message(f"  Cursed Eyes moves {moved} counter(s) from {source.name} to {destination.name}")


@on_bench_from_hand("Jolteon ★")
def yellow_ray(game, player, slot):
    if not (yield from game.ask_use_power(player.index, "Yellow Ray", slot)):
        return
    for each_player in game.players:
        if each_player.active is not None:
            each_player.active.damage += 10
    game.log_message("  Yellow Ray: 1 damage counter on each Active Pokémon")


# ---------------------------------------------------------------- Energy


@energy_units("Multi Energy")
def multi_energy(others):
    """Every type, but only Colorless if the Pokémon has any *other* Special Energy (two Multi cancel each other)."""
    if any(is_special_energy_name(other) for other in others):
        return [COLORLESS]
    return [ALL_TYPES]
