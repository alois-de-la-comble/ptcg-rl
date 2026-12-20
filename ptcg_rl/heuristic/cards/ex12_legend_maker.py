"""EX Legend Maker."""

from itertools import combinations

from ...engine.carddb import card_db
from .. import forward, registry
from ..attacks import active_damage


@registry.effect("Mew ex", "Power Move")
def power_move(position, attacking, defending):
    for name in ("Multi Energy", "Psychic Energy", "Darkness Energy", "Lightning Energy"):
        if attacking.deck_pool[name]:
            forward.take_from_deck(attacking, name)
            attacking.active.energies.append(name)
            break


@registry.choice("search", "Power Move")
def find_energy(position, decision, option, evaluate, ending_value):
    outcome = position.copy()
    forward.take_from_deck(outcome.me, option["card"])
    outcome.me.active.energies.append(option["card"])
    return [outcome]


@registry.choice("choose_target", "Power Move")
def switch(position, decision, option, evaluate, ending_value):
    outcome = position.copy()
    forward.promote(outcome.me, forward.index_of(outcome.me, option["target"][1]))
    forward.end_turn(outcome)
    return [outcome]


@registry.trainer("Giant Stump", plan=True)
def giant_stump(position, side, evaluate):
    for each in (side, position.other(side)):  # keep the Pokémon with the most HP left
        while len(each.bench) > position.bench_limit:
            first = 1 if each.active is not None else 0
            weakest = min(range(first, len(each.pokemon)), key=lambda index: each.pokemon[index].hp_left)
            forward.discard_pokemon(each, weakest)
    return [(1.0, [position])]


def charge(position, owner, index, cards):
    outcome = position.copy()
    side = outcome.side(owner)
    for name in cards:
        side.discard.remove(name)
        side.pokemon[index].energies.append(name)
    return outcome


@registry.power("Emerge Charge", on_evolved_slot=True)
def emerge_charge(position, side, index):
    energies = sorted(name for name in side.discard if card_db()[name].is_energy)
    return [
        charge(position, side.index, index, cards)
        for size in (1, 2) for cards in dict.fromkeys(combinations(energies, size))
    ]


@registry.choice("choose_card", "Emerge Charge")
def choose_charge(position, decision, option, evaluate, ending_value):
    index = forward.index_of(position.me, decision["subject"][1])
    return [charge(position, position.viewer, index, [option["card"]])]


@registry.attachment("Rainbow Energy")
def rainbow(position, side, index):
    side.pokemon[index].energies.append("Rainbow Energy")
    side.pokemon[index].damage += 10
    forward.check_knock_outs(position)
    return [position]


def react_count(attacker, target):
    # Spend only as many cards as actually increase damage up to a Knock Out.
    maximum = attacker.energies.count("React Energy")
    for count in range(maximum + 1):
        if target.protected or active_damage(attacker, target, 40 + 30 * count) >= target.hp_left:
            return count
    return maximum


registry.COUNTS["Reactive Blast"] = lambda position: react_count(position.me.active, position.opponent.active)


@registry.damage("Flygon ex", "Reactive Blast")
def reactive_blast(attacker, attacking, target):
    return 40 + 30 * react_count(attacker, target)


@registry.effect("Flygon ex", "Reactive Blast")
def spend_react(position, attacking, defending):
    attacker = attacking.active
    target = defending.active
    for _ in range(react_count(attacker, target)):
        attacker.energies.remove("React Energy")
        attacking.discard.append("React Energy")
