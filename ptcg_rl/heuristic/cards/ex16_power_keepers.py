"""EX Power Keepers."""

from .. import forward, planner, registry
from ..attacks import Hit, active_damage, damage_to


@registry.hits("Absol ex", "Psychic Pulse")
def psychic_pulse(attacker, defending, stadium_owner):
    hits = [Hit(0, active_damage(attacker, defending.active, 30))]
    for index, target in enumerate(defending.pokemon[1:], start=1):
        if target.damage > 0:
            hits.append(Hit(index, damage_to(attacker, target, 10)))
    return [hits]


registry.PRINTED_DAMAGE_ONLY["Jolteon ★", "Agility"] = "Ignore the coin flip for protection."


@registry.power("Yellow Ray")
def yellow_ray(position, side):
    outcome = position.copy()
    for each in (outcome.me, outcome.opponent):
        if each.active is not None:
            each.active.damage += 10
    return [outcome]


def destinations(position, defending, source):
    return [
        forward.move_counters(position, defending.index, source, index)
        for index in range(len(defending.pokemon)) if index != source
    ]


@registry.power("Cursed Eyes")
def cursed_eyes(position, side):
    defending = position.other(side)
    outcomes = []
    for index, source in enumerate(defending.pokemon):
        if source.damage > 0:
            outcomes.extend(destinations(position, defending, index))
    return outcomes


@registry.choice("use_power", "Cursed Eyes")
def choose_source(position, decision, option, evaluate, ending_value):
    owner, target = option["target"]
    side = position.side(owner)
    moves = destinations(position, side, forward.index_of(side, target))
    return planner.power_uses_worth_it(position, moves, ending_value) or [position]


@registry.choice("choose_target", "Cursed Eyes")
def choose_destination(position, decision, option, evaluate, ending_value):
    owner, target = option["target"]
    side = position.side(owner)
    source = forward.index_of(side, decision["subject"][1])
    moved = forward.move_counters(position, owner, source, forward.index_of(side, target))
    return planner.power_uses_worth_it(position, [moved], ending_value) or [position]
