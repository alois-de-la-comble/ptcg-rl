"""EX Dragon Frontiers."""

from ...engine.carddb import card_db
from .. import forward, registry
from ..attacks import Hit, damage_to


@registry.hits("Rayquaza ex δ", "Special Circuit", targeted=True)
def special_circuit(attacker, defending, stadium_owner):
    return [
        [Hit(index, damage_to(attacker, target, 50 if target.definition.has_power_or_body else 30))]
        for index, target in enumerate(defending.pokemon)
    ]


@registry.effect("Lickitung δ", "Lap Up")
def lap_up(position, attacking, defending):
    forward.draw_unknown(attacking, 2)


@registry.hits("Lickitung δ", "Delta Mind", targeted=True)
def delta_mind(attacker, defending, stadium_owner):
    # Places counters directly, ignoring Weakness and Resistance.
    return [
        [Hit(index, 0 if target.protected else (30 if target.definition.is_delta else 10))]
        for index, target in enumerate(defending.pokemon)
    ]


def mentor_basics(side):
    return [name for name, count in side.deck_pool.items() if count > 0 and card_db()[name].is_basic_pokemon and card_db()[name].hp <= 100]


@registry.trainer("Holon Mentor", plan=lambda position, side: side.hand_count >= 2)
def mentor(position, side, evaluate):
    basics = mentor_basics(side)
    if side.profile.after_discard_search(position):
        return [(1.0, [forward.discard_then_search(position, side.index, basics, 3, evaluate)])]
    forward.discard_worst(position, side, evaluate)
    return [(1.0, [forward.search_best(position, side.index, basics, 3, evaluate)])]


@registry.choice("discard", "Holon Mentor")
def discard(position, decision, option, evaluate, ending_value):
    outcome = forward.discard_from_hand(position, option["card"])
    side = outcome.me
    if side.profile.after_discard_search(position):
        return [forward.search_best(outcome, side.index, mentor_basics(side), 3, evaluate)]
    return [outcome]
