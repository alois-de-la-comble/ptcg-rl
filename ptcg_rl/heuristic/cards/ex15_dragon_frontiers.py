"""EX Dragon Frontiers."""

from ...engine.carddb import card_db
from .. import forward, registry
from ..attacks import Hit, damage_to
from ..search import discard_search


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


@discard_search(
    "Holon Mentor", 3, plan=lambda position, side: side.hand_count >= 2,
    setting="mentor_discard", preselect_setting="fast_mentor_discard",
)
def mentor_basic(name):
    definition = card_db()[name]
    return definition.is_basic_pokemon and definition.hp <= 100


@registry.power("Invitation", activated=True)
def invitation(position, side):
    outcomes = []
    for name, count in side.deck_pool.items():
        if count and card_db()[name].is_pokemon:
            outcome = position.copy()
            player = outcome.side(side.index)
            forward.take_from_deck(player, name)
            forward.add_to_hand(player, [name])
            outcomes.append(outcome)
    side.deck_top = ()
    return [position, *outcomes]


@registry.damage("Nidoqueen δ", "Vengeance")
def vengeance(attacker, attacking, target):
    return 30 + 10 * min(6, sum(card_db()[name].is_pokemon for name in attacking.discard))


registry.PRINTED_DAMAGE_ONLY["Nidoran ♀ δ", "Tail Whip"] = "Ignore the flip in forecasts. Respect the attack lock once observed."


@registry.trainer("TV Reporter")
def reporter(position, side, evaluate):
    forward.draw_unknown(side, 3)
    if side.unknown_hand_count:
        side.hand_count -= 1  # assume one of the draws is expendable
    else:
        forward.discard_worst(position, side, evaluate)
    return [(1.0, [position])]
