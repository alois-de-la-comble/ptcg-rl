"""EX Unseen Forces."""

from ...engine.carddb import card_db
from .. import forward, registry
from ..attacks import Hit, active_damage, damage_to


@registry.hits("Espeon ex", "Snap Tail", targeted=True)
def snap_tail(attacker, defending, stadium_owner):
    return [[Hit(index, damage_to(attacker, target, 30))] for index, target in enumerate(defending.pokemon)]


@registry.hits("Espeon ex", "Psyloop")
def psyloop(attacker, defending, stadium_owner):
    trainers = len(defending.supporter_zone) + (stadium_owner == defending.index)
    return [[Hit(0, active_damage(attacker, defending.active, 60 + 30 * trainers))]]


@registry.power("Devo Flash")
def devo_flash(position, side):
    defending = position.other(side)
    return [
        forward.devolve(position, defending.index, index)
        for index, pokemon in enumerate(defending.pokemon)
        if not pokemon.is_active and len(pokemon.stack) > 1
    ]


@registry.choice("use_power", "Devo Flash")
def devolve_target(position, decision, option, evaluate, ending_value):
    owner, target = option["target"]
    return [forward.devolve(position, owner, forward.index_of(position.side(owner), target))]


@registry.trainer("Professor Elm's Training Method", plan=True, evolution_search=True)
def elm(position, side, evaluate):
    wanted = [name for name, count in side.deck_pool.items() if count and card_db()[name].is_evolution]
    return [(1.0, [forward.search_best(position, side.index, wanted, 1, evaluate)])]


@registry.trainer("Mary's Request")
def mary(position, side, evaluate):
    stage_two = any(pokemon.definition.stage == 2 for pokemon in side.pokemon)
    forward.draw_unknown(side, 1 if stage_two else 3)
    return [(1.0, [position])]
