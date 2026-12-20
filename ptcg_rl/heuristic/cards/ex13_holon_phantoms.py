"""EX Holon Phantoms."""

from ...engine.carddb import card_db
from ...engine.cards.ex13_holon_phantoms import candy_matches
from .. import forward, registry
from ..attacks import Hit, active_damage


@registry.effect("Holon's Castform", "Delta Draw")
def delta_draw(position, attacking, defending):
    delta_count = sum(pokemon.definition.is_delta for pokemon in attacking.pokemon)
    forward.draw_unknown(attacking, min(delta_count, attacking.deck_count - forward.KEEP_IN_DECK))


@registry.attachment("Holon's Castform")
def attach(position, side, index):
    return [exchange(position, side.index, index, card) for card in dict.fromkeys(side.pokemon[index].energies)]


def exchange(position, owner, index, returned):
    outcome = position.copy()
    side = outcome.side(owner)
    energies = side.pokemon[index].energies
    energies.remove(returned)
    energies.append("Holon's Castform")
    forward.add_to_hand(side, [returned])
    return outcome


@registry.choice("choose_card", "Holon's Castform")
def choose_energy(position, decision, option, evaluate, ending_value):
    # Preserve the original heuristic's first matching holder when several have this energy.
    card = option["card"]
    for index, pokemon in enumerate(position.me.pokemon):
        if card in pokemon.energies:
            return [exchange(position, position.me.index, index, card)]
    return []


def is_delta(name):
    return name is not None and card_db()[name].is_pokemon and card_db()[name].is_delta


@registry.trainer("Holon Adventurer")
def adventurer(position, side, evaluate):
    discarded = forward.discard_worst(position, side, evaluate)
    forward.draw_unknown(position.side(side.index), 4 if is_delta(discarded) else 3)
    return [(1.0, [position])]


@registry.choice("discard", "Holon Adventurer")
def discard(position, decision, option, evaluate, ending_value):
    outcome = forward.discard_from_hand(position, option["card"])
    if is_delta(option["card"]):
        forward.draw_unknown(outcome.me, 1)
    return [outcome]


@registry.effect("Trapinch δ", "Big Bite")
def big_bite(position, attacking, defending):
    if not defending.active.protected:
        defending.active.no_retreat = True


@registry.hits("Vibrava δ", "Knock Away")
def knock_away(attacker, defending, stadium_owner):
    return [[Hit(0, active_damage(attacker, defending.active, 25))]]  # expected coin bonus


registry.SHORTCUTS.add("Rare Candy")


def candy_targets(side):
    for index, pokemon in enumerate(side.pokemon):
        for name in dict.fromkeys(side.known_hand):
            if candy_matches(pokemon.definition, card_db()[name]):
                yield forward.board_position_of(side, index), name


def candy_outcomes(position, side, target=None):
    return [result for slot, name in candy_targets(side) if target is None or slot == target
            for result in forward.evolve(position, name, slot)]


@registry.trainer("Rare Candy", plan=lambda position, side: any(candy_targets(side)))
def rare_candy(position, side, evaluate):
    return [(1.0, candy_outcomes(position, side))]


@registry.choice("choose_target", "Rare Candy")
def choose_basic(position, decision, option, evaluate, ending_value):
    return candy_outcomes(position, position.me, option["target"][1])


@registry.choice("choose_card", "Rare Candy")
def choose_evolution(position, decision, option, evaluate, ending_value):
    return forward.evolve(position, option["card"], decision["subject"][1])
