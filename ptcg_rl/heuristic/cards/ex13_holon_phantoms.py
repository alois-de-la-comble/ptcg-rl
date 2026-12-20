"""EX Holon Phantoms."""

from ...engine.carddb import card_db
from .. import forward, registry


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
