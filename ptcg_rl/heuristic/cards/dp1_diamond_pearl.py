"""Diamond & Pearl."""

from .. import forward, registry
from ..forward import add_to_hand, promote_strongest, remove_pokemon
from ..position import Position


@registry.trainer("Super Scoop Up")
def super_scoop_up(position, side, evaluate):
    return [(0.5, [position]), (0.5, scoop_up_outcomes(position, side.index) or [position])]


@registry.choice("choose_target", "Super Scoop Up")
def choose_target(position, decision, option, evaluate, ending_value):
    owner, target = option["target"]
    return [scoop_up(position, owner, forward.index_of(position.side(owner), target))]


def scoop_up_outcomes(position: Position, side_index: int) -> list[Position]:
    """Super Scoop Up's heads: each of the player's Pokémon it can return to the hand."""
    side = position.side(side_index)
    outcomes = []
    for index, pokemon in enumerate(side.pokemon):
        if pokemon.is_active and len(side.pokemon) < 2:
            continue  # the Active only goes back if a Benched Pokémon replaces it
        outcomes.append(scoop_up(position, side_index, index))
    return outcomes


def scoop_up(position: Position, side_index: int, index: int) -> Position:
    outcome = position.copy()
    side = outcome.side(side_index)
    pokemon = remove_pokemon(side, index)
    add_to_hand(side, [*pokemon.stack, *pokemon.energies, *pokemon.attached])
    promote_strongest(side)
    return outcome


def attach_pluspower(position, owner, index):
    outcome = position.copy()
    outcome.side(owner).pokemon[index].attached += ("PlusPower",)
    return outcome


@registry.trainer("PlusPower", plan=True)
def pluspower(position, side, evaluate):
    side.discard.pop()  # attached instead of going straight to the discard
    return [(1.0, [attach_pluspower(position, side.index, i) for i in range(len(side.pokemon))])]


@registry.choice("choose_target", "PlusPower")
def pluspower_target(position, decision, option, evaluate, ending_value):
    return [attach_pluspower(position, position.viewer, forward.index_of(position.me, option["target"][1]))]


def switched(position, owner, index):
    outcome = position.copy()
    forward.promote(outcome.side(owner), index)
    return outcome


@registry.trainer("Switch", plan=lambda position, side: bool(side.bench))
def switch(position, side, evaluate):
    return [(1.0, [switched(position, side.index, i) for i in range(1, len(side.pokemon))] or [position])]


@registry.trainer("Warp Point", plan=lambda position, side: bool(side.bench or position.other(side).bench))
def warp_point(position, side, evaluate):
    opponent = position.other(side)
    if opponent.bench:
        # The opponent chooses first. Approximate their choice by remaining HP.
        forward.promote(opponent, max(range(1, len(opponent.pokemon)), key=lambda i: opponent.pokemon[i].hp_left))
    return switch(position, side, evaluate)


@registry.choice("choose_target", "Switch")
@registry.choice("choose_target", "Warp Point")
def switch_target(position, decision, option, evaluate, ending_value):
    return [switched(position, position.viewer, forward.index_of(position.me, option["target"][1]))]
