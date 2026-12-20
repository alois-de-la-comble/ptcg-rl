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
    add_to_hand(side, pokemon.stack + pokemon.energies)
    promote_strongest(side)
    return outcome
