"""Turn plan (docs/heuristic.md, section 3): what the rest of the turn can reach.

A position in the middle of our turn is worth the best end of turn reachable from it: end the turn
or attack now, or first play more cards. The search takes, up to `depth` times, the action whose
best ending is the highest, and keeps the best ending met on the way. Each decision of the agent
runs it again, so the plan is revised after every card.

Only actions without hidden outcomes are planned ahead: benching, evolving, attaching, retreating,
and the Trainers that search the deck or change the Stadium. Draw Supporters and Super Scoop Up
(a coin flip) are played as the first action of a plan only: once their result is known, the next
decision plans again (the owner's rule: draw first to resolve the uncertainty).
"""

from __future__ import annotations

from typing import Callable

from ..engine.carddb import card_db
from ..engine.energy import POKEMON_AS_ENERGY
from . import forward
from .position import FIRST_TURNS, Position, is_attachable_energy

SEARCH_TRAINERS = {"Professor Elm's Training Method", "Holon Mentor", "Scott", "Holon Transceiver", "Windstorm", "Giant Stump"}


def _board_position(side, index: int) -> int:
    """Engine position (0 = Active, i+1 = Bench i) of `side.pokemon[index]`."""
    return index if side.active is not None else index + 1


def planned_actions(position: Position, evaluate: Callable[[Position], float]) -> list[list[Position]]:
    """The current player's legal actions without hidden outcomes, each as its alternative results."""
    side = position.side(position.current)
    turn = position.turn
    actions: list[list[Position]] = []
    names = dict.fromkeys(side.known_hand)
    for name in names:
        definition = card_db()[name]
        if definition.is_basic_pokemon and len(side.bench) < forward.bench_limit(position):
            actions.append(forward.play_basic(position, name))
        if definition.is_evolution and turn > FIRST_TURNS:
            for index, pokemon in enumerate(side.pokemon):
                if pokemon.name == definition.evolves_from and pokemon.turn_played < turn and pokemon.turn_evolved < turn:
                    actions.append(forward.evolve(position, name, _board_position(side, index)))
        if is_attachable_energy(name) and not side.energy_attached:
            for index, pokemon in enumerate(side.pokemon):
                if name == "Holon's Castform" and not pokemon.energies:
                    continue
                actions.append(forward.attach(position, name, _board_position(side, index)))
        if name in SEARCH_TRAINERS and _can_play_trainer(position, side, name):
            for probability, alternatives in forward.play_trainer(position, name, evaluate):
                actions.append(alternatives)
    active = side.active
    if (
        active is not None
        and side.bench
        and not side.retreated
        and active.condition not in ("asleep", "paralyzed")
        and len(active.energy_units) >= active.definition.retreat
    ):
        for index in range(1, len(side.pokemon)):
            actions.append(forward.retreat(position, index))
    return actions


def _can_play_trainer(position: Position, side, name: str) -> bool:
    definition = card_db()[name]
    if position.turn <= 1:
        return False
    if definition.is_supporter and side.supporter_played:
        return False
    if definition.is_stadium and (side.stadium_played or position.stadium == name):
        return False
    if name == "Holon Mentor" and side.hand_count < 2:
        return False
    if name == "Windstorm" and position.stadium is None:
        return False
    return name not in POKEMON_AS_ENERGY


def plan_value(position: Position, depth: int, ending_value: Callable[[Position], float], evaluate: Callable[[Position], float]) -> float:
    """Best end-of-turn value reachable from `position` with up to `depth` more planned actions."""
    return best_plan(position, depth, ending_value, evaluate)[0]


def best_plan(position: Position, depth: int, ending_value: Callable[[Position], float], evaluate: Callable[[Position], float]) -> tuple[float, Position]:
    """(best end-of-turn value, the position on the plan's path from which it is reached)."""
    best, best_position = ending_value(position), position
    current = position
    for _ in range(depth):
        if current.phase != "play" or current.current != current.viewer:
            break
        best_next, best_next_value = None, float("-inf")
        for alternatives in planned_actions(current, evaluate):
            for outcome in alternatives:
                value = ending_value(outcome)
                if value > best_next_value:
                    best_next, best_next_value = outcome, value
        if best_next is None:
            break
        if best_next_value > best:
            best, best_position = best_next_value, best_next
        current = best_next
    return best, best_position
