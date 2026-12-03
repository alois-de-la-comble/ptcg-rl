"""Turn plan (docs/heuristic.md, section 3): what the rest of the turn can reach.

A position in the middle of our turn is worth the best end of turn reachable from it: end the turn
or attack now, or first play more cards. The search takes, up to `depth` times, the action whose
best ending is the highest, and keeps the best ending met on the way. Each decision of the agent
runs it again, so the plan is revised after every card.

Only actions without hidden outcomes are planned ahead: benching, evolving, attaching, retreating,
and the Trainers that search the deck or change the Stadium. Draw Supporters and Super Scoop Up
(a coin flip) are played as the first action of a plan only: once their result is known, the next
decision plans again (the owner's rule: draw first to resolve the uncertainty).

With the setting `power_progress=attacks`, benching Absol ex or Jolteon ★ only counts its
Poké-Power when that use is worth the power (`power_uses_worth_it`), in the plan as in the
agent's own decisions.
"""

from __future__ import annotations

from typing import Callable

from ..engine.carddb import card_db
from ..engine.energy import POKEMON_AS_ENERGY
from . import forward
from .position import FIRST_TURNS, Position, is_attachable_energy

SEARCH_TRAINERS = {"Professor Elm's Training Method", "Holon Mentor", "Scott", "Holon Transceiver", "Windstorm", "Giant Stump"}
STRICTLY_BETTER = 1e-9


def _board_position(side, index: int) -> int:
    """Engine position (0 = Active, i+1 = Bench i) of `side.pokemon[index]`."""
    return index if side.active is not None else index + 1


def planned_actions(position: Position, evaluate: Callable[[Position], float], ending_value: Callable[[Position], float]) -> list[list[Position]]:
    """The current player's legal actions without hidden outcomes, each as its alternative results."""
    side = position.side(position.current)
    turn = position.turn
    actions: list[list[Position]] = []
    names = set(side.known_hand)
    for name in names:
        definition = card_db()[name]
        if definition.is_basic_pokemon and len(side.bench) < forward.bench_limit(position):
            actions.append(play_basic(position, name, ending_value))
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
        for alternatives in planned_actions(current, evaluate, ending_value):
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


# ---------------------------------------------------------------- the owner's rule on Cursed Eyes and Yellow Ray


def play_basic(position: Position, name: str, ending_value: Callable[[Position], float]) -> list[Position]:
    """`forward.play_basic` (benched without its power, then each use of the power), keeping only
    the uses of the power worth it (`power_uses_worth_it`)."""
    benched_without_power, *benched_with_power = forward.play_basic(position, name)
    return [benched_without_power, *power_uses_worth_it(benched_without_power, benched_with_power, ending_value)]


def power_uses_worth_it(without_power: Position, with_power: list[Position], ending_value: Callable[[Position], float]) -> list[Position]:
    """The uses of Cursed Eyes or Yellow Ray in `with_power` that are worth the power, compared
    with `without_power`, under the setting `power_progress=attacks`; all of them otherwise.

    The owner's view: these damage counters count only if they save an attack. Moving 1 or 2
    counters, or putting 10 on each Active, without bringing a Knock Out closer wastes the power
    (Absol ex or Jolteon ★ only uses it again after going back to the hand, with Super Scoop Up).
    So a use is kept when it improves the end-of-turn value computed with progress=attacks, where
    damage counts only by the attacks it saves before the Knock Out. Everything else, attacks
    included, keeps counting every damage counter.

    One exception, the owner's too: counters taken off a Pokémon that the turn Knocks Out anyway
    cost nothing, and moving them elsewhere is brilliant. Such a use is kept and judged as usual."""
    if without_power.settings.get("power_progress", "attacks") != "attacks" or not with_power:
        return with_power
    value_without = ending_value(with_attack_progress(without_power))
    return [
        outcome
        for outcome in with_power
        if ending_value(with_attack_progress(outcome)) > value_without + STRICTLY_BETTER
        or counters_taken_are_free(without_power, outcome, ending_value)
    ]


def with_attack_progress(position: Position) -> Position:
    """A copy of `position` that is evaluated with progress=attacks."""
    copy = position.copy()
    copy.settings = {**position.settings, "progress": "attacks"}
    return copy


def counters_taken_are_free(without_power: Position, with_power: Position, ending_value: Callable[[Position], float]) -> bool:
    """Whether the counters the power took off the opponent's Pokémon were worth nothing, as when
    our attack Knocks that Pokémon Out this turn anyway: taking them off alone, without putting
    them anywhere, leaves our attack this turn as many prizes to take and doesn't lower the usual
    end-of-turn value."""
    before, after = without_power.opponent.pokemon, with_power.opponent.pokemon
    if len(before) != len(after):
        return False  # the power itself Knocked a Pokémon Out: the progress=attacks test judges it
    taken_off = [index for index, (pokemon, moved) in enumerate(zip(before, after)) if moved.damage < pokemon.damage]
    if not taken_off:
        return False  # Yellow Ray, or a power that takes nothing off
    only_taken_off = without_power.copy()
    for index in taken_off:
        only_taken_off.opponent.pokemon[index].damage = after[index].damage
    return (
        most_prizes_this_turn(only_taken_off) >= most_prizes_this_turn(without_power)
        and ending_value(only_taken_off) >= ending_value(without_power) - STRICTLY_BETTER
    )


def most_prizes_this_turn(position: Position) -> int:
    """The most prizes an attack of the current player can take now."""
    attacking = position.side(position.current)
    return max((attacking.prizes_left - ending.side(attacking.index).prizes_left for ending in forward.attack_continuations(position)), default=0)
