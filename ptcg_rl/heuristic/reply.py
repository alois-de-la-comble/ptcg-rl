"""The opponent's reply (docs/heuristic.md, "The opponent's reply"): their next turn played on the model.

From a position at the start of the opponent's turn, they may attach one energy to the Pokémon that
will attack, may retreat into a Benched Pokémon, then attack with their Active or not. They pick the
reply that does the most prize progress against us (a full Φ for every reply would cost 20 evaluations
per ending), and Φ is evaluated after it. Their hand is hidden: they hold an energy with probability p,
so the value is p × Φ(strongest reply with an energy) + (1 − p) × Φ(strongest reply without).
"""

from __future__ import annotations

from typing import Callable

from ..engine.carddb import card_db
from ..engine.energy import POKEMON_AS_ENERGY, can_pay, energy_units_from_names
from . import forward
from .attacks import attack_cost, available_attacks
from .evaluation import _probability_none, energy_left, prizes_needed
from .position import Pokemon, Position, Side


def _plain_energy(name: str) -> bool:
    return card_db()[name].is_energy and name not in POKEMON_AS_ENERGY


def probability_of_energy(side: Side) -> float:
    """Chance that `side` holds an energy card it can attach."""
    if any(_plain_energy(name) for name in side.known_hand):
        return 1.0
    return 1.0 - _probability_none(side.unseen, _plain_energy, side.unknown_hand_count)


def energy_names(side: Side) -> list[str]:
    """The energy cards `side` may hold: known in hand, or unseen."""
    names = {name for name in side.known_hand if _plain_energy(name)}
    names |= {name for name, count in side.unseen.items() if count > 0 and _plain_energy(name)}
    return sorted(names)


def _payable(pokemon: Pokemon, extra: list[str], attacking: Side, defending: Side, position: Position) -> frozenset[str]:
    units = pokemon.energy_units + energy_units_from_names(extra)
    return frozenset(
        attack.name for source, attack in available_attacks(pokemon, position) if can_pay(units, attack_cost(pokemon, source, attack, attacking, defending))
    )


def _useful_energies(pokemon: Pokemon, attacking: Side, defending: Side, position: Position) -> list[str]:
    """One energy per distinct set of attacks it makes payable, beyond what is payable already."""
    baseline = _payable(pokemon, [], attacking, defending, position)
    chosen: dict[frozenset[str], str] = {}
    for name in energy_names(attacking):
        payable = _payable(pokemon, [name], attacking, defending, position)
        if payable != baseline and payable not in chosen:
            chosen[payable] = name
    return list(chosen.values())


def _attach_unknown(position: Position, side_index: int, name: str, pokemon_index: int) -> Position:
    """Attach `name` from the hand; a card that was unseen is no longer unseen."""
    outcome = position.copy()
    side = outcome.side(side_index)
    if name in side.known_hand:
        side.known_hand.remove(name)
    elif side.unseen[name] > 0:
        side.unseen[name] -= 1
    side.hand_count -= 1
    side.energy_attached = True
    side.pokemon[pokemon_index].energies.append(name)
    return outcome


def _attacker_positions(position: Position) -> list[Position]:
    """The current player with each possible attacker in the Active spot: as is, or after a retreat."""
    side = position.side(position.current)
    active = side.active
    positions = [position]
    if active is None or active.condition in ("asleep", "paralyzed") or len(active.energy_units) < active.definition.retreat:
        return positions
    for index in range(1, len(side.pokemon)):
        positions.extend(forward.retreat(position, index))
    return positions


def replies(position: Position, with_energy: bool) -> list[Position]:
    """The ends of the opponent's turn: each attacker, each useful energy (if `with_energy`), each attack."""
    results = forward.end_turn_now(position)  # no attack
    for start in _attacker_positions(position):
        side = start.side(start.current)
        active = side.active
        if active is None:
            continue
        defending = start.other(side)
        variants = [start]
        if with_energy:
            variants = [_attach_unknown(start, side.index, name, 0) for name in _useful_energies(active, side, defending, start)]
        for variant in variants:
            results.extend(forward.attack_continuations(variant))
    return results


def _strength(outcome: Position) -> tuple:
    """How good a reply is for the opponent: a win first, then the prizes they still need (their
    prize progress included), then the energy they keep."""
    if outcome.phase == "over":
        return (outcome.winner != outcome.viewer, 0.0, 0)
    return (False, -prizes_needed(outcome.opponent, outcome), energy_left(outcome.opponent))


def best_reply(position: Position, with_energy: bool) -> Position | None:
    return max(replies(position, with_energy), key=_strength, default=None)


def reply_value(position: Position, evaluate: Callable[[Position], float]) -> float:
    """Expected Φ (for the viewer) once the opponent has played their strongest reply."""
    if position.phase != "play" or position.current == position.viewer:
        return evaluate(position)
    without = best_reply(position, with_energy=False)
    side = position.side(position.current)
    probability = probability_of_energy(side) if not side.energy_attached else 0.0
    with_energy = best_reply(position, with_energy=True) if probability > 0.0 else None
    if with_energy is None or _strength(with_energy) <= _strength(without):
        return evaluate(without)
    return probability * evaluate(with_energy) + (1 - probability) * evaluate(without)
