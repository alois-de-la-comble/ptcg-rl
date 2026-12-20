"""Card models used by the planner and by the agent answering a live decision.

The engine supplies the trigger (bench or evolve) and the name of the effect asking a
question. Models register once per set in cards/. They only see the public Position.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .attacks import Hit
    from .position import Pokemon, Position, Side

type Score = Callable[[Position], float]
type Cases = list[tuple[float, list[Position]]]
type Attack = tuple[str, str]

TRAINERS: dict[str, Callable[[Position, Side, Score], Cases]] = {}
# Only Trainers without hidden outcomes are candidates during lookahead.
PLANNABLE: dict[str, Callable[[Position, Side], bool]] = {}
SUPPORTER_SEARCH: dict[str, Callable[[Side], bool]] = {}
EVOLUTION_SEARCH: set[str] = set()

POWERS: dict[str, Callable[..., list[Position]]] = {}
ACTIVATED: set[str] = set()
ON_EVOLVED_SLOT: set[str] = set()
SHORTCUTS: set[str] = set()
COUNTS: dict[str, Callable[[Position], int]] = {}
DAMAGE: dict[Attack, Callable[[Pokemon, Side, Pokemon], int]] = {}
ATTACHMENTS: dict[str, Callable[[Position, Side, int], list[Position]]] = {}
# Live follow-up questions, keyed by decision kind and effect source. The two
# scores are the immediate evaluation and the best ending of the current turn.
CHOICES: dict[tuple[str, str], Callable[[Position, dict, dict, Score, Score], list[Position]]] = {}

# Damage and other effects are separate: the attack schedule only reads damage.
HITS: dict[Attack, Callable[[Pokemon, Side, int | None], list[list[Hit]]]] = {}
EFFECTS: dict[Attack, Callable[[Position, Side, Side], None]] = {}
TARGETS: dict[str, Attack] = {}
# Explicit approximations for attacks where only printed damage is modeled.
PRINTED_DAMAGE_ONLY: dict[Attack, str] = {}


def _register(table: dict, key):
    def register(model):
        if key in table:
            raise ValueError(f"duplicate heuristic model for {key!r}")
        table[key] = model
        return model
    return register


def trainer(name: str, *, plan=False, supporter_search=None, evolution_search=False):
    if plan:
        PLANNABLE[name] = (lambda position, side: True) if plan is True else plan
    if supporter_search:
        SUPPORTER_SEARCH[name] = supporter_search
    if evolution_search:
        EVOLUTION_SEARCH.add(name)
    return _register(TRAINERS, name)


def damage(pokemon: str, attack: str):
    return _register(DAMAGE, (pokemon, attack))


def power(name: str, *, activated=False, on_evolved_slot=False):
    if activated:
        ACTIVATED.add(name)
    if on_evolved_slot:
        ON_EVOLVED_SLOT.add(name)
    return _register(POWERS, name)


def attachment(name: str):
    return _register(ATTACHMENTS, name)


def choice(kind: str, source: str):
    return _register(CHOICES, (kind, source))


def hits(pokemon: str, attack: str, *, targeted=False):
    if targeted:
        if attack in TARGETS:
            raise ValueError(f"ambiguous target choice for {attack!r}")
        TARGETS[attack] = (pokemon, attack)
    return _register(HITS, (pokemon, attack))


def effect(pokemon: str, attack: str):
    return _register(EFFECTS, (pokemon, attack))
