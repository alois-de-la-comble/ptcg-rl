"""Card behaviours register themselves here; the engine looks them up by card name.

Every hook may be a plain function or a generator function. A generator yields
Decisions (through the Game helpers) whenever the effect needs a player's choice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

# (pokemon name, attack name) -> fn(ctx: AttackCtx). Attacks without an entry just do their printed damage.
ATTACKS: dict[tuple[str, str], Callable] = {}
# pokemon name -> fn(game, player, slot): Poké-Power triggered when put onto the Bench from the hand.
ON_BENCH_FROM_HAND: dict[str, Callable] = {}
# pokemon name -> fn(game, player, slot): Poké-Power triggered when played from the hand to evolve.
ON_EVOLVE_FROM_HAND: dict[str, Callable] = {}


@dataclass(frozen=True)
class TrainerImpl:
    playable: Callable  # fn(game, player, card) -> bool (card is still in hand)
    play: Callable  # fn(game, player, card)


TRAINERS: dict[str, TrainerImpl] = {}


def attack(pokemon: str, name: str):
    def deco(fn):
        ATTACKS[(pokemon, name)] = fn
        return fn

    return deco


def on_bench_from_hand(pokemon: str):
    def deco(fn):
        ON_BENCH_FROM_HAND[pokemon] = fn
        return fn

    return deco


def on_evolve_from_hand(pokemon: str):
    def deco(fn):
        ON_EVOLVE_FROM_HAND[pokemon] = fn
        return fn

    return deco


def trainer(name: str, playable: Callable | None = None):
    def deco(fn):
        TRAINERS[name] = TrainerImpl(playable or (lambda g, p, c: True), fn)
        return fn

    return deco
