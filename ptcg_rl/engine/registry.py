"""Card effects register themselves here; the engine looks them up by card name.

Every effect may be a plain function or a generator function. A generator asks
players questions with `yield from game.<helper>(...)` (see the choices section of Game).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

# (pokemon name, attack name) -> fn(attack_context: AttackContext).
# Attacks without an entry just do their printed damage.
ATTACKS: dict[tuple[str, str], Callable] = {}
# pokemon name -> fn(game, player, slot): Poké-Power triggered when put onto the Bench from the hand.
ON_BENCH_FROM_HAND: dict[str, Callable] = {}
# pokemon name -> fn(game, player, slot): Poké-Power triggered when played from the hand to evolve.
ON_EVOLVE_FROM_HAND: dict[str, Callable] = {}


@dataclass(frozen=True)
class TrainerEffect:
    playable: Callable  # fn(game, player, card) -> bool, checked while the card is still in hand
    play: Callable  # fn(game, player, card)


TRAINERS: dict[str, TrainerEffect] = {}


def _always_playable(game, player, card) -> bool:
    return True


def attack(pokemon: str, attack_name: str):
    def register(effect):
        ATTACKS[(pokemon, attack_name)] = effect
        return effect

    return register


def on_bench_from_hand(pokemon: str):
    def register(effect):
        ON_BENCH_FROM_HAND[pokemon] = effect
        return effect

    return register


def on_evolve_from_hand(pokemon: str):
    def register(effect):
        ON_EVOLVE_FROM_HAND[pokemon] = effect
        return effect

    return register


def trainer(name: str, playable: Callable | None = None):
    def register(effect):
        TRAINERS[name] = TrainerEffect(playable or _always_playable, effect)
        return effect

    return register
