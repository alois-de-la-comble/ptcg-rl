"""Card effects register themselves here; the engine looks them up by card name.

The engine's core (game.py, energy.py) names no card: every rule a card adds is one of the hooks
below, registered by the card's file in cards/ (one file per set).

Effects that run during the game (attacks, Poké-Powers, Trainers, attaching) may be plain functions
or generator functions. A generator asks players questions with `yield from game.<helper>(...)` (see
the choices section of Game). The rules that the heuristic also computes (costs, attack sources, energy
units, damage bonuses, bench limits) are pure functions of small inputs, so the heuristic calls the same
functions instead of keeping a copy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

# ---------------------------------------------------------------- attacks

# (pokemon name, attack name) -> fn(attack_context: AttackContext).
# Attacks without an entry just do their printed damage.
ATTACKS: dict[tuple[str, str], Callable] = {}

# ---------------------------------------------------------------- Poké-Powers

# pokemon name -> fn(game, player, slot): Poké-Power triggered when put onto the Bench from the hand.
ON_BENCH_FROM_HAND: dict[str, Callable] = {}
# pokemon name -> fn(game, player, slot): Poké-Power triggered when played from the hand to evolve.
ON_EVOLVE_FROM_HAND: dict[str, Callable] = {}


@dataclass(frozen=True)
class PowerEffect:
    """An activated Poké-Power: a main-phase option `use_power`, once per turn per Pokémon."""

    usable: Callable  # fn(game, player, slot) -> bool: the card's own condition (the general rules are the engine's)
    use: Callable  # fn(game, player, slot)


# pokemon name -> its activated Poké-Power.
POWERS: dict[str, PowerEffect] = {}

# ---------------------------------------------------------------- Poké-Bodies

# Poké-Body name -> fn(cost, prizes_left, opponent_prizes_left, opponent_pokemon) -> cost.
# `cost` is a fresh list of type codes the function may change; `opponent_pokemon` iterates the CardDefs of
# the opponent's Pokémon in play. Only applies to the Pokémon's own attacks, not to copied ones.
COST_MODIFIERS: dict[str, Callable] = {}
# Poké-Body name -> fn(own: CardDef, in_play: Iterable[CardDef]) -> list[CardDef]: the cards whose attacks
# the Pokémon may use (its own first). `in_play` iterates every Pokémon in play, both sides.
ATTACK_SOURCES: dict[str, Callable] = {}

# ---------------------------------------------------------------- Stadiums

# Stadium name -> the number of Pokémon each player may have on their Bench while it is in play.
BENCH_LIMITS: dict[str, int] = {}

# ---------------------------------------------------------------- Energy and cards attached to a Pokémon

# card name -> fn(others: list[str]) -> list of energy units, for every card that is not a basic Energy but
# can be attached as one (Special Energy, Pokémon played as Energy). `others`: the names of the other cards
# attached to the same Pokémon. An energy unit is the frozenset of type codes it can pay for.
ENERGY_UNITS: dict[str, Callable] = {}
# Pokémon cards that can be attached as Energy (they also have an ENERGY_UNITS entry). The same set object
# for the whole run: modules that import it see the cards registered later.
POKEMON_AS_ENERGY: set[str] = set()
# card name -> fn(slot) -> bool: whether it may be attached to this Pokémon from the hand.
CAN_ATTACH: dict[str, Callable] = {}
# card name -> fn(game, player, card, slot): when attached from the hand, before it is attached (the card
# is in limbo meanwhile).
ON_ATTACH_FROM_HAND: dict[str, Callable] = {}
# attached card name -> fn(game, slot, card): at the end of every turn, for each Pokémon in play (the
# current player's first), before the Supporter is discarded and before Pokémon Checkup.
ATTACHED_TRAINERS: set[str] = set()
BLOCKS_RETREAT: set[str] = set()
# Stage 2 -> Basic, including lines whose middle stage is absent from the pool.
BASIC_STAGE: dict[str, str] = {}
END_OF_TURN: dict[str, Callable] = {}
# attached card name -> fn(attacker: CardDef) -> int: extra damage the attacker's attacks do to the
# Defending Pokémon, before Weakness and Resistance, for each such card attached (only if the attack does
# damage at all).
DAMAGE_MODIFIERS: dict[str, Callable] = {}

# ---------------------------------------------------------------- Trainers


@dataclass(frozen=True)
class TrainerEffect:
    playable: Callable  # fn(game, player, card) -> bool, checked while the card is still in hand
    play: Callable  # fn(game, player, card)


TRAINERS: dict[str, TrainerEffect] = {}

# The hooks that handle a Poké-Power (keyed by Pokémon name) and a Poké-Body (keyed by Body name).
POWER_HOOKS = (ON_BENCH_FROM_HAND, ON_EVOLVE_FROM_HAND, POWERS)
BODY_HOOKS = (COST_MODIFIERS, ATTACK_SOURCES)


def _always(*args) -> bool:
    return True


def _register(table: dict, key):
    def register(effect):
        if key in table:
            raise ValueError(f"{key!r} is registered twice")
        table[key] = effect
        return effect

    return register


def attack(pokemon: str, attack_name: str):
    return _register(ATTACKS, (pokemon, attack_name))


def on_bench_from_hand(pokemon: str):
    return _register(ON_BENCH_FROM_HAND, pokemon)


def on_evolve_from_hand(pokemon: str):
    return _register(ON_EVOLVE_FROM_HAND, pokemon)


def power(pokemon: str, usable: Callable | None = None):
    """An activated Poké-Power. The engine already checks the general rules (once per turn, not under a
    Special Condition, not during a Shield Beam lock); `usable` adds the card's own (e.g. a deck to search)."""

    def register(effect):
        _register(POWERS, pokemon)(PowerEffect(usable or _always, effect))
        return effect

    return register


def cost_modifier(body: str):
    return _register(COST_MODIFIERS, body)


def attack_sources(body: str):
    return _register(ATTACK_SOURCES, body)


def bench_limit(stadium: str, limit: int) -> None:
    BENCH_LIMITS[stadium] = limit


def energy_units(name: str, *, pokemon: bool = False):
    """How many energy units, of which types, the card provides once attached. `pokemon=True` for a
    Pokémon card that can be attached as Energy from the hand."""

    def register(effect):
        _register(ENERGY_UNITS, name)(effect)
        if pokemon:
            POKEMON_AS_ENERGY.add(name)
        return effect

    return register


def can_attach(name: str):
    return _register(CAN_ATTACH, name)


def on_attach_from_hand(name: str):
    return _register(ON_ATTACH_FROM_HAND, name)


def end_of_turn(name: str):
    return _register(END_OF_TURN, name)


def damage_modifier(name: str):
    return _register(DAMAGE_MODIFIERS, name)


def trainer(name: str, playable: Callable | None = None):
    def register(effect):
        _register(TRAINERS, name)(TrainerEffect(playable or _always, effect))
        return effect

    return register
