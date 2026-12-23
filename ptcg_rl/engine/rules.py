"""Rules that cards change, as pure functions of small inputs.

The engine (Game) and the heuristic (heuristic/attacks.py, heuristic/position.py) describe a Pokémon
differently: a PokemonSlot with Card objects, or the names of an observation. Both call these functions,
so a card's rule is written once, in its set's file (cards/), through the hooks of registry.py.
"""

from __future__ import annotations

from typing import Iterable

from .carddb import AttackDef, CardDef
from .registry import ATTACK_SOURCES, BENCH_LIMITS, COST_MODIFIERS

BENCH_SIZE = 5
# Lasting effects on a Pokémon (PokemonSlot.effects), each for one turn: the opponent's next turn.
PROTECTED = "protected"  # damage and effects of attacks are prevented (Agility)
NO_RETREAT = "no_retreat"  # the Pokémon can't retreat
NO_ATTACK = "no_attack"  # the Pokémon can't attack


def bench_limit(stadium: str | None) -> int:
    """How many Pokémon each player may have on their Bench, with `stadium` in play."""
    return BENCH_LIMITS.get(stadium, BENCH_SIZE) if stadium is not None else BENCH_SIZE


def apply_weakness_resistance(attacker: CardDef, defender: CardDef, amount: int, *, ignore_resistance: bool = False) -> int:
    """Adjust damage to the Active after bonuses. Use the attacker's type even for copied attacks."""
    if attacker.type in defender.weaknesses:
        amount *= 2
    if not ignore_resistance and defender.resistances:
        amount -= defender.resistance_by_type.get(attacker.type, 0)
    return max(0, amount)


def attack_sources(own: CardDef, in_play: Iterable[CardDef]) -> list[CardDef]:
    """The cards whose attacks a Pokémon may use (its own first). `in_play`: every Pokémon in play, both
    sides; only read when a Poké-Body adds attacks (Mew ex's Versatile)."""
    hook = ATTACK_SOURCES.get(own.body) if own.body is not None else None
    if hook is None:
        return [own]
    return hook(own, in_play)


def attack_cost(
    own: CardDef, source: CardDef, attack: AttackDef, prizes_left: int, opponent_prizes_left: int, opponent_pokemon: Iterable[CardDef]
) -> list[str]:
    """Energy cost of `attack`, printed on `source`, for the Pokémon `own`, after its cost-changing
    Poké-Body (Rage Aura, Star Light). A copied attack gets no discount from the original's Poké-Body."""
    cost = list(attack.cost)
    body = own.body
    if source is not own or body is None:
        return cost
    hook = COST_MODIFIERS.get(body)
    if hook is None:
        return cost
    return hook(cost, prizes_left, opponent_prizes_left, opponent_pokemon)
