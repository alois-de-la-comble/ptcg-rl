"""What an attack would do, computed from a Position: cost after Poké-Bodies, energy still
missing, and damage to each possible target.

This mirrors the engine's attack effects (engine/cards/) closely enough to value
attacks. The forward model separately applies non-damage effects.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache

from ..engine import rules
from ..engine.carddb import ALL_TYPES, AttackDef, CardDef
from ..engine.energy import attack_damage_bonus, can_pay
from .position import Pokemon, Position, Side
from .registry import DAMAGE, HITS, TARGETS


@dataclass(frozen=True)
class Hit:
    """Damage an attack does to one of the defending side's Pokémon (index in `Side.pokemon`)."""

    target: int
    damage: int


def available_attacks(attacker: Pokemon, position: Position) -> list[tuple[CardDef, AttackDef]]:
    """(card the attack is printed on, attack), as Game.available_attacks lists them (rules.attack_sources:
    Mew ex's Versatile also has every attack in play)."""
    own = attacker.definition
    if own.body is None:  # the usual case, without building the generator below
        return [(own, attack) for attack in own.attacks]
    in_play = (pokemon.definition for side in (position.me, position.opponent) for pokemon in side.pokemon)
    return [(source, attack) for source in rules.attack_sources(own, in_play) for attack in source.attacks]


def attack_cost(attacker: Pokemon, source: CardDef, attack: AttackDef, attacking: Side, defending: Side) -> list[str]:
    """Cost after the attacker's cost-changing Poké-Body, as Game.attack_cost computes it (rules.attack_cost)."""
    own = attacker.definition
    if own.body is None:  # the usual case, without building the generator below
        return list(attack.cost)
    opponent_pokemon = (pokemon.definition for pokemon in defending.pokemon)
    return rules.attack_cost(own, source, attack, attacking.prizes_left, defending.prizes_left, opponent_pokemon)


def missing_energy(units: list[frozenset[str]], cost: list[str]) -> int:
    """Fewest energy units to add (each of the right type) before `units` can pay `cost`."""
    return _missing_energy(tuple(units), tuple(cost))


@cache  # a pure function of a few small tuples, asked millions of times by the evaluation
def _missing_energy(units: tuple[frozenset[str], ...], cost: tuple[str, ...]) -> int:
    for extra in range(len(cost) + 1):
        if can_pay([*units, *[ALL_TYPES] * extra], list(cost)):
            return extra
    return len(cost)


def active_damage(attacker: Pokemon, target: Pokemon, amount: int, *, ignore_resistance=False, ignore_effects=False) -> int:
    """Attack damage to the Defending Pokémon: Weakness, Resistance and Agility apply."""
    if amount <= 0 or (target.protected and not ignore_effects):
        return 0
    amount += attack_damage_bonus(attacker.definition, attacker.energies)
    if attacker.attached:
        amount += attack_damage_bonus(attacker.definition, attacker.attached)
    attacker_type = attacker.definition.type
    if target.definition.weakness == attacker_type:
        amount *= 2
    if not ignore_resistance and target.definition.resistance == attacker_type:
        amount -= target.definition.resistance_value
    return max(0, amount)


def damage_to(attacker: Pokemon, target: Pokemon, amount: int) -> int:
    """Attack damage to any target: Weakness and Resistance only apply to the Active."""
    if target.is_active:
        return active_damage(attacker, target, amount)
    return 0 if target.protected else amount


def attack_hits(attacker: Pokemon, source: CardDef, attack: AttackDef, attacking: Side, defending: Side, stadium_owner: int | None) -> list[list[Hit]]:
    """Each way the attack can resolve (one per target choice), as the hits it does."""
    key = (source.name, attack.name)
    if defending.active is None and TARGETS.get(attack.name) != key:
        return []
    model = HITS.get(key)
    if model is not None:
        return model(attacker, defending, stadium_owner)
    damage = DAMAGE.get(key)
    amount = damage(attacker, attacking, defending.active) if damage else attack.damage
    return [[Hit(0, active_damage(attacker, defending.active, amount))]]


def damage_to_active(
    attacker: Pokemon, source: CardDef, attack: AttackDef, defending: Side, target: Pokemon, stadium_owner: int | None, attacking: Side,
) -> int:
    """Most damage the attack could do to this target alone in the Active spot."""
    model = HITS.get((source.name, attack.name))
    if model is None:
        damage = DAMAGE.get((source.name, attack.name))
        return active_damage(attacker, target, damage(attacker, attacking, target) if damage else attack.damage)
    # Special damage models only read these inputs. The projected opponent has no Supporter in play.
    key = (attacker.name, tuple(attacker.energies), attacker.attached, model, target.name, target.damage, target.protected, stadium_owner == defending.index)
    if key not in _SPECIAL_DAMAGE_MEMO:
        projected = replace(defending, pokemon=[replace(target, is_active=True)], supporter_zone=[])
        outcomes = model(attacker, projected, stadium_owner)
        _SPECIAL_DAMAGE_MEMO[key] = max((hit.damage for hits in outcomes for hit in hits if hit.target == 0), default=0)
    return _SPECIAL_DAMAGE_MEMO[key]


_SPECIAL_DAMAGE_MEMO: dict[tuple, int] = {}
