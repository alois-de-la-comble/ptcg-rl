"""What an attack would do, computed from a Position: cost after Poké-Bodies, energy still
missing, and damage to each possible target.

This mirrors the engine's attack effects (engine/cards/pokemon.py) closely enough to value
attacks. Effects beyond damage are ignored for now: the paralysis of Thundershock, the energy
discarded by Thunder Blast, the Poké-Power lock of Shield Beam, the draws and searches.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache

from ..engine.carddb import ALL_TYPES, AttackDef, CardDef
from ..engine.energy import can_pay, darkness_energy_bonus
from .position import Pokemon, Position, Side

# Attacks that let the attacker choose any of the opponent's Pokémon.
TARGET_ANY = {("Espeon ex", "Snap Tail"), ("Rayquaza ex δ", "Special Circuit"), ("Lickitung δ", "Delta Mind")}
# Attacks whose damage to the Active isn't the printed damage (attack_hits computes them)
SPECIAL_ACTIVE_DAMAGE = {("Absol ex", "Psychic Pulse"), ("Jolteon ex", "Second Bite"), ("Espeon ex", "Psyloop"), ("Vaporeon ex", "Fastwave")}


@dataclass(frozen=True)
class Hit:
    """Damage an attack does to one of the defending side's Pokémon (index in `Side.pokemon`)."""

    target: int
    damage: int


def available_attacks(attacker: Pokemon, position: Position) -> list[tuple[CardDef, AttackDef]]:
    """(card the attack is printed on, attack). Mew ex (Versatile) also has every attack in play."""
    sources = [attacker.definition]
    if attacker.definition.body == "Versatile":
        for side in (position.me, position.opponent):
            for pokemon in side.pokemon:
                if pokemon.definition not in sources:
                    sources.append(pokemon.definition)
    return [(source, attack) for source in sources for attack in source.attacks]


def attack_cost(attacker: Pokemon, source: CardDef, attack: AttackDef, attacking: Side, defending: Side) -> list[str]:
    """Cost after the attacker's cost-reducing Poké-Bodies, as Game.attack_cost computes it."""
    cost = list(attack.cost)
    body = attacker.definition.body
    if source is not attacker.definition or body is None:
        return cost
    if body == "Rage Aura" and attacking.prizes_left > defending.prizes_left:
        cost = [energy_type for energy_type in cost if energy_type != "C"]
    if body == "Star Light" and any(pokemon.definition.is_ex or pokemon.definition.stage == 2 for pokemon in defending.pokemon):
        if "C" in cost:
            cost.remove("C")
    return cost


def missing_energy(units: list[frozenset[str]], cost: list[str]) -> int:
    """Fewest energy units to add (each of the right type) before `units` can pay `cost`."""
    return _missing_energy(tuple(units), tuple(cost))


@cache  # a pure function of a few small tuples, asked millions of times by the evaluation
def _missing_energy(units: tuple[frozenset[str], ...], cost: tuple[str, ...]) -> int:
    for extra in range(len(cost) + 1):
        if can_pay([*units, *[ALL_TYPES] * extra], list(cost)):
            return extra
    return len(cost)


def _damage_to_active(attacker: Pokemon, target: Pokemon, amount: int, *, ignore_resistance=False, ignore_effects=False) -> int:
    """Attack damage to the Defending Pokémon: Weakness, Resistance and Agility apply."""
    if amount <= 0 or (target.protected and not ignore_effects):
        return 0
    amount += darkness_energy_bonus(attacker.definition, attacker.energies)
    attacker_type = attacker.definition.type
    if target.definition.weakness == attacker_type:
        amount *= 2
    if not ignore_resistance and target.definition.resistance == attacker_type:
        amount -= target.definition.resistance_value
    return max(0, amount)


def _damage_to(attacker: Pokemon, target: Pokemon, amount: int) -> int:
    """Attack damage to any target: Weakness and Resistance only apply to the Active."""
    if target.is_active:
        return _damage_to_active(attacker, target, amount)
    return 0 if target.protected else amount


def attack_hits(attacker: Pokemon, source: CardDef, attack: AttackDef, attacking: Side, defending: Side, stadium_owner: int | None) -> list[list[Hit]]:
    """Each way the attack can resolve (one per target choice), as the hits it does."""
    defender = defending.active
    key = (source.name, attack.name)
    if key in TARGET_ANY:
        outcomes = []
        for target_index, target in enumerate(defending.pokemon):
            if key == ("Rayquaza ex δ", "Special Circuit"):
                damage = _damage_to(attacker, target, 50 if target.definition.has_power_or_body else 30)
            elif key == ("Espeon ex", "Snap Tail"):
                damage = _damage_to(attacker, target, 30)
            else:  # Delta Mind places damage counters: no Weakness or Resistance
                damage = 0 if target.protected else (30 if target.definition.is_delta else 10)
            outcomes.append([Hit(target_index, damage)])
        return outcomes
    if defender is None:
        return []
    if key == ("Absol ex", "Psychic Pulse"):
        hits = [Hit(0, _damage_to_active(attacker, defender, 30))]
        for target_index, target in enumerate(defending.pokemon[1:], start=1):
            if target.damage > 0:
                hits.append(Hit(target_index, _damage_to(attacker, target, 10)))
        return [hits]
    if key == ("Jolteon ex", "Second Bite"):
        amount = 20 + 10 * (defender.damage // 10)
    elif key == ("Espeon ex", "Psyloop"):
        amount = 60 + 30 * (len(defending.supporter_zone) + (stadium_owner == defending.index))
    elif key == ("Vaporeon ex", "Fastwave"):
        return [[Hit(0, _damage_to_active(attacker, defender, 40, ignore_resistance=True, ignore_effects=True))]]
    else:
        amount = attack.damage
    return [[Hit(0, _damage_to_active(attacker, defender, amount))]]


def damage_to_active(attacker: Pokemon, source: CardDef, attack: AttackDef, attacking: Side, target: Pokemon, stadium_owner: int | None) -> int:
    """Most damage the attack could do to `target` if it were the Defending Pokémon."""
    key = (source.name, attack.name)
    if key not in TARGET_ANY and key not in SPECIAL_ACTIVE_DAMAGE:  # fast path: printed damage
        return _damage_to_active(attacker, target, attack.damage)
    # The special attacks read only these: the same inputs give the same damage.
    memo_key = (attacker.name, tuple(attacker.energies), key, target.name, target.damage, target.protected, stadium_owner == 1 - attacking.index)
    if memo_key not in _SPECIAL_DAMAGE_MEMO:
        _SPECIAL_DAMAGE_MEMO[memo_key] = _special_damage_to_active(attacker, source, attack, attacking, target, stadium_owner)
    return _SPECIAL_DAMAGE_MEMO[memo_key]


_SPECIAL_DAMAGE_MEMO: dict[tuple, int] = {}


def _special_damage_to_active(attacker: Pokemon, source: CardDef, attack: AttackDef, attacking: Side, target: Pokemon, stadium_owner: int | None) -> int:
    as_active = replace(target, is_active=True)
    defending = Side(
        index=1 - attacking.index, is_viewer=False, pokemon=[as_active], known_hand=[], hand_count=0, unseen=None,
        prize_cards=None, deck_count=0, prizes_left=6, discard=[], supporter_zone=[], energy_attached=False,
        supporter_played=False, stadium_played=False, retreated=False, powers_locked=False,
    )
    outcomes = attack_hits(attacker, source, attack, attacking, defending, stadium_owner)
    return max((hit.damage for hits in outcomes for hit in hits if hit.target == 0), default=0)
