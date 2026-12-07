"""Numbers the heuristic computes, given to the network so it doesn't have to work them out from card IDs.

From card IDs alone, the network must learn for every attacker and defender what an attack does after
Weakness and Resistance, whether it Knocks Out, and how many Energy it still needs. Greedy decides from
exactly these numbers, computed by the heuristic (heuristic/attacks.py). They also stay right for cards
the network has never seen, since they come from the rules rather than from a learned row.

Per Pokémon in play (P), against the other side's Active (D):
- the fewest Energy P still needs for one of its attacks (÷ 4, capped at 1);
- the most damage P can do to D with the Energy it has (÷ 100), and whether that Knocks D Out;
- the most damage P could do to D with enough Energy (÷ 100);
- the most damage D can do to P with D's Energy, if P were Active (÷ 100), and whether that Knocks P Out.

Per option:
- an attack: damage to the Defending Pokémon (÷ 100), number of Pokémon Knocked Out, prizes they give
  (÷ 2), for the best target when the attack chooses one;
- attaching an Energy card: how many fewer Energy the Pokémon then needs for an attack (÷ 4), and
  whether it can then attack while it couldn't before.

The numbers ignore what the heuristic ignores: Special Conditions that stop an attack, the effects of
attacks beyond damage. Like the heuristic, they never read hidden cards.
"""

from __future__ import annotations

from ptcg_rl.engine import card_db
from ptcg_rl.heuristic.attacks import attack_cost, attack_hits, available_attacks, damage_to_active, missing_energy
from ptcg_rl.heuristic.position import Pokemon, Position, Side

POKEMON_FEATURES = 6
OPTION_FEATURES = 5
_NO_ATTACK = 4  # "missing" for a Pokémon with no attack


def _missing(pokemon: Pokemon, position: Position, side: Side, other: Side) -> int:
    """Fewest Energy `pokemon` must still get to use one of its attacks."""
    costs = [attack_cost(pokemon, source, attack, side, other) for source, attack in available_attacks(pokemon, position)]
    return min((missing_energy(pokemon.energy_units, cost) for cost in costs), default=_NO_ATTACK)


def _damage(attacker: Pokemon, target: Pokemon, position: Position, attacking: Side, defending: Side) -> tuple[int, int]:
    """(most damage with the attacker's Energy, most damage with enough Energy) to `target` as the Defending Pokémon."""
    now = potential = 0
    for source, attack in available_attacks(attacker, position):
        damage = damage_to_active(attacker, source, attack, defending, target, position.stadium_owner, attacking)
        potential = max(potential, damage)
        if missing_energy(attacker.energy_units, attack_cost(attacker, source, attack, attacking, defending)) == 0:
            now = max(now, damage)
    return now, potential


def pokemon_features(pokemon: Pokemon, position: Position, side: Side) -> list[float]:
    other = position.other(side)
    defender = other.active
    missing = _missing(pokemon, position, side, other)
    now = potential = threat = 0
    if defender is not None:
        now, potential = _damage(pokemon, defender, position, side, other)
        threat, _ = _damage(defender, pokemon, position, other, side)
    return [
        min(missing, _NO_ATTACK) / 4,
        now / 100,
        float(defender is not None and now >= defender.hp_left),
        potential / 100,
        threat / 100,
        float(defender is not None and threat >= pokemon.hp_left),
    ]


def option_features(option: dict, position: Position) -> list[float]:
    if option["kind"] == "attack":
        return _attack_features(option, position)
    if option["kind"] == "attach" and option["target"] is not None:
        return _attach_features(option, position)
    return [0.0] * OPTION_FEATURES


def _attack_features(option: dict, position: Position) -> list[float]:
    me, opponent = position.me, position.opponent
    attacker = me.active
    if attacker is None:
        return [0.0] * OPTION_FEATURES
    source = card_db()[option["card"]]
    attack = next(attack for attack in source.attacks if attack.name == option["attack"])
    best = (0, 0, 0)  # (prizes, Knock Outs, damage to the Defending Pokémon)
    for hits in attack_hits(attacker, source, attack, me, opponent, position.stadium_owner):
        prizes = knock_outs = to_active = 0
        for hit in hits:
            target = opponent.pokemon[hit.target]
            if hit.damage > 0 and hit.damage >= target.hp_left:
                knock_outs += 1
                prizes += target.definition.prize_value
            if target.is_active:
                to_active = hit.damage
        best = max(best, (prizes, knock_outs, to_active))
    prizes, knock_outs, to_active = best
    return [to_active / 100, float(knock_outs), prizes / 2, 0.0, 0.0]


def _attach_features(option: dict, position: Position) -> list[float]:
    owner, slot = option["target"]
    side = position.side(owner)
    pokemon = side.active if slot == 0 else side.bench[slot - 1]
    other = position.other(side)
    before = _missing(pokemon, position, side, other)
    charged = pokemon.copy()
    charged.energies.append(option["card"])
    after = _missing(charged, position, side, other)
    return [0.0, 0.0, 0.0, max(0, before - after) / 4, float(before > 0 and after == 0)]
