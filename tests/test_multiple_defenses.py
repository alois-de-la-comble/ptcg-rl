"""Printed type matchups should agree in the game and its forward model."""

from dataclasses import replace

import pytest
from helpers import active, bench, new_game

from ptcg_rl.engine import card_db
from ptcg_rl.engine.carddb import _parse_card
from ptcg_rl.heuristic.attacks import active_damage, damage_to
from ptcg_rl.heuristic.position import Pokemon


def dual_defender():
    return _parse_card({
        "name": "Test defender", "id": "test", "supertype": "Pokémon", "types": ["Water"], "hp": "150",
        "weaknesses": [{"type": "Lightning", "value": "×2"}, {"type": "Grass", "value": "×2"}],
        "resistances": [{"type": "Fire", "value": "-20"}, {"type": "Fighting", "value": "-30"}],
    })


def combatants(attacker_type, defender):
    game = new_game()
    attacker = active(game, 0, "Eevee")
    target = active(game, 1, "Eevee")
    attacker.stack[-1].definition = replace(attacker.definition, type=attacker_type)
    target.stack[-1].definition = defender
    model_attacker = Pokemon(attacker.definition, 0, [], True, 0, -1, False)
    model_target = Pokemon(defender, 0, [], True, 0, -1, False)
    return game, attacker, target, model_attacker, model_target


@pytest.mark.parametrize(("attack_type", "expected"), [("L", 100), ("G", 100), ("R", 30), ("F", 20), ("W", 50)])
def test_each_printed_type_matches_independently(attack_type, expected):
    game, attacker, target, source, defender = combatants(attack_type, dual_defender())
    assert active_damage(source, defender, 50) == expected
    assert game.attack_damage(attacker, target, 50) == target.damage == expected
    other = bench(game, 1, "Eevee")
    other.stack[-1].definition = target.definition
    assert game.attack_damage(attacker, other, 50) == 50
    assert damage_to(source, replace(defender, is_active=False), 50) == 50


@pytest.mark.parametrize("attack_type", ["L", "F"])
def test_vibrava_resists_both_types_unless_attack_ignores_resistance(attack_type):
    game, attacker, target, source, defender = combatants(attack_type, card_db()["Vibrava δ"])
    assert active_damage(source, defender, 40) == game.attack_damage(attacker, target, 40) == 10
    assert active_damage(source, defender, 20) == game.attack_damage(attacker, target, 20) == 0
    assert active_damage(source, defender, 40, ignore_resistance=True) == 40
    assert game.attack_damage(attacker, target, 40, ignore_resistance=True) == 40
