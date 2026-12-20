"""Flygon-specific decisions, using the same public positions as greedy."""

import pytest
from helpers import active, bench, hand, heuristic_position, start

from ptcg_rl.engine import Game, load_deck
from ptcg_rl.heuristic import forward
from ptcg_rl.heuristic.evaluation import hand_value


def test_setup_and_hand_values_are_distinct(game):
    active(game, 0, "Slugma")
    hand(game, 0, "TV Reporter")
    position = heuristic_position(start(game))
    profile = position.me.profile
    assert profile.setup_active_score("Slugma") == 7
    assert profile.setup_active_score("Trapinch δ") == 5
    assert profile.setup_active_score("Nidoran ♀ δ") == 5
    assert profile.card_value("TV Reporter", position.me, position) == 7
    assert profile.card_values["Slugma"] == 6 and profile.card_values["Trapinch δ"] == 8


def test_only_castform_active_values_delta_draw_targets(game):
    active(game, 0, "Holon's Castform")
    bench(game, 0, "Slugma")
    bench(game, 0, "Trapinch δ", evolutions=["Flygon ex"])
    bench(game, 0, "Trapinch δ")
    bench(game, 0, "Nidoran ♀ δ")
    hand(game, 0, "Switch")
    position = heuristic_position(start(game))
    side = position.me
    assert side.profile.board_bonus(side, position) == 4
    forward.promote(side, 1)
    assert side.profile.board_bonus(side, position) == 0


def test_no_delta_draw_bonus_for_a_second_castform(game):
    active(game, 0, "Holon's Castform", damage=10, energies=["Rainbow Energy"])
    bench(game, 0, "Holon's Castform")
    position = heuristic_position(start(game))
    assert position.me.profile.board_bonus(position.me, position) == 0


@pytest.mark.parametrize("current,expected", [(0, 15), (1, 10)])
def test_support_survival_depends_on_who_attacks_first(current, expected):
    game = Game(decks=(load_deck("flygon_ex"), load_deck("absolutions")), start=False)
    active(game, 0, "Nidoran ♀ δ", evolutions=["Nidoqueen δ"], damage=10)
    active(game, 1, "Rayquaza ex δ", energies=["L", "L"])
    hand(game, 0, "Switch", "Slugma")
    # Special Circuit deals 50 per hit to Nidoqueen with 90 HP left.
    position = heuristic_position(start(game, current=current))
    side = position.me
    assert side.profile.in_play_value(side.active, side, position) == expected


def test_shield_beam_lock_ends_with_the_defending_turn():
    game = Game(decks=(load_deck("absolutions"), load_deck("flygon_ex")), start=False)
    active(game, 0, "Jirachi ex", energies=["P"])
    active(game, 1, "Nidoran ♀ δ", evolutions=["Nidoqueen δ"])
    position = heuristic_position(start(game))
    after, = forward.attack(position, "Jirachi ex", "Shield Beam")
    assert after.opponent.powers_locked
    assert not forward.use_power(after, 0)
    forward.end_turn(after)
    assert not after.opponent.powers_locked


@pytest.mark.parametrize("support,base,points", [("Magcargo", "Slugma", 8), ("Nidoqueen δ", "Nidoran ♀ δ", 10)])
@pytest.mark.parametrize("viewer", [0, 1])
def test_jirachi_active_removes_future_searches_even_without_energy(support, base, points, viewer):
    game = Game(decks=(load_deck("flygon_ex"), load_deck("absolutions")), start=False)
    active(game, 0, "Trapinch δ")
    bench(game, 0, base, evolutions=[support])
    active(game, 1, "Jirachi ex")
    bench(game, 1, "Eevee")
    position = heuristic_position(start(game), viewer=viewer)

    def searches(p):
        side = p.side(0)
        return side.profile.in_play_value(side.bench[0], side, p)

    assert searches(position) == points  # still usable right now
    used = forward.use_power(position, 1)[0]
    assert searches(used) == 0
    locked = position.copy()
    locked.side(0).powers_locked = True
    assert searches(locked) == 0
    later, = forward.end_turn_now(position)
    assert searches(later) == 0  # next search would follow Jirachi's turn
    switched = later.copy()
    forward.promote(switched.side(1), 1)
    assert searches(switched) == points * 1.75  # Jirachi on the bench


@pytest.mark.parametrize("cards,bonus", [
    (["Slugma", "Magcargo"], 6),
    (["Trapinch δ", "Vibrava δ"], 6),
    (["Trapinch δ", "Flygon ex"], 0),
    (["Trapinch δ", "Rare Candy", "Flygon ex"], 6),
    (["Nidoran ♀ δ", "Rare Candy", "Nidoqueen δ"], 6),
    (["Nidoran ♀ δ", "Rare Candy", "Flygon ex"], 0),
    (["Nidoran ♀ δ", "Rare Candy", "Nidoqueen δ", "Trapinch δ", "Flygon ex"], 6),
    (["Nidoran ♀ δ", "Rare Candy", "Nidoqueen δ", "Trapinch δ", "Flygon ex", "Rare Candy"], 12),
    (["Slugma", "Magcargo", "Magcargo"], 6),
    (["Slugma", "Slugma", "Magcargo", "Magcargo"], 9),
    (["Trapinch δ", "Trapinch δ", "Rare Candy", "Flygon ex"], 6),
])
def test_each_complete_hand_combination_scores_once(game, cards, bonus):
    active(game, 0, "Holon's Castform")
    hand(game, 0, *cards)
    position = heuristic_position(start(game))
    normal = hand_value(position.me, position)
    position.settings["evolution_pair"] = "0"
    assert normal - hand_value(position.me, position) == pytest.approx(bonus)


def test_stage_one_already_on_board_still_rewards_its_evolution(game):
    active(game, 0, "Trapinch δ", evolutions=["Vibrava δ"])
    hand(game, 0, "Flygon ex")
    position = heuristic_position(start(game))
    normal = hand_value(position.me, position)
    position.settings["evolution_pair"] = "0"
    assert normal - hand_value(position.me, position) == 6


@pytest.mark.parametrize("discard,units", [
    (["Boost Energy"] * 2, 1),
    (["React Energy"] * 4, 3),
    (["Rainbow Energy", "Lightning Energy", "Rainbow Energy"], 2),
    (["Lightning Energy"] * 3, 2),
    (["Holon's Castform", "Holon's Magnemite"], 0),
    (["Boost Energy"] * 2 + ["React Energy"] * 4 + ["Rainbow Energy"] * 3, 6),
])
def test_emerge_charge_discard_caps(game, discard, units):
    active(game, 0, "Slugma")
    hand(game, 0, "Lightning Energy")
    position = heuristic_position(start(game))
    side = position.me
    side.discard.extend(discard)
    assert side.profile.discard_energy_value(side, position) == 8 * units


@pytest.mark.parametrize("spare,already_attached,gross", [
    (None, False, 4),
    (None, True, 8),
    ("Boost Energy", False, 4),  # a Basic cannot take it
    ("Holon's Castform", False, 4),  # no attached Energy to return
    ("Holon's Magnemite", False, 8),  # legal manual attachment, never recoverable
    ("Rainbow Energy", False, 8),
])
def test_emerge_charge_premium_needs_a_legal_attachment(game, spare, already_attached, gross):
    from ptcg_rl.heuristic.evaluation import energy_left

    active(game, 0, "Slugma")
    hand(game, 0, "React Energy", *([spare] if spare else []))
    position = heuristic_position(start(game))
    position.me.energy_attached = already_attached
    after = forward.discard_from_hand(position, "React Energy")
    assert energy_left(after.me) == energy_left(position.me) - 1
    assert after.me.profile.discard_energy_value(after.me, after) == gross


def test_recovering_energy_removes_its_discard_value(game):
    from helpers import take

    active(game, 0, "Trapinch δ", evolutions=["Vibrava δ"])
    hand(game, 0, "Flygon ex", "Lightning Energy")
    game.players[0].discard.append(take(game, 0, "React Energy"))
    position = heuristic_position(start(game))
    assert position.me.profile.discard_energy_value(position.me, position) == 8
    charged = next(p for p in forward.evolve(position, "Flygon ex", 0) if p.me.active.energies)
    assert charged.me.profile.discard_energy_value(charged.me, charged) == 0
