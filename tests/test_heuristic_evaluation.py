"""Position evaluation Φ of the heuristic (docs/heuristic.md, section 2), on hand-built positions."""

import random

import pytest
from helpers import active, bench, hand, heuristic_position, new_game, prizes, start

from ptcg_rl.engine import Game, card_db, observe
from ptcg_rl.heuristic import evaluate, features
from ptcg_rl.heuristic.evaluation import (
    attack_options,
    damage_per_attack,
    damage_points,
    evolution_factor,
    expected_energy_in_hand,
    hand_value,
    prize_progress,
    threat_value,
)


# ---------------------------------------------------------------- prizes and progress


def test_progress_reaches_the_prize_value_at_the_knock_out():
    absol = card_db()["Absol ex"]
    progress = [damage_points(absol, damage) / damage_points(absol, absol.hp) * 2 for damage in range(0, 110, 10)]
    assert progress[0] == 0 and progress[-1] == 2
    assert all(earlier < later for earlier, later in zip(progress, progress[1:]))


def test_damage_bonuses_do_not_add_up():
    eevee = card_db()["Eevee"]  # 50 HP
    assert damage_points(eevee, 10) == 4 + 3  # 40 HP left: the "less than 50" bonus
    assert damage_points(eevee, 30) == 12 + 4  # 20 HP left: only the "20 or less" bonus
    absol = card_db()["Absol ex"]  # 100 HP
    assert damage_points(absol, 90) == 36 + 8


def test_damage_counts_as_prize_progress():
    game = new_game()
    active(game, 0, "Absol ex")
    active(game, 1, "Absol ex", damage=50)
    start(game)
    position = heuristic_position(game)
    assert prize_progress(position.opponent.active) == pytest.approx(2 * 20 / 48)
    assert evaluate(observe(game, 0)).components["prizes"] > 0


def test_with_progress_by_attacks_damage_counts_only_when_it_saves_an_attack():
    absol = card_db()["Absol ex"]  # 100 HP, 2 prizes
    game = new_game()
    active(game, 0, "Absol ex")
    active(game, 1, "Absol ex", damage=30)
    start(game)
    pokemon = heuristic_position(game).opponent.active
    assert prize_progress(pokemon, damage_per_attack=60) == 0  # 70 HP left: still two attacks of 60
    pokemon.damage = 50
    assert prize_progress(pokemon, damage_per_attack=60) == 1  # 50 HP left: one attack instead of two
    pokemon.damage = absol.hp
    assert prize_progress(pokemon, damage_per_attack=60) == 2

    position = heuristic_position(game)
    assert damage_per_attack(position.opponent.active, position.opponent, position) == 0  # the default: every counter counts
    position.settings = {**position.settings, "progress": "attacks"}
    assert damage_per_attack(position.opponent.active, position.opponent, position) > 0


# ---------------------------------------------------------------- attacks and threats


def _option_values(side, position, pokemon_index=0):
    return {option.missing: option.value for option in attack_options(side, position) if option.pokemon_index == pokemon_index}


def test_knock_out_is_worth_20_per_prize_and_the_last_prizes_are_lethal():
    game = new_game()
    active(game, 0, "Eevee", evolutions=["Jolteon ex"], energies=["L", "L", "L"])
    active(game, 1, "Eevee")
    start(game)
    position = heuristic_position(game)
    assert _option_values(position.me, position)[0] == 20  # Thunder Blast KOs Eevee: 1 prize
    game = new_game()
    active(game, 0, "Eevee", evolutions=["Jolteon ex"], energies=["L", "L", "L"])
    active(game, 1, "Eevee")
    prizes(game, 0, 1)
    start(game)
    position = heuristic_position(game)
    assert _option_values(position.me, position)[0] == 1000


def test_weakness_doubles_damage_to_the_active():
    game = new_game()
    active(game, 0, "Eevee", evolutions=["Jolteon ex"], energies=["L", "L", "L"])
    active(game, 1, "Eevee", evolutions=["Vaporeon ex"])  # 120 HP, weak to Lightning: Thunder Blast does 140
    start(game)
    position = heuristic_position(game)
    assert _option_values(position.me, position)[0] == 40  # a 2-prize Knock Out


def test_energy_still_missing_is_counted_per_attack():
    game = new_game()
    active(game, 0, "Absol ex", energies=["D"])
    active(game, 1, "Absol ex")
    start(game)
    position = heuristic_position(game)
    # Psychic Pulse needs D + C. 30 + 10 (Darkness Energy) = 4 counters on a 100-HP ex add 2 × 16/48 of a prize.
    assert _option_values(position.me, position) == pytest.approx({1: 20 * 2 * 16 / 48})


def test_evolution_factor_depends_on_when_we_can_evolve():
    game = new_game()
    eevee = active(game, 0, "Eevee", turn_played=0)
    active(game, 1, "Eevee")
    hand(game, 0, "Jolteon ex")
    start(game)
    position = heuristic_position(game)
    jolteon, espeon = card_db()["Jolteon ex"], card_db()["Espeon ex"]
    assert evolution_factor(position.me, position.me.active, jolteon, position) == 1.0
    assert evolution_factor(position.me, position.me.active, espeon, position) == 0.5  # still in the deck
    eevee.turn_played = 5  # played this turn: has to wait
    position = heuristic_position(game)
    assert evolution_factor(position.me, position.me.active, jolteon, position) == 0.75


def _threats_with_spare_attacker(energy_in_hand: list[str], spare_is_ready: bool) -> float:
    """Our damaged Absol ex will fall to the opponent's Thunder Blast after attacking once."""
    game = new_game()
    active(game, 0, "Absol ex", energies=["D", "L"], damage=40)
    bench(game, 0, "Absol ex", energies=["D", "P"] if spare_is_ready else [])
    active(game, 1, "Eevee", evolutions=["Jolteon ex"], energies=["L", "L", "L"])
    hand(game, 0, *energy_in_hand)
    start(game)
    position = heuristic_position(game)
    return threat_value(position.me, position)


def test_a_second_ready_attacker_matters_when_energy_is_scarce():
    scarce, plenty = ["M"], ["M", "M", "D"]
    scarce_gain = _threats_with_spare_attacker(scarce, True) - _threats_with_spare_attacker(scarce, False)
    plenty_gain = _threats_with_spare_attacker(plenty, True) - _threats_with_spare_attacker(plenty, False)
    assert scarce_gain > 0
    assert plenty_gain < scarce_gain


# ---------------------------------------------------------------- hand and the opponent model


def test_copies_count_less_and_missing_supporter_or_energy_costs_10():
    game = new_game()
    active(game, 0, "Eevee")
    active(game, 1, "Eevee")
    hand(game, 0, "Holon Transceiver", "Holon Transceiver")
    start(game)
    position = heuristic_position(game)
    # 7 + 3.5, the Transceiver reaches a Holon Supporter (no penalty), but no energy: -10.
    assert hand_value(position.me, position) == pytest.approx(7 + 3.5 - 10)


def test_an_opponent_who_attached_no_energy_is_assumed_to_have_none():
    game = new_game()
    active(game, 0, "Eevee")
    active(game, 1, "Eevee")
    hand(game, 0, "Lightning Energy")  # so that player 0 has a decision to take
    hand(game, 1, "Psychic Energy", "Eevee", "Eevee")
    start(game, turn=5, current=0)
    position = heuristic_position(game)
    assert not position.opponent.energy_attached
    assert expected_energy_in_hand(position.opponent, position) == 0
    position.opponent.energy_attached = True  # had they attached one, their hidden cards could hold more
    assert expected_energy_in_hand(position.opponent, position) > 0


def test_the_no_supporter_inference_does_not_cover_the_cards_drawn_from_evolutionary_swirl():
    from ptcg_rl.heuristic import forward
    from ptcg_rl.heuristic.evaluation import opponent_hand_holds_no_supporter, unknown_cards_that_may_match

    game = new_game()
    active(game, 0, "Absol ex")
    bench(game, 0, "Eevee")
    active(game, 1, "Eevee")
    hand(game, 0, "Vaporeon ex")
    hand(game, 1, "Eevee", "Eevee", "Lightning Energy", "Lightning Energy", "Darkness Energy", "Multi Energy")
    start(game, turn=5, current=0)
    position = heuristic_position(game)
    opponent = position.opponent
    assert not opponent.supporter_played  # so none of the 6 cards they held is a Supporter
    assert unknown_cards_that_may_match(opponent, position, True, first_turn_counts=False) == 0
    assert opponent_hand_holds_no_supporter(opponent, position)

    [swirled] = forward.power_outcomes(position, position.me, "Evolutionary Swirl")
    opponent = swirled.opponent
    assert unknown_cards_that_may_match(opponent, swirled, True, first_turn_counts=False) == 4  # a new hand
    assert not opponent_hand_holds_no_supporter(opponent, swirled)
    as_if_held_last_turn = swirled.copy()
    as_if_held_last_turn.opponent.unknown_cards_drawn_since_their_turn = 0
    # The missing-Supporter penalty (10) is no longer certain: their new hand is worth more.
    assert hand_value(opponent, swirled) > hand_value(as_if_held_last_turn.opponent, as_if_held_last_turn) + 1

    forward.end_turn(swirled)  # our turn ends: the new hand is still newer than their last turn
    assert swirled.opponent.unknown_cards_drawn_since_their_turn == 4
    forward.end_turn(swirled)  # once their turn is over, they held all of their cards then
    assert swirled.opponent.unknown_cards_drawn_since_their_turn == 0


# ---------------------------------------------------------------- Φ


def test_phi_is_antisymmetric_when_both_players_know_the_same():
    game = new_game()
    active(game, 0, "Absol ex", energies=["D", "L"], damage=30)
    bench(game, 0, "Eevee")
    active(game, 1, "Eevee", evolutions=["Jolteon ex"], energies=["L"], damage=60)
    start(game)
    assert evaluate(observe(game, 0)).phi == pytest.approx(-evaluate(observe(game, 1)).phi)


def test_phi_on_random_games_is_finite_and_ends_on_the_winner():
    for seed in range(5):
        game = Game(seed=seed)
        rng = random.Random(seed)
        while not game.done:
            for viewer in (0, 1):
                assert abs(evaluate(observe(game, viewer)).phi) < 50
            game.step(rng.randrange(len(game.pending.options)))
        if game.winner is not None:
            assert evaluate(observe(game, game.winner)).phi > 0
            assert "phi" in features(observe(game, 1 - game.winner))


def test_super_scoop_up_values_a_damaged_ex_that_wont_attack_this_turn():
    from ptcg_rl.heuristic.evaluation import card_value

    game = new_game()
    active(game, 0, "Absol ex", damage=80)  # no energy: it won't attack, the ready Absol ex will
    bench(game, 0, "Absol ex", energies=["D", "P"], damage=50)
    active(game, 1, "Eevee")
    start(game)
    position = heuristic_position(game)
    assert card_value("Super Scoop Up", position.me, position) == pytest.approx(6 + 3 * 0.8)


def test_a_basic_in_hand_is_redundant_with_two_in_play_or_a_full_bench():
    from ptcg_rl.heuristic.evaluation import card_value

    game = new_game()
    active(game, 0, "Eevee")
    bench(game, 0, "Eevee")
    active(game, 1, "Eevee")
    start(game)
    position = heuristic_position(game)
    assert card_value("Eevee", position.me, position) == 1  # two Eevee in play already
    assert card_value("Absol ex", position.me, position) == 7
    game = new_game()
    active(game, 0, "Absol ex")
    for name in ("Eevee", "Mew ex", "Jirachi ex", "Lickitung δ", "Rayquaza ex δ"):
        bench(game, 0, name)
    active(game, 1, "Eevee")
    start(game)
    position = heuristic_position(game)
    assert card_value("Absol ex", position.me, position) == 1  # no room on the Bench


def test_energy_of_the_wrong_type_does_not_ready_an_attack_this_turn():
    from ptcg_rl.heuristic.evaluation import planned_attacker

    def lickitung_with(energy):
        game = new_game()
        active(game, 0, "Lickitung δ")  # Delta Mind needs Psychic
        active(game, 1, "Eevee", damage=20)
        hand(game, 0, energy)
        start(game)
        position = heuristic_position(game)
        return threat_value(position.me, position), planned_attacker(position.me, position)

    wrong_value, wrong_attacker = lickitung_with("Darkness Energy")
    right_value, right_attacker = lickitung_with("Psychic Energy")
    assert wrong_attacker is None and right_attacker is not None  # nothing attacks this turn with Darkness
    assert wrong_value < right_value


def test_marginal_attack_value_counts_only_the_progress_added():
    from ptcg_rl.heuristic.evaluation import attack_value
    from ptcg_rl.heuristic.attacks import Hit

    game = new_game()
    active(game, 0, "Absol ex")
    active(game, 1, "Eevee", evolutions=["Jolteon ex"], damage=80)  # 20 HP left: most of its 2 prizes already counted
    start(game)
    position = heuristic_position(game)
    knock_out = [Hit(0, 30)]
    assert attack_value(knock_out, position.me, position.opponent, "printed") == 40
    progress_left = 2 - prize_progress(position.opponent.active)
    assert attack_value(knock_out, position.me, position.opponent, "marginal") == pytest.approx(20 * progress_left)


def test_retreating_loses_the_energy_discarded():
    from ptcg_rl.heuristic.evaluation import energy_left

    game = new_game()
    active(game, 0, "Absol ex", energies=["D", "P"])
    bench(game, 0, "Eevee")
    active(game, 1, "Eevee")
    hand(game, 0, "Lightning Energy")
    start(game)
    before = energy_left(heuristic_position(game).me)
    game.step(game.pending.find(kind="attach", target=(0, 1)))
    assert energy_left(heuristic_position(game).me) == before  # attaching keeps the energy
    game.step(game.pending.find(kind="retreat"))
    game.step(game.pending.find(card="Psychic Energy"))
    assert energy_left(heuristic_position(game).me) == before - 1  # retreating discards one


def test_an_eevee_in_play_is_an_evolution_base():
    from ptcg_rl.heuristic.evaluation import evolution_bases

    game = new_game()
    active(game, 0, "Absol ex")
    bench(game, 0, "Eevee")
    active(game, 1, "Eevee")
    start(game)
    position = heuristic_position(game)
    assert evolution_bases(position.me) == 1  # Eevee, with its evolutions in the deck; Absol ex doesn't evolve


def test_a_benched_attacker_costs_the_retreat_of_the_active_in_front_of_it():
    """The owner's game: after a Knock Out, promote the Eevee with a Lightning Energy (Jolteon ex
    and an energy in hand), not the Absol ex without energy that would have to retreat first."""

    def threats(eevee_active: bool, switch_cost: str) -> float:
        game = new_game()
        if eevee_active:
            active(game, 0, "Eevee", energies=["L"])
            bench(game, 0, "Absol ex")
        else:
            active(game, 0, "Absol ex")
            bench(game, 0, "Eevee", energies=["L"])
        active(game, 1, "Eevee")
        hand(game, 0, "Jolteon ex", "Lightning Energy")
        start(game, current=1)  # promoted during the opponent's turn
        position = heuristic_position(game)
        position.settings = {"switch_cost": switch_cost}
        return threat_value(position.me, position)

    assert threats(eevee_active=True, switch_cost="1") > threats(eevee_active=False, switch_cost="1")
    assert threats(eevee_active=True, switch_cost="0") == threats(eevee_active=False, switch_cost="0")  # the old blind spot


def test_evolutionary_swirl_shuffles_the_cards_seen_in_their_hand_back_among_the_unseen():
    from ptcg_rl.heuristic import forward

    game = new_game()
    active(game, 0, "Absol ex")
    bench(game, 0, "Eevee")
    active(game, 1, "Eevee")
    hand(game, 0, "Vaporeon ex")
    hand(game, 1, "Jolteon ex", "Lightning Energy", "Lightning Energy")
    game.players[1].hand[0].shown = True  # found by a search: we know they hold Jolteon ex
    start(game, turn=5, current=0)
    position = heuristic_position(game)
    assert position.opponent.known_hand == ["Jolteon ex"]
    jolteons_unseen = position.opponent.unseen["Jolteon ex"]

    [swirled] = forward.power_outcomes(position, position.me, "Evolutionary Swirl")
    opponent = swirled.opponent
    assert opponent.known_hand == []
    assert opponent.unseen["Jolteon ex"] == jolteons_unseen + 1
    # Every card they hold, or hold in their deck and prizes, is now one we can't locate.
    assert sum(opponent.unseen.values()) == opponent.hand_count + opponent.deck_count + opponent.prizes_left
