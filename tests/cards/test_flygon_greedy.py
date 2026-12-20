"""Public-position forecasts for the Flygon lines."""

import pytest
from helpers import act, active, bench, hand, heuristic_position, names, prizes, start, take

from ptcg_rl.agents import GreedyAgent, RandomAgent
from ptcg_rl.arena import play_game
from ptcg_rl.engine import card_db, load_deck, observe
from ptcg_rl.heuristic import forward, planner
from ptcg_rl.heuristic.evaluation import attack_options, evolution_factor, incoming_damage


def test_greedy_finds_candy_charge_and_boost(game):
    active(game, 0, "Trapinch δ", turn_played=5)
    hand(game, 0, "Rare Candy", "Flygon ex", "Boost Energy")
    game.players[0].discard.extend(take(game, 0, name) for name in ("Rainbow Energy", "L"))
    start(game)
    agent = GreedyAgent()
    for _ in range(10):
        if game.done:
            break
        assert game.pending.player == 0
        game.step(agent.choose(observe(game, 0)))
    assert not agent.unhandled
    assert game.done and game.winner == 0


def test_reactive_blast_keeps_unused_react(game):
    active(game, 0, "Trapinch δ", evolutions=["Flygon ex"], energies=["L", "React Energy", "React Energy"])
    game.players[1].active.damage = 10
    start(game)
    position = heuristic_position(game)
    outcome, = forward.attack(position, "Flygon ex", "Reactive Blast")
    assert outcome.winner == 0
    assert outcome.me.active.energies == ["Lightning Energy", "React Energy"]
    assert outcome.me.discard == ["React Energy"]


def test_stage_two_and_boost_require_matching_pieces(game):
    active(game, 0, "Nidoran ♀ δ", turn_played=5)
    hand(game, 0, "Rare Candy", "Nidoqueen δ", "Boost Energy")
    start(game)
    position = heuristic_position(game)
    queen = card_db()["Nidoqueen δ"]
    side = position.me
    assert evolution_factor(side, side.active, queen, position) == 1
    assert any(option.form.name == queen.name and option.missing == 1 for option in attack_options(side, position))
    side.known_hand.remove("Rare Candy")
    assert evolution_factor(side, side.active, queen, position) < 1


def test_powers_in_plan_are_once_per_slot_and_draw_known_card(game):
    active(game, 0, "Nidoran ♀ δ", evolutions=["Nidoqueen δ"])
    bench(game, 0, "Slugma", evolutions=["Magcargo"])
    start(game)
    position = heuristic_position(game)
    agent = GreedyAgent()
    choices = [p for action in planner.planned_actions(position, agent.evaluate, agent.ending_value) for p in action]
    assert any(p.me.active.power_used and "Flygon ex" in p.me.known_hand for p in choices)
    top = next(p for p in choices if p.me.deck_top)
    assert not forward.use_power(top, 1)
    name, = top.me.deck_top
    forward.draw_unknown(top.me, 1)
    assert not top.me.deck_top and top.me.known_hand[-1] == name
    assert top.me.unseen[name] == position.me.unseen[name] - 1


def test_vengeance_forecast_tracks_discard_and_attached_trainers(game):
    slot = active(game, 0, "Nidoran ♀ δ", evolutions=["Nidoqueen δ"], energies=["Boost Energy"])
    slot.attached.append(take(game, 0, "PlusPower"))
    start(game)
    position = heuristic_position(game)

    def incoming(p):
        return incoming_damage(p.opponent.active, p.opponent, p)

    before = incoming(position)
    after = position.copy()
    after.me.discard.extend(["Holon's Castform", "Holon's Magnemite", "React Energy"])
    assert incoming(after) == before + 20
    outcome, = forward.attack(after, "Nidoqueen δ", "Vengeance")
    assert outcome.opponent.active.damage == 60
    assert not outcome.me.active.attached and not outcome.me.active.energies


def test_no_unhandled_decisions_in_both_matchups():
    agent = GreedyAgent(settings={"plan_depth": "0"})
    flygon, absolutions = load_deck("flygon_ex"), load_deck("absolutions")
    for seed, pair in enumerate(((flygon, flygon), (flygon, absolutions), (absolutions, flygon))):
        assert play_game([agent, RandomAgent()], seed, decks=pair).done
    assert not agent.unhandled


def test_keep_a_backup_before_a_threatened_knockout(game):
    # The generic last-Pokémon penalty applies when the opponent can actually attack.
    game.players[1].active.energies.extend(take(game, 1, name) for name in ("Rainbow Energy", "React Energy"))
    active(game, 0, "Holon's Castform", damage=10, energies=["Rainbow Energy"])
    hand(game, 0, "Holon's Castform", "Rainbow Energy")
    start(game)
    agent = GreedyAgent(settings={"plan_depth": "0"})
    choice = game.pending.options[agent.choose(observe(game, 0))]
    assert choice.kind == "play_basic"


def _greedy_step(game, agent):
    index = agent.choose(observe(game, 0))
    option = game.pending.options[index]
    game.step(index)
    return option


def _check_search(game, supporter, discard, required_pick):
    agent = GreedyAgent()
    game.players[0].has_searched_deck = True
    obs = observe(game, 0)
    option = obs["decision"]["options"][game.pending.find(kind="play_trainer", card=supporter)]
    [(_, [predicted])] = agent._main_action(heuristic_position(game), option)
    act(game, kind="play_trainer", card=supporter)
    assert _greedy_step(game, agent).card == discard
    while game.pending.kind == "search":
        _greedy_step(game, agent)
    assert required_pick in names(game.players[0].hand)
    assert names(game.players[0].hand) == sorted(predicted.me.known_hand)
    return names(game.players[0].hand)


def test_mentor_keeps_vibrava_and_counts_previous_picks(game):
    active(game, 0, "Holon's Castform", energies=["Rainbow Energy"])
    hand(game, 0, "Holon Mentor", "Boost Energy", "Vibrava δ", "Holon Adventurer", "Switch", "Rare Candy", "Holon's Castform")
    cards = _check_search(start(game), "Holon Mentor", "Boost Energy", "Trapinch δ")
    assert "Vibrava δ" in cards


def test_mentor_keeps_candy_and_queen_over_second_boost(game):
    active(game, 0, "Trapinch δ", evolutions=["Flygon ex"], energies=["Rainbow Energy", "React Energy"])
    bench(game, 0, "Trapinch δ")
    bench(game, 0, "Trapinch δ")
    hand(game, 0, "Holon Mentor", "Rare Candy", "Holon's Castform", "Boost Energy", "Boost Energy", "Nidoqueen δ", "Holon Researcher")
    start(game)
    game.players[0].energy_attached = True
    cards = _check_search(game, "Holon Mentor", "Boost Energy", "Nidoran ♀ δ")
    assert "Rare Candy" in cards and "Nidoqueen δ" in cards


def test_researcher_keeps_the_basic_for_the_queen_it_fetches(game):
    active(game, 0, "Holon's Castform")
    hand(game, 0, "Holon Researcher", "Nidoran ♀ δ", "Rare Candy", "React Energy", "Holon Adventurer", "Rainbow Energy")
    cards = _check_search(start(game), "Holon Researcher", "React Energy", "Nidoqueen δ")
    assert "Rare Candy" in cards and "Nidoran ♀ δ" in cards


def test_evolve_bench_before_attacking_without_spending_candy(game):
    active(game, 0, "Trapinch δ", evolutions=["Flygon ex"], energies=["Rainbow Energy", "React Energy"])
    bench(game, 0, "Trapinch δ")
    hand(game, 0, "Vibrava δ", "Rare Candy")
    game.players[1].active.damage = 10
    bench(game, 1, "Slugma")
    start(game)
    agent = GreedyAgent()
    assert _greedy_step(game, agent).kind == "evolve"
    assert _greedy_step(game, agent).label == "Reactive Blast"


def test_evolve_before_passing(game):
    active(game, 0, "Slugma")
    bench(game, 0, "Trapinch δ")
    hand(game, 0, "Vibrava δ")
    start(game)
    assert _greedy_step(game, GreedyAgent()).kind == "evolve"


def test_do_not_force_an_evolution_that_loses_the_attack(game):
    active(game, 0, "Trapinch δ", energies=["Rainbow Energy"])
    hand(game, 0, "Vibrava δ")
    start(game)
    assert _greedy_step(game, GreedyAgent()).label == "Big Bite"


def test_winning_attack_before_optional_evolution(game):
    active(game, 0, "Trapinch δ", evolutions=["Flygon ex"], energies=["Rainbow Energy", "React Energy"])
    bench(game, 0, "Trapinch δ")
    hand(game, 0, "Vibrava δ")
    game.players[1].active.damage = 10
    start(game)
    assert _greedy_step(game, GreedyAgent()).label == "Reactive Blast"


@pytest.mark.parametrize("attacker,base,energy,damage,attack", [
    ("Flygon ex", "Trapinch δ", ["React Energy", "Holon's Castform"], 0, "Dragon Claw"),
    ("Nidoqueen δ", "Nidoran ♀ δ", [], 110, "Vengeance"),  # Slugma in the discard makes 40
])
def test_promote_for_boost_to_take_last_two_prizes(game, attacker, base, energy, damage, attack):
    game.players[1].active.damage = damage
    game.players[1].active.energies.extend(take(game, 1, name) for name in ("Rainbow Energy", "L"))
    bench(game, 1, "Slugma")  # the win requires taking both prizes
    active(game, 0, "Slugma", damage=40)
    bench(game, 0, "Nidoran ♀ δ")
    bench(game, 0, base, evolutions=[attacker], energies=energy)
    hand(game, 0, "Boost Energy", "Boost Energy", "Boost Energy")
    prizes(game, 0, 2)
    start(game, current=1)
    game.players[0].energy_attached = True  # last turn's flag, still set during promotion
    act(game, kind="attack")
    assert game.pending.kind == "promote" and game.current == 1
    agent = GreedyAgent()
    _greedy_step(game, agent)
    assert game.players[0].active.name == attacker
    actions = []
    while not game.done and game.pending.player == 0:
        actions.append(_greedy_step(game, agent))
    assert any(o.kind == "attach" and o.card == "Boost Energy" and o.target == (0, 0) for o in actions)
    assert actions[-1].label == attack
    assert game.winner == 0 and not game.players[0].prizes


def test_mentor_keeps_boost_when_only_boost_wins(game):
    active(game, 0, "Trapinch δ", evolutions=["Flygon ex"], energies=["React Energy", "Holon's Castform"])
    hand(game, 0, "Holon Mentor", "Boost Energy", "Lightning Energy")
    start(game)
    act(game, kind="play_trainer", card="Holon Mentor")
    agent = GreedyAgent()
    assert _greedy_step(game, agent).card == "Lightning Energy"
    while not game.done and game.pending.player == 0:
        last = _greedy_step(game, agent)
    assert last.label == "Dragon Claw" and game.winner == 0
