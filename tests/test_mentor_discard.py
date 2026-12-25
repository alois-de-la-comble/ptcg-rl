"""Holon Mentor discard shortcuts in simulated and live positions."""

import pytest
from helpers import active, hand, new_game, prizes, start

from ptcg_rl.agents import make_agent
from ptcg_rl.engine import Game, load_deck, observe
from ptcg_rl.heuristic import forward, planner, position_from_observation
from ptcg_rl.heuristic.search import DiscardSearch

MENTOR = "Holon Mentor"


def _step(game, agent):
    view = observe(game, game.pending.player)
    index = agent.choose(view)
    game.step(index)
    return view["decision"]["options"][index]


def _game(*cards):
    game = new_game()
    active(game, 0, "Absol ex", energies=["D"])
    active(game, 1, "Absol ex")
    hand(game, 0, *cards)
    hand(game, 1, "Eevee", "Windstorm", "Multi Energy")
    return start(game)


def test_a_winning_attack_is_not_delayed_even_with_always_supporter():
    game = new_game()
    active(game, 0, "Eevee", evolutions=["Jolteon ex"], energies=["L", "L", "L"])
    active(game, 1, "Eevee")
    prizes(game, 0, 1)
    hand(game, 0, MENTOR, "Windstorm")
    start(game)
    agent = make_agent("greedy:always_supporter=1")
    assert _step(game, agent)["label"] == "Thunder Blast"


@pytest.mark.parametrize("spec", ["greedy", "greedy:priority_discards=1,fast_mentor_discard=1"])
def test_planner_considers_supporters_and_transceiver_alongside_attachments(spec):
    game = _game(MENTOR, "Holon Transceiver", "Psychic Energy")
    agent = make_agent(spec)
    position = position_from_observation(observe(game, 0), agent.settings)
    plans = planner.planned_actions(position, agent.evaluate, agent.ending_value)
    outcomes = [p for alternatives in plans for p in alternatives]
    assert any(p.me.energy_attached for p in outcomes)
    assert any(p.me.supporter_played for p in outcomes)
    assert any("Holon Transceiver" in p.me.discard for p in outcomes)


@pytest.mark.parametrize("mode", ["before_search", "after_search"])
def test_priority_matches_the_live_discard(mode):
    game = _game(MENTOR, "Espeon ex", "Windstorm", "P")
    agent = make_agent(f"greedy:priority_discards=1,mentor_discard={mode}")
    pos = position_from_observation(observe(game, 0), agent.settings)
    [(_, [predicted])] = forward.play_trainer(pos, MENTOR, agent.evaluate)
    assert predicted.me.discard == ["Windstorm"]
    game.step(game.pending.find(kind="play_trainer", card=MENTOR))
    assert _step(game, agent)["card"] == "Windstorm"


@pytest.mark.parametrize("opponent,enabled,stump,expected", [
    ("absolutions", 1, False, ["Windstorm"]),
    ("absolutions", 1, True, ["Espeon ex"]),
    ("absolutions", 0, False, ["Espeon ex", "Windstorm", "Psychic Energy"]),
    ("flygon_ex", 1, False, ["Windstorm"]),
    ("flygon_ex", 1, True, ["Espeon ex"]),
    ("flygon_ex", 0, False, ["Espeon ex", "Windstorm", "Psychic Energy"]),
])
def test_matchup_priority_prunes_discard_branches(monkeypatch, opponent, enabled, stump, expected):
    view = observe(_game(MENTOR, "Espeon ex", "Windstorm", "P"), 0)
    view["opponent"]["deck"] = opponent
    agent = make_agent(f"greedy:priority_discards={enabled}")
    pos = position_from_observation(view, agent.settings)
    if stump:
        pos.stadium = "Giant Stump"
    seen = []

    def record(self, position, score):
        seen.append(position.me.discard[-1])
        return 0, position

    monkeypatch.setattr(DiscardSearch, "_best_search", record)
    forward.play_trainer(pos, MENTOR, agent.evaluate)
    assert seen == expected


def _flygon_hand(opponent, cards, energies=()):
    game = Game(decks=(load_deck("flygon_ex"), load_deck(opponent)), start=False)
    active(game, 0, "Trapinch δ", energies=energies)
    active(game, 1, "Trapinch δ" if opponent == "flygon_ex" else "Eevee")
    hand(game, 0, MENTOR, *cards)
    return start(game)


@pytest.mark.parametrize("opponent", ["absolutions", "flygon_ex"])
@pytest.mark.parametrize("cards,attached,energies,expected", [
    (["React Energy"], False, [], "Windstorm"),
    (["React Energy"], True, [], "React Energy"),
    (["React Energy", "React Energy"], False, [], "React Energy"),
    (["Lightning Energy", "Boost Energy"], False, [], "Boost Energy"),
    (["Rainbow Energy", "React Energy"], False, [], "React Energy"),
    (["Lightning Energy", "Holon's Castform"], False, [], "Windstorm"),
    (["Lightning Energy", "Holon's Castform"], False, ["Rainbow Energy"], "Lightning Energy"),
    (["Rainbow Energy", "Holon's Magnemite"], False, [], "Rainbow Energy"),
    (["Holon's Magnemite", "Holon's Castform"], True, [], "Windstorm"),
])
def test_flygon_mentor_priority_preserves_a_legal_attachment(opponent, cards, attached, energies, expected):
    game = _flygon_hand(opponent, [*cards, "Windstorm"], energies)
    game.players[0].energy_attached = attached
    agent = make_agent("greedy:priority_discards=1,plan_depth=0")
    pos = position_from_observation(observe(game, 0), agent.settings)
    [(_, [predicted])] = forward.play_trainer(pos, MENTOR, agent.evaluate)
    assert predicted.me.discard == [expected]
    game.step(game.pending.find(kind="play_trainer", card=MENTOR))
    assert _step(game, agent)["card"] == expected


@pytest.mark.parametrize("mode", ["before_search", "after_search"])
def test_flygon_mentor_without_windstorm_keeps_the_only_attachment(mode):
    game = _flygon_hand("flygon_ex", ["React Energy", "Rare Candy", "Switch"])
    agent = make_agent(f"greedy:priority_discards=1,plan_depth=0,mentor_discard={mode}")
    # Deliberately favor throwing away React, so the guard is what protects it.
    agent.evaluate = agent.end_of_turn_value = lambda pos: float("React Energy" in pos.me.discard)
    pos = position_from_observation(observe(game, 0), agent.settings)
    [(_, [predicted])] = forward.play_trainer(pos, MENTOR, agent.evaluate)
    assert predicted.me.discard == ["Rare Candy"]
    game.step(game.pending.find(kind="play_trainer", card=MENTOR))
    assert _step(game, agent)["card"] == "Rare Candy"


@pytest.mark.parametrize("deck", ["absolutions", "flygon_ex"])
def test_priority_is_not_inherited_by_future_matchups(deck):
    from ptcg_rl.decks import profile_for

    pos = position_from_observation(observe(_game(MENTOR, "Windstorm"), 0))
    assert not profile_for(deck, "future_deck").discard_candidates(MENTOR, pos, pos.me)


@pytest.mark.parametrize("cards,priority,attached,favoured,expected", [
    (["Jolteon ex", "Windstorm"], 0, False, "Jolteon ex", "Windstorm"),
    (["Jolteon ex", "Jolteon ex", "Windstorm"], 0, False, "Jolteon ex", "Jolteon ex"),
    (["Jolteon ex", "Vaporeon ex"], 0, False, "Vaporeon ex", "Vaporeon ex"),
    (["Jolteon ex", "P"], 0, False, "Psychic Energy", "Jolteon ex"),
    (["Jolteon ex", "P"], 0, True, "Jolteon ex", "Psychic Energy"),
    (["Holon's Castform", "Windstorm"], 0, False, "Holon's Castform", "Windstorm"),
    (["P", "P", "Windstorm"], 0, False, "Psychic Energy", "Psychic Energy"),
    (["Espeon ex", "Super Scoop Up"], 1, False, "Super Scoop Up", "Espeon ex"),
    (["Espeon ex", "Super Scoop Up"], 0, False, "Espeon ex", "Super Scoop Up"),
])
def test_fast_mentor_discard_guards_in_simulation_and_live_play(cards, priority, attached, favoured, expected):
    game = _game(MENTOR, *cards)
    game.players[0].energy_attached = attached
    agent = make_agent(f"greedy:fast_mentor_discard=1,priority_discards={priority}")
    agent.evaluate = lambda pos: float(favoured in pos.me.discard)
    pos = position_from_observation(observe(game, 0), agent.settings)
    [(_, [predicted])] = forward.play_trainer(pos, MENTOR, agent.evaluate)
    assert predicted.me.discard == [expected]
    game.step(game.pending.find(kind="play_trainer", card=MENTOR))
    assert _step(game, agent)["card"] == expected


@pytest.mark.parametrize("mode", ["before_search", "after_search"])
def test_fast_mentor_scores_one_discard_by_immediate_phi_then_searches_all_combinations(mode):
    game = _game(MENTOR, "Super Scoop Up", "Windstorm", "Jolteon ex")
    game.players[0].has_searched_deck = True
    agent = make_agent(f"greedy:fast_mentor_discard=1,mentor_discard={mode}")
    # Immediate Φ favours discarding Windstorm, the planned score would prefer Super Scoop Up.
    agent.evaluate = lambda p: float("Windstorm" in p.me.discard)
    scored = []

    def plan(pos):
        scored.append(pos.me.discard[-1])
        return 2 * ("Super Scoop Up" in pos.me.discard) + int({"Eevee", "Holon's Castform"} <= set(pos.me.known_hand))

    agent.end_of_turn_value = plan
    view = observe(game, 0)
    pos = position_from_observation(view, agent.settings)
    option = view["decision"]["options"][game.pending.find(kind="play_trainer", card=MENTOR)]
    [(_, [predicted])] = agent._main_action(pos, option)
    assert set(scored) == {"Windstorm"}
    assert {"Eevee", "Holon's Castform", "Jolteon ex"} <= set(predicted.me.known_hand)
    game.step(game.pending.find(kind="play_trainer", card=MENTOR))
    scored.clear()
    assert _step(game, agent)["card"] == "Windstorm"
    assert not scored
    while game.pending.kind == "search":
        _step(game, agent)
    assert {"Eevee", "Holon's Castform", "Jolteon ex"} <= set(observe(game, 0)["me"]["hand"])


def test_fast_mentor_applies_flygon_priorities_before_marginal_value():
    game = _flygon_hand("absolutions", ["React Energy", "React Energy", "Windstorm", "Flygon ex"])
    agent = make_agent("greedy:fast_mentor_discard=1,priority_discards=1")
    agent.evaluate = lambda pos: float("Windstorm" in pos.me.discard)
    game.step(game.pending.find(kind="play_trainer", card=MENTOR))
    assert _step(game, agent)["card"] == "React Energy"


def test_fast_mentor_breaks_ties_in_hand_order_and_leaves_other_supporters_alone():
    agent = make_agent("greedy:fast_mentor_discard=1")
    agent.evaluate = lambda pos: 0.0
    game = _game(MENTOR, "Super Scoop Up", "Windstorm")
    game.step(game.pending.find(kind="play_trainer", card=MENTOR))
    assert _step(game, agent)["card"] == "Super Scoop Up"
    game = _flygon_hand("flygon_ex", ["Holon Researcher", "Flygon ex", "Windstorm"])
    game.step(game.pending.find(kind="play_trainer", card="Holon Researcher"))
    agent.end_of_turn_value = lambda pos: float("Flygon ex" in pos.me.discard)
    assert _step(game, agent)["card"] == "Flygon ex"
