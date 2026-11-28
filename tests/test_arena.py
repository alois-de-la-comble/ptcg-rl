import pytest

from ptcg_rl.agents import RandomAgent, make_agent
from ptcg_rl.arena import play_game, play_match, summarize
from ptcg_rl.engine import Game, observe


def test_observation_options_describe_the_choices_without_internal_payload():
    game = Game(seed=3)
    while game.pending.kind != "main":
        game.step(0)
    decision = observe(game, game.pending.player)["decision"]
    assert decision["kind"] == "main"
    assert decision["options"][-1] == {"kind": "end_turn", "label": "End turn", "card": None, "target": None}
    assert all(set(option) == {"kind", "label", "card", "target"} for option in decision["options"])


def test_random_agent_games_are_reproducible_from_the_seed():
    first = play_game([RandomAgent(), RandomAgent()], seed=11)
    again = play_game([RandomAgent(seed=99), RandomAgent(seed=7)], seed=11)  # reseeded at start_game
    other = play_game([RandomAgent(), RandomAgent()], seed=12)
    assert first.done and first.history == again.history
    assert (first.winner, first.end_reason) == (again.winner, again.end_reason)
    assert first.history != other.history


def test_match_swaps_seats_and_does_not_depend_on_workers():
    sequential = play_match(["random", "random"], 12, first_seed=100, workers=1, chunk_size=5)
    parallel = play_match(["random", "random"], 12, first_seed=100, workers=2, chunk_size=5)
    assert sequential == parallel
    assert [record.seed for record in sequential] == list(range(100, 112))
    assert [record.seats for record in sequential[:2]] == [("A", "B"), ("B", "A")]
    for record in sequential:
        assert record.winner in ("A", "B", None)
        assert record.first in ("A", "B")
        assert record.decisions > 0 and record.turns > 0


def test_summary_counts_every_game():
    records = play_match(["random", "random"], 20, workers=1)
    report = summarize(records, ["random", "random"])
    assert report.startswith("20 games")
    winners = [record.winner for record in records]
    assert f"A wins {winners.count('A'):>6}" in report
    assert f"draws  {winners.count(None):>6}" in report


def test_unknown_agent_name():
    with pytest.raises(ValueError, match="unknown agent"):
        make_agent("alphazero")
