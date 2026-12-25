import numpy as np

from ptcg_rl.rl.network import PolicyValueNet
from ptcg_rl.rl.puzzles import Option, Puzzle, Result, load, solve, summary


def test_every_puzzle_still_leads_to_its_decision():
    puzzles = load("absolutions")
    assert puzzles
    for puzzle in puzzles:
        game = puzzle.game()  # raises if an option's label moved
        assert not game.done
        assert puzzle.accepted


def test_readme_pack_replays_and_keeps_the_documented_answers():
    from ptcg_rl.rl.puzzles import ROOT, TOLERANCE
    from ptcg_rl.web.puzzles import PuzzlePack

    pack = PuzzlePack(ROOT / "docs/examples/absolutions-v1.json")
    assert len(pack.items) == 5 and pack.rollouts == 128
    assert {item["seed"] for item in pack.items}.isdisjoint(p.seed for p in load())
    assert sum(not pack.request(i, item["policy"])["correct"] for i, item in enumerate(pack.items)) == 3
    for item in pack.items:
        best, second = sorted(item["q"], reverse=True)[:2]
        assert best - second > TOLERANCE
    answer = pack.request(1, 3)
    assert answer["correct"] and answer["best"].startswith("Eevee") and answer["policy"].startswith("Rayquaza")
    assert pack.items[1]["q"] == [-0.84375, -0.859375, -0.90625, 0.171875]


def test_accepted_options_and_regret():
    puzzle = Puzzle("p", "t", "", 0, (), (Option(0, "a", -0.8), Option(1, "b", 0.8), Option(2, "c", 0.7)))
    assert puzzle.accepted == {1, 2}
    result = Result(puzzle, np.array([0.5, 0.5, 0.0, 0.0]))
    assert result.favourite == 0 and not result.solved
    assert np.isclose(result.accepted_mass, 0.5)
    assert np.isclose(result.regret, 0.8 - 0.0)


def test_solve_runs_on_a_fresh_network():
    puzzles = load("absolutions")
    results = solve(PolicyValueNet(), puzzles)
    s = summary(results)
    assert s["total"] == len(puzzles)
    for result in results:
        assert np.isclose(result.probabilities.sum(), 1.0, atol=1e-4)


def test_mining_requires_a_clear_lead_and_checks_every_move(monkeypatch):
    from types import SimpleNamespace
    from ptcg_rl.rl import create
    from ptcg_rl.rl.branch import Position

    def games(net, seeds):
        return [SimpleNamespace(position=Position(seed, ()), player=1, branchable=True, labels=["a", "b", "c"],
                                probabilities=np.array([0.6, 0.3, 0.1]), lookahead_regret=1) for seed in seeds]

    def outcomes(net, position, options, rollouts, seed):
        assert list(options) == [0, 1, 2] and rollouts == 10
        return np.array([[0.1], [0.2 if seed == 100 else 0.5], [0.0]])

    monkeypatch.setattr(create, "self_play", games)
    monkeypatch.setattr(create, "add_lookahead", lambda *args, **kwargs: None)
    monkeypatch.setattr(create, "option_outcomes", outcomes)
    pack = create.mine(PolicyValueNet(), 100, 10)
    assert [p["seed"] for p in pack] == list(range(101, 106))
    assert all(p["policy"] == 0 and p["q"] == [0.1, 0.5, 0.0] for p in pack)


def test_puzzle_pack_keeps_answers_private_and_replays_both_seats(tmp_path):
    import json
    import pytest
    from ptcg_rl.web.puzzles import PuzzlePack

    items = []
    for puzzle in load():
        decision = puzzle.game().pending
        labels = [o.label for o in decision.options]
        items.append({"seed": puzzle.seed, "human": decision.player, "history": puzzle.history,
                      "labels": labels, "policy": 0, "q": [0.0, 1.0] + [-1.0] * (len(labels) - 2)})
    path = tmp_path / "puzzles.json"
    path.write_text(json.dumps({"checkpoint": "test.pt", "rollouts": 128, "puzzles": items}))
    pack = PuzzlePack(path)
    assert {v["human"] for v in pack.views} == {0, 1}
    for number, item in enumerate(items):
        view = pack.request(number, None)
        assert not view["reveal"] and view["players"][1 - view["human"]]["hand"] is None
        assert "q" not in view and "policy" not in view
        wrong = pack.request(number, 0)
        assert not wrong["correct"] and wrong["policy"] == item["labels"][0]
        assert wrong["best"] == item["labels"][1] and pack.request(number, 1)["correct"]
        assert view == pack.request(number, None)
    for number, choice in [(-1, None), (0, -1), (0, 1000)]:
        with pytest.raises(ValueError):
            pack.request(number, choice)
