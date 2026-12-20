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
