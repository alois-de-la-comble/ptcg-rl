"""Short version of scripts/fuzz.py, run with the test suite."""

import random

from ptcg_rl.engine import Game, check_invariants


def test_random_games_keep_invariants():
    for seed in range(300):
        game = Game(seed=seed, keep_log=False)
        rng = random.Random(seed)
        while not game.done:
            check_invariants(game)
            game.step(rng.randrange(len(game.pending.options)))
        assert game.end_reason is not None
