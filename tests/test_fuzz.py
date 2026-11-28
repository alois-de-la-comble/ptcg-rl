"""Short version of scripts/fuzz.py, run with the test suite."""

import random

from ptcg_rl.engine import Game, check_invariants


def test_random_games_keep_invariants():
    for seed in range(300):
        g = Game(seed=seed, keep_log=False)
        rng = random.Random(seed)
        while not g.done:
            check_invariants(g)
            g.step(rng.randrange(len(g.pending.options)))
        assert g.end_reason is not None
