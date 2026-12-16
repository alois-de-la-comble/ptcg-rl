"""Single-process engine throughput, with uniformly random choices.

    uv run python scripts/bench.py --games 2000
    uv run python scripts/bench.py --games 500 --mode training --profile
    uv run python scripts/bench.py --matchup absolutions:absolutions   # deck of seat 0, then of seat 1

Two modes:
- training: what the RL loop does (keep_log=False, observe() for the deciding player at every decision);
- fuzz: what scripts/fuzz.py does (keep_log=False, check_invariants() before every decision).
"""

from __future__ import annotations

import argparse
import cProfile
import pstats
import random
import time

from ptcg_rl.engine import Game, check_invariants, load_deck, observe
from ptcg_rl.engine.decks import MIRROR, matchup_argument

MATCHUP = MIRROR  # set by --matchup


def new_game(seed: int) -> Game:
    return Game(decks=(load_deck(MATCHUP[0]), load_deck(MATCHUP[1])), seed=seed, keep_log=False)


def play_training_like(seed: int) -> int:
    """Play one game the way the training loop will; returns the number of decisions."""
    game = new_game(seed)
    answer_rng = random.Random(seed + 10**9)
    decisions = 0
    while not game.done:
        decision = game.pending
        observe(game, decision.player)
        game.step(answer_rng.randrange(len(decision.options)))
        decisions += 1
    return decisions


def play_fuzz_like(seed: int) -> int:
    """Play one game the way scripts/fuzz.py does; returns the number of decisions."""
    game = new_game(seed)
    answer_rng = random.Random(seed + 10**9)
    decisions = 0
    while not game.done:
        check_invariants(game)
        game.step(answer_rng.randrange(len(game.pending.options)))
        decisions += 1
    return decisions


MODES = {"training": play_training_like, "fuzz": play_fuzz_like}


def run(mode: str, seeds: range) -> tuple[int, float]:
    """Play every seed; returns (total decisions, elapsed seconds)."""
    play = MODES[mode]
    started = time.perf_counter()
    decisions = sum(play(seed) for seed in seeds)
    return decisions, time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=2000)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--mode", choices=[*MODES, "both"], default="both")
    parser.add_argument("--profile", action="store_true", help="run under cProfile and print the top functions")
    parser.add_argument("--matchup", type=matchup_argument, default=MIRROR, metavar="DECK:AGAINST", help="deck of seat 0, then of seat 1")
    args = parser.parse_args()
    global MATCHUP
    MATCHUP = args.matchup

    seeds = range(args.start, args.start + args.games)
    modes = list(MODES) if args.mode == "both" else [args.mode]
    play_training_like(seeds.start)  # warm-up: loads the card database and registers effects
    for mode in modes:
        if args.profile:
            profiler = cProfile.Profile()
            profiler.enable()
            decisions, elapsed = run(mode, seeds)
            profiler.disable()
            pstats.Stats(profiler).sort_stats("tottime").print_stats(25)
        else:
            decisions, elapsed = run(mode, seeds)
        print(f"{mode:>8}: {args.games} games in {elapsed:.2f}s, {args.games / elapsed:.0f} games/s, {decisions / elapsed:.0f} decisions/s")


if __name__ == "__main__":
    main()
