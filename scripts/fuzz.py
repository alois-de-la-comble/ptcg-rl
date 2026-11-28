"""Play many games with uniformly random choices and check invariants after every decision.

    uv run python scripts/fuzz.py --games 100000 --workers 8

A failure prints the seed and the end of the game log; replay it with --seed.
"""

from __future__ import annotations

import argparse
import collections
import multiprocessing as mp
import random
import time
import traceback

from ptcg_rl.engine import Game, check_invariants

CHUNK_SIZE = 500  # games per worker task


def play_randomly(game: Game, seed: int) -> int:
    """Answer every decision at random until the game ends; returns the number of decisions."""
    rng = random.Random(seed + 10**9)
    decisions = 0
    while not game.done:
        check_invariants(game)
        game.step(rng.randrange(len(game.pending.options)))
        decisions += 1
    return decisions


def empty_totals() -> dict:
    return {"games": 0, "steps": 0, "turns": 0, "reasons": collections.Counter(), "winners": collections.Counter(), "errors": []}


def run_chunk(seeds: range) -> dict:
    totals = empty_totals()
    for seed in seeds:
        try:
            game = Game(seed=seed, keep_log=False)
            decisions = play_randomly(game, seed)
        except Exception:
            totals["errors"].append((seed, traceback.format_exc()))
            continue
        totals["games"] += 1
        totals["steps"] += decisions
        totals["turns"] += game.turn
        totals["reasons"][game.end_reason] += 1
        totals["winners"][game.winner] += 1
    return totals


def replay(seed: int) -> None:
    """Replay one game and print its log, even if it fails."""
    game = Game(seed=seed)
    try:
        play_randomly(game, seed)
    finally:
        print("\n".join(game.log))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=mp.cpu_count())
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--seed", type=int, help="replay one game and print its log")
    args = parser.parse_args()

    if args.seed is not None:
        replay(args.seed)
        return

    end = args.start + args.games
    chunks = [range(first, min(first + CHUNK_SIZE, end)) for first in range(args.start, end, CHUNK_SIZE)]
    started = time.time()
    totals = empty_totals()
    with mp.Pool(args.workers) as pool:
        for chunk_totals in pool.imap_unordered(run_chunk, chunks):
            for key in ("games", "steps", "turns"):
                totals[key] += chunk_totals[key]
            totals["reasons"].update(chunk_totals["reasons"])
            totals["winners"].update(chunk_totals["winners"])
            totals["errors"].extend(chunk_totals["errors"])
    elapsed = time.time() - started
    games = max(totals["games"], 1)
    print(f"{totals['games']} games OK, {len(totals['errors'])} errors, {elapsed:.0f}s with {args.workers} workers")
    print(f"throughput: {totals['games'] / elapsed:.0f} games/s, {totals['steps'] / elapsed:.0f} decisions/s "
          f"({totals['games'] / elapsed / args.workers:.0f} games/s per worker)")
    print(f"average: {totals['turns'] / games:.1f} turns, {totals['steps'] / games:.1f} decisions per game")
    print(f"end reasons: {dict(totals['reasons'])}")
    print(f"winners: {dict(totals['winners'])}")
    for seed, error in totals["errors"][:5]:
        print(f"--- seed {seed} ---\n{error}")


if __name__ == "__main__":
    main()
