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


def play(seed: int, keep_log: bool = False) -> tuple[int | None, str, int, int]:
    g = Game(seed=seed, keep_log=keep_log)
    rng = random.Random(seed + 10**9)
    steps = 0
    while not g.done:
        check_invariants(g)
        g.step(rng.randrange(len(g.pending.options)))
        steps += 1
    return g.winner, g.end_reason, g.turn, steps


def run_chunk(seeds: range) -> dict:
    out = {"games": 0, "steps": 0, "turns": 0, "reasons": collections.Counter(), "winners": collections.Counter(), "errors": []}
    for s in seeds:
        try:
            winner, reason, turns, steps = play(s)
        except Exception:
            out["errors"].append((s, traceback.format_exc()))
            continue
        out["games"] += 1
        out["steps"] += steps
        out["turns"] += turns
        out["reasons"][reason] += 1
        out["winners"][winner] += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=10_000)
    ap.add_argument("--workers", type=int, default=mp.cpu_count())
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--seed", type=int, help="replay one game and print its log")
    args = ap.parse_args()

    if args.seed is not None:
        g = Game(seed=args.seed)
        rng = random.Random(args.seed + 10**9)
        try:
            while not g.done:
                check_invariants(g)
                g.step(rng.randrange(len(g.pending.options)))
        finally:
            print("\n".join(g.log))
        return

    chunk = 500
    chunks = [range(s, min(s + chunk, args.start + args.games)) for s in range(args.start, args.start + args.games, chunk)]
    t0 = time.time()
    total = {"games": 0, "steps": 0, "turns": 0, "reasons": collections.Counter(), "winners": collections.Counter(), "errors": []}
    with mp.Pool(args.workers) as pool:
        for r in pool.imap_unordered(run_chunk, chunks):
            for k in ("games", "steps", "turns"):
                total[k] += r[k]
            total["reasons"].update(r["reasons"])
            total["winners"].update(r["winners"])
            total["errors"].extend(r["errors"])
    dt = time.time() - t0
    n = max(total["games"], 1)
    print(f"{total['games']} games OK, {len(total['errors'])} errors, {dt:.0f}s with {args.workers} workers")
    print(f"throughput: {total['games'] / dt:.0f} games/s, {total['steps'] / dt:.0f} decisions/s "
          f"({total['games'] / dt / args.workers:.0f} games/s per worker)")
    print(f"average: {total['turns'] / n:.1f} turns, {total['steps'] / n:.1f} decisions per game")
    print(f"end reasons: {dict(total['reasons'])}")
    print(f"winners: {dict(total['winners'])}")
    for seed, tb in total["errors"][:5]:
        print(f"--- seed {seed} ---\n{tb}")


if __name__ == "__main__":
    main()
