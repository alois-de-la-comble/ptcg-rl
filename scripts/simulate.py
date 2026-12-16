"""Play a match between two agents and print statistics.

    uv run python scripts/simulate.py --games 10000 --workers 8
    uv run python scripts/simulate.py --agents random random --games 1000 --first-seed 5000
    uv run python scripts/simulate.py --show 42          # print the log of the game on seed 42
    uv run python scripts/simulate.py --agents greedy random --matchup absolutions:absolutions   # A's deck, then B's

Same arguments, same results: every game depends only on its seed.
"""

from __future__ import annotations

import argparse
import multiprocessing
import time

from ptcg_rl.agents import AGENTS, make_agent
from ptcg_rl.arena import play_game, play_match, summarize
from ptcg_rl.engine import load_deck
from ptcg_rl.engine.decks import MIRROR, matchup_argument


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agents", nargs=2, default=["random", "random"], metavar="AGENT",
                        help=f"agents A and B, among: {', '.join(AGENTS)}; parameters after a colon, e.g. greedy:hand=0.5")
    parser.add_argument("--games", type=int, default=10_000)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=multiprocessing.cpu_count())
    parser.add_argument("--no-swap", action="store_true", help="A always sits in seat 0")
    parser.add_argument("--show", type=int, metavar="SEED", help="play one game (A in seat 0) and print its log")
    parser.add_argument("--matchup", type=matchup_argument, default=MIRROR, metavar="DECK:AGAINST",
                        help="the deck of A, then the deck of B (data/decks/<name>.json); default: absolutions:absolutions")
    args = parser.parse_args()
    for spec in args.agents:
        make_agent(spec)  # fail early on an unknown agent or parameter

    if args.show is not None:
        decks = (load_deck(args.matchup[0]), load_deck(args.matchup[1]))
        game = play_game([make_agent(name) for name in args.agents], args.show, decks=decks, keep_log=True)
        print("\n".join(game.log))
        return

    started = time.perf_counter()
    records = play_match(args.agents, args.games, first_seed=args.first_seed, workers=args.workers, swap_seats=not args.no_swap, matchup=args.matchup)
    elapsed = time.perf_counter() - started
    print(summarize(records, args.agents))
    decisions = sum(record.decisions for record in records)
    print(f"throughput: {len(records) / elapsed:.0f} games/s, {decisions / elapsed:.0f} decisions/s "
          f"with {args.workers} workers ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
