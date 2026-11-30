"""Live greedy with one setting changed, against a frozen greedy (greedy_v2 by default), on the same seeds.

    uv run python scripts/sweep_mirror.py                        # the default list of variants
    uv run python scripts/sweep_mirror.py "" gamma=0.7 horizon=4  # "" is the control (no change)
    GAMES=1000 uv run python scripts/sweep_mirror.py horizon=4
    OPPONENT=greedy_v1 uv run python scripts/sweep_mirror.py ""   # against the first heuristic
    OPPONENT=greedy_v2:plan_depth=0 uv run python scripts/sweep_mirror.py plan_depth=0  # both without the plan
"""
import os
import statistics
import sys
import time
from ptcg_rl.arena import play_match

GAMES = int(os.environ.get("GAMES", 400))
OPPONENT = os.environ.get("OPPONENT", "greedy_v2")
WORKERS = os.cpu_count()
VARIANTS = sys.argv[1:] or [
    "", "hand=0.05", "hand=0.2", "prizes=0.5", "prizes=2", "board=0.5", "board=2",
    "gamma=0.3", "gamma=0.7", "horizon=2", "horizon=4", "energy_left=4", "energy_left=16",
    "copy_discount=0.25", "copy_discount=1", "need_penalty=5", "need_penalty=20", "low_deck=0", "low_deck=15",
    "points_floor=5",
]

if __name__ == "__main__":
    print(f"{GAMES} games per line against {OPPONENT}, {WORKERS} workers", flush=True)
    print(f"{'variant':<22} win%    ±    prizes for/against  turns  deck outs", flush=True)
    for variant in VARIANTS:
        spec = "greedy" + (":" + variant if variant else "")
        started = time.perf_counter()
        records = play_match([spec, OPPONENT], GAMES, workers=WORKERS)
        decided = [record for record in records if record.winner is not None]
        rate = sum(record.winner == "A" for record in decided) / len(decided)
        margin = 1.96 * (rate * (1 - rate) / len(decided)) ** 0.5
        prizes_for = statistics.mean(record.prizes_taken[0] for record in records)
        prizes_against = statistics.mean(record.prizes_taken[1] for record in records)
        turns = statistics.mean(record.turns for record in records)
        deck_outs = sum(record.end_reason == "deck out" for record in records)
        print(f"{variant or '(control)':<22} {100 * rate:5.1f}  {100 * margin:4.1f}   {prizes_for:4.2f} / {prizes_against:4.2f}   {turns:5.1f}  {deck_outs:5d}   ({time.perf_counter() - started:.0f}s)", flush=True)
