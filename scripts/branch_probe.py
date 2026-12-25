"""Which positions teach the most when we branch from them? An offline measurement.

    uv run python scripts/branch_probe.py --model alois-destiny-mirror-v1 --games 100 --states 25 --rollouts 64

1. Self-play `--games` games with the network and score every decision (ptcg_rl/rl/branch.py): the
   policy's entropy, and a one-step lookahead (the value after each option, after one redeal).
2. Each selection strategy picks `--states` positions: at random, by entropy, by stakes (how far apart
   the lookahead puts the options), by lookahead regret (what the policy gives up by its own value head);
   the "open" variants only pick games still open (|V| < 0.8).
3. From each position, the policy's top `--options` options and the lookahead's favourite are each played
   `--rollouts` times, with the hidden cards dealt again and common random numbers.
4. The signal of a position is the held-out gain: the option that wins most on the even rollouts, minus
   the policy's favourite, both measured on the odd rollouts. Choosing and measuring on the same
   rollouts would favour noise (the winner's curse).

Prints a table per strategy and writes every position to `--out` (jsonl).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from ptcg_rl.rl.branch import Scored, add_lookahead, option_outcomes, self_play
from ptcg_rl.rl.network import PolicyValueNet

OPEN = 0.8  # a game is still open while |V| is below this
# name: (score, open games only). None picks at random.
STRATEGIES = {
    "random": (None, False),
    "entropy": (lambda item: item.entropy, False),
    "stakes": (lambda item: item.stakes, False),
    "lookahead regret": (lambda item: item.lookahead_regret, False),
    "open, random": (None, True),
    "open, entropy": (lambda item: item.entropy, True),
    "open, regret": (lambda item: item.lookahead_regret, True),
}


def load(args) -> PolicyValueNet:
    if args.checkpoint:
        net = PolicyValueNet.from_checkpoint(torch.load(args.checkpoint, map_location="cpu"))
    else:
        from ptcg_rl.rl.hub import load_net

        net = load_net(args.model)
    return net.to(args.device).eval()


def choose(scored: list[Scored], strategy: str, count: int, rng: random.Random) -> list[Scored]:
    key, open_only = STRATEGIES[strategy]
    if open_only:
        scored = [item for item in scored if abs(item.value) < OPEN]
    if key is None:
        return rng.sample(scored, min(count, len(scored)))
    return sorted(scored, key=key, reverse=True)[:count]


def measure(net, item: Scored, args, seed: int) -> dict:
    by_policy = list(np.argsort(-item.probabilities)[: args.options])
    favourite_lookahead = int(np.argmax(item.lookahead))
    options = by_policy + ([favourite_lookahead] if favourite_lookahead not in by_policy else [])
    outcomes = option_outcomes(net, item.position, options, args.rollouts, seed=seed, horizon=args.horizon, device=args.device)
    even, odd = outcomes[:, 0::2].mean(axis=1), outcomes[:, 1::2].mean(axis=1)
    q = outcomes.mean(axis=1)
    # Differences with the policy's favourite (row 0): common random numbers shrink their spread.
    differences = outcomes - outcomes[0]
    weights = item.probabilities[options] / item.probabilities[options].sum()
    best_even = int(np.argmax(even))
    return {
        "seed": item.position.seed,
        "history": list(item.position.history),
        "player": item.player,
        "turn": item.turn,
        "kind": item.kind,
        "source": item.source,
        "value": item.value,
        "entropy": item.entropy,
        "stakes": item.stakes,
        "lookahead_regret": item.lookahead_regret,
        "options": [item.labels[o] for o in options],
        "policy": [float(item.probabilities[o]) for o in options],
        "lookahead": [float(item.lookahead[o]) for o in options],
        "q": q.tolist(),
        "q_minus_favourite_se": (differences.std(axis=1, ddof=1) / np.sqrt(args.rollouts)).tolist(),
        "rollout_best": item.labels[options[int(np.argmax(q))]],
        "changed": int(np.argmax(q)) != 0,
        "regret": float(q.max() - weights @ q),
        "heldout_gain": float(odd[best_even] - odd[0]),
    }


def summary(rows: list[dict]) -> str:
    gains = np.array([row["heldout_gain"] for row in rows])
    regrets = np.array([row["regret"] for row in rows])
    se = gains.std(ddof=1) / np.sqrt(len(gains)) if len(gains) > 1 else float("nan")
    return (
        f"{len(rows):4d} positions | held-out gain {gains.mean():+.3f} ± {se:.3f} | regret {regrets.mean():.3f} | "
        f"policy's favourite beaten {np.mean([row['changed'] for row in rows]):.0%} | "
        f"|V| {np.mean([abs(row['value']) for row in rows]):.2f}"
    )


def spearman(x, y) -> float:
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="alois-destiny-mirror-v1", help="a model of data/models.json")
    parser.add_argument("--checkpoint", help="a checkpoint file instead of --model")
    parser.add_argument("--games", type=int, default=100, help="self-play games to choose positions from")
    parser.add_argument("--states", type=int, default=25, help="positions per strategy")
    parser.add_argument("--options", type=int, default=3, help="the policy's top options to play out")
    parser.add_argument("--rollouts", type=int, default=64, help="rollouts per option (even and odd halves)")
    parser.add_argument("--horizon", type=int, default=None, help="stop rollouts after this many turns and read V")
    parser.add_argument("--seed", type=int, default=10_000, help="first self-play seed")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default="runs/branch-probe.jsonl")
    args = parser.parse_args()
    net = load(args)

    started = time.perf_counter()
    scored = self_play(net, range(args.seed, args.seed + args.games), device=args.device)
    candidates = [item for item in scored if item.branchable]
    print(f"self-play: {args.games} games, {len(scored)} decisions with a choice, {len(candidates)} branchable "
          f"({time.perf_counter() - started:.0f}s)")
    started = time.perf_counter()
    add_lookahead(net, candidates, device=args.device)
    print(f"lookahead: {sum(len(item.labels) for item in candidates)} options ({time.perf_counter() - started:.0f}s)")

    rng = random.Random(0)
    measured: dict[tuple, dict] = {}
    results: dict[str, list[dict]] = {}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as file:
        for strategy in STRATEGIES:
            started = time.perf_counter()
            rows = []
            for item in choose(candidates, strategy, args.states, rng):
                key = (item.position.seed, item.position.history)
                if key not in measured:
                    measured[key] = measure(net, item, args, seed=len(measured))
                    file.write(json.dumps(measured[key]) + "\n")
                    file.flush()
                rows.append(measured[key])
            results[strategy] = rows
            print(f"{strategy:>17}: {summary(rows)} ({time.perf_counter() - started:.0f}s)")

    every = list(measured.values())
    gains = [row["heldout_gain"] for row in every]
    print(f"\nover the {len(every)} distinct positions, rank correlation with the held-out gain:")
    for name in ("entropy", "stakes", "lookahead_regret", "value"):
        values = [abs(row[name]) if name == "value" else row[name] for row in every]
        print(f"  {name:>17}: {spearman(values, gains):+.2f}")
    print(f"positions written to {out}")


if __name__ == "__main__":
    main()
