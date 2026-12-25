"""Score an Absolutions checkpoint against the published main model on paired deals."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

import torch

from ptcg_rl.rl.hub import load_net
from ptcg_rl.rl.network import PolicyValueNet
from ptcg_rl.rl.workers import CollectConfig, Collectors, DuelTask, OpponentMix

REFERENCE = "alois-destiny-mirror-v1"
MIRROR = ("absolutions", "absolutions")


def summarize(pairs):
    # Each outcome is +1, 0 or -1 from the candidate's perspective.
    scores = [0.5 + (a + b) / 4 for _, a, b in pairs]
    outcomes = [outcome for _, a, b in pairs for outcome in (a, b)]
    score = mean(scores)
    margin = 1.96 * stdev(scores) / math.sqrt(len(scores))
    return {
        "games": len(outcomes), "wins": outcomes.count(1), "draws": outcomes.count(0),
        "losses": outcomes.count(-1), "score": score,
        "paired_95pct_interval": [max(0, score - margin), min(1, score + margin)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--deals", type=int, default=2000)
    parser.add_argument("--first-seed", type=int, default=4 * 10**15)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.deals < 2 or args.workers < 0:
        parser.error("Use at least two deals and a nonnegative worker count")
    candidate = PolicyValueNet.from_checkpoint(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    reference = load_net(REFERENCE)
    if candidate.config != reference.config:
        parser.error("The paired evaluator requires the same architecture as the published model")
    config = CollectConfig(candidate.config, OpponentMix())
    with Collectors(args.workers, config) as collectors:
        task = DuelTask(candidate.state_dict(), reference.state_dict(), args.first_seed, args.deals, collectors.count, MIRROR)
        pairs = [pair for chunk in collectors.run(task) for pair in chunk]
    if len(pairs) != args.deals:
        raise RuntimeError("Incomplete paired evaluation")
    report = {"candidate": str(args.checkpoint), "reference": REFERENCE, "deals": args.deals,
              "first_seed": args.first_seed, **summarize(pairs)}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
