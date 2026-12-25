"""Generate a playable pack from a PyTorch checkpoint, separately from training."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from .branch import add_lookahead, option_outcomes, self_play
from .network import PolicyValueNet
from .puzzles import ROOT, TOLERANCE, load

COUNT = 5


@torch.inference_mode()
def mine(net: PolicyValueNet, seed: int, rollouts: int) -> list[dict]:
    """Try up to three batches of ten games. Score every legal option of each shortlisted decision."""
    net.eval()
    excluded = {puzzle.seed for puzzle in load()}
    puzzles = []
    for start in range(seed, seed + 30, 10):
        seeds = [i for i in range(start, start + 10) if i not in excluded]
        candidates = [
            item for item in self_play(net, seeds)
            if item.branchable and 2 <= len(item.labels) <= 5 and len(set(item.labels)) == len(item.labels)
        ]
        add_lookahead(net, candidates, seed=start)
        # One candidate per game keeps the puzzles distinct and bounds the expensive full rollouts.
        seen = set()
        for item in sorted(candidates, key=lambda x: x.lookahead_regret, reverse=True):
            position = item.position
            if position.seed in seen:
                continue
            seen.add(position.seed)
            options = range(len(item.labels))
            outcomes = option_outcomes(net, position, options, rollouts, seed=position.seed)
            q = outcomes.mean(axis=1)
            best, second = sorted(q, reverse=True)[:2]
            if best - second <= TOLERANCE:
                continue
            puzzles.append({
                "seed": position.seed, "history": position.history, "human": item.player,
                "labels": item.labels, "q": q.tolist(), "policy": int(np.argmax(item.probabilities)),
            })
            print(f"Puzzle {len(puzzles)}/{COUNT} ready", flush=True)
            if len(puzzles) == COUNT:
                return puzzles
    raise ValueError(f"Only {len(puzzles)} distinct puzzles found. Try another --seed or checkpoint.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["puzzles"])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0, help="first self-play game")
    parser.add_argument("--rollouts", type=int, default=128, help="paired simulations per legal move")
    parser.add_argument("--out", type=Path, default=Path("runs/puzzles.json"))
    parser.add_argument("--no-play", action="store_true", help="save the pack without starting the browser game")
    args = parser.parse_args()
    if args.seed < 0 or args.rollouts < 1:
        parser.error("use a non-negative seed and a positive rollout count")
    if args.out.suffix != ".json" or args.out.resolve().is_relative_to(ROOT / "data"):
        parser.error("save to a .json file outside data/ to keep the evaluation set separate")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    net = PolicyValueNet.from_checkpoint(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    try:
        puzzles = mine(net, args.seed, args.rollouts)
    except ValueError as error:
        parser.error(str(error))
    pack = {"checkpoint": args.checkpoint.name, "seed": args.seed, "rollouts": args.rollouts, "puzzles": puzzles}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(pack, indent=2) + "\n")
    print(f"Saved {args.out}", flush=True)
    if not args.no_play:
        subprocess.run([sys.executable, ROOT / "scripts/play.py", "--puzzles", args.out, "--port", "0"], check=True)


if __name__ == "__main__":
    main()
