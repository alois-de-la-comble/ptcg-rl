"""Score models on the puzzles of data/puzzles: positions whose best move was measured by rollouts.

    uv run python scripts/puzzles.py                                   # the default model
    uv run python scripts/puzzles.py --checkpoint runs/x/latest.pt      # one or more checkpoints
"""

import argparse

import torch

from ptcg_rl.rl.network import PolicyValueNet
from ptcg_rl.rl.puzzles import load, solve, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", help="a model of data/models.json (repeatable)")
    parser.add_argument("--checkpoint", action="append", help="a checkpoint file (repeatable)")
    parser.add_argument("--set", default="absolutions", help="a file of data/puzzles, without .json")
    parser.add_argument("--details", action="store_true", help="one line per puzzle")
    args = parser.parse_args()

    nets = []
    for path in args.checkpoint or []:
        nets.append((path, PolicyValueNet.from_checkpoint(torch.load(path, map_location="cpu"))))
    for model in args.model or ([] if args.checkpoint else ["alois-destiny-mirror-v1"]):
        from ptcg_rl.rl.hub import load_net

        nets.append((model, load_net(model)))

    puzzles = load(args.set)
    for name, net in nets:
        results = solve(net, puzzles)
        s = summary(results)
        print(f"{name}: solved {s['solved']}/{s['total']}, mass on good moves {s['accepted_mass']:.2f}, mean regret {s['regret']:.2f}")
        if args.details:
            for result in results:
                puzzle = result.puzzle
                chosen = puzzle.game().pending.options[result.favourite].label
                mark = "ok " if result.solved else "-- "
                print(f"  {mark}{puzzle.name:16} {puzzle.theme:8} p(good)={result.accepted_mass:.2f} regret={result.regret:+.2f}  plays: {chosen}")


if __name__ == "__main__":
    main()
