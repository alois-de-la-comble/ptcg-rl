"""Score a single checkpoint or the last PPO evaluations against published Absolutions V1."""

import argparse
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path
from statistics import mean, stdev

import torch

from ptcg_rl.rl.hub import load_net
from ptcg_rl.rl.network import PolicyValueNet
from ptcg_rl.rl.retention import DEFAULT_LIMIT
from ptcg_rl.rl.workers import CollectConfig, Collectors, DuelTask, OpponentMix

REFERENCE = "alois-destiny-mirror-v1"
MIRROR = ("absolutions", "absolutions")


def select_checkpoints(run: Path, last: int, all_saves: bool = False) -> list[tuple[int, Path]]:
    """Freeze the window once. PPO flushes each metrics row after writing the checkpoint."""
    if last < 1:
        raise ValueError("--last must be positive")
    iterations = set()
    with (run / "metrics.jsonl").open() as metrics:
        for line in metrics:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if not line.endswith("\n"):  # A live run may still be writing the final row.
                    break
                raise
            if all_saves or "champion_score" in row:
                iterations.add(row["iteration"])
    if all_saves:
        saves = {p.name for p in run.glob("iteration_*.pt")}
        iterations = {i for i in iterations if f"iteration_{i:06d}.pt" in saves}
    if len(iterations) < last:
        kind = "saved checkpoints" if all_saves else "champion evaluations"
        raise ValueError(f"Only {len(iterations)} completed {kind} in {run}, need {last}. Wait or reduce --last.")
    selected = [(i, run / f"iteration_{i:06d}.pt") for i in sorted(iterations)[-last:]]
    for _, path in selected:
        if not path.is_file():
            raise ValueError(f"Missing checkpoint for a selected evaluation: {path}")
    return selected


def deal_scores(pairs):
    # Each outcome is +1, 0 or -1 from the candidate's perspective.
    return [0.5 + (a + b) / 4 for _, a, b in pairs]


def score_report(scores):
    score = mean(scores)
    margin = 1.96 * stdev(scores) / math.sqrt(len(scores))
    return {"score": score, "paired_95pct_interval": [max(0, score - margin), min(1, score + margin)]}


def summarize(pairs):
    outcomes = [outcome for _, a, b in pairs for outcome in (a, b)]
    return {
        "games": len(outcomes), "wins": outcomes.count(1), "draws": outcomes.count(0),
        "losses": outcomes.count(-1), **score_report(deal_scores(pairs)),
    }


def summarize_window(scores_by_checkpoint):
    # Columns are shared deals. Repeating a checkpoint must not narrow the interval.
    per_deal = [mean(column) for column in zip(*scores_by_checkpoint, strict=True)]
    scores = [mean(row) for row in scores_by_checkpoint]
    return {
        **score_report(per_deal),
        "games": 2 * len(per_deal) * len(scores),
        "checkpoint_score_min": min(scores),
        "checkpoint_score_max": max(scores),
        "checkpoint_score_std": stdev(scores) if len(scores) > 1 else None,
    }


def evaluate(path, reference, collectors, first_seed, deals):
    candidate = PolicyValueNet.from_checkpoint(torch.load(path, map_location="cpu", weights_only=True))
    if candidate.config != reference.config:
        raise ValueError(f"{path} requires the same architecture as the published model")
    task = DuelTask(candidate.state_dict(), reference.state_dict(), first_seed, deals, collectors.count, MIRROR)
    pairs = sorted(pair for chunk in collectors.run(task) for pair in chunk)
    if len(pairs) != deals or any(seed != first_seed + i for i, (seed, _, _) in enumerate(pairs)):
        raise RuntimeError(f"Incomplete or mismatched paired evaluation for {path}")
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("checkpoint", type=Path, nargs="?", help="single .pt file")
    source.add_argument("--run", type=Path, help="PPO directory containing metrics.jsonl and iteration_*.pt")
    parser.add_argument("--last", type=int, help="number of completed champion evaluations (default 10)")
    parser.add_argument("--all-saves", action="store_true", help="include intermediate saves in the last N")
    parser.add_argument("--deals", type=int, help="shared deals (default 1000 for --run, 2000 for a single file)")
    parser.add_argument("--first-seed", type=int, default=4 * 10**15)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.deals is None:
        args.deals = 1000 if args.run else 2000
    if args.deals < 2 or args.workers < 0:
        parser.error("Use at least two deals and a nonnegative worker count")
    if args.run:
        try:
            selected = select_checkpoints(args.run, DEFAULT_LIMIT if args.last is None else args.last, args.all_saves)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        print("Selected iterations:", *(i for i, _ in selected), file=sys.stderr)
    elif args.last is not None or args.all_saves:
        parser.error("--last and --all-saves require --run")
    elif not args.checkpoint.is_file():
        parser.error(f"Missing checkpoint: {args.checkpoint}")
    else:
        selected = [(None, args.checkpoint)]

    if args.run:
        # A live PPO run may retire the oldest files during the reference download or duels.
        with tempfile.TemporaryDirectory() as directory:
            frozen = Path(directory)
            for _, path in selected:
                shutil.copyfile(path, frozen / path.name)
            compare(args, selected, frozen)
    else:
        compare(args, selected)


def compare(args, selected, frozen=None):
    reference = load_net(REFERENCE)
    report = {"reference": REFERENCE, "deals": args.deals, "first_seed": args.first_seed}
    rows, scores = [], []
    with Collectors(args.workers, CollectConfig(reference.config, OpponentMix())) as collectors:
        for iteration, path in selected:
            candidate = frozen / path.name if frozen else path
            pairs = evaluate(candidate, reference, collectors, args.first_seed, args.deals)
            result = {"candidate": str(path), **summarize(pairs)}
            if args.run:
                rows.append({"iteration": iteration, **result})
                scores.append(deal_scores(pairs))
                print(f"[{len(rows)}/{len(selected)}] {path.name}  {result['score']:.2%}", file=sys.stderr)
            else:
                report.update(result)
    if args.run:
        report.update(summarize_window(scores), checkpoints=rows,
                      selection="all_saves" if args.all_saves else "champion_evaluations")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
