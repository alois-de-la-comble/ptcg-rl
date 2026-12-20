"""Warm start: record greedy's games, then teach the network to play like greedy (ptcg_rl/rl/clone.py).

    uv run python scripts/clone.py record --data runs/greedy-games --games 10000 --workers 8
    uv run python scripts/clone.py record --config configs/matchups.json --data runs/mixed-games
    uv run python scripts/clone.py fit --data runs/greedy-games --run runs/clone
    uv run python scripts/train.py --run runs/warm --init runs/clone/latest.pt

`record` can be stopped and started again: shards already written are kept. `fit` trains on every
shard in the directory and ends with evaluation games against greedy without its turn plan.
"""

from __future__ import annotations

import argparse

from ptcg_rl.engine.decks import matchup_argument
from ptcg_rl.rl.clone import CloneConfig, RecordConfig, clone, record_teacher_games
from ptcg_rl.rl.matchups import matchups_argument
from ptcg_rl.rl.network import NetConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    record, defaults = commands.add_parser("record", help="play and save the teacher's games"), RecordConfig()
    record.add_argument("--data", default=defaults.data_dir, help="directory of the shards")
    record.add_argument("--config", type=matchups_argument, metavar="FILE", help="JSON list of games, see configs/matchups.json")
    record.add_argument("--teacher", help='agent spec, e.g. "greedy:plan_depth=2" (default depth 1)')
    record.add_argument("--matchup", type=matchup_argument, metavar="DECK:AGAINST",
                        help="seat 0 and seat 1 decks for recording (default absolutions:absolutions)")
    record.add_argument("--games", type=int, default=defaults.games)
    record.add_argument("--shard-games", type=int, default=defaults.shard_games)
    record.add_argument("--workers", type=int, default=defaults.workers)

    fit, clone_defaults, net = commands.add_parser("fit", help="train the network on the recorded games"), CloneConfig(), NetConfig()
    fit.add_argument("--data", default=clone_defaults.data_dir)
    fit.add_argument("--config", type=matchups_argument, metavar="FILE", help="check the list against record.json (inferred by default)")
    fit.add_argument("--run", default=clone_defaults.run_dir, help="directory of the cloned network")
    fit.add_argument("--epochs", type=int, default=clone_defaults.epochs)
    fit.add_argument("--minibatch", type=int, default=clone_defaults.minibatch)
    fit.add_argument("--learning-rate", type=float, default=clone_defaults.learning_rate)
    fit.add_argument("--width", type=int, default=net.width)
    fit.add_argument("--layers", type=int, default=net.layers)
    fit.add_argument("--device", default=clone_defaults.device, help="auto, cuda, cpu or mps")
    fit.add_argument("--workers", type=int, default=clone_defaults.workers, help="processes for the evaluation games")
    fit.add_argument("--eval-games", type=int, default=clone_defaults.eval_games, help="0 to skip the evaluation")
    fit.add_argument("--eval-opponent", action="append", help=f"repeatable (default: {', '.join(clone_defaults.eval_opponents)})")
    args = parser.parse_args()

    if args.command == "record":
        if args.config and (args.matchup or args.teacher):
            parser.error("--config replaces --matchup and --teacher")
        record_teacher_games(
            RecordConfig(data_dir=args.data, teacher=args.teacher or defaults.teacher, matchup=args.matchup or defaults.matchup,
                         matchups=args.config, games=args.games, shard_games=args.shard_games, workers=args.workers)
        )
    else:
        clone(
            CloneConfig(
                data_dir=args.data,
                matchups=args.config,
                run_dir=args.run,
                net=NetConfig(width=args.width, layers=args.layers),
                epochs=args.epochs,
                minibatch=args.minibatch,
                learning_rate=args.learning_rate,
                workers=args.workers,
                eval_games=args.eval_games,
                eval_opponents=tuple(args.eval_opponent or clone_defaults.eval_opponents),
                device=args.device,
            )
        )


if __name__ == "__main__":
    main()
