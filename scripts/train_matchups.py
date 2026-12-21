"""Record the configured teachers, fit one network and start PPO from its checkpoint."""

import argparse
from dataclasses import replace
from pathlib import Path

from ptcg_rl.rl.clone import CloneConfig, RecordConfig, clone, record_teacher_games
from ptcg_rl.rl.matchups import matchups_argument
from ptcg_rl.rl.network import NetConfig
from ptcg_rl.rl.train import TrainConfig, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=matchups_argument, required=True, metavar="FILE")
    parser.add_argument("--run", type=Path, required=True, help="parent of games/, clone/ and ppo/")
    parser.add_argument("--smoke", action="store_true", help="12 games, one CPU epoch and one PPO update")
    args = parser.parse_args()
    games, fitted, ppo = (args.run / stage for stage in ("games", "clone", "ppo"))
    if (fitted / "latest.pt").exists() or (ppo / "latest.pt").exists():
        parser.error("Checkpoint already exists. Use scripts/train.py --init or --resume, or choose another --run.")

    record = RecordConfig(data_dir=str(games), matchups=args.config)
    fit = CloneConfig(data_dir=str(games), run_dir=str(fitted), matchups=args.config)
    # PPO inherits the ordered matchups and network dimensions from this clone.
    learn = TrainConfig(run_dir=str(ppo), init=str(fitted / "latest.pt"))
    if args.smoke:
        record = replace(record, games=12, shard_games=1, workers=3)
        fit = replace(fit, net=NetConfig(width=32, layers=1), epochs=1, workers=0, device="cpu", eval_games=2)
        learn = replace(
            learn, device="cpu", iterations=1, workers=0, games_in_flight=16,
            decisions_per_iteration=2048, eval_games=2, ppo=replace(learn.ppo, epochs=1, minibatch=256),
        )

    record_teacher_games(record)
    clone(fit)
    train(learn)


if __name__ == "__main__":
    main()
