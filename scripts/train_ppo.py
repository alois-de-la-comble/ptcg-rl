"""Train with PPO. Use the same JSON as clone.py and train_end_to_end.py, or pass individual flags.

    uv run python scripts/train_ppo.py --config configs/absolutions-flygon.json
    uv run python scripts/train_ppo.py --config configs/absolutions-flygon.json --resume --iterations 2000
    uv run python scripts/train_ppo.py --run runs/first --workers 8
    uv run python scripts/train_ppo.py --run runs/warm --init runs/clone/latest.pt --lr-scheduler plateau

With an experiment root, PPO starts from clone/latest.pt unless train.init is null or --resume is set.
"""

from ptcg_rl.rl.cli import parse_cli
from ptcg_rl.rl.train import train


def main() -> None:
    experiment, _ = parse_cli("train_ppo", __doc__)
    train(experiment.train, resume=experiment.resume)


if __name__ == "__main__":
    main()
