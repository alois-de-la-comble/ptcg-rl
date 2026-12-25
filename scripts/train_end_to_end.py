"""Record, clone and train with the same JSON accepted by clone.py and train_ppo.py.

    uv run python scripts/train_end_to_end.py --config configs/absolutions-flygon.json
    uv run python scripts/train_end_to_end.py --config configs/absolutions-flygon.json --run runs/check --smoke
    uv run python scripts/train_end_to_end.py --config configs/absolutions-flygon.json --train-lr-scheduler constant --print-config
"""

from ptcg_rl.rl.cli import parse_cli
from ptcg_rl.rl.pipeline import run_experiment


def main() -> None:
    experiment, _ = parse_cli("train_end_to_end", __doc__)
    run_experiment(experiment)


if __name__ == "__main__":
    main()
