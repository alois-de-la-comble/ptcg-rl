"""Record teacher games or fit the network. Both commands accept the same JSON as train_ppo.py and train_end_to_end.py.

    uv run python scripts/clone.py record --config configs/absolutions-flygon.json
    uv run python scripts/clone.py fit --config configs/absolutions-flygon.json
    uv run python scripts/train_ppo.py --config configs/absolutions-flygon.json

With a legacy matchup list, pass --data and --run as before. Use --print-config to inspect the settings.
"""

from ptcg_rl.rl.cli import parse_cli
from ptcg_rl.rl.clone import clone, record_teacher_games


def main() -> None:
    experiment, action = parse_cli("clone", __doc__)
    if action == "record":
        record_teacher_games(experiment.record)
    else:
        clone(experiment.clone)


if __name__ == "__main__":
    main()
