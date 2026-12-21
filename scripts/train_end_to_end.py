"""Record, clone and train with the same JSON accepted by clone.py and train_ppo.py.

    uv run python scripts/train_end_to_end.py --config configs/absolutions-flygon.json
    uv run python scripts/train_end_to_end.py --config configs/absolutions-flygon.json --run runs/check --smoke
    uv run python scripts/train_end_to_end.py --config configs/absolutions-flygon.json --train-lr-scheduler constant --print-config
"""

import json
from pathlib import Path

from ptcg_rl.rl.cli import parse_cli
from ptcg_rl.rl.clone import clone, record_teacher_games
from ptcg_rl.rl.train import train


def main() -> None:
    experiment, _ = parse_cli("train_end_to_end", __doc__)
    root = Path(experiment.run)
    fitted = Path(experiment.clone.run_dir) / "latest.pt"
    latest = Path(experiment.train.run_dir) / "latest.pt"
    if experiment.resume:
        train(experiment.train, resume=True)
        return
    from_teachers = experiment.train.init == str(fitted)
    if latest.exists() or (from_teachers and fitted.exists()):
        raise SystemExit("Checkpoint already exists. Use --train-resume, scripts/train_ppo.py or choose another --run.")
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(experiment.to_dict(), indent=2) + "\n")
    if from_teachers:
        record_teacher_games(experiment.record)
        clone(experiment.clone)
    train(experiment.train)


if __name__ == "__main__":
    main()
