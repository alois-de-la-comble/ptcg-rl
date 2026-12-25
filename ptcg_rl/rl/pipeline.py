"""Common orchestration for a standalone experiment and one mirror specialist."""

import json
from pathlib import Path

import torch

from .clone import clone, record_teacher_games
from .experiment import Experiment
from .train import train


def fit_teacher_games(experiment: Experiment, *, distill_batch_size: int | None = None) -> None:
    record_teacher_games(experiment.record, distill_batch_size=distill_batch_size)
    clone(experiment.clone)


def fit_complete(path: Path, epochs: int) -> bool:
    return path.is_file() and torch.load(path, map_location="cpu", weights_only=True)["metrics"]["epoch"] == epochs


def run_experiment(experiment: Experiment, *, continue_stages: bool = False) -> None:
    root = Path(experiment.run)
    fitted = Path(experiment.clone.run_dir) / "latest.pt"
    latest = Path(experiment.train.run_dir) / "latest.pt"
    if continue_stages and latest.is_file():
        if torch.load(latest, map_location="cpu", weights_only=True)["iteration"] >= experiment.train.iterations:
            print(f"Already trained: {latest}", flush=True)
            return
    if experiment.resume or (continue_stages and latest.is_file()):
        train(experiment.train, resume=True)
        return
    from_teachers = experiment.train.init == str(fitted)
    if not continue_stages and (latest.exists() or (from_teachers and fitted.exists())):
        raise SystemExit("Checkpoint already exists. Use --train-resume, scripts/train_ppo.py or choose another --run.")
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(experiment.to_dict(), indent=2) + "\n")
    if from_teachers and not (continue_stages and fit_complete(fitted, experiment.clone.epochs)):
        fit_teacher_games(experiment)
    train(experiment.train)
