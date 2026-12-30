"""One JSON recipe for recording, cloning, PPO, or all three in sequence."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import get_args, get_type_hints

from ptcg_rl.engine.decks import parse_matchup

from .clone import CloneConfig, RecordConfig
from .matchups import PPO_EVAL_OPPONENTS, GreedyOptions, Matchup, OpponentMix, evaluations, parse_matchups
from .retention import validate_retention
from .schedule import ScheduleConfig
from .train import TrainConfig

STAGES = ("record", "clone", "train")
SMOKE = {
    "record": {"games": 12, "shard_games": 1, "workers": 3},
    "clone": {"net": {"width": 32, "layers": 1}, "epochs": 1, "workers": 0, "device": "cpu", "eval_games": 0},
    "train": {"device": "cpu", "iterations": 1, "workers": 0, "games_in_flight": 16,
              "decisions_per_iteration": 2048, "eval_games": 2, "ppo": {"epochs": 1, "minibatch": 256}},
}


def read_recipe(path: str | Path) -> dict:
    raw = json.loads(Path(path).read_text())
    if isinstance(raw, list):  # original files contain just the matchup list
        return {"matchups": raw}
    if not isinstance(raw, dict):
        raise ValueError("expected an experiment object or a matchup list")
    return raw


def merge(base: dict, overrides: dict) -> dict:
    """Merge partial stage settings. A new list or map of opponents replaces the old one."""
    result = base.copy()
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict) and key != "agents":
            value = merge(base[key], value)
        result[key] = value
    return result


def _section(cls, raw: dict, name: str):
    """Check JSON field names and scalar types against the same dataclasses the trainers consume."""
    if not isinstance(raw, dict):
        raise ValueError(f"{name} must be an object")
    types = get_type_hints(cls)
    values = {}
    for key, value in raw.items():
        path = f"{name}.{key}"
        if key not in types or key == "matchups":
            raise ValueError(f"unknown setting {path}")
        kind = types[key]
        if type(None) in get_args(kind):
            if value is None:
                values[key] = None
                continue
            kind = get_args(kind)[0]
        if is_dataclass(kind):
            value = _section(kind, value, path)
        elif key == "keep_iterations":
            if not isinstance(value, (list, tuple)):
                raise ValueError(f"{path} must be a list of iterations")
            value = tuple(value)
        elif key == "eval_opponents":
            if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                raise ValueError(f"{path} must be a list of agent specs")
            value = tuple(value)
        elif key == "matchup":
            if not isinstance(value, str):
                raise ValueError(f"{path} must be a deck:against string")
            value = parse_matchup(value)
        elif key == "agents":
            if not isinstance(value, dict):
                raise ValueError(f"{path} must map agent specs to weights")
        elif kind is float:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{path} must be a finite number")
        elif type(value) is not kind:
            raise ValueError(f"{path} must be a {kind.__name__}")
        values[key] = value
    return cls(**values)


@dataclass
class Experiment:
    run: str | None
    record: RecordConfig
    clone: CloneConfig
    train: TrainConfig
    resume: bool = False

    def to_dict(self) -> dict:
        result = {"run": self.run} if self.run else {}
        for stage in STAGES:
            settings = asdict(getattr(self, stage))
            rows = settings.pop("matchups")
            if rows:
                result["matchups"] = rows
            result[stage] = settings
        if "matchups" in result:
            del result["record"]["matchup"], result["record"]["teacher"]
        else:
            result["record"]["matchup"] = ":".join(self.record.matchup)
        result["train"]["resume"] = self.resume
        return result

    def validate(self):
        validate_retention(self.train.keep_last_evaluations, self.train.keep_iterations)
        for stage in STAGES:
            config = getattr(self, stage)
            for attr in ("games", "shard_games", "epochs", "minibatch", "iterations", "games_in_flight",
                         "decisions_per_iteration", "snapshot_every", "checkpoint_every"):
                if getattr(config, attr, 1) <= 0:
                    raise ValueError(f"{stage}.{attr} must be positive")
            if config.workers < 0 or getattr(config, "eval_games", 0) < 0:
                raise ValueError(f"{stage} requires nonnegative workers and eval_games")
        if self.train.eval_every <= 0:
            raise ValueError("train.eval_every must be positive")
        if self.clone.eval_every < 0:
            raise ValueError("clone.eval_every must be nonnegative")
        if self.clone.validation_every < 2:
            raise ValueError("clone.validation_every must be at least 2")
        if self.train.ppo.epochs < 1 or self.train.ppo.minibatch < 1 or self.train.max_snapshots < 0:
            raise ValueError("train requires positive PPO epochs and minibatch, and nonnegative max_snapshots")
        for net in (self.clone.net, self.train.net):
            if min(net.width, net.layers, net.heads, net.feedforward) < 1 or net.width % net.heads:
                raise ValueError("network sizes must be positive and width divisible by heads")
        self.clone.scheduler.check_rate(self.clone.learning_rate)
        scheduler = self.train.scheduler or ScheduleConfig()
        scheduler.check_rate(self.train.ppo.learning_rate)
        rows = self.train.matchups
        if rows:
            for row in rows:
                (row.mix or self.train.mix or OpponentMix()).check(*row.decks)
            if self.clone.eval_games:
                evaluations(rows, self.clone.eval_opponents)
        self.train.champion_matchups()


def _paths(data: dict, run: str, resume: bool) -> None:
    root = Path(run)
    record, clone, train = (data.setdefault(stage, {}) for stage in STAGES)
    record.setdefault("data_dir", str(root / "games"))
    clone.setdefault("data_dir", record["data_dir"])
    clone.setdefault("run_dir", str(root / "clone"))
    train.setdefault("run_dir", str(root / "ppo"))
    if not resume:
        train.setdefault("init", str(Path(clone["run_dir"]) / "latest.pt"))


def _strip_derived_paths(raw: dict) -> dict:
    """A saved recipe contains expanded paths. Recompute the defaults when moving the run."""
    if not raw.get("run"):
        return raw
    defaults = {}
    _paths(defaults, raw["run"], False)
    return raw | {
        stage: {k: v for k, v in raw.get(stage, {}).items() if k not in defaults[stage] or defaults[stage][k] != v}
        for stage in STAGES
    }


def resolve(raw: dict, overrides: dict, *, pipeline: bool = False) -> Experiment:
    unknown = raw.keys() - {"run", "smoke", "matchups", "greedy_teacher", *STAGES}
    if unknown:
        raise ValueError(f"unknown experiment setting: {', '.join(sorted(unknown))}")
    smoke = overrides.get("smoke", raw.get("smoke", False))
    if type(smoke) is not bool:
        raise ValueError("smoke must be a boolean")
    if any(not isinstance(raw.get(stage, {}), dict) for stage in STAGES):
        raise ValueError("record, clone and train must be objects")
    raw = _strip_derived_paths(raw)
    if isinstance(raw.get("train", {}).get("mix"), dict):
        # A JSON mix describes all opponents, just like a per-matchup mix.
        raw = merge({"train": {"mix": {"self_play": 0, "snapshots": 0, "agents": {}}}}, raw)
    data = merge(merge(raw, SMOKE) if smoke else raw, overrides)
    run = data.get("run")
    if run is not None and (not isinstance(run, str) or not run):
        raise ValueError("run must be a directory name")
    if pipeline and not run:
        raise ValueError("set run in the JSON file or pass --run")
    data.update({stage: data.get(stage, {}).copy() for stage in STAGES})
    record, clone, train = (data[stage] for stage in STAGES)
    resume = train.pop("resume", False)
    if type(resume) is not bool:
        raise ValueError("train.resume must be a boolean")
    switches = GreedyOptions.teacher(data)
    rows = parse_matchups(data["matchups"], greedy_teacher=switches) if "matchups" in data else None
    if not rows and switches != GreedyOptions():
        record["teacher"] = switches.apply(record.get("teacher", RecordConfig.teacher))
    if rows and ("teacher" in record or "matchup" in record):
        raise ValueError("set teachers and decks in matchups, or use a single record.teacher and record.matchup")
    if run:
        _paths(data, run, resume)
    elif "data_dir" in record:
        clone.setdefault("data_dir", record["data_dir"])
    if pipeline and clone["data_dir"] != record["data_dir"]:
        raise ValueError("the pipeline requires clone.data_dir to match record.data_dir")
    if resume:
        # Restore unspecified CLI settings from the run. The checkpoint owns the current LR,
        # scheduler history, network and matchup list, including for older runs without this JSON.
        path = Path(train.get("run_dir", TrainConfig.run_dir)) / "config.json"
        if path.is_file():
            saved = json.loads(path.read_text())
            saved.pop("run_dir", None)
            prior_rows = saved.pop("matchups", None)
            if rows is None and prior_rows:
                rows = parse_matchups(prior_rows)
            train = merge(saved, train)
    if isinstance(clone.get("scheduler"), dict):
        clone["scheduler"] = {"kind": "cosine"} | clone["scheduler"]
    recording = _section(RecordConfig, record, "record")
    fit = _section(CloneConfig, clone, "clone")
    learn = _section(TrainConfig, train, "train")
    if rows is None and ((pipeline and not resume) or "teacher" in record or "matchup" in record):
        rows = (Matchup(":".join(recording.matchup), teacher=recording.teacher),)
    recording.matchups = fit.matchups = learn.matchups = rows
    if not resume:
        if learn.mix is None:
            learn.mix = OpponentMix()
        if learn.eval_opponents is None:
            learn.eval_opponents = PPO_EVAL_OPPONENTS
        if learn.scheduler is None:
            learn.scheduler = ScheduleConfig()
    if not resume and learn.init == str(Path(fit.run_dir) / "latest.pt"):
        learn.net = fit.net
    if pipeline:
        dirs = (run, recording.data_dir, fit.run_dir, learn.run_dir)
        if len({Path(directory).resolve() for directory in dirs}) != len(dirs):
            raise ValueError("the experiment, games, clone and PPO need separate directories")
        if not resume and learn.init == str(Path(fit.run_dir) / "latest.pt") and recording.games < 2:
            raise ValueError("record at least two games for training and validation")
    experiment = Experiment(run, recording, fit, learn, resume)
    experiment.validate()
    return experiment
