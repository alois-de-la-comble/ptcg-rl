"""Train missing mirror policies, distil their distributions, then play the Cartesian product."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from ptcg_rl.agents import make_agent
from ptcg_rl.engine.decks import deck_names

from .experiment import Experiment, merge, resolve
from .hub import Manifest, sha256
from .matchups import GreedyOptions
from .pipeline import fit_complete, fit_teacher_games, run_experiment


@dataclass
class MirrorPlan:
    root: Path
    teachers: dict[str, Experiment]
    distill: Experiment
    student: Experiment
    batch_size: int

    def settings(self, *, legacy_storage: bool = False):
        def stage(exp: Experiment) -> dict:
            # Keep plans written before the optional Greedy switches resumable.
            data = exp.to_dict()
            # Storage settings do not change the games or model. Older plans omit them.
            if legacy_storage:
                data["record"].pop("compress")
                for key in ("keep_last_evaluations", "keep_promotions", "keep_iterations"):
                    data["train"].pop(key)
            if exp.train.greedy_eval in (None, GreedyOptions()):
                data["train"].pop("greedy_eval")
            elif not exp.train.greedy_eval.fast_mentor_discard:
                # A disabled new option must not invalidate an existing evaluation plan.
                data["train"]["greedy_eval"].pop("fast_mentor_discard")
            return data

        return {
            "teachers": {deck: stage(exp) for deck, exp in self.teachers.items()},
            "distill": {"batch_size": self.batch_size, "experiment": stage(self.distill)},
            "student": stage(self.student),
        }


def _keys(data, allowed, name):
    if not isinstance(data, dict) or data.keys() - set(allowed):
        raise ValueError(f"{name} must be an object with keys from {', '.join(allowed)}")


def _policy(value: str) -> str:
    if not isinstance(value, str) or "," in value:
        raise ValueError("Expected a checkpoint path or policy:model=<id>")
    if not value.startswith("policy:"):
        value = f"policy:checkpoint={value}"
    if not value.startswith(("policy:checkpoint=", "policy:model=")):
        raise ValueError("Expected a checkpoint path or policy:model=<id>")
    return value


def plan_mirrors(raw: dict, *, run: str | None = None, smoke: bool = False) -> MirrorPlan:
    _keys(raw, ("run", "decks", "checkpoints", "teacher", "greedy_teacher", "distill", "train", "evaluate"), "config")
    decks = raw.get("decks")
    if not isinstance(decks, list) or not decks or any(d not in deck_names() for d in decks) or len(set(decks)) != len(decks):
        raise ValueError("decks must list distinct known deck names")
    checkpoints = raw.get("checkpoints", {})
    _keys(checkpoints, decks, "checkpoints")
    directory = raw.get("run") if run is None else run
    if not isinstance(directory, str) or not directory:
        raise ValueError("Set run or pass --run")
    root = Path(directory)
    boot = raw.get("teacher", {})
    distill = raw.get("distill", {})
    _keys(boot, ("agent", "record", "clone", "train"), "teacher")
    _keys(distill, ("batch_size", "record", "clone"), "distill")
    for section in (boot, distill, raw):
        for stage in ("record", "clone", "train"):
            fields = section.get(stage, {})
            if not isinstance(fields, dict) or {"data_dir", "run_dir", "init", "resume"} & fields.keys():
                raise ValueError(f"{stage} must be an object. The pipeline manages paths, init and resume")
    batch_size = distill.get("batch_size", 32)
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("distill.batch_size must be a positive integer")

    agent = GreedyOptions.teacher(raw).apply(boot.get("agent", "greedy:plan_depth=0"))
    teachers, mirrors = {}, []
    for deck in decks:
        pair = f"{deck}:{deck}"
        supplied = checkpoints.get(deck)
        if supplied in (None, ""):
            teacher = {key: value for key, value in boot.items() if key != "agent"}
            teacher["run"] = str(root / "teachers" / deck)
            teacher["matchups"] = [{"matchup": pair, "teacher": agent}]
            teachers[deck] = resolve(teacher, {"smoke": smoke}, pipeline=True)
            supplied = str(Path(teachers[deck].train.run_dir) / "latest.pt")
        mirrors.append({"matchup": pair, "teacher": _policy(supplied)})

    # In the source recipe games is per teacher. The resolved recorder always counts total games.
    fit = {key: value for key, value in distill.items() if key != "batch_size"}
    fit.update(run=str(root / "distill"), matchups=mirrors)
    fit = merge({"record": {"first_seed": 3 * 10**15}, "clone": {"eval_games": 0}}, fit)
    per_deck = 4 if smoke else fit["record"].get("games", 10000)
    if type(per_deck) is not int or per_deck < 2:
        raise ValueError("distill.record.games must be at least two per deck")
    overrides = {"smoke": smoke, "record": {"games": per_deck * len(decks)}}
    if smoke:
        overrides["record"].update(shard_games=4, workers=0)
        overrides["clone"] = {"eval_games": 0}
    distilled = resolve(fit, overrides, pipeline=True)

    pairs = [f"{a}:{b}" for a, b in product(decks, repeat=2)]
    evaluate = raw.get("evaluate", pairs)
    if not isinstance(evaluate, list) or any(pair not in pairs for pair in evaluate):
        raise ValueError("evaluate must be a list of ordered matchups among the configured decks")
    rows = [{"matchup": pair} if pair in evaluate else {"matchup": pair, "eval_opponents": []} for pair in pairs]
    init = str(Path(distilled.clone.run_dir) / "latest.pt")
    student = resolve({"run": str(root / "student"), "matchups": rows, "train": raw.get("train", {})},
                      {"smoke": smoke, "train": {"init": init}}, pipeline=True)
    student.train.net = distilled.clone.net
    return MirrorPlan(root, teachers, distilled, student, batch_size)


def _check_file(path: Path, data: dict):
    """Refuse to mix incompatible runs or distil different weights under one checkpoint name."""
    content = json.dumps(data, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"{path} differs from this run. Choose another --run")
    else:
        path.write_text(content)


def run_mirrors(plan: MirrorPlan, *, resume: bool = False):
    root = plan.root
    recipe = root / "plan.json"
    if resume and not recipe.is_file():
        raise ValueError("Cannot resume without plan.json")
    if not resume and root.exists() and any(root.iterdir()):
        raise ValueError("Nonempty run directory. Use --resume or choose another --run")
    rows = plan.distill.record.matchups
    for row in rows:
        if row.decks[0] not in plan.teachers:
            make_agent(row.teacher)  # fail before training if a supplied checkpoint cannot load
    root.mkdir(parents=True, exist_ok=True)
    legacy = resume and "compress" not in json.loads(recipe.read_text())["student"]["record"]
    _check_file(recipe, plan.settings(legacy_storage=legacy))

    def stage(name, fn, *args):
        print(f"== {name} ==", flush=True)
        started = time.perf_counter()
        fn(*args)
        elapsed = time.perf_counter() - started
        with (root / "timings.jsonl").open("a") as log:
            log.write(json.dumps({"stage": name, "seconds": elapsed}) + "\n")

    def run(exp):
        run_experiment(exp, continue_stages=resume)

    for deck, exp in plan.teachers.items():
        stage(f"teacher/{deck}", run, exp)

    identities = {}
    for row in rows:
        spec = row.teacher
        if spec.startswith("policy:model="):
            identities[spec] = Manifest.read().get(spec.split("=", 1)[1]).to_json()
        else:
            identities[spec] = sha256(Path(spec.split("=", 1)[1]))
    _check_file(root / "sources.json", identities)
    fitted = Path(plan.student.train.init)
    if not (resume and fit_complete(fitted, plan.distill.clone.epochs)):
        stage("distill", lambda: fit_teacher_games(plan.distill, distill_batch_size=plan.batch_size))
    stage("student", run, plan.student)
