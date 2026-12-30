"""Shared stage flags. The launcher prefixes each flag with record-, clone- or train-."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .experiment import STAGES, Experiment, read_recipe, resolve
from .retention import parse_limit


def _stage_flags(parser, stage: str, *, prefix: bool):
    group = parser.add_argument_group(stage)
    lead = f"{stage}-" if prefix else ""

    def option(flag, key=None, **kwargs):
        key = key or flag.replace("-", "_")
        group.add_argument(f"--{lead}{flag}", dest=f"{stage}.{key}", default=argparse.SUPPRESS,
                           help=kwargs.pop("help", f"{stage}.{key}"), **kwargs)

    option("workers", type=int, help="worker processes (0 runs in this process)")
    if stage == "record":
        option("data", "data_dir")
        option("teacher", help="single teacher when no matchup list is supplied")
        option("matchup", metavar="DECK:AGAINST")
        option("games", type=int)
        option("shard-games", type=int)
        option("compress", action=argparse.BooleanOptionalAction, help="compress new NPZ shards (default: enabled)")
        option("first-seed", type=int)
        option("gamma", type=float)
        option("draw-reward", type=float)
        return

    option("run", "run_dir", help=f"output directory for {stage}")
    option("device", help="auto, cpu, cuda, cuda:0 or mps")
    option("seed", type=int)
    option("eval-games", type=int, help="games per matchup and opponent, 0 to skip evaluation")
    option("eval-opponent", "eval_opponents", action="append", help="repeat to replace the default evaluation list")
    option("eval-seed", type=int)
    for name in ("width", "layers", "heads", "feedforward", "dropout"):
        option(name, f"net.{name}", type=float if name == "dropout" else int)
    optimizer = "ppo." if stage == "train" else ""
    for name in ("epochs", "minibatch", "learning_rate", "max_grad_norm", "value_weight"):
        option(name.replace("_", "-"), optimizer + name, type=int if name in ("epochs", "minibatch") else float)
    option("lr-scheduler", "scheduler.kind", choices=("constant", "cosine", "plateau"))
    for name in ("factor", "patience", "threshold", "cooldown", "eps"):
        option("lr-" + name, f"scheduler.{name}", type=int if name in ("patience", "cooldown") else float)
    option("lr-threshold-mode", "scheduler.threshold_mode", choices=("abs", "rel"))
    option("min-lr", "scheduler.min_lr", type=float)
    if stage == "clone":
        option("data", "data_dir")
        option("validation-every", type=int)
        option("eval-every", type=int, help="evaluate every N epochs and at the end (0 for final epoch only)")
        return

    option("champion-threshold", type=float, help="minimum paired score for promotion (default 0.55)")
    option("keep-last-evaluations", type=parse_limit, metavar="N|all", help="numbered exports to retain (default: 10, all includes intermediate saves)")
    option("keep-promotions", action=argparse.BooleanOptionalAction, help="also export and keep all promoted champions")
    option("keep-iteration", "keep_iterations", action="append", type=int, help="also export and keep this iteration (repeatable)")
    option("init", help="checkpoint used for the warm start")
    option("resume", action=argparse.BooleanOptionalAction, help="continue from the PPO checkpoint")
    option("anchor", "anchor_weight", type=float)
    option("anchor-iterations", type=int)
    option("decisions", "decisions_per_iteration", type=int)
    for name in ("iterations", "games-in-flight", "eval-every", "checkpoint-every", "snapshot-every", "max-snapshots"):
        option(name, type=int)
    option("reproducible", action=argparse.BooleanOptionalAction)
    option("gpu-inference", action=argparse.BooleanOptionalAction, help="batch worker inference on the training device (automatic on CUDA with workers > 0)")
    option("amp", "ppo.amp", action="store_true")
    option("no-amp", "ppo.amp", action="store_false", help="disable mixed precision")
    option("entropy", "ppo.entropy_weight", type=float)
    for name in ("gamma", "lam", "clip", "target_kl", "draw_reward"):
        option(name.replace("_", "-"), "ppo." + name, type=float)
    option("self-play", "mix.self_play", type=float)
    option("snapshot-share", "mix.snapshots", type=float)
    option("opponent", "mix.agents", action="append", metavar="SPEC=SHARE", help='repeat to replace agent weights, "none" for none')


def _common(parser, *, pipeline=False):
    parser.add_argument("--config", type=Path, required=pipeline, metavar="FILE",
                        help="same experiment JSON for all commands, or a legacy matchup list")
    parser.add_argument("--print-config", action="store_true", help="print resolved JSON and exit without starting any games")


def parse_cli(command: str, description: str, argv=None) -> tuple[Experiment, str | None]:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    pipeline = command == "train_end_to_end"
    if command == "clone":
        subcommands = parser.add_subparsers(dest="action", required=True)
        for action, stage in (("record", "record"), ("fit", "clone")):
            sub = subcommands.add_parser(action, help=f"use the {stage} section of the experiment")
            _common(sub)
            _stage_flags(sub, stage, prefix=False)
    else:
        _common(parser, pipeline=pipeline)
        if pipeline:
            parser.add_argument("--run", default=argparse.SUPPRESS, help="root of games/, clone/ and ppo/")
            parser.add_argument("--smoke", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
                                help="small CPU preset applied before explicit stage flags")
        for stage in STAGES if pipeline else ("train",):
            _stage_flags(parser, stage, prefix=pipeline)
    args = vars(parser.parse_args(argv))
    path = args.pop("config")
    preview = args.pop("print_config")
    action = args.pop("action", None)
    try:
        raw = read_recipe(path) if path else {}
        overrides = {}
        for key, value in args.items():
            if key == "train.mix.agents":
                value = {} if value == ["none"] else {spec: float(w) for spec, w in (s.rsplit("=", 1) for s in value)}
            *parents, field = key.split(".")
            dest = overrides
            for parent in parents:
                dest = dest.setdefault(parent, {})
            dest[field] = value
        experiment = resolve(raw, overrides, pipeline=pipeline)
        if preview:
            print(json.dumps(experiment.to_dict(), indent=2))
            parser.exit()
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    return experiment, action
