"""Warm start: teach the network to play like greedy before PPO (behaviour cloning, docs/ppo.html section 9).

A network that starts from random weights plays games that end by deck out, never on prizes, so the
reward never says what attacking is worth (the first learning check found exactly this shortcut).
Cloning greedy first gives PPO a player whose games end on prizes from the first iteration.

Two steps, each with its own directory:

1. `record_teacher_games`: keep the teacher's decisions (both players in teacher self-play)
   and the game's result from the deciding player's side. Shards of games are written as .npz files
   and a stopped recording picks up where it left off.
2. `clone`: the network learns to give the teacher's answer the highest probability (cross-entropy)
   and to predict the result (the value head, as in PPO). The checkpoint is an agent
   (`policy:checkpoint=...`) and the start of a PPO run (`TrainConfig.init`).
"""

from __future__ import annotations

import json
import math
import multiprocessing
import random
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import numpy as np
import torch

from ptcg_rl.agents import make_agent
from ptcg_rl.arena import play_game
from ptcg_rl.engine import load_deck
from ptcg_rl.engine.decks import MIRROR

from .board import Board
from .encode import Batch, collate, encode, upgrade_arrays
from .matchups import DEFAULT_EVAL_OPPONENTS, Matchup, check_matchups, draw_matchup, evaluations, parse_matchups, save_matchups
from .network import NetConfig, PolicyValueNet, parameter_count
from .rollout import Rollout, compact, concat, minibatch
from .schedule import LearningRate, ScheduleConfig
from .workers import CollectConfig, Collectors, OpponentMix, evaluate_against

TEACHER_SEED = 2 * 10**15  # far from the training seeds (0, ...) and the evaluation seeds (10**15, ...)


# ---------------------------------------------------------------------------- step 1: the teacher's games


@dataclass
class RecordConfig:
    data_dir: str = "runs/greedy-games"
    teacher: str = "greedy"  # plan_depth=1 by default, passed to both agents
    games: int = 10000  # about 1.1M decisions, 2.5 GB in memory when cloning
    shard_games: int = 100
    workers: int = 8
    first_seed: int = TEACHER_SEED
    gamma: float = 0.999  # the value targets are discounted as PPO's are
    draw_reward: float = -0.1
    matchup: tuple[str, str] = MIRROR
    matchups: tuple[Matchup, ...] | None = None  # replaces the single teacher and matchup


def _recorded_matchups(metadata: dict) -> tuple[Matchup, ...]:
    if "matchups" in metadata:
        return parse_matchups(metadata["matchups"])
    # Single-teacher recordings predate the list and sometimes even the matchup field.
    return (Matchup(":".join(metadata.get("matchup", MIRROR)), teacher=metadata["teacher"]),)


def record_teacher_games(config: RecordConfig) -> None:
    """Play config.games teacher games and write them in shards; shards already on disk are kept."""
    single = config.matchups is None
    if single:
        config = replace(config, matchups=(Matchup(":".join(config.matchup), teacher=config.teacher),))
    check_matchups(config.matchups)
    directory = Path(config.data_dir)
    directory.mkdir(parents=True, exist_ok=True)
    metadata = directory / "record.json"
    if any(not path.name.endswith(".tmp.npz") for path in directory.glob("shard_*.npz")):
        if not metadata.exists():
            raise ValueError("Cannot verify existing shards without record.json. Use a separate data directory.")
        previous = json.loads(metadata.read_text())
        if _recorded_matchups(previous) != config.matchups or any(
            previous[key] != getattr(config, key) for key in ("first_seed", "shard_games", "gamma", "draw_reward")
        ):
            raise ValueError("Recording uses a different teacher or matchup, or different game settings. Use a separate data directory.")
    settings = asdict(config)
    if not single:
        del settings["teacher"], settings["matchup"]
    metadata.write_text(json.dumps(settings, indent=2))
    save_matchups(directory, config.matchups)
    shards = math.ceil(config.games / config.shard_games)
    todo = [shard for shard in range(shards) if not _shard_path(directory, shard).exists()]
    print(f"{len(config.matchups)} matchup entries: {config.games} games in {shards} shards, {shards - len(todo)} already recorded", flush=True)
    tasks = [(config, shard) for shard in todo]
    began, done_games, done_decisions = time.perf_counter(), 0, 0
    if config.workers <= 0:
        results = map(_record_shard, tasks)
        pool = None
    else:
        pool = multiprocessing.get_context("spawn").Pool(config.workers)
        results = pool.imap_unordered(_record_shard, tasks)
    try:
        for games, decisions in results:
            done_games += games
            done_decisions += decisions
            elapsed = time.perf_counter() - began
            left = (config.games - (shards - len(todo)) * config.shard_games - done_games) * elapsed / max(1, done_games)
            print(f"  {done_games} games, {done_decisions} decisions, {elapsed / 60:.1f} min, about {max(0.0, left) / 60:.0f} min left", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()


def _shard_path(directory: Path, shard: int) -> Path:
    return directory / f"shard_{shard:05d}.npz"


def _game_matchup(rows: tuple[Matchup, ...], seed: int) -> Matchup:
    # Existing shards store game numbers. Replay the same draw to identify the recording row.
    return draw_matchup(rows, random.Random(f"matchup:{seed}"))


def _record_shard(task: tuple[RecordConfig, int]) -> tuple[int, int]:
    config, shard = task
    torch.set_num_threads(1)
    encoded, actions, targets, game_numbers = [], [], [], []
    first = shard * config.shard_games
    last = min(config.games, first + config.shard_games)
    policies = {}  # load a specialized network only once per seat and shard

    def player_for(spec: str, seat: int):
        if not spec.startswith("policy:"):
            return make_agent(spec)
        if (spec, seat) not in policies:
            policies[spec, seat] = make_agent(spec)
        return policies[spec, seat]

    for number in range(first, last):
        seed = config.first_seed + number
        row = _game_matchup(config.matchups, seed)
        decks = load_deck(row.decks[0]), load_deck(row.decks[1])
        trajectories = {0: [], 1: []} if row.teacher == row.opponent else {0: []}

        def record(game, decision, observation, choice):
            if decision.player in trajectories:
                trajectories[decision.player].append((encode(observation), choice))

        agents = [player_for(row.teacher, 0), player_for(row.opponent, 1)]
        game = play_game(agents, seed, decks=decks, on_decision=record)
        for player, steps in trajectories.items():
            result = config.draw_reward if game.winner is None else (1.0 if game.winner == player else -1.0)
            remaining = np.arange(len(steps) - 1, -1, -1)
            targets.append((result * config.gamma**remaining).astype(np.float32))
            encoded += [step[0] for step in steps]
            actions += [step[1] for step in steps]
            game_numbers += [number] * len(steps)
    batch = compact(collate(encoded))
    arrays = {f.name: getattr(batch, f.name) for f in fields(Batch)}
    path = _shard_path(Path(config.data_dir), shard)
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, **arrays, actions=np.asarray(actions, dtype=np.int16), targets=np.concatenate(targets), games=np.asarray(game_numbers, dtype=np.int32))
    temporary.replace(path)  # a shard on disk is always complete
    return last - first, len(actions)


@dataclass
class Dataset:
    data: Rollout  # actions are the teacher's answers, targets the discounted results; no log-probabilities
    games: np.ndarray  # (N,) game number of each decision

    def __len__(self) -> int:
        return len(self.games)


def load_dataset(data_dir: str) -> Dataset:
    parts, games = [], []
    for path in sorted(Path(data_dir).glob("shard_*.npz")):
        if path.name.endswith(".tmp.npz"):
            continue
        with np.load(path) as file:
            stored = {name: file[name] for name in file.files if name not in ("actions", "targets", "games")}
            batch = Batch(**upgrade_arrays(stored))
            count = len(file["actions"])
            zeros = np.zeros(count, dtype=np.float32)
            parts.append(Rollout(batch, file["actions"].astype(np.int64), zeros, zeros, zeros, file["targets"]))
            games.append(file["games"])
    if not parts:
        raise FileNotFoundError(f"no shard_*.npz in {data_dir}: record the teacher's games first")
    return Dataset(concat(parts), np.concatenate(games))


# ---------------------------------------------------------------------------- step 2: cloning


@dataclass
class CloneConfig:
    data_dir: str = "runs/greedy-games"
    run_dir: str = "runs/clone"
    net: NetConfig = field(default_factory=NetConfig)
    epochs: int = 8
    minibatch: int = 1024
    learning_rate: float = 1e-3
    value_weight: float = 0.5
    max_grad_norm: float = 1.0
    validation_every: int = 20  # one game in 20 is kept aside to measure how well the network generalizes
    workers: int = 8  # for evaluation games
    eval_games: int = 400
    eval_opponents: tuple[str, ...] = DEFAULT_EVAL_OPPONENTS
    eval_seed: int = 10**15
    device: str = "auto"
    seed: int = 0
    matchups: tuple[Matchup, ...] | None = None
    scheduler: ScheduleConfig = field(default_factory=lambda: ScheduleConfig("cosine"))
    eval_every: int = 0  # additional evaluation interval in epochs, 0 for final epoch only


def _validation_groups(games: np.ndarray, rows: tuple[Matchup, ...], first_seed: int | None) -> dict[str, np.ndarray]:
    """Positions within the validation batch, grouped by the ordered matchup of the recorded game."""
    if len(rows) == 1:
        return {rows[0].matchup: np.arange(len(games))}
    if first_seed is None:
        return {}  # Without recording metadata we cannot identify the sampled row.
    numbers, inverse = np.unique(games, return_inverse=True)
    labels = np.array([_game_matchup(rows, first_seed + int(number)).matchup for number in numbers])
    return {row.matchup: np.flatnonzero((labels == row.matchup)[inverse]) for row in rows if row.matchup in labels}


@contextmanager
def _evaluation_context():
    # A local worker initializes a CPU network and switches to one thread. Keep training
    # independent of evaluation frequency, including the RNG used for dropout.
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        try:
            yield
        finally:
            if torch.get_num_threads() != threads:
                torch.set_num_threads(threads)


def clone(config: CloneConfig) -> dict:
    """Train a network on the teacher's games; returns the last validation metrics."""
    from .train import pick_device  # train imports workers; imported here to keep the module light

    if config.eval_every < 0:
        raise ValueError("clone.eval_every must be nonnegative")
    metadata = Path(config.data_dir) / "record.json"
    first_seed = None
    if metadata.exists():
        settings = json.loads(metadata.read_text())
        first_seed = settings.get("first_seed")
        recorded = _recorded_matchups(settings)
        if config.matchups is not None and config.matchups != recorded:
            raise ValueError("Matchups do not match the recorded games in record.json")
        config.matchups = recorded
    elif config.matchups is None:
        config.matchups = (Matchup(),)
    check_matchups(config.matchups)
    pairs = evaluations(config.matchups, config.eval_opponents) if config.eval_games else []
    run = Path(config.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    save_matchups(run, config.matchups)
    (run / "config.json").write_text(json.dumps(asdict(config), indent=2))
    device = pick_device(config.device)
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)

    dataset = load_dataset(config.data_dir)
    held_out = dataset.games % config.validation_every == 0
    train_index, validation_index = np.flatnonzero(~held_out), np.flatnonzero(held_out)
    groups = _validation_groups(dataset.games[validation_index], config.matchups, first_seed)
    net = PolicyValueNet(config.net).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=config.learning_rate, eps=1e-5)
    steps_per_epoch = math.ceil(len(train_index) / config.minibatch)
    total_steps = steps_per_epoch * config.epochs
    schedule = LearningRate(optimizer, config.scheduler, total_steps, mode="min")
    completed = 0
    print(
        f"{parameter_count(net) / 1e6:.2f}M parameters on {device}; {len(dataset)} decisions from "
        f"{len(np.unique(dataset.games))} games ({len(validation_index)} held out)",
        flush=True,
    )

    metrics = {}
    collectors = None
    with ExitStack() as stack, open(run / "clone.jsonl", "a") as log:
        board = Board(run)
        stack.callback(board.close)
        for epoch in range(1, config.epochs + 1):
            began = time.perf_counter()
            rate = schedule.rate
            net.train()
            totals = {"loss": 0.0, "accuracy": 0.0}
            order = rng.permutation(train_index)
            for start in range(0, len(order), config.minibatch):
                index = np.sort(order[start : start + config.minibatch])
                inputs, data = minibatch(dataset.data, index, device)
                output = net(inputs)
                policy_loss = torch.nn.functional.cross_entropy(output.logits, data["actions"])
                value_loss = (output.value - data["targets"]).pow(2).mean()
                loss = policy_loss + config.value_weight * value_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), config.max_grad_norm)
                optimizer.step()
                completed += 1
                schedule.step(completed)
                totals["loss"] += policy_loss.item()
                totals["accuracy"] += (output.logits.argmax(-1) == data["actions"]).float().mean().item()
            validation = validate(net, dataset.data, validation_index, device, config.minibatch * 4, groups)
            schedule.observe(validation["policy_loss"])
            metrics = {
                "epoch": epoch,
                "train_policy_loss": round(totals["loss"] / steps_per_epoch, 4),
                "train_accuracy": round(totals["accuracy"] / steps_per_epoch, 4),
                **validation,
                "next_learning_rate": schedule.rate,
                "learning_rate": rate,
                "seconds": round(time.perf_counter() - began, 1),
            }
            log.write(json.dumps(metrics) + "\n")
            log.flush()
            board.scalars(epoch, "clone", metrics)
            print(
                f"epoch {epoch:>2}  lr {rate:.3g}  train loss {metrics['train_policy_loss']:.3f}  agrees {metrics['train_accuracy']:.1%}  |  "
                f"held out: loss {metrics['policy_loss']:.3f}  agrees {metrics['accuracy']:.1%}  "
                f"value ev {metrics['explained_variance']:.2f}  ({metrics['seconds']:.0f}s)",
                flush=True,
            )
            checkpoint = net.checkpoint() | {"clone_config": asdict(config), "metrics": metrics, "scheduler": schedule.state_dict()}
            torch.save(checkpoint, run / "latest.pt")

            evaluate = epoch == config.epochs or (config.eval_every > 0 and epoch % config.eval_every == 0)
            if not pairs or not evaluate:
                continue
            with _evaluation_context(), open(run / "evaluations.jsonl", "a") as file:
                if collectors is None:
                    mix = OpponentMix(self_play=1.0, snapshots=0.0, agents={})
                    collect_config = CollectConfig(net=config.net, mix=mix, games_in_flight=32)
                    collectors = stack.enter_context(Collectors(config.workers, collect_config))
                weights = {name: tensor.detach().cpu() for name, tensor in net.state_dict().items()}
                for matchup, opponent in pairs:
                    record = evaluate_against(collectors, weights, opponent, config.eval_seed, config.eval_games, matchup)
                    file.write(json.dumps({"epoch": epoch} | record) + "\n")
                    board.evaluation(epoch, record)
                    label = opponent if matchup == MIRROR else f"{record['matchup']}/{opponent}"
                    metrics[f"win_rate[{label}]"] = record["win_rate"]
    return metrics


@torch.no_grad()
def validate(net: PolicyValueNet, data: Rollout, index: np.ndarray, device, chunk: int, groups: dict[str, np.ndarray] | None = None) -> dict:
    """Cross-entropy, agreement with the teacher and value explained variance on the steps at `index`."""
    net.eval()
    loss = 0.0
    correct = np.empty(len(index), dtype=bool)
    values = []
    for start in range(0, len(index), chunk):
        part = index[start : start + chunk]
        inputs, targets = minibatch(data, part, device)
        output = net(inputs)
        loss += torch.nn.functional.cross_entropy(output.logits, targets["actions"], reduction="sum").item()
        correct[start : start + len(part)] = (output.logits.argmax(-1) == targets["actions"]).cpu().numpy()
        values.append(output.value.cpu().numpy())
    predicted = np.concatenate(values)
    actual = data.targets[index]
    variance = float(np.var(actual))
    metrics = {
        "policy_loss": loss / len(index),
        "accuracy": round(float(correct.mean()), 4),
        "explained_variance": round(1 - float(np.var(actual - predicted)) / variance, 4) if variance else float("nan"),
    }
    for label, positions in (groups or {}).items():
        metrics[f"accuracy/{label}"] = round(float(correct[positions].mean()), 4)
        metrics[f"decisions/{label}"] = len(positions)
    return metrics
