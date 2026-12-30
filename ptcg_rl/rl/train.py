"""The training loop: collect in workers, update on the GPU, evaluate, save (docs/ppo.html, section 8).

A run lives in one directory:
- `metrics.jsonl`: one line per iteration (losses, KL, clip fraction, win rates in training games, timings);
- `evaluations.jsonl`: paired champion duels or benchmarks against fixed opponents, the network playing its most
  likely option, as it does against a human;
- `latest.pt` and `iteration_XXXXXX.pt`: checkpoints. Each one is also an agent:
  `policy:checkpoint=runs/<name>/latest.pt`.
"""

from __future__ import annotations

import json
from contextlib import closing
import math
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import torch

from .board import Board
from .checkpoints import cpu_state, export_iteration, load_anchor, load_checkpoint, restore_checkpoint, save_checkpoint
from .champion import Champion
from .matchups import PPO_EVAL_OPPONENTS, GreedyOptions, Matchup, check_matchups, evaluations, parse_matchups, save_matchups
from .network import NetConfig, PolicyValueNet, adapt_state, parameter_count
from .ppo import PPOConfig, make_scaler, update
from .retention import DEFAULT_LIMIT, Exports, validate_retention
from .rollout import concat
from .schedule import LearningRate, ScheduleConfig
from .workers import CollectConfig, Collectors, CollectTask, OpponentMix, evaluate_against


@dataclass
class TrainConfig:
    run_dir: str = "runs/ppo"
    iterations: int = 1000
    workers: int = 8
    # Per worker. Games in flight hold unfinished steps: with workers × games_in_flight × ~90 of them
    # against decisions_per_iteration, a game spans about one update. More games batch the network
    # better but make the steps staler (the "lag" printed per iteration, in updates).
    games_in_flight: int = 64
    decisions_per_iteration: int = 65536
    net: NetConfig = field(default_factory=NetConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    mix: OpponentMix | None = None  # inherit the global mix on resume
    snapshot_every: int = 10  # iterations between two snapshots added to the opponent pool
    max_snapshots: int = 20
    checkpoint_every: int = 20  # a stopped run loses at most this many iterations
    keep_last_evaluations: int | None = DEFAULT_LIMIT
    keep_promotions: bool = False
    keep_iterations: tuple[int, ...] = ()
    champion_threshold: float = 0.55
    eval_initial: bool = False  # evaluate the starting policy without stepping the scheduler
    eval_every: int = 50
    eval_games: int = 400  # in total, split among the workers
    eval_opponents: tuple[str, ...] | None = None
    greedy_eval: GreedyOptions | None = None  # defaults for PPO evaluation only, inherited on resume
    eval_seed: int = 10**15  # far from the training seeds
    device: str = "auto"
    # None batches worker inference on CUDA automatically. MPS still requires an explicit opt-in.
    gpu_inference: bool | None = None
    seed: int = 0
    # True: each worker records a fixed share of the decisions, so a run with the same seed replays the
    # same games. False (faster): the workers fill one shared count, and who plays how much depends on timing.
    reproducible: bool = False
    # Warm start (ptcg_rl/rl/clone.py): begin from a cloned network, whose sizes replace `net`, and keep
    # the policy near it with anchor_weight × KL(cloned || current), fading linearly to 0 over
    # anchor_iterations. The anchor keeps PPO from unlearning greedy's play while the value is noisy.
    init: str | None = None
    anchor_weight: float = 0.5
    anchor_iterations: int = 200
    matchups: tuple[Matchup, ...] | None = None  # inherit the checkpoint's list when omitted
    scheduler: ScheduleConfig | None = None  # inherit on resume, constant for a new run

    def inference_device(self, device: torch.device) -> torch.device | None:
        """None keeps inference local to each CPU worker."""
        if self.workers <= 0 or device.type == "cpu":
            return None
        enabled = device.type == "cuda" if self.gpu_inference is None else self.gpu_inference
        return device if enabled else None

    def evaluation_rows(self) -> tuple[Matchup, ...]:
        """Resolve per-row and global opponents without changing clone evaluation or PPO self-play."""
        defaults = PPO_EVAL_OPPONENTS if self.eval_opponents is None else self.eval_opponents
        settings = self.greedy_eval or GreedyOptions()
        rows = []
        for row in self.matchups or (Matchup(),):
            opponents = defaults if row.eval_opponents is None else row.eval_opponents
            rows.append(replace(row, mix=row.mix or self.mix, eval_opponents=tuple(settings.apply(spec) for spec in opponents)))
        return tuple(rows)

    def champion_matchups(self) -> list[tuple[str, str]]:
        """Validate PPO evaluation settings before recording games and again after resume."""
        if not 0.5 < self.champion_threshold <= 1:
            raise ValueError("train.champion_threshold must be above 0.5 and at most 1")
        effective = self.evaluation_rows()
        rows = [row for row in effective if row.eval_opponents]
        if self.scheduler and self.scheduler.kind == "plateau" and (not self.eval_games or not rows):
            raise ValueError("PPO plateau requires evaluation games against at least one opponent")
        if not self.eval_games or not any("champion" in row.eval_opponents for row in rows):
            return []
        if any(row.eval_opponents != ("champion",) for row in rows):
            raise ValueError("Use champion alone or select fixed evaluation opponents for all evaluated matchups")
        pairs = [row.decks for row in rows]
        # Legacy recipes may only train one direction. Respect explicit opt-outs.
        missing = [pair[::-1] for pair in pairs if pair[::-1] not in pairs]
        if any(row.decks in missing for row in effective):
            raise ValueError("Champion duels require both directions of each cross-deck matchup")
        pairs.extend(missing)
        if self.eval_games % 2 and any(a == b for a, b in pairs):
            raise ValueError("Champion mirrors require an even train.eval_games budget")
        return pairs

    def anchor_at(self, iteration: int) -> float:
        if self.init is None or self.anchor_iterations <= 0:
            return 0.0
        return self.anchor_weight * max(0.0, 1.0 - (iteration - 1) / self.anchor_iterations)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def train(config: TrainConfig, *, resume: bool = False) -> None:
    limit = config.keep_last_evaluations
    validate_retention(limit, config.keep_iterations)
    run = Path(config.run_dir)
    checkpoint = load_checkpoint(run, config) if resume else None
    start = checkpoint["iteration"] + 1 if checkpoint is not None else 1
    if checkpoint is not None and start > config.iterations:
        print(f"{run}/latest.pt already at iteration {start - 1}. Increase --iterations above {start - 1} to continue.")
        return

    exports = Exports.read(run, start - 1) if resume and limit is not None else Exports()
    device = pick_device(config.device)
    torch.manual_seed(config.seed)
    saved = (checkpoint.get("train_config") or {}) if checkpoint is not None else {}
    if config.matchups is None and saved.get("matchups"):
        config.matchups = parse_matchups(saved["matchups"])
    anchor = load_anchor(config, device, start, resume=resume)
    if config.matchups is None:
        config.matchups = (Matchup(),)
    check_matchups(config.matchups)
    # Keep inherited fields unset in train_config so a new global setting still applies on resume.
    # The standalone JSON also works without the checkpoint, so fill every field there.
    if config.mix is None:
        config.mix = OpponentMix(**saved.get("mix", {}))
    if config.eval_opponents is None:
        config.eval_opponents = tuple(saved.get("eval_opponents", PPO_EVAL_OPPONENTS))
    if config.greedy_eval is None and saved.get("greedy_eval"):
        config.greedy_eval = GreedyOptions(**saved["greedy_eval"])
    effective = config.evaluation_rows()
    if config.scheduler is None:
        config.scheduler = ScheduleConfig(**saved.get("scheduler", {}))
    duels = config.champion_matchups()
    net = PolicyValueNet(config.net).to(device)
    if anchor is not None:
        net.load_state_dict(anchor.state_dict())
    optimizer = torch.optim.Adam(net.parameters(), lr=config.ppo.learning_rate, eps=1e-5)
    scaler = make_scaler(config.ppo, device)
    snapshots = {}
    if checkpoint is not None:
        snapshots = restore_checkpoint(checkpoint, net, optimizer, scaler, config.ppo.learning_rate)
        print(f"resuming {run}/latest.pt at iteration {start} with {len(snapshots)} snapshots")
    run.mkdir(parents=True, exist_ok=True)
    prior = checkpoint.get("champion") if checkpoint is not None else None
    champion = None
    if duels:
        if prior is None:
            champion = Champion(cpu_state(net), start - 1, config.eval_seed)
        else:
            champion = Champion(adapt_state(prior["weights"], checkpoint.get("vocab"), cpu_state(net)), prior["iteration"], prior["next_seed"])
        _export_champion(run, net, champion)
    # The champion iteration is monotone. Only a promotion improves it, even after the
    # score drops back towards 50% against the newly frozen opponent.
    options = replace(config.scheduler, threshold=0, threshold_mode="abs") if champion else config.scheduler
    schedule = LearningRate(optimizer, options, config.iterations, mode="max")
    if champion:
        schedule.observe(champion.iteration)
    if checkpoint is not None and saved.get("scheduler") == asdict(config.scheduler) and bool(prior) == bool(champion):
        schedule.resume(start - 1, checkpoint.get("scheduler"))
    save_matchups(run, effective)
    (run / "config.json").write_text(json.dumps(asdict(config), indent=2))

    collect_config = CollectConfig(
        net=config.net,
        mix=config.mix,
        matchups=effective,
        games_in_flight=config.games_in_flight,
        seed=config.seed + start,  # a resumed run doesn't replay the same games
        gamma=config.ppo.gamma,
        lam=config.ppo.lam,
        draw_reward=config.ppo.draw_reward,
    )
    inference_device = config.inference_device(device)
    print(
        f"{parameter_count(net) / 1e6:.2f}M parameters, update on {device}, "
        f"{config.workers} workers × {config.games_in_flight} games, {config.decisions_per_iteration} decisions per iteration"
        f", workers' inference on {inference_device or 'cpu'}"
    )
    board = Board(run, first_step=start)
    if config.gpu_inference and inference_device is None:
        print("--gpu-inference needs a GPU device and workers > 0: the workers run the network on their CPU")
    with Collectors(config.workers, collect_config, inference_device) as collectors, open(run / "metrics.jsonl", "a") as metrics_file, closing(board):
        if config.eval_initial and config.eval_games and not resume and champion is None:
            _evaluate(run, collectors, net, 0, config, board)
        sent_snapshots: set[str] = set()
        for iteration in range(start, config.iterations + 1):
            began = time.perf_counter()
            added = {name: state for name, state in snapshots.items() if name not in sent_snapshots}
            sent_snapshots |= set(added)
            task = CollectTask(
                iteration=iteration,
                weights=cpu_state(net),
                decisions=math.ceil(config.decisions_per_iteration / (collectors.count if config.reproducible else 1)),
                pool=list(snapshots),
                added=added,
                shared=not config.reproducible,
            )
            results = collectors.run(task)
            collected = time.perf_counter()
            rollouts = [rollout for rollout, _, _ in results if rollout is not None]
            rollout = concat(rollouts)
            anchor_weight = config.anchor_at(iteration)
            stats = update(
                net, optimizer, rollout, config.ppo, device,
                seed=config.seed * 100003 + iteration,
                anchor=anchor if anchor_weight > 0 else None,  # once faded, no extra forward pass
                anchor_weight=anchor_weight,
                scaler=scaler,
            )
            updated = time.perf_counter()
            if device.type == "mps":
                # Minibatches are trimmed to different shapes, and the MPS cache keeps blocks of every
                # shape: it reached 8 GB and ran out of memory after 21 iterations on an M5.
                torch.mps.empty_cache()

            summaries = [summary for _, game_summaries, _ in results for summary in game_summaries]
            record = {
                "iteration": iteration,
                "decisions": len(rollout),
                "games": len(summaries),
                "collect_seconds": round(collected - began, 2),
                "update_seconds": round(updated - collected, 2),
                # Weighted by the steps of each worker: with a shared count, they record different numbers.
                "policy_lag": sum(lag * len(r) for r, _, lag in results if r is not None) / len(rollout),
                "anchor_weight": round(anchor_weight, 4),
                "learning_rate": optimizer.param_groups[0]["lr"],
                **_game_stats(summaries),
                **{name: round(value, 5) for name, value in stats.items()},
            }
            if iteration % config.snapshot_every == 0:
                snapshots[f"snapshot:{iteration}"] = cpu_state(net)
                while len(snapshots) > config.max_snapshots:
                    snapshots.pop(next(iter(snapshots)))
            evaluate = iteration % config.eval_every == 0 or iteration == config.iterations
            save = iteration % config.checkpoint_every == 0 or evaluate
            schedule.step(iteration)
            # Fixed benchmarks with constant/cosine LR can still save before evaluation.
            save_first = champion is None and schedule.plateau is None
            if save and save_first:
                save_checkpoint(run, net, optimizer, scaler, iteration, snapshots, config, schedule, champion)
            if config.eval_games and evaluate:
                if champion:
                    record.update(champion.challenge(run, collectors, board, cpu_state(net), iteration,
                                                     duels, config.eval_games, config.champion_threshold))
                    schedule.observe(champion.iteration)
                else:
                    score = _evaluate(run, collectors, net, iteration, config, board)
                    if score is not None:
                        record["eval_mean_win_rate"] = score
                        schedule.observe(score)
            if save and not save_first:
                save_checkpoint(run, net, optimizer, scaler, iteration, snapshots, config, schedule, champion)
                if champion and record.get("champion_promoted"):
                    _export_champion(run, net, champion)
            promoted = bool(record.get("champion_promoted"))
            # Keep full resume saves on their own cadence, even with zero lightweight exports.
            export = save if limit is None else evaluate and limit > 0
            if export or iteration in config.keep_iterations or (config.keep_promotions and promoted):
                export_iteration(run, net, iteration)
                record["evaluation_checkpoint"] = evaluate
                exports.add(run, iteration, evaluate, promoted)
            record["next_learning_rate"] = schedule.rate
            metrics_file.write(json.dumps(record) + "\n")
            metrics_file.flush()
            if evaluate and limit is not None:
                exports.remove(exports.obsolete(limit, config.keep_promotions, config.keep_iterations))
            board.iteration(iteration, record)
            print(_line(record), flush=True)


def _game_stats(summaries) -> dict:
    """Win rate per opponent, game length, draws and games reaching the turn limit."""
    by_opponent = defaultdict(list)
    for summary in summaries:
        if summary.learner_result is not None:
            by_opponent[summary.opponent].append(summary.learner_result)
    total = max(1, len(summaries))
    stats = {f"win_rate[{opponent}]": round(sum(r > 0 for r in results) / len(results), 3) for opponent, results in by_opponent.items()}
    stats["turns"] = round(sum(summary.turns for summary in summaries) / total, 1)
    stats["draw_share"] = round(sum(summary.learner_result not in (1.0, -1.0) and summary.learner_result is not None for summary in summaries) / total, 3)
    stats["turn_limit_share"] = round(sum(summary.end_reason == "turn limit" for summary in summaries) / total, 3)
    return stats


def _line(record: dict) -> str:
    wins = " ".join(f"{name[9:-1]} {value:.0%}" for name, value in record.items() if name.startswith("win_rate["))
    return (
        f"it {record['iteration']:>5}  lr {record['learning_rate']:.3g}  {record['decisions']:>6} dec  {record['games']:>4} games  "
        f"collect {record['collect_seconds']:>5.1f}s  update {record['update_seconds']:>5.1f}s  "
        f"ent {record['entropy']:.3f}  kl {record['approx_kl']:.4f}  clip {record['clip_fraction']:.2f}  "
        f"ev {record['explained_variance']:.2f}  lag {record['policy_lag']:.1f}  turns {record['turns']:.0f}  {wins}"
        + (f"  anchor {record['anchor_weight']:.2f} kl {record['anchor_kl']:.3f}" if "anchor_kl" in record else "")
    )


def _export_champion(run: Path, net: PolicyValueNet, champion: Champion) -> None:
    checkpoint = net.checkpoint() | {"state": champion.weights, "iteration": champion.iteration}
    torch.save(checkpoint, run / "champion.tmp")
    (run / "champion.tmp").replace(run / "champion.pt")


def _evaluate(run: Path, collectors: Collectors, net, iteration: int, config: TrainConfig, board: Board) -> float | None:
    rates = defaultdict(list)
    weights = cpu_state(net)
    with open(run / "evaluations.jsonl", "a") as file:
        for matchup, opponent in evaluations(config.evaluation_rows(), config.eval_opponents):
            record = {"iteration": iteration} | evaluate_against(collectors, weights, opponent, config.eval_seed, config.eval_games, matchup)
            file.write(json.dumps(record) + "\n")
            board.evaluation(iteration, record)
            rates[matchup].append(record["wins"] / record["games"])
    # Give every evaluated matchup equal influence, even if some have more opponents.
    if not rates:
        return None
    return sum(sum(values) / len(values) for values in rates.values()) / len(rates)
