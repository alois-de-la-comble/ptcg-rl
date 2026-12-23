"""The training loop: collect in workers, update on the GPU, evaluate, save (docs/ppo.html, section 8).

A run lives in one directory:
- `metrics.jsonl`: one line per iteration (losses, KL, clip fraction, win rates in training games, timings);
- `evaluations.jsonl`: win rate against fixed opponents on fixed seeds, the network playing its most
  likely option, as it does against a human;
- `latest.pt` and `iteration_XXXXXX.pt`: checkpoints. Each one is also an agent:
  `policy:checkpoint=runs/<name>/latest.pt`;
- `bank.jsonl`, with a bank of hard positions (bank.py): the bank after the last iteration.
"""

from __future__ import annotations

import json
from contextlib import closing
import math
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from .board import Board
from .bank import Bank, BankConfig
from .network import NetConfig, PolicyValueNet, adapt_state, current_vocab, parameter_count
from .ppo import PPOConfig, make_scaler, update
from .preferences import update_preferences
from .rollout import concat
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
    mix: OpponentMix = field(default_factory=OpponentMix)
    snapshot_every: int = 10  # iterations between two snapshots added to the opponent pool
    max_snapshots: int = 20
    checkpoint_every: int = 20  # a stopped run loses at most this many iterations
    # Evaluation games are mostly greedy's thinking: every 20 iterations they took 10 to 25 % of the time.
    eval_every: int = 50
    eval_games: int = 400  # in total, split among the workers
    eval_opponents: tuple[str, ...] = ("greedy:plan_depth=0",)
    eval_seed: int = 10**15  # far from the training seeds
    device: str = "auto"
    # Run the workers' forward passes on `device` in this process, batched across workers, instead of
    # on a CPU copy in each worker (workers.py). Only with a GPU device and workers > 0.
    gpu_inference: bool = False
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
    # The bank of hard positions (bank.py): off unless bank.enabled.
    bank: BankConfig = field(default_factory=BankConfig)
    restart_positions: int = 64  # bank positions sent with each task, for the workers' restarts
    # Puzzle sets (data/puzzles/<name>.json) scored at every evaluation; scripts/train.py adds "absolutions".
    puzzles: tuple[str, ...] = ()

    def anchor_at(self, iteration: int) -> float:
        if self.init is None or self.anchor_iterations <= 0:
            return 0.0
        return self.anchor_weight * max(0.0, 1.0 - (iteration - 1) / self.anchor_iterations)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _cpu_state(net: PolicyValueNet) -> dict:
    return {name: tensor.detach().to("cpu", copy=True) for name, tensor in net.state_dict().items()}


def train(config: TrainConfig, *, resume: bool = False) -> None:
    run = Path(config.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    device = pick_device(config.device)
    torch.manual_seed(config.seed)

    checkpoint = None
    if resume and (run / "latest.pt").exists():
        # On the CPU: snapshots go to the workers as they are, and load_state_dict moves the rest to `device`.
        checkpoint = torch.load(run / "latest.pt", map_location="cpu", weights_only=False)
        if config.init is None:  # a warm-started run resumes with its anchor without repeating --init
            saved = checkpoint.get("train_config", {})
            for name in ("init", "anchor_weight", "anchor_iterations"):
                setattr(config, name, saved.get(name, getattr(config, name)))
    anchor = None
    if config.init is not None:
        cloned = torch.load(config.init, map_location="cpu", weights_only=False)
        config.net = NetConfig(**cloned["config"])
        anchor = PolicyValueNet.from_checkpoint(cloned).to(device).eval()
        for parameter in anchor.parameters():
            parameter.requires_grad_(False)
    net = PolicyValueNet(config.net).to(device)
    if anchor is not None:
        net.load_state_dict(anchor.state_dict())
    optimizer = torch.optim.Adam(net.parameters(), lr=config.ppo.learning_rate, eps=1e-5)
    scaler = make_scaler(config.ppo, device)
    start, snapshots = 1, {}
    if checkpoint is not None:
        vocab, fresh = checkpoint.get("vocab"), _cpu_state(net)  # snapshots stay on the CPU for the workers
        net.load_state_dict(adapt_state(checkpoint["state"], vocab, fresh))
        if vocab == current_vocab():
            optimizer.load_state_dict(checkpoint["optimizer"])
            for group in optimizer.param_groups:  # the state dict brings back the saved rate: --learning-rate wins
                group["lr"] = config.ppo.learning_rate
        else:  # Adam's moments are stored by parameter order and shape, which changed
            print("the checkpoint predates data/vocab.json or has other vocabularies: Adam's moments start again")
        if checkpoint.get("scaler") and scaler.is_enabled():
            scaler.load_state_dict(checkpoint["scaler"])
        start = checkpoint["iteration"] + 1
        snapshots = {name: adapt_state(state, vocab, fresh) for name, state in checkpoint.get("snapshots", {}).items()}
        print(f"resuming {run} at iteration {start}")
    (run / "config.json").write_text(json.dumps(asdict(config), indent=2))

    collect_config = CollectConfig(
        net=config.net,
        mix=config.mix,
        games_in_flight=config.games_in_flight,
        seed=config.seed + start,  # a resumed run doesn't replay the same games
        gamma=config.ppo.gamma,
        lam=config.ppo.lam,
        draw_reward=config.ppo.draw_reward,
        bank=config.bank if config.bank.enabled or config.bank.preferences else None,
    )
    print(
        f"{parameter_count(net) / 1e6:.2f}M parameters, update on {device}, "
        f"{config.workers} workers × {config.games_in_flight} games, {config.decisions_per_iteration} decisions per iteration"
        + (f", workers' inference on {device}" if config.gpu_inference else "")
    )
    bank = None
    if config.bank.preferences:
        b = config.bank
        print(
            f"preferences: each worker mines {b.mine} decisions and verifies up to {b.verify}, "
            f"{b.rollouts // 2} selection + {b.rollouts - b.rollouts // 2} confirmation rollouts, "
            f"gain over favourite > {b.threshold} by {b.z} SE. After PPO: up to {b.preference_pairs} fresh pairs, "
            f"SGD lr {b.preference_lr}, KL budget {b.preference_kl} on up to {b.preference_probe} decisions"
        )
    if config.bank.enabled:
        bank = Bank.load(run / "bank.jsonl", config.bank) if resume else Bank(config.bank)
        b = config.bank
        print(
            f"bank: {len(bank)} positions, capacity {b.capacity}; each worker mines {b.mine} decisions and verifies the top "
            f"{b.verify} per iteration ({b.options} options + the value head's favourite, up to {b.rollouts} full-game rollouts, "
            f"held-out gain > {b.threshold} by {b.z} SE); up to {b.restart:.0%} of new games restart from the bank (all of it from {b.restart_full} positions on); "
            f"{b.rows} positions per update, each row weighing {b.weight} self-play rows"
        )
    bank_rng = np.random.default_rng([config.seed, start, 17])
    board = Board(run, first_step=start)
    inference_device = device if config.gpu_inference and device.type != "cpu" and config.workers > 0 else None
    if config.gpu_inference and inference_device is None:
        print("--gpu-inference needs a GPU device and workers > 0: the workers run the network on their CPU")
    with Collectors(config.workers, collect_config, inference_device) as collectors, open(run / "metrics.jsonl", "a") as metrics_file, closing(board):
        sent_snapshots: set[str] = set()
        for iteration in range(start, config.iterations + 1):
            began = time.perf_counter()
            added = {name: state for name, state in snapshots.items() if name not in sent_snapshots}
            sent_snapshots |= set(added)
            task = CollectTask(
                iteration=iteration,
                weights=_cpu_state(net),
                decisions=math.ceil(config.decisions_per_iteration / (collectors.count if config.reproducible else 1)),
                pool=list(snapshots),
                added=added,
                shared=not config.reproducible,
                restarts=[entry.position for entry in bank.sample(config.restart_positions, iteration, bank_rng, replace=True)] if bank else [],
                restart_share=bank.restart_share() if bank else 0.0,
            )
            results = collectors.run(task)
            collected = time.perf_counter()
            rollouts = [rollout for rollout, _, _ in results if rollout is not None]
            rollout = concat(rollouts)
            bank_rows, bank_stats = (_bank_step(bank, collectors, net, iteration, device, bank_rng) if bank is not None else (None, {}))
            anchor_weight = config.anchor_at(iteration)
            stats = update(
                net, optimizer, rollout, config.ppo, device,
                seed=config.seed * 100003 + iteration,
                anchor=anchor if anchor_weight > 0 else None,  # once faded, no extra forward pass
                anchor_weight=anchor_weight,
                scaler=scaler,
                branch=bank_rows,
                branch_weight=bank.config.weight if bank_rows is not None else 0.0,
                branch_value_weight=0.0,  # the stored Q is the outcome under an older policy
            )
            if bank is not None:
                bank.save(run / "bank.jsonl")
            if config.bank.preferences:
                bank_stats = update_preferences(net, rollout, collectors.reports, config.bank, device, bank_rng)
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
                **bank_stats,
                **{name: round(value, 5) for name, value in stats.items()},
            }
            metrics_file.write(json.dumps(record) + "\n")
            metrics_file.flush()
            board.iteration(iteration, record)
            print(_line(record), flush=True)

            if iteration % config.snapshot_every == 0:
                snapshots[f"snapshot:{iteration}"] = _cpu_state(net)
                while len(snapshots) > config.max_snapshots:
                    snapshots.pop(next(iter(snapshots)))
            last = iteration == config.iterations
            if iteration % config.checkpoint_every == 0 or iteration % config.eval_every == 0 or last:
                _save(run, net, optimizer, scaler, iteration, snapshots, config)
            if iteration % config.eval_every == 0 or last:
                _evaluate(run, collectors, net, iteration, config, board)


def _game_stats(summaries) -> dict:
    """Win rate of the learner per opponent in this iteration's training games, game length, deck outs."""
    by_opponent = defaultdict(list)
    for summary in summaries:
        if summary.learner_result is not None:
            by_opponent[summary.opponent].append(summary.learner_result)
    reasons = Counter(summary.end_reason for summary in summaries)
    total = max(1, len(summaries))
    stats = {f"win_rate[{opponent}]": round(sum(r > 0 for r in results) / len(results), 3) for opponent, results in by_opponent.items()}
    stats["turns"] = round(sum(summary.turns for summary in summaries) / total, 1)
    stats["deck_out_share"] = round(reasons.get("deck out", 0) / total, 3)
    stats["draw_share"] = round(sum(summary.learner_result not in (1.0, -1.0) and summary.learner_result is not None for summary in summaries) / total, 3)
    stats["turn_limit_share"] = round(reasons.get("turn limit", 0) / total, 3)
    return stats


def _bank_step(bank: Bank, collectors: Collectors, net, iteration: int, device, rng) -> tuple:
    """Add the workers' accepted positions, score the bank with the current network, retire and evict, and
    draw the positions whose rows join this update. Returns (rows or None, numbers to log)."""
    began = time.perf_counter()
    reports = [report for report in collectors.reports if report is not None]
    verified = [item for report in reports for item in report.verified]
    rejected = [item for item in verified if not item.accepted]
    added = bank.add(verified, iteration)
    refreshed = bank.refresh(net, iteration, device)
    rows = bank.rows(bank.sample(bank.config.rows, iteration, rng), iteration)
    started = sum(report.games_started for report in reports)
    accepted = [item for item in verified if item.accepted]
    stats = {
        "bank_size": len(bank),
        "bank_added": added,
        "bank_retired_solved": refreshed["retired_solved"],
        "bank_retired_aged": refreshed["retired_aged"],
        "bank_evicted": refreshed["evicted"],
        "bank_verified": len(verified),
        "bank_accepted": len(accepted),
        "bank_accept_rate": round(len(accepted) / len(verified), 3) if verified else 0.0,
        "bank_accepted_gain": round(float(np.mean([item.held_out for item in accepted])), 4) if accepted else 0.0,
        "bank_rollouts": round(float(np.mean([item.rollouts for item in verified])), 1) if verified else 0.0,
        # Among the rejected: the best option by the rollouts was the policy's favourite, or the value head's.
        "bank_rejected_policy_right": sum(item.policy_right for item in rejected),
        "bank_rejected_value_right": sum(item.value_right for item in rejected),
        "bank_regret": round(refreshed["regret"], 4),
        "bank_mass": round(refreshed["mass"], 4),
        "bank_rows": 0 if rows is None else len(rows),
        "bank_restart_share": round(sum(report.restarts for report in reports) / started, 3) if started else 0.0,
        "bank_verify_seconds": round(max((report.seconds for report in reports), default=0.0), 2),
        "bank_main_seconds": round(time.perf_counter() - began, 2),
    }
    return rows, stats


def _line(record: dict) -> str:
    wins = " ".join(f"{name[9:-1]} {value:.0%}" for name, value in record.items() if name.startswith("win_rate["))
    preferences = ""
    if "preference_candidates" in record:
        preferences = (
            f"  preferences {record['preference_confirmed']}/{record['preference_candidates']} confirmed"
            f"  stale {record['preference_stale']}  pairs {record['preference_pairs']}"
        )
        if record["preference_pairs"]:
            kl = record["preference_kl"]
            preferences += f"  loss {record['preference_loss']:.3f}  kl {kl:.3g}" if kl is not None else "  nonfinite KL"
            if record["preference_rejected"]:
                preferences += "  rolled back"
    return (
        f"it {record['iteration']:>5}  {record['decisions']:>6} dec  {record['games']:>4} games  "
        f"collect {record['collect_seconds']:>5.1f}s  update {record['update_seconds']:>5.1f}s  "
        f"ent {record['entropy']:.3f}  kl {record['approx_kl']:.4f}  clip {record['clip_fraction']:.2f}  "
        f"ev {record['explained_variance']:.2f}  lag {record['policy_lag']:.1f}  turns {record['turns']:.0f}  deckout {record['deck_out_share']:.0%}  {wins}"
        + (f"  anchor {record['anchor_weight']:.2f} kl {record['anchor_kl']:.3f}" if "anchor_kl" in record else "")
        + preferences
        + (
            f"  bank {record['bank_size']} +{record['bank_added']} -{record['bank_retired_solved']}s-{record['bank_retired_aged']}a "
            f"ver {record['bank_verified']} acc {record['bank_accepted']} (rej: pi {record['bank_rejected_policy_right']} "
            f"v {record['bank_rejected_value_right']}) regret {record['bank_regret']:.3f} restart {record['bank_restart_share']:.0%} "
            f"verify {record['bank_verify_seconds']:.1f}s main {record['bank_main_seconds']:.1f}s"
            + (
                f" rows {record['bank_rows']} clip {record['branch_clip_fraction']:.2f} kl {record['branch_kl']:.3f}"
                + (" stopped" if record.get("stopped_by_branch") else "")
                if "branch_clip_fraction" in record else ""
            )
            if "bank_size" in record else ""
        )
    )


def _save(run: Path, net, optimizer, scaler, iteration: int, snapshots: dict, config: TrainConfig) -> None:
    checkpoint = net.checkpoint() | {
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler.is_enabled() else None,
        "iteration": iteration,
        "snapshots": snapshots,
        "train_config": asdict(config),
    }
    torch.save(checkpoint, run / "latest.tmp")
    (run / "latest.tmp").replace(run / "latest.pt")
    torch.save(net.checkpoint(), run / f"iteration_{iteration:06d}.pt")  # small: network only


def _evaluate(run: Path, collectors: Collectors, net, iteration: int, config: TrainConfig, board: Board) -> None:
    weights = _cpu_state(net)
    with open(run / "evaluations.jsonl", "a") as file:
        for opponent in config.eval_opponents:
            record = {"iteration": iteration} | evaluate_against(collectors, weights, opponent, config.eval_seed, config.eval_games)
            file.write(json.dumps(record) + "\n")
            board.evaluation(iteration, record)
        for name in config.puzzles:  # the best move measured by rollouts, on held-out positions
            from .puzzles import load, solve, summary

            device = next(net.parameters()).device
            score = summary(solve(net, load(name), device))
            print(
                f"  puzzles {name}: solved {score['solved']}/{score['total']}, mass on good moves {score['accepted_mass']:.3f}, "
                f"mean regret {score['regret']:.3f}",
                flush=True,
            )
            record = {"iteration": iteration, "opponent": f"puzzles:{name}"} | {key: round(value, 4) for key, value in score.items()}
            file.write(json.dumps(record) + "\n")
            board.scalars(iteration, f"puzzles/{name}", {key: value for key, value in score.items() if key != "total"})
