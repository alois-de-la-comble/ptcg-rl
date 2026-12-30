"""Read and write PPO checkpoints. Older files may contain only the network."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from .matchups import parse_matchups
from .network import NetConfig, PolicyValueNet, adapt_state, current_vocab

if TYPE_CHECKING:
    from .train import TrainConfig


def cpu_state(net: PolicyValueNet) -> dict:
    return {name: tensor.detach().to("cpu", copy=True) for name, tensor in net.state_dict().items()}


def load_checkpoint(run: Path, config: TrainConfig) -> dict:
    """Resolve the architecture and inherited KL settings before building the network."""
    path = run / "latest.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Cannot --resume without {path.resolve()}. Check --run or use --init for a new run.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if "state" not in checkpoint:
        raise ValueError(f"Cannot --resume from {path}: missing network weights (state).")

    saved = checkpoint.get("train_config") or {}
    network = checkpoint.get("config") or saved.get("net")
    if network is not None:
        config.net = NetConfig(**network)
    else:
        print(f"{path}: no network config, using {config.net}")
    if checkpoint.get("iteration") is None:
        print(f"{path}: no saved iteration, starting at iteration 1 with the saved weights")
        checkpoint["iteration"] = 0

    if config.init is None:
        for name in ("init", "anchor_weight", "anchor_iterations"):
            setattr(config, name, saved.get(name, getattr(config, name)))
        if config.init and config.anchor_at(checkpoint["iteration"] + 1) > 0 and not Path(config.init).is_file():
            print(f"{path}: saved KL anchor {config.init} missing, continuing without the KL penalty")
            config.init = None
    return checkpoint


def load_anchor(config: TrainConfig, device: torch.device, start: int, *, resume: bool) -> PolicyValueNet | None:
    """A fresh run needs the initial weights even if the KL penalty is off."""
    if config.init is None or (resume and config.anchor_at(start) <= 0):
        return None
    cloned = torch.load(config.init, map_location="cpu", weights_only=False)
    source = cloned.get("clone_config", cloned.get("train_config", {}))
    if config.matchups is None and source.get("matchups"):
        config.matchups = parse_matchups(source["matchups"])
    anchor = PolicyValueNet.from_checkpoint(cloned)
    if not resume:
        config.net = anchor.config
        print(f"initializing from {config.init} at iteration 1 with fresh Adam")
    elif config.net != anchor.config:
        raise ValueError("The KL anchor and the PPO checkpoint have different network configurations.")
    return anchor.to(device).eval().requires_grad_(False)


def restore_checkpoint(checkpoint: dict, net: PolicyValueNet, optimizer, scaler, learning_rate: float) -> dict:
    """Restore each available component independently and return the CPU opponent pool."""
    vocab, fresh = checkpoint.get("vocab"), cpu_state(net)
    net.load_state_dict(adapt_state(checkpoint["state"], vocab, fresh))
    if not checkpoint.get("optimizer"):
        print("No saved optimizer, starting with fresh Adam")
    elif vocab != current_vocab():
        # Adam's moments are indexed by parameter and shape, which may have changed.
        print("Missing or different vocabularies, starting with fresh Adam")
    else:
        optimizer.load_state_dict(checkpoint["optimizer"])
        for group in optimizer.param_groups:  # --learning-rate wins over the saved rate
            group["lr"] = learning_rate
    if checkpoint.get("scaler") and scaler.is_enabled():
        scaler.load_state_dict(checkpoint["scaler"])
    snapshots = checkpoint.get("snapshots") or {}
    return {name: adapt_state(state, vocab, fresh) for name, state in snapshots.items()}


def save_checkpoint(run: Path, net: PolicyValueNet, optimizer, scaler, iteration: int, snapshots: dict, config: TrainConfig, schedule, champion) -> None:
    network = net.checkpoint() | {"iteration": iteration}
    checkpoint = network | {
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler.is_enabled() else None,
        "snapshots": snapshots,
        "train_config": asdict(config),
        "scheduler": schedule.state_dict(),
        "champion": vars(champion) if champion else None,
    }
    torch.save(checkpoint, run / "latest.tmp")
    (run / "latest.tmp").replace(run / "latest.pt")


def export_iteration(run: Path, net: PolicyValueNet, iteration: int) -> None:
    path = run / f"iteration_{iteration:06d}.pt"
    temporary = path.with_suffix(".tmp")
    torch.save(net.checkpoint() | {"iteration": iteration}, temporary)
    temporary.replace(path)
