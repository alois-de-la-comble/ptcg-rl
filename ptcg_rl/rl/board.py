"""TensorBoard curves of a run, written next to its JSON lines (docs/training-on-ubuntu.md, step 8).

    uv run tensorboard --logdir runs      # then open http://127.0.0.1:6006

Every run directory under `runs/` becomes one run in TensorBoard, so runs can be compared on the same
charts. The JSON lines stay the reference for analysis; these curves are for watching.
"""

from __future__ import annotations

import re
from pathlib import Path

# Charts by group: the PPO update, the training games, speed. Names not listed go to "other/".
_GROUPS = {
    "ppo": ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction", "grad_norm", "explained_variance",
            "stopped_early", "gradient_steps", "skipped_steps", "anchor_kl", "anchor_weight", "mirror_share", "learning_rate", "next_learning_rate"),
    "games": ("turns", "draw_share", "turn_limit_share", "policy_lag", "games", "decisions"),
    "eval": ("eval_mean_win_rate", "champion_iteration", "champion_score", "champion_threshold",
             "champion_promoted", "champion_pairs"),
    "speed": ("collect_seconds", "update_seconds", "decisions_per_second"),
}
_GROUP_OF = {name: group for group, names in _GROUPS.items() for name in names}
_WIN_RATE = re.compile(r"win_rate\[(.+)\]")


class Board:
    """Scalars for TensorBoard. Does nothing if tensorboard isn't installed."""

    def __init__(self, run_dir: str | Path, *, first_step: int = 1):
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:  # tensorboard is in the "rl" group; without it, only the JSON lines are written
            self.writer = None
            return
        # purge_step: after a resume, curves restart from the checkpoint instead of overlapping the
        # iterations played after it and lost.
        self.writer = SummaryWriter(log_dir=str(run_dir), purge_step=first_step if first_step > 1 else None, flush_secs=30)

    def iteration(self, step: int, record: dict) -> None:
        """One line of metrics.jsonl."""
        if self.writer is None:
            return
        for name, value in record.items():
            if name in ("iteration", "evaluation_checkpoint") or not isinstance(value, (int, float)):
                continue
            if match := _WIN_RATE.fullmatch(name):
                tag = f"games/win_rate/{match.group(1)}"
            else:
                tag = f"{_GROUP_OF.get(name, 'other')}/{name}"
            self.writer.add_scalar(tag, value, step)
        seconds = record.get("collect_seconds", 0) + record.get("update_seconds", 0)
        if seconds and "decisions" in record:
            self.writer.add_scalar("speed/decisions_per_second", record["decisions"] / seconds, step)

    def evaluation(self, step: int, record: dict) -> None:
        """Per-matchup win rate and optional draw-adjusted score."""
        if self.writer is None:
            return
        tag = f"eval/win_rate/{record['matchup']}/{record['opponent']}"
        self.writer.add_scalar(tag, record["win_rate"], step)
        if "score" in record:
            self.writer.add_scalar(f"eval/score/{record['matchup']}/{record['opponent']}", record["score"], step)
        self.writer.flush()

    def scalars(self, step: int, group: str, values: dict) -> None:
        """Any numbers under one group, e.g. the cloning metrics of an epoch."""
        if self.writer is None:
            return
        for name, value in values.items():
            if isinstance(value, (int, float)) and name != "epoch":
                self.writer.add_scalar(f"{group}/{name}", value, step)
        self.writer.flush()

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
