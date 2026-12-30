"""Retention of numbered PPO exports, independent of the full resume checkpoint."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_LIMIT = 10  # compare_absolutions.py uses the last ten evaluations


def parse_limit(value: str) -> int | None:
    return None if value == "all" else int(value)


def validate_retention(limit: int | None, pinned: tuple[int, ...]) -> None:
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("keep_last_evaluations must be nonnegative or null")
    if any(type(i) is not int or i <= 0 for i in pinned):
        raise ValueError("keep_iterations must contain positive integers")


@dataclass
class Exports:
    files: dict[int, Path] = field(default_factory=dict)
    evaluations: set[int] = field(default_factory=set)
    promotions: set[int] = field(default_factory=set)

    def add(self, run: Path, iteration: int, evaluation: bool, promoted: bool) -> None:
        self.files[iteration] = run / f"iteration_{iteration:06d}.pt"
        if evaluation:
            self.evaluations.add(iteration)
        if promoted:
            self.promotions.add(iteration)

    @classmethod
    def read(cls, run: Path, through: int, *, legacy: bool = False) -> Exports:
        """Only explicit cleanup may manage exports predating the retention marker."""
        exports = cls()
        log = run / "metrics.jsonl"
        if not log.is_file():
            return exports
        existing = {p.name for p in run.glob("iteration_*.pt") if not p.is_symlink() and p.is_file()}
        if not existing:
            return exports
        with log.open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if legacy:
                        raise  # offline cleanup requires an intact log
                    continue  # a partial line after a crash must not block PPO resume
                i = row["iteration"]
                if not legacy and "evaluation_checkpoint" not in row:
                    continue
                if 0 < i <= through and f"iteration_{i:06d}.pt" in existing:
                    evaluated = row.get("evaluation_checkpoint") or "champion_score" in row or "eval_mean_win_rate" in row
                    exports.add(run, i, evaluated, row.get("champion_promoted", False))
        # Early fixed-opponent runs logged evaluations only in this separate file.
        if legacy and (run / "evaluations.jsonl").is_file():
            with (run / "evaluations.jsonl").open() as stream:
                for line in stream:
                    row = json.loads(line)
                    i = row["iteration"]
                    if i in exports.files:
                        exports.evaluations.add(i)
                        if row.get("champion_promoted"):
                            exports.promotions.add(i)
        return exports

    def obsolete(self, limit: int | None, promotions: bool, pinned: tuple[int, ...]) -> list[int]:
        validate_retention(limit, pinned)
        if limit is None:
            return []
        # Legacy runs with no evaluation information fall back to their last N saves.
        window = sorted(self.evaluations or self.files, reverse=True)[:limit]
        keep = set(window).union(pinned)
        if promotions:
            keep.update(self.promotions)
        return sorted(self.files.keys() - keep)

    def remove(self, iterations: list[int]) -> None:
        for i in iterations:
            self.files.pop(i).unlink(missing_ok=True)
            self.evaluations.discard(i)
            self.promotions.discard(i)
