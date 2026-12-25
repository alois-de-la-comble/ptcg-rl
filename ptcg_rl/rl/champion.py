"""Paired PPO evaluations against a frozen copy of the last promoted policy."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .board import Board
from .workers import Collectors, DuelTask


@dataclass
class Champion:
    weights: dict
    iteration: int
    next_seed: int

    def challenge(self, run: Path, collectors: Collectors, board: Board, weights: dict, iteration: int,
                  matchups: list[tuple[str, str]], games: int, threshold: float) -> dict:
        """One paired contest across all ordered matchups. Both directions share a deal."""
        results = defaultdict(list)
        seeds = {}
        for matchup in matchups:
            if matchup in results:
                continue
            deals = games // 2 if matchup[0] == matchup[1] else games
            seeds[matchup] = seeds[matchup[::-1]] = self.next_seed
            task = DuelTask(weights, self.weights, self.next_seed, deals, collectors.count, matchup)
            for chunk in collectors.run(task):
                for _, a, b in chunk:
                    results[matchup].append(a)
                    results[matchup[::-1]].append(b)
            self.next_seed += deals

        if any(len(results[pair]) != games for pair in matchups):
            raise RuntimeError("Incomplete paired evaluation")
        total = games * len(matchups)
        wins = sum(row.count(1) for row in results.values())
        draws = sum(row.count(0) for row in results.values())
        score = (wins + draws / 2) / total
        promoted = score >= threshold
        metrics = {
            "champion_iteration": self.iteration, "champion_score": score,
            "champion_threshold": threshold, "champion_promoted": promoted,
            "champion_pairs": total // 2,
        }
        with (run / "evaluations.jsonl").open("a") as log:
            for matchup in matchups:
                outcomes = results[matchup]
                won, draws = outcomes.count(1), outcomes.count(0)
                row = {
                    "iteration": iteration, "opponent": "champion", "matchup": ":".join(matchup),
                    "games": len(outcomes), "wins": won, "draws": draws, "win_rate": won / len(outcomes),
                    "score": (won + draws / 2) / len(outcomes), "first_seed": seeds[matchup], **metrics,
                }
                log.write(json.dumps(row) + "\n")
                board.evaluation(iteration, row)
        print(f"  vs champion {self.iteration}: {score:.2%} over {total // 2} pairs, target {threshold:.2%} "
              f"({'promoted' if promoted else 'retained'})", flush=True)
        if promoted:
            self.weights, self.iteration = weights, iteration
        return metrics | {"eval_mean_win_rate": wins / total}
