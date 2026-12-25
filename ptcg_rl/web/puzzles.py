"""Replay a generated puzzle pack without loading a checkpoint or changing the live game."""

import json
from pathlib import Path

from .session import Session


class PuzzlePack:
    def __init__(self, path: Path):
        data = json.loads(path.read_text())
        self.rollouts = data["rollouts"]
        self.checkpoint = data["checkpoint"]
        self.items = data["puzzles"]
        self.views = []
        for item in self.items:
            session = Session(item["seed"], item["human"], "random", history=item["history"])
            view = session.view()
            labels = [o["label"] for o in view["decision"]["options"]] if view["decision"] else []
            if (session.game.history != item["history"] or labels != item["labels"] or len(labels) < 2
                    or len(labels) != len(item["q"]) or item["policy"] not in range(len(labels))):
                raise ValueError(f"Puzzle {len(self.views) + 1} no longer matches the engine. Regenerate the pack.")
            view["players"][1 - session.human]["label"] = "Opponent"
            self.views.append(view)

    def request(self, number: int, choice: int | None) -> dict:
        if type(number) is not int or not 0 <= number < len(self.items):
            raise ValueError("Invalid puzzle")
        if choice is None:
            return self.views[number]
        item = self.items[number]
        labels, q = item["labels"], item["q"]
        if type(choice) is not int or not 0 <= choice < len(q):
            raise ValueError("Invalid move")
        best = max(range(len(q)), key=q.__getitem__)
        return {
            "correct": choice == best, "chosen": labels[choice], "chosenQ": q[choice],
            "best": labels[best], "bestQ": q[best], "policy": labels[item["policy"]], "rollouts": self.rollouts,
        }
