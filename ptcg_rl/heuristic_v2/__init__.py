"""FROZEN copy of ptcg_rl/heuristic at commit 0692202: the second heuristic, the reference opponent
(`greedy_v2`) that later versions are measured against. Never edit it; improve ptcg_rl/heuristic."""

from .evaluation import Evaluation, evaluate, evaluate_position, features
from .position import Position, position_from_observation

__all__ = ["Evaluation", "evaluate", "evaluate_position", "features", "Position", "position_from_observation"]
