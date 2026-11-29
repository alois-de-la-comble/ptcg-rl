"""Fit the weights of Φ's components on the outcome of heuristic games (docs/heuristic.md, "Fitted weights").

    uv run python scripts/fit_weights.py                       # 2000 games of greedy:plan_depth=0 against itself
    GAMES=500 AGENT="greedy" uv run python scripts/fit_weights.py

At the start of each turn, the components of Φ seen by the player whose turn it is are recorded,
labelled 1 if that player wins. A logistic regression without intercept, P(win) = σ(Σ wᵢ xᵢ),
gives the weights. The last 20 % of the games are kept aside to compare the fit with the hand weights.
"""
import math
import multiprocessing
import os
import sys

from ptcg_rl.agents import make_agent
from ptcg_rl.engine import Game, observe
from ptcg_rl.heuristic.evaluation import evaluate_position
from ptcg_rl.heuristic.position import position_from_observation

GAMES = int(os.environ.get("GAMES", 2000))
AGENT = os.environ.get("AGENT", "greedy:plan_depth=0")
COMPONENTS = ("prizes", "hand", "board", "last_pokemon")


def component_vector(observation: dict) -> list[float]:
    """The components of Φ for the player who sees `observation` (last_pokemon: the difference of risks)."""
    evaluation = evaluate_position(position_from_observation(observation))
    values = evaluation.values
    last_pokemon = values.get("last_pokemon_risk_opponent", 0.0) - values.get("last_pokemon_risk_me", 0.0)
    return [evaluation.components["prizes"], evaluation.components["hand"], evaluation.components["board"], last_pokemon]


def play_and_record(seed: int) -> list[tuple[list[float], int]]:
    """(components, 1 if the player to move won) at the first main decision of each turn."""
    agents = [make_agent(AGENT), make_agent(AGENT)]
    game = Game(seed=seed)
    for seat, agent in enumerate(agents):
        agent.start_game(seat, seed)
    samples: list[tuple[list[float], int]] = []
    recorded_turns = set()
    while not game.done:
        decision = game.pending
        observation = observe(game, decision.player)
        if decision.kind == "main" and game.turn not in recorded_turns:
            recorded_turns.add(game.turn)
            samples.append((component_vector(observation), decision.player))
        game.step(agents[decision.player].choose(observation))
    if game.winner is None:
        return []
    return [(vector, int(player == game.winner)) for vector, player in samples]


def fit_logistic(samples: list[tuple[list[float], int]], iterations: int = 30, ridge: float = 1e-3) -> list[float]:
    """Newton's method on the log-likelihood, no intercept, a small ridge for stability."""
    size = len(samples[0][0])
    weights = [0.0] * size
    for _ in range(iterations):
        gradient = [0.0] * size
        hessian = [[0.0] * size for _ in range(size)]
        for vector, label in samples:
            probability = 1 / (1 + math.exp(-sum(w * x for w, x in zip(weights, vector))))
            for i in range(size):
                gradient[i] += (label - probability) * vector[i]
                for j in range(size):
                    hessian[i][j] += probability * (1 - probability) * vector[i] * vector[j]
        for i in range(size):
            gradient[i] -= ridge * weights[i]
            hessian[i][i] += ridge
        step = _solve(hessian, gradient)
        weights = [w + s for w, s in zip(weights, step)]
        if max(abs(s) for s in step) < 1e-9:
            break
    return weights


def _solve(matrix: list[list[float]], vector: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting."""
    size = len(vector)
    rows = [row[:] + [value] for row, value in zip(matrix, vector)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(rows[row][column]))
        rows[column], rows[pivot] = rows[pivot], rows[column]
        for row in range(column + 1, size):
            factor = rows[row][column] / rows[column][column]
            for k in range(column, size + 1):
                rows[row][k] -= factor * rows[column][k]
    solution = [0.0] * size
    for row in reversed(range(size)):
        solution[row] = (rows[row][size] - sum(rows[row][k] * solution[k] for k in range(row + 1, size))) / rows[row][row]
    return solution


def scores(weights: list[float], samples: list[tuple[list[float], int]]) -> tuple[float, float]:
    """(mean log-loss, accuracy) of P(win) = σ(Σ wᵢ xᵢ)."""
    loss, correct = 0.0, 0
    for vector, label in samples:
        logit = sum(w * x for w, x in zip(weights, vector))
        probability = min(max(1 / (1 + math.exp(-logit)), 1e-12), 1 - 1e-12)
        loss -= math.log(probability if label else 1 - probability)
        correct += (logit > 0) == bool(label) if logit != 0 else 0
    return loss / len(samples), correct / len(samples)


if __name__ == "__main__":
    print(f"{GAMES} games of {AGENT} against itself", flush=True)
    with multiprocessing.Pool(os.cpu_count()) as pool:
        games = pool.map(play_and_record, range(GAMES), chunksize=10)
    split = int(0.8 * len(games))
    train = [sample for game in games[:split] for sample in game]
    test = [sample for game in games[split:] for sample in game]
    print(f"{len(train)} training positions, {len(test)} test positions", flush=True)
    fitted = fit_logistic(train)
    hand_weights = [1.0, 0.1, 1.0, 20.0]
    # The hand weights are on an arbitrary scale: compare them at their best scale, fitted on one feature.
    hand_phi = [([sum(w * x for w, x in zip(hand_weights, vector))], label) for vector, label in train]
    scale = fit_logistic(hand_phi)[0]
    scaled_hand = [scale * w for w in hand_weights]
    print("weights      " + "  ".join(f"{name:>12}" for name in COMPONENTS))
    print("hand (×%.3f) " % scale + "  ".join(f"{w:12.3f}" for w in scaled_hand))
    print("fitted       " + "  ".join(f"{w:12.3f}" for w in fitted))
    for label, weights in (("hand", scaled_hand), ("fitted", fitted)):
        loss, accuracy = scores(weights, test)
        print(f"{label:<8} test log-loss {loss:.4f}  accuracy {100 * accuracy:.1f} %")
    ratio = [w / fitted[0] for w in fitted]
    spec = ",".join(f"{name}={value:.3g}" for name, value in zip(COMPONENTS, ratio))
    print(f"agent spec (prizes = 1): greedy:{spec}")
    sys.exit(0)
