"""Play games between agents and summarize the results.

Two agents, called A and B, play a series of seeded games. With `swap_seats`, they
exchange seats every other game, so neither always sits in seat 0. Who plays first is
decided by the engine's coin flip, as in a real game.

Each agent keeps its deck when seats are swapped: the matchup ("deck:against", see
engine/decks.py) gives the deck of A, then the deck of B. The Absolutions mirror by default.
"""

from __future__ import annotations

import collections
import math
import multiprocessing
import statistics
from dataclasses import dataclass
from typing import Callable, Sequence

from .agents import Agent, agent_plays, make_agent
from .engine import Decision, Deck, Game, load_deck, observe
from .engine.decks import MIRROR
from .engine.game import PRIZES

LABELS = ("A", "B")


@dataclass(frozen=True)
class GameRecord:
    seed: int
    seats: tuple[str, str]  # label ("A" or "B") of the agent in seat 0 and seat 1
    winner: str | None  # label of the winner, None for a draw
    first: str  # label of the agent that went first
    end_reason: str
    turns: int
    decisions: int
    prizes_taken: tuple[int, int]  # by A, by B
    matchup: tuple[str, str] = MIRROR  # deck of A, deck of B


# Called before each answer is applied: (game, decision, observation of the deciding player, chosen index).
DecisionHook = Callable[[Game, Decision, dict, int], None]


def play_game(
    agents: Sequence[Agent], seed: int, *, decks: tuple[Deck, Deck] | None = None, keep_log: bool = False, on_decision: DecisionHook | None = None
) -> Game:
    """Play one game; `agents[i]` sits in seat i and plays `decks[i]` (the Absolutions mirror by default).
    Returns the finished game.

    `on_decision` sees every decision with the observation the agent got and the agent's answer, before
    the answer is applied: it is the place to record samples or trajectories."""
    game = Game(decks=decks, seed=seed, keep_log=keep_log)
    for seat, agent in enumerate(agents):
        agent.start_game(seat, seed)
    while not game.done:
        decision = game.pending
        observation = observe(game, decision.player)
        choice = agents[decision.player].choose(observation)
        if on_decision is not None:
            on_decision(game, decision, observation, choice)
        game.step(choice)
    return game


def seats_for(game_number: int, swap_seats: bool) -> tuple[str, str]:
    return ("B", "A") if swap_seats and game_number % 2 else ("A", "B")


def record_game(agent_names: Sequence[str], seed: int, seats: tuple[str, str], matchup: tuple[str, str] = MIRROR) -> GameRecord:
    """Build both agents, play one game and describe its outcome."""
    by_label = dict(zip(LABELS, agent_names))
    deck_by_label = dict(zip(LABELS, matchup))
    agents = [make_agent(by_label[label]) for label in seats]
    game = play_game(agents, seed, decks=(load_deck(deck_by_label[seats[0]]), load_deck(deck_by_label[seats[1]])))
    prizes_taken = {label: PRIZES - len(game.players[seat].prizes) for seat, label in enumerate(seats)}
    return GameRecord(
        seed=seed,
        seats=seats,
        winner=None if game.winner is None else seats[game.winner],
        first=seats[game.first_player],
        end_reason=game.end_reason,
        turns=game.turn,
        decisions=len(game.history),
        prizes_taken=(prizes_taken["A"], prizes_taken["B"]),
        matchup=(matchup[0], matchup[1]),
    )


def _play_chunk(task: tuple[tuple[str, str], list[tuple[int, int]], bool, tuple[str, str]]) -> list[GameRecord]:
    agent_names, numbered_seeds, swap_seats, matchup = task
    return [record_game(agent_names, seed, seats_for(number, swap_seats), matchup) for number, seed in numbered_seeds]


def play_match(
    agent_names: Sequence[str],
    games: int,
    *,
    first_seed: int = 0,
    workers: int = 1,
    swap_seats: bool = True,
    chunk_size: int = 250,
    matchup: tuple[str, str] = MIRROR,
) -> list[GameRecord]:
    """Play `games` games between agents A and B (built by name), on seeds first_seed, first_seed+1, …
    A plays `matchup[0]`, B plays `matchup[1]`.

    The result does not depend on `workers`: every game only depends on its seed and seats.
    """
    names = (agent_names[0], agent_names[1])
    for name, deck, against in ((names[0], matchup[0], matchup[1]), (names[1], matchup[1], matchup[0])):
        if not agent_plays(name, deck, against):
            raise ValueError(f"{name} doesn't play {deck} against {against}")
    numbered_seeds = [(number, first_seed + number) for number in range(games)]
    tasks = [(names, numbered_seeds[start : start + chunk_size], swap_seats, matchup) for start in range(0, games, chunk_size)]
    if workers <= 1:
        chunks = map(_play_chunk, tasks)
        return [record for chunk in chunks for record in chunk]
    with multiprocessing.Pool(workers) as pool:
        return [record for chunk in pool.map(_play_chunk, tasks) for record in chunk]


def _win_rate(wins: int, games: int) -> tuple[float, float]:
    """Win rate and the half-width of its 95% confidence interval (normal approximation)."""
    if games == 0:
        return 0.0, 0.0
    rate = wins / games
    return rate, 1.96 * math.sqrt(rate * (1 - rate) / games)


def summarize(records: Sequence[GameRecord], agent_names: Sequence[str]) -> str:
    """A human-readable report of a match."""
    total = len(records)
    winners = collections.Counter(record.winner for record in records)
    decided = [record for record in records if record.winner is not None]
    first_wins = sum(record.winner == record.first for record in decided)
    reasons = collections.Counter(record.end_reason for record in records)
    turns = [record.turns for record in records]
    decks = records[0].matchup if records else MIRROR
    lines = [f"{total} games: A = {agent_names[0]} ({decks[0]}), B = {agent_names[1]} ({decks[1]})"]
    for label in LABELS:
        rate, margin = _win_rate(winners[label], total)
        lines.append(f"  {label} wins {winners[label]:>6}  ({rate:6.1%} ± {margin:.1%})")
    lines.append(f"  draws  {winners[None]:>6}")
    rate, margin = _win_rate(first_wins, len(decided))
    lines.append(f"first player wins {rate:.1%} ± {margin:.1%} of decided games")
    lines.append(
        f"length: {statistics.mean(turns):.1f} turns on average (median {statistics.median(turns):.0f}), "
        f"{statistics.mean(record.decisions for record in records):.0f} decisions"
    )
    for label_index, label in enumerate(LABELS):
        taken = statistics.mean(record.prizes_taken[label_index] for record in records)
        lines.append(f"prizes taken by {label}: {taken:.2f} on average")
    lines.append("end reasons: " + ", ".join(f"{reason} {count / total:.1%}" for reason, count in reasons.most_common()))
    return "\n".join(lines)
