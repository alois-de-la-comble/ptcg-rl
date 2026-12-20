"""Branch from a position: deal again the cards its player cannot see, then play each option out.

A position is a seed and the answers given so far (`Position`); `game_at` replays it, as `Game.clone`
does. To compare the options of the player to move, each option is played from the same position many
times, by the network on both sides, and the outcomes are averaged: a Monte Carlo estimate of Q(s, a)
under the current policy.

Two things make the estimate honest:
- `redeal` shuffles, before each rollout, what the player to move cannot see: their deck (with their
  prizes, unless they know them), and the opponent's deck, prizes and the hand cards the opponent did
  not show. Without it every rollout would draw the same cards, and the comparison would use the
  opponent's real hand, which the player doesn't know at the table.
- Common random numbers: rollout j deals the same cards and reseeds the game with the same seed for
  every option, as in duplicate bridge. The luck of the deal then cancels in the difference between
  two options.

`score_positions` gives each decision of a few self-play games cheap scores (the policy's entropy, its
value, and a one-step lookahead: the value after each option), to choose the positions where
branching should teach the most.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch

from ptcg_rl.engine import Game, observe
from ptcg_rl.engine.state import Card

from .encode import collate, encode
from .network import PolicyValueNet, to_tensors


@dataclass(frozen=True)
class Position:
    """A decision of a game: its seed and the answers given before it."""

    seed: int
    history: tuple[int, ...]


def game_at(position: Position) -> Game:
    game = Game(seed=position.seed, keep_log=False)
    for index in position.history:
        game.step(index)
    return game


# ------------------------------------------------------------------------------------------- redeal


def _hidden_cards(value, hidden: set[int]) -> bool:
    """Whether an option's payload holds one of the cards in `hidden` (by uid)."""
    if isinstance(value, Card):
        return value.uid in hidden
    if isinstance(value, (tuple, list)):
        return any(_hidden_cards(item, hidden) for item in value)
    return False


def knows_prizes(game: Game, seat: int) -> bool:
    """Whether `seat` can tell their prizes from their deck: they looked through the deck, or are looking now."""
    if game.players[seat].has_searched_deck:
        return True
    decision = game.pending
    if decision is None or decision.player != seat:
        return False
    # Holon Transceiver lists the Supporters of the deck before has_searched_deck is set.
    return decision.kind == "search" or any(isinstance(o.value, tuple) and o.value[:1] == ("deck",) for o in decision.options)


def can_redeal(game: Game, seat: int) -> bool:
    """Whether the pending decision of `seat` can be branched from: play has started and no option points
    at a card `seat` cannot see (which a redeal would move)."""
    decision = game.pending
    if game.phase != "play" or decision is None or decision.player != seat:
        return False
    me, them = game.players[seat], game.players[1 - seat]
    # Cards a redeal may move to another zone. When `seat` knows their prizes, their deck and prizes are
    # only reordered, so an option may point at a card of the deck (a search).
    movable = [*them.deck, *them.prizes, *(card for card in them.hand if not card.shown)]
    if not knows_prizes(game, seat):
        movable += [*me.deck, *me.prizes]
    hidden = {card.uid for card in movable}
    return not any(_hidden_cards(option.value, hidden) for option in decision.options)


def redeal(game: Game, seat: int, rng: random.Random) -> None:
    """Shuffle, in place, every card `seat` cannot locate, keeping the size of each zone, then reseed the
    game's random generator. What `seat` observes is unchanged: `observe(game, seat)` gives the same view.

    Own side: deck and prizes form one pool, or two when `seat` knows their prizes. Opponent's side: deck,
    prizes and the hand cards they didn't show form one pool. A card dealt into the opponent's hand is
    unshown, like the card it replaces."""
    me, them = game.players[seat], game.players[1 - seat]
    if knows_prizes(game, seat):
        rng.shuffle(me.deck)
        rng.shuffle(me.prizes)
    else:
        _deal(rng, [me.deck, me.prizes])
    unshown = [index for index, card in enumerate(them.hand) if not card.shown]
    hand_part = [them.hand[index] for index in unshown]
    _deal(rng, [them.deck, them.prizes, hand_part])
    for index, card in zip(unshown, hand_part):
        card.shown = False
        them.hand[index] = card
    game.rng = random.Random(rng.getrandbits(64))


def _deal(rng: random.Random, zones: list[list[Card]]) -> None:
    pool = [card for zone in zones for card in zone]
    rng.shuffle(pool)
    start = 0
    for zone in zones:
        zone[:] = pool[start : start + len(zone)]
        start += len(zone)


# ------------------------------------------------------------------------------------------ playing


@torch.inference_mode()
def evaluate(net: PolicyValueNet, games: Sequence[Game], device: torch.device | str = "cpu") -> tuple[list[np.ndarray], np.ndarray]:
    """(probabilities of each option, value for the player to move) of each game's pending decision."""
    observations = [observe(game, game.pending.player) for game in games]
    output = net(to_tensors(collate([encode(observation) for observation in observations]), device))
    probabilities = torch.softmax(output.logits.float(), dim=-1).cpu().numpy()
    values = output.value.float().cpu().numpy()
    return [probabilities[row, : len(game.pending.options)] for row, game in enumerate(games)], values


def outcome(game: Game, viewer: int) -> float:
    return 0.0 if game.winner is None else (1.0 if game.winner == viewer else -1.0)


def play_out(
    net: PolicyValueNet,
    games: Sequence[Game],
    viewers: Sequence[int],
    rngs: Sequence[np.random.Generator],
    *,
    horizons: Sequence[int | None] | None = None,
    device: torch.device | str = "cpu",
    batch_size: int = 512,
) -> np.ndarray:
    """Play every game to its end with the network on both sides, sampling with each game's own generator.
    Returns each outcome for its viewer, in [-1, 1]. A game whose turn reaches its horizon stops there,
    and the network's value of the position stands for the outcome."""
    results = np.zeros(len(games))
    running = list(range(len(games)))
    while running:
        waiting = []
        for index in running:
            game = games[index]
            if game.done:
                results[index] = outcome(game, viewers[index])
            else:
                waiting.append(index)
        running = []
        for start in range(0, len(waiting), batch_size):
            chunk = waiting[start : start + batch_size]
            probabilities, values = evaluate(net, [games[index] for index in chunk], device)
            for index, row, value in zip(chunk, probabilities, values):
                game = games[index]
                if horizons is not None and horizons[index] is not None and game.turn >= horizons[index]:
                    results[index] = value if game.pending.player == viewers[index] else -value
                    continue
                game.step(int(rngs[index].choice(len(row), p=row / row.sum())))
                running.append(index)
    return results


def option_outcomes(
    net: PolicyValueNet,
    position: Position,
    options: Sequence[int],
    rollouts: int,
    *,
    seed: int = 0,
    horizon: int | None = None,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """(len(options), rollouts) outcomes for the player to move at `position`, after each option.

    Rollout j deals the hidden cards the same way and seeds the game and the policy the same way for every
    option (common random numbers). `horizon` stops a rollout after that many more turns."""
    base = game_at(position)
    seat = base.pending.player
    if not can_redeal(base, seat):
        raise ValueError("this decision cannot be branched from (setup, or an option shows a hidden card)")
    games, rngs = [], []
    for option in options:
        for j in range(rollouts):
            game = game_at(position)
            redeal(game, seat, random.Random(f"{seed}/{j}"))
            game.step(option)
            games.append(game)
            rngs.append(np.random.default_rng([seed, j]))
    horizons = None if horizon is None else [base.turn + horizon] * len(games)
    results = play_out(net, games, [seat] * len(games), rngs, horizons=horizons, device=device)
    return results.reshape(len(options), rollouts)


# ---------------------------------------------------------------------------------------- selection


@dataclass
class Scored:
    """A decision of a self-play game with what the network thought of it."""

    position: Position
    player: int
    turn: int
    kind: str
    source: str | None
    labels: list[str]
    probabilities: np.ndarray  # the policy over the options
    value: float  # V(s) for the player to move
    branchable: bool
    lookahead: np.ndarray | None = field(default=None)  # V after each option, for the player to move

    @property
    def entropy(self) -> float:
        p = self.probabilities[self.probabilities > 0]
        return float(-(p * np.log(p)).sum())

    @property
    def stakes(self) -> float:
        """How much the one-step lookahead separates the options: max - min of V after each option."""
        return 0.0 if self.lookahead is None else float(self.lookahead.max() - self.lookahead.min())

    @property
    def lookahead_regret(self) -> float:
        """max_a V(after a) - sum_a pi(a) V(after a): what the policy gives up, by its own value head."""
        if self.lookahead is None:
            return 0.0
        return float(self.lookahead.max() - self.probabilities @ self.lookahead)


def self_play(net: PolicyValueNet, seeds: Sequence[int], *, device: torch.device | str = "cpu") -> list[Scored]:
    """Play one self-play game per seed, sampling at temperature 1, and score every decision with two
    options or more."""
    games = [Game(seed=seed, keep_log=False) for seed in seeds]
    rngs = [np.random.default_rng([seed, 1]) for seed in seeds]
    scored: list[Scored] = []
    running = [index for index, game in enumerate(games) if not game.done]
    while running:
        probabilities, values = evaluate(net, [games[index] for index in running], device)
        still = []
        for index, row, value in zip(running, probabilities, values):
            game = games[index]
            decision = game.pending
            if len(decision.options) > 1:
                scored.append(
                    Scored(
                        Position(seeds[index], tuple(game.history)),
                        decision.player,
                        game.turn,
                        decision.kind,
                        decision.source,
                        [option.label for option in decision.options],
                        row,
                        float(value),
                        can_redeal(game, decision.player),
                    )
                )
            game.step(int(rngs[index].choice(len(row), p=row / row.sum())))
            if not game.done:
                still.append(index)
        running = still
    return scored


def add_lookahead(net: PolicyValueNet, scored: Sequence[Scored], *, seed: int = 0, device: torch.device | str = "cpu") -> None:
    """Fill `lookahead` for every branchable decision: for each option, one redeal, the option played, and
    the value of what follows for the player who chose (the outcome if the game ended)."""
    for start in range(0, len(scored), 64):
        chunk = [item for item in scored[start : start + 64] if item.branchable]
        games, owners = [], []
        for number, item in enumerate(chunk):
            for option in range(len(item.labels)):
                game = game_at(item.position)
                redeal(game, item.player, random.Random(f"{seed}/{start + number}"))
                game.step(option)
                games.append(game)
                owners.append(number)
        values = np.zeros(len(games))
        live = [index for index, game in enumerate(games) if not game.done]
        for index, game in enumerate(games):
            if game.done:
                values[index] = outcome(game, chunk[owners[index]].player)
        if live:
            _, live_values = evaluate(net, [games[index] for index in live], device)
            for index, value in zip(live, live_values):
                player = chunk[owners[index]].player
                values[index] = value if games[index].pending.player == player else -value
        owners_array = np.array(owners)
        for number, item in enumerate(chunk):
            item.lookahead = values[owners_array == number]


# ------------------------------------------------------------------------- the bank of positions (bank.py)


def episode_history(episode) -> tuple[int, ...] | None:
    """The answers of a finished game, from its recorded steps, or None if some answers were not recorded.

    Every step must carry its `ply` (the length of the game's history when it was answered) in its
    extras; only a game whose two seats were recorded (self-play) gives every answer."""
    plies: dict[int, int] = {}
    for steps in episode.steps.values():
        for step in steps:
            ply = step.extras.get("ply")
            if ply is None or ply in plies:
                return None
            plies[ply] = step.action
    if sorted(plies) != list(range(len(plies))):  # an answer of an unrecorded seat is missing
        return None
    return tuple(plies[ply] for ply in range(len(plies)))


def branchable_plies(seed: int, history: Sequence[int]) -> list[int]:
    """Plies of a game (replayed once) at which the player to move has two options or more and can be
    branched from."""
    game = Game(seed=seed, keep_log=False)
    plies = []
    for ply, index in enumerate(history):
        decision = game.pending
        if decision is not None and len(decision.options) > 1 and can_redeal(game, decision.player):
            plies.append(ply)
        game.step(index)
    return plies


def score(net: PolicyValueNet, positions: Sequence[Position], *, device: torch.device | str = "cpu", batch_size: int = 256) -> list[Scored]:
    """A `Scored` for each position (all branchable), without the lookahead."""
    scored = []
    for start in range(0, len(positions), batch_size):
        chunk = positions[start : start + batch_size]
        games = [game_at(position) for position in chunk]
        probabilities, values = evaluate(net, games, device)
        for position, game, row, value in zip(chunk, games, probabilities, values):
            decision = game.pending
            scored.append(
                Scored(position, decision.player, game.turn, decision.kind, decision.source,
                       [option.label for option in decision.options], row, float(value), True)
            )
    return scored


def branch_options(item: Scored, top: int) -> list[int]:
    """The policy's `top` options, most likely first, then the lookahead's favourite if not among them."""
    options = [int(option) for option in np.argsort(-item.probabilities, kind="stable")[:top]]
    if item.lookahead is not None:
        favourite = int(np.argmax(item.lookahead))
        if favourite not in options:
            options.append(favourite)
    return options


def many_option_outcomes(
    net: PolicyValueNet,
    positions: Sequence[Position],
    options: Sequence[Sequence[int]],
    rollouts: int,
    seeds: Sequence[int],
    *,
    horizon: int | None = None,
    device: torch.device | str = "cpu",
    batch_size: int = 512,
    first: int = 0,
) -> list[np.ndarray]:
    """`option_outcomes` for several positions at once, all rollouts played in the same batches.

    Position i uses seed `seeds[i]`: its result equals `option_outcomes(net, positions[i], options[i],
    rollouts, seed=seeds[i], horizon=horizon)`. `first` skips that many rollouts: rollouts `first` to
    `first + rollouts - 1` are played, so an estimate can be extended with the same random numbers."""
    games, rngs, viewers, horizons, sizes = [], [], [], [], []
    for position, chosen, seed in zip(positions, options, seeds):
        base = game_at(position)
        seat = base.pending.player
        if not can_redeal(base, seat):
            raise ValueError("this decision cannot be branched from (setup, or an option shows a hidden card)")
        for option in chosen:
            for j in range(first, first + rollouts):
                game = game_at(position)
                redeal(game, seat, random.Random(f"{seed}/{j}"))
                game.step(option)
                games.append(game)
                rngs.append(np.random.default_rng([seed, j]))
                viewers.append(seat)
                horizons.append(None if horizon is None else base.turn + horizon)
        sizes.append(len(chosen))
    results = play_out(net, games, viewers, rngs, horizons=horizons, device=device, batch_size=batch_size)
    outcomes, start = [], 0
    for size in sizes:
        outcomes.append(results[start : start + size * rollouts].reshape(size, rollouts))
        start += size * rollouts
    return outcomes


def group_advantages(q: np.ndarray, probabilities: np.ndarray) -> tuple[np.ndarray, float]:
    """(advantage of each evaluated option, baseline): A(a) = Q(a) - Σ_b π̃(b) Q(b), where π̃ is the policy
    renormalized over the evaluated options. Σ_a π̃(a) A(a) = 0; the baseline estimates V(s)."""
    weights = np.asarray(probabilities, dtype=np.float64)
    weights = weights / weights.sum() if weights.sum() > 0 else np.full(len(q), 1.0 / len(q))
    baseline = float(weights @ q)
    return (q - baseline).astype(np.float32), baseline
