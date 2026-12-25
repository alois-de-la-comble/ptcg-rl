"""Many games at once, so one forward pass of the network answers a decision in each of them.

Each seat of each game is either a `Learner` (the network answers, batched with the other games) or
an agent spec such as "greedy:plan_depth=0" (the agent answers inside `answer`, unbatched). Decisions
of a learner with `record=True` are kept as `Step`s, and a finished game comes back as an `Episode`
with its steps per player and its outcome. Who sits where is decided per game by `seats(game_number)`,
so a caller can mix self-play, past snapshots and heuristic opponents.

    batch = GameBatch(256, seats=lambda number: (Learner(), Learner()))
    while (requests := batch.requests()):
        actions, extras = policy(requests)          # e.g. sample from the network
        for episode in batch.answer(actions, extras):
            ...                                     # train on episode.steps

A game depends only on its seed and its answers, as with arena.play_game: game number n plays seed
first_seed + n.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

from ptcg_rl.agents import Agent, make_agent
from ptcg_rl.engine import Game, load_deck, observe
from ptcg_rl.engine.decks import MIRROR

from .encode import Encoded, encode


@dataclass(frozen=True)
class Learner:
    """A seat played by a network. `name` tells the caller which network; only `record` seats keep steps."""

    name: str = "current"
    record: bool = True


Seat = Learner | str  # a learner, or an agent spec for make_agent


@dataclass(frozen=True)
class GameSetup:
    """Controllers and decks in seat order. Each controller keeps its deck when seats swap."""

    seats: tuple[Seat, Seat]
    matchup: tuple[str, str] = MIRROR

    def swapped(self) -> GameSetup:
        return GameSetup(self.seats[::-1], self.matchup[::-1])


@dataclass(slots=True)
class Request:
    """A decision waiting for a learner."""

    slot: int  # which game of the batch
    player: int  # seat of the deciding player
    learner: Learner
    observation: dict
    encoded: Encoded


@dataclass(slots=True)
class Step:
    encoded: Encoded
    action: int
    extras: dict  # whatever the caller passed with the action: log-probability, value...


@dataclass
class Episode:
    game_number: int
    seed: int
    seats: tuple[Seat, Seat]
    winner: int | None  # None for a draw
    end_reason: str
    turns: int
    steps: dict[int, list[Step]]  # recorded steps per seat, in order
    mirror: bool = True

    def outcome(self, player: int, draw: float = 0.0) -> float:
        """+1 if `player` won, -1 if they lost, `draw` otherwise."""
        if self.winner is None:
            return draw
        return 1.0 if self.winner == player else -1.0


@dataclass
class _Slot:
    game_number: int
    game: Game
    seats: tuple[Seat, Seat]
    agents: dict[int, Agent]
    steps: dict[int, list[Step]] = field(default_factory=dict)
    request: Request | None = None


class GameBatch:
    def __init__(
        self,
        size: int,
        seats: Callable[[int], tuple[Seat, Seat] | GameSetup],
        *,
        first_seed: int = 0,
        games: int | None = None,
    ):
        """`size` games run at once. `games` caps the total number of games (None: start new ones forever)."""
        self.seats = seats
        self.first_seed = first_seed
        self.games = games
        self.started = 0
        self.slots: list[_Slot | None] = [self._start() for _ in range(size)]
        self._finished: list[Episode] = []
        for index in range(size):
            self._advance(index)

    def requests(self) -> list[Request]:
        """The decisions waiting for a learner, at most one per game. Empty once every game is over."""
        return [slot.request for slot in self.slots if slot is not None and slot.request is not None]

    def answer(self, actions: Sequence[int], extras: Sequence[dict] | None = None) -> list[Episode]:
        """Answer the requests of the last `requests()` call, in the same order. Returns the games that ended."""
        requests = self.requests()
        if len(actions) != len(requests):
            raise ValueError(f"{len(actions)} actions for {len(requests)} requests")
        for position, (request, action) in enumerate(zip(requests, actions)):
            slot = self.slots[request.slot]
            if request.learner.record:
                step = Step(request.encoded, int(action), {} if extras is None else extras[position])
                slot.steps.setdefault(request.player, []).append(step)
            slot.request = None
            slot.game.step(int(action))
            self._advance(request.slot)
        finished, self._finished = self._finished, []
        return finished

    @property
    def done(self) -> bool:
        return all(slot is None for slot in self.slots)

    def learner_names(self) -> set[str]:
        """Names of the networks that the games still running will ask to play."""
        return {seat.name for slot in self.slots if slot is not None for seat in slot.seats if isinstance(seat, Learner)}

    # ------------------------------------------------------------------------ internals

    def _start(self) -> _Slot | None:
        if self.games is not None and self.started >= self.games:
            return None
        number = self.started
        self.started += 1
        seed = self.first_seed + number
        setup = self.seats(number)
        if not isinstance(setup, GameSetup):
            setup = GameSetup(setup)
        seats = setup.seats
        decks = load_deck(setup.matchup[0]), load_deck(setup.matchup[1])
        agents = {}
        for seat, controller in enumerate(seats):
            if not isinstance(controller, Learner):
                agents[seat] = make_agent(controller)
                agents[seat].start_game(seat, seed)
        return _Slot(number, Game(decks=decks, seed=seed, keep_log=False), seats, agents)

    def _advance(self, index: int) -> None:
        """Let the agents answer until a learner must decide, or the game ends (then start the next one)."""
        while (slot := self.slots[index]) is not None:
            game = slot.game
            if game.done:
                self._finished.append(
                    Episode(
                        slot.game_number,
                        self.first_seed + slot.game_number,
                        slot.seats,
                        game.winner,
                        game.end_reason,
                        game.turn,
                        slot.steps,
                        mirror=game.decks[0].name == game.decks[1].name,
                    )
                )
                self.slots[index] = self._start()
                continue
            player = game.pending.player
            observation = observe(game, player)
            controller = slot.seats[player]
            if isinstance(controller, Learner):
                slot.request = Request(index, player, controller, observation, encode(observation))
                return
            game.step(slot.agents[player].choose(observation))
