"""Collection in worker processes: each plays many games at once with a CPU copy of the network.

Every worker keeps its games running from one iteration to the next, so no game is cut short. A step
records the log-probability of the policy that actually played it, so a game that spans two updates
gives slightly stale steps; PPO's ratio and clipping are made for that (docs/ppo.html, section 6).

Who plays the other seat is drawn per game from an `OpponentMix`: the current network (self-play,
both seats recorded), a past snapshot of it (only the learner's seat recorded), or an agent such as
"greedy:plan_depth=0".

Workers are separate processes started with "spawn" on every platform, so the same code runs on
Linux, macOS and Windows. With `workers=0`, collection runs in the calling process (tests, debugging).
"""

from __future__ import annotations

import math
import multiprocessing
import random
import time
from dataclasses import dataclass, field

import torch

from .env import Episode, GameBatch, Learner
from .network import NetConfig, PolicyValueNet
from .policy import act_on_requests
from .rollout import Rollout, rollout_from_episodes

CURRENT = "current"
SEEDS_PER_WORKER = 10**9  # worker w plays seeds from seed + w * SEEDS_PER_WORKER


@dataclass
class OpponentMix:
    """Shares of the training games by opponent. With no snapshot yet, its share goes to self-play."""

    self_play: float = 0.75
    snapshots: float = 0.2
    # Greedy is costly: it thinks for about 0.6 s per game where the network takes milliseconds. At 15 % of
    # the games, collection is 3.6 times slower than pure self-play; at 5 %, 1.7 times (measured on an M5).
    agents: dict[str, float] = field(default_factory=lambda: {"greedy:plan_depth=0": 0.05})


@dataclass
class CollectConfig:
    net: NetConfig
    mix: OpponentMix
    games_in_flight: int = 64  # per worker
    seed: int = 0
    gamma: float = 0.999
    lam: float = 0.95
    draw_reward: float = -0.1


@dataclass
class CollectTask:
    iteration: int
    weights: dict  # state_dict of the current network
    decisions: int  # recorded decisions to gather: by all workers together if `shared`, else by each
    pool: list[str]  # names of the snapshots that may be drawn
    added: dict[str, dict]  # snapshot states the workers don't have yet
    # Shared: every worker plays until all of them together recorded `decisions`, so the fast ones make
    # up for the slow ones instead of waiting for them (the busiest worker took 1.3 to 1.6 times the
    # average with fixed shares). Not shared: each records its own share, and a run replays exactly.
    shared: bool = True


@dataclass
class EvaluateTask:
    weights: dict
    opponent: str  # agent spec
    first_seed: int
    games: int  # per worker


@dataclass
class GameSummary:
    opponent: str  # "self", "snapshot" or the agent spec
    learner_result: float | None  # +1 / -1 / 0 for the current network, None in self-play
    turns: int
    end_reason: str


class _Worker:
    """The state of one worker process."""

    def __init__(self, index: int, config: CollectConfig, recorded=None):
        torch.set_num_threads(1)
        self.index = index
        self.config = config
        self.rng = random.Random(config.seed * 7919 + index)
        # The sampling of moves: seeded, so that a run with the same seed plays the same games.
        self.generator = torch.Generator().manual_seed(config.seed * 7919 + index)
        self.recorded = recorded  # decisions recorded by all workers in this iteration (multiprocessing.Value)
        self.nets: dict[str, PolicyValueNet] = {CURRENT: PolicyValueNet(config.net).eval()}
        self.pool: list[str] = []
        self.iteration = 0
        first_seed = config.seed * 10**12 + index * SEEDS_PER_WORKER
        self.games = GameBatch(config.games_in_flight, self._seats, first_seed=first_seed)

    def _seats(self, game_number: int) -> tuple:
        """Seats of a new training game: the learner in a random seat, an opponent drawn from the mix."""
        mix = self.config.mix
        shares = {"self": mix.self_play, "snapshot": mix.snapshots if self.pool else 0.0, **mix.agents}
        if not self.pool:
            shares["self"] += mix.snapshots
        kind = self.rng.choices(list(shares), weights=list(shares.values()))[0]
        learner = Learner(CURRENT)
        if kind == "self":
            return learner, learner
        opponent = Learner(self.rng.choice(self.pool), record=False) if kind == "snapshot" else kind
        return (learner, opponent) if self.rng.random() < 0.5 else (opponent, learner)

    def collect(self, task: CollectTask) -> tuple[Rollout | None, list[GameSummary], float]:
        """(training data, a summary per finished game, mean age of the steps in iterations)."""
        self.iteration = task.iteration
        self.nets[CURRENT].load_state_dict(task.weights)
        for name, state in task.added.items():
            net = PolicyValueNet(self.config.net).eval()
            net.load_state_dict(state)
            self.nets[name] = net
        # A snapshot that left the pool is no longer drawn, but games that began against it go on from
        # the previous iteration: its network stays until the last of them ends.
        playing = self.games.learner_names()
        for name in [name for name in self.nets if name != CURRENT and name not in task.pool and name not in playing]:
            del self.nets[name]
        self.pool = list(task.pool)

        episodes: list[Episode] = []
        recorded = 0
        shared = task.shared and self.recorded is not None
        while (self.recorded.value if shared else recorded) < task.decisions:
            for episode in self._play_once(self.games, sample=True):
                episodes.append(episode)
                steps = sum(len(steps) for steps in episode.steps.values())
                recorded += steps
                if shared:
                    with self.recorded.get_lock():
                        self.recorded.value += steps
        config = self.config
        rollout = rollout_from_episodes(episodes, gamma=config.gamma, lam=config.lam, draw_reward=config.draw_reward)
        ages = [task.iteration - step.extras["iteration"] for episode in episodes for steps in episode.steps.values() for step in steps]
        return rollout, [_summary(episode) for episode in episodes], sum(ages) / max(1, len(ages))

    def evaluate(self, task: EvaluateTask) -> list[tuple[int, float]]:
        """(seed, result for the network) of `task.games` games against `task.opponent`, argmax play."""
        self.nets[CURRENT].load_state_dict(task.weights)
        first_seed = task.first_seed + self.index * task.games

        def seats(number: int):
            learner = Learner(CURRENT)
            return (learner, task.opponent) if number % 2 == 0 else (task.opponent, learner)

        games = GameBatch(min(task.games, self.config.games_in_flight), seats, first_seed=first_seed, games=task.games)
        results = []
        while not games.done:
            for episode in self._play_once(games, sample=False):
                seat = 0 if isinstance(episode.seats[0], Learner) else 1
                results.append((episode.seed, episode.outcome(seat)))
        return results

    def _play_once(self, games: GameBatch, *, sample: bool) -> list[Episode]:
        """Answer every pending request once, one forward pass per network. Returns the games that ended."""
        requests = games.requests()
        if not requests:
            return []
        options = {"sample": sample, "generator": self.generator} if sample else {"sample": False}
        actions = [0] * len(requests)
        extras: list[dict] = [{}] * len(requests)
        groups: dict[str, list[int]] = {}
        for position, request in enumerate(requests):
            groups.setdefault(request.learner.name, []).append(position)
        for name, positions in groups.items():
            group_actions, group_extras = act_on_requests(self.nets[name], [requests[p] for p in positions], **options)
            for position, action, extra in zip(positions, group_actions, group_extras):
                actions[position] = int(action)
                extras[position] = extra | {"iteration": self.iteration}
        return games.answer(actions, extras)


def evaluate_against(collectors: "Collectors", weights: dict, opponent: str, first_seed: int, games: int) -> dict:
    """Win rate of the network (argmax play) over about `games` games against `opponent`, split among workers.

    Seeds are fixed, so two networks evaluated with the same arguments face the same deals."""
    began = time.perf_counter()
    per_worker = math.ceil(games / collectors.count)
    results = [result for chunk in collectors.run(EvaluateTask(weights, opponent, first_seed, per_worker)) for result in chunk]
    played = len(results)
    wins = sum(result > 0 for _, result in results)
    draws = sum(result not in (1.0, -1.0) for _, result in results)
    rate = wins / played
    margin = 1.96 * math.sqrt(rate * (1 - rate) / played)
    print(f"  eval vs {opponent}: {rate:.1%} ± {margin:.1%} over {played} games ({time.perf_counter() - began:.0f}s)", flush=True)
    return {"opponent": opponent, "games": played, "win_rate": round(rate, 4), "margin": round(margin, 4), "draws": draws}


def _summary(episode: Episode) -> GameSummary:
    seats = episode.seats
    learners = [seat for seat, controller in enumerate(seats) if isinstance(controller, Learner) and controller.name == CURRENT]
    turns, reason = episode.turns, episode.end_reason
    if len(learners) == 2:
        return GameSummary("self", None, turns, reason)
    seat = learners[0]
    other = seats[1 - seat]
    opponent = "snapshot" if isinstance(other, Learner) else other
    return GameSummary(opponent, episode.outcome(seat), turns, reason)


def _worker_main(index: int, connection, config: CollectConfig, recorded) -> None:
    worker = _Worker(index, config, recorded)
    while True:
        task = connection.recv()
        if task is None:
            return
        try:
            result = worker.collect(task) if isinstance(task, CollectTask) else worker.evaluate(task)
        except BaseException as error:  # report to the main process instead of hanging it
            connection.send(("error", repr(error)))
            raise
        connection.send(("ok", result))


class Collectors:
    """A fixed set of worker processes. Every task goes to every worker; results come back in worker order."""

    def __init__(self, workers: int, config: CollectConfig):
        context = multiprocessing.get_context("spawn")
        self.recorded = context.Value("q", 0)  # the shared count of a CollectTask
        self.local = _Worker(0, config, self.recorded) if workers == 0 else None
        self.connections, self.processes = [], []
        for index in range(workers):
            parent, child = context.Pipe()
            process = context.Process(target=_worker_main, args=(index, child, config, self.recorded), daemon=True)
            process.start()
            self.connections.append(parent)
            self.processes.append(process)

    @property
    def count(self) -> int:
        return max(1, len(self.processes))

    def run(self, task) -> list:
        if isinstance(task, CollectTask):
            self.recorded.value = 0
        if self.local is not None:
            return [self.local.collect(task) if isinstance(task, CollectTask) else self.local.evaluate(task)]
        for connection in self.connections:
            connection.send(task)
        results = []
        for index, connection in enumerate(self.connections):
            status, result = connection.recv()
            if status == "error":
                raise RuntimeError(f"worker {index} failed: {result}")
            results.append(result)
        return results

    def close(self) -> None:
        for connection in self.connections:
            try:
                connection.send(None)
            except (BrokenPipeError, OSError):
                pass
        for process in self.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()

    def __enter__(self) -> "Collectors":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
