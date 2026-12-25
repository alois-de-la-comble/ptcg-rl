"""Collection in worker processes: each plays many games at once with a CPU copy of the network.

Every worker keeps its games running from one iteration to the next, so no game is cut short. A step
records the log-probability of the policy that actually played it, so a game that spans two updates
gives slightly stale steps; PPO's ratio and clipping are made for that (docs/ppo.html, section 6).

Who plays the other seat is drawn per game from an `OpponentMix`: the current network (self-play,
both seats recorded), a past snapshot of it (only the learner's seat recorded), or an agent such as
"greedy:plan_depth=0".

Workers are separate processes started with "spawn" on every platform, so the same code runs on
Linux, macOS and Windows. With `workers=0`, collection runs in the calling process (tests, debugging).

Where the network runs:
- By default each worker runs its own CPU copy, one thread each. The forward pass was then about
  half of a worker's time (profiled on an M5, pure self-play).
- With an inference device (`Collectors(..., inference_device="cuda")`), the main process holds the
  networks on that device and serves the workers: each worker sends its encoded batch, the main
  process merges the batches of every worker into one forward pass per network and sends back the
  log-probabilities, and the worker samples with its own generator. So a worker only plays and
  encodes. Each worker splits its games in two halves and keeps one waiting for the device while it
  plays the other.
"""

from __future__ import annotations

import math
import multiprocessing
import random
import time
from dataclasses import dataclass, field, replace

import torch

from ptcg_rl.engine.decks import MIRROR

from .env import Episode, GameBatch, GameSetup, Learner
from .matchups import Matchup, OpponentMix, draw_matchup
from .network import NetConfig, PolicyValueNet
from .inference import CURRENT, InferenceServer, groups_by_network, play_remote
from .policy import act_on_requests
from .rollout import Rollout, rollout_from_episodes

SEEDS_PER_WORKER = 10**9  # worker w plays seeds from seed + w * SEEDS_PER_WORKER


@dataclass
class CollectConfig:
    net: NetConfig
    mix: OpponentMix
    games_in_flight: int = 64  # per worker
    seed: int = 0
    gamma: float = 0.999
    lam: float = 0.95
    draw_reward: float = -0.1
    # Set by Collectors when it has an inference device: workers ask the main process instead of
    # running a network themselves.
    remote_inference: bool = False
    matchups: tuple[Matchup, ...] = field(default_factory=lambda: (Matchup(),))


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
    matchup: tuple[str, str] = MIRROR  # network's deck, opponent's deck


@dataclass
class DuelTask:
    weights: dict
    champion: dict
    first_seed: int
    deals: int  # total across all workers, two games per deal
    workers: int
    matchup: tuple[str, str]


@dataclass
class GameSummary:
    opponent: str  # "self", "snapshot" or the agent spec
    learner_result: float | None  # +1 / -1 / 0 for the current network, None in self-play
    turns: int
    end_reason: str


class _Worker:
    """The state of one worker process."""

    def __init__(self, index: int, config: CollectConfig, recorded=None, connection=None):
        torch.set_num_threads(1)
        self.index = index
        self.config = config
        self.rng = random.Random(config.seed * 7919 + index)
        # The sampling of moves: seeded, so that a run with the same seed plays the same games.
        self.generator = torch.Generator().manual_seed(config.seed * 7919 + index)
        self.recorded = recorded  # decisions recorded by all workers in this iteration (multiprocessing.Value)
        self.remote = config.remote_inference
        self.connection = connection  # to the main process, which serves the network when `remote`
        # Remote: the main process holds the networks, the worker only their names.
        self.nets: dict[str, PolicyValueNet | None] = {CURRENT: None if self.remote else PolicyValueNet(config.net).eval()}
        self.pool: list[str] = []
        self.iteration = 0
        first_seed = config.seed * 10**12 + index * SEEDS_PER_WORKER
        if self.remote and config.games_in_flight > 1:  # two halves: one waits for the device while the worker plays the other
            half = max(1, config.games_in_flight // 2)
            sizes = (half, max(1, config.games_in_flight - half))
            self.batches = [GameBatch(size, self._seats, first_seed=first_seed + part * SEEDS_PER_WORKER // 2) for part, size in enumerate(sizes)]
        else:
            self.batches = [GameBatch(config.games_in_flight, self._seats, first_seed=first_seed)]
        self.games = self.batches[0]

    def learner_names(self) -> set[str]:
        return set().union(*(games.learner_names() for games in self.batches))

    def _seats(self, game_number: int) -> GameSetup:
        """Seats of a new training game: the learner in a random seat, an opponent drawn from the mix."""
        row = draw_matchup(self.config.matchups, self.rng)
        mix = row.mix or self.config.mix
        shares = {"self": mix.self_play, "snapshot": mix.snapshots if self.pool else 0.0, **mix.agents}
        if not self.pool:
            shares["self"] += mix.snapshots
        kind = self.rng.choices(list(shares), weights=list(shares.values()))[0]
        learner = Learner(CURRENT)
        if kind == "self":
            return GameSetup((learner, learner), row.decks)
        opponent = Learner(self.rng.choice(self.pool), record=False) if kind == "snapshot" else kind
        setup = GameSetup((learner, opponent), row.decks)
        return setup if self.rng.random() < 0.5 else setup.swapped()

    def collect(self, task: CollectTask) -> tuple[Rollout | None, list[GameSummary], float]:
        """(training data, a summary per finished game, mean age of the steps in iterations)."""
        self.iteration = task.iteration
        if not self.remote:
            self.nets[CURRENT].load_state_dict(task.weights)
        for name, state in task.added.items():
            net = None
            if not self.remote:
                net = PolicyValueNet(self.config.net).eval()
                net.load_state_dict(state)
            self.nets[name] = net
        # A snapshot that left the pool is no longer drawn, but games that began against it go on from
        # the previous iteration: its network stays until the last of them ends.
        playing = self.learner_names()
        for name in [name for name in self.nets if name != CURRENT and name not in task.pool and name not in playing]:
            del self.nets[name]
        self.pool = list(task.pool)

        episodes: list[Episode] = []
        recorded = 0
        shared = task.shared and self.recorded is not None

        def keep_going() -> bool:
            return (self.recorded.value if shared else recorded) < task.decisions

        def finished(ended: list[Episode]) -> None:
            nonlocal recorded
            for episode in ended:
                episodes.append(episode)
                steps = sum(len(steps) for steps in episode.steps.values())
                recorded += steps
                if shared:
                    with self.recorded.get_lock():
                        self.recorded.value += steps

        if self.remote:
            play_remote(self.connection, self.generator, self.iteration, self.batches, keep_going, finished, sample=True)
        else:
            while keep_going():
                finished(self._play_once(self.games, sample=True))
        config = self.config
        rollout = rollout_from_episodes(episodes, gamma=config.gamma, lam=config.lam, draw_reward=config.draw_reward)
        ages = [task.iteration - step.extras["iteration"] for episode in episodes for steps in episode.steps.values() for step in steps]
        return rollout, [_summary(episode) for episode in episodes], sum(ages) / max(1, len(ages))

    def duel(self, task: DuelTask) -> list[tuple[int, float, float]]:
        """Play each deal twice. Keep the decks in place and swap only the policies."""
        start = task.deals * self.index // task.workers
        stop = task.deals * (self.index + 1) // task.workers
        if start == stop:
            return []
        if not self.remote:
            self.nets[CURRENT].load_state_dict(task.weights)
            if "champion" not in self.nets:
                self.nets["champion"] = PolicyValueNet(self.config.net).eval()
            self.nets["champion"].load_state_dict(task.champion)
        challenger = Learner(CURRENT, record=False)
        champion = Learner("champion", record=False)

        def play(reverse: bool):
            def seats(number: int):
                # Alternate the seat of the first deck independently of the policy swap.
                controllers = (champion, challenger) if reverse else (challenger, champion)
                setup = GameSetup(controllers, task.matchup)
                return setup.swapped() if (start + number) % 2 else setup

            games = GameBatch(min(stop - start, self.config.games_in_flight), seats,
                              first_seed=task.first_seed + start, games=stop - start)
            outcomes = {}

            def finished(ended):
                for episode in ended:
                    outcomes[episode.seed] = episode.outcome(episode.seats.index(challenger))

            if self.remote:
                play_remote(self.connection, self.generator, self.iteration, [games], lambda: True, finished, sample=False)
            else:
                while not games.done:
                    finished(self._play_once(games, sample=False))
            return outcomes

        forward, backward = play(False), play(True)
        return [(seed, forward[seed], backward[seed]) for seed in sorted(forward)]

    def run(self, task):
        if isinstance(task, CollectTask):
            return self.collect(task)
        if isinstance(task, DuelTask):
            return self.duel(task)
        return self.evaluate(task)

    def evaluate(self, task: EvaluateTask) -> list[tuple[int, float]]:
        """(seed, result for the network) of `task.games` games against `task.opponent`, argmax play."""
        if not self.remote:
            self.nets[CURRENT].load_state_dict(task.weights)
        first_seed = task.first_seed + self.index * task.games

        setup = GameSetup((Learner(CURRENT), task.opponent), task.matchup)

        def seats(number: int):
            return setup if number % 2 == 0 else setup.swapped()

        games = GameBatch(min(task.games, self.config.games_in_flight), seats, first_seed=first_seed, games=task.games)
        results = []

        def finished(ended: list[Episode]) -> None:
            for episode in ended:
                seat = 0 if isinstance(episode.seats[0], Learner) else 1
                results.append((episode.seed, episode.outcome(seat)))

        if self.remote:
            play_remote(self.connection, self.generator, self.iteration, [games], lambda: True, finished, sample=False)
        else:
            while not games.done:
                finished(self._play_once(games, sample=False))
        return results

    def _play_once(self, games: GameBatch, *, sample: bool) -> list[Episode]:
        """Answer every pending request once, one forward pass per network. Returns the games that ended."""
        requests = games.requests()
        if not requests:
            return []
        options = {"sample": sample, "generator": self.generator} if sample else {"sample": False}
        actions = [0] * len(requests)
        extras: list[dict] = [{}] * len(requests)
        for name, positions in groups_by_network(requests).items():
            group_actions, group_extras = act_on_requests(self.nets[name], [requests[p] for p in positions], **options)
            for position, action, extra in zip(positions, group_actions, group_extras):
                actions[position] = int(action)
                extras[position] = extra | {"iteration": self.iteration}
        return games.answer(actions, extras)


def evaluate_against(
    collectors: "Collectors", weights: dict, opponent: str, first_seed: int, games: int, matchup: tuple[str, str] = MIRROR
) -> dict:
    """Win rate of the network (argmax play) over about `games` games against `opponent`, split among workers.

    Seeds are fixed, so two networks evaluated with the same arguments face the same deals."""
    began = time.perf_counter()
    per_worker = math.ceil(games / collectors.count)
    task = EvaluateTask(weights, opponent, first_seed, per_worker, matchup)
    results = [result for chunk in collectors.run(task) for result in chunk]
    played = len(results)
    wins = sum(result > 0 for _, result in results)
    draws = sum(result not in (1.0, -1.0) for _, result in results)
    rate = wins / played
    margin = 1.96 * math.sqrt(rate * (1 - rate) / played)
    label = ":".join(matchup)
    print(f"  eval {label} vs {opponent}: {rate:.1%} ± {margin:.1%} over {played} games ({time.perf_counter() - began:.0f}s)", flush=True)
    return {"matchup": label, "opponent": opponent, "games": played, "wins": wins, "win_rate": round(rate, 4), "margin": round(margin, 4), "draws": draws}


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
    worker = _Worker(index, config, recorded, connection)
    while True:
        task = connection.recv()
        if task is None:
            return
        try:
            result = worker.run(task)
        except BaseException as error:  # report to the main process instead of hanging it
            connection.send(("error", repr(error)))
            raise
        # With the networks served from the main process, it must know which ones games still need.
        connection.send(("ok", result, worker.learner_names()))


class Collectors:
    """A fixed set of worker processes. Every task goes to every worker; results come back in worker order.

    With `inference_device`, this object also serves the workers' forward passes on that device while a
    task runs (see the module docstring). It is ignored with `workers=0`."""

    def __init__(self, workers: int, config: CollectConfig, inference_device: torch.device | str | None = None):
        context = multiprocessing.get_context("spawn")
        self.device = torch.device(inference_device) if inference_device is not None and workers > 0 else None
        if self.device is not None:
            config = replace(config, remote_inference=True)
        self.recorded = context.Value("q", 0)  # the shared count of a CollectTask
        self.local = _Worker(0, config, self.recorded) if workers == 0 else None
        self.connections, self.processes = [], []
        for index in range(workers):
            parent, child = context.Pipe()
            process = context.Process(target=_worker_main, args=(index, child, config, self.recorded), daemon=True)
            process.start()
            self.connections.append(parent)
            self.processes.append(process)
        self.server = InferenceServer(config.net, self.device, self.connections) if self.device else None

    @property
    def count(self) -> int:
        return max(1, len(self.processes))

    def run(self, task) -> list:
        if isinstance(task, CollectTask):
            self.recorded.value = 0
        if self.local is not None:
            return [self.local.run(task)]
        if self.server:
            if isinstance(task, DuelTask):
                self.server.load_champion(task.champion)
            return self.server.run(task, collect=isinstance(task, CollectTask))
        for connection in self.connections:
            connection.send(task)
        results = []
        for index, connection in enumerate(self.connections):
            kind, result, _ = connection.recv()
            if kind == "error":
                raise RuntimeError(f"worker {index} failed: {result}")
            results.append(result)
        return results

    def close(self) -> None:
        if self.server:
            self.server.close()
        else:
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
