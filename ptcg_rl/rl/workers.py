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
import queue
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from multiprocessing.connection import wait

import torch

from .encode import collate, merge
from .env import Episode, GameBatch, Learner, Request
from .network import NetConfig, PolicyValueNet
from .policy import act_on_requests, forward, pick, step_extras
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
    # Set by Collectors when it has an inference device: workers ask the main process instead of
    # running a network themselves.
    remote_inference: bool = False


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
        self.message = 0  # number of the last inference request sent
        first_seed = config.seed * 10**12 + index * SEEDS_PER_WORKER
        if self.remote:  # two halves: one waits for the device while the worker plays the other
            half = max(1, config.games_in_flight // 2)
            sizes = (half, max(1, config.games_in_flight - half))
            self.batches = [GameBatch(size, self._seats, first_seed=first_seed + part * SEEDS_PER_WORKER // 2) for part, size in enumerate(sizes)]
        else:
            self.batches = [GameBatch(config.games_in_flight, self._seats, first_seed=first_seed)]
        self.games = self.batches[0]

    def learner_names(self) -> set[str]:
        return set().union(*(games.learner_names() for games in self.batches))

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
            self._play_remote(self.batches, keep_going, finished, sample=True)
        else:
            while keep_going():
                finished(self._play_once(self.games, sample=True))
        config = self.config
        rollout = rollout_from_episodes(episodes, gamma=config.gamma, lam=config.lam, draw_reward=config.draw_reward)
        ages = [task.iteration - step.extras["iteration"] for episode in episodes for steps in episode.steps.values() for step in steps]
        return rollout, [_summary(episode) for episode in episodes], sum(ages) / max(1, len(ages))

    def evaluate(self, task: EvaluateTask) -> list[tuple[int, float]]:
        """(seed, result for the network) of `task.games` games against `task.opponent`, argmax play."""
        if not self.remote:
            self.nets[CURRENT].load_state_dict(task.weights)
        first_seed = task.first_seed + self.index * task.games

        def seats(number: int):
            learner = Learner(CURRENT)
            return (learner, task.opponent) if number % 2 == 0 else (task.opponent, learner)

        games = GameBatch(min(task.games, self.config.games_in_flight), seats, first_seed=first_seed, games=task.games)
        results = []

        def finished(ended: list[Episode]) -> None:
            for episode in ended:
                seat = 0 if isinstance(episode.seats[0], Learner) else 1
                results.append((episode.seed, episode.outcome(seat)))

        if self.remote:
            self._play_remote([games], lambda: True, finished, sample=False)
        else:
            while not games.done:
                finished(self._play_once(games, sample=False))
        return results

    @staticmethod
    def _groups(requests: list[Request]) -> dict[str, list[int]]:
        """Positions of the requests by network name, so each network answers its own in one batch."""
        groups: dict[str, list[int]] = {}
        for position, request in enumerate(requests):
            groups.setdefault(request.learner.name, []).append(position)
        return groups

    def _play_once(self, games: GameBatch, *, sample: bool) -> list[Episode]:
        """Answer every pending request once, one forward pass per network. Returns the games that ended."""
        requests = games.requests()
        if not requests:
            return []
        options = {"sample": sample, "generator": self.generator} if sample else {"sample": False}
        actions = [0] * len(requests)
        extras: list[dict] = [{}] * len(requests)
        for name, positions in self._groups(requests).items():
            group_actions, group_extras = act_on_requests(self.nets[name], [requests[p] for p in positions], **options)
            for position, action, extra in zip(positions, group_actions, group_extras):
                actions[position] = int(action)
                extras[position] = extra | {"iteration": self.iteration}
        return games.answer(actions, extras)

    # ------------------------------------------------------------------ remote inference

    def _play_remote(self, batches: list[GameBatch], keep_going, finished, *, sample: bool) -> None:
        """Play `batches` with the main process answering, one request in flight per batch.

        While the device works on one batch's request, the worker plays the moves of the other. A batch
        is asked again while `keep_going()`; every request sent is answered before returning, so no
        reply is left in the pipe for the next task."""
        waiting: deque[tuple[GameBatch, int, dict[str, list[int]]]] = deque()

        def ask(games: GameBatch) -> None:
            requests = games.requests()
            if not requests:  # every game of an evaluation batch is over
                return
            groups = self._groups(requests)
            self.message += 1
            batches = [(name, collate([requests[p].encoded for p in positions])) for name, positions in groups.items()]
            self.connection.send(("infer", self.message, batches))
            waiting.append((games, self.message, groups))

        for games in batches:
            ask(games)
        while waiting:
            games, number, groups = waiting.popleft()
            kind, answered, outputs = self.connection.recv()
            assert kind == "inferred" and answered == number, f"expected the answer to request {number}, got {kind} {answered}"
            size = sum(len(positions) for positions in groups.values())
            actions = [0] * size
            extras: list[dict] = [{}] * size
            for (log_probs, values), positions in zip(outputs, groups.values()):
                options = {"sample": True, "generator": self.generator} if sample else {"sample": False}
                group_actions, chosen = pick(torch.from_numpy(log_probs), **options)
                for position, action, extra in zip(positions, group_actions, step_extras(chosen, values)):
                    actions[position] = int(action)
                    extras[position] = extra | {"iteration": self.iteration}
            finished(games.answer(actions, extras))
            if keep_going():
                ask(games)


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
    worker = _Worker(index, config, recorded, connection)
    while True:
        task = connection.recv()
        if task is None:
            return
        try:
            result = worker.collect(task) if isinstance(task, CollectTask) else worker.evaluate(task)
        except BaseException as error:  # report to the main process instead of hanging it
            connection.send(("error", repr(error)))
            raise
        # With the networks served from the main process, it must know which ones games still need.
        connection.send(("ok", result, worker.learner_names()))


_STOP = "stop the sending thread"


def _send_from(connection, outbox: queue.SimpleQueue) -> None:
    while (message := outbox.get()) is not _STOP:
        try:
            connection.send(message)
        except (BrokenPipeError, OSError):
            return


class Collectors:
    """A fixed set of worker processes. Every task goes to every worker; results come back in worker order.

    With `inference_device`, this object also serves the workers' forward passes on that device while a
    task runs (see the module docstring). It is ignored with `workers=0`."""

    def __init__(self, workers: int, config: CollectConfig, inference_device: torch.device | str | None = None):
        context = multiprocessing.get_context("spawn")
        self.device = torch.device(inference_device) if inference_device is not None and workers > 0 else None
        if self.device is not None:
            config = replace(config, remote_inference=True)
            self.config = config
            self.nets: dict[str, PolicyValueNet] = {CURRENT: PolicyValueNet(config.net).to(self.device).eval()}
            self.playing: set[str] = set()  # networks that games still running in the workers need
            self.served = {"requests": 0, "forwards": 0, "rows": 0, "seconds": 0.0}
        self.recorded = context.Value("q", 0)  # the shared count of a CollectTask
        self.local = _Worker(0, config, self.recorded) if workers == 0 else None
        self.connections, self.processes = [], []
        for index in range(workers):
            parent, child = context.Pipe()
            process = context.Process(target=_worker_main, args=(index, child, config, self.recorded), daemon=True)
            process.start()
            self.connections.append(parent)
            self.processes.append(process)
        # Serving, everything sent to a worker goes through a thread of its own. Sent from this thread, a
        # reply larger than the pipe's buffer blocked until the worker read it, while the worker was
        # blocked sending its next request, which this thread would never read: both waited forever.
        self.outboxes: list[queue.SimpleQueue] = []
        if self.device is not None:
            for connection in self.connections:
                outbox: queue.SimpleQueue = queue.SimpleQueue()
                threading.Thread(target=_send_from, args=(connection, outbox), daemon=True).start()
                self.outboxes.append(outbox)

    def _send(self, index: int, message) -> None:
        if self.outboxes:
            self.outboxes[index].put(message)
        else:
            self.connections[index].send(message)

    @property
    def count(self) -> int:
        return max(1, len(self.processes))

    def run(self, task) -> list:
        if isinstance(task, CollectTask):
            self.recorded.value = 0
        if self.local is not None:
            return [self.local.collect(task) if isinstance(task, CollectTask) else self.local.evaluate(task)]
        if self.device is not None:
            self._load(task)
        for index in range(len(self.connections)):
            self._send(index, task)
        results: list = [None] * len(self.connections)
        playing: set[str] = set()
        remaining = len(self.connections)
        while remaining:
            requests = []
            for connection in wait(self.connections):
                while connection.poll():  # everything this worker sent so far
                    message = connection.recv()
                    index = self.connections.index(connection)
                    if message[0] == "infer":
                        requests.append((index, message))
                    elif message[0] == "error":
                        raise RuntimeError(f"worker {index} failed: {message[1]}")
                    else:
                        results[index] = message[1]
                        playing |= message[2]
                        remaining -= 1
            if requests:
                self._serve(requests)
        if self.device is not None and isinstance(task, CollectTask):
            self.playing = playing
        return results

    # ------------------------------------------------------------------ inference server

    def _load(self, task) -> None:
        """The task's networks on the device: current weights, new snapshots; drop snapshots no game needs."""
        self.nets[CURRENT].load_state_dict(task.weights)
        if not isinstance(task, CollectTask):
            return
        for name, state in task.added.items():
            net = PolicyValueNet(self.config.net).to(self.device).eval()
            net.load_state_dict(state)
            self.nets[name] = net
        for name in [name for name in self.nets if name != CURRENT and name not in task.pool and name not in self.playing]:
            del self.nets[name]

    def _serve(self, requests: list) -> None:
        """One forward pass per network over the batches of every request, then one reply per request."""
        began = time.perf_counter()
        by_net: dict[str, list[tuple[int, int]]] = {}  # name -> (request, group) pairs
        for request, (_, message) in enumerate(requests):
            for group, (name, _) in enumerate(message[2]):
                by_net.setdefault(name, []).append((request, group))
        outputs: list[list] = [[None] * len(message[2]) for _, message in requests]
        for name, pairs in by_net.items():
            batches = [requests[request][1][2][group][1] for request, group in pairs]
            log_probs, values = forward(self.nets[name], merge(batches), self.device)
            log_probs = log_probs.numpy()
            start = 0
            for (request, group), batch in zip(pairs, batches):
                rows, options = len(batch.globals), batch.option_mask.shape[1]
                outputs[request][group] = (log_probs[start : start + rows, :options], values[start : start + rows])
                start += rows
            self.served["forwards"] += 1
            self.served["rows"] += start
        for (index, message), output in zip(requests, outputs):
            self._send(index, ("inferred", message[1], output))
        self.served["requests"] += len(requests)
        self.served["seconds"] += time.perf_counter() - began

    def close(self) -> None:
        for index, connection in enumerate(self.connections):
            if self.outboxes:
                self.outboxes[index].put(None)  # the worker stops
                self.outboxes[index].put(_STOP)  # then its sending thread
                continue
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
