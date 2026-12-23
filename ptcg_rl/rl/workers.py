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

The bank of hard positions (bank.py): every step records its `ply`, so a finished self-play game can be
replayed to any decision. With a bank, a worker sends its collection first, then mines the self-play
games of that task and verifies the best candidates on its CPU while the main process updates, and sends
a `BankReport`, which `Collectors.reports` holds after the next CollectTask. A share of its new games
start from the bank positions that come with each task (`CollectTask.restarts`): self-play, from the
position with the hidden cards of the player to move dealt again.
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

from .bank import BankConfig, BankReport, mine, restart_game, verify, verify_preferences
from .branch import Position, episode_history
from .encode import collate, merge
from .env import Episode, GameBatch, Learner, Request, _Slot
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
    # The bank of hard positions (bank.py): mining, verification and restarts. None: off.
    bank: BankConfig | None = None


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
    # Bank positions to restart from, drawn by priority (bank.py); a worker picks one at random for each
    # new game that restarts (a share `restart_share` of them).
    restarts: list[Position] = field(default_factory=list)
    restart_share: float = 0.0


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
        # The bank: positions to restart from, games that did (never mined), counts for this task.
        self.restart_rng = random.Random(config.seed * 7919 + index + 1)  # apart: the games don't change without a bank
        self.restart_positions: list[Position] = []
        self.restarted: set[int] = set()  # seeds of the games that started from a bank position
        self.started = self.restarts = 0
        self.restart_share = 0.0
        # Recent replayable self-play games to mine from: a worker still verifying while the others fill
        # the shared count of decisions may end a task without a game of its own.
        self.recent_games: deque[tuple[int, tuple[int, ...]]] = deque(maxlen=64)
        self.verified_keys: deque[tuple] = deque(maxlen=4096)  # positions already verified here
        first_seed = config.seed * 10**12 + index * SEEDS_PER_WORKER
        if self.remote:  # two halves: one waits for the device while the worker plays the other
            half = max(1, config.games_in_flight // 2)
            sizes = (half, max(1, config.games_in_flight - half))
            self.batches = [_Games(size, self._seats, first_seed=first_seed + part * SEEDS_PER_WORKER // 2, restart=self._restart) for part, size in enumerate(sizes)]
        else:
            self.batches = [_Games(config.games_in_flight, self._seats, first_seed=first_seed, restart=self._restart)]
        self.games = self.batches[0]
        self.to_mine: tuple[CollectTask, list[Episode], int, int] | None = None  # the last CollectTask, with a bank
        self.bank_net: PolicyValueNet | None = None  # a CPU copy for the bank work, when the network is served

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

    def _restart(self, seed: int):
        """For a new game of seed `seed`: a game at a bank position, or None to start a normal game."""
        bank = self.config.bank
        if bank is None:
            return None
        self.started += 1
        if not self.restart_positions or self.restart_rng.random() >= self.restart_share:
            return None
        self.restarts += 1
        self.restarted.add(seed)
        return restart_game(self.restart_rng.choice(self.restart_positions), self.restart_rng)

    def collect(self, task: CollectTask) -> tuple[Rollout | None, list[GameSummary], float]:
        """(training data, a summary per finished game, mean age of the steps in iterations)."""
        self.iteration = task.iteration
        self.restart_positions = list(task.restarts)
        self.restart_share = task.restart_share
        self.started = self.restarts = 0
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
        self.to_mine = (task, episodes, self.started, self.restarts) if config.bank is not None else None
        return rollout, [_summary(episode) for episode in episodes], sum(ages) / max(1, len(ages))

    def bank_work(self) -> BankReport | None:
        """Mine the self-play games that ended in the last CollectTask and verify the best candidates, with
        that task's network on this CPU. None without a bank.

        Runs after the collection, with its own seeds: the next task's games don't depend on it."""
        if self.to_mine is None:
            return None
        (task, episodes, started, restarts), self.to_mine = self.to_mine, None
        began = time.perf_counter()
        if self.remote:
            if self.bank_net is None:
                self.bank_net = PolicyValueNet(self.config.net).eval()
            self.bank_net.load_state_dict(task.weights)
            net = self.bank_net
        else:
            net = self.nets[CURRENT]
        for episode in episodes:
            if episode.seed in self.restarted:  # not replayable from its seed and answers
                self.restarted.discard(episode.seed)
                continue
            if (history := episode_history(episode)) is not None:  # self-play: every answer recorded
                self.recent_games.append((episode.seed, history))
        seed = ((self.config.seed * 1_000_003 + task.iteration) * 1024 + self.index) % 2**62
        candidates = mine(net, list(self.recent_games), self.config.bank, seed=seed, skip=set(self.verified_keys))
        self.verified_keys.extend((item.position.seed, item.position.history) for item in candidates)
        if self.config.bank.preferences:
            pairs = verify_preferences(net, candidates, self.config.bank, seed=seed)
            return BankReport(seconds=time.perf_counter() - began, candidates=len(candidates), preferences=pairs)
        verified = verify(net, candidates, self.config.bank, seed=seed) if candidates else []
        return BankReport(verified, time.perf_counter() - began, started, restarts)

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
        plies = _plies(games, requests)
        for name, positions in self._groups(requests).items():
            group_actions, group_extras = act_on_requests(self.nets[name], [requests[p] for p in positions], **options)
            for position, action, extra in zip(positions, group_actions, group_extras):
                actions[position] = int(action)
                extras[position] = extra | {"iteration": self.iteration, "ply": plies[position]}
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
            plies = _plies(games, games.requests())
            for (log_probs, values), positions in zip(outputs, groups.values()):
                options = {"sample": True, "generator": self.generator} if sample else {"sample": False}
                group_actions, chosen = pick(torch.from_numpy(log_probs), **options)
                for position, action, extra in zip(positions, group_actions, step_extras(chosen, values)):
                    actions[position] = int(action)
                    extras[position] = extra | {"iteration": self.iteration, "ply": plies[position]}
            finished(games.answer(actions, extras))
            if keep_going():
                ask(games)


class _Games(GameBatch):
    """A GameBatch whose new games may start from a bank position, as self-play of the current network.

    `restart(seed)` is asked at every new game and gives a Game, or None for a normal game of `seed`."""

    def __init__(self, size, seats, *, first_seed: int = 0, games: int | None = None, restart=None):
        self.restart = restart  # before GameBatch starts its first games
        super().__init__(size, seats, first_seed=first_seed, games=games)

    def _start(self) -> _Slot | None:
        if self.restart is not None and (self.games is None or self.started < self.games):
            game = self.restart(self.first_seed + self.started)
            if game is not None:
                number = self.started
                self.started += 1
                learner = Learner(CURRENT)
                return _Slot(number, game, (learner, learner), {})
        return super()._start()


def _plies(games: GameBatch, requests: list[Request]) -> list[int]:
    """For each request, the number of answers its game has had: with the answers recorded in a self-play
    game, the game can be replayed to any decision (branch.episode_history)."""
    return [len(games.slots[request.slot].game.history) for request in requests]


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
        if worker.to_mine is not None:  # while the main process updates
            try:
                report = worker.bank_work()
            except BaseException as error:
                connection.send(("error", repr(error)))
                raise
            connection.send(("bank", report))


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
        # The bank: each worker's BankReport as of the last CollectTask (None without a bank). In process,
        # from that task's games; from worker processes, from the task before it.
        self.reports: list[BankReport | None] = []
        self._inbox: list[BankReport | None] = [None] * max(1, workers)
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
        # The bank, the same: a worker sends its report while this process updates, and blocks until it is
        # read, at the next task, which this thread would be blocked sending.
        self.outboxes: list[queue.SimpleQueue] = []
        if self.device is not None or config.bank is not None:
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
            if not isinstance(task, CollectTask):
                return [self.local.evaluate(task)]
            result = self.local.collect(task)
            self.reports = [self.local.bank_work()]
            return [result]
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
                    elif message[0] == "bank":  # from the CollectTask before this task
                        self._inbox[index] = message[1]
                    else:
                        results[index] = message[1]
                        playing |= message[2]
                        remaining -= 1
            if requests:
                self._serve(requests)
        if self.device is not None and isinstance(task, CollectTask):
            self.playing = playing
        if isinstance(task, CollectTask):
            self.reports, self._inbox = self._inbox, [None] * len(self.connections)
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
