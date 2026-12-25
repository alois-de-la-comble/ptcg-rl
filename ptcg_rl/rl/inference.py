"""Optional batched inference for collectors. Workers keep their own sampling RNGs."""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from multiprocessing.connection import wait

import torch

from .encode import collate, merge
from .env import GameBatch, Request
from .network import NetConfig, PolicyValueNet
from .policy import forward, pick, step_extras

CURRENT = "current"


def groups_by_network(requests: list[Request]) -> dict[str, list[int]]:
    """Positions of the requests by network name, so each network answers its own in one batch."""
    groups: dict[str, list[int]] = {}
    for position, request in enumerate(requests):
        groups.setdefault(request.learner.name, []).append(position)
    return groups


def play_remote(connection, generator, iteration: int, batches: list[GameBatch], keep_going, finished, *, sample: bool) -> None:
    """Play `batches` with the main process answering, one request in flight per batch.

    While the device works on one batch's request, the worker plays the moves of the other. A batch
    is asked again while `keep_going()`; every request sent is answered before returning, so no
    reply is left in the pipe for the next task."""
    waiting: deque[tuple[GameBatch, int, dict[str, list[int]]]] = deque()

    number = 0

    def ask(games: GameBatch) -> None:
        nonlocal number
        requests = games.requests()
        if not requests:  # every game of an evaluation batch is over
            return
        groups = groups_by_network(requests)
        number += 1
        batches = [(name, collate([requests[p].encoded for p in positions])) for name, positions in groups.items()]
        connection.send(("infer", number, batches))
        waiting.append((games, number, groups))

    for games in batches:
        ask(games)
    while waiting:
        games, expected, groups = waiting.popleft()
        kind, answered, outputs = connection.recv()
        assert kind == "inferred" and answered == expected, f"expected the answer to request {expected}, got {kind} {answered}"
        size = sum(len(positions) for positions in groups.values())
        actions = [0] * size
        extras: list[dict] = [{}] * size
        for (log_probs, values), positions in zip(outputs, groups.values()):
            options = {"sample": True, "generator": generator} if sample else {"sample": False}
            group_actions, chosen = pick(torch.from_numpy(log_probs), **options)
            for position, action, extra in zip(positions, group_actions, step_extras(chosen, values)):
                actions[position] = int(action)
                extras[position] = extra | {"iteration": iteration}
        finished(games.answer(actions, extras))
        if keep_going():
            ask(games)


_STOP = "stop the sending thread"


def _send_from(connection, outbox: queue.SimpleQueue) -> None:
    while (message := outbox.get()) is not _STOP:
        try:
            connection.send(message)
        except (BrokenPipeError, OSError):
            return


class InferenceServer:
    """Hold current and in-flight snapshot networks on one device across tasks."""

    def __init__(self, config: NetConfig, device: torch.device, connections: list):
        self.device = device
        self.connections = connections
        self.config = config
        self.nets: dict[str, PolicyValueNet] = {CURRENT: PolicyValueNet(config).to(self.device).eval()}
        self.playing: set[str] = set()  # networks that games still running in the workers need
        self.served = {"requests": 0, "forwards": 0, "rows": 0, "seconds": 0.0}
        # Serving, everything sent to a worker goes through a thread of its own. Sent from this thread, a
        # reply larger than the pipe's buffer blocked until the worker read it, while the worker was
        # blocked sending its next request, which this thread would never read: both waited forever.
        self.outboxes: list[queue.SimpleQueue] = []
        for connection in self.connections:
            outbox: queue.SimpleQueue = queue.SimpleQueue()
            threading.Thread(target=_send_from, args=(connection, outbox), daemon=True).start()
            self.outboxes.append(outbox)

    def close(self) -> None:
        for outbox in self.outboxes:
            outbox.put(None)  # worker
            outbox.put(_STOP)  # sender

    def run(self, task, *, collect: bool) -> list:
        self._load(task, collect)
        for index in range(len(self.connections)):
            self.outboxes[index].put(task)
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
        if collect:
            self.playing = playing
        return results

    # ------------------------------------------------------------------ inference server

    def load_champion(self, weights: dict) -> None:
        if "champion" not in self.nets:
            self.nets["champion"] = PolicyValueNet(self.config).to(self.device).eval()
        self.nets["champion"].load_state_dict(weights)

    def _load(self, task, collect: bool) -> None:
        """The task's networks on the device: current weights, new snapshots; drop snapshots no game needs."""
        self.nets[CURRENT].load_state_dict(task.weights)
        if not collect:
            return
        for name, state in task.added.items():
            net = PolicyValueNet(self.config).to(self.device).eval()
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
            self.outboxes[index].put(("inferred", message[1], output))
        self.served["requests"] += len(requests)
        self.served["seconds"] += time.perf_counter() - began
