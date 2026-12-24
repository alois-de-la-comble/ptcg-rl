"""One position at a time for the desktop game. No training dependencies."""

from __future__ import annotations

import copy
import hashlib
import math
import random

import numpy as np
import onnxruntime as ort

from ptcg_rl.agents import Agent

from . import hub
from .encode import Batch, collate, encode


def open_graph(graph: bytes) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1  # small single-position inference
    return ort.InferenceSession(graph, sess_options=options, providers=["CPUExecutionProvider"])


def predict(session: ort.InferenceSession, batch: Batch) -> tuple[np.ndarray, np.ndarray]:
    # The exporter may prune unused features in an experimental architecture.
    inputs = {field.name: getattr(batch, field.name) for field in session.get_inputs()}
    logits, value = session.run(["logits", "value"], inputs)
    return logits, value


def softmax(logits: np.ndarray) -> np.ndarray:
    weights = np.exp(logits - logits.max())
    return weights / weights.sum()


class OnnxAgent(Agent):
    name = "policy"

    def __init__(self, model_id: str, *, sample: bool, temperature: float):
        entry = hub.Manifest.read().get(model_id)
        path = hub.LOCAL_DIR / entry.id / hub.GRAPH
        if sample and (temperature <= 0 or not math.isfinite(temperature)):
            raise ValueError("Sampling requires a positive finite temperature")
        graph = path.read_bytes() if path.is_file() else b""
        if not graph or hashlib.sha256(graph).hexdigest() != dict(entry.sha256).get(hub.GRAPH):
            raise ValueError(f"Missing or damaged bundled model {model_id!r}")
        self.session = open_graph(graph)
        self.sample = sample
        self.temperature = temperature
        self.generator = random.Random(0)

    def __deepcopy__(self, memo):
        # Undo rewinds the RNG. The immutable inference session is shared throughout a game.
        clone = copy.copy(self)
        clone.generator = copy.deepcopy(self.generator, memo)
        return clone

    def start_game(self, player: int, seed: int) -> None:
        self.generator.seed(seed)

    def choose(self, observation: dict) -> int:
        logits, _ = predict(self.session, collate([encode(observation)]))
        if not self.sample:
            return int(logits[0].argmax())
        weights = softmax(logits[0] / self.temperature)
        return self.generator.choices(range(len(weights)), weights=weights, k=1)[0]

    def assess(self, observation: dict) -> tuple[list[float], float]:
        logits, value = predict(self.session, collate([encode(observation)]))
        return softmax(logits[0]).tolist(), float(value[0])
