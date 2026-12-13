"""Answer decisions with a network: in batches for training, or one at a time as an Agent."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from ptcg_rl.agents import Agent

from .encode import Batch, Encoded, collate, encode
from .env import Request
from .network import PolicyValueNet, to_tensors


@torch.inference_mode()
def act(
    net: PolicyValueNet,
    encoded: Sequence[Encoded],
    *,
    sample: bool = True,
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(actions, log-probabilities of those actions, values) for a batch of encoded observations.

    `sample=False` takes the most likely option. The log-probability is the one under temperature 1,
    which is what PPO needs."""
    log_probs, values = forward(net, collate(list(encoded)), device)
    actions, chosen = pick(log_probs, sample=sample, temperature=temperature, generator=generator)
    return actions, chosen, values


@torch.inference_mode()
def forward(net: PolicyValueNet, batch: Batch, device: torch.device | str = "cpu") -> tuple[torch.Tensor, np.ndarray]:
    """(log-probabilities of every option on the CPU, -inf on padding; values) for a collated batch."""
    output = net(to_tensors(batch, device))
    return torch.log_softmax(output.logits.float(), dim=-1).cpu(), output.value.float().cpu().numpy()


def pick(
    log_probs: torch.Tensor, *, sample: bool = True, temperature: float = 1.0, generator: torch.Generator | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """(actions, their log-probabilities under temperature 1) from CPU log-probabilities (B, O)."""
    if sample:
        scaled = log_probs if temperature == 1.0 else torch.log_softmax(log_probs / temperature, dim=-1)
        actions = torch.multinomial(scaled.exp(), 1, generator=generator).squeeze(-1)
    else:
        actions = log_probs.argmax(dim=-1)
    chosen = log_probs.gather(1, actions.unsqueeze(-1)).squeeze(-1)
    return actions.numpy(), chosen.numpy()


def act_on_requests(net: PolicyValueNet, requests: Sequence[Request], **options) -> tuple[np.ndarray, list[dict]]:
    """Actions for GameBatch requests, with {"log_prob", "value"} extras to record with each step."""
    actions, log_probs, values = act(net, [request.encoded for request in requests], **options)
    return actions, step_extras(log_probs, values)


def step_extras(log_probs: np.ndarray, values: np.ndarray) -> list[dict]:
    return [{"log_prob": float(log_prob), "value": float(value)} for log_prob, value in zip(log_probs, values)]


class PolicyAgent(Agent):
    """A network as an Agent: plays in the arena, against the heuristic, or against you in the browser."""

    name = "policy"

    def __init__(self, net: PolicyValueNet, *, sample: bool = False, temperature: float = 1.0, seed: int = 0):
        self.net = net.eval()
        self.sample = sample
        self.temperature = temperature
        self.generator = torch.Generator().manual_seed(seed)

    @classmethod
    def load(cls, path: str, **options) -> "PolicyAgent":
        return cls(PolicyValueNet.from_checkpoint(torch.load(path, map_location="cpu")), **options)

    @classmethod
    def published(cls, model_id: str, **options) -> "PolicyAgent":
        """A model of data/models.json, downloaded from the Hub the first time (see hub.py)."""
        from .hub import load_net

        return cls(load_net(model_id), **options)

    @classmethod
    def with_parameters(cls, parameters: dict[str, str]) -> "PolicyAgent":
        """policy:checkpoint=path or policy:model=id (published), then [,sample=1][,temperature=0.5]"""
        unknown = set(parameters) - {"checkpoint", "model", "sample", "temperature"}
        if unknown or len({"checkpoint", "model"} & set(parameters)) != 1:
            raise ValueError(
                f"policy takes checkpoint=path or model=id, and optionally sample=0|1 and temperature; got {parameters}"
            )
        options = {"sample": parameters.get("sample", "0") == "1", "temperature": float(parameters.get("temperature", 1.0))}
        if "model" in parameters:
            return cls.published(parameters["model"], **options)
        return cls.load(parameters["checkpoint"], **options)

    def start_game(self, player: int, seed: int) -> None:
        self.generator.manual_seed(seed)

    def choose(self, observation: dict) -> int:
        actions, _, _ = act(self.net, [encode(observation)], sample=self.sample, temperature=self.temperature, generator=self.generator)
        return int(actions[0])

    @torch.inference_mode()
    def assess(self, observation: dict) -> tuple[list[float], float]:
        """(probability of each option, value) for any player's observation, under temperature 1.

        The web page uses it to judge the human's moves (Professor Oak's warnings)."""
        output = self.net(to_tensors(collate([encode(observation)]), "cpu"))
        probabilities = torch.softmax(output.logits[0], dim=-1)[: len(observation["decision"]["options"])]
        return probabilities.tolist(), float(output.value[0])
