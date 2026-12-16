import sys

from .base import Agent
from .greedy import GreedyAgent
from .greedy_v1 import GreedyAgentV1
from .greedy_v2 import GreedyAgentV2
from .random_agent import RandomAgent


class TrainedPolicy(Agent):
    """A trained network, "policy:checkpoint=path" or a published one, "policy:model=id",
    then optionally ",sample=1,temperature=0.5".

    Only import the selected runtime when a trained agent is requested."""

    name = "policy"

    def __init__(self):
        raise ValueError("policy needs a network: policy:checkpoint=path or policy:model=id")

    @classmethod
    def with_parameters(cls, parameters: dict[str, str]) -> Agent:
        if getattr(sys, "frozen", False):
            if "checkpoint" in parameters:
                raise ValueError("PyTorch checkpoints require the source version of PTCG Play")
            from ptcg_rl.rl.onnx_policy import OnnxAgent

            options = policy_options(parameters)
            return OnnxAgent(parameters["model"], **options)

        from ptcg_rl.rl.policy import PolicyAgent

        return PolicyAgent.with_parameters(parameters)

    def choose(self, observation: dict) -> int:  # pragma: no cover - never instantiated
        raise NotImplementedError


def policy_options(parameters: dict[str, str]) -> dict:
    unknown = set(parameters) - {"checkpoint", "model", "sample", "temperature"}
    if unknown or len({"checkpoint", "model"} & set(parameters)) != 1:
        raise ValueError(
            f"policy takes checkpoint=path or model=id, and optionally sample=0|1 and temperature; got {parameters}"
        )
    return {"sample": parameters.get("sample", "0") == "1", "temperature": float(parameters.get("temperature", 1.0))}


# Agents that scripts can build by name.
AGENTS: dict[str, type[Agent]] = {
    RandomAgent.name: RandomAgent,
    GreedyAgent.name: GreedyAgent,
    GreedyAgentV1.name: GreedyAgentV1,  # frozen first heuristic
    GreedyAgentV2.name: GreedyAgentV2,  # frozen reference opponent
    TrainedPolicy.name: TrainedPolicy,
}


def agent_plays(spec: str, deck: str, against: str) -> bool:
    """Whether the agent of `spec` ("greedy:plan_depth=0") can play `deck` against `against`. A trained
    network answers for any deck here: data/models.json says which matchups a published one plays."""
    name = spec.partition(":")[0]
    if name not in AGENTS:
        raise ValueError(f"unknown agent {name!r}; known agents: {', '.join(AGENTS)}")
    return AGENTS[name].plays(deck, against)


def make_agent(spec: str) -> Agent:
    """Build an agent from its name, optionally with parameters: "greedy" or "greedy:hand=0.5,attack_value=marginal"."""
    name, _, parameter_text = spec.partition(":")
    if name not in AGENTS:
        raise ValueError(f"unknown agent {name!r}; known agents: {', '.join(AGENTS)}")
    if not parameter_text:
        return AGENTS[name]()
    parameters = dict(item.split("=", 1) for item in parameter_text.split(","))
    return AGENTS[name].with_parameters(parameters)


__all__ = ["Agent", "GreedyAgent", "GreedyAgentV1", "GreedyAgentV2", "RandomAgent", "AGENTS", "agent_plays", "make_agent"]
