from .base import Agent
from .greedy import GreedyAgent
from .greedy_v1 import GreedyAgentV1
from .greedy_v2 import GreedyAgentV2
from .random_agent import RandomAgent


class TrainedPolicy(Agent):
    """A trained network, "policy:checkpoint=path" or a published one, "policy:model=id",
    then optionally ",sample=1,temperature=0.5".

    Only a name in AGENTS: it builds a ptcg_rl.rl.policy.PolicyAgent, imported on demand so that the
    engine and the other agents don't need torch."""

    name = "policy"

    def __init__(self):
        raise ValueError("policy needs a network: policy:checkpoint=path or policy:model=id")

    @classmethod
    def with_parameters(cls, parameters: dict[str, str]) -> Agent:
        from ptcg_rl.rl.policy import PolicyAgent

        return PolicyAgent.with_parameters(parameters)

    def choose(self, observation: dict) -> int:  # pragma: no cover - never instantiated
        raise NotImplementedError


# Agents that scripts can build by name.
AGENTS: dict[str, type[Agent]] = {
    RandomAgent.name: RandomAgent,
    GreedyAgent.name: GreedyAgent,
    GreedyAgentV1.name: GreedyAgentV1,  # frozen first heuristic
    GreedyAgentV2.name: GreedyAgentV2,  # frozen reference opponent
    TrainedPolicy.name: TrainedPolicy,
}


def make_agent(spec: str) -> Agent:
    """Build an agent from its name, optionally with parameters: "greedy" or "greedy:hand=0.5,attack_value=marginal"."""
    name, _, parameter_text = spec.partition(":")
    if name not in AGENTS:
        raise ValueError(f"unknown agent {name!r}; known agents: {', '.join(AGENTS)}")
    if not parameter_text:
        return AGENTS[name]()
    parameters = dict(item.split("=", 1) for item in parameter_text.split(","))
    return AGENTS[name].with_parameters(parameters)


__all__ = ["Agent", "GreedyAgent", "GreedyAgentV1", "GreedyAgentV2", "RandomAgent", "AGENTS", "make_agent"]
