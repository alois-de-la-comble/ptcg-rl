from .base import Agent
from .greedy import GreedyAgent
from .greedy_v1 import GreedyAgentV1
from .greedy_v2 import GreedyAgentV2
from .random_agent import RandomAgent

# Agents that scripts can build by name.
AGENTS: dict[str, type[Agent]] = {
    RandomAgent.name: RandomAgent,
    GreedyAgent.name: GreedyAgent,
    GreedyAgentV1.name: GreedyAgentV1,  # frozen first heuristic
    GreedyAgentV2.name: GreedyAgentV2,  # frozen reference opponent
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
