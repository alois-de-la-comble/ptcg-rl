from .base import Agent
from .random_agent import RandomAgent

# Agents that scripts can build by name.
AGENTS: dict[str, type[Agent]] = {RandomAgent.name: RandomAgent}


def make_agent(name: str) -> Agent:
    try:
        return AGENTS[name]()
    except KeyError:
        raise ValueError(f"unknown agent {name!r}; known agents: {', '.join(AGENTS)}") from None


__all__ = ["Agent", "RandomAgent", "AGENTS", "make_agent"]
