# ptcg-rl

Teaching an agent to play the Pokémon TCG with reinforcement learning, starting with the Destiny mirror (Tom Roos, Worlds 2007). The plan is in [PLAN.md](PLAN.md), the rulings applied in [docs/rulings.md](docs/rulings.md).

## Installation

```bash
uv sync
```

## Usage

```python
import random
from ptcg_rl.engine import Game, observe

game = Game(seed=42)                        # Destiny mirror by default
while not game.done:
    decision = game.pending                 # Decision: player, kind, prompt, options
    view = observe(game, decision.player)   # what that player sees
    game.step(random.randrange(len(decision.options)))
print(game.winner, game.end_reason)
print("\n".join(game.log))
```

The engine always waits on a decision (`game.pending`), and an agent answers with the index of an option. Decisions with only one option are resolved automatically.

### Agents and matches

An agent (`ptcg_rl.agents.Agent`) only receives `observe(game, player)`, where `observation["decision"]["options"]` describes each option (`kind`, `label`, `card`, `target`). It returns an index. `ptcg_rl.arena` plays games between two agents A and B, who swap seats every other game.

```python
from ptcg_rl.agents import RandomAgent
from ptcg_rl.arena import play_game, play_match, summarize

game = play_game([RandomAgent(), RandomAgent()], seed=42)
records = play_match(["random", "random"], games=1000, workers=8)
print(summarize(records, ["random", "random"]))
```

```bash
uv run python scripts/simulate.py --games 10000 --workers 8
```

```bash
uv run python scripts/simulate.py --show 42
```

## Tests and fuzzing

```bash
uv run pytest
```

```bash
uv run python scripts/fuzz.py --games 100000 --workers 8
```

```bash
uv run python scripts/fuzz.py --seed 123
```

```bash
uv run python scripts/bench.py --games 2000            # single-process throughput: training loop and fuzz loop
uv run python scripts/bench.py --mode training --profile
```

## Layout

```
ptcg_rl/engine/
  carddb.py      card definitions (data/cards.json) and deck lists
  state.py       Card, PokemonSlot (Pokémon in play), PlayerState (zones)
  decisions.py   Decision / Option
  energy.py      energy provided and payment of costs
  game.py        setup, turn, attack, damage, KO, Checkup, victory
  registry.py    registry of card effects
  cards/         effects: pokemon.py (attacks, Poké-Powers), trainers.py
  observe.py     a player's view (hides hidden information)
  invariants.py  consistency checks (60 cards, Bench, damage…)
ptcg_rl/agents/  Agent interface, RandomAgent, registry by name
ptcg_rl/arena.py play_game, play_match (parallel, reproducible), summarize
tests/           one or more tests per card and per rule, plus agents and matches
scripts/simulate.py  match between two agents, with statistics
scripts/fuzz.py  random games in parallel
scripts/bench.py single-process throughput (games/s, decisions/s), optional cProfile
```
