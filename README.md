# ptcg-rl

Teaching an agent to play the Pokémon TCG with reinforcement learning, starting with the Destiny mirror (Tom Roos, Worlds 2007). The plan is in [PLAN.md](PLAN.md), the rulings applied in [docs/rulings.md](docs/rulings.md).

Start with the walkthrough, [docs/index.html](docs/index.html): play a game, drive the engine, write an agent, and follow the heuristic agent through one decision. The memo for the reinforcement learning phase is [docs/rl-memo.md](docs/rl-memo.md).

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

An agent (`ptcg_rl.agents.Agent`) only receives `observe(game, player)`, where `observation["decision"]["options"]` describes each option (`kind`, `label`, `card`, `target`). It returns an index.

The observation also holds what a careful player knows without seeing it:
- the opponent's flags for their last turn;
- the cards they were seen to put in their hand (`known_hand`);
- the cards each side has that the viewer cannot locate (`unseen_cards`, `{name: count}`);
- your prizes once you have searched your deck (`prize_cards`).

The heuristic agent built on it is designed in [docs/heuristic.md](docs/heuristic.md). `ptcg_rl.arena` plays games between two agents A and B, who swap seats every other game.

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

### Playing in the browser

```bash
uv run python scripts/play.py
```

Then open http://127.0.0.1:8000 (`--seed`, `--seat 0|1`, `--port`, `--agent random|greedy`). You play one seat, the agent the other.
- Click an option (or press 1 to 9), or click a highlighted card in your hand and then its target. U undoes your last decision.
- "Show hidden cards" reveals both hands, the decks and the prizes.
- "Export" gives the game as JSON (paste it into "Load" to come back) and a unit-test skeleton that replays the position, to turn a rules bug into a test.
- The card images and the card back are in `data/images/`, so the page works offline. After adding cards to `data/cards.json`, run `uv run python scripts/fetch_images.py` to download theirs (a card without one falls back to pokemontcg.io).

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
ptcg_rl/agents/  Agent interface, RandomAgent, GreedyAgent (best end of turn after each option, with a one-action turn plan), GreedyAgentV1 and GreedyAgentV2 (frozen references), registry by name
ptcg_rl/heuristic/  position model from an observation, attack estimates, evaluation Φ, forward model, turn planner (docs/heuristic.md)
ptcg_rl/heuristic_v1/  frozen copy of the first heuristic
ptcg_rl/heuristic_v2/  frozen copy of the second heuristic, the reference for improvements
ptcg_rl/arena.py play_game, play_match (parallel, reproducible), summarize
ptcg_rl/web/     play against an agent: session.py (game, undo, export), server.py (JSON API), static/ (page)
tests/           one or more tests per card and per rule, plus agents, matches and the web session
scripts/play.py  web interface to play against an agent
scripts/simulate.py  match between two agents (specs like greedy:plan_depth=0), with statistics
scripts/sweep_mirror.py  greedy variants against a frozen greedy (greedy_v2, or OPPONENT=greedy_v1) on the same seeds
scripts/fuzz.py  random games in parallel
scripts/bench.py single-process throughput (games/s, decisions/s), optional cProfile
```
