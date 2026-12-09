# ptcg-rl

Teaching an agent to play the Pokémon TCG with reinforcement learning, starting with the Destiny mirror (Tom Roos, Worlds 2007). The plan is in [PLAN.md](PLAN.md), the rulings applied in [docs/rulings.md](docs/rulings.md).

**Documentation: [alois-de-la-comble.github.io/ptcg-rl](https://alois-de-la-comble.github.io/ptcg-rl/)** ([docs/index.html](docs/index.html) in the repository). Its home page lists every doc by what you want to do (play, understand the engine or the agents, train, share a model) and searches all of them. New here? Start with the [walkthrough](docs/walkthrough.html): play a game, drive the engine, write an agent, and follow the heuristic agent through one decision.

This is an unofficial fan project for research and teaching. It is not affiliated with, endorsed or sponsored by Nintendo, The Pokémon Company, Game Freak or Creatures. Pokémon and the names of the cards are trademarks of their respective owners. The repository holds none of the card artwork: the play page downloads it on your machine.

## Installation

With [uv](https://docs.astral.sh/uv/), which installs Python 3.13 and the locked dependencies, PyTorch included:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # if uv is missing
git clone https://github.com/alois-de-la-comble/ptcg-rl.git && cd ptcg-rl
uv sync
uv run pytest -q
```

To train the agent on a Linux machine with an NVIDIA GPU, follow [docs/training-on-ubuntu.md](docs/training-on-ubuntu.md).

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

An agent (`ptcg_rl.agents.Agent`) only receives `observe(game, player)`, where `observation["decision"]["options"]` describes each option (`kind`, `label`, `card`, `target`, plus `attack`, `count` or `zone` when they apply), and `source` and `subject` say which card effect asks and about which Pokémon. It returns an index.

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

### Reinforcement learning

`ptcg_rl/rl/` turns observations into tensors (`encode`), scores options with a small transformer (`PolicyValueNet`), and plays many games at once against itself, a snapshot or an agent (`GameBatch`). See [docs/rl-memo.md](docs/rl-memo.md), section 6. A trained checkpoint is an agent like the others: `policy:checkpoint=path`.

```bash
uv run python scripts/clone.py record --data runs/greedy-games --games 10000   # warm start: greedy's games
uv run python scripts/clone.py fit --data runs/greedy-games --run runs/clone   # a network that plays like greedy
uv run python scripts/train.py --run runs/warm --init runs/clone/latest.pt     # PPO from it; GPU update if there is one
uv run python scripts/train.py --run runs/warm --resume         # continue a run
uv run python scripts/bench_rl.py --games 300 --batch 128      # self-play collection throughput
```

A run writes `metrics.jsonl` (one line per iteration), `evaluations.jsonl` (win rates on fixed seeds), TensorBoard curves (`uv run tensorboard --logdir runs`) and checkpoints to its directory; `runs/` is not committed. Training runs best on a Linux machine with an NVIDIA GPU: the step-by-step guide is [docs/training-on-ubuntu.md](docs/training-on-ubuntu.md), the measurements are in [docs/rl-memo.md](docs/rl-memo.md), sections 8 and 9.

### Sharing trained models

Trained a model? Share it: upload it to your Hugging Face model repo, then open a pull request that adds it to `data/models.json`, and everyone can pick it in the browser, credited to you. The step-by-step guide is [docs/publishing-models.md](docs/publishing-models.md).

```bash
hf auth login                                                  # once, with a write token
uv run python scripts/export_model.py runs/<run>/latest.pt --id <your-name>-destiny-mirror-v1 \
    --plays destiny:destiny --notes "how it was trained, its win rate against greedy" \
    --upload --repo <your Hub user name>/ptcg-rl-models
```

`data/models.json` lists each model with the matchups it plays (`deck:against`), its Hub repo, the commit and the fingerprints of its files. A shared model is an agent, `policy:model=<id>`, downloaded the first time it is used.

### Playing in the browser

```bash
uv run python scripts/play.py
```

Then open http://127.0.0.1:8000 (`--seed`, `--seat 0|1`, `--port`, `--agent random|greedy|policy:checkpoint=path|policy:model=id`). You play one seat, the agent the other.
- Pick your deck, the opponent's deck and the opponent for the next game: the built-in agents play any deck, a published model only the matchups `data/models.json` lists for it.
- Click an option (or press 1 to 9), or click a highlighted card in your hand and then its target. U undoes your last decision.
- "Show hidden cards" reveals both hands, the decks and the prizes.
- "Export" gives the game as JSON (paste it into "Load" to come back) and a unit-test skeleton that replays the position, to turn a rules bug into a test.
- The card images are not in the repository. The server downloads each one (from pokemontcg.io, and the card back from the official TCG site) the first time the page needs it, keeps it in `data/images/` (ignored by git), and fetches the missing ones in the background at start, so after the first game the page works offline. `uv run python scripts/fetch_images.py` downloads them all ahead of time.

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
ptcg_rl/arena.py play_game (with an optional per-decision hook), play_match (parallel, reproducible), summarize
ptcg_rl/rl/      vocab.py, encode.py (observation -> arrays), network.py (policy/value transformer), env.py (batched games, trajectories), policy.py (sampling, PolicyAgent), hub.py (published models: data/models.json, download), rollout.py (GAE, training arrays), ppo.py (the update), workers.py (collection processes), train.py (the loop), clone.py (warm start: greedy's games, behaviour cloning), board.py (TensorBoard curves)
ptcg_rl/web/     play against an agent: session.py (game, undo, export), server.py (JSON API), images.py (card images, downloaded on demand), static/ (page)
tests/           one or more tests per card and per rule, plus agents, matches and the web session
scripts/play.py  web interface to play against an agent
scripts/simulate.py  match between two agents (specs like greedy:plan_depth=0), with statistics
scripts/sweep_mirror.py  greedy variants against a frozen greedy (greedy_v2, or OPPONENT=greedy_v1) on the same seeds
scripts/fuzz.py  random games in parallel
scripts/bench.py single-process throughput (games/s, decisions/s), optional cProfile
scripts/bench_rl.py  self-play collection throughput with the network
scripts/train.py PPO training (docs/ppo.html)
scripts/clone.py warm start: record greedy's games, then clone greedy (docs/ppo.html, section 9)
scripts/export_model.py  publish a checkpoint to the Hugging Face Hub and list it in data/models.json
```
