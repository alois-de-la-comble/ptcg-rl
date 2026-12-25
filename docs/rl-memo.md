# Memo for the reinforcement learning phase

**English** / [Français](rl-memo.fr.md)

This memo is for whoever implements phase 5 of [PLAN.md](../PLAN.md): an agent trained in self-play that should beat the heuristic over 60 % of 10,000 games. It doesn't say how to build that agent. It lists what phases 1 to 4 already provide, what each piece is good for, and the traps found along the way. The walkthrough ([docs/index.html](index.html)) shows the same pieces in action.

## 1. The environment

**The decision loop is the whole interface.** `ptcg_rl/engine/game.py`:

```python
game = Game(seed=seed, keep_log=False)     # keep_log=False for speed
while not game.done:
    decision = game.pending                # Decision(player, kind, prompt, options)
    observation = observe(game, decision.player)
    game.step(index)                       # index into decision.options
game.winner, game.end_reason               # winner None on a draw
```

- **Actions are option indices.** The option list changes size at every decision. Decisions with a single option are resolved by the engine (`auto_resolve=True`), so every decision an agent sees is a real choice.
- **Each option is described** by `kind`, `label` (human readable), `card` (the card it's about) and `target` (`(owner, position)`, where position 0 is the Active and i+1 is Bench i). See `ptcg_rl/engine/decisions.py`.
  - Option kinds: `play_basic`, `evolve`, `attach`, `play_trainer`, `use`, `retreat`, `attack`, `end_turn`, `card`, `target`, `count`, `skip`.
  - Decision kinds: `main`, `setup_active`, `setup_bench`, `promote`, `use_power`, `search`, `choose_card`, `choose_target`, `discard`, `discard_bench`, `discard_energy`, `choose_count`.
- **Game ends** (`end_reason`): `all prizes taken`, `no Pokémon left` and `deck out` have a winner. `turn limit` (`max_turns=200`) and a simultaneous win are draws.

**The observation hides what a player can't see,** and adds what a careful player knows (`ptcg_rl/engine/observe.py`; the fields are explained in [heuristic.md](heuristic.md), section 1):
- `me.hand` is the full hand. `opponent.known_hand` holds the cards they were seen to put in their hand.
- `unseen_cards` on each side counts the cards the viewer can't locate, as `{name: count}`. It is never a list, which would leak the deck order.
- `me.prize_cards` is known once the deck has been searched.
- The flags of each side's last turn: `energy_attached`, `supporter_played`, `stadium_played`, `retreated`, `powers_locked`.
- Per Pokémon: damage, energies, stack, condition, `protected`, `turn_played`, `turn_evolved`.
- `observation["decision"]` is the pending question, without the engine-internal option payload.

**Cards.** `data/decks/absolutions.json` is the 60-card list: 26 distinct cards, the same for both players. `data/cards.json` has the card text, and `card_db()` gives the definitions: HP, type, Weakness, attacks with costs, and Poké-Power or Poké-Body. Card names identify the cards.

**Reproducibility.**
- A game depends only on its seed and the answers.
- `game.history` lists the answers. `Game.clone()` replays seed and history.
- `clone()` knows the true deck order, so it can't serve as a search model from a player's point of view. A search would need to rebuild a game with the hidden cards sampled from `unseen_cards`. That isn't implemented ([heuristic.md](heuristic.md), section 5).

**Trust and speed.**
- The rules are covered by unit tests per card (`tests/`), a fuzzer that checks invariants before every decision (`scripts/fuzz.py`), and the rulings with their sources ([rulings.md](rulings.md)).
- Throughput with random answers and an observation at every decision is about 250 games per second per core (`scripts/bench.py --mode training`). PLAN.md set a Rust port as the fallback if collection ever falls below about 200 games per second per core.

## 2. Opponents and benchmarks

**Agents** implement `ptcg_rl/agents/base.py`: `start_game(player, seed)`, then `choose(observation) -> index`. A trained policy wrapped as an `Agent` plugs into everything below. It can also be played in the browser (`scripts/play.py --agent <name>` once it's registered in `AGENTS`). Games played against the heuristic in the browser were the main source of improvements.

| Agent spec | What it is | Cost (CPU, on a busy machine) |
|---|---|---|
| `random` | Uniform over the options | Negligible |
| `greedy` | The heuristic, current default (`plan_depth=1`) | About 3 s per game for one side |
| `greedy:plan_depth=0` | The heuristic without the turn plan, a little weaker | About 0.6 s per game for one side |
| `greedy_v2`, `greedy_v1` | Frozen earlier heuristics, the reference opponents | Similar to greedy |

- **Where the heuristic stands:** about 86 % against random, 91 % against `greedy_v1`, and 55 % against `greedy_v2`.
- **The target** "beat the heuristic over 60 %" presumably means the current `greedy` at its default.
- **Settings** are passed as `greedy:name=value,...`. They are listed with their defaults in `ptcg_rl/heuristic/settings.py`, and an unknown name is rejected. This gives cheap variations of the opponent, for example a weaker opponent early in training, or a pool of opponents.

**Matches.** `ptcg_rl/arena.py`:
- `play_match([a, b], games, workers, first_seed)` plays the games in parallel and swaps seats every other game. `summarize` prints win rate with its 95 % margin, prizes, turns and deck outs.
- The margin is about ±2.2 points at 2000 games and ±3.1 at 1000, near 50 %.
- `scripts/sweep_mirror.py` compares variants against a fixed opponent on the same seeds. Its protocol is described in [heuristic.md](heuristic.md) ("A second reference opponent").

## 3. The heuristic as a teacher and a source of features

The heuristic was built in layers that only read the observation, so that each one carries over to learning ([heuristic.md](heuristic.md), "Why this shape").

| Piece | Where | What it gives |
|---|---|---|
| `evaluate(observation)` | `ptcg_rl/heuristic/evaluation.py` | `Evaluation(phi, components, values)` |
| `features(observation)` | `ptcg_rl/heuristic/evaluation.py` | Φ, its components, the raw values behind them, and attack facts per side |
| `GreedyAgent.option_scores(observation)` | `ptcg_rl/agents/greedy.py` | One score per option |
| `position_from_observation` | `ptcg_rl/heuristic/position.py` | A light model of the position, cheap to copy, with `content_key()` for caching |
| forward model, planner, reply | `ptcg_rl/heuristic/forward.py`, `planner.py`, `reply.py` | Apply an option, plan the rest of the turn, simulate the opponent's next attack |

### Φ

- **Properties:**
  - Φ is antisymmetric: my Φ is minus the opponent's.
  - A finished game is ±100 (`PHI_GAME_OVER`).
  - An ongoing position is typically within a few units of 0.
  - One evaluation costs about 0.3 ms.
- **Uses foreseen in heuristic.md:** reward shaping γ·Φ(s′) − Φ(s), and pre-training a value head.
- **How well it predicts the winner.** The fit in [heuristic.md](heuristic.md) ("Fitted weights") was made at the start of each turn of greedy self-play. Rescaled, Φ predicts the winner with log-loss 0.644 and 66 % accuracy. Weights fitted for prediction played worse. The hand component predicts winning, but pursuing a big hand means compulsive drawing and deck outs. Φ is a decent but noisy value estimate.

### Option scores

`option_scores` was written to be reused for behaviour cloning. The scale is not uniform across decision kinds:
- **Decisions the forward model handles** (main actions, targets, searches, powers) score the best end-of-turn Φ, plus 10⁻⁶ × Φ right after the option.
- **Hand-written rules shift some scores.**
  - "Attach before ending the turn" puts the turn-ending options exactly 1 below the best attachment.
  - Holding Absol ex and Jolteon ★ in hand pushes their bench option below ending the turn.
  - A free-retreat promote gets +100.
- **Setup decisions** use rule scores, not Φ.
- **`choose_count`** scores −|n − target|.
- **Decisions the model doesn't know** score "unchanged position". They are counted in `agent.unhandled`.

A softmax over these scores needs a temperature per decision kind, or a rank-based target.

### Self-play data

`scripts/fit_weights.py` already plays greedy games and records the components of Φ at the start of each turn with the final outcome. It is a working example of collecting labelled positions.

## 4. Traps found so far

- **Python hash randomization.** The heuristic iterates over sets of card names in a few places, and string hashing differs per process. So two processes can break ties differently, and the same seed can give a different game. Fix `PYTHONHASHSEED` when exact replays matter. Worker processes in a pool each get their own hash seed.
- **Deck outs.** Drawing always looks good to a value function that counts cards in hand. The heuristic's first version lost all its games to deck outs ([heuristic.md](heuristic.md), "Greedy agent"). Expect a learned policy to meet the same temptation.
- **Same seeds for every variant.** A comparison on different seeds needs several times more games for the same margin.
- **Cost of the heuristic as an opponent.** A game takes the engine a few milliseconds and greedy a few seconds, so collection against greedy is bound by the opponent, not by the engine. Without the plan, greedy is about 5 times faster than with it and only a little weaker.
- **The forward model is approximate.** `attacks.py` ignores effects beyond damage (paralysis, discarded energy, the power lock). It can't stand in for the engine as a simulator.

## 5. Friction points you may hit

The architecture review of 05/12/2026 flagged these for the moment they are needed. Two are now resolved (section 6).

- **Greedy identifies decisions by their prompt text** and parses some labels. *Resolved for learners:* the decision view now has structured fields (section 6). Greedy still reads prompts, which are unchanged.
- **The translation from a decision to its outcomes** (`_outcomes`, `_main_action`, `_target`, `_power`, `_choose_card` in `greedy.py`) lives in the agent. It could move into `ptcg_rl/heuristic/`, if a learner needs the heuristic's outcomes without its policy.
- **`arena.play_game` has no per-decision hook.** *Resolved:* `play_game(..., on_decision=hook)` calls `hook(game, decision, observation, choice)` before each answer is applied, and `fit_weights.py` uses it.
- **Deck-specific data** is spread over several heuristic modules (card values, powers, search Trainers), and a few rule constants are spread over the engine and the heuristic. This matters for other decks and other years' rules, not for this phase.

## 6. Phase 5 so far: the environment, the encoder and the network

**Structured decisions.** `Decision` has two new fields, copied into `observe`'s decision view:
- `source`: the card effect asking (a Trainer, an attack, a Poké-Power). It is None for the game's own questions: main action, setup, promotion, mulligan draws, paying a retreat cost.
- `subject`: the Pokémon the question is about, `(owner, position)`, when the options don't say it. Examples: the Pokémon Cursed Eyes takes counters from, and the one losing an Energy card. Before this field, Cursed Eyes' second question was unanswerable from the observation alone (greedy remembers the first answer itself).

Options gained `attack` (the attack's name; `card` is the card it's printed on), `count` (for `count` options), and `zone` (`deck` or `discard`, for Holon Transceiver). Prompts and labels are unchanged: greedy plays the same games (histories compared on 8 seeds with `PYTHONHASHSEED=0`).

**`ptcg_rl/rl/`** (the `rl` dependency group: numpy, torch; installed by default with `uv sync`):

| Module | What it does |
|---|---|
| `vocab.py` | Indices of cards, attacks, effect sources, decision and option kinds, zones. The card vocabularies are in `data/vocab.json` and only grow at the end (section 11). Unknown names raise. |
| `encode.py` | `encode(observation) -> Encoded`: one token per Pokémon in play, 11 zone tokens (card counts of hand, discard, unseen, known prizes, Supporter zone and limbo, per side), global numbers, the decision, and the options with a pointer to their target's token. `collate` pads a batch. About 26 µs per observation. |
| `network.py` | `PolicyValueNet`: a transformer over [summary, zones, Pokémon], then an MLP scores each option against the summary (illegal ones get -inf), and a value head in [-1, 1]. Default 128 wide, 3 layers, 0.7M parameters. |
| `env.py` | `GameBatch`: many games at once. Each seat is a `Learner` (answered in batch by a network) or an agent spec (answered inside). It records the learners' steps and returns finished games as `Episode`s with `outcome(player)`. |
| `policy.py` | `act` / `act_on_requests` (sample or argmax, with log-probability and value), and `PolicyAgent`. It is also registered as `policy:checkpoint=path[,sample=1][,temperature=…]`, so a checkpoint plays in `simulate.py`, the arena and `play.py`. |

**Why one token per zone and not per card.** A token per card in hand, discard and unseen cards gave up to 90 tokens per position. The first version (2M parameters) took 160 ms per batch of 256 on the CPU. Zone tokens bring that down to about 25 tokens, and 0.7M parameters take 21 ms (8 ms on MPS).

**Throughput** (`scripts/bench_rl.py`, untrained network, self-play, one process on the M5):
- CPU, 128 games at once: about 6,700 learner decisions per second (38 games per second), with the network about half the time.
- MPS is slower at this size: 3,900 decisions per second at 128 games, 5,800 at 256. Transfers and per-call overhead outweigh the compute.
- This measurement led to the original CPU inference design. Section 13 describes the current CUDA default.
- 10⁸ decisions is about 4 hours of one process, before the update and with no greedy opponents (greedy costs seconds per game).

**Next:** the PPO trainer (section 8), then the warm start from greedy (section 9).

The tutorial [ppo.html](ppo.html) explains PPO from scratch, with the implementation plan for this repository and a comparison with Deep Monte Carlo and AlphaZero.

**Training machine.** Two are available: Ubuntu with an RTX 3070 and an Intel Core i7, and Windows with an RTX 3060 and a Ryzen 7 6000. Ubuntu is the choice (section 8): on Linux, the PyTorch wheels on PyPI already include CUDA, so `uv sync` installs a GPU build with no change to `pyproject.toml`. The 3070 is also the faster card. The code still runs on Windows: workers are started with "spawn" everywhere, and the scripts have their `if __name__ == "__main__":` guard.

## 7. Follow-ups, once training gives good results

Ideas first noted on 05/12/2026.

- **Trick finder.** Play a few thousand self-play games and log the decisions where the agent's top option differs from greedy's and the agent's value is clearly higher afterwards. Group them by card and decision kind, with replays to open in the browser.
- **The agent judges your moves in the browser.** After each of your decisions, show the probability the agent gave your option and the option it preferred. Flag the moves where it disagrees strongly: your option was below a few percent and its favourite was well above. Show its value before and after.
- **Show the opponent's moves in the browser.** When the opponent acts, show the card used for about 2 seconds with what it did. For moves between two Pokémon, show both with an arrow. For Cursed Eyes, that means where the counters came from, where they went, and how much damage moved. The same applies to an attack's damage on each target, Energy attachments, evolutions and retreats. This needs structured events from the engine (who, what, from, to, how much), not the text of the log.
- **Duplicate evaluation.** Play each seed twice with the seats swapped, so both agents get the same starting hands and prizes. Today `play_match` swaps seats on consecutive seeds, so the deals differ, and luck widens the margins.
- **A value that sees hidden cards (asymmetric critic).** The value is only used in training, so it may read both decks, the prizes and the opponent's hand. It then judges decisions with less luck in the lesson. Worth trying if training is slow because of noise.
- **Computed features for options and Pokémon**: done, section 13.
- **Printed-card features** are optional. See section 14 for the inputs and comparison.

## 8. The PPO trainer and how long training should take

**What it is.** `scripts/train_ppo.py` runs the loop of [ppo.html](ppo.html), section 8:
- `rollout.py` computes GAE per player trajectory and stores the steps padded, in int16 and float16.
- `ppo.py` runs the update: clipped loss over the legal options, value loss, entropy bonus, and an early stop when the KL from the playing policy passes 0.05.
- `workers.py` collects in worker processes and draws an opponent per game from an `OpponentMix` (self-play, a past snapshot, or an agent spec). It also plays evaluation games.
- `train.py` runs the loop and writes `metrics.jsonl`, `evaluations.jsonl`, TensorBoard curves (`board.py`; `uv run tensorboard --logdir runs`) and checkpoints. A checkpoint is also an agent: `policy:checkpoint=runs/<name>/latest.pt`.

**Choices worth knowing.**
- **Games in flight.** Workers keep their games running across updates, so no game is cut short. Each step keeps the log-probability of the policy that played it. The cost is staleness: with `workers × games_in_flight` games in flight, a game spans about `workers × games_in_flight × 90 / decisions_per_iteration` updates. The defaults (8 × 64 games, 65,536 decisions) give about 0.7. The log prints it as "lag".
- **Greedy is expensive as a training opponent.** On the M5 with 8 workers, pure self-play collects about 22,000 decisions per second. With greedy (`plan_depth=0`) in 5 % of the games it drops to 12,600, and at 15 % to 6,100. The default is 5 %. Evaluation tracks progress against greedy anyway.
- **Evaluation** plays its most likely option, as against a human, on fixed seeds from `eval_seed`. The default is 400 games against `greedy:plan_depth=0` every 50 iterations (checkpoints every 20). A full-strength `greedy` costs about 3 s per game for its side, so evaluate against it rarely (`--eval-opponent greedy`).

**Running it on the Ubuntu machine.** The step-by-step guide, from installing the driver to playing against the result, is [training-on-ubuntu.md](training-on-ubuntu.md).

**A rough estimate of training time.** These are guesses built from measurements on the M5 and published hardware ratios, not measurements on the Ubuntu machine. The smoke run of the guide (step 6) prints the real `collect` and `update` seconds per iteration.

| | M5 (measured) | Ubuntu: i7 + RTX 3070 (estimated) |
|---|---|---|
| Collection, 8 workers, 5 % greedy | 12,600 decisions/s | 8,000 to 15,000 decisions/s, depending on the i7's generation |
| Update (fwd + backward), per sample | 8,000 samples/s on MPS | 40,000 to 80,000 samples/s |
| One iteration: 65,536 decisions, 4 epochs | 5 s + 33 s | 4 to 8 s + 3 to 7 s |
| Training throughput | about 1,700 decisions/s | 4,000 to 9,000 decisions/s, i.e. 15 to 30 million decisions or 100,000 to 200,000 games per hour |

How many decisions it needs is the real unknown. Guesses, to check against the evaluations:
- **Within the first hour:** it stops losing to deck outs and beats random easily.
- **About 10⁸ decisions, 3 to 7 hours:** a reasonable point to compare with `greedy:plan_depth=0`.
- **10⁹ decisions, 1.5 to 3 days:** the order of magnitude PLAN.md expected for beating the heuristic. It isn't guaranteed. If progress against greedy stalls, the next levers are a better warm start (section 9) and a larger network.

**First learning check, on the M5 (05/12/2026).** Settings: 40 iterations of 16,384 decisions, 6 workers × 96 games, the update on MPS. Opponents: 70 % self-play, 10 % snapshots, 20 % random. It took 8 minutes for 690,000 decisions.
- **The mechanics work.** The value went from useless to predictive: explained variance 0.07 at iteration 5, 0.80 at iteration 30. Entropy fell slowly (1.52 → 1.24). KL stayed around 0.007 and the clip fraction around 0.1, both healthy. In training games, its win rate against random rose from about 50 % to nearly 100 %.
- **It found a shortcut.** 90 to 99 % of its games still end in a deck out. Playing its most likely option, it beats random 78 to 98 %, and greedy (`plan_depth=0`) 0 times out of 120 at every evaluation. It learned to win the race to the last card, not to take prizes. That was to be expected: games between near-random players never end on prizes, so the reward never shows what attacking is worth.
- **Staleness.** 96 games per worker for 16,384 decisions per iteration gave a lag of about 2.6 updates. That's why the default is now 64 games per worker for 65,536 decisions.
- **Consequence for long runs.** Start from the warm start (section 9), so that games end on prizes from the first iteration. More greedy in the mix, or a temporary bonus per prize taken (PLAN.md, phase 5), are the other levers. A long run from scratch would probably need a lot of games before it discovers attacking on its own.

Two speed-ups are not implemented yet. Collecting the next batch while the GPU updates would make iterations up to twice as fast. A larger model would also use the GPU better.

## 9. The warm start: cloning greedy, then an anchored PPO

**Why.** The first learning check (section 8) started from random weights and found the deck-out shortcut: near-random players never take six prizes, so the reward never showed what attacking is worth. Starting from a network that plays like greedy makes games end on prizes from the first iteration. The tutorial explains it with a diagram: [ppo.html](ppo.html), section 9, "The head start, in practice".

**What it is** (`ptcg_rl/rl/clone.py`, `scripts/clone.py`):
- `record`: the teacher plays itself, and every decision is kept with the teacher's answer and that player's result, discounted by γ per later decision as PPO's targets are. Shards of 100 games go to `runs/<data>/shard_XXXXX.npz`. A stopped recording keeps its shards and continues. Teacher seeds start at 2 × 10¹⁵, away from training and evaluation seeds.
- `fit`: cross-entropy on the teacher's answer, plus the value loss, with Adam and a cosine learning rate. One game in 20 is held out to measure agreement on games the network never saw. It ends with evaluation games against `greedy:plan_depth=0`.
- `scripts/train_ppo.py --init runs/clone/latest.pt`: PPO starts from the clone (its network sizes replace `--width` and `--layers`) and adds `anchor_weight × KL(clone ‖ current)` to the loss. The weight starts at 0.5 (`--anchor`) and falls linearly to 0 over 200 iterations (`--anchor-iterations`). After that the anchor's forward pass is skipped. `--resume` finds the anchor in the checkpoint.

### Planning depth for the teacher

**Experiment to run before scaling up.** Compare `greedy:plan_depth=1` (current default) with `greedy:plan_depth=2` as teachers. Include depth 0 as a speed control. Depth 2 can plan a Basic followed by Rare Candy after a search. Test whether the extra actions improve the resulting clone enough to justify the recording cost.

The planner runs during `record`. The policy target is the chosen action index. The clone learns by cross-entropy and has no planner at inference. The evaluation opponent in `fit` is a separate choice. In particular, a depth-0 opponent does not set the teacher depth.

For a reproducible pilot, record the same seeds in separate directories. The 100 games below are an example for checking the workflow. Choose the comparison sample size from the desired precision.

```bash
for depth in 0 1 2
do
  uv run python scripts/clone.py record --matchup flygon_ex:flygon_ex \
    --teacher "greedy:plan_depth=$depth" --games 100 --shard-games 10 \
    --data "runs/flygon-d$depth-games"
  uv run python scripts/clone.py fit --data "runs/flygon-d$depth-games" \
    --run "runs/flygon-d$depth-clone" --eval-opponent greedy:plan_depth=1
done
```

- Keep the deck pairing, model initialization, optimization budget and evaluation seeds fixed. Repeat on the Absolutions mirror and cross-deck matchups. Log decisions per second, training steps and total compute. A fixed number of games can yield different numbers of decisions.
- Compare teachers on the same held-out observations to separate changes of action from changes of trajectory. Check discard and search decisions, evolution sequences and attacks enabled by a single attachment. Compare clone agreement on a shared reference set as well as against each clone's own teacher.
- Evaluate the clones against the same opponents on paired seeds with seats swapped. Report win-rate differences and uncertainty. Record the selected teacher spec with the run. Use fresh directories after changing the heuristic, even when the spec is unchanged.

**Pipeline check.** Two Flygon mirror games starting at seed 2 × 10¹⁵ produced 303 decisions at depth 2. Replaying those positions matched all 303 action labels. Depth 1 differed on 23. One CPU epoch with width 32 and one layer verified the training path. The comparative strength experiment remains open.

### Earlier cloning measurements

**Historical costs.** These figures predate exhaustive search with planned Φ. Measure throughput again before budgeting a recording.
- The teacher: full `greedy` takes about 5 s per game for both seats on the M5, `greedy:plan_depth=0` 0.9 s. A game gives about 110 decisions.
- Memory: about 2 KB per decision once padded, so 10,000 games (1.1M decisions) need about 2.5 GB when cloning.

**Check on the M5 (05/12/2026), with the faster teacher `greedy:plan_depth=0`.**

| Step | Settings | Time | Result |
|---|---|---|---|
| Record | 4,000 games, 9 workers | 12.5 min | 425,365 decisions, 808 MB on disk |
| Clone | 8 epochs of 1,024, MPS | 7 min | agreement 69.2 % on held-out games (59.8 % after one epoch); value explained variance 0.25 |
| PPO from the clone | 30 iterations of 16,384 decisions, 8 workers × 32 games, MPS | 10 min | no deck outs (0 to 2 % of games, against 90 to 99 % from random weights), games of 17 to 20 turns |

Win rate against `greedy:plan_depth=0`, playing the most likely option, on the same 400 deals:
- **From random weights (section 8):** 0 %.
- **The clone:** 39.0 % ± 4.8 %.
- **After 30 PPO iterations:** 43.0 % ± 4.9 % (42.0 % at iteration 10, 43.2 % at iteration 20). PPO kept the clone's level and may have added a few points; 30 short iterations can't tell.

What the numbers say:
- **Agreement by decision kind** (epoch 4): main actions are 60 % of decisions and the hardest, at 60 % agreement. Greedy chooses them by looking ahead to the end of the turn, which one forward pass must imitate. Powers, targets and promotions are at 75 to 86 %, setup at 97 to 98 %. No disagreement comes from duplicate options: the engine lists each distinct option once.
- **More data would help.** Held-out agreement was still rising and stayed close to training agreement (69.2 % against 72.7 %), so the network is not memorizing yet.
- **PPO stays healthy from the clone.** Entropy 0.72 to 0.77 (half of the run from random weights), KL around 0.014, clip fraction 0.14, value explained variance 0.6 to 0.7 from the first iteration. The anchor's KL rose slowly from 0.014 to 0.038 with its weight at 0.43 to 0.5.

**For the Ubuntu run.** Record with the full `greedy` (the stronger teacher, and the owner's play) on 10,000 games: about 5 s × 10,000 / 8 workers, so close to 2 hours on the i7. Then clone, then a long PPO run from it, evaluating against `greedy:plan_depth=0` and now and then against `greedy`.

**Bugs found on the way.**
- **NaN from a leftover minibatch.** The PPO update cut each epoch into minibatches of 4,096 plus a leftover. A leftover of one step normalizes its advantages with an undefined standard deviation, which gives NaN and ruins the weights. Minibatches are now of equal sizes (`np.array_split`).
- **`--resume` with snapshots on a GPU.** The checkpoint was loaded onto the GPU, so its snapshots went to the CPU workers as GPU tensors and failed. It is now loaded on the CPU; the network and the optimizer move their own state.
- **MPS out of memory after 21 iterations** (the cache of every minibatch shape reached 8 GB). The cache is now emptied after each update on MPS. CUDA's allocator reuses blocks better; watch `nvidia-smi` in the first hour anyway.

## 10. Speedups before the Ubuntu run (06/12/2026)

A profile of the loop on the M5 (CPU workers, MPS update) found collection and the update about equal on the 3070, run one after the other:
- **Collection:** greedy's thinking is 46 % of a worker's time for 5 % of the games, the network forward 33 %, encoding 10 %. Sending data between processes is negligible.
- **Update:** about 480 ms per minibatch of 4,096, 90 % of it in the encoder. Building minibatches and copying them to the GPU is about 1 %.

Changes:

| Change | Measured on the M5 | Changes training? |
|---|---|---|
| Workers fill one shared count of decisions, instead of a fixed share each (`CollectTask.shared`) | collection 8.3 s → 6.2 s per iteration (−25 %): fast workers make up for slow ones instead of waiting | Which worker plays how much depends on timing. `--reproducible` restores fixed shares |
| The anchor's probabilities are computed once per update for the whole batch, not once per minibatch | anchor overhead 35 % → 9 % of the update | No: the clone is frozen |
| fp16 autocast and a GradScaler for the update on a GPU (`PPOConfig.amp`, `--no-amp`) | 1.3 times faster on MPS (512 → 400 ms per minibatch); more expected on tensor cores, and half the activation memory | KL and gradient norm equal to 4 digits; losses stay in fp32 |
| Evaluation every 50 iterations instead of 20; checkpoints still every 20 | evaluation 10 to 25 % of wall time → 4 to 10 % | No |

**Bug fixed: workers sampled moves with torch's global generator, which each spawned process seeds at random.** So the same `--seed` never replayed the same games. Each worker now has its own generator, seeded from the run's seed and the worker's index.

Not done, measured as not worth it: `torch.compile` for worker inference (9 % faster, 11 s to compile per worker), pinned memory (about 1 ms per minibatch), more games in flight (the forward cost per decision is already flat from 16 games), bf16 on the CPU (8 times slower).

Left for later, if training is too slow:
- Overlap collection with the update: saves the shorter phase, 35 to 40 %, but games then use a network one update older.
- A cheaper greedy heuristic.
- Fewer snapshots per worker: forward batches split by opponent; 10 to 13 % of collection.
- A faster encoder: at most 9 %.

## 11. Checkpoints that survive a bigger card pool (06/12/2026)

**Before**, every vocabulary was built from the deck list, sorted by name. Adding a card broke a checkpoint in two ways: the embedding tables and two linear layers changed size (`load_state_dict` failed), and the cards after it in alphabetical order moved one index, so even equal sizes would have given each card another card's row.

**Now:**
- `data/vocab.json` lists the card names, attacks, effect sources and cards that can be attached as Energy, in a fixed order. New names only go at the end: `uv run python -m ptcg_rl.rl.vocab` appends what `data/cards.json` needs. Importing the encoder raises if a name is missing.
- The two layers whose inputs were indexed by card became tables with one row per name. `zone_counts = Linear(C + 1)` became `zone_card` (a row per card, weighted by its count) and `zone_total` (the zone's size). The attached Energy counts left `token_floats` for `energy`, a row per Energy card. A weighted sum of rows is what a linear layer on counts computes, so this is a change of storage, not of model.
- A checkpoint saves its vocabularies (`"vocab"`). `PolicyValueNet.from_checkpoint` moves each row to its name in the current vocabularies (`adapt_state`); names it didn't know start from fresh rows. About 22,700 of the 711,000 parameters depend on the card pool; the transformer and the heads don't.
- Older checkpoints (no `"vocab"`) load as before: their vocabularies were the first names of the current ones, and `_upgrade_layers` turns the two old linear layers into the new tables. Teacher-game shards recorded with fewer cards get zero counts for the new ones (`encode.upgrade_arrays`). Shards from before the computed features (section 12) can't be completed and must be recorded again.
- Resuming a run whose checkpoint is older or has other vocabularies converts the weights and the snapshots, and restarts Adam's moments: they are stored by parameter order and shape, which changed.

**Checked:** on 1,156 observations from 6 random games, the converted `runs/clone0`, `runs/warm-check` and `runs/mac-check` checkpoints give the same logits and values as before the change (largest difference 1e-5, same choices). On 3 shards of the old teacher games, the converted clone agrees with greedy 72.2 % of the time, as in its last training epoch (72.7 %).

**What carries over when cards are added.** The weights load, and new cards start from fresh rows. The network has to learn the new cards from games, though: it knows a card by its row, not by what is printed on it. It has also only played the mirror match. Its general game sense (prizes, tempo, Energy on the board) should help; a new clone with greedy on the new card pool will still be needed. The printed-card features of section 7 would let a new card start from a meaningful vector.

## 12. Shared models (09/12/2026)

Trained networks are shared through the Hugging Face Hub, and `data/models.json` lists them with the matchups each one plays (`deck` against `against`); the guide is [publishing-models.md](publishing-models.md). The list lives in the repository because a network only loads with the code it was trained with: `runs/clone-feat` and `runs/clone-nofeat`, trained on a branch with a `computed_features` setting, don't load on `main`. Shared files are safetensors pinned by commit and sha256, so a model from anyone can be merged without running its code. A shared model is the agent `policy:model=<id>`, and the browser offers, for the chosen matchup, the built-in agents and the models that play that side.

## 12b. The workers' network served on the GPU (13/12/2026)

**Why.** A profile of one worker in pure self-play on the M5 split its time like this: the network's forward pass 46 %, encoding 27 %, the engine 13 %, `observe` 8 %, collating 3 %. The engine alone takes 6 to 8 µs per decision, so porting it to Rust or C++ would gain at most a few percent while the network runs on the workers' CPUs. Moving the network off those CPUs comes first; a faster engine and encoder only matter after that.

**What it is** (`ptcg_rl/rl/workers.py`, `scripts/train_ppo.py --gpu-inference`, `scripts/bench_collect.py`):
- The main process, idle while the workers collect, holds the networks (current and snapshots) on the update's device. Each worker sends its collated batch; the main process merges the batches of every worker into one forward pass per network (`encode.merge`) and sends back the log-probabilities and values. The worker samples with its own seeded generator, as before.
- Each worker splits its games into two halves and keeps one waiting for the device while it plays the moves of the other.
- Replies go through one sending thread per worker. Sent from the main thread, a reply bigger than the pipe's buffer deadlocked with a worker sending its next request (found with 128 games per worker on macOS).
- Greedy stays on CPU. With CUDA and at least one worker, the server runs by default. Use `--no-gpu-inference` for CPU inference. On MPS, use `--device mps --gpu-inference` to enable the server.

**Measured on the M5** (8 workers, `scripts/bench_collect.py`, decisions per second over 3 iterations of 131,072):

| Network | Opponents | Each worker's CPU, 64 games | Served on MPS, 128 games | MPS server busy |
|---|---|---|---|---|
| 128 × 3 (0.71M) | self-play | 21,000 | 19,300 (14,700 with 64 games) | 83 % |
| 128 × 3 | 5 % greedy | 12,400 | 12,700 | 85 % |
| 256 × 4 | self-play | 6,600 | 7,300 | 93 % |

On the Mac it is a wash: the main process waits for MPS about 17 ms per forward pass of 500 rows (59 % of its time in the profile), so the server is the bottleneck. The 3070 should run the same pass in a few milliseconds; the number that decides is `scripts/bench_collect.py --inference cuda` on the Ubuntu machine. If the server is still busy there, the next steps are fp16 autocast for inference and overlapping the forward pass with reading the next requests.

**Staleness.** More games in flight batch the device better but make the steps older: 8 workers × 128 games for 65,536 decisions per iteration gives a lag of about 1.4 updates (0.7 with 64 games). Raise `--decisions` with `--games-in-flight`.

**Additional Absolutions mirror measurement.** Collection took about 16.5 seconds per iteration instead of 18 in the reported setup, saving 1.5 seconds or 8.3% of collection time. The end-to-end speedup remains unmeasured. The server and its sender queues live in `ptcg_rl/rl/inference.py`. Compare both modes with matching `scripts/bench_collect.py` settings. Splitting games into two batches changes the seed sequence.

## 13. Computed features: the heuristic's numbers as inputs (07/12/2026)

**Why.** From card IDs alone, the network must learn for every attacker and defender what an attack does after Weakness and Resistance, whether it Knocks Out, and how many Energy it still needs. Greedy decides from exactly these numbers. `rl/features.py` computes them with the heuristic's own functions (`heuristic/attacks.py`) and appends them to the inputs:

| Where | Numbers |
|---|---|
| Each Pokémon in play, against the other Active | Energy still needed for its cheapest attack; damage it can do now, and whether that Knocks Out; damage once powered; damage the other Active can do to it now (as if it were Active), and whether that Knocks it Out |
| Attack option | damage to the Defending Pokémon, Knock Outs, prizes they give (best target when the attack chooses one) |
| Energy attachment | how many fewer Energy the Pokémon then needs for an attack, and whether it can then attack |

They ignore what the heuristic ignores (Special Conditions that stop an attack, effects beyond damage) and never read hidden cards. They are appended at the end of `token_floats` and `option_floats`, so older checkpoints load with zero weights on them and play exactly as before. `NetConfig.computed_features=False` reads them as 0, for comparisons (`scripts/clone.py fit --no-computed-features`).

**The experiment.** 4,000 games of `greedy:plan_depth=0` recorded once (425,529 decisions, `runs/greedy0f-games`), then two clones with the same settings and seed as `runs/clone0` (8 epochs, minibatch 1,024, MPS), with and without the features. Evaluation: 405 games against `greedy:plan_depth=0` on the same deals.

| | Without (`runs/clone-nofeat`) | With (`runs/clone-feat`) |
|---|---|---|
| Held-out agreement with greedy | 70.9 % | 72.7 % |
| Held-out cross-entropy | 0.770 | 0.724 |
| Win rate against greedy | 34.6 % ± 4.6 | **44.0 % ± 4.8** |

`runs/clone0`, trained before the features on games recorded the same way, won 35.6 %: the two clones without features agree. The gain is about 9 points of win rate, roughly 2.7 standard errors, from one training seed per arm.

Held-out agreement by the option greedy chose (decisions with more than one option): the gain is where the features speak.

| Greedy chose | Decisions | With | Without |
|---|---|---|---|
| retreat | 447 | 51.2 % | 43.2 % |
| attach | 3,110 | 60.2 % | 55.6 % |
| attack | 2,412 | 79.3 % | 75.4 % |
| end turn | 945 | 77.0 % | 74.2 % |
| card, trainer, target, basic, evolve, … | 14,838 | +0.7 point on average | |

So the win rate gains more than the overall agreement: the features fix few decisions, but those decide games (which attack, which Pokémon to power, when to retreat).

**Cost.** Encoding went from 26 to 86 µs per decision, most of it in the per-Pokémon damage and threat. Recording greedy's games took 7 % longer (greedy dominates there). In PPO collection, where encoding was about 10 % of a worker's time, expect about 20 % slower collection until the features are cached: the same Pokémon pairs come back at every decision of a turn, as the heuristic's own memos exploit.

**Decision.** The features are on by default. Start PPO from a clone with features; on the Ubuntu run, re-record the teacher games (the old shards lack the features and are refused).

## 14. Printed card attributes

`card_attributes` defaults to false. With it enabled, each card gets an offset shared across its roles as a Pokémon, stack base, option, decision source, attached card or card in a zone. For a card c, the offset is `attributes(c) @ W`. For a discard pile, the extra input is the sum of those offsets weighted by each count divided by four, just like the learned card IDs. The projection starts at zero and consumes no random draws. At width 128 it adds 79 × 128 = 10,112 trainable parameters. The architecture can learn a shared direction for Pokémon counts, but learning to use it requires training.

The first 31 inputs in `rl/attributes.py` are three supertype indicators, three stage indicators, HP divided by 100, ex and δ flags, separate Power and Body flags, prizes divided by two (zero for non-Pokémon), nine Pokémon types, a count of Energy units and nine counts of units providing each type. HP and prizes follow the existing Pokémon and attack input scales. These are conventions, with no calibration against win rate.

The current pool adds 48 inputs. All costs use raw Energy counts. Damage and resistance use the same scale as HP. These scales are uncalibrated.

| Printed field | Inputs | Encoding |
|---|---:|---|
| Weakness | 9 | One flag per type. Every printed weakness in the current pool is ×2. |
| Resistance | 9 | Damage prevented per type divided by 100. Vibrava δ has 0.3 for both Lightning and Fighting. The simulator applies the reduction matching the attacker’s type. |
| Retreat | 1 | Number of Energy units |
| Trainer subtype | 3 | Supporter, Stadium, Item |
| Energy subtype | 2 | Basic or Special Energy. A Pokémon attachable as Energy has neither flag. |
| Attacks | 24 | Two attacks in printed order, each with a presence flag, base damage divided by 100, a plus flag and nine cost counts by type. Missing attacks are all zero. |

Reactive Blast gives 0.4 and a plus flag. An empty damage box gives zero even when the attack text deals damage. The number of attack slots follows the largest attack list in the card pool. New slots append columns. Existing checkpoints get zero weights on new rows, so training can learn them from the same recordings. On PPO resume the existing shape check resets Adam moments when the projection grows.

The engine supplies Energy units assuming the card is attached alone. One Rainbow Energy provides one unit with several possible types. Multi Energy may provide different types alongside other cards. Holon's Castform is a Pokémon in the discard even though it can supply two units when attached. Conditional effects and attack outcomes belong to the separate heuristic inputs. The [experiment guide](../configs/README.md) shows how to toggle the two groups independently.
