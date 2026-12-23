# ptcg-rl — Learning to play the Pokémon TCG with reinforcement learning

**English** / [Français](PLAN.fr.md)

## Goal

Train an agent to play the **Absolutions** mirror match (Tom Roos, 2007 Masters World Champion, DX–DP format). Both players use exactly the same 60-card list.

The project has five phases. Each ends with a check we must pass before moving on.

| Phase | Deliverable | Acceptance criterion |
|---|---|---|
| 1. Game engine | Full simulator for the 2007 rules and all 26 cards in the deck | All card and rule tests pass, and 100,000 random games finish without errors or illegal states |
| 2. Random agent | Agent that chooses uniformly among legal actions | Random games are reproducible for a given seed and throughput is measured in games/s |
| 3. Interface | Web interface for playing against the random agent | Play about ten games by hand without finding a rules bug |
| 4. Heuristic | A scripted bot we design together | Beats the random agent more than 95% of the time |
| 5. PPO | Agent trained through self-play | Beats the heuristic more than 60% of the time over 10,000 games |

## The deck

[Tom Roos’s list on PTCG Legends](https://www.ptcglegends.com/tournaments/2007_WORLDS/masters/Tom%20Roos-FI)

[data/cards.json](data/cards.json) contains the full card data (text, attacks, HP, Weakness and illustrations). [data/decks/absolutions.json](data/decks/absolutions.json) contains the deck list. The card data comes from the pokemontcg.io API.

**Pokémon (22)**

| Qty | Card | What makes it tricky to implement |
|---|---|---|
| 4 | Absol ex | Cursed Eyes triggers when you bench it from your hand and lets you move damage counters |
| 2 | Rayquaza ex δ | Rage Aura changes the attack cost according to the number of Prizes remaining. Attacks can damage the Bench |
| 2 | Mew ex | **Versatile lets it use the attacks of every Pokémon in play** on both sides. The most complex card in the deck |
| 3 | Jolteon ex | A power triggers on evolution from the hand. Damage depends on damage counters |
| 1 | Espeon ex | Devo Flash devolves an opposing Pokémon. Psyloop counts the opponent’s Trainer cards in play |
| 1 | Vaporeon ex | Evolutionary Swirl makes the opponent shuffle their hand back in and draw again, which affects hidden information. Fastwave ignores defensive effects |
| 4 | Eevee | Call for Family searches the deck |
| 1 | Jirachi ex | Star Light conditionally reduces the attack cost. Shield Beam blocks opposing Poké-Powers for a turn |
| 1 | Jolteon ★ | Only one Pokémon Star per deck. Agility can prevent the next attack on a coin flip |
| 1 | Lickitung δ | Straightforward |
| 1 | Holon's Castform | **Playable as a Pokémon or as Special Energy** (2 Energy of any type, returning an Energy to your hand) |
| 1 | Holon's Voltorb | Playable as a Pokémon or as Colorless Special Energy |

**Trainers (22)**

| Qty | Card | Type |
|---|---|---|
| 3 | Professor Elm's Training Method | Supporter |
| 2 | Mary's Request | Supporter |
| 2 | Holon Mentor | Supporter |
| 1 | Holon Scientist | Supporter |
| 1 | Holon Adventurer | Supporter |
| 1 | Scott | Supporter |
| 4 | Holon Transceiver | Item |
| 4 | Super Scoop Up | Item |
| 3 | Windstorm | Item |
| 1 | Giant Stump | Stadium (Bench limited to 3) |

**Energy (16)** includes 7 Lightning, 4 Psychic, 3 Darkness and 2 Multi Energy (Special).

## Rules to implement (2007 format, after Diamond & Pearl)

The [PTCG Legends rules by era](https://www.ptcglegends.com/rules-by-era) cover the 2007–2010 period.

- Each player has a 60-card deck, an opening hand of 7 cards, 6 Prize cards and space for up to 5 Pokémon on the Bench.
- At setup, each player puts down an Active Pokémon and up to 5 Basic Pokémon on the Bench. Flip a coin **after** setup. The winner must go first.
- If the opening hand has no Basic Pokémon, reveal it, shuffle it back in and draw a new hand. The opponent may draw 1 card per mulligan.
- The first player draws on their first turn and may attack, but **cannot play a Supporter, Item or Stadium**.
- A Pokémon cannot evolve on the turn it enters play or on its owner’s first turn.
- Each turn allows 1 Energy attachment, 1 Supporter, 1 Stadium and 1 retreat. There is no per-turn limit on Items or Pokémon. Attacking ends the turn.
- The opponent takes 2 Prizes for Knocking Out a Pokémon-ex. Each deck may contain at most 1 Pokémon Star.
- Apply Weakness and Resistance as printed (×2 and −30 for this deck). Neither applies to the Bench.
- Special Conditions include Asleep, Paralyzed, Confused, Burned and Poisoned. Run the checks between turns.
- A Poké-Power is activated and can be blocked by Special Conditions. A Poké-Body is passive.
- Win by taking all your Prizes, leaving the opponent with no Pokémon in play or making them unable to draw at the start of their turn.

**Rulings.** [docs/rulings.md](docs/rulings.md) records the decisions and their sources. If in doubt, consult the [EX compendium](https://compendium.pokegym.net/compendium-ex.html). We’ll settle any remaining questions together.

## Phase 1 — Game engine

**Implementation choice.** Start in pure Python for quick iteration and easy debugging. Getting the rules right takes priority over speed. Measure throughput in phase 2. If it’s below roughly 200 games/s per core when we start PPO, port the core to Rust via PyO3, keeping the same API and tests.

**Architecture as implemented** (see [README.md](README.md)). `game.py` handles game flow and primitives such as searching, drawing and dealing damage. Each expansion has a `cards/<expansion>.py` file that registers card effects by name with `registry.py`. One `random.Random(seed)` per game supplies all randomness.

**Cloning.** The game runs inside a Python generator, so `Game.clone()` reconstructs the state by replaying the seed and choice history. That’s enough for PPO. Tree search (ISMCTS) would need a directly copyable state, which would fit with the Rust port.

**The engine always asks a question.** A pending `Decision` specifies which player must choose, what kind of choice to make (main action, target, card to search for, discard…) and the full list of legal options. The agent replies with an option index. This design gives us three benefits.

- The random agent, heuristic, human player and PPO all use the same interface.
- Action masking for RL follows naturally from a fixed-size option vector with illegal options masked out.
- Card effects are readable Python generators that `yield` a Decision whenever they need a choice.

**Hidden information.** The engine knows the complete state. The function `observe(state, player)` returns only what the player can see, including their hand, cards in play, discard piles and the counts of cards in the opponent’s hand, deck and Prizes. Agents receive only this view.

**Tests**

- One test per card using hand-built positions. For example, when Eevee evolves into Jolteon ex and the opponent has 3 Pokémon, each gets 1 damage counter.
- Rule tests for the first turn, mulligans, simultaneous Knock Outs and an empty deck.
- A fuzz test of 100,000 random games with invariant checks after each action (always 60 cards per player, HP ≥ 0, at most 5 on the Bench or 3 with Giant Stump…).
- A full human-readable game log to review what happened.

## Phase 2 — Random agent

- `RandomAgent` chooses uniformly among the pending Decision’s options.
- `simulate.py` runs N games with a fixed seed and reports the first player’s win rate, mean game length in turns and decisions, and the breakdown of win conditions.
- A throughput benchmark in games/s and decisions/s determines whether to port the engine to Rust.

## Phase 3 — Interface for playing against the agent

- A FastAPI backend hosts the game and exposes the observed state and pending Decision.
- A simple web frontend (HTML and JS, initially without a framework) uses artwork from `images.pokemontcg.io` to show the board, hand, Bench, Prizes, discards and damage and Energy counters.
- The Decision’s options appear as buttons or clickable cards. The random agent plays the other side.
- A visible game log and an “export state” button let us turn a bug into a unit test.
- A debugging mode reveals both hands.

## Phase 4 — Designing the heuristic together

See [docs/heuristic.md](docs/heuristic.md) for the full design.

- Three layers use only `observe()` so PPO can reuse them. They provide features, a position evaluation Φ for reward shaping and value head pretraining, and an option score for behavior cloning and later KL anchoring.
- Φ is a weighted sum of log(self / opponent) over three components. These are Prizes including progress (damage counts as a fraction of a Prize), hand and board threats (an attack schedule for the next few turns given available Energy). Fit the weights by logistic regression on the winner.
- The turn planner evaluates candidate attacks (including lines through Prof. Elm and Holon Mentor, with or without Poké-Powers) and defensive lines involving sacrifice or escape (Giant Stump, Super Scoop Up) after the opponent’s expected reply. Recompute the plan after each random event.

The heuristic serves as an evaluation benchmark, a fixed opponent and a teacher for the PPO warm start.

## Phase 5 — Self-play PPO

- **Observation.** Encode each visible card as a vector containing its identity, zone, damage, attached Energy and conditions. Add global scalars for Prizes, hand and deck sizes, turn number and flags such as “Supporter already played”. Use a small Transformer encoder with 1 to 5 million parameters.
- **Actions.** Choose a masked option index in the pending Decision. The network encodes and scores each option by action type, card and target, avoiding a huge fixed action space.
- **Reward.** Give +1 for a win and −1 for a loss. We may start with a small bonus per Prize taken and remove it later.
- **Self-play.** Play against a pool of past versions and the heuristic to avoid cycles.
- **Evaluation.** Measure win rates against the random and heuristic agents, Elo between checkpoints and exploitability using a best-response agent trained against the frozen agent.
- **Hardware.** Use 1 GPU and 16 to 64 CPU cores for simulation. A rough estimate is 10⁸ decisions, about a million games, in 1 to 3 days if the engine is fast. Refine this with the phase 2 benchmark.

## Progress

- **Phase 1 complete (28 November 2026).** All 26 cards and the 2007 rules are implemented with 46 tests. We ran 100,000 random games without errors or invariant violations. With invariants checked at every decision, we measured about 245 games/s per core (44,000 decisions/s), or about 2,000 games/s on 8 cores. `scripts/bench.py` measures single-process throughput in fuzz mode and training mode (`observe` at each decision, no invariant checks). [docs/rulings.md](docs/rulings.md) records all rulings.
- **Phase 2 complete (28 November 2026).** We added the `Agent` interface (receives only the output of `observe`), `RandomAgent`, `ptcg_rl/arena.py` (parallel, seeded games where agents A and B alternate seats) and `scripts/simulate.py`.
  - Over 10,000 random vs. random games, A won 50.2% ± 1.0%. The average game lasted 56 turns (179 decisions).
  - The first player won only 47.7% of games. They drew first and 98.6% of games ended by deck-out.
  - Each player took only 0.3 Prizes on average. The random agent rarely attacks, and “End turn” is one of many options.
  - With `observe` at every decision, throughput was about 540 games/s on one core and 2,500 games/s on 8. This is enough to start PPO in Python. We’ll reconsider Rust if collection becomes the bottleneck.
- **Phase 3 complete (29 November 2026).** Run `uv run python scripts/play.py`, then open http://127.0.0.1:8000.
  - We chose the standard library HTTP server over FastAPI because there’s a single local player and it requires no extra dependencies. `ptcg_rl/web/session.py` manages the game, plays the agent up to the next human decision, saves an undo point at each human decision and exports the game.
  - The board shows card artwork, damage, Energy, Special Conditions (rotated cards) and Prizes. Players can inspect the deck and discard pile. They can choose a button (shortcuts 1 to 9) or click a card in hand and then its target.
  - The log shows each player’s choices and highlights new entries. “Show hidden cards” reveals both hands, decks and Prizes.
  - Export produces a JSON game file (reloadable with Load) and a test skeleton that replays the position.
- **Phase 4 in progress.** Design recorded in [docs/heuristic.md](docs/heuristic.md) on 29 November 2026.
  - Step 1 complete. `observe()` exposes what a skilled player knows. It tracks flags from the opponent’s last turn (Energy, Supporter, Stadium, retreat), cards seen entering the opponent’s hand (searches and cards returned from play) and cards of unknown location on each side (`unseen_cards`, stored as `{name: count}` to avoid leaking deck order through a list). After searching my deck, I also know my Prize cards (`prize_cards`).
  - The extra cost is about 3 µs per `observe` call, reducing throughput from roughly 540 to 410 games/s in training mode with the random agent. That cost is negligible compared with encoding for the network.
  - Step 2 complete. `ptcg_rl/heuristic/` computes Φ and features from an observation in 0.3 ms.
    - All three components are in place, covering Prize progress, hand and attack schedule.
    - The attack schedule behaves as intended. A second ready attacker adds nothing when Energy is plentiful and matters when it’s scarce.
    - Random games end by deck-out, so they can’t validate Φ. It even predicts the loser in these games. We’ll calibrate it on games played by the heuristic.
  - Step 3 complete. `GreedyAgent` (`--agent greedy`) uses a forward model (`ptcg_rl/heuristic/forward.py`) to play the option that maximizes Φ. It beats the random agent 78.0% ± 4.1% of the time (400 games) and takes 4.4 Prizes per game.
    - Every loss was a deck-out.
    - Two issues explain the losses. It draws compulsively because every card increases the hand value, and it keeps retreating and discarding Energy. See docs/heuristic.md.
  - Fixes documented in docs/heuristic.md
    - Redundant Basics in hand are worth 1.
    - The Energy attached this turn must be of the right type.
    - The hand weight is lower.
    - Remaining Energy that wasn’t discarded contributes to the board value.
    - With `attack_value=marginal`, an attack is worth the extra progress it makes.
  - With hand weight 0.1, marginal attack value and 8 points per Energy, greedy beats the random agent 98.0% ± 1.6% of the time (6 deck-out losses in 300 games, down from 70 initially). Random play no longer distinguishes the settings.
  - We swept parameters in mirror matches against a frozen copy (`greedy_v1`, `ptcg_rl/heuristic_v1/`). No setting differed from the control by more than the margin of error. Further gains need better decisions.
  - Changes against `greedy_v1` took the win rate from 52.8% to 86.5% ± 3.3% (400 games each, details in docs/heuristic.md).
    - Compare options at the end of the turn, since attacking ends the turn.
    - Award 8 points per attached Energy.
    - Promote a Pokémon with free retreat after a Knock Out.
    - Account for the risk of losing the last Pokémon in play.
    - Plan the turn with `ptcg_rl/heuristic/planner.py` (default depth 1, 4.4 s per game up from 0.7 s).
  - We rejected weights fitted by logistic regression (`scripts/fit_weights.py`), which scored 77.7% vs. 82.1%. A large hand predicts wins, but actively seeking one leads to compulsive drawing.
  - Modeling the opponent’s reply (`reply=1`) scored 84.4% vs. 82.1% at depth 0. It remains optional.
  - The project owner’s observations after a game on 29 November led to three changes.
    - Darkness Energy is a Special Energy. For a Darkness attacker it adds 10 damage to the Active. We corrected the data, engine and model.
    - Play Giant Stump only if it strictly improves the end-of-turn value.
    - Award 4 points per Pokémon in play that can still evolve. Greedy stopped keeping Eevee in hand and scored 86.9% vs. 83.2%.
  - With the evolution bonus, the default agent (depth 1) wins 91.7% against `greedy_v1` (1,000 games). Modeling the reply still helps at depth 0 (88.5% vs. 86.9%) but no longer at depth 1 (91.2%), so it remains optional.
  - The owner’s observations after a second game on 30 November against `greedy_v1` led to two more tests.
    - Switch cost charges a Benched attacker for the Energy still needed to retreat the Active while it remains in front. This scored 90.3% vs. 86.9% at depth 0.
    - Keep Absol ex in hand at setup (owner’s rule, no measurable effect). We rejected a reserve value for Cursed Eyes (87.5%).
  - We froze the 30 November default as `greedy_v2`. At 90% against `greedy_v1`, most remaining games depend on the draw. We’ll measure further changes against `greedy_v2` and keep `greedy_v1` as a control.
  - The owner’s rule to attach Energy every turn allows one exception. If the only Energy in hand could ready either of two attackers, it can wait. Against `greedy_v2`, the result was 53.2% vs. 48.8% without planning, and 50.8% vs. 50.0% with both sides planning (within the margin). Against `greedy_v1` without planning, the result was unchanged at 90.5%. We kept the owner’s rule.
  - Playing a Supporter every turn (owner’s rule, using Holon Transceiver to fetch one) had no measurable effect. The results were 54.2% vs. 53.2% without planning and 49.7% vs. 50.8% with planning, with 10 deck-outs in 2,000 games. The option `always_supporter=1` is off by default.
  - The owner’s observations about Super Scoop Up and Cursed Eyes suggested counting damage only when it saves an attack before a Knock Out. This was much worse (40.1% without planning and 33.0% with it). We rejected the change and left `progress=attacks` off by default.
  - The owner’s rule to hold Absol ex and Jolteon ★ until their Poké-Power is useful makes exceptions if they will attack, receive this turn’s Energy or the Active is alone. Wasted uses fell by half. Results were 52.5% vs. 53.2% without planning and 52.0% vs. 50.8% with it (within the margin). The default enables `hold_powers`.
  - For Holon Mentor, evaluating the discard after the search (`mentor_discard=after_search`) had no measurable effect (53.3% without planning and 50.5% with it). We left it off by default. Jolteon ex is worth 5 in hand even alongside Eevee, so the real fix lies in the hand value.
  - Vaporeon ex usually waits to leave Eevee available for a future Jolteon ex. The agent does use Swirl. We rejected both a higher hand weight (`hand=0.2/0.3` scored 46.9% / 45.9%) and a separate opponent hand weight (`opponent_hand=0.3` scored 52.6% without planning and 48.2% with it). The weight stays at 0.1.
  - Applying the attacks-saved test only to Poké-Powers (Cursed Eyes, Yellow Ray, and Super Scoop Up through planning) scored 53.8% without planning and 54.8% with it. We enabled `power_progress=attacks` by default.
  - Combining a bonus for an Evolution in hand alongside Eevee (+6, `evolution_pair`) with evaluating Mentor’s discard after the search reduced cases like discarding Jolteon ex to fetch Eevee from 48 to 12 in 400 games. The combination scored 53.9% without planning and 55.0% with it. Both settings are now on by default.
  - Benched Absol ex as targets cost 0.19 Prizes per game. No change needed.
  - The assumption that the opponent has no Supporter no longer applies to the 4 cards drawn from Swirl. This fix is on by default. Rule 4 (`swirl_rule=1`) didn’t help (52.1% / 51.4%) and stays off.
  - Together, the new defaults scored 55.2% without planning (control 52.5%), 55.5% with it (control 52.0%) and 91.2% against greedy_v1 (previously 90.5%). The gains add up.
  - We set aside a report that Lickitung δ won’t attack without an opposing threat because we lacked a position to reproduce it.
  - We deemed the heuristic good enough for now (5 December 2026).
- **Before phase 5 (5 December 2026).**
  - The greedy agents (including greedy_v2) are about 2.5 times faster with identical decisions, thanks to memoizing pure functions, copying via constructors and using a transposition table for end-of-turn values. Replaying fixed-seed games with `PYTHONHASHSEED=0` produced identical histories.
  - The heuristic iterates over sets of card names. Python’s string hashes vary between processes, so ties can break differently. Set `PYTHONHASHSEED` to replay a game exactly.
  - A refactor preserved behavior while gathering settings and defaults in `ptcg_rl/heuristic/settings.py` (unknown settings are rejected) and factoring out the Bench limit and small repeated rules.
  - We added a walkthrough in `docs/index.html` for GitHub Pages and an RL phase memo in `docs/rl-memo.md`.
- **Phase 5 in progress (5 December 2026).** See [docs/rl-memo.md](docs/rl-memo.md), section 6.
  - Step 1 complete. The environment, encoder and network live in `ptcg_rl/rl/`.
    - Each question from a card effect carries its `source` and, when needed, its `subject` (the Pokémon concerned). Attack options carry the attack name. Greedy plays the same games.
    - `arena.play_game` accepts a hook for each decision.
    - The encoder uses one token per Pokémon in play and one per zone (card counts), taking about 26 µs per observation. Using one token per card produced about 90 tokens and made the network 7 times slower.
    - A Transformer with 0.7 million parameters scores each legal option and has a value head.
    - `GameBatch` plays hundreds of games at a time against the current policy, a snapshot or an agent, and records trajectories.
    - Single-process self-play reaches about 6,700 decisions/s on CPU. MPS is slower at this size, so collection will run on CPU.
    - A trained network can play anywhere an agent is named via `policy:checkpoint=…`.
  - The [PPO tutorial](docs/ppo.html) compares PPO, Deep Monte Carlo and AlphaZero.
  - We chose Ubuntu (RTX 3070, Core i7) over Windows (RTX 3060, Ryzen 7) for training because PyTorch from PyPI on Linux already includes CUDA and the 3070 is faster. Collect on CPU and update on GPU.
  - Step 2 complete. The PPO trainer spans `ptcg_rl/rl/rollout.py`, `ppo.py`, `workers.py`, `train.py` and `scripts/train_ppo.py`.
    - It computes GAE per player trajectory, a clipped PPO loss over legal options, a value loss and an entropy bonus. It stops early if KL exceeds 0.05.
    - Collection uses worker processes with “spawn” on every platform. Each worker keeps games in progress across iterations. Each step stores its log probability under the policy that played it. The trainer reports the mean lag across steps.
    - Opponents are drawn per game from the current policy, a past snapshot or an agent. Greedy is expensive. Using it in 15% of games makes collection 3.6 times slower. The default is 5%.
    - Regular evaluations use fixed seeds and the most probable move. Play a checkpoint with `policy:checkpoint=…` and resume with `--resume`.
    - On the M5, collection reached about 22,000 decisions/s in pure self-play with 8 processes. Updates reached about 8,000 samples/s on MPS. An RTX 3070 should be several times faster. Section 8 of docs/rl-memo.md estimates training time.
    - The first M5 run (40 iterations, 690,000 decisions, 8 minutes) showed the mechanics worked (explained variance 0.07 → 0.80, KL about 0.007). The agent found a shortcut, winning the race to deck-out (90 to 99% of games). It won 0 of 120 games against `greedy:plan_depth=0`. Nearly random players never finish on Prizes. We need to imitate greedy before a long training run.
  - Step 3 complete. Warm start by imitating greedy (`ptcg_rl/rl/clone.py`, `scripts/clone.py`, `scripts/train_ppo.py --init`).
    - In `record`, greedy plays itself. We save each decision with greedy’s answer and the player’s result, in resumable batches of 100 games.
    - In `fit`, we train with cross-entropy on greedy’s answer plus the value loss. We hold out 1 game in 20 to measure agreement.
    - PPO starts from the cloned network and adds anchor × KL(clone ‖ current) to the loss. The weight drops from 0.5 to 0 over 200 iterations.
    - An M5 trial with `greedy:plan_depth=0` as teacher recorded 4,000 games (425,000 decisions) in 12.5 minutes. Agreement on held-out games reached 69.2%. The clone won 39.0% against that teacher over 400 deals and 43.0% after 30 PPO iterations. No games ended by deck-out, down from 90 to 99% without imitation.
    - We fixed NaNs in a final minibatch of one step, `--resume` with GPU snapshots and MPS memory exhaustion after 21 iterations.
    - Before the next large cloning run, compare `greedy:plan_depth=1` and `greedy:plan_depth=2` as teachers with depth 0 as the control. Measure collection cost and clone strength on paired seeds. See the [protocol](docs/rl-memo.md#planning-depth-for-the-teacher). The first end-to-end Flygon test confirms that actions reach the clone. The choice of depth remains open.
    - On Ubuntu, record 10,000 games at the chosen depth, clone the teacher, then start a long PPO run from the clone.
  - Once results are good, follow-ups include a trick detector, an agent that reviews my moves in the browser, animated opponent moves (card played, arrow and damage moved for Cursed Eyes), duplicate evaluation and a value head that sees hidden cards. See docs/rl-memo.md, section 7.
