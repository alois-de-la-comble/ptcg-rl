# Heuristic agent (phase 4)

**English** / [Français](heuristic.fr.md)

Designed on 29/11/2026. Status: implemented as `greedy` (`ptcg_rl/agents/greedy.py`, `ptcg_rl/heuristic/`). Sections 1 to 6 are the design; the sections after them record how it was built and measured. Shared settings live in `ptcg_rl/heuristic/settings.py` and deck-specific settings live in `ptcg_rl/decks/absolutions.py`. For a guided tour, see the walkthrough ([index.html](index.html)).

Values marked *(proposal)* are suggestions still to confirm. Everything else is settled.

## Why this shape

The heuristic is the PPO's fixed opponent, its benchmark, and its teacher at the start of training. It is written in three layers that only read `observe()`, so that each layer carries over to the PPO:

| Layer | Content | Reused by the PPO as |
|---|---|---|
| `features(observation)` | Named facts: can KO the Active this turn, damage needed, energy missing for an attack, prize difference… | Extra inputs to the observation encoder. |
| `evaluate(observation)` → Φ | How good the position is for the viewer (section 2). | Reward shaping `γ·Φ(s') − Φ(s)`, which leaves the optimal policy unchanged, and pre-training of the value head: Φ is fitted to the log-odds of winning. |
| `score(option, observation)` | One value per legal option (section 3.5). | Behaviour cloning on `softmax(scores / temperature)`, then a KL penalty toward the cloned policy, decayed to zero early in training. |

Two rules follow from this:
- **No hidden information.** A student cannot imitate a teacher who sees more than it does.
- **No hard masks.** "Never do X" is a large negative score, so the PPO can overrule it.

### Card models and deck profiles

The planner and greedy use the same card models. Each set in `ptcg_rl/heuristic/cards/` registers its models through `registry.py`. A Trainer model describes the possible outcomes after the card leaves the hand. A power model returns the positions reached by using the power. The engine tells the heuristic when it triggers. Attack damage is separate from effects such as draws, so the attack schedule can estimate damage without playing out the turn. Follow-up choices use the decision's kind and source. Agility and Thundershock still count only their printed damage in the heuristic.

A profile in `ptcg_rl/decks/` supplies the value of every card in that deck, setup decisions and strategy. Each side of a position carries its own profile, selected from the public deck names. The viewer's profile sets the weights of Φ. A profile can return a subclass from `against(opponent_deck)` for a measured matchup adjustment. Explicit parameters such as `greedy:hand=0.5,stump_rule=0` override profile defaults.

`tests/test_card_coverage.py` checks the models and values for every deck. `tests/test_profiles.py` uses two strategies for the same cards to check that each hand and board are evaluated from the correct side.

## 1. Information available

On top of the board, hands and discard piles, `observe()` gives the heuristic:

| Field | Meaning |
|---|---|
| `opponent.energy_attached`, `supporter_played`, `stadium_played`, `retreated` | Flags of the opponent's current or most recent turn. During our turn they say what the opponent did last turn. |
| `opponent.known_hand` | Cards of their hand we saw enter it. Searches show the card found (Prof. Elm, Holon Mentor, Scott, Holon Transceiver), and Super Scoop Up, Holon's Castform and Devo Flash return cards in plain sight. A drawn card or a taken prize is hidden. |
| `opponent.unseen_cards` | Their cards we cannot locate: unknown hand cards, deck and prizes, as `{name: count}`. Both decklists are public in a mirror, so it is their decklist minus everything visible. |
| `me.unseen_cards` | My deck and prizes together, as `{name: count}`. |
| `me.prize_cards` | My prizes as `{name: count}`, once I have searched my deck; `None` before that. A good player memorizes the deck during the first search, and the prizes follow by subtraction. The deck is then `unseen_cards − prize_cards`. |
| `me.limbo`, `opponent.limbo` | Cards being played while their effect resolves. |
| `turn_played`, `turn_evolved` of each Pokémon | Whether it can evolve this turn. |
| `powers_locked` of each side | Shield Beam: no Poké-Powers now or during that player's next turn. |
| `protected` of each Pokémon | Agility: attacks can't affect it during this turn or the next. Before, the flag stayed true after the protection ended. |

## 2. Position evaluation Φ

```
Φ = Σᵢ wᵢ · log( max(mineᵢ, ε) / max(theirsᵢ, ε) )
```

- **A geometric mean of ratios.** Φ is the log of a weighted geometric mean of mine/theirs ratios, so a component near zero drags the whole score down.
- **Symmetric.** Φ for me = −Φ for the opponent.
- **Floor ε.** It keeps bad positions finite, so the planner can still rank them.
- **Weights.** The wᵢ between components will be fitted (section 6). Until then: prizes 1, hand 0.1, board 1, from the sweeps against random ("Greedy agent" below). The point values inside a component are hand-set.

Unit: **1 prize = 20 points = 5 damage counters** (4 points per counter).

### 2.1 Prizes, with progress

Damage on the board counts as progress toward prizes, so a Knock Out never lowers the score:

```
progress(Pokémon) = prize_value × points(damage) / points(HP)
points(d)         = 4 per counter in d
                    + 3 when 20 < HP left < 50   (6 for an ex)
                    + 4 when HP left ≤ 20        (8 for an ex)
                    (one bonus at most: they don't add up)
need(player)      = prizes left to take − progress on the opposing Pokémon
component         = log( need(opponent) / need(me) )
```

At the Knock Out, progress equals the prize value, so the transition is continuous. The bonuses near the end reward imbalanced damage (one Pokémon close to KO) over damage spread evenly: Jolteon ★ and Absol ex are strong but spread damage.

Damage on my own Pokémon is the opponent's progress, so it counts here too.

### 2.2 Hand

The hand value is the sum of the card values below. They depend on the board, and the "need" terms at the end apply too.

| Card | Value |
|---|---|
| Absol ex | 7 |
| Rayquaza ex δ | 7; 9 if we are losing at prizes or about to: more prizes left than the opponent (Rage Aura's condition), or as many while they have a level-1 threat that can Knock Out our Active |
| Eevee | 7 |
| Jirachi ex | 2 |
| Jolteon ★ | 5 |
| Lickitung δ | 3 |
| Mew ex | 3 |
| Jolteon ex, Vaporeon ex, Espeon ex | 5 |
| Professor Elm's Training Method | 5; 7 if we need an evolution next turn |
| Mary's Request | 5 |
| Holon Mentor | 6; 4 if Eevee and Absol ex are already in play; 7 if no Supporter has been played yet this game |
| Holon Scientist | −1 + 2 per card it would draw (3 cards → 5) |
| Holon Adventurer | 5 |
| Scott | 5 |
| Holon Transceiver | 7 |
| Super Scoop Up | 6 + 3 × damage / HP of our most damaged ex that won't attack this turn, the Active included (up to 9 when it is about to be Knocked Out) |
| Windstorm | 3; 6 if Giant Stump keeps us from benching a Basic we want to play |
| Giant Stump | 3; 6 if a player has 4 or more Pokémon in play; *(proposal)* or 6 + 3 × damage / HP of our most damaged Benched Pokémon if higher, the same form as Super Scoop Up |
| Holon's Castform (as energy) | 10 |
| Holon's Voltorb (as energy) | 4 |
| Multi Energy | 8 |
| Darkness Energy | 6 |
| Lightning Energy | 5 |
| Psychic Energy | 4 |

The damage-based values of Super Scoop Up and Giant Stump only matter for horizons the planner doesn't reach. When it looks to the end of our next turn, the scoop or the discard shows up in Φ itself: the damage leaves the opponent's prize progress.

**Redundant Basics:** a Basic Pokémon in hand is worth 1 when the Bench is full, or when two copies of it are already in play.

Need terms:
- −10 if there is no Supporter for the next Supporter opportunity.
- −10 if there is no energy for the next attachment.
- −5 per card under 6 left in our deck *(proposal for the 5)*. Deck out is rare in this matchup, since games end on prizes, but it must not take us by surprise. This replaces a deck-size component in Φ.

Copies:
- *(proposal)* The k-th copy of a card counts (1/2)^(k−1) of its value, so the fourth Transceiver is not worth 7.

Opponent's hand:
- Cards in `known_hand` count at their own value.
- Each unknown card counts the average value of their `unseen_cards`.

**Playing a card** moves value from the hand to the board. The planner compares Φ before and after, so the trade-off comes for free. One condition must hold: a Basic on the Bench must be worth more on the board than in the hand, otherwise the heuristic hoards.

**Choosing a card in a search** uses the marginal value `Φ(with the card in hand) − Φ(without)`, not the table. It depends on the state by construction: Jolteon ex is worth a lot only with an Eevee in play, through the evolution factor of section 2.3.

### 2.3 Board: threats

A **threat** is a Pokémon that can attack soon:

| Level | Meaning | Weight |
|---|---|---|
| Level 1 | Can attack this turn | 1 |
| Level 2 | One energy away | γ |
| Level 3 | Two energies away | γ² |

γ is to be tuned; it starts at 0.5.

The value of an attack:
- 1000 if it takes the last prizes. That is a win: the planner plays it directly, and inside Φ it stays a large finite number.
- Otherwise, 20 points per prize of progress it *adds* (section 2.1): a Knock Out adds what the damage already there didn't count, and damage adds its share of the prizes. This is the default (`attack_value=marginal`). The first table counted 20 per prize taken plus 4 per damage counter (`attack_value=printed`). Since the prize component already counts damage on the board, a nearly-KO'd target then counted twice, and greedy kept the Knock Out pending instead of taking it.

A Basic that must evolve to attack is multiplied by an **evolution factor**:

| Situation | Factor |
|---|---|
| The evolution is not in hand | 0.5 |
| It is in hand, but evolving must wait for next turn | 0.75 |
| It is one Prof. Elm away (Elm in hand and a Supporter can still be played this turn) | 0.8 |
| It is in hand, kept for the best moment to use its Poké-Power | 1 |

**How many level-1 threats are worth having depends on the energy in hand.** With plenty of energy, one ready attacker is enough, and the others are better left one energy away: a fully charged second attacker wastes energy. With a single energy in hand, a second ready attacker is what keeps the attacks going next turn if the first one falls.

So threats are valued as an **attack schedule** over the next H turns (H = 3):
- Energy supply: one attachment per turn, from the energy in hand first, then from the expected draws (the share of energy in `unseen_cards`).
- Each turn, the best attacker ready by then attacks.
- An attacker likely to be Knocked Out by the opponent's reply drops out (its survival probability, section 4).
- Value = Σₜ γᵗ × value of the attack at turn t.

The levels above are this schedule's simplest case.

Risk of having no Pokémon left: −20 when only one Pokémon is in play and there is no Basic in hand. This moved from the hand to the board, where it belongs.

**Energy left:** 8 points per energy card not yet discarded (attached, in hand, or unseen). Attaching keeps it; discarding energy to retreat or for Thunder Blast costs it. This was the fix for the retreat loop, and it was the biggest single gain against random.

**Emerge Charge (Flygon EX only).** The discard contribution counts at most one Boost, three React and two Rainbow or Lightning combined. Holon's Castform and Holon's Magnemite cannot be recovered. The owner selected provisional values of 4 board points per eligible card to offset `energy_left`, plus 4 more (`emerge_charge_bonus`) when the player already attached or still has a known Energy with a legal target. Without that opportunity only the compensation applies. With it, six eligible cards give 48 gross board points, including 24 points of compensation. Retrieving a card removes its contribution as the discard changes.

The caps estimate resources across future evolutions. Emerge Charge itself attaches at most two cards per evolution. The premium is a potential computed on the whole current reserve. Losing the last legal attachment option can therefore change the premium for several cards at once. The plan compares actual attacks and alternative attachments under Φ. A positive bonus does not guarantee a particular discard or force an attack.

## 3. Turn plan

Rather than playing cards one after the other, the heuristic sets an objective for the turn and plays the cards that reach it.

### 3.1 New Active after a Knock Out

When the opponent's attack or end-of-turn effects force a promotion, advance the model to our turn for each possible Active. Reset the attachment and other turn flags and draw one unknown card, unless the top card is already known. The default `plan_depth=1` then sees an attachment followed by an attack. A mid-turn Knock Out from a power leaves the current player and turn unchanged. The public `turn_ending` flag on the promotion decision distinguishes these cases.

Prefer a winning plan over the free-retreat bonus. Otherwise the existing preference for a free retreat applies. The same rules cover a Flygon ex that can win with Boost Energy and Dragon Claw and a Nidoqueen δ that can win with Boost Energy and Vengeance.

### 3.2 Candidate plans

**Attack plans** come from every level-1 or level-2 threat that the energy in hand can make attack this turn:
- **Reachable Pokémon count.** Pokémon we can fetch with Prof. Elm or Holon Mentor are included. With Eevee in play holding an energy and Elm in hand, Jolteon ex, Vaporeon ex and Espeon ex are all candidates.
- **Retreat.** A Benched Pokémon is a candidate only if the Active can retreat, counting this turn's energy attachment. The energy discarded to retreat is a lost threat, which Φ accounts for.
- **Poké-Powers.** Each plan is tried with and without each combination of the Poké-Powers it can trigger (Evolutionary Thunder, Cursed Eyes), using Elm and Mentor to fetch them.

**Defense by sacrifice:** send up a Pokémon that won't attack and will likely be Knocked Out this turn or the next.

**Defense by flee:** send up a Pokémon that survives the attack, then remove it without giving up a prize:
- **Giant Stump** (in hand, or Scott in hand with the Stump in the deck) discards it from the Bench. Its damage in the opponent's next turn does not count.
- **Super Scoop Up** next turn returns it to the hand. Its damage is weighted by the chance of at least one heads, 1 − 0.5ⁿ with n Super Scoop Up.

### 3.3 Choice

The plan with the best Φ after our turn and the opponent's expected reply (section 4) wins.

A deeper search, to the end of our next turn, is the next step. It may not add much; the depth curve of section 6 will tell.

### 3.4 Execution

1. Play the plan's moves: Supporter, energy, retreat, evolution, attack.
2. Draw Supporters go first because they resolve uncertainty. After any random event (draw, search, coin flip), re-plan, taking into account that the Supporter has been played.
3. Turn actions the plan doesn't use build for later turns. The energy attachment goes where it raises threats the most, ignoring Pokémon that will be Knocked Out this turn.

### 3.5 Option scores (for behaviour cloning)

Main actions use the best plan starting with each option. Setup, counts and some follow-up choices have their own scoring rules. Scores for distinct decision types have different scales.

**Evolve before ending the turn.** All greedy profiles default to `evolve_before_ending=1`. If an attack or a pass would win the ranking, prefer the highest-ranked eligible evolution. Preserve an immediate winning attack. When evolving the Active, compare the maximum damage available now against the opposing Active, capped at its remaining HP. Do not force the evolution if damage decreases. Ordinary evolutions qualify. A consumable shortcut qualifies when its best projected result reaches Stage 2. A shortcut to Stage 1 remains available through ordinary planning. The priority uses the next representable score above the selected ending, so it changes the argmax without introducing a calibrated weight. It has negligible effect on a softmax. Use `evolve_before_ending=0` to disable the override.

**Discard before a search.** When deciding whether to play Holon Mentor or Holon Researcher, which card to discard, and which cards to pick, maximize planned end-of-turn Φ after the search. For each discard, enumerate legal combinations including duplicates and stopping early. Mentor takes up to three Basics with at most 100 HP each. Researcher takes up to one eligible card. The usual hand weight of 0.1 applies alongside the board and prize terms.

The turn planner follows one greedy path through up to `plan_depth` additional actions, retaining the best ending along that path. At depth 2 it can bench Nidoran ♀ δ and play Rare Candy for Nidoqueen δ before attacking. When a search itself occurs inside a hypothetical future action, rank its outcomes by immediate Φ to avoid recursively restarting the planner. The agent recalculates the full plan at the next actual decision. See the [cloning experiment](rl-memo.md#planning-depth-for-the-teacher).

Before the first search, the estimate treats unseen copies as available, bounded by deck size. Once prizes are known they are excluded. Each live pick conditions on the cards already taken, which are temporarily outside both hand and deck. Ties follow option order. The historical `mentor_discard=before_search` setting remains available. Earlier benchmark rows using `after_search` used sequential global Φ estimates and predate this change.

### 3.6 Two independent collection options

Both switches default to off. Set the booleans in `greedy_teacher` in the [recipe](../configs/README.md) for recording and in `train.greedy_eval` for PPO evaluation. Explicit settings on individual agent strings take precedence. Keep evaluation opponents fixed when comparing variants.

| Variant | Agent |
|---|---|
| Baseline | `greedy` |
| Prioritize discards only | `greedy:priority_discards=1` |
| Preselect the Mentor discard only | `greedy:fast_mentor_discard=1` |
| Both | `greedy:priority_discards=1,fast_mentor_discard=1` |

**Holon Mentor discard priorities (`priority_discards`).** The following rules apply to simulated and live discards in both `mentor_discard` modes, only against Absolutions and Flygon ex. Pokémon selection is unchanged.

- **Absolutions** prefers Windstorm when Giant Stump is absent, then Espeon ex.
- **Flygon ex** prefers Energy cards recoverable by Emerge Charge, then Windstorm. Among eligible Energy cards it discards the one with the lowest Flygon profile value, breaking ties in hand order. Before the turn’s attachment, it preserves at least one currently legal attachment when possible, even in the ordinary search without Windstorm. Duplicate copies count separately. Attachable Holon Pokémon can supply that attachment but are excluded from priority Energy discards. Future draws and evolutions do not count.

When neither priority applies, Greedy compares the remaining discards. The priorities are strategic hypotheses to test.

**Discard preselection (`fast_mentor_discard`).** For Holon Mentor only, Greedy first applies any enabled matchup priorities. It then protects the last legal attachment for this turn and single copies of Evolutions in hand. If the two protections conflict, it keeps the attachment. If only single Evolutions remain eligible, it compares them. Duplicate copies remain eligible and a mandatory discard is always possible.

Greedy picks the discard with the highest immediate Φ before fetching any Pokémon, breaking ties in hand order. It then searches all legal combinations of zero to three Pokémon for that discard alone. This applies to simulated and live choices and takes precedence over `mentor_discard=before_search`, which would fetch Pokémon one at a time. This shortcut can miss synergies that only appear after the search.

## 4. Opponent model

**Their next turn** is simulated with the cards we know they have (`known_hand`). Each hidden card's chance of being an energy or a Supporter comes from `unseen_cards`, adjusted for their hand size.

**Inference from their last turn:**
- If they attached no energy, assume they had none in hand: only the card drawn for the turn can be one.
- The same goes for Supporters.

**Running out of resources:** an opponent who played no Supporter last turn is likely to run out soon. Don't refresh their hand with Vaporeon ex's Evolutionary Swirl. *(Implemented as `swirl_rule=1`, off by default: the opponent often holds a Supporter anyway, see the third game's table.)*

## 5. Forward model

**Analytic model first.** The planner applies attach, evolve, retreat and attack damage to a lightweight copy of the observation, using the card data (costs, HP, damage, Weakness). It is fast, and that matters: behaviour cloning needs millions of decisions.

**A full engine later.** Depth 2, and search for the PPO, will need a real `Game` rebuilt from the player's knowledge, with the hidden cards sampled from `unseen_cards`. `Game.clone()` cannot be used for this: it replays the true seed, so it would know the deck order.

## 6. Fitting and measuring

- **Weights.** Play heuristic games, log the components at the end of each turn, and fit a logistic regression on the winner. The wᵢ make Φ the log-odds of winning. A calibration plot (predicted vs observed win rate) goes in this document.
- **Curves.** Win rate against random, greedy against planner, depth 0 / 1 / 2, and a sweep over γ. All of them are run with `ptcg_rl.arena.play_match`.

Random games can't be used for this. 98.8 % of them end by deck out, so the player with more cards left wins: the deck-size difference predicts the winner with an AUC of 0.87 at turn 40. Hand and board values *anti*-predict it (AUC 0.38 to 0.48 between turns 10 and 40), because a big hand and a full board are what a player who drew more cards has. The fit and the curves need games played by the heuristic itself.

## 7. Build order

1. Observation fields of section 1 (done).
2. Features and Φ, with the tables above (done: `ptcg_rl/heuristic/`, 0.3 ms per evaluation).
3. Greedy agent that plays the option with the best Φ after it (done: `GreedyAgent`, see below).
4. Turn planner.
5. Opponent's reply, then the depth curve.
6. Weight fit and calibration.

## Implementation notes (step 2)

Code: `ptcg_rl/heuristic/`.
- `position.py`: the model of the position, built from an observation.
- `attacks.py`: attack costs, missing energy, damage per target.
- `evaluation.py`: Φ and `features()`.

Where the code had to choose, it did this:
- **Bonuses need damage.** The near-KO bonuses of 2.1 only apply to a damaged Pokémon. Otherwise an undamaged Holon's Voltorb (40 HP) would already count as prize progress.
- **Attack effects.** Only damage is valued. Thundershock's paralysis, the energy Thunder Blast discards, Shield Beam's lock, draws and searches are ignored.
- **Energy supply counts units, not types, except for this turn's attachment.** For our own Pokémon, an attack one energy away is ready this turn only if a card in our hand pays its cost. Further turns assume the energy to come has the right type. Before this check, a Darkness Energy in hand made Lickitung δ's Delta Mind (Psychic) look ready every turn, and greedy kept retreating into it.
- **Opponent's damage.** Their best attack is the one their Pokémon can use with at most one more energy (none if they probably hold no energy). It is applied every turn, deterministically.
- **First attacker.** A Benched Pokémon can be the first attacker only if the Active can retreat (counting this turn's attachment), or will be Knocked Out first.
- **Super Scoop Up's "won't be the main attacker"** excludes the Pokémon the attack schedule has attacking first. A damaged Active that won't attack counts: scooping it up clears the way for the next attacker.
- **Holon Mentor's "first to be played in the game"** is read as: we haven't played a Supporter yet.
- **Floors.** ε is 1 point for the hand and board values, and 0.05 for the prizes needed.

## Greedy agent (step 3)

`ptcg_rl/agents/greedy.py`, built on `ptcg_rl/heuristic/forward.py`.
- **Method.** At each decision, every option is applied to a copy of the position, and the agent plays the option with the best Φ after it (the expected Φ when a coin flip decides).
- **Choices inside an option.** Where an option contains a choice of its own (which card to search, a Poké-Power, the target of Snap Tail), the option is valued with its best choice.
- **Hidden draws.** A drawn card is an unknown card in the hand, valued at the average of the unseen cards.
- **Rules instead of Φ.** Setup has no Φ yet, so rules decide it:
  - Active: the most HP for the least hand value.
  - Bench: every Basic except Holon's Castform and Voltorb.
- **Draw counts** (Delta Draw, extra mulligan draws) stop 6 cards before the bottom of the deck.
- **Scores.** `option_scores()` returns one score per option. Behaviour cloning will reuse it.
- **A won game scores Φ = ±100,** above any ongoing position, so a winning Knock Out is never passed up.

Against random (400 games): **78.0 % ± 4.1 %**, 4.4 prizes taken per game against 0.1, about 1.3 s per game on one core (6 games/s on 8 workers). **All its losses are deck outs.** Replaying them shows two faults:
1. **It draws compulsively.** Every card in hand adds to the hand value, so drawing always looks good: Lap Up instead of an attack, three Basics with every Holon Mentor. The −5 per card under 6 comes too late.
2. **It burns energy by retreating,** back and forth, to put a sturdier Pokémon in front of the coming attack. The discarded energy costs Φ little, because energy on a Pokémon far from attacking is worth almost nothing in the schedule. In one lost game it retreated 12 times and took no prize in 44 turns.

### Why it stops attacking: a retreat loop traced (seed 5, greedy in seat 1, turns 20 to 30)

1. **Absol ex has no energy left.** It was discarded by earlier retreats.
2. **The schedule picks Lickitung δ.** Delta Mind can Knock Out the opponent's Rayquaza ex δ (20 HP left) from anywhere: 2 prizes. And the Darkness Energy in hand seemed to pay Delta Mind's Psychic cost, because the supply ignored types; this is now fixed for this turn's attachment.
3. **Greedy retreats Absol ex into Lickitung,** discarding the energy it just attached.
4. **Lickitung then plays Lap Up instead of the KO.** The 20-HP Rayquaza already counts as 85 % of its 2 prizes in the prize progress, *and* as a 40-point Knock Out in the threats. Taking the KO adds the last 15 % of progress and wipes out the 40-point threat, so Φ prefers to keep the KO pending and draw.
5. **The next turn,** the sturdier Absol ex goes back in front of the coming attack, and the loop starts again.

Changes that followed:
- Typed check of this turn's attachment (implementation notes).
- Redundant Basics in hand worth 1 (section 2.2).
- A setting `attack_value=marginal`: an attack is worth the prize progress it *adds* (20 points per prize), so damage already counted by the prize component isn't counted twice. The first table stays the default (`printed`).
- Energy not yet discarded scores with the board (below).

### Tuning against random (300 games per line, ± is the 95 % margin)

The hand weight was cut to see which value stops the drawing. All losses are still deck outs.

| Hand weight | Threat value | Win % | ± | Deck-out losses | Prizes per game |
|---|---|---|---|---|---|
| 1 | printed | 76.7 | 4.8 | 70 | 4.35 |
| 0.5 | printed | 79.7 | 4.6 | 61 | 4.39 |
| 0.25 | printed | 84.3 | 4.1 | 47 | 4.25 |
| 0.1 | printed | 82.7 | 4.3 | 52 | 4.25 |
| 1 | marginal | 72.0 | 5.1 | 84 | 4.00 |
| 0.5 | marginal | 81.0 | 4.4 | 57 | 4.49 |
| 0.25 | marginal | 82.0 | 4.3 | 54 | 4.35 |
| 0.1 | marginal | 86.3 | 3.9 | 41 | 4.57 |

A hand weight of 0.25 or less is clearly better than 1. Between 0.25 and 0.1, and between the two threat values, the differences are within the margin.

The next idea was to score the energy left with the board: each energy card not yet discarded (attached, in hand, or unseen) adds points to the board value. Attaching keeps the count, and retreating lowers it.

| Points per energy | Hand weight | Threat value | Win % | ± | Deck-out losses | Prizes per game | Turns |
|---|---|---|---|---|---|---|---|
| 0 | 0.25 | printed | 84.0 | 4.1 | 48 | 4.22 | 30.7 |
| 1 | 0.25 | printed | 87.3 | 3.8 | 38 | 4.56 | 27.9 |
| 2 | 0.25 | printed | 90.7 | 3.3 | 28 | 4.76 | 26.7 |
| 4 | 0.25 | printed | 92.3 | 3.0 | 23 | 4.78 | 25.6 |
| 8 | 0.25 | printed | 91.7 | 3.1 | 25 | 4.96 | 25.6 |
| 16 | 0.25 | printed | 95.0 | 2.5 | 15 | 5.09 | 26.7 |
| 0 | 0.1 | marginal | 86.0 | 3.9 | 42 | 4.56 | 31.5 |
| 1 | 0.1 | marginal | 91.7 | 3.1 | 25 | 4.78 | 26.5 |
| 2 | 0.1 | marginal | 93.0 | 2.9 | 21 | 4.79 | 24.9 |
| 4 | 0.1 | marginal | 97.0 | 1.9 | 9 | 5.01 | 22.4 |
| 8 | 0.1 | marginal | 98.0 | 1.6 | 6 | 5.03 | 21.2 |
| 16 | 0.1 | marginal | 98.0 | 1.6 | 5 | 5.12 | 22.6 |

- **Energy left is the biggest gain.** Deck-out losses fall from 42 to 6, and games are a third shorter.
- **The marginal threat value is better once energy is scored:** 97 to 98 % against 92 to 95 %.
- **Random no longer separates the settings.** From 8 points on, the differences are within the margin. The next comparisons should be greedy variants against each other.

### Mirror sweep against the first heuristic

The first heuristic is frozen as `greedy_v1` (`ptcg_rl/heuristic_v1/`, `ptcg_rl/agents/greedy_v1.py`, commit 1417487), so that every later version is measured against the same opponent. Each line below is the live greedy with one setting changed, against `greedy_v1`, over 400 games on the same seeds. The control has no change: both sides play identically.

| Setting | Win % | ± | Prizes for / against | Turns | Deck outs |
|---|---|---|---|---|---|
| (control) | 52.8 | 4.9 | 3.75 / 3.59 | 24.5 | 29 |
| hand=0.05 | 49.5 | 4.9 | 3.60 / 3.67 | 23.1 | 15 |
| hand=0.2 | 45.5 | 4.9 | 3.54 / 3.83 | 25.0 | 32 |
| prizes=0.5 | 52.0 | 4.9 | 3.76 / 3.60 | 25.4 | 33 |
| prizes=2 | 48.0 | 4.9 | 3.48 / 3.71 | 23.9 | 29 |
| board=0.5 | 46.8 | 4.9 | 3.47 / 3.79 | 24.5 | 24 |
| board=2 | 54.0 | 4.9 | 3.73 / 3.47 | 24.4 | 34 |
| gamma=0.3 | 51.7 | 4.9 | 3.69 / 3.62 | 24.5 | 27 |
| gamma=0.7 | 51.2 | 4.9 | 3.74 / 3.74 | 24.4 | 25 |
| horizon=2 | 49.8 | 4.9 | 3.58 / 3.67 | 24.9 | 41 |
| horizon=4 | 55.5 | 4.9 | 3.87 / 3.52 | 24.4 | 25 |
| energy_left=4 | 51.2 | 4.9 | 3.74 / 3.61 | 24.8 | 33 |
| energy_left=16 | 51.5 | 4.9 | 3.69 / 3.71 | 24.4 | 26 |
| copy_discount=0.25 | 50.7 | 4.9 | 3.66 / 3.59 | 24.6 | 32 |
| copy_discount=1 | 50.0 | 4.9 | 3.56 / 3.54 | 23.7 | 31 |
| need_penalty=5 | 51.2 | 4.9 | 3.64 / 3.65 | 24.8 | 32 |
| need_penalty=20 | 45.8 | 4.9 | 3.60 / 3.82 | 25.3 | 33 |
| low_deck=0 | 52.8 | 4.9 | 3.74 / 3.58 | 24.4 | 33 |
| low_deck=15 | 53.0 | 4.9 | 3.73 / 3.62 | 24.5 | 29 |
| points_floor=5 | 50.2 | 4.9 | 3.69 / 3.66 | 24.5 | 36 |

**Every line is within the margin of the control.** Near these defaults, the parameters barely matter: the remaining gains have to come from better decisions, not from tuning. The defaults stay.

### Improving against the first heuristic

Goal: raise the win rate against `greedy_v1`, one idea at a time, each idea coming from observed games. Every line is 400 games against `greedy_v1` on the same seeds, ± the 95 % margin; each line keeps the changes above it.

| Change | Observation that led to it | Win % against `greedy_v1` |
|---|---|---|
| none (control) | — | 52.8 ± 4.9 |
| Compare options at the end of the turn | 62 % of attacks came before the turn's energy attachment: an attack ends the turn, and was compared with positions whose turn wasn't over | 62.7 ± 4.7 |
| Attached energy scores with the board (8 points per card) | Still 43 % of attacks before attaching, and turns ended holding energy: Φ valued an energy the same in hand and in play, although only one can be attached per turn | 78.8 ± 4.0 (2: 74.5, 4: 76.8, 16: 79.5) |
| Promote a Pokémon with no retreat cost after a KO (section 3.1) | the design | 79.0 ± 4.0 (no measurable effect, kept) |
| Last-Pokémon risk: 20 Φ × chance that our only Pokémon is Knocked Out next turn | 15 of 42 losses were "no Pokémon left"; a Basic in hand counted as safety even after our turn | 83.8 ± 3.6 (5: 83.5) |
| Turn plan, one action ahead (`plan_depth=1`, section 3) | the design: an option is worth the turn it opens, e.g. a retreat is worth the attack after the next attachment | 86.5 ± 3.3 (depth 2: 87.5 ± 3.2) |

**How "compare options at the end of the turn" works.** An option that doesn't end the turn is worth its best ending: end the turn now, or attack now. On equal endings, the option with the best immediate Φ wins, so that a winning attack isn't delayed by a Transceiver.

**How the turn plan works** (`ptcg_rl/heuristic/planner.py`). After an option, the planner tries every action without hidden outcome (bench, evolve, attach, retreat, search Trainers, Stadiums) and keeps the one whose best ending is highest, up to `plan_depth` times. The option is worth the best ending met on the way. Draw Supporters and Super Scoop Up are only planned as the first action: once their result is known, the next decision plans again. Every decision re-plans, so the plan is the objective of the turn, and the cards outside it are played when they raise Φ.

The plan concedes fewer prizes (1.75 per game instead of 2.14). It costs time: a game takes 4.4 s at depth 1 and 6.7 s at depth 2, against 0.7 s without it. Depth 1 is the default; `greedy:plan_depth=0` gives the fast agent back, e.g. to generate many games for behaviour cloning.

**Where the loop stops (29/11/2026, 20:00).** From 52.8 % to 86.5 % against `greedy_v1`. Each of the last steps gains less than the margin of 400 games, so measuring the next ideas needs larger samples (2000 games for ±1.5 %). The two next ideas are below.

**How they are measured.** A game with the plan takes ~6 times longer, and 2000 games at depth 1 would take hours. Each idea is therefore compared at `plan_depth=0`, 2000 games against `greedy_v1`, with its own control on the same seeds. The ideas that help are then confirmed with the plan.

### Fitted weights

The weights of the components (prizes 1, hand 0.1, board 1, last Pokémon 20) were set by hand and by sweeps. Section 6 planned to fit them on the outcome of games instead, as chess engines tune their evaluation.

- **Data.** Games of the current greedy against itself. At the start of each turn, the components of Φ seen by the player whose turn it is (the log ratios of prizes, hand and board, and the difference of last-Pokémon risks), labelled 1 if that player wins.
- **Model.** A logistic regression without intercept: P(win) = σ(Σ wᵢ · componentᵢ). No intercept keeps Φ antisymmetric: swapping the players negates every component and the prediction.
- **Use.** The fitted wᵢ replace the weights. Φ is then the log-odds of winning, which gives its scale a meaning; a finished game stays at ±100.
- **Check.** The fit predicts the winner on games it hasn't seen (log-loss and accuracy against the hand weights), and the agent plays the mirror against `greedy_v1`.

The fit rewards components that *predict* the winner under the current play, which isn't quite the same as components worth *pursuing*. The match against `greedy_v1` decides.

**Result (`scripts/fit_weights.py`, 2000 games, 32 000 positions to fit, 8 000 to test).**

| Weights | prizes | hand | board | last Pokémon | test log-loss | accuracy |
|---|---|---|---|---|---|---|
| by hand (rescaled to their best fit) | 0.46 | 0.05 | 0.46 | 9.1 | 0.644 | 66.3 % |
| fitted | 0.40 | 0.25 | 0.69 | 1.27 | 0.634 | 65.9 % |

Against `greedy_v1` (2000 games, `plan_depth=0`):

| Variant | Win % | prizes for / against | deck outs |
|---|---|---|---|
| control | 82.1 ± 1.7 | 5.01 / 2.23 | 24 |
| fitted weights (prizes 1, hand 0.63, board 1.71, last Pokémon 3.2) | 77.7 ± 1.8 | 4.84 / 2.56 | 46 |
| board 1.71 only | 82.0 ± 1.7 | 5.01 / 2.19 | 32 |

**The fitted weights are rejected.** They predict the winner barely better, and they play worse. The hand is the reason: a big hand predicts winning (the player who drew well is ahead), but pursuing a big hand is compulsive drawing again, and the deck outs double. This is the gap between predicting and pursuing noted above. The board weight alone changes nothing. The hand weights stay.

### The opponent's reply

The threat schedule already counts the opponent's attacks, but only as a number: how many of our attacks survive them. It doesn't show which Pokémon they Knock Out, what damage stays on the Bench, or whether the Pokémon we leave Active is the one they can reach. The reply plays their turn on the model:

- **Their options.** Optionally one energy attached (to the Pokémon that will attack), optionally a retreat to a Benched Pokémon, then an attack of their Active, or no attack. They pick the reply that minimizes our Φ (Φ is antisymmetric, so that is their best).
- **Hidden cards.** Their hand is mostly unknown. They attach an energy only with the probability that they hold one (known cards, or the share of energy among their unseen cards), and then of the type that suits them best among those they may hold. The value is p · (best reply with an energy) + (1 − p) · (best reply without). Draw Supporters, evolutions and Trainers are not played in the reply.
- **Their choice.** Evaluating Φ after each of their replies cost ~23 evaluations per ending and made games 13 times slower. They pick instead the reply that does the most prize progress against us (a win first, then the prizes they still need, then the energy they keep), and Φ is evaluated after that reply only.
- **Where it applies.** The plan picks its path with the plain ending value, and only the endings reached by each option (end the turn, or each attack) get the reply. Setting `reply=1` (`ptcg_rl/heuristic/reply.py`); it costs 40 % more time at depth 0.

**Result.** Against `greedy_v1`, 2000 games at `plan_depth=0`: **84.4 ± 1.6** against 82.1 ± 1.7 for the control, 2.02 prizes conceded per game instead of 2.23. Deck outs rise from 24 to 44: a turn without attack looks safer once their reply is seen, so the agent draws more while it waits.

**With evolution bases and the plan.** Measured again after the observations of the next section:

| Variant | Games | Win % | Prizes conceded | Turns | Deck outs | Time |
|---|---|---|---|---|---|---|
| `plan_depth=0` (control) | 2000 | 86.9 ± 1.5 | 1.92 | 18.9 | 6 | 411 s |
| `plan_depth=0,reply=1` | 2000 | 88.5 ± 1.4 | 1.79 | 20.0 | 18 | 632 s |
| default (`plan_depth=1`) | 1000 | **91.7 ± 1.7** | 1.52 | 16.9 | 0 | 1819 s |
| `reply=1` (`plan_depth=1`) | 1000 | 91.2 ± 1.8 | 1.48 | 18.0 | 4 | 2156 s |

The reply still helps the agent that doesn't plan, but the plan already finds what it brought: at depth 1 it concedes slightly fewer prizes, wins no more, plays longer games and decks out more often, for 20 % more time. It stays an option, off by default.

### Observations after a game against the agent (29/11/2026)

A game was played against the agent of 20:14 (plan depth 1, no reply). The patterns were counted over 200 games against `greedy_v1` (a throwaway script), then fixed one by one.

| Observation | What the 200 games showed | Change | Result (2000 games, `plan_depth=0`) |
|---|---|---|---|
| Darkness Energy doesn't add 10 damage | The card data had it as a basic Energy without text | Special Energy: +10 per card to the Active for a Darkness attacker, Multi Energy turns Colorless next to it (docs/rulings.md) | new control: 83.2 ± 1.6 |
| Giant Stump played without strictly improving the game | 24 of its 65 plays tied with another option on the end of turn, and won on the immediate tie-break | Giant Stump is played only if its end of turn beats every other option's (`stump_rule`) | 83.3 ± 1.6 without the rule: no measurable effect, kept as a hand-written rule; ties drop to 0 |
| Eevee kept in hand the whole game | Held with room on the Bench 5.6 turns per game; ≥ 5 turns in 126 games of 200 | **Evolution bases**: 4 points of board per Pokémon in play that an evolution left (in hand or unseen) could evolve. A Benched Eevee can evolve next turn, one in hand only the turn after; the attack schedule didn't see it while energy was the bottleneck | **86.9 ± 1.5** (8: 86.5, 16: 87.2); Eevee held 2.5 turns per game, ≥ 5 turns in 29 games; deck outs 13 → 6 |
| Lickitung δ didn't attack while the opponent had no threat | Only 11 turns in 200 games ended with a payable attack, none by Lickitung δ | set aside for now: no position to reproduce it | — |
| Two Absol ex benched without using Cursed Eyes | Benched 435 times, only 34 with nothing to move; 300 as a 2nd or later Absol ex | to do: the hand value of Absol ex should keep the power's value until it sets up a Knock Out | — |
| Cursed Eyes moved damage onto a threat it can't Knock Out | — | to do: damage counts as progress by the attacks it saves before the Knock Out | — |

### Observations after a second game (30/11/2026)

The game was played on the server on port 1234, which runs `greedy_v1`, not the current agent. The patterns were counted over 200 games for both (a throwaway script), and fixed in the current agent only (`greedy_v1` stays the frozen opponent).

| Observation | `greedy_v1` (200 games) | Current agent (200 games) | Change | Result (2000 games, `plan_depth=0`) |
|---|---|---|---|---|
| Considers a Benched Pokémon the main threat without the cost of promoting it | — | The threat schedule let a Benched attacker take over for free after the first turn, even with the Active still in front: the user's position (Absol ex Active without energy, Eevee with a Lightning on the Bench, Jolteon ex and an energy in hand) was worth exactly the same as Eevee Active | **Switch cost** (setting `switch_cost`): while the Active stands in front, a Benched attacker costs the energy its retreat lacks, taken from the energy supply. It is free once the Active has been Knocked Out, after attacking or by the opponent's expected attacks | **90.3 ± 1.3** against 86.9 ± 1.5 |
| After a Knock Out, promoted Absol ex without energy instead of an Eevee with a Lightning Energy | 85 of 245 promotions chose a Pokémon without energy while another had some | 52 of 157 | the same switch cost | (same line) |
| Benches every Absol ex at the start of the game | 56 Absol ex benched at setup | 56: the setup benched every Basic | Absol ex stays in hand at setup, unless the Active would be alone (`setup_absol`): Cursed Eyes has nothing to move then | 90.5 ± 1.3: no measurable effect, kept as a hand-written rule |
| (Second game's Absol ex, first game's proposal) | — | 243 of 368 Absol ex benched next to another one | **Cursed Eyes reserve**: board points for each Absol ex in hand, whose power is unused (`cursed_eyes_reserve`) | 6: 87.5 ± 1.4, 12: 87.3 ± 1.5: worse, rejected |
| Doesn't attach an energy during its turn (major) | 1320 of 2384 turns where an attachment was possible ended without one | 331 of 1749; in 60 games, 88 of 533 not counting winning attacks, mostly late (turn ≥ 9). Attaching the only energy in hand costs ~18 hand points (the card and the "no energy in hand" penalty), and the schedule counts that energy as next turn's supply anyway: Φ sees no tempo in attaching now | **Attach every turn** (a hand-written rule, `always_attach`): the turn doesn't end, by passing or attacking, while an energy card can be attached; the scores still choose which one and where. Exception: a single energy card in hand that would ready an attack on two different Pokémon may wait, to choose the attacker next turn. An attack that wins the game is never delayed | Against `greedy_v2`, both without the plan: control 48.8 ± 2.2; energy cards only 52.0 ± 2.2; **Castform and Voltorb included 53.2 ± 2.2** (the default). With the plan on both sides (1000 games): 50.8 ± 3.1 against 50.0 ± 3.1 without the rule, within the margin: the plan already attaches most of the time. Against `greedy_v1` without the plan: 90.5 ± 1.3, unchanged. Kept as a hand-written rule |
| (After the attach rule, 02/12/2026) Ends turns holding a playable Supporter | — | with the plan, 420 of 2382 turns end with a Supporter that could be played, not on a winning attack; mostly Professor Elm's Training Method (127 of 137 with an Evolution left in the deck) and Holon Mentor (54 of 55 with a Basic left), two thirds from turn 9. Φ sees a Supporter swapped for the card it fetches, about no gain, and nothing for the turn's Supporter play going unused | **Play a Supporter every turn** (a hand-written rule, `always_supporter=1`): the turn doesn't end while a Supporter can be played; with none to play and none played this turn, Holon Transceiver is played first to fetch one. The scores choose which. An attack that wins the game is kept | Without the plan on both sides (2000 games): 54.2 ± 2.2 against 53.2; with the plan (1000 games): 49.7 ± 3.1 against 50.8. No measurable effect, and 10 deck-outs in 2000 games without the plan: kept as an option, off by default |
| Benches Holon's Castform when the Bench is full, without Giant Stump in hand | 20 Castform benched, 11 filling the Bench, 10 of them without Giant Stump | never benched as a Pokémon | none needed | — |

### A second reference opponent: `greedy_v2` (30/11/2026)

At 90 % against `greedy_v1`, most of the games left are probably decided by the cards drawn: a real improvement moves the win rate by a point or two, within the margin. We chose to freeze the current default as `greedy_v2` (`ptcg_rl/heuristic_v2/`, `ptcg_rl/agents/greedy_v2.py`, the agent of commit 915929e, plan depth 1) and to measure the next changes against it. Close to 50 %, the same improvement moves the win rate more, and the opponent no longer makes the mistakes fixed above. `greedy_v1` stays as a second check (`OPPONENT=greedy_v1`), so that a change that only helps against `greedy_v2` shows. A copy check scores 289 decisions of six games identically with both agents.

Ideas are still compared without the plan, on both sides (`OPPONENT=greedy_v2:plan_depth=0`, our variant at `plan_depth=0`), then confirmed with it.

### Observations after a third game (02/12/2026)

The third game was played against `greedy:always_supporter=1` with the plan. Measured as above: against `greedy_v2`, both sides without the plan (2000 games, control 53.2 ± 2.2), then with the plan (1000 games, control 50.8 ± 3.1).

| Observation | Cause | Change | Result |
|---|---|---|---|
| Super Scoop Up on Jolteon ★ to replay Yellow Ray, and Cursed Eyes moving 1 or 2 counters, without setting up a Knock Out, waste the card or the power. Cursed Eyes moving counters off a Pokémon Knocked Out this turn anyway is brilliant | Prize progress counts every damage counter (section 2.1): 10 damage on each Active is worth a little, whatever the Knock Out it leads to | **Progress by attacks saved** (`progress=attacks`): damage counts only when it saves an attack before the Knock Out, attacks sized on the opposing Pokémon in play (`incoming_damage` with 3 energy). 30 damage on a 100-HP Pokémon facing attacks of 60 is no progress, 50 damage saves one attack | Without the plan: **40.1 ± 2.1**; with the plan: **33.0 ± 2.9**; prizes taken fall (3.66 and 3.35 against about 4). Much worse, rejected: applied to the whole evaluation, it also stops valuing the chip damage of attacks and of the opponent's attacks, which the plan relies on. Kept as an option, off by default |
| Absol ex and Jolteon ★ benched early, their power wasted, when they should wait until the power is useful, an energy goes on them to attack, we risk running out of Pokémon, or to sacrifice or flee | Counted over 400 games without the plan: 102 of 786 Absol ex and 14 of 160 Jolteon ★ benched from the hand with their power doing nothing. Nothing values a power kept for later | **Hold Poké-Powers** (a hand-written rule, `hold_powers`): benching Absol ex or Jolteon ★ scores below ending the turn unless the power raises the end-of-turn value, it becomes the planned attacker or this turn's energy goes on it, or our Active is alone in play (the last also covers sacrifice and retreat). Only the bench option is pushed down; the plan behind other options may still bench them | Wasted benches: 44 of 752 Absol ex, 4 of 141 Jolteon ★. Without the plan: 52.5 ± 2.2; with the plan: **52.0 ± 3.1** against 50.8. Within the margin both ways; kept as a hand-written rule, on by default (more logical, a little better with the plan) |
| Discards Jolteon ex to Holon Mentor, then fetches Eevee | 400 games without the plan: 48 of 514 Mentor discards threw away the Evolution of the Basic fetched next. The discard was chosen before the search, and after Mentor the hand is so small that every discard scored the same (below `points_floor`): the first card listed won | **Judge the discard after the search** (`mentor_discard=after_search`): each card in hand is discarded, the best search run, and the result evaluated, in the forward model and in the live discard choice | 38 of 518: the tie is gone, but Jolteon ex is still worth a flat 5 in hand next to Eevee, so it goes before Super Scoop Up (6) or the last Supporter access. Without the plan: 53.3 ± 2.2; with the plan: 50.5 ± 3.1. No measurable effect: kept as an option, off by default. The real fix would value an Evolution more with its Basic in hand or in play |
| Eevees prepared for Jolteon ex, not for Vaporeon ex, whose Swirl wrecks the opponent's hand; Espeon ex mostly bad in the mirror. Is the opponent's hand valued? | 200 games with the plan: Swirl used 67 times of 70 Vaporeon ex played (opponent at 6.9 cards on average, skipped only at 4 or 5). Vaporeon ex evolved on 41 of 84 possible turns, against 138 of 161 for Jolteon ex: in 24 of the 43 held, that Eevee became another Eeveelution, mostly Jolteon ex, the deck's attacker, and Vaporeon ex only gets Water from Multi Energy and Holon's Castform. Eevees left unprepared: 18 % of the turns for Vaporeon ex, 14 % for Jolteon ex. Espeon ex evolved 19 of 109 times, Devo Flash always skipped. The opponent's hand is in Φ, with the same 0.1 weight as ours | **A heavier hand weight**: `hand` (both hands), or a separate weight on the opponent's hand (`opponent_hand`, branch `worktree-agent-a53b4bb410c781abe`, commit fbbd697, not merged) | Without the plan: `hand=0.2` 46.9, `hand=0.3` 45.9 (clearly worse: our own drawing counts more too); `opponent_hand=0.2` 52.8, `opponent_hand=0.3` 52.6; with the plan, `opponent_hand=0.3` 48.2 ± 3.1. At 0.3, Vaporeon ex evolves 97 times instead of 70 and Swirl is used 95 times instead of 67, but it wins no more. Rejected: the hand weight stays 0.1 |
| (Follow-up of the Super Scoop Up and Cursed Eyes row) | — | **The attacks-saved test on powers only** (`power_progress=attacks`): a use of Cursed Eyes or Yellow Ray is kept only if it raises the end-of-turn value computed with progress by attacks saved; otherwise it scores like not using the power. Counters taken off a Pokémon our attack Knocks Out this turn anyway are free (the attack must still take the same prizes). The plan uses the same filter, so Super Scoop Up is no longer valued for a replay that doesn't pass. Attacks keep counting every counter | 400 games without the plan: Yellow Ray 137 → 96, followed by a Knock Out 56 % → 70 %; Cursed Eyes 707 → 579, 67 % → 74 %; Absol ex replayed the turn it was scooped up 53 → 29. Without the plan: 53.8 ± 2.2 against 52.5; with the plan: **54.8 ± 3.1** against 52.0. Within the margin, above both controls: **on by default** |
| (Follow-up of the Holon Mentor row) | Jolteon ex is worth a flat 5 in hand even next to Eevee | **Evolution next to its Basic** (`evolution_pair`, points): an Evolution in hand is worth 6 more when a Pokémon it evolves from is in hand or in play; one bonus per Evolution card, copy discount applied | Evolution discarded, then its Basic fetched, in 400 games: control 48, `after_search` 37, pair 6 alone 43, **both 12**. Without the plan: pair 3 alone 53.6, both with 3 52.8, **both with 6 53.9** against 52.5; with the plan, both with 6: **55.0 ± 3.1** against 52.0. **On by default, with `mentor_discard=after_search`**. Eevees left unbenched next to an Eeveelution in hand stay at 14–15 % of turns: the bonus is the same with Eevee in hand or in play |
| Too many Absol ex on the Bench are targets for Rayquaza ex and Psychic Pulse | Special Circuit (Rayquaza ex δ) does 50 to a Pokémon with a Poké-Power, anywhere; Psychic Pulse (Absol ex) 10 to each damaged Benched Pokémon. 400 games without the plan: 39 Absol ex Knocked Out on our Bench, 74 prizes (0.19 per game, under 5 % of the prizes conceded), 16 of them with 2+ Absol ex benched; the same for `greedy_v2`, and with the plan. Φ counts the first benched Absol ex as a target, not a second one: the threat keeps the best target | None: a rule against a second benched Absol ex would save at most ~0.08 prizes per game, below what a sweep detects | — |
| (Follow-up of the hand row) The opponent who played no Supporter last turn: rule 4 of section 2 | During our turn, their unknown cards were assumed not to be Supporters (or energy) after a turn without one, including the 4 cards drawn from Swirl. The rule itself wasn't implemented | **Fix:** the inference covers only the cards held at the end of their turn (`unknown_cards_drawn_since_their_turn`), on by default: 7 of 200 games change, through the tie-break only; controls unchanged (52.5, 52.0). **Rule 4** (`swirl_rule=1`): Swirl declined when they played no Supporter last turn, none is known in their hand, and they drew nothing since | 52.1 ± 2.2 without the plan, 51.4 ± 3.1 with it. Of the opponents swirled after a turn without a Supporter, 14 of 23 held one anyway. Off by default. Not fixed yet: Swirl drops their known hand cards from the unseen pool instead of shuffling them back |

**All together.** The new default (`hold_powers`, `power_progress=attacks`, `evolution_pair=6` with `mentor_discard=after_search`, and the Swirl fix) against `greedy_v2`: **55.2 ± 2.2** without the plan (2000 games, control 52.5), **55.5 ± 3.1** with it (1000 games, control 52.0); prizes taken 4.40 / 3.89 and 4.41 / 3.96. The changes add up rather than get in each other's way: each alone sat inside the margin, together they gain about 3 points at both depths. Against `greedy_v1` without the plan: 91.2 ± 1.2 (was 90.5).

## Open points

The values still marked *(proposal)* above:
- the deck-out penalty (−5 per card under 6);
- Giant Stump's damage-based value;
- the decreasing value of extra copies of a card.

They will be settled by the curves of section 6 rather than by hand.

Settled on 29/11/2026:
- **Deck out.** A penalty under 6 cards rather than a component, since games of this matchup end on prizes.
- **Rayquaza.** The condition above.
- **Super Scoop Up.** Continuous in the damage, since a damaged ex can matter late in the game too.
- **Damage bonuses.** They don't add up.
