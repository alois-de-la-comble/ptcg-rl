# Heuristic agent (phase 4)

Designed with the project owner (29/11/2026). Status: design agreed; the observation fields it needs are implemented (section 1), the agent itself is not written yet.

Values marked *(proposal)* are suggestions still to confirm. Everything else comes from the owner.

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
- **Weights.** The wᵢ between components are fitted (section 6). The point values inside a component are hand-set.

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
- Otherwise, 20 per prize it takes plus 4 per damage counter it does.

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

## 3. Turn plan

Rather than playing cards one after the other, the heuristic sets an objective for the turn and plays the cards that reach it.

### 3.1 New Active after a Knock Out

1. If a Pokémon has no retreat cost (Jolteon ex, Espeon ex), promote it: it can retreat for free into the planned attacker.
2. Otherwise, promote the best Pokémon for the turn's objective.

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

A deeper search, to the end of our next turn, is the next step. The owner doubts it adds much; the depth curve of section 6 will tell.

### 3.4 Execution

1. Play the plan's moves: Supporter, energy, retreat, evolution, attack.
2. Draw Supporters go first because they resolve uncertainty. After any random event (draw, search, coin flip), re-plan, taking into account that the Supporter has been played.
3. Turn actions the plan doesn't use build for later turns. The energy attachment goes where it raises threats the most, ignoring Pokémon that will be Knocked Out this turn.

### 3.5 Option scores (for behaviour cloning)

At every decision, each legal option gets the value of the best plan that starts with it. Decisions outside any plan (which card to discard, setup, mulligan draws) fall back on Φ after the option. Cloning uses the softmax of these scores rather than the argmax, which keeps the entropy PPO needs to explore.

## 4. Opponent model

**Their next turn** is simulated with the cards we know they have (`known_hand`). Each hidden card's chance of being an energy or a Supporter comes from `unseen_cards`, adjusted for their hand size.

**Inference from their last turn:**
- If they attached no energy, assume they had none in hand: only the card drawn for the turn can be one.
- The same goes for Supporters.

**Running out of resources:** an opponent who played no Supporter last turn is likely to run out soon. Don't refresh their hand with Vaporeon ex's Evolutionary Swirl.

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
3. Greedy agent that plays the option with the best Φ after it. It gives the first curve against random.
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
- **Energy supply counts units, not types.** The schedule checks that an attack's type requirements can be met, but assumes the energy to come has the right type.
- **Opponent's damage.** Their best attack is the one their Pokémon can use with at most one more energy (none if they probably hold no energy). It is applied every turn, deterministically.
- **First attacker.** A Benched Pokémon can be the first attacker only if the Active can retreat (counting this turn's attachment), or will be Knocked Out first.
- **Super Scoop Up's "won't be the main attacker"** excludes the Pokémon the attack schedule has attacking first. A damaged Active that won't attack counts: scooping it up clears the way for the next attacker.
- **Holon Mentor's "first to be played in the game"** is read as: we haven't played a Supporter yet.
- **Floors.** ε is 1 point for the hand and board values, and 0.05 for the prizes needed.

## Open points

The values still marked *(proposal)* above:
- the deck-out penalty (−5 per card under 6);
- Giant Stump's damage-based value;
- the decreasing value of extra copies of a card.

They will be settled by the curves of section 6 rather than by hand.

Settled with the owner (29/11/2026):
- **Deck out.** A penalty under 6 cards rather than a component, since games of this matchup end on prizes.
- **Rayquaza.** The condition above.
- **Super Scoop Up.** Continuous in the damage, since a damaged ex can matter late in the game too.
- **Damage bonuses.** They don't add up.
