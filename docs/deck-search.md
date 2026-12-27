# Discovering decks by measuring transfer between variants

**English** / [Français](deck-search.fr.md)

**Research proposal for after the metagame decks and candidates are implemented.** How many games does a Flygon pilot need to make good use of three new cards? If its immediate ranking of variants poorly predicts their ranking after training, eliminating early losers could discard the best ideas. The first experiment should measure this risk before setting the search budget.

## Which matchups do we need?

For a particular matchup, a specialist can learn both sides. For deck building, start with **k candidate lists** and **n fixed metagame lists**. Each family contains one candidate and its descendants. Search covers the initial k × n matchups and then variants against the same field. It can proceed without metagame decks playing one another, a tournament between candidates or a [generalist model](multi-deck-moe.md).

For list D, pilot π and reference opponent j, let sⱼ(D, π) be the candidate’s mean score. A win scores 1, a draw 0.5 and a loss 0, following the [project’s duels](../ptcg_rl/rl/champion.py). Store the score vector and rank by its weighted mean.

$$
J(D,\pi) = \sum_{j=1}^{n} p_j\,s_j(D,\pi), \qquad \sum_j p_j=1
$$

Weights pⱼ represent expected metagame frequencies. Record their source and date. Without reliable frequencies, report the uniform mean (1/n) as an explicit scenario. For multiple pilots of the same deck, first average within the deck using a fixed distribution. Adding checkpoints should leave its weight unchanged. When frequencies change, the vector lets us recompute J as long as opponents remain comparable.

We want the highest-scoring list once mastered. A finite budget only reveals how well the **list and pilot perform together after T adaptation decisions**. A list that is easy to pick up may lead early and fall behind later.

## How should lists evolve?

1. **Initialize the pilots.** Reuse available checkpoints or train one clone across candidates × metagame, then specialize one pilot per family. Preserve the original lists and checkpoints. Each child inherits the weights of its parent or family pilot. Mutations need no routine recloning.
2. **Propose variants.** Try ratio adjustments, a Trainer substitution, an answer to a poor matchup or a joint replacement of an evolution line and its support. Two cards that work well together can each hurt performance alone. Allow group mutations and keep distinct branches alive.
3. **Validate and deduplicate.** Check 60 cards, per-name limits and format exceptions, at least one Basic Pokémon and engine support for the effects. Identify lists by counts sorted by printing ID. Distinguish an illegal list from a legal but weak one. Record parents and the cards exchanged.
4. **Measure before adaptation.** Play each variant with the same inherited pilot. If the protocol below supports early filtering, also retain some uncertain variants and novel interactions. Otherwise include all variants in family PPO.
5. **Share training, then specialize.** Sample a variant and an opponent for each game. Train one network across the family, then copy its weights for short individual PPO runs on each finalist **and the unchanged parent**. Give the parent comparable exposure during shared training and the same individual budget afterwards.
6. **Select and archive.** Compare finalists with the parent on paired deals. Also keep lists with complementary matchup profiles. Two lists averaging 55% may beat very different opponents. Retain a parent when the gain is uncertain, then mutate survivors while budget remains.

Opposing pilots may improve against candidates between generations. Keep a frozen reference pool for comparisons across generations and an independent pool for final confirmation. If the reference changes, reassess parents and archived lists before comparing them. Testing finalists against opponents trained to counter them can reveal weaknesses in the original pool.

## First experiment · measuring transfer

### Prepare lists and controls

Start with a pilot trained on Flygon EX against the field. Repeat on other families later. Fix parent list P, its checkpoint, the clone that initialized it, opponents and weights before generating variants. Keep evaluation variants out of the parent’s pretraining.

Distance between two 60-card lists counts replaced copies. For copy counts cᵢ of printing i, it is $d(P,D)=\tfrac12\sum_i |c_i(P)-c_i(D)|$. Removing two copies and adding two gives d = 2. At equal distance, separate ratio changes, familiar cards absent from the parent and novel interactions. Flag cards whose embeddings have never been trained separately.

| Arm | List played | Initialization | Question |
| --- | --- | --- | --- |
| Parent control | Unchanged P | P’s checkpoint | What does extra PPO alone buy? |
| Inheritance | Each variant D | Same checkpoint of P | How strong is the variant immediately and after adaptation? |
| Clone control | Same D | Shared clone before P’s PPO | What transfers from parent PPO at equal additional budget? |
| Shared training | P and the same variants | Same checkpoint of P | Does joint PPO recover the right lists at equal total budget? |

For full cost estimates, include parent preparation and record how many descendants reuse it. The clone control measures the contribution of parent PPO beyond imitation. A random start would answer a separate question.

### Trace curves without eliminating variants

Exploratory grid from the initial proposal, **uncalibrated**. Each cell will contain a weighted score and its uncertainty across several lists and seeds. Point 0 precedes any update. For each run, save intermediate checkpoints along a single training trajectory.

| Cards replaced | 0 it. | 50 it. | 100 it. | 200 it. | 500 it. |
| --- | --- | --- | --- | --- | --- |
| 0 (parent) | — | — | — | — | — |
| 1 | — | — | — | — | — |
| 2 | — | — | — | — | — |
| 4 | — | — | — | — | — |
| 8 | — | — | — | — | — |
| 12 | — | — | — | — | — |

- For each nonzero distance, draw several lists per feasible change type. Repeat with multiple PPO seeds. **Reach the last checkpoint even for initially weak lists** to measure false rejections. Reserve other families or variants to validate the chosen selection rule.
- Fix training opponents, matchup sampling, architecture, optimizer and learning rate schedule. Restart Adam for each arm. To isolate initialization, the proposed control sets KL anchor weight to 0 in all arms. Otherwise each checkpoint also imposes a different reference. Test anchoring separately.
- Log actual candidate decisions used for learning, games and time per stage. For shared PPO, first match the **total decision budget** of the individual runs combined, then measure the cost of recovering their ranking. Report exposure per variant. Equal iteration counts in shared and individual runs need not give equal exposure.

### Compare lists under matched conditions

For each opponent, balance seats and play order. Within each pair, the candidate keeps its seat and the opposing policy and list stay fixed. Align common cards in matching slots before applying the same permutation to the 60 cards. Preserve the real impact of mulligans. A common seed no longer guarantees identical draws once the trajectories consume different random numbers.

Compute the score difference within pairs, then the weighted mean across opposing decks. Estimate uncertainty by paired bootstrap, keeping both play orders of a deal together and stratifying by opponent. For aggregate curves, also resample variants and training seeds. Separate training, selection and confirmation seeds. Only consult the confirmation pool once lists and budgets have been selected.

### What should the measurements decide?

Let Sₜ(D) be the score of D after adapting from P and Cₜ(D) the score of the same list starting from the clone, both at budget t.

| Measure | Use |
| --- | --- |
| Sₜ(D) − Sₜ(P) | Advantage over a parent that kept learning |
| Sₜ(D) − Cₜ(D) | Gain from inheritance at equal budget. Also compare decisions needed to reach a common target fixed before testing |
| Sₜ(D) − S₀(D) | Improvement on this list. It can be large while the parent remains stronger |
| Initial vs. final rank | Compute Spearman correlation and the fraction of top finalists each early filter would have retained |
| Best finalist’s score minus best filter survivor’s score, both at the final budget | Loss from early filtering in score points |

For example, if D goes from 46 to 62% and P from 53 to 55%, D gains 16 points and finishes 7 points ahead of P. These fictional scores illustrate the risk of dropping D at iteration 0. If curves are still rising at the last checkpoint, extend a subset of runs before drawing conclusions about their ceiling.

Choose the earliest stage that retains strong variants at acceptable cost on validation data. If group mutations need more time, give them a dedicated exploration budget. If shared training erases their gains, specialize earlier. Population sizes, thresholds, exploration quotas, acceptable loss and budgets remain open until measured.

## Cost and integration with the repository

**Worked example for one family and generation.** Shortlist 20 out of 100 variants, share 500 iterations with the parent, then give 200 iterations to each of four finalists and the parent. This totals 500 + 5 × 200 = 1,500 iterations. At the reported rate of 24 h for 6,000 iterations, or 14.4 s per iteration, that would mean **6 h of PPO** at unchanged throughput. The counts are illustrative. Add evaluations, pilot preparation and any opponent training. Throughput may change when only the candidate contributes decisions.

- The [engine](../ptcg_rl/engine/game.py) accepts two in-memory Deck objects. On the Flygon branch with 44 distinct cards, including 17 Trainers, replacing one Trainer with another while limiting each Trainer to four copies yielded 142 Absolutions and 184 Flygon EX variants. One random game per variant against each original list completed without error across 652 games and 129,142 encoded decisions. This technical check establishes neither playing strength nor full deck legality.
- Adapt [list resolution](../ptcg_rl/engine/decks.py) and [Greedy profiles](../ptcg_rl/decks/__init__.py) for temporary variants. Keep experimental lists in the run directory. Only selected lists would enter the catalog.
- Use [train.init](../configs/README.md) with a fresh directory and explicit matchups for each adaptation branch. Reserve resume for interrupted runs. The [collector](../ptcg_rl/rl/workers.py) keeps both sides during self-play. In the controlled experiment, train the candidate against frozen pilots and keep only its decisions. To train two networks in parallel, assign each trajectory to its pilot.
- Record ancestry, lists, checkpoints and vocabulary, seeds, pool, weights, decisions by role, paired results and stage timings. Deliver curves by distance, the score matrix and replayable games showing discovered combinations.

## Related work

[Team bono’s Pokémon TCG report](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1786002125496) describes 18 revisions with transfer and reports about 300 iterations per adaptation versus 800–1,200 from scratch. Its iteration sizes and engine differ from ours. [MAP-Elites for Hearthstone](https://arxiv.org/abs/1904.10656) motivates the archive of diverse strategies. A [learned surrogate](https://arxiv.org/abs/2112.03534) could later propose variants if simulation becomes the bottleneck. Played games remain the final measure.
