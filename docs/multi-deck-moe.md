# Can one model master several decks?

**English** / [Français](multi-deck-moe.fr.md)

**Research proposal.** We want one model to pilot an unfamiliar list and discover combinations specific to a matchup. The first proposed test compares a mixture of experts (MoE) with a similarly sized dense network. Each variant uses **one multi-deck cloning run followed by one PPO run**. The MoE still needs to be implemented. We know the model sizes and have yet to measure playing strength.

## A combination that never appears in mirrors

Absolutions has one Prize left, two Eevee ready to evolve and both Jolteon ex and Espeon ex in hand. The opponent’s Benched Flygon ex has 40 damage. Evolve one Eevee into Jolteon ex and use *Evolutionary Thunder*. Flygon now has 50 damage. Evolve the other Eevee into Espeon ex and use *Devo Flash* to return Flygon to hand.

| How Flygon entered play | Pokémon left after devolution | Engine result |
| --- | --- | --- |
| Rare Candy directly on Trapinch δ | Trapinch δ, 50 HP | Knockout, final Prize and victory |
| Evolution through Vibrava δ | Vibrava δ, 80 HP | 30 HP left, play continues |

These two hand-built positions check [devolution](../ptcg_rl/engine/cards/ex10_unseen_forces.py) after [Jolteon’s 10 damage](../ptcg_rl/engine/cards/ex11_delta_species.py). They establish the mechanics only. To test whether a policy finds the combination, let it play from **before the first evolution** without revealing the sequence. Against Vibrava, the line may still be useful even though it does not win immediately.

Absolutions has to spot the opportunity. Flygon has to anticipate the risk when deciding how to evolve. Measure A → B and B → A separately, where A → B means “I pilot A against B”. With 20 decks, there are 20 mirrors and 190 distinct non-mirror pairs, giving 20 + 2 × 190 = **400 perspectives**. One self-play game supplies both trajectories.

## How many cloning runs do we need?

Behavior cloning learns to imitate a teacher’s decisions. PPO then refines the policy using game outcomes. The number of clones depends on the training recipe.

| Recipe | Initialization | Subsequent training |
| --- | --- | --- |
| [Current dense generalist](../configs/absolutions-flygon.json) | One Greedy clone across the four ordered pairs | One joint PPO run |
| [Current mirror teachers](../configs/mirrors.md) | One clone and one PPO run per missing teacher. Supplied checkpoints are reused | Joint distillation of action distributions, then PPO on all pairs |
| Proposed per-deck specialists | One shared clone, then a checkpoint copy per deck via `train.init` | One PPO run per deck against varied opponents. Optional distillation back into one model |
| Proposed MoE | One shared clone that also trains the router and experts | One joint PPO run and one model to distribute |

**Check which decisions train the specialist.** The [collector](../ptcg_rl/rl/workers.py) records both sides in self-play. Filtering to A → B rows still includes B’s decisions. To specialize in A, train against frozen opponents and keep only A’s decisions, or change collection to assign each trajectory to its own specialist. Shared cloning saves initialization work. The data still needs to cover the decks.

## How experts share a decision

The [current Transformer](../ptcg_rl/rl/network.py) encodes the position from the acting player’s perspective. One small dense network (MLP) scores each legal option. If two tasks’ gradients on shared weights have a negative dot product, a small descent step on one can increase the other’s loss. We have yet to measure this interference here. Uneven exposure to decisions could also explain a performance gap.

The proposed variant keeps the encoder and value head. It replaces the scoring MLP with several MLPs and a linear router. Experts are internal modules trained together. Their count is independent of the number of decks.

1. The Transformer computes a single summary $h$ of the position and decision. The two players’ zones are distinct and decklists are public in the [observation model](../ptcg_rl/engine/observe.py).
2. The router computes $w = \mathrm{softmax}(W h + b)$ once per decision. It uses this context without requiring a deck ID. An unfamiliar deck made from known cards can reuse the experts. An unseen card effect poses an additional representation problem.
3. Each expert $i$ scores every option $a$ given the summary and option representation $x_a$. Combine the **logits** before normalizing over legal options.

$$
z(a) = \sum_{i=1}^{K} w_i f_i(h, x_a)
\qquad
\pi(a) = \frac{\exp z(a)}{\sum_{a' \in A_{\mathrm{legal}}} \exp z(a')}
$$

**Illustrative example.** Two experts receive weights of 0.75 and 0.25. They give action A scores of 2 and 0, and B scores of 0 and 2. The combined logits are 1.5 and 0.5. If A and B are the only options, the probability of A is $1/(1+e^{-1}) \approx 73.1\%$.

The loss gradient with respect to expert $i$’s score is $w_i$ times the gradient with respect to the combined logit. Experts with larger weights receive a stronger signal. The router may learn to recognize a game phase, a mechanic or simply a deck. All experts could also learn the same behavior.

This mixture computes every score. *Top-k* routing would use a subset of experts. [Slot-based Soft MoE](https://arxiv.org/abs/2308.00951) mixes tokens before sending them to experts. These mechanisms differ in cost and gradients. [Reusing a dense clone](https://arxiv.org/abs/2212.05055) would also require handling initial symmetry. With identical copies and uniform weights, experts receive identical gradients and the router cannot tell them apart.

## What published experiments show

| Study | Finding and limitation for this project |
| --- | --- |
| [VGC-Bench, Tables 3 and 4](https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/angliss2026vgc.pdf) | In the Pokémon video game, the 64-team model wins 30.2% against the specialist on the shared team and 66.9% on unseen teams. The tests measure distinct abilities. |
| [Pokémon TCG, report from the team ranked 14th on Kaggle](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1785817601057) | One clone initializes 16 archetype experts. Further specialization on Slowking raises mean win rate against the pool from 48% to 76%. Extra compute and specialization vary together. |
| [Obando-Ceron et al., ICML 2024](https://arxiv.org/pdf/2402.08609) | On Atari, Soft MoE uses extra capacity more effectively than some wider dense alternatives. The authors use DQN and Rainbow. |
| [Mixture of Experts in a Mixture of RL Settings, Tables 14–16](https://rlj.cs.umass.edu/2024/papers/RLJ_RLC_2024_130.pdf) | With PPO on three MinAtar games, normalized scores averaged over ten seeds are 0.63 for the dense baseline, 0.60 for final-layer Soft MoE and 0.72 for full-network experts. Sharing the backbone may limit gains. |
| [Alpha-Kitten, preprint, Table 9](https://arxiv.org/pdf/2611.40291) | Against a random opponent, moving from the top expert to the top two changes only 1.33–2.72% of moves despite phase-dependent routing. This comparison lacks a size-matched dense control. |

## Proposed experiment

| Variant | Change | Parameters | Question |
| --- | --- | ---: | --- |
| A | Current network | 725,762 | How strong is the baseline? |
| B | Widen the scoring MLP from 128 to 512 hidden units | 824,834 | Is capacity alone enough? |
| C | Four 128-unit scoring MLPs with logit mixing | 825,353 | What does routing add at a similar size to B? |
| D | Experts in the last Transformer block | To be sized | Should specialization start earlier in the representation? |

**Where the numbers come from.** With the Flygon branch vocabulary at commit `34f4918`, the default network has 725,762 parameters, including 33,025 for scoring (256 → 128 → 1). B replaces this MLP with 256 → 512 → 1. C adds three MLPs and a router with 128 inputs and four outputs, giving 725,762 + 3 × 33,025 + 129 × 4. The 519-parameter difference between B and C says little about throughput. Four experts are an uncalibrated example. Expert count, routing location and any load-balancing penalty remain open.

### Protocol and decision criteria

1. **Isolate architecture.** Reuse the same Greedy games and game-level split, then match seeds, opponents, anchor settings and PPO decision budgets. Use separate output paths. Also compare at equal compute time and report collection throughput. PPO trajectories diverge as soon as policies differ.
2. **Separate imitation from wins.** Track agreement with Greedy and decision counts by role, then evaluate against frozen opponents before PPO and throughout training. [Clone validation](../ptcg_rl/rl/clone.py) groups by the recorded game pair and mixes seats. Role-specific metrics need the acting player.
3. **Measure room to improve.** For A → B, subtract the generalist’s score from the specialist’s score while piloting the same A against the same B opponent on identical deals. Count a win as 1 and a draw as 0.5 as in the project’s duels. Report the gap in percentage points with uncertainty across paired deals and several training seeds. Repeat for B → A. A strong pilot can still score below 50% in an unfavorable matchup.
4. **Test transfer.** With two decks, train on mirrors alone and reserve both directions of the cross-deck matchup. With more decks, hold out both directions of a pair while retaining each deck elsewhere, then hold out an entire deck in both roles. Exclude held-out data from cloning, PPO and checkpoint selection.
5. **Verify specialization.** Measure routing weights by role and decision type, expert disagreements and the effect of uniform routing at evaluation. Also test conversion of winning opportunities like the Flygon position. Separate how often opportunities occur from how reliably the policy converts them.

We would favor C if it improves on B at comparable cost while preserving transfer. If B performs as well, it simplifies inference. If both miss the same rare combinations, first check whether the agent reaches those positions and explores the relevant sequences. See the [experiment guide](../configs/README.md) for available recipes.
