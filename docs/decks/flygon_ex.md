# Flygon EX

**English** / [Français](flygon_ex.fr.md)

Steffen From, 2007 World Championships, Masters runner-up. The [decklist](flygon_ex.txt) follows the project's DX–DP plan and matches [Pokumon's tournament record](https://pokumon.com/2007-pokemon-world-championships/). The source link in the deck JSON is the original PTCG Legends reference. See [the rulings](../rulings.md) for the simulator decisions.

**Pokémon (22)**

| Qty | Card | What makes it tricky |
|---|---|---|
| 3 | Flygon ex (Legend Maker 87), Stage 2, 150 HP | **Emerge Charge**: when played from the hand to evolve, attach up to 2 Energy cards *from the discard pile*. The choice depends on exactly which Energy cards are there. **Reactive Blast** (L C, 40+): discard any number of React Energy from it, +30 each. Dragon Claw (G L C C C, 100). Weak to Colorless ×2. |
| 2 | Vibrava δ (Holon Phantoms 54) | Knock Away: coin flip for +10 |
| 4 | Trapinch δ (Holon Phantoms 84) | Big Bite: the Defending Pokémon can't retreat during the opponent's next turn |
| 2 | Nidoqueen δ (Dragon Frontiers 7), Stage 2, 100 HP | **Invitation**: activated Poké-Power, once per turn, search for a Basic Pokémon or an Evolution card, shown. **Vengeance** (C C C, 30+): +10 per Basic Pokémon and Evolution card in your discard, +60 at most. |
| 2 | Nidoran ♀ δ (Dragon Frontiers 56) | Tail Whip: on heads, the Defending Pokémon can't attack during the opponent's next turn. No Nidorina: Nidoqueen comes from Rare Candy. |
| 2 | Magcargo (Deoxys 20), Stage 1 | **Smooth Over**: activated Poké-Power, search the deck for any card and put it on top. The player knows their next draw, and the opponent doesn't. Knock Over: may discard the Stadium. |
| 2 | Slugma (Deoxys 74) | Collect: draw a card |
| 4 | Holon's Castform (Holon Phantoms 44) | Already in the engine (Pokémon or Special Energy) |
| 1 | Holon's Magnemite (Delta Species 70) | A Pokémon that can be attached as a Colorless Special Energy, like Holon's Voltorb. Linear Attack: 10 to any Pokémon. |

**Trainers (27)**

| Qty | Card | What makes it tricky |
|---|---|---|
| 3 | TV Reporter (Dragon Frontiers 82) | Draw 3, then discard 1 |
| 2 | Holon Mentor | Already in the engine |
| 1 | Holon Scientist | Already in the engine |
| 1 | Holon Adventurer | Already in the engine |
| 1 | Holon Farmer (Delta Species 91) | Discard 1; take 3 basic Energy and 3 Basic Pokémon or Evolution cards from the discard, put them on top of the deck, shuffle. A Holon Supporter, so Transceiver finds it. |
| 1 | Holon Researcher (Delta Species 95) | Discard 1; search a Metal Energy or a δ Basic Pokémon or Evolution card. A Holon Supporter. |
| 4 | Holon Transceiver | Already in the engine; now five Holon Supporters to choose from |
| 4 | Rare Candy (Holon Phantoms 90) | Basic → Stage 1 or Stage 2. Flygon ex's Emerge Charge triggers through Rare Candy (decided). |
| 3 | Windstorm | Already in the engine; Pokémon Tool cards don't exist yet, so it still only discards Stadiums |
| 2 | PlusPower (Diamond & Pearl 109) | **A Trainer attached to a Pokémon**: +10 to the Active, before Weakness and Resistance, discarded at the end of the turn. It is attached to the Pokémon, not placed next to the Active Spot: if that Pokémon retreats, PlusPower goes to the Bench with it. |
| 2 | Warp Point (Diamond & Pearl 116) | Both players switch their Active. **The opponent chooses** their new Active during our turn. |
| 1 | Switch (Diamond & Pearl 119) | Switch the Active |
| 2 | Giant Stump | Already in the engine |

**Energy (11)**

| Qty | Card | What makes it tricky |
|---|---|---|
| 4 | Boost Energy (Dragon Frontiers 87) | Only on an Evolved Pokémon; provides C C C; the Pokémon can't retreat; discarded at the end of the turn it was attached. With Emerge Charge, it fills Dragon Claw in one turn. |
| 3 | Rainbow Energy (Legend Maker 81) | Every type, 1 at a time; 1 damage counter on attach from the hand |
| 3 | React Energy (Legend Maker 82) | Colorless; fuels Reactive Blast |
| 1 | Lightning Energy | Basic |

## Implementation journal

### Deck and rulings · 20 December 2026

- The 60-card list has 26 distinct cards, eight already in the pool. The configured API returned HTTP 500. I called the same `ptcg_rl.cardpool.add_deck` and `save` used by `scripts/add_deck_cards.py`, supplying the 18 missing records from the [upstream JSON sets](https://github.com/PokemonTCG/pokemon-tcg-data/tree/master/cards/en) with their set metadata. No scans were downloaded.
- Ran `python -m ptcg_rl.rl.vocab`. Run this again after registering Pokémon used as Energy and attached Trainers.
- The EX compendium and the tournament page returned HTTP 403. I checked contemporary reproductions of the rulings and noted the sources in the rulings table. The timing exception for Rare Candy and the partial recovery rule for Holon Farmer matter in this list, which has just one basic Energy.
- Initial list and rulings took about four minutes.

### Engine and observations · 20 December 2026

- Wrote the set tests first and ran `python -m pytest -q tests/cards`. The original deck export now lives in `docs/decks/flygon_ex.txt`. The card importer tests use only the Absolutions pool as their starting point so that the 18 missing cards still exercise the fetch path.
- Added the evolution shortcut, normalized δ parent names, and separated attached Trainers from Energy. Emerge Charge and Holon Farmer identify the discard zone. A new test for Devo Flash keeps a legal main action available, because the engine automatically ends a turn with no other choices and discards Boost then.
- Smooth Over needs both the actual top card and a record of what the owner knows. Search, shuffle and draw update that record. A private choice must also be hidden from the web replay event, the selection and the trail.
- Ran `python -m ptcg_rl.rl.vocab`, `python -m pytest -q tests/test_rl.py` and `node --check ptcg_rl/web/static/app.js`. Added the known-top zone, attached-card counts and three slot flags. Older batches need their nonzero Pokémon pointers shifted by one. Older checkpoints ignore the extra flags and empty top zone.
- Verified all 200 previous encoder digests by reversing the zero padding and pointer shift. The refreshed fingerprints in `tests/golden/replays.json` should be committed separately at the end of Phase 4. Recorded moves and outcomes are unchanged.
- About five minutes for the initial effects and encoder, then about two minutes for the extra turn flags and compatibility checks.

### Robustness and browser · 20 December 2026

- Used `python scripts/fuzz.py --games 300000 --workers 7 --matchup flygon_ex:flygon_ex --matchup flygon_ex:absolutions --matchup absolutions:flygon_ex`. The script assigns each seed to one matchup, so this covers 100,000 per pairing. The first run finished in 713 seconds with no errors. The final deck order passed all 300,000 games again with zero errors in 1,058 seconds.
- Start a local mirror from the Flygon worktree with `PYTHONPATH=. python scripts/play.py --deck flygon_ex --agent-deck flygon_ex --agent random --seed 62 --port 8040`. Use the project environment. Seed 62 starts with Trapinch δ, Rare Candy, Flygon ex, Boost and React. The initial local server used `Session.new` and `serve` directly to avoid prefetching images.
- Checked the local state and export endpoints. In ten separate automated sessions with alternating seats, each export replayed to the same history and winner. Setup and checks took about a minute. Human play-testing is still open. Use Export on a suspect decision and add a regression test for each confirmed issue.

### First heuristic pass · 20 December 2026

- Added `ptcg_rl/decks/flygon_ex.py` and per-set models. The planner tries activated powers once per slot, considers both Stage 2 routes, and uses the actual discard for Vengeance and the attached React cards for Reactive Blast. Search powers earn future value while their user is likely to survive.
- Ran `python -m pytest -q tests/cards tests/test_card_coverage.py tests/test_decks.py`. The focused combo test wins from a freshly played Trapinch with Rare Candy, two Energy in the discard and Boost in hand. The cross-deck tests exercise both sides using public observations.
- Ran `python scripts/simulate.py --games 2 --workers 1 --agents greedy random --matchup flygon_ex:flygon_ex`. One loss by deck exhaustion. A separate fast-agent trace showed Rainbow damage accumulating on a lone Castform with a backup still in hand. Increased the value of a spare Basic, reduced the incentive to hoard Energy and penalized excessive drawing. Rechecked the opening seeds.
- About ten minutes for the first profile and models, including focused simulations. The agent approximates coin flips and the opponent’s Warp Point selection. No matchup-specific patch has been applied.

### Validation · 20 December 2026

- `OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m pytest -q --tb=short` passed all 254 tests in 369 seconds. The first run overlapped the turn-flag change and a worker loaded a different input width from the parent. Reran the suite in a fresh process. Vocabulary regeneration, JavaScript syntax, Python import and unused-name checks, and `git diff --check` passed.
- A pilot used `ptcg_rl.arena.play_match(["greedy", "random"], 20, workers=3, chunk_size=1, matchup=pair)` on seeds 0–19 with alternating seats. Greedy won 20/20 with Flygon against Flygon (100 seconds), 20/20 with Flygon against Absolutions (190 seconds), and 20/20 with Absolutions against Flygon (75 seconds). These are small samples. Recheck the 95% target over a larger sample after human play.
- Two full greedy-versus-greedy smoke games with a decision hook checking invariants finished without unhandled decisions. Each deck won once. After play-testing, run `python scripts/simulate.py --games 2000 --workers 7 --agents greedy greedy --matchup flygon_ex:absolutions` for the planned comparison.

### Profile review · 20 December 2026

- The owner set the opening Active scores to 7 for Slugma and 5 for Trapinch δ. Their base values in hand stay at 6 and 8. TV Reporter is worth 7 in hand.
- Replaced the unconditional 20 points for a backup with 2 points per δ Pokémon in play while Holon's Castform is Active. Only the top of each stack counts. The generic last-Pokémon risk still applies to every deck.
- The owner chose a single 6-point bonus for a complete combination in hand. Credit the Basic for a direct evolution or a matching Stage 2 plus Rare Candy. The implementation allocates direct evolutions first and shares the available Candies across the remaining pairs, prioritizing first copies before discounted duplicates. The existing bonus for an evolution with its predecessor in play remains available. This allocation concerns hand value only. The attack forecast still evaluates prospective evolution lines separately.
- Nidoqueen and Magcargo retain provisional search values of 10 and 8. Estimate surviving hits as the floor of (remaining HP minus one) divided by the strongest projected incoming damage. Add one opportunity unless the support is Active and the opponent acts first. Cap at three opportunities by default and discount by 0.5 per turn. With zero projected damage use the whole horizon. This approximates incoming damage to a Benched support as if it were Active.
- Per the owner's strategy, an opposing Active Jirachi ex cancels all future search value regardless of Energy or deck name. An unused power that is legal right now still counts. Only an actual Shield Beam disables powers in the game. The forward model now clears its lock at the end of the affected turn.

### Greedy playtest review

- In the superseded hand-only experiment, positions were replayed independently from the original history. At turn 3, Mentor discards Switch (60 hand points) instead of Vibrava δ (54). At turn 7 it discards a duplicate Boost Energy (72) instead of Nidoqueen δ (64.5). Both searches take Trapinch δ, Slugma and Nidoran ♀ δ. These are local decisions on the original positions. Taking a different action changes the subsequent game.
- At turns 9, 11 and 13, greedy evolves a Benched Trapinch δ into Vibrava δ before the original attack. The owner requested a shared default. The immediate win, damage and Stage 1 shortcut exceptions are heuristic choices. See the [turn plan](../heuristic.md#35-option-scores-for-behaviour-cloning).
- At turns 14 and 16 the missed win came from promoting Nidoran ♀ δ. Both counterfactuals now promote Flygon ex, attach Boost Energy and take two prizes with Dragon Claw for 200 damage. A separate Nidoqueen δ test covers a winning Vengeance after Boost Energy.
### Global Φ and Emerge Charge

- The owner chose planned Φ for Mentor and Researcher in all decks. Keep exhaustive search over legal picks. The hand term keeps its existing weight of 0.1.
- The owner chose provisional compensation of 4 points and a premium of 4 per recoverable Energy. Count 1 Boost, 3 React and 2 Rainbow or Lightning combined at most. Castform and Magnemite never count in the discard. The premium requires a used attachment or a legal replacement in the known hand. See the [board evaluation](../heuristic.md) for limitations.
- Replaying the original decisions with this profile, at turn 3 depth 1 discards Switch and depth 2 discards Boost. At turn 7 both discard Holon Researcher and keep Nidoqueen. The first Boost was already in the discard, so a second one adds no value. Both missed winning promotions still lead to Dragon Claw.
- A constructed Nidoqueen position with only Boost, Vibrava and Trapinch in hand exposes a remaining issue. After Invitation, attacking for 30 consumes the final Boost and reduces estimated future threats. Passing still wins under Φ even without the discard term. Track this situation when comparing planners and the general hand/board evaluation.
- On 21 discard decisions from two depth-2 Flygon mirror games starting at seed 2 × 10¹⁵, replayed with the 4-point compensation in both conditions, the additional 4-point premium changed five decisions. All five switched to discarding an Energy card. These are paired choices on the same positions, with no estimate of impact on game outcomes.
- [Compare the clones](../rl-memo.md#planning-depth-for-the-teacher) before selecting the teacher depth.
