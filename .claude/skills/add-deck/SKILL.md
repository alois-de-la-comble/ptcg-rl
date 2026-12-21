---
name: add-deck
description: Add a tournament deck to ptcg-rl from a decklist, or resume a partial implementation. Covers card import, historical rulings, engine tests, observations, vocabulary, playtesting and the handoff to greedy strategy design.
---

# Add a deck

Read [Adding a deck](../../../docs/adding-a-deck.md) from this worktree. Run commands at its Git root. Use the deck journal in `docs/decks/` to resume from the first unverified step.

1. Check the original list, card printings and counts. Identify the cards and interactions missing from the current pool.
2. Document format-specific rulings, write a failing test for each new effect, then implement the effect in its set module.
3. Check public and private observations, replay and encoder compatibility. Run the relevant tests and fuzz the mirror and both seat orders against each existing deck.
4. Provide a reproducible browser game for human review. Keep results from automated checks and human games separate.
5. Present strategic choices before encoding them. Distinguish user decisions, game rules, measurements and uncalibrated assumptions. State the affected choices, alternatives, numerical values, trade-offs and how to test them. If the user is preparing scores, leave those settings alone and continue independent work.

**When greedy loses by deck out, diagnose the attack plan first.** Find where the deck attacked too infrequently or failed to prepare an attacker. Replay the relevant turns. Do not infer that the board penalty for a nearly empty deck is too small or increase it to compensate.

Report which steps are verified, which are open and where to find the journal. A playable deck can still lack a greedy profile or a validated matchup.
