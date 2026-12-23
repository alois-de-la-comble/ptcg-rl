# Adding a deck

**English** / [Français](adding-a-deck.fr.md)

This first pass covers the route from an exported list to a playable deck and the handoff to strategy design. The [Flygon EX journal](decks/flygon_ex.md) records the first run, including failed lookups, test results and open work. Use the deck's own tournament format and sources.

## 1. Identify the list and the missing cards

Work from the Git root of the intended worktree. Check `git status --short --branch` before editing. Save the original export as `docs/decks/<deck_id>.txt` and start `docs/decks/<deck_id>.md` with the player, event, format, source and a table of card counts and effects. Record decisions, commands, results, elapsed time and open questions as you go.

Use lowercase identifiers with underscores. In the following commands, set `deck` to the new ID. You can run this read-only inventory on `flygon_ex` to check the workflow.

```bash
deck=flygon_ex
uv run python - "$deck" <<'PY'
import json
import sys
from pathlib import Path
from ptcg_rl.cardpool import CARDS_FILE, parse_decklist

entries = parse_decklist(Path(f"docs/decks/{sys.argv[1]}.txt").read_text())
pool = json.loads(CARDS_FILE.read_text())
ids = {entry.card_id for entry in entries}
print(sum(entry.count for entry in entries), "cards,", len(ids), "printings")
print("Missing printings", sorted(ids - pool.keys()))
PY
```

The parser checks the 60-card total. Match each row by set and collector number. Preserve the export order because the same shuffle seed applied to a reordered list changes the opening hand. Compare existing cards' interactions with the new cards even if the missing list is empty.

## 2. Import and verify

For a new deck, replace the example `deck` value and set `title`, `player`, `event`, `format` and `source` from the tournament record. The importer writes the pool, deck and vocabulary. It also tries to cache images locally in the ignored `data/images/` directory.

```bash
uv run python scripts/add_deck_cards.py "docs/decks/$deck.txt" \
  --name "$deck" --title "$title" --player "$player" \
  --event "$event" --format "$format" --source "$source"
uv run pytest -q tests/test_cardpool.py tests/test_decks.py
```

- Check the ID, count, resolved pool name and row order in `data/decks/<deck_id>.json`. A second printing with the same name needs a distinct key, for example `--rename 'ex15-99=Eevee (DF)'`. Check evolution parent names, including δ suffixes.
- For an existing deck, compare the export with the saved data before considering an overwrite. If the API fails, first inspect which files changed. For Flygon, we passed verified records keyed by printing ID to `ptcg_rl.cardpool.add_deck(..., fetch=...)`, supplied set metadata and called `save`. Record the alternative source and discrepancies. Keep importer fixtures independent of the growing live pool.
- Run `uv run pytest -q tests/test_card_coverage.py` to inventory missing rules, models and values. Track each gap separately. A profile still awaiting scores should remain visibly incomplete.

## 3. Decide the rules before coding

Read the actual printing and the rulings for the event's era. Add a row in [Rulings](rulings.md) for each ambiguity. Include a source, its date if known and a concrete consequence. Identify indirect reports and simulator conventions explicitly. If sources conflict, explain the alternatives and which games each interpretation would change.

For each effect, identify its trigger, cost, eligible targets, chooser, optional choices, visibility, timing, expiry and interaction with existing effects. Rare Candy in the Flygon list illustrates why the era matters. A freshly benched Basic can evolve on game turn two, and evolving Flygon ex from hand triggers Emerge Charge. Warp Point illustrates why the current player and the player answering a question can differ.

## 4. Test one effect at a time

Build a minimal legal position in `tests/cards/test_<set>.py`. Use `tests/helpers.py` to take real cards from the correct deck. The existing `game` fixture in `tests/cards/conftest.py` creates a Flygon mirror. Supply a fixture for the intended decks. Before implementing a rule, reproduce the missing behavior and check why the test failed.

```bash
uv run pytest -q tests/cards/test_ex13.py -k candy
```

Follow [the Rare Candy tests](../tests/cards/test_ex13.py) and [the set module](../ptcg_rl/engine/cards/ex13_holon_phantoms.py) as a worked example. Test both a legal play and a blocked or skipped choice. The engine resolves a single option automatically. Keep another legal action available when inspecting state before end-of-turn cleanup.

- Register effects in `ptcg_rl/engine/cards/<set>.py`. Import new set modules in that package's `__init__.py`. Extend the generic hooks in `engine/registry.py` only when the effect requires it. Keep card names out of the engine core.
- Check card conservation through temporary zones, attachment, switching, evolution, devolution and discard. A Pokémon used as Energy can become a Pokémon again in the discard. Test all affected zones.
- Preserve deterministic option order. Use the game's RNG for shuffles and flips. Check both players' observations at decisions that reveal or hide information.

## 5. Check observations and compatibility

Trace new state through `engine/observe.py`, the web session, replay frames, the heuristic position and `rl/encode.py`. For a private top card, test the owner's next draw, the opponent's view, shuffle invalidation and replay labels. A public discard choice should carry the card and zone.

```bash
uv run python -m ptcg_rl.rl.vocab
uv run pytest -q tests/cards tests/test_rl.py tests/test_golden.py
node --check ptcg_rl/web/static/app.js
```

Regenerate the vocabulary after registering attachments, including dual-use Pokémon and attached Trainers. Preserve existing indices. When adding a zone or token feature, test migration of old recordings and checkpoints, nonzero target pointers and padding. For intentional fingerprint changes, show that removing the added dimensions and reversing pointer shifts reproduces the old digests. Review recorded game changes separately and isolate any justified golden update in its own commit.

## 6. Exercise each matchup and hand off to a player

The Flygon plan used 100,000 random games per pairing. This example covers three pairings with one existing opponent. For more opponents, include both orders for each and multiply the number of pairings by the desired games per pairing. The script divides seeds among all supplied matchups. Check the printed error count and rerun failures with `--seed` and the same ordered matchup arguments.

```bash
other=absolutions
uv run python scripts/fuzz.py --games 300000 --workers 7 \
  --matchup "$deck:$deck" --matchup "$deck:$other" --matchup "$other:$deck"
uv run python scripts/play.py --deck "$deck" --agent-deck "$deck" --agent random --seed 62
```

Choose a seed that exposes a key interaction. Seed 62 opens with the Rare Candy line for the saved Flygon order. Record the human seat and both decks. The Flygon plan calls for about ten human games against random. Use Export on a suspect decision, replay it and turn each confirmed bug into a regression test. Automated replay checks and human play answer different questions.

## 7. Make strategy choices explicit

Share proposed decisions before implementing them. For each consequential choice, record the alternatives, numerical values and origin, a position where the move changes, and a way to compare outcomes. Label user choices, sourced rules, measured results and provisional estimates separately.

For example, one Rare Candy can serve either Trapinch or Nidoran. The engine spends it once. A forecast that values the two lines independently can overestimate the board. Compare the forecast with legal continuations for a hand holding one Candy, then two. This tests resource allocation separately from the value assigned to either attacker.

Use the [heuristic guide](heuristic.md) for the existing evaluation. Put shared card behavior in `ptcg_rl/heuristic/cards/` and deck-specific values in `ptcg_rl/decks/`. Evaluate choices from public observations. When a contributor is preparing scores, keep the score table and related bonuses open. Record any exploratory settings as provisional. Coverage checks that every card has a model and a value. Calibration requires separate measurements.

### Check the shared greedy rules

- Give the opponent a Knock Out and check promotion with a winning attachment in hand. Cover a mid-turn Knock Out from a power separately.
- Check an ordinary evolution before an attack or pass, a winning attack, and an Active that would lose damage by evolving. The shared preference can be disabled with `evolve_before_ending=0`.
- For a discard followed by a search into the hand, register the legal targets and limit with `@discard_search`. Test the projected hand and the actual picks, including prior selections, duplicate limits and known prizes. The search enumerates all legal combinations, so check the cost for larger search limits.
- Before cloning, [compare teacher planning depths](rl-memo.md#planning-depth-for-the-teacher) on shared observations and verify that the recorded action labels match the specified planner. Include at least one multi-action line from the new deck.

### Diagnose a deck out through the attack plan

When greedy runs out of cards, look back to the first turn it could have made progress towards a Knock Out. A deck out alone gives no reason to increase the board penalty for a nearly empty deck.

- **An attack was available.** Compare the chosen move with a damaging attack, including lines that require a retreat, Switch or an attachment first. Check actual damage after protection and other effects. Inspect which terms of Φ favored waiting or drawing.
- **No attacker was ready.** Trace earlier choices of Pokémon, evolutions, Energy attachments and switching cards. Identify the first decision that delayed the attack and replay an alternative from that position.

Record the position and the missed opportunity or missing resource. Check the proposed fix against that turn.

### Completion checks

Before marking a deck complete, check the journal, rules, tests, vocabulary, coverage, fuzz results, human feedback and greedy results for each pairing. The Flygon plan targets over 95% against random and a separate 2,000-game comparison against Absolutions. Report counts, seeds, seat swapping and uncertainty. Keep pilot runs separate from validation after tuning.

```bash
uv run pytest -q tests/test_card_coverage.py
uv run python scripts/simulate.py --games 2000 --agents greedy greedy --matchup "$deck:$other"
```
