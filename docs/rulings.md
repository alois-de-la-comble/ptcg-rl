# Rulings applied by the engine

**English** / [Français](rulings.fr.md)

Sources: [PTCG Legends, Rules by Era (2007-2010)](https://www.ptcglegends.com/rules-by-era) and the [EX-era compendium](https://compendium.pokegym.net/compendium-ex.html) (last updated Feb 2008). Points the compendium does not cover were settled for this project (28/11/2026).

## General rules

| Point | Applied | Source |
|---|---|---|
| First turn | The first player draws, can attack, but can play no Trainer card (Item, Supporter, Stadium). | Rules by Era 2007-2010; compendium, *Starting the Game* (May 2007) |
| Evolution | No evolving on a player's own first turn, or a Pokémon put into play that turn. | Standard rule |
| Mulligan | The opponent may draw up to 1 card per mulligan (choice 0..n), before placing Pokémon. | Rules by Era |
| Setup | Pokémon are placed face down: `observe()` hides the opponent's during setup. | Standard rule |
| Deck lists | Open: each player knows the other's deck and its 60 cards (`observe()` gives the deck name and, as unseen cards, the full list). Tournament lists of the era are public. | Project choice |
| Weakness / Resistance | As printed (×2, −30); not applied to the Bench. | Rules by Era |
| Simultaneous win | The player meeting more win conditions wins; on a tie the game is a **draw** (Sudden Death is not simulated). | Compendium, *Win States* (Mar 2005) |
| Turn limit | 200 turns → draw. Safety net for RL; never reached in practice (deck out comes first). | Engine choice |
| Effects of attacks | Cleared when the Pokémon evolves, retreats or is switched to the Bench. | Standard rule |
| Paralysis | Removed during the Checkup after its owner's turn. | Standard rule |
| Activated Poké-Powers | Used from the main phase, once per turn per Pokémon, not while the Pokémon has a Special Condition, nor during a Shield Beam lock. A Pokémon that evolves is a new Pokémon: it may use its new Poké-Power the turn it evolves, even if its previous stage used one. Retreating or being switched does not give a second use. | Rules by Era; compendium, *Poké-Powers* |
| Effects until the opponent's next turn | An effect on a Pokémon "during your opponent's next turn" (Agility, can't retreat, can't attack) applies during that turn only, and ends early when the Pokémon evolves or leaves the Active Spot. | Standard rule |

## Cards

| Card | Applied | Source |
|---|---|---|
| Absol ex — Cursed Eyes | With fewer than 3 counters, moves all of them. Destination: any other Pokémon of the opponent. | Compendium (Feb 2007) |
| Espeon ex — Psyloop | Counts the opponent's Trainer cards in play: their Stadium and their Supporter. Your own Stadium does not count. | Compendium (Sep 2005); Supporters by inference |
| Jolteon ex — Thunder Blast | Can discard any attached card currently providing Lightning (basic, Multi Energy, Holon's Castform). In that era, a Rainbow/Multi Energy can be discarded for "discard a Fire Energy card"; only the wording "basic Fire Energy" excludes it. The distinction "Energy card" vs "Energy" came later. | WotC chat (2001) and compendium entries on [Rainbow Energy](https://compendium.pokegym.net/category/6-energy/rainbow-energy/) and Multi Energy (Dec 2003) |
| Darkness Energy (EX Emerald) | A Special Energy providing Darkness. Each Darkness Energy card attached to a Darkness Pokémon (or one with "Dark" in its name) adds 10 damage to the Active Pokémon, before Weakness and Resistance, only if the attack does damage. Never to the Bench. It makes Multi Energy provide Colorless. (The card data had it as a basic Energy.) | Card text; compendium (Sep 2003, Jun 2005) |
| Multi Energy | Provides Colorless if another Special Energy is attached, including a second Multi Energy (they cancel each other). | Compendium (Sep 2003) |
| Mew ex — Versatile | Copies the attacks of every Pokémon in play (both sides, Bench included). Gets no cost reduction from the original's Poké-Body (Rage Aura, Star Light). Effects naming the original apply to Mew ex (Thunder Blast discards from Mew; Agility protects Mew). | Compendium (2006-2007) for the Body; the rest a project choice |
| Holon's Castform / Voltorb as energy | Counts as the turn's energy attachment. Back in hand (Super Scoop Up), it is a Pokémon again. | Project choice |
| Super Scoop Up | The Active can be returned only if there is a Benched Pokémon to replace it. Technically legal (you would lose), but forbidden here: a move that is always bad. | Project choice |
| Windstorm | Playable only if there is a card to discard (here: a Stadium). | Compendium (Sep 2006) |
| Giant Stump | Each player chooses their own discarded Pokémon, the one who played it first. Discarded ≠ Knocked Out: no prizes. A full 3-slot Bench blocks playing Basics. | Compendium (Feb 2006) |
| Holon Scientist | Playable only if, after discarding, you would draw at least 1 card. | Compendium (Jan 2007) |
| Jirachi ex — Shield Beam | Also blocks Poké-Powers triggered on play (Cursed Eyes, Evolutionary Thunder…). | Card text ("can't use any Poké-Powers") |
| Holon's Castform | Has no δ: it does not count for Delta Draw / Holon Adventurer. | Card image |
| Deck searches | You may always "find nothing" (hidden zone). | Standard rule |
