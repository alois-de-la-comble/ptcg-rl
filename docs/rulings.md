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
| Weakness / Resistance | Check every printed type against the attacker. A matching weakness doubles the damage once. A matching resistance subtracts its printed amount (−30 in this pool). Neither applies to the Bench. | Rules by Era |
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

## Flygon EX, DX–DP

Use the printings in [the deck list](decks/flygon_ex.md). The [later errata](https://assets.pokemon.com/assets/cms/pdf/tcg/tcg_errata.pdf) for Rare Candy and PlusPower do not apply here. Direct access to the EX compendium was unavailable during this pass. The linked discussions reproduce the relevant Rules Team answers. Other entries follow the original card text in [the set data](https://github.com/PokemonTCG/pokemon-tcg-data/tree/master/cards/en) or state the simulator convention.

| Cards | Ruling |
|---|---|
| Rare Candy | A legal Basic and an evolution in hand are required. A Basic played this turn can evolve immediately to Stage 1 or 2, including on game turn two. Game turn one still bans Trainers. This counts as evolving from hand, consumes the evolution for that turn and triggers Emerge Charge. See the [2003–06 rulings](https://www.pokebeach.com/forums/threads/rare-candy-and-wallys-training-read-before-asking.11094/). The δ marker is not part of the species name. |
| Flygon ex, React Energy | Emerge Charge can stop after zero, one or two Energy cards from the discard. It does not use the normal attachment. Reactive Blast checks its cost before the player chooses how many React cards to discard. |
| Rainbow Energy, Boost Energy | Rainbow puts a counter on its recipient only when attached from hand. Boost supplies three Colorless, prevents normal retreat and leaves at turn end. It requires an evolved recipient and falls off immediately on moving or devolving to a Basic. See the [Boost ruling](https://www.pokebeach.com/forums/threads/double-rainbow-energy.8013/). Switching remains legal. |
| Trapinch δ, Vibrava δ, Nidoran ♀ δ | Big Bite prevents retreat, Tail Whip on heads prevents attacks. Both last through the opponent's next turn unless cleared earlier. Knock Away gains 10 on heads. |
| Nidoqueen δ, Holon's Magnemite | Invitation reveals a Pokémon. Vengeance counts each Pokémon card in the discard, including Holon's Castform and Magnemite, to a maximum of six. They are Special Energy only while attached. Linear Attack may hit either the Active or a Benched Pokémon. |
| Magcargo, Slugma | Smooth Over shuffles before placing the chosen card on top. Only the player searching sees the card. Any later shuffle clears the knowledge. Knock Over can remove either player's Stadium. Collect draws one. |
| Holon Farmer | Discard first. Recover as many as possible in each category, up to three Pokémon and three basic Energy. The cost card is eligible. See the [December 2005 ruling](https://www.pokebeach.com/forums/threads/holon-farmer.55/). In the simulator the play must be able to recover at least one card. |
| Holon Researcher, TV Reporter | Researcher discards before searching for Metal Energy or a δ Pokémon. Reporter draws before discarding, so any of the draws can pay the discard. |
| PlusPower | Attach to any one of the player's Pokémon. Each copy adds 10 to attack damage against the Active before Weakness and Resistance. It travels with the Pokémon and expires at turn end. It does not modify counter placement. |
| Warp Point, Switch | Each side with a Bench switches, opponent first, with that side choosing. Warp Point requires at least one Bench. Switch requires the user's Bench. Neither consumes a retreat. |
