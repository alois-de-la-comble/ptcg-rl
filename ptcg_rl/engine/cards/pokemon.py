"""Attacks and Poké-Powers of the Absolutions deck's Pokémon.

Attacks that only do their printed damage (Rear Kick, Hydrosplash, Super Psy Bolt,
Sky-high Claws) need no entry. Poké-Bodies that change costs or attacks
(Rage Aura, Star Light, Versatile) live in Game.attack_cost / available_attacks.
"""

from __future__ import annotations

from ..energy import provides_type
from ..registry import attack, on_bench_from_hand, on_evolve_from_hand

# ---------------------------------------------------------------- attacks


def _choose_opponent_pokemon(attack_context, attack_name: str):
    """The attacking player chooses 1 of the opponent's Pokémon (Active or Benched) for `attack_name`."""
    prompt = f"{attack_name}: choose 1 of your opponent's Pokémon"
    return attack_context.game.choose_slot(attack_context.player.index, attack_context.opponent.in_play(), prompt, source=attack_name)


@attack("Eevee", "Call for Family")
def call_for_family(attack_context):
    game, player = attack_context.game, attack_context.player
    if len(player.bench) >= game.bench_limit():
        return
    found = yield from game.search_deck(player, lambda card: card.definition.is_basic_pokemon, 1, "Call for Family: choose a Basic Pokémon", source="Call for Family")
    for card in found:
        yield from game.put_on_bench(player, card, from_hand=False)


@attack("Espeon ex", "Snap Tail")
def snap_tail(attack_context):
    target = yield from _choose_opponent_pokemon(attack_context, "Snap Tail")
    attack_context.damage(target, 30)


@attack("Espeon ex", "Psyloop")
def psyloop(attack_context):
    # Trainer cards the opponent has in play: their Stadium and their Supporter (only relevant
    # in theory: a Supporter is discarded at the end of its owner's turn). See docs/rulings.md.
    game, opponent = attack_context.game, attack_context.opponent
    trainer_count = len(opponent.supporter_zone)
    if game.stadium is not None and game.stadium.owner == opponent.index:
        trainer_count += 1
    attack_context.damage(attack_context.defender, 60 + 30 * trainer_count)


@attack("Jolteon ex", "Second Bite")
def second_bite(attack_context):
    attack_context.damage(attack_context.defender, 20 + 10 * attack_context.defender.counters)


@attack("Jolteon ex", "Thunder Blast")
def thunder_blast(attack_context):
    attack_context.damage(attack_context.defender, 70)
    attacker = attack_context.attacker
    lightning = [energy for energy in attacker.energies if provides_type(energy, attacker, "L")]
    if lightning:
        yield from attack_context.game.discard_attached_energy(
            attack_context.player, attacker, lightning, "Thunder Blast: discard a Lightning Energy", source="Thunder Blast"
        )


@attack("Vaporeon ex", "Fastwave")
def fastwave(attack_context):
    attack_context.damage(attack_context.defender, 40, ignore_resistance=True, ignore_effects=True)


@attack("Mew ex", "Power Move")
def power_move(attack_context):
    game, player, attacker = attack_context.game, attack_context.player, attack_context.attacker
    found = yield from game.search_deck(player, lambda card: card.definition.is_energy, 1, "Power Move: choose an Energy card to attach", source="Power Move")
    for energy in found:
        attacker.energies.append(energy)
        game.log_message(f"  {energy.name} attached to {attacker.name}")
    if player.bench and attacker is player.active:
        new_active = yield from game.choose_slot(
            player.index, list(player.bench), "Power Move: switch with a Benched Pokémon?", allow_none=True, none_label="Don't switch", source="Power Move"
        )
        if new_active is not None:
            game.switch(player, new_active)


@attack("Jirachi ex", "Shield Beam")
def shield_beam(attack_context):
    attack_context.damage(attack_context.defender, 30)
    attack_context.opponent.powers_locked_turn = attack_context.game.turn + 1


@attack("Rayquaza ex δ", "Special Circuit")
def special_circuit(attack_context):
    target = yield from _choose_opponent_pokemon(attack_context, "Special Circuit")
    attack_context.damage(target, 50 if target.definition.has_power_or_body else 30)


@attack("Absol ex", "Psychic Pulse")
def psychic_pulse(attack_context):
    attack_context.damage(attack_context.defender, 30)
    for benched in list(attack_context.opponent.bench):
        if benched.damage > 0:
            attack_context.damage(benched, 10)


@attack("Jolteon ★", "Agility")
def agility(attack_context):
    attack_context.damage(attack_context.defender, 40)
    if attack_context.game.flip("Agility"):
        attack_context.attacker.protected_turn = attack_context.game.turn + 1


@attack("Lickitung δ", "Lap Up")
def lap_up(attack_context):
    attack_context.game.draw(attack_context.player, 2)


@attack("Lickitung δ", "Delta Mind")
def delta_mind(attack_context):
    target = yield from _choose_opponent_pokemon(attack_context, "Delta Mind")
    attack_context.place_counters(target, 3 if target.definition.is_delta else 1)


@attack("Holon's Voltorb", "Thundershock")
def thundershock(attack_context):
    game, defender = attack_context.game, attack_context.defender
    attack_context.damage(defender, 10)
    if game.flip("Thundershock") and not game.is_protected(defender):
        defender.rotation = "paralyzed"
        game.log_message(f"  {defender.name} is Paralyzed")


@attack("Holon's Castform", "Delta Draw")
def delta_draw(attack_context):
    game, player = attack_context.game, attack_context.player
    maximum = min(sum(pokemon.definition.is_delta for pokemon in player.in_play()), len(player.deck))
    count = yield from game.choose_count(player.index, maximum, "Delta Draw: draw how many cards?", source="Delta Draw")
    game.draw(player, count)


# ---------------------------------------------------------------- Poké-Powers


@on_bench_from_hand("Absol ex")
def cursed_eyes(game, player, slot):
    opponent = game.opponent(player)
    damaged = [pokemon for pokemon in opponent.in_play() if pokemon.damage > 0]
    if not damaged or len(opponent.in_play()) < 2:
        return
    source = yield from game.choose_slot(
        player.index, damaged, "Cursed Eyes: move damage counters from", allow_none=True, none_label="Don't use Cursed Eyes", kind="use_power", source="Cursed Eyes"
    )
    if source is None:
        return
    destination = yield from game.choose_slot(
        player.index, [pokemon for pokemon in opponent.in_play() if pokemon is not source],
        "Cursed Eyes: move them to",
        source="Cursed Eyes",
        subject=game.position(source),
    )
    moved = min(3, source.counters)  # fewer than 3 counters: move all of them (compendium, Feb 2007)
    source.damage -= 10 * moved
    destination.damage += 10 * moved
    game.log_message(f"  Cursed Eyes moves {moved} counter(s) from {source.name} to {destination.name}")


@on_bench_from_hand("Jolteon ★")
def yellow_ray(game, player, slot):
    if not (yield from game.ask_use_power(player.index, "Yellow Ray", slot)):
        return
    for each_player in game.players:
        if each_player.active is not None:
            each_player.active.damage += 10
    game.log_message("  Yellow Ray: 1 damage counter on each Active Pokémon")


@on_evolve_from_hand("Jolteon ex")
def evolutionary_thunder(game, player, slot):
    if not (yield from game.ask_use_power(player.index, "Evolutionary Thunder", slot)):
        return
    for pokemon in game.opponent(player).in_play():
        pokemon.damage += 10
    game.log_message("  Evolutionary Thunder: 1 damage counter on each of the opponent's Pokémon")


@on_evolve_from_hand("Espeon ex")
def devo_flash(game, player, slot):
    opponent = game.opponent(player)
    targets = [pokemon for pokemon in opponent.bench if pokemon.is_evolved]
    if not targets:
        return
    target = yield from game.choose_slot(
        player.index,
        targets,
        "Devo Flash: devolve 1 of your opponent's Benched Pokémon",
        allow_none=True,
        none_label="Don't use Devo Flash",
        kind="use_power",
        source="Devo Flash",
    )
    if target is None:
        return
    card = target.stack.pop()
    game.add_to_hand(opponent, [card])
    game.log_message(f"  Devo Flash returns {card.name} to P{opponent.index}'s hand")


@on_evolve_from_hand("Vaporeon ex")
def evolutionary_swirl(game, player, slot):
    if not (yield from game.ask_use_power(player.index, "Evolutionary Swirl", slot)):
        return
    opponent = game.opponent(player)
    opponent.deck.extend(opponent.hand)
    opponent.hand.clear()
    game.shuffle(opponent)
    count = yield from game.choose_count(opponent.index, min(4, len(opponent.deck)), "Evolutionary Swirl: draw up to 4 cards", source="Evolutionary Swirl")
    game.draw(opponent, count)
