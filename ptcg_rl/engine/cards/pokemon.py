"""Attacks and Poké-Powers of the Destiny deck's Pokémon.

Attacks that only do their printed damage (Rear Kick, Hydrosplash, Super Psy Bolt,
Sky-high Claws) need no entry. Poké-Bodies that change costs or attacks
(Rage Aura, Star Light, Versatile) live in Game.attack_cost / available_attacks.
"""

from __future__ import annotations

from ..energy import provides_type
from ..registry import attack, on_bench_from_hand, on_evolve_from_hand

# ---------------------------------------------------------------- attacks


@attack("Eevee", "Call for Family")
def call_for_family(ctx):
    g, me = ctx.g, ctx.me
    if len(me.bench) >= g.bench_limit():
        return
    found = yield from g.search_deck(me, lambda c: c.defn.is_basic_pokemon, 1, "Call for Family: choose a Basic Pokémon")
    for c in found:
        yield from g.put_on_bench(me, c, from_hand=False)


@attack("Espeon ex", "Snap Tail")
def snap_tail(ctx):
    t = yield from ctx.g.choose_slot(ctx.me.index, ctx.opp.in_play(), "Snap Tail: choose 1 of your opponent's Pokémon")
    ctx.damage(t, 30)


@attack("Espeon ex", "Psyloop")
def psyloop(ctx):
    # Trainer cards the opponent has in play: their Stadium and their Supporter (only relevant
    # in theory: a Supporter is discarded at the end of its owner's turn). See docs/rulings.md.
    n = len(ctx.opp.supporter_zone)
    if ctx.g.stadium is not None and ctx.g.stadium.owner == ctx.opp.index:
        n += 1
    ctx.damage(ctx.defender, 60 + 30 * n)


@attack("Jolteon ex", "Second Bite")
def second_bite(ctx):
    ctx.damage(ctx.defender, 20 + 10 * ctx.defender.counters)


@attack("Jolteon ex", "Thunder Blast")
def thunder_blast(ctx):
    ctx.damage(ctx.defender, 70)
    a = ctx.attacker
    lightning = [e for e in a.energies if provides_type(e, a, "L")]
    if lightning:
        e = yield from ctx.g.choose_card(ctx.me.index, lightning, "Thunder Blast: discard a Lightning Energy", kind="discard_energy")
        a.energies.remove(e)
        ctx.me.discard.append(e)


@attack("Vaporeon ex", "Fastwave")
def fastwave(ctx):
    ctx.damage(ctx.defender, 40, ignore_resistance=True, ignore_effects=True)


@attack("Mew ex", "Power Move")
def power_move(ctx):
    g, me, a = ctx.g, ctx.me, ctx.attacker
    found = yield from g.search_deck(me, lambda c: c.defn.is_energy, 1, "Power Move: choose an Energy card to attach")
    for e in found:
        a.energies.append(e)
        g.log_(f"  {e.name} attached to {a.name}")
    if me.bench and a is me.active:
        s = yield from g.choose_slot(me.index, list(me.bench), "Power Move: switch with a Benched Pokémon?", allow_none=True, none_label="Don't switch")
        if s is not None:
            g.switch(me, s)


@attack("Jirachi ex", "Shield Beam")
def shield_beam(ctx):
    ctx.damage(ctx.defender, 30)
    ctx.opp.powers_locked_turn = ctx.g.turn + 1


@attack("Rayquaza ex δ", "Special Circuit")
def special_circuit(ctx):
    t = yield from ctx.g.choose_slot(ctx.me.index, ctx.opp.in_play(), "Special Circuit: choose 1 of your opponent's Pokémon")
    ctx.damage(t, 50 if t.defn.has_power_or_body else 30)


@attack("Absol ex", "Psychic Pulse")
def psychic_pulse(ctx):
    ctx.damage(ctx.defender, 30)
    for s in list(ctx.opp.bench):
        if s.damage > 0:
            ctx.damage(s, 10)


@attack("Jolteon ★", "Agility")
def agility(ctx):
    ctx.damage(ctx.defender, 40)
    if ctx.g.flip("Agility"):
        ctx.attacker.protected_turn = ctx.g.turn + 1


@attack("Lickitung δ", "Lap Up")
def lap_up(ctx):
    ctx.g.draw(ctx.me, 2)


@attack("Lickitung δ", "Delta Mind")
def delta_mind(ctx):
    t = yield from ctx.g.choose_slot(ctx.me.index, ctx.opp.in_play(), "Delta Mind: choose 1 of your opponent's Pokémon")
    ctx.place_counters(t, 3 if t.defn.is_delta else 1)


@attack("Holon's Voltorb", "Thundershock")
def thundershock(ctx):
    d = ctx.defender
    ctx.damage(d, 10)
    if ctx.g.flip("Thundershock") and not ctx.g.is_protected(d):
        d.rotation = "paralyzed"
        ctx.g.log_(f"  {d.name} is Paralyzed")


@attack("Holon's Castform", "Delta Draw")
def delta_draw(ctx):
    g, me = ctx.g, ctx.me
    n = min(sum(s.defn.is_delta for s in me.in_play()), len(me.deck))
    k = yield from g.choose_count(me.index, n, "Delta Draw: draw how many cards?")
    g.draw(me, k)


# ---------------------------------------------------------------- Poké-Powers


@on_bench_from_hand("Absol ex")
def cursed_eyes(g, p, slot):
    opp = g.opponent(p)
    sources = [s for s in opp.in_play() if s.damage > 0]
    if not sources or len(opp.in_play()) < 2:
        return
    src = yield from g.choose_slot(p.index, sources, "Cursed Eyes: move damage counters from", allow_none=True, none_label="Don't use Cursed Eyes", kind="use_power")
    if src is None:
        return
    dst = yield from g.choose_slot(p.index, [s for s in opp.in_play() if s is not src], "Cursed Eyes: move them to")
    n = min(3, src.counters)  # fewer than 3 counters: move all of them (compendium, Feb 2007)
    src.damage -= 10 * n
    dst.damage += 10 * n
    g.log_(f"  Cursed Eyes moves {n} counter(s) from {src.name} to {dst.name}")


@on_bench_from_hand("Jolteon ★")
def yellow_ray(g, p, slot):
    if not (yield from g.ask_use(p.index, "Yellow Ray")):
        return
    for pl in g.players:
        if pl.active is not None:
            pl.active.damage += 10
    g.log_("  Yellow Ray: 1 damage counter on each Active Pokémon")


@on_evolve_from_hand("Jolteon ex")
def evolutionary_thunder(g, p, slot):
    if not (yield from g.ask_use(p.index, "Evolutionary Thunder")):
        return
    for s in g.opponent(p).in_play():
        s.damage += 10
    g.log_("  Evolutionary Thunder: 1 damage counter on each of the opponent's Pokémon")


@on_evolve_from_hand("Espeon ex")
def devo_flash(g, p, slot):
    opp = g.opponent(p)
    targets = [s for s in opp.bench if s.is_evolved]
    if not targets:
        return
    t = yield from g.choose_slot(p.index, targets, "Devo Flash: devolve 1 of your opponent's Benched Pokémon", allow_none=True, none_label="Don't use Devo Flash", kind="use_power")
    if t is None:
        return
    card = t.stack.pop()
    opp.hand.append(card)
    g.log_(f"  Devo Flash returns {card.name} to P{opp.index}'s hand")


@on_evolve_from_hand("Vaporeon ex")
def evolutionary_swirl(g, p, slot):
    if not (yield from g.ask_use(p.index, "Evolutionary Swirl")):
        return
    opp = g.opponent(p)
    opp.deck.extend(opp.hand)
    opp.hand.clear()
    g.shuffle(opp)
    k = yield from g.choose_count(opp.index, min(4, len(opp.deck)), "Evolutionary Swirl: draw up to 4 cards")
    g.draw(opp, k)
