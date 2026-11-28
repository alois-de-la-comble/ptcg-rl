"""Game engine: setup, turn structure, attacks, Knock Outs, Pokémon Checkup.

The whole game runs as one Python generator. Whenever a player must choose, the
generator yields a Decision; `Game.step(i)` sends back the chosen Option and runs
until the next Decision. `Game.pending` is the Decision currently waiting.

Rules: 2007 format (after Diamond & Pearl). See PLAN.md and docs/rulings.md.
"""

from __future__ import annotations

import inspect
import random
from dataclasses import dataclass
from typing import Callable, Iterable

from . import registry
from .carddb import AttackDef, CardDef, card_db, load_deck
from .decisions import Decision, Option
from .energy import POKEMON_AS_ENERGY, can_pay, card_units, units
from .state import Card, PlayerState, PokemonSlot

BENCH_SIZE = 5
HAND_SIZE = 7
PRIZES = 6


class GameOver(Exception):
    def __init__(self, winner: int | None, reason: str):
        super().__init__(reason)
        self.winner = winner
        self.reason = reason


class IllegalAction(Exception):
    pass


def _run_hook(result):
    """Hooks may be generator functions or plain functions; delegate to generators."""
    if inspect.isgenerator(result):
        return (yield from result)
    return result


@dataclass
class AttackCtx:
    g: "Game"
    me: PlayerState
    opp: PlayerState
    attacker: PokemonSlot
    defender: PokemonSlot
    attack: AttackDef
    source: CardDef  # card the attack is printed on (differs from attacker when Mew ex copies it)

    def damage(self, target: PokemonSlot, amount: int, *, ignore_resistance=False, ignore_effects=False) -> int:
        return self.g.attack_damage(self.attacker, target, amount, ignore_resistance=ignore_resistance, ignore_effects=ignore_effects)

    def place_counters(self, target: PokemonSlot, n: int) -> None:
        """Damage counters placed by an attack effect (no Weakness/Resistance, but prevented by Agility)."""
        if self.g.is_protected(target):
            self.g.log_(f"  effects on {target.name} are prevented")
            return
        target.damage += 10 * n
        self.g.log_(f"  {n} damage counter(s) on {target.name}")


class Game:
    def __init__(
        self,
        decks: tuple[Iterable[str], Iterable[str]] | None = None,
        seed: int = 0,
        *,
        auto_resolve: bool = True,
        keep_log: bool = True,
        max_turns: int = 200,
        start: bool = True,
    ):
        decks = decks or (load_deck(), load_deck())
        self.decks = tuple(tuple(d) for d in decks)
        self.seed = seed
        self.rng = random.Random(seed)
        db = card_db()
        self.players: list[PlayerState] = []
        uid = 0
        for p, names in enumerate(self.decks):
            ps = PlayerState(p)
            for n in names:
                ps.deck.append(Card(uid, db[n], p))
                uid += 1
            self.players.append(ps)
        self.turn = 0
        self.current = 0
        self.first_player: int | None = None
        self.stadium: Card | None = None
        self.limbo: list[Card] = []  # cards being played, while their effect resolves
        self.phase = "setup"
        self.winner: int | None = None
        self.end_reason: str | None = None
        self.auto_resolve = auto_resolve
        self.keep_log = keep_log
        self.log: list[str] = []
        self.max_turns = max_turns
        self.history: list[int] = []
        self.pending: Decision | None = None
        self._gen = None
        if start:
            self._start(self._run())

    # ------------------------------------------------------------------ driving

    @property
    def done(self) -> bool:
        return self.phase == "over"

    def step(self, index: int) -> None:
        if self.pending is None:
            raise IllegalAction("no decision pending")
        if not 0 <= index < len(self.pending.options):
            raise IllegalAction(f"option {index} out of range ({len(self.pending.options)})")
        opt = self.pending.options[index]
        self.history.append(index)
        self.pending = None
        self._advance(opt)

    def clone(self) -> "Game":
        """Deterministic copy: replays the same seed and choices."""
        g = Game(self.decks, self.seed, auto_resolve=self.auto_resolve, keep_log=False, max_turns=self.max_turns)
        for i in self.history:
            g.step(i)
        return g

    def _start(self, gen) -> None:
        self._gen = gen
        self._advance(None)

    def _advance(self, value) -> None:
        try:
            while True:
                dec = self._gen.send(value)
                if self.auto_resolve and len(dec.options) == 1:
                    value = dec.options[0]
                    continue
                self.pending = dec
                return
        except StopIteration:
            self.pending = None

    def _run(self):
        try:
            yield from self._setup()
            yield from self._turn_loop(draw_first=True)
        except GameOver as e:
            self._finish(e)

    def _finish(self, e: GameOver) -> None:
        self.phase = "over"
        self.winner = e.winner
        self.end_reason = e.reason
        who = "draw" if e.winner is None else f"P{e.winner} wins"
        self.log_(f"=== Game over: {who} ({e.reason}) ===")

    def begin(self, turn: int, current: int, *, draw: bool = False) -> None:
        """Start play from a hand-built position (tests). A player without prizes gets 6 from the top of the deck."""
        for p in self.players:
            if not p.prizes:
                p.prizes = [p.deck.pop() for _ in range(PRIZES)]
        self.phase = "play"
        self.first_player = 0 if self.first_player is None else self.first_player
        self.turn = turn - 1
        self.current = current

        def gen():
            try:
                yield from self._turn_loop(draw_first=draw)
            except GameOver as e:
                self._finish(e)

        self._start(gen())

    # ------------------------------------------------------------------ small helpers

    def log_(self, msg: str) -> None:
        if self.keep_log:
            self.log.append(msg)

    @property
    def me(self) -> PlayerState:
        return self.players[self.current]

    def opponent(self, p: PlayerState | int) -> PlayerState:
        i = p if isinstance(p, int) else p.index
        return self.players[1 - i]

    def flip(self, why: str = "") -> bool:
        heads = self.rng.random() < 0.5
        self.log_(f"  coin flip{' (' + why + ')' if why else ''}: {'heads' if heads else 'tails'}")
        return heads

    def shuffle(self, p: PlayerState) -> None:
        self.rng.shuffle(p.deck)

    def draw(self, p: PlayerState, n: int) -> int:
        k = 0
        for _ in range(n):
            if not p.deck:
                break
            p.hand.append(p.deck.pop())
            k += 1
        if k:
            self.log_(f"  P{p.index} draws {k}")
        return k

    def bench_limit(self) -> int:
        return 3 if self.stadium is not None and self.stadium.name == "Giant Stump" else BENCH_SIZE

    def pos(self, slot: PokemonSlot) -> tuple[int, int]:
        p = self.players[slot.owner]
        if slot is p.active:
            return (p.index, 0)
        return (p.index, p.bench.index(slot) + 1)

    @staticmethod
    def take(zone: list[Card], name: str) -> Card:
        for i, c in enumerate(zone):
            if c.name == name:
                return zone.pop(i)
        raise IllegalAction(f"{name} not found")

    def remove_slot(self, slot: PokemonSlot) -> None:
        p = self.players[slot.owner]
        if slot is p.active:
            p.active = None
        else:
            p.bench.remove(slot)

    def discard_slot(self, slot: PokemonSlot) -> None:
        self.remove_slot(slot)
        self.players[slot.owner].discard.extend(slot.all_cards())

    def switch(self, p: PlayerState, new: PokemonSlot) -> None:
        old = p.active
        i = p.bench.index(new)
        if old is not None:
            old.clear_conditions_and_effects()
            p.bench[i] = old
        else:
            p.bench.pop(i)
        p.active = new
        self.log_(f"  P{p.index}: {new.name} becomes Active")

    def can_use_power(self, p: PlayerState, slot: PokemonSlot) -> bool:
        return p.powers_locked_turn != self.turn and slot.rotation is None and not slot.poisoned and not slot.burned

    def is_protected(self, target: PokemonSlot, ignore_effects: bool = False) -> bool:
        return not ignore_effects and target.protected_turn == self.turn

    # ------------------------------------------------------------------ choices

    def ask(self, player: int, kind: str, options: list[Option], prompt: str = ""):
        if not options:
            raise RuntimeError(f"decision {kind} without options")
        choice = yield Decision(player, kind, prompt, tuple(options))
        return choice

    def choose_card(self, player: int, cards: list[Card], prompt: str, *, allow_none=False, none_label="None", kind="choose_card"):
        """Pick one card among `cards`; identical cards are one option. Returns the Card or None."""
        opts, seen = [], set()
        for c in cards:
            if c.name not in seen:
                seen.add(c.name)
                opts.append(Option("card", c.name, c.name, value=c))
        if allow_none or not opts:
            opts.append(Option("skip", none_label))
        opt = yield from self.ask(player, kind, opts, prompt)
        return opt.value

    def choose_slot(self, player: int, slots: list[PokemonSlot], prompt: str, *, allow_none=False, none_label="Skip", kind="choose_target"):
        opts = []
        for s in slots:
            o, i = self.pos(s)
            where = "Active" if i == 0 else f"Bench {i}"
            opts.append(Option("target", f"{s.name} (P{o} {where})", s.name, (o, i), s))
        if allow_none:
            opts.append(Option("skip", none_label))
        opt = yield from self.ask(player, kind, opts, prompt)
        return opt.value

    def choose_count(self, player: int, maximum: int, prompt: str, minimum: int = 0):
        opts = [Option("count", str(k), value=k) for k in range(minimum, maximum + 1)]
        opt = yield from self.ask(player, "choose_count", opts, prompt)
        return opt.value

    def ask_use(self, player: int, what: str, kind: str = "use_power"):
        opt = yield from self.ask(player, kind, [Option("use", f"Use {what}"), Option("skip", f"Don't use {what}")], f"Use {what}?")
        return opt.kind == "use"

    def search_deck(self, p: PlayerState, pred: Callable[[Card], bool], up_to: int, prompt: str):
        """Search the deck for up to `up_to` cards matching `pred` (may fail to find), then shuffle."""
        found: list[Card] = []
        for _ in range(up_to):
            cands = [c for c in p.deck if pred(c)]
            c = yield from self.choose_card(p.index, cands, prompt, allow_none=True, none_label="Stop searching", kind="search")
            if c is None:
                break
            p.deck.remove(c)
            found.append(c)
            self.limbo.append(c)
        for c in found:
            self.limbo.remove(c)
        self.shuffle(p)
        if found:
            self.log_(f"  P{p.index} finds {', '.join(c.name for c in found)}")
        return found

    def discard_from_hand(self, p: PlayerState, prompt: str = "Discard a card from your hand"):
        c = yield from self.choose_card(p.index, list(p.hand), prompt, kind="discard")
        p.hand.remove(c)
        p.discard.append(c)
        self.log_(f"  P{p.index} discards {c.name}")
        return c

    # ------------------------------------------------------------------ actions on Pokémon

    def put_on_bench(self, p: PlayerState, card: Card, *, from_hand: bool):
        slot = PokemonSlot([card], turn_played=self.turn)
        p.bench.append(slot)
        self.log_(f"  P{p.index} benches {card.name}")
        hook = registry.ON_BENCH_FROM_HAND.get(card.name)
        if from_hand and hook and self.can_use_power(p, slot):
            yield from _run_hook(hook(self, p, slot))
        return slot

    def evolve(self, p: PlayerState, card: Card, slot: PokemonSlot, *, from_hand: bool = True):
        self.log_(f"  P{p.index} evolves {slot.name} into {card.name}")
        slot.stack.append(card)
        slot.turn_evolved = self.turn
        slot.clear_conditions_and_effects()
        hook = registry.ON_EVOLVE_FROM_HAND.get(card.name)
        if from_hand and hook and self.can_use_power(p, slot):
            yield from _run_hook(hook(self, p, slot))

    def attach_energy(self, p: PlayerState, card: Card, slot: PokemonSlot):
        if card.name == "Holon's Castform":
            self.limbo.append(card)
            back = yield from self.choose_card(p.index, list(slot.energies), "Holon's Castform: return an Energy card to your hand", kind="choose_card")
            self.limbo.remove(card)
            slot.energies.remove(back)
            p.hand.append(back)
            self.log_(f"  {back.name} returns to P{p.index}'s hand")
        slot.energies.append(card)
        self.log_(f"  P{p.index} attaches {card.name} to {slot.name}")

    def attack_damage(self, attacker: PokemonSlot, target: PokemonSlot, amount: int, *, ignore_resistance=False, ignore_effects=False) -> int:
        """Damage done by an attack. Weakness and Resistance only apply to the Active Pokémon."""
        if amount <= 0:
            return 0
        if self.is_protected(target, ignore_effects):
            self.log_(f"  effects on {target.name} are prevented")
            return 0
        owner = self.players[target.owner]
        if target is owner.active:
            t = attacker.defn.type
            if target.defn.weakness == t:
                amount *= 2
            if not ignore_resistance and target.defn.resistance == t:
                amount -= target.defn.resistance_value
        amount = max(0, amount)
        target.damage += amount
        self.log_(f"  {amount} damage to {target.name} ({target.hp_left}/{target.defn.hp} HP left)")
        return amount

    # ------------------------------------------------------------------ setup

    def _setup(self):
        for p in self.players:
            self.shuffle(p)
            self.draw(p, HAND_SIZE)
        for p in self.players:
            while not any(c.defn.is_basic_pokemon for c in p.hand):
                p.mulligans += 1
                self.log_(f"P{p.index} mulligans")
                p.deck.extend(p.hand)
                p.hand.clear()
                self.shuffle(p)
                self.draw(p, HAND_SIZE)
        for p in self.players:
            n = self.opponent(p).mulligans
            if n:
                k = yield from self.choose_count(p.index, n, f"Opponent mulliganed {n} time(s): draw how many extra cards?")
                self.draw(p, k)
        for p in self.players:
            basics = [c for c in p.hand if c.defn.is_basic_pokemon]
            c = yield from self.choose_card(p.index, basics, "Choose your Active Pokémon", kind="setup_active")
            p.hand.remove(c)
            p.active = PokemonSlot([c], turn_played=0)
            while len(p.bench) < BENCH_SIZE:
                basics = [c for c in p.hand if c.defn.is_basic_pokemon]
                if not basics:
                    break
                c = yield from self.choose_card(p.index, basics, "Put a Basic Pokémon on your Bench", allow_none=True, none_label="Done", kind="setup_bench")
                if c is None:
                    break
                p.hand.remove(c)
                p.bench.append(PokemonSlot([c], turn_played=0))
        for p in self.players:
            p.prizes = [p.deck.pop() for _ in range(PRIZES)]
        self.first_player = 0 if self.rng.random() < 0.5 else 1
        self.current = self.first_player
        self.phase = "play"
        self.log_(f"P{self.first_player} goes first")

    # ------------------------------------------------------------------ turn structure

    def _turn_loop(self, draw_first: bool):
        draw = draw_first
        while True:
            yield from self._take_turn(draw)
            draw = True

    def _take_turn(self, draw: bool):
        self.turn += 1
        p = self.me
        if self.turn > self.max_turns:
            raise GameOver(None, "turn limit")
        p.energy_attached = p.supporter_played = p.stadium_played = p.retreated = False
        self.log_(f"--- Turn {self.turn}: P{p.index} ---")
        if draw:
            if not p.deck:
                raise GameOver(1 - p.index, "deck out")
            self.draw(p, 1)
        while True:
            opt = yield from self.ask(p.index, "main", self.main_options(p), "Choose an action")
            if opt.kind == "end_turn":
                self.log_(f"  P{p.index} ends the turn")
                break
            if opt.kind == "attack":
                yield from self._do_attack(p, *opt.value)
                break
            yield from getattr(self, f"_do_{opt.kind}")(p, opt)
            yield from self._check_kos()
        p.discard.extend(p.supporter_zone)
        p.supporter_zone.clear()
        yield from self._checkup()
        self.current = 1 - self.current

    def main_options(self, p: PlayerState) -> list[Option]:
        opts: list[Option] = []
        first_turn_of_game = self.turn == 1
        players_first_turn = self.turn <= 2
        seen: set[str] = set()
        for c in p.hand:
            d = c.defn
            if d.name in seen:
                continue
            seen.add(d.name)
            if d.is_basic_pokemon and len(p.bench) < self.bench_limit():
                opts.append(Option("play_basic", f"Bench {d.name}", d.name))
            if d.is_evolution and not players_first_turn:
                for s in p.in_play():
                    if s.name == d.evolves_from and s.turn_played < self.turn and s.turn_evolved < self.turn:
                        opts.append(Option("evolve", f"Evolve {s.name} into {d.name}", d.name, self.pos(s), s))
            if not p.energy_attached and (d.is_energy or d.name in POKEMON_AS_ENERGY):
                for s in p.in_play():
                    if d.name == "Holon's Castform" and not s.energies:
                        continue
                    opts.append(Option("attach", f"Attach {d.name} to {s.name}", d.name, self.pos(s), s))
            if d.is_trainer and not first_turn_of_game:
                if d.is_supporter and p.supporter_played:
                    continue
                if d.is_stadium and (p.stadium_played or (self.stadium is not None and self.stadium.name == d.name)):
                    continue
                if registry.TRAINERS[d.name].playable(self, p, c):
                    opts.append(Option("play_trainer", f"Play {d.name}", d.name))
        a = p.active
        if a is not None:
            can_move = a.rotation not in ("asleep", "paralyzed")
            if can_move and p.bench and not p.retreated and len(units(a)) >= a.defn.retreat:
                for s in p.bench:
                    opts.append(Option("retreat", f"Retreat {a.name} for {s.name}", s.name, self.pos(s), s))
            if can_move:
                for src, atk in self.available_attacks(a):
                    if can_pay(units(a), self.attack_cost(p, a, src, atk)):
                        label = atk.name if src is a.defn else f"{atk.name} (from {src.name})"
                        opts.append(Option("attack", label, src.name, value=(src, atk)))
        opts.append(Option("end_turn", "End turn"))
        return opts

    def available_attacks(self, slot: PokemonSlot) -> list[tuple[CardDef, AttackDef]]:
        sources = [slot.defn]
        if slot.defn.body == "Versatile":  # Mew ex: attacks of every Pokémon in play, both sides
            for pl in self.players:
                for s in pl.in_play():
                    if s.defn not in sources:
                        sources.append(s.defn)
        return [(d, atk) for d in sources for atk in d.attacks]

    def attack_cost(self, p: PlayerState, slot: PokemonSlot, src: CardDef, atk: AttackDef) -> list[str]:
        cost = list(atk.cost)
        if src is not slot.defn:  # a copied attack gets no discount from the original's Poké-Body
            return cost
        opp = self.opponent(p)
        if slot.defn.body == "Rage Aura" and len(p.prizes) > len(opp.prizes):
            cost = [c for c in cost if c != "C"]
        if slot.defn.body == "Star Light" and any(s.defn.is_ex or s.defn.stage == 2 for s in opp.in_play()):
            if "C" in cost:
                cost.remove("C")
        return cost

    # ------------------------------------------------------------------ main-phase actions

    def _do_play_basic(self, p: PlayerState, opt: Option):
        card = self.take(p.hand, opt.card)
        yield from self.put_on_bench(p, card, from_hand=True)

    def _do_evolve(self, p: PlayerState, opt: Option):
        card = self.take(p.hand, opt.card)
        yield from self.evolve(p, card, opt.value, from_hand=True)

    def _do_attach(self, p: PlayerState, opt: Option):
        card = self.take(p.hand, opt.card)
        p.energy_attached = True
        yield from self.attach_energy(p, card, opt.value)

    def _do_play_trainer(self, p: PlayerState, opt: Option):
        card = self.take(p.hand, opt.card)
        d = card.defn
        impl = registry.TRAINERS[d.name]
        self.log_(f"  P{p.index} plays {d.name}")
        if d.is_supporter:
            p.supporter_played = True
            p.supporter_zone.append(card)
            yield from _run_hook(impl.play(self, p, card))
        elif d.is_stadium:
            p.stadium_played = True
            if self.stadium is not None:
                self.players[self.stadium.owner].discard.append(self.stadium)
            self.stadium = card
            yield from _run_hook(impl.play(self, p, card))
        else:
            self.limbo.append(card)
            yield from _run_hook(impl.play(self, p, card))
            self.limbo.remove(card)
            p.discard.append(card)

    def _do_retreat(self, p: PlayerState, opt: Option):
        a = p.active
        p.retreated = True
        paid, cost = 0, a.defn.retreat
        while paid < cost:
            e = yield from self.choose_card(p.index, list(a.energies), f"Retreat: discard Energy ({paid}/{cost} paid)", kind="discard_energy")
            paid += len(card_units(e, a))
            a.energies.remove(e)
            p.discard.append(e)
        self.log_(f"  P{p.index} retreats {a.name}")
        self.switch(p, opt.value)

    def _do_attack(self, p: PlayerState, src: CardDef, atk: AttackDef):
        a = p.active
        opp = self.opponent(p)
        self.log_(f"  P{p.index}'s {a.name} uses {atk.name}" + ("" if src is a.defn else f" (copied from {src.name})"))
        if a.confused and not self.flip("Confusion"):
            a.damage += 30
            self.log_(f"  {a.name} hurts itself (30)")
        else:
            ctx = AttackCtx(self, p, opp, a, opp.active, atk, src)
            impl = registry.ATTACKS.get((src.name, atk.name))
            if impl is None:
                ctx.damage(ctx.defender, atk.damage)
            else:
                yield from _run_hook(impl(ctx))
        yield from self._check_kos()

    # ------------------------------------------------------------------ Knock Outs, checkup, winning

    def _check_kos(self):
        knocked = [s for pl in self.players for s in pl.in_play() if s.damage >= s.defn.hp]
        for s in knocked:
            taker = self.players[1 - s.owner]
            n = min(s.defn.prize_value, len(taker.prizes))
            self.log_(f"  {s.name} (P{s.owner}) is Knocked Out; P{taker.index} takes {n} prize(s)")
            self.discard_slot(s)
            for _ in range(n):
                taker.hand.append(taker.prizes.pop())
        self._check_win()
        order = [self.players[1 - self.current], self.me]
        for pl in order:
            if pl.active is None and pl.bench:
                s = yield from self.choose_slot(pl.index, list(pl.bench), "Choose your new Active Pokémon", kind="promote")
                self.switch(pl, s)

    def _check_win(self) -> None:
        if self.phase != "play":
            return
        conds = [0, 0]
        for pl in self.players:
            if not pl.prizes:
                conds[pl.index] += 1
            if not self.opponent(pl).has_pokemon_in_play():
                conds[pl.index] += 1
        if conds[0] == conds[1] == 0:
            return
        if conds[0] == conds[1]:
            raise GameOver(None, "simultaneous win (Sudden Death not simulated)")
        winner = 0 if conds[0] > conds[1] else 1
        reason = "all prizes taken" if not self.players[winner].prizes else "no Pokémon left"
        raise GameOver(winner, reason)

    def _checkup(self):
        for pl in (self.me, self.opponent(self.me)):
            s = pl.active
            if s is None:
                continue
            if s.poisoned:
                s.damage += 10
            if s.burned and not self.flip("Burn"):
                s.damage += 20
            if s.asleep and self.flip("Asleep"):
                s.rotation = None
            if s.paralyzed and pl.index == self.current:  # Paralysis ends after its owner's turn
                s.rotation = None
        yield from self._check_kos()
