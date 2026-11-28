"""Build positions by hand. Cards are always taken from the player's own deck, so the
60-card invariant holds. Set up every zone *before* calling start()."""

from ptcg_rl.engine import Game, check_invariants
from ptcg_rl.engine.state import PokemonSlot

ENERGY = {"L": "Lightning Energy", "P": "Psychic Energy", "D": "Darkness Energy", "M": "Multi Energy"}


def new_game(seed: int = 0, heads: bool | None = None) -> Game:
    g = Game(seed=seed, start=False)
    if heads is not None:
        g.flip = lambda why="": heads
    return g


def take(g: Game, p: int, name: str):
    return Game.take(g.players[p].deck, ENERGY.get(name, name))


def slot(g: Game, p: int, name: str, energies=(), damage=0, evolutions=(), turn_played=0) -> PokemonSlot:
    s = PokemonSlot([take(g, p, name)], turn_played)
    for ev in evolutions:
        s.stack.append(take(g, p, ev))
    for e in energies:
        s.energies.append(take(g, p, e))
    s.damage = damage
    return s


def active(g: Game, p: int, name: str, **kw) -> PokemonSlot:
    s = slot(g, p, name, **kw)
    g.players[p].active = s
    return s


def bench(g: Game, p: int, name: str, **kw) -> PokemonSlot:
    s = slot(g, p, name, **kw)
    g.players[p].bench.append(s)
    return s


def hand(g: Game, p: int, *names: str) -> None:
    for n in names:
        g.players[p].hand.append(take(g, p, n))


def start(g: Game, turn: int = 5, current: int = 0) -> Game:
    g.begin(turn, current)
    check_invariants(g)
    return g


def act(g: Game, **filters) -> None:
    g.step(g.pending.find(**filters))
    if not g.done:
        check_invariants(g)


def names(cards) -> list[str]:
    return sorted(c.name for c in cards)
