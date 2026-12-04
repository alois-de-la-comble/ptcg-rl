"""Build positions by hand. Cards are always taken from the player's own deck, so the
60-card invariant holds. Set up every zone *before* calling start()."""

from ptcg_rl.engine import Game, check_invariants, observe
from ptcg_rl.engine.state import Card, PokemonSlot
from ptcg_rl.heuristic.position import Position, position_from_observation

# Short names accepted wherever a card name is expected.
ENERGY = {"L": "Lightning Energy", "P": "Psychic Energy", "D": "Darkness Energy", "M": "Multi Energy"}


def new_game(seed: int = 0, heads: bool | None = None) -> Game:
    """A game whose setup has not run. With `heads`, every coin flip gives that result."""
    game = Game(seed=seed, start=False)
    if heads is not None:
        game.flip = lambda reason="": heads
    return game


def take(game: Game, player: int, name: str) -> Card:
    """Remove a card from the player's deck."""
    return Game.take_card(game.players[player].deck, ENERGY.get(name, name))


def slot(game: Game, player: int, name: str, energies=(), damage=0, evolutions=(), turn_played=0) -> PokemonSlot:
    """A Pokémon built from the player's deck, not yet put in play."""
    pokemon = PokemonSlot([take(game, player, name)], turn_played)
    for evolution in evolutions:
        pokemon.stack.append(take(game, player, evolution))
    for energy in energies:
        pokemon.energies.append(take(game, player, energy))
    pokemon.damage = damage
    return pokemon


def active(game: Game, player: int, name: str, **slot_args) -> PokemonSlot:
    pokemon = slot(game, player, name, **slot_args)
    game.players[player].active = pokemon
    return pokemon


def bench(game: Game, player: int, name: str, **slot_args) -> PokemonSlot:
    pokemon = slot(game, player, name, **slot_args)
    game.players[player].bench.append(pokemon)
    return pokemon


def hand(game: Game, player: int, *names: str) -> None:
    for name in names:
        game.players[player].hand.append(take(game, player, name))


def prizes(game: Game, player: int, count: int) -> None:
    """Give the player `count` prizes from the top of their deck (start() gives 6 otherwise)."""
    deck = game.players[player].deck
    game.players[player].prizes = [deck.pop() for _ in range(count)]


def start(game: Game, turn: int = 5, current: int = 0) -> Game:
    game.begin(turn, current)
    check_invariants(game)
    return game


def act(game: Game, **filters) -> None:
    """Choose the single option matching `filters` (see Decision.find), then check invariants."""
    game.step(game.pending.find(**filters))
    if not game.done:
        check_invariants(game)


def names(cards) -> list[str]:
    return sorted(card.name for card in cards)


def heuristic_position(game: Game, viewer: int = 0, settings: dict | None = None) -> Position:
    """The heuristic's Position as `viewer` sees the game, with an agent's `settings` if given."""
    position = position_from_observation(observe(game, viewer))
    if settings is not None:
        position.settings = settings
    return position
