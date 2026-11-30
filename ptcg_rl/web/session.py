"""One game between a human and an agent, as the web interface drives it.

The session answers the agent's decisions itself, so that between two requests the game always
waits on the human (or is over). It keeps a checkpoint at every human decision to undo moves, and
turns the game into JSON views for the page.
"""

from __future__ import annotations

import copy
import random
from dataclasses import InitVar, dataclass, field

from ..agents import Agent, make_agent
from ..engine import Game, card_db, observe
from ..engine.carddb import DATA_DIR
from ..engine.state import PlayerState, PokemonSlot


@dataclass
class Checkpoint:
    """The moment the human had to decide: enough to rewind the game and the agent to it."""

    steps: int  # length of the game history
    trail_length: int
    agent: Agent  # deep copy of the agent, whose random state matters


@dataclass
class TrailEntry:
    """One answered decision, placed in the log after `log_index` lines."""

    log_index: int
    player: int
    prompt: str
    label: str


@dataclass
class Session:
    seed: int
    human: int  # seat of the human player
    agent_name: str
    game: Game = field(init=False)
    agent: Agent = field(init=False)
    trail: list[TrailEntry] = field(default_factory=list)
    checkpoints: list[Checkpoint] = field(default_factory=list)

    history: InitVar[list[int] | None] = None  # moves to replay first, from an export

    def __post_init__(self, history: list[int] | None) -> None:
        """Start the game, replay `history`, then let the agent play until the human has to decide.

        After a replay, the agent continues from a fresh state: its earlier moves come from `history`.
        """
        if self.human not in (0, 1):
            raise ValueError("the human seat must be 0 or 1")
        self.game = Game(seed=self.seed)
        self.agent = make_agent(self.agent_name)
        self.agent.start_game(1 - self.human, self.seed)
        for index in history or []:
            self._answer(index)
        self._let_agent_play()

    @classmethod
    def new(cls, seed: int | None = None, human: int = 0, agent_name: str = "random") -> "Session":
        return cls(random.randrange(1_000_000) if seed is None else seed, human, agent_name)

    # ------------------------------------------------------------------ playing

    def play(self, index: int) -> None:
        """The human answers the pending decision with option `index`."""
        decision = self.game.pending
        if decision is None or decision.player != self.human:
            raise ValueError("it is not your decision")
        self._answer(index)
        self._let_agent_play()

    def undo(self) -> bool:
        """Go back to the human's previous decision. Returns False when there is none."""
        if len(self.checkpoints) < 2:
            return False
        self.checkpoints.pop()
        checkpoint = self.checkpoints[-1]
        history = self.game.history[: checkpoint.steps]
        self.game = Game(seed=self.seed)
        for index in history:
            self.game.step(index)
        self.agent = copy.deepcopy(checkpoint.agent)
        del self.trail[checkpoint.trail_length :]
        return True

    def _answer(self, index: int) -> None:
        decision = self.game.pending
        label = decision.options[index].label
        self.trail.append(TrailEntry(len(self.game.log), decision.player, decision.prompt, label))
        self.game.step(index)

    def _let_agent_play(self) -> None:
        """Answer the agent's decisions until the human has to decide or the game is over."""
        while not self.game.done and self.game.pending.player != self.human:
            seat = self.game.pending.player
            self._answer(self.agent.choose(observe(self.game, seat)))
        if not self.game.done:
            self.checkpoints.append(Checkpoint(len(self.game.history), len(self.trail), copy.deepcopy(self.agent)))

    # ------------------------------------------------------------------ views

    def view(self, *, reveal: bool = False) -> dict:
        """Everything the page draws. Without `reveal`, the opponent's hidden cards stay hidden."""
        game = self.game
        decision = game.pending
        return {
            "seed": self.seed,
            "human": self.human,
            "agent": self.agent_name,
            "reveal": reveal,
            "steps": len(game.history),
            "can_undo": len(self.checkpoints) >= 2,
            "phase": game.phase,
            "turn": game.turn,
            "current": game.current,
            "first_player": game.first_player,
            "winner": game.winner,
            "end_reason": game.end_reason,
            "stadium": None if game.stadium is None else {"name": game.stadium.name, "owner": game.stadium.owner},
            "limbo": [card.name for card in game.limbo],
            "bench_limit": game.bench_limit(),
            "players": [self._side_view(player, reveal) for player in game.players],
            "decision": None
            if decision is None or decision.player != self.human
            else {
                "kind": decision.kind,
                "prompt": decision.prompt,
                "options": [
                    {"index": index, "kind": option.kind, "label": option.label, "card": option.card, "target": option.target}
                    for index, option in enumerate(decision.options)
                ],
            },
            "log": list(game.log),
            "trail": [entry.__dict__ for entry in self.trail],
        }

    def _side_view(self, player: PlayerState, reveal: bool) -> dict:
        game = self.game
        hidden = player.index != self.human and not reveal
        face_down = hidden and game.phase == "setup"  # Pokémon are placed face down during setup
        return {
            "index": player.index,
            "label": "You" if player.index == self.human else self.agent_name.capitalize(),
            "active": None if face_down else _slot_view(player.active, (player.index, 0), game.turn),
            "face_down_count": len(player.in_play()) if face_down else 0,
            "bench": [] if face_down else [_slot_view(slot, (player.index, position + 1), game.turn) for position, slot in enumerate(player.bench)],
            "hand": None if hidden else [card.name for card in player.hand],
            "hand_count": len(player.hand),
            "deck": [card.name for card in reversed(player.deck)] if reveal else None,  # top card first
            "deck_count": len(player.deck),
            "prizes": [None if not reveal else card.name for card in player.prizes],
            "discard": [card.name for card in player.discard],
            "supporter_zone": [card.name for card in player.supporter_zone],
            "flags": {
                "energy_attached": player.energy_attached,
                "supporter_played": player.supporter_played,
                "stadium_played": player.stadium_played,
                "retreated": player.retreated,
            },
        }

    def export(self) -> dict:
        """The game as data, and as the start of a unit test that reproduces the current position."""
        decision = self.game.pending
        history = list(self.game.history)
        lines = [
            "from ptcg_rl.engine import Game",
            "",
            "",
            f"def test_seed_{self.seed}_after_{len(history)}_steps():",
            f"    game = Game(seed={self.seed})",
            f"    for index in {history}:",
            "        game.step(index)",
        ]
        if decision is not None:
            lines += ["    decision = game.pending", f"    assert decision.prompt == {decision.prompt!r}"]
        lines.append("    # TODO: assert the expected behaviour")
        return {
            "seed": self.seed,
            "human": self.human,
            "agent": self.agent_name,
            "turn": self.game.turn,
            "history": history,
            "prompt": None if decision is None else decision.prompt,
            "test": "\n".join(lines) + "\n",
        }


def _slot_view(slot: PokemonSlot | None, position: tuple[int, int], turn: int) -> dict | None:
    if slot is None:
        return None
    definition = slot.definition
    return {
        "position": position,
        "name": slot.name,
        "stack": [card.name for card in slot.stack],
        "hp": definition.hp,
        "damage": slot.damage,
        "energies": [card.name for card in slot.energies],
        "condition": slot.rotation,
        "poisoned": slot.poisoned,
        "burned": slot.burned,
        "protected": slot.protected_turn >= turn,
        "retreat": definition.retreat,
    }


IMAGE_DIR = DATA_DIR / "images"


def card_image(card_id: str) -> str | None:
    """The page's URL of the card's image in data/images/ (see scripts/fetch_images.py), if it was downloaded."""
    local = sorted(IMAGE_DIR.glob(f"{card_id}.*"))
    return f"/images/{local[0].name}" if local else None


def card_catalogue() -> dict[str, dict]:
    """Card name -> what the page needs to draw it. Local images first, so the page works offline."""
    return {
        name: {
            "image": card_image(definition.id) or definition.image,
            "small": card_image(definition.id) or definition.image.replace("_hires.png", ".png"),
            "supertype": definition.supertype,
            "type": definition.type,
            "provides": definition.provides,
        }
        for name, definition in card_db().items()
    }
