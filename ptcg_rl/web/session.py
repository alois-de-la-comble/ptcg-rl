"""One game between a human and an agent, as the web interface drives it.

The session answers the agent's decisions itself, so that between two requests the game always
waits on the human (or is over). It keeps a checkpoint at every human decision to undo moves, and
turns the game into JSON views for the page. It also keeps the board after each of the agent's
moves since the human's last one, so that the page can replay them one by one.

Each player has a deck list (data/decks/<name>.json). A published model (`policy:model=id`) only
plays the matchups data/models.json lists for it, and the session refuses the others.

When the agent can judge moves (a trained network has `assess`), the session also asks it about
each of the human's moves, and keeps a warning for the page when the move looks like a blunder.
"""

from __future__ import annotations

import copy
import random
from dataclasses import InitVar, dataclass, field
from typing import ClassVar

from ..agents import Agent, agent_plays, make_agent
from ..engine import Game, card_db, deck_names, load_deck, observe
from ..engine.decisions import Decision
from ..engine.rules import NO_ATTACK, NO_RETREAT, PROTECTED
from ..engine.state import PlayerState, PokemonSlot
from ..rl.hub import Manifest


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
class Frame:
    """The board right after one of the agent's moves, for the page to replay the agent's turn.

    Both boards are built when the move is made (the game moves on): `hidden` keeps the human's
    view, `revealed` shows every card. Neither carries the log: the page cuts the final one."""

    event: dict
    hidden: dict
    revealed: dict


@dataclass
class Session:
    seed: int
    human: int  # seat of the human player
    agent_name: str
    deck: str = "absolutions"  # the human's deck
    agent_deck: str = "absolutions"
    game: Game = field(init=False)
    agent: Agent = field(init=False)
    trail: list[TrailEntry] = field(default_factory=list)
    checkpoints: list[Checkpoint] = field(default_factory=list)
    replay: list[Frame] = field(default_factory=list)  # the human's last move, then the agent's moves since
    warning: dict | None = None  # the agent's verdict on the human's last move, when it was a blunder
    picking: dict | None = field(default=None, init=False, repr=False)  # the effect picking cards one question at a time, see _picked

    # A move is a blunder when the agent gives it less than WARN_BELOW while it gives another move at
    # least CONFIDENT: it is sure there is a better one, not hesitating between many.
    WARN_BELOW: ClassVar[float] = 0.05
    CONFIDENT: ClassVar[float] = 0.5
    PICKS: ClassVar[set[str]] = {"search", "choose_card", "discard", "discard_energy"}  # decisions that pick cards

    history: InitVar[list[int] | None] = None  # moves to replay first, from an export

    def __post_init__(self, history: list[int] | None) -> None:
        """Start the game, replay `history`, then let the agent play until the human has to decide.

        After a replay, the agent continues from a fresh state: its earlier moves come from `history`.
        """
        if self.human not in (0, 1):
            raise ValueError("the human seat must be 0 or 1")
        for deck in (self.deck, self.agent_deck):
            if deck not in deck_names():
                raise ValueError(f"unknown deck {deck!r}; known decks: {', '.join(deck_names())}")
        if not agent_plays(self.agent_name, self.agent_deck, self.deck):
            raise ValueError(f"{self.agent_name} doesn't play {self.agent_deck} against {self.deck}")
        model_id = published_model(self.agent_name)
        if model_id is not None and not Manifest.read().get(model_id).can_play(self.agent_deck, self.deck):
            raise ValueError(f"model {model_id} doesn't play {self.agent_deck} against {self.deck}")
        self.game = self._new_game()
        self.agent = make_agent(self.agent_name)
        self.agent.start_game(1 - self.human, self.seed)
        for index in history or []:
            self._answer(index)
        self._let_agent_play()

    @classmethod
    def new(
        cls, seed: int | None = None, human: int = 0, agent_name: str = "random", deck: str = "absolutions", agent_deck: str = "absolutions"
    ) -> "Session":
        return cls(random.randrange(1_000_000) if seed is None else seed, human, agent_name, deck, agent_deck)

    def _new_game(self) -> Game:
        decks = (self.deck, self.agent_deck) if self.human == 0 else (self.agent_deck, self.deck)
        return Game(decks=(load_deck(decks[0]), load_deck(decks[1])), seed=self.seed)

    @property
    def agent_label(self) -> str:
        """The agent's name for the page: a published model's id, or the agent's name."""
        return published_model(self.agent_name) or self.agent_name.partition(":")[0].capitalize()

    # ------------------------------------------------------------------ playing

    def play(self, index: int) -> None:
        """The human answers the pending decision with option `index`."""
        decision = self.game.pending
        if decision is None or decision.player != self.human:
            raise ValueError("it is not your decision")
        self.replay = []
        self.warning = self._judge(decision, index)
        event = self._event(decision, index) if self.game.phase == "play" else None
        self._answer(index)
        picked = self._picked(decision, index)
        if event is not None:  # the board after the human's own move comes first
            event["selection"] = picked
            self.replay.append(Frame(event, self._board_view(reveal=False), self._board_view(reveal=True)))
        self._let_agent_play()

    def can_undo(self) -> bool:
        return len(self.checkpoints) >= 2 or (self.game.done and bool(self.checkpoints))

    def undo(self) -> bool:
        """Go back to the human's previous decision. Returns False when there is none.

        Once the game is over, the previous decision is the last one: it has no checkpoint after it."""
        if not self.can_undo():
            return False
        if not self.game.done:
            self.checkpoints.pop()
        checkpoint = self.checkpoints[-1]
        history = self.game.history[: checkpoint.steps]
        self.game = self._new_game()
        for index in history:
            self.game.step(index)
        self.agent = copy.deepcopy(checkpoint.agent)
        del self.trail[checkpoint.trail_length :]
        self.replay = []
        self.warning = None
        self.picking = None
        return True

    def _picked(self, decision: Decision, index: int) -> dict | None:
        """After answering `decision` with `index`: when it picks cards, the cards its effect picked so
        far, and whether it is done (it asks nothing more: the last card it may pick, or it stopped)."""
        option = decision.options[index]
        key = (decision.player, decision.source, decision.kind)
        if (decision.private and decision.player != self.human) or decision.kind not in self.PICKS or option.kind not in ("card", "skip"):
            self.picking = None
            return None
        if self.picking is None or self.picking["key"] != key:
            self.picking = {"key": key, "cards": []}
        if option.kind == "card":
            self.picking["cards"].append(option.card)
        pending = self.game.pending
        done = pending is None or (pending.player, pending.source, pending.kind) != key
        selection = {
            "player": decision.player,
            "source": decision.source,
            "kind": decision.kind,
            "cards": list(self.picking["cards"]),
            "done": done,
            "stopped": option.kind == "skip",
        }
        if done:
            self.picking = None
        return selection

    def _judge(self, decision: Decision, index: int) -> dict | None:
        """A warning when the agent thinks the human's option `index` is a blunder, else None."""
        assess = getattr(self.agent, "assess", None)
        if assess is None or len(decision.options) < 2:
            return None
        probabilities, value = assess(observe(self.game, self.human))
        best = max(range(len(probabilities)), key=probabilities.__getitem__)
        if best == index or probabilities[index] >= self.WARN_BELOW or probabilities[best] < self.CONFIDENT:
            return None
        return {
            "prompt": decision.prompt,
            "chosen": decision.options[index].label,
            "chosen_probability": probabilities[index],
            "best": decision.options[best].label,
            "best_probability": probabilities[best],
            "value": value,  # the agent's estimate of the outcome for the human before the move, in [-1, 1]
        }

    def _answer(self, index: int) -> None:
        decision = self.game.pending
        label = "Private choice" if decision.private and decision.player != self.human else decision.options[index].label
        self.trail.append(TrailEntry(len(self.game.log), decision.player, decision.prompt, label))
        self.game.step(index)

    def _let_agent_play(self) -> None:
        """Answer the agent's decisions until the human has to decide or the game is over.

        Each move after the setup leaves a Frame in `replay`."""
        while not self.game.done and self.game.pending.player != self.human:
            decision = self.game.pending
            index = self.agent.choose(observe(self.game, decision.player))
            event = self._event(decision, index) if self.game.phase == "play" else None
            self._answer(index)
            picked = self._picked(decision, index)
            if event is not None:
                event["selection"] = picked
                self.replay.append(Frame(event, self._board_view(reveal=False), self._board_view(reveal=True)))
        if not self.game.done:
            self.checkpoints.append(Checkpoint(len(self.game.history), len(self.trail), copy.deepcopy(self.agent)))

    def _event(self, decision: Decision, index: int) -> dict:
        """What the page says about one move. `highlight` marks the agent's moves it shows big:
        an attack and a Poké-Power next to the Pokémon (`actor`), a Supporter as its card."""
        option = decision.options[index]
        event = {
            "player": decision.player,
            "decision": decision.kind,
            "prompt": decision.prompt,
            "source": decision.source,
            "kind": option.kind,
            "label": option.label,
            "card": option.card,
            "target": option.target,
            "highlight": None,
            "title": None,
            "actor": None,
        }
        if decision.private and decision.player != self.human:
            event.update(label="Private choice", card=None, target=None)
        elif option.kind == "attack":
            _, attack = option.value
            event.update(highlight="attack", title=attack.name, actor=(decision.player, 0))
        elif option.kind == "use" and decision.kind == "use_power":
            slot = self._slot_at(decision.actor)
            event.update(highlight="power", title=decision.source, actor=decision.actor if slot else None, card=slot.name if slot else None)
        elif option.kind == "play_trainer" and card_db()[option.card].is_supporter:
            event.update(highlight="supporter", title=option.card)
        return event

    def _slot_at(self, position: tuple[int, int] | None) -> PokemonSlot | None:
        if position is None:
            return None
        player = self.game.players[position[0]]
        if position[1] == 0:
            return player.active
        return player.bench[position[1] - 1] if position[1] <= len(player.bench) else None

    # ------------------------------------------------------------------ views

    def view(self, *, reveal: bool = False) -> dict:
        """Everything the page draws. Without `reveal`, the opponent's hidden cards stay hidden."""
        game = self.game
        decision = game.pending
        return {
            **self._board_view(reveal=reveal),
            "steps": len(game.history),
            "can_undo": self.can_undo(),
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

    def replay_view(self, *, reveal: bool = False) -> list[dict]:
        """The human's last move and the agent's moves since: [{event, board}], oldest first. A board is
        a view without the decision and the log, with the lengths of the log and trail at that moment."""
        return [{"event": frame.event, "board": frame.revealed if reveal else frame.hidden} for frame in self.replay]

    def _board_view(self, *, reveal: bool) -> dict:
        game = self.game
        return {
            "seed": self.seed,
            "human": self.human,
            "agent": self.agent_name,
            "agent_label": self.agent_label,
            "deck": self.deck,
            "agent_deck": self.agent_deck,
            "reveal": reveal,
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
            "knocked_out": list(game.knocked_out),  # uids, see Game.knocked_out
            "log_length": len(game.log),
            "trail_length": len(self.trail),
        }

    def _side_view(self, player: PlayerState, reveal: bool) -> dict:
        game = self.game
        hidden = player.index != self.human and not reveal
        face_down = hidden and game.phase == "setup"  # Pokémon are placed face down during setup
        return {
            "index": player.index,
            "label": "You" if player.index == self.human else self.agent_label,
            "active": None if face_down else _slot_view(player.active, (player.index, 0), game.turn),
            "face_down_count": len(player.in_play()) if face_down else 0,
            "bench": [] if face_down else [_slot_view(slot, (player.index, position + 1), game.turn) for position, slot in enumerate(player.bench)],
            "hand": None if hidden else [card.name for card in player.hand],
            "hand_count": len(player.hand),
            "deck": [card.name for card in reversed(player.deck)] if reveal else None,  # top card first
            "deck_count": len(player.deck),
            "deck_top": [] if hidden else [card.name for card in player.deck_top],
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
        decks = [self.deck, self.agent_deck][:: 1 if self.human == 0 else -1]
        mirror = decks == ["absolutions", "absolutions"]  # the default decks
        lines = [
            "from ptcg_rl.engine import Game" + ("" if mirror else ", load_deck"),
            "",
            "",
            f"def test_seed_{self.seed}_after_{len(history)}_steps():",
            f"    game = Game(seed={self.seed})" if mirror else
            f"    game = Game(decks=(load_deck({decks[0]!r}), load_deck({decks[1]!r})), seed={self.seed})",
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
            "deck": self.deck,
            "agent_deck": self.agent_deck,
            "turn": self.game.turn,
            "history": history,
            "prompt": None if decision is None else decision.prompt,
            "test": "\n".join(lines) + "\n",
        }



def published_model(agent_name: str) -> str | None:
    """The model id of "policy:model=<id>[,...]", else None."""
    name, _, parameters = agent_name.partition(":")
    if name != "policy" or not parameters:
        return None
    return dict(item.split("=", 1) for item in parameters.split(",")).get("model")


def _slot_view(slot: PokemonSlot | None, position: tuple[int, int], turn: int) -> dict | None:
    if slot is None:
        return None
    definition = slot.definition
    return {
        "position": position,
        "uid": slot.stack[0].uid,  # follows the Pokémon when it moves (retreat, promotion) or evolves
        "name": slot.name,
        "stack": [card.name for card in slot.stack],
        "hp": definition.hp,
        "damage": slot.damage,
        "energies": [card.name for card in slot.energies],
        "attached": [card.name for card in slot.attached],
        "condition": slot.rotation,
        "poisoned": slot.poisoned,
        "burned": slot.burned,
        "protected": slot.effect_turn(PROTECTED) >= turn,
        "no_attack": slot.has_effect(NO_ATTACK, turn),
        "no_retreat": slot.has_effect(NO_RETREAT, turn),
        "power_used": slot.power_used_turn == turn,
        "retreat": definition.retreat,
    }


def card_catalogue() -> dict[str, dict]:
    """Card name -> what the page needs to draw it. Images come from this server (images.py)."""
    return {
        name: {
            "image": f"/images/{definition.id}.jpg",
            "small": f"/images/{definition.id}.jpg",
            "supertype": definition.supertype,
            "type": definition.type,
            "provides": definition.provides,
        }
        for name, definition in card_db().items()
    }
