"""A small local HTTP server: the page in `static/` and a JSON API around one `Session`.

    GET  /api/state?reveal=1     the current view (reveal shows every hidden card)
    GET  /api/cards              card name -> images and type
    GET  /images/<card id>.jpg   a card's image, downloaded the first time it is asked for (images.py)
    GET  /api/export             seed, history and a unit-test skeleton
    GET  /api/options            the decks, the built-in agents and the published models (with their matchups)
    GET  /api/update             packaged game only: version and update status
    POST /api/update  {run}      download the offered release for the next launch
    POST /api/new     {seed?, human?, agent?, deck?, agent_deck?}
    POST /api/play    {index, steps}   steps: the history length the page saw, to ignore double clicks
    POST /api/puzzle  {number, choice?}   show a puzzle or grade a move, independent of the session
    POST /api/undo
    POST /api/load    {seed, history, human?, agent?, deck?, agent_deck?}
    GET  /api/tab                keep the desktop app alive while the tab is open
    POST /api/quit    {token}    stop the local desktop app

Every game POST answers with the new view. After /api/play and /api/new it also carries "replay": the
board after each of the agent's moves since then, for the page to show them one by one, and
after /api/play "warning": the agent's verdict when it thinks the move was a blunder (or null).
Only the standard library is used: one local player needs nothing more. A published model
(`policy:model=id`) is downloaded during the /api/new that first asks for it.
"""

from __future__ import annotations

import json
import secrets
import threading
from contextlib import contextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from ..agents import AGENTS, TrainedPolicy
from ..engine import IllegalAction, deck_names
from ..play_updates import Updater
from ..rl.hub import Manifest
from . import images
from .puzzles import PuzzlePack
from .session import Session, card_catalogue

STATIC_DIR = Path(__file__).resolve().parent / "static"
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".jpg": "image/jpeg",
    ".png": "image/png",
}


class DesktopSession:
    """Track connected tabs, allowing time to reload or reopen the last one."""

    GRACE_SECONDS = 30

    def __init__(self, server: GameServer):
        self.server = server
        self.token = secrets.token_urlsafe()
        self.lock = threading.Lock()
        self.tabs = 0
        self.timer = None

    def schedule_exit(self):
        self.timer = threading.Timer(self.GRACE_SECONDS, self.server.shutdown)
        self.timer.daemon = True
        self.timer.start()

    @contextmanager
    def connected(self):
        with self.lock:
            if self.timer:
                self.timer.cancel()
            self.tabs += 1
        try:
            yield
        finally:
            with self.lock:
                self.tabs -= 1
                if not self.tabs:
                    self.schedule_exit()


class GameServer(ThreadingHTTPServer):
    daemon_threads = True
    desktop: DesktopSession | None = None

    def __init__(self, address: tuple[str, int], session: Session):
        super().__init__(address, RequestHandler)
        self.session = session
        self.lock = threading.Lock()
        self.cards = card_catalogue()
        self.puzzles: PuzzlePack | None = None
        self.updater: Updater | None = None

    def enable_desktop(self, *, auto_exit: bool) -> None:
        if self.server_address[0] == "127.0.0.1":
            self.desktop = DesktopSession(self)
            if auto_exit:
                self.desktop.schedule_exit()  # also exit if no browser ever connects


class RequestHandler(BaseHTTPRequestHandler):
    server: GameServer

    def log_message(self, format: str, *args) -> None:  # keep the terminal quiet
        pass

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path == "/api/update":
            updater = self.server.updater
            self._send_json(updater.status() if updater else {"state": "disabled"})
            return
        query = parse_qs(url.query)
        if url.path == "/api/tab":
            self._watch_tab(query.get("token", [None])[0])
            return
        if url.path.startswith("/images/"):  # outside the lock: a download must not hold up the game
            self._send_image(url.path.removeprefix("/images/"))
            return
        with self.server.lock:
            if url.path == "/api/state":
                self._send_json(self.server.session.view(reveal=query.get("reveal") == ["1"]))
            elif url.path == "/api/cards":
                self._send_json(self.server.cards)
            elif url.path == "/api/export":
                self._send_json(self.server.session.export())
            elif url.path == "/api/options":
                data = options()
                if pack := self.server.puzzles:
                    data["puzzles"] = {"count": len(pack.items), "checkpoint": pack.checkpoint}
                if self.server.desktop:
                    data["desktopToken"] = self.server.desktop.token
                self._send_json(data)
            else:
                self._send_file(STATIC_DIR, url.path.lstrip("/") or "index.html")

    def do_POST(self) -> None:
        url = urlparse(self.path)
        try:
            if url.path == "/api/update":
                self._update()
                return
            body = self._read_json()
            if url.path == "/api/puzzle" and self.server.puzzles:
                self._send_json(self.server.puzzles.request(body["number"], body.get("choice")))
                return
            if self.path == "/api/quit":
                desktop = self.server.desktop
                if not desktop or body.get("token") != desktop.token or not self._local_origin():
                    self._send_json({"error": "Quit is only available in the local app"}, HTTPStatus.FORBIDDEN)
                    return
                self._send_json({"stopped": True})
                self.server.shutdown()  # request handlers run outside the serving thread
                return
            with self.server.lock:
                moved = self._apply(url.path, body)
                reveal = bool(body.get("reveal"))
                session = self.server.session
                view = session.view(reveal=reveal)
                view["replay"] = session.replay_view(reveal=reveal) if moved else []
                view["warning"] = session.warning if moved and url.path == "/api/play" else None
                self._send_json(view)
        except (ValueError, KeyError, TypeError, IllegalAction) as error:
            self._send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    def _update(self) -> None:
        # A foreign website must not be able to trigger a local software install.
        updater = self.server.updater
        if not updater or not self._local_origin() or self.headers.get_content_type() != "application/json":
            self._send_json({"error": "Updates require the local game page."}, HTTPStatus.FORBIDDEN)
            return
        run = self._read_json()["run"]
        if type(run) is not int:
            raise ValueError("Invalid release number")
        self._send_json(updater.status(run))

    def _local_origin(self) -> bool:
        port = self.server.server_port
        host = self.headers.get("Host")
        return host in {f"127.0.0.1:{port}", f"localhost:{port}"} and self.headers.get("Origin") == f"http://{host}"

    def _watch_tab(self, token: str | None) -> None:
        desktop = self.server.desktop
        if not desktop or token != desktop.token:
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        # EventSource reconnects on interruption. No JS timers to throttle in background tabs.
        with desktop.connected():
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b": connected\n\n")
            try:
                self.rfile.read(1)  # EOF when the browser closes this HTTP/1.0 connection
            except ConnectionError:
                pass

    def _apply(self, path: str, body: dict) -> bool:
        """Change the session; True when the agent may have moved since (a new game or a move)."""
        server = self.server
        if path == "/api/new":
            seed = body.get("seed")
            server.session = Session.new(
                None if seed in (None, "") else int(seed), int(body.get("human", 0)), body.get("agent", "random"), *_decks(body)
            )
            return True
        elif path == "/api/play":
            if int(body["steps"]) != len(server.session.game.history):
                return False  # the page was out of date (double click): answer with the current view
            server.session.play(int(body["index"]))
            return True
        elif path == "/api/undo":
            server.session.undo()
        elif path == "/api/load":
            server.session = Session(int(body["seed"]), int(body.get("human", 0)), body.get("agent", "random"), *_decks(body),
                                     history=[int(index) for index in body["history"]])
        else:
            raise ValueError(f"unknown action {path}")
        return False

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"{}")

    def _send_json(self, payload, status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_image(self, name: str) -> None:
        """A card's image, by `<card id>.jpg`: only ids of data/cards.json are looked up."""
        path = images.ensure_image(name.removesuffix(".jpg"))
        if path is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        self._send_file(images.IMAGE_DIR, path.name, cache=True)

    def _send_file(self, directory: Path, path: str, cache: bool = False) -> None:
        file = (directory / path).resolve()
        if not file.is_file() or directory not in file.parents or file.suffix not in CONTENT_TYPES:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        data = file.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", CONTENT_TYPES[file.suffix])
        if file.suffix == ".html":
            self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "max-age=86400" if cache else "no-store")
        self.end_headers()
        self.wfile.write(data)


def _decks(body: dict) -> tuple[str, str]:
    """(the human's deck, the agent's deck) of a request; the Absolutions mirror by default."""
    return str(body.get("deck") or "absolutions"), str(body.get("agent_deck") or "absolutions")


def options() -> dict:
    """What the page offers before a new game: the decks, and the agents that can play each matchup.

    A built-in agent plays the matchups whose two decks it knows; a published model only the sides
    listed in data/models.json."""
    manifest = Manifest.read()
    return {
        "decks": deck_names(),
        "agents": [name for name, agent in AGENTS.items() if agent is not TrainedPolicy],
        # The decks each built-in agent knows; null: any deck.
        "agent_decks": {name: None if agent.decks is None else sorted(agent.decks) for name, agent in AGENTS.items() if agent is not TrainedPolicy},
        "models": [
            {"id": entry.id, "author": entry.author, "notes": entry.notes, "plays": [{"deck": side.deck, "against": side.against} for side in entry.plays]}
            for entry in manifest.models
        ],
    }


def serve(session: Session, host: str = "127.0.0.1", port: int = 8000) -> GameServer:
    """Build the server (call `serve_forever` on it)."""
    return GameServer((host, port), session)
