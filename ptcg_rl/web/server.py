"""A small local HTTP server: the page in `static/` and a JSON API around one `Session`.

    GET  /api/state?reveal=1     the current view (reveal shows every hidden card)
    GET  /api/cards              card name -> images and type
    GET  /images/<card id>.jpg   card images downloaded by scripts/fetch_images.py
    GET  /api/export             seed, history and a unit-test skeleton
    POST /api/new     {seed?, human?, agent?}
    POST /api/play    {index, steps}   steps: the history length the page saw, to ignore double clicks
    POST /api/undo
    POST /api/load    {seed, history, human?, agent?}

Every POST answers with the new view. After /api/play and /api/new it also carries "replay": the
board after each of the agent's moves since then, for the page to show them one by one, and
after /api/play "warning": the agent's verdict when it thinks the move was a blunder (or null).
Only the standard library is used: one local player needs nothing more.
"""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from ..engine import IllegalAction
from .session import IMAGE_DIR, Session, card_catalogue

STATIC_DIR = Path(__file__).resolve().parent / "static"
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".jpg": "image/jpeg",
    ".png": "image/png",
}


class GameServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], session: Session):
        super().__init__(address, RequestHandler)
        self.session = session
        self.lock = threading.Lock()
        self.cards = card_catalogue()


class RequestHandler(BaseHTTPRequestHandler):
    server: GameServer

    def log_message(self, format: str, *args) -> None:  # keep the terminal quiet
        pass

    def do_GET(self) -> None:
        url = urlparse(self.path)
        query = parse_qs(url.query)
        with self.server.lock:
            if url.path == "/api/state":
                self._send_json(self.server.session.view(reveal=query.get("reveal") == ["1"]))
            elif url.path == "/api/cards":
                self._send_json(self.server.cards)
            elif url.path == "/api/export":
                self._send_json(self.server.session.export())
            elif url.path.startswith("/images/"):
                self._send_file(IMAGE_DIR, url.path.removeprefix("/images/"), cache=True)
            else:
                self._send_file(STATIC_DIR, url.path.lstrip("/") or "index.html")

    def do_POST(self) -> None:
        url = urlparse(self.path)
        try:
            body = self._read_json()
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

    def _apply(self, path: str, body: dict) -> bool:
        """Change the session; True when the agent may have moved since (a new game or a move)."""
        server = self.server
        if path == "/api/new":
            seed = body.get("seed")
            server.session = Session.new(None if seed in (None, "") else int(seed), int(body.get("human", 0)), body.get("agent", "random"))
            return True
        elif path == "/api/play":
            if int(body["steps"]) != len(server.session.game.history):
                return False  # the page was out of date (double click): answer with the current view
            server.session.play(int(body["index"]))
            return True
        elif path == "/api/undo":
            server.session.undo()
        elif path == "/api/load":
            server.session = Session(int(body["seed"]), int(body.get("human", 0)), body.get("agent", "random"),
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

    def _send_file(self, directory: Path, path: str, cache: bool = False) -> None:
        file = (directory / path).resolve()
        if not file.is_file() or directory not in file.parents or file.suffix not in CONTENT_TYPES:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        data = file.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", CONTENT_TYPES[file.suffix])
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "max-age=86400" if cache else "no-store")
        self.end_headers()
        self.wfile.write(data)


def serve(session: Session, host: str = "127.0.0.1", port: int = 8000) -> GameServer:
    """Build the server (call `serve_forever` on it)."""
    return GameServer((host, port), session)
