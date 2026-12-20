"""Play against an agent in the browser.

    uv run python scripts/play.py                     # opens the game in your default browser
    uv run python scripts/play.py --seed 42 --seat 1  # replay a given game, sitting in seat 1
"""

from __future__ import annotations

import argparse
import errno
import sys
import threading
import webbrowser
from contextlib import nullcontext
from pathlib import Path

from ptcg_rl import play_updates
from ptcg_rl.agents import AGENTS, make_agent
from ptcg_rl.web import Session, serve
from ptcg_rl.web import images
from ptcg_rl.web.puzzles import PuzzlePack


def open_browser(url: str) -> None:
    try:
        if webbrowser.open_new_tab(url):
            return
    except (OSError, webbrowser.Error):
        pass
    print(f"Could not launch a browser. Open {url} manually.", flush=True)


def main() -> None:
    updater = play_updates.start()
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", action="store_true", help="use the original bundle and disable updates")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, help="listen on this port (default 8000, 0 for a free port)")
    parser.add_argument("--no-browser", action="store_true", help="start the server without opening a browser")
    parser.add_argument("--puzzles", type=Path, help="open a pack saved by create puzzles")
    parser.add_argument("--seed", type=int, help="seed of the first game (random by default)")
    parser.add_argument("--seat", type=int, choices=(0, 1), default=0, help="your seat; who goes first is a coin flip")
    parser.add_argument(
        "--agent", default="random", help=f"{', '.join(AGENTS)}, optionally with settings: greedy:reply=1"
    )
    parser.add_argument("--deck", default="absolutions", help="your deck")
    parser.add_argument("--agent-deck", default="absolutions", help="opponent deck")
    args = parser.parse_args()
    make_agent(args.agent)  # fail now on an unknown agent or setting

    packaged = getattr(sys, "frozen", False)
    session = Session.new(args.seed, args.seat, args.agent, args.deck, args.agent_deck)
    try:
        server = serve(session, args.host, 8000 if args.port is None else args.port)
    except OSError as error:
        if not packaged or args.port is not None or error.errno != errno.EADDRINUSE:
            raise
        server = serve(session, args.host, 0)
    if args.puzzles:
        server.puzzles = PuzzlePack(args.puzzles)
    if packaged:
        server.enable_desktop(auto_exit=not args.no_browser)
    if updater:
        if sys.platform != "darwin":
            images.IMAGE_DIR = updater.root / "_internal" / "data" / "images"
        if server.server_address[0] == "127.0.0.1":
            server.updater = updater
    images.prefetch()  # the card images missing from data/images/, in the background
    host, port = server.server_address
    if host == "0.0.0.0":
        host = "127.0.0.1"
    url = f"http://{host}:{port}"
    if not packaged:
        print(f"Playing against {args.agent} on {url}  (Ctrl+C to stop)", flush=True)
    try:
        with play_updates.keep_in_use(play_updates.current_bundle()) if updater else nullcontext():
            if updater:
                updater.prune()
            if not args.no_browser:
                # The socket is listening. Some browser launchers block until the tab closes.
                threading.Thread(target=open_browser, args=(url,), daemon=True).start()
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
