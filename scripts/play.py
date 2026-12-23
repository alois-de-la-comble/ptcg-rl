"""Play against an agent in the browser.

    uv run python scripts/play.py                     # then open http://127.0.0.1:8000
    uv run python scripts/play.py --seed 42 --seat 1  # replay a given game, sitting in seat 1
"""

from __future__ import annotations

import argparse
import sys
from contextlib import nullcontext
from pathlib import Path

from ptcg_rl import play_updates
from ptcg_rl.agents import AGENTS, make_agent
from ptcg_rl.web import Session, serve
from ptcg_rl.web import images


def main() -> None:
    updater = play_updates.start()
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", action="store_true", help="use the original bundle and disable updates")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--seed", type=int, help="seed of the first game (random by default)")
    parser.add_argument("--seat", type=int, choices=(0, 1), default=0, help="your seat; who goes first is a coin flip")
    parser.add_argument(
        "--agent", default="random", help=f"{', '.join(AGENTS)}, optionally with settings: greedy:reply=1"
    )
    args = parser.parse_args()
    make_agent(args.agent)  # fail now on an unknown agent or setting

    server = serve(Session.new(args.seed, args.seat, args.agent), args.host, args.port)
    if updater:
        images.IMAGE_DIR = updater.root / "_internal" / "data" / "images"
        if server.server_address[0] == "127.0.0.1":
            server.updater = updater
    images.prefetch()  # the card images missing from data/images/, in the background
    print(f"Playing against {args.agent} on http://{args.host}:{args.port}  (Ctrl+C to stop)")
    try:
        with play_updates.keep_in_use(Path(sys.executable).resolve().parent) if updater else nullcontext():
            if updater:
                updater.prune()
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
