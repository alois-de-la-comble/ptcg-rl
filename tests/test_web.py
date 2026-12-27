import json
import sys
import threading
import urllib.error
import urllib.request

import pytest

from ptcg_rl.engine import Game
from ptcg_rl.web import Session, card_catalogue, images, serve


def play_until_main(session: Session) -> None:
    while not session.game.done and session.game.pending.kind != "main":
        session.play(0)


def test_the_game_always_waits_on_the_human():
    for seed in range(5):
        for human in (0, 1):
            session = Session(seed, human, "random")
            for _ in range(30):
                if session.game.done:
                    break
                assert session.game.pending.player == human
                assert session.view()["decision"] is not None
                session.play(len(session.game.pending.options) - 1)


def test_hidden_cards_stay_hidden_unless_revealed():
    session = Session(4, 0, "random")
    play_until_main(session)
    view = session.view()
    me, opponent = view["players"]
    assert me["hand"] and opponent["hand"] is None and opponent["hand_count"] > 0
    assert me["deck"] is None and opponent["deck"] is None
    assert all(prize is None for prize in me["prizes"] + opponent["prizes"])
    revealed = session.view(reveal=True)["players"][1]
    assert revealed["hand"] == [card.name for card in session.game.players[1].hand]
    assert revealed["deck"][0] == session.game.players[1].deck[-1].name  # top card first
    assert None not in revealed["prizes"]


def test_the_opponents_pokemon_are_face_down_during_setup():
    session = Session(0, 0, "random")
    assert session.game.phase == "setup"
    opponent = session.view()["players"][1]
    assert opponent["active"] is None and opponent["bench"] == []


def test_undo_restores_the_game_and_the_agent():
    session = Session(9, 0, "random")
    play_until_main(session)
    before = (list(session.game.history), list(session.game.log), session.view())
    session.play(session.game.pending.find(kind="end_turn"))
    after_once = list(session.game.history)
    assert session.undo()
    assert (session.game.history, session.game.log, session.view()) == before
    session.play(session.game.pending.find(kind="end_turn"))
    assert session.game.history == after_once  # the agent plays the same moves again


def test_undo_stops_at_the_first_decision():
    session = Session(2, 1, "random")
    assert not session.undo()
    assert not session.view()["can_undo"]


def test_export_replays_to_the_same_position():
    session = Session(5, 1, "random")
    for _ in range(12):
        if session.game.done:
            break
        session.play(0)
    exported = session.export()
    loaded = Session(exported["seed"], exported["human"], exported["agent"], history=exported["history"])
    assert loaded.game.history == session.game.history and loaded.game.log == session.game.log
    namespace: dict = {}
    exec(exported["test"], namespace)
    namespace[f"test_seed_5_after_{len(exported['history'])}_steps"]()


def test_human_cannot_answer_the_agents_decision():
    session = Session(3, 0, "random")
    session.game = Game(seed=3)
    while session.game.pending.player == 0:
        session.game.step(0)
    with pytest.raises(ValueError):
        session.play(0)


def test_server_round_trip():
    server = serve(Session(1, 0, "random"), port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def post(path, body):
        request = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request) as response:
            return json.load(response)

    try:
        with urllib.request.urlopen(base + "/") as response:
            assert b"<title>" in response.read()
        with urllib.request.urlopen(base + "/api/state") as response:
            state = json.load(response)
        steps = state["steps"]
        stale = post("/api/play", {"index": 0, "steps": steps + 5})  # out of date: ignored
        assert stale["steps"] == steps
        played = post("/api/play", {"index": 0, "steps": steps})
        assert played["steps"] > steps
        assert post("/api/new", {"seed": 77, "human": 1})["seed"] == 77
        with urllib.request.urlopen(base + "/api/cards") as response:
            cards = json.load(response)
        # Every image is served by this server (images.py), never hotlinked.
        remote = [name for name, card in cards.items() if not card["image"].startswith("/images/")]
        assert not remote
    finally:
        server.shutdown()
        server.server_close()


def test_blocked_desktop_library_reports_an_error_and_keeps_the_game(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setitem(sys.modules, "ptcg_rl.rl.onnx_policy", None)
    original = Session(1, 0, "random")
    with serve(original, port=0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            body = json.dumps({"agent": "policy:model=alois-destiny-mirror-v1"}).encode()
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(base + "/api/new", body, timeout=5)
            assert exc.value.code == 500
            assert "NumPy or ONNX Runtime" in json.load(exc.value)["error"]
            assert server.session is original
            with urllib.request.urlopen(base + "/api/state", timeout=5) as response:
                assert json.load(response)["agent"] == "random"
        finally:
            server.shutdown()


def test_only_the_local_desktop_page_can_quit_its_server():
    server = serve(Session(1, 0, "random"), port=0)
    base = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def quit_app(token, origin=base):
        req = urllib.request.Request(base + "/api/quit", json.dumps({"token": token}).encode(), {"Origin": origin})
        with urllib.request.urlopen(req, timeout=5) as response:
            return json.load(response)

    try:
        with urllib.request.urlopen(base + "/api/options") as response:
            assert "desktopToken" not in json.load(response)
        with pytest.raises(urllib.error.HTTPError, match="403"):
            quit_app(None)
        server.enable_desktop(auto_exit=False)
        with urllib.request.urlopen(base + "/api/options") as response:
            token = json.load(response)["desktopToken"]
        with pytest.raises(urllib.error.HTTPError, match="403"):
            quit_app("stale")
        with pytest.raises(urllib.error.HTTPError, match="403"):
            quit_app(token, "https://example.org")
        assert quit_app(token) == {"stopped": True}
        thread.join(timeout=5)
        assert not thread.is_alive()
    finally:
        server.shutdown()
        server.server_close()


def test_card_images_are_downloaded_the_first_time_they_are_asked_for(tmp_path, monkeypatch):
    downloads = []

    def fake_download(card_id, url):
        downloads.append(card_id)
        if card_id == "ex9-84":
            raise urllib.error.URLError("offline")
        path = tmp_path / f"{card_id}.jpg"
        path.write_bytes(b"\xff\xd8\xff fake jpeg")
        return path

    monkeypatch.setattr(images, "IMAGE_DIR", tmp_path)
    monkeypatch.setattr(images, "download", fake_download)
    server = serve(Session(1, 0, "random"), port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        url = base + card_catalogue()["Absol ex"]["image"]
        for _ in range(2):
            with urllib.request.urlopen(url) as response:
                assert response.headers["Content-Type"] == "image/jpeg"
                assert response.read(3) == b"\xff\xd8\xff"
        assert downloads == ["ex16-92"]  # once: the second request finds it in data/images/
        for path in ("/images/ex9-84.jpg", "/images/unknown.jpg", "/images/../cards.json"):  # offline, not a card
            with pytest.raises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(base + path)
            assert error.value.code == 404
        assert downloads == ["ex16-92", "ex9-84"]
        with urllib.request.urlopen(base + "/images/back.jpg") as response:  # face-down cards (style.css)
            assert response.headers["Content-Type"] == "image/jpeg"
        assert downloads[-1] == "back"
    finally:
        server.shutdown()
        server.server_close()


def test_the_replay_shows_the_humans_move_then_each_agent_move():
    session = Session(9, 0, "random")
    play_until_main(session)
    session.play(session.game.pending.find(kind="end_turn"))
    frames = session.replay_view()
    assert frames[0]["event"]["player"] == 0 and frames[0]["event"]["kind"] == "end_turn"
    assert len(frames) > 2 and all(frame["event"]["player"] == 1 for frame in frames[1:])
    lengths = [frame["board"]["log_length"] for frame in frames]
    assert lengths == sorted(lengths) and lengths[-1] == len(session.game.log)
    assert frames[-1]["board"]["trail_length"] == len(session.trail)
    assert all(frame["board"]["players"][1]["hand"] is None for frame in frames)  # hidden stays hidden
    assert session.replay_view(reveal=True)[-1]["board"]["players"][1]["hand"] is not None
    final = session.view()
    assert {key: final[key] for key in frames[-1]["board"] if key in final} == {key: value for key, value in frames[-1]["board"].items() if key in final}
    session.undo()
    assert session.replay_view() == []


def test_the_replay_shows_attacks_next_to_the_attacker():
    for seed in range(20):
        session = Session(seed, 0, "random")
        while not session.game.done:
            attacks = [frame["event"] for frame in session.replay_view() if frame["event"]["highlight"] == "attack"]
            if attacks and attacks[-1]["player"] == 1:
                event = attacks[-1]
                assert event["actor"] == (1, 0) and event["title"] in event["label"]
                return
            session.play(len(session.game.pending.options) - 1)
    pytest.fail("the random agent never attacked")


class Judge:
    """Wraps an agent with an `assess` that is sure the first option is best."""

    def __init__(self, agent):
        self.agent = agent

    def choose(self, observation):
        return self.agent.choose(observation)

    def assess(self, observation):
        count = len(observation["decision"]["options"])
        return [0.96] + [0.04 / (count - 1)] * (count - 1), 0.25


def test_a_blunder_against_a_judging_agent_leaves_a_warning():
    session = Session(9, 0, "random")
    play_until_main(session)
    session.agent = Judge(session.agent)
    session.play(0)  # the move it likes: no warning
    assert session.warning is None
    play_until_main(session)
    decision = session.game.pending
    last = len(decision.options) - 1
    session.play(last)
    warning = session.warning
    assert warning["chosen"] == decision.options[last].label and warning["best"] == decision.options[0].label
    assert warning["chosen_probability"] < Session.WARN_BELOW <= Session.CONFIDENT <= warning["best_probability"]
    steps = len(session.game.history)
    assert session.undo() and session.game.pending.options == decision.options and session.warning is None
    assert len(session.game.history) < steps


def test_no_warning_without_a_judging_agent():
    session = Session(9, 0, "random")
    play_until_main(session)
    session.play(len(session.game.pending.options) - 1)
    assert session.warning is None


def test_undo_after_the_game_ends_goes_back_to_the_last_decision():
    for seed in range(30):
        session = Session(seed, 0, "random")
        while not session.game.done:
            before = (list(session.game.history), session.game.pending.options)
            session.play(len(session.game.pending.options) - 1)
        if not session.checkpoints:
            continue
        assert session.view()["can_undo"] and session.undo()
        assert (session.game.history, session.game.pending.options) == before
        return


def test_the_replay_follows_the_cards_an_effect_picks_until_it_is_done():
    runs = 0
    for seed in range(6):
        if runs:
            break
        session = Session(seed, 0, "greedy:reply=1")
        while not session.game.done:
            decision = session.game.pending
            session.play(decision.find(kind="end_turn") if decision.has(kind="end_turn") else 0)
            selections = [frame["event"].get("selection") for frame in session.replay_view()]
            for previous, selection in zip([None, *selections], selections):
                if selection is None:
                    continue
                same = previous is not None and not previous["done"]
                if same:  # the same effect goes on: its cards add up
                    assert (previous["source"], previous["kind"]) == (selection["source"], selection["kind"])
                    assert selection["cards"][: len(previous["cards"])] == previous["cards"]
                else:
                    assert len(selection["cards"]) <= 1
                runs += selection["done"] and len(selection["cards"]) > 1
    assert runs, "no effect picked several cards"


def test_each_board_lists_the_pokemon_knocked_out_so_far():
    def uids(board):
        return {slot["uid"] for side in board["players"] for slot in [side["active"], *side["bench"]] if slot}

    session = Session(0, 0, "greedy:reply=1")
    seen = 0
    while not session.game.done:
        before = session.view()
        decision = session.game.pending
        session.play(decision.find(kind="end_turn") if decision.has(kind="end_turn") else 0)
        for board in [frame["board"] for frame in session.replay_view()]:
            for uid in set(board["knocked_out"]) - set(before["knocked_out"]):
                assert uid in uids(before) and uid not in uids(board)
                seen += 1
            before = board
    assert seen and session.view()["knocked_out"] == session.game.knocked_out
