"""The CLI and the packaged game share the same launcher."""

import errno
import runpy
import sys
import threading
import webbrowser
from pathlib import Path
from unittest.mock import Mock

import pytest

from ptcg_rl.web import images
from ptcg_rl.web.server import DesktopSession

PLAY = Path(__file__).resolve().parents[1] / "scripts" / "play.py"


@pytest.mark.parametrize(
    "args, address, url",
    [
        ([], ("127.0.0.1", 8000), "http://127.0.0.1:8000"),
        (["--host", "0.0.0.0", "--port", "0"], ("0.0.0.0", 45678), "http://127.0.0.1:45678"),
        (["--host", "192.0.2.1", "--port", "9000"], ("192.0.2.1", 9000), "http://192.0.2.1:9000"),
        (["--no-browser"], ("127.0.0.1", 8000), None),
    ],
)
def test_play_opens_the_listening_address(monkeypatch, capsys, args, address, url):
    server = Mock(server_address=address)
    browser = Mock(return_value=True)
    monkeypatch.setattr(sys, "argv", [str(PLAY), *args])
    monkeypatch.setattr("ptcg_rl.web.serve", Mock(return_value=server))
    monkeypatch.setattr(images, "prefetch", Mock())
    monkeypatch.setattr(webbrowser, "open_new_tab", browser)
    monkeypatch.setattr(threading.Thread, "start", threading.Thread.run)

    runpy.run_path(str(PLAY), run_name="__main__")

    server.serve_forever.assert_called_once()
    if url is None:
        browser.assert_not_called()
    else:
        browser.assert_called_once_with(url)
        assert url in capsys.readouterr().out


@pytest.mark.parametrize("failure", [False, OSError("no browser")])
def test_browser_failure_prints_the_manual_url(monkeypatch, capsys, failure):
    monkeypatch.setattr(webbrowser, "open_new_tab", Mock(side_effect=[failure]))
    runpy.run_path(str(PLAY))["open_browser"]("http://127.0.0.1:9000")
    assert "Open http://127.0.0.1:9000 manually" in capsys.readouterr().out


def test_packaged_app_falls_back_to_a_free_port(monkeypatch):
    server = Mock(server_address=("127.0.0.1", 45678))
    serve = Mock(side_effect=[OSError(errno.EADDRINUSE, "busy"), server])
    browser = Mock(return_value=True)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "argv", [str(PLAY)])
    monkeypatch.setattr("ptcg_rl.web.serve", serve)
    monkeypatch.setattr(images, "prefetch", Mock())
    monkeypatch.setattr(webbrowser, "open_new_tab", browser)
    monkeypatch.setattr(threading.Thread, "start", threading.Thread.run)
    runpy.run_path(str(PLAY), run_name="__main__")
    assert [call.args[2] for call in serve.call_args_list] == [8000, 0]
    server.enable_desktop.assert_called_once_with(auto_exit=True)
    browser.assert_called_once_with("http://127.0.0.1:45678")


def test_desktop_exit_waits_for_the_last_tab_and_allows_reload(monkeypatch):
    server = Mock()
    startup, closed, reopened = Mock(), Mock(), Mock()
    timer = Mock(side_effect=[startup, closed, reopened])
    monkeypatch.setattr(threading, "Timer", timer)
    desktop = DesktopSession(server)
    desktop.schedule_exit()
    with desktop.connected():
        startup.cancel.assert_called_once()
        with desktop.connected():
            pass
        timer.assert_called_once_with(30, server.shutdown)
    closed.start.assert_called_once()
    with desktop.connected():
        closed.cancel.assert_called_once()
    reopened.start.assert_called_once()
