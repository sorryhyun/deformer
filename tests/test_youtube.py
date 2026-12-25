"""Links: which login yt-dlp gets, and the signed-out fallback. yt-dlp itself is faked."""
import subprocess
from types import SimpleNamespace

import pytest
import yt_dlp

YT = "https://youtu.be/x"


@pytest.mark.parametrize("url,yes", [
    ("https://youtu.be/x", True), ("https://www.youtube.com/watch?v=x", True), ("https://music.youtube.com/watch?v=x", True),
    ("https://YouTube.com/watch?v=x", True), ("https://notyoutube.com/x", False), ("https://youtube.com.evil.net/x", False),
    ("https://evil.net/?u=youtube.com", False), ("https://youtube.com@evil.net/x", False), ("https://soundcloud.com/x", False)])
def test_is_youtube(server, url, yes):
    assert server.is_youtube(url) is yes


@pytest.mark.parametrize("setting,host,want", [
    ("auto", "127.0.0.1", ("chrome", True)), ("auto", "localhost", ("chrome", True)),
    ("auto", "0.0.0.0", ("", True)), ("auto", "192.168.0.2", ("", True)),       # others could use the login
    ("0", "127.0.0.1", ("", False)), ("", "127.0.0.1", ("", False)), ("off", "127.0.0.1", ("", False)),
    ("chrome:Profile 1", "0.0.0.0", ("chrome:Profile 1", False))])
def test_cookies_browser(server, monkeypatch, setting, host, want):
    monkeypatch.setattr(server, "default_browser", lambda: "chrome")
    assert server.cookies_browser(setting, host) == want


@pytest.mark.skipif("os.name == 'nt'")
@pytest.mark.parametrize("desktop,want", [
    ("google-chrome.desktop", "chrome"), ("chromium_chromium.desktop", "chromium"), ("firefox_firefox.desktop", "firefox"),
    ("microsoft-edge.desktop", "edge"), ("brave-browser.desktop", "brave"), ("org.gnome.Epiphany.desktop", ""), ("", "")])
def test_default_browser(server, monkeypatch, desktop, want):
    monkeypatch.setattr(server.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=desktop + "\n"))
    assert server.default_browser() == want


@pytest.mark.skipif("os.name == 'nt'")
@pytest.mark.parametrize("err", [FileNotFoundError(), subprocess.TimeoutExpired("xdg-settings", 5)])
def test_default_browser_without_xdg_settings(server, monkeypatch, err):
    def run(*a, **k):
        raise err
    monkeypatch.setattr(server.subprocess, "run", run)
    assert server.default_browser() == ""


@pytest.fixture
def fetch(server, monkeypatch, tmp_path):
    """fetch(url, browser, auto, login_ok, info) -> (job, the cookies each yt-dlp attempt got)."""
    def go(url=YT, browser="", auto=False, login_ok=True, info=None):
        attempts = []

        class FakeYDL:
            def __init__(self, opts):
                self.opts = opts
                attempts.append(opts.get("cookiesfrombrowser"))

            def __enter__(self):
                return self

            def __exit__(self, *a):
                pass

            def extract_info(self, url, download):
                return {"title": "Song", "duration": 10, **(info or {})}

            def process_ie_result(self, info, download):
                login = "cookiesfrombrowser" in self.opts
                (tmp_path / "j" / ("input.m4a" if login else "input.webm")).write_bytes(b"x")
                if login and not login_ok:
                    raise yt_dlp.utils.DownloadError("no login")
                return {**info, "acodec": "mp4a.40.2" if login else "opus", "abr": 256.7 if login else 123.4}

        monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
        monkeypatch.setattr(server, "COOKIES_BROWSER", browser)
        monkeypatch.setattr(server, "COOKIES_AUTO", auto)
        (tmp_path / "j").mkdir()
        server.jobs["j"] = {"id": "j", "url": url}
        server.fetch_url("j")
        return server.jobs["j"], attempts
    return go


def test_download_with_login(server, fetch):
    job, attempts = fetch(browser="Chrome:Profile 1")
    assert attempts == [("chrome", "Profile 1", None, None)]
    assert (job["status"], job["input"], job["source"], job["filename"]) == ("queued", "input.m4a", "mp4a 257 kbps", "Song")
    assert server.work.get_nowait() == (server.run_job, "j")


def test_no_login_when_off(fetch):
    job, attempts = fetch()
    assert attempts == [None] and job["source"] == "opus 123 kbps"


def test_other_sites_never_get_the_login(fetch):
    assert fetch(url="https://soundcloud.com/x", browser="chrome")[1] == [None]


@pytest.mark.parametrize("auto", [True, False])
def test_failed_login_retries_signed_out(fetch, auto):
    job, attempts = fetch(browser="chrome", auto=auto, login_ok=False)
    assert attempts == [("chrome", None, None, None), None]
    assert (job["status"], job["input"]) == ("queued", "input.webm")      # not the leftover of the first attempt
    assert job["source"].startswith("opus 123 kbps") and ("로그인 실패" in job["source"]) is not auto


@pytest.mark.parametrize("info", [{"_type": "playlist"}, {"is_live": True}])
def test_playlists_and_live_streams_are_refused(server, fetch, tmp_path, info):
    job, attempts = fetch(browser="chrome", info=info)
    assert job["status"] == "error" and len(attempts) == 1 and server.work.empty()
    assert not (tmp_path / "j").exists()
