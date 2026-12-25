"""What only the server's own machine gets: log, local folders, the cookies.txt login."""
import asyncio

import pytest
from fastapi.testclient import TestClient

COOKIE = ".youtube.com\tTRUE\t/\tTRUE\t0\tLOGIN_INFO\tx"


@pytest.fixture
def client(server):
    return TestClient(server.app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))


def test_only_from_this_machine(server, client):
    assert client.get("/api/folders").status_code == 200
    assert client.get("/api/folders", headers={"Host": "evil.net"}).status_code == 403              # DNS rebinding
    assert client.delete("/api/youtube/cookies", headers={"Origin": "http://evil.net"}).status_code == 403
    lan = TestClient(server.app, base_url="http://127.0.0.1", client=("192.168.0.5", 5000))
    for path in ("/api/logs", "/api/folders", "/api/folders/events?path=/", "/api/youtube"):
        assert lan.get(path).status_code == 403
    assert lan.post("/api/separate_local", data={"path": "x.wav"}).status_code == 403


def test_local_file_is_copied_and_queued(server, client, tmp_path):
    src = tmp_path / "노래.MP3"
    src.write_bytes(b"data")
    job_id = client.post("/api/separate_local", data={"path": str(src), "overlap": "0"}).json()["id"]
    assert (tmp_path / job_id / "input.mp3").read_bytes() == b"data"
    assert server.jobs[job_id]["filename"] == "노래.MP3" and server.work.get_nowait() == (server.run_job, job_id)


def test_local_file_must_be_audio(client, tmp_path):
    (tmp_path / "secret.txt").write_text("x")
    for name in ("secret.txt", "missing.wav"):
        assert client.post("/api/separate_local", data={"path": str(tmp_path / name)}).status_code == 400


def test_folder_changes_are_seen(tmp_path):
    import folders

    async def run():
        gen = folders.changes(tmp_path)
        assert await anext(gen) == []
        pending = asyncio.ensure_future(anext(gen))
        await asyncio.sleep(0.5)
        (tmp_path / "note.txt").write_text("x")
        (tmp_path / "a.wav").write_bytes(b"x")
        files = await asyncio.wait_for(pending, 5)
        await gen.aclose()
        return files
    assert [f["name"] for f in asyncio.run(run())] == ["a.wav"]


def test_cookies_file(server, client, tmp_path, monkeypatch):
    monkeypatch.setattr(server.youtube, "COOKIES", tmp_path / "cookies.txt")
    monkeypatch.setattr(server.youtube, "_probe", lambda opts: {"state": "opus256"})
    assert client.get("/api/youtube").json()["state"] == "none"

    def add(text):
        return client.post("/api/youtube/cookies", files={"file": ("c.txt", text.encode())})
    assert add("hello").status_code == 400
    assert add(COOKIE + "\n" + COOKIE.replace("youtube.com", "bank.com")).json() == {"state": "opus256", "via": "cookies.txt", "file": True}
    saved = (tmp_path / "cookies.txt").read_text()
    assert COOKIE in saved and "bank.com" not in saved
    assert server.youtube.login("chrome")[1] == {"cookiefile": str(tmp_path / "cookies.txt")}        # before the browser
    assert client.delete("/api/youtube/cookies").json()["state"] == "none"
    monkeypatch.setattr(server, "LOGIN_ALLOWED", False)
    assert client.get("/api/youtube").json()["state"] == "off"


def test_log_lines(capsys):
    import sys

    import logs
    start, _ = logs.since(0)
    tee = logs.Tee(sys.stdout)
    tee.write("par")
    tee.write("tial\n10%\r20%\n\nrest")
    assert [line.split(" ", 1)[1] for line in logs.since(start)[1]] == ["partial", "20%"]
