"""The update button: what counts as a newer release, who may start an update, and replacing the files. GitHub is faked."""
import io
import subprocess
import tarfile
from types import SimpleNamespace

import pytest
import release
import tasks
from fastapi.testclient import TestClient

NEW = {"latest": "v0.4.0", "notes": "notes", "url": "https://github.com/x"}


@pytest.mark.parametrize("tag, expected", [
    ("v0.3.0", (0, 3, 0)), ("v0.3.0-5-g0dfa01b", (0, 3, 0)), ("v0.10.0", (0, 10, 0)), ("", ()), ("main", ()), ("v1/../x", ())])
def test_number(tag, expected):
    assert release.number(tag) == expected


@pytest.fixture
def install(monkeypatch, tmp_path):
    """An installed v0.3.0 whose latest release is v0.4.0, started by tasks.py."""
    root = tmp_path / "deformer"
    for name, text in {"tasks.py": "old", "app/server.py": "old", "app/version.txt": "v0.3.0\n", "app/gone.py": "old",
                       "jobs/a/result.json": "{}", "hf_token": "t"}.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    monkeypatch.setattr(release, "ROOT", root)
    monkeypatch.setattr(tasks, "ROOT", root)
    monkeypatch.setattr(release, "_latest", None)
    monkeypatch.setattr(release, "latest", lambda: NEW)
    monkeypatch.setenv("DEFORMER_CAN_UPDATE", "1")
    monkeypatch.delenv("DEFORMER_UPDATE_CHECK", raising=False)
    monkeypatch.delenv("DEFORMER_UPDATE_ERROR", raising=False)
    release.version.cache_clear()
    yield root
    release.version.cache_clear()


def archive(files={"tasks.py": "new", "app/server.py": "new", "app/version.txt": "v0.4.0\n", "added/x": "new"}):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for name, text in files.items():
            info = tarfile.TarInfo(f"deformer-0.4.0/{name}")
            info.size = len(text)
            t.addfile(info, io.BytesIO(text.encode()))
    return buf.getvalue()


def files(root):
    return {p.relative_to(root).as_posix(): p.read_text() for p in root.rglob("*") if p.is_file() and ".previous" not in p.parts}


def test_status(install, monkeypatch):
    s = release.status()
    assert (s["version"], s["latest"], s["newer"], s["command"]) == ("v0.3.0", "v0.4.0", True, "")

    def offline():
        raise OSError("offline")
    monkeypatch.setattr(release, "latest", offline)
    assert release.status()["newer"]                           # asked less than an hour ago
    assert "offline" in release.status(refresh=True)["error"]
    monkeypatch.setattr(release, "_latest", None)
    monkeypatch.setenv("DEFORMER_UPDATE_CHECK", "0")
    assert "error" not in release.status() and not release.status()["newer"]
    (install / ".git").mkdir()
    assert "git pull" in release.status()["command"]


def test_same_or_unknown_version_is_not_an_update(install, monkeypatch):
    for text in ("v0.4.0", "v0.4.0-2-gabc", "v0.10.0", ""):
        (install / "app" / "version.txt").write_text(text)
        release.version.cache_clear()
        assert not release.status()["newer"]


def test_replace_and_restore(install):
    before = files(install)
    restore = release.replace_files(archive())
    now = files(install)
    assert now["tasks.py"] == now["app/server.py"] == now["added/x"] == "new" and "app/gone.py" not in now
    assert now["jobs/a/result.json"] == "{}" and now["hf_token"] == "t"
    assert (install / ".previous" / "app" / "gone.py").exists() and not (install / ".update_tmp").exists()
    restore()
    assert files(install) == before


@pytest.mark.parametrize("blocked", ["old", "new"])
def test_a_locked_file_undoes_the_replacement(install, monkeypatch, blocked):
    before, move = files(install), release._move

    def locked(src, dst):
        if src.name == "tasks.py" and (dst.parent.name == ".previous") == (blocked == "old") and ".previous" not in src.parts:
            raise PermissionError("locked")
        move(src, dst)
    monkeypatch.setattr(release, "_move", locked)
    with pytest.raises(PermissionError):
        release.replace_files(archive())
    assert files(install) == before


def test_not_a_release(install):
    before = files(install)
    with pytest.raises(ValueError):
        release.replace_files(archive({"README.md": "x"}))
    assert files(install) == before


@pytest.mark.parametrize("fails", [False, True])
def test_update(install, monkeypatch, fails):
    before, seen = files(install), []

    def run(cmd, check=False, **_):
        seen.append((install / "tasks.py").read_text())
        if check and fails:
            raise subprocess.CalledProcessError(1, cmd)
    monkeypatch.setattr(tasks.subprocess, "run", run)
    monkeypatch.setattr(release, "download", lambda tag: archive())
    error = tasks.update(release)
    if fails:           # the old download puts back what the new one may have changed in .venv
        assert error and seen == ["new", "old"] and files(install) == before
    else:
        assert error == "" and seen == ["new"] and files(install)["tasks.py"] == "new"


def test_start_updates_when_the_server_asks(install, monkeypatch):
    calls = []

    def call(cmd, env):
        calls.append((cmd, env))
        return release.EXIT_CODE if len(calls) == 1 else 0
    monkeypatch.setattr(tasks, "VENV_PY", install / "tasks.py")
    monkeypatch.setattr(tasks, "CKPT", install / "tasks.py")
    monkeypatch.setattr(tasks.subprocess, "call", call)
    monkeypatch.setattr(tasks, "update", lambda release: "no network")
    monkeypatch.setattr(tasks, "port_free", lambda host, port: port == 8420)
    monkeypatch.setenv("OPEN", "0")
    monkeypatch.delenv("PORT", raising=False)
    with pytest.raises(SystemExit) as e:
        tasks.cmd_start([])
    assert e.value.code == 0 and calls[0][1]["DEFORMER_CAN_UPDATE"] == "1"
    cmd, env = calls[1]
    assert cmd[1:] == [str(install / "tasks.py"), "start"]
    assert (env["PORT"], env["OPEN"], env["DEFORMER_UPDATE_ERROR"]) == ("8420", "0", "no network")


@pytest.fixture
def client(server, install, monkeypatch):
    monkeypatch.setattr(server, "_uvicorn", SimpleNamespace(should_exit=False), raising=False)
    monkeypatch.setattr(server, "_updating", False)
    return TestClient(server.app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))


def test_api(server, client, install, monkeypatch):
    lan = TestClient(server.app, base_url="http://127.0.0.1", client=("192.168.0.5", 5000))
    assert lan.get("/api/update").status_code == lan.post("/api/update").status_code == 403
    assert client.post("/api/update", headers={"Origin": "http://evil.net"}).status_code == 403
    s = client.get("/api/update").json()
    assert s["newer"] and s["boot"]
    for job in ({"status": "separating"}, {"status": "done", "transcription": {"status": "running"}}):
        server.jobs["a"] = job
        assert client.post("/api/update").status_code == 409
    server.jobs["a"] = {"status": "done", "transcription": {"status": "done"}}
    monkeypatch.setenv("DEFORMER_CAN_UPDATE", "0")
    assert client.post("/api/update").status_code == 400
    monkeypatch.setenv("DEFORMER_CAN_UPDATE", "1")
    assert not server._uvicorn.should_exit
    assert client.post("/api/update").status_code == 200 and server._uvicorn.should_exit and server._updating


def test_api_without_a_new_release(server, client, monkeypatch):
    monkeypatch.setattr(release, "latest", lambda: {**NEW, "latest": "v0.3.0"})
    assert client.post("/api/update").status_code == 400 and not server._uvicorn.should_exit
