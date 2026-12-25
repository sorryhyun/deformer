"""The Hugging Face token added on the page, and the download of the transcriber's weights. Hugging Face is faked."""
import os
import threading
import time

import httpx2
import pytest
from fastapi.testclient import TestClient
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

GOOD = "hf_" + "good"      # not a real token


def refused(kind, status):
    return kind("refused", response=httpx2.Response(status, request=httpx2.Request("GET", "https://huggingface.co")))


@pytest.fixture
def client(server, monkeypatch, tmp_path):
    def whoami(token):
        if token != GOOD:
            raise refused(HfHubHTTPError, 401)
        return {"name": "someone"}
    monkeypatch.setattr("huggingface_hub.whoami", whoami)
    monkeypatch.setattr("huggingface_hub.get_hf_file_metadata", lambda url, token: None)
    monkeypatch.setattr(server.hf, "TOKEN", tmp_path / "hf_token")
    monkeypatch.setattr(server.transcribe, "installed", lambda: True)
    monkeypatch.setattr(server.transcribe, "weights", lambda: None)
    return TestClient(server.app, base_url="http://127.0.0.1", client=("127.0.0.1", 5000))


def test_only_from_this_machine(server, client):
    lan = TestClient(server.app, base_url="http://127.0.0.1", client=("192.168.0.5", 5000))
    assert lan.get("/api/transcribe/setup").status_code == 403
    assert lan.post("/api/transcribe/token", data={"token": GOOD}).status_code == 403
    assert lan.delete("/api/transcribe/token").status_code == 403
    assert lan.post("/api/transcribe/download").status_code == 403
    assert client.post("/api/transcribe/token", data={"token": GOOD}, headers={"Origin": "http://evil.net"}).status_code == 403


def test_token_is_checked_stored_and_never_sent_back(server, client, tmp_path):
    r = client.post("/api/transcribe/token", data={"token": f" {GOOD}\n"})
    assert (r.json()["token"], r.json()["user"], r.json()["access"]) == ("page", "someone", "ok")
    assert GOOD not in r.text and GOOD not in client.get("/api/transcribe/setup?check=true").text
    assert server.hf.token() == (GOOD, "page")
    if os.name != "nt":
        assert (tmp_path / "hf_token").stat().st_mode & 0o777 == 0o600
    for bad in ("hf_bad", "hello", "hf_a b", "hf_키"):       # and the stored one stays
        r = client.post("/api/transcribe/token", data={"token": bad})
        assert r.status_code == 400 and bad not in r.text
    assert server.hf.token() == (GOOD, "page")
    r = client.delete("/api/transcribe/token").json()
    assert (r["token"], r["access"]) == ("", "none") and not (tmp_path / "hf_token").exists()


def test_the_machines_login_is_the_fallback(server, client, monkeypatch):
    monkeypatch.setattr("huggingface_hub.get_token", lambda: "hf_expired")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    r = client.get("/api/transcribe/setup?check=true").json()
    assert (r["token"], r["access"]) == ("login", "bad_token")
    monkeypatch.setenv("HF_TOKEN", "hf_expired")
    assert client.get("/api/transcribe/setup").json()["token"] == "env"


@pytest.mark.parametrize("error,access", [(refused(GatedRepoError, 403), "gated"), (OSError("offline"), "error")])
def test_no_access(client, monkeypatch, error, access):
    def head(url, token):
        raise error
    monkeypatch.setattr("huggingface_hub.get_hf_file_metadata", head)
    assert client.post("/api/transcribe/token", data={"token": GOOD}).json()["access"] == access


def wait(client, status):
    for _ in range(100):
        d = client.get("/api/transcribe/setup").json()["download"]
        if d["status"] == status:
            return d
        time.sleep(0.02)
    raise AssertionError(d)


def test_download(server, client, monkeypatch):
    go, runs = threading.Event(), []

    def download(tqdm_class):
        runs.append(1)
        bar = tqdm_class(total=100, desc="x", unit="B")
        bar.update(10)
        bar.update_transfer(40)            # received, not written yet
        go.wait(5)
        if len(runs) == 2:
            raise OSError("disk full")
    monkeypatch.setattr(server.transcribe, "download", download)
    client.post("/api/transcribe/download")
    assert wait(client, "running")["status"] == "running"
    client.post("/api/transcribe/download")        # a second click does not start another
    for _ in range(100):
        if client.get("/api/transcribe/setup").json()["download"].get("progress") == 0.4:
            break
        time.sleep(0.02)
    else:
        raise AssertionError("no progress")
    go.set()
    wait(client, "done")
    assert len(runs) == 1
    client.post("/api/transcribe/download")
    assert "disk full" in wait(client, "error")["error"]
    monkeypatch.setattr(server.transcribe, "installed", lambda: False)
    assert client.post("/api/transcribe/download").status_code == 400
