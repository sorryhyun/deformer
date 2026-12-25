"""HTTP API and the worker's startup."""
import json
import os
import threading

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(server):
    return TestClient(server.app)      # not entered as a context manager, so the worker does not start


def test_upload_queues_a_job(server, client, tmp_path):
    r = client.post("/api/separate", files={"file": ("Song.WAV", b"data")}, data={"overlap": "0.25"})
    job_id = r.json()["id"]
    assert (tmp_path / job_id / "input.wav").read_bytes() == b"data"
    assert server.work.get_nowait() == (server.run_job, job_id)
    j = client.get(f"/api/jobs/{job_id}").json()
    assert (j["status"], j["overlap"], j["filename"], j["queue"]) == ("queued", 0.25, "Song.WAV", 0)


@pytest.mark.parametrize("overlap", ["-0.1", "0.95", "1", "nan"])
def test_bad_overlap(client, tmp_path, overlap):
    assert client.post("/api/separate", files={"file": ("a.wav", b"")}, data={"overlap": overlap}).status_code == 400
    r = client.post("/api/separate_url", data={"url": "https://youtu.be/x", "overlap": overlap})
    assert r.status_code == 400
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("url", ["file:///etc/passwd", "youtu.be/x", ""])
def test_bad_url(client, url):
    assert client.post("/api/separate_url", data={"url": url}).status_code in (400, 422)


def test_finished_job_survives_a_restart(client, tmp_path):
    (tmp_path / "abc").mkdir()
    (tmp_path / "abc" / "result.json").write_text(json.dumps({"id": "abc", "status": "done"}))
    assert client.get("/api/jobs/abc").json()["status"] == "done"
    assert client.get("/api/jobs/nope").status_code == 404


def test_job_list(client, tmp_path):
    def result(name, text):
        (tmp_path / name).mkdir()
        (tmp_path / name / "result.json").write_text(text)
        os.utime(tmp_path / name / "result.json", (100, 100))
    result("old", json.dumps({"id": "old", "status": "done", "stems": []}))                       # no `created`: file time
    result("older", json.dumps({"id": "older", "status": "done", "stems": [], "created": 50}))
    result("broken", '{"id": ')
    new = client.post("/api/separate", files={"file": ("a.wav", b"")}).json()["id"]
    found = client.get("/api/jobs").json()
    assert [j["id"] for j in found] == [new, "old", "older"]
    assert found[0]["status"] == "queued" and "stems" not in found[1]


def test_job_files_stay_inside_the_jobs_folder(server, client, tmp_path):
    from fastapi import HTTPException
    (tmp_path / "abc").mkdir()
    (tmp_path / "abc" / "drums.flac").write_bytes(b"flac")
    assert client.get("/jobs/abc/drums.flac").content == b"flac"
    for job_id, name in (("..", "conftest.py"), ("abc", "../../secret"), ("abc", "/etc/passwd"), ("abc", "nope.flac")):
        with pytest.raises(HTTPException) as e:
            server.job_file(job_id, name)
        assert e.value.status_code == 404


def test_page_is_served(client):
    assert "DeFormer" in client.get("/").text


def test_worker_starts_with_the_server_not_on_import(server, monkeypatch):
    started = threading.Event()
    monkeypatch.setattr(server, "worker", started.set)
    TestClient(server.app).get("/")
    assert not started.is_set()
    with TestClient(server.app):
        assert started.wait(5)
