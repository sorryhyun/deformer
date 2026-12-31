"""HTTP API and the worker's startup."""
import json
import os
import threading

import numpy as np
import pytest
import soundfile as sf
import torch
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


def finished(folder, job_id="abc"):
    (folder / job_id / "cleaned").mkdir(parents=True)
    (folder / job_id / "drums.flac").write_bytes(b"flac")
    (folder / job_id / "result.json").write_text(json.dumps({"id": job_id, "status": "done"}))
    return folder / job_id


@pytest.fixture
def here(server):
    return TestClient(server.app, base_url="http://localhost", client=("127.0.0.1", 1))


def test_delete_a_finished_job(here, tmp_path):
    gone, kept = finished(tmp_path), finished(tmp_path, "other")
    assert here.delete("/api/jobs/abc").status_code == 200
    assert not gone.exists() and (kept / "drums.flac").exists()
    assert [j["id"] for j in here.get("/api/jobs").json()] == ["other"]
    assert here.delete("/api/jobs/abc").status_code == 404


def test_delete_stays_inside_the_jobs_folder(server, here, tmp_path, monkeypatch):
    from fastapi import HTTPException
    monkeypatch.setattr(server, "JOBS_DIR", tmp_path / "jobs")
    outside = finished(tmp_path, "outside")
    (tmp_path / "jobs").mkdir()
    (tmp_path / "result.json").write_text("{}")
    (tmp_path / "jobs" / "result.json").write_text("{}")
    (tmp_path / "jobs" / "notajob").mkdir()
    names = ["..", ".", "", "../outside", str(outside), "notajob", "nope"]
    if os.name != "nt":
        (tmp_path / "jobs" / "link").symlink_to(outside)
        names.append("link")
    for name in names:
        with pytest.raises(HTTPException) as e:
            server.api_delete_job(name)
        assert e.value.status_code == 404
    assert here.delete("/api/jobs/%2e%2e").status_code in (404, 405)
    assert (outside / "drums.flac").exists() and (tmp_path / "jobs" / "notajob").exists()


def test_delete_only_from_this_machine(client, tmp_path):
    job = finished(tmp_path)
    assert client.delete("/api/jobs/abc").status_code == 403
    assert job.exists()


def test_delete_a_waiting_job_but_not_a_running_one(server, here, tmp_path):
    job_id = here.post("/api/separate", files={"file": ("a.wav", b"")}).json()["id"]
    for fields in ({"status": "separating"}, {"status": "downloading"}, {"status": "done", "transcription": {"status": "queued"}}):
        before = dict(server.jobs[job_id])
        server.jobs[job_id].update(fields)
        assert here.delete(f"/api/jobs/{job_id}").status_code == 409
        server.jobs[job_id] = before
    assert here.delete(f"/api/jobs/{job_id}").status_code == 200
    assert not (tmp_path / job_id).exists()
    run, queued = server.work.get_nowait()
    run(queued)                                     # the worker reaches it later and must survive that
    assert not server.jobs


def test_fission_job(server, client, tmp_path, monkeypatch):
    post = lambda model: client.post("/api/separate", files={"file": ("a.wav", b"")}, data={"model": model})  # noqa: E731
    monkeypatch.setattr(server.fission, "available", lambda name="": False)
    assert client.get("/api/fission").json() == {"available": False, "dereverb": False}
    assert post("fission").status_code == post("chain").status_code == post("s").status_code == 400 and not list(tmp_path.iterdir())
    monkeypatch.setattr(server.fission, "available", lambda name="": True)
    job_id = post("fission").json()["id"]
    sf.write(tmp_path / job_id / "input.wav", np.full((48000, 1), .1), 48000)

    def separate(wav, device, progress, started):
        started()
        progress(1, 1)
        return ["vocals", "other"], torch.stack([wav * .75, wav * .25])
    monkeypatch.setattr(server.fission, "separate", separate)
    monkeypatch.setattr(server, "get_model", lambda: pytest.fail("DeFormer is not needed"))
    server.run_job(job_id)
    job = json.loads((tmp_path / job_id / "result.json").read_text())
    assert (job["status"], job["model"], [s["name"] for s in job["stems"]]) == ("done", "fission", ["vocals", "other"])
    assert sf.info(tmp_path / job_id / "vocals.flac").frames == 44100
    assert client.get("/api/jobs").json()[0]["model"] == "fission"


@pytest.mark.parametrize("dereverb", [False, True])
def test_chain_job(server, client, tmp_path, monkeypatch, dereverb):
    """Fission first, DeFormer on its `other`; the vocals, drums and bass DeFormer still finds there join Fission's."""
    monkeypatch.setattr(server.fission, "available", lambda name="": True)
    job_id = client.post("/api/separate", files={"file": ("a.wav", b"")}, data={"model": "chain", "dereverb": dereverb}).json()["id"]
    sf.write(tmp_path / job_id / "input.wav", np.full((44100, 2), .5), 44100, subtype="FLOAT")
    stages = []

    def split(names, shares):
        def run(wav, device, progress, started):
            started()
            stages.append((server.jobs[job_id]["stage"], round(float(wav.max()), 4)))
            progress(1, 1)
            return names, torch.stack([wav * s for s in shares])
        return run

    def deformer(model, wav, overlap, progress):
        stages.append((server.jobs[job_id]["stage"], round(float(wav.max()), 4)))
        return torch.stack([wav * .25, wav * .75])
    monkeypatch.setattr(server.fission, "separate", split(["vocals", "other"], [.6, .4]))
    monkeypatch.setattr(server.fission, "dereverb", split(["vocals", "reverb"], [.8, .2]))
    monkeypatch.setattr(server, "separate", deformer)
    cfg = type("Cfg", (), {"sources": ["vocals", "piano"], "sample_rate": 44100})
    monkeypatch.setattr(server, "get_model", lambda: type("Model", (), {"cfg": cfg}))
    server.run_job(job_id)
    job = server.jobs[job_id]
    assert job["status"] == "done", job
    n = 3 if dereverb else 2
    assert stages == [(f"1/{n} Fission", .5), (f"2/{n} DeFormer", .2)] + [("3/3 잔향 제거", .35)] * dereverb
    level = {s["name"]: round(float(sf.read(tmp_path / job_id / f"{s['name']}.flac")[0].max()), 3) for s in job["stems"]}
    assert level == ({"vocals": .28, "reverb": .07, "piano": .15} if dereverb else {"vocals": .35, "piano": .15})


def test_page_is_served(client):
    assert "DeFormer" in client.get("/").text


def test_worker_starts_with_the_server_not_on_import(server, monkeypatch):
    started = threading.Event()
    monkeypatch.setattr(server, "worker", started.set)
    TestClient(server.app).get("/")
    assert not started.is_set()
    with TestClient(server.app):
        assert started.wait(5)
