"""Everything here runs on the CPU, offline and without a checkpoint."""
import os
import queue
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"         # before torch is imported; "" would unset it on Windows
os.environ["DEFORMER_COOKIES_BROWSER"] = "0"      # never look at a real browser

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "app")]

import pytest  # noqa: E402


@pytest.fixture
def server(monkeypatch, tmp_path):
    """app/server.py with its own jobs folder, job table and queue; the GPU worker is not running."""
    import server
    monkeypatch.setattr(server, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(server, "jobs", {})
    monkeypatch.setattr(server.youtube, "COOKIES", tmp_path / "no" / "cookies.txt")   # never the real login
    monkeypatch.setattr(server.youtube, "_cached", None)
    monkeypatch.setattr(server.hf, "TOKEN", tmp_path / "no" / "hf_token")
    monkeypatch.setattr(server.hf, "_download", {"status": "idle"})
    monkeypatch.setattr("huggingface_hub.get_token", lambda: None)
    monkeypatch.setattr(server, "LOGIN_ALLOWED", True)
    monkeypatch.setattr(server, "work", queue.Queue())
    return server
