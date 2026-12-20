"""Minimal web UI for DeFormer (12-stem music source separation).

Run:  .venv/bin/python app/server.py   ->  http://localhost:8000
"""
import json
import os
import queue
import shutil
import sys
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, str(Path(__file__).parent))
from deformer import load_model  # noqa: E402
from lowmem import compile_modules, make_lowmem  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "checkpoints"
JOBS_DIR = ROOT / "jobs"
JOBS_DIR.mkdir(exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = CKPT_DIR / "deformer_m.pt"   # DeFormer-M only; `make download` fetches it

app = FastAPI()
jobs: dict = {}
work: "queue.Queue[str]" = queue.Queue()
_model = None


def get_model():
    """Load (and compile + warm up) DeFormer-M once; only the worker thread calls this."""
    global _model
    if _model is None:
        if not CKPT.exists():
            raise FileNotFoundError(f"{CKPT} missing: run `make download`")
        model = make_lowmem(load_model(CKPT, device=DEVICE), slot_group=4)
        if DEVICE == "cuda" and os.environ.get("DEFORMER_COMPILE", "1") == "1":
            compile_modules(model)
            with torch.no_grad():  # warm-up: pay the compile cost here, not inside the first job's ETA
                model(torch.zeros(1, model.cfg.audio_channels, model.cfg.segment_samples, device=DEVICE))
        _model = model
    return _model


@torch.no_grad()
def separate(model, wav: torch.Tensor, overlap: float, progress) -> torch.Tensor:
    """[C, N] at model rate -> [K, C, N]; same overlap-add as deformer.Separator, with progress."""
    seg = model.cfg.segment_samples
    n = wav.shape[-1]
    wav = torch.nn.functional.pad(wav, (0, max(0, seg - n)))
    hop = max(1, int(round(seg * (1 - overlap))))
    starts = list(range(0, max(wav.shape[-1] - seg, 0) + 1, hop))
    if starts[-1] + seg < wav.shape[-1]:
        starts.append(wav.shape[-1] - seg)
    weight = torch.hann_window(seg, periodic=True).clamp_min(1e-2)
    acc = torch.zeros(len(model.cfg.sources), wav.shape[0], wav.shape[-1])
    norm = torch.zeros(wav.shape[-1])
    for i, s in enumerate(starts):
        out = model(wav[None, :, s:s + seg].to(DEVICE)).float().cpu()[0]
        acc[..., s:s + seg] += out * weight
        norm[s:s + seg] += weight
        progress(i + 1, len(starts))
    return (acc / norm.clamp_min(1e-8))[..., :n]


def envelope(x: np.ndarray, bins: int = 600) -> list:
    """Peak envelope of [C, N] audio in `bins` buckets, for drawing."""
    m = np.abs(x).max(0)
    edges = np.linspace(0, len(m), bins + 1).astype(int)
    return [round(float(m[a:b].max()) if b > a else 0.0, 4) for a, b in zip(edges[:-1], edges[1:])]


def run_job(job_id: str):
    job = jobs[job_id]
    d = JOBS_DIR / job_id
    try:
        if _model is None:
            job.update(status="loading + compiling model (~1 min)")
        model = get_model()
        sr_model = model.cfg.sample_rate
        job.update(status="decoding audio")
        data, sr = sf.read(str(d / job["input"]), dtype="float32", always_2d=True)
        wav = torch.from_numpy(np.ascontiguousarray(data.T))
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)
        wav = wav[:2]
        if sr != sr_model:
            wav = torchaudio.functional.resample(wav, sr, sr_model)
        job.update(status="separating", duration=wav.shape[-1] / sr_model)
        t0 = time.time()

        def progress(i, total):
            el = time.time() - t0
            job.update(progress=i / total, eta=el / i * (total - i))

        stems = separate(model, wav, job["overlap"], progress)
        job.update(status="encoding", elapsed=time.time() - t0)
        mix_peak = float(wav.abs().max()) or 1.0

        def encode(name_sig):
            # lossless 16-bit FLAC; libsndfile releases the GIL, so the 12 stems encode in parallel
            name, sig = name_sig
            a = sig.numpy()
            rms = float(np.sqrt((a ** 2).mean()))
            sf.write(str(d / f"{name}.flac"), np.clip(a.T, -1, 1), sr_model, format="FLAC", subtype="PCM_16")
            return {"name": name, "url": f"/jobs/{job_id}/{name}.flac",
                    "rms_db": round(20 * np.log10(rms + 1e-9), 1),
                    "env": [v / mix_peak for v in envelope(a)]}

        with ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as ex:
            out = list(ex.map(encode, zip(model.cfg.sources, stems)))   # keeps stem order
        job.update(status="done", stems=out, progress=1.0, encode_sec=round(time.time() - t0 - job["elapsed"], 1))
        (d / "result.json").write_text(json.dumps(job))
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        job.update(status="error", error=f"{type(e).__name__}: {e}")
    finally:
        torch.cuda.empty_cache()


def worker():
    try:  # load the model at startup so the first job does not wait for it
        t = time.time()
        get_model()
        print(f"DeFormer-M ready on {DEVICE} ({time.time() - t:.0f}s)", flush=True)
    except Exception:  # noqa: BLE001 - reported again by the first job
        traceback.print_exc()
    while True:
        run_job(work.get())


threading.Thread(target=worker, daemon=True).start()


@app.post("/api/separate")
async def api_separate(file: UploadFile = File(...), overlap: float = Form(0.25)):
    if not 0 <= overlap < 0.95:
        raise HTTPException(400, "overlap must be in [0, 0.95)")
    job_id = uuid.uuid4().hex[:12]
    d = JOBS_DIR / job_id
    d.mkdir()
    ext = Path(file.filename or "x.wav").suffix.lower() or ".wav"
    with open(d / f"input{ext}", "wb") as f:
        shutil.copyfileobj(file.file, f)
    jobs[job_id] = {"id": job_id, "filename": file.filename, "input": f"input{ext}", "model": "m",
                    "overlap": overlap, "status": "queued", "progress": 0.0}
    work.put(job_id)
    return {"id": job_id}


@app.get("/api/jobs/{job_id}")
def api_job(job_id: str):
    if job_id not in jobs:
        p = JOBS_DIR / job_id / "result.json"
        if p.exists():
            return json.loads(p.read_text())
        raise HTTPException(404)
    return {**jobs[job_id], "queue": work.qsize()}


@app.get("/jobs/{job_id}/{name}")
def job_file(job_id: str, name: str):
    p = (JOBS_DIR / job_id / name).resolve()
    if not p.is_relative_to(JOBS_DIR.resolve()) or not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8000)))
