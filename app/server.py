"""Minimal web UI for DeFormer (12-stem music source separation).

Run:  .venv/bin/python app/server.py   ->  http://localhost:8417
"""
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

# Inductor's default cache is under /tmp (gone after a reboot); keep compiled kernels with the checkpoint.
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(Path(__file__).resolve().parent.parent / "checkpoints" / "inductor-cache"))
# The decoder's slot groups and the De-Mix chunks allocate large, differently sized buffers each segment;
# expandable segments keep the caching allocator from fragmenting into OOMs on a 16 GB card.
# Must be set before torch initializes CUDA. Linux only: the Windows allocator does not support it.
if os.name != "nt":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import av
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
INT8_CKPT = CKPT_DIR / "deformer_m_demix_int8_gptq.safetensors"   # offline GPTQ int8 weights (int8 group)
VENV_DENO = Path(sys.executable).parent / ("deno.exe" if os.name == "nt" else "deno")


def default_browser() -> str:
    """yt-dlp's name for the system default browser (the one `make start` opens the page in), or ''."""
    try:
        if os.name == "nt":
            import winreg
            key = r"Software\Microsoft\Windows\Shell\Associations\UrlAssociations\https\UserChoice"
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as k:
                name = winreg.QueryValueEx(k, "ProgId")[0]                  # ChromeHTML, MSEdgeHTM, FirefoxURL-...
        else:
            name = subprocess.run(["xdg-settings", "get", "default-web-browser"],   # google-chrome.desktop, ...
                                  capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    known = ("chromium", "chrome", "brave", "edge", "firefox", "vivaldi", "opera")
    return next((b for b in known if b in name.lower()), "")


def cookies_browser(setting: str, host: str) -> tuple[str, bool]:
    """DEFORMER_COOKIES_BROWSER -> (BROWSER[:PROFILE] whose YouTube login yt-dlp uses or '', picked automatically?).

    YouTube serves the ~256 kbps audio (itags 141 / 774) only to a signed-in Premium account. `auto` (unset) is
    the default browser, but only while the server listens on this machine alone, since everyone who can reach
    it downloads with that login. `0` is none.
    """
    setting = setting.strip()
    if setting.lower() == "auto":
        return (default_browser() if host in ("127.0.0.1", "localhost", "::1") else ""), True
    return ("" if setting.lower() in ("0", "off", "none") else setting), False


COOKIES_BROWSER, COOKIES_AUTO = cookies_browser(os.environ.get("DEFORMER_COOKIES_BROWSER", "auto"),
                                                os.environ.get("HOST", "127.0.0.1"))


@asynccontextmanager
async def lifespan(_app):
    """Start the GPU worker with the server, not on import (tests import this module without a model)."""
    if COOKIES_BROWSER:
        print(f"YouTube links use the YouTube login of: {COOKIES_BROWSER} (DEFORMER_COOKIES_BROWSER=0 turns this off)", flush=True)
    threading.Thread(target=worker, daemon=True).start()
    yield


app = FastAPI(lifespan=lifespan)
jobs: dict = {}
work: "queue.Queue[str]" = queue.Queue()
_model = None


def get_model():
    """Load (and compile + warm up) DeFormer-M once; only the worker thread calls this."""
    global _model
    if _model is None:
        if not CKPT.exists():
            raise FileNotFoundError(f"{CKPT} missing: run `make download`")
        model = make_lowmem(load_model(CKPT, device=DEVICE), slot_group=4, int8_weights=INT8_CKPT)
        if DEVICE == "cuda" and os.environ.get("DEFORMER_COMPILE", "1") == "1":
            try:
                compile_modules(model)
                with torch.no_grad():  # warm-up: pay the compile cost here, not inside the first job's ETA
                    model(torch.zeros(1, model.cfg.audio_channels, model.cfg.segment_samples, device=DEVICE))
            except Exception:  # noqa: BLE001 - e.g. no working Triton (Windows): run eager, slower but same output
                traceback.print_exc()
                print("torch.compile failed; falling back to eager mode (DEFORMER_COMPILE=0)", flush=True)
                del model
                torch.cuda.empty_cache()
                model = make_lowmem(load_model(CKPT, device=DEVICE), slot_group=4, int8_weights=INT8_CKPT)
        _model = model
    return _model


def load_audio(path: Path) -> tuple[torch.Tensor, int]:
    """Decode to float32 [C, N]: libsndfile first (wav/flac/mp3/ogg), PyAV (bundled FFmpeg) for the rest (m4a, webm/opus, ...)."""
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(np.ascontiguousarray(data.T)), sr
    except sf.LibsndfileError:
        pass
    with av.open(str(path)) as f:
        stream = f.streams.audio[0]
        sr, ch = stream.codec_context.rate, min(2, stream.codec_context.channels)
        # convert only to packed float32 (stereo/mono) at the native rate; the model-rate resample happens later
        res = av.AudioResampler(format="flt", layout="stereo" if ch == 2 else "mono", rate=sr)
        chunks = [fr.to_ndarray() for frame in f.decode(stream) for fr in res.resample(frame)]
        chunks += [fr.to_ndarray() for fr in res.resample(None)]
    data = np.concatenate(chunks, axis=1)              # packed: [1, N * C]
    return torch.from_numpy(np.ascontiguousarray(data.reshape(-1, ch).T)), sr


def is_youtube(url: str) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    return host == "youtu.be" or host == "youtube.com" or host.endswith(".youtube.com")


def fetch_url(job_id: str):
    """Download a YouTube (or any yt-dlp supported) link's best audio stream, then queue the job."""
    import yt_dlp
    job = jobs[job_id]
    d = JOBS_DIR / job_id

    def hook(h):
        if h["status"] == "downloading":
            total = h.get("total_bytes") or h.get("total_bytes_estimate")
            if total:
                job.update(progress=min(1.0, h.get("downloaded_bytes", 0) / total), eta=h.get("eta") or 0)

    opts = {
        "format": "bestaudio/best", "outtmpl": str(d / "input.%(ext)s"),
        "noplaylist": True, "extract_flat": "in_playlist",   # watch?v=…&list=… -> the video; a bare playlist is refused fast
        "quiet": True, "no_warnings": True, "noprogress": True, "progress_hooks": [hook],
        # YouTube needs a JS runtime; `make download` installs deno into .venv/bin, which is not on PATH
        "js_runtimes": {"deno": {"path": str(VENV_DENO)} if VENV_DENO.exists() else {}},
    }

    def download(opts):
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(job["url"], download=False)
            if info.get("_type") == "playlist":
                raise ValueError("재생목록이 아닌 단일 영상 링크를 넣어주세요")
            if info.get("is_live"):
                raise ValueError("라이브 스트림은 지원하지 않습니다")
            job.update(filename=info.get("title") or job["url"], duration=info.get("duration"))
            info = ydl.process_ie_result(info, download=True)
        # what was really downloaded, e.g. "opus 246 kbps"
        kbps = info.get("abr") or info.get("tbr")
        job["source"] = " ".join(filter(None, [(info.get("acodec") or "").split(".")[0], kbps and f"{kbps:.0f} kbps"]))

    try:
        # the login goes to YouTube links only, never to whatever other site a link points at
        if COOKIES_BROWSER and is_youtube(job["url"]):
            browser, _, profile = COOKIES_BROWSER.partition(":")
            try:
                download({**opts, "cookiesfrombrowser": (browser.lower(), profile or None, None, None)})
            except yt_dlp.utils.YoutubeDLError as e:  # unreadable cookies, or YouTube refuses the signed-in request
                print(f"YouTube download with the {browser} login failed ({e}); retrying without it", flush=True)
                for p in d.glob("input.*"):
                    p.unlink()
                download(opts)
                if not COOKIES_AUTO:   # the user asked for this login, so say on the page that it was not used
                    job["source"] += " (로그인 실패, 비로그인으로 받음)"
        else:
            download(opts)
        files = [p for p in d.glob("input.*") if not p.name.endswith((".part", ".ytdl"))]
        if not files:
            raise FileNotFoundError("다운로드된 오디오 파일이 없습니다")
        job.update(input=files[0].name, status="queued", progress=0.0, eta=0)
        work.put(job_id)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        msg = str(e).removeprefix("ERROR: ")
        job.update(status="error", error=f"다운로드 실패: {msg}")
        shutil.rmtree(d, ignore_errors=True)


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
        wav, sr = load_audio(d / job["input"])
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
        # Stems can cancel each other, so one may peak above 1.0 while the mix does not, and integer
        # PCM cannot hold that. Then every stem gets the same gain (they still sum to the mix x gain).
        stem_peak = float(stems.abs().max())
        gain = 1.0 if stem_peak <= 1.0 else 1.0 / stem_peak

        def encode(name_sig):
            # 24-bit FLAC; libsndfile releases the GIL, so the 12 stems encode in parallel
            name, sig = name_sig
            a = sig.numpy() * gain
            rms = float(np.sqrt((a ** 2).mean()))
            sf.write(str(d / f"{name}.flac"), np.clip(a.T, -1, 1), sr_model, format="FLAC", subtype="PCM_24")
            return {"name": name, "url": f"/jobs/{job_id}/{name}.flac",
                    "rms_db": round(20 * np.log10(rms + 1e-9), 1),
                    "env": [v / mix_peak for v in envelope(a)]}

        with ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as ex:
            out = list(ex.map(encode, zip(model.cfg.sources, stems)))   # keeps stem order
        job.update(status="done", stems=out, progress=1.0, gain_db=round(20 * np.log10(gain), 2),
                   encode_sec=round(time.time() - t0 - job["elapsed"], 1))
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


@app.post("/api/separate")
async def api_separate(file: UploadFile = File(...), overlap: float = Form(0.5)):
    if not 0 <= overlap < 0.95:
        raise HTTPException(400, "overlap must be in [0, 0.95)")
    job_id = uuid.uuid4().hex[:12]
    d = JOBS_DIR / job_id
    d.mkdir()
    ext = Path(file.filename or "x.wav").suffix.lower() or ".wav"
    with open(d / f"input{ext}", "wb") as f:
        shutil.copyfileobj(file.file, f)
    jobs[job_id] = {"id": job_id, "filename": file.filename, "input": f"input{ext}", "model": "m",
                    "overlap": overlap, "status": "queued", "progress": 0.0, "created": time.time()}
    work.put(job_id)
    return {"id": job_id}


@app.post("/api/separate_url")
def api_separate_url(url: str = Form(...), overlap: float = Form(0.5)):
    url = url.strip()
    if not 0 <= overlap < 0.95:
        raise HTTPException(400, "overlap must be in [0, 0.95)")
    if not url.startswith(("http://", "https://")):
        raise HTTPException(400, "http(s) 링크만 지원합니다")
    job_id = uuid.uuid4().hex[:12]
    (JOBS_DIR / job_id).mkdir()
    jobs[job_id] = {"id": job_id, "filename": url, "url": url, "model": "m",
                    "overlap": overlap, "status": "downloading", "progress": 0.0, "created": time.time()}
    # downloads run on their own thread so they never hold up the GPU worker
    threading.Thread(target=fetch_url, args=(job_id,), daemon=True).start()
    return {"id": job_id}


@app.get("/api/jobs")
def api_jobs():
    """Every job of this run plus the finished ones on disk, newest first, without the stems."""
    found = list(jobs.values())
    for p in JOBS_DIR.glob("*/result.json"):
        if p.parent.name in jobs:
            continue
        try:   # results written before `created` existed: the file's time
            found.append({"created": p.stat().st_mtime, **json.loads(p.read_text())})
        except (OSError, ValueError):   # deleted or cut short: leave it out
            continue
    keys = ("id", "filename", "status", "progress", "duration", "created")
    return sorted(({k: j.get(k) for k in keys} for j in found), key=lambda j: j["created"], reverse=True)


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
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8417)))
