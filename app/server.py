"""Minimal web UI for DeFormer (12-stem music source separation).

Run:  .venv/bin/python app/server.py   ->  http://localhost:8417
"""
import asyncio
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

sys.path.insert(0, str(Path(__file__).parent))
import logs  # noqa: E402

if __name__ == "__main__":
    logs.install()   # before the heavy imports, so their warnings reach the page's log too

import av
import numpy as np
import soundfile as sf
import torch
import torchaudio
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

import fission  # noqa: E402
import folders  # noqa: E402
import hf  # noqa: E402
import release  # noqa: E402
import score  # noqa: E402
import sheet  # noqa: E402
import transcribe  # noqa: E402
import youtube  # noqa: E402
from deformer import load_model  # noqa: E402
from lowmem import compile_modules, make_lowmem  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "checkpoints"
JOBS_DIR = ROOT / "jobs"
JOBS_DIR.mkdir(exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = CKPT_DIR / "deformer_m.pt"   # DeFormer-M only; `make download` fetches it
INT8_CKPT = CKPT_DIR / "deformer_m_demix_int8_gptq.safetensors"   # offline GPTQ int8 weights (int8 group)
LOOPBACK = ("127.0.0.1", "localhost", "::1")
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
        return (default_browser() if host in LOOPBACK else ""), True
    return ("" if setting.lower() in ("0", "off", "none") else setting), False


COOKIES_BROWSER, COOKIES_AUTO = cookies_browser(os.environ.get("DEFORMER_COOKIES_BROWSER", "auto"),
                                                os.environ.get("HOST", "127.0.0.1"))
# A cookies.txt added on the page follows the same rule: not with DEFORMER_COOKIES_BROWSER=0, nor by default for a whole network.
LOGIN_ALLOWED = bool(COOKIES_BROWSER) or (COOKIES_AUTO and os.environ.get("HOST", "127.0.0.1") in LOOPBACK)


@asynccontextmanager
async def lifespan(_app):
    """Start the GPU worker with the server, not on import (tests import this module without a model)."""
    if COOKIES_BROWSER:
        print(f"YouTube links use the YouTube login of: {COOKIES_BROWSER} (DEFORMER_COOKIES_BROWSER=0 turns this off)", flush=True)
    threading.Thread(target=worker, daemon=True).start()
    yield


app = FastAPI(lifespan=lifespan)
jobs: dict = {}
work: "queue.Queue[tuple]" = queue.Queue()   # (run_job or run_transcription, job id); the job may be deleted by its turn
_model = None
_uvicorn = None      # the running server, when this file is the program
_updating = False    # leave with release.EXIT_CODE
BOOT = uuid.uuid4().hex   # tells the page that the server it talks to is a new one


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


def ydl_opts() -> dict:
    return {
        "noplaylist": True, "quiet": True, "noprogress": True, "logger": youtube.Logger(),
        # YouTube needs a JS runtime; `make download` installs deno into .venv/bin, which is not on PATH
        "js_runtimes": {"deno": {"path": str(VENV_DENO)} if VENV_DENO.exists() else {}},
    }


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
        **ydl_opts(), "format": "bestaudio/best", "outtmpl": str(d / "input.%(ext)s"),
        "extract_flat": "in_playlist",   # watch?v=…&list=… -> the video; a bare playlist is refused fast
        "progress_hooks": [hook],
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
        print(f"[{job_id}] downloaded {job['filename']} ({job['source']})", flush=True)

    try:
        # the login goes to YouTube links only, never to whatever other site a link points at
        via, login = youtube.login(COOKIES_BROWSER) if LOGIN_ALLOWED and is_youtube(job["url"]) else ("", {})
        if via:
            try:
                download({**opts, **login})
            except yt_dlp.utils.YoutubeDLError as e:  # unreadable cookies, or YouTube refuses the signed-in request
                print(f"YouTube download with the {via} login failed ({e}); retrying without it", flush=True)
                for p in d.glob("input.*"):
                    p.unlink()
                download(opts)
                if via == "cookies.txt" or not COOKIES_AUTO:   # the user asked for this login, so say on the page that it was not used
                    job["source"] += " (로그인 실패, 비로그인으로 받음)"
        else:
            download(opts)
        files = [p for p in d.glob("input.*") if not p.name.endswith((".part", ".ytdl"))]
        if not files:
            raise FileNotFoundError("다운로드된 오디오 파일이 없습니다")
        job.update(input=files[0].name, status="queued", progress=0.0, eta=0)
        work.put((run_job, job_id))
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
    job = jobs.get(job_id)
    if job is None:      # deleted while it waited
        return
    separate_job(job_id, job)
    if job["status"] == "done" and job.get("then_transcribe") and transcribe.pick_stems(job["stems"]):
        job["transcription"] = {"status": "queued", "progress": 0.0}   # after result.json is written: a restart must not find it "queued"
        run_transcription(job_id)


def separate_job(job_id: str, job: dict):
    """job["model"]: "chain" (Stem Fission, then DeFormer on its `other`), "m" (DeFormer alone) or "fission" (Stem Fission alone).
    With job["dereverb"] the vocals stem is then split into dry vocals and reverb."""
    d = JOBS_DIR / job_id
    stages = {"chain": ["Fission", "DeFormer"], "m": ["DeFormer"], "fission": ["Fission"]}[job["model"]] + ["잔향 제거"] * bool(job.get("dereverb"))
    print(f"[{job_id}] start: {job['filename']} ({' -> '.join(stages)}, overlap {job['overlap']})", flush=True)
    try:
        job.update(status="decoding audio", elapsed=0.0)
        model, sr_model = None, fission.SAMPLE_RATE      # DeFormer-M's rate too
        if "DeFormer" in stages:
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
        job.update(duration=wav.shape[-1] / sr_model)

        def stage(name, run) -> dict[str, torch.Tensor]:
            """run(progress, started) -> (names, stems), with the page's progress and the time without loading models."""
            t0 = 0.0

            def started():
                nonlocal t0
                t0 = time.time()
                job.update(status="separating", progress=0.0, eta=0,
                           stage=f"{stages.index(name) + 1}/{len(stages)} {name}" if len(stages) > 1 else "")

            def progress(i, total):
                el = time.time() - t0
                job.update(progress=i / total, eta=el / i * (total - i))

            names, out = run(progress, started)
            job["elapsed"] += time.time() - t0
            return dict(zip(names, out))

        def deformer(x):
            def run(progress, started):
                started()
                return model.cfg.sources, separate(model, x, job["overlap"], progress)
            return stage("DeFormer", run)

        def by_fission(name, split, weights, x):
            job.update(status="loading model" if fission.loaded(weights) else "loading + compiling model (~15 s)")
            return stage(name, lambda progress, started: split(x, DEVICE, progress, started))

        if "Fission" in stages:
            stems = by_fission("Fission", fission.separate, "v1-Large", wav)
            if "DeFormer" in stages:      # what Fission left of the vocals, drums and bass in `other` goes back to its stems
                rest = deformer(stems.pop("other"))
                stems = {n: x + stems[n] if n in stems else x for n, x in rest.items()}
        else:
            stems = deformer(wav)
        if job.get("dereverb"):
            dry = by_fission("잔향 제거", fission.dereverb, "dereverb-v1-Large", stems["vocals"])
            stems = {m: y for n, x in stems.items() for m, y in (dry.items() if n == "vocals" else [(n, x)])}
        names, stems = list(stems), torch.stack(list(stems.values()))
        t_encode = time.time()
        job.update(status="encoding", stage="")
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
            out = list(ex.map(encode, zip(names, stems)))   # keeps stem order
        job.update(status="done", stems=out, progress=1.0, gain_db=round(20 * np.log10(gain), 2),
                   encode_sec=round(time.time() - t_encode, 1))
        (d / "result.json").write_text(json.dumps(job))
        print(f"[{job_id}] done: separated in {job['elapsed']:.1f}s, encoded in {job['encode_sec']}s", flush=True)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        job.update(status="error", error=f"{type(e).__name__}: {e}")
    finally:
        torch.cuda.empty_cache()


def run_transcription(job_id: str):
    """Stems of a finished job -> <stem>.mid, all.mid and notes.json, with MuScriptor loaded only for this."""
    job = jobs[job_id]
    d = JOBS_DIR / job_id
    t0 = time.time()

    def state(**fields):   # a new dict each time: the event stream compares with the one it sent last
        job["transcription"] = {**job["transcription"], **fields}

    def mono(path: Path) -> tuple[torch.Tensor, int]:       # as it is: what needs 16 kHz resamples it itself
        wav, sr = load_audio(path)
        return wav.mean(0), sr

    try:
        state(status="loading")
        names = transcribe.pick_stems(job["stems"])
        print(f"[{job_id}] transcribing {', '.join(names)}", flush=True)
        with ThreadPoolExecutor(max_workers=4) as ex:
            mix, *stems = ex.map(mono, [d / job["input"], *(d / f"{n}.flac" for n in names)])
        model = transcribe.load(transcribe.weights(), DEVICE)
        t = time.time()

        def progress(done, total):
            state(progress=done / total, eta=(time.time() - t) / done * (total - done))

        state(status="running")
        out = transcribe.transcribe(model, dict(zip(names, stems)), mix, progress)
        for name, midi in out["midi"].items():
            (d / f"{name}.mid").write_bytes(midi)
        (d / "score.json").write_text(json.dumps(out["score"]))
        (d / "notes.json").write_text(json.dumps(out["notes"]))
        state(status="done", progress=1.0, eta=0, elapsed=round(time.time() - t0, 1), bpm=out["bpm"], score=True,
              dropped=out["dropped"], notes={n: len(x) for n, x in out["notes"].items()})
        (d / "result.json").write_text(json.dumps(job))
        print(f"[{job_id}] transcribed in {time.time() - t0:.1f}s: {job['transcription']['notes']}", flush=True)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        state(status="error", error=f"{type(e).__name__}: {e}")
    finally:
        model = None
        torch.cuda.empty_cache()


def worker():
    try:  # load the model at startup so the first job does not wait for it
        t = time.time()
        get_model()
        print(f"DeFormer-M ready on {DEVICE} ({time.time() - t:.0f}s)", flush=True)
    except Exception:  # noqa: BLE001 - reported again by the first job
        traceback.print_exc()
    while True:
        run, job_id = work.get()
        run(job_id)


def local_only(request: Request):
    """Logs, local files and cookies are for the machine running the server, even with HOST=0.0.0.0.
    The Host / Origin checks keep other websites open in the same browser out."""
    origin = request.headers.get("origin")
    if (request.client is None or request.client.host not in LOOPBACK or request.url.hostname not in LOOPBACK
            or (origin and urlsplit(origin).hostname not in LOOPBACK)):
        raise HTTPException(403, "서버가 실행 중인 PC에서만 사용할 수 있습니다")


def new_job(filename: str, overlap: float, notes: bool = False, model: str = "m", dereverb: bool = False, **fields) -> tuple[str, Path]:
    """notes: transcribe the stems right after the separation, if the transcriber is installed. model, dereverb: see separate_job."""
    job_id = uuid.uuid4().hex[:12]
    d = JOBS_DIR / job_id
    d.mkdir()
    jobs[job_id] = {"id": job_id, "filename": filename, "model": model, "overlap": overlap, "dereverb": dereverb,
                    "status": "queued", "progress": 0.0, "created": time.time(),
                    "then_transcribe": notes and transcribe.weights() is not None, **fields}
    return job_id, d


def check(overlap: float, model: str, dereverb: bool):
    if not 0 <= overlap < 0.95:
        raise HTTPException(400, "overlap must be in [0, 0.95)")
    if model not in ("m", "fission", "chain"):
        raise HTTPException(400, "model must be m, fission or chain")
    if (model != "m" and not fission.available()) or (dereverb and not fission.available("dereverb-v1-Large")):
        raise HTTPException(400, "Stem Fission이 설치되지 않았습니다: DEFORMER_FISSION=1 make download")


@app.post("/api/separate")
async def api_separate(file: UploadFile = File(...), overlap: float = Form(0.5), notes: bool = Form(False, alias="transcribe"),
                       model: str = Form("m"), dereverb: bool = Form(False)):
    check(overlap, model, dereverb)
    ext = Path(file.filename or "x.wav").suffix.lower() or ".wav"
    job_id, d = new_job(file.filename, overlap, notes, model, dereverb, input=f"input{ext}")
    with open(d / f"input{ext}", "wb") as f:
        shutil.copyfileobj(file.file, f)
    work.put((run_job, job_id))
    return {"id": job_id}


@app.post("/api/separate_local", dependencies=[Depends(local_only)])
def api_separate_local(path: str = Form(...), overlap: float = Form(0.5), notes: bool = Form(False, alias="transcribe"),
                       model: str = Form("m"), dereverb: bool = Form(False)):
    check(overlap, model, dereverb)
    src = Path(path)
    ext = src.suffix.lower()
    if ext not in folders.AUDIO_EXT or not src.is_file():
        raise HTTPException(400, "파일을 찾을 수 없습니다")
    job_id, d = new_job(src.name, overlap, notes, model, dereverb, input=f"input{ext}")
    try:
        shutil.copyfile(src, d / f"input{ext}")
    except OSError as e:   # e.g. still being written by another program
        del jobs[job_id]
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, f"파일을 읽을 수 없습니다: {e.strerror}") from e
    work.put((run_job, job_id))
    return {"id": job_id}


@app.post("/api/separate_url")
def api_separate_url(url: str = Form(...), overlap: float = Form(0.5), notes: bool = Form(False, alias="transcribe"),
                     model: str = Form("m"), dereverb: bool = Form(False)):
    url = url.strip()
    check(overlap, model, dereverb)
    if not url.startswith(("http://", "https://")):
        raise HTTPException(400, "http(s) 링크만 지원합니다")
    job_id, _ = new_job(url, overlap, notes, model, dereverb, url=url, status="downloading")
    # downloads run on their own thread so they never hold up the GPU worker
    threading.Thread(target=fetch_url, args=(job_id,), daemon=True).start()
    return {"id": job_id}


def sse(gen) -> StreamingResponse:
    """Server-sent events from an async generator of JSON-able values; None is sent as a keep-alive comment."""
    async def body():
        async for x in gen:
            yield ": ping\n\n" if x is None else f"data: {json.dumps(x)}\n\n"
    return StreamingResponse(body(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/api/jobs/events")
async def api_job_events(request: Request):
    """All jobs of this run, without the stems, each time any of them changes."""
    async def gen():
        last, idle = None, 0
        while not await request.is_disconnected():
            cur = [{**{k: v for k, v in dict(j).items() if k != "stems"}, "queue": work.qsize()} for j in list(jobs.values())]
            if cur != last:
                yield cur
                last, idle = cur, 0
            idle += 1
            if idle % 50 == 0:
                yield None
            await asyncio.sleep(0.2)
    return sse(gen())


@app.get("/api/logs", dependencies=[Depends(local_only)])
async def api_logs(request: Request):
    async def gen():
        pos, idle = 0, 0
        while not await request.is_disconnected():
            pos, lines = logs.since(pos)
            if lines:
                yield lines
            idle = 0 if lines else idle + 1
            if idle and idle % 50 == 0:
                yield None
            await asyncio.sleep(0.3)
    return sse(gen())


@app.get("/api/update", dependencies=[Depends(local_only)])
def api_update_status(refresh: bool = False):
    return {**release.status(refresh), "boot": BOOT}


@app.post("/api/update", dependencies=[Depends(local_only)])
def api_update():
    """Stop the server; `tasks.py start` then installs the latest release and starts it again."""
    global _updating
    if release.command():
        raise HTTPException(400, "이 설치는 버튼으로 업데이트할 수 없습니다")
    if not release.status()["newer"]:
        raise HTTPException(400, "새 릴리즈가 없습니다")
    if (hf.download_state()["status"] == "running" or any(
            j["status"] not in ("done", "error") or j.get("transcription", {}).get("status") in ("queued", "loading", "running")
            for j in list(jobs.values()))):
        raise HTTPException(409, "진행 중인 작업이 있습니다. 끝난 뒤에 업데이트하세요")
    _updating = _uvicorn.should_exit = True
    return {}


@app.get("/api/folders", dependencies=[Depends(local_only)])
def api_folders():
    return folders.defaults()


@app.get("/api/folders/events", dependencies=[Depends(local_only)])
async def api_folder_events(path: str, request: Request):
    folder = Path(path)

    async def gen():
        try:
            if not folder.is_absolute() or not folder.is_dir():
                raise FileNotFoundError("폴더를 찾을 수 없습니다")
            async for files in folders.changes(folder):
                if await request.is_disconnected():
                    return
                yield None if files is None else {"files": files}
        except OSError as e:
            yield {"error": e.strerror or str(e)}
    return sse(gen())


def youtube_status(refresh: bool = False) -> dict:
    return youtube.status(COOKIES_BROWSER, ydl_opts(), refresh) if LOGIN_ALLOWED else {"state": "off", "via": ""}


@app.get("/api/youtube", dependencies=[Depends(local_only)])
def api_youtube(refresh: bool = False):
    return {**youtube_status(refresh), "file": youtube.COOKIES.exists()}


@app.post("/api/youtube/cookies", dependencies=[Depends(local_only)])
def api_youtube_cookies(file: UploadFile = File(...)):
    try:
        youtube.save_cookies(file.file.read(4 << 20).decode("utf-8-sig", errors="replace"))
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return api_youtube()


@app.delete("/api/youtube/cookies", dependencies=[Depends(local_only)])
def api_youtube_delete_cookies():
    youtube.delete_cookies()
    return api_youtube()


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
    keys = ("id", "filename", "model", "status", "progress", "duration", "created", "transcription")
    return sorted(({k: j.get(k) for k in keys} for j in found), key=lambda j: j["created"], reverse=True)


@app.get("/api/fission")
def api_can_fission():
    return {"available": fission.available(), "dereverb": fission.available("dereverb-v1-Large")}


@app.get("/api/transcribe")
def api_can_transcribe():
    return {"available": transcribe.weights() is not None, "pdf": sheet.installed()}


@app.get("/api/transcribe/setup", dependencies=[Depends(local_only)])
def api_transcribe_setup(check: bool = False):
    """What the transcriber still needs. Never the token itself. `check` also asks Hugging Face about the token."""
    return {"installed": transcribe.installed(), "weights": transcribe.weights() is not None, "token": hf.token()[1],
            "windows": os.name == "nt", "download": hf.download_state(),
            **(hf.check(transcribe.REPO, "model.safetensors", transcribe.REV) if check else {})}


@app.post("/api/transcribe/token", dependencies=[Depends(local_only)])
def api_transcribe_token(token: str = Form(...)):
    try:
        hf.save_token(token)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except Exception as e:  # noqa: BLE001 - offline, rate limit, ...
        raise HTTPException(502, f"Hugging Face에 확인하지 못해 저장하지 않았습니다: {type(e).__name__}") from e
    return api_transcribe_setup(check=True)


@app.delete("/api/transcribe/token", dependencies=[Depends(local_only)])
def api_transcribe_delete_token():
    hf.delete_token()
    return api_transcribe_setup(check=True)


@app.post("/api/transcribe/download", dependencies=[Depends(local_only)])
def api_transcribe_download():
    if not transcribe.installed():
        raise HTTPException(400, "채보 패키지가 설치되지 않았습니다")
    hf.start_download(transcribe.download)
    return api_transcribe_setup()


@app.post("/api/jobs/{job_id}/transcribe")
def api_transcribe(job_id: str):
    if transcribe.weights() is None:
        raise HTTPException(400, "채보 모델이 없습니다. 오른쪽 위의 '채보 모델'에서 설치 상태를 확인하세요")
    job = api_job(job_id)
    if job["status"] != "done":
        raise HTTPException(400, "분리가 끝난 작업만 채보할 수 있습니다")
    if not transcribe.pick_stems(job["stems"]):
        raise HTTPException(400, "채보할 stem이 없습니다")
    if job_id not in jobs:   # from an earlier run: back into this run's table, so the page gets its progress
        jobs[job_id] = {"created": (JOBS_DIR / job_id / "result.json").stat().st_mtime, **job}
    job = jobs[job_id]
    if job.get("transcription", {}).get("status") not in ("queued", "loading", "running"):
        job["transcription"] = {"status": "queued", "progress": 0.0}
        work.put((run_transcription, job_id))
    return job["transcription"]


@app.get("/api/jobs/{job_id}/score/{name}")
def api_score(job_id: str, name: str, scale: float = 1, quantize: bool = False):
    """<stem or "all">.mid, .musicxml or .pdf, with `scale` beats per detected beat; the sheet music is always quantized."""
    if scale not in (.25, .5, 1, 2, 4):
        raise HTTPException(400, "scale must be 0.25, 0.5, 1, 2 or 4")
    p = (JOBS_DIR / job_id / "score.json").resolve()
    stem, _, ext = name.rpartition(".")
    if not p.is_relative_to(JOBS_DIR.resolve()) or not p.exists() or ext not in ("mid", "musicxml", "pdf"):
        raise HTTPException(404)
    data = json.loads(p.read_text())
    if stem != "all" and stem not in data["notes"]:
        raise HTTPException(404)
    if ext == "mid":
        return Response(score.to_midi(data, stem, scale, quantize), media_type="audio/midi")
    if not data["grid"]:
        raise HTTPException(400, "박자를 찾지 못한 곡은 악보로 만들 수 없습니다")
    if ext == "pdf" and not sheet.installed():
        raise HTTPException(400, "PDF 악보에 필요한 패키지가 없습니다: DEFORMER_TRANSCRIBE=1 make download")
    title = api_job(job_id).get("filename") or job_id
    if Path(title).suffix.lower() in folders.AUDIO_EXT:     # not for a video's title, which may hold any dot
        title = title[:-len(Path(title).suffix)]
    xml = score.to_musicxml(data, stem, title, scale)
    if ext == "pdf":
        return Response(sheet.to_pdf(xml, title, "Full score" if stem == "all" else stem.replace("_", " ")), media_type="application/pdf")
    return Response(xml, media_type="application/vnd.recordare.musicxml+xml")


@app.get("/api/jobs/{job_id}")
def api_job(job_id: str):
    if job_id not in jobs:
        p = JOBS_DIR / job_id / "result.json"
        if p.exists():
            return json.loads(p.read_text())
        raise HTTPException(404)
    return {**jobs[job_id], "queue": work.qsize()}


@app.delete("/api/jobs/{job_id}", dependencies=[Depends(local_only)])
def api_delete_job(job_id: str):
    """Delete a job with its files. One that waits for its separation is taken out of the queue; a running one is refused."""
    d = JOBS_DIR / job_id
    if d.resolve().parent != JOBS_DIR.resolve() or not (job_id in jobs or (d / "result.json").exists()):     # "..", a link, not a job
        raise HTTPException(404)
    job = jobs.get(job_id, {})
    if job.get("status", "done") not in ("done", "error", "queued") or job.get("transcription", {}).get("status") in ("queued", "loading", "running"):
        raise HTTPException(409, "진행 중인 작업은 지울 수 없습니다. 끝난 뒤에 지우세요")
    jobs.pop(job_id, None)
    try:
        if d.exists():
            shutil.rmtree(d)
    except OSError as e:      # Windows: a file is still being read
        raise HTTPException(500, f"일부 파일을 지우지 못했습니다: {e.strerror}") from e
    return {}


@app.get("/jobs/{job_id}/{name}")
def job_file(job_id: str, name: str):
    p = (JOBS_DIR / job_id / name).resolve()
    if not p.is_relative_to(JOBS_DIR.resolve()) or not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    _uvicorn = uvicorn.Server(uvicorn.Config(
        app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8417)),
        access_log=False,                # would flood the page's log
        timeout_graceful_shutdown=2))    # event streams stay open: do not wait for them on Ctrl+C
    try:
        _uvicorn.run()
    except KeyboardInterrupt:
        pass
    if _updating:
        sys.stdout.flush()
        os._exit(release.EXIT_CODE)      # the worker may be in the middle of loading the model: a crash there would hide the code
    if not _uvicorn.started:
        sys.exit(3)
