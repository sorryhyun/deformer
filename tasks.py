#!/usr/bin/env python3
"""Cross-platform task runner; the Makefile forwards every target here.

    python tasks.py download     # upstream DeFormer @ UPSTREAM_REV, .venv, checksum-verified checkpoint
                                 # also the faster kernels, unless their variable is 0: DEFORMER_FA2 (fp16
                                 # FlashAttention, RTX 30-series and newer) and DEFORMER_INT8 (comfy-kitchen's
                                 # int8 GEMM for the De-Mix linears, with its GPTQ weights)
                                 # DEFORMER_TRANSCRIBE=1 adds MuScriptor (stems -> MIDI, 5.5 GB, gated)
    python tasks.py test         # tests/ (pytest; CPU only, no network, no checkpoint)
    python tasks.py start        # web UI; env HOST / PORT / OPEN=0 / DEFORMER_COMPILE=0 / DEFORMER_COOKIES_BROWSER=0

Standard library only: `download` runs before .venv exists, through
`uv run --no-project --python 3.12 python tasks.py download` (what install.sh / install.ps1 do).
"""
import hashlib
import io
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WIN = os.name == "nt"
VENV_PY = ROOT / ".venv" / ("Scripts/python.exe" if WIN else "bin/python")
UPSTREAM_REPO = "facebookresearch/DeFormer"
UPSTREAM_REV = "5adac7a7b51dab825457565a207fcfaae3d838cd"   # private internals lowmem.py patches are checked against this
UPSTREAM_DIR = ROOT / "DeFormer"
CKPT = ROOT / "checkpoints" / "deformer_m.pt"
DEFAULT_PORT = 8417                 # off the 8000/8080 that local dev tools probe
PORT_TRIES = 20                     # a busy port moves start to the next one, up to PORT+19
CKPT_SHA = "71e7349625f591af13ecfb2a6dee3411f80609be7066bb278826ef0952d6f7ae"
# Offline int8 GPTQ weights for the De-Mix linears (the `int8` group). Without them the int8 path quantizes at load (round-to-nearest).
INT8_REPO = "sorryhyun/deformer-m-int8-gptq"
INT8_REV = "3c3155624fd7282b056e9f3fab04c76239f88fad"
INT8_CKPT = ROOT / "checkpoints" / "deformer_m_demix_int8_gptq.safetensors"
INT8_SHA = "6274d5d3f6d78612c702175a949f25784a31a3591fc09beea9393e073a3692ac"


def say(msg: str):
    print(f"==> {msg}", flush=True)


def run(*cmd):
    print("+ " + " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def uv() -> str:
    exe = "uv.exe" if WIN else "uv"
    for c in (os.environ.get("UV"), shutil.which("uv"), Path.home() / ".local" / "bin" / exe,
              Path.home() / ".cargo" / "bin" / exe):
        if c and Path(c).is_file():
            return str(c)
    sys.exit("uv not found: install it from https://astral.sh/uv")


def fetch_upstream():
    """DeFormer source as a zip of the pinned commit (no git needed). Re-fetched when UPSTREAM_REV changes."""
    stamp = UPSTREAM_DIR / ".deformer_rev"
    if (UPSTREAM_DIR / "pyproject.toml").exists():
        if not stamp.exists() or stamp.read_text().strip() == UPSTREAM_REV:
            return   # pinned, or an older `git clone` checkout: left alone
        say(f"UPSTREAM_REV changed, replacing {UPSTREAM_DIR.name}/")
    url = f"https://github.com/{UPSTREAM_REPO}/archive/{UPSTREAM_REV}.zip"
    say(f"downloading {url}")
    with urllib.request.urlopen(url) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    tmp = ROOT / ".deformer_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    z.extractall(tmp)
    (top,) = [p for p in tmp.iterdir() if p.is_dir()]   # DeFormer-<sha>/
    if UPSTREAM_DIR.exists():      # only now: a failed download leaves the old one
        shutil.rmtree(UPSTREAM_DIR)
    top.rename(UPSTREAM_DIR)
    tmp.rmdir()
    stamp.write_text(UPSTREAM_REV + "\n")


def want_group(env_var: str) -> bool:
    """The kernels are installed unless env_var=0."""
    return os.environ.get(env_var, "1") == "1"


def gpu_generation() -> int:
    """Major compute capability of the newest NVIDIA GPU (12: RTX 50-series, 8: RTX 30 / 40), 0 without one."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout
        return max((int(line.split(".")[0]) for line in out.split()), default=0)
    except (OSError, subprocess.CalledProcessError, ValueError):
        return 0


FA2_GROUPS = {12: "fa2-sm120", 8: "fa2-sm80"}   # a flash-attention-fp16 wheel has the kernels of one GPU generation


def kernel_groups() -> dict[str, bool]:
    """The optional kernel groups of pyproject.toml, and whether to install each."""
    fa2 = FA2_GROUPS.get(gpu_generation()) if want_group("DEFORMER_FA2") else None
    return {**{g: g == fa2 for g in FA2_GROUPS.values()}, "int8": want_group("DEFORMER_INT8")}


def want_transcribe() -> bool:
    """Only with DEFORMER_TRANSCRIBE=1; once installed, later downloads keep it until DEFORMER_TRANSCRIBE=0."""
    env = os.environ.get("DEFORMER_TRANSCRIBE")
    if env is not None:
        return env == "1"
    return any((ROOT / ".venv").glob("[Ll]ib/python*/site-packages/muscriptor")) or \
        (ROOT / ".venv" / "Lib" / "site-packages" / "muscriptor").exists()


def install_venv(transcribe: bool):
    """.venv exactly as uv.lock pins it (pyproject.toml), then yt-dlp past the lock: YouTube breaks old releases."""
    # pyproject's default-groups has kernels too (for a plain `uv sync`), so a group left out needs --no-group
    wanted = {**kernel_groups(), "transcribe": transcribe}
    groups = [a for g, want in wanted.items() for a in ("--group" if want else "--no-group", g)]
    for cmd in ([uv(), "sync", "--project", ROOT, "--locked", *groups],
                [uv(), "pip", "install", "--python", VENV_PY, "--upgrade", "yt-dlp[default]"]):
        for attempt in range(3):   # Windows: antivirus often locks uv's freshly written .exe trampolines
            try:
                run(*cmd)
                break
            except subprocess.CalledProcessError:
                if attempt == 2:
                    raise
                say(f"uv failed, retrying ({attempt + 1}/2)")
                time.sleep(3)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch_checkpoint():
    if CKPT.exists():
        return
    say("downloading DeFormer-M checkpoint (~1 GB)")
    run(VENV_PY, "-c", "from huggingface_hub import hf_hub_download as d; "
        f"d('facebook/DeFormer', 'deformer_m.pt', local_dir={str(CKPT.parent)!r})")
    got = sha256(CKPT)
    if got != CKPT_SHA:
        CKPT.unlink()
        sys.exit(f"checkpoint SHA-256 mismatch ({got}); deleted, re-run download")
    say("checkpoint SHA-256 OK")


def fetch_int8_weights():
    """The GPTQ weights, when the int8 group is installed. Best effort: a failed fetch only warns."""
    if not want_group("DEFORMER_INT8") or (INT8_CKPT.exists() and sha256(INT8_CKPT) == INT8_SHA):
        return
    say(f"downloading int8 GPTQ weights from {INT8_REPO} (~110 MB)")
    try:
        run(VENV_PY, "-c", "from huggingface_hub import hf_hub_download as d; "
            f"d({INT8_REPO!r}, {INT8_CKPT.name!r}, revision={INT8_REV!r}, local_dir={str(INT8_CKPT.parent)!r})")
    except subprocess.CalledProcessError:
        say(f"could not fetch {INT8_REPO} ; int8 will quantize at load instead")
        return
    if sha256(INT8_CKPT) != INT8_SHA:
        INT8_CKPT.unlink()
        say("int8 GPTQ weights SHA-256 mismatch; deleted, int8 will quantize at load instead")
        return
    say("int8 GPTQ weights SHA-256 OK")


def fetch_transcriber():
    """MuScriptor's weights, into the Hugging Face cache. Best effort: without them the page has no transcription."""
    say("downloading MuScriptor-large (5.5 GB, unless the Hugging Face cache has it)")
    try:
        run(VENV_PY, "-c", f"import sys; sys.path.insert(0, {str(ROOT / 'app')!r}); import transcribe; transcribe.download()")
    except subprocess.CalledProcessError:
        say("could not fetch MuScriptor. Its weights are gated: accept the terms on "
            "https://huggingface.co/MuScriptor/muscriptor-large , then add a token on the page (top right, 채보 모델) "
            "or run `uvx hf auth login` and download again")


def cmd_download(_args):
    transcribe = want_transcribe()   # before install_venv changes what is installed
    fetch_upstream()
    install_venv(transcribe)
    fetch_checkpoint()
    fetch_int8_weights()
    if transcribe:
        fetch_transcriber()
    say("done: python tasks.py start  (or make start)")


def port_free(host, port):
    """True when nothing listens on port and host:port can be bound (uvicorn binds it moments later)."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return False                     # something answers there
    except OSError:
        pass
    with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET) as s:
        if not WIN:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)   # as uvicorn does: TIME_WAIT leftovers are fine
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def update(release) -> str:
    """Install the latest release over this one, with the server stopped. Returns why it failed, with the old version put back, or ''."""
    download = (sys.executable, ROOT / "tasks.py", "download")     # whichever tasks.py is in place by then
    try:
        tag = release.latest()["latest"]
        say(f"updating {release.version()} to {tag}")
        restore = release.replace_files(release.download(tag))
        try:
            run(*download)
        except BaseException:      # Ctrl+C too
            say("update failed, putting the old version back")
            restore()
            raise
    except Exception as e:  # noqa: BLE001 - shown on the page
        traceback.print_exc()
        if isinstance(e, subprocess.CalledProcessError):     # it may have changed .venv or DeFormer/ before it failed
            subprocess.run([str(c) for c in download])
            return "tasks.py download failed, see the terminal window"
        return f"{type(e).__name__}: {e}"
    say(f"updated to {tag}")
    return ""


def cmd_start(_args):
    if not VENV_PY.exists() or not CKPT.exists():
        sys.exit("not installed: run `python tasks.py download` (or make download) first")
    host, first = os.environ.get("HOST", "127.0.0.1"), int(os.environ.get("PORT", DEFAULT_PORT))
    port = next((p for p in range(first, first + PORT_TRIES) if port_free(host, p)), None)
    if port is None:
        sys.exit(f"ports {first}-{first + PORT_TRIES - 1} are all in use: set PORT=... to another one")
    if port != first:
        say(f"port {first} is in use, using {port}")
    port = str(port)
    url = f"http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}/"   # 0.0.0.0 is a bind address, not a reachable one
    say(f"starting on {url}")

    def open_when_up():
        for _ in range(240):
            try:
                urllib.request.urlopen(url, timeout=1)
                webbrowser.open_new_tab(url)
                return
            except OSError:
                time.sleep(0.5)

    if os.environ.get("OPEN", "1") == "1":
        threading.Thread(target=open_when_up, daemon=True).start()
    sys.path.append(str(ROOT / "app"))
    import release      # before an update replaces it
    env = {**os.environ, "HOST": host, "PORT": port, "DEFORMER_CAN_UPDATE": "1"}
    try:
        code = subprocess.call([str(VENV_PY), str(ROOT / "app" / "server.py")], env=env)
        if code == release.EXIT_CODE:      # the page's update button
            error = update(release)
            # the tasks.py that is there now, on the same port: the page waits for it and reloads
            code = subprocess.call([sys.executable, str(ROOT / "tasks.py"), "start"],
                                   env={**os.environ, "HOST": host, "PORT": port, "OPEN": "0", "DEFORMER_UPDATE_ERROR": error})
        sys.exit(code)
    except KeyboardInterrupt:
        pass


def cmd_test(args):
    # only adds the test group: --inexact keeps the optional groups and the newer yt-dlp
    run(uv(), "sync", "--project", ROOT, "--locked", "--inexact", "--only-group", "test", "--quiet")
    sys.exit(subprocess.call([str(VENV_PY), "-m", "pytest", *args], cwd=ROOT))


COMMANDS = {
    "test": (cmd_test, "tests/ with pytest: CPU only, no network, no checkpoint (make test ARGS='-k url')"),
    "download": (cmd_download, "upstream code (pinned) + .venv (uv, py3.12) + sha256-verified checkpoints/deformer_m.pt"),
    "start": (cmd_start, "web UI on http://HOST:PORT (127.0.0.1:8417, next free port if busy), opens the browser (OPEN=0 to skip)"),
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print(__doc__.strip() + "\n\ncommands:")
        for name, (_, help_) in COMMANDS.items():
            print(f"  {name:10} {help_}")
        sys.exit(0 if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "help") else 2)
    COMMANDS[sys.argv[1]][0](sys.argv[2:])


if __name__ == "__main__":
    main()
