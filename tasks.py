#!/usr/bin/env python3
"""Cross-platform task runner; the Makefile forwards every target here.

    python tasks.py download     # upstream DeFormer @ UPSTREAM_REV, .venv, checksum-verified checkpoint
    python tasks.py start        # web UI; env HOST / PORT / OPEN=0 / DEFORMER_COMPILE=0

Standard library only: `download` runs before .venv exists, through
`uv run --no-project --python 3.12 python tasks.py download` (what install.sh / install.ps1 do).
"""
import hashlib
import io
import os
import shutil
import subprocess
import sys
import threading
import time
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
CKPT_SHA = "71e7349625f591af13ecfb2a6dee3411f80609be7066bb278826ef0952d6f7ae"
REQS = ROOT / "requirements.txt"
STAMP = ROOT / ".venv" / ".installed"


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
        shutil.rmtree(UPSTREAM_DIR)
    url = f"https://github.com/{UPSTREAM_REPO}/archive/{UPSTREAM_REV}.zip"
    say(f"downloading {url}")
    with urllib.request.urlopen(url) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    tmp = ROOT / ".deformer_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    z.extractall(tmp)
    (top,) = [p for p in tmp.iterdir() if p.is_dir()]   # DeFormer-<sha>/
    top.rename(UPSTREAM_DIR)
    tmp.rmdir()
    stamp.write_text(UPSTREAM_REV + "\n")


def install_venv():
    if not VENV_PY.exists():
        run(uv(), "venv", "--python", "3.12", ROOT / ".venv")
    deps = [REQS, Path(__file__), UPSTREAM_DIR / ".deformer_rev"]
    if STAMP.exists() and all(STAMP.stat().st_mtime >= p.stat().st_mtime for p in deps if p.exists()):
        return
    cmd = [uv(), "pip", "install", "--python", VENV_PY, "-e", UPSTREAM_DIR, "-r", REQS]
    if WIN:
        # PyPI's Windows torch wheels are CPU-only: let uv pick the CUDA index from the driver.
        # triton-windows makes torch.compile work; if it does not, the server falls back to eager.
        cmd += ["--torch-backend", "auto", "triton-windows"]
    for attempt in range(3):   # Windows: antivirus often locks uv's freshly written .exe trampolines
        try:
            run(*cmd)
            break
        except subprocess.CalledProcessError:
            if attempt == 2:
                raise
            say(f"uv pip install failed, retrying ({attempt + 1}/2)")
            time.sleep(3)
    STAMP.touch()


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


def cmd_download(_args):
    fetch_upstream()
    install_venv()
    fetch_checkpoint()
    say("done: python tasks.py start  (or make start)")


def cmd_start(_args):
    if not VENV_PY.exists() or not CKPT.exists():
        sys.exit("not installed: run `python tasks.py download` (or make download) first")
    host, port = os.environ.get("HOST", "127.0.0.1"), os.environ.get("PORT", "8000")
    url = f"http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}/"   # 0.0.0.0 is a bind address, not a reachable one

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
    env = {**os.environ, "HOST": host, "PORT": port}
    try:
        sys.exit(subprocess.call([str(VENV_PY), str(ROOT / "app" / "server.py")], env=env))
    except KeyboardInterrupt:
        pass


COMMANDS = {
    "download": (cmd_download, "upstream code (pinned) + .venv (uv, py3.12) + sha256-verified checkpoints/deformer_m.pt"),
    "start": (cmd_start, "web UI on http://HOST:PORT (127.0.0.1:8000), opens the browser (OPEN=0 to skip)"),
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
