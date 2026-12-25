"""Updates: which release this is, whether GitHub has a newer one, and putting its files in place.

The page's button stops the server with EXIT_CODE; `tasks.py start`, which waits for it, then updates and starts again.
Standard library only, and nothing of the app: tasks.py imports this, and it replaces its own file.
"""
import functools
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "sorryhyun/deformer"
EXIT_CODE = 75
CHECK_EVERY = 3600     # seconds; GitHub allows 60 anonymous requests an hour

_latest: tuple[float, dict] | None = None   # (when, what latest() found)


@functools.cache
def version() -> str:
    """'v0.3.0', 'v0.3.0-5-g0dfa01b' (5 commits later), or '' when unknown. Cached: a `git pull` does not change what is running."""
    text = (ROOT / "app" / "version.txt").read_text().strip()   # filled in by GitHub (.gitattributes), not in a clone
    if not text.startswith("$"):
        return text
    try:
        return subprocess.run(["git", "describe", "--tags"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def number(tag: str) -> tuple[int, ...]:
    """'v0.3.0' and 'v0.3.0-5-g0dfa01b' -> (0, 3, 0); () for anything else."""
    m = re.fullmatch(r"v(\d+(?:\.\d+)*)(?:-\d+-g[0-9a-f]+)?", tag)
    return tuple(map(int, m[1].split("."))) if m else ()


def latest() -> dict:
    """The newest release on GitHub: tag, release notes, page."""
    with urllib.request.urlopen(f"https://api.github.com/repos/{REPO}/releases/latest", timeout=10) as r:
        d = json.load(r)
    if not number(d["tag_name"]):
        raise ValueError(f"unexpected release tag {d['tag_name']!r}")
    return {"latest": d["tag_name"], "notes": d["body"] or "", "url": d["html_url"]}


def status(refresh: bool = False) -> dict:
    """For the page. Without `refresh` GitHub is asked once an hour at most, and never with DEFORMER_UPDATE_CHECK=0."""
    global _latest
    out = {"version": version(), "newer": False, "command": command(), "failed": os.environ.get("DEFORMER_UPDATE_ERROR", "")}
    if refresh or (os.environ.get("DEFORMER_UPDATE_CHECK", "1") != "0" and (not _latest or time.time() - _latest[0] > CHECK_EVERY)):
        try:
            _latest = time.time(), latest()
        except Exception as e:  # noqa: BLE001 - offline, rate limit, ...; shown on the page
            return {**out, "error": f"{type(e).__name__}: {e}"}
    if not _latest:
        return out
    return {**out, **_latest[1], "newer": bool(number(version())) and number(_latest[1]["latest"]) > number(version())}


def command() -> str:
    """What to run by hand where the button cannot update, else ''."""
    if (ROOT / ".git").exists():      # its files are git's
        return "git pull\nuv run --no-project --python 3.12 python tasks.py download"
    if os.environ.get("DEFORMER_CAN_UPDATE") != "1":     # app/server.py run directly: nobody waits for EXIT_CODE
        return "uv run --no-project --python 3.12 python tasks.py start"
    return ""


def download(tag: str) -> bytes:
    with urllib.request.urlopen(f"https://github.com/{REPO}/archive/refs/tags/{tag}.tar.gz", timeout=60) as r:
        return r.read()


def _move(src: Path, dst: Path):
    for attempt in range(5):   # Windows: antivirus briefly locks files that were just written
        try:
            src.rename(dst)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(1)


def replace_files(archive: bytes):
    """Put each top-level entry of a release in place, the one it replaces in .previous/ (as install.sh and install.ps1 do).
    Returns a function that undoes it; when this fails, it is undone already."""
    tmp, old = ROOT / ".update_tmp", ROOT / ".previous"
    shutil.rmtree(tmp, ignore_errors=True)
    done = []

    def restore():
        while done:
            dst = ROOT / done.pop()
            if dst.is_dir():
                shutil.rmtree(dst)
            else:
                dst.unlink(missing_ok=True)
            if (old / dst.name).exists():
                _move(old / dst.name, dst)

    try:
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as t:
            t.extractall(tmp, filter="data")
        (top,) = [p for p in tmp.iterdir() if p.is_dir()]      # deformer-<version>/
        if not (top / "tasks.py").is_file() or not (top / "app" / "server.py").is_file():
            raise ValueError("unexpected archive layout")
        if old.exists():
            shutil.rmtree(old)
        old.mkdir()
        for src in sorted(top.iterdir()):
            dst = ROOT / src.name
            if dst.exists():
                _move(dst, old / src.name)
            done.append(src.name)      # only now: until it is moved away, dst is the old one
            _move(src, dst)
    except BaseException:
        restore()
        raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return restore
