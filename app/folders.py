"""Local folders offered in the UI: default locations, listing, and OS-event based change watching."""
import os
from pathlib import Path

from watchfiles import awatch

AUDIO_EXT = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".webm", ".aif", ".aiff", ".wma",
             ".mp4", ".mkv", ".mov"}
RESCAN_MS = 10_000   # safety net for places without change events (network drives)


def defaults() -> list[dict]:
    home = Path.home()
    found = {"다운로드": home / "Downloads", "음악": home / "Music", "바탕 화면": home / "Desktop"}
    if os.name == "nt":   # these are often moved (OneDrive, another drive); the registry has the real location
        import winreg
        names = {"다운로드": "{374DE290-123F-4565-9164-39C4925E467B}", "음악": "My Music", "바탕 화면": "Desktop"}
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                                r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders") as key:
                for label, value in names.items():
                    try:
                        found[label] = Path(os.path.expandvars(winreg.QueryValueEx(key, value)[0]))
                    except OSError:
                        pass
        except OSError:
            pass
    return [{"label": k, "path": str(p)} for k, p in found.items() if p.is_dir()]


def listing(folder: Path) -> list[dict]:
    """Audio files directly inside `folder`, newest first."""
    out = []
    with os.scandir(folder) as it:
        for e in it:
            try:
                if Path(e.name).suffix.lower() in AUDIO_EXT and e.is_file():
                    st = e.stat()
                    out.append({"name": e.name, "path": e.path, "size": st.st_size, "mtime": st.st_mtime})
            except OSError:   # vanished or unreadable meanwhile
                continue
    return sorted(out, key=lambda f: -f["mtime"])[:500]


async def changes(folder: Path):
    """Yield the listing now and whenever it changes; None as a keep-alive when nothing did."""
    last = listing(folder)
    yield last
    async for _ in awatch(folder, recursive=False, debounce=400, rust_timeout=RESCAN_MS, yield_on_timeout=True):
        cur = listing(folder)
        yield cur if cur != last else None
        last = cur
