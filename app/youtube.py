"""YouTube login for yt-dlp: a cookies.txt added through the page, else a browser's cookies; and whether it gets 256k."""
import os
import threading
import time
from pathlib import Path

COOKIES = Path(__file__).resolve().parent.parent / "cookies.txt"   # gitignored; yt-dlp keeps it refreshed
PROBE_URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
CACHE_SEC = 3600

_lock = threading.Lock()
_cached: dict | None = None
_cached_at = 0.0


class Logger:
    """yt-dlp messages go to the server log."""
    def debug(self, msg):
        if not msg.startswith("[debug] "):
            print(msg, flush=True)

    def info(self, msg):
        print(msg, flush=True)

    def warning(self, msg):
        print(f"[yt-dlp] WARNING: {msg}", flush=True)

    def error(self, msg):
        print(f"[yt-dlp] {msg}", flush=True)


def login(browser: str) -> tuple[str, dict]:
    """(what the login comes from, yt-dlp options for it); ('', {}) without one. `browser` is BROWSER[:PROFILE]."""
    if COOKIES.exists():
        return "cookies.txt", {"cookiefile": str(COOKIES)}
    if browser:
        name, _, profile = browser.partition(":")
        return name, {"cookiesfrombrowser": (name.lower(), profile or None, None, None)}
    return "", {}


def _probe(opts: dict) -> dict:
    import yt_dlp
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            try:
                ydl.cookiejar   # loads the cookies
            except Exception as e:  # noqa: BLE001 - e.g. Chrome on Windows: locked or app-bound encrypted
                return {"state": "unreadable", "error": str(e).removeprefix("ERROR: ")}
            ie = ydl.get_info_extractor("Youtube")
            if not ie.is_authenticated:
                return {"state": "signed_out"}
            info = ydl.extract_info(PROBE_URL, download=False, process=False)
            if not ie.is_authenticated:   # YouTube clears the login cookie when the session is no longer valid
                return {"state": "signed_out"}
            ids = {str(f.get("format_id", "")).split("-")[0] for f in info.get("formats") or []}
            return {"state": "opus256" if "774" in ids else "aac256" if "141" in ids else "basic"}
    except Exception as e:  # noqa: BLE001 - shown on the page
        return {"state": "error", "error": str(e).removeprefix("ERROR: ")}


def status(browser: str, base_opts: dict, refresh: bool = False) -> dict:
    """state: none | unreadable | signed_out | basic | aac256 | opus256 | error; `via` is where the login comes from.
    Asks YouTube only when there is a login to check, and remembers the answer for an hour."""
    global _cached, _cached_at
    with _lock:
        via, opts = login(browser)
        if not via:
            return {"state": "none", "via": ""}
        if refresh or _cached is None or time.time() - _cached_at > CACHE_SEC:
            _cached, _cached_at = {**_probe({**base_opts, **opts}), "via": via}, time.time()
            print(f"YouTube login check ({via}): {_cached['state']}", flush=True)
        return _cached


def save_cookies(text: str):
    """Store the youtube.com lines of a Netscape cookies.txt; other sites' cookies are dropped."""
    global _cached
    keep = []
    for line in text.splitlines():
        cols = line.split("\t")
        domain = cols[0].removeprefix("#HttpOnly_").lstrip(".").lower()
        if len(cols) == 7 and (domain == "youtube.com" or domain.endswith(".youtube.com")):
            keep.append(line)
    if not keep:
        raise ValueError("youtube.com 쿠키가 없습니다. Netscape 형식의 cookies.txt인지 확인하세요")
    with _lock:
        with open(os.open(COOKIES, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8", newline="\n") as f:
            f.write("# Netscape HTTP Cookie File\n\n" + "\n".join(keep) + "\n")
        _cached = None


def delete_cookies():
    global _cached
    with _lock:
        COOKIES.unlink(missing_ok=True)
        _cached = None
