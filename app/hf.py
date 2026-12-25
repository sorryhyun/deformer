"""Hugging Face access for gated weights: a token added through the page, else this machine's login; and downloads."""
import os
import re
import threading
import traceback
from pathlib import Path

TOKEN = Path(__file__).resolve().parent.parent / "hf_token"   # gitignored; the machine's own login is never changed

_lock = threading.Lock()
_download: dict = {"status": "idle"}   # idle | running | done | error


def token() -> tuple[str | None, str]:
    """(the token, where it comes from: page | env | login | '')."""
    if TOKEN.exists():
        return TOKEN.read_text().strip(), "page"
    from huggingface_hub import get_token
    t = get_token()
    if not t:
        return None, ""
    return t, "env" if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") else "login"


def _user(t: str) -> str:
    """The account a token belongs to; ValueError when Hugging Face does not accept it."""
    from huggingface_hub import whoami
    from huggingface_hub.errors import HfHubHTTPError
    try:
        return whoami(token=t)["name"]
    except HfHubHTTPError as e:
        if e.response is not None and e.response.status_code == 401:
            raise ValueError("Hugging Face가 이 토큰을 받아들이지 않습니다. 만료됐거나 잘못 복사됐는지 확인하세요") from e
        raise


def save_token(text: str) -> str:
    """Store a token once Hugging Face has accepted it; returns the account's name."""
    t = text.strip()
    if not re.fullmatch(r"hf_[A-Za-z0-9_-]+", t):
        raise ValueError("hf_로 시작하는 액세스 토큰을 넣으세요")
    user = _user(t)
    TOKEN.unlink(missing_ok=True)      # so that the mode below applies
    with open(os.open(TOKEN, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8", newline="\n") as f:
        f.write(t + "\n")
    return user


def delete_token():
    TOKEN.unlink(missing_ok=True)


def check(repo: str, filename: str, revision: str) -> dict:
    """Asks Hugging Face whether the token may download a file.
    access: ok | none (no token) | bad_token | gated (terms not accepted, or a token without that permission) | error."""
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    from huggingface_hub.errors import GatedRepoError
    out = {}
    try:
        t, _ = token()
        if not t:
            return {"access": "none"}
        out["user"] = _user(t)
        get_hf_file_metadata(hf_hub_url(repo, filename, revision=revision), token=t)
        return {**out, "access": "ok"}
    except ValueError as e:
        return {**out, "access": "bad_token", "error": str(e)}
    except GatedRepoError:
        return {**out, "access": "gated"}
    except Exception as e:  # noqa: BLE001 - offline, rate limit, ...; shown on the page
        return {**out, "access": "error", "error": f"{type(e).__name__}: {e}"}


class Progress:
    """A stand-in for tqdm that huggingface_hub reports to. With `update_transfer` it gets both of Xet's counts: bytes
    received, and bytes written, which lag behind."""

    def __init__(self, *_args, total=None, initial=0, **_kwargs):
        self.total, self.n, self.received = total, initial or 0, 0

    def _show(self):
        global _download
        if self.total:
            _download = {"status": "running", "progress": min(1.0, max(self.n, self.received) / self.total)}

    def update(self, n=1):
        self.n += n
        self._show()

    def update_transfer(self, n=1):
        self.received += n
        self._show()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        pass

    def _ignore(self, *_args, **_kwargs):
        pass

    set_postfix_str = set_transfer_postfix_str = set_description = refresh = close = _ignore


def download_state() -> dict:
    return _download


def start_download(fetch):
    """Run fetch(tqdm_class) on its own thread, one at a time."""
    global _download

    def run():
        global _download
        try:
            fetch(Progress)
            _download = {"status": "done"}
        except Exception as e:  # noqa: BLE001 - shown on the page
            traceback.print_exc()
            _download = {"status": "error", "error": f"{type(e).__name__}: {e}"}

    with _lock:
        if _download["status"] == "running":
            return
        _download = {"status": "running", "progress": 0.0}
    threading.Thread(target=run, daemon=True).start()
