"""Mirror stdout/stderr into a ring buffer so the web UI can show the server log."""
import sys
import threading
import time
from collections import deque

_lines: "deque[tuple[int, str]]" = deque(maxlen=2000)
_lock = threading.Lock()
_seq = 0


def _add(line: str):
    global _seq
    with _lock:
        _seq += 1
        _lines.append((_seq, f"{time.strftime('%H:%M:%S')} {line}"))


def since(seq: int) -> tuple[int, list[str]]:
    """Lines added after `seq`, and the new position."""
    with _lock:
        return _seq, [s for i, s in _lines if i > seq]


class Tee:
    def __init__(self, stream):
        self._stream, self._partial = stream, threading.local()   # per thread: concurrent prints must not interleave

    def write(self, s: str) -> int:
        self._stream.write(s)
        *full, rest = (getattr(self._partial, "s", "") + s).split("\n")
        self._partial.s = rest.rsplit("\r", 1)[-1]                # progress bars redraw with \r: keep the last state
        for line in full:
            line = line.rstrip("\r").rsplit("\r", 1)[-1]
            if line.strip():
                _add(line)
        return len(s)

    def __getattr__(self, name):
        return getattr(self._stream, name)


def install():
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name)
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")   # a cp949 console must not crash on titles it cannot encode
        setattr(sys, name, Tee(stream))
