"""The Jarvis terminal: one real terminal session, held by `manamap serve`, shown in the page.

THE PILOT WORKS IN CLAUDE CODE, and Jarvis is a skill inside it. So the bench's Jarvis page
does not imitate a chat: it shows the real thing. `manamap serve` starts ONE `claude` session
in a pseudo-terminal at the repo root and keeps it; the page (`viz/jarvis.html`, xterm.js)
draws its output and sends its keystrokes. Reload the page and the same session is still
there, with its recent screen replayed.

  * ONE SESSION, ONE COMMAND. The command is `COMMAND` (the `claude` on PATH), never anything
    a caller sends: the page can type INTO the session, it cannot choose what runs.
  * LOCAL ONLY, like the rest of `/api`: bound to 127.0.0.1, Host and Origin checked, JSON
    bodies only (`serve.Handler`). Every call here changes or reads a live terminal, so none
    is GETTABLE.
  * OUTPUT IS A BYTE LOG WITH OFFSETS. `read(offset)` waits up to `WAIT_S` for bytes past
    `offset` and returns them (base64) with the next offset: a long poll, so the standard
    library's server needs nothing new. The log keeps the last `KEEP` bytes; a reader that
    fell behind is told where the log now starts and replays from there.
  * NO MODEL CALL IS MADE HERE. The session is the pilot's own Claude Code, billed and
    permissioned exactly as when he opens it in a terminal. This module only carries bytes.
"""

import base64
import fcntl
import os
import pty
import shutil
import signal
import struct
import termios
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
#: What the terminal runs. A list, resolved at start; tests replace it with a shell one-liner.
COMMAND = ["claude"]
#: Bytes of output kept for replay, and how long a read waits for something new.
KEEP = 400_000
WAIT_S = 20.0
MAX_INPUT = 65_536

_LOCK = threading.Lock()
_SESSION = None


class _Session:
    def __init__(self, argv, cols, rows):
        exe = shutil.which(argv[0])
        if not exe:
            raise RuntimeError(f"`{argv[0]}` is not on PATH — the Jarvis terminal runs your "
                               f"Claude Code; install it or start `manamap serve` from a shell that has it")
        env = dict(os.environ, TERM="xterm-256color", COLORTERM="truecolor")
        self.argv = [exe, *argv[1:]]
        self.started = time.time()
        self.log = bytearray()
        self.base = 0                      # offset of log[0] in the whole stream
        self.cond = threading.Condition()
        self.exit = None
        self.pid, self.fd = pty.fork()
        if self.pid == 0:                  # the child: become the command, in the repo root
            try:
                os.chdir(ROOT)
                os.execve(exe, self.argv, env)
            finally:
                os._exit(127)
        self.resize(cols, rows)
        threading.Thread(target=self._pump, name="term-pump", daemon=True).start()

    @property
    def alive(self):
        return self.exit is None

    @property
    def end(self):
        return self.base + len(self.log)

    def _pump(self):
        while True:
            try:
                chunk = os.read(self.fd, 65536)
            except OSError:
                chunk = b""
            with self.cond:
                if chunk:
                    self.log += chunk
                    over = len(self.log) - KEEP
                    if over > 0:
                        del self.log[:over]
                        self.base += over
                else:
                    try:
                        _, status = os.waitpid(self.pid, 0)
                        self.exit = os.waitstatus_to_exitcode(status)
                    except ChildProcessError:
                        self.exit = -1
                self.cond.notify_all()
            if not chunk:
                return

    def resize(self, cols, rows):
        cols, rows = max(20, min(int(cols), 400)), max(5, min(int(rows), 200))
        try:
            fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
        except OSError:
            pass
        self.cols, self.rows = cols, rows

    def write(self, data):
        if self.alive:
            os.write(self.fd, data)

    def stop(self):
        if self.alive:
            for sig in (signal.SIGHUP, signal.SIGTERM):
                try:
                    os.kill(self.pid, sig)
                except ProcessLookupError:
                    break
                with self.cond:
                    if self.cond.wait_for(lambda: not self.alive, timeout=2.0):
                        break
        try:
            os.close(self.fd)
        except OSError:
            pass


def _state(s):
    if s is None:
        return {"open": False}
    return {"open": True, "alive": s.alive, "exit": s.exit, "end": s.end, "start": s.base,
            "cols": s.cols, "rows": s.rows, "started": s.started, "command": Path(s.argv[0]).name}


def state():
    """Is there a session, and where does its output stand. Starts nothing."""
    return _state(_SESSION)


def open_(cols=120, rows=32, fresh=False):
    """The session, started if there is none (or if the last one ended, or `fresh` asks)."""
    global _SESSION
    with _LOCK:
        s = _SESSION
        if s is not None and (fresh or not s.alive):
            s.stop()
            s = None
        if s is None:
            s = _SESSION = _Session(list(COMMAND), cols, rows)
        else:
            s.resize(cols, rows)
        return _state(s)


def read(offset=0, wait=None):
    """Output from `offset` on, waiting up to `wait` seconds for any. `offset` past the kept
    log's start is honoured; one before it is moved up to the start (`start` says so)."""
    s = _SESSION
    if s is None:
        return {"open": False, "data": "", "offset": 0}
    wait = WAIT_S if wait is None else max(0.0, min(float(wait), 60.0))
    with s.cond:
        s.cond.wait_for(lambda: s.end > offset or not s.alive, timeout=wait)
        at = max(int(offset), s.base)
        chunk = bytes(s.log[at - s.base:])
        return dict(_state(s), data=base64.b64encode(chunk).decode("ascii"), offset=at + len(chunk),
                    skipped=max(0, s.base - int(offset)))


def write(data):
    """Keystrokes into the session, as text (UTF-8)."""
    s = _SESSION
    if s is None or not s.alive:
        raise ValueError("no terminal session is running — open one first")
    blob = data.encode("utf-8")
    if len(blob) > MAX_INPUT:
        raise ValueError(f"{len(blob):,} bytes in one write; the terminal takes {MAX_INPUT:,} at most")
    s.write(blob)
    return {"written": len(blob)}


def resize(cols, rows):
    s = _SESSION
    if s is None:
        raise ValueError("no terminal session is running — open one first")
    s.resize(cols, rows)
    return _state(s)


def close():
    """End the session. The next `open_` starts a new one."""
    global _SESSION
    with _LOCK:
        s, _SESSION = _SESSION, None
    if s is not None:
        s.stop()
    return {"open": False}
