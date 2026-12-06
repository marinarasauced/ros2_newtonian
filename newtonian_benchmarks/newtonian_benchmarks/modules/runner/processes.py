
from __future__ import annotations

import atexit
import ctypes
import os
import re
import signal
import subprocess
import sys
import threading
from pathlib import Path


_PR_SET_PDEATHSIG = 1
_ACTIVE_LOCK = threading.Lock()
_ACTIVE: set[Process] = set()


def _child_preexec() -> None:
    """
    Starts a new session (so stop() can signal the whole child process group) and,
    on Linux, binds child lifetime to the parent process via PR_SET_PDEATHSIG so
    child simulators/controllers can never stay orphaned if bench is killed.
    """
    os.setsid()
    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL("libc.so.6")
            libc.prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)
        except Exception:
            pass


def stop_all() -> None:
    """
    Stops every tracked child process group still alive (safe to call from atexit/finally).
    """
    with _ACTIVE_LOCK:
        procs = list(_ACTIVE)
    for proc in procs:
        try:
            proc.stop()
        except Exception:
            pass


atexit.register(stop_all)


class Process:
    """
    Child process with its output in a log file.
    """

    def __init__(self, cmd: list[str], log: Path, env: dict[str, str]) -> None:
        """
        Starts the command 'cmd'.
        """
        log.parent.mkdir(parents=True, exist_ok=True)

        self.log = log
        self.fh = open(log, "wb")
        self._stopped = False
        self.p = subprocess.Popen(cmd, stdout=self.fh, stderr=subprocess.STDOUT, env=env, preexec_fn=_child_preexec)
        with _ACTIVE_LOCK:
            _ACTIVE.add(self)

    def is_alive(self) -> bool:
        """
        Returns True while the process runs.
        """
        return self.p.poll() is None

    def stop(self) -> None:
        """
        Stops the process.
        """
        if self._stopped:
            return
        self._stopped = True
        with _ACTIVE_LOCK:
            _ACTIVE.discard(self)
        self._signal(sig=signal.SIGINT, timeout=8)
        self._signal(sig=signal.SIGKILL, timeout=5)
        try:
            self.fh.close()
        except Exception:
            pass

    def _signal(self, sig: int, timeout: float) -> None:
        """
        Sends the signal 'sig' to the process group.
        """
        if self.p.poll() is not None:
            return

        try:
            os.killpg(self.p.pid, sig)
            self.p.wait(timeout=timeout)
        except Exception:
            pass


_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")


def expand_environment(text: str, env: dict[str, str] | None = None) -> str:
    """
    Returns 'text' with $VAR and ${VAR} expanded from 'env' (or os.environ) without mutating os.environ.
    """
    source = os.environ if env is None else env
    return _ENV_RE.sub(lambda m: source.get(m.group(1) or m.group(2), m.group(0)), text)
