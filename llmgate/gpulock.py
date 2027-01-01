"""The GPU lock shared with this machine's other GPU jobs: a file that every heavy GPU job flocks
while it runs (TTS renders, training, benchmarks, GPU browser tests).

Ollama loads models without it, so a model could sit in VRAM while a job holding the lock needed that
memory. The gateway takes part instead: it holds the lock while a model that needs it is loaded, queues
requests while another job holds it, and gives the GPU up when another job waits for the lock (unloads
its models between requests, then queues behind that job). /proc/locks shows who holds and who waits.
"""
from __future__ import annotations

import asyncio
import fcntl
import logging
import os
import pathlib
import threading
import time

log = logging.getLogger("llmgate.gpulock")


def _cmd(pid: int) -> str:
    try:
        return pathlib.Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()[:120]
    except OSError:
        return "?"


def tree(pid: int) -> set[int]:
    """pid and all its descendants (a lock is often held by a wrapper such as flock(1), whose child
    does the GPU work)."""
    children: dict[int, list[int]] = {}
    for d in pathlib.Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                ppid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            children.setdefault(ppid, []).append(int(d.name))
    out, todo = set(), [pid]
    while todo:
        p = todo.pop()
        if p not in out:
            out.add(p)
            todo += children.get(p, [])
    return out


class GpuLock:
    def __init__(self, path: str | os.PathLike):
        self.path = pathlib.Path(path).expanduser()
        self._fd: int | None = None
        self.held_since: float | None = None
        self._acquiring: asyncio.Future | None = None
        self.wait_started: float | None = None   # set while blocked behind another holder

    @property
    def held(self) -> bool:
        return self._fd is not None

    @property
    def waiting(self) -> bool:
        return self._acquiring is not None and not self._acquiring.done()

    async def acquire(self):
        """Take the lock, waiting behind whoever holds it. Several callers share one wait, and a
        cancelled request does not cancel it (the reaper releases a lock nobody needs)."""
        if self.held:
            return
        if self._acquiring is None or self._acquiring.done():
            self._acquiring = asyncio.get_running_loop().create_future()
            self._start_acquire(self._acquiring)
        await asyncio.shield(self._acquiring)

    def _start_acquire(self, fut: asyncio.Future):
        loop = asyncio.get_running_loop()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)

        def done(exc: BaseException | None):
            if exc is not None:
                self.wait_started = None
                os.close(fd)
                if not fut.done():
                    fut.set_exception(exc)
                return
            self._fd, self.held_since = fd, time.monotonic()
            if self.wait_started is not None:
                log.info("got %s after waiting %.0f s", self.path, self.held_since - self.wait_started)
            else:
                log.info("got %s", self.path)
            self.wait_started = None
            if not fut.done():
                fut.set_result(None)

        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.wait_started = time.monotonic()
            holders, _ = self.others()
            log.info("waiting for %s, held by %s", self.path,
                     "; ".join(f"pid {p} ({_cmd(p)})" for p in holders) or "another process")

            def wait():                       # a daemon thread: a blocked flock never holds up shutdown
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                    loop.call_soon_threadsafe(done, None)
                except BaseException as e:    # noqa: BLE001 - handed to the waiting requests
                    loop.call_soon_threadsafe(done, e)
            threading.Thread(target=wait, name="gpu-lock", daemon=True).start()
            return
        except BaseException as e:            # noqa: BLE001
            done(e)
            return
        done(None)

    def release(self, why: str):
        if self._fd is None:
            return
        fcntl.flock(self._fd, fcntl.LOCK_UN)
        os.close(self._fd)
        held = time.monotonic() - (self.held_since or time.monotonic())
        self._fd, self.held_since = None, None
        log.info("released %s after %.0f s: %s", self.path, held, why)

    def others(self) -> tuple[list[int], list[int]]:
        """(holders, waiters) of the lock other than this process, from /proc/locks."""
        try:
            st = os.stat(self.path)
            text = pathlib.Path("/proc/locks").read_text()
        except OSError:
            return [], []
        key = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
        me, holders, waiters = os.getpid(), [], []
        for line in text.splitlines():
            f = line.split()
            waiting = len(f) > 1 and f[1] == "->"
            if waiting:
                f = f[:1] + f[2:]
            if len(f) < 6 or f[1] != "FLOCK" or f[5] != key:
                continue
            pid = int(f[4])
            if pid != me:
                (waiters if waiting else holders).append(pid)
        return holders, waiters

    def status(self) -> dict:
        holders, waiters = self.others()
        return {"path": str(self.path), "held": self.held, "waiting": self.waiting,
                "held_s": round(time.monotonic() - self.held_since, 1) if self.held_since else None,
                "waiting_s": round(time.monotonic() - self.wait_started, 1) if self.wait_started else None,
                "other_holders": [{"pid": p, "cmd": _cmd(p)} for p in holders],
                "other_waiters": [{"pid": p, "cmd": _cmd(p)} for p in waiters]}
