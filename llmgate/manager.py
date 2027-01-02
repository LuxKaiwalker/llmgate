"""llama-server processes: load on demand, unload after keep_alive, make room on the GPU.

Behaves like Ollama's scheduler, because the other tools on this machine rely on it (a TTS job waits
for the GPU to empty, so the model has to leave VRAM on its own once idle):

- a model is loaded on its first request and stays until it has been idle for keep_alive
  (default 5 min; the latest request's keep_alive wins; 0 = unload right after; negative = never);
- to load a model that does not fit in free VRAM, idle models of ours are unloaded first (least
  recently used first), busy ones are waited for; memory held by other processes is never touched,
  llama-server's memory fit then keeps part of the model in system RAM, as Ollama did;
- the gateway never unloads a model that has requests in flight.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import pathlib
import re
import secrets
import signal
import socket
import time
from dataclasses import dataclass, field

import aiohttp

from .config import Config, ModelConfig
from . import quiet
from .gpulock import GpuLock, _cmd, tree

log = logging.getLogger("llmgate.manager")

VRAM_MARGIN_MB = 300
MIN_GPU_MB = 256        # less free VRAM than fit_target_mb + this: the model runs on the CPU only
LOCK_WAIT_WARN_S = 600.0                       # see Manager._check_lock_wait


class LoadError(RuntimeError):
    pass


@dataclass
class Runner:
    cfg: ModelConfig
    port: int
    proc: asyncio.subprocess.Process | None = None
    ready: bool = False
    in_flight: int = 0
    expires_at: float | None = None           # monotonic; None while busy or when kept forever
    keep_forever: bool = False
    last_used: float = field(default_factory=time.monotonic)
    loaded_at: float = 0.0
    load_seconds: float = 0.0
    idle: asyncio.Event = field(default_factory=asyncio.Event)
    log_task: asyncio.Task | None = None
    cpu_only: bool = False                    # started without the GPU (too little free VRAM)
    weights_mb: dict[str, float] = field(default_factory=dict)   # "CPU"/"GPU" -> model buffers, from the load log
    gpu_layers: list[tuple[int, int]] = field(default_factory=list)  # (on the GPU, total) per model loaded
                                                # (main, then draft), from llama-server's load log

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None


async def _run(*cmd: str, timeout: float = 5.0) -> str | None:
    try:
        p = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE,
                                                 stderr=asyncio.subprocess.DEVNULL)
        out, _ = await asyncio.wait_for(p.communicate(), timeout)
        return out.decode() if p.returncode == 0 else None
    except (OSError, asyncio.TimeoutError):
        return None


async def gpu_free_mb() -> int | None:
    out = await _run("nvidia-smi", "--id=0", "--query-gpu=memory.free", "--format=csv,noheader,nounits")
    try:
        return int(out.strip().splitlines()[0]) if out else None
    except (ValueError, IndexError):
        return None


async def gpu_mem_by_pid() -> dict[int, int]:
    out = await _run("nvidia-smi", "--id=0", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits")
    res: dict[int, int] = {}
    for line in (out or "").splitlines():
        try:
            pid, mb = line.split(",")
            res[int(pid)] = int(mb)
        except ValueError:
            continue
    return res


class Manager:
    def __init__(self, cfg: Config, *, free_mb=gpu_free_mb, clock=quiet.local_minute):
        self.cfg = cfg
        self.runners: dict[str, Runner] = {}
        self.lock = asyncio.Lock()
        self.free_mb = free_mb
        self._session: aiohttp.ClientSession | None = None
        # llama-server's ports take no key by default and answer any web page (CORS *); each gateway
        # start draws a random key, hands it over in the environment (argv is world-readable in ps)
        # and sends it with every backend request, so only the gateway can use them.
        self.api_key = secrets.token_urlsafe(32)
        self.gpu = GpuLock(cfg.gpu_lock) if cfg.gpu_lock else None
        self._gpu_pending = 0                       # requests between "needs the lock" and "model loaded"
        self._yielded = asyncio.Event()             # set while not giving the GPU away
        self._yielded.set()
        self._wait_warned = False
        self.clock = clock                          # local minute of the day (tests replace it)
        self.quiet = False                          # inside quiet hours: keep the GPU lock, give it to nobody
        self._quiet_acquire: asyncio.Task | None = None
        self._reaper: asyncio.Task | None = None
        self.ports = {m: cfg.port_base + i for i, m in enumerate(sorted(cfg.models))}

    @property
    def session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=10),
                                                  headers={"Authorization": f"Bearer {self.api_key}"})
        return self._session

    async def start(self):
        self._reaper = asyncio.create_task(self._reap_loop())

    async def close(self):
        if self._reaper:
            self._reaper.cancel()
        if self._quiet_acquire:
            self._quiet_acquire.cancel()
        for r in list(self.runners.values()):
            await self._stop(r, "gateway shutting down")
        if self.gpu is not None:
            self.gpu.release("gateway shutting down")
        if self._session:
            await self._session.close()

    # ------------------------------------------------------------ the request path
    @contextlib.asynccontextmanager
    async def use(self, m: ModelConfig, keep_alive: float | None | str = "default"):
        """Context: the model is loaded and counted busy; on exit its keep_alive starts."""
        r = await self.ensure(m)
        r.in_flight += 1
        r.idle.clear()
        r.expires_at = None
        try:
            yield r
        finally:
            r.in_flight -= 1
            r.last_used = time.monotonic()
            self.set_keep_alive(r, keep_alive)
            if r.in_flight == 0:
                r.idle.set()

    def set_keep_alive(self, r: Runner, keep_alive):
        ka = self.cfg.default_keep_alive if keep_alive == "default" else keep_alive
        if ka is None:
            r.keep_forever, r.expires_at = True, None
        else:
            r.keep_forever = False
            r.expires_at = time.monotonic() + ka

    def needs_lock(self, m: ModelConfig) -> bool:
        return self.gpu is not None and m.gpu_lock

    async def ensure(self, m: ModelConfig) -> Runner:
        if not self.needs_lock(m):
            return await self._ensure(m)
        self._gpu_pending += 1
        try:
            while True:
                await self._yielded.wait()          # giving the GPU to a waiting job: queue behind it
                await self.gpu.acquire()
                if self._yielded.is_set() and self.gpu.held:
                    return await self._ensure(m)
        finally:
            self._gpu_pending -= 1

    async def _ensure(self, m: ModelConfig) -> Runner:
        r = self.runners.get(m.name)
        if r and r.ready and r.alive:
            return r
        async with self.lock:
            r = self.runners.get(m.name)
            if r and r.ready and r.alive:
                return r
            if r:                                   # died: clean up and load again
                await self._stop(r, "runner exited")
            free = await self._make_room(m)
            return await self._load(m, cpu_only=free is not None and free < self.cfg.fit_target_mb + MIN_GPU_MB)

    async def unload(self, m: ModelConfig):
        """keep_alive 0 with an empty prompt: unload now, once idle."""
        r = self.runners.get(m.name)
        if r:
            if r.in_flight:
                r.expires_at = time.monotonic()
            else:
                async with self.lock:
                    await self._stop(r, "unload requested")

    # ------------------------------------------------------------ loading
    async def _make_room(self, m: ModelConfig) -> int | None:
        """Free VRAM for m by unloading our idle models. Returns None when m fits, else the free MiB
        left (memory held by other processes)."""
        need = m.vram_mb
        if not need:
            return None
        while True:
            free = await self.free_mb()
            if free is None or free >= need + VRAM_MARGIN_MB:
                return None
            others = [r for r in self.runners.values() if r.cfg.name != m.name]
            idle = sorted((r for r in others if r.in_flight == 0), key=lambda r: r.last_used)
            if idle:
                await self._stop(idle[0], f"making room for {m.name} ({free} MiB free, need {need})")
                await asyncio.sleep(0.5)            # the driver frees the memory just after exit
                continue
            busy = [r for r in others if r.in_flight]
            if busy:
                log.info("waiting for %s to finish before loading %s", ", ".join(r.cfg.name for r in busy), m.name)
                await asyncio.wait([asyncio.create_task(r.idle.wait()) for r in busy],
                                   return_when=asyncio.FIRST_COMPLETED)
                continue
            if free < self.cfg.fit_target_mb + MIN_GPU_MB:
                # the compute buffers alone would not fit: llama-server would exit (cudaMalloc out of
                # memory), where Ollama ran the model on the CPU
                log.info("loading %s on the CPU only: %d MiB free (need %d), held by other processes",
                         m.name, free, need)
            else:
                log.info("loading %s with %d MiB free (need %d): memory held by other processes, "
                         "llama-server fits what it can on the GPU", m.name, free, need)
            return free

    def command(self, m: ModelConfig, port: int, cpu_only: bool = False) -> list[str]:
        cmd = [self.cfg.llama_server, "--host", "127.0.0.1", "--port", str(port), "-m", str(m.gguf),
               "--alias", m.name, "--no-webui", "--metrics",
               # -lv 4: llama.cpp's own load log (the GPU/CPU layer split) and draft acceptance per request
               "-lv", "4", "-fitt", str(self.cfg.fit_target_mb)]
        if m.mmproj:
            cmd += ["--mmproj", str(m.mmproj)]
        if m.draft:
            cmd += ["--spec-draft-model", str(m.draft)]
        cmd += m.args
        if cpu_only:                                # last, so it wins over a device in m.args
            cmd += ["-dev", "none"] + (["-devd", "none"] if m.draft else [])
        return cmd

    async def _load(self, m: ModelConfig, cpu_only: bool = False) -> Runner:
        port = self.ports[m.name]
        r = Runner(cfg=m, port=port, cpu_only=cpu_only)
        cmd = self.command(m, port, cpu_only)
        env = dict(os.environ, LLAMA_API_KEY=self.api_key)
        if cpu_only:
            env["CUDA_VISIBLE_DEVICES"] = ""        # no CUDA context either (about 150 MiB of VRAM)
        log.info("loading %s: %s", m.name, " ".join(cmd))
        t0 = time.monotonic()
        r.proc = await asyncio.create_subprocess_exec(
            *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            start_new_session=True, env=env)
        r.log_task = asyncio.create_task(self._pipe_log(r))
        self.runners[m.name] = r
        deadline = t0 + self.cfg.load_timeout
        while True:
            if not r.alive:
                await self._stop(r, "exited while loading")
                raise LoadError(f"llama-server for {m.name} exited while loading (code {r.proc.returncode})")
            try:
                async with self.session.get(f"{r.base}/health", timeout=aiohttp.ClientTimeout(total=2)) as resp:
                    if resp.status == 200:
                        break
            except (aiohttp.ClientError, asyncio.TimeoutError):
                pass
            if time.monotonic() > deadline:
                await self._stop(r, "load timeout")
                raise LoadError(f"{m.name} did not become ready within {self.cfg.load_timeout:.0f} s")
            await asyncio.sleep(0.25)
        r.ready = True
        r.loaded_at = time.monotonic()
        r.load_seconds = r.loaded_at - t0
        r.idle.set()
        self.set_keep_alive(r, "default")
        log.info("loaded %s in %.1f s (port %d, pid %d)", m.name, r.load_seconds, port, r.proc.pid)
        await self._check_fit(r)
        return r

    async def _check_fit(self, r: Runner):
        """Warn when llama-server's memory fit left layers in system RAM: everything still works, but
        slower (two of 48 layers on the CPU took gemma4 from 80 to 56 tok/s with MTP), and that should
        never be silent. llama-server reports the split itself ("offloaded 47/49 layers to GPU")."""
        if r.cpu_only:
            log.warning("%s runs on the CPU only (slower): another process held the GPU's memory at load; "
                        "it moves to the GPU when it is next loaded with room there", r.cfg.name)
            return
        split = ", ".join(f"{a} of {b}" for a, b in r.gpu_layers)
        if any(a < b for a, b in r.gpu_layers):
            log.warning("%s is only partly on the GPU (layers on the GPU: %s; the rest runs on the CPU from "
                        "system RAM). Free VRAM at load was too low, or -c/-np ask for too much.", r.cfg.name, split)
        elif r.gpu_layers and r.weights_mb.get("CPU", 0) > RAM_WEIGHTS_NOTE_MB:
            # every layer is "on the GPU", but the memory fit moved expert tensors of a mixture-of-experts
            # model to system RAM: expected for models larger than the card, and slower than all on the GPU
            log.info("%s: layers on the GPU (%s), %.1f GB of its weights in system RAM (MoE experts), %.1f GB on "
                     "the GPU", r.cfg.name, split, r.weights_mb["CPU"] / 1024, r.weights_mb.get("GPU", 0) / 1024)
        elif r.gpu_layers:
            log.info("%s is fully on the GPU (layers: %s)", r.cfg.name, split)

    async def _pipe_log(self, r: Runner):
        tag = r.cfg.name
        assert r.proc and r.proc.stdout
        async for line in r.proc.stdout:
            s = line.decode(errors="replace").rstrip()
            if mo := _OFFLOADED.search(s):
                r.gpu_layers.append((int(mo[1]), int(mo[2])))
            elif mo := _BUFFER.search(s):
                where = "CPU" if mo[1].startswith("CPU") else "GPU"
                r.weights_mb[where] = r.weights_mb.get(where, 0.0) + float(mo[2])
            if s and not _noise(s):
                logging.getLogger("llmgate.server." + tag).info("%s", s)

    async def _stop(self, r: Runner, why: str):
        if self.runners.get(r.cfg.name) is r:
            del self.runners[r.cfg.name]
        r.ready = False
        if r.alive:
            log.info("unloading %s: %s", r.cfg.name, why)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(r.proc.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(r.proc.wait(), 15)
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(r.proc.pid, signal.SIGKILL)
                await r.proc.wait()
        elif r.proc is not None:
            log.warning("%s runner gone (exit %s): %s", r.cfg.name, r.proc.returncode, why)
        if r.log_task:
            r.log_task.cancel()
        r.idle.set()

    # ------------------------------------------------------------ idle unload
    async def _reap_loop(self):
        while True:
            await asyncio.sleep(1.0)
            try:
                await self.reap()
            except Exception:                      # never let the reaper die
                log.exception("reaper")

    async def reap(self, now: float | None = None):
        now = time.monotonic() if now is None else now
        self._quiet_tick()
        if self.gpu is not None and self.gpu.held:
            await self._share_gpu(now)
        elif self.gpu is not None:
            await self._check_lock_wait(now)
        for r in list(self.runners.values()):
            if not r.ready:
                continue
            if not r.alive:
                async with self.lock:
                    await self._stop(r, "runner exited")
            elif r.in_flight == 0 and r.expires_at is not None and now >= r.expires_at:
                async with self.lock:
                    if r.in_flight == 0 and r.expires_at is not None and now >= r.expires_at:
                        await self._stop(r, "idle (keep_alive expired)")


    def quiet_active(self) -> bool:
        return quiet.active(self.cfg.quiet_hours, self.clock())

    def _quiet_tick(self):
        """Quiet hours open: take the GPU lock (behind whoever holds it) and keep it, so batch GPU jobs
        that flock it wait until the window closes; requests to the gateway keep working. Closed: the
        lock goes back to the normal rules (released when no loaded model needs it)."""
        if self.gpu is None or self.cfg.quiet_hours is None:
            return
        q = self.quiet_active()
        if q != self.quiet:
            self.quiet = q
            w = quiet.fmt(self.cfg.quiet_hours)
            if q:
                log.info("quiet hours (%s): holding %s so batch GPU jobs wait until %s", w, self.gpu.path, w[-5:])
                self._yielded.set()                 # a hand-off in progress ends: requests go on
            else:
                log.info("quiet hours (%s) over: the GPU lock follows the normal rules again", w)
        if q and not self.gpu.held and (self._quiet_acquire is None or self._quiet_acquire.done()):
            self._quiet_acquire = asyncio.create_task(self._quiet_take())

    async def _quiet_take(self):
        try:
            await self.gpu.acquire()
        except Exception:                          # noqa: BLE001 - tried again on the next tick
            log.exception("quiet hours: could not take %s", self.gpu.path)

    async def _check_lock_wait(self, now: float):
        """Warn once per wait when requests have waited LOCK_WAIT_WARN_S for a lock whose holder (and its
        children) use no GPU memory: most likely a job that calls this gateway while holding the lock,
        which waits for ever."""
        started = self.gpu.wait_started
        if started is None:
            self._wait_warned = False
            return
        if self._wait_warned or now - started < LOCK_WAIT_WARN_S:
            return
        holders, _ = self.gpu.others()
        mem = await gpu_mem_by_pid()
        if holders and not any(mem.get(p) for h in holders for p in tree(h)):
            log.warning("requests have waited %.0f min for %s, held by %s, which uses no GPU memory: a job "
                        "that calls this gateway while holding the lock would wait for ever",
                        (now - started) / 60, self.gpu.path, "; ".join(f"pid {p} ({_cmd(p)})" for p in holders))
        self._wait_warned = True

    async def _share_gpu(self, now: float):
        """Release the GPU lock when no loaded model needs it; give the GPU to a job waiting for the lock
        once the gateway has held it gpu_lock_min_hold (so two polite jobs do not hand it back and forth
        on every request): new requests queue, the models unload once their requests finish, then the
        gateway waits behind that job for the lock again."""
        _, waiters = self.gpu.others()
        if self.quiet:                              # kept all night, given to nobody but the owner
            owner = gpuq_owner_waiting(waiters) if waiters else None
            if owner is None:
                return
            if self._yielded.is_set():
                log.info("quiet hours: giving the GPU to the owner's job %s", owner)
        locked = [r for r in self.runners.values() if self.needs_lock(r.cfg)]
        if not locked and self._gpu_pending == 0 and not self.quiet:
            self.gpu.release("no loaded model needs the GPU")
            return
        if not waiters or now - (self.gpu.held_since or now) < self.cfg.gpu_lock_min_hold:
            return
        if self._yielded.is_set():
            log.info("giving the GPU to %s (waiting for %s): unloading %s once idle",
                     "; ".join(f"pid {p} ({_cmd(p)})" for p in waiters), self.gpu.path,
                     ", ".join(r.cfg.name for r in locked) or "nothing")
            self._yielded.clear()
        if any(r.in_flight or not r.ready for r in locked):
            return                                  # busy or still loading: next tick
        async with self.lock:
            for r in locked:
                await self._stop(r, "another GPU job is waiting for the GPU lock")
        self.gpu.release("another GPU job is waiting for it")
        for _ in range(20):                         # let the waiter take it before queueing again
            await asyncio.sleep(0.25)
            if self.gpu.others()[0]:
                break
        self._yielded.set()


def gpuq_socket() -> pathlib.Path:
    if p := os.environ.get("GPUQ_SOCKET"):
        return pathlib.Path(p)
    return pathlib.Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}") / "gpuq.sock"


def gpuq_owner_waiting(waiters: list[int]) -> str | None:
    """The owner's job, if the GPU queue (gpuq, github.com/LuxKaiwalker/gpuq) has let one in and it is
    among the lock's waiters: 'name (#id, pid N)', else None. No gpuq running: None."""
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(1.0)
            s.connect(str(gpuq_socket()))
            s.sendall(b'{"op": "status"}\n')
            buf = b""
            while not buf.endswith(b"\n"):
                chunk = s.recv(65536)
                if not chunk:
                    break
                buf += chunk
        st = json.loads(buf)
    except (OSError, ValueError):
        return None
    for h in st.get("holders", []):
        if h.get("class") == "owner" and isinstance(h.get("pid"), int) and tree(h["pid"]) & set(waiters):
            return f"{h.get('name')} (#{h.get('id')}, pid {h['pid']})"
    return None


_OFFLOADED = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")
_BUFFER = re.compile(r"(CPU_Mapped|CPU|CUDA\d+) model buffer size = +([\d.]+) MiB")
RAM_WEIGHTS_NOTE_MB = 2048      # token embeddings and the like stay in RAM anyway (gemma4:12b: about 1.1 GB)


def _noise(line: str) -> bool:
    """Per-request lines from llama-server that would flood the journal (the gateway logs requests itself)."""
    if "draft acceptance" in line:
        return False
    return any(s in line for s in ("log_server_r: request", "update_slots:", "slot update_slots",
                                   "slot launch_slot_", "slot print_timing", "slot release",
                                   "srv  params_from_", "get_availabl", "prompt eval time", "       eval time",
                                   "      total time", "slot get_availabl", "srv  log_server_r",
                                   # -lv 4: the GGUF metadata dump and per-request sampler/cache details
                                   "llama_model_loader: - kv", "sharing with layer", "print_info:",
                                   "slot init_sampler", "memory_seq_rm", "new prompt, n_ctx_slot",
                                   "srv  server_strea", "find_better", "- prompt with length",
                                   "graphs reused", "graph reallocs", "acc per pos")) or line.startswith(" ")
