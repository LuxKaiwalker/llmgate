"""The gateway as a participant in the machine's GPU lock (flock on a shared file)."""
import asyncio
import fcntl
import os
import subprocess
import sys
import time

import pytest
from aiohttp.test_utils import TestClient, TestServer

from llmgate.manager import Manager
from llmgate.server import Gateway
from test_gateway import make_cfg

CHAT = {"model": "gemma4:12b", "stream": False, "messages": [{"role": "user", "content": "hi"}]}


def locked_by_someone(path) -> bool:
    fd = os.open(path, os.O_RDWR | os.O_CREAT)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(fd)


@pytest.fixture
async def lgw(tmp_path):
    cfg = make_cfg(tmp_path, port_base=19600)
    cfg.gpu_lock, cfg.gpu_lock_min_hold = tmp_path / "gpu.lock", 0.0
    cfg.models["nomic-embed-text:latest"].gpu_lock = False

    async def free_mb():
        return 11000
    g = Gateway(cfg, Manager(cfg, free_mb=free_mb))
    client = TestClient(TestServer(g.app()))
    await client.start_server()
    yield g, client, cfg.gpu_lock
    await client.close()


async def wait_for(cond, timeout=10.0):
    t = time.monotonic()
    while not cond():
        assert time.monotonic() - t < timeout
        await asyncio.sleep(0.05)


async def test_held_while_loaded_released_after(lgw):
    g, c, lock = lgw
    assert (await c.post("/api/chat", json=CHAT)).status == 200
    assert g.mgr.gpu.held and locked_by_someone(lock)
    st = await (await c.get("/gateway/status")).json()
    assert st["gpu_lock"]["held"] is True
    await c.post("/api/chat", json={"model": "gemma4:12b", "messages": [], "keep_alive": 0})   # unload
    await wait_for(lambda: not g.mgr.gpu.held)
    assert not locked_by_someone(lock)


async def test_small_model_skips_the_lock(lgw):
    g, c, lock = lgw
    fd = os.open(lock, os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX)                     # a TTS job holds the GPU
    try:
        r = await c.post("/api/embed", json={"model": "nomic-embed-text", "input": ["x"]})
        assert r.status == 200 and not g.mgr.gpu.held
    finally:
        os.close(fd)


async def test_requests_queue_behind_a_holder(lgw):
    g, c, lock = lgw
    fd = os.open(lock, os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX)
    task = asyncio.create_task(c.post("/api/chat", json=CHAT))
    await asyncio.sleep(1.0)
    assert not task.done() and "gemma4:12b" not in g.mgr.runners
    os.close(fd)                                       # the job finishes
    r = await asyncio.wait_for(task, 20)
    assert r.status == 200 and g.mgr.gpu.held


async def test_gives_the_gpu_to_a_waiting_job(lgw, tmp_path):
    g, c, lock = lgw
    assert (await c.post("/api/chat", json=CHAT)).status == 200
    done = tmp_path / "job-ran"
    job = subprocess.Popen([sys.executable, "-c", f"""
import fcntl, os, time
fd = os.open({str(lock)!r}, os.O_RDWR)
fcntl.flock(fd, fcntl.LOCK_EX)
open({str(done)!r}, "w").write("ok")
time.sleep(1.5)
"""])
    try:
        await wait_for(lambda: done.exists(), 15)      # the gateway unloaded gemma4 and let it in
        assert "gemma4:12b" not in g.mgr.runners and not g.mgr.gpu.held
        t = time.monotonic()
        r = await c.post("/api/chat", json=CHAT)       # queues until the job is done, then reloads
        assert r.status == 200 and time.monotonic() - t > 0.5 and g.mgr.gpu.held
    finally:
        job.wait(10)


async def test_warns_when_the_lock_holder_uses_no_gpu(lgw, caplog, monkeypatch):
    import llmgate.manager as mgr
    g, c, lock = lgw
    monkeypatch.setattr(mgr, "LOCK_WAIT_WARN_S", 0.5)

    async def no_gpu():
        return {}
    monkeypatch.setattr(mgr, "gpu_mem_by_pid", no_gpu)
    holder = subprocess.Popen([sys.executable, "-c", f"""
import fcntl, os, time
fd = os.open({str(lock)!r}, os.O_RDWR | os.O_CREAT)
fcntl.flock(fd, fcntl.LOCK_EX)
time.sleep(4)
"""])
    try:
        await wait_for(lambda: g.mgr.gpu.others()[0], 5)
        task = asyncio.create_task(c.post("/api/chat", json=CHAT))
        await wait_for(lambda: "uses no GPU memory" in caplog.text, 8)
        assert (await asyncio.wait_for(task, 20)).status == 200   # still served once the holder is done
    finally:
        holder.wait(10)


# ------------------------------------------------------------ quiet hours
from llmgate import quiet  # noqa: E402


def test_quiet_window_parsing():
    w = quiet.parse("22:00-07:00")
    assert w == (1320, 420) and quiet.fmt(w) == "22:00-07:00"
    assert quiet.active(w, 23 * 60) and quiet.active(w, 3 * 60) and quiet.active(w, 22 * 60)
    assert not quiet.active(w, 7 * 60) and not quiet.active(w, 12 * 60)
    assert quiet.active((60, 120), 90) and not quiet.active((60, 120), 130)
    assert quiet.seconds_left(w, 6 * 60 + 59) == 61
    assert quiet.parse("") is None and quiet.parse(None) is None
    with pytest.raises(ValueError):
        quiet.parse("22-7")


@pytest.fixture
async def qgw(tmp_path):
    cfg = make_cfg(tmp_path, port_base=19640)
    cfg.gpu_lock, cfg.gpu_lock_min_hold = tmp_path / "gpu.lock", 0.0
    cfg.quiet_hours = (1320, 420)
    cfg.models["nomic-embed-text:latest"].gpu_lock = False
    clock = {"m": 12 * 60.0}

    async def free_mb():
        return 11000
    g = Gateway(cfg, Manager(cfg, free_mb=free_mb, clock=lambda: clock["m"]))
    client = TestClient(TestServer(g.app()))
    await client.start_server()
    yield g, client, cfg.gpu_lock, clock
    await client.close()


async def test_quiet_hours_keep_the_lock_from_batch_jobs(qgw):
    g, c, lock, clock = qgw
    await asyncio.sleep(1.5)
    assert not g.mgr.gpu.held                           # daytime: nothing loaded, lock free
    clock["m"] = 23 * 60.0
    await wait_for(lambda: g.mgr.gpu.held)              # the window opens: the gateway takes the lock
    job = subprocess.Popen(["flock", str(lock), "-c", "true"])   # a batch GPU job waits for it
    try:
        await asyncio.sleep(2.5)
        assert job.poll() is None                        # ... and keeps waiting
        assert (await c.post("/api/chat", json=CHAT)).status == 200     # requests are still served
        await asyncio.sleep(1.5)
        assert job.poll() is None and g.mgr.gpu.held    # not given away between requests either
        st = await (await c.get("/gateway/status")).json()
        assert st["quiet_hours"] == {"window": "22:00-07:00", "active": True, "holding_lock": True}
        clock["m"] = 7 * 60 + 1.0                        # morning: the waiting job gets the GPU
        await asyncio.get_running_loop().run_in_executor(None, job.wait, 15)
        assert job.returncode == 0 and "gemma4:12b" not in g.mgr.runners
    finally:
        job.kill()


async def test_quiet_hours_refuse_batch_requests(qgw):
    g, c, lock, clock = qgw
    batch = {quiet.BATCH_HEADER: "batch"}
    clock["m"] = 6 * 60 + 30.0
    r = await c.post("/api/chat", json=CHAT, headers=batch)
    assert r.status == 503 and r.headers["Retry-After"] == str(30 * 60 + 1)
    assert "quiet hours" in (await r.json())["error"]
    r = await c.post("/v1/chat/completions", json={"model": "gemma4:12b", "messages": []}, headers=batch)
    assert r.status == 503
    assert (await c.post("/api/embed", json={"model": "nomic-embed-text", "input": "x"})).status == 200
    clock["m"] = 8 * 60.0
    assert (await c.post("/api/chat", json=CHAT, headers=batch)).status == 200


async def test_quiet_hours_give_way_to_the_owners_gpuq_job(qgw, tmp_path, monkeypatch):
    """At night the gateway keeps the lock from everyone, except a job the GPU queue (gpuq) has let in
    as the owner's: that one gets it, and the gateway takes it back afterwards."""
    import json as _json
    import socket as _socket
    import threading
    g, c, lock, clock = qgw
    sock_path = tmp_path / "gpuq.sock"
    monkeypatch.setenv("GPUQ_SOCKET", str(sock_path))
    holders: list[dict] = []
    srv = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen()

    def serve():
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            with conn:
                conn.recv(1024)
                conn.sendall((_json.dumps({"holders": holders}) + "\n").encode())
    threading.Thread(target=serve, daemon=True).start()
    try:
        clock["m"] = 23 * 60.0
        await wait_for(lambda: g.mgr.gpu.held)
        batch = subprocess.Popen(["flock", str(lock), "-c", "true"])
        await asyncio.sleep(2.0)
        assert batch.poll() is None                    # an ordinary job still waits
        batch.kill()
        batch.wait()
        owner = subprocess.Popen(["flock", str(lock), "-c", "sleep 1"])
        holders.append({"id": 7, "name": "mine", "class": "owner", "pid": owner.pid})
        await asyncio.get_running_loop().run_in_executor(None, owner.wait, 15)
        assert owner.returncode == 0                   # the owner's job got the GPU at night
        await wait_for(lambda: g.mgr.gpu.held)         # and the gateway holds it again afterwards
    finally:
        srv.close()
