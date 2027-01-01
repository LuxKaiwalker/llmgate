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
