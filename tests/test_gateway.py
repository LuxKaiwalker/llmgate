import asyncio
import json
import logging
import pathlib
import sys
import time

import pytest
from aiohttp.test_utils import TestClient, TestServer

from llmgate import config as cfgmod
from llmgate.manager import Manager
from llmgate.server import Gateway

FAKE = pathlib.Path(__file__).with_name("fake_llama_server.py")


def make_cfg(tmp_path, free=None, port_base=19500):
    for n in ("a.gguf", "b.gguf", "e.gguf", "mm.gguf"):
        (tmp_path / n).write_bytes(b"x" * 10)
    (tmp_path / "fake.sh").write_text(f"#!/bin/sh\nexec {sys.executable} {FAKE} \"$@\"\n")
    (tmp_path / "fake.sh").chmod(0o755)
    (tmp_path / "gw.toml").write_text(f"""
[gateway]
llama_server = "{tmp_path / 'fake.sh'}"
models_dir = "{tmp_path}"
port_base = {port_base}
keep_alive = "5m"

[models."gemma4:12b"]
gguf = "a.gguf"
mmproj = "mm.gguf"
vram_mb = 8000
think_default = false
capabilities = ["completion", "vision"]
defaults = {{ temperature = 1.0, top_k = 64, top_p = 0.95 }}
details = {{ family = "gemma4", parameter_size = "11.9B", quantization_level = "Q4_K_M" }}

[models."qwen2.5:7b-instruct"]
gguf = "b.gguf"
vram_mb = 5000
system = "You are Qwen."

[models."nomic-embed-text"]
gguf = "e.gguf"
kind = "embed"
vram_mb = 400
""")
    return cfgmod.load(tmp_path / "gw.toml")


@pytest.fixture
async def gw(tmp_path):
    free = {"mb": 11000}
    cfg = make_cfg(tmp_path)

    async def free_mb():
        return free["mb"]
    g = Gateway(cfg, Manager(cfg, free_mb=free_mb))
    client = TestClient(TestServer(g.app()))
    await client.start_server()
    g.free = free
    yield g, client
    await client.close()


def inner(resp_json, key="message"):
    """The fake server echoes the body it got as the answer's content."""
    c = resp_json[key]["content"] if key == "message" else resp_json[key]
    return json.loads(c)


async def test_tags_names_have_tags(gw):
    g, c = gw
    r = await c.get("/api/tags")
    names = {m["name"] for m in (await r.json())["models"]}
    assert names == {"gemma4:12b", "qwen2.5:7b-instruct", "nomic-embed-text:latest"}


async def test_chat_translation_schema_think_options(gw):
    g, c = gw
    schema = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
    r = await c.post("/api/chat", json={"model": "gemma4:12b", "stream": False, "think": False, "format": schema,
                                         "options": {"num_ctx": 4096, "temperature": 0.3, "num_predict": 50},
                                         "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]})
    assert r.status == 200
    j = await r.json()
    b = inner(j)
    # a schema without thinking: template-rendered prompt + /completion json_schema (bare JSON, as Ollama)
    assert b["json_schema"] == schema and "response_format" not in b and "max_tokens" not in b
    tpl = json.loads(b["prompt"].removeprefix("TEMPLATE"))
    assert tpl["chat_template_kwargs"] == {"enable_thinking": False} and tpl["messages"][0]["content"] == "S"
    assert b["temperature"] == 0.3 and b["top_k"] == 64 and b["top_p"] == 0.95   # request > model > Ollama
    assert b["repeat_penalty"] == 1.0 and b["min_p"] == 0.0 and b["n_keep"] == 4   # Ollama 0.40.3's defaults
    assert b["n_predict"] == 50 and "num_ctx" not in b
    assert j["done"] is True and j["done_reason"] == "stop"
    assert j["prompt_eval_count"] == 7 and j["eval_count"] == 3
    assert "thinking" not in j["message"]                                           # think false: none


async def test_schema_with_thinking_stays_on_chat(gw):
    g, c = gw
    schema = {"type": "object"}
    r = await c.post("/api/chat", json={"model": "gemma4:12b", "stream": False, "think": True, "format": schema,
                                         "messages": [{"role": "user", "content": "U"}]})
    b = inner(await r.json())
    assert b["response_format"] == {"type": "json_schema", "json_schema": {"name": "response", "schema": schema}}
    assert b["chat_template_kwargs"] == {"enable_thinking": True}


async def test_a_model_that_always_thinks_keeps_formatted_answers_on_chat(gw):
    """gpt-oss reasons before every answer: a grammar from the first token cut that off, so its formatted
    answers stay on /v1/chat/completions, and think false asks for low effort."""
    g, c = gw
    m = g.cfg.resolve("qwen2.5:7b-instruct")
    m.always_thinks = True
    try:
        schema = {"type": "object"}
        r = await c.post("/api/chat", json={"model": "qwen2.5:7b-instruct", "stream": False, "think": False,
                                             "format": schema, "messages": [{"role": "user", "content": "U"}]})
        b = inner(await r.json())
        assert b["response_format"] == {"type": "json_schema", "json_schema": {"name": "response", "schema": schema}}
        assert b["chat_template_kwargs"] == {"reasoning_effort": "low"}
        r = await c.post("/api/chat", json={"model": "qwen2.5:7b-instruct", "stream": False, "think": "high",
                                             "messages": [{"role": "user", "content": "U"}]})
        assert inner(await r.json())["chat_template_kwargs"] == {"reasoning_effort": "high"}
    finally:
        m.always_thinks = False


async def test_strict_streams_and_json_format(gw):
    g, c = gw
    r = await c.post("/api/generate", json={"model": "gemma4:12b", "format": "json", "think": False, "prompt": "P"})
    lines = [json.loads(x) for x in (await r.text()).splitlines()]
    assert [x["done"] for x in lines] == [False, False, True] and lines[-1]["done_reason"] == "length"
    b = json.loads("".join(x["response"] for x in lines))
    assert b["json_schema"] == {"type": "object"} and b["stream"] is True
    assert lines[-1]["eval_count"] == 3


async def test_chat_streams_by_default(gw):
    g, c = gw
    r = await c.post("/api/chat", json={"model": "gemma4:12b", "messages": [{"role": "user", "content": "hi"}]})
    lines = [json.loads(l) for l in (await r.text()).splitlines()]
    assert all(not l["done"] for l in lines[:-1]) and lines[-1]["done"] is True
    assert lines[-1]["done_reason"] == "length" and lines[-1]["eval_count"] == 3
    body = json.loads("".join(l["message"]["content"] for l in lines))
    assert body["stream"] is True


async def test_generate_uses_system_and_images(gw):
    g, c = gw
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    r = await c.post("/api/generate", json={"model": "gemma4:12b", "system": "SYS", "prompt": "P", "stream": False,
                                             "format": "json", "images": [png], "options": {"seed": 0, "temperature": 0}})
    j = await r.json()
    b = inner(j, "response")
    assert b["messages"][0] == {"role": "system", "content": "SYS"}
    parts = b["messages"][1]["content"]
    assert parts[0]["image_url"]["url"].startswith("data:image/png;base64,") and parts[1] == {"type": "text", "text": "P"}
    assert b["response_format"] == {"type": "json_object"} and b["seed"] == 0 and b["temperature"] == 0


async def test_model_system_prompt_default(gw):
    g, c = gw
    r = await c.post("/api/chat", json={"model": "qwen2.5:7b-instruct", "stream": False,
                                         "messages": [{"role": "user", "content": "x"}]})
    assert inner(await r.json())["messages"][0] == {"role": "system", "content": "You are Qwen."}


async def test_embed_normalised_and_latest_alias(gw):
    g, c = gw
    r = await c.post("/api/embed", json={"model": "nomic-embed-text", "input": ["ab", "abcd"]})
    j = await r.json()
    assert len(j["embeddings"]) == 2
    for v in j["embeddings"]:
        assert abs(sum(x * x for x in v) - 1) < 1e-9
    r = await c.post("/api/embeddings", json={"model": "nomic-embed-text:latest", "prompt": "ab"})
    assert (await r.json())["embedding"] == [3.0, 4.0, 2.0]                         # legacy: raw


async def test_unknown_model_404(gw):
    g, c = gw
    r = await c.post("/api/chat", json={"model": "nope", "messages": [{"role": "user", "content": "x"}]})
    assert r.status == 404 and "not found" in (await r.json())["error"]


async def test_keep_alive_and_unload(gw):
    g, c = gw
    await c.post("/api/generate", json={"model": "gemma4:12b", "prompt": "x", "stream": False, "keep_alive": "2s"})
    r = g.mgr.runners["gemma4:12b"]
    assert r.ready and 1 < r.expires_at - time.monotonic() <= 2
    ps = (await (await c.get("/api/ps")).json())["models"]
    assert [m["name"] for m in ps] == ["gemma4:12b"]
    await g.mgr.reap(now=time.monotonic() + 3)
    assert "gemma4:12b" not in g.mgr.runners
    # empty prompt loads; keep_alive 0 unloads
    j = await (await c.post("/api/generate", json={"model": "gemma4:12b"})).json()
    assert j["done_reason"] == "load" and "gemma4:12b" in g.mgr.runners
    j = await (await c.post("/api/generate", json={"model": "gemma4:12b", "keep_alive": 0})).json()
    assert j["done_reason"] == "unload" and "gemma4:12b" not in g.mgr.runners


async def test_negative_keep_alive_keeps_forever(gw):
    g, c = gw
    await c.post("/api/generate", json={"model": "gemma4:12b", "prompt": "x", "stream": False, "keep_alive": -1})
    await g.mgr.reap(now=time.monotonic() + 10**6)
    assert "gemma4:12b" in g.mgr.runners


async def test_swap_evicts_idle_model_when_vram_short(gw):
    g, c = gw
    await c.post("/api/generate", json={"model": "gemma4:12b", "prompt": "x", "stream": False})
    g.free["mb"] = 3000                      # gemma holds the card
    orig = g.mgr._stop

    async def stop(r, why):
        await orig(r, why)
        g.free["mb"] = 11000
    g.mgr._stop = stop
    await c.post("/api/generate", json={"model": "qwen2.5:7b-instruct", "prompt": "x", "stream": False})
    assert set(g.mgr.runners) == {"qwen2.5:7b-instruct:latest"} or set(g.mgr.runners) == {"qwen2.5:7b-instruct"}


async def test_nearly_full_gpu_runs_the_model_on_the_cpu(gw, caplog):
    """Another process holds almost all VRAM: llama-server would exit on cudaMalloc, so the model
    runs on the CPU (as Ollama did), and with enough room it goes on the GPU again."""
    g, c = gw
    caplog.set_level(logging.INFO, logger="llmgate.manager")
    g.free["mb"] = 250
    r = await c.post("/api/embed", json={"model": "nomic-embed-text", "input": "x"})
    assert r.status == 200
    loads = [x.getMessage() for x in caplog.records if x.getMessage().startswith("loading nomic-embed-text")]
    assert any("on the CPU only" in x for x in loads) and loads[-1].endswith("-dev none")
    st = await (await c.get("/gateway/status")).json()
    assert [r["cpu_only"] for r in st["runners"]] == [True]
    await c.post("/api/embed", json={"model": "nomic-embed-text", "input": "x", "keep_alive": 0})
    await g.mgr.unload(g.cfg.resolve("nomic-embed-text"))
    caplog.clear()
    g.free["mb"] = 11000
    assert (await c.post("/api/embed", json={"model": "nomic-embed-text", "input": "x"})).status == 200
    assert not any("-dev none" in x.getMessage() for x in caplog.records)


async def test_busy_model_is_not_evicted(gw):
    g, c = gw
    m = g.cfg.resolve("gemma4:12b")
    g.free["mb"] = 3000
    async with g.mgr.use(m):
        task = asyncio.create_task(c.post("/api/generate", json={"model": "qwen2.5:7b-instruct", "prompt": "x",
                                                                 "stream": False}))
        await asyncio.sleep(1.0)
        assert not task.done() and g.mgr.runners["gemma4:12b"].alive    # waits for the busy model
        orig = g.mgr._stop

        async def stop(r, why):
            await orig(r, why)
            g.free["mb"] = 11000
        g.mgr._stop = stop
    r = await asyncio.wait_for(task, 10)
    assert r.status == 200 and "gemma4:12b" not in g.mgr.runners


async def test_v1_passthrough_applies_model_defaults(gw):
    g, c = gw
    r = await c.post("/v1/chat/completions", json={"model": "gemma4:12b", "messages": [{"role": "user", "content": "x"}]})
    b = json.loads((await r.json())["choices"][0]["message"]["content"])
    assert b["top_k"] == 64 and b["temperature"] == 1.0 and b["chat_template_kwargs"] == {"enable_thinking": False}
    models = (await (await c.get("/v1/models")).json())["data"]
    assert {m["id"] for m in models} >= {"gemma4:12b"}


async def test_raw_generate_uses_completion(gw):
    g, c = gw
    r = await c.post("/api/generate", json={"model": "gemma4:12b", "prompt": "<raw>", "raw": True, "stream": False,
                                             "options": {"num_predict": 9}})
    b = json.loads((await r.json())["response"])
    assert b["prompt"] == "<raw>" and b["n_predict"] == 9 and "max_tokens" not in b


def test_parse_duration():
    p = cfgmod.parse_duration
    assert p("5m") == 300 and p(30) == 30 and p("1h") == 3600 and p("0") == 0 and p("-1") is None and p(-1) is None


async def test_backend_port_needs_the_gateways_key(gw):
    import aiohttp
    g, c = gw
    assert (await c.post("/api/chat", json={"model": "gemma4:12b", "stream": False,
                                            "messages": [{"role": "user", "content": "hi"}]})).status == 200
    r = g.mgr.runners["gemma4:12b"]
    async with aiohttp.ClientSession() as s:               # another local process, no key
        async with s.post(f"{r.base}/v1/chat/completions", json={"messages": []}) as resp:
            assert resp.status == 401
        async with s.get(f"{r.base}/health") as resp:
            assert resp.status == 200
    assert str(g.mgr.api_key) not in " ".join(g.mgr.command(g.cfg.models["gemma4:12b"], r.port))


async def test_origins_like_ollama(gw):
    g, c = gw
    assert (await c.get("/api/tags")).status == 200                                   # no Origin: curl, Python
    ok = await c.get("/api/tags", headers={"Origin": "http://localhost:5173"})
    assert ok.status == 200 and ok.headers["Access-Control-Allow-Origin"] == "http://localhost:5173"
    assert (await c.get("/api/tags", headers={"Origin": "https://evil.example"})).status == 403
    assert (await c.get("/api/tags", headers={"Origin": "http://localhost.evil.example"})).status == 403
    assert (await c.get("/api/tags", headers={"Origin": "null"})).status == 403
    pre = await c.options("/api/chat", headers={"Origin": "http://127.0.0.1:3000", "Access-Control-Request-Method": "POST",
                                                "Access-Control-Request-Headers": "content-type"})
    assert pre.status == 204 and pre.headers["Access-Control-Allow-Headers"] == "content-type"
    assert (await c.options("/api/chat", headers={"Origin": "https://evil.example",
                                                  "Access-Control-Request-Method": "POST"})).status == 403
    # streamed answers carry the header too (sent before the body)
    s = await c.post("/api/chat", json={"model": "gemma4:12b", "messages": [{"role": "user", "content": "hi"}]},
                     headers={"Origin": "http://localhost"})
    assert s.status == 200 and s.headers["Access-Control-Allow-Origin"] == "http://localhost"


async def test_dns_rebinding_host_refused(gw):
    g, c = gw
    assert (await c.get("/api/tags", headers={"Host": "attacker.example:11434"})).status == 403
    for h in ("localhost:11434", "127.0.0.1:11434", "[::1]:11434", "host.docker.internal:11434", "box.local"):
        assert (await c.get("/api/tags", headers={"Host": h})).status == 200, h


def test_origin_patterns():
    from llmgate.origins import allowed_origins, origin_ok
    pats = allowed_origins(["https://app.example.org"])
    assert origin_ok("https://app.example.org", pats) and origin_ok("app://obsidian.md", pats)
    assert origin_ok("http://0.0.0.0:8080", pats) and not origin_ok("https://app.example.org.evil", pats)
