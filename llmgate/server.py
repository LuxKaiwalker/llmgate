"""The HTTP side: Ollama's API (and /v1) on 127.0.0.1:11434, forwarded to llama-server processes."""
from __future__ import annotations

import asyncio
import json
import logging
import time

import aiohttp
from aiohttp import web

from . import quiet
from . import ollama as ol
from . import origins
from .config import Config, ModelConfig, parse_duration
from .manager import LoadError, Manager, gpu_mem_by_pid

log = logging.getLogger("llmgate")
OLLAMA_VERSION = "0.40.3"     # what clients see from /api/version: the version this gateway replaces


def err(status: int, msg: str) -> web.Response:
    return web.json_response({"error": msg}, status=status)


class Gateway:
    def __init__(self, cfg: Config, manager: Manager | None = None):
        self.cfg = cfg
        self.mgr = manager or Manager(cfg)
        self.started = time.time()

    # ------------------------------------------------------------ helpers
    async def _json(self, request: web.Request) -> dict:
        try:
            body = await request.json(loads=json.loads)
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise web.HTTPBadRequest(text=json.dumps({"error": "invalid JSON body"}), content_type="application/json")
        if not isinstance(body, dict):
            raise web.HTTPBadRequest(text=json.dumps({"error": "body must be a JSON object"}),
                                     content_type="application/json")
        return body

    def _model(self, name, kind: str | None = None) -> ModelConfig:
        m = self.cfg.resolve(name)
        if m is None:
            raise web.HTTPNotFound(text=json.dumps({"error": f"model '{name}' not found"}),
                                   content_type="application/json")
        if kind == "embed" and m.kind != "embed":
            raise web.HTTPBadRequest(text=json.dumps({"error": f"\"{m.name}\" does not support embeddings"}),
                                     content_type="application/json")
        if kind == "chat" and m.kind == "embed":
            raise web.HTTPBadRequest(text=json.dumps({"error": f"\"{m.name}\" does not support chat"}),
                                     content_type="application/json")
        return m

    @staticmethod
    def _keep_alive(req: dict):
        if "keep_alive" not in req or req["keep_alive"] in (None, ""):
            return "default"
        try:
            return parse_duration(req["keep_alive"])
        except ValueError as e:
            raise web.HTTPBadRequest(text=json.dumps({"error": str(e)}), content_type="application/json")

    def _log(self, endpoint: str, model: str, t0: float, st: dict | None = None, status: int = 200, note: str = ""):
        if not self.cfg.log_requests:
            return
        st = st or {}
        log.info("%s %s %d %.2fs prompt=%s out=%s%s", endpoint, model, status, time.monotonic() - t0,
                 st.get("prompt_eval_count", "-"), st.get("eval_count", "-"), f" {note}" if note else "")

    async def _post(self, runner, path: str, body: dict) -> dict:
        async with self.mgr.session.post(runner.base + path, json=body) as r:
            text = await r.text()
            if r.status != 200:
                raise web.HTTPBadGateway(text=json.dumps({"error": _upstream_error(text, r.status)}),
                                         content_type="application/json")
            return json.loads(text)

    async def _load_only(self, m: ModelConfig, req: dict, endpoint: str, t0: float, key: str) -> web.Response:
        """Empty prompt / no messages: Ollama loads (or, with keep_alive 0, unloads) the model."""
        ka = self._keep_alive(req)
        if ka == 0:
            await self.mgr.unload(m)
            reason = "unload"
        else:
            try:
                async with self.mgr.use(m, ka):
                    pass
            except LoadError as e:
                return err(500, str(e))
            reason = "load"
        self._log(endpoint, m.name, t0, note=reason)
        if key == "embeddings":
            return web.json_response({"model": m.name, "embeddings": []})
        body = {"model": m.name, "created_at": ol.now_iso(), "done": True, "done_reason": reason}
        body.update({"message": {"role": "assistant", "content": ""}} if key == "message" else {"response": ""})
        return web.json_response(body)

    # ------------------------------------------------------------ /api/chat, /api/generate
    async def chat(self, request: web.Request) -> web.StreamResponse:
        t0 = time.monotonic()
        req = await self._json(request)
        m = self._model(req.get("model"), "chat")
        if not req.get("messages"):
            return await self._load_only(m, req, "chat", t0, "message")
        try:
            body = ol.chat_body(m, req, stream=req.get("stream", True) is not False)
        except ValueError as e:
            return err(400, str(e))
        return await self._run_chat(request, m, req, body, "chat", "message", t0)

    async def generate(self, request: web.Request) -> web.StreamResponse:
        t0 = time.monotonic()
        req = await self._json(request)
        m = self._model(req.get("model"), "chat")
        if not req.get("prompt") and not req.get("images") and not req.get("suffix"):
            return await self._load_only(m, req, "generate", t0, "response")
        stream = req.get("stream", True) is not False
        try:
            if req.get("raw") or req.get("suffix"):
                return await self._run_completion(request, m, req, stream, t0)
            body = ol.chat_body(m, ol.generate_as_chat(m, req), stream=stream)
        except ValueError as e:
            return err(400, str(e))
        return await self._run_chat(request, m, req, body, "generate", "response", t0)

    async def _run_chat(self, request, m: ModelConfig, req: dict, body: dict, endpoint: str, key: str,
                        t0: float) -> web.StreamResponse:
        want_thinking = ol.wants_thinking(m, req.get("think"))
        ka = self._keep_alive(req)
        try:
            async with self.mgr.use(m, ka) as runner:
                load_s = time.monotonic() - t0
                if (schema := ol.strict_schema(m, req)) is not None:
                    return await self._strict(request, runner, m, body, schema, endpoint, key, t0, load_s)
                if not body["stream"]:
                    data = await self._post(runner, "/v1/chat/completions", body)
                    ch = (data.get("choices") or [{}])[0]
                    msg = ol.chat_message(ch.get("message") or {}, want_thinking=want_thinking)
                    st = ol.stats(data.get("timings"), data.get("usage"), time.monotonic() - t0, load_s)
                    out = {"model": m.name, "created_at": ol.now_iso()}
                    if key == "message":
                        out["message"] = msg
                    else:
                        out["response"] = msg["content"]
                        if "thinking" in msg:
                            out["thinking"] = msg["thinking"]
                    out.update({"done_reason": ol.done_reason(ch.get("finish_reason")), "done": True, **st})
                    self._log(endpoint, m.name, t0, st)
                    return web.json_response(out)
                return await self._stream_chat(request, runner, m, body, endpoint, key, t0, load_s, want_thinking)
        except LoadError as e:
            self._log(endpoint, m.name, t0, status=500, note=str(e))
            return err(500, str(e))

    async def _strict(self, request, runner, m, body, schema, endpoint, key, t0, load_s):
        """A formatted answer: the model's own chat template renders the prompt, /completion generates
        with json_schema (bare JSON from the first token, as Ollama does). See ol.strict_schema."""
        tpl = {"messages": body["messages"]}
        if "chat_template_kwargs" in body:
            tpl["chat_template_kwargs"] = body["chat_template_kwargs"]
        prompt = (await self._post(runner, "/apply-template", tpl))["prompt"]
        cb = {k: v for k, v in body.items() if k not in ("model", "messages", "response_format", "chat_template_kwargs",
                                                          "stream_options", "max_tokens", "tools")}
        cb.update(prompt=prompt, json_schema=schema)

        def record(content: str, done: bool) -> dict:
            out = {"model": m.name, "created_at": ol.now_iso()}
            if key == "message":
                out["message"] = {"role": "assistant", "content": content}
            else:
                out["response"] = content
            out["done"] = done
            return out

        def final(content: str, timings, stop_type) -> dict:
            st = ol.stats(timings, None, time.monotonic() - t0, load_s)
            self._log(endpoint, m.name, t0, st, note="strict")
            return {**record(content, True), "done_reason": "length" if stop_type == "limit" else "stop", **st}

        if not cb["stream"]:
            data = await self._post(runner, "/completion", cb)
            return web.json_response(final(data.get("content", ""), data.get("timings"), data.get("stop_type")))
        resp = web.StreamResponse(headers={"Content-Type": "application/x-ndjson"})
        await resp.prepare(request)
        timings, stop_type = None, None
        async with self.mgr.session.post(runner.base + "/completion", json=cb) as r:
            if r.status != 200:
                msg = _upstream_error(await r.text(), r.status)
                await resp.write((json.dumps({"error": msg}) + "\n").encode())
                await resp.write_eof()
                self._log(endpoint, m.name, t0, status=502, note=msg)
                return resp
            async for data in _sse(r):
                if data.get("content"):
                    await resp.write((json.dumps(record(data["content"], False)) + "\n").encode())
                if data.get("stop"):
                    timings, stop_type = data.get("timings"), data.get("stop_type")
        await resp.write((json.dumps(final("", timings, stop_type)) + "\n").encode())
        await resp.write_eof()
        return resp

    async def _stream_chat(self, request, runner, m, body, endpoint, key, t0, load_s, want_thinking):
        resp = web.StreamResponse(headers={"Content-Type": "application/x-ndjson"})
        await resp.prepare(request)
        finish, timings, usage = None, None, None
        tool_calls: dict[int, dict] = {}
        async with self.mgr.session.post(runner.base + "/v1/chat/completions", json=body) as r:
            if r.status != 200:
                msg = _upstream_error(await r.text(), r.status)
                await resp.write((json.dumps({"error": msg}) + "\n").encode())
                await resp.write_eof()
                self._log(endpoint, m.name, t0, status=502, note=msg)
                return resp
            async for data in _sse(r):
                if data.get("timings"):
                    timings = data["timings"]
                if data.get("usage"):
                    usage = data["usage"]
                for ch in data.get("choices") or []:
                    d = ch.get("delta") or {}
                    finish = ch.get("finish_reason") or finish
                    for tc in d.get("tool_calls") or []:
                        acc = tool_calls.setdefault(tc.get("index", 0), {"id": tc.get("id"), "function": {"name": "", "arguments": ""}})
                        f = tc.get("function") or {}
                        acc["function"]["name"] += f.get("name") or ""
                        acc["function"]["arguments"] += f.get("arguments") or ""
                    piece, think = d.get("content") or "", d.get("reasoning_content") or ""
                    if not piece and not (think and want_thinking):
                        continue
                    chunk = {"model": m.name, "created_at": ol.now_iso()}
                    if key == "message":
                        mm = {"role": "assistant", "content": piece}
                        if think and want_thinking:
                            mm["thinking"] = think
                        chunk["message"] = mm
                    else:
                        chunk["response"] = piece
                        if think and want_thinking:
                            chunk["thinking"] = think
                    chunk["done"] = False
                    await resp.write((json.dumps(chunk) + "\n").encode())
        st = ol.stats(timings, usage, time.monotonic() - t0, load_s)
        final = {"model": m.name, "created_at": ol.now_iso()}
        if key == "message":
            final["message"] = {"role": "assistant", "content": ""}
            tcs = ol.tool_calls_to_ollama(list(tool_calls.values()))
            if tcs:
                final["message"]["tool_calls"] = tcs
        else:
            final["response"] = ""
        final.update({"done": True, "done_reason": ol.done_reason(finish), **st})
        await resp.write((json.dumps(final) + "\n").encode())
        await resp.write_eof()
        self._log(endpoint, m.name, t0, st)
        return resp

    async def _run_completion(self, request, m: ModelConfig, req: dict, stream: bool, t0: float):
        body = ol.completion_body(m, req, stream=False)
        path = "/completion"
        if req.get("suffix"):
            body = {**body, "input_prefix": body.pop("prompt"), "input_suffix": req["suffix"]}
            path = "/infill"
        try:
            async with self.mgr.use(m, self._keep_alive(req)) as runner:
                load_s = time.monotonic() - t0
                data = await self._post(runner, path, body)
        except LoadError as e:
            return err(500, str(e))
        st = ol.stats(data.get("timings"), None, time.monotonic() - t0, load_s)
        out = {"model": m.name, "created_at": ol.now_iso(), "response": data.get("content", ""), "done": True,
               "done_reason": "length" if data.get("stop_type") == "limit" or data.get("stopped_limit") else "stop",
               **st}
        self._log("generate(raw)", m.name, t0, st)
        if not stream:
            return web.json_response(out)
        # one content chunk + the final record: still valid NDJSON for streaming clients
        resp = web.StreamResponse(headers={"Content-Type": "application/x-ndjson"})
        await resp.prepare(request)
        await resp.write((json.dumps({"model": m.name, "created_at": out["created_at"], "response": out["response"],
                                      "done": False}) + "\n").encode())
        await resp.write((json.dumps({**out, "response": ""}) + "\n").encode())
        await resp.write_eof()
        return resp

    # ------------------------------------------------------------ embeddings
    async def embed(self, request: web.Request) -> web.Response:
        t0 = time.monotonic()
        req = await self._json(request)
        m = self._model(req.get("model"), "embed")
        try:
            texts = ol.embed_inputs(req.get("input"))
        except ValueError as e:
            return err(400, str(e))
        if not texts:
            return await self._load_only(m, req, "embed", t0, "embeddings")
        try:
            async with self.mgr.use(m, self._keep_alive(req)) as runner:
                load_s = time.monotonic() - t0
                texts = await self._fit_inputs(runner, m, texts, truncate=req.get("truncate", True) is not False)
                data = await self._post(runner, "/v1/embeddings", {"input": texts, "model": m.name})
        except LoadError as e:
            return err(500, str(e))
        rows = sorted(data.get("data") or [], key=lambda d: d.get("index", 0))
        vecs = [ol.normalize(r["embedding"]) for r in rows]   # Ollama's /api/embed returns unit vectors
        dims = req.get("dimensions")
        if isinstance(dims, int) and dims > 0:
            vecs = [ol.normalize(v[:dims]) for v in vecs]
        n_tok = int((data.get("usage") or {}).get("prompt_tokens") or 0)
        out = {"model": m.name, "embeddings": vecs, "total_duration": int((time.monotonic() - t0) * 1e9),
               "load_duration": int(load_s * 1e9), "prompt_eval_count": n_tok}
        self._log("embed", m.name, t0, {"prompt_eval_count": n_tok}, note=f"n={len(texts)}")
        return web.json_response(out)

    async def _fit_inputs(self, runner, m: ModelConfig, texts: list[str], *, truncate: bool) -> list[str]:
        """Ollama truncates embedding inputs to the model's context (truncate defaults to true);
        llama-server rejects them instead. A text of at most `limit` characters cannot exceed `limit`
        tokens, so only longer ones are tokenized."""
        limit = int(m.details.get("context_length") or 0)
        if not limit:
            return texts
        out = []
        for t in texts:
            if len(t) <= limit - 2:
                out.append(t)
                continue
            tok = (await self._post(runner, "/tokenize", {"content": t, "add_special": True})).get("tokens") or []
            if len(tok) <= limit:
                out.append(t)
            elif not truncate:
                raise web.HTTPBadRequest(text=json.dumps({"error": "input length exceeds the context length"}),
                                         content_type="application/json")
            else:
                plain = (await self._post(runner, "/tokenize", {"content": t, "add_special": False})).get("tokens") or []
                keep = plain[:limit - (len(tok) - len(plain))]
                out.append((await self._post(runner, "/detokenize", {"tokens": keep})).get("content", ""))
        return out

    async def embeddings_legacy(self, request: web.Request) -> web.Response:
        """/api/embeddings: one prompt, raw (not normalised) vector, like Ollama."""
        t0 = time.monotonic()
        req = await self._json(request)
        m = self._model(req.get("model"), "embed")
        prompt = req.get("prompt") or ""
        if not prompt:
            return web.json_response({"embedding": []})
        try:
            async with self.mgr.use(m, self._keep_alive(req)) as runner:
                data = await self._post(runner, "/embedding", {"content": prompt, "embd_normalize": -1})
        except LoadError as e:
            return err(500, str(e))
        emb = data[0]["embedding"] if isinstance(data, list) else data.get("embedding")
        if emb and isinstance(emb[0], list):              # per-token output: pooled servers return one row
            emb = emb[0]
        self._log("embeddings", m.name, t0)
        return web.json_response({"embedding": emb})

    # ------------------------------------------------------------ /v1 passthrough
    async def openai(self, request: web.Request) -> web.StreamResponse:
        t0 = time.monotonic()
        path = request.match_info["tail"]
        if request.method == "GET" and path == "models":
            return web.json_response({"object": "list", "data": [
                {"id": m.name, "object": "model", "created": int(m.gguf.stat().st_mtime) if m.gguf.exists() else 0,
                 "owned_by": "library"} for m in self.cfg.models.values()]})
        if request.method != "POST" or path not in ("chat/completions", "completions", "embeddings"):
            return err(404, f"/v1/{path} is not supported")
        body = await self._json(request)
        m = self._model(body.get("model"), "embed" if path == "embeddings" else "chat")
        if path != "embeddings":
            body = _openai_defaults(m, body)
        body["model"] = m.name
        try:
            async with self.mgr.use(m) as runner:
                async with self.mgr.session.post(f"{runner.base}/v1/{path}", json=body) as r:
                    if not body.get("stream"):
                        raw = await r.read()
                        self._log(f"v1/{path}", m.name, t0, _usage_stats(raw), status=r.status)
                        return web.Response(body=raw, status=r.status, content_type="application/json")
                    resp = web.StreamResponse(status=r.status, headers={"Content-Type": "text/event-stream",
                                                                         "Cache-Control": "no-cache"})
                    await resp.prepare(request)
                    async for chunk in r.content.iter_any():
                        await resp.write(chunk)
                    await resp.write_eof()
                    self._log(f"v1/{path}", m.name, t0, note="stream")
                    return resp
        except LoadError as e:
            return err(500, str(e))

    # ------------------------------------------------------------ model listing
    def _entry(self, m: ModelConfig) -> dict:
        size = sum(p.stat().st_size for p in (m.gguf, m.mmproj) if p and p.exists())
        mtime = m.gguf.stat().st_mtime if m.gguf.exists() else self.started
        import datetime as dt
        return {"name": m.name, "model": m.name,
                "modified_at": dt.datetime.fromtimestamp(mtime, dt.timezone.utc).isoformat().replace("+00:00", "Z"),
                "size": size, "digest": m.details.get("digest", ""),
                "details": {"parent_model": "", "format": "gguf", **{k: v for k, v in m.details.items() if k != "digest"}},
                "capabilities": m.capabilities}

    async def tags(self, request):
        return web.json_response({"models": [self._entry(m) for m in self.cfg.models.values()]})

    async def ps(self, request):
        mem = await gpu_mem_by_pid()
        import datetime as dt
        out = []
        for r in self.mgr.runners.values():
            if not r.ready:
                continue
            e = self._entry(r.cfg)
            if r.keep_forever or r.expires_at is None:
                exp = "2318-01-01T00:00:00Z" if r.keep_forever else ol.now_iso()
            else:
                exp = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=max(0.0, r.expires_at - time.monotonic()))
                       ).isoformat().replace("+00:00", "Z")
            vram = mem.get(r.proc.pid, 0) * 1024 * 1024 if r.proc else 0
            out.append({**{k: e[k] for k in ("name", "model", "size", "digest", "details")},
                        "expires_at": exp, "size_vram": vram, "in_flight": r.in_flight})
        return web.json_response({"models": out})

    async def show(self, request):
        req = await self._json(request)
        m = self._model(req.get("model") or req.get("name"))
        e = self._entry(m)
        params = "\n".join(f"{k:<30} {v}" for k, v in m.defaults.items())
        fam = m.details.get("family", "")
        return web.json_response({"modelfile": f"FROM {m.gguf}\n", "parameters": params, "template": "",
                                  "details": e["details"], "capabilities": m.capabilities,
                                  "model_info": {"general.architecture": fam}, "modified_at": e["modified_at"]})

    async def version(self, request):
        return web.json_response({"version": OLLAMA_VERSION})

    async def root(self, request):
        return web.Response(text="Ollama is running")

    async def status(self, request):
        """Gateway's own view (not Ollama API): runners, in-flight requests, keep-alive countdowns."""
        now = time.monotonic()
        return web.json_response({"uptime_s": round(time.time() - self.started), "runners": [
            {"model": r.cfg.name, "port": r.port, "pid": r.proc.pid if r.proc else None, "ready": r.ready,
             "in_flight": r.in_flight, "load_s": round(r.load_seconds, 1),
             "expires_in_s": None if r.expires_at is None else round(r.expires_at - now, 1),
             "keep_forever": r.keep_forever, "cpu_only": r.cpu_only} for r in self.mgr.runners.values()],
            "gpu_lock": self.mgr.gpu.status() if self.mgr.gpu else None,
            "quiet_hours": {"window": quiet.fmt(self.cfg.quiet_hours), "active": self.mgr.quiet_active(),
                            "holding_lock": self.mgr.quiet and bool(self.mgr.gpu and self.mgr.gpu.held)}})

    @web.middleware
    async def quiet_hours(self, request, handler):
        """Requests marked `X-LLMgate-Class: batch` wait for the end of quiet hours: 503 with
        Retry-After (the seconds until the window closes). Unmarked requests are served."""
        w = self.cfg.quiet_hours
        if (w and request.headers.get(quiet.BATCH_HEADER, "").strip().lower() == "batch"
                and (request.path.startswith(("/api/chat", "/api/generate", "/api/embed", "/v1/")))
                and self.mgr.quiet_active()):
            left = quiet.seconds_left(w, self.mgr.clock())
            resp = err(503, f"quiet hours ({quiet.fmt(w)}): batch requests wait until {quiet.fmt(w)[-5:]}")
            resp.headers["Retry-After"] = str(left)
            return resp
        return await handler(request)

    async def unsupported(self, request):
        return err(501, "models are managed by llmgate's config file, not through this API")

    # ------------------------------------------------------------ app
    def app(self) -> web.Application:
        a = web.Application(client_max_size=256 * 1024 * 1024, middlewares=[
            origins.middleware(origins.allowed_origins(self.cfg.origins), origins.is_loopback(self.cfg.listen_host)),
            self.quiet_hours])
        a.on_response_prepare.append(origins.on_prepare)
        a.add_routes([
            web.get("/", self.root),            # aiohttp answers HEAD for GET routes
            web.get("/api/version", self.version), web.get("/api/tags", self.tags), web.get("/api/ps", self.ps),
            web.post("/api/show", self.show), web.post("/api/chat", self.chat), web.post("/api/generate", self.generate),
            web.post("/api/embed", self.embed), web.post("/api/embeddings", self.embeddings_legacy),
            web.route("*", "/v1/{tail:.*}", self.openai),
            web.get("/gateway/status", self.status),
            *[web.post(p, self.unsupported) for p in ("/api/pull", "/api/push", "/api/create", "/api/copy")],
            web.delete("/api/delete", self.unsupported),
        ])

        async def startup(_):
            await self.mgr.start()

        async def cleanup(_):
            await self.mgr.close()
        a.on_startup.append(startup)
        a.on_cleanup.append(cleanup)
        return a


async def _sse(resp: aiohttp.ClientResponse):
    buf = b""
    async for chunk in resp.content.iter_any():
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                return
            try:
                yield json.loads(payload)
            except json.JSONDecodeError:
                continue


def _upstream_error(text: str, status: int) -> str:
    try:
        e = json.loads(text).get("error")
        if isinstance(e, dict):
            return e.get("message") or json.dumps(e)
        if e:
            return str(e)
    except (json.JSONDecodeError, AttributeError):
        pass
    return f"llama-server returned {status}: {text[:300]}"


def _usage_stats(raw: bytes) -> dict:
    try:
        u = json.loads(raw).get("usage") or {}
        return {"prompt_eval_count": u.get("prompt_tokens"), "eval_count": u.get("completion_tokens")}
    except (json.JSONDecodeError, AttributeError):
        return {}


# OpenAI field names that carry Ollama's option of the same meaning
_OA = {"temperature": "temperature", "top_p": "top_p", "top_k": "top_k", "min_p": "min_p",
       "repeat_penalty": "repeat_penalty", "repeat_last_n": "repeat_last_n", "seed": "seed",
       "presence_penalty": "presence_penalty", "frequency_penalty": "frequency_penalty"}


def _openai_defaults(m: ModelConfig, body: dict) -> dict:
    """Ollama's /v1 applies the model's parameters for fields the request leaves out; so do we.
    (OpenAI semantics: no repeat penalty unless asked, so only the model's own parameters apply.)"""
    body = dict(body)
    for opt, field in _OA.items():
        if field not in body and opt in m.defaults:
            body[field] = m.defaults[opt]
    if m.system and not any(x.get("role") == "system" for x in body.get("messages") or []):
        body["messages"] = [{"role": "system", "content": m.system}, *(body.get("messages") or [])]
    kw = ol.think_kwargs(m, None)
    if kw and "chat_template_kwargs" not in body:
        body["chat_template_kwargs"] = kw
    body.setdefault("cache_prompt", True)
    return body


def main(argv=None):
    import argparse
    from . import config as configmod
    ap = argparse.ArgumentParser(prog="llmgate")
    ap.add_argument("--config", required=True)
    ap.add_argument("--port", type=int)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    cfg = configmod.load(a.config)
    if a.port:
        cfg.listen_port = a.port
    web.run_app(Gateway(cfg).app(), host=cfg.listen_host, port=cfg.listen_port, print=None,
                handle_signals=True, shutdown_timeout=30)
