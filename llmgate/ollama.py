"""Ollama API <-> llama-server translation (pure functions, no I/O).

Only what Ollama documents and the clients on this machine use: /api/chat, /api/generate, /api/embed,
/api/embeddings, with options, format (json / JSON schema), think, images, tools.
"""
from __future__ import annotations

import base64
import datetime as dt
import json
import math

from .config import ModelConfig

# Ollama's api.DefaultOptions() (0.40.3, api/types.go): what a request gets for anything neither the
# model's parameters nor the request set. llama-server's own defaults differ (top_p 0.95, min_p 0.05),
# so the gateway always sends these explicitly. repeat_penalty is 1.0 there (older Ollama had 1.1):
# anything else also runs llama.cpp's penalty sampler on the CPU for every drafted token, which cost
# gemma4 with MTP 14% of its decode speed (71 vs 83 tok/s, 1 Jan 2027) besides changing the answers.
OLLAMA_DEFAULTS = {
    "temperature": 0.8, "top_k": 40, "top_p": 0.9, "min_p": 0.0, "typical_p": 1.0,
    "repeat_penalty": 1.0, "repeat_last_n": 64, "presence_penalty": 0.0, "frequency_penalty": 0.0,
    "seed": -1, "num_predict": -1, "num_keep": 4,
}

# Ollama option name -> llama-server request field (same in /v1/chat/completions and /completion)
_SAMPLING = {
    "temperature": "temperature", "top_k": "top_k", "top_p": "top_p", "min_p": "min_p",
    "typical_p": "typical_p", "repeat_penalty": "repeat_penalty", "repeat_last_n": "repeat_last_n",
    "presence_penalty": "presence_penalty", "frequency_penalty": "frequency_penalty", "seed": "seed",
    "mirostat": "mirostat", "mirostat_tau": "mirostat_tau", "mirostat_eta": "mirostat_eta",
    "num_keep": "n_keep", "stop": "stop",
}


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def merged_options(m: ModelConfig, options: dict | None) -> dict:
    o = dict(OLLAMA_DEFAULTS)
    o.update(m.defaults)
    o.update({k: v for k, v in (options or {}).items() if v is not None})
    return o


def sampling_fields(opts: dict) -> dict:
    """Ollama options -> llama-server sampling fields. num_ctx, num_gpu, num_thread ... are per server,
    not per request: ignored (the server's context is fixed and large enough; no reloads)."""
    out = {dst: opts[src] for src, dst in _SAMPLING.items() if src in opts}
    if isinstance(out.get("stop"), str):
        out["stop"] = [out["stop"]]
    n = opts.get("num_predict")
    if isinstance(n, (int, float)) and n >= 0:
        out["max_tokens"] = int(n)
        out["n_predict"] = int(n)
    return out


def response_format(fmt) -> dict | None:
    if fmt in (None, ""):
        return None
    if fmt == "json":
        return {"type": "json_object"}
    if isinstance(fmt, dict):
        return {"type": "json_schema", "json_schema": {"name": "response", "schema": fmt}}
    raise ValueError(f"invalid format: {fmt!r}")


def strict_schema(m: ModelConfig, req: dict) -> dict | None:
    """The JSON schema to force from the first token, for a formatted answer without thinking, tools or
    images; None keeps the request on /v1/chat/completions.

    For response_format, llama-server's chat parser also accepts the JSON inside a ```json fence, and
    Gemma takes the fence: 18 tokens instead of 13 for a short answer (1 Jan 2027). Ollama renders the
    prompt and sends /completion with json_schema, whose grammar allows bare JSON only; so does this."""
    fmt = req.get("format")
    if fmt in (None, "") or req.get("tools") or m.always_thinks or wants_thinking(m, req.get("think")):
        return None                                 # always_thinks: a grammar from the first token would
                                                    # swallow the reasoning (gpt-oss: answers cut off, junk)
    if req.get("images") or any(x.get("images") for x in req.get("messages") or []):
        return None
    if fmt == "json":
        return {"type": "object"}                   # Ollama's "json" grammar: an object at the root
    return fmt if isinstance(fmt, dict) else None


def think_kwargs(m: ModelConfig, think) -> dict:
    """Ollama `think` (bool, or "low"/"medium"/"high") -> chat template kwargs."""
    if m.always_thinks:                             # it cannot skip reasoning; false asks for as little as possible
        if isinstance(think, str):
            return {"reasoning_effort": think}
        return {"reasoning_effort": "low"} if think is False else {}
    if think is None:
        think = m.think_default
    if think is None:
        return {}
    if isinstance(think, str):
        return {"enable_thinking": True, "reasoning_effort": think}
    return {"enable_thinking": bool(think)}


def image_mime(b64: str) -> str:
    head = base64.b64decode(b64[:32] + "=" * (-len(b64[:32]) % 4), validate=False)[:12]
    if head.startswith(b"\x89PNG"):
        return "image/png"
    if head[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head[:3] == b"GIF":
        return "image/gif"
    return "image/jpeg"


def _strip_data_url(s: str) -> str:
    return s.split(",", 1)[1] if s.startswith("data:") and "," in s else s


def to_openai_messages(messages: list[dict]) -> list[dict]:
    out = []
    call_ids: list[str] = []
    for i, msg in enumerate(messages or []):
        role = msg.get("role", "user")
        content = msg.get("content") or ""
        images = msg.get("images") or []
        o: dict = {"role": role}
        if images:
            parts = [{"type": "image_url", "image_url": {"url": f"data:{image_mime(b)};base64,{b}"}}
                     for b in map(_strip_data_url, images)]
            if content:
                parts.append({"type": "text", "text": content})
            o["content"] = parts
        else:
            o["content"] = content
        if msg.get("thinking") and role == "assistant":
            o["reasoning_content"] = msg["thinking"]
        if msg.get("tool_calls"):
            o["tool_calls"] = []
            for j, tc in enumerate(msg["tool_calls"]):
                f = tc.get("function", {})
                cid = tc.get("id") or f"call_{i}_{j}"
                call_ids.append(cid)
                args = f.get("arguments", {})
                o["tool_calls"].append({"id": cid, "type": "function", "function": {
                    "name": f.get("name", ""), "arguments": args if isinstance(args, str) else json.dumps(args)}})
        if role == "tool":
            o["tool_call_id"] = msg.get("tool_call_id") or (call_ids.pop(0) if call_ids else f"call_{i}")
            if msg.get("tool_name"):
                o["name"] = msg["tool_name"]
        out.append(o)
    return out


def chat_body(m: ModelConfig, req: dict, *, stream: bool) -> dict:
    """/api/chat request -> llama-server /v1/chat/completions body."""
    msgs = list(req.get("messages") or [])
    if m.system and not any(x.get("role") == "system" for x in msgs):
        msgs.insert(0, {"role": "system", "content": m.system})
    body: dict = {"model": m.name, "messages": to_openai_messages(msgs), "stream": stream,
                  "cache_prompt": True}
    body.update(sampling_fields(merged_options(m, req.get("options"))))
    rf = response_format(req.get("format"))
    if rf:
        body["response_format"] = rf
    kw = think_kwargs(m, req.get("think"))
    if kw:
        body["chat_template_kwargs"] = kw
    if req.get("tools"):
        body["tools"] = req["tools"]
    if stream:
        body["stream_options"] = {"include_usage": True}
    return body


def generate_as_chat(m: ModelConfig, req: dict) -> dict:
    """/api/generate (not raw) is a one-turn chat: system (request's, else the model's) + prompt (+ images)."""
    msgs = []
    system = req.get("system") or m.system
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": req.get("prompt") or "", "images": req.get("images") or []})
    return {**req, "messages": msgs}


def completion_body(m: ModelConfig, req: dict, *, stream: bool) -> dict:
    """/api/generate raw=true -> llama-server /completion (native API)."""
    body: dict = {"prompt": req.get("prompt") or "", "stream": stream, "cache_prompt": True}
    s = sampling_fields(merged_options(m, req.get("options")))
    s.pop("max_tokens", None)
    body.update(s)
    fmt = req.get("format")
    if fmt == "json":
        body["json_schema"] = {"type": "object"}
    elif isinstance(fmt, dict):
        body["json_schema"] = fmt
    return body


# ------------------------------------------------------------------ responses
def _ns(ms) -> int:
    return int(float(ms or 0) * 1e6)


def stats(timings: dict | None, usage: dict | None, total_s: float, load_s: float) -> dict:
    t = timings or {}
    u = usage or {}
    return {
        "total_duration": int(total_s * 1e9),
        "load_duration": int(load_s * 1e9),
        "prompt_eval_count": int(t.get("prompt_n", u.get("prompt_tokens", 0)) or 0)
        + int(t.get("cache_n", 0) or 0),
        "prompt_eval_duration": _ns(t.get("prompt_ms")),
        "eval_count": int(t.get("predicted_n", u.get("completion_tokens", 0)) or 0),
        "eval_duration": _ns(t.get("predicted_ms")),
    }


def done_reason(finish: str | None) -> str:
    return "length" if finish == "length" else "stop"


def tool_calls_to_ollama(tcs: list[dict] | None) -> list[dict] | None:
    if not tcs:
        return None
    out = []
    for tc in tcs:
        f = tc.get("function", {})
        args = f.get("arguments", "{}")
        try:
            args = json.loads(args) if isinstance(args, str) else args
        except json.JSONDecodeError:
            pass
        out.append({"id": tc.get("id"), "function": {"name": f.get("name", ""), "arguments": args}})
    return out


def chat_message(oa_msg: dict, *, want_thinking: bool) -> dict:
    msg = {"role": "assistant", "content": oa_msg.get("content") or ""}
    th = oa_msg.get("reasoning_content")
    if th and want_thinking:
        msg["thinking"] = th
    tcs = tool_calls_to_ollama(oa_msg.get("tool_calls"))
    if tcs:
        msg["tool_calls"] = tcs
    return msg


def wants_thinking(m: ModelConfig, think) -> bool:
    if m.always_thinks:                             # Ollama returns gpt-oss's reasoning unless think is false
        return think is not False
    t = m.think_default if think is None else think
    return bool(t)


def normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n > 0 else v


def embed_inputs(inp) -> list[str]:
    if inp is None:
        return []
    if isinstance(inp, str):
        return [inp]
    if isinstance(inp, list) and all(isinstance(x, str) for x in inp):
        return inp
    raise ValueError("input must be a string or a list of strings")
