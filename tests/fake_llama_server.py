"""Stands in for llama-server in tests: same CLI shape (--port, -m, ...), same endpoints. Chat answers
echo the request body it received (as JSON in `content`), so tests can check the translation."""
import argparse
import asyncio
import json
import os
import sys

from aiohttp import web

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int)
ap.add_argument("--host")
ap.add_argument("-m")
ap.add_argument("--alias")
args, _ = ap.parse_known_args()
DELAY = float(os.environ.get("FAKE_LOAD_DELAY", "0.2"))
TIMINGS = {"prompt_n": 7, "prompt_ms": 12.5, "predicted_n": 3, "predicted_ms": 30.0, "cache_n": 0}
ready = False
KEY = os.environ.get("LLAMA_API_KEY")


@web.middleware
async def auth(req, handler):
    if KEY and req.path not in ("/health", "/v1/health") and req.headers.get("Authorization") != f"Bearer {KEY}":
        return web.json_response({"error": {"message": "Invalid API Key"}}, status=401)
    return await handler(req)


async def health(_):
    return web.json_response({"status": "ok"}) if ready else web.json_response({"status": "loading"}, status=503)


async def chat(req):
    b = await req.json()
    content = json.dumps(b, sort_keys=True)
    if not b.get("stream"):
        return web.json_response({"choices": [{"message": {"role": "assistant", "content": content,
                                                           "reasoning_content": "hmm"},
                                               "finish_reason": "stop"}],
                                  "usage": {"prompt_tokens": 7, "completion_tokens": 3}, "timings": TIMINGS})
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(req)
    for piece in (content[:10], content[10:]):
        await resp.write(f"data: {json.dumps({'choices': [{'delta': {'content': piece}, 'finish_reason': None}]})}\n\n".encode())
    await resp.write(f"data: {json.dumps({'choices': [{'delta': {}, 'finish_reason': 'length'}], 'timings': TIMINGS})}\n\n".encode())
    await resp.write(b"data: [DONE]\n\n")
    return resp


async def embeddings(req):
    b = await req.json()
    return web.json_response({"data": [{"index": i, "embedding": [3.0, 4.0, float(len(t))]} for i, t in enumerate(b["input"])],
                              "usage": {"prompt_tokens": 5}})


async def embedding(req):
    b = await req.json()
    return web.json_response([{"index": 0, "embedding": [[3.0, 4.0, float(len(b["content"]))]]}])


async def completion(req):
    b = await req.json()
    content = json.dumps(b, sort_keys=True)
    if not b.get("stream"):
        return web.json_response({"content": content, "stop_type": "eos", "timings": TIMINGS})
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(req)
    for piece in (content[:10], content[10:]):
        await resp.write(f"data: {json.dumps({'content': piece, 'stop': False})}\n\n".encode())
    await resp.write(f"data: {json.dumps({'content': '', 'stop': True, 'stop_type': 'limit', 'timings': TIMINGS})}\n\n".encode())
    return resp


async def apply_template(req):
    b = await req.json()
    return web.json_response({"prompt": "TEMPLATE" + json.dumps(b, sort_keys=True)})


async def main():
    global ready
    app = web.Application(middlewares=[auth])
    app.add_routes([web.get("/health", health), web.post("/v1/chat/completions", chat),
                    web.post("/v1/embeddings", embeddings), web.post("/embedding", embedding),
                    web.post("/completion", completion), web.post("/infill", completion),
                    web.post("/apply-template", apply_template)])
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", args.port).start()
    print(f"fake llama-server {args.m} on {args.port}", flush=True)
    await asyncio.sleep(DELAY)
    ready = True
    await asyncio.Event().wait()

asyncio.run(main())
