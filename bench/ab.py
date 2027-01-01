"""A/B: the same requests, in the shapes real clients send them, to Ollama (A) and llmgate (B).

    python3 -I bench/ab.py --a http://127.0.0.1:11434 --b http://127.0.0.1:11435 \
        --cache DIR [--cache DIR ...] [--generate-system FILE] [--lock FILE] --out bench/results/ab-<date>.json

Checks, per request shape:
  structured chat   real cached requests (system, user, JSON schema, options) found under each --cache DIR
                    (files with {"request": {system, user, schema, options}, "response": ...}):
                    /api/chat, format=schema, think=false. Greedy (temperature 0, seed 0) on both sides:
                    identical answers expected; then at the cached temperature: schema-valid
  json generate     /api/generate, system + prompt, format "json", temperature 0, seed 0, num_predict
                    (system prompt: the SYSTEM string assigned in --generate-system, a Python file)
  schema chat       /api/chat with a JSON schema (temperature 0, no think), a plain chat, an image;
  embeddings        /api/embed: cosine A vs B per text (stored vectors must stay valid), a long text
  OpenAI API        /v1/models, /api/tags capabilities, /v1/chat/completions
  speed             one 1.5k-token prompt -> 256 tokens (prompt and decode tok/s); 4 concurrent requests

GPU etiquette (the machine is shared): takes the --lock file (flock) that the other GPU jobs use, refuses
to run in quiet hours (22:00-07:00), waits until no other process holds GPU memory, and unloads its
models on each side when done (keep_alive 0). Standard library only.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import datetime as dt
import fcntl
import glob
import json
import math
import os
import pathlib
import statistics
import sys
import time
import urllib.error
import urllib.request

MODEL = "gemma4:12b"
EMBED = "nomic-embed-text"


def post(base: str, path: str, body: dict, timeout: float = 900) -> tuple[dict, float]:
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r), time.monotonic() - t0
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"}, time.monotonic() - t0


def get(base: str, path: str) -> dict:
    with urllib.request.urlopen(base + path, timeout=30) as r:
        return json.load(r)


# ------------------------------------------------------------------ cases
def cached_requests(roots: list[pathlib.Path], limit: int) -> list[dict]:
    files = []
    for root in roots:
        files += glob.glob(str(root / "**/cache/llm/*.json"), recursive=True) + glob.glob(str(root / "*.json"))
    seen, out = set(), []
    for f in sorted(set(files)):
        try:
            d = json.load(open(f))
            r = d["request"]
        except (OSError, KeyError, json.JSONDecodeError):
            continue
        key = (r["system"][:200], r["user"][:200])
        if key in seen:
            continue
        seen.add(key)
        out.append({"file": f, **r, "cached_response": d.get("response")})
    # spread over the different system prompts
    out.sort(key=lambda r: (r["system"][:40], r["file"]))
    step = max(1, len(out) // limit)
    return out[::step][:limit]


def chat_schema_body(r: dict, greedy: bool) -> dict:
    opts = dict(r["options"])
    if greedy:
        opts.update(temperature=0, seed=0)
    return {"model": MODEL, "stream": False, "think": False, "format": r["schema"], "options": opts,
            "messages": [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}]}


def schema_ok(text: str, schema: dict) -> bool:
    try:
        v = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return False
    return _check(v, schema)


def _check(v, s) -> bool:
    t = s.get("type")
    if "enum" in s and v not in s["enum"]:
        return False
    if t == "object":
        if not isinstance(v, dict) or any(k not in v for k in s.get("required", [])):
            return False
        return all(_check(v[k], ps) for k, ps in (s.get("properties") or {}).items() if k in v)
    if t == "array":
        return isinstance(v, list) and all(_check(x, s.get("items") or {}) for x in v)
    if t == "string":
        return isinstance(v, str)
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if t == "boolean":
        return isinstance(v, bool)
    return True


def read_system(path: pathlib.Path) -> str:
    """The SYSTEM string assigned in a client's Python source (read, not copied here)."""
    import ast
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "SYSTEM":
            return ast.literal_eval(node.value)
    raise SystemExit(f"no SYSTEM = ... in {path}")


GLOSS_DECLS = [
    ("theorem", "Nat.Prime.two_le", "theorem Nat.Prime.two_le {p : ℕ} (hp : p.Prime) : 2 ≤ p", "Mathlib/Data/Nat/Prime/Defs.lean", 14),
    ("theorem", "ZetaZeros.no_zero_on_one_line", "theorem no_zero_on_one_line (t : ℝ) : riemannZeta (1 + t * I) ≠ 0", "GRH/Zeta/Line.lean", 16),
    ("def", "Weil.windowCount", "def windowCount (n : ℕ) (x : ℝ) : ℕ := ((Finset.range n).filter (fun k => |γ k| ≤ x)).card", "GRH/Weil/Window.lean", 18),
    ("lemma", "BSD.rank_le_analytic_rank_aux", "lemma rank_le_analytic_rank_aux (E : EllipticCurve ℚ) (h : L E 1 ≠ 0) : E.rank = 0", "BSD/Rank.lean", 20),
]


def gloss_body(d, system: str) -> dict:
    kind, name, stmt, path, words = d
    prompt = f"Kind: {kind}\nName: {name}\nFile: {path}\nStatement:\n{stmt}\n\nWord limit for the gloss: {words}."
    return {"model": MODEL, "system": system, "prompt": prompt, "stream": False, "format": "json",
            "keep_alive": "5m", "think": False, "options": {"temperature": 0, "seed": 0, "num_predict": 80 + 4 * words}}


MEMBASE_SCHEMA = {"type": "object", "properties": {
    "title": {"type": "string"}, "units": {"type": "array", "items": {"type": "object", "properties": {
        "text": {"type": "string"}, "kind": {"type": "string", "enum": ["fact", "event", "preference", "task"]}},
        "required": ["text", "kind"]}}, "tags": {"type": "array", "items": {"type": "string"}}},
    "required": ["title", "units", "tags"]}

MEMBASE_NOTE = ("Met Lena at the Zurich climbing gym on Tuesday; she is moving to Basel in March and wants to sell "
                "her bouldering pads. Remember to send her the photos from the Ticino trip. I prefer morning "
                "sessions, the gym is too crowded after 18:00.")

EMBED_TEXTS = [
    "search_document: Met Lena at the climbing gym; she moves to Basel in March.",
    "search_query: who is moving to Basel?",
    "search_document: The Riemann zeta function has no zeros on the line Re(s) = 1.",
    "search_query: zeta zeros",
    "search_document: Grocery list: oat milk, lentils, two lemons, coffee beans.",
    "search_document: " + "Notes from the ETH lecture on spectral graph theory. " * 3,
    "search_document: 東京で寿司を食べた。とても美味しかった。",
    "search_document: Sam prefers morning sessions because the gym is crowded after 18:00.",
    "",  # filtered below (Ollama errors on empty strings inside lists differently); kept out
]


def tiny_png() -> str:
    """A 64x64 PNG (a red square on white) written with zlib only."""
    import struct
    import zlib
    w = h = 64
    rows = b"".join(b"\x00" + b"".join(b"\xff\x00\x00" if 16 <= x < 48 and 16 <= y < 48 else b"\xff\xff\xff"
                                       for x in range(w)) for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode()


def cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


SPEED_PROMPT = ("Here is a passage. Summarise it in exactly 200 words, then list five open questions.\n\n"
                + " ".join(f"Paragraph {i}: the committee met again to discuss the budget for the new library wing, "
                           "the heating contract, and the question of who would chair the spring lectures." for i in range(40)))


def speed_body(n_predict=256) -> dict:
    return {"model": MODEL, "stream": False, "think": False, "options": {"temperature": 0, "seed": 0, "num_predict": n_predict},
            "messages": [{"role": "user", "content": SPEED_PROMPT}]}


def rate(r: dict) -> tuple[float | None, float | None]:
    try:
        return (r["prompt_eval_count"] / (r["prompt_eval_duration"] / 1e9) if r.get("prompt_eval_duration") else None,
                r["eval_count"] / (r["eval_duration"] / 1e9) if r.get("eval_duration") else None)
    except (KeyError, ZeroDivisionError, TypeError):
        return None, None


# ------------------------------------------------------------------ runner
def run_side(base: str, label: str, cases: list[dict], gen_system: str | None, log) -> dict:
    res: dict = {"base": base}
    log(f"[{label}] warm-up / load")
    t0 = time.monotonic()
    w, _ = post(base, "/api/generate", {"model": MODEL, "prompt": "Say OK.", "stream": False, "think": False,
                                        "options": {"num_predict": 4}})
    res["load_s"] = round(time.monotonic() - t0, 1)
    res["warmup"] = w.get("response", w.get("error"))

    log(f"[{label}] structured chat, greedy x{len(cases)}")
    res["schema_greedy"] = []
    for r in cases:
        o, s = post(base, "/api/chat", chat_schema_body(r, greedy=True))
        content = (o.get("message") or {}).get("content", o.get("error"))
        res["schema_greedy"].append({"file": r["file"], "content": content, "ok": schema_ok(content, r["schema"]),
                                     "s": round(s, 2), "eval_count": o.get("eval_count"),
                                     "done_reason": o.get("done_reason"), "thinking": "thinking" in (o.get("message") or {})})
    log(f"[{label}] structured chat at the cached temperature")
    res["schema_sampled"] = []
    for r in cases:
        o, s = post(base, "/api/chat", chat_schema_body(r, greedy=False))
        content = (o.get("message") or {}).get("content", o.get("error"))
        res["schema_sampled"].append({"ok": schema_ok(content, r["schema"]), "s": round(s, 2)})

    res["gloss"] = []
    if gen_system:
        log(f"[{label}] json generate")
    for d in GLOSS_DECLS if gen_system else []:
        o, s = post(base, "/api/generate", gloss_body(d, gen_system))
        res["gloss"].append({"name": d[1], "response": o.get("response", o.get("error")), "s": round(s, 2)})

    log(f"[{label}] schema chat, plain chat, image")
    o, s = post(base, "/api/chat", {"model": MODEL, "stream": False, "format": MEMBASE_SCHEMA, "options": {"temperature": 0.0},
                                    "messages": [{"role": "system", "content": "Split the note into memory units."},
                                                 {"role": "user", "content": MEMBASE_NOTE}]})
    msg = o.get("message") or {}
    res["membase_structured"] = {"content": msg.get("content", o.get("error")), "thinking": msg.get("thinking"),
                                 "ok": schema_ok(msg.get("content"), MEMBASE_SCHEMA), "s": round(s, 2),
                                 "eval_count": o.get("eval_count")}
    o, s = post(base, "/api/chat", {"model": MODEL, "stream": False, "options": {"temperature": 0.0, "seed": 0},
                                    "messages": [{"role": "user", "content": "In one sentence: what is a monad?"}]})
    msg = o.get("message") or {}
    res["membase_plain"] = {"content": msg.get("content", o.get("error")), "thinking": msg.get("thinking"), "s": round(s, 2),
                            "eval_count": o.get("eval_count")}
    o, s = post(base, "/api/chat", {"model": MODEL, "stream": False, "options": {"temperature": 0.0, "seed": 0},
                                    "messages": [{"role": "user", "content": "What shape and colour is in this image? Answer in five words.",
                                                  "images": [tiny_png()]}]})
    res["vision"] = {"content": (o.get("message") or {}).get("content", o.get("error")), "s": round(s, 2)}

    log(f"[{label}] OpenAI API")
    o, s = post(base, "/v1/chat/completions", {"model": MODEL, "temperature": 0.2, "stream": False,
                                               "messages": [{"role": "user", "content": "Give a 1-line caption for a cosy reading nook."}]})
    res["v1"] = {"content": ((o.get("choices") or [{}])[0].get("message") or {}).get("content", o.get("error")), "s": round(s, 2)}
    try:
        res["v1_models"] = sorted(m["id"] for m in get(base, "/v1/models")["data"])
        res["tags"] = {m["name"]: m.get("capabilities") for m in get(base, "/api/tags")["models"]}
    except Exception as e:
        res["v1_models"] = str(e)

    log(f"[{label}] speed: single stream")
    sp = []
    for _ in range(3):
        o, s = post(base, "/api/chat", speed_body())
        pp, tg = rate(o)
        sp.append({"prompt_tps": pp, "decode_tps": tg, "prompt_n": o.get("prompt_eval_count"), "eval_n": o.get("eval_count"), "s": round(s, 2)})
    res["speed_single"] = sp
    log(f"[{label}] speed: 4 concurrent")
    t0 = time.monotonic()
    with cf.ThreadPoolExecutor(4) as ex:
        outs = list(ex.map(lambda _: post(base, "/api/chat", speed_body()), range(4)))
    wall = time.monotonic() - t0
    toks = sum((o.get("eval_count") or 0) for o, _ in outs)
    res["speed_concurrent"] = {"wall_s": round(wall, 2), "tokens": toks, "aggregate_tps": round(toks / wall, 1)}
    try:
        res["ps"] = get(base, "/api/ps")
    except Exception as e:
        res["ps"] = str(e)
    return res


def embeddings(base: str, texts: list[str]) -> dict:
    o, s = post(base, "/api/embed", {"model": EMBED, "input": texts})
    long_o, _ = post(base, "/api/embed", {"model": EMBED, "input": ["search_document: " + "lorem ipsum dolor sit amet " * 900]})
    return {"vecs": o.get("embeddings"), "error": o.get("error"), "s": round(s, 2),
            "long_ok": bool(long_o.get("embeddings")), "long_err": long_o.get("error"), "long_vec": (long_o.get("embeddings") or [None])[0]}


def unload(base: str):
    post(base, "/api/generate", {"model": MODEL, "keep_alive": 0})
    post(base, "/api/embed", {"model": EMBED, "input": [], "keep_alive": 0})


def foreign_gpu_mb() -> int:
    import subprocess
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return sum(int(x) for x in out.split() if x.isdigit() and int(x) >= 500)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="http://127.0.0.1:11434", help="reference (Ollama)")
    ap.add_argument("--b", default="http://127.0.0.1:11435", help="candidate (llmgate)")
    ap.add_argument("--cache", type=pathlib.Path, action="append", default=[],
                    help="directory with cached structured requests (repeatable)")
    ap.add_argument("--generate-system", type=pathlib.Path, help="Python file whose SYSTEM is the json-generate system prompt")
    ap.add_argument("--lock", type=pathlib.Path, help="flock this file while on the GPU (shared with the other GPU jobs)")
    ap.add_argument("--cases", type=int, default=12)
    ap.add_argument("--ignore-quiet-hours", action="store_true", help="the owner has lifted quiet hours")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", choices=["a", "b"], help="run one side only")
    ap.add_argument("--a-from", type=pathlib.Path, help="take side A (and its cases) from an earlier report; runs B only")
    args = ap.parse_args()

    def log(msg):
        print(f"{dt.datetime.now():%H:%M:%S} {msg}", flush=True)

    hour = dt.datetime.now().hour
    if (hour >= 22 or hour < 7) and not args.ignore_quiet_hours:
        sys.exit("quiet hours (22:00-07:00): not running")
    # Wait for an empty GPU without the lock, take the lock, check again: an Ollama client loads models
    # without the lock, and holding it while waiting for them would block the jobs that do take it.
    if args.lock:
        args.lock.parent.mkdir(parents=True, exist_ok=True)
    lock = open(args.lock, "a+") if args.lock else None
    while True:
        while (mb := foreign_gpu_mb()) > 0:
            log(f"GPU has {mb} MiB held by another process: waiting (not holding the lock)")
            time.sleep(30)
        if not lock:
            break
        log(f"waiting for {args.lock} (other GPU jobs hold it while they run)")
        fcntl.flock(lock, fcntl.LOCK_EX)
        if foreign_gpu_mb() == 0:
            log("got the GPU lock")
            break
        fcntl.flock(lock, fcntl.LOCK_UN)

    prev = json.loads(args.a_from.read_text()) if args.a_from else None
    if prev:
        args.only = "b"
    # with --a-from, look the earlier cases up among all cached requests (renders add new ones meanwhile)
    cases = cached_requests(args.cache, 10**9 if prev else args.cases)
    if prev:                                         # the same cases as the earlier run, in its order
        by_file = {c["file"]: c for c in cases}
        missing = [f for f in prev["cases"] if f not in by_file]
        if missing:
            sys.exit(f"--a-from: {len(missing)} cases of the earlier run are no longer found, e.g. {missing[0]}")
        cases = [by_file[f] for f in prev["cases"]]
    gen_system = read_system(args.generate_system) if args.generate_system else None
    texts = [t for t in EMBED_TEXTS if t]
    report = {"date": dt.datetime.now().isoformat(timespec="seconds"), "cases": [c["file"] for c in cases]}
    if prev:
        report["a"], report["a_from"] = prev["a"], str(args.a_from)
    try:
        for side, base in (("a", args.a), ("b", args.b)):
            if args.only and side != args.only:
                continue
            if lock and manages_gpu_lock(base):
                # an llmgate with gpu_lock takes the same lock for its models: holding it here would
                # deadlock, and the gateway keeps other GPU jobs off while its model is loaded
                fcntl.flock(lock, fcntl.LOCK_UN)
                log(f"[{side.upper()}] the gateway takes the GPU lock itself: released ours")
            report[side] = run_side(base, side.upper(), cases, gen_system, log)
            report[side]["embed"] = embeddings(base, texts)
            unload(base)
            for _ in range(60):                      # the other side must find the GPU empty
                if foreign_gpu_mb() == 0:
                    break
                time.sleep(1)
    finally:
        for side, base in (("a", args.a), ("b", args.b)):
            try:
                unload(base)
            except Exception:
                pass
        if lock:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1))
    if "a" in report and "b" in report:
        print(summary(report, cases))


def manages_gpu_lock(base: str) -> bool:
    """True for an llmgate configured with gpu_lock (its /gateway/status reports the lock)."""
    try:
        with urllib.request.urlopen(base + "/gateway/status", timeout=5) as r:
            return json.load(r).get("gpu_lock") is not None
    except Exception:
        return False


def summary(rep: dict, cases) -> str:
    a, b = rep["a"], rep["b"]
    L = []
    same = sum(x["content"] == y["content"] for x, y in zip(a["schema_greedy"], b["schema_greedy"]))
    L.append(f"structured chat greedy: identical {same}/{len(cases)}; schema-valid A {sum(x['ok'] for x in a['schema_greedy'])} "
             f"B {sum(x['ok'] for x in b['schema_greedy'])}; sampled schema-valid A {sum(x['ok'] for x in a['schema_sampled'])} "
             f"B {sum(x['ok'] for x in b['schema_sampled'])}")
    if cases:
        L.append(f"  time per request (median s): A {statistics.median(x['s'] for x in a['schema_greedy']):.2f} "
                 f"B {statistics.median(x['s'] for x in b['schema_greedy']):.2f}")
    g = sum(x["response"] == y["response"] for x, y in zip(a["gloss"], b["gloss"]))
    L.append(f"json generate greedy identical: {g}/{len(a['gloss'])}")
    L.append(f"schema chat: A ok={a['membase_structured']['ok']} B ok={b['membase_structured']['ok']} "
             f"identical={a['membase_structured']['content'] == b['membase_structured']['content']}; "
             f"thinking A={bool(a['membase_structured']['thinking'])} B={bool(b['membase_structured']['thinking'])}")
    L.append(f"plain chat identical: {a['membase_plain']['content'] == b['membase_plain']['content']}")
    L.append(f"vision: A {a['vision']['content']!r} | B {b['vision']['content']!r}")
    ea, eb = a["embed"], b["embed"]
    if ea["vecs"] and eb["vecs"]:
        cs = [cosine(x, y) for x, y in zip(ea["vecs"], eb["vecs"])]
        L.append(f"embeddings cosine A vs B: min {min(cs):.6f} mean {statistics.mean(cs):.6f} (n={len(cs)})")
    else:
        L.append(f"embeddings: A err={ea['error']} B err={eb['error']}")
    L.append(f"long embedding: A ok={ea['long_ok']} B ok={eb['long_ok']}"
             + (f" cosine {cosine(ea['long_vec'], eb['long_vec']):.6f}" if ea["long_vec"] and eb["long_vec"] else ""))
    for side, r in (("A", a), ("B", b)):
        s = r["speed_single"]
        L.append(f"speed {side}: load {r['load_s']} s; prompt {statistics.median(x['prompt_tps'] or 0 for x in s):.0f} tok/s; "
                 f"decode {statistics.median(x['decode_tps'] or 0 for x in s):.1f} tok/s; 4 concurrent: "
                 f"{r['speed_concurrent']['aggregate_tps']} tok/s aggregate ({r['speed_concurrent']['wall_s']} s)")
    return "\n".join(L)


if __name__ == "__main__":
    main()
