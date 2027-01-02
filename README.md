# llmgate

An Ollama-compatible gateway over llama.cpp's `llama-server`, with a llama.cpp build pinned and
tuned for one machine: an RTX 2080 Ti (11 GB, Turing, sm_75), a Ryzen 7 3800X (Zen 2, AVX2) and
32 GB of DDR4, running NixOS.

The point is control without breaking anything. Ollama runs llama.cpp underneath, but it does not
expose the parts of it that matter most on an 11 GB card: per-layer MoE expert offload
(`--n-cpu-moe`), one KV pool shared by parallel slots, speculative decoding, and the choice of
flash-attention path and KV-cache type. Running `llama-server` directly gives all of that, but every
client on this machine speaks Ollama's API, and some depend on how Ollama's scheduler behaves (a
GPU job that waits for the language model to leave VRAM after five idle minutes). llmgate keeps
that contract exactly, so no client changes:

- the same port (11434), the same model names (`gemma4:12b`, `nomic-embed-text`, ...), the same
  `/api/tags` capabilities, sampling defaults and system prompts as the Ollama models it replaces;
- the same weights: the GGUF files are Ollama's own blobs, copied and checksummed
  (`bin/import-ollama-models`), so any difference in output is the engine, not the file;
- Ollama's scheduling: a model loads on its first request and unloads after `keep_alive` idle
  (default 5 min, the latest request's value wins, `0` unloads right after, negative keeps it);
  idle models are evicted least-recently-used to make room; a model with requests in flight is never
  unloaded; and GPU memory held by any other process is never touched (what does not fit is left to
  llama-server's memory fit, which keeps the rest in system RAM, as Ollama does; when less than
  `fit_target_mb` + 256 MiB is free, the model runs on the CPU only, since even its compute buffers
  would not fit).

## What it translates

| Ollama API | goes to llama-server |
|---|---|
| `POST /api/chat` (stream or not, `format: "json"` or a JSON schema, `think`, images, tools) | `/v1/chat/completions` with `response_format`, `chat_template_kwargs`, image parts |
| `POST /api/generate` (system + prompt, images, `format`; `raw` and `suffix`) | as a chat, or `/completion` and `/infill` |
| empty prompt; `keep_alive: 0` | load; unload |
| `POST /api/embed` (normalised; `dimensions`; inputs over the context truncated by tokens unless `truncate: false`) | `/v1/embeddings`, `/tokenize`, `/detokenize` |
| `POST /api/embeddings` (legacy, unnormalised) | `/embedding` |
| `GET /api/tags`, `/api/ps`, `/api/version`, `POST /api/show`, `GET /` | answered by the gateway |
| `/v1/*` (OpenAI API) | passed through to the model's server, with the model's sampling defaults |
| `pull`, `push`, `create`, `copy`, `delete` | 501: models come from the config file |

Sampling options merge as Ollama's defaults, then the model's defaults, then the request's
`options`. Streaming is converted from server-sent events to Ollama's NDJSON, with Ollama's
timing fields (`prompt_eval_count`, `eval_duration`, ...) filled from llama-server's timings.
`GET /gateway/status` shows what is loaded, on which port and pid, and when it expires.

## Who may call it

- **Web pages:** like Ollama, the gateway refuses requests whose `Origin` is not localhost,
  127.0.0.1 or 0.0.0.0 (any port) or an app/file/tauri/vscode page. More origins come from `origins`
  in the config or `OLLAMA_ORIGINS`. While it listens on loopback it also refuses `Host` headers that
  are not local names, which stops DNS rebinding. Requests without an `Origin` (curl, Python) pass.
- **The llama-server ports:** each gateway start draws a random API key, passes it to its
  llama-servers in the environment (not on the command line, which any user can read) and sends it
  with every request. Other programs and web pages get 401 there; only `/health` stays open.

## Sharing the GPU with other jobs

On a machine where other GPU jobs (TTS renders, training, GPU browser tests) flock a shared lock
file while they run, set `gpu_lock` to that file. The gateway then takes part:

- it holds the lock while a model that needs it is loaded (`gpu_lock = false` per model exempts small
  ones, such as an embedding model, that fit next to any job);
- a request that arrives while another job holds the lock waits until that job is done;
- when another job waits for the lock, the gateway gives the GPU up between requests: new requests
  queue, the models unload once the running ones finish, and the gateway queues behind that job. It
  keeps the lock at least `gpu_lock_min_hold` (30 s) first, so two jobs that both give way do not
  hand the GPU back and forth on every request.

`quiet_hours = "22:00-07:00"` (local time) keeps batch GPU work for the day:

- when the window opens, the gateway takes the lock (behind whoever holds it then) and keeps it until
  the window closes, giving it to nobody, so batch jobs that flock it wait until morning. The one
  exception is the owner's job in the GPU queue [gpuq](https://github.com/LuxKaiwalker/gpuq): when
  gpuq has let an `owner`-class job in and it waits for the lock, the gateway hands the GPU over as it
  does by day, and takes the lock back once that job ends;
- requests to the gateway keep working all night, so interactive chat and embeddings are unaffected;
- clients mark batch requests with the header `X-LLMgate-Class: batch`; during the window those get
  503 with `Retry-After` set to the seconds until it closes.

`/gateway/status` shows who holds the lock and who waits for it (from `/proc/locks`), and whether
quiet hours are on.

## The llama.cpp build

`nix/llama-cpp.nix` overrides nixpkgs' `llama-cpp` (CUDA on) to an upstream build tag, compiled for
this hardware only:

- `CMAKE_CUDA_ARCHITECTURES=75`: Turing only, no PTX to JIT at load;
- `GGML_CUDA_FA_ALL_QUANTS=ON`: flash-attention kernels for every K/V cache type, so quantised KV
  caches keep the fast path;
- `GGML_NATIVE=OFF` with AVX/AVX2/FMA/F16C/BMI2 on, AVX-512 off, and `-march=znver2`: a
  reproducible build that still targets Zen 2 exactly;
- no web UI (the gateway is the only client), which also drops the npm build.

nixpkgs is pinned to the same revision as the running system, so CUDA matches the driver.

## Configuration

One TOML file (`config/llmgate.toml` is this machine's): gateway settings, then one table per
model with its GGUF (and vision projector), `llama-server` arguments, sampling defaults, system
prompt, capabilities, the VRAM it needs, and the `details` that `/api/tags` and `/api/show` report.
Each model gets its own `llama-server` process on its own port (`port_base` + n).

## Running

```sh
nix build .#llmgate            # the gateway plus the pinned llama-server, as one wrapper
result/bin/llmgate --config config/llmgate.toml [--port 11435]

nix develop .#test -c python -m pytest -q tests   # gateway tests against a fake llama-server; no GPU
```

On the machine it runs as a systemd service, with Ollama kept on another port as the rollback.

## Status

The gateway and its tests are done (34 tests, against a stand-in llama-server that echoes what it
receives). The A/B comparison against Ollama 0.40.3 on the real models (`bench/ab.py`: real client
requests replayed greedily on both sides) ran on 1 January 2027, on an RTX 2080 Ti next to a
desktop session:

| | Ollama | llmgate, first run | llmgate now |
|---|---|---|---|
| median seconds per structured request | 7.81 | 36.2 | 7.43 |
| decode through the API (tok/s) | 84.7 | 19.3 | 91.1 |
| 4 concurrent requests, aggregate (tok/s) | 78.5 | 36.0 | 84.2 |
| prompt processing (tok/s) | 6007 | | 6911 |
| tokens for a short structured answer | 13 | 18 | 13 |
| schema-valid answers | 12/12 | 12/12 | 12/12 |
| embedding cosine against Ollama's vectors | | ≥ 0.999994 | ≥ 0.999994 |
| vision answer | | different | identical |

What closed the gap, in order:

- **Memory fit.** llama-server keeps 1024 MiB free by default, which next to a desktop put 2 of
  gemma4's 48 layers on the CPU and cancelled the MTP draft's gain: `fit_target_mb = 512`. The
  gateway reads the GPU/CPU layer split from llama-server's log and warns when a model is not fully
  on the GPU.
- **Ollama's defaults.** Ollama 0.40.3 sends `repeat_penalty 1.0`; the gateway sent 1.1 (older
  Ollama). Any penalty runs llama.cpp's penalty sampler on the CPU for every drafted token:
  71 → 83 tok/s.
- **Bare JSON.** For `response_format`, llama-server's chat parser also accepts JSON inside a
  Markdown fence, and Gemma takes the fence. Requests with a `format` and no thinking, tools or
  images now go through the model's template and `/completion` with `json_schema`, as Ollama does.
- **Draft length.** A sweep (two prompts, greedy and sampled) found 2 drafted tokens 6–12 % faster
  than Ollama's 3 (84–90 against 76–83 tok/s directly on llama-server); 4 and 5 are slower, and q8_0
  KV caches gain nothing. Through the gateway, 2 drafted tokens give 91.1 tok/s against Ollama's 84.7
  (57 % of drafted tokens accepted, against 46 % with 3).

Greedy answers are identical in 4 of 12 cases: the two builds are different llama.cpp versions, and
long answers drift apart after a few hundred characters. The machine switched from Ollama to
llmgate on 1 January 2027; Ollama stayed on another port as a fallback and got no traffic.

Further tuning on the same machine (2 January 2027, directly on llama-server):

| Change | Result | Kept |
|---|---|---|
| q8_0 KV cache, Qwen 2.5 14B | 41 of 49 layers on the GPU instead of 36: 18 instead of 12 tok/s, same answers | yes |
| q8_0 KV cache, Qwen 2.5 7B | fully on the GPU either way: 416 MiB less, 4 % slower | no |
| `-ub 1024` (gemma4) | prompts 3–6 % faster, 250 MiB more VRAM | no |
| `-ub 2048` (gemma4) | 3 layers spill to the CPU: decoding 40 % slower | no |
| 2 slots (gemma4) | 2 layers spill: 68 instead of 91 tok/s, two clients 81 instead of 89 in total | no |
| `--cache-reuse 256` (Qwen) | no change: the prompt cache already reuses a shared system prompt | no |
| cold load (gemma4) | 9–13 s from disk, 4 s from the page cache | (swappiness) |

## Bigger models: experts in system RAM

Mixture-of-experts models larger than the card run with llama-server's memory fit, which keeps the
attention and shared weights on the GPU and moves expert tensors to system RAM (`--n-cpu-moe` by hand
was never faster). The gateway's load log says how much of a model sits in RAM.

| Model | Decode (tok/s) | Prompt (tok/s) | Load |
|---|---|---|---|
| gemma4:12b (dense, fully on the GPU) | 91 | ~1450 | 4–13 s |
| gemma4:26b (Gemma 4 26B-A4B, MTP draft) | 48 | 735 | 15 s |
| gpt-oss:20b | 62–64 | 1740 | 5–13 s |

Speaker attribution in novels (who says each line, hand-labelled excerpts: Pride and Prejudice 1–3,
A Scandal in Bohemia, Alice in Wonderland 7), the hardest structured task on this machine:

| Model | Pride and Prejudice | Scandal in Bohemia | Alice |
|---|---|---|---|
| gemma4:12b | 97.4 % | 93.8 % | 96.7 % |
| gemma4:26b | 98.3 % | 93.1 % | 96.7 % |
| gpt-oss:20b | 79.1 % | 62.7 % | 96.1 % |

So the bigger models stay available but are not the default. gpt-oss reasons before every answer
(`always_thinks = true`): its formatted answers stay on the chat endpoint, whose parser constrains
only the final answer; a grammar from the first token cut its reasoning off.

## Licence

MIT
