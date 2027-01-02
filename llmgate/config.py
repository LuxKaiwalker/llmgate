"""Gateway configuration: one TOML file, the models this machine serves and how llama-server runs them."""
from __future__ import annotations

import os
import pathlib
import re
import tomllib
from dataclasses import dataclass, field
from . import quiet


@dataclass
class ModelConfig:
    name: str                          # Ollama-style name clients send ("gemma4:12b", "nomic-embed-text:latest")
    gguf: pathlib.Path
    kind: str = "chat"                 # chat | embed
    mmproj: pathlib.Path | None = None
    draft: pathlib.Path | None = None  # draft model for speculative decoding (e.g. Gemma 4's MTP head)
    aliases: list[str] = field(default_factory=list)
    args: list[str] = field(default_factory=list)       # extra llama-server arguments
    defaults: dict = field(default_factory=dict)         # sampling defaults (Ollama's model "parameters")
    capabilities: list[str] = field(default_factory=list)
    vram_mb: int = 0                   # expected VRAM when fully offloaded (for eviction decisions)
    think_default: bool | None = None  # chat_template_kwargs.enable_thinking when a request sends no "think"
    always_thinks: bool = False        # reasons before every answer (gpt-oss): think false = low effort, formatted
                                       # answers stay on the chat endpoint, whose parser constrains the final part only
    system: str | None = None          # default system prompt (Ollama Modelfile SYSTEM), used when none is sent
    details: dict = field(default_factory=dict)          # /api/tags "details" (family, parameter_size, ...)
    gpu_lock: bool = True              # hold the shared GPU lock while loaded (off for small models that fit
                                       # next to any GPU job, so they never wait hours behind one)


@dataclass
class Config:
    listen_host: str = "127.0.0.1"
    listen_port: int = 11434
    llama_server: str = "llama-server"
    port_base: int = 11500
    default_keep_alive: float | None = 300.0  # seconds; Ollama's default (5m); None = keep loaded
    load_timeout: float = 600.0
    # VRAM llama-server's memory fit leaves free (-fitt). Its default of 1024 MiB moved 2 of gemma4's 48
    # layers to the CPU next to the desktop's ~1.7 GB, which costs MTP its whole gain (80 -> 56 tok/s).
    fit_target_mb: int = 512
    log_requests: bool = True
    # web pages allowed to call the gateway besides localhost/127.0.0.1/app pages (OLLAMA_ORIGINS adds more)
    origins: list[str] = field(default_factory=list)
    # the lock file this machine's GPU jobs flock while they run (None: the gateway ignores other jobs),
    # and how long the gateway keeps it at least before giving the GPU to a job waiting for it
    gpu_lock: pathlib.Path | None = None
    gpu_lock_min_hold: float = 30.0
    # nightly window (local time) in which the gateway keeps the GPU lock so batch GPU jobs wait, and
    # refuses requests marked as batch (see quiet.py); None = no quiet hours
    quiet_hours: tuple[int, int] | None = None
    models: dict[str, ModelConfig] = field(default_factory=dict)

    def resolve(self, name: str | None) -> ModelConfig | None:
        """Ollama name rules: "x" means "x:latest"; aliases also match."""
        if not name:
            return None
        n = canonical(name)
        for m in self.models.values():
            if n == m.name or n in m.aliases:
                return m
        return None


def canonical(name: str) -> str:
    name = name.strip()
    return name if ":" in name.split("/")[-1] else name + ":latest"


_DUR = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*(ms|s|m|h)?\s*$")


def parse_duration(v) -> float | None:
    """Ollama keep_alive: number = seconds; "5m", "1h", "30s", "0"; negative = forever (None = keep forever)."""
    if v is None or v == "":
        raise ValueError("empty duration")
    if isinstance(v, (int, float)):
        secs = float(v)
    else:
        m = _DUR.match(str(v))
        if not m:
            raise ValueError(f"bad duration {v!r}")
        secs = float(m.group(1)) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600, None: 1}[m.group(2)]
    return None if secs < 0 else secs


def load(path: str | pathlib.Path) -> Config:
    path = pathlib.Path(path)
    raw = tomllib.loads(path.read_text())
    g = raw.get("gateway", {})
    models_dir = pathlib.Path(g.get("models_dir", path.parent)).expanduser()
    cfg = Config(
        listen_host=g.get("host", "127.0.0.1"),
        listen_port=int(g.get("port", 11434)),
        llama_server=g.get("llama_server", "llama-server"),
        port_base=int(g.get("port_base", 11500)),
        default_keep_alive=parse_duration(g.get("keep_alive", "5m")),
        load_timeout=float(g.get("load_timeout", 600)),
        fit_target_mb=int(g.get("fit_target_mb", 512)),
        log_requests=bool(g.get("log_requests", True)),
        origins=list(g.get("origins", [])),
        gpu_lock=pathlib.Path(lock).expanduser() if (lock := os.environ.get("LLMGATE_GPU_LOCK")
                                                      or g.get("gpu_lock")) else None,
        gpu_lock_min_hold=parse_duration(g.get("gpu_lock_min_hold", "30s")) or 0.0,
        quiet_hours=quiet.parse(os.environ.get("LLMGATE_QUIET_HOURS", g.get("quiet_hours"))),
    )
    for name, m in raw.get("models", {}).items():
        cname = canonical(name)
        mm, dr = m.get("mmproj"), m.get("draft")
        cfg.models[cname] = ModelConfig(
            name=cname,
            gguf=(models_dir / m["gguf"]).expanduser(),
            kind=m.get("kind", "chat"),
            mmproj=(models_dir / mm).expanduser() if mm else None,
            draft=(models_dir / dr).expanduser() if dr else None,
            aliases=[canonical(a) for a in m.get("aliases", [])],
            args=[str(a) for a in m.get("args", [])],
            defaults=dict(m.get("defaults", {})),
            capabilities=list(m.get("capabilities", ["embedding"] if m.get("kind") == "embed" else ["completion"])),
            vram_mb=int(m.get("vram_mb", 0)),
            gpu_lock=bool(m.get("gpu_lock", True)),
            think_default=m.get("think_default"),
            always_thinks=bool(m.get("always_thinks", False)),
            system=m.get("system"),
            details=dict(m.get("details", {})),
        )
    return cfg
