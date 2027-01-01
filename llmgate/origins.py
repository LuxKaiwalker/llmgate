"""Which web pages may call the gateway, as Ollama decides it.

A browser tab on any website can send requests to 127.0.0.1:11434. Ollama refuses them unless the
page's Origin is on an allowlist (OLLAMA_ORIGINS plus localhost, 127.0.0.1, 0.0.0.0 on any port and
app/file/tauri/vscode pages), and, while it listens on loopback, refuses requests whose Host header is
not a local name, which stops DNS rebinding (a site re-pointing its own name at 127.0.0.1, so its
requests count as same-origin). Requests without an Origin header (curl, Python clients) pass.
"""
import ipaddress
import os
import socket

from aiohttp import web

_DEFAULT = [f"{scheme}://{host}{port}" for host in ("localhost", "127.0.0.1", "0.0.0.0")
            for scheme in ("http", "https") for port in ("", ":*")] + \
           ["app://*", "file://*", "tauri://*", "vscode-webview://*", "vscode-file://*"]


def allowed_origins(extra: list[str]) -> list[str]:
    env = [o.strip() for o in os.environ.get("OLLAMA_ORIGINS", "").split(",") if o.strip()]
    return env + list(extra) + _DEFAULT


def origin_ok(origin: str, patterns: list[str]) -> bool:
    for p in patterns:
        if p == "*":
            return True
        if "*" in p:
            pre, post = p.split("*", 1)
            if len(origin) >= len(pre) + len(post) and origin.startswith(pre) and origin.endswith(post):
                return True
        elif origin == p:
            return True
    return False


def host_ok(host: str) -> bool:
    """Ollama's allowedHostsMiddleware: local IPs and local names only."""
    if host.startswith("["):                      # [::1]:11434
        host = host[1:host.find("]")]
    elif host.count(":") == 1:
        host = host.rsplit(":", 1)[0]
    host = host.lower()
    try:
        a = ipaddress.ip_address(host)
        return a.is_loopback or a.is_private or a.is_unspecified or a.is_link_local
    except ValueError:
        pass
    return (host in ("", "localhost", socket.gethostname().lower())
            or host.endswith((".localhost", ".local", ".internal")))


def middleware(patterns: list[str], check_host: bool):
    @web.middleware
    async def guard(request: web.Request, handler):
        if check_host and not host_ok(request.host or ""):
            return web.json_response({"error": "host not allowed"}, status=403)
        origin = request.headers.get("Origin")
        if origin is None:
            return await handler(request)
        if not origin_ok(origin, patterns):
            return web.json_response({"error": "origin not allowed"}, status=403)
        cors = {"Access-Control-Allow-Origin": origin, "Vary": "Origin"}
        if request.method == "OPTIONS" and "Access-Control-Request-Method" in request.headers:
            cors.update({"Access-Control-Allow-Methods": "GET, POST, PUT, PATCH, DELETE, HEAD, OPTIONS",
                         "Access-Control-Allow-Headers":
                             request.headers.get("Access-Control-Request-Headers", "Content-Type, Authorization"),
                         "Access-Control-Max-Age": "43200"})
            return web.Response(status=204, headers=cors)
        request["cors"] = cors                    # added in on_prepare: streamed answers send headers early
        return await handler(request)
    return guard


async def on_prepare(request: web.Request, response: web.StreamResponse):
    if cors := request.get("cors"):
        response.headers.update(cors)


def is_loopback(listen_host: str) -> bool:
    try:
        return ipaddress.ip_address(listen_host).is_loopback
    except ValueError:
        return listen_host == "localhost"
