"""Model lab: a local web page of the model architectures, their losses and their scores.

It reads model/configs/*.json, data/runs/*/train.jsonl, data/results/*.parquet and the GIFT-Eval tables
of reports/tables on each change
(see app/state.py for the formats) and serves http://127.0.0.1:8765. The page polls the state,
so a training run shows live. The editor validates and saves configs to model/configs/<id>.json via
POST /api/configs so they can be launched directly with `uv run python -m model.train`.
/api/forecasts serves data/forecasts/sample_forecasts.json, or {}.

Usage: uv run python -m app [--port 8765]  (the next free port if 8765 is busy)
"""

import argparse
import contextlib
import hashlib
import json
import mimetypes
import re
import sys
import threading
import time
from dataclasses import asdict, dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd

from app.state import RunLog, build_state
from model.arch import describe

STATIC = (Path(__file__).parent / "static").resolve()
MAX_BODY = 1_000_000
VALID_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
# If the port is busy, try the next ones.
PORT_TRIES = 20
# Rebuild the state at least this often, so that a run that stopped no longer shows as live.
REFRESH_SECONDS = 30


@dataclass(frozen=True)
class Paths:
    configs: Path
    runs: Path
    results: Path
    tables: Path

    @property
    def gift_eval(self) -> Path:
        return self.tables / "gift_eval.csv"

    @property
    def gift_slices(self) -> Path:
        return self.tables / "gift_eval_slices.csv"

    def files(self) -> list[Path]:
        return sorted([
            *self.configs.glob("*.json"),
            *self.runs.glob("*/train.jsonl"),
            *self.results.glob("*.parquet"),
            *[path for path in (self.gift_eval, self.gift_slices) if path.exists()],
        ])


def read_inputs(
    paths: Paths,
) -> tuple[dict[str, str], dict[str, RunLog], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    configs = {path.stem: path.read_text() for path in sorted(paths.configs.glob("*.json"))}
    runs = {
        path.parent.name: RunLog(path.read_text(), path.stat().st_mtime) for path in paths.runs.glob("*/train.jsonl")
    }
    frames = [pd.read_parquet(path) for path in sorted(paths.results.glob("*.parquet"))]
    scores = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    gift_eval, slices = (
        pd.read_csv(path) if path.exists() else pd.DataFrame() for path in (paths.gift_eval, paths.gift_slices)
    )
    return configs, runs, scores, gift_eval, slices


class State:
    """The state JSON, rebuilt when an input file changes or after REFRESH_SECONDS."""

    def __init__(self, paths: Paths) -> None:
        self.paths = paths
        self.lock = threading.Lock()
        self.key: tuple[str, int] | None = None
        self.body = b""

    def current(self) -> bytes:
        now = time.time()
        stamps = [(str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in self.paths.files()]
        fingerprint = hashlib.sha1(repr(stamps).encode(), usedforsecurity=False).hexdigest()[:12]
        key = (fingerprint, int(now // REFRESH_SECONDS))
        with self.lock:
            if key != self.key:
                state = build_state(*read_inputs(self.paths), now=now)
                self.body = json.dumps({"version": f"{fingerprint}-{key[1]}", **state}).encode()
                self.key = key
            return self.body


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int, state: State, forecasts: Path) -> None:
        super().__init__(("127.0.0.1", port), Handler)
        self.state = state
        self.forecasts = forecasts
        self.hosts = {f"127.0.0.1:{self.server_port}", f"localhost:{self.server_port}"}


class Handler(BaseHTTPRequestHandler):
    server: Server

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        if isinstance(code, int) and code >= HTTPStatus.BAD_REQUEST:
            super().log_request(code, size)

    def send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def refuse(self, status: HTTPStatus, message: str) -> None:
        self.send(status, message.encode(), "text/plain; charset=utf-8")

    def host_allowed(self) -> bool:
        """Answer only requests sent to this server's own address, which blocks DNS rebinding."""
        return self.headers.get("Host") in self.server.hosts

    def do_GET(self) -> None:  # noqa: N802 - the http.server name
        if not self.host_allowed():
            return self.refuse(HTTPStatus.FORBIDDEN, "unknown host")
        path = urlsplit(self.path).path
        if path == "/api/state":
            return self.send(HTTPStatus.OK, self.server.state.current(), "application/json")
        if path == "/api/forecasts":
            forecasts = self.server.forecasts
            body = forecasts.read_bytes() if forecasts.is_file() else b"{}"
            return self.send(HTTPStatus.OK, body, "application/json")
        file = STATIC / ("index.html" if path == "/" else path.removeprefix("/static/"))
        if (path == "/" or path.startswith("/static/")) and file.resolve().is_relative_to(STATIC) and file.is_file():
            content_type = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
            return self.send(HTTPStatus.OK, file.read_bytes(), content_type)
        return self.refuse(HTTPStatus.NOT_FOUND, "not found")

    do_HEAD = do_GET  # noqa: N815 - the http.server name

    def do_POST(self) -> None:  # noqa: N802 - the http.server name
        if not self.host_allowed():
            return self.refuse(HTTPStatus.FORBIDDEN, "unknown host")
        path = urlsplit(self.path).path
        if path not in ("/api/describe", "/api/configs"):
            return self.refuse(HTTPStatus.NOT_FOUND, "not found")
        # A JSON content type makes a cross-site request send a CORS preflight, which this server never accepts.
        if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            return self.refuse(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send application/json")
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= MAX_BODY:
            return self.refuse(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "body too large or empty")
        try:
            payload = json.loads(self.rfile.read(length))
        except json.JSONDecodeError:
            return self.refuse(HTTPStatus.BAD_REQUEST, "invalid JSON")
        if not isinstance(payload, dict):
            return self.refuse(HTTPStatus.BAD_REQUEST, "send a JSON object")
        if path == "/api/describe":
            return self.send(HTTPStatus.OK, json.dumps(asdict(describe(payload))).encode(), "application/json")
        # POST /api/configs: validate and write model/configs/<id>.json so it can be launched with model.train.
        model_id = str(payload.get("id", "")).strip()
        config = payload.get("config")
        if not VALID_ID.match(model_id):
            return self.refuse(HTTPStatus.BAD_REQUEST, "invalid model id (use a-z, 0-9, -)")
        if not isinstance(config, dict):
            return self.refuse(HTTPStatus.BAD_REQUEST, "missing config object")
        desc = describe(config)
        if desc.errors:
            body = json.dumps({"errors": list(desc.errors)}).encode()
            return self.send(HTTPStatus.BAD_REQUEST, body, "application/json")
        configs_dir = self.server.state.paths.configs
        configs_dir.mkdir(parents=True, exist_ok=True)
        target = (configs_dir / f"{model_id}.json").resolve()
        if not target.is_relative_to(configs_dir.resolve()):
            return self.refuse(HTTPStatus.BAD_REQUEST, "invalid target path")
        target.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        rel_path = f"model/configs/{model_id}.json"
        out = {
            "id": model_id,
            "path": rel_path,
            "parameters": desc.parameters,
            "command": f"uv run python -m model.train {rel_path} --data data/gep",
        }
        return self.send(HTTPStatus.OK, json.dumps(out).encode(), "application/json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--configs", type=Path, default=Path("model/configs"))
    parser.add_argument("--runs", type=Path, default=Path("data/runs"))
    parser.add_argument("--results", type=Path, default=Path("data/results"))
    parser.add_argument("--tables", type=Path, default=Path("reports/tables"))
    parser.add_argument("--forecasts", type=Path, default=Path("data/forecasts/sample_forecasts.json"))
    args = parser.parse_args(argv)

    state = State(Paths(args.configs, args.runs, args.results, args.tables))
    state.current()
    server = None
    for port in range(args.port, args.port + PORT_TRIES):
        with contextlib.suppress(OSError):
            server = Server(port, state, args.forecasts)
            break
    if server is None:
        print(f"Ports {args.port} to {args.port + PORT_TRIES - 1} are busy. Pass another --port.", file=sys.stderr)
        return 1
    print(f"Model lab: http://127.0.0.1:{server.server_port}", file=sys.stderr)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
