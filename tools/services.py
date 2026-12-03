"""Start/stop/check the local evaluation server and remote Pi server without systemd."""

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


@dataclass(frozen=True)
class ServiceConfig:
    label: str
    root: Path
    port: int
    module: str
    marker: str
    logs: Path
    pid_file: Path
    env_file: Path
    uv_hint: Path


def service_config(pi: bool = False) -> ServiceConfig:
    """Build the configuration for either the remote Pi or local evaluator."""
    if pi:
        root = Path.home() / "Programming/pi-eval"
        return ServiceConfig(
            label="Pi",
            root=root,
            port=8011,
            module="pi_server:app",
            marker="warmup_runs",
            logs=root / "server.log",
            pid_file=root / "server.pid",
            env_file=root / ".env",
            uv_hint=Path.home() / ".local/bin/uv",
        )
    root = Path(__file__).resolve().parents[1]
    return ServiceConfig(
        label="Evaluator",
        root=root,
        port=8010,
        module="benchmark.server:app",
        marker="scoring_policy",
        logs=root / "data/service/gpu-server.log",
        pid_file=root / "data/service/gpu-server.pid",
        env_file=root / ".secrets/benchmark.env",
        uv_hint=Path(sys.executable).parent / "uv",
    )


def health(port: int, marker: str) -> dict[str, Any] | None:
    try:
        with build_opener(ProxyHandler({})).open(
            f"http://127.0.0.1:{port}/health", timeout=2
        ) as response:
            info = json.load(response)
        if marker not in info:
            raise RuntimeError(f"Port {port} belongs to a different service")
        return info
    except URLError:
        return None


def matching_pids(root: Path, module: str, port: int) -> list[int]:
    """Identify only this user's Python server with the exact module/cwd/port."""
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if (
                entry.stat().st_uid != os.getuid()
                or (entry / "cwd").resolve() != root.resolve()
            ):
                continue
            if not (entry / "exe").resolve().name.startswith("python"):
                continue
            args = (entry / "cmdline").read_bytes().decode().rstrip("\0").split("\0")
            if (
                module in args
                and "uvicorn" in args
                and "--port" in args
                and args[args.index("--port") + 1] == str(port)
            ):
                found.append(int(entry.name))
        except (OSError, ValueError):
            continue
    return found


def _resolve_uv(hint: Path) -> Path:
    if hint.is_file():
        return hint
    executable = shutil.which("uv")
    if not executable:
        raise RuntimeError("uv is not installed")
    return Path(executable)


def _status(cfg: ServiceConfig) -> int:
    running = health(cfg.port, cfg.marker) is not None
    print(
        f"{cfg.label}: {'running' if running else 'stopped'} (port {cfg.port})",
        flush=True,
    )
    return 0 if running else 1


def _stop(cfg: ServiceConfig) -> int:
    pids = matching_pids(cfg.root, cfg.module, cfg.port)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 15
    while matching_pids(cfg.root, cfg.module, cfg.port):
        if time.monotonic() > deadline:
            raise RuntimeError(
                f"{cfg.label} did not stop within 15 seconds; not forcing termination"
            )
        time.sleep(0.1)
    if not pids and health(cfg.port, cfg.marker):
        raise RuntimeError(
            f"{cfg.label} is reachable but not owned by this script's user/project; refusing to stop it"
        )
    cfg.pid_file.unlink(missing_ok=True)
    print(f"{cfg.label}: stopped", flush=True)
    return 0


def _start(cfg: ServiceConfig) -> int:
    if health(cfg.port, cfg.marker):
        print(f"{cfg.label}: already running (port {cfg.port})", flush=True)
        return 0
    if not cfg.root.is_dir():
        raise RuntimeError(f"{cfg.label} project not deployed at {cfg.root}")
    if not cfg.env_file.is_file():
        raise RuntimeError(f"Missing configuration: {cfg.env_file}")
    # Refuse a conflicting listener rather than spawning a doomed server.
    with socket.socket() as probe:
        probe.settimeout(1)
        if probe.connect_ex(("127.0.0.1", cfg.port)) == 0:
            raise RuntimeError(f"{cfg.label} port {cfg.port} is occupied but not healthy")
    uv = _resolve_uv(cfg.uv_hint)
    command = [
        str(uv),
        "run",
        "--locked",
        "--env-file",
        str(cfg.env_file),
        "python",
        "-m",
        "uvicorn",
        cfg.module,
        "--host",
        "0.0.0.0",
        "--port",
        str(cfg.port),
        "--workers",
        "1",
    ]
    cfg.logs.parent.mkdir(parents=True, exist_ok=True)
    with cfg.logs.open("ab") as log:
        proc = subprocess.Popen(
            command,
            cwd=cfg.root,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"),
        )
    cfg.pid_file.write_text(str(proc.pid) + "\n")
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"{cfg.label} exited during startup; see {cfg.logs}")
        if health(cfg.port, cfg.marker):
            print(f"{cfg.label}: started (port {cfg.port}); log: {cfg.logs}", flush=True)
            return 0
        time.sleep(0.2)
    proc.terminate()
    raise RuntimeError(
        f"{cfg.label} did not become healthy within 45 seconds; see {cfg.logs}"
    )


def manage(action: str, pi: bool = False) -> int:
    cfg = service_config(pi=pi)
    handlers = {"status": _status, "stop": _stop, "start": _start}
    return handlers[action](cfg)


def _hosted_pi_url(env_file: Path) -> str | None:
    """Return an HTTPS BENCH_PI_URL (e.g. Cloudflare Tunnel) when Pi is hosted remotely."""
    url = os.environ.get("BENCH_PI_URL", "").strip()
    if not url and env_file.is_file():
        for line in env_file.read_text().splitlines():
            stripped = line.strip()
            if stripped.startswith("BENCH_PI_URL="):
                url = stripped.split("=", 1)[1].strip().strip("\"'")
                break
    url = url.rstrip("/")
    return url if url.startswith("https://") else None


def _check_hosted_pi(url: str) -> int:
    import httpx

    try:
        response = httpx.get(f"{url}/health", timeout=10, trust_env=False)
        response.raise_for_status()
        info = response.json()
        if "warmup_runs" not in info:
            raise RuntimeError(f"{url} belongs to a different service")
        print(f"Pi: healthy ({url})", flush=True)
        return 0
    except httpx.HTTPError:
        print(f"Pi: unreachable ({url})", flush=True)
        return 1


def _run_remote(host: str, key: Path, action: str) -> int:
    """Execute this local process-control helper on the Pi without modifying remote source."""
    remote = [
        "ssh",
        "-i",
        str(key),
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ConnectTimeout=10",
        host,
        "python3",
        "-",
        action,
        "--on-pi",
    ]
    return subprocess.run(remote, input=Path(__file__).read_bytes(), timeout=70).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "stop", "status"))
    parser.add_argument("--on-pi", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    if args.on_pi:
        return manage(args.action, pi=True)
    hosted_url = _hosted_pi_url(service_config().env_file)
    local_only = args.local_only or os.environ.get("LOCAL_ONLY") == "1" or bool(hosted_url)
    if local_only:
        pi_code = (
            _check_hosted_pi(hosted_url)
            if hosted_url and args.action in ("start", "status")
            else 0
        )
        if pi_code and args.action == "start":
            return pi_code
        local_code = manage(args.action)
        if args.action == "start" and not (pi_code or local_code):
            print("Dashboard: http://localhost:8010/view", flush=True)
        return max(pi_code, local_code)
    host = os.environ.get("PI_SSH", "pi@192.168.1.5")
    key = Path(os.environ.get("SSH_KEY", ".secrets/hermepikey")).resolve()
    if args.action == "stop":
        local_code = manage("stop")
        pi_code = _run_remote(host, key, "stop")
    else:
        pi_code = _run_remote(host, key, args.action)
        if pi_code and args.action == "start":
            return pi_code
        local_code = manage(args.action)
    if args.action == "start" and not (pi_code or local_code):
        print("Dashboard: http://localhost:8010/view", flush=True)
    return max(pi_code, local_code)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"Service control failed: {error}", file=sys.stderr)
        sys.exit(1)
