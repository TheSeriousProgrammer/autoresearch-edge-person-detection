"""Authenticated, single-worker Pi timing API with parent-enforced resource limits."""

import asyncio
import fcntl
import hmac
import json
import os
import signal
import sys
import tempfile
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile

TOKEN = os.environ.get("PI_BENCH_TOKEN", "")
THREADS = int(os.environ.get("PI_THREADS", "2"))
MAX_UPLOAD = 32 * 1024 * 1024
RSS_LIMIT = int(os.environ.get("PI_RSS_LIMIT_MIB", "256")) * 1024 * 1024
LOAD_TIMEOUT = 30
WARMUP_TIMEOUT = 20
TIMED_TIMEOUT = 120
COMPLETION_TIMEOUT = 5
OVERALL_TIMEOUT = LOAD_TIMEOUT + WARMUP_TIMEOUT + TIMED_TIMEOUT + 10
WATCHDOG_INTERVAL = 0.05
gate = asyncio.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if len(TOKEN) < 32:
        raise RuntimeError("Set PI_BENCH_TOKEN to a strong shared secret")
    if not 1 <= THREADS <= (os.cpu_count() or 1):
        raise RuntimeError("PI_THREADS must be between 1 and the available CPU count")
    lock = Path(".pi-server.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Another Pi server already owns the worker")
    yield
    lock.close()


app = FastAPI(title="Pi inference benchmark", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    return dict(
        ok=True,
        busy=gate.locked(),
        threads=THREADS,
        warmup_runs=10,
        timed_runs=100,
        warmup_deadline_seconds=20,
        timed_deadline_seconds=120,
        load_deadline_seconds=LOAD_TIMEOUT,
        rss_limit_mib=RSS_LIMIT // 1024**2,
    )


def process_memory(pid: int) -> tuple[int, int]:
    """Return resident and swapped worker memory in bytes (Linux reports KiB)."""
    status = Path(f"/proc/{pid}/status").read_text()
    values = {
        line.split(":")[0]: int(line.split()[1]) * 1024
        for line in status.splitlines()
        if line.startswith(("VmRSS:", "VmSwap:"))
    }
    return values.get("VmRSS", 0), values.get("VmSwap", 0)


async def monitor_worker(
    proc: asyncio.subprocess.Process, progress: Path, started: float
) -> int:
    """Enforce phase/wall/memory limits and return peak observed RSS in bytes."""
    phase_deadlines = {
        "loading": LOAD_TIMEOUT,
        "warmup": WARMUP_TIMEOUT,
        "timed": TIMED_TIMEOUT,
        "complete": COMPLETION_TIMEOUT,
    }
    peak_rss = 0
    while proc.returncode is None:
        phase = (
            json.loads(progress.read_text())
            if progress.exists()
            else {"phase": "loading", "since": started}
        )
        deadline = phase_deadlines[phase["phase"]]
        if time.monotonic() - phase["since"] > deadline:
            raise HTTPException(
                422, f"{phase['phase']} phase exceeded {deadline}-second deadline"
            )
        if time.monotonic() - started > OVERALL_TIMEOUT:
            raise HTTPException(422, "Overall worker deadline exceeded")
        try:
            rss, swap = process_memory(proc.pid)
            peak_rss = max(peak_rss, rss)
            if rss > RSS_LIMIT:
                raise HTTPException(422, "Worker exceeded memory limit")
            if swap > 0:
                raise HTTPException(422, "Worker swapped; timing is not accepted")
        except FileNotFoundError:
            # The worker can exit between checking returncode and reading /proc.
            pass
        await asyncio.sleep(WATCHDOG_INTERVAL)
    await proc.wait()
    return peak_rss


@app.post("/benchmark")
async def benchmark(
    model: UploadFile = File(...),
    input_size: int = Form(320),
    output_size: int = Form(32),
    x_benchmark_token: str = Header(""),
) -> dict[str, Any]:
    """Serialize upload/execution and always reap the disposable worker."""
    if not hmac.compare_digest(x_benchmark_token, TOKEN):
        raise HTTPException(401, "Invalid benchmark token")
    if not 1 <= output_size <= input_size <= 1024:
        raise HTTPException(422, "Require 1 <= output_size <= input_size <= 1024")
    if gate.locked():
        raise HTTPException(409, "Pi benchmark worker is busy")
    async with gate:
        with tempfile.TemporaryDirectory(prefix="pi-eval-") as directory:
            directory = Path(directory)
            path, progress, result = (
                directory / n for n in ("model.tflite", "progress.json", "result.json")
            )
            size = 0
            with path.open("wb") as dest:
                while chunk := await model.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_UPLOAD:
                        raise HTTPException(413, "Model exceeds 32 MiB")
                    dest.write(chunk)
            if size < 8 or path.read_bytes()[4:8] != b"TFL3":
                raise HTTPException(422, "Expected a TFLite FlatBuffer")
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
            # Do not expose service authentication secrets to model workers.
            env.pop("PI_BENCH_TOKEN", None)
            command = [
                sys.executable,
                str(Path(__file__).with_name("pi_worker.py")),
                "--model",
                str(path),
                "--progress",
                str(progress),
                "--result",
                str(result),
                "--input-size",
                str(input_size),
                "--output-size",
                str(output_size),
                "--threads",
                str(THREADS),
            ]
            started = time.monotonic()
            proc = None
            try:
                with (directory / "worker.log").open("wb") as log:
                    proc = await asyncio.create_subprocess_exec(
                        *command,
                        env=env,
                        stdout=log,
                        stderr=log,
                        start_new_session=True,
                    )
                    peak_rss = await monitor_worker(proc, progress, started)
                info = (
                    json.loads(result.read_text())
                    if result.exists()
                    else {"error": "Worker exited without a result"}
                )
                if proc.returncode != 0 or "error" in info:
                    raise HTTPException(422, info.get("error", "CPU worker failed"))
                info["peak_worker_rss_mib"] = peak_rss / 1024**2
                return info
            finally:
                if proc and proc.returncode is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    await proc.wait()
