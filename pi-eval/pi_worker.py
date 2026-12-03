"""Single-model, disposable CPU worker; parent enforces wall/RSS/swap limits."""

import argparse
import json
import resource
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def write(path: Path, obj: Mapping[str, Any]) -> None:
    """Atomically publish worker progress/results to the watchdog process."""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, allow_nan=False))
    temp.replace(path)


def temperature_celsius() -> float | None:
    """Read the board sensor when available; missing sensors are not failures."""
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except OSError:
        return None


def run(args: argparse.Namespace) -> None:
    """Measure invocation only; input copies and output checks stay outside timers."""
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    # CPU accounting sums all threads, unlike the parent's wall-clock deadlines.
    cpu_budget = 180 * max(1, args.threads)
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_budget, cpu_budget + 5))
    write(args.progress, dict(phase="loading", since=time.monotonic()))
    # Imports remain inside the load phase so its deadline includes runtime startup.
    import platform
    from importlib.metadata import version

    import numpy as np
    from ai_edge_litert.interpreter import Interpreter

    model = Interpreter(model_path=str(args.model), num_threads=args.threads)
    inputs, outputs = model.get_input_details(), model.get_output_details()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("Expected exactly one input/output")
    input_detail, output_detail = inputs[0], outputs[0]
    expected_input_shape = [1, args.input_size, args.input_size, 3]
    expected_output_shape = [1, args.output_size, args.output_size, 1]
    if (
        input_detail["dtype"] != np.uint8
        or list(input_detail["shape"]) != expected_input_shape
    ):
        raise ValueError("Input must be uint8 NHWC RGB [1,H,W,3]")
    if (
        output_detail["dtype"] != np.uint8
        or list(output_detail["shape"]) != expected_output_shape
    ):
        raise ValueError("Output must be uint8 [1,H,W,1]")
    model.allocate_tensors()
    rng = np.random.default_rng(args.seed)
    shape = tuple(input_detail["shape"])

    def invoke() -> int:
        data = rng.integers(0, 256, shape, dtype=np.uint8)
        model.set_tensor(input_detail["index"], data)
        start = time.perf_counter_ns()
        model.invoke()
        elapsed_ns = time.perf_counter_ns() - start
        prediction = model.get_tensor(output_detail["index"])
        if np.any(prediction > 1):
            raise ValueError("Model output is not literal binary uint8")
        return elapsed_ns

    before = temperature_celsius()
    warmup_start = time.monotonic()
    write(args.progress, dict(phase="warmup", since=warmup_start))
    for _ in range(10):
        invoke()
        if time.monotonic() - warmup_start > 20:
            raise TimeoutError("10 warmups exceeded 20 seconds")
    warmup_seconds = time.monotonic() - warmup_start
    timed_start = time.monotonic()
    write(args.progress, dict(phase="timed", since=timed_start))
    invocation_times_ns = [invoke() for _ in range(100)]
    if time.monotonic() - timed_start > 120:
        raise TimeoutError("100 timed runs exceeded 120 seconds")
    invocation_times_ms = np.array(invocation_times_ns) / 1e6
    total_inference_seconds = sum(invocation_times_ns) / 1e9
    write(
        args.result,
        dict(
            fps=100 / total_inference_seconds,
            median_ms=float(np.median(invocation_times_ms)),
            p95_ms=float(np.percentile(invocation_times_ms, 95)),
            total_inference_seconds=total_inference_seconds,
            warmup_runs=10,
            timed_runs=100,
            threads=args.threads,
            seed=args.seed,
            warmup_seconds=warmup_seconds,
            timed_phase_seconds=time.monotonic() - timed_start,
            warmup_deadline_seconds=20,
            timed_deadline_seconds=120,
            runtime="ai-edge-litert " + version("ai-edge-litert"),
            delegate="default CPU/XNNPACK",
            hardware=Path("/proc/device-tree/model")
            .read_text()
            .replace("\x00", "")
            .strip()
            if Path("/proc/device-tree/model").exists()
            else platform.machine(),
            python=platform.python_version(),
            temperature_before_c=before,
            temperature_after_c=temperature_celsius(),
            input_size=args.input_size,
            output_size=args.output_size,
            timing_scope="invoke only; input generation/copy, output read, loading, warmups excluded",
            run_ms=invocation_times_ms.tolist(),
        ),
    )
    write(args.progress, dict(phase="complete", since=time.monotonic()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("model", "progress", "result"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--input-size", type=int, required=True)
    p.add_argument("--output-size", type=int, required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    try:
        run(args)
    except Exception as error:
        write(args.result, dict(error=str(error), error_type=type(error).__name__))
        raise
