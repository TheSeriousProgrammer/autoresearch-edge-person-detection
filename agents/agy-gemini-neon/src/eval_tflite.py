"""Verify TFLite compatibility gate, inspect W8A8 ops, benchmark local CPU FPS, and evaluate on dev_v1."""

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter

from metrics import compute_metrics

CACHE_DIR = Path("/sandbox/work/runs/cache")


def inspect_tflite(model_path: str) -> dict:
    """Inspect model size, signatures, IO specs, tensor dtypes, and op types."""
    size_bytes = os.path.getsize(model_path)
    interp = Interpreter(model_path=model_path, num_threads=2)
    interp.allocate_tensors()

    sigs = interp.get_signature_list()
    in_details = interp.get_input_details()
    out_details = interp.get_output_details()
    tensor_details = interp.get_tensor_details()

    dtype_counts = Counter(str(np.dtype(t["dtype"])) for t in tensor_details)
    op_details = interp._get_ops_details()
    op_counts = Counter(op["op_name"] for op in op_details)

    return {
        "size_bytes": size_bytes,
        "num_signatures": len(sigs),
        "signatures": sigs,
        "input_shape": [int(x) for x in in_details[0]["shape"]],
        "input_dtype": str(np.dtype(in_details[0]["dtype"])),
        "output_shape": [int(x) for x in out_details[0]["shape"]],
        "output_dtype": str(np.dtype(out_details[0]["dtype"])),
        "tensor_dtypes": dict(dtype_counts),
        "op_counts": dict(op_counts),
        "num_ops": len(op_details),
    }


def check_compatibility_gate(model_path: str, input_size: int = 320, output_size: int = 32) -> dict:
    """Run exact compatibility gate + local CPU speed benchmark (num_threads=2)."""
    interp = Interpreter(model_path=model_path, num_threads=2)
    interp.allocate_tensors()

    sigs = interp.get_signature_list()
    assert len(sigs) == 1, f"Expected 1 signature, got {len(sigs)}: {sigs}"
    in_list = interp.get_input_details()
    out_list = interp.get_output_details()
    assert len(in_list) == 1 and len(out_list) == 1, "Expected 1 input and 1 output"
    inp, out = in_list[0], out_list[0]
    assert inp["dtype"] == np.uint8 and list(inp["shape"]) == [1, input_size, input_size, 3], (
        f"Bad input spec: {inp['dtype']} {inp['shape']}"
    )
    assert out["dtype"] == np.uint8 and list(out["shape"]) == [1, output_size, output_size, 1], (
        f"Bad output spec: {out['dtype']} {out['shape']}"
    )

    rng = np.random.default_rng(2026)
    probes = [
        ("black", np.zeros((1, input_size, input_size, 3), np.uint8)),
        ("white", np.full((1, input_size, input_size, 3), 255, np.uint8)),
        ("rand", rng.integers(0, 256, (1, input_size, input_size, 3), np.uint8)),
    ]
    probe_means = {}
    for name, x in probes:
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        y = interp.get_tensor(out["index"])
        assert y.dtype == np.uint8, f"Output dtype {y.dtype} != uint8"
        assert y.max() <= 1, f"Output max {y.max()} > 1 on probe {name}"
        probe_means[name] = float(y.mean())

    # Local CPU timing (10 warmups + 100 timed)
    x_bench = probes[2][1]
    interp.set_tensor(inp["index"], x_bench)
    for _ in range(10):
        interp.invoke()
    t0 = time.perf_counter()
    for _ in range(100):
        interp.invoke()
    dt = time.perf_counter() - t0
    local_fps = 100.0 / dt

    return {
        "gate_passed": True,
        "probe_means": probe_means,
        "local_cpu_fps": float(local_fps),
        "local_cpu_ms": float(dt * 10.0),
    }


def eval_dev_tflite(model_path: str, limit: int = 0) -> dict:
    """Evaluate exported .tflite on local dev_v1 split."""
    dev_rgb = np.load(CACHE_DIR / "dev_images_320.npy", mmap_mode="r")
    dev_cov = np.load(CACHE_DIR / "dev_cov32.npy")
    n = len(dev_cov) if limit <= 0 else min(limit, len(dev_cov))

    interp = Interpreter(model_path=model_path, num_threads=2)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]

    preds = np.zeros((n, 32, 32), dtype=np.uint8)
    t0 = time.perf_counter()
    for i in range(n):
        x = np.expand_dims(dev_rgb[i], axis=0)
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        y = interp.get_tensor(out["index"])
        assert y.dtype == np.uint8 and y.max() <= 1, f"Invalid output on dev idx {i}"
        preds[i] = y[0, :, :, 0]
    dt = time.perf_counter() - t0

    gt = (dev_cov[:n] >= 30).astype(np.uint8)
    m = compute_metrics(preds, gt)
    m["eval_seconds"] = float(dt)
    m["eval_fps"] = float(n / dt)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=str)
    ap.add_argument("--no-dev", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json-out", type=str, default="")
    args = ap.parse_args()

    info = inspect_tflite(args.model)
    gate = check_compatibility_gate(args.model)
    res = {"model": args.model, "inspect": info, "gate": gate}
    if not args.no_dev:
        res["dev"] = eval_dev_tflite(args.model, limit=args.limit)

    print(json.dumps(res, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
