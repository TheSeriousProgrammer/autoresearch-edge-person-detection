"""Disposable CPU accuracy evaluation process. No API credentials are needed here."""

import argparse
import json
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from numpy.typing import NDArray
from PIL import Image

from benchmark.scoring import POLICY, ground_truth, prepare_image, score, summarize

Inference = Callable[[NDArray[np.uint8]], tuple[NDArray[np.bool_], float]]


def atomic_json(path: Path, obj: Mapping[str, Any]) -> None:
    """Publish complete JSON so the parent never reads a partially written file."""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, allow_nan=False))
    temp.replace(path)


def validate_details(
    input_detail: Mapping[str, Any],
    output_detail: Mapping[str, Any],
    input_size: int,
    output_size: int,
) -> None:
    """Validate raw tensor metadata; quantization never changes the I/O contract."""
    expected_input_shape = [1, input_size, input_size, 3]
    expected_output_shape = [1, output_size, output_size, 1]
    input_is_uint8 = np.dtype(input_detail["dtype"]) == np.dtype("uint8")
    output_is_uint8 = np.dtype(output_detail["dtype"]) == np.dtype("uint8")
    if not input_is_uint8 or list(input_detail["shape"]) != expected_input_shape:
        raise ValueError("Input must be uint8 RGB NHWC [1,input_size,input_size,3]")
    if not output_is_uint8 or list(output_detail["shape"]) != expected_output_shape:
        raise ValueError(
            "Output must be literal uint8 0/1 [1,output_size,output_size,1]"
        )


def binary_output(values: np.ndarray, output_size: int) -> NDArray[np.bool_]:
    """Validate literal 0/1 bytes, then reshape to a boolean scoring mask."""
    if values.dtype != np.uint8 or values.size != output_size**2 or np.any(values > 1):
        raise ValueError(
            "Model returned nonbinary output; require literal uint8 values 0 or 1"
        )
    return values.reshape(output_size, output_size).astype(bool)


def load_cpu_inference(args: argparse.Namespace) -> tuple[str, Inference]:
    """Use the same standard CPU interpreter API as the Pi timing worker."""
    model = Interpreter(model_path=str(args.model), num_threads=args.threads)
    inputs, outputs = model.get_input_details(), model.get_output_details()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("Model must have exactly one input and one output")
    validate_details(inputs[0], outputs[0], args.input_size, args.output_size)
    signatures = model.get_signature_list()
    if len(signatures) != 1:
        raise ValueError("Model must have exactly one signature")
    signature = next(iter(signatures))
    input_names = signatures[signature]["inputs"]
    output_names = signatures[signature]["outputs"]
    if len(input_names) != 1 or len(output_names) != 1:
        raise ValueError("Signature must have one input and one output")
    model.allocate_tensors()

    def infer(image: NDArray[np.uint8]) -> tuple[NDArray[np.bool_], float]:
        model.set_tensor(inputs[0]["index"], image)
        start = time.perf_counter_ns()
        model.invoke()
        latency_ms = (time.perf_counter_ns() - start) / 1e6
        output = model.get_tensor(outputs[0]["index"])
        return binary_output(output, args.output_size), latency_ms

    return signature, infer


def check_probe_outputs(infer: Inference, input_size: int) -> None:
    """Check simple extremes and seeded noise before reading the dataset."""
    rng = np.random.default_rng(2026)
    shape = (1, input_size, input_size, 3)
    for value in (
        np.zeros(shape, np.uint8),
        np.full(shape, 255, np.uint8),
        rng.integers(0, 256, shape, np.uint8),
    ):
        infer(value)


def load_validation_data(
    dataset: Path, limit: int
) -> tuple[list[dict[str, Any]], defaultdict[int, list[dict[str, Any]]]]:
    """Index person annotations but retain every image, including negatives."""
    data = json.loads((dataset / "annotations/instances_val2017.json").read_text())
    person_id = next(
        category["id"]
        for category in data["categories"]
        if category["name"] == "person"
    )
    annotations_by_image = defaultdict(list)
    for annotation in data["annotations"]:
        if annotation["category_id"] == person_id:
            annotations_by_image[annotation["image_id"]].append(annotation)
    images = sorted(data["images"], key=lambda image: image["id"])
    if limit:
        images = images[:limit]
    if not images:
        raise ValueError("No validation images")
    return images, annotations_by_image


def evaluate_images(
    args: argparse.Namespace,
    infer: Inference,
    images: Sequence[Mapping[str, Any]],
    annotations_by_image: Mapping[int, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[float]]:
    """Collect one score row and CPU invoke latency per validation image."""
    rows, timings = [], []
    for index, image_info in enumerate(images):
        with Image.open(args.dataset / "val2017" / image_info["file_name"]) as image:
            if image.size != (image_info["width"], image_info["height"]):
                raise ValueError(
                    f"Image dimensions mismatch: {image_info['file_name']}"
                )
            value = prepare_image(image, args.input_size)
        if index == 0:
            for _ in range(10):
                infer(value)
        prediction, latency_ms = infer(value)
        timings.append(latency_ms)
        target = ground_truth(
            annotations_by_image[image_info["id"]],
            image_info["width"],
            image_info["height"],
            args.input_size,
            args.output_size,
            args.threshold,
        )
        rows.append(
            dict(
                image_id=image_info["id"],
                file_name=image_info["file_name"],
                scores=score(prediction, target),
                gt_positive=bool(target.any()),
                # Keep the report field compatible; every cell now participates.
                valid_cells=int(target.size),
            )
        )
        if index == 0 or (index + 1) % 100 == 0 or index + 1 == len(images):
            atomic_json(
                args.progress,
                dict(phase="evaluating", evaluated=index + 1, total=len(images)),
            )
    return rows, timings


def run(args: argparse.Namespace) -> None:
    """Load, probe, evaluate, then publish the complete accuracy report."""
    started = time.monotonic()
    atomic_json(args.progress, dict(phase="loading", evaluated=0))
    signature, infer = load_cpu_inference(args)
    check_probe_outputs(infer, args.input_size)
    images, annotations_by_image = load_validation_data(args.dataset, args.limit)
    rows, timings = evaluate_images(args, infer, images, annotations_by_image)
    summary = summarize(rows)
    if summary["scorable"] == 0:
        raise ValueError("No scorable images")
    atomic_json(
        args.result,
        dict(
            policy=POLICY,
            gt_coverage_threshold=args.threshold,
            summary=summary,
            person_present=summarize([r for r in rows if r["gt_positive"]]),
            empty_gt=summarize([r for r in rows if not r["gt_positive"]]),
            images_evaluated=len(images),
            full_validation=args.limit == 0,
            runtime=dict(
                name="ai-edge-litert",
                version=version("ai-edge-litert"),
                device="cpu",
                delegate="default CPU/XNNPACK",
                threads=args.threads,
                signature=signature,
                note="Kernel precision follows the exported model; INT8 is not forced",
            ),
            cpu_timing=dict(
                median_ms=float(np.median(timings)),
                p95_ms=float(np.percentile(timings, 95)),
                scope="invoke only; excludes input copy, output read and preprocessing",
            ),
            elapsed_seconds=time.monotonic() - started,
            per_image=rows,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--input-size", type=int, default=320)
    p.add_argument("--output-size", type=int, default=32)
    p.add_argument("--threshold", type=float, default=0.3)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--progress", type=Path, required=True)
    p.add_argument("--result", type=Path, required=True)
    args = p.parse_args()
    try:
        run(args)
    except Exception as error:
        atomic_json(
            args.result, dict(error=str(error), error_type=type(error).__name__)
        )
        raise
