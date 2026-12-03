"""Upload once, poll compact status, and save results without exposing credentials."""

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import httpx

# Legacy stages remain readable when resuming historical jobs on older servers.
ACTIVE = {"queued", "cpu_evaluation", "waiting_for_gpu", "gpu_evaluation", "pi_benchmark"}


def save_result(path: Path, job: dict[str, Any]) -> None:
    """Replace the result atomically so an interrupted write cannot truncate it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(job, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def upload(
    client: httpx.Client,
    model: Path,
    model_name: str,
    input_size: int,
    output_size: int,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Never retry POST: a lost response may already represent a queued job."""
    if not 1 <= output_size <= input_size <= 1024:
        raise ValueError("Require 1 <= output_size <= input_size <= 1024")
    if not isinstance(metadata, dict) or any(
        not isinstance(metadata.get(key), str) or not metadata[key].strip()
        for key in ("description", "changes", "hypothesis")
    ):
        raise ValueError("Metadata must contain nonempty description, changes and hypothesis")
    metadata_json = json.dumps(metadata, allow_nan=False)
    if len(metadata_json) > 20000:
        raise ValueError("Metadata exceeds the 20,000-character upload limit")
    if model.stat().st_size > 32 * 1024 * 1024:
        raise ValueError("Model exceeds the 32 MiB upload limit")
    with model.open("rb") as artifact:
        if artifact.read(8)[4:8] != b"TFL3":
            raise ValueError("Expected a TFLite FlatBuffer")
        artifact.seek(0)
        try:
            response = client.post(
                "/submit",
                data={
                    "model_name": model_name,
                    "input_size": input_size,
                    "output_size": output_size,
                    "metadata": metadata_json,
                },
                files={"model": (model.name, artifact, "application/octet-stream")},
                timeout=httpx.Timeout(120, connect=10),
            )
        except httpx.TransportError:
            raise RuntimeError(
                "Upload outcome unknown. Inspect GET /submissions before uploading again."
            ) from None
    response.raise_for_status()
    if response.status_code != 202:
        raise RuntimeError("Expected HTTP 202; inspect your submissions before retrying")
    return response.json()


def get_job(
    client: httpx.Client, submission_id: str, deadline: float, full: bool = False
) -> dict[str, Any]:
    """Retry only transient GET failures, within the overall polling deadline."""
    for attempt in range(3):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Polling deadline exceeded; the server job is not cancelled")
        try:
            response = client.get(
                f"/submissions/{submission_id}",
                params={} if full else {"summary": "true"},
                timeout=min(30, remaining),
            )
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as error:
            if error.response.status_code not in (408, 429, 500, 502, 503, 504):
                raise
            if attempt == 2:
                raise
        except httpx.TransportError:
            if attempt == 2:
                raise
        time.sleep(min(2 ** attempt, max(0, deadline - time.monotonic())))
    raise RuntimeError("Unreachable retry state")


def wait_for_result(
    client: httpx.Client,
    submission_id: str,
    output: Path,
    wait_seconds: float = 7200,
    poll_seconds: float = 15,
    full_report: bool = False,
) -> int:
    """Persist the ID first; interrupted or expired waits can resume without POST."""
    deadline = time.monotonic() + wait_seconds
    job: dict[str, Any] = {"submission_id": submission_id, "status": "unknown"}
    save_result(output, job)
    previous = None
    try:
        while True:
            job = get_job(client, submission_id, deadline)
            job.setdefault("submission_id", submission_id)
            save_result(output, job)
            status = job["status"]
            if status != previous:
                print(f"{submission_id}: {status}", flush=True)
                previous = status
            if status not in ACTIVE:
                if full_report:
                    # Save the large report to disk, never dump it into agent context.
                    job = get_job(client, submission_id, deadline, full=True)
                    job.setdefault("submission_id", submission_id)
                    save_result(output, job)
                print(f"Result: {output}", flush=True)
                return 0 if status == "completed" else 1
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Polling deadline exceeded; the server job is not cancelled")
            time.sleep(min(poll_seconds, remaining))
    except (TimeoutError, httpx.HTTPError, KeyboardInterrupt) as error:
        # Preserve the last server status separately from a client-side failure.
        job["polling_error"] = "Interrupted" if isinstance(error, KeyboardInterrupt) else str(error)
        save_result(output, job)
        print(f"Saved: {output}. Resume with --submission-id {submission_id}", flush=True)
        if isinstance(error, KeyboardInterrupt):
            return 130
        return 124 if isinstance(error, TimeoutError) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path)
    source.add_argument("--submission-id")
    parser.add_argument("--model-name")
    parser.add_argument("--metadata", type=Path, help="Experiment JSON; required for a new upload")
    parser.add_argument("--input-size", type=int, default=320)
    parser.add_argument("--output-size", type=int, default=32)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--wait-seconds", type=float, default=7200)
    parser.add_argument("--poll-seconds", type=float, default=15)
    parser.add_argument("--full-report", action="store_true")
    args = parser.parse_args()
    if (
        not math.isfinite(args.wait_seconds)
        or not math.isfinite(args.poll_seconds)
        or args.wait_seconds <= 0
        or args.poll_seconds < 15
    ):
        parser.error("--wait-seconds must be positive and --poll-seconds must be >= 15")
    key = os.environ.get("BENCH_API_KEY")
    if not key:
        parser.error("Set BENCH_API_KEY or launch uv with --env-file /sandbox/work/.benchmark.env")
    if args.submission_id and not re.fullmatch(r"[0-9a-f]{32}", args.submission_id):
        parser.error("Invalid submission ID")
    if args.model and not args.metadata:
        parser.error("--metadata experiment.json is required with --model")
    if args.submission_id and args.metadata:
        parser.error("--metadata is only for new uploads, not polling an existing submission")
    metadata = None
    if args.metadata:
        if args.metadata.stat().st_size > 80000:
            parser.error("Metadata file exceeds 80,000 bytes")
        metadata = json.loads(args.metadata.read_text())
    base = os.environ.get("BENCH_API_URL", "http://172.27.124.111:8010").rstrip("/")
    # Never guess HTTPS or forward the API key to a redirect destination.
    with httpx.Client(
        base_url=base, headers={"X-API-Key": key},
        trust_env=False, follow_redirects=False,
    ) as client:
        submission_id = args.submission_id
        if args.model:
            queued = upload(
                client, args.model, args.model_name or args.model.stem,
                args.input_size, args.output_size, metadata,
            )
            submission_id = queued["submission_id"]
        output = args.output or Path("artifacts/submissions") / f"{submission_id}.json"
        return wait_for_result(
            client, submission_id, output, args.wait_seconds,
            args.poll_seconds, args.full_report,
        )


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, httpx.HTTPError) as error:
        print(f"Submission failed: {error}", file=sys.stderr)
        sys.exit(1)
