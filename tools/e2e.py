"""Real API -> full COCO CPU eval -> Raspberry Pi timing -> leaderboard experiment."""

import argparse
import json
import os
import time
import uuid
from pathlib import Path

import httpx


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8010")
    p.add_argument("--model", type=Path, default=Path("data/test-brightness.tflite"))
    p.add_argument("--report", type=Path, default=Path("data/e2e-result.json"))
    a = p.parse_args()
    with httpx.Client(base_url=a.url, timeout=30, trust_env=False) as client:
        health = client.get("/health")
        health.raise_for_status()
        assert health.json()["full_validation"], (
            "E2E requires full validation, not a subset"
        )
        assert (
            client.post(
                "/register", json={"agent_name": "unauthorized-test"}
            ).status_code
            == 401
        )
        registered = client.post(
            "/register",
            json={"agent_name": "tests-" + uuid.uuid4().hex[:8]},
            headers={"X-Invite-Secret": os.environ["BENCH_INVITE_SECRET"]},
        )
        registered.raise_for_status()
        agent = registered.json()
        headers = {"X-API-Key": agent["api_key"]}
        # Save owner credentials privately for subsequent debugging, never in public result reports.
        private = Path(".secrets/e2e-agent.json")
        private.parent.mkdir(exist_ok=True)
        private.write_text(json.dumps(agent))
        private.chmod(0o600)
        with a.model.open("rb") as model:
            submitted = client.post(
                "/submit",
                headers=headers,
                data={
                    "model_name": "tests-synthetic-brightness",
                    "input_size": 320,
                    "output_size": 32,
                    "metadata": json.dumps({
                        "description": "Synthetic brightness model for pipeline testing, not a person segmenter.",
                        "changes": "Initial contract smoke-test baseline.",
                        "hypothesis": "Validates end-to-end submission and evaluation, not accuracy.",
                        "parent_submission_ids": [],
                    }),
                },
                files={"model": (a.model.name, model, "application/octet-stream")},
            )
        submitted.raise_for_status()
        submission_id = submitted.json()["submission_id"]
        print("Submission:", submission_id, flush=True)
        deadline, previous = time.monotonic() + 2700, None
        while time.monotonic() < deadline:
            response = client.get("/submissions/" + submission_id, headers=headers)
            response.raise_for_status()
            info = response.json()
            phase = info["status"]
            progress = info.get("progress") or {}
            marker = (phase, progress.get("evaluated", 0) // 500)
            if marker != previous:
                print("Status:", phase, progress, flush=True)
                previous = marker
            if phase == "completed":
                break
            if phase not in (
                "queued",
                "waiting_for_gpu",
                "gpu_evaluation",
                "cpu_evaluation",
                "pi_benchmark",
            ):
                raise RuntimeError(json.dumps(info, indent=2))
            time.sleep(2)
        else:
            raise TimeoutError("Submission did not finish")
        result = info["result"]
        assert result["accuracy"]["images_evaluated"] == 5000
        assert result["accuracy"]["full_validation"]
        assert result["accuracy"]["runtime"]["fully_accelerated"]
        assert result["pi"]["warmup_runs"] == 10
        assert result["pi"]["timed_runs"] == 100
        assert result["pi"]["warmup_seconds"] <= 20
        assert result["pi"]["timed_phase_seconds"] <= 120
        assert "Raspberry Pi 4" in result["pi"]["hardware"]
        assert (
            result["fps"] > 0 and result["model_size_bytes"] == a.model.stat().st_size
        )
        assert all(0 <= result[k] <= 1 for k in ("iou", "precision", "fdr"))
        # Search bounded pages; the synthetic model need not appear on page one.
        page, found = 1, False
        while page is not None and not found:
            board = client.get("/leaderboard", params={"page": page, "page_size": 50})
            board.raise_for_status()
            listing = board.json()
            found = any(
                entry["submission_id"] == submission_id
                for group in listing["groups"]
                for entry in group["entries"]
            )
            page = listing["next_page"]
        assert found
        assert client.get("/view").status_code == 200
        info["leaderboard_verified"] = True
        info["registration_auth_verified"] = True
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(info, indent=2) + "\n")
        print(
            json.dumps(
                dict(
                    submission_id=submission_id,
                    images=5000,
                    iou=result["iou"],
                    precision=result["precision"],
                    fdr=result["fdr"],
                    pi_fps=result["fps"],
                    pi_median_ms=result["pi"]["median_ms"],
                    pi_p95_ms=result["pi"]["p95_ms"],
                    model_size_bytes=result["model_size_bytes"],
                    report=str(a.report),
                ),
                indent=2,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
