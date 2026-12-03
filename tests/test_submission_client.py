"""Exercise the agent's client without touching live registrations or submissions."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from runtimes.image.submit_and_wait import get_job, upload, wait_for_result

JOB_ID = "a" * 32
METADATA = {
    "description": "Synthetic test baseline.",
    "changes": "Initial export.",
    "hypothesis": "Verify the pipeline, not segmentation accuracy.",
}


class SubmissionClientTests(unittest.TestCase):
    def test_upload_once_retry_get_and_save_compact_result(self) -> None:
        requests = []
        replies = iter([
            httpx.Response(503),
            httpx.Response(200, json={"status": "cpu_evaluation"}),
            httpx.Response(200, json={"status": "completed", "result": {"iou": 0.8}}),
        ])

        def handle(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            self.assertEqual(request.headers["X-API-Key"], "private-test-key")
            if request.method == "POST":
                self.assertEqual(request.url.path, "/submit")
                self.assertIn(b"TFL3", request.read())
                self.assertIn(b'name="metadata"', request.read())
                self.assertIn(b"Synthetic test baseline.", request.read())
                return httpx.Response(202, json={"submission_id": JOB_ID, "status": "queued"})
            self.assertEqual(request.url.params["summary"], "true")
            return next(replies)

        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.tflite"
            model.write_bytes(b"\x00" * 4 + b"TFL3")
            output = Path(directory) / "results/job.json"
            transcript = io.StringIO()
            with httpx.Client(
                base_url="http://benchmark", transport=httpx.MockTransport(handle),
                headers={"X-API-Key": "private-test-key"},
            ) as client, patch("runtimes.image.submit_and_wait.time.sleep"), contextlib.redirect_stdout(transcript):
                queued = upload(client, model, "baseline", 320, 32, METADATA)
                code = wait_for_result(client, queued["submission_id"], output)
            self.assertEqual(code, 0)
            self.assertEqual([r.method for r in requests], ["POST", "GET", "GET", "GET"])
            saved = json.loads(output.read_text())
            self.assertEqual(saved["submission_id"], JOB_ID)
            self.assertEqual(saved["result"]["iou"], 0.8)
            self.assertNotIn("private-test-key", output.read_text() + transcript.getvalue())

    def test_uncertain_upload_is_not_retried(self) -> None:
        calls = []

        def handle(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            raise httpx.ReadTimeout("Response lost", request=request)

        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.tflite"
            model.write_bytes(b"\x00" * 4 + b"TFL3")
            with httpx.Client(
                base_url="http://benchmark", transport=httpx.MockTransport(handle),
            ) as client:
                with self.assertRaisesRegex(RuntimeError, "Upload outcome unknown"):
                    upload(client, model, "baseline", 320, 32, METADATA)
            self.assertEqual(len(calls), 1)

    def test_terminal_failure_stops_and_saves_error(self) -> None:
        for status in (
            "rejected", "resource_unavailable", "timed_out",
            "infrastructure_error", "interrupted",
        ):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "job.json"
                transport = httpx.MockTransport(
                    lambda request: httpx.Response(200, json={"status": status, "error": "reason"})
                )
                with httpx.Client(
                    base_url="http://benchmark", transport=transport,
                ) as client, contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(wait_for_result(client, JOB_ID, output), 1)
                self.assertEqual(json.loads(output.read_text())["error"], "reason")

    def test_deadline_preserves_submission_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "job.json"
            with httpx.Client(base_url="http://benchmark") as client, contextlib.redirect_stdout(io.StringIO()):
                code = wait_for_result(client, JOB_ID, output, wait_seconds=0)
            self.assertEqual(code, 124)
            saved = json.loads(output.read_text())
            self.assertEqual(saved["submission_id"], JOB_ID)
            self.assertIn("Polling deadline", saved["polling_error"])

    def test_auth_failure_is_not_retried(self) -> None:
        calls = []

        def handle(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            return httpx.Response(401)

        with httpx.Client(
            base_url="http://benchmark", transport=httpx.MockTransport(handle),
        ) as client:
            with self.assertRaises(httpx.HTTPStatusError):
                get_job(client, JOB_ID, float("inf"))
        self.assertEqual(len(calls), 1)

    def test_redirect_is_not_followed_or_retried(self) -> None:
        calls = []

        def handle(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            return httpx.Response(307, headers={"Location": "https://another-host/job"})

        with httpx.Client(
            base_url="http://benchmark", transport=httpx.MockTransport(handle),
            follow_redirects=False,
        ) as client:
            with self.assertRaises(httpx.HTTPStatusError):
                get_job(client, JOB_ID, float("inf"))
        self.assertEqual(len(calls), 1)

    def test_full_report_is_fetched_once_without_summary(self) -> None:
        queries = []

        def handle(request: httpx.Request) -> httpx.Response:
            queries.append(dict(request.url.params))
            return httpx.Response(200, json={"status": "completed", "result": {"accuracy": {}}})

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "job.json"
            with httpx.Client(
                base_url="http://benchmark", transport=httpx.MockTransport(handle),
            ) as client, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(wait_for_result(client, JOB_ID, output, full_report=True), 0)
            self.assertEqual(queries, [{"summary": "true"}, {}])
            self.assertIn("accuracy", json.loads(output.read_text())["result"])

    def test_invalid_artifact_does_not_upload(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "bad.tflite"
            model.write_bytes(b"not a model")
            with httpx.Client(base_url="http://benchmark") as client:
                with self.assertRaisesRegex(ValueError, "TFLite"):
                    upload(client, model, "bad", 320, 32, METADATA)

    def test_invalid_metadata_does_not_upload(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.tflite"
            model.write_bytes(b"\x00" * 4 + b"TFL3")
            with httpx.Client(base_url="http://benchmark") as client:
                for metadata in ({}, {"description": " "}, []):
                    with self.assertRaisesRegex(ValueError, "Metadata"):
                        upload(client, model, "tests", 320, 32, metadata)


if __name__ == "__main__":
    unittest.main()
