import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
from fastapi.testclient import TestClient

from benchmark import server
from benchmark.cpu_worker import binary_output, validate_details
from benchmark.scoring import coverage, crop_box, from_counts, ground_truth, score

TEST_METADATA = json.dumps({
    "description": "Synthetic artifact for API tests, not a trained person segmenter.",
    "changes": "Initial test baseline.",
    "hypothesis": "Exercise the API contract.",
})


class ScoringTests(unittest.TestCase):
    def test_empty_conventions(self):
        self.assertEqual(from_counts(0, 0, 0)["iou"], 1)
        self.assertEqual(from_counts(0, 0, 3)["iou"], 0)
        self.assertEqual(from_counts(0, 0, 3)["precision"], 1)
        self.assertEqual(from_counts(0, 4, 0)["fdr"], 1)
        self.assertEqual(from_counts(0, 4, 0)["precision"], 0)

    def test_normal_metrics(self):
        result = from_counts(5, 2, 3)
        self.assertEqual(result["iou"], 0.5)
        self.assertAlmostEqual(result["precision"], 5 / 7)
        self.assertAlmostEqual(result["fdr"], 2 / 7)

    def test_score_counts_every_cell(self) -> None:
        prediction = np.array([[True, True], [False, False]])
        target = np.array([[True, False], [True, False]])
        result = score(prediction, target)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 1))
        self.assertAlmostEqual(result["iou"], 1 / 3)

    def test_crop(self):
        self.assertEqual(crop_box(320, 240), (40, 0, 280, 240))
        self.assertEqual(crop_box(241, 320), (0, 39, 241, 280))

    def test_coverage(self):
        a = np.zeros((10, 10), bool)
        a[:3] = 1
        self.assertAlmostEqual(float(coverage(a, 1)[0, 0]), 0.3)
        self.assertFalse(coverage(np.zeros_like(a), 3).any())
        np.testing.assert_allclose(coverage(np.ones_like(a), 3), 1)

    def test_crowd_overlap(self) -> None:
        person = dict(id=1, segmentation=[[2, 1, 4, 1, 4, 3, 2, 3]], iscrowd=0)
        crowd = dict(id=2, segmentation=[[0, 0, 6, 0, 6, 4, 0, 4]], iscrowd=1)
        target = ground_truth([person, crowd], 6, 4, 4, 4)
        self.assertTrue(target.all())
        missed = score(np.zeros_like(target), target)
        self.assertEqual(missed["fn"], 16)
        self.assertEqual(missed["iou"], 0)
        self.assertEqual(score(target, target)["iou"], 1)

    def test_binary_output(self):
        self.assertFalse(binary_output(np.zeros(4, np.uint8), 2).any())
        with self.assertRaisesRegex(ValueError, "nonbinary"):
            binary_output(np.array([0, 1, 2, 0], np.uint8), 2)
        with self.assertRaisesRegex(ValueError, "nonbinary"):
            binary_output(np.zeros(4, np.float32), 2)

    def test_tensor_contract(self):
        inp = dict(dtype=np.uint8, shape=[1, 320, 320, 3])
        out = dict(dtype=np.uint8, shape=[1, 32, 32, 1])
        validate_details(inp, out, 320, 32)
        with self.assertRaises(ValueError):
            validate_details(inp, out, 160, 32)

    def test_pareto_and_ranking(self):
        entries = [
            dict(
                submission_id="good",
                iou=0.8,
                precision=0.9,
                fps=100,
                model_size_bytes=100,
            ),
            dict(
                submission_id="bad", iou=0.75, precision=0.8, fps=40, model_size_bytes=200
            ),
            dict(
                submission_id="fast",
                iou=0.76,
                precision=0.8,
                fps=200,
                model_size_bytes=100,
            ),
        ]
        result = {r["submission_id"]: r for r in server.rank_group(entries)}
        self.assertTrue(result["good"]["pareto"])
        self.assertTrue(result["fast"]["pareto"])
        self.assertFalse(result["bad"]["pareto"])
        self.assertEqual(result["bad"]["remaining_rank"], 1)
        self.assertAlmostEqual(result["good"]["score"], 0.8 * 0.9 + 0.5)


class APITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="benchmark-test-")
        root = Path(self.temp.name)
        (root / "dataset/annotations").mkdir(parents=True)
        (root / "dataset/annotations/instances_val2017.json").write_text("{}")

        async def idle_worker():
            await asyncio.Event().wait()

        self.run_queue = server.process_queue
        self.patches = patch.multiple(
            server,
            DATA=root / "data",
            DATASET=root / "dataset",
            INVITE="i" * 40,
            PI_TOKEN="p" * 40,
            process_queue=idle_worker,
        )
        self.patches.start()
        self.client_context = TestClient(server.app)
        self.client = self.client_context.__enter__()

    def tearDown(self):
        self.client_context.__exit__(None, None, None)
        self.patches.stop()
        self.temp.cleanup()

    def register(self, name):
        response = self.client.post(
            "/register",
            json=dict(agent_name=name),
            headers={"X-Invite-Secret": "i" * 40},
        )
        self.assertEqual(response.status_code, 201)
        return {"X-API-Key": response.json()["api_key"]}

    def test_health_reports_cpu_without_gpu_admission(self):
        health = self.client.get("/health").json()
        self.assertEqual(health["accuracy_backend"], "litert-cpu-v1")
        self.assertEqual(health["eval_threads"], server.EVAL_THREADS)
        self.assertNotIn("gpu_wait_seconds", health)
        self.assertNotIn("gpu_free_required_mib", health)

    def test_leaderboard_empty_state_and_dashboard_assets(self):
        response = self.client.get("/view")
        self.assertEqual(response.status_code, 200)
        self.assertIn("No completed models yet", response.text)
        self.assertIn("Completed models", response.text)
        self.assertIn("Registered agents", response.text)
        self.assertIn("/viewer-assets/leaderboard.css", response.text)
        self.assertEqual(self.client.get("/viewer-assets/leaderboard.css").status_code, 200)

    def test_metadata_required_and_invalid_context_rejected_before_artifact_creation(self):
        owner = self.register("tests-metadata")
        invalid = [
            None, "not json", "[]", "{}", json.dumps({
                **json.loads(TEST_METADATA), "description": "   ",
            }), json.dumps({
                **json.loads(TEST_METADATA), "description": "x" * 4001,
            }), json.dumps({
                **json.loads(TEST_METADATA), "unexpected": True,
            }),
        ]
        for metadata in invalid:
            data = {"model_name": "tests-invalid"}
            if metadata is not None:
                data["metadata"] = metadata
            response = self.client.post(
                "/submit", headers=owner, data=data,
                files={"model": ("test.tflite", b"\x00" * 4 + b"TFL3")},
            )
            self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual(list((server.DATA / "submissions").iterdir()), [])

    def test_experiment_lineage_cross_agent_comparisons_and_escaping(self):
        parent_owner, owner = self.register("teacher"), self.register("student")

        def submit(headers, metadata=TEST_METADATA):
            response = self.client.post(
                "/submit", headers=headers,
                data={"model_name": "tests-lineage", "metadata": metadata},
                files={"model": ("test.tflite", b"\x00" * 4 + b"TFL3")},
            )
            self.assertEqual(response.status_code, 202, response.text)
            return response.json()["submission_id"]

        group = json.dumps([320, 32, server.POLICY, 0.3, 0, "Pi", "LiteRT", 2])

        def complete(job_id, **metrics):
            result = dict(
                submission_id=job_id, iou=0.8, precision=0.8, fdr=0.2,
                fps=30, model_size_bytes=1000,
            )
            result.update(metrics)
            with server.connect() as db:
                db.execute(
                    "UPDATE submissions SET status='completed',result_json=?,group_key=? WHERE id=?",
                    (json.dumps(result), group, job_id),
                )

        parent = submit(parent_owner)
        complete(parent)
        context = {
            "description": "<script>alert('unsafe')</script>",
            "changes": "Distilled from a larger teacher, then W8A8 QAT.",
            "hypothesis": "Retain accuracy while reducing latency and size.",
            "parent_submission_ids": [parent],
            "local_evidence": "Held-out training split: IoU 0.82; not official.",
        }
        job_id = submit(owner, json.dumps(context))
        full = self.client.get(f"/submissions/{job_id}", headers=owner).json()
        self.assertEqual(full["metadata"], context)
        self.assertNotIn("metadata", self.client.get(
            f"/submissions/{job_id}?summary=true", headers=owner
        ).json())
        self.assertNotIn("metadata", self.client.get("/submissions", headers=owner).json()["items"][0])
        self.assertEqual(self.client.get(f"/view/experiments/{job_id}").status_code, 404)
        self.assertEqual(
            self.client.get(f"/experiments/{job_id}", headers=owner).status_code, 404
        )
        complete(job_id, iou=0.82, fps=40, model_size_bytes=800)
        detail = self.client.get(f"/view/experiments/{job_id}").json()
        self.assertEqual(self.client.get(f"/experiments/{job_id}").status_code, 401)
        self.assertEqual(
            self.client.get(f"/experiments/{job_id}", headers={"X-API-Key": "invalid"}).status_code,
            401,
        )
        self.assertEqual(
            self.client.get(f"/experiments/{job_id}", headers=parent_owner).status_code, 404
        )
        owned = self.client.get(f"/experiments/{job_id}", headers=owner)
        self.assertEqual(owned.status_code, 200)
        self.assertEqual(owned.json(), detail)
        self.assertEqual(
            self.client.get(f"/experiments/{parent}", headers=owner).status_code, 404
        )
        board = self.client.get("/leaderboard").json()
        self.assertNotIn("metadata", board["groups"][0]["entries"][0])
        self.assertNotIn("description", board["groups"][0]["entries"][0])
        self.assertNotIn("Distilled from", json.dumps(board))
        viewer = self.client.get("/view").text
        self.assertIn("&lt;script&gt;", viewer)
        self.assertNotIn("<script>alert", viewer)
        comparison = detail["parents"][0]
        self.assertEqual(comparison["relationship"], "dominates_parent")
        self.assertEqual(comparison["delta"]["model_size_bytes"], -200)
        self.assertEqual(comparison["agent_name"], "teacher")
        page = self.client.get(f"/view/submissions/{job_id}")
        self.assertIn("&lt;script&gt;", page.text)
        self.assertNotIn("<script>alert", page.text)
        self.assertIn(f"/view/submissions/{parent}", page.text)
        self.assertIn(f"/view/try?submission={parent}", page.text)
        self.assertIn("Current − parent", page.text)

        for updates, relationship in (
            ({"iou": 0.79, "fps": 50}, "tradeoff"),
            ({"iou": 0.7, "fps": 20, "model_size_bytes": 2000}, "dominated_by_parent"),
            ({}, "unchanged"),
        ):
            complete(job_id, **updates)
            self.assertEqual(
                self.client.get(f"/view/experiments/{job_id}").json()["parents"][0]["relationship"],
                relationship,
            )
        with server.connect() as db:
            db.execute("UPDATE submissions SET group_key='[160,32]' WHERE id=?", (job_id,))
        comparison = self.client.get(f"/view/experiments/{job_id}").json()["parents"][0]
        self.assertFalse(comparison["comparable"])
        self.assertIsNone(comparison["delta"])
        with server.connect() as db:
            db.execute("UPDATE submissions SET metadata_json=NULL WHERE id=?", (job_id,))
        legacy = self.client.get(f"/view/submissions/{job_id}")
        self.assertEqual(legacy.status_code, 200)
        self.assertIn("legacy submission", legacy.text)

    def test_parent_validation(self):
        owner = self.register("tests-parent")
        pending = self.client.post(
            "/submit", headers=owner,
            data={"model_name": "tests-parent", "metadata": TEST_METADATA},
            files={"model": ("test.tflite", b"\x00" * 4 + b"TFL3")},
        ).json()["submission_id"]
        for parents in (
            ["not-an-id"], ["f" * 32], [pending], [pending, pending],
            [f"{index:032x}" for index in range(6)],
        ):
            metadata = {**json.loads(TEST_METADATA), "parent_submission_ids": parents}
            response = self.client.post(
                "/submit", headers=owner,
                data={"model_name": "tests-child", "metadata": json.dumps(metadata)},
                files={"model": ("test.tflite", b"\x00" * 4 + b"TFL3")},
            )
            self.assertEqual(response.status_code, 422)
        with server.connect() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM submissions").fetchone()[0], 1)

    def test_browser_viewer_only_exposes_completed_artifacts(self):
        owner = self.register("viewer-test")
        submitted = self.client.post(
            "/submit", headers=owner, data={"model_name": "tests-viewer", "metadata": TEST_METADATA},
            files={"model": ("test.tflite", b"\x00" * 4 + b"TFL3")},
        ).json()
        job_id = submitted["submission_id"]
        for url in (f"/view/models/{job_id}", f"/view/artifacts/{job_id}"):
            self.assertEqual(self.client.get(url).status_code, 404)
        with server.connect() as db:
            db.execute("UPDATE submissions SET status='completed' WHERE id=?", (job_id,))
        meta = self.client.get(f"/view/models/{job_id}").json()
        self.assertEqual(meta["input_size"], 320)
        self.assertEqual(meta["artifact_url"], f"/view/artifacts/{job_id}")
        self.assertNotIn("agent_id", meta)
        self.assertNotIn("result_json", meta)
        artifact = self.client.get(meta["artifact_url"])
        self.assertEqual(artifact.content, b"\x00" * 4 + b"TFL3")
        self.assertEqual(artifact.headers["x-content-type-options"], "nosniff")
        for job_id in ("missing", "a" * 32, "..invalid"):
            self.assertEqual(self.client.get(f"/view/models/{job_id}").status_code, 404)
        page = self.client.get("/view/try")
        self.assertEqual(page.status_code, 200)
        self.assertIn("Try model", page.text)
        self.assertNotIn('http-equiv="refresh"', page.text)
        self.assertEqual(self.client.get("/viewer-assets/viewer.mjs").status_code, 200)
        self.assertEqual(
            self.client.get("/viewer-assets/samples/astronaut.jpg").headers["content-type"],
            "image/jpeg",
        )
        self.assertEqual(self.client.get("/viewer-assets/../server.py").status_code, 404)

    def test_queue_evaluates_on_cpu_without_gpu_wait_and_keeps_group(self):
        owner = self.register("cpu-test")
        submitted = self.client.post(
            "/submit", headers=owner, data={"model_name": "tests-cpu", "metadata": TEST_METADATA},
            files={"model": ("test.tflite", b"\x00" * 4 + b"TFL3")},
        ).json()
        accuracy = {"summary": {"mean": {"iou": 0.8, "precision": 0.9, "fdr": 0.1}}}
        speed = {"fps": 30, "hardware": "Pi", "runtime": "LiteRT", "threads": 2}
        states = []
        original_update = server.update

        async def exercise():
            completed = asyncio.Event()

            def record(job_id, **values):
                original_update(job_id, **values)
                if "status" in values:
                    states.append(values["status"])
                if values.get("status") == "completed":
                    completed.set()

            with patch.object(server, "evaluate", new_callable=AsyncMock, return_value=accuracy) as evaluate:
                with patch.object(server, "benchmark_on_pi", new_callable=AsyncMock, return_value=speed):
                    with patch.object(server, "update", side_effect=record):
                        task = asyncio.create_task(self.run_queue())
                        try:
                            await asyncio.wait_for(completed.wait(), 2)
                        finally:
                            task.cancel()
                            try:
                                await task
                            except asyncio.CancelledError:
                                pass
                evaluate.assert_awaited_once()

        asyncio.run(exercise())
        self.assertEqual(states, ["cpu_evaluation", "pi_benchmark", "completed"])
        with server.connect() as db:
            row = db.execute(
                "SELECT * FROM submissions WHERE id=?", (submitted["submission_id"],)
            ).fetchone()
        self.assertEqual(json.loads(row["group_key"]), [
            320, 32, server.POLICY, server.THRESHOLD, server.LIMIT, "Pi", "LiteRT", 2,
        ])

    def test_whoami(self) -> None:
        self.assertEqual(self.client.get("/whoami").status_code, 401)
        self.assertEqual(
            self.client.get("/whoami", headers={"X-API-Key": "invalid"}).status_code,
            401,
        )
        owner, other = self.register("owner"), self.register("other")
        response = self.client.get("/whoami", headers=owner)
        self.assertEqual(response.status_code, 200)
        identity = response.json()
        self.assertEqual(set(identity), {"agent_id", "agent_name"})
        self.assertEqual(identity["agent_name"], "owner")
        other_identity = self.client.get("/whoami", headers=other).json()
        self.assertEqual(other_identity["agent_name"], "other")
        self.assertNotEqual(identity["agent_id"], other_identity["agent_id"])
        with server.connect() as db:
            db.execute("DELETE FROM agents WHERE id=?", (identity["agent_id"],))
        self.assertEqual(self.client.get("/whoami", headers=owner).status_code, 401)

    def test_submission_pages_are_compact_and_owner_scoped(self) -> None:
        owner, other = self.register("owner"), self.register("other")
        ids = []
        for index, headers in enumerate((owner, owner, owner, other)):
            response = self.client.post(
                "/submit",
                headers=headers,
                data=dict(model_name=f"model-{index}", metadata=TEST_METADATA),
                files={"model": ("test.tflite", b"\x00" * 4 + b"TFL3")},
            )
            self.assertEqual(response.status_code, 202)
            submission_id = response.json()["submission_id"]
            ids.append(submission_id)
            result = dict(
                iou=0.8, precision=0.9, fdr=0.1, fps=25, model_size_bytes=8,
                accuracy={"details": "full accuracy report"},
                pi={"details": "full Pi report"},
            )
            with server.connect() as db:
                db.execute(
                    "UPDATE submissions SET created_at=?,result_json=?,progress_json=? WHERE id=?",
                    (
                        f"2026-01-01T00:00:0{index}",
                        json.dumps(result),
                        json.dumps({"evaluated": 100}),
                        submission_id,
                    ),
                )
        self.assertEqual(self.client.get("/submissions").status_code, 401)
        self.assertEqual(
            self.client.get("/submissions", headers={"X-API-Key": "invalid"}).status_code,
            401,
        )
        first = self.client.get(
            "/submissions", headers=owner, params={"page_size": 2}
        ).json()
        self.assertEqual(first["total"], 3)
        self.assertEqual(first["next_page"], 2)
        self.assertEqual(
            [item["submission_id"] for item in first["items"]], [ids[2], ids[1]]
        )
        self.assertEqual(set(first["items"][0]["result"]), {
            "iou", "precision", "fdr", "fps", "model_size_bytes",
        })
        second = self.client.get(
            "/submissions", headers=owner, params={"page": 2, "page_size": 2}
        ).json()
        self.assertEqual([item["submission_id"] for item in second["items"]], [ids[0]])
        self.assertIsNone(second["next_page"])
        beyond = self.client.get(
            "/submissions", headers=owner, params={"page": 3, "page_size": 2}
        ).json()
        self.assertEqual(beyond["items"], [])
        self.assertIsNone(beyond["next_page"])
        self.assertEqual(self.client.get("/submissions", headers=other).json()["total"], 1)
        for params in (
            {"page": 0}, {"page": 1_000_001},
            {"page_size": 0}, {"page_size": 51},
        ):
            self.assertEqual(
                self.client.get("/submissions", headers=owner, params=params).status_code,
                422,
            )
        url = f"/submissions/{ids[0]}"
        brief = self.client.get(url, headers=owner, params={"summary": True}).json()
        self.assertEqual(brief["progress"], {"evaluated": 100})
        self.assertNotIn("accuracy", brief["result"])
        self.assertNotIn("pi", brief["result"])
        full = self.client.get(url, headers=owner).json()
        self.assertIn("accuracy", full["result"])
        self.assertIn("pi", full["result"])
        self.assertEqual(
            self.client.get(url, headers=other, params={"summary": True}).status_code,
            404,
        )

    def test_leaderboard_exposes_frontier_qualification(self) -> None:
        owner = self.register("owner")
        other = self.register("other")
        for headers, name, iou, fps in (
            (owner, "qualified", 0.8, 120),
            (other, "qualified-fast", 0.78, 180),
            (owner, "below-gate", 0.75, 120),
        ):
            response = self.client.post(
                "/submit",
                headers=headers,
                data=dict(model_name=name, metadata=TEST_METADATA),
                files={"model": ("test.tflite", b"\x00" * 4 + b"TFL3")},
            )
            self.assertEqual(response.status_code, 202)
            submission_id = response.json()["submission_id"]
            result = dict(
                submission_id=submission_id,
                iou=iou,
                precision=0.9,
                fdr=0.1,
                fps=fps,
                model_size_bytes=8,
            )
            with server.connect() as db:
                db.execute(
                    "UPDATE submissions SET status='completed',result_json=?,group_key=? WHERE id=?",
                    (
                        json.dumps(result),
                        json.dumps([320, 32, "test", 0.3, 0, "Pi", "LiteRT", 2]),
                        submission_id,
                    ),
                )
        board = self.client.get("/leaderboard").json()
        entries = {
            entry["model_name"]: entry
            for entry in board["groups"][0]["entries"]
        }
        self.assertTrue(entries["qualified"]["frontier_eligible"])
        self.assertTrue(entries["qualified"]["pareto"])
        self.assertTrue(entries["qualified-fast"]["pareto"])
        self.assertFalse(entries["below-gate"]["frontier_eligible"])
        self.assertFalse(entries["below-gate"]["pareto"])
        self.assertEqual(entries["below-gate"]["frontier_failures"], ["IoU must be > 0.75"])
        page = self.client.get("/view")
        self.assertEqual(page.status_code, 200)
        self.assertIn("★ Frontier", page.text)
        self.assertIn("below-gate", page.text)
        self.assertIn("IoU must be &gt; 0.75", page.text)
        self.assertIn("Frontier share by agent", page.text)
        self.assertIn("1/2 (50%)", page.text)

    def test_auth_upload_ownership_and_queue(self):
        self.assertEqual(
            self.client.post("/register", json=dict(agent_name="x")).status_code, 401
        )
        owner, other = self.register("owner"), self.register("other")
        bad = self.client.post(
            "/submit",
            headers=owner,
            data=dict(model_name="bad", metadata=TEST_METADATA),
            files={"model": ("bad", b"not tflite")},
        )
        self.assertEqual(bad.status_code, 422)
        submitted = self.client.post(
            "/submit",
            headers=owner,
            data=dict(model_name="queued", metadata=TEST_METADATA),
            files={"model": ("test.tflite", b"\x00\x00\x00\x00TFL3test")},
        )
        self.assertEqual(submitted.status_code, 202)
        url = submitted.json()["status_url"]
        self.assertEqual(self.client.get(url, headers=other).status_code, 404)
        self.assertEqual(self.client.get(url, headers=owner).json()["status"], "queued")
        self.assertEqual(self.client.get("/view").status_code, 200)
        board = self.client.get("/leaderboard").json()
        self.assertEqual(board["groups"], [])
        self.assertEqual(board["frontier_requirements"]["model_size_bytes_lt"], 1_000_000)

    def test_size_shape_and_duplicate_registration(self):
        owner = self.register("owner")
        self.assertEqual(
            self.client.post(
                "/register",
                json=dict(agent_name="owner"),
                headers={"X-Invite-Secret": "i" * 40},
            ).status_code,
            409,
        )
        response = self.client.post(
            "/submit",
            headers=owner,
            data=dict(model_name="bad", input_size=32, output_size=320, metadata=TEST_METADATA),
            files={"model": ("test.tflite", b"\x00" * 4 + b"TFL3")},
        )
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
