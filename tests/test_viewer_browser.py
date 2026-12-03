"""Opt-in real-browser test: RUN_BROWSER_TESTS=1 uv run --with playwright ...

Uses an isolated SQLite database and a synthetic brightness model, never real
services, COCO data, agent credentials or leaderboard submissions.
"""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import tempfile
import threading
import time
import unittest
from unittest.mock import patch


@unittest.skipUnless(
    os.environ.get("RUN_BROWSER_TESTS") == "1" and shutil.which("chromium"),
    "Opt-in Chromium test; requires playwright and Internet for the browser runtime",
)
class ViewerBrowserTests(unittest.TestCase):
    def test_images_samples_and_webcam_run_only_in_browser(self):
        import flatbuffers
        import uvicorn
        from ai_edge_litert import schema_py_generated as schema
        from playwright.sync_api import sync_playwright

        from benchmark import server
        from tools.make_test_model import create

        async def idle():
            await asyncio.Event().wait()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset"
            (dataset / "annotations").mkdir(parents=True)
            (dataset / "annotations/instances_val2017.json").write_text("{}")
            job_id = "c" * 32
            data = root / "data"
            artifact = data / "submissions" / job_id / "model.tflite"
            create(artifact)
            # Add the explicit signature required by the benchmark contract.
            model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(artifact.read_bytes()))
            signature = schema.SignatureDefT()
            signature.signatureKey = b"serving_default"
            signature.subgraphIndex = 0
            inp, out = schema.TensorMapT(), schema.TensorMapT()
            inp.name, inp.tensorIndex = b"image", 0
            out.name, out.tensorIndex = b"mask", 4
            signature.inputs, signature.outputs = [inp], [out]
            model.signatureDefs = [signature]
            builder = flatbuffers.Builder(2048)
            builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
            artifact.write_bytes(builder.Output())
            # Optional read-only smoke test of an existing 320→32 artifact.
            # Always copy into this isolated fixture, never register/resubmit it.
            if os.environ.get("VIEWER_TEST_MODEL"):
                artifact.write_bytes(Path(os.environ["VIEWER_TEST_MODEL"]).read_bytes())
            with patch.multiple(
                server, DATA=data, DATASET=dataset, INVITE="i" * 40,
                PI_TOKEN="p" * 40, process_queue=idle,
            ):
                listener = socket.socket()
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
                app = uvicorn.Server(uvicorn.Config(server.app, log_level="error"))
                thread = threading.Thread(
                    target=app.run, kwargs={"sockets": [listener]}, daemon=True
                )
                thread.start()
                try:
                    deadline = time.monotonic() + 10
                    while not app.started:
                        if time.monotonic() > deadline:
                            self.fail("Isolated viewer failed to start")
                        time.sleep(0.05)
                    result = dict(
                        submission_id=job_id, iou=0.1, precision=0.2, fdr=0.8,
                        fps=100, model_size_bytes=artifact.stat().st_size,
                    )
                    with server.connect() as db:
                        db.execute("INSERT INTO agents VALUES (?,?,?,?)", ("test", "tests-browser", "hash", server.now()))
                        db.execute(
                            "INSERT INTO submissions "
                            "(id,agent_id,model_name,input_size,output_size,model_size_bytes,"
                            "model_sha256,status,created_at,updated_at,result_json,group_key) "
                            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                            (
                                job_id, "test", "tests-synthetic-brightness", 320, 32,
                                artifact.stat().st_size, hashlib.sha256(artifact.read_bytes()).hexdigest(),
                                "completed", server.now(), server.now(), json.dumps(result),
                                json.dumps([320, 32, "tests", 0.3, 0, "tests-Pi", "tests-runtime", 2]),
                            ),
                        )
                    with sync_playwright() as playwright:
                        browser = playwright.chromium.launch(
                            executable_path=shutil.which("chromium"), headless=True,
                            args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"],
                        )
                        context = browser.new_context(permissions=["camera"])
                        page = context.new_page()
                        errors = []
                        requests = []
                        page.on("pageerror", lambda error: errors.append(str(error)))
                        context.on("request", lambda request: requests.append((request.method, request.url)))
                        page.goto(f"http://127.0.0.1:{port}/view")
                        page.get_by_role("link", name="Try model", exact=True).click()
                        page.wait_for_url("**/view/try?submission=*")
                        page.locator("#status").wait_for()
                        page.wait_for_function(
                            "document.querySelector('#status').textContent.startsWith('Model ready') || "
                            "document.querySelector('#status').classList.contains('error')",
                            timeout=120000,
                        )
                        self.assertIn("Model ready", page.locator("#status").inner_text(), requests)
                        page.get_by_role("button", name="Sample: astronaut (person)", exact=True).click()
                        page.wait_for_function(
                            "document.querySelector('#status').textContent.startsWith('Browser WASM')",
                            timeout=30000,
                        )
                        page.get_by_role("button", name="Sample: coffee (negative)", exact=True).click()
                        page.wait_for_function(
                            "document.querySelector('#source-info').textContent.includes('coffee')",
                            timeout=30000,
                        )
                        page.locator("#images").set_input_files(
                            str(server.VIEWER / "samples/astronaut.jpg")
                        )
                        page.wait_for_function(
                            "document.querySelector('#source-info').textContent.startsWith('astronaut.jpg')",
                            timeout=30000,
                        )
                        page.get_by_role("button", name="Start webcam", exact=True).click()
                        page.wait_for_function(
                            "document.querySelector('#source-info').textContent.startsWith('Webcam')",
                            timeout=30000,
                        )
                        page.get_by_role("button", name="Stop webcam", exact=True).click()
                        self.assertTrue(page.get_by_role("button", name="Stop webcam", exact=True).is_disabled())
                        self.assertFalse(errors, errors)
                        self.assertTrue(all(method == "GET" for method, _ in requests), requests)
                        self.assertFalse(any(":8011" in url or "/submit" in url for _, url in requests))
                        browser.close()
                finally:
                    app.should_exit = True
                    thread.join(timeout=10)
                    listener.close()
