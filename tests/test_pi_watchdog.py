"""Exercise Pi API authentication and hard watchdogs without waiting 20 seconds."""

import asyncio
import importlib.util
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

spec = importlib.util.spec_from_file_location(
    "pi_server_test", Path(__file__).resolve().parents[1] / "pi-eval/pi_server.py"
)
pi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pi)


class PiWatchdogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="pi-watchdog-")
        self.cwd = Path.cwd()
        os.chdir(self.temp.name)
        self.patch = patch.multiple(pi, TOKEN="t" * 40, gate=asyncio.Lock())
        self.patch.start()
        self.ctx = TestClient(pi.app)
        self.client = self.ctx.__enter__()

    def tearDown(self):
        self.ctx.__exit__(None, None, None)
        self.patch.stop()
        os.chdir(self.cwd)
        self.temp.cleanup()

    def test_invalid_auth(self):
        response = self.client.post(
            "/benchmark", files={"model": ("x", b"\x00" * 4 + b"TFL3")}
        )
        self.assertEqual(response.status_code, 401)

    def test_warmup_deadline_kills_worker(self):
        real_spawn = asyncio.create_subprocess_exec
        processes = []

        async def fake_spawn(*command, **kwargs):
            progress = command[command.index("--progress") + 1]
            # Simulate a worker stuck inside invoke after exceeding its warmup deadline.
            script = (
                "import json,time,pathlib;"
                f"pathlib.Path({progress!r}).write_text(json.dumps(dict(phase='warmup',since=time.monotonic()-21)));"
                "time.sleep(60)"
            )
            proc = await real_spawn(sys.executable, "-c", script, **kwargs)
            processes.append(proc)
            return proc

        start = time.monotonic()
        with patch.object(pi.asyncio, "create_subprocess_exec", fake_spawn):
            response = self.client.post(
                "/benchmark",
                headers={"X-Benchmark-Token": "t" * 40},
                files={"model": ("x", b"\x00" * 4 + b"TFL3")},
            )
        self.assertEqual(response.status_code, 422)
        self.assertIn("warmup", response.json()["detail"])
        self.assertLess(time.monotonic() - start, 3)
        self.assertIsNotNone(processes[0].returncode)

    def test_swap_is_rejected_and_worker_killed(self):
        real_spawn = asyncio.create_subprocess_exec
        processes = []

        async def fake_spawn(*command, **kwargs):
            proc = await real_spawn(
                sys.executable, "-c", "import time;time.sleep(60)", **kwargs
            )
            processes.append(proc)
            return proc

        with (
            patch.object(pi.asyncio, "create_subprocess_exec", fake_spawn),
            patch.object(pi, "process_memory", return_value=(1024 * 1024, 4096)),
        ):
            response = self.client.post(
                "/benchmark",
                headers={"X-Benchmark-Token": "t" * 40},
                files={"model": ("x", b"\x00" * 4 + b"TFL3")},
            )
        self.assertEqual(response.status_code, 422)
        self.assertIn("swapped", response.json()["detail"])
        self.assertIsNotNone(processes[0].returncode)
