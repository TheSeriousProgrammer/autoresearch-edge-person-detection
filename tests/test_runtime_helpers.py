"""Unit tests for runtimes.launch and tools.services helpers."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from runtimes import launch
from tools import services


class LaunchHelperTests(unittest.TestCase):
    def test_env_has_matches_plain_and_exported_lines(self) -> None:
        text = "  export BENCH_API_KEY=abc\nNOUS_API_KEY =  # comment\nPLAIN=val\n"
        self.assertTrue(launch._env_has(text, "BENCH_API_KEY", nonempty=True))
        self.assertTrue(launch._env_has(text, "NOUS_API_KEY"))
        self.assertFalse(launch._env_has(text, "NOUS_API_KEY", nonempty=True))
        self.assertTrue(launch._env_has(text, "PLAIN", nonempty=True))
        self.assertFalse(launch._env_has(text, "MISSING"))

    def test_prepare_run_rejects_missing_and_invalid_envs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            ws.mkdir()
            auth = root / "auth.json"
            auth.write_text('{"ok": true}')
            env = root / "agent.env"

            # Missing env file
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                code = launch.main([
                    "prepare-run",
                    "--workspace", str(ws),
                    "--bench-env", str(env),
                    "--codex-auth", str(auth),
                    "--cli", "codex",
                ])
            self.assertEqual(code, 1)
            self.assertIn("Missing agent env", stderr.getvalue())

            # Missing BENCH_API_KEY
            env.write_text("OTHER=1\n")
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                code = launch.main([
                    "prepare-run",
                    "--workspace", str(ws),
                    "--bench-env", str(env),
                    "--codex-auth", str(auth),
                    "--cli", "codex",
                ])
            self.assertEqual(code, 1)
            self.assertIn("BENCH_API_KEY", stderr.getvalue())

            # Empty NOUS_API_KEY for opencode
            env.write_text("BENCH_API_KEY=ok\nNOUS_API_KEY=  \n")
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                code = launch.main([
                    "prepare-run",
                    "--workspace", str(ws),
                    "--bench-env", str(env),
                    "--codex-auth", str(auth),
                    "--cli", "opencode",
                ])
            self.assertEqual(code, 1)
            self.assertIn("NOUS_API_KEY", stderr.getvalue())

            # Unsupported CLI
            env.write_text("BENCH_API_KEY=ok\n")
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                code = launch.main([
                    "prepare-run",
                    "--workspace", str(ws),
                    "--bench-env", str(env),
                    "--codex-auth", str(auth),
                    "--cli", "unknown",
                ])
            self.assertEqual(code, 1)
            self.assertIn("run-autoresearch-codex", stderr.getvalue())

    def test_delete_if_exists_handles_not_found_and_errors(self) -> None:
        with mock.patch.object(
            launch.subprocess,
            "run",
            return_value=mock.Mock(returncode=1, stderr="sandbox not found\n"),
        ):
            self.assertEqual(
                launch.main(["delete-if-exists", "--gateway", "g", "--agent", "a"]),
                0,
            )

        stderr = io.StringIO()
        with (
            mock.patch.object(
                launch.subprocess,
                "run",
                return_value=mock.Mock(returncode=2, stderr="connection refused\n"),
            ),
            redirect_stderr(stderr),
        ):
            self.assertEqual(
                launch.main(["delete-if-exists", "--gateway", "g", "--agent", "a"]),
                2,
            )
        self.assertIn("connection refused", stderr.getvalue())


class ServicesHelperTests(unittest.TestCase):
    def test_service_config_for_local_and_pi(self) -> None:
        local = services.service_config(pi=False)
        pi = services.service_config(pi=True)
        self.assertEqual((local.label, local.port, local.module), ("Evaluator", 8010, "benchmark.server:app"))
        self.assertEqual((pi.label, pi.port, pi.module), ("Pi", 8011, "pi_server:app"))

    def test_manage_status_reports_running_and_stopped(self) -> None:
        out = io.StringIO()
        with mock.patch.object(services, "health", return_value={"scoring_policy": "v2"}), redirect_stdout(out):
            self.assertEqual(services.manage("status"), 0)
        self.assertIn("Evaluator: running (port 8010)", out.getvalue())

        out = io.StringIO()
        with mock.patch.object(services, "health", return_value=None), redirect_stdout(out):
            self.assertEqual(services.manage("status", pi=True), 1)
        self.assertIn("Pi: stopped (port 8011)", out.getvalue())

    def test_hosted_pi_url_detects_https_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / "benchmark.env"
            env.write_text("BENCH_PI_URL=https://pi-bench.chidha.dev/\n")
            with mock.patch.dict("os.environ", {}, clear=True):
                self.assertEqual(services._hosted_pi_url(env), "https://pi-bench.chidha.dev")
            env.write_text("BENCH_PI_URL=http://192.168.1.5:8011\n")
            with mock.patch.dict("os.environ", {}, clear=True):
                self.assertIsNone(services._hosted_pi_url(env))


if __name__ == "__main__":
    unittest.main()
