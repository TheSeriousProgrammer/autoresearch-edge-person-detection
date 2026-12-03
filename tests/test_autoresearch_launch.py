"""Exercise the Make launcher with a fake CLI; never touch real sandboxes."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class AutoresearchLaunchTests(unittest.TestCase):
    def launch(self, phase="Ready", admin=False, opencode=False, repeat=False, nonempty=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bin").mkdir()
            (root / "auth.json").write_text('{"test":true}')
            (root / "agent.env").write_text(
                "BENCH_API_KEY=tests-dummy\n"
                + ("NOUS_API_KEY=tests-nous-private\n" if opencode else "")
                + ("BENCH_INVITE_SECRET=tests-admin\n" if admin else "")
            )
            (root / "coco/train2017").mkdir(parents=True)
            (root / "coco/annotations").mkdir()
            (root / "coco/annotations/instances_train2017.json").write_text("{}")
            workspace = root / "workspace"
            if nonempty:
                workspace.mkdir()
                (workspace / "existing-work.py").write_text("# preserve me\n")
            docker = root / "bin/docker"
            docker.write_text(
                f"#!{sys.executable}\n"
                "import json,os,sys\n"
                "from pathlib import Path\n"
                "a=sys.argv[1:]\n"
                "with open(os.environ['TEST_DOCKER_LOG'],'a') as f: f.write(json.dumps(a)+'\\n')\n"
                "sys.exit('Workspace initialization must not invoke Docker')\n"
            )
            docker.chmod(0o755)
            cli = root / "bin/openshell"
            cli.write_text(
                f"#!{sys.executable}\n"
                "import json,os,sys\n"
                "from pathlib import Path\n"
                "a=sys.argv[1:]\n"
                "with open(os.environ['TEST_LOG'],'a') as f: f.write(json.dumps(a)+'\\n')\n"
                "if 'delete' in a:\n"
                " phase=os.environ['TEST_PHASE']\n"
                " if phase in ('missing','unreachable'):\n"
                "  print('sandbox not found' if phase=='missing' else 'connection refused',file=sys.stderr)\n"
                "  sys.exit(1)\n"
            )
            cli.chmod(0o755)
            log = root / "calls.jsonl"
            result = subprocess.run(
                [
                    "make", "--no-print-directory",
                    "run-autoresearch-opencode" if opencode else "run-autoresearch-codex",
                    "AGENT=tests-custom-agent",
                    f"CODEX_AUTH={root / 'auth.json'}",
                    f"BENCH_ENV={root / 'agent.env'}",
                    f"WORKSPACE={workspace}",
                    f"COCO={root / 'coco'}", f"RUNTIME_STATE={root / 'runtime'}",
                ],
                cwd=ROOT, capture_output=True, text=True,
                env={
                    **os.environ, "PATH": f"{root / 'bin'}:{os.environ['PATH']}",
                    "TEST_LOG": str(log), "TEST_PHASE": phase,
                    "TEST_DOCKER_LOG": str(root / "docker.jsonl"),
                },
            )
            calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
            if result.returncode == 0:
                self.assertEqual((workspace / ".benchmark.env").stat().st_mode & 0o777, 0o600)
                if not opencode:
                    self.assertEqual((workspace / ".codex/auth.json").stat().st_mode & 0o777, 0o600)
                mounts = json.loads((root / "runtime/mounts.json").read_text())["docker"]["mounts"]
                self.assertEqual(mounts[0], {
                    "type": "bind", "source": str(workspace), "target": "/sandbox/work", "read_only": False,
                })
                self.assertFalse((workspace / ".venv").exists())
                self.assertFalse((workspace / ".runtime-ready").exists())
                ignored = subprocess.run(
                    ["git", "-C", str(workspace), "check-ignore", ".benchmark.env", ".codex/auth.json", ".venv/test"],
                    capture_output=True, text=True, check=True,
                )
                self.assertIn(".benchmark.env", ignored.stdout)
                self.assertIn(".codex/auth.json", ignored.stdout)
                self.assertIn(".venv/test", ignored.stdout)
                if repeat:
                    (workspace / "train.py").write_text("# committed research\n")
                    subprocess.run(["git", "-C", str(workspace), "add", "train.py"], check=True)
                    subprocess.run(["git", "-C", str(workspace), "commit", "-qm", "tests: candidate 001"], check=True)
                    (workspace / ".codex/auth.json").write_text("refreshed-private-token")
                    (root / "auth.json").unlink()
                    (root / "agent.env").unlink()
                    again = subprocess.run(
                        [
                            "make", "--no-print-directory", "run-autoresearch-codex",
                            "AGENT=tests-custom-agent", f"WORKSPACE={workspace}",
                            f"CODEX_AUTH={root / 'auth.json'}", f"BENCH_ENV={root / 'agent.env'}",
                            f"COCO={root / 'coco'}", f"RUNTIME_STATE={root / 'runtime'}",
                        ],
                        cwd=ROOT, capture_output=True, text=True,
                        env={
                            **os.environ, "PATH": f"{root / 'bin'}:{os.environ['PATH']}",
                            "TEST_LOG": str(log), "TEST_PHASE": phase,
                            "TEST_DOCKER_LOG": str(root / "docker.jsonl"),
                        },
                    )
                    self.assertEqual(again.returncode, 0, again.stderr)
                    self.assertEqual((workspace / ".codex/auth.json").read_text(), "refreshed-private-token")
                    history = subprocess.check_output(["git", "-C", str(workspace), "log", "--format=%s"], text=True)
                    self.assertIn("candidate 001", history)
                    self.assertFalse((root / "docker.jsonl").exists())
            if nonempty:
                self.assertEqual((workspace / "existing-work.py").read_text(), "# preserve me\n")
            self.assertNotIn("tests-dummy", result.stdout + result.stderr)
            self.assertNotIn("tests-admin", result.stdout + result.stderr)
            self.assertNotIn("tests-nous-private", result.stdout + result.stderr)
            return result, calls

    def test_existing_sandbox_recreated_and_codex_launched(self):
        result, calls = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("delete", calls[0])
        self.assertEqual(calls[0][-1], "tests-custom-agent")
        self.assertTrue(any("create" in call for call in calls))
        self.assertFalse(any("upload" in call for call in calls))
        launch = calls[-1]
        self.assertIn("tests-custom-agent", launch)
        self.assertIn("--tty", launch)
        self.assertIn("--no-daemon", launch)
        self.assertIn("--dangerously-bypass-approvals-and-sandbox", launch)
        self.assertIn("/sandbox/work/.benchmark.env", launch)
        self.assertIn("CODEX_HOME=/sandbox/work/.codex", launch)
        self.assertEqual(launch[launch.index("--project") + 1], "/sandbox")
        self.assertEqual(launch[launch.index("-C") + 1], "/sandbox/work")

    def test_missing_sandbox_created(self):
        result, calls = self.launch("missing")
        self.assertEqual(result.returncode, 0, result.stderr)
        create = next(call for call in calls if "create" in call)
        self.assertIn("tests-custom-agent", create)
        self.assertIn("--gpu", create)

    def test_stopped_sandbox_also_recreated(self):
        result, calls = self.launch("Stopped")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(any("delete" in call for call in calls))
        self.assertTrue(any("create" in call for call in calls))

    def test_connection_error_does_not_create_or_launch(self):
        result, calls = self.launch("unreachable")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(calls), 1)

    def test_admin_env_rejected_before_cli_access(self):
        result, calls = self.launch(admin=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(calls, [])

    def test_opencode_launch_uses_only_selected_agent_and_nous_credentials(self):
        result, calls = self.launch(opencode=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(calls[0][-1], "tests-custom-agent")
        uploads = [call for call in calls if "upload" in call]
        self.assertEqual(uploads, [])
        self.assertFalse(any("/sandbox/.codex/auth.json" in call for call in calls))
        self.assertTrue(all("tests-custom-agent" in call for call in uploads))
        launch = calls[-1]
        self.assertNotIn("/sandbox/.nous.env", launch)
        self.assertEqual(launch.count("--env-file"), 1)
        self.assertIn("OPENCODE_DISABLE_FREE_MODELS=1", launch)
        for arg in ("opencode", "--standalone", "--auto", "--prompt", "/sandbox/work/.benchmark.env"):
            self.assertIn(arg, launch)
        self.assertEqual(launch[launch.index("opencode") + 3], "/sandbox/work")

    def test_opencode_rejects_admin_env_before_deleting(self):
        result, calls = self.launch(admin=True, opencode=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(calls, [])

    def test_relaunch_preserves_git_history_and_refreshed_credentials(self):
        result, _ = self.launch(repeat=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_existing_research_is_preserved_when_initializing_git(self):
        result, calls = self.launch(nonempty=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(any("create" in call for call in calls))

    def test_agy_launch_defaults_agent_name_stages_auth_and_passes_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bin").mkdir()
            (root / "agy-token").write_text("tests-agy-oauth-private")
            (root / "agent.env").write_text("BENCH_API_KEY=tests-dummy\n")
            (root / "coco/train2017").mkdir(parents=True)
            (root / "coco/annotations").mkdir()
            (root / "coco/annotations/instances_train2017.json").write_text("{}")
            workspace = root / "workspace"
            cli = root / "bin/openshell"
            cli.write_text(
                f"#!{sys.executable}\n"
                "import json,os,sys\n"
                "with open(os.environ['TEST_LOG'],'a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')\n"
            )
            cli.chmod(0o755)
            log = root / "calls.jsonl"
            result = subprocess.run(
                [
                    "make", "--no-print-directory", "run-autoresearch-agy",
                    "AGY_MODEL=gemini-4-neon-high",
                    f"AGY_AUTH={root / 'agy-token'}",
                    f"BENCH_ENV={root / 'agent.env'}",
                    f"WORKSPACE={workspace}",
                    f"COCO={root / 'coco'}", f"RUNTIME_STATE={root / 'runtime'}",
                ],
                cwd=ROOT, capture_output=True, text=True,
                env={
                    **os.environ, "PATH": f"{root / 'bin'}:{os.environ['PATH']}",
                    "TEST_LOG": str(log),
                },
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual(calls[0][-1], "agy-gemini-neon")
            create = next(call for call in calls if "create" in call)
            self.assertIn("agy-gemini-neon", create)
            launch_call = calls[-1]
            self.assertIn("agy-gemini-neon", launch_call)
            self.assertIn("HOME=/sandbox/work", launch_call)
            self.assertIn("agy", launch_call)
            self.assertEqual(launch_call[launch_call.index("--model") + 1], "gemini-4-neon-high")
            self.assertIn("--dangerously-skip-permissions", launch_call)
            self.assertEqual(launch_call[launch_call.index("--mode") + 1], "auto")
            staged = workspace / ".gemini/antigravity-cli/antigravity-oauth-token"
            self.assertEqual(staged.stat().st_mode & 0o777, 0o600)
            ignored = subprocess.run(
                ["git", "-C", str(workspace), "check-ignore", ".gemini/antigravity-cli/antigravity-oauth-token"],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("antigravity-oauth-token", ignored.stdout)
            self.assertNotIn("tests-agy-oauth-private", result.stdout + result.stderr)
            self.assertNotIn("tests-dummy", result.stdout + result.stderr)

            # Verify RESUME=1 uses --continue instead of -i prompt
            resumed = subprocess.run(
                [
                    "make", "--no-print-directory", "run-autoresearch-agy",
                    "RESUME=1",
                    f"AGY_AUTH={root / 'agy-token'}",
                    f"BENCH_ENV={root / 'agent.env'}",
                    f"WORKSPACE={workspace}",
                    f"COCO={root / 'coco'}", f"RUNTIME_STATE={root / 'runtime'}",
                ],
                cwd=ROOT, capture_output=True, text=True,
                env={
                    **os.environ, "PATH": f"{root / 'bin'}:{os.environ['PATH']}",
                    "TEST_LOG": str(log),
                },
            )
            self.assertEqual(resumed.returncode, 0, resumed.stderr)
            resumed_launch = json.loads(log.read_text().splitlines()[-1])
            self.assertIn("--continue", resumed_launch)
            self.assertNotIn("-i", resumed_launch)

    def test_claude_launch_defaults_agent_name_stages_auth_and_passes_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bin").mkdir()
            (root / "home/.claude").mkdir(parents=True)
            (root / "home/.claude/.credentials.json").write_text('{"claudeAiOauth":{"accessToken":"tests-claude-private"}}')
            (root / "home/.claude/settings.json").write_text('{"theme":"dark"}')
            (root / "home/.claude.json").write_text('{"hasCompletedOnboarding":true}')
            (root / "agent.env").write_text("BENCH_API_KEY=tests-dummy\n")
            (root / "coco/train2017").mkdir(parents=True)
            (root / "coco/annotations").mkdir()
            (root / "coco/annotations/instances_train2017.json").write_text("{}")
            workspace = root / "workspace"
            cli = root / "bin/openshell"
            cli.write_text(
                f"#!{sys.executable}\n"
                "import json,os,sys\n"
                "with open(os.environ['TEST_LOG'],'a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')\n"
            )
            cli.chmod(0o755)
            log = root / "calls.jsonl"
            result = subprocess.run(
                [
                    "make", "--no-print-directory", "run-autoresearch-claude",
                    "CLAUDE_MODEL=opus",
                    f"CLAUDE_AUTH={root / 'home/.claude/.credentials.json'}",
                    f"BENCH_ENV={root / 'agent.env'}",
                    f"WORKSPACE={workspace}",
                    f"COCO={root / 'coco'}", f"RUNTIME_STATE={root / 'runtime'}",
                ],
                cwd=ROOT, capture_output=True, text=True,
                env={
                    **os.environ, "PATH": f"{root / 'bin'}:{os.environ['PATH']}",
                    "TEST_LOG": str(log),
                },
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual(calls[0][-1], "claude-opus-55")
            launch_call = calls[-1]
            self.assertIn("HOME=/sandbox/work", launch_call)
            self.assertIn("CLAUDE_CONFIG_DIR=/sandbox/work/.claude", launch_call)
            self.assertIn("claude", launch_call)
            self.assertEqual(launch_call[launch_call.index("--model") + 1], "opus")
            self.assertIn("--dangerously-skip-permissions", launch_call)
            self.assertEqual((workspace / ".claude/.credentials.json").stat().st_mode & 0o777, 0o600)
            self.assertEqual((workspace / ".claude.json").stat().st_mode & 0o777, 0o600)
            ignored = subprocess.run(
                ["git", "-C", str(workspace), "check-ignore", ".claude/.credentials.json", ".claude.json"],
                capture_output=True, text=True, check=True,
            )
            self.assertIn(".claude.json", ignored.stdout)
            self.assertNotIn("tests-claude-private", result.stdout + result.stderr)
