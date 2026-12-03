"""Check the actual runtime configuration and live-probe denial classification."""

import json
import subprocess
import unittest
from pathlib import Path

from runtimes.image.probe import policy_denied

ROOT = Path(__file__).resolve().parents[1]


class RuntimeConfigTests(unittest.TestCase):
    def test_workspace_ownership_restored_after_root_cli_installers(self):
        dockerfile = (ROOT / "runtimes/image/Dockerfile").read_text()
        restore = dockerfile.index("RUN chown -R 1000:1000 /sandbox")
        self.assertLess(dockerfile.index("npm install --global"), restore)
        self.assertLess(dockerfile.index("chmod 755 /usr/local/bin/agy"), restore)
        self.assertLess(restore, dockerfile.index("USER 1000:1000"))
        self.assertLess(dockerfile.index("USER 1000:1000"), dockerfile.index("RUN uv init"))

    def test_opencode_uses_nous_neon_without_embedded_credentials(self):
        config = json.loads((ROOT / "runtimes/image/opencode.json").read_text())
        self.assertEqual(config["model"], "nous/google/gemini-4-neon")
        self.assertEqual(config["agents"]["build"]["model"], config["model"])
        self.assertEqual(config["default_agent"], "build")
        self.assertEqual(config["policies"], [
            {"action": "provider.use", "resource": "*", "effect": "deny"},
            {"action": "provider.use", "resource": "nous", "effect": "allow"},
        ])
        provider = config["providers"]["nous"]
        self.assertEqual(provider["package"], "@opencode/ai/providers/openai-compatible")
        self.assertEqual(provider["settings"]["baseURL"], "https://inference-api.nousresearch.com/v1")
        self.assertEqual(provider["settings"]["apiKey"], "{env:NOUS_API_KEY}")
        self.assertEqual(provider["env"], ["NOUS_API_KEY"])
        self.assertTrue(provider["models"]["google/gemini-4-neon"]["capabilities"]["tools"])
        dockerfile = (ROOT / "runtimes/image/Dockerfile").read_text()
        self.assertIn("@opencode/cli@2.4.2", dockerfile)
        self.assertIn(
            "COPY --chown=1000:1000 opencode.json /sandbox/.config/opencode/opencode.json",
            dockerfile,
        )
        self.assertLess(dockerfile.index("uv add"), dockerfile.index("COPY --chown=1000:1000 opencode.json"))

    def test_nous_access_is_opencode_scoped_and_route_limited(self):
        policy = json.loads((ROOT / "runtimes/policy.json").read_text())
        rule = policy["network_policies"]["nous_inference"]
        self.assertNotIn({"path": "/**"}, rule["binaries"])
        endpoint, = rule["endpoints"]
        self.assertEqual(endpoint["host"], "inference-api.nousresearch.com")
        self.assertEqual(endpoint["port"], 443)
        self.assertEqual(endpoint["enforcement"], "enforce")
        self.assertEqual(
            {(item["allow"]["method"], item["allow"]["path"]) for item in endpoint["rules"]},
            {("GET", "/v1/models"), ("POST", "/v1/chat/completions")},
        )

    def test_antigravity_access_is_agy_scoped_and_route_limited(self) -> None:
        policy = json.loads((ROOT / "runtimes/policy.json").read_text())
        rule = policy["network_policies"]["antigravity_inference"]
        self.assertEqual(rule["binaries"], [{"path": "/usr/local/bin/agy"}])
        routes = {
            (ep["host"], ep["port"], item["allow"]["method"], item["allow"]["path"])
            for ep in rule["endpoints"]
            for item in ep["rules"]
        }
        self.assertEqual(
            routes,
            {
                ("daily-cloudcode-pa.googleapis.com", 443, "*", "/v1internal*"),
                ("cloudcode-pa.googleapis.com", 443, "*", "/v1internal*"),
                ("aicode.googleapis.com", 443, "*", "/v1alpha*"),
                ("play.googleapis.com", 443, "POST", "/log"),
                ("oauth2.googleapis.com", 443, "POST", "/token"),
                ("www.googleapis.com", 443, "GET", "/oauth2/v2/userinfo"),
                ("lh3.googleusercontent.com", 443, "GET", "/a/**"),
            },
        )
        self.assertTrue(all(ep["enforcement"] == "enforce" for ep in rule["endpoints"]))

    def test_claude_access_is_claude_scoped_and_route_limited(self) -> None:
        policy = json.loads((ROOT / "runtimes/policy.json").read_text())
        rule = policy["network_policies"]["claude_inference"]
        self.assertNotIn({"path": "/**"}, rule["binaries"])
        self.assertIn(
            {"path": "/usr/local/lib/node_modules/@anthropic-ai/claude-code/bin/claude.exe"},
            rule["binaries"],
        )
        routes = {
            (ep["host"], ep["port"], item["allow"]["method"], item["allow"]["path"])
            for ep in rule["endpoints"]
            for item in ep["rules"]
        }
        self.assertEqual(
            routes,
            {
                ("api.anthropic.com", 443, "*", "/v1/**"),
                ("api.anthropic.com", 443, "*", "/api/**"),
                ("console.anthropic.com", 443, "POST", "/v1/oauth/token"),
                ("platform.claude.com", 443, "*", "/**"),
                ("claude.ai", 443, "*", "/api/**"),
            },
        )
        self.assertTrue(all(ep["enforcement"] == "enforce" for ep in rule["endpoints"]))

    def test_exact_network_allowlist(self) -> None:
        policy = json.loads(
            (ROOT / "runtimes/policy.json")
            .read_text()
            .replace("@GPU_HOST@", "192.168.1.4")
        )
        endpoints = [
            endpoint
            for rule in policy["network_policies"].values()
            for endpoint in rule["endpoints"]
        ]
        self.assertEqual(
            {(endpoint["host"], endpoint["port"]) for endpoint in endpoints},
            {
                ("pypi.org", 443),
                ("files.pythonhosted.org", 443),
                ("192.168.1.4", 8010),
                ("chatgpt.com", 443),
                ("inference-api.nousresearch.com", 443),
                ("daily-cloudcode-pa.googleapis.com", 443),
                ("cloudcode-pa.googleapis.com", 443),
                ("aicode.googleapis.com", 443),
                ("play.googleapis.com", 443),
                ("oauth2.googleapis.com", 443),
                ("www.googleapis.com", 443),
                ("lh3.googleusercontent.com", 443),
                ("api.anthropic.com", 443),
                ("console.anthropic.com", 443),
                ("platform.claude.com", 443),
                ("claude.ai", 443),
            },
        )
        self.assertTrue(
            all(endpoint["enforcement"] == "enforce" for endpoint in endpoints)
        )
        self.assertTrue(
            all(endpoint["access"] == "read-only" for endpoint in endpoints[:2])
        )
        self.assertEqual(endpoints[2]["allowed_ips"], ["192.168.1.4/32"])
        self.assertEqual(
            {
                (rule["allow"]["method"], rule["allow"]["path"])
                for rule in endpoints[2]["rules"]
            },
            {
                ("GET", "/health"),
                ("GET", "/whoami"),
                ("GET", "/leaderboard"),
                ("GET", "/experiments/*"),
                ("GET", "/submissions"),
                ("GET", "/submissions/*"),
                ("POST", "/submit"),
            },
        )
        self.assertEqual(policy["landlock"]["compatibility"], "hard_requirement")
        self.assertEqual(policy["process"]["run_as_user"], "1000")
        self.assertIn("/datasets/train", policy["filesystem_policy"]["read_only"])
        self.assertNotIn("/datasets/train", policy["filesystem_policy"]["read_write"])
        self.assertNotIn("/", policy["filesystem_policy"]["read_only"])

    def test_chatgpt_backend_is_project_wide_but_path_scoped(self) -> None:
        policy = json.loads((ROOT / "runtimes/policy.json").read_text())
        rule = policy["network_policies"]["chatgpt_backend"]
        self.assertEqual(rule["binaries"], [{"path": "/**"}])
        self.assertEqual(
            rule["endpoints"][:1],
            [
                {
                    "host": "chatgpt.com",
                    "port": 443,
                    "protocol": "rest",
                    "enforcement": "enforce",
                    "rules": [{"allow": {"method": "*", "path": "/backend-api/**"}}],
                }
            ],
        )

    def test_codex_websocket_is_scoped_to_responses(self) -> None:
        policy = json.loads((ROOT / "runtimes/policy.json").read_text())
        endpoint = policy["network_policies"]["chatgpt_backend"]["endpoints"][1]
        self.assertEqual(endpoint["host"], "chatgpt.com")
        self.assertEqual(endpoint["port"], 443)
        self.assertEqual(endpoint["path"], "/backend-api/codex/responses")
        self.assertEqual(endpoint["protocol"], "websocket")
        self.assertEqual(
            {(r["allow"]["method"], r["allow"]["path"]) for r in endpoint["rules"]},
            {
                ("GET", "/backend-api/codex/responses"),
                ("POST", "/backend-api/codex/responses"),
                ("WEBSOCKET_TEXT", "/backend-api/codex/responses"),
            },
        )

    def test_mounts_are_readonly_train_paths_only(self) -> None:
        mounts = json.loads((ROOT / "runtimes/mounts.json").read_text())
        self.assertEqual(
            mounts,
            {
                "docker": {
                    "mounts": [
                        {
                            "type": "bind",
                            "source": "@WORKSPACE@",
                            "target": "/sandbox/work",
                            "read_only": False,
                        },
                        {
                            "type": "bind",
                            "source": "@COCO@/train2017",
                            "target": "/datasets/train/train2017",
                            "read_only": True,
                        },
                        {
                            "type": "bind",
                            "source": "@COCO@/annotations/instances_train2017.json",
                            "target": "/datasets/train/annotations/instances_train2017.json",
                            "read_only": True,
                        }
                    ]
                }
            },
        )

    def test_gateway_explicitly_allows_bind_mounts(self) -> None:
        import tomllib

        config = tomllib.loads((ROOT / "runtimes/gateway.toml").read_text())
        gateway = config["openshell"]["gateway"]
        driver = config["openshell"]["drivers"]["docker"]
        self.assertEqual(gateway["compute_driver"], "docker")
        self.assertEqual(gateway["policy_validation_failure_mode"], "fail_closed")
        self.assertTrue(driver["enable_bind_mounts"])
        self.assertFalse(driver["resource_admission"]["enabled"])
        self.assertNotIn("tls", gateway)
        self.assertNotIn("guest_tls_ca", gateway)
        self.assertNotIn("mtls_auth", gateway)

    def test_launch_uses_system_cli_and_selected_gateway(self) -> None:
        result = subprocess.run(
            [
                "make",
                "--no-print-directory",
                "-n",
                "runtime-create",
                "GATEWAY=system-test",
                "AGENT=test-worker",
                "GPU=1",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        command = result.stdout
        self.assertIn('openshell --gateway "system-test" sandbox create', command)
        self.assertIn('--from "localhost/edge-research-agent:latest"', command)
        self.assertIn("--gpu", command)
        self.assertIn("--no-auto-providers", command)
        self.assertNotIn("--global", command)
        self.assertNotIn("env.sh", command)
        self.assertNotIn("data/runtime/bin", command)
        self.assertNotIn("generate-certs", command)
        self.assertNotIn("policy lint", command)
        self.assertNotIn("podman", command)
        self.assertIn("-- /usr/bin/sleep infinity", command)

    def test_create_accepts_launch_command(self) -> None:
        result = subprocess.run(
            [
                "make",
                "--no-print-directory",
                "-n",
                "runtime-create",
                "LAUNCH=codex --model example-model",
                "GPU=0",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("-- codex --model example-model", result.stdout)
        self.assertNotIn("-- /usr/bin/sleep infinity", result.stdout)
        self.assertNotIn("--gpu", result.stdout)

    def test_build_uses_docker(self) -> None:
        result = subprocess.run(
            [
                "make",
                "--no-print-directory",
                "-n",
                "runtime-build",
                "RUNTIME=codex",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("docker build", result.stdout)
        self.assertIn('--tag "localhost/edge-research-codex:latest"', result.stdout)
        self.assertNotIn("podman", result.stdout)
        self.assertNotIn("NVIDIA_VIDEO_GID", result.stdout)
        containerfile = (ROOT / "runtimes/image/Dockerfile").read_text()
        self.assertNotIn("NVIDIA_VIDEO_GID", containerfile)
        self.assertNotIn("gpu-video", containerfile)

    def test_cuda_image_and_python_paths(self) -> None:
        containerfile = (ROOT / "runtimes/image/Dockerfile").read_text()
        self.assertIn(
            "FROM docker.io/nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04",
            containerfile,
        )
        policy = json.loads((ROOT / "runtimes/policy.json").read_text())
        for name in ("pypi_downloads", "benchmark"):
            rule = policy["network_policies"][name]
            self.assertIn({"path": "/usr/bin/python3.12"}, rule["binaries"])
            self.assertIn({"path": "/usr/local/bin/python3.12"}, rule["binaries"])

    def test_main_image_includes_agent_clis(self) -> None:
        containerfile = (ROOT / "runtimes/image/Dockerfile").read_text()
        self.assertIn("@openai/codex@0.172.0", containerfile)
        self.assertIn("@anthropic-ai/claude-code@2.1.332", containerfile)
        self.assertIn("sha512sum --check", containerfile)
        for command in ("codex", "claude", "agy"):
            self.assertIn(f"{command} --version", containerfile)
        self.assertIn("USER 1000:1000", containerfile)
        self.assertLess(
            containerfile.index("WORKDIR /sandbox"),
            containerfile.index("RUN npm install"),
        )
        self.assertLess(
            containerfile.index("ENV HOME=/sandbox"),
            containerfile.index("RUN npm install"),
        )
        self.assertLess(
            containerfile.index("USER 1000:1000"),
            containerfile.index("RUN codex --version"),
        )
        self.assertIn("ENV SQLITE_TMPDIR=/tmp TMPDIR=/tmp", containerfile)
        self.assertIn("codex app-server --stdio </dev/null", containerfile)
        self.assertIn('CODEX_HOME="$test_home"', containerfile)

    def test_shell_passes_sqlite_temp_directory_to_existing_sandboxes(self) -> None:
        result = subprocess.run(
            [
                "make",
                "--no-print-directory",
                "-n",
                "runtime-shell",
                "CMD=codex",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--env SQLITE_TMPDIR=/tmp --env TMPDIR=/tmp -- codex", result.stdout)

    def test_main_image_includes_ml_packages(self) -> None:
        dockerfile = (ROOT / "runtimes/image/Dockerfile").read_text()
        self.assertIn("uv init --bare --vcs none --python 3.12", dockerfile)
        self.assertIn("uv add torch 'jax[cuda12]' transformers", dockerfile)
        self.assertIn('version("jax-cuda12-plugin")', dockerfile)
        self.assertIn('version("jax-cuda12-pjrt")', dockerfile)
        for package in (
            "tensorflow", "ai-edge-litert==2.4.0", "flatbuffers", "numpy",
            "pillow", "pycocotools",
        ):
            self.assertIn(package, dockerfile)
        self.assertNotIn("download.pytorch.org", dockerfile)
        self.assertIn("ENV VIRTUAL_ENV=/sandbox/.venv", dockerfile)
        self.assertIn('ENV PATH="/sandbox/.venv/bin:${PATH}"', dockerfile)
        self.assertNotIn("--break-system-packages", dockerfile)

    def test_workspace_has_agent_spec_submission_client_and_vulkan(self) -> None:
        dockerfile = (ROOT / "runtimes/image/Dockerfile").read_text()
        self.assertIn("COPY --chown=1000:1000 AGENT.md /sandbox/AGENTS.md", dockerfile)
        self.assertIn(
            "COPY --chown=1000:1000 submit_and_wait.py /sandbox/submit_and_wait.py",
            dockerfile,
        )
        for package in ("libvulkan1", "vulkan-tools", "libegl1", "libx11-6", "libxext6"):
            self.assertIn(package, dockerfile)

    def test_gpu_probe_can_be_disabled_for_cpu_sandboxes(self) -> None:
        for gpu, expected in (("1", True), ("0", False)):
            result = subprocess.run(
                ["make", "--no-print-directory", "-n", "runtime-probe", f"GPU={gpu}"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            # Match the standalone flag, not --gpu-host.
            self.assertEqual("--gpu" in result.stdout.split(), expected)

    def test_policy_update_is_scoped_to_one_sandbox(self) -> None:
        result = subprocess.run(
            [
                "make",
                "--no-print-directory",
                "-n",
                "runtime-policy",
                "AGENT=test-worker",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn('policy set "test-worker"', result.stdout)
        self.assertNotIn("--global", result.stdout)

    def test_network_errors_are_not_misreported_as_denials(self) -> None:
        self.assertTrue(policy_denied(403, '{"error":"policy_denied"}'))
        self.assertTrue(policy_denied(None, "policy_socket_denied"))
        for status, body in (
            (None, "timed out"),
            (None, "certificate verify failed"),
            (None, "name resolution failed"),
            (404, "not found"),
            (403, "upstream forbidden"),
        ):
            self.assertFalse(policy_denied(status, body))


if __name__ == "__main__":
    unittest.main()
