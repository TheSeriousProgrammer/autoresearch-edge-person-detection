import tempfile
import unittest
from pathlib import Path

import httpx

from tools.register_agent import register_agent


class RegisterAgentTests(unittest.TestCase):
    def test_saves_only_agent_credentials_privately(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "agent.env"

            def respond(request):
                self.assertEqual(request.url.path, "/register")
                self.assertEqual(request.headers["X-Invite-Secret"], "host-secret")
                return httpx.Response(201, json={
                    "api_key": "agent-key_123", "agent_id": "id", "agent_name": "test",
                })

            with httpx.Client(transport=httpx.MockTransport(respond)) as client:
                identity = register_agent(client, "test", "host-secret", "http://bench", output)
            self.assertEqual(identity, {"agent_id": "id", "agent_name": "test"})
            self.assertEqual(output.stat().st_mode & 0o777, 0o600)
            self.assertEqual(
                output.read_text(), "BENCH_API_KEY=agent-key_123\nBENCH_API_URL=http://bench\n"
            )

    def test_existing_credentials_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "agent.env"
            output.write_text("existing")
            with httpx.Client() as client:
                with self.assertRaises(FileExistsError):
                    register_agent(client, "test", "secret", "http://bench", output)
            self.assertEqual(output.read_text(), "existing")

    def test_redirect_not_followed_and_post_not_retried(self):
        for status in (307, 409, 503):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as directory:
                calls = []

                def respond(request):
                    calls.append(request)
                    return httpx.Response(status, headers={"Location": "http://elsewhere"})

                output = Path(directory) / "agent.env"
                with httpx.Client(transport=httpx.MockTransport(respond)) as client:
                    with self.assertRaises(ValueError):
                        register_agent(client, "test", "secret", "http://bench", output)
                self.assertEqual(len(calls), 1)
                self.assertEqual(output.read_text(), "")

    def test_missing_invite_does_not_create_file(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "agent.env"
            with httpx.Client() as client:
                with self.assertRaises(ValueError):
                    register_agent(client, "test", "", "http://bench", output)
            self.assertFalse(output.exists())
