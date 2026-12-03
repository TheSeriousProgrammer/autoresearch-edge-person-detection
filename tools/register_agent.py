"""Host-only registration: save an agent key once, never print administrative secrets."""

import argparse
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

import httpx


def register_agent(
    client: httpx.Client, agent_name: str, invite: str, url: str, output: Path
) -> dict[str, str]:
    """Reserve a private file before POST; never overwrite credentials or retry POST."""
    parsed = urlsplit(url)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or any(c.isspace() for c in url)
    ):
        raise ValueError("Use an HTTP(S) API URL without credentials, query or fragment")
    if not invite:
        raise ValueError("Set BENCH_INVITE_SECRET on the host")
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        # Keep the reserved file on failure, preventing an accidental repeat POST.
        # A timeout may mean registration succeeded but its one-time key was lost.
        response = client.post(
            url.rstrip("/") + "/register",
            headers={"X-Invite-Secret": invite},
            json={"agent_name": agent_name},
            follow_redirects=False,
        )
        if response.status_code != 201:
            raise ValueError(f"Registration returned HTTP {response.status_code}")
        data = response.json()
        key = data["api_key"]
        if not isinstance(key, str) or not key or not all(
            c.isascii() and (c.isalnum() or c in "-_") for c in key
        ):
            raise ValueError("Registration returned an invalid key format")
        stream.write(f"BENCH_API_KEY={key}\nBENCH_API_URL={url.rstrip('/')}\n")
        stream.flush()
        os.fsync(stream.fileno())
    return {"agent_id": data["agent_id"], "agent_name": data["agent_name"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("agent_name")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--url", default=os.environ.get("BENCH_API_URL", "http://192.168.1.4:8010")
    )
    args = parser.parse_args()
    try:
        with httpx.Client(timeout=30, trust_env=False) as client:
            identity = register_agent(
                client, args.agent_name, os.environ.get("BENCH_INVITE_SECRET", ""),
                args.url, args.output,
            )
    except FileExistsError:
        print("Refusing to overwrite the output file. Reuse existing credentials.")
        return 1
    except (httpx.HTTPError, ValueError, KeyError, OSError):
        # Do not echo exceptions, response bodies or request headers containing secrets.
        print(
            "Registration failed. No POST was retried. If an output file was created, "
            "it is reserved and may be empty; inspect privately. Registration may "
            "have succeeded remotely. Do not blindly retry or overwrite credentials."
        )
        return 1
    print("Registered:", json.dumps(identity))
    print(f"Private credentials saved to {args.output}; copy only this file to the sandbox.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
