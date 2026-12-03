"""Operator-side workspace initialization, credential checks, and sandbox recreation."""

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ADMIN_SECRET_KEYS = ("BENCH_INVITE_SECRET", "BENCH_PI_TOKEN", "PI_BENCH_TOKEN")


def _env_has(text: str, key: str, *, nonempty: bool = False) -> bool:
    """Match KEY=value lines with optional leading whitespace or 'export'."""
    value_pattern = r"[ \t]*[^\s#]+" if nonempty else r""
    pattern = rf"^[ \t]*(?:export[ \t]+)?{re.escape(key)}[ \t]*={value_pattern}"
    return bool(re.search(pattern, text, re.MULTILINE))


def _install_private(source: Path, dest: Path) -> None:
    """Copy a credential file if absent, always enforcing owner-only 0600 mode."""
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    os.chmod(dest, 0o600)


def cmd_workspace(args: argparse.Namespace) -> int:
    """Initialize a persistent per-agent Git workspace without touching existing work."""
    workspace: Path = args.workspace
    workspace.mkdir(parents=True, exist_ok=True)
    os.chmod(workspace, 0o700)
    if not (workspace / ".git").exists():
        subprocess.run(["git", "-C", str(workspace), "init", "-q"], check=True)
        subprocess.run(
            ["git", "-C", str(workspace), "config", "user.name", args.agent],
            check=True,
        )
        subprocess.run(
            [
                "git",
                "-C",
                str(workspace),
                "config",
                "user.email",
                f"{args.agent}@autoresearch.invalid",
            ],
            check=True,
        )
        gitignore = Path(__file__).with_name("workspace.gitignore").read_text()
        exclude = workspace / ".git/info/exclude"
        with exclude.open("a") as stream:
            stream.write(gitignore)
    return 0


def cmd_delete_if_exists(args: argparse.Namespace) -> int:
    """Delete an existing sandbox, ignoring only 'sandbox not found'."""
    result = subprocess.run(
        ["openshell", "--gateway", args.gateway, "sandbox", "delete", args.agent],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 0 or "sandbox not found" in result.stderr:
        return 0
    sys.stderr.write(result.stderr)
    return result.returncode


def cmd_prepare_run(args: argparse.Namespace) -> int:
    """Validate agent credentials (never admin secrets) and stage them with 0600."""
    workspace: Path = args.workspace
    workspace_env = workspace / ".benchmark.env"
    source_env = workspace_env if workspace_env.exists() else args.bench_env
    if not source_env.is_file() or source_env.stat().st_size == 0:
        raise ValueError(f"Missing agent env: {source_env}")

    env_text = source_env.read_text()
    if any(_env_has(env_text, key) for key in ADMIN_SECRET_KEYS):
        raise ValueError("Refusing to mount administrative secrets as agent credentials.")
    if not _env_has(env_text, "BENCH_API_KEY"):
        raise ValueError("Agent env must contain BENCH_API_KEY.")

    if args.cli == "codex":
        target_auth = workspace / ".codex/auth.json"
        _install_private(args.codex_auth, target_auth)
        if target_auth.stat().st_size == 0:
            raise ValueError("Mounted Codex auth is empty.")
    elif args.cli == "opencode":
        if not _env_has(env_text, "NOUS_API_KEY", nonempty=True):
            raise ValueError("Agent env must contain a nonempty NOUS_API_KEY.")
    elif args.cli == "agy":
        if args.agy_auth is None:
            raise ValueError("Missing --agy-auth path.")
        target_auth = workspace / ".gemini/antigravity-cli/antigravity-oauth-token"
        _install_private(args.agy_auth, target_auth)
        if target_auth.stat().st_size == 0:
            raise ValueError("Mounted Antigravity auth is empty.")
        host_settings = args.agy_auth.with_name("settings.json")
        if host_settings.is_file():
            _install_private(host_settings, target_auth.with_name("settings.json"))
    elif args.cli == "claude":
        if args.claude_auth is None:
            raise ValueError("Missing --claude-auth path.")
        target_auth = workspace / ".claude/.credentials.json"
        _install_private(args.claude_auth, target_auth)
        if target_auth.stat().st_size == 0:
            raise ValueError("Mounted Claude auth is empty.")
        host_settings = args.claude_auth.with_name("settings.json")
        if host_settings.is_file():
            _install_private(host_settings, target_auth.with_name("settings.json"))
        host_state = args.claude_auth.parent.parent / ".claude.json"
        if host_state.is_file():
            _install_private(host_state, workspace / ".claude.json")
    else:
        raise ValueError(
            "Use run-autoresearch-codex, run-autoresearch-opencode, run-autoresearch-agy, or run-autoresearch-claude."
        )

    _install_private(source_env, workspace_env)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    ws = sub.add_parser("workspace", help="Initialize per-agent workspace")
    ws.add_argument("--workspace", type=Path, required=True)
    ws.add_argument("--agent", required=True)
    ws.set_defaults(func=cmd_workspace)

    delete = sub.add_parser("delete-if-exists", help="Delete sandbox if present")
    delete.add_argument("--gateway", required=True)
    delete.add_argument("--agent", required=True)
    delete.set_defaults(func=cmd_delete_if_exists)

    prep = sub.add_parser("prepare-run", help="Validate and stage agent credentials")
    prep.add_argument("--workspace", type=Path, required=True)
    prep.add_argument("--bench-env", type=Path, required=True)
    prep.add_argument("--codex-auth", type=Path, required=True)
    prep.add_argument("--agy-auth", type=Path)
    prep.add_argument("--claude-auth", type=Path)
    prep.add_argument("--cli", default="")
    prep.set_defaults(func=cmd_prepare_run)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
