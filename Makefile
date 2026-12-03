.PHONY: start stop status sync help

PI_SSH ?= pi@192.168.1.5
SSH_KEY ?= .secrets/hermepikey
export PI_SSH SSH_KEY

help:
	@echo "make start   Start host evaluator and Pi servers (safe to repeat)"
	@echo "make stop    Stop both servers"
	@echo "make status  Check both servers"
	@echo "make sync    Install locked local dependencies"
	@echo "make runtime-doctor   Check isolated-agent prerequisites"
	@echo "make run-autoresearch-codex AGENT=name   Recreate container, preserve agent workspace, launch Codex here"
	@echo "make run-autoresearch-opencode AGENT=name   Recreate container, preserve agent workspace, launch OpenCode"
	@echo "make run-autoresearch-agy [AGY_MODEL=...]   Recreate container (default AGENT=agy-gemini-neon), launch Antigravity CLI"
	@echo "make run-autoresearch-claude [CLAUDE_MODEL=...]   Recreate container (default AGENT=claude-opus-55), launch Claude Code"
	@echo "See runtimes/README.md for OpenShell setup and launch commands"

start:
	uv run --locked python tools/services.py start

stop:
	uv run --locked python tools/services.py stop

status:
	uv run --locked python tools/services.py status

sync:
	uv sync --locked

include runtimes/Makefile
