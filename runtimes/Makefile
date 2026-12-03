# Run from the repository root. Lifecycle operations are native OpenShell CLI calls.
SHELL := /bin/bash
# Generated configuration only; OpenShell manages its own system state.
RUNTIME_STATE ?= $(abspath data/runtime/$(AGENT))
WORKSPACE ?= $(abspath data/agents/$(AGENT))
GATEWAY ?= openshell
GPU_HOST_IP ?= 172.27.124.111
AGENT ?= researcher-1
RUNTIME ?= agent
CMD ?= bash
LAUNCH ?= /usr/bin/sleep infinity
GPU ?= 1
COCO ?= $(HOME)/Downloads/fast-ai-coco
AGENT_IMAGE = localhost/edge-research-$(RUNTIME):latest
POLICY ?= runtimes/policy.json
CODEX_AUTH ?= $(HOME)/.codex/auth.json
AGY_AUTH ?= $(HOME)/.gemini/antigravity-cli/antigravity-oauth-token
AGY_MODEL ?= gemini-4-neon-medium
CLAUDE_AUTH ?= $(HOME)/.claude/.credentials.json
CLAUDE_MODEL ?= opus
RESUME ?= 0
BENCH_ENV ?= $(CURDIR)/.secrets/$(AGENT)-benchmark.env
RUNTIME_ENV = --env CODEX_HOME=/sandbox/work/.codex --env OPENCODE_DISABLE_FREE_MODELS=1 \
    --env XDG_DATA_HOME=/sandbox/work/.local/share --env XDG_CACHE_HOME=/sandbox/work/.cache \
    --env XDG_STATE_HOME=/sandbox/work/.local/state \
    --env NODE_EXTRA_CA_CERTS=/run/openshell-supervisor-ca/material/ca-bundle.crt \
    --env SSL_CERT_FILE=/run/openshell-supervisor-ca/material/ca-bundle.crt \
    --env SQLITE_TMPDIR=/tmp --env TMPDIR=/tmp
.PHONY: runtime-doctor runtime-config runtime-build runtime-create runtime-workspace runtime-run runtime-recreate runtime-probe runtime-shell runtime-status runtime-stop runtime-policy run-autoresearch-codex run-autoresearch-opencode run-autoresearch-agy run-autoresearch-claude

# Only research is mounted; the image's /sandbox/.venv and runtime files stay put.
runtime-workspace:
	@python3 runtimes/launch.py workspace --workspace "$(WORKSPACE)" --agent "$(AGENT)"

# Four entry points, one prepare/recreate/launch path. No uploads or image seeding.
run-autoresearch-codex: AGENT_CLI = codex
run-autoresearch-codex: AGENT_COMMAND = codex -C /sandbox/work --no-daemon --dangerously-bypass-approvals-and-sandbox --no-alt-screen $(if $(filter 1,$(RESUME)),resume --last,"$(RESEARCH_PROMPT)")
run-autoresearch-opencode: AGENT_CLI = opencode
run-autoresearch-opencode: AGENT_COMMAND = opencode --standalone --auto /sandbox/work --prompt "$(RESEARCH_PROMPT)"
run-autoresearch-agy: AGENT = agy-gemini-neon
run-autoresearch-agy: AGENT_CLI = agy
run-autoresearch-agy: EXTRA_RUNTIME_ENV = --env HOME=/sandbox/work
run-autoresearch-agy: AGENT_COMMAND = agy --model "$(AGY_MODEL)" --mode auto --dangerously-skip-permissions $(if $(filter 1,$(RESUME)),--continue,-i "$(RESEARCH_PROMPT)")
run-autoresearch-claude: AGENT = claude-opus-55
run-autoresearch-claude: AGENT_CLI = claude
run-autoresearch-claude: EXTRA_RUNTIME_ENV = --env HOME=/sandbox/work --env CLAUDE_CONFIG_DIR=/sandbox/work/.claude
run-autoresearch-claude: AGENT_COMMAND = claude --model "$(CLAUDE_MODEL)" --dangerously-skip-permissions $(if $(filter 1,$(RESUME)),--continue,"$(RESEARCH_PROMPT)")
run-autoresearch-codex run-autoresearch-opencode run-autoresearch-agy run-autoresearch-claude: runtime-run
RESEARCH_PROMPT = Read /sandbox/AGENTS.md and begin autonomous research in /sandbox/work now. Note the active frontier gate: IoU > 0.75, Precision > 0.75, Pi FPS >= 100, Model size < 1,000,000 bytes (check GET /leaderboard for live requirements). Follow its iteration and stopping criteria without waiting for feedback.

runtime-run: runtime-workspace
	@python3 runtimes/launch.py prepare-run \
		--workspace "$(WORKSPACE)" --bench-env "$(BENCH_ENV)" \
		--codex-auth "$(CODEX_AUTH)" --agy-auth "$(AGY_AUTH)" --claude-auth "$(CLAUDE_AUTH)" --cli "$(AGENT_CLI)"
	$(MAKE) --no-print-directory runtime-recreate AGENT="$(AGENT)" WORKSPACE="$(WORKSPACE)" RUNTIME_STATE="$(RUNTIME_STATE)"
	openshell --gateway "$(GATEWAY)" sandbox exec -n "$(AGENT)" --tty --no-login-shell --workdir /sandbox/work \
		$(RUNTIME_ENV) $(EXTRA_RUNTIME_ENV) -- \
		uv run --project /sandbox --no-sync --env-file /sandbox/work/.benchmark.env $(AGENT_COMMAND)

# Only the container is disposable; /sandbox/work and its Git history survive.
runtime-recreate:
	@echo "Recreating $(AGENT); preserving host workspace $(WORKSPACE)."
	@python3 runtimes/launch.py delete-if-exists --gateway "$(GATEWAY)" --agent "$(AGENT)"
	$(MAKE) --no-print-directory runtime-create

# Check the installed CLI, registered gateway and GPU device configuration.
runtime-doctor:
	docker info
	openshell --version
	openshell --gateway "$(GATEWAY)" gateway info
	nvidia-ctk cdi list

# Substitute the host IP and dataset path. Does not modify the running gateway.
runtime-config:
	@mkdir -p "$(RUNTIME_STATE)"
	sed 's/@GPU_HOST@/$(GPU_HOST_IP)/g' "$(POLICY)" > "$(RUNTIME_STATE)/policy.yaml"
	sed -e 's|@COCO@|$(abspath $(COCO))|g' -e 's|@WORKSPACE@|$(abspath $(WORKSPACE))|g' runtimes/mounts.json > "$(RUNTIME_STATE)/mounts.json"

# Build the NVIDIA CUDA/cuDNN image with Python and uv.
runtime-build:
	docker build --file runtimes/image/Dockerfile --tag "$(AGENT_IMAGE)" runtimes/image

# Update one sandbox's policy, not the gateway-global policy.
runtime-policy: runtime-config
	openshell --gateway "$(GATEWAY)" policy set "$(AGENT)" --policy "$(RUNTIME_STATE)/policy.yaml" --wait

# Mount training paths read-only and start LAUNCH as the sandbox's main process.
# GPU is enabled by default; GPU=0 disables it. It does not reserve VRAM.
runtime-create: runtime-config runtime-workspace
	@test -d "$(COCO)/train2017"
	@test -f "$(COCO)/annotations/instances_train2017.json"
	openshell --gateway "$(GATEWAY)" sandbox create --name "$(AGENT)" --from "$(AGENT_IMAGE)" \
	    --policy "$(RUNTIME_STATE)/policy.yaml" --no-auto-providers --approval-mode manual \
	    --cpu 4 --memory 16Gi --driver-config-json "$$(cat "$(RUNTIME_STATE)/mounts.json")" \
	    --label project=edge-person-eval --detach $(if $(filter 1,$(GPU)),--gpu,) -- $(LAUNCH)

# Open a shell, or run another command with CMD='...'.
# Older sandboxes lack the image's SQLite temp setting; pass it on exec too.
runtime-shell:
	openshell --gateway "$(GATEWAY)" sandbox exec -n "$(AGENT)" --tty --no-login-shell --workdir /sandbox/work \
	    $(RUNTIME_ENV) -- $(CMD)

# Test isolation and, with GPU=1, NVIDIA visibility plus Vulkan readiness.
runtime-probe:
	openshell --gateway "$(GATEWAY)" sandbox exec -n "$(AGENT)" --no-login-shell -- /usr/bin/python3.12 /opt/agent/probe.py --gpu-host "$(GPU_HOST_IP)" $(if $(filter 1,$(GPU)),--gpu,)

runtime-status:
	openshell --gateway "$(GATEWAY)" sandbox list

# Stop without deleting the sandbox or its workspace.
runtime-stop:
	openshell --gateway "$(GATEWAY)" sandbox stop "$(AGENT)"
