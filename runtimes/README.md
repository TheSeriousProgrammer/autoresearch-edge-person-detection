# Research sandboxes

Uses the system-installed `openshell`, registered gateway `openshell`, and
Docker Engine. Run commands from the repository root.

## Gateway (once)

For the installed Snap (0.1.9):

```sh
sudo systemctl enable --now docker
docker info
systemctl --user enable --now snap.openshell.user-gateway.service
openshell gateway add https://127.0.0.1:17670 --local --name openshell
```

Merge [`gateway.toml`](gateway.toml) into
`~/snap/openshell/common/.config/openshell/gateway.toml`, preserving existing
settings. Then:

```sh
systemctl --user restart snap.openshell.user-gateway.service
```

The package manages gateway startup, TLS and state—not this project.
Use the same Docker daemon for image builds and the gateway. Your user and
the gateway service need access to its socket; standard Docker socket access
is effectively root access. NVIDIA Container Toolkit/CDI is required for GPUs.
Bind mounts require disabling resource-label admission; only trusted
operators should control the gateway.

Switching from Podman: select `compute_driver = "docker"` in the gateway
configuration, restart the service, and check `openshell gateway info` reports
`docker`. Rebuild images with Docker and create new sandboxes. Existing Podman
images and sandboxes are not migrated or deleted.

## Build and run

```sh
make runtime-doctor
make runtime-build
make runtime-create AGENT=worker-1 GPU=1
make runtime-probe AGENT=worker-1
make runtime-shell AGENT=worker-1
make runtime-status
make runtime-stop AGENT=worker-1
```

- GPU is enabled by default; use `GPU=0` for CPU-only.
- `COCO=/path/to/coco` overrides `~/Downloads/fast-ai-coco`.
- `GATEWAY=name` selects another registered gateway.
- `runtime-shell CMD='python --version'` runs a different command.
- `runtime-create LAUNCH=codex` starts Codex instead of `sleep infinity`.
  Attach using `openshell sandbox connect researcher-1`. The sandbox's main
  process is `LAUNCH`; when that command exits, the sandbox stops.

### One-command autonomous Codex launch

From the repository root:

```sh
make run-autoresearch-codex AGENT=agent-name
```

This opens Codex **in the current terminal** and recreates the selected container,
preserving its host-mounted workspace at `data/agents/<AGENT>/`. The folder is
bound to `/sandbox/work`. Dependencies and runtime files stay in the image under
`/sandbox`; no environment copying, seeding containers or uploads are needed.
Codex runs with `--no-daemon`, its own approvals/sandbox disabled, and a prompt
to begin the autonomous research loop. OpenShell isolation still applies.

Defaults are `CODEX_AUTH=~/.codex/auth.json` and
`BENCH_ENV=.secrets/<AGENT>-benchmark.env`. `AGENT` controls deletion, creation,
credential-file selection, host workspace and launch. Generate the env file first with
the host-only registration helper described in the root README, or select your
existing **agent-only** credential file:

```sh
make run-autoresearch-codex AGENT=agent-name BENCH_ENV=/path/to/agent-benchmark.env
```

Never select `.secrets/benchmark.env`, which contains administrative secrets.
Host auth/env sources are copied locally only if their mounted counterparts
are absent. Subsequent launches use `data/agents/<AGENT>/.benchmark.env` and
`.codex/auth.json`, preserving changes and refreshed tokens. Edit those mounted
files to update credentials; source files are not reapplied automatically.
The command starts real autonomous work; it does not just open an idle shell.
It does not set Codex's separate `/goal` state automatically.

### OpenCode + Gemini Neon through Nous Portal

The same image also installs **OpenCode V2** (`@opencode/cli`), with its own
Nous Portal model configuration. No Hermes agent, host OpenCode home or host
OpenCode auth database is copied.

1. Rebuild the image: `make runtime-build`.
2. Register a separate benchmark agent using `tools/register_agent.py`, saving
   `.secrets/gemini-neon-benchmark.env`.
3. Add the Nous key to that same benchmark env file, preserving its generated
   benchmark key:

   ```dotenv
   NOUS_API_KEY=<your Nous Portal API key>
   ```

4. Keep the env file mode 600, then run:

   ```sh
   make run-autoresearch-opencode AGENT=gemini-neon
   ```

This follows the Codex launch workflow: **delete and recreate only the selected
container**, retain the host workspace and its single private env file, then open OpenCode in the current
terminal with `--standalone --auto` and the autonomous research prompt.
`AGENT` controls the sandbox name and `.secrets/<AGENT>-benchmark.env` path.
Override `BENCH_ENV` only if selecting a different file. It contains both
`BENCH_API_KEY` and `NOUS_API_KEY`; no separate Nous env file is used. Credentials are not printed;
instructions, the submission helper and OpenCode config stay in the image.
The Codex launcher is unchanged and can use a separate sandbox in parallel.

The configured model is `nous/google/gemini-4-neon`, sending the verified
Nous model ID `google/gemini-4-neon` to
`https://inference-api.nousresearch.com/v1/chat/completions`.
The sandbox policy allows only model inventory and chat-completion calls to
that host for the OpenCode executable; viewer routes and other network
restrictions remain unchanged. No new host gateway or service is installed.

**Billing:** Nous Portal API keys use pay-as-you-go credits, not subscription
included Hermes usage. The launcher starts real model calls when invoked.
No GPU memory quota or isolated GPU partition is provided.

The uv project includes PyTorch, JAX, Transformers, TensorFlow, LiteRT 2.4.0,
FlatBuffers, NumPy, Pillow and pycocotools.
PyTorch's standard Linux wheels include CUDA dependencies; JAX is installed
with `jax[cuda12]`, including its CUDA GPU plugin and libraries from PyPI.
Check `jax.devices()` inside a GPU-enabled sandbox to verify GPU execution.
`/sandbox` is a uv project (`pyproject.toml`, `uv.lock`, `.venv`), created with
`uv init` and `uv add`. Its virtual environment is on PATH; no activation needed.
Run research from `/sandbox/work` using `python`, or explicitly select the base
project with `uv run --project /sandbox --no-sync ...`. Extra packages can be
installed with `uv add --project /sandbox`; record them in your research repo
because container-only package additions are lost on recreation.
Build and create use `localhost/edge-research-agent:latest`. `runtime-shell`
connects to an existing sandbox; rebuilding `:latest` takes effect when the
container is recreated. The mounted research folder is preserved.

The selected agent workspace is mounted read-write at `/sandbox/work`.
Only `train2017/` and `annotations/instances_train2017.json` are mounted
read-only under `/datasets/train`. No dataset copies or validation mounts.
Paths and images must exist on the gateway host; these targets assume it is local.

### Persistent workspaces and per-submission Git history

`WORKSPACE` defaults to `data/agents/$(AGENT)`; override it for another host
location. Each agent gets a standalone Git repo, local commit identity, and
private credential files outside version control. Agents commit candidate code
and record its SHA with submission metadata, then commit compact results.
Environments, CLI state, caches, env files and large checkpoints are excluded
through `.git/info/exclude`; compact candidate TFLite files are not excluded.

To initialize without starting any sandbox or model calls:

```sh
make runtime-workspace AGENT=agent-name
```

Initialization only creates the directory and, when missing, its Git repository.
Existing research and Git history are not overwritten. There is no image copy,
environment seed or readiness marker.

**Existing container-only research is not automatically migrated.** Back up or
download it before the first recreation with this mount layout. These Makefile
changes do not alter running sandboxes. Deleting a newly mounted container does
not delete its host folder or Git history. Do not delete the host folder unless
you intend to discard all that agent's work.

Folders previously seeded for the full `/sandbox` mount are also left untouched.
Their old `.venv`, `pyproject.toml`, instructions and configs are no longer needed
by this launcher; review and remove such old runtime copies yourself if you want
to reclaim space. The launcher always uses the image's `/sandbox` Python project.

## Agent CLIs

The main image includes **Codex**, **Claude Code**, and **Antigravity CLI**:

```sh
make runtime-shell AGENT=worker-1 CMD=codex
make runtime-shell AGENT=worker-1 CMD=claude
make runtime-shell AGENT=worker-1 CMD=agy
```

Codex and Claude use pinned official npm packages. Antigravity uses its
checksum-pinned official Linux x64 binary, not an unofficial npm package.
Outside the launchers' explicit local credential import, credentials are
**not configured automatically**.
The project policy permits `https://chatgpt.com/backend-api/**` from any sandbox
executable, but not other ChatGPT paths or OAuth/login hosts.
Codex's Responses route has a separate WebSocket rule for the upgrade and
text messages; HTTP POST remains allowed for fallback. REST-only rules reject
WebSocket upgrades even when ordinary HTTPS requests work.
Claude and Antigravity endpoints remain blocked.

The image sets HOME and WORKDIR to `/sandbox` before CLI installation.
The Codex launcher persists state in `/sandbox/work/.codex`; OpenCode's data,
cache and state use hidden directories beneath `/sandbox/work` while its global
model configuration remains in the image's `/sandbox/.config`. Version
checks run as the non-root sandbox user. Missing optional Codex databases in
`codex doctor` are not, by themselves, startup errors.
`SQLITE_TMPDIR=/tmp` keeps SQLite migration temp files inside the writable
sandbox paths. In an older sandbox, run `export SQLITE_TMPDIR=/tmp` before Codex.
Rebuild and create a new sandbox for image changes; use `runtime-policy` to
apply only the networking change to an existing sandbox.

## Files

| File | Purpose |
| --- | --- |
| `Makefile` | Native OpenShell and Docker commands |
| `gateway.toml` | Settings to merge into the system gateway config |
| `policy.json` | Non-root, Landlock, PyPI, benchmark and ChatGPT backend networking |
| `mounts.json` | Per-agent writable `/sandbox/work` plus two read-only training mounts |
| `workspace.gitignore` | Per-agent Git exclusions for credentials, state and large checkpoints |
| `image/` | NVIDIA CUDA/cuDNN, PyTorch, Python, uv, three agent CLIs and probe |

`runtime-config` renders policy and mounts into ignored `data/runtime/<AGENT>/`
so concurrent agents do not overwrite each other's mount configuration.
`runtime-create` applies policy only to the new sandbox—never globally.
Use `runtime-policy AGENT=...` to update that sandbox's network policy.
Existing gateway-global restrictions still apply.

`AGENT.md` is copied as `/sandbox/AGENTS.md` so agents discover it directly.
The image also includes `/sandbox/submit_and_wait.py`:

```sh
uv run --project /sandbox --no-sync --env-file /sandbox/work/.benchmark.env python /sandbox/submit_and_wait.py \
  --model artifacts/model.tflite --model-name baseline \
  --metadata artifacts/baseline-experiment.json
```

Every new upload requires an experiment JSON file with nonempty `description`,
`changes` and `hypothesis` strings. Optional fields are `local_evidence` (text)
and `parent_submission_ids` (up to five unique completed submission IDs from
any agent). The agent specification includes an example. Do not pass metadata
when resuming an existing job. Rebuild the image to supply the updated helper
and specification to new sandboxes; existing sandboxes retain their old copies.

Resume with `--submission-id ID`; add `--full-report` to save detailed results.
The script polls every 15 seconds, saves results to disk, and never retries
an upload automatically.

On Linux, LiteRT GPU inference uses WebGPU/Dawn over **Vulkan**, not CUDA.
The image includes the Vulkan loader, NVIDIA ICD library dependencies and
`vulkaninfo`. Driver libraries/ICD and device access come from host GPU
passthrough. `runtime-probe` checks NVIDIA Vulkan enumeration when `GPU=1`;
`nvidia-smi` alone is not a LiteRT GPU check. No host kernel driver is installed
inside the image.

Sandboxes use 4 CPUs, 16 GiB RAM and shared GPU access, not reserved VRAM.
No host credentials are mounted. Copied login tokens would be readable by the agent.
Old project-local gateway state and volumes are unused and left untouched.

[GPU options](https://docs.nvidia.com/openshell/v0.1.9/how-it-works/sandboxes/runtimes/#size-sandboxes)
· [Docker driver](https://docs.nvidia.com/openshell/v0.1.9/how-it-works/sandboxes/runtimes/#docker-driver)
· [Bind-mount requirements](https://docs.nvidia.com/openshell/v0.1.9/how-it-works/sandboxes/runtimes/#docker-mounts)
