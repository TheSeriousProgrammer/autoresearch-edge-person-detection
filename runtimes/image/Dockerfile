FROM docker.io/library/node:24-bookworm-slim AS node

FROM docker.io/nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

# Host-only image build can use registries; sandbox egress remains PyPI + eval.
# LiteRT's Linux WebGPU backend needs Vulkan; NVIDIA's ICD also needs EGL/X11/Xext
# libraries even for headless compute. vulkan-tools provides the diagnostic CLI.
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3.12 python3.12-venv python-is-python3 ca-certificates git curl libstdc++6 libatomic1 \
        libvulkan1 vulkan-tools libegl1 libx11-6 libxext6 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9.14 /uv /usr/local/bin/uv
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -s /usr/local/lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx

# Establish the runtime home before any agent installation or startup.
RUN groupmod --new-name sandbox ubuntu \
    && usermod --login sandbox --home /sandbox --groups '' ubuntu \
    && mkdir -p /sandbox/.codex/log /sandbox/.claude /datasets/train /opt/agent \
    && chown -R 1000:1000 /sandbox
ENV HOME=/sandbox CODEX_HOME=/sandbox/.codex CLAUDE_CONFIG_DIR=/sandbox/.claude

# SQLite can select /var/tmp even though Landlock blocks writes there.
# Force /tmp so Codex's SQLite migration 23 can create its temporary files;
# without this it fails with SQLITE_CANTOPEN (code 14), not DB corruption.
# TMPDIR gives other tools the same policy-approved temporary directory.
ENV SQLITE_TMPDIR=/tmp TMPDIR=/tmp
ENV UV_CACHE_DIR=/sandbox/.cache/uv UV_PYTHON_DOWNLOADS=never UV_HTTP_TIMEOUT=300
ENV UV_DEFAULT_INDEX=https://pypi.org/simple PIP_INDEX_URL=https://pypi.org/simple PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /sandbox

# Install CLIs during the trusted image build, not through sandbox npm access.
RUN npm install --global --no-audit --no-fund --cache /tmp/npm-cache \
        @openai/codex@0.172.0 @anthropic-ai/claude-code@2.1.332 @opencode/cli@2.4.2 \
    && npm cache clean --cache /tmp/npm-cache --force

# Antigravity's official Linux x64 CLI (agy), checksum-pinned; not an npm shim.
ARG AGY_URL=https://storage.googleapis.com/antigravity-public/antigravity-cli/1.5.19-4821414830800896/linux-x64/cli_linux_x64.tar.gz
ARG AGY_SHA512=8160da6ceef2b7b62bb4a630b54b3fb4ee5283377509230736880c4ba4815e848a25cf346954a98134b647eb2f5d34e0364e77fbf74367ffd7dc29c525ddd82d
RUN curl --fail --location --retry 3 --output /tmp/agy.tar.gz "${AGY_URL}" \
    && printf '%s  /tmp/agy.tar.gz\n' "${AGY_SHA512}" | sha512sum --check - \
    && tar -xzf /tmp/agy.tar.gz -C /usr/local/bin --transform='s/^antigravity$/agy/' antigravity \
    && chmod 755 /usr/local/bin/agy \
    && rm /tmp/agy.tar.gz

ENV DISABLE_AUTOUPDATER=1 DISABLE_UPDATES=1
ENV CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 ENABLE_CLAUDEAI_MCP_SERVERS=false CLAUDE_CODE_DISABLE_ARTIFACT=1

# Root-run CLI installers can recreate HOME caches (including .cache) as root.
# Restore workspace ownership after installation so uv and the runtime user can
# write their caches; the earlier chown alone does not cover these new files.
RUN chown -R 1000:1000 /sandbox
USER 1000:1000
# Keep Python dependencies in the sandbox's uv project, not system Python.
# Pin LiteRT to the evaluator; TensorFlow exports TFLite and FlatBuffers inspects it.
# NumPy/Pillow/pycocotools support model checks, image preparation and COCO masks.
# JAX's CUDA 12 extra installs its GPU plugin and CUDA libraries from PyPI,
# matching the CUDA 12 base. Plain jax would install only the CPU backend.
# Image builds need no GPU; verify actual GPU devices after sandbox creation.
RUN uv init --bare --vcs none --python 3.12 \
    && uv add torch 'jax[cuda12]' transformers tensorflow ai-edge-litert==2.4.0 flatbuffers numpy pillow pycocotools httpx \
    && uv run --no-sync python -c 'import jax, torch, tensorflow, flatbuffers, numpy, PIL, pycocotools; from importlib.metadata import version; from ai_edge_litert.interpreter import Interpreter; from ai_edge_litert.compiled_model import CompiledModel; print(torch.__version__, torch.version.cuda, tensorflow.__version__, jax.__version__, version("jax-cuda12-plugin"), version("jax-cuda12-pjrt"))' \
    && uv cache clean
ENV VIRTUAL_ENV=/sandbox/.venv
ENV PATH="/sandbox/.venv/bin:${PATH}"
# Never initialize CLI state as root.
RUN codex --version && claude --version && agy --version && opencode --version
# Version checks skip SQLite migrations. Exercise startup without credentials
# or prompts in a disposable home so a broken migration fails the image build.
RUN test_home="$(mktemp -d /sandbox/codex-startup.XXXXXX)" \
    && CODEX_HOME="$test_home" codex app-server --stdio </dev/null \
    && rm -r "$test_home"
# Keep frequently edited project files after dependency installation so changes
# to instructions or helpers do not invalidate the expensive uv install layer.
# AGENTS.md is discovered by coding agents in their working directory.
COPY --chown=1000:1000 AGENT.md /sandbox/AGENTS.md
COPY --chown=1000:1000 submit_and_wait.py /sandbox/submit_and_wait.py
COPY probe.py /opt/agent/
COPY --chown=1000:1000 opencode.json /sandbox/.config/opencode/opencode.json
ENTRYPOINT []
CMD ["/usr/bin/sleep", "infinity"]
