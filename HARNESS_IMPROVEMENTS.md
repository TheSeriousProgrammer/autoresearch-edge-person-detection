# Harness Improvement Ideas (TODO)

## Pi Profiling & Hardware-in-the-Loop Feedback

- [ ] **Pi op-level runtime heatmap / profiling (`pi-eval/`)**
  - Run a separate profiling pass **after** the official 100 timed invocations so profiling hooks never skew official FPS.
  - Profile inside XNNPACK (e.g., via LiteRT `benchmark_model --enable_op_profiling=true` or XNNPACK's internal profiler) rather than only top-level `TfLiteXNNPackDelegate` nodes.
  - Return a compact summary in full `GET /submissions/{id}` under `result["pi"]["op_profile"]` (omit from compact polling and `/leaderboard`):
    - Top 10–15 slowest ops (op type, shape, ms, % of total invoke time)
    - XNNPACK delegated percentage
    - Explicit list of non-delegated / CPU-fallback ops and graph splits
  - Zero validation leakage (runs on seeded random inputs on the Pi).

- [ ] **Pi-only architecture hot-test endpoint (`POST /pi-check`)**
  - Authenticated (`X-API-Key`), proxied through `benchmark/server.py` (sandboxes never talk to the Pi directly or see `BENCH_PI_TOKEN`).
  - Accepts an untrained/random-weight `.tflite` (≤ 32 MiB, same I/O contract) and returns real Pi 4 FPS, median/p95 ms, peak RSS, byte size, and op profile without touching `val2017` or polluting the leaderboard.
  - Simple mono-worker concurrency: share a single Pi lock (prioritizing official `pi_benchmark` jobs) + enforce a per-agent cooldown delay (e.g., 30–60s) to prevent Pi thermal throttling or queue starvation.
  - Optional shorter timing mode (e.g., 5 warmups + 30 timed runs) for ~2–3s turnaround.
  - Add `POST /pi-check` to the `benchmark` allowlist in `runtimes/policy.json`.

## Runtime & Infrastructure Cleanups

- [ ] **Framework GPU VRAM guards in `RUNTIME_ENV` (`runtimes/Makefile`)**
  - Add `--env TF_FORCE_GPU_ALLOW_GROWTH=true --env XLA_PYTHON_CLIENT_MEM_FRACTION=0.33` so TensorFlow/JAX don't greedily pre-allocate all VRAM when sharing a GPU across concurrent agents.
  - Optional: investigate NVIDIA MPS (`CUDA_MPS_PINNED_DEVICE_MEM_LIMIT`) if OpenShell exposes shared IPC (`--ipc=host`) for hard per-container VRAM caps.

- [ ] **Benchmark server HTML extraction (`benchmark/server.py`)**
  - Move the ~300 lines of inline HTML templates (`/view`, `/view/submissions/{id}`) into `benchmark/views.py` to keep `benchmark/server.py` focused on API routes and queue orchestration.

- [ ] **Remote-gateway `runtimes/Makefile` support**
  - Allow `runtime-workspace` / `runtime-create` to skip local `test -d "$(COCO)/train2017"` when targeting a remote `GATEWAY`.

## Training & Research Acceleration

- [ ] **Curated read-only pretrained teacher / backbone mount**
  - Provide an operator-vetted, read-only bind mount (e.g., `/models/pretrained` in `runtimes/mounts.json` + `filesystem_policy.read_only` in `runtimes/policy.json`) instead of opening HuggingFace/PyTorch Hub egress in the sandbox.
  - Strictly audit included weights for **zero COCO `val2017` contamination** (e.g., ImageNet-1K/22K backbones or operator-trained COCO `train2017`-only segmentation teachers, plus a small manifest JSON documenting each checkpoint's training data and license).
  - Document the mount and provenance rules in `runtimes/image/AGENT.md` (and note whether pretrained-assisted runs share or separate comparison groups).
