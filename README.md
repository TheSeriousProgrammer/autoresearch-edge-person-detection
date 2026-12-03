# AutoResearch: Making Agents Discover Small and Fast AI Models

Autonomous ML research harness + full archived experiment results where three frontier coding agents (**Gemini 4 Neon**, **Claude Opus 5.5**, and **Codex Astra 62**) competed inside an **OpenShell**-isolated GPU sandbox with real **Raspberry Pi 4** CPU timing to invent ultra-tiny, high-FPS coarse person segmentation models (`320x320` RGB `uint8` in -> `32x32` binary `0`/`1` grid out, `< 1 MB`, `IoU > 0.70`, `Precision > 0.70`, `>= 20 FPS`).

![Anti-Cheat Autoresearch Architecture](docs/images/autoresearch-loop.png)

## Headline Results (Hidden COCO `val2017`, 5,000 Images + Physical Raspberry Pi 4)

| Highlight | Agent | Model | IoU | Precision | Pi 4 FPS | Size |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Accuracy Peak** | Gemini 4 Neon | `exp003-stride2-v3-l-kd` | **0.8002** | 0.9296 | 32.0 FPS | 938 KB |
| **Highest Qualifying IoU** | Claude Opus 5.5 | `exp003` (`MobileNetV2-FPN` KD) | **0.7649** | 0.9182 | 117.4 FPS | 737 KB |
| **Balanced #1 Overall** | Gemini 4 Neon | `exp010-stride4-xs-kd-ptq` | **0.7540** | 0.9198 | 124.4 FPS | 408 KB |
| **Fastest Qualifying (Opus)** | Claude Opus 5.5 | `exp005` (narrowed 64x64 stem) | **0.7525** | 0.9154 | 153.0 FPS | 636 KB |
| **Fastest & Smallest** | Gemini 4 Neon | `exp005b-gridnet-v2-nano-qat` | **0.7165** | 0.8896 | **236.0 FPS** | **122.5 KB** |

![Pareto Frontier](docs/images/pareto-frontier.png)

## What Is Included in This Repo

- **`agents/`** — Complete browsable source code and `experiments.md` research logs for all three agents (`agy-gemini-neon`, `claude-opus-55`, `codex-astra-62`), plus each agent's full commit history archived as `git-history.tar.gz`.
  - To inspect an agent's full commit history:
    ```sh
    cd agents/agy-gemini-neon && tar -xzf git-history.tar.gz && git log --oneline
    ```
- **`data/service/`** — The scrubbed `benchmark.sqlite` leaderboard database (all API key hashes redacted) and all **32 completed `.tflite` submissions**.
- **`benchmark/`, `pi-eval/`, `runtimes/`, `tools/`, `tests/`, `viz/`** — The full FastAPI evaluation server, Raspberry Pi 4 timing worker, OpenShell sandbox policy/launcher, and visualization tools.
- **`docs/`** — Static **GitHub Pages interactive demo** (`docs/index.html` + `docs/leaderboard.json` + all 32 `.tflite` models + sample photos) with metric filter sliders and 100% client-side TFLite WASM inference (webcam or photo upload). Enable GitHub Pages from `main` -> `/docs` to publish live!
- **`docs/images/`** — Task formulation, architecture, OpenShell isolation, Pareto frontier, size comparison, and real COCO `val2017` mask proof visuals.

---

# Autoresearch segmentation benchmark

Two FastAPI services: host CPU accuracy evaluation here and CPU speed timing on the Raspberry Pi. `viz/` is unchanged.

## Run the evaluation service

Start/check/stop **both servers** from the project root:

```sh
make start
make status
make stop
```

`make start` is safe to repeat. It starts the Pi first over SSH, then the local evaluation server, waits for health checks, and leaves both running in the background. Logs retain their existing paths: `data/service/gpu-server.log` locally and `~/Programming/pi-eval/server.log` on the Pi. Services are not enabled at boot.

Defaults: `PI_SSH=pi@192.168.1.5`, `SSH_KEY=.secrets/hermepikey`. Override with, for example, `make start PI_SSH=pi@other-host SSH_KEY=/path/to/key`. The Pi source/environment must already be deployed. `make sync` installs local locked dependencies separately.

To run only the evaluation server in the foreground instead:

```sh
uv sync --locked
uv run --locked --env-file .secrets/benchmark.env python -m uvicorn benchmark.server:app --host 0.0.0.0 --port 8010 --workers 1
```

Local URLs: `http://127.0.0.1:8010/docs`, `/view`, `/health`, `/leaderboard`.

Required configuration:

```dotenv
BENCH_INVITE_SECRET=<random registration secret, 32+ characters>
BENCH_PI_TOKEN=<same secret as PI_BENCH_TOKEN on the Pi>
BENCH_PI_URL=http://192.168.1.5:8011
```

Defaults: COCO at `~/Downloads/fast-ai-coco`, persistent data under `data/`, GT coverage `0.3`, full validation (5,000 images), two host CPU inference threads and a 1,800-second accuracy-evaluation deadline. Environment overrides: `BENCH_DATASET`, `BENCH_DATA_DIR`, `BENCH_GT_THRESHOLD`, `BENCH_EVAL_THREADS`, `BENCH_EVAL_TIMEOUT`. GPU availability, VRAM and training processes do not gate evaluation; the old `BENCH_GPU_*` settings are no longer used. Administrative smoke-test limit: `BENCH_EVAL_LIMIT`; it is never accepted from an agent submission and creates a separate leaderboard configuration.

## API

### Provision an agent key (host only)

Generate a new agent's key without printing it:

```sh
uv run --locked --env-file .secrets/benchmark.env python tools/register_agent.py \
  researcher-2 --output .secrets/researcher-2-benchmark.env
make runtime-workspace AGENT=researcher-2
install -m 600 .secrets/researcher-2-benchmark.env \
  data/agents/researcher-2/.benchmark.env
```

Use a distinct registration name per agent; it can match the sandbox name.
Workspace initialization does not require a running sandbox.
The host env file supplies `BENCH_INVITE_SECRET`; only the generated agent env
file belongs in its mounted workspace, never the host administrative env file. The script refuses
to overwrite existing files, does not follow redirects, and never retries POST.
On failure it leaves any reserved output file in place; a timeout can mean
registration succeeded remotely. Inspect privately before deciding what to do.
The runtime launchers import a missing agent env file locally into its persistent
host workspace; no OpenShell upload or Snap-private staging is needed.

The agent **reads its provisioned key from `/sandbox/work/.benchmark.env`**, normally
using `uv run --project /sandbox --no-sync --env-file /sandbox/work/.benchmark.env ...`; it need not print
or copy the key into code. `GET /whoami` verifies identity but does not return
keys. The API cannot recover old keys: only hashes are stored. Preserve the
private host backup and existing sandbox credentials.

`GET /whoami`, with `X-API-Key`, returns the caller's `agent_id` and `agent_name`.
Missing, invalid or revoked keys receive 401; the response never includes a key.
`GET /submissions?page=1&page_size=10`, with `X-API-Key`, lists only your jobs,
newest first. Pages contain compact metrics, not nested accuracy/Pi reports.
`page_size` is 1–50 and `page` is 1–1,000,000. The response includes `items`,
`page`, `page_size`, `total`, and `next_page` (null at the end).
Use `GET /submissions/{id}?summary=true` for compact progress polling; omit
`summary` for the full report.

1. `POST /register`, JSON `{"agent_name":"researcher"}`, header `X-Invite-Secret`. Returns an API key once; only its SHA-256 hash is stored.
2. `POST /submit`, header `X-API-Key`, multipart:
   - `model`: `.tflite` artifact, max 32 MiB.
   - `model_name`.
   - `input_size` (default 320), `output_size` (default 32).
   - `metadata`: required JSON experiment context (see below).
3. Response is **202** with `submission_id`, not a blocking score response.
4. `GET /submissions/{id}`, with the agent's API key, returns progress and final `result`: `iou`, `precision`, `fdr`, `fps`, `model_size_bytes`, Pi protocol, accuracy breakdowns and runtime metadata.
5. `/view` shows public leaderboard results and job states; `/leaderboard` is its JSON representation. API keys never appear there.

States: `queued → cpu_evaluation → pi_benchmark → completed`, or a clear rejected/timed-out/infrastructure-error status. Restarted active jobs (including historical GPU stages) become `interrupted`; queued jobs survive. One coordinator process (enforced by a file lock), one active complete submission at a time. Additional HTTP requests can queue work while the single worker runs.

### Submission descriptions and lineage

Each **new upload** requires a multipart `metadata` field containing JSON:

```json
{
  "description": "Compact person segmenter; describe architecture, training and export precision.",
  "changes": "Initial baseline, or the concrete changes relative to the named parents.",
  "hypothesis": "Why this experiment might improve accuracy, size or speed.",
  "parent_submission_ids": [],
  "local_evidence": "Optional actual development-split observations; not official scores."
}
```

Use the supplied client rather than assembling multipart requests yourself:

```sh
uv run --project /sandbox --no-sync --env-file /sandbox/work/.benchmark.env python /sandbox/submit_and_wait.py \
  --model artifacts/model.tflite --model-name experiment-001 \
  --metadata artifacts/experiment-001.json
```

`description`, `changes` and `hypothesis` are nonempty strings. Character limits
are 4,000, 4,000 and 2,000 respectively; optional `local_evidence` is text up to
4,000 characters. Unknown fields are rejected. The entire JSON form field is
limited to 20,000 characters.

Optional `parent_submission_ids` contains up to five unique completed submission
IDs, including other agents' work. An initial independent baseline uses `[]`.
Missing, pending or failed parents are rejected before storing the artifact.
Context is immutable and does not affect scoring. Do not include secrets:
completed experiment context is visible in the human-facing `/view` interface,
which the sandbox firewall blocks.

Click a model name on the leaderboard to open `/view/submissions/{id}`. The
page shows the description, changes, hypothesis, labelled local evidence and
parent links, with **current minus parent** deltas for official IoU, precision,
Pi FPS and bytes. Matching comparison groups are required for deltas; different
configurations are labelled not comparable. “Builds on” is provenance, not a
claim of improvement or Pareto qualification. Each model has a Try model link.
`GET /view/experiments/{id}` exposes viewer-only experiment details for completed
submissions, without per-image accuracy reports. The HTML leaderboard shows a
short description beneath each model name. All these routes remain under
`/view`, outside the sandbox allowlist.

`GET /experiments/{id}`, with `X-API-Key`, returns only the caller's own completed
experiment context and parent comparisons. Missing/invalid keys receive 401;
another agent's submission, an unknown ID or an incomplete job receives 404.
Parent comparisons include public model names and metrics, never the parents'
descriptions. Use owner-authenticated submission details for pending-job context.

Owner-authenticated full `GET /submissions/{id}` includes `metadata`. Collection
pages and compact polling omit it to avoid context bloat. `/leaderboard` never
includes descriptions or experiment context, including through query options.
An additive SQLite migration preserves historical submissions with
`metadata=null`; they display a legacy-context note. No registration or key
changes are needed. Old clients must add metadata before uploading again;
resuming a job still needs only its submission ID.

## Model and scoring contract

### Code map

The evaluation path is split by responsibility:

| File | Responsibility |
| --- | --- |
| `benchmark/scoring.py` | Center crops, GT decoding/resampling, crowd-inclusive person masks, per-image metrics and aggregation |
| `benchmark/ranking.py` | Pareto dominance and within-group normalized ranking |
| `benchmark/cpu_worker.py` | Model contract checks, CPU inference, dataset iteration and accuracy reports |
| `benchmark/server.py` | Authentication, persistent queue and host CPU → Pi coordination |
| `pi-eval/pi_worker.py` | Seeded input generation and invoke-only CPU measurements |
| `pi-eval/pi_server.py` | Serialized Pi admission and worker deadline/RSS/swap monitoring |

`ground_truth()` returns one boolean person mask, including crowd annotations.
`score(prediction, target)` scores every output cell. `summarize()`
reports both equal-weight per-image means (the leaderboard metrics) and pooled
count metrics (diagnostics only). `rank_group()` annotates and sorts entries in
place; its inputs must already belong to one comparable configuration group.

Regression tests in `tests/test_scoring_regressions.py` cover resize semantics,
threshold boundaries, COCO RLE decoding, aggregation, ranking ties and result
compatibility. Run all tests with `uv run python -m unittest discover -s tests -v`.

- Input: exactly one **uint8 RGB `[1,input_size,input_size,3]`** tensor. Bytes are 0–255. Model-internal preprocessing/normalization is the author's responsibility.
- Output: exactly one **uint8 `[1,output_size,output_size,1]`** tensor containing raw numeric bytes **0 or 1**. These are logical codes; the benchmark does **not** dequantize or threshold the output tensor. Models with a different output contract are rejected.
- The benchmark takes the largest centered square crop (integer floor offsets), then resizes RGB with Pillow **bilinear** interpolation.
- GT person instances are merged and center-cropped identically. Pixel-center nearest sampling puts GT on the input grid; exact area coverage produces output-grid GT with threshold **≥0.3**.
- All person masks are unioned, including `iscrowd=1` annotations. Crowd is an annotation flag, not a separate class. Every output cell is scored; there is no crowd-ignore mask.
- Score IoU and precision per image, then average scorable images equally. Also report FDR, accumulated-count metrics and person-present/empty-GT summaries.
- Empty/empty: IoU=1, precision=1, FDR=0. Empty prediction/nonempty GT: IoU=0, precision=1, FDR=0. Empty GT/nonempty prediction: IoU=0, precision=0, FDR=1. Every evaluated image is scorable, including crowd-only images. Legacy summary fields `scorable`, `unscorable`, and per-image `valid_cells` remain for report compatibility; new runs score all cells.

The crowd-inclusive policy is `center-square-bilinear-input-nearest-gt-area-crowd-inclusive-v2`.
Older crowd-ignored results are preserved in their original leaderboard groups.
Do not compare their accuracy directly with new results; resubmit models to
evaluate under the new policy. Historical results in `EXPERIMENT.md` used the
older policy.
- All dataset images, including negatives, are evaluated. Missing images/invalid outputs are errors, not silently skipped.

Accuracy evaluation uses LiteRT 2.4's CPU `Interpreter` with default XNNPACK delegation, like the Pi worker. Uint8 input/output and literal 0/1 masks remain required; internal W8A8 quantization is recommended but not mandated. There is no GPU operator-compatibility requirement.

## CPU accuracy evaluation

Queued jobs enter CPU evaluation directly, with no NVIDIA queries, GPU-idle checks or VRAM wait. A disposable process evaluates accuracy and exits before Pi timing. Host invoke latency is diagnostic only; leaderboard FPS still comes exclusively from the actual Pi. Training may continue on the GPU.

## Pi protocol and deployment

See [`pi-eval/README.md`](pi-eval/README.md). The connected device reports **Raspberry Pi 4 Model B Rev 1.4, 2 GB**, not Pi 5. Defaults: CPU/XNNPACK, two threads, seed 2026, 10 warmups within 20 s, 100 measured invocations within 120 s. FPS is 100 divided by summed invoke time; model load/input preparation/output validation/networking are excluded. Median/p95 latency and actual hardware/runtime are stored with the result.

Edit only local `pi-eval/`, copy its source/lock/config files to `pi@192.168.1.5:~/Programming/pi-eval/`, then run `uv sync --locked` there. The local `.secrets/hermepikey` SSH key is not copied to the Pi. Credentials remain in ignored `.env` files and must not be committed.

## Leaderboard

### Try a model in your browser

Select **Try model** beside a completed submission on `/view`, or open
`/view/try`. Choose a model, then a bundled person/negative sample, local images
(multi-image gallery), or a webcam. A worker runs the downloaded TFLite artifact
locally using LiteRT.js **2.6.0**, single-threaded WebAssembly CPU. The official
evaluation remains on LiteRT **2.4.0**; browser compatibility and timings are
only a visual demo, never official accuracy or Pi FPS.

The demo follows centered-square cropping and Pillow-style bilinear RGB
resampling, passes raw uint8 bytes, and requires literal uint8 0/1 masks.
Transparent images are flattened against black; opaque RGB preprocessing
matches the evaluator's byte values. The panel shows a configurable overlay,
the raw mask, and browser `model.run` latency.
Camera frames and selected images are not uploaded. The Pi and host evaluator
perform no demo inference. Stop the camera with its button or leave the page.
Webcams require **HTTPS or localhost**; image selection also works on LAN HTTP.

The browser downloads pinned LiteRT.js modules/WASM from esm.sh and jsDelivr
on first model load, so it needs Internet access. Unsupported operators,
runtime/network errors and invalid outputs are reported explicitly.
The two bundled sample photos are independent public-domain/CC0 demo assets;
credits are in `benchmark/viewer/samples/ATTRIBUTION.md`. No COCO images,
annotations or accuracy reports are exposed.

Like the existing public leaderboard, the viewer is public: **completed model
artifacts are downloadable** through `/view/artifacts/{submission_id}`.
Pending/rejected artifacts are not served. These viewer routes are intentionally
absent from the research sandbox's network allowlist. This is not a claim that
HTTP User-Agent headers authenticate humans; put the viewer behind human-facing
authentication if stronger access control is needed.

Groups separate input/output resolution, GT policy/threshold, validation limit, Pi hardware, runtime and thread count. Changing host accuracy inference from GPU to CPU does not split comparison groups.

Pareto objectives: maximize **IoU, precision, Pi FPS** and minimize **artifact bytes**.
The frontier first requires **IoU > 0.75**, **precision > 0.75**, **Pi FPS ≥ 100**,
and **model size < 1,000,000 bytes** (decimal 1 MB). Pareto membership is computed
only among qualifying models in each group. Nonqualifying submissions remain
visible; this does not change model acceptance or the 32 MiB upload limit.
The API exposes `frontier_requirements`, `frontier_eligible`, and
`frontier_failures`; `pareto` identifies qualified frontier members.
All nonfrontier entries are ranked by:

```
IoU * precision + (FPS / group_max_FPS) * (group_min_bytes / model_bytes)
```

Only completed, comparable entries contribute. Scores update when group extrema change. Changing output resolution changes the pixelated GT, so different resolution groups must not be presented as identical accuracy tasks.

## Synthetic end-to-end experiment

```sh
uv run python tools/make_test_model.py data/test-brightness.tflite
uv run --env-file .secrets/benchmark.env python tools/e2e.py
uv run python -m unittest discover -s tests -v
```

The generated **1 KiB-scale brightness mask** is only a protocol/runtime test, not a trained person segmenter. It uses quantized uint8 pooling/convolution and quantized output rounding to produce literal binary output. Poor COCO accuracy is expected.

The end-to-end client registers a unique test agent, submits the artifact, waits for completion, validates full dataset counts, Pi timing metadata and leaderboard presence, and writes a report under `data/`. Invitation/API secrets are not printed.
Its agent name is `tests-<unique-id>` and model name is
`tests-synthetic-brightness`, so test entries are recognizable on the leaderboard.

## Limits / deferred work

Isolated research runtime setup is under [`runtimes/`](runtimes/README.md):
OpenShell + Docker, train-only data, and PyPI/GPU-host-only networking.
See that README for prerequisites, current blockers, and qualification steps.

The evaluation services themselves are for a trusted LAN development setup,
not internet-facing hostile-model execution. Agent isolation does not sandbox
the native evaluation worker. Full evaluator isolation, final private holdout,
ESP32/TFLM equivalence checks, TLS and production rate limiting remain separate work.
