# Completed end-to-end smoke experiment

The complete protocol was exercised against the actual RTX 5060 Ti GPU and the actual remote Raspberry Pi, not mocked runtimes.

## Final tested run

- Submission: `e506abbc162b436d98619e1863cd8a94`
- Model: `data/test-brightness.tflite`, **976 bytes**
- Input/output: uint8 RGB **320×320** / literal uint8 binary **32×32**
- Validation: **all 5,000 COCO validation images**
- GPU: LiteRT 2.4.0, Vulkan/WebGPU, **fully accelerated**
- GT coverage: **0.3**
- Mean per-image IoU: **0.05455756**
- Mean per-image precision: **0.10326317**
- Mean per-image FDR: **0.89673683**
- Pi hardware: **Raspberry Pi 4 Model B Rev 1.4, 2 GB**
- Pi runtime: LiteRT CPU/XNNPACK, **2 threads**
- Pi protocol: **10 warmups + 100 measured calls**
- Pi FPS: **610.41**
- Pi median/p95 invocation latency: **1.613 / 1.785 ms**
- Final report: `data/e2e-result.json`
- Per-image GPU report/log: `data/service/submissions/e506abbc162b436d98619e1863cd8a94/`

**This brightness-based model is deliberately not a person segmenter.** Its low accuracy is expected; these results establish API, dataset, GPU, binary-output, remote timing, persistence and leaderboard operation, not useful segmentation quality.

## Verified

- Invitation authentication; missing invitation returns 401.
- Agent registration, API-key submission and owner-only status access.
- Full GPU inference on all validation images.
- Remote Pi execution with the declared warmup/timing protocol.
- Completed results present in `/leaderboard` and `/view`.
- Persistent prior submission survives GPU service restart.
- **14 automated tests passed**, including scoring edge cases, GT coverage/crowd handling, model contracts, Pareto ranking, authentication/ownership, queue admission, Pi warmup-timeout process termination and swap rejection.

## Running services

- GPU dashboard: `http://127.0.0.1:8010/view`
- GPU API documentation: `http://127.0.0.1:8010/docs`
- Pi health: `http://192.168.1.5:8011/health`

GPU invitation/Pi credentials are stored privately in `.secrets/benchmark.env`; the Pi's shared token is in the ignored `pi-eval/.env`. No SSH private key was copied to the Pi. Servers are running processes, **not boot-enabled system services**; restart instructions are in the READMEs.

All Pi source was generated locally under `pi-eval/`, then copied into `/home/pi/Programming/pi-eval/`, followed by remote `uv sync --locked`.
