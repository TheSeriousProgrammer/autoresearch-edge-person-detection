# Raspberry Pi timing service

Develop in this folder locally. Copy its contents to `~/Programming/pi-eval` on the Pi; do not edit remote source.

```sh
uv sync --locked
uv run --locked --env-file .env python -m uvicorn pi_server:app --host 0.0.0.0 --port 8011 --workers 1
```

`.env` must contain `PI_BENCH_TOKEN` (at least 32 random characters). Optional: `PI_THREADS=2`, `PI_RSS_LIMIT_MIB=256`.

- `GET /health`: readiness/protocol.
- `POST /benchmark`: multipart `model`, `input_size`, `output_size`; `X-Benchmark-Token` authentication.
- uint8 RGB `[1,H,W,3]` input; raw uint8 `[1,h,w,1]` output codes **0/1**. No normalization or dequantization outside the model.
- CPU LiteRT/XNNPACK, fixed two-thread default, seeded random inputs, 10 warmups/20 s deadline, 100 timed calls/120 s deadline.
- Timing surrounds only `invoke()`. Output validation and input generation/copying are excluded.
- Model load/import deadline 30 s. A parent watchdog kills the process group on deadline, >256 MiB worker RSS, or any worker swap use.
- A global process lock and one async admission lock prevent concurrent benchmarks. Busy requests receive 409.

This is a LAN-only service: token authentication is not transport encryption. Do not expose it to the internet without TLS and network controls. A worker subprocess/resource limits are **not a security sandbox for hostile native-runtime exploits**. OpenShell/container isolation is deferred.
