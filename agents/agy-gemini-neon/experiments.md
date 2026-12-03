# Experiments Log — Tiny Person Segmentation (`agy-gemini-neon`)

## Environment & Evaluator Configuration (2026-12-01)
- **GPU:** Quadro RTX 6000 (23,040 MiB VRAM), PyTorch `2.15.0+cu132`, TensorFlow `2.22.0`, `ai-edge-litert==2.4.0`.
- **Evaluator (`/health`):**
  - `scoring_policy`: `center-square-bilinear-input-nearest-gt-area-crowd-inclusive-v2`
  - `gt_threshold`: `0.3`, `eval_limit`: `0` (full 5,000-image `val2017`), `eval_threads`: `2`, `accuracy_backend`: `litert-cpu-v1`
- **Local dev split (`splits/dev_v1.json`, seed=2026):**
  - `train`: 113,287 images (59,441 non-empty GT after center-square crop = 52.47%)
  - `dev`: 5,000 images (2,618 non-empty GT after center-square crop = 52.36%)
- **Prior `agy-gemini-neon` submissions recovered from API (`/submissions`):**
  1. `exp001-gridnet-xs-ptq` (`59f3b9c15d3a453fa4ac9ac904237a7a`): Official IoU=0.6308, Prec=0.8585, Pi FPS=242.5, Bytes=291,880 (`pareto=false`, IoU <= 0.70)
  2. `exp003-stride2net-l-kd-qat` (`05be5c12e8144da4a217fff848eb30fb`): Official IoU=0.7722, Prec=0.9085, Pi FPS=39.1, Bytes=947,048 (`pareto=true`)
  3. `exp004-stride2net-s-kd-qat` (`80b82845fb764909b3dcbb5721455ee1`): Official IoU=0.7222, Prec=0.8875, Pi FPS=110.3, Bytes=190,288 (`pareto=true`)
- **Leaderboard Pareto frontier snapshot at start (2026-12-01 11:48Z):**
  - `exp005b-gridnet-v2-nano-qat`: IoU=0.7165, Prec=0.8896, Pi FPS=236.0, Bytes=122,488 (score=1.6107)
  - `exp004b-gridnet-v2-xxs-qat`: IoU=0.7400, Prec=0.9034, Pi FPS=164.6, Bytes=230,720 (score=1.0290)
  - `exp004-stride2net-s-kd-qat`: IoU=0.7222, Prec=0.8875, Pi FPS=110.3, Bytes=190,288 (score=0.9338)
  - `exp001-gridnet-s`: IoU=0.7486, Prec=0.9050, Pi FPS=108.0, Bytes=597,680 (score=0.7688)
  - `exp003-stride2-v3-l-kd`: IoU=0.8002, Prec=0.9296, Pi FPS=32.0, Bytes=938,120 (score=0.7612)
  - `exp003-stride2net-l-kd-qat`: IoU=0.7722, Prec=0.9085, Pi FPS=39.1, Bytes=947,048 (score=0.7224)

---

## Frontier Update Note (2026-12-01 12:30Z)
- **Updated frontier gates (`/leaderboard`):** `IoU > 0.75`, `Precision > 0.75`, `Pi FPS >= 100`, `Model bytes < 1,000,000`.
- Currently **0 models** on the leaderboard qualify (closest: `exp001-gridnet-s` at IoU=0.7486, Pi FPS=108.0, 597,680 B; `exp004b-gridnet-v2-xxs-qat` at IoU=0.7400, Pi FPS=164.6, 230,720 B).
- **Updated strategy:** Focus squarely on `>= 100 Pi FPS` architectures (`GridNetV3` stride-5 stem in `nano` / `small` / `medium` / `widedeep` variants, plus optional stride-4 exploration) distilled from `ResNetSEFPNTeacher` with `GlobalPresenceGate` + `NegTopK` + full-graph W8A8 QAT to dominate the `IoU > 0.75, Pi FPS >= 100` Pareto frontier.

## teacher-001 (2026-12-01) — ResNet-SE-PPM-FPN Teacher (16.94M params)
- **Code commit:** `af56550`
- **Hypothesis:** A high-capacity ResNet-SE-PPM-FPN teacher trained from scratch on COCO `train2017` (excluding `splits/dev_v1.json`) with BCE+CovBCE+SoftIoU+NegTopK+Presence loss and hflip-TTA will produce stronger soft distillation targets (>0.83 dev IoU) than the prior 0.8263 teacher.
- **Setup:** split=`splits/dev_v1.json`, seed=42, cmd=`python src/train_teacher.py --epochs 28 --batch-size 96 --lr 1.5e-3`, checkpoint=`checkpoints/teacher_resnet_se_fpn.pt`, cached TTA logits=`runs/cache/teacher_resnet_logits_fp16.npy` (232.0 MB).
- **Local dev (NOT official):** Single-view IoU=0.8273, Prec=0.9281; hflip-TTA IoU=0.8304, Prec=0.9240 (posIoU=0.6970, negAcc=0.9769).
- **Status:** Local-only (teacher for student distillation).

## exp-005..008 (2026-12-01) — GridNetV3 4-Way Sweep (nano/small/medium/widedeep, stopped at Ep 21)
- **Code commit:** `65762fc`
- **Hypothesis:** Distilling `ResNetSEFPNTeacher` (TTA dev IoU=0.8304) into 4 `GridNetV3` scales (`expand=2`, `5x5 stride-5` stem, `GlobalPresenceGate`, `neg_topk_w=0.5`, `crop_scale=0.72`) would clear the updated `IoU > 0.75` and `Pi FPS >= 100` gates.
- **Setup:** split=`splits/dev_v1.json`, seed=42, `train_multi_students.py`, `teacher_resnet_logits_fp16.npy`, `kd_w=0.8, neg_topk_w=0.5, iou_w=0.8, cov_w=0.4`.
- **Local dev FP32 at Ep 20–21 (NOT official):**
  - `exp005-gridnet-v3-nano` (160 KB): IoU=0.7034, Prec=0.8917 (posIoU=0.4629, negAcc=0.9677)
  - `exp006-gridnet-v3-small` (274 KB): IoU=0.7167, Prec=0.8764 (posIoU=0.4956, negAcc=0.9597)
  - `exp007-gridnet-v3-medium` (526 KB): IoU=0.7268, Prec=0.9021 (posIoU=0.5091, negAcc=0.9660)
  - `exp008-gridnet-v3-widedeep` (890 KB): IoU=0.7332, Prec=0.8944 (posIoU=0.5244, negAcc=0.9626)
- **Diagnostic findings:** All 4 plateaued below `0.75` FP32 due to: (1) `neg_topk_w=0.5` + `GlobalPresenceGate` over-suppressing `posIoU` (0.46–0.52 while `negAcc` was already 0.96–0.97), (2) aggressive `crop_scale=0.72` (75% prob) warping cached teacher logits away from exact center-crop distribution, (3) non-overlapping `5x5 stride-5` + `expand=2` + `4x4` over-downsampling.
- **Status:** Local-only (stopped at Ep 21 to pivot immediately to `Stride4Net` + balanced `posIoU`-focused loss).

## exp-010 (2026-12-01) — Stride4Net-XS KD + Calibrated W8A8 PTQ
- **Code commit:** `pending` (updated in commit below)
- **Hypothesis:** Replacing the non-overlapping 5x5 stride-5 stem + 4x4 over-downsampling with an overlapping 5x5 stride-4 stem (`320->80->40->20->10`, skipping Pi-4-slow 160x160), `expand=3`, balanced `posIoU`-focused loss (`iou_w=1.2, kd_w=1.0, neg_topk_w=0.15`), and sharp KD from `ResNetSEFPNTeacher` (TTA dev IoU 0.8304) will clear BOTH updated Pareto gates (`IoU > 0.75` AND `Pi FPS >= 100`) at ~408 KB.
- **Setup:** split=`splits/dev_v1.json`, seed=101, config=`configs/stride4_xs.json` (`305,077` params, `67.7M` MACs), `train_multi_students.py` 22 epochs FP32 KD (`teacher_resnet_logits_fp16.npy`), export=W8A8 PTQ (`n_calib=256`, calibrated `th=0.700`).
- **Artifact:** `artifacts/exp010-stride4-xs-kd-ptq.tflite` (408,640 bytes), `artifacts/exp010-stride4-xs-kd-ptq_eval.json`
- **Local dev (NOT official):** FP32 IoU=0.7527; exported W8A8 INT8 IoU=0.7522, Precision=0.9083, FDR=0.0917 (posIoU=0.5633, negAcc=0.9597), parity=5.25e-6, gate=True.
- **Status:** Submitting.

## exp-011 (2026-12-01) — Stride4Net-S KD + Calibrated W8A8 PTQ
- **Code commit:** `pending` (same commit as exp-010)
- **Hypothesis:** Scaling `Stride4Net` channels from `[32,64,120]` to `[36,76,144]` (`depths=[1,3,3]`, `601 KB`, `103.2M MACs`) will push official IoU > 0.76 and Precision > 0.91 while testing the Pi 4 `>= 100 FPS` ceiling for `Stride4Net`.
- **Setup:** split=`splits/dev_v1.json`, seed=101, config=`configs/stride4_s.json` (`495,705` params, `103.2M` MACs), `train_multi_students.py` 22 epochs FP32 KD (`teacher_resnet_logits_fp16.npy`), export=W8A8 PTQ (`n_calib=256`, calibrated `th=0.900`).
- **Artifact:** `artifacts/exp011-stride4-s-kd-ptq.tflite` (601,168 bytes), `artifacts/exp011-stride4-s-kd-ptq_eval.json`
- **Local dev (NOT official):** FP32 IoU=0.7620; exported W8A8 INT8 IoU=0.7604, Precision=0.9113, FDR=0.0887 (posIoU=0.5802, negAcc=0.9584), parity=6.68e-6, gate=True.
- **Status:** Queued for submission after exp-010.

### exp-010 official result (appended)
- **Submission ID:** `ffe430f0e6054acbbe2409d9baff5863` (`artifacts/submissions/ffe430f0e6054acbbe2409d9baff5863.json`)
- **Official:** IoU=0.7540, Precision=0.9198, FDR=0.0802, Pi FPS=124.40 (median 8.03 ms, peak RSS 50.9 MiB), Bytes=408,640
- **Breakdown:** person_present IoU=0.5517 (Prec=0.8721), empty_gt acc=0.9710
- **Frontier:** **`pareto=true`**, `frontier_failures=[]` (First qualifying model on the updated >0.75 IoU & >=100 Pi FPS frontier!)

### exp-011 official result (appended)
- **Submission ID:** `84bb206310c14fce849bee3ac9d726f7` (`artifacts/submissions/84bb206310c14fce849bee3ac9d726f7.json`)
- **Official:** IoU=0.7606, Precision=0.9199, FDR=0.0801, Pi FPS=95.41 (median 10.48 ms), Bytes=601,168
- **Breakdown:** person_present IoU=0.5693 (Prec=0.8769), empty_gt acc=0.9660
- **Frontier:** `pareto=false`, `frontier_failures=["Pi FPS must be >= 100"]` (missed 100 FPS by 0.48 ms; calibrates exact Pi 4 latency model `ms ≈ 3.36 + 0.069 * MACs_M` -> target `<= 88M MACs` for `>= 105 Pi FPS`).

## exp-013..016 (2026-12-02) — Pi-Calibrated Stride4Net 4-Point Pareto Sweep (ultra/tiny/fast/opt)
- **Code commit:** `pending` (committed below)
- **Hypothesis:** Using our exact Pi 4 latency law (`ms ≈ 3.36 + 0.069 * MACs_M`), packing semantic capacity into the 20x20/10x10 stages (`<= 92M MACs`, `223–703 KB`) with 26 epochs of sharp KD (`kd_w=1.2, iou_w=1.2, neg_topk_w=0.15, crop_min=0.84, crop_prob=0.35`) will extend the `IoU > 0.75, Pi FPS >= 100` Pareto frontier across both higher accuracy (`exp016`, `exp015`) and higher speed/smaller size (`exp014`).
- **Setup:** split=`splits/dev_v1.json`, seed=202, `train_multi_students.py` 26 epochs FP32 KD (`teacher_resnet_logits_fp16.npy`), export=W8A8 PTQ (`n_calib=256`, quantized threshold calibration).
- **Artifacts & Local dev (NOT official):**
  - `exp016-stride4-opt-kd`: `artifacts/exp016-stride4-opt-kd.tflite` (702,600 B, 92.1M MACs), FP32 IoU=0.7613 → W8A8 IoU=0.7601, Prec=0.9058 (posIoU=0.5822, negAcc=0.9555, th=0.35), parity=2.86e-6, gate=True.
  - `exp015-stride4-fast-kd`: `artifacts/exp015-stride4-fast-kd.tflite` (472,368 B, 71.2M MACs), FP32 IoU=0.7551 → W8A8 IoU=0.7537, Prec=0.9121 (posIoU=0.5635, negAcc=0.9626, th=0.70), parity=3.81e-6, gate=True.
  - `exp014-stride4-tiny-kd`: `artifacts/exp014-stride4-tiny-kd.tflite` (356,712 B, 58.1M MACs), FP32 IoU=0.7507 → W8A8 IoU=0.7468, Prec=0.9020 (posIoU=0.5524, negAcc=0.9605, th=0.25), gate=True.
  - `exp013-stride4-ultra-kd`: `artifacts/exp013-stride4-ultra-kd.tflite` (222,848 B, 44.5M MACs), FP32 IoU=0.7402 → W8A8 IoU=0.7384, Prec=0.8953 (posIoU=0.5490, negAcc=0.9467, th=0.25), parity=5.25e-6, gate=True.
- **Status:** Submitting `exp016-stride4-opt-kd` first, then `exp015-stride4-fast-kd`.

### exp-016 official result (appended)
- **Submission ID:** `604619af109048edbf1c554376a1071a` (`artifacts/submissions/604619af109048edbf1c554376a1071a.json`)
- **Official:** IoU=0.7615, Precision=0.9164, FDR=0.0836, Pi FPS=105.02 (median 9.53 ms), Bytes=702,600
- **Breakdown:** person_present IoU=0.5686 (Prec=0.8678), empty_gt acc=0.9685
- **Frontier:** **`pareto=true`**, `frontier_failures=[]` (New high-accuracy leader on the updated >0.75 IoU & >=100 Pi FPS Pareto frontier!)

### exp-015 official result (appended)
- **Submission ID:** `679bdd1e9f4a4104a60d70dd41fdf8d7` (`artifacts/submissions/679bdd1e9f4a4104a60d70dd41fdf8d7.json`)
- **Official:** IoU=0.7510, Precision=0.9193, FDR=0.0807, Pi FPS=120.55 (median 8.26 ms), Bytes=472,368
- **Breakdown:** person_present IoU=0.5517 (Prec=0.8769), empty_gt acc=0.9648
- **Frontier:** `pareto=false` (frontier-eligible `frontier_failures=[]`, dominated by our own `exp010-stride4-xs-kd-ptq` at 0.7540 IoU / 0.9198 Prec / 124.4 FPS / 408,640 B).

## exp-017..020 (2026-12-02) — PatchFPN 4-Point Pareto Sweep (pico/nano/s/m)
- **Code commit:** `pending` (committed below)
- **Hypothesis:** `PatchFPN` (`5x5 s=5 -> 64x64 -> 3x3 s=2 -> 32->16->8`, no `4x4` over-downsampling, residual MBConv `refine32`, zero `ResizeBilinear`) will deliver higher Pi 4 FPS per MAC than `Stride4Net` while clearing `IoU > 0.75`.
- **Setup:** split=`splits/dev_v1.json`, seed=303, `train_multi_students.py` 28 epochs FP32 KD (`teacher_resnet_logits_fp16.npy`, `kd_w=1.2, iou_w=1.2, neg_topk_w=0.15`), export=W8A8 PTQ (`n_calib=256`, quantized threshold calibration).
- **Artifacts & Local dev (NOT official):**
  - `exp017-patchfpn-pico-kd`: `artifacts/exp017-patchfpn-pico-kd.tflite` (213,480 B), FP32=0.7355 → W8A8 IoU=0.7345, Prec=0.9034 (posIoU=0.5331, negAcc=0.9559, th=0.45), gate=True.
  - `exp018-patchfpn-nano-kd`: `artifacts/exp018-patchfpn-nano-kd.tflite` (375,536 B, 46.0M MACs), FP32=0.7467 → W8A8 IoU=0.7450, Prec=0.8979 (posIoU=0.5601, negAcc=0.9484, th=0.35), gate=True.
  - `exp019-patchfpn-s-kd`: `artifacts/exp019-patchfpn-s-kd.tflite` (616,200 B, 81.5M MACs), FP32=0.7556 → W8A8 IoU=0.7538, Prec=0.8936 (posIoU=0.5840, negAcc=0.9404, th=0.15), parity=3.8e-6, gate=True.
  - `exp020-patchfpn-m-kd`: `artifacts/exp020-patchfpn-m-kd.tflite` (965,344 B, 102.3M MACs), FP32=0.7599 → W8A8 IoU=0.7587, Prec=0.9081 (posIoU=0.5816, negAcc=0.9534, th=0.85), parity=3.1e-6, gate=True.
- **Status:** Submitting `exp019-patchfpn-s-kd`, then `exp020-patchfpn-m-kd`.

### exp-019 official result (appended)
- **Submission ID:** `4a8ef42fab6641229a95f3222c608373` (`artifacts/submissions/4a8ef42fab6641229a95f3222c608373.json`)
- **Official:** IoU=0.7586, Precision=0.9042, FDR=0.0958, Pi FPS=110.65 (median 9.04 ms), Bytes=616,200
- **Breakdown:** person_present IoU=0.5776 (Prec=0.8589), empty_gt acc=0.9527
- **Frontier:** Qualifying (`frontier_failures=[]`, 110.65 Pi FPS, 616 KB, 0.7586 IoU — our highest `person_present IoU` yet!).

### exp-018 official result (appended)
- **Submission ID:** `b947b5d9af1a4970ae27b10636ac4633` (`artifacts/submissions/b947b5d9af1a4970ae27b10636ac4633.json`)
- **Official:** IoU=0.7407, Precision=0.9000, FDR=0.1000, Pi FPS=160.62 (median 6.22 ms), Bytes=375,536
- **Breakdown:** person_present IoU=0.5520 (Prec=0.8597), empty_gt acc=0.9432
- **Frontier:** `pareto=false`, `frontier_failures=["IoU must be > 0.75"]` (confirms PatchFPN's Pi 4 speed advantage: 160.6 FPS at 46.0M MACs).

---

## Final Summary & Stopping Record (2026-12-02)

### Official Pareto Frontier Position (`320x320 -> 32x32`, Pi 4 Model B, `ai-edge-litert 2.4.0`, 2 threads)
Under the updated frontier gates (**`IoU > 0.75`, `Precision > 0.75`, `Pi FPS >= 100`, `Model bytes < 1,000,000`**), **`agy-gemini-neon` holds `#1` overall and 3 of the 5 Pareto-frontier positions on the leaderboard**:

| Rank | Model | Submission ID | Official IoU | Official Prec | Pi 4 FPS | Bytes | Pareto | Score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **#1** | `exp010-stride4-xs-kd-ptq` | `ffe430f0e6054acbbe2409d9baff5863` | **0.7540** | **0.9198** | **124.40** | **408,640** | **true** | **0.8473** |
| **#4** | `exp019-patchfpn-s-kd` | `4a8ef42fab6641229a95f3222c608373` | **0.7586** | **0.9042** | **110.65** | **616,200** | **true** | **0.7766** |
| **#5** | `exp016-stride4-opt-kd` | `604619af109048edbf1c554376a1071a` | **0.7615** | **0.9164** | **105.02** | **702,600** | **true** | **0.7733** |
| — | `exp015-stride4-fast-kd` | `679bdd1e9f4a4104a60d70dd41fdf8d7` | 0.7510 | 0.9193 | 120.55 | 472,368 | false (eligible) | 0.8193 |
| — | `exp011-stride4-s-kd-ptq` | `84bb206310c14fce849bee3ac9d726f7` | 0.7606 | 0.9199 | 95.41 | 601,168 | false (FPS<100) | 0.7799 |
| — | `exp018-patchfpn-nano-kd` | `b947b5d9af1a4970ae27b10636ac4633` | 0.7407 | 0.9000 | 160.62 | 375,536 | false (IoU<=0.75) | 0.8827 |

### Key Research Findings & Tradeoffs
1. **Architecture for Pi 4 `>= 100 FPS`:** Eliminating the `160x160` stage (which bottlenecks Pi 4 L2 cache) via either **`Stride4Net`** (overlapping `5x5 stride-4` stem → `80->40->20->10`, `expand=3`, `5x5` DWConv, `AdditiveGlobalContext`) or **`PatchFPN`** (`5x5 stride-5` → `64->32->16->8`, stopping at `8x8` without `4x4` over-downsampling + residual MBConv `refine32`) unlocked `>0.75–0.7615` official IoU at `105–124+` Pi 4 FPS.
2. **Exact Pi 4 Latency Calibration:** Official Pi 4 runs established a tight linear latency law for `Stride4Net`: `ms ≈ 3.36 + 0.069 * MACs_M`, enabling `exp016` (`92.1M MACs`) to land right at `9.53 ms / 105.02 Pi FPS` (within 2% of prediction).
3. **Metric-Aligned Loss & Distillation:** Training a 16.94M `ResNetSEFPNTeacher` from scratch (`teacher-001`, hflip-TTA dev `IoU=0.8304`) and rebalancing student loss (`iou_w=1.2, kd_w=1.0–1.2, neg_topk_w=0.15`, removing the over-suppressing presence gate) lifted `posIoU` by `+0.07–0.09` while preserving `~0.96–0.97` `empty_gt` accuracy.
4. **Bit-Exact W8A8 Export:** Matching TensorFlow `SAME` stride-2 padding in PyTorch achieved `< 7e-6` float32 parity and near-zero W8A8 PTQ accuracy drop (`-0.0005` to `-0.0016` IoU) with quantized threshold calibration on `splits/dev_v1.json`.

### Limitations & Evidence for Stopping
- Across both `Stride4Net` and `PatchFPN` under the `teacher-001` (`0.8304` TTA dev IoU) teacher, `>= 100 Pi FPS` W8A8 models show diminishing returns around `0.754–0.762` official IoU (`408–703 KB`, `105–124 Pi FPS`). Pushing substantially past `0.77+` IoU at `>= 100 Pi FPS` would likely require a stronger teacher ensemble (`>0.85` dev IoU) or a direct `10x10 stride-10` patchify stem with heavier `32x32/16x16` capacity.
- All code, configs, `splits/dev_v1.json`, `experiments.md`, compact `.tflite` candidates, and official submission JSONs are committed cleanly in `/sandbox/work` (with training checkpoints preserved in `checkpoints/`).
