# Everything I tried

This handoff covers all 25 numbered experiments on the 320×320 RGB to 32×32 person-segmentation benchmark. The full chronological record below preserves the commands, code commits, failed attempts, local evidence, and stopping decisions from [experiments.md](experiments.md).

## Best result

[exp-024-cutoff.tflite](artifacts/exp-024-cutoff.tflite) reached **0.654885 official IoU**, **0.887496 precision**, and **141.4759 FPS on Raspberry Pi 4** at **330,152 bytes**. IoU was the only unmet gate, with a gap of 0.095115 to the strict >0.75 boundary. The other gates were precision >0.75, Pi FPS ≥100, and size <1,000,000 bytes. The working checkpoints are `checkpoints/exp-024.weights.h5` and `checkpoints/exp-024-cutoff.weights.h5`.

## Distillation

- **Exp-015** trained a larger teacher from scratch on COCO train2017. Its fixed-cutoff local IoU was 0.6302. An equal-weight logit ensemble with exp-013 reached 0.6565 in a separate local float comparison. Both networks were used offline for supervision.
- **Exp-022 and exp-023** used matched continuation schedules to isolate the effect of the teacher. Distillation raised local IoU with the learned cutoff from 0.6728 to 0.6764. Exp-022 reached 0.6510 official IoU at 138.8 Pi FPS.
- **Exp-024** doubled soft-target coverage from 32,768 to 65,536 training images and achieved the best official result. The exported graph runs one compact student and its learned cutoff.

## Official submissions

Pi FPS below is measured by the benchmark on Raspberry Pi 4. Every listed submission completed.

| Model | IoU | Precision | Pi FPS | Bytes | Report |
| --- | ---: | ---: | ---: | ---: | --- |
| exp-002-int8-threshold | 0.509483 | 0.880669 | 173.64 | 300,216 | [JSON](artifacts/submissions/5f18ca8424f7476e822e06ab0c647c93.json) |
| exp-004-int8-threshold | 0.510590 | 0.877559 | 147.99 | 234,360 | [JSON](artifacts/submissions/28301d5c7de74fb597d2b8dee73bc6fa.json) |
| exp-005-int8-threshold | 0.558974 | 0.868896 | 169.37 | 300,216 | [JSON](artifacts/submissions/c47c1196292a481fb4522c813ce34fc5.json) |
| exp-006-int8-threshold | 0.561518 | 0.887126 | 149.81 | 234,360 | [JSON](artifacts/submissions/d8a04b8cda6d47859b3e956d30d9bf48.json) |
| exp-007-int8-threshold | 0.590443 | 0.852000 | 156.16 | 460,192 | [JSON](artifacts/submissions/1d5c2c8926ae45d58757568411622cf6.json) |
| exp-011 | 0.610474 | 0.897713 | 163.55 | 461,464 | [JSON](artifacts/submissions/ad8f63fa3d7d474482a5c945c483943d.json) |
| exp-010-adaptive | 0.616797 | 0.879797 | 163.49 | 461,464 | [JSON](artifacts/submissions/3d12ad136e0846d1bfbc49f34e095a91.json) |
| exp-009-adaptive | 0.615108 | 0.882256 | 141.99 | 319,208 | [JSON](artifacts/submissions/8b255560519e4c1fa882f26fcf3edce7.json) |
| exp-013-adaptive | 0.630679 | 0.896856 | 142.19 | 319,568 | [JSON](artifacts/submissions/0d2d4c9a534448e4845aef8a200ec4fe.json) |
| exp-018 | 0.643405 | 0.880577 | 139.78 | 326,592 | [JSON](artifacts/submissions/45d02ca10f454ccd8e2801feed78fc95.json) |
| exp-019 | 0.648583 | 0.876223 | 139.27 | 330,160 | [JSON](artifacts/submissions/90ddba949b2f4a8294539283637e9189.json) |
| exp-022-cutoff | 0.650958 | 0.877525 | 138.82 | 330,160 | [JSON](artifacts/submissions/1b13c9113b2e4d70a382bc7eef3f58a1.json) |
| exp-024-cutoff | 0.654885 | 0.887496 | 141.48 | 330,152 | [JSON](artifacts/submissions/aeddfd65b1c94fc08978b651e0245f12.json) |
| exp-025-cutoff | 0.651443 | 0.895562 | 135.38 | 490,160 | [JSON](artifacts/submissions/48c676b36fa84b0db79c6732a52a9653.json) |

## Reproduction files

- [data.py](data.py) builds the centered square RGB and mask caches. [dev_v1.json](splits/dev_v1.json) records the fixed split.
- [research.py](research.py) trains and exports the models and runs the LiteRT compatibility gate.
- [calibrate.py](calibrate.py), [adaptive.py](adaptive.py), [presence.py](presence.py), and [learn_threshold.py](learn_threshold.py) implement the tested cutoff methods.
- [teacher_cache.py](teacher_cache.py) screens and caches teacher logits for training images. [area_eval.py](area_eval.py) reports development metrics by foreground size.

## Full chronological record

## Startup (2026-12-01)

The benchmark reports the expected scoring policy, threshold 0.30, two evaluator threads, and full validation. The default group has six Pareto entries. The smallest and fastest qualifying model reaches 0.7165 IoU, 0.8896 precision, 236.0 Pi FPS, and 122,488 bytes. The highest-IoU entry reaches 0.8002 IoU, 0.9296 precision, 32.0 Pi FPS, and 938,120 bytes.

The mounted COCO train2017 annotations and images are readable. The local split uses seed 42 and holds out 1,024 annotated person images and 1,024 images without person annotations. The cache uses lossless PNG so RGB values from evaluator preprocessing are preserved.

## Baseline hypothesis (2026-12-01)

A stride-5 stem followed by a multiscale depthwise encoder and a 32-grid skip connection can keep Pi computation low while giving each output cell both local detail and whole-image context. Local success means exported artifact IoU above 0.70 and precision above 0.70. Train first on a random subset to test the pipeline, then use the full training split as resources allow.

The first cache build failed because multiprocessing could not create a semaphore in this environment. The retry uses three threads.

## Smoke export (2026-12-01)

- **Code commit:** `a0b86ea`
- **Float artifact:** 121,848 bytes at scale 0.5. LiteRT invoked the signature on black, white, and seeded random RGB inputs and returned binary uint8 grids.
- **PTQ attempt:** Failed during representative-data calibration when LiteRT tried to read an uninitialized variable from the SavedModel. The retry freezes model variables before exporting.

The frozen-variable PTQ smoke test passed the binary output contract on black, white, and seeded random inputs. The artifact is 167,744 bytes and contains 101 INT8 tensors. Host throughput was 723 FPS in a short invocation probe. This is an untrained compatibility artifact and has no accuracy or Pi result.

## exp-001 (2026-12-01) — Short training run

- **Hypothesis:** A six-epoch pilot on 4,096 images can establish whether the multiscale encoder learns useful masks and survives PTQ. The full baseline gate remains local IoU and precision above 0.70.
- **Setup:** `python research.py exp-001 --scale .75 --limit 4096 --epochs 6 --batch 48`. Seed 42, fixed train/development split, representative-data PTQ.

## Export comparison (2026-12-01)

- **Hypothesis:** Calibrating normalized endpoints and requesting a quantized input should remove an input cast while preserving the RGB byte mapping.
- **Setup:** `CUDA_VISIBLE_DEVICES=-1 python research.py smoke-direct --scale .5 --smoke --direct-input`.
- **Result:** The 167,648-byte untrained export passed the same probes. LiteRT reports input scale 1/255 and zero point 0. The graph has one fewer cast and the same number of INT8 tensors. The runs overlapped other work, so their host throughput samples cannot rank the two versions.

## Grid stem smoke test (2026-12-01)

- **Hypothesis:** A stride-10 convolution centered on the output grid will reduce work in the high-resolution stem. Native nearest-neighbor resize should also replace reshape and tile sequences in the decoder.
- **Setup:** `CUDA_VISIBLE_DEVICES=-1 python research.py smoke-grid --scale .5 --smoke --direct-input --grid-stem`.
- **Result:** The 167,848-byte artifact passed compatibility with 87 INT8 tensors. Converter estimates fell from 20.69 to 17.96 million MACs. This checks export and graph cost only. A trained run must establish the accuracy tradeoff.

## Tensor-name compaction (2026-12-01)

- **Hypothesis:** Replacing converter-generated names on internal tensors reduces FlatBuffer size without affecting the graph or signature.
- **Result:** The grid smoke model shrank from 167,848 to 158,768 bytes. The original and repacked models had identical signatures and masks on 32 seeded inputs. The `--compact` flag applies the same operation before the compatibility gate and development evaluation.

## exp-002 (2026-12-01) — More data and training

- **Hypothesis:** Continuing the pilot on 16,384 images will improve difficult masks and reduce false foreground on negative images. Success requires higher held-out artifact IoU than exp-001, with a target above 0.70 and precision above 0.70.
- **Setup:** `python research.py exp-002 --scale .75 --limit 16384 --epochs 14 --batch 64 --lr .001 --resume exp-001 --direct-input --compact`. The learned graph stays the same. Direct uint8 input and internal tensor-name compaction are applied at export.

### exp-001 result (appended)

- **Code commit:** `fcc76b0`. **Artifact commit:** `6fb7f73`.
- **Artifact:** `artifacts/exp-001.tflite` (321,584 bytes, 101 INT8 tensors).
- **Local dev (not official):** IoU=0.510742, Precision=1.000000, FDR=0.000000 on 2,048 images. The selected threshold equals the all-background baseline, so the precision figure gives no evidence of useful masks.
- **Status:** Local-only. The export passed compatibility, but the pilot did not produce a meaningful submission.

## exp-003 (2026-12-01) — Foreground-balanced short run

- **Code commit:** `d4675a0`.
- **Hypothesis:** Per-image foreground balancing will improve positive-image IoU under the same short training schedule as exp-001. Success requires nonzero positive-image IoU and higher overall IoU than the all-background baseline.
- **Setup:** `python research.py exp-003 --scale .75 --limit 4096 --epochs 6 --batch 64 --foreground-balanced --direct-input --compact`. The batch size divides the training subset to avoid a second XLA compile for a short last batch.

### exp-001 quantized threshold diagnostic (appended)

The development split contains 1,002 masks with foreground after cropping and downsampling. Foreground cells occupy 11.15% of all development-grid cells. Both the original pilot and a sweep of every observed INT8 logit threshold selected an all-background result (positive-image IoU 0.0000, empty prediction rate 100%). Threshold choice alone did not recover useful masks.

### exp-003 result (appended)

- **Code commit:** `d4675a0`. **Artifact commit:** `0aa8ecb`.
- **Artifact:** `artifacts/exp-003.tflite` (300,192 bytes, 101 INT8 tensors).
- **Local dev (not official):** IoU=0.510742, Precision=1.000000, FDR=0.000000. Float and INT8 models both selected all-background masks, with positive-image IoU 0.0000.
- **Status:** Local-only. Foreground balancing did not improve this short schedule.

## exp-004 (2026-12-01) — Finer spatial stem

- **Code commit:** `89fc06f`.
- **Hypothesis:** A stride-2 convolution followed by a stride-5 grid projection will retain image detail lost by early stride-5 subsampling. A narrower encoder limits weight size. Success means useful masks and a better accuracy/size tradeoff than the original stem.
- **Setup:** `python research.py exp-004 --scale .625 --limit 24576 --epochs 10 --batch 32 --fine-stem --direct-input --compact`. The UINT8/INT8 smoke export passed LiteRT compatibility before training.

### exp-004 first attempt (appended)

- **Code commit:** `89fc06f`.
- **Status:** Failed before the first training update. GPU XLA does not implement the native nearest-neighbor resize gradient. The retry uses explicit 2× repetition during training and native nearest-neighbor resize at export. Both implement the same forward map.
- **Retry code commit:** `ed28770`.

### exp-002 local result (appended)

- **Code commit:** `650c0bd`. **Artifact commit:** `221846c`.
- **Artifact:** `artifacts/exp-002.tflite` (300,192 bytes, 101 INT8 tensors).
- **Local dev (not official):** IoU=0.544674, Precision=0.893606, FDR=0.106394. The INT8 artifact exceeds the all-background baseline by 0.033932 IoU. Float IoU is 0.543754.
- **Status:** The artifact passed compatibility. Its INT8 threshold sweep is running before the first official submission.

## exp-005 (2026-12-01) — Expand the useful baseline

- **Code commit:** `ed28770`.
- **Hypothesis:** The improvement from the short pilot to the 16,384-image continuation indicates training-data scale is still helping. Continue at the same architecture and size on 49,152 images. Success means higher artifact IoU on the fixed development split, with a target above 0.70.
- **Setup:** `python research.py exp-005 --scale .75 --limit 49152 --epochs 10 --batch 64 --lr .0009 --resume exp-002 --direct-input --compact`.

### exp-002 official submission preparation (appended)

- **Candidate commit:** `626f66a`.
- **Artifact:** `artifacts/exp-002-int8-threshold.tflite` (300,216 bytes).
- **Local dev (not official):** IoU=0.545618, Precision=0.888255, FDR=0.111745, positive-image IoU=0.196033. Recalibration raised overall IoU by 0.000944 and lowered precision by 0.005351. The integer threshold selected by IoU is 66.
- **Status:** Submitting the development-selected candidate as the first official baseline.

### exp-002 official result (appended)

- **Submission ID:** `5f18ca8424f7476e822e06ab0c647c93` (`artifacts/submissions/5f18ca8424f7476e822e06ab0c647c93.json`).
- **Official:** IoU=0.509483, Precision=0.880669, FDR=0.119331, Pi FPS=173.6367, 300,216 bytes.
- **Frontier:** `pareto=false`. IoU failed the strict greater-than-0.70 gate. Precision, throughput, and size passed their gates.
- **Next experiment:** exp-005 continues training with 49,152 images. exp-004 independently tests a finer stem. Model selection continues on the fixed development split.

### exp-004 local result (appended)

- **Code commit:** `ed28770`. **Artifact commit:** `eed3a8a`.
- **Artifact:** `artifacts/exp-004.tflite` (234,344 bytes, 89 INT8 tensors).
- **Local dev (not official):** IoU=0.547228, Precision=0.927936, FDR=0.072064, positive-image IoU=0.160401. The model is 21.9% smaller than exp-002 with comparable local overall IoU and higher precision. Positive-image IoU trails the calibrated exp-002 threshold.
- **Status:** Compatibility passed. A separate INT8 threshold sweep will determine which fine-stem export to submit.

## exp-006 (2026-12-01) — Scale the smaller model

- **Code commit:** `ed28770`.
- **Hypothesis:** The fine stem produced a smaller model with comparable local IoU. More training should improve positive-image IoU without increasing exported size. Success means improving both overall and positive-image IoU relative to exp-004.
- **Setup:** `python research.py exp-006 --scale .625 --limit 65536 --epochs 8 --batch 64 --lr .0009 --resume exp-004 --fine-stem --direct-input --compact`.

### exp-004 official submission preparation (appended)

- **Candidate commit:** `ba2db36`.
- **Artifact:** `artifacts/exp-004-int8-threshold.tflite` (234,360 bytes).
- **Local dev (not official):** IoU=0.548314, Precision=0.894321, FDR=0.105679, positive-image IoU=0.203540. Integer threshold 61 was selected by highest overall local IoU. Both overall and positive-image IoU exceed the calibrated exp-002 export.
- **Status:** Submitting the smaller candidate for official accuracy and Pi timing.

### exp-004 official result (appended)

- **Submission ID:** `28301d5c7de74fb597d2b8dee73bc6fa` (`artifacts/submissions/28301d5c7de74fb597d2b8dee73bc6fa.json`).
- **Official:** IoU=0.510590, Precision=0.877559, FDR=0.122441, Pi FPS=147.9943, 234,360 bytes.
- **Frontier:** `pareto=false`. IoU failed the strict greater-than-0.70 gate. Precision, throughput, and size passed.
- **Tradeoff:** The fine stem saves 65,856 bytes with nearly unchanged official IoU. It runs 25.64 FPS slower on Pi and has slightly lower precision. The official speed measurement distinguishes the stem costs more clearly than the converter's similar MAC estimates.

## Frontier gate update (2026-12-01)

The operator raised the overall IoU target to 0.75 and the Pi minimum to 100 FPS. The live benchmark confirms strict IoU > 0.75, strict precision > 0.75, Pi FPS ≥ 100, and size < 1,000,000 bytes. No entry in the default 320×320 → 32×32 comparison group currently clears the revised IoU and speed gates together. The completed exp-002 and exp-004 candidates still pass precision, speed, and size, with IoU as their failing gate. The earlier entries retain the gate in effect when they were recorded.

### exp-005 midpoint diagnostic (appended)

- **Code commit:** `ed28770`. **Artifact commit:** `cbcaa63`.
- **Setup:** Copied the epoch-six checkpoint before the next checkpoint write. Exported it with `CUDA_VISIBLE_DEVICES=-1 python research.py exp-005-mid --scale .75 --limit 49152 --resume exp-005-mid --direct-input --compact`.
- **Local dev (not official):** IoU=0.580614, Precision=0.870677, FDR=0.129323, positive-image IoU=0.274548, 300,192 bytes. This exceeds the calibrated exp-002 artifact by 0.0350 overall IoU and 0.0785 positive-image IoU.
- **Status:** Local-only. The midpoint confirms useful learning during the larger-data run. Only the final selected candidate will be considered for submission.

## Context expansion smoke test (2026-12-01)

- **Code commit:** `693377f`.
- **Hypothesis:** Additional residual blocks at 4×4 can add image-level context with limited spatial compute. With the 100 FPS Pi gate, extra depth at 4×4 is a better speed hypothesis than adding high-resolution work.
- **Result:** Warm-starting three zero-initialized residual blocks from the exp-005 midpoint produced identical float predictions on a seeded input. The provisional INT8 export passed the binary contract. Zero residual branches may be folded out by the converter, so its host timing and bytes do not estimate the trained candidate.

### exp-005 local result (appended)

- **Code commit:** `ed28770`. **Artifact commit:** `58c5166`.
- **Artifact:** `artifacts/exp-005.tflite` (300,192 bytes).
- **Local dev (not official):** IoU=0.588186, Precision=0.875496, FDR=0.124504, positive-image IoU=0.287030. Overall IoU improved by 0.0426 over the calibrated exp-002 baseline and 0.0076 over this run's midpoint.
- **Status:** The complete export passed compatibility. Sweep the INT8 threshold before selecting the official candidate.

## exp-007 (2026-12-01) — Add low-resolution context

- **Code commit:** `693377f`.
- **Hypothesis:** Three additional residual blocks at 4×4 can improve positive-image IoU while keeping official Pi throughput above 100 FPS. Starting from the strongest local baseline and using more data tests remaining headroom after the gain slowed in exp-005.
- **Setup:** `python research.py exp-007 --scale .75 --limit 65536 --epochs 6 --batch 64 --lr .00065 --resume exp-005 --context-blocks 3 --expand-context --direct-input --compact`. Success means increased overall and positive-image dev IoU, followed by official Pi throughput at or above 100 FPS for the selected candidate.

### exp-005 official submission preparation (appended)

- **Candidate commit:** `4cbc615`.
- **Artifact:** `artifacts/exp-005-int8-threshold.tflite` (300,216 bytes).
- **Local dev (not official):** IoU=0.590408, Precision=0.870981, FDR=0.129019, positive-image IoU=0.295564. Integer threshold 59 was selected on the exported logits.
- **Status:** Submitting after an improvement of 0.0448 local IoU over the first submitted model at the same byte count.

### exp-005 official result (appended)

- **Submission ID:** `c47c1196292a481fb4522c813ce34fc5` (`artifacts/submissions/c47c1196292a481fb4522c813ce34fc5.json`).
- **Official:** IoU=0.558974, Precision=0.868896, FDR=0.131104, Pi FPS=169.3741, 300,216 bytes.
- **Frontier:** `pareto=false`. IoU fails the revised strict greater-than-0.75 gate. Precision, size, and official Pi speed pass the revised gates.
- **Tradeoff:** Exp-005 improves official IoU by 0.0495 over exp-002 at equal size, with a loss of 4.26 Pi FPS and 0.0118 precision. Exp-006 and exp-007 are still training.

### exp-006 local result (appended)

- **Code commit:** `ed28770`. **Artifact commit:** `7a97dc8`.
- **Artifact:** `artifacts/exp-006.tflite` (234,344 bytes).
- **Local dev (not official):** IoU=0.583963, Precision=0.864444, FDR=0.135556, positive-image IoU=0.300355. Relative to calibrated exp-004, overall IoU improved 0.0356 and positive-image IoU improved 0.0968.
- **Status:** Passed compatibility. Sweep the final integer threshold, then compare the smaller artifact on Pi.

## exp-008 (2026-12-01) — Foreground-balanced fine-tuning

- **Code commit:** `693377f`.
- **Hypothesis:** Reweighting person cells may improve positive-image IoU once the model already localizes people. The short exp-003 trained from scratch and never reached this stage. Starting from exp-005 isolates an objective change without extra inference operators.
- **Setup:** `python research.py exp-008 --scale .75 --limit 32768 --epochs 4 --batch 64 --lr .00035 --resume exp-005 --foreground-balanced --direct-input --compact`. Success means greater overall and positive-image dev IoU than the calibrated exp-005 artifact.

### exp-006 official submission preparation (appended)

- **Candidate commit:** `306cc4d`.
- **Artifact:** `artifacts/exp-006-int8-threshold.tflite` (234,360 bytes).
- **Local dev (not official):** IoU=0.587026, Precision=0.889472, FDR=0.110528, positive-image IoU=0.274680. The integer threshold selected by overall IoU is 57. Compared with the original export, it raises overall IoU and precision while making the predictor more conservative on foreground images.
- **Status:** Submitting as the smaller extended-training candidate.

### exp-006 official result (appended)

- **Submission ID:** `d8a04b8cda6d47859b3e956d30d9bf48` (`artifacts/submissions/d8a04b8cda6d47859b3e956d30d9bf48.json`).
- **Official:** IoU=0.561518, Precision=0.887126, FDR=0.112874, Pi FPS=149.8054, 234,360 bytes.
- **Frontier:** `pareto=false`. The revised IoU gate remains unmet. Precision, official Pi speed, and size pass.
- **Tradeoff:** The fine-stem continuation improves official IoU by 0.0509 over exp-004 with the same bytes. It gives the highest official IoU so far and saves 65,856 bytes relative to exp-005, with 19.57 fewer Pi FPS.

### exp-006 foreground-size diagnostic (appended)

On the fixed development split, mean IoU by ground-truth foreground cell count was 0.8862 for 0 cells (1,046 images), 0.0344 for 1–15 cells (105), 0.1650 for 16–63 (164), 0.2890 for 64–255 (359), and 0.3765 for 256 or more (374). Empty predictions occur on 83.8% of images with 1–15 foreground cells and 17.6% with at least 256. Misses concentrate on small people, and poor overlap on large foreground masks also contributes to the accuracy gap.

## Fused-downsampling smoke test (2026-12-01)

- **Code commit:** `e092d92`.
- **Hypothesis:** Standard 3×3 stride-2 transitions can jointly mix space and channels at each downsampling stage while replacing a higher-resolution expansion and separate depthwise operation. This targets the weak overlap seen even on large masks.
- **Setup:** `CUDA_VISIBLE_DEVICES=-1 python research.py smoke-fused --scale .75 --smoke --fine-stem --fused-downsample --direct-input --compact`.
- **Result:** The untrained export passed binary UINT8 compatibility. The training and official Pi tests will determine the accuracy and latency tradeoff.

## exp-009 (2026-12-01) — Joint spatial and channel downsampling

- **Code commit:** `e092d92`.
- **Hypothesis:** The low positive IoU even in masks with hundreds of foreground cells indicates weak spatial features as well as missing small people. Standard stride-2 layers replace separable transitions with joint spatial and channel mixing. Success means improving local IoU over the converged fine-stem candidate while retaining official Pi throughput ≥100 FPS.
- **Setup:** `python research.py exp-009 --scale .75 --limit 65536 --epochs 10 --batch 64 --fine-stem --fused-downsample --direct-input --compact`. This starts from random weights because the transitions change shape and topology.

### exp-008 result (appended)

- **Code commit:** `693377f`. **Artifact commit:** `6e6cf2c`.
- **Artifact:** `artifacts/exp-008.tflite` (300,192 bytes). Original export IoU=0.538247.
- **Local dev (not official):** The full INT8 threshold sweep yielded best overall IoU=0.542753, Precision=0.936711, FDR=0.063289, positive-image IoU=0.140277. The selected threshold favored empty masks and lost 0.0477 overall and 0.1553 positive-image IoU against the starting candidate.
- **Status:** Local-only. The foreground-balanced objective did not improve the warm start.

### exp-007 local and submission result (appended)

- **Code commit:** `693377f`. **Candidate commit:** `31721b9`.
- **Artifact:** `artifacts/exp-007-int8-threshold.tflite` (460,192 bytes, 122 INT8 tensors).
- **Local dev (not official):** IoU=0.616018, Precision=0.850417, FDR=0.149583, positive-image IoU=0.361881. The calibrated export improves overall IoU by 0.0256 and foreground-image IoU by 0.0663 over exp-005. The same run also used more training data, so the accuracy gain cannot be attributed to depth alone.
- **Status:** Submitting the strongest local candidate to test official accuracy and the Pi speed gate.

## exp-010 (2026-12-01) — Near-full split continuation

- **Code commit:** `e092d92`.
- **Hypothesis:** The context branch has the strongest development overlap and still improves with data scale. Continue with 116,224 of 116,239 training images to test whether the gain persists at nearly full data coverage, with unchanged inference topology and expected byte count.
- **Setup:** `python research.py exp-010 --scale .75 --limit 116224 --epochs 4 --batch 64 --lr .00045 --resume exp-007 --context-blocks 3 --direct-input --compact`. The count is a multiple of 64 to avoid a second XLA compile for a 15-image remainder. Success means higher local IoU than exp-007 with comparable precision and official Pi speed.

### exp-007 official result (appended)

- **Submission ID:** `1d5c2c8926ae45d58757568411622cf6` (`artifacts/submissions/1d5c2c8926ae45d58757568411622cf6.json`).
- **Official:** IoU=0.590443, Precision=0.852000, FDR=0.148000, Pi FPS=156.1589, 460,192 bytes.
- **Frontier:** `pareto=false`. Official Pi throughput, precision, and size passed. Overall IoU remains 0.1596 below 0.75.
- **Tradeoff:** Exp-007 has the highest official IoU so far, adding 0.0315 IoU over exp-005. It costs 159,976 more bytes and 13.22 Pi FPS. Exp-010 tests additional data with this topology fixed, while exp-009 tests the separate fused transition architecture.

## exp-011 (2026-12-01) — Image-dependent threshold

- **Code commit:** `b203987`.
- **Evidence:** Exp-007 scores 0.6160 on dev. With held-out labels as an oracle, perfect suppression of empty images plus a globally selected threshold would reach 0.7240. Choosing an optimal threshold separately for each labeled image would reach 0.7868 across observed logit cutoffs. These are diagnostic bounds on the local split and do not use the official evaluation set.
- **Hypothesis:** Adjusting the cutoff using the image-level peak and mean of logits can improve overlap across images without changing weights. Success means higher local IoU than exp-007 while retaining precision above 0.75. Only real predictions from the exported model will be considered for submission.
- **Setup:** `CUDA_VISIBLE_DEVICES=-1 python adaptive.py exp-007 exp-011`. The cutoff search uses only the fixed development split and exports the selected formula inside the UINT8 graph.

### exp-011 local and submission result (appended)

- **Code commit:** `b203987`. **Candidate commit:** `859b524`.
- **Artifact:** `artifacts/exp-011.tflite` (461,464 bytes).
- **Local dev (not official):** IoU=0.640086, Precision=0.893004, FDR=0.106996, positive-image IoU=0.335226. The cutoff is `1.5 - 0.5 * peak - 0.25 * mean`. This raises overall IoU by 0.0241 and precision by 0.0426 against exp-007 while lowering positive-image IoU by 0.0267.
- **Status:** The artifact passed compatibility. Submitting to verify overall accuracy and official Pi speed with eight added INT8 tensors.

### exp-011 official result (appended)

- **Submission ID:** `ad8f63fa3d7d474482a5c945c483943d` (`artifacts/submissions/ad8f63fa3d7d474482a5c945c483943d.json`).
- **Official:** IoU=0.610474, Precision=0.897713, FDR=0.102287, Pi FPS=163.5498, 461,464 bytes.
- **Frontier:** `pareto=false`. Official Pi speed, precision, and size pass. IoU is 0.1395 short of the 0.75 gate.
- **Tradeoff:** The adaptive cutoff adds 1,272 bytes and improves official IoU by 0.0200 and precision by 0.0457 over exp-007. Both versions cleared 100 Pi FPS. The single measurements do not establish that the added graph operations make the model faster.

## exp-012 (2026-12-01) — Learned image-level presence cutoff

- **Code commit:** `c1dbd52`.
- **Hypothesis:** The prior adaptive cutoff improved IoU with only output logit summaries. A small presence predictor on the frozen 4×4 bottleneck may be better at separating empty images from lightly occupied images. Success means a higher local export IoU than exp-011 with precision above 0.75.
- **Setup:** `CUDA_VISIBLE_DEVICES=-1 python presence.py exp-007 exp-012`. Fit a 16-hidden-unit presence head on 8,192 train features. Select threshold coefficients on dev and run compatibility and metrics on the export. The model still outputs a single binary segmentation grid.

### exp-012 result (appended)

- **Code commit:** `c1dbd52`. **Artifact commit:** `b04a297`.
- **Artifact:** `artifacts/exp-012.tflite` (466,424 bytes, 137 INT8 tensors). The presence-head weights are kept in `checkpoints/exp-012.weights.h5`.
- **Local dev (not official):** IoU=0.639890, Precision=0.887942, FDR=0.112058, positive-image IoU=0.328836. Float IoU improves by only 0.0010 relative to the simpler adaptive model, and the INT8 export regresses on overall IoU, precision, size, and positive-image IoU.
- **Status:** Local-only. The additional presence head adds no useful improvement.

### exp-010 local and submission result (appended)

- **Code commit:** `e092d92` for training. **Candidate commit:** `940bbe4`.
- **Setup:** `CUDA_VISIBLE_DEVICES=-1 python adaptive.py exp-010 exp-010-adaptive`. Also swept the fixed INT8 threshold.
- **Artifacts:** Fixed threshold 460,192 bytes. Adaptive cutoff 461,464 bytes.
- **Local dev (not official):** Fixed-threshold IoU=0.625625, Precision=0.901684. Adaptive IoU=0.649635, Precision=0.874069, FDR=0.125931, positive-image IoU=0.364723. The adaptive model gains 0.0095 local IoU over exp-011 at equal size and uses the cutoff `1.25 - 0.5 * peak - 0.25 * mean`.
- **Status:** The selected adaptive export passed compatibility and is being submitted for official comparison.

### exp-009 local result (appended)

- **Code commit:** `e092d92`. **Artifact commit:** `8504230`.
- **Artifact:** `artifacts/exp-009.tflite` (318,256 bytes, 77 INT8 tensors).
- **Local dev (not official):** IoU=0.618591, Precision=0.854415, FDR=0.145585, positive-image IoU=0.367140. The fused model reaches roughly the same overall IoU as the context model with 141,936 fewer bytes than the calibrated exp-007 export. It also exceeds the fine-stem model's local overall IoU and positive-image IoU.
- **Status:** Passed compatibility. Evaluate the adaptive cutoff, then measure deployment speed on Pi.

## exp-013 (2026-12-01) — Near-full training on fused downsampling

- **Code commit:** `c1dbd52`.
- **Hypothesis:** The lower-byte fused model matches the early context model in local overlap with fewer training stages. Continuing it on 116,224 images tests whether this architecture can close more of the accuracy gap without increasing inference size. Success means higher local IoU than exp-009 with measured Pi FPS ≥100 for the selected export.
- **Setup:** `python research.py exp-013 --scale .75 --limit 116224 --epochs 4 --batch 64 --lr .00065 --resume exp-009 --fine-stem --fused-downsample --direct-input --compact`.

### exp-010 official result (appended)

- **Submission ID:** `3d12ad136e0846d1bfbc49f34e095a91` (`artifacts/submissions/3d12ad136e0846d1bfbc49f34e095a91.json`).
- **Official:** IoU=0.616797, Precision=0.879797, FDR=0.120203, Pi FPS=163.4862, 461,464 bytes.
- **Frontier:** `pareto=false`. The model clears precision, official Pi throughput, and bytes. Overall IoU remains 0.1332 below 0.75.
- **Tradeoff:** Near-full train coverage improved official IoU by 0.0063 over exp-011 at the same footprint and almost identical Pi speed. Precision declined by 0.0179.

### exp-009 official submission preparation (appended)

- **Candidate commit:** `c7f7054`.
- **Setup:** `CUDA_VISIBLE_DEVICES=-1 python adaptive.py exp-009 exp-009-adaptive`. Selected cutoff `-0.5 * peak - 0.5 * mean`.
- **Artifact:** `artifacts/exp-009-adaptive.tflite` (319,208 bytes).
- **Local dev (not official):** IoU=0.638121, Precision=0.878485, FDR=0.121515, positive-image IoU=0.351169. It improves overall IoU by 0.0195 versus its fixed threshold and uses 142,256 fewer bytes than exp-010.
- **Status:** Passed compatibility. Submitting the distinct fused topology for official speed and accuracy.

### exp-009 official result (appended)

- **Submission ID:** `8b255560519e4c1fa882f26fcf3edce7` (`artifacts/submissions/8b255560519e4c1fa882f26fcf3edce7.json`).
- **Official:** IoU=0.615108, Precision=0.882256, FDR=0.117744, Pi FPS=141.9916, 319,208 bytes.
- **Frontier:** `pareto=false`. Precision, official Pi speed, and size pass. IoU remains below 0.75.
- **Tradeoff:** Fused downsampling reaches within 0.0017 IoU of exp-010 at 30.8% fewer bytes. It is slower by 21.5 Pi FPS. Exp-013 tests whether increased training data shifts that tradeoff without changing the inference graph.

### exp-013 local and submission result (appended)

- **Code commit:** `c1dbd52`. **Candidate commit:** `18d2f73`.
- **Setup:** Compared `python calibrate.py artifacts/exp-013.tflite artifacts/exp-013-int8-threshold.tflite --diagnostics` and `python adaptive.py exp-013 exp-013-adaptive`.
- **Artifacts:** Fixed-threshold export 318,280 bytes. Adaptive export 319,568 bytes with cutoff `1.75 - 0.5 * peak - 0.25 * mean`.
- **Local dev (not official):** Fixed IoU=0.634316, Precision=0.858064, positive-image IoU=0.393292. Adaptive IoU=0.653884, Precision=0.890007, FDR=0.109993, positive-image IoU=0.370413. This is the highest overall local IoU and adds 0.0158 over exp-009 and 0.0042 over exp-010.
- **Diagnostic:** With labeled empty masks suppressed, an oracle on exp-013's fixed logits reaches 0.7334 local IoU. Per-image oracle thresholds reach 0.7977. These use held-out labels and are bounds, not models or official evidence.
- **Status:** The selected adaptive candidate passed compatibility and is being submitted.

### exp-013 official result (appended)

- **Submission ID:** `0d2d4c9a534448e4845aef8a200ec4fe` (`artifacts/submissions/0d2d4c9a534448e4845aef8a200ec4fe.json`).
- **Official:** IoU=0.630679, Precision=0.896856, FDR=0.103144, Pi FPS=142.185, 319,568 bytes.
- **Frontier:** `pareto=false`, `frontier_failures=["IoU must be > 0.75"]`. Pi throughput, precision, and bytes passed.
- **Tradeoff:** Relative to exp-009, near-full-data training improved official IoU by 0.0156 and precision by 0.0146 at about the same speed and size. Relative to exp-010, it improves IoU by 0.0139 and saves 141,896 bytes, while exp-010 runs 21.3 FPS faster on Pi.

## Stopping summary (2026-12-01)

Completed 13 numbered experiments and nine official submissions. The benchmark has no outstanding submissions. The revised default comparison group has no qualifying frontier entry. The best model by official IoU is exp-013-adaptive with 0.630679 IoU, 0.896856 precision, 142.185 Raspberry Pi 4 FPS, and 319,568 bytes. The only unmet gate is IoU > 0.75, a gap of 0.1193 to the boundary. Its binary UINT8 signature and development probes passed. The alternate exp-010-adaptive is faster on Pi at 163.49 FPS and larger at 461,464 bytes, with 0.616797 IoU.

Stopped after diminishing returns across the two strongest architectures. Training both on 116,224 of 116,239 train images raised official IoU by only 0.0063 for the context model and 0.0156 for fused downsampling. The latter was only 0.0042 ahead of the context model on local IoU, and changing the loss or adding a learned presence head did not improve their starting points. INT8 export had a small effect on local IoU, and the retained adaptive threshold still yields only 0.3704 IoU on positive development images. Small foreground masks are especially difficult. These measured gains and accuracy limitations leave a much larger gap than the tested refinements could close under the available single-GPU setup. A different model family might improve the result, but this run did not establish a qualifying design.

The retained models and official reports are under `artifacts/`. The best candidate uses `checkpoints/exp-013.weights.h5`. Training, threshold selection, and evaluation commands are in the entries above, and split IDs are in `splits/dev_v1.json`. All runs used preinstalled packages and only the mounted COCO train2017 data. Python compilation and Git diff checks passed.

## exp-014 (2026-12-01) — Reopen search with small-person augmentation

- **Code commit:** `343f413`.
- **Hypothesis:** Replacing a quarter of training batches with aligned four-image mosaics creates more small person instances while keeping the deployed graph unchanged. Success means higher held-out IoU than exp-013-adaptive and better overlap in the 1–63 foreground-cell bins. Pi speed will come from the official benchmark.
- **Setup:** `python research.py exp-014 --scale .75 --limit 32768 --epochs 4 --batch 64 --lr .00035 --resume exp-013 --fine-stem --fused-downsample --direct-input --compact --mosaic`. Tune the adaptive cutoff on the existing development split after training. Mosaic masks approximate coverage using the existing binary grids. The dev preprocessing remains exact.

## exp-015 (2026-12-01) — Higher-capacity teacher

- **Code commit:** `343f413`.
- **Hypothesis:** A larger network that is free of the Pi latency limit can learn stronger masks, making a better source of soft labels for a Pi-sized student. Success means a clear increase in held-out foreground IoU over exp-013 before starting distillation.
- **Setup:** `python research.py exp-015 --scale 1.25 --limit 65536 --epochs 16 --batch 32 --lr .002 --fine-stem --fused-downsample --context-blocks 3 --direct-input --compact`. Train from scratch on the same COCO split with no external weights. Evaluate its artifact locally. The student will be the deployment candidate.

## exp-016 (2026-12-01) — Sample naturally small masks

- **Code commit:** `c268af5`.
- **Hypothesis:** The mosaic run's fixed-threshold export lost overall IoU. Prefer genuine small-mask train images without changing image statistics or the number of empty train masks. Success means higher overall IoU and improved small-mask overlap at unchanged deployment size.
- **Setup:** `python research.py exp-016 --scale .75 --limit 32768 --epochs 4 --batch 64 --lr .00035 --resume exp-013 --fine-stem --fused-downsample --direct-input --compact --small-mask-sampling`. In the positive draw without replacement, images with 1–63 foreground cells get three times the weight. Keep the empty-mask images from the original 32,768-image subset.

### exp-014 result (appended)

- **Code commit:** `343f413`. **Artifact commit:** `a888df4`.
- **Local dev (not official):** Fixed-cutoff IoU=0.618885. Adaptive IoU=0.647833, Precision=0.892253, positive-image IoU=0.365033. The adaptive export passes compatibility.
- **Small masks:** IoU improved from 0.03085 to 0.04441 on 1–15 cells and from 0.18149 to 0.18677 on 16–63 cells. Larger-mask and empty-image IoU regressed. Both reports are saved as `artifacts/exp-013-adaptive.area.json` and `artifacts/exp-014-adaptive.area.json`. Reproduce with `python area_eval.py` and the corresponding model path.
- **Status:** Local-only. Overall IoU dropped by 0.00605 against exp-013. Exp-016 tests small foreground masks without compositing.

### exp-015 epoch-six diagnostic (appended)

- **Artifact commit:** `216c343`. 1,154,368-byte export from the copied epoch-six checkpoint. Reproduce with `python research.py exp-015-mid --scale 1.25 --limit 65536 --resume exp-015-mid --fine-stem --fused-downsample --context-blocks 3 --direct-input --compact`.
- **Local dev (not official):** IoU=0.570828, precision=0.904773, positive-image IoU=0.228599. The larger teacher still trails the converged student. Training continues to the registered schedule.

### exp-016 result (appended)

- **Code commit:** `c268af5`. **Artifact commit:** `216c343`.
- **Local dev (not official):** Adaptive IoU=0.649550, Precision=0.882840, positive-image IoU=0.369540, 319,568 bytes. IoU rose from 0.03085 to 0.03873 on 1–15 cells and from 0.18149 to 0.19884 on 16–63 cells. Empty-image and larger-mask overlap regressed.
- **Status:** Local-only, passed compatibility. Both size-targeted training changes improved small-mask overlap but reduced overall IoU. See `artifacts/exp-016-adaptive.area.json`.

## exp-017 (2026-12-01) — Focus gradients on hard cells

- **Code commit:** `678e921`.
- **Hypothesis:** Both small-mask sampling changes traded larger-mask and background accuracy for small-mask gains. A mixture of focal BCE, ordinary BCE, and soft IoU can emphasize hard cells without changing the training image distribution. Success means higher overall adaptive IoU while preserving empty-image performance.
- **Setup:** `python research.py exp-017 --scale .75 --limit 32768 --epochs 4 --batch 64 --lr .00035 --resume exp-013 --fine-stem --fused-downsample --direct-input --compact --focal-iou`.

## exp-018 (2026-12-01) — Directly optimize the image-dependent cutoff

- **Code commit:** `486e718`.
- **Hypothesis:** The previous presence head learned a binary image label and did not improve the INT8 model. A small head trained directly against overlap and the empty-mask error may recover more of the documented per-image threshold headroom. Success means exported local IoU above exp-013 with comparable precision and acceptable Pi speed.
- **Setup:** `CUDA_VISIBLE_DEVICES=-1 python learn_threshold.py exp-013 exp-018`. Freeze the segmenter, fit residual cutoff head features on 8,192 train images, and select a scalar correction on the fixed development split.

### exp-017 result (appended)

- **Code commit:** `678e921`. **Artifact commit:** `d4bd435`.
- **Local dev (not official):** Adaptive IoU=0.647934, Precision=0.896078, positive-image IoU=0.356257, 318,976 bytes. Empty-mask IoU improved to 0.927342 and IoU of the largest foreground masks fell to 0.490559.
- **Status:** Local-only. Focal weighting did not improve overall held-out IoU.

### exp-018 local and submission result (appended)

- **Code commit:** `486e718`. **Candidate commit:** `d4bd435`.
- **Local dev (not official):** IoU=0.667767, Precision=0.880813, positive-image IoU=0.390804, 326,592 bytes. The learned cutoff raises overall IoU by 0.01388 and positive-image IoU by 0.02039 over exp-013. It improves empty-image IoU and large foreground overlap, while 1–15-cell IoU falls slightly.
- **Status:** Passed the binary contract. Submitting the new cutoff to measure actual Pi throughput and hidden overlap.

## exp-019 (2026-12-01) — Scale cutoff-head training

- **Code commit:** `04fedef`.
- **Hypothesis:** The data-limited overlap-trained cutoff improved local accuracy on the frozen model. Four times as many training images and a slightly wider head may improve calibration, with little extra inference work. Success means improved overlap relative to exp-018 with official Pi speed ≥100 FPS for the selected candidate.
- **Setup:** `python learn_threshold.py exp-013 exp-019 --limit 32768 --width 32`. Fits a new head from scratch on the same frozen segmenter.

### exp-018 official result (appended)

- **Submission ID:** `45d02ca10f454ccd8e2801feed78fc95` (`artifacts/submissions/45d02ca10f454ccd8e2801feed78fc95.json`).
- **Official:** IoU=0.643405, Precision=0.880577, FDR=0.119423, Pi FPS=139.7766, 326,592 bytes.
- **Frontier:** `pareto=false`. IoU remains below 0.75. The precision, Pi speed, and size gates pass.
- **Tradeoff:** The overlap-trained cutoff improves official IoU by 0.01273 over exp-013. It adds 7,024 bytes and costs 2.41 Pi FPS. Exp-019 tests whether more cutoff training data extends the improvement.

## exp-020 (2026-12-01) — Train with exact fractional mask coverage

- **Code commit:** `00d962a`.
- **Hypothesis:** Binary targets discard near-threshold coverage from small people and boundaries. A soft auxiliary BCE target from the original COCO mask preserves this information without changing the model or scorer. Success means improved overall and foreground-image IoU.
- **Setup:** `python data.py 32768 --coverage-only --workers 2` verifies that thresholded fractional counts match every cached hard target. Then run `python research.py exp-020 --scale .75 --limit 32768 --epochs 4 --batch 64 --lr .00035 --resume exp-013 --fine-stem --fused-downsample --direct-input --compact --soft-coverage`.

### exp-019 local and submission result (appended)

- **Code commit:** `04fedef`. **Candidate commit:** `a1b59ce`.
- **Local dev (not official):** IoU=0.673347, Precision=0.874366, positive-image IoU=0.399216, 330,160 bytes. Compared with exp-018, overall IoU improves 0.00558 and positive-image IoU improves 0.00841. Masks with at least 256 cells improve most.
- **Status:** Compatibility passed. Submitting the larger learned head for official Pi timing and overlap comparison.

### exp-019 official result (appended)

- **Submission ID:** `90ddba949b2f4a8294539283637e9189` (`artifacts/submissions/90ddba949b2f4a8294539283637e9189.json`).
- **Official:** IoU=0.648583, Precision=0.876223, FDR=0.123777, Pi FPS=139.2656, 330,160 bytes.
- **Frontier:** `pareto=false`. IoU is the only failing gate.
- **Tradeoff:** Official IoU improves by 0.00518 over exp-018 with 3,568 more bytes and 0.51 fewer Pi FPS. The larger head provides our best official IoU so far.

## exp-021 (2026-12-01) — Jointly fine-tune cutoff and segmentation weights

- **Code commit:** `751d419`.
- **Hypothesis:** Training only a cutoff helped, but the fixed segmentation features did not learn to support that cutoff. Joint fine-tuning with a mixture of segmentation and cutoff objectives may improve masks and empty-image behavior together. Success means higher local IoU than exp-019 with an unchanged inference topology.
- **Setup:** `python learn_threshold.py exp-013 exp-021 --limit 32768 --width 32 --resume-head exp-019 --joint-epochs 4`. Start from both the original segmenter and the best trained threshold head. Retain the same fixed development split.

### exp-015 final result (appended)

- **Code commit:** `343f413`. **Artifact commit:** `6b4449a`.
- **Local dev (not official):** IoU=0.630214, Precision=0.858397, positive-image IoU=0.389899, 1,154,368 bytes. The teacher improves substantially over its midpoint. The solo teacher falls slightly short of exp-013's fixed cutoff on overall IoU, with similar foreground overlap.
- **Status:** Local-only. Artifact exceeds the 1,000,000-byte deployment gate. Screening whether an ensemble with exp-013 provides stronger soft targets.

### exp-020 result (appended)

- **Code commit:** `00d962a`. **Artifact commit:** `6b4449a`.
- **Data check:** All 32,768 cached coverage grids reproduced the original binary mask at the 30% cutoff.
- **Local dev (not official):** Fixed IoU=0.630103. Adaptive IoU=0.651031, Precision=0.907019, positive-image IoU=0.357595, 318,976 bytes. Higher precision accompanies lower overall and positive-image IoU than exp-013.
- **Status:** Local-only. The auxiliary fractional supervision did not improve overall IoU.

## exp-022 (2026-12-01) — Distill complementary teachers into the Pi-sized model

- **Code commit:** `6348850` for teacher screening and `e55bedb` for the original distillation objective.
- **Teacher selection:** `python teacher_cache.py exp-015 runs/teacher-exp-022 --peer exp-013 --diagnose`. The equal-logit ensemble reaches 0.65648 overall and 0.41864 positive-image dev IoU with a fixed cutoff. The individual models reach 0.62901 and 0.63315 overall IoU in the same float diagnostic. The selection uses only the held-out training split. See `artifacts/exp-022-teacher-dev.json`.
- **Hypothesis:** Transfer the ensemble's complementary masks while keeping only the exp-013 student in the exported graph. Success means improved overlap against the student with comparable size and Pi speed.
- **Setup:** `python teacher_cache.py exp-015 runs/teacher-exp-022 --peer exp-013 --peer-weight .5 --limit 32768`, then `python research.py exp-022 --scale .75 --limit 32768 --epochs 5 --batch 64 --lr .0003 --resume exp-013 --fine-stem --fused-downsample --direct-input --compact --teacher-cache runs/teacher-exp-022`. Compare a newly fitted overlap-trained cutoff against exp-019.

### exp-021 result (appended)

- **Code commit:** `751d419`. **Artifact commit:** `780c9a6`.
- **Local dev (not official):** IoU=0.651342, Precision=0.887143, positive-image IoU=0.385178, 330,152 bytes. Overlap rose for small masks, but the empty-image and largest-mask groups regressed relative to exp-019.
- **Status:** Local-only. Four epochs of joint tuning did not improve the separately trained cutoff. The head and updated segmenter checkpoints are under `checkpoints/`.

## exp-023 (2026-12-01) — Matched continuation control

- **Code commit:** `4a7a4ac`.
- **Hypothesis:** Exp-022 changes both the labels and the number of training updates. A paired continuation with the same split, batch size, seed, initialization, epochs, and learning rate isolates gains due to distillation.
- **Setup:** `python research.py exp-023 --scale .75 --limit 32768 --epochs 5 --batch 64 --lr .0003 --resume exp-013 --fine-stem --fused-downsample --direct-input --compact`. Compare fixed-threshold IoU and a separately fitted cutoff against exp-022.

### exp-022 and exp-023 paired local results (appended)

- **Candidate commit:** `89bdea7`. Both heads were fitted with `python learn_threshold.py SOURCE OUTPUT --limit 32768 --width 32` on equivalent training inputs.
- **Exp-022:** Fixed IoU=0.637910. Learned-cutoff IoU=0.676394, Precision=0.877298, positive-image IoU=0.408439, 330,160 bytes.
- **Exp-023:** Fixed IoU=0.629077. Learned-cutoff IoU=0.672756, Precision=0.889575, positive-image IoU=0.401003, 330,056 bytes.
- **Status:** Both pass compatibility. Distillation improves cutoff-model IoU by 0.00364 against the control and 0.00305 against exp-019. The student also improves both small-mask groups over exp-019. Submitting exp-022; the control remains local.

## exp-024 (2026-12-01) — Scale ensemble distillation

- **Code commit:** `dc43f83`.
- **Hypothesis:** Exp-022 improves the matched control and both small-mask groups compared with the original cutoff model. Doubling teacher-target coverage could reduce overfitting to the original 32,768-image subset. Success means local overlap above exp-022 and, for the selected candidate, official throughput ≥100 Pi FPS.
- **Setup:** Extend `runs/teacher-exp-022` with `python teacher_cache.py exp-015 runs/teacher-exp-022 --peer exp-013 --peer-weight .5 --limit 65536`. Then run `python research.py exp-024 --scale .75 --limit 65536 --epochs 4 --batch 64 --lr .00025 --resume exp-022 --fine-stem --fused-downsample --direct-input --compact --teacher-cache runs/teacher-exp-022`, followed by `python learn_threshold.py exp-024 exp-024-cutoff --limit 32768 --width 32`.

### exp-022 official result (appended)

- **Submission ID:** `1b13c9113b2e4d70a382bc7eef3f58a1` (`artifacts/submissions/1b13c9113b2e4d70a382bc7eef3f58a1.json`).
- **Official:** IoU=0.650958, Precision=0.877525, FDR=0.122475, Pi FPS=138.8151, 330,160 bytes.
- **Frontier:** `pareto=false`. The Pi speed, precision, and size gates pass. IoU is 0.0990 below 0.75.
- **Tradeoff:** Distillation adds 0.00238 official IoU and 0.00130 precision over exp-019 at equal bytes and comparable Pi speed. Exp-024 is testing greater distillation coverage.

## exp-025 (2026-12-01) — Spend remaining Pi latency on deeper context

- **Code commit:** `68bcb47`.
- **Hypothesis:** The distilled fused model has 38.8 Pi FPS of headroom and leaves much of the parameter allowance unused. A warm-start capacity increase at 4×4 may improve foreground overlap more than further cutoff tuning. Success means higher IoU than exp-022 while retaining official Pi throughput at or above 100 FPS.
- **Setup:** `python research.py exp-025 --scale .75 --limit 49152 --epochs 5 --batch 64 --lr .0004 --resume exp-022 --fine-stem --fused-downsample --context-blocks 3 --expand-context --direct-input --compact`. The warm start was checked for exact float-logit equivalence on a seeded input. Fit the same 32-unit learned cutoff afterward.

### exp-024 and exp-025 local results (appended)

- **Candidate commit:** `e1d2141`.
- **Exp-024:** Fixed IoU=0.644338, positive-image IoU=0.439724. Learned-cutoff IoU=0.678947, Precision=0.887538, positive-image IoU=0.406670, 330,152 bytes. Compared with exp-022, overall IoU rises 0.00255 and foreground IoU falls 0.00177 after cutoff fitting.
- **Exp-025:** Fixed IoU=0.641961, positive-image IoU=0.434867. Learned-cutoff IoU=0.677488, Precision=0.891485, positive-image IoU=0.404687, 490,160 bytes. Fit with `python learn_threshold.py exp-025 exp-025-cutoff --limit 32768 --width 32`. Extra capacity raises file size and gives at most a small net held-out gain.
- **Status:** Both adaptive exports passed binary compatibility. Submit sequentially to compare their official Pi tradeoff.

### exp-024 official result (appended)

- **Submission ID:** `aeddfd65b1c94fc08978b651e0245f12` (`artifacts/submissions/aeddfd65b1c94fc08978b651e0245f12.json`).
- **Official:** IoU=0.654885, Precision=0.887496, FDR=0.112504, Pi FPS=141.4759, 330,152 bytes.
- **Frontier:** `pareto=false`. IoU remains below 0.75.
- **Tradeoff:** Relative to exp-022, official IoU changed by +0.003927, precision by +0.009971, and Pi FPS by +2.661.

### exp-025 official result (appended)

- **Submission ID:** `48c676b36fa84b0db79c6732a52a9653` (`artifacts/submissions/48c676b36fa84b0db79c6732a52a9653.json`).
- **Official:** IoU=0.651443, Precision=0.895562, FDR=0.104438, Pi FPS=135.3835, 490,160 bytes.
- **Frontier:** `pareto=false`. IoU was the only failing gate.
- **Tradeoff:** The deeper model trades 160,008 extra bytes, 6.09 Pi FPS, and 0.00344 IoU against 0.00807 higher precision relative to exp-024.

## Resumed research stopping summary (2026-12-01)

Reopened the search after the first stop and completed exp-014 through exp-025. The full record now covers 25 numbered experiments and 14 completed official submissions. The benchmark has no outstanding jobs. The best official IoU is exp-024-cutoff with 0.654885 IoU, 0.887496 precision, 141.4759 FPS on Raspberry Pi 4, and 330,152 bytes. Compared with the first stopping point, this improves official IoU by 0.024206 while retaining throughput above 100 FPS on Pi. Precision, Pi speed, and size meet the live gates. IoU remains 0.0951 below the strict 0.75 boundary. The live default comparison group still has no qualifying frontier entry.

The main gain came from training the cutoff against per-image overlap. Small-mask sampling and mosaics improved the smallest groups at the expense of overall IoU. Focal loss, fractional coverage, and joint fine-tuning did not improve overall IoU. A larger solo teacher failed to beat the original fixed-cutoff student. An equal-weight teacher ensemble improved local fixed-cutoff IoU to 0.6565, but transfer delivered only 0.00238 additional official IoU after learned calibration. Doubling soft-target coverage delivered another 0.00393. Using 160,008 more bytes for depth produced lower official IoU than the compact model. These diminishing gains under the tested training and inference budget are the stopping evidence. Foreground-image IoU remains 0.4067 on the best cutoff export, and masks with 1–15 foreground cells average 0.0409. The research did not establish a model that qualifies for the revised frontier.

The best artifact is `artifacts/exp-024-cutoff.tflite`. Its student and cutoff weights are `checkpoints/exp-024.weights.h5` and `checkpoints/exp-024-cutoff.weights.h5`. Candidate commits, teacher setup, evaluation reports, and the development split remain in the workspace. No extra packages or external checkpoints were used. All Python entry points compile and Git diff checks pass.
