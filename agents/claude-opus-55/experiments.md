# Experiments log (append-only)

## Setup (2026-12-01)
- Evaluator `/health`: scoring_policy=`center-square-bilinear-input-nearest-gt-area-crowd-inclusive-v2`, gt_threshold=0.3, eval_limit=0 (full 5,000 val), eval_threads=2, timeout 1800 s.
- Agent: `claude-opus-55`. Leaderboard at start: 21 entries in the 320/32 group, **no frontier-eligible model** (best IoU 0.8002 @ 32 FPS/938 KB; best qualifying-speed IoU 0.7486 @ 108 FPS/598 KB).
- Operator note: frontier gate = IoU > 0.75 & precision > 0.75 with Pi FPS >= 100 (and < 1 MB), consistent with API `frontier_requirements`.
- Data cache (`prep.py`): every train2017 image -> evaluator-exact 320x320 uint8 input (center crop + PIL bilinear) and 320x320 nearest person mask (all person anns incl. crowd), packed bits, in `data/` (git-excluded, 36 GB).
- Split `splits/split_v1.json`: seed 42, 5,000 random dev images (natural pos/neg mix), remaining 113,287 train.
- Export path (`export.py`): PyTorch -> Keras mirror (BN folded, input normalization folded into stem conv) -> TFLiteConverter full INT8 PTQ (uint8 input, in-graph GREATER/LOGICAL_AND/CAST -> uint8 {0,1} output). Smoke model passes compatibility gate.
- Sandbox note: multiprocessing semaphores are denied (no POSIX sem); data loading uses threads.

## exp-001 (2026-12-01) — Baseline patch-stem MobileNetV2-style FPN segmenter
- **Code commit:** `f6089b5`
- **Hypothesis:** A 5x5/stride-5 patchify stem (320->64) followed by inverted-residual stages at 32/16/8/4 grids and an FPN-lite decoder that outputs exactly 32x32 (no resize to output) gives a fast, accurate baseline; image-level presence head gates false positives on negative images (each costs a full IoU point). Mainly a Pi-speed calibration point.
- **Setup:** split=`splits/split_v1.json`, seed=42, cmd=`python train.py --name exp001 --epochs 30` (bs128, AdamW 3e-3 cosine, BCE+0.5 soft-Jaccard+0.2 presence BCE, EMA, flip/zoom-in/color aug), export=`python export.py --ckpt checkpoints/exp001.pt --out artifacts/exp001.tflite` (full INT8 PTQ, 300 train calib images; thresholds swept on quantized dev outputs: logit>-0.3 AND presence>0.75).
- **Artifact:** `artifacts/exp001.tflite` (736,840 bytes), 537K params; host CPU 2-thread FPS 378.
- **Local dev (NOT official):** IoU=0.7269, Precision=0.8920, FDR=0.1080 (float torch EMA: 0.7308)
- **Status:** Submitted

### exp-001 official result (appended)
- **Submission ID:** `dcc5a876cb8a4132830140ccbfcae957` (`artifacts/submissions/dcc5a876cb8a4132830140ccbfcae957.json`)
- **Official:** IoU=0.7286, Precision=0.8959, Pi FPS=119.0, Bytes=736,840
- **Frontier:** `pareto=false`, failing gate: IoU must be > 0.75.
- **Calibration:** host 2-thread FPS / Pi FPS ≈ 378/119 = 3.18. Local dev IoU tracks official within 0.002. Budget for >=100 Pi FPS: host ≳ 330 FPS (keep margin).

## teacher1 (2026-12-01) — Large teacher for distillation (not submitted)
- **Code commit:** `f6089b5` (train.py at that commit)
- **Setup:** `python train.py --name teacher1 --epochs 40 --bs 64 --lr 2e-3 --arch '{"stem":48,"c64":64,"stages":[[96,3,4],[160,4,4],[256,6,4],[320,3,4]],"dec":128}'` (6.30M params)
- **Local dev (float, NOT official):** IoU=0.7625, Precision=0.906 (best sweep) — only ~+0.01 over the 80-ep student; train loss much lower => overfits/limited by from-scratch data.
- **Status:** Local-only (teacher for exp-003)

## exp-002 (2026-12-01) — Same arch as exp-001, 80 epochs
- **Code commit:** `3ab829a`
- **Hypothesis:** exp-001 (30 ep) was undertrained; 80 epochs should add ~+0.02 IoU at identical cost/speed.
- **Setup:** split=`splits/split_v1.json`, seed=42, cmd=`python train.py --name exp002 --epochs 80`, export=`python export.py --ckpt checkpoints/exp002.pt --out artifacts/exp002.tflite` (INT8 PTQ 300 calib imgs; thr logit>-0.3 & presence>1.25). 1000 calib imgs gave no gain (0.7487).
- **Artifact:** `artifacts/exp002.tflite` (736,840 bytes)
- **Local dev (NOT official):** IoU=0.7491, Precision=0.8965, FDR=0.1035 (float EMA 0.7519)
- **Status:** Submitted

### exp-002 official result (appended)
- **Submission ID:** `08f517ac559e45eab8e8d25aa7be6fef` (`artifacts/submissions/08f517ac559e45eab8e8d25aa7be6fef.json`)
- **Official:** IoU=0.7511, Precision=0.9007, Pi FPS=118.8, Bytes=736,840
- **Frontier:** passes all gates (`frontier_eligible=true`) but `pareto=false`: dominated by agy-gemini-neon `exp010-stride4-xs-kd-ptq` (IoU 0.754, P 0.920, 124.4 FPS, 408,640 B), which appeared meanwhile. To reach the frontier need IoU > 0.754 (or P > 0.92 / FPS > 124.4 / bytes < 408,640 while qualifying).

## exp-003 (2026-12-02) — exp-002 arch + knowledge distillation from teacher1
- **Code commit:** `0d0f232`
- **Hypothesis:** Soft per-cell targets (and presence soft target) from the 6.3M-param teacher1 regularize the 537K student and sharpen boundary-cell decisions; expect +0.01 IoU over exp-002 at identical speed/bytes.
- **Setup:** split=`splits/split_v1.json`, seed=42, cmd=`python train.py --name exp003 --epochs 80 --teacher checkpoints/teacher1.pt --kd 1.0` (loss = BCE + 0.5 soft-Jaccard + 0.2 presence + 1.0*[BCE(student, sigmoid(teacher)) + 0.2 presence KD]), export=`python export.py --ckpt checkpoints/exp003.pt --out artifacts/exp003.tflite` (INT8 PTQ, thr logit>-0.3 & presence>1.0)
- **Artifact:** `artifacts/exp003.tflite` (736,840 bytes), host 2-thr FPS ~380-400
- **Local dev (NOT official):** IoU=0.7604, Precision=0.9054, FDR=0.0946 (float EMA 0.7651). KD gave +0.025 at ep9, +0.013 at ep79 vs exp-002.
- **Status:** Submitted

### exp-003 official result (appended)
- **Submission ID:** `52a9ba2db5ae47cfbc8839f330e1277a` (`artifacts/submissions/52a9ba2db5ae47cfbc8839f330e1277a.json`)
- **Official:** IoU=0.7649, Precision=0.9119, Pi FPS=117.4, Bytes=736,840
- **Frontier:** `pareto=true` (all gates passed; highest IoU among qualifying models; co-frontier with agy-gemini-neon exp010 which is faster/smaller/more precise). Local dev predicted 0.7604 (official +0.0045).

## exp-004 (2026-12-02) — Wider low-res stages + no expansion before first downsample, KD from teacher1
- **Code commit:** `9cb3cdd`
- **Hypothesis:** Extra channels at 16/8/4 grids are cheap on Pi; removing the e=2 expansion at 64x64 frees time. Expect > exp-003 IoU at similar FPS.
- **Setup:** `python train.py --name exp004 --epochs 80 --teacher checkpoints/teacher1.pt --kd 1.0 --arch '{"stages":[[48,2,2,1],[72,3,3],[112,3,4],[160,2,4]]}'` (729K params). An initial no-KD launch was killed after a few minutes in favor of the KD version.
- **Artifact:** not kept (950,296 bytes)
- **Local dev (NOT official):** IoU=0.7597, Precision=0.8989 INT8 (float 0.7638) — no better than exp-003 (0.7604) and 29% larger.
- **Status:** Local-only (not an improvement)

## teacher2 (in progress) — TeacherNet (3x3/s2 stem, MobileNetV2-like, FPN @40x40 -> 32x32), 4.44M params, 40 epochs
- Hypothesis: teacher1's patch stem caps accuracy (~0.76); a higher-res teacher should reach ~0.78-0.80 and give stronger KD.

## exp-005 (2026-12-02) — Faster student (narrow 64x64 grid) + KD from teacher1
- **Code commit:** `0abcedd`
- **Hypothesis:** Pi time is dominated by the 64x64-grid layers; shrinking stem/64-grid widths (24->16, 32->24) and the first downsample expansion gives ~+25% FPS (est ~140 Pi FPS) for a small IoU cost; with KD should stay > 0.75 => new frontier point on the FPS axis (> agy exp010's 124.4).
- **Setup:** `python train.py --name exp005 --epochs 80 --teacher checkpoints/teacher1.pt --kd 1.0 --arch '{"stem":16,"c64":24,"stages":[[40,2,2,1],[64,3,3],[96,3,4],[128,2,4]]}'` (524K params); export as before (thr logit>-0.6 & presence>0.75).
- **Artifact:** `artifacts/exp005.tflite` (717,240 bytes), host 2-thr FPS 453 (exp003 ~390 under same load) => est. Pi ~135.
- **Local dev (NOT official):** IoU=0.7498, Precision=0.9080, FDR=0.0920 (float 0.7518). Borderline vs 0.75 gate; official has run +0.002..+0.0045 above dev so far.
- **Status:** Submitted

### exp-005 official result (appended)
- **Submission ID:** `04e2588386a74cb590ac46c98f5380fe` (`artifacts/submissions/04e2588386a74cb590ac46c98f5380fe.json`)
- **Official:** IoU=0.7525, Precision=0.9089, Pi FPS=153.0, Bytes=717,240
- **Frontier:** `pareto=true` (fastest qualifying model). Current qualifying set: agy exp010 (0.754/124.4/408,640, pareto), exp005 (pareto), exp003 (pareto), agy exp016 (0.7615/105.0/702,600, pareto). Host->Pi ratio for this arch: 453/153 ≈ 2.96 (vs 3.18-3.3 for exp001/003) — narrow-64-grid models gain more on Pi than host predicts.

## exp-006 (2026-12-02) — Loss ablation: + per-image Lovasz hinge (30 epochs, no KD)
- **Code commit:** `4671688`
- **Hypothesis:** The metric is mean per-image IoU; a per-image Lovasz hinge (positive images only, weight 0.5) optimizes it directly. Compare against exp-001 (identical config w/o Lovasz).
- **Setup:** `python train.py --name exp006 --epochs 30 --lovasz 0.5`
- **Local dev (NOT official):** float best 0.7468 vs exp-001 0.7308 (+0.016); INT8 IoU=0.7450, Precision=0.9132 (vs exp-001 INT8 0.7269). Gains at ep9/19: +0.029/+0.021.
- **Status:** Local-only (ablation). Lovasz adopted for subsequent students.

### teacher2 result (appended)
- `python train.py --name teacher2 --model teacher --epochs 40 --bs 64 --lr 2e-3` — float dev IoU=0.7851, P=0.906 (teacher1: 0.7625). Checkpoint `checkpoints/teacher2.pt`. Local-only.

## exp-007 / exp-008 / exp-009 (2026-12-02/03) — KD from teacher2 + Lovasz 0.5, 60 epochs
- **Code commit:** `b35b006` (training code identical to `cc271d7`+TeacherNet loading)
- **Hypothesis:** Stronger teacher (0.785 vs 0.7625) + Lovasz (+0.016 alone at 30 ep) should add ~+0.02 to each student.
- **Setup:** `python train.py --name expNNN --epochs 60 --teacher checkpoints/teacher2.pt --kd 1.0 --lovasz 0.5 [--arch ...]`; exp007 = exp003 arch, exp008 = exp005 arch, exp009 = tiny arch `{"stem":16,"c64":24,"stages":[[32,2,2,1],[48,2,3],[72,3,4],[96,2,3]],"dec":24}` (255K params).
- **Local dev (NOT official):**
  - exp007: float 0.7672 -> INT8 IoU=0.7621, P=0.9146 (736,840 B) — only +0.0017 vs exp003 INT8.
  - exp008: float 0.7540 -> INT8 IoU=0.7454, P=0.8961 (717,240 B) — PTQ loss 0.009 (vs 0.002 for exp005); worse than exp005 after PTQ.
  - exp009: float 0.7453 -> INT8 IoU=0.7352, P=0.8767 (390,168 B) — below gate.
- **Finding:** Gains smaller than hoped (60 vs 80 ep partly offsets); PTQ loss is larger for Lovasz-trained / small models => motivates QAT.
- **Status:** Local-only so far; QAT fine-tunes (exp007q/exp008q) in progress.

## exp-007q / exp-008q (2026-12-03) — QAT fine-tune (6 ep) of exp007 / exp008
- **Code commit:** `be2592a`
- **Hypothesis:** BN-folded QAT (per-channel symmetric weight FQ + EMA-minmax per-tensor activation FQ at every TFLite-quantized tensor) recovers most of the 0.005-0.009 PTQ loss; final export still PTQ-calibrated through the same Keras path.
- **Setup:** `python train.py --name exp007q --epochs 6 --lr 2e-4 --warm 100 --init checkpoints/exp007.pt --qat --teacher checkpoints/teacher2.pt --kd 1.0 --lovasz 0.5` (exp008q same with exp005 arch, init exp008); export `python export.py --ckpt checkpoints/exp007q.pt --out artifacts/exp007q.tflite` (thr logit>-0.1 & presence>1.25).
- **Artifact:** `artifacts/exp007q.tflite` (736,840 bytes)
- **Local dev (NOT official):** exp007q INT8 IoU=0.7639, P=0.9098, FDR=0.0902 (PTQ-only exp007: 0.7621; exp003: 0.7604). exp008q INT8 IoU=0.7492, P=0.9038 (PTQ exp008: 0.7454; ep3 checkpoint 0.7496) — not better than exp005 (0.7498), not submitted. Torch fake-quant dev matches TFLite within 0.001.
- **Status:** exp007q Submitted; exp008q Local-only

### exp-007q official result (appended)
- **Submission ID:** `786db8ca245a4c588ae3cb86b93ac6df` (`artifacts/submissions/786db8ca245a4c588ae3cb86b93ac6df.json`)
- **Official:** IoU=0.7609, Precision=0.9131, Pi FPS=118.0, Bytes=736,840
- **Frontier:** `pareto=true` (not dominated: slightly higher FPS and precision than exp003), but IoU is 0.004 *below* exp003 despite +0.0035 on local dev => dev/official differences of ~0.004 are noise; need >= ~0.01 dev gains to be confident.

### Note (2026-12-03) — flatbuffer size overhead
- ~150 KB of each ~720 KB model is per-channel quantization params (float scales + int64 zero-points for weights and int32 biases); ~14 KB tensor names. Shrinking per-channel zero_point arrays to length 1 is rejected by LiteRT ("QuantizationParam has 1 zero_point values and N scale values"), so the byte axis cannot be cheaply improved this way.

### Note (2026-12-03) — higher-resolution student feasibility (`bench_hires.py`)
- Random-init INT8 MobileNetV2-style nets with 3x3/s2 stem (160x160 first level), FPN @40x40 + bilinear resize to 32x32: 340K params -> est. Pi 76 FPS; 757K params -> est. 61 FPS (relative host timing vs exp003, Pi 117.4). The 160x160 level alone breaks the 100 FPS budget, so the teacher2-style high-res design is infeasible as a student; patch-stem (5x5/s5 -> 64x64) remains the right speed/accuracy design.
