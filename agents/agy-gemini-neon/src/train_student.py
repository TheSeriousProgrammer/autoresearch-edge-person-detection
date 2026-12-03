"""Train compact student (GridNetV3 or Stride2NetV4) with cached Teacher KD + W8A8 QAT + TFLite export."""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from dataset import FastTrainLoader, gpu_augment_batch, load_dev_tensors, CACHE_DIR
from losses import SegDistillLoss
from metrics import compute_metrics
from models_student import build_student
from export_tflite import export_and_calibrate_w8a8

CKPT_DIR = Path("/sandbox/work/checkpoints")
ART_DIR = Path("/sandbox/work/artifacts")


@torch.no_grad()
def evaluate_student_pt(model: nn.Module, dev_rgb: np.ndarray, dev_cov: np.ndarray, device: torch.device):
    model.eval()
    n = len(dev_cov)
    bs = 128
    all_logits = np.zeros((n, 32, 32), dtype=np.float32)
    for i in range(0, n, bs):
        batch = dev_rgb[i : i + bs]
        x = torch.from_numpy(np.array(batch, dtype=np.float32)).permute(0, 3, 1, 2).to(device)
        x = (x - 127.5) * (1.0 / 127.5)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits, _ = model(x)
        all_logits[i : i + bs] = logits[:, 0].float().cpu().numpy()

    gt = (dev_cov >= 30).astype(np.uint8)
    best_iou = -1.0
    best_m = None
    best_th = 0.0
    for th in np.linspace(-2.5, 2.5, 51):
        preds = (all_logits > th).astype(np.uint8)
        m = compute_metrics(preds, gt)
        if m["iou"] > best_iou:
            best_iou = m["iou"]
            best_m = m
            best_th = float(th)
    best_m["threshold"] = best_th
    return best_m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", type=str, required=True)
    ap.add_argument("--config-json", type=str, required=True, help="JSON string or path to student arch cfg")
    ap.add_argument("--teacher-logits", type=str, default="teacher_convnext_logits_fp16.npy")
    ap.add_argument("--epochs", type=int, default=26)
    ap.add_argument("--qat-epochs", type=int, default=7)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--qat-lr", type=float, default=2.0e-4)
    ap.add_argument("--kd-w", type=float, default=0.8)
    ap.add_argument("--kd-temp", type=float, default=1.0)
    ap.add_argument("--neg-topk-w", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume-fp32", type=str, default="", help="Optional path to FP32 checkpoint to skip straight to QAT")
    ap.add_argument("--n-calib", type=int, default=256)
    args = ap.parse_args()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    cfg_str = args.config_json
    cfg = json.loads(Path(cfg_str).read_text()) if Path(cfg_str).exists() else json.loads(cfg_str)
    model = build_student(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{args.name}] arch={cfg['arch']} params={n_params:,} cfg={cfg}", flush=True)

    t_path = str(CACHE_DIR / args.teacher_logits) if args.teacher_logits else None
    if t_path and not Path(t_path).exists():
        raise FileNotFoundError(f"Teacher logits not found: {t_path}")

    dev_rgb, dev_cov = load_dev_tensors()
    criterion = SegDistillLoss(
        bce_w=1.0,
        cov_w=0.4,
        iou_w=0.8,
        neg_topk_w=args.neg_topk_w,
        neg_k=8,
        kd_w=args.kd_w if t_path else 0.0,
        kd_temp=args.kd_temp,
        presence_w=0.2,
    )

    fp32_ckpt = CKPT_DIR / f"{args.name}_fp32.pt"
    qat_ckpt = CKPT_DIR / f"{args.name}_qat.pt"

    # Phase 1: FP32 KD training
    if args.resume_fp32:
        ck = torch.load(args.resume_fp32, map_location=device, weights_only=False)
        model.load_state_dict(ck["ema_state_dict"] if "ema_state_dict" in ck else ck["state_dict"])
        m_fp32 = evaluate_student_pt(model, dev_rgb, dev_cov, device)
        print(f"[{args.name}] Resumed FP32 dev IoU={m_fp32['iou']:.4f} Prec={m_fp32['precision']:.4f}", flush=True)
    else:
        ema_model = copy.deepcopy(model)
        for p in ema_model.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
        scaler = torch.amp.GradScaler("cuda")
        best_fp32_iou = -1.0

        for epoch in range(1, args.epochs + 1):
            # Milder crop in final 4 epochs for exact center-square calibration
            crop_scale = (0.90, 1.0) if epoch > args.epochs - 4 else (0.72, 1.0)
            loader = FastTrainLoader(
                batch_size=args.batch_size,
                shuffle=True,
                hflip=True,
                crop_scale=crop_scale,
                color_jitter=(epoch <= args.epochs - 2),
                teacher_logits_path=t_path,
                seed=args.seed + epoch * 41,
            )
            if epoch <= 2:
                lr_now = args.lr * (epoch / 2.0)
            else:
                prog = (epoch - 2) / max(1, args.epochs - 2)
                lr_now = args.lr * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            model.train()
            ep_t0 = time.time()
            loss_sum = 0.0
            n_steps = 0
            ema_decay = min(0.998, 1.0 - 1.0 / (epoch * 50.0 + 10.0))

            for imgs_u8, cov_u8, tlog_f16 in loader:
                x, cov, tlog = gpu_augment_batch(
                    imgs_u8.to(device, non_blocking=True),
                    cov_u8.to(device, non_blocking=True),
                    tlog_f16.to(device, non_blocking=True) if tlog_f16 is not None else None,
                    hflip=True,
                    crop_scale=crop_scale,
                    color_jitter=(epoch <= args.epochs - 2),
                )
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits, pres = model(x)
                    loss, _ = criterion(logits, cov, tlog, pres)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()

                with torch.no_grad():
                    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                        p_ema.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)
                    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
                        b_ema.copy_(b)

                loss_sum += float(loss.detach())
                n_steps += 1

            ep_dt = time.time() - ep_t0
            if epoch % 3 == 0 or epoch >= args.epochs - 4 or epoch == 1:
                m = evaluate_student_pt(ema_model, dev_rgb, dev_cov, device)
                print(
                    f"[{args.name}] FP32 Ep {epoch:02d}/{args.epochs} lr={lr_now:.2e} loss={loss_sum/n_steps:.4f} "
                    f"dev IoU={m['iou']:.4f} Prec={m['precision']:.4f} posIoU={m['pos_iou']:.4f} "
                    f"negAcc={m['neg_exact_acc']:.4f} th={m['threshold']:.2f} ({ep_dt:.1f}s)",
                    flush=True,
                )
                if m["iou"] > best_fp32_iou:
                    best_fp32_iou = m["iou"]
                    torch.save(
                        {
                            "cfg": cfg,
                            "epoch": epoch,
                            "state_dict": model.state_dict(),
                            "ema_state_dict": ema_model.state_dict(),
                            "dev_metrics": m,
                        },
                        fp32_ckpt,
                    )
            else:
                print(
                    f"[{args.name}] FP32 Ep {epoch:02d}/{args.epochs} lr={lr_now:.2e} loss={loss_sum/n_steps:.4f} ({ep_dt:.1f}s)",
                    flush=True,
                )

        # Load best FP32 EMA
        ck = torch.load(fp32_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["ema_state_dict"])
        m_fp32 = ck["dev_metrics"]
        print(f"[{args.name}] Best FP32 dev IoU={m_fp32['iou']:.4f} Prec={m_fp32['precision']:.4f}", flush=True)

    # Phase 2: Full-graph W8A8 QAT fine-tuning
    if args.qat_epochs > 0:
        model.enable_qat(True)
        ema_qat = copy.deepcopy(model)
        for p in ema_qat.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW(model.parameters(), lr=args.qat_lr, weight_decay=5e-3)
        best_qat_iou = -1.0

        for epoch in range(1, args.qat_epochs + 1):
            loader = FastTrainLoader(
                batch_size=args.batch_size,
                shuffle=True,
                hflip=True,
                crop_scale=(0.92, 1.0),
                color_jitter=(epoch <= args.qat_epochs - 2),
                teacher_logits_path=t_path,
                seed=args.seed + 777 + epoch * 43,
            )
            prog = (epoch - 1) / max(1, args.qat_epochs)
            lr_now = args.qat_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            model.train()
            ep_t0 = time.time()
            loss_sum = 0.0
            n_steps = 0
            ema_decay = 0.995

            for imgs_u8, cov_u8, tlog_f16 in loader:
                x, cov, tlog = gpu_augment_batch(
                    imgs_u8.to(device, non_blocking=True),
                    cov_u8.to(device, non_blocking=True),
                    tlog_f16.to(device, non_blocking=True) if tlog_f16 is not None else None,
                    hflip=True,
                    crop_scale=(0.92, 1.0),
                    crop_prob=0.5,
                    color_jitter=(epoch <= args.qat_epochs - 2),
                )
                opt.zero_grad(set_to_none=True)
                # Run QAT in full float32 for clean STE & accurate min/max observers
                logits, pres = model(x)
                loss, _ = criterion(logits, cov, tlog, pres)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

                with torch.no_grad():
                    for p_ema, p in zip(ema_qat.parameters(), model.parameters()):
                        p_ema.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)
                    for b_ema, b in zip(ema_qat.buffers(), model.buffers()):
                        b_ema.copy_(b)

                loss_sum += float(loss.detach())
                n_steps += 1

            ep_dt = time.time() - ep_t0
            m = evaluate_student_pt(ema_qat, dev_rgb, dev_cov, device)
            print(
                f"[{args.name}] QAT  Ep {epoch:02d}/{args.qat_epochs} lr={lr_now:.2e} loss={loss_sum/n_steps:.4f} "
                f"dev IoU={m['iou']:.4f} Prec={m['precision']:.4f} posIoU={m['pos_iou']:.4f} "
                f"negAcc={m['neg_exact_acc']:.4f} th={m['threshold']:.2f} ({ep_dt:.1f}s)",
                flush=True,
            )
            if m["iou"] > best_qat_iou:
                best_qat_iou = m["iou"]
                torch.save(
                    {
                        "cfg": cfg,
                        "epoch": epoch,
                        "state_dict": model.state_dict(),
                        "ema_state_dict": ema_qat.state_dict(),
                        "dev_metrics": m,
                    },
                    qat_ckpt,
                )

        ck = torch.load(qat_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["ema_state_dict"])
        m_qat = ck["dev_metrics"]
        print(f"[{args.name}] Best QAT dev IoU={m_qat['iou']:.4f} Prec={m_qat['precision']:.4f}", flush=True)
    else:
        m_qat = None

    # Phase 3: Export W8A8 INT8 TFLite + threshold calibration + full dev_v1 verification
    out_tflite = str(ART_DIR / f"{args.name}.tflite")
    res = export_and_calibrate_w8a8(
        model, out_tflite, n_calib=args.n_calib, calib_dev_limit=5000, min_precision=0.72
    )
    res["name"] = args.name
    res["cfg"] = cfg
    res["n_params"] = n_params
    res["fp32_dev"] = m_fp32
    res["qat_dev"] = m_qat

    report_path = ART_DIR / f"{args.name}_eval.json"
    report_path.write_text(json.dumps(res, indent=2) + "\n")
    d = res["dev"]
    g = res["gate"]
    print(
        f"\n[{args.name}] FINAL EXPORTED W8A8 TFLITE:\n"
        f"  File: {out_tflite} ({res['size_bytes']:,} bytes)\n"
        f"  Dev IoU={d['iou']:.4f} Prec={d['precision']:.4f} FDR={d['fdr']:.4f} "
        f"(posIoU={d['pos_iou']:.4f}, negAcc={d['neg_exact_acc']:.4f})\n"
        f"  Gate={g['gate_passed']} Host2T={g['local_cpu_fps']:.1f} FPS\n"
        f"  Dtypes={res['inspect']['tensor_dtypes']}\n",
        flush=True,
    )


if __name__ == "__main__":
    main()
