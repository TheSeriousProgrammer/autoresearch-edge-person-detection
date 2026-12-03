"""Co-train multiple independent students on shared streamed batches (4x wall-clock speedup!).

Each student has its own architecture, optimizer, EMA, QAT, checkpoint, and calibrated W8A8 TFLite export.
Uses the 2.8 GB JPEG cache (fits in page cache, ~120s/epoch) instead of the 35 GB raw mmap.
"""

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


def make_jpeg_loader(batch_size, teacher_logits_path, seed):
    loader = FastTrainLoader(
        batch_size=batch_size,
        shuffle=True,
        teacher_logits_path=teacher_logits_path,
        seed=seed,
        num_threads=4,
        prefetch=8,
    )
    # Force 2.8 GB JPEG cache (fits in page cache, faster than 35 GB mmap thrashing)
    loader.rgb_mmap = None
    return loader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", type=str, nargs="+", required=True, help="List of name:config_path")
    ap.add_argument("--teacher-logits", type=str, default="teacher_resnet_logits_fp16.npy")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--qat-epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--qat-lr", type=float, default=2.0e-4)
    ap.add_argument("--kd-w", type=float, default=1.0)
    ap.add_argument("--kd-temp", type=float, default=1.0)
    ap.add_argument("--iou-w", type=float, default=1.2)
    ap.add_argument("--cov-w", type=float, default=0.2)
    ap.add_argument("--neg-topk-w", type=float, default=0.15)
    ap.add_argument("--crop-min", type=float, default=0.82)
    ap.add_argument("--crop-prob", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-calib", type=int, default=256)
    args = ap.parse_args()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    t_path = str(CACHE_DIR / args.teacher_logits)
    assert Path(t_path).exists(), f"Missing teacher logits: {t_path}"
    dev_rgb, dev_cov = load_dev_tensors()

    criterion = SegDistillLoss(
        bce_w=1.0,
        cov_w=args.cov_w,
        iou_w=args.iou_w,
        neg_topk_w=args.neg_topk_w,
        neg_k=8,
        kd_w=args.kd_w,
        kd_temp=args.kd_temp,
        presence_w=0.15,
    )

    # Build all independent students
    students = []
    for sp in args.specs:
        name, cfg_path = sp.split(":", 1)
        cfg = json.loads(Path(cfg_path).read_text())
        model = build_student(cfg).to(device)
        ema = copy.deepcopy(model)
        for p in ema.parameters():
            p.requires_grad_(False)
        n_p = sum(p.numel() for p in model.parameters())
        print(f"Registered student [{name}]: arch={cfg['arch']} params={n_p:,}", flush=True)
        students.append({
            "name": name,
            "cfg": cfg,
            "n_params": n_p,
            "model": model,
            "ema": ema,
            "opt": torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2),
            "scaler": torch.amp.GradScaler("cuda"),
            "best_fp32_iou": -1.0,
            "best_qat_iou": -1.0,
            "fp32_ckpt": CKPT_DIR / f"{name}_fp32.pt",
            "qat_ckpt": CKPT_DIR / f"{name}_qat.pt",
            "fp32_dev": None,
            "qat_dev": None,
        })

    # Phase 1: Shared-batch FP32 KD training
    for epoch in range(1, args.epochs + 1):
        crop_scale = (0.92, 1.0) if epoch > args.epochs - 4 else (args.crop_min, 1.0)
        crop_prob = 0.25 if epoch > args.epochs - 4 else args.crop_prob
        color_jitter = (epoch <= args.epochs - 2)
        loader = make_jpeg_loader(args.batch_size, t_path, seed=args.seed + epoch * 41)

        if epoch <= 2:
            lr_now = args.lr * (epoch / 2.0)
        else:
            prog = (epoch - 2) / max(1, args.epochs - 2)
            lr_now = args.lr * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for st in students:
            for pg in st["opt"].param_groups:
                pg["lr"] = lr_now
            st["model"].train()
            st["loss_sum"] = 0.0

        ep_t0 = time.time()
        n_steps = 0
        ema_decay = min(0.996, 1.0 - 1.0 / (epoch * 40.0 + 10.0))

        for imgs_u8, cov_u8, tlog_f16 in loader:
            x, cov, tlog = gpu_augment_batch(
                imgs_u8.to(device, non_blocking=True),
                cov_u8.to(device, non_blocking=True),
                tlog_f16.to(device, non_blocking=True),
                hflip=True,
                crop_scale=crop_scale,
                crop_prob=crop_prob,
                color_jitter=color_jitter,
            )
            for st in students:
                opt = st["opt"]
                scaler = st["scaler"]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits, pres = st["model"](x)
                    loss, _ = criterion(logits, cov, tlog, pres)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(st["model"].parameters(), 2.0)
                scaler.step(opt)
                scaler.update()

                with torch.no_grad():
                    for p_ema, p in zip(st["ema"].parameters(), st["model"].parameters()):
                        p_ema.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)
                    for b_ema, b in zip(st["ema"].buffers(), st["model"].buffers()):
                        b_ema.copy_(b)
                st["loss_sum"] += float(loss.detach())
            n_steps += 1

        ep_dt = time.time() - ep_t0
        do_eval = (epoch % 4 == 0 or epoch >= args.epochs - 3 or epoch == 1)
        print(f"=== FP32 Epoch {epoch:02d}/{args.epochs} lr={lr_now:.2e} ({ep_dt:.1f}s) ===", flush=True)
        for st in students:
            if do_eval:
                m = evaluate_student_pt(st["ema"], dev_rgb, dev_cov, device)
                print(
                    f"  [{st['name']}] loss={st['loss_sum']/n_steps:.4f} dev IoU={m['iou']:.4f} "
                    f"Prec={m['precision']:.4f} posIoU={m['pos_iou']:.4f} negAcc={m['neg_exact_acc']:.4f} th={m['threshold']:.2f}",
                    flush=True,
                )
                if m["iou"] > st["best_fp32_iou"]:
                    st["best_fp32_iou"] = m["iou"]
                    st["fp32_dev"] = m
                    torch.save(
                        {"cfg": st["cfg"], "epoch": epoch, "ema_state_dict": st["ema"].state_dict(), "dev_metrics": m},
                        st["fp32_ckpt"],
                    )
            else:
                print(f"  [{st['name']}] loss={st['loss_sum']/n_steps:.4f}", flush=True)

    # Phase 2: Shared-batch W8A8 QAT fine-tuning (optional)
    if args.qat_epochs > 0:
        for st in students:
            ck = torch.load(st["fp32_ckpt"], map_location=device, weights_only=False)
            st["model"].load_state_dict(ck["ema_state_dict"])
            st["model"].enable_qat(True)
            st["ema"] = copy.deepcopy(st["model"])
            for p in st["ema"].parameters():
                p.requires_grad_(False)
            st["opt"] = torch.optim.AdamW(st["model"].parameters(), lr=args.qat_lr, weight_decay=5e-3)

    for epoch in range(1, args.qat_epochs + 1):
        loader = make_jpeg_loader(args.batch_size, t_path, seed=args.seed + 777 + epoch * 43)
        prog = (epoch - 1) / max(1, args.qat_epochs)
        lr_now = args.qat_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for st in students:
            for pg in st["opt"].param_groups:
                pg["lr"] = lr_now
            st["model"].train()
            st["loss_sum"] = 0.0

        ep_t0 = time.time()
        n_steps = 0
        for imgs_u8, cov_u8, tlog_f16 in loader:
            x, cov, tlog = gpu_augment_batch(
                imgs_u8.to(device, non_blocking=True),
                cov_u8.to(device, non_blocking=True),
                tlog_f16.to(device, non_blocking=True),
                hflip=True,
                crop_scale=(0.92, 1.0),
                crop_prob=0.5,
                color_jitter=(epoch <= args.qat_epochs - 2),
            )
            for st in students:
                opt = st["opt"]
                opt.zero_grad(set_to_none=True)
                logits, pres = st["model"](x)
                loss, _ = criterion(logits, cov, tlog, pres)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(st["model"].parameters(), 2.0)
                opt.step()
                with torch.no_grad():
                    for p_ema, p in zip(st["ema"].parameters(), st["model"].parameters()):
                        p_ema.mul_(0.995).add_(p, alpha=0.005)
                    for b_ema, b in zip(st["ema"].buffers(), st["model"].buffers()):
                        b_ema.copy_(b)
                st["loss_sum"] += float(loss.detach())
            n_steps += 1

        ep_dt = time.time() - ep_t0
        print(f"=== QAT  Epoch {epoch:02d}/{args.qat_epochs} lr={lr_now:.2e} ({ep_dt:.1f}s) ===", flush=True)
        for st in students:
            m = evaluate_student_pt(st["ema"], dev_rgb, dev_cov, device)
            print(
                f"  [{st['name']}] loss={st['loss_sum']/n_steps:.4f} dev IoU={m['iou']:.4f} "
                f"Prec={m['precision']:.4f} posIoU={m['pos_iou']:.4f} negAcc={m['neg_exact_acc']:.4f} th={m['threshold']:.2f}",
                flush=True,
            )
            if m["iou"] > st["best_qat_iou"]:
                st["best_qat_iou"] = m["iou"]
                st["qat_dev"] = m
                torch.save(
                    {"cfg": st["cfg"], "epoch": epoch, "ema_state_dict": st["ema"].state_dict(), "dev_metrics": m},
                    st["qat_ckpt"],
                )

    # Phase 3: Export all 4 calibrated W8A8 TFLite models + full dev_v1 evaluation
    for st in students:
        use_qat = (st["qat_dev"] is not None and st["fp32_dev"] is not None and st["qat_dev"]["iou"] >= st["fp32_dev"]["iou"] - 0.003)
        ckpt_use = st["qat_ckpt"] if use_qat else st["fp32_ckpt"]
        ck = torch.load(ckpt_use, map_location="cpu", weights_only=False)
        st["model"].cpu().load_state_dict(ck["ema_state_dict"])
        out_tflite = str(ART_DIR / f"{st['name']}.tflite")
        res = export_and_calibrate_w8a8(
            st["model"], out_tflite, n_calib=args.n_calib, calib_dev_limit=5000, min_precision=0.76
        )
        res["name"] = st["name"]
        res["cfg"] = st["cfg"]
        res["n_params"] = st["n_params"]
        res["fp32_dev"] = st["fp32_dev"]
        res["qat_dev"] = st["qat_dev"]
        (ART_DIR / f"{st['name']}_eval.json").write_text(json.dumps(res, indent=2) + "\n")
        d = res["dev"]
        g = res["gate"]
        print(
            f"\n[{st['name']}] FINAL EXPORTED W8A8 TFLITE:\n"
            f"  File: {out_tflite} ({res['size_bytes']:,} bytes)\n"
            f"  Dev IoU={d['iou']:.4f} Prec={d['precision']:.4f} FDR={d['fdr']:.4f} "
            f"(posIoU={d['pos_iou']:.4f}, negAcc={d['neg_exact_acc']:.4f})\n"
            f"  Gate={g['gate_passed']} parity={res['parity_max_diff']:.1e}\n",
            flush=True,
        )


if __name__ == "__main__":
    main()
