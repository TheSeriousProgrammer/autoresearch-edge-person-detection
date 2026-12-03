"""Train ConvNeXt-FPN teacher from scratch and cache hflip-TTA soft logits for train2017."""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from dataset import FastTrainLoader, gpu_augment_batch, load_dev_tensors, CACHE_DIR
from losses import SegDistillLoss
from metrics import compute_metrics
from models_teacher import ResNetSEFPNTeacher

CKPT_DIR = Path("/sandbox/work/checkpoints")


@torch.no_grad()
def evaluate_dev(model: nn.Module, dev_rgb: np.ndarray, dev_cov: np.ndarray, device: torch.device, tta: bool = False):
    model.eval()
    n = len(dev_cov)
    bs = 64
    all_logits = np.zeros((n, 32, 32), dtype=np.float32)
    for i in range(0, n, bs):
        batch = dev_rgb[i : i + bs]
        x = torch.from_numpy(np.array(batch, dtype=np.float32)).permute(0, 3, 1, 2).to(device)
        x = (x - 127.5) * (1.0 / 127.5)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits, _ = model(x)
            if tta:
                logits_f, _ = model(torch.flip(x, dims=[3]))
                logits = 0.5 * (logits + torch.flip(logits_f, dims=[3]))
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


@torch.no_grad()
def cache_train_logits(model: nn.Module, out_path: Path, device: torch.device):
    """Generate hflip-TTA soft logits (float16) for all 113,287 training images."""
    model.eval()
    rgb_npy = CACHE_DIR / "train_images_320.npy"
    rgb_mmap = np.load(rgb_npy, mmap_mode="r") if rgb_npy.exists() else None
    image_ids = np.load(CACHE_DIR / "train_image_ids.npy")
    n = len(image_ids)
    out = np.zeros((n, 32, 32), dtype=np.float16)
    bs = 128
    t0 = time.time()

    if rgb_mmap is not None:
        for i in range(0, n, bs):
            imgs = np.array(rgb_mmap[i : i + bs], dtype=np.uint8)
            x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float().to(device, memory_format=torch.channels_last)
            x = (x - 127.5) * (1.0 / 127.5)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                l1, _ = model(x)
                l2, _ = model(torch.flip(x, dims=[3]))
                logits = 0.5 * (l1 + torch.flip(l2, dims=[3]))
            out[i : i + bs] = logits[:, 0].half().cpu().numpy()
            if (i // bs) % 150 == 0:
                print(f"  cached {i}/{n} ({time.time() - t0:.1f}s)", flush=True)
    else:
        rgb_dir = CACHE_DIR / "train_rgb320"
        from concurrent.futures import ThreadPoolExecutor

        def load_img(iid):
            with Image.open(rgb_dir / f"{int(iid):012d}.jpg") as im:
                return np.asarray(im, dtype=np.uint8)

        with ThreadPoolExecutor(max_workers=4) as pool:
            for i in range(0, n, bs):
                ids = image_ids[i : i + bs]
                imgs = np.stack(list(pool.map(load_img, ids.tolist())), axis=0)
                x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float().to(device, memory_format=torch.channels_last)
                x = (x - 127.5) * (1.0 / 127.5)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    l1, _ = model(x)
                    l2, _ = model(torch.flip(x, dims=[3]))
                    logits = 0.5 * (l1 + torch.flip(l2, dims=[3]))
                out[i : i + bs] = logits[:, 0].half().cpu().numpy()
                if (i // bs) % 150 == 0:
                    print(f"  cached {i}/{n} ({time.time() - t0:.1f}s)", flush=True)

    np.save(out_path, out)
    print(f"Saved teacher TTA logits to {out_path} ({out.nbytes / 1e6:.1f} MB) in {time.time() - t0:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save", type=str, default="teacher_convnext_fpn.pt")
    ap.add_argument("--cache-out", type=str, default="teacher_convnext_logits_fp16.npy")
    ap.add_argument("--cache-only", action="store_true")
    args = ap.parse_args()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    model = ResNetSEFPNTeacher(dims=(64, 128, 256, 512), depths=(2, 3, 4, 2), fpn_dim=160).to(device, memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"ResNetSEFPNTeacher params: {n_params:,}", flush=True)

    ckpt_path = CKPT_DIR / args.save
    dev_rgb, dev_cov = load_dev_tensors()

    if args.cache_only:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["ema_state_dict"] if "ema_state_dict" in ckpt else ckpt["state_dict"])
        m_tta = evaluate_dev(model, dev_rgb, dev_cov, device, tta=True)
        print(f"Loaded teacher TTA dev: IoU={m_tta['iou']:.4f} Prec={m_tta['precision']:.4f} posIoU={m_tta['pos_iou']:.4f} negAcc={m_tta['neg_exact_acc']:.4f} th={m_tta['threshold']:.2f}")
        cache_train_logits(model, CACHE_DIR / args.cache_out, device)
        return

    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-2)
    scaler = torch.amp.GradScaler("cuda")
    criterion = SegDistillLoss(bce_w=1.0, cov_w=0.5, iou_w=0.8, neg_topk_w=0.4, neg_k=8, kd_w=0.0, presence_w=0.15)

    best_iou = -1.0
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        # Last 4 epochs: mild crop for exact center-square distribution alignment
        crop_scale = (0.90, 1.0) if epoch > args.epochs - 4 else (0.65, 1.0)
        loader = FastTrainLoader(
            batch_size=args.batch_size,
            shuffle=True,
            hflip=True,
            crop_scale=crop_scale,
            color_jitter=(epoch <= args.epochs - 2),
            seed=args.seed + epoch * 37,
        )
        # Cosine LR with 2-epoch linear warmup
        if epoch <= 2:
            lr_now = args.lr * (epoch / 2.0)
        else:
            prog = (epoch - 2) / max(1, args.epochs - 2)
            lr_now = args.lr * (0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        model.train()
        ep_t0 = time.time()
        loss_sum = 0.0
        n_steps = 0
        ema_decay = min(0.998, 1.0 - 1.0 / (epoch * 50.0 + 10.0))

        for imgs_u8, cov_u8, _ in loader:
            x, cov, _ = gpu_augment_batch(
                imgs_u8.to(device, non_blocking=True),
                cov_u8.to(device, non_blocking=True),
                None,
                hflip=True,
                crop_scale=crop_scale,
                color_jitter=(epoch <= args.epochs - 2),
            )
            x = x.to(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits, pres = model(x)
                loss, _ = criterion(logits, cov, None, pres)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()

            # EMA update
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)
                for b_ema, b in zip(ema_model.buffers(), model.buffers()):
                    b_ema.copy_(b)

            loss_sum += float(loss.detach())
            n_steps += 1

        ep_dt = time.time() - ep_t0
        # Eval every 2 epochs or last 6 epochs
        if epoch % 2 == 0 or epoch >= args.epochs - 5 or epoch == 1:
            m = evaluate_dev(ema_model, dev_rgb, dev_cov, device, tta=False)
            print(
                f"Epoch {epoch:02d}/{args.epochs} lr={lr_now:.2e} loss={loss_sum/n_steps:.4f} "
                f"dev IoU={m['iou']:.4f} Prec={m['precision']:.4f} posIoU={m['pos_iou']:.4f} "
                f"negAcc={m['neg_exact_acc']:.4f} th={m['threshold']:.2f} ({ep_dt:.1f}s)",
                flush=True,
            )
            if m["iou"] > best_iou:
                best_iou = m["iou"]
                torch.save(
                    {
                        "epoch": epoch,
                        "state_dict": model.state_dict(),
                        "ema_state_dict": ema_model.state_dict(),
                        "dev_metrics": m,
                    },
                    ckpt_path,
                )
        else:
            print(f"Epoch {epoch:02d}/{args.epochs} lr={lr_now:.2e} loss={loss_sum/n_steps:.4f} ({ep_dt:.1f}s)", flush=True)

    # Load best EMA and evaluate with hflip TTA + cache train logits
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    ema_model.load_state_dict(ckpt["ema_state_dict"])
    m_tta = evaluate_dev(ema_model, dev_rgb, dev_cov, device, tta=True)
    print(
        f"BEST TEACHER (TTA) dev IoU={m_tta['iou']:.4f} Prec={m_tta['precision']:.4f} "
        f"posIoU={m_tta['pos_iou']:.4f} negAcc={m_tta['neg_exact_acc']:.4f} th={m_tta['threshold']:.2f} "
        f"(total {(time.time()-t_start)/60:.1f}m)",
        flush=True,
    )
    cache_train_logits(ema_model, CACHE_DIR / args.cache_out, device)


if __name__ == "__main__":
    main()
