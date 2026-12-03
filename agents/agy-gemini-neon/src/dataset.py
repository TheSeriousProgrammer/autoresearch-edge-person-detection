"""Ultra-fast thread-prefetched loader + vectorized GPU augmentation (hflip, crop/scale, color jitter)."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
import threading

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

CACHE_DIR = Path("/sandbox/work/runs/cache")


def gpu_augment_batch(
    imgs_u8: torch.Tensor,
    cov_u8: torch.Tensor,
    tlog_f16: torch.Tensor | None,
    hflip: bool = True,
    crop_scale: tuple[float, float] = (0.70, 1.0),
    crop_prob: float = 0.75,
    color_jitter: bool = True,
):
    """Vectorized GPU augmentation on a batch.

    Args:
        imgs_u8: (B, 320, 320, 3) uint8 on GPU
        cov_u8: (B, 32, 32) uint8 in [0..100] on GPU
        tlog_f16: optional (B, 32, 32) float16 on GPU
    Returns:
        x: (B, 3, 320, 320) float32 in [-1, 1]
        cov: (B, 1, 32, 32) float32 in [0, 1]
        tlog: optional (B, 1, 32, 32) float32
    """
    device = imgs_u8.device
    b = imgs_u8.shape[0]
    x = imgs_u8.permute(0, 3, 1, 2).float()  # (B, 3, 320, 320) in [0, 255]
    cov = cov_u8.unsqueeze(1).float() * 0.01  # (B, 1, 32, 32) in [0, 1]
    tlog = tlog_f16.unsqueeze(1).float() if tlog_f16 is not None else None

    # 1. Vectorized random horizontal flip
    if hflip:
        flip = torch.rand(b, device=device) < 0.5
        if flip.any():
            x[flip] = torch.flip(x[flip], dims=[3])
            cov[flip] = torch.flip(cov[flip], dims=[3])
            if tlog is not None:
                tlog[flip] = torch.flip(tlog[flip], dims=[3])

    # 2. Vectorized random square crop/scale via affine_grid + grid_sample
    if crop_scale[0] < 0.999 and crop_prob > 0.0:
        do_crop = torch.rand(b, device=device) < crop_prob
        scales = torch.empty(b, device=device).uniform_(crop_scale[0], crop_scale[1])
        scales = torch.where(do_crop, scales, torch.ones_like(scales))
        max_shift = (1.0 - scales).clamp(min=0.0)
        tx = (torch.rand(b, device=device) * 2.0 - 1.0) * max_shift
        ty = (torch.rand(b, device=device) * 2.0 - 1.0) * max_shift

        theta = torch.zeros((b, 2, 3), device=device, dtype=torch.float32)
        theta[:, 0, 0] = scales
        theta[:, 1, 1] = scales
        theta[:, 0, 2] = tx
        theta[:, 1, 2] = ty

        grid_img = F.affine_grid(theta, x.size(), align_corners=False)
        x = F.grid_sample(x, grid_img, mode="bilinear", padding_mode="border", align_corners=False)

        grid_32 = F.affine_grid(theta, cov.size(), align_corners=False)
        cov = F.grid_sample(cov, grid_32, mode="bilinear", padding_mode="border", align_corners=False)
        if tlog is not None:
            tlog = F.grid_sample(tlog, grid_32, mode="bilinear", padding_mode="border", align_corners=False)

    # 3. Vectorized color jitter (brightness, contrast, per-channel gain, 5% grayscale)
    if color_jitter:
        alpha = torch.empty((b, 1, 1, 1), device=device).uniform_(0.80, 1.20)
        beta = torch.empty((b, 1, 1, 1), device=device).uniform_(-20.0, 20.0)
        ch_scale = torch.empty((b, 3, 1, 1), device=device).uniform_(0.90, 1.10)
        x = ((x - 127.5) * alpha + 127.5 + beta) * ch_scale
        gray_mask = torch.rand(b, device=device) < 0.05
        if gray_mask.any():
            g = (0.299 * x[gray_mask, 0:1] + 0.587 * x[gray_mask, 1:2] + 0.114 * x[gray_mask, 2:3])
            x[gray_mask] = g.expand(-1, 3, -1, -1)
        x = x.clamp_(0.0, 255.0)

    # 4. Normalize to [-1, 1] matching TFLite graph
    x = (x - 127.5) * (1.0 / 127.5)
    return x, cov, tlog


class FastTrainLoader:
    """Minimal-CPU thread-prefetched batch loader; returns raw uint8/fp16 tensors for GPU augmentation."""

    def __init__(
        self,
        batch_size: int = 64,
        shuffle: bool = True,
        hflip: bool = True,
        crop_scale: tuple[float, float] = (0.72, 1.0),
        color_jitter: bool = True,
        teacher_logits_path: str | None = None,
        seed: int = 42,
        num_threads: int = 4,
        prefetch: int = 8,
    ):
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.hflip = hflip
        self.crop_scale = crop_scale
        self.color_jitter = color_jitter
        self.num_threads = num_threads
        self.prefetch = prefetch
        self.seed = seed
        self.epoch = 0

        self.rgb_dir = CACHE_DIR / "train_rgb320"
        self.rgb_npy_path = CACHE_DIR / "train_images_320.npy"
        self.rgb_mmap = np.load(self.rgb_npy_path, mmap_mode="r") if self.rgb_npy_path.exists() else None
        self.image_ids = np.load(CACHE_DIR / "train_image_ids.npy")
        self.cov32 = np.load(CACHE_DIR / "train_cov32.npy")
        self.teacher_logits = (
            np.load(teacher_logits_path, mmap_mode="r") if teacher_logits_path else None
        )
        self.n = len(self.image_ids)

    def __len__(self):
        return self.n // self.batch_size

    def _load_img(self, idx: int) -> np.ndarray:
        img_id = int(self.image_ids[idx])
        with Image.open(self.rgb_dir / f"{img_id:012d}.jpg") as im:
            return np.asarray(im, dtype=np.uint8)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch * 1009)
        self.epoch += 1
        q = Queue(maxsize=self.prefetch)
        stop_event = threading.Event()

        if self.rgb_mmap is not None:
            # Block-shuffled sequential mmap reads (16-image contiguous blocks = 4.9 MB each, 5+ GB/s)
            block_size = 16
            n_blocks = self.n // block_size
            block_order = rng.permutation(n_blocks) if self.shuffle else np.arange(n_blocks)
            window_blocks = max(8, (self.batch_size * 4) // block_size)

            def producer_mmap():
                bs = self.batch_size
                for w_start in range(0, n_blocks, window_blocks):
                    if stop_event.is_set():
                        break
                    b_ids = block_order[w_start : w_start + window_blocks]
                    imgs_list = [np.array(self.rgb_mmap[b * block_size : (b + 1) * block_size]) for b in b_ids]
                    covs_list = [self.cov32[b * block_size : (b + 1) * block_size] for b in b_ids]
                    imgs_win = np.concatenate(imgs_list, axis=0)
                    covs_win = np.concatenate(covs_list, axis=0)
                    tlog_win = (
                        np.concatenate(
                            [np.array(self.teacher_logits[b * block_size : (b + 1) * block_size], dtype=np.float16) for b in b_ids],
                            axis=0,
                        )
                        if self.teacher_logits is not None
                        else None
                    )
                    m = len(imgs_win)
                    perm = rng.permutation(m) if self.shuffle else np.arange(m)
                    for s in range(0, m - bs + 1, bs):
                        if stop_event.is_set():
                            break
                        sel = perm[s : s + bs]
                        q.put((
                            torch.from_numpy(imgs_win[sel]),
                            torch.from_numpy(covs_win[sel]),
                            torch.from_numpy(tlog_win[sel]) if tlog_win is not None else None,
                        ))
                q.put(None)

            t = threading.Thread(target=producer_mmap, daemon=True)
        else:
            order = rng.permutation(self.n) if self.shuffle else np.arange(self.n)
            n_batches = self.n // self.batch_size
            batch_indices = [order[i * self.batch_size : (i + 1) * self.batch_size] for i in range(n_batches)]

            def producer():
                with ThreadPoolExecutor(max_workers=self.num_threads) as pool:
                    for inds in batch_indices:
                        if stop_event.is_set():
                            break
                        imgs = np.stack(list(pool.map(self._load_img, inds.tolist())), axis=0)
                        covs = self.cov32[inds]
                        tlogs = np.array(self.teacher_logits[inds], dtype=np.float16) if self.teacher_logits is not None else None
                        q.put((
                            torch.from_numpy(imgs),
                            torch.from_numpy(covs),
                            torch.from_numpy(tlogs) if tlogs is not None else None,
                        ))
                q.put(None)

            t = threading.Thread(target=producer, daemon=True)

        t.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                yield item
        finally:
            stop_event.set()


def load_dev_tensors():
    """Load dev_v1 RGB (5000, 320, 320, 3) mmap and cov (5000, 32, 32) uint8."""
    dev_rgb = np.load(CACHE_DIR / "dev_images_320.npy", mmap_mode="r")
    dev_cov = np.load(CACHE_DIR / "dev_cov32.npy")
    return dev_rgb, dev_cov
