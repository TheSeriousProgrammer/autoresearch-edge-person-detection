"""Create reproducible stratified train/dev split and precompute 320x320 / 32x32 cache."""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

COCO_IMG_DIR = Path("/datasets/train/train2017")
COCO_ANN_FILE = Path("/datasets/train/annotations/instances_train2017.json")
WORK_DIR = Path("/sandbox/work")
SPLIT_FILE = WORK_DIR / "splits" / "dev_v1.json"
CACHE_DIR = WORK_DIR / "runs" / "cache"

INPUT_SIZE = 320
OUTPUT_SIZE = 32
DEV_SIZE = 5000
SEED = 2026

# Global worker state
_IMG_ANNS = None
_RGB_DIR = None


def _init_worker(img_anns, rgb_dir):
    global _IMG_ANNS, _RGB_DIR
    _IMG_ANNS = img_anns
    _RGB_DIR = Path(rgb_dir)


def _process_one(item):
    """Process one image: center-square crop, resize 320x320 RGB, exact 320 mask & 32x32 cov."""
    idx_out, img_id, file_name, width, height, save_jpg, return_rgb = item
    img_path = COCO_IMG_DIR / file_name
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        box = (left, top, left + side, top + side)
        im_resized = im.crop(box).resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
        if save_jpg:
            out_jpg = _RGB_DIR / f"{img_id:012d}.jpg"
            if not out_jpg.exists():
                im_resized.save(out_jpg, format="JPEG", quality=95)
        rgb = np.asarray(im_resized, dtype=np.uint8) if return_rgb else None

    anns = _IMG_ANNS.get(img_id, [])
    if not anns:
        mask_320 = np.zeros((INPUT_SIZE, INPUT_SIZE), dtype=np.uint8)
        cov_32 = np.zeros((OUTPUT_SIZE, OUTPUT_SIZE), dtype=np.uint8)
    else:
        mask_full = np.zeros((height, width), dtype=np.uint8)
        for seg in anns:
            if isinstance(seg, list):
                rles = mask_utils.frPyObjects(seg, height, width)
                rle = mask_utils.merge(rles)
            elif isinstance(seg, dict) and isinstance(seg.get("counts"), list):
                rle = mask_utils.frPyObjects(seg, height, width)
            else:
                rle = seg
            m = mask_utils.decode(rle)
            if m.ndim == 3:
                m = np.any(m, axis=2)
            mask_full |= (m > 0).astype(np.uint8)

        # Match PIL image dimensions (in case of any discrepancy, though COCO matches)
        side_m = min(width, height)
        left_m = (width - side_m) // 2
        top_m = (height - side_m) // 2
        mask_crop = mask_full[top_m : top_m + side_m, left_m : left_m + side_m]

        samp = np.minimum(
            side_m - 1,
            ((np.arange(INPUT_SIZE) + 0.5) * side_m / INPUT_SIZE).astype(np.int64),
        )
        mask_320 = mask_crop[np.ix_(samp, samp)]
        cov_32 = mask_320.reshape(OUTPUT_SIZE, 10, OUTPUT_SIZE, 10).sum(axis=(1, 3)).astype(np.uint8)

    packed = np.packbits(mask_320.reshape(-1))
    return idx_out, rgb, packed, cov_32


def main():
    t0 = time.time()
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rgb_dir = CACHE_DIR / "train_rgb320"
    rgb_dir.mkdir(parents=True, exist_ok=True)

    print("Loading COCO annotations...")
    with open(COCO_ANN_FILE, "r") as f:
        coco = json.load(f)

    person_cat_id = [c["id"] for c in coco["categories"] if c["name"] == "person"][0]
    img_anns = {}
    crowd_imgs = set()
    for ann in coco["annotations"]:
        if ann["category_id"] == person_cat_id:
            img_id = ann["image_id"]
            img_anns.setdefault(img_id, []).append(ann["segmentation"])
            if ann.get("iscrowd", 0) == 1:
                crowd_imgs.add(img_id)

    images = sorted(coco["images"], key=lambda x: x["id"])
    print(f"Loaded {len(images)} images, {len(img_anns)} with person annotations ({time.time() - t0:.1f}s)")

    # Stratified split: 0 = no person, 1 = person (no crowd), 2 = person (crowd)
    rng = np.random.default_rng(SEED)
    strata = {0: [], 1: [], 2: []}
    for img in images:
        iid = img["id"]
        if iid not in img_anns:
            strata[0].append(img)
        elif iid in crowd_imgs:
            strata[2].append(img)
        else:
            strata[1].append(img)

    dev_imgs = []
    train_imgs = []
    n_total = len(images)
    for k, grp in strata.items():
        perm = rng.permutation(len(grp))
        n_dev_k = int(round(DEV_SIZE * len(grp) / n_total))
        dev_idx = set(perm[:n_dev_k].tolist())
        for i, img in enumerate(grp):
            if i in dev_idx:
                dev_imgs.append(img)
            else:
                train_imgs.append(img)

    # Adjust exact DEV_SIZE if rounding was off by 1
    while len(dev_imgs) > DEV_SIZE:
        train_imgs.append(dev_imgs.pop())
    while len(dev_imgs) < DEV_SIZE:
        dev_imgs.append(train_imgs.pop())

    dev_imgs.sort(key=lambda x: x["id"])
    train_imgs.sort(key=lambda x: x["id"])

    split_data = {
        "seed": SEED,
        "input_size": INPUT_SIZE,
        "output_size": OUTPUT_SIZE,
        "n_train": len(train_imgs),
        "n_dev": len(dev_imgs),
        "dev_image_ids": [im["id"] for im in dev_imgs],
        "train_image_ids": [im["id"] for im in train_imgs],
    }
    SPLIT_FILE.write_text(json.dumps(split_data))
    print(f"Saved split to {SPLIT_FILE}: train={len(train_imgs)}, dev={len(dev_imgs)}")

    # Precompute dev set (exact uncompressed RGB uint8 + packed 320 mask + 32x32 cov)
    dev_rgb_path = CACHE_DIR / "dev_images_320.npy"
    dev_cov_path = CACHE_DIR / "dev_cov32.npy"
    dev_pack_path = CACHE_DIR / "dev_masks_320_packed.npy"

    if not (dev_rgb_path.exists() and dev_cov_path.exists() and dev_pack_path.exists()):
        print("Precomputing dev set (5,000 images)...")
        t1 = time.time()
        dev_rgb = np.zeros((len(dev_imgs), INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
        dev_cov = np.zeros((len(dev_imgs), OUTPUT_SIZE, OUTPUT_SIZE), dtype=np.uint8)
        dev_pack = np.zeros((len(dev_imgs), (INPUT_SIZE * INPUT_SIZE) // 8), dtype=np.uint8)

        tasks = [
            (i, im["id"], im["file_name"], im["width"], im["height"], False, True)
            for i, im in enumerate(dev_imgs)
        ]
        _init_worker(img_anns, str(rgb_dir))
        with ThreadPoolExecutor(max_workers=4) as ex:
            for i, rgb, packed, cov in ex.map(_process_one, tasks):
                dev_rgb[i] = rgb
                dev_pack[i] = packed
                dev_cov[i] = cov

        np.save(dev_rgb_path, dev_rgb)
        np.save(dev_cov_path, dev_cov)
        np.save(dev_pack_path, dev_pack)
        gt_pos = (dev_cov >= 30).any(axis=(1, 2)).sum()
        print(f"Dev precomputed in {time.time() - t1:.1f}s. Non-empty GT after crop: {gt_pos}/{len(dev_imgs)} ({gt_pos/len(dev_imgs)*100:.2f}%)")
    else:
        print("Dev cache already exists, skipping.")

    # Precompute train set (320x320 JPEG Q95 + packed 320 mask + 32x32 cov)
    train_cov_path = CACHE_DIR / "train_cov32.npy"
    train_pack_path = CACHE_DIR / "train_masks_320_packed.npy"
    train_ids_path = CACHE_DIR / "train_image_ids.npy"

    if not (train_cov_path.exists() and train_pack_path.exists() and train_ids_path.exists()):
        print(f"Precomputing train set ({len(train_imgs)} images)...")
        t2 = time.time()
        train_cov = np.zeros((len(train_imgs), OUTPUT_SIZE, OUTPUT_SIZE), dtype=np.uint8)
        train_pack = np.zeros((len(train_imgs), (INPUT_SIZE * INPUT_SIZE) // 8), dtype=np.uint8)
        train_ids = np.array([im["id"] for im in train_imgs], dtype=np.int64)

        tasks = [
            (i, im["id"], im["file_name"], im["width"], im["height"], True, False)
            for i, im in enumerate(train_imgs)
        ]
        done = 0
        _init_worker(img_anns, str(rgb_dir))
        with ThreadPoolExecutor(max_workers=4) as ex:
            for i, _, packed, cov in ex.map(_process_one, tasks):
                train_pack[i] = packed
                train_cov[i] = cov
                done += 1
                if done % 20000 == 0:
                    print(f"  processed {done}/{len(train_imgs)} ({time.time() - t2:.1f}s)", flush=True)

        np.save(train_cov_path, train_cov)
        np.save(train_pack_path, train_pack)
        np.save(train_ids_path, train_ids)
        gt_pos = (train_cov >= 30).any(axis=(1, 2)).sum()
        print(f"Train precomputed in {time.time() - t2:.1f}s. Non-empty GT after crop: {gt_pos}/{len(train_imgs)} ({gt_pos/len(train_imgs)*100:.2f}%)")
    else:
        print("Train cache already exists, skipping.")


if __name__ == "__main__":
    main()
