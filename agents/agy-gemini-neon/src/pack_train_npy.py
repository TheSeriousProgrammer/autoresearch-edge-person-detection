"""Pack 113,287 cached 320x320 JPEGs into a single memory-mapped uint8 .npy file for 20x faster epochs."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
from PIL import Image

CACHE_DIR = Path("/sandbox/work/runs/cache")


def main():
    out_path = CACHE_DIR / "train_images_320.npy"
    if out_path.exists():
        print(f"{out_path} already exists ({out_path.stat().st_size / 1e9:.2f} GB)")
        return

    rgb_dir = CACHE_DIR / "train_rgb320"
    image_ids = np.load(CACHE_DIR / "train_image_ids.npy")
    n = len(image_ids)
    t0 = time.time()

    # Pre-create .npy file via open_memmap (no 35 GB RAM allocation needed!)
    mm = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.uint8, shape=(n, 320, 320, 3))

    def load_one(idx):
        iid = int(image_ids[idx])
        with Image.open(rgb_dir / f"{iid:012d}.jpg") as im:
            return idx, np.asarray(im, dtype=np.uint8)

    chunk = 1024
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            results = list(pool.map(load_one, range(start, end)))
            buf = np.stack([r[1] for r in results], axis=0)
            mm[start:end] = buf
            if (start // chunk) % 20 == 0:
                print(f"  packed {end}/{n} ({time.time() - t0:.1f}s)", flush=True)

    mm.flush()
    print(f"Done packing {n} images to {out_path} ({out_path.stat().st_size / 1e9:.2f} GB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
