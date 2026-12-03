"""Cache COCO train2017 into evaluator-exact 320x320 uint8 inputs + 320x320 nearest masks (packed bits).
Also writes reproducible train/dev split (seed 42, 5000 dev images, natural pos/neg ratio)."""
import json, os, sys, numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools import mask as mu

S = 320
ROOT = "/datasets/train/train2017"
OUT = "/sandbox/work/data"
coco = None

def init():
    global coco
    coco = COCO("/datasets/train/annotations/instances_train2017.json")

def proc(args):
    i, img_id = args
    info = coco.imgs[img_id]
    im = Image.open(os.path.join(ROOT, info["file_name"])).convert("RGB")
    W, H = im.size
    side = min(W, H); left = (W - side) // 2; top = (H - side) // 2
    x = np.asarray(im.crop((left, top, left + side, top + side)).resize((S, S), Image.Resampling.BILINEAR), np.uint8)
    m = np.zeros((H, W), np.uint8)
    for a in coco.loadAnns(coco.getAnnIds(imgIds=img_id, catIds=[1], iscrowd=None)):
        seg = a["segmentation"]
        if isinstance(seg, list):
            rle = mu.merge(mu.frPyObjects(seg, H, W))
        elif isinstance(seg["counts"], list):
            rle = mu.frPyObjects(seg, H, W)
        else:
            rle = seg
        m |= mu.decode(rle).astype(np.uint8)
    mc = m[top:top + side, left:left + side]
    idx = np.minimum(side - 1, ((np.arange(S) + 0.5) * side / S).astype(int))
    mi = mc[np.ix_(idx, idx)]
    return i, x, np.packbits(mi.reshape(-1))

def shard(w, nw):
    init()
    ids = sorted(coco.getImgIds())
    X = np.load(f"{OUT}/images320.npy", mmap_mode="r+"); M = np.load(f"{OUT}/masks320_bits.npy", mmap_mode="r+")
    for k, i in enumerate(range(w, len(ids), nw)):
        _, x, mb = proc((i, ids[i])); X[i] = x; M[i] = mb
        if k % 5000 == 0: print(w, k, flush=True)
    X.flush(); M.flush()

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "shard":
    shard(int(sys.argv[2]), int(sys.argv[3]))
elif __name__ == "__main__":
    init()
    ids = sorted(coco.getImgIds())
    N = len(ids)
    pos = set(coco.getImgIds(catIds=[1]))
    rng = np.random.default_rng(42)
    perm = rng.permutation(N)
    dev = sorted(perm[:5000].tolist()); tr = sorted(perm[5000:].tolist())
    json.dump({"seed": 42, "image_ids": ids, "dev_idx": dev, "train_idx": tr,
               "n_dev_pos": int(sum(ids[j] in pos for j in dev))}, open("/sandbox/work/splits/split_v1.json", "w"))
    X = np.lib.format.open_memmap(f"{OUT}/images320.npy", "w+", np.uint8, (N, S, S, 3)); del X
    M = np.lib.format.open_memmap(f"{OUT}/masks320_bits.npy", "w+", np.uint8, (N, S * S // 8)); del M
    import subprocess
    ps = [subprocess.Popen([sys.executable, __file__, "shard", str(w), "4"]) for w in range(4)]
    print([p.wait() for p in ps], "done")
