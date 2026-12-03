import json, numpy as np, torch, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor

DATA = "/sandbox/work/data"


def load_split(path="/sandbox/work/splits/split_v1.json"):
    return json.load(open(path))


class PRead:
    """Row reader via os.pread (avoids mmap RSS growth)."""

    def __init__(s, path):
        import os
        s.fd = os.open(path, os.O_RDONLY)
        with open(path, "rb") as f:
            ver = np.lib.format.read_magic(f)
            s.shape, _, s.dtype = (np.lib.format.read_array_header_1_0 if ver[0] == 1 else np.lib.format.read_array_header_2_0)(f)
            s.off = f.tell()
        s.row = int(np.prod(s.shape[1:]))

    def __getitem__(s, idx):
        import os
        idx = np.atleast_1d(idx)
        out = np.empty((len(idx),) + tuple(s.shape[1:]), np.uint8)
        flat = out.reshape(len(idx), -1)
        for k, i in enumerate(idx):
            flat[k] = np.frombuffer(os.pread(s.fd, s.row, s.off + int(i) * s.row), np.uint8)
        return out


class Loader:
    """Threaded memmap batch reader. Yields uint8 images (B,320,320,3) and packed masks."""

    def __init__(s, idx, bs, shuffle, seed=0, drop_last=True):
        s.X = PRead(f"{DATA}/images320.npy")
        s.M = PRead(f"{DATA}/masks320_bits.npy")
        s.idx, s.bs, s.shuffle, s.drop = np.asarray(idx), bs, shuffle, drop_last
        s.rng = np.random.default_rng(seed)
        s.pool = ThreadPoolExecutor(6)

    def _read(s, b):
        b = np.sort(b)
        parts = np.array_split(b, 4)
        xs = list(s.pool.map(lambda p: s.X[p], parts))
        return torch.from_numpy(np.concatenate(xs)), torch.from_numpy(s.M[b])

    def __len__(s):
        return len(s.idx) // s.bs if s.drop else -(-len(s.idx) // s.bs)

    def __iter__(s):
        idx = s.rng.permutation(s.idx) if s.shuffle else s.idx
        batches = [idx[i:i + s.bs] for i in range(0, len(idx), s.bs)]
        if s.drop and len(batches[-1]) < s.bs: batches = batches[:-1]
        ex = ThreadPoolExecutor(2)
        futs = [ex.submit(s._read, b) for b in batches[:3]]
        for k in range(len(batches)):
            r = futs[k].result(); futs[k] = None
            if k + 3 < len(batches): futs.append(ex.submit(s._read, batches[k + 3]))
            yield r


_SH = None


def unpack(mb, dev):  # (B,12800) uint8 -> (B,1,320,320) float
    global _SH
    if _SH is None: _SH = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], device=dev, dtype=torch.uint8)
    mb = mb.to(dev, non_blocking=True)
    bits = (mb[:, :, None] >> _SH) & 1
    return bits.reshape(-1, 1, 320, 320).float()


def targets(m320):
    cov = F.avg_pool2d(m320, 10)
    return ((cov > 0) & (cov + 1e-10 >= 0.3)).float(), cov


def metrics(pred, gt):
    """pred, gt: bool tensors (B, ...). Returns per-image iou, precision tensors."""
    p = pred.flatten(1).float(); g = gt.flatten(1).float()
    tp = (p * g).sum(1); fp = (p * (1 - g)).sum(1); fn = ((1 - p) * g).sum(1)
    pe, ge = p.sum(1) == 0, g.sum(1) == 0
    iou = torch.where(pe & ge, 1.0, tp / (tp + fp + fn).clamp(min=1))
    prec = torch.where(pe, 1.0, tp / (tp + fp).clamp(min=1))
    return iou, prec


def augment(x, m, gen=None):
    """x uint8 (B,320,320,3) on gpu -> float NCHW 0..255; m (B,1,320,320). Flip, zoom-in, color jitter."""
    B = x.shape[0]; dev = x.device
    x = x.permute(0, 3, 1, 2).float()
    flip = torch.rand(B, device=dev) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    m = torch.where(flip[:, None, None, None], m.flip(3), m)
    # zoom-in with prob .5
    z = torch.rand(B, device=dev) < 0.5
    s = torch.where(z, 1 / (1 + 0.6 * torch.rand(B, device=dev)), torch.ones(B, device=dev))
    tx = (1 - s) * (2 * torch.rand(B, device=dev) - 1); ty = (1 - s) * (2 * torch.rand(B, device=dev) - 1)
    th = torch.zeros(B, 2, 3, device=dev)
    th[:, 0, 0] = s; th[:, 1, 1] = s; th[:, 0, 2] = tx; th[:, 1, 2] = ty
    if z.any():
        g = F.affine_grid(th, (B, 1, 320, 320), align_corners=False)
        xz = F.grid_sample(x, g, mode="bilinear", align_corners=False)
        mz = F.grid_sample(m, g, mode="nearest", align_corners=False)
        x = torch.where(z[:, None, None, None], xz, x); m = torch.where(z[:, None, None, None], mz, m)
    # color jitter
    br = 1 + 0.4 * (torch.rand(B, 1, 1, 1, device=dev) - 0.5)
    ct = 1 + 0.4 * (torch.rand(B, 1, 1, 1, device=dev) - 0.5)
    sa = 1 + 0.6 * (torch.rand(B, 1, 1, 1, device=dev) - 0.5)
    x = x * br
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * ct + mean
    gray = x.mean(1, keepdim=True)
    x = (x - gray) * sa + gray
    return x.clamp(0, 255), m
