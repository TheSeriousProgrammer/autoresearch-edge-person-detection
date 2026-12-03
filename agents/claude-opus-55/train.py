import argparse, json, math, time, copy, os, numpy as np, torch, torch.nn.functional as F
from common import Loader, load_split, unpack, targets, metrics, augment
from models import SegNet, TeacherNet

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--arch", default="{}")
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--dice", type=float, default=0.5)
ap.add_argument("--pres_w", type=float, default=0.2)
ap.add_argument("--teacher", default="")
ap.add_argument("--kd", type=float, default=0.0)
ap.add_argument("--eval_every", type=int, default=5)
ap.add_argument("--init", default="")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--lovasz", type=float, default=0.0)
ap.add_argument("--model", default="seg")
ap.add_argument("--qat", action="store_true")
ap.add_argument("--warm", type=int, default=1000)
a = ap.parse_args()
torch.manual_seed(a.seed)
dev = "cuda"
sp = load_split()
if a.limit:
    sp["train_idx"] = [i for i in sp["train_idx"] if i < a.limit]; sp["dev_idx"] = [i for i in sp["dev_idx"] if i < a.limit]
MODELS = {'seg': SegNet, 'teacher': TeacherNet}
net = MODELS[a.model](**json.loads(a.arch)).to(dev).to(memory_format=torch.channels_last)
if a.init: net.load_state_dict(torch.load(a.init, map_location=dev)["model"])
if a.qat:
    from models import fuse_model, attach_qat
    fuse_model(net); attach_qat(net); net = net.to(dev)
ema = copy.deepcopy(net).eval()
print("params", sum(p.numel() for p in net.parameters()), flush=True)
teacher = None
if a.teacher:
    ck = torch.load(a.teacher, map_location=dev)
    teacher = MODELS[ck["args"].get("model", "seg")](**ck["arch"]).to(dev).to(memory_format=torch.channels_last).eval()
    teacher.load_state_dict(ck["model"])
tl = Loader(sp["train_idx"], a.bs, True, a.seed)
dl = Loader(sp["dev_idx"], 250, False, drop_last=False)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
steps = a.epochs * len(tl); warm = a.warm
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(i, steps) / steps)))
scaler = torch.amp.GradScaler()
os.makedirs("checkpoints", exist_ok=True); os.makedirs("runs", exist_ok=True)


@torch.no_grad()
def evaluate(model):
    model.eval()
    L, P, G = [], [], []
    for x, mb in dl:
        x = x.to(dev).permute(0, 3, 1, 2).float().contiguous(memory_format=torch.channels_last)
        t, _ = targets(unpack(mb, dev))
        with torch.autocast("cuda", dtype=torch.float16):
            y, p = model(x)
        L.append(y.float()); P.append(p.float()); G.append(t > 0.5)
    L, P, G = torch.cat(L), torch.cat(P), torch.cat(G)
    best = None; res = {}
    for th in np.arange(-1.5, 1.51, 0.25):
        for pt in [None, -2, -1, -0.5, 0, 0.5, 1]:
            pred = L > th
            if pt is not None: pred = pred & (P[:, :, None, None] > pt)
            iou, prec = metrics(pred, G)
            r = (float(th), pt, iou.mean().item(), prec.mean().item())
            if best is None or r[2] > best[2]: best = r
            if pt is None and abs(th) < 1e-6: res["t0"] = r
    res["best"] = best
    return res


def lovasz_hinge(logits, labels, has):
    """Per-image Lovasz hinge (Berman et al.), averaged over positive images."""
    signs = 2 * labels - 1
    errors = 1 - logits * signs
    errors_sorted, perm = torch.sort(errors, dim=1, descending=True)
    gt_sorted = torch.gather(labels, 1, perm)
    gts = gt_sorted.sum(1, keepdim=True)
    inter = gts - gt_sorted.cumsum(1)
    union = gts + (1 - gt_sorted).cumsum(1)
    jac = 1 - inter / union
    grad = torch.cat([jac[:, :1], jac[:, 1:] - jac[:, :-1]], 1)
    l = (F.relu(errors_sorted) * grad).sum(1)
    return (l * has).sum() / has.sum().clamp(min=1)


step = 0; t0 = time.time()
for ep in range(a.epochs):
    net.train(); tot = 0; n = 0
    for x, mb in tl:
        x = x.to(dev, non_blocking=True)
        m = unpack(mb, dev)
        x, m = augment(x, m)
        x = x.contiguous(memory_format=torch.channels_last)
        t, cov = targets(m)
        has = (t.flatten(1).sum(1) > 0).float()
        with torch.autocast("cuda", dtype=torch.float16):
            y, p = net(x)
            if teacher is not None:
                with torch.no_grad(): ty, tp = teacher(x)
        y = y.float(); p = p.float().squeeze(1)
        loss = F.binary_cross_entropy_with_logits(y, t)
        if a.dice > 0:
            pr = torch.sigmoid(y).flatten(1); tt = t.flatten(1)
            inter = (pr * tt).sum(1); uni = (pr + tt - pr * tt).sum(1)
            jac = 1 - (inter + 1) / (uni + 1)
            loss = loss + a.dice * jac.mean()
        if a.lovasz > 0:
            loss = loss + a.lovasz * lovasz_hinge(y.flatten(1), t.flatten(1), has)
        loss = loss + a.pres_w * F.binary_cross_entropy_with_logits(p, has)
        if teacher is not None and a.kd > 0:
            loss = loss + a.kd * (F.binary_cross_entropy_with_logits(y, torch.sigmoid(ty.float())) +
                                  0.2 * F.binary_cross_entropy_with_logits(p, torch.sigmoid(tp.float().squeeze(1))))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        scaler.step(opt); scaler.update(); sched.step(); step += 1
        with torch.no_grad():
            d = min(0.9995, (1 + step) / (10 + step))
            for pe, pn in zip(ema.parameters(), net.parameters()): pe.lerp_(pn, 1 - d)
            for be, bn in zip(ema.buffers(), net.buffers()):
                be.lerp_(bn, 1 - d) if be.is_floating_point() else be.copy_(bn)
        tot += loss.item(); n += 1
    msg = f"ep {ep} loss {tot / n:.4f} time {time.time() - t0:.0f}s"
    if (ep + 1) % a.eval_every == 0 or ep == a.epochs - 1:
        r = evaluate(ema); msg += f" dev {r}"
    print(msg, flush=True)
    torch.save({"model": ema.state_dict(), "arch": json.loads(a.arch), "args": vars(a), "epoch": ep, "qat": a.qat}, f"checkpoints/{a.name}.pt")
