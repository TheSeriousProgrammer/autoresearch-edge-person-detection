"""Shared architecture: PyTorch (training) + Keras mirror (export). TF-'same' padding emulated in torch."""
import torch, torch.nn as nn, torch.nn.functional as F


def tf_same_pad(x, k, s):
    h = x.shape[-1]
    out = -(-h // s)
    pad = max((out - 1) * s + k - h, 0)
    a = pad // 2
    return F.pad(x, (a, pad - a, a, pad - a)) if pad else x


class CBR(nn.Module):
    def __init__(s, cin, cout, k=1, st=1, g=1, act=True):
        super().__init__()
        s.k, s.st, s.act = k, st, act
        s.conv = nn.Conv2d(cin, cout, k, st, 0, groups=g, bias=False)
        s.bn = nn.BatchNorm2d(cout)

    def forward(s, x):
        x = s.bn(s.conv(tf_same_pad(x, s.k, s.st)))
        return F.relu(x) if s.act else x


class IR(nn.Module):  # inverted residual
    def __init__(s, cin, cout, st, e):
        super().__init__()
        h = cin * e
        s.res = st == 1 and cin == cout
        s.pw = CBR(cin, h) if e != 1 else None
        s.dw = CBR(h, h, 3, st, g=h)
        s.pl = CBR(h, cout, act=False)

    def forward(s, x):
        y = s.pw(x) if s.pw is not None else x
        y = s.pl(s.dw(y))
        return x + y if s.res else y


class SegNet(nn.Module):
    """cfg: stem (patch k=s=5 -> 64x64), stages list of (c, n, e) at strides 64->32->16->8->4 grid."""

    def __init__(s, stem=24, c64=32, stages=((48, 2, 2), (64, 3, 3), (96, 3, 4), (128, 2, 4)), dec=32, n64=1, e64=2):
        super().__init__()
        s.stem = CBR(3, stem, 5, 5)
        s.b64 = IR(stem, c64, 1, 1)
        s.b64x = nn.ModuleList([IR(c64, c64, 1, e64) for _ in range(n64 - 1)])
        s.stages = nn.ModuleList()
        cin = c64
        for st in stages:
            c, n, e = st[:3]
            ef = st[3] if len(st) > 3 else (e if cin != c64 else 2)
            blocks = [IR(cin, c, 2, ef)] + [IR(c, c, 1, e) for _ in range(n - 1)]
            s.stages.append(nn.Sequential(*blocks)); cin = c
        s.lat = nn.ModuleList([CBR(st[0], dec, act=False) for st in stages])
        s.ref = nn.ModuleList([CBR(dec, dec, 3, 1, g=dec) for _ in stages[:-1]])
        s.head_pw = CBR(dec, dec)
        s.head = nn.Conv2d(dec, 1, 1)
        s.pres = nn.Conv2d(stages[-1][0], 1, 1)

    def forward(s, x):  # x: float in [0,255], NCHW
        x = (x - 127.5) / 127.5
        x = s.b64(s.stem(x))
        for m in s.b64x:
            x = m(x)
        feats = []
        for st in s.stages:
            x = st(x); feats.append(x)
        p = s.lat[-1](feats[-1])
        for i in range(len(feats) - 2, -1, -1):
            p = F.interpolate(p, scale_factor=2, mode="nearest") + s.lat[i](feats[i])
            p = s.ref[i](p)
        y = s.head(s.head_pw(p))
        pres = s.pres(feats[-1].mean((2, 3), keepdim=True)).flatten(1)
        return y, pres


# ---------------- Keras mirror ----------------
def fold(cbr):
    if isinstance(cbr.bn, nn.Identity):
        return cbr.conv.weight.detach().float().cpu().numpy(), cbr.conv.bias.detach().float().cpu().numpy()
    w = cbr.conv.weight.detach().double()
    bn = cbr.bn
    with torch.no_grad():
        return _fold(w, bn)


def _fold(w, bn):
    sc = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
    return (w * sc[:, None, None, None]).float().cpu().numpy(), (bn.bias.double() - bn.running_mean.double() * sc).float().cpu().numpy()


def k_cbr(L, x, cbr, w=None, b=None):
    if w is None:
        w, b = fold(cbr)
    cout, cin_g, k, _ = w.shape
    g = cbr.conv.groups
    if g == 1:
        layer = L.Conv2D(cout, k, cbr.st, padding="same" if k > 1 else "valid", activation="relu" if cbr.act else None)
        x = layer(x); layer.set_weights([w.transpose(2, 3, 1, 0), b])
    else:
        layer = L.DepthwiseConv2D(k, cbr.st, padding="same", activation="relu" if cbr.act else None)
        x = layer(x); layer.set_weights([w.transpose(2, 3, 0, 1), b])
    return x


def k_ir(L, x, m):
    y = k_cbr(L, x, m.pw) if m.pw is not None else x
    y = k_cbr(L, k_cbr(L, y, m.dw), m.pl)
    return L.Add()([x, y]) if m.res else y


def to_keras(net, thr=0.0, pres_thr=None, size=320):
    import tensorflow as tf
    L = tf.keras.layers
    net = net.eval().cpu()
    inp = L.Input((size, size, 3), batch_size=1)
    # fold (x-127.5)/127.5 into stem conv
    w, b = fold(net.stem)
    b = b - w.sum((1, 2, 3)) * 1.0
    w = w / 127.5
    x = k_cbr(L, inp, net.stem, w, b)
    x = k_ir(L, x, net.b64)
    for m in net.b64x:
        x = k_ir(L, x, m)
    feats = []
    for st in net.stages:
        for m in st:
            x = k_ir(L, x, m)
        feats.append(x)
    p = k_cbr(L, feats[-1], net.lat[-1])
    for i in range(len(feats) - 2, -1, -1):
        p = L.Add()([L.Resizing(p.shape[1] * 2, p.shape[2] * 2, interpolation="nearest")(p), k_cbr(L, feats[i], net.lat[i])])
        p = k_cbr(L, p, net.ref[i])
    p = k_cbr(L, p, net.head_pw)
    hl = L.Conv2D(1, 1); y = hl(p)
    hl.set_weights([net.head.weight.detach().numpy().transpose(2, 3, 1, 0), net.head.bias.detach().numpy()])
    logits = y
    pl = L.Conv2D(1, 1)
    pres = pl(L.GlobalAveragePooling2D(keepdims=True)(feats[-1]))
    pl.set_weights([net.pres.weight.detach().numpy().transpose(2, 3, 1, 0), net.pres.bias.detach().numpy()])
    return tf.keras.Model(inp, [logits, pres])


class TeacherNet(nn.Module):
    """Higher-resolution teacher (training only, never exported): 3x3/s2 stem, MobileNetV2-like encoder
    to stride 64, FPN decoder at stride 8 (40x40) bilinearly resampled to 32x32."""

    def __init__(s, w=1.0, dec=96):
        super().__init__()
        c = lambda x: int(round(x * w / 8) * 8)
        s.stem = CBR(3, c(32), 3, 2)
        cfg = [(c(16), 1, 1, 1), (c(24), 2, 2, 6), (c(40), 3, 2, 6), (c(80), 4, 2, 6), (c(112), 3, 1, 6), (c(192), 4, 2, 6), (c(320), 2, 2, 6)]
        layers, cin, s.taps = [], c(32), []
        for i, (co, n, st, e) in enumerate(cfg):
            for j in range(n):
                layers.append(IR(cin, co, st if j == 0 else 1, e)); cin = co
            if i in (2, 4, 5, 6): s.taps.append(len(layers) - 1)
        s.layers = nn.ModuleList(layers)
        tc = [c(40), c(112), c(192), c(320)]
        s.lat = nn.ModuleList([CBR(t, dec, act=False) for t in tc])
        s.ref = nn.ModuleList([nn.Sequential(CBR(dec, dec, 3, 1, g=dec), CBR(dec, dec)) for _ in tc[:-1]])
        s.head = nn.Sequential(CBR(dec, dec, 3, 1), nn.Conv2d(dec, 1, 1))
        s.pres = nn.Sequential(nn.Linear(tc[-1], 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(s, x):
        x = s.stem((x - 127.5) / 127.5)
        feats = []
        for i, l in enumerate(s.layers):
            x = l(x)
            if i in s.taps: feats.append(x)
        p = s.lat[-1](feats[-1])
        for i in range(len(feats) - 2, -1, -1):
            p = F.interpolate(p, size=feats[i].shape[-2:], mode="nearest") + s.lat[i](feats[i])
            p = s.ref[i](p)
        y = F.interpolate(s.head(p), size=(32, 32), mode="bilinear", align_corners=False, antialias=True)
        return y, s.pres(feats[-1].mean((2, 3)))


# ---------------- QAT helpers ----------------
import torch.nn.utils.parametrize as P


def fuse_model(net):
    """Fold every CBR's BN into its conv (adds bias); BN -> Identity. Done in place."""
    for m in net.modules():
        if isinstance(m, CBR) and isinstance(m.bn, nn.BatchNorm2d):
            w, b = fold(m)
            c = m.conv
            nc = nn.Conv2d(c.in_channels, c.out_channels, c.kernel_size, c.stride, 0, groups=c.groups, bias=True)
            with torch.no_grad():
                nc.weight.copy_(torch.from_numpy(w)); nc.bias.copy_(torch.from_numpy(b))
            m.conv = nc.to(c.weight.device); m.bn = nn.Identity()
    net.fused = True
    return net


class WFQ(nn.Module):  # per-output-channel symmetric int8 weight fake-quant
    def forward(s, w):
        sc = (w.detach().abs().amax((1, 2, 3)) / 127).clamp(min=1e-8)
        return torch.fake_quantize_per_channel_affine(w, sc, torch.zeros_like(sc, dtype=torch.int32), 0, -127, 127)


class AFQ(nn.Module):  # per-tensor asymmetric uint8-range activation fake-quant with EMA min/max
    def __init__(s, mom=0.01):
        super().__init__()
        s.mom = mom
        s.register_buffer("lo", torch.tensor(0.0)); s.register_buffer("hi", torch.tensor(0.0)); s.register_buffer("init", torch.tensor(0.0))

    def forward(s, x):
        if s.training:
            lo, hi = x.detach().min().float().clamp(max=0), x.detach().max().float().clamp(min=0)
            if s.init.item() == 0:
                s.lo.copy_(lo); s.hi.copy_(hi); s.init.fill_(1)
            else:
                s.lo.lerp_(lo, s.mom); s.hi.lerp_(hi, s.mom)
        sc = float(((s.hi - s.lo) / 255).clamp(min=1e-8))
        zp = int(torch.round(-s.lo / sc).clamp(0, 255))
        return torch.fake_quantize_per_tensor_affine(x, sc, zp, 0, 255)


def attach_qat(net):
    for m in list(net.modules()):
        if isinstance(m, nn.Conv2d) and not P.is_parametrized(m, "weight"):
            P.register_parametrization(m, "weight", WFQ())
    def out_hook(mod, inp, out):
        return mod.afq(out)
    def in_hook(mod, inp):
        return (mod.afq_in(inp[0]),) + tuple(inp[1:])
    targets_out = [m for m in net.modules() if isinstance(m, (CBR, IR))] + [net.head]
    for m in targets_out:
        m.afq = AFQ(); m.register_forward_hook(out_hook)
    for m in list(net.ref) + [net.pres]:  # inputs are FPN add outputs / pooled mean
        m.afq_in = AFQ(); m.register_forward_pre_hook(in_hook)
    return net


def strip_qat(net):
    for m in net.modules():
        if isinstance(m, nn.Conv2d) and P.is_parametrized(m, "weight"):
            P.remove_parametrizations(m, "weight", leave_parametrized=False)
    return net
