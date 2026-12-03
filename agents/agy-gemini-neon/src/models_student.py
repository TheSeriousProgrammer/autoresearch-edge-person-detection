"""Compact W8A8-QAT-ready student architectures (GridNetV3 and Stride2NetV4) for tiny person segmentation."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FakeQuantAct(nn.Module):
    """Per-tensor asymmetric 8-bit activation fake-quantizer with EMA min/max observer."""

    def __init__(self, bits: int = 8, momentum: float = 0.05):
        super().__init__()
        self.qmin = -(1 << (bits - 1))
        self.qmax = (1 << (bits - 1)) - 1
        self.momentum = momentum
        self.enabled = False
        self.register_buffer("min_val", torch.tensor(0.0))
        self.register_buffer("max_val", torch.tensor(6.0))
        self.register_buffer("initialized", torch.tensor(0, dtype=torch.int64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        if self.training:
            with torch.no_grad():
                cur_min = x.detach().amin().float()
                cur_max = x.detach().amax().float()
                if self.initialized.item() == 0:
                    self.min_val.copy_(cur_min)
                    self.max_val.copy_(cur_max)
                    self.initialized.fill_(1)
                else:
                    self.min_val.mul_(1.0 - self.momentum).add_(cur_min, alpha=self.momentum)
                    self.max_val.mul_(1.0 - self.momentum).add_(cur_max, alpha=self.momentum)
        lo = torch.minimum(self.min_val, torch.zeros_like(self.min_val))
        hi = torch.maximum(self.max_val, torch.zeros_like(self.max_val))
        scale = ((hi - lo) / float(self.qmax - self.qmin)).clamp(min=1e-6)
        zp = torch.round(-lo / scale).clamp(self.qmin, self.qmax)
        q = torch.round(x.float() / scale + zp).clamp(self.qmin, self.qmax)
        dq = (q - zp) * scale
        return (x.float() + (dq - x.float()).detach()).to(x.dtype)


def fake_quant_weight_per_channel(w: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """Per-output-channel symmetric 8-bit weight fake-quantization (STE)."""
    qmax = (1 << (bits - 1)) - 1  # 127
    wf = w.float()
    max_abs = wf.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-7)
    scale = max_abs / float(qmax)
    q = torch.round(wf / scale).clamp(-qmax, qmax)
    dq = q * scale
    return (wf + (dq - wf).detach()).to(w.dtype)


class ConvBNAct(nn.Module):
    """Conv2d + BatchNorm2d + optional ReLU6 with BN-folded W8A8 QAT support."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
        groups: int = 1,
        act: bool = True,
    ):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.tf_same_stride2 = (stride == 2 and padding is None)
        if self.tf_same_stride2:
            # Match TF padding="SAME" on even H/W so TFLite needs zero PAD ops and is bit-exact!
            # pad_total = kernel_size - 2; top/left = pad_total // 2, bottom/right = pad_total - top/left
            pt = max(0, kernel_size - 2)
            p1 = pt // 2
            p2 = pt - p1
            self._pad_tuple = (p1, p2, p1, p2)  # (left, right, top, bottom)
            conv_pad = 0
        else:
            self._pad_tuple = None
            conv_pad = kernel_size // 2 if padding is None else padding
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=conv_pad, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = act
        self.qat = False
        self.fq_out = FakeQuantAct()

    def get_fused_wb(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return BN-folded (weight, bias) in float32."""
        w = self.conv.weight
        mean = self.bn.running_mean
        var = self.bn.running_var
        gamma = self.bn.weight
        beta = self.bn.bias
        eps = self.bn.eps
        inv_std = torch.rsqrt(var + eps)
        scale = gamma * inv_std
        w_fused = w * scale.view(-1, 1, 1, 1)
        b_fused = beta - mean * scale
        return w_fused, b_fused

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._pad_tuple is not None:
            x = F.pad(x, self._pad_tuple)
        if not self.qat:
            y = self.bn(self.conv(x))
        else:
            # Frozen-BN folded QAT: uses exact running_mean/running_var matching TFLite export (2x faster, zero dead-channel explosion)
            w_fold, b_fold = self.get_fused_wb()
            w_q = fake_quant_weight_per_channel(w_fold)
            y = F.conv2d(
                x, w_q, b_fold,
                stride=self.conv.stride,
                padding=self.conv.padding,
                dilation=self.conv.dilation,
                groups=self.conv.groups,
            )
        if self.act:
            y = F.relu6(y)
        return self.fq_out(y)


class QConv2d(nn.Module):
    """Plain Conv2d with bias + optional ReLU6 + W8A8 QAT."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 1, stride: int = 1, padding: int = 0, act: bool = False):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=True)
        self.act = act
        self.qat = False
        self.fq_out = FakeQuantAct()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = fake_quant_weight_per_channel(self.conv.weight) if self.qat else self.conv.weight
        y = F.conv2d(x, w, self.conv.bias, stride=self.conv.stride, padding=self.conv.padding)
        if self.act:
            y = F.relu6(y)
        return self.fq_out(y)


class MBConv(nn.Module):
    """Mobile Inverted Bottleneck with ReLU6 and QAT-aware residual Add."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, expand: int = 3, dw_k: int = 3):
        super().__init__()
        self.use_res = (stride == 1 and in_ch == out_ch)
        mid = in_ch * expand
        self.expand = ConvBNAct(in_ch, mid, kernel_size=1, stride=1, padding=0, act=True) if expand > 1 else None
        self.dw = ConvBNAct(mid, mid, kernel_size=dw_k, stride=stride, padding=None, groups=mid, act=True)
        self.project = ConvBNAct(mid, out_ch, kernel_size=1, stride=1, padding=0, act=False)
        self.fq_add = FakeQuantAct()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.expand(x) if self.expand is not None else x
        y = self.dw(y)
        y = self.project(y)
        if self.use_res:
            y = self.fq_add(x + y)
        return y


class AdditiveGlobalContext(nn.Module):
    """100% INT8-friendly global context: Mean -> 1x1 ReLU6 -> 1x1 -> broadcast Add."""

    def __init__(self, ch: int, reduction: int = 2):
        super().__init__()
        mid = max(16, ch // reduction)
        self.fc1 = QConv2d(ch, mid, kernel_size=1, act=True)
        self.fc2 = QConv2d(mid, ch, kernel_size=1, act=False)
        self.fq_pool = FakeQuantAct()
        self.fq_add = FakeQuantAct()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.fq_pool(x.mean(dim=(2, 3), keepdim=True))
        g = self.fc2(self.fc1(g))
        return self.fq_add(x + g)


class GlobalPresenceGate(nn.Module):
    """Negative-image suppressor: predicts s = ReLU6(z) >= 0 (no-person score) and subtracts from logits.

    When a person IS present (z <= 0), s = 0 (no effect).
    When NO person is present (z > 0), s in (0, 6] shifts all 1,024 logits negative to kill stray FPs.
    """

    def __init__(self, ch: int, mid: int = 24):
        super().__init__()
        self.fc1 = QConv2d(ch, mid, kernel_size=1, act=True)
        self.fc2 = QConv2d(mid, 1, kernel_size=1, act=False)  # raw z
        self.fq_pool = FakeQuantAct()
        self.fq_gate = FakeQuantAct()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.fq_pool(x.mean(dim=(2, 3), keepdim=True))
        z = self.fc2(self.fc1(g))  # positive z means "NO person"
        suppress = self.fq_gate(F.relu6(z))
        # Return (suppress (B,1,1,1), presence_logit = -z (B,1))
        return suppress, (-z).view(x.shape[0], 1)


def enable_qat_recursive(module: nn.Module, enabled: bool = True):
    for m in module.modules():
        if isinstance(m, (ConvBNAct, QConv2d)):
            m.qat = enabled
        if isinstance(m, FakeQuantAct):
            m.enabled = enabled


class GridNetV3(nn.Module):
    """Ultra-fast Stride-5 stem segmenter: 320 -> 64 -> 32 -> 16 -> 8 -> 4 -> FPN(32x32).

    Every output cell aligns with an exact 10x10 input patch (5x5 sub-patch at 64x64).
    """

    def __init__(
        self,
        stem_ch: int = 16,
        channels: tuple[int, int, int, int] = (24, 40, 64, 96),
        depths: tuple[int, int, int, int] = (1, 2, 2, 2),
        expand: int = 2,
        dw_kernels: tuple[int, int, int, int] = (3, 5, 5, 5),
        fpn_ch: int = 32,
        use_presence_gate: bool = True,
    ):
        super().__init__()
        self.cfg = {
            "arch": "GridNetV3",
            "stem_ch": stem_ch,
            "channels": list(channels),
            "depths": list(depths),
            "expand": expand,
            "dw_kernels": list(dw_kernels),
            "fpn_ch": fpn_ch,
            "use_presence_gate": use_presence_gate,
        }
        # 320 -> 64 (exact 5x5 stride-5, VALID padding)
        self.stem = ConvBNAct(3, stem_ch, kernel_size=5, stride=5, padding=0, act=True)
        # 64 -> 32
        self.down32 = ConvBNAct(stem_ch, channels[0], kernel_size=3, stride=2, padding=None, act=True)

        # Stage 0 (32x32), Stage 1 (16x16), Stage 2 (8x8), Stage 3 (4x4)
        self.stage0 = self._make_stage(channels[0], channels[0], depths[0], stride=1, expand=expand, dw_k=dw_kernels[0])
        self.stage1 = self._make_stage(channels[0], channels[1], depths[1], stride=2, expand=expand, dw_k=dw_kernels[1])
        self.stage2 = self._make_stage(channels[1], channels[2], depths[2], stride=2, expand=expand, dw_k=dw_kernels[2])
        self.stage3 = self._make_stage(channels[2], channels[3], depths[3], stride=2, expand=expand, dw_k=dw_kernels[3])

        self.gc = AdditiveGlobalContext(channels[3], reduction=2)

        # Nearest-upsample FPN: 4 -> 8 -> 16 -> 32
        self.lat3 = ConvBNAct(channels[3], fpn_ch, kernel_size=1, stride=1, padding=0, act=False)
        self.lat2 = ConvBNAct(channels[2], fpn_ch, kernel_size=1, stride=1, padding=0, act=False)
        self.lat1 = ConvBNAct(channels[1], fpn_ch, kernel_size=1, stride=1, padding=0, act=False)
        self.lat0 = ConvBNAct(channels[0], fpn_ch, kernel_size=1, stride=1, padding=0, act=False)

        self.fq_fpn2 = FakeQuantAct()
        self.fq_fpn1 = FakeQuantAct()
        self.fq_fpn0 = FakeQuantAct()

        # Refine at 32x32
        self.ref_dw = ConvBNAct(fpn_ch, fpn_ch, kernel_size=3, stride=1, padding=1, groups=fpn_ch, act=True)
        self.ref_pw = ConvBNAct(fpn_ch, fpn_ch, kernel_size=1, stride=1, padding=0, act=True)
        self.head = QConv2d(fpn_ch, 1, kernel_size=1, act=False)

        self.use_presence_gate = use_presence_gate
        if use_presence_gate:
            self.presence_gate = GlobalPresenceGate(channels[3], mid=max(16, channels[3] // 4))
            self.fq_final = FakeQuantAct()

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, depth: int, stride: int, expand: int, dw_k: int) -> nn.Sequential:
        blocks = [MBConv(in_ch, out_ch, stride=stride, expand=expand, dw_k=dw_k)]
        for _ in range(depth - 1):
            blocks.append(MBConv(out_ch, out_ch, stride=1, expand=expand, dw_k=dw_k))
        return nn.Sequential(*blocks)

    def enable_qat(self, enabled: bool = True):
        enable_qat_recursive(self, enabled)

    def forward(self, x: torch.Tensor):
        x = self.stem(x)                   # 64x64
        c0 = self.stage0(self.down32(x))   # 32x32
        c1 = self.stage1(c0)               # 16x16
        c2 = self.stage2(c1)               # 8x8
        c3 = self.gc(self.stage3(c2))      # 4x4

        p3 = self.lat3(c3)
        p2 = self.fq_fpn2(self.lat2(c2) + F.interpolate(p3, scale_factor=2, mode="nearest"))
        p1 = self.fq_fpn1(self.lat1(c1) + F.interpolate(p2, scale_factor=2, mode="nearest"))
        p0 = self.fq_fpn0(self.lat0(c0) + F.interpolate(p1, scale_factor=2, mode="nearest"))

        feat = self.ref_pw(self.ref_dw(p0))
        logits = self.head(feat)

        if self.use_presence_gate:
            suppress, pres_logit = self.presence_gate(c3)
            logits = self.fq_final(logits - suppress)
            return logits, pres_logit
        return logits, None


class Stride2NetV4(nn.Module):
    """High-accuracy Stride-2 MBConv segmenter: 320 -> 160 -> 80 -> 40 -> 20 -> 10 -> FPN(40) -> 32x32."""

    def __init__(
        self,
        stem_ch: int = 20,
        channels: tuple[int, int, int, int] = (32, 64, 112, 160),
        depths: tuple[int, int, int, int] = (2, 2, 4, 3),
        expand: int = 3,
        dw_kernels: tuple[int, int, int, int] = (3, 3, 5, 5),
        fpn_ch: int = 64,
        use_presence_gate: bool = True,
    ):
        super().__init__()
        self.cfg = {
            "arch": "Stride2NetV4",
            "stem_ch": stem_ch,
            "channels": list(channels),
            "depths": list(depths),
            "expand": expand,
            "dw_kernels": list(dw_kernels),
            "fpn_ch": fpn_ch,
            "use_presence_gate": use_presence_gate,
        }
        # 320 -> 160
        self.stem = ConvBNAct(3, stem_ch, kernel_size=3, stride=2, padding=None, act=True)
        # 160 -> 80 -> 40 -> 20 -> 10
        self.stage0 = self._make_stage(stem_ch, channels[0], depths[0], stride=2, expand=expand, dw_k=dw_kernels[0])
        self.stage1 = self._make_stage(channels[0], channels[1], depths[1], stride=2, expand=expand, dw_k=dw_kernels[1])
        self.stage2 = self._make_stage(channels[1], channels[2], depths[2], stride=2, expand=expand, dw_k=dw_kernels[2])
        self.stage3 = self._make_stage(channels[2], channels[3], depths[3], stride=2, expand=expand, dw_k=dw_kernels[3])

        self.gc = AdditiveGlobalContext(channels[3], reduction=2)

        # Nearest-upsample FPN: 10 -> 20 -> 40
        self.lat3 = ConvBNAct(channels[3], fpn_ch, kernel_size=1, stride=1, padding=0, act=False)
        self.lat2 = ConvBNAct(channels[2], fpn_ch, kernel_size=1, stride=1, padding=0, act=False)
        self.lat1 = ConvBNAct(channels[1], fpn_ch, kernel_size=1, stride=1, padding=0, act=False)

        self.fq_fpn2 = FakeQuantAct()
        self.fq_fpn1 = FakeQuantAct()
        self.fq_res32 = FakeQuantAct()

        # Refine at 32x32
        self.ref_dw = ConvBNAct(fpn_ch, fpn_ch, kernel_size=3, stride=1, padding=1, groups=fpn_ch, act=True)
        self.ref_pw = ConvBNAct(fpn_ch, fpn_ch, kernel_size=1, stride=1, padding=0, act=True)
        self.head = QConv2d(fpn_ch, 1, kernel_size=1, act=False)

        self.use_presence_gate = use_presence_gate
        if use_presence_gate:
            self.presence_gate = GlobalPresenceGate(channels[3], mid=max(24, channels[3] // 4))
            self.fq_final = FakeQuantAct()

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, depth: int, stride: int, expand: int, dw_k: int) -> nn.Sequential:
        blocks = [MBConv(in_ch, out_ch, stride=stride, expand=expand, dw_k=dw_k)]
        for _ in range(depth - 1):
            blocks.append(MBConv(out_ch, out_ch, stride=1, expand=expand, dw_k=dw_k))
        return nn.Sequential(*blocks)

    def enable_qat(self, enabled: bool = True):
        enable_qat_recursive(self, enabled)

    def forward(self, x: torch.Tensor):
        x = self.stem(x)               # 160x160
        c0 = self.stage0(x)            # 80x80
        c1 = self.stage1(c0)           # 40x40
        c2 = self.stage2(c1)           # 20x20
        c3 = self.gc(self.stage3(c2))  # 10x10

        p3 = self.lat3(c3)
        p2 = self.fq_fpn2(self.lat2(c2) + F.interpolate(p3, scale_factor=2, mode="nearest"))
        p1 = self.fq_fpn1(self.lat1(c1) + F.interpolate(p2, scale_factor=2, mode="nearest"))

        r32 = self.fq_res32(F.interpolate(p1, size=(32, 32), mode="bilinear", align_corners=False))
        feat = self.ref_pw(self.ref_dw(r32))
        logits = self.head(feat)

        if self.use_presence_gate:
            suppress, pres_logit = self.presence_gate(c3)
            logits = self.fq_final(logits - suppress)
            return logits, pres_logit
        return logits, None


def build_student(cfg: dict) -> nn.Module:
    arch = cfg["arch"]
    kw = {k: v for k, v in cfg.items() if k != "arch"}
    if arch == "GridNetV3":
        return GridNetV3(**kw)
    if arch == "Stride2NetV4":
        return Stride2NetV4(**kw)
    if arch == "Stride4Net":
        from models_stride4 import Stride4Net
        return Stride4Net(**kw)
    if arch == "PatchFPN":
        from models_patchfpn import PatchFPN
        return PatchFPN(**kw)
    raise ValueError(f"Unknown arch: {arch}")
