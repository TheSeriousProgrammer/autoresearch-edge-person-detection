"""Stride4Net: Overlapping 5x5 stride-4 stem (320->80->40->20->10 -> FPN(40) -> 32x32).

Designed specifically to clear the updated IoU > 0.75 AND Pi 4 FPS >= 100 frontier:
- Skips the slow 160x160 stage of Stride2Net (4x fewer early pixels -> Pi 4 L2-cache friendly!).
- Uses overlapping 5x5 stride-4 stem (zero patch-boundary aliasing unlike 5x5 stride-5).
- Stops at 10x10 (6.25x more spatial semantic slots than GridNetV3's 4x4) with 5x5 DWConv + GlobalContext.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models_student import (
    ConvBNAct,
    QConv2d,
    MBConv,
    AdditiveGlobalContext,
    GlobalPresenceGate,
    FakeQuantAct,
    enable_qat_recursive,
)


class Stride4Net(nn.Module):
    """320 -> 80 (5x5 s=4) -> 40 -> 20 -> 10 -> FPN(40) -> bilinear 32x32 -> refine32."""

    def __init__(
        self,
        stem_ch: int = 24,
        channels: tuple[int, int, int] = (48, 96, 160),
        depths: tuple[int, int, int] = (2, 3, 3),
        expand: int = 2,
        dw_kernels: tuple[int, int, int] = (3, 5, 5),
        fpn_ch: int = 44,
        use_presence_gate: bool = True,
    ):
        super().__init__()
        self.cfg = {
            "arch": "Stride4Net",
            "stem_ch": stem_ch,
            "channels": list(channels),
            "depths": list(depths),
            "expand": expand,
            "dw_kernels": list(dw_kernels),
            "fpn_ch": fpn_ch,
            "use_presence_gate": use_presence_gate,
        }
        # 320 -> 80 via overlapping 5x5 stride-4 conv (TF SAME padding: pad_total=1 -> left/top=0, right/bottom=1)
        self.stem_conv = nn.Conv2d(3, stem_ch, kernel_size=5, stride=4, padding=0, bias=False)
        self.stem_bn = nn.BatchNorm2d(stem_ch)
        self.stem_qat = False
        self.stem_fq = FakeQuantAct()

        # 80 -> 40 -> 20 -> 10
        self.stage0 = self._make_stage(stem_ch, channels[0], depths[0], stride=2, expand=expand, dw_k=dw_kernels[0])
        self.stage1 = self._make_stage(channels[0], channels[1], depths[1], stride=2, expand=expand, dw_k=dw_kernels[1])
        self.stage2 = self._make_stage(channels[1], channels[2], depths[2], stride=2, expand=expand, dw_k=dw_kernels[2])

        self.gc = AdditiveGlobalContext(channels[2], reduction=2)

        # Nearest-upsample FPN: 10 -> 20 -> 40
        self.lat2 = ConvBNAct(channels[2], fpn_ch, kernel_size=1, stride=1, padding=0, act=False)
        self.lat1 = ConvBNAct(channels[1], fpn_ch, kernel_size=1, stride=1, padding=0, act=False)
        self.lat0 = ConvBNAct(channels[0], fpn_ch, kernel_size=1, stride=1, padding=0, act=False)

        self.fq_fpn1 = FakeQuantAct()
        self.fq_fpn0 = FakeQuantAct()
        self.fq_res32 = FakeQuantAct()

        # Refine at exact 32x32 grid
        self.ref_dw = ConvBNAct(fpn_ch, fpn_ch, kernel_size=3, stride=1, padding=1, groups=fpn_ch, act=True)
        self.ref_pw = ConvBNAct(fpn_ch, fpn_ch, kernel_size=1, stride=1, padding=0, act=True)
        self.head = QConv2d(fpn_ch, 1, kernel_size=1, act=False)

        self.use_presence_gate = use_presence_gate
        if use_presence_gate:
            self.presence_gate = GlobalPresenceGate(channels[2], mid=max(24, channels[2] // 4))
            self.fq_final = FakeQuantAct()

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, depth: int, stride: int, expand: int, dw_k: int) -> nn.Sequential:
        blocks = [MBConv(in_ch, out_ch, stride=stride, expand=expand, dw_k=dw_k)]
        for _ in range(depth - 1):
            blocks.append(MBConv(out_ch, out_ch, stride=1, expand=expand, dw_k=dw_k))
        return nn.Sequential(*blocks)

    def get_stem_fused_wb(self):
        w = self.stem_conv.weight
        inv_std = torch.rsqrt(self.stem_bn.running_var + self.stem_bn.eps)
        scale = self.stem_bn.weight * inv_std
        return w * scale.view(-1, 1, 1, 1), self.stem_bn.bias - self.stem_bn.running_mean * scale

    def enable_qat(self, enabled: bool = True):
        self.stem_qat = enabled
        enable_qat_recursive(self, enabled)

    def forward(self, x: torch.Tensor):
        # TF SAME padding for H=320, k=5, s=4: out=80, pad_total = (80-1)*4 + 5 - 320 = 1 -> (left=0, right=1, top=0, bottom=1)
        x = F.pad(x, (0, 1, 0, 1))
        if not self.stem_qat:
            x = F.relu6(self.stem_bn(self.stem_conv(x)))
        else:
            from models_student import fake_quant_weight_per_channel
            w_fold, b_fold = self.get_stem_fused_wb()
            x = F.relu6(F.conv2d(x, fake_quant_weight_per_channel(w_fold), b_fold, stride=4, padding=0))
        x = self.stem_fq(x)            # 80x80

        c0 = self.stage0(x)            # 40x40
        c1 = self.stage1(c0)           # 20x20
        c2 = self.gc(self.stage2(c1))  # 10x10

        p2 = self.lat2(c2)
        p1 = self.fq_fpn1(self.lat1(c1) + F.interpolate(p2, scale_factor=2, mode="nearest"))
        p0 = self.fq_fpn0(self.lat0(c0) + F.interpolate(p1, scale_factor=2, mode="nearest"))

        r32 = self.fq_res32(F.interpolate(p0, size=(32, 32), mode="bilinear", align_corners=False))
        feat = self.ref_pw(self.ref_dw(r32))
        logits = self.head(feat)

        if self.use_presence_gate:
            suppress, pres_logit = self.presence_gate(c2)
            logits = self.fq_final(logits - suppress)
            return logits, pres_logit
        return logits, None
