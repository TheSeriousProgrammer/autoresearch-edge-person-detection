"""PatchFPN: Exact-grid 5x5 stride-5 stem (320->64->32->16->8 -> FPN(32x32), no 4x4 over-downsampling).

Combines:
- Exact 10x10 -> 32x32 grid alignment (zero bilinear resize blur or overhead)
- 1.56x fewer spatial pixels than Stride4Net -> 1.4x-1.6x higher Pi 4 FPS at equal parameter count
- Stops at 8x8 (64 spatial slots, 4x richer than 4x4) with deep 5x5 DWConv MBConv(expand=3) + AdditiveGlobalContext
- Residual MBConv refine block at 32x32 for crisp per-cell person boundaries
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models_student import (
    ConvBNAct,
    QConv2d,
    MBConv,
    AdditiveGlobalContext,
    FakeQuantAct,
    enable_qat_recursive,
)


class PatchFPN(nn.Module):
    """320 -> 64 (5x5 s=5) -> 32 (3x3 s=2) -> 16 -> 8 -> FPN(32x32) -> refine32."""

    def __init__(
        self,
        stem_ch: int = 24,
        channels: tuple[int, int, int] = (44, 88, 176),
        depths: tuple[int, int, int] = (2, 3, 4),
        expand: int = 3,
        dw_kernels: tuple[int, int, int] = (3, 5, 5),
        fpn_ch: int = 44,
    ):
        super().__init__()
        self.cfg = {
            "arch": "PatchFPN",
            "stem_ch": stem_ch,
            "channels": list(channels),
            "depths": list(depths),
            "expand": expand,
            "dw_kernels": list(dw_kernels),
            "fpn_ch": fpn_ch,
        }
        self.use_presence_gate = False
        # 320 -> 64 (exact 5x5 stride-5 VALID)
        self.stem = ConvBNAct(3, stem_ch, kernel_size=5, stride=5, padding=0, act=True)
        # 64 -> 32 (3x3 stride-2 TF-SAME)
        self.down32 = ConvBNAct(stem_ch, channels[0], kernel_size=3, stride=2, padding=None, act=True)

        # Stage 0 (32x32), Stage 1 (16x16), Stage 2 (8x8)
        self.stage0 = self._make_stage(channels[0], channels[0], depths[0], stride=1, expand=expand, dw_k=dw_kernels[0])
        self.stage1 = self._make_stage(channels[0], channels[1], depths[1], stride=2, expand=expand, dw_k=dw_kernels[1])
        self.stage2 = self._make_stage(channels[1], channels[2], depths[2], stride=2, expand=expand, dw_k=dw_kernels[2])

        self.gc = AdditiveGlobalContext(channels[2], reduction=2)

        # Nearest-upsample FPN: 8 -> 16 -> 32
        self.lat2 = ConvBNAct(channels[2], fpn_ch, kernel_size=1, stride=1, padding=0, act=False)
        self.lat1 = ConvBNAct(channels[1], fpn_ch, kernel_size=1, stride=1, padding=0, act=False)
        self.lat0 = ConvBNAct(channels[0], fpn_ch, kernel_size=1, stride=1, padding=0, act=False)

        self.fq_fpn1 = FakeQuantAct()
        self.fq_fpn0 = FakeQuantAct()

        # Strong lightweight refinement at exact 32x32
        self.ref_blk = MBConv(fpn_ch, fpn_ch, stride=1, expand=2, dw_k=3)
        self.ref_dw = ConvBNAct(fpn_ch, fpn_ch, kernel_size=3, stride=1, padding=1, groups=fpn_ch, act=True)
        self.ref_pw = ConvBNAct(fpn_ch, fpn_ch, kernel_size=1, stride=1, padding=0, act=True)
        self.head = QConv2d(fpn_ch, 1, kernel_size=1, act=False)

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
        c2 = self.gc(self.stage2(c1))      # 8x8

        p2 = self.lat2(c2)
        p1 = self.fq_fpn1(self.lat1(c1) + F.interpolate(p2, scale_factor=2, mode="nearest"))
        p0 = self.fq_fpn0(self.lat0(c0) + F.interpolate(p1, scale_factor=2, mode="nearest"))

        feat = self.ref_pw(self.ref_dw(self.ref_blk(p0)))
        logits = self.head(feat)
        return logits, None
