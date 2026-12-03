"""High-accuracy ResNet-SE-PPM-FPN Teacher (TensorCore-fast on RTX 6000) trained from scratch."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlockSE(nn.Module):
    """ResNet BasicBlock (two 3x3 convs) with Squeeze-and-Excitation."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        se_ch = max(16, out_ch // 4)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_ch, se_ch, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(se_ch, out_ch, 1),
            nn.Sigmoid(),
        )
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        y = y * self.se(y)
        return self.act(y + self.shortcut(x))


class PPM(nn.Module):
    """Pyramid Pooling Module for multi-scale global context at 10x10."""

    def __init__(self, in_ch: int, out_ch: int, bins=(1, 2, 5)):
        super().__init__()
        mid = in_ch // 4
        self.stages = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(b),
                nn.Conv2d(in_ch, mid, 1, bias=False),
                nn.BatchNorm2d(mid),
                nn.SiLU(inplace=True),
            )
            for b in bins
        ])
        self.fuse = nn.Sequential(
            nn.Conv2d(in_ch + mid * len(bins), out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2], x.shape[3]
        feats = [x]
        for s in self.stages:
            feats.append(F.interpolate(s(x), size=(h, w), mode="bilinear", align_corners=False))
        return self.fuse(torch.cat(feats, dim=1))


class ResNetSEFPNTeacher(nn.Module):
    """Strong 17M-param ResNet-SE-PPM-FPN teacher (320->160->80->40->20->10 -> FPN -> 32x32)."""

    def __init__(
        self,
        dims=(64, 128, 256, 512),
        depths=(2, 3, 4, 2),
        fpn_dim: int = 160,
    ):
        super().__init__()
        # Fast stem: 320 -> 160 -> 80
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, dims[0], kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(dims[0]),
            nn.SiLU(inplace=True),
        )
        self.stage0 = self._make_stage(dims[0], dims[0], depths[0], stride=1)  # 80x80
        self.stage1 = self._make_stage(dims[0], dims[1], depths[1], stride=2)  # 40x40
        self.stage2 = self._make_stage(dims[1], dims[2], depths[2], stride=2)  # 20x20
        self.stage3 = self._make_stage(dims[2], dims[3], depths[3], stride=2)  # 10x10

        self.ppm = PPM(dims[3], fpn_dim, bins=(1, 2, 5))
        self.lat2 = nn.Sequential(nn.Conv2d(dims[2], fpn_dim, 1, bias=False), nn.BatchNorm2d(fpn_dim))
        self.lat1 = nn.Sequential(nn.Conv2d(dims[1], fpn_dim, 1, bias=False), nn.BatchNorm2d(fpn_dim))
        self.smooth2 = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, bias=False), nn.BatchNorm2d(fpn_dim), nn.SiLU(inplace=True)
        )
        self.smooth1 = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, bias=False), nn.BatchNorm2d(fpn_dim), nn.SiLU(inplace=True)
        )

        self.refine32 = nn.Sequential(
            BasicBlockSE(fpn_dim, fpn_dim, stride=1),
            nn.Conv2d(fpn_dim, fpn_dim // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_dim // 2),
            nn.SiLU(inplace=True),
        )
        self.head = nn.Conv2d(fpn_dim // 2, 1, 1)

        self.presence_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(dims[3], 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 1),
        )

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, depth: int, stride: int) -> nn.Sequential:
        blocks = [BasicBlockSE(in_ch, out_ch, stride=stride)]
        for _ in range(depth - 1):
            blocks.append(BasicBlockSE(out_ch, out_ch, stride=1))
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor):
        c0 = self.stage0(self.stem(x))  # 80x80
        c1 = self.stage1(c0)            # 40x40
        c2 = self.stage2(c1)            # 20x20
        c3 = self.stage3(c2)            # 10x10

        p3 = self.ppm(c3)
        p2 = self.smooth2(self.lat2(c2) + F.interpolate(p3, size=(20, 20), mode="bilinear", align_corners=False))
        p1 = self.smooth1(self.lat1(c1) + F.interpolate(p2, size=(40, 40), mode="bilinear", align_corners=False))

        f32 = F.interpolate(p1, size=(32, 32), mode="bilinear", align_corners=False)
        logits = self.head(self.refine32(f32))
        pres = self.presence_head(c3)
        return logits, pres
