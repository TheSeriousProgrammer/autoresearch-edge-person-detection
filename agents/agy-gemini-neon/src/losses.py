"""Metric-aligned losses for tiny person segmentation + sharp knowledge distillation."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SegDistillLoss(nn.Module):
    """Combines hard BCE, continuous coverage BCE, per-image SoftIoU, NegTopK, and optional KD."""

    def __init__(
        self,
        bce_w: float = 1.0,
        cov_w: float = 0.5,
        iou_w: float = 0.8,
        neg_topk_w: float = 0.6,
        neg_k: int = 8,
        kd_w: float = 0.0,
        kd_temp: float = 1.0,
        presence_w: float = 0.15,
    ):
        super().__init__()
        self.bce_w = bce_w
        self.cov_w = cov_w
        self.iou_w = iou_w
        self.neg_topk_w = neg_topk_w
        self.neg_k = neg_k
        self.kd_w = kd_w
        self.kd_temp = kd_temp
        self.presence_w = presence_w

    def forward(
        self,
        logits: torch.Tensor,
        cov: torch.Tensor,
        teacher_logits: torch.Tensor | None = None,
        presence_logit: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Args:
            logits: (B, 1, 32, 32) float logits
            cov: (B, 1, 32, 32) float coverage in [0, 1]
            teacher_logits: optional (B, 1, 32, 32) float logits
            presence_logit: optional (B, 1) image-level person presence logit
        """
        logits_f = logits.float()
        cov_f = cov.float()
        target = (cov_f >= 0.3 - 1e-6).float()

        # 1. Hard binary BCE
        loss_bce = F.binary_cross_entropy_with_logits(logits_f, target)

        # 2. Continuous coverage BCE (smooth boundary signal near 0.30)
        loss_cov = F.binary_cross_entropy_with_logits(logits_f, cov_f.clamp(0.0, 1.0))

        # 3. Per-image SoftIoU on positive images
        probs = torch.sigmoid(logits_f)
        b = logits_f.shape[0]
        p_flat = probs.view(b, -1)
        t_flat = target.view(b, -1)
        is_pos = (t_flat.sum(dim=1) > 0)
        is_neg = ~is_pos

        if is_pos.any():
            p_pos = p_flat[is_pos]
            t_pos = t_flat[is_pos]
            inter = (p_pos * t_pos).sum(dim=1)
            union = (p_pos + t_pos - p_pos * t_pos).sum(dim=1)
            loss_iou = (1.0 - (inter + 1e-4) / (union + 1e-4)).mean()
        else:
            loss_iou = logits_f.new_tensor(0.0)

        # 4. NegTopK loss on negative images (suppresses stray FP cells that kill IoU & Prec 1->0)
        if is_neg.any() and self.neg_topk_w > 0:
            neg_logits = logits_f.view(b, -1)[is_neg]
            topk_vals, _ = torch.topk(neg_logits, k=min(self.neg_k, neg_logits.shape[1]), dim=1)
            max_vals = topk_vals[:, 0]
            loss_neg = 0.5 * F.binary_cross_entropy_with_logits(
                topk_vals, torch.zeros_like(topk_vals)
            ) + 0.5 * F.binary_cross_entropy_with_logits(
                max_vals, torch.zeros_like(max_vals)
            )
        else:
            loss_neg = logits_f.new_tensor(0.0)

        total = (
            self.bce_w * loss_bce
            + self.cov_w * loss_cov
            + self.iou_w * loss_iou
            + self.neg_topk_w * loss_neg
        )

        # 5. Optional sharp KD from teacher
        loss_kd = logits_f.new_tensor(0.0)
        if teacher_logits is not None and self.kd_w > 0:
            t_probs = torch.sigmoid(teacher_logits.float() / self.kd_temp)
            loss_kd = F.binary_cross_entropy_with_logits(
                logits_f / self.kd_temp, t_probs
            ) * (self.kd_temp ** 2)
            total = total + self.kd_w * loss_kd

        # 6. Optional auxiliary image-level presence supervision
        loss_pres = logits_f.new_tensor(0.0)
        if presence_logit is not None and self.presence_w > 0:
            pres_target = is_pos.float().view(-1, 1)
            loss_pres = F.binary_cross_entropy_with_logits(presence_logit.float().view(-1, 1), pres_target)
            total = total + self.presence_w * loss_pres

        stats = {
            "total": float(total.detach()),
            "bce": float(loss_bce.detach()),
            "iou": float(loss_iou.detach()),
            "neg": float(loss_neg.detach()),
            "kd": float(loss_kd.detach()),
        }
        return total, stats
