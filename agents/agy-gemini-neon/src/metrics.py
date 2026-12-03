"""Exact evaluation metrics matching the benchmark scoring policy."""

import numpy as np


def compute_metrics(preds: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    """Compute mean per-image IoU, Precision, and FDR.

    Args:
        preds: Binary array of shape (N, H, W) or (N, H, W, 1), values in {0, 1}.
        targets: Binary array of same shape (or broadcastable), values in {0, 1}.

    Returns:
        Dictionary with iou, precision, fdr, pos_iou, neg_acc, n_images, n_pos, n_neg.
    """
    p = (preds.reshape(preds.shape[0], -1) > 0)
    t = (targets.reshape(targets.shape[0], -1) > 0)
    assert p.shape == t.shape, f"Shape mismatch: {p.shape} vs {t.shape}"

    tp = np.sum(p & t, axis=1).astype(np.float64)
    fp = np.sum(p & (~t), axis=1).astype(np.float64)
    fn = np.sum((~p) & t, axis=1).astype(np.float64)

    pred_empty = (tp + fp) == 0
    gt_empty = (tp + fn) == 0

    iou = np.zeros(len(p), dtype=np.float64)
    prec = np.zeros(len(p), dtype=np.float64)
    fdr = np.zeros(len(p), dtype=np.float64)

    # Normal: nonempty pred & nonempty GT (or general tp+fp+fn > 0 and tp+fp > 0)
    normal = (~pred_empty) & (~gt_empty)
    iou[normal] = tp[normal] / (tp[normal] + fp[normal] + fn[normal])
    prec[normal] = tp[normal] / (tp[normal] + fp[normal])
    fdr[normal] = fp[normal] / (tp[normal] + fp[normal])

    # Empty pred & empty GT: IoU=1.0, Precision=1.0, FDR=0.0
    both_empty = pred_empty & gt_empty
    iou[both_empty] = 1.0
    prec[both_empty] = 1.0
    fdr[both_empty] = 0.0

    # Empty pred & nonempty GT: IoU=0.0, Precision=1.0, FDR=0.0
    empty_pred_pos_gt = pred_empty & (~gt_empty)
    iou[empty_pred_pos_gt] = 0.0
    prec[empty_pred_pos_gt] = 1.0
    fdr[empty_pred_pos_gt] = 0.0

    # Nonempty pred & empty GT: IoU=0.0, Precision=0.0, FDR=1.0
    pos_pred_empty_gt = (~pred_empty) & gt_empty
    iou[pos_pred_empty_gt] = 0.0
    prec[pos_pred_empty_gt] = 0.0
    fdr[pos_pred_empty_gt] = 1.0

    pos_mask = ~gt_empty
    neg_mask = gt_empty

    return {
        "iou": float(np.mean(iou)),
        "precision": float(np.mean(prec)),
        "fdr": float(np.mean(fdr)),
        "pos_iou": float(np.mean(iou[pos_mask])) if np.any(pos_mask) else 0.0,
        "pos_precision": float(np.mean(prec[pos_mask])) if np.any(pos_mask) else 0.0,
        "neg_exact_acc": float(np.mean(iou[neg_mask])) if np.any(neg_mask) else 0.0,
        "n_images": int(len(p)),
        "n_pos": int(np.sum(pos_mask)),
        "n_neg": int(np.sum(neg_mask)),
    }
