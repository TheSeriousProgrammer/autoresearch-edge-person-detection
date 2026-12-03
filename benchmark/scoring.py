"""COCO mask preparation and accuracy metrics.

RGB and GT share a centered square crop, but deliberately use different resize
rules: bilinear RGB, nearest-sampled GT, then exact output-cell area coverage.
All person annotations, including crowds, are foreground; every output cell is scored.
"""

from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any, TypedDict

import numpy as np
from PIL import Image
from pycocotools import mask as coco_mask

POLICY = "center-square-bilinear-input-nearest-gt-area-crowd-inclusive-v2"
# Keep this tolerance fixed: changing it can change leaderboard accuracy.
COVERAGE_THRESHOLD_TOLERANCE = 1e-10
METRIC_NAMES = ("iou", "precision", "fdr")
COUNT_NAMES = ("tp", "fp", "fn")


class ImageScores(TypedDict):
    tp: int
    fp: int
    fn: int
    iou: float
    precision: float
    fdr: float


def crop_box(width: int, height: int) -> tuple[int, int, int, int]:
    """Return Pillow-style bounds for the largest centered square."""
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return left, top, left + side, top + side


def prepare_image(image: Image.Image, size: int) -> np.ndarray:
    """Produce contiguous uint8 RGB NHWC input without normalization."""
    cropped = image.convert("RGB").crop(crop_box(*image.size))
    resized = cropped.resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)[None].copy()


@lru_cache(maxsize=128)
def area_weights(source: int, target: int) -> np.ndarray:
    """Return normalized 1-D pixel overlaps, shaped [target, source].

    Applying these weights on both axes integrates coverage exactly, including
    when source and target resolutions are not integer multiples.
    """
    edges = np.arange(target + 1, dtype=np.float64) * source / target
    pixels = np.arange(source, dtype=np.float64)
    weights = np.maximum(
        0,
        np.minimum(edges[1:, None], pixels + 1) - np.maximum(edges[:-1, None], pixels),
    )
    return weights / (source / target)


def nearest(mask: np.ndarray, size: int) -> np.ndarray:
    """Resize a square mask by sampling at destination pixel centers."""
    source_indices = np.minimum(
        mask.shape[0] - 1, ((np.arange(size) + 0.5) * mask.shape[0] / size).astype(int)
    )
    return mask[np.ix_(source_indices, source_indices)]


def coverage(mask: np.ndarray, size: int) -> np.ndarray:
    """Return fractional area coverage on a square destination grid."""
    weights = area_weights(mask.shape[0], size)
    return weights @ mask.astype(np.float64) @ weights.T


def decode_annotation(
    annotation: Mapping[str, Any], width: int, height: int
) -> np.ndarray:
    """Decode COCO polygons, uncompressed RLE, or compressed RLE to bool."""
    segmentation = annotation["segmentation"]
    if isinstance(segmentation, list):
        encoded_mask = coco_mask.merge(
            coco_mask.frPyObjects(segmentation, height, width)
        )
    elif isinstance(segmentation["counts"], list):
        encoded_mask = coco_mask.frPyObjects(segmentation, height, width)
    else:
        encoded_mask = segmentation
    decoded = coco_mask.decode(encoded_mask).astype(bool)
    if decoded.shape != (height, width):
        raise ValueError(f"Annotation {annotation['id']} mask size mismatch")
    return decoded


def ground_truth(
    annotations: Sequence[Mapping[str, Any]],
    width: int,
    height: int,
    input_size: int,
    output_size: int,
    threshold: float = 0.3,
) -> np.ndarray:
    """Return the binary person mask on the model's output grid.

    Callers supply person annotations only. COCO's iscrowd flag describes how
    people were annotated, not a separate semantic class. Union all masks before
    cropping, resampling, and applying the coverage threshold.
    """
    person = np.zeros((height, width), dtype=bool)
    for annotation in annotations:
        person |= decode_annotation(annotation, width, height)
    left, top, right, bottom = crop_box(width, height)
    person = person[top:bottom, left:right]
    person_coverage = coverage(nearest(person, input_size), output_size)
    target = (person_coverage > 0) & (
        person_coverage + COVERAGE_THRESHOLD_TOLERANCE >= threshold
    )
    return target


def score(prediction: np.ndarray, target: np.ndarray) -> ImageScores:
    """Score person-vs-background boolean masks across the entire output grid."""
    tp = int(np.count_nonzero(prediction & target))
    fp = int(np.count_nonzero(prediction & ~target))
    fn = int(np.count_nonzero(~prediction & target))
    return from_counts(tp, fp, fn)


def from_counts(tp: int, fp: int, fn: int) -> ImageScores:
    """Compute metrics with explicit empty-mask conventions.

    No predicted positives means precision=1/FDR=0. An empty union means IoU=1.
    Keep precision as 1-FDR so the two reported metrics remain complementary.
    """
    union = tp + fp + fn
    predicted = tp + fp
    fdr = fp / predicted if predicted else 0.0
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        iou=tp / union if union else 1.0,
        precision=1 - fdr,
        fdr=fdr,
    )


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Report image means and pooled counts; accept legacy unscorable rows too."""
    scorable_rows = [row for row in rows if row["scores"] is not None]
    if not scorable_rows:
        return dict(
            images=len(rows),
            scorable=0,
            unscorable=len(rows),
            mean=None,
            global_scores=None,
        )
    mean = {
        key: float(np.mean([row["scores"][key] for row in scorable_rows]))
        for key in METRIC_NAMES
    }
    counts = [sum(row["scores"][key] for row in scorable_rows) for key in COUNT_NAMES]
    return dict(
        images=len(rows),
        scorable=len(scorable_rows),
        unscorable=len(rows) - len(scorable_rows),
        mean=mean,
        global_scores=from_counts(*counts),
    )
