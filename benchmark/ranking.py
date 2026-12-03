"""Pareto membership and normalized ranking within comparable benchmark groups."""

from typing import Any

OBJECTIVES = ("iou", "precision", "fps", "model_size_bytes")
FRONTIER_REQUIREMENTS = {
    "iou_gt": 0.75,
    "precision_gt": 0.75,
    "fps_gte": 100,
    "model_size_bytes_lt": 1_000_000,
}


def frontier_failures(entry: dict[str, Any]) -> list[str]:
    """Explain failed frontier gates without rejecting or hiding a submission."""
    checks = [
        (
            entry["iou"] > FRONTIER_REQUIREMENTS["iou_gt"],
            f"IoU must be > {FRONTIER_REQUIREMENTS['iou_gt']:.2f}",
        ),
        (
            entry["precision"] > FRONTIER_REQUIREMENTS["precision_gt"],
            f"Precision must be > {FRONTIER_REQUIREMENTS['precision_gt']:.2f}",
        ),
        (
            entry["fps"] >= FRONTIER_REQUIREMENTS["fps_gte"],
            f"Pi FPS must be >= {FRONTIER_REQUIREMENTS['fps_gte']}",
        ),
        (
            entry["model_size_bytes"] < FRONTIER_REQUIREMENTS["model_size_bytes_lt"],
            f"Model size must be < {FRONTIER_REQUIREMENTS['model_size_bytes_lt']:,} bytes",
        ),
    ]
    return [reason for passed, reason in checks if not passed]


def dominates(candidate: dict[str, Any], entry: dict[str, Any]) -> bool:
    """Require no worse objectives and at least one strictly better objective."""
    no_worse = (
        candidate["iou"] >= entry["iou"],
        candidate["precision"] >= entry["precision"],
        candidate["fps"] >= entry["fps"],
        candidate["model_size_bytes"] <= entry["model_size_bytes"],
    )
    strictly_better = any(candidate[key] != entry[key] for key in OBJECTIVES)
    return all(no_worse) and strictly_better


def rank_group(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Qualify frontier candidates and rank a nonempty comparison group in place.

    Only qualified, nondominated entries are frontier/Pareto entries.
    All other entries stay visible and receive remaining_rank.
    The secondary score uses current group extrema, not cross-group statistics.
    """
    max_fps = max(entry["fps"] for entry in entries)
    min_size = min(entry["model_size_bytes"] for entry in entries)
    for entry in entries:
        entry["frontier_failures"] = frontier_failures(entry)
        entry["frontier_eligible"] = not entry["frontier_failures"]
    candidates = [entry for entry in entries if entry["frontier_eligible"]]
    for entry in entries:
        entry["pareto"] = entry["frontier_eligible"] and not any(
            dominates(other, entry) for other in candidates
        )
        accuracy_score = entry["iou"] * entry["precision"]
        speed_size_score = entry["fps"] / max_fps * min_size / entry["model_size_bytes"]
        entry["score"] = accuracy_score + speed_size_score

    entries.sort(
        key=lambda entry: (not entry["pareto"], -entry["score"], entry["submission_id"])
    )
    remaining_rank = 0
    for entry in entries:
        if not entry["pareto"]:
            remaining_rank += 1
        entry["remaining_rank"] = None if entry["pareto"] else remaining_rank
    return entries
