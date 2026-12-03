"""Policy regression tests for the readability refactor."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from pycocotools import mask as coco_mask

from benchmark.cpu_worker import load_validation_data
from benchmark.ranking import dominates, frontier_failures, rank_group
from benchmark.scoring import (
    POLICY,
    coverage,
    decode_annotation,
    ground_truth,
    nearest,
    score,
    summarize,
)
from benchmark.server import comparison_group, completed_result


class MaskPolicyTests(unittest.TestCase):
    def test_noninteger_area_coverage_preserves_full_grid_mean(self):
        mask = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=bool)
        resized = coverage(mask, 2)
        np.testing.assert_allclose(resized, [[5 / 9, 1 / 9], [1 / 9, 5 / 9]])
        self.assertAlmostEqual(float(resized.mean()), float(mask.mean()))

    def test_nearest_uses_pixel_centers(self):
        mask = np.arange(25).reshape(5, 5)
        np.testing.assert_array_equal(nearest(mask, 2), mask[np.ix_([1, 3], [1, 3])])

    def test_compressed_and_uncompressed_rle(self):
        mask = np.array([[0, 1], [0, 1]], dtype=np.uint8)
        compressed = coco_mask.encode(np.asfortranarray(mask))
        uncompressed = {"size": [2, 2], "counts": [2, 2]}
        for segmentation in (compressed, uncompressed):
            decoded = decode_annotation({"id": 1, "segmentation": segmentation}, 2, 2)
            np.testing.assert_array_equal(decoded, mask.astype(bool))

    def test_threshold_inclusive_and_empty_cells_remain_negative(self):
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[:3] = 1
        annotation = {
            "id": 1,
            "segmentation": coco_mask.encode(np.asfortranarray(mask)),
        }
        target = ground_truth([annotation], 10, 10, 10, 1, threshold=0.3)
        self.assertTrue(target.item())
        target = ground_truth([annotation], 10, 10, 10, 1, threshold=0.31)
        self.assertFalse(target.item())
        target = ground_truth([], 10, 10, 10, 1)
        self.assertFalse(target.item())

    def test_crowd_only_image_is_foreground_and_fully_scored(self) -> None:
        mask = np.zeros((4, 4), dtype=np.uint8)
        mask[:, :2] = 1
        annotation = {
            "id": 1,
            "iscrowd": 1,
            "segmentation": coco_mask.encode(np.asfortranarray(mask)),
        }
        target = ground_truth([annotation], 4, 4, 4, 4)
        np.testing.assert_array_equal(target, mask.astype(bool))
        missed = score(np.zeros_like(target), target)
        self.assertEqual(missed["fn"], 8)
        self.assertEqual(missed["iou"], 0)
        self.assertEqual(score(np.ones_like(target), target)["fp"], 8)
        self.assertEqual(score(target, target)["iou"], 1)
        without_flag = ground_truth([dict(annotation, iscrowd=0)], 4, 4, 4, 4)
        np.testing.assert_array_equal(target, without_flag)

    def test_crowd_and_individual_masks_merge_before_thresholding(self) -> None:
        individual = np.zeros((10, 10), dtype=np.uint8)
        individual[:2] = 1
        crowd = np.zeros_like(individual)
        crowd[2:4] = 1
        annotations = [
            {
                "id": index,
                "iscrowd": index,
                "segmentation": coco_mask.encode(np.asfortranarray(mask)),
            }
            for index, mask in enumerate((individual, crowd))
        ]
        self.assertFalse(ground_truth(annotations[:1], 10, 10, 10, 1).item())
        self.assertFalse(ground_truth(annotations[1:], 10, 10, 10, 1).item())
        self.assertTrue(ground_truth(annotations, 10, 10, 10, 1).item())

    def test_overlapping_masks_are_unioned_not_double_counted(self) -> None:
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[:2] = 1
        annotations = [
            {
                "id": flag,
                "iscrowd": flag,
                "segmentation": coco_mask.encode(np.asfortranarray(mask)),
            }
            for flag in (0, 1)
        ]
        self.assertFalse(ground_truth(annotations, 10, 10, 10, 1).item())

    def test_summary_excludes_unscorable_and_keeps_image_weighting(self):
        rows = [
            {
                "scores": {
                    "tp": 1,
                    "fp": 0,
                    "fn": 0,
                    "iou": 1.0,
                    "precision": 1.0,
                    "fdr": 0.0,
                }
            },
            {
                "scores": {
                    "tp": 0,
                    "fp": 9,
                    "fn": 1,
                    "iou": 0.0,
                    "precision": 0.0,
                    "fdr": 1.0,
                }
            },
            {"scores": None},
        ]
        summary = summarize(rows)
        self.assertEqual(summary["scorable"], 2)
        self.assertEqual(summary["unscorable"], 1)
        self.assertEqual(summary["mean"]["iou"], 0.5)
        self.assertAlmostEqual(summary["global_scores"]["iou"], 1 / 11)
        self.assertIsNone(summarize([])["mean"])
        self.assertIsNone(summarize([{"scores": None}])["global_scores"])


class RankingPolicyTests(unittest.TestCase):
    def test_ties_do_not_dominate_and_sort_by_submission_id(self):
        first = dict(
            submission_id="a", iou=0.76, precision=0.8, fps=100, model_size_bytes=100
        )
        second = dict(first, submission_id="b")
        self.assertFalse(dominates(first, second))
        ranked = rank_group([second, first])
        self.assertEqual([entry["submission_id"] for entry in ranked], ["a", "b"])
        self.assertTrue(all(entry["pareto"] for entry in ranked))
        self.assertTrue(all(entry["remaining_rank"] is None for entry in ranked))

    def test_smaller_artifact_alone_can_dominate(self):
        entry = dict(iou=0.5, precision=0.8, fps=10, model_size_bytes=100)
        self.assertTrue(dominates(dict(entry, model_size_bytes=99), entry))
        self.assertFalse(dominates(dict(entry, fps=11, precision=0.7), entry))

    def test_frontier_gate_boundaries(self) -> None:
        qualifying = dict(iou=0.76, precision=0.76, fps=100, model_size_bytes=999_999)
        self.assertEqual(frontier_failures(qualifying), [])
        for change in (
            {"iou": 0.75},
            {"precision": 0.75},
            {"fps": 99.999},
            {"model_size_bytes": 1_000_000},
        ):
            with self.subTest(change=change):
                self.assertEqual(len(frontier_failures(dict(qualifying, **change))), 1)

    def test_no_qualifiers_means_empty_frontier_not_hidden_entries(self) -> None:
        entries = [
            dict(submission_id="a", iou=0.75, precision=0.8, fps=100, model_size_bytes=10),
            dict(submission_id="b", iou=0.8, precision=0.9, fps=99, model_size_bytes=20),
        ]
        ranked = rank_group(entries)
        self.assertEqual(len(ranked), 2)
        self.assertTrue(all(not entry["pareto"] for entry in ranked))
        self.assertTrue(all(not entry["frontier_eligible"] for entry in ranked))
        self.assertEqual([entry["remaining_rank"] for entry in ranked], [1, 2])

    def test_qualification_does_not_guarantee_frontier_membership(self) -> None:
        entries = [
            dict(submission_id="a", iou=0.8, precision=0.9, fps=150, model_size_bytes=100),
            dict(submission_id="b", iou=0.76, precision=0.8, fps=100, model_size_bytes=200),
        ]
        rank_group(entries)
        self.assertTrue(all(entry["frontier_eligible"] for entry in entries))
        self.assertTrue(entries[0]["pareto"])
        self.assertFalse(entries[1]["pareto"])


class EvaluationAssemblyTests(unittest.TestCase):
    def test_dataset_index_retains_negative_images_and_order(self):
        data = {
            "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "car"}],
            "images": [{"id": 2}, {"id": 1}],
            "annotations": [
                {"image_id": 2, "category_id": 1},
                {"image_id": 1, "category_id": 2},
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory)
            (dataset / "annotations").mkdir()
            (dataset / "annotations/instances_val2017.json").write_text(
                json.dumps(data)
            )
            images, annotations = load_validation_data(dataset, 0)
            self.assertEqual([image["id"] for image in images], [1, 2])
            self.assertEqual(annotations[1], [])
            self.assertEqual(len(annotations[2]), 1)
            self.assertEqual(load_validation_data(dataset, 1)[0], [{"id": 1}])

    def test_result_fields_and_group_key_stay_compatible(self):
        job = dict(id="test", input_size=320, output_size=32, model_size_bytes=976)
        mean = dict(iou=0.1, precision=0.2, fdr=0.8)
        accuracy = dict(summary={"mean": mean}, per_image=[{"large": "report"}])
        speed = dict(fps=600, hardware="Pi", runtime="LiteRT", threads=2)
        result = completed_result(job, accuracy, speed)
        self.assertEqual(result["iou"], mean["iou"])
        self.assertEqual(result["pi"], speed)
        self.assertNotIn("per_image", result["accuracy"])
        self.assertIn("per_image", accuracy)
        group = json.loads(comparison_group(job, speed))
        self.assertEqual(group[:2], [320, 32])
        self.assertEqual(group[2], POLICY)
        self.assertNotEqual(
            group[2], "center-square-bilinear-input-nearest-gt-area-0.3-crowd-any-v1"
        )
        self.assertEqual(group[-3:], ["Pi", "LiteRT", 2])


if __name__ == "__main__":
    unittest.main()
