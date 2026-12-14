from __future__ import annotations

import unittest
from unittest.mock import patch

from experiment.src.data import assert_no_overlap, load_splits


class DataSplitTest(unittest.TestCase):
    def test_local_split_has_no_overlap(self):
        cfg = {
            "seed": 42,
            "data": {
                "dataset": "local_mini_mcq",
                "train_size": 4,
                "validation_size": 2,
                "test_size": 3,
                "ood_size": 2,
            },
        }
        splits = load_splits(cfg)
        assert_no_overlap(splits)
        self.assertEqual(len(splits["train"]), 4)
        self.assertEqual(len(splits["validation"]), 2)
        self.assertEqual(len(splits["test"]), 3)
        self.assertEqual(len(splits["ood"]), 2)

    def test_mmlu_split_from_mocked_rows(self):
        def fake_loader(_dataset_name, config_name, split, *, cache_dir, local_files_only, mirror, prefer_local_cache=True):
            del cache_dir, local_files_only, mirror, prefer_local_cache
            size = {"dev": 5, "validation": 10, "test": 20}[split]
            return [
                {
                    "question": f"{config_name} {split} q{i}",
                    "subject": config_name,
                    "choices": ["a", "b", "c", "d"],
                    "answer": i % 4,
                }
                for i in range(size)
            ]

        cfg = {
            "seed": 42,
            "data": {
                "dataset": "mmlu",
                "hf_dataset": "cais/mmlu",
                "subject": "subject_a",
                "ood_subject": "subject_b",
                "train_size": 4,
                "validation_size": 3,
                "test_size": 5,
                "ood_size": 6,
            },
        }
        with patch("experiment.src.data._load_hf_dataset_with_mirror", side_effect=fake_loader):
            splits = load_splits(cfg)
        assert_no_overlap(splits)
        self.assertEqual(len(splits["train"]), 4)
        self.assertEqual(len(splits["validation"]), 3)
        self.assertEqual(len(splits["test"]), 5)
        self.assertEqual(len(splits["ood"]), 6)
        self.assertTrue(all(set(sample.choices) == {"A", "B", "C", "D"} for sample in splits["test"]))

    def test_mmlu_split_from_multiple_subjects(self):
        def fake_loader(_dataset_name, config_name, split, *, cache_dir, local_files_only, mirror, prefer_local_cache=True):
            del cache_dir, local_files_only, mirror, prefer_local_cache
            size = {"dev": 5, "validation": 10, "test": 20}[split]
            return [
                {
                    "question": f"{config_name} {split} q{i}",
                    "subject": config_name,
                    "choices": ["a", "b", "c", "d"],
                    "answer": i % 4,
                }
                for i in range(size)
            ]

        cfg = {
            "seed": 42,
            "data": {
                "dataset": "mmlu",
                "hf_dataset": "cais/mmlu",
                "subjects": ["subject_a", "subject_b"],
                "ood_subjects": ["subject_c"],
                "train_size": 10,
                "validation_size": 8,
                "test_size": 12,
                "ood_size": 9,
            },
        }
        with patch("experiment.src.data._load_hf_dataset_with_mirror", side_effect=fake_loader):
            splits = load_splits(cfg)
        assert_no_overlap(splits)
        self.assertEqual(len(splits["train"]), 10)
        self.assertEqual(len(splits["validation"]), 8)
        self.assertEqual(len(splits["test"]), 12)
        self.assertEqual(len(splits["ood"]), 9)
        self.assertGreaterEqual(len({sample.domain for sample in splits["train"]}), 2)


if __name__ == "__main__":
    unittest.main()
