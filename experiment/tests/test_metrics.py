from __future__ import annotations

import unittest

from experiment.src.data import MCQSample
from experiment.src.metrics import check_json_schema, extract_answer, score_output


class MetricsTest(unittest.TestCase):
    def test_strict_json_valid(self):
        check = check_json_schema('{"answer":"B","reason":"short"}')
        self.assertTrue(check.is_valid)
        self.assertIsNone(check.error_type)

    def test_rejects_extra_text(self):
        check = check_json_schema('{"answer":"B","reason":"short"}\nextra')
        self.assertFalse(check.is_valid)
        self.assertEqual(check.error_type, "extra_text")

    def test_extract_answer_from_plain_text(self):
        self.assertEqual(extract_answer("The answer is C because it follows."), "C")
        self.assertEqual(extract_answer("答案是 D。"), "D")

    def test_score_output_correctness(self):
        sample = MCQSample("x", "q", {"A": "a", "B": "b", "C": "c", "D": "d"}, "A", "test")
        row = score_output(sample, '{"answer":"A","reason":"ok"}')
        self.assertEqual(row["format_valid"], 1)
        self.assertEqual(row["correct"], 1)


if __name__ == "__main__":
    unittest.main()
