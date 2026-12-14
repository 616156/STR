from __future__ import annotations

import unittest

from experiment.src.candidates import Candidate, intervention_value


def make_candidate(r_score: float) -> Candidate:
    return Candidate(
        layer=1,
        neuron=2,
        candidate_type="test",
        r_score=r_score,
        json_mean=10.0,
        plain_mean=5.0,
        pooled_std=2.0,
        q10=6.0,
        q25=8.0,
        median=10.0,
        q75=12.0,
        q90=14.0,
    )


class CandidateInterventionValueTest(unittest.TestCase):
    def test_up_modes_raise_from_json_mean(self):
        candidate = make_candidate(r_score=-1.0)
        self.assertEqual(intervention_value(candidate, "up_1std"), 12.0)
        self.assertEqual(intervention_value(candidate, "up_2std"), 14.0)
        self.assertEqual(intervention_value(candidate, "up_4std"), 18.0)

    def test_directional_modes_follow_r_score_sign(self):
        positive = make_candidate(r_score=1.0)
        negative = make_candidate(r_score=-1.0)
        self.assertEqual(intervention_value(positive, "directional_2std"), 14.0)
        self.assertEqual(intervention_value(negative, "directional_2std"), 6.0)


if __name__ == "__main__":
    unittest.main()
