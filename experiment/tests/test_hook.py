from __future__ import annotations

import unittest

import torch

from experiment.src.hooks import apply_single_neuron_intervention


class HookTest(unittest.TestCase):
    def test_zero_intervention_generated_positions_only(self):
        act = torch.ones(1, 5, 4)
        out = apply_single_neuron_intervention(act, 2, "zero", prompt_length=3, generated_only=True)
        self.assertTrue(torch.all(out[:, :2, 2] == 1))
        self.assertTrue(torch.all(out[:, 2:, 2] == 0))
        self.assertTrue(torch.all(act == 1))

    def test_clamp_intervention_all_positions(self):
        act = torch.zeros(1, 3, 4)
        out = apply_single_neuron_intervention(act, 1, "clamp", 2.5, generated_only=False)
        self.assertTrue(torch.all(out[..., 1] == 2.5))


if __name__ == "__main__":
    unittest.main()
