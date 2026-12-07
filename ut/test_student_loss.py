"""Pure CPU checks for coarse teacher distillation; no model downloads."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "runtime/ml"), str(ROOT)]
import neural


class CoarseTargetTests(unittest.TestCase):
    def test_teacher_distributions_collapse_to_four_soft_targets(self):
        items = [{"id": "first"}, {"id": "second"}]
        targets = np.asarray([[.1, .2, .15, .05, .1, .4], [0, 0, 0, .25, .75, 0]], dtype=np.float32)
        before = targets.copy()
        actual = neural._training_targets(items, targets)
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_allclose(actual, [[.3, .15, .15, .4], [0, 0, 1, 0]], atol=1e-7)
        np.testing.assert_array_equal(targets, before)

    def test_invalid_or_missing_teacher_distributions_are_rejected(self):
        invalid = (
            [], [[1., 0, 0, 0, 0]], [[0.] * 6], [[-1., 0, 0, 0, 0, 2]],
            [[float("nan"), 0, 0, 0, 0, 1]], [[float("inf"), 0, 0, 0, 0, 0]],
        )
        for targets in invalid:
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                neural._training_targets([{}] * len(targets), targets)
        with self.assertRaises(ValueError):
            neural._training_targets([{}, {}], [[1., 0, 0, 0, 0, 0]])


class CoarseLossTests(unittest.TestCase):
    def test_offtopic_gradient_is_separate_from_three_tones(self):
        logits = torch.tensor([[1., -2, 3, .7]], requires_grad=True)
        expected = torch.tensor([[0., 0, 0, 1]])
        probabilities = neural._log_probabilities(logits, torch).exp()
        torch.testing.assert_close(probabilities.sum(-1), torch.ones(1))
        torch.testing.assert_close(probabilities[:, 3], logits[:, 3].sigmoid())
        altered = logits.detach().clone()
        altered[:, :3] = torch.tensor([9000., -8000, 7000])
        torch.testing.assert_close(neural._log_probabilities(altered, torch).exp()[:, 3],
                                   probabilities[:, 3], rtol=0, atol=0)
        loss = neural._loss(logits, expected, 1, torch)
        gradient, = torch.autograd.grad(loss, logits)
        torch.testing.assert_close(gradient[:, :3], torch.zeros(1, 3), rtol=0, atol=0)
        torch.testing.assert_close(gradient[:, 3], logits[:, 3].sigmoid() - 1)

    def test_soft_joint_kl_gradient_and_joint_temperature(self):
        logits = torch.tensor([[1., -2, 3, .3]], requires_grad=True)
        expected = torch.tensor([[.3, .15, .15, .4]])
        joint = neural._log_probabilities(logits, torch).exp()
        reference = (expected * (expected.log() - joint.log())).sum()
        loss = neural._loss(logits, expected, 1, torch)
        torch.testing.assert_close(loss, reference)
        torch.testing.assert_close(torch.autograd.grad(loss, logits, retain_graph=True)[0],
                                   torch.autograd.grad(reference, logits)[0])
        tempered = neural._log_probabilities(logits, torch, 2).exp()
        torch.testing.assert_close(tempered, joint.sqrt() / joint.sqrt().sum(-1, keepdim=True))
        self.assertGreater(float((tempered - neural._log_probabilities(logits / 2, torch).exp()).abs().max().detach()), .01)

    def test_four_output_logits_are_required(self):
        with self.assertRaisesRegex(ValueError, "four output logits"):
            neural._log_probabilities(torch.zeros((1, 6)), torch)

    def test_uneven_minibatch_accumulation_matches_the_full_group(self):
        logits = torch.tensor([[.2, -.1, .8, .4], [0., .3, -.4, .2],
                               [.1, .2, .3, .4], [.5, .4, .3, .2], [-.1, -.2, .2, -.3]], requires_grad=True)
        target = torch.eye(4)[torch.tensor([1, 2, 3, 0, 1])]
        reference = neural._loss(logits, target, 1., torch)
        accumulated = sum(neural._loss(logits[start:start + 2], target[start:start + 2], 1., torch)
                          * len(logits[start:start + 2]) / len(logits) for start in range(0, len(logits), 2))
        torch.testing.assert_close(accumulated, reference)
        actual_gradient, = torch.autograd.grad(accumulated, logits, retain_graph=True)
        reference_gradient, = torch.autograd.grad(reference, logits)
        torch.testing.assert_close(actual_gradient, reference_gradient)


if __name__ == "__main__":
    unittest.main()
