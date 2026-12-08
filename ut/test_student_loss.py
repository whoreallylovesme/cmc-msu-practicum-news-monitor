"""Pure CPU checks for coarse teacher distillation; no model downloads."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "runtime/ml"), str(ROOT)]
import neural


class StoryInputTests(unittest.TestCase):
    def test_story_and_comment_inputs_are_explicitly_tagged(self):
        entity, aliases = "ChatGPT", ["Chat GPT"]
        item = {
            "title": "A story title", "story_title": "ignored story title",
            "description": "A story description", "text": "ignored story text",
            "parent_text": "ignored parent", "comment": "ignored comment",
        }
        _, story_documents = neural._examples([item], entity, aliases, input_type="story")
        self.assertIn("Input type: story", story_documents[0])
        self.assertIn("A story title", story_documents[0])
        self.assertIn("A story description", story_documents[0])
        for absent in ("ignored story title", "ignored story text", "ignored parent", "ignored comment"):
            self.assertNotIn(absent, story_documents[0])
        self.assertNotIn("Parent comment", story_documents[0])

        _, comment_documents = neural._examples([{
            "text": "comment text", "parent_text": "parent text", "story_title": "story title",
        }], entity, aliases)
        self.assertIn("Input type: comment", comment_documents[0])
        self.assertIn("comment text", comment_documents[0])
        self.assertIn("parent text", comment_documents[0])
        self.assertIn("story title", comment_documents[0])

    def test_story_target_is_normalized_teacher_f_probability(self):
        stories = [{"id": "first"}, {"id": "second"}]
        targets = np.asarray([[2, 0, 0, 0, 0, 6], [1, 1, 1, 1, 1, 0]], dtype=np.float32)
        before = targets.copy()
        actual = neural._story_training_targets(stories, targets)
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_allclose(actual, [.75, 0], atol=1e-7)
        np.testing.assert_array_equal(targets, before)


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


class ClassBalancingTests(unittest.TestCase):
    def test_comment_inverse_frequency_weights_use_hard_coarse_decisions(self):
        targets = np.asarray([
            [.9, 0, 0, .1],
            [.8, 0, 0, .2],
            [.1, .8, 0, .1],
            [.1, .1, .2, .6],
            [.1, .1, .1, .5],
            [.1, .1, .7, .1],
        ], dtype=np.float32)
        weights, class_weights = neural._comment_balancing(targets)
        self.assertEqual(weights.shape, (6,))
        self.assertEqual(class_weights.shape, (4,))
        self.assertAlmostEqual(float(weights.mean()), 1, places=6)
        self.assertTrue(np.isfinite(class_weights).all())
        self.assertGreater(weights[2], weights[0])
        self.assertGreater(weights[5], weights[0])
        self.assertEqual(weights[3], weights[4])
        for index, label in enumerate([0, 0, 1, 3, 3, 2]):
            self.assertAlmostEqual(weights[index], class_weights[label], places=6)

        _, with_absent_classes = neural._comment_balancing(np.asarray([
            [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1],
        ], dtype=np.float32))
        self.assertTrue(np.isfinite(with_absent_classes).all())

    def test_comment_relevance_balancing_assigns_half_mass_to_each_hard_binary_class(self):
        targets = np.asarray([
            [.3, .1, .11, .49], [.7, .1, .1, .1], [.1, .6, .2, .1],
            [.2, .1, .6, .1], [.1, .1, .7, .1], [.2, .15, .15, .5],
        ], dtype=np.float32)
        before = targets.copy()
        weights, class_weights = neural._comment_balancing(targets, balance_relevance=True)
        self.assertEqual(weights.dtype, np.float32)
        np.testing.assert_array_equal(class_weights, [.5, 1., .5, 3.])
        np.testing.assert_array_equal(weights, [.5, .5, 1., .5, .5, 3.])
        self.assertEqual(float(weights.mean()), 1.)
        np.testing.assert_allclose(np.asarray([2, 1, 2, 1]) * class_weights / weights.sum(),
                                   [1 / 6, 1 / 6, 1 / 6, .5], rtol=0, atol=1e-15)
        np.testing.assert_array_equal(targets, before)

    def test_comment_relevance_balancing_divides_polarity_mass_only_among_present_classes(self):
        for labels, expected in (([0, 0, 2, 3], [.5, 0, 1., 2.]),
                                 ([2, 2, 3], [0, 0, .75, 1.5])):
            with self.subTest(labels=labels):
                weights, class_weights = neural._comment_balancing(np.eye(4)[labels], balance_relevance=True)
                np.testing.assert_array_equal(class_weights, expected)
                self.assertEqual(float(weights.mean()), 1.)
                mass = np.bincount(labels, weights=weights, minlength=4) / weights.sum()
                self.assertEqual(mass[3], .5)
                present = np.bincount(labels, minlength=4)[:3] > 0
                np.testing.assert_array_equal(mass[:3][~present], 0)
                np.testing.assert_allclose(mass[:3][present], .5 / present.sum(), rtol=0, atol=1e-15)

    def test_comment_relevance_balancing_false_is_bitwise_legacy_inverse_frequency(self):
        for labels in ([0, 0, 1, 2, 2, 3], [1, 1, 3, 3], [3, 3], [0, 0, 2]):
            with self.subTest(labels=labels):
                counts = np.bincount(labels, minlength=4).astype(np.float64)
                reference_classes = np.zeros(4, dtype=np.float64)
                reference_classes[counts > 0] = 1 / counts[counts > 0]
                reference_samples = reference_classes[labels]
                normalizer = reference_samples.mean()
                reference_classes /= normalizer
                reference_samples /= normalizer
                for kwargs in ({}, {"balance_relevance": False}):
                    weights, class_weights = neural._comment_balancing(np.eye(4)[labels], **kwargs)
                    self.assertEqual(weights.tobytes(), reference_samples.astype(np.float32).tobytes())
                    self.assertEqual(class_weights.tobytes(), reference_classes.tobytes())

    def test_comment_relevance_balancing_requires_both_hard_binary_classes(self):
        for target in ([.2, .2, .2, .4], [.1, .2, .1, .6]):
            with self.subTest(target=target):
                with self.assertRaisesRegex(ValueError, "both relevant and off-topic hard examples"):
                    neural._comment_balancing(np.asarray([target, target]), balance_relevance=True)

    def test_story_weights_use_soft_masses_and_boost_relevant_examples(self):
        targets = np.asarray([.1, .2, .8, .9, .7, .6, .9, .8], dtype=np.float32)
        weights, positive_weight = neural._story_balancing(targets)
        offtopic_mass = float(targets.sum())
        relevant_mass = float((1 - targets).sum())
        self.assertAlmostEqual(positive_weight, offtopic_mass / relevant_mass, places=6)
        self.assertAlmostEqual(float(weights.mean()), 1, places=6)
        self.assertGreater(weights[0], weights[2])
        self.assertEqual(weights[0], weights[1])
        self.assertTrue(all(weight == weights[2] for weight in weights[2:]))
        self.assertTrue(np.isfinite(weights).all())
        self.assertTrue(np.isfinite(positive_weight))

    def test_story_balancing_requires_both_soft_class_masses(self):
        for targets in ([0., 0.], [1., 1.]):
            with self.subTest(targets=targets), self.assertRaisesRegex(ValueError, "both relevant and off-topic mass"):
                neural._story_balancing(np.asarray(targets, dtype=np.float32))


class CoarseLossTests(unittest.TestCase):
    def test_comment_weighted_loss_matches_per_example_gradient(self):
        logits = torch.tensor([[.2, -.1, .8, .4], [0., .3, -.4, .2], [.1, .2, .3, .4]],
                              requires_grad=True)
        expected = torch.tensor([[.3, .15, .15, .4], [0., 0., 1., 0.], [.1, .2, .3, .4]])
        weights = torch.tensor([.5, 2., 1.])
        loss = neural._loss(logits, expected, 1., torch, sample_weights=weights)
        per_example = torch.nn.functional.kl_div(
            neural._log_probabilities(logits, torch), expected, reduction="none",
        ).sum(dim=-1)
        reference = (per_example * weights).mean()
        torch.testing.assert_close(loss, reference)
        torch.testing.assert_close(torch.autograd.grad(loss, logits, retain_graph=True)[0],
                                   torch.autograd.grad(reference, logits)[0])
        torch.testing.assert_close(
            neural._loss(logits, expected, 1., torch, sample_weights=torch.ones(3)),
            neural._loss(logits, expected, 1., torch),
        )

    def test_story_weighted_loss_matches_per_example_gradient(self):
        logits = torch.tensor([[1., -2, 3, .7], [-1., 2., .5, -.4], [.2, .1, -.3, .9]],
                              requires_grad=True)
        expected = torch.tensor([.2, .8, .1])
        weights = torch.tensor([3., 1., 2.])
        loss = neural._story_loss(logits, expected, torch, sample_weights=weights)
        per_example = torch.nn.functional.binary_cross_entropy_with_logits(
            logits[:, 3], expected, reduction="none",
        )
        reference = (per_example * weights).mean()
        torch.testing.assert_close(loss, reference)
        gradient, reference_gradient = torch.autograd.grad(
            loss, logits, retain_graph=True,
        )[0], torch.autograd.grad(reference, logits)[0]
        torch.testing.assert_close(gradient, reference_gradient)
        torch.testing.assert_close(gradient[:, :3], torch.zeros(3, 3), rtol=0, atol=0)
        torch.testing.assert_close(
            neural._story_loss(logits, expected, torch, sample_weights=torch.ones(3)),
            neural._story_loss(logits, expected, torch),
        )

    def test_story_loss_has_no_sentiment_logit_gradient(self):
        logits = torch.tensor([[1., -2, 3, .7], [-1., 2., .5, -.4]], requires_grad=True)
        expected = torch.tensor([.25, .8])
        loss = neural._story_loss(logits, expected, torch)
        reference = torch.nn.functional.binary_cross_entropy_with_logits(logits[:, 3], expected)
        torch.testing.assert_close(loss, reference)
        gradient, = torch.autograd.grad(loss, logits)
        torch.testing.assert_close(gradient[:, :3], torch.zeros(2, 3), rtol=0, atol=0)
        torch.testing.assert_close(gradient[:, 3], (logits[:, 3].sigmoid() - expected) / 2)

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

        weights = torch.tensor([.5, 2., 1., 1.5, .75])
        weighted_reference = neural._loss(logits, target, 1., torch, sample_weights=weights)
        weighted_accumulated = sum(
            neural._loss(logits[start:start + 2], target[start:start + 2], 1., torch,
                         sample_weights=weights[start:start + 2])
            * len(logits[start:start + 2]) / len(logits)
            for start in range(0, len(logits), 2)
        )
        torch.testing.assert_close(weighted_accumulated, weighted_reference)
        weighted_actual, = torch.autograd.grad(weighted_accumulated, logits, retain_graph=True)
        weighted_expected, = torch.autograd.grad(weighted_reference, logits)
        torch.testing.assert_close(weighted_actual, weighted_expected)

    def test_mixed_task_accumulation_matches_the_full_group(self):
        comment_logits = torch.tensor([[.2, -.1, .8, .4], [0., .3, -.4, .2], [.1, .2, .3, .4]],
                                      requires_grad=True)
        story_logits = torch.tensor([[9., -8., 7., .5], [-4., 3., 2., -.3]], requires_grad=True)
        comment_target = torch.eye(4)[torch.tensor([1, 2, 3])]
        story_target = torch.tensor([.25, .75])
        comment_loss = neural._loss(comment_logits, comment_target, 1., torch)
        story_loss = neural._story_loss(story_logits, story_target, torch)
        reference = (comment_loss * 3 + story_loss * 2) / 5
        accumulated = comment_loss * 3 / 5 + story_loss * 2 / 5
        torch.testing.assert_close(accumulated, reference)
        actual_gradients = torch.autograd.grad(accumulated, (comment_logits, story_logits), retain_graph=True)
        reference_gradients = torch.autograd.grad(reference, (comment_logits, story_logits))
        for actual, expected in zip(actual_gradients, reference_gradients):
            torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual_gradients[1][:, :3], torch.zeros(2, 3), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
