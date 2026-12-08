"""Check optimizer ownership and effective learning rates with tiny CPU tensors."""

from pathlib import Path
import sys
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime" / "ml"))
sys.path.insert(0, str(ROOT))

import neural


class StudentOptimizerTests(unittest.TestCase):
    @staticmethod
    def parameters():
        # Use actual PEFT parameter paths, with classifier and head interleaved.
        names = [
            "base_model.model.model.layers.0.attn.Wqkv.lora_A.default.weight",
            "base_model.model.head.modules_to_save.default.norm.weight",
            "base_model.model.classifier.modules_to_save.default.weight",
            "base_model.model.head.modules_to_save.default.dense.weight",
            "base_model.model.classifier.modules_to_save.default.bias",
            "base_model.model.model.layers.0.attn.Wo.lora_B.default.weight",
        ]
        return [(name, torch.nn.Parameter(torch.ones(2, dtype=torch.float64))) for name in names]

    def test_default_groups_keep_every_parameter_once_and_preserve_old_rates(self):
        named = self.parameters()
        groups = neural._optimizer_groups(named, 1e-4, 3e-4)
        self.assertEqual(len(groups), 2)
        actual_ids = [id(parameter) for group in groups for parameter in group["params"]]
        self.assertCountEqual(actual_ids, [id(parameter) for _, parameter in named])
        self.assertEqual(len(actual_ids), len(set(actual_ids)))
        self.assertEqual([id(parameter) for parameter in groups[0]["params"]],
                         [id(parameter) for name, parameter in named if ".lora_" in name])
        self.assertEqual([id(parameter) for parameter in groups[1]["params"]],
                         [id(parameter) for name, parameter in named if ".lora_" not in name])
        self.assertEqual([group["lr"] for group in groups], [1e-4, 3e-4])

    def test_one_adamw_step_uses_lower_rate_only_for_pretrained_head(self):
        named = self.parameters()
        groups = neural._optimizer_groups(named, 1e-4, 3e-4, 3e-5)
        self.assertEqual(len(groups), 3)
        before = {name: parameter.detach().clone() for name, parameter in named}
        epsilon = 1e-12
        optimizer = torch.optim.AdamW(groups, weight_decay=0.0, eps=epsilon)
        sum(parameter.sum() for _, parameter in named).backward()
        optimizer.step()
        self.assertEqual(len(optimizer.state), len(named))
        expected_rates = (1e-4, 3e-5, 3e-4, 3e-5, 3e-4, 1e-4)
        for (name, parameter), expected_rate in zip(named, expected_rates, strict=True):
            # Unit gradients make the first AdamW update equal to lr/(1+eps).
            torch.testing.assert_close(before[name] - parameter,
                                        torch.full_like(parameter, expected_rate / (1 + epsilon)),
                                        rtol=1e-8, atol=1e-12)

    def test_full_finetuning_gives_backbone_and_classifier_distinct_rates(self):
        names = ["roberta.embeddings.word_embeddings.weight", "classifier.dense.weight",
                 "roberta.encoder.layer.0.attention.self.query.weight", "classifier.out_proj.weight"]
        named = [(name, torch.nn.Parameter(torch.ones(2))) for name in names]
        groups = neural._optimizer_groups(named, 1e-5, 1e-3, full=True)
        actual = {id(parameter): group["lr"] for group in groups for parameter in group["params"]}
        self.assertEqual(len(actual), len(named))
        for name, parameter in named:
            self.assertEqual(actual[id(parameter)], 1e-3 if name.startswith("classifier.") else 1e-5)

    def test_split_roberta_groups_use_independent_rates_and_own_every_parameter_once(self):
        for full in (False, True):
            with self.subTest(full=full):
                prefix = "" if full else "base_model.model."
                classifier = prefix + ("classifier." if full else "classifier.modules_to_save.default.")
                backbone = ("roberta.encoder.layer.0.attention.self.query.weight" if full else
                            "base_model.model.roberta.encoder.layer.0.attention.self.query.lora_A.default.weight")
                names = [classifier + "out_proj.relevance.weight", backbone,
                         classifier + "dense.weight", classifier + "out_proj.sentiment.bias",
                         classifier + "out_proj.relevance.bias", classifier + "dense.bias",
                         classifier + "out_proj.sentiment.weight"]
                named = [(name, torch.nn.Parameter(torch.ones(2, dtype=torch.float64))) for name in names]
                groups = neural._optimizer_groups(named, 1e-5, 1e-3, 2e-5, full=full)
                owners = [id(parameter) for group in groups for parameter in group["params"]]
                self.assertCountEqual(owners, [id(parameter) for _, parameter in named])
                self.assertEqual(len(owners), len(set(owners)))
                rates = {id(parameter): group["lr"] for group in groups for parameter in group["params"]}
                optimizer = torch.optim.AdamW(groups, weight_decay=0., eps=1e-12)
                sum(parameter.sum() for _, parameter in named).backward()
                optimizer.step()
                for name, parameter in named:
                    expected = 1e-5 if name == backbone else 1e-3 if ".relevance." in name else 2e-5
                    self.assertEqual(rates[id(parameter)], expected, name)
                    torch.testing.assert_close(1 - parameter, torch.full_like(parameter, expected),
                                               rtol=1e-8, atol=1e-12)

    def test_legacy_roberta_dense_and_deberta_sentiment_use_pretrained_rate(self):
        names = ["classifier.dense.weight", "classifier.out_proj.weight",
                 "classifier.sentiment.weight", "classifier.relevance.bias", "pooler.dense.weight"]
        named = [(name, torch.nn.Parameter(torch.ones(2))) for name in names]
        groups = neural._optimizer_groups(named, 1e-5, 1e-3, 2e-5, full=True)
        rates = {id(parameter): group["lr"] for group in groups for parameter in group["params"]}
        for (_, parameter), expected in zip(named, (2e-5, 1e-3, 2e-5, 1e-3, 2e-5), strict=True):
            self.assertEqual(rates[id(parameter)], expected)
