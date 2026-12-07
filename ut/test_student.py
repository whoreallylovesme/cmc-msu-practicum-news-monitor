"""Exercise coarse adapter snapshots with a tiny local ModernBERT, without downloads."""

import copy
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import ModernBertConfig, ModernBertForMaskedLM, ModernBertForSequenceClassification, PreTrainedTokenizerFast


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime" / "ml"))
sys.path.insert(0, str(ROOT))

import neural
import student


class StudentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "base"
        self.source.mkdir()
        vocabulary = {
            token: index for index, token in enumerate([
                "[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]", "Target", "entity", ":",
                "ChatGPT", "Chat", "GPT", "Comment", "Parent", "comment", "context", "only",
                "Story", "title", "Aliases", "good", "bad", "useful", "awful", "neutral",
                "news", "other", "weather", "is", "very", "I", "like", "hate",
            ])
        }
        tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]",
            special_tokens=[("[CLS]", vocabulary["[CLS]"]), ("[SEP]", vocabulary["[SEP]"])],
        )
        PreTrainedTokenizerFast(
            tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]",
            cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]", model_max_length=64,
        ).save_pretrained(self.source)
        torch.manual_seed(7)
        model_config = ModernBertConfig(
            vocab_size=len(vocabulary), hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=64,
            local_attention=16, global_attn_every_n_layers=1, reference_compile=False,
            pad_token_id=1, cls_token_id=2, sep_token_id=3, bos_token_id=2, eos_token_id=3,
            classifier_pooling="mean",
        )
        ModernBertForMaskedLM(model_config).save_pretrained(self.source)
        self.config = {
            "entity": "ChatGPT", "aliases": ["Chat GPT"], "score_statistic": "mean",
            "student_encoder": {
                "model_weights": {"path": str(self.source), "is_local": True},
                "cache_dir": str(self.root / "cache"), "device": "cpu", "dtype": "float32",
                "max_length": 48, "batch_size": 2, "gradient_accumulation": 2,
                "threads": 1, "epochs": 1, "incremental_epochs": 1,
                "learning_rate": 0.005, "head_learning_rate": 0.01,
                "lora_rank": 2, "lora_alpha": 4, "lora_dropout": 0.0, "seed": 42,
            },
        }
        texts = ["ChatGPT is very awful", "I hate ChatGPT", "ChatGPT news", "ChatGPT is useful", "ChatGPT is very good", "other weather news"]
        self.items = [
            {"id": str(index), "story_id": str(index % 2), "text": text,
             "story_title": "news", "parent_text": "ChatGPT", "published_at": "2026-01-01T00:00:00Z"}
            for index, text in enumerate(texts)
        ]
        self.targets = np.eye(6, dtype=np.float32)
        self.addCleanup(setattr, neural, "_RUNTIME", None)

    def test_training_reload_and_incremental_snapshots(self):
        artifact, metrics = student.fit(self.items, self.targets, "encoder", self.config)
        self.assertEqual(metrics["iterations"], 2)
        self.assertFalse(metrics["warm_started"])
        self.assertGreater(metrics["trainable_parameters"], 0)
        self.assertTrue(metrics["base_encoder_frozen"])
        self.assertLess(metrics["adapter_bytes"], 1024 * 1024)
        self.assertEqual(artifact["probability_model"], "coarse-factorized")
        self.assertEqual(artifact["training"]["seed"], 42)
        self.assertEqual(artifact["training"]["gradient_accumulation"], 2)
        self.assertEqual(artifact["training"]["optimizer"]["learning_rate"], 0.005)
        self.assertFalse(artifact["training"]["optimizer"]["state_restored"])
        self.assertNotIn("dropout", artifact["training"])
        self.assertNotIn("encoder_state", artifact)
        self.assertTrue(all(isinstance(value, np.ndarray) for value in artifact["state"].values()))
        self.assertFalse(any(parameter.requires_grad and ".lora_" not in name
                             and name.startswith("base_model.model.model.layers.")
                             for name, parameter in neural._RUNTIME[1].named_parameters()))
        before = student.predict(artifact, self.items)
        self.assertEqual(before.shape, (len(self.items), 6))
        np.testing.assert_array_equal(before[:, [1, 3]], np.zeros((len(self.items), 2)))
        np.testing.assert_allclose(before.sum(axis=1), np.ones(len(self.items)), atol=1e-6)
        self.assertTrue(np.isfinite(before).all())

        payload = pickle.dumps(artifact, protocol=5)
        self.assertLess(len(payload), 1024 * 1024)
        restored = pickle.loads(payload)
        neural._RUNTIME = None
        np.testing.assert_allclose(student.predict(restored, self.items), before, atol=1e-6)

        old_state = {name: value.copy() for name, value in artifact["state"].items()}
        updated, incremental = student.fit(self.items, self.targets, "encoder", self.config, prior=artifact)
        self.assertTrue(incremental["warm_started"])
        for name, values in old_state.items():
            np.testing.assert_array_equal(artifact["state"][name], values)
        self.assertTrue(any(not np.array_equal(old_state[name], updated["state"][name]) for name in old_state))
        np.testing.assert_allclose(student.predict(artifact, self.items), before, atol=1e-6)

    def test_two_class_base_preserves_encoder_and_head_with_four_class_output(self):
        lora = {"rank": 2, "alpha": 4, "dropout": 0.0}
        torch.manual_seed(42)
        mlm, _, _ = neural._load(neural.prepare(self.config), lora)
        initial_classifier = mlm.base_model.model.classifier.modules_to_save["default"].weight.detach().clone()
        source = ModernBertForSequenceClassification(ModernBertConfig.from_pretrained(self.source, num_labels=2))
        source.save_pretrained(self.source)
        torch.manual_seed(42)
        loaded, _, _ = neural._load(neural.prepare(self.config), lora)
        core = loaded.base_model.model
        self.assertEqual(core.classifier.modules_to_save["default"].out_features, 4)
        torch.testing.assert_close(core.classifier.modules_to_save["default"].weight, initial_classifier)
        for name, value in source.model.state_dict().items():
            adapted = name.replace(".attn.Wqkv.", ".attn.Wqkv.base_layer.").replace(".attn.Wo.", ".attn.Wo.base_layer.")
            torch.testing.assert_close(core.model.state_dict()[adapted], value)
        head = core.head.modules_to_save["default"].state_dict()
        for name, value in source.head.state_dict().items():
            torch.testing.assert_close(head[name], value)

    def test_training_dropout_keeps_parameters_and_eval_predictions_unchanged(self):
        for value in (-.1, 1, True, float("nan"), "0.1"):
            with self.subTest(dropout=value), self.assertRaises(ValueError):
                neural._dropout_overrides(value)
        self.assertEqual(neural._dropout_overrides(None), {})
        bundle, lora = neural.prepare(self.config), {"rank": 2, "alpha": 4, "dropout": 0.0}
        torch.manual_seed(42)
        baseline, tokenizer, device = neural._load(bundle, lora)
        torch.manual_seed(42)
        regularized, _, _ = neural._load(bundle, lora, dropout=.2)
        self.assertEqual(sum(p.numel() for p in baseline.parameters()), sum(p.numel() for p in regularized.parameters()))
        self.assertTrue(all(p.dtype == torch.float32 for p in regularized.parameters()))
        for name in ("embedding_dropout", "attention_dropout", "mlp_dropout", "classifier_dropout"):
            self.assertEqual(getattr(regularized.config, name), .2)
            self.assertEqual(getattr(baseline.config, name), 0)
        for (name, value), (other_name, other) in zip(baseline.named_parameters(), regularized.named_parameters()):
            self.assertEqual(name, other_name)
            torch.testing.assert_close(value, other, rtol=0, atol=0)
        batch = neural._batch(tokenizer, self.items, "ChatGPT", ["Chat GPT"], bundle, device)
        baseline.eval()
        regularized.eval()
        with torch.inference_mode():
            torch.testing.assert_close(baseline(**batch).logits, regularized(**batch).logits, rtol=0, atol=0)

    def test_dropout_metadata_and_reload(self):
        self.config["student_encoder"].update(dropout=.2, max_steps=1)
        artifact, metrics = student.fit(self.items, self.targets, "encoder", self.config)
        self.assertEqual(artifact["training"]["dropout"], .2)
        self.assertEqual(metrics["dropout"], .2)
        before = student.predict(artifact, self.items)
        neural._RUNTIME = None
        np.testing.assert_allclose(student.predict(artifact, self.items), before, atol=1e-6)

    def test_nonclassifier_checkpoint_shape_mismatch_is_rejected(self):
        from safetensors.torch import load_file, save_file

        source = ModernBertForSequenceClassification(ModernBertConfig.from_pretrained(self.source, num_labels=2))
        for name in ("head.dense.weight", "model.layers.0.attn.Wqkv.weight"):
            with self.subTest(parameter=name):
                source.save_pretrained(self.source)
                filename = self.source / "model.safetensors"
                weights = load_file(str(filename))
                weights[name] = weights[name][:1].contiguous()
                save_file(weights, str(filename), metadata={"format": "pt"})
                with self.assertRaisesRegex(ValueError, "encoder and head must match"):
                    neural._load(neural.prepare(self.config), {"rank": 2, "alpha": 4, "dropout": 0.0})

    def test_marginal_relevance_and_coarse_class_metrics_are_separate(self):
        distribution = [0.14, 0.14, 0.14, 0.14, 0.14, 0.3]
        score, relevant = student.score_distribution(distribution)
        self.assertTrue(relevant)
        self.assertIsNotNone(score)
        metrics = student.coarse_label_metrics([2], [distribution])
        self.assertEqual(metrics["relevance_accuracy"], 1)
        self.assertEqual(metrics["class_accuracy"], 0)

    def test_cache_override_applies_to_existing_artifacts(self):
        bundle = neural.prepare(self.config)
        with patch.dict("os.environ", {"ML_ENCODER_CACHE_DIR": str(self.root / "different-cache")}):
            path = neural._model_directory(bundle)
        self.assertEqual(path.parent, self.root / "different-cache")

    def test_changed_base_or_entity_cannot_warm_start(self):
        artifact, _ = student.fit(self.items, self.targets, "encoder", self.config)
        changed = copy.deepcopy(self.config)
        changed["entity"] = "Other entity"
        with self.assertRaisesRegex(ValueError, "train from scratch"):
            student.fit(self.items, self.targets, "encoder", changed, prior=artifact)
        changed_base = copy.deepcopy(self.config)
        changed_base["student_encoder"]["model_weights"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "train from scratch"):
            student.fit(self.items, self.targets, "encoder", changed_base, prior=artifact)
        with self.assertRaisesRegex(ValueError, "supported student kind"):
            student.fit(self.items, self.targets, "hard_label", self.config)

    def test_explicit_step_budget_is_recorded(self):
        self.config["student_encoder"].update(epochs=3, max_steps=1)
        artifact, metrics = student.fit(self.items, self.targets, "encoder", self.config)
        self.assertEqual(metrics["iterations"], 1)
        self.assertEqual(artifact["training"]["max_steps"], 1)
        self.assertEqual(artifact["training"]["epochs_requested"], 3)
        self.assertEqual(artifact["training"]["epochs_completed"], 0)

    def test_epoch_callbacks_can_validate_immutable_snapshots(self):
        self.config["student_encoder"]["epochs"] = 2
        checkpoints = []

        def save_epoch(artifact, metrics):
            checkpoints.append((artifact, student.predict(artifact, self.items), metrics))

        final, _ = student.fit(self.items, self.targets, "encoder", self.config, on_epoch=save_epoch)
        self.assertEqual(len(checkpoints), 2)
        self.assertEqual(checkpoints[0][2]["epoch"], 1)
        np.testing.assert_allclose(student.predict(checkpoints[0][0], self.items), checkpoints[0][1], atol=1e-6)
        np.testing.assert_allclose(student.predict(final, self.items), checkpoints[-1][1], atol=1e-6)

    def test_bfloat16_autocast_keeps_parameters_and_adam_moments_float32(self):
        self.config["student_encoder"].update(amp_dtype="bfloat16", gradient_checkpointing=True, max_steps=1)
        optimizers = []
        original = torch.optim.AdamW

        def record(*args, **kwargs):
            optimizer = original(*args, **kwargs)
            optimizers.append(optimizer)
            return optimizer

        with patch("torch.optim.AdamW", side_effect=record):
            artifact, metrics = student.fit(self.items, self.targets, "encoder", self.config)
        self.assertEqual(metrics["amp_dtype"], "bfloat16")
        self.assertTrue(artifact["training"]["gradient_checkpointing"])
        self.assertTrue(all(parameter.dtype == torch.float32 for parameter in neural._RUNTIME[1].parameters()))
        moments = [value for state in optimizers[0].state.values() for name, value in state.items()
                   if name in {"exp_avg", "exp_avg_sq"}]
        self.assertTrue(moments)
        self.assertTrue(all(value.dtype == torch.float32 for value in moments))

    def test_head_only_training_disables_lora(self):
        self.config["student_encoder"]["train_lora"] = False
        _, metrics = student.fit(self.items, self.targets, "encoder", self.config)
        live = neural._RUNTIME[1]
        lora = [(name, parameter) for name, parameter in live.named_parameters() if ".lora_" in name]
        self.assertTrue(lora)
        self.assertTrue(all(not parameter.requires_grad for _, parameter in lora))
        head = [(name, parameter) for name, parameter in live.named_parameters() if ".modules_to_save." in name]
        self.assertTrue(head)
        self.assertTrue(all(parameter.requires_grad for _, parameter in head))
        self.assertEqual(metrics["trainable_parameters"], sum(parameter.numel() for _, parameter in head))
        self.assertTrue(metrics["base_encoder_frozen"])
        self.config["student_encoder"]["train_lora"] = "invalid"
        with self.assertRaisesRegex(ValueError, "train_lora"):
            student.fit(self.items, self.targets, "encoder", self.config)


if __name__ == "__main__":
    unittest.main()
