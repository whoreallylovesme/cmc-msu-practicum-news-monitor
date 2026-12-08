"""Exercise adapter and full encoder snapshots with tiny local models, without downloads."""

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
from transformers import (
    ModernBertConfig, ModernBertForMaskedLM, ModernBertForSequenceClassification,
    PreTrainedTokenizerFast, RobertaConfig, RobertaForSequenceClassification,
    DebertaV2Config, DebertaV2ForSequenceClassification,
)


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
        self.stories = [
            {"id": "story-0", "title": "ChatGPT news", "description": "ChatGPT is very good",
             "published_at": "2026-01-01T00:00:00Z"},
            {"story_id": "story-1", "story_title": "ChatGPT updates", "text": "ChatGPT is useful",
             "published_at": "2026-01-02T00:00:00Z"},
            {"id": "story-2", "title": "other weather", "description": "other weather news",
             "published_at": "2026-01-03T00:00:00Z"},
        ]
        self.story_targets = np.asarray([
            [0, 0, 0, 0, 1, 0], [.1, .1, .1, .1, .1, .5], [0, 0, 0, 0, 0, 1],
        ], dtype=np.float32)
        self.targets = np.eye(6, dtype=np.float32)
        self.addCleanup(setattr, neural, "_RUNTIME", None)

    def fit(self, prior=None, **kwargs):
        return student.fit(self.items, self.targets, "encoder", self.config, prior=prior,
                           stories=self.stories, story_targets=self.story_targets, **kwargs)

    def roberta_checkpoint(self, labels=3, safe_serialization=True):
        tokenizer = PreTrainedTokenizerFast.from_pretrained(self.source)
        config = RobertaConfig(
            vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=66,
            pad_token_id=1, bos_token_id=2, eos_token_id=3, num_labels=labels,
            hidden_dropout_prob=0., attention_probs_dropout_prob=0., classifier_dropout=0.,
            id2label=dict(enumerate(["negative", "neutral", "positive"][:labels])),
        )
        model = RobertaForSequenceClassification(config)
        model.save_pretrained(self.source, safe_serialization=safe_serialization)
        if not safe_serialization:
            self.config["student_encoder"]["model_weights"]["path"] = str(self.source / "pytorch_model.bin")
        return model

    def test_full_roberta_finetuning_keeps_sentiment_initialization_and_updates_backbone(self):
        original = self.roberta_checkpoint()
        self.config["student_encoder"].update(training_mode="full", max_steps=1)
        bundle = neural.prepare(self.config)
        lora = {"rank": 2, "alpha": 4, "dropout": 0.}
        loaded, _, _ = neural._load(bundle, lora)
        self.assertIsInstance(loaded, RobertaForSequenceClassification)
        torch.testing.assert_close(loaded.classifier.out_proj.weight[:3], original.classifier.out_proj.weight)
        torch.testing.assert_close(loaded.classifier.out_proj.bias[:3], original.classifier.out_proj.bias)
        torch.testing.assert_close(loaded.classifier.dense.weight, original.classifier.dense.weight)
        self.assertEqual(loaded.classifier.out_proj.out_features, 4)
        self.assertTrue(all(parameter.requires_grad for parameter in loaded.parameters()))

        artifact, metrics = self.fit()
        self.assertFalse(metrics["base_encoder_frozen"])
        self.assertEqual(metrics["training_mode"], "full")
        self.assertEqual(metrics["adapter_bytes"], 0)
        self.assertGreater(metrics["checkpoint_bytes"], 0)
        self.assertEqual(artifact["encoder"]["training_mode"], "full")
        self.assertFalse(np.array_equal(
            artifact["state"]["roberta.embeddings.word_embeddings.weight"],
            original.roberta.embeddings.word_embeddings.weight.detach().numpy(),
        ))
        before = student.predict(artifact, self.items)
        neural._RUNTIME = None
        restored = pickle.loads(pickle.dumps(artifact))
        np.testing.assert_allclose(student.predict(restored, self.items), before, atol=1e-6)
        self.assertEqual(len(student.predict_stories(restored, self.stories)), len(self.stories))
        _, updated = self.fit(prior=restored)
        self.assertTrue(updated["warm_started"])

    def test_roberta_lora_and_binary_checkpoint_are_supported(self):
        self.roberta_checkpoint(safe_serialization=False)
        self.config["student_encoder"]["companion_assets"] = {
            name: {} for name in neural.COMPANIONS
        }
        self.config["student_encoder"]["max_steps"] = 1
        artifact, metrics = self.fit()
        self.assertTrue(metrics["base_encoder_frozen"])
        self.assertIn("pytorch_model.bin", artifact["encoder"]["files"])
        self.assertTrue(any("lora_" in name for name in artifact["state"]))
        before = student.predict(artifact, self.items)
        neural._RUNTIME = None
        np.testing.assert_allclose(student.predict(artifact, self.items), before, atol=1e-6)

    def test_split_roberta_preserves_sentiment_logits_and_zero_initializes_relevance(self):
        original = self.roberta_checkpoint()
        self.config["student_encoder"].update(training_mode="full", split_relevance_head=True)
        bundle = neural.prepare(self.config)
        self.assertTrue(bundle["split_relevance_head"])
        loaded, tokenizer, device = neural._load(bundle, {"rank": 2, "alpha": 4, "dropout": 0.})
        output = loaded.classifier.out_proj
        self.assertIsInstance(output.sentiment, torch.nn.Linear)
        self.assertIsInstance(output.relevance, torch.nn.Linear)
        self.assertEqual((output.in_features, output.out_features), (32, 4))
        self.assertEqual((loaded.num_labels, loaded.config.num_labels), (4, 4))
        torch.testing.assert_close(output.sentiment.weight, original.classifier.out_proj.weight, rtol=0, atol=0)
        torch.testing.assert_close(output.sentiment.bias, original.classifier.out_proj.bias, rtol=0, atol=0)
        torch.testing.assert_close(loaded.classifier.dense.weight, original.classifier.dense.weight, rtol=0, atol=0)
        self.assertEqual(torch.count_nonzero(output.relevance.weight).item(), 0)
        self.assertEqual(torch.count_nonzero(output.relevance.bias).item(), 0)
        batch = neural._batch(tokenizer, self.items, "ChatGPT", [], bundle, device)
        original.eval()
        loaded.eval()
        with torch.inference_mode():
            expected, actual = original(**batch).logits, loaded(**batch).logits
        torch.testing.assert_close(actual[:, :3], expected, rtol=0, atol=0)
        torch.testing.assert_close(actual[:, 3], torch.zeros(len(self.items)), rtol=0, atol=0)

    def test_split_roberta_full_and_lora_snapshots_fit_predict_reload_and_warm_start(self):
        self.roberta_checkpoint()
        for mode in ("full", "lora"):
            with self.subTest(training_mode=mode):
                self.config["student_encoder"].update(
                    training_mode=mode, split_relevance_head=True, max_steps=1,
                    learning_rate=1e-5, head_learning_rate=1e-3, pretrained_head_learning_rate=2e-5,
                )
                artifact, metrics = self.fit()
                self.assertTrue(artifact["encoder"]["split_relevance_head"])
                self.assertEqual(metrics["base_encoder_frozen"], mode == "lora")
                self.assertEqual(metrics["optimizer"]["pretrained_head_learning_rate"], 2e-5)
                self.assertTrue(all(isinstance(value, np.ndarray) for value in artifact["state"].values()))
                self.assertTrue(any(".sentiment.weight" in name for name in artifact["state"]))
                relevance = [value for name, value in artifact["state"].items() if ".relevance." in name]
                self.assertTrue(relevance)
                self.assertTrue(any(np.count_nonzero(value) for value in relevance))
                self.assertEqual(any("lora_" in name for name in artifact["state"]), mode == "lora")
                before = student.predict(artifact, self.items)
                stories_before = neural.predict_stories(artifact, self.stories)
                np.testing.assert_allclose(before.sum(axis=1), 1, atol=1e-6)
                np.testing.assert_array_equal(before[:, [1, 3]], 0)
                restored = pickle.loads(pickle.dumps(artifact))
                neural._RUNTIME = None
                np.testing.assert_allclose(student.predict(restored, self.items), before, atol=1e-6)
                np.testing.assert_allclose(neural.predict_stories(restored, self.stories), stories_before, atol=1e-6)
                _, incremental = self.fit(prior=restored)
                self.assertTrue(incremental["warm_started"])

    def test_split_deberta_preserves_sentiment_and_zero_initializes_relevance(self):
        original = DebertaV2ForSequenceClassification(DebertaV2Config(
            vocab_size=32, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=64,
            pad_token_id=1, num_labels=3, hidden_dropout_prob=0., attention_probs_dropout_prob=0.,
            id2label={0: "Negative", 1: "Neutral", 2: "Positive"},
        ))
        original.save_pretrained(self.source)
        self.config["student_encoder"].update(training_mode="full", split_relevance_head=True)
        bundle = neural.prepare(self.config)
        loaded, tokenizer, device = neural._load(bundle, {"rank": 2, "alpha": 4, "dropout": 0.})
        torch.testing.assert_close(loaded.classifier.sentiment.weight, original.classifier.weight, rtol=0, atol=0)
        torch.testing.assert_close(loaded.classifier.sentiment.bias, original.classifier.bias, rtol=0, atol=0)
        self.assertEqual(torch.count_nonzero(loaded.classifier.relevance.weight).item(), 0)
        self.assertEqual(torch.count_nonzero(loaded.classifier.relevance.bias).item(), 0)
        original.eval()
        loaded.eval()
        batch = neural._batch(tokenizer, self.items, "ChatGPT", [], bundle, device)
        with torch.inference_mode():
            torch.testing.assert_close(loaded(**batch).logits[:, :3], original(**batch).logits, rtol=0, atol=0)

    def test_split_requires_canonical_pretrained_three_class_sentiment(self):
        self.config["student_encoder"].update(training_mode="full", split_relevance_head=True)
        with self.assertRaisesRegex(ValueError, "split_relevance_head.*three-class.*sentiment"):
            neural._load(neural.prepare(self.config), {"rank": 2, "alpha": 4, "dropout": 0.})
        self.roberta_checkpoint(labels=2)
        with self.assertRaisesRegex(ValueError, "split_relevance_head.*three-class.*sentiment"):
            neural._load(neural.prepare(self.config), {"rank": 2, "alpha": 4, "dropout": 0.})
        source = self.roberta_checkpoint()
        source.config.id2label = {0: "positive", 1: "neutral", 2: "negative"}
        source.save_pretrained(self.source)
        with self.assertRaisesRegex(ValueError, "split_relevance_head.*three-class.*sentiment"):
            neural._load(neural.prepare(self.config), {"rank": 2, "alpha": 4, "dropout": 0.})

    def test_split_rejects_missing_or_resized_pretrained_output(self):
        from safetensors.torch import load_file, save_file

        self.config["student_encoder"].update(training_mode="full", split_relevance_head=True)
        for missing in (False, True):
            with self.subTest(missing=missing):
                self.roberta_checkpoint()
                filename = self.source / "model.safetensors"
                weights = load_file(str(filename))
                name = "classifier.out_proj.weight"
                if missing:
                    del weights[name]
                else:
                    weights[name] = weights[name][:2].contiguous()
                save_file(weights, str(filename), metadata={"format": "pt"})
                with self.assertRaisesRegex(ValueError, "split_relevance_head.*pretrained.*sentiment"):
                    neural._load(neural.prepare(self.config), {"rank": 2, "alpha": 4, "dropout": 0.})

    def test_split_flag_requires_a_boolean(self):
        for value in (None, 0, 1, "true", []):
            with self.subTest(split_relevance_head=value):
                self.config["student_encoder"]["split_relevance_head"] = value
                with self.assertRaisesRegex(ValueError, "split_relevance_head.*boolean"):
                    neural.prepare(self.config)

    def test_split_layout_identity_and_legacy_incremental_compatibility(self):
        self.roberta_checkpoint()
        self.config["student_encoder"].update(training_mode="full", max_steps=1)
        artifact, _ = self.fit()
        self.assertFalse(artifact["encoder"]["split_relevance_head"])
        legacy = copy.deepcopy(artifact)
        del legacy["encoder"]["split_relevance_head"]
        self.assertEqual(neural._identity(artifact), neural._identity(legacy))
        changed = copy.deepcopy(artifact)
        changed["encoder"]["split_relevance_head"] = True
        self.assertNotEqual(neural._identity(artifact), neural._identity(changed))
        before = student.predict(artifact, self.items)
        neural._RUNTIME = None
        np.testing.assert_allclose(student.predict(legacy, self.items), before, atol=1e-6)
        _, metrics = self.fit(prior=legacy)
        self.assertTrue(metrics["warm_started"])
        self.config["student_encoder"]["split_relevance_head"] = True
        with self.assertRaisesRegex(ValueError, "split.*train from scratch"):
            self.fit(prior=legacy)
        split_artifact, _ = self.fit()
        self.config["student_encoder"]["split_relevance_head"] = False
        with self.assertRaisesRegex(ValueError, "split.*train from scratch"):
            self.fit(prior=split_artifact)

    def test_roberta_ignores_unused_pooler_but_rejects_other_unexpected_weights(self):
        self.roberta_checkpoint(safe_serialization=False)
        filename = self.source / "pytorch_model.bin"
        state = torch.load(filename, weights_only=True)
        state.update({
            "roberta.pooler.dense.weight": torch.zeros(32, 32),
            "roberta.pooler.dense.bias": torch.zeros(32),
        })
        torch.save(state, filename)
        self.config["student_encoder"]["training_mode"] = "full"
        neural._load(neural.prepare(self.config), {"rank": 2, "alpha": 4, "dropout": 0.})
        state["unrelated.weight"] = torch.ones(1)
        torch.save(state, filename)
        with self.assertRaisesRegex(ValueError, "encoder and head must match"):
            neural._load(neural.prepare(self.config), {"rank": 2, "alpha": 4, "dropout": 0.})

    def test_incremental_cannot_switch_between_lora_and_full_finetuning(self):
        artifact, _ = self.fit()
        self.config["student_encoder"]["training_mode"] = "full"
        with self.assertRaisesRegex(ValueError, "training mode"):
            self.fit(prior=artifact)

    def test_full_deberta_finetuning_preserves_pretrained_sentiment(self):
        original = DebertaV2ForSequenceClassification(DebertaV2Config(
            vocab_size=32, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=64,
            pad_token_id=1, num_labels=3,
            id2label={0: "Negative", 1: "Neutral", 2: "Positive"},
        ))
        original.save_pretrained(self.source)
        self.config["student_encoder"].update(training_mode="full", input_order="document_target", max_steps=1)
        loaded, _, _ = neural._load(neural.prepare(self.config), {"rank": 2, "alpha": 4, "dropout": 0.})
        torch.testing.assert_close(loaded.classifier.weight[:3], original.classifier.weight)
        torch.testing.assert_close(loaded.pooler.dense.weight, original.pooler.dense.weight)
        artifact, metrics = self.fit()
        self.assertFalse(metrics["base_encoder_frozen"])
        self.assertEqual(artifact["encoder"]["input_order"], "document_target")
        before = student.predict(artifact, self.items)
        neural._RUNTIME = None
        np.testing.assert_allclose(student.predict(artifact, self.items), before, atol=1e-6)

    def test_finetuning_records_warmup_and_rejects_invalid_ratios(self):
        self.config["student_encoder"].update(warmup_ratio=.25, max_steps=2)
        artifact, metrics = self.fit()
        self.assertEqual(artifact["training"]["warmup_ratio"], .25)
        self.assertEqual(metrics["warmup_ratio"], .25)
        for value in (-.1, 1., True, "0.1", float("nan")):
            with self.subTest(warmup_ratio=value), self.assertRaisesRegex(ValueError, "warmup_ratio"):
                self.config["student_encoder"]["warmup_ratio"] = value
                self.fit()

    def test_single_step_budget_with_warmup_updates_backbone(self):
        original = self.roberta_checkpoint()
        self.config["student_encoder"].update(training_mode="full", warmup_ratio=.1, max_steps=1)
        artifact, metrics = self.fit()
        self.assertEqual(metrics["iterations"], 1)
        self.assertEqual(metrics["warmup_steps"], 0)
        self.assertEqual(artifact["training"]["warmup_steps"], 0)
        self.assertFalse(np.array_equal(
            artifact["state"]["roberta.embeddings.word_embeddings.weight"],
            original.roberta.embeddings.word_embeddings.weight.detach().numpy(),
        ))

    def test_training_reload_and_incremental_snapshots(self):
        artifact, metrics = self.fit()
        self.assertEqual(metrics["iterations"], 3)
        self.assertIn("Story relevance", metrics["training_method"])
        self.assertIn("comment joint", metrics["training_method"])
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
        input_types = []
        original_batch = neural._batch

        def record_batch(*args, **kwargs):
            input_types.append(kwargs.get("input_type", "comment"))
            return original_batch(*args, **kwargs)

        with patch.object(neural, "_batch", side_effect=record_batch):
            updated, incremental = self.fit(prior=artifact)
        self.assertEqual(set(input_types), {"story", "comment"})
        self.assertTrue(incremental["warm_started"])
        for name, values in old_state.items():
            np.testing.assert_array_equal(artifact["state"][name], values)
        self.assertTrue(any(not np.array_equal(old_state[name], updated["state"][name]) for name in old_state))
        np.testing.assert_allclose(student.predict(artifact, self.items), before, atol=1e-6)

    def test_fit_precomputes_balancing_and_passes_weights_to_both_tasks(self):
        seen_weights = {"comment": [], "story": []}
        original_loss, original_story_loss = neural._loss, neural._story_loss

        def record_comment(*args, **kwargs):
            seen_weights["comment"].append(kwargs.get("sample_weights"))
            return original_loss(*args, **kwargs)

        def record_story(*args, **kwargs):
            seen_weights["story"].append(kwargs.get("sample_weights"))
            return original_story_loss(*args, **kwargs)

        with (patch.object(neural, "_comment_balancing", wraps=neural._comment_balancing) as comment_balancing,
              patch.object(neural, "_story_balancing", wraps=neural._story_balancing) as story_balancing,
              patch.object(neural, "_loss", side_effect=record_comment),
              patch.object(neural, "_story_loss", side_effect=record_story)):
            artifact, metrics = self.fit()
        comment_balancing.assert_called_once()
        story_balancing.assert_called_once()
        for task in ("comment", "story"):
            self.assertTrue(seen_weights[task])
            self.assertTrue(all(weights is not None for weights in seen_weights[task]))
        for metadata in (artifact["training"], metrics):
            self.assertTrue(metadata["class_balanced"])
            self.assertTrue(metadata["story_class_balanced"])
            self.assertFalse(metadata["balance_comment_relevance"])
            self.assertEqual(len(metadata["comment_class_weights"]), 4)
            self.assertTrue(np.isfinite(metadata["comment_class_weights"]).all())
            self.assertTrue(np.isfinite(metadata["story_positive_weight"]))
        changed = copy.deepcopy(artifact)
        changed["training"]["story_positive_weight"] += 1
        self.assertNotEqual(neural._identity(artifact), neural._identity(changed))

    def test_comment_relevance_balancing_passes_train_weights_to_both_tasks(self):
        self.config["student_encoder"]["balance_comment_relevance"] = True
        self.story_targets = np.eye(6, dtype=np.float32)[[4, 5, 5]]
        seen = {"comment": 0, "story": 0}
        expected_classes = np.asarray([.5, 1., .5, 3.])
        original_comment, original_story = neural._loss, neural._story_loss

        def record_comment(logits, expected, *args, **kwargs):
            targets = expected.detach().cpu().numpy()
            labels = np.where(targets[:, 3] >= .5, 3, targets[:, :3].argmax(axis=1))
            np.testing.assert_array_equal(kwargs["sample_weights"].detach().cpu().numpy(), expected_classes[labels])
            seen["comment"] += len(expected)
            return original_comment(logits, expected, *args, **kwargs)

        def record_story(logits, expected, *args, **kwargs):
            weights = np.where(expected.detach().cpu().numpy() < .5, 1.5, .75)
            np.testing.assert_array_equal(kwargs["sample_weights"].detach().cpu().numpy(), weights)
            seen["story"] += len(expected)
            return original_story(logits, expected, *args, **kwargs)

        with (patch.object(neural, "_comment_balancing", wraps=neural._comment_balancing) as comment_balancing,
              patch.object(neural, "_story_balancing", wraps=neural._story_balancing) as story_balancing,
              patch.object(neural, "_loss", side_effect=record_comment),
              patch.object(neural, "_story_loss", side_effect=record_story)):
            artifact, metrics = self.fit()
        comment_balancing.assert_called_once()
        self.assertIs(comment_balancing.call_args.kwargs["balance_relevance"], True)
        story_balancing.assert_called_once()
        self.assertEqual(seen, {"comment": len(self.items), "story": len(self.stories)})
        for metadata in (artifact["training"], metrics):
            self.assertTrue(metadata["balance_comment_relevance"])
            np.testing.assert_array_equal(metadata["comment_class_weights"], expected_classes)
            self.assertEqual(metadata["story_positive_weight"], 2.)

    def test_comment_relevance_balancing_flag_requires_a_boolean(self):
        for value in (None, 0, 1, "false", [], {}):
            with self.subTest(balance_comment_relevance=value):
                self.config["student_encoder"]["balance_comment_relevance"] = value
                with (patch.object(neural, "_load", side_effect=AssertionError("must validate before loading")),
                      self.assertRaisesRegex(ValueError, "balance_comment_relevance.*boolean")):
                    self.fit()

    def test_comment_relevance_balancing_false_preserves_default_updates_exactly(self):
        self.config["student_encoder"]["max_steps"] = 2
        baseline, baseline_metrics = self.fit()
        self.config["student_encoder"]["balance_comment_relevance"] = False
        explicit, explicit_metrics = self.fit()
        self.assertEqual(explicit_metrics["objective"], baseline_metrics["objective"])
        self.assertEqual(set(explicit["state"]), set(baseline["state"]))
        for name in baseline["state"]:
            np.testing.assert_array_equal(explicit["state"][name], baseline["state"][name])

    def test_story_balancing_can_be_disabled_without_changing_comment_balancing(self):
        self.config["student_encoder"]["story_class_balanced"] = False
        story_weights = []
        original_loss = neural._story_loss

        def record_story(*args, **kwargs):
            story_weights.append(kwargs["sample_weights"].detach().cpu().numpy())
            return original_loss(*args, **kwargs)

        with (patch.object(neural, "_comment_balancing", wraps=neural._comment_balancing) as comment_balancing,
              patch.object(neural, "_story_balancing", side_effect=AssertionError("balancing is disabled")),
              patch.object(neural, "_story_loss", side_effect=record_story)):
            artifact, metrics = self.fit()
        comment_balancing.assert_called_once()
        self.assertTrue(story_weights)
        for weights in story_weights:
            np.testing.assert_array_equal(weights, np.ones_like(weights))
        expected_comment_weights = neural._comment_balancing(neural._training_targets(self.items, self.targets))[1]
        for metadata in (artifact["training"], metrics):
            self.assertTrue(metadata["class_balanced"])
            self.assertFalse(metadata["story_class_balanced"])
            self.assertEqual(metadata["story_positive_weight"], 1.)
            np.testing.assert_array_equal(metadata["comment_class_weights"], expected_comment_weights)
        self.story_targets[:] = [0, 0, 0, 0, 0, 1]
        _, metrics = self.fit()
        self.assertFalse(metrics["story_class_balanced"])

    def test_story_balancing_flag_requires_a_boolean(self):
        for value in (None, 0, 1, "false", []):
            with self.subTest(story_class_balanced=value):
                self.config["student_encoder"]["story_class_balanced"] = value
                with self.assertRaisesRegex(ValueError, "story_class_balanced.*boolean"):
                    self.fit()

    def test_story_task_fraction_rejects_invalid_values_before_loading(self):
        for value in (-.1, 0, 1, 1.1, True, False, ".2", float("nan"),
                      float("inf"), float("-inf"), [], {}):
            with self.subTest(story_task_fraction=value):
                self.config["student_encoder"]["story_task_fraction"] = value
                with (patch.object(neural, "_load", side_effect=AssertionError("must validate before loading")),
                      self.assertRaisesRegex(ValueError, "story_task_fraction")):
                    self.fit()

    def test_story_task_fraction_metadata_records_requested_weights_and_scales(self):
        self.config["student_encoder"]["max_steps"] = 1
        for copies in (1, 2):
            for fraction in (None, .2, .8):
                with self.subTest(comment_copies=copies, story_task_fraction=fraction):
                    self.config["student_encoder"]["story_task_fraction"] = fraction
                    checkpoints = []
                    items, targets = self.items * copies, np.tile(self.targets, (copies, 1))
                    artifact, metrics = student.fit(
                        items, targets, "encoder", self.config, stories=self.stories,
                        story_targets=self.story_targets,
                        on_epoch=lambda artifact, metrics: checkpoints.append((artifact, metrics)),
                    )
                    counts = {"comment": len(items), "story": len(self.stories)}
                    total = sum(counts.values())
                    weights = ({"comment": counts["comment"] / total, "story": counts["story"] / total}
                               if fraction is None else {"comment": 1 - fraction, "story": fraction})
                    metadata_records = (artifact["training"], metrics, checkpoints[0][0]["training"], checkpoints[0][1])
                    for metadata in metadata_records:
                        self.assertEqual(metadata["story_task_fraction"], fraction)
                        self.assertEqual(set(metadata["task_loss_weights"]), {"comment", "story"})
                        self.assertEqual(set(metadata["task_loss_scales"]), {"comment", "story"})
                        for task in counts:
                            self.assertAlmostEqual(metadata["task_loss_weights"][task], weights[task])
                            expected_scale = 1. if fraction is None else weights[task] * total / counts[task]
                            self.assertAlmostEqual(metadata["task_loss_scales"][task], expected_scale)
                        self.assertTrue(metadata["class_balanced"])
                        self.assertTrue(metadata["story_class_balanced"])

    def test_story_task_fraction_scales_loss_gradients_and_preserves_accumulation(self):
        original_comment, original_story = neural._loss, neural._story_loss
        total = len(self.items) + len(self.stories)
        order = np.random.default_rng(self.config["student_encoder"]["seed"]).permutation(total)
        for fraction in (None, .2):
            for batch_size, accumulation in ((2, 2), (4, 1)):
                with self.subTest(story_task_fraction=fraction, batch_size=batch_size, accumulation=accumulation):
                    self.config["student_encoder"].update(
                        story_task_fraction=fraction, batch_size=batch_size, gradient_accumulation=accumulation,
                    )
                    observed = []

                    def record_loss(task, function):
                        def record(*args, **kwargs):
                            loss = function(*args, **kwargs)
                            loss.retain_grad()
                            observed.append((task, loss))
                            return loss
                        return record

                    with (patch.object(neural, "_loss", side_effect=record_loss("comment", original_comment)),
                          patch.object(neural, "_story_loss", side_effect=record_loss("story", original_story))):
                        _, metrics = self.fit()
                    scales = ({"comment": 1., "story": 1.} if fraction is None else
                              {"comment": (1 - fraction) * total / len(self.items),
                               "story": fraction * total / len(self.stories)})
                    expected, batch_losses = [], []
                    for start in range(0, total, batch_size):
                        selected = order[start:start + batch_size]
                        group_start = start // (batch_size * accumulation) * batch_size * accumulation
                        group_items = min(batch_size * accumulation, total - group_start)
                        comments = int(np.sum(selected < len(self.items)))
                        batch_loss = 0.
                        for task, size in (("comment", comments), ("story", len(selected) - comments)):
                            if size:
                                observed_task, loss = observed[len(expected)]
                                self.assertEqual(observed_task, task)
                                # Inspect the raw loss gradient, including the last partial accumulation group.
                                self.assertAlmostEqual(float(loss.grad), scales[task] * size / group_items, places=6)
                                batch_loss += float(loss.detach()) * scales[task] * size / len(selected)
                                expected.append(task)
                        batch_losses.append(batch_loss)
                    self.assertEqual(len(observed), len(expected))
                    self.assertEqual(metrics["iterations"], 3)
                    self.assertAlmostEqual(metrics["objective"], float(np.mean(batch_losses)), places=6)

    def test_story_task_fraction_none_preserves_default_updates_exactly(self):
        self.config["student_encoder"]["max_steps"] = 2
        baseline, baseline_metrics = self.fit()
        self.config["student_encoder"]["story_task_fraction"] = None
        explicit, explicit_metrics = self.fit()
        self.assertEqual(explicit_metrics["objective"], baseline_metrics["objective"])
        self.assertEqual(set(explicit["state"]), set(baseline["state"]))
        for name in baseline["state"]:
            np.testing.assert_array_equal(explicit["state"][name], baseline["state"][name])

    def test_story_predictions_share_the_comment_artifact_and_runtime(self):
        artifact, _ = self.fit()
        live = neural._RUNTIME[1]
        stories = [
            {"id": "story-a", "title": "ChatGPT news", "description": "ChatGPT is good", "content_hash": "hash-a"},
            {"story_id": "story-b", "story_title": "weather", "text": "other weather news"},
        ]
        records = student.predict_stories(artifact, stories)
        self.assertIs(neural._RUNTIME[1], live)
        self.assertEqual([record["story_id"] for record in records], ["story-a", "story-b"])
        self.assertEqual(records[0]["content_hash"], "hash-a")
        self.assertNotIn("content_hash", records[1])
        for record in records:
            self.assertNotIn("score", record)
            self.assertEqual(len(record["probabilities"]), 2)
            self.assertAlmostEqual(sum(record["probabilities"]), 1, places=6)
            self.assertEqual(record["relevance"], record["probabilities"][0])
            self.assertEqual(record["relevant"], record["probabilities"][0] > .5)
        self.assertEqual(student.predict(artifact, self.items).shape, (len(self.items), 6))
        self.assertIs(neural._RUNTIME[1], live)

    def test_fit_requires_nonempty_story_targets_and_two_records_per_level(self):
        with self.assertRaisesRegex(ValueError, "stor"):
            student.fit(self.items, self.targets, "encoder", self.config)
        with self.assertRaisesRegex(ValueError, "stor"):
            student.fit(self.items, self.targets, "encoder", self.config, prior={"kind": "encoder"})
        with self.assertRaisesRegex(ValueError, "stor"):
            student.fit(self.items, self.targets, "encoder", self.config,
                        stories=[], story_targets=[])
        with self.assertRaisesRegex(ValueError, "two train records per level"):
            student.fit(self.items[:1], self.targets[:1], "encoder", self.config,
                        stories=self.stories, story_targets=self.story_targets)
        with self.assertRaisesRegex(ValueError, "two train records per level"):
            student.fit(self.items, self.targets, "encoder", self.config,
                        stories=self.stories[:1], story_targets=self.story_targets[:1])
        with self.assertRaisesRegex(ValueError, "one teacher distribution per story"):
            student.fit(self.items, self.targets, "encoder", self.config,
                        stories=self.stories, story_targets=self.story_targets[:1])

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
        artifact, metrics = self.fit()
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
        artifact, _ = self.fit()
        changed = copy.deepcopy(self.config)
        changed["entity"] = "Other entity"
        with self.assertRaisesRegex(ValueError, "train from scratch"):
            student.fit(self.items, self.targets, "encoder", changed, prior=artifact,
                            stories=self.stories, story_targets=self.story_targets)
        changed_base = copy.deepcopy(self.config)
        changed_base["student_encoder"]["model_weights"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "train from scratch"):
            student.fit(self.items, self.targets, "encoder", changed_base, prior=artifact,
                            stories=self.stories, story_targets=self.story_targets)
        with self.assertRaisesRegex(ValueError, "supported student kind"):
            student.fit(self.items, self.targets, "hard_label", self.config,
                            stories=self.stories, story_targets=self.story_targets)

    def test_explicit_step_budget_is_recorded(self):
        self.config["student_encoder"].update(epochs=3, max_steps=1)
        artifact, metrics = self.fit()
        self.assertEqual(metrics["iterations"], 1)
        self.assertEqual(artifact["training"]["max_steps"], 1)
        self.assertEqual(artifact["training"]["epochs_requested"], 3)
        self.assertEqual(artifact["training"]["epochs_completed"], 0)

    def test_epoch_callbacks_can_validate_immutable_snapshots(self):
        self.config["student_encoder"]["epochs"] = 2
        checkpoints = []

        def save_epoch(artifact, metrics):
            checkpoints.append((artifact, student.predict(artifact, self.items), metrics))

        final, _ = self.fit(on_epoch=save_epoch)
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
            artifact, metrics = self.fit()
        self.assertEqual(metrics["amp_dtype"], "bfloat16")
        self.assertTrue(artifact["training"]["gradient_checkpointing"])
        self.assertTrue(all(parameter.dtype == torch.float32 for parameter in neural._RUNTIME[1].parameters()))
        moments = [value for state in optimizers[0].state.values() for name, value in state.items()
                   if name in {"exp_avg", "exp_avg_sq"}]
        self.assertTrue(moments)
        self.assertTrue(all(value.dtype == torch.float32 for value in moments))

    def test_head_only_training_disables_lora(self):
        self.config["student_encoder"]["train_lora"] = False
        _, metrics = self.fit()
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
            self.fit()


if __name__ == "__main__":
    unittest.main()
