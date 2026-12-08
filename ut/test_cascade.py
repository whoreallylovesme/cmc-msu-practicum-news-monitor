"""Offline cascade contracts using freshly initialized, tiny CPU encoders only."""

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
    DebertaV2Config, DebertaV2ForSequenceClassification,
    ModernBertConfig, ModernBertForSequenceClassification, PreTrainedTokenizerFast,
    RobertaConfig, RobertaForSequenceClassification,
)


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime" / "ml"))
sys.path.insert(0, str(ROOT))

import neural
import student


class CascadeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        vocabulary = {word: index for index, word in enumerate(
            "[UNK] [PAD] [CLS] [SEP] [MASK] Kubernetes K8s good bad other news".split()
        )}
        tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]",
            special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
        )
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]",
            cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]",
        )
        torch.manual_seed(7)
        self.models = {
            "relevance": ModernBertForSequenceClassification(ModernBertConfig(
                vocab_size=len(vocabulary), hidden_size=16, intermediate_size=32,
                num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=128,
                local_attention=8, global_attn_every_n_layers=1, reference_compile=False,
                pad_token_id=1, cls_token_id=2, sep_token_id=3, classifier_pooling="mean",
                id2label={0: "entailment", 1: "not_entailment"},
                label2id={"entailment": 0, "not_entailment": 1},
            )),
            "sentiment": DebertaV2ForSequenceClassification(DebertaV2Config(
                vocab_size=len(vocabulary), hidden_size=16, intermediate_size=32,
                num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=128,
                pad_token_id=1, type_vocab_size=0, hidden_dropout_prob=0.,
                attention_probs_dropout_prob=0., pooler_dropout=0.,
                id2label={0: "Negative", 1: "Neutral", 2: "Positive"},
                label2id={"Negative": 0, "Neutral": 1, "Positive": 2},
            )),
        }
        self.config = {"architecture": "cascade", "entity": "Kubernetes", "aliases": ["K8s"]}
        for role, model in self.models.items():
            source = self.root / role
            model.save_pretrained(source)
            tokenizer.save_pretrained(source)
            self.config["student_" + role] = {
                "model_weights": {"path": str(source), "is_local": True},
                "cache_dir": str(self.root / "cache"), "device": "cpu", "dtype": "float32",
                "threads": 1, "batch_size": 2, "max_length": 32, "max_steps": 2,
                "epochs": 1, "incremental_epochs": 1, "gradient_accumulation": 1,
                "learning_rate": .001, "head_learning_rate": .001,
                "lora_rank": 2, "lora_alpha": 4, "lora_dropout": 0.,
            }
        self.items = [
            {"id": str(i), "story_id": str(i % 2), "text": text,
             "story_title": "Kubernetes news", "parent_text": "K8s"}
            for i, text in enumerate(["Kubernetes bad", "K8s news", "Kubernetes good", "other news"])
        ]
        self.targets = np.eye(6, dtype=np.float32)[[0, 2, 4, 5]]
        self.stories = [{"id": "s1", "title": "Kubernetes"}, {"id": "s2", "title": "other"}]
        self.story_targets = np.eye(6, dtype=np.float32)[[2, 5]]
        self.network = patch("requests.get", side_effect=AssertionError("Offline test attempted HTTP"))
        self.network.start()
        self.addCleanup(self.network.stop)
        self.addCleanup(setattr, neural, "_RUNTIME", None)
        self.addCleanup(self.clear_cache)

    def clear_cache(self):
        if "cascade" in sys.modules:
            sys.modules["cascade"].clear_cache()

    def fit(self, prior=None, **kwargs):
        return student.fit(
            self.items, self.targets, "encoder", self.config, prior=prior,
            stories=self.stories, story_targets=self.story_targets, **kwargs,
        )

    def test_role_loader_preserves_pretrained_heads_and_logits(self):
        for role, original in self.models.items():
            with self.subTest(role=role):
                bundle = neural.prepare({"student_encoder": self.config["student_" + role]})
                bundle["training_mode"] = "lora" if role == "relevance" else "full"
                loaded, tokenizer, device = neural._load(
                    bundle, {"rank": 2, "alpha": 4, "dropout": 0.}, role=role,
                )
                original.eval()
                loaded.eval()
                batch = tokenizer(["Kubernetes bad"], return_tensors="pt", return_token_type_ids=False)
                with torch.inference_mode():
                    # FP32 CPU kernels may round slightly differently after loading;
                    # the actual pretrained head parameters are checked exactly below.
                    torch.testing.assert_close(loaded(**batch).logits, original(**batch).logits,
                                               rtol=1e-6, atol=1e-8)
                base = loaded.get_base_model() if hasattr(loaded, "peft_config") else loaded
                head = base.classifier
                if hasattr(head, "modules_to_save"):
                    head = head.modules_to_save["default"]
                torch.testing.assert_close(head.weight, original.classifier.weight, rtol=0, atol=0)
                self.assertEqual(base.config.id2label, original.config.id2label)
                self.assertEqual(base.config.label2id, original.config.label2id)
                self.assertEqual(head.out_features, 2 if role == "relevance" else 3)

    def test_auto_amp_is_portable_and_records_actual_precision(self):
        import cascade

        with patch.object(torch.cuda, "is_bf16_supported", return_value=True) as supported:
            self.assertEqual(cascade._amp_dtype("auto", "cuda", torch), "bfloat16")
            supported.assert_called_once()
        with patch.object(torch.cuda, "is_bf16_supported", return_value=False):
            self.assertIsNone(cascade._amp_dtype("auto", "cuda", torch))
        with patch.object(torch.cuda, "is_bf16_supported", side_effect=AssertionError("No CUDA on M3")):
            self.assertIsNone(cascade._amp_dtype("auto", "mps", torch))
            self.assertIsNone(cascade._amp_dtype("auto", "cpu", torch))
            self.assertIsNone(cascade._amp_dtype(None, "mps", torch))
        with self.assertRaisesRegex(ValueError, "autocast"):
            cascade._amp_dtype("bfloat16", "mps", torch)
        self.config["student_sentiment"]["amp_dtype"] = "auto"
        _, metrics = cascade.fit_role("sentiment", self.items, self.targets, self.config)
        self.assertEqual(metrics["requested_amp_dtype"], "auto")
        self.assertIsNone(metrics["amp_dtype"])

    @unittest.skipUnless(torch.backends.mps.is_available(), "Apple MPS is unavailable")
    def test_tiny_roles_train_and_predict_on_apple_mps(self):
        import cascade

        for role in self.models:
            self.config["student_" + role].update(
                device="mps", amp_dtype="auto", max_steps=1, gradient_checkpointing=True,
            )
        artifact, metrics = self.fit()
        for role in self.models:
            self.assertEqual(metrics["roles"][role]["device"], "mps")
            self.assertIsNone(metrics["roles"][role]["amp_dtype"])
            self.assertEqual(metrics["roles"][role]["optimizer_steps"], 1)
        probabilities = student.predict(artifact, self.items)
        self.assertEqual(probabilities.shape, (len(self.items), 6))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1., atol=1e-6)
        self.assertEqual(len(student.predict_stories(artifact, self.stories)), len(self.stories))
        cascade.clear_cache()

    def test_role_loader_rejects_wrong_label_order_and_reverse_map(self):
        for role, original in self.models.items():
            for reverse_map in (False, True):
                with self.subTest(role=role, reverse_map=reverse_map):
                    model = copy.deepcopy(original)
                    if reverse_map:
                        model.config.label2id = {name: 0 for name in model.config.label2id}
                    else:
                        labels = dict(model.config.id2label)
                        labels[0], labels[1] = labels[1], labels[0]
                        model.config.id2label = labels
                    model.save_pretrained(self.root / role)
                    bundle = neural.prepare({"student_encoder": self.config["student_" + role]})
                    with self.assertRaisesRegex(ValueError, "labels|mapping"):
                        neural._load(bundle, {"rank": 2, "alpha": 4, "dropout": 0.}, role=role)

    def test_alternative_deberta_nli_and_roberta_tone_preserve_heads(self):
        import cascade

        gate_config = copy.deepcopy(self.models["sentiment"].config)
        gate_config.id2label = {0: "entailment", 1: "not_entailment"}
        gate_config.label2id = {"entailment": 0, "not_entailment": 1}
        gate = DebertaV2ForSequenceClassification(gate_config)
        tone = RobertaForSequenceClassification(RobertaConfig(
            vocab_size=11, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, max_position_embeddings=128, pad_token_id=1,
            id2label={0: "negative", 1: "neutral", 2: "positive"},
            label2id={"negative": 0, "neutral": 1, "positive": 2},
        ))
        for role, model in (("relevance", gate), ("sentiment", tone)):
            model.save_pretrained(self.root / role)
            bundle = neural.prepare({"student_encoder": self.config["student_" + role]})
            bundle["training_mode"] = "lora" if role == "relevance" else "full"
            loaded, _, _ = neural._load(bundle, {"rank": 2, "alpha": 4, "dropout": 0.}, role=role)
            base = loaded.get_base_model() if role == "relevance" else loaded
            head = base.classifier.modules_to_save["default"] if role == "relevance" else base.classifier.out_proj
            original = model.classifier if role == "relevance" else model.classifier.out_proj
            torch.testing.assert_close(head.weight.detach().cpu(), original.weight, rtol=0, atol=0)
            self.assertEqual(base.num_labels, 2 if role == "relevance" else 3)
        artifact, _ = self.fit()
        self.assertEqual(student.predict(artifact, self.items).shape, (len(self.items), 6))
        self.assertEqual(len(student.predict_stories(artifact, self.stories)), len(self.stories))
        cascade.clear_cache()

    @unittest.skipUnless(torch.backends.mps.is_available(), "Apple MPS is unavailable")
    def test_tiny_alternative_roles_train_on_apple_mps(self):
        for role in self.models:
            self.config["student_" + role].update(
                device="mps", amp_dtype="auto", max_steps=1, gradient_checkpointing=True,
            )
        self.test_alternative_deberta_nli_and_roberta_tone_preserve_heads()

    def test_all_pretrained_role_heads_use_the_pretrained_learning_rate(self):
        import cascade

        original_load = neural._load
        for role in self.models:
            head_parameters = set()

            def load(*args, **kwargs):
                model, tokenizer, device = original_load(*args, **kwargs)
                head_parameters.update(id(parameter) for name, parameter in model.named_parameters()
                                       if parameter.requires_grad
                                       and {"head", "pooler", "classifier"} & set(name.split(".")))
                return model, tokenizer, device

            self.config["student_" + role].update(
                head_learning_rate=.1, pretrained_head_learning_rate=.00001,
            )
            with patch.object(neural, "_load", side_effect=load), patch.object(
                torch.optim, "AdamW", wraps=torch.optim.AdamW,
            ) as optimizer:
                _, metrics = cascade.fit_role(role, self.items, self.targets, self.config)
            self.assertTrue(head_parameters)
            for group in optimizer.call_args.args[0]:
                if any(id(parameter) in head_parameters for parameter in group["params"]):
                    self.assertEqual(group["lr"], .00001)
            self.assertEqual(metrics["optimizer"]["head_learning_rate"], .00001)
            self.assertEqual(metrics["optimizer"]["requested_head_learning_rate"], .1)

    def test_role_loader_rejects_missing_or_mismatched_output(self):
        from safetensors.torch import load_file, save_file

        for role, original in self.models.items():
            for missing in (False, True):
                with self.subTest(role=role, missing=missing):
                    original.save_pretrained(self.root / role)
                    filename = self.root / role / "model.safetensors"
                    values = load_file(str(filename))
                    if missing:
                        del values["classifier.weight"]
                    else:
                        values["classifier.weight"] = values["classifier.weight"][:1].contiguous()
                    save_file(values, str(filename), metadata={"format": "pt"})
                    bundle = neural.prepare({"student_encoder": self.config["student_" + role]})
                    with self.assertRaisesRegex(ValueError, "pretrained|match"):
                        neural._load(bundle, {"rank": 2, "alpha": 4, "dropout": 0.}, role=role)

    def test_composition_is_exact_soft_six_slot_for_all_rows(self):
        import cascade

        gate = np.asarray([[.8, .2], [.1, .9]])
        tone = np.asarray([[.2, .3, .5], [.6, .3, .1]])
        actual = cascade.compose(gate, tone)
        np.testing.assert_allclose(actual, [[.16, 0, .24, 0, .4, .2], [.06, 0, .03, 0, .01, .9]])
        np.testing.assert_allclose(actual.sum(axis=1), 1)
        self.assertEqual(cascade.compose(np.empty((0, 2)), np.empty((0, 3))).shape, (0, 6))
        for bad_gate, bad_tone in ((gate[:, :1], tone), (gate, tone[:1]), (gate * np.nan, tone),
                                   (np.log(gate), tone), (gate * 2, tone), (gate * 0, tone)):
            with self.assertRaises(ValueError):
                cascade.compose(bad_gate, bad_tone)

    def test_role_input_document_first_current_comment_and_aliases(self):
        import cascade

        class TokenizerSpy:
            def __call__(self, first, second, **kwargs):
                self.first, self.second, self.kwargs = first, second, kwargs
                return {"input_ids": torch.ones((len(first), 2), dtype=torch.long)}

        tokenizer = TokenizerSpy()
        for role in self.models:
            cascade._batch(tokenizer, self.items, self.config, {"max_length": 32}, "cpu", role, "comment")
            self.assertTrue(tokenizer.first[0].startswith("CURRENT COMMENT"))
            self.assertIn("context only", tokenizer.first[0])
            expected = ("The current comment refers to Kubernetes (K8s)." if role == "relevance"
                        else "Kubernetes (K8s)")
            self.assertEqual(tokenizer.second, [expected] * len(self.items))
            self.assertNotIn("\n", tokenizer.second[0])
            self.assertNotIn("Target entity:", tokenizer.second[0])
            self.assertNotIn("Aliases:", tokenizer.second[0])
            self.assertEqual(tokenizer.kwargs["truncation"], "only_first")
            overridden = [{**self.items[0], "entity": "Terraform"},
                          {**self.items[1], "entity": " kubernetes "}]
            cascade._batch(tokenizer, overridden, self.config, {"max_length": 32}, "cpu", role, "comment")
            phrases = ["Terraform", "kubernetes (K8s)"]
            self.assertEqual(tokenizer.second, [f"The current comment refers to {phrase}."
                                               if role == "relevance" else phrase for phrase in phrases])
            with self.assertRaisesRegex(ValueError, "target entity"):
                cascade._batch(tokenizer, [{**self.items[0], "entity": " "}], self.config,
                               {"max_length": 32}, "cpu", role, "comment")
        cascade._batch(tokenizer, self.stories, self.config, {"max_length": 32}, "cpu", "relevance", "story")
        self.assertEqual(tokenizer.second, ["The story is about Kubernetes (K8s)."] * len(self.stories))
        with self.assertRaisesRegex(ValueError, "sentiment.*stor"):
            cascade._batch(tokenizer, self.stories, self.config, {"max_length": 32}, "cpu", "sentiment", "story")
        neural._batch(tokenizer, self.items, "Kubernetes", ["K8s"], {"max_length": 32}, "cpu")
        self.assertEqual(tokenizer.first, ["Target entity: Kubernetes\nAliases: K8s"] * len(self.items))
        self.assertTrue(tokenizer.second[0].startswith("Input type: comment\nComment:\n"))

    def test_tone_filters_teacher_relevance_and_normalizes_conditional_targets(self):
        import cascade

        self.targets = np.asarray([[1, 1, 2, 0, 0, 1], [0, 0, 0, 1, 1, 0],
                                   [0, 0, 0, 0, 0, 2], [0, 0, 1, 0, 0, 1]], dtype=np.float32)
        seen, expected = [], []
        original_batch, original_loss = cascade._batch, cascade._loss

        def batch(tokenizer, items, *args, **kwargs):
            seen.extend(item["id"] for item in items)
            return original_batch(tokenizer, items, *args, **kwargs)

        def loss(role, logits, targets, *args, **kwargs):
            expected.extend(targets.detach().cpu().numpy().tolist())
            return original_loss(role, logits, targets, *args, **kwargs)

        with patch.object(cascade, "_batch", side_effect=batch), patch.object(cascade, "_loss", side_effect=loss):
            artifact, metrics = cascade.fit_role("sentiment", self.items, self.targets, self.config)
        self.assertEqual(set(seen), {"0", "1"})
        np.testing.assert_allclose(sorted(expected), sorted([[.5, .5, 0], [0, 0, 1]]))
        self.assertEqual(metrics["comment_training_examples"], 2)
        self.assertEqual(metrics["story_training_examples"], 0)
        self.assertEqual(metrics["teacher_relevant_comments"], 2)
        self.assertEqual(artifact["encoder"]["training_mode"], "full")
        with self.assertRaisesRegex(ValueError, "sentiment.*stor"):
            cascade.fit_role("sentiment", self.items, self.targets, self.config, stories=self.stories)

    def test_gate_uses_all_comments_and_stories_and_only_binary_weights(self):
        import cascade

        seen, expected = [], []
        original_batch, original_loss = cascade._batch, cascade._loss

        def batch(tokenizer, items, *args, **kwargs):
            seen.extend(item["id"] for item in items)
            return original_batch(tokenizer, items, *args, **kwargs)

        def loss(role, logits, targets, *args, **kwargs):
            self.assertEqual(role, "relevance")
            self.assertEqual(targets.shape[1], 2)
            expected.extend(targets.detach().cpu().numpy().tolist())
            return original_loss(role, logits, targets, *args, **kwargs)

        self.config["student_relevance"]["max_steps"] = 4
        with patch.object(cascade, "_batch", side_effect=batch), patch.object(cascade, "_loss", side_effect=loss):
            _, metrics = cascade.fit_role(
                "relevance", self.items, self.targets, self.config,
                stories=self.stories, story_targets=self.story_targets,
            )
        self.assertEqual(set(seen), {"0", "1", "2", "3", "s1", "s2"})
        self.assertEqual(metrics["comment_training_examples"], 4)
        self.assertEqual(metrics["story_training_examples"], 2)
        self.assertEqual(metrics["class_counts"], {"comment": [3, 1], "story": [1, 1]})
        self.assertEqual(len(metrics["class_weights"]["comment"]), 2)
        np.testing.assert_allclose(sorted(expected), sorted([[1, 0]] * 4 + [[0, 1]] * 2))

    def test_root_dispatch_reload_metadata_and_two_cached_roles(self):
        import cascade

        artifact, metrics = self.fit()
        self.assertEqual((artifact["kind"], artifact["architecture"], artifact["format_version"]),
                         ("encoder", "cascade", 4))
        self.assertEqual(set(artifact["roles"]), {"relevance", "sentiment"})
        self.assertEqual(metrics["checkpoint_bytes"], sum(
            value.nbytes for role in artifact["roles"].values() for value in role["state"].values()
        ))
        for role in artifact["roles"].values():
            self.assertTrue(all(isinstance(value, np.ndarray) for value in role["state"].values()))
            self.assertGreater(role["optimization"]["total_parameters"], 0)
            self.assertEqual(role["optimization"]["optimizer_steps"], 2)
        self.assertTrue(any("lora_" in name for name in artifact["roles"]["relevance"]["state"]))
        self.assertFalse(any("lora_" in name for name in artifact["roles"]["sentiment"]["state"]))
        cascade.clear_cache()
        with patch.object(neural, "_load", wraps=neural._load) as load:
            before = student.predict(artifact, self.items)
            student.predict(artifact, self.items[:1])
            student.predict_stories(artifact, self.stories)
            self.assertEqual(load.call_count, 2)
        self.assertEqual(len(cascade._RUNTIME), 2)
        restored = pickle.loads(pickle.dumps(artifact))
        cascade.clear_cache()
        np.testing.assert_allclose(student.predict(restored, self.items), before, atol=1e-6)
        np.testing.assert_allclose(before.sum(axis=1), 1, atol=1e-6)
        np.testing.assert_array_equal(before[:, [1, 3]], 0)
        self.assertNotIn("training_history", artifact)
        self.assertNotIn("story_training", artifact)

    def test_stories_never_load_or_call_tone_and_have_no_score(self):
        import cascade

        artifact, _ = self.fit()
        cascade.clear_cache()
        with patch.object(cascade, "predict_role", wraps=cascade.predict_role) as predict:
            predictions = student.predict_stories(artifact, self.stories)
        self.assertEqual([call.args[0]["role"] for call in predict.call_args_list], ["relevance"])
        self.assertEqual(set(cascade._RUNTIME), {"relevance"})
        self.assertTrue(all("score" not in prediction for prediction in predictions))

    def test_cache_evicts_both_roles_when_root_changes(self):
        import cascade

        first, _ = self.fit()
        student.predict(first, self.items)
        second = copy.deepcopy(first)
        second["roles"]["sentiment"]["encoder"]["max_length"] = 31
        with patch.object(neural, "_load", wraps=neural._load) as load:
            student.predict_stories(second, self.stories)
            self.assertEqual(set(cascade._RUNTIME), {"relevance"})
            student.predict(second, self.items)
            self.assertEqual(load.call_count, 2)
            student.predict(first, self.items)
            self.assertEqual(load.call_count, 4)

    def test_incremental_is_immutable_and_no_relevant_comments_retains_tone(self):
        import cascade

        artifact, _ = self.fit()
        old = pickle.dumps(artifact)
        self.targets = np.eye(6, dtype=np.float32)[[5] * len(self.items)]
        updated, metrics = self.fit(prior=artifact)
        self.assertEqual(pickle.dumps(artifact), old)
        self.assertIs(updated["roles"]["sentiment"], artifact["roles"]["sentiment"])
        self.assertTrue(metrics["roles"]["sentiment"]["skipped"])
        self.assertEqual(metrics["roles"]["sentiment"]["comment_training_examples"], 0)
        self.assertTrue(metrics["roles"]["sentiment"]["warm_started"])
        self.assertEqual(metrics["roles"]["sentiment"]["epochs_completed"], 0)
        self.assertIsNone(metrics["roles"]["sentiment"]["objective"])
        with patch.object(neural, "_load", side_effect=AssertionError("Must fail before loading")):
            with self.assertRaisesRegex(ValueError, "relevant"):
                cascade.fit_role("sentiment", self.items, self.targets, self.config)

    def test_role_epoch_callback_is_predictable_and_root_callback_is_rejected(self):
        import cascade

        for role, width in (("relevance", 2), ("sentiment", 3)):
            snapshots = []
            self.config["student_" + role].update(epochs=2, max_steps=None)

            def callback(artifact, metrics):
                probabilities = cascade.predict_role(artifact, self.items, "comment")
                self.assertEqual(probabilities.shape, (len(self.items), width))
                np.testing.assert_allclose(probabilities.sum(axis=1), 1)
                self.assertTrue((probabilities >= 0).all())
                self.assertEqual(metrics["role"], role)
                snapshots.append((pickle.dumps(artifact), metrics["epoch"]))

            artifact, _ = cascade.fit_role(role, self.items, self.targets, self.config, on_epoch=callback)
            self.assertEqual([epoch for _, epoch in snapshots], [1, 2])
            np.testing.assert_equal(pickle.loads(snapshots[-1][0])["state"], artifact["state"])
        with self.assertRaisesRegex(ValueError, "fit_role|on_epoch"):
            self.fit(on_epoch=lambda *_: None)

    def test_incompatible_prior_requires_from_scratch(self):
        import cascade

        artifact, _ = self.fit()
        for field in ("aliases", "input_format", "format_version"):
            changed = copy.deepcopy(artifact["roles"]["sentiment"])
            changed[field] = ["different"] if field == "aliases" else "different"
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "from scratch"):
                cascade.fit_role("sentiment", self.items, self.targets, self.config, prior=changed)
        changed_config = copy.deepcopy(self.config)
        changed_config["student_relevance"]["lora_rank"] = 3
        with self.assertRaisesRegex(ValueError, "from scratch"):
            cascade.fit_role("relevance", self.items, self.targets, changed_config,
                             prior=artifact["roles"]["relevance"])
        with self.assertRaisesRegex(ValueError, "architecture|from scratch"):
            cascade.fit(self.items, self.targets, self.config, prior={"kind": "encoder"})

    def test_invalid_configuration_and_targets_fail_before_loading(self):
        import cascade

        for role, settings in (("relevance", {"training_mode": "full"}),
                               ("sentiment", {"training_mode": "lora"}),
                               ("relevance", {"input_order": "target_document"}),
                               ("sentiment", {"max_steps": 0})):
            config = copy.deepcopy(self.config)
            config["student_" + role].update(settings)
            with self.subTest(settings=settings), patch.object(neural, "_load") as load:
                with self.assertRaises(ValueError):
                    cascade.fit_role(role, self.items, self.targets, config)
                load.assert_not_called()
        for targets in (self.targets[:, :3], self.targets * np.nan, -self.targets, np.zeros((4, 6))):
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                cascade.fit_role("relevance", self.items, targets, self.config)
        with self.assertRaises(ValueError):
            student.predict({"kind": "encoder", "architecture": "unknown"}, self.items)

    def test_soft_gate_targets_and_half_probability_is_offtopic_for_balancing(self):
        import cascade

        targets = np.asarray([[1, 1, 2, 0, 0, 1], [0, 0, 1, 0, 0, 1],
                              [0, 0, 0, 0, 0, 2], [0, 0, 0, 1, 1, 0]], dtype=np.float32)
        captured = []
        original = cascade._loss

        def loss(role, logits, expected, *args, **kwargs):
            captured.extend(expected.detach().cpu().numpy().tolist())
            return original(role, logits, expected, *args, **kwargs)

        with patch.object(cascade, "_loss", side_effect=loss):
            _, metrics = cascade.fit_role("relevance", self.items, targets, self.config)
        self.assertEqual(metrics["class_counts"]["comment"], [2, 2])
        self.assertEqual(metrics["teacher_relevant_comments"], 2)
        np.testing.assert_allclose(sorted(captured), sorted([[.8, .2], [.5, .5], [0, 1], [1, 0]]))
        logits = torch.tensor([[3., -2.], [-2., 3.]])
        expected = torch.tensor([[1., 0.], [0., 1.]])
        self.assertTrue((cascade._loss("relevance", logits, expected, 1., torch) < .01).all())

    def test_incremental_relevant_batch_updates_both_roles_without_mutating_prior(self):
        artifact, _ = self.fit()
        before = pickle.dumps(artifact)
        updated, metrics = self.fit(prior=artifact)
        self.assertEqual(pickle.dumps(artifact), before)
        for role in self.models:
            self.assertTrue(metrics["roles"][role]["warm_started"])
            self.assertFalse(metrics["roles"][role]["skipped"])
            self.assertTrue(any(not np.array_equal(values, updated["roles"][role]["state"][name])
                                for name, values in artifact["roles"][role]["state"].items()))

    def test_runtime_rejects_changed_semantics_and_raw_state_budget_is_enforced(self):
        import cascade

        artifact, _ = self.fit()
        for setting, value in (("input_order", "target_document"), ("training_mode", "lora"),
                               ("split_relevance_head", True)):
            changed = copy.deepcopy(artifact)
            changed["roles"]["sentiment"]["encoder"][setting] = value
            with self.subTest(setting=setting), self.assertRaisesRegex(ValueError, "semantics|from scratch"):
                student.predict(changed, self.items)
        with patch.object(cascade, "MAX_CHECKPOINT_BYTES", 1):
            with self.assertRaisesRegex(ValueError, "BLOB|budget"):
                cascade.assemble(**artifact["roles"])
        with self.assertRaisesRegex(ValueError, "stor"):
            cascade.fit(self.items, self.targets, self.config)

    def test_blank_and_nonfinite_inference_contracts_and_joint_cache_eviction(self):
        import cascade

        artifact, _ = self.fit()
        self.assertEqual(student.predict(artifact, []).shape, (0, 6))
        self.assertEqual(student.predict_stories(artifact, []), [])
        neural._RUNTIME = ("legacy-runtime", None, None, None)
        student.predict(artifact, self.items)
        self.assertIsNone(neural._RUNTIME)
        self.assertEqual(len(cascade._RUNTIME), 2)
        with patch.object(neural, "predict", return_value=np.empty((0, 6))):
            student.predict({"kind": "encoder"}, [])
        self.assertEqual(cascade._RUNTIME, {})
        with patch.object(cascade, "predict_role_logits", return_value=np.full((2, 2), np.nan)):
            with self.assertRaisesRegex(ValueError, "finite"):
                cascade.predict_stories(artifact, self.stories)

    def test_predict_role_returns_canonical_probabilities_without_double_softmax(self):
        import cascade

        artifact, _ = self.fit()
        for role, expected in (("relevance", [[.8, .2], [.1, .9]]),
                               ("sentiment", [[.2, .3, .5], [.6, .3, .1]])):
            logits = np.log(expected)
            with self.subTest(role=role), patch.object(cascade, "predict_role_logits", return_value=logits):
                actual = cascade.predict_role(artifact["roles"][role], self.items[:2], "comment")
                np.testing.assert_allclose(actual, expected)
                if role == "relevance":
                    np.testing.assert_allclose(cascade.predict_stories(artifact, self.stories), expected)
        np.testing.assert_allclose(
            cascade.predict_role(artifact["roles"]["sentiment"], self.items),
            cascade._probabilities(cascade.predict_role_logits(artifact["roles"]["sentiment"], self.items), 3),
        )

    def test_make_artifact_uses_full_config_without_mutating_roles(self):
        import cascade

        artifact, _ = self.fit()
        before = pickle.dumps(artifact)
        config = {**self.config, "score_statistic": "median"}
        root = cascade.make_artifact(artifact["roles"]["relevance"], artifact["roles"]["sentiment"], config)
        self.assertEqual(root["score_statistic"], "median")
        self.assertEqual(root["entity"], config["entity"])
        self.assertEqual(root["aliases"], config["aliases"])
        self.assertIs(root["roles"]["relevance"], artifact["roles"]["relevance"])
        self.assertEqual(pickle.dumps(artifact), before)
        for field, value in (("architecture", "joint"), ("entity", "other"), ("aliases", [])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                cascade.make_artifact(artifact["roles"]["relevance"], artifact["roles"]["sentiment"],
                                      {**config, field: value})

    def test_gate_story_fraction_natural_story_weights_and_binary_comment_weights(self):
        import cascade

        config = copy.deepcopy(self.config)
        config["student_relevance"].update(story_task_fraction=.2, story_class_balanced=False,
                                           max_steps=None, epochs=1)
        stories = [{"id": f"s{i}", "title": "Kubernetes" if i == 0 else "other"} for i in range(4)]
        story_targets = np.eye(6, dtype=np.float32)[[2, 5, 5, 5]]
        active = {}
        original_batch = cascade._batch

        def batch(tokenizer, items, config, bundle, device, role, input_type):
            active["task"] = input_type
            return original_batch(tokenizer, items, config, bundle, device, role, input_type)

        def loss(role, logits, expected, *args):
            self.assertEqual(role, "relevance")
            self.assertEqual(expected.shape[1], 2)
            return logits.sum(dim=1) * 0 + (1 if active["task"] == "comment" else 3)

        with patch.object(cascade, "_batch", side_effect=batch), patch.object(cascade, "_loss", side_effect=loss):
            _, metrics = cascade.fit_role("relevance", self.items, self.targets, config,
                                          stories=stories, story_targets=story_targets)
        self.assertEqual(metrics["task_loss_weights"], {"comment": .8, "story": .2})
        self.assertEqual(metrics["task_loss_scales"], {"comment": 1.6, "story": .4})
        self.assertEqual(metrics["class_counts"], {"comment": [3, 1], "story": [1, 3]})
        np.testing.assert_allclose(metrics["class_weights"]["comment"], [2 / 3, 2])
        self.assertEqual(metrics["class_weights"]["story"], [1., 1.])
        self.assertAlmostEqual(metrics["objective"], 1.4, places=6)


if __name__ == "__main__":
    unittest.main()
