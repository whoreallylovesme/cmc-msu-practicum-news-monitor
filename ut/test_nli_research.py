"""Offline CPU contracts; generated tiny DeBERTa NLI2 only, no study data reads."""

import copy
import hashlib
import importlib.util
import os
from pathlib import Path
import pickle
import socket
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import DebertaV2Config, DebertaV2ForSequenceClassification, PreTrainedTokenizerFast

spec = importlib.util.spec_from_file_location(
    "research_dual_nli", Path(__file__).resolve().parents[1] / "demo/research/nli_cascade.py")
dual = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dual)
neural, cascade = dual.neural, dual.cascade


class TokenizerSpy:
    def __call__(self, first, second, **kwargs):
        self.first, self.second, self.kwargs = first, second, kwargs
        return {"input_ids": torch.arange(len(first)).reshape(-1, 1)}


class DualNliTests(unittest.TestCase):
    def setUp(self):
        preferred = Path("/private/var/folders/ys/plwlpcdn56x4d05cbxnr1rg80000gn/T/opencode")
        self.temporary = tempfile.TemporaryDirectory(dir=preferred if preferred.is_dir() else None)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        binding = patch.dict(os.environ, {"ML_ENCODER_CACHE_DIR": str(self.root / "cache")})
        binding.start()
        self.addCleanup(binding.stop)
        for target in ("requests.get", "requests.sessions.Session.request", "socket.create_connection",
                       "torch.cuda.empty_cache"):
            blocker = patch(target, side_effect=AssertionError("CPU offline test attempted network/GPU"))
            blocker.start()
            self.addCleanup(blocker.stop)
        blocker = patch.object(socket.socket, "connect", side_effect=AssertionError("Network forbidden"))
        blocker.start()
        self.addCleanup(blocker.stop)
        self.addCleanup(dual.clear_cache)
        old_threads, old_rng = torch.get_num_threads(), torch.random.get_rng_state()
        self.addCleanup(torch.set_num_threads, old_threads)
        self.addCleanup(torch.random.set_rng_state, old_rng)
        torch.set_num_threads(1)
        vocabulary = {w: i for i, w in enumerate(
            "[UNK] [PAD] [CLS] [SEP] [MASK] Kubernetes K8s bad good other news "
            "The current comment is negative neutral or balanced positive towards refers to story about .".split())}
        tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]",
            special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]",
            cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")
        torch.manual_seed(7)
        self.model = DebertaV2ForSequenceClassification(DebertaV2Config(
            vocab_size=len(vocabulary), hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=128,
            relative_attention=True, position_biased_input=False, pos_att_type=["p2c", "c2p"],
            pad_token_id=1, type_vocab_size=0, hidden_dropout_prob=0.,
            attention_probs_dropout_prob=0., pooler_dropout=0.,
            id2label={0: "entailment", 1: "not_entailment"},
            label2id={"entailment": 0, "not_entailment": 1}))
        self.source = self.root / "fresh-tiny"
        self.model.save_pretrained(self.source)
        self.tokenizer.save_pretrained(self.source)
        self.settings = {
            "model_weights": {"path": str(self.source), "is_local": True},
            "cache_dir": str(self.root / "cache"), "device": "cpu", "threads": 1,
            "max_length": 48, "epochs": 1, "lora_dropout": 0.,
            "gradient_checkpointing": True,
        }
        self.config = {"architecture": "cascade", "entity": "Kubernetes", "aliases": ["K8s"],
                       "student_relevance": copy.deepcopy(self.settings),
                       "student_sentiment": copy.deepcopy(self.settings)}
        self.items = [{"id": str(i), "text": text, "parent_text": "K8s", "story_title": "Kubernetes news"}
                      for i, text in enumerate(("bad", "news", "good", "other", "bad news"))]
        self.targets = np.asarray([[.2, .1, .2, .2, .1, .2], [0, 0, 1, 0, 0, 0],
                                   [0, 0, 0, .3, .7, 0], [0, 0, 0, 0, 0, 1],
                                   [.5, 0, 0, 0, 0, .5]], dtype=np.float32)
        self.stories = [{"id": "s1", "title": "K8s", "text": "news", "description": "context description"},
                        {"id": "s2", "title": "other", "text": "news"}]
        self.story_targets = np.eye(6)[[2, 5]]
        self._fixture_roles = None

    def roles(self):
        if self._fixture_roles is None:
            self._fixture_roles = []
            for index, role in enumerate(dual.LABELS):
                _, bundle, lora, semantics = dual._prepare(role, self.config)
                torch.manual_seed(19 + index)
                model, _, _ = neural._load(bundle, lora, role="relevance")
                with torch.no_grad():
                    for name, parameter in model.named_parameters():
                        if ".lora_B." in name:
                            parameter.normal_(0, .02 + index * .01)
                    # Both pooler AND classifier snapshots differ between roles.
                    for name in ("pooler", "classifier"):
                        for parameter in getattr(model.get_base_model(), name).modules_to_save["default"].parameters():
                            parameter.add_(.03 * index)
                    model.get_base_model().classifier.modules_to_save["default"].bias.add_(
                        torch.tensor([.3, -.2]) * (1 if index else -1))
                canonical = cascade._snapshot("relevance", model, bundle, lora, self.config,
                                               {"base_encoder_frozen": True})
                self._fixture_roles.append(dual._snapshot(canonical, role, semantics, self.config, 0))
            dual.clear_cache()
        return self._fixture_roles

    def artifact(self):
        return dual.make_artifact(*self.roles(), self.config)

    def fit_tone(self, config=None, targets=None, items=None, **kwargs):
        return dual.fit_role("sentiment", self.items if items is None else items,
                             self.targets if targets is None else targets,
                             self.config if config is None else config, **kwargs)

    def test_teacher_relevant_only_soft_targets_and_tie_is_F(self):
        datasets, counts = cascade._datasets("sentiment", self.items, self.targets, None, None)
        self.assertEqual([r["id"] for r in datasets[0][1]], ["0", "1", "2"])
        np.testing.assert_allclose(datasets[0][2][0], [.375, .25, .375])
        self.assertEqual(counts["teacher_offtopic_comments"], 2)
        trained_ids, original = [], dual._batch

        def batch(*args):
            trained_ids.extend(row["id"] for row in args[1])
            return original(*args)

        with patch.object(dual, "_batch", side_effect=batch):
            artifact, info = self.fit_tone()
        self.assertEqual(set(trained_ids), {"0", "1", "2"})
        self.assertEqual(info["examples_seen"], 3)
        self.assertEqual(info["class_counts"]["comment"], [1, 1, 1])
        self.assertEqual(artifact["labels"], ["negative", "neutral", "positive"])

    def test_both_training_loaders_preserve_canonical_head_and_frozen_base(self):
        original, observations = neural._load, []

        def load(*args, **kwargs):
            self.assertEqual(kwargs["role"], "relevance")
            loaded, tokenizer, device = original(*args, **kwargs)
            head = loaded.get_base_model().classifier.modules_to_save["default"]
            torch.testing.assert_close(head.weight, self.model.classifier.weight, rtol=0, atol=0)
            self.assertEqual(loaded.config.num_labels, 2)
            self.assertEqual(loaded.config.id2label, dict(enumerate(dual.ENCODER_LABELS)))
            observations.append((loaded, {n: p.detach().clone() for n, p in loaded.named_parameters()}))
            return loaded, tokenizer, device

        with patch.object(neural, "_load", side_effect=load):
            gate, _ = dual.fit_role("relevance", self.items, self.targets, self.config,
                                    stories=self.stories, story_targets=self.story_targets)
            tone, _ = self.fit_tone()
        self.assertEqual(len(observations), 2)
        for model, initial in observations:
            self.assertTrue(any(".lora_B." in n and not torch.equal(p, initial[n])
                                for n, p in model.named_parameters()))
            for n, p in model.named_parameters():
                if ".lora_" not in n and ".modules_to_save." not in n:
                    torch.testing.assert_close(p, initial[n], rtol=0, atol=0)
                if p.requires_grad:
                    self.assertTrue(".lora_" in n or ".modules_to_save." in n)
        for artifact in (gate, tone):
            self.assertEqual(artifact["encoder_output_labels"], dual.ENCODER_LABELS)
            self.assertTrue(artifact["base_canonical_head2_preserved"])
            self.assertEqual(artifact["encoder"]["training_mode"], "lora")

    def test_polarity_score_probabilities_and_order_on_every_comment(self):
        artifact = self.roles()[1]
        spy, table = TokenizerSpy(), torch.tensor([[3., -1.], [1., 1.], [-1., 3.]])

        class Model:
            def set_adapter(self, name):
                self.adapter = name

            def eval(self):
                return self

            def __call__(self, input_ids):
                return SimpleNamespace(logits=table[input_ids[:, 0] % 3])

        with patch.object(dual, "_runtime", return_value=(Model(), spy, "cpu", "default")):
            probabilities = dual.predict_role(artifact, self.items)
        np.testing.assert_allclose(probabilities, np.tile(cascade._probabilities([[4., 0., -4.]], 3), (5, 1)))
        self.assertEqual(spy.second, [h.format(target="Kubernetes (K8s)") for h in dual.HYPOTHESES["sentiment"]])
        scores = dual.polarity_scores(table.clone().requires_grad_())
        torch.testing.assert_close(scores, torch.tensor([[4., 0., -4.]]))
        for malformed in (torch.zeros(2, 2), torch.zeros(3, 3), torch.zeros(6)):
            with self.assertRaises(ValueError):
                dual.polarity_scores(malformed)

    def test_presentation_context_is_unmodified_and_templates_are_generic(self):
        spy = TokenizerSpy()
        for role in dual.LABELS:
            for presentation in ("context", "current_only"):
                semantics = {"entity": "Rust", "aliases": ["Rustlang"], "presentation": presentation,
                             "hypotheses": dual.HYPOTHESES[role]}
                for task, rows in (("comment", self.items), ("story", self.stories)):
                    if role == "sentiment" and task == "story":
                        with self.assertRaises(ValueError):
                            dual._batch(spy, rows, semantics, {"max_length": 48}, "cpu", role, task)
                        continue
                    dual._batch(spy, rows, semantics, {"max_length": 48}, "cpu", role, task)
                    repeat = 3 if role == "sentiment" else 1
                    docs = (neural._examples(rows, "Rust", ["Rustlang"], task)[1] if presentation == "context"
                            else [r["text"] for r in rows] if task == "comment"
                            else [r["title"] + "\n" + r["text"] for r in rows])
                    self.assertEqual(spy.first, [doc for doc in docs for _ in range(repeat)])
                    self.assertTrue(all("Rust (Rustlang)" in h for h in spy.second))
                    self.assertEqual(spy.kwargs["truncation"], "only_first")
        self.assertIn("neutral or balanced", dual.HYPOTHESES["sentiment"][1])
        self.assertNotIn("without", dual.HYPOTHESES["sentiment"][1])

    def test_joint_composition_includes_gate_rejected_rows(self):
        root = self.artifact()
        gate, tone = np.asarray([[1., 0], [.1, .9], [.5, .5]]), np.asarray([[.2, .3, .5]] * 3)
        with patch.object(dual, "predict_role", side_effect=[gate, tone]) as predict:
            result = dual.predict(root, self.items[:3])
        self.assertEqual(predict.call_count, 2)
        self.assertEqual(len(predict.call_args.args[1]), 3)
        np.testing.assert_allclose(result[:, [0, 2, 4]], gate[:, :1] * tone)
        np.testing.assert_array_equal(result[:, [1, 3]], 0)
        np.testing.assert_allclose(result[:, 5], gate[:, 1])
        np.testing.assert_allclose(result.sum(1), 1)

    def test_shared_one_base_exact_roles_independent_heads_no_pollution(self):
        root = self.artifact()
        separate = []
        for artifact in root["roles"].values():
            dual.clear_cache()
            separate.append(dual.predict_role(artifact, self.items))
        dual.clear_cache()
        with patch.object(neural, "_load", wraps=neural._load) as loader:
            joint = dual.predict(root, self.items)
            gate = dual.predict_role(root["roles"]["relevance"], self.items)
            tone = dual.predict_role(root["roles"]["sentiment"], self.items)
            again = dual.predict_role(root["roles"]["relevance"], self.items)
        self.assertEqual(loader.call_count, 1)
        np.testing.assert_array_equal(gate, separate[0])
        np.testing.assert_array_equal(tone, separate[1])
        np.testing.assert_array_equal(again, gate)
        np.testing.assert_allclose(joint, cascade.compose(*separate))
        runtimes = list(dual._CACHE.values())
        self.assertEqual(len(runtimes), 2)
        self.assertIs(runtimes[0][0], runtimes[1][0])
        for name in ("pooler", "classifier"):
            copies = getattr(runtimes[0][0].get_base_model(), name).modules_to_save
            self.assertIsNot(copies["default"], copies["tone"])
            self.assertTrue(all(a.data_ptr() != b.data_ptr()
                                for a, b in zip(copies["default"].parameters(), copies["tone"].parameters())))
            self.assertTrue(any(not torch.equal(a, b)
                                for a, b in zip(copies["default"].parameters(), copies["tone"].parameters())))

    def test_story_after_tone_switches_back_gate_without_tone_forward(self):
        root = self.artifact()
        expected = dual.predict_role(root["roles"]["relevance"], self.stories, "story")
        dual.clear_cache()
        with patch.object(neural, "_load", wraps=neural._load) as loader:
            dual.predict(root, self.items)  # Leaves Tone active.
            with patch.object(dual, "_batch", wraps=dual._batch) as batch:
                actual = dual.predict_stories(root, self.stories)
            self.assertEqual(loader.call_count, 1)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.shape, (2, 2))
        self.assertTrue(all(call.args[5:] == ("relevance", "story") for call in batch.call_args_list))
        self.assertEqual(next(iter(dual._CACHE.values()))[0].active_adapter, "default")

    def test_pickle_roundtrip_pure_numpy_and_private_fence(self):
        root = self.artifact()
        serialized = pickle.dumps(root)
        restored = pickle.loads(serialized)

        def pure(value):
            if isinstance(value, dict):
                for child in value.values():
                    pure(child)
            elif isinstance(value, (list, tuple)):
                for child in value:
                    pure(child)
            else:
                self.assertIsInstance(value, (str, int, float, bool, type(None), np.ndarray))
                if isinstance(value, np.ndarray):
                    self.assertNotEqual(value.dtype.kind, "O")

        pure(restored)
        expected = dual.predict(root, self.items)
        dual.clear_cache()
        np.testing.assert_array_equal(dual.predict(restored, self.items), expected)
        self.assertEqual(restored["kind"], "nli_cascade_experiment")
        self.assertTrue(restored["prototype_not_service_deployable"])
        self.assertEqual(restored["config_provenance"], self.config)
        with self.assertRaises(ValueError):
            cascade.predict(restored, self.items)
        with self.assertRaises(ValueError):
            cascade.predict_role(restored["roles"]["relevance"], self.items)

    def test_cache_eviction_is_current_root_only(self):
        root = self.artifact()
        other = copy.deepcopy(root)
        other["roles"]["sentiment"]["state_sha256"] = hashlib.sha256(b"new-state-fixture").hexdigest()
        with patch.object(neural, "_load", wraps=neural._load) as loader:
            dual.predict(root, self.items)
            previous = weakref.ref(next(iter(dual._CACHE.values()))[0])
            dual.predict(other, self.items)
            self.assertEqual(loader.call_count, 2)
        self.assertIsNone(previous())
        self.assertEqual(len(dual._CACHE), 2)
        dual.clear_cache()
        self.assertFalse(dual._CACHE)
        self.assertFalse(dual._ACTIVE_ROLES)

    def test_incremental_prior_immutable_and_all_F_skip(self):
        prior = self.roles()[1]
        before = pickle.dumps(prior)
        trained, info = self.fit_tone(prior=prior)
        self.assertTrue(info["warm_started"])
        self.assertFalse(info["optimizer"]["state_restored"])
        self.assertIsNot(trained, prior)
        self.assertEqual(pickle.dumps(prior), before)
        all_F = np.tile(np.eye(6)[5], (len(self.items), 1))
        with patch.object(neural, "_load", side_effect=AssertionError("Skip must not load weights")):
            skipped, info = self.fit_tone(targets=all_F, prior=prior)
            self.assertIs(skipped, prior)
            self.assertTrue(info["skipped"])
            self.assertEqual(info["optimizer_steps"], 0)
            self.assertEqual(info["epochs_completed"], 0)
            self.assertTrue(info["warm_started"])
            self.assertIsNone(info["objective"])
            with self.assertRaisesRegex(ValueError, "Teacher-relevant"):
                self.fit_tone(targets=all_F)
        self.assertEqual(pickle.dumps(prior), before)

    def test_class_weights_steps_max_steps_and_last_group(self):
        config = copy.deepcopy(self.config)
        config["student_sentiment"].update(class_balanced=True, epochs=3, gradient_accumulation=2, max_steps=2)
        targets = np.eye(6)[[0, 0, 0, 2, 4]]
        artifact, info = self.fit_tone(config, targets)
        self.assertEqual(info["class_counts"]["comment"], [3, 1, 1])
        np.testing.assert_allclose(info["class_weights"]["comment"], [5 / 9, 5 / 3, 5 / 3])
        self.assertEqual(info["optimizer_steps"], 2)
        self.assertEqual(info["examples_seen"], 5)
        self.assertEqual(info["epochs_completed"], 1)
        self.assertEqual(info["epoch"], 1)
        self.assertIsNone(info["amp_dtype"])
        self.assertEqual(info["optimizer"]["learning_rate"], 3e-5)
        self.assertEqual(info["optimizer"]["head_learning_rate"], 1e-5)
        self.assertEqual(artifact["optimization"]["scheduler"], "constant_no_warmup")

    def test_accumulation_matches_actual_comment_count_including_partial_group(self):
        states, gradients = [], []
        targets = np.eye(6)[[0, 0, 2, 4, 2]]
        original = torch.optim.AdamW.step
        for size, accumulation in ((2, 2), (4, 1)):
            recorded = []

            def step(optimizer, *args, **kwargs):
                recorded.append([p.grad.detach().clone() for g in optimizer.param_groups for p in g["params"]
                                 if p.grad is not None])
                return original(optimizer, *args, **kwargs)

            config = copy.deepcopy(self.config)
            config["student_sentiment"].update(batch_size=size, gradient_accumulation=accumulation)
            with patch.object(torch.optim.AdamW, "step", step):
                artifact, info = self.fit_tone(config, targets)
            states.append(artifact["state"])
            gradients.append(recorded)
            self.assertEqual(info["optimizer_steps"], 2)
        for left, right in zip(*gradients):
            for a, b in zip(left, right):
                torch.testing.assert_close(a, b, rtol=3e-4, atol=1e-7)
        for name in states[0]:
            # Shared classifier bias cancels analytically across all hypotheses;
            # FP32 cancellation noise near Adam's epsilon can move that bias.
            tolerance = 2e-5 if name.endswith("classifier.bias") else 2e-7
            np.testing.assert_allclose(states[0][name], states[1][name], rtol=1e-4, atol=tolerance)

    def test_prior_semantics_changes_fail_before_loading_even_for_skip(self):
        prior, all_F = self.roles()[1], np.tile(np.eye(6)[5], (5, 1))
        changes = [
            {"entity": "Rust"}, {"aliases": ["kube"]},
            {"presentation": "current_only"}, {"hypotheses": [h.replace("towards", "about") for h in dual.HYPOTHESES["sentiment"]]},
            {"lora_rank": 4}, {"max_length": 32},
        ]
        for changeset in changes:
            config = copy.deepcopy(self.config)
            for key, value in changeset.items():
                (config if key in {"entity", "aliases"} else config["student_sentiment"])[key] = value
            with self.subTest(changes=changeset), patch.object(neural, "_load") as loader:
                with self.assertRaisesRegex(ValueError, "changed"):
                    self.fit_tone(config, all_F, prior=prior)
                loader.assert_not_called()

    def test_base_change_fails_prior_and_two_base_fallback_is_bounded(self):
        gate, tone = self.roles()
        alternative = self.root / "different-fresh-tiny"
        with torch.no_grad():
            self.model.classifier.bias.add_(.04)
        self.model.save_pretrained(alternative)
        self.tokenizer.save_pretrained(alternative)
        config = copy.deepcopy(self.config)
        config["student_sentiment"]["model_weights"]["path"] = str(alternative)
        with self.assertRaisesRegex(ValueError, "changed"):
            self.fit_tone(config, prior=tone)
        _, bundle, _, _ = dual._prepare("sentiment", config)
        tone = {**tone, "encoder": bundle}
        root = dual.make_artifact(gate, tone, config)
        expected = []
        for artifact in (gate, tone):
            dual.clear_cache()
            expected.append(dual.predict_role(artifact, self.items))
        dual.clear_cache()
        with patch.object(neural, "_load", wraps=neural._load) as loader:
            actual = dual.predict(root, self.items)
            dual.predict_stories(root, self.stories)
            self.assertEqual(loader.call_count, 2)
        np.testing.assert_array_equal(actual, cascade.compose(*expected))
        self.assertEqual(len(dual._CACHE), 2)
        runtimes = list(dual._CACHE.values())
        self.assertIsNot(runtimes[0][0], runtimes[1][0])

    def test_gate_callback_stays_canonical_and_reuses_training_model(self):
        original_batch, observations = cascade._batch, []

        def callback(artifact, info):
            canonical_runtime = cascade._RUNTIME["relevance"]
            self.assertEqual(artifact["kind"], dual.ROLE_KIND)
            canonical = {**artifact, "kind": "encoder", "format_version": cascade.FORMAT_VERSION,
                         "input_format": cascade.INPUT_FORMAT}
            cascade._validate_role(canonical)
            expected = cascade.predict_role(canonical, self.items)
            actual = dual.predict_role(artifact, self.items)
            np.testing.assert_array_equal(actual, expected)
            self.assertIs(cascade._RUNTIME["relevance"], canonical_runtime)
            self.assertEqual(dual.predict_role(artifact, self.stories, "story").shape, (2, 2))
            observations.append((info["role"], info["epoch"]))

        config = copy.deepcopy(self.config)
        config["student_relevance"]["epochs"] = 2
        with patch.object(neural, "_load", wraps=neural._load) as loader:
            dual.fit_role("relevance", self.items, self.targets, config, on_epoch=callback,
                          stories=self.stories, story_targets=self.story_targets)
        self.assertEqual(loader.call_count, 1)
        self.assertEqual(observations, [("relevance", 1), ("relevance", 2)])
        self.assertIs(cascade._batch, original_batch)
        self.assertFalse(cascade._RUNTIME)

    def test_gate_remote_specs_survive_local_compute_and_cache_relocation(self):
        _, local_bundle, _, _ = dual._prepare("relevance", self.config)
        prefix = "https://huggingface.co/private-offline/tiny-nli2/resolve/" + "1" * 40 + "/"
        remote_files = {name: {**source, "is_local": False, "path": prefix + name}
                        for name, source in local_bundle["files"].items()}
        assets = self.root / "cache" / "assets"
        assets.mkdir(parents=True, exist_ok=True)
        for name, source in local_bundle["files"].items():
            (assets / (source["sha256"] + Path(name).suffix)).write_bytes(Path(source["path"]).read_bytes())
        weight = next(name for name in neural.WEIGHT_FILES if name in remote_files)
        config = copy.deepcopy(self.config)
        for role in dual.LABELS:
            config["student_" + role].update(
                model_weights=copy.deepcopy(remote_files[weight]),
                companion_assets={name: copy.deepcopy(source) for name, source in remote_files.items()
                                  if name != weight})
        original_config = copy.deepcopy(config)
        _, original_bundle, _, _ = dual._prepare("relevance", config)
        original_snapshot, canonicals, probabilities = cascade._snapshot, [], {}

        def canonical_snapshot(*args, **kwargs):
            canonical = original_snapshot(*args, **kwargs)
            canonicals.append(canonical)
            return canonical

        def callback(artifact, info):
            canonical = canonicals[-1]
            runtime = cascade._RUNTIME["relevance"]
            self.assertEqual(artifact["encoder"], original_bundle)
            self.assertIsNot(artifact["encoder"], canonical["encoder"])
            self.assertIs(artifact["state"], canonical["state"])
            self.assertEqual(artifact["state_sha256"], canonical["state_sha256"])
            for task, rows in (("comment", self.items), ("story", self.stories)):
                probabilities[task] = dual.predict_role(artifact, rows, task)
                np.testing.assert_array_equal(probabilities[task], cascade.predict_role(canonical, rows, task))
            self.assertIs(cascade._RUNTIME["relevance"], runtime)

        with patch.object(cascade, "_snapshot", side_effect=canonical_snapshot), \
                patch.object(neural, "_load", wraps=neural._load) as loader:
            gate, _ = dual.fit_role("relevance", self.items, self.targets, config, on_epoch=callback,
                                    stories=self.stories, story_targets=self.story_targets)
            self.assertEqual(loader.call_count, 1)
        saved = pickle.loads(pickle.dumps(gate))
        self.assertEqual(saved["encoder"]["files"], remote_files)
        self.assertEqual(saved["encoder"], original_bundle)
        self.assertEqual(config, original_config)
        for name, source in canonicals[0]["encoder"]["files"].items():
            self.assertTrue(source["is_local"])
            self.assertEqual(Path(source["path"]), assets / (source["sha256"] + Path(name).suffix))
        # A different machine/cache can load the saved URLs entirely offline.
        relocated = self.root / "relocated-cache"
        (relocated / "assets").mkdir(parents=True)
        for name, source in local_bundle["files"].items():
            (relocated / "assets" / (source["sha256"] + Path(name).suffix)).write_bytes(
                Path(source["path"]).read_bytes())
        with patch.dict(os.environ, {"ML_ENCODER_CACHE_DIR": str(relocated)}), \
                patch.object(neural, "_load", wraps=neural._load) as loader:
            np.testing.assert_array_equal(dual.predict_role(saved, self.items), probabilities["comment"])
            np.testing.assert_array_equal(dual.predict_role(saved, self.stories, "story"), probabilities["story"])
            self.assertEqual(loader.call_count, 1)

    def test_gate_compute_snapshot_base_mismatch_rejected_before_fencing(self):
        original_snapshot = cascade._snapshot

        def inconsistent_snapshot(*args, **kwargs):
            canonical = original_snapshot(*args, **kwargs)
            canonical["encoder"]["files"]["config.json"]["sha256"] = "0" * 64
            return canonical

        with patch.object(cascade, "_snapshot", side_effect=inconsistent_snapshot), \
                patch.object(dual, "_snapshot") as fence:
            with self.assertRaisesRegex(ValueError, "base identities differ"):
                dual.fit_role("relevance", self.items, self.targets, self.config)
            fence.assert_not_called()
        self.assertFalse(dual._LIVE)
        self.assertFalse(cascade._RUNTIME)

    def test_thread_budget_is_part_of_share_key_and_root_requires_equal_roles(self):
        gate, tone = self.roles()
        unequal = {**tone, "encoder": {**tone["encoder"], "threads": 2}}
        self.assertNotEqual(dual._share_key(gate), dual._share_key(unequal))
        root, config = self.artifact(), copy.deepcopy(self.config)
        root["roles"]["sentiment"] = unequal
        config["student_sentiment"]["threads"] = 2
        with patch.object(neural, "_load") as loader:
            with self.assertRaisesRegex(ValueError, "equal role threads"):
                dual.make_artifact(gate, unequal, config)
            with self.assertRaisesRegex(ValueError, "equal role threads"):
                dual.predict(root, self.items)
            with self.assertRaisesRegex(ValueError, "equal role threads"):
                dual.fit(self.items, self.targets, config,
                         stories=self.stories, story_targets=self.story_targets)
            loader.assert_not_called()
        self.assertEqual(torch.get_num_threads(), 1)

    def test_callbacks_and_batch_patch_cleanup_on_exception_both_roles(self):
        original = cascade._batch
        for role in dual.LABELS:
            def callback(artifact, info):
                self.assertEqual(info["role"], role)
                self.assertEqual(info["epoch"], 1)
                self.assertEqual(dual.predict_role(artifact, self.items).shape, (5, len(dual.LABELS[role])))
                raise RuntimeError("deliberate callback failure")

            with patch.object(neural, "_load", wraps=neural._load) as loader:
                with self.assertRaisesRegex(RuntimeError, "deliberate"):
                    dual.fit_role(role, self.items, self.targets, self.config, on_epoch=callback)
                self.assertEqual(loader.call_count, 1)
            self.assertIs(cascade._batch, original)
            self.assertFalse(dual._LIVE)
            self.assertFalse(dual._CACHE)

    def test_unsupported_schedule_amp_and_malformed_templates_rejected(self):
        for changes in ({"warmup_ratio": .1}, {"distillation_temperature": 2}, {"amp_dtype": "bfloat16"},
                        {"training_mode": "full"}, {"class_balanced": 1}, {"max_steps": 0},
                        {"hypotheses": ["bad"] * 3}, {"hypotheses": ["{target!r}"] * 3},
                        {"hypotheses": ["{target} {entity}"] * 3}):
            config = copy.deepcopy(self.config)
            config["student_sentiment"].update(changes)
            with self.subTest(changes=changes), patch.object(neural, "_load") as loader:
                with self.assertRaises(ValueError):
                    self.fit_tone(config)
                loader.assert_not_called()
        with self.assertRaisesRegex(ValueError, "stories"):
            self.fit_tone(stories=self.stories, story_targets=self.story_targets)

    def test_offline_missing_assets_and_state_architecture_fail_safely(self):
        root = self.artifact()
        remote = copy.deepcopy(root)
        for artifact in remote["roles"].values():
            for name, source in artifact["encoder"]["files"].items():
                source.update(is_local=False, path=f"https://invalid.example/{name}", sha256="e" * 64)
        with self.assertRaisesRegex(FileNotFoundError, "Offline NLI"):
            dual.predict(remote, self.items)
        self.assertFalse(dual._CACHE)
        malformed = copy.deepcopy(root)
        del malformed["roles"]["sentiment"]["state"][next(iter(malformed["roles"]["sentiment"]["state"]))]
        with self.assertRaisesRegex(ValueError, "architecture mismatch"):
            dual.predict(malformed, self.items)
        self.assertFalse(dual._CACHE)

    def test_root_fixed_fit_and_no_tone_stories_and_empty_outputs(self):
        with self.assertRaisesRegex(ValueError, "fixed epochs"):
            dual.fit(self.items, self.targets, self.config, on_epoch=lambda *args: None)
        with self.assertRaisesRegex(ValueError, "story targets"):
            dual.fit(self.items, self.targets, self.config)
        root, info = dual.fit(self.items, self.targets, self.config,
                              stories=self.stories, story_targets=self.story_targets)
        self.assertEqual(info["roles"]["relevance"]["story_training_examples"], 2)
        self.assertEqual(info["roles"]["sentiment"]["story_training_examples"], 0)
        self.assertEqual(dual.predict(root, []).shape, (0, 6))
        self.assertEqual(dual.predict_stories(root, []).shape, (0, 2))
        with self.assertRaises(ValueError):
            dual.predict_role(root["roles"]["sentiment"], self.stories, "story")

    def test_cached_requests_do_not_read_copy_or_hash_state_again(self):
        root = self.artifact()
        expected = dual.predict(root, self.items)

        class UnreadableState(dict):
            def items(self):
                raise AssertionError("State read on cached request")

            values = items
            __iter__ = items

        for artifact in root["roles"].values():
            artifact["state"] = UnreadableState(artifact["state"])
        with patch.object(neural, "_load", side_effect=AssertionError("Unexpected reload")):
            np.testing.assert_array_equal(dual.predict(root, self.items), expected)
            self.assertEqual(dual.predict_stories(root, self.stories).shape, (2, 2))


if __name__ == "__main__":
    unittest.main()
