"""Offline smoke test: train, serialize and apply both cascade roles."""

from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import (
    DebertaV2Config, DebertaV2ForSequenceClassification,
    ModernBertConfig, ModernBertForSequenceClassification, PreTrainedTokenizerFast,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "runtime/ml")]
import cascade
import student


class CascadeTests(unittest.TestCase):
    def test_training_reload_and_comment_story_predictions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            vocabulary = {word: i for i, word in enumerate(
                "[UNK] [PAD] [CLS] [SEP] Kubernetes K8s good bad other news".split()
            )}
            tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
            tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
            tokenizer.post_processor = processors.TemplateProcessing(
                single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]",
                special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
            )
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]",
                cls_token="[CLS]", sep_token="[SEP]",
            )
            encoders = {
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
                    pad_token_id=1, type_vocab_size=0,
                    id2label={0: "negative", 1: "neutral", 2: "positive"},
                    label2id={"negative": 0, "neutral": 1, "positive": 2},
                )),
            }
            config = {"architecture": "cascade", "entity": "Kubernetes", "aliases": ["K8s"]}
            for role, encoder in encoders.items():
                source = root / role
                encoder.save_pretrained(source)
                tokenizer.save_pretrained(source)
                config["student_" + role] = {
                    "model_weights": {"path": str(source), "is_local": True},
                    "cache_dir": str(root / "cache"), "device": "cpu", "dtype": "float32",
                    "threads": 1, "batch_size": 2, "max_length": 32, "epochs": 1,
                    "max_steps": 1, "gradient_accumulation": 1,
                }
            comments = [{"id": str(i), "story_id": "s1", "text": text}
                        for i, text in enumerate(("Kubernetes bad", "K8s news", "Kubernetes good", "other"))]
            stories = [{"id": "s1", "title": "Kubernetes"}, {"id": "s2", "title": "Other news"}]
            with patch("requests.get", side_effect=AssertionError("Test must stay offline")), patch.dict(
                "os.environ", {"ML_ENCODER_CACHE_DIR": str(root / "cache")},
            ):
                try:
                    artifact, metrics = student.fit(
                        comments, np.eye(6)[[0, 2, 4, 5]], "encoder", config,
                        stories=stories, story_targets=np.eye(6)[[2, 5]],
                    )
                    self.assertEqual(metrics["roles"]["sentiment"]["comment_training_examples"], 3)
                    self.assertEqual(metrics["roles"]["relevance"]["story_training_examples"], 2)
                    before = student.predict(artifact, comments)
                    cascade.clear_cache()
                    restored = pickle.loads(pickle.dumps(artifact))
                    np.testing.assert_allclose(student.predict(restored, comments), before, atol=1e-6)
                    np.testing.assert_allclose(before.sum(axis=1), 1., atol=1e-6)
                    self.assertEqual(before.shape, (4, 6))
                    with patch.object(cascade, "predict_role", wraps=cascade.predict_role) as predict:
                        result = student.predict_stories(restored, stories)
                    self.assertEqual([call.args[0]["role"] for call in predict.call_args_list], ["relevance"])
                    self.assertEqual(len(result), 2)
                    self.assertTrue(all("score" not in row for row in result))
                finally:
                    cascade.clear_cache()


if __name__ == "__main__":
    unittest.main()
