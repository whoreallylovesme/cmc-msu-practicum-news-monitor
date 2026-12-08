"""Convert a native DeBERTa SentencePiece tokenizer without downloads or tokenizer.json."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import sentencepiece as spm
import torch
from transformers import (
    AutoTokenizer, DebertaV2Config, DebertaV2ForSequenceClassification, DebertaV2Tokenizer,
)


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "runtime/ml")]
import neural


class SentencePieceTokenizerTests(unittest.TestCase):
    def test_native_deberta_tokenizer_converts_and_loads_with_full_encoder(self):
        with tempfile.TemporaryDirectory() as temporary, patch(
            "requests.sessions.Session.request", side_effect=AssertionError("Unexpected network request"),
        ):
            root = Path(temporary)
            source = root / "base"
            source.mkdir()
            corpus = root / "corpus.txt"
            corpus.write_text(
                "ChatGPT is useful and good.\n"
                "ChatGPT is bad and awful.\n"
                "Target entity ChatGPT\n"
                "Input type comment\n"
                "Story title news weather\n"
                "Parent comment context only\n",
                encoding="utf-8",
            )
            spm.SentencePieceTrainer.train(
                input=str(corpus), model_prefix=str(source / "spm"),
                vocab_size=64, hard_vocab_limit=False, num_threads=1,
                shuffle_input_sentence=False, minloglevel=2,
                pad_id=0, unk_id=1, bos_id=2, eos_id=3,
                pad_piece="[PAD]", unk_piece="[UNK]", bos_piece="[CLS]", eos_piece="[SEP]",
                user_defined_symbols=["[MASK]"],
            )
            slow = DebertaV2Tokenizer(vocab_file=str(source / "spm.model"), model_max_length=64)
            slow.save_pretrained(source)
            self.assertFalse((source / "tokenizer.json").exists())
            self.assertEqual(len(slow), slow._tokenizer.spm.get_piece_size())
            for name in ("tokenizer_config.json", "special_tokens_map.json"):
                self.assertTrue((source / name).is_file())

            tokenizer = AutoTokenizer.from_pretrained(
                source, local_files_only=True, trust_remote_code=False,
            )
            self.assertTrue(tokenizer.is_fast)
            self.assertEqual(tokenizer.get_vocab(), slow.get_vocab())
            encoded = tokenizer(
                "ChatGPT is useful", "Target entity ChatGPT",
                max_length=64, truncation=True, return_tensors="pt", return_token_type_ids=False,
            )
            self.assertEqual(set(encoded.sequence_ids()) - {None}, {0, 1})
            self.assertEqual(encoded["input_ids"][0, 0].item(), slow.cls_token_id)
            self.assertEqual(encoded["input_ids"][0, -1].item(), slow.sep_token_id)
            self.assertGreaterEqual(encoded["input_ids"].min().item(), 0)
            self.assertLess(encoded["input_ids"].max().item(), len(slow))

            original = DebertaV2ForSequenceClassification(DebertaV2Config(
                vocab_size=len(slow), hidden_size=16, intermediate_size=32,
                num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=64,
                pad_token_id=slow.pad_token_id, num_labels=3,
                id2label={0: "negative", 1: "neutral", 2: "positive"},
            ))
            original.save_pretrained(source)
            config = {"student_encoder": {
                "model_weights": {"path": str(source), "is_local": True},
                "companion_assets": {name: {} for name in (
                    "config.json", "tokenizer_config.json", "special_tokens_map.json", "spm.model",
                )},
                "cache_dir": str(root / "cache"), "device": "cpu", "dtype": "float32",
                "training_mode": "full", "threads": 1, "max_length": 64,
            }}
            self.addCleanup(torch.set_num_threads, torch.get_num_threads())
            with patch.dict(os.environ, {"ML_ENCODER_CACHE_DIR": str(root / "cache")}):
                bundle = neural.prepare(config)
                model, loaded_tokenizer, device = neural._load(
                    bundle, {"rank": 2, "alpha": 4, "dropout": 0.},
                )
            self.assertEqual(device, "cpu")
            self.assertTrue(loaded_tokenizer.is_fast)
            self.assertEqual(loaded_tokenizer.get_vocab(), tokenizer.get_vocab())
            self.assertIsInstance(model, DebertaV2ForSequenceClassification)
            self.assertTrue(all(parameter.requires_grad for parameter in model.parameters()))
            torch.testing.assert_close(model.classifier.weight[:3], original.classifier.weight)
            model.eval()
            with torch.inference_mode():
                logits = model(**encoded).logits
            self.assertEqual(tuple(logits.shape), (1, 4))
            self.assertTrue(torch.isfinite(logits).all().item())
            self.assertFalse((source / "tokenizer.json").exists())


if __name__ == "__main__":
    unittest.main()
