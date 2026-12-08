"""Generate disposable synthetic API fixtures and random tiny models; never downloads weights."""

import argparse
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.api.teacher import STORY_INPUT_HASH_VERSION, input_hash, story_input_hash
from lib.ml.fingerprints import label_context_fingerprint


def prepare(output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    discussions, stories = [], []
    for index in range(8):
        story_id = f"ci-story-{index}"
        title = f"Kubernetes CI discussion {index}"
        date = f"2026-01-{index + 1:02d}T12:00:00+00:00"
        comments = []
        for offset in range(3):
            label = ("A", "C", "E", "F")[(index + offset) % 4]
            text = {"A": "Kubernetes is bad", "C": "Kubernetes news",
                    "E": "Kubernetes is good", "F": "Other news"}[label]
            row = {
                "id": f"ci-comment-{index}-{offset}", "story_id": story_id,
                "story_title": title, "text": text, "published_at": date,
                "parent_id": None, "parent_text": None, "source": "hacker_news",
                "url": f"https://example.test/{story_id}/{offset}",
                "label": label, "label_entity": "Kubernetes", "label_source": "synthetic-ci",
                "label_probabilities": [int(letter == label) for letter in "ABCDEF"],
            }
            row["label_fingerprint"] = label_context_fingerprint(row)
            row["label_input_hash"] = input_hash("Kubernetes", row, ["K8s"])
            comments.append(row)
        discussions.append({"title": title, "comments": comments})
        label = "C" if index % 2 else "F"
        story = {
            "id": story_id, "title": title, "text": "", "published_at": date,
            "url": f"https://example.test/{story_id}", "source": "hacker_news",
            "split": "train" if index < 6 else "holdout",
            "label": label, "label_entity": "Kubernetes", "label_source": "synthetic-ci",
            "label_probabilities": [int(letter == label) for letter in "ABCDEF"],
            "label_hash_version": STORY_INPUT_HASH_VERSION,
        }
        story["label_input_hash"] = story_input_hash("Kubernetes", story, ["K8s"])
        stories.append(story)
    for name, document in (("comments.json", discussions), ("stories.json", stories)):
        (output / name).write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")

    project = yaml.safe_load((ROOT / "config.yaml").read_text())
    project["monitoring"]["source"] = "hn_snapshot"
    project["pipeline"].update(model_id=None, teacher="dataset", training_limit=24)
    project.update(snapshot_path="/ci/comments.json", story_snapshot_path="/ci/stories.json")
    config = yaml.safe_load((ROOT / "runtime/ml/cascade.yaml").read_text())
    for role in ("relevance", "sentiment"):
        config["student_" + role] = {
            "model_weights": {"path": f"/opt/news-models/ci/{role}", "is_local": True},
            "cache_dir": "/opt/news-models", "device": "cpu", "dtype": "float32",
            "threads": 1, "batch_size": 4, "max_length": 32, "epochs": 1,
            "incremental_epochs": 1, "max_steps": 1, "gradient_accumulation": 1,
        }
    services = {}
    for service in ("collector", "ml", "web_master"):
        services[service] = {"volumes": [
            f"{output / 'project.yaml'}:/app/config.yaml:ro",
        ]}
        if service in ("collector", "ml"):
            services[service]["volumes"].append(f"{output}:/ci:ro")
    services["ml"].update(
        build={"args": {"TORCH_INDEX_URL": "https://download.pytorch.org/whl/cpu"}},
        environment={"ML_CONFIG": "/app/runtime/ml/ci-config.yaml",
                     "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
    )
    services["ml"]["volumes"].append(
        f"{output / 'ml.yaml'}:/app/runtime/ml/ci-config.yaml:ro"
    )
    for name, document in (("project.yaml", project), ("ml.yaml", config),
                           ("compose.yaml", {"services": services})):
        (output / name).write_text(yaml.safe_dump(document), encoding="utf-8")


def tiny_models(output):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import (
        ModernBertConfig, ModernBertForSequenceClassification, PreTrainedTokenizerFast,
        RobertaConfig, RobertaForSequenceClassification,
    )

    torch.manual_seed(42)
    vocabulary = {word: index for index, word in enumerate(
        "[UNK] [PAD] [CLS] [SEP] Kubernetes K8s is good bad Other news CI discussion".split()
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
    common = dict(vocab_size=len(vocabulary), hidden_size=16, intermediate_size=32,
                  num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=128,
                  pad_token_id=1)
    for role, labels, model_type, config in (
        ("relevance", ["entailment", "not_entailment"], ModernBertForSequenceClassification,
         ModernBertConfig(**common, local_attention=8, global_attn_every_n_layers=1,
                          reference_compile=False, cls_token_id=2, sep_token_id=3,
                          classifier_pooling="mean")),
        ("sentiment", ["negative", "neutral", "positive"], RobertaForSequenceClassification,
         RobertaConfig(**common, bos_token_id=2, eos_token_id=3, type_vocab_size=1)),
    ):
        config.id2label = dict(enumerate(labels))
        config.label2id = {label: index for index, label in enumerate(labels)}
        target = output / role
        model_type(config).save_pretrained(target)
        tokenizer.save_pretrained(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="Generate data and Compose configuration")
    mode.add_argument("--models-only", type=Path, help="Generate tiny local model weights")
    args = parser.parse_args()
    if args.output:
        prepare(args.output)
    else:
        tiny_models(args.models_only)
