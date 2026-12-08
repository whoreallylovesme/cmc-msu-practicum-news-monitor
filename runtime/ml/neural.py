"""Entity-conditioned Hugging Face encoders for two-level story/comment classification."""

import copy
from contextlib import nullcontext
import gc
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import threading
import time
from urllib.parse import urljoin, urlsplit

import numpy as np

from lib.ml.assets import asset_spec, ensure_asset, file_sha256
from lib.ml.inference import resolve_device
from lib.ml.sentiment import CHOICES, OFF_TOPIC


LOGGER = logging.getLogger(__name__)
MODEL_LOCK = threading.RLock()
INPUT_FORMAT = "target-input-type-story-comment-v3"
FORMAT_VERSION = 3
PROBABILITY_MODEL = "coarse-factorized"
COMPANIONS = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")
_RUNTIME = None


def prepare(config):
    settings = copy.deepcopy(config["student_encoder"])
    weights = settings["model_weights"]
    if weights.get("is_local") and Path(weights["path"]).expanduser().is_dir():
        directory = Path(weights["path"]).expanduser()
        weights["path"] = str(next((directory / name for name in WEIGHT_FILES if (directory / name).is_file()),
                                   directory / WEIGHT_FILES[0]))
    if not weights.get("is_local"):
        parts = urlsplit(weights["path"]).path.split("/")
        if "resolve" in parts:
            revision = parts[parts.index("resolve") + 1]
            if len(revision) != 40 or any(value not in "0123456789abcdef" for value in revision.lower()):
                raise ValueError("Hugging Face assets require an immutable commit revision")
    weight_name = "pytorch_model.bin" if urlsplit(weights["path"]).path.endswith(".bin") else "model.safetensors"
    files = {weight_name: weights}
    companions = settings.get("companion_assets")
    names = tuple(dict.fromkeys(("config.json", *(companions if companions is not None else COMPANIONS))))
    if any(Path(name).name != name or name in WEIGHT_FILES for name in names):
        raise ValueError("Companion assets must use plain, non-weight filenames")
    for name in names:
        spec = copy.deepcopy(settings.get("companion_assets", {}).get(name, {}))
        spec.setdefault("is_local", weights["is_local"])
        if "path" not in spec:
            spec["path"] = (str(Path(weights["path"]).expanduser().parent / name)
                            if spec["is_local"] else urljoin(weights["path"], name))
        files[name] = spec
    for name, spec in files.items():
        if spec["is_local"]:
            path = Path(spec["path"]).expanduser().resolve()
            spec["path"] = str(path)
            if not spec.get("sha256"):
                spec.update(sha256=file_sha256(path), size_bytes=path.stat().st_size)
        maximum = int(settings.get("max_model_bytes", 2 * 1024 ** 3)) if name in WEIGHT_FILES else 16 * 1024 ** 2
        checked = asset_spec(spec, max_bytes=maximum)
        files[name] = {
            "path": checked.path, "is_local": checked.is_local,
            "sha256": checked.sha256, "size_bytes": checked.size_bytes,
        }
    training_mode = settings.get("training_mode", "lora")
    if training_mode not in {"lora", "full"}:
        raise ValueError("Student training_mode must be lora or full")
    input_order = settings.get("input_order", "target_document")
    if input_order not in {"target_document", "document_target"}:
        raise ValueError("Student input_order must be target_document or document_target")
    split_relevance_head = settings.get("split_relevance_head", False)
    if type(split_relevance_head) is not bool:
        raise ValueError("Student split_relevance_head must be a boolean")
    return {
        "files": files,
        "cache_dir": str(Path(settings.get("cache_dir", ".local-data/student-models")).expanduser()),
        "download_timeout": float(settings.get("download_timeout", 180)),
        "max_model_bytes": int(settings.get("max_model_bytes", 2 * 1024 ** 3)),
        "device": settings.get("device", "auto"),
        "dtype": settings.get("dtype", "float32"),
        "threads": int(settings.get("threads", 4)),
        "max_length": int(settings.get("max_length", 512)),
        "batch_size": int(settings.get("batch_size", 4)),
        "training_mode": training_mode,
        "input_order": input_order,
        "split_relevance_head": split_relevance_head,
    }


def _base_identity(bundle):
    return {name: spec["sha256"] for name, spec in bundle["files"].items()}


def _model_directory(bundle):
    digest = hashlib.sha256(json.dumps(_base_identity(bundle), sort_keys=True).encode()).hexdigest()
    cache = Path(os.environ.get("ML_ENCODER_CACHE_DIR", bundle["cache_dir"]))
    directory = cache / digest
    directory.mkdir(parents=True, exist_ok=True)
    for name, source in bundle["files"].items():
        spec = asset_spec(source, max_bytes=bundle["max_model_bytes"] if name in WEIGHT_FILES else 16 * 1024 ** 2)
        path = ensure_asset(spec, cache / "assets", suffix=Path(name).suffix, timeout=bundle["download_timeout"])
        destination = directory / name
        if not destination.is_symlink() or destination.resolve() != path.resolve():
            temporary = directory / (name + ".link")
            temporary.unlink(missing_ok=True)
            temporary.symlink_to(path.resolve())
            os.replace(temporary, destination)
    with (directory / "config.json").open() as handle:
        if json.load(handle).get("model_type") not in {"modernbert", "roberta", "deberta-v2"}:
            raise ValueError("The student requires a supported ModernBERT, RoBERTa or DeBERTa encoder checkpoint")
    return directory


def _device(bundle, torch):
    try:
        return resolve_device(bundle, torch_module=torch, require_available=False)
    except ValueError as error:
        raise ValueError("Student device must be auto, cpu, mps or cuda") from error


def _dropout_overrides(value, model_type="modernbert"):
    if value is None:
        return {}
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value < 1:
        raise ValueError("Student dropout must be null or a finite number in [0, 1)")
    names = (
        "embedding_dropout", "attention_dropout", "mlp_dropout", "classifier_dropout",
    ) if model_type == "modernbert" else (
        "hidden_dropout_prob", "attention_probs_dropout_prob", "pooler_dropout",
    ) if model_type == "deberta-v2" else (
        "hidden_dropout_prob", "attention_probs_dropout_prob", "classifier_dropout",
    )
    return {name: float(value) for name in names}


def _split_relevance_head(original, torch):
    class SplitRelevanceHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.in_features, self.out_features = original.in_features, 4
            self.sentiment = original
            self.relevance = torch.nn.Linear(original.in_features, 1)
            torch.nn.init.zeros_(self.relevance.weight)
            torch.nn.init.zeros_(self.relevance.bias)

        def forward(self, inputs):
            return torch.cat((self.sentiment(inputs), self.relevance(inputs)), dim=-1)

    return SplitRelevanceHead()


def _load(bundle, lora, state=None, dropout=None, *, role="joint"):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict

    torch.set_num_threads(bundle["threads"])
    directory = _model_directory(bundle)
    source_config = json.loads((directory / "config.json").read_text())
    model_type = source_config["model_type"]
    source_labels = {int(key): str(value).lower() for key, value in source_config.get("id2label", {}).items()}
    if role not in {"joint", "relevance", "sentiment"}:
        raise ValueError("Student role must be joint, relevance or sentiment")
    if role != "joint":
        expected = ({0: "entailment", 1: "not_entailment"} if role == "relevance"
                    else {0: "negative", 1: "neutral", 2: "positive"})
        reverse = {str(key).lower(): value for key, value in source_config.get("label2id", {}).items()}
        expected_types = {"modernbert", "deberta-v2"} if role == "relevance" else {"deberta-v2", "roberta"}
        if (model_type not in expected_types or source_labels != expected
                or reverse != {label: index for index, label in expected.items()}):
            raise ValueError(f"Student {role} requires supported pretrained labels and matching label mapping")
        if bundle.get("split_relevance_head", False):
            raise ValueError("Cascade roles cannot use split_relevance_head")
    preserve_sentiment = model_type in {"roberta", "deberta-v2"} and source_labels == {
        0: "negative", 1: "neutral", 2: "positive",
    }
    split_relevance_head = bundle.get("split_relevance_head", False)
    if split_relevance_head and not preserve_sentiment:
        raise ValueError("Student split_relevance_head requires canonical pretrained three-class "
                         "negative/neutral/positive sentiment from RoBERTa or DeBERTa")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    model, loading = AutoModelForSequenceClassification.from_pretrained(
        directory, num_labels=(len(expected) if role != "joint" else 3 if preserve_sentiment else 4),
        local_files_only=True, trust_remote_code=False,
        use_safetensors="model.safetensors" in bundle["files"],
        attn_implementation="eager" if model_type == "deberta-v2" else "sdpa",
        ignore_mismatched_sizes=True, output_loading_info=True,
        **({"reference_compile": False} if model_type == "modernbert" else {}),
        **_dropout_overrides(dropout, model_type),
    )
    classifier = ({"classifier.weight", "classifier.bias"} if model_type != "roberta"
                  else {"classifier.out_proj.weight", "classifier.out_proj.bias"})
    mismatched = set(loading["mismatched_keys"])
    missing = set(loading["missing_keys"])
    unexpected = set(loading["unexpected_keys"])
    ignored = {"decoder.weight", "decoder.bias"} if model_type == "modernbert" else (
        {"deberta.embeddings.position_ids"} if model_type == "deberta-v2" else {
            "roberta.pooler.dense.weight", "roberta.pooler.dense.bias",
        }
    )
    if (mismatched - classifier or missing - classifier or unexpected - ignored or loading.get("error_msgs")):
        raise ValueError("Student checkpoint may only initialize or resize its output classifier; encoder and head must match")
    if role != "joint" and (mismatched or missing):
        raise ValueError(f"Student {role} requires an exact matching pretrained output head and encoder")
    if split_relevance_head and (mismatched & classifier or missing & classifier):
        raise ValueError("Student split_relevance_head requires a matching pretrained three-class sentiment output")
    if mismatched:
        LOGGER.info("Initialized four-class output classifier from a checkpoint with a different label count")
    if preserve_sentiment and role == "joint":
        original = model.classifier.out_proj if model_type == "roberta" else model.classifier
        if split_relevance_head:
            expanded = _split_relevance_head(original, torch)
        else:
            expanded = torch.nn.Linear(original.in_features, 4)
            with torch.no_grad():
                expanded.weight[:3].copy_(original.weight)
                expanded.bias[:3].copy_(original.bias)
                expanded.weight[3].zero_()
                expanded.bias[3].zero_()
        if model_type == "roberta":
            model.classifier.out_proj = expanded
        else:
            model.classifier = expanded
        model.config.num_labels = model.num_labels = 4
    if bundle.get("training_mode", "lora") not in {"lora", "full"}:
        raise ValueError("Student training_mode must be lora or full")
    if bundle.get("training_mode", "lora") == "lora":
        suffixes = (".attn.Wqkv", ".attn.Wo") if model_type == "modernbert" else (
            ".attention.self.query_proj", ".attention.self.value_proj",
        ) if model_type == "deberta-v2" else (
            ".attention.self.query", ".attention.self.value",
        )
        targets = [name for name, module in model.named_modules()
                   if isinstance(module, torch.nn.Linear) and name.endswith(suffixes)]
        if not targets:
            raise ValueError("Student attention projections were not found")
        heads = [name for name in ("head", "pooler", "classifier") if hasattr(model, name)]
        model = get_peft_model(model, LoraConfig(
            task_type="SEQ_CLS", r=lora["rank"], lora_alpha=lora["alpha"],
            lora_dropout=lora["dropout"], target_modules=targets, modules_to_save=heads, bias="none",
        ))
        if state is not None:
            if set(state) != set(get_peft_model_state_dict(model)):
                raise ValueError("Student adapter snapshot does not match its architecture")
            set_peft_model_state_dict(model, {name: torch.from_numpy(value.copy()) for name, value in state.items()})
    elif state is not None:
        model.load_state_dict({name: torch.from_numpy(value.copy()) for name, value in state.items()}, strict=True)
    if bundle["dtype"] not in {"float32", "bfloat16"}:
        raise ValueError("Student dtype must be float32 or bfloat16")
    device = _device(bundle, torch)
    model.to(device=device, dtype=getattr(torch, bundle["dtype"]))
    return model, tokenizer, device


def _examples(items, entity, aliases, input_type="comment"):
    if input_type not in {"story", "comment"}:
        raise ValueError("Student input type must be story or comment")
    targets, documents = [], []
    for item in items:
        target = str(item.get("entity") or entity).strip()
        if not target:
            raise ValueError("The student needs a target entity")
        known_as = aliases if target.casefold() == entity.casefold() else []
        targets.append("Target entity: " + target + ("\nAliases: " + ", ".join(known_as) if known_as else ""))
        if input_type == "story":
            title = item.get("title") or item.get("story_title") or ""
            description = item.get("description") or item.get("text") or ""
            documents.append("Input type: story\nTitle:\n" + str(title) + "\n\nDescription:\n" + str(description))
        else:
            documents.append(
                "Input type: comment\nComment:\n" + str(item.get("text") or "")
                + "\n\nParent comment (context only):\n" + str(item.get("parent_text") or "")
                + "\n\nStory title (context only):\n" + str(item.get("story_title") or "")
            )
    return targets, documents


def _batch(tokenizer, items, entity, aliases, bundle, device, input_type="comment"):
    targets, documents = _examples(items, entity, aliases, input_type=input_type)
    document_first = bundle.get("input_order", "target_document") == "document_target"
    encoded = tokenizer(
        documents if document_first else targets, targets if document_first else documents,
        max_length=bundle["max_length"], truncation="only_first" if document_first else "only_second",
        padding=True, return_tensors="pt", return_token_type_ids=False,
    )
    return {name: value.to(device) for name, value in encoded.items()}


def _state(model):
    from peft import get_peft_model_state_dict

    state = get_peft_model_state_dict(model) if hasattr(model, "peft_config") else model.state_dict()
    return {name: (value.detach().float() if value.is_floating_point() else value.detach()).cpu().numpy().copy()
            for name, value in state.items()}


def _validate_artifact(artifact):
    if "encoder_state" in artifact:
        raise ValueError("Encoder overrides are not supported")
    if artifact.get("input_format") != INPUT_FORMAT or artifact.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported Student input_format/format_version; retrain a two-level artifact")
    if artifact.get("kind") != "encoder" or artifact.get("probability_model") != PROBABILITY_MODEL:
        raise ValueError("Only coarse-factorized encoder artifacts are supported")


def _identity(artifact):
    digest = hashlib.sha256(json.dumps({
        "base": _base_identity(artifact["encoder"]), "lora": artifact["lora"],
        "entity": artifact["entity"], "aliases": artifact["aliases"],
        "input_format": artifact["input_format"], "format_version": artifact["format_version"],
        "probability_model": PROBABILITY_MODEL,
        "training": artifact.get("training"), "runtime": {
            name: artifact["encoder"][name] for name in ("device", "dtype", "max_length", "threads")
        },
        "training_mode": artifact["encoder"].get("training_mode", "lora"),
        "input_order": artifact["encoder"].get("input_order", "target_document"),
        "split_relevance_head": artifact["encoder"].get("split_relevance_head", False),
    }, sort_keys=True).encode())
    for name, value in sorted(artifact["state"].items()):
        digest.update(name.encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _log_probabilities(logits, torch, temperature=1.0):
    if logits.ndim != 2 or logits.shape[-1] != 4:
        raise ValueError("Coarse-factorized student requires four output logits")
    logits = logits.float()
    joint = torch.cat((torch.nn.functional.logsigmoid(-logits[:, 3:])
                       + torch.log_softmax(logits[:, :3], dim=-1),
                       torch.nn.functional.logsigmoid(logits[:, 3:])), dim=-1)
    return joint if temperature == 1 else torch.log_softmax(joint / temperature, dim=-1)


def _weighted_mean(losses, sample_weights):
    if sample_weights is None:
        return losses.mean()
    if sample_weights.shape != losses.shape:
        raise ValueError("Student sample weights must match the per-example losses")
    return (losses * sample_weights.float()).mean()


def _loss(logits, expected, temperature, torch, sample_weights=None):
    log_probabilities = _log_probabilities(logits, torch, temperature)
    if temperature != 1.0:
        expected = expected.pow(1.0 / temperature)
        expected = expected / expected.sum(dim=-1, keepdim=True)
    losses = torch.nn.functional.kl_div(log_probabilities, expected, reduction="none").sum(dim=-1)
    return _weighted_mean(losses, sample_weights) * temperature ** 2


def _story_loss(logits, expected, torch, sample_weights=None):
    if logits.ndim != 2 or logits.shape[-1] != 4:
        raise ValueError("Two-level student requires four output logits")
    losses = torch.nn.functional.binary_cross_entropy_with_logits(
        logits[:, 3].float(), expected.float(), reduction="none",
    )
    return _weighted_mean(losses, sample_weights)


def _training_targets(items, targets):
    targets = np.asarray(targets, dtype=np.float32)
    if (targets.shape != (len(items), len(CHOICES)) or not len(items)
            or not np.isfinite(targets).all() or (targets < 0).any() or (targets.sum(axis=1) <= 0).any()):
        raise ValueError("Training needs finite nonnegative six-class teacher targets")
    targets = targets / targets.sum(axis=1, keepdims=True)
    return np.column_stack((targets[:, :2].sum(axis=1), targets[:, 2],
                            targets[:, 3:OFF_TOPIC].sum(axis=1), targets[:, OFF_TOPIC]))


def _story_training_targets(items, targets):
    targets = np.asarray(targets, dtype=np.float32)
    if (targets.shape != (len(items), len(CHOICES)) or not len(items)
            or not np.isfinite(targets).all() or (targets < 0).any() or (targets.sum(axis=1) <= 0).any()):
        raise ValueError("Story training needs finite nonnegative six-class teacher targets")
    targets = targets / targets.sum(axis=1, keepdims=True)
    return targets[:, OFF_TOPIC].astype(np.float32, copy=True)


def _comment_balancing(targets, balance_relevance=False):
    values = np.asarray(targets, dtype=np.float64)
    if (values.ndim != 2 or values.shape[1] != 4 or not len(values)
            or not np.isfinite(values).all() or (values < 0).any()):
        raise ValueError("Comment class balancing needs finite nonnegative four-class targets")
    labels = np.where(values[:, 3] >= 0.5, 3, values[:, :3].argmax(axis=1))
    counts = np.bincount(labels, minlength=4).astype(np.float64)
    class_weights = np.zeros(4, dtype=np.float64)
    present = counts > 0
    if balance_relevance:
        if not present[3] or not present[:3].any():
            raise ValueError("Comment relevance balancing needs both relevant and off-topic hard examples")
        desired_mass = np.full(4, .5 / present[:3].sum(), dtype=np.float64)
        desired_mass[3] = .5
        class_weights[present] = desired_mass[present] / counts[present]
    else:
        class_weights[present] = 1 / counts[present]
    weights = class_weights[labels]
    normalizer = weights.mean()
    class_weights /= normalizer
    weights /= normalizer
    return weights.astype(np.float32), class_weights


def _story_balancing(targets):
    values = np.asarray(targets, dtype=np.float64)
    if (values.ndim != 1 or not len(values) or not np.isfinite(values).all()
            or ((values < 0) | (values > 1)).any()):
        raise ValueError("Story class balancing needs finite soft binary targets")
    offtopic_mass = float(values.sum())
    relevant_mass = float(len(values) - offtopic_mass)
    if offtopic_mass <= 0 or relevant_mass <= 0:
        raise ValueError("Story class balancing needs both relevant and off-topic mass")
    positive_weight = offtopic_mass / relevant_mass
    weights = np.where(values < 0.5, positive_weight, 1.0)
    weights /= weights.mean()
    if not np.isfinite(positive_weight) or not np.isfinite(weights).all():
        raise ValueError("Story class balancing produced non-finite weights")
    return weights.astype(np.float32), float(positive_weight)


def _snapshot(model, bundle, lora, entity, aliases, training, statistic):
    return {
        "format_version": FORMAT_VERSION, "kind": "encoder", "input_format": INPUT_FORMAT,
        "probability_model": PROBABILITY_MODEL,
        "decision_rule": "marginal-relevance-p-f-below-half-v1", "score_statistic": statistic,
        "entity": entity, "aliases": list(aliases), "encoder": copy.deepcopy(bundle), "lora": dict(lora),
        "state": _state(model), "training": copy.deepcopy(training),
    }


def _optimizer_groups(named, learning_rate, head_learning_rate, pretrained_head_learning_rate=None, *, full=False):
    pretrained_rate = head_learning_rate if pretrained_head_learning_rate is None else float(pretrained_head_learning_rate)
    groups = [{"params": [], "lr": learning_rate},
              {"params": [], "lr": head_learning_rate},
              {"params": [], "lr": pretrained_rate}]
    shared_head = []
    for name, parameter in named:
        components = set(name.split("."))
        if ".lora_" in name:
            index = 0
        elif "relevance" in components:
            index = 1
        elif "sentiment" in components or {"classifier", "dense"} <= components:
            index = 2
        elif full and not {"head", "classifier", "pooler"} & components:
            index = 0
        else:
            index = 1 if "classifier" in components else 2
        groups[index]["params"].append(parameter)
        if index != 0:
            shared_head.append(parameter)
    if pretrained_rate == head_learning_rate:
        groups = [groups[0], {"params": shared_head, "lr": head_learning_rate}]
    return groups


def fit(items, targets, config, prior=None, on_epoch=None, *, stories=None, story_targets=None):
    global _RUNTIME
    settings = config["student_encoder"]
    bundle = prepare(config)
    full = bundle["training_mode"] == "full"
    entity = str(config.get("entity") or "").strip()
    aliases = list(config.get("aliases", []))
    if stories is None or story_targets is None:
        raise ValueError("Training needs non-empty story examples and teacher targets")
    targets = _training_targets(items, targets)
    story_targets = _story_training_targets(stories, story_targets)
    if len(items) < 2 or len(stories) < 2:
        raise ValueError("Training needs at least two train records per level")
    story_task_fraction = settings.get("story_task_fraction")
    if story_task_fraction is not None:
        if (isinstance(story_task_fraction, bool) or not isinstance(story_task_fraction, (int, float))
                or not math.isfinite(story_task_fraction) or not 0 < story_task_fraction < 1):
            raise ValueError("Student story_task_fraction must be null or a finite number in (0, 1)")
        story_task_fraction = float(story_task_fraction)
    task_counts = {"comment": len(items), "story": len(stories)}
    total_items = sum(task_counts.values())
    task_loss_weights = ({task: count / total_items for task, count in task_counts.items()}
                         if story_task_fraction is None else
                         {"comment": 1 - story_task_fraction, "story": story_task_fraction})
    task_loss_scales = ({task: 1.0 for task in task_counts} if story_task_fraction is None else
                        {task: task_loss_weights[task] * total_items / count for task, count in task_counts.items()})
    task_weighting = {
        "story_task_fraction": story_task_fraction,
        "task_loss_weights": task_loss_weights,
        "task_loss_scales": task_loss_scales,
    }
    story_class_balanced = settings.get("story_class_balanced", True)
    if type(story_class_balanced) is not bool:
        raise ValueError("Student story_class_balanced must be a boolean")
    balance_comment_relevance = settings.get("balance_comment_relevance", False)
    if type(balance_comment_relevance) is not bool:
        raise ValueError("Student balance_comment_relevance must be a boolean")
    comment_weights, comment_class_weights = _comment_balancing(targets, balance_relevance=balance_comment_relevance)
    story_weights, story_positive_weight = (_story_balancing(story_targets) if story_class_balanced
                                            else (np.ones(len(story_targets), dtype=np.float32), 1.0))
    balancing = {
        "class_balanced": True,
        "story_class_balanced": story_class_balanced,
        "balance_comment_relevance": balance_comment_relevance,
        "comment_class_weights": comment_class_weights.tolist(),
        "story_positive_weight": story_positive_weight,
    }
    dropout = settings.get("dropout")
    _dropout_overrides(dropout)
    lora = {"rank": int(settings.get("lora_rank", 8)), "alpha": int(settings.get("lora_alpha", 16)),
            "dropout": float(settings.get("lora_dropout", 0.05))}
    if not entity or bundle["max_length"] < 16 or bundle["batch_size"] < 1 or lora["rank"] < 1 or lora["alpha"] < 1 or not 0 <= lora["dropout"] < 1:
        raise ValueError("Student requires an entity and valid input, batch and LoRA settings")
    if prior is not None:
        if "encoder_state" in prior:
            raise ValueError("Encoder overrides are not supported; train from scratch")
        if prior.get("input_format") != INPUT_FORMAT or prior.get("format_version") != FORMAT_VERSION:
            raise ValueError("Student input_format/format_version changed; train from scratch")
        if (prior.get("kind") != "encoder" or not isinstance(prior.get("encoder"), dict)
                or prior.get("probability_model") != PROBABILITY_MODEL):
            raise ValueError("Student base, entity or LoRA architecture changed; train from scratch")
        if prior["encoder"].get("training_mode", "lora") != bundle["training_mode"]:
            raise ValueError("Student training mode changed; train from scratch")
        if prior["encoder"].get("input_order", "target_document") != bundle["input_order"]:
            raise ValueError("Student input order changed; train from scratch")
        if prior["encoder"].get("split_relevance_head", False) != bundle["split_relevance_head"]:
            raise ValueError("Student split relevance head layout changed; train from scratch")
        if (_base_identity(prior["encoder"]) != _base_identity(bundle)
                or prior["entity"] != entity or prior["lora"] != lora):
            raise ValueError("Student base, entity or LoRA architecture changed; train from scratch")
    epochs = int(settings.get("incremental_epochs", 1) if prior is not None else settings.get("epochs", 3))
    accumulation = int(settings.get("gradient_accumulation", 4))
    max_steps = settings.get("max_steps")
    if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
        raise ValueError("Student max_steps must be null or a positive integer")
    temperature = float(settings.get("distillation_temperature", 1.0))
    if epochs < 1 or accumulation < 1 or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Student epochs, accumulation and distillation temperature must be positive")
    warmup_ratio = settings.get("warmup_ratio", 0.)
    if (isinstance(warmup_ratio, bool) or not isinstance(warmup_ratio, (int, float))
            or not math.isfinite(warmup_ratio) or not 0 <= warmup_ratio < 1):
        raise ValueError("Student warmup_ratio must be a finite number in [0, 1)")
    train_lora = settings.get("train_lora", True)
    amp_dtype = settings.get("amp_dtype")
    if type(train_lora) is not bool:
        raise ValueError("train_lora must be a boolean")
    if amp_dtype not in {None, "bfloat16"} or amp_dtype is not None and bundle["dtype"] != "float32":
        raise ValueError("amp_dtype must be null or bfloat16 with float32 model parameters")
    started = time.perf_counter()
    with MODEL_LOCK:
        import torch

        seed = int(settings.get("seed", 42))
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        _RUNTIME = None
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        model, tokenizer, device = _load(bundle, lora, prior["state"] if prior is not None else None, dropout=dropout)
        if not train_lora and not full:
            for name, parameter in model.named_parameters():
                if ".lora_" in name:
                    parameter.requires_grad_(False)
        device_type = torch.device(device).type
        if amp_dtype is not None and (device_type not in {"cpu", "cuda"}
                                      or device_type == "cuda" and not torch.cuda.is_bf16_supported()):
            raise ValueError("bfloat16 autocast requires a supported CPU or CUDA device")
        if settings.get("gradient_checkpointing", False):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        named = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
        learning_rate = float(settings.get("learning_rate", 0.0003))
        head_learning_rate = float(settings.get("head_learning_rate", 0.001))
        pretrained_head_learning_rate = settings.get("pretrained_head_learning_rate")
        pretrained_head_learning_rate = (head_learning_rate if pretrained_head_learning_rate is None
                                         else float(pretrained_head_learning_rate))
        optimizer = torch.optim.AdamW(
            _optimizer_groups(named, learning_rate, head_learning_rate, pretrained_head_learning_rate, full=full),
            weight_decay=float(settings.get("weight_decay", 0.01)),
        )
        LOGGER.info("Student encoder: %s fine-tuning, AMP %s", bundle["training_mode"], amp_dtype or "disabled")
        model.train()
        tagged = [("comment", index) for index in range(len(items))]
        tagged += [("story", index) for index in range(len(stories))]
        task_data = (("comment", items, targets, comment_weights),
                     ("story", stories, story_targets, story_weights))
        total_loss, batches, steps, seen, completed_epochs = 0.0, 0, 0, 0, 0
        count = math.ceil(len(tagged) / bundle["batch_size"])
        planned_steps = epochs * math.ceil(count / accumulation)
        if max_steps is not None:
            planned_steps = min(planned_steps, max_steps)
        scheduler = None
        warmup_steps = max(1, round(planned_steps * warmup_ratio)) if warmup_ratio and planned_steps > 1 else 0
        if warmup_steps:
            from transformers import get_linear_schedule_with_warmup

            scheduler = get_linear_schedule_with_warmup(
                optimizer, warmup_steps, planned_steps,
            )
        log_every = int(settings.get("log_every_steps", 50))
        training_started = time.perf_counter()
        training = {}
        for epoch in range(epochs):
            order = rng.permutation(len(tagged))
            optimizer.zero_grad(set_to_none=True)
            epoch_loss = 0.0
            for batch_index, start in enumerate(range(0, len(tagged), bundle["batch_size"])):
                selected = order[start:start + bundle["batch_size"]]
                selected_records = [tagged[int(index)] for index in selected]
                group_start = (batch_index // accumulation) * accumulation * bundle["batch_size"]
                group_items = min(accumulation * bundle["batch_size"], len(tagged) - group_start)
                terms = []
                with torch.autocast(device_type=device_type, dtype=torch.bfloat16) if amp_dtype is not None else nullcontext():
                    for input_type, source, expected_values, weight_values in task_data:
                        indices = [index for task, index in selected_records if task == input_type]
                        if not indices:
                            continue
                        batch = _batch(tokenizer, [source[index] for index in indices], entity, aliases,
                                       bundle, device, input_type=input_type)
                        logits = model(**batch).logits
                        expected = torch.as_tensor(expected_values[indices], device=device, dtype=torch.float32)
                        sample_weights = torch.as_tensor(weight_values[indices], device=device, dtype=torch.float32)
                        loss = (_story_loss(logits, expected, torch, sample_weights=sample_weights)
                                if input_type == "story"
                                else _loss(logits, expected, temperature, torch, sample_weights=sample_weights))
                        if story_task_fraction is not None:
                            loss = loss * task_loss_scales[input_type]
                        terms.append((loss, len(indices)))
                combined_loss = sum(loss * size for loss, size in terms) / len(selected)
                if not torch.isfinite(combined_loss):
                    raise ValueError("Student training produced a non-finite loss")
                sum(loss * size / group_items for loss, size in terms).backward()
                value = float(combined_loss.detach().cpu())
                epoch_loss += value
                total_loss += value
                batches += 1
                seen += len(selected)
                if (batch_index + 1) % accumulation == 0 or batch_index + 1 == count:
                    torch.nn.utils.clip_grad_norm_([parameter for _, parameter in named], float(settings.get("max_grad_norm", 1.0)))
                    optimizer.step()
                    if scheduler is not None:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    steps += 1
                    if steps == 1 or log_every > 0 and steps % log_every == 0:
                        elapsed = time.perf_counter() - training_started
                        LOGGER.info("Student step %d/%d: loss %.5f, examples %d, elapsed %.1fs, ETA %.1fs",
                                    steps, planned_steps, value, seen, elapsed, elapsed / steps * (planned_steps - steps))
                    if max_steps is not None and steps >= max_steps:
                        break
            if batch_index + 1 == count:
                completed_epochs += 1
            LOGGER.info("Student epoch %d/%d: loss %.5f, optimizer steps %d", epoch + 1, epochs, epoch_loss / (batch_index + 1), steps)
            training = {"max_steps": max_steps, "optimizer_steps": steps, "examples_seen": seen,
                        "epochs_requested": epochs, "epochs_completed": completed_epochs,
                        "seed": seed, "gradient_accumulation": accumulation,
                        "distillation_temperature": temperature,
                        "gradient_checkpointing": bool(settings.get("gradient_checkpointing", False)),
                         "amp_dtype": amp_dtype, "probability_model": PROBABILITY_MODEL,
                         "training_mode": bundle["training_mode"],
                         "warmup_ratio": float(warmup_ratio),
                         "warmup_steps": warmup_steps,
                         **balancing,
                         **task_weighting,
                        "optimizer": {"name": "AdamW", "state_restored": False,
                                      "learning_rate": learning_rate,
                                      "head_learning_rate": head_learning_rate,
                                      "pretrained_head_learning_rate": pretrained_head_learning_rate,
                                      "weight_decay": float(settings.get("weight_decay", 0.01)),
                                      "max_grad_norm": float(settings.get("max_grad_norm", 1.0))}}
            if dropout is not None:
                training["dropout"] = float(dropout)
            if on_epoch is not None:
                model.eval()
                checkpoint = _snapshot(model, bundle, lora, entity, aliases, training, config.get("score_statistic", "mean"))
                _RUNTIME = (_identity(checkpoint), model, tokenizer, device)
                try:
                    on_epoch(checkpoint, {"epoch": epoch + 1, "objective": epoch_loss / (batch_index + 1),
                                          "elapsed_seconds": time.perf_counter() - started, **training})
                finally:
                    _RUNTIME = None
                    model.train()
            if max_steps is not None and steps >= max_steps:
                break
        model.eval()
        artifact = _snapshot(model, bundle, lora, entity, aliases, training, config.get("score_statistic", "mean"))
        _RUNTIME = (_identity(artifact), model, tokenizer, device)
        checkpoint_bytes = sum(value.nbytes for value in artifact["state"].values())
        optimization = {
            "trainable_parameters": sum(parameter.numel() for _, parameter in named),
            "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
            "adapter_bytes": 0 if full else checkpoint_bytes, "checkpoint_bytes": checkpoint_bytes,
            "epochs": completed_epochs, "epochs_requested": epochs, "max_steps": max_steps,
            "iterations": steps, "examples_seen": seen, "objective": total_loss / batches,
            "warm_started": prior is not None, "base_encoder_frozen": not full,
            "training_mode": bundle["training_mode"],
            "warmup_ratio": float(warmup_ratio),
            "warmup_steps": warmup_steps,
            "training_method": "Story relevance soft binary Teacher F; comment joint Teacher A-F coarse KL distillation",
            "amp_dtype": amp_dtype, "probability_model": PROBABILITY_MODEL,
            **balancing,
            **task_weighting,
            "encoder_sha256": next(bundle["files"][name]["sha256"] for name in WEIGHT_FILES if name in bundle["files"]),
            "elapsed_seconds": time.perf_counter() - started, "device": device,
            "optimizer": copy.deepcopy(training["optimizer"]),
        }
        if "dropout" in training:
            optimization["dropout"] = training["dropout"]
        return artifact, optimization


def _predict_logits(artifact, items, input_type):
    global _RUNTIME
    _validate_artifact(artifact)
    if not items:
        return np.empty((0, 4), dtype=np.float32)
    with MODEL_LOCK:
        import torch

        identity = _identity(artifact)
        if _RUNTIME is None or _RUNTIME[0] != identity:
            _RUNTIME = None
            gc.collect()
            model, tokenizer, device = _load(artifact["encoder"], artifact["lora"], artifact["state"])
            model.eval()
            _RUNTIME = (identity, model, tokenizer, device)
        _, model, tokenizer, device = _RUNTIME
        values = []
        size = artifact["encoder"]["batch_size"]
        with torch.inference_mode():
            for start in range(0, len(items), size):
                batch = _batch(tokenizer, items[start:start + size], artifact["entity"], artifact["aliases"],
                               artifact["encoder"], device, input_type=input_type)
                values.append(model(**batch).logits.float().cpu().numpy())
        logits = np.concatenate(values)
        if not np.isfinite(logits).all():
            raise ValueError("Student inference produced non-finite logits")
        return logits


def predict(artifact, items):
    import torch

    logits = torch.from_numpy(_predict_logits(artifact, items, "comment"))
    coarse = _log_probabilities(logits, torch).exp()
    probabilities = coarse.new_zeros((len(coarse), len(CHOICES)))
    probabilities[:, [0, 2, 4, OFF_TOPIC]] = coarse
    values = probabilities.numpy().astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Student inference produced non-finite probabilities")
    return values


def predict_stories(artifact, items):
    import torch

    logits = torch.from_numpy(_predict_logits(artifact, items, "story"))
    offtopic = logits[:, 3].sigmoid().numpy().astype(np.float64)
    probabilities = np.column_stack((1 - offtopic, offtopic))
    if not np.isfinite(probabilities).all():
        raise ValueError("Student story inference produced non-finite probabilities")
    return probabilities
