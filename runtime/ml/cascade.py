"""Opt-in, two-encoder student; no model objects are stored in artifacts.

All fit functions take the full service config: entity, aliases, and
student_relevance / student_sentiment (ordinary student_encoder settings).
The fixed roles are a pretrained NLI2 encoder + LoRA and sentiment3 + full tuning.
fit_role callbacks receive complete *role* snapshots for private dev selection.
predict_role returns normalized probabilities in LABELS order; compose consumes them.
make_artifact combines selected roles with the full config, without copying state.
Root fit uses fixed epochs and deliberately rejects root on_epoch callbacks.
"""

import copy
from contextlib import nullcontext
import gc
import hashlib
import json
import math
import time

import numpy as np

import neural


FORMAT_VERSION = 4
INPUT_FORMAT = "cascade-current-comment-document-hypothesis-v1"
LABELS = {"relevance": ["relevant", "offtopic"],
          "sentiment": ["negative", "neutral", "positive"]}
MAX_CHECKPOINT_BYTES = 950_000_000  # Leave headroom below SQLite's usual 1GB BLOB limit.
_RUNTIME = {}
_ACTIVE_ROOT = None


def clear_cache():
    global _ACTIVE_ROOT
    with neural.MODEL_LOCK:
        _RUNTIME.clear()
        _ACTIVE_ROOT = None


def _validate_role(artifact):
    role = artifact.get("role")
    if (role not in LABELS or artifact.get("kind") != "encoder"
            or artifact.get("format_version") != FORMAT_VERSION
            or artifact.get("input_format") != INPUT_FORMAT
            or artifact.get("labels") != LABELS[role]
            or "encoder_state" in artifact or "state_sha256" not in artifact
            or artifact.get("encoder", {}).get("training_mode") != ("lora" if role == "relevance" else "full")
            or artifact["encoder"].get("input_order") != "document_target"
            or artifact["encoder"].get("split_relevance_head", False)):
        raise ValueError("Unsupported cascade role semantics; train from scratch")
    return role


def _identity(artifact):
    """Cheap runtime key: state is hashed once at snapshot creation, not per page."""
    return hashlib.sha256(json.dumps({
        "state": artifact["state_sha256"], "role": artifact["role"], "labels": artifact["labels"],
        "entity": artifact["entity"], "aliases": artifact["aliases"], "lora": artifact["lora"],
        "input_format": artifact["input_format"], "format_version": artifact["format_version"],
        "base": neural._base_identity(artifact["encoder"]),
        "runtime": {key: value for key, value in artifact["encoder"].items() if key != "files"},
    }, sort_keys=True).encode()).hexdigest()


def _prepare(role, config, prior):
    if role not in LABELS:
        raise ValueError("Cascade role must be relevance or sentiment")
    settings = copy.deepcopy(config["student_" + role])
    mode = "lora" if role == "relevance" else "full"
    settings.setdefault("training_mode", mode)
    settings.setdefault("input_order", "document_target")
    bundle = neural.prepare({"student_encoder": settings})
    if (bundle["training_mode"] != mode or bundle["input_order"] != "document_target"
            or bundle["split_relevance_head"]):
        raise ValueError("Cascade requires relevance LoRA, sentiment full, document_target and unsplit heads")
    entity = str(config.get("entity") or "").strip()
    aliases = list(config.get("aliases", []))
    lora = {"rank": int(settings.get("lora_rank", 8)), "alpha": int(settings.get("lora_alpha", 16)),
            "dropout": float(settings.get("lora_dropout", .05))}
    if (not entity or bundle["max_length"] < 16 or bundle["batch_size"] < 1
            or lora["rank"] < 1 or lora["alpha"] < 1 or not 0 <= lora["dropout"] < 1):
        raise ValueError("Cascade requires valid entity, input, batch and LoRA settings")
    if prior is not None:
        if (_validate_role(prior) != role or prior["entity"] != entity or prior["aliases"] != aliases
                or neural._base_identity(prior["encoder"]) != neural._base_identity(bundle)
                or prior["lora"] != lora
                or any(prior["encoder"].get(key) != bundle[key] for key in
                       ("training_mode", "input_order", "split_relevance_head"))):
            raise ValueError("Cascade base, entity, aliases or role architecture changed; train from scratch")
    return settings, bundle, lora


def _batch(tokenizer, items, config, bundle, device, role, input_type):
    if input_type not in {"comment", "story"} or (role == "sentiment" and input_type == "story"):
        raise ValueError("Cascade sentiment cannot process stories; expected comment or relevance story")
    entity = " ".join(str(config.get("entity") or "").split())
    aliases = [" ".join(alias.split()) for alias in config.get("aliases", []) if alias.strip()]
    _, documents = neural._examples(items, entity, aliases, input_type)
    if input_type == "comment":
        documents = [document.replace("Input type: comment\nComment:\n", "CURRENT COMMENT:\n", 1)
                     for document in documents]
    targets = []
    for item in items:
        target = " ".join(str(item.get("entity") or entity).split())
        if not target:
            raise ValueError("The student needs a target entity")
        known_as = aliases if target.casefold() == entity.casefold() else []
        phrase = target + (" (" + ", ".join(known_as) + ")" if known_as else "")
        if role == "relevance":
            phrase = (f"The current comment refers to {phrase}." if input_type == "comment"
                      else f"The story is about {phrase}.")
        targets.append(phrase)
    encoded = tokenizer(documents, targets, max_length=bundle["max_length"], truncation="only_first",
                        padding=True, return_tensors="pt", return_token_type_ids=False)
    return {name: value.to(device) for name, value in encoded.items()}


def _weights(expected, balanced):
    if type(balanced) is not bool:
        raise ValueError("Cascade class_balanced settings must be booleans")
    labels = ((expected[:, 1] >= .5).astype(np.int64) if expected.shape[1] == 2 else expected.argmax(axis=1))
    counts = np.bincount(labels, minlength=expected.shape[1])
    weights = np.ones(expected.shape[1], dtype=np.float32)
    if balanced:
        present = counts > 0
        weights[present] = len(labels) / (present.sum() * counts[present])
    return weights[labels], counts.tolist(), weights.tolist()


def _datasets(role, items, targets, stories, story_targets):
    coarse = neural._training_targets(items, targets)
    relevant = coarse[:, 3] < .5
    counts = {"input_comment_examples": len(items), "teacher_relevant_comments": int(relevant.sum()),
              "teacher_offtopic_comments": int((~relevant).sum())}
    if role == "sentiment":
        if stories is not None or story_targets is not None:
            raise ValueError("Cascade sentiment training cannot use stories")
        source = [item for item, accepted in zip(items, relevant) if accepted]
        expected = coarse[relevant, :3]
        expected = expected / expected.sum(axis=1, keepdims=True)
        datasets = [("comment", source, expected)]
    else:
        datasets = [("comment", items, np.column_stack((1 - coarse[:, 3], coarse[:, 3])))]
        if (stories is None) != (story_targets is None):
            raise ValueError("Gate needs one teacher target per story")
        if stories is not None:
            offtopic = neural._story_training_targets(stories, story_targets)
            datasets.append(("story", stories, np.column_stack((1 - offtopic, offtopic))))
    counts.update(comment_training_examples=len(datasets[0][1]),
                  story_training_examples=sum(len(source) for task, source, _ in datasets if task == "story"))
    counts["training_examples"] = counts["comment_training_examples"] + counts["story_training_examples"]
    return datasets, counts


def _loss(role, logits, expected, temperature, torch):
    if role == "relevance":
        return torch.nn.functional.binary_cross_entropy_with_logits(
            logits[:, 0].float() - logits[:, 1].float(), expected[:, 0], reduction="none",
        )
    softened = expected.pow(1 / temperature)
    softened = softened / softened.sum(dim=1, keepdim=True)
    return torch.nn.functional.kl_div(torch.log_softmax(logits.float() / temperature, dim=1),
                                      softened, reduction="none").sum(dim=1) * temperature ** 2


def _amp_dtype(requested, device_type, torch):
    if requested == "auto":
        # Apple MPS and ordinary CPUs use FP32; supported CUDA keeps the
        # development study's BF16 autocast without a CUDA-only default.
        return "bfloat16" if device_type == "cuda" and torch.cuda.is_bf16_supported() else None
    if requested is not None and (device_type not in {"cpu", "cuda"}
                                 or device_type == "cuda" and not torch.cuda.is_bf16_supported()):
        raise ValueError("Cascade bfloat16 autocast requires a supported CPU or CUDA device")
    return requested


def _snapshot(role, model, bundle, lora, config, optimization):
    state = neural._state(model)
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(json.dumps([name, value.dtype.str, value.shape]).encode())
        digest.update(memoryview(np.ascontiguousarray(value)).cast("B"))
    count = sum(value.nbytes for value in state.values())
    optimization = {**optimization, "checkpoint_bytes": count,
                    "adapter_bytes": count if role == "relevance" else 0}
    return {
        "kind": "encoder", "role": role, "format_version": FORMAT_VERSION, "input_format": INPUT_FORMAT,
        "labels": list(LABELS[role]), "entity": str(config["entity"]).strip(),
        "aliases": list(config.get("aliases", [])), "encoder": copy.deepcopy(bundle), "lora": dict(lora),
        "state": state, "state_sha256": digest.hexdigest(), "optimization": copy.deepcopy(optimization),
    }


def fit_role(role, items, targets, config, prior=None, on_epoch=None, *, stories=None, story_targets=None):
    """Fit one role from six-slot Teacher targets using the full service config.

    Only relevance accepts optional stories. Sentiment filters Teacher PF < .5;
    an all-F incremental batch returns the prior role unchanged plus skip metadata.
    Callback signature: on_epoch(role_artifact, optimization_with_epoch).
    Optimizer state is not restored. No training history or split selection occurs here.
    """
    settings, bundle, lora = _prepare(role, config, prior)
    datasets, counts = _datasets(role, items, targets, stories, story_targets)
    epochs = int(settings.get("incremental_epochs", 1) if prior is not None else settings.get("epochs", 3))
    accumulation = int(settings.get("gradient_accumulation", 4))
    max_steps = settings.get("max_steps")
    temperature = float(settings.get("distillation_temperature", 1.))
    warmup = settings.get("warmup_ratio", 0.)
    requested_amp = settings.get("amp_dtype")
    if (epochs < 1 or accumulation < 1 or not math.isfinite(temperature) or temperature <= 0
            or max_steps is not None and (type(max_steps) is not int or max_steps < 1)
            or isinstance(warmup, bool) or not isinstance(warmup, (int, float))
            or not math.isfinite(warmup) or not 0 <= warmup < 1):
        raise ValueError("Cascade requires positive epochs, accumulation, temperature, max_steps and valid warmup_ratio")
    if requested_amp not in {None, "auto", "bfloat16"} or requested_amp is not None and bundle["dtype"] != "float32":
        raise ValueError("Cascade amp_dtype requires auto or bfloat16 with float32 parameters")
    if not counts["comment_training_examples"] and role == "sentiment":
        if prior is None:
            raise ValueError("Sentiment training needs Teacher-relevant comments")
        return prior, {**prior["optimization"], **counts, "skipped": True,
                       "reason": "No new Teacher-relevant comments", "optimizer_steps": 0, "examples_seen": 0,
                       "warm_started": True, "epochs_requested": 0, "epochs_completed": 0,
                       "objective": None, "elapsed_seconds": 0., "trainable_parameters": 0,
                       "class_counts": {"comment": [0, 0, 0]}, "class_weights": {"comment": [1., 1., 1.]}}
    class_counts, class_weights, data = {}, {}, []
    for task, source, expected in datasets:
        balanced = settings.get("story_class_balanced", True) if task == "story" else settings.get("class_balanced", True)
        weights, class_counts[task], class_weights[task] = _weights(expected, balanced)
        data.append((task, source, expected, weights))
    tagged = [(task, index) for task, (_, source, _, _) in enumerate(data) for index in range(len(source))]
    fraction = settings.get("story_task_fraction")
    if fraction is not None and (role != "relevance" or len(data) != 2 or isinstance(fraction, bool)
                                 or not isinstance(fraction, (int, float)) or not 0 < fraction < 1):
        raise ValueError("Gate story_task_fraction requires stories and a finite fraction in (0, 1)")
    scales = ([1., 1.] if fraction is None else
              [(1 - fraction) * len(tagged) / len(data[0][1]), fraction * len(tagged) / len(data[1][1])])
    task_scales = {task: scales[index] for index, (task, _, _, _) in enumerate(data)}
    task_weights = {task: task_scales[task] * len(source) / len(tagged) for task, source, _, _ in data}
    started = time.perf_counter()
    with neural.MODEL_LOCK:
        import torch

        clear_cache()
        neural._RUNTIME = None
        gc.collect()
        seed = int(settings.get("seed", 42))
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model, tokenizer, device = neural._load(bundle, lora, prior["state"] if prior is not None else None,
                                                dropout=settings.get("dropout"), role=role)
        try:
            device_type = torch.device(device).type
            amp = _amp_dtype(requested_amp, device_type, torch)
            if settings.get("gradient_checkpointing", False):
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            named = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
            lr = float(settings.get("learning_rate", .0003 if role == "relevance" else .00001))
            head_lr = float(settings.get("head_learning_rate", lr))
            pretrained_lr = settings.get("pretrained_head_learning_rate")
            # Unlike the legacy joint model, neither cascade classifier has a
            # newly initialized relevance output. All shared head parameters
            # must keep the gentle pretrained rate, including out_proj.
            effective_head_lr = head_lr if pretrained_lr is None else float(pretrained_lr)
            optimizer = torch.optim.AdamW(neural._optimizer_groups(
                named, lr, effective_head_lr, pretrained_lr, full=role == "sentiment",
            ), weight_decay=float(settings.get("weight_decay", .01)))
            batches_per_epoch = math.ceil(len(tagged) / bundle["batch_size"])
            planned = epochs * math.ceil(batches_per_epoch / accumulation)
            planned = min(planned, max_steps) if max_steps is not None else planned
            warmup_steps = max(1, round(planned * warmup)) if warmup and planned > 1 else 0
            scheduler = None
            if warmup_steps:
                from transformers import get_linear_schedule_with_warmup

                scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, planned)
            steps, seen, batches, total_loss, completed = 0, 0, 0, 0., 0
            for epoch in range(epochs):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                order = rng.permutation(len(tagged))
                epoch_loss = 0.
                for batch_index, start in enumerate(range(0, len(tagged), bundle["batch_size"])):
                    selected = [tagged[int(index)] for index in order[start:start + bundle["batch_size"]]]
                    group_start = batch_index // accumulation * accumulation * bundle["batch_size"]
                    group_items = min(accumulation * bundle["batch_size"], len(tagged) - group_start)
                    terms = []
                    with torch.autocast(device_type=device_type, dtype=torch.bfloat16) if amp else nullcontext():
                        for task_index, (task, source, expected, weights) in enumerate(data):
                            indices = [index for selected_task, index in selected if selected_task == task_index]
                            if not indices:
                                continue
                            batch = _batch(tokenizer, [source[index] for index in indices], config,
                                           bundle, device, role, task)
                            target = torch.as_tensor(expected[indices], device=device, dtype=torch.float32)
                            losses = _loss(role, model(**batch).logits, target, temperature, torch)
                            weight = torch.as_tensor(weights[indices], device=device)
                            terms.append((losses * weight).sum() * scales[task_index])
                        loss_sum = sum(terms)
                    if not torch.isfinite(loss_sum):
                        raise ValueError("Cascade training produced a non-finite loss")
                    (loss_sum / group_items).backward()
                    value = float(loss_sum.detach().cpu()) / len(selected)
                    epoch_loss += value
                    total_loss += value
                    seen += len(selected)
                    batches += 1
                    if (batch_index + 1) % accumulation == 0 or batch_index + 1 == batches_per_epoch:
                        torch.nn.utils.clip_grad_norm_([p for _, p in named], float(settings.get("max_grad_norm", 1.)))
                        optimizer.step()
                        if scheduler is not None:
                            scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                        steps += 1
                        log_every = int(settings.get("log_every_steps", 50))
                        if steps == 1 or log_every > 0 and steps % log_every == 0:
                            neural.LOGGER.info("Cascade %s step %d/%d: loss %.5f", role, steps, planned, value)
                        if max_steps is not None and steps >= max_steps:
                            break
                completed += int(batch_index + 1 == batches_per_epoch)
                optimization = {
                    **counts, "role": role, "class_counts": class_counts, "class_weights": class_weights,
                    "trainable_parameters": sum(p.numel() for _, p in named),
                    "total_parameters": sum(p.numel() for p in model.parameters()),
                    "training_mode": bundle["training_mode"], "base_encoder_frozen": role == "relevance",
                    "epochs_requested": epochs, "epochs_completed": completed, "optimizer_steps": steps,
                    "max_steps": max_steps, "examples_seen": seen, "objective": total_loss / batches,
                    "warm_started": prior is not None, "seed": seed, "gradient_accumulation": accumulation,
                    "warmup_steps": warmup_steps, "warmup_ratio": warmup, "amp_dtype": amp,
                    "requested_amp_dtype": requested_amp,
                    "distillation_temperature": temperature, "story_task_fraction": fraction,
                    "task_loss_weights": task_weights, "task_loss_scales": task_scales,
                    "training_method": ("Binary Teacher relevance BCE" if role == "relevance"
                                        else "Teacher-relevant conditional three-polarity KL"),
                    "optimizer": {"name": "AdamW", "state_restored": False, "learning_rate": lr,
                                  "head_learning_rate": effective_head_lr, "requested_head_learning_rate": head_lr,
                                  "pretrained_head_learning_rate": pretrained_lr},
                    "elapsed_seconds": time.perf_counter() - started, "device": str(device), "skipped": False,
                }
                model.eval()
                artifact = _snapshot(role, model, bundle, lora, config, optimization)
                if on_epoch is not None:
                    _RUNTIME[role] = (_identity(artifact), model, tokenizer, device)
                    try:
                        on_epoch(artifact, {**artifact["optimization"], "epoch": epoch + 1,
                                            "objective": epoch_loss / (batch_index + 1)})
                    finally:
                        clear_cache()
                if max_steps is not None and steps >= max_steps:
                    break
            return artifact, copy.deepcopy(artifact["optimization"])
        finally:
            clear_cache()


def predict_role_logits(artifact, items, input_type="comment"):
    """Raw logits: NLI [entailment, not_entailment] or [negative, neutral, positive]."""
    role = _validate_role(artifact)
    if input_type not in {"story", "comment"} or role == "sentiment" and input_type == "story":
        raise ValueError("Cascade sentiment cannot process stories")
    if not items:
        return np.empty((0, len(LABELS[role])), dtype=np.float32)
    with neural.MODEL_LOCK:
        import torch

        neural._RUNTIME = None
        identity = _identity(artifact)
        if role not in _RUNTIME or _RUNTIME[role][0] != identity:
            _RUNTIME.pop(role, None)
            gc.collect()
            model, tokenizer, device = neural._load(artifact["encoder"], artifact["lora"], artifact["state"], role=role)
            model.eval()
            _RUNTIME[role] = (identity, model, tokenizer, device)
        _, model, tokenizer, device = _RUNTIME[role]
        values = []
        with torch.inference_mode():
            for start in range(0, len(items), artifact["encoder"]["batch_size"]):
                batch = _batch(tokenizer, items[start:start + artifact["encoder"]["batch_size"]], artifact,
                               artifact["encoder"], device, role, input_type)
                values.append(model(**batch).logits.float().cpu().numpy())
        logits = np.concatenate(values)
        if logits.shape != (len(items), len(LABELS[role])) or not np.isfinite(logits).all():
            raise ValueError("Cascade inference produced invalid logits")
        return logits


def predict_role(artifact, items, input_type="comment"):
    """Normalized (N,2) [relevant, offtopic] or (N,3) [negative, neutral, positive].

    No thresholding: entailment is relevant, not_entailment is offtopic.
    Sentiment inference runs on every supplied comment, regardless of Gate output.
    """
    role = _validate_role(artifact)
    return _probabilities(predict_role_logits(artifact, items, input_type), len(LABELS[role]))


def _probabilities(logits, width):
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != width or not np.isfinite(values).all():
        raise ValueError("Cascade requires finite role logits with the correct class count")
    values = np.exp(values - values.max(axis=1, keepdims=True))
    return values / values.sum(axis=1, keepdims=True)


def _normalized_probabilities(probabilities, width):
    values = np.asarray(probabilities, dtype=np.float64)
    if (values.ndim != 2 or values.shape[1] != width or not np.isfinite(values).all()
            or (values < 0).any() or not np.allclose(values.sum(axis=1), 1., rtol=1e-6, atol=1e-8)):
        raise ValueError("Cascade requires finite normalized nonnegative role probabilities")
    return values / values.sum(axis=1, keepdims=True)


def compose(relevance_probabilities, sentiment_probabilities):
    """Soft A/B/C/D/E/F joint from normalized role probabilities, never from logits."""
    gate = _normalized_probabilities(relevance_probabilities, 2)
    tone = _normalized_probabilities(sentiment_probabilities, 3)
    if len(gate) != len(tone):
        raise ValueError("Cascade gate and sentiment row counts must match")
    values = np.zeros((len(gate), 6), dtype=np.float64)
    values[:, [0, 2, 4]] = gate[:, :1] * tone
    values[:, 5] = gate[:, 1]
    return values


def assemble(relevance, sentiment, score_statistic="mean"):
    """Package independently selected role snapshots; histories remain main-managed."""
    if (_validate_role(relevance) != "relevance" or _validate_role(sentiment) != "sentiment"
            or relevance["entity"] != sentiment["entity"] or relevance["aliases"] != sentiment["aliases"]):
        raise ValueError("Cascade needs matching relevance and sentiment roles")
    if score_statistic not in {"mean", "median"}:
        raise ValueError("score_statistic must be mean or median")
    roles = {"relevance": relevance, "sentiment": sentiment}
    count = sum(value.nbytes for artifact in roles.values() for value in artifact["state"].values())
    if count > MAX_CHECKPOINT_BYTES:
        raise ValueError("Cascade raw checkpoint exceeds the safe SQLite BLOB budget")
    return {
        "kind": "encoder", "architecture": "cascade", "format_version": FORMAT_VERSION,
        "input_format": INPUT_FORMAT, "probability_model": neural.PROBABILITY_MODEL,
        "decision_rule": "marginal-relevance-p-f-below-half-v1", "score_statistic": score_statistic,
        "entity": relevance["entity"], "aliases": list(relevance["aliases"]), "roles": roles,
        "checkpoint_bytes": count,
        "training": {"roles": {role: copy.deepcopy(artifact["optimization"]) for role, artifact in roles.items()},
                     "checkpoint_bytes": count},
    }


def make_artifact(relevance_role, sentiment_role, config):
    """Build root v4 from selected roles and the full service config, without training."""
    if config.get("architecture") != "cascade":
        raise ValueError("make_artifact requires architecture=cascade")
    root = assemble(relevance_role, sentiment_role, config.get("score_statistic", "mean"))
    if root["entity"] != str(config.get("entity") or "").strip() or root["aliases"] != list(config.get("aliases", [])):
        raise ValueError("Cascade role entity and aliases must match the common config")
    return root


def _activate(root):
    global _ACTIVE_ROOT
    if (root.get("architecture") != "cascade" or root.get("kind") != "encoder"
            or root.get("format_version") != FORMAT_VERSION or root.get("input_format") != INPUT_FORMAT
            or root.get("probability_model") != neural.PROBABILITY_MODEL
            or set(root.get("roles", {})) != set(LABELS)):
        raise ValueError("Unsupported cascade architecture; train from scratch")
    for role, artifact in root["roles"].items():
        if (_validate_role(artifact) != role or artifact["entity"] != root["entity"]
                or artifact["aliases"] != root["aliases"]):
            raise ValueError("Cascade role semantics changed; train from scratch")
    identity = tuple(_identity(root["roles"][role]) for role in LABELS)
    if _ACTIVE_ROOT != identity:
        clear_cache()
        _ACTIVE_ROOT = identity


def fit(items, targets, config, prior=None, on_epoch=None, *, stories=None, story_targets=None):
    """Train fixed epochs sequentially; use fit_role + make_artifact for dev selection."""
    if config.get("architecture") != "cascade" or on_epoch is not None:
        raise ValueError("Cascade root requires architecture=cascade and no on_epoch; use fit_role for dev selection")
    with neural.MODEL_LOCK:
        if prior is not None:
            _activate(prior)
        if stories is None or not stories or story_targets is None or len(stories) != len(story_targets):
            raise ValueError("Cascade root training needs non-empty stories with matching Teacher targets")
        for role in LABELS:
            _prepare(role, config, prior["roles"][role] if prior is not None else None)
        if prior is None and not (neural._training_targets(items, targets)[:, 3] < .5).any():
            raise ValueError("Sentiment training needs Teacher-relevant comments")
        relevance, gate_metrics = fit_role(
            "relevance", items, targets, config, prior["roles"]["relevance"] if prior is not None else None,
            stories=stories, story_targets=story_targets,
        )
        sentiment, tone_metrics = fit_role(
            "sentiment", items, targets, config, prior["roles"]["sentiment"] if prior is not None else None,
        )
        artifact = make_artifact(relevance, sentiment, config)
        artifact["training"]["roles"] = {"relevance": gate_metrics, "sentiment": tone_metrics}
        return artifact, copy.deepcopy(artifact["training"])


def predict(root, items):
    with neural.MODEL_LOCK:
        _activate(root)
        return compose(predict_role(root["roles"]["relevance"], items, "comment"),
                       predict_role(root["roles"]["sentiment"], items, "comment"))


def predict_stories(root, items):
    with neural.MODEL_LOCK:
        _activate(root)
        return predict_role(root["roles"]["relevance"], items, "story")
