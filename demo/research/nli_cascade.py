"""Offline research backend: independently trained Gate/Tone LoRAs on canonical NLI2.

Full config follows cascade, but BOTH student_* settings use training_mode=lora.
Each role accepts presentation=context|current_only and hypotheses (Gate: a
comment/story mapping; Tone: three templates in negative/neutral/positive order).
Templates contain exactly one {target}, expanded to entity plus known aliases.
No service integration, selection, data discovery, downloads, or optimizer state.
Torch/PEFT are imported only when computing; artifacts contain NumPy + metadata.
Role epoch callbacks must use predict_role + cascade.compose with cached opposite-
role probabilities, NOT root predict (which can load an extra resident model).
"""

import copy
from contextlib import contextmanager, nullcontext
import gc
import hashlib
import json
import math
import os
from pathlib import Path
from string import Formatter
import sys
import time

import numpy as np

ROOT = Path(os.environ.get("QUALITY_REPO", Path(__file__).resolve().parents[2])).expanduser().resolve()
if str(ROOT / "runtime/ml") not in sys.path:
    sys.path[:0] = [str(ROOT), str(ROOT / "runtime/ml")]
import cascade
import neural


KIND = "nli_cascade_experiment"
ROLE_KIND = "nli_cascade_role_experiment"
INPUT_FORMAT = "private-dual-nli-document-hypotheses-v1"
LABELS = copy.deepcopy(cascade.LABELS)
ENCODER_LABELS = ["entailment", "not_entailment"]
HYPOTHESES = {
    "relevance": {"comment": "The current comment refers to {target}.",
                  "story": "The story is about {target}."},
    "sentiment": ["The current comment is negative towards {target}.",
                  "The current comment is neutral or balanced towards {target}.",
                  "The current comment is positive towards {target}."],
}
DEFAULTS = {
    "training_mode": "lora", "input_order": "document_target", "split_relevance_head": False,
    "dtype": "float32", "batch_size": 2, "gradient_accumulation": 8,
    "learning_rate": 3e-5, "head_learning_rate": 1e-5, "pretrained_head_learning_rate": 1e-5,
    "lora_rank": 8, "lora_alpha": 16, "lora_dropout": .05, "seed": 42,
    "warmup_ratio": 0., "amp_dtype": "auto", "gradient_checkpointing": True,
    "class_balanced": False, "story_class_balanced": False, "distillation_temperature": 1.,
}
_CACHE, _LIVE = {}, {}
_ACTIVE_ROOT, _ACTIVE_ROLES = None, {}


def _clear_inference():
    global _ACTIVE_ROOT, _ACTIVE_ROLES
    _CACHE.clear()
    _ACTIVE_ROOT, _ACTIVE_ROLES = None, {}


def clear_cache():
    with neural.MODEL_LOCK:
        _clear_inference()
        _LIVE.clear()
        cascade.clear_cache()
        neural._RUNTIME = None


def _identity(artifact):
    # State is hashed by cascade._snapshot ONCE, never scanned/copied per request.
    metadata = {key: artifact[key] for key in (
        "role", "labels", "entity", "aliases", "lora", "state_sha256",
        "presentation", "hypotheses", "input_format", "encoder_output_labels",
    )}
    metadata["base"] = neural._base_identity(artifact["encoder"])
    metadata["runtime"] = {k: v for k, v in artifact["encoder"].items() if k != "files"}
    return hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()


def _validate_role(artifact):
    role = artifact.get("role")
    if (role not in LABELS or artifact.get("kind") != ROLE_KIND
            or artifact.get("format_version") != 1 or artifact.get("input_format") != INPUT_FORMAT
            or artifact.get("labels") != LABELS[role]
            or artifact.get("encoder_output_labels") != ENCODER_LABELS
            or artifact.get("base_canonical_head2_preserved") is not True
            or artifact.get("prototype_not_service_deployable") is not True
            or artifact.get("presentation") not in {"context", "current_only"}
            or artifact.get("encoder", {}).get("training_mode") != "lora"
            or artifact["encoder"].get("input_order") != "document_target"
            or artifact["encoder"].get("split_relevance_head", False)
            or artifact["encoder"].get("dtype") != "float32"
            or "encoder_state" in artifact or not artifact.get("state_sha256")
            or artifact.get("hypothesis_labels") != (["comment", "story"] if role == "relevance" else LABELS[role])):
        raise ValueError("Unsupported private NLI role semantics; train from scratch")
    _templates(role, artifact["hypotheses"])
    return role


def _templates(role, hypotheses):
    if role == "relevance":
        if not isinstance(hypotheses, dict) or set(hypotheses) != {"comment", "story"}:
            raise ValueError("Gate hypotheses must map comment/story templates")
        values = list(hypotheses.values())
    else:
        if not isinstance(hypotheses, (list, tuple)) or len(hypotheses) != 3:
            raise ValueError("Tone hypotheses must be negative/neutral/positive templates, in that order")
        values = hypotheses
    for template in values:
        try:
            fields = [(field, spec, conversion) for _, field, spec, conversion in Formatter().parse(template)
                      if field is not None]
        except (TypeError, ValueError) as error:
            raise ValueError("Hypotheses need exactly one plain {target}") from error
        if fields != [("target", "", None)]:
            raise ValueError("Hypotheses need exactly one plain {target}")


def _prepare(role, config, prior=None):
    if role not in LABELS:
        raise ValueError("Role must be relevance or sentiment")
    try:
        json.dumps(config, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("Config provenance must contain finite JSON metadata only") from error
    settings = {**DEFAULTS, **copy.deepcopy(config["student_" + role])}
    bundle = neural.prepare({"student_encoder": settings})
    entity, aliases = str(config.get("entity") or "").strip(), list(config.get("aliases", []))
    lora = {"rank": settings["lora_rank"], "alpha": settings["lora_alpha"], "dropout": settings["lora_dropout"]}
    presentation = settings.get("presentation", "context")
    hypotheses = copy.deepcopy(settings.get("hypotheses", HYPOTHESES[role]))
    _templates(role, hypotheses)
    if (not entity or any(not isinstance(a, str) or not a.strip() for a in aliases)
            or bundle["training_mode"] != "lora" or bundle["input_order"] != "document_target"
            or bundle["split_relevance_head"] or bundle["dtype"] != "float32"
            or not 16 <= bundle["max_length"] <= 512 or bundle["batch_size"] < 1
            or presentation not in {"context", "current_only"}
            or any(type(lora[k]) is not int or lora[k] < 1 for k in ("rank", "alpha"))
            or not 0 <= lora["dropout"] < 1):
        raise ValueError("Need canonical NLI2 LoRA, FP32 parameters, valid entity/presentation/architecture")
    if (settings["warmup_ratio"] != 0 or isinstance(settings["warmup_ratio"], bool)
            or settings["distillation_temperature"] != 1 or settings["amp_dtype"] not in {None, "auto"}):
        raise ValueError("Private study supports constant LR/no warmup, temperature=1 and auto/FP32 AMP only")
    if role == "sentiment" and settings.get("story_task_fraction") is not None:
        raise ValueError("Tone has no story task")
    for key in ("epochs", "incremental_epochs", "gradient_accumulation", "seed", "max_steps"):
        value = settings.get(key, 3 if key == "epochs" else 1)
        if not (key == "max_steps" and value is None) and (
                type(value) is not int or value < (0 if key == "seed" else 1)):
            raise ValueError(f"Invalid {key}")
    for key in ("learning_rate", "head_learning_rate", "pretrained_head_learning_rate"):
        if not math.isfinite(settings[key]) or settings[key] <= 0:
            raise ValueError(f"Invalid {key}")
    for key in ("class_balanced", "story_class_balanced", "gradient_checkpointing"):
        if type(settings[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    semantics = {"entity": entity, "aliases": aliases, "presentation": presentation, "hypotheses": hypotheses}
    if prior is not None:
        if (_validate_role(prior) != role or any(prior[k] != v for k, v in semantics.items())
                or neural._base_identity(prior["encoder"]) != neural._base_identity(bundle)
                or prior["lora"] != lora or prior["encoder"]["max_length"] != bundle["max_length"]):
            raise ValueError("Prior base/entity/aliases/presentation/hypotheses/LoRA/input changed; train from scratch")
    return settings, bundle, lora, semantics


def _local_bundle(bundle):
    """Resolve specifications to existing local/cache files; never download."""
    result = {**bundle, "files": {}}
    cache = Path(os.environ.get("ML_ENCODER_CACHE_DIR", bundle["cache_dir"])).expanduser()
    for name, source in bundle["files"].items():
        path = (Path(source["path"]).expanduser() if source["is_local"]
                else cache / "assets" / (source["sha256"] + Path(name).suffix))
        if not path.is_file():
            raise FileNotFoundError(f"Offline NLI asset missing: {name}: {path}")
        result["files"][name] = {**source, "is_local": True, "path": str(path.resolve())}
    return result


def _batch(tokenizer, items, artifact, bundle, device, role, input_type):
    if input_type not in {"comment", "story"} or role == "sentiment" and input_type != "comment":
        raise ValueError("Tone accepts comments only; Gate accepts comment/story")
    entity, aliases = artifact["entity"], artifact["aliases"]
    if artifact["presentation"] == "context":
        documents = neural._examples(items, entity, aliases, input_type)[1]  # Unmodified context headers.
    elif input_type == "comment":
        documents = [str(item.get("text") or "") for item in items]
    else:
        documents = [str(item.get("title") or item.get("story_title") or "") + "\n"
                     + str(item.get("text") or "") for item in items]
    first, second = [], []
    for item, document in zip(items, documents):
        target = str(item.get("entity") or entity).strip()
        known_as = aliases if target.casefold() == entity.casefold() else []
        phrase = target + (" (" + ", ".join(known_as) + ")" if known_as else "")
        templates = ([artifact["hypotheses"][input_type]] if role == "relevance" else artifact["hypotheses"])
        first.extend([document] * len(templates))
        second.extend(template.format(target=phrase) for template in templates)
    encoded = tokenizer(first, second, return_tensors="pt", return_token_type_ids=False,
                        padding=True, truncation="only_first", max_length=bundle["max_length"])
    return {name: value.to(device) for name, value in encoded.items()}


@contextmanager
def _gate_batch(semantics):
    original = cascade._batch
    cascade._batch = lambda tokenizer, items, config, bundle, device, role, task: _batch(
        tokenizer, items, semantics, bundle, device, role, task)
    try:
        yield
    finally:
        cascade._batch = original


def _snapshot(canonical, role, semantics, config, epoch):
    state = canonical["state"]
    if (not state or any(not isinstance(v, np.ndarray) or v.dtype.kind not in "biuf"
                         or not np.isfinite(v).all() for v in state.values())):
        raise ValueError("State must contain finite pure NumPy arrays")
    size = sum(v.nbytes for v in state.values())
    if size >= 50_000_000:
        raise ValueError("Private adapter/head snapshot exceeds the 50MB budget")
    return {
        **canonical, **copy.deepcopy(semantics), "kind": ROLE_KIND, "role": role,
        "format_version": 1, "input_format": INPUT_FORMAT, "labels": list(LABELS[role]),
        "encoder_output_labels": list(ENCODER_LABELS), "base_canonical_head2_preserved": True,
        "hypothesis_labels": ["comment", "story"] if role == "relevance" else list(LABELS[role]),
        "prototype_not_service_deployable": True, "checkpoint_bytes": size,
        "document_format": "neural._examples-unmodified-v1" if semantics["presentation"] == "context"
                           else "raw-comment-or-story-title-newline-text-v1",
        "config_provenance": copy.deepcopy(config),
        "training_settings": {**DEFAULTS, **copy.deepcopy(config["student_" + role])},
        "optimization": {**canonical["optimization"], "role": role, "epoch": epoch,
                         "scheduler": "constant_no_warmup"},
    }


def polarity_scores(logits):
    if logits.ndim != 2 or logits.shape[1] != 2 or logits.shape[0] % 3:
        raise ValueError("Expected three canonical NLI2 pairs per comment")
    return (logits[:, 0].float() - logits[:, 1].float()).reshape(-1, 3)


def _notify(artifact, runtime, on_epoch):
    _LIVE[_identity(artifact)] = runtime
    try:
        if on_epoch is not None:
            on_epoch(artifact, copy.deepcopy(artifact["optimization"]))
    finally:
        _LIVE.clear()
        _clear_inference()


def fit_role(role, items, targets, config, prior=None, on_epoch=None, *, stories=None, story_targets=None):
    settings, bundle, lora, semantics = _prepare(role, config, prior)
    datasets, counts = cascade._datasets(role, items, targets, stories, story_targets)
    with neural.MODEL_LOCK:
        clear_cache()
        gc.collect()
        if role == "relevance":
            # The live cascade artifact remains canonical throughout its callback.
            canonical_prior = None if prior is None else {
                **prior, "kind": "encoder", "format_version": cascade.FORMAT_VERSION,
                "input_format": cascade.INPUT_FORMAT,
            }
            effective = {**config, "student_relevance": {**settings, **_local_settings(bundle)}}
            snapshots = []

            def callback(canonical, optimization):
                if neural._base_identity(canonical["encoder"]) != neural._base_identity(bundle):
                    raise ValueError("Gate compute/snapshot base identities differ")
                # Only the saved role regains portable specifications; the live
                # canonical artifact and its local compute/cache identity stay intact.
                artifact = _snapshot({**canonical, "encoder": copy.deepcopy(bundle)},
                                     role, semantics, config, optimization["epoch"])
                runtime = cascade._RUNTIME[role][1:]
                _notify(artifact, (*runtime, "default"), on_epoch)
                snapshots[:] = [artifact]

            try:
                with _gate_batch(semantics):
                    cascade.fit_role(role, items, targets, effective, canonical_prior, callback,
                                     stories=stories, story_targets=story_targets)
                return snapshots[0], copy.deepcopy(snapshots[0]["optimization"])
            finally:
                clear_cache()
        if not counts["comment_training_examples"]:
            if prior is None:
                raise ValueError("Tone training needs Teacher-relevant comments")
            return prior, {**copy.deepcopy(prior["optimization"]), **counts, "skipped": True,
                           "reason": "No new Teacher-relevant comments", "optimizer_steps": 0, "examples_seen": 0,
                           "warm_started": True, "epochs_requested": 0, "epochs_completed": 0, "epoch": 0,
                           "objective": None, "elapsed_seconds": 0., "trainable_parameters": 0,
                           "class_counts": {"comment": [0, 0, 0]}, "class_weights": {"comment": [1., 1., 1.]}}
        return _fit_tone(datasets[0], counts, config, settings, bundle, lora, semantics, prior, on_epoch)


def _local_settings(bundle):
    files = _local_bundle(bundle)["files"]
    weight = next(name for name in neural.WEIGHT_FILES if name in files)
    return {"model_weights": files[weight],
            "companion_assets": {name: spec for name, spec in files.items() if name != weight}}


def _fit_tone(dataset, counts, config, settings, bundle, lora, semantics, prior, on_epoch):
    import torch

    _, source, expected = dataset
    weights, class_counts, class_weights = cascade._weights(expected, settings["class_balanced"])
    epochs = settings.get("incremental_epochs", 1) if prior is not None else settings.get("epochs", 3)
    accumulation, size, limit = settings["gradient_accumulation"], bundle["batch_size"], settings.get("max_steps")
    seed, started = settings["seed"], time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model, tokenizer, device = neural._load(_local_bundle(bundle), lora, prior["state"] if prior else None,
                                            dropout=settings.get("dropout"), role="relevance")
    try:
        if settings["gradient_checkpointing"]:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        lr, head_lr = settings["learning_rate"], settings["pretrained_head_learning_rate"]
        optimizer = torch.optim.AdamW(neural._optimizer_groups(named, lr, head_lr, head_lr),
                                      weight_decay=settings.get("weight_decay", .01))
        device_type = torch.device(device).type
        amp = cascade._amp_dtype(settings["amp_dtype"], device_type, torch)
        steps = seen = completed = 0
        total_loss = 0.
        batch_count = math.ceil(len(source) / size)
        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            order = rng.permutation(len(source))
            for batch_index, start in enumerate(range(0, len(source), size)):
                indices = order[start:start + size]
                batch = _batch(tokenizer, [source[int(i)] for i in indices], semantics, bundle,
                               device, "sentiment", "comment")
                group_start = batch_index // accumulation * accumulation * size
                group_items = min(accumulation * size, len(source) - group_start)
                with torch.autocast(device_type, dtype=torch.bfloat16) if amp else nullcontext():
                    scores = polarity_scores(model(**batch).logits)
                    target = torch.as_tensor(expected[indices], device=device, dtype=torch.float32)
                    losses = torch.nn.functional.kl_div(torch.log_softmax(scores, dim=1), target,
                                                        reduction="none").sum(dim=1)
                    loss_sum = (losses * torch.as_tensor(weights[indices], device=device)).sum()
                if not torch.isfinite(loss_sum):
                    raise ValueError("Tone training produced non-finite loss")
                (loss_sum / group_items).backward()
                total_loss += float(loss_sum.detach().cpu())
                seen += len(indices)
                if (batch_index + 1) % accumulation == 0 or batch_index + 1 == batch_count:
                    torch.nn.utils.clip_grad_norm_([p for _, p in named], settings.get("max_grad_norm", 1.))
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    steps += 1
                    if limit is not None and steps >= limit:
                        break
            completed += int(batch_index + 1 == batch_count)
            optimization = {
                **counts, "role": "sentiment", "class_counts": {"comment": class_counts},
                "class_weights": {"comment": class_weights}, "base_encoder_frozen": True,
                "training_mode": "lora", "trainable_parameters": sum(p.numel() for _, p in named),
                "total_parameters": sum(p.numel() for p in model.parameters()), "optimizer_steps": steps,
                "epochs_requested": epochs, "epochs_completed": completed, "examples_seen": seen,
                "max_steps": limit, "gradient_accumulation": accumulation, "objective": total_loss / seen,
                "warm_started": prior is not None, "skipped": False, "seed": seed,
                "warmup_steps": 0, "warmup_ratio": 0., "amp_dtype": amp,
                "gradient_checkpointing": settings["gradient_checkpointing"],
                "training_method": "Teacher-relevant conditional three-polarity NLI KL",
                "optimizer": {"name": "AdamW", "state_restored": False, "learning_rate": lr,
                              "head_learning_rate": head_lr, "pretrained_head_learning_rate": head_lr},
                "elapsed_seconds": time.perf_counter() - started, "device": str(device),
            }
            model.eval()
            canonical = cascade._snapshot("relevance", model, bundle, lora, config, optimization)
            artifact = _snapshot(canonical, "sentiment", semantics, config, epoch + 1)
            _notify(artifact, (model, tokenizer, device, "default"), on_epoch)
            if limit is not None and steps >= limit:
                break
        return artifact, copy.deepcopy(artifact["optimization"])
    finally:
        clear_cache()


def make_artifact(gate, tone, config):
    if config.get("architecture") not in {"cascade", KIND}:
        raise ValueError("Need architecture=cascade or nli_cascade_experiment")
    for role, artifact in (("relevance", gate), ("sentiment", tone)):
        _prepare(role, config, artifact)
    _check_threads(gate["encoder"], tone["encoder"])
    statistic = config.get("score_statistic", "mean")
    if statistic not in {"mean", "median"}:
        raise ValueError("score_statistic must be mean or median")
    roles = {"relevance": gate, "sentiment": tone}
    return {"kind": KIND, "architecture": KIND, "format_version": 1, "input_format": INPUT_FORMAT,
            "prototype_not_service_deployable": True, "roles": roles, "labels": copy.deepcopy(LABELS),
            "entity": gate["entity"], "aliases": list(gate["aliases"]), "score_statistic": statistic,
            "probability_model": neural.PROBABILITY_MODEL, "config_provenance": copy.deepcopy(config),
            "checkpoint_bytes": sum(a["checkpoint_bytes"] for a in roles.values()),
            "training": {"roles": {r: copy.deepcopy(a["optimization"]) for r, a in roles.items()}}}


def _activate(roles):
    global _ACTIVE_ROOT, _ACTIVE_ROLES
    identity = tuple(_identity(roles[r]) for r in sorted(roles))
    if identity != _ACTIVE_ROOT:
        _clear_inference()
        cascade.clear_cache()
        neural._RUNTIME = None
        gc.collect()
        _ACTIVE_ROOT, _ACTIVE_ROLES = identity, roles


def _root(root):
    if (root.get("kind") != KIND or root.get("architecture") != KIND or root.get("format_version") != 1
            or root.get("input_format") != INPUT_FORMAT or root.get("prototype_not_service_deployable") is not True
            or root.get("probability_model") != neural.PROBABILITY_MODEL
            or set(root.get("roles", {})) != set(LABELS) or root.get("labels") != LABELS):
        raise ValueError("Unsupported private NLI root")
    for role, artifact in root["roles"].items():
        if (_validate_role(artifact) != role or artifact["entity"] != root["entity"]
                or artifact["aliases"] != root["aliases"]):
            raise ValueError("Private NLI root/role mismatch")
    _check_threads(*(root["roles"][role]["encoder"] for role in LABELS))
    _activate(root["roles"])


def _check_threads(gate_bundle, tone_bundle):
    if gate_bundle["threads"] != tone_bundle["threads"]:
        raise ValueError("Private NLI root requires equal role threads; Torch threads are process-global")


def _share_key(artifact):
    bundle = artifact["encoder"]
    return (neural._base_identity(bundle), bundle["device"], bundle["dtype"], bundle["threads"], artifact["lora"])


def _runtime(artifact):
    identity = _identity(artifact)
    if identity in _LIVE:
        return _LIVE[identity]
    if identity not in _CACHE:
        import torch
        from peft import get_peft_model_state_dict, set_peft_model_state_dict

        roles = _ACTIVE_ROLES
        shared = (set(roles) == set(LABELS)
                  and _share_key(roles["relevance"]) == _share_key(roles["sentiment"]))
        gate = roles["relevance"] if shared else artifact
        model, tokenizer, device = neural._load(_local_bundle(gate["encoder"]), gate["lora"],
                                                gate["state"], role="relevance")
        if shared:
            tone = roles["sentiment"]
            model.add_adapter("tone", copy.deepcopy(model.peft_config["default"]))
            if set(tone["state"]) != set(get_peft_model_state_dict(model, adapter_name="tone")):
                raise ValueError("Tone adapter/head state architecture mismatch")
            set_peft_model_state_dict(model, {n: torch.from_numpy(v) for n, v in tone["state"].items()},
                                      adapter_name="tone")
            for name in ("pooler", "classifier", "head"):
                head = getattr(model.get_base_model(), name, None)
                if head is not None and hasattr(head, "modules_to_save"):
                    copies = head.modules_to_save
                    if copies["default"] is copies["tone"] or any(
                            a.data_ptr() == b.data_ptr()
                            for a, b in zip(copies["default"].parameters(), copies["tone"].parameters())):
                        raise ValueError("Gate/Tone must have independent pretrained head copies")
            _CACHE[_identity(gate)] = (model, tokenizer, device, "default")
            _CACHE[_identity(tone)] = (model, tokenizer, device, "tone")
        else:
            _CACHE[identity] = (model, tokenizer, device, "default")
    return _CACHE[identity]


def predict_role(artifact, items, input_type="comment"):
    role = _validate_role(artifact)
    if input_type not in {"comment", "story"} or role == "sentiment" and input_type == "story":
        raise ValueError("Stories use Gate only")
    if not items:
        return np.empty((0, len(LABELS[role])), dtype=np.float64)
    with neural.MODEL_LOCK:
        import torch

        if (_identity(artifact) not in _LIVE
                and _identity(artifact) not in {_identity(a) for a in _ACTIVE_ROLES.values()}):
            _activate({role: artifact})
        model, tokenizer, device, adapter = _runtime(artifact)
        model.set_adapter(adapter)  # EVERY role switch, including Gate-story after Tone.
        model.eval()
        values, size = [], artifact["encoder"]["batch_size"]
        with torch.inference_mode():
            for start in range(0, len(items), size):
                batch = _batch(tokenizer, items[start:start + size], artifact, artifact["encoder"],
                               device, role, input_type)
                logits = model(**batch).logits
                scores = polarity_scores(logits) if role == "sentiment" else logits.float()
                values.append(scores.cpu().numpy())
        return cascade._probabilities(np.concatenate(values), len(LABELS[role]))


def predict(root, items):
    with neural.MODEL_LOCK:
        _root(root)
        return cascade.compose(predict_role(root["roles"]["relevance"], items),
                               predict_role(root["roles"]["sentiment"], items))


def predict_stories(root, items):
    with neural.MODEL_LOCK:
        _root(root)
        return predict_role(root["roles"]["relevance"], items, "story")


def fit(items, targets, config, prior=None, on_epoch=None, *, stories=None, story_targets=None):
    if on_epoch is not None or config.get("architecture") not in {"cascade", KIND}:
        raise ValueError("Root requires cascade architecture and fixed epochs; use fit_role callbacks for DEV selection")
    if not stories or story_targets is None or len(stories) != len(story_targets):
        raise ValueError("Root fit requires nonempty matching story targets")
    with neural.MODEL_LOCK:
        if prior is not None:
            _root(prior)
        bundles = [_prepare(role, config, prior["roles"][role] if prior is not None else None)[1]
                   for role in LABELS]
        _check_threads(*bundles)
        if prior is None and not (neural._training_targets(items, targets)[:, 3] < .5).any():
            raise ValueError("Tone training needs Teacher-relevant comments")
        gate, gate_info = fit_role("relevance", items, targets, config,
                                  prior["roles"]["relevance"] if prior else None,
                                  stories=stories, story_targets=story_targets)
        tone, tone_info = fit_role("sentiment", items, targets, config,
                                  prior["roles"]["sentiment"] if prior else None)
        root = make_artifact(gate, tone, config)
        root["training"]["roles"] = {"relevance": gate_info, "sentiment": tone_info}
        return root, copy.deepcopy(root["training"])
