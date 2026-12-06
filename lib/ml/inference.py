def resolve_device(artifact, torch_module=None, require_available=True):
    if torch_module is None:
        import torch as torch_module

    requested = artifact.get("device", "auto")
    if requested == "auto":
        if torch_module.cuda.is_available():
            return "cuda"
        if torch_module.backends.mps.is_available():
            return "mps"
        return "cpu"
    if require_available and requested == "cuda" and not torch_module.cuda.is_available():
        raise RuntimeError("CUDA is requested but unavailable")
    if require_available and requested == "mps" and not torch_module.backends.mps.is_available():
        raise RuntimeError("MPS is requested but unavailable")
    if requested not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"Unsupported device {requested}")
    return requested
