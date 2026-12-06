"""Shared configuration handling for demo entry points."""

from lib.cli.helpers import load_cli_config


def load_demo_config(default_path, argv=None):
    path, settings = load_cli_config(default_path, argv)
    if settings.get("dataset", "1k") not in {"1k", "10k"}:
        raise ValueError("dataset must be 1k or 10k")
    return path, settings
