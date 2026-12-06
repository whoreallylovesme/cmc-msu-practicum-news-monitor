"""Filesystem path resolution shared by services and command-line tools."""

from pathlib import Path


def resolve_path(value, base):
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path(base) / path
