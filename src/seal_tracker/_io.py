"""Shared atomic file-writing helpers for JSON manifests, annotations, checkpoints, and caches."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any


def atomic_write_path(
    path: Path | str,
    write_fn: Callable[[Path], None],
    *,
    suffix: str = ".tmp",
) -> None:
    """Write via a sibling temp file and atomically replace `path`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=suffix,
        dir=str(target.parent),
    )
    os.close(fd)
    try:
        write_fn(Path(tmp_name))
        os.replace(tmp_name, target)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def atomic_write_json(path: Path | str, payload: Mapping[str, Any]) -> None:
    """Atomically serialize a JSON mapping with UTF-8 encoding and trailing newline."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        os.replace(tmp_name, target)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
