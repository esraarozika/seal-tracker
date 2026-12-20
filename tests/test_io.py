"""Unit tests for shared atomic file and JSON writing helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from seal_tracker._io import atomic_write_json, atomic_write_path


def test_atomic_write_path_supports_custom_suffix_and_cleans_up_on_keyboard_interrupt(
    tmp_path: Path,
) -> None:
    target = tmp_path / "video.mp4"
    target.write_bytes(b"existing-content")
    seen_suffixes: list[str] = []

    def _interrupt_writer(tmp_file: Path) -> None:
        seen_suffixes.append(tmp_file.suffix)
        tmp_file.write_bytes(b"partial")
        raise KeyboardInterrupt("simulated ctrl-c")

    with pytest.raises(KeyboardInterrupt):
        atomic_write_path(target, _interrupt_writer, suffix=".mp4")

    assert seen_suffixes == [".mp4"]
    assert target.read_bytes() == b"existing-content"
    assert [p.name for p in tmp_path.iterdir()] == ["video.mp4"]


def test_atomic_write_json_cleans_up_temp_file_on_keyboard_interrupt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    target = tmp_path / "data.json"
    target.write_text('{"ok": true}\n', encoding="utf-8")

    def _boom(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt("simulated ctrl-c")

    monkeypatch.setattr(json, "dump", _boom)

    with pytest.raises(KeyboardInterrupt):
        atomic_write_json(target, {"ok": False})

    assert target.read_text(encoding="utf-8") == '{"ok": true}\n'
    assert [p.name for p in tmp_path.iterdir()] == ["data.json"]
