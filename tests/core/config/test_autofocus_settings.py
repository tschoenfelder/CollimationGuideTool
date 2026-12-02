"""Operator (2026-12-02): the number of steps a focus run goes above its target before the last
move down is configurable (`[autofocus] backlash_steps`, default 100)."""

from __future__ import annotations

from pathlib import Path

import pytest
from astrotool_core.config import AutofocusSettings, load_autofocus_settings


def _config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_the_default_is_100_steps(tmp_path: Path) -> None:
    assert AutofocusSettings().backlash_steps == 100
    assert load_autofocus_settings(tmp_path / "missing.toml").backlash_steps == 100
    assert load_autofocus_settings(_config(tmp_path, "[other]\nx = 1\n")).backlash_steps == 100


def test_the_value_is_read(tmp_path: Path) -> None:
    assert load_autofocus_settings(_config(tmp_path, "[autofocus]\nbacklash_steps = 250\n")
                                   ).backlash_steps == 250
    assert load_autofocus_settings(_config(tmp_path, "[autofocus]\nbacklash_steps = 0\n")
                                   ).backlash_steps == 0


@pytest.mark.parametrize("value", ['"many"', "-5", "12.5", "true"])
def test_a_malformed_value_gives_the_default(tmp_path: Path, value: str) -> None:
    config = _config(tmp_path, f"[autofocus]\nbacklash_steps = {value}\n")

    assert load_autofocus_settings(config).backlash_steps == 100
