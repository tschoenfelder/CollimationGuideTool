"""Autofocus tuning from the `[autofocus]` table of the app's config file.

Operator (2026-12-02): the focuser has hysteresis, so the last move of a focus run always comes
from higher to lower positions. How far above the target it first goes is
`backlash_steps` (default 100). A convenience override, never required state: a missing file,
table or malformed value gives the default (same contract as `load_mount_alignment_settings`).
"""

from __future__ import annotations

import logging
import tomllib
from dataclasses import dataclass
from pathlib import Path

from astrotool_core.config import paths

_log = logging.getLogger(__name__)

DEFAULT_BACKLASH_STEPS = 100


@dataclass(frozen=True)
class AutofocusSettings:
    #: Steps above the target a focus run first moves to, so its last move is downwards.
    backlash_steps: int = DEFAULT_BACKLASH_STEPS


def load_autofocus_settings(path: Path | str | None = None) -> AutofocusSettings:
    try:
        with Path(path if path is not None else paths.own_config_path()).open("rb") as f:
            data = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError):
        return AutofocusSettings()
    table = data.get("autofocus")
    if not isinstance(table, dict):
        return AutofocusSettings()
    value = table.get("backlash_steps", DEFAULT_BACKLASH_STEPS)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        _log.warning("[autofocus] backlash_steps must be a whole number >= 0 -- using the default")
        return AutofocusSettings()
    return AutofocusSettings(backlash_steps=value)
