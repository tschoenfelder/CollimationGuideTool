"""Field bundles faab19ec / 238537f7 (2026-12-02): Main at 2 s / gain 100 on night lamps. Local
only, skipped without `local_test_data/night_lamps_main_clipped_2026-12-02`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astrotool_core.focus.terrestrial_focus_metric import analyze_terrestrial_focus
from collimation_tool.application.autofocus_controller import (
    CLIPPED_SHARE_LIMIT,
    DEFAULT_MAX_EXPOSURE_ATTEMPTS,
)

_ROOT = Path(__file__).resolve().parents[2] / "local_test_data"
_DIR = _ROOT / "night_lamps_main_clipped_2026-12-02"
pytestmark = pytest.mark.skipif(not _DIR.is_dir(), reason="local night-lamp frames not present")


@pytest.mark.parametrize("name", ["faab19ec_main_2s_gain100", "238537f7_main_2s_gain100"])
def test_the_lamp_frames_are_clipping_dominated_so_the_exposure_must_step_down(name: str) -> None:
    from astropy.io import fits

    frame = np.asarray(fits.getdata(_DIR / f"{name}.fits"), dtype=np.float32)

    evidence = analyze_terrestrial_focus([frame])

    assert evidence.clipped_share > CLIPPED_SHARE_LIMIT
    # three halvings (the old cap) cannot take 2 s to a lamp-safe exposure; eight can reach 16 ms
    assert DEFAULT_MAX_EXPOSURE_ATTEMPTS >= 8
