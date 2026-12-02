"""Field bundle 657d6f56 (2026-12-02): after a move Main looked at a plain, smooth sky; with the
smooth part removed before correlating (bundle 8dc5b540's fix) nothing was left to compare, the
stability check was INDETERMINATE and the camera was dropped as "not stable". Two frames of the
same smooth view are the same view."""

from __future__ import annotations

import numpy as np
from astrotool_core.acquisition.image_stability import StabilityStatus, check_image_stability


def _frames(shift_px: int) -> list[np.ndarray]:
    rng = np.random.default_rng(4)
    yy, xx = np.mgrid[0:540, 0:960]
    sky = 30000.0 + 2000.0 * (1.0 - xx / 960.0) + 3.0 * yy
    return [
        np.roll(sky, shift_px * index, axis=1) + rng.normal(0.0, 200.0, sky.shape)
        for index in range(3)
    ]


def test_three_frames_of_a_smooth_static_view_are_stable_not_indeterminate() -> None:
    result = check_image_stability(_frames(0), tolerance_px=3.0, min_samples=3)

    assert result.status is StabilityStatus.STABLE
    assert result.max_displacement_px == 0.0
