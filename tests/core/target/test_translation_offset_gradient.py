"""Field bundle 8dc5b540 (2026-12-02): both cameras of a daytime scene (a bright sky grading into
dark trees) read an exact (0, 0) shift at a score of 0.9-0.99 while the mount moved, so the
calibration failed although both pictures show detail. A strong smooth gradient correlates best
at zero shift whatever moves; the smooth part is now removed before correlating."""

from __future__ import annotations

import numpy as np
import pytest
from astrotool_core.target import translation_offset as module
from astrotool_core.target.translation_offset import measure_translation_offset

_H, _W = 540, 960


def _scene() -> np.ndarray:
    """A sky that brightens to one side with a few dark trunks and a pylon in front of it."""
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[0:_H, 0:_W]
    scene = 8000.0 + 50000.0 * (1.0 - xx / _W) ** 1.5 + 4.0 * yy
    for _ in range(14):
        x0, y0 = int(rng.integers(0, _W - 40)), int(rng.integers(0, _H - 120))
        scene[y0 : y0 + int(rng.integers(40, 120)), x0 : x0 + int(rng.integers(4, 16))] *= 0.35
    return np.asarray(scene)


def _views(dx: int, dy: int) -> tuple[np.ndarray, np.ndarray]:
    """Two views of the scene, the second moved by (dx, dy): content enters, none repeats."""
    scene = _scene()
    rng = np.random.default_rng(6)
    height, width = scene.shape
    before = scene[: height - dy, : width - dx]
    after = scene[dy:, dx:]
    noise = 300.0
    return (
        before + rng.normal(0.0, noise, before.shape),
        after * 0.95 + rng.normal(0.0, noise, after.shape),
    )


@pytest.mark.parametrize("shift", [(0, 40), (60, 0), (120, 90), (200, 20)])
def test_a_shift_across_a_strong_gradient_is_measured_not_read_as_zero(
    shift: tuple[int, int],
) -> None:
    dx, dy = shift
    before, after = _views(dx, dy)

    offset = measure_translation_offset(before, after)

    assert offset is not None
    # The scene content moved by (-dx, -dy) in the frame.
    assert (offset.dx_px, offset.dy_px) == pytest.approx((-dx, -dy), abs=2.0)


def test_the_same_pairs_are_misread_without_the_high_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pins the failure this guards against: the gradient wins, the shift reads far off the
    truth (often as exactly zero) at a high score."""
    monkeypatch.setattr(module, "_high_pass", lambda frame: frame.astype(np.float64))
    monkeypatch.setattr(module, "_structure_weight", lambda _frame: None)
    before, after = _views(120, 90)

    offset = measure_translation_offset(before, after)

    assert offset is not None and offset.score > 0.8
    assert abs(offset.dx_px + 120) > 20 or abs(offset.dy_px + 90) > 20


def _partial_structure_views(dx: int, dy: int) -> tuple[np.ndarray, np.ndarray]:
    """Field bundle 657d6f56: a mostly smooth, noisy sky with the only detail (a tree line and a
    pylon) at one side; the rest is sensor noise that dilutes the score."""
    rng = np.random.default_rng(8)
    height, width = 540, 960
    yy, xx = np.mgrid[0:height, 0:width]
    scene = 1300.0 + 500.0 * (1.0 - xx / width) + 0.3 * yy
    for _ in range(25):
        x0 = int(rng.integers(width - 230, width - 8))
        y0 = int(rng.integers(0, height - 60))
        scene[y0 : y0 + int(rng.integers(20, 60)), x0 : x0 + int(rng.integers(3, 9))] *= 0.45
    before = scene[: height - dy, : width - dx]
    after = scene[dy:, dx:]
    return (
        before + rng.normal(0.0, 320.0, before.shape),
        after + rng.normal(0.0, 320.0, after.shape),
    )


@pytest.mark.parametrize("shift", [(60, 0), (110, 30), (150, 10)])
def test_detail_in_only_part_of_a_noisy_frame_is_matched_with_a_clear_score(
    shift: tuple[int, int],
) -> None:
    dx, dy = shift
    before, after = _partial_structure_views(dx, dy)

    offset = measure_translation_offset(before, after)

    assert offset is not None
    assert (offset.dx_px, offset.dy_px) == pytest.approx((-dx, -dy), abs=3.0)


def test_without_the_structure_weighting_the_same_frames_are_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pins what the weighting fixes: the noise dilutes the score under the floor."""
    before, after = _partial_structure_views(60, 0)
    weighted = measure_translation_offset(before, after)
    monkeypatch.setattr(module, "_structure_weight", lambda _frame: None)

    plain = measure_translation_offset(before, after)

    assert weighted is not None
    assert plain is None


def test_unrelated_noise_still_scores_far_below_the_floor() -> None:
    rng = np.random.default_rng(9)

    offset = measure_translation_offset(
        1300.0 + rng.normal(0.0, 300.0, (540, 960)), 1300.0 + rng.normal(0.0, 300.0, (540, 960))
    )

    assert offset is None
