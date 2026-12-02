"""Field bundles 826c2459 / 7dca60d4 (2026-12-02): an artificial-star target made of four lamps of
almost the same size. "The largest disc" jumped between lamps from frame to frame, so one move
read as 711, 502 and -314 px. Several discs are now followed whole (frame correlation)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astrotool_core.mount import AxisDirection, MountAxis
from collimation_tool.application.mount_align_measurement import build_response, measure

_H, _W = 540, 960
_LAMPS = ((300.0, 200.0, 9.0), (520.0, 260.0, 8.6), (470.0, 330.0, 8.3), (640.0, 180.0, 8.0))


def _frame(shift: tuple[float, float] = (0.0, 0.0), lamps: int = 4, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:_H, 0:_W]
    image = 100.0 + rng.normal(0.0, 3.0, (_H, _W))
    for x, y, sigma in _LAMPS[:lamps]:
        image += 20000.0 * np.exp(
            -((xx - x - shift[0]) ** 2 + (yy - y - shift[1]) ** 2) / (2 * sigma**2)
        )
    return np.asarray(image, dtype=np.float32)


class TestConstellation:
    def test_several_lamps_are_followed_whole_by_the_frame(self) -> None:
        assert isinstance(measure("terrestrial", _frame(), artificial_star=True), np.ndarray)

    def test_a_single_lamp_is_still_a_centroid(self) -> None:
        assert isinstance(measure("terrestrial", _frame(lamps=1), artificial_star=True), tuple)

    @pytest.mark.parametrize("shift", [(40.0, 10.0), (120.0, -30.0), (-90.0, 60.0)])
    def test_the_move_of_the_constellation_is_measured_not_the_distance_between_lamps(
        self, shift: tuple[float, float]
    ) -> None:
        before = measure("terrestrial", _frame(seed=1), artificial_star=True)
        after = measure("terrestrial", _frame(shift, seed=2), artificial_star=True)
        assert before is not None and after is not None

        response = build_response(
            "terrestrial", MountAxis.AXIS2, AxisDirection.POSITIVE, 1000, before, after
        )

        assert response is not None
        assert (response.dx_px, response.dy_px) == pytest.approx(shift, abs=2.0)

    def test_a_single_lamp_view_and_a_constellation_view_are_not_compared(self) -> None:
        one = measure("terrestrial", _frame(lamps=1), artificial_star=True)
        many = measure("terrestrial", _frame(), artificial_star=True)
        assert one is not None and many is not None

        assert build_response(
            "terrestrial", MountAxis.AXIS2, AxisDirection.POSITIVE, 1000, one, many
        ) is None


_DIR = Path(__file__).resolve().parents[3] / "local_test_data" / "artificial_star_lamps_2026-12-02"


@pytest.mark.skipif(not _DIR.is_dir(), reason="local lamp frames not present")
@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("main_a", (89.0, 22.0)),
        ("main_b", (-314.0, -267.0)),
        ("guide_a", (7.0, -3.0)),
        ("guide_b", (214.0, 11.0)),
    ],
)
def test_the_real_lamp_pairs_read_the_lamps_own_displacement(
    name: str, expected: tuple[float, float]
) -> None:
    from astropy.io import fits

    def load(suffix: str) -> np.ndarray:
        return np.asarray(fits.getdata(_DIR / f"{name}_{suffix}.fits"), dtype=np.float32)

    before = measure("terrestrial", load("before"), artificial_star=True)
    after = measure("terrestrial", load("after"), artificial_star=True)
    assert before is not None and after is not None

    response = build_response(
        "terrestrial", MountAxis.AXIS2, AxisDirection.POSITIVE, 1000, before, after
    )

    assert response is not None
    assert (response.dx_px, response.dy_px) == pytest.approx(expected, abs=3.0)
