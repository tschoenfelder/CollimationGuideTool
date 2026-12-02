"""Field bundle 7d5dcae3 (2026-12-02): terrestrial Auto Focus "succeeded" on a start so far from
focus that every position read the same (the scene was a smooth gradient): best = start,
confidence 0.33. A flat curve is not a success: the controller sweeps a wide range for the
sharpness peak and searches around it, or says that none exists."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
from astrotool_core.acquisition.stable_frame_acquisition import (
    DeliveredFrame,
    FrameAcquisitionResult,
    FrameAcquisitionStatus,
)
from astrotool_core.focus.fake_focuser import FakeFocuser
from astrotool_core.focus.port import FocuserMoveResult
from astrotool_core.timing import FakeClock
from collimation_tool.application.autofocus_controller import (
    AutofocusController,
    AutofocusMode,
    AutofocusResult,
)
from collimation_tool.application.autofocus_search import AutofocusStatus

_SHAPE = (256, 256)
_BEST = 500
_NOISE = 300.0


class _RecordingFocuser(FakeFocuser):
    def __init__(self) -> None:
        super().__init__()
        self.commanded: list[int] = []

    def move_absolute(self, steps: int) -> FocuserMoveResult:
        self.commanded.append(steps)
        return super().move_absolute(steps)


class _Scene:
    """Faint bars blurred by |position - 500| / 20 px (sigma): a sharp view only near 500."""

    def __init__(self, *, detail: bool, start: int) -> None:
        self.focuser = _RecordingFocuser()
        self.focuser.move_absolute(start)
        self.detail = detail
        self._rng = np.random.default_rng(11)
        scene = np.full(_SHAPE, 20000.0)
        if detail:
            for column in (40, 72, 104, 136, 168):
                scene[64:192, column : column + 6] = 30000.0
        self._spectrum = np.fft.rfft2(scene)
        self._f2 = (
            np.fft.fftfreq(_SHAPE[0])[:, None] ** 2 + np.fft.rfftfreq(_SHAPE[1])[None, :] ** 2
        )

    def wait_for_frame(self, _reference: float, _timeout_s: float) -> FrameAcquisitionResult:
        sigma = abs(self.focuser.get_position() - _BEST) / 20.0
        clean = np.fft.irfft2(
            self._spectrum * np.exp(-2.0 * (np.pi * sigma) ** 2 * self._f2), s=_SHAPE
        )
        pixels = clean + self._rng.normal(0.0, _NOISE, _SHAPE)
        return FrameAcquisitionResult(
            status=FrameAcquisitionStatus.OK,
            frame=DeliveredFrame(
                pixels=pixels, captured_at_monotonic=time.monotonic(), exposure_seconds=0.1
            ),
        )

    def run(
        self, *, cancel_check: Callable[[], bool] | None = None, wide_span: int = 4000
    ) -> AutofocusResult:
        return AutofocusController(
            self.focuser,
            get_frame=lambda: self.wait_for_frame(0.0, 1.0).frame.pixels,  # type: ignore[union-attr]
            wait_for_frame=self.wait_for_frame,
            set_auto_exposure_paused=lambda _paused: None,
            coarse_step=100,
            fine_step=10,
            wide_span=wide_span,
            wide_step=200,
            clock=FakeClock(),
        ).run(AutofocusMode.TERRESTRIAL, cancel_check)


def test_a_start_far_from_focus_is_swept_wide_and_then_focused() -> None:
    scene = _Scene(detail=True, start=3000)

    result = scene.run()

    assert result.status is AutofocusStatus.SUCCESS, (result.status, result.failure_reason)
    assert result.best_position is not None
    assert abs(result.best_position - _BEST) <= 60
    assert result.start_position == 3000
    assert scene.focuser.get_position() == result.best_position


def test_a_scene_without_detail_is_no_success_and_the_focuser_returns_to_the_start() -> None:
    scene = _Scene(detail=False, start=3000)

    result = scene.run()

    assert result.status is AutofocusStatus.INSUFFICIENT_EVIDENCE
    assert result.failure_reason is not None
    assert result.failure_reason.startswith("no_sharpness_peak")
    assert "edges" in result.failure_reason
    assert scene.focuser.get_position() == 3000


def test_a_start_near_focus_does_not_sweep() -> None:
    scene = _Scene(detail=True, start=600)

    result = scene.run()

    assert result.status is AutofocusStatus.SUCCESS
    assert result.best_position is not None
    assert abs(result.best_position - _BEST) <= 60
    assert all(abs(point.position - 600) <= 1000 for point in result.samples)


def test_the_sweep_stops_once_it_is_past_the_peak() -> None:
    """Field bundle a0cdf473: the sweep passed the sharp image and went on to the far end."""
    scene = _Scene(detail=True, start=3000)

    result = scene.run()

    assert result.status is AutofocusStatus.SUCCESS
    sweep_positions = [
        point.position for point in result.samples if abs(point.position - 3000) > 300
    ]
    assert max(sweep_positions) <= 2000  # the range reaches 7000


def test_a_peak_just_below_the_range_is_followed_down_until_the_curve_turns_over() -> None:
    scene = _Scene(detail=True, start=2700)  # the range 700..4700 starts just above the peak

    result = scene.run(wide_span=2000)

    assert result.status is AutofocusStatus.SUCCESS, (result.status, result.failure_reason)
    assert result.best_position is not None
    assert abs(result.best_position - _BEST) <= 60
    assert min(point.position for point in result.samples) < 700


def test_cancelling_a_sweep_goes_back_to_the_sharp_position_not_the_start() -> None:
    """Field bundle a0cdf473: after Cancel the focuser stayed in the blurry area."""
    scene = _Scene(detail=True, start=3000)

    # cancelled while the sweep stands just above the peak
    result = scene.run(cancel_check=lambda: scene.focuser.get_position() == 600)

    assert result.status is AutofocusStatus.CANCELLED
    assert abs(scene.focuser.get_position() - _BEST) <= 100
    assert result.best_position == scene.focuser.get_position()


def test_cancelling_a_sweep_before_any_peak_goes_back_to_the_start() -> None:
    scene = _Scene(detail=False, start=3000)

    result = scene.run(cancel_check=lambda: scene.focuser.get_position() == 1400)

    assert result.status is AutofocusStatus.CANCELLED
    assert scene.focuser.get_position() == 3000


def test_the_whole_run_ends_with_a_move_down_onto_the_focus_position() -> None:
    """Operator (2026-12-02): the focuser has hysteresis, so the last move goes from higher to
    lower positions (first 100 steps above the target by default)."""
    scene = _Scene(detail=True, start=3000)

    result = scene.run()

    assert result.status is AutofocusStatus.SUCCESS and result.best_position is not None
    assert scene.focuser.commanded[-2:] == [result.best_position + 100, result.best_position]
