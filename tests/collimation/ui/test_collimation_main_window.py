import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from astrotool_core.acquisition import CommandedMovementContext
from astrotool_core.acquisition.acquisition_state import AcquisitionState
from astrotool_core.acquisition.auto_exposure import AutoExposureConfig
from astrotool_core.acquisition.stable_frame_acquisition import (
    DeliveredFrame,
    FrameAcquisitionResult,
    FrameAcquisitionStatus,
    StableFrameWaiter,
)
from astrotool_core.camera.capabilities import CameraCapabilities, CameraDescriptor, ConversionGain
from astrotool_core.camera.port import CameraPort
from astrotool_core.camera.replay_camera import ReplayCamera
from astrotool_core.camera.touptek_adapter import TouptekDeviceInfo
from astrotool_core.config import MountAlignmentSettings, load_camera_settings
from astrotool_core.diagnostics import DiagnosticService
from astrotool_core.diffraction.optical_reference_model import OpticalConfig
from astrotool_core.filter_wheel.fake_filter_wheel import FakeFilterWheel
from astrotool_core.focus.fake_focuser import FakeFocuser
from astrotool_core.focus.port import FocuserStatus
from astrotool_core.frames.frame import Frame
from astrotool_core.mount.axis_calibration import AxisResponse, CalibrationMatrix
from astrotool_core.mount.operating_mode import OperatingMode, TrackingEnforcer
from astrotool_core.mount.park_port import MountParkStatus
from astrotool_core.mount.port import (
    AxisDirection,
    CommandResult,
    GuidePulseResult,
    MountAxis,
)
from astrotool_core.registration.astap_adapter import (
    AstapSolveHint,
    AstapSolveResult,
    AstapSolveStatus,
)
from astrotool_core.registration.optical_prior import OpticalPrior
from astrotool_core.registration.result import CrossCameraRegistrationResult
from astrotool_core.testing.fake_mount import FakeEquivalentMsMountAdapter as _EqMsMount
from astrotool_core.testing.fake_mount_park import FakeMountPark
from astrotool_core.testing.fake_touptek import FakeTouptekCamera
from astrotool_core.testing.frame_factory import donut_image, single_star_image
from astrotool_core.timing import FakeClock
from collimation_tool.application.mount_align_capture import CaptureRequest as _CaptureRequest
from collimation_tool.application.mount_align_capture import CaptureResult as _CaptureResult
from collimation_tool.application.mount_align_messages import (
    degenerate_calibration_message as _degenerate_calibration_message,
)
from collimation_tool.application.mount_align_plan import CALIBRATION_STEPS as _CALIBRATION_STEPS
from collimation_tool.application.mount_align_positioning import nudge_cap_arcsec
from collimation_tool.application.mount_align_sizing import (
    FALLBACK_CALIBRATION_MS,
    angular_unit_rate,
)
from collimation_tool.ui.camera_panel import CameraPanel
from collimation_tool.ui.focuser_panel import FocuserPanel
from collimation_tool.ui.main_window import MainWindow
from collimation_tool.ui.mount_park_panel import MountParkPanel
from collimation_tool.ui.mount_test_move_panel import (
    MountTestMovePanel,
    MovementSize,
    ScreenDirection,
)
from collimation_tool.ui.mount_test_move_runner import MountTestMoveRunner


@pytest.fixture(autouse=True)
def _frame_relative_nudges(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests pin the frame-relative RA/Dec nudge (`nudge_fixed_angles = false`); the
    default fixed 1/5/20 degree steps are covered by test_mount_align_fixed_angle_steps.py."""
    monkeypatch.setattr(MountTestMovePanel, "_fixed_nudge_arcsec", lambda self: None)


_SHAPE = (240, 240)
_CENTER = (120.0, 120.0)
#: Issue #30: a flat/all-zero frame has zero variance, which
#: measure_translation_offset's own zero-variance guard refuses outright
#: (see e.g. test_a_later_steps_before_capture_waits_for_a_frame_after_
#: the_previous_pulse's own comment) -- check_image_stability (now run on
#: every verify_stability=True capture's own drawn samples) hits that
#: same guard and reports INDETERMINATE, never STABLE. Real, textured
#: content that a test double can return identically call after call
#: (stabilizes immediately) without accidentally exercising that guard.
_NON_FLAT_FRAME = np.random.default_rng(0).normal(loc=500.0, scale=80.0, size=(10, 10))


def _donut_camera(offset: tuple[float, float]) -> ReplayCamera:
    array = donut_image(
        _SHAPE,
        outer_center=_CENTER,
        outer_radius=50.0,
        inner_center=(_CENTER[0] + offset[0], _CENTER[1] + offset[1]),
        inner_radius=20.0,
        peak=3000.0,
        background=100.0,
    )
    return ReplayCamera.from_arrays([array], cycle=True)


def _star_camera(x: float, y: float) -> ReplayCamera:
    array = single_star_image((120, 120), x=x, y=y, peak=2000.0, sigma=2.5, background=100.0)
    return ReplayCamera.from_arrays([array], cycle=True)


def _textured_camera(seed: int) -> ReplayCamera:
    """Plain textured noise, not a star -- detect_sources() finds nothing
    in this (confirmed: 0 sources, "too dark"), standing in for ordinary
    terrestrial content Test Move's "Terrestrial" toggle is for (see
    MountTestMovePanel's own docstring, incident 6fa2aa59)."""
    rng = np.random.default_rng(seed)
    array = rng.normal(loc=500.0, scale=80.0, size=(120, 120))
    return ReplayCamera.from_arrays([array], cycle=True)


def _textured_frame(shape: tuple[int, int]) -> np.ndarray:
    """Issue #43: nudge captures are stability-verified now, and an all-zero frame has no
    structure to verify (the estimator's zero-variance guard) -- fixed textured content."""
    return np.random.default_rng(shape[0] * 1000 + shape[1]).normal(500.0, 80.0, size=shape)


def _stepped_frame_pair(
    base: np.ndarray,
    shifts: list[tuple[tuple[int, int], tuple[int, int]]],
    *,
    stability_sample_count: int = 3,
) -> tuple[Callable[[], np.ndarray], StableFrameWaiter]:
    """A (get_frame, wait_for_frame) pair for injecting synthetic
    per-calibration-step frame content, for a panel's `_get_left_frame`/
    `_wait_for_left_frame` (or `_right_`) pair -- `shifts` is one
    ((before_dy, before_dx), (after_dy, after_dx)) entry per measured
    *(axis, direction)*, in `_CALIBRATION_STEPS`' own order (axis1+,
    axis1-, axis2+, axis2-) -- 4 entries for a full calibration run,
    fewer for a partial one (e.g. a single nudge's own "after").

    Issue #31 Phase C: every direction's own FIRST and REPEAT pulse now
    capture independently (see `_CALIBRATION_STEPS`'s own docstring) --
    since these tests aren't about backlash itself (see
    `tests/core/mount/test_axis_calibration.py`'s own
    `TestDirectionCharacterization` for that), each shift entry is used
    for *both*, i.e. every scripted (before, after) pair backs 2 logical
    captures, not 1.

    Issue #30: with `verify_stability=True` now the default for every
    calibration capture -- including the very first measured step's own
    "before", which used to be the one exception routed through
    `get_frame()` instead -- every capture in a calibration run goes
    through `wait_for_frame` now, `get_frame()` included (kept only as a
    harmless fallback in case some other, non-calibration call site still
    reads it). `acquire_verified_frame`'s own sliding window draws
    `stability_sample_count` consecutive samples that must all agree
    before a capture is accepted, so `wait_for_frame` only advances to
    the next scripted (before/after) entry every `stability_sample_count`
    calls, not every call -- every sample drawn for one logical capture
    must return the identical content, or the fake window would never
    stabilize."""
    sequence: list[tuple[int, int]] = []
    for before, after in shifts:
        sequence.append(before)
        sequence.append(after)
        sequence.append(before)  # FIRST and REPEAT capture identically
        sequence.append(after)
    wait_calls = 0

    def get_frame() -> np.ndarray:
        dy, dx = shifts[0][0]
        return np.roll(np.roll(base, dy, axis=0), dx, axis=1)

    def wait_frame(_reference: float, _timeout: float) -> FrameAcquisitionResult:
        nonlocal wait_calls
        dy, dx = sequence[wait_calls // stability_sample_count]
        wait_calls += 1
        return _ok_result(np.roll(np.roll(base, dy, axis=0), dx, axis=1))

    return get_frame, wait_frame


def _stepped_star_pair(
    positions: list[tuple[tuple[float, float], tuple[float, float]]],
    *,
    stability_sample_count: int = 3,
) -> tuple[Callable[[], np.ndarray], StableFrameWaiter]:
    """Star-mode counterpart to `_stepped_frame_pair` -- see that
    function's own docstring for why every scripted entry (this one
    included) now advances every `stability_sample_count` calls, not
    every call, is duplicated for a direction's own FIRST and REPEAT
    pulse, and why `wait_for_frame` (not `get_frame`) now supplies every
    capture in a calibration run -- one ((before_x, before_y), (after_x,
    after_y)) centroid pair per measured (axis, direction), rendering a
    single_star_image at that position instead of rolling a shared noise
    array."""
    sequence: list[tuple[float, float]] = []
    for before, after in positions:
        sequence.append(before)
        sequence.append(after)
        sequence.append(before)
        sequence.append(after)
    wait_calls = 0

    def get_frame() -> np.ndarray:
        x, y = positions[0][0]
        return single_star_image((120, 120), x=x, y=y, peak=2000.0, sigma=2.5, background=100.0)

    def wait_frame(_reference: float, _timeout: float) -> FrameAcquisitionResult:
        nonlocal wait_calls
        x, y = sequence[wait_calls // stability_sample_count]
        wait_calls += 1
        return _ok_result(
            single_star_image((120, 120), x=x, y=y, peak=2000.0, sigma=2.5, background=100.0)
        )

    return get_frame, wait_frame


def _ok_result(pixels: np.ndarray) -> FrameAcquisitionResult:
    """A `StableFrameWaiter` return value for a test double that always
    "succeeds" -- issue #27's `wait_for_left_frame`/`wait_for_right_frame`
    now return `FrameAcquisitionResult`, not a bare frame."""
    return FrameAcquisitionResult(
        FrameAcquisitionStatus.OK,
        DeliveredFrame(pixels=pixels, captured_at_monotonic=0.0, exposure_seconds=0.0),
    )


def _result_or_unavailable(pixels: np.ndarray | None) -> FrameAcquisitionResult:
    """Like `_ok_result`, but for a test double whose underlying getter
    can also report "no frame" -- maps that to CAMERA_UNAVAILABLE, the
    closest real `FrameAcquisitionStatus` for a plain instant-read
    fallback (see `MountTestMovePanel`'s own `_frame_acquisition_result`,
    which this mirrors for tests that monkeypatch `_wait_for_left_frame`
    directly rather than going through the constructor)."""
    if pixels is None:
        return FrameAcquisitionResult(FrameAcquisitionStatus.CAMERA_UNAVAILABLE)
    return _ok_result(pixels)


def _axis_response(axis: MountAxis, dx_px: float, dy_px: float) -> AxisResponse:
    return AxisResponse(
        axis=axis, direction=AxisDirection.POSITIVE, duration_ms=1000,
        dx_px=dx_px, dy_px=dy_px, px_per_ms=0.0,
    )



def _pin_screen_fractions(panel: MountTestMovePanel) -> None:
    """The screen-move steps these tests were written for (5/15/30 % of the frame); the
    defaults are now 1/5/20 % (operator, 2026-11-21)."""
    import dataclasses

    panel._settings = dataclasses.replace(
        panel._settings,
        screen_move_small_fraction=0.05,
        screen_move_medium_fraction=0.15,
        screen_move_large_fraction=0.30,
    )


class TestDegenerateCalibrationMessage:
    """Direct unit coverage for _degenerate_calibration_message() -- the
    panel-level tests in TestMountTestMovePanel exercise it end-to-end
    through a real (fake) calibration run; these pin its actual wording
    per case without needing to drive a full Run Calibration each time."""

    def test_zero_on_both_cameras_gets_the_mount_cable_note(self) -> None:
        axis1 = _axis_response(MountAxis.AXIS1, 0.0, 0.0)
        axis2 = _axis_response(MountAxis.AXIS2, 0.0, 5.0)
        message = _degenerate_calibration_message(
            "left", axis1, axis2, {MountAxis.AXIS1: _axis_response(MountAxis.AXIS1, 0.0, 0.0)}
        )
        assert "RA-axis measured no motion on either camera" in message
        assert "mount/cable issue" in message

    def test_zero_here_but_real_on_the_other_camera_gets_the_framing_note(self) -> None:
        axis1 = _axis_response(MountAxis.AXIS1, 0.0, 0.0)
        axis2 = _axis_response(MountAxis.AXIS2, 5.0, 0.0)
        message = _degenerate_calibration_message(
            "left", axis1, axis2, {MountAxis.AXIS1: _axis_response(MountAxis.AXIS1, 3.0, 0.0)}
        )
        assert "RA-axis measured no motion here, but Guide confirms real motion" in message
        assert "framing/plate scale" in message

    def test_names_the_correct_other_camera_for_the_right_side(self) -> None:
        axis1 = _axis_response(MountAxis.AXIS1, 0.0, 0.0)
        axis2 = _axis_response(MountAxis.AXIS2, 5.0, 0.0)
        message = _degenerate_calibration_message(
            "right", axis1, axis2, {MountAxis.AXIS1: _axis_response(MountAxis.AXIS1, 3.0, 0.0)}
        )
        assert "Main confirms real motion" in message

    def test_missing_other_camera_data_falls_back_to_the_mount_cable_note(self) -> None:
        # No calibration_partial entry at all for the other camera's AXIS1
        # (e.g. that camera never even connected) -- must not crash, and
        # must not claim a confirmation that was never actually measured.
        axis1 = _axis_response(MountAxis.AXIS1, 0.0, 0.0)
        axis2 = _axis_response(MountAxis.AXIS2, 5.0, 0.0)
        message = _degenerate_calibration_message("left", axis1, axis2, {})
        assert "RA-axis measured no motion on either camera" in message


class _SlowCamera(CameraPort):
    """A CameraPort whose `capture()` actually sleeps for (a small,
    test-fast) requested exposure duration, unlike ReplayCamera/FakeCamera
    (both return near-instantly regardless of the requested exposure,
    which is exactly why they can't exercise exposure-*start*-aware
    freshness checking -- see `wait_for_frame_after`'s own docstring).
    Real wall-clock delay here is what lets a test construct a genuine
    "frame delivered after reference, but its own exposure started before
    it" case deterministically."""

    def __init__(self) -> None:
        self._exposure_ms = 100.0
        self._gain = 100
        self._black_level = 0
        self._conversion_gain = ConversionGain.LCG
        self._cooling_enabled = False
        self._target_temperature_c = -10.0
        self.capture_count = 0

    def connect(self) -> None:
        pass

    def disconnect(self) -> None:
        pass

    def capture(self, exposure_seconds: float) -> Frame:
        time.sleep(exposure_seconds)
        self.capture_count += 1
        array = donut_image(
            _SHAPE, outer_center=_CENTER, outer_radius=50.0,
            inner_center=_CENTER, inner_radius=20.0, peak=3000.0, background=100.0,
        )
        return Frame(pixels=array, header={}, exposure_seconds=exposure_seconds, bit_depth=16)

    def get_exposure_ms(self) -> float:
        return self._exposure_ms

    def set_exposure_ms(self, ms: float) -> None:
        self._exposure_ms = max(0.1, ms)

    def get_gain(self) -> int:
        return self._gain

    def set_gain(self, gain: int) -> None:
        self._gain = gain

    def get_black_level(self) -> int:
        return self._black_level

    def set_black_level(self, level: int) -> None:
        self._black_level = level

    def get_conversion_gain(self) -> ConversionGain:
        return self._conversion_gain

    def set_conversion_gain(self, mode: ConversionGain) -> None:
        self._conversion_gain = mode

    def get_temperature(self) -> float | None:
        return None

    def get_cooling_enabled(self) -> bool:
        return self._cooling_enabled

    def set_cooling_enabled(self, enabled: bool) -> None:
        self._cooling_enabled = bool(enabled)

    def get_target_temperature(self) -> float | None:
        return self._target_temperature_c

    def set_target_temperature(self, celsius: float) -> None:
        self._target_temperature_c = float(celsius)

    def get_descriptor(self) -> CameraDescriptor:
        return CameraDescriptor(
            serial_number="SLOW-0001", logical_name="SlowCamera",
            capabilities=CameraCapabilities(
                min_gain=100, max_gain=3200, min_exposure_ms=0.1, max_exposure_ms=60_000.0,
                supports_cooling=False, supports_hcg=False, supports_lcg=False,
                supports_hdr=False, supports_black_level=False, bit_depth=16,
                pixel_size_um=2.4, sensor_width_px=_SHAPE[1], sensor_height_px=_SHAPE[0],
            ),
        )


class TestWaitForFrameAfter:
    """Direct unit coverage for CameraPanel.wait_for_frame_after() -- the
    panel-level calibration/nudge tests exercise it end-to-end through a
    real (fake) MainWindow; these pin its own behavior directly. Real
    report: "frames in movement are picked on the calibration, causing
    guide to fail" -- latest_mono_frame() reads whatever this panel's own
    poll tick last cached, possibly stale; this instead blocks for one
    genuinely delivered after a given reference time."""

    def test_returns_none_when_not_streaming(self, qapp: object) -> None:
        panel = CameraPanel(_donut_camera((0.0, 0.0)), title="Test")
        result = panel.wait_for_frame_after(time.monotonic(), 0.05)
        assert not result.ok
        assert result.status is FrameAcquisitionStatus.CAMERA_UNAVAILABLE

    def test_returns_a_frame_delivered_after_the_reference_time(self, qapp: object) -> None:
        panel = CameraPanel(_donut_camera((0.0, 0.0)), title="Test")
        panel._exposure_spin.setValue(1.0)  # ReplayCamera defaults to 2000ms -- keep this fast
        panel._start_button.setChecked(True)
        try:
            reference = time.monotonic()
            result = panel.wait_for_frame_after(reference, 2.0)
            assert result.ok
            assert result.frame is not None
        finally:
            panel._start_button.setChecked(False)

    def test_rejects_a_frame_whose_own_exposure_started_before_the_reference(
        self, qapp: object
    ) -> None:
        """Real report, diagnostic c7dc2c3d: "still using frames during
        movement" -- a frame delivered after a pulse/settle finished can
        still have *started* its own exposure beforehand if the exposure
        is long enough (Guide auto-exposing up to 2000ms in real
        diagnostics, comparable to a settle window). Uses `_SlowCamera`
        (a real, if short, per-frame delay) to construct this
        deterministically: set the reference to fall *during* the first
        exposure already in flight, and confirm the frame returned is a
        *later* one (2nd+), not that first already-in-progress one, even
        though the first frame is still "delivered after reference" by
        plain delivery-time bookkeeping."""
        camera = _SlowCamera()
        camera.set_exposure_ms(250.0)
        panel = CameraPanel(camera, title="Test")
        panel._exposure_spin.setValue(250.0)
        panel._start_button.setChecked(True)
        try:
            # Let the first exposure actually start, then set the
            # reference partway through it -- the first frame (delivered
            # ~250ms after *this* moment) would pass a delivery-time-only
            # check but must be rejected here: its own exposure started
            # before this reference.
            time.sleep(0.05)
            reference = time.monotonic()
            result = panel.wait_for_frame_after(reference, 2.0)
            assert result.ok
            assert result.frame is not None
            # The accepted frame is at least the 2nd capture -- the
            # first (already in flight at `reference`) was skipped.
            assert camera.capture_count >= 2
        finally:
            panel._start_button.setChecked(False)

    def test_times_out_when_the_reference_is_in_the_future(self, qapp: object) -> None:
        panel = CameraPanel(_donut_camera((0.0, 0.0)), title="Test")
        panel._start_button.setChecked(True)
        try:
            # No frame can ever be "delivered after" a reference that's
            # still ahead of every real capture -- must time out cleanly,
            # not hang or raise.
            far_future = time.monotonic() + 10.0
            result = panel.wait_for_frame_after(far_future, 0.1)
            assert not result.ok
            # Whichever frame(s) the stream manages to deliver within the
            # short budget can never satisfy a reference 10s in the future
            # -- either none arrive at all (TIMEOUT), or some do but every
            # one's own exposure necessarily started before it
            # (EXPOSURE_OVERLAPPED_MOTION) -- both are a real "not usable"
            # outcome, timing-dependent which one this particular run hits.
            assert result.status in (
                FrameAcquisitionStatus.TIMEOUT,
                FrameAcquisitionStatus.EXPOSURE_OVERLAPPED_MOTION,
            )
        finally:
            panel._start_button.setChecked(False)


def test_window_starts_idle(qapp: object) -> None:
    window = MainWindow(_donut_camera((0.0, 0.0)))
    assert window._left_panel._recommendation_label.text() == "Start the stream to begin."
    assert not window._left_panel._start_button.isChecked()


def test_only_the_main_panel_shows_collimation_advice(qapp: object) -> None:
    """Operator (2026-11-24): collimation and its screw calibration are for the SCT (Main) only;
    the guide scope's panel never shows screw advice."""
    window = MainWindow(_donut_camera((0.0, 0.0)))
    assert window._left_panel._shows_collimation
    assert not window._right_panel._shows_collimation


def test_starting_the_stream_and_polling_measures_and_shows_overlay(qapp: object) -> None:
    window = MainWindow(_donut_camera((5.0, -2.0)))
    panel = window._left_panel
    panel._start_button.setChecked(True)
    try:
        deadline = time.monotonic() + 2.0
        while "px right of the ring centre" not in panel._recommendation_label.text():
            assert time.monotonic() < deadline, "no measurement observed in time"
            time.sleep(0.02)
            panel._poll_frame()

        assert not panel._live_view.pixmap().isNull()
    finally:
        panel._start_button.setChecked(False)


def test_stopping_the_stream_updates_the_label(qapp: object) -> None:
    window = MainWindow(_donut_camera((0.0, 0.0)))
    panel = window._left_panel
    panel._start_button.setChecked(True)
    panel._start_button.setChecked(False)
    assert panel._recommendation_label.text() == "Stream stopped."
    assert panel._stream is None


_COOLED_CAPABILITIES = CameraCapabilities(
    min_gain=100,
    max_gain=3200,
    min_exposure_ms=0.1,
    max_exposure_ms=60_000.0,
    supports_cooling=True,
    supports_hcg=False,
    supports_lcg=True,
    supports_hdr=False,
    supports_black_level=False,
    bit_depth=16,
    pixel_size_um=2.4,
    sensor_width_px=64,
    sensor_height_px=64,
    min_target_temp_c=-30.0,
    max_target_temp_c=20.0,
)


def _cooled_camera() -> ReplayCamera:
    array = np.full((64, 64), 500.0, dtype=np.float32)
    return ReplayCamera.from_arrays([array], cycle=True, capabilities=_COOLED_CAPABILITIES)


class _CallOrderRecordingCamera(ReplayCamera):
    """Wraps set_target_temperature/set_cooling_enabled to record call order,
    so a test can prove the target is set BEFORE cooling is enabled."""

    def __init__(self) -> None:
        array = np.full((64, 64), 500.0, dtype=np.float32)
        super().__init__(
            [Frame(pixels=array, header={}, exposure_seconds=1.0, bit_depth=16)],
            capabilities=_COOLED_CAPABILITIES,
        )
        self.calls: list[str] = []

    def set_target_temperature(self, celsius: float) -> None:
        self.calls.append(f"set_target_temperature({celsius})")
        super().set_target_temperature(celsius)

    def set_cooling_enabled(self, enabled: bool) -> None:
        self.calls.append(f"set_cooling_enabled({enabled})")
        super().set_cooling_enabled(enabled)


class TestCameraPanelCooling:
    """Issue: ToupTek TEC control. Cooling on/off + target-temp widgets are
    gated on CameraCapabilities.supports_cooling; current-temperature display
    is shown for any camera reporting one (both ReplayCamera/FakeCamera
    return None from get_temperature(), so that path is covered indirectly
    via "Temp: --" staying displayed, not by a real hardware value here)."""

    def test_cooling_widgets_are_hidden_for_a_camera_without_a_cooler(
        self, qapp: object
    ) -> None:
        # isHidden() (not isVisible(), which is always False for a never-.show()n
        # widget hierarchy in a headless test) reflects setVisible()'s own explicit
        # request, independent of whether the top-level window is actually shown.
        panel = CameraPanel(_donut_camera((0.0, 0.0)), title="Test")
        assert panel._cooling_checkbox.isHidden()
        assert panel._target_temp_spin.isHidden()

    def test_cooling_widgets_are_visible_for_a_cooling_capable_camera(
        self, qapp: object
    ) -> None:
        panel = CameraPanel(_cooled_camera(), title="Test")
        assert not panel._cooling_checkbox.isHidden()
        assert not panel._target_temp_spin.isHidden()

    def test_the_target_spin_range_is_clamped_from_capabilities(self, qapp: object) -> None:
        panel = CameraPanel(_cooled_camera(), title="Test")
        assert panel._target_temp_spin.minimum() == -30.0
        assert panel._target_temp_spin.maximum() == 20.0

    def test_cooling_always_starts_off_after_connect(self, qapp: object) -> None:
        camera = _cooled_camera()
        camera.set_cooling_enabled(True)  # simulate a leftover "on" state
        panel = CameraPanel(camera, title="Test")
        assert not panel._cooling_checkbox.isChecked()

    def test_toggling_cooling_on_sets_the_target_before_enabling(self, qapp: object) -> None:
        camera = _CallOrderRecordingCamera()
        panel = CameraPanel(camera, title="Test")
        panel._target_temp_spin.setValue(-12.0)
        camera.calls.clear()  # drop the valueChanged-triggered set_target_temperature above

        panel._cooling_checkbox.setChecked(True)

        assert camera.calls == ["set_target_temperature(-12.0)", "set_cooling_enabled(True)"]
        assert camera.get_target_temperature() == -12.0
        assert camera.get_cooling_enabled() is True

    def test_toggling_cooling_off_disables_it_on_the_camera(self, qapp: object) -> None:
        camera = _cooled_camera()
        panel = CameraPanel(camera, title="Test")
        panel._cooling_checkbox.setChecked(True)
        panel._cooling_checkbox.setChecked(False)
        assert camera.get_cooling_enabled() is False

    def test_the_temperature_timer_starts_and_stops_with_the_stream(
        self, qapp: object
    ) -> None:
        panel = CameraPanel(_donut_camera((0.0, 0.0)), title="Test")
        assert not panel._temperature_timer.isActive()
        panel._start_button.setChecked(True)
        try:
            assert panel._temperature_timer.isActive()
        finally:
            panel._start_button.setChecked(False)
        assert not panel._temperature_timer.isActive()
        assert panel._temperature_label.text() == "Temp: --"

    def test_the_restored_switch_path_resets_a_stale_cooling_checkbox(
        self, qapp: object
    ) -> None:
        """The pre-existing _handle_failed_switch() "restored previous
        camera" branch never resynced the panel's controls -- a stale
        checked cooling checkbox from before the failed switch attempt
        must not survive it."""
        devices = [TouptekDeviceInfo(index=0, camera_id="dev-1", display_name="ATR585M")]
        good_camera = _cooled_camera()
        panel = CameraPanel(
            good_camera,
            title="Test",
            device_lister=lambda: devices,
            camera_factory=lambda camera_id: good_camera,
        )
        panel._camera_combo.setCurrentIndex(1)
        panel._on_connect_camera()
        panel._cooling_checkbox.setChecked(True)

        failing_camera = FakeTouptekCamera(fail_connect=True)
        panel._camera_factory = lambda camera_id: failing_camera
        panel._on_connect_camera()  # combo stays on dev-1; this attempt fails and restores it

        assert panel._camera is good_camera
        assert not panel._cooling_checkbox.isChecked()


class TestCameraSelection:
    def test_combo_offers_only_demo_camera_when_no_devices_found(self, qapp: object) -> None:
        demo = _donut_camera((0.0, 0.0))
        window = MainWindow(demo, device_lister=lambda: [])
        combo = window._left_panel._camera_combo
        assert combo.count() == 1
        assert combo.currentIndex() == 0
        assert combo.currentData() is None

    def test_combo_lists_enumerated_touptek_devices(self, qapp: object) -> None:
        devices = [TouptekDeviceInfo(index=0, camera_id="dev-1", display_name="ATR585M Guide")]
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: devices)
        combo = window._left_panel._camera_combo
        assert combo.count() == 2
        assert "ATR585M Guide" in combo.itemText(1)
        assert combo.itemData(1) == devices[0]

    def test_connect_swaps_to_the_selected_touptek_camera_on_success(self, qapp: object) -> None:
        demo = _donut_camera((0.0, 0.0))
        devices = [TouptekDeviceInfo(index=0, camera_id="dev-1", display_name="ATR585M Guide")]
        # logical_name matches what the real device would report post-connect
        # -- see issue #40: the status label is sourced from the response
        # (get_descriptor()), not the pre-connect request.
        fake_touptek = FakeTouptekCamera(logical_name="ATR585M Guide")
        window = MainWindow(
            demo,
            device_lister=lambda: devices,
            camera_factory=lambda camera_id: fake_touptek,
        )
        panel = window._left_panel
        panel._camera_combo.setCurrentIndex(1)
        panel._on_connect_camera()
        assert panel._camera is fake_touptek
        assert "ATR585M Guide" in panel._camera_status_label.text()

    def test_status_label_reflects_the_actually_connected_devices_identity(
        self, qapp: object
    ) -> None:
        """Issue #40: the status label must be sourced from the response
        (the adapter's own get_descriptor(), independently queried post-
        connect) not the request (the combo's pre-connect selection) --
        otherwise a mismatch between what was selected and what actually
        got opened would never be visible to the operator."""
        demo = _donut_camera((0.0, 0.0))
        devices = [TouptekDeviceInfo(index=0, camera_id="id-g3m678m", display_name="G3M678M")]
        fake_touptek = FakeTouptekCamera(logical_name="G3M678M", serial_number="SN-12345")
        window = MainWindow(
            demo,
            device_lister=lambda: devices,
            camera_factory=lambda camera_id: fake_touptek,
        )
        panel = window._left_panel
        panel._camera_combo.setCurrentIndex(1)
        panel._on_connect_camera()
        assert "G3M678M" in panel._camera_status_label.text()
        assert "SN-12345" in panel._camera_status_label.text()

    def test_selecting_g3m678m_connects_g3m678m_not_gpcmos(self, qapp: object) -> None:
        devices = [
            TouptekDeviceInfo(index=0, camera_id="id-g3m678m", display_name="G3M678M"),
            TouptekDeviceInfo(index=1, camera_id="id-gpcmos", display_name="GPCMOS02000"),
        ]
        cameras = {
            "id-g3m678m": FakeTouptekCamera(logical_name="G3M678M", serial_number="SN-A"),
            "id-gpcmos": FakeTouptekCamera(logical_name="GPCMOS02000", serial_number="SN-B"),
        }
        window = MainWindow(
            _donut_camera((0.0, 0.0)),
            device_lister=lambda: devices,
            camera_factory=lambda camera_id: cameras[camera_id],
        )
        panel = window._left_panel
        panel._camera_combo.setCurrentIndex(1)  # G3M678M
        panel._on_connect_camera()
        assert panel._camera is cameras["id-g3m678m"]
        assert "GPCMOS02000" not in panel._camera_status_label.text()

    def test_selecting_gpcmos_connects_gpcmos_not_g3m678m(self, qapp: object) -> None:
        devices = [
            TouptekDeviceInfo(index=0, camera_id="id-g3m678m", display_name="G3M678M"),
            TouptekDeviceInfo(index=1, camera_id="id-gpcmos", display_name="GPCMOS02000"),
        ]
        cameras = {
            "id-g3m678m": FakeTouptekCamera(logical_name="G3M678M", serial_number="SN-A"),
            "id-gpcmos": FakeTouptekCamera(logical_name="GPCMOS02000", serial_number="SN-B"),
        }
        window = MainWindow(
            _donut_camera((0.0, 0.0)),
            device_lister=lambda: devices,
            camera_factory=lambda camera_id: cameras[camera_id],
        )
        panel = window._left_panel
        panel._camera_combo.setCurrentIndex(2)  # GPCMOS02000
        panel._on_connect_camera()
        assert panel._camera is cameras["id-gpcmos"]
        assert "G3M678M" not in panel._camera_status_label.text()

    def test_changing_selection_before_connect_uses_the_new_selection(
        self, qapp: object
    ) -> None:
        devices = [
            TouptekDeviceInfo(index=0, camera_id="id-g3m678m", display_name="G3M678M"),
            TouptekDeviceInfo(index=1, camera_id="id-gpcmos", display_name="GPCMOS02000"),
        ]
        cameras = {
            "id-g3m678m": FakeTouptekCamera(logical_name="G3M678M", serial_number="SN-A"),
            "id-gpcmos": FakeTouptekCamera(logical_name="GPCMOS02000", serial_number="SN-B"),
        }
        window = MainWindow(
            _donut_camera((0.0, 0.0)),
            device_lister=lambda: devices,
            camera_factory=lambda camera_id: cameras[camera_id],
        )
        panel = window._left_panel
        panel._camera_combo.setCurrentIndex(1)  # initially G3M678M
        panel._camera_combo.setCurrentIndex(2)  # changed to GPCMOS02000 before Connect
        panel._on_connect_camera()
        assert panel._camera is cameras["id-gpcmos"]

    def test_main_and_guide_can_select_different_cameras_independently(
        self, qapp: object
    ) -> None:
        devices = [
            TouptekDeviceInfo(index=0, camera_id="id-g3m678m", display_name="G3M678M"),
            TouptekDeviceInfo(index=1, camera_id="id-gpcmos", display_name="GPCMOS02000"),
        ]
        cameras = {
            "id-g3m678m": FakeTouptekCamera(logical_name="G3M678M", serial_number="SN-A"),
            "id-gpcmos": FakeTouptekCamera(logical_name="GPCMOS02000", serial_number="SN-B"),
        }
        window = MainWindow(
            _donut_camera((0.0, 0.0)),
            device_lister=lambda: devices,
            camera_factory=lambda camera_id: cameras[camera_id],
        )
        window._left_panel._camera_combo.setCurrentIndex(1)  # G3M678M on Main
        window._left_panel._on_connect_camera()
        # GPCMOS02000 was excluded from the right combo once left connected
        # G3M678M (see TestTwoPanelExclusion) -- it's still index 1 there.
        window._right_panel._camera_combo.setCurrentIndex(1)  # GPCMOS02000 on Guide
        window._right_panel._on_connect_camera()

        assert window._left_panel._camera is cameras["id-g3m678m"]
        assert window._right_panel._camera is cameras["id-gpcmos"]
        assert "G3M678M" in window._left_panel._camera_status_label.text()
        assert "GPCMOS02000" in window._right_panel._camera_status_label.text()

    def test_connect_failure_shows_error_and_keeps_current_camera(self, qapp: object) -> None:
        demo = _donut_camera((0.0, 0.0))
        devices = [TouptekDeviceInfo(index=0, camera_id="dev-1", display_name="ATR585M Guide")]
        window = MainWindow(
            demo,
            device_lister=lambda: devices,
            camera_factory=lambda camera_id: FakeTouptekCamera(fail_connect=True),
        )
        panel = window._left_panel
        panel._camera_combo.setCurrentIndex(1)
        panel._on_connect_camera()
        assert panel._camera is demo
        assert "failed" in panel._camera_status_label.text().lower()

    def test_reselecting_demo_camera_restores_it(self, qapp: object) -> None:
        demo = _donut_camera((0.0, 0.0))
        devices = [TouptekDeviceInfo(index=0, camera_id="dev-1", display_name="ATR585M Guide")]
        fake_touptek = FakeTouptekCamera()
        window = MainWindow(
            demo,
            device_lister=lambda: devices,
            camera_factory=lambda camera_id: fake_touptek,
        )
        panel = window._left_panel
        panel._camera_combo.setCurrentIndex(1)
        panel._on_connect_camera()
        current: CameraPort = panel._camera
        assert current is fake_touptek

        panel._camera_combo.setCurrentIndex(0)
        panel._on_connect_camera()
        current = panel._camera
        assert current is demo

    def test_camera_controls_disabled_while_streaming(self, qapp: object) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        panel = window._left_panel
        panel._start_button.setChecked(True)
        assert not panel._camera_combo.isEnabled()
        assert not panel._connect_button.isEnabled()
        panel._start_button.setChecked(False)
        assert panel._camera_combo.isEnabled()
        assert panel._connect_button.isEnabled()


class TestTwoPanelExclusion:
    """See the two-camera-panel feature request: connecting a real device
    on one side must remove it from the other side's combo — a ToupTek
    camera only allows one open handle at a time."""

    def test_both_panels_offer_the_same_devices_before_any_connection(
        self, qapp: object
    ) -> None:
        devices = [
            TouptekDeviceInfo(index=0, camera_id="dev-1", display_name="ATR585M"),
            TouptekDeviceInfo(index=1, camera_id="dev-2", display_name="GPCMOS"),
        ]
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: devices)
        assert window._left_panel._camera_combo.count() == 3  # demo + 2
        assert window._right_panel._camera_combo.count() == 3

    def test_connecting_a_device_on_the_left_removes_it_from_the_right_combo(
        self, qapp: object
    ) -> None:
        devices = [
            TouptekDeviceInfo(index=0, camera_id="dev-1", display_name="ATR585M"),
            TouptekDeviceInfo(index=1, camera_id="dev-2", display_name="GPCMOS"),
        ]
        window = MainWindow(
            _donut_camera((0.0, 0.0)),
            device_lister=lambda: devices,
            camera_factory=lambda camera_id: FakeTouptekCamera(),
        )
        window._left_panel._camera_combo.setCurrentIndex(1)  # dev-1
        window._left_panel._on_connect_camera()

        right_ids = {
            window._right_panel._camera_combo.itemData(i).camera_id
            for i in range(1, window._right_panel._camera_combo.count())
        }
        assert right_ids == {"dev-2"}

    def test_connecting_on_the_right_removes_it_from_the_left_combo(
        self, qapp: object
    ) -> None:
        devices = [TouptekDeviceInfo(index=0, camera_id="dev-1", display_name="ATR585M")]
        window = MainWindow(
            _donut_camera((0.0, 0.0)),
            device_lister=lambda: devices,
            camera_factory=lambda camera_id: FakeTouptekCamera(),
        )
        window._right_panel._camera_combo.setCurrentIndex(1)  # dev-1
        window._right_panel._on_connect_camera()

        assert window._left_panel._camera_combo.count() == 1  # demo only

    def test_switching_back_to_demo_restores_the_device_on_the_other_side(
        self, qapp: object
    ) -> None:
        devices = [TouptekDeviceInfo(index=0, camera_id="dev-1", display_name="ATR585M")]
        window = MainWindow(
            _donut_camera((0.0, 0.0)),
            device_lister=lambda: devices,
            camera_factory=lambda camera_id: FakeTouptekCamera(),
        )
        window._left_panel._camera_combo.setCurrentIndex(1)
        window._left_panel._on_connect_camera()
        assert window._right_panel._camera_combo.count() == 1  # excluded

        window._left_panel._camera_combo.setCurrentIndex(0)  # back to demo
        window._left_panel._on_connect_camera()
        assert window._right_panel._camera_combo.count() == 2  # demo + dev-1 again

    def test_both_panels_can_independently_select_the_demo_camera(
        self, qapp: object
    ) -> None:
        """The demo camera has no hardware-conflict constraint — both sides
        may use it at once."""
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        window._left_panel._on_connect_camera()
        window._right_panel._on_connect_camera()
        assert window._left_panel._camera_combo.currentData() is None
        assert window._right_panel._camera_combo.currentData() is None

    def test_exclusion_survives_a_device_lister_returning_fresh_instances(
        self, qapp: object
    ) -> None:
        """Regression test: the real list_devices() builds a brand new
        TouptekDeviceInfo on every call (not the same object each time,
        unlike this test file's usual `lambda: devices` fixtures) — found
        via real-hardware testing that refresh_camera_list()'s selection
        restore silently broke in exactly this situation because
        QComboBox.findData() doesn't reliably match by value for a custom
        Python object, only (sometimes) by identity."""

        def fresh_devices() -> list[TouptekDeviceInfo]:
            return [
                TouptekDeviceInfo(index=0, camera_id="dev-1", display_name="ATR585M"),
                TouptekDeviceInfo(index=1, camera_id="dev-2", display_name="GPCMOS"),
            ]

        window = MainWindow(
            _donut_camera((0.0, 0.0)),
            device_lister=fresh_devices,
            camera_factory=lambda camera_id: FakeTouptekCamera(),
        )
        right = window._right_panel
        # Select (not yet connect) dev-2 on the right before the left side
        # triggers a refresh_camera_list() call.
        right_idx = next(
            i
            for i in range(right._camera_combo.count())
            if (data := right._camera_combo.itemData(i)) is not None
            and data.camera_id == "dev-2"
        )
        right._camera_combo.setCurrentIndex(right_idx)

        window._left_panel._camera_combo.setCurrentIndex(1)  # dev-1
        window._left_panel._on_connect_camera()

        current = right._camera_combo.currentData()
        assert current is not None
        assert current.camera_id == "dev-2"


class TestDiagnosticsCapture:
    """See GitHub issue #10."""

    def test_manual_capture_writes_a_bundle_and_shows_the_uuid(
        self, qapp: object, tmp_path: Path
    ) -> None:
        diagnostics = DiagnosticService(app_name="CollimationTool", diagnostics_dir=tmp_path)
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], diagnostics=diagnostics
        )
        window._diagnostics_note.setText("donut looked lopsided")
        window._on_capture_diagnostics()

        bundles = list(tmp_path.iterdir())
        assert len(bundles) == 1
        assert bundles[0].name in window._diagnostics_status_label.text()
        incident = json.loads((bundles[0] / "incident.json").read_text(encoding="utf-8"))
        assert incident["trigger"] == "manual"
        assert incident["reason"] == "donut looked lopsided"
        # The note field is cleared after a successful capture.
        assert window._diagnostics_note.text() == ""

    def test_status_field_is_read_only_and_selectable_not_a_plain_label(
        self, qapp: object
    ) -> None:
        """See issue #11 — the UUID must be copy/paste-able, not just readable."""
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        assert window._diagnostics_status_label.isReadOnly()

    def test_copy_button_copies_the_incident_uuid_to_the_clipboard(
        self, qapp: object, tmp_path: Path
    ) -> None:
        diagnostics = DiagnosticService(app_name="CollimationTool", diagnostics_dir=tmp_path)
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], diagnostics=diagnostics
        )
        window._on_capture_diagnostics()
        shown_uuid = window._diagnostics_status_label.text()

        window._on_copy_diagnostics_status()

        from PySide6.QtWidgets import QApplication

        clipboard = QApplication.clipboard()
        assert clipboard is not None
        assert clipboard.text() == shown_uuid

    def test_manual_capture_without_a_note_uses_a_default_reason(
        self, qapp: object, tmp_path: Path
    ) -> None:
        diagnostics = DiagnosticService(app_name="CollimationTool", diagnostics_dir=tmp_path)
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], diagnostics=diagnostics
        )
        window._on_capture_diagnostics()

        bundle_dir = next(tmp_path.iterdir())
        incident = json.loads((bundle_dir / "incident.json").read_text(encoding="utf-8"))
        assert incident["reason"]

    def test_capture_includes_both_panels_camera_settings_and_measurement(
        self, qapp: object, tmp_path: Path
    ) -> None:
        diagnostics = DiagnosticService(app_name="CollimationTool", diagnostics_dir=tmp_path)
        window = MainWindow(
            _donut_camera((5.0, -2.0)), device_lister=lambda: [], diagnostics=diagnostics
        )
        panel = window._left_panel
        panel._start_button.setChecked(True)
        try:
            deadline = time.monotonic() + 2.0
            while panel._last_result is None:
                assert time.monotonic() < deadline, "no measurement observed in time"
                time.sleep(0.02)
                panel._poll_frame()
        finally:
            panel._start_button.setChecked(False)

        window._on_capture_diagnostics()
        bundle_dir = next(tmp_path.iterdir())
        incident = json.loads((bundle_dir / "incident.json").read_text(encoding="utf-8"))
        context = incident["context"]
        assert "left" in context
        assert "right" in context
        assert "serial_number" in context["left"]["camera_descriptor"]
        assert "measurement_result" in context["left"]
        # At least one recent frame (from either panel) was captured as
        # raw FITS evidence.
        frames_dir = bundle_dir / "frames"
        assert frames_dir.is_dir()
        assert len(list(frames_dir.iterdir())) >= 1

    def test_capture_includes_the_displayed_image_for_a_streaming_panel(
        self, qapp: object, tmp_path: Path
    ) -> None:
        """See the real-world question this was added for: "Are you
        stored the frames display and the calibration result as well?"
        — the raw FITS in frames/ is unstretched sensor data with no
        overlay; images/*_display.png is what the operator actually saw."""
        diagnostics = DiagnosticService(app_name="CollimationTool", diagnostics_dir=tmp_path)
        window = MainWindow(
            _donut_camera((5.0, -2.0)), device_lister=lambda: [], diagnostics=diagnostics
        )
        panel = window._left_panel
        panel._start_button.setChecked(True)
        try:
            deadline = time.monotonic() + 2.0
            while panel._live_view._base_pixmap is None:
                assert time.monotonic() < deadline, "no frame ever displayed"
                time.sleep(0.02)
                panel._poll_frame()
        finally:
            panel._start_button.setChecked(False)

        window._on_capture_diagnostics()
        bundle_dir = next(tmp_path.iterdir())
        image_path = bundle_dir / "images" / "left_display.png"
        assert image_path.is_file()
        # A real PNG, not an empty/placeholder file.
        assert image_path.read_bytes().startswith(b"\x89PNG")

    def test_capture_omits_fov_calibration_context_when_none_has_run_yet(
        self, qapp: object, tmp_path: Path
    ) -> None:
        diagnostics = DiagnosticService(app_name="CollimationTool", diagnostics_dir=tmp_path)
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], diagnostics=diagnostics
        )
        window._on_capture_diagnostics()
        bundle_dir = next(tmp_path.iterdir())
        incident = json.loads((bundle_dir / "incident.json").read_text(encoding="utf-8"))
        assert "fov_calibration" not in incident["context"]

    def test_capture_includes_the_fov_calibration_result_once_one_has_run(
        self, qapp: object, tmp_path: Path
    ) -> None:
        guide = _starfield(80, 80, n_stars=30, seed=50)
        main_array = guide[20:60, 15:65].copy()
        diagnostics = DiagnosticService(app_name="CollimationTool", diagnostics_dir=tmp_path)
        window = MainWindow(
            ReplayCamera.from_arrays([main_array], cycle=True),
            guide_camera=ReplayCamera.from_arrays([guide], cycle=True),
            device_lister=lambda: [],
            diagnostics=diagnostics,
            main_pixel_scale_arcsec=1.0,
            guide_pixel_scale_arcsec=1.0,
        )
        window._left_panel._start_button.setChecked(True)
        window._right_panel._start_button.setChecked(True)
        try:
            window._left_panel._poll_frame()
            window._right_panel._poll_frame()
        finally:
            window._left_panel._start_button.setChecked(False)
            window._right_panel._start_button.setChecked(False)

        window._on_calibrate_fov()
        deadline = time.monotonic() + 15.0
        while window._calibrate_fov_poll_timer.isActive():
            assert time.monotonic() < deadline, "calibration never completed"
            time.sleep(0.02)
            window._poll_fov_calibration()
        assert window._last_calibration_result is not None  # sanity: a match was found

        window._on_capture_diagnostics()
        bundle_dir = next(tmp_path.iterdir())
        incident = json.loads((bundle_dir / "incident.json").read_text(encoding="utf-8"))
        calibration = incident["context"]["fov_calibration"]
        assert calibration["rotation_deg"] == window._last_calibration_result.rotation_deg
        assert calibration["scale"] == window._last_calibration_result.scale
        assert calibration["confidence"] == window._last_calibration_result.confidence

    def test_recent_frame_buffer_is_bounded_per_panel(self, qapp: object, tmp_path: Path) -> None:
        expected_capacity = 3
        diagnostics = DiagnosticService(app_name="CollimationTool", diagnostics_dir=tmp_path)
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], diagnostics=diagnostics
        )
        panel = window._left_panel
        panel._start_button.setChecked(True)
        try:
            deadline = time.monotonic() + 2.0
            while len(panel._recent_frames) < expected_capacity:
                assert time.monotonic() < deadline, "buffer never filled"
                time.sleep(0.02)
                panel._poll_frame()
            for _ in range(10):
                panel._poll_frame()
        finally:
            panel._start_button.setChecked(False)
        assert len(panel._recent_frames) == expected_capacity

    def test_capture_failure_shows_an_error_and_does_not_raise(
        self, qapp: object, tmp_path: Path
    ) -> None:
        unwritable = tmp_path / "some" / "file.txt"
        unwritable.parent.mkdir()
        unwritable.write_text("not a directory")
        diagnostics = DiagnosticService(
            app_name="CollimationTool", diagnostics_dir=unwritable
        )
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], diagnostics=diagnostics
        )
        window._on_capture_diagnostics()  # must not raise
        assert "failed" in window._diagnostics_status_label.text().lower()

    def test_capture_diagnostics_is_available_by_default_without_injection(
        self, qapp: object
    ) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        assert window._diagnostics is not None


class _CallOrderSpyCamera(ReplayCamera):
    """Records which of set_gain()/set_exposure_ms() was actually called
    first -- see _apply_auto_exposure's own comment (diagnostic 79bcc6a8)
    for why gain must go first. `call_order` is set by the test right
    after construction (via .from_arrays()), not here, to avoid
    reproducing ReplayCamera's own multi-parameter __init__."""

    call_order: list[str]

    def set_gain(self, gain: int) -> None:
        self.call_order.append("gain")
        super().set_gain(gain)

    def set_exposure_ms(self, ms: float) -> None:
        self.call_order.append("exposure")
        super().set_exposure_ms(ms)


class TestAutoExposure:
    """See the follow-up to issue #10: histogram-based auto exposure/gain."""

    def test_checkbox_off_by_default_and_manual_controls_enabled(
        self, qapp: object
    ) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        panel = window._left_panel
        assert not panel._auto_exposure_checkbox.isChecked()
        assert panel._exposure_spin.isEnabled()
        assert panel._gain_spin.isEnabled()

    def test_enabling_disables_manual_spinboxes_and_resets_gain_to_default(
        self, qapp: object
    ) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        panel = window._left_panel
        panel._gain_spin.setValue(250)
        panel._auto_exposure_checkbox.setChecked(True)
        assert not panel._exposure_spin.isEnabled()
        assert not panel._gain_spin.isEnabled()
        assert panel._gain_spin.value() == 100
        assert panel._camera.get_gain() == 100

    def test_disabling_reenables_manual_controls(self, qapp: object) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        panel = window._left_panel
        panel._auto_exposure_checkbox.setChecked(True)
        panel._auto_exposure_checkbox.setChecked(False)
        assert panel._exposure_spin.isEnabled()
        assert panel._gain_spin.isEnabled()

    def test_a_dim_donut_frame_increases_exposure_while_streaming(
        self, qapp: object
    ) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        panel = window._left_panel
        # ReplayCamera's own default (2000ms) happens to equal
        # AutoExposureConfig's default live-view ceiling — starting there
        # would correctly *not* raise exposure any further (it's already
        # at the ceiling), which isn't what this test means to exercise.
        panel._exposure_spin.setValue(10.0)
        initial_exposure = panel._exposure_spin.value()
        panel._auto_exposure_checkbox.setChecked(True)
        panel._start_button.setChecked(True)
        try:
            panel._poll_frame()
            time.sleep(0.05)
            panel._poll_frame()
        finally:
            panel._start_button.setChecked(False)
        # The demo donut's peak (3000) is a small fraction of 16-bit full
        # range — well below the 50-70% target band — so exposure must rise.
        assert panel._exposure_spin.value() > initial_exposure
        assert panel._gain_spin.value() == 100

    def test_no_change_applied_while_auto_exposure_is_off(self, qapp: object) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        panel = window._left_panel
        initial_exposure = panel._exposure_spin.value()
        panel._start_button.setChecked(True)
        try:
            panel._poll_frame()
            time.sleep(0.05)
            panel._poll_frame()
        finally:
            panel._start_button.setChecked(False)
        assert panel._exposure_spin.value() == initial_exposure

    def test_custom_auto_exposure_config_default_gain_is_honored(
        self, qapp: object
    ) -> None:
        window = MainWindow(
            _donut_camera((0.0, 0.0)),
            device_lister=lambda: [],
            auto_exposure_config=AutoExposureConfig(default_gain=250),
        )
        panel = window._left_panel
        panel._auto_exposure_checkbox.setChecked(True)
        assert panel._gain_spin.value() == 250

    def test_a_bright_uniform_frame_within_band_leaves_exposure_unchanged(
        self, qapp: object
    ) -> None:
        # A synthetic in-band frame (60% of 16-bit full range) via
        # ReplayCamera. Only the top ~50 (of 4096) pixels sit at that
        # value — enough that the 99th percentile still lands exactly on
        # it (virtual index 4054.05, well inside the top-50 block), but
        # far from "most pixels at their own max", which
        # auto_exposure's saturation-fraction check treats as genuine
        # hardware saturation regardless of the absolute value.
        array = np.zeros((64, 64), dtype=np.float32)
        array.flat[-50:] = 0.6 * 65535
        camera = ReplayCamera.from_arrays([array], cycle=True)
        window = MainWindow(camera, device_lister=lambda: [])
        panel = window._left_panel
        initial_exposure = panel._exposure_spin.value()
        panel._auto_exposure_checkbox.setChecked(True)
        panel._start_button.setChecked(True)
        try:
            panel._poll_frame()
        finally:
            panel._start_button.setChecked(False)
        assert panel._exposure_spin.value() == initial_exposure
        assert panel._gain_spin.value() == 100

    def test_exposure_never_climbs_past_the_live_view_ceiling(self, qapp: object) -> None:
        """Regression test for a real-hardware bug: exposure could climb
        from a tiny value past 10+ real seconds within a handful of poll
        cycles, then the camera blocked every capture for that long,
        freezing the live view. Exposure must stop climbing at
        AutoExposureConfig's default ceiling (2s) and switch to gain."""
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        panel = window._left_panel
        panel._exposure_spin.setValue(panel._auto_exposure_config.max_auto_exposure_ms)
        panel._auto_exposure_checkbox.setChecked(True)
        panel._start_button.setChecked(True)
        try:
            for _ in range(10):
                panel._poll_frame()
                time.sleep(0.01)
        finally:
            panel._start_button.setChecked(False)
        assert panel._exposure_spin.value() <= panel._auto_exposure_config.max_auto_exposure_ms
        assert panel._gain_spin.value() > 100

    def test_exposure_spin_can_represent_a_cameras_fractional_minimum_exactly(
        self, qapp: object
    ) -> None:
        """Regression test for diagnostic 79bcc6a8: with only 1 decimal,
        clamping to a real camera's own minimum (GPCMOS02000KPA's is
        0.105ms) silently rounded to 0.1ms -- below the camera's actual
        hardware floor, which the SDK then rejected."""
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        panel = window._left_panel
        panel._exposure_spin.setValue(0.105)
        assert panel._exposure_spin.value() == 0.105

    def test_gain_is_corrected_before_exposure_within_one_auto_exposure_step(
        self, qapp: object
    ) -> None:
        """Regression test for diagnostic 79bcc6a8: _apply_auto_exposure
        used to set exposure before gain. A real ToupTek SDK rejection of
        a rounded-off exposure value (HRESULTException/E_INVALIDARG, a
        few microseconds under the camera's true floor) turned out not
        to actually block the line after it -- a direct PySide6 probe
        confirmed a raising valueChanged slot is swallowed at Qt's
        signal-dispatch boundary, not propagated -- but that's an
        implementation detail of this Qt binding, not a guarantee. Gain
        must not depend on it: it's applied first, unconditionally."""
        # A saturated frame at minimum exposure drives both corrections
        # in one step -- see compute_auto_exposure's "too bright even at
        # minimum exposure" case.
        array = np.full((64, 64), 65534.0, dtype=np.float32)  # fully saturated, 16-bit
        # from_arrays() is typed to return the base ReplayCamera (it has
        # no Self-typed classmethod signature) even though it correctly
        # constructs this subclass at runtime -- cast narrows it back.
        camera = cast(_CallOrderSpyCamera, _CallOrderSpyCamera.from_arrays([array], cycle=True))
        camera.call_order = []
        # Above the camera's min_exposure_ms (0.1) so the correction
        # actually changes exposure too, not just gain -- see
        # compute_auto_exposure's "too bright even at minimum exposure"
        # case: 0.15 * 0.6 = 0.09, clamped up to the 0.1 floor.
        camera._exposure_ms = 0.15
        window = MainWindow(camera, device_lister=lambda: [])
        panel = window._left_panel
        panel._auto_exposure_checkbox.setChecked(True)
        panel._gain_spin.setValue(2060)
        camera.call_order.clear()  # drop the setup calls above
        panel._start_button.setChecked(True)
        try:
            panel._poll_frame()
        finally:
            panel._start_button.setChecked(False)
        assert camera.call_order == ["gain", "exposure"]
        assert panel._camera.get_gain() < 2060

    def test_previous_metric_and_gain_are_threaded_across_corrections(
        self, qapp: object
    ) -> None:
        """auto_exposure.py's adaptive gain step (see its "Gain step is
        adaptive" docstring section) needs the (metric, gain) pair from
        this panel's own *previous* correction, since compute_auto_exposure()
        is deliberately stateless -- the panel carries that state itself
        and must thread the latest pair through on every call, not just
        the first."""
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        panel = window._left_panel
        assert panel._auto_exposure_previous_metric is None
        assert panel._auto_exposure_previous_gain is None

        # Exposure already at the live-view ceiling -- a dim-but-not-fully-
        # black frame triggers a *gain* correction immediately (a fully
        # black frame instead pins desired_exposure exactly at the
        # ceiling rather than past it -- see
        # test_fully_black_frame_pushes_exposure_toward_the_live_view_ceiling
        # in test_auto_exposure.py -- so this needs a tiny nonzero signal,
        # same shape as that file's own _frame() helper).
        panel._exposure_spin.setValue(panel._auto_exposure_config.max_auto_exposure_ms)
        dim_pixels = np.zeros((10, 10), dtype=np.float32)
        dim_pixels[-3:] = 1.0
        dim = Frame(
            pixels=dim_pixels, header=fits.Header(), exposure_seconds=0.001, bit_depth=16
        )

        panel._apply_auto_exposure(dim)
        assert panel._auto_exposure_previous_gain == 100  # the gain that produced `dim`
        assert panel._auto_exposure_previous_metric is not None
        # No prior pair yet -- falls back to the fixed step (10).
        assert panel._camera.get_gain() == 110

        panel._apply_auto_exposure(dim)
        # previous_gain must now reflect *this* call's own current_gain
        # (110), not still the very first call's (100).
        assert panel._auto_exposure_previous_gain == 110
        # Same flat frame again -> metric unchanged -> zero sensitivity ->
        # falls back to the fixed step again, same as the first call.
        assert panel._camera.get_gain() == 120

    def test_previous_metric_and_gain_reset_when_auto_exposure_is_freshly_enabled(
        self, qapp: object
    ) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        panel = window._left_panel
        panel._auto_exposure_previous_metric = 0.42
        panel._auto_exposure_previous_gain = 250

        panel._auto_exposure_checkbox.setChecked(True)

        assert panel._auto_exposure_previous_metric is None
        assert panel._auto_exposure_previous_gain is None


class _CaptureFailingCamera(ReplayCamera):
    """capture() always raises -- simulates StreamController's background
    capture thread dying permanently on a real hardware failure (see that
    class's own docstring; real incident 79bcc6a8's follow-up)."""

    def capture(self, exposure_seconds: float) -> Frame:
        raise RuntimeError("simulated capture failure")


class TestStreamErrorVisibility:
    """Regression tests for diagnostic 79bcc6a8's follow-up: a dead
    background capture thread used to be completely invisible --
    diagnostic_context()'s "streaming" flag kept reporting True forever,
    since it only checked `self._stream is not None`. See
    CameraPanel._handle_stream_error's own docstring."""

    def _wait_for_stream_error(self, panel: object, *, timeout_s: float = 5.0) -> None:
        stream = panel._stream  # type: ignore[attr-defined]
        assert stream is not None
        deadline = time.monotonic() + timeout_s
        while stream.state != AcquisitionState.ERROR:
            assert time.monotonic() < deadline, "capture thread never reported an error"
            time.sleep(0.01)

    def test_a_dead_capture_thread_is_surfaced_and_the_panel_resets(
        self, qapp: object
    ) -> None:
        camera = _CaptureFailingCamera.from_arrays(
            [np.zeros((8, 8), dtype=np.float32)], cycle=True
        )
        window = MainWindow(camera, device_lister=lambda: [])
        panel = window._left_panel
        panel._start_button.setChecked(True)
        self._wait_for_stream_error(panel)

        panel._poll_frame()

        assert panel._stream is None
        assert not panel._start_button.isChecked()
        assert panel._start_button.text() == "Start stream"
        assert panel._camera_combo.isEnabled()
        assert panel._connect_button.isEnabled()
        assert "error" in panel._recommendation_label.text().lower()
        assert "simulated capture failure" in panel._recommendation_label.text()
        assert panel.diagnostic_context()["stream_error"] == "simulated capture failure"
        assert panel.diagnostic_context()["streaming"] is False
        window.close()

    def test_no_stream_error_key_when_nothing_has_failed(self, qapp: object) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        assert "stream_error" not in window._left_panel.diagnostic_context()

    def test_a_fresh_stream_start_clears_a_previous_error(self, qapp: object) -> None:
        camera = _CaptureFailingCamera.from_arrays(
            [np.zeros((8, 8), dtype=np.float32)], cycle=True
        )
        window = MainWindow(camera, device_lister=lambda: [])
        panel = window._left_panel
        panel._start_button.setChecked(True)
        self._wait_for_stream_error(panel)
        panel._poll_frame()
        assert "stream_error" in panel.diagnostic_context()

        panel._start_button.setChecked(True)  # restart, still the same failing camera

        assert "stream_error" not in panel.diagnostic_context()
        window.close()


class TestRightPanel:
    """The right/guide panel is a fully independent CameraPanel — spot-check
    it works the same as the left, rather than repeating every case above."""

    def test_right_panel_defaults_to_a_fake_camera_when_not_supplied(
        self, qapp: object
    ) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        assert window._right_panel is not window._left_panel
        assert window._right_panel._camera is not window._left_panel._camera

    def test_explicit_guide_camera_is_used_for_the_right_panel(self, qapp: object) -> None:
        guide = _donut_camera((1.0, 1.0))
        window = MainWindow(
            _donut_camera((0.0, 0.0)), guide_camera=guide, device_lister=lambda: []
        )
        assert window._right_panel._camera is guide

    def test_right_panel_streams_and_measures_independently(self, qapp: object) -> None:
        window = MainWindow(
            _donut_camera((0.0, 0.0)),
            guide_camera=_donut_camera((5.0, -2.0)),
            device_lister=lambda: [],
        )
        panel = window._right_panel
        panel._start_button.setChecked(True)
        try:
            deadline = time.monotonic() + 2.0
            while panel._last_result is None:
                assert time.monotonic() < deadline, "no measurement observed in time"
                time.sleep(0.02)
                panel._poll_frame()
            assert not panel._live_view.pixmap().isNull()
            # The guide scope is not collimated: it shows its stream status, no screw advice.
            assert panel._recommendation_label.text() == "Streaming"
        finally:
            panel._start_button.setChecked(False)
        # The left panel is untouched by the right panel streaming.
        assert window._left_panel._stream is None

    def test_closing_the_window_stops_both_panels(self, qapp: object) -> None:
        window = MainWindow(
            _donut_camera((0.0, 0.0)),
            guide_camera=_donut_camera((0.0, 0.0)),
            device_lister=lambda: [],
        )
        window._left_panel._start_button.setChecked(True)
        window._right_panel._start_button.setChecked(True)
        window.close()
        assert window._left_panel._stream is None
        assert window._right_panel._stream is None


def _camera_with_sensor(width_px: int, height_px: int) -> ReplayCamera:
    caps = CameraCapabilities(
        min_gain=100,
        max_gain=15000,
        min_exposure_ms=0.1,
        max_exposure_ms=3_600_000.0,
        supports_cooling=True,
        supports_hcg=True,
        supports_lcg=True,
        supports_hdr=True,
        supports_black_level=True,
        bit_depth=16,
        pixel_size_um=0.0,
        sensor_width_px=width_px,
        sensor_height_px=height_px,
    )
    return ReplayCamera.from_arrays(
        [np.zeros((height_px, width_px), dtype=np.float32)], capabilities=caps
    )


class TestFovOverlayIntegration:
    """Test below UI: the real rig this feature was built for —
    ATR585M (main, 3840x2160, 0.38"/px) and GPCMOS02000KPA (guide,
    1920x1080, ~3.32"/px) — end to end through MainWindow, not just the
    pure compute_fov_overlay_rect() math (see test_fov_overlay.py for
    that)."""

    _MAIN_SCALE = 0.38
    _GUIDE_SCALE = 3.32

    def test_overlay_computed_for_the_real_rig_specs_end_to_end(self, qapp: object) -> None:
        window = MainWindow(
            _camera_with_sensor(3840, 2160),
            guide_camera=_camera_with_sensor(1920, 1080),
            device_lister=lambda: [],
            main_pixel_scale_arcsec=self._MAIN_SCALE,
            guide_pixel_scale_arcsec=self._GUIDE_SCALE,
        )
        rect = window._right_panel._fov_rect
        assert rect is not None
        assert rect.width == pytest.approx(0.2289, abs=0.001)
        assert rect.height == pytest.approx(0.2289, abs=0.001)
        assert rect.x == pytest.approx((1.0 - rect.width) / 2.0)

    def test_no_overlay_when_a_pixel_scale_is_explicitly_unavailable(
        self, qapp: object
    ) -> None:
        # Deliberately not relying on ~/.SmartTScope/config.toml being
        # absent (true on Windows/CI, but *not* true wherever SmartTScope
        # is actually installed alongside this project, e.g. the Pi this
        # feature was verified on). And deliberately *not* passing None
        # either — None means "unspecified, auto-detect from config" (see
        # MainWindow's constructor), so it can't be used to force "no
        # data" on a machine where the config genuinely exists; 0.0 is a
        # given-but-invalid value, exercised regardless of the machine.
        window = MainWindow(
            _camera_with_sensor(3840, 2160),
            guide_camera=_camera_with_sensor(1920, 1080),
            device_lister=lambda: [],
            main_pixel_scale_arcsec=0.0,
            guide_pixel_scale_arcsec=0.0,
        )
        assert window._right_panel._fov_rect is None

    def test_default_construction_finds_real_data_when_smarttscope_is_installed(
        self, qapp: object, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Verified on the Pi this feature was built for: with no override
        # given, MainWindow reads the real ~/.SmartTScope/config.toml and
        # produces the real rig's overlay — skipped everywhere else.
        # `optics.DEFAULT_CONFIG_PATH` is the import-time (real) location;
        # conftest redirects the owner, so point it back for this one test.
        from astrotool_core.config import paths
        from astrotool_core.optics import DEFAULT_CONFIG_PATH

        if not DEFAULT_CONFIG_PATH.is_file():
            pytest.skip("no ~/.SmartTScope/config.toml on this machine")
        monkeypatch.setattr(paths, "SMARTTSCOPE_CONFIG_PATH", DEFAULT_CONFIG_PATH)
        window = MainWindow(
            _camera_with_sensor(3840, 2160),
            guide_camera=_camera_with_sensor(1920, 1080),
            device_lister=lambda: [],
        )
        rect = window._right_panel._fov_rect
        assert rect is not None
        assert rect.width == pytest.approx(0.2289, abs=0.001)

    def test_overlay_recomputes_when_a_panel_connects_a_differently_sized_camera(
        self, qapp: object
    ) -> None:
        devices = [TouptekDeviceInfo(index=0, camera_id="dev-1", display_name="ATR585M")]
        window = MainWindow(
            _camera_with_sensor(1920, 1080),  # left starts the same size as guide
            guide_camera=_camera_with_sensor(1920, 1080),
            device_lister=lambda: devices,
            camera_factory=lambda camera_id: _camera_with_sensor(3840, 2160),
            main_pixel_scale_arcsec=self._MAIN_SCALE,
            guide_pixel_scale_arcsec=self._GUIDE_SCALE,
        )
        initial_rect = window._right_panel._fov_rect
        assert initial_rect is not None
        # Equal *pixel counts* on both sides initially, but the plate
        # scales still differ (0.38 vs 3.32"/px), so the ratio isn't 1.0.
        assert initial_rect.width == pytest.approx(self._MAIN_SCALE / self._GUIDE_SCALE)

        window._left_panel._camera_combo.setCurrentIndex(1)
        window._left_panel._on_connect_camera()

        updated_rect = window._right_panel._fov_rect
        assert updated_rect is not None
        assert updated_rect.width == pytest.approx(0.2289, abs=0.001)

    def test_overlay_is_visibly_rendered_in_the_guide_panels_live_view(
        self, qapp: object
    ) -> None:
        window = MainWindow(
            _camera_with_sensor(3840, 2160),
            guide_camera=_camera_with_sensor(1920, 1080),
            device_lister=lambda: [],
            main_pixel_scale_arcsec=self._MAIN_SCALE,
            guide_pixel_scale_arcsec=self._GUIDE_SCALE,
        )
        panel = window._right_panel
        panel._start_button.setChecked(True)
        try:
            deadline = time.monotonic() + 2.0
            while panel._live_view._base_pixmap is None:
                assert time.monotonic() < deadline, "no frame rendered in time"
                time.sleep(0.02)
                panel._poll_frame()
        finally:
            panel._start_button.setChecked(False)

        assert panel._live_view._base_pixmap is not None
        image = panel._live_view._base_pixmap.toImage()
        rect = panel._fov_rect
        assert rect is not None
        # Middle of the rectangle's top edge, in native guide-frame pixels.
        x = int((rect.x + rect.width / 2) * 1920)
        y = int(rect.y * 1080)
        edge_color = image.pixelColor(x, y)
        assert edge_color.red() > 200
        assert edge_color.green() > 200
        assert edge_color.blue() < 100

    def test_overlay_stays_detectable_when_the_guide_camera_saturates(
        self, qapp: object
    ) -> None:
        """Below-UI regression for "guide stays black" (real hardware:
        GPCMOS02000KPA pinned at its true ~4094 ADC ceiling, tagged
        bit_depth=16). Two things must now hold end to end: auto-exposure
        must recognize the saturation and stop escalating gain (the real
        runaway was 100->380+), and the main camera's FOV rectangle must
        still be visible on screen — not washed into solid white, not
        hidden by a solid black misread of a saturated sensor."""
        guide_caps = CameraCapabilities(
            min_gain=100,
            max_gain=15000,
            min_exposure_ms=0.1,
            max_exposure_ms=3_600_000.0,
            supports_cooling=True,
            supports_hcg=True,
            supports_lcg=True,
            supports_hdr=True,
            supports_black_level=True,
            bit_depth=16,  # assumed — the sensor's true ADC ceiling is far lower
            pixel_size_um=2.9,
            sensor_width_px=1920,
            sensor_height_px=1080,
        )
        pinned = np.full((1080, 1920), 4094.0, dtype=np.float32)
        guide_camera = ReplayCamera.from_arrays([pinned], cycle=True, capabilities=guide_caps)
        window = MainWindow(
            _camera_with_sensor(3840, 2160),
            guide_camera=guide_camera,
            device_lister=lambda: [],
            main_pixel_scale_arcsec=self._MAIN_SCALE,
            guide_pixel_scale_arcsec=self._GUIDE_SCALE,
        )
        panel = window._right_panel
        panel._gain_spin.setValue(380)  # already escalated once, per the real report
        panel._auto_exposure_checkbox.setChecked(True)
        panel._start_button.setChecked(True)
        try:
            for _ in range(10):
                panel._poll_frame()
                time.sleep(0.01)
            gain_after_settling = panel._gain_spin.value()
            for _ in range(10):
                panel._poll_frame()
                time.sleep(0.01)
        finally:
            panel._start_button.setChecked(False)

        # Recognized as saturated, not "far too dim" — gain must not have
        # kept climbing past where it already was.
        assert panel._gain_spin.value() <= gain_after_settling

        assert panel._live_view._base_pixmap is not None
        image = panel._live_view._base_pixmap.toImage()
        # A background pixel, away from the overlay rectangle: a saturated
        # sensor must render bright (white), not black — detectable as
        # "something is there", just overexposed.
        background = image.pixelColor(10, 10)
        assert background.red() > 200

        rect = panel._fov_rect
        assert rect is not None
        x = int((rect.x + rect.width / 2) * 1920)
        y = int(rect.y * 1080)
        edge_color = image.pixelColor(x, y)
        # The main camera's FOV marker must still read as yellow, distinct
        # from the saturated-white background behind it (same red/green,
        # but background blue is high while the marker's is near zero).
        assert edge_color.blue() < 100


def _starfield(height: int, width: int, *, n_stars: int, seed: int) -> np.ndarray:
    """See tests/collimation/ui/test_fov_registration.py's identical
    helper — duplicated locally rather than imported, matching this
    file's existing convention of small self-contained test fixtures."""
    rng = np.random.default_rng(seed)
    image = np.full((height, width), 100.0, dtype=np.float32)
    ys, xs = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    for _ in range(n_stars):
        cx, cy = rng.uniform(0, width), rng.uniform(0, height)
        peak = rng.uniform(500.0, 3000.0)
        sigma = rng.uniform(1.5, 3.0)
        image += peak * np.exp(-(((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma**2)))
    return image.astype(np.float32)


class TestFovCalibration:
    """See MainWindow's "Calibrate FOV" — content-matches the two
    panels' latest captured frames, replacing the config-only centered
    placeholder with a real (possibly rotated) match."""

    def test_status_message_when_no_frame_has_been_captured_yet(self, qapp: object) -> None:
        window = MainWindow(
            _camera_with_sensor(200, 200),
            guide_camera=_camera_with_sensor(200, 200),
            device_lister=lambda: [],
        )
        window._on_calibrate_fov()
        assert "start both streams" in window._calibrate_fov_status_label.text().lower()

    def test_status_message_when_no_plate_scale_config_is_available(self, qapp: object) -> None:
        guide = _starfield(200, 200, n_stars=40, seed=1)
        main_array = guide[60:140, 60:140].copy()
        window = MainWindow(
            ReplayCamera.from_arrays([main_array], cycle=True),
            guide_camera=ReplayCamera.from_arrays([guide], cycle=True),
            device_lister=lambda: [],
            main_pixel_scale_arcsec=0.0,  # given-but-invalid — see FovOverlayIntegration
            guide_pixel_scale_arcsec=0.0,
        )
        window._left_panel._start_button.setChecked(True)
        window._right_panel._start_button.setChecked(True)
        try:
            window._left_panel._poll_frame()
            window._right_panel._poll_frame()
        finally:
            window._left_panel._start_button.setChecked(False)
            window._right_panel._start_button.setChecked(False)

        window._on_calibrate_fov()
        assert "plate-scale" in window._calibrate_fov_status_label.text().lower()

    def test_a_confident_match_sets_the_guide_panels_polygon(self, qapp: object) -> None:
        # Small enough that even the *default* (production) search
        # parameters — no test-only overrides — complete in ~1s.
        guide = _starfield(80, 80, n_stars=30, seed=2)
        main_array = guide[20:60, 15:65].copy()  # a real, matchable sub-crop
        window = MainWindow(
            ReplayCamera.from_arrays([main_array], cycle=True),
            guide_camera=ReplayCamera.from_arrays([guide], cycle=True),
            device_lister=lambda: [],
            main_pixel_scale_arcsec=1.0,
            guide_pixel_scale_arcsec=1.0,
        )
        window._left_panel._start_button.setChecked(True)
        window._right_panel._start_button.setChecked(True)
        try:
            window._left_panel._poll_frame()
            window._right_panel._poll_frame()
        finally:
            window._left_panel._start_button.setChecked(False)
            window._right_panel._start_button.setChecked(False)

        assert window._left_panel.latest_mono_frame() is not None
        assert window._right_panel.latest_mono_frame() is not None

        window._on_calibrate_fov()
        assert not window._calibrate_fov_button.isEnabled()
        prior_a = OpticalPrior(name="main", sensor_width_px=50, sensor_height_px=40,
                                pixel_scale_arcsec=1.0)
        prior_b = OpticalPrior(name="guide", sensor_width_px=80, sensor_height_px=80,
                                pixel_scale_arcsec=1.0)
        assert (  # a second submit while running is a no-op
            window._fov_calibrator.submit(main_array, guide, prior_a=prior_a, prior_b=prior_b)
            is False
        )

        deadline = time.monotonic() + 15.0
        while window._calibrate_fov_poll_timer.isActive():
            assert time.monotonic() < deadline, "calibration never completed"
            time.sleep(0.02)
            window._poll_fov_calibration()

        assert window._calibrate_fov_button.isEnabled()
        assert window._right_panel._fov_polygon is not None
        assert len(window._right_panel._fov_polygon) == 4
        assert "calibrated" in window._calibrate_fov_status_label.text().lower()

    def test_alignment_guidance_label_absent_before_any_successful_calibration(
        self, qapp: object
    ) -> None:
        window = MainWindow(
            _camera_with_sensor(200, 200),
            guide_camera=_camera_with_sensor(200, 200),
            device_lister=lambda: [],
        )
        assert window._alignment_guidance_label.text() == ""

    def test_alignment_guidance_label_shows_direction_for_a_match_poking_past_guides_edge(
        self, qapp: object
    ) -> None:
        # A genuine partial-overlap geometry (A's footprint pokes past B's
        # own frame edge) is the only case derive_alignment_guidance
        # reports a direction+magnitude for -- a fully-contained match
        # (the common terrestrial happy path) always reports "no
        # adjustment needed" instead (covered by the fully-contained test
        # below). Hand-build that result and inject it the same way the
        # real background thread would deliver a completed outcome, since
        # constructing a genuine poking-past-the-edge match via a real
        # search is exactly the scenario TerrestrialRegistrar's own tests
        # (per this issue's own research) don't yet exercise either.
        from astrotool_core.registration.result import RegistrationMethod, RegistrationStatus
        from collimation_tool.ui.fov_calibrator import FovCalibrationOutcome

        window = MainWindow(
            _camera_with_sensor(200, 200),
            guide_camera=_camera_with_sensor(200, 200),
            device_lister=lambda: [],
        )
        prior_b = OpticalPrior(
            name="guide", sensor_width_px=200, sensor_height_px=200, pixel_scale_arcsec=2.0
        )
        window._pending_prior_b = prior_b
        # A's footprint centered well up-and-left of B's own (100, 100)
        # center, and large enough to poke past B's top/left edges.
        off_center_polygon = ((-20.0, -20.0), (80.0, -20.0), (80.0, 60.0), (-20.0, 60.0))
        result = CrossCameraRegistrationResult(
            status=RegistrationStatus.OK_OVERLAP,
            method=RegistrationMethod.TERRESTRIAL,
            rotation_deg=0.0,
            scale=1.0,
            confidence=0.9,
            polygon_a_in_b=off_center_polygon,
        )
        assert result.ok
        with window._fov_calibrator._lock:
            window._fov_calibrator._latest_outcome = FovCalibrationOutcome(result=result)
        window._poll_fov_calibration()

        guidance_text = window._alignment_guidance_label.text().lower()
        assert "up" in guidance_text and "left" in guidance_text
        assert "arcsec" in guidance_text
        assert window._last_prior_b is prior_b

    def test_alignment_guidance_label_says_no_adjustment_needed_for_a_fully_contained_match(
        self, qapp: object
    ) -> None:
        guide = _starfield(80, 80, n_stars=30, seed=11)
        main_array = guide[20:60, 15:65].copy()
        window = MainWindow(
            ReplayCamera.from_arrays([main_array], cycle=True),
            guide_camera=ReplayCamera.from_arrays([guide], cycle=True),
            device_lister=lambda: [],
            main_pixel_scale_arcsec=1.0,
            guide_pixel_scale_arcsec=1.0,
        )
        window._left_panel._start_button.setChecked(True)
        window._right_panel._start_button.setChecked(True)
        try:
            window._left_panel._poll_frame()
            window._right_panel._poll_frame()
        finally:
            window._left_panel._start_button.setChecked(False)
            window._right_panel._start_button.setChecked(False)

        window._on_calibrate_fov()
        deadline = time.monotonic() + 15.0
        while window._calibrate_fov_poll_timer.isActive():
            assert time.monotonic() < deadline, "calibration never completed"
            time.sleep(0.02)
            window._poll_fov_calibration()

        guidance_text = window._alignment_guidance_label.text().lower()
        assert "no adjustment needed" in guidance_text
        assert window._last_prior_b is not None

    def test_alignment_guidance_label_survives_a_later_failed_run(self, qapp: object) -> None:
        guide = _starfield(80, 80, n_stars=30, seed=9)
        main_array = guide[20:60, 15:65].copy()
        window = MainWindow(
            ReplayCamera.from_arrays([main_array], cycle=True),
            guide_camera=ReplayCamera.from_arrays([guide], cycle=True),
            device_lister=lambda: [],
            main_pixel_scale_arcsec=1.0,
            guide_pixel_scale_arcsec=1.0,
        )
        window._left_panel._start_button.setChecked(True)
        window._right_panel._start_button.setChecked(True)
        try:
            window._left_panel._poll_frame()
            window._right_panel._poll_frame()
        finally:
            window._left_panel._start_button.setChecked(False)
            window._right_panel._start_button.setChecked(False)

        window._on_calibrate_fov()
        deadline = time.monotonic() + 15.0
        while window._calibrate_fov_poll_timer.isActive():
            assert time.monotonic() < deadline, "calibration never completed"
            time.sleep(0.02)
            window._poll_fov_calibration()

        first_guidance_text = window._alignment_guidance_label.text()
        assert first_guidance_text != ""

        # Simulate a later failed run completing, the same way the real
        # background thread delivers a "no confident match" outcome —
        # _poll_fov_calibration only ever reads FovCalibrator.take_latest().
        from astrotool_core.registration.result import RegistrationMethod, RegistrationStatus
        from collimation_tool.ui.fov_calibrator import FovCalibrationOutcome

        failed_result = CrossCameraRegistrationResult(
            status=RegistrationStatus.NO_VALID_REGISTRATION,
            method=RegistrationMethod.TERRESTRIAL,
        )
        assert not failed_result.ok
        window._calibrate_fov_poll_timer.start()
        with window._fov_calibrator._lock:
            window._fov_calibrator._latest_outcome = FovCalibrationOutcome(result=failed_result)
        window._poll_fov_calibration()

        assert window._alignment_guidance_label.text() == first_guidance_text

    def test_status_shows_progress_while_calibration_is_running(self, qapp: object) -> None:
        """See the real bug: "Calibration started but working without any
        status on progress" — a static message for a ~2-minute search
        looked indistinguishable from a hang."""
        guide = _starfield(120, 120, n_stars=40, seed=3)
        main_array = guide[30:90, 25:100].copy()
        window = MainWindow(
            ReplayCamera.from_arrays([main_array], cycle=True),
            guide_camera=ReplayCamera.from_arrays([guide], cycle=True),
            device_lister=lambda: [],
            main_pixel_scale_arcsec=1.0,
            guide_pixel_scale_arcsec=1.0,
        )
        window._left_panel._start_button.setChecked(True)
        window._right_panel._start_button.setChecked(True)
        try:
            window._left_panel._poll_frame()
            window._right_panel._poll_frame()
        finally:
            window._left_panel._start_button.setChecked(False)
            window._right_panel._start_button.setChecked(False)

        window._on_calibrate_fov()

        deadline = time.monotonic() + 15.0
        saw_progress_text = False
        while window._calibrate_fov_poll_timer.isActive():
            assert time.monotonic() < deadline, "calibration never completed"
            time.sleep(0.01)
            window._poll_fov_calibration()
            status = window._calibrate_fov_status_label.text()
            if "/" in status and "%" in status:
                saw_progress_text = True

        assert saw_progress_text, "status label never showed a completed/total progress update"

    def test_keep_calibrating_is_off_by_default_and_does_not_auto_restart(
        self, qapp: object
    ) -> None:
        guide = _starfield(80, 80, n_stars=30, seed=42)
        main_array = guide[20:60, 15:65].copy()
        window = MainWindow(
            ReplayCamera.from_arrays([main_array], cycle=True),
            guide_camera=ReplayCamera.from_arrays([guide], cycle=True),
            device_lister=lambda: [],
            main_pixel_scale_arcsec=1.0,
            guide_pixel_scale_arcsec=1.0,
        )
        window._left_panel._start_button.setChecked(True)
        window._right_panel._start_button.setChecked(True)
        try:
            window._left_panel._poll_frame()
            window._right_panel._poll_frame()
        finally:
            window._left_panel._start_button.setChecked(False)
            window._right_panel._start_button.setChecked(False)

        assert not window._auto_recalibrate_checkbox.isChecked()
        window._on_calibrate_fov()

        deadline = time.monotonic() + 15.0
        while window._calibrate_fov_poll_timer.isActive():
            assert time.monotonic() < deadline, "calibration never completed"
            time.sleep(0.02)
            window._poll_fov_calibration()

        # One run completed and nothing restarted it.
        assert not window._calibrate_fov_poll_timer.isActive()
        assert not window._fov_calibrator.is_busy
        window.close()

    def test_keep_calibrating_checked_restarts_after_the_overlay_updates(
        self, qapp: object
    ) -> None:
        guide = _starfield(80, 80, n_stars=30, seed=5)
        main_array = guide[20:60, 15:65].copy()
        window = MainWindow(
            ReplayCamera.from_arrays([main_array], cycle=True),
            guide_camera=ReplayCamera.from_arrays([guide], cycle=True),
            device_lister=lambda: [],
            main_pixel_scale_arcsec=1.0,
            guide_pixel_scale_arcsec=1.0,
        )
        window._left_panel._start_button.setChecked(True)
        window._right_panel._start_button.setChecked(True)
        try:
            window._left_panel._poll_frame()
            window._right_panel._poll_frame()
        finally:
            window._left_panel._start_button.setChecked(False)
            window._right_panel._start_button.setChecked(False)

        # Detect the auto-restart via a *decrease* in reported progress
        # (a fresh run's `completed` resets to a low number after the
        # previous run finished near its own total) rather than watching
        # the poll timer go idle or the status text change: with
        # auto-restart on, a completed run is immediately followed by a
        # new submit() inside the same _poll_fov_calibration() call, so
        # neither isActive() nor the status label are ever observed in
        # their momentary "just finished" state from outside. (An earlier
        # version of this test instead wrapped FovCalibrator.submit in a
        # counting closure — that captured the original *bound* method,
        # creating a reference cycle back through `__self__` to the very
        # object being patched, which delayed this whole window's
        # QTimers past normal refcounting cleanup into an unpredictable
        # later GC pass and crashed a later, unrelated test.)
        window._auto_recalibrate_checkbox.setChecked(True)
        window._on_calibrate_fov()

        restarted = False
        last_completed = 0
        deadline = time.monotonic() + 15.0
        while not restarted:
            assert time.monotonic() < deadline, "auto-restart was never observed"
            time.sleep(0.01)
            window._poll_fov_calibration()
            progress = window._fov_calibrator.latest_progress()
            if progress is not None:
                completed, _total = progress
                if completed < last_completed:
                    restarted = True
                last_completed = completed
        assert window._right_panel._fov_polygon is not None  # the first run's overlay landed

        # A second run is now in flight — turn the switch off so it
        # doesn't restart again, then let this one finish.
        window._auto_recalibrate_checkbox.setChecked(False)
        deadline = time.monotonic() + 15.0
        while window._calibrate_fov_poll_timer.isActive():
            assert time.monotonic() < deadline, "final calibration never completed"
            time.sleep(0.01)
            window._poll_fov_calibration()

        assert not window._calibrate_fov_poll_timer.isActive()

    def test_changing_a_connected_camera_clears_a_stale_calibrated_polygon(
        self, qapp: object
    ) -> None:
        window = MainWindow(
            _camera_with_sensor(200, 200),
            guide_camera=_camera_with_sensor(200, 200),
            device_lister=lambda: [],
            main_pixel_scale_arcsec=1.0,
            guide_pixel_scale_arcsec=1.0,
        )
        window._right_panel.set_fov_polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
        window._update_fov_overlay()
        assert window._right_panel._fov_polygon is None


def _make_wcs(
    *, crval_deg: tuple[float, float], crpix: tuple[float, float], pixel_scale_deg: float
) -> WCS:
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = list(crval_deg)
    wcs.wcs.crpix = list(crpix)
    wcs.wcs.cd = [[-pixel_scale_deg, 0.0], [0.0, pixel_scale_deg]]
    return wcs


class _FakeAstapSolver:
    """Mirrors test_star_field_registrar.py's own _FakeSolver convention
    -- see that file for why every registration test here builds
    synthetic WCS objects rather than touching a real ASTAP process."""

    def __init__(self, results: dict[str, AstapSolveResult]) -> None:
        self._results = results
        self.calls: list[Path] = []

    def is_available(self) -> bool:
        return True

    def solve(self, fits_path: Path, *, hint: AstapSolveHint | None = None) -> AstapSolveResult:
        self.calls.append(fits_path)
        return self._results[fits_path.name]


class TestStarFieldMode:
    """Issue #29: the "Star-field (ASTAP)" registration mode alongside
    the pre-existing "Terrestrial (NCC)" one -- see FovCalibrator.
    submit_star_field's own docstring for the temp-FITS-file plumbing
    this exercises end to end."""

    def test_terrestrial_mode_is_selected_by_default(self, qapp: object) -> None:
        window = MainWindow(
            _camera_with_sensor(200, 200),
            guide_camera=_camera_with_sensor(200, 200),
            device_lister=lambda: [],
        )
        assert window._terrestrial_mode_button.isChecked()
        assert not window._star_field_mode_button.isChecked()

    def test_star_field_mode_calibration_uses_the_injected_solver(self, qapp: object) -> None:
        scale_deg = 0.0005
        center = (150.0, 20.0)
        wcs_a = _make_wcs(crval_deg=center, crpix=(20, 15), pixel_scale_deg=scale_deg)
        wcs_b = _make_wcs(crval_deg=center, crpix=(100, 75), pixel_scale_deg=scale_deg)
        solver = _FakeAstapSolver({
            "main.fits": AstapSolveResult(AstapSolveStatus.SOLVED, wcs=wcs_a),
            "guide.fits": AstapSolveResult(AstapSolveStatus.SOLVED, wcs=wcs_b),
        })
        window = MainWindow(
            _camera_with_sensor(40, 30),
            guide_camera=_camera_with_sensor(200, 150),
            device_lister=lambda: [],
            main_pixel_scale_arcsec=1.0,
            guide_pixel_scale_arcsec=1.0,
            astap_solver=solver,
        )
        window._left_panel._start_button.setChecked(True)
        window._right_panel._start_button.setChecked(True)
        try:
            window._left_panel._poll_frame()
            window._right_panel._poll_frame()
        finally:
            window._left_panel._start_button.setChecked(False)
            window._right_panel._start_button.setChecked(False)

        window._operating_astronomical_button.click()  # #48: ASTAP star-field follows the mode
        assert window._star_field_mode_button.isChecked()
        window._on_calibrate_fov()

        deadline = time.monotonic() + 15.0
        while window._calibrate_fov_poll_timer.isActive():
            assert time.monotonic() < deadline, "calibration never completed"
            time.sleep(0.02)
            window._poll_fov_calibration()

        assert len(solver.calls) == 2
        assert window._right_panel._fov_polygon is not None
        assert "star_field" in window._calibrate_fov_status_label.text().lower()

    def test_star_field_mode_reports_astap_unavailable_without_crashing(
        self, qapp: object
    ) -> None:
        solver = _FakeAstapSolver({
            "main.fits": AstapSolveResult(
                AstapSolveStatus.ASTAP_UNAVAILABLE, message="astap_cli not found"
            ),
        })
        window = MainWindow(
            _camera_with_sensor(40, 30),
            guide_camera=_camera_with_sensor(200, 150),
            device_lister=lambda: [],
            main_pixel_scale_arcsec=1.0,
            guide_pixel_scale_arcsec=1.0,
            astap_solver=solver,
        )
        window._left_panel._start_button.setChecked(True)
        window._right_panel._start_button.setChecked(True)
        try:
            window._left_panel._poll_frame()
            window._right_panel._poll_frame()
        finally:
            window._left_panel._start_button.setChecked(False)
            window._right_panel._start_button.setChecked(False)

        window._operating_astronomical_button.click()  # #48: ASTAP star-field follows the mode
        assert window._star_field_mode_button.isChecked()
        window._on_calibrate_fov()

        deadline = time.monotonic() + 15.0
        while window._calibrate_fov_poll_timer.isActive():
            assert time.monotonic() < deadline, "calibration never completed"
            time.sleep(0.02)
            window._poll_fov_calibration()

        assert window._right_panel._fov_polygon is None
        assert "astap_unavailable" in window._calibrate_fov_status_label.text().lower()


class TestArtificialStarMode:
    """Issue #37: the "Artificial Star" registration mode -- a single
    isolated point source, no ASTAP, no rich terrestrial texture."""

    def test_a_third_mode_button_is_present_and_selectable(self, qapp: object) -> None:
        window = MainWindow(
            _camera_with_sensor(200, 200),
            guide_camera=_camera_with_sensor(200, 200),
            device_lister=lambda: [],
        )
        assert not window._artificial_star_mode_button.isChecked()

        window._artificial_star_mode_button.setChecked(True)

        assert window._artificial_star_mode_button.isChecked()
        assert not window._terrestrial_mode_button.isChecked()
        assert not window._star_field_mode_button.isChecked()

    def test_choosing_artificial_star_mode_drives_submit_artificial_star_and_marks_the_match(
        self, qapp: object
    ) -> None:
        # ReplayCamera's own capabilities (sensor_width_px/height_px)
        # default to a fixed size unrelated to the array's own shape --
        # this registrar's own INSUFFICIENT_PRIOR gate cares about the
        # configured sensor sizes, unlike Terrestrial/StarField, so the
        # capabilities must be overridden to match the real arrays below
        # (same pattern as _camera_with_sensor, plus real content).
        main_array = single_star_image((120, 120), x=60.0, y=60.0, peak=5000.0, sigma=2.0)
        guide_array = single_star_image((400, 400), x=220.0, y=190.0, peak=5000.0, sigma=2.0)
        main_caps = CameraCapabilities(
            min_gain=100, max_gain=15000, min_exposure_ms=0.1, max_exposure_ms=3_600_000.0,
            supports_cooling=True, supports_hcg=True, supports_lcg=True, supports_hdr=True,
            supports_black_level=True, bit_depth=16, pixel_size_um=0.0,
            sensor_width_px=120, sensor_height_px=120,
        )
        guide_caps = CameraCapabilities(
            min_gain=100, max_gain=15000, min_exposure_ms=0.1, max_exposure_ms=3_600_000.0,
            supports_cooling=True, supports_hcg=True, supports_lcg=True, supports_hdr=True,
            supports_black_level=True, bit_depth=16, pixel_size_um=0.0,
            sensor_width_px=400, sensor_height_px=400,
        )
        window = MainWindow(
            ReplayCamera.from_arrays([main_array], cycle=True, capabilities=main_caps),
            guide_camera=ReplayCamera.from_arrays(
                [guide_array], cycle=True, capabilities=guide_caps
            ),
            device_lister=lambda: [],
            main_pixel_scale_arcsec=1.0,
            guide_pixel_scale_arcsec=1.0,
        )
        window._left_panel._start_button.setChecked(True)
        window._right_panel._start_button.setChecked(True)
        try:
            window._left_panel._poll_frame()
            window._right_panel._poll_frame()
        finally:
            window._left_panel._start_button.setChecked(False)
            window._right_panel._start_button.setChecked(False)

        window._artificial_star_mode_button.setChecked(True)
        window._on_calibrate_fov()

        deadline = time.monotonic() + 15.0
        while window._calibrate_fov_poll_timer.isActive():
            assert time.monotonic() < deadline, "calibration never completed"
            time.sleep(0.02)
            window._poll_fov_calibration()

        assert window._right_panel._fov_polygon is not None
        assert "artificial_star" in window._calibrate_fov_status_label.text().lower()
        assert window._right_panel._matched_point is not None
        assert window._right_panel._matched_point == pytest.approx((220.0, 190.0), abs=1.0)

    def test_a_failed_attempt_is_still_captured_for_diagnostics(self, qapp: object) -> None:
        from astrotool_core.registration.result import RegistrationMethod, RegistrationStatus
        from collimation_tool.ui.fov_calibrator import FovCalibrationOutcome

        window = MainWindow(
            _camera_with_sensor(200, 200),
            guide_camera=_camera_with_sensor(200, 200),
            device_lister=lambda: [],
        )
        result = CrossCameraRegistrationResult(
            method=RegistrationMethod.ARTIFICIAL_STAR,
            status=RegistrationStatus.AMBIGUOUS_MATCH,
            diagnostics={"candidate_count_b": 2},
        )
        with window._fov_calibrator._lock:
            window._fov_calibrator._latest_outcome = FovCalibrationOutcome(result=result)
        window._poll_fov_calibration()

        assert window._last_calibration_attempt is result
        assert window._last_calibration_result is None  # never promoted -- not .ok
        context = window._diagnostic_context()
        assert context["fov_calibration_last_attempt"] is result
        assert "fov_calibration" not in context


class TestCameraSettingsPersistence:
    """"Add storing own settings for cameras connected as the default
    startup settings. Assumption is, that the hardware will not change
    each time" — see astrotool_core.config.camera_settings. `tmp_path`
    isolation is automatic (see conftest.py's autouse fixture patching
    MainWindow's default settings path), so these tests don't need to
    pass camera_settings_path explicitly — two MainWindow(...) calls in
    the same test share the same tmp_path/config.toml, same as two real
    app launches would share the real config.toml."""

    def test_connecting_a_device_persists_its_camera_id(self, qapp: object) -> None:
        devices = [TouptekDeviceInfo(index=0, camera_id="dev-1", display_name="ATR585M")]
        window = MainWindow(
            _donut_camera((0.0, 0.0)),
            device_lister=lambda: devices,
            camera_factory=lambda camera_id: FakeTouptekCamera(),
        )
        window._left_panel._camera_combo.setCurrentIndex(1)
        window._left_panel._on_connect_camera()

        saved = load_camera_settings(window._camera_settings_path)
        assert saved["main"].camera_id == "dev-1"

    def test_editing_exposure_and_gain_persists_them(self, qapp: object) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        window._left_panel._exposure_spin.setValue(123.0)
        window._left_panel._gain_spin.setValue(150)

        saved = load_camera_settings(window._camera_settings_path)
        assert saved["main"].exposure_ms == pytest.approx(123.0)
        assert saved["main"].gain == 150

    def test_toggling_auto_exposure_persists_it(self, qapp: object) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        window._left_panel._auto_exposure_checkbox.setChecked(True)

        saved = load_camera_settings(window._camera_settings_path)
        assert saved["main"].auto_exposure_enabled is True

    def test_a_later_launch_restores_the_previous_camera_and_settings(
        self, qapp: object
    ) -> None:
        devices = [TouptekDeviceInfo(index=0, camera_id="dev-1", display_name="ATR585M")]
        fake_touptek = FakeTouptekCamera()
        first = MainWindow(
            _donut_camera((0.0, 0.0)),
            device_lister=lambda: devices,
            camera_factory=lambda camera_id: fake_touptek,
        )
        first._left_panel._camera_combo.setCurrentIndex(1)
        first._left_panel._on_connect_camera()
        # Auto-exposure toggled on *before* the manual exposure/gain edits:
        # checking it forces gain to the auto-exposure config's own default
        # (see _on_auto_exposure_toggled) — setting it last would clobber
        # the 200 this test means to persist and restore.
        first._left_panel._auto_exposure_checkbox.setChecked(True)
        first._left_panel._exposure_spin.setValue(321.0)
        first._left_panel._gain_spin.setValue(200)

        second = MainWindow(
            _donut_camera((0.0, 0.0)),
            device_lister=lambda: devices,
            camera_factory=lambda camera_id: fake_touptek,
        )
        panel = second._left_panel
        assert panel._camera is fake_touptek
        assert panel._camera_combo.currentData() == devices[0]
        assert panel._exposure_spin.value() == pytest.approx(321.0)
        assert panel._gain_spin.value() == 200
        assert panel._auto_exposure_checkbox.isChecked()

    def test_restoring_a_custom_gain_survives_auto_exposure_also_being_restored_on(
        self, qapp: object
    ) -> None:
        """Checking "Auto exposure/gain" forces gain to the auto-exposure
        config's own default (see _on_auto_exposure_toggled) — restoring
        the checkbox after the saved gain would silently re-clobber it
        right back to that default."""
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        window._left_panel._auto_exposure_checkbox.setChecked(True)
        window._left_panel._gain_spin.setValue(777)

        second = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        assert second._left_panel._auto_exposure_checkbox.isChecked()
        assert second._left_panel._gain_spin.value() == 777

    def test_a_saved_camera_no_longer_enumerated_falls_back_to_the_demo_camera(
        self, qapp: object
    ) -> None:
        devices = [TouptekDeviceInfo(index=0, camera_id="dev-1", display_name="ATR585M")]
        first = MainWindow(
            _donut_camera((0.0, 0.0)),
            device_lister=lambda: devices,
            camera_factory=lambda camera_id: FakeTouptekCamera(),
        )
        first._left_panel._camera_combo.setCurrentIndex(1)
        first._left_panel._on_connect_camera()

        demo = _donut_camera((0.0, 0.0))
        second = MainWindow(demo, device_lister=lambda: [])  # dev-1 no longer present
        assert second._left_panel._camera is demo
        assert second._left_panel._camera_combo.currentData() is None

    def test_no_saved_settings_file_leaves_panels_on_the_demo_camera(
        self, qapp: object
    ) -> None:
        demo = _donut_camera((0.0, 0.0))
        window = MainWindow(demo, device_lister=lambda: [])
        assert window._left_panel._camera is demo
        assert not window._left_panel._auto_exposure_checkbox.isChecked()


def _wait_for_jog(panel: FocuserPanel) -> None:
    """S6.8c: the jog's move runs on a background worker -- wait (real time, bounded) for it."""
    deadline = time.monotonic() + 5.0
    while panel._jog.is_busy:
        assert time.monotonic() < deadline, "the jog never ended"
        threading.Event().wait(0.001)


class _ScriptedMovingFocuser(FakeFocuser):
    """FakeFocuser reports is_moving()==False always (moves complete
    instantly), which can't exercise a genuine Busy->Ok transition. This
    reports is_moving()==True for `busy_polls` simulated poll cycles
    after each move() before settling, so tests can observe FocuserPanel's
    _move_in_flight reacting to real Busy->Ok timing — see incident
    87349fd3. `is_moving()`/`status()` are plain, repeatable *reads* of
    the current busy state (like real cached hardware status) — call
    `tick()` once per simulated poll cycle to advance it, decoupled from
    however many times FocuserPanel itself happens to read is_moving()
    within one real _poll_status() call."""

    def __init__(self, *, busy_polls: int = 2) -> None:
        super().__init__()
        self._busy_polls = busy_polls
        self._remaining_busy = 0

    def move(self, steps: int) -> None:
        super().move(steps)
        self._remaining_busy = self._busy_polls

    def is_moving(self) -> bool:
        return self._remaining_busy > 0

    def status(self) -> FocuserStatus:
        # FakeFocuser.status() hardcodes moving=False regardless of
        # is_moving() (fine for its own always-instant-move purpose) --
        # FocuserPanel's busy-tracking reads status.moving, not
        # is_moving() directly, so this must actually delegate.
        base = super().status()
        return FocuserStatus(
            available=base.available,
            position=base.position,
            max_position=base.max_position,
            moving=self.is_moving(),
        )

    def tick(self) -> None:
        if self._remaining_busy > 0:
            self._remaining_busy -= 1


class TestFocuserPanel:
    """Manual in/out jog control for the main optical train's OnStep
    focuser — see FocuserPanel's docstring. FakeFocuser stands in for a
    real IndiFocuserAdapter here; the INDI wire protocol itself is
    covered by tests/core/indi and tests/core/focus instead."""

    def test_starts_disconnected_with_move_buttons_disabled(self, qapp: object) -> None:
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], focuser=FakeFocuser()
        )
        panel = window._focuser_panel
        assert not panel._in_button.isEnabled()
        assert not panel._out_button.isEnabled()

    def test_connecting_enables_move_buttons(self, qapp: object) -> None:
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], focuser=FakeFocuser()
        )
        panel = window._focuser_panel
        panel._connect_button.setChecked(True)
        assert panel._in_button.isEnabled()
        assert panel._out_button.isEnabled()

    def test_connect_failure_keeps_buttons_disabled_and_shows_the_error(
        self, qapp: object
    ) -> None:
        window = MainWindow(
            _donut_camera((0.0, 0.0)),
            device_lister=lambda: [],
            focuser=FakeFocuser(fail_connect=True),
        )
        panel = window._focuser_panel
        panel._connect_button.setChecked(True)
        assert not panel._in_button.isEnabled()
        assert "failed" in panel._status_label.text().lower()

    def test_out_button_moves_outward_by_the_selected_step_size(self, qapp: object) -> None:
        focuser = FakeFocuser()
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], focuser=focuser
        )
        panel = window._focuser_panel
        panel._connect_button.setChecked(True)
        panel._step_group.button(100).setChecked(True)
        panel._out_button.click()
        _wait_for_jog(panel)
        assert focuser.get_position() == 100

    def test_in_button_moves_inward_by_the_selected_step_size(self, qapp: object) -> None:
        focuser = FakeFocuser()
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], focuser=focuser
        )
        panel = window._focuser_panel
        panel._connect_button.setChecked(True)
        panel._step_group.button(10).setChecked(True)
        panel._in_button.click()
        _wait_for_jog(panel)
        assert focuser.get_position() == -10

    def test_step_size_of_200_is_offered(self, qapp: object) -> None:
        focuser = FakeFocuser()
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], focuser=focuser
        )
        panel = window._focuser_panel
        panel._connect_button.setChecked(True)
        panel._step_group.button(200).setChecked(True)
        panel._out_button.click()
        _wait_for_jog(panel)
        assert focuser.get_position() == 200

    def test_default_step_size_is_one(self, qapp: object) -> None:
        focuser = FakeFocuser()
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], focuser=focuser
        )
        panel = window._focuser_panel
        panel._connect_button.setChecked(True)
        panel._out_button.click()
        _wait_for_jog(panel)
        assert focuser.get_position() == 1

    def test_status_label_shows_position_after_connecting(self, qapp: object) -> None:
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], focuser=FakeFocuser()
        )
        panel = window._focuser_panel
        panel._connect_button.setChecked(True)
        assert "0" in panel._status_label.text()

    def test_disconnecting_disables_move_buttons_again(self, qapp: object) -> None:
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], focuser=FakeFocuser()
        )
        panel = window._focuser_panel
        panel._connect_button.setChecked(True)
        panel._connect_button.setChecked(False)
        assert not panel._in_button.isEnabled()

    def test_a_focuser_with_no_hardware_detected_keeps_buttons_disabled(
        self, qapp: object
    ) -> None:
        window = MainWindow(
            _donut_camera((0.0, 0.0)),
            device_lister=lambda: [],
            focuser=FakeFocuser(available=False),
        )
        panel = window._focuser_panel
        panel._connect_button.setChecked(True)
        assert not panel._in_button.isEnabled()
        assert "no focuser hardware" in panel._status_label.text().lower()

    def test_diagnostic_context_includes_focuser_state(self, qapp: object) -> None:
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], focuser=FakeFocuser()
        )
        window._focuser_panel._connect_button.setChecked(True)
        context = window._diagnostic_context()
        assert context["focuser"]["available"] is True

    def test_closing_the_window_disconnects_the_focuser(self, qapp: object) -> None:
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], focuser=FakeFocuser()
        )
        window._focuser_panel._connect_button.setChecked(True)
        window.close()
        assert not window._focuser_panel._connected

    def test_diagnostic_context_includes_both_filter_wheels_per_train(
        self, qapp: object
    ) -> None:
        # Issue #34: unlike the focuser, filter wheels are genuinely
        # per optical train -- Main and Guide each get their own state.
        window = MainWindow(
            _donut_camera((0.0, 0.0)),
            device_lister=lambda: [],
            main_filter_wheel=FakeFilterWheel(slot=3, filter_name="OIII"),
            guide_filter_wheel=FakeFilterWheel(slot=1, filter_name="Luminance"),
        )
        window._filter_wheel_panels[0]._connect_button.setChecked(True)
        window._filter_wheel_panels[1]._connect_button.setChecked(True)
        context = window._diagnostic_context()
        assert context["main_filter_wheel"]["current_slot"] == 3
        assert context["guide_filter_wheel"]["current_slot"] == 1

    def test_default_construction_has_no_filter_wheel_configured(self, qapp: object) -> None:
        # Existing MainWindow(...) call sites (no filter wheel params
        # given) must keep working unchanged -- both default to a
        # working no-op, same as focuser/mount's own injectable-default
        # pattern.
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        context = window._diagnostic_context()
        assert context["main_filter_wheel"]["available"] is False
        assert context["guide_filter_wheel"]["available"] is False

    def test_closing_the_window_disconnects_both_filter_wheels(self, qapp: object) -> None:
        window = MainWindow(
            _donut_camera((0.0, 0.0)),
            device_lister=lambda: [],
            main_filter_wheel=FakeFilterWheel(),
            guide_filter_wheel=FakeFilterWheel(),
        )
        window._filter_wheel_panels[0]._connect_button.setChecked(True)
        window._filter_wheel_panels[1]._connect_button.setChecked(True)
        window.close()
        assert not window._filter_wheel_panels[0]._connected
        assert not window._filter_wheel_panels[1]._connected


class TestFocuserOneMoveAtATime:
    """Regression for incident 87349fd3: two relative moves issued to the
    real OnStep driver while the first is still in flight were found, on
    real hardware, to silently corrupt the result (only one of two 50-step
    moves actually landed, no error at all) -- see FocuserPanel's "One
    move at a time" docstring section."""

    def test_move_buttons_disable_immediately_on_click(self, qapp: object) -> None:
        focuser = _ScriptedMovingFocuser()
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], focuser=focuser
        )
        panel = window._focuser_panel
        panel._connect_button.setChecked(True)
        panel._out_button.click()
        _wait_for_jog(panel)
        assert not panel._in_button.isEnabled()
        assert not panel._out_button.isEnabled()

    def test_a_click_while_a_move_is_in_flight_is_ignored(self, qapp: object) -> None:
        focuser = _ScriptedMovingFocuser(busy_polls=5)
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], focuser=focuser
        )
        panel = window._focuser_panel
        panel._connect_button.setChecked(True)
        panel._out_button.click()
        _wait_for_jog(panel)
        assert focuser.get_position() == 1
        panel._out_button.click()  # disabled -- Qt refuses to fire clicked()
        assert focuser.get_position() == 1

    def test_buttons_reenable_after_a_genuine_busy_then_ok_transition(
        self, qapp: object
    ) -> None:
        focuser = _ScriptedMovingFocuser(busy_polls=2)
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], focuser=focuser
        )
        panel = window._focuser_panel
        panel._connect_button.setChecked(True)
        panel._out_button.click()
        _wait_for_jog(panel)
        assert not panel._out_button.isEnabled()

        # Genuinely busy for a couple of poll cycles first (the whole
        # point of this fixture) — not just re-enabled on the very next
        # poll regardless.
        panel._poll_status()
        assert not panel._out_button.isEnabled()
        focuser.tick()
        panel._poll_status()
        assert not panel._out_button.isEnabled()

        focuser.tick()  # settles: busy_polls exhausted
        panel._poll_status()
        assert panel._out_button.isEnabled()

    def test_a_stuck_busy_signal_is_released_by_the_confirmation_timeout(
        self, qapp: object
    ) -> None:
        """A focuser whose is_moving() never reports True at all (moves
        settle faster than this panel could ever observe) must not leave
        the buttons stuck disabled forever — see
        _MOVE_CONFIRMATION_TIMEOUT_S's docstring."""
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], focuser=FakeFocuser()
        )
        panel = window._focuser_panel
        panel._connect_button.setChecked(True)
        panel._out_button.click()
        _wait_for_jog(panel)
        assert not panel._out_button.isEnabled()

        panel._move_issued_at = time.monotonic() - 999.0  # simulate elapsed time
        panel._poll_status()
        assert panel._out_button.isEnabled()


class _StuckMovingFocuser(FakeFocuser):
    """is_moving() reports False until the first move() (so a click can
    actually issue one at all, matching FocuserPanel's own is_moving()
    gate on the buttons), then True forever afterward, never settling on
    its own -- simulates real incident a4ffe048 (the driver never
    confirmed a Busy->Ok transition; position never updated either).
    Unlike _ScriptedMovingFocuser, nothing here ever resolves by itself
    -- these tests exist specifically to prove only Stop can recover."""

    def __init__(self) -> None:
        super().__init__()
        self.stop_log: list[None] = []
        self._move_issued = False

    def move(self, steps: int) -> None:
        super().move(steps)
        self._move_issued = True

    def is_moving(self) -> bool:
        return self._move_issued

    def status(self) -> FocuserStatus:
        base = super().status()
        return FocuserStatus(
            available=base.available,
            position=base.position,
            max_position=base.max_position,
            moving=self._move_issued,
        )

    def stop(self) -> None:
        self.stop_log.append(None)


class TestFocuserStop:
    """Regression for incident a4ffe048: "Focuser states moving, but
    position constant and no way to stop" -- In/Out could get gated
    disabled forever (real-hardware Busy that never confirms Ok, or this
    panel's own _move_in_flight tracking) with no escape hatch at all.
    FocuserPort.stop() already existed and sends the real hardware abort
    (FOCUS_ABORT_MOTION) -- it just wasn't wired to a button."""

    def test_stop_button_disabled_before_connecting(self, qapp: object) -> None:
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], focuser=FakeFocuser()
        )
        assert not window._focuser_panel._stop_button.isEnabled()

    def test_stop_button_enabled_even_while_permanently_stuck_moving(
        self, qapp: object
    ) -> None:
        focuser = _StuckMovingFocuser()
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], focuser=focuser
        )
        panel = window._focuser_panel
        panel._connect_button.setChecked(True)
        panel._out_button.click()
        _wait_for_jog(panel)

        assert not panel._in_button.isEnabled()
        assert not panel._out_button.isEnabled()
        assert panel._stop_button.isEnabled()

    def test_stop_button_sends_the_real_hardware_abort(self, qapp: object) -> None:
        focuser = _StuckMovingFocuser()
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], focuser=focuser
        )
        panel = window._focuser_panel
        panel._connect_button.setChecked(True)
        panel._out_button.click()
        _wait_for_jog(panel)

        panel._stop_button.click()

        assert focuser.stop_log == [None]

    def test_stop_clears_this_panels_own_in_flight_tracking(self, qapp: object) -> None:
        focuser = _StuckMovingFocuser()
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], focuser=focuser
        )
        panel = window._focuser_panel
        panel._connect_button.setChecked(True)
        panel._out_button.click()
        _wait_for_jog(panel)
        assert panel._move_in_flight is True

        panel._stop_button.click()

        assert panel._move_in_flight is False
        # In/Out stay disabled regardless -- the driver's own is_moving()
        # is still (permanently, for this double) reporting True, a real
        # hardware/firmware question Stop's own click can't paper over.
        assert not panel._in_button.isEnabled()

    def test_stop_on_a_disconnected_panel_is_a_safe_no_op(self, qapp: object) -> None:
        focuser = _StuckMovingFocuser()
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], focuser=focuser
        )
        window._focuser_panel._on_stop()
        assert focuser.stop_log == []


class TestQuittingStopsHardware:
    """Real report: "stop focuser and camera when quitting the APP. As
    well, stop the tracking on exit." closeEvent already called each
    panel's own stop(), but those only stopped polling/disconnected the
    INDI client socket -- none of them actually told the real hardware to
    stop moving first. See each panel's own stop()'s updated docstring.

    Constructs each panel directly (not via MainWindow) -- the changed
    logic lives entirely inside FocuserPanel.stop()/CameraPanel.stop()/
    MountParkPanel.stop() themselves, none of it depends on MainWindow's
    own cross-panel signal wiring, and a standalone panel is a much
    smaller Qt object graph. A version of this coverage built on a real
    MainWindow (even just one panel's worth) was found by bisection to
    measurably raise the odds of an existing, pre-existing-but-marginal
    Qt-teardown race (see conftest.py's `_flush_qt_events_after_each_test`
    docstring) actually reproducing under coverage instrumentation --
    every MainWindow-based variant tried still carried non-trivial risk,
    gone entirely once these were rewritten to skip MainWindow."""

    def test_stopping_the_focuser_panel_aborts_in_flight_motion(self, qapp: object) -> None:
        focuser = _StuckMovingFocuser()
        panel = FocuserPanel(focuser)
        panel._connect_button.setChecked(True)
        panel._out_button.click()
        _wait_for_jog(panel)
        assert focuser.stop_log == []

        panel.stop()

        assert focuser.stop_log == [None]

    def test_stopping_the_camera_panel_disconnects_the_camera(self, qapp: object) -> None:
        camera = _donut_camera((0.0, 0.0))
        disconnects: list[None] = []
        camera.disconnect = lambda: disconnects.append(None)  # type: ignore[method-assign]
        panel = CameraPanel(camera, title="Main", device_lister=lambda: [])

        panel.stop()

        assert disconnects == [None]

    def test_stopping_the_mount_panel_stops_tracking_without_parking(self, qapp: object) -> None:
        mount_park = FakeMountPark(start_parked=False)
        mount_park._tracking = True  # noqa: SLF001 -- simulate tracking left on
        panel = MountParkPanel(mount_park)
        panel._connect_button.setChecked(True)

        panel.stop()

        assert mount_park.stop_tracking_count == 1  # tracking stopped...
        assert mount_park.status().tracking is False
        assert mount_park.park_count == 0  # ...but deliberately not parked
        # "safe no-op when never connected" is covered at the MountParkPort
        # level instead (tests/contracts/test_mount_park_contract.py's
        # test_stop_tracking_is_safe_to_call_before_connect) -- no need for
        # a second panel here just to re-prove the same thing.


class TestFocuserPausesMainCamera:
    """The focuser sits on the main optical train only — MainWindow wires
    FocuserPanel.move_in_flight_changed to _left_panel.set_updates_paused
    (see both modules' docstrings) so live analysis/display never runs on
    a frame captured mid-jog. _right_panel (Guide) has no focuser and must
    be unaffected."""

    def test_a_jog_pauses_the_main_panel_but_not_the_guide_panel(self, qapp: object) -> None:
        focuser = _ScriptedMovingFocuser(busy_polls=5)
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], focuser=focuser
        )
        window._focuser_panel._connect_button.setChecked(True)
        assert not window._left_panel._updates_paused
        window._focuser_panel._out_button.click()
        _wait_for_jog(window._focuser_panel)
        assert window._left_panel._updates_paused
        assert not window._right_panel._updates_paused

    def test_resumes_once_the_move_settles(self, qapp: object) -> None:
        focuser = _ScriptedMovingFocuser(busy_polls=2)
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], focuser=focuser
        )
        window._focuser_panel._connect_button.setChecked(True)
        window._focuser_panel._out_button.click()
        _wait_for_jog(window._focuser_panel)
        assert window._left_panel._updates_paused

        focuser.tick()
        window._focuser_panel._poll_status()
        assert window._left_panel._updates_paused  # still busy_polls=2 -> 1 remaining

        focuser.tick()  # settles
        window._focuser_panel._poll_status()
        assert not window._left_panel._updates_paused

    def test_pausing_stops_the_main_panels_poll_timer_while_streaming(self, qapp: object) -> None:
        focuser = _ScriptedMovingFocuser(busy_polls=5)
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], focuser=focuser
        )
        window._focuser_panel._connect_button.setChecked(True)
        window._left_panel._start_button.setChecked(True)
        try:
            window._focuser_panel._out_button.click()
            _wait_for_jog(window._focuser_panel)
            assert not window._left_panel._timer.isActive()
            assert "focuser moving" in window._left_panel._recommendation_label.text().lower()
        finally:
            window._left_panel._start_button.setChecked(False)


class TestCameraPanelSetUpdatesPaused:
    """CameraPanel.set_updates_paused() directly — the guard behavior
    TestFocuserPausesMainCamera doesn't need a real focuser to exercise."""

    def test_pausing_while_not_streaming_leaves_the_timer_stopped(self, qapp: object) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        panel = window._left_panel
        panel.set_updates_paused(True)
        assert panel._updates_paused
        assert not panel._timer.isActive()

    def test_resuming_does_not_start_the_timer_when_not_streaming(self, qapp: object) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        panel = window._left_panel
        panel.set_updates_paused(True)
        panel.set_updates_paused(False)
        assert not panel._updates_paused
        assert not panel._timer.isActive()

    def test_starting_the_stream_while_paused_does_not_start_the_timer(self, qapp: object) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        panel = window._left_panel
        panel.set_updates_paused(True)
        panel._start_button.setChecked(True)
        try:
            assert not panel._timer.isActive()
        finally:
            panel._start_button.setChecked(False)

    def test_resuming_while_streaming_restarts_the_timer(self, qapp: object) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        panel = window._left_panel
        panel._start_button.setChecked(True)
        try:
            panel.set_updates_paused(True)
            assert not panel._timer.isActive()
            panel.set_updates_paused(False)
            assert panel._timer.isActive()
        finally:
            panel._start_button.setChecked(False)

    def test_pausing_twice_is_a_no_op(self, qapp: object) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        panel = window._left_panel
        panel._start_button.setChecked(True)
        try:
            panel.set_updates_paused(True)
            panel._recommendation_label.setText("sentinel")
            panel.set_updates_paused(True)  # no-op -- must not touch the label again
            assert panel._recommendation_label.text() == "sentinel"
        finally:
            panel._start_button.setChecked(False)

    def test_diagnostic_context_reports_paused_state(self, qapp: object) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        window._left_panel.set_updates_paused(True)
        assert window._diagnostic_context()["left"]["updates_paused"] is True


class TestCameraPanelSetAutoExposurePaused:
    """CameraPanel.set_auto_exposure_paused() -- deliberately distinct from
    set_updates_paused (see both docstrings, and real incident ca728d27):
    frame capture/analysis must keep running, only the auto-exposure
    adjustment itself is suppressed."""

    def test_paused_frame_capture_still_runs_but_auto_exposure_does_not(
        self, qapp: object
    ) -> None:
        # Mirrors TestAutoExposure's own dim-donut case (same fixture,
        # same reasoning: the demo donut's peak is well below the target
        # band, so exposure would rise if auto-exposure ran at all).
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        panel = window._left_panel
        panel._exposure_spin.setValue(10.0)
        initial_exposure = panel._exposure_spin.value()
        panel._auto_exposure_checkbox.setChecked(True)
        panel._start_button.setChecked(True)
        try:
            panel.set_auto_exposure_paused(True)
            panel._poll_frame()  # frame capture keeps running while paused
            time.sleep(0.05)
            panel._poll_frame()
            assert len(panel._recent_frames) > 0
            assert panel._exposure_spin.value() == initial_exposure  # auto-exposure did not fire
        finally:
            panel._start_button.setChecked(False)

    def test_resuming_lets_auto_exposure_run_again(self, qapp: object) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        panel = window._left_panel
        panel._auto_exposure_checkbox.setChecked(True)
        panel.set_auto_exposure_paused(True)
        panel.set_auto_exposure_paused(False)
        assert panel._auto_exposure_paused is False

    def test_diagnostic_context_reports_auto_exposure_paused_state(self, qapp: object) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        window._left_panel.set_auto_exposure_paused(True)
        assert window._diagnostic_context()["left"]["auto_exposure_paused"] is True

    def test_current_exposure_gain_reports_the_live_spinbox_values(self, qapp: object) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        panel = window._left_panel
        panel._exposure_spin.setValue(12.5)
        panel._gain_spin.setValue(250)
        assert panel.current_exposure_gain() == (12.5, 250)


class _ScriptedTransitioningMountPark(FakeMountPark):
    """FakeMountPark's park()/unpark() settle instantly, which can't
    exercise a genuine Busy->Ok transition. This reports the *opposite*
    of the requested parked state for `busy_polls` simulated poll cycles
    after each park()/unpark() call before settling — mirroring
    _ScriptedMovingFocuser's role for the focuser panel. `tick()` once
    per simulated poll cycle, decoupled from however many times
    MountParkPanel itself happens to read status() within one real
    _poll_status() call."""

    def __init__(self, *, busy_polls: int = 2, start_parked: bool = True) -> None:
        super().__init__(start_parked=start_parked)
        self._busy_polls = busy_polls
        self._remaining_busy = 0
        self._pending_parked: bool | None = None

    def park(self) -> None:
        self._pending_parked = True
        self._remaining_busy = self._busy_polls

    def unpark(self) -> None:
        self._pending_parked = False
        self._remaining_busy = self._busy_polls
        self._tracking = False

    def status(self) -> MountParkStatus:
        base = super().status()
        if self._remaining_busy > 0 and self._pending_parked is not None:
            return MountParkStatus(
                available=base.available, parked=not self._pending_parked, tracking=base.tracking
            )
        return base

    def tick(self) -> None:
        if self._remaining_busy > 0:
            self._remaining_busy -= 1
            if self._remaining_busy == 0 and self._pending_parked is not None:
                self._parked = self._pending_parked
                self._pending_parked = None


class TestMountParkPanel:
    """Park/unpark-only control for the OnStep mount — see
    MountParkPanel's docstring. FakeMountPark stands in for a real
    IndiMountParkAdapter here; the INDI wire protocol itself is covered
    by tests/core/mount and tests/contracts instead."""

    def test_starts_disconnected_with_action_buttons_disabled(self, qapp: object) -> None:
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], mount=FakeMountPark()
        )
        panel = window._mount_panel
        assert not panel._park_button.isEnabled()
        assert not panel._unpark_button.isEnabled()

    def test_connecting_while_parked_enables_only_unpark(self, qapp: object) -> None:
        window = MainWindow(
            _donut_camera((0.0, 0.0)),
            device_lister=lambda: [],
            mount=FakeMountPark(start_parked=True),
        )
        panel = window._mount_panel
        panel._connect_button.setChecked(True)
        assert not panel._park_button.isEnabled()
        assert panel._unpark_button.isEnabled()
        window.close()  # stop the panel's poll timer — see conftest.py's Qt-flush fixture

    def test_connecting_while_unparked_enables_only_park(self, qapp: object) -> None:
        window = MainWindow(
            _donut_camera((0.0, 0.0)),
            device_lister=lambda: [],
            mount=FakeMountPark(start_parked=False),
        )
        panel = window._mount_panel
        panel._connect_button.setChecked(True)
        assert panel._park_button.isEnabled()
        assert not panel._unpark_button.isEnabled()
        window.close()

    def test_connect_failure_keeps_buttons_disabled_and_shows_the_error(
        self, qapp: object
    ) -> None:
        window = MainWindow(
            _donut_camera((0.0, 0.0)),
            device_lister=lambda: [],
            mount=FakeMountPark(fail_connect=True),
        )
        panel = window._mount_panel
        panel._connect_button.setChecked(True)
        assert not panel._park_button.isEnabled()
        assert not panel._unpark_button.isEnabled()
        assert "failed" in panel._status_label.text().lower()

    def test_unpark_clears_parked_state_and_deactivates_tracking(self, qapp: object) -> None:
        mount = FakeMountPark(start_parked=True)
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [], mount=mount)
        panel = window._mount_panel
        panel._connect_button.setChecked(True)
        mount._tracking = True  # simulate a prior session left tracking on  # noqa: SLF001
        panel._unpark_button.click()
        assert mount.status().parked is False
        assert mount.status().tracking is False
        window.close()

    def test_park_sets_parked_state(self, qapp: object) -> None:
        mount = FakeMountPark(start_parked=False)
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [], mount=mount)
        panel = window._mount_panel
        panel._connect_button.setChecked(True)
        panel._park_button.click()
        assert mount.status().parked is True
        window.close()

    def test_a_mount_with_no_interface_detected_keeps_buttons_disabled(
        self, qapp: object
    ) -> None:
        window = MainWindow(
            _donut_camera((0.0, 0.0)),
            device_lister=lambda: [],
            mount=FakeMountPark(available=False),
        )
        panel = window._mount_panel
        panel._connect_button.setChecked(True)
        assert not panel._park_button.isEnabled()
        assert not panel._unpark_button.isEnabled()
        assert "no mount interface" in panel._status_label.text().lower()
        window.close()

    def test_diagnostic_context_includes_mount_state(self, qapp: object) -> None:
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], mount=FakeMountPark()
        )
        window._mount_panel._connect_button.setChecked(True)
        context = window._diagnostic_context()
        assert context["mount"]["available"] is True
        window.close()

    def test_closing_the_window_disconnects_the_mount(self, qapp: object) -> None:
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], mount=FakeMountPark()
        )
        window._mount_panel._connect_button.setChecked(True)
        window.close()
        assert not window._mount_panel._connected


class TestMountParkOneActionAtATime:
    """Same class of protection as TestFocuserOneMoveAtATime, for the
    same reason: park/unpark is a slow, real hardware transition, so a
    second click must not be able to race the first."""

    def test_action_buttons_disable_immediately_on_click(self, qapp: object) -> None:
        mount = _ScriptedTransitioningMountPark(start_parked=True)
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [], mount=mount)
        panel = window._mount_panel
        panel._connect_button.setChecked(True)
        panel._unpark_button.click()
        assert not panel._park_button.isEnabled()
        assert not panel._unpark_button.isEnabled()
        window.close()

    def test_a_click_while_an_action_is_in_flight_is_ignored(self, qapp: object) -> None:
        mount = _ScriptedTransitioningMountPark(start_parked=True, busy_polls=5)
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [], mount=mount)
        panel = window._mount_panel
        panel._connect_button.setChecked(True)
        panel._unpark_button.click()
        panel._park_button.click()  # disabled -- Qt refuses to fire clicked()
        mount.tick()
        mount.tick()
        mount.tick()
        mount.tick()
        mount.tick()
        panel._poll_status()
        assert mount.status().parked is False  # the ignored park() never took effect
        window.close()

    def test_buttons_reenable_after_a_genuine_busy_then_ok_transition(
        self, qapp: object
    ) -> None:
        mount = _ScriptedTransitioningMountPark(start_parked=True, busy_polls=2)
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [], mount=mount)
        panel = window._mount_panel
        panel._connect_button.setChecked(True)
        panel._unpark_button.click()
        assert not panel._unpark_button.isEnabled()

        panel._poll_status()
        assert not panel._park_button.isEnabled()
        mount.tick()
        panel._poll_status()
        assert not panel._park_button.isEnabled()

        mount.tick()  # settles: busy_polls exhausted
        panel._poll_status()
        assert panel._park_button.isEnabled()
        assert not panel._unpark_button.isEnabled()
        window.close()

    def test_a_stuck_busy_signal_is_released_by_the_confirmation_timeout(
        self, qapp: object
    ) -> None:
        window = MainWindow(
            _donut_camera((0.0, 0.0)),
            device_lister=lambda: [],
            mount=FakeMountPark(start_parked=True),
        )
        panel = window._mount_panel
        panel._connect_button.setChecked(True)
        panel._unpark_button.click()

        panel._action_issued_at = time.monotonic() - 999.0  # simulate elapsed time
        panel._poll_status()
        assert panel._park_button.isEnabled()
        window.close()


class _SlowMountPark(FakeMountPark):
    """FakeMountPark whose unpark() takes a moment to settle -- a plain
    FakeMountPark/_EqMsMount pair settle instantly, so
    MountTestMoveRunner's background thread can finish before a test's
    own next line runs; this keeps it observably busy for a beat."""

    def unpark(self) -> None:
        time.sleep(0.3)
        super().unpark()


#: S6.7 / S3b(c): a camera delivers a frame per this much fake time (test doubles that return a
#: frame instantly would otherwise never move fake time inside a stability window).
_FAKE_FRAME_INTERVAL_S = 0.05


class _FakeTimeMountTestMovePanel(MountTestMovePanel):
    """MainWindow's Mount Align panel on fake time: the panel's capture timing and its runner
    share one FakeClock (S6.7 made both injectable), and every frame wait takes
    `_FAKE_FRAME_INTERVAL_S` of that time, like a camera delivering frames."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        clock = FakeClock()
        kwargs.setdefault("clock", clock)
        kwargs.setdefault("runner", MountTestMoveRunner(clock=clock))
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.fake_clock = clock

    def _capture_blocking(
        self,
        request: _CaptureRequest,
        cancelled: Callable[[], bool] | None = None,
        *,
        fresh_wait_s: float = 0.0,
        cancel: threading.Event | None = None,
    ) -> _CaptureResult:
        waiters = (self._wait_for_left_frame, self._wait_for_right_frame)

        def ticking(waiter: StableFrameWaiter) -> StableFrameWaiter:
            def wait(reference: float, timeout_s: float) -> FrameAcquisitionResult:
                self.fake_clock.sleep(_FAKE_FRAME_INTERVAL_S)
                return waiter(reference, timeout_s)

            return wait

        self._wait_for_left_frame, self._wait_for_right_frame = (ticking(w) for w in waiters)
        try:
            return super()._capture_blocking(request, cancelled, fresh_wait_s=fresh_wait_s)
        finally:
            self._wait_for_left_frame, self._wait_for_right_frame = waiters


class TestMountTestMovePanel:
    """Mount-alignment tool — see MountTestMovePanel's docstring.
    _EqMsMount stands in for a real IndiMountPulseAdapter here; the
    INDI wire protocol itself is covered by tests/core/mount and
    tests/contracts instead. `compose_screen_move` itself (no longer
    called by this panel -- see its own docstring for why the direction
    pad is RA+/RA-/Dec+/Dec- now, not composed screen-relative moves) is
    covered by tests/core/mount/test_axis_calibration.py;
    MountTestMoveRunner's own sequencing is covered by
    test_mount_test_move_runner.py. These tests are about the panel's own
    wiring (connect lifecycle, calibration driving the runner in
    sequence, per-camera nudge gating, result rendering) -- deliberately
    using static single-frame cameras (like every other class in this
    file), so every calibrated AxisResponse is (dx=0, dy=0): fine for
    star mode (a real response either way, see response_from_positions),
    but a zero magnitude a direct single-axis nudge can't solve a
    duration from (see `_on_nudge_clicked`'s own zero-rate guard) -- the
    "click a nudge and see it submit the right pulse" test below injects
    its own non-degenerate, nonzero-rate CalibrationMatrix directly
    rather than fighting a real streaming camera's own timing to script
    two different frames at two
    different moments (see ReplayCamera/StreamController: frames arrive on
    a background thread, not one-per-_poll_frame()-call).

    S6.7 / S3b(c): MainWindow's panel runs on fake time here (`_FakeTimeMountTestMovePanel`):
    runner settles/retries, the stability window's waits and the capture deadlines no longer
    cost real seconds."""

    @pytest.fixture(autouse=True)
    def _mount_align_on_fake_time(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import collimation_tool.ui.main_window as main_window_module

        monkeypatch.setattr(main_window_module, "MountTestMovePanel", _FakeTimeMountTestMovePanel)

    def _window(self, *, mount_park: FakeMountPark, pulse_mount: _EqMsMount) -> MainWindow:
        return MainWindow(
            _star_camera(50.0, 50.0),
            guide_camera=_star_camera(20.0, 30.0),
            device_lister=lambda: [],
            mount=mount_park,
            pulse_mount=pulse_mount,
        )

    def _make_scene_move(self, panel: MountTestMovePanel, *, px_per_ms: float = 0.03) -> None:
        """Issue #43: a commanded move that produces NO image displacement is now an explicit
        NO_MOTION_DETECTED outcome (never accepted as calibration evidence), so calibration-flow
        tests that are about OTHER mechanics (settle values, diagnostics, abort/return) need a
        scene that really moves with the mount: every camera shows the same textured content
        rolled by the cumulative signed pulse durations (AXIS1 -> x, AXIS2 -> y)."""
        mount = panel._mount
        content = {
            "left": np.random.default_rng(11).normal(500.0, 80.0, size=(120, 160)),
            "right": np.random.default_rng(12).normal(500.0, 80.0, size=(90, 120)),
        }

        def frame(key: str) -> np.ndarray:
            dx = dy = 0.0
            for axis, direction, ms in mount.equivalent_ms_log:  # type: ignore[attr-defined]
                signed = ms * px_per_ms * (1 if direction is AxisDirection.POSITIVE else -1)
                if axis is MountAxis.AXIS1:
                    dx += signed
                else:
                    dy += signed
            return np.roll(np.roll(content[key], round(dy), axis=0), round(dx), axis=1)

        panel._get_left_frame = lambda: frame("left")
        panel._get_right_frame = lambda: frame("right")
        panel._wait_for_left_frame = lambda _r, _t: _ok_result(frame("left"))
        panel._wait_for_right_frame = lambda _r, _t: _ok_result(frame("right"))

    def _connect_and_stream_cameras(self, window: MainWindow) -> None:
        # ReplayCamera defaults to a 2000ms exposure -- harmless for tests
        # that only ever peek the latest cached frame, but
        # wait_for_frame_after() is now exposure-start-aware (real report,
        # diagnostic c7dc2c3d: "still using frames during movement"), so
        # any test that exercises it through this real (not monkeypatched)
        # path would otherwise need several real seconds per wait, racing
        # MountTestMovePanel's own _FRESH_FRAME_TIMEOUT_S. Set before
        # starting the stream -- StreamController reads the exposure once,
        # at start.
        window._left_panel._exposure_spin.setValue(20.0)
        window._right_panel._exposure_spin.setValue(20.0)
        window._left_panel._start_button.setChecked(True)
        window._right_panel._start_button.setChecked(True)
        window._left_panel._poll_frame()
        window._right_panel._poll_frame()

    def _run_calibration_to_completion(self, panel: object, *, timeout_s: float = 15.0) -> None:
        """Click Run Calibration and drive the panel's poll loop until the
        whole 8-step sequence (issue #31 Phase C's own backlash-revealing
        design -- see `_CALIBRATION_STEPS`'s own docstring) finishes (or
        the timeout fires) -- mirrors the existing "while runner.is_busy:
        sleep; poll()" pattern used throughout this file for a single
        pulse, just repeated across the sequence's several pulses.

        `timeout_s` default raised from 5.0: MountAlignmentSettings'
        default settle_ms (1000ms, real -- see that module's own
        docstring) is a genuine per-step delay in MountTestMoveRunner
        itself, not something a fake mount/park speeds up -- 8 real
        calibration steps alone already cost ~8s before any other
        overhead (frame capture, a slow mount_park fake, etc.) --
        callers driving a full real-camera run should pass a longer
        explicit `timeout_s` (60s is the established convention in this
        file)."""
        panel._run_calibration_button.click()  # type: ignore[attr-defined]
        deadline = time.monotonic() + timeout_s
        while panel._calibration_queue or panel._pending is not None:  # type: ignore[attr-defined]
            while panel._runner.is_busy:  # type: ignore[attr-defined]
                assert time.monotonic() < deadline, "calibration never completed"
                time.sleep(0.01)
            panel._poll()  # type: ignore[attr-defined]

    def test_after_capture_waits_again_after_the_stream_first_catches_up(
        self, qapp: object
    ) -> None:
        """Real report: "still 2-3 frames are shown showing movement"
        after a pulse -- a single frame delivered past the pulse-
        completion reference wasn't strong enough evidence the mount had
        actually finished settling. User's own recipe: confirm the
        stream caught up, grant frame_settle_ms again, *then* take the
        frame actually used -- from that later point, not the first
        barely-fresh one. Standalone panel -- see the Quit-cleanup
        fix's own lesson on why, for a scenario that doesn't need
        CameraPanel/MainWindow at all."""
        pulse_mount = _EqMsMount()
        calls: list[float] = []

        def wait_and_record(reference: float, _timeout: float) -> FrameAcquisitionResult:
            calls.append(reference)
            return _ok_result(_NON_FLAT_FRAME)

        settings = MountAlignmentSettings(frame_settle_ms=50)  # keep the test fast
        panel = MountTestMovePanel(
            pulse_mount,
            mount_park=FakeMountPark(start_parked=True),
            get_left_frame=lambda: np.zeros((10, 10), dtype=np.float32),
            get_right_frame=lambda: np.zeros((10, 10), dtype=np.float32),
            settings=settings,
            wait_for_left_frame=wait_and_record,
            wait_for_right_frame=lambda _reference, _timeout: _ok_result(_NON_FLAT_FRAME),
        )

        reference = time.monotonic()
        result = panel._capture_both("terrestrial", after_monotonic=reference)

        assert result is not None
        # Issue #30: `verify_stability=True` (the default) draws a whole
        # `stability_sample_count`-frame window (3, unchanged by this
        # test's own settings) before trusting a capture -- identical
        # content every draw stabilizes immediately once the window
        # fills, so exactly 3 calls, not the old two-stage mechanism's
        # fixed 2.
        assert len(calls) == 3
        # The *first* call's own reference is frame_settle_ms later than
        # the original pulse-completion reference -- confirms the settle
        # buffer is folded into the very first sample's own reference,
        # before the stability window even starts drawing (not, as under
        # the old two-stage mechanism, an actual elapsed delay between a
        # first and second wait).
        assert calls[0] - reference == pytest.approx(settings.frame_settle_ms / 1000.0)
        panel.stop()

    def test_after_capture_never_grants_the_second_wait_if_the_first_never_catches_up(
        self, qapp: object
    ) -> None:
        pulse_mount = _EqMsMount()
        call_count = 0

        def never_catches_up(_reference: float, _timeout: float) -> FrameAcquisitionResult:
            nonlocal call_count
            call_count += 1
            return FrameAcquisitionResult(FrameAcquisitionStatus.TIMEOUT)

        panel = MountTestMovePanel(
            pulse_mount,
            mount_park=FakeMountPark(start_parked=True),
            get_left_frame=lambda: np.zeros((10, 10), dtype=np.float32),
            get_right_frame=lambda: np.zeros((10, 10), dtype=np.float32),
            wait_for_left_frame=never_catches_up,
            # Real, non-flat content (see _NON_FLAT_FRAME's own docstring)
            # so the right camera's own stability window resolves
            # immediately instead of spinning for the full
            # stability_timeout_s default -- this test only cares about
            # the left camera's own call_count either way.
            wait_for_right_frame=lambda _reference, _timeout: _ok_result(_NON_FLAT_FRAME),
        )

        result = panel._capture_both("terrestrial", after_monotonic=time.monotonic())

        assert result is None
        # Issue #30: acquire_verified_frame() returns CAPTURE_INVALID the
        # instant the underlying (issue #27) exposure-timing wait itself
        # fails -- never attempts a second sample draw toward the
        # stability window at all.
        assert call_count == 1
        panel.stop()

    def test_capture_both_uses_a_longer_timeout_for_a_long_real_exposure(
        self, qapp: object
    ) -> None:
        """Real report, diagnostic 9ca6daa3: "Fails again, even guide has
        a picture" -- git_commit c4847ab, i.e. the very next real run
        after wait_for_frame_after() became exposure-start-aware. Both
        cameras were really exposing at 2000ms, comparable to the fixed
        `_FRESH_FRAME_TIMEOUT_S=2.0`. That check's own worst case (a
        frame already mid-exposure when the reference is set must be
        skipped entirely) can need up to *two* full exposures before a
        valid frame arrives -- confirmed directly from the bundle: only
        `axis1_before_left`/`_right` were ever saved, no `_after_` pair
        at all, i.e. the "after" wait timed out outright even though
        the camera was streaming fine (visually confirmed by the user).
        A fixed 2.0s timeout has no margin left once a real exposure
        approaches or exceeds it -- `_capture_both` must scale its
        timeout with the camera's own actual exposure, not use a bare
        constant regardless of it."""
        timeouts: list[float] = []

        def record_timeout(_reference: float, timeout: float) -> FrameAcquisitionResult:
            timeouts.append(timeout)
            return _ok_result(_NON_FLAT_FRAME)

        panel = MountTestMovePanel(
            _EqMsMount(),
            mount_park=FakeMountPark(start_parked=True),
            get_left_frame=lambda: np.zeros((10, 10), dtype=np.float32),
            get_right_frame=lambda: np.zeros((10, 10), dtype=np.float32),
            wait_for_left_frame=record_timeout,
            wait_for_right_frame=record_timeout,
            get_left_exposure_gain=lambda: (2000.0, 100),
            get_right_exposure_gain=lambda: (2000.0, 100),
        )

        result = panel._capture_both("terrestrial", after_monotonic=time.monotonic())

        assert result is not None
        # Every wait call (both stages, both cameras) used a timeout that
        # can actually cover two full 2000ms exposures plus margin, not
        # the bare 2.0s default that caused this incident.
        assert timeouts and all(t >= 5.0 for t in timeouts)
        panel.stop()

    def test_capture_both_keeps_the_default_timeout_without_exposure_info(
        self, qapp: object
    ) -> None:
        """No get_left/right_exposure_gain wired (the default, e.g. any
        caller/test that doesn't need diagnostic_camera_state()) -- the
        exposure-scaling input must fall back to the original fixed
        constant unchanged, not silently stretched when exposure is
        unknown.

        Issue #30: the *displayed* per-call timeout is no longer that
        bare constant, though -- `_verified_capture_timeout_s()` is
        `max(stability_timeout_s, fresh_frame_timeout_s() *
        stability_sample_count)`, and the default `stability_timeout_s`
        (8.0s) floor already exceeds `2.0 * 3 = 6.0s`, so 8.0s wins even
        with no exposure info. What this test actually pins is that the
        *fresh_frame_timeout_s() input itself* didn't get stretched by a
        phantom exposure reading -- confirmed indirectly since 8.0s (the
        floor) is what's observed, not some larger value a stretched
        input would have produced."""
        timeouts: list[float] = []

        def record_timeout(_reference: float, timeout: float) -> FrameAcquisitionResult:
            timeouts.append(timeout)
            return _ok_result(_NON_FLAT_FRAME)

        panel = MountTestMovePanel(
            _EqMsMount(),
            mount_park=FakeMountPark(start_parked=True),
            get_left_frame=lambda: np.zeros((10, 10), dtype=np.float32),
            get_right_frame=lambda: np.zeros((10, 10), dtype=np.float32),
            wait_for_left_frame=record_timeout,
            wait_for_right_frame=record_timeout,
        )

        result = panel._capture_both("terrestrial", after_monotonic=time.monotonic())

        assert result is not None
        # 3 samples per camera (the default stability_sample_count) x 2
        # cameras, not the old two-stage mechanism's fixed 2 per camera.
        assert len(timeouts) == 6
        # The very first call's own budget is the full deadline; every
        # later one can only be <= that (the remaining-budget shrinks as
        # the sliding window draws more samples), never larger.
        # The timeout is derived from a monotonic deadline, so it can come out a few
        # microseconds under the 8.0 s floor -- a 1e-6 tolerance made this flaky in CI.
        assert timeouts[0] == pytest.approx(8.0, abs=0.05)
        # The budget is anchored at the reference (the frame settle after the pulse), so a later
        # wait can run up to `settle` past the fresh-frame budget (field bundle 5fa215d7).
        settle_s = panel._settings.frame_settle_ms / 1000.0
        assert all(t <= 8.0 + settle_s + 0.05 for t in timeouts)
        panel.stop()

    def test_starts_disconnected_with_calibration_and_nudge_buttons_disabled(
        self, qapp: object
    ) -> None:
        window = self._window(mount_park=FakeMountPark(), pulse_mount=_EqMsMount())
        panel = window._test_move_panel
        assert not panel._run_calibration_button.isEnabled()
        assert all(
            not button.isEnabled()
            for pad in panel._nudge_buttons.values()
            for button in pad.values()
        )

    def test_calibration_button_enabled_once_connected_regardless_of_park_state(
        self, qapp: object
    ) -> None:
        # Unlike the old raw N/S/E/W buttons, calibration no longer needs
        # the mount already parked/unparked -- MountTestMoveRunner handles
        # unparking transparently for every pulse it issues.
        for start_parked in (True, False):
            window = self._window(
                mount_park=FakeMountPark(start_parked=start_parked), pulse_mount=_EqMsMount()
            )
            window._mount_panel._connect_button.setChecked(True)
            window._test_move_panel._connect_button.setChecked(True)
            assert window._test_move_panel._run_calibration_button.isEnabled()
            window.close()

    def test_connect_failure_keeps_calibration_button_disabled_and_shows_the_error(
        self, qapp: object
    ) -> None:
        window = self._window(
            mount_park=FakeMountPark(start_parked=True),
            pulse_mount=_EqMsMount(fail_connect=True),
        )
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel
        assert not panel._run_calibration_button.isEnabled()
        assert "failed" in panel._status_label.text().lower()
        # mount_park's own connect succeeded (only pulse_mount fails) --
        # its poll timer is running and must be stopped, see conftest.py's
        # Qt-flush fixture / the segfault class this class of leak causes.
        window.close()

    def test_run_calibration_pulses_all_four_steps_in_order_and_builds_both_matrices(
        self, qapp: object
    ) -> None:
        pulse_mount = _EqMsMount()
        mount_park = FakeMountPark(start_parked=True)
        window = self._window(mount_park=mount_park, pulse_mount=pulse_mount)
        self._connect_and_stream_cameras(window)
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel

        # A real, non-degenerate calibration needs AXIS1's and AXIS2's own
        # measured responses to actually differ -- this file's shared
        # _star_camera fixture is a single static frame (same star, same
        # position, every capture), which would make every axis response
        # exactly (0, 0) and silently exercise the *degenerate* case
        # instead (see is_degenerate() and the new
        # test_run_calibration_reports_a_degenerate_axis... below). Fake
        # real per-axis motion by returning a star at a different position
        # each capture -- same monkeypatch pattern as flaky_get_left_frame
        # a few tests below. Each entry is ((before_x, before_y),
        # (after_x, after_y)) for one measured (axis, direction), in
        # _CALIBRATION_STEPS' own order (axis2+, axis2-, axis1+, axis1-:
        # Dec first, RA is undefined at HOME until Dec has moved);
        # each direction's own FIRST and REPEAT pulse share the same
        # entry (see _stepped_star_pair's own docstring).
        panel._get_left_frame, panel._wait_for_left_frame = _stepped_star_pair(
            [
                ((50.0, 50.0), (50.0, 60.0)),
                ((50.0, 50.0), (50.0, 40.0)),
                ((50.0, 50.0), (60.0, 50.0)),
                ((50.0, 50.0), (40.0, 50.0)),
            ]
        )
        panel._get_right_frame, panel._wait_for_right_frame = _stepped_star_pair(
            [
                ((50.0, 50.0), (50.0, 60.0)),
                ((50.0, 50.0), (50.0, 40.0)),
                ((50.0, 50.0), (60.0, 50.0)),
                ((50.0, 50.0), (40.0, 50.0)),
            ]
        )

        self._run_calibration_to_completion(panel, timeout_s=60.0)

        assert pulse_mount.equivalent_ms_log == [
            (MountAxis.AXIS2, AxisDirection.POSITIVE, FALLBACK_CALIBRATION_MS),
            (MountAxis.AXIS2, AxisDirection.POSITIVE, FALLBACK_CALIBRATION_MS),
            (MountAxis.AXIS2, AxisDirection.NEGATIVE, FALLBACK_CALIBRATION_MS),
            (MountAxis.AXIS2, AxisDirection.NEGATIVE, FALLBACK_CALIBRATION_MS),
            (MountAxis.AXIS1, AxisDirection.POSITIVE, FALLBACK_CALIBRATION_MS),
            (MountAxis.AXIS1, AxisDirection.POSITIVE, FALLBACK_CALIBRATION_MS),
            (MountAxis.AXIS1, AxisDirection.NEGATIVE, FALLBACK_CALIBRATION_MS),
            (MountAxis.AXIS1, AxisDirection.NEGATIVE, FALLBACK_CALIBRATION_MS),
        ]
        assert set(panel._calibration) == {"left", "right"}
        assert all(
            button.isEnabled()
            for pad in panel._nudge_buttons.values()
            for button in pad.values()
        )
        assert "RA-axis" in panel._result_label.text()
        assert "Dec-axis" in panel._result_label.text()
        window.close()

    def test_a_later_steps_before_capture_waits_for_a_frame_after_the_previous_pulse(
        self, qapp: object
    ) -> None:
        """Real diagnostic 93ba361f-18c6-46f6-9a53-fd05be821b01: AXIS2's
        own "before" frame was a stale capture from well before this run
        even started (a completely different real-world scene), because
        it used to be grabbed via the instant/no-wait path even though
        AXIS1's own *return* pulse had physically moved the mount moments
        earlier. AXIS2's own "before" must go through the same
        freshness-wait machinery every "after" capture already does.

        Issue #30: `verify_stability=True` (now the default for every
        calibration capture) means even AXIS1's own very first "before"
        -- nothing has pulsed yet in a fresh Run Calibration click, so
        there's no prior-pulse reference to wait from -- still goes
        through the stability-verified `wait_for_frame` path (using "now"
        as its own reference), not the old bare instant `get_frame()`
        read. `get_frame()` is therefore never called at all in a
        calibration run any more; kept wired here only to confirm that."""
        pulse_mount = _EqMsMount()
        mount_park = FakeMountPark(start_parked=True)
        window = self._window(mount_park=mount_park, pulse_mount=pulse_mount)
        self._connect_and_stream_cameras(window)
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel
        assert panel._target_mode() == "terrestrial"  # #48: the global default mode

        # Real (non-flat) content -- an all-zero frame has zero variance
        # and would abort the whole sequence right at AXIS1's own
        # "before" capture (measure_translation_offset's own zero-
        # variance guard), never reaching AXIS2 at all. Only call counts
        # matter here, not the measured shift, so the same fixed array
        # every call is fine.
        content = np.random.default_rng(1).normal(loc=500.0, scale=80.0, size=(64, 64))
        get_frame_calls = 0
        wait_frame_calls = 0

        def moved() -> np.ndarray:
            # Issue #43: a commanded move must move the scene (a zero shift is an explicit
            # NO_MOTION outcome now) -- shift with the cumulative signed pulse durations.
            shift = sum(
                ms if direction is AxisDirection.POSITIVE else -ms
                for axis, direction, ms in pulse_mount.equivalent_ms_log
                if axis is MountAxis.AXIS1
            )
            return np.roll(content, round(shift * 0.03), axis=1)

        def get_frame() -> np.ndarray:
            nonlocal get_frame_calls
            get_frame_calls += 1
            return moved()

        def wait_frame(_reference: float, _timeout: float) -> FrameAcquisitionResult:
            nonlocal wait_frame_calls
            wait_frame_calls += 1
            return _ok_result(moved())

        panel._get_right_frame = get_frame
        panel._wait_for_right_frame = wait_frame

        self._run_calibration_to_completion(panel, timeout_s=60.0)

        # No instant (no-wait) captures at all any more -- all 16
        # captures (8 steps x before/after) go through the
        # stability-verified freshness-wait path, 3 samples each (the
        # default stability_sample_count) = 48.
        assert get_frame_calls == 0
        assert wait_frame_calls == 48
        window.close()

    def test_a_camera_that_is_not_streaming_is_skipped_by_calibration(
        self, qapp: object
    ) -> None:
        """Operator (2026-11-22): calibration runs per camera, and a camera that isn't streaming
        is skipped rather than aborting the whole run. The left camera is reported as not
        streaming: its frame getter must never be called, the right camera still calibrates
        (the mount moves), and left is recorded as skipped."""
        pulse_mount = _EqMsMount()
        mount_park = FakeMountPark(start_parked=True)
        window = self._window(mount_park=mount_park, pulse_mount=pulse_mount)
        self._connect_and_stream_cameras(window)
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel
        panel._is_left_streaming = lambda: False
        left_getter_calls = 0
        real_get_left_frame = panel._get_left_frame

        def counting_get_left_frame() -> np.ndarray | None:
            nonlocal left_getter_calls
            left_getter_calls += 1
            return real_get_left_frame()

        panel._get_left_frame = counting_get_left_frame
        panel._wait_for_left_frame = lambda _reference, _timeout: _result_or_unavailable(
            counting_get_left_frame()
        )

        self._run_calibration_to_completion(panel, timeout_s=60.0)

        assert left_getter_calls == 0
        assert "left" in panel._calibration_failed_cameras
        assert pulse_mount.equivalent_ms_log, "the right camera's calibration still ran"
        window.close()

    def test_an_artificial_star_target_is_measured_by_its_centroid_on_terrestrial_moves(
        self, qapp: object
    ) -> None:
        """Operator (2026-11-22): artificial star uses the terrestrial move mode, detecting the
        star itself. The panel must hand that choice to every capture it makes."""
        window = self._window(mount_park=FakeMountPark(start_parked=True), pulse_mount=_EqMsMount())
        panel = window._test_move_panel
        panel._is_artificial_star = lambda: True
        request = panel._snapshot_capture_request("terrestrial", None, None, True)
        assert request.artificial_star is True
        assert request.mode == "terrestrial"
        window.close()

    def test_calibration_steps_pass_the_configured_settle_ms_to_the_runner(
        self, qapp: object
    ) -> None:
        """Real report: "calibration doesn't wait for mount to be
        stabilized" -- confirms the configured settle_ms actually reaches
        MountTestMoveRunner.submit_sequence() for every one of Run Calibration's
        steps, not just that the setting exists."""
        pulse_mount = _EqMsMount()
        mount_park = FakeMountPark(start_parked=True)
        window = self._window(mount_park=mount_park, pulse_mount=pulse_mount)
        self._connect_and_stream_cameras(window)
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel
        self._make_scene_move(panel)

        settle_values: list[int | None] = []
        real_submit = panel._runner.submit_sequence

        def spy_submit(*args: Any, settle_ms: int = 0, **kwargs: Any) -> bool:  # noqa: ANN401
            settle_values.append(settle_ms)
            return real_submit(*args, settle_ms=settle_ms, **kwargs)

        panel._runner.submit_sequence = spy_submit  # type: ignore[method-assign]

        self._run_calibration_to_completion(panel, timeout_s=60.0)

        assert settle_values == [MountAlignmentSettings().settle_ms] * 8
        window.close()

    def test_calibration_pauses_both_cameras_auto_exposure_and_resumes_after(
        self, qapp: object
    ) -> None:
        """Real incident ca728d27: live auto-exposure roughly doubled a
        camera's gain between a step's before/after capture, corrupting
        the measured displacement. MainWindow wires MountTestMovePanel's
        pause/resume to CameraPanel.set_auto_exposure_paused (not
        set_updates_paused -- frame capture must keep running)."""
        pulse_mount = _EqMsMount()
        mount_park = FakeMountPark(start_parked=True)
        window = self._window(mount_park=mount_park, pulse_mount=pulse_mount)
        self._connect_and_stream_cameras(window)
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel

        assert window._left_panel._auto_exposure_paused is False
        assert window._right_panel._auto_exposure_paused is False

        panel._run_calibration_button.click()
        assert window._left_panel._auto_exposure_paused is True
        assert window._right_panel._auto_exposure_paused is True

        self._run_calibration_to_completion(panel, timeout_s=60.0)

        assert window._left_panel._auto_exposure_paused is False
        assert window._right_panel._auto_exposure_paused is False
        window.close()

    def test_run_calibration_never_reparks_the_mount(self, qapp: object) -> None:
        mount_park = FakeMountPark(start_parked=True)
        window = self._window(mount_park=mount_park, pulse_mount=_EqMsMount())
        self._connect_and_stream_cameras(window)
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel

        self._run_calibration_to_completion(panel, timeout_s=60.0)

        assert mount_park.park_count == 0
        assert mount_park.status().parked is False
        window.close()

    def test_a_measurement_failure_after_a_successful_pulse_still_returns_that_axis(
        self, qapp: object
    ) -> None:
        """Regression test for diagnostic a082144a: "with failed
        calibration not returning to start point". AXIS2's forward pulse
        succeeds, but its own "after" measurement fails on the 4th frame
        capture (simulated by having the left camera's frame getter go
        missing exactly then) -- the old _abort_calibration cleared the
        whole remaining queue unconditionally, silently dropping AXIS2's
        own already-queued return pulse and leaving the mount stranded
        off its start position. It must still be sent."""
        pulse_mount = _EqMsMount()
        mount_park = FakeMountPark(start_parked=True)
        window = self._window(mount_park=mount_park, pulse_mount=pulse_mount)
        self._connect_and_stream_cameras(window)
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel
        self._make_scene_move(panel)

        # Issue #31 Phase C: 8 steps now, Dec first (axis2+first, axis2+repeat,
        # axis2-first, axis2-repeat, axis1+first, ...; below "AXIS1" and
        # "AXIS2" read as "the first" and "the second" axis), every one measured
        # (before+after, 3-sample stability window each = 6 left-camera
        # calls per step). AXIS1's own full 4-step group succeeds cleanly
        # (calls 1-24), AXIS2's own first (forward) pulse succeeds and its
        # own "before" capture succeeds (calls 25-27), but its own "after"
        # capture's first sample (call 28) fails -- AXIS2's forward pulse
        # has already been sent before anything fails, matching real
        # diagnostic a082144a's own scenario.
        real_get_left_frame = panel._get_left_frame
        call_count = 0

        def flaky_get_left_frame() -> np.ndarray | None:
            nonlocal call_count
            call_count += 1
            return None if call_count >= 28 else real_get_left_frame()

        panel._get_left_frame = flaky_get_left_frame
        # "After" captures go through this instead of _get_left_frame
        # above when a real one is wired (as MainWindow's own is) -- see
        # CameraPanel.wait_for_frame_after's own docstring. Sharing the
        # same call_count keeps "the Nth call overall" meaning what the
        # comment above says, regardless of which of the two routes a
        # given before/after capture actually takes.
        panel._wait_for_left_frame = lambda _reference, _timeout: _result_or_unavailable(
            flaky_get_left_frame()
        )

        self._run_calibration_to_completion(panel, timeout_s=60.0)
        # Real report: "calibration failed is stated already while mount
        # is moving" -- the message shown the instant the queue/pending
        # state above clears must say the mount is still returning, not
        # read as final, since the stranded return pulse is still
        # physically in flight at this exact point.
        assert "Calibration failed" in panel._result_label.text()
        assert "returning mount to start position" in panel._result_label.text()
        # Issue #27: no trustworthy stable frame was obtained at all for
        # Main's "after" capture (the fallback wait reports
        # CAMERA_UNAVAILABLE for a None read) -- CAPTURE_INVALID, and the
        # failure message names which camera and why instead of a bare
        # "no frame available".
        assert "Main: camera not available" in panel._result_label.text()
        assert panel.diagnostic_context()["last_failure_classes"] == {"left": "capture_invalid"}

        # The stranded-return pulse is fire-and-forget (no _pending to
        # track), so _run_calibration_to_completion's queue/pending-based
        # wait can return before it actually finishes -- wait for the
        # runner directly too, then poll once more to pick up its outcome.
        deadline = time.monotonic() + 5.0
        while panel._runner.is_busy:
            assert time.monotonic() < deadline, "stranded return pulse never completed"
            time.sleep(0.01)
        panel._poll()

        # AXIS1's own full 4-step group (+,+,-,-) succeeded, AXIS2's own
        # forward (positive, first) pulse succeeded -- 5 real steps --
        # then the corrective return pulse (issue #31: AXIS2's own net
        # +pulse_ms so far, see _abort_calibration's own docstring) fires
        # fire-and-forget.
        assert pulse_mount.equivalent_ms_log == [
            (MountAxis.AXIS2, AxisDirection.POSITIVE, FALLBACK_CALIBRATION_MS),
            (MountAxis.AXIS2, AxisDirection.POSITIVE, FALLBACK_CALIBRATION_MS),
            (MountAxis.AXIS2, AxisDirection.NEGATIVE, FALLBACK_CALIBRATION_MS),
            (MountAxis.AXIS2, AxisDirection.NEGATIVE, FALLBACK_CALIBRATION_MS),
            (MountAxis.AXIS1, AxisDirection.POSITIVE, FALLBACK_CALIBRATION_MS),
            (MountAxis.AXIS1, AxisDirection.NEGATIVE, FALLBACK_CALIBRATION_MS),
        ]
        # Now settled -- the message reflects the return pulse's own
        # actual, now-known outcome instead of still saying "returning".
        assert "Calibration failed" in panel._result_label.text()
        assert "mount returned to start position" in panel._result_label.text()
        assert "returning mount to start position" not in panel._result_label.text()
        window.close()

    def test_stranded_return_pulse_failure_is_reported_as_a_warning(
        self, qapp: object
    ) -> None:
        """Same setup as the test above, but the stranded return pulse
        itself is rejected -- must not claim the mount is back home when
        it isn't; a real pulse can fail (see MountTestMoveRunner's own
        retry logic, which covers transient rejection but not every
        possible failure)."""

        class _RejectsAxis2NegativeMount(_EqMsMount):
            """Every pulse succeeds normally except AXIS2 NEGATIVE (the
            one this test needs to be the stranded return step) --
            targeted by (axis, direction) rather than attempt count, so
            AXIS1's own test+return and AXIS2's forward pulse (which must
            all succeed for this scenario to even reach AXIS2's stranded
            return) are unaffected."""

            def move_angular(
                self, axis: MountAxis, direction: AxisDirection, arcsec: float
            ) -> CommandResult:
                if axis is MountAxis.AXIS2 and direction is AxisDirection.NEGATIVE:
                    return CommandResult(accepted=False, message="simulated rejection")
                return super().move_angular(axis, direction, arcsec)

        pulse_mount = _RejectsAxis2NegativeMount()
        mount_park = FakeMountPark(start_parked=True)
        window = self._window(mount_park=mount_park, pulse_mount=pulse_mount)
        self._connect_and_stream_cameras(window)
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel
        self._make_scene_move(panel)

        # See the sibling test above for why this is the 28th left-camera
        # call (issue #31 Phase C: 8 steps, 6 left-camera calls each --
        # AXIS1's own full 4-step group completes cleanly first).
        real_get_left_frame = panel._get_left_frame
        call_count = 0

        def flaky_get_left_frame() -> np.ndarray | None:
            nonlocal call_count
            call_count += 1
            return None if call_count >= 28 else real_get_left_frame()

        panel._get_left_frame = flaky_get_left_frame
        # "After" captures go through this instead of _get_left_frame
        # above when a real one is wired (as MainWindow's own is) -- see
        # CameraPanel.wait_for_frame_after's own docstring. Sharing the
        # same call_count keeps "the Nth call overall" meaning what the
        # comment above says, regardless of which of the two routes a
        # given before/after capture actually takes.
        panel._wait_for_left_frame = lambda _reference, _timeout: _result_or_unavailable(
            flaky_get_left_frame()
        )

        try:
            self._run_calibration_to_completion(panel, timeout_s=60.0)
            deadline = time.monotonic() + 5.0
            while panel._runner.is_busy:
                assert time.monotonic() < deadline, "stranded return pulse never completed"
                time.sleep(0.01)
            panel._poll()
        finally:
            pass

        assert "Calibration failed" in panel._result_label.text()
        assert "WARNING: mount may not have returned to start position" in (
            panel._result_label.text()
        )
        window.close()

    def test_run_calibration_button_and_nudge_pads_disable_and_stop_enables_mid_sequence(
        self, qapp: object
    ) -> None:
        # A plain FakeMountPark/_EqMsMount settle instantly, so the
        # runner's background thread can finish before this test's own
        # next line runs -- _SlowMountPark keeps it busy long enough to
        # actually observe the in-flight button states.
        window = self._window(
            mount_park=_SlowMountPark(start_parked=True), pulse_mount=_EqMsMount()
        )
        self._connect_and_stream_cameras(window)
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel
        self._make_scene_move(panel)
        assert not panel._stop_button.isEnabled()

        panel._run_calibration_button.click()
        # Button state updates synchronously, right after submit() -- no
        # poll tick needed to see this.
        assert panel._stop_button.isEnabled()
        assert not panel._run_calibration_button.isEnabled()

        self._run_calibration_to_completion(panel, timeout_s=60.0)
        assert not panel._stop_button.isEnabled()
        window.close()

    def test_stop_calls_abort_on_the_pulse_mount(self, qapp: object) -> None:
        pulse_mount = _EqMsMount()
        window = self._window(mount_park=FakeMountPark(start_parked=True), pulse_mount=pulse_mount)
        window._test_move_panel._connect_button.setChecked(True)
        window._test_move_panel._on_stop()
        assert pulse_mount.abort_log == [None]
        window.close()

    def test_diagnostic_context_includes_calibration_and_last_result(self, qapp: object) -> None:
        window = self._window(
            mount_park=FakeMountPark(start_parked=True), pulse_mount=_EqMsMount()
        )
        self._connect_and_stream_cameras(window)
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel

        # A non-degenerate calibration needs AXIS1's and AXIS2's own
        # measured responses to actually differ -- see
        # test_run_calibration_pulses_all_four_steps_in_order_and_builds_both_matrices's
        # own comment for why the shared static _star_camera fixture
        # can't provide that on its own. Each entry is ((before_x,
        # before_y), (after_x, after_y)) for one measured (axis,
        # direction), in _CALIBRATION_STEPS' own order.
        panel._get_left_frame, panel._wait_for_left_frame = _stepped_star_pair(
            [
                ((50.0, 50.0), (60.0, 50.0)),
                ((50.0, 50.0), (40.0, 50.0)),
                ((50.0, 50.0), (50.0, 60.0)),
                ((50.0, 50.0), (50.0, 40.0)),
            ]
        )
        panel._get_right_frame, panel._wait_for_right_frame = _stepped_star_pair(
            [
                ((50.0, 50.0), (60.0, 50.0)),
                ((50.0, 50.0), (40.0, 50.0)),
                ((50.0, 50.0), (50.0, 60.0)),
                ((50.0, 50.0), (50.0, 40.0)),
            ]
        )

        self._run_calibration_to_completion(panel, timeout_s=60.0)

        context = window._diagnostic_context()
        calibration = context["mount_test_move"]["calibration"]
        assert set(calibration) == {"left", "right"}
        assert set(calibration["left"]) == {"axis1", "axis2"}
        assert set(calibration["left"]["axis1"]) == {
            "dx_px", "dy_px", "magnitude_px", "angle_degrees",
        }
        assert context["mount_test_move"]["last_result"] is not None
        assert set(context["mount_test_move"]["last_result"]) == {"left", "right"}
        window.close()

    def test_diagnostic_context_omits_autofocus_before_any_run(self, qapp: object) -> None:
        window = MainWindow(
            _camera_with_sensor(200, 200), guide_camera=_camera_with_sensor(200, 200),
            device_lister=lambda: [], focuser=FakeFocuser(),
        )
        assert "autofocus" not in window._diagnostic_context()
        window.close()

    def test_diagnostic_context_includes_autofocus_after_a_completed_run(
        self, qapp: object
    ) -> None:
        window = MainWindow(
            _camera_with_sensor(200, 200), guide_camera=_camera_with_sensor(200, 200),
            device_lister=lambda: [], focuser=FakeFocuser(),
        )

        def always_fresh_star_frame(
            reference_monotonic: float, timeout_s: float
        ) -> FrameAcquisitionResult:
            image = single_star_image(
                (80, 80), x=40.0, y=40.0, peak=3000.0, sigma=2.0, background=100.0
            )
            return FrameAcquisitionResult(
                status=FrameAcquisitionStatus.OK,
                frame=DeliveredFrame(
                    pixels=image, captured_at_monotonic=time.monotonic(), exposure_seconds=0.01
                ),
            )

        # #48/M04: the star (FWHM) metric comes from the global Astronomical mode, not a
        # local Star default that contradicted the app's default Terrestrial mode.
        window._operating_astronomical_button.click()
        window._focuser_panel._connect_button.setChecked(True)
        window._focuser_panel._get_frame = lambda: None
        window._focuser_panel._wait_for_frame = always_fresh_star_frame
        try:
            window._focuser_panel._on_auto_focus_clicked()
            deadline = time.monotonic() + 10.0
            while window._focuser_panel._autofocus_poll_timer.isActive():
                assert time.monotonic() < deadline, "autofocus never completed"
                time.sleep(0.01)
                window._focuser_panel._poll_autofocus()

            context = window._diagnostic_context()
            assert "autofocus" in context
            assert context["autofocus"]["mode"] == "star"
            assert "status" in context["autofocus"]
            assert "samples" in context["autofocus"]
        finally:
            window._focuser_panel._connect_button.setChecked(False)
            window.close()

    def test_diagnostic_frames_capture_the_actual_before_after_pairs_used(
        self, qapp: object
    ) -> None:
        """Regression coverage for diagnostic de271da5: a pulled bundle's
        frames used to be "whatever's currently streaming" (each camera
        panel's own recent-frames ring buffer), not necessarily what a
        calibration step's own measurement actually used. Every step's
        raw before/after pair must be individually retrievable, labelled
        by axis and before/after, for both cameras."""
        window = self._window(
            mount_park=FakeMountPark(start_parked=True), pulse_mount=_EqMsMount()
        )
        self._connect_and_stream_cameras(window)
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel
        self._make_scene_move(panel)

        self._run_calibration_to_completion(panel, timeout_s=60.0)

        frames = panel.diagnostic_frames()
        # Issue #31 Phase C: every one of the 8 steps now gets its own
        # unique before/after label (axis, direction, and FIRST/REPEAT
        # role all distinguish it), not just 2.
        assert set(frames) == {
            f"{step.axis.name.lower()}_{step.direction.name.lower()}_{step.role.value}_"
            f"{phase}_{camera}"
            for step in _CALIBRATION_STEPS
            for phase in ("before", "after")
            for camera in ("left", "right")
        }
        assert all(isinstance(array, np.ndarray) for array in frames.values())
        window.close()

    def test_main_window_folds_calibration_diagnostic_frames_into_the_saved_bundle(
        self, qapp: object
    ) -> None:
        window = self._window(
            mount_park=FakeMountPark(start_parked=True), pulse_mount=_EqMsMount()
        )
        self._connect_and_stream_cameras(window)
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel
        self._make_scene_move(panel)

        self._run_calibration_to_completion(panel, timeout_s=60.0)

        calib_sources = set()
        for frame in window._all_recent_frames():
            if isinstance(frame.header, fits.Header) and "CALIBSRC" in frame.header:
                calib_sources.add(frame.header["CALIBSRC"])
        first_step, last_step = _CALIBRATION_STEPS[0], _CALIBRATION_STEPS[-1]
        assert (
            f"{first_step.axis.name.lower()}_{first_step.direction.name.lower()}_"
            f"{first_step.role.value}_before_left"
        ) in calib_sources
        assert (
            f"{last_step.axis.name.lower()}_{last_step.direction.name.lower()}_"
            f"{last_step.role.value}_after_right"
        ) in calib_sources
        window.close()

    def test_calibration_diagnostic_frames_carry_the_exposure_and_gain_used(
        self, qapp: object
    ) -> None:
        """Regression coverage for incidents ca728d27/0de26787: whether
        auto-exposure changed gain *between* a step's before/after
        capture kept being the open question a diagnostic bundle
        couldn't actually answer -- the saved pixels alone don't carry
        the camera settings they were taken with. Every CALIBSRC frame
        must now also carry EXPOSURE (seconds)/GAIN."""
        window = self._window(
            mount_park=FakeMountPark(start_parked=True), pulse_mount=_EqMsMount()
        )
        self._connect_and_stream_cameras(window)
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel
        self._make_scene_move(panel)

        self._run_calibration_to_completion(panel, timeout_s=60.0)

        checked = 0
        for frame in window._all_recent_frames():
            if isinstance(frame.header, fits.Header) and "CALIBSRC" in frame.header:
                assert "EXPOSURE" in frame.header
                assert "GAIN" in frame.header
                assert frame.header["EXPOSURE"] > 0.0
                assert frame.header["GAIN"] > 0
                checked += 1
        assert checked == 32  # every CALIBSRC frame (8 steps x before/after x 2 cameras)
        window.close()

    def test_closing_the_window_disconnects_the_pulse_mount(self, qapp: object) -> None:
        window = self._window(
            mount_park=FakeMountPark(start_parked=True), pulse_mount=_EqMsMount()
        )
        window._test_move_panel._connect_button.setChecked(True)
        window.close()
        assert not window._test_move_panel._connected

    def test_measurement_follows_the_operating_mode_which_defaults_to_terrestrial(
        self, qapp: object
    ) -> None:
        """Issue #44/#48: the app-wide operating mode (default Terrestrial, tracking
        required OFF) alone selects Mount Align's measurement -- no local toggle."""
        window = self._window(mount_park=FakeMountPark(), pulse_mount=_EqMsMount())
        panel = window._test_move_panel
        assert panel._target_mode() == "terrestrial"
        window._operating_astronomical_button.click()
        assert panel._target_mode() == "star"

    def test_selecting_terrestrial_globally_switches_mount_align_back(self, qapp: object) -> None:
        window = self._window(mount_park=FakeMountPark(), pulse_mount=_EqMsMount())
        panel = window._test_move_panel
        window._operating_astronomical_button.click()
        window._operating_terrestrial_button.click()
        assert panel._target_mode() == "terrestrial"

    def test_a_global_mode_change_during_calibration_stops_the_run(self, qapp: object) -> None:
        """#48: no stale mode -- a calibration started under Terrestrial (whole-frame
        correlation, tracking off) must not carry on with star measurements and tracking on
        after the user switches to Astronomical; it is stopped and says why."""
        pulse_mount = _EqMsMount()
        window = self._window(mount_park=FakeMountPark(start_parked=True), pulse_mount=pulse_mount)
        self._connect_and_stream_cameras(window)
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel
        self._make_scene_move(panel)
        panel._run_calibration_button.click()
        deadline = time.monotonic() + 10.0  # real-time safety bound; fake mount moves at once
        while not any(panel._axis_net_pulse_ms.values()):  # first move done: off its start
            assert time.monotonic() < deadline, "the first calibration move never completed"
            time.sleep(0.01)
            panel._poll()
        assert panel._calibration_queue or panel._runner.is_busy  # the run is under way

        window._operating_astronomical_button.click()

        assert not panel._calibration_queue and panel._pending is None
        assert "operating mode changed" in panel._result_label.text()
        assert "mount may be off its start position" in panel._result_label.text()  # Stop's note
        assert panel._last_error == "operating mode changed during the run"
        while panel._runner.is_busy:  # let the already-sent move finish (fake mount: instant)
            time.sleep(0.01)
            panel._poll()
        assert not panel._calibration  # nothing was stored from the mixed run
        window.close()

    def test_star_mode_calibration_aborts_immediately_on_a_textureless_camera(
        self, qapp: object
    ) -> None:
        """Real incident 6fa2aa59: a daytime/indoor capture with no star
        correctly refuses rather than moving the real mount for nothing —
        this is the failure Terrestrial mode exists to work around."""
        pulse_mount = _EqMsMount()
        window = MainWindow(
            _textured_camera(seed=10),
            guide_camera=_textured_camera(seed=11),
            device_lister=lambda: [],
            mount=FakeMountPark(start_parked=True),
            pulse_mount=pulse_mount,
        )
        window._operating_astronomical_button.click()  # issue #44: star mode = astronomical
        self._connect_and_stream_cameras(window)
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel

        panel._run_calibration_button.click()

        assert "no star detected" in panel._result_label.text()
        assert not panel._runner.is_busy  # never submitted -- no pulse issued
        assert pulse_mount.equivalent_ms_log == []
        assert not panel._calibration
        window.close()

    def test_terrestrial_mode_calibration_succeeds_on_a_textureless_camera_via_cross_correlation(
        self, qapp: object
    ) -> None:
        pulse_mount = _EqMsMount()
        window = MainWindow(
            _textured_camera(seed=10),
            guide_camera=_textured_camera(seed=11),
            device_lister=lambda: [],
            mount=FakeMountPark(start_parked=True),
            pulse_mount=pulse_mount,
        )
        self._connect_and_stream_cameras(window)
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel
        assert panel._target_mode() == "terrestrial"  # #48: the global default mode

        # Same reasoning as the star-mode calibration test above: a real,
        # non-degenerate matrix needs AXIS1's and AXIS2's own measured
        # shift to differ, not the shared static _textured_camera fixture
        # replayed unchanged for every capture. np.roll gives an exact
        # circular shift, matching measure_translation_offset()'s own
        # documented assumption for a small pulse.
        rng = np.random.default_rng(12)
        base = rng.normal(loc=500.0, scale=80.0, size=(120, 120))
        # One independent sequence per camera -- each camera gets its own
        # 4 measured (axis, direction) entries, in _CALIBRATION_STEPS'
        # own order (axis1+, axis1-, axis2+, axis2-).
        panel._get_left_frame, panel._wait_for_left_frame = _stepped_frame_pair(
            base, [((0, 0), (0, 6)), ((0, 0), (0, -6)), ((0, 0), (6, 0)), ((0, 0), (-6, 0))]
        )
        panel._get_right_frame, panel._wait_for_right_frame = _stepped_frame_pair(
            base, [((0, 0), (0, 6)), ((0, 0), (0, -6)), ((0, 0), (6, 0)), ((0, 0), (-6, 0))]
        )

        self._run_calibration_to_completion(panel, timeout_s=60.0)

        assert set(panel._calibration) == {"left", "right"}
        assert "Calibration failed" not in panel._result_label.text()
        window.close()

    def test_run_calibration_reports_a_degenerate_axis_instead_of_silently_succeeding(
        self, qapp: object
    ) -> None:
        """Real report, diagnostic 0270868c: the driver reported AXIS1's
        pulse fully accepted (both motion-on and motion-off confirmed --
        see IndiMountPulseAdapter's own docstring), but produced no real,
        measurable motion -- a confidently-measured (0, 0), not a
        rejected/low-confidence one. Storing that as a "successful"
        calibration anyway used to only surface the problem later,
        confusingly, the first time a nudge button called
        compose_screen_move() and hit the same degenerate-matrix check for
        a different reason. It must be caught right here instead."""
        pulse_mount = _EqMsMount()
        window = MainWindow(
            _textured_camera(seed=10),
            guide_camera=_textured_camera(seed=11),
            device_lister=lambda: [],
            mount=FakeMountPark(start_parked=True),
            pulse_mount=pulse_mount,
        )
        self._connect_and_stream_cameras(window)
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel
        assert panel._target_mode() == "terrestrial"  # #48: the global default mode

        rng = np.random.default_rng(13)
        base = rng.normal(loc=500.0, scale=80.0, size=(120, 120))
        # The first calibrated axis's (Dec, AXIS2: Dec runs first) before/after
        # are identical -- no real motion, matching the incident exactly, on
        # both directions -- while the second's genuinely differ (mirrored
        # positive/negative). One independent
        # sequence per camera, same reasoning as above.
        panel._get_left_frame, panel._wait_for_left_frame = _stepped_frame_pair(
            base, [((0, 0), (0, 0)), ((0, 0), (0, 0)), ((0, 0), (6, 0)), ((0, 0), (-6, 0))]
        )
        panel._get_right_frame, panel._wait_for_right_frame = _stepped_frame_pair(
            base, [((0, 0), (0, 0)), ((0, 0), (0, 0)), ((0, 0), (6, 0)), ((0, 0), (-6, 0))]
        )

        self._run_calibration_to_completion(panel, timeout_s=60.0)

        assert "left" not in panel._calibration
        assert "right" not in panel._calibration
        # Real request (diagnostic 5e71b958): RA+/RA-/Dec+/Dec- must
        # still move the mount directly even with no successful
        # calibration for either camera -- see _update_buttons_enabled's
        # own docstring.
        assert panel._nudge_buttons["left"]["RA +"].isEnabled()
        assert panel._nudge_buttons["right"]["RA +"].isEnabled()
        assert "too close to parallel" in panel._result_label.text()
        # Dec (the zero one here) measured nothing on either camera --
        # the "may be a real mount/cable issue" branch, not the "confirmed
        # by the other camera" one (see the cross-camera test below).
        assert "measured no motion on either camera" in panel._result_label.text()
        assert "mount/cable issue" in panel._result_label.text()
        # Not the generic "not enough structure" wording -- that's a
        # different failure path (a rejected/low-confidence measurement),
        # not this one (a confidently-measured zero).
        assert "not enough structure" not in panel._result_label.text()
        # Issue #27's "Failure semantics": a degenerate calibration is
        # specifically CALIBRATION_INVALID (a valid displacement was
        # measured; the resulting axis pair just can't be inverted) --
        # distinguishable from a capture or match failure programmatically,
        # not only via this English message.
        assert panel.diagnostic_context()["last_failure_classes"] == {
            "left": "calibration_invalid", "right": "calibration_invalid",
        }
        window.close()

    def test_degenerate_axis_message_distinguishes_a_real_cross_camera_confirmation(
        self, qapp: object
    ) -> None:
        """Real report, diagnostic 0270868c: AXIS2 measured a confident
        zero on Main but a large real shift on Guide from the *same*
        pulse -- Main's much finer plate scale had likely panned that
        same real motion entirely out of frame overlap, not a mount
        problem. AXIS1 measured zero on *both* cameras that same run --
        a real, actionable "check the mount" signal, unlike AXIS2's. The
        message must tell these two apart per axis, not lump every zero
        reading into one generic "check the mount" line."""
        pulse_mount = _EqMsMount()
        window = MainWindow(
            _textured_camera(seed=10),
            guide_camera=_textured_camera(seed=11),
            device_lister=lambda: [],
            mount=FakeMountPark(start_parked=True),
            pulse_mount=pulse_mount,
        )
        self._connect_and_stream_cameras(window)
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel
        assert panel._target_mode() == "terrestrial"  # #48: the global default mode

        rng = np.random.default_rng(14)
        base = rng.normal(loc=500.0, scale=80.0, size=(120, 120))
        # AXIS1 identical (no motion) on both cameras; AXIS2 identical on
        # Main but genuinely differs on Guide -- exactly diagnostic
        # 0270868c's own pattern. Both directions mirrored per axis.
        panel._get_left_frame, panel._wait_for_left_frame = _stepped_frame_pair(
            base, [((0, 0), (0, 0)), ((0, 0), (0, 0)), ((0, 0), (0, 0)), ((0, 0), (0, 0))]
        )
        # (Entries follow the calibration order: Dec (AXIS2) first, then RA.)
        panel._get_right_frame, panel._wait_for_right_frame = _stepped_frame_pair(
            base, [((0, 0), (6, 0)), ((0, 0), (-6, 0)), ((0, 0), (0, 0)), ((0, 0), (0, 0))]
        )

        self._run_calibration_to_completion(panel, timeout_s=60.0)

        assert "left" not in panel._calibration
        assert "right" not in panel._calibration
        lines = {line.split(":", 1)[0]: line for line in panel._result_label.text().split("\n")}
        # Main: AXIS1 zero on both cameras -- the mount/cable-issue note.
        # AXIS2 zero on Main but confirmed real on Guide -- the framing note.
        assert "RA-axis measured no motion on either camera" in lines["Main"]
        assert "mount/cable issue" in lines["Main"]
        assert "Dec-axis measured no motion here, but Guide confirms real motion" in lines["Main"]
        # Guide: only AXIS1 is zero for it too (its own AXIS2 was real) --
        # no per-axis note about AXIS2 should appear on Guide's own line
        # ("Dec-axis" still appears in the fixed "RA-axis and Dec-axis too
        # close to parallel" preamble every line has, so check for the
        # absence of an actual Dec-axis *note* specifically).
        assert "RA-axis measured no motion on either camera" in lines["Guide"]
        assert "Dec-axis measured" not in lines["Guide"]
        window.close()

    def test_a_camera_that_fails_its_own_structure_check_does_not_block_the_other(
        self, qapp: object
    ) -> None:
        """Real report, diagnostic d14c3a9b: "esp. guide cam right...
        right movement greyed out". Guide's own frames were fine that
        run; Main's gain had escalated to near its own max, producing a
        frame that's mostly amplified sensor noise -- but the old
        all-or-nothing abort took Guide's already-good calibration down
        with Main's bad one. Main here is flat/textureless every capture
        (measure_translation_offset's own explicit zero-variance guard,
        not merely a low score) -- it must not block Guide, whose frames
        genuinely differ per axis, from completing its own calibration.

        Issue #30: `_capture_both` now runs that same zero-variance-
        sensitive estimator one layer earlier too (inside its own
        stability check), so Main's flat frames now fail there
        (`IMAGE_NOT_STABLE`) rather than surviving capture and only
        failing later at the measurement step (`MATCH_FAILED`) --
        `_capture_both`'s own per-camera tolerance (see its docstring)
        is what keeps this from also taking Guide down with it."""
        pulse_mount = _EqMsMount()
        window = MainWindow(
            _textured_camera(seed=10),
            guide_camera=_textured_camera(seed=11),
            device_lister=lambda: [],
            mount=FakeMountPark(start_parked=True),
            pulse_mount=pulse_mount,
        )
        self._connect_and_stream_cameras(window)
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel
        assert panel._target_mode() == "terrestrial"  # #48: the global default mode
        # Main's own stability window can never resolve (flat content,
        # every sample) -- 2 is the smallest window check_image_stability
        # can ever accept (it needs at least 2 frames to compare a
        # consecutive pair at all), so this keeps each of Main's own
        # failing captures as close to the fixed ~2s exposure-scaled
        # freshness floor as possible without breaking stability
        # verification entirely.
        panel._settings = MountAlignmentSettings(
            stability_sample_interval_s=0.0, stability_timeout_s=0.5, stability_sample_count=2,
        )

        flat = np.full((120, 120), 500.0)
        rng = np.random.default_rng(15)
        base = rng.normal(loc=500.0, scale=80.0, size=(120, 120))
        panel._get_left_frame = lambda: flat
        # "After" captures go through this instead of the getter above
        # when a real one is wired (as MainWindow's own is) -- see
        # CameraPanel.wait_for_frame_after's own docstring.
        panel._wait_for_left_frame = lambda _reference, _timeout: _ok_result(flat)
        panel._get_right_frame, panel._wait_for_right_frame = _stepped_frame_pair(
            base,
            # Dec (AXIS2) first, then RA -- the calibration order.
            [((0, 0), (6, 0)), ((0, 0), (-6, 0)), ((0, 0), (0, 6)), ((0, 0), (0, -6))],
            stability_sample_count=2,
        )

        # Main's own stability window never resolves (flat content) --
        # each of its 16 captures (8 steps x before/after) burns close to
        # the fixed ~2s exposure-scaled freshness floor, so the whole run
        # needs a much longer overall budget than the default.
        self._run_calibration_to_completion(panel, timeout_s=90.0)

        # All 8 steps still ran -- Main failing didn't cut the shared
        # mount sequence short.
        assert pulse_mount.equivalent_ms_log == [
            (MountAxis.AXIS2, AxisDirection.POSITIVE, FALLBACK_CALIBRATION_MS),
            (MountAxis.AXIS2, AxisDirection.POSITIVE, FALLBACK_CALIBRATION_MS),
            (MountAxis.AXIS2, AxisDirection.NEGATIVE, FALLBACK_CALIBRATION_MS),
            (MountAxis.AXIS2, AxisDirection.NEGATIVE, FALLBACK_CALIBRATION_MS),
            (MountAxis.AXIS1, AxisDirection.POSITIVE, FALLBACK_CALIBRATION_MS),
            (MountAxis.AXIS1, AxisDirection.POSITIVE, FALLBACK_CALIBRATION_MS),
            (MountAxis.AXIS1, AxisDirection.NEGATIVE, FALLBACK_CALIBRATION_MS),
            (MountAxis.AXIS1, AxisDirection.NEGATIVE, FALLBACK_CALIBRATION_MS),
        ]
        assert "left" not in panel._calibration
        assert "right" in panel._calibration
        # Real request (diagnostic 5e71b958): Main's own nudge buttons
        # stay usable (fixed-duration fallback) even though it has no
        # calibration matrix -- see _update_buttons_enabled's own
        # docstring.
        assert panel._nudge_buttons["left"]["RA +"].isEnabled()
        assert panel._nudge_buttons["right"]["RA +"].isEnabled()
        lines = {line.split(":", 1)[0]: line for line in panel._result_label.text().split("\n")}
        assert "excluded from this calibration" in lines["Main"]
        assert "RA-axis" in lines["Guide"] and "Dec-axis" in lines["Guide"]
        # Issue #30: Main's own capture never verifies stable (flat
        # content, the same zero-variance guard as #27's own translation
        # estimator) -- IMAGE_NOT_STABLE, distinct from a frame never
        # arriving at all. Guide succeeded outright, so it carries no
        # failure class at all.
        assert panel.diagnostic_context()["last_failure_classes"] == {"left": "image_not_stable"}
        window.close()

    def test_both_cameras_failing_before_capture_aborts_without_ever_pulsing(
        self, qapp: object
    ) -> None:
        """Real report, diagnostic d14c3a9b, extended by issue #30's own
        BEFORE-frame validity requirement ("the same quality bar applies
        both times, not just post-motion"): when *neither* camera can
        even produce a stability-verified "before" frame (both flat/
        featureless here, the same zero-variance guard as the sibling
        single-camera test above), there is nothing to build a baseline
        from for either camera -- `_capture_both` returns empty and the
        whole step aborts *before* ever pulsing the mount, strictly safer
        than the old behavior (pulse first, only discover the frames
        were useless once the "after" measurement failed too)."""
        # Panel constructed directly rather than via a full MainWindow --
        # doesn't need CameraPanel/FocuserPanel/MountParkPanel at all,
        # and constructing them anyway measurably raised this project's
        # known Windows/Qt-teardown segfault's odds in earlier testing
        # here (see the Quit-cleanup fix's own lesson: "test a single
        # panel's own logic by constructing that panel directly, not via
        # a full MainWindow").
        pulse_mount = _EqMsMount()
        panel = MountTestMovePanel(
            pulse_mount,
            mount_park=(park := FakeMountPark(start_parked=True)),
            tracking_enforcer=_terrestrial_owner(park),  # #48: no local toggle
            get_left_frame=lambda: np.full((120, 120), 500.0, dtype=np.float32),
            get_right_frame=lambda: np.full((120, 120), 500.0, dtype=np.float32),
            # Neither camera's own stability window can ever resolve
            # (flat content): each capture runs to its deadline (the 2.0 s
            # freshness floor x the 3-sample window, ~6 s per camera) --
            # S6.7: on fake time (panel + runner share one FakeClock; the
            # 50 ms sample interval is what moves it, the instant getter
            # fallback takes no time), so no real seconds are spent.
            settings=MountAlignmentSettings(
                stability_sample_interval_s=0.05, stability_timeout_s=0.2
            ),
            clock=(clock := FakeClock()),
            runner=MountTestMoveRunner(clock=clock),
        )
        panel._connect_button.setChecked(True)

        self._run_calibration_to_completion(panel, timeout_s=15.0)

        # Never even reached the mount -- neither camera could produce a
        # usable "before" frame at all.
        assert pulse_mount.equivalent_ms_log == []
        assert not panel._calibration
        assert "Calibration failed" in panel._result_label.text()
        assert "before pulsing" in panel._result_label.text()
        assert panel.diagnostic_context()["last_failure_classes"] == {
            "left": "image_not_stable", "right": "image_not_stable",
        }
        panel.stop()

    def test_diagnostic_context_reports_the_operating_and_measurement_mode(
        self, qapp: object
    ) -> None:
        """#48: Mount Align reports the global mode and the measurement it selects; the
        collimation target type is reported separately (top-level `target_mode`)."""
        window = self._window(mount_park=FakeMountPark(), pulse_mount=_EqMsMount())
        context = window._diagnostic_context()
        assert context["mount_test_move"]["operating_mode"] == "terrestrial"
        assert context["mount_test_move"]["measurement_mode"] == "terrestrial"
        window._operating_astronomical_button.click()
        context = window._diagnostic_context()
        assert context["mount_test_move"]["operating_mode"] == "astronomical"
        assert context["mount_test_move"]["measurement_mode"] == "star"

    def test_nudge_button_solves_and_submits_the_predicted_pulse(self, qapp: object) -> None:
        # A hand-crafted, axis-aligned calibration (rather than one built
        # by a real Run Calibration pass) -- see class docstring for why:
        # a static single-frame camera's own calibration is degenerate.
        pulse_mount = _EqMsMount()
        mount_park = FakeMountPark(start_parked=True)
        window = self._window(mount_park=mount_park, pulse_mount=pulse_mount)
        self._connect_and_stream_cameras(window)
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel
        panel._size_buttons[MovementSize.LARGE].setChecked(True)  # about Large steps

        def _response(axis: MountAxis, dx_px: float, dy_px: float) -> AxisResponse:
            return AxisResponse(
                axis=axis, direction=AxisDirection.POSITIVE, duration_ms=1000,
                dx_px=dx_px, dy_px=dy_px, px_per_ms=0.0,
            )

        panel._calibration["left"] = CalibrationMatrix(
            responses={
                (MountAxis.AXIS1, AxisDirection.POSITIVE): _response(MountAxis.AXIS1, 100.0, 0.0),
                (MountAxis.AXIS2, AxisDirection.POSITIVE): _response(MountAxis.AXIS2, 0.0, 100.0),
            }
        )
        panel._update_buttons_enabled()
        assert panel._nudge_buttons["left"]["RA +"].isEnabled()
        # Real request (diagnostic 5e71b958): still usable (fixed-
        # duration fallback) even with no matrix for "right" at all.
        assert panel._nudge_buttons["right"]["RA +"].isEnabled()

        # S6.6b: the nudge's no-motion check compares against the verified at-rest reference.
        panel._capture_both("terrestrial", diagnostic_label="reference")
        panel._nudge_buttons["left"]["RA +"].click()
        # Real incident ca728d27 -- paused across the before/after bracket
        # of a nudge too, same as calibration (see the dedicated
        # calibration-pause test above).
        assert window._left_panel._auto_exposure_paused is True
        assert window._right_panel._auto_exposure_paused is True

        deadline = time.monotonic() + 5.0
        while panel._runner.is_busy:
            assert time.monotonic() < deadline, "nudge never completed"
            time.sleep(0.01)
        panel._poll()

        assert window._left_panel._auto_exposure_paused is False
        assert window._right_panel._auto_exposure_paused is False

        # RA's own calibrated rate is 100px/1000ms = 0.1 px/ms; the star
        # fixture's own 120x120 frame and the default
        # nudge_target_fraction=0.5 give a target of 120*0.5 = 60px ->
        # 60 / 0.1 = 600ms, directly on AXIS1 (RA+'s own axis).
        assert pulse_mount.equivalent_ms_log == [(MountAxis.AXIS1, AxisDirection.POSITIVE, 600)]
        assert "Main" in panel._result_label.text()
        assert "Guide" in panel._result_label.text()
        assert "failed" not in panel._result_label.text().lower()
        window.close()

    def test_nudge_button_moves_the_mount_with_no_calibration_at_all(
        self, qapp: object
    ) -> None:
        """Real request, diagnostic 5e71b958 ("Calibration failed again
        and move buttons not accessible"): RA+/RA-/Dec+/Dec- must move
        the mount directly by RA/Dec even when calibration has never
        succeeded for this camera -- terrestrial calibration can fail for
        reasons that have nothing to do with whether the mount itself can
        still be moved (not enough structure to correlate, or one axis
        reading a real physical zero that run), and the buttons existing
        at all was the whole point. With no calibrated rate to solve a
        target-distance duration from (and no camera optics here), a click moves the fixed
        uncalibrated nudge angle instead of refusing (S6.8d: an angular move of 722" = 6000
        equivalent ms at the 8x unit; it was a timed 1000 ms `pulse_ms` pulse on fakes)."""
        pulse_mount = _EqMsMount()
        window = self._window(
            mount_park=FakeMountPark(start_parked=True), pulse_mount=pulse_mount
        )
        self._connect_and_stream_cameras(window)
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel
        panel._size_buttons[MovementSize.LARGE].setChecked(True)  # about Large steps

        assert panel._calibration == {}
        assert panel._nudge_buttons["left"]["Dec -"].isEnabled()

        panel._nudge_buttons["left"]["Dec -"].click()
        deadline = time.monotonic() + 5.0
        while panel._runner.is_busy:
            assert time.monotonic() < deadline, "nudge never completed"
            time.sleep(0.01)
        panel._poll()

        assert pulse_mount.equivalent_ms_log == [(MountAxis.AXIS2, AxisDirection.NEGATIVE, 6000)]
        assert "Move failed" not in panel._result_label.text()
        window.close()

    def test_nudge_check_is_a_verified_capture_never_the_latest_displayed_frame(
        self, qapp: object
    ) -> None:
        """Issue #43: DISPLAY frame != MEASUREMENT frame. USER DECISION (2026-10-10, S6.6b): the
        nudge is sent at once (no BEFORE wait); the no-motion check afterwards goes through the
        stability-verified, exposure-start-aware wait referenced to THIS move's completion,
        and the displayed frame is never consulted as evidence."""
        wait_calls: list[float] = []
        displayed_calls = 0

        def wait(reference: float, _timeout: float) -> FrameAcquisitionResult:
            wait_calls.append(reference)
            return _ok_result(_NON_FLAT_FRAME)

        def displayed() -> np.ndarray:
            nonlocal displayed_calls
            displayed_calls += 1
            return np.zeros((10, 10), dtype=np.float32)

        pulse_mount = _EqMsMount()
        pulse_mount.connect()  # _EqMsMount rejects pulses until connected
        panel = MountTestMovePanel(
            pulse_mount,
            mount_park=(park := FakeMountPark(start_parked=True)),
            tracking_enforcer=_terrestrial_owner(park),  # #48: no local toggle
            get_left_frame=displayed,
            get_right_frame=displayed,
            wait_for_left_frame=wait,
            wait_for_right_frame=wait,
        )
        panel._connection.connect()  # _poll() itself is a no-op otherwise
        completed = time.monotonic()
        panel._last_pulse_completed_at = completed

        panel._on_nudge_clicked("left", MountAxis.AXIS1, AxisDirection.POSITIVE)

        assert wait_calls == []  # the move is sent at once -- no BEFORE wait
        deadline = time.monotonic() + 5.0
        while panel._runner.is_busy:
            assert time.monotonic() < deadline, "nudge never completed"
            time.sleep(0.01)
        moved_at = time.monotonic()
        panel._poll()
        assert pulse_mount.equivalent_ms_log
        # The check's AFTER went through the verified wait (3-sample window, both cameras),
        # referenced to this move's completion; the displayed frame was never consulted.
        assert len(wait_calls) >= 6
        assert min(wait_calls) >= completed
        assert max(wait_calls) <= moved_at + 60.0
        assert displayed_calls == 0

    def test_nudge_target_scales_with_this_cameras_own_frame_size(self, qapp: object) -> None:
        """Real request: nudges should move "half a window" for rough
        alignment, not a small fixed pixel count -- and Main/Guide have
        very different resolutions, so the target has to come from the
        *clicked camera's own* actual frame, not a shared constant.
        Standalone panel (not a full MainWindow) since this only needs
        MountTestMovePanel's own logic -- see the Quit-cleanup fix's own
        lesson on why that's preferred when nothing else is exercised."""
        pulse_mount = _EqMsMount()
        # Left/Main: 400x200 (width x height); Right/Guide: 100x50 --
        # deliberately different from each other, matching Main/Guide's
        # real very-different sensor resolutions in this app.
        panel = MountTestMovePanel(
            pulse_mount,
            mount_park=(park := FakeMountPark(start_parked=True)),
            tracking_enforcer=_terrestrial_owner(park),  # #48: no local toggle
            get_left_frame=lambda: _textured_frame((200, 400)),
            get_right_frame=lambda: _textured_frame((50, 100)),
        )
        panel._connect_button.setChecked(True)
        panel._size_buttons[MovementSize.LARGE].setChecked(True)  # about Large steps
        # Terrestrial mode -- these synthetic frames have no star for
        # Star mode's own detector to find; terrestrial's "before"
        # capture accepts any frame (only its own "after" correlation
        # can reject one), and this test only cares about the pulse
        # durations submitted, not the resulting measurement.

        def _response(axis: MountAxis, dx_px: float, dy_px: float) -> AxisResponse:
            # duration_ms=1 -> rate is exactly dx_px/dy_px per ms, so the
            # solved pulse duration below comes out equal to the target
            # pixel count itself, easy to check directly.
            return AxisResponse(
                axis=axis, direction=AxisDirection.POSITIVE, duration_ms=1,
                dx_px=dx_px, dy_px=dy_px, px_per_ms=0.0,
            )

        for key in ("left", "right"):
            panel._calibration[key] = CalibrationMatrix(
                responses={
                    (MountAxis.AXIS1, AxisDirection.POSITIVE): _response(MountAxis.AXIS1, 1.0, 0.0),
                    (MountAxis.AXIS2, AxisDirection.POSITIVE): _response(MountAxis.AXIS2, 0.0, 1.0),
                }
            )
        panel._update_buttons_enabled()

        def _click_and_wait(camera_key: str, direction: str) -> None:
            panel._nudge_buttons[camera_key][direction].click()
            deadline = time.monotonic() + 5.0
            while panel._runner.is_busy:
                assert time.monotonic() < deadline, "nudge never completed"
                time.sleep(0.01)
            panel._poll()

        settings = MountAlignmentSettings()
        # axis1/axis2 rate is 1px/1ms; the target is nudge_target_fraction
        # of this camera's own frame *width*, used uniformly for both axes
        # (a single-axis move has no "which screen dimension" the way the
        # old composed screen-relative move did -- see _on_nudge_clicked's
        # own docstring) -- each camera's own frame, not a shared constant.
        _click_and_wait("left", "RA +")
        assert pulse_mount.equivalent_ms_log[-1] == (
            MountAxis.AXIS1, AxisDirection.POSITIVE, round(400 * settings.nudge_target_fraction)
        )
        _click_and_wait("right", "RA +")
        assert pulse_mount.equivalent_ms_log[-1] == (
            MountAxis.AXIS1, AxisDirection.POSITIVE, round(100 * settings.nudge_target_fraction)
        )
        _click_and_wait("left", "Dec +")
        assert pulse_mount.equivalent_ms_log[-1] == (
            MountAxis.AXIS2, AxisDirection.POSITIVE, round(400 * settings.nudge_target_fraction)
        )
        panel.stop()

    def test_nudge_button_passes_the_configured_settle_ms_to_the_runner(
        self, qapp: object
    ) -> None:
        """Real report: "calibration doesn't wait for mount to be
        stabilized" -- confirms the configured settle_ms actually reaches
        MountTestMoveRunner.submit_sequence() for a nudge, not just Run
        Calibration's own calls."""
        pulse_mount = _EqMsMount()
        mount_park = FakeMountPark(start_parked=True)
        window = self._window(mount_park=mount_park, pulse_mount=pulse_mount)
        self._connect_and_stream_cameras(window)
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel

        def _response(axis: MountAxis, dx_px: float, dy_px: float) -> AxisResponse:
            return AxisResponse(
                axis=axis, direction=AxisDirection.POSITIVE, duration_ms=1000,
                dx_px=dx_px, dy_px=dy_px, px_per_ms=0.0,
            )

        panel._calibration["left"] = CalibrationMatrix(
            responses={
                (MountAxis.AXIS1, AxisDirection.POSITIVE): _response(MountAxis.AXIS1, 100.0, 0.0),
                (MountAxis.AXIS2, AxisDirection.POSITIVE): _response(MountAxis.AXIS2, 0.0, 100.0),
            }
        )
        panel._update_buttons_enabled()

        settle_values: list[int | None] = []
        real_submit = panel._runner.submit_sequence

        def spy_submit(*args: Any, settle_ms: int = 0, **kwargs: Any) -> bool:  # noqa: ANN401
            settle_values.append(settle_ms)
            return real_submit(*args, settle_ms=settle_ms, **kwargs)

        panel._runner.submit_sequence = spy_submit  # type: ignore[method-assign]

        panel._nudge_buttons["left"]["RA +"].click()
        deadline = time.monotonic() + 5.0
        while panel._runner.is_busy:
            assert time.monotonic() < deadline, "nudge never completed"
            time.sleep(0.01)
        panel._poll()

        assert settle_values == [MountAlignmentSettings().settle_ms]
        window.close()

    def test_a_nudge_that_cannot_confirm_one_cameras_displacement_still_reports_the_other(
        self, qapp: object
    ) -> None:
        """Real request: the pulse itself already ran by the time either
        camera's own "after" frame gets measured -- the mount is wherever
        it physically ended up regardless of whether that displacement
        can be confirmed. The old all-or-nothing behavior here reported
        "Move failed" for the *whole* nudge the moment either camera's
        own match failed, even when the other camera measured it fine --
        inconsistent with _finish_calibration_step's own established
        per-camera partial-success handling (diagnostic d14c3a9b). A
        camera that can't confirm this move must not block the other
        camera's own confirmed reading, must not disable any nudge
        button (nothing here should look like a failure to keep clicking
        past), and the mount must not be treated as needing to "undo"
        anything -- it stays exactly where the pulse left it.

        Issue #30: the nudge's own "after" capture (unlike its "before")
        goes through the same verify_stability=True policy as
        calibration's own after-captures now -- Main's flat frames fail
        there (`IMAGE_NOT_STABLE`) rather than surviving capture and only
        failing later at the measurement step. `_capture_both`'s own
        per-camera tolerance (see its docstring) is what keeps this from
        also withholding Guide's own confirmed reading."""
        pulse_mount = _EqMsMount()
        window = MainWindow(
            _textured_camera(seed=10),
            guide_camera=_textured_camera(seed=11),
            device_lister=lambda: [],
            mount=FakeMountPark(start_parked=True),
            pulse_mount=pulse_mount,
        )
        self._connect_and_stream_cameras(window)
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel
        assert panel._target_mode() == "terrestrial"  # #48: the global default mode
        # Main's own stability window can never resolve (flat content) --
        # a short timeout keeps this test fast.
        panel._settings = MountAlignmentSettings(
            stability_sample_interval_s=0.0, stability_timeout_s=0.2,
        )

        def _response(axis: MountAxis, dx_px: float, dy_px: float) -> AxisResponse:
            return AxisResponse(
                axis=axis, direction=AxisDirection.POSITIVE, duration_ms=1000,
                dx_px=dx_px, dy_px=dy_px, px_per_ms=0.0,
            )

        panel._calibration["left"] = CalibrationMatrix(
            responses={
                (MountAxis.AXIS1, AxisDirection.POSITIVE): _response(MountAxis.AXIS1, 100.0, 0.0),
                (MountAxis.AXIS2, AxisDirection.POSITIVE): _response(MountAxis.AXIS2, 0.0, 100.0),
            }
        )
        panel._update_buttons_enabled()

        # Main: flat/featureless every capture -- measure_translation_offset's
        # own explicit zero-variance guard, same real shape as the
        # calibration-side precedent test. Guide: a real, known shift.
        flat = np.full((120, 120), 500.0)
        rng = np.random.default_rng(20)
        base = rng.normal(loc=500.0, scale=80.0, size=(120, 120))
        panel._get_left_frame = lambda: flat
        panel._wait_for_left_frame = lambda _reference, _timeout: _ok_result(flat)
        panel._get_right_frame, panel._wait_for_right_frame = _stepped_frame_pair(
            base, [((0, 0), (0, 6))]
        )

        # S6.6b: the nudge's check compares against the verified at-rest reference -- take it
        # (Main's flat frames never stabilize, so only Guide's is verified).
        panel._capture_both("terrestrial", diagnostic_label="reference")
        panel._nudge_buttons["left"]["RA +"].click()
        deadline = time.monotonic() + 5.0
        while panel._runner.is_busy:
            assert time.monotonic() < deadline, "nudge never completed"
            time.sleep(0.01)
        panel._poll()

        # The pulse ran regardless -- not refused, not rolled back.
        assert pulse_mount.equivalent_ms_log != []
        assert "Move failed" not in panel._result_label.text()
        checked = panel._result_label.text().split("done.", 1)[1]  # the S6.6b check's note
        lines = {line.strip().split(":", 1)[0]: line for line in checked.split(" | ")}
        assert "displacement not confirmed" in lines["Main"]
        assert "dx=" in lines["Guide"] and "dy=" in lines["Guide"]
        assert panel.diagnostic_context()["last_failure_classes"] == {"left": "image_not_stable"}
        # Nothing about this looks like a failure to keep clicking past --
        # every nudge button for a camera with a calibration matrix stays
        # enabled, exactly as it would after a fully-confirmed move.
        assert panel._nudge_buttons["left"]["RA +"].isEnabled()
        window.close()

    def test_nudge_button_scales_down_a_move_whose_computed_pulse_is_unsafely_long(
        self, qapp: object
    ) -> None:
        """Real report, diagnostic de295656: "Guide showing buttons, but
        movement far too much". Guide's own AXIS2 that run measured a
        real but tiny rate (13px per 500ms calibration pulse) --
        compose_screen_move() had no cap at all, linearly extrapolating
        that rate out to whatever duration a half-window nudge target
        needs (20+ real seconds), silently clamped to the driver's own
        9999ms hardware ceiling deep inside pulse_axis() with no warning
        -- and even that clamped pulse produced far more real motion than
        the short calibration pulse's rate predicted. The target
        (nudge_target_fraction of the frame) is already known before any
        duration math runs, so this must be caught right here, before
        ever touching the mount with an unreliable pulse.

        Real report, diagnostic 6cb859d2 (Guide's own AXIS2 hit this same
        13px-per-500ms shape again): refusing the move outright used to
        be the whole story, with the shown message itself suggesting
        "...click again for a smaller step" -- but nothing about clicking
        the same button again produced a smaller step
        (nudge_target_fraction is fixed, so a second click solved for the
        identical target and hit the identical refusal every time). The
        move must now be scaled down to land exactly on the cap and
        actually run, not refused."""
        pulse_mount = _EqMsMount()
        window = self._window(
            mount_park=FakeMountPark(start_parked=True), pulse_mount=pulse_mount
        )
        self._connect_and_stream_cameras(window)
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel

        # AXIS1 a normal, fast rate; AXIS2 a real but tiny one (matches
        # the incident's own Guide AXIS2 shape) -- "Dec +" pulses AXIS2
        # directly, whose tiny rate solves to a wildly long duration for
        # this frame's own half-width target.
        def _response(axis: MountAxis, dx_px: float, dy_px: float) -> AxisResponse:
            return AxisResponse(
                axis=axis, direction=AxisDirection.POSITIVE, duration_ms=1000,
                dx_px=dx_px, dy_px=dy_px, px_per_ms=0.0,
            )

        panel._calibration["left"] = CalibrationMatrix(
            responses={
                (MountAxis.AXIS1, AxisDirection.POSITIVE): _response(MountAxis.AXIS1, 60.0, 0.0),
                (MountAxis.AXIS2, AxisDirection.POSITIVE): _response(MountAxis.AXIS2, 0.0, 0.5),
            }
        )
        panel._update_buttons_enabled()

        panel._nudge_buttons["left"]["Dec +"].click()

        cap_arcsec = nudge_cap_arcsec(MountAlignmentSettings())
        cap_ms = round(cap_arcsec / angular_unit_rate(MountAlignmentSettings()) * 1000.0)
        # Submitted immediately at the clamped size, scaled down to exactly the cap (S6.8d: an
        # angle) rather than what the uncapped extrapolation would have solved for.
        assert pulse_mount.equivalent_ms_log == [(MountAxis.AXIS2, AxisDirection.POSITIVE, cap_ms)]
        assert "safety-capped" in panel._result_label.text()
        assert f'{cap_arcsec:.0f}"' in panel._result_label.text()
        assert "Move failed" not in panel._result_label.text()

        while panel._runner.is_busy:
            time.sleep(0.01)
        panel._poll()

        # The move actually completed -- not a refusal -- and the final
        # message still notes it was a partial, safety-capped step.
        assert "Move failed" not in panel._result_label.text()
        assert "safety-capped" in panel._result_label.text()
        assert "click again to continue" in panel._result_label.text()
        window.close()

    def test_nudge_button_reports_an_error_for_an_axis_with_no_usable_motion(
        self, qapp: object
    ) -> None:
        """A calibration matrix always comes from `_finish_calibration`,
        which already refuses to store one whose AXIS1/AXIS2 responses
        are degenerate (too close to parallel to invert) -- so a nudge's
        own single-axis pulse (no matrix inversion involved at all,
        unlike the earlier composed screen-relative move) never itself
        hits that check. What a nudge *does* still need to guard against
        directly: a real, non-degenerate matrix whose OWN clicked axis
        nonetheless measured exactly zero motion (a legitimate matrix as
        a whole -- axis1/axis2 aren't parallel -- doesn't guarantee
        neither one is individually degenerate) -- dividing by that axis's
        own zero rate must report cleanly, not crash."""
        pulse_mount = _EqMsMount()
        window = self._window(
            mount_park=FakeMountPark(start_parked=True), pulse_mount=pulse_mount
        )
        self._connect_and_stream_cameras(window)
        window._mount_panel._connect_button.setChecked(True)
        window._test_move_panel._connect_button.setChecked(True)
        panel = window._test_move_panel

        def _response(axis: MountAxis, dx_px: float, dy_px: float) -> AxisResponse:
            return AxisResponse(
                axis=axis, direction=AxisDirection.POSITIVE, duration_ms=1000,
                dx_px=dx_px, dy_px=dy_px, px_per_ms=0.0,
            )

        panel._calibration["left"] = CalibrationMatrix(
            responses={
                (MountAxis.AXIS1, AxisDirection.POSITIVE): _response(MountAxis.AXIS1, 0.0, 0.0),
                (MountAxis.AXIS2, AxisDirection.POSITIVE): _response(MountAxis.AXIS2, 0.0, 100.0),
            }
        )
        panel._update_buttons_enabled()

        panel._nudge_buttons["left"]["RA +"].click()

        assert "Move failed" in panel._result_label.text()
        assert "RA-axis" in panel._result_label.text()
        assert "no usable motion" in panel._result_label.text()
        assert pulse_mount.equivalent_ms_log == []
        window.close()


def _terrestrial_owner(park: FakeMountPark) -> TrackingEnforcer:
    """#48: a standalone Mount Align panel measures terrestrially when the global mode's
    single owner says Terrestrial -- there is no local toggle to click any more."""
    return TrackingEnforcer(park, OperatingMode.TERRESTRIAL, settle_timeout_s=0, clock=FakeClock())


class _StubbornMountPark(FakeMountPark):
    """A FakeMountPark whose start_tracking() is accepted but ignored --
    simulates a real mount refusing a tracking-mode correction (e.g.
    while parked) so `ensure_tracking_mode` reports REPAIR_FAILED rather
    than REPAIRED."""

    def start_tracking(self) -> None:
        self.start_tracking_count += 1  # command was sent, just ignored


def _static_frame_panel(
    mount_park: FakeMountPark,
    *,
    pulse_mount: _EqMsMount | None = None,
    settings: MountAlignmentSettings | None = None,
    terrestrial: bool = False,
) -> MountTestMovePanel:
    # A real detectable star, not a blank frame -- star mode's own
    # _capture() runs detect_sources() on it, which a blank/flat frame
    # never satisfies (see incident 6fa2aa59, this file's own
    # TestFovCalibration coverage, etc.).
    star = single_star_image((40, 40), x=20.0, y=20.0, peak=2000.0, sigma=2.5, background=100.0)
    return MountTestMovePanel(
        pulse_mount or _EqMsMount(),
        mount_park=mount_park,
        tracking_enforcer=_terrestrial_owner(mount_park) if terrestrial else None,
        get_left_frame=lambda: star.copy(),
        get_right_frame=lambda: star.copy(),
        # Issue #30: every capture here now goes through the real
        # verify_stability=True policy (the identical `star` content
        # each draw stabilizes immediately regardless) -- a zero sample
        # interval keeps this class's several `_capture_both`-driving
        # tests fast, mirroring this file's existing "keep the test
        # fast" idiom (e.g. frame_settle_ms=50 overrides elsewhere).
        settings=settings or MountAlignmentSettings(stability_sample_interval_s=0.0),
    )


class TestTrackingMode:
    """Issue #30's "Tracking is not slewing": star calibration requires
    tracking ON, terrestrial requires tracking OFF, verified/repaired via
    `_capture_both` (so it covers both the BEFORE capture and every
    AFTER capture, right after whatever commanded movement just
    finished) -- see MountTestMovePanel's own docstring."""

    def test_star_mode_repairs_tracking_off_before_capture(self, qapp: object) -> None:
        mount_park = FakeMountPark(start_parked=False)  # tracking starts False
        panel = _static_frame_panel(mount_park)  # default mode is "star"

        result = panel._capture_both("star")

        assert result is not None
        assert mount_park.start_tracking_count == 1
        assert mount_park.status().tracking is True
        panel.stop()

    def test_terrestrial_mode_repairs_tracking_on_before_capture(self, qapp: object) -> None:
        mount_park = FakeMountPark(start_parked=False)
        mount_park.start_tracking()  # tracking left on from a previous star session
        panel = _static_frame_panel(mount_park, terrestrial=True)  # #48: global mode owner

        result = panel._capture_both("terrestrial")

        assert result is not None
        assert mount_park.stop_tracking_count == 1
        assert mount_park.status().tracking is False
        panel.stop()

    def test_already_correct_tracking_mode_needs_no_repair(self, qapp: object) -> None:
        mount_park = FakeMountPark(start_parked=False)
        mount_park.start_tracking()  # already ON, matching star mode's own requirement
        panel = _static_frame_panel(mount_park)

        result = panel._capture_both("star")

        assert result is not None
        assert mount_park.start_tracking_count == 1  # only the setup call above
        panel.stop()

    def test_a_mount_that_refuses_the_correction_blocks_the_capture(self, qapp: object) -> None:
        mount_park = _StubbornMountPark(start_parked=False)
        panel = _static_frame_panel(mount_park)

        result = panel._capture_both("star")

        assert result is None
        assert panel._last_tracking_error is not None
        assert "tracking" in panel._last_tracking_error
        panel.stop()

    def test_a_tracking_mismatch_sets_the_tracking_state_invalid_failure_class(
        self, qapp: object
    ) -> None:
        mount_park = _StubbornMountPark(start_parked=False)
        panel = _static_frame_panel(mount_park)

        panel._capture_both("star")

        assert panel.diagnostic_context()["last_failure_classes"] == {
            "left": "tracking_state_invalid", "right": "tracking_state_invalid",
        }
        panel.stop()

    def test_run_calibration_refuses_before_any_pulse_when_tracking_cannot_be_established(
        self, qapp: object
    ) -> None:
        pulse_mount = _EqMsMount()
        mount_park = _StubbornMountPark(start_parked=True)
        panel = _static_frame_panel(mount_park, pulse_mount=pulse_mount)

        panel._on_run_calibration_clicked()

        assert "tracking" in panel._result_label.text().lower()
        assert pulse_mount.equivalent_ms_log == []  # never actually pulsed
        panel.stop()

    def test_a_nudge_moves_and_its_check_reports_tracking_that_cannot_be_established(
        self, qapp: object
    ) -> None:
        """USER DECISION (2026-10-10, S6.6b): a nudge is a positioning action like a screen move
        -- no measurement precondition gates it any more (it used to be refused here by its
        BEFORE capture's tracking check). The tracking problem is still reported: the
        background #43 check cannot measure and says why."""
        pulse_mount = _EqMsMount()
        mount_park = _StubbornMountPark(start_parked=False)
        panel = _static_frame_panel(mount_park, pulse_mount=pulse_mount)
        # A fast enough rate that the solved nudge duration stays well
        # under max_nudge_pulse_ms -- otherwise the pre-existing "too
        # long" guard (unrelated to tracking) fires first, before this
        # panel ever reaches its own tracking check.
        panel._calibration["left"] = CalibrationMatrix(
            responses={
                (MountAxis.AXIS1, AxisDirection.POSITIVE): _axis_response(
                    MountAxis.AXIS1, 100.0, 0.0
                ),
                (MountAxis.AXIS2, AxisDirection.POSITIVE): _axis_response(
                    MountAxis.AXIS2, 0.0, 100.0
                ),
            }
        )
        panel._update_buttons_enabled()

        panel._connection.connect()  # _poll() is a no-op otherwise
        panel._on_nudge_clicked("left", MountAxis.AXIS1, AxisDirection.POSITIVE)
        deadline = time.monotonic() + 10.0
        while panel._runner.is_busy or panel._pending is not None:
            assert time.monotonic() < deadline, "nudge never completed"
            time.sleep(0.01)
            panel._poll()

        assert pulse_mount.equivalent_ms_log  # the move itself ran
        text = panel._result_label.text()
        assert "done" in text
        # Review C2: a warning in nudge wording, recorded for diagnostics too
        assert panel._last_error is not None
        assert panel._last_error.startswith("WARNING: the no-motion check after this nudge")
        assert "tracking" in panel._last_error and "calibration" not in panel._last_error
        assert panel._last_error in text
        panel.stop()

    def test_tracking_is_reverified_after_a_commanded_pulse(self, qapp: object) -> None:
        """Issue #30: "After each commanded slew/pulse, tracking state
        shall be re-verified because the driver/mount may change state as
        a side effect" -- simulates the real OnStep quirk this project has
        already hit once (see project memory: the tracking-leak incident)
        by having tracking flip itself off as a side effect of the first
        move, right before the AFTER capture -- must be caught and
        repaired (not silently measured against an untracked frame).

        S6.8d: an Astronomical (star) calibration on a tracking mount moves with guide pulses
        (S6.8b); before, this test ran it as timed pulses, the only primitive that skipped the
        axis-move tracking gate."""
        mount_park = FakeMountPark(start_parked=False)
        mount_park.start_tracking()  # correct going in

        class _FirstPulseStopsTracking(_EqMsMount):
            flipped = False

            def guide_pulse(
                self, axis: MountAxis, direction: AxisDirection, duration_ms: int
            ) -> GuidePulseResult:
                result = super().guide_pulse(axis, direction, duration_ms)
                if not self.flipped:
                    self.flipped = True
                    mount_park.stop_tracking()  # simulate the driver's own side effect
                return result

        pulse_mount = _FirstPulseStopsTracking()
        pulse_mount.connect()
        star = single_star_image(
            (40, 40), x=20.0, y=20.0, peak=2000.0, sigma=2.5, background=100.0
        )
        panel = MountTestMovePanel(
            pulse_mount,
            mount_park=mount_park,
            tracking_enforcer=TrackingEnforcer(
                mount_park, OperatingMode.ASTRONOMICAL, settle_timeout_s=0, clock=FakeClock()
            ),
            get_left_frame=lambda: star.copy(),
            get_right_frame=lambda: star.copy(),
            settings=MountAlignmentSettings(stability_sample_interval_s=0.0),
        )
        panel._connection.connect()  # _poll() itself is a no-op otherwise
        repairs_before = mount_park.start_tracking_count

        panel._on_run_calibration_clicked()
        deadline = time.monotonic() + 5.0
        # Loops poll() (not just one call) until AXIS1's own response is
        # actually recorded -- is_busy can read False for a brief instant
        # before the runner's own outcome is ready for take_latest(), so
        # a single poll() right after the busy-wait isn't reliably enough
        # (same reason _run_calibration_to_completion, used elsewhere in
        # this file, wraps its own poll() in a queue/pending-driven loop).
        # Dec (AXIS2) is calibrated first.
        while MountAxis.AXIS2 not in panel._calibration_partial["left"]:
            assert time.monotonic() < deadline, "AXIS2's own step never completed"
            while panel._runner.is_busy:
                assert time.monotonic() < deadline, "first pulse never completed"
                time.sleep(0.01)
            panel._poll()

        # That step's own AFTER capture must have re-verified/repaired
        # tracking, which the fake driver's own side effect (simulated
        # above) had just turned off. Not asserting the *current* status()
        # here -- MountTestMoveRunner's own _run() already calls
        # stop_tracking() before every real pulse it issues (the #27
        # tracking-leak fix), including the next queued step's, which can
        # legitimately race ahead on its own background thread the moment
        # this step's response is recorded; the repair itself, not a
        # snapshot of a state a concurrent next pulse may already be
        # disturbing again, is what this test pins.
        assert pulse_mount.flipped
        assert mount_park.start_tracking_count > repairs_before
        assert panel._last_tracking_error is None  # not stuck reporting a mismatch
        panel.stop()


class TestMotionAwareCapture:
    """Issue #30's deeper image-*stability* layer, now wired into
    `_capture_both` (`verify_stability=True`, the default for every
    capture except a nudge's own "before" -- see that method's own
    docstring). TestTrackingMode above covers the tracking-repair half
    of issue #30; this class covers the post-motion stability half:
    `MeasurementFailureClass.IMAGE_NOT_STABLE`,
    `diagnostic_stability_evidence()`, and the one deliberate
    verify_stability=False exception."""

    def test_tracking_failure_blocks_before_any_stability_wait(self, qapp: object) -> None:
        """`_verify_tracking_mode()` runs before either capture branch in
        `_capture_both` -- a mount that can't be brought into the
        required tracking mode must never even start drawing samples for
        the stability window."""
        mount_park = _StubbornMountPark(start_parked=False)
        calls = 0

        def wait_and_count(_reference: float, _timeout: float) -> FrameAcquisitionResult:
            nonlocal calls
            calls += 1
            return _ok_result(np.zeros((10, 10), dtype=np.float32))

        panel = MountTestMovePanel(
            _EqMsMount(),
            mount_park=mount_park,
            get_left_frame=lambda: np.zeros((10, 10), dtype=np.float32),
            get_right_frame=lambda: np.zeros((10, 10), dtype=np.float32),
            wait_for_left_frame=wait_and_count,
            wait_for_right_frame=wait_and_count,
        )

        result = panel._capture_both("star", after_monotonic=time.monotonic())

        assert result is None
        assert calls == 0
        panel.stop()

    def test_a_capture_that_never_settles_reports_image_not_stable(self, qapp: object) -> None:
        """A source whose own content keeps changing between samples
        (simulating real wind/vibration -- see `_MOTION_STATUS_MESSAGES`'
        own wording) never produces a stable window before the deadline
        -- must fail with `IMAGE_NOT_STABLE`, distinct from a frame never
        arriving at all (`CAPTURE_INVALID`)."""
        settings = MountAlignmentSettings(
            stability_sample_interval_s=0.0, stability_sample_count=2, stability_timeout_s=0.2,
        )
        calls = 0

        def flickering(_reference: float, _timeout: float) -> FrameAcquisitionResult:
            nonlocal calls
            calls += 1
            x, y = (10.0, 10.0) if calls % 2 else (40.0, 40.0)
            return _ok_result(
                single_star_image((60, 60), x=x, y=y, peak=2000.0, sigma=2.5, background=100.0)
            )

        panel = MountTestMovePanel(
            _EqMsMount(),
            mount_park=FakeMountPark(start_parked=True),
            get_left_frame=lambda: np.zeros((10, 10), dtype=np.float32),
            get_right_frame=lambda: np.zeros((10, 10), dtype=np.float32),
            settings=settings,
            wait_for_left_frame=flickering,
            wait_for_right_frame=lambda _reference, _timeout: _ok_result(
                single_star_image(
                    (60, 60), x=30.0, y=30.0, peak=2000.0, sigma=2.5, background=100.0
                )
            ),
        )

        result = panel._capture_both("star", after_monotonic=time.monotonic())

        # Issue #30: right's own stability check succeeds independently --
        # _capture_both's per-camera tolerance (see its own docstring)
        # doesn't null out a camera that succeeded just because left's
        # own window never settled, mirroring the tolerance already
        # applied one layer up at the measurement step.
        assert result is not None
        assert set(result) == {"right"}
        assert result["right"] == pytest.approx((30.0, 30.0), abs=0.1)
        assert panel.diagnostic_context()["last_failure_classes"]["left"] == "image_not_stable"
        assert "right" not in panel.diagnostic_context()["last_failure_classes"]
        assert "wind" in panel._capture_failure_detail().lower()
        panel.stop()

    def test_uncorrelatable_frames_are_not_blamed_on_wind(self, qapp: object) -> None:
        """Field bundle 1b157b8b: a saturated/flat scene makes
        `measure_translation_offset_with_tier` return no offset at all
        (`StabilityStatus.INDETERMINATE` -- `max_displacement_px`/
        `min_score` both stay `None`, distinct from a real measured
        displacement exceeding tolerance, `StabilityStatus.UNSTABLE`).
        The live error text used to collapse both into the same
        "wind/vibration" wording even though nothing was ever measured --
        must now say something distinct (correlation/saturation), not
        blame the weather for a frame it never managed to compare."""
        settings = MountAlignmentSettings(
            stability_sample_interval_s=0.0, stability_sample_count=2, stability_timeout_s=0.2,
        )
        flat = np.full((60, 60), 4095.0, dtype=np.float32)

        panel = MountTestMovePanel(
            _EqMsMount(),
            mount_park=FakeMountPark(start_parked=True),
            get_left_frame=lambda: np.zeros((10, 10), dtype=np.float32),
            get_right_frame=lambda: np.zeros((10, 10), dtype=np.float32),
            settings=settings,
            wait_for_left_frame=lambda _reference, _timeout: _ok_result(flat.copy()),
            wait_for_right_frame=lambda _reference, _timeout: _ok_result(
                single_star_image(
                    (60, 60), x=30.0, y=30.0, peak=2000.0, sigma=2.5, background=100.0
                )
            ),
        )

        result = panel._capture_both("star", after_monotonic=time.monotonic())

        assert result is not None
        assert set(result) == {"right"}
        assert panel.diagnostic_context()["last_failure_classes"]["left"] == "image_not_stable"
        evidence = panel.diagnostic_stability_evidence()
        assert evidence["left"]["stability_status"] == "indeterminate"
        detail = panel._capture_failure_detail().lower()
        assert "wind" not in detail
        assert "correlat" in detail or "satur" in detail
        panel.stop()

    def test_diagnostic_stability_evidence_captures_real_stability_evidence(
        self, qapp: object
    ) -> None:
        star = single_star_image((40, 40), x=20.0, y=20.0, peak=2000.0, sigma=2.5, background=100.0)
        settings = MountAlignmentSettings(stability_sample_interval_s=0.0)
        panel = MountTestMovePanel(
            _EqMsMount(),
            mount_park=FakeMountPark(start_parked=True),
            get_left_frame=lambda: star.copy(),
            get_right_frame=lambda: star.copy(),
            settings=settings,
        )

        result = panel._capture_both(
            "star", diagnostic_label="axis1_before", after_monotonic=time.monotonic()
        )

        assert result is not None
        evidence = panel.diagnostic_stability_evidence()
        assert set(evidence) == {"left", "right"}
        assert evidence["left"]["status"] == "ok"
        assert evidence["left"]["stability_status"] == "stable"
        assert evidence["left"]["samples_checked"] == settings.stability_sample_count
        panel.stop()

    def test_nudge_before_capture_skips_the_stability_layer_but_after_does_not(
        self, qapp: object
    ) -> None:
        """Real request: a nudge's own "before" capture must stay on the
        instant/no-wait path (`verify_stability=False`, set by
        `_on_nudge_clicked`) -- confirms it also skips the stability
        layer entirely (no `diagnostic_stability_evidence()` entries),
        while the matching "after" capture (upgraded to the same policy
        as calibration's own after-captures) does not."""
        star = single_star_image((40, 40), x=20.0, y=20.0, peak=2000.0, sigma=2.5, background=100.0)
        settings = MountAlignmentSettings(stability_sample_interval_s=0.0)
        panel = MountTestMovePanel(
            _EqMsMount(),
            mount_park=FakeMountPark(start_parked=True),
            get_left_frame=lambda: star.copy(),
            get_right_frame=lambda: star.copy(),
            settings=settings,
        )

        before = panel._capture_both(
            "star", diagnostic_label="nudge_before", after_monotonic=None, verify_stability=False
        )
        assert before is not None
        assert panel.diagnostic_stability_evidence() == {}

        after = panel._capture_both(
            "star", diagnostic_label="nudge_after", after_monotonic=time.monotonic()
        )
        assert after is not None
        assert set(panel.diagnostic_stability_evidence()) == {"left", "right"}
        panel.stop()

    def test_exposure_overlapped_motion_does_not_blame_a_move_when_none_was_commanded(
        self, qapp: object
    ) -> None:
        """Field bundle 1b157b8b: a nudge's own "before" reference capture
        (nothing has moved yet -- `self._last_movement_context` is still
        `None`) hit `EXPOSURE_OVERLAPPED_MOTION`, but the live text said
        "...overlapped the move" -- there was no move. The wording must
        not reference a move that was never commanded."""
        settings = MountAlignmentSettings(stability_sample_interval_s=0.0)

        def never_fresh(_reference: float, _timeout: float) -> FrameAcquisitionResult:
            return FrameAcquisitionResult(FrameAcquisitionStatus.EXPOSURE_OVERLAPPED_MOTION)

        panel = MountTestMovePanel(
            _EqMsMount(),
            mount_park=FakeMountPark(start_parked=True),
            get_left_frame=lambda: np.zeros((10, 10), dtype=np.float32),
            get_right_frame=lambda: np.zeros((10, 10), dtype=np.float32),
            settings=settings,
            wait_for_left_frame=never_fresh,
            wait_for_right_frame=never_fresh,
        )
        assert panel._last_movement_context is None  # nothing has pulsed yet

        result = panel._capture_both("star", after_monotonic=time.monotonic())

        assert result is None
        detail = panel._capture_failure_detail().lower()
        assert "the move" not in detail
        panel.stop()

    def test_exposure_overlapped_motion_still_blames_the_move_after_a_real_pulse(
        self, qapp: object
    ) -> None:
        """The same failure, but with a real prior movement recorded --
        the existing "...overlapped the move" wording is still correct
        and must be kept (no regression)."""
        settings = MountAlignmentSettings(stability_sample_interval_s=0.0)

        def never_fresh(_reference: float, _timeout: float) -> FrameAcquisitionResult:
            return FrameAcquisitionResult(FrameAcquisitionStatus.EXPOSURE_OVERLAPPED_MOTION)

        panel = MountTestMovePanel(
            _EqMsMount(),
            mount_park=FakeMountPark(start_parked=True),
            get_left_frame=lambda: np.zeros((10, 10), dtype=np.float32),
            get_right_frame=lambda: np.zeros((10, 10), dtype=np.float32),
            settings=settings,
            wait_for_left_frame=never_fresh,
            wait_for_right_frame=never_fresh,
        )
        panel._last_movement_context = CommandedMovementContext(movement_type="pulse")

        result = panel._capture_both("star", after_monotonic=time.monotonic())

        assert result is None
        assert "the move" in panel._capture_failure_detail().lower()
        panel.stop()


class TestScreenRelativeMove:
    """Issue #31 Phase D/E: per-camera screen-relative ←/→/↑/↓ controls,
    solved via `solve_screen_move` from a full 4-direction
    `CalibrationMatrix`, submitted via `MountTestMoveRunner.submit_sequence`
    -- and, Phase E, never gated on a synchronous "after" measurement the
    way a calibration step or RA/Dec nudge is."""

    def _matrix(self) -> CalibrationMatrix:
        """Axis-aligned camera (AXIS1 -> pure x, AXIS2 -> pure y) at
        0.1 px/ms, opposite directions mirrored exactly (no asymmetry) --
        the simplest possible case, matching
        test_axis_calibration.py's own `compose_screen_move` precedent;
        that module's own `TestSolveScreenMove` already covers the
        direction-asymmetric math in isolation."""
        return CalibrationMatrix(
            responses={
                (MountAxis.AXIS1, AxisDirection.POSITIVE): AxisResponse(
                    axis=MountAxis.AXIS1, direction=AxisDirection.POSITIVE, duration_ms=1000,
                    dx_px=100.0, dy_px=0.0, px_per_ms=0.1,
                ),
                (MountAxis.AXIS1, AxisDirection.NEGATIVE): AxisResponse(
                    axis=MountAxis.AXIS1, direction=AxisDirection.NEGATIVE, duration_ms=1000,
                    dx_px=-100.0, dy_px=0.0, px_per_ms=0.1,
                ),
                (MountAxis.AXIS2, AxisDirection.POSITIVE): AxisResponse(
                    axis=MountAxis.AXIS2, direction=AxisDirection.POSITIVE, duration_ms=1000,
                    dx_px=0.0, dy_px=100.0, px_per_ms=0.1,
                ),
                (MountAxis.AXIS2, AxisDirection.NEGATIVE): AxisResponse(
                    axis=MountAxis.AXIS2, direction=AxisDirection.NEGATIVE, duration_ms=1000,
                    dx_px=0.0, dy_px=-100.0, px_per_ms=0.1,
                ),
            }
        )

    def _panel(
        self,
        *,
        mount: _EqMsMount | None = None,
        settings: MountAlignmentSettings | None = None,
    ) -> MountTestMovePanel:
        pulse_mount = mount if mount is not None else _EqMsMount()
        pulse_mount.connect()
        # (height=100, width=200) -- distinct dimensions so a mixed-up
        # width/height would show up as a wrong solved duration.
        return MountTestMovePanel(
            pulse_mount,
            mount_park=FakeMountPark(start_parked=True),
            get_left_frame=lambda: np.zeros((100, 200), dtype=np.float32),
            get_right_frame=lambda: np.zeros((100, 200), dtype=np.float32),
            settings=settings,
        )

    def _drive_to_completion(self, panel: MountTestMovePanel, *, timeout_s: float = 5.0) -> None:
        deadline = time.monotonic() + timeout_s
        while panel._runner.is_busy:
            assert time.monotonic() < deadline, "screen move never completed"
            time.sleep(0.01)
        panel._poll()

    def test_screen_move_buttons_disabled_without_a_valid_calibration(self, qapp: object) -> None:
        panel = self._panel()
        panel._connect_button.setChecked(True)
        assert not panel._screen_move_buttons["left"][ScreenDirection.LEFT].isEnabled()
        panel.stop()

    def test_screen_move_buttons_enable_once_a_valid_calibration_exists(self, qapp: object) -> None:
        panel = self._panel()
        panel._connect_button.setChecked(True)
        panel._calibration["left"] = self._matrix()
        panel._update_buttons_enabled()
        assert panel._screen_move_buttons["left"][ScreenDirection.LEFT].isEnabled()
        # Camera-independent, same as calibration itself -- Guide has no
        # matrix here, so its own pad must stay disabled.
        assert not panel._screen_move_buttons["right"][ScreenDirection.LEFT].isEnabled()
        panel.stop()

    def test_clicking_left_solves_and_submits_the_right_pulse_sequence(self, qapp: object) -> None:
        pulse_mount = _EqMsMount()
        panel = self._panel(mount=pulse_mount)
        _pin_screen_fractions(panel)  # the 5/15/30 % steps these assertions encode
        panel._connect_button.setChecked(True)
        panel._calibration["left"] = self._matrix()
        panel._update_buttons_enabled()
        panel._size_buttons[MovementSize.SMALL].setChecked(True)  # Large is the default now

        panel._on_screen_move_clicked("left", ScreenDirection.LEFT)
        self._drive_to_completion(panel)

        # Small = 5% of this camera's own 200px-wide frame =
        # 10px target, left = -dx -- AXIS1's own 0.1 px/ms rate (either
        # direction, symmetric here) solves 100ms.
        assert pulse_mount.equivalent_ms_log == [(MountAxis.AXIS1, AxisDirection.POSITIVE, 100)]
        assert "Main left (Small)" in panel._result_label.text()
        panel.stop()

    def test_medium_size_solves_a_larger_duration_than_small(self, qapp: object) -> None:
        pulse_mount = _EqMsMount()
        panel = self._panel(mount=pulse_mount)
        _pin_screen_fractions(panel)  # the 5/15/30 % steps these assertions encode
        panel._connect_button.setChecked(True)
        panel._calibration["left"] = self._matrix()
        panel._update_buttons_enabled()
        panel._size_buttons[MovementSize.MEDIUM].setChecked(True)

        panel._on_screen_move_clicked("left", ScreenDirection.RIGHT)
        self._drive_to_completion(panel)

        # Medium (15%, default settings) of 200px = 30px target -- 3x
        # Small's own 10px target, so 3x the duration (300ms vs 100ms).
        assert pulse_mount.equivalent_ms_log == [(MountAxis.AXIS1, AxisDirection.NEGATIVE, 300)]
        panel.stop()

    def test_screen_move_clamps_to_the_safety_cap(self, qapp: object) -> None:
        pulse_mount = _EqMsMount()
        # a 7.22" cap = 60 equivalent ms at the 8x unit
        settings = MountAlignmentSettings(max_nudge_arcsec=7.21968, screen_move_small_fraction=0.05)
        panel = self._panel(mount=pulse_mount, settings=settings)
        panel._connect_button.setChecked(True)
        panel._calibration["left"] = self._matrix()
        panel._update_buttons_enabled()

        panel._on_screen_move_clicked("left", ScreenDirection.LEFT)
        self._drive_to_completion(panel)

        # Solved size (100 equivalent ms, same math as the first test above) exceeds the cap
        # (60) -- clamped down, not refused, same philosophy as _on_nudge_clicked's own cap.
        assert pulse_mount.equivalent_ms_log == [(MountAxis.AXIS1, AxisDirection.POSITIVE, 60)]
        assert "safety-capped" in panel._result_label.text()
        panel.stop()

    def test_screen_move_never_captures_or_measures_an_after_frame(self, qapp: object) -> None:
        """Issue #31 Phase E's own concrete regression guard: a
        screen-relative click must never invoke the stability-verified
        (or any) frame wait after its pulse completes -- see
        `_on_screen_move_clicked`'s own docstring for why."""
        pulse_mount = _EqMsMount()
        panel = self._panel(mount=pulse_mount)
        panel._connect_button.setChecked(True)
        panel._calibration["left"] = self._matrix()
        panel._update_buttons_enabled()
        wait_calls = 0

        def counting_wait(_reference: float, _timeout: float) -> FrameAcquisitionResult:
            nonlocal wait_calls
            wait_calls += 1
            return _ok_result(np.zeros((10, 10), dtype=np.float32))

        panel._wait_for_left_frame = counting_wait
        panel._wait_for_right_frame = counting_wait

        panel._on_screen_move_clicked("left", ScreenDirection.LEFT)
        self._drive_to_completion(panel)

        assert wait_calls == 0
        assert panel.diagnostic_stability_evidence() == {}
        assert "done" in panel._result_label.text()
        panel.stop()

    def test_screen_move_reports_a_pulse_rejection(self, qapp: object) -> None:
        # Clicking Connect below calls this same pulse_mount's own
        # .connect() (MountTestMovePanel._on_toggle_connect), so a merely
        # *unconnected* mount can't simulate a rejected move here -- the
        # mount refuses every angular move instead (S6.8d).
        pulse_mount = _EqMsMount(refuse_angular="mount rejected the motion command")
        panel = MountTestMovePanel(
            pulse_mount,
            mount_park=FakeMountPark(start_parked=True),
            get_left_frame=lambda: np.zeros((100, 200), dtype=np.float32),
            get_right_frame=lambda: np.zeros((100, 200), dtype=np.float32),
        )
        panel._connect_button.setChecked(True)
        panel._calibration["left"] = self._matrix()
        panel._update_buttons_enabled()

        panel._on_screen_move_clicked("left", ScreenDirection.LEFT)
        self._drive_to_completion(panel)

        assert "Move failed" in panel._result_label.text()


class TestFineCollimationWiring:
    """Issue #21: FineCollimationPanel wiring — full behavior (a real
    end-to-end run, AC 7.1/7.2 rendering) is covered directly in
    test_fine_collimation_panel.py/test_fine_collimation_controller.py
    (see that module's own docstring on why panel-level logic is tested
    directly rather than via a full MainWindow); this just confirms the
    panel constructs with sensible defaults and is wired into
    diagnostics/shutdown like every other panel."""

    def test_panel_constructs_with_sensible_defaults(self, qapp: object) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])

        assert window._fine_collimation_panel._get_frame == window._left_panel.latest_mono_frame
        assert window._fine_collimation_panel._optical_config == OpticalConfig()

    def test_a_supplied_optical_config_is_passed_through(self, qapp: object) -> None:
        config = OpticalConfig(focal_ratio=10.0, wavelength_nm=550.0, pixel_size_um=5.0)
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], optical_config=config
        )

        assert window._fine_collimation_panel._optical_config == config

    def test_diagnostic_context_includes_fine_collimation_state(self, qapp: object) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])

        context = window._diagnostic_context()

        assert "fine_collimation" in context
        assert context["fine_collimation"]["running"] is False

    def test_closing_the_window_stops_the_fine_collimation_panel(self, qapp: object) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])

        window.close()

        assert not window._fine_collimation_panel._poll_timer.isActive()


class TestArtificialStarTargetMode:
    """Issue #39: an explicit natural/artificial target mode, visible in
    both rough and fine collimation, plus guide-assisted reacquisition
    that fails explicitly (never silently) when its inputs are missing."""

    def test_selecting_artificial_star_labels_the_rough_panel_and_diagnostics(
        self, qapp: object
    ) -> None:
        from collimation_tool.domain.target_mode import CollimationTargetMode

        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        assert window._diagnostic_context()["target_mode"] == "natural_star"

        window._fine_collimation_panel.set_target_mode(CollimationTargetMode.ARTIFICIAL_STAR)

        assert window._left_panel._target_mode_label == "Artificial star"
        assert window._diagnostic_context()["target_mode"] == "artificial_star"

    def test_the_rough_recommendation_text_names_the_target_mode(self, qapp: object) -> None:
        from collimation_tool.domain.target_mode import CollimationTargetMode

        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        window._fine_collimation_panel.set_target_mode(CollimationTargetMode.ARTIFICIAL_STAR)
        panel = window._left_panel
        panel._start_button.setChecked(True)
        text = ""
        try:
            panel._poll_frame()
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and "Artificial star" not in text:
                time.sleep(0.02)
                panel._poll_frame()
                text = panel._recommendation_label.text()
        finally:
            panel._start_button.setChecked(False)

        assert "Artificial star" in text

    def test_reacquisition_without_a_registration_fails_explicitly(self, qapp: object) -> None:
        from collimation_tool.application.star_acquisition import (
            AcquisitionStatus,
            FocusedStarAcquisition,
        )

        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])

        result = window._reacquire_via_guide(FocusedStarAcquisition(roi_size=(16, 12)), None)

        assert result.status is AcquisitionStatus.LOST
        assert result.failure_reason == "no_registration"

    def test_reacquisition_without_a_guide_calibration_fails_explicitly(
        self, qapp: object
    ) -> None:
        from astrotool_core.registration.result import RegistrationMethod, RegistrationStatus
        from collimation_tool.application.star_acquisition import (
            AcquisitionStatus,
            FocusedStarAcquisition,
        )

        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        window._last_prior_a = OpticalPrior(
            name="main", sensor_width_px=100, sensor_height_px=80, pixel_scale_arcsec=1.0
        )
        window._last_calibration_result = CrossCameraRegistrationResult(
            method=RegistrationMethod.ARTIFICIAL_STAR, status=RegistrationStatus.OK_OVERLAP,
            rotation_deg=0.0, scale=1.0,
            polygon_a_in_b=((0.0, 0.0), (100.0, 0.0), (100.0, 80.0), (0.0, 80.0)),
            confidence=1.0,
        )

        result = window._reacquire_via_guide(FocusedStarAcquisition(roi_size=(16, 12)), None)

        assert result.status is AcquisitionStatus.LOST
        assert result.failure_reason == "no_guide_calibration"

    def test_reacquisition_reads_the_guide_matrix_in_the_configured_center_rate(
        self, qapp: object, tmp_path: Path
    ) -> None:
        """S6.0b: on an angular-only mount Mount Align stores the Guide matrix in equivalent ms
        at the CONFIGURED `calibration_center_rate_x`; the real wiring hands that same loaded
        value (not a default) to the reacquisition."""
        from astrotool_core.registration.result import RegistrationMethod, RegistrationStatus
        from collimation_tool.application.star_acquisition import (
            AcquisitionResult,
            AcquisitionStatus,
        )

        config = tmp_path / "config.toml"
        config.write_text("[mount_alignment]\ncalibration_center_rate_x = 16.0\n")
        window = MainWindow(
            _donut_camera((0.0, 0.0)), device_lister=lambda: [], camera_settings_path=config
        )
        window._last_prior_a = OpticalPrior(
            name="main", sensor_width_px=100, sensor_height_px=80, pixel_scale_arcsec=1.0
        )
        window._last_calibration_result = CrossCameraRegistrationResult(
            method=RegistrationMethod.ARTIFICIAL_STAR, status=RegistrationStatus.OK_OVERLAP,
            rotation_deg=0.0, scale=1.0,
            polygon_a_in_b=((0.0, 0.0), (100.0, 0.0), (100.0, 80.0), (0.0, 80.0)),
            confidence=1.0,
        )
        matrix = CalibrationMatrix(
            responses={
                (axis, direction): AxisResponse(axis, direction, 1000, 10.0, 0.0, 0.01)
                for axis in MountAxis
                for direction in AxisDirection
            }
        )
        window._test_move_panel._calibration["right"] = matrix
        calls: list[dict[str, object]] = []

        class _RecordingAcquisition:
            def attempt_guide_reacquisition(
                self, _get_frame: object, **kwargs: object
            ) -> AcquisitionResult:
                calls.append(kwargs)
                return AcquisitionResult(AcquisitionStatus.SEARCHING_GUIDE, None, None)

        window._reacquire_via_guide(_RecordingAcquisition(), None)  # type: ignore[arg-type]

        assert len(calls) == 1
        assert calls[0]["center_rate_x"] == 16.0
        assert calls[0]["guide_calibration"] is matrix
        assert calls[0]["mount"] is window._pulse_mount

    def test_reacquisition_gets_the_global_mode_a_tracking_reader_and_fresh_frames(
        self, qapp: object
    ) -> None:
        """S6.0d: the motion decision is fed from the mode's single owner (the enforcer), a
        fresh tracking reading of the mount, and the Guide panel's settled-frame wait."""
        from astrotool_core.mount.operating_mode import OperatingMode
        from astrotool_core.registration.result import RegistrationMethod, RegistrationStatus
        from astrotool_core.testing import FakeMountPark
        from collimation_tool.application.star_acquisition import (
            AcquisitionResult,
            AcquisitionStatus,
        )

        park = FakeMountPark(start_parked=False)
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [], mount=park)
        window._tracking_enforcer.set_mode(OperatingMode.ASTRONOMICAL)
        park.start_tracking()
        window._last_prior_a = OpticalPrior(
            name="main", sensor_width_px=100, sensor_height_px=80, pixel_scale_arcsec=1.0
        )
        window._last_calibration_result = CrossCameraRegistrationResult(
            method=RegistrationMethod.ARTIFICIAL_STAR, status=RegistrationStatus.OK_OVERLAP,
            rotation_deg=0.0, scale=1.0,
            polygon_a_in_b=((0.0, 0.0), (100.0, 0.0), (100.0, 80.0), (0.0, 80.0)),
            confidence=1.0,
        )
        calls: list[dict[str, object]] = []

        class _RecordingAcquisition:
            def attempt_guide_reacquisition(
                self, _get_frame: object, **kwargs: object
            ) -> AcquisitionResult:
                calls.append(kwargs)
                return AcquisitionResult(AcquisitionStatus.SEARCHING_GUIDE, None, None)

        window._reacquire_via_guide(_RecordingAcquisition(), None)  # type: ignore[arg-type]

        assert calls[0]["operating_mode"] is OperatingMode.ASTRONOMICAL
        current_mode = calls[0]["current_operating_mode"]
        assert callable(current_mode) and current_mode() is OperatingMode.ASTRONOMICAL
        tracking_state = calls[0]["tracking_state"]
        assert callable(tracking_state) and tracking_state() is True
        assert calls[0]["wait_guide_frame_after"] == window._right_panel.wait_for_frame_after
        # No Mount Align matrix: still called -- only the angular path needs one.
        assert calls[0]["guide_calibration"] is None
        window._tracking_enforcer.set_mode(OperatingMode.TERRESTRIAL)
        assert current_mode() is OperatingMode.TERRESTRIAL  # re-read, never a snapshot


class TestArtificialStarAutofocusWiring:
    """Issue #33 (artificial star): autofocus infers its mode from the #39
    target mode and may lower Main's exposure through a thread-safe request."""

    def test_selecting_the_artificial_star_target_selects_artificial_star_autofocus(
        self, qapp: object
    ) -> None:
        from collimation_tool.application.autofocus_controller import AutofocusMode
        from collimation_tool.domain.target_mode import CollimationTargetMode

        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        # #48/M04: no local Star choice -- the default global mode (Terrestrial) selects it
        assert window._focuser_panel._autofocus_mode() is AutofocusMode.TERRESTRIAL

        window._fine_collimation_panel.set_target_mode(CollimationTargetMode.ARTIFICIAL_STAR)
        assert window._focuser_panel._af_artificial_button.isChecked()
        assert window._focuser_panel._autofocus_mode() is AutofocusMode.ARTIFICIAL_STAR

        window._fine_collimation_panel.set_target_mode(CollimationTargetMode.NATURAL_STAR)
        assert window._focuser_panel._autofocus_mode() is AutofocusMode.TERRESTRIAL

    def test_the_focuser_panel_gets_an_exposure_control_bound_to_the_main_camera(
        self, qapp: object
    ) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])

        control = window._focuser_panel._exposure_control

        assert control is not None
        window._left_panel.apply_exposure_gain(50.0, 120)
        exposure_ms, gain = control.get()
        assert exposure_ms == window._left_panel._exposure_spin.value()
        assert gain == window._left_panel._gain_spin.value()

    def test_apply_exposure_gain_sets_the_spin_boxes_within_camera_limits(
        self, qapp: object
    ) -> None:
        window = MainWindow(_donut_camera((0.0, 0.0)), device_lister=lambda: [])
        panel = window._left_panel
        low = panel._exposure_spin.minimum()

        panel.apply_exposure_gain(low / 10.0, 100)  # below the camera's floor

        assert panel._exposure_spin.value() == low  # clamped, not below the limit
