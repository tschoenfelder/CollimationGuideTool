"""Operator request (2026-11-18): on a mount with angular moves the RA/Dec buttons move FIXED
angles on the sky -- Small 1, Medium 5, Large 25 degrees (2026-12-02; it was 20) -- whatever
the camera optics or calibration. A 25 degree step exceeds OnStepAdapter's 15 degree
single-move bound, so the
production `OnStepMountPulseAdapter` runs it as equal parts."""

from __future__ import annotations

import pytest
from astrotool_core.config import MountAlignmentSettings
from astrotool_core.mount import AxisDirection, MountAxis
from collimation_tool.application.mount_align_plan import MovementSize
from collimation_tool.application.mount_align_positioning import nudge_angle_arcsec
from test_mount_align_real_onstep_adapter import _drain, _Rig


@pytest.fixture
def rig() -> _Rig:
    return _Rig()


def _dec_degrees(rig: _Rig) -> list[float]:
    return [deg for axis, deg in rig.client.axis_move_calls if axis == "dec"]


def test_the_default_step_angles_are_1_5_and_25_degrees() -> None:
    settings = MountAlignmentSettings()
    assert settings.nudge_fixed_angles is True
    # Operator (2026-11-23): a 0.1 deg step under the 1 deg one; screen pads keep their own shares.
    assert [nudge_angle_arcsec(settings, size) / 3600.0 for size in (
        MovementSize.TINY, MovementSize.SMALL, MovementSize.MEDIUM, MovementSize.LARGE,
    )] == [0.1, 1.0, 5.0, 25.0]


@pytest.mark.parametrize(("size", "parts"), [("SMALL", [1.0]), ("MEDIUM", [5.0])])
def test_small_and_medium_dec_steps_are_one_move(
    qapp: object, rig: _Rig, size: str, parts: list[float]
) -> None:
    panel = rig.panel()
    panel._size_buttons[MovementSize[size]].setChecked(True)
    panel._on_nudge_clicked("left", MountAxis.AXIS2, AxisDirection.POSITIVE)
    _drain(panel)
    assert _dec_degrees(rig) == [pytest.approx(deg) for deg in parts], panel._result_label.text()
    panel.stop()


def test_a_large_dec_step_is_one_25_degree_move(qapp: object, rig: _Rig) -> None:
    """OnStepAdapter 0.7.17 runs a finite move of up to 45 degrees (field capture 2eb2a5cb:
    two 10 degree parts doubled the time of a 20 degree step; Large is 25 since 2026-12-02)."""
    panel = rig.panel()  # the rig selects Large
    panel._on_nudge_clicked("right", MountAxis.AXIS2, AxisDirection.NEGATIVE)
    _drain(panel)
    assert _dec_degrees(rig) == [pytest.approx(-25.0)], panel._result_label.text()
    panel.stop()


def test_a_large_ra_step_turns_the_ra_axis_20_degrees_at_any_dec(qapp: object, rig: _Rig) -> None:
    """Operator (2026-11-18, diag fd84c75f): the fixed 1/5/20 degree buttons turn the axis
    itself -- at Dec 71.9 a 20 degree step "on the sky" needed a 64 degree RA-axis turn and was
    refused. One move, 25 degrees (Large) of RA axis, whatever the Dec."""
    panel = rig.panel()
    panel._on_nudge_clicked("left", MountAxis.AXIS2, AxisDirection.POSITIVE)  # Dec first
    _drain(panel)
    rig.client.axis_move_calls.clear()
    rig.client.axis_move_decs.clear()
    rig.client.dec_deg = 71.9
    panel._on_nudge_clicked("left", MountAxis.AXIS1, AxisDirection.POSITIVE)
    _drain(panel)
    ra = [(axis, deg) for axis, deg in rig.client.axis_move_calls if axis == "ra"]
    assert [deg for _a, deg in ra] == [pytest.approx(25.0)], panel._result_label.text()
    panel.stop()


def test_a_fixed_step_waits_no_extra_settle_time(
    qapp: object, rig: _Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Operator (2026-11-18 21:00): a Small step took too long until the buttons were free
    again. OnStepAdapter returns only once the axis is at rest; a fixed (positioning) step adds
    no `settle_ms` on top."""
    import dataclasses

    from collimation_tool.application.mount_align_motion import submit_axis_move
    from collimation_tool.ui import mount_test_move_panel

    calls: list[dict[str, object]] = []

    def spy(*args: object, **kwargs: object) -> bool:
        calls.append(kwargs)
        return bool(submit_axis_move(*args, **kwargs))  # type: ignore[arg-type]

    monkeypatch.setattr(mount_test_move_panel, "submit_axis_move", spy)
    panel = rig.panel()
    panel._settings = dataclasses.replace(panel._settings, settle_ms=1000)  # the default
    panel._size_buttons[MovementSize.SMALL].setChecked(True)
    panel._on_nudge_clicked("left", MountAxis.AXIS2, AxisDirection.POSITIVE)
    _drain(panel)
    assert calls and calls[0]["settle_ms"] == 0 and calls[0]["axis_angle"] is True
    panel.stop()


def test_the_move_size_buttons_show_their_angles(qapp: object, rig: _Rig) -> None:
    """Operator (2026-11-22): the Move size buttons read only their angle ("1°", "5°", "25°");
    the screen-move share has its own mark on each camera's screen pad."""
    from astrotool_core.config import MountAlignmentSettings
    from collimation_tool.ui.mount_test_move_panel import _SIZE_BUTTONS

    panel = rig.panel()
    panel._settings = MountAlignmentSettings()  # the defaults, not the test rig's pinned steps
    labels = [panel._size_label(label, size) for label, size in _SIZE_BUTTONS]
    assert labels == ["0.1°", "1°", "5°", "25°"]
    panel.stop()


def test_calibration_caps_a_long_guide_exposure_and_restores_it(qapp: object) -> None:
    """Field diag 1c3e2dc7 (2026-11-21): a 2 s guide exposure could not be confirmed to start
    after the calibration request. A calibration runs with exposures capped, then restores."""
    from types import SimpleNamespace

    from collimation_tool.ui.camera_panel import CameraPanel
    from PySide6.QtWidgets import QDoubleSpinBox, QSpinBox

    spin = QDoubleSpinBox()
    spin.setRange(0.1, 1_000_000.0)
    spin.setValue(2000.0)
    gain = QSpinBox()
    gain.setRange(100, 15000)
    gain.setValue(403)  # the rig's normal gain: under the cap, so only exposure changes here
    panel = SimpleNamespace(
        _exposure_spin=spin,
        _gain_spin=gain,
        _exposure_before_calibration=None,
        _gain_before_calibration=None,
        CALIBRATION_MAX_EXPOSURE_MS=CameraPanel.CALIBRATION_MAX_EXPOSURE_MS,
        CALIBRATION_MAX_GAIN=CameraPanel.CALIBRATION_MAX_GAIN,
    )
    CameraPanel.set_calibration_exposure_cap(panel, True)  # type: ignore[arg-type]
    assert spin.value() == CameraPanel.CALIBRATION_MAX_EXPOSURE_MS
    CameraPanel.set_calibration_exposure_cap(panel, False)  # type: ignore[arg-type]
    assert spin.value() == 2000.0
    spin.setValue(100.0)  # a short exposure is never lengthened, and nothing is restored
    CameraPanel.set_calibration_exposure_cap(panel, True)  # type: ignore[arg-type]
    CameraPanel.set_calibration_exposure_cap(panel, False)  # type: ignore[arg-type]
    assert spin.value() == 100.0


def test_calibration_caps_a_high_guide_gain_and_restores_it(qapp: object) -> None:
    """Field bundle 1a64be4d (2026-11-23): auto-exposure had raised the guide gain to 3803, and
    even a short exposure clipped the frames. A calibration caps gain too, then restores it."""
    from types import SimpleNamespace

    from collimation_tool.ui.camera_panel import CameraPanel
    from PySide6.QtWidgets import QDoubleSpinBox, QSpinBox

    exposure = QDoubleSpinBox()
    exposure.setRange(0.1, 1_000_000.0)
    exposure.setValue(500.0)  # already short: only gain is capped here
    gain = QSpinBox()
    gain.setRange(100, 15000)
    gain.setValue(3803)
    panel = SimpleNamespace(
        _exposure_spin=exposure,
        _gain_spin=gain,
        _exposure_before_calibration=None,
        _gain_before_calibration=None,
        CALIBRATION_MAX_EXPOSURE_MS=CameraPanel.CALIBRATION_MAX_EXPOSURE_MS,
        CALIBRATION_MAX_GAIN=CameraPanel.CALIBRATION_MAX_GAIN,
    )
    CameraPanel.set_calibration_exposure_cap(panel, True)  # type: ignore[arg-type]
    assert gain.value() == CameraPanel.CALIBRATION_MAX_GAIN
    CameraPanel.set_calibration_exposure_cap(panel, False)  # type: ignore[arg-type]
    assert gain.value() == 3803
    gain.setValue(403)  # the rig's normal gain is already below the cap: never raised
    CameraPanel.set_calibration_exposure_cap(panel, True)  # type: ignore[arg-type]
    CameraPanel.set_calibration_exposure_cap(panel, False)  # type: ignore[arg-type]
    assert gain.value() == 403


def test_a_calibration_abort_reports_the_failure_for_a_diagnostics_bundle(
    qapp: object, rig: _Rig
) -> None:
    """Field bundles (2026-11-24): a failed calibration must capture its own diagnostics bundle,
    with the recent frames, so the failure can be tested locally. The abort reports its message."""
    from astrotool_core.mount import MountAxis

    panel = rig.panel()
    reported: list[str] = []
    panel._on_calibration_failed = reported.append
    panel._abort_calibration("no frame available before pulsing", axis=MountAxis.AXIS1)

    assert reported == ["no frame available before pulsing"]
    panel.stop()


def test_the_program_starts_on_the_5_degree_step(qapp: object, rig: _Rig) -> None:
    """Operator (2026-12-02): after program start the move size is 5 degrees, not the large one."""
    panel = rig.panel(size=None)

    assert panel._selected_size() is MovementSize.MEDIUM
    panel.stop()
