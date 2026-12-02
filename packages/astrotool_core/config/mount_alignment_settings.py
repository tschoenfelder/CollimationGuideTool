"""Mount-alignment feature settings ("Run Calibration" + the per-camera
direction pads in `MountTestMovePanel`).

Requested directly: the calibration move sizing and each direction
button's target nudge size should be fixed constants, not a runtime UI
control, but sourced from config rather than hardcoded in the panel — so a
rig-specific value can be tuned (e.g. a gentler nudge) by editing
`~/.CollimationGuideTool/config.toml` directly, without a code change.

S6.8d (R9): the timed-move settings `pulse_ms`, `rate_preset`,
`calibration_rate_preset` and `max_nudge_pulse_ms` are gone (no Mount Align move is timed any
more). An existing config.toml that still has them keeps loading: each is ignored with one
warning naming it (`REMOVED_KEYS`; migration note in install.md). The nudge safety cap is the
explicit angle `max_nudge_arcsec` (F11).

Written to (read from, never written by this app — there is deliberately no
UI to change these) the `[mount_alignment]` table in the same shared
`~/.CollimationGuideTool/config.toml` as `camera_settings.py`'s
`[cameras.<panel_name>]` tables. Same hand-rolled-`tomllib`-read, same
"missing file/table/malformed value -> defaults, never an error" tolerance
as that module — see its docstring for why a dependency isn't warranted
here either.
"""

from __future__ import annotations

import logging
import math
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from astrotool_core.config import paths

#: Compatibility alias of `paths.DEFAULT_OWN_CONFIG_PATH`; the loader
#: resolves the owner at call time (#55 D03).
DEFAULT_CONFIG_PATH = paths.DEFAULT_OWN_CONFIG_PATH

_log = logging.getLogger(__name__)

#: S6.8d (R9): `[mount_alignment]` keys of the deleted timed path. Still accepted in an old
#: config.toml -- ignored, one warning naming each (see install.md "Config migration notes").
REMOVED_KEYS: tuple[str, ...] = (
    "pulse_ms",
    "rate_preset",
    "calibration_rate_preset",
    "max_nudge_pulse_ms",
)

#: Issue #46: calibration moves are sized to a share of the frame (not a fixed
#: move), capped and never below a minimum -- see astrotool_core.mount.movement_sizing.
#: S6.9 (#55 D08): the ONE owner -- `SizingPolicy.target_fraction` defaults to it.
#: Operator (2026-11-24, bundle 7e6c0067): at 25% the before/after frames no longer overlapped
#: enough for the terrestrial correlation; halved to 12.5%.
DEFAULT_CALIBRATION_TARGET_FRACTION = 0.125
#: The unit of an angular calibration's equivalent durations, and the seed of its first move:
#: the controller's centering rate as a multiple of sidereal (`equivalent_duration`). ONLY a
#: seed -- the measured displacement is authoritative.
_DEFAULT_CALIBRATION_CENTER_RATE_X = 8.0
#: S6.8b: the ASSUMED guide rate (x sidereal) that sizes the first, uncalibrated guide-pulse
#: move of Astronomical Mount Align (calibration seed, uncalibrated nudge). OnStepAdapter 0.5.0
#: does not expose the controller's guide rate, so this is an explicit assumption -- shown as
#: such, never as calibrated, and replaced by the measured response. 1.0x: the supervised
#: 2026-10-06 rig check (OnStepAdapter 0.5.0 README) measured ~1x sidereal; a seed that is too
#: HIGH only makes the first move smaller (the probe then grows it), so the higher value is used.
_DEFAULT_GUIDE_RATE_SEED_X = 1.0
_DEFAULT_MAX_CALIBRATION_PULSE_MS = 3000
_DEFAULT_MIN_CALIBRATION_PULSE_MS = 200
#: Real request: nudges should move a large, decisive distance for rough
#: alignment ("the buttons should move half a window in the direction
#: specified"), not a small fixed pixel count -- a future "slow down
#: near target" fine-adjustment mode is explicitly deferred, not this.
#: Fraction of *this camera's own* frame width, used uniformly for
#: RA+/RA-/Dec+/Dec- alike (see MountTestMovePanel._on_nudge_clicked's
#: own docstring for why it has to be a fraction of the actual frame,
#: not a fixed pixel count, given Main and Guide have very different
#: resolutions).
_DEFAULT_NUDGE_TARGET_FRACTION = 0.5
#: Field report b977fe85 (2026-11-17): "even on Large the movement has been minor" -- the shared
#: Move size selector only reached the screen-move pad, never the RA/Dec buttons. It now picks
#: the RA/Dec nudge too: Large is `nudge_target_fraction` (the half window above), Medium and
#: Small are fractions of the clicked camera's frame width too: half and a fifth of Large
#: (25% and 10% by default).
_DEFAULT_NUDGE_SMALL_FRACTION = _DEFAULT_NUDGE_TARGET_FRACTION / 5
#: Operator request (2026-11-18): on a mount with angular moves (Terrestrial mode) the RA/Dec
#: buttons turn the axis by FIXED angles -- Small 1, Medium 5, Large 25 degrees (was 20 until
#: 2026-12-02) -- independent
#: of camera optics or calibration and not limited by `max_nudge_arcsec` (which still caps
#: frame-relative screen moves and guide pulses). OnStepAdapter (>= 0.7.17) runs each as one
#: move; OnStepMountPulseAdapter would split one beyond its single-move bound into equal parts.
_DEFAULT_NUDGE_TINY_DEG = 0.1  # operator (2026-11-23): a finer RA/Dec step under the 1 deg one
_DEFAULT_NUDGE_SMALL_DEG = 1.0
_DEFAULT_NUDGE_MEDIUM_DEG = 5.0
_DEFAULT_NUDGE_LARGE_DEG = 25.0
_DEFAULT_NUDGE_MEDIUM_FRACTION = _DEFAULT_NUDGE_TARGET_FRACTION / 2
#: Real report: "calibration doesn't wait for mount to be stabilized" --
#: MountTestMoveRunner used to capture the "after" frame the instant
#: pulse_axis() confirmed the motion switch back off, with no allowance
#: for mechanical settle (backlash/vibration damping out) between the
#: motor physically stopping and the mount actually being at rest. See
#: MountTestMoveRunner's own docstring for where this is applied.
#: Real follow-up request: "if the calibration runs for x ms, ... take a
#: frame after x + 1 sec ... for the telescope to stop" -- raised from
#: the original 300ms guess to a full second.
_DEFAULT_SETTLE_MS = 1000
#: Real report: "still 2-3 frames are shown showing movement" after a
#: pulse -- a single frame delivered past the pulse-completion reference
#: isn't strong enough evidence the mount has actually finished
#: mechanically settling (residual vibration/backlash damping out can
#: outlast settle_ms above and the very first fresh-delivered frame
#: both). User's own recipe: "check on mount being stopped first, grant
#: the 500ms and take frame then only" -- see
#: MountTestMovePanel._capture_both's own docstring for where this is
#: applied: once the stream first confirms it's caught up past the
#: pulse, wait this much *again*, then take the frame actually used for
#: measurement from *that* point on, not the first barely-fresh one.
_DEFAULT_FRAME_SETTLE_MS = 500
#: F11 (S6.8d): the farthest one nudge / screen-move step may move, as an angle (single owner;
#: `mount_align_positioning.nudge_cap_arcsec` reads it, and the guide-pulse cap converts it).
#: The default is numerically today's former derived cap: `max_nudge_pulse_ms` 3000 ms at the
#: nudge `rate_preset` "7" (48 x sidereal 15.041"/s) = 3000 * (48.0 * 15.041) / 1000.0
#: = 2165.904" -- behaviour-neutral (pinned by test_mount_alignment_settings). History of the
#: cap (it was a duration then), kept for the reasons it exists:
#:
#: Real report (diagnostic de295656): "Guide showing buttons, but
#: movement far too much" -- the pulse duration solved from a click's own
#: calibrated rate had no cap at all, linearly extrapolating from the
#: pulse_ms-long calibration rate out to whatever duration a nudge's
#: target displacement needs. For an axis with a slow calibrated rate
#: (Guide's own AXIS2 that run: 13px per 500ms), a half-window target
#: solved to 20+ real seconds -- silently clamped down to
#: the then INDI pulse adapter's own hardware ceiling (9999ms) with no warning,
#: and even *that* clamped pulse produced far more real motion than the
#: short calibration pulse's rate predicted (extrapolating a rate that
#: far out isn't reliable on real hardware -- acceleration ramp-up
#: dominates a short pulse's own average rate). The target itself
#: (nudge_target_fraction of the frame) is already known before any
#: duration math runs, so an unreasonably long solved pulse is
#: detectable before ever starting the move, not only after the
#: driver-level clamp already silently changed what got sent.
#:
#: Real report, diagnostic 6cb859d2 (Guide's own AXIS2 hit this same
#: 13px-per-500ms case again): exceeding this cap used to refuse the
#: whole move outright, with the shown message itself suggesting
#: "...click again for a smaller step" -- but nothing about clicking the
#: same button again produced a smaller step (nudge_target_fraction is
#: fixed, so a second click solved for the identical target and hit the
#: identical refusal every time). `MountTestMovePanel._on_nudge_clicked`
#: now clamps the solved duration down to this cap instead, moving as far
#: as safely possible this click -- clicking again genuinely continues
#: toward the original target. Independently tunable like every other
#: setting here; needing several clicks to reach one target is itself a
#: signal that axis's calibrated rate is unreliably slow -- consider Run
#: Calibration again instead of raising this cap.
_DEFAULT_MAX_NUDGE_ARCSEC = 2165.904
#: Issue #30: the largest consecutive-frame displacement (px) still treated
#: as "stable enough to measure" -- see `astrotool_core.acquisition.
#: image_stability.check_image_stability`'s own tolerance_px parameter,
#: which this feeds directly. A starting value, not yet live-verified: sits
#: inside the one piece of real evidence gathered so far
#: (local_test_data/28_corpus/stationary/, captured 2026-09-11) -- Guide
#: read an exact (0,0) across all 45 real stationary pairs, Main showed
#: 0-5px of real outdoor-daytime environmental drift while genuinely
#: mount-untouched. Tight enough to catch real instability, loose enough
#: not to misclassify Main's own baseline noise as unstable forever. Needs
#: tuning against a live "Run Calibration" attempt before being trusted,
#: same as every other real-hardware-facing constant in this module.
_DEFAULT_STABILITY_TOLERANCE_PX = 3.0
#: S6.9 (#55 D07): the ONE owner of the stability-window defaults --
#: `acquisition.motion_aware_acquisition.acquire_verified_frame(s)` default to them.
DEFAULT_STABILITY_SAMPLE_COUNT = 3
DEFAULT_STABILITY_SAMPLE_INTERVAL_S = 0.2
#: Issue #30 open question #4 ("max allowed wait for stability, bounded,
#: cancellable"). Large enough to cover frame_settle_ms (1s default) plus
#: several stability-window retries at typical short exposures; small
#: enough that a genuinely wind-disturbed session fails explicitly within
#: single-digit seconds instead of hanging the whole calibration sequence.
#: A starting value, not yet live-verified -- see stability_tolerance_px's
#: own docstring for the same caveat.
_DEFAULT_STABILITY_TIMEOUT_S = 8.0
#: Issue #31's own suggested frame-relative movement sizes for the
#: per-camera screen-relative ←→↑↓ controls, once a valid response model
#: exists ("Small ≈ 1% of this camera's frame, Medium ≈ 5%, Large ≈
#: 20%") -- operator (2026-11-21): start with 1, 5 and 20 % of the screen width, and never more
#: than `MAX_SCREEN_MOVE_SHARE` (25 %) of the visible field. These were the issue's own
#: suggested percentages (5/15/30), not
#: yet tuned against a live rig, same caveat as every other real-
#: hardware-facing constant in this module. Deliberately a fraction of
#: *this camera's own* frame width (mirrors `nudge_target_fraction`'s own
#: reasoning), not a fixed pixel count -- Main and Guide have very
#: different resolutions.
_DEFAULT_SCREEN_MOVE_SMALL_FRACTION = 0.01
_DEFAULT_SCREEN_MOVE_MEDIUM_FRACTION = 0.05
_DEFAULT_SCREEN_MOVE_LARGE_FRACTION = 0.20
#: No screen move may exceed this share of the visible field (operator, 2026-11-21).
MAX_SCREEN_MOVE_SHARE = 0.25


@dataclass(frozen=True)
class MountAlignmentSettings:
    """`nudge_target_fraction` is the displacement a single
    RA+/RA-/Dec+/Dec- direction-pad click aims for, as a fraction of the
    clicked camera's own frame width, used the same way for either axis
    (see `MountTestMovePanel._on_nudge_clicked`'s own docstring for why a
    direct single-axis move has no natural "which screen dimension" the
    way an earlier composed screen-relative move did); the click's own
    calibrated rate for that one axis (`AxisResponse.magnitude_px /
    duration_ms`) solves the pulse duration that should produce it.
    `settle_ms` is how long MountTestMoveRunner waits after a pulse
    physically stops before reporting done -- see that module's own
    docstring. `frame_settle_ms` is a *second*, camera-side buffer on top
    of that: how long MountTestMovePanel waits again, after the video
    stream first confirms it has caught up past the pulse, before
    actually taking the frame used for measurement -- see that panel's
    own `_capture_both` docstring. `max_nudge_arcsec` caps how far a
    single nudge step may move (an angle, F11) -- a solved move exceeding
    it is clamped down to land exactly on this cap rather than refused
    outright -- see that constant's own docstring.

    Issue #30, the deeper image-stability layer `_capture_both` verifies
    every before/after frame against (on top of `frame_settle_ms`'s own
    fixed buffer, which stays a lower bound, not proof of stability):
    `stability_tolerance_px` is the largest consecutive-frame displacement
    still treated as stable; `stability_sample_count` is how many
    consecutive frames must agree within that tolerance before a capture
    is accepted; `stability_sample_interval_s` is the wait between drawing
    each fresh sample in that window; `stability_timeout_s` bounds the
    whole wait so a genuinely wind-disturbed or never-settling session
    fails explicitly instead of hanging. See each constant's own
    docstring for the real evidence behind its starting value.

    Issue #31: `screen_move_small_fraction`/`_medium_fraction`/
    `_large_fraction` are the frame-relative movement sizes a per-camera
    screen-relative ←→↑↓ control offers once that camera has a valid,
    non-degenerate 4-direction response model -- each is a fraction of
    *that camera's own* frame width/height, mirroring
    `nudge_target_fraction`'s own reasoning. `max_nudge_arcsec` (above)
    doubles as these controls' own safety cap too -- no separate setting,
    same clamp-not-refuse philosophy `_on_nudge_clicked` already uses."""

    nudge_target_fraction: float = _DEFAULT_NUDGE_TARGET_FRACTION
    #: The RA/Dec nudge at Move size Small / Medium (Large = `nudge_target_fraction`).
    nudge_small_fraction: float = _DEFAULT_NUDGE_SMALL_FRACTION
    nudge_medium_fraction: float = _DEFAULT_NUDGE_MEDIUM_FRACTION
    #: The RA/Dec step at Move size Small / Medium / Large on a mount with angular moves
    #: (degrees of axis turn, also for RA at any Dec; operator request 2026-11-18, fd84c75f).
    nudge_tiny_deg: float = _DEFAULT_NUDGE_TINY_DEG
    nudge_small_deg: float = _DEFAULT_NUDGE_SMALL_DEG
    nudge_medium_deg: float = _DEFAULT_NUDGE_MEDIUM_DEG
    nudge_large_deg: float = _DEFAULT_NUDGE_LARGE_DEG
    #: True (default): those fixed angles; False: the former frame-relative RA/Dec nudge
    #: (`nudge_*_fraction` of the clicked camera's frame, capped by `max_nudge_arcsec`).
    nudge_fixed_angles: bool = True
    settle_ms: int = _DEFAULT_SETTLE_MS
    frame_settle_ms: int = _DEFAULT_FRAME_SETTLE_MS
    max_nudge_arcsec: float = _DEFAULT_MAX_NUDGE_ARCSEC
    stability_tolerance_px: float = _DEFAULT_STABILITY_TOLERANCE_PX
    stability_sample_count: int = DEFAULT_STABILITY_SAMPLE_COUNT
    stability_sample_interval_s: float = DEFAULT_STABILITY_SAMPLE_INTERVAL_S
    stability_timeout_s: float = _DEFAULT_STABILITY_TIMEOUT_S
    screen_move_small_fraction: float = _DEFAULT_SCREEN_MOVE_SMALL_FRACTION
    screen_move_medium_fraction: float = _DEFAULT_SCREEN_MOVE_MEDIUM_FRACTION
    screen_move_large_fraction: float = _DEFAULT_SCREEN_MOVE_LARGE_FRACTION
    #: Issue #46: adaptive calibration move sizing (only active when camera
    #: optics are known; otherwise the fixed fallback size applies).
    calibration_target_fraction: float = DEFAULT_CALIBRATION_TARGET_FRACTION
    calibration_center_rate_x: float = _DEFAULT_CALIBRATION_CENTER_RATE_X
    guide_rate_seed_x: float = _DEFAULT_GUIDE_RATE_SEED_X
    max_calibration_pulse_ms: int = _DEFAULT_MAX_CALIBRATION_PULSE_MS
    min_calibration_pulse_ms: int = _DEFAULT_MIN_CALIBRATION_PULSE_MS


def _read[T](table: dict[str, Any], key: str, default: T, convert: Callable[[Any], T]) -> T:
    """One `[mount_alignment]` value, converted; the default for a missing or
    malformed entry (same contract as every other field below)."""
    value = table.get(key)
    if value is None:
        return default
    try:
        return convert(value)
    except (TypeError, ValueError):
        return default


def _strict_bool(value: object) -> bool:
    """A TOML boolean; anything else is malformed (-> the default)."""
    if not isinstance(value, bool):
        raise TypeError(f"not a boolean: {value!r}")
    return value


def _positive_float(value: object) -> float:
    """A finite, positive float (a rate); anything else is malformed (-> the default)."""
    number = float(value)  # type: ignore[arg-type]  # malformed -> TypeError -> default
    if not (math.isfinite(number) and number > 0.0):
        raise ValueError(f"not a positive finite number: {value!r}")
    return number


def load_mount_alignment_settings(
    path: Path | str | None = None,
) -> MountAlignmentSettings:
    """Read the `[mount_alignment]` table, falling back to
    `MountAlignmentSettings()`'s defaults for a missing file, missing table,
    or any malformed/missing individual value -- a convenience override,
    never required state (same contract as `load_camera_settings`)."""
    defaults = MountAlignmentSettings()
    try:
        with Path(path if path is not None else paths.own_config_path()).open("rb") as f:
            data = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError):
        return defaults

    table = data.get("mount_alignment")
    if not isinstance(table, dict):
        return defaults

    for key in REMOVED_KEYS:
        if key in table:
            _log.warning(
                "[mount_alignment] %s is no longer used (S6.8d: Mount Align has no timed move) "
                "-- ignored; see install.md 'Config migration notes'",
                key,
            )

    try:
        nudge_target_fraction = float(
            table.get("nudge_target_fraction", defaults.nudge_target_fraction)
        )
    except (TypeError, ValueError):
        nudge_target_fraction = defaults.nudge_target_fraction

    try:
        settle_ms = int(table.get("settle_ms", defaults.settle_ms))
    except (TypeError, ValueError):
        settle_ms = defaults.settle_ms

    try:
        frame_settle_ms = int(table.get("frame_settle_ms", defaults.frame_settle_ms))
    except (TypeError, ValueError):
        frame_settle_ms = defaults.frame_settle_ms

    try:
        stability_tolerance_px = float(
            table.get("stability_tolerance_px", defaults.stability_tolerance_px)
        )
    except (TypeError, ValueError):
        stability_tolerance_px = defaults.stability_tolerance_px

    try:
        stability_sample_count = int(
            table.get("stability_sample_count", defaults.stability_sample_count)
        )
    except (TypeError, ValueError):
        stability_sample_count = defaults.stability_sample_count

    try:
        stability_sample_interval_s = float(
            table.get("stability_sample_interval_s", defaults.stability_sample_interval_s)
        )
    except (TypeError, ValueError):
        stability_sample_interval_s = defaults.stability_sample_interval_s

    try:
        stability_timeout_s = float(
            table.get("stability_timeout_s", defaults.stability_timeout_s)
        )
    except (TypeError, ValueError):
        stability_timeout_s = defaults.stability_timeout_s

    try:
        screen_move_small_fraction = float(
            table.get("screen_move_small_fraction", defaults.screen_move_small_fraction)
        )
    except (TypeError, ValueError):
        screen_move_small_fraction = defaults.screen_move_small_fraction

    try:
        screen_move_medium_fraction = float(
            table.get("screen_move_medium_fraction", defaults.screen_move_medium_fraction)
        )
    except (TypeError, ValueError):
        screen_move_medium_fraction = defaults.screen_move_medium_fraction

    try:
        screen_move_large_fraction = float(
            table.get("screen_move_large_fraction", defaults.screen_move_large_fraction)
        )
    except (TypeError, ValueError):
        screen_move_large_fraction = defaults.screen_move_large_fraction

    return MountAlignmentSettings(
        nudge_target_fraction=nudge_target_fraction,
        nudge_small_fraction=_read(
            table, "nudge_small_fraction", defaults.nudge_small_fraction, _positive_float
        ),
        nudge_medium_fraction=_read(
            table, "nudge_medium_fraction", defaults.nudge_medium_fraction, _positive_float
        ),
        nudge_tiny_deg=_read(table, "nudge_tiny_deg", defaults.nudge_tiny_deg, _positive_float),
        nudge_small_deg=_read(table, "nudge_small_deg", defaults.nudge_small_deg, _positive_float),
        nudge_medium_deg=_read(
            table, "nudge_medium_deg", defaults.nudge_medium_deg, _positive_float
        ),
        nudge_large_deg=_read(table, "nudge_large_deg", defaults.nudge_large_deg, _positive_float),
        nudge_fixed_angles=_read(
            table, "nudge_fixed_angles", defaults.nudge_fixed_angles, _strict_bool
        ),
        settle_ms=settle_ms,
        frame_settle_ms=frame_settle_ms,
        max_nudge_arcsec=_read(
            table, "max_nudge_arcsec", defaults.max_nudge_arcsec, _positive_float
        ),
        stability_tolerance_px=stability_tolerance_px,
        stability_sample_count=stability_sample_count,
        stability_sample_interval_s=stability_sample_interval_s,
        stability_timeout_s=stability_timeout_s,
        screen_move_small_fraction=screen_move_small_fraction,
        screen_move_medium_fraction=screen_move_medium_fraction,
        screen_move_large_fraction=screen_move_large_fraction,
        calibration_target_fraction=_read(
            table, "calibration_target_fraction", defaults.calibration_target_fraction, float
        ),
        calibration_center_rate_x=_read(
            table, "calibration_center_rate_x", defaults.calibration_center_rate_x, float
        ),
        guide_rate_seed_x=_read(
            table, "guide_rate_seed_x", defaults.guide_rate_seed_x, _positive_float
        ),
        max_calibration_pulse_ms=_read(
            table, "max_calibration_pulse_ms", defaults.max_calibration_pulse_ms, int
        ),
        min_calibration_pulse_ms=_read(
            table, "min_calibration_pulse_ms", defaults.min_calibration_pulse_ms, int
        ),
    )
