"""Bounded, metric-agnostic autofocus search — issue #33's own safety-
critical core. Reuses `focus_controller.FocusSearcher`'s proven *shape*
(symmetric two-direction probe -> coarse hill-climb -> backtrack to best
-> consistent-direction final approach) but is a new, independent class:
`FocusSearcher` itself stays byte-for-byte unchanged (its own 7 tests must
keep passing -- this project's own established convention is additive,
not refactor-in-place, for reviewed/tested code, see issue #31's
`axis_calibration.py` additions) since the two now differ enough in
contract (hard bounds, a full recorded curve, an explicit result-status
taxonomy, metric-direction-agnostic) that forcing a shared base would add
abstraction without payoff for a first version.

Unlike `FocusSearcher` (relative `move()` only, "never trusts absolute
focuser position"), this searcher commands `move_absolute()` for every
step -- `move()` returns no accept/reject signal at all
(`FocuserPort.move`'s own docstring), while `move_absolute()` does
(`FocuserMoveResult.accepted`), and issue #33 explicitly wants a real
"rejected focuser command aborts cleanly" test. Positions are still never
trusted from the *device's* own drifting absolute readback beyond the one
initial `get_position()` read that establishes `P0` -- every subsequent
position this class reasons about is the target it itself just commanded.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

from astrotool_core.focus.port import FocuserPort
from astrotool_core.focus.search_bounds import (
    DEFAULT_ENVELOPE_STEPS,
    FocuserSearchBounds,
    compute_search_bounds,
)
from astrotool_core.timing import SYSTEM_CLOCK, Clock

_log = logging.getLogger(__name__)

#: `failure_reason` of a search whose neighbours all read the same as its start (see
#: `report_flat`).
FLAT_CURVE = "flat_curve"
#: `failure_reason` of a sweep without a clear sharpness peak anywhere in its range.
NO_SHARPNESS_PEAK = "no_sharpness_peak"
#: A measurement below this confidence (too few tiles with real detail) says nothing about
#: where focus is: a search of such measurements only is flat whatever their values do.
_LOW_CONFIDENCE = 0.5
#: How long a recovery move waits for a stopped move to end before it commands the return.
_RECOVERY_IDLE_WAIT_S = 0.5
#: A sweep needs a best sample at least this many times the median to call it a peak.
_PEAK_OVER_MEDIAN = 1.5


class AutofocusStatus(Enum):
    """Issue #33's own "Result / confidence semantics" list. Not every
    member is necessarily produced by this searcher alone yet --
    `INSUFFICIENT_EVIDENCE`/`INCONSISTENT_CURVE`/`DEVICE_LIMIT_REACHED`
    are reserved for the mode-specific analyzers/controller layered on
    top (same "define the full taxonomy, only some members are produced
    yet" precedent as `RegistrationStatus.INSUFFICIENT_STARS`)."""

    SUCCESS = "success"
    CANCELLED = "cancelled"
    NO_USABLE_EVIDENCE = "no_usable_evidence"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    FOCUSER_UNAVAILABLE = "focuser_unavailable"
    MOVE_REJECTED = "move_rejected"
    FRAME_ACQUISITION_FAILED = "frame_acquisition_failed"
    BEST_AT_SEARCH_LIMIT = "best_at_search_limit"
    INCONSISTENT_CURVE = "inconsistent_curve"
    DEVICE_LIMIT_REACHED = "device_limit_reached"
    #: Issue #33 (artificial star): the start position was already the
    #: optimum -- a fresh validation frame matches the start within the
    #: improvement margin. Explicitly NOT `SUCCESS` (no improvement was
    #: made or claimed) and NOT a failure.
    ALREADY_FOCUSED = "already_focused"
    #: S6.3 (#52 L02): the run ended on an unexpected exception (a device or camera error
    #: that escaped); `failure_reason` names it. Produced by `AutofocusRunner`.
    ERROR = "error"


@dataclass(frozen=True)
class FocusSample:
    """One mode-analyzer measurement at the focuser's *current* position --
    `value` in whatever unit that mode uses (FWHM px for star mode,
    Tenengrad ratio for terrestrial), `confidence` in `[0, 1]`."""

    value: float
    confidence: float = 1.0


@dataclass(frozen=True)
class InvalidSample:
    """Issue #33 (artificial star): the target could not be measured at
    this position (`saturated`, `donut_like`, `not_found_at_tracked_position`,
    ...). With `allow_invalid_samples` the searcher records it and moves on;
    it is never replaced by a measurement of some other feature."""

    reason: str


FocusMeasurer = Callable[[], "FocusSample | InvalidSample | None"]


@dataclass(frozen=True)
class FocusCurvePoint:
    position: int
    value: float
    confidence: float
    #: False for an `InvalidSample` (value is NaN, `reason` says why).
    valid: bool = True
    reason: str | None = None


@dataclass(frozen=True)
class BoundedSearchResult:
    status: AutofocusStatus
    start_position: int
    best_position: int | None
    search_min: int | None
    search_max: int | None
    samples: tuple[FocusCurvePoint, ...] = field(default_factory=tuple)
    final_value: float | None = None
    start_value: float | None = None
    failure_reason: str | None = None


class _SearchAbort(Exception):
    """Internal control-flow signal only -- never escapes `search()`.
    Raised by `_move_to`/`_measure_at` the moment a move is rejected or a
    measurement comes back empty, so each search phase (`_probe`/
    `_hill_climb`) can read as its own straight-line logic instead of
    threading a tri-state (accepted, sample-or-None) result through every
    call site by hand."""

    def __init__(
        self,
        status: AutofocusStatus,
        best_position: int | None,
        reason: str | None = None,
        *,
        stay: bool = False,
    ) -> None:
        super().__init__(status)
        self.status = status
        self.best_position = best_position
        self.reason = reason
        #: S6.8c: a hardware Stop ended the move -- no recovery move afterwards.
        self.stay = stay


@dataclass
class _Run:
    """Mutable state for one `search()` call -- passed to each phase
    method rather than closed over, so those phases are plain,
    independently-readable methods instead of nested closures.

    `start_value` (issue #35) is the very first measurement, at
    `start_position` -- set once, never mutated, distinct from
    `best_value` (which does get overwritten as climbing improves) so a
    final validation step can still compare against where the search
    actually began."""

    start_position: int
    bounds: FocuserSearchBounds
    best_value: float
    best_position: int
    current_pos: int
    start_value: float = 0.0
    step: int = 0
    samples: list[FocusCurvePoint] = field(default_factory=list)


class BoundedFocusSearcher:
    """Coarse-to-fine hill-climb bounded to `P0 ± envelope_steps`
    intersected with the device's own limits -- see `search_bounds`'s own
    module docstring for why `device_min_position` defaults to `0`."""

    def __init__(
        self,
        focuser: FocuserPort,
        *,
        higher_is_better: bool,
        coarse_step: int = 250,
        fine_step: int = 25,
        max_coarse_steps: int = 20,
        max_consecutive_no_improve: int = 2,
        improvement_fraction: float = 0.05,
        final_approach_direction: int = -1,
        backlash_steps: int = 100,
        envelope_steps: int = DEFAULT_ENVELOPE_STEPS,
        device_min_position: int = 0,
        move_settle_timeout_s: float = 10.0,
        move_poll_interval_s: float = 0.05,
        sleep: Callable[[float], object] | None = None,
        now: Callable[[], float] | None = None,
        clock: Clock | None = None,
        allow_invalid_samples: bool = False,
        require_improvement: bool = False,
        report_flat: bool = False,
    ) -> None:
        #: Field bundle 7d5dcae3 (2026-12-02): on a scene with no detail at this focus (far
        #: defocused, or empty) every position reads the same and "nothing improved" was
        #: reported as SUCCESS. With this, a start whose probes all read like it (within
        #: twice `improvement_fraction`) is INSUFFICIENT_EVIDENCE / `FLAT_CURVE` instead.
        self._report_flat = report_flat
        self._allow_invalid = allow_invalid_samples
        self._require_improvement = require_improvement
        self._focuser = focuser
        self._higher_is_better = higher_is_better
        self._coarse_step = coarse_step
        self._fine_step = fine_step
        self._max_coarse_steps = max_coarse_steps
        self._max_consecutive_no_improve = max_consecutive_no_improve
        self._improvement_fraction = improvement_fraction
        #: Direction of the LAST move into any position the search settles on (-1: from
        #: higher to lower positions, the operator's rule, 2026-12-02), after first going
        #: `backlash_steps` beyond it the other way -- the focuser has hysteresis.
        self._final_dir = final_approach_direction
        self._backlash_steps = max(0, backlash_steps)
        self._envelope_steps = envelope_steps
        self._device_min_position = device_min_position
        self._move_settle_timeout_s = move_settle_timeout_s
        self._move_poll_interval_s = move_poll_interval_s
        # Issue #53: explicit `sleep`/`now` callables (older tests) win over
        # `clock`; both default to the real clock.
        source_clock = clock or SYSTEM_CLOCK
        self._sleep = sleep or source_clock.sleep
        self._now = now or source_clock.monotonic
        self._cancel_check: Callable[[], bool] | None = None
        self._settle_timeout_logged = False

    def search(
        self,
        measure: FocusMeasurer,
        cancel_check: Callable[[], bool] | None = None,
    ) -> BoundedSearchResult:
        #: S6.3: also ends a move-settle wait in progress (see `_wait_for_move_settled`).
        self._cancel_check = cancel_check
        self._settle_timeout_logged = False
        if not self._focuser.is_available:
            return BoundedSearchResult(
                status=AutofocusStatus.FOCUSER_UNAVAILABLE,
                start_position=0, best_position=None, search_min=None, search_max=None,
            )

        start_position = self._focuser.get_position()
        bounds = compute_search_bounds(
            start_position, self._focuser.get_max_position(),
            device_min_position=self._device_min_position, envelope_steps=self._envelope_steps,
        )

        initial = measure()
        if not isinstance(initial, FocusSample):
            reason = initial.reason if isinstance(initial, InvalidSample) else None
            samples = (
                (FocusCurvePoint(start_position, float("nan"), 0.0, False, reason),)
                if reason is not None
                else ()
            )
            return BoundedSearchResult(
                status=AutofocusStatus.NO_USABLE_EVIDENCE, start_position=start_position,
                best_position=None, search_min=bounds.allowed_min, search_max=bounds.allowed_max,
                samples=samples, failure_reason=reason,
            )

        run = _Run(
            start_position=start_position, bounds=bounds, best_value=initial.value,
            best_position=start_position, current_pos=start_position,
            start_value=initial.value, step=self._coarse_step,
        )
        self._record(run, start_position, initial)

        try:
            return self._search_from_probe(run, measure, cancel_check)
        except _SearchAbort as abort:
            if abort.status is not AutofocusStatus.MOVE_REJECTED and not abort.stay:
                self._safe_return_to(run, run.best_position)
            return self._make_result(run, abort.status, None, failure_reason=abort.reason)

    def _search_from_probe(
        self, run: _Run, measure: FocusMeasurer, cancel_check: Callable[[], bool] | None
    ) -> BoundedSearchResult:
        direction = self._probe(run, measure)
        if direction == 0:
            return self._finish_flat(run, measure)

        self._hill_climb(run, measure, direction, cancel_check)
        # Issue #35 Fix 1: captured from hill-climb's own last sample,
        # *before* _final_approach appends its own confirmation sample
        # (which would otherwise overwrite run.samples[-1]) -- see this
        # method's own "reached the boundary while still rising" check
        # below for why the bookkept best_position alone isn't enough.
        reached_boundary_while_rising = self._reached_boundary_while_rising(run)
        final_value = self._final_approach(run, measure, direction)

        # Issue #35 Fix 2: a fresh, post-move confirmation sample that's
        # decisively worse than where the search started (e.g. backlash/
        # hysteresis making the real resting position worse than
        # exploratory samples suggested) must never be reported as
        # success -- return to the one position already proven good
        # (start_position) instead.
        if final_value is not None and self._better(run.start_value, final_value):
            self._move_to(run, run.start_position)
            return self._make_result(run, AutofocusStatus.INCONSISTENT_CURVE, final_value)
        if self._require_improvement:
            # Issue #33 (artificial star): success needs a fresh, validated
            # frame that is genuinely better than where the run started.
            if final_value is None:
                self._move_to(run, run.start_position)
                return self._make_result(run, AutofocusStatus.INSUFFICIENT_EVIDENCE, None)
            if not self._better(final_value, run.start_value):
                self._move_to(run, run.start_position)
                return self._make_result(run, AutofocusStatus.INCONSISTENT_CURVE, final_value)

        if self._report_flat and self._lacks_detail(run):
            self._move_to(run, run.start_position)
            return self._make_result(
                run, AutofocusStatus.INSUFFICIENT_EVIDENCE, final_value,
                failure_reason=FLAT_CURVE,
            )
        status = AutofocusStatus.SUCCESS
        if (
            run.best_position in (run.bounds.allowed_min, run.bounds.allowed_max)
            or reached_boundary_while_rising
        ):
            status = AutofocusStatus.BEST_AT_SEARCH_LIMIT
        return self._make_result(run, status, final_value)

    def _reached_boundary_while_rising(self, run: _Run) -> bool:
        """Issue #35: the real diagnostic bundle showed a curve that
        never turned over before hitting the search boundary, yet
        `best_position in (allowed_min, allowed_max)` alone missed it --
        `_better()`'s 5% margin can leave `best_position` one coarse-step
        *behind* the literal boundary even though the last sample taken
        there was still (barely) rising, not declining. Checks hill-
        climb's own last sample directly: at the boundary, and not
        confirmed to have declined from the recorded best."""
        if not run.samples:
            return False
        last = run.samples[-1]
        at_boundary = last.position in (run.bounds.allowed_min, run.bounds.allowed_max)
        declined = self._better(run.best_value, last.value)
        return at_boundary and not declined

    def _finish_flat(self, run: _Run, measure: FocusMeasurer) -> BoundedSearchResult:
        # Neither probe direction improved on the starting position's own
        # measurement -- a real, successful outcome (already at/near the
        # local optimum), not "no evidence": every measurement taken so
        # far was genuinely valid, it just never beat the start.
        self._move_to(run, run.start_position)
        final_sample = measure()
        valid_final = final_sample if isinstance(final_sample, FocusSample) else None
        final_value = valid_final.value if valid_final is not None else run.best_value
        if valid_final is not None:
            self._record(run, run.start_position, valid_final)
        if self._require_improvement:
            if valid_final is None:
                return self._make_result(run, AutofocusStatus.INSUFFICIENT_EVIDENCE, None)
            if self._better(run.start_value, final_value):
                return self._make_result(run, AutofocusStatus.INCONSISTENT_CURVE, final_value)
            return self._make_result(run, AutofocusStatus.ALREADY_FOCUSED, final_value)
        if self._report_flat and self._is_flat(run):
            return self._make_result(
                run, AutofocusStatus.INSUFFICIENT_EVIDENCE, final_value, failure_reason=FLAT_CURVE
            )
        return self._make_result(run, AutofocusStatus.SUCCESS, final_value)

    def _is_flat(self, run: _Run) -> bool:
        """Every measured position reads like the start (nothing better, nothing worse), or
        none of them had enough real detail to tell."""
        tolerance = 2.0 * self._improvement_fraction
        valid = [sample for sample in run.samples if sample.valid]
        reference = run.start_value
        if len(valid) < 2:
            return False
        if self._lacks_detail(run):
            return True
        return all(abs(s.value - reference) <= tolerance * abs(reference) for s in valid)

    @staticmethod
    def _lacks_detail(run: _Run) -> bool:
        """The typical measurement of the run had too little real detail to tell where focus is."""
        confidences = sorted(sample.confidence for sample in run.samples if sample.valid)
        return len(confidences) >= 2 and confidences[len(confidences) // 2] < _LOW_CONFIDENCE

    def sweep(
        self,
        measure: FocusMeasurer,
        cancel_check: Callable[[], bool] | None = None,
        *,
        step: int,
    ) -> BoundedSearchResult:
        """Measure every `step` positions from the bottom of the bounded range upwards and go
        to the sharpest. It stops as soon as it is past a clear peak (field bundle a0cdf473: it
        went on to the far end of the range), and when the sharpest sample is the lowest one
        (the peak lies beyond the range) it goes on downwards until the curve turns over.
        SUCCESS only for a clear peak (`_PEAK_OVER_MEDIAN` times the median); otherwise the
        focuser returns to where it started: INSUFFICIENT_EVIDENCE / `NO_SHARPNESS_PEAK`. A
        Stop or cancel goes to the sharpest position seen if it was a clear peak, else back to
        the start. For a start so far from focus that the bounded search sees a flat curve."""
        self._cancel_check = cancel_check
        self._settle_timeout_logged = False
        if not self._focuser.is_available:
            return BoundedSearchResult(
                status=AutofocusStatus.FOCUSER_UNAVAILABLE,
                start_position=0, best_position=None, search_min=None, search_max=None,
            )
        start_position = self._focuser.get_position()
        bounds = compute_search_bounds(
            start_position, self._focuser.get_max_position(),
            device_min_position=self._device_min_position, envelope_steps=self._envelope_steps,
        )
        run = _Run(
            start_position=start_position, bounds=bounds, best_value=float("-inf"),
            best_position=start_position, current_pos=start_position, step=step,
        )
        try:
            self._sweep_up(run, measure, cancel_check, step)
            if self._sweep_peak_at_lowest(run):
                self._sweep_down(run, measure, cancel_check, step)
        except _SearchAbort as abort:
            if abort.status is not AutofocusStatus.MOVE_REJECTED and not abort.stay:
                target = run.best_position if self._clear_peak(run) else start_position
                self._safe_return_to(run, target)
                run.best_position = target
            return self._make_result(run, abort.status, None, failure_reason=abort.reason)
        if not self._clear_peak(run):
            run.best_position = start_position
            self._move_to(run, start_position)
            status = (
                AutofocusStatus.NO_USABLE_EVIDENCE
                if not any(point.valid for point in run.samples)
                else AutofocusStatus.INSUFFICIENT_EVIDENCE
            )
            reason = None if status is AutofocusStatus.NO_USABLE_EVIDENCE else NO_SHARPNESS_PEAK
            return self._make_result(run, status, None, failure_reason=reason)
        self._land(run, run.best_position)
        return self._make_result(run, AutofocusStatus.SUCCESS, run.best_value)

    def _sweep_sample(self, run: _Run, measure: FocusMeasurer, position: int) -> None:
        run.current_pos = self._move_to(run, position)
        sample = self._measure_at(run, measure, run.current_pos)
        if sample is not None and sample.value > run.best_value:
            run.best_value, run.best_position = sample.value, run.current_pos

    def _sweep_up(
        self, run: _Run, measure: FocusMeasurer, cancel_check: Callable[[], bool] | None,
        step: int,
    ) -> None:
        for position in range(run.bounds.allowed_min, run.bounds.allowed_max + 1, step):
            if cancel_check is not None and cancel_check():
                raise _SearchAbort(AutofocusStatus.CANCELLED, run.best_position)
            self._sweep_sample(run, measure, position)
            if self._passed_peak(run):
                return

    def _sweep_peak_at_lowest(self, run: _Run) -> bool:
        """The sharpest sample is the lowest one measured and the curve falls from it: the
        peak lies at or below the bottom of the range."""
        valid = [point for point in run.samples if point.valid]
        return (
            len(valid) >= 3
            and run.best_position == min(point.position for point in valid)
            and run.best_position > self._device_min_position
            and self._clear_peak(run)
        )

    def _sweep_down(
        self, run: _Run, measure: FocusMeasurer, cancel_check: Callable[[], bool] | None,
        step: int,
    ) -> None:
        """Continue below the range while the curve rises, until two samples in a row are no
        sharper than the best (the peak is then bracketed) or the device minimum is reached."""
        lowest = min(point.position for point in run.samples if point.valid)
        declines = 0
        position = lowest - step
        while position >= self._device_min_position and declines < 2:
            if cancel_check is not None and cancel_check():
                raise _SearchAbort(AutofocusStatus.CANCELLED, run.best_position)
            before = run.best_value
            # Below the range it was asked for: the bounds follow (never below the device).
            run.bounds = FocuserSearchBounds(
                allowed_min=max(self._device_min_position, position),
                allowed_max=run.bounds.allowed_max,
            )
            self._sweep_sample(run, measure, position)
            declines = 0 if run.best_value > before else declines + 1
            position -= step

    def _clear_peak(self, run: _Run) -> bool:
        values = sorted(point.value for point in run.samples if point.valid)
        return bool(values) and run.best_value >= _PEAK_OVER_MEDIAN * values[len(values) // 2]

    def _passed_peak(self, run: _Run) -> bool:
        """A clear peak, and the last two samples (both above it) are below half of it."""
        valid = [point for point in run.samples if point.valid]
        if len(valid) < 4 or not self._clear_peak(run):
            return False
        last_two = valid[-2:]
        return all(
            point.position > run.best_position and point.value < 0.5 * run.best_value
            for point in last_two
        )

    def _probe(self, run: _Run, measure: FocusMeasurer) -> int:
        """Tests both directions once from the start; returns +1/-1 (that
        direction improved) or 0 (neither did). With `allow_invalid_samples`
        (issue #33, artificial star) it also probes both sides at the fine
        step before giving up: the sharp zone can be narrower than the
        coarse step, and a valid-but-worse coarse neighbour (or an invalid
        donut one) says nothing about the start's own vicinity."""
        steps = [self._coarse_step]
        if self._allow_invalid and self._fine_step < self._coarse_step:
            steps.append(self._fine_step)
        for step in steps:
            for sign in (1, -1):
                pos = self._move_to(run, run.start_position + sign * step)
                run.current_pos = pos
                sample = self._measure_at(run, measure, pos)
                if sample is not None and self._better(sample.value, run.best_value):
                    run.best_value, run.best_position, run.step = sample.value, pos, step
                    return sign
        return 0

    def _hill_climb(
        self, run: _Run, measure: FocusMeasurer, direction: int,
        cancel_check: Callable[[], bool] | None,
    ) -> None:
        consecutive_no_improve = 0
        for _ in range(self._max_coarse_steps):
            if cancel_check is not None and cancel_check():
                raise _SearchAbort(AutofocusStatus.CANCELLED, run.best_position)

            run.current_pos = self._move_to(run, run.current_pos + direction * run.step)
            sample = self._measure_at(run, measure, run.current_pos)

            if sample is not None and self._better(sample.value, run.best_value):
                run.best_value, run.best_position = sample.value, run.current_pos
                consecutive_no_improve = 0
            else:
                consecutive_no_improve += 1
                if consecutive_no_improve >= self._max_consecutive_no_improve:
                    return

    def _final_approach(
        self, run: _Run, measure: FocusMeasurer, direction: int
    ) -> float | None:
        """Backtracks to the best position found, then -- issue #33's own
        backlash requirement -- makes sure the very last physical move
        into it comes from the configured `final_approach_direction`,
        regardless of which way the hill-climb itself scanned."""
        self._land(run, run.best_position)

        final_sample = measure()
        if not isinstance(final_sample, FocusSample):
            if isinstance(final_sample, InvalidSample):
                self._record_invalid(run, run.best_position, final_sample)
            return None
        self._record(run, run.best_position, final_sample)
        return final_sample.value

    def _land(self, run: _Run, position: int) -> None:
        """Settle on `position` with the last move in the final-approach direction: first
        `backlash_steps` beyond it on the other side, then onto it. Always -- which way the
        search arrived does not matter, the focuser's hysteresis does."""
        if self._backlash_steps > 0:
            self._move_to(run, position - self._final_dir * self._backlash_steps)
        self._move_to(run, position)

    def _better(self, candidate: float, baseline: float) -> bool:
        if self._higher_is_better:
            return candidate > baseline * (1.0 + self._improvement_fraction)
        return candidate < baseline * (1.0 - self._improvement_fraction)

    def _record(self, run: _Run, position: int, sample: FocusSample) -> None:
        run.samples.append(
            FocusCurvePoint(position=position, value=sample.value, confidence=sample.confidence)
        )

    def _record_invalid(self, run: _Run, position: int, sample: InvalidSample) -> None:
        run.samples.append(
            FocusCurvePoint(position, float("nan"), 0.0, valid=False, reason=sample.reason)
        )

    def _move_to(self, run: _Run, target: int) -> int:
        """Commands the bounds-clamped target; returns the actual
        resulting position. Raises `_SearchAbort(MOVE_REJECTED, ...)` if
        the focuser refuses."""
        clamped = run.bounds.clamp(target)
        if clamped == self._focuser.get_position() and run.samples:
            # Already there (a repeated clamp at a boundary) -- no real
            # move to issue or wait for.
            return clamped
        result = self._focuser.move_absolute(clamped)
        if not result.accepted and self._cancel_check is not None and self._cancel_check():
            # S6.8c: FocuserPanel's Stop cancels the run, then stops the focuser, which ends
            # (or refuses) this move -- a cancellation, and the focuser stays where the Stop
            # left it (no return-to-best move after a hardware Stop).
            raise _SearchAbort(AutofocusStatus.CANCELLED, run.best_position, stay=True)
        if not result.accepted:
            # FocuserMoveResult is deliberately hardware-neutral (no reason
            # field) -- the OnStep adapter logs the specific device-level
            # cause, but this generic reason is what actually reaches
            # AutofocusResult.failure_reason/the UI status text/the
            # diagnostic bundle, so a rejected move is never silently blank.
            raise _SearchAbort(
                AutofocusStatus.MOVE_REJECTED, run.best_position,
                reason="the focuser rejected the commanded move",
            )
        self._wait_for_move_settled(clamped, result.start_position, run.best_position)
        return clamped

    def _safe_return_to(self, run: _Run, position: int) -> None:
        """Best-effort recovery move -- swallows a further rejection rather than letting a
        recovery attempt itself raise. It runs after a cancel, so it ignores the cancel
        request (which would end the very move that recovers), ends a move still in flight
        first (a focuser may refuse a new target while moving -- field bundle a0cdf473: after
        Cancel the focuser stayed where it was) and does not wait for the arrival."""
        previous, self._cancel_check = self._cancel_check, None
        try:
            if self._focuser.is_moving():
                with contextlib.suppress(Exception):
                    self._focuser.stop()
                deadline = self._now() + _RECOVERY_IDLE_WAIT_S
                while self._focuser.is_moving() and self._now() < deadline:
                    self._sleep(self._move_poll_interval_s)
            with contextlib.suppress(Exception):
                self._focuser.move_absolute(run.bounds.clamp(position))
        finally:
            self._cancel_check = previous

    def _measure_at(
        self, run: _Run, measure: FocusMeasurer, position: int
    ) -> FocusSample | None:
        """A valid sample, or `None` for a recorded `InvalidSample` (only
        when `allow_invalid_samples`; otherwise an unmeasurable sample
        aborts the run as before)."""
        sample = measure()
        if isinstance(sample, InvalidSample):
            if not self._allow_invalid:
                raise _SearchAbort(AutofocusStatus.FRAME_ACQUISITION_FAILED, run.best_position)
            self._record_invalid(run, position, sample)
            return None
        if sample is None:
            raise _SearchAbort(AutofocusStatus.FRAME_ACQUISITION_FAILED, run.best_position)
        self._record(run, position, sample)
        return sample

    def _wait_for_move_settled(
        self, target: int, start_position: int, best_position: int | None
    ) -> None:
        """S6.3 (audit T01b): settled = the move was SEEN to finish -- Busy seen and idle
        again, or idle and already away from the start position / at the target (a port
        whose `move_absolute` returns only once there, like OnStepAdapter's, costs no wait
        at all, even if the driver reports a position a few steps off the target). Merely
        "`is_moving()` is False" is not enough: a driver's Busy lags the command
        (FocuserPanel's module docstring), and the sample would be taken at the old
        position. Bounded by the move-settle timeout (then the search goes on, as before);
        a cancel ends the wait at once."""
        deadline = self._now() + self._move_settle_timeout_s
        seen_moving = False
        while self._now() < deadline:
            if self._cancel_check is not None and self._cancel_check():
                raise _SearchAbort(AutofocusStatus.CANCELLED, best_position)
            if self._focuser.is_moving():
                seen_moving = True
            else:
                position = self._focuser.get_position()
                if seen_moving or position == target or position != start_position:
                    return
            self._sleep(self._move_poll_interval_s)
        if not self._settle_timeout_logged:
            # S6.3 review: diagnosable on the rig (e.g. a focuser that never reports Busy
            # and whose reported position does not change) -- once per search, not per move.
            self._settle_timeout_logged = True
            _log.warning(
                "autofocus: move to %s not confirmed within %.1f s (start %s, reported "
                "position %s, busy seen %s, moving now %s) -- measuring anyway; further "
                "timeouts in this search are not logged",
                target, self._move_settle_timeout_s, start_position,
                self._focuser.get_position(), seen_moving, self._focuser.is_moving(),
            )

    def _make_result(
        self,
        run: _Run,
        status: AutofocusStatus,
        final_value: float | None,
        *,
        failure_reason: str | None = None,
    ) -> BoundedSearchResult:
        return BoundedSearchResult(
            status=status, start_position=run.start_position, best_position=run.best_position,
            search_min=run.bounds.allowed_min, search_max=run.bounds.allowed_max,
            samples=tuple(run.samples), final_value=final_value,
            start_value=run.start_value, failure_reason=failure_reason,
        )
