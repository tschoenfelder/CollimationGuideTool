"""Tests for BoundedFocusSearcher — issue #33's own safety-critical core:
never exceeds device/envelope limits, reports an explicit bounded/
inconclusive result at the search boundary rather than extrapolating,
handles cancellation/rejection/frame-loss cleanly, and applies a
deterministic consistent-direction final approach."""

from __future__ import annotations

import logging
from collections.abc import Callable

import pytest
from astrotool_core.focus.fake_focuser import FakeFocuser
from astrotool_core.focus.port import FocuserMoveResult
from astrotool_core.timing import FakeClock
from collimation_tool.application.autofocus_search import (
    AutofocusStatus,
    BoundedFocusSearcher,
    FocusSample,
    InvalidSample,
)


class _RejectingFocuser(FakeFocuser):
    """FakeFocuser that rejects move_absolute() to any of a scripted set
    of target positions -- FakeFocuser itself always accepts (see its own
    docstring/behavior), so this small local double is needed to exercise
    "rejected focuser command aborts cleanly"."""

    def __init__(self, *, reject_positions: set[int]) -> None:
        super().__init__()
        self._reject_positions = reject_positions

    def move_absolute(self, steps: int) -> FocuserMoveResult:
        if steps in self._reject_positions:
            return FocuserMoveResult(
                accepted=False, target_position=steps, start_position=self.get_position()
            )
        return super().move_absolute(steps)


class _OnceMovingFocuser(FakeFocuser):
    """Reports is_moving()==True exactly once after each move_absolute(),
    then False -- proves the searcher actually waits for move-complete
    before taking a measurement, rather than measuring instantly."""

    def __init__(self) -> None:
        super().__init__()
        self._pending_busy = False

    def move_absolute(self, steps: int) -> FocuserMoveResult:
        result = super().move_absolute(steps)
        self._pending_busy = True
        return result

    def is_moving(self) -> bool:
        if self._pending_busy:
            self._pending_busy = False
            return True
        return False


def _v_curve(
    focuser: FakeFocuser, best_position: int, *, base: float = 1.0, slope: float = 0.01
) -> Callable[[], FocusSample | None]:
    def measure() -> FocusSample:
        value = base + slope * abs(focuser.get_position() - best_position)
        return FocusSample(value=value, confidence=1.0)

    return measure


def _monotonic_ramp(focuser: FakeFocuser) -> Callable[[], FocusSample]:
    """A "lower is better" metric with no true minimum anywhere in range --
    keeps improving forever as position increases. Swings stay
    proportionate to the current baseline no matter how far the search
    travels (unlike a V-curve centered on a very distant target, whose
    own baseline value balloons with distance and swamps the fixed 5%
    relative-improvement threshold) -- the right shape for exercising
    "the search climbs all the way to its own boundary and stays there"."""

    def measure() -> FocusSample:
        # An offset just comfortably above any position this search could
        # ever reach (FakeFocuser's own device max is 5000) -- small
        # enough that a single coarse_step's own swing stays a large
        # fraction of the current baseline throughout the whole climb
        # (see this function's own docstring for why a huge offset, e.g.
        # 1_000_000, defeats the fixed 5% relative-improvement threshold
        # instead), while staying positive at every reachable position.
        return FocusSample(value=float(6_000 - focuser.get_position()), confidence=1.0)

    return measure


class TestBoundedFocusSearcherHappyPath:
    def test_converges_to_the_known_optimum_and_reports_success(self) -> None:
        focuser = FakeFocuser()
        focuser.move_absolute(2500)
        searcher = BoundedFocusSearcher(
            focuser, higher_is_better=False, coarse_step=250, fine_step=25
        )

        result = searcher.search(_v_curve(focuser, best_position=2000))

        assert result.status is AutofocusStatus.SUCCESS
        assert result.best_position == 2000
        assert focuser.get_position() == 2000

    def test_higher_is_better_mode_also_converges(self) -> None:
        focuser = FakeFocuser()
        focuser.move_absolute(2500)
        searcher = BoundedFocusSearcher(
            focuser, higher_is_better=True, coarse_step=250, fine_step=25
        )

        def measure() -> FocusSample:
            # Sharpness-like: HIGHER near the target, unlike the V-curve.
            # Slope large enough relative to the baseline that one
            # coarse_step's own swing clears the default 5% relative-
            # improvement threshold (same scaling concern as _v_curve's
            # own base=1.0/slope=0.01 pairing).
            value = 100.0 - 0.05 * abs(focuser.get_position() - 2000)
            return FocusSample(value=value, confidence=1.0)

        result = searcher.search(measure)

        assert result.status is AutofocusStatus.SUCCESS
        assert result.best_position == 2000

    def test_full_focus_curve_is_recorded(self) -> None:
        focuser = FakeFocuser()
        focuser.move_absolute(2500)
        searcher = BoundedFocusSearcher(
            focuser, higher_is_better=False, coarse_step=250, fine_step=25
        )

        result = searcher.search(_v_curve(focuser, best_position=2000))

        assert len(result.samples) > 1
        assert result.search_min is not None
        assert result.search_max is not None
        for point in result.samples:
            assert result.search_min <= point.position <= result.search_max


class TestFlatCurve:
    def test_already_at_the_optimum_reports_success_not_no_usable_evidence(self) -> None:
        # Neither probe direction improves on the starting position's own
        # measurement -- a real, successful outcome (already at/near the
        # local optimum), not "no evidence": every measurement taken was
        # genuinely valid, it just never beat the start. Matches the
        # legacy FocusSearcher's own analogous "max_steps" flat-curve
        # case in spirit, but SUCCESS is the more accurate status here
        # since real, valid evidence was gathered throughout.
        focuser = FakeFocuser()
        focuser.move_absolute(2000)
        searcher = BoundedFocusSearcher(
            focuser, higher_is_better=False, coarse_step=250, fine_step=25
        )

        result = searcher.search(lambda: FocusSample(value=5.0, confidence=1.0))

        assert result.status is AutofocusStatus.SUCCESS
        assert result.best_position == 2000
        assert focuser.get_position() == 2000


class TestHardSafetyEnvelope:
    def test_never_commands_a_position_outside_the_device_max(self) -> None:
        focuser = FakeFocuser()  # device max is fixed at 5000
        focuser.move_absolute(4900)
        searcher = BoundedFocusSearcher(
            focuser, higher_is_better=False, coarse_step=250, fine_step=25,
            max_coarse_steps=30,
        )

        # Optimum well past the device's own ceiling -- must never be reached.
        result = searcher.search(_monotonic_ramp(focuser))

        assert all(point.position <= 5000 for point in result.samples)
        assert focuser.get_position() <= 5000

    def test_never_exceeds_the_1000_step_envelope_from_the_start_position(self) -> None:
        focuser = FakeFocuser()
        focuser.move_absolute(2500)
        searcher = BoundedFocusSearcher(
            focuser, higher_is_better=False, coarse_step=250, fine_step=25,
            max_coarse_steps=30,  # would travel 7500 steps unbounded
        )

        # Optimum far beyond the ±1000 envelope -- the search must stay
        # bounded to [1500, 3500] regardless of how "improving" the curve
        # still looks at the edge.
        result = searcher.search(_monotonic_ramp(focuser))

        assert all(1500 <= point.position <= 3500 for point in result.samples)
        assert 1500 <= focuser.get_position() <= 3500

    def test_optimum_at_the_search_boundary_is_reported_bounded_not_extrapolated(self) -> None:
        focuser = FakeFocuser()
        focuser.move_absolute(2500)
        searcher = BoundedFocusSearcher(
            focuser, higher_is_better=False, coarse_step=250, fine_step=25,
            max_coarse_steps=30,
        )

        # The metric keeps improving all the way to (and past) the
        # envelope edge -- the true optimum is unreachable within bounds.
        result = searcher.search(_monotonic_ramp(focuser))

        assert result.status is AutofocusStatus.BEST_AT_SEARCH_LIMIT
        assert result.best_position in (1500, 3500)


def _plateauing_near_boundary_climb() -> Callable[[], FocusSample]:
    """Issue #35's own real-bundle shape: rises comfortably at first,
    then the last two samples each fall under the 5% `_better()` margin
    right at the search boundary -- neither is an actual decline (3.5 ->
    3.6 -> 3.62 keeps rising, just too slowly to clear the margin).
    Unlike `_monotonic_ramp` (whose own swings stay proportionally large
    enough to clear 5% at every single step, so `best_position` always
    lands exactly ON the boundary already), this reproduces the real
    bundle's own gap: `best_position` ends up one coarse-step *behind*
    the literal boundary. Keyed by call order, not position, so it's
    independent of exactly which start position a test uses."""
    values = iter([1.0, 2.0, 3.5, 3.6, 3.62, 3.55])

    def measure() -> FocusSample:
        return FocusSample(value=next(values), confidence=1.0)

    return measure


def _declining_at_boundary_climb() -> Callable[[], FocusSample]:
    """A clean interior peak (at the 2nd hill-climb step) that merely
    *grazes* the boundary afterward while genuinely declining -- must
    NOT be mistaken for `_plateauing_near_boundary_climb`'s ambiguous
    case."""
    values = iter([1.0, 2.0, 5.0, 2.0, 1.8, 5.1])

    def measure() -> FocusSample:
        return FocusSample(value=next(values), confidence=1.0)

    return measure


class TestBoundarySafetyNet:
    """Issue #35 Fix 1: the real diagnostic bundle (UUID
    73a007b6-6c9b-41e2-a3e5-66a21ec71ffd) showed a curve that never
    turned over before hitting the search boundary, yet the *existing*
    boundary check (`best_position in (allowed_min, allowed_max)`)
    missed it -- the 5%-margin bookkeeping had already left
    `best_position` one coarse-step behind the literal boundary."""

    def test_boundary_reached_while_still_rising_is_not_reported_success(self) -> None:
        focuser = FakeFocuser()
        searcher = BoundedFocusSearcher(
            focuser, higher_is_better=True, coarse_step=250, fine_step=25,
            envelope_steps=750, max_consecutive_no_improve=2,
        )

        result = searcher.search(_plateauing_near_boundary_climb())

        assert result.status is AutofocusStatus.BEST_AT_SEARCH_LIMIT

    def test_a_clean_interior_peak_that_merely_grazes_the_boundary_still_succeeds(
        self,
    ) -> None:
        focuser = FakeFocuser()
        searcher = BoundedFocusSearcher(
            focuser, higher_is_better=True, coarse_step=250, fine_step=25,
            envelope_steps=750, max_consecutive_no_improve=2,
        )

        result = searcher.search(_declining_at_boundary_climb())

        assert result.status is AutofocusStatus.SUCCESS
        assert result.best_position == 500


class TestFinalValidation:
    """Issue #35 Fix 2: a fresh post-move confirmation sample that turns
    out decisively worse than the starting position's own measurement
    must never be reported as SUCCESS (simulates e.g. backlash/hysteresis
    making the real resting position worse than exploratory samples
    suggested)."""

    def test_final_confirmation_worse_than_start_is_reported_inconsistent(self) -> None:
        values = iter([10.0, 12.0, 6.0, 5.0, 4.0])

        def measure() -> FocusSample:
            return FocusSample(value=next(values), confidence=1.0)

        focuser = FakeFocuser()
        searcher = BoundedFocusSearcher(
            focuser, higher_is_better=True, coarse_step=250, fine_step=25,
            max_consecutive_no_improve=2,
        )

        result = searcher.search(measure)

        assert result.status is AutofocusStatus.INCONSISTENT_CURVE
        assert focuser.get_position() == 0  # returned to the start position
        assert result.final_value == 4.0


class TestRejectionCancellationAndFrameLoss:
    def test_a_rejected_focuser_command_aborts_cleanly(self) -> None:
        focuser = _RejectingFocuser(reject_positions={250})
        searcher = BoundedFocusSearcher(
            focuser, higher_is_better=False, coarse_step=250, fine_step=25
        )

        result = searcher.search(_v_curve(focuser, best_position=1000))

        assert result.status is AutofocusStatus.MOVE_REJECTED
        # Left at a known, safe position -- not stranded mid-command.
        assert focuser.get_position() == 0
        # Real field report (diagnostic bundle 7b21bdf1-...): failure_reason
        # was null with zero corroborating log lines, making a real
        # move_rejected run undebuggable. Must never be blank.
        assert result.failure_reason

    def test_no_usable_evidence_at_all_is_reported_distinctly(self) -> None:
        focuser = FakeFocuser()
        searcher = BoundedFocusSearcher(focuser, higher_is_better=False)

        result = searcher.search(lambda: None)

        assert result.status is AutofocusStatus.NO_USABLE_EVIDENCE
        assert result.samples == ()

    def test_frame_acquisition_failure_mid_search_aborts_to_best_known_safe(self) -> None:
        focuser = FakeFocuser()
        searcher = BoundedFocusSearcher(
            focuser, higher_is_better=False, coarse_step=250, fine_step=25
        )
        calls = {"n": 0}

        def measure() -> FocusSample | None:
            calls["n"] += 1
            if calls["n"] == 1:
                return FocusSample(value=5.0, confidence=1.0)
            return None  # lost on the very next measurement

        result = searcher.search(measure)

        assert result.status is AutofocusStatus.FRAME_ACQUISITION_FAILED
        assert focuser.get_position() == 0  # returned to the only known-safe position

    def test_cancellation_stops_the_scan_and_returns_to_best_known_safe(self) -> None:
        focuser = FakeFocuser()
        focuser.move_absolute(2500)
        searcher = BoundedFocusSearcher(
            focuser, higher_is_better=False, coarse_step=250, fine_step=25
        )
        calls = {"n": 0}

        def measure() -> FocusSample:
            calls["n"] += 1
            value = 1.0 + 0.01 * abs(focuser.get_position() - 2000)
            return FocusSample(value=value, confidence=1.0)

        result = searcher.search(measure, cancel_check=lambda: calls["n"] >= 3)

        assert result.status is AutofocusStatus.CANCELLED
        assert focuser.get_position() == result.best_position


class TestFocuserUnavailable:
    def test_an_unavailable_focuser_refuses_before_moving_at_all(self) -> None:
        focuser = FakeFocuser(available=False)
        searcher = BoundedFocusSearcher(focuser, higher_is_better=False)

        result = searcher.search(lambda: FocusSample(value=1.0, confidence=1.0))

        assert result.status is AutofocusStatus.FOCUSER_UNAVAILABLE
        assert result.samples == ()


class TestMoveCompletionIsWaitedFor:
    def test_measure_is_not_called_until_the_focuser_reports_not_moving(self) -> None:
        focuser = _OnceMovingFocuser()
        focuser.move_absolute(2500)
        focuser._pending_busy = False  # clear the initial-move flag before the run starts
        clock = FakeClock()
        searcher = BoundedFocusSearcher(
            focuser, higher_is_better=False, coarse_step=250, fine_step=25, clock=clock,
        )
        observed_moving_at_measure_time: list[bool] = []

        def measure() -> FocusSample:
            observed_moving_at_measure_time.append(focuser.is_moving())
            return FocusSample(value=1.0, confidence=1.0)

        searcher.search(measure)

        # is_moving() was already polled to completion (and consumed) by
        # the searcher itself before each measure() call -- so a fresh
        # call inside measure() must always see "not moving" by then.
        assert all(not moving for moving in observed_moving_at_measure_time)
        # Each busy report cost exactly one fake poll interval -- no real wait.
        assert clock.sleeps and set(clock.sleeps) == {0.05}


class _MoveTrackingFocuser(FakeFocuser):
    def __init__(self) -> None:
        super().__init__()
        self.commanded_positions: list[int] = []

    def move_absolute(self, steps: int) -> FocuserMoveResult:
        self.commanded_positions.append(steps)
        return super().move_absolute(steps)


class TestConsistentDirectionFinalApproach:
    def test_final_approach_always_comes_from_the_configured_direction(self) -> None:
        # Best position reached by scanning in the NEGATIVE direction --
        # the final physical move into it must still come from +1 (the
        # configured final_approach_direction), same backlash-elimination
        # dance as the existing FocusSearcher.
        focuser = _MoveTrackingFocuser()
        focuser.move_absolute(2500)
        focuser.commanded_positions.clear()
        searcher = BoundedFocusSearcher(
            focuser, higher_is_better=False, coarse_step=250, fine_step=25,
            final_approach_direction=1,
        )

        searcher.search(_v_curve(focuser, best_position=2000))

        # The final position is reached, and the very last commanded
        # move lands exactly on it (whether via direct approach or the
        # overshoot-and-return backlash-elimination pair).
        assert focuser.commanded_positions[-1] == 2000
        assert focuser.get_position() == 2000


class TestLastMoveIsDownward:
    """Operator (2026-12-02): the focuser has hysteresis; the last move into the settled
    position always goes from higher to lower positions, after first going `backlash_steps`
    above it -- whichever way the climb itself went."""

    @pytest.mark.parametrize("start", [1500, 2500])
    def test_the_search_ends_with_a_move_down_onto_the_best_position(self, start: int) -> None:
        focuser = _MoveTrackingFocuser()
        focuser.move_absolute(start)
        focuser.commanded_positions.clear()
        searcher = BoundedFocusSearcher(
            focuser, higher_is_better=False, coarse_step=250, fine_step=25, backlash_steps=100
        )

        result = searcher.search(_v_curve(focuser, best_position=2000))

        assert result.best_position == 2000
        assert focuser.commanded_positions[-2:] == [2100, 2000]

    def test_the_distance_above_is_configurable(self) -> None:
        focuser = _MoveTrackingFocuser()
        focuser.move_absolute(1500)
        focuser.commanded_positions.clear()
        searcher = BoundedFocusSearcher(
            focuser, higher_is_better=False, coarse_step=250, fine_step=25, backlash_steps=40
        )

        searcher.search(_v_curve(focuser, best_position=2000))

        assert focuser.commanded_positions[-2:] == [2040, 2000]

    def test_zero_backlash_steps_lands_directly(self) -> None:
        focuser = _MoveTrackingFocuser()
        focuser.move_absolute(1500)
        focuser.commanded_positions.clear()
        searcher = BoundedFocusSearcher(
            focuser, higher_is_better=False, coarse_step=250, fine_step=25, backlash_steps=0
        )

        searcher.search(_v_curve(focuser, best_position=2000))

        assert focuser.commanded_positions[-1] == 2000
        assert focuser.commanded_positions[-2] != 2100


class TestInvalidSamplesForASingleArtificialStar:
    """Issue #33 (artificial star): a star that is defocused into a donut,
    saturated, or missing at one focus position is an INVALID sample --
    recorded with its reason, never a run-aborting failure and never
    replaced by another feature."""

    @staticmethod
    def _curve(
        focuser: FakeFocuser, best: int, *, valid_within: int
    ) -> Callable[[], FocusSample | InvalidSample]:
        def measure() -> FocusSample | InvalidSample:
            distance = abs(focuser.get_position() - best)
            if distance > valid_within:
                return InvalidSample("donut_like")
            return FocusSample(value=1.0 + 0.01 * distance, confidence=1.0)

        return measure

    @staticmethod
    def _searcher(focuser: FakeFocuser, **kwargs: object) -> BoundedFocusSearcher:
        return BoundedFocusSearcher(
            focuser, higher_is_better=False, coarse_step=250, fine_step=25,
            allow_invalid_samples=True, **kwargs,  # type: ignore[arg-type]
        )

    def test_invalid_coarse_neighbours_do_not_abort_and_a_fine_retry_finds_the_optimum(
        self,
    ) -> None:
        focuser = FakeFocuser()
        focuser.move_absolute(520)
        searcher = self._searcher(focuser)

        result = searcher.search(self._curve(focuser, 500, valid_within=100))

        assert result.status is AutofocusStatus.SUCCESS
        assert result.best_position is not None
        assert abs(result.best_position - 500) <= 25
        assert any(not point.valid and point.reason == "donut_like" for point in result.samples)

    def test_without_allow_invalid_samples_an_invalid_sample_still_aborts(self) -> None:
        focuser = FakeFocuser()
        focuser.move_absolute(520)
        searcher = BoundedFocusSearcher(focuser, higher_is_better=False)

        result = searcher.search(self._curve(focuser, 500, valid_within=100))

        assert result.status is AutofocusStatus.FRAME_ACQUISITION_FAILED

    def test_an_invalid_start_sample_reports_no_usable_evidence_with_the_reason(self) -> None:
        focuser = FakeFocuser()
        focuser.move_absolute(900)
        searcher = self._searcher(focuser)

        result = searcher.search(self._curve(focuser, 500, valid_within=100))

        assert result.status is AutofocusStatus.NO_USABLE_EVIDENCE
        assert result.failure_reason == "donut_like"

    def test_a_start_that_is_already_the_optimum_is_already_focused(self) -> None:
        focuser = FakeFocuser()
        focuser.move_absolute(500)
        searcher = self._searcher(focuser, require_improvement=True)

        result = searcher.search(self._curve(focuser, 500, valid_within=100))

        assert result.status is AutofocusStatus.ALREADY_FOCUSED
        assert result.best_position == 500

    def test_a_flat_start_is_still_plain_success_when_improvement_is_not_required(self) -> None:
        focuser = FakeFocuser()
        focuser.move_absolute(500)
        searcher = self._searcher(focuser)

        result = searcher.search(self._curve(focuser, 500, valid_within=100))

        assert result.status is AutofocusStatus.SUCCESS

    def test_a_final_validation_no_better_than_the_start_is_not_success(self) -> None:
        focuser = FakeFocuser()
        values = iter([1.0, 0.9, 0.95, 1.2, 1.0])  # start, probe, climb x2, fresh final

        def scripted() -> FocusSample:
            return FocusSample(value=next(values), confidence=1.0)

        searcher = self._searcher(focuser, require_improvement=True)

        result = searcher.search(scripted)

        assert result.status is AutofocusStatus.INCONSISTENT_CURVE
        assert focuser.get_position() == result.start_position  # back at the start


class _ClockedBusyFocuser(FakeFocuser):
    """Reports is_moving() for `busy_s` of (fake) time after every
    move_absolute() -- a focuser that physically takes a while to arrive."""

    def __init__(self, clock: FakeClock, busy_s: float) -> None:
        super().__init__()
        self._clock = clock
        self._busy_s = busy_s
        self._busy_until = 0.0

    def move_absolute(self, steps: int) -> FocuserMoveResult:
        result = super().move_absolute(steps)
        self._busy_until = self._clock.monotonic() + self._busy_s
        return result

    def is_moving(self) -> bool:
        return self._clock.monotonic() < self._busy_until


class TestMoveSettleDeadlineOnFakeTime:
    """Issue #53: the move-settle wait (`move_settle_timeout_s`, polled every
    `move_poll_interval_s`) on a FakeClock -- exact deadline boundaries. The
    wait is a safety net: when it expires the searcher measures anyway."""

    @staticmethod
    def _first_measure(busy_s: float) -> tuple[bool, float, list[float]]:
        clock = FakeClock()
        focuser = _ClockedBusyFocuser(clock, busy_s)
        focuser.move_absolute(2500)
        clock.advance(busy_s)  # the setup move has finished
        searcher = BoundedFocusSearcher(
            focuser, higher_is_better=False, coarse_step=250, fine_step=25,
            move_settle_timeout_s=1.0, move_poll_interval_s=0.25, clock=clock,
        )
        observed: list[tuple[bool, float]] = []

        def measure() -> FocusSample:
            observed.append((focuser.is_moving(), clock.monotonic()))
            return FocusSample(value=1.0, confidence=1.0)

        searcher.search(measure)
        # observed[0] is P0 (no move); observed[1] follows the first move.
        moving, at = observed[1]
        return moving, at - busy_s, list(clock.sleeps)

    def test_a_move_finishing_just_before_the_deadline_is_waited_for(self) -> None:
        moving, waited, sleeps = self._first_measure(busy_s=0.999)
        assert moving is False
        assert waited == 1.0  # four 0.25 s polls
        assert sleeps[:4] == [0.25] * 4

    def test_a_move_finishing_exactly_at_the_deadline_is_waited_for(self) -> None:
        moving, waited, _sleeps = self._first_measure(busy_s=1.0)
        assert moving is False
        assert waited == 1.0

    def test_a_move_finishing_just_after_the_deadline_is_measured_anyway(self) -> None:
        moving, waited, _sleeps = self._first_measure(busy_s=1.001)
        assert moving is True  # gave up at the deadline, still moving
        assert waited == 1.0

    def test_cancel_during_the_settle_wait_takes_effect_at_the_next_step(self) -> None:
        clock = FakeClock()
        focuser = _ClockedBusyFocuser(clock, busy_s=0.5)
        focuser.move_absolute(2500)
        clock.advance(0.5)
        searcher = BoundedFocusSearcher(
            focuser, higher_is_better=False, coarse_step=250, fine_step=25,
            move_settle_timeout_s=1.0, move_poll_interval_s=0.25, clock=clock,
        )
        cancel = {"requested": False}
        moves_before_cancel: list[int] = []

        def request_cancel() -> None:
            cancel["requested"] = True
            moves_before_cancel.append(focuser.get_position())

        # Stop pressed while the focuser is still settling after the first move.
        clock.call_at(0.5 + 0.1, request_cancel)

        result = searcher.search(
            _v_curve(focuser, best_position=2000), cancel_check=lambda: cancel["requested"]
        )

        # Characterization: the settle wait itself is not interruptible, and
        # cancel is honored at the next hill-climb step check (the probe phase
        # does not check it). Interrupting the wait is a behavior change left
        # for a later step (see the S3a report).
        assert moves_before_cancel  # the cancel landed inside a settle wait
        assert result.status is AutofocusStatus.CANCELLED


class _LaggingFocuser(FakeFocuser):
    """A non-blocking focuser port whose driver reports Busy only after a lag (the
    FocuserPanel module docstring: Busy lags a move by tens of ms). `move_absolute`
    returns at once; for `lag_polls` polls the driver still says "not moving" at the OLD
    position, then Busy for `busy_polls` polls, then the new position, not moving."""

    def __init__(self, *, lag_polls: int = 2, busy_polls: int = 2) -> None:
        super().__init__()
        self._lag_polls = lag_polls
        self._busy_polls = busy_polls
        self._target: int | None = None
        self._polls = 0

    def move_absolute(self, steps: int) -> FocuserMoveResult:
        start = self.get_position()
        self._target = steps
        self._polls = 0
        return FocuserMoveResult(accepted=True, target_position=steps, start_position=start)

    def is_moving(self) -> bool:
        if self._target is None:
            return False
        self._polls += 1
        if self._polls <= self._lag_polls:
            return False
        if self._polls <= self._lag_polls + self._busy_polls:
            return True
        super().move_absolute(self._target)
        self._target = None
        return False


class _StuckBusyFocuser(FakeFocuser):
    def is_moving(self) -> bool:
        return True


class TestMoveSettle:
    """S6.3 (audit T01b): "settled" means the move was seen to finish, not merely
    "`is_moving()` is False right now"."""

    def test_a_not_yet_busy_focuser_is_not_treated_as_settled(self) -> None:
        focuser = _LaggingFocuser()
        super(_LaggingFocuser, focuser).move_absolute(2500)
        measured_at: list[int] = []

        def measure() -> FocusSample:
            measured_at.append(focuser.get_position())
            value = 1.0 + 0.01 * abs(focuser.get_position() - 2000)
            return FocusSample(value=value, confidence=1.0)

        searcher = BoundedFocusSearcher(
            focuser, higher_is_better=False, coarse_step=250, fine_step=25, clock=FakeClock()
        )
        result = searcher.search(measure)

        assert result.status is AutofocusStatus.SUCCESS
        assert result.best_position == 2000
        # every sample after the start was taken at the position the searcher commanded
        commanded = [p.position for p in result.samples]
        assert measured_at == commanded

    def test_a_blocking_port_that_already_arrived_costs_no_wait(self) -> None:
        clock = FakeClock()
        focuser = FakeFocuser()  # move_absolute returns once there; never reports Busy
        focuser.move_absolute(2500)
        searcher = BoundedFocusSearcher(
            focuser, higher_is_better=False, coarse_step=250, fine_step=25, clock=clock
        )
        searcher.search(_v_curve(focuser, best_position=2000))
        assert clock.sleeps == []

    def test_cancel_ends_a_stuck_busy_settle_wait_at_once(self) -> None:
        clock = FakeClock()
        focuser = _StuckBusyFocuser()
        focuser.move_absolute(2500)
        cancelled = {"now": False}

        def measure() -> FocusSample:
            clock.call_later(0.2, lambda: cancelled.update(now=True))
            return FocusSample(value=1.0, confidence=1.0)

        searcher = BoundedFocusSearcher(
            focuser, higher_is_better=False, coarse_step=250, fine_step=25, clock=clock
        )
        result = searcher.search(measure, cancel_check=lambda: cancelled["now"])

        assert result.status is AutofocusStatus.CANCELLED
        assert clock.monotonic() < 1.0  # not the 10 s move-settle timeout (twice)


class TestMoveSettleTimeoutIsLoggedOnce:
    def test_a_move_never_confirmed_is_logged_once_per_search(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """S6.3 review: a focuser that never reports Busy and whose position does not change
        (the case the stricter settle waits out) must be diagnosable from application.log."""
        clock = FakeClock()

        class _SilentFocuser(FakeFocuser):
            def move_absolute(self, steps: int) -> FocuserMoveResult:
                return FocuserMoveResult(
                    accepted=True, target_position=steps, start_position=self.get_position()
                )

        focuser = _SilentFocuser()
        FakeFocuser.move_absolute(focuser, 2500)  # mid-travel: the probe moves both ways
        searcher = BoundedFocusSearcher(
            focuser, higher_is_better=False, coarse_step=250, fine_step=25, clock=clock
        )
        with caplog.at_level(logging.WARNING):
            searcher.search(lambda: FocusSample(value=1.0, confidence=1.0))
        warnings = [r for r in caplog.records if "not confirmed within" in r.getMessage()]
        assert len(warnings) == 1
        assert clock.monotonic() >= 20.0  # at least two moves each waited out the 10 s
