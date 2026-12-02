"""Known-shift benchmark of the whole-frame shift estimator on REAL frames.

Two frames of the same unmoving scene carry independent sensor noise. Cropping them against
each other (`a[:, :W-s]` vs `b[:, s:]`) gives a pair whose true shift is exactly known and whose
noise is real, so the estimator is judged on the camera's actual signal-to-noise and the scene's
actual structure. The real before/after pairs of the app's own calibration steps (as the app
measured them) are checked too. Sets live in the git-ignored `local_test_data/`; see each set's
README.

Usage: python scripts/translation_bench_known_shift.py [set-name ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astrotool_core.frames import demosaic, rgb_to_luma
from astrotool_core.frames.pixel_format import BayerPattern
from astrotool_core.target.translation_offset import measure_translation_offset_with_tier

ROOT = Path(__file__).resolve().parents[1] / "local_test_data"
DAY = "terrestrial_daytime_2026-12-02"
DUSK = "terrestrial_dusk_2026-12-02"

#: set directory -> group name -> frame files of ONE static scene (relative to the set).
#: Groups starting with "guide" come from the colour Guide camera.
SETS: dict[str, dict[str, list[str]]] = {
    DAY: {
        "guide_8dc5b540": [f"8dc5b540/frame_{i}.fits" for i in (3, 4, 5)],
        "main_8dc5b540": [f"8dc5b540/frame_{i}.fits" for i in (0, 1, 2)],
        "guide_657d6f56": [f"657d6f56/frame_{i}.fits" for i in (3, 4, 5)],
        "main_657d6f56": [f"657d6f56/frame_{i}.fits" for i in (0, 1, 2)],
    },
    DUSK: {
        "guide_dusk_2s": [f"c427741c/frame_{i}.fits" for i in (3, 4, 5)],
        "main_dusk_2s": [f"c427741c/frame_{i}.fits" for i in (0, 1, 2)],
    },
}

#: Real before/after pairs of calibration steps (Guide): (set, file a, file b, the (dx, dy) the
#: app measured, or None when the second view holds no structure that could be matched).
REAL_PAIRS: list[tuple[str, str, str, tuple[int, int] | None]] = [
    (DUSK, "c427741c/frame_6.fits", "c427741c/frame_7.fits", (210, 9)),
    (DUSK, "c427741c/frame_7.fits", "c427741c/frame_8.fits", (0, 0)),
    (DUSK, "c427741c/frame_8.fits", "c427741c/frame_9.fits", None),
    (DAY, "657d6f56/frame_7.fits", "657d6f56/frame_9.fits", (198, 5)),
    (DAY, "657d6f56/frame_10.fits", "657d6f56/frame_11.fits", (266, 12)),
]

#: (dx, dy) of the scene between the two frames, in pixels of the full frame.
SHIFTS = [(40, 0), (130, 0), (260, 0), (0, 130), (90, 60), (-130, 40), (200, -80)]
TOLERANCE_PX = 3.0


def load(path: Path, *, colour: bool = False) -> np.ndarray:
    """The frame as Mount Align sees it: a colour camera's raw mosaic is demosaiced to luma
    first (`CameraPanel._frame_to_mono`); the Guide mosaic is RGGB. Without that the mosaic's
    fixed 2x2 pattern holds nearly all the high-pass energy of the raw frame."""
    data = np.asarray(fits.getdata(path)).astype(np.float64)
    if not colour:
        return data
    luma = rgb_to_luma(demosaic(data.astype(np.float32), BayerPattern.RGGB))
    return np.asarray(luma, dtype=np.float64)


def pair(a: np.ndarray, b: np.ndarray, dx: int, dy: int) -> tuple[np.ndarray, np.ndarray]:
    """`a`, then `b` after the scene moved by (-dx, -dy) (content enters, none repeats)."""
    h, w = a.shape
    ax, ay = abs(dx), abs(dy)
    ys_a = slice(0, h - ay) if dy >= 0 else slice(ay, h)
    ys_b = slice(ay, h) if dy >= 0 else slice(0, h - ay)
    xs_a = slice(0, w - ax) if dx >= 0 else slice(ax, w)
    xs_b = slice(ax, w) if dx >= 0 else slice(0, w - ax)
    return a[ys_a, xs_a], b[ys_b, xs_b]


def evaluate(frames: list[np.ndarray]) -> list[tuple[str, tuple[int, int]]]:
    """One (outcome, shift) per pair; outcome 'ok' | 'none' | 'wrong'."""
    outcomes = []
    for index, a in enumerate(frames):
        b = frames[(index + 1) % len(frames)]
        for dx, dy in SHIFTS:
            before, after = pair(a, b, dx, dy)
            offset, _tier = measure_translation_offset_with_tier(before, after)
            if offset is None:
                outcomes.append(("none", (dx, dy)))
            elif abs(offset.dx_px + dx) <= TOLERANCE_PX and abs(offset.dy_px + dy) <= TOLERANCE_PX:
                outcomes.append(("ok", (dx, dy)))
            else:
                outcomes.append(("wrong", (dx, dy)))
    return outcomes


def evaluate_real_pairs() -> tuple[int, int]:
    good = checked = 0
    for set_name, file_a, file_b, expected in REAL_PAIRS:
        base = ROOT / set_name
        if not base.is_dir():
            continue
        checked += 1
        a = load(base / file_a, colour=True)
        b = load(base / file_b, colour=True)
        offset, tier = measure_translation_offset_with_tier(a, b)
        got = None if offset is None else (round(offset.dx_px), round(offset.dy_px))
        if expected is None:
            right = got is None
        else:
            right = (
                got is not None
                and abs(got[0] - expected[0]) <= TOLERANCE_PX
                and abs(got[1] - expected[1]) <= TOLERANCE_PX
            )
        good += right
        verdict = "OK" if right else "WRONG"
        print(f"real pair {file_a} -> {file_b}: expected {expected} got {got} ({tier}) {verdict}")
    return good, checked


def main(names: list[str]) -> int:
    total = ok = 0
    for set_name, groups in SETS.items():
        if names and set_name not in names:
            continue
        base = ROOT / set_name
        if not base.is_dir():
            print(f"{set_name}: not present")
            continue
        for group, files in groups.items():
            frames = [load(base / name, colour=group.startswith("guide")) for name in files]
            outcomes = evaluate(frames)
            kinds = [kind for kind, _shift in outcomes]
            total += len(outcomes)
            ok += kinds.count("ok")
            print(
                f"{set_name}/{group}: ok {kinds.count('ok')}/{len(outcomes)}  "
                f"none {kinds.count('none')}  wrong {kinds.count('wrong')}",
                flush=True,
            )
    real_ok, real_total = evaluate_real_pairs()
    print(f"REAL PAIRS ok {real_ok}/{real_total}")
    print(f"TOTAL ok {ok}/{total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
