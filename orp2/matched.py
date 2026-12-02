"""Read a degradation curve at a matched Rank-1 retention.

An occlusion cell and a control cell are comparable only if they cost the same
amount of Rank-1. Instead of searching a control severity per (model, cell),
every control is scored on a severity grid and its curve is interpolated:

    points  (Ret_R@1(L), Y(L)) for the clean point (1, Y_clean) and every level L
    query   Y at Ret_R@1 = target (the occlusion cell's Ret_R@1)

Linear interpolation in Ret_R@1 after sorting the points by it. A target
outside the range the control reached returns NaN rather than an
extrapolation: "the control never degraded this model that much" is a fact to
report, not to paper over.
"""
from __future__ import annotations

import numpy as np


def interp_at(target: float, x: np.ndarray, y: np.ndarray) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 2 or not (x.min() <= target <= x.max()):
        return float("nan")
    o = np.argsort(x, kind="stable")
    return float(np.interp(target, x[o], y[o]))


def interp_rep(target: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Replicate-wise :func:`interp_at`.

    target (B+1,), X and Y (B+1, P) -> (B+1,). Row b of X/Y is the control
    curve computed under bootstrap replicate b, so the interval of a matched
    comparison includes the uncertainty of the control curve too.
    """
    return np.array([interp_at(t, x, y) for t, x, y in zip(target, X, Y)])


def monotone_violations(x: np.ndarray) -> int:
    """How often Ret_R@1 goes UP with severity (should be ~0 for a sane grid)."""
    x = np.asarray(x, float)
    return int(np.sum(np.diff(x) > 1e-9))
