"""Does a metric rank models the way real occlusion does? (H3)

For each candidate metric (absolute-mINP AUC, mINP-AURC retention, Rank-1 AUC,
clean R@1 ...) the models are ranked on the synthetic ORP grid, and the ranking
is compared with the models' ranking on real occlusion (NOMAD, pose- and
crop-size-matched, low-visibility bucket) by Kendall's tau-b.

Uncertainty: replicate b of the ORP score of every model uses the same ground
identity resample, and replicate b of the NOMAD score the same actor resample;
tau is computed per replicate. With 5-6 models tau moves in steps of ~0.07-0.13
and its interval is wide -- that is the honest size of the evidence, and it is
why the paper reports the interval and the per-model scatter, not tau alone.
"""
from __future__ import annotations

from typing import Dict, Mapping, Sequence

import numpy as np

from .bootstrap import summarize


def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = x.size
    if n < 3:
        return float("nan")
    dx = np.sign(x[:, None] - x[None, :])
    dy = np.sign(y[:, None] - y[None, :])
    iu = np.triu_indices(n, 1)
    dx, dy = dx[iu], dy[iu]
    conc = np.sum(dx * dy)
    tx, ty = np.sum(dx != 0), np.sum(dy != 0)
    if tx == 0 or ty == 0:
        return float("nan")
    return float(conc / np.sqrt(tx * ty))


def tau_bootstrap(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray]) -> Dict:
    """``a``/``b``: model -> (B+1,) replicate scores (same B). Paired by model."""
    models = [m for m in a if m in b]
    A = np.stack([a[m] for m in models], 1)
    Bm = np.stack([b[m] for m in models], 1)
    taus = np.array([kendall_tau_b(x, y) for x, y in zip(A, Bm)])
    s = summarize(taus)
    s["models"] = models
    s["n_models"] = len(models)
    return s
