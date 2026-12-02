"""Paired identity-level (cluster) bootstrap for any per-query statistic.

Same scheme as ``analysis/orp.py`` in the KSC release, generalised from the
fixed 15-cell grid to any set of cells and any statistic:

* the resampling unit is the test identity (queries of one person share
  gallery images, so they are not independent);
* replicate b draws n_id identities with replacement; every query inherits the
  multiplicity of its identity;
* a statistic is computed from weighted means *inside* each replicate, so
  ratios (retention, Div) and areas (AUC) get correct intervals;
* row 0 of every replicate array is the full sample (the point estimate);
* comparisons are PAIRED: build the weights once and reuse them for every
  model scored on the same queries.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Sequence

import numpy as np


@dataclass
class Weights:
    inv: np.ndarray          # query -> identity index
    n_id: int
    W: np.ndarray            # (B+1, n_id); row 0 = ones (full sample)
    den: np.ndarray          # (B+1,) weighted number of queries

    @property
    def B(self) -> int:
        return self.W.shape[0] - 1

    def mean(self, x: np.ndarray) -> np.ndarray:
        """Weighted mean of a per-query vector for every replicate -> (B+1,)."""
        x = np.asarray(x, dtype=np.float64)
        return (self.W @ np.bincount(self.inv, weights=x, minlength=self.n_id)) / self.den

    def means(self, X: np.ndarray) -> np.ndarray:
        """(C, Q) per-query matrix -> (B+1, C) replicate means."""
        return np.stack([self.mean(x) for x in np.atleast_2d(X)], axis=1)


def identity_weights(query_pids: Sequence, B: int = 2000, seed: int = 0) -> Weights:
    ids, inv = np.unique(np.asarray(query_pids).astype(str), return_inverse=True)
    n_id = len(ids)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(n_id, np.full(n_id, 1.0 / n_id), size=B).astype(np.float64)
    W = np.vstack([np.ones(n_id), W])
    counts = np.bincount(inv, minlength=n_id).astype(np.float64)
    return Weights(inv, n_id, W, W @ counts)


def unit_weights(n: int, B: int = 10000, seed: int = 0) -> Weights:
    """Bootstrap over independent units (e.g. the 20 NOMAD-val actors)."""
    return identity_weights(np.arange(n).astype(str), B=B, seed=seed)


def summarize(rep: np.ndarray, level: float = 0.95) -> Dict:
    """Point estimate (row 0), percentile CI and one-sided tail masses."""
    rep = np.asarray(rep, dtype=np.float64)
    a = (1 - level) / 2
    lo, hi = np.nanpercentile(rep[1:], [100 * a, 100 * (1 - a)], axis=0)
    return {"est": rep[0], "lo": lo, "hi": hi,
            "sd": np.nanstd(rep[1:], axis=0, ddof=1),
            "p_le_0": np.nanmean(rep[1:] <= 0, axis=0),
            "excludes_0": (lo > 0) | (hi < 0)}


def fmt(s: Dict, nd: int = 2) -> str:
    return f"{s['est']:+.{nd}f} [{s['lo']:.{nd}f}, {s['hi']:.{nd}f}]"


def paired(stat: Callable[[Weights, object], np.ndarray], a, b, w: Weights) -> Dict:
    """CI of stat(b) - stat(a) with the same resamples for both."""
    return summarize(stat(w, b) - stat(w, a))
