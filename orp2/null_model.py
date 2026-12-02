"""Null models for the Rank-1 / mINP divergence.

The KSC paper's central observation -- under occlusion Rank-1 is retained far
better than mINP -- has a trivial component: Rank-1 looks at the BEST of a
query's k positives and INP at the WORST, so any degradation that makes every
positive a little harder moves the minimum of k ranks less than the maximum.
These models quantify that component so the paper can report only what is
left over.

1. ``iid_null`` (the k null model). Keep each query's k and gallery size, but
   draw its positives' negative-ranks i.i.d. from the cell's pooled
   single-positive distribution (normalised by the number of negatives). The
   result is what R@1 / mAP / mINP would be if the positives of a query were
   independent draws of the cell's typical difficulty -- i.e. if the
   divergence were nothing but "min vs max of k". Computed from positive ranks
   alone, so it needs no features and runs on the released KSC per-query files.

2. ``k_subsample``. Evaluate every query with exactly k' positives (drop the
   others from its ranking). Shows how Div scales with k on real data.
   Removing positive j from the gallery does not change the negative-rank of
   any other positive, so this too only needs the positive ranks.

3. ``score_noise_null``. Add i.i.d. Gaussian noise to the clean similarity
   matrix, with sigma calibrated so Rank-1 drops as much as in an occlusion
   cell. An unstructured, model-free degradation: if occlusion's Div at
   matched Rank-1 is no larger than this, nothing occlusion-specific is left.
   Needs the clean feature matrices (``orp2.cli.score --save-features``).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .metrics import KS, from_negative_ranks, negative_ranks, per_query

KEYS = ("hit1", "hit5", "hit10", "ap", "inp")


# --------------------------------------------------------------------------- #
# 1. k null model                                                              #
# --------------------------------------------------------------------------- #
def pooled_negative_fractions(pos_ranks: Sequence[Sequence[int]], n_gallery: int
                              ) -> np.ndarray:
    """All positives' negative-ranks of a cell, as fractions of the negatives."""
    fr = []
    for neg in negative_ranks(pos_ranks):
        n_neg = n_gallery - neg.size
        fr.append(neg / max(n_neg, 1))
    return np.concatenate(fr)


def iid_null(pos_ranks: Sequence[Sequence[int]], n_gallery: int,
             n_mc: int = 256, seed: int = 0,
             pool: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Expected per-query metrics when a query's positives are i.i.d. draws.

    ``pool`` (fractions in [0, 1)) defaults to the cell's own pooled
    negative-rank fractions. Returns per-query expectations (Monte-Carlo mean
    over ``n_mc`` draws) for hit1/hit5/hit10/ap/inp, aligned with
    ``pos_ranks``.
    """
    rng = np.random.default_rng(seed)
    if pool is None:
        pool = pooled_negative_fractions(pos_ranks, n_gallery)
    pool = np.asarray(pool, dtype=np.float64)
    ks = np.array([len(p) for p in pos_ranks])
    out = {k: np.empty(len(ks)) for k in KEYS}
    for k in np.unique(ks):
        rows = np.flatnonzero(ks == k)
        n_neg = n_gallery - int(k)
        # (rows, n_mc, k) negative-ranks, sorted along the last axis
        u = pool[rng.integers(0, pool.size, size=(rows.size, n_mc, int(k)))]
        neg = np.sort(np.floor(u * n_neg), axis=-1)
        j = np.arange(1, int(k) + 1)
        r = neg + j                                        # positive ranks
        for kk in KS:
            out[f"hit{kk}"][rows] = (r[..., 0] <= kk).mean(axis=1)
        out["ap"][rows] = (j / r).mean(axis=-1).mean(axis=1)
        out["inp"][rows] = (int(k) / r[..., -1]).mean(axis=1)
    return out


# --------------------------------------------------------------------------- #
# 2. k-subsampling                                                             #
# --------------------------------------------------------------------------- #
def k_subsample(pos_ranks: Sequence[Sequence[int]], k: int, n_rep: int = 20,
                seed: int = 0) -> Dict[str, np.ndarray]:
    """Per-query metrics with exactly ``k`` positives kept (NaN if fewer)."""
    rng = np.random.default_rng(seed)
    negs = negative_ranks(pos_ranks)
    out = {key: np.full(len(negs), np.nan) for key in KEYS}
    for i, neg in enumerate(negs):
        if neg.size < k:
            continue
        acc = {key: 0.0 for key in KEYS}
        for _ in range(n_rep):
            m = from_negative_ranks(rng.choice(neg, size=k, replace=False))
            for key in KEYS:
                acc[key] += m[key]
        for key in KEYS:
            out[key][i] = acc[key] / n_rep
    return out


# --------------------------------------------------------------------------- #
# 3. score-noise null                                                          #
# --------------------------------------------------------------------------- #
def pos_ranks_from_sim(S: np.ndarray, q_pids: Sequence, g_pids: Sequence
                       ) -> List[List[int]]:
    """1-based ranks of every positive; stable sort, as ``eval_protocol``."""
    q = np.asarray(q_pids).astype(str)
    g = np.asarray(g_pids).astype(str)
    out = []
    for i in range(S.shape[0]):
        order = np.argsort(-S[i], kind="stable")
        hit = np.flatnonzero(g[order] == q[i])
        if hit.size:
            out.append((hit + 1).tolist())
    return out


def score_noise_null(S: np.ndarray, q_pids, g_pids, sigma: float,
                     seed: int = 0) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    Sn = (S + rng.normal(0.0, sigma, size=S.shape)).astype(np.float64)
    return per_query(pos_ranks_from_sim(Sn, q_pids, g_pids))


def calibrate_sigma(S: np.ndarray, q_pids, g_pids, target_r1: float,
                    lo: float = 0.0, hi: float = 0.5, iters: int = 18,
                    seed: int = 0) -> float:
    """Bisection on sigma so that mean hit@1 under noise equals ``target_r1``."""
    def r1(s):
        return score_noise_null(S, q_pids, g_pids, s, seed)["hit1"].mean()
    if r1(hi) > target_r1:
        raise ValueError(f"sigma={hi} still leaves R@1 above {target_r1}; raise hi")
    for _ in range(iters):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if r1(mid) > target_r1 else (lo, mid)
    return (lo + hi) / 2
