"""Per-query retrieval metrics and the ORP v2 summary statistics.

Everything is computed from the 1-based ranks of every positive of every query
(``per_query.pos_ranks`` in a ``metrics.json`` written by
``sar_person.eval_protocol`` or ``orp2.cli.score``). From those ranks alone one
can recover R@K, AP, INP *and* the rank of each positive among negatives, which
the null model and single-observation success need.

Definitions (k = number of positives of the query, r_1 < ... < r_k their ranks)
-------------------------------------------------------------------------------
    hit@K  = 1[r_1 <= K]
    AP     = mean_j j / r_j
    INP    = k / r_k                        (Ye et al., TPAMI 2021)
    n_j    = r_j - j                        negatives ranked above positive j
    SO@K   = mean_j 1[n_j + 1 <= K]         single-observation success: the
                                            chance that ONE given view of the
                                            person is in the top K when the
                                            other views are not in the gallery

Summary statistics over the ORP grid (geometries g, nominal coverages c)
-----------------------------------------------------------------------
    AUC_abs(M) = 100 * mean_g trapz_c M(g, c) / (c_max - c_min)     PRIMARY ENDPOINT
    AURC(M)    = 100 * mean_g trapz_c M(g, c) / M(clean) / (c_max - c_min)
    Div(g, c)  = Ret_R@1(g, c) / Ret_mINP(g, c)

``AUC_abs`` is the pre-registered primary endpoint of the journal version: the
KSC paper showed that retention (AURC) cannot rank models -- zero-shot CLIP and
IRRA retain similar fractions of very different clean scores -- while the
absolute mINP an operator gets under occlusion is what a search actually uses.
AURC is kept for continuity with the KSC numbers.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Sequence

import numpy as np

GEOMS = ("torso", "cutout", "foliage")
LEVELS = (10, 20, 30, 40, 50)
GRID = [f"{g}_l{l:02d}" for g in GEOMS for l in LEVELS]
KS = (1, 5, 10)


def cell_name(geom: str, level: float | int) -> str:
    """``("torso", 0.3)`` or ``("torso", 30)`` -> ``"torso_l30"``."""
    lv = int(round(level * 100)) if isinstance(level, float) and level <= 1 else int(level)
    return f"{geom}_l{lv:02d}"


# --------------------------------------------------------------------------- #
# per query                                                                    #
# --------------------------------------------------------------------------- #
def per_query(pos_ranks: Sequence[Sequence[int]], ks: Iterable[int] = KS,
              so_ks: Iterable[int] = (1, 10)) -> Dict[str, np.ndarray]:
    """Per-query metric vectors from 1-based positive ranks.

    ``pos_ranks[i]`` must be the sorted ranks of query i's positives (the
    format ``eval_protocol.rank_metrics`` writes). Queries without a positive
    are not allowed here: ``rank_metrics`` already drops them.
    """
    n = len(pos_ranks)
    out = {f"hit{k}": np.empty(n) for k in ks}
    out.update({"ap": np.empty(n), "inp": np.empty(n), "k": np.empty(n)})
    out.update({f"so{k}": np.empty(n) for k in so_ks})
    for i, pr in enumerate(pos_ranks):
        r = np.asarray(pr, dtype=np.float64)
        if r.size == 0:
            raise ValueError(f"query {i} has no positive")
        if np.any(np.diff(r) <= 0):
            r = np.sort(r)
        j = np.arange(1, r.size + 1)
        for k in ks:
            out[f"hit{k}"][i] = float(r[0] <= k)
        out["ap"][i] = float(np.mean(j / r))
        out["inp"][i] = float(r.size / r[-1])
        out["k"][i] = r.size
        neg = r - j                                       # negatives above positive j
        for k in so_ks:
            out[f"so{k}"][i] = float(np.mean(neg + 1 <= k))
    return out


def negative_ranks(pos_ranks: Sequence[Sequence[int]]) -> List[np.ndarray]:
    """For each query, the number of negatives ranked above each positive."""
    out = []
    for pr in pos_ranks:
        r = np.sort(np.asarray(pr, dtype=np.int64))
        out.append(r - np.arange(1, r.size + 1))
    return out


def from_negative_ranks(neg: np.ndarray, ks: Iterable[int] = KS) -> Dict[str, float]:
    """Metrics of one query whose positives have negative-ranks ``neg``.

    Inverse of :func:`negative_ranks`: sorting the negative-ranks and adding
    j gives back the positive ranks. Used by the null model, which draws
    negative-ranks and needs the implied AP / INP / hit.
    """
    n = np.sort(np.asarray(neg, dtype=np.float64))
    j = np.arange(1, n.size + 1)
    r = n + j
    out = {f"hit{k}": float(r[0] <= k) for k in ks}
    out["ap"] = float(np.mean(j / r))
    out["inp"] = float(n.size / r[-1])
    return out


# --------------------------------------------------------------------------- #
# grid summaries                                                               #
# --------------------------------------------------------------------------- #
def _trapz_mean(y: Sequence[float], x: Sequence[float]) -> float:
    """Trapezoid area under y(x) divided by the x-range (= average height)."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    return float(np.sum((y[1:] + y[:-1]) * np.diff(x) / 2) / (x[-1] - x[0]))


def auc_abs(cell_values: Mapping[str, float], geoms: Sequence[str] = GEOMS,
            levels: Sequence[int] = LEVELS) -> float:
    """Primary endpoint: 100 x average absolute metric over the grid.

    ``cell_values`` maps cell names (``torso_l10`` ...) to the metric as a
    fraction in [0, 1].
    """
    x = [l / 100 for l in levels]
    return 100.0 * float(np.mean([
        _trapz_mean([cell_values[cell_name(g, l)] for l in levels], x)
        for g in geoms]))


def aurc(cell_values: Mapping[str, float], clean: float,
         geoms: Sequence[str] = GEOMS, levels: Sequence[int] = LEVELS) -> float:
    """Retention AURC of the KSC paper (clean value is the denominator only).

    Identical to ``analysis/orp.py::aurc_from_ret`` for the default grid,
    because every level step there is 0.1.
    """
    return auc_abs({c: v / clean for c, v in cell_values.items()}, geoms, levels)


def retention(cell_values: Mapping[str, float], clean: float) -> Dict[str, float]:
    return {c: v / clean for c, v in cell_values.items()}


def divergence(r1_cells: Mapping[str, float], r1_clean: float,
               minp_cells: Mapping[str, float], minp_clean: float
               ) -> Dict[str, float]:
    """Div(g, c) = Ret_R@1 / Ret_mINP for every cell present in both maps."""
    return {c: (r1_cells[c] / r1_clean) / (minp_cells[c] / minp_clean)
            for c in r1_cells if c in minp_cells}
