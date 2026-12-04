"""Decompose the Rank-1 / mINP divergence of every occlusion cell.

For an occlusion cell c of one model on one benchmark (all in log space so the
parts add up):

    log Div_occ(c)                      observed:  log Ret_R@1 - log Ret_mINP
  = log Div_null(c)                     k null: positives i.i.d. at the cell's
                                        own single-positive difficulty
  + [log Div_deg(c) - log Div_null(c)]  what a generic degradation adds at the
                                        same Rank-1 cost
  + [log Div_occ(c) - log Div_deg(c)]   OCCLUSION EXCESS -- the part the paper
                                        may attribute to occlusion itself

``Div_deg(c)`` is the degradation curve read at Ret_R@1 = Ret_R@1_occ(c)
(``orp2.matched``). With several control kinds, the conservative control is
the one with the LARGEST matched divergence in each cell (``deg_max``); the
H2 test uses it, so occlusion has to beat every generic degradation.

All quantities are recomputed inside every bootstrap replicate (paired over
identities), so their intervals include the uncertainty of the clean point,
of the control curves and of the occlusion cell.
"""
from __future__ import annotations

import warnings
from typing import Dict, List, Sequence

import numpy as np

from . import null_model as N
from .bootstrap import Weights, summarize
from .matched import interp_rep
from .metrics import GRID
from .runs import Run


def _rep(run: Run, cell: str, key: str, w: Weights) -> np.ndarray:
    return w.mean(run.cells[cell].data[key])


def _log_div(r1: np.ndarray, minp: np.ndarray, r1c: np.ndarray, mc: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(r1 / r1c) - np.log(minp / mc)


def null_cells(run: Run, cells: Sequence[str], n_mc: int = 256, seed: int = 0
               ) -> Dict[str, Dict[str, np.ndarray]]:
    """Per-query k-null expectations for the clean cell and ``cells``."""
    out = {}
    for c in ["clean", *cells]:
        cell = run.cells[c]
        out[c] = N.iid_null(cell.pos_ranks, cell.n_gallery, n_mc=n_mc, seed=seed)
    return out


def decompose(run: Run, w: Weights, kinds: Sequence[str],
              levels: Sequence[int], cells: Sequence[str] = GRID,
              n_mc: int = 256, seed: int = 0) -> Dict:
    """Replicate arrays and summaries for every occlusion cell.

    Control cells are expected under the names ``deg_<kind>_l<NN>``.
    A replicate that resamples away every Rank-1 hit makes a ratio undefined;
    it becomes NaN and is ignored by the percentile summaries.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return _decompose(run, w, kinds, levels, cells, n_mc, seed)


def _decompose(run, w, kinds, levels, cells, n_mc, seed) -> Dict:
    r1c, mc = _rep(run, "clean", "hit1", w), _rep(run, "clean", "inp", w)
    nul = null_cells(run, cells, n_mc=n_mc, seed=seed)
    n_r1c, n_mc_ = w.mean(nul["clean"]["hit1"]), w.mean(nul["clean"]["inp"])

    # control curves: X = Ret_R@1, Y = log Div, clean point included
    curves = {}
    for k in kinds:
        names = [f"deg_{k}_l{l:02d}" for l in levels if f"deg_{k}_l{l:02d}" in run.cells]
        if not names:
            continue
        X = [np.ones_like(r1c)]
        Y = [np.zeros_like(r1c)]
        for nm in names:
            r1, mi = _rep(run, nm, "hit1", w), _rep(run, nm, "inp", w)
            X.append(r1 / r1c)
            Y.append(_log_div(r1, mi, r1c, mc))
        curves[k] = (np.stack(X, 1), np.stack(Y, 1))

    per_cell: Dict[str, Dict] = {}
    excess_rows: Dict[str, List[np.ndarray]] = {"null": [], "deg_max": [],
                                                **{f"deg_{k}": [] for k in curves}}
    row_cells: Dict[str, List[str]] = {k: [] for k in excess_rows}   # cell of each row (per-geometry means)
    for c in cells:
        if c not in run.cells:
            continue
        r1, mi = _rep(run, c, "hit1", w), _rep(run, c, "inp", w)
        with np.errstate(divide="ignore", invalid="ignore"):
            ret_r1 = r1 / r1c
        occ = _log_div(r1, mi, r1c, mc)
        nl = _log_div(w.mean(nul[c]["hit1"]), w.mean(nul[c]["inp"]), n_r1c, n_mc_)
        rec = {"ret_r1": summarize(ret_r1), "log_div_occ": summarize(occ),
               "log_div_null": summarize(nl), "excess_vs_null": summarize(occ - nl)}
        excess_rows["null"].append(occ - nl)
        row_cells["null"].append(c)
        degs = []
        for k, (X, Y) in curves.items():
            d = interp_rep(ret_r1, X, Y)
            degs.append(d)
            rec[f"log_div_deg_{k}"] = summarize(d)
            rec[f"excess_vs_deg_{k}"] = summarize(occ - d)
            excess_rows[f"deg_{k}"].append(occ - d)
            row_cells[f"deg_{k}"].append(c)
        if degs:
            with warnings.catch_warnings():            # all-NaN = no control reached this R@1
                warnings.simplefilter("ignore", RuntimeWarning)
                dmax = np.nanmax(np.stack(degs), axis=0)
            rec["log_div_deg_max"] = summarize(dmax)
            rec["excess_vs_deg_max"] = summarize(occ - dmax)
            excess_rows["deg_max"].append(occ - dmax)
            row_cells["deg_max"].append(c)
        per_cell[c] = rec

    grid: Dict = {}
    by_geom: Dict[str, Dict] = {}
    for k, rows in excess_rows.items():
        if not rows:
            continue
        M = np.stack(rows, 1)                           # (B+1, n_cells)
        grid.update(_grid_mean(M, k))
        geoms = [geom_of(c) for c in row_cells[k]]
        for g in dict.fromkeys(geoms):                  # per occluder geometry, same statistic
            cols = [i for i, gg in enumerate(geoms) if gg == g]
            by_geom.setdefault(g, {}).update(_grid_mean(M[:, cols], k))
    return {"model": run.model, "benchmark": run.benchmark, "cells": per_cell,
            "grid": grid, "by_geometry": by_geom, "kinds": list(curves), "B": w.B}


def geom_of(cell: str) -> str:
    """'foliage_l30' -> 'foliage'."""
    return cell.rsplit("_l", 1)[0]


def _grid_mean(M: np.ndarray, k: str) -> Dict:
    """Mean excess over the matched cells of M (B+1, n), NaN = unmatched cell."""
    n = int(np.isfinite(M[0]).sum())
    out: Dict = {f"n_cells_matched_{k}": n, f"n_cells_{k}": int(M.shape[1])}
    if n:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out[f"mean_excess_vs_{k}"] = summarize(np.nanmean(M, axis=1))
    return out


def h2_verdict(dec: Dict, control: str = "deg_max", geometry: str | None = None) -> Dict:
    """G1 / H2: grid-mean occlusion excess over ``control``, CI must exclude 0.

    ``geometry`` restricts the mean to one occluder shape (descriptive; G1
    itself is the whole-grid mean).
    """
    g = dec["grid"] if geometry is None else dec.get("by_geometry", {}).get(geometry, {})
    n = g.get(f"n_cells_matched_{control}")
    s = g.get(f"mean_excess_vs_{control}")
    if s is None:
        return {"pass": None, "reason": f"no matched {control} cells", "n_cells": n or 0,
                "n_cells_total": g.get(f"n_cells_{control}")}
    return {"pass": bool(s["lo"] > 0), "est": float(s["est"]), "lo": float(s["lo"]),
            "hi": float(s["hi"]), "n_cells": n, "n_cells_total": g.get(f"n_cells_{control}")}
