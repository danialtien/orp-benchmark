"""Real-occlusion check on NOMAD with pose, altitude and crop size held fixed.

The KSC analysis found NOMAD's visibility buckets confounded: the 50 %-visible
crops are mostly people hiding or lying down and are smaller (median height
128 vs 213 px), so a lower score there cannot be pinned on occlusion. This
module builds visibility buckets that are *matched* on the confounders
(coarsened exact matching):

    stratum  = (activity, altitude_m, crop-height tercile)
    for every stratum, every visibility bin keeps the same number of crops
    (the minimum over bins, drawn with a fixed seed); strata missing from any
    bin are dropped entirely

Every bin then has the same activity / altitude / size mix, and the same
gallery size -- so the remaining difference between bins is visibility.

    python -m orp2.nomad_balance --manifest runs/evalsets/nomad_all.json \
        --bins 10-40 50-60 70-80 90-100 --out runs/nomad_matched

writes one EvalSet manifest per bin (``nomad_vis<lo>_<hi>.json``) for
``tools/run_v2.py score`` and a ``balance_report.json`` with the counts per
stratum. Use the actor split that the scored model did NOT train on.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

Bin = Tuple[int, int]


def parse_bins(spec: Sequence[str]) -> List[Bin]:
    out = []
    for s in spec:
        lo, hi = s.split("-")
        out.append((int(lo), int(hi)))
    return out


def bin_of(vis, bins: Sequence[Bin]):
    if vis is None:
        return None
    v = int(round(float(vis)))
    for lo, hi in bins:
        if lo <= v <= hi:
            return (lo, hi)
    return None


def crop_heights(paths: Sequence[str]) -> np.ndarray:
    from PIL import Image
    h = np.empty(len(paths))
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            h[i] = im.size[1]
    return h


def matched_indices(gallery: Sequence[Dict], heights: np.ndarray,
                    bins: Sequence[Bin], seed: int = 0,
                    n_size_bins: int = 3) -> Tuple[Dict[Bin, List[int]], Dict]:
    edges = np.quantile(heights, np.linspace(0, 1, n_size_bins + 1)[1:-1])
    size_bin = np.searchsorted(edges, heights, side="right")
    cells: Dict[tuple, Dict[Bin, List[int]]] = defaultdict(lambda: defaultdict(list))
    for i, g in enumerate(gallery):
        b = bin_of(g.get("visibility"), bins)
        if b is None:
            continue
        stratum = (g.get("activity"), g.get("altitude_m"), int(size_bin[i]))
        cells[stratum][b].append(i)
    out: Dict[Bin, List[int]] = {b: [] for b in bins}
    report = {"strata_kept": 0, "strata_dropped": 0, "per_stratum": []}
    for stratum, by_bin in sorted(cells.items(), key=lambda kv: str(kv[0])):
        n = min(len(by_bin.get(b, [])) for b in bins)
        if n == 0:
            report["strata_dropped"] += 1
            continue
        report["strata_kept"] += 1
        report["per_stratum"].append({"stratum": [str(x) for x in stratum], "n_per_bin": n})
        for b in bins:
            rows = by_bin[b]
            rng = random.Random(f"{seed}:{stratum}:{b}")
            out[b].extend(sorted(rng.sample(rows, n)))
    report["n_per_bin"] = {f"{lo}-{hi}": len(v) for (lo, hi), v in out.items()}
    report["size_edges_px"] = [float(e) for e in edges]
    for b in bins:                                     # balance check
        acts = Counter(gallery[i].get("activity") for i in out[b])
        report.setdefault("activity_mix", {})[f"{b[0]}-{b[1]}"] = dict(acts)
    return out, report


def main(argv=None):
    from sar_person.eval_sets import EvalSet

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", required=True, help="NOMAD EvalSet json (gallery with visibility)")
    ap.add_argument("--bins", nargs="+", default=["10-40", "50-60", "70-80", "90-100"])
    ap.add_argument("--size-bins", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    es = EvalSet.load(a.manifest)
    bins = parse_bins(a.bins)
    h = crop_heights(es.gallery_paths)
    idx, rep = matched_indices(es.gallery, h, bins, a.seed, a.size_bins)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for (lo, hi), rows in idx.items():
        name = f"nomad_vis{lo:03d}_{hi:03d}"
        gal = [es.gallery[i] for i in rows]
        sub = EvalSet(name, gal, list(es.queries),
                      {**es.meta, "derived_from": es.name, "matched_on":
                       ["activity", "altitude_m", f"crop_height_{a.size_bins}tiles"],
                       "visibility_bin": [lo, hi], "seed": a.seed})
        sub.save(out / "manifests" / f"{name}.json")
    (out / "balance_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep["n_per_bin"], indent=2))


if __name__ == "__main__":
    import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1]))  # terminal log -> logs/, see orp2/termlog.py
    from orp2.termlog import start_logging; start_logging()
    main()
