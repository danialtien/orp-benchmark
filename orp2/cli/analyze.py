"""All plan-B tables from the scored cells, with paired identity-bootstrap CIs.

    python -m orp2.cli.analyze --root runs_v2 --config configs/v2/orp_v2.yaml --out results_v2

Writes to ``--out``:

    summary.csv          per (model, benchmark): clean R@1/mAP/mINP, primary
                         endpoint AUC_abs(mINP) [CI], AUC_abs(R@1), AURC(mINP),
                         AUC_abs(SO@10), mean Div
    decomposition.json   per cell: log Div_occ = null + degradation + excess
    h2.csv               G1 / H2: grid-mean occlusion excess over each control
    comparisons.csv      configured pairs (C1 vs its control, remedy vs base):
                         d AUC_abs(mINP) [CI], d clean R@1 [CI], G3 verdict
    tau.json             H3: Kendall tau between metric rankings on ORP and
                         the matched NOMAD low-visibility bucket
    report.md            the same, readable
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from orp2 import bootstrap as BS
from orp2.decompose import decompose, h2_verdict
from orp2.metrics import GEOMS, LEVELS, cell_name
from orp2.ranking import tau_bootstrap
from orp2.runs import Run, discover, load_run


def grid_cells(cfg) -> List[str]:
    g = cfg["grid"]
    return [cell_name(x, int(round(100 * c))) for x in g["geometries"] for c in g["coverages"]]


def auc_rep(run: Run, w: BS.Weights, key: str, cfg, relative: bool = False) -> np.ndarray:
    geoms = cfg["grid"]["geometries"]
    levels = [int(round(100 * c)) for c in cfg["grid"]["coverages"]]
    x = np.array(levels) / 100
    clean = w.mean(run.cells["clean"].data[key])
    tot = 0.0
    for gm in geoms:
        Y = np.stack([w.mean(run.cells[cell_name(gm, l)].data[key]) for l in levels], 1)
        if relative:
            Y = Y / clean[:, None]
        tot = tot + np.sum((Y[:, 1:] + Y[:, :-1]) * np.diff(x) / 2, axis=1) / (x[-1] - x[0])
    return 100 * tot / len(geoms)


def clean_rep(run: Run, w: BS.Weights, key: str) -> np.ndarray:
    return 100 * w.mean(run.cells["clean"].data[key])


def _row(s: Dict) -> str:
    return f"{s['est']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}]"


def main(argv=None):
    import yaml
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default="runs_v2")
    ap.add_argument("--config", default="configs/v2/orp_v2.yaml")
    ap.add_argument("--out", default="results_v2")
    ap.add_argument("--B", type=int, default=None)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    B = a.B or cfg["statistics"]["bootstrap_B"]
    seed = cfg["statistics"]["seed"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cells = grid_cells(cfg)
    kinds = cfg["degradation_control"]["kinds"]
    dlevels = [int(round(100 * l)) for l in cfg["degradation_control"]["levels"]]

    runs: Dict[tuple, Run] = {}
    for model, benches in discover(Path(a.root)).items():
        for b in benches:
            if b in cfg["benchmarks"]:
                try:
                    r = load_run(Path(a.root), model, b)
                except (ValueError, FileNotFoundError) as e:
                    print(f"[skip] {model}/{b}: {e}")
                    continue
                if r.has("clean", *cells):
                    runs[(model, b)] = r
                else:
                    print(f"[skip] {model}/{b}: incomplete grid")
    weights: Dict[str, BS.Weights] = {}
    for (m, b), r in runs.items():
        if b not in weights:
            weights[b] = BS.identity_weights(r.query_pids, B=B, seed=seed)

    # ---- summary + decomposition -------------------------------------------
    summary, decomp, h2rows = [], {}, []
    for (m, b), r in sorted(runs.items()):
        w = weights[b]
        if len(r.query_pids) != len(w.inv):
            print(f"[skip] {m}/{b}: query set differs from the benchmark's first model")
            continue
        prim = BS.summarize(auc_rep(r, w, "inp", cfg))
        row = {"model": m, "benchmark": b,
               "clean_R1": clean_rep(r, w, "hit1")[0], "clean_mAP": clean_rep(r, w, "ap")[0],
               "clean_mINP": clean_rep(r, w, "inp")[0],
               "AUCabs_mINP": prim["est"], "AUCabs_mINP_lo": prim["lo"], "AUCabs_mINP_hi": prim["hi"],
               "AUCabs_R1": auc_rep(r, w, "hit1", cfg)[0],
               "AURC_mINP": auc_rep(r, w, "inp", cfg, relative=True)[0],
               "AUCabs_SO10": auc_rep(r, w, "so10", cfg)[0]}
        summary.append(row)
        if any(f"deg_{k}_l{l:02d}" in r.cells for k in kinds for l in dlevels):
            d = decompose(r, w, kinds, dlevels, cells, n_mc=cfg["null_model"]["n_mc"], seed=seed)
            decomp[f"{m}/{b}"] = d
            for ctrl in ["null", "deg_max", *[f"deg_{k}" for k in d["kinds"]]]:
                v = h2_verdict(d, ctrl)
                h2rows.append({"model": m, "benchmark": b, "control": ctrl, **v})

    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        if summary:
            wr = csv.DictWriter(f, fieldnames=list(summary[0]))
            wr.writeheader()
            wr.writerows(summary)

    def _jsonable(o):
        if isinstance(o, dict):
            return {k: _jsonable(v) for k, v in o.items()}
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o
    (out / "decomposition.json").write_text(json.dumps(_jsonable(decomp), indent=1), encoding="utf-8")
    with open(out / "h2.csv", "w", newline="", encoding="utf-8") as f:
        if h2rows:
            wr = csv.DictWriter(f, fieldnames=sorted({k for r_ in h2rows for k in r_}))
            wr.writeheader()
            wr.writerows(h2rows)

    # ---- pairwise comparisons (G3) -----------------------------------------
    comp = []
    for pair in cfg.get("comparisons", []):
        base, new = pair["base"], pair["new"]
        for b in cfg["benchmarks"]:
            if (base, b) not in runs or (new, b) not in runs:
                continue
            w = weights[b]
            ra, rb = runs[(base, b)], runs[(new, b)]
            d_auc = BS.summarize(auc_rep(rb, w, "inp", cfg) - auc_rep(ra, w, "inp", cfg))
            d_r1 = BS.summarize(clean_rep(rb, w, "hit1") - clean_rep(ra, w, "hit1"))
            g3 = cfg["gates"]["G3"]
            ok = bool(d_auc["lo"] > 0 and d_r1["est"] >= -g3["max_clean_r1_drop"])
            comp.append({"base": base, "new": new, "benchmark": b,
                         "d_AUCabs_mINP": _row(d_auc), "d_clean_R1": _row(d_r1),
                         "G3_pass": ok})
    with open(out / "comparisons.csv", "w", newline="", encoding="utf-8") as f:
        if comp:
            wr = csv.DictWriter(f, fieldnames=list(comp[0]))
            wr.writeheader()
            wr.writerows(comp)

    # ---- H3: ranking agreement with real occlusion ------------------------
    tau = {}
    nm = cfg.get("nomad_matched")
    if nm:
        real = {}
        for model in {m for (m, _) in runs}:
            try:
                rn = load_run(Path(a.root), model, nm["benchmark"], cells=[nm["low_bin_cell"]])
            except (FileNotFoundError, ValueError):
                continue
            wn = BS.unit_weights(len(rn.query_pids), B=B, seed=seed)
            real[model] = 100 * wn.mean(rn.cells[nm["low_bin_cell"]].data["inp"])
        for b in cfg["benchmarks"]:
            if b not in weights:
                continue
            w = weights[b]
            cands = {
                "AUCabs_mINP": {m: auc_rep(r, w, "inp", cfg) for (m, bb), r in runs.items() if bb == b},
                "AURC_mINP": {m: auc_rep(r, w, "inp", cfg, True) for (m, bb), r in runs.items() if bb == b},
                "AUCabs_R1": {m: auc_rep(r, w, "hit1", cfg) for (m, bb), r in runs.items() if bb == b},
                "clean_R1": {m: clean_rep(r, w, "hit1") for (m, bb), r in runs.items() if bb == b},
            }
            for metric, scores in cands.items():
                common = [m for m in scores if m in real]
                if len(common) >= 3:
                    s = tau_bootstrap({m: scores[m] for m in common}, {m: real[m] for m in common})
                    tau[f"{b}/{metric}"] = {"tau": float(s["est"]), "lo": float(s["lo"]),
                                            "hi": float(s["hi"]), "models": s["models"]}
    (out / "tau.json").write_text(json.dumps(tau, indent=1), encoding="utf-8")

    # ---- report -----------------------------------------------------------
    L = ["# ORP v2 results", "", f"Bootstrap: paired identity-level, B = {B}, seed {seed}.", "",
         "## Summary (primary endpoint: AUC_abs(mINP))", "",
         "| model | bench | clean R@1 | clean mINP | AUC_abs mINP [95% CI] | AURC mINP | AUC_abs SO@10 |",
         "|---|---|---|---|---|---|---|"]
    for r_ in summary:
        L.append(f"| {r_['model']} | {r_['benchmark']} | {r_['clean_R1']:.2f} | {r_['clean_mINP']:.2f} | "
                 f"{r_['AUCabs_mINP']:.2f} [{r_['AUCabs_mINP_lo']:.2f}, {r_['AUCabs_mINP_hi']:.2f}] | "
                 f"{r_['AURC_mINP']:.2f} | {r_['AUCabs_SO10']:.2f} |")
    if h2rows:
        L += ["", "## H2 / G1: grid-mean occlusion excess in log Div", "",
              "| model | bench | control | excess [95% CI] | pass |", "|---|---|---|---|---|"]
        for h in h2rows:
            if h.get("est") is not None:
                L.append(f"| {h['model']} | {h['benchmark']} | {h['control']} | "
                         f"{h['est']:.3f} [{h['lo']:.3f}, {h['hi']:.3f}] | {h['pass']} |")
    if comp:
        L += ["", "## Comparisons / G3", "", "| base | new | bench | d AUC_abs mINP | d clean R@1 | G3 |",
              "|---|---|---|---|---|---|"]
        for c in comp:
            L.append(f"| {c['base']} | {c['new']} | {c['benchmark']} | {c['d_AUCabs_mINP']} | "
                     f"{c['d_clean_R1']} | {c['G3_pass']} |")
    if tau:
        L += ["", "## H3: Kendall tau vs matched NOMAD", "", "| bench/metric | tau [95% CI] | models |",
              "|---|---|---|"]
        for k, v in tau.items():
            L.append(f"| {k} | {v['tau']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}] | {len(v['models'])} |")
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[analyze] {len(runs)} (model, benchmark) runs -> {out}/report.md")


if __name__ == "__main__":
    main()
