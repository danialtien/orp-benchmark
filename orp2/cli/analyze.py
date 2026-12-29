"""All plan-B tables from the scored cells, with paired identity-bootstrap CIs.

    python -m orp2.cli.analyze --root runs_v2 --config configs/v2/orp_v2.yaml --out results_v2

Writes to ``--out``:

    summary.csv          per (model, benchmark): clean R@1/mAP/mINP, primary
                         endpoint AUC_abs(mINP) [CI], AUC_abs(R@1), AURC(mINP),
                         AUC_abs(SO@10), mean Div
    decomposition.json   per cell: log Div_occ = null + degradation + excess
    h2.csv               H2: mean occlusion excess over each control, for the
                         whole grid and per occluder geometry, on the
                         pre-registered ("prereg") and the extended control levels
    g1.csv               G1 verdict per benchmark and level set: how many
                         in-domain models pass (excess over deg_max, CI > 0)
    comparisons.csv      configured pairs (C1 vs its control, remedy vs base):
                         d AUC_abs(mINP) [CI], d clean R@1 [CI], G3 verdict
    g4.csv               G4: d mINP of every C1 comparison on the OOF cells
    nomad.csv            R@1 / mINP [95% CI] of every model on every matched NOMAD bin
    remedy_transfer.csv  d mINP of every remedy (flip/dba/aqe/kre) on OOF + matched NOMAD (exploratory)
                         (in-domain benchmarks) and the matched NOMAD bins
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


def deg_level_sets(cfg) -> Dict[str, List[int]]:
    """{"prereg": pre-registered levels, "extended": + the 2026-12-04 amendment} in percent."""
    dc = cfg["degradation_control"]
    pre = sorted({int(round(100 * float(l))) for l in dc["levels"]})
    ext = set(pre)
    for lv in (dc.get("extended_levels") or {}).values():
        ext |= {int(round(100 * float(l))) for l in lv}
    return {"prereg": pre, "extended": sorted(ext)}


def in_domain_of(model: str, models: Dict[str, dict], bench: str) -> bool:
    """False only when models.yaml limits the model to other training sets."""
    entry = models.get(model) or models.get(model.split("+")[0]) or {}
    dom = entry.get("in_domain")
    return True if dom is None else bench in dom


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
    level_sets = deg_level_sets(cfg)
    geoms = list(cfg["grid"]["geometries"])
    try:
        from orp2.adapters import load_models
        models_cfg = load_models()
    except (OSError, KeyError, ImportError):
        models_cfg = {}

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
        dom = in_domain_of(m, models_cfg, b)
        row = {"model": m, "benchmark": b, "in_domain": dom,
               "clean_R1": clean_rep(r, w, "hit1")[0], "clean_mAP": clean_rep(r, w, "ap")[0],
               "clean_mINP": clean_rep(r, w, "inp")[0],
               "AUCabs_mINP": prim["est"], "AUCabs_mINP_lo": prim["lo"], "AUCabs_mINP_hi": prim["hi"],
               "AUCabs_R1": auc_rep(r, w, "hit1", cfg)[0],
               "AURC_mINP": auc_rep(r, w, "inp", cfg, relative=True)[0],
               "AUCabs_SO10": auc_rep(r, w, "so10", cfg)[0]}
        summary.append(row)
        has = {ls: any(f"deg_{k}_l{l:02d}" in r.cells for k in kinds for l in lv)
               for ls, lv in level_sets.items()}
        extra = any(f"deg_{k}_l{l:02d}" in r.cells for k in kinds
                    for l in set(level_sets["extended"]) - set(level_sets["prereg"]))
        if not has["prereg"]:
            continue
        n_mc = cfg["null_model"]["n_mc"]
        d_pre = decompose(r, w, kinds, level_sets["prereg"], cells, n_mc=n_mc, seed=seed)
        # until a model's extra levels are scored, its "extended" rows repeat prereg
        # (flagged ext_scored=False) so the G1 count over models stays complete
        d_ext = (decompose(r, w, kinds, level_sets["extended"], cells, n_mc=n_mc, seed=seed)
                 if extra else d_pre)
        decomp[f"{m}/{b}"] = d_ext
        if extra:
            decomp[f"{m}/{b}@prereg"] = d_pre
        for ls, d in (("prereg", d_pre), ("extended", d_ext)):
            for ctrl in ["null", "deg_max", *[f"deg_{k}" for k in d["kinds"]]]:
                for scope in [None, *geoms]:
                    v = h2_verdict(d, ctrl, scope)
                    h2rows.append({"model": m, "benchmark": b, "in_domain": dom, "levels": ls,
                                   "ext_scored": extra, "scope": scope or "grid", "control": ctrl, **v})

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

    # ---- G1: per benchmark and level set, over in-domain models -----------
    g1rows = []
    need = cfg["gates"]["G1"]["min_models"]
    for b in cfg["benchmarks"]:
        for ls in level_sets:
            hs = [h for h in h2rows if h["benchmark"] == b and h["levels"] == ls
                  and h["scope"] == "grid" and h["control"] == "deg_max" and h["in_domain"]]
            if not hs:
                continue
            npass = sum(1 for h in hs if h.get("pass"))
            g1rows.append({"benchmark": b, "levels": ls, "n_models": len(hs), "n_pass": npass,
                           "min_models": need, "G1_pass": npass >= need,
                           "passing": " ".join(h["model"] for h in hs if h.get("pass")),
                           "cells_matched": " ".join(
                               f"{h['model']}:{h.get('n_cells')}/{h.get('n_cells_total')}"
                               + ("" if h["ext_scored"] or ls == "prereg" else "*") for h in hs)})
    with open(out / "g1.csv", "w", newline="", encoding="utf-8") as f:
        if g1rows:
            wr = csv.DictWriter(f, fieldnames=list(g1rows[0]))
            wr.writeheader()
            wr.writerows(g1rows)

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

    # ---- G4: does C1 transfer to out-of-family occluders and real occlusion? --
    # Single cells, so the statistic is d mINP (points) of the cell itself,
    # paired over identities (ORP benchmarks) or over NOMAD actors (one query each).
    g4rows = []
    rtrows = []                      # remedy transfer (exploratory, added 28/12, after the freeze)
    g4cfg = cfg["gates"].get("G4", {})
    bound = float(g4cfg.get("oof_bound", 0.34))
    nm_bench = (cfg.get("nomad_matched") or {}).get("benchmark", "nomad")

    def _cell_delta(base, new, bench, cell, w_fn):
        try:
            ra = load_run(Path(a.root), base, bench, cells=[cell])
            rb = load_run(Path(a.root), new, bench, cells=[cell])
        except (FileNotFoundError, ValueError):
            return None
        ca, cb = ra.cells[cell], rb.cells[cell]
        if not np.array_equal(ca.query_index, cb.query_index):
            print(f"[g4] {base} vs {new} {bench}/{cell}: query sets differ; skipped")
            return None
        w = w_fn(ra)
        d = BS.summarize(100 * (w.mean(cb.data["inp"]) - w.mean(ca.data["inp"])))
        return d, 100 * float(np.mean(ca.data["inp"])), 100 * float(np.mean(cb.data["inp"]))

    for pair in cfg.get("comparisons", []):
        base, new = pair["base"], pair["new"]
        is_remedy = "+" in new       # remedies: exploratory transfer table, not part of G4
        for b in [*cfg["benchmarks"], nm_bench]:
            base_dir = Path(a.root) / base / b
            if not base_dir.is_dir():
                continue
            if b == nm_bench:
                cells_b = sorted(c.name for c in base_dir.iterdir() if c.name.startswith("nomad_vis"))
                w_fn = lambda r: BS.unit_weights(len(r.query_pids), B=B, seed=seed)
            else:
                if not in_domain_of(base, models_cfg, b):
                    continue
                cells_b = sorted(c.name for c in base_dir.iterdir() if c.name.startswith("oof_"))
                w_fn = lambda r: BS.identity_weights(r.query_pids, B=B, seed=seed)
            for cell in cells_b:
                res = _cell_delta(base, new, b, cell, w_fn)
                if res is None:
                    continue
                d, m_a, m_b = res
                kind = "nomad" if b == nm_bench else "oof"
                if is_remedy:
                    rtrows.append({"base": base, "new": new, "remedy": new.split("+", 1)[1], "benchmark": b,
                                   "cell": cell, "kind": kind, "mINP_base": round(m_a, 2),
                                   "mINP_new": round(m_b, 2), "d_mINP": round(d["est"], 3),
                                   "lo": round(d["lo"], 3), "hi": round(d["hi"], 3)})
                    continue
                row = {"base": base, "new": new, "benchmark": b, "cell": cell, "kind": kind,
                       "mINP_base": round(m_a, 2), "mINP_new": round(m_b, 2),
                       "d_mINP": round(d["est"], 3), "lo": round(d["lo"], 3), "hi": round(d["hi"], 3)}
                if kind == "oof":
                    row["pass_point"] = bool(d["est"] > bound)      # pre-registered: gain > +0.34
                    row["pass_ci"] = bool(d["lo"] > bound)          # stricter reading, reported too
                else:
                    row["pass_point"] = bool(d["est"] >= 0)          # pre-registered: >= 0 on matched NOMAD
                    row["pass_ci"] = bool(d["lo"] >= 0)
                g4rows.append(row)
    with open(out / "g4.csv", "w", newline="", encoding="utf-8") as f:
        if g4rows:
            wr = csv.DictWriter(f, fieldnames=list(g4rows[0]))
            wr.writeheader()
            wr.writerows(g4rows)

    with open(out / "remedy_transfer.csv", "w", newline="", encoding="utf-8") as f:
        if rtrows:
            wr = csv.DictWriter(f, fieldnames=list(rtrows[0]))
            wr.writeheader()
            wr.writerows(rtrows)

    # ---- H3: ranking agreement with real occlusion ------------------------
    tau = {}
    nm = cfg.get("nomad_matched")
    if nm:
        real = {}
        nomad_rows = []
        nm_root = Path(a.root)
        for model in sorted(d.name for d in nm_root.iterdir() if (d / nm["benchmark"]).is_dir()):
            mdir = nm_root / model / nm["benchmark"]
            cells = sorted(c.name for c in mdir.iterdir() if c.name.startswith("nomad_vis"))
            for c in cells:          # one bin at a time: the bins need not share one query set
                try:
                    rn = load_run(nm_root, model, nm["benchmark"], cells=[c])
                except (FileNotFoundError, ValueError) as e:
                    print(f"[nomad] {model}/{c}: {e}")
                    continue
                wn = BS.unit_weights(len(rn.query_pids), B=B, seed=seed)
                row = {"model": model, "cell": c, "n_queries": len(rn.query_pids)}
                for k, col in (("hit1", "R1"), ("inp", "mINP")):
                    sm = BS.summarize(100 * wn.mean(rn.cells[c].data[k]))
                    row.update({col: round(sm["est"], 2), f"{col}_lo": round(sm["lo"], 2),
                                f"{col}_hi": round(sm["hi"], 2)})
                nomad_rows.append(row)
        with open(out / "nomad.csv", "w", newline="", encoding="utf-8") as f:
            if nomad_rows:
                wr = csv.DictWriter(f, fieldnames=list(nomad_rows[0]))
                wr.writeheader()
                wr.writerows(nomad_rows)
        for model in {m for (m, _) in runs}:
            if "+" in model:         # H3 was pre-registered on trained models only; remedies stay out
                continue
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
         "| model | bench | domain | clean R@1 | clean mINP | AUC_abs mINP [95% CI] | AURC mINP | AUC_abs SO@10 |",
         "|---|---|---|---|---|---|---|---|"]
    for r_ in summary:
        L.append(f"| {r_['model']} | {r_['benchmark']} | {'in' if r_['in_domain'] else 'cross'} | "
                 f"{r_['clean_R1']:.2f} | {r_['clean_mINP']:.2f} | "
                 f"{r_['AUCabs_mINP']:.2f} [{r_['AUCabs_mINP_lo']:.2f}, {r_['AUCabs_mINP_hi']:.2f}] | "
                 f"{r_['AURC_mINP']:.2f} | {r_['AUCabs_SO10']:.2f} |")
    def _h(h):
        n = f"{h.get('n_cells')}/{h.get('n_cells_total')}"
        if h.get("est") is None:
            return f"n/a | {n} | -"
        return f"{h['est']:.3f} [{h['lo']:.3f}, {h['hi']:.3f}] | {n} | {h['pass']}"
    if g1rows:
        L += ["", "## G1 (excess over deg_max, CI > 0, on >= "
              f"{need} in-domain models per benchmark)", "",
              "`*` = extended control levels not scored yet for that model (prereg values repeated).", "",
              "| bench | levels | models | pass | G1 | passing | matched cells |", "|---|---|---|---|---|---|---|"]
        for g in g1rows:
            L.append(f"| {g['benchmark']} | {g['levels']} | {g['n_models']} | {g['n_pass']} | "
                     f"{'PASS' if g['G1_pass'] else 'fail'} | {g['passing']} | {g['cells_matched']} |")
    if h2rows:
        for ls in level_sets:
            rows = [h for h in h2rows if h["levels"] == ls and h["scope"] == "grid"
                    and (ls == "prereg" or h["ext_scored"])]
            if not rows:
                continue
            L += ["", f"## H2: grid-mean occlusion excess in log Div ({ls} control levels)", "",
                  "| model | bench | domain | control | excess [95% CI] | cells | pass |",
                  "|---|---|---|---|---|---|---|"]
            for h in rows:
                L.append(f"| {h['model']} | {h['benchmark']} | {'in' if h['in_domain'] else 'cross'} | "
                         f"{h['control']} | {_h(h)} |")
        for ls in level_sets:
            rows = [h for h in h2rows if h["levels"] == ls and h["scope"] != "grid"
                    and h["control"] == "deg_max" and (ls == "prereg" or h["ext_scored"])]
            if not rows:
                continue
            L += ["", f"## H2 by occluder geometry: excess over deg_max ({ls} control levels)", "",
                  "| model | bench | domain | geometry | excess [95% CI] | cells | CI > 0 |",
                  "|---|---|---|---|---|---|---|"]
            for h in rows:
                L.append(f"| {h['model']} | {h['benchmark']} | {'in' if h['in_domain'] else 'cross'} | "
                         f"{h['scope']} | {_h(h)} |")
    if comp:
        L += ["", "## Comparisons / G3", "", "| base | new | bench | d AUC_abs mINP | d clean R@1 | G3 |",
              "|---|---|---|---|---|---|"]
        for c in comp:
            L.append(f"| {c['base']} | {c['new']} | {c['benchmark']} | {c['d_AUCabs_mINP']} | "
                     f"{c['d_clean_R1']} | {c['G3_pass']} |")
    if g4rows:
        L += ["", f"## G4: C1 transfer (d mINP of single cells; OOF needs > +{bound}, matched NOMAD >= 0)", "",
              "| base | new | bench | cell | mINP base | mINP new | d mINP [95% CI] | pass (point) | pass (CI) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for g in g4rows:
            L.append(f"| {g['base']} | {g['new']} | {g['benchmark']} | {g['cell']} | {g['mINP_base']:.2f} | "
                     f"{g['mINP_new']:.2f} | {g['d_mINP']:+.2f} [{g['lo']:+.2f}, {g['hi']:+.2f}] | "
                     f"{g['pass_point']} | {g['pass_ci']} |")
    if rtrows:
        L += ["", "## Remedy transfer (exploratory, not pre-registered): d mINP on OOF / matched NOMAD", "",
              "| base | new | bench | cell | mINP base | mINP new | d mINP [95% CI] |", "|---|---|---|---|---|---|---|"]
        for g in rtrows:
            L.append(f"| {g['base']} | {g['new']} | {g['benchmark']} | {g['cell']} | {g['mINP_base']:.2f} | "
                     f"{g['mINP_new']:.2f} | {g['d_mINP']:+.2f} [{g['lo']:+.2f}, {g['hi']:+.2f}] |")
    if tau:
        L += ["", "## H3: Kendall tau vs matched NOMAD", "", "| bench/metric | tau [95% CI] | models |",
              "|---|---|---|"]
        for k, v in tau.items():
            L.append(f"| {k} | {v['tau']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}] | {len(v['models'])} |")
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[analyze] {len(runs)} (model, benchmark) runs -> {out}/report.md")


if __name__ == "__main__":
    import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))  # terminal log -> logs/, see orp2/termlog.py
    from orp2.termlog import start_logging; start_logging()
    main()
