#!/usr/bin/env python3
"""Plan-B driver: degradation controls, scoring every cell, remedies, NOMAD, analysis.

    python tools/run_v2.py degrade --data-root ../Dataset [--benchmarks cuhk] [--workers 8]
    python tools/run_v2.py score   --model rde --data-root ../Dataset --gpu 0 \
                                   [--cells clean orp deg oof] [--benchmarks cuhk icfg rstp]
    python tools/run_v2.py remedy  --model rde --remedy dba
    python tools/run_v2.py nomad   --model rde --gpu 0          # build matched bins once, then score
    python tools/run_v2.py nomad   --model rde --gpu 0 --save-features   # + features for remedies
    python tools/run_v2.py remedy  --model rde --remedy dba --benchmarks nomad
    python tools/run_v2.py analyze
    python tools/run_v2.py gates                                 # G2: clean-R@1 gate of every scored model

Training arms use the KSC driver unchanged (same config format):

    python tools/run_config.py train configs/v2/train/IRRA_C1_s0.yaml --data-root ../Dataset --out-root runs --gpu 0

``--dry-run`` prints every command. Cells already scored are skipped
(``--force`` re-scores). Output layout: ``runs_v2/<model>/<benchmark>/<cell>/``.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
CFG = REPO / "configs" / "v2" / "orp_v2.yaml"


def run(cmd, dry):
    print("$ " + " ".join(shlex.quote(str(c)) for c in cmd), flush=True)
    return 0 if dry else subprocess.call([str(c) for c in cmd], cwd=REPO)


def deg_levels(cfg, kind, which="all"):
    """Severity levels of one control kind: pre-registered (+ the extended amendment)."""
    dc = cfg["degradation_control"]
    lv = [float(x) for x in dc["levels"]]
    if which == "all":
        lv += [float(x) for x in (dc.get("extended_levels") or {}).get(kind, [])]
    return sorted(set(lv))


def cells_for(cfg, bench, which, a):
    occ = REPO / cfg["grid"]["occluded_root"] / "manifests"
    deg = REPO / cfg["degradation_control"]["root"] / "manifests"
    out = []
    if "clean" in which:
        out.append(("clean", ["--benchmark", bench, "--evalset-cache", str(REPO / "runs" / "evalsets")]))
    if "orp" in which:
        for g in cfg["grid"]["geometries"]:
            for c in cfg["grid"]["coverages"]:
                tag = f"{g}_l{int(round(100 * c)):02d}"
                out.append((tag, ["--manifest", str(occ / f"{bench}_{tag}.json")]))
    if "deg" in which:
        for k in cfg["degradation_control"]["kinds"]:
            for lv in deg_levels(cfg, k):
                tag = f"deg_{k}_l{int(round(100 * lv)):02d}"
                out.append((tag, ["--manifest", str(deg / f"{bench}_{tag}.json")]))
    if "oof" in which:
        oof = REPO / "runs" / "occluded_oof" / "manifests"
        for f in sorted(oof.glob(f"{bench}_ogor_*.json")):
            out.append((f.stem.replace(f"{bench}_", "oof_"), ["--manifest", str(f)]))
    return out


def cmd_degrade(a, cfg):
    dc = cfg["degradation_control"]
    rc = 0
    for b in a.benchmarks or cfg["benchmarks"]:
        for k in dc["kinds"]:                  # one call per kind: the extended levels differ by kind
            rc |= run([sys.executable, "-m", "orp2.degradation", "--benchmark", b,
                       "--data-root", a.data_root, "--evalset-cache", str(REPO / "runs" / "evalsets"),
                       "--kinds", k, "--levels", *map(str, deg_levels(cfg, k)),
                       "--out-root", str(REPO / dc["root"]), "--workers", str(a.workers)], a.dry_run)
    return rc


def cmd_score(a, cfg):
    rc = 0
    for b in a.benchmarks or cfg["benchmarks"]:
        for tag, src in cells_for(cfg, b, a.cells, a):
            out = REPO / "runs_v2" / (a.model + (f"+{a.tta}" if a.tta != "none" else "")) / b / tag
            if (out / "metrics.json").exists() and not a.force:
                continue
            cmd = [sys.executable, "-m", "orp2.cli.score", "--model", a.model, *src, "--bench-key", b,
                   "--data-root", a.data_root, "--out", str(out), "--tta", a.tta,
                   "--feature-cache", str(REPO / "runs_v2" / "_featcache" / a.model)]
            if a.gpu is not None:
                cmd += ["--gpu", a.gpu]
            if a.ckpt:
                cmd += ["--ckpt", a.ckpt]
            if not tag.startswith("deg_") or a.save_deg_features:
                cmd += ["--save-features"]
            if a.force:
                cmd += ["--force"]
            rc |= run(cmd, a.dry_run)
    return rc


def cmd_remedy(a, cfg):
    p = cfg["remedies"][a.remedy]
    return run([sys.executable, "-m", "orp2.cli.remedies", "--remedy", a.remedy,
                "--params", json.dumps(p), "--model", a.model, "--root", str(REPO / "runs_v2"),
                "--benchmarks", *(a.benchmarks or cfg["benchmarks"])], a.dry_run)


def cmd_nomad(a, cfg):
    nm = cfg["nomad_matched"]
    mdir = REPO / "runs" / "nomad_matched"
    rc = 0
    if not (mdir / "balance_report.json").exists():
        rc |= run([sys.executable, "-m", "orp2.nomad_balance", "--manifest", str(REPO / nm["source_manifest"]),
                   "--bins", *nm["bins"], "--out", str(mdir)], a.dry_run)
    for f in sorted((mdir / "manifests").glob("nomad_vis*.json")) if not a.dry_run else []:
        out = REPO / "runs_v2" / (a.model + (f"+{a.tta}" if a.tta != "none" else "")) / "nomad" / f.stem
        if (out / "metrics.json").exists() and not a.force and (not a.save_features or (out / "features.npz").exists()):
            continue
        cmd = [sys.executable, "-m", "orp2.cli.score", "--model", a.model, "--manifest", str(f),
               "--data-root", a.data_root, "--out", str(out), "--tta", a.tta, "--force"]
        if a.save_features:               # needed by `remedy --benchmarks nomad`
            cmd += ["--save-features"]
        if a.gpu is not None:
            cmd += ["--gpu", a.gpu]
        rc |= run(cmd, a.dry_run)
    return rc


def cmd_analyze(a, cfg):
    return run([sys.executable, "-m", "orp2.cli.analyze", "--root", str(REPO / "runs_v2"),
                "--config", str(CFG), "--out", str(REPO / "results_v2")], a.dry_run)


def cmd_gates(a, cfg):
    found = sorted((REPO / "runs_v2").glob("*/*/clean/gate.json"))
    for g in found:
        d = json.loads(g.read_text(encoding="utf-8"))
        print(f"{d['model']:<24} {d['benchmark']:<5} R@1 {d['measured_r1']:6.2f} "
              f"(expected {d['expected_r1']:.2f} +- {d['tol']}) {'PASS' if d['pass'] else 'FAIL'}")
    if not found:
        print("no gate.json yet -- score a model's clean CUHK-PEDES cell first")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("degrade", "score", "remedy", "nomad", "analyze", "gates"):
        p = sub.add_parser(n)
        p.add_argument("--data-root", default=str(REPO.parent / "Dataset"))
        p.add_argument("--benchmarks", nargs="+", default=None)
        p.add_argument("--dry-run", action="store_true")
        p.add_argument("--force", action="store_true")
        p.add_argument("--gpu", default=None)
        if n == "degrade":
            p.add_argument("--workers", type=int, default=8)
        if n in ("score", "remedy", "nomad"):
            p.add_argument("--model", required=True)
        if n == "score":
            p.add_argument("--cells", nargs="+", default=["clean", "orp", "deg"],
                           choices=["clean", "orp", "deg", "oof"])
            p.add_argument("--ckpt", default=None)
            p.add_argument("--tta", default="none", choices=["none", "flip"])
            p.add_argument("--save-deg-features", action="store_true")
        if n == "remedy":
            p.add_argument("--remedy", required=True, choices=["dba", "aqe", "kre"])
        if n == "nomad":
            p.add_argument("--tta", default="none", choices=["none", "flip"])
            p.add_argument("--save-features", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    sys.exit({"degrade": cmd_degrade, "score": cmd_score, "remedy": cmd_remedy,
              "nomad": cmd_nomad, "analyze": cmd_analyze, "gates": cmd_gates}[a.cmd](a, cfg))


if __name__ == "__main__":
    import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1]))  # terminal log -> logs/, see orp2/termlog.py
    from orp2.termlog import start_logging; start_logging()
    main()
