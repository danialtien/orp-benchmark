"""Apply a training-free remedy to saved features and re-score.

    python -m orp2.cli.remedies --remedy dba --model rde --root runs_v2 \
        --benchmarks cuhk icfg rstp

reads ``runs_v2/<model>/<bench>/<cell>/features.npz`` for every cell and writes
``runs_v2/<model>+<remedy>/<bench>/<cell>/metrics.json``, so the analysis
treats ``rde+dba`` as one more model scored on identical galleries. Remedies
need dual-encoder features (G, Q); cells saved as a similarity matrix only are
skipped with a message.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from orp2 import rerank

REMEDIES = {
    "dba": lambda Q, G, p: (Q @ rerank.dba(G, p.get("k", 5), p.get("alpha", 3.0)).T),
    "aqe": lambda Q, G, p: rerank.alpha_qe(Q, G, p.get("k", 5), p.get("alpha", 3.0),
                                           p.get("weight", 1.0)),
    "kre": lambda Q, G, p: rerank.kre(Q, G, p.get("k1", 20), p.get("lam", 0.3),
                                      p.get("tau", 0.05)),
}


def rescore(feat: Path, remedy: str, params: dict) -> dict:
    from sar_person.eval_protocol import rank_metrics
    z = np.load(feat, allow_pickle=False)
    if "G" not in z:
        raise ValueError("no dual-encoder features")
    S = np.asarray(REMEDIES[remedy](z["Q"], z["G"], params), dtype=np.float32)
    res = rank_metrics(S, z["query_pids"], z["gallery_pids"], return_per_query=True)
    pq = res.pop("_per_query")
    qidx = np.asarray(pq["query_index"])
    return {"overall": res, "remedy": remedy, "params": params,
            "per_query": {**{k: (v if k == "pos_ranks" else np.asarray(v).tolist())
                             for k, v in pq.items()},
                          "query_pid": np.asarray(z["query_pids"])[qidx].tolist()}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--remedy", required=True, choices=sorted(REMEDIES))
    ap.add_argument("--params", default="{}", help='JSON, e.g. {"k": 5, "alpha": 3}')
    ap.add_argument("--model", required=True)
    ap.add_argument("--root", default="runs_v2")
    ap.add_argument("--benchmarks", nargs="+", default=["cuhk", "icfg", "rstp"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    params = json.loads(a.params)
    for b in a.benchmarks:
        for feat in sorted((Path(a.root) / a.model / b).glob("*/features.npz")):
            cell = feat.parent.name
            out = Path(a.root) / f"{a.model}+{a.remedy}" / b / cell / "metrics.json"
            if out.exists() and not a.force:
                continue
            try:
                res = rescore(feat, a.remedy, params)
            except ValueError as e:
                print(f"[skip] {feat}: {e}")
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(res, indent=1), encoding="utf-8")
            o = res["overall"]
            print(f"{a.model}+{a.remedy} {b}/{cell}: R@1={100*o['R@1']:.2f} "
                  f"mINP={100*o['mINP']:.2f}")


if __name__ == "__main__":
    import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))  # terminal log -> logs/, see orp2/termlog.py
    from orp2.termlog import start_logging; start_logging()
    main()
