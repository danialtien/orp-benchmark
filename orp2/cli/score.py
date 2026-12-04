"""Score one model on one gallery with the KSC ranking/metric code.

    python -m orp2.cli.score --model rde --benchmark cuhk \
        --data-root ../Dataset --evalset-cache runs/evalsets \
        --out runs_v2/rde/cuhk/clean --save-features

    python -m orp2.cli.score --model rde \
        --manifest runs/occluded/manifests/cuhk_torso_l30.json \
        --out runs_v2/rde/cuhk/torso_l30

Output ``metrics.json`` has the schema of ``sar_person.eval_protocol`` plus
``per_query.query_pid`` (needed by the identity bootstrap) and, with
``--save-features``, a ``features.npz`` next to it (G/Q for dual encoders, S
for cross-encoders) that the remedies and the score-noise null read.
Ranking and metrics are ``eval_protocol.rank_metrics`` -- the same function
that produced every KSC number.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("orp2.score")


def similarity_of(enc, es, batch: int, cache_dir=None, tag: str = ""):
    """Return (S, G, Q); G and Q are None for encoders that score pairs."""
    from sar_person.eval_protocol import encode_set
    if hasattr(enc, "bind"):
        enc.bind(es)
    if hasattr(enc, "similarity"):
        S = np.asarray(enc.similarity(es.gallery_paths, es.query_texts), dtype=np.float32)
        return S, None, None
    G, Q = encode_set(enc, es, batch=batch, cache_dir=cache_dir, model_tag=tag)
    return (Q @ G.T).astype(np.float32), G, Q


def score_matrix(S: np.ndarray, es, tag: str, extra: dict | None = None) -> dict:
    from sar_person.eval_protocol import rank_metrics
    res = rank_metrics(S, es.query_pids, es.gallery_pids, return_per_query=True)
    pq = res.pop("_per_query")
    qidx = np.asarray(pq["query_index"])
    out = {"benchmark": es.name, "model": tag, "meta": dict(es.meta or {}),
           "stats": es.stats(), "overall": res,
           "per_query": {**{k: (v if k == "pos_ranks" else np.asarray(v).tolist())
                            for k, v in pq.items()},
                         "query_pid": es.query_pids[qidx].tolist()}}
    if extra:
        out.update(extra)
    return out


def main(argv=None):
    from sar_person.eval_sets import EvalSet, build as build_evalset
    from orp2.adapters import build as build_adapter
    from orp2.adapters.tta import FlipTTA

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="entry of configs/v2/models.yaml")
    ap.add_argument("--models-config", default=None)
    ap.add_argument("--ckpt", default=None, help="override the entry's checkpoint")
    ap.add_argument("--benchmark")
    ap.add_argument("--bench-key", default=None,
                    help="cuhk|icfg|rstp: which per_benchmark checkpoint to load "
                         "(default: --benchmark, else the manifest name's prefix)")
    ap.add_argument("--manifest")
    ap.add_argument("--data-root", default="../Dataset")
    ap.add_argument("--evalset-cache", default=None)
    ap.add_argument("--feature-cache", default=None)
    ap.add_argument("--tta", choices=["none", "flip"], default="none")
    ap.add_argument("--tta-cache", default="runs_v2/_flip_cache")
    ap.add_argument("--save-features", action="store_true")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default=None)
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if a.gpu is not None:
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    out = Path(a.out)
    if (out / "metrics.json").exists() and not a.force:
        print(f"[skip] {out/'metrics.json'} exists")
        return
    if bool(a.benchmark) == bool(a.manifest):
        raise SystemExit("pass exactly one of --benchmark / --manifest")
    es = (EvalSet.load(a.manifest) if a.manifest else
          build_evalset(a.benchmark, a.data_root, cache_dir=a.evalset_cache))
    from orp2.adapters import load_models
    models = load_models(a.models_config)
    bench_key = a.bench_key or a.benchmark or es.name.split("_")[0]
    enc, tag, entry = build_adapter(a.model, models, device=a.device, ckpt=a.ckpt,
                                    benchmark=bench_key)
    if a.tta == "flip":
        enc, tag = FlipTTA(enc, a.tta_cache), f"{tag}+flip"
    t0 = time.time()
    S, G, Q = similarity_of(enc, es, a.batch, a.feature_cache, tag)
    res = score_matrix(S, es, tag, {"adapter": a.model, "tta": a.tta,
                                    "gate": entry.get("gate"), "argv": vars(a)})
    res["wall_seconds"] = round(time.time() - t0, 1)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    if a.save_features:
        gids = np.asarray([str(g.get("source_image_id") or g.get("image_id")) for g in es.gallery])
        qids = np.asarray([str(q.get("image_id", i)) for i, q in enumerate(es.queries)])
        blob = {"gallery_ids": gids, "query_ids": qids,
                "gallery_pids": es.gallery_pids, "query_pids": es.query_pids}
        blob.update({"G": G, "Q": Q} if G is not None else {"S": S})
        np.savez_compressed(out / "features.npz", **blob)
    o = res["overall"]
    print(f"{es.name} [{tag}] R@1={100*o['R@1']:.2f} mAP={100*o['mAP']:.2f} "
          f"mINP={100*o['mINP']:.2f} -> {out/'metrics.json'}")
    gate = entry.get("gate")
    if gate and a.benchmark and a.benchmark == gate.get("benchmark"):
        r1 = 100 * o["R@1"]
        ok = abs(r1 - gate["r1"]) <= gate.get("tol", 0.5)
        print(f"[gate] {a.model}: clean {a.benchmark} R@1 {r1:.2f} vs {gate['r1']} "
              f"(tol {gate.get('tol', 0.5)}) -> {'PASS' if ok else 'FAIL'}")
        (out / "gate.json").write_text(json.dumps(
            {"model": a.model, "benchmark": a.benchmark, "measured_r1": r1,
             "expected_r1": gate["r1"], "tol": gate.get("tol", 0.5), "pass": ok}, indent=1),
            encoding="utf-8")


if __name__ == "__main__":
    import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))  # terminal log -> logs/, see orp2/termlog.py
    from orp2.termlog import start_logging; start_logging()
    main()
