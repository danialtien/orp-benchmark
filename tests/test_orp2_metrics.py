import numpy as np
import pytest

from orp2 import metrics as M
from orp2.bootstrap import identity_weights, summarize
from orp2.null_model import pos_ranks_from_sim
from sar_person.eval_protocol import rank_metrics


def _toy(nq=40, ng=200, n_id=20, seed=0):
    rng = np.random.default_rng(seed)
    g = rng.integers(0, n_id, ng).astype(str)
    q = rng.integers(0, n_id, nq).astype(str)
    S = rng.normal(size=(nq, ng)).astype(np.float32)
    S += 1.5 * (q[:, None] == g[None, :])
    return S, q, g


def test_per_query_matches_eval_protocol():
    S, q, g = _toy()
    ref = rank_metrics(S, q, g, return_per_query=True)
    pq = M.per_query(ref["_per_query"]["pos_ranks"])
    assert pq["hit1"].mean() == pytest.approx(ref["R@1"])
    assert pq["hit10"].mean() == pytest.approx(ref["R@10"])
    assert pq["ap"].mean() == pytest.approx(ref["mAP"])
    assert pq["inp"].mean() == pytest.approx(ref["mINP"])


def test_pos_ranks_from_sim_matches_eval_protocol():
    S, q, g = _toy(seed=3)
    ref = rank_metrics(S, q, g, return_per_query=True)["_per_query"]["pos_ranks"]
    assert pos_ranks_from_sim(S, q, g) == ref


def test_single_observation_and_negative_ranks():
    # positives at ranks 1, 3, 10 -> negatives above them: 0, 1, 7
    pq = M.per_query([[1, 3, 10]], so_ks=(1, 2, 10))
    assert M.negative_ranks([[1, 3, 10]])[0].tolist() == [0, 1, 7]
    assert pq["so1"][0] == pytest.approx(1 / 3)
    assert pq["so2"][0] == pytest.approx(2 / 3)
    assert pq["so10"][0] == pytest.approx(1.0)
    assert pq["inp"][0] == pytest.approx(3 / 10)
    back = M.from_negative_ranks(np.array([7, 0, 1]))
    assert back["inp"] == pytest.approx(0.3) and back["hit1"] == 1.0


def test_auc_abs_and_aurc_consistent_with_ksc_formula():
    rng = np.random.default_rng(1)
    vals = {c: float(v) for c, v in zip(M.GRID, rng.uniform(0.1, 0.5, len(M.GRID)))}
    clean = 0.6
    # KSC analysis/orp.py::aurc_from_ret, re-implemented inline
    tot = 0.0
    for gm in M.GEOMS:
        y = [vals[f"{gm}_l{l:02d}"] / clean for l in M.LEVELS]
        tot += (0.5 * y[0] + sum(y[1:-1]) + 0.5 * y[-1]) / (len(y) - 1)
    assert M.aurc(vals, clean) == pytest.approx(100 * tot / 3)
    assert M.auc_abs(vals) == pytest.approx(M.aurc(vals, clean) * clean)


def test_identity_bootstrap_point_estimate_and_ci():
    pids = np.repeat(np.arange(30), 3).astype(str)
    x = np.random.default_rng(0).normal(size=pids.size)
    w = identity_weights(pids, B=500, seed=0)
    rep = w.mean(x)
    assert rep[0] == pytest.approx(x.mean())
    s = summarize(rep)
    assert s["lo"] < s["est"] < s["hi"]
