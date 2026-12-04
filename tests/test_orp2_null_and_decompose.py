import numpy as np
import pytest

from orp2 import null_model as N
from orp2.bootstrap import identity_weights
from orp2.decompose import decompose, h2_verdict
from orp2.matched import interp_at, interp_rep
from orp2.metrics import per_query
from orp2.runs import Cell, Run


def _pos_ranks_iid(nq, k, ng, scale, rng):
    """Positives whose negative-ranks are i.i.d. -> the k null is exact."""
    out = []
    for _ in range(nq):
        neg = np.sort(np.floor(rng.beta(1, scale, size=k) * (ng - k)))
        out.append((neg + np.arange(1, k + 1)).astype(int).tolist())
    return out


def test_iid_null_recovers_iid_data():
    rng = np.random.default_rng(0)
    pr = _pos_ranks_iid(400, 5, 1000, 8.0, rng)
    obs = per_query(pr)
    nul = N.iid_null(pr, 1000, n_mc=400, seed=1)
    for key in ("hit1", "ap", "inp"):
        assert nul[key].mean() == pytest.approx(obs[key].mean(), abs=0.03)


def test_null_explains_min_vs_max_divergence():
    # harder marginal -> R@1 retained better than mINP, even under the null
    rng = np.random.default_rng(2)
    clean = N.iid_null(_pos_ranks_iid(300, 8, 2000, 30.0, rng), 2000, seed=0)
    hard = N.iid_null(_pos_ranks_iid(300, 8, 2000, 4.0, rng), 2000, seed=0)
    ret_r1 = hard["hit1"].mean() / clean["hit1"].mean()
    ret_minp = hard["inp"].mean() / clean["inp"].mean()
    assert ret_r1 > ret_minp


def test_k_subsample_full_k_is_identity():
    pr = [[1, 4, 9], [2, 3], [5, 6, 7, 30]]
    out = N.k_subsample(pr, 2, n_rep=50, seed=0)
    assert np.isfinite(out["inp"]).all()
    full = N.k_subsample([[1, 4, 9]], 3, n_rep=3)
    assert full["inp"][0] == pytest.approx(3 / 9)
    assert np.isnan(N.k_subsample([[1]], 2)["inp"][0])


def test_matched_interpolation():
    x = np.array([1.0, 0.8, 0.6, 0.4])
    y = np.array([0.0, 0.1, 0.3, 0.6])
    assert interp_at(0.7, x, y) == pytest.approx(0.2)
    assert np.isnan(interp_at(0.2, x, y))
    rep = interp_rep(np.array([0.7, 0.9]), np.stack([x, x]), np.stack([y, y]))
    assert rep == pytest.approx([0.2, 0.05])


def _cell(name, pr, ng):
    c = Cell(name, np.arange(len(pr)), pr, ng)
    c.data = per_query(pr)
    return c


def test_decompose_zero_excess_when_occlusion_equals_control():
    rng = np.random.default_rng(5)
    nq, ng, k = 200, 1500, 6
    pids = np.repeat(np.arange(nq // 2), 2).astype(str)
    cells = {"clean": _cell("clean", _pos_ranks_iid(nq, k, ng, 40.0, rng), ng)}
    # a control curve, and an "occlusion" cell drawn from the same family at level 30
    for lv, sc in zip((10, 20, 30, 40, 50), (25.0, 15.0, 9.0, 6.0, 4.0)):
        cells[f"deg_blur_l{lv:02d}"] = _cell("d", _pos_ranks_iid(nq, k, ng, sc, rng), ng)
    cells["torso_l30"] = _cell("t", _pos_ranks_iid(nq, k, ng, 9.0, rng), ng)
    run = Run("toy", "cuhk", pids, cells)
    w = identity_weights(pids, B=300, seed=0)
    d = decompose(run, w, ["blur"], [10, 20, 30, 40, 50], cells=["torso_l30"], n_mc=64)
    ex = d["cells"]["torso_l30"]["excess_vs_deg_blur"]
    assert ex["lo"] < 0 < ex["hi"]                     # no occlusion-specific excess
    v = h2_verdict(d, "deg_max")
    assert v["pass"] is False and v["n_cells"] == 1


def test_decompose_reports_each_geometry_and_unmatched_cells():
    rng = np.random.default_rng(7)
    nq, ng, k = 200, 1500, 6
    pids = np.repeat(np.arange(nq // 2), 2).astype(str)
    cells = {"clean": _cell("clean", _pos_ranks_iid(nq, k, ng, 40.0, rng), ng)}
    for lv, sc in zip((10, 20, 30), (25.0, 15.0, 9.0)):
        cells[f"deg_blur_l{lv:02d}"] = _cell("d", _pos_ranks_iid(nq, k, ng, sc, rng), ng)
    cells["torso_l30"] = _cell("t", _pos_ranks_iid(nq, k, ng, 12.0, rng), ng)    # inside the control range
    cells["foliage_l50"] = _cell("f", _pos_ranks_iid(nq, k, ng, 3.0, rng), ng)   # far beyond it
    run = Run("toy", "cuhk", pids, cells)
    w = identity_weights(pids, B=200, seed=0)
    d = decompose(run, w, ["blur"], [10, 20, 30], cells=["torso_l30", "foliage_l50"], n_mc=32)
    assert set(d["by_geometry"]) == {"torso", "foliage"}
    assert d["grid"]["n_cells_matched_deg_max"] == 1 and d["grid"]["n_cells_deg_max"] == 2
    t = h2_verdict(d, "deg_max", "torso")
    assert t["n_cells"] == 1 and t["est"] is not None
    f = h2_verdict(d, "deg_max", "foliage")
    assert f["pass"] is None and f["n_cells"] == 0 and f["n_cells_total"] == 1
    assert h2_verdict(d, "null", "foliage")["n_cells"] == 1


def test_analyze_level_sets_and_domain():
    import yaml
    from pathlib import Path
    from orp2.cli.analyze import deg_level_sets, in_domain_of
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "v2" / "orp_v2.yaml")
                         .read_text(encoding="utf-8"))
    ls = deg_level_sets(cfg)
    assert ls["prereg"] == [10, 20, 30, 40, 50, 60, 70, 80]
    assert {90, 100, 200} <= set(ls["extended"]) and set(ls["prereg"]) < set(ls["extended"])
    models = {"D": {"in_domain": ["cuhk"]}, "rde": {}}
    assert in_domain_of("D", models, "cuhk") and not in_domain_of("D", models, "icfg")
    assert in_domain_of("rde", models, "icfg") and in_domain_of("rde+dba", models, "rstp")
    assert in_domain_of("unknown_model", models, "icfg")
