import numpy as np
import pytest

from orp2.losses.hardest_positive import hardest_positive_loss_np
from orp2.ranking import kendall_tau_b
from orp2 import rerank


# --------------------------------------------------------------------- C1 --
def test_c1_reduces_to_hinge_at_low_temperature():
    # one caption (column 0) of identity 0; images: two positives, one negative
    sims = np.array([[0.9], [0.2], [0.5]])
    pid_img, pid_txt = np.array([0, 0, 1]), np.array([0])
    l = hardest_positive_loss_np(sims, pid_img, pid_txt, tau=1e-3, margin=0.1, symmetric=False)
    assert l == pytest.approx(0.5 - 0.2 + 0.1, abs=2e-3)       # hardest pos 0.2 vs neg 0.5
    l_ok = hardest_positive_loss_np(np.array([[0.9], [0.8], [0.1]]), pid_img, pid_txt,
                                    tau=1e-3, margin=0.1, symmetric=False)
    assert l_ok == pytest.approx(0.0, abs=2e-3)


def test_c1_gradient_concentrates_on_hardest_positive():
    sims = np.array([[0.9], [0.3], [0.5], [0.4]])
    pid_img, pid_txt = np.array([0, 0, 1, 2]), np.array([0])
    f = lambda s: hardest_positive_loss_np(s, pid_img, pid_txt, tau=0.05, margin=0.1,
                                           symmetric=False)
    eps = 1e-5
    grad = []
    for i in range(sims.shape[0]):
        d = np.zeros_like(sims); d[i, 0] = eps
        grad.append((f(sims + d) - f(sims - d)) / (2 * eps))
    grad = np.array(grad)
    assert grad[1] < grad[0] <= 0            # hardest positive (0.3) pushed up most
    assert grad[2] > grad[3] >= 0            # hardest negative (0.5) pushed down most


def test_c1_symmetric_runs_and_ignores_rows_without_negatives():
    sims = np.random.default_rng(0).uniform(-1, 1, (8, 8))
    pids = np.repeat(np.arange(2), 4)
    assert np.isfinite(hardest_positive_loss_np(sims, pids, pids))
    assert hardest_positive_loss_np(sims, np.zeros(8), np.zeros(8)) == 0.0


def test_c1_torch_matches_numpy():
    torch = pytest.importorskip("torch")
    from orp2.losses.hardest_positive import hardest_positive_loss
    rng = np.random.default_rng(1)
    sims = rng.uniform(-1, 1, (16, 16))
    pids = np.repeat(np.arange(4), 4)
    ref = hardest_positive_loss_np(sims, pids, pids, tau=0.05, margin=0.1)
    got = hardest_positive_loss(torch.tensor(sims, dtype=torch.float32),
                                torch.tensor(pids), torch.tensor(pids), tau=0.05, margin=0.1)
    assert float(got) == pytest.approx(ref, rel=1e-4)


# ---------------------------------------------------------------- remedies --
def _feats(seed=0, ng=60, nq=10, d=16):
    rng = np.random.default_rng(seed)
    G = rng.normal(size=(ng, d)); Q = rng.normal(size=(nq, d))
    return rerank._l2(Q), rerank._l2(G)


def test_topk_matches_argsort():
    Q, G = _feats()
    idx, val = rerank.topk(Q, G, 5, chunk=3)
    S = Q @ G.T
    ref = np.argsort(-S, axis=1, kind="stable")[:, :5]
    assert (idx == ref).all()
    assert val == pytest.approx(np.take_along_axis(S, ref, 1), abs=1e-6)


def test_remedies_reduce_to_identity():
    Q, G = _feats(1)
    S = (Q @ G.T).astype(np.float32)
    assert rerank.dba(G, k=1) == pytest.approx(G, abs=1e-6)
    assert rerank.alpha_qe(Q, G, k=5, weight=0.0) == pytest.approx(S, abs=1e-5)
    assert rerank.kre(Q, G, k1=5, lam=1.0) == pytest.approx(S, abs=1e-5)
    out = rerank.kre(Q, G, k1=5, lam=0.3)
    assert out.shape == S.shape and np.isfinite(out).all()


def test_dba_pulls_a_far_view_towards_its_identity():
    rng = np.random.default_rng(4)
    proto = rerank._l2(rng.normal(size=(1, 32)))
    views = rerank._l2(proto + 0.5 * rng.normal(size=(4, 32)) / np.sqrt(32))
    far = rerank._l2(proto + 1.5 * rng.normal(size=(1, 32)) / np.sqrt(32))   # hard view of the same person
    others = rerank._l2(rng.normal(size=(40, 32)))
    G = np.vstack([views, far, others])
    before = float((G[4] @ proto.T).item())
    after = float((rerank.dba(G, k=4, alpha=1.0)[4] @ proto.T).item())
    assert after > before


# ----------------------------------------------------------------- ranking --
def test_kendall_tau_b():
    assert kendall_tau_b([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert kendall_tau_b([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert -1 < kendall_tau_b([1, 2, 3, 4, 5], [1, 3, 2, 5, 4]) < 1
    assert np.isnan(kendall_tau_b([1, 2], [1, 2]))
