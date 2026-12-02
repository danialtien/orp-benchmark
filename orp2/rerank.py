"""Training-free remedies, applied to a model's features at inference time.

Why they can help the HARDEST positive specifically: a heavily occluded view
of a person is far from the text query but often still close to the person's
other (less occluded) views in image space. Every remedy below lets an image
borrow evidence from its gallery neighbours, so the last positive can be pulled
up by the first ones. None of them needs training or model internals -- only
the L2-normalised gallery features G (Ng, d) and query features Q (Nq, d) that
``orp2.cli.score --save-features`` writes.

    dba       database-side augmentation: replace each gallery feature by a
              similarity-weighted mean of its top-k gallery neighbours
    alpha_qe  pseudo-relevance feedback: add the top-k retrieved image
              features to the text query (weights s^alpha)
    kre       k-reciprocal encoding (Zhong et al., CVPR 2017) adapted to a
              text query: generalised Jaccard between the query's top-k1 set
              and each image's k-reciprocal set, blended with the original
              score by lambda

Each returns a new similarity matrix (Nq, Ng) in float32 for
``eval_protocol.rank_metrics`` / ``orp2.null_model.pos_ranks_from_sim``.
Hyper-parameters are chosen on the CUHK-PEDES held-out TRAINING identities
(never on a test gallery) and then frozen; ``configs/v2/orp_v2.yaml`` lists
them.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def topk(A: np.ndarray, B: np.ndarray, k: int, chunk: int = 2048):
    """Indices and scores of the k largest A @ B.T per row, without the full matrix."""
    n = A.shape[0]
    idx = np.empty((n, k), dtype=np.int64)
    val = np.empty((n, k), dtype=np.float32)
    for s in range(0, n, chunk):
        S = A[s:s + chunk] @ B.T
        part = np.argpartition(-S, kth=min(k, S.shape[1] - 1) - 1, axis=1)[:, :k]
        ps = np.take_along_axis(S, part, 1)
        o = np.argsort(-ps, axis=1, kind="stable")
        idx[s:s + chunk] = np.take_along_axis(part, o, 1)
        val[s:s + chunk] = np.take_along_axis(ps, o, 1)
    return idx, val


def dba(G: np.ndarray, k: int = 5, alpha: float = 3.0) -> np.ndarray:
    """Gallery-side augmentation; k = 1 returns G unchanged."""
    G = _l2(G)
    if k <= 1:
        return G
    idx, val = topk(G, G, k)
    w = np.clip(val, 0, None) ** alpha                      # self has weight 1
    return _l2(np.einsum("nk,nkd->nd", w, G[idx]))


def alpha_qe(Q: np.ndarray, G: np.ndarray, k: int = 5, alpha: float = 3.0,
             weight: float = 1.0) -> np.ndarray:
    """Query expansion with retrieved images; returns the new (Nq, Ng) scores."""
    Q, G = _l2(Q), _l2(G)
    idx, val = topk(Q, G, k)
    w = np.clip(val, 0, None) ** alpha
    Qx = _l2(Q + weight * np.einsum("nk,nkd->nd", w, G[idx]) /
             (w.sum(1, keepdims=True) + 1e-8))
    return (Qx @ G.T).astype(np.float32)


def _encode(idx: np.ndarray, val: np.ndarray, n: int, tau: float):
    """Sparse L1-normalised encoding rows: list of (indices, weights)."""
    rows = []
    for i in range(idx.shape[0]):
        w = np.exp((val[i] - val[i].max()) / tau)
        rows.append((idx[i], w / w.sum()))
    return rows


def kre(Q: np.ndarray, G: np.ndarray, k1: int = 20, lam: float = 0.3,
        tau: float = 0.05, S: Optional[np.ndarray] = None) -> np.ndarray:
    """k-reciprocal encoding for text->image retrieval.

    Gallery image j is encoded over its k-reciprocal neighbours
    R(j) = {i in top_k1(j) : j in top_k1(i)}; the query over its top-k1
    images. Similarity = (1 - lam) * (1 - d_J) + lam * S, with d_J the
    generalised Jaccard distance between the two encodings.
    """
    Q, G = _l2(Q), _l2(G)
    Ng = G.shape[0]
    gi, gv = topk(G, G, k1)
    member = [set(r.tolist()) for r in gi]
    keep_i, keep_v = [], []
    for j in range(Ng):
        rec = np.array([j in member[i] for i in gi[j]])   # j is in i's top-k1 too
        keep_i.append(gi[j][rec])
        keep_v.append(gv[j][rec])
    genc = []
    for ii, vv in zip(keep_i, keep_v):
        w = np.exp((vv - vv.max()) / tau) if vv.size else vv
        genc.append((ii, w / w.sum() if vv.size else w))
    # inverted index: gallery column -> (gallery rows using it, weight)
    inv_rows = [[] for _ in range(Ng)]
    inv_w = [[] for _ in range(Ng)]
    for j, (ii, ww) in enumerate(genc):
        for c, w in zip(ii, ww):
            inv_rows[c].append(j)
            inv_w[c].append(w)
    inv_rows = [np.asarray(r, dtype=np.int64) for r in inv_rows]
    inv_w = [np.asarray(w, dtype=np.float64) for w in inv_w]

    qi, qv = topk(Q, G, k1)
    qenc = _encode(qi, qv, Ng, tau)
    if S is None:
        S = (Q @ G.T).astype(np.float32)
    out = np.empty_like(S, dtype=np.float32)
    for q, (ii, ww) in enumerate(qenc):
        smin = np.zeros(Ng)
        for c, w in zip(ii, ww):
            r = inv_rows[c]
            if r.size:
                smin[r] += np.minimum(w, inv_w[c])
        d_j = 1.0 - smin / (2.0 - smin)
        out[q] = ((1 - lam) * (1 - d_j) + lam * S[q]).astype(np.float32)
    return out
