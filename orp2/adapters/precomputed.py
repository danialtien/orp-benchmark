"""Scores computed elsewhere, checked against the EvalSet before use.

File format (``.npz``), written by a model's own test script or by
``orp2.cli.score --save-features``:

    gallery_ids  (Ng,) dataset-relative image ids, in the order of the columns
    query_ids    (Nq,) query ids (EvalSet ``queries[i]["image_id"]`` or index)
    S            (Nq, Ng) similarity            -- or --
    G, Q         (Ng, d), (Nq, d) L2-normalised features

The adapter reorders the columns/rows to the EvalSet being scored and refuses
to run if any id is missing: a silently misaligned matrix produces plausible,
wrong numbers.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


class Precomputed:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        z = np.load(self.path, allow_pickle=False)
        self.gids = [str(x) for x in z["gallery_ids"]]
        self.qids = [str(x) for x in z["query_ids"]]
        self.S = z["S"].astype(np.float32) if "S" in z else None
        self.G = z["G"].astype(np.float32) if "G" in z else None
        self.Q = z["Q"].astype(np.float32) if "Q" in z else None
        if self.S is None and (self.G is None or self.Q is None):
            raise ValueError(f"{path}: needs S or both G and Q")
        self._es = None

    def bind(self, es):
        """Remember the EvalSet so similarity() can map paths back to ids."""
        self._es = es
        return self

    def similarity(self, gallery_paths, query_texts):
        if self._es is None:
            raise RuntimeError("call .bind(evalset) before scoring")
        es = self._es
        gpos = {g: i for i, g in enumerate(self.gids)}
        qpos = {q: i for i, q in enumerate(self.qids)}
        want_g = [str(g.get("source_image_id") or g.get("image_id")) for g in es.gallery]
        want_q = [str(q.get("image_id", i)) for i, q in enumerate(es.queries)]
        miss_g = [g for g in want_g if g not in gpos]
        miss_q = [q for q in want_q if q not in qpos]
        if miss_g or miss_q:
            raise ValueError(f"{self.path}: {len(miss_g)} gallery / {len(miss_q)} query "
                             f"id(s) of {es.name} are missing, e.g. {(miss_g + miss_q)[:3]}")
        gi = np.array([gpos[g] for g in want_g])
        qi = np.array([qpos[q] for q in want_q])
        if self.S is not None:
            return self.S[np.ix_(qi, gi)]
        return self.Q[qi] @ self.G[gi].T
