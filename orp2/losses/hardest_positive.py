"""C1: hardest-positive loss -- the KSC diagnostic metric as a training target.

mINP is set by the LAST correct image of a query. Contrastive objectives
(InfoNCE, SDM) reward the average positive, so the easiest view can carry a
query while the hardest one stays buried. C1 asks, for every caption, that a
soft minimum over ALL same-identity images in the batch beat a soft maximum
over the other identities' images by a margin:

    s_min+  = -(1/g) log sum_{p in P(t)} exp(-g s_tp)       (soft hardest positive)
    s_max-  =  (1/g) log sum_{n in N(t)} exp( g s_tn)       (soft hardest negative)
    L(t)    =  (1/g) softplus( g (s_max- - s_min+ + m) )

with g = 1/tau. As tau -> 0 this is a hinge between the hardest positive and
the hardest negative; at finite tau every positive gets gradient, weighted
towards the hardest. It needs several images of one identity per batch, i.e.
PK sampling (``--sampler pk``); with one positive per caption it degenerates to
a hardest-negative hinge on the paired image.

Relation to prior losses (state this in the paper): expanding the softplus,
g(s_max- - s_min+) = logsumexp(g s_n) + logsumexp(-g s_p), so L is the unified
form of Circle loss (Sun et al., CVPR 2020) with uniform weights and a single
margin, applied cross-modally with every same-identity image as a positive.
The contribution claimed is not the functional form but the target: the
hardest cross-modal positive that the KSC protocol showed collapsing.

``symmetric=True`` adds the image->text direction (each image against the
captions of its identity), as SDM does.
"""
from __future__ import annotations

import numpy as np


def _lse_np(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    x = np.where(mask, x, -np.inf)
    m = np.max(x, axis=1, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):
        return (m + np.log(np.sum(np.exp(x - m), axis=1, keepdims=True)))[:, 0]


def _one_dir_np(s, pos, g, margin):
    """Rows are anchors (captions), columns candidates (images)."""
    neg = ~pos
    valid = pos.any(1) & neg.any(1)
    z = _lse_np(g * s, neg) + _lse_np(-g * s, pos) + g * margin
    l = np.logaddexp(0.0, z) / g
    return float(l[valid].mean()) if valid.any() else 0.0


def hardest_positive_loss_np(sims: np.ndarray, pid_img, pid_txt, tau: float = 0.05,
                             margin: float = 0.1, symmetric: bool = True) -> float:
    """NumPy reference. ``sims[i, j]`` = cosine(image i, caption j)."""
    pid_img, pid_txt = np.asarray(pid_img), np.asarray(pid_txt)
    pos = pid_img[:, None] == pid_txt[None, :]
    g = 1.0 / tau
    l = _one_dir_np(sims.T, pos.T, g, margin)
    if symmetric:
        l = (l + _one_dir_np(sims, pos, g, margin)) / 2
    return l


def hardest_positive_loss(sims, pid_img, pid_txt, tau: float = 0.05, margin: float = 0.1,
                          symmetric: bool = True, torch=None):
    """PyTorch version used in training; mirrors the NumPy reference exactly.

    ``sims`` (B_img, B_txt) cosine similarities in fp32, ``pid_*`` long tensors.
    ``torch`` may be passed in (the trainer does) to avoid a module-level import.
    """
    if torch is None:
        import torch  # noqa: F811
    F = torch.nn.functional
    sims = sims.float()
    pos = pid_img[:, None] == pid_txt[None, :]
    g = 1.0 / tau
    neg_fill = torch.finfo(sims.dtype).min

    def one_dir(s, p):
        n = ~p
        valid = p.any(1) & n.any(1)
        if not bool(valid.any()):
            return s.sum() * 0.0
        lse_n = torch.logsumexp((g * s).masked_fill(~n, neg_fill), dim=1)
        lse_p = torch.logsumexp((-g * s).masked_fill(~p, neg_fill), dim=1)
        l = F.softplus(lse_n + lse_p + g * margin) / g
        return l[valid].mean()

    loss = one_dir(sims.t(), pos.t())
    if symmetric:
        loss = (loss + one_dir(sims, pos)) / 2
    return loss
