"""One interface for every model the benchmark scores.

``sar_person.eval_protocol.evaluate`` accepts any object that offers either

    encode_images(paths, batch) -> (Ng, d) and encode_texts(texts, batch) -> (Nq, d)
        (dual encoder; features L2-normalised, fp32), or
    similarity(gallery_paths, query_texts) -> (Nq, Ng)
        (cross-encoders and fused scores, e.g. RaSa's ITM re-ranking)

so a model is added by describing it in ``configs/v2/models.yaml``. Three
adapter types exist:

    sar_person   everything the KSC harness already loads: zero-shot CLIP, this
                 repo's checkpoints (D, D+A, C1 runs ...), the published IRRA
                 checkpoint through IRRA's own code (``encoder: irra``)
    factory      a third-party model built by a function in
                 ``orp2.adapters.factories`` from a clone under ``third_party/``
    precomputed  a similarity matrix or feature file produced elsewhere
                 (e.g. by a model's own test script), checked against the
                 EvalSet order before use

Every entry carries a ``gate``: the clean R@1 the model must reproduce on
CUHK-PEDES (within ``tol``) before its ORP numbers are trusted. A failed gate
means the adapter, not the model, is wrong.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

REPO = Path(__file__).resolve().parents[2]


def load_models(path: str | Path | None = None) -> Dict[str, dict]:
    import yaml
    p = Path(path) if path else REPO / "configs" / "v2" / "models.yaml"
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)["models"]


def _resolve(p: str | None) -> str | None:
    if p is None:
        return None
    q = Path(str(p).replace("{repo}", str(REPO)))
    return str(q if q.is_absolute() else (REPO / q))


def build(name: str, models: Dict[str, dict] | None = None, device: str | None = None,
          ckpt: str | None = None, benchmark: str | None = None) -> Tuple[object, str, dict]:
    """Return ``(encoder, tag, entry)`` for a ``models.yaml`` entry.

    A released model has one checkpoint per training set. ``per_benchmark``
    in the entry overrides ``args`` for that benchmark (cuhk | icfg | rstp),
    so ``irra_published`` on ICFG-PEDES is IRRA's ICFG checkpoint, as in the
    KSC protocol. A benchmark without an override uses the default ``args``.
    """
    models = models or load_models()
    if name not in models:
        raise SystemExit(f"unknown model {name!r}; known: {', '.join(sorted(models))}")
    e = dict(models[name])
    pb = (e.get("per_benchmark") or {}).get(benchmark or "")
    if pb:
        e["args"] = {**(e.get("args") or {}), **pb}
        e["tag"] = f"{e.get('tag', name)}@{benchmark}"
    kind = e.get("type", "sar_person")
    if kind == "sar_person":
        from sar_person.eval_protocol import get_eval_encoder
        a = e.get("args", {})
        enc, tag = get_eval_encoder(
            a.get("encoder", "clip"), a.get("pretrain", "ViT-B/16"),
            _resolve(ckpt or a.get("ckpt")), device=device,
            irra_config=_resolve(a.get("irra_config")), irra_ckpt=_resolve(a.get("irra_ckpt")),
            irra_root=_resolve(a.get("irra_root")),
            img_size=tuple(a.get("img_size", (384, 128))),
            full_finetune=a.get("full_finetune"))
        return enc, e.get("tag", name), e
    if kind == "factory":
        from . import factories
        fn = getattr(factories, e["factory"])
        enc = fn(**{k: (_resolve(v) if k.endswith(("root", "ckpt", "config")) else v)
                    for k, v in (e.get("args") or {}).items()}, device=device)
        return enc, e.get("tag", name), e
    if kind == "precomputed":
        from .precomputed import Precomputed
        return Precomputed(_resolve(e["args"]["path"])), e.get("tag", name), e
    raise SystemExit(f"{name}: unknown adapter type {kind!r}")
