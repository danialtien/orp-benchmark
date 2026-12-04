"""Degradation-control galleries: generic image degradation at many severities.

Question this answers (H2 of the journal version): is the Rank-1 / mINP
divergence under occlusion larger than under a degradation that removes no
body part? Each control degrades EVERY gallery image of a benchmark, exactly as
the ORP occlusion cells do, with the same per-image seeding
(``sar_person.occlude_bench._seed_for``), so a control cell and an occlusion
cell differ only in what was done to the pixels.

Kinds and their severity map (level L >= 0; the pre-registered grid is
L = 0.1 ... 0.8, the 2026-12-04 amendment extends it, see ``extended_levels``
in configs/v2/orp_v2.yaml):

    blur       Gaussian blur, sigma = 0.5 + 4 L          (as occlude_bench.blur)
    downscale  resize to max(1 - 0.9 L, 0.05) of the size (bicubic) and back up
    jpeg       re-encode at quality round(95 - 90 L), clipped to [5, 95]
    noise      additive Gaussian noise, std = 45 L       (as occlude_bench.noise)

blur and noise stay meaningful above L = 1 (sigma 8.5 / std 90 at L = 2);
downscale saturates at L ~ 1.06 and jpeg at L = 1.0, so their grids stop there.

Severities do not need to match occlusion levels: the analysis reads every
control curve at the Rank-1 retention of each occlusion cell
(``orp2.matched``). The default grid (8 levels) is dense enough for that.

    python -m orp2.degradation --benchmark cuhk --kinds blur downscale jpeg noise \
        --levels 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 \
        --data-root ../Dataset --evalset-cache runs/evalsets --out-root runs/degraded
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
from functools import partial
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image, ImageFilter

log = logging.getLogger(__name__)

KINDS = ("blur", "downscale", "jpeg", "noise")
DEFAULT_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def seed_for(key: str) -> int:
    """Byte-for-byte the per-image seed of ``sar_person.occlude_bench._seed_for``."""
    return int.from_bytes(hashlib.sha1(str(key).encode("utf-8")).digest()[:4],
                          "little") & 0x7FFFFFFF


def jpeg_quality(level: float) -> int:
    return int(np.clip(round(95 - 90 * level), 5, 95))


def degrade(img: Image.Image, kind: str, level: float, seed: int) -> Image.Image:
    img = img.convert("RGB")
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(0.5 + 4.0 * level))
    if kind == "downscale":
        w, h = img.size
        s = max(1.0 - 0.9 * level, 0.05)
        small = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
        return small.resize((w, h), Image.BICUBIC)
    if kind == "jpeg":
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=jpeg_quality(level))
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if kind == "noise":
        rng = np.random.default_rng(seed)
        a = np.asarray(img, np.float32) + rng.normal(0, 45.0 * level, (img.size[1], img.size[0], 3))
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    raise ValueError(f"unknown degradation {kind!r}; choose from {KINDS}")


def cell_tag(bench: str, kind: str, level: float) -> str:
    return f"{bench}_deg_{kind}_l{int(round(level * 100)):02d}"


def _one(job, kind: str, level: float):
    src, dst, key = job
    dst = Path(dst)
    if dst.exists():
        return src, str(dst)
    try:
        img = Image.open(src).convert("RGB")
    except (OSError, ValueError) as e:
        log.warning("[deg] cannot read %s (%s)", src, e)
        return src, None
    dst.parent.mkdir(parents=True, exist_ok=True)
    out = degrade(img, kind, level, seed_for(key))
    # PNG for every kind: a JPEG save would add compression to blur/noise/
    # downscale and double-compress the jpeg kind, so the severity map would lie.
    out.save(dst.with_suffix(".png"))
    return src, str(dst.with_suffix(".png"))


def make_control(es, bench: str, kind: str, level: float, out_root: Path,
                 workers: int = 0):
    """Degrade every gallery image of ``es``; return the derived EvalSet."""
    tag = cell_tag(bench, kind, level)
    img_dir = Path(out_root).expanduser().resolve() / "images" / tag
    jobs = [(g["image"], str(img_dir / f"{i:07d}_{Path(g['image']).stem}.png"),
             g.get("image_id") or Path(g["image"]).name)
            for i, g in enumerate(es.gallery)]
    fn = partial(_one, kind=kind, level=level)
    if workers and workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            results = pool.map(fn, jobs, chunksize=32)
    else:
        results = [fn(j) for j in jobs]
    mapping = {s: d for s, d in results if d}
    return es.with_gallery_images(mapping, tag, {
        "control": "degradation", "kind": kind, "level": level,
        "jpeg_quality": jpeg_quality(level) if kind == "jpeg" else None,
        "n_gallery": len(es.gallery), "clean_manifest": es.name})


def main(argv: List[str] | None = None) -> None:
    from sar_person.eval_sets import EvalSet, build as build_evalset

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--benchmark", help="cuhk | icfg | rstp")
    ap.add_argument("--manifest", help="clean EvalSet json instead of --benchmark")
    ap.add_argument("--data-root", default="../Dataset")
    ap.add_argument("--evalset-cache", default=None)
    ap.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS)
    ap.add_argument("--levels", nargs="+", type=float, default=list(DEFAULT_LEVELS))
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if bool(a.benchmark) == bool(a.manifest):
        raise SystemExit("pass exactly one of --benchmark / --manifest")
    es = (EvalSet.load(a.manifest) if a.manifest else
          build_evalset(a.benchmark, a.data_root, cache_dir=a.evalset_cache))
    bench = a.benchmark or es.name
    out_root = Path(a.out_root)
    written: List[Dict] = []
    for kind in a.kinds:
        for lv in a.levels:
            d = make_control(es, bench, kind, lv, out_root, a.workers)
            p = d.save(out_root / "manifests" / f"{d.name}.json")
            written.append({"kind": kind, "level": lv, "manifest": str(p),
                            "gallery": len(d.gallery)})
            log.info("[deg] %s: %d images", d.name, len(d.gallery))
    # merge with an existing index: the extended levels are written by
    # separate per-kind calls and must not drop the pre-registered entries
    idx = out_root / f"index_{bench}_deg.json"
    merged: Dict[str, Dict] = {}
    if idx.exists():
        try:
            for c in json.loads(idx.read_text(encoding="utf-8")).get("controls", []):
                merged[Path(c["manifest"]).name] = c
        except (ValueError, KeyError):
            log.warning("[deg] unreadable %s; rewriting it", idx)
    for c in written:
        merged[Path(c["manifest"]).name] = c
    controls = sorted(merged.values(), key=lambda c: (c["kind"], c["level"]))
    idx.write_text(json.dumps({"clean": es.name, "controls": controls}, indent=2), encoding="utf-8")
    print(json.dumps({"index": str(idx), "n_written": len(written), "n_manifests": len(controls)}, indent=2))


if __name__ == "__main__":
    import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1]))  # terminal log -> logs/, see orp2/termlog.py
    from orp2.termlog import start_logging; start_logging()
    main()
