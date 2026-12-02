"""Horizontal-flip test-time augmentation for any dual encoder (a remedy arm).

The gallery feature becomes the normalised mean of the image's and its mirror's
features. Flipped copies are written once to ``cache_dir`` (PNG, lossless) so
the wrapped encoder keeps its own preprocessing untouched.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


class FlipTTA:
    def __init__(self, enc, cache_dir: str | Path):
        if not hasattr(enc, "encode_images"):
            raise TypeError("FlipTTA needs a dual encoder (encode_images/encode_texts)")
        self.enc = enc
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.tag = f"{getattr(enc, 'tag', type(enc).__name__)}+flip"

    def _flipped(self, p: str) -> str:
        from PIL import Image, ImageOps
        h = hashlib.sha1(str(p).encode("utf-8")).hexdigest()[:20]
        out = self.cache / f"{h}.png"
        if not out.exists():
            with Image.open(p) as im:
                ImageOps.mirror(im.convert("RGB")).save(out)
        return str(out)

    def encode_images(self, paths, batch: int = 64):
        a = np.asarray(self.enc.encode_images(paths, batch=batch), np.float32)
        b = np.asarray(self.enc.encode_images([self._flipped(p) for p in paths], batch=batch),
                       np.float32)
        m = a + b
        return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-8)

    def encode_texts(self, texts, batch: int = 64):
        return self.enc.encode_texts(texts, batch=batch)
