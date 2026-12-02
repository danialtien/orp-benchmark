import numpy as np
import pytest
from PIL import Image

from orp2 import degradation as D
from orp2.nomad_balance import matched_indices


def test_seed_matches_ksc_generator():
    ob = pytest.importorskip("sar_person.occlude_bench")
    for key in ("imgs/0001_c1.jpg", "ICFG/test/1234/0015_0.jpg", "x"):
        assert D.seed_for(key) == ob._seed_for(key)


@pytest.mark.parametrize("kind", D.KINDS)
def test_degradations_keep_size_and_change_pixels(kind):
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (96, 32, 3), dtype=np.uint8))
    out = D.degrade(img, kind, 0.6, seed=1)
    assert out.size == img.size and out.mode == "RGB"
    assert not np.array_equal(np.asarray(out), np.asarray(img))
    again = D.degrade(img, kind, 0.6, seed=1)
    assert np.array_equal(np.asarray(out), np.asarray(again))      # deterministic


def test_jpeg_quality_map():
    assert D.jpeg_quality(0.0) == 95 and D.jpeg_quality(1.0) == 5
    assert D.cell_tag("cuhk", "blur", 0.3) == "cuhk_deg_blur_l30"


def test_nomad_matching_balances_confounders():
    rng = np.random.default_rng(0)
    gal, h = [], []
    for i in range(3000):
        vis = int(rng.choice([20, 30, 50, 60, 70, 80, 90, 100]))
        # confounded on purpose: low visibility -> more lying / smaller crops
        act = "lying" if (vis <= 50 and rng.random() < 0.8) else rng.choice(["walking", "lying"])
        gal.append({"visibility": vis, "activity": str(act), "altitude_m": int(rng.choice([10, 30]))})
        h.append(rng.normal(130 if vis <= 50 else 210, 25))
    bins = [(10, 40), (50, 60), (70, 80), (90, 100)]
    idx, rep = matched_indices(gal, np.asarray(h), bins, seed=0)
    sizes = {len(v) for v in idx.values()}
    assert len(sizes) == 1 and sizes.pop() > 0                    # equal gallery size per bin
    mixes = list(rep["activity_mix"].values())
    assert all(m == mixes[0] for m in mixes)                      # identical activity mix
