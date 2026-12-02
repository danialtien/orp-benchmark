# Plan B — schedule, run order and decision points

Target: about 30–35 days from 2026-11-30, two RTX 3090 (GPU0 for inference,
GPU1 for training). Dates are estimates; the gates decide what the paper says.

| Phase | Dates (est.) | GPU0 | GPU1 | Gate |
|---|---|---|---|---|
| P0 Setup | 30/11–02/12 | clone `third_party/`, verify KSC galleries (`scripts/verify_occlusion.py`), generate degradation controls, score clean CUHK of every model | `irra_init` conversion + gate | **G2** per model |
| P1 Diagnosis | 03/12–10/12 | E1 + E2 for every gated model (`tools/run_v2.py score`); E3 is computed offline by `analyze` | E6 IRRA arms, seed 0 (4 runs × ~1.6 h) | **G1** on 10/12 |
| P2 Remedies | 11/12–17/12 | E5 (remedies, flip TTA) on every model; E4 matched NOMAD | E6 IRRA seeds 1–2 (8 runs); RDE patch + RDE arms | — |
| P3 Transfer | 18/12–22/12 | E7 (out-of-family, NOMAD) for the best remedy and C1 | spare / re-runs | **G3**, **G4** |
| P4 Writing | 18/12–03/01 | figures from `results_v2/` | — | overlap with KSC < 35 % |

GPU budget (estimates, to be replaced by measured times): scoring one model on
48 cells × 3 benchmarks ≈ 1–2 GPU-h; 7 models ≈ 10–14 GPU-h. IRRA arms: 12 runs
× 1.6 h ≈ 20 GPU-h (KSC: one D+A-style run is 1.6 h). RDE arms: measured after
the first RDE run.

## Decision points

* **G2 fails for a model** → fix its adapter (preprocessing, checkpoint keys,
  fusion rule); its numbers never enter a table while it fails.
* **G1 fails** (no occlusion excess over the conservative control on ≥ 4
  models) → the paper's message becomes "Rank-1 hides tail collapse under any
  image degradation, most severely under occlusion"; E1, E3, E4 still stand.
* **G3 fails** (C1 not better than its control on every seed, or clean R@1
  drops > 1 point) → C1 is reported as a negative result with its control; the
  paper remains an analysis + benchmark paper with training-free remedies.
* **G4 fails** → claims stay within the synthetic occluder family; stated as a
  limitation.

## Run order (copy-paste)

```bash
# P0
python tools/run_config.py occlude configs/eval/orp_ground.yaml --data-root ../Dataset --out-root runs
python scripts/verify_occlusion.py --data-root ../Dataset --benchmarks cuhk rstp icfg
python tools/run_v2.py degrade --data-root ../Dataset --workers 8
for m in clip_zs irra_published D rde tbps_clip tbps_clip_simplified rasa; do
  python tools/run_v2.py score --model $m --cells clean --benchmarks cuhk --gpu 0; done
python tools/run_v2.py gates
# P1
for m in <every model that passed G2>; do python tools/run_v2.py score --model $m --gpu 0; done
python tools/run_v2.py analyze           # read results_v2/h2.csv for G1
# E6, IRRA host (GPU1)
python tools/run_config.py train configs/train/irra_init.yaml --out-root runs --irra-pth ../IRRA/logs/CUHK_PEDES/best.pth
for a in IRRA_PK IRRA_C1 IRRA_PKA IRRA_C1A; do for s in 0 1 2; do
  python tools/run_config.py train configs/v2/train/${a}_s${s}.yaml --data-root ../Dataset --out-root runs --gpu 1
  python tools/run_v2.py score --model ${a}_s${s} --cells clean orp --gpu 1; done; done
# P2
for m in <models>; do python tools/run_v2.py remedy --model $m --remedy dba; done
python tools/run_v2.py nomad --model <model> --gpu 0
python tools/run_v2.py analyze
```

## Not in plan B (left for the follow-up method paper)

Full VITAL (visibility-aware pooling, clean→occluded distillation, SAM-cut
occluders with curriculum), a re-trained strong host within ±0.5 R@1 of RDE,
plug-in on three hosts, aerial adaptation with replay.
