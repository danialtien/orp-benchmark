# Rank-1 Hides the Collapse Across Models — ORP v2 (IEEE Access extension, plan B)

This branch extends the KSC 2026 reproducibility package (Occlusion Retention
Protocol, ORP) into the code base of the IEEE Access journal version. The KSC
release is kept intact — its code, configurations, manifests and per-query
results still reproduce every number of the conference paper (see
[`docs/KSC2026_README.md`](docs/KSC2026_README.md)). Everything new lives in
`orp2/`, `configs/v2/`, `tools/run_v2.py` and `tests/test_orp2_*.py`. The only
change to the KSC code is an opt-in loss term in the trainer (off by default,
so every KSC run is unchanged).

> **Status (2026-11-27).** Code and plan are in place; **no new result exists
> yet.** All numbers below marked *KSC* come from the published conference
> paper and its logs. Third-party adapters are marked `pending` / `unverified`
> in `configs/v2/models.yaml` until they pass their clean-R@1 gate.

---

## 1. Topic

**Occlusion robustness of text-to-image person retrieval (TBPR) for drone
search and rescue (SAR), measured beyond Rank-1.**

Working title: *Rank-1 Hides the Collapse Across Models: A Controlled Occlusion
Robustness Benchmark for Text-to-Image Person Retrieval.*

In SAR, the most occluded view of a missing person (under foliage, partly
behind rocks) may be the only view a drone captures. Retrieval benchmarks rank
models by Rank-1, which only checks the *easiest* correct image. The paper asks
whether the *hardest* correct image — what mINP measures — survives occlusion,
across models, and why it does not.

## 2. Problem

*KSC finding.* Under heavy foliage on ICFG-PEDES, the published IRRA checkpoint
keeps 58.6 % of its clean Rank-1 but only 7.8 % of its clean mINP: Rank-1
overstates robustness. Four questions were left open:

| # | Open problem | Why it matters |
|---|---|---|
| P1 | **One model family.** The collapse was shown only for IRRA-based models (IRRA, our re-implementation D, D+A, IRRA+A) plus zero-shot CLIP. | It may be a property of IRRA, not of TBPR. |
| P2 | **Cause not isolated.** Rank-1 looks at the best of k positives and INP at the worst, so *any* degradation makes R@1 look more robust than mINP; generic degradation (blur, low resolution) may do the same as occlusion. | Without controls, "occlusion collapses the hardest positive" is not established. CIL-ReID (NeurIPS 2021) already reported mINP near zero under image corruption in image-to-image ReID, without explaining it. |
| P3 | **Metrics and real occlusion are unreliable.** Relative retention cannot rank models (*KSC*: zero-shot CLIP 51.26 vs IRRA 53.26 mINP-AURC); NOMAD's real visibility buckets are confounded with pose and crop size (*KSC*: the 50 %-visible bucket is mostly hiding/lying people, median crop 128 vs 213 px, 20 queries). | A benchmark needs a metric that ranks models the way real occlusion does. |
| P4 | **No remedy that transfers.** Occlusion augmentation gains ~+10 mINP-AURC on its own occluder family but only +0.34 on out-of-family occluders (*KSC*); no objective targets the hardest positive; our host trails RDE by 8.4 R@1 (67.53 vs 75.94 on CUHK-PEDES). | A diagnosis paper is stronger with a remedy, even a simple one. |

Research questions: **RQ1** Does the Rank-1/mINP gap under occlusion appear in
every modern TBPR model? **RQ2** Is it larger than what k positives and generic
degradation explain? **RQ3** Which metric ranks models consistently with real
occlusion? **RQ4** Can the hardest positive be optimised directly without
losing clean Rank-1?

## 3. Solution

**A. ORP v2 — measure correctly (inference only).**

* *Multi-model benchmark.* Every model is scored on the same 45 KSC occluded
  galleries (3 geometries × 5 coverages × 3 benchmarks) with the same ranking
  and metric code, through one adapter interface (`orp2/adapters`): zero-shot
  CLIP, published IRRA, TBPS-CLIP (full and simplified), RDE, RaSa, plus our own
  checkpoints. Each adapter must first reproduce the model's clean CUHK-PEDES
  R@1 (the *gate*).
* *Degradation control* (`orp2/degradation.py`). Blur, downscale, JPEG and
  noise at 8 severities on every gallery image, same per-image seeding. Each
  control curve is read at the Rank-1 retention of every occlusion cell
  (`orp2/matched.py`), so occlusion and control are compared at equal Rank-1
  cost.
* *k null model* (`orp2/null_model.py`). Positives of a query redrawn i.i.d.
  from the cell's own single-positive difficulty: what the divergence would be
  if it were only "min vs max of k". Plus k-subsampling and a score-noise null.
* *Decomposition* (`orp2/decompose.py`). log Div = k-null part + generic
  degradation part + **occlusion excess**, every term with a paired
  identity-level bootstrap CI.
* *Metric validity* (`orp2/ranking.py`, `orp2/nomad_balance.py`). Kendall τ
  between each metric's model ranking on ORP and the ranking on NOMAD
  visibility buckets matched on activity, altitude and crop size.

**B. Remedies — repair the hardest positive.**

* *Training-free* (`orp2/rerank.py`, `orp2/adapters/tta.py`): database-side
  augmentation (DBA), α-query expansion, k-reciprocal encoding, flip TTA. They
  let an occluded view borrow evidence from the person's other views.
* *C1, hardest-positive loss* (`orp2/losses/hardest_positive.py`): for every
  caption, a soft minimum over all same-identity images must beat a soft maximum
  over other identities by a margin. It is the unified form of Circle loss with
  uniform weights, applied cross-modally — the claim is the target (the hardest
  cross-modal positive), not the functional form. It needs PK sampling.
  Fine-tuned briefly on two hosts: **IRRA** (this trainer, from the published
  backbone) and **RDE** (its official code, patched — see `third_party/`).

## 4. Contribution

1. **The first controlled, multi-model occlusion benchmark for TBPR**: 5–6
   public models × 3 benchmarks × 15 seeded, area-measured occlusion cells,
   released as ORP v2 (generator, manifests, adapters, analysis).
2. **A decomposition of the hardest-positive collapse** into what k positives
   explain, what generic degradation explains, and what is specific to
   occlusion — the point that separates this work from corruption benchmarks
   such as CIL-ReID.
3. **Metric validation**: evidence on which metric (absolute-mINP AUC,
   retention AURC, Rank-1) ranks models consistently with real, confound-matched
   occlusion.
4. **Remedies**: training-free re-ranking applied to every model, and C1 as a
   short fine-tune on two hosts, each reported against a control that differs
   by exactly one change. A null result is reported as such.
5. **Evaluation guidance for SAR retrieval**: report absolute mINP and
   single-observation success (SO@K) with identity-level CIs next to Rank-1.

## 5. Evaluation

**Pre-registered in [`configs/v2/orp_v2.yaml`](configs/v2/orp_v2.yaml) before any new model is scored.**

| Exp. | What | Training | Answers |
|---|---|---|---|
| E1 | ORP grid on every gated model (clean + 15 cells × 3 benchmarks) | no | RQ1 |
| E2 | Degradation control: 4 kinds × 8 levels, matched at Rank-1 retention | no | RQ2 |
| E3 | k null model, k-subsampling, score-noise null | no | RQ2 |
| E4 | NOMAD visibility buckets matched on activity / altitude / crop size; Kendall τ | no | RQ3 |
| E5 | Training-free remedies on every model (DBA, α-QE, k-reciprocal, flip TTA) | no | RQ4 |
| E6 | C1 fine-tune: IRRA host 2×2 {PK control, +C1} × {no occlusion aug, +aug}, RDE host {control, +C1}; 3 seeds each | short | RQ4 |
| E7 | Out-of-family occluders (MGCC occluder library) and matched NOMAD for the best remedy | no | RQ4 |

* **Primary endpoint:** `AUC_abs(mINP)` = 100 × mean over geometries of the
  trapezoid area of absolute mINP over coverage 0.1–0.5, divided by 0.4.
  Secondary: AUC_abs(R@1), mINP-AURC (KSC retention), AUC_abs(SO@10), Div per cell.
* **Statistics:** paired, identity-level (cluster) percentile bootstrap,
  B = 2000; NOMAD over actors. A finding is stated only if it holds on ≥ 4 of 5
  models (E1–E3) or on every seed (E6).
* **Gates.**
  **G1** (after E1–E3): grid-mean occlusion excess over the most conservative
  control has a CI above 0 on ≥ 4 models; otherwise the paper is reframed as
  degradation-tail robustness.
  **G2**: every adapter reproduces its clean R@1 within tolerance, or its
  numbers stay out.
  **G3** (E6): ΔAUC_abs(mINP) CI above 0 and clean R@1 drop ≤ 1 point on every
  seed; otherwise C1 is reported as a negative result.
  **G4** (E7): gain on out-of-family occluders above the KSC bound (+0.34) and
  ≥ 0 on matched NOMAD.

The schedule and the run order are in [`docs/PLAN_B.md`](docs/PLAN_B.md).

---

## 6. Setup

Same environment as the KSC release (Python 3.10, PyTorch with CUDA, one RTX
3090 per run): `bash scripts/setup_env.sh`, or `pip install -r requirements.txt`
after installing PyTorch. ORP v2 adds no dependency. Datasets: see
[`docs/DATASETS.md`](docs/DATASETS.md). Third-party models:
[`third_party/README.md`](third_party/README.md).

```bash
pytest -q tests/test_orp2_*.py          # ORP v2 unit tests, CPU only
```

## 7. Running plan B

```bash
# 0. KSC occluded galleries (once; reused unchanged by ORP v2)
python tools/run_config.py occlude configs/eval/orp_ground.yaml --data-root ../Dataset --out-root runs
# 1. degradation-control galleries (E2, once)
python tools/run_v2.py degrade --data-root ../Dataset --workers 8
# 2. score a model on clean + ORP grid + controls (E1, E2); the clean CUHK cell checks its gate
python tools/run_v2.py score --model irra_published --gpu 0
python tools/run_v2.py score --model rde --gpu 0
python tools/run_v2.py gates
# 3. remedies on saved features (E5)
python tools/run_v2.py remedy --model rde --remedy dba
python tools/run_v2.py score  --model rde --tta flip --cells clean orp --gpu 0
# 4. matched NOMAD buckets (E4)
python tools/run_v2.py nomad --model rde --gpu 0
# 5. C1 fine-tuning arms, IRRA host (E6); irra_init as in the KSC release
python tools/run_config.py train configs/train/irra_init.yaml --out-root runs --irra-pth ../IRRA/logs/CUHK_PEDES/best.pth
python tools/run_config.py train configs/v2/train/IRRA_C1_s0.yaml --data-root ../Dataset --out-root runs --gpu 0
python tools/run_v2.py score --model IRRA_C1_s0 --gpu 0
# 6. every table, CI and gate verdict
python tools/run_v2.py analyze           # -> results_v2/report.md
```

`--dry-run` prints the commands of any step. Outputs:
`runs_v2/<model>/<benchmark>/<cell>/metrics.json` (+ `features.npz`),
`results_v2/{summary.csv, decomposition.json, h2.csv, comparisons.csv, tau.json, report.md}`.

### Terminal logs

Every Python entry point (`tools/`, `scripts/`, `analysis/`, `orp2/`, `sar_person/`)
copies what it prints, including the output of the processes it starts and any
traceback, to `logs/<date>/<time>_<command>.log`, e.g.
`logs/2026-12-03/120455_run_v2_score_rde.log`. The terminal shows the same output
as before. Each log starts with the full command, working directory, host, Python,
git commit and `CUDA_VISIBLE_DEVICES`, and ends with the duration and exit status;
`logs/index.tsv` has one line per finished command. Progress bars are kept as
their final state only.

    python tools/logrun.py bash scripts/run_all.sh eval   # log any other command
    ORP_LOG=0 python tools/run_v2.py analyze               # no log for this run
                                                           # (PowerShell: $env:ORP_LOG="0")

`ORP_LOG_DIR` moves the logs elsewhere. `logs/` is git-ignored. Code: `orp2/termlog.py`.

## 8. What is new in this branch

```
orp2/                    ORP v2 analysis layer (NumPy; torch only for the C1 loss)
  metrics.py             per-query metrics from positive ranks, AUC_abs, AURC, Div, SO@K
  runs.py, bootstrap.py  load scored cells; paired identity-level bootstrap
  null_model.py          k null model, k-subsampling, score-noise null
  degradation.py         degradation-control galleries (CLI)
  matched.py, decompose.py  matched-Rank-1 reading; log-Div decomposition, G1 verdict
  ranking.py             Kendall tau-b with bootstrap (H3)
  nomad_balance.py       confound-matched NOMAD visibility buckets (CLI)
  rerank.py              DBA, alpha-QE, k-reciprocal encoding
  adapters/              model registry: sar_person | factory (third-party) | precomputed; flip TTA
  losses/                C1 hardest-positive loss (NumPy reference + PyTorch)
  cli/                   score.py, remedies.py, analyze.py
configs/v2/              orp_v2.yaml (pre-registered plan), models.yaml, train/ (E6 arms)
tools/run_v2.py          driver for every plan-B step
tests/test_orp2_*.py     unit tests (metrics, null model, decomposition, C1, remedies, ranking, NOMAD matching)
third_party/README.md    which repos to clone where; RDE C1 patch notes
docs/PLAN_B.md           schedule, run order, decision points
docs/KSC2026_README.md   the KSC release README, unchanged
sar_person/encoders.py, train_dataset.py   + opt-in C1 term (--hp-loss-weight, default 0)
```

## 9. Known gaps (to close before results are reported)

* `tbps_clip`, `tbps_clip_simplified`, `rasa`: adapters are stubs until the
  repositories are cloned into `third_party/`; `rde`: written against the IRRA
  code layout RDE inherits, **unverified** until its gate passes.
* RDE fine-tuning with C1 runs in RDE's own code; the patch is described in
  `third_party/README.md` and is finalised after reading that code.
* Gates for TBPS-CLIP simplified and RaSa need the values from their papers.
* The KSC occluded galleries for out-of-family occluders (`manifests/occluded_oof/`)
  still lack pixel hashes (as stated in the KSC release).

## 10. License

MIT, as the KSC release (see [`LICENSE`](LICENSE)); third-party code under
`third_party/` keeps its own license and is not redistributed.
