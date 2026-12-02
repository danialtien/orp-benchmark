"""ORP v2: the analysis layer of the IEEE Access extension (plan B).

The KSC 2026 release (``sar_person/``, ``analysis/``, ``configs/train|eval``)
is left untouched; everything new lives here:

    metrics      per-query metrics from positive ranks, absolute-mINP endpoint,
                 retention / AURC / Div, single-observation success (SO@K)
    runs         loads ``runs_v2/<model>/<benchmark>/<cell>/metrics.json``
    bootstrap    paired identity-level bootstrap for any per-query statistic
    null_model   k null model (i.i.d. negative ranks), k-subsampling,
                 score-noise null
    degradation  degradation-control galleries (blur, downscale, JPEG, noise)
    matched      read a curve at a matched Rank-1 retention
    decompose    log Div = k/marginal part + degradation part + occlusion excess
    ranking      Kendall tau-b between model rankings, with bootstrap
    rerank       training-free remedies (DBA, alpha-QE, k-reciprocal encoding)
    nomad_balance pose / altitude / crop-size matched NOMAD visibility subsets
    adapters     one interface for every model scored (CLIP, IRRA, TBPS-CLIP,
                 RDE, RaSa, precomputed similarities)
    losses       C1, the hardest-positive loss used in the fine-tuning arm
"""
__version__ = "0.1.0"
