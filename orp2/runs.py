"""Load scored cells from disk into aligned per-query arrays.

Layout written by ``tools/run_v2.py score`` (one folder per scored gallery)::

    runs_v2/<model>/<benchmark>/<cell>/metrics.json
        cell = clean | torso_l10 ... foliage_l50 | deg_blur_l20 ... | nomad_vis050 ...

Each ``metrics.json`` holds ``per_query.query_index``, ``per_query.pos_ranks``
and (from ``orp2.cli.score``) ``per_query.query_pid``. Older KSC outputs of
``sar_person.eval_protocol`` lack the pid; pass ``query_pids`` explicitly then.

Every cell of one (model, benchmark) must answer the same queries in the same
order -- true by construction, because occlusion only touches the gallery. The
loader checks it instead of assuming it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import metrics as M


@dataclass
class Cell:
    name: str
    query_index: np.ndarray
    pos_ranks: List[List[int]]
    n_gallery: int
    data: Dict[str, np.ndarray] = field(default_factory=dict)   # per-query vectors

    @classmethod
    def from_metrics(cls, name: str, d: dict) -> "Cell":
        pq = d["per_query"]
        pr = pq["pos_ranks"]
        c = cls(name, np.asarray(pq["query_index"], dtype=np.int64), pr,
                int(d["overall"]["n_gallery"]))
        c.data = M.per_query(pr)
        return c

    def mean(self, key: str) -> float:
        return float(self.data[key].mean())


@dataclass
class Run:
    model: str
    benchmark: str
    query_pids: np.ndarray
    cells: Dict[str, Cell]

    def has(self, *names: str) -> bool:
        return all(n in self.cells for n in names)

    def values(self, key: str, names: Sequence[str]) -> Dict[str, float]:
        return {n: self.cells[n].mean(key) for n in names}

    def matrix(self, key: str, names: Sequence[str]) -> np.ndarray:
        """(len(names), n_query) per-query values, rows in ``names`` order."""
        return np.stack([self.cells[n].data[key] for n in names])


def load_cell(path: Path) -> tuple[Cell, Optional[np.ndarray]]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    cell = Cell.from_metrics(Path(path).parent.name, d)
    pids = d["per_query"].get("query_pid")
    return cell, (np.asarray(pids).astype(str) if pids is not None else None)


def load_run(root: Path, model: str, benchmark: str,
             query_pids: Optional[Sequence[str]] = None,
             cells: Optional[Sequence[str]] = None) -> Run:
    base = Path(root) / model / benchmark
    if not base.is_dir():
        raise FileNotFoundError(base)
    found: Dict[str, Cell] = {}
    pids = None if query_pids is None else np.asarray(query_pids).astype(str)
    ref_idx = None
    for f in sorted(base.glob("*/metrics.json")):
        name = f.parent.name
        if cells is not None and name not in cells:
            continue
        c, p = load_cell(f)
        if ref_idx is None:
            ref_idx = c.query_index
        elif not np.array_equal(ref_idx, c.query_index):
            raise ValueError(f"{model}/{benchmark}/{name}: query set differs from "
                             f"the other cells -- the gallery was not the only change")
        if pids is None and p is not None:
            pids = p
        found[name] = c
    if not found:
        raise FileNotFoundError(f"no */metrics.json under {base}")
    if pids is None:
        raise ValueError(f"{model}/{benchmark}: no query pids in metrics.json; "
                         "pass query_pids (score with orp2.cli.score to record them)")
    if len(pids) != len(ref_idx):
        raise ValueError(f"{model}/{benchmark}: {len(pids)} pids for {len(ref_idx)} queries")
    return Run(model, benchmark, pids, found)


def discover(root: Path) -> Dict[str, List[str]]:
    """``{model: [benchmarks]}`` present under ``root``."""
    out: Dict[str, List[str]] = {}
    for m in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        bs = [b.name for b in sorted(m.iterdir()) if b.is_dir()
              and any(b.glob("*/metrics.json"))]
        if bs:
            out[m.name] = bs
    return out
