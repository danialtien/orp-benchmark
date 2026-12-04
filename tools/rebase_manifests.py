#!/usr/bin/env python3
"""Rewrite absolute image paths in EvalSet manifests made on another machine.

The KSC occluded galleries (../Dataset/Result/occluded) were built on the Linux
box, so every ``image`` / ``source_image`` starts with
``/home/tiendoit/Project/PersonIdentity``. This writes path-rebased copies
(originals untouched, they are md5-checked in MANIFESTS.md5):

    python tools/rebase_manifests.py --src ../Dataset/Result/occluded/manifests \
        --dst runs/occluded/manifests --old /home/tiendoit/Project/PersonIdentity --new ..

``--new`` is resolved to an absolute path. Every rebased gallery image is
checked to exist unless ``--no-check``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

KEYS = ("image", "source_image")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--old", default="/home/tiendoit/Project/PersonIdentity")
    ap.add_argument("--new", required=True, help="replacement root (resolved to absolute)")
    ap.add_argument("--no-check", action="store_true")
    a = ap.parse_args()
    new = a.new if a.no_check else Path(a.new).expanduser().resolve().as_posix()
    old = a.old.rstrip("/")
    dst = Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    n_files = n_missing = 0
    for f in sorted(Path(a.src).glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        for g in d["gallery"]:
            for k in KEYS:
                p = g.get(k)
                if isinstance(p, str) and p.startswith(old):
                    g[k] = new + p[len(old):]
            if not a.no_check and not Path(g["image"]).exists():
                n_missing += 1
                if n_missing <= 5:
                    print(f"[missing] {f.name}: {g['image']}", file=sys.stderr)
        d.setdefault("meta", {})["rebased_from"] = str(f.as_posix())
        (dst / f.name).write_text(json.dumps(d, indent=1), encoding="utf-8")
        n_files += 1
    print(json.dumps({"manifests": n_files, "dst": str(dst), "new_root": new,
                      "missing_images": None if a.no_check else n_missing}))
    return 1 if n_missing else 0


if __name__ == "__main__":
    import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1]))  # terminal log -> logs/, see orp2/termlog.py
    from orp2.termlog import start_logging; start_logging()
    sys.exit(main())
