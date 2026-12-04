#!/usr/bin/env python3
"""Run any command and keep its terminal output in logs/, like the Python entry points do.

    python tools/logrun.py bash scripts/run_all.sh eval
    python tools/logrun.py pytest tests -q
    python tools/logrun.py --name rasa_eval -- python third_party/RaSa/Retrieval.py ...

The log is logs/<date>/<time>_<name>.log; the exit code is the command's own.
See orp2/termlog.py.
"""
import subprocess
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from orp2.termlog import start_logging  # noqa: E402


def main() -> int:
    argv, name = sys.argv[1:], None
    if argv[:1] == ["--name"] and len(argv) > 1:
        name, argv = argv[1], argv[2:]
    if argv[:1] == ["--"]:
        argv = argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv else 2
    auto = "_".join(Path(a).stem for a in argv[:3] if not a.startswith("-"))
    start_logging(name=name or auto, command=argv)
    try:
        return subprocess.call(argv)
    except FileNotFoundError:
        print(f"logrun: command not found: {argv[0]}", file=sys.stderr)
        return 127


if __name__ == "__main__":
    rc = main()   # look sys.exit up after start_logging() has hooked it, so the log records rc
    sys.exit(rc)
