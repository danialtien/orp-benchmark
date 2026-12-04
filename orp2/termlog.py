"""Keep a copy of everything a command prints to the terminal.

Every entry point of the repo calls ``start_logging()`` first thing under
``if __name__ == "__main__":``. From then on stdout and stderr are copied, at
file-descriptor level, into one log file per command, so the log also holds
what child processes (``subprocess``), C extensions and tracebacks print. The
terminal shows the same output as before.

    logs/2026-12-03/120455_run_v2_score_rde.log   one file per command
    logs/index.tsv                                 one line per finished command

Progress bars that redraw with ``\\r`` are stored as their final state only, and
colour codes are stripped, so the log reads like the terminal looked at the end.

To log a command that is not a Python entry point of this repo (bash, pytest,
third_party code): ``python tools/logrun.py <command ...>``.

Environment variables:
    ORP_LOG=0          no log for this command
    ORP_LOG_DIR=path   write logs there instead of <repo>/logs
    ORP_TERMLOG        set by a logging parent; a child process that sees it
                       does not open a second log (its output is already in
                       the parent's)

Standard library only, so it can be imported before anything else.
"""
from __future__ import annotations

import atexit
import codecs
import datetime as _dt
import os
import platform
import re
import shlex
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENV_ACTIVE = "ORP_TERMLOG"
_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_state = None


# ---------------------------------------------------------------- helpers
def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", s).strip("-._")


def _main_module() -> str | None:
    spec = getattr(sys.modules.get("__main__"), "__spec__", None)
    return getattr(spec, "name", None)


def _command_line() -> list[str]:
    mod = _main_module()
    head = ["python", "-m", mod] if mod else ["python", sys.argv[0] if sys.argv else ""]
    if not mod and sys.argv and sys.argv[0]:
        try:  # show tools/run_v2.py instead of an absolute path when inside the repo
            head[1] = Path(sys.argv[0]).resolve().relative_to(Path.cwd().resolve()).as_posix()
        except ValueError:
            pass
    return head + list(sys.argv[1:])


def _fmt(cmd: list[str]) -> str:
    return subprocess.list2cmdline(cmd) if os.name == "nt" else shlex.join(cmd)


def _default_name(cmd: list[str]) -> str:
    """run_v2_score_rde, run_config_train_IRRA_C1_s0, verify_occlusion, ..."""
    if cmd[:2] == ["python", "-m"]:
        prog, rest = cmd[2].rsplit(".", 1)[-1], cmd[3:]
    else:
        prog, rest = Path(cmd[1]).stem if len(cmd) > 1 else "python", cmd[2:]
    parts = [prog]
    if rest and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,23}", rest[0]):
        parts.append(rest[0])                       # subcommand: score, train, eval, ...
        if len(rest) > 1 and rest[1].lower().endswith((".yaml", ".yml")):
            parts.append(Path(rest[1]).stem)        # config name
    for flag in ("--model", "--remedy"):
        if flag in rest[:-1]:
            parts.append(rest[rest.index(flag) + 1])
    return _slug("_".join(parts))[:80] or "cmd"


def _git_rev() -> str:
    git = REPO / ".git"
    try:
        head = (git / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head[:10]
        ref = head.split(None, 1)[1]
        branch = ref.rsplit("/", 1)[-1]
        if (git / ref).exists():
            return f"{branch}@{(git / ref).read_text().strip()[:10]}"
        for line in (git / "packed-refs").read_text().splitlines():
            if line.endswith(" " + ref):
                return f"{branch}@{line[:10]}"
        return branch
    except OSError:
        return "?"


class _Sink:
    """Line-oriented log writer: keeps only the last redraw of a \\r line, drops ANSI codes."""

    def __init__(self, path: Path):
        self.f = open(path, "a", encoding="utf-8", newline="\n")
        self.lock = threading.Lock()
        self.pending: dict[int, str] = {}

    @staticmethod
    def _clean(line: str) -> str:
        return _ANSI.sub("", line.rstrip("\r").rsplit("\r", 1)[-1])

    def feed(self, key: int, text: str) -> None:
        with self.lock:
            buf = (self.pending.get(key, "") + text).replace("\r\n", "\n")
            *lines, buf = buf.split("\n")
            if len(buf) > 65536:  # a bar redrawn for hours without a newline
                buf = buf.rstrip("\r").rsplit("\r", 1)[-1] + ("\r" if buf.endswith("\r") else "")
            self.pending[key] = buf
            if lines:
                self.f.write("".join(self._clean(l) + "\n" for l in lines))
                self.f.flush()

    def write(self, text: str) -> None:
        with self.lock:
            self.f.write(text)
            self.f.flush()

    def close(self, footer: str) -> None:
        with self.lock:
            for buf in self.pending.values():
                if self._clean(buf):
                    self.f.write(self._clean(buf) + "\n")
            self.pending.clear()
            self.f.write(footer)
            self.f.close()


def _pump(rfd: int, console, key: int, sink: _Sink) -> None:
    dec = codecs.getincrementaldecoder("utf-8")("replace")
    while True:
        try:
            data = os.read(rfd, 65536)
        except OSError:
            break
        if not data:
            break
        text = dec.decode(data)
        if text:
            try:
                console.write(text)
                console.flush()
            except Exception:
                pass
            sink.feed(key, text)
    tail = dec.decode(b"", final=True)
    if tail:
        sink.feed(key, tail)
    os.close(rfd)


# ---------------------------------------------------------------- public API
def start_logging(name: str | None = None, command: list[str] | None = None) -> Path | None:
    """Start copying this process's terminal output to a log file. Returns its path.

    Safe to call more than once (later calls do nothing). Does nothing when
    ORP_LOG=0, when a parent process is already logging, or for --help.
    Never raises: if the log cannot be opened the command runs unlogged.
    """
    global _state
    if _state is not None:
        return _state["path"]
    if os.environ.get("ORP_LOG", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    if os.environ.get(ENV_ACTIVE):
        return None
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        return None
    try:
        return _start(name, command)
    except Exception as exc:  # logging must never stop a run
        print(f"[log] terminal log disabled: {exc!r}", file=sys.stderr)
        return None


def _start(name, command):
    global _state
    cmd = command or _command_line()
    now = _dt.datetime.now().astimezone()
    root = Path(os.environ.get("ORP_LOG_DIR") or REPO / "logs")
    day = root / now.strftime("%Y-%m-%d")
    day.mkdir(parents=True, exist_ok=True)
    stem = f"{now:%H%M%S}_{_slug(name) if name else _default_name(cmd)}"
    path = day / f"{stem}.log"
    if path.exists():
        path = day / f"{stem}_p{os.getpid()}.log"
    sink = _Sink(path)
    rel = os.path.relpath(path, Path.cwd()) if path.drive == Path.cwd().drive else str(path)
    sink.write(
        f"# command : {_fmt(cmd)}\n"
        f"# cwd     : {os.getcwd()}\n"
        f"# start   : {now:%Y-%m-%d %H:%M:%S %z}\n"
        f"# host    : {socket.gethostname()} | {platform.platform()} | "
        f"python {platform.python_version()} ({sys.executable})\n"
        f"# git     : {_git_rev()}\n"
        f"# CUDA_VISIBLE_DEVICES = {os.environ.get('CUDA_VISIBLE_DEVICES', '(unset)')}\n"
        f"# log     : {path}\n" + "-" * 78 + "\n"
    )

    for s in (sys.stdout, sys.stderr):
        try:
            s.flush()
        except Exception:
            pass
    orig_streams = (sys.stdout, sys.stderr)
    saved, threads = {}, []
    for fd, stream in ((1, sys.stdout), (2, sys.stderr)):
        saved[fd] = os.dup(fd)
        enc = getattr(stream, "encoding", None) or "utf-8"
        # On a Windows console this opens a console writer, so Unicode shows correctly.
        console = open(saved[fd], "w", encoding=enc, errors="replace", newline="", closefd=False)
        r, w = os.pipe()
        os.dup2(w, fd)
        os.close(w)
        t = threading.Thread(target=_pump, args=(r, console, fd, sink), daemon=True,
                             name=f"termlog-{fd}")
        t.start()
        threads.append(t)
    sys.stdout = open(1, "w", encoding="utf-8", errors="backslashreplace", buffering=1, closefd=False)
    sys.stderr = open(2, "w", encoding="utf-8", errors="backslashreplace", buffering=1, closefd=False)
    sys.stderr.reconfigure(write_through=True)

    # Children: write UTF-8, unbuffered, and do not open their own log.
    os.environ[ENV_ACTIVE] = str(path)
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if os.name == "nt":
        _patch_popen_windows()

    _state = {"path": path, "sink": sink, "saved": saved, "threads": threads,
              "orig": orig_streams, "t0": time.time(), "start": now, "cmd": cmd,
              "status": None, "root": root}
    _hook_exit_status()
    atexit.register(_finish)
    print(f"[log] {rel}", file=sys.stderr)
    return path


def _patch_popen_windows():
    """On Windows a child started with stdout=None does not inherit our pipe
    (Python passes no handles), so its output would skip the log. Hand it
    fds 1 and 2 explicitly; anything the caller set itself is left alone."""
    orig = subprocess.Popen.__init__

    def __init__(self, args, *a, **kw):
        if len(a) < 4 and kw.get("stdout") is None:
            kw["stdout"] = 1
        if len(a) < 5 and kw.get("stderr") is None:
            kw["stderr"] = 2
        orig(self, args, *a, **kw)

    subprocess.Popen.__init__ = __init__


def _hook_exit_status():
    st = _state
    prev_hook, prev_exit = sys.excepthook, sys.exit

    def excepthook(t, v, tb):
        st["status"] = "interrupted (Ctrl+C)" if issubclass(t, KeyboardInterrupt) \
            else f"failed: {t.__name__}: {v}".replace("\n", " ")[:300]
        prev_hook(t, v, tb)

    def exit_(code=None):
        st["status"] = code
        prev_exit(code)

    sys.excepthook, sys.exit = excepthook, exit_


def _finish():
    st = _state
    if st is None or st.get("done"):
        return
    st["done"] = True
    for s in (sys.stdout, sys.stderr):
        try:
            s.flush()
        except Exception:
            pass
    for fd, dup in st["saved"].items():   # give the terminal back; closes our pipe ends
        os.dup2(dup, fd)
        os.close(dup)
    sys.stdout, sys.stderr = st["orig"]
    for t in st["threads"]:
        t.join(timeout=5)                 # a detached grandchild may still hold the pipe

    status = st["status"]
    if status is None or status == 0:
        status = "ok (exit 0)"
    elif isinstance(status, int):
        status = f"failed (exit {status})"
    elif not isinstance(status, str):
        status = f"failed (exit 1: {status})"
    end = _dt.datetime.now().astimezone()
    secs = time.time() - st["t0"]
    h, m = divmod(int(secs) // 60, 60)
    dur = f"{h}h{m:02d}m{int(secs) % 60:02d}s"
    st["sink"].close("-" * 78 + f"\n# end     : {end:%Y-%m-%d %H:%M:%S %z}  ({dur})\n"
                     f"# status  : {status}\n")
    try:
        idx = st["root"] / "index.tsv"
        new = not idx.exists()
        with open(idx, "a", encoding="utf-8", newline="\n") as f:
            if new:
                f.write("start\tend\tduration\tstatus\tlog\tcommand\n")
            f.write(f"{st['start']:%Y-%m-%d %H:%M:%S}\t{end:%Y-%m-%d %H:%M:%S}\t{dur}\t{status}\t"
                    f"{os.path.relpath(st['path'], st['root'])}\t{_fmt(st['cmd'])}\n")
    except OSError:
        pass
    try:
        print(f"[log] saved: {st['path']}", file=sys.stderr)
    except Exception:
        pass
