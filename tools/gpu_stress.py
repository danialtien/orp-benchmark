"""Standalone GPU load test, independent of the ORP code.

Purpose: tell a hardware/power problem apart from a code problem. Apply the power
limit first (tools/set_gpu_limit.ps1 -Install), then run this for a short time.
If the machine still powers off, the cause is the PSU, cabling or the card.

  python tools/gpu_stress.py                 # 90 s, steps up the load
  python tools/gpu_stress.py --seconds 180
"""
import argparse
import subprocess
import time

import torch


def smi():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=power.draw,power.limit,temperature.gpu,clocks.gr",
             "--format=csv,noheader,nounits"], text=True).strip()
        p, lim, t, clk = [x.strip() for x in out.split(",")]
        return f"{float(p):6.1f} W / {float(lim):.0f} W  {t} C  {clk} MHz"
    except Exception as e:  # nvidia-smi missing or busy
        return f"(nvidia-smi: {e})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=90)
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    dev = f"cuda:{a.gpu}"
    print(torch.cuda.get_device_name(a.gpu), "| baseline:", smi())

    # step the load up so a trip shows at a known level: 25% / 50% / 75% / 100% of the time
    sizes = [2048, 4096, 6144, 8192]
    n_steps = len(sizes)
    t0 = time.time()
    last = t0
    for i, n in enumerate(sizes):
        x = torch.randn(n, n, device=dev, dtype=torch.half)
        end = t0 + a.seconds * (i + 1) / n_steps
        print(f"[step {i + 1}/{n_steps}] matmul {n}x{n} fp16", flush=True)
        while time.time() < end:
            for _ in range(20):
                x @ x
            torch.cuda.synchronize()
            if time.time() - last >= 5:
                last = time.time()
                print(f"  t={last - t0:5.0f}s  {smi()}", flush=True)
        del x
        torch.cuda.empty_cache()
    print(f"OK: {a.seconds}s finished without a shutdown")


if __name__ == "__main__":
    import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1]))  # terminal log -> logs/, see orp2/termlog.py
    from orp2.termlog import start_logging; start_logging()
    main()
