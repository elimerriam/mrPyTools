#!/usr/bin/env python3
"""Speed of the pRF (v2) fits on this computer: worker processes, the objective, BLAS threads.

    python tools/prf_bench.py                       1 worker and every core, the lean objective
                                                    against the existing one, with a full-field
                                                    stimulus and with a disc aperture
    python tools/prf_bench.py --workers 1,4,8,12,16,20 --objective lean --aperture full
    python tools/prf_bench.py --blas both --objective existing      (the BLAS check of
                                                    2026-12-03: BLAS pinned against its default)
    python tools/prf_bench.py --rftype divNorm --algorithm levenberg-marquardt --voxels-per-worker 4

Synthetic data only (nothing is read from or written to a session): a stimulus of bars sweeping
in four directions on 143 x 192 pixels with 108 frames (the size of the 7T bar runs) -- over the
whole field, or within a disc of radius 10 deg (59 % of the pixels: what an aperture leaves for
the lean objective's zero-pixel pruning) --, voxels made from random Gaussian pRFs (one third
with a good signal, one third weak, one third pure noise), fitted by the driver's own worker
pool (analysis/prf/driver.py FitPool) in a fresh child process per configuration, so that each
starts its BLAS library with the environment it is meant to test (OPENBLAS_NUM_THREADS,
OMP_NUM_THREADS, MKL_NUM_THREADS, VECLIB_MAXIMUM_THREADS -- macOS' Accelerate --,
NUMEXPR_NUM_THREADS set to 1, or removed). The objective: 'lean' (fit.LEAN_OBJECTIVE, the
default since 2026-12-03) or 'existing' (the objective validated against MATLAB; the reported
values are computed by it either way).

Prints the time per voxel (wall clock, after the processes have started) of each
configuration, and saves everything -- the computer, numpy's BLAS, the timings, the fitted
parameters of every voxel -- as JSON in validation/out/ (git-ignored), where the next working
session reads it. The fitted parameters show what a configuration changes: the worker count
and the BLAS threads nothing; the lean objective the optimizer's path at rounding level (most
nelder-mead ends identical with the full field; with the aperture the pruned float32 sums
round differently, so the ends differ within the optimizer's tolerance).

Run it in the venv from the repository's folder; the default takes one to three minutes.
"""

from __future__ import annotations

import argparse
import datetime
import inspect
import json
import os
import platform
import socket
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BLAS_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


# ----------------------------------------------------------------------------------------------
# the computer
# ----------------------------------------------------------------------------------------------
def _sysctl(name):
    try:
        out = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5)
    except Exception:  # noqa: BLE001  (not macOS, or no sysctl)
        return None
    s = out.stdout.strip()
    if out.returncode != 0 or not s:
        return None
    try:
        return int(s)
    except ValueError:
        return s


def machine_info() -> dict:
    """The computer: OS, CPU, core counts (macOS: performance and efficiency cores), Python,
    numpy and the BLAS numpy was built with."""
    info = {"host": socket.gethostname(), "platform": platform.platform(),
            "machine": platform.machine(), "python": sys.version.split()[0],
            "cpu_count": os.cpu_count()}
    if hasattr(os, "sched_getaffinity"):
        try:
            info["usable_cpus"] = len(os.sched_getaffinity(0))
        except OSError:
            pass
    if sys.platform == "darwin":
        info["cpu"] = _sysctl("machdep.cpu.brand_string")
        info["physical_cores"] = _sysctl("hw.physicalcpu")
        info["performance_cores"] = _sysctl("hw.perflevel0.physicalcpu")
        info["efficiency_cores"] = _sysctl("hw.perflevel1.physicalcpu")
        info["memory_gb"] = round((_sysctl("hw.memsize") or 0) / 2 ** 30, 1)
    import numpy as np
    info["numpy"] = np.__version__
    try:
        cfg = np.show_config(mode="dicts")
        blas = cfg["Build Dependencies"]["blas"]
        info["blas"] = "%s %s" % (blas.get("name", "?"), blas.get("version", ""))
    except Exception:  # noqa: BLE001  (older numpy)
        info["blas"] = "unknown"
    info["blas_env"] = {k: os.environ[k] for k in BLAS_VARS if k in os.environ}
    return info


# ----------------------------------------------------------------------------------------------
# the synthetic problem (the child process)
# ----------------------------------------------------------------------------------------------
FIT_PARAMS = dict(rfType="gaussian", betaEachScan=0, algorithm="nelder-mead",
                  defaultConstraints=1, prefitOnly=0, quickPrefit=0, verbose=0,
                  yFlipStimulus=0, xFlipStimulus=0, timeShiftStimulus=0, timelag=1.0,
                  tau=0.6, exponent=6.0, diffOfGamma=0, amplitudeRatio=0.3, timelag2=2.0,
                  tau2=1.2, exponent2=6.0, saveStimImage=0, recomputeStimImage=0,
                  applyFiltering=1, stimImageDiffTolerance=5, dispFit=0.0)
TR = 1.5
DISC_RADIUS = 10.0


def _stimulus(nx=143, ny=192, n_frames=108, aperture="full"):
    import numpy as np
    from mrpytools.io.matfile import MatStruct
    xs = np.linspace(-10, 10, nx)
    ys = np.linspace(-13.4, 13.4, ny)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    frames = []
    for c in np.linspace(9, -9, 20):
        frames.append(np.abs(X - c) <= 1.25)
    for c in np.linspace(-12, 12, 20):
        frames.append(np.abs(Y - c) <= 1.5)
    for c in np.linspace(-9, 9, 20):
        frames.append(np.abs(X - c) <= 1.25)
    for c in np.linspace(12, -12, 20):
        frames.append(np.abs(Y - c) <= 1.5)
    frames += [np.zeros_like(X, bool)] * 8
    base = np.stack(frames, 2).astype(np.float32)
    if aperture == "disc":
        base *= ((X ** 2 + Y ** 2) <= DISC_RADIUS ** 2)[:, :, None]
    reps = -(-n_frames // base.shape[2])
    im = np.asfortranarray(np.tile(base, (1, 1, reps))[:, :, :n_frames])
    t = (np.arange(n_frames) * TR + 1 / 60).reshape(1, -1)
    return [MatStruct(x=X, y=Y, t=t, im=im)]


def _concat_info(n_frames):
    import numpy as np
    from mrpytools.io.matfile import MatStruct
    filters = np.empty((1, 1), dtype=object)
    filters[0, 0] = np.ones((1, n_frames))
    return MatStruct(n=1.0, runTransition=np.array([[1.0, float(n_frames)]]),
                     filterType="Detrend and highpass", hipassfilter=filters,
                     junkFrames=np.zeros((1, 1)), totalJunkedFrames=np.zeros((1, 1)),
                     whichScan=np.ones((1, n_frames)),
                     whichVolume=np.arange(1, n_frames + 1.0)[None])


def _voxels(stim, n, seed):
    """n synthetic time series (rows): random Gaussian pRFs times the stimulus, convolved with
    a gamma HRF, scaled to a standard deviation of 2; a third with noise of SD 1 (good), a third
    with noise of SD 6 (weak), a third noise alone."""
    import math

    import numpy as np
    rng = np.random.default_rng(seed)
    st = stim[0]
    X, Y = np.asarray(st.x), np.asarray(st.y)
    im = np.asarray(st.im, dtype=float)
    S = im.reshape(-1, im.shape[2], order="F")
    t = np.arange(17) * TR
    h = np.where(t > 1.0, ((t - 1.0) / 0.6) ** 5 * np.exp(-(t - 1.0) / 0.6), 0.0) \
        / (0.6 * math.factorial(5))
    out = np.empty((n, im.shape[2]))
    for k in range(n):
        x0, y0, s = rng.uniform(-6, 6), rng.uniform(-8, 8), rng.uniform(0.8, 4.0)
        rf = np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / (2 * s * s)).ravel(order="F")
        m = np.convolve(rf @ S, h)[:im.shape[2]]
        m = (m - m.mean()) / (m.std() + 1e-12) * 2.0
        kind = k % 3
        if kind == 0:
            out[k] = m + rng.normal(0, 1.0, m.size)
        elif kind == 1:
            out[k] = m + rng.normal(0, 6.0, m.size)
        else:
            out[k] = rng.normal(0, 2.0, m.size)
    return out


def child(cfg) -> dict:
    import numpy as np

    from mrpytools.analysis.prf import driver as D
    from mrpytools.analysis.prf import fit as F
    from mrpytools.analysis.prf import models as M

    def quiet(_msg):
        pass

    fit_params = dict(FIT_PARAMS, rfType=cfg["rftype"], algorithm=cfg["algorithm"])
    n_frames = int(cfg["frames"])
    stim = _stimulus(n_frames=n_frames, aperture=cfg["aperture"])
    ci = _concat_info(n_frames)
    double = bool(F.fit_in_double(fit_params))
    t0 = time.perf_counter()
    op = M.prepare_stim(stim, double=double)
    first = F.pRFFit(None, 1, None, None, None, stim=op, concatInfo=ci, fitTypeParams=fit_params,
                     returnPrefit=True, framePeriod=TR, junkFrames=0.0, disp=quiet, warn=quiet)
    t_prefit = time.perf_counter() - t0
    workers = int(cfg["workers"])
    n = int(cfg["voxels"])
    warm = _voxels(stim, workers, seed=1)
    ts = _voxels(stim, n, seed=2)
    static = {"scan": 1, "groupName": "bench", "stim": op, "concatInfo": first.concatInfo,
              "prefit": first.prefit, "fitTypeParams": fit_params, "n": n,
              "framePeriod": TR, "junkFrames": 0.0, "paramsInfo": first.paramsInfo,
              "matlab": False, "model": None, "literalPower": False, "double": double,
              "lean": cfg["objective"] == "lean"}
    chunk = int(cfg.get("chunk") or D.CHUNK_VOXELS)
    coords = np.arange(n) + 1.0

    def tasks(series, size):
        return [(np.arange(c, min(c + size, len(series))), coords[c:c + size],
                 coords[c:c + size], coords[c:c + size], series[c:c + size])
                for c in range(0, len(series), size)]

    # (a FitPool that pins its workers' BLAS threads itself is told which configuration this
    # is: 1 thread, or 0 = leave the environment -- this child's -- as it is)
    kw = {}
    if "blas_threads" in inspect.signature(D.FitPool).parameters:
        kw["blas_threads"] = 1 if cfg["blas"] == "pinned" else 0
    t0 = time.perf_counter()
    pool = D.FitPool(static, workers, None, **kw)
    try:
        pool.run(tasks(warm, 1), cancelled=lambda: False)       # start every process
        t1 = time.perf_counter()
        results = pool.run(tasks(ts, chunk), cancelled=lambda: False)
        t2 = time.perf_counter()
    finally:
        pool.close()
    params, r2 = [], []
    for res, _msgs in results:
        for one in res:
            if one is None:
                params.append(None)
                r2.append(None)
            else:
                params.append([float(p) for p in one[4]])
                r2.append(float(one[0]))
    return {"workers": workers, "blas": cfg["blas"], "objective": cfg["objective"],
            "aperture": cfg["aperture"], "voxels": n, "chunk": chunk,
            "prefit_s": t_prefit, "startup_s": t1 - t0, "steady_s": t2 - t1,
            "ms_per_voxel_wall": (t2 - t1) / n * 1e3,
            "ms_per_voxel_per_worker": (t2 - t1) / n * 1e3 * workers,
            "params": params, "r2": r2}


# ----------------------------------------------------------------------------------------------
# the parent
# ----------------------------------------------------------------------------------------------
def _env(blas):
    env = dict(os.environ)
    for k in BLAS_VARS:
        env.pop(k, None)
    if blas == "pinned":
        for k in BLAS_VARS:
            env[k] = "1"
    return env


def _compare(a, b):
    """(largest parameter difference, voxels whose parameters are identical, voxels compared)
    between two runs of the same voxels."""
    worst, same, n = 0.0, 0, 0
    for pa, pb in zip(a["params"], b["params"]):
        n += 1
        if pa is None or pb is None:
            if (pa is None) != (pb is None):
                worst = float("inf")
            else:
                same += 1
            continue
        d = 0.0
        for x, y in zip(pa, pb):
            if not (x != x and y != y):
                d = max(d, abs(x - y))
        same += d == 0.0
        worst = max(worst, d)
    return worst, same, n


def _choices(value, both):
    return both if value == "both" else (value,)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workers", default=None,
                    help="comma-separated worker counts (default: 1 and every core)")
    ap.add_argument("--objective", choices=("both", "lean", "existing"), default="both")
    ap.add_argument("--aperture", choices=("both", "full", "disc"), default="both")
    ap.add_argument("--blas", choices=("both", "pinned", "default"), default="pinned")
    ap.add_argument("--rftype", default="gaussian")
    ap.add_argument("--algorithm", default="nelder-mead")
    ap.add_argument("--voxels-per-worker", type=int, default=12,
                    help="voxels per worker of the largest worker count (default 12)")
    ap.add_argument("--frames", type=int, default=108)
    ap.add_argument("--chunk", type=int, default=None, help="voxels per task (driver's default)")
    ap.add_argument("--out", default=None, help="the JSON file (default validation/out/...)")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.child is not None:
        print("RESULT " + json.dumps(child(json.loads(args.child))), flush=True)
        return 0

    info = machine_info()
    cores = info.get("usable_cpus") or info["cpu_count"] or 1
    if args.workers:
        counts = sorted({max(1, int(w)) for w in args.workers.split(",") if w.strip()})
    else:
        counts = sorted({1, cores})
    # (every configuration fits the same voxels: their parameters can be compared)
    n_voxels = args.voxels_per_worker * max(counts)
    print("pRF (v2) fit speed on %s" % info["host"])
    for k in ("platform", "cpu", "cpu_count", "physical_cores", "performance_cores",
              "efficiency_cores", "memory_gb", "python", "numpy", "blas", "blas_env"):
        if info.get(k) not in (None, "", {}):
            print("  %-18s %s" % (k, info[k]))
    print("  fits: %s, %s, %i frames, the same %i synthetic voxels in every configuration\n"
          % (args.rftype, args.algorithm, args.frames, n_voxels))

    runs = []
    for aperture in _choices(args.aperture, ("full", "disc")):
        for objective in _choices(args.objective, ("existing", "lean")):
            for blas in _choices(args.blas, ("pinned", "default")):
                for w in counts:
                    cfg = {"workers": w, "blas": blas, "objective": objective,
                           "aperture": aperture, "rftype": args.rftype,
                           "algorithm": args.algorithm, "voxels": n_voxels,
                           "frames": args.frames, "chunk": args.chunk}
                    label = "%-4s %-8s BLAS %-7s workers %2i" % (aperture, objective, blas, w)
                    t0 = time.time()
                    proc = subprocess.run([sys.executable, os.path.abspath(__file__), "--child",
                                           json.dumps(cfg)], env=_env(blas),
                                          capture_output=True, text=True, cwd=REPO)
                    line = [s for s in proc.stdout.splitlines() if s.startswith("RESULT ")]
                    if proc.returncode != 0 or not line:
                        print("  %s: FAILED (exit %i)\n%s" % (
                            label, proc.returncode, (proc.stderr or proc.stdout)[-3000:]))
                        runs.append(dict(cfg, failed=True, stderr=(proc.stderr or "")[-3000:]))
                        continue
                    res = json.loads(line[-1][len("RESULT "):])
                    res["total_s"] = time.time() - t0
                    runs.append(res)
                    print("  %s: %7.1f ms/voxel (wall)  %7.1f ms/voxel per worker  (start-up "
                          "%.1f s, prefit %.1f s)" % (label, res["ms_per_voxel_wall"],
                                                     res["ms_per_voxel_per_worker"],
                                                     res["startup_s"], res["prefit_s"]),
                          flush=True)

    ok = [r for r in runs if not r.get("failed")]

    def find(**kw):
        return next((r for r in ok if all(r.get(k) == v for k, v in kw.items())), None)

    if ok:
        print("\nCompared (same voxels):")
        for r in ok:
            for other, what in (
                    (find(aperture=r["aperture"], objective="existing", blas=r["blas"],
                          workers=r["workers"]), "the existing objective"),
                    (find(aperture=r["aperture"], objective=r["objective"], blas="pinned",
                          workers=r["workers"]), "BLAS pinned"),
                    (find(aperture=r["aperture"], objective=r["objective"], blas=r["blas"],
                          workers=min(counts)), "%i worker(s)" % min(counts))):
                if other is None or other is r:
                    continue
                worst, same, n = _compare(other, r)
                print("  %-4s %-8s BLAS %-7s workers %2i against %s: %5.2fx the speed; "
                      "parameters identical in %i of %i voxels (largest difference %.3g)" % (
                          r["aperture"], r["objective"], r["blas"], r["workers"], what,
                          other["ms_per_voxel_wall"] / r["ms_per_voxel_wall"], same, n, worst))

    out = args.out or os.path.join(
        REPO, "validation", "out", "prf_bench_%s_%s.json" % (
            "".join(c if c.isalnum() else "-" for c in info["host"]).strip("-"),
            datetime.datetime.now().strftime("%Y%m%d-%H%M%S")))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump({"machine": info, "args": vars(args), "runs": runs}, f, indent=1)
    print("\nSaved %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
