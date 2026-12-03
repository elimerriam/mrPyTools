"""tools/prf_elliptical_recovery.py (the simulation of what 'gaussian-elliptical' recovers) runs:
a few synthetic voxels on its 8-direction bars, one worker (the fits in this process), the quick
prefit -- noise-free circles come back circular with levenberg-marquardt (every parameter
recovered: the same requirement as test_prf_elliptical.py's test_recovery_noise_free, here
within loose bounds: this is a smoke test of the tool, not of the optimizer), a noisy voxel's
truth has the r2 the noise level implies, the JSON keeps every voxel, and --merge joins two
pieces of one design into the same voxels as one run would give. Writes only into tmp_path.

The detectability's statistics without fits: detection_cut's false-positive bound checked
exactly by its exchangeability argument (and the circles' own 95th percentile, the cut used
before, shown to break it), cut_fpr_upper against its closed form, and the table on records
made here."""

import importlib.util
import json
import math
import os

import numpy as np

TOOL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools",
                    "prf_elliptical_recovery.py")


def _tool():
    spec = importlib.util.spec_from_file_location("prf_elliptical_recovery", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(tool, out, *extra):
    argv = ["--sizes", "1.5", "--ratios", "1", "--noise", "0,1", "--algorithms",
            "levenberg-marquardt", "--workers", "1", "--quick-prefit", "--out", str(out)]
    assert tool.main(argv + list(extra)) == 0
    with open(out) as f:
        return json.load(f)


def test_noise_free_circles_come_back_circular(tmp_path, capsys):
    tool = _tool()
    a = _run(tool, tmp_path / "a.json", "--n", "2")
    b = _run(tool, tmp_path / "b.json", "--n", "1", "--start", "2")
    printed = capsys.readouterr().out
    assert "Circular truth (sigmaRatio 1)" in printed and "Saved" in printed
    for doc, n in ((a, 4), (b, 2)):
        assert doc["tool"] == "prf_elliptical_recovery" and len(doc["voxels"]) == n
        assert doc["stimuli"]["bars8"]["frames"] == 143
    vox = a["voxels"] + b["voxels"]
    assert sorted({v["k"] for v in vox}) == [0, 1, 2]
    for v in vox:
        truth, fit = np.array(v["truth"]), v["fit"]
        assert fit is not None and v["algorithm"] == "levenberg-marquardt"
        assert truth[3] == 1.0 and truth[2] == 1.5                  # (a circle of SD 1.5 deg)
        assert 2 <= v["ecc"] <= 8 and abs(np.hypot(truth[0], truth[1]) - v["ecc"]) < 1e-12
        if v["noise"] == 0:
            assert abs(fit[3] - 1) < 1e-3, fit                       # sigmaRatio near 1
            assert np.allclose(fit[:3], truth[:3], atol=1e-3), (fit, truth)
            assert v["r2"] > 1 - 1e-6 and v["r2True"] == 1.0
        else:
            # noise SD = signal SD in the series pRFFit fits: the truth's r2 about 1/2
            assert 0.3 < v["r2True"] < 0.7 and np.isfinite(fit).all()
    s = [x for x in a["summary"] if x["noise"] == 0][0]
    assert s["n"] == 2 and abs(s["ratioMedian"] - 1) < 1e-3 and s["above1.25"]["k"] == 0
    assert a["detectability"] == []                 # (circles only: nothing to detect)
    # the pieces merged: the voxels of one run with --n 3
    assert tool.main(["--merge", str(tmp_path / "a.json"), str(tmp_path / "b.json"), "--out",
                      str(tmp_path / "m.json")]) == 0
    with open(tmp_path / "m.json") as f:
        m = json.load(f)
    assert len(m["voxels"]) == 6 and len(m["merged"]) == 2
    s = [x for x in m["summary"] if x["noise"] == 0][0]
    assert s["n"] == 3 and abs(s["ratioMedian"] - 1) < 1e-3


# ----------------------------------------------------------------------------------------------
# the detectability's statistics (no fits)
# ----------------------------------------------------------------------------------------------
def _samples(rng, kind, n):
    """n values of sigmaRatio-like distributions: continuous heavy-tailed; a point mass at 1
    (noise-free circles) with needles' Pareto tail; few distinct values (ties); all equal."""
    if kind == "lognormal":
        return rng.lognormal(0.0, 1.5, n)
    if kind == "ones and needles":
        return np.where(rng.random(n) < 0.4, 1.0, 1.0 + rng.pareto(0.7, n))
    if kind == "ties":
        return rng.integers(0, 4, n).astype(float)
    return np.full(n, 1.5)


def test_the_detection_cut_bounds_the_false_positive_rate():
    """detection_cut's guarantee checked exactly, by its own argument: for m + 1 values, let each
    in turn be the 'new' circle and cut the other m -- at most r of the m + 1 exceed their cut,
    whatever the values (ties, heavy tails, point masses), exactly r without ties. For
    exchangeable circles each of the m + 1 places is equally likely to be the new one's, so its
    chance to exceed is <= r / (m + 1) <= 5 %, and r is the largest count that keeps it so. The
    circles' own 95th percentile, the cut of the first detectability numbers, does not: a new
    circle exceeds it with probability between 1/21 and 2/21 at m = 20 and between 3/51 and 4/51
    at m = 50, depending on the distribution (8.7 % and 6.5 % for these lognormal values)."""
    tool = _tool()
    assert tool.DETECT_PERCENT == 5
    for m in range(0, 19):
        assert tool.detection_cut(np.arange(m)) is None, m          # (1/(m+1) > 5 %)
    rng = np.random.default_rng(20261203)
    for m in (19, 20, 29, 38, 39, 49, 50, 58, 59, 99, 100):
        cut, k, r = tool.detection_cut(np.arange(m, dtype=float))
        assert cut == k - 1 and k == m + 1 - r                      # (the k-th smallest)
        assert r / (m + 1) <= 0.05 < (r + 1) / (m + 1), (m, r)
        assert r == {19: 1, 20: 1, 29: 1, 38: 1, 39: 2, 49: 2, 50: 2, 58: 2, 59: 3, 99: 5,
                     100: 5}[m]
        for kind in ("lognormal", "ones and needles", "ties", "equal"):
            for _ in range(20 if m < 60 else 4):
                v = _samples(rng, kind, m + 1)
                exceed = sum(v[i] > tool.detection_cut(np.delete(v, i))[0] for i in range(m + 1))
                assert exceed <= r, (m, kind, exceed, r)
                if kind == "lognormal":
                    assert exceed == r                              # (no ties: equality)
    # the cut used before: a new circle exceeds the circles' 95th percentile more often than 5 %
    for m, low, high in ((20, 0.075, 2 / 21), (50, 0.058, 4 / 51)):
        rates = []
        for _ in range(400):
            v = rng.lognormal(0.0, 1.5, m + 1)
            rates.append(np.mean([v[i] > np.percentile(np.delete(v, i), 95)
                                  for i in range(m + 1)]))
        assert low < np.mean(rates) <= high, (m, np.mean(rates))


def test_the_cut_fpr_upper_bound():
    """cut_fpr_upper: P(Binomial(m, u) <= m - k) = 5 % solved for u -- for the largest of m
    circles (k = m) 1 - 0.05^(1/m): 14.6 % for m = 19, 9.8 % for 29; for the second largest of
    49 the root of (1-u)^49 + 49 u (1-u)^48 = 0.05; and by simulation: the false-positive rate
    1 - F(cut) of cuts from m uniform circles exceeds it 5 % of the time."""
    tool = _tool()
    for m in (19, 29, 38):
        assert abs(tool.cut_fpr_upper(m, m) - (1 - 0.05 ** (1 / m))) < 1e-12
    u = tool.cut_fpr_upper(49, 48)
    assert abs((1 - u) ** 49 + 49 * u * (1 - u) ** 48 - 0.05) < 1e-12 and 0.09 < u < 0.095
    assert math.isnan(tool.cut_fpr_upper(19, None)) and math.isnan(tool.cut_fpr_upper(5, 7))
    rng = np.random.default_rng(1)
    for m in (19, 49):
        cut, k, _ = tool.detection_cut(np.arange(m))
        rate = 1 - np.sort(rng.random((20000, m)), axis=1)[:, k - 1]    # (F uniform)
        assert abs(np.mean(rate > tool.cut_fpr_upper(m, k)) - 0.05) < 0.006


def _record(k, ratio, R, minor=1.0, noise=1.0, fit=True):
    return {"stimulus": "bars8", "algorithm": "levenberg-marquardt", "size": 1.0, "ratio": ratio,
            "noise": noise, "ar": 0.0, "k": k, "ecc": 4.0, "truth": [0, 0, 1, ratio, 0],
            "fit": [0.1, -0.2, minor, R, 0.3] if fit else None, "r2": 0.5, "r2True": 0.5}


def test_the_detectability_table(capsys):
    """detectability on records made here (25 voxels; the circles' cut: the largest of the 24
    other voxels' circles): each ellipse against the circles of the other voxels, a needle
    among the circles making the cut a needle for every voxel but its own, a failed circle fit
    left out, a failed ellipse fit not called, too few circles: no cut."""
    tool = _tool()
    stimuli = {"bars8": {"pixel": 0.15}}
    circles = [_record(k, 1.0, 1 + 0.01 * k) for k in range(25)]          # 1.00 .. 1.24
    ellipses = [_record(k, 2.0, 1 + 0.02 * k) for k in range(25)]         # 1.00 .. 1.48
    d = tool.detectability(circles + ellipses, stimuli)
    assert len(d) == 1
    d = d[0]
    # ellipse k (k < 24) against 1.24 (circle 24 among the others): called for k >= 13; ellipse
    # 24 against 1.23 (its own circle left out): called
    assert d["called"][2.0]["k"] == 12 and d["called"][2.0]["n"] == 25
    assert d["cut"] == 1.24 and not d["cutNeedle"] and d["fprBound"] == 1 / 25
    assert abs(d["fprUpper95"] - (1 - 0.05 ** (1 / 24))) < 1e-12 and d["circlesPerCut"] == [24]
    lo, hi = d["called"][2.0]["ci"]
    assert lo < 12 / 25 < hi
    # circle 24 a needle (minor SD below the pixel, sigmaRatio 80): every other voxel's cut is 80
    needle = circles[:24] + [_record(24, 1.0, 80.0, minor=0.01)]
    d = tool.detectability(needle + ellipses, stimuli)[0]
    assert d["called"][2.0]["k"] == 1 and d["cut"] == 80.0 and d["cutNeedle"]
    # a failed circle fit is left out (23 other circles: still a cut), a failed ellipse not called
    broken = [c if c["k"] != 5 else _record(5, 1.0, 1.05, fit=False) for c in circles]
    ell = [e if e["k"] != 20 else _record(20, 2.0, 1.4, fit=False) for e in ellipses]
    d = tool.detectability(broken + ell, stimuli)[0]
    assert d["nCircles"] == 25 and d["nCirclesFitted"] == 24
    assert d["called"][2.0]["k"] == 11 and d["called"][2.0]["n"] == 25
    assert sorted(d["circlesPerCut"]) == [23, 24]
    # 19 voxels: 18 other circles per ellipse -- no 5 % cut
    d = tool.detectability(circles[:19] + ellipses[:19], stimuli)[0]
    assert d["cut"] is None and d["called"][2.0]["n"] == 0
    # noise levels and algorithms are conditions of their own; circles alone: no row
    other = [dict(r, noise=0.5) for r in circles]
    assert len(tool.detectability(circles + ellipses + other, stimuli)) == 1
    tool.print_detectability(tool.detectability(circles + ellipses, stimuli))
    printed = capsys.readouterr().out
    assert "probability <= 5 %" in printed and "R 2: % called (95% CI)" in printed
    row = [line for line in printed.splitlines() if line.startswith("bars8")][0]
    assert "LM" in row and " 1.24 " in row and "4.0%" in row and "12%" in row
    assert " 48 (" in row
