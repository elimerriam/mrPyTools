"""GLMsingle's HRF library in mrPyTools against MATLAB: the reference suite 'hrflib'.

validation/hrflib_check.m -- run once in MATLAB (README.md, "GLMsingle's HRF library (pRF):
validation against MATLAB"; NOT RUN YET: until then these tests are proven only on the synthetic
references below) -- writes validation/reference_hrflib.mat with what MATLAB itself computes:
GLMsingle's own getcanonicalhrflibrary(duration, tr) for 13 durations x 9 TRs and the pairs
(5.1 s, 1.1 s) and (5.1 s, 2.2 s) (part A), the intermediate values of three pairs (A2),
interp1(x, y, xq, 'pchip') and pchip.m on 27 designed cases that take every branch of pchip's
slopes (B), and which .m and .tsv ran, with the library as MATLAB's load parsed it (C). The
suite's tests (class :class:`TestAgainstMatlab`) compare src/mrpytools/analysis/prf/hrflibrary.py
with it:

1. MATLAB's run itself: no case raised, the .m's statements run one by one give its output bit
   for bit (stagesEqual), the table is the script's, the .m that ran holds the statements the
   port transcribes;
2. the library file: the bundled .tsv's SHA-256 is the one of the .tsv MATLAB read (when MATLAB
   could compute it), its size too, and base_library() is MATLAB's ``load(tsv)'`` exactly;
3. the query times: mlab.mcolon -- and library_time where duration = TR -- are MATLAB's
   ``0:tr:(n-1)*0.1`` exactly;
4. getcanonicalhrflibrary -- and prf_library where duration = TR, the pRF kernels -- against every
   case of part A;
5. pchip against every case of part B (where MATLAB's interp1 raised, against pchip.m; where both
   raised, the port must raise ValueError);
6. the stages: the port's convolution against conv2 (within the rigorous bound below), its pchip
   on MATLAB's convolved library at MATLAB's query times against interp1, the normalisation.

Tolerances (derived; eps = 2^-52 = 2.2e-16; a failure gives each case's difference in eps):

* EXACT: the parsed library (both parse the same decimal text to the nearest double), the query
  times (the same colon algorithm: MathWorks' colonop), the shapes, the normalisation of MATLAB's
  own values (one correctly rounded division);
* the convolution: (k - 1) eps times the sum of the |terms|, element by element -- rigorous: any
  order of the k - 1 additions is within (k - 1) u sum|terms| of the exact sum (u = eps/2;
  Higham, Accuracy and Stability of Numerical Algorithms, sec. 4.2), so two orders are within
  twice that (the boxcar's ones make every product exact);
* pchip: PCHIP_EPS = 8 eps times the column's scale (its largest |y| or |value|): ~20 operations
  per value on the same inputs, every intermediate within a few times the scale (pchip's slopes
  are at most 3 times the neighbouring secants). Four arrangements of the same arithmetic --
  pchip.m's (pwch's coefficients, ppval's Horner), Moler's weighted harmonic mean with the
  Hermite basis, Horner in s/h, a knot taken from the interval on its left -- differ by at most
  2 eps of the scale on part B's cases and 1 eps on the convolved library;
* getcanonicalhrflibrary's values (normalised: at most 1): :func:`library_tolerance` (k) =
  2 (k + 3) eps -- the convolution's (k - 1) eps (relative to the peak of the convolved HRF,
  which bounds sum|terms| on these data) plus 4 eps for pchip on these smooth data, doubled
  because each row is divided by its own maximum, which carries the same errors. Measured
  between independent arrangements (the sequential sum, numpy's convolve and a pairwise sum;
  the pchip arrangements above; k*tr against the colon's grid): at most 1 eps at k = 1 and
  5.5 eps at k = 40-51, against the tolerance's 8 and 86-108 eps.

Algorithmic differences are orders of magnitude larger (measured: a boxcar one sample off 0.04 to
0.1; the library's overall maximum in place of each row's 0.7; a missing end-slope correction
0.15 of the scale in part B; a float32 library 2e-8), so the margins cost nothing.

Without the reference the suite's tests skip with the suite's reason (fail with
--require-reference). The self-tests below the class are not part of the suite: they run
everywhere and prove the checks on synthetic references made here in the script's exact format
-- its fields (read from the script's struct calls), its designed tables and part B's data
(parsed from the script) -- by a transcription of the MATLAB code written independently of
hrflibrary.py (MathWorks' colonop, MATLAB's round, conv2 as a sequential sum, pchip.m with pwch
and ppval): the checks -- and the suite's test methods themselves -- pass for that transcription,
for another arrangement of the same arithmetic (numpy's convolve, Moler's harmonic mean with the
Hermite basis: within a quarter of the library's and pchip's tolerances, and within the
convolution's rigorous bound, which is tight for a small k) and for mrPyTools' own hrflibrary
(on 2026-12-03 bit for bit the transcription's, which is not asserted); and
they fail, naming the case, on references broken in each way of :data:`BREAKERS` (a value off by
1e-12, round-half-to-even, floor's sample count, the library's overall maximum, pchip without its
3*delta clamp or with the arithmetic mean, another .tsv, a float32 library, an error or a
differing stage recorded, a .m without the conv2 statement, a convolution beyond the bound, ...).
"""

import hashlib
import math
import os
import re
import types

import numpy as np
import pytest

import _reference as R
from _reference import reference
from mrpytools import mlab
from mrpytools.io import matfile
from mrpytools.io.matfile import MatStruct, MatStructArray, as_list

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(TESTS_DIR)
SCRIPT = os.path.join(REPO, "validation", "hrflib_check.m")
#: GLMsingle's MATLAB utilities beside this repository (~/proj/GLMsingle): the self-tests' library
GLMSINGLE_UTILITIES = os.path.join(os.path.dirname(REPO), "GLMsingle", "matlab", "utilities")
EPS = float(np.finfo(float).eps)

#: pchip (part B, the stages): |port - MATLAB| <= PCHIP_EPS eps x the column's scale
PCHIP_EPS = 8
#: how many HRFs, and the library's samples (0 to 50 s at 0.1 s)
N_HRF, N_BASE = 20, 501


def library_tolerance(k) -> float:
    """getcanonicalhrflibrary's values (normalised to a row maximum of 1) for a boxcar of k
    samples: 2 (k + 3) eps (module docstring)."""
    return 2.0 * (k + 3) * EPS


#: GLMsingle's getcanonicalhrflibrary.m, the statements hrflibrary.py transcribes (compared
#: without comments and white space)
MFILE_STATEMENTS = (
    "if duration == 0\n  duration = 0.1;\nend",
    "file0 = strrep(which('getcanonicalhrflibrary'),'getcanonicalhrflibrary.m',"
    "'getcanonicalhrflibrary.tsv');",
    "hrfs = load(file0)';",
    "trold = 0.1;",
    "hrfs = conv2(hrfs,ones(1,max(1,round(duration/trold))));",
    "hrfs = interp1((0:size(hrfs,2)-1)*trold,hrfs',0:tr:(size(hrfs,2)-1)*trold,'pchip')';",
    "hrfs = hrfs ./ repmat(max(hrfs,[],2),[1 size(hrfs,2)]);",
)

#: the fields of the script's struct calls (the synthetic references write them, in this order)
LIBRARY_FIELDS = ("duration", "tr", "k", "nConv", "tq", "hrfs", "size", "stagesEqual", "err",
                  "errStack", "stagesErr")
STAGE_FIELDS = ("duration", "tr", "k", "conv", "tq", "raw", "rowMax", "out", "err", "errStack",
                "rawPchip", "errPchip")
PCHIP_FIELDS = ("name", "group", "x", "y", "xq", "out", "size", "err", "errStack", "outPchip",
                "errPchip")
GLMSINGLE_FIELDS = ("given", "utilDir", "mfile", "mfileAll", "mfileText", "tsv", "tsvBytes",
                    "tsvSha256", "tsvSha256Method", "tsvSha256Error", "err")
#: the reference's top-level fields (ref.meta: referenceMeta.m's; ref.metaError instead when it
#: failed)
REF_FIELDS = ("meta", "scriptVersion", "matlabVersion", "date", "computer", "glmsingle", "base",
              "baseErr", "pchipFile", "interp1File", "durations", "trs", "extraPairs",
              "library", "stagePairs", "stages", "pchip")
SCRIPT_VERSION = 1


# ==============================================================================================
# reading the reference
# ==============================================================================================
def _text(v) -> str:
    """A char value as str ('' for MATLAB's '' and [])."""
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    a = np.asarray(v)
    return "" if a.size == 0 else str(v)


def _num(v) -> float:
    return float(np.ravel(np.asarray(v, dtype=float))[0])


def _row(v) -> np.ndarray:
    return np.zeros(0) if v is None else np.ravel(np.asarray(v, dtype=float))


def _pair(c) -> tuple:
    return _num(c.duration), _num(c.tr)


def _label(c) -> str:
    d, tr = _pair(c)
    return f"duration {d:g} s, TR {tr:g} s"


def _report(what, problems, limit=40) -> str:
    more = f"\n... and {len(problems) - limit} more" if len(problems) > limit else ""
    return f"{what}: {len(problems)} problem(s):\n" + "\n".join(problems[:limit]) + more


def port_pchip(port, x, y, xq) -> np.ndarray:
    """The port's pchip in MATLAB's interp1 orientation: ``y`` (n,) one series -> (q,); (n, m)
    its columns -> (q, m) (hrflibrary.pchip interpolates each ROW of its y)."""
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        return np.ravel(port.pchip(x, y, xq))
    return np.asarray(port.pchip(x, y.T, xq), dtype=float).T


class Worst:
    """The largest difference a check found, as a fraction of its tolerance (and in eps of its
    scale), for the JUnit XML (record_testsuite_property) and the self-tests' margins."""

    def __init__(self):
        self.ratio, self.eps, self.where = 0.0, 0.0, ""

    def update(self, ratio, eps, where):
        if ratio > self.ratio or not self.where:
            self.ratio, self.eps, self.where = ratio, eps, where

    def __str__(self):
        if not self.where:
            return "nothing compared"
        return f"{self.ratio:.3g} of the tolerance ({self.eps:.2f} eps of the scale; {self.where})"


def compare(label, got, want, tol, problems, worst, scale=1.0, describe=None):
    """``got`` against MATLAB's ``want``: the same shape, NaN where MATLAB has NaN, the same
    infinities, ``|got - want| <= tol`` (absolute: a scalar or an array that broadcasts; 0
    demands equality); at most one problem per call, naming the largest difference."""
    got = np.asarray(got, dtype=float)
    want = np.asarray(want, dtype=float)
    describe = describe or (lambda idx: "index " + str(tuple(int(i) + 1 for i in idx)))
    if got.shape != want.shape:
        problems.append(f"{label}: shape {got.shape}, MATLAB's {want.shape}")
        return
    if got.size == 0:
        return
    nan_g, nan_w = np.isnan(got), np.isnan(want)
    inf_bad = (np.isinf(got) | np.isinf(want)) & (got != want)
    odd = (nan_g != nan_w) | inf_bad
    if odd.any():
        idx = np.unravel_index(int(np.flatnonzero(odd.ravel())[0]), want.shape)
        problems.append(f"{label}: at {describe(idx)} the port has {float(got[idx])!r}, MATLAB "
                        f"{float(want[idx])!r}")
        return
    finite = np.isfinite(want)
    tol = np.broadcast_to(np.asarray(tol, dtype=float), want.shape)
    scale = np.broadcast_to(np.asarray(scale, dtype=float), want.shape)
    d = np.where(finite, np.abs(np.where(finite, got, 0.0) - np.where(finite, want, 0.0)), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(d == 0, 0.0, d / tol)
        in_eps = np.where(d == 0, 0.0, d / (EPS * scale))
    i = int(np.argmax(ratio))
    idx = np.unravel_index(i, want.shape)
    worst.update(float(ratio.flat[i]), float(in_eps.flat[i]), f"{label}, {describe(idx)}")
    if ratio.flat[i] > 1:
        n_bad = int((ratio > 1).sum())
        problems.append(
            f"{label}: {n_bad} value(s) beyond the tolerance; the largest |port - MATLAB| is "
            f"{d.flat[i]:.3g} = {in_eps.flat[i]:.2f} eps of the scale, at {describe(idx)}: port "
            f"{float(got.flat[i])!r}, MATLAB {float(want.flat[i])!r} (tolerance "
            f"{tol.flat[i]:.3g} = "
            f"{tol.flat[i] / (EPS * scale.flat[i]) if scale.flat[i] else 0.0:.1f} eps)")


def _hrf_describe(tq):
    return lambda idx: (f"HRF {int(idx[0]) + 1}, sample {int(idx[1]) + 1} (t = "
                        f"{tq[int(idx[1])]:.6g} s)" if len(idx) == 2 and int(idx[1]) < tq.size
                        else str(tuple(int(i) + 1 for i in idx)))


# ==============================================================================================
# the checks (each returns its problems; the suite's tests and the self-tests call them)
# ==============================================================================================
def matlab_problems(ref) -> list:
    """What MATLAB's run says about itself: a library or stage case that raised, the .m's
    statements run one by one not giving its output bit for bit, the tables not the script's
    (a reference made by another version of hrflib_check.m), sizes that do not fit, the
    provenance or the library not recorded, a .m without the statements the port transcribes."""
    out = []
    if _num(ref.get("scriptVersion", 0)) != SCRIPT_VERSION:
        out.append(f"ref.scriptVersion is {ref.get('scriptVersion')!r}, the script's is "
                   f"{SCRIPT_VERSION}: run hrflib_check again")
    if _text(ref.get("metaError")):
        out.append(f"referenceMeta failed in MATLAB: {_text(ref.metaError)}")
    g = ref.get("glmsingle")
    if not isinstance(g, MatStruct):
        out.append("the reference has no ref.glmsingle (part C)")
    else:
        if _text(g.get("err")):
            out.append(f"recording the provenance failed in MATLAB: {_text(g.err)}")
        text = re.sub(r"\s+", "", re.sub(r"%[^\n]*", "", _text(g.get("mfileText"))))
        for st in MFILE_STATEMENTS:
            if re.sub(r"\s+", "", st) not in text:
                out.append(f"the getcanonicalhrflibrary.m that ran ({_text(g.get('mfile'))}) "
                           f"lacks the statement {st!r}, which hrflibrary.py transcribes")
    if _text(ref.get("baseErr")):
        out.append(f"MATLAB's load of the library failed: {_text(ref.baseErr)}")
    if np.shape(ref.get("base")) != (N_HRF, N_BASE):
        out.append(f"ref.base is {np.shape(ref.get('base'))}, not MATLAB's load(tsv)' (20 x 501)")
    # the tables: the script's (parsed from hrflib_check.m)
    tables = script_tables()
    for key in ("durations", "trs", "extraPairs", "stagePairs"):
        mine = np.asarray(tables[key], dtype=float)
        theirs = np.asarray(ref.get(key) if ref.get(key) is not None else [], dtype=float)
        if theirs.size != mine.size or not np.array_equal(theirs.reshape(mine.shape), mine):
            out.append(f"ref.{key} is not hrflib_check.m's {key} (a reference made by another "
                       "version of the script: run it again)")
    cases = as_list(ref.get("library"))
    expected = [(d, t) for d in _row(ref.get("durations")) for t in _row(ref.get("trs"))]
    expected += [tuple(p) for p in np.asarray(ref.get("extraPairs"), dtype=float).reshape(-1, 2)]
    if [_pair(c) for c in cases] != expected:
        out.append(f"ref.library holds {len(cases)} cases, not the {len(expected)} pairs of "
                   "durations x trs and extraPairs in order")
    for c in cases:
        label = _label(c)
        if _text(c.err):
            out.append(f"{label}: MATLAB's getcanonicalhrflibrary raised {_text(c.err)!r} "
                       f"({_text(c.errStack).strip()})")
            continue
        if _text(c.get("stagesErr")):
            out.append(f"{label}: the .m's statements run one by one raised in MATLAB: "
                       f"{_text(c.stagesErr)}")
        elif c.get("stagesEqual") is not True:
            out.append(f"{label}: the .m's statements run one by one do not give "
                       "getcanonicalhrflibrary's output bit for bit in MATLAB: the function on "
                       "MATLAB's path is not the .m that hrflibrary.py transcribes")
        shape = np.shape(c.hrfs)
        size = tuple(int(s) for s in _row(c.get("size")))   # (c.size is MatStruct's own size)
        if shape != size or len(shape) != 2 or shape[0] != N_HRF or shape[1] != _row(c.tq).size:
            out.append(f"{label}: sizes that do not fit: hrfs {shape}, size {size}, "
                       f"{_row(c.tq).size} query times")
    by_pair = {_pair(c): c for c in cases}
    for s in as_list(ref.get("stages")):
        label = "stages of " + _label(s)
        if _text(s.err):
            out.append(f"{label}: MATLAB raised {_text(s.err)!r} ({_text(s.errStack).strip()})")
            continue
        c = by_pair.get(_pair(s))
        if c is None or c.hrfs is None:
            out.append(f"{label}: no library case of that pair to compare with")
        elif (not np.array_equal(np.asarray(s.out), np.asarray(c.hrfs))
              or _num(s.k) != _num(c.k)):
            out.append(f"{label}: the stages' output (or k) is not the library case's bit for bit")
    return out


def identity_problems(ref, port) -> list:
    """The library file: the SHA-256 MATLAB computed of the .tsv it read against the port's
    TSV_SHA256, the bundled file's own SHA-256 and size, and base_library() against MATLAB's
    load(tsv)' -- exactly."""
    out = []
    g = ref.glmsingle
    sha = _text(g.get("tsvSha256")).lower()
    if sha and sha != port.TSV_SHA256:
        out.append(f"MATLAB's {_text(g.tsv)} has SHA-256 {sha}; the port's TSV_SHA256 is "
                   f"{port.TSV_SHA256}")
    path = port.tsv_path()
    with open(path, "rb") as f:
        raw = f.read()
    if hashlib.sha256(raw).hexdigest() != port.TSV_SHA256:
        out.append(f"the bundled {path} is not the file TSV_SHA256 names")
    if g.get("tsvBytes") is not None and int(_num(g.tsvBytes)) != len(raw):
        out.append(f"MATLAB's .tsv has {int(_num(g.tsvBytes))} bytes, the bundled one {len(raw)}")
    want = np.asarray(ref.base, dtype=float)
    got = np.asarray(port.base_library(), dtype=float)
    if got.shape != want.shape:
        out.append(f"base_library() is {got.shape}, MATLAB's load(tsv)' {want.shape}")
    elif not np.array_equal(got, want):
        bad = np.flatnonzero((got != want).ravel())
        i = np.unravel_index(int(bad[0]), want.shape)
        ulps = np.abs(got - want) / np.spacing(np.abs(want))
        out.append(f"base_library() differs from MATLAB's load(tsv)' in {bad.size} value(s), "
                   f"by up to {float(ulps.max()):.3g} ulps; the first at HRF {i[0] + 1}, sample "
                   f"{i[1] + 1}: {float(got[i])!r} against MATLAB's {float(want[i])!r} (the two "
                   "parse the "
                   "same text differently)")
    return out


def grid_problems(ref, port) -> list:
    """The query times: the port's MATLAB colon (hrflibrary's mcolon, mlab.mcolon) of
    0:tr:(nConv-1)*0.1 against MATLAB's, and library_time(tr) where duration = TR -- exactly."""
    out = []
    colon = getattr(port, "mcolon", None) or mlab.mcolon
    for c in as_list(ref.library):
        if c.get("nConv") is None:
            continue
        d, tr = _pair(c)
        want = _row(c.tq)
        got = np.ravel(np.asarray(colon(0.0, tr, (int(_num(c.nConv)) - 1) * 0.1), dtype=float))
        if got.shape != want.shape or not np.array_equal(got, want):
            out.append(f"{_label(c)}: the colon 0:{tr:g}:{(int(_num(c.nConv)) - 1) * 0.1!r} has "
                       f"{got.size} points, MATLAB's {want.size}"
                       + (f"; first difference {_first_difference(got, want)}"
                          if got.shape == want.shape else ""))
        if d == tr and hasattr(port, "library_time"):
            lt = np.ravel(np.asarray(port.library_time(tr), dtype=float))
            if lt.shape != want.shape or not np.array_equal(lt, want):
                out.append(f"{_label(c)}: library_time({tr:g}) is not MATLAB's query times "
                           f"({lt.size} points, MATLAB's {want.size})")
    return out


def _first_difference(got, want) -> str:
    i = int(np.flatnonzero(got != want)[0])
    return f"point {i + 1}: {float(got[i])!r} against MATLAB's {float(want[i])!r}"


def library_problems(ref, port, worst=None) -> list:
    """getcanonicalhrflibrary against every case of part A (and prf_library where duration = TR)
    within library_tolerance(k), k MATLAB's boxcar length."""
    out = []
    worst = worst if worst is not None else Worst()
    for c in as_list(ref.library):
        if _text(c.err) or c.hrfs is None:
            continue                                     # (matlab_problems reports it)
        d, tr = _pair(c)
        want = np.asarray(c.hrfs, dtype=float)
        k = int(_num(c.k))
        tq = _row(c.tq)
        calls = [("getcanonicalhrflibrary", lambda: port.getcanonicalhrflibrary(d, tr))]
        if d == tr and hasattr(port, "prf_library"):
            calls.append(("prf_library", lambda: port.prf_library(tr)))
        for name, call in calls:
            label = f"{name}: {_label(c)} (k = {k})"
            try:
                got = np.asarray(call(), dtype=float)
            except Exception as e:                       # noqa: BLE001
                out.append(f"{label}: the port raised {type(e).__name__}: {e}")
                continue
            compare(label, got, want, library_tolerance(k), out, worst,
                    describe=_hrf_describe(tq))
    return out


def _scale(y, want, one) -> np.ndarray:
    """A pchip case's scale per series: the largest finite |y| or |MATLAB's value|."""
    yy = np.abs(y.reshape(-1, 1) if one else y)
    ww = np.abs(want.reshape(-1, 1) if one else want)
    yy = np.where(np.isfinite(yy), yy, 0.0)
    ww = np.where(np.isfinite(ww), ww, 0.0)
    s = np.maximum(yy.max(axis=0), ww.max(axis=0) if ww.size else 0.0)
    return s[0] if one else s


def pchip_problems(ref, port, worst=None) -> list:
    """pchip against MATLAB's interp1 on every case of part B within PCHIP_EPS eps of the
    series' scale; where interp1 raised, against pchip.m; where both raised, the port must raise
    ValueError."""
    out = []
    worst = worst if worst is not None else Worst()
    for p in as_list(ref.pchip):
        name = f"{_text(p.name)} [{_text(p.group)}]"
        x = _row(p.x)
        y = np.asarray(p.y, dtype=float)
        one = y.ndim < 2 or min(y.shape) == 1
        if one:
            y = y.ravel()
        xq = _row(p.xq)
        err, err_m = _text(p.err), _text(p.errPchip)
        if err and err_m:
            try:
                port_pchip(port, x, y, xq)
            except ValueError:
                continue
            except Exception as e:                       # noqa: BLE001
                out.append(f"{name}: MATLAB's interp1 and pchip.m raised ({err!r}); the port "
                           f"raised {type(e).__name__}: {e}")
                continue
            out.append(f"{name}: MATLAB's interp1 and pchip.m raised ({err!r}); the port "
                       "returned values")
            continue
        source = "interp1" if not err else f"pchip.m (interp1 raised {err!r})"
        want = np.asarray(p.out if not err else p.outPchip, dtype=float)
        want = want.ravel() if one else want
        try:
            got = port_pchip(port, x, y, xq)
        except Exception as e:                           # noqa: BLE001
            out.append(f"{name}: the port raised {type(e).__name__}: {e}; MATLAB's {source} "
                       "gave values")
            continue
        scale = _scale(y, want, one)

        def describe(idx, xq=xq, one=one):
            return (f"xq = {float(xq[int(idx[0])])!r}"
                    + ("" if one else f", column {int(idx[1]) + 1}"))
        n_before = len(out)
        compare(f"{name}, against MATLAB's {source}", got, want, PCHIP_EPS * EPS * scale, out,
                worst, scale=scale, describe=describe)
        if len(out) > n_before and not err and p.get("outPchip") is not None:
            alt = np.asarray(p.outPchip, dtype=float)
            alt = alt.ravel() if one else alt
            if alt.shape == got.shape:
                with np.errstate(invalid="ignore"):
                    dm = np.nanmax(np.abs(got - alt) / (EPS * np.maximum(scale, 1e-300)))
                out[-1] += f" [against MATLAB's pchip.m: up to {dm:.2f} eps of the scale]"
    return out


def stage_problems(ref, port, worst=None, conv_worst=None) -> list:
    """Part A2: the port's convolution (hrflibrary's _conv2_ones; numpy's convolve when it has
    none) against conv2 within (k - 1) eps sum|terms| element by element (``conv_worst``: the
    largest as a fraction of that rigorous bound, which is tight for a small k); the port's pchip
    of MATLAB's conv2 output at MATLAB's query times against interp1's (PCHIP_EPS eps of each
    row's scale; ``worst``); the normalisation of MATLAB's values: exact."""
    out = []
    worst = worst if worst is not None else Worst()
    conv_worst = conv_worst if conv_worst is not None else Worst()
    base = np.asarray(ref.base, dtype=float)
    conv_fn = getattr(port, "_conv2_ones", None)
    for s in as_list(ref.stages):
        if _text(s.err):
            continue                                     # (matlab_problems reports it)
        label = "stages of " + _label(s)
        k = int(_num(s.k))
        conv = np.asarray(s.conv, dtype=float)
        tq = _row(s.tq)
        raw = np.asarray(s.raw, dtype=float)
        row_max = np.asarray(s.rowMax, dtype=float).reshape(-1, 1)
        terms = np.array([np.convolve(r, np.ones(k)) for r in np.abs(base)])
        try:
            mine = (conv_fn(base, k) if conv_fn is not None
                    else np.array([np.convolve(r, np.ones(k)) for r in base]))
        except Exception as e:                           # noqa: BLE001
            out.append(f"{label}: the port's convolution raised {type(e).__name__}: {e}")
        else:
            compare(f"{label}: the port's conv2(base, ones(1, {k}))", mine, conv,
                    (k - 1) * EPS * terms * (1 + 1e-6), out, conv_worst, scale=terms,
                    describe=_hrf_describe(np.arange(conv.shape[1]) * 0.1))
        knots = np.arange(conv.shape[1]) * 0.1
        try:
            got = np.asarray(port.pchip(knots, conv, tq), dtype=float)
        except Exception as e:                           # noqa: BLE001
            out.append(f"{label}: the port's pchip raised {type(e).__name__}: {e}")
        else:
            scale = np.maximum(np.abs(conv).max(axis=1), np.abs(raw).max(axis=1))[:, None]
            n_before = len(out)
            compare(f"{label}: pchip of MATLAB's conv2 output at its query times", got, raw,
                    PCHIP_EPS * EPS * scale, out, worst, scale=scale, describe=_hrf_describe(tq))
            if len(out) > n_before and s.get("rawPchip") is not None:
                alt = np.asarray(s.rawPchip, dtype=float)
                if alt.shape == got.shape:
                    out[-1] += (f" [against MATLAB's pchip.m: up to "
                                f"{float(np.max(np.abs(got - alt) / (EPS * scale))):.2f} eps]")
        if not np.array_equal(row_max.ravel(), raw.max(axis=1)):
            out.append(f"{label}: MATLAB's row maxima are not the maxima of its rows")
        elif not np.array_equal(raw / row_max, np.asarray(s.out, dtype=float)):
            out.append(f"{label}: MATLAB's output is not its interp1 output divided by the row "
                       "maxima (one division each)")
    return out


# ==============================================================================================
# the suite: MATLAB's own output
# ==============================================================================================
@pytest.fixture(scope="module")
def ref():
    return reference("hrflib")


@pytest.fixture(scope="module")
def port(ref):
    try:
        from mrpytools.analysis.prf import hrflibrary
    except ImportError as e:
        pytest.skip(f"mrpytools.analysis.prf.hrflibrary cannot be imported: {e}")
    return hrflibrary


@pytest.mark.matlab_reference("hrflib")
class TestAgainstMatlab:
    """hrflibrary.py against MATLAB's own output (the module docstring's 1-6)."""

    def test_matlab_ran_every_case(self, ref):
        problems = matlab_problems(ref)
        assert not problems, _report("MATLAB's run (validation/hrflib_check.m)", problems)

    def test_the_library_file_is_glmsingles(self, ref, port):
        problems = identity_problems(ref, port)
        assert not problems, _report("the library file", problems)

    def test_the_query_times_are_matlabs_colon(self, ref, port):
        problems = grid_problems(ref, port)
        assert not problems, _report("the query times", problems)

    def test_getcanonicalhrflibrary_is_matlabs(self, ref, port, record_testsuite_property):
        worst = Worst()
        problems = library_problems(ref, port, worst)
        record_testsuite_property("hrflib_library_largest_difference", str(worst))
        assert not problems, _report(f"getcanonicalhrflibrary (largest: {worst})", problems)

    def test_pchip_is_matlabs_interp1(self, ref, port, record_testsuite_property):
        worst = Worst()
        problems = pchip_problems(ref, port, worst)
        record_testsuite_property("hrflib_pchip_largest_difference", str(worst))
        assert not problems, _report(f"pchip (largest: {worst})", problems)

    def test_the_stages(self, ref, port, record_testsuite_property):
        worst, conv_worst = Worst(), Worst()
        problems = stage_problems(ref, port, worst, conv_worst)
        record_testsuite_property("hrflib_stages_pchip_largest_difference", str(worst))
        record_testsuite_property("hrflib_stages_conv2_largest_difference", str(conv_worst))
        assert not problems, _report(f"the stages (largest: pchip {worst}; conv2 {conv_worst})",
                                     problems)


# ==============================================================================================
# a transcription of the MATLAB code, independent of hrflibrary.py (the synthetic references)
# ==============================================================================================
def matlab_round(x) -> float:
    """MATLAB's round of a finite scalar: halves away from zero (``x - trunc(x)`` is exact)."""
    t = math.trunc(x)
    return float(t + math.copysign(1.0, x)) if abs(x - t) >= 0.5 else float(t)


def round_half_even(x) -> float:
    """numpy's round (halves to even): what MATLAB's round is not."""
    return float(np.round(x))


def matlab_colon(a, d, b) -> np.ndarray:
    """MATLAB's ``a:d:b`` for finite doubles with d > 0, as MathWorks' colonop.m builds it: n
    intervals from round((b-a)/d), one less when a + n*d passes b by more than 2 eps
    max(|a|,|b|); the end point c = a + n*d snapped to b within that; the first half a + k*d,
    the second c - k*d, the middle (a+c)/2."""
    if a > b:
        return np.zeros(0)
    tol = 2.0 * EPS * max(abs(a), abs(b))
    if a == math.floor(a) and d == 1:
        n = math.floor(b) - a
    elif a == math.floor(a) and d == math.floor(d):
        q = math.floor(a / d)
        n = math.floor((b - (a - q * d)) / d) - q
    else:
        n = matlab_round((b - a) / d)
        if a + n * d - b > tol:
            n -= 1
    n = int(n)
    c = a + n * d
    if c - b > -tol:
        c = b
    v = np.empty(n + 1)
    k = np.arange(n // 2 + 1)
    v[k] = a + k * d
    v[n - k] = c - k * d
    if n % 2 == 0:
        v[n // 2] = (a + c) / 2
    return v


def _end_slope(h1, h2, del1, del2, clamp=True):
    """pchip.m's end slope: the non-centred three-point formula, 0 when its sign is not del1's,
    3*del1 when the secants change sign and it is larger (``clamp`` False: never)."""
    d = ((2 * h1 + h2) * del1 - h1 * del2) / (h1 + h2)
    if np.sign(d) != np.sign(del1):
        return 0.0
    if clamp and np.sign(del1) != np.sign(del2) and abs(d) > abs(3 * del1):
        return 3 * del1
    return d


def _slopes(h, delta, mean="harmonic", clamp=True) -> np.ndarray:
    """pchip.m's pchipslopes for one series, its statements in order (``mean`` 'arithmetic' and
    ``clamp`` False make the broken references)."""
    n = h.size + 1
    if n == 2:
        return np.full(2, delta[0])
    d = np.zeros(n)
    k = np.flatnonzero(np.sign(delta[:-1]) * np.sign(delta[1:]) > 0)
    if mean == "harmonic":
        hs = h[k] + h[k + 1]
        w1 = (h[k] + hs) / (3 * hs)
        w2 = (hs + h[k + 1]) / (3 * hs)
        dmax = np.maximum(np.abs(delta[k]), np.abs(delta[k + 1]))
        dmin = np.minimum(np.abs(delta[k]), np.abs(delta[k + 1]))
        d[k + 1] = dmin / (w1 * (delta[k] / dmax) + w2 * (delta[k + 1] / dmax))
    else:
        d[k + 1] = (delta[k] + delta[k + 1]) / 2
    d[0] = _end_slope(h[0], h[1], delta[0], delta[1], clamp)
    d[-1] = _end_slope(h[-1], h[-2], delta[-1], delta[-2], clamp)
    return d


def matlab_pchip(x, Y, xq, mean="harmonic", clamp=True) -> np.ndarray:
    """``interp1(x, Y, xq, 'pchip')`` as pchip.m computes it: the slopes, pwch's pp coefficients,
    ppval's Horner rule in histc's pieces (a point in the piece of the last knot at or below it;
    the first piece below x(1), the last from x(end-1) on). Y (n,): one series -> xq's shape;
    (n, m): its columns -> (q, m)."""
    x = np.ravel(np.asarray(x, dtype=float))
    Y = np.asarray(Y, dtype=float)
    xq = np.asarray(xq, dtype=float)
    one = Y.ndim == 1
    Y2 = Y.reshape(-1, 1) if one else Y
    h = np.diff(x)
    q = xq.ravel()
    j = np.searchsorted(x[1:-1], q, side="right")
    s = q - x[j]
    out = np.empty((q.size, Y2.shape[1]))
    for c in range(Y2.shape[1]):
        y = Y2[:, c]
        delta = np.diff(y) / h
        d = _slopes(h, delta, mean, clamp)
        dzzdx = (delta - d[:-1]) / h
        dzdxdx = (d[1:] - delta) / h
        c3 = (dzdxdx - dzzdx) / h
        c2 = 2 * dzzdx - dzdxdx
        v = c3[j]
        v = s * v + c2[j]
        v = s * v + d[:-1][j]
        v = s * v + y[:-1][j]
        out[:, c] = v
    return out[:, 0].reshape(xq.shape) if one else out


def arranged_pchip(x, Y, xq) -> np.ndarray:
    """The same interpolant in another arrangement of its arithmetic: Moler's weighted harmonic
    mean (w1 + w2)/(w1/del(k-1) + w2/del(k)) and the cubic Hermite basis in t = s/h."""
    x = np.ravel(np.asarray(x, dtype=float))
    Y = np.asarray(Y, dtype=float)
    xq = np.asarray(xq, dtype=float)
    one = Y.ndim == 1
    Y2 = Y.reshape(-1, 1) if one else Y
    h = np.diff(x)
    q = xq.ravel()
    j = np.searchsorted(x[1:-1], q, side="right")
    t = (q - x[j]) / h[j]
    h00, h10 = (1 + 2 * t) * (1 - t) ** 2, t * (1 - t) ** 2
    h01, h11 = t * t * (3 - 2 * t), t * t * (t - 1)
    out = np.empty((q.size, Y2.shape[1]))
    for c in range(Y2.shape[1]):
        y = Y2[:, c]
        delta = np.diff(y) / h
        n = x.size
        if n == 2:
            d = np.full(2, delta[0])
        else:
            d = np.zeros(n)
            k = np.flatnonzero(np.sign(delta[:-1]) * np.sign(delta[1:]) > 0) + 1
            w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
            d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
            d[0] = _end_slope(h[0], h[1], delta[0], delta[1])
            d[-1] = _end_slope(h[-1], h[-2], delta[-1], delta[-2])
        out[:, c] = h00 * y[j] + h10 * h[j] * d[j] + h01 * y[j + 1] + h11 * h[j] * d[j + 1]
    return out[:, 0].reshape(xq.shape) if one else out


def matlab_conv2_ones(a, k) -> np.ndarray:
    """``conv2(a, ones(1, k))``: the k shifted rows added one after the other."""
    n = a.shape[1]
    out = np.zeros((a.shape[0], n + k - 1))
    for q in range(k):
        out[:, q:q + n] += a
    return out


def numpy_conv2_ones(a, k) -> np.ndarray:
    """The same with numpy's convolve (another order of the additions)."""
    return np.array([np.convolve(r, np.ones(k)) for r in a])


def matlab_library(duration, tr, base, rounding=matlab_round, grid="colon", normalise="row",
                   interp=matlab_pchip, conv=matlab_conv2_ones) -> dict:
    """getcanonicalhrflibrary's statements: k, conv, tq, raw (before the normalisation), rowMax
    (20 x 1), out. ``rounding`` round_half_even, ``grid`` 'floor' (floor(b/tr) + 1 points k*tr)
    and ``normalise`` 'overall' (the library's overall maximum) make broken references."""
    if duration == 0:
        duration = 0.1
    k = int(max(1.0, rounding(duration / 0.1)))
    H = conv(base, k)
    n = H.shape[1]
    b = (n - 1) * 0.1
    tq = matlab_colon(0.0, tr, b) if grid == "colon" else np.arange(math.floor(b / tr) + 1) * tr
    raw = np.asarray(interp(np.arange(n) * 0.1, H.T, tq), dtype=float).T
    row_max = raw.max(axis=1, keepdims=True)
    out = raw / (row_max if normalise == "row" else raw.max())
    return {"k": k, "conv": H, "tq": tq, "raw": raw, "rowMax": row_max, "out": out}


def standin_port(source, interp=matlab_pchip, conv=matlab_conv2_ones):
    """A stand-in for hrflibrary built from the transcription (or another arrangement): the
    functions the checks call, in hrflibrary's conventions (pchip interpolates ROWS)."""
    base = source["base"]

    def library(d, tr):
        return matlab_library(float(d), float(tr), base, interp=interp, conv=conv)["out"]

    def pchip(x, y, xq):
        y = np.asarray(y, dtype=float)
        return interp(x, y, xq) if y.ndim == 1 else np.asarray(interp(x, y.T, xq)).T

    def library_time(dt):
        k = int(max(1.0, matlab_round(dt / 0.1)))
        return matlab_colon(0.0, float(dt), (N_BASE + k - 2) * 0.1)

    return types.SimpleNamespace(
        getcanonicalhrflibrary=library, pchip=pchip, base_library=lambda: base,
        TSV_SHA256=source["sha256"], tsv_path=lambda: source["path"],
        mcolon=lambda a, d, b: matlab_colon(float(a), float(d), float(b)).reshape(1, -1),
        _conv2_ones=conv, prf_library=lambda dt: library(dt, dt), library_time=library_time)


# ----------------------------------------------------------------------------------------------
# the script's tables and part B's data, read from hrflib_check.m
# ----------------------------------------------------------------------------------------------
def _r(*v) -> np.ndarray:
    """A MATLAB row vector (1 x n)."""
    return np.array([v], dtype=float)


#: part B's variables: their lines in hrflib_check.m (checked verbatim) and their values
SCRIPT_VARIABLES = (
    ("xLinear", "xLinear = [0 0.5 1.25 2 3.5];", lambda v: _r(0, 0.5, 1.25, 2, 3.5)),
    ("yLinear", "yLinear = 2*xLinear + 1;", lambda v: 2 * v["xLinear"] + 1),
    ("yTiny", "yTiny = 1e-9*[0 1 3 2 2.5 -1];", lambda v: 1e-9 * _r(0, 1, 3, 2, 2.5, -1)),
    ("yLarge", "yLarge = 1e6 + [0 1 3 2 2.5 -1];", lambda v: 1e6 + _r(0, 1, 3, 2, 2.5, -1)),
    ("yFour", "yFour = [[0 1 2 4 5 9]', [0 2 3 2.5 1 0]', [1 1 2 2 2 3]', [0 1 -1 1 -1 0]'];",
     lambda v: np.column_stack([[0, 1, 2, 4, 5, 9], [0, 2, 3, 2.5, 1, 0], [1, 1, 2, 2, 2, 3],
                                [0, 1, -1, 1, -1, 0]]).astype(float)),
    ("yTwo", "yTwo = [1 3; 2 -1];", lambda v: np.array([[1.0, 3.0], [2.0, -1.0]])),
    ("yThree", "yThree = [[0 2 1]', [1 1 1]', [5 -1 1]'];",
     lambda v: np.column_stack([[0, 2, 1], [1, 1, 1], [5, -1, 1]]).astype(float)),
    ("xProducts", "xProducts = (0:30)*0.1;", lambda v: (np.arange(31.0) * 0.1).reshape(1, -1)),
    ("yProducts", "yProducts = sin(2*xProducts).*exp(-xProducts);",
     lambda v: np.sin(2 * v["xProducts"]) * np.exp(-v["xProducts"])),
    ("qProducts", "qProducts = 0:0.35:3;", lambda v: matlab_colon(0.0, 0.35, 3.0).reshape(1, -1)),
    ("yFive", "yFive = [0 1 0.5 2 1.5];", lambda v: _r(0, 1, 0.5, 2, 1.5)),
    ("qEnds", "qEnds = [0 1e-12 1 2-1e-15 2 2+1e-15 3 4-1e-12 4];",
     lambda v: _r(0, 1e-12, 1, 2 - 1e-15, 2, 2 + 1e-15, 3, 4 - 1e-12, 4)),
)


def _script_text() -> str:
    with open(SCRIPT, encoding="utf-8") as f:
        return f.read()


def _numbers(text) -> np.ndarray:
    """The numbers inside a MATLAB matrix literal ('0 0.04 1'; ';' starts a row)."""
    rows = [[float(w) for w in r.split()] for r in text.split(";") if r.strip()]
    return np.array(rows, dtype=float)


def _split_fields(line) -> list:
    """A cell row's fields at its top-level commas (not inside quotes or brackets)."""
    out, cur, depth, quote, i = [], "", 0, False, 0
    while i < len(line):
        ch = line[i]
        if quote:
            cur += ch
            if ch == "'":
                if line[i + 1:i + 2] == "'":
                    cur += "'"
                    i += 1
                else:
                    quote = False
        elif ch == "'":
            quote, cur = True, cur + ch
        elif ch in "[(" or ch in "])":
            depth += 1 if ch in "[(" else -1
            cur += ch
        elif ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
        i += 1
    out.append(cur.strip())
    return out


def _value(expr, variables):
    """A field of part B's cell rows: [] (None), a:b or a:d:b, a numeric literal, a variable."""
    expr = expr.strip()
    if expr == "[]":
        return None
    m = re.fullmatch(r"(-?[\d.]+):(-?[\d.]+)(?::(-?[\d.]+))?", expr)
    if m:
        a, b, c = m.groups()
        lo, step, hi = (float(a), 1.0, float(b)) if c is None else (float(a), float(b), float(c))
        return matlab_colon(lo, step, hi).reshape(1, -1)
    if expr.startswith("[") and expr.endswith("]"):
        return _numbers(expr[1:-1])
    if re.fullmatch(r"[A-Za-z]\w*", expr):
        return variables[expr]
    raise ValueError(f"hrflib_check.m: cannot read {expr!r} in part B's table")


def _string(expr) -> str:
    assert expr.startswith("'") and expr.endswith("'"), expr
    return expr[1:-1].replace("''", "'")


def query_points(x) -> np.ndarray:
    """The script's queryPoints: every knot, and a quarter, a half and three quarters of every
    interval, sorted (1 x q)."""
    x = np.ravel(x)
    inner = x[:-1] + np.array([0.25, 0.5, 0.75])[:, None] * np.diff(x)
    return np.sort(np.concatenate([x, inner.ravel(order="F")])).reshape(1, -1)


def script_tables() -> dict:
    """hrflib_check.m's designed tables: durations, trs, extraPairs, stagePairs (as MATLAB holds
    them), and part B's cases as (name, group, x, y, xq) -- xq already queryPoints(x) where the
    script gives []."""
    text = _script_text()
    out = {}
    for key in ("durations", "trs", "extraPairs", "stagePairs"):
        m = re.search(r"^" + key + r" = \[([^\]]*)\];", text, re.M)
        assert m, f"{SCRIPT} has no line '{key} = [...];'"
        out[key] = _numbers(m.group(1))
    variables = {}
    for name, line, make in SCRIPT_VARIABLES:
        variables[name] = make(variables)
    m = re.search(r"^B = \{\n(.*?)^  \};", text, re.M | re.S)
    assert m, f"{SCRIPT} has no cell array 'B = {{ ... }};'"
    cases = []
    for line in m.group(1).splitlines():
        if not line.strip():
            continue
        f = _split_fields(line.strip())
        assert len(f) == 5, f"part B's row {line!r} has {len(f)} fields, not 5"
        x, y, xq = (_value(e, variables) for e in f[2:])
        cases.append((_string(f[0]), _string(f[1]), x, y, query_points(x) if xq is None else xq))
    out["pchip"] = cases
    return out


def script_struct_fields(function) -> tuple:
    """The field names of the struct(...) call in the script's local function ``function``."""
    text = _script_text()
    m = re.search(r"^function \w+ = " + function + r"\(.*?\n(.*?)^%%%", text, re.M | re.S)
    assert m, f"{SCRIPT} has no function {function}"
    call = re.search(r"struct\((.*?)\);", m.group(1).replace("...\n", " "), re.S)
    return tuple(re.findall(r"'(\w+)',", call.group(1)))


# ----------------------------------------------------------------------------------------------
# the synthetic reference
# ----------------------------------------------------------------------------------------------
def _library_case(d, tr, base, **kw) -> MatStruct:
    r = matlab_library(d, tr, base, **kw)
    out = r["out"]
    return MatStruct(duration=float(d), tr=float(tr), k=float(r["k"]),
                     nConv=float(r["conv"].shape[1]), tq=r["tq"].reshape(1, -1), hrfs=out,
                     size=np.array([[float(out.shape[0]), float(out.shape[1])]]),
                     stagesEqual=True, err="", errStack="", stagesErr="")


def _pchip_case(name, group, x, y, xq, **kw) -> MatStruct:
    one = min(y.shape) == 1
    out = matlab_pchip(x, y.ravel() if one else y, np.ravel(xq), **kw)
    out = out.reshape(1, -1) if one else out
    return MatStruct(name=name, group=group, x=x, y=y, xq=xq, out=out,
                     size=np.array([[float(s) for s in out.shape]]), err="", errStack="",
                     outPchip=out.copy(), errPchip="")


def build_reference(source, tables, library_kw=None, pchip_kw=None) -> MatStruct:
    """A synthetic reference in hrflib_check.m's format (its fields in its order: the constants
    above, checked against the script), computed by the transcription from ``source`` (the
    library file, its .m, the parsed library) and the script's ``tables``."""
    library_kw, pchip_kw = library_kw or {}, pchip_kw or {}
    base = source["base"]
    ref = MatStruct()
    ref.meta = MatStruct(matlabVersion="synthetic (tests/test_prf_hrflibrary_reference.py)",
                         date="2026-12-03 00:00:00", computer="synthetic", script="hrflib_check",
                         arguments=np.empty((0, 0), dtype=object), mrToolsDir="",
                         mrToolsCommit="", mrToolsModified=None, mrLoadRetVersion=None,
                         mrPyToolsCommit="", mrPyToolsModified=None)
    ref.scriptVersion = float(SCRIPT_VERSION)
    ref.matlabVersion = "synthetic"
    ref.date = "03-Dec-2026 00:00:00"
    ref.computer = "synthetic"
    mfile = os.path.join(os.path.dirname(source["path"]), "getcanonicalhrflibrary.m")
    ref.glmsingle = MatStruct(given="~/proj/GLMsingle/matlab",
                              utilDir=os.path.dirname(source["path"]), mfile=mfile,
                              mfileAll=np.array([[mfile]], dtype=object),
                              mfileText=source["mfile_text"], tsv=source["path"],
                              tsvBytes=float(source["bytes"]), tsvSha256=source["sha256"],
                              tsvSha256Method="synthetic", tsvSha256Error="", err="")
    ref.base = base.copy()
    ref.baseErr = ""
    ref.pchipFile = "synthetic/pchip.m"
    ref.interp1File = "synthetic/interp1.m"
    ref.durations = tables["durations"].copy()
    ref.trs = tables["trs"].copy()
    ref.extraPairs = tables["extraPairs"].copy()
    pairs = [(d, t) for d in tables["durations"].ravel() for t in tables["trs"].ravel()]
    pairs += [tuple(p) for p in tables["extraPairs"]]
    ref.library = MatStructArray([_library_case(d, t, base, **library_kw) for d, t in pairs],
                                 list(LIBRARY_FIELDS), (1, len(pairs)))
    ref.stagePairs = tables["stagePairs"].copy()
    stages = []
    for d, t in tables["stagePairs"]:
        r = matlab_library(d, t, base, **library_kw)
        stages.append(MatStruct(duration=float(d), tr=float(t), k=float(r["k"]), conv=r["conv"],
                                tq=r["tq"].reshape(1, -1), raw=r["raw"], rowMax=r["rowMax"],
                                out=r["out"], err="", errStack="", rawPchip=r["raw"].copy(),
                                errPchip=""))
    ref.stages = MatStructArray(stages, list(STAGE_FIELDS), (1, len(stages)))
    cases = [_pchip_case(*c, **pchip_kw) for c in tables["pchip"]]
    ref.pchip = MatStructArray(cases, list(PCHIP_FIELDS), (1, len(cases)))
    return ref


def _parse_tsv(raw) -> np.ndarray:
    rows = [[float(w) for w in line.split()] for line in raw.decode("ascii").splitlines()
            if line.strip()]
    return np.array(rows, dtype=float).T


@pytest.fixture(scope="module")
def source():
    """The library for the synthetic references: GLMsingle's .tsv and .m beside this repository,
    else the port's bundled .tsv (and the .m's statements); skip when neither is there."""
    tsv = os.path.join(GLMSINGLE_UTILITIES, "getcanonicalhrflibrary.tsv")
    mfile = os.path.join(GLMSINGLE_UTILITIES, "getcanonicalhrflibrary.m")
    if os.path.isfile(tsv) and os.path.isfile(mfile):
        with open(mfile, encoding="utf-8") as f:
            text = f.read()
    else:
        try:
            from mrpytools.analysis.prf import hrflibrary
        except ImportError:
            pytest.skip("neither GLMsingle (beside this repository) nor "
                        "mrpytools.analysis.prf.hrflibrary is available")
        tsv, text = hrflibrary.tsv_path(), "\n".join(MFILE_STATEMENTS)
    with open(tsv, "rb") as f:
        raw = f.read()
    return {"path": tsv, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
            "base": _parse_tsv(raw), "mfile_text": text}


@pytest.fixture(scope="module")
def tables():
    return script_tables()


@pytest.fixture(scope="module")
def fake(source, tables, tmp_path_factory):
    """The synthetic reference, written with mrpytools' MAT writer and read back as the suite
    reads MATLAB's file."""
    path = tmp_path_factory.mktemp("hrflib") / "reference_hrflib.mat"
    matfile.savemat(str(path), {"ref": build_reference(source, tables)})
    return matfile.loadmat(str(path))["ref"]


def all_problems(ref, port) -> dict:
    return {"matlab": matlab_problems(ref), "identity": identity_problems(ref, port),
            "grid": grid_problems(ref, port), "library": library_problems(ref, port),
            "pchip": pchip_problems(ref, port), "stages": stage_problems(ref, port)}


def _flat(problems) -> list:
    return [f"{k}: {p}" for k, v in problems.items() for p in v]


# ----------------------------------------------------------------------------------------------
# the self-tests
# ----------------------------------------------------------------------------------------------
def _branches(x, y) -> set:
    """Which branches pchip.m's slopes take on one series."""
    x, y = np.ravel(x), np.ravel(y)
    if x.size == 2:
        return {"two points"}
    h = np.diff(x)
    delta = np.diff(y) / h
    p = np.sign(delta[:-1]) * np.sign(delta[1:])
    out = {name for name, hit in (("interior harmonic", (p > 0).any()),
                                  ("interior opposite signs", (p < 0).any()),
                                  ("interior zero secant", (p == 0).any())) if hit}
    for end, (h1, h2, d1, d2) in (("left", (h[0], h[1], delta[0], delta[1])),
                                  ("right", (h[-1], h[-2], delta[-1], delta[-2]))):
        d = ((2 * h1 + h2) * d1 - h1 * d2) / (h1 + h2)
        if np.sign(d) != np.sign(d1):
            out.add(end + " zero")
        elif np.sign(d1) != np.sign(d2) and abs(d) > abs(3 * d1):
            out.add(end + " clamped")
        else:
            out.add(end + " kept")
    return out


def test_the_script_and_the_synthetic_format_agree(tables, fake):
    """The synthetic references are in the script's format: its struct calls' fields, its
    top-level fields, part B's variables verbatim; the designed tables hold what the module
    docstring says (rounding and colon cases, every branch of pchip's slopes)."""
    text = _script_text()
    lines = {line.strip() for line in text.splitlines()}
    for name, line, _ in SCRIPT_VARIABLES:
        assert line in lines, (f"hrflib_check.m's {name} is no longer {line!r}: update "
                               "SCRIPT_VARIABLES")
    assert script_struct_fields("newLibraryCase") == LIBRARY_FIELDS
    assert script_struct_fields("newStageCase") == STAGE_FIELDS
    assert script_struct_fields("newPchipCase") == PCHIP_FIELDS
    g = re.search(r"^g = struct\((.*?)\);", text.replace("...\n", " "), re.M | re.S)
    assert tuple(re.findall(r"'(\w+)',", g.group(1))) == GLMSINGLE_FIELDS
    assigned = set(re.findall(r"^\s*ref\.(\w+)\s*=", text, re.M))
    assert assigned == set(REF_FIELDS) | {"metaError"}, assigned ^ (set(REF_FIELDS) | {"metaError"})
    assert re.search(r"^ref\.scriptVersion = (\d+);", text, re.M).group(1) == str(SCRIPT_VERSION)
    assert tuple(fake.keys()) == REF_FIELDS
    assert tuple(fake.glmsingle.keys()) == GLMSINGLE_FIELDS
    for key, fields in (("library", LIBRARY_FIELDS), ("stages", STAGE_FIELDS),
                        ("pchip", PCHIP_FIELDS)):
        assert isinstance(fake[key], MatStructArray) and tuple(fake[key].fieldnames) == fields
    # the designed tables
    durations, trs = tables["durations"].ravel(), tables["trs"].ravel()
    assert len(as_list(fake.library)) == durations.size * trs.size + len(tables["extraPairs"])
    # the boxcar lengths max(1, round(d/0.1)) that MATLAB's round and round-half-to-even make
    # differ (0.25/0.1 is exactly 2.5 in doubles; 0.05/0.1 = 0.5 differs too, but max(1, .)
    # hides it)
    half = [d for d in durations
            if max(1.0, matlab_round(d / 0.1)) != max(1.0, round_half_even(d / 0.1))]
    assert half == [0.25, 1.25], half
    for d, tr in tables["extraPairs"]:
        b = (N_BASE + matlab_round(d / 0.1) - 2) * 0.1
        assert matlab_colon(0.0, tr, b).size == math.floor(b / tr) + 2   # the colon has one more
    assert [1.5, 1.5] in tables["stagePairs"].tolist() and 1.5 in trs and 1.5 in durations
    names = [c[0] for c in tables["pchip"]]
    assert len(names) == len(set(names)) == 27
    assert [c[1] for c in tables["pchip"]].count("extra") == 3
    hit = set()
    for name, group, x, y, xq in tables["pchip"]:
        if group == "core":
            for col in (y.reshape(1, -1) if min(y.shape) == 1 else y.T):
                hit |= _branches(x, col)
    assert hit == {"two points", "interior harmonic", "interior opposite signs",
                   "interior zero secant", "left zero", "left clamped", "left kept",
                   "right zero", "right clamped", "right kept"}, hit
    assert R.missing_reason("hrflib") == ("MATLAB reference 'hrflib' missing: "
                                          "validation/reference_hrflib.mat -- run hrflib_check "
                                          "in MATLAB")


def test_the_checks_pass_on_the_synthetic_reference(fake, source):
    """For the transcription itself and for another arrangement of the same arithmetic (numpy's
    convolve, Moler's harmonic mean with the Hermite basis) -- the latter within a quarter of
    every tolerance."""
    problems = all_problems(fake, standin_port(source))
    assert not _flat(problems), _report("the transcription", _flat(problems))
    other = standin_port(source, interp=arranged_pchip, conv=numpy_conv2_ones)
    problems = all_problems(fake, other)
    assert not _flat(problems), _report("another arrangement", _flat(problems))
    for name, check in (("library", library_problems), ("pchip", pchip_problems),
                        ("stages", stage_problems)):
        worst = Worst()
        check(fake, other, worst)
        assert worst.ratio <= 0.25, f"{name}: {worst}"
    # (the convolution's bound is rigorous and tight for a small k: within it, not a quarter)
    conv_worst = Worst()
    stage_problems(fake, other, None, conv_worst)
    assert 0 < conv_worst.ratio <= 1, str(conv_worst)


def test_the_suites_tests_pass_on_the_synthetic_reference(fake, source):
    """The suite's test methods themselves, given the synthetic reference and the transcription."""
    port_ = standin_port(source)
    suite = TestAgainstMatlab()
    record = {}
    suite.test_matlab_ran_every_case(fake)
    suite.test_the_library_file_is_glmsingles(fake, port_)
    suite.test_the_query_times_are_matlabs_colon(fake, port_)
    suite.test_getcanonicalhrflibrary_is_matlabs(fake, port_, record.__setitem__)
    suite.test_pchip_is_matlabs_interp1(fake, port_, record.__setitem__)
    suite.test_the_stages(fake, port_, record.__setitem__)
    assert set(record) == {"hrflib_library_largest_difference", "hrflib_pchip_largest_difference",
                           "hrflib_stages_pchip_largest_difference",
                           "hrflib_stages_conv2_largest_difference"}


def test_mrpytools_passes_on_the_synthetic_reference(fake, source, tables, tmp_path):
    """mrPyTools' own hrflibrary against the synthetic reference: every check -- and against one
    made with another arrangement of the same arithmetic (numpy's convolve, Moler's harmonic
    mean with the Hermite basis), as MATLAB's builtins may arrange theirs, within a quarter of
    the library's and pchip's tolerances."""
    hrflibrary = pytest.importorskip("mrpytools.analysis.prf.hrflibrary")
    problems = all_problems(fake, hrflibrary)
    assert not _flat(problems), _report("mrpytools.analysis.prf.hrflibrary", _flat(problems))
    path = tmp_path / "reference_hrflib.mat"
    kw = {"interp": arranged_pchip, "conv": numpy_conv2_ones}
    matfile.savemat(str(path), {"ref": build_reference(source, tables, library_kw=kw)})
    arranged = matfile.loadmat(str(path))["ref"]
    for p in as_list(arranged.pchip):                    # part B by the other arrangement too
        y = np.asarray(p.y, dtype=float)
        one = min(y.shape) == 1
        out = arranged_pchip(_row(p.x), y.ravel() if one else y, _row(p.xq))
        p.out = out.reshape(1, -1) if one else out
    problems = all_problems(arranged, hrflibrary)
    assert not _flat(problems), _report("hrflibrary, another arrangement", _flat(problems))
    for name, check in (("library", library_problems), ("pchip", pchip_problems),
                        ("stages", stage_problems)):
        worst = Worst()
        check(arranged, hrflibrary, worst)
        assert worst.ratio <= 0.25, f"{name}: {worst}"


# ----------------------------------------------------------------------------------------------
# broken references: each must fail its check, naming the case
# ----------------------------------------------------------------------------------------------
def _cases(ref, key, pred):
    return [c for c in as_list(ref[key]) if pred(c)]


def _recompute(c, base, **kw):
    r = matlab_library(_num(c.duration), _num(c.tr), base, **kw)
    c.hrfs, c.k, c.nConv = r["out"], float(r["k"]), float(r["conv"].shape[1])
    c.tq, c.size = r["tq"].reshape(1, -1), np.array([[20.0, float(r["out"].shape[1])]])


def _break_value(ref, base):
    c = _cases(ref, "library", lambda c: _pair(c) == (1.5, 1.5))[0]
    c.hrfs = np.array(c.hrfs, dtype=float)
    c.hrfs[3, 5] += 1e-12


def _break_rounding(ref, base):
    for c in _cases(ref, "library", lambda c: _num(c.duration) in (0.25, 1.25)):
        _recompute(c, base, rounding=round_half_even)


def _break_grid(ref, base):
    for c in _cases(ref, "library", lambda c: _num(c.duration) == 5.1):
        _recompute(c, base, grid="floor")


def _break_normalisation(ref, base):
    for c in as_list(ref.library):
        _recompute(c, base, normalise="overall")


def _break_pchip(ref, base, **kw):
    for p in as_list(ref.pchip):
        y = np.asarray(p.y, dtype=float)
        one = min(y.shape) == 1
        out = matlab_pchip(_row(p.x), y.ravel() if one else y, _row(p.xq), **kw)
        p.out = out.reshape(1, -1) if one else out


def _break_one_pchip_value(ref, base):
    p = _cases(ref, "pchip", lambda p: _text(p.name) == "uneven spacing, every interior branch")[0]
    p.out = np.array(p.out, dtype=float)
    p.out[0, 3] += 20 * EPS * np.abs(np.asarray(p.y)).max()


def _break_tsv(ref, base):
    ref.glmsingle.tsvSha256 = "0" * 64


def _break_float32(ref, base):
    ref.base = np.asarray(ref.base, dtype=np.float32).astype(float)


def _break_error(ref, base):
    c = _cases(ref, "library", lambda c: _pair(c) == (4.0, 0.8))[0]
    c.err, c.errStack = "Undefined function 'conv2'.", "hrflib_check:200 "
    c.hrfs, c.size = None, None


def _break_stages_equal(ref, base):
    _cases(ref, "library", lambda c: _pair(c) == (1.0, 1.0))[0].stagesEqual = False


def _break_mfile(ref, base):
    ref.glmsingle.mfileText = _text(ref.glmsingle.mfileText).replace("conv2", "conv")


def _break_conv(ref, base):
    s = as_list(ref.stages)[1]
    s.conv = np.array(s.conv, dtype=float)
    s.conv[2, 100] += 1e-12


def _break_table(ref, base):
    ref.durations = np.array([[d for d in _row(ref.durations) if d != 0.25]])


#: (what, how, the check that must fail, a text its problems must hold)
BREAKERS = (
    ("a value off by 1e-12", _break_value, library_problems, "duration 1.5 s, TR 1.5 s"),
    ("round-half-to-even", _break_rounding, library_problems, "duration 0.25 s"),
    ("floor's sample count", _break_grid, library_problems, "shape (20, 51), MATLAB's (20, 50)"),
    ("floor's sample count (grid)", _break_grid, grid_problems, "TR 1.1 s: the colon"),
    ("the library's overall maximum", _break_normalisation, library_problems, "duration 0 s"),
    ("pchip without the 3*delta clamp", lambda r, b: _break_pchip(r, b, clamp=False),
     pchip_problems, "end slopes clamped to 3*delta at both ends"),
    ("pchip with the arithmetic mean", lambda r, b: _break_pchip(r, b, mean="arithmetic"),
     pchip_problems, "monotone increasing, even spacing"),
    ("one pchip value off by 20 eps", _break_one_pchip_value, pchip_problems,
     "uneven spacing, every interior branch"),
    ("another .tsv", _break_tsv, identity_problems, "SHA-256 0000"),
    ("a float32 library", _break_float32, identity_problems, "base_library() differs"),
    ("an error recorded", _break_error, matlab_problems, "duration 4 s, TR 0.8 s: MATLAB's"),
    ("a stage that differs", _break_stages_equal, matlab_problems, "bit for bit in MATLAB"),
    ("a .m without conv2", _break_mfile, matlab_problems, "conv2(hrfs,ones"),
    ("a convolution beyond the bound", _break_conv, stage_problems, "conv2(base, ones(1, 40))"),
    ("another table", _break_table, matlab_problems, "ref.durations is not"),
)


@pytest.mark.parametrize("what,breaker,check,expected", BREAKERS, ids=[b[0] for b in BREAKERS])
def test_the_checks_fail_on_a_broken_reference(fake, source, what, breaker, check, expected):
    broken = fake.copy(deep=True)
    breaker(broken, source["base"])
    port_ = standin_port(source)
    problems = check(broken) if check is matlab_problems else check(broken, port_)
    assert problems, f"{what}: the check found nothing"
    assert any(expected in p for p in problems), f"{what}: {problems[:5]}"


def test_the_failing_suite_test_names_the_case(fake, source):
    """The suite's own test fails on a broken reference, with a message naming the case."""
    broken = fake.copy(deep=True)
    _break_value(broken, source["base"])
    with pytest.raises(AssertionError, match=r"duration 1\.5 s, TR 1\.5 s \(k = 15\).*HRF 4, "
                                             r"sample 6"):
        TestAgainstMatlab().test_getcanonicalhrflibrary_is_matlabs(
            broken, standin_port(source), lambda *a: None)


def test_differences_within_the_tolerances_pass(fake, source):
    """A few ulps are not a failure: every library value moved by 2 eps, every pchip value by 2
    eps of its scale, and an interp1 error on the 2- and 3-point cases (pchip.m's values then
    compared) -- while both raising there makes the port's values a failure."""
    moved = fake.copy(deep=True)
    for c in as_list(moved.library):
        c.hrfs = np.asarray(c.hrfs, dtype=float) + 2 * EPS
    for p in as_list(moved.pchip):
        y = np.asarray(p.y, dtype=float)
        p.out = np.asarray(p.out, dtype=float) * (1 + 2 * EPS)
        if "points" in _text(p.name):
            p.err = "interp1: at least 4 points are required for 'pchip'"
    port_ = standin_port(source)
    assert not library_problems(moved, port_)
    assert not pchip_problems(moved, port_)
    few = [p for p in as_list(moved.pchip) if "points" in _text(p.name)]
    for p in few:
        p.errPchip = "pchip: There should be at least two data points."
    problems = pchip_problems(moved, port_)
    assert len(few) == 5 and len(problems) == len(few), problems
    assert all("the port returned values" in p for p in problems), problems
