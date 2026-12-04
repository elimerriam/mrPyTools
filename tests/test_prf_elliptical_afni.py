"""AFNI's elliptical pRF model against mrPyTools': the reference suite 'afniprf6'.

validation/afni_prf6_check.sh -- run on a Mac with AFNI (README.md, "Elliptical pRF: the AFNI
reference"; first on the work Mac on 2026-12-04, version 3 of the script, AFNI_26.3.14: the
v1.2 model's tests pass on AFNI's output, and every run of get_afni_model_PRF_6_BAD crashed on
the 83-frame stimulus, which version 4 replaces for it by 144 frames) -- writes
validation/reference_afniprf6.nii and its sidecar reference_afniprf6.json:
AFNI's own 2-D Gaussian images (the Gauss file AFNI_MODEL_PRF_GAUSS_FILE names) and model time
courses (get_afni_model_PRF_6 with a delta 'HRF') of Conv_PRF_6 -- version 1.2 of 20 Jun 2018,
the ellipse as corrected after Silson, Reynolds, Kravitz & Baker (2018, J Neurosci 38:2294;
correction 38:9303) -- and of the pre-2018 model AFNI keeps as Conv_PRF_6_BAD (optional: a cmake
build of AFNI may not make get_afni_model_PRF_6_BAD; the sidecar then says so and the two tests
of the pre-2018 model skip with that reason), for a designed table of parameters
(validation/afni_prf6_cases.txt, beside the script). The suite's tests (class
:class:`TestAgainstAfni`):

1. infer AFNI's pixel -> (x, y) mapping from the designed off-centre CIRCULAR cases alone: each
   of the eight axis permutations / flips, with either pixel convention (x = +-1 at the centres
   of the outer pixels, or at their outer edges), is a candidate, and exactly one must fit --
   then assert that it is the one expected from AFNI's source (:data:`EXPECTED_MAPPING`: x from
   the first index, y from the second, -1 + 2 k/(n-1): model_conv_PRF_6.c's
   ``wscale = 2.0/(nx-1.0)``) -- an expectation the user's run confirms, or the test fails and
   says what AFNI's images hold;
2. check EVERY case's Gaussian image against :func:`models.elliptical_rf` on that grid with
   AFNI's parameters (rounded to float32, as AFNI's model holds them; x, y in [-1, 1] across the
   stimulus, sigma in the same units: 1 = the stimulus radius), both normalized by their peak, to
   a tolerance derived from AFNI's float32 arithmetic (``compare_image``) -- and that the
   elliptical cases would reject the other conventions (theta's sign, the major axis on the other
   axis, the image transposed);
3. check every time course against mrPyTools' stimulus product (the RF times each stimulus
   frame, summed: :meth:`models.StimOperator.response`): up to one scale factor and the mean
   (AFNI demeans its model, convolve_by_ref's demean flag), and then exactly: AFNI's Gaussian has
   unit sum over the grid, so the scale is A / (the RF's sum);
4. find the convention of the pre-2018 model among eight candidates (major axis along x or y,
   counter-clockwise or clockwise, the cross term 2B or B: AFNI's history says the fix of 19-20
   Jun 2018 made B 2B, put sigrat along x and turned the rotation counter-clockwise), assert it is
   the expected one (:data:`EXPECTED_OLD`, read from the v1.2 help's description of the fix: to
   be confirmed by the user's run), and check that its images and time courses are the port's at
   the parameters that convention implies (:func:`convention_parameters`) -- what the original
   2018 analyses computed -- and NOT the port's at the parameters they reported.
   get_afni_model_PRF_6_BAD takes no NT (AFNI added it to get_afni_model_PRF_6 alone, 21 Jul
   2020): its time series is 144 long and its model needs a stimulus of at least that many
   frames (given the 83, AFNI 26.3.14 crashed), so the script gives it the 83 designed frames
   followed by 61 blank ones; of the values it prints (the sidecar's n_values: 144) the first
   min(83, that number) are compared (:func:`leading_values`).

Without the reference these tests skip with the suite's reason (fail with --require-reference).
The self-tests below the class are not part of the suite: they run everywhere and prove the
checks on fake references made here, in the script's exact format (its JSON writer,
validation/afni_prf6_sidecar.awk, makes the sidecar; the programs' output as AFNI 26 prints it,
and in the other forms the readers accept), from a transcription of AFNI's source
(model_conv_PRF_6.c's get_ABC and compute_e_x_grid in float32, which reproduces AFNI 26.3.14's
printed time courses to the last digit: :data:`AFNI26_FIXED`): the checks -- and the suite's
test methods themselves -- pass on a correct fake (with a flipped axis, and transposed as a
whole; with get_afni_model_PRF_6_BAD printing 144, 83 or 50 values, or absent: its tests then
skip) and fail on one with the wrong sign of theta, the ratio along the other axis, the
elliptical images transposed, a pre-2018 model of the corrected convention, or a
get_afni_model_PRF_6_BAD that printed too few values (a readable message). And they run the
script itself (where a POSIX sh is: the system's /bin/sh and tools, on a Mac those the user's
run uses) with stand-in AFNI programs (:data:`STANDIN_SOURCE`, drawing the documented v1.2
ellipse and printing as AFNI 26 does; their get_afni_model_PRF_6_BAD crashes as AFNI's did
unless given 144 frames; never AFNI, never git) and its test-only output folder: the reference
it writes, the failures it records, the cases where it writes nothing (a stimulus or 3dTcat
failing, an interrupt, no AFNI), every test of the suite on its output -- and version 3's
stimulus for get_afni_model_PRF_6_BAD failing as it failed with AFNI on 2026-12-04.
"""

import functools
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

import _reference as R
from _reference import reference
from mrpytools.analysis.prf import models
from mrpytools.io import nifti
from mrpytools.io.matfile import MatStruct

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(TESTS_DIR)
VALIDATION = os.path.join(REPO, "validation")
SCRIPT = os.path.join(VALIDATION, "afni_prf6_check.sh")
#: the files beside the script that it reads: the parameter table, the sidecar's JSON writer
CASES_FILE = os.path.join(VALIDATION, "afni_prf6_cases.txt")
SIDECAR_AWK = os.path.join(VALIDATION, "afni_prf6_sidecar.awk")
SUITE = R.SUITES["afniprf6"]

#: float32's unit roundoff: AFNI computes the exponent, e^-x and the scaled grid in float
U = 2.0 ** -24

#: the pixel -> (x, y) mapping expected from AFNI's source -- model_conv_PRF_6.c's
#: compute_e_x_grid: x from the first pixel index i, y from the second j, both ``ix*wscale -
#: 1.0`` with ``wscale = 2.0/(nx-1.0)`` -- asserted against AFNI's own images (the user's run of
#: validation/afni_prf6_check.sh confirms it, or the test fails and says what they hold)
EXPECTED_MAPPING = ("+i", "+j", "centres")
#: a convention: (the major axis at theta = 0 along 'x' or 'y', the rotation 'ccw' or 'cw', the
#: cross term '2B' or 'B'): Conv_PRF_6 version 1.2 -- models.elliptical_rf's
CORRECTED = ("x", "ccw", "2B")
#: the pre-2018 model, Conv_PRF_6_BAD, as expected from the v1.2 help's description of the fix
#: ("the equation should have read and now does read '... + 2*B()() + ...'"; "Sigma has been
#: changed to be sigma_x/sigma_y, making theta=0 wide along the x-axis. Previously y/x had it
#: along the y-axis"; "Rotations are now CCW") -- to be confirmed by the user's run
EXPECTED_OLD = ("y", "cw", "B")
#: the fewest time-course values a comparison uses: the marker, blank and full-field frames and
#: one sweep of bars
MIN_VALUES = 13

AXES = (("+i", "+j"), ("-i", "+j"), ("+i", "-j"), ("-i", "-j"),
        ("+j", "+i"), ("-j", "+i"), ("+j", "-i"), ("-j", "-i"))
MAPPINGS = tuple((xa, ya, conv) for conv in ("centres", "edges") for xa, ya in AXES)
CONVENTIONS = tuple((major, rot, cross) for major in ("x", "y") for rot in ("ccw", "cw")
                    for cross in ("2B", "B"))
TRANSFORMS = ("identity", "flip i", "flip j", "flip both", "transpose", "transpose, flip i",
              "transpose, flip j", "transpose, flip both")
MODELS = ("fixed", "bad")
PROGRAMS = {"fixed": "get_afni_model_PRF_6", "bad": "get_afni_model_PRF_6_BAD"}
#: the length of get_afni_model_PRF_6_BAD's time series (it takes no NT): its model needs a
#: stimulus of at least that many frames; the script gives it the 83 designed frames followed by
#: 61 blank ones since version 4 (validation/afni_prf6_check.sh, its header)
NT_BAD = 144
#: the models' version lines, as AFNI 26.3.14 prints them on stderr
MODEL_VERSIONS = {"fixed": "++ model_conv_PRF_6, version 1.2, 20 Jun, 2018",
                  "bad": "++ model_conv_PRF_6_BAD, version 1.3, 21 Jun, 2018"}


# ==============================================================================================
# conventions and conversions
# ==============================================================================================
def f32(v) -> float:
    """A parameter as AFNI's model holds it: atof's double rounded to float (``gs[]``)."""
    return float(np.float32(float(v)))


def axis_values(n, convention) -> np.ndarray:
    """The coordinate of each pixel index k = 0 .. n-1 along one axis: 'centres' -1 + 2k/(n-1)
    (compute_e_x_grid's ``ix*wscale - 1.0``, the same operations), 'edges' -1 + (2k+1)/n."""
    k = np.arange(n, dtype=float)
    if convention == "centres":
        return k * (2.0 / (n - 1.0)) - 1.0
    return (k + 0.5) * (2.0 / n) - 1.0


def pixel_grids(n, mapping):
    """``(X, Y)``, n x n: the (x, y) of each pixel [i, j] under ``mapping`` = (x's axis, y's
    axis, convention), an axis '+i', '-i', '+j' or '-j'."""
    xa, ya, conv = mapping
    v = axis_values(n, conv)
    by_index = {"i": np.repeat(v[:, None], n, axis=1), "j": np.repeat(v[None, :], n, axis=0)}

    def axis(a):
        g = by_index[a[1]]
        return -g if a[0] == "-" else g.copy()
    return axis(xa), axis(ya)


def describe_mapping(mapping) -> str:
    """'x = -1 + 2i/(n-1), y = -1 + 2j/(n-1)' (i, j the pixel's first and second index)."""
    xa, ya, conv = mapping

    def expr(a):
        k = a[1]
        term = f"2{k}/(n-1)" if conv == "centres" else f"(2{k}+1)/n"
        return f"-1 + {term}" if a[0] == "+" else f"1 - {term}"
    return f"x = {expr(xa)}, y = {expr(ya)}"


def transform(a, name):
    """One of the eight :data:`TRANSFORMS` of a 2-D array."""
    a = np.asarray(a)
    if name.startswith("transpose"):
        a = a.T
    if name.endswith("flip i") or name.endswith("flip both"):
        a = a[::-1, :]
    if name.endswith("flip j") or name.endswith("flip both"):
        a = a[:, ::-1]
    return a


def quadratic_form(sigma, sigrat, theta, convention):
    """``(a, b, c)`` of the exponent ``a dx^2 + 2 b dx dy + c dy^2`` of a convention's ellipse:
    SD sigrat*sigma along the major axis, sigma along the minor; the major axis at angle
    0 ('x') or pi/2 ('y') plus theta ('ccw') or minus theta ('cw'); with cross term 'B' only half
    the proper cross term is there (the pre-2018 bug)."""
    major, rot, cross = convention
    phi = (0.0 if major == "x" else math.pi / 2) + (theta if rot == "ccw" else -theta)
    d_major = 2.0 * (sigrat * sigma) ** 2
    d_minor = 2.0 * sigma ** 2
    c, s = math.cos(phi), math.sin(phi)
    a = c * c / d_major + s * s / d_minor
    b = s * c * (1.0 / d_major - 1.0 / d_minor)
    cc = s * s / d_major + c * c / d_minor
    return a, (b / 2.0 if cross == "B" else b), cc


def port_parameters(a, b, c):
    """``exp(-(a dx^2 + 2 b dx dy + c dy^2))`` as models.elliptical_rf's (s, ratio, theta): s the
    minor axis' SD, ratio >= 1, theta the major axis' angle in [-pi/2, pi/2)."""
    w, v = np.linalg.eigh(np.array([[a, b], [b, c]], dtype=float))
    if not w[0] > 0:
        raise ValueError(f"not an ellipse: a={a}, b={b}, c={c}")
    theta = math.atan2(v[1, 0], v[0, 0])
    theta = (theta + math.pi / 2) % math.pi - math.pi / 2
    return 1.0 / math.sqrt(2.0 * w[1]), math.sqrt(w[1] / w[0]), theta


def convention_parameters(sigma, sigrat, theta, convention):
    """The port's (s, ratio, theta) of the RF a convention's model computes for AFNI's
    (sigma, sigrat, theta): the identity for :data:`CORRECTED`; for :data:`EXPECTED_OLD` what
    the original 2018 analyses' RF was for the parameters they reported."""
    return port_parameters(*quadratic_form(sigma, sigrat, theta, convention))


def compare_image(afni_img, rf, *, table=False):
    """How far an AFNI Gaussian image is from the port's RF on the same grid, both normalized by
    their peak: ``(ratio, largest difference)``, ratio the largest |difference| over the pixel's
    tolerance (<= 1: they agree). The tolerance is AFNI's float32 arithmetic (compute_e_x_grid:
    the exponent e rounded to float, e^-e rounded to float, scaled by 1/sum and rounded) at the
    pixel and at the peak, twice: 2 (e + e_peak + 4) u times the value, u = 2^-24 (+1e-30 for
    float32's underflow far out). ``table``: also AFNI's precomputed e^-x (at least 100 values
    per unit, up to 1.05 % too high, 0 beyond e = 8), in case a model ignores
    AFNI_MODEL_PRF_PRECOMPUTE_EX."""
    a = np.asarray(afni_img, dtype=float)
    p = np.asarray(rf, dtype=float)
    if a.shape != p.shape or not np.all(np.isfinite(a)) or not a.max() > 0 or not p.max() > 0:
        return math.inf, math.inf
    an, pn = a / a.max(), p / p.max()
    with np.errstate(divide="ignore"):
        e = -np.log(p)
    e = np.where(np.isfinite(e), e, 0.0)
    e_peak = -math.log(p.max())
    tol = 2.0 * (e + e_peak + 4.0) * U * pn + 1e-30
    if table:
        tol = tol + 1.05e-2 * pn + np.where(e > 7.99, pn, 0.0)
    diff = np.abs(an - pn)
    return float((diff / tol).max()), float(diff.max())


def measured_form(img, X, Y, x0, y0, floor=1e-3):
    """The ellipse an image holds, measured: a least-squares fit of ``log(img/max) = k0 + kx dx +
    ky dy - (a dx^2 + 2 b dx dy + c dy^2)`` over the pixels above ``floor`` -- the port's
    (s, ratio, theta) of (a, b, c) and the centre's offset (kx, ky: 0 when centred at x0, y0)."""
    g = np.asarray(img, dtype=float)
    g = g / g.max()
    keep = g >= floor
    dx, dy = (X - x0)[keep], (Y - y0)[keep]
    M = np.column_stack([np.ones_like(dx), dx, dy, -dx * dx, -2 * dx * dy, -dy * dy])
    k0, kx, ky, a, b, c = np.linalg.lstsq(M, np.log(g[keep]), rcond=None)[0]
    try:
        s, ratio, theta = port_parameters(a, b, c)
    except ValueError:
        s = ratio = theta = math.nan
    return {"s": s, "ratio": ratio, "theta": theta, "kx": kx, "ky": ky}


#: a printed number (C's "%f", "%g", nan, inf): validation/afni_prf6_sidecar.awk's isnum
_NUMBER = re.compile(r"^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$|^[-+]?(?:nan|inf(?:inity)?)$",
                     re.I)
_PARTS = re.compile(r"^[-+]?\d*(?:\.(\d*))?(?:[eE]([-+]?\d+))?$")


def _quantum(word) -> float:
    """The spacing of a printed number's last digit: '12.345678' 1e-6, '1.25e-05' 1e-7."""
    m = _PARTS.match(word)
    if m is None:
        return math.inf
    return 10.0 ** (int(m.group(2) or 0) - len(m.group(1) or ""))


_RESULT = re.compile(r"^\s*result:(.*)$")
#: AFNI's complaint about a stimulus shorter than the model's time series
#: (model_conv_PRF_6.c's reset_stim_aperture_dset)
_SHORT_STIMULUS = re.compile(r"\*\* PRF: dset nt = (\d+), tslen = (\d+)")


def result_text(stdout, stderr):
    """The model time course a get_afni_model_PRF_6* program printed, as one line of values: AFNI
    26.3.14 (the user's run of 2026-12-04) prints only '-- have nt = N' on stdout and the time
    course on stderr, after the model's own messages, as a line 'result:' followed by all the
    values (here followed by lines that hold only numbers, should a build wrap it). Without such
    a line -- in either stream -- the stdout as it is (one value per line, 'index value' lines,
    one line of values: :func:`parse_values`). validation/afni_prf6_sidecar.awk counts the
    sidecar's n_values the same way."""
    for text in (stderr, stdout):
        lines = (text or "").splitlines()
        for i, line in enumerate(lines):
            m = _RESULT.match(line)
            if m is None:
                continue
            words = m.group(1).split()
            for nxt in lines[i + 1:]:
                w = nxt.split()
                if not w or not all(_NUMBER.match(x) for x in w):
                    break
                words += w
            return " ".join(words)
    return stdout or ""


def parse_values(text):
    """Every value a get_afni_model_PRF_6* program printed, and each one's printing quantum: one
    value per line, or 'index value' lines (the index counting from 0 or 1), or one line of
    values (lines that are not all numbers are ignored). ValueError when the output has none of
    these forms."""
    rows = [w for w in (line.split() for line in (text or "").splitlines())
            if w and all(_NUMBER.match(x) for x in w)]
    if rows and all(len(r) == 1 for r in rows):
        words = [r[0] for r in rows]
    elif (rows and all(len(r) == 2 for r in rows)
          and [float(r[0]) for r in rows] in (list(range(len(rows))),
                                              list(range(1, len(rows) + 1)))):
        words = [r[1] for r in rows]
    elif len(rows) == 1:
        words = rows[0]
    else:
        shown = " | ".join((text or "").splitlines()[:4])
        raise ValueError(f"cannot read the program's output as a time course ({len(rows)} "
                         f"numeric lines; it begins: {shown!r})")
    return (np.array([float(w) for w in words]), np.array([_quantum(w) for w in words]))


def parse_time_course(text, nt):
    """The ``nt`` values get_afni_model_PRF_6 printed (asked for NT values), and each one's
    printing quantum (:func:`parse_values`). ValueError when that does not give nt values."""
    try:
        tc, quanta = parse_values(text)
    except ValueError as e:
        raise ValueError(f"cannot read {nt} values: {e}") from None
    if tc.size != nt:
        shown = " | ".join((text or "").splitlines()[:4])
        raise ValueError(f"cannot read {nt} values from the program's output ({tc.size} values; "
                         f"it begins: {shown!r})")
    return tc, quanta


def leading_values(text, nt, minimum=MIN_VALUES):
    """``(values, quanta, n_printed)``: the first min(nt, n_printed) values of a program that
    prints a number of values of its own -- get_afni_model_PRF_6_BAD has no NT argument (AFNI
    added it to get_afni_model_PRF_6 alone, 21 Jul 2020): its time series is :data:`NT_BAD`
    long, and the script gives it a stimulus of as many frames, the stimulus' nt designed ones
    followed by blank ones. With a delta 'HRF' each value is A times the RF summed over its own
    frame's mask, minus one mean over all the values the program holds (the v1.2 model,
    model_conv_PRF_6.c, fills the first min(its length, the stimulus' frames) and demeans the
    whole; a blank frame's value is 0 before that): the first nt values are the designed frames'
    up to one offset, which the shape check fits; the values beyond them (blank frames, or no
    frame) are not compared. ValueError, saying what it printed, when it is fewer than
    ``minimum``."""
    tc, quanta = parse_values(text)
    if tc.size < minimum:
        raise ValueError(f"the program printed {tc.size} values: at least {minimum} are needed "
                         f"(the stimulus has {nt} frames; get_afni_model_PRF_6_BAD takes no NT: "
                         f"given its stimulus of {NT_BAD} frames it should print {NT_BAD} -- "
                         "the sidecar's n_values)")
    n = min(nt, tc.size)
    return tc[:n], quanta[:n], int(tc.size)


# ==============================================================================================
# the reference
# ==============================================================================================
class Case:
    """One row of the parameter table and its two runs (``runs['fixed']``, ``runs['bad']``: the
    sidecar's dicts). The parameters as AFNI's model holds them (float32)."""

    def __init__(self, d, vol):
        self.name, self.role, self.purpose = str(d["name"]), str(d["role"]), d.get("purpose", "")
        self.A, self.x, self.y = f32(d["A"]), f32(d["x"]), f32(d["y"])
        self.sigma, self.sigrat, self.theta = f32(d["sigma"]), f32(d["sigrat"]), f32(d["theta"])
        self.runs = {m: d.get(m) for m in MODELS}
        self._vol = vol

    def ok(self, model) -> bool:
        r = self.runs.get(model) or {}
        return bool(r.get("ok")) and isinstance(r.get("first_volume"), int) \
            and isinstance(r.get("n_volumes"), int) and r["n_volumes"] >= 1 \
            and r["first_volume"] + r["n_volumes"] <= self._vol.shape[2]

    def image(self, model):
        """The Gauss file's first sub-brick: AFNI's Gaussian (unit sum over the grid)."""
        return self._vol[:, :, self.runs[model]["first_volume"]]

    def mask(self, model):
        """The Gauss file's second sub-brick: AFNI's first stimulus mask, or None."""
        r = self.runs[model]
        return self._vol[:, :, r["first_volume"] + 1] if r["n_volumes"] >= 2 else None

    def stdout(self, model) -> str:
        return (self.runs.get(model) or {}).get("stdout") or ""

    def stderr(self, model) -> str:
        return (self.runs.get(model) or {}).get("stderr") or ""

    def output(self, model) -> str:
        """The run's time course as text :func:`parse_values` reads (:func:`result_text`)."""
        return result_text(self.stdout(model), self.stderr(model))

    def n_values(self, model):
        """How many values the run printed, as the script counted them (None: not recorded)."""
        return (self.runs.get(model) or {}).get("n_values")

    @property
    def circular(self) -> bool:
        return self.sigrat == 1.0


class AfniReference:
    """The reference file's volumes (n x n x volumes) and its sidecar, parsed."""

    def __init__(self, data, meta, sha256=None, label="validation/reference_afniprf6.nii"):
        if meta.get("format") != 1:
            raise ValueError(f"{label}: sidecar format {meta.get('format')!r}, expected 1")
        self.meta, self.sha256, self.label = meta, sha256, label
        self.n = int(meta["nx"])
        if int(meta["ny"]) != self.n:
            raise ValueError(f"{label}: the stimulus is not square ({meta['nx']} x {meta['ny']})")
        self.nt = int(meta["nt"])
        self.vol = np.asarray(data, dtype=float).reshape(self.n, self.n, -1, order="F")
        first, count = meta["stim_volumes"]
        self.stim = self.vol[:, :, first:first + count]
        self.cases = [Case(c, self.vol) for c in meta["cases"]]
        #: get_afni_model_PRF_6_BAD was there (a sidecar without the field: the script's first
        #: version, which needed it)
        self.bad_available = meta.get("bad_available", True) is not False
        self.bad_missing = (meta.get("bad_missing")
                            or "get_afni_model_PRF_6_BAD was not on the PATH")

    @classmethod
    def from_sidecar(cls, ref):
        """From :func:`_reference.reference` / :func:`_reference.read_sidecar_reference`."""
        return cls(ref.data, ref.meta, ref.sha256, R._shown(ref.path))


class Check:
    """The comparisons with one reference; each returns the problems found (empty: agrees)."""

    def __init__(self, ref: AfniReference):
        self.ref = ref

    def cases(self, model, role=None):
        return [c for c in self.ref.cases if c.ok(model) and (role is None or c.role == role)]

    def models(self) -> tuple:
        """The models the reference holds runs of: both, or 'fixed' alone without
        get_afni_model_PRF_6_BAD."""
        return MODELS if self.ref.bad_available else ("fixed",)

    @property
    def bad_skip(self):
        """Why the pre-2018 model's tests skip (get_afni_model_PRF_6_BAD was not there), or None."""
        if self.ref.bad_available:
            return None
        return (f"{self.ref.bad_missing} when the reference was made: the pre-2018 model "
                "(Conv_PRF_6_BAD) cannot be checked; the v1.2 model's tests ran")

    # ------------------------------------------------------------------------------ the runs
    def failures(self) -> list:
        out = []
        for c in self.ref.cases:
            for m in self.models():
                if not c.ok(m):
                    r = c.runs.get(m) or {}
                    err = " / ".join((r.get("stderr") or "no error output").splitlines()[-6:])
                    out.append(f"{c.name}/{m}: {r.get('program', PROGRAMS[m])} "
                               f"{r.get('arguments', '')} (exit status {r.get('status')}): {err}"
                               + self.short_stimulus(r))
        return out

    def short_stimulus(self, run) -> str:
        """For a run whose stimulus AFNI found too short ('** PRF: dset nt = N, tslen = M',
        model_conv_PRF_6.c's reset_stim_aperture_dset; the model then crashes): what it needs --
        and, for a reference made before version 4 of the script, that version 4 gives
        get_afni_model_PRF_6_BAD 144 frames. Else ''."""
        m = _SHORT_STIMULUS.search(run.get("stderr") or "")
        if m is None or int(m.group(1)) >= int(m.group(2)):
            return ""
        note = (f" -- AFNI's model needs a stimulus of at least {m.group(2)} frames, it was given "
                f"{m.group(1)}")
        version = self.ref.meta.get("script_version")
        if isinstance(version, int) and version < 4:
            note += (f" (version {version} of the script gave get_afni_model_PRF_6_BAD the "
                     f"{self.ref.nt}-frame stimulus; version 4 gives it {NT_BAD} frames: run sh "
                     "validation/afni_prf6_check.sh again)")
        return note

    def consistency(self) -> list:
        ref, meta, out = self.ref, self.ref.meta, []
        if meta.get("suite") != "afniprf6":
            out.append(f"the sidecar is of suite {meta.get('suite')!r}")
        if meta.get("nifti_sha256") and ref.sha256 and meta["nifti_sha256"] != ref.sha256:
            out.append(f"{ref.label} is not the file its sidecar was written with (sha256 "
                       f"{ref.sha256[:12]}, the sidecar says {meta['nifti_sha256'][:12]}): run "
                       f"the script again")
        if meta.get("n_volumes") is not None and int(meta["n_volumes"]) != ref.vol.shape[2]:
            out.append(f"{ref.label} has {ref.vol.shape[2]} volumes, the sidecar says "
                       f"{meta['n_volumes']}")
        if ref.stim.shape[2] != ref.nt:
            out.append(f"{ref.stim.shape[2]} stimulus frames, the sidecar says {ref.nt}")
        if not np.all((ref.stim == 0) | (ref.stim == 1)):
            out.append("the stimulus frames are not all 0 or 1")
        if not ref.bad_available and any(c.runs.get("bad") for c in ref.cases):
            out.append("the sidecar says get_afni_model_PRF_6_BAD was not there, yet holds runs "
                       "of it")
        return out

    # ------------------------------------------------------------------------------ layout
    @functools.cached_property
    def layout(self):
        """``(transform, problems)``: how AFNI's internal mask layout relates to the stimulus
        frames as stored -- each Gauss file's second sub-brick is the first mask
        (write_gauss_file), the stimulus' frame 0 an asymmetric block: exactly one of the eight
        transforms maps one onto the other ('identity' expected)."""
        stim0 = self.ref.stim[:, :, 0] != 0
        found, out = set(), []
        for c in self.ref.cases:
            for m in self.models():
                if not c.ok(m) or c.mask(m) is None:
                    continue
                mask = c.mask(m) != 0
                hits = [t for t in TRANSFORMS if np.array_equal(transform(stim0, t), mask)]
                if len(hits) != 1:
                    out.append(f"{c.name}/{m}: the Gauss file's mask is {len(hits)} of the eight "
                               "transforms of the stimulus' first frame")
                found.update(hits[:1])
        if len(found) > 1:
            out.append(f"the Gauss files disagree about the mask layout: {sorted(found)}")
        if not found and not out:
            out.append("no Gauss file holds the mask sub-brick: the layout cannot be checked")
        return (found.pop() if len(found) == 1 and not out else None), out

    def frames(self, layout):
        """The stimulus frames in AFNI's internal layout, 0 or 1 (AFNI's byte masks)."""
        st = (self.ref.stim != 0).astype(float)
        return np.stack([transform(st[:, :, t], layout) for t in range(st.shape[2])], axis=2)

    # ------------------------------------------------------------------------------ mapping
    @functools.cached_property
    def mapping(self):
        """``(mapping, problems, misfit of each candidate)``: the one of :data:`MAPPINGS` under
        which the port's circular Gaussian is AFNI's image for every 'mapping' case."""
        cases = self.cases("fixed", "mapping")
        out = []
        if not any(c.circular and c.y == 0 and c.x != 0 for c in cases) or \
                not any(c.circular and c.x == 0 and c.y != 0 for c in cases):
            out.append("the mapping needs circular cases off-centre along x only and along y "
                       f"only; the reference has {[c.name for c in cases]}")
        if any(not c.circular for c in cases):
            out.append("a 'mapping' case is not circular")
        misfit = {}
        for m in MAPPINGS:
            X, Y = pixel_grids(self.ref.n, m)
            misfit[m] = max([compare_image(c.image("fixed"), models.elliptical_rf(
                X, Y, c.x, c.y, c.sigma, c.sigrat, c.theta))[0] for c in cases] or [math.inf])
        fits = [m for m in MAPPINGS if misfit[m] <= 1]
        if len(fits) != 1:
            best = sorted(misfit.items(), key=lambda kv: kv[1])[:4]
            out.append(f"{len(fits)} of the {len(MAPPINGS)} candidate pixel -> (x, y) mappings "
                       "fit the circular cases (1 expected); the best: " + "; ".join(
                           f"{describe_mapping(m)}: {r:.3g} x the tolerance" for m, r in best))
        return (fits[0] if len(fits) == 1 and not out else None), out, misfit

    # ------------------------------------------------------------------------------ images
    def fixed_images(self, mapping) -> list:
        X, Y = pixel_grids(self.ref.n, mapping)
        out = []
        for c in self.cases("fixed"):
            rf = models.elliptical_rf(X, Y, c.x, c.y, c.sigma, c.sigrat, c.theta)
            ratio, diff = compare_image(c.image("fixed"), rf)
            if ratio > 1:
                got = measured_form(c.image("fixed"), X, Y, c.x, c.y)
                out.append(f"{c.name} ({c.purpose}): AFNI's Gaussian differs from "
                           f"models.elliptical_rf by up to {diff:.3g} of its peak ({ratio:.3g} x "
                           f"the float32 tolerance); AFNI's image measured: s {got['s']:.5g}, "
                           f"ratio {got['ratio']:.5g}, theta {got['theta']:.5g} for sigma "
                           f"{c.sigma:.5g}, sigrat {c.sigrat:.5g}, theta {c.theta:.5g}")
        return out

    def discrimination(self, mapping) -> list:
        """The elliptical cases must tell the port's convention from its neighbours: theta's
        sign, the major axis along y at theta = 0, the image transposed (a misfit far beyond
        the tolerance, 1e3, for at least one case each)."""
        X, Y = pixel_grids(self.ref.n, mapping)
        ellipses = [c for c in self.cases("fixed") if not c.circular]
        alternatives = {"theta negated (a clockwise rotation)": (-1.0, 0.0, False),
                        "the major axis along y at theta = 0": (1.0, math.pi / 2, False),
                        "the image transposed": (1.0, 0.0, True)}
        out = []
        for label, (sign, shift, transposed) in alternatives.items():
            worst = 0.0
            for c in ellipses:
                rf = models.elliptical_rf(X, Y, c.x, c.y, c.sigma, c.sigrat, sign * c.theta + shift)
                img = c.image("fixed").T if transposed else c.image("fixed")
                worst = max(worst, compare_image(img, rf)[0])
            if worst < 1e3:
                out.append(f"no elliptical case tells models.elliptical_rf's convention from "
                           f"{label} (the largest misfit {worst:.3g} x the tolerance)")
        return out

    # ------------------------------------------------------------------------------ time courses
    def time_courses(self, model, mapping, layout, convention=CORRECTED, exact=True) -> list:
        """Each run's time course against the port's stimulus product with the RF of
        ``convention`` (the model's): the shape (one scale, one offset) always; with ``exact``
        (the corrected model) also AFNI's demeaning and unit-sum scale, A * product / RF sum.
        get_afni_model_PRF_6 is given NT and must print NT values; get_afni_model_PRF_6_BAD (no
        NT) prints its own number, NT_BAD on its stimulus of NT_BAD frames, of which the first
        min(NT, that) -- the designed frames -- are compared (:func:`leading_values`)."""
        X, Y = pixel_grids(self.ref.n, mapping)
        op = models.prepare_stim([MatStruct(im=self.frames(layout))], double=True)
        out = []
        for c in self.cases(model):
            s, ratio, theta = convention_parameters(c.sigma, c.sigrat, c.theta, convention)
            rf = models.elliptical_rf(X, Y, c.x, c.y, s, ratio, theta)
            try:
                if model == "fixed":
                    tc, quanta = parse_time_course(c.output(model), self.ref.nt)
                else:
                    tc, quanta, _ = leading_values(c.output(model), self.ref.nt)
            except ValueError as e:
                counted = c.n_values(model)
                out.append(f"{c.name}/{model}: {PROGRAMS[model]}: {e}"
                           + ("" if counted is None else f" (the script counted {counted})"))
                continue
            p = op.response(1, rf)[0][:tc.size]       # the RF times each frame, summed
            total = float(rf.sum())
            with np.errstate(divide="ignore", invalid="ignore"):
                e = np.where(rf > 0, -np.log(rf), 0.0)
            ebar = float((rf * e).sum() / total)
            tol = 4.0 * abs(c.A) * U * (2.0 * ebar + 6.0) + quanta
            if model == "bad" and not exact:
                tol = tol + 2.1e-2 * float(np.abs(tc).max())
            M = np.column_stack([p, np.ones_like(p)])
            (k, offset), *_ = np.linalg.lstsq(M, tc, rcond=None)
            resid = np.abs(tc - (k * p + offset))
            if not np.all(resid <= tol):
                out.append(f"{c.name}/{model}: the time course is not the port's stimulus "
                           f"product up to a scale and an offset (residual {resid.max():.3g}, "
                           f"{(resid / tol).max():.3g} x the tolerance; {tc.size} values "
                           "compared)")
                continue
            if exact and model == "fixed":
                pred = c.A * p / total
                pred = pred - pred.mean()
                if not np.all(np.abs(tc - pred) <= tol):
                    out.append(f"{c.name}/{model}: the shape agrees, the amplitude does not: the "
                               f"scale is {k * total / c.A:.9g} x A / (the RF's sum), the time "
                               f"course's mean {tc.mean():.3g} (AFNI's Gaussian has unit sum and "
                               "its model is demeaned: 1 and 0 expected)")
        return out

    # ------------------------------------------------------------------------------ pre-2018
    @functools.cached_property
    def old(self):
        """``(convention, exact, problems, misfit of each candidate)`` for Conv_PRF_6_BAD's
        images: the one of :data:`CONVENTIONS` whose RF, made by the port at
        :func:`convention_parameters`, is AFNI's image for every case (``exact``: to float32's
        tolerance, else only to the tolerance of a precomputed e^-x table)."""
        if self.bad_skip:
            return None, False, [self.bad_skip], {}
        mapping = self.mapping[0]
        if mapping is None:
            return None, False, ["no pixel -> (x, y) mapping (above)"], {}
        X, Y = pixel_grids(self.ref.n, mapping)
        cases = self.cases("bad")
        if not cases:
            return None, False, ["no run of get_afni_model_PRF_6_BAD succeeded: the pre-2018 "
                                 "model cannot be checked (test_every_afni_run_succeeded names "
                                 "the runs and why)"], {}
        loose, tight = {}, {}
        for conv in CONVENTIONS:
            lw = tw = 0.0 if cases else math.inf
            for c in cases:
                rf = models.elliptical_rf(X, Y, c.x, c.y,
                                          *convention_parameters(c.sigma, c.sigrat, c.theta, conv))
                lw = max(lw, compare_image(c.image("bad"), rf, table=True)[0])
                tw = max(tw, compare_image(c.image("bad"), rf)[0])
            loose[conv], tight[conv] = lw, tw
        fits = [conv for conv in CONVENTIONS if loose[conv] <= 1]
        out = []
        if len(fits) != 1:
            measured = []
            for c in cases:
                if not c.circular:
                    g = measured_form(c.image("bad"), X, Y, c.x, c.y)
                    measured.append(f"{c.name} (sigma {c.sigma:.4g}, sigrat {c.sigrat:.4g}, "
                                    f"theta {c.theta:.4g}): s {g['s']:.4g}, ratio "
                                    f"{g['ratio']:.4g}, theta {g['theta']:.4g}")
            best = sorted(loose.items(), key=lambda kv: kv[1])[:3]
            out.append(f"{len(fits)} of the {len(CONVENTIONS)} candidate conventions fit "
                       "Conv_PRF_6_BAD's images (1 expected); the best: " + "; ".join(
                           f"{conv}: {r:.3g} x the tolerance" for conv, r in best)
                       + ". The ellipses AFNI drew, measured: " + "; ".join(measured))
        conv = fits[0] if len(fits) == 1 else None
        return conv, bool(conv and tight[conv] <= 1), out, loose

    def old_against_reported(self, mapping) -> list:
        """The pre-2018 model's ellipses are NOT the port's at the parameters it reported (a
        misfit beyond 10 x even the loose tolerance for every elliptical case)."""
        X, Y = pixel_grids(self.ref.n, mapping)
        out = []
        for c in self.cases("bad"):
            if c.circular:
                continue
            rf = models.elliptical_rf(X, Y, c.x, c.y, c.sigma, c.sigrat, c.theta)
            ratio, diff = compare_image(c.image("bad"), rf, table=True)
            if ratio < 10:
                out.append(f"{c.name}: Conv_PRF_6_BAD's image is close to the corrected RF of "
                           f"the same parameters ({ratio:.3g} x the tolerance)")
        return out


def all_problems(chk) -> dict:
    """Every check of :class:`Check` on one reference (the self-tests' summary); the marked
    tests run them one by one. Without get_afni_model_PRF_6_BAD the pre-2018 checks are left
    out (``chk.bad_skip`` says why)."""
    out = {"failures": chk.failures(), "consistency": chk.consistency()}
    layout, out["layout"] = chk.layout
    mapping, out["mapping"], _ = chk.mapping
    if mapping is None or layout is None:
        return out
    out["fixed images"] = chk.fixed_images(mapping)
    out["discrimination"] = chk.discrimination(mapping)
    out["fixed time courses"] = chk.time_courses("fixed", mapping, layout)
    if chk.bad_skip:
        return out
    conv, exact, out["pre-2018 convention"], _ = chk.old
    out["pre-2018 vs reported"] = chk.old_against_reported(mapping)
    if conv is not None:
        out["pre-2018 time courses"] = chk.time_courses("bad", mapping, layout, conv, exact)
    return out


# ==============================================================================================
# the suite: AFNI's own output
# ==============================================================================================
@pytest.fixture(scope="module")
def afni():
    return Check(AfniReference.from_sidecar(reference("afniprf6")))


def _need_mapping(afni):
    mapping, problems, _ = afni.mapping
    layout, lproblems = afni.layout
    if mapping is None or layout is None:
        pytest.fail("no pixel -> (x, y) mapping or mask layout (test_the_pixel_to_xy_mapping, "
                    "test_the_reference_is_consistent): " + "; ".join(problems + lproblems))
    return mapping, layout


def _need_bad(afni):
    if afni.bad_skip:
        pytest.skip(afni.bad_skip)


@pytest.mark.matlab_reference("afniprf6")
class TestAgainstAfni:
    def test_every_afni_run_succeeded(self, afni):
        problems = afni.failures()
        assert not problems, ("AFNI runs that failed (the other tests check the rest):\n"
                              + "\n".join(problems))

    def test_the_reference_is_consistent(self, afni):
        layout, problems = afni.layout
        problems = afni.consistency() + problems
        assert not problems, "\n".join(problems)
        assert layout == "identity", (f"AFNI's masks are the stimulus frames {layout}: the "
                                      "stimulus product is computed in AFNI's layout")

    def test_the_pixel_to_xy_mapping(self, afni):
        mapping, problems, _ = afni.mapping
        assert mapping is not None, "\n".join(problems)
        assert mapping == EXPECTED_MAPPING, (
            f"AFNI's pixel -> (x, y) mapping is {describe_mapping(mapping)}, where "
            f"{describe_mapping(EXPECTED_MAPPING)} was expected (model_conv_PRF_6.c's "
            "compute_e_x_grid). The images are AFNI's own: the expectation was wrong -- correct "
            "EXPECTED_MAPPING and docs/differences.md's paragraph 'The AFNI reference (suite "
            "afniprf6)'; the other tests use the mapping found")

    def test_the_gaussian_images_are_the_ports(self, afni):
        mapping, _ = _need_mapping(afni)
        problems = afni.fixed_images(mapping)
        assert not problems, "\n".join(problems)

    def test_the_cases_tell_the_conventions_apart(self, afni):
        mapping, _ = _need_mapping(afni)
        problems = afni.discrimination(mapping)
        assert not problems, "\n".join(problems)

    def test_the_time_courses_are_the_ports(self, afni):
        mapping, layout = _need_mapping(afni)
        problems = afni.time_courses("fixed", mapping, layout)
        assert not problems, "\n".join(problems)

    def test_the_pre_2018_model(self, afni):
        _need_bad(afni)
        mapping, _ = _need_mapping(afni)
        conv, exact, problems, _ = afni.old
        assert conv is not None, "\n".join(problems)
        assert conv == EXPECTED_OLD, (
            f"Conv_PRF_6_BAD is the convention {conv}, where {EXPECTED_OLD} was expected (from "
            "the v1.2 help's description of the fix). The images are AFNI's own: the "
            "expectation was wrong -- correct EXPECTED_OLD and docs/differences.md's paragraph "
            "'The AFNI reference (suite afniprf6)'")
        problems = afni.old_against_reported(mapping)
        assert not problems, "\n".join(problems)

    def test_the_pre_2018_time_courses(self, afni):
        _need_bad(afni)
        mapping, layout = _need_mapping(afni)
        conv, exact, problems, _ = afni.old
        assert conv is not None, "\n".join(problems)
        problems = afni.time_courses("bad", mapping, layout, conv, exact)
        assert not problems, "\n".join(problems)


# ==============================================================================================
# self-tests (not the suite): the script's table and JSON writer, and the checks on fakes
# ==============================================================================================
def _script_text():
    with open(SCRIPT, encoding="utf-8") as f:
        return f.read()


def script_cases() -> list:
    """The script's parameter table (validation/afni_prf6_cases.txt; # lines are comments):
    dicts of strings, as the script passes them to AFNI, the purpose's words joined by single
    spaces (as the script joins them)."""
    rows = []
    with open(CASES_FILE, encoding="utf-8") as f:
        for line in f:
            w = line.split()
            if w and not w[0].startswith("#"):
                rows.append(dict(zip(("name", "role", "A", "x", "y", "sigma", "sigrat", "theta"),
                                     w[:8]), purpose=" ".join(w[8:])))
    return rows


def script_raw_records() -> dict:
    """The script's raw JSON records (stimulus, stimulus_bad, env, programs), as its printf lines
    hold them (stimulus_bad's inside an if: indented)."""
    found = re.findall(r"^\s*printf 'r\\t(\w+)\\t%s\\n' '(\{.*\})' >> records\.tsv$",
                       _script_text(), re.M)
    return dict(found)


def stimulus_frames(n=101):
    """The script's stimulus: its 3dcalc expressions, i and j the pixel indices (frame 0 the
    asymmetric block, 1 blank, 2 the full field, then 8 directions x 10 bar positions)."""
    i, j = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float), indexing="ij")
    frames = [((i >= 70) & (i <= 100) & (j >= 0) & (j <= 15)), np.zeros((n, n), bool),
              np.ones((n, n), bool)]
    for d in range(8):
        cs, sn = math.cos(d * math.pi / 4), math.sin(d * math.pi / 4)
        for k in range(10):
            v = (i - 50) * cs + (j - 50) * sn - (10 * k - 45)
            frames.append((v >= -5.5) & (v <= 5.5))
    return np.stack(frames, axis=2).astype(np.float32)


def afni_gaussian(n, mapping, x0, y0, sigma, sigrat, theta, version="1.2"):
    """A transcription of model_conv_PRF_6.c's compute_e_x_grid with get_ABC (version 1.2) in
    AFNI's arithmetic: float parameters, A B C and the offsets in double, the exponent rounded
    to float, exp in double rounded to float, the grid scaled to unit sum. ``version`` 'old' is
    the pre-2018 form as the v1.2 help describes the fix: R2 on the other terms (the major axis
    along y), and B where 2B belongs. ``mapping``: how the fake's pixels hold x and y (AFNI's
    own: x from i, y from j)."""
    x0, y0, sigma, sigrat, theta = (f32(v) for v in (x0, y0, sigma, sigrat, theta))
    R2 = sigrat * sigrat
    R2S2 = 2 * R2 * sigma * sigma
    C2 = math.cos(theta) * math.cos(theta)
    S2 = math.sin(theta) * math.sin(theta)
    So2 = math.sin(2 * theta)
    B = (1.0 - R2) * So2 / (2.0 * R2S2)
    X, Y = pixel_grids(n, mapping)
    xoff, yoff = X - x0, Y - y0
    if version == "1.2":
        A, C = (C2 + R2 * S2) / R2S2, (S2 + R2 * C2) / R2S2
        ev = A * xoff * xoff + 2 * B * xoff * yoff + C * yoff * yoff
    else:
        A, C = (R2 * C2 + S2) / R2S2, (R2 * S2 + C2) / R2S2
        ev = A * xoff * xoff + B * xoff * yoff + C * yoff * yoff
    ev = ev.astype(np.float32)
    ev[ev < 0] = 0
    expval = np.exp(-ev.astype(np.float64))
    e = expval.astype(np.float32)
    return (e.astype(np.float64) * (1.0 / expval.sum())).astype(np.float32)


#: AFNI 26.3.14's own output (macos_13_ARM_clang; the work Mac, 2026-12-04, version 3 of the
#: script), copied from that run's validation/reference_afniprf6.json -- each stream as the
#: sidecar holds it, its lines joined by newlines --: case c_xpos (A 100, x 0.437, y 0, sigma
#: 0.1, sigrat 1, theta 0) with get_afni_model_PRF_6 83 ...: its stdout, and its stderr ending
#: in the time course, one line 'result: ' and ' %f ' per value, then an empty line
_AFNI26_C_XPOS_VALUES = (
    "-11.673326 -11.673326 88.326675 -11.673326 -11.673326 -11.673326 -11.673326 -11.672379 "
    "-10.524774 26.999495 52.281242 -5.413413 -11.653006 -11.673326 -11.673326 -11.673326 "
    "-11.673298 -11.547728 3.158394 59.134315 9.411896 -11.402596 -11.673230 -11.673326 "
    "-11.673326 -11.668644 -8.824439 40.545025 40.545025 -8.824439 -11.668644 -11.673326 "
    "-11.673326 -11.673230 -11.402596 9.411896 59.134315 3.158394 -11.547728 -11.673298 "
    "-11.673326 -11.673326 -11.673326 -11.653006 -5.413413 52.281242 26.999495 -10.524774 "
    "-11.672379 -11.673326 -11.673326 -11.673326 -11.673326 -11.673230 -11.402596 9.411896 "
    "59.134315 3.158394 -11.547728 -11.673298 -11.673326 -11.673326 -11.673326 -11.673326 "
    "-11.673326 -11.668644 -8.824439 40.545025 40.545025 -8.824439 -11.668644 -11.673326 "
    "-11.673326 -11.673326 -11.673326 -11.673326 -11.673298 -11.547728 3.158394 59.134315 "
    "9.411896 -11.402596 -11.673230 "
)
AFNI26_FIXED = {
    "stdout": "-- have nt = 83",
    "stderr": ("-- PRF: have REF delta.1D\n-- PRF: have stim stim+orig\n-- PRF: debug 0, iter -1\n"
               "-- PRF: results on grid: no\n++ model_conv_PRF_6, version 1.2, 20 Jun, 2018\n"
               "++ writing PRF model curve to gauss_c_xpos_fixed\n\n"
               "   == model_conv_PRF_6, version 1.2, 20 Jun, 2018\n"
               "   x = 0.437, y = 0, sigma = 0.1, sigrat = 1, theta = 0\n\n"
               "++ creating gauss dset (101x101), writing, done\n"
               "-- fill_array from x=0.437000, y=0.000000, s=0.100000\n"
               "   at i=72, j=50, k=0\n   sigrat=1.000000, theta=0.000000, exp=9.548\n"
               "result: " + "".join(f" {w} " for w in _AFNI26_C_XPOS_VALUES.split()) + "\n"),
}
#: ... and get_afni_model_PRF_6_BAD 100 0.437 0 0.1 1 0 on the 83-frame stimulus: no stdout, this
#: stderr, exit status 139 (a segmentation fault) -- the same for all 14 cases
AFNI26_BAD_CRASH = {
    "stdout": "",
    "stderr": ("-- PRF: have REF delta.1D\n-- PRF: have stim stim+orig\n-- PRF: debug 0, iter -1\n"
               "-- PRF: results on grid: no\n++ model_conv_PRF_6_BAD, version 1.3, 21 Jun, 2018\n"
               "** PRF: dset nt = 83, tslen = 144"),
    "status": 139,
}


def afni_time_course(gauss, frames, A, length=None) -> np.ndarray:
    """fill_computed_farray (A * the masked sum of the grid, in float) convolved with the delta
    (a copy) and demeaned (convolve_by_ref), in float32 (printed with C's "%f":
    :func:`program_output`). ``length``: how many values the program holds (None: the stimulus'
    frames, NT as get_afni_model_PRF_6 is given it) -- signal_model fills the first min(length,
    frames), the rest stays 0, convolve_by_ref demeans all ``length`` (model_conv_PRF_6.c):
    get_afni_model_PRF_6_BAD, which takes no NT, holds :data:`NT_BAD` values -- on its stimulus
    of the designed frames and blank ones, whose values are 0 as well."""
    nt = frames.shape[2]
    length = nt if length is None else int(length)
    sums = np.array([gauss.astype(np.float64)[frames[:, :, t] != 0].sum()
                     for t in range(min(nt, length))])
    ts = np.zeros(length, np.float32)
    ts[:sums.size] = (np.float64(np.float32(float(A))) * sums).astype(np.float32)
    return (ts.astype(np.float64) - ts.astype(np.float64).sum() / ts.size).astype(np.float32)


#: the forms a model program's output may take (:func:`program_output`); the tests' reader and
#: the sidecar's writer read each one
OUTPUT_FORMS = ("afni26", "result on stdout", "wrapped result", "one per line", "index lines",
                "one line")


def program_output(values, model, run, *, form="afni26", n=101):
    """``(stdout, stderr)`` of a model program that printed ``values`` (C's "%f"), in one of
    :data:`OUTPUT_FORMS`: 'afni26' as AFNI 26.3.14 prints (:data:`AFNI26_FIXED`): stdout
    '-- have nt = N' (get_afni_model_PRF_6; what get_afni_model_PRF_6_BAD prints there is not
    known -- nothing here, as the stand-in's), stderr the model's messages, then 'result: ' and
    ' %f ' per value on one line, then an empty one; 'result on stdout' that line on stdout;
    'wrapped result' on stderr, ten values per line, then a message; and without a 'result:'
    line, on stdout: 'one per line' ("%f\\n"), 'index lines' ("k %f\\n", k from 0), 'one line' (a
    message, then the values on one line)."""
    words = [f"{v:f}" for v in values]
    stim = "stim+orig" if model == "fixed" else "stim_bad+orig"
    msgs = (f"-- PRF: have REF delta.1D\n-- PRF: have stim {stim}\n-- PRF: debug 0, iter -1\n"
            f"-- PRF: results on grid: no\n{MODEL_VERSIONS[model]}\n"
            f"++ writing PRF model curve to gauss_{run}\n"
            f"++ creating gauss dset ({n}x{n}), writing, done\n")
    have = f"-- have nt = {len(words)}\n" if model == "fixed" else ""
    result = "result: " + "".join(f" {w} " for w in words) + "\n\n"
    if form == "afni26":
        return have, msgs + result
    if form == "result on stdout":
        return have + result, msgs
    if form == "wrapped result":
        rows = [" ".join(words[k:k + 10]) for k in range(0, len(words), 10)]
        return have, msgs + "result: " + "\n".join(rows) + "\n++ done\n"
    if form == "one per line":
        return have + "".join(f"{w}\n" for w in words), msgs
    if form == "index lines":
        return have + "".join(f"{k} {w}\n" for k, w in enumerate(words)), msgs
    if form == "one line":
        return have + "++ the model's time course:\n" + " ".join(words) + "\n", msgs
    raise ValueError(f"unknown output form {form!r}")


def make_fake_reference(root, *, mapping=("-i", "+j", "centres"), theta_sign=1.0,
                        theta_shift=0.0, transpose_ellipses=False, transpose_all=False,
                        old_version="old", fail=(), bad=True, bad_length=NT_BAD,
                        output_form="afni26"):
    """A fake reference in the script's exact format, in ``root``/validation: the NIfTI as
    3dTcat writes it (float32, n x n x 1 x N: the stimulus frames, then each run's Gauss file:
    Gaussian, first mask) and the sidecar made by the script's own awk program
    (validation/afni_prf6_sidecar.awk) from the records the script writes, the programs' output
    in ``output_form`` (:func:`program_output`; AFNI 26's by default). The fake AFNI computes
    the corrected model with :func:`afni_gaussian` --
    theta multiplied by ``theta_sign`` plus ``theta_shift`` to break it --, the pre-2018 one with
    ``old_version`` ('1.2': as if the pre-2018 model were the corrected one), its time courses
    ``bad_length`` values long (:data:`NT_BAD`, as on the script's stimulus for it, by default;
    others to prove the comparison); ``bad`` False: get_afni_model_PRF_6_BAD not on the PATH
    (the script then leaves its runs out); runs named in ``fail`` ('name/model') fail. Returns
    the NIfTI's path."""
    awk = shutil.which("awk")
    if awk is None:
        pytest.skip("awk not found: the script's JSON writer cannot run here")
    work, vdir = os.path.join(root, "work"), os.path.join(root, "validation")
    os.makedirs(work)
    os.makedirs(vdir)
    n, cases = 101, script_cases()
    frames = stimulus_frames(n)
    nt = frames.shape[2]
    raw = script_raw_records()

    def write(name, text):
        with open(os.path.join(work, name), "w", encoding="utf-8") as f:
            f.write(text)
    write("afni_ver.txt", "Precompiled binary fake: Dec  3 2026 (Version AFNI_26.9.99 'Fake')\n")
    write("uname.txt", "Darwin fake 27.2.0 arm64\n")
    rec = ["r\tformat\t1", "s\tsuite\tafniprf6", "s\tscript\tafni_prf6_check.sh",
           "r\tscript_version\t4", "r\targuments\t[]", "s\tdate\t2026-12-03 12:00:00",
           "s\tutc_offset\t-0500", "s\tplatform\tDarwin arm64", "f\tuname\tuname.txt",
           "f\tafni_version\tafni_ver.txt", "r\tmrpytools_commit\tnull",
           "r\tmrpytools_modified\tnull"]
    if bad:
        rec += ["r\tbad_available\ttrue", "r\tbad_missing\tnull"]
    else:
        rec += ["r\tbad_available\tfalse", "s\tbad_missing\tget_afni_model_PRF_6_BAD was not on "
                "the PATH (a cmake build of AFNI may not make it)"]
    rec += [f"r\tnx\t{n}", f"r\tny\t{n}", f"r\tnt\t{nt}", f"r\tstim_volumes\t[0, {nt}]"]
    rec += [f"r\tstimulus\t{raw['stimulus']}",
            f"r\tstimulus_bad\t{raw['stimulus_bad'] if bad else 'null'}"]
    rec += [f"r\t{k}\t{raw[k]}" for k in ("env", "programs")]
    vols = [frames[:, :, t] for t in range(nt)]
    for c in cases:
        rec.append("case\t" + "\t".join(c[k] for k in ("name", "role", "A", "x", "y", "sigma",
                                                       "sigrat", "theta", "purpose")))
        for model in (MODELS if bad else ("fixed",)):
            run = f"{c['name']}_{model}"
            theta = float(c["theta"])
            if model == "fixed":
                g = afni_gaussian(n, mapping, c["x"], c["y"], c["sigma"], c["sigrat"],
                                  theta_sign * theta + theta_shift)
                args = f"{nt} " + " ".join(c[k] for k in ("A", "x", "y", "sigma", "sigrat",
                                                          "theta"))
            else:
                g = afni_gaussian(n, mapping, c["x"], c["y"], c["sigma"], c["sigrat"], theta,
                                  version=old_version)
                args = " ".join(c[k] for k in ("A", "x", "y", "sigma", "sigrat", "theta"))
            mask = frames[:, :, 0]
            if transpose_ellipses and model == "fixed" and float(c["sigrat"]) != 1:
                g = g.T.copy()
            if f"{c['name']}/{model}" in fail:
                write(f"tc_{run}.txt", "")
                write(f"err_{run}.txt", "** FATAL ERROR: a fake failure\n")
                rec.append(f"run\t{model}\t{PROGRAMS[model]}\t0\t1\tnull\tnull\ttc_{run}.txt\t"
                           f"err_{run}.txt\t{args}")
                continue
            values = afni_time_course(g, frames, c["A"], bad_length if model == "bad" else None)
            stdout, stderr = program_output(values, model, run, form=output_form, n=n)
            write(f"tc_{run}.txt", stdout)
            write(f"err_{run}.txt", stderr)
            rec.append(f"run\t{model}\t{PROGRAMS[model]}\t1\t0\t{len(vols)}\t2\ttc_{run}.txt\t"
                       f"err_{run}.txt\t{args}")
            vols += [g, mask]
    write("model_version_fixed.txt", MODEL_VERSIONS["fixed"] + "\n")
    rec.append("f\tmodel_version\tmodel_version_fixed.txt")
    if bad:
        write("model_version_bad.txt", MODEL_VERSIONS["bad"] + "\n")
        rec.append("f\tmodel_version_bad\tmodel_version_bad.txt")
    else:
        rec.append("r\tmodel_version_bad\tnull")
    data = np.stack(vols, axis=2).astype(np.float32)
    if transpose_all:
        data = np.ascontiguousarray(data.transpose(1, 0, 2))
    nii = os.path.join(vdir, "reference_afniprf6.nii")
    nifti.write_nifti(nii, data[:, :, None, :])
    with open(nii, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    rec += [f"r\tn_volumes\t{data.shape[2]}", "s\tnifti\treference_afniprf6.nii",
            f"s\tnifti_sha256\t{sha}"]
    write("records.tsv", "\n".join(rec) + "\n")
    p = subprocess.run([awk, "-f", SIDECAR_AWK, "records.tsv"], cwd=work,
                       env=dict(os.environ, LC_ALL="C"), capture_output=True, text=True,
                       timeout=60)
    assert p.returncode == 0 and p.stdout, p.stderr
    with open(os.path.join(vdir, "reference_afniprf6.json"), "w", encoding="utf-8") as f:
        f.write(p.stdout)
    return nii


def load_fake(nii) -> Check:
    return Check(AfniReference.from_sidecar(R.read_sidecar_reference(SUITE, nii)))


def _flat(problems) -> list:
    return [f"{k}: {p}" for k, v in problems.items() for p in v]


def test_the_scripts_table_is_valid():
    """The script's table: valid AFNI parameters (sigma in (0, 1], sigrat >= 1, theta in
    [-pi/2, pi/2), x and y in [-1, 1]; AFNI's model returns zeros for an invalid one), unique
    names, the design the checks need (circular 'mapping' cases along x only and y only,
    ellipses at theta 0, +-pi/4, near pi/2, small and large sigma, AFNI's own example), and
    its raw JSON records parse."""
    cases = script_cases()
    names = [c["name"] for c in cases]
    assert len(names) == len(set(names)) == 14, names
    for c in cases:
        A, x, y, s, r, t = (float(c[k]) for k in ("A", "x", "y", "sigma", "sigrat", "theta"))
        assert c["role"] in ("mapping", "circle", "ellipse"), c
        assert 0 < s <= 1 and r >= 1 and -math.pi / 2 <= t < math.pi / 2, c
        assert abs(x) <= 1 and abs(y) <= 1 and A != 0 and c["purpose"], c
        assert re.fullmatch(r"[A-Za-z0-9 .,:=+/_-]+", c["purpose"]), c   # (plain text)
        assert all(re.fullmatch(r"-?\d+(\.\d+)?", c[k]) for k in ("A", "x", "y", "sigma",
                                                                 "sigrat", "theta")), c
        assert (c["role"] == "ellipse") == (r != 1), c
    mapping = [c for c in cases if c["role"] == "mapping"]
    assert any(float(c["y"]) == 0 and float(c["x"]) > 0 for c in mapping)
    assert any(float(c["y"]) == 0 and float(c["x"]) < 0 for c in mapping)
    assert any(float(c["x"]) == 0 and float(c["y"]) > 0 for c in mapping)
    assert any(float(c["x"]) == 0 and float(c["y"]) < 0 for c in mapping)
    thetas = {round(float(c["theta"]), 4) for c in cases if c["role"] == "ellipse"}
    assert {0.0, 0.7854, -0.7854, 1.5} <= thetas
    afni = [c for c in cases if c["name"] == "afni_help"]
    assert [afni[0][k] for k in ("A", "x", "y", "sigma", "sigrat", "theta")] == \
        ["2", "0.2", "0.5", "0.05", "5", "0.3927"]
    raw = script_raw_records()
    assert sorted(raw) == ["env", "programs", "stimulus", "stimulus_bad"]
    for v in raw.values():
        json.loads(v)
    # get_afni_model_PRF_6_BAD's stimulus: the script's 83 frames, then blank ones, NT_BAD in all
    stim, stim_bad = json.loads(raw["stimulus"]), json.loads(raw["stimulus_bad"])
    nt = sum(f["count"] for f in stim["frames"])
    assert nt == stimulus_frames().shape[2] == 83 and stim_bad["frames"] == NT_BAD
    assert [(p["first"], p["count"]) for p in stim_bad["parts"]] == [(0, nt), (nt, NT_BAD - nt)]
    assert f"jRandomDataset:101,101,1,{NT_BAD - nt} " in stim_bad["made_with"]
    assert re.search(r"^nt_bad=144$", _script_text(), re.M) and NT_BAD == 144


def test_the_parameter_conversions():
    """quadratic_form / port_parameters: the corrected convention comes back as given; the
    old one at theta = 0 is the ellipse turned by 90 degrees, at pi/4 the same axis with the
    cross term halved."""
    for sigma, sigrat, theta in ((0.07, 3.0, 0.7853981633974483), (0.1, 2.0, 1.5),
                                 (0.05, 5.0, -0.3927), (0.2, 1.3, 0.0)):
        s, r, t = convention_parameters(sigma, sigrat, theta, CORRECTED)
        assert abs(s - sigma) < 1e-12 and abs(r - sigrat) < 1e-12 and abs(t - theta) < 1e-12
    s, r, t = convention_parameters(0.08, 2.5, 0.0, EXPECTED_OLD)
    assert abs(s - 0.08) < 1e-12 and abs(r - 2.5) < 1e-12 and abs(abs(t) - math.pi / 2) < 1e-12
    s, r, t = convention_parameters(0.07, 3.0, math.pi / 4, EXPECTED_OLD)
    assert abs(t - math.pi / 4) < 1e-12 and 1 < r < 3 and s > 0.07
    # the transcription of AFNI's get_ABC is the corrected convention's form, and the port's RF
    X, Y = pixel_grids(101, EXPECTED_MAPPING)
    for c in script_cases():
        g = afni_gaussian(101, EXPECTED_MAPPING, c["x"], c["y"], c["sigma"], c["sigrat"],
                          c["theta"])
        rf = models.elliptical_rf(X, Y, f32(c["x"]), f32(c["y"]), f32(c["sigma"]),
                                  f32(c["sigrat"]), f32(c["theta"]))
        assert compare_image(g, rf)[0] <= 1, c["name"]


def _record_keys(lines) -> set:
    return {m.group(2) for m in (re.match(r"([rsf])\t(\w+)\t", x) for x in lines) if m}


def test_the_fake_writes_the_scripts_records(tmp_path):
    """The fakes are in the script's format: the sidecar's top-level fields are the ones the
    script's printf lines write (with and without get_afni_model_PRF_6_BAD), and the parsing of
    a time course accepts what the programs print."""
    keys = set(re.findall(r"^\s*printf '[rsf]\\t(\w+)\\t", _script_text(), re.M))
    for bad in (True, False):
        root = tmp_path / f"bad{bad}"
        meta = R.read_sidecar_reference(SUITE, make_fake_reference(str(root), bad=bad)).meta
        assert set(meta) - {"cases", "failed", "n_cases"} == keys, \
            sorted(set(meta).symmetric_difference(keys | {"cases", "failed", "n_cases"}))
        assert (meta["stimulus_bad"] is None) is not bad and meta["script_version"] == 4
    tc, q = parse_values("1.500000\n-0.250000\n2e-05\n")
    assert tc.tolist() == [1.5, -0.25, 2e-05] and q.tolist() == [1e-6, 1e-6, 1e-5]
    assert parse_values("0 1.5\n1 2.5\n2 3.5\n")[0].tolist() == [1.5, 2.5, 3.5]
    assert parse_values("++ a note\n1.5 2.5 3.5\n")[0].tolist() == [1.5, 2.5, 3.5]
    # AFNI 26: '-- have nt = N' on stdout, the values on stderr after 'result:'
    assert result_text("-- have nt = 3", "-- PRF: a note\nresult:  1.5  2.5  -inf \n\n") == \
        "1.5 2.5 -inf"
    assert result_text("", "result: 1 2\n3 4\n++ done\n5\n") == "1 2 3 4"
    with pytest.raises(ValueError, match="cannot read"):
        parse_values("-- have nt = 3")
    with pytest.raises(ValueError, match="cannot read 4 values .*3 values"):
        parse_time_course("1\n2\n3\n", 4)
    with pytest.raises(ValueError, match="printed 3 values: at least 13"):
        leading_values("1\n2\n3\n", 83)
    assert leading_values("".join(f"{k}\n" for k in range(NT_BAD)), 83)[2] == NT_BAD
    assert leading_values("".join(f"{k}\n" for k in range(NT_BAD)), 83)[0].tolist() == \
        list(range(83))
    assert leading_values("".join(f"{k}\n" for k in range(50)), 83)[0].size == 50


def test_the_scripts_json_writer(tmp_path):
    """The sidecar a fake run makes with the script's own awk program
    (validation/afni_prf6_sidecar.awk) is valid JSON with everything the checks read -- each
    run's n_values counted from its output --; the reader of the suite takes it (with the NIfTI)
    as it is."""
    nii = make_fake_reference(str(tmp_path), fail=("e_t0/bad",))
    ref = R.read_sidecar_reference(SUITE, nii)
    meta = ref.meta
    assert meta["format"] == 1 and meta["suite"] == "afniprf6" and meta["nt"] == 83
    assert meta["script"] == SUITE.script and meta["arguments"] == []
    assert meta["afni_version"].endswith("(Version AFNI_26.9.99 'Fake')")
    assert meta["nifti_sha256"] == ref.sha256 and meta["failed"] == ["e_t0/bad"]
    assert meta["bad_available"] is True and meta["bad_missing"] is None
    assert [c["name"] for c in meta["cases"]] == [c["name"] for c in script_cases()]
    c = meta["cases"][0]
    assert c["fixed"]["ok"] is True and c["fixed"]["first_volume"] == 83
    assert c["fixed"]["stdout"] == "-- have nt = 83" and "\"" not in c["fixed"]["stderr"]
    assert c["fixed"]["stderr"].splitlines()[-1].startswith("result:  ")
    assert c["fixed"]["n_values"] == 83 and c["bad"]["n_values"] == NT_BAD
    bad = [x for x in meta["cases"] if x["name"] == "e_t0"][0]["bad"]
    assert bad["ok"] is False and bad["first_volume"] is None and "FATAL" in bad["stderr"]
    assert bad["n_values"] == 0
    rec = R.file_record(nii, suite=SUITE)
    assert rec["afni_version"].startswith("Precompiled binary fake") and \
        rec["failed"] == ["e_t0/bad"]
    chk = load_fake(nii)
    assert [p for p in chk.failures()] and "e_t0/bad" in chk.failures()[0]


@pytest.mark.parametrize("form", OUTPUT_FORMS)
def test_the_json_writer_counts_what_the_tests_read(tmp_path, form):
    """Every form a model program may print its time course in (:func:`program_output`: AFNI
    26's, the 'result:' line on stdout or wrapped over lines, and without it one value per line,
    'index value' lines or one line of values): the sidecar's n_values, counted by
    validation/afni_prf6_sidecar.awk, is the number of values the tests read (result_text,
    parse_values) -- 83 for get_afni_model_PRF_6, NT_BAD for get_afni_model_PRF_6_BAD -- and
    the tests read the same values from every form."""
    chk = load_fake(make_fake_reference(str(tmp_path / "form"), mapping=EXPECTED_MAPPING,
                                        output_form=form))
    base = load_fake(make_fake_reference(str(tmp_path / "base"), mapping=EXPECTED_MAPPING))
    for c, b in zip(chk.ref.cases, base.ref.cases, strict=True):
        for m, nt in (("fixed", 83), ("bad", NT_BAD)):
            values = parse_values(c.output(m))[0]
            assert c.n_values(m) == values.size == nt, (c.name, m, c.n_values(m), values.size)
            assert np.array_equal(values, parse_values(b.output(m))[0]), (c.name, m)
    if form == "afni26":     # the stdout alone holds no time course (AFNI 26: the old reader's)
        with pytest.raises(ValueError, match="cannot read"):
            parse_values(chk.ref.cases[0].stdout("fixed"))


def test_the_readers_on_afni_26s_own_output(tmp_path):
    """AFNI 26.3.14's own output (:data:`AFNI26_FIXED`, :data:`AFNI26_BAD_CRASH`): the tests
    read get_afni_model_PRF_6's 83 values from its stderr's 'result:' line (none from its stdout
    alone: the reader's failure of 2026-12-04), the sidecar's writer counts 83 -- and 0 for
    get_afni_model_PRF_6_BAD's crash --, the fakes print AFNI 26's numbers (to the last digit,
    give or take one: AFNI's exp and numpy's may differ in a float's last bit), and a crash on a
    stimulus too short is explained."""
    tc, _ = parse_time_course(result_text(AFNI26_FIXED["stdout"], AFNI26_FIXED["stderr"]), 83)
    with pytest.raises(ValueError):
        parse_time_course(AFNI26_FIXED["stdout"], 83)
    case = [c for c in script_cases() if c["name"] == "c_xpos"][0]
    mine = afni_time_course(afni_gaussian(101, EXPECTED_MAPPING, case["x"], case["y"],
                                          case["sigma"], case["sigrat"], case["theta"]),
                            stimulus_frames(), case["A"])
    assert np.abs(np.array([float(f"{v:f}") for v in mine]) - tc).max() <= 1.5e-6
    awk = shutil.which("awk")
    if awk is None:
        pytest.skip("awk not found: the script's JSON writer cannot run here")
    rec = ["r\tformat\t1", "case\tc_xpos\tmapping\t100\t0.437\t0\t0.1\t1\t0\tAFNI 26.3.14"]
    for model, run in (("fixed", AFNI26_FIXED), ("bad", AFNI26_BAD_CRASH)):
        for kind, name in (("stdout", f"tc_{model}.txt"), ("stderr", f"err_{model}.txt")):
            (tmp_path / name).write_text(run[kind] + ("\n" if run[kind] else ""))
        rec.append(f"run\t{model}\t{PROGRAMS[model]}\t{int(model == 'fixed')}\t"
                   f"{run.get('status', 0)}\tnull\tnull\ttc_{model}.txt\terr_{model}.txt\t-")
    (tmp_path / "records.tsv").write_text("\n".join(rec) + "\n")
    p = subprocess.run([awk, "-f", SIDECAR_AWK, "records.tsv"], cwd=tmp_path,
                       env=dict(os.environ, LC_ALL="C"), capture_output=True, text=True,
                       timeout=60)
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout)["cases"][0]
    assert (out["fixed"]["n_values"], out["bad"]["n_values"]) == (83, 0)
    assert (out["fixed"]["stdout"], out["fixed"]["stderr"]) == \
        (AFNI26_FIXED["stdout"], AFNI26_FIXED["stderr"])
    ref = AfniReference(np.zeros((101, 101, 83)), {
        "format": 1, "nx": 101, "ny": 101, "nt": 83, "stim_volumes": [0, 83], "cases": [],
        "script_version": 3})
    assert Check(ref).short_stimulus(AFNI26_BAD_CRASH) == (
        " -- AFNI's model needs a stimulus of at least 144 frames, it was given 83 (version 3 of "
        "the script gave get_afni_model_PRF_6_BAD the 83-frame stimulus; version 4 gives it 144 "
        "frames: run sh validation/afni_prf6_check.sh again)")
    assert Check(ref).short_stimulus(AFNI26_FIXED) == ""


def suite_outcomes(chk) -> dict:
    """Each test method of :class:`TestAgainstAfni` run on ``chk`` (as the fixture would give
    it): 'passed', 'skipped: <reason>' or 'failed: <message>'."""
    out = {}
    t = TestAgainstAfni()
    for name in sorted(n for n in vars(TestAgainstAfni) if n.startswith("test_")):
        try:
            getattr(t, name)(chk)
            out[name] = "passed"
        except pytest.skip.Exception as e:
            out[name] = f"skipped: {e}"
        except (AssertionError, pytest.fail.Exception) as e:
            out[name] = f"failed: {e}"
    return out


@pytest.mark.parametrize("bad_length", [NT_BAD, 83, 50])
def test_the_checks_pass_on_a_fake_reference(tmp_path, bad_length):
    """A fake AFNI with x from the flipped first index: the mapping is found, every image and
    time course agrees with the port, the pre-2018 model is found to be EXPECTED_OLD -- with
    get_afni_model_PRF_6_BAD printing more values than the stimulus' 83 frames (NT_BAD, as on
    the script's stimulus for it), as many, or fewer (its first 83, or all 50, compared) -- and
    every test of the suite passes on it but test_the_pixel_to_xy_mapping (the fake's x runs
    along -i: not the expected mapping)."""
    chk = load_fake(make_fake_reference(str(tmp_path), bad_length=bad_length))
    problems = all_problems(chk)
    assert not _flat(problems), "\n".join(_flat(problems))
    assert chk.mapping[0] == ("-i", "+j", "centres") and chk.layout[0] == "identity"
    conv, exact, _, misfit = chk.old
    assert conv == EXPECTED_OLD and exact and chk.bad_skip is None
    assert {c.n_values("bad") for c in chk.ref.cases} == {bad_length}
    # the candidates are far apart: the runner-up misfits by orders of magnitude
    runner_up = sorted(v for m, v in chk.mapping[2].items() if m != chk.mapping[0])[0]
    assert runner_up > 1e3, runner_up
    assert sorted(v for k, v in misfit.items() if k != conv)[0] > 10
    outcomes = suite_outcomes(chk)
    assert outcomes.pop("test_the_pixel_to_xy_mapping").startswith(
        "failed: AFNI's pixel -> (x, y) mapping is x = 1 - 2i/(n-1), y = -1 + 2j/(n-1), where")
    assert set(outcomes.values()) == {"passed"}, outcomes


def test_the_suite_passes_on_a_fake_with_the_expected_mapping(tmp_path):
    """A fake AFNI with the expected mapping (x from i, y from j): every test of the suite
    passes on it."""
    chk = load_fake(make_fake_reference(str(tmp_path), mapping=EXPECTED_MAPPING))
    outcomes = suite_outcomes(chk)
    assert set(outcomes.values()) == {"passed"} and len(outcomes) == 8, outcomes


def test_the_checks_without_get_afni_model_PRF_6_BAD(tmp_path):
    """get_afni_model_PRF_6_BAD not on the PATH (a cmake build of AFNI): the script leaves its
    runs out and says so in the sidecar; no run counts as failed, the v1.2 model's tests pass,
    the two of the pre-2018 model skip with that reason."""
    chk = load_fake(make_fake_reference(str(tmp_path), mapping=EXPECTED_MAPPING, bad=False))
    assert chk.ref.meta["bad_available"] is False and chk.ref.meta["model_version_bad"] is None
    assert all("bad" not in c for c in chk.ref.meta["cases"]) and chk.ref.meta["failed"] == []
    problems = all_problems(chk)
    assert not _flat(problems), "\n".join(_flat(problems))
    assert "pre-2018 convention" not in problems
    assert chk.bad_skip.startswith("get_afni_model_PRF_6_BAD was not on the PATH (a cmake build")
    outcomes = suite_outcomes(chk)
    skipped = {k: v for k, v in outcomes.items() if v != "passed"}
    assert sorted(skipped) == ["test_the_pre_2018_model", "test_the_pre_2018_time_courses"]
    assert all(v == f"skipped: {chk.bad_skip}" for v in skipped.values()), skipped


def test_the_checks_fail_readably_when_bad_prints_too_few_values(tmp_path):
    """get_afni_model_PRF_6_BAD printing fewer values than any comparison needs: its time-course
    test fails, saying how many it printed and what the script counted; the rest passes."""
    chk = load_fake(make_fake_reference(str(tmp_path), mapping=EXPECTED_MAPPING, bad_length=5))
    problems = all_problems(chk)
    assert len(problems["pre-2018 time courses"]) == 14
    assert problems["pre-2018 time courses"][0].startswith(
        "c_xpos/bad: get_afni_model_PRF_6_BAD: the program printed 5 values: at least 13 are "
        "needed (the stimulus has 83 frames;")
    assert problems["pre-2018 time courses"][0].endswith("(the script counted 5)")
    assert not _flat({k: v for k, v in problems.items() if k != "pre-2018 time courses"})
    outcomes = suite_outcomes(chk)
    assert outcomes.pop("test_the_pre_2018_time_courses").startswith("failed: c_xpos/bad")
    assert set(outcomes.values()) == {"passed"}, outcomes


def test_the_checks_pass_on_a_consistently_transposed_fake(tmp_path):
    """Every volume transposed (stimulus, Gaussians, masks: another storage order, the same
    model): the inference absorbs it -- x from j, y from i -- and everything agrees."""
    chk = load_fake(make_fake_reference(str(tmp_path), mapping=EXPECTED_MAPPING,
                                        transpose_all=True))
    problems = all_problems(chk)
    assert not _flat(problems), "\n".join(_flat(problems))
    assert chk.mapping[0] == ("+j", "+i", "centres") and chk.layout[0] == "identity"


@pytest.mark.parametrize("broken", ["theta negated", "ratio along y", "ellipses transposed"])
def test_the_checks_fail_on_a_broken_fake(tmp_path, broken):
    """A fake AFNI whose corrected model has the wrong sign of theta, the ratio along the other
    axis or its elliptical images transposed: the circular cases still give the mapping, the
    elliptical images (and their time courses) fail -- and so do the suite's tests of them."""
    kw = {"theta negated": dict(theta_sign=-1.0),
          "ratio along y": dict(theta_shift=math.pi / 2),
          "ellipses transposed": dict(transpose_ellipses=True)}[broken]
    chk = load_fake(make_fake_reference(str(tmp_path), **kw))
    problems = all_problems(chk)
    assert chk.mapping[0] == ("-i", "+j", "centres") and not problems["mapping"]
    failed = {p.split(" ")[0] for p in problems["fixed images"]}
    expected = {c.name for c in chk.ref.cases if not c.circular
                and (c.theta != 0 or broken != "theta negated")}
    assert failed == expected, (sorted(failed), sorted(expected))
    assert problems["fixed time courses"], "the time courses should fail too"
    assert not problems["pre-2018 convention"], problems["pre-2018 convention"]
    outcomes = suite_outcomes(chk)
    assert outcomes["test_the_gaussian_images_are_the_ports"].startswith("failed:")
    assert outcomes["test_the_time_courses_are_the_ports"].startswith("failed:")
    assert outcomes["test_the_pre_2018_model"] == "passed"


def test_the_pre_2018_check_rejects_a_pre_2018_model_of_the_corrected_convention(tmp_path):
    """If Conv_PRF_6_BAD drew the corrected ellipse, the check finds CORRECTED (not
    EXPECTED_OLD), and the 'not the reported parameters' check fails."""
    chk = load_fake(make_fake_reference(str(tmp_path), old_version="1.2"))
    conv, exact, problems, _ = chk.old
    assert conv == CORRECTED and exact, problems
    assert chk.old_against_reported(chk.mapping[0])
    assert suite_outcomes(chk)["test_the_pre_2018_model"].startswith(
        "failed: Conv_PRF_6_BAD is the convention ('x', 'ccw', '2B'), where ('y', 'cw', 'B') "
        "was expected")


# ==============================================================================================
# the script itself, run with stand-in AFNI programs (no AFNI, no git)
# ==============================================================================================
#: where the script's own tools come from in these runs: the system's folders (sh, awk, grep,
#: mktemp, ...: on a Mac its /bin/sh and BSD tools, those the user's run uses) -- not the
#: caller's PATH, which may hold AFNI's folder: only the stand-ins answer to AFNI's names
SYSTEM_PATH = "/usr/bin:/bin:/usr/sbin:/sbin"
STANDIN_PROGRAMS = ("3dcalc", "3dTcat", "3dinfo", "afni", "get_afni_model_PRF_6",
                    "get_afni_model_PRF_6_BAD", "git")
#: the commit the stand-in git reports (git itself never runs here)
STANDIN_COMMIT = "0123456789abcdef0123456789abcdef01234567"
#: the stand-in programs, one Python file run by a sh wrapper per program name
STANDIN_SOURCE = r'''"""Stand-ins for the AFNI programs validation/afni_prf6_check.sh runs
(written into a test folder by tests/test_prf_elliptical_afni.py; no AFNI needed).

Each program name on the PATH is a sh wrapper that runs this file with its own name first. They
do what the script relies on: exit statuses; the files they create (-prefix NAME: NAME+orig.HEAD,
here a JSON header, and NAME+orig.BRIK, float32 in Fortran order; a prefix ending in .nii: a real
NIfTI, written with mrpytools.io.nifti from MRPY_STANDIN_SRC); what they print (3dinfo -nt/-nv
the count, NO-DSET for a missing dataset; afni -ver one line). 3dcalc evaluates the script's
expressions (within, cos, sin, PI, i j k l, a) on its grid. The model programs check the AFNI
environment the script must set (get_afni_model_PRF_6 its stimulus stim+orig; its _BAD may have
another), draw the documented ellipse in AFNI's arithmetic (model_conv_PRF_6.c's get_ABC and
compute_e_x_grid, version 1.2; the pre-2018 model as the v1.2 help describes the fix) with x from
the first pixel index and y from the second, -1 + 2k/(n-1), write the Gauss file
AFNI_MODEL_PRF_GAUSS_FILE names (the Gaussian, the first stimulus mask) and print A times the
Gaussian summed over each frame's mask, demeaned -- as AFNI 26.3.14 prints (the user's run of
2026-12-04): on stderr the model's messages, then the values on one line 'result: ' with ' %f '
per value, then an empty line; on stdout get_afni_model_PRF_6 '-- have nt = NT' and
get_afni_model_PRF_6_BAD nothing (what AFNI's prints there on success is not known: it never got
that far; nothing is the case a check of the stdout alone would miss). Their time series is NT
long (get_afni_model_PRF_6's argument) or 144 (get_afni_model_PRF_6_BAD: no NT), and a stimulus
of fewer frames ends them as it ended AFNI's: '** PRF: dset nt = N, tslen = M' and exit status
139 (a crash: reset_stim_aperture_dset refuses the stimulus and the model goes on without it);
get_afni_model_PRF_6_BAD also ends so unless its stimulus has exactly 144 frames (the script's
design; AFNI would take the first 144 of more). config.json beside this file: runs that fail,
write no Gauss file, print no time course (nor a stdout) or block until a signal; 3dcalc and
3dTcat prefixes that fail; what 3dinfo prints for a dataset; git's answers (git_commit null: git
fails). Every call is appended to calls.jsonl beside this file, and the stimulus each model run
read (its name, frames and the SHA-256 of its 0/1 masks) to stims.jsonl.
"""
import hashlib
import json
import math
import os
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
VERSION = "++ {prog}: AFNI version=AFNI_26.9.99 (stand-in) [64-bit]"
AFNI_VER = "Precompiled binary stand-in: Dec  3 2026 (Version AFNI_26.9.99 'Stand-in')"
#: the models' version lines (AFNI 26.3.14's)
MODEL_VERSION = {False: "++ model_conv_PRF_6, version 1.2, 20 Jun, 2018",
                 True: "++ model_conv_PRF_6_BAD, version 1.3, 21 Jun, 2018"}
#: get_afni_model_PRF_6_BAD's time series (it takes no NT)
TSLEN_BAD = 144
ENV = {"AFNI_DONT_LOGFILE": "YES", "AFNI_COMPRESSOR": "NONE", "AFNI_AUTOGZIP": "NO",
       "AFNI_VERSION_CHECK": "NO", "AFNI_MODEL_DEBUG": "0", "AFNI_MODEL_DITER": "-1",
       "AFNI_MODEL_HELP_ALL": "NO", "AFNI_MODEL_HELP_CONV_PRF_6": "NO",
       "AFNI_MODEL_HELP_CONV_PRF_6_BAD": "NO", "AFNI_CONVMODEL_REF": "delta.1D",
       "AFNI_MODEL_PRF_STIM_DSET": "stim+orig", "AFNI_MODEL_PRF_ON_GRID": "NO",
       "AFNI_MODEL_PRF_PRECOMPUTE_EX": "NO"}
DATASET_ENV = ("AFNI_DONT_LOGFILE", "AFNI_COMPRESSOR", "AFNI_AUTOGZIP")


def config():
    with open(os.path.join(HERE, "config.json"), encoding="utf-8") as f:
        return json.load(f)


def die(msg, status=1):
    sys.stderr.write(f"** FATAL ERROR: {msg}\n")
    sys.exit(status)


def check_env(names):
    for k in names:
        if os.environ.get(k) != ENV[k]:
            die(f"stand-in: {k} is {os.environ.get(k)!r}, the script sets {ENV[k]!r}")


def exists(name):
    return os.path.isfile(name if name.endswith(".nii") else name + ".HEAD")


def volumes(name):
    if name.endswith(".nii"):
        with open(name, "rb") as f:
            raw = f.read(348)
        endian = "<" if struct.unpack("<i", raw[:4])[0] == 348 else ">"
        dim = struct.unpack(endian + "8h", raw[40:56])
        return dim[4] if dim[0] >= 4 else 1
    with open(name + ".HEAD", encoding="utf-8") as f:
        return int(json.load(f)["nv"])


def read_dset(name):
    import numpy as np
    if name.startswith("jRandomDataset:"):
        return np.zeros(tuple(int(v) for v in name.split(":", 1)[1].split(","))), None
    if name.endswith(".nii") or not exists(name):
        die(f"stand-in: can't open dataset '{name}'")
    with open(name + ".HEAD", encoding="utf-8") as f:
        h = json.load(f)
    data = np.fromfile(name + ".BRIK", dtype="<f4")
    return data.reshape((h["nx"], h["ny"], h["nz"], h["nv"]), order="F").astype(float), h["datum"]


def write_dset(prefix, data, datum, quiet=False):
    import numpy as np
    data = np.asarray(data, dtype=float)
    if prefix.endswith(".nii"):
        if os.path.exists(prefix):
            die(f"output dataset name '{prefix}' conflicts with existing file")
        sys.path.insert(0, os.environ["MRPY_STANDIN_SRC"])
        from mrpytools.io import nifti
        nifti.write_nifti(prefix, data.astype(np.float32))
        return
    head, brik = prefix + "+orig.HEAD", prefix + "+orig.BRIK"
    if os.path.exists(head) or os.path.exists(brik):
        die(f"output dataset name '{prefix}+orig' conflicts with existing file")
    if datum == "byte":
        data = np.clip(np.rint(data), 0, 255)
    data.astype("<f4").ravel(order="F").tofile(brik)
    nx, ny, nz, nv = data.shape
    with open(head, "w", encoding="utf-8") as f:
        json.dump({"nx": nx, "ny": ny, "nz": nz, "nv": nv, "datum": datum}, f)
    if not quiet:
        sys.stderr.write(f"++ Output dataset ./{prefix}+orig.BRIK\n")


def options(argv, flags=()):
    """-name value pairs and value-less flags, the rest positional."""
    opts, rest, k = {}, [], 0
    while k < len(argv):
        if argv[k] in flags:
            opts[argv[k]] = True
            k += 1
        elif argv[k].startswith("-") and k + 1 < len(argv):
            opts[argv[k]] = argv[k + 1]
            k += 2
        else:
            rest.append(argv[k])
            k += 1
    return opts, rest


def calc(argv):
    import numpy as np
    if argv == ["-ver"]:
        print(AFNI_VER)
        return 0
    check_env(DATASET_ENV)
    opts, rest = options(argv, flags=("-nscale",))
    if rest or not {"-a", "-prefix", "-expr"} <= set(opts):
        die(f"3dcalc stand-in: cannot read the arguments {argv}")
    sys.stderr.write(VERSION.format(prog="3dcalc") + "\n")
    if opts["-prefix"] in config().get("fail_calc", []):
        die(f"stand-in failure of 3dcalc -prefix {opts['-prefix']}")
    a, _ = read_dset(opts["-a"])
    i, j, k, l = np.meshgrid(*(np.arange(s) for s in a.shape), indexing="ij")
    ns = {"i": i, "j": j, "k": k, "l": l, "a": a, "PI": math.pi, "cos": np.cos, "sin": np.sin,
          "within": lambda v, lo, hi: ((v >= lo) & (v <= hi)).astype(float)}
    value = eval(opts["-expr"], {"__builtins__": {}}, ns)
    write_dset(opts["-prefix"], np.broadcast_to(value, a.shape), opts.get("-datum", "float"))
    return 0


def tcat(argv):
    import numpy as np
    check_env(DATASET_ENV)
    opts, rest = options(argv)
    if "-prefix" not in opts or not rest:
        die(f"3dTcat stand-in: cannot read the arguments {argv}")
    sys.stderr.write(VERSION.format(prog="3dTcat") + "\n")
    if opts["-prefix"] in config().get("fail_tcat", []):
        die(f"stand-in failure of 3dTcat -prefix {opts['-prefix']}")
    parts = [read_dset(name) for name in rest]
    datum = "byte" if all(d == "byte" for _, d in parts) else "float"
    write_dset(opts["-prefix"], np.concatenate([p for p, _ in parts], axis=3), datum)
    return 0


def info(argv):
    if len(argv) != 2 or argv[0] not in ("-nt", "-nv"):
        die(f"3dinfo stand-in: cannot read the arguments {argv}")
    forced = config().get("info_print", {})
    if argv[1] in forced:
        print(forced[argv[1]])
    else:
        print(volumes(argv[1]) if exists(argv[1]) else "NO-DSET")
    return 0


def afni(argv):
    if argv != ["-ver"]:
        die(f"afni stand-in: only -ver, not {argv}")
    print(AFNI_VER)
    return 0


def git(argv):
    cfg = config()
    if cfg.get("git_commit") is None:
        sys.stderr.write("fatal: not a git repository (stand-in)\n")
        return 128
    if "rev-parse" in argv:
        print(cfg["git_commit"])
    elif "status" in argv:
        sys.stdout.write(cfg.get("git_status", ""))
    return 0


def gaussian(n, params, version):
    """compute_e_x_grid with get_ABC in AFNI's arithmetic: float parameters, A B C and the
    offsets in double, the exponent rounded to float, exp in double rounded to float, scaled to
    unit sum; 'old': R2 on the other terms and B for 2B."""
    import numpy as np
    x0, y0, sigma, sigrat, theta = (float(np.float32(float(v))) for v in params)
    R2 = sigrat * sigrat
    R2S2 = 2 * R2 * sigma * sigma
    C2, S2 = math.cos(theta) ** 2, math.sin(theta) ** 2
    B = (1.0 - R2) * math.sin(2 * theta) / (2.0 * R2S2)
    v = np.arange(n, dtype=float) * (2.0 / (n - 1.0)) - 1.0
    xoff = np.repeat(v[:, None], n, axis=1) - x0
    yoff = np.repeat(v[None, :], n, axis=0) - y0
    if version == "1.2":
        A, C = (C2 + R2 * S2) / R2S2, (S2 + R2 * C2) / R2S2
        ev = A * xoff * xoff + 2 * B * xoff * yoff + C * yoff * yoff
    else:
        A, C = (R2 * C2 + S2) / R2S2, (R2 * S2 + C2) / R2S2
        ev = A * xoff * xoff + B * xoff * yoff + C * yoff * yoff
    ev = ev.astype(np.float32)
    ev[ev < 0] = 0
    expval = np.exp(-ev.astype(np.float64))
    e = expval.astype(np.float32).astype(np.float64)
    return (e * (1.0 / expval.sum())).astype(np.float32)


def crash(message):
    """A model's end on a stimulus it cannot use: the message, then exit status 139 (what a
    segmentation fault gives a shell), nothing on stdout."""
    sys.stderr.write(message + "\n")
    sys.stderr.flush()
    os._exit(139)


def model(prog, argv):
    bad = prog.endswith("_BAD")
    if len(argv) != (6 if bad else 7):
        die(f"{prog} stand-in: {len(argv)} arguments ({' '.join(argv)})")
    check_env([k for k in ENV if not (bad and k == "AFNI_MODEL_PRF_STIM_DSET")])
    gauss_file = os.environ.get("AFNI_MODEL_PRF_GAUSS_FILE", "")
    run = gauss_file[len("gauss_"):]
    ref = os.environ["AFNI_CONVMODEL_REF"]
    stim_name = os.environ.get("AFNI_MODEL_PRF_STIM_DSET", "")
    with open(ref, encoding="utf-8") as f:
        if f.read().split() != ["1"]:
            die("stand-in: AFNI_CONVMODEL_REF does not hold the single value 1")
    # model_conv_PRF_6.c's set_env_vars, then conv_model's version line (AFNI 26.3.14's)
    sys.stderr.write(f"-- PRF: have REF {ref}\n-- PRF: have stim {stim_name}\n"
                     f"-- PRF: debug 0, iter -1\n-- PRF: results on grid: no\n"
                     f"{MODEL_VERSION[bad]}\n")
    sys.stderr.flush()
    cfg = config()
    if run in cfg.get("block_runs", []):
        open(os.path.join(HERE, "blocked"), "w").close()
        time.sleep(120)
    if run in cfg.get("fail_runs", []):
        die(f"stand-in failure of {prog} for {gauss_file}")
    import numpy as np
    stim, _ = read_dset(stim_name)
    frames = stim[:, :, 0, :] != 0
    n, nt = frames.shape[0], frames.shape[2]
    with open(os.path.join(HERE, "stims.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"prog": prog, "run": run, "dset": stim_name, "frames": nt,
                            "sha256": hashlib.sha256(frames.astype(np.uint8).tobytes(
                                order="F")).hexdigest()}) + "\n")
    length = TSLEN_BAD if bad else int(argv[0])
    if nt < length:
        crash(f"** PRF: dset nt = {nt}, tslen = {length}")
    if bad and nt != TSLEN_BAD:
        crash(f"** stand-in: the stimulus of {prog} has {nt} frames, not exactly {TSLEN_BAD} "
              f"(the script's design; AFNI would take the first {TSLEN_BAD})")
    A, x, y, sigma, sigrat, theta = (float(v) for v in argv[-6:])
    g = gaussian(n, argv[-5:], "old" if bad else "1.2")
    if run not in cfg.get("nogauss_runs", []):
        sys.stderr.write(f"++ writing PRF model curve to {gauss_file}\n\n"
                         f"   == {MODEL_VERSION[bad][3:]}\n   x = {x:g}, y = {y:g}, sigma = "
                         f"{sigma:g}, sigrat = {sigrat:g}, theta = {theta:g}\n\n")
        mask = frames[:, :, 0].astype(float)
        write_dset(gauss_file, np.stack([g, mask], axis=2)[:, :, None, :], "float", quiet=True)
        sys.stderr.write(f"++ creating gauss dset ({n}x{n}), writing, done\n")
    sys.stderr.write(f"-- fill_array from x={x:f}, y={y:f}, s={sigma:f}\n   at "
                     f"i={round((x + 1) * (n - 1) / 2)}, j={round((y + 1) * (n - 1) / 2)}, k=0\n"
                     f"   sigrat={sigrat:f}, theta={theta:f}\n")
    sums = [g.astype(np.float64)[frames[:, :, t]].sum() for t in range(min(nt, length))]
    ts = np.zeros(length, np.float32)
    ts[:len(sums)] = (np.float64(np.float32(A)) * np.array(sums)).astype(np.float32)
    ts = (ts.astype(np.float64) - ts.astype(np.float64).sum() / ts.size).astype(np.float32)
    if run in cfg.get("notc_runs", []):
        return 0
    sys.stderr.write("result: " + "".join(f" {v:f} " for v in ts) + "\n\n")
    if not bad:
        sys.stdout.write(f"-- have nt = {length}\n")
    return 0


def main(prog, argv):
    with open(os.path.join(HERE, "calls.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"prog": prog, "argv": argv, "cwd": os.getcwd(), "env": {
            k: v for k, v in os.environ.items() if k.startswith("AFNI_")}}) + "\n")
    table = {"3dcalc": calc, "3dTcat": tcat, "3dinfo": info, "afni": afni, "git": git}
    if prog in table:
        return table[prog](argv)
    return model(prog, argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2:]))
'''


def _default_signals():
    """In the script's process (before exec): INT, TERM and HUP as the defaults, also when
    pytest runs with them ignored (a background job: a shell cannot trap a signal ignored on
    entry)."""
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, signal.SIG_DFL)


def run_script(root, *, standins=True, bad=True, signal_after_block=None, script=SCRIPT,
               **config):
    """Run validation/afni_prf6_check.sh (or ``script``, a :func:`script_copy`) with the system's
    sh from an empty folder, the stand-ins first on the PATH (else :data:`SYSTEM_PATH` alone),
    its test-only output folder (MRPY_AFNI_PRF6_TEST_OUTDIR: nothing goes into validation/) and
    TMPDIR, HOME of their own.
    ``config``: the stand-ins' config.json (``git_commit`` :data:`STANDIN_COMMIT` by default);
    ``bad`` False: no get_afni_model_PRF_6_BAD; ``standins`` False: no stand-in at all;
    ``signal_after_block``: a signal sent to the script's process group once a run of
    ``block_runs`` has started. A dict: ``status``, ``log`` (stdout and stderr), and the
    folders ``bin``, ``tmproot``, ``out``, ``cwd``, ``home``."""
    sh = shutil.which("sh", path=SYSTEM_PATH)
    if sh is None or os.name == "nt":
        pytest.skip(f"no POSIX sh in {SYSTEM_PATH}: the script cannot run here")
    left_out = [p for p in STANDIN_PROGRAMS if p != "git"
                and (not standins or (p.endswith("_BAD") and not bad))]
    found = [p for p in left_out if shutil.which(p, path=SYSTEM_PATH)]
    if found:
        pytest.skip(f"{found} in {SYSTEM_PATH}: a real AFNI program would answer for a stand-in "
                    "left out")
    d = {k: os.path.join(root, k) for k in ("bin", "tmproot", "out", "cwd", "home")}
    for p in d.values():
        os.makedirs(p)
    standin = os.path.join(d["bin"], "standin.py")
    with open(standin, "w", encoding="utf-8") as f:
        f.write(STANDIN_SOURCE)
    for name in STANDIN_PROGRAMS:
        if standins and name not in left_out:
            path = os.path.join(d["bin"], name)
            with open(path, "w", encoding="utf-8") as f:
                f.write(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(standin)} "
                        f'{name} "$@"\n')
            os.chmod(path, 0o755)
    config.setdefault("git_commit", STANDIN_COMMIT)
    with open(os.path.join(d["bin"], "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f)
    env = {"PATH": d["bin"] + os.pathsep + SYSTEM_PATH, "HOME": d["home"], "TMPDIR": d["tmproot"],
           "MRPY_AFNI_PRF6_TEST_OUTDIR": d["out"], "MRPY_STANDIN_SRC": os.path.join(REPO, "src")}
    p = subprocess.Popen([sh, script], cwd=d["cwd"], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, start_new_session=True,
                         preexec_fn=_default_signals)
    try:
        if signal_after_block is not None:
            marker, deadline = os.path.join(d["bin"], "blocked"), time.monotonic() + 120
            while not os.path.exists(marker) and p.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            time.sleep(0.2)
            if p.poll() is None:
                os.killpg(p.pid, signal_after_block)
        log, _ = p.communicate(timeout=300)
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    return {"status": p.returncode, "log": log, **d}


def _assert_only_the_outputs(r, *, written):
    """The script's only traces: the two files in its output folder (when ``written``), no
    temporary folder left, nothing where it ran or in HOME."""
    expected = ["reference_afniprf6.json", "reference_afniprf6.nii"] if written else []
    assert sorted(os.listdir(r["out"])) == expected, r["log"]
    assert os.listdir(r["tmproot"]) == [], (os.listdir(r["tmproot"]), r["log"])
    assert os.listdir(r["cwd"]) == [] and os.listdir(r["home"]) == [], r["log"]


def _validation_files():
    """The reference's two files in validation/ (their mtimes, None where missing)."""
    paths = [os.path.join(VALIDATION, name) for name in SUITE.files()]
    return [os.stat(p).st_mtime_ns if os.path.exists(p) else None for p in paths]


def script_copy(root, *edits):
    """A copy of the script with ``edits`` made, pairs (old, new): each text ``old`` (which must
    occur exactly once) replaced by ``new``; beside copies of the files it reads, in a folder
    laid out as the repository (the script checks for validation/referenceMeta.m and
    tests/_reference.py). Its path."""
    text = _script_text()
    for old, new in edits:
        assert text.count(old) == 1, f"{old!r} occurs {text.count(old)} times in the script"
        text = text.replace(old, new)
    vdir, tdir = os.path.join(root, "validation"), os.path.join(root, "tests")
    os.makedirs(vdir)
    os.makedirs(tdir)
    for src in (CASES_FILE, SIDECAR_AWK):
        shutil.copy(src, vdir)
    for marker in (os.path.join(vdir, "referenceMeta.m"), os.path.join(tdir, "_reference.py")):
        open(marker, "w").close()
    path = os.path.join(vdir, os.path.basename(SCRIPT))
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def _stimulus_sha256(frames) -> str:
    """The SHA-256 of a stimulus' 0/1 masks (n x n x frames), as the stand-ins record it."""
    masks = (np.asarray(frames) != 0).astype(np.uint8)
    return hashlib.sha256(masks.tobytes(order="F")).hexdigest()


def _stims(r) -> dict:
    """The stimulus each stand-in model run read: {run: (program, dataset, frames, sha256)}."""
    with open(os.path.join(r["bin"], "stims.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return {s["run"]: (s["prog"], s["dset"], s["frames"], s["sha256"]) for s in rows}


def test_the_script_makes_a_reference_the_suite_passes(tmp_path):
    """validation/afni_prf6_check.sh itself, with the system's sh and stand-in AFNI programs
    that draw the documented v1.2 ellipse and print as AFNI 26 does: exit 0; the two files in
    its test-only output folder and nothing else anywhere (no temporary folder left, validation/
    untouched); the sidecar has exactly the fake references' fields (top level, cases, runs, in
    order), the script's name and the stand-in git's commit, each run's arguments from
    validation/afni_prf6_cases.txt, n_values 83 and 144; the stimulus is the test's transcription
    of the script's 3dcalc expressions; get_afni_model_PRF_6 read those 83 frames and
    get_afni_model_PRF_6_BAD (which prints nothing on stdout) the 83 followed by 61 blank ones;
    the time courses are on stderr alone, c_xpos's AFNI 26's own numbers; every stand-in ran in
    the temporary folder; and every test of the suite passes on the result."""
    before = _validation_files()
    r = run_script(str(tmp_path / "run"))
    assert r["status"] == 0, r["log"]
    _assert_only_the_outputs(r, written=True)
    assert _validation_files() == before
    assert "== get_afni_model_PRF_6_BAD's stimulus: 144 frames, those 83 and 61 blank ones" \
        in r["log"]
    ref = R.read_sidecar_reference(SUITE, os.path.join(r["out"], "reference_afniprf6.nii"))
    meta = ref.meta
    fake = R.read_sidecar_reference(SUITE, make_fake_reference(str(tmp_path / "fake"))).meta
    assert list(meta) == list(fake)
    assert [list(c) for c in meta["cases"]] == [list(c) for c in fake["cases"]]
    assert [list(c[m]) for c in meta["cases"] for m in MODELS] == \
        [list(c[m]) for c in fake["cases"] for m in MODELS]
    assert meta["script"] == SUITE.script and meta["suite"] == "afniprf6"
    assert meta["script_version"] == 4
    assert meta["stimulus_bad"] == json.loads(script_raw_records()["stimulus_bad"])
    assert meta["mrpytools_commit"] == STANDIN_COMMIT and meta["mrpytools_modified"] is False
    assert meta["afni_version"] == "Precompiled binary stand-in: Dec  3 2026 (Version " \
                                   "AFNI_26.9.99 'Stand-in')"
    assert (meta["model_version"], meta["model_version_bad"]) == \
        (MODEL_VERSIONS["fixed"], MODEL_VERSIONS["bad"])
    assert meta["failed"] == [] and meta["bad_available"] is True
    assert meta["nifti_sha256"] == ref.sha256 and meta["n_volumes"] == 83 + 14 * 2 * 2
    for c, row in zip(meta["cases"], script_cases(), strict=True):
        params = " ".join(row[k] for k in ("A", "x", "y", "sigma", "sigrat", "theta"))
        assert (c["name"], c["purpose"]) == (row["name"], row["purpose"])
        assert c["fixed"]["arguments"] == f"83 {params}" and c["bad"]["arguments"] == params
        assert c["fixed"]["n_values"] == 83 and c["bad"]["n_values"] == NT_BAD
        assert c["fixed"]["stdout"] == "-- have nt = 83" and c["bad"]["stdout"] == ""
        assert "-- PRF: have stim stim_bad+orig" in c["bad"]["stderr"].splitlines()
        for m in MODELS:     # the old reader's way, the stdout alone, finds no time course
            with pytest.raises(ValueError):
                parse_values(c[m]["stdout"])
    xpos = [c for c in meta["cases"] if c["name"] == "c_xpos"][0]["fixed"]
    assert np.abs(parse_time_course(result_text(xpos["stdout"], xpos["stderr"]), 83)[0]
                  - parse_time_course(result_text(**{k: AFNI26_FIXED[k] for k in (
                      "stdout", "stderr")}), 83)[0]).max() <= 1.5e-6
    chk = Check(AfniReference.from_sidecar(ref))
    assert np.array_equal(chk.ref.stim, stimulus_frames())
    designed = stimulus_frames()
    padded = np.concatenate([designed, np.zeros((101, 101, NT_BAD - 83), np.float32)], axis=2)
    expected = {}
    for row in script_cases():
        expected[f"{row['name']}_fixed"] = (PROGRAMS["fixed"], "stim+orig", 83,
                                            _stimulus_sha256(designed))
        expected[f"{row['name']}_bad"] = (PROGRAMS["bad"], "stim_bad+orig", NT_BAD,
                                          _stimulus_sha256(padded))
    assert _stims(r) == expected
    with open(os.path.join(r["bin"], "calls.jsonl"), encoding="utf-8") as f:
        where = {json.loads(line)["cwd"] for line in f}
    assert len(where) == 1, where
    work = where.pop()
    assert os.path.realpath(os.path.dirname(work)) == os.path.realpath(r["tmproot"])
    assert os.path.basename(work).startswith("afniprf6")
    outcomes = suite_outcomes(chk)
    assert set(outcomes.values()) == {"passed"} and len(outcomes) == 8, outcomes


def test_the_stand_ins_catch_version_3s_stimulus_for_bad(tmp_path):
    """The script as version 3 ran it on 2026-12-04 -- get_afni_model_PRF_6_BAD on the 83-frame
    stimulus -- fails with the stand-ins as it failed with AFNI 26.3.14: every run of
    get_afni_model_PRF_6_BAD exits 139 with AFNI's own error output (:data:`AFNI26_BAD_CRASH`),
    the rest is written (exit 2), and of the suite's tests the five of the v1.2 model pass while
    the run test (with AFNI's reason and the remedy) and the two of the pre-2018 model fail -- as
    on that day's reference."""
    old = script_copy(str(tmp_path / "repo"),
                      ("AFNI_MODEL_PRF_STIM_DSET=stim_bad+orig get_afni_model_PRF_6_BAD",
                       "get_afni_model_PRF_6_BAD"),
                      ("\nscript_version=4\n", "\nscript_version=3\n"))
    r = run_script(str(tmp_path / "run"), script=old)
    assert r["status"] == 2, r["log"]
    _assert_only_the_outputs(r, written=True)
    names = [row["name"] for row in script_cases()]
    for name in names:
        assert f"** {name}_bad: FAILED, exit status 139" in r["log"]
        assert f"   {name}_fixed: ok" in r["log"]
    assert {run: s[2] for run, s in _stims(r).items() if run.endswith("_bad")} == \
        {f"{name}_bad": 83 for name in names}
    ref = R.read_sidecar_reference(SUITE, os.path.join(r["out"], "reference_afniprf6.nii"))
    meta = ref.meta
    assert meta["failed"] == [f"{name}/bad" for name in names] and meta["script_version"] == 3
    assert meta["model_version_bad"] == MODEL_VERSIONS["bad"]
    for c in meta["cases"]:
        b = c["bad"]
        assert (b["status"], b["stdout"], b["n_values"], b["first_volume"]) == (139, "", 0, None)
        assert b["stderr"] == AFNI26_BAD_CRASH["stderr"]
    outcomes = suite_outcomes(Check(AfniReference.from_sidecar(ref)))
    failed = {k: v for k, v in outcomes.items() if v != "passed"}
    assert sorted(failed) == ["test_every_afni_run_succeeded", "test_the_pre_2018_model",
                              "test_the_pre_2018_time_courses"], outcomes
    assert "c_xpos/bad: get_afni_model_PRF_6_BAD 100 0.437 0 0.1 1 0 (exit status 139):" in \
        failed["test_every_afni_run_succeeded"]
    assert failed["test_every_afni_run_succeeded"].count(
        "AFNI's model needs a stimulus of at least 144 frames, it was given 83 (version 3 of the "
        "script gave get_afni_model_PRF_6_BAD the 83-frame stimulus; version 4 gives it 144 "
        "frames: run sh validation/afni_prf6_check.sh again)") == 14
    assert failed["test_the_pre_2018_model"].startswith(
        "failed: no run of get_afni_model_PRF_6_BAD succeeded")


def test_the_script_records_failed_runs_and_goes_on(tmp_path):
    """get_afni_model_PRF_6_BAD absent, git failing, one run failing, one exiting 0 without a
    Gauss file and one without printing a time course (no stdout, no 'result:' line): exit 2,
    both files written; the sidecar records the three failures (the last two with the script's
    note why), the missing program, no stimulus for it (none made) and no commit; the suite's run
    test fails naming them, the two pre-2018 tests skip with the sidecar's reason, the rest
    pass."""
    r = run_script(str(tmp_path / "run"), bad=False, git_commit=None,
                   fail_runs=["c_big_fixed"], nogauss_runs=["e_small_fixed"],
                   notc_runs=["e_t0_fixed"])
    assert r["status"] == 2, r["log"]
    _assert_only_the_outputs(r, written=True)
    assert "** c_big_fixed: FAILED, exit status 1" in r["log"]
    assert "** e_small_fixed: FAILED, exit status 0" in r["log"]
    assert "** e_t0_fixed: FAILED, exit status 0" in r["log"]
    assert "get_afni_model_PRF_6_BAD is not on the PATH" in r["log"]
    assert "get_afni_model_PRF_6_BAD's stimulus" not in r["log"]
    with open(os.path.join(r["bin"], "calls.jsonl"), encoding="utf-8") as f:
        prefixes = {c["argv"][c["argv"].index("-prefix") + 1] for c in map(json.loads, f)
                    if "-prefix" in c["argv"]}
    assert not prefixes & {"stim_pad", "stim_bad"}, prefixes
    ref = R.read_sidecar_reference(SUITE, os.path.join(r["out"], "reference_afniprf6.nii"))
    meta = ref.meta
    assert meta["failed"] == ["c_big/fixed", "e_t0/fixed", "e_small/fixed"]
    assert meta["n_volumes"] == 83 + 11 * 2
    assert meta["bad_available"] is False and meta["model_version_bad"] is None
    assert meta["stimulus_bad"] is None
    assert meta["bad_missing"].startswith("get_afni_model_PRF_6_BAD was not on the PATH")
    assert meta["mrpytools_commit"] is None and meta["mrpytools_modified"] is None
    assert all("bad" not in c for c in meta["cases"])
    small = [c for c in meta["cases"] if c["name"] == "e_small"][0]["fixed"]
    assert small["ok"] is False and small["status"] == 0 and small["first_volume"] is None
    assert small["stderr"].splitlines()[-1] == ("** afni_prf6_check.sh: no Gauss file "
                                                "(gauss_e_small_fixed+orig.HEAD or "
                                                "gauss_e_small_fixed.nii)")
    t0 = [c for c in meta["cases"] if c["name"] == "e_t0"][0]["fixed"]
    assert (t0["ok"], t0["status"], t0["stdout"], t0["n_values"]) == (False, 0, "", 0)
    assert t0["stderr"].splitlines()[-1] == ("** afni_prf6_check.sh: no time course: no output, "
                                             "and no line 'result: ...' in the error output")
    outcomes = suite_outcomes(Check(AfniReference.from_sidecar(ref)))
    runs = outcomes.pop("test_every_afni_run_succeeded")
    assert runs.startswith("failed: AFNI runs that failed (the other tests check the rest):")
    assert "c_big/fixed: get_afni_model_PRF_6 83 100 0.05 -0.1 0.6 1 0 (exit status 1)" in runs
    assert "e_small/fixed: get_afni_model_PRF_6 83 100 0.5 0.5 0.025 1.6 0.3 (exit status 0)" \
        in runs and "** afni_prf6_check.sh: no Gauss file" in runs
    assert "e_t0/fixed: get_afni_model_PRF_6 83 100 0.2 -0.3 0.08 2.5 0 (exit status 0)" in runs
    for name in ("test_the_pre_2018_model", "test_the_pre_2018_time_courses"):
        assert outcomes.pop(name).startswith(
            "skipped: get_afni_model_PRF_6_BAD was not on the PATH (a cmake build")
    assert set(outcomes.values()) == {"passed"}, outcomes


#: how each run of test_the_script_writes_nothing_when_it_stops stops, and what it says
#: (fail_runs "every run": all 28)
STOPS = {
    "the stimulus fails": (dict(fail_calc=["stim_bar3"]),
                           "** making the stimulus failed (frames: ''); nothing was written"),
    "the stimulus of get_afni_model_PRF_6_BAD fails": (
        dict(fail_calc=["stim_pad"]),
        "** making get_afni_model_PRF_6_BAD's stimulus failed (frames: ''); nothing was written"),
    "the stimulus of get_afni_model_PRF_6_BAD has 143 frames": (
        dict(info_print={"stim_bad+orig": "143"}),
        "** making get_afni_model_PRF_6_BAD's stimulus failed (frames: '143'); nothing was "
        "written"),
    "3dTcat fails": (dict(fail_tcat=["ref.nii"], fail_runs="every run"),
                     "** 3dTcat failed; nothing was written"),
    "SIGINT (Ctrl-C)": (dict(block_runs=["c_xneg_fixed"], signal_after_block=signal.SIGINT),
                        "** interrupted: nothing more is written"),
    "SIGTERM": (dict(block_runs=["c_xneg_fixed"], signal_after_block=signal.SIGTERM),
                "** interrupted: nothing more is written"),
    "no AFNI on the PATH": (dict(standins=False), "** AFNI programs not found on the PATH: "
                                                  "3dcalc 3dTcat 3dinfo get_afni_model_PRF_6"),
}


@pytest.mark.parametrize("stop", list(STOPS))
def test_the_script_writes_nothing_when_it_stops(tmp_path, stop):
    """Exit status 1, its message, nothing written and no temporary folder left (the EXIT
    trap) -- when making the stimulus fails (3dcalc of one bar), when making
    get_afni_model_PRF_6_BAD's stimulus fails (3dcalc of its blank frames) or gives other than
    144 frames, when the reference's 3dTcat fails (every run failing too), when interrupted or
    terminated during a run, and when the AFNI programs are not on the PATH."""
    kw, message = STOPS[stop]
    if kw.get("fail_runs") == "every run":
        kw = dict(kw, fail_runs=[f"{c['name']}_{m}" for c in script_cases() for m in MODELS])
    r = run_script(str(tmp_path / "run"), **kw)
    assert r["status"] == 1, r["log"]
    assert message in r["log"], r["log"]
    _assert_only_the_outputs(r, written=False)
