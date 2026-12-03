"""AFNI's elliptical pRF model against mrPyTools': the reference suite 'afniprf6'.

validation/afni_prf6_check.tcsh -- run once on a Mac with AFNI (README.md, "Elliptical pRF: the
AFNI reference"; NOT RUN YET: until then these tests are proven only on the fake references
below) -- writes validation/reference_afniprf6.nii and its sidecar reference_afniprf6.json:
AFNI's own 2-D Gaussian images (the Gauss file AFNI_MODEL_PRF_GAUSS_FILE names) and model time
courses (get_afni_model_PRF_6 with a delta 'HRF') of Conv_PRF_6 -- version 1.2 of 20 Jun 2018,
the ellipse as corrected after Silson, Reynolds, Kravitz & Baker (2018, J Neurosci 38:2294;
correction 38:9303) -- and of the pre-2018 model AFNI keeps as Conv_PRF_6_BAD (optional: a cmake
build of AFNI may not make get_afni_model_PRF_6_BAD; the sidecar then says so and the two tests
of the pre-2018 model skip with that reason), for a designed table of parameters (the script's
here-document 'cases.txt'). The suite's tests (class :class:`TestAgainstAfni`):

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
   2020) and prints a number of values of its own (the sidecar's n_values): its first
   min(NT, that number) values are compared (:func:`leading_values`).

Without the reference these tests skip with the suite's reason (fail with --require-reference).
The self-tests below the class are not part of the suite: they run everywhere and prove the
checks on fake references made here, in the script's exact format (its JSON writer, the awk
program in its here-document, makes the sidecar), from a transcription of AFNI's source
(model_conv_PRF_6.c's get_ABC and compute_e_x_grid in float32): the checks -- and the suite's
test methods themselves -- pass on a correct fake (with a flipped axis, and transposed as a
whole; with get_afni_model_PRF_6_BAD printing 100, 83 or 50 values, or absent: its tests then
skip) and fail on one with the wrong sign of theta, the ratio along the other axis, the
elliptical images transposed, a pre-2018 model of the corrected convention, or a
get_afni_model_PRF_6_BAD that printed too few values (a readable message).
"""

import functools
import hashlib
import json
import math
import os
import re
import shutil
import subprocess

import numpy as np
import pytest

import _reference as R
from _reference import reference
from mrpytools.analysis.prf import models
from mrpytools.io import nifti
from mrpytools.io.matfile import MatStruct

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(TESTS_DIR)
SCRIPT = os.path.join(REPO, "validation", "afni_prf6_check.tcsh")
SUITE = R.SUITES["afniprf6"]

#: float32's unit roundoff: AFNI computes the exponent, e^-x and the scaled grid in float
U = 2.0 ** -24

#: the pixel -> (x, y) mapping expected from AFNI's source -- model_conv_PRF_6.c's
#: compute_e_x_grid: x from the first pixel index i, y from the second j, both ``ix*wscale -
#: 1.0`` with ``wscale = 2.0/(nx-1.0)`` -- asserted against AFNI's own images (the user's run of
#: validation/afni_prf6_check.tcsh confirms it, or the test fails and says what they hold)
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


_NUMBER = re.compile(r"^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$|^[-+]?(?:nan|inf)$", re.I)
_PARTS = re.compile(r"^[-+]?\d*(?:\.(\d*))?(?:[eE]([-+]?\d+))?$")


def _quantum(word) -> float:
    """The spacing of a printed number's last digit: '12.345678' 1e-6, '1.25e-05' 1e-7."""
    m = _PARTS.match(word)
    if m is None:
        return math.inf
    return 10.0 ** (int(m.group(2) or 0) - len(m.group(1) or ""))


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
    added it to get_afni_model_PRF_6 alone, 21 Jul 2020). With a delta 'HRF' each value is A
    times the RF summed over its own frame's mask, minus one mean over all the values the program
    holds (the v1.2 model, model_conv_PRF_6.c, fills the first min(its length, the stimulus'
    frames), leaves the rest 0 and demeans the whole): the first values are the stimulus' first
    frames up to one offset, which the shape check fits; values beyond the stimulus' nt frames
    are not compared. ValueError, saying what it printed, when it is fewer than ``minimum``."""
    tc, quanta = parse_values(text)
    if tc.size < minimum:
        raise ValueError(f"the program printed {tc.size} values: at least {minimum} are needed "
                         f"(the stimulus has {nt} frames; get_afni_model_PRF_6_BAD takes no NT "
                         "and prints a number of values of its own -- the sidecar's n_values)")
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
                               f"{r.get('arguments', '')} (exit status {r.get('status')}): {err}")
        return out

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
        get_afni_model_PRF_6 is given NT and must print NT values; get_afni_model_PRF_6_BAD
        prints a number of its own, whose first min(NT, that) are compared
        (:func:`leading_values`)."""
        X, Y = pixel_grids(self.ref.n, mapping)
        op = models.prepare_stim([MatStruct(im=self.frames(layout))], double=True)
        out = []
        for c in self.cases(model):
            s, ratio, theta = convention_parameters(c.sigma, c.sigrat, c.theta, convention)
            rf = models.elliptical_rf(X, Y, c.x, c.y, s, ratio, theta)
            try:
                if model == "fixed":
                    tc, quanta = parse_time_course(c.stdout(model), self.ref.nt)
                else:
                    tc, quanta, _ = leading_values(c.stdout(model), self.ref.nt)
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


def _heredoc(name):
    m = re.search(r"^cat > " + re.escape(name) + r" << '(EOT_\w+)'\n(.*?)^\1$", _script_text(),
                  re.M | re.S)
    assert m is not None, f"{SCRIPT} has no here-document writing {name}"
    return m.group(2)


def script_cases() -> list:
    """The script's parameter table: dicts of strings, as the script passes them to AFNI."""
    rows = []
    for line in _heredoc("cases.txt").splitlines():
        w = line.split()
        if w:
            rows.append(dict(zip(("name", "role", "A", "x", "y", "sigma", "sigrat", "theta"),
                                 w[:8]), purpose=" ".join(w[8:])))
    return rows


def script_raw_records() -> dict:
    """The script's raw JSON records (stimulus, env, programs), as its printf lines hold them."""
    found = re.findall(r"^printf 'r\\t(\w+)\\t%s\\n' '(\{.*\})' >> records\.tsv$", _script_text(),
                       re.M)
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


def afni_time_course(gauss, frames, A, length=None):
    """fill_computed_farray (A * the masked sum of the grid, in float) convolved with the delta
    (a copy) and demeaned (convolve_by_ref), printed as C's "%f". ``length``: how many values
    the program holds (None: the stimulus' frames, NT as get_afni_model_PRF_6 is given it) --
    signal_model fills the first min(length, frames), the rest stays 0, convolve_by_ref demeans
    all ``length`` (model_conv_PRF_6.c): get_afni_model_PRF_6_BAD, which takes no NT."""
    nt = frames.shape[2]
    length = nt if length is None else int(length)
    sums = np.array([gauss.astype(np.float64)[frames[:, :, t] != 0].sum()
                     for t in range(min(nt, length))])
    ts = np.zeros(length, np.float32)
    ts[:sums.size] = (np.float64(np.float32(float(A))) * sums).astype(np.float32)
    ts = (ts.astype(np.float64) - ts.astype(np.float64).sum() / ts.size).astype(np.float32)
    return "".join(f"{v:f}\n" for v in ts)


def make_fake_reference(root, *, mapping=("-i", "+j", "centres"), theta_sign=1.0,
                        theta_shift=0.0, transpose_ellipses=False, transpose_all=False,
                        old_version="old", fail=(), bad=True, bad_length=100):
    """A fake reference in the script's exact format, in ``root``/validation: the NIfTI as
    3dTcat writes it (float32, n x n x 1 x N: the stimulus frames, then each run's Gauss file:
    Gaussian, first mask) and the sidecar made by the script's own awk program from the records
    the script writes. The fake AFNI computes the corrected model with :func:`afni_gaussian` --
    theta multiplied by ``theta_sign`` plus ``theta_shift`` to break it --, the pre-2018 one with
    ``old_version`` ('1.2': as if the pre-2018 model were the corrected one), its time courses
    ``bad_length`` values long (get_afni_model_PRF_6_BAD takes no NT: how many it prints is its
    own -- not known before the user's run; 100 here); ``bad`` False: get_afni_model_PRF_6_BAD
    not on the PATH (the script then leaves its runs out); runs named in ``fail``
    ('name/model') fail. Returns the NIfTI's path."""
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
    rec = ["r\tformat\t1", "s\tsuite\tafniprf6", "s\tscript\tafni_prf6_check.tcsh",
           "r\tscript_version\t2", "r\targuments\t[]", "s\tdate\t2026-12-03 12:00:00",
           "s\tutc_offset\t-0500", "s\tplatform\tDarwin arm64", "f\tuname\tuname.txt",
           "f\tafni_version\tafni_ver.txt", "r\tmrpytools_commit\tnull",
           "r\tmrpytools_modified\tnull"]
    if bad:
        rec += ["r\tbad_available\ttrue", "r\tbad_missing\tnull"]
    else:
        rec += ["r\tbad_available\tfalse", "s\tbad_missing\tget_afni_model_PRF_6_BAD was not on "
                "the PATH (a cmake build of AFNI may not make it)"]
    rec += [f"r\tnx\t{n}", f"r\tny\t{n}", f"r\tnt\t{nt}", f"r\tstim_volumes\t[0, {nt}]"]
    rec += [f"r\t{k}\t{raw[k]}" for k in ("stimulus", "env", "programs")]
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
                version = "++ model_conv_PRF_6, version 1.2, 20 Jun, 2018"
            else:
                g = afni_gaussian(n, mapping, c["x"], c["y"], c["sigma"], c["sigrat"], theta,
                                  version=old_version)
                args = " ".join(c[k] for k in ("A", "x", "y", "sigma", "sigrat", "theta"))
                version = "++ model_conv_PRF_6_BAD, version 1.1 (fake)"
            mask = frames[:, :, 0]
            if transpose_ellipses and model == "fixed" and float(c["sigrat"]) != 1:
                g = g.T.copy()
            if f"{c['name']}/{model}" in fail:
                write(f"tc_{run}.txt", "")
                write(f"err_{run}.txt", "** FATAL ERROR: a fake failure\n")
                rec.append(f"run\t{model}\t{PROGRAMS[model]}\t0\t1\tnull\tnull\ttc_{run}.txt\t"
                           f"err_{run}.txt\t{args}")
                continue
            write(f"tc_{run}.txt", afni_time_course(g, frames, c["A"],
                                                    bad_length if model == "bad" else None))
            write(f"err_{run}.txt", f"-- PRF: have REF delta.1D\n{version}\n"
                                    f"++ creating gauss dset ({n}x{n}), writing, done\n")
            rec.append(f"run\t{model}\t{PROGRAMS[model]}\t1\t0\t{len(vols)}\t2\ttc_{run}.txt\t"
                       f"err_{run}.txt\t{args}")
            vols += [g, mask]
    write("model_version_fixed.txt", "++ model_conv_PRF_6, version 1.2, 20 Jun, 2018\n")
    rec.append("f\tmodel_version\tmodel_version_fixed.txt")
    if bad:
        write("model_version_bad.txt", "++ model_conv_PRF_6_BAD, version 1.1 (fake)\n")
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
    write("make_json.awk", _heredoc("make_json.awk"))
    p = subprocess.run([awk, "-f", "make_json.awk", "records.tsv"], cwd=work,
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
        assert re.fullmatch(r"[A-Za-z0-9 .,:=+/_-]+", c["purpose"]), c   # (no tcsh specials)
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
    assert sorted(raw) == ["env", "programs", "stimulus"]
    for v in raw.values():
        json.loads(v)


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
    tc, q = parse_values("1.500000\n-0.250000\n2e-05\n")
    assert tc.tolist() == [1.5, -0.25, 2e-05] and q.tolist() == [1e-6, 1e-6, 1e-5]
    assert parse_values("0 1.5\n1 2.5\n2 3.5\n")[0].tolist() == [1.5, 2.5, 3.5]
    assert parse_values("++ a note\n1.5 2.5 3.5\n")[0].tolist() == [1.5, 2.5, 3.5]
    with pytest.raises(ValueError, match="cannot read 4 values .*3 values"):
        parse_time_course("1\n2\n3\n", 4)
    with pytest.raises(ValueError, match="printed 3 values: at least 13"):
        leading_values("1\n2\n3\n", 83)
    assert leading_values("".join(f"{k}\n" for k in range(100)), 83)[2] == 100
    assert leading_values("".join(f"{k}\n" for k in range(100)), 83)[0].size == 83
    assert leading_values("".join(f"{k}\n" for k in range(50)), 83)[0].size == 50


def test_the_scripts_json_writer(tmp_path):
    """The sidecar a fake run makes with the script's own awk program is valid JSON with
    everything the checks read -- each run's n_values counted from its output --; the reader of
    the suite takes it (with the NIfTI) as it is."""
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
    assert c["fixed"]["stdout"].count("\n") == 82 and "\"" not in c["fixed"]["stdout"]
    assert c["fixed"]["n_values"] == 83 and c["bad"]["n_values"] == 100
    bad = [x for x in meta["cases"] if x["name"] == "e_t0"][0]["bad"]
    assert bad["ok"] is False and bad["first_volume"] is None and "FATAL" in bad["stderr"]
    assert bad["n_values"] == 0
    rec = R.file_record(nii, suite=SUITE)
    assert rec["afni_version"].startswith("Precompiled binary fake") and \
        rec["failed"] == ["e_t0/bad"]
    chk = load_fake(nii)
    assert [p for p in chk.failures()] and "e_t0/bad" in chk.failures()[0]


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


@pytest.mark.parametrize("bad_length", [100, 83, 50])
def test_the_checks_pass_on_a_fake_reference(tmp_path, bad_length):
    """A fake AFNI with x from the flipped first index: the mapping is found, every image and
    time course agrees with the port, the pre-2018 model is found to be EXPECTED_OLD -- with
    get_afni_model_PRF_6_BAD printing more values than the stimulus' 83 frames, as many, or
    fewer (its first 83, or all 50, compared) -- and every test of the suite passes on it but
    test_the_pixel_to_xy_mapping (the fake's x runs along -i: not the expected mapping)."""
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
