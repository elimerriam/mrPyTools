"""The GLM against MATLAB, using validation/reference_glm.mat.

Run ``glm_check`` in MATLAB first (see validation/glm_check.m); every test here skips while the
reference file is absent (suite 'glm' of tests/_reference.py). The reference is produced by
mrTools' own hrfDiffGamma, makeglm, getr2 and getGlmContrast on the 7T event-related session.
The designs are built as MATLAB's makeglm builds them (``make_glm(..., fix_detrend=False)``,
what ``event_related_glm(..., matlab=True)`` uses); the port's default design is also detrended
like the data (docs/differences.md "The model detrended like the data") and differs wherever the
concatenation detrended.
"""

import numpy as np
import pytest

from _reference import reference
from mrpytools.analysis.eventrelated import get_r2, load_scan
from mrpytools.analysis.glm import get_glm_contrast, hrf_diff_gamma, make_glm
from mrpytools.analysis.stimvol import get_stimvol
from mrpytools.core.mlr import close_session, mlr, open_session
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io.matfile import MatStruct, is_empty

pytestmark = pytest.mark.matlab_reference("glm")


@pytest.fixture(scope="module")
def reference_glm():
    return reference("glm")


@pytest.fixture
def glm_view(reference_glm, er_session_dir):
    open_session(er_session_dir)
    v = new_view()
    view_set(v, "curGroup", view_get(v, "groupNum", str(reference_glm.group)))
    view_set(v, "curScan", int(np.ravel(reference_glm.scan)[0]))
    yield v
    close_session()


def _hrf_params(reference_glm, inc_deriv=0):
    p = reference_glm.hrfParams
    return MatStruct(description="hrfDiffGamma", x=float(np.ravel(p.x)[0]),
                     y=float(np.ravel(p.y)[0]), z=float(np.ravel(p.z)[0]),
                     stimDur=float(np.ravel(p.stimDur)[0]), incDeriv=inc_deriv)


def _cells(x):
    return list(np.asarray(x).ravel(order="F")) if isinstance(x, np.ndarray) and x.dtype == object \
        else list(x)


def test_hrf_matches_matlab(reference_glm):
    tr = float(np.ravel(reference_glm.tr)[0])
    got = hrf_diff_gamma(tr, _hrf_params(reference_glm))
    want = np.asarray(reference_glm.hrf, dtype=float).reshape(got.shape)
    assert np.abs(got - want).max() < 1e-14, f"max difference {np.abs(got - want).max():.3e}"


def test_hrf_with_derivative_matches_matlab(reference_glm):
    tr = float(np.ravel(reference_glm.tr)[0])
    got = hrf_diff_gamma(tr, _hrf_params(reference_glm, inc_deriv=1))
    want = np.asarray(reference_glm.hrfWithDeriv, dtype=float).reshape(got.shape)
    # the Gram-Schmidt step amplifies rounding a little more than the hrf itself
    assert np.abs(got - want).max() < 1e-11


@pytest.mark.session
def test_stimvol_and_design_matrix_match_matlab(reference_glm, glm_view, monkeypatch):
    monkeypatch.setattr(mlr, "disp", lambda m: None)
    scan = int(np.ravel(reference_glm.scan)[0])
    var = MatStruct(taskNum=1.0, segmentNum=1.0, varname=str(reference_glm.varname))
    d = load_scan(glm_view, scan, None, 0)
    d.supersampling = 1
    d = get_stimvol(d, var)
    for i, (got, want) in enumerate(zip(d.stimvol, _cells(reference_glm.stimvol))):
        assert np.array_equal(np.asarray(got, dtype=float),
                              np.asarray(want, dtype=float).ravel()), f"stimvol {i}"
    tr = float(np.ravel(reference_glm.tr)[0])
    hrf = hrf_diff_gamma(tr, _hrf_params(reference_glm))
    fixed = make_glm(d.copy(deep=False), hrf)
    d = make_glm(d, hrf, fix_detrend=False)                              # MATLAB's makeglm
    want_scm = np.asarray(reference_glm.scm, dtype=float)
    assert np.asarray(d.scm).shape == want_scm.shape
    assert np.abs(np.asarray(d.scm) - want_scm).max() < 1e-14
    # the port's default: detrended like the data exactly when the concatenation detrended
    from mrpytools.analysis.eventrelated import concat_detrended
    differs = np.abs(np.asarray(fixed.scm) - want_scm).max() > 1e-6
    assert bool(differs) is concat_detrended(d.get("concatInfo"))
    assert int(np.ravel(d.nhdr)[0]) == int(np.ravel(reference_glm.nhdr)[0])
    assert int(np.ravel(d.hdrlen)[0]) == int(np.ravel(reference_glm.hdrlen)[0])


def _fit_slice(reference_glm, v, s):
    scan = int(np.ravel(reference_glm.scan)[0])
    tr = float(np.ravel(reference_glm.tr)[0])
    var = MatStruct(taskNum=1.0, segmentNum=1.0, varname=str(reference_glm.varname))
    base = get_stimvol(load_scan(v, scan, None, 0), var)
    d = load_scan(v, scan, None, [s, s])
    d.supersampling = 1
    d.stimvol, d.stimNames = base.stimvol, base.stimNames
    return make_glm(d, hrf_diff_gamma(tr, _hrf_params(reference_glm)), fix_detrend=False)


def _compare(name, got, want, tol=1e-10):
    """Agreement relative to the *scale* of the quantity, not per element.

    A per-element relative tolerance is meaningless where the true value is near zero (plenty of
    voxels have r2 ~ 1e-6), so compare the largest absolute difference against the largest value
    in the reference. Measured on 2026-11-22 against MATLAB R2025b: hrf 4.7e-16, design matrix
    9.4e-16, ehdr 2.8e-14, ehdrste 5.8e-15, r2 1.7e-14 absolute -- i.e. double-precision
    accumulation order, nothing more. The 1e-10 here leaves ~4 orders of headroom.
    """
    got = np.asarray(got, dtype=float)
    want = np.asarray(want, dtype=float).reshape(got.shape)
    assert np.array_equal(np.isfinite(got), np.isfinite(want)), f"{name}: NaN pattern differs"
    fin = np.isfinite(got) & np.isfinite(want)
    if not fin.any():
        return
    diff = np.abs(got[fin] - want[fin]).max()
    scale = max(float(np.abs(want[fin]).max()), 1.0)
    assert diff <= tol * scale, f"{name}: max difference {diff:.3e} (scale {scale:.3e})"


@pytest.mark.session
def test_glm_fit_matches_matlab(reference_glm, glm_view, monkeypatch):
    """ehdr, ehdrste and r2 from getr2 on the canonical-HRF design."""
    monkeypatch.setattr(mlr, "disp", lambda m: None)
    slices = [int(x) for x in np.ravel(reference_glm.slices)]
    for i, s in enumerate(slices):
        d = get_r2(_fit_slice(reference_glm, glm_view, s), verbose=False)
        _compare(f"slice {s} ehdr", d.ehdr, _cells(reference_glm.ehdr)[i])
        _compare(f"slice {s} ehdrste", d.ehdrste, _cells(reference_glm.ehdrste)[i])
        _compare(f"slice {s} r2", d.r2, _cells(reference_glm.r2)[i])


@pytest.mark.session
def test_glm_contrast_matches_matlab(reference_glm, glm_view, monkeypatch):
    """getGlmContrast with the orientation contrast [1 -1 1 -1]."""
    monkeypatch.setattr(mlr, "disp", lambda m: None)
    contrast = np.atleast_2d(np.asarray(reference_glm.contrast, dtype=float))
    slices = [int(x) for x in np.ravel(reference_glm.slices)]
    for i, s in enumerate(slices):
        d = _fit_slice(reference_glm, glm_view, s)
        nhr = int(np.ravel(d.hdrlen)[0])
        c = np.zeros((contrast.shape[0] * nhr, contrast.shape[1] * nhr))
        for h in range(nhr):
            c[h::nhr, h::nhr] = contrast
        d = get_glm_contrast(d, c)
        _compare(f"slice {s} contrast ehdr", d.ehdr, _cells(reference_glm.cEhdr)[i])
        # getGlmContrast.m counts only the contrast columns in the residual degrees of freedom;
        # the port also counts the fitted null-space columns (docs/differences.md), so its
        # standard errors are MATLAB's times sqrt((n - nC) / (n - nC - nNull)).
        n = np.asarray(d.scm).shape[0]
        n_null = c.shape[1] - np.linalg.matrix_rank(c)
        factor = np.sqrt((n - c.shape[0]) / (n - c.shape[0] - n_null))
        assert 1.0 < factor < 1.01
        _compare(f"slice {s} contrast ehdrste", d.ehdrste,
                 np.asarray(_cells(reference_glm.cEhdrste)[i], dtype=float) * factor)
        _compare(f"slice {s} contrast r2", d.r2, _cells(reference_glm.cR2)[i])
