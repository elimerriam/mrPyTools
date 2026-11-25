"""Compare mrpytools with values computed by MATLAB mrTools (validation/phase0_check.m).

Needs validation/reference_phase0.mat (suite 'phase0' of tests/_reference.py; its tests skip
while the file is missing). The fixture ``reference_phase0`` is in tests/conftest.py.
"""

import os

import numpy as np
import pytest

from mrpytools.core import mlrutil, validate, xforms
from mrpytools.io import matfile, nifti, session as ses
from mrpytools.io.matfile import as_list

pytestmark = [pytest.mark.session, pytest.mark.matlab_reference("phase0")]
TOL = 1e-9


def _close(a, b, tol=TOL):
    if matfile.is_empty(a) and matfile.is_empty(b):
        return True
    if matfile.is_empty(a) or matfile.is_empty(b):
        return False
    return np.allclose(np.asarray(a, float), np.asarray(b, float), atol=tol, rtol=0)


@pytest.fixture(scope="module")
def loaded(session_dir):
    s, groups, _ = ses.load_session(session_dir)
    v, _ = ses.load_last_view(session_dir)
    bases = [validate.isbase(b)[1] for b in as_list(v.baseVolumes)]
    rois = [validate.isroi(r)[1] for r in as_list(v.ROIs)]
    return as_list(groups), bases, rois


def _cell(ref, *idx):
    x = ref
    for i in idx:
        x = as_list(x)[i]
    return x


def test_scan_xforms(reference_phase0, loaded):
    groups, bases, rois = loaded
    ref = reference_phase0
    for gi, g in enumerate(groups):
        for si, sp in enumerate(as_list(g.scanParams)):
            assert _close(xforms.scan2mag(sp), _cell(ref.scan2mag, gi, si)), (g.name, si)
            assert _close(xforms.scan2tal(sp), _cell(ref.scan2tal, gi, si))
            assert _close(xforms.scan_xform(sp), _cell(ref.scanXform, gi, si))
            assert _close(xforms.scan_sform(sp), _cell(ref.scanSform, gi, si))
            for bi, b in enumerate(bases):
                # MATLAB set curBase = b before asking, so "current base qform" is b's own
                assert _close(xforms.base2scan(sp, b), _cell(ref.base2scan, gi, si, bi)), (g.name, si, b.name)
            for ri, r in enumerate(rois):
                assert _close(xforms.scan2roi(r, sp), _cell(ref.scan2roi, gi, si, ri))


def test_base_and_roi_xforms(reference_phase0, loaded):
    groups, bases, rois = loaded
    ref = reference_phase0
    for bi, b in enumerate(bases):
        assert _close(xforms.base2mag(b), _cell(ref.base2mag, bi))
        assert _close(xforms.base2tal(b), _cell(ref.base2tal, bi))
        assert _close(xforms.base_xform(b), _cell(ref.baseXform, bi))
        assert _close(xforms.get_permutation_matrix(b.hdr)[0], _cell(ref.permutationMatrix, bi))
        for ri, r in enumerate(rois):
            assert _close(xforms.base2roi(r, b), _cell(ref.base2roi, bi, ri))
    for ri, r in enumerate(rois):
        assert _close(xforms.roi2mag(r), _cell(ref.roi2mag, ri))
        assert _close(xforms.roi2tal(r), _cell(ref.roi2tal, ri))


def test_default_clip(reference_phase0, loaded):
    _, bases, _ = loaded
    for bi, b in enumerate(bases):
        assert _close(validate.default_clip(b.data), _cell(reference_phase0.defaultClip, bi), 1e-6), b.name


def test_anat_headers(reference_phase0, session_dir):
    for h in as_list(reference_phase0.anatHeaders):
        mine = nifti.read_header(os.path.join(session_dir, "Anatomy", h.name))
        for k in ("qform44", "sform44", "dim", "pixdim"):
            assert _close(mine[k], h[k], 1e-6), (h.name, k)


def test_fix_bad_chars_and_colormaps(reference_phase0):
    ref = reference_phase0
    for a, b in zip(as_list(ref.fixBadCharsIn), as_list(ref.fixBadCharsOut)):
        assert mlrutil.fix_bad_chars(a) == b, a
    assert np.allclose(mlrutil.jet(256), ref.jet256, atol=1e-15)
    assert np.allclose(mlrutil.hot(256), ref.hot256, atol=1e-15)
    assert np.allclose(mlrutil.hsv(256), ref.hsv256, atol=1e-15)
    assert np.allclose(mlrutil.gray(256), ref.gray256, atol=1e-15)
    assert np.allclose(mlrutil.jet(10), ref.jet10, atol=1e-15)
    assert np.allclose(mlrutil.jet(5), ref.jet5, atol=1e-15)
    assert np.allclose(mlrutil.hot(10), ref.hot10, atol=1e-15)
