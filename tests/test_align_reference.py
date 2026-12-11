"""Compare mrpytools' mrAlign computations with MATLAB's: validation/mralign_check.m (suite
'mralign' of tests/_reference.py; the tests skip while validation/reference_mralign.mat is
missing).

Part A (synthetic; MATLAB's inputs are in the reference, so both sides compute on the very same
arrays): fminsearch, errGaussRob, intensityContrastCorrection with each of its steps,
mrReduceVolume and convXYZsep, interpVolume, estMotion3 with its mask, imageMosaic, hist2,
mutualInformation, clipRange, getGuiXform. Part B (the real pair, read only, when the data are
there): the loaded state, the coarse run (its first estMotion3 call on MATLAB's own inputs, then
the whole run with MATLAB's fits, step by step, and with the port's own fits), the fine run's
first iteration, checkAlignment(1); the whole fine run only with MRPY_SLOW_TESTS=1.

Tolerances, from where the two computations can differ:

* a convolution's or an interpolation's products are added in an order MATLAB does not document
  (conv2, interp3's griddedInterpolant, BLAS): an ulp or so of each term -- 1e-13 relative on
  convolved volumes, 1e-12 absolute on an intensity-corrected volume (values within +-4);
* a sum over a whole volume (the noise's mean, the histogram's mean and variance) is
  multithreaded in MATLAB: 1e-12 relative;
* fminsearch from MATLAB's own start and histogram makes the same comparisons and so the same
  steps: its result is compared to 1e-10 (the error measure's 256-term sum may differ by an ulp);
  from the port's own start, a path that parts at a near tie lands elsewhere within TolX: the
  parameters to 2e-3, and the iteration counts are reported;
* estMotion3's least squares (pinv by SVD, robust reweighting) on the same equations: LAPACK
  differs (MKL / Accelerate against numpy's), cond(A)*eps -- 1e-8 relative on M;
* a whole run: its result hangs on the intensity corrections' fits, whose fminsearch paths part
  at near ties (the port's start differs from MATLAB's by an ulp or two). Measured on the real
  pair: with the fits held equal, perturbing the volumes by an ulp moves the coarse run's steps
  by <= 1e-12 and its result by <= 1e-13 voxel (the iteration contracts), while letting the
  fits part moves the result by 2e-7 to 4e-4 voxel (2-ulp changes of fminsearch's start) and
  fit offsets of 1e-5 to 1e-4 move it by 0.05-0.09 voxel and the stop by up to 3 iterations.
  So a whole run is compared twice: with MATLAB's recorded fits given to the port's corrections
  (the same steps: each estMotion3 step to 1e-6, the result to 1e-3 voxel -- 100 times the
  LAPACK-level differences; the fine run, 20 iterations that do not converge, ten times looser;
  the same number of iterations, or, if a step lands within that tolerance of the 0.1 threshold,
  one more on one side with the deciding displacements straddling it), and with the port's own
  fits (the coarse run's result to 0.25 voxel, the counts reported).
"""

import glob
import os
import re

import numpy as np
import pytest

import _example_data       # (where the real example data are: tests/_example_data.py)
from _reference import SUITES, reference
from mrpytools import mlab
from mrpytools.align import compute as C
from mrpytools.align import numerics as nm
from mrpytools.align.state import new_state
from mrpytools.analysis import registration as R
from mrpytools.io.matfile import MatStruct, MatStructArray, is_empty

pytestmark = pytest.mark.matlab_reference("mralign")


@pytest.fixture(scope="module")
def ref():
    if "mralign" not in SUITES:
        pytest.skip("suite 'mralign' not registered in tests/_reference.py yet")
    return reference("mralign")


def _items(x):
    """A MATLAB cell or struct array as a list (a scalar as a one-element list)."""
    if x is None:
        return []
    if isinstance(x, MatStructArray):
        return [x[i] for i in range(len(x))]
    if isinstance(x, np.ndarray) and x.dtype == object:
        return list(x.ravel(order="F"))
    return [x]


def _f(x):
    return np.asarray(x, dtype=float)


def _part(ref, name):
    p = ref.get(name)
    if p is None:
        pytest.skip(f"mralign_check recorded no part {name!r}")
    err = p.get("error")
    if not is_empty(err) and str(err):
        pytest.skip(f"MATLAB's part {name!r} failed: {err}")
    return p


def _close(got, want, label, rtol=0.0, atol=0.0):
    got, want = _f(got), _f(want)
    assert got.shape == want.shape, f"{label}: shape {got.shape} vs MATLAB {want.shape}"
    assert np.array_equal(np.isnan(got), np.isnan(want)), f"{label}: NaN pattern differs"
    np.testing.assert_allclose(got, want, rtol=rtol, atol=atol, err_msg=label)


def _norm_text(s):
    return " ".join(str(s).split())


# ==============================================================================================
# A. synthetic
# ==============================================================================================
def _rosen(v):
    """MATLAB's x(1), x(2): linear indices, whatever the shape of x."""
    return 100 * (v[1] - v[0] ** 2) ** 2 + (1 - v[0]) ** 2


def _mat2(x):
    """``sum(sum((x - [1 2; 3 4]).^2)) + x(1,2)*x(2,1)`` in MATLAB's order: sum of a matrix adds
    each column, then the row of column sums -- (d11 + d21) + (d12 + d22); numpy's sum of the
    four would add them in memory order, and an ulp can part fminsearch's path at a tie."""
    d = (np.asarray(x, dtype=float) - np.array([[1, 2], [3, 4.]])) ** 2
    return float((d[0, 0] + d[1, 0]) + (d[0, 1] + d[1, 1])) + float(x[0, 1] * x[1, 0])


def _first(x):
    return float(np.ravel(x, order="F")[0])


FUNCTIONS = {
    "rosenbrock": lambda x: _rosen(np.ravel(x, order="F")),
    "quad3": lambda x: float(np.sum((np.ravel(x) - np.array([3, -2, 0.5])) ** 2)),
    "mat2": _mat2,
    "ties": lambda x: float(np.ravel(x, order="F")[0] > 1.02) + 1,
    # the convergence test's 10*eps terms (tests/test_align_numerics.py derives both runs)
    "ties1e6": lambda x: 1 + 1e-20 * ((_first(x) - 1e6) * (_first(x) - 1e6)),
    "tolfun": lambda x: 1 + (_first(x) - 1) * (_first(x) - 1),
}


def test_fminsearch(ref):
    p = _part(ref, "fminsearch")
    for c in _items(p.cases):
        label = (f"fminsearch {c.kind} maxIter={c.get('maxIter')} maxFunEvals="
                 f"{c.get('maxFunEvals')} tolX={c.get('tolX')} tolFun={c.get('tolFun')}")
        if not is_empty(c.get("error")) and c.error:
            pytest.fail(f"{label}: MATLAB failed: {c.error}")
        opts = {}
        for field, name in (("maxIter", "MaxIter"), ("maxFunEvals", "MaxFunEvals"),
                            ("tolX", "TolX"), ("tolFun", "TolFun")):
            if not is_empty(c.get(field)):
                opts[name] = float(c.get(field))
        x0 = _f(c.x0)
        x, fval, flag, out = mlab.fminsearch(FUNCTIONS[c.kind], x0, opts or None,
                                             disp=lambda t: None)
        assert (out["iterations"], out["funcCount"]) == (int(c.iterations), int(c.funcCount)), label
        assert flag == int(c.exitflag), label
        _close(x, _f(c.x).reshape(x.shape), label, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(fval, float(c.fval), rtol=1e-10, atol=1e-300, err_msg=label)
        assert _norm_text(out["message"]) == _norm_text(c.message), label


def test_fminsearch_iterative_display(ref):
    p = _part(ref, "fminsearch")
    if is_empty(p.get("iterText")) or not p.iterText:
        pytest.skip("no 'iter' display recorded")
    lines = []
    mlab.fminsearch(FUNCTIONS["rosenbrock"], [-1.2, 1], {"Display": "iter"}, disp=lines.append)
    got = [_norm_text(t) for t in "\n".join(lines).splitlines() if t.strip()]
    want = [_norm_text(t) for t in str(p.iterText).splitlines() if t.strip()]
    assert got == want


def test_err_gauss_rob(ref):
    p = _part(ref, "errGaussRob")
    P = _f(p.P)
    for k in range(P.shape[0]):
        got = nm.err_gauss_rob(P[k], _f(p.x).ravel(), _f(p.hx).ravel())
        if float(_f(p.eImag).ravel()[k]) != 0:
            assert np.isnan(got)                # MATLAB's complex error: NaN here (documented)
        else:
            np.testing.assert_allclose(got, float(_f(p.e).ravel()[k]), rtol=1e-14)


def test_intensity_contrast_correction(ref):
    p = _part(ref, "icc")
    vols = [p.vol, p.vol, p.vol, p.vol4]
    for k, (c, v) in enumerate(zip(_items(p.cases), vols)):
        label = f"intensityContrastCorrection case {k + 1}"
        crop = None if is_empty(c.get("crop")) else _f(c.crop)
        st = c.steps
        if not is_empty(c.get("error")) and c.error:
            with pytest.raises(ValueError):
                nm.intensity_contrast_correction(_f(v), crop, disp=lambda t: None)
            continue
        # MATLAB's own consistency: the literal copy of its steps gives its output
        _close(st.out, c.out, label + " (MATLAB's steps vs MATLAB)", atol=0)
        # with MATLAB's fit, the port's arithmetic around it
        out, prm = nm.intensity_contrast_correction(_f(v), crop, True, fit=_f(st.p).ravel(),
                                                    disp=lambda t: None)
        _close(out, c.out, label, atol=1e-11)
        np.testing.assert_allclose(prm["noise_sigma2"], float(st.sigma2noise), rtol=1e-12)
        np.testing.assert_allclose(prm["pinit"], _f(st.pinit).ravel(), rtol=1e-11)
        np.testing.assert_allclose(prm["x"], _f(st.x).ravel(), rtol=1e-13, atol=1e-15)
        # (a value an ulp from a bin edge may fall in the other bin)
        assert np.sum(np.abs(prm["counts"] - _f(st.counts).ravel())) <= 4, label
        if crop is not None:
            np.testing.assert_array_equal(prm["crop"], _f(st.crop))
        # Int and Noise (estFilIntGrad), the 3-D cases
        if _f(v).ndim == 3:
            I, N = nm.est_fil_int_grad(_f(v))
            _close(I, st.int, label + " Int", rtol=1e-13, atol=1e-13 * np.nanmax(np.abs(I)))
            _close(N, st.noise, label + " Noise", rtol=1e-11, atol=1e-12 * np.nanmax(np.abs(N)))
        # fminsearch from MATLAB's start and histogram: the same search
        pf, fval, flag, outp = mlab.fminsearch(nm.err_gauss_rob, _f(st.pinit).ravel(),
                                               nm.ICC_FMINSEARCH_OPTIONS, _f(st.x).ravel(),
                                               _f(st.h).ravel(), disp=lambda t: None)
        assert (outp["iterations"], outp["funcCount"]) == (int(st.iterations), int(st.funcCount)), \
            label
        np.testing.assert_allclose(pf, _f(st.p).ravel(), rtol=1e-10, atol=1e-12, err_msg=label)
        assert (prm["mu"], prm["sigma2"]) == (float(st.mu), float(st.sigma2))
        # the port's own fit, from its own start
        own, prm2 = nm.intensity_contrast_correction(_f(v), crop, True, disp=lambda t: None)
        np.testing.assert_allclose(prm2["p"], _f(st.p).ravel(), rtol=2e-3, atol=2e-3,
                                   err_msg=label + " (own fit)")


def test_mr_reduce_volume(ref):
    p = _part(ref, "reduce")
    said = []
    red, rm = nm.mr_reduce_volume(_f(p.vol), _f(p.voxelSize).ravel(), 3, "Inplanes",
                                  disp=said.append)
    _close(red, p.reduced, "mrReduceVolume", rtol=1e-13, atol=1e-15)
    np.testing.assert_array_equal(rm, _f(p.reductionMatrix))
    same, rm2 = nm.mr_reduce_volume(_f(p.vol), [1, 1, 1], 1, "Volume", disp=said.append)
    np.testing.assert_array_equal(rm2, _f(p.rmSame))
    assert bool(p.sameIsInput)
    assert said == [str(m) for m in _items(p.msgs)]
    L5 = nm.LPF_REDUCE
    _close(nm.conv_xyz_sep(_f(p.vol), L5, L5, L5, "repeat", "same"), p.convSame, "convXYZsep same",
           rtol=1e-13, atol=1e-15)
    L9 = nm.LPF_INTENSITY
    _close(nm.conv_xyz_sep(_f(p.vol), L9, L9, L9, "repeat", "valid"), p.convValid,
           "convXYZsep valid", rtol=1e-13, atol=1e-15)
    # MATLAB fails on a row voxel size ([reductionFactor; 1]); the port takes it (documented)
    assert str(p.rowError)


def test_interp_volume(ref):
    p = _part(ref, "interp")
    vol = _f(p.vol)
    for k, (xf, size, bad, want) in enumerate(zip(_items(p.xforms), _items(p.sizes),
                                                  _items(p.badvals), _items(p.out))):
        size = tuple(int(s) for s in _f(size).ravel())
        if is_empty(bad):
            got = nm.interp_volume(vol, _f(xf), size)
        else:
            got = nm.interp_volume(vol, _f(xf), size, badval=float(bad))
        _close(got, _f(want).reshape(size), f"interpVolume case {k + 1}", rtol=0, atol=1e-13)


def test_est_motion3_mask(ref):
    p = _part(ref, "estMotion")
    v1, v2, mask = _f(p.vol1), _f(p.vol2), np.asarray(p.mask, dtype=bool)
    for k, c in enumerate(_items(p.cases)):
        label = f"estMotion3 case {k + 1} (rot {c.rot}, robust {c.robust}, phase {c.phase}, " \
                f"mask {c.useMask})"
        if not is_empty(c.get("error")) and c.error:
            pytest.fail(f"{label}: MATLAB failed: {c.error}")
        a, b = (v1, v2) if not c.phase else (v1 * float(p.phaseScale), v2 * float(p.phaseScale))
        crop = None if is_empty(c.get("crop")) else _f(c.crop)
        m = mask if c.useMask else None
        M, w = R.est_motion3(a, b, bool(c.rot), bool(c.robust), bool(c.phase), crop, 2.5, 2, m,
                             return_weights=True)
        _close(M, c.M, label, rtol=1e-8, atol=1e-10)
        if c.robust:
            want = _f(c.w) + (1j * _f(c.wImag) if np.any(_f(c.wImag)) else 0)
            got = np.asarray(w)
            assert got.shape == want.shape, label
            np.testing.assert_allclose(got, want, atol=1e-6, err_msg=label + " weights")


def _misc(ref, error_field, label):
    """Part A7 ('misc'), whose groups each ran in a try/catch of their own: fail with MATLAB's
    message when this group failed there (synthetic inputs MATLAB should take)."""
    p = _part(ref, "misc")
    err = p.get(error_field)
    if not is_empty(err) and str(err):
        pytest.fail(f"MATLAB's {label} failed in mralign_check: {err}")
    return p


def test_image_mosaic(ref):
    p = _misc(ref, "mosaicError", "imageMosaic")
    np.testing.assert_array_equal(nm.image_mosaic(_f(p.m1), _f(p.m2)), _f(p.mosaic))
    np.testing.assert_array_equal(nm.image_mosaic(_f(p.m1), _f(p.m2), 4), _f(p.mosaic4))


def test_hist2(ref):
    p = _misc(ref, "hist2Error", "hist2")
    for nb, (H, W, B) in ((None, (p.hist2, p.hist2Widths, p.hist2Bins)),
                          (17, (p.hist2b, p.hist2bWidths, p.hist2bBins))):
        h, w, bins = nm.hist2(_f(p.h1), _f(p.h2), nb)
        np.testing.assert_array_equal(h, _f(H))
        np.testing.assert_allclose(w, _f(W).ravel(), rtol=1e-15)
        np.testing.assert_allclose(bins, _f(B), rtol=1e-14, atol=1e-14)


def test_mutual_information(ref):
    p = _misc(ref, "miError", "mutualInformation(a, b, normalize, 30)")
    I, Pab, Pa, Pb = nm.mutual_information(_f(p.a1), _f(p.b1), 0, 30)
    np.testing.assert_allclose(I, float(p.mi), rtol=1e-12)
    np.testing.assert_array_equal(Pab, _f(p.miPab))
    np.testing.assert_array_equal(Pa, _f(p.miPa))
    np.testing.assert_array_equal(Pb, _f(p.miPb))
    np.testing.assert_allclose(nm.mutual_information(_f(p.a1), _f(p.b1), 1, 30)[0],
                               float(p.miNorm), rtol=1e-12)
    p = _misc(ref, "miDefaultError", "mutualInformation(m, m) (the default nbins)")
    Id, Pd = nm.mutual_information(_f(p.mm), _f(p.mm))[:2]
    np.testing.assert_allclose(Id, float(p.miDefault), rtol=1e-12)
    np.testing.assert_array_equal(Pd, _f(p.miDefaultPab))


def test_clip_range(ref):
    p = _part(ref, "misc")
    errors = _items(p.get("clipErrors"))
    for k, (img, want) in enumerate(zip(_items(p.clipImages), _items(p.clip))):
        if k < len(errors) and not is_empty(errors[k]) and str(errors[k]):
            pytest.fail(f"MATLAB's clipRange failed on image {k + 1}: {errors[k]}")
        img = np.zeros((0, 3)) if img is None else _f(img)
        np.testing.assert_array_equal(nm.clip_range(img), _f(want).ravel(), err_msg=f"image {k + 1}")


def test_get_gui_xform(ref):
    p = _part(ref, "misc")
    if not is_empty(p.get("guiError")) and p.guiError:
        pytest.skip(f"MATLAB's getGuiXform part failed: {p.guiError}")
    st = new_state()
    st.inplane_size = tuple(int(v) for v in _f(p.inplaneSize).ravel())
    st.xform = _f(p.alignXform)
    for values, want in zip(_items(p.guiValues), _items(p.guiXforms)):
        texts = ["" if is_empty(v) else str(v) for v in _items(values)]
        st.gui.trans, st.gui.rot = texts[:3], texts[3:]
        np.testing.assert_allclose(C._get_gui_xform(st), _f(want), rtol=0, atol=1e-12,
                                   err_msg=str(texts))


# ==============================================================================================
# B. the real pair
# ==============================================================================================
def _part_b(ref):
    b = ref.get("b")
    if b is None or (not is_empty(b.get("error")) and b.error):
        pytest.skip("mralign_check's part B did not run: "
                    + ("" if b is None else str(b.get("error"))))
    return b


def _real(ref):
    """Part B's record, the example session's Anatomy/anat01_mr_0050.nii and the example
    subject's canonical volume (its surfRelax folder's *_mprage_pp.img): MRPY_TEST_SESSION,
    MRPY_TEST_SURFRELAX (tests/_example_data.py)."""
    b = _part_b(ref)
    session = _example_data.data_path("MRPY_TEST_SESSION")
    surf = _example_data.data_path("MRPY_TEST_SURFRELAX")
    src = os.path.join(session, "Anatomy", "anat01_mr_0050.nii") if session else ""
    dst = sorted(glob.glob(os.path.join(glob.escape(surf), "*_mprage_pp.img"))) if surf else []
    if not (os.path.isfile(src) and len(dst) == 1):
        pytest.skip("the real pair is not available here")
    return b, src, dst[0]


def _in_recorders(path):
    """Whether MATLAB's which() answer is a file in mralign_check's 'recorders' folder."""
    parts = re.split(r"[\\/]", "" if path is None else str(path))
    return len(parts) >= 2 and parts[-2] == "recorders"


def _recorded(b, section, key):
    """A section's recorder notes -- 'em' (estMotion3's calls) or 'icc' (intensityContrast-
    Correction's) --, skipping with the reason when the recorders did not shadow MATLAB's
    functions or noted nothing (test_real_recorders_in_place fails then)."""
    for name, field in (("estMotion3", "whichEstMotion3"),
                        ("intensityContrastCorrection", "whichICC")):
        if not _in_recorders(b.get(field)):
            pytest.skip(f"mralign_check's recorder did not shadow {name} (which: "
                        f"{b.get(field)!s}): MATLAB's calls were not noted")
    items = _items(section.get(key))
    if not items:
        pytest.skip(f"mralign_check's recorder noted no {key!r} call in this section")
    return items


def _load(src, dst):
    from mrpytools.io.nifti import read_nifti
    st = new_state(read_only=True)
    v, hv = read_nifti(dst)
    i, hi = read_nifti(src)
    st.volume, st.volume_hdr, st.inplanes, st.inplane_hdr = v, hv, i, hi
    st.vol_size, st.inplane_size = v.shape, i.shape
    st.volume_voxel_size = np.ravel(hv.pixdim)[1:4].astype(float)
    st.inplane_voxel_size = np.ravel(hi.pixdim)[1:4].astype(float)
    st.xform = np.linalg.solve(np.asarray(hv.qform44, float), np.asarray(hi.qform44, float))
    st.xform_ic_correction = st.xform.copy()
    return st, hv, hi


def _corner_error(a, b, size):
    corners = np.array([[x, y, z, 1] for x in (0, size[0] - 1) for y in (0, size[1] - 1)
                        for z in (0, size[2] - 1)], dtype=float).T
    return float(np.max(np.linalg.norm((_f(a) @ corners - _f(b) @ corners)[:3], axis=0)))


def _section(b, name):
    s = b.get(name)
    if s is None or (not is_empty(s.get("error")) and s.get("error")):
        pytest.skip(f"MATLAB's {name} section failed: {None if s is None else s.get('error')}")
    return s


def test_real_load(ref):
    b, src, dst = _real(ref)
    L = _section(b, "load")
    st, hv, hi = _load(src, dst)
    if b.get("defaultPrecision") is not None:       # (pinned by the check since 2026-12-01)
        assert str(b.defaultPrecision) == "double"
    assert str(L.volumeClass) == "double" and str(L.inplanesClass) == "double"
    np.testing.assert_array_equal(_f(L.volSize).ravel(), st.volume.shape)
    np.testing.assert_array_equal(_f(L.inplaneSize).ravel(), st.inplanes.shape)
    np.testing.assert_array_equal(_f(L.volumeVoxelSize).ravel(), st.volume_voxel_size)
    np.testing.assert_array_equal(_f(L.inplaneVoxelSize).ravel(), st.inplane_voxel_size)
    np.testing.assert_allclose(st.xform, _f(L.xform), rtol=0, atol=1e-10)
    stored = np.linalg.solve(np.asarray(hv.sform44, float), np.asarray(hi.sform44, float))
    np.testing.assert_allclose(stored, _f(L.xformFromLoad), rtol=0, atol=1e-10)
    np.testing.assert_array_equal(nm.clip_range(st.volume), _f(L.volumeClip).ravel())
    np.testing.assert_array_equal(nm.clip_range(st.inplanes), _f(L.inplanesClip).ravel())
    np.testing.assert_allclose(float(np.sum(st.volume)), float(L.volumeSum), rtol=1e-14)
    np.testing.assert_array_equal(_f(L.guiXform), np.eye(4))


def test_real_recorders_in_place(ref):
    """mralign_check shadows estMotion3 and intensityContrastCorrection with recorders (a
    'recorders' folder put first on the path): which() of both must name a file there, or part
    B's per-call notes -- every step's M, every fit -- are not MATLAB's calls (the tests that use
    them skip, saying why). The data are not needed for this one."""
    b = _part_b(ref)
    for name, field in (("estMotion3", "whichEstMotion3"),
                        ("intensityContrastCorrection", "whichICC")):
        assert _in_recorders(b.get(field)), \
            f"which('{name}') in MATLAB was {b.get(field)!s}, not the recorder"
    c = _section(b, "coarse")
    assert _items(c.em) and len(_items(c.icc)) == len(_items(c.em)) + 2, \
        "the coarse run's notes: one fit per estMotion3 call, plus the source's and the final one"


def test_real_coarse_first_iteration(ref):
    """The coarse run's first estMotion3 call: on MATLAB's own inputs (kept whole), and the
    port's inputs -- the source corrected (with MATLAB's fit) and reduced, the destination
    reduced, resampled and corrected -- against MATLAB's."""
    b, src, dst = _real(ref)
    c = _section(b, "coarse")
    em = _recorded(b, c, "em")
    icc = _recorded(b, c, "icc")
    first = em[0]
    mask = None if is_empty(first.get("mask")) else np.asarray(first.mask, dtype=bool)
    crop = None if is_empty(first.get("crop")) else _f(first.crop)
    M = R.est_motion3(_f(first.vol1), _f(first.vol2), bool(first.rotFlag), bool(first.robustFlag),
                      bool(first.phaseFlag), crop, float(first.CB), float(first.SC), mask)
    _close(M, first.M, "estMotion3 on MATLAB's inputs", rtol=1e-8, atol=1e-10)
    st, hv, hi = _load(src, dst)
    inp = nm.intensity_contrast_correction(st.inplanes, None, fit=_f(icc[0].p).ravel(),
                                           disp=lambda t: None)
    inp, inp_rm = nm.mr_reduce_volume(inp, st.inplane_voxel_size, st.min_coarse_voxel_size,
                                      disp=lambda t: None)
    _close(inp, first.vol1, "the corrected, reduced source", atol=1e-10)
    vol, vol_rm = nm.mr_reduce_volume(st.volume, st.volume_voxel_size, st.min_coarse_voxel_size,
                                      disp=lambda t: None)
    xform = np.linalg.solve(vol_rm, st.xform) @ inp_rm
    vi = nm.interp_volume(vol, xform, inp.shape)
    m = C._nonzero_mask(vi)                          # (MATLAB: NaN set to 0, then logical)
    vic = nm.intensity_contrast_correction(vi, None, fit=_f(icc[1].p).ravel(),
                                           disp=lambda t: None)
    _close(vic, first.vol2, "the destination resampled and corrected", atol=1e-9)
    if mask is not None:
        src_mask = nm.mr_reduce_volume(C._nonzero_mask(st.inplanes).astype(float),
                                       st.inplane_voxel_size, st.min_coarse_voxel_size,
                                       disp=lambda t: None)[0] > .8
        np.testing.assert_array_equal(m & src_mask, mask)
    # the fits from MATLAB's histograms: the same searches
    for k, rec in enumerate(icc[:2]):
        p = mlab.fminsearch(nm.err_gauss_rob, _f(rec.pinit).ravel(), nm.ICC_FMINSEARCH_OPTIONS,
                            _f(rec.x).ravel(), _f(rec.h).ravel(), disp=lambda t: None)[0]
        np.testing.assert_allclose(p, _f(rec.p).ravel(), rtol=1e-10, atol=1e-12,
                                   err_msg=f"fit {k + 1}")


def _reductions(st, resolution):
    """computeAlignment's reduction matrices and the reduced, unpadded source size (Reverse
    Contrast off, as in mralign_check)."""
    if resolution == "coarse":
        min_vol = min_inp = st.min_coarse_voxel_size
    else:
        min_vol, min_inp = 0, st.min_fine_voxel_size
    rv = nm.reduction_factor(st.volume_voxel_size, min_vol)
    ri = nm.reduction_factor(st.inplane_voxel_size, min_inp)
    vol_rm = np.eye(4) if rv is None else np.diag(np.r_[rv, 1.0])
    inp_rm = np.eye(4) if ri is None else np.diag(np.r_[ri, 1.0])
    step = [1, 1, 1] if ri is None else [int(r) for r in ri]
    size = tuple(len(range(0, int(n), f)) for n, f in zip(st.inplanes.shape[:3], step))
    return vol_rm, inp_rm, size


def _step_disp(M, size):
    """computeAlignment's maxdisp of an estMotion3 step (x and y swapped as it swaps them)."""
    S = C.PERMUTE_M @ _f(M) @ C.PERMUTE_M
    s = np.asarray(size, dtype=float)
    return float(np.linalg.norm(s - S[:3, :3] @ s) + np.linalg.norm(S[:3, 3]))


def _history(x0, Ms, vol_rm, inp_rm):
    """The alignment after each step, as computeAlignment composes it: ``xform = xform *
    (permuteM * M * permuteM)`` in the reduced spaces, ``volumeReductionMatrix * xform /
    inplanesReductionMatrix`` back."""
    out, X = [], np.linalg.solve(vol_rm, x0) @ inp_rm
    for M in Ms:
        X = X @ (C.PERMUTE_M @ _f(M) @ C.PERMUTE_M)
        out.append(vol_rm @ X @ np.linalg.inv(inp_rm))
    return out


def _port_run(st, resolution, monkeypatch, fits=None):
    """The port's computeAlignment(resolution), MATLAB's questions answered with their default
    (as mralign_check's stand-in questdlg answers). ``fits``: MATLAB's intensityContrastCorrection
    fits in call order -- the source's, one per iteration, the final one --, given to the port's
    calls by their role (an iteration MATLAB did not make keeps the port's own fit). Returns
    (run, msgs, questions, Ms), Ms the estMotion3 outputs in its [y,x,z] convention, as MATLAB's
    recorder notes them."""
    Ms, roles = [], []
    real_em, real_icc = C.est_motion3, nm.intensity_contrast_correction
    holder = {}

    def em(*a, **k):
        Ms.append(real_em(*a, **k))
        return Ms[-1]

    def icc(v, crop=None, *a, **k):
        it = holder["run"].iterations
        if not roles:
            role, fit = "source", None if fits is None else fits[0]
        elif it != roles[-1][1]:
            n_m = None if fits is None else len(fits) - 2
            role, fit = "iteration", (None if fits is None or it > n_m else fits[it])
        else:
            role, fit = "final", None if fits is None else fits[-1]
        roles.append((role, it))
        if fit is not None:
            k["fit"] = _f(fit).ravel()
        return real_icc(v, crop, *a, **k)
    monkeypatch.setattr(C, "est_motion3", em)
    monkeypatch.setattr(nm, "intensity_contrast_correction", icc)
    run = holder["run"] = C.AlignmentRun(st, resolution)
    msgs, questions = [], []
    try:
        while True:
            ev = run.step()
            if ev[0] == "question":
                questions.append(ev[2])
                run.answer(ev[4])
            elif ev[0] == "message":
                msgs.append(ev[2])
            elif ev[0] == "done":
                break
    finally:
        monkeypatch.undo()
    assert [r for r, _ in roles] == ["source"] + ["iteration"] * run.iterations + ["final"]
    return run, msgs, questions, Ms


def _compare_runs(label, st0_xform, port_Ms, port_final, matlab_Ms, matlab_final, vol_rm, inp_rm,
                  size, full_size, m_tol, x_tol, disp_tol):
    """Two runs that should make the same steps (the port's with MATLAB's fits): each step's M
    within ``m_tol``, then -- the same number of steps -- the results within ``x_tol`` voxel
    (where they put the source's corners); or one step more on one side, which only a step
    within ``disp_tol`` of computeAlignment's 0.1 threshold explains: its two displacements
    straddle 0.1, and the runs agree where the shorter one stopped. Prints what it measured."""
    n_p, n_m = len(port_Ms), len(matlab_Ms)
    n = min(n_p, n_m)
    hp = _history(st0_xform, port_Ms, vol_rm, inp_rm)
    hm = _history(st0_xform, matlab_Ms, vol_rm, inp_rm)
    dM = [float(np.max(np.abs(_f(port_Ms[k]) - _f(matlab_Ms[k])))) for k in range(n)]
    dX = [_corner_error(hp[k], hm[k], full_size) for k in range(n)]
    print(f"{label}: port {n_p} steps, MATLAB {n_m}; max |dM| per step "
          f"{['%.1e' % v for v in dM]}; corners {['%.1e' % v for v in dX]}")
    # MATLAB's record is its run: its result is the product of the steps it noted
    assert _corner_error(hm[-1], matlab_final, full_size) < 1e-6, \
        f"{label}: MATLAB's xform is not the product of its noted steps"
    assert _corner_error(hp[-1], port_final, full_size) < 1e-6
    for k in range(n):
        np.testing.assert_allclose(_f(port_Ms[k]), _f(matlab_Ms[k]), rtol=m_tol, atol=m_tol,
                                   err_msg=f"{label}: step {k + 1}")
    if n_p == n_m:
        err = _corner_error(port_final, matlab_final, full_size)
        assert err < x_tol, f"{label}: the results {err:.2e} voxel apart"
        return
    assert abs(n_p - n_m) == 1, f"{label}: {n_p} steps against MATLAB's {n_m}"
    d_p, d_m = _step_disp(port_Ms[n - 1], size), _step_disp(matlab_Ms[n - 1], size)
    assert min(d_p, d_m) <= C.MINDISP < max(d_p, d_m) and abs(d_p - d_m) <= disp_tol, \
        f"{label}: step {n} displaced {d_p} (port) and {d_m} (MATLAB): not a stop at the threshold"
    assert dX[n - 1] < x_tol


def test_real_coarse_run(ref, monkeypatch):
    """The whole coarse run with MATLAB's fits given to the port's intensity corrections: the
    same steps (each M to 1e-6), the same number, the result to 1e-3 voxel (module docstring);
    MATLAB's message boxes and questions in order, guiXform, the corrected volume's size."""
    b, src, dst = _real(ref)
    c = _section(b, "coarse")
    em = _recorded(b, c, "em")
    fits = _recorded(b, c, "icc")
    st, hv, hi = _load(src, dst)
    x0 = st.gui_xform @ st.xform
    vol_rm, inp_rm, size = _reductions(st, "coarse")
    run, msgs, questions, Ms = _port_run(st, "coarse", monkeypatch, [r.p for r in fits])
    _compare_runs("coarse (MATLAB's fits)", x0, Ms, st.xform, [r.M for r in em], _f(c.xform),
                  vol_rm, inp_rm, size, st.inplanes.shape, m_tol=1e-6, x_tol=1e-3, disp_tol=1e-4)
    # MATLAB's message boxes (mrReduceVolume's, 'Please wait: ...') and questions, in order
    assert msgs == [str(m) for m in _items(c.msgs)]
    assert questions == [str(q.text) for q in _items(c.questions)]
    np.testing.assert_array_equal(st.gui_xform, _f(c.guiXform))
    np.testing.assert_array_equal(st.corrected_volume.shape, _f(c.correctedVolumeSize).ravel())


def test_real_coarse_run_own_fits(ref, monkeypatch):
    """The coarse run as a user makes it (the port's own fits): fminsearch's paths part from
    MATLAB's at near ties, which moves the result by up to ~0.1 voxel and the stop by a few
    iterations (module docstring): the result to 0.25 voxel, converged, the counts printed."""
    b, src, dst = _real(ref)
    c = _section(b, "coarse")
    em = _recorded(b, c, "em")
    st, hv, hi = _load(src, dst)
    run, msgs, questions, Ms = _port_run(st, "coarse", monkeypatch)
    err = _corner_error(st.xform, c.xform, st.inplanes.shape)
    print(f"coarse (own fits): port {run.iterations} iterations, MATLAB {len(em)}; result "
          f"{err:.2e} voxel from MATLAB's")
    assert err < 0.25
    assert run.maxdisp <= C.MINDISP and not questions
    assert msgs == [str(m) for m in _items(c.msgs)]


def test_real_fine_first_iteration(ref):
    """The fine run (from MATLAB's coarse result): the source corrected at full resolution, the
    destination resampled and corrected, the mask -- MATLAB's three slices of each -- and the
    first M."""
    b, src, dst = _real(ref)
    f = _section(b, "fine")
    coarse = _section(b, "coarse")
    st, hv, hi = _load(src, dst)
    st.xform = _f(coarse.xform)
    first = _recorded(b, f, "em")[0]
    icc = _recorded(b, f, "icc")
    zs = _f(first.slices).astype(int).ravel() - 1
    inp = nm.intensity_contrast_correction(st.inplanes, None, fit=_f(icc[0].p).ravel(),
                                           disp=lambda t: None)
    _close(inp[:, :, zs], first.vol1Slices, "fine: the corrected source", atol=1e-10)
    vi = nm.interp_volume(st.volume, st.xform, inp.shape)
    mask = C._nonzero_mask(vi) & C._nonzero_mask(st.inplanes)    # (NaN set to 0, then logical)
    if not is_empty(first.get("maskSlices")):
        np.testing.assert_array_equal(mask[:, :, zs], np.asarray(first.maskSlices, dtype=bool))
    vic = nm.intensity_contrast_correction(vi, None, fit=_f(icc[1].p).ravel(),
                                           disp=lambda t: None, overwrite_input=True)
    del vi
    _close(vic[:, :, zs], first.vol2Slices, "fine: the destination corrected", atol=1e-9)
    np.testing.assert_allclose(float(np.sum(vic[~np.isnan(vic)])), float(first.sum2),
                               rtol=1e-11)
    M = R.est_motion3(inp, vic, True, True, False, None, 2.5, 2, mask)
    _close(M, first.M, "fine: the first M", rtol=1e-6, atol=1e-8)


@pytest.mark.skipif(os.environ.get("MRPY_SLOW_TESTS") != "1",
                    reason="the whole fine run on the real pair: MRPY_SLOW_TESTS=1")
def test_real_fine_run(ref, monkeypatch):
    """The whole fine run (from MATLAB's coarse result, NIter as MATLAB's) with MATLAB's fits
    given to the port's intensity corrections: the same steps and number of them, each M to
    1e-5, the result to 1e-2 voxel -- ten times looser than the coarse run's: its 20 iterations
    do not converge on this pair, so how the iteration carries rounding along was not measured
    (the printed differences can tighten it); the blockwise least squares (2.7 million
    equations) against MATLAB's pinv."""
    b, src, dst = _real(ref)
    f = _section(b, "fine")
    coarse = _section(b, "coarse")
    em = _recorded(b, f, "em")
    fits = _recorded(b, f, "icc")
    st, hv, hi = _load(src, dst)
    st.xform = _f(coarse.xform)
    st.n_iter = int(b.fineNIter)
    st.display_alignment_steps = False
    x0 = st.gui_xform @ st.xform
    vol_rm, inp_rm, size = _reductions(st, "fine")
    run, msgs, questions, Ms = _port_run(st, "fine", monkeypatch, [r.p for r in fits])
    _compare_runs("fine (MATLAB's fits)", x0, Ms, st.xform, [r.M for r in em], _f(f.xform),
                  vol_rm, inp_rm, size, st.inplanes.shape, m_tol=1e-5, x_tol=1e-2, disp_tol=1e-3)
    assert questions == [str(q.text) for q in _items(f.questions)]


def test_real_check_alignment(ref):
    b, src, dst = _real(ref)
    k = _section(b, "check")
    st, hv, hi = _load(src, dst)
    st.xform = _f(k.xform)
    st.gui_xform = _f(k.guiXform)
    inp, vol, mos = C.check_alignment(st, 1, disp=lambda t: None)
    z = int(k.slice) - 1
    np.testing.assert_array_equal(mos.shape, _f(k.dims).ravel())
    # (each intensity correction runs its own fit here: within the fits' tolerance)
    _close(inp[:, :, z], k.inplanesMid, "checkAlignment: the source", atol=5e-3)
    _close(vol[:, :, z], k.volumeMid, "checkAlignment: the volume", atol=5e-3)
    _close(mos[:, :, z], k.mosaicMid, "checkAlignment: the mosaic", atol=5e-3)
    assert int(np.isnan(vol).sum()) == int(k.volumeNaN)
    np.testing.assert_array_equal(st.xform_ic_correction, st.composed_xform)
