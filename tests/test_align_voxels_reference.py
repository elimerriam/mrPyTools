"""MATLAB's own Compute Alignment on a source whose voxels are not cubes: suite 'mralignvoxels'
of tests/_reference.py -- validation/reference_mralignvoxels.mat, which validation/
mralign_check.m's part B writes for the synthetic pair of tools/mralign_voxels_pair.py (the tests
skip while the file is missing; README.md, "mrAlign validation against MATLAB").

The pair: a head-like phantom of 1.5 mm cubes and a source of 1.5 x 1.5 x 4.5 mm voxels cut out
of it after a rigid-body motion that the two headers do not know, so the true alignment is
known. MATLAB's estMotion3 gets no voxel size: its rigid-body motion is a rotation and a
translation of voxel coordinates, which is no rigid-body motion in millimetres on such voxels
(docs/differences/mralign.md, "the rigid-body motion is estimated in millimetres"). The tests:

* MATLAB loaded the very pair the tool makes again here (sizes, voxel sizes, sums, the alignment
  of the two headers);
* MATLAB's result, as MATLAB computed it: every estMotion3 step a rotation of voxel coordinates,
  and the alignment after Compute Coarse Alignment and Compute Alignment millimetres from the
  true one and no rigid-body transformation in mm -- while the port's default, on the same pair,
  ends within a few tenths of a millimetre and rigid;
* the port with ``matlab=True`` makes MATLAB's steps: with MATLAB's intensity-correction fits
  given to its corrections each step of the coarse run agrees to 1e-6 and its result to 1e-3
  voxel, the fine run ten times looser (the tolerances of tests/test_align_reference.py, whose
  helpers these tests use, for the real pair: how a run carries rounding along was measured
  there for the coarse run only -- the differences are printed, to tighten them), and with its
  own fits -- as a user runs it -- it ends where MATLAB ends.

The source has 20 slices, so that computeAlignment's padding of fewer than 16 slices plays no
part here (tests/test_align_compute.py runs a padded source in the port).
"""

import importlib.util
import os

import numpy as np
import pytest

import test_align_reference as A        # (its helpers for mralign_check's part B)
from _reference import SUITES, reference
from mrpytools.align import compute as C

pytestmark = pytest.mark.matlab_reference("mralignvoxels")

_TOOL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools",
                     "mralign_voxels_pair.py")


def _tool():
    spec = importlib.util.spec_from_file_location("mralign_voxels_pair", _TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


P = _tool()
_f = A._f


@pytest.fixture(scope="module")
def ref():
    if "mralignvoxels" not in SUITES:
        pytest.skip("suite 'mralignvoxels' not registered in tests/_reference.py yet")
    return reference("mralignvoxels")


@pytest.fixture(scope="module")
def pair():
    return P.make_pair()


def test_matlab_loaded_the_pair(ref, pair):
    """MATLAB read the files tools/mralign_voxels_pair.py writes: the arrays made again here
    (the generator is seeded), the voxel sizes, the alignment of the two headers; the options of
    the run (robust, rigid body, no Reverse Contrast, Ignore Zero Voxels)."""
    b = A._part_b(ref)
    L = A._section(b, "load")
    st = P.state_of(pair)
    assert str(L.volumeClass) == "double" and str(L.inplanesClass) == "double"
    np.testing.assert_array_equal(_f(L.volSize).ravel(), st.volume.shape)
    np.testing.assert_array_equal(_f(L.inplaneSize).ravel(), st.inplanes.shape)
    np.testing.assert_array_equal(_f(L.volumeVoxelSize).ravel(), st.volume_voxel_size)
    np.testing.assert_array_equal(_f(L.inplaneVoxelSize).ravel(), st.inplane_voxel_size)
    np.testing.assert_allclose(float(np.sum(st.volume)), float(L.volumeSum), rtol=1e-12)
    np.testing.assert_allclose(float(np.sum(st.inplanes)), float(L.inplanesSum), rtol=1e-12)
    np.testing.assert_allclose(st.xform, _f(L.xform), rtol=0, atol=1e-10)
    np.testing.assert_array_equal(_f(L.guiXform), np.eye(4))
    np.testing.assert_array_equal(_f(L.options).ravel(), [1, 1, 0, 1, 0])
    for name, field in (("estMotion3", "whichEstMotion3"),
                        ("intensityContrastCorrection", "whichICC")):
        assert A._in_recorders(b.get(field)), \
            f"which('{name}') in MATLAB was {b.get(field)!s}, not the recorder"


def test_matlabs_alignment_is_no_rigid_body_in_mm(ref, pair):
    """What MATLAB computed. Each of its estMotion3 steps is a rotation and a translation of
    voxel coordinates (an orthogonal 3 x 3), with the rotation flag on; its alignment after the
    coarse and the fine run is millimetres from the true one at the source's corners and no
    rigid-body transformation in mm (the port measures 4.2 mm and 1.0 mm for its own
    ``matlab=True`` run), though xformIsRigidBody says 1. The port's default on the same pair:
    within 0.4 mm of the true alignment (measured 0.20), a rigid body in mm."""
    b = A._part_b(ref)
    st = P.state_of(pair)
    coarse, fine = A._section(b, "coarse"), A._section(b, "fine")
    for label, section in (("coarse", coarse), ("fine", fine)):
        for k, r in enumerate(A._recorded(b, section, "em")):
            M = _f(r.M)
            assert bool(r.rotFlag) and bool(r.robustFlag) and not bool(r.phaseFlag)
            np.testing.assert_allclose(M[:3, :3].T @ M[:3, :3], np.eye(3), rtol=0, atol=1e-10,
                                       err_msg=f"{label} step {k + 1}")
    err, misfit = P.distances(st, _f(fine.xform), pair)
    start = P.distances(st, st.xform, pair)[0]
    print(f"MATLAB: from the headers {start:.2f} mm; after its coarse and fine runs {err:.2f} mm "
          f"from the true alignment, {misfit:.2f} mm off a rigid body")
    assert err > 2.0 and misfit > 0.5, (err, misfit)
    assert bool(fine.xformIsRigidBody)
    ours = P.align(st)
    err, misfit = P.distances(st, ours[1], pair)
    print(f"mrPyTools' default: {err:.2f} mm from the true alignment, {misfit:.1e} mm off a "
          "rigid body")
    assert err < 0.4 and misfit < 1e-6, (err, misfit)


def _replay(b, section, name, st, monkeypatch, m_tol=1e-6, x_tol=1e-3, disp_tol=1e-4):
    """One of MATLAB's runs made again by the port with ``matlab=True`` and MATLAB's
    intensity-correction fits: the same steps, the same messages and questions."""
    em = A._recorded(b, section, "em")
    fits = A._recorded(b, section, "icc")
    x0 = st.gui_xform @ st.xform
    vol_rm, inp_rm, size = A._reductions(st, name)
    monkeypatch.setattr(C, "MATLAB_VOXEL_RIGID", True)      # (_port_run undoes it at its end)
    run, msgs, questions, Ms = A._port_run(st, name, monkeypatch, [r.p for r in fits])
    assert run.matlab and run.voxel_size is None
    A._compare_runs(f"{name} (MATLAB's fits)", x0, Ms, st.xform, [r.M for r in em],
                    _f(section.xform), vol_rm, inp_rm, size, st.inplanes.shape, m_tol=m_tol,
                    x_tol=x_tol, disp_tol=disp_tol)
    assert msgs == [str(m) for m in A._items(section.msgs)]
    assert questions == [str(q.text) for q in A._items(section.questions)]


def test_port_with_matlab_true_makes_matlabs_steps(ref, pair, monkeypatch):
    """The coarse run, then the fine run from MATLAB's coarse result (NIter as MATLAB's), each
    with MATLAB's fits: every estMotion3 step to 1e-6 and the result to 1e-3 voxel for the
    coarse run, ten times looser for the fine one (module docstring); MATLAB's message boxes
    and questions -- the port says nothing more with matlab=True."""
    b = A._part_b(ref)
    coarse, fine = A._section(b, "coarse"), A._section(b, "fine")
    st = P.state_of(pair)
    _replay(b, coarse, "coarse", st, monkeypatch)
    st = P.state_of(pair)
    st.xform = _f(coarse.xform)
    st.n_iter = int(b.fineNIter)
    _replay(b, fine, "fine", st, monkeypatch, m_tol=1e-5, x_tol=1e-2, disp_tol=1e-3)


def test_port_with_matlab_true_ends_where_matlab_ends(ref, pair):
    """As a user runs it -- the port's own fits, both runs one after the other: fminsearch's
    paths part from MATLAB's at near ties (tests/test_align_reference.py's docstring: up to
    0.1 voxel for one run of the real pair), so the result of the two runs is compared to half
    a destination voxel (0.75 mm; MATLAB's result should be some 4 mm from the true alignment),
    the distance printed."""
    b = A._part_b(ref)
    fine = A._section(b, "fine")
    st = P.state_of(pair)
    ours = P.align(st, matlab=True)
    apart = A._corner_error(ours[1], fine.xform, st.inplanes.shape)
    print(f"matlab=True, the port's own fits: {apart:.2e} destination voxel from MATLAB's "
          "alignment at the source's corners")
    assert apart < 0.5
    err, misfit = P.distances(st, ours[1], pair)
    assert err > 2.0 and misfit > 0.5, (err, misfit)
