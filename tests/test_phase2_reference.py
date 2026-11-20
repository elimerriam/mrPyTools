"""Compare the reference renderer (mrpytools.render) with MATLAB's refreshMLRDisplay
(validation/phase2_check.m). Skipped until validation/reference_phase2.mat exists.

Tolerances: arrays were saved in single precision by MATLAB (~1e-7 relative). Colormap
lookups can flip one index at exact rounding ties (e.g. nearest-neighbour coordinates landing
on .5 through a different floating-point summation order), so a tiny fraction of image pixels
(<= 0.1%) may differ; each render's summary is printed (pytest -s) either way.
"""

import os

import numpy as np
import pytest

import _phase2 as P2
from _phase1 import VALIDATION_DIR
from mrpytools.core.lastview import mr_open_window
from mrpytools.core.mlr import mlr, open_session
from mrpytools.io import matfile
from mrpytools.io.matfile import MatStruct, as_list

REF = os.path.join(VALIDATION_DIR, "reference_phase2.mat")


@pytest.fixture(scope="module")
def ref():
    if not os.path.isfile(REF):
        pytest.skip("validation/reference_phase2.mat not found (run validation/phase2_check.m in MATLAB)")
    return matfile.loadmat(REF)["ref"]


def _get(s, k):
    return s[k] if isinstance(s, MatStruct) and k in s else None


@pytest.mark.session
def test_renders_match_matlab(ref, session_dir, monkeypatch):
    from mrpytools.core import prefs
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    # use MATLAB's display preferences (the rendering depends on them)
    saved = {}
    if "prefs" in ref:
        for k in ("interpMethod", "colorBlending", "multiSliceProjectionMethod", "corticalDepthBins",
                  "baseNaNsColor", "overlayRangeBehaviour", "selectedROIColor",
                  "roiCorticalDepthDisplayRatio"):
            if k in ref.prefs:
                saved[k] = prefs.get_pref(k)
                prefs.set_pref(k, ref.prefs[k])
    try:
        open_session(session_dir)
        v = mr_open_window(figure=1.0)
        fig_color = None
        if "figColor" in ref and ref.figColor is not None:
            fig_color = np.ravel(np.asarray(ref.figColor, dtype=float))
        caps, errors = P2.replay(v, fig_color=fig_color)
    finally:
        for k, val in saved.items():
            prefs.set_pref(k, val)
        mlr.reset()
    failures, report = [], []
    m_err = set()
    se = ref.stepErrors
    if se is not None and np.size(se):
        se = np.asarray(se, dtype=object).reshape(-1, 2)
        m_err = {int(np.ravel(se[i, 0])[0]) for i in range(se.shape[0])}
    if m_err != set(errors):
        failures.append(f"step errors differ: MATLAB {sorted(m_err)} vs Python {errors}")
    labels = [str(x) for x in as_list(ref.labels)]
    for label, mr in zip(labels, as_list(ref.renders)):
        if label not in caps:
            failures.append(f"[{label}] not rendered in Python ({errors})")
            continue
        pr = caps[label]
        report.append(f"--- {label}")
        if _get(mr, "kind") == "masklinear":
            # linear sampling returns NaN outside [1, n]. When the base grid coincides with the
            # scan grid, border pixels land exactly on 1 or n and the last bit of base2scan
            # (MATLAB's inv vs numpy's) decides: measured on vol_linear, the first image row maps
            # to scan row 168 = n exactly in Python and 168+ulp in MATLAB (203 px, 0.6%).
            # 'nearest' (the default) rounds first and is immune. Allow 2%, reported.
            checks = [("values", 1e-5, 1e-5, 0.02)]
            m_masks, p_masks = np.squeeze(np.asarray(mr.masks, bool)), np.squeeze(np.asarray(pr["masks"], bool))
            if m_masks.shape != p_masks.shape:
                failures.append(f"[{label}] masks shape {m_masks.shape} vs {p_masks.shape}")
            else:
                n = int(np.sum(m_masks != p_masks))
                report.append(f"    masks: {n}/{m_masks.size} differ")
                if n > 0.02 * m_masks.size:
                    failures.append(f"[{label}] masks differ ({n} elements)")
        else:
            checks = [("img", 1e-5, 0.0, 1e-3), ("baseIm", 1e-4, 1e-6, 0.0), ("baseRGB", 1e-5, 0.0, 1e-3),
                      ("cursliceBaseCoords", 1e-3, 0.0, 0.0), ("overlayIm", 1e-5, 1e-5, 1e-3),
                      ("overlayRGB", 1e-5, 0.0, 1e-3), ("alphaMaps", 1e-5, 0.0, 1e-3),
                      ("colorRange", 1e-5, 1e-6, 0.0), ("overlayCoords", 1e-3, 0.0, 1e-3)]
        for name, atol, rtol, frac in checks:
            summary, fail = P2.compare_field(label, name, _get(mr, name), pr.get(name), atol, rtol, frac)
            if summary:
                report.append("    " + summary)
            if fail:
                failures.append(fail)
        if _get(mr, "kind") != "masklinear":
            m_rois = as_list(mr.rois) if mr.rois is not None else []
            p_rois = {q["num"]: q for q in pr["rois"]}
            m_nums = {int(np.ravel(q.num)[0]) for q in m_rois}
            if m_nums != set(p_rois):
                failures.append(f"[{label}] visible ROIs: MATLAB {sorted(m_nums)} vs Python {sorted(p_rois)}")
            for q in m_rois:
                num = int(np.ravel(q.num)[0])
                pq = p_rois.get(num)
                if pq is None:
                    failures.append(f"[{label}] ROI {num} missing in Python")
                    continue
                for name in ("color", "linesX", "linesY", "vertices"):
                    summary, fail = P2.compare_field(label, f"roi{num}.{name}", _get(q, name), pq.get(name), 1e-9)
                    if fail:
                        failures.append(fail)
    print("\n".join(report))
    assert not failures, f"{len(failures)} failure(s):\n" + "\n".join(failures[:60])


def test_primitives_match_matlab(ref):
    """MATLAB's own answers for the interpolation/rotation behaviours the renderer relies on."""
    from mrpytools.render.imgproc import conv2_same, interp2, interp3, mr_im_rotate, mround
    if "primitives" not in ref:
        pytest.skip("reference_phase2.mat predates the primitives section")
    p = ref.primitives
    A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, np.nan]])
    V = np.arange(1, 25, dtype=float).reshape((2, 3, 4), order="F")
    Vn = V.copy(); Vn[1, 1, 1] = np.nan
    B = np.ones((6, 8)); B[:, -1] = np.nan; B[2, 3] = np.nan
    magic4 = np.array([[16, 2, 3, 13], [5, 11, 10, 8], [9, 7, 6, 12], [4, 14, 15, 1]], dtype=float)
    magic6 = np.array([[35, 1, 6, 26, 19, 24], [3, 32, 7, 21, 23, 25], [31, 9, 2, 22, 27, 20],
                       [8, 28, 33, 17, 10, 15], [30, 5, 34, 12, 14, 16], [4, 36, 29, 13, 18, 11]], dtype=float)
    mine = {
        "interp2LinearNaN": interp2(A, [1, 2, 3, 2, 1.5], [2, 2, 2, 3, 2.5], "linear"),
        "interp2NearestTies": interp2(magic4, [2.5, 1.5, 3.5, 2], [1, 2.5, 3.5, 1.5], "nearest"),
        "interp3LinearNaN": interp3(Vn, [2, 2, 1.5, 3], [1, 2, 1.5, 2], [2, 2, 1.5, 4], "linear"),
        "interp3NearestTies": interp3(V, [1.5, 2.5], [1.5, 1.5], [2.5, 3.5], "nearest"),
        "rot90NearestOddEven": mr_im_rotate(np.arange(1, 21, dtype=float).reshape((5, 4), order="F"), 90, "nearest", "loose"),
        "rot90BilinearNaN": mr_im_rotate(B, 90, "bilinear", "loose"),
        "rot30Bilinear": mr_im_rotate(np.arange(1, 43, dtype=float).reshape((6, 7), order="F"), 30, "bilinear", "crop"),
        "rot73NearestLoose": mr_im_rotate(np.arange(1, 43, dtype=float).reshape((6, 7), order="F"), 73.2558, "nearest", "loose"),
        "conv2Same": conv2_same(magic6, np.ones((4, 4))),
        "roundHalf": mround([0.5, 1.5, 2.5, -0.5, -2.5, 0.49999999999999994]),
    }
    bad = []
    for k, val in mine.items():
        m = np.squeeze(np.asarray(p[k], dtype=float))
        q = np.squeeze(np.asarray(val, dtype=float))
        if m.shape != q.shape or not np.allclose(m, q, atol=1e-12, equal_nan=True):
            bad.append(f"{k}: MATLAB {np.array2string(m, precision=4)} vs Python {np.array2string(q, precision=4)}")
    assert not bad, "\n".join(bad)
