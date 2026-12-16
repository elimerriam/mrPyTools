"""tools/prf_compare_cv.py -- the comparison of two cross-validated pRF analyses (notes/08,
section 7 item 2) -- on synthetic sessions only (no real data is opened):

* two synthetic retinotopy concatenations (tests/_tutorial_data.py RetinotopySubject: four runs --
  wedges and rings in both directions, labelled from their mglRetinotopy stimfiles, so 2
  stratified folds holding out runs [1 3] and [2 4] --, twelve of its voxels in a 3 x 2 x 2
  scan, the second session with more noise; in the first one voxel has a NaN in run 3, so that
  the folds training on run 3 fail there), each with the ROIs lV1 (x = 1) and rV1 (x = 3) and
  three cross-validated analyses made by the driver (pRFGUI's crossval: gaussian, gaussian-css,
  gaussian-elliptical; quick prefit, levenberg-marquardt) -- the first also with an ordinary
  analysis, one of other folds, one with the GLMsingle library and a copy of the elliptical
  analysis with one held-out prediction flagged 'extreme';
* one subject: the tool's numbers equal crossval.run_differences / run_means / sign_flip_test /
  corrected_t_test called directly on the saved records (the per-voxel records too); the ROI
  restriction and the --select-by selection; the JSON; the NIfTI map (the scan's size and
  header, the values at their voxels, NaN elsewhere; it goes into the scan as it is through
  mrpytools disp-overlay's reader); each caveat said once; the session unchanged (every file's
  sha256);
* the refusals: another hrfType, another fold plan, an ordinary analysis, an output inside the
  session, the selecting analysis one of the compared ones, --threshold without --select-by,
  a subject twice -- nothing written;
* without --roi and --select-by: the warning, every voxel both fitted, the voxel with failed folds
  left out; a flagged prediction left out and counted for its model;
* two subjects (one by --session, one from a --sessions listing): the across-subject t test and
  Wilcoxon test of the subjects' ROI means, a map per subject;
* the helpers: one_sample_t against closed forms of Student's t, wilcoxon_signed_rank against an
  enumeration of the sign patterns.
"""

import hashlib
import importlib.util
import itertools
import json
import math
import os

import numpy as np
import pytest

from _session_factory import make_session
from _tutorial_data import RET_JUNK, RET_RUNS, RET_STIMFILES, RET_TR, RetinotopySubject
from mrpytools.analysis.concat import concat_tseries
from mrpytools.analysis.prf import crossval as CV
from mrpytools.analysis.prf import driver as D
from mrpytools.analysis.prf import gui as G
from mrpytools.analysis.prf import stimulus as S
from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.ui import HeadlessUI, use_ui
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import session as session_io
from mrpytools.io.matfile import MatStruct, loadmat, savemat
from mrpytools.io.nifti import read_header, read_nifti

TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")
#: the subject's voxels used (indices into its 288), placed in a 3 x 2 x 2 scan (column-major)
VOXELS = (0, 25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 287)
SHAPE = (3, 2, 2)
NAN_VOXEL = (1, 0, 1)                # (0-based) the first session's voxel with a NaN in run 3
NAN_LINEAR = 1 + NAN_VOXEL[0] + 3 * NAN_VOXEL[1] + 6 * NAN_VOXEL[2]       # 8 (1-based)
FLAGGED_LINEAR = 1                   # the voxel whose prediction cv_ell_flag flags 'extreme'
ROIS = {"lV1": 1, "rV1": 3}          # each ROI: the scan voxels with this x (1-based)


def _tool():
    spec = importlib.util.spec_from_file_location("prf_compare_cv",
                                                  os.path.join(TOOLS, "prf_compare_cv.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fit_params(v, **fit):
    """pRFGUI's defaults for scan 1 (quick prefit, levenberg-marquardt, quiet; the HRF rows
    MATLAB's dialog leaves [] while diffOfGamma is off filled in) with ``fit``."""
    p = G.pRFGUI(v=v, defaultParams=1, scanList=[1])
    p.pRFFit.quickPrefit = 1.0
    p.pRFFit.verbose = 0.0
    p.pRFFit.algorithm = "levenberg-marquardt"
    for k, val in (("amplitudeRatio", 0.3), ("timelag2", 2.0), ("tau2", 1.2),
                   ("exponent2", 6.0)):
        if p.pRFFit[k] is None:
            p.pRFFit[k] = val
    for k, val in fit.items():
        p.pRFFit[k] = val
    return p


def _save_roi(v, name, x):
    """An ROI of the scan voxels with this x (in the scan's own grid), saved in ROIs/."""
    roi = MatStruct()
    roi.name = name
    roi.voxelSize = view_get(v, "scanVoxelSize", 1)
    roi.xform = view_get(v, "scanSform", 1)
    c = [[x, y, z] for y in (1, 2) for z in (1, 2)]
    roi.coords = np.vstack([np.array(c, float).T, np.ones((1, len(c)))])
    roi.color = "yellow"
    session_io.save_roi_file(roi, os.path.join(view_get(v, "homeDir"), "ROIs"))


def _hashes(folder):
    out = {}
    for dirpath, _dirnames, filenames in os.walk(folder):
        for name in filenames:
            p = os.path.join(dirpath, name)
            with open(p, "rb") as f:
                out[os.path.relpath(p, folder)] = hashlib.sha256(f.read()).hexdigest()
    return out


class _QuietUI(HeadlessUI):
    """The driver's notes recorded, not shown (the build's runs say several)."""

    def _show_warning(self, msg):
        pass


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The two sessions (module docstring), built once; their files' hashes afterwards."""
    root = str(tmp_path_factory.mktemp("cmpcv"))
    homes = []
    with use_ui(_QuietUI()):
        from mrpytools.plugins import pRFv2
        subject = RetinotopySubject(stimfile_dir=os.path.join(root, "stimgen"))
        rows = [tuple(q) for q in subject.voxels[list(VOXELS)]]
        rng = np.random.default_rng(5)
        for si, extra in ((1, 0.0), (2, 1.0)):
            runs = []
            for r in subject.runs:
                a = np.stack([r[k] for k in rows]).astype(float)
                if extra:
                    a = a + rng.normal(scale=extra, size=a.shape)
                runs.append(a.reshape(SHAPE + (-1,), order="F").astype(np.float32))
            if si == 1:
                runs[2][NAN_VOXEL + (40,)] = np.nan
            home = os.path.join(root, "s%i" % si)
            v = make_session(home, runs, junk=RET_JUNK, tr=RET_TR,
                             descriptions=[r[2] for r in RET_RUNS])
            etc = os.path.join(home, "Etc")
            os.makedirs(etc)
            subject.write_stimfiles(etc)
            for k, (name, _s, _e) in enumerate(RET_STIMFILES, 1):
                view_set(v, "stimFileName", name, k)
            concat_tseries(v, default_params=True, scan_list=[1, 2, 3, 4])
            close_session()
            pRFv2.register()
            open_session(home)
            v = new_view()
            view_set(v, "curGroup", "Concatenation")
            for name, x in ROIS.items():
                _save_roi(v, name, x)
            todo = [("cv_gauss", {"rfType": "gaussian"}), ("cv_css", {"rfType": "gaussian-css"}),
                    ("cv_ell", {"rfType": "gaussian-elliptical"})]
            if si == 1:
                todo += [("cv_css_folds", {"rfType": "gaussian-css",
                                           "crossvalFolds": [[1, 4], [2, 3]]}),
                         ("cv_css_lib", {"rfType": "gaussian-css",
                                         "hrfType": "GLMsingle library"}),
                         ("css_ordinary", {"rfType": "gaussian-css", "crossval": False})]
            for name, fit in todo:
                kw = {"crossval": True, "crossvalFolds": 2, "crossvalFullFit": False}
                kw.update(fit)
                if not kw["crossval"]:
                    kw = {k: val for k, val in kw.items() if not k.startswith("crossval")}
                p = _fit_params(v, **kw)
                p.saveName = name
                assert D.pRF(v, p, n_workers=1) is not None
            close_session()
            S.clear_stim_cache()
            homes.append(home)
        # a copy of the first session's elliptical analysis with one held-out prediction flagged
        # 'extreme' (crossval's FLAG_CODES), as a divNorm's pole would make it
        folder = os.path.join(homes[0], "Concatenation", "pRFAnal")
        an = loadmat(os.path.join(folder, "cv_ell.mat"))["cv_ell"]
        d = an.d[0, 0]
        j = list(np.ravel(d.linearCoords).astype(int)).index(FLAGGED_LINEAR)
        flagged = np.array(d.crossValidation.flagged, dtype=float)
        flagged[2, j] = CV.FLAG_CODES["extreme"]
        d.crossValidation.flagged = flagged
        an.name = "cv_ell_flag"
        savemat(os.path.join(folder, "cv_ell_flag.mat"), {"cv_ell_flag": an})
    yield {"root": root, "homes": homes, "hashes": [_hashes(h) for h in homes]}
    S.clear_stim_cache()


def _unchanged(built):
    for home, before in zip(built["homes"], built["hashes"]):
        assert _hashes(home) == before, home


def _records(home, name):
    """A saved analysis' records of scan 1, read directly: {linear index: crossval.cv_load's
    result}, and its plan (crossval.cv_plan_fields)."""
    an = loadmat(os.path.join(home, "Concatenation", "pRFAnal", name + ".mat"))[name]
    d = an.d[0, 0] if isinstance(an.d, np.ndarray) else an.d
    lin = np.ravel(np.asarray(d.linearCoords, dtype=float)).astype(int)
    return dict(zip(lin.tolist(), CV.cv_load(d.crossValidation))), \
        CV.cv_plan_fields(d.crossValidation)


def _expected_roi(A, B, voxels, plan):
    """The numbers of one ROI computed directly with crossval's functions."""
    diffs = [CV.run_differences(A[x], B[x]) for x in voxels]
    rm = CV.run_means(diffs, field="dR2w", stat="mean")
    rmf = CV.run_means(diffs, field="dR2wFold", stat="mean")
    n_test = [len(f) for f in plan["folds"]]
    return {"diffs": diffs, "perRun": rm, "perFold": rmf,
            "signFlipRuns": CV.sign_flip_test(rm["values"]),
            "signFlipFolds": CV.sign_flip_test(rm["values"], blocks=rm["fold"]),
            "correctedT": CV.corrected_t_test(rmf["values"], n_test=n_test,
                                              n_train=[plan["nRuns"] - t for t in n_test])}


def _run(tool, capsys, argv):
    code = tool.main([str(a) for a in argv])
    out = capsys.readouterr()
    return code, out.out, out.err


# ----------------------------------------------------------------------------------------------
# one subject
# ----------------------------------------------------------------------------------------------
def test_one_subject_numbers_rois_selection_json_and_map(built, tmp_path, capsys):
    """CSS (A) against the elliptical model (B), lV1 and rV1, voxels selected by the Gaussian's
    cvR2 (the threshold leaves out lV1's poorest voxel): every number of each ROI equals
    crossval's functions called on the saved records of the ROI's selected voxels, and so do
    the per-voxel records; the map holds dcvR2 at every voxel both fitted (NaN at the voxel whose
    folds failed) with the scan's header and goes into the scan as it is; each caveat once; the
    session unchanged."""
    tool = _tool()
    home = built["homes"][0]
    A, plan = _records(home, "cv_css")
    B, _ = _records(home, "cv_ell")
    G_, _ = _records(home, "cv_gauss")
    members = {name: sorted(1 + (x - 1) + 3 * y + 6 * z for y in (0, 1) for z in (0, 1))
               for name, x in ROIS.items()}
    sel_l = sorted(G_[x]["cvR2"] for x in members["lV1"])
    threshold = sel_l[1]                               # (lV1's poorest voxel falls below it)
    out_json, out_map = tmp_path / "out.json", tmp_path / "dcvR2.nii"
    code, printed, err = _run(tool, capsys, [
        home, "--group", "Concatenation", "--scan", 1, "--a", "cv_css", "--b", "cv_ell",
        "--roi", "lV1", "--roi", "rV1", "--select-by", "cv_gauss", "--threshold", repr(threshold),
        "--json", out_json, "--map", out_map])
    assert code == 0, err
    n_r = sum(G_[x]["cvR2"] >= threshold for x in members["rV1"])
    assert n_r >= 1
    for text in ("A = cv_css (rfType 'gaussian-css'", "B = cv_ell (rfType 'gaussian-elliptical'",
                 "Fold plan: cross-validated fits (2 folds holding out runs [1 3], [2 4]",
                 "Compatibility (signature.compare, the model ignored): no difference",
                 "ROI lV1: 4 voxels in the scan, 4 fitted by both, 3 selected",
                 "ROI rV1: 4 voxels in the scan, 4 fitted by both, %i selected" % n_r,
                 "uncalibrated, anti-conservative: not a p value",
                 "Across subjects: none -- one subject", "The session: unchanged"):
        assert text in printed, text
    for key in ("select", "leftout", "positive", "perrun", "perfold", "tcorr", "calibration",
                "nested", "single"):
        assert printed.count(tool.CAVEATS[key]) == 1, key
    assert tool.CAVEATS["noselect"] not in printed and tool.CAVEATS["across"] not in printed
    with open(out_json) as f:
        doc = json.load(f)
    assert doc["tool"] == "prf_compare_cv" and doc["dataUnchanged"] is True
    sub = doc["subjects"][0]
    assert sub["analyses"]["a"]["rfType"] == "gaussian-css"
    assert sub["analyses"]["b"]["model"] == "pRF_elliptical"
    assert sub["plan"]["folds"] == [[1, 3], [2, 4]] and sub["dims"] == [3, 2, 2]
    assert sub["counts"] == {"a": 12, "b": 12, "both": 12, "onlyA": 0, "onlyB": 0,
                             "selectBy": 12, "inSeveralRois": 0}
    assert sub["checks"] == {"warnings": [], "selectBy": []}
    for name in ROIS:
        r = sub["rois"][name]
        want = [x for x in members[name] if G_[x]["cvR2"] >= threshold]
        assert r["roiVoxels"] == 4 and r["fitted"] == 4 and r["voxels"] == want
        assert r["selected"] == len(want) and r["leftOut"]["total"] == 0
        assert r["belowThreshold"] == 4 - len(want) and r["notFittedBySelect"] == 0
        s = r["summary"]
        e = _expected_roi(A, B, want, plan)
        dcv = [d["dcvR2"] for d in e["diffs"]]
        assert s["n"] == len(want)
        assert s["dcvR2"]["mean"] == float(np.mean(dcv))
        assert s["dcvR2"]["median"] == float(np.median(dcv))
        assert s["cvR2A"]["mean"] == float(np.mean([A[x]["cvR2"] for x in want]))
        assert s["cvR2B"]["mean"] == float(np.mean([B[x]["cvR2"] for x in want]))
        assert s["dcvr"]["mean"] == float(np.mean([d["dcvr"] for d in e["diffs"]]))
        assert s["nPositive"] == sum(x > 0 for x in dcv)
        assert s["fractionPositive"] == sum(x > 0 for x in dcv) / len(want)
        for key in ("runs", "fold", "values", "n", "excluded"):
            assert s["perRun"][key] == e["perRun"][key], key
            assert s["perFold"][key] == e["perFold"][key], key
        assert math.isclose(s["perRun"]["meanOverRuns"], s["dcvR2"]["mean"], rel_tol=1e-12,
                            abs_tol=1e-15)                 # (dR2w: the runs' mean is dcvR2)
        assert s["perRun"]["labels"] == ["wedges(-1)", "wedges(+1)", "rings(+1)", "rings(-1)"]
        for key in ("signFlipRuns", "signFlipFolds"):
            for k in ("statistic", "p", "n", "nBlocks", "nPermutations", "pMin"):
                assert s[key][k] == e[key][k], (key, k)
        assert s["signFlipFolds"]["pMin"] == 0.5          # (2 folds: 2/2^2)
        for k in ("t", "df", "p", "mean", "sd", "ratio", "varianceFactor"):
            assert s["correctedT"][k] == e["correctedT"][k], k
        for t in ("wedges", "rings"):
            assert s["byType"][t]["mean"] == float(np.mean([d["byType"][t] for d in e["diffs"]]))
    # the per-voxel records: run_differences' numbers, the selection, the ROI
    by_lin = {v["linear"]: v for v in sub["voxels"]}
    assert sorted(by_lin) == sorted(members["lV1"] + members["rV1"])
    for x, rec in by_lin.items():
        d = CV.run_differences(A[x], B[x])
        assert rec["dcvR2"] == d["dcvR2"] and rec["dR2w"] == d["dR2w"]
        assert rec["dR2wFold"] == d["dR2wFold"] and rec["byType"] == d["byType"]
        assert rec["selectValue"] == G_[x]["cvR2"]
        assert rec["selected"] == (G_[x]["cvR2"] >= threshold) and rec["used"] == rec["selected"]
        assert rec["rois"] == ["lV1" if rec["x"] == 1 else "rV1"]
    # the map: every voxel both fitted, in the scan's space, with the scan's header
    data, hdr = read_nifti(str(out_map))
    assert data.shape == SHAPE
    want = np.full(SHAPE, np.nan)
    for x in range(1, 13):
        want[np.unravel_index(x - 1, SHAPE, order="F")] = A[x]["cvR2"] - B[x]["cvR2"]
    assert np.isnan(want[NAN_VOXEL]) and np.sum(np.isnan(want)) == 1
    np.testing.assert_array_equal(data, want.astype(np.float32).astype(float))
    scan_hdr = read_header(sub["tseries"])
    np.testing.assert_array_equal(hdr.sform44, scan_hdr.sform44)
    np.testing.assert_array_equal(hdr.qform44, scan_hdr.qform44)
    assert hdr.sform_code == scan_hdr.sform_code and hdr.scl_slope == 1.0
    from mrpytools.analysis.dispoverlay import load_overlay_maps
    open_session(home, read_only=True)
    try:
        maps, names = load_overlay_maps(new_view(), [str(out_map)], 1, "Concatenation")
    finally:
        close_session()
    assert names == ["dcvR2"] and len(maps) == 1
    np.testing.assert_array_equal(np.asarray(maps[0], dtype=float), data)
    # --partial-volume: the same voxels for ROIs in the scan's own grid
    code, _printed, err = _run(tool, capsys, [
        home, "--a", "cv_css", "--b", "cv_ell", "--roi", "lV1", "--roi", "rV1", "--select-by",
        "cv_gauss", "--threshold", repr(threshold), "--partial-volume", "--json",
        tmp_path / "pv.json"])
    assert code == 0, err
    with open(tmp_path / "pv.json") as f:
        pv = json.load(f)["subjects"][0]
    assert {n: r["voxels"] for n, r in pv["rois"].items()} == \
        {n: r["voxels"] for n, r in sub["rois"].items()}
    _unchanged(built)


def test_without_selection_and_rois_and_the_left_out_voxels(built, tmp_path, capsys):
    """No --roi and no --select-by: the warning (the note once), every voxel both analyses
    fitted, the voxel whose folds failed in both left out and counted for each; with B's copy
    that flags one held-out prediction 'extreme', that voxel left out too, counted for B
    only."""
    tool = _tool()
    home = built["homes"][0]
    A, plan = _records(home, "cv_css")
    B, _ = _records(home, "cv_ell")
    code, printed, err = _run(tool, capsys, [home, "--a", "cv_css", "--b", "cv_ell", "--json",
                                             tmp_path / "all.json"])
    assert code == 0, err
    assert "WARNING: no voxel selection" in printed
    assert printed.count(tool.CAVEATS["noselect"]) == 1
    assert "All voxels (no --roi): 12 fitted by both; left out 1" in printed
    with open(tmp_path / "all.json") as f:
        sub = json.load(f)["subjects"][0]
    r = sub["rois"][tool.ALL_VOXELS]
    assert r["roiVoxels"] is None and r["fitted"] == 12
    assert r["leftOut"]["failedFoldA"] == 1 and r["leftOut"]["failedFoldB"] == 1
    assert r["leftOut"]["total"] == 1 and NAN_LINEAR not in r["voxels"]
    assert A[NAN_LINEAR]["failedFolds"] and B[NAN_LINEAR]["failedFolds"]
    keep = [x for x in range(1, 13) if x != NAN_LINEAR]
    assert r["voxels"] == keep and r["summary"]["n"] == 11
    e = _expected_roi(A, B, keep, plan)
    assert r["summary"]["perRun"]["values"] == e["perRun"]["values"]
    assert r["summary"]["signFlipRuns"]["p"] == e["signFlipRuns"]["p"]
    rec = {v["linear"]: v for v in sub["voxels"]}[NAN_LINEAR]
    assert rec["leftOut"] == ["failedFoldA", "failedFoldB"] and rec["used"] is False
    # a flagged prediction ('extreme') in B: left out, counted for B
    code, printed, err = _run(tool, capsys, [home, "--a", "cv_css", "--b", "cv_ell_flag",
                                             "--json", tmp_path / "flag.json"])
    assert code == 0, err
    assert "extreme prediction A 0 / B 1" in printed
    with open(tmp_path / "flag.json") as f:
        r = json.load(f)["subjects"][0]["rois"][tool.ALL_VOXELS]
    assert r["leftOut"]["extremeB"] == 1 and r["leftOut"]["extremeA"] == 0
    assert r["leftOut"]["total"] == 2 and r["summary"]["n"] == 10
    assert FLAGGED_LINEAR not in r["voxels"]
    _unchanged(built)


# ----------------------------------------------------------------------------------------------
# the refusals
# ----------------------------------------------------------------------------------------------
def test_refusals(built, tmp_path, capsys):
    """Refused, saying why, nothing written (the JSON not made, the session unchanged): another
    hrfType, another fold plan, an ordinary analysis (signature.compare's refusals and the
    tool's own), an output inside the session, the selecting analysis one of the compared ones,
    --threshold without --select-by (and --select-by without it), a subject twice, A = B, a
    missing ROI or analysis."""
    tool = _tool()
    home = built["homes"][0]
    out = tmp_path / "out.json"
    cases = [
        (["--b", "cv_css_lib"], "are not comparable: hrfType: A (cv_css) 'canonical', B "
                                "(cv_css_lib) 'GLMsingle library'"),
        (["--b", "cv_css_folds"], "are not comparable: the fold plan of scan 1: A (cv_css) "
                                  "cross-validated fits (2 folds holding out runs [1 3], [2 4];"),
        (["--b", "css_ordinary"], "holds ordinary fits of Concatenation scan 1, not "
                                  "cross-validated ones"),
        (["--b", "cv_css"], "are the same analysis"),
        (["--b", "cv_ell", "--select-by", "cv_css", "--threshold", "0"],
         "selecting voxels by a compared model's cvR2 favours that model"),
        (["--b", "cv_ell", "--threshold", "0.1"], "--threshold needs --select-by"),
        (["--b", "cv_ell", "--select-by", "cv_gauss"], "--select-by needs --threshold"),
        (["--b", "cv_ell", "--session", home], "is given twice: each subject once"),
        (["--b", "cv_ell", "--roi", "V9"], "no ROI 'V9'"),
        (["--b", "nothing"], "no analysis 'nothing'"),
    ]
    for extra, message in cases:
        code, printed, err = _run(tool, capsys, [home, "--a", "cv_css"] + extra + ["--json", out])
        assert code == 1, extra
        assert message in err and err.rstrip().endswith("Nothing was written."), (extra, err)
        assert printed == "" and not out.exists(), extra
    inside = [("--json", os.path.join(home, "out.json")),
              ("--map", os.path.join(home, "Concatenation", "dcvR2.nii"))]
    for opt, path in inside:
        code, printed, err = _run(tool, capsys, [home, "--a", "cv_css", "--b", "cv_ell", opt,
                                                 path])
        assert code == 1 and "is inside the session" in err and not os.path.exists(path), opt
    _unchanged(built)


# ----------------------------------------------------------------------------------------------
# two subjects
# ----------------------------------------------------------------------------------------------
def test_two_subjects_across_subject_tests_and_maps(built, tmp_path, capsys):
    """Two subjects -- the first given by --session, the second by a --sessions listing (its
    folder relative to the listing, its own label) --: per subject and ROI as for one, then per
    ROI the one-sample t test and the exact Wilcoxon signed-rank test of the subjects' mean dcvR2
    (Student's t with 1 df: the Cauchy distribution's closed form); a map per subject in --map's
    folder; both sessions unchanged."""
    tool = _tool()
    s1, s2 = built["homes"]
    listing = tmp_path / "subjects.json"
    with open(listing, "w") as f:
        json.dump({"sessions": [{"session": os.path.relpath(s2, str(tmp_path)),
                                 "label": "second"}]}, f)
    maps = tmp_path / "maps"
    code, printed, err = _run(tool, capsys, [
        "--session", s1, "--sessions", listing, "--a", "cv_css", "--b", "cv_ell", "--roi", "lV1",
        "--roi", "rV1", "--select-by", "cv_gauss", "--threshold", "0", "--map", maps, "--json",
        tmp_path / "two.json"])
    assert code == 0, err
    assert "Across subjects (random effects: the primary inference)" in printed
    assert printed.count(tool.CAVEATS["across"]) == 1 and tool.CAVEATS["single"] not in printed
    assert "The sessions: unchanged" in printed
    with open(tmp_path / "two.json") as f:
        doc = json.load(f)
    assert [s["label"] for s in doc["subjects"]] == ["s1", "second"]
    assert doc["subjects"][1]["session"] == s2
    for name in ROIS:
        one = doc["acrossSubjects"][name]
        vals = [s["rois"][name]["summary"]["dcvR2"]["mean"] for s in doc["subjects"]]
        assert one["values"] == vals and one["n"] == 2 and one["subjects"] == ["s1", "second"]
        t = one["tTest"]
        m, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
        assert t["df"] == 1 and math.isclose(t["t"], m / (sd / math.sqrt(2)), rel_tol=1e-12)
        assert math.isclose(t["p"], 1.0 - 2.0 * math.atan(abs(t["t"])) / math.pi, rel_tol=1e-9)
        w = one["wilcoxon"]
        assert w == tool.wilcoxon_signed_rank(vals) and w["pMin"] == 0.5
        assert w["p"] == (0.5 if vals[0] * vals[1] > 0 else 1.0)
        # each subject's ROI numbers as one subject's run gives them
        A, plan = _records(s2, "cv_css")
        B, _ = _records(s2, "cv_ell")
        r = doc["subjects"][1]["rois"][name]
        e = _expected_roi(A, B, r["voxels"], plan)
        assert r["summary"]["perRun"]["values"] == e["perRun"]["values"]
    assert sorted(os.listdir(maps)) == ["s1_dcvR2.nii", "second_dcvR2.nii"]
    data, _hdr = read_nifti(str(maps / "second_dcvR2.nii"))
    A, _ = _records(s2, "cv_css")
    B, _ = _records(s2, "cv_ell")
    assert np.all(np.isfinite(data)) and math.isclose(
        float(data[0, 0, 0]), A[1]["cvR2"] - B[1]["cvR2"], rel_tol=1e-6)
    _unchanged(built)


# ----------------------------------------------------------------------------------------------
# the helpers
# ----------------------------------------------------------------------------------------------
def _brute_wilcoxon(values):
    """The exact two-sided signed-rank p by enumerating every sign pattern of the midranks."""
    x = np.asarray([v for v in values if v != 0], dtype=float)
    a = np.abs(x)
    ranks = np.array([np.sum(a < v) + (np.sum(a == v) + 1) / 2.0 for v in a])
    w = float(np.sum(ranks[x > 0]))
    sums = [sum(r for r, s in zip(ranks, signs) if s) for signs in
            itertools.product((0, 1), repeat=len(x))]
    lo = sum(s <= w + 1e-9 for s in sums) / len(sums)
    hi = sum(s >= w - 1e-9 for s in sums) / len(sums)
    return w, min(1.0, 2 * min(lo, hi))


def test_across_subject_helpers():
    """one_sample_t: Student's t with 1 and 2 df against their closed forms, zero variance, too
    few values; wilcoxon_signed_rank: W+ and the exact p against an enumeration of the sign
    patterns (ties, zeros, both signs), the table values for 5 and 6 values of one sign."""
    tool = _tool()
    t = tool.one_sample_t([1.0, 2.0])
    assert t["t"] == 3.0 and t["df"] == 1
    assert math.isclose(t["p"], 1.0 - 2.0 * math.atan(3.0) / math.pi, rel_tol=1e-12)
    t = tool.one_sample_t([1.0, 2.0, 4.0])
    want = (7.0 / 3.0) / (math.sqrt(42.0 / 18.0) / math.sqrt(3.0))
    assert math.isclose(t["t"], want, rel_tol=1e-12) and t["df"] == 2
    assert math.isclose(t["p"], 1.0 - want / math.sqrt(want * want + 2.0), rel_tol=1e-12)
    assert tool.one_sample_t([0.5, 0.5])["p"] == 0.0 and tool.one_sample_t([0.0, 0.0])["p"] == 1.0
    assert tool.one_sample_t([0.3])["p"] is None and tool.one_sample_t([0.3])["t"] is None
    assert tool.wilcoxon_signed_rank([1, 2, 3, 4, 5])["p"] == 0.0625
    assert tool.wilcoxon_signed_rank([-1, -2, -3, -4, -5, -6])["p"] == 0.03125
    w = tool.wilcoxon_signed_rank([0.0, 1.0, 2.0])
    assert w["n"] == 2 and w["nZero"] == 1 and w["Wplus"] == 3.0 and w["pMin"] == 0.5
    assert tool.wilcoxon_signed_rank([0.0, 0.0])["p"] == 1.0
    rng = np.random.default_rng(3)
    cases = [[1.0, -2.0, 3.0, 4.0, 5.0], [0.5, -0.5, 1.0, 1.0, -2.0, 0.0, 3.0],
             [2.0, 2.0, -2.0, 1.0]] + [list(np.round(rng.normal(0.3, 1.0, n), 1))
                                       for n in (3, 6, 9, 10)]
    for values in cases:
        w = tool.wilcoxon_signed_rank(values)
        bw, bp = _brute_wilcoxon(values)
        assert w["Wplus"] == bw and math.isclose(w["p"], bp, rel_tol=1e-12), values
        assert w["ties"] == (len({abs(v) for v in values if v}) < w["n"])
    with pytest.raises(ValueError):
        tool.wilcoxon_signed_rank([1.0, float("nan")])
