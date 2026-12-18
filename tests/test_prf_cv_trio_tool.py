"""tools/prf_cv_trio.py: three cross-validated pRF analyses on the voxels of an ROI that an earlier
analysis fits well, run as the user runs it (a separate process), on a synthetic session.

The session: tutorial 7's retinotopy subject (tests/_tutorial_data.py), 12 voxels in a 3 x 2 x 2
scan, a concatenation of its four runs, the ROI V1 (every voxel) and an ordinary Gaussian fit of it
(gauss_ord), whose r2 selects the voxels. Checked: the dry run writes nothing; the run writes the ROI
of exactly the voxels with r2 >= the threshold (pRF's restriction gives them) and the three
analyses -- cross-validated, the settings the script sets, every selected voxel fitted -- and
nothing else into the session; the comparison's report, JSON and map land in the output folder; a
second run skips what is saved and changes nothing; the refusals stop before anything is written.
The fits use the quick prefit, the canonical HRF, two folds and no fit of all runs to stay short
(the defaults -- the library, full prefit, four folds, the fit of all runs -- are what a dry run on
real data checked)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from _session_factory import make_session
from _tutorial_data import RET_JUNK, RET_RUNS, RET_STIMFILES, RET_TR, RetinotopySubject
from mrpytools.analysis.concat import concat_tseries
from mrpytools.analysis.prf import driver as D
from mrpytools.analysis.prf import gui as G
from mrpytools.analysis.prf import stimulus as S
from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.ui import HeadlessUI, use_ui
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import session as session_io
from mrpytools.io.matfile import MatStruct, as_list, loadmat

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(REPO, "tools", "prf_cv_trio.py")
VOXELS = (0, 25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 287)
SHAPE = (3, 2, 2)
N_SELECTED = 8                       # (two of pRF's tasks of 4 voxels: two worker processes)
FAST = ["--folds", "2", "--no-full-fit", "--quick-prefit", "--hrf-type", "canonical",
        "--workers", "1", "--no-caffeinate", "--progress-every", "0.001"]
#: the run that fits: worker processes spawned from the script, as on the user's computer
FAST2 = [("2" if a == "1" and FAST[k - 1] == "--workers" else a) for k, a in enumerate(FAST)]


def _trio():
    spec = importlib.util.spec_from_file_location("prf_cv_trio", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _hashes(folder):
    out = {}
    for dirpath, _dirnames, filenames in os.walk(folder):
        for name in filenames:
            p = os.path.join(dirpath, name)
            with open(p, "rb") as f:
                out[os.path.relpath(p, folder)] = hashlib.sha256(f.read()).hexdigest()
    return out


def _run(home, out, *extra):
    """The tool as the user runs it: its own process (the test's environment: its own
    mrDefaults, never the user's)."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(REPO, "src")] +
                                        [p for p in env.get("PYTHONPATH", "").split(os.pathsep)
                                         if p])
    env.pop("PYTHONSTARTUP", None)
    r = subprocess.run([sys.executable, TOOL, home, "--roi", "V1", "--select-by", "gauss_ord",
                        "--out", out] + [str(a) for a in extra],
                       capture_output=True, text=True, env=env, timeout=900)
    return r.returncode, r.stdout + r.stderr


class _QuietUI(HeadlessUI):
    def _show_warning(self, msg):
        pass


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The session with V1 and gauss_ord; the threshold that selects N_SELECTED voxels; the
    voxels it selects (a set of 1-based (x, y, z))."""
    root = str(tmp_path_factory.mktemp("trio"))
    with use_ui(_QuietUI()):
        from mrpytools.plugins import pRFv2
        subject = RetinotopySubject(stimfile_dir=os.path.join(root, "stimgen"))
        rows = [tuple(q) for q in subject.voxels[list(VOXELS)]]
        runs = [np.stack([r[k] for k in rows]).astype(float).reshape(SHAPE + (-1,), order="F")
                .astype(np.float32) for r in subject.runs]
        home = os.path.join(root, "session")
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
        roi = MatStruct()
        roi.name = "V1"
        roi.voxelSize = view_get(v, "scanVoxelSize", 1)
        roi.xform = view_get(v, "scanSform", 1)
        c = [[x, y, z] for x in (1, 2, 3) for y in (1, 2) for z in (1, 2)]
        roi.coords = np.vstack([np.array(c, float).T, np.ones((1, len(c)))])
        roi.color = "yellow"
        session_io.save_roi_file(roi, os.path.join(home, "ROIs"))
        p = G.pRFGUI(v=v, defaultParams=1, scanList=[1])
        p.saveName = "gauss_ord"
        p.restrict = "ROI: V1"
        p.pRFFit.quickPrefit = 1.0
        p.pRFFit.verbose = 0.0
        p.pRFFit.algorithm = "levenberg-marquardt"
        from mrpytools.roi.ops import load_roi
        load_roi(v, ["V1"])
        assert D.pRF(v, p, n_workers=1) is not None
        close_session()
        S.clear_stim_cache()
    an = loadmat(os.path.join(home, "Concatenation", "pRFAnal", "gauss_ord.mat"))["gauss_ord"]
    ov = [o for o in as_list(an.overlays) if str(o.name) == "r2"][0]
    data = as_list(ov.data)[0] if isinstance(ov.data, (list, tuple)) or (
        isinstance(ov.data, np.ndarray) and ov.data.dtype == object) else ov.data
    data = np.asarray(data, dtype=float).reshape(SHAPE, order="F")
    r2 = {(x, y, z): data[x - 1, y - 1, z - 1] for x, y, z in c}
    assert all(np.isfinite(val) for val in r2.values())
    ranked = sorted(r2.values(), reverse=True)
    assert ranked[N_SELECTED - 1] > ranked[N_SELECTED]
    threshold = float(ranked[N_SELECTED - 1])
    selected = {k for k, val in r2.items() if val >= threshold}
    assert len(selected) == N_SELECTED
    yield {"root": root, "home": home, "threshold": threshold, "selected": selected,
           "roiName": "V1_r2ge" + _trio()._number_text(threshold)}
    S.clear_stim_cache()


@pytest.fixture(scope="module")
def ran(built):
    """The dry run, then the run, then the run again (each its own output folder)."""
    home, thr = built["home"], built["threshold"]
    before = _hashes(home)
    dry = _run(home, os.path.join(built["root"], "out_dry"), "--threshold", repr(thr), "--dry-run",
               *FAST)
    after_dry = _hashes(home)
    first = _run(home, os.path.join(built["root"], "out1"), "--threshold", repr(thr), *FAST2)
    after_first = _hashes(home)
    again = _run(home, os.path.join(built["root"], "out2"), "--threshold", repr(thr), *FAST)
    after_again = _hashes(home)
    return {"before": before, "dry": dry, "after_dry": after_dry, "first": first,
            "after_first": after_first, "again": again, "after_again": after_again}


def _analysis(home, name):
    an = loadmat(os.path.join(home, "Concatenation", "pRFAnal", name + ".mat"))[name]
    d = an.d
    d = as_list(d)[0] if isinstance(d, (list, tuple)) or (
        isinstance(d, np.ndarray) and d.dtype == object) else d
    return an, d


def test_the_dry_run_checks_everything_and_writes_nothing(built, ran):
    code, out = ran["dry"]
    assert code == 0, out
    assert ran["after_dry"] == ran["before"]
    assert "DRY RUN" in out
    assert "%i (" % N_SELECTED in out and "with r2 >= " in out
    assert "pRF's restriction to it gives exactly the %i selected voxels" % N_SELECTED in out
    for name in ("pRFcv_gauss", "pRFcv_css", "pRFcv_dnn"):
        assert "%s: rfType " % name in out
    assert "3 analysis(es) to fit, 0 already saved" in out
    assert os.path.isfile(os.path.join(built["root"], "out_dry", "prf_cv_trio.log"))


def test_the_run_writes_the_roi_and_three_cross_validated_analyses_only(built, ran):
    code, out = ran["first"]
    assert code == 0, out
    home = built["home"]
    new = set(ran["after_first"]) - set(ran["before"])
    roi_file = os.path.join("ROIs", built["roiName"] + ".mat")
    assert new == {roi_file} | {os.path.join("Concatenation", "pRFAnal", n + ".mat")
                                for n in ("pRFcv_gauss", "pRFcv_css", "pRFcv_dnn")}
    assert all(ran["after_first"][k] == h for k, h in ran["before"].items())
    # the ROI: exactly the selected voxels, in the scan's grid
    roi = loadmat(os.path.join(home, roi_file))[built["roiName"]]
    got = {tuple(int(q) for q in col[:3]) for col in np.asarray(roi.coords, float).T}
    assert got == built["selected"]
    assert "r2" in str(roi.notes) and "gauss_ord" in str(roi.notes)
    # the analyses: the settings set, cross-validated, every selected voxel
    expect = {"pRFcv_gauss": ("gaussian", "auto"), "pRFcv_css": ("gaussian-css", "on"),
              "pRFcv_dnn": ("divNorm-neural", "on")}
    dims = SHAPE
    for name, (rf, nested) in expect.items():
        an, d = _analysis(home, name)
        assert str(an.params.restrict) == "ROI: " + built["roiName"]
        f = an.params.pRFFit
        assert str(f.rfType) == rf and str(f.nestedStart) == nested
        assert str(f.algorithm) == "levenberg-marquardt" and str(f.hrfType) == "canonical"
        assert float(f.crossval) == 1 and float(f.crossvalFolds) == 2
        assert float(f.crossvalFullFit) == 0 and float(f.quickPrefit) == 1
        lin = np.ravel(np.asarray(d.linearCoords, float)).astype(int)
        x, y, z = np.unravel_index(lin - 1, dims, order="F")
        assert {(a + 1, b + 1, c + 1) for a, b, c in zip(x, y, z)} == built["selected"]
        cv = d.crossValidation
        assert float(cv.k) == 2 and np.ravel(cv.cvR2).size == N_SELECTED
        assert np.all(np.isfinite(np.ravel(np.asarray(cv.cvR2, float))))
    # the log, the progress lines, the summary, the comparison's files
    out1 = os.path.join(built["root"], "out1")
    with open(os.path.join(out1, "prf_cv_trio.log"), encoding="utf-8") as fh:
        log_text = fh.read()
    assert "% done" in log_text and "about" in log_text and "left at this pace" in log_text
    assert "running on 2 processor(s)" in log_text
    assert log_text.count(": saved after ") == 3
    with open(os.path.join(out1, "summary.json"), encoding="utf-8") as fh:
        summary = json.load(fh)
    assert [e["status"] for e in summary["analyses"]] == ["saved"] * 3
    assert summary["roi"]["nSelected"] == N_SELECTED and summary["comparisonExit"] == 0
    for name in ("compare_css_dnn.txt", "compare_css_dnn.json", "dcvR2_css_dnn.nii"):
        assert os.path.getsize(os.path.join(out1, name)) > 0, name
    with open(os.path.join(out1, "compare_css_dnn.json"), encoding="utf-8") as fh:
        assert json.load(fh)
    assert "with no one to answer it" not in log_text


def test_a_second_run_skips_what_is_saved_and_changes_nothing(built, ran):
    code, out = ran["again"]
    assert code == 0, out
    assert ran["after_again"] == ran["after_first"]
    assert out.count("already saved by an earlier run with these settings") == 3
    assert "the existing file, the same voxels" in out
    assert os.path.isfile(os.path.join(built["root"], "out2", "compare_css_dnn.json"))


def test_refusals_stop_before_anything_is_written(built, ran, tmp_path):
    home, thr = built["home"], built["threshold"]
    before = _hashes(home)
    cases = [
        (["--threshold", repr(thr), "--folds", "3"] + FAST[2:],
         "exists and is not this script's analysis"),
        (["--threshold", "2", "--prefix", "other_"] + FAST, "nothing to fit"),
        (["--threshold", "2"] + FAST, "its restriction is 'ROI: %s'" % built["roiName"]),
        (["--threshold", repr(thr), "--roi-name", "V1", "--prefix", "other_"] + FAST,
         "holds other voxels"),
        (["--threshold", repr(thr), "--prefix", "9bad"] + FAST, "a name needs letters"),
    ]
    for k, (extra, says) in enumerate(cases):
        code, out = _run(home, str(tmp_path / ("o%i" % k)), *extra)
        assert code == 1, (extra, out)
        assert says in out, (extra, out)
    env = dict(os.environ, PYTHONPATH=os.path.join(REPO, "src"))
    r = subprocess.run([sys.executable, TOOL, home, "--roi", "V1", "--select-by", "nosuch",
                        "--prefix", "other_", "--out", str(tmp_path / "o9")] + FAST,
                       capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 1 and "no analysis nosuch" in r.stdout + r.stderr
    r = subprocess.run([sys.executable, TOOL, home, "--roi", "V1", "--select-by", "gauss_ord",
                        "--out", os.path.join(home, "inside")] + FAST, capture_output=True,
                       text=True, env=env, timeout=300)
    assert r.returncode == 1 and "inside the session" in r.stderr
    assert _hashes(home) == before


def test_progress_lines_and_the_unattended_questions(caplog):
    T = _trio()
    caplog.set_level("INFO", logger="mrpytools")
    p = T.Progress("fit", every=0.0)
    p("(pRFFit) Computing prefit model responses", None)
    p("(pRFFit) Computing prefit model responses", None)           # said once
    p("1 of 4 voxels", 0.25)
    p("4 of 4 voxels", 1.0)
    p("4 of 4 voxels", 1.0)                                         # the end said once
    lines = [r.getMessage() for r in caplog.records if "prf_cv_trio" in r.getMessage()]
    assert sum("Computing prefit" in m for m in lines) == 1
    assert sum("25.0 % done" in m for m in lines) == 1
    assert sum("100.0 % done" in m for m in lines) == 1
    ui = T.script_ui()
    assert ui.ask_question("Overwrite?", ["Yes", "No"], "No") == "No"
    assert ui.select_from_list("Choose scans", ["a", "b"]) is None
    assert [a[:2] for a in ui.asked] == [("question", "Overwrite?"), ("list", "Choose scans")]
    assert T._number_text(0.1) == "0p1" and T._number_text(-0.05) == "m0p05"
    assert T._span(3725) == "1 h 02 min" and T._span(65) == "1 min 05 s" and T._span(4) == "4 s"
