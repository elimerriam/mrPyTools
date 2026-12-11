"""tools/prf_v1_truths.py (true pRF parameters for the model-recovery simulation, from fits to his
V1 voxels) on his retinotopy session, read only -- skipped unless the 7T retinotopy session and
the 7T subject's FreeSurfer folder are there (MRPY_TEST_PRF_SESSION, MRPY_TEST_FREESURFER:
tests/_example_data.py):

* the V1 conversion -- both hemispheres' labels in the Concatenation scan, the session's own
  right surface base equal to the port's import of the same surfaces (MATLAB's offset), the
  anatomy's sform the scan's vol2mag, V1 at the posterior pole and medial side of its own
  hemisphere's surface, lh left of rh, pRFNext's polar angles contralateral --, and the tool's
  roi_scan_coords equal to getROICoordinates of the same ROI loaded in a view (in memory only:
  nothing is saved, the session is closed);
* a 2-voxel run (one voxel per hemisphere; 'gaussian' and 'gaussian-css' with the GLMsingle
  library; the quick prefit; one worker): the JSON's voxels, fits, noise and summary, the data
  unchanged, and --merge of the run split into two pieces giving the same voxels and summary.

No test may write into the data: tests/conftest.py's data guard fails the run if one did. The
tool's output goes to tmp_path."""

import copy
import importlib.util
import json
import math
import os

import numpy as np
import pytest

TOOL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools",
                    "prf_v1_truths.py")


def _tool():
    spec = importlib.util.spec_from_file_location("prf_v1_truths", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def subject_dir():
    from _example_data import data_path
    p = data_path("MRPY_TEST_FREESURFER")
    for hemi in ("lh", "rh"):
        if p is None or not os.path.isfile(os.path.join(p, "label",
                                                        "%s.V1_exvivo.thresh.label" % hemi)):
            pytest.skip("the 7T subject's FreeSurfer folder with its V1 labels not available "
                        "(MRPY_TEST_FREESURFER: tests/_example_data.py)")
    if not os.path.isdir(os.path.join(p, "surfRelax")):
        pytest.skip("the 7T subject's FreeSurfer folder has no surfRelax folder")
    return p


def test_roi_scan_coords_is_getroicoordinates(prf_session_dir, subject_dir):
    """The tool's ROI-to-scan transform (an ROI in no view) gives getROICoordinates' voxels for
    the same ROI loaded in a view: straightXform (pRF's restriction) and the default (partial
    volume). The ROI is put into the in-memory view only; the session is closed unsaved."""
    tool = _tool()
    from mrpytools.core.mlr import close_session, mlr, open_session
    from mrpytools.core.roi_coords import get_roi_coordinates
    from mrpytools.core.view import new_view, view_get, view_set
    from mrpytools.io.matfile import as_list
    from mrpytools.roi import fslabel
    names = tool.surface_names(subject_dir)
    roi = fslabel.mlr_import_freesurfer_label(
        os.path.join(subject_dir, "label", "lh.V1_exvivo.thresh.label"),
        left_surface_names=names["lh"], right_surface_names=names["rh"])
    assert roi is not None and np.shape(roi.coords)[1] > 1000
    mlr.read_only = True
    open_session(prf_session_dir)
    mlr.read_only = True
    try:
        v = new_view()
        g = int(view_get(v, "groupNum", "Concatenation"))
        sp = as_list(as_list(mlr.groups)[g - 1]["scanParams"])[0]
        dims = [int(d) for d in np.ravel(view_get(v, "scanDims", 1, g))[:3]]
        vox = np.ravel(view_get(v, "scanVoxelSize", 1, g))[:3]
        view_set(v, "newROI", roi.copy(deep=True))
        n = int(view_get(v, "numberofROIs"))
        for straight in (True, False):
            want, _ = get_roi_coordinates(v, n, 1, g, straight_xform=straight)
            got = tool.roi_scan_coords(roi, sp, dims, vox, straight)
            assert got.shape[1] > 500 and np.array_equal(got, want), straight
    finally:
        close_session()


def test_v1_truths_two_voxels(prf_session_dir, subject_dir, tmp_path, capsys):
    tool = _tool()
    out = tmp_path / "truths.json"
    assert tool.main(["--session", prf_session_dir, "--subject", subject_dir, "--quick-prefit",
                      "--workers", "1", "--n", "1", "--models", "gaussian,gaussian-css",
                      "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    for text in ("V1 in the scan", "Selection:", "Summary of the fits", "In-sample r2",
                 "unchanged", "Saved"):
        assert text in printed, text
    with open(out) as f:
        doc = json.load(f)
    assert doc["tool"] == "prf_v1_truths" and doc["dataUnchanged"] is True
    assert doc["stimulus"]["frames"] == 1244 and doc["stimulus"]["runs"] == 8
    # the conversion and its checks
    rep, checks = doc["v1"]["report"], doc["v1"]["checks"]
    for hemi in ("lh", "rh"):
        r = rep[hemi]
        assert r["labelVertices"] > 1000 and r["anatomyVoxels"] > r["scanVoxelsStraight"] > 500
        assert r["scanVoxelsStraight"] > r["scanVoxelsPartialVolume"] > 300
        assert r["scanVoxels"] == r["scanVoxelsStraight"] - rep["inBothHemispheres"]
        a = checks["anatomy"][hemi]
        assert a["posteriorAnteriorPercent"] < 25 and a["posteriorEndMm"] < 5
        assert a["medialLateralPercent"] < 40
        p = checks["prfnext"][hemi]
        assert p["aboveThreshold"] > 100 and p["contralateralShare"] > 0.9
    assert checks["anatomy"]["lhLeftOfRh"] is True
    assert 0 < rep["inBothHemispheres"] < 0.1 * rep["rh"]["scanVoxelsStraight"]
    assert abs(rep["offsetCorrection"][0] - (1 / 0.7 - 1)) < 1e-4
    base = checks["base"]
    assert base["anatomySformMinusScanVol2mag"] < 1e-6
    rh = [b for b in base["bases"] if b.get("hemi") == "rh"]
    assert len(rh) == 1 and rh[0]["innerCoordsMaxDiff"] == 0 and rh[0]["outerCoordsMaxDiff"] == 0
    assert rh[0]["sformMinusAnatomySform"] < 1e-6
    # the selection
    sel = doc["selection"]
    assert [s[0] for s in sel["sample"]] == ["lh", "rh"]
    for hemi in ("lh", "rh"):
        assert sel[hemi]["eligible"] > 100 and sel[hemi]["sampled"] == 1
        assert sel[hemi]["spearmanPrefitPrfnext"] > 0.8
    # the fits
    assert len(doc["voxels"]) == 2 and doc["paramNames"]["gaussian-css"][3] == "css"
    for v in doc["voxels"]:
        assert v["prefitR2"] >= 0.2 and v["rawSD"] > 0
        for m in ("gaussian", "gaussian-css"):
            f = v["fits"][m]
            assert len(f["params"]) == len(doc["paramNames"][m])
            assert all(math.isfinite(x) for x in f["params"])
            assert 1 <= f["hrfIndex"] <= 20 and 0 < f["r2"] <= 1 and len(f["r"]) == 8
            assert abs(f["r2Check"]) < 1e-6
            assert f["residualSD"] > 0 and f["signalSD"] > 0 and f["noiseRatio"] > 0
            assert -1 < f["ar1"] < 1 and len(f["ar1Runs"]) == 8
            assert math.isfinite(f["ar1BeforeFiltering"])
        assert v["fits"]["gaussian-css"]["effectiveSize"] > 0
    lookup = doc["arLookup"]
    assert len(lookup["filtered"]) == len(lookup["grid"])
    assert np.all(np.diff(lookup["filtered"]) > 0)          # (monotonic: invertible)
    s = doc["summary"]
    assert set(s["models"]) == {"gaussian", "gaussian-css"}
    assert s["models"]["gaussian-css"]["compressive"]["n"] == 2
    assert s["models"]["gaussian"]["hrfIndex"]["n"] == 2
    assert sum(s["models"]["gaussian"]["hrfIndexCounts"]) == 2
    assert s["pairs"][0]["bNestsA"] is True and s["pairs"][0]["n"] == 2
    # the run in two pieces, merged
    pieces = []
    for k in range(2):
        d = copy.deepcopy(doc)
        d["voxels"] = [doc["voxels"][k]]
        d["piece"].update(start=k, count=1)
        pieces.append(tmp_path / ("piece%i.json" % k))
        with open(pieces[-1], "w") as f:
            json.dump(d, f)
    merged = tmp_path / "merged.json"
    assert tool.main(["--merge", str(pieces[1]), str(pieces[0]), "--out", str(merged)]) == 0
    with open(merged) as f:
        m = json.load(f)
    assert m["voxels"] == doc["voxels"] and m["summary"] == doc["summary"]
    assert len(m["merged"]) == 2 and m["missing"] == {"gaussian": 0, "gaussian-css": 0}
    assert m["dataUnchanged"] is True


def test_session_and_subject_have_no_built_in_default(monkeypatch):
    """--session and --subject default to the folders MRPY_TEST_PRF_SESSION and
    MRPY_TEST_FREESURFER name (the repository names no data path); without them the tool stops
    before reading anything, saying which option is missing."""
    tool = _tool()
    monkeypatch.setattr(tool, "DEFAULT_SESSION", None)
    monkeypatch.setattr(tool, "DEFAULT_SUBJECT", None)
    with pytest.raises(SystemExit, match="--session"):
        tool.main(["--subject", "somewhere"])
    with pytest.raises(SystemExit, match="--subject"):
        tool.main(["--session", "somewhere"])


def test_noise_helpers():
    """ar1_runs' per-run and pooled lag-1 autocorrelation; the AR lookup's inversion clips and
    interpolates; add_derived's CSS effective size and divNorm's two identified ratios."""
    tool = _tool()
    rec = tool.add_derived({"params": [1.0, 2.0, 0.5, 0.25]}, ["x", "y", "rfWidth", "css"])
    assert rec["effectiveSize"] == 1.0
    names = ["x", "y", "centerWidth", "surroundWidth", "centerAmplitude", "surroundAmplitude",
             "actConst", "divConst"]
    rec = tool.add_derived({"params": [0, 0, 1, 4, 2.0, 0.5, 10.0, 100.0]}, names)
    assert rec["normWeight"] == 0.005 and rec["actRatio"] == 5.0
    rec = tool.add_derived({"params": [0, 0, 1, 4, 0.0, 0.5, 10.0, 0.0]}, names)
    assert rec["normWeight"] == float("inf") and rec["actRatio"] == float("inf")
    rng = np.random.default_rng(5)
    lengths = [3000, 2000]
    e = rng.standard_normal(sum(lengths))
    z = np.empty_like(e)
    start = 0
    for n in lengths:
        z[start] = e[start]
        for t in range(start + 1, start + n):
            z[t] = 0.5 * z[t - 1] + math.sqrt(0.75) * e[t]
        start += n
    per, pooled = tool.ar1_runs(z + np.repeat([10.0, -3.0], lengths), lengths)
    assert len(per) == 2 and all(abs(p - 0.5) < 0.05 for p in per) and abs(pooled - 0.5) < 0.04
    lookup = {"grid": [0.0, 0.5, 0.9], "filtered": [-0.02, 0.45, 0.85]}
    assert tool.ar_before_filtering(0.45, lookup) == (0.5, False)
    assert tool.ar_before_filtering(-0.5, lookup) == (0.0, True)
    v, clipped = tool.ar_before_filtering(0.65, lookup)
    assert abs(v - 0.7) < 1e-12 and not clipped
