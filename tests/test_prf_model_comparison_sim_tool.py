"""tools/prf_model_comparison_sim.py (the model-recovery simulation of notes/08, section 5:
synthetic voxels from fits to his V1 voxels, cross-validated across runs) on his retinotopy
session, read only -- the session-dependent tests skip unless the 7T retinotopy session and the
7T subject's FreeSurfer folder are there (MRPY_TEST_PRF_SESSION, MRPY_TEST_FREESURFER:
tests/_example_data.py):

* the helpers without data: the design's interleaving and pairing, the null cuts' bound, the
  derived divNorm quantities;
* a run: a two-voxel truths file made by tools/prf_v1_truths.py ('gaussian' and 'gaussian-css',
  quick prefit, one worker), then the simulation with those two truth models and fitted models
  (--compare gaussian-css,gaussian; one worker): the synthetic voxels' records (the true signal is
  pRFFit's getModelResponse for the truth fit and the real series; the noise has the truth fit's
  residual SD after the filtering, per run filtered), the folds {1,5}, {2,6}, {3,7}, {4,8}, every
  fit's scores and flags, the summary with the ROI level, the data unchanged; the stimulus frames
  converted to double (as the tool does for fits in double) giving one fold's fit of one voxel bit
  for bit; --merge of the run split in two pieces giving the same voxels and summary;
* the nested start (the default --nested-start on: CSS also fitted from the Gaussian's fold fit):
  each CSS fold's nestedStartWon and training r2 against the Gaussian's (never below it); the
  tool's Gaussian -- the reference fit given as the nested start -- equal bit for bit to the
  nested Gaussian crossval makes for CSS's own plan, and the workers' fits of tasks carrying the
  Gaussian's fit (pool.fit_task, which crossval.cross_validate runs for the tool) equal bit for
  bit to crossval's fold.fit(series, nested=g), in this process and in two worker processes; the
  same run with
  --nested-start off: the same synthetic voxels and Gaussian fits, the CSS folds whose usual
  start won in the nested run identical to its folds, no nestedStartWon; --merge with
  --compare-with the 'off' run: the comparison pairs the voxels and finds the same.

No test may write into the data: tests/conftest.py's data guard fails the run if one did. The
tools' outputs go to tmp_path."""

import copy
import importlib.util
import json
import math
import os

import numpy as np
import pytest

TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")


def _tool(name="prf_model_comparison_sim"):
    spec = importlib.util.spec_from_file_location(name, os.path.join(TOOLS, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_helpers():
    """The design interleaves the truth models (any first s synthetic voxels hold them in equal
    numbers) and gives every truth model the same source voxel and noise seed at the same k; the
    null cuts leave out the voxel's own k and bound each tail; divNorm's derived ratios."""
    sim = _tool()
    d = sim.Design(["gaussian", "gaussian-css", "divNorm-neural"], 5, 7, 4)
    got = [d.voxel(s) for s in range(d.total)]
    assert d.total == 15 and [g[0] for g in got[:3]] == ["gaussian", "gaussian-css",
                                                          "divNorm-neural"]
    assert [g[1] for g in got] == [s // 3 for s in range(15)]
    assert all(got[3 * k][2] == got[3 * k + 1][2] == got[3 * k + 2][2] for k in range(5))
    assert sorted(d.perm) == [0, 1, 2, 3] and got[12][2] == got[0][2]       # (k mod sources)
    d.set_usable("divNorm-neural", [i for i in range(4) if i != d.perm[0]])
    assert d.voxel(2)[2] == d.perm[1] and d.voxel(5)[2] == d.perm[2]        # (its own order)
    assert d.voxel(3)[2] == d.perm[1] and d.truth_of(5) == "divNorm-neural"
    null = {k: float(k) for k in range(100)}                                # 0 .. 99
    cut = sim.null_cuts(null)
    lo, hi, m = cut(50)                 # (99 others: P(above the 98th smallest) <= 2/100, ...)
    assert m == 99 and hi == 98.0 and lo == 1.0
    lo, hi, _m = cut(99)                # (its own value left out: 0 .. 98)
    assert hi == 97.0 and lo == 1.0
    assert sim.null_cuts({k: 0.0 for k in range(20)})(0) is None            # (too few)
    names = ["x", "y", "centerWidth", "surroundWidth", "centerAmplitude", "surroundAmplitude",
             "actConst", "divConst"]
    der = sim.derived([3.0, 4.0, 1.0, 4.0, 2.0, 0.5, 10.0, 100.0], names,
                      {"normStrength": 1.5, "actStrength": 0.2})
    assert der["eccentricity"] == 5.0 and der["size"] == 1.0 and der["surroundRatio"] == 4.0
    assert der["normWeight"] == 0.005 and der["actRatio"] == 5.0 and der["normStrength"] == 1.5
    der = sim.derived([0.0, 0.0, 1.0, 0.25], ["x", "y", "rfWidth", "css"])
    assert der["effectiveSize"] == der["size"] == 2.0
    assert sim.model_kind(names) == "divnorm" and sim.model_kind(["x", "y", "rfWidth"]) == \
        "gaussian"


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


@pytest.fixture(scope="module")
def truths_file(prf_session_dir, subject_dir, tmp_path_factory):
    """tools/prf_v1_truths.py's fits of one voxel per hemisphere ('gaussian', 'gaussian-css';
    quick prefit, one worker)."""
    out = tmp_path_factory.mktemp("truths") / "truths.json"
    tr = _tool("prf_v1_truths")
    assert tr.main(["--session", prf_session_dir, "--subject", subject_dir, "--quick-prefit",
                    "--workers", "1", "--n", "1", "--models", "gaussian,gaussian-css",
                    "--out", str(out)]) == 0
    return str(out)


def test_simulation_two_voxels(prf_session_dir, truths_file, tmp_path, capsys):
    sim = _tool()
    out = tmp_path / "sim.json"
    argv = ["--truths", truths_file, "--session", prf_session_dir, "--truth-models",
            "gaussian,gaussian-css", "--fit-models", "gaussian-css,gaussian", "--compare",
            "gaussian-css,gaussian", "--n", "1", "--workers", "1", "--roi-sizes", "4",
            "--roi-resamples", "10"]
    assert sim.main(argv + ["--out", str(out)]) == 0
    printed = capsys.readouterr().out
    for text in ("Model recovery:", "Per truth model", "ROI level", "Parameter recovery",
                 "Flags", "unchanged", "Saved"):
        assert text in printed, text
    with open(out) as f:
        doc = json.load(f)
    with open(truths_file) as f:
        truths = json.load(f)
    assert doc["tool"] == "prf_model_comparison_sim" and doc["dataUnchanged"] is True
    assert doc["folds"] == [[1, 5], [2, 6], [3, 7], [4, 8]]
    assert doc["settings"]["stimulusDouble"] is True and doc["piece"]["whole"] is True
    assert [v["truth"] for v in doc["voxels"]] == ["gaussian", "gaussian-css"]
    assert doc["voxels"][0]["source"] == doc["voxels"][1]["source"]          # (paired)
    for v in doc["voxels"]:
        src = truths["voxels"][v["source"]]
        f = src["fits"][v["truth"]]
        assert v["truthParams"] == f["params"] and v["truthHrfIndex"] == f["hrfIndex"]
        assert abs(v["residualSDCheck"]) < 1e-9 * f["residualSD"]
        assert math.isclose(v["noiseSD"], f["residualSD"] / 100 * v["seriesMean"], rel_tol=1e-12)
        assert math.isclose(v["noiseRatio"], f["noiseRatio"], rel_tol=1e-6)
        assert 0 < v["r2True"] < 1
        for m in ("gaussian-css", "gaussian"):
            r = v["fits"][m]
            assert math.isfinite(r["cvR2"]) and math.isfinite(r["cvr"]) and not r["failedFolds"]
            assert [x["run"] for x in r["runs"]] == list(range(1, 9))
            assert [x["fold"] for x in r["runs"]] == [1, 2, 3, 4, 1, 2, 3, 4]
            assert all(1 <= fo["hrfIndex"] <= 20 and len(fo["params"]) in (3, 4)
                       for fo in r["folds"])
            assert set(r["byType"]) == {"wedges", "rings", "bars"}
    s = doc["summary"]
    assert set(s["truths"]) == {"gaussian", "gaussian-css"}
    for t, rec in s["truths"].items():
        assert rec["n"] == 1 and rec["nUsable"] == 1 and rec["dcvR2"]["n"] == 1
        assert set(rec["flags"]) == {"gaussian-css", "gaussian"}
        roi = s["roi"]["results"][t]["4"]
        assert roi["signflip|dR2w|mean"]["valid"] == 10
        assert roi["signflipFold|dR2|mean"]["pMin"] == 0.125
        assert "correctedT|dR2wFold|median" in roi
    assert set(s["truths"]["gaussian-css"]["recovery"]) == {"x", "y", "rfWidth", "css",
                                                            "effectiveSize"}

    # the nested start (the default --nested-start on): every CSS fold also fitted from the
    # Gaussian's fold fit, the better end kept -- never below the Gaussian's training r2
    assert doc["settings"]["nestedStart"] == "on"
    assert doc["settings"]["nestedModels"] == ["gaussian-css"]
    assert "Nested start" in printed
    for v in doc["voxels"]:
        for fo in v["fits"]["gaussian-css"]["folds"]:
            assert fo["nestedStartWon"] in (0.0, 1.0)
            assert fo["trainR2VsGaussian"] >= -1e-9
        assert all("nestedStartWon" not in fo for fo in v["fits"]["gaussian"]["folds"])
    for t, rec in s["truths"].items():
        assert rec["nestedStart"]["gaussian-css"]["folds"] == 4
        assert rec["nested"]["gaussian-css"]["below"] == 0

    # the true signal: pRFFit's getModelResponse of the truth fit with the real series
    import mrpytools.analysis.prf.crossval as CV
    from mrpytools.analysis.prf import driver as D
    from mrpytools.analysis.prf import fit as F
    from mrpytools.analysis.prf import models as M
    tr = sim.TR
    v = doc["voxels"][1]
    f = truths["voxels"][v["source"]]["fits"]["gaussian-css"]
    ftp = sim.fit_type_params("gaussian-css", "levenberg-marquardt", True)
    scan = tr.Scan(prf_session_dir, "Concatenation", 1, ftp)
    op = M.prepare_stim(scan.stim, double=True)
    first = tr.first_call(scan, op, ftp, lambda m: None)
    y = D.read_voxels(scan.tseries, [v["voxel"]["x"]], [v["voxel"]["y"]], [v["voxel"]["z"]])[0]
    g = F.pRFFit(None, 1, 1.0, 1.0, 1.0, stim=op, concatInfo=first.concatInfo, fitTypeParams=ftp,
                 params=np.asarray(f["params"]).reshape(1, -1), getModelResponse=1, tSeries=y,
                 framePeriod=scan.frame_period, junkFrames=scan.junk,
                 paramsInfo=first.paramsInfo, double=True, lean=False,
                 disp=lambda m: None, warn=lambda m: None, hrfIndex=float(f["hrfIndex"]))
    stim64 = sim._stim_double(scan.stim)
    plan = CV.prepare_cv(stim64, scan.concat_info, ftp, k=4, frame_period=scan.frame_period)
    m = plan.model_time_course(plan.full(), f["params"], f["hrfIndex"])
    true, _res = M.scale_and_offset(m, y)
    want = np.ravel(np.asarray(g.modelResponse, float))
    assert np.max(np.abs(true - want)) <= 1e-12 * np.max(np.abs(want))

    # the frames converted to double (fits in double): one fold's fit of one voxel bit for bit
    # the same as with the single frames
    ftp_g = sim.fit_type_params("gaussian", "levenberg-marquardt", True)
    got = []
    for stim in (scan.stim, stim64):
        fold = CV.prepare_cv(stim, scan.concat_info, ftp_g, k=4,
                             frame_period=scan.frame_period).folds[1]
        fold.prepare()
        got.append(fold.voxel(y))
        fold.release()
    a, b = got
    assert np.array_equal(a["params"], b["params"]) and a["hrfIndex"] == b["hrfIndex"]
    assert a["beta"] == b["beta"] and [r["SSres"] for r in a["runs"]] == \
        [r["SSres"] for r in b["runs"]]

    # the nested start: the tool's Gaussian (its plan with the model pRF_gaussian, shared by the
    # models' plans) is the nested Gaussian crossval makes for CSS's own plan, and the workers'
    # fits of tasks carrying the Gaussian's fold fit (pool.fit_task, as crossval.cross_validate
    # gives them; in this process and in two worker processes) fit as crossval's
    # fold.fit(series, nested=g), bit for bit
    from mrpytools.analysis.prf import pool as P
    ftp_on = sim.fit_type_params("gaussian-css", "levenberg-marquardt", True, "on")
    gplan = CV.prepare_cv(stim64, scan.concat_info, ftp_g, k=4, frame_period=scan.frame_period,
                          model=M.GAUSSIAN_MODEL)
    own = CV.prepare_cv(stim64, scan.concat_info, ftp_on, k=4, frame_period=scan.frame_period)
    shared = CV.prepare_cv(stim64, scan.concat_info, ftp_on, k=4,
                           frame_period=scan.frame_period, gaussian=gplan)
    assert own.nested and shared.nested and shared.gaussian is gplan
    fo_own, fo = own.folds[0].prepare(), shared.folds[0].prepare()
    g = gplan.folds[0].fit(y)
    g_own = fo_own.gaussian_fit(y)
    assert np.array_equal(g["params"], g_own["params"]) and g["hrfIndex"] == g_own["hrfIndex"]
    assert g["r2"] == g_own["r2"]
    want = fo.fit(y, nested=g)
    static = fo.static(2).replace(nested=None)
    gauss = {"params": g["params"], "hrfIndex": g["hrfIndex"], "r2": g["r2"]}
    tasks = [t + ([gauss] * len(t[0]),) for t in fo.tasks(np.vstack([y, y]), chunk=1)]
    with P.FitPool(static, 2, len(tasks), blas_threads=1) as pool:
        assert pool.executor is not None                    # (two processes, not this thread)
        in_pool = pool.run(tasks, cancelled=lambda: False)
    for done in ([P.fit_task(static, t) for t in tasks], in_pool):
        assert len(done) == 2
        for res, _msgs in done:
            one = res[0]
            assert np.array_equal(one.params, want["params"])
            assert one.hrf_index == want["hrfIndex"]
            assert one.r2 == want["r2"] and one.nested_start_won == want["nestedStartWon"]
    fo.release()
    fo_own.release()

    # the run in two pieces, merged
    pieces = []
    for s_ in range(2):
        d = copy.deepcopy(doc)
        d["voxels"] = [doc["voxels"][s_]]
        d["piece"].update(start=s_, count=1, whole=False)
        pieces.append(tmp_path / ("piece%i.json" % s_))
        with open(pieces[-1], "w") as fh:
            json.dump(d, fh)
    merged = tmp_path / "merged.json"
    assert sim.main(["--merge", str(pieces[1]), str(pieces[0]), "--out", str(merged)]) == 0
    with open(merged) as fh:
        mdoc = json.load(fh)
    assert mdoc["voxels"] == doc["voxels"] and mdoc["missing"] == []
    assert json.dumps(mdoc["summary"], sort_keys=True) == json.dumps(doc["summary"],
                                                                     sort_keys=True)
    assert mdoc["dataUnchanged"] is True and len(mdoc["merged"]) == 2
    again = tmp_path / "again.json"                     # (a merged file merged again: its report)
    assert sim.main(["--merge", str(merged), "--out", str(again)]) == 0
    with open(again) as fh:
        adoc = json.load(fh)
    assert adoc["voxels"] == doc["voxels"] and len(adoc["merged"]) == 2
    assert adoc["truthsFile"] == [truths_file] and adoc["dataUnchanged"] is True

    # --nested-start off: the same synthetic voxels and Gaussian fits, CSS from its usual start
    # only -- each fold whose usual start's end the nested run kept is that run's fold
    off = tmp_path / "off.json"
    assert sim.main(argv + ["--nested-start", "off", "--out", str(off)]) == 0
    with open(off) as fh:
        odoc = json.load(fh)
    assert odoc["settings"]["nestedStart"] == "off" and odoc["settings"]["nestedModels"] == []
    assert odoc["dataUnchanged"] is True
    for v, w in zip(doc["voxels"], odoc["voxels"]):
        assert [v[k] for k in sim.SAME_VOXEL_KEYS] == [w[k] for k in sim.SAME_VOXEL_KEYS]
        assert v["fits"]["gaussian"] == w["fits"]["gaussian"]
        for fa, fb in zip(v["fits"]["gaussian-css"]["folds"], w["fits"]["gaussian-css"]["folds"]):
            assert "nestedStartWon" not in fb
            if fa["nestedStartWon"] == 0:
                assert (fa["params"], fa["hrfIndex"], fa["trainR2"]) == \
                    (fb["params"], fb["hrfIndex"], fb["trainR2"])
    # --merge of the nested run with --compare-with the 'off' run (no fits): paired, the same
    compared = tmp_path / "compared.json"
    assert sim.main(["--merge", str(out), "--compare-with", str(off), "--out",
                     str(compared)]) == 0
    assert "Compared with the previous run" in capsys.readouterr().out
    with open(compared) as fh:
        comp = json.load(fh)["comparison"]
    assert comp["voxels"]["same"] == 2 and comp["gaussianIdentical"] == {"voxels": 2, "of": 2}
    assert comp["settingsDiffer"]["nestedStart"] == ["off", "on"]
    for t in ("gaussian", "gaussian-css"):
        f = comp["truths"][t]["folds"]["gaussian-css"]
        assert f["folds"] == 4 and f["usualKeptIdentical"] == f["usualKept"]
        assert f["usualKept"] + f["nestedKept"] == 4
        assert comp["truths"][t]["folds"]["gaussian"]["identical"] == 4
