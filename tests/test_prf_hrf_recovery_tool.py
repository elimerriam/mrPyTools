"""tools/prf_hrf_recovery.py (the GLMsingle library against gaussian-hdr and the canonical HRF on
synthetic voxels) runs: two noise-free voxels with library truth, one worker (the fits in this
process), the quick prefit -- the library method recovers each voxel's hrfIndex and its pRF
(within loose bounds: a smoke test of the tool, not of the optimizer; test_prf_hrflibrary.py's
test_recovery_noise_free is the optimizer's), each voxel has its own fit time, the JSON keeps
every voxel, and --merge joins two pieces into the voxels of one run. Then, without fits, what the
truths rest on: kernels_at gives hrflibrary.prf_library's kernels bit for bit, the spm_hrf table
reproduces the library, the spm truths' patched kernel goes through the model's own code (the
library's kernel k through the patch equals hrfIndex k, bit for bit), and the paired statistics.
Writes only into tmp_path."""

import importlib.util
import json
import math
import os

import numpy as np

TOOL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools",
                    "prf_hrf_recovery.py")


def _tool():
    spec = importlib.util.spec_from_file_location("prf_hrf_recovery", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(tool, out, *extra):
    argv = ["--truths", "library", "--sizes", "2", "--noise", "0", "--methods",
            "canonical,library", "--algorithms", "levenberg-marquardt", "--workers", "1",
            "--quick-prefit", "--out", str(out)]
    assert tool.main(argv + list(extra)) == 0
    with open(out) as f:
        return json.load(f)


def test_library_truth_recovered_noise_free(tmp_path, capsys):
    tool = _tool()
    a = _run(tool, tmp_path / "a.json", "--n", "2")
    b = _run(tool, tmp_path / "b.json", "--n", "1", "--start", "2")
    printed = capsys.readouterr().out
    assert "Recovery per condition" in printed and "Paired comparisons" in printed
    assert "Time per voxel" in printed and "Saved" in printed
    for doc, n in ((a, 4), (b, 2)):
        assert doc["tool"] == "prf_hrf_recovery" and len(doc["voxels"]) == n
        assert doc["stimuli"]["bars8"]["frames"] == 143
        assert doc["stimuli"]["bars8"]["timeStep"] == 1.5
        assert max(doc["nsdCheck"]) < tool.NSD_TOLERANCE
    vox = a["voxels"] + b["voxels"]
    assert sorted({v["k"] for v in vox}) == [0, 1, 2]
    for v in vox:
        assert v["truth"] == "library" and v["noise"] == 0 and v["r2True"] == 1.0
        assert 1 <= v["hrf"]["index"] <= 20 and v["hrf"]["oracle"]["library"] > 1 - 1e-12
        assert v["fit"] is not None and v["seconds"] is not None and v["seconds"] > 0
        m = v["m"]
        assert not (m["nofit"] or m["off"] or m["hrfExtreme"] or m["hrfImplausible"])
        if v["method"] == "library":
            assert v["hrfIndex"] == v["hrf"]["index"] and m["indexExact"]
            assert m["centreErr"] < 0.01 and abs(m["sizeErr"]) < 0.01, (m, v["truthParams"])
            assert m["kernelR"] > 1 - 1e-12 and m["ttpErr"] == 0
            assert v["r2"] > 1 - 1e-6
        else:
            assert v["hrfIndex"] is None and "indexExact" not in m
    s = [x for x in a["summary"] if x["method"] == "library"][0]
    assert s["n"] == 2 and s["indexExact"]["k"] == 2 and s["centreErrMedian"] < 0.01
    assert {(p["a"], p["b"]) for p in a["paired"]} == {("library", "canonical")}
    assert [t["method"] for t in a["times"]] == ["canonical", "library"]
    assert all(t["own"]["n"] == 2 for t in a["times"])
    # the pieces merged: the voxels of one run with --n 3
    assert tool.main(["--merge", str(tmp_path / "a.json"), str(tmp_path / "b.json"), "--out",
                      str(tmp_path / "m.json")]) == 0
    with open(tmp_path / "m.json") as f:
        m = json.load(f)
    assert len(m["voxels"]) == 6 and len(m["merged"]) == 2
    s = [x for x in m["summary"] if x["method"] == "library"][0]
    assert s["n"] == 3 and s["indexExact"]["k"] == 3
    assert sum(t["voxels"] for t in m["timings"]) == 6


def test_the_truths_go_through_the_models_own_code():
    """kernels_at (an spm truth's sampling) gives prf_library's kernels bit for bit from the
    library's curves; NSD_SPM_PARAMS reproduce the 20 curves; a library kernel given to the
    patch (library_kernel, the spm truths' route) gives the time course of hrfIndex k bit for
    bit, and the patch is undone afterwards; a gamma truth (rfType 'gaussian-hdr') equals
    pRF_gaussian with that timelag and tau on this scan."""
    tool = _tool()
    from mrpytools.analysis.prf import hrflibrary as HL
    for dt in (1.5, 1.49997, 0.8):
        assert np.array_equal(tool.kernels_at(HL.base_library(), dt), HL.prf_library(dt))
    assert max(tool.nsd_check()) < tool.NSD_TOLERANCE
    curve = tool.spm_hrf(tool.NSD_SPM_PARAMS[9])
    assert curve.size == 501 and abs(curve.sum() - 1) < 1e-12
    stim, ci, fp, junk, _desc = tool.ER.synthetic_stimulus("bars8")
    firsts, ops, _s = tool.first_calls(stim, ci, fp, junk, ["canonical"],
                                       ["levenberg-marquardt"], True, print)
    first = firsts[("canonical", "levenberg-marquardt")][0]
    truth = tool.Truth(ops[True], first.concatInfo, None, None, None, fp, junk)
    lib = dict(tool.FIT_PARAMS, hrfType=tool.LIBRARY)
    P = [3.0, -2.0, 1.5]
    original = HL.prf_library
    for k in (3, 18):
        direct = truth.model(P, lib, k)
        with tool.library_kernel(HL.prf_library(1.5)[k - 1]):
            assert HL.prf_library is not original
            patched = truth.model(P, lib, 1)
        assert HL.prf_library is original
        assert np.array_equal(direct, patched)
    hdr = truth.model(P + [0.4, 0.8], dict(tool.FIT_PARAMS, rfType="gaussian-hdr"))
    assert np.array_equal(hdr, truth.model(P, dict(tool.FIT_PARAMS, timelag=0.4, tau=0.8)))
    K = tool.Kernels(1.5, tool.FIT_PARAMS)
    assert K.canon_ttp == 4.0 and abs(K.fwhm_per_tau - 5.306) < 1e-3
    assert np.all(np.diff(K.lib_ttp) >= 0) and K.lib_ttp[0] == 3.4 and K.lib_ttp[-1] == 6.5
    o = K.oracle(K.canon)
    assert o["canonical"] == 1.0 and o["hdr"] > 1 - 1e-12 and 0.9 < o["library"] < 1


def test_paired_statistics():
    """sign_test_p (exact, two-sided), _better's ties and failures, paired() on records made
    here."""
    tool = _tool()
    assert tool.sign_test_p(9, 1) == 2 * 11 / 1024
    assert tool.sign_test_p(5, 5) == 1.0 and tool.sign_test_p(0, 6) == 2 / 64
    assert math.isnan(tool.sign_test_p(0, 0))

    def m(c=None, s=None, r=None, nofit=False):
        out = {"nofit": nofit, "off": False, "hrfExtreme": False, "hrfImplausible": False}
        if not nofit:
            out.update(centreErr=c, sizeErr=s, kernelR=r)
        return out
    assert tool._better(m(0.10, 0.1, 0.9), m(0.105, -0.1, 0.9005), "centre") == 0   # (ties)
    assert tool._better(m(0.10, 0.1, 0.9), m(0.105, -0.1, 0.9005), "size") == 0
    assert tool._better(m(0.10, 0.1, 0.9), m(0.105, -0.1, 0.9005), "kernel") == 0
    assert tool._better(m(0.1, 0.1, 0.99), m(0.3, 0.2, 0.9), "centre") == 1
    assert tool._better(m(0.1, 0.1, 0.99), m(0.3, 0.2, 0.9), "kernel") == 1
    assert tool._better(m(0.1, 0.3, 0.9), m(0.3, -0.1, 0.99), "size") == -1
    assert tool._better(m(nofit=True), m(5.0, 2.0, 0.1), "centre") == -1
    assert tool._better(m(nofit=True), m(nofit=True), "centre") == 0
    recs = []
    for k in range(10):
        base = {"stimulus": "bars8", "truth": "spm", "algorithm": "levenberg-marquardt",
                "size": 2.0, "noise": 0.5, "ar": 0.0, "k": k}
        recs.append(dict(base, method="library", m=m(0.1, 0.0, 0.99)))
        recs.append(dict(base, method="hdr", m=m(0.5 if k < 9 else 0.05, 0.0, 0.95)))
    p = tool.paired(recs)
    assert len(p) == 1 and (p[0]["a"], p[0]["b"]) == ("library", "hdr") and p[0]["n"] == 10
    c = p[0]["metrics"]["centre"]
    assert (c["wins"], c["losses"], c["ties"]) == (9, 1, 0) and c["p"] == 2 * 11 / 1024
    assert p[0]["metrics"]["size"]["ties"] == 10 and p[0]["metrics"]["kernel"]["wins"] == 10
