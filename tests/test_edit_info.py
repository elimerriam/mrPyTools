"""Tests for edit/info.py (Info dialogs) on the synthetic session of test_interrogators."""

import numpy as np

from mrpytools.core.mlr import mlr
from mrpytools.edit import info as I

from test_interrogators import sess  # noqa: F401


def names(fields):
    return [f[0] for f in fields]


def test_scan_group_overlay_analysis_info(sess):  # noqa: F811
    v, _ = sess
    f = I.scan_info_fields(v)
    d = {x[0]: x[1] for x in f}
    assert d["description"] == "wedge" and d["Filename"] == "run01.nii" and d["GroupName"] == "Raw"
    np.testing.assert_allclose(d["voxelSize"], [[2, 2, 3]])
    np.testing.assert_allclose(d["dims"], [[4, 5, 3]])
    assert d["framePeriod"] == 1.5 and d["numVolumes"] == 18 and d["junkFrames"] == 2
    assert all(x[2] == "editable=0" for x in f)
    g = I.group_info_fields(v)
    assert g[0][0] == "Scan01" and "wedge: 18 volumes" in g[0][1]
    o = {x[0]: x[1] for x in I.overlay_info_fields(v)}
    assert o["name"] == "ph" and "colormap" not in o and "data" not in o
    a = I.analysis_info_fields(v)
    n = names(a)
    assert "name" in n and "overlay1" in n and "overlay3Scans" in n and "overlay1Scans" in n
    assert dict((x[0], x[1]) for x in a)["overlay3"] == "ph"


def test_show_info_uses_the_dialog_hook(sess, monkeypatch):  # noqa: F811
    v, _ = sess
    seen = []
    monkeypatch.setattr(mlr, "params_dialog", lambda title, info, defaults=None, **kw: seen.append((title, kw)))
    I.scan_info(v); I.group_info(v); I.overlay_info(v); I.analysis_info(v)
    assert [t for t, _ in seen] == ["Scan info", "groupInfo", "Overlay Info", "Analysis Info"]
    assert all(kw.get("modal") for _, kw in seen)


def test_base_and_roi_info(sess, monkeypatch):  # noqa: F811
    from mrpytools.core.validate import isbase
    from mrpytools.io.matfile import MatStruct, MatStructArray
    from mrpytools.roi import ops
    v, _ = sess
    q = np.diag([2.0, 2.0, 3.0, 1.0])
    hdr = MatStruct(sform44=q, qform44=q.copy(), sform_code=1.0,
                    pixdim=np.array([[1.0], [2.0], [2.0], [3.0], [1], [0], [0], [0]]))
    v.s.baseVolumes = MatStructArray([isbase(MatStruct(data=np.zeros((4, 5, 3)), hdr=hdr, name="b",
                                                       permutationMatrix=np.eye(3), curCoords=np.array([[2.0, 3.0, 2.0]]),
                                                       sliceOrientation=3.0, curCorticalDepth=np.array([[0.5, 0.5]])))[1]])
    v.s.curBase = 1.0
    d = {x[0]: x[1] for x in I.base_info_fields(v)}
    assert d["baseName"] == "b" and d["baseType"] == 0 and d["sform_code"] == 1.0
    np.testing.assert_allclose(d["sform"], q)
    ops.new_roi(v, name="rr")
    r = {x[0]: x[1] for x in I.roi_info_fields(v)}
    assert r["Name"] == "rr" and r["Voxels"] == "0"
