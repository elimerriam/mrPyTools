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
    # every row read-only (totalJunkedFrames has MATLAB's 'type=string' first since 2026-12-05)
    assert all("editable=0" in x[2:] for x in f)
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


# ----------------------------------------------------------------------------------------------
# Edit > Scan > Info (2026-12-05): scanInfo's stimfile rows and the fields of the associated mat
# file's params (scanInfo.m:58, :70-93, :105-121, :136-139), on test_setstimfile's synthetic
# session (four scans; 261204_stim01-03.mat in Etc)
# ----------------------------------------------------------------------------------------------
import os  # noqa: E402

import pytest  # noqa: E402

from mrpytools.core.mlr import open_session  # noqa: E402
from mrpytools.core.view import new_view, view_get, view_set  # noqa: E402
from mrpytools.io import matfile  # noqa: E402
from mrpytools.io.matfile import MatStruct, MatStructArray  # noqa: E402
from mrpytools.io.tseries import save_new_tseries_file  # noqa: E402
from mrpytools.mlab import cell_row  # noqa: E402

from test_setstimfile import S1, S2, S3, make_session, set_links  # noqa: E402

HELP_STIM = "Names of associated stimfiles"
HELP_PARAM = "Parameter from associated mat file"
#: scanInfo.m:99-134's rows without original scans and stimfiles, and their help texts
MATLAB_ROWS = [
    ("description", "Scan description"),
    ("Filename", "Name of file"),
    ("GroupName", "Name of group"),
    ("voxelSize", "Voxel dimensions in mm"),
    ("dims", "Dimensions of scan"),
    ("TR", "TR. This is retrieved frome the dicom header information."),
    ("framePeriod", "Time each volume takes to acquire. Note that this is usually the same as TR, "
                    "except for 3D scans in which this should be number of slices times the TR."),
    ("numVolumes", "Number of volumes"),
    ("junkFrames", "Number of junk frames"),
    ("totalJunkedFrames", "Number of junk frames that have already been discarded from this time "
                          "series (this is useful for aligning the volume number of a stimulus set "
                          "in a stimulus file with the volumes in the time series)"),
    ("qform", "Qform matrix specifies the transformation to the scanner coordinate frame"),
    ("qformCode", "If qformCode is 0 it means the qform has never been set."),
    ("sform", "Sform matrix is set by mrAlign and usually specifies the transformation to the "
              "volume anatomy"),
    ("sformCode", "If sformCode is 0 it means the sform has never been set and mrLoadRet will use "
                  "the qform to compute the transform to the base anatomy. If mrAlign has been run "
                  "properly, then this value should be set to 1. This value can also be 3 if the "
                  "sform is a transformation to talairach coordinates."),
    ("vol2mag", "This is the xformation that takes the canonical base that this scan was aligned "
                "to into magnet coordinates. To set this field, you can use export from mrAlign."),
    ("vol2tal", "This is the xformation that takes the canonical base that this scan was aligned "
                "to into talairach coordinates. To set this field, you can export talairach "
                "coordinates from mrAlign.")]


@pytest.fixture
def stim_session(tmp_path):
    root = make_session(tmp_path / "s")
    yield root
    mlr.reset()


def _row(fields, name):
    (row,) = [f for f in fields if f[0] == name]
    return row


def _motioncomp_scan(v, root, raw_scans, name, description):
    """A scan of a new or existing group MotionComp made from the Raw scans ``raw_scans`` -- as
    a motion compensation (one) or a concatenation (several) records them: originalFileName and
    originalGroupName -- its time series a copy of the first one's (saveNewTSeries)."""
    if "MotionComp" not in view_get(v, "groupNames"):
        view_set(v, "newGroup", "MotionComp")
    view_set(v, "curGroup", "MotionComp")
    files = [f"run{s:02d}.nii" for s in raw_scans]
    sp = MatStruct(fileName=name, description=description, junkFrames=0.0,
                   originalFileName=cell_row(files), originalGroupName=cell_row(["Raw"] * len(files)))
    assert save_new_tseries_file(v, os.path.join(root, "Raw", "TSeries", files[0]), sp) == name
    return int(view_get(v, "nScans", 2))


def test_scan_info_rows_and_help_texts_are_scaninfos(stim_session):
    """No original scan, no stimfile: MATLAB's rows in its order with its help texts (its typo
    'frome' kept), every row read-only; totalJunkedFrames as num2str writes it, 'type=string'
    as MATLAB's row (it showed '[0.0]' before 2026-12-05)."""
    open_session(stim_session)
    v = new_view()
    f = I.scan_info_fields(v, 2, 1)
    assert [(r[0], r[-1]) for r in f] == MATLAB_ROWS
    assert all("editable=0" in r[2:-1] for r in f)
    assert _row(f, "totalJunkedFrames")[:4] == ["totalJunkedFrames", "0", "type=string",
                                               "editable=0"]
    assert _row(f, "description")[1] == "wedges ccw" and _row(f, "Filename")[1] == "run02.nii"
    assert _row(f, "numVolumes")[1] == 12 and _row(f, "junkFrames")[1] == 2
    assert view_get(v, "curScan") == 1 and [r[0] for r in I.scan_info_fields(v)][:2] == \
        ["description", "Filename"]                               # (the view's scan by default)


def test_scan_info_one_stimfile(stim_session):
    """scanInfo.m:115-116: one stimfile -- a row 'stimFilenames1' with its file name (the last
    path component), after the Original rows and before voxelSize."""
    set_links(stim_session, [S1, "", "", "sub/261204_stim03.mat"])
    open_session(stim_session)
    v = new_view()
    f = I.scan_info_fields(v, 1, 1)
    assert [r[0] for r in f][:5] == ["description", "Filename", "GroupName", "stimFilenames1",
                                     "voxelSize"]
    assert _row(f, "stimFilenames1") == ["stimFilenames1", S1, "editable=0", HELP_STIM]
    assert _row(I.scan_info_fields(v, 4, 1), "stimFilenames1")[1] == "261204_stim03.mat"
    assert not any(r[0].startswith("stimFilenames") for r in I.scan_info_fields(v, 2, 1))


@pytest.mark.parametrize("n, rows", [
    (4, [("stimFilenames1to4", "f1.mat, f2.mat, f3.mat, f4.mat")]),
    (5, [("stimFilenames1to4", "f1.mat, f2.mat, f3.mat, f4.mat"), ("stimFilenames5", "f5.mat")]),
    (6, [("stimFilenames1to4", "f1.mat, f2.mat, f3.mat, f4.mat"),
         ("stimFilenames5to6", "f5.mat, f6.mat")])])
def test_scan_info_stimfiles_four_to_a_row(stim_session, n, rows):
    """scanInfo.m:108-119: the stimfiles four to a row -- five give two rows,
    'stimFilenames1to4' and 'stimFilenames5' (a scan copied with the links of its originals:
    a cell in auxParams)."""
    open_session(stim_session)
    v = new_view()
    view_set(v, "auxParam", "stimFileName", cell_row([f"f{k}.mat" for k in range(1, n + 1)]), 3, 1)
    f = I.scan_info_fields(v, 3, 1)
    got = [(r[0], r[1]) for r in f if r[0].startswith("stimFilenames")]
    assert got == rows
    assert all(r[2:] == ["editable=0", HELP_STIM] for r in f if r[0].startswith("stimFilenames"))
    names = [r[0] for r in f]
    assert names.index(rows[0][0]) == 3 and names[3 + len(rows)] == "voxelSize"


def test_scan_info_nested_cells_are_flattened(stim_session):
    """cellArray(...,-1): a concatenation of Raw scans 1 and 4, scan 1 copied with two links (a
    cell in auxParams), gets a cell holding a cell from viewGet stimFilename -- every file is
    shown, in order."""
    set_links(stim_session, [S1, "", "", S3])
    open_session(stim_session)
    v = new_view()
    view_set(v, "auxParam", "stimFileName", cell_row(["a.mat", "b.mat"]), 1, 1)
    cat = _motioncomp_scan(v, stim_session, [1, 4], "concat.nii", "Concatenation of 1 and 4")
    names = view_get(v, "stimFilename", cat, 2)
    assert len(names) == 2 and np.size(names[0]) == 2              # (nested: a 1x2 cell)
    assert _row(I.scan_info_fields(v, cat, 2), "stimFilenames1to3")[1] == f"a.mat, b.mat, {S3}"
    assert I._flat_cell(None) == [] and I._flat_cell("x") == ["x"]


def test_scan_info_motioncomp_scan_stimfile_through_its_original(stim_session):
    """A motion-compensated scan has no link of its own: viewGet stimFilename gives its original
    scan's (Raw scan 1: 261204_stim01.mat) -- the row after its Original row; a concatenation of
    Raw scans 1 and 4 shows both originals and both stimfiles; one of Raw scan 3 (no link) no
    stimfile row (viewGet drops the empties)."""
    set_links(stim_session, [S1, S2, "", S3])
    open_session(stim_session)
    v = new_view()
    mc = _motioncomp_scan(v, stim_session, [1], "mc01.nii", "Full motion comp of run01")
    cat = _motioncomp_scan(v, stim_session, [1, 4], "concat.nii", "Concatenation of 1 and 4")
    bare = _motioncomp_scan(v, stim_session, [3], "mc03.nii", "Full motion comp of run03")
    f = I.scan_info_fields(v, mc, 2)
    assert [r[0] for r in f][:6] == ["description", "Filename", "GroupName", "Original1",
                                     "stimFilenames1", "voxelSize"]
    assert _row(f, "Original1")[1] == "Raw: run01.nii"
    assert _row(f, "stimFilenames1") == ["stimFilenames1", S1, "editable=0", HELP_STIM]
    assert _row(f, "GroupName")[1] == "MotionComp" and _row(f, "Filename")[1] == "mc01.nii"
    f = I.scan_info_fields(v, cat, 2)
    assert [r[0] for r in f][3:6] == ["Original1", "Original2", "stimFilenames1to2"]
    assert _row(f, "Original2")[1] == "Raw: run04.nii"
    assert _row(f, "stimFilenames1to2")[1] == f"{S1}, {S3}"
    assert not any(r[0].startswith("stimFilenames") for r in I.scan_info_fields(v, bare, 2))


def test_scan_info_params_of_the_associated_mat_file(stim_session):
    """scanInfo.m:70-93, :136-139: the fields of the params struct in the scan's mat file, in
    their order, after vol2tal: numbers as num2str writes them (an integer class, a vector, a
    matrix, [] as ''), texts as they are; logical, cell and struct fields left out, and the
    fields tseriesfiles, groupname, description, filename in any case and any holding
    'groupname'."""
    open_session(stim_session)
    v = new_view()
    mc = _motioncomp_scan(v, stim_session, [1], "mc01.nii", "Full motion comp of run01")
    params = MatStruct()
    params.baseScan = 1.0
    params.crop = np.array([[1.0, 2.0, 3.0, 4.0]])
    params.robust = True                                      # logical: not numeric
    params.interpMethod = "linear"
    params.emptyText = ""
    params.emptyNumber = None                                 # MATLAB's []
    params.tseriesfiles = cell_row(["run01.nii"])
    params.tSeriesFiles = "run01.nii"                         # (lowercased: tseriesfiles)
    params.groupName = "Raw"
    params.targetGroupName = "MotionComp"                     # (holds 'groupname')
    params.description = "Full motion comp"
    params.Description = "x"
    params.fileName = "mc01.nii"
    params.nested = MatStruct(a=1.0)
    params.cells = cell_row([1.0, 2.0])
    params.niters = np.int32(10)
    params.scale = 0.5
    params.matrix = np.array([[1.0, 2.0], [3.0, 4.0]])
    matfile.savemat(os.path.join(stim_session, "MotionComp", "TSeries", "mc01.mat"),
                    {"params": params, "transforms": cell_row([np.eye(4)])})
    f = I.scan_info_fields(v, mc, 2)
    names = [r[0] for r in f]
    tail = names[names.index("vol2tal") + 1:]
    assert tail == ["baseScan", "crop", "interpMethod", "emptyText", "emptyNumber", "niters",
                    "scale", "matrix"]
    got = {r[0]: r[1] for r in f}
    assert [got[k] for k in tail] == ["1", "1  2  3  4", "linear", "", "", "10", "0.5",
                                      "1  2\n3  4"]
    assert all(r[2:] == ["editable=0", HELP_PARAM] for r in f if r[0] in tail)
    assert not any(r[0] in tail for r in I.scan_info_fields(v, 1, 1))     # (Raw: no mat file)


def test_scan_info_params_absent_or_not_one_struct(stim_session):
    """No rows for a mat file without params, a params struct array (MATLAB errors: its fields
    are several values), a params that is no struct, or a mat file that cannot be read."""
    open_session(stim_session)
    v = new_view()
    mc = _motioncomp_scan(v, stim_session, [1], "mc01.nii", "mc")
    mat = os.path.join(stim_session, "MotionComp", "TSeries", "mc01.mat")
    n = len(I.scan_info_fields(v, mc, 2))
    for content in ({"transforms": cell_row([np.eye(4)])},
                    {"params": MatStructArray([MatStruct(a=1.0), MatStruct(a=2.0)])},
                    {"params": 3.0}):
        matfile.savemat(mat, content)
        assert len(I.scan_info_fields(v, mc, 2)) == n, content
    with open(mat, "wb") as fh:
        fh.write(b"not a MAT file")
    assert len(I.scan_info_fields(v, mc, 2)) == n
    matfile.savemat(mat, {"params": MatStructArray([MatStruct(a=7.0)])})     # (1x1: a struct)
    assert _row(I.scan_info_fields(v, mc, 2), "a") == ["a", "7", "editable=0", HELP_PARAM]
