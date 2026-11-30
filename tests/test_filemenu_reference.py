"""Compare the File and Edit menu items ported on 2026-11-29 with MATLAB: validation/filemenu_check.m
(suite 'filemenu' of tests/_reference.py; the tests skip while validation/reference_filemenu.mat
is missing). A part MATLAB could not run is skipped with its error message.

A. readdicomheader on the header dumps the script wrote (their text is recorded): ``matlab=True``
   gives MATLAB's struct exactly -- field names, order and values --, the default differs only in
   the fields docs/differences.md lists (a value str2num evaluates, a CRLF line, the last line
   without a newline), and the dumps MATLAB's eval fails on raise there.
B. On the script's session rebuilt here (the same two scans, mrInit): Use current scan's base
   (frames 0 and 3), Dicom Info's rows and viewGet dicom / dicomName / tr / 3d in its seven cases
   (and a dump whose MR Acquisition Type line has the blank before '//'), importROI of the same
   old ROI files onto the same base (and the renamed duplicate, an ROI whose viewType is [], and
   a view without a base), Copy / Paste sform on the same bases (with MATLAB_PIXDIM_SIGNS and
   matlab=True: MATLAB's signed voxel sizes; by default their magnitudes, and the voxel size of a
   base whose sform_code is 0 kept) and its refusals, and the four Transforms dialogs' changes
   (section B5, the same switches).
C. mlrExportOFF: every file's text for the same surface, colours and names; the two failures
   MATLAB leaves an empty file for; the negative zero of a normal; viewGet baseSurface of the
   same surface base and its export."""

import os
import re

import numpy as np
import pytest

from _reference import SUITES, reference
from _session_factory import make_session
from mrpytools.analysis.average import average_tseries
from mrpytools.core import viewset_session
from mrpytools.core.mlr import mlr
from mrpytools.core.validate import isbase, isroi
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.core.viewget_analysis import MatlabError
from mrpytools.edit import baseanatomy as BA
from mrpytools.edit import dicominfo as D
from mrpytools.edit import objects as EO
from mrpytools.io import matfile
from mrpytools.io.dicomheader import read_dicom_header
from mrpytools.io.freesurfer import save_vff
from mrpytools.io.matfile import MatStruct, MatStructArray, is_empty
from mrpytools.io.surfexport import mlr_export_off
from mrpytools.mlab import cell_items
from mrpytools.roi import importold as IO

pytestmark = pytest.mark.matlab_reference("filemenu")


@pytest.fixture(scope="module")
def ref():
    if "filemenu" not in SUITES:
        pytest.skip("suite 'filemenu' not registered in tests/_reference.py yet")
    return reference("filemenu")


def _part(part, label):
    if not is_empty(part.get("error")) and str(part.error):
        pytest.skip(f"MATLAB could not run part {label}: {part.error}")
    return part


def _cells(x):
    if is_empty(x):
        return []
    if isinstance(x, MatStructArray):
        return list(x)
    if isinstance(x, (list, tuple)):
        return list(x)
    if isinstance(x, np.ndarray) and x.dtype == object:
        return cell_items(x)
    return [x]


def _text(x):
    return "" if x is None or (not isinstance(x, str) and is_empty(x)) else str(x)


def _num(x):
    return float(np.ravel(np.asarray(x, dtype=float))[0])


def _write(path, text):
    with open(path, "wb") as f:
        f.write(text.encode("latin-1"))
    return str(path)


def _same_value(port, mat, label):
    """A struct field: text as text, numbers to the bit (MATLAB's double) or as arrays."""
    if isinstance(port, str) or isinstance(mat, str):
        assert _text(port) == _text(mat), label
    elif isinstance(port, MatStruct):
        _same_struct(port, mat, label)
    elif port is None:
        assert is_empty(mat), label
    else:
        np.testing.assert_array_equal(np.asarray(port, dtype=float).ravel(),
                                      np.asarray(mat, dtype=float).ravel(), err_msg=label)


def _same_struct(port, mat, label=""):
    assert isinstance(mat, MatStruct), label
    assert list(port.keys()) == list(mat.keys()), label
    for k in mat.keys():
        _same_value(port[k], mat[k], f"{label}.{k}")


# ============================================================================== A. readdicomheader
# (MATLAB failed on the whole dump of a filemenu_check.m before 2026-11-30 -- its CRLF line's
# '\r' inside eval's quotes -- so a reference made then skips part A)
def test_read_dicom_header_matches_matlab(ref, tmp_path):
    a = _part(ref.dicomHeader, "A")
    path = _write(tmp_path / "scan-header.txt", _text(a.text))
    if _text(a.get("headerError")):
        with pytest.raises(MatlabError):                  # MATLAB failed: so does matlab=True
            read_dicom_header(path, matlab=True)
        return
    _same_struct(read_dicom_header(path, matlab=True), a.header, "header")
    # by default: MATLAB's but for the documented fixes
    h = read_dicom_header(path)
    m = a.header
    assert h.ACQ.dB_dt == "1-2" and _num(m.ACQ.dB_dt) == -1.0          # str2num evaluated
    assert h.ACQ.Value_Pi == "pi" and _num(m.ACQ.Value_Pi) == 3.141593
    assert h.ACQ.Pixel_Bandwidth == 1500.0 and _num(m.ACQ.Pixel_Bandwidth) == 150.0
    for g in m.keys():
        for k in m[g].keys():
            if (g, k) not in (("ACQ", "dB_dt"), ("ACQ", "Value_Pi"), ("ACQ", "Pixel_Bandwidth")):
                _same_value(h[g][k], m[g][k], f"{g}.{k}")
    assert list(h.ACQ.keys()) == list(m.ACQ.keys())


def test_read_dicom_header_line_by_line(ref, tmp_path):
    """Every line of the dump alone: MATLAB's struct, or MATLAB's failure (a line it skips
    leaves readdicomheader's output unset)."""
    a = _part(ref.dicomHeader, "A")
    if "lines" not in a:
        pytest.skip("reference made before filemenu_check.m read the lines one by one")
    lines = _cells(a.lines)
    assert "".join(_text(c.text) for c in lines) == _text(a.text)
    for k, c in enumerate(lines, start=1):
        path = _write(tmp_path / f"line{k}-header.txt", _text(c.text))
        label = f"line {k}: {_text(c.text)!r}"
        if _text(c.error):
            with pytest.raises(MatlabError):
                read_dicom_header(path, matlab=True)
        else:
            _same_struct(read_dicom_header(path, matlab=True), c.header, label)


def test_read_dicom_header_where_matlab_fails(ref, tmp_path):
    a = _part(ref.dicomHeader, "A")
    for k, c in enumerate(_cells(a.crash)):
        assert _text(c.error), f"MATLAB read crash case {k + 1}"     # (eval failed)
        path = _write(tmp_path / f"crash{k}.txt", _text(c.text))
        with pytest.raises(MatlabError):
            read_dicom_header(path, matlab=True)
        assert len(read_dicom_header(path).keys()) == 1               # read here


# ============================================================================== B. the session
@pytest.fixture
def sess(ref, tmp_path, monkeypatch):
    b = _part(ref.session, "B")
    dims = [int(x) for x in np.ravel(b.dims)]
    frames = int(_num(b.nFrames))
    x, y, z, t = np.indices(dims + [frames]) + 1
    data4 = 100 + x + 10 * y + 100 * z + 1000 * t
    datas = [(s * data4).astype(np.float32) for s in (1, 2)]
    v = make_session(str(tmp_path / "s"), datas, junk=0, monkeypatch=monkeypatch)
    yield v, tmp_path / "s", b
    mlr.reset()


def test_use_current_scan_matches_matlab(sess, monkeypatch):
    v, root, b = sess
    u = _part(b.useCurrentScan, "B1")
    for c in _cells(u.cases):
        view_set(v, "curScan", int(_num(c.scan)))
        asked = []
        monkeypatch.setattr(mlr, "ask", lambda q, choices=None, default=None, _f=_num(c.frameNum):
                            asked.append((q, choices)) or {"frameNum": _f})
        assert BA.use_current_scan(v) == _text(c.name)
        dialog = _cells(c.dialogs)[-1]
        assert asked[-1][0] == _text(dialog.title)
        info = [_cells(row) for row in _cells(dialog.paramsInfo)][0]
        assert asked[-1][1][0][0] == info[0] and asked[-1][1][0][2:] == info[2:]
        bn = view_get(v, "curBase")
        base = view_get(v, "base", bn)
        assert {"single": np.float32, "double": np.float64}[_text(c.dataClass)] == \
            np.asarray(base.data).dtype, "the data's class"
        np.testing.assert_allclose(np.asarray(base.data, dtype=float), c.data, rtol=1e-7)
        for k in ("dim", "qform44", "sform44", "qform_code", "sform_code"):
            np.testing.assert_allclose(np.ravel(np.asarray(base.hdr[k], dtype=float)),
                                       np.ravel(np.asarray(c.hdr[k], dtype=float)), err_msg=k)
        # pixdim: qfac, the voxel sizes and the TR as MATLAB's. pixdim(6:8) are the scan file's
        # own (the base gets the scan's header): the files of MATLAB's session have 0 there
        # (cbiCreateNiftiHeader), this test's (tests/_session_factory.py) 1
        pd = np.ravel(np.asarray(base.hdr.pixdim, dtype=float))
        np.testing.assert_allclose(pd[:5], np.ravel(np.asarray(c.hdr.pixdim, dtype=float))[:5],
                                   err_msg="pixdim")
        scan_hdr = view_get(v, "niftiHdr", int(_num(c.scan)))
        np.testing.assert_array_equal(pd[5:],
                                      np.ravel(np.asarray(scan_hdr.pixdim, dtype=float))[5:])
        np.testing.assert_allclose(view_get(v, "baseXform", bn), c.baseXform)
        np.testing.assert_allclose(np.ravel(view_get(v, "baseVoxelSize", bn)),
                                   np.ravel(c.baseVoxelSize))
        np.testing.assert_array_equal(np.ravel(view_get(v, "baseDims", bn)), np.ravel(c.baseDims))
        for k in ("curCoords", "rotate", "permutationMatrix", "clip", "range"):
            if not is_empty(c[k]):
                np.testing.assert_allclose(np.asarray(base[k], dtype=float),
                                           np.asarray(c[k], dtype=float).reshape(np.shape(base[k])),
                                           err_msg=k)
        assert view_get(v, "numBase") == int(_num(c.numBase))


def _matlab_rows(c):
    """dicomInfo's paramsInfo as MATLAB recorded it: a list of rows, each a list of items."""
    return [_cells(row) for row in _cells(c.paramsInfo)]


def _same_rows(port, mat, label):
    assert len(port) == len(mat), label
    for pr, mr in zip(port, mat):
        assert len(pr) == len(mr) and pr[0] == mr[0], (label, pr[0])
        assert pr[2:] == [_text(x) for x in mr[2:]], (label, pr[0])
        pv, mv = pr[1], mr[1]
        if isinstance(pv, np.ndarray) and pv.dtype == object:
            mv = _cells(mv)
            assert len(mv) == pv.size, (label, pr[0])
            for p1, m1 in zip(pv.ravel(order="F"), mv):
                _same_value(p1, m1, f"{label} {pr[0]}")
        else:
            _same_value(pv, mv, f"{label} {pr[0]}")


def test_dicom_info_matches_matlab(sess, ref, headless_ui, monkeypatch):
    v, root, b = sess
    d = _part(b.dicomInfo, "B2")
    raw = view_get(v, "groupNum", "Raw")
    ts = root / "Raw" / "TSeries"
    texts = [_text(t) for t in _cells(d.nyuTexts)]
    headers = []
    for k, t in enumerate(texts, start=1):
        headers.append(read_dicom_header(_write(root / f"nyu{k}-header.txt", t), matlab=True))
    for h, m in zip(headers, _cells(d.headers)):
        _same_struct(h, m, "header struct")
    shown = []
    monkeypatch.setattr(headless_ui, "params_dialog",
                        lambda title, info, defaults=None, **k: shown.append((title, info)))
    cases = {_text(c.label): c for c in _cells(d.cases)}

    def check(label, scan, group):
        c = cases[label]
        if _text(c.error):
            return c
        dicom = view_get(v, "dicom", scan, group)
        mdicom = _cells(c.dicom)
        assert len(dicom) == len(mdicom), label
        for p1, m1 in zip(dicom, mdicom):
            _same_value(p1, m1, f"{label} dicom")
        assert [os.path.basename(n) for n in view_get(v, "dicomName", scan, group)] == \
            [_text(x) for x in _cells(c.dicomNameFiles)], label
        tr = view_get(v, "tr", scan, group)
        assert (tr is None and is_empty(c.tr)) or tr == _num(c.tr), label
        is3d = view_get(v, "3d", scan, group)
        if is_empty(c.is3d):
            assert is3d is None, label
        elif isinstance(c.is3d, str):                # a dicomInfo struct's MRAcquisitionType
            assert _text(is3d) == _text(c.is3d), label
        else:                                        # strcmp of a header dump's ACQ line
            assert isinstance(is3d, bool) and is3d == bool(_num(c.is3d)), label
        n = len(shown)
        info = D.dicom_info(scan, group, view=v)
        if int(_num(c.called)):
            _same_rows(info, _matlab_rows(c), label)
            assert _text(c.title) == "Dicom parameters"
            if info:
                assert len(shown) == n + 1 and shown[-1][0] == "Dicom parameters", label
            else:                                  # (MATLAB's mrParamsDialog shows nothing)
                assert len(shown) == n, label
        else:
            assert info is None and len(shown) == n, label
            assert headless_ui.messages[-1] in _text(c.printed), label
        return c

    view_set(v, "auxParam", "dicomInfo", d.stanford, 1, raw)
    check("stanford", 1, raw)
    _write(ts / "run02-header.txt", texts[0])
    check("nyuOne", 2, raw)
    average_tseries(v, default_params=True)
    ave = view_get(v, "groupNum", "Averages")
    assert [os.path.basename(str(x)) for x in _cells(view_get(v, "originalFileName", 1, ave))] == \
        [_text(x) for x in _cells(d.averageOriginalFileName)]
    check("averageBefore", 1, ave)
    view_set(v, "auxParam", "dicomInfo", headers[0], 1, raw)
    view_set(v, "auxParam", "dicomInfo", headers[1], 2, raw)
    check("nyuAverage", 1, ave)
    view_set(v, "auxParam", "dicomInfo", headers[2], 1, raw)
    c = cases["nyuMissingField"]
    assert _text(c.error)                       # MATLAB: a missing field of the second header
    info = D.dicom_info_params(v, 1, ave)
    assert info[-1][0] == "Flip_Angle" and list(info[-1][1].ravel()) == [90.0, ""]
    view_set(v, "auxParam", "dicomInfo", MatStruct(Manufacturer="GE"), 1, raw)
    c = check("stanfordEmpty", 1, raw)
    assert int(_num(c.called)) and not _matlab_rows(c)     # (mrParamsDialog of {}: nothing shown)
    # Scan 2 still has the dicomInfo auxParam of the nyuAverage case, which viewGet dicom takes
    # before any header dump (viewGet.m:897-911). filemenu_check.m clears it here since
    # 2026-11-30 (d.clearedScan2); in a reference made before, MATLAB gave that header (tr 1.6,
    # 3d []) for 'none' and 'nyuBlank3D' -- and so does the port, which follows the same steps.
    cleared = bool(_num(d.get("clearedScan2", 0)))
    if cleared:
        view_set(v, "auxParam", "dicomInfo", np.zeros((0, 0)), 2, raw)
    os.remove(ts / "run02-header.txt")
    check("none", 2, raw)
    if "nyuBlank3D" in cases:
        # 'ACQ MR Acquisition Type //3D' (the blank before '//'): readdicomheader names it
        # MR_Acquisition_Type_, which viewGet 3d asks for -- read only once scan 2 has no auxParam
        _write(ts / "run02-header.txt", _text(d.blankText))
        c = check("nyuBlank3D", 2, raw)
        if cleared and not _text(c.error):
            assert view_get(v, "3d", 2, raw) is True and bool(_num(c.is3d))
        os.remove(ts / "run02-header.txt")


def _volume_base(name, dims, sform, vox):
    pd = np.ones((8, 1))
    pd[1:4, 0] = vox
    s = np.asarray(sform, dtype=float)
    hdr = MatStruct(sform44=s, qform44=s.copy(), sform_code=1.0, qform_code=1.0, pixdim=pd,
                    srow_x=s[0:1].copy(), srow_y=s[1:2].copy(), srow_z=s[2:3].copy())
    return isbase(MatStruct(data=np.zeros(dims), hdr=hdr, name=name,
                            permutationMatrix=np.eye(3)))[1]


def test_import_roi_matches_matlab(sess, ref, headless_ui, monkeypatch, tmp_path):
    v, root, b = sess
    r = _part(b.importROI, "B3")
    view_set(v, "newBase", _volume_base("impBase", [int(x) for x in np.ravel(r.baseDims)],
                                        r.sform, np.ravel(r.baseVoxelSize)))
    np.testing.assert_allclose(view_get(v, "baseXform"), r.baseXform)
    old = np.asarray(r.oldCoords, dtype=float)
    folder = tmp_path / "oldROIs"
    folder.mkdir()
    files = []
    for name, rois in (("inplane.mat", MatStruct(name="ipROI", viewType="Inplane", color="b",
                                                 coords=old)),
                       ("gray.mat", MatStruct(name="grayROI", viewType="Gray",
                                              color=np.array([[1.0, 0.0, 0.0]]), coords=old)),
                       ("noview.mat", MatStruct(name="nvROI", color="g", coords=old))):
        matfile.savemat(str(folder / name), {"ROI": rois})
        files.append(str(folder / name))
    matfile.savemat(str(folder / "other.mat"), {"x": 1.0})
    files.append(str(folder / "other.mat"))
    view_set(v, "prevROIcoords", np.ones((4, 1)))
    IO.import_roi(v, files)
    assert view_get(v, "roiNames") == [_text(x) for x in _cells(r.roiNames)]
    assert view_get(v, "currentROI") == int(_num(r.currentROI))
    assert (view_get(v, "prevROIcoords") is None) == bool(_num(r.prevROIcoordsEmpty))
    assert bool(_num(r.importROIPathIsFolder))
    for n, m in enumerate(_cells(r.rois), start=1):
        p = view_get(v, "roi", n)
        for k in m.keys():
            if k == "date":
                continue
            assert k in p, k
            _same_value(p[k], m[k], f"ROI {n}.{k}")
    assert IO.IMPORT_NOTE in [_text(x) for x in _cells(r.messages)]
    # the renamed duplicate: selected by its old name (MATLAB quirk kept)
    dup = isroi(MatStruct(name="dup", coords=np.ones((4, 1)), xform=np.eye(4),
                          voxelSize=np.array([[1.0, 1.0, 1.0]]), color="r"))[1]
    view_set(v, "newROI", dup)
    other = dup.copy(deep=False)
    other.name = "other"
    view_set(v, "newROI", other)
    matfile.savemat(str(folder / "dup.mat"), {"ROI": MatStruct(name="dup", viewType="Inplane",
                                                               color="y",
                                                               coords=np.array([[1.0], [2.0], [3.0]]))})
    monkeypatch.setattr(mlr, "ask", lambda q, choices=None, default=None:
                        {"roiName": "dup2", "replace": 0})
    IO.import_roi(v, [str(folder / "dup.mat")])
    assert view_get(v, "roiNames") == [_text(x) for x in _cells(r.dupRoiNames)]
    assert view_get(v, "currentROI") == int(_num(r.dupCurrentROI))
    if "emptyViewCoords" in r:
        # a viewType of []: the Gray conversion, as importROI.m:51 gives it
        matfile.savemat(str(folder / "emptyview.mat"),
                        {"ROI": MatStruct(name="evROI", viewType=None, color="c", coords=old)})
        IO.import_roi(v, [str(folder / "emptyview.mat")])
        np.testing.assert_array_equal(view_get(v, "roi", view_get(v, "roiNum", "evROI")).coords,
                                      r.emptyViewCoords)
    # without a base MATLAB fails (viewGet 'baseXform' tests the empty base number with &&) --
    # or, failing that, gives an Inplane ROI an empty xform: here both are refused
    nb = r.noBase
    assert _text(nb.grayError)
    assert _text(nb.inplaneError) or is_empty(nb.get("inplaneXform"))
    w = new_view()
    with pytest.raises(RuntimeError, match="Load the anatomy"):
        IO.import_roi(w, [files[0]])


def _sform_base(name, record):
    """A base as filemenu_check's sformBase made it, its header as MATLAB recorded it."""
    data = np.arange(1, 61, dtype=float).reshape((3, 4, 5), order="F")
    hdr = MatStruct(sform44=np.asarray(record.sform44, dtype=float),
                    srow_x=np.asarray(record.srow_x, dtype=float).reshape(1, 4),
                    srow_y=np.asarray(record.srow_y, dtype=float).reshape(1, 4),
                    srow_z=np.asarray(record.srow_z, dtype=float).reshape(1, 4),
                    sform_code=_num(record.sform_code), qform44=np.asarray(record.qform44, float),
                    qform_code=_num(record.qform_code),
                    pixdim=np.asarray(record.pixdim, dtype=float).reshape(-1, 1))
    return isbase(MatStruct(data=data, hdr=hdr, name=name, permutationMatrix=np.eye(3)))[1]


def _same_record(v, n, m, label, signs, kept=None):
    """Base ``n``'s header against MATLAB's record ``m``; ``kept``: the record whose voxel size
    the port keeps where MATLAB resets it (a base whose sform is not used)."""
    h = v.s.baseVolumes[n - 1].hdr
    for k in ("sform44", "srow_x", "srow_y", "srow_z", "sform_code", "qform44", "qform_code"):
        np.testing.assert_allclose(np.ravel(np.asarray(h[k], dtype=float)),
                                   np.ravel(np.asarray(m[k], dtype=float)), err_msg=(label, k),
                                   atol=1e-12)
    src = m if kept is None else kept
    want = np.ravel(np.asarray(src.pixdim, dtype=float))
    if not signs:
        want = np.abs(want)
    np.testing.assert_allclose(np.ravel(np.asarray(h.pixdim, dtype=float))[1:4], want[1:4],
                               atol=1e-12, err_msg=(label, "pixdim"))
    np.testing.assert_allclose(view_get(v, "baseXform", n), m.baseXform, atol=1e-12)
    vs = np.ravel(np.asarray(src.baseVoxelSize, dtype=float))
    np.testing.assert_allclose(np.ravel(view_get(v, "baseVoxelSize", n)),
                               vs if signs else np.abs(vs), atol=1e-12)


def _with_sform(record, sform, code):
    """A 'before' record with another sform (the bases filemenu_check's sformBase makes share
    their qform and pixdim)."""
    rec = record.copy(deep=False)
    m = np.asarray(sform, dtype=float)
    rec.sform44 = m
    rec.srow_x, rec.srow_y, rec.srow_z = (m[i:i + 1].copy() for i in range(3))
    rec.sform_code = float(code)
    return rec


@pytest.mark.parametrize("signs", [True, False])
def test_copy_and_paste_sform_match_matlab(sess, ref, headless_ui, monkeypatch, signs):
    """signs=True reproduces MATLAB (MATLAB_PIXDIM_SIGNS, paste's matlab=True); the defaults
    differ in the voxel sizes' signs and -- onto the base whose sform_code is 0 -- keep its voxel
    size."""
    v, root, b = sess
    p = _part(b.sform, "B4")
    monkeypatch.setattr(viewset_session, "MATLAB_PIXDIM_SIGNS", signs)
    cases = {_text(c.label): c for c in _cells(p.cases)}
    for label, c in cases.items():
        if _text(c.error):
            pytest.fail(f"MATLAB could not run paste case {label}: {c.error}")
    # the four bases as MATLAB made them: sfB's and sfC's headers before their first paste, sfA
    # and sfO alike with their own sforms
    rec_b, rec_c = cases["flip"].before, cases["codeZero"].before
    records = [_with_sform(rec_b, p.A, 1), _with_sform(rec_b, p.O, 1), rec_b, rec_c]
    for name, rec in zip(("sfA", "sfO", "sfB", "sfC"), records):
        view_set(v, "newBase", _sform_base(name, rec))
    offset = int(np.ravel(p.baseNums)[0]) - 1          # (MATLAB's view held three bases more)
    for label in ("flip", "oblique", "codeZero"):
        c = cases[label]
        view_set(v, "curBase", int(_num(c["from"])) - offset)
        np.testing.assert_allclose(EO.copy_base_sform(v), c.clipboard)
        to = int(_num(c.to)) - offset
        view_set(v, "curBase", to)
        n0 = len(headless_ui.messages)
        EO.paste_base_sform(v, matlab=signs)
        said = headless_ui.messages[n0:]
        if label == "codeZero" and not signs:
            # the fix: a base shown with its qform keeps its voxel size
            _same_record(v, to, c.after, label, signs, kept=c.before)
            assert not any("implied pixel dims" in m for m in said)
            continue
        _same_record(v, to, c.after, label, signs)
        line = [m for m in _text(c.printed).splitlines() if "implied pixel dims" in m][0]
        if signs:
            assert line.strip() in said, label
        else:
            assert any(m.startswith("(viewSet:baseSform) The implied pixel dims") for m in said)
    bad = {_text(c.label): c for c in _cells(p.bad)}
    assert "Clipboard does not contain a valid transformation matrix" in _text(bad["base"].error)
    assert "Clipboard does not contain a valid transformation matrix" in _text(bad["empty"].error)
    assert _text(bad["never set"].error)              # (MATLAB: no MLR.clipboard field)
    for clip in ([view_get(v, "base")], []):
        mlr.clipboard = clip
        with pytest.raises(RuntimeError, match="Clipboard does not contain"):
            EO.paste_base_sform(v)


def _same_scan(v, s, g, m, label, signs, kept=None):
    """Scan ``s``'s header against MATLAB's scanRecord ``m``; ``kept``: the record whose voxel
    size the port keeps where MATLAB resets it (a scan whose sform is not used)."""
    hdr = view_get(v, "niftiHdr", s, g)
    for k in ("sform44", "sform_code", "qform44"):
        np.testing.assert_allclose(np.ravel(np.asarray(hdr[k], dtype=float)),
                                   np.ravel(np.asarray(m[k], dtype=float)), atol=1e-12,
                                   err_msg=(label, k))
    src = m if kept is None else kept
    want = np.ravel(np.asarray(src.pixdim, dtype=float))[1:4]
    vs = np.ravel(np.asarray(src.voxelSize, dtype=float))
    if not signs:
        want, vs = np.abs(want), np.abs(vs)
    np.testing.assert_allclose(np.ravel(np.asarray(hdr.pixdim, dtype=float))[1:4], want,
                               atol=1e-12, err_msg=(label, "pixdim"))
    np.testing.assert_allclose(np.ravel(view_get(v, "scanVoxelSize", s, g)), vs, atol=1e-12,
                               err_msg=(label, "voxelSize"))
    np.testing.assert_allclose(view_get(v, "scanSform", s, g), m.scanSform, atol=1e-12)
    assert _num(view_get(v, "sformCode", s, g)) == _num(m.sformCode), label
    np.testing.assert_allclose(view_get(v, "scan2mag", s, g), m.scan2mag, atol=1e-12)


@pytest.mark.parametrize("signs", [True, False])
def test_transform_dialogs_match_matlab(sess, ref, headless_ui, monkeypatch, signs):
    """Edit > Scan > Transforms > sform / scan2base and Edit > Base Anatomy > Transforms > sform
    / base2scan answered Yes (edit/transforms.py with the values: no dialog), case by case on
    the same scans and bases, against the viewSet lines MATLAB's dialogs run (section B5):
    the headers, the voxel sizes, base2scan. signs=True reproduces MATLAB (MATLAB_PIXDIM_SIGNS,
    matlab=True); the defaults differ in the voxel sizes' signs and keep the voxel size of a scan
    or base whose sform code is left 0."""
    from mrpytools.edit import transforms as TR
    v, root, b = sess
    if "transforms" not in b:
        pytest.skip("reference_filemenu.mat was made before section B5 (the Transforms "
                    "dialogs): run validation/filemenu_check.m again")
    t = _part(b.transforms, "B5")
    monkeypatch.setattr(viewset_session, "MATLAB_PIXDIM_SIGNS", signs)
    cases = _cells(t.cases)
    for c in cases:
        if _text(c.error):
            pytest.fail(f"MATLAB could not run Transforms case {_text(c.label)}: {c.error}")
    by_label = {_text(c.label): c for c in cases}
    n_t = int(np.ravel(t.baseNums)[0])
    # the two bases as MATLAB made them (their headers before the first case on each)
    view_set(v, "newBase", _sform_base("tfBase", by_label["scanSform"].baseBefore))
    view_set(v, "newBase", _sform_base("tfZero", by_label["baseSformZero"].baseBefore))
    raw = view_get(v, "groupNum", "Raw")
    _same_scan(v, 1, raw, by_label["scanSform"].scanBefore, "scan 1 before", signs)
    for c in cases:
        label, kind = _text(c.label), _text(c.kind)
        scan = int(_num(c.scan))
        base = view_get(v, "baseNum", "tfBase" if int(_num(c.base)) == n_t else "tfZero")
        view_set(v, "curGroup", raw)
        view_set(v, "curScan", scan)
        view_set(v, "curBase", base)
        np.testing.assert_allclose(view_get(v, "base2scan"), c.base2scanBefore, atol=1e-10,
                                   err_msg=label)
        m = np.asarray(c.M, dtype=float)
        code = None if is_empty(c.code) else _num(c.code)
        n0 = len(headless_ui.messages)
        if kind == "scanSform":
            assert TR.edit_scan_sform(v, m, code, matlab=signs)
        elif kind == "scan2base":
            assert TR.edit_scan2base(v, m)
        elif kind == "baseSform":
            assert TR.edit_base_sform(v, m, code, matlab=signs)
        else:
            assert TR.edit_base2scan(v, m)
        kept = not signs and code == 0
        _same_scan(v, scan, raw, c.scanAfter, label, signs,
                   kept=c.scanBefore if kept and kind == "scanSform" else None)
        _same_record(v, base, c.baseAfter, label, signs,
                     kept=c.baseBefore if kept and kind == "baseSform" else None)
        np.testing.assert_allclose(view_get(v, "base2scan"), c.base2scan, atol=1e-10,
                                   err_msg=label)
        lines = [ln.strip() for ln in _text(c.printed).splitlines() if "implied pixel dims" in ln]
        said = [s for s in headless_ui.messages[n0:] if "implied pixel dims" in s]
        if signs:
            assert said == lines, label
        else:
            assert len(said) == (0 if kept else len(lines)), label


# ============================================================================== C. mlrExportOFF
_SPECS = ("none.obj", "grey.obj", "rgb.obj", "image.obj", "vff.obj", "noext", "tri.stl",
          "upper.STL", "unknown.ply", "wrongsize.obj", "twocols.obj", "missingvff.obj")


def _paths_out(text):
    """A message with each path written as its file name (MATLAB's folder is not this one)."""
    return re.sub(r"\S*[/\\](\S+)", r"\1", text)


def _messages(printed):
    """mlrExportOFF's messages in what MATLAB printed (without disppercent's progress lines),
    paths as file names."""
    return [_paths_out(ln.strip()) for ln in _text(printed).replace("\r", "\n").split("\n")
            if ln.strip().startswith("(mlrExportOFF)")
            and not any(w in ln for w in ("Writing", "Converting"))]


def test_mlr_export_off_matches_matlab(ref, tmp_path, headless_ui):
    x = _part(ref.export, "C")
    off = MatStruct(vtcs=np.asarray(x.vtcs, dtype=float), tris=np.asarray(x.tris, dtype=float))
    rgb = np.asarray(x.rgb, dtype=float)
    colours = {"none.obj": None, "grey.obj": np.asarray(x.grey, dtype=float).reshape(-1, 1),
               "rgb.obj": rgb, "image.obj": rgb.reshape((4, 1, 3), order="F"),
               "vff.obj": str(tmp_path / "curv.vff"), "noext": rgb, "tri.stl": rgb,
               "upper.STL": None, "unknown.ply": rgb, "wrongsize.obj": np.ones((3, 3)),
               "twocols.obj": np.ones((4, 2)), "missingvff.obj": str(tmp_path / "none.vff")}
    save_vff(str(tmp_path / "curv.vff"), np.ravel(np.asarray(x.vffValues, dtype=float)))
    for c in _cells(x.files):
        name = _text(c.name)
        assert name in _SPECS
        n0 = len(headless_ui.messages)
        out = mlr_export_off(str(tmp_path / name), off, colours[name])
        said = [_paths_out(m.strip()) for m in headless_ui.messages[n0:]]
        written = tmp_path / _text(c.written)
        if name == "twocols.obj":
            # MATLAB fails writing n x 2 colours after opening the file: an empty file; here the
            # colours are refused with the message for a wrong size and the file is written
            assert _text(c.error) and int(_num(c.bytes)) == 0
            assert out is not None and said == [
                "(mlrExportOFF) Vertex colors must be a grayscale color a r,g,b triplet. Ignoring"]
            assert open(out).read() == _text(dict((_text(e.name), e) for e in
                                                  _cells(x.files))["none.obj"].text)
            continue
        if name == "missingvff.obj":
            # MATLAB opens the file first, so its refusal leaves an empty file: here none
            assert int(_num(c.exists)) and int(_num(c.bytes)) == 0
            assert out is None and not written.exists()
            assert said == _messages(c.printed)
            continue
        assert not _text(c.error), (name, c.error)
        assert said == _messages(c.printed), name
        if int(_num(c.exists)):
            assert out == str(written), name
            assert open(written, newline="").read() == _text(c.text), name
        else:
            assert out is None and not written.exists(), name
    # a normal with a negative zero, as MATLAB's %f prints it
    neg = x.negzero
    off2 = MatStruct(vtcs=np.asarray(x.off2.vtcs, dtype=float),
                     tris=np.asarray(x.off2.tris, dtype=float).reshape(-1, 3))
    out = mlr_export_off(str(tmp_path / "negzero.stl"), off2)
    assert open(out).read() == _text(neg.text)
    assert _text(x.negzeroSprintf) == "%f" % -0.0


def test_base_surface_and_its_export_match_matlab(ref, tmp_path, monkeypatch):
    x = _part(ref.export, "C")
    s = _part(x.baseSurface, "C (baseSurface)")
    wm, gm = np.asarray(s.wm, dtype=float), np.asarray(s.gm, dtype=float)
    tris = np.asarray(s.tris, dtype=float)
    n = len(wm)
    cm = MatStruct(path="/nonexistent", innerSurfaceFileName="in.off", innerCoordsFileName="in.off",
                   outerSurfaceFileName="out.off", outerCoordsFileName="out.off",
                   curvFileName="c.vff", anatFileName="a.hdr", innerCoords=wm.reshape(1, n, 1, 3),
                   outerCoords=gm.reshape(1, n, 1, 3), innerVtcs=wm, outerVtcs=gm, tris=tris,
                   coords=wm.reshape(1, n, 1, 3), dims=np.array([[10.0, 12.0, 8.0]]))
    pd = np.ones((8, 1))
    hdr = MatStruct(sform44=np.eye(4), qform44=np.eye(4), sform_code=0.0, qform_code=0.0,
                    pixdim=pd)
    sb = isbase(MatStruct(data=np.linspace(-1, 1, n).reshape(1, n), hdr=hdr, name="surf",
                          permutationMatrix=np.eye(3), coordMap=cm, type=2.0))[1]
    v = make_session(str(tmp_path / "s"), [np.zeros((4, 5, 3, 6), np.float32)], junk=0,
                     monkeypatch=monkeypatch)
    try:
        view_set(v, "newBase", sb)
        nb = view_get(v, "baseNum", "surf")
        np.testing.assert_allclose(np.ravel(view_get(v, "corticalDepth", nb)),
                                   np.ravel(s.corticalDepth))
        surf = view_get(v, "baseSurface", nb)
        np.testing.assert_allclose(surf.vtcs, s.vtcs)
        np.testing.assert_array_equal(surf.tris, s.surfTris)
        np.testing.assert_allclose(view_get(v, "baseSurface", nb, 0.25).vtcs, s.vtcs25)
        out = mlr_export_off(str(tmp_path / "surfbase.obj"), surf, np.asarray(s.colors, float))
        assert open(out).read() == _text(s.export.text)
    finally:
        mlr.reset()
