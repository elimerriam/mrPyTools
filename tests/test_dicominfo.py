"""Edit > Scan > Dicom Info: readdicomheader (io/dicomheader.py), viewGet 'dicom' / 'dicomName' /
'tr' / '3d' (core/viewget_session.py), dicomInfo (edit/dicominfo.py) and the contingent text
fields of the parameter dialog it needs (core/paramsinfo.py ContingentValue). The comparison with
MATLAB is tests/test_filemenu_reference.py."""

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools.analysis.average import average_tseries
from mrpytools.core import paramsinfo as P
from mrpytools.core.mlr import mlr, open_session
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.core.viewget_analysis import MatlabError
from mrpytools.edit import dicominfo as D
from mrpytools.io.dicomheader import literal_str2num, printed_value, read_dicom_header, strtok
from mrpytools.io.matfile import MatStruct
from mrpytools.mlab import cell_row

#: an AFNI dicom_hdr dump: numbers, text, a backslash list, an empty value, a name with a quote
#: and a slash, a hex element and a hex group (skipped), a value MATLAB's str2num evaluates
#: ('1-2'), overlapping '//' delimiters, and a last line without a newline
HEADER = (
    "0002 0000        4 [128     ] //    META Group Length//196\n"
    "0002 0001        2 [144     ] //    META File Meta Information Version//\n"
    "0008 0008       22 [354     ] //                  ID Image Type//ORIGINAL\\PRIMARY\\M\\ND\n"
    "0008 0020        8 [672     ] //              ID Study Date//20050208\n"
    "0008 0030       14 [688     ] //              ID Study Time//093012.500000\n"
    "0010 0010        8 [800     ] //        PAT Patient's Name//Doe^J\n"
    "0018 0050        2 [900     ] //    ACQ Slice Thickness//3\n"
    "0018 0080        4 [1014    ] //            ACQ Repetition Time//1500\n"
    "0018 0081        2 [1026    ] //                  ACQ Echo Time//30\n"
    "0018 0084       10 [1040    ] //       ACQ Imaging Frequency//63.6767339\n"
    "0018 1314        2 [1100    ] //            ACQ Flip Angle//90\n"
    "0018 1316        8 [1110    ] //                    ACQ SAR//0.0123456789\n"
    "0018 1318        8 [1120    ] //                  ACQ dB/dt//1-2\n"
    "0019 100a        2 [1200    ] //       Unimplemented//xx\n"
    "7fe0 0010        2 [1300    ] //       PXL Pixel Data//1\n"
    "0018 1020       12 [1400    ] //       ACQ Software Version//syngo MR B17\n"
    "0018 0082        4 [1500    ] //       ACQ Inversion Time//12345678.9\n"
    "0018 1030        4 [1550    ] //       ACQ Protocol Name///ep2d\n"
    "0018 0095        4 [1600    ] //       ACQ Pixel Bandwidth//1500")


def _write(path, text):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    return str(path)


# ---------------------------------------------------------------------------- readdicomheader
def test_strtok_as_matlab():
    assert strtok("  ACQ Repetition Time") == ("ACQ", " Repetition Time")
    assert strtok("   ") == ("", "") and strtok("") == ("", "")
    assert strtok("\tx\ny") == ("x", "\ny")


def test_literal_numbers_and_printed_values():
    assert literal_str2num("1500") == 1500.0 and literal_str2num(" 0018 ") == 18.0
    assert literal_str2num("00e1") == 0.0                   # (a valid MATLAB literal: 0e1)
    assert literal_str2num("7fe0") is None and literal_str2num("100a") is None
    assert literal_str2num("64 64") == [64.0, 64.0] and literal_str2num("1,2;3") == [1, 2, 3]
    assert literal_str2num("1-2") is None and literal_str2num("pi") is None
    assert literal_str2num("") is None and literal_str2num("-Inf") == -np.inf
    # readdicomheader.m:63-73: eval(sprintf('%i')) of a number with one decimal at most -- '%e'
    # (7 significant digits) for a non-integer --, else sprintf('%f') (6 decimals)
    assert printed_value(1500.0) == 1500.0 and printed_value(2.5) == 2.5
    assert printed_value(12345678.9) == 12345680.0 and printed_value(93012.5) == 93012.5
    assert printed_value(0.0123456789) == 0.012346 and printed_value(1e-7) == 0.0
    assert printed_value(63.6767339) == 63.676734 and printed_value(120533.6875) == 120533.6875
    assert printed_value(np.inf) == np.inf and np.isnan(printed_value(np.nan))
    assert str(printed_value(-0.0)) == "0.0"


def test_read_dicom_header(tmp_path):
    path = _write(tmp_path / "x-header.txt", HEADER)
    h = read_dicom_header(path)
    assert list(h.keys()) == ["META", "ID", "PAT", "ACQ"]
    assert dict(h.META.items()) == {"Group_Length": 196.0, "File_Meta_Information_Version": ""}
    assert h.ID.Image_Type == "ORIGINAL\\PRIMARY\\M\\ND"
    assert h.ID.Study_Date == 20050208.0 and h.ID.Study_Time == 93012.5
    assert h.PAT.Patient_s_Name == "Doe^J"                 # ("'" in a name: '_')
    assert list(h.ACQ.keys()) == ["Slice_Thickness", "Repetition_Time", "Echo_Time",
                                  "Imaging_Frequency", "Flip_Angle", "SAR", "dB_dt",
                                  "Software_Version", "Inversion_Time", "Protocol_Name",
                                  "Pixel_Bandwidth"]
    assert h.ACQ.Repetition_Time == 1500.0 and h.ACQ.Imaging_Frequency == 63.676734
    assert h.ACQ.SAR == 0.012346 and h.ACQ.Inversion_Time == 12345680.0
    assert h.ACQ.dB_dt == "1-2"                            # (MATLAB's str2num: -1)
    assert h.ACQ.Protocol_Name == "/ep2d"                  # (strfind finds '//' overlapping)
    assert h.ACQ.Pixel_Bandwidth == 1500.0                 # (MATLAB: 150, its last digit lost)
    assert h.ACQ.Software_Version == "syngo MR B17"


def test_read_dicom_header_as_matlab(tmp_path):
    """matlab=True: str2num evaluates ('1-2' is -1), every line loses its last character (the
    last line without a newline its last digit), and MATLAB's eval fails on a quote in a value
    or a name that is no field name."""
    h = read_dicom_header(_write(tmp_path / "x-header.txt", HEADER), matlab=True)
    assert h.ACQ.dB_dt == -1.0 and h.ACQ.Pixel_Bandwidth == 150.0
    assert h.ACQ.Repetition_Time == 1500.0
    crlf = _write(tmp_path / "crlf-header.txt",
                  "0018 1030  4 [1] // ACQ Protocol Name//ep2d\r\n0018 0080 4 [1] // ACQ TR//2\r\n")
    assert read_dicom_header(crlf).ACQ.Protocol_Name == "ep2d"
    # MATLAB keeps the '\r' of a text value, and its eval fails on it (a reference made before
    # 2026-11-30 failed so); a number reads ('2\r' is 2 to str2num)
    with pytest.raises(MatlabError, match="carriage return"):
        read_dicom_header(crlf, matlab=True)
    numbers = _write(tmp_path / "crlfn-header.txt", "0018 0080 4 [1] // ACQ TR//2\r\n")
    assert read_dicom_header(numbers, matlab=True).ACQ.TR == 2.0
    with pytest.raises(MatlabError, match="no line read"):
        read_dicom_header(_write(tmp_path / "none-header.txt", "no header here\n"), matlab=True)
    assert not read_dicom_header(_write(tmp_path / "none2-header.txt", "no header\n")).keys()
    quote = _write(tmp_path / "q-header.txt", "0010 0010 8 [800] // PAT Patient Name//O'Brien\n")
    assert read_dicom_header(quote).PAT.Patient_Name == "O'Brien"
    with pytest.raises(MatlabError, match="quote"):
        read_dicom_header(quote, matlab=True)
    pairs = _write(tmp_path / "p-header.txt", "0010 0010 8 [800] // PAT Patient Name//O''Brien\n")
    assert read_dicom_header(pairs, matlab=True).PAT.Patient_Name == "O'Brien"
    dash = _write(tmp_path / "d-header.txt",
                  "0018 1110 4 [1] // ACQ Distance Source-Detector//2.5\n"
                  "0018 1111 4 [1] // 3D Thing//1\n")
    h = read_dicom_header(dash)
    assert h.ACQ.Distance_Source_Detector == 2.5 and h.x3D.Thing == 1.0
    with pytest.raises(MatlabError, match="not a valid field name"):
        read_dicom_header(dash, matlab=True)
    assert read_dicom_header(tmp_path / "none.txt") is None
    assert dict(read_dicom_header(_write(tmp_path / "e.txt", "no header\n")).items()) == {}


def test_trailing_blank_in_a_name_gives_an_underscore(tmp_path):
    h = read_dicom_header(_write(tmp_path / "t.txt", "0018 0080 4 [1] // ACQ Repetition Time //7\n"))
    assert list(h.ACQ.keys()) == ["Repetition_Time_"]


# ---------------------------------------------------------------------------- viewGet
STANFORD = MatStruct(RepetitionTime=2000.0, EchoTime=30.0, FlipAngle=90.0,
                     MRAcquisitionType="2D", SliceThickness=3.0, Width=np.uint16(64),
                     AcquisitionTime="120533.687500", PercentPhaseFieldOfView=82.352941145833,
                     Manufacturer="GE")


def _nyu(tr, extra=""):
    return ("0018 0050 2 [900] //    ACQ Slice Thickness//3\n"
            f"0018 0080 4 [1014] //            ACQ Repetition Time//{tr}\n"
            "0018 0084 10 [1040] //       ACQ Imaging Frequency//63.6767339\n"
            "0018 1000 8 [1100] //       ACQ Device Serial Number//1234567\n" + extra)


@pytest.fixture
def sess(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    datas = [rng.normal(100, 5, (4, 5, 3, 6)).astype(np.float32) for _ in range(2)]
    v = make_session(str(tmp_path / "s"), datas, monkeypatch=monkeypatch)
    yield v, tmp_path / "s"
    mlr.reset()


def test_viewget_dicom_from_the_auxparam_and_the_originals(sess):
    v, root = sess
    assert view_get(v, "dicom", 1, 1) == [] and view_get(v, "tr", 1, 1) is None
    assert view_get(v, "dicomName", 1, 1) == [] and view_get(v, "3d", 1, 1) is None
    view_set(v, "auxParam", "dicomInfo", STANFORD, 1, 1)
    d = view_get(v, "dicom", 1, 1)
    assert len(d) == 1 and d[0].RepetitionTime == 2000.0
    assert view_get(v, "tr", 1, 1) == 2.0 and view_get(v, "3d", 1, 1) == "2D"
    average_tseries(v, default_params=True)               # (writes into tmp_path's session)
    g = view_get(v, "groupNum", "Averages")
    d = view_get(v, "dicom", 1, g)                         # its originals' dicomInfo
    assert len(d) == 2 and d[0].RepetitionTime == 2000.0 and d[1] is None
    assert view_get(v, "tr", 1, g) == 2.0


def test_viewget_dicom_from_header_dumps(sess):
    v, root = sess
    ts = root / "Raw" / "TSeries"
    _write(ts / "run01-header.txt", _nyu(1500))
    _write(ts / "run02-header.txt", _nyu(1600))
    assert view_get(v, "dicomName", 1, 1) == [str(ts / "run01-header.txt")]
    d = view_get(v, "dicom", 1, 1)
    assert d[0].ACQ.Repetition_Time == 1500.0
    assert view_get(v, "tr", 1, 1) == 1.5
    assert view_get(v, "3d", 1, 1) is None                 # (no MR Acquisition Type line here)
    average_tseries(v, default_params=True)
    g = view_get(v, "groupNum", "Averages")
    assert view_get(v, "dicomName", 1, g) == [str(ts / "run01-header.txt"),
                                               str(ts / "run02-header.txt")]
    # MATLAB quirk kept: the auxParam's fallback to the original scans answers first -- a cell
    # of their (empty) dicomInfo -- so the originals' header dumps are never read
    assert view_get(v, "dicom", 1, g) == [None, None] and view_get(v, "tr", 1, g) is None
    for s in (1, 2):                                       # header structs as auxParams
        view_set(v, "auxParam", "dicomInfo", view_get(v, "dicom", s, 1)[0], s, 1)
    msgs = []
    mlr.disp = msgs.append
    assert view_get(v, "tr", 1, g) == 1.5
    assert msgs == ["(viewGet) Data collected with different TR: 1.50 vs 1.60"]


def test_dicom_name_does_not_follow_a_scan_that_is_its_own_original(sess):
    v, root = sess
    sp = mlr.groups[0].scanParams[1].copy(deep=False)
    sp.originalFileName = cell_row(["run02.nii", "run01.nii"])
    sp.originalGroupName = cell_row(["Raw", "Raw"])
    mlr.groups[0].scanParams[1] = sp
    _write(root / "Raw" / "TSeries" / "run01-header.txt", _nyu(1500))
    assert view_get(v, "dicomName", 2, 1) == [str(root / "Raw" / "TSeries" / "run01-header.txt")]


@pytest.mark.parametrize("line, want", [
    ("0018 0023 2 [1200] //       ACQ MR Acquisition Type //3D\n", True),
    ("0018 0023 2 [1200] //       ACQ MR Acquisition Type //2D\n", False),
    ("0018 0023 2 [1200] //       ACQ MR Acquisition Type//3D\n", None)])
def test_viewget_3d_of_a_header_dump(sess, line, want):
    """viewGet '3d' asks a dump for ACQ.MR_Acquisition_Type_ (viewGet.m:854): readdicomheader
    makes that name of 'ACQ MR Acquisition Type //' -- the blank before '//' becomes '_' --, as
    the CTN dictionary of AFNI's dicom_hdr writes the element, so such a dump answers (strcmp:
    true for '3D', false for '2D'); a dump without the blank names it MR_Acquisition_Type and
    gives no answer."""
    v, root = sess
    _write(root / "Raw" / "TSeries" / "run01-header.txt", _nyu(1500, line))
    acq = view_get(v, "dicom", 1, 1)[0].ACQ
    assert ("MR_Acquisition_Type_" in acq) == (want is not None)
    assert view_get(v, "3d", 1, 1) is want


# ---------------------------------------------------------------------------- dicomInfo
def test_dicom_info_params_of_header_dumps(sess):
    """NYU's layout: dicomFileNum, the original files, a row per ACQ field of the first header,
    a value per header contingent on dicomFileNum ('' where a header lacks the field). An
    averaged scan reaches several headers through its original scans' dicomInfo auxParams (here
    header dumps read with readdicomheader)."""
    v, root = sess
    ts = root / "Raw" / "TSeries"
    _write(ts / "run01-header.txt", _nyu(1500, "0018 1314 2 [1] // ACQ Flip Angle//90\n"))
    _write(ts / "run02-header.txt", _nyu(1600))
    for s in (1, 2):
        view_set(v, "auxParam", "dicomInfo", read_dicom_header(ts / f"run0{s}-header.txt"), s, 1)
    average_tseries(v, default_params=True)
    g = view_get(v, "groupNum", "Averages")
    info = D.dicom_info_params(v, 1, g)
    assert info[0] == ["dicomFileNum", 1, "round=1", "incdec=[-1 1]", "minmax=[1 2]"]
    names = [r[0] for r in info]
    assert names == ["dicomFileNum", "original", "Slice_Thickness", "Repetition_Time",
                     "Imaging_Frequency", "Device_Serial_Number", "Flip_Angle"]
    opts = ["editable=0", "contingent=dicomFileNum", "type=string"]
    assert all(r[2:] == opts for r in info[1:])
    assert list(info[1][1].ravel()) == ["Raw: run01.nii", "Raw: run02.nii"]
    assert list(info[3][1].ravel()) == [1500.0, 1600.0]
    assert list(info[6][1].ravel()) == [90.0, ""]           # (MATLAB fails: no field)
    # shown: num2str's text (MATLAB's text field writes '%g': matlab=True)
    shown = D.dicom_info_display(info)
    assert list(shown[5][1].ravel()) == ["1234567", "1234567"]
    assert list(shown[4][1].ravel()) == ["63.6767", "63.6767"]       # (num2str = '%g' here)
    shown = D.dicom_info_display(info, matlab=True)
    assert list(shown[5][1].ravel()) == ["1.23457e+06", "1.23457e+06"]
    assert list(shown[4][1].ravel()) == ["63.6767", "63.6767"]
    assert shown[0] == info[0]
    # Raw scan 1: its own header, the original 'unknown' (its originalFileName is itself)
    info = D.dicom_info_params(v, 1, 1)
    assert info[0][4] == "minmax=[1 1]" and list(info[1][1].ravel()) == ["unknown"]


def test_dicom_info_params_of_a_dicominfo_struct(sess):
    v, _ = sess
    view_set(v, "auxParam", "dicomInfo", STANFORD, 1, 1)
    info = D.dicom_info_params(v, 1, 1)
    assert info == [["RepetitionTime", 2000.0, "editable=0"], ["EchoTime", 30.0, "editable=0"],
                    ["FlipAngle", 90.0, "editable=0"], ["MRAcquisitionType", "2D", "editable=0"],
                    ["SliceThickness", 3.0, "editable=0"], ["Width", np.uint16(64), "editable=0"],
                    ["PercentPhaseFieldOfView", 82.352941145833, "editable=0"],
                    ["AcquisitionTime", "120533.687500", "editable=0"]]
    shown = D.dicom_info_display(info)
    assert [r[1] for r in shown] == ["2000", "30", "90", "2D", "3", "64", "82.352941",
                                     "120533.687500"]        # mrParamsDialog's thisNum2str
    view_set(v, "auxParam", "dicomInfo", MatStruct(Manufacturer="GE"), 2, 1)
    assert D.dicom_info_params(v, 2, 1) == []               # (MATLAB shows no dialog)


def test_dicom_info_shows_the_dialog_and_the_command_reports(sess, headless_ui, monkeypatch):
    v, root = sess
    shown = []
    monkeypatch.setattr(headless_ui, "params_dialog",
                        lambda title, info, defaults=None, **k: shown.append((title, info, k)))
    assert D.dicom_info_command(v) == "(dicomInfo) No dicom info for scan: 1 in group: Raw"
    assert headless_ui.messages[-1] == "(dicomInfo) No dicom info for scan: 1 in group: Raw"
    assert shown == []
    _write(root / "Raw" / "TSeries" / "run01-header.txt", _nyu(1500))
    assert D.dicom_info_command(v) is None
    title, info, k = shown[-1]
    assert title == "Dicom parameters" and k.get("modal")
    assert info == D.dicom_info_display(D.dicom_info_params(v, 1, 1))
    assert D.dicom_info(1, 1, matlab=True)[3][0] == "Repetition_Time"    # (an open view)
    assert list(shown[-1][1][5][1].ravel()) == ["1.23457e+06"]
    view_set(v, "auxParam", "dicomInfo", MatStruct(Manufacturer="GE"), 2, 1)
    n = len(shown)
    assert D.dicom_info(2, 1, view=v) == [] and len(shown) == n            # no dialog


def test_dicom_info_of_a_scan_given_as_an_array(sess, headless_ui):
    """A scan number given as a one-element array (a script's viewGet answer): the message as for
    the number (int() of an array with ndim > 0 raises under numpy 2.5)."""
    v, root = sess
    assert D.dicom_info(np.array([[1.0]]), 1, view=v) is None
    assert headless_ui.messages[-1] == "(dicomInfo) No dicom info for scan: 1 in group: Raw"


def test_dicom_info_menu_entry():
    from mrpytools.plugins.registry import menu_entry
    e = menu_entry("dicomInfoMenuItem")
    assert e.run == "mrpytools.edit.dicominfo:dicom_info_command" and e.shortcut == "Ctrl+D"
    assert e.concurrent and e.done_text("x") == "x" and e.done_text(None) is None


@pytest.mark.session
def test_dicom_info_on_the_example_session(session_dir):
    """Read only: the Raw scans carry dicominfo's struct (Stanford's layout); the averages
    reach it through their originals; Retinotopy has none."""
    open_session(session_dir)
    try:
        v = new_view()
        info = D.dicom_info_params(v, 1, view_get(v, "groupNum", "Averages"))
        assert [r[0] for r in info][:3] == ["RepetitionTime", "EchoTime", "FlipAngle"]
        shown = dict((r[0], r[1]) for r in D.dicom_info_display(info))
        assert shown["RepetitionTime"] == "1500" and shown["EchoTime"] == "22.600000"
        assert view_get(v, "tr", 1, view_get(v, "groupNum", "Raw")) == 1.5
        assert D.dicom_info_params(v, 1, view_get(v, "groupNum", "Retinotopy")) is None
    finally:
        mlr.reset()


# ---------------------------------------------------------------------------- the dialog's rows
def test_contingent_text_fields_switch_with_their_control():
    info = [["dicomFileNum", 1, "round=1", "incdec=[-1 1]", "minmax=[1 3]"],
            ["original", ["Raw: a", "Raw: b", "unknown"], "editable=0",
             "contingent=dicomFileNum", "type=string"],
            ["TR", cell_row([1500.0, 2000.0, 120533.6875]), "editable=0",
             "contingent=dicomFileNum", "type=string"],
            ["name", ["x", "y"], "group=dicomFileNum", "type=string"]]
    ps = P.parse_params_info(info)
    assert ps[2].value_lists == ["1500", "2000", "120533.6875"] and ps[2].default == "1500"
    assert ps[3].value_lists is None and ps[3].grouped    # (a group= field is left as it was)
    vals = P.defaults_of(ps)
    assert vals["original"] == "Raw: a" and vals["TR"] == "1500"
    states = P.start_contingent_values(ps, vals)
    vals["dicomFileNum"] = 3.0
    assert P.switch_contingent_values(states, "dicomFileNum", vals) == {
        "original": "unknown", "TR": "120533.6875"}
    vals["TR"] = "edited"                                  # an edit is kept for its value
    vals["dicomFileNum"] = 1.0
    assert P.switch_contingent_values(states, "dicomFileNum", vals)["TR"] == "1500"
    vals["dicomFileNum"] = 3.0
    assert P.switch_contingent_values(states, "dicomFileNum", vals)["TR"] == "edited"
    vals["dicomFileNum"] = 7.0                             # no entry: nothing switches
    assert P.switch_contingent_values(states, "dicomFileNum", vals) == {}
    assert P.switch_contingent_values(states, "other", vals) == {}
    # a dialog started on another value shows that one; mrParamsGet answers what is shown
    vals = P.defaults_of(ps)
    vals["dicomFileNum"] = 2
    P.start_contingent_values(ps, vals)
    assert vals["TR"] == "2000"
    assert P.mr_params_get(info, vals).TR == "2000"
