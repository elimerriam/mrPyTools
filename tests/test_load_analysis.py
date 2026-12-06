"""loadAnalysis (edit/filesave.py ``load_analysis``; File > Analysis > Load) on a small synthetic
session in tmp_path: names taken in the group's folder, the <name>/<name>.mat fallback, lists of
files with lists of names, MATLAB's warning for a file that is not there (the next file still
loads), the file dialog through the recording interface (several files; Cancel), the analysis
named after the file's first variable, viewSet newAnalysis (analysisNames, currentAnalysis), the
'Loading analysis' message (mrMsgBox: printed, or a window with the 'verbose' preference 'Yes'),
the deviations -- an absolute path is the file itself, a file holding no analysis is a warning,
too few names are refused -- and that nothing is written (a session open read-only loads
analyses too). The window's menu item runs this through MainWindow._do (gui/mainwindow.py
``_load_analysis``); a GUI test of it belongs with the GUI tests (tests/test_gui.py, run on a
desktop machine)."""

import os

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools.core import prefs
from mrpytools.core.mlr import mlr
from mrpytools.core.validate import isanalysis, isoverlay
from mrpytools.core.view import view_get
from mrpytools.edit import filesave as FS
from mrpytools.io import matfile
from mrpytools.io.matfile import MatStruct, MatStructArray
from mrpytools.mlab import cell_row

#: the warnings these tests provoke are recorded by the interface (headless_ui.warnings) and
#: checked there; the Python warnings it also emits without a GUI are only noise here
pytestmark = pytest.mark.filterwarnings(
    r"ignore:(Analysis .* not found|\(loadAnalysis\)|\(viewSet.newAnalysis\)):UserWarning")

DIMS = (4, 5, 3)
FRAMES = 6


@pytest.fixture
def sess(tmp_path, headless_ui):
    """A two-scan session in tmp_path/s (group Raw), its view, and the group's folder (viewGet
    dataDir). mrInit's messages are cleared from the recording interface."""
    rng = np.random.default_rng(0)
    datas = [rng.normal(100, 5, DIMS + (FRAMES,)).astype(np.float32) for _ in range(2)]
    v = make_session(str(tmp_path / "s"), datas)
    headless_ui.calls.clear()
    yield v, view_get(v, "dataDir")
    mlr.reset()


def _analysis(name, group="Raw", atype="corAnal", overlays=("co", "amp")):
    """A small analysis of ``group`` (two scans): each overlay a cell of one array per scan."""
    ovs = MatStructArray([isoverlay(MatStruct(
        groupName=group, name=o, params=MatStruct(), range=np.array([[0.0, 1.0]]),
        data=cell_row([np.full(DIMS, k + 1.0), np.full(DIMS, k + 2.0)])))[1]
        for k, o in enumerate(overlays)])
    return isanalysis(MatStruct(name=name, groupName=group, type=atype, overlays=ovs,
                                curOverlay=1.0, params=MatStruct()))[1]


def _save(path, variables) -> str:
    """Write ``variables`` ({name: value}, in this order) to the MAT file ``path`` (its folder
    made); returns the path as a text."""
    path = os.fspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    matfile.savemat(path, variables)
    return path


def _loading(path) -> str:
    """mrMsgBox's text before each file (loadAnalysis.m:91)."""
    return f"Loading analysis: {path}. Please wait"


def _loading_messages(ui) -> list:
    return [m for m in ui.messages if m.startswith("Loading analysis: ")]


def _tree(root) -> dict:
    """Every file and folder under ``root``: {relative path: (size, mtime_ns)} (as
    tests/test_read_only.py's)."""
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            p = os.path.join(dirpath, name)
            st = os.lstat(p)
            out[os.path.relpath(p, root)] = (st.st_size, st.st_mtime_ns)
    st = os.lstat(root)
    out["."] = (st.st_size, st.st_mtime_ns)
    return out


# ------------------------------------------------------------------------- names and files
def test_a_name_is_taken_in_the_groups_folder(sess, headless_ui):
    """loadAnalysis(view,'first'): ``[stripext(fullfile(dataDir,'first')),'.mat']``, with or
    without '.mat'; the analysis installed with viewSet newAnalysis -- the current one, with its
    overlays --, the view returned, 'Loading analysis: <file>. Please wait' printed first
    (mrMsgBox with the 'verbose' preference 'No'). Loaded again, it replaces the analysis of
    the same name and is made current."""
    v, group_dir = sess
    first = _save(os.path.join(group_dir, "first.mat"), {"first": _analysis("first")})
    assert FS.load_analysis(v, "first") is v
    assert view_get(v, "analysisNames") == ["first"] and view_get(v, "currentAnalysis") == 1
    assert view_get(v, "analysisType") == "corAnal"
    assert view_get(v, "overlayNames") == ["co", "amp"]
    assert headless_ui.messages[0] == _loading(first)
    assert headless_ui.warnings == []
    second = _save(os.path.join(group_dir, "second.mat"), {"second": _analysis("second")})
    FS.load_analysis(v, "second.mat")
    assert view_get(v, "analysisNames") == ["first", "second"]
    assert view_get(v, "currentAnalysis") == 2
    FS.load_analysis(v, "first.mat")
    assert view_get(v, "analysisNames") == ["first", "second"]
    assert view_get(v, "currentAnalysis") == 1
    assert _loading_messages(headless_ui) == [_loading(first), _loading(second), _loading(first)]


def test_a_missing_file_is_looked_for_as_name_slash_name(sess, headless_ui):
    """loadAnalysis.m:83-89: 'erAnal' finds <group>/erAnal/erAnal.mat -- where an analysis is
    saved, <group>/<type>/<name>.mat -- when <group>/erAnal.mat is not there; the message names
    the file loaded. 'erAnal/erAnal' names that file directly; a file of the name itself comes
    first."""
    v, group_dir = sess
    path = _save(os.path.join(group_dir, "erAnal", "erAnal.mat"),
                 {"erAnal": _analysis("erAnal", atype="erAnal")})
    FS.load_analysis(v, "erAnal")
    assert view_get(v, "analysisNames") == ["erAnal"]
    assert view_get(v, "analysisType") == "erAnal"
    assert headless_ui.messages[0] == _loading(path) and headless_ui.warnings == []
    FS.load_analysis(v, os.path.join("erAnal", "erAnal"))
    assert view_get(v, "analysisNames") == ["erAnal"]
    top = _save(os.path.join(group_dir, "erAnal.mat"), {"topLevel": _analysis("topLevel")})
    FS.load_analysis(v, "erAnal")
    assert view_get(v, "analysisNames") == ["erAnal", "topLevel"]
    assert _loading_messages(headless_ui) == [_loading(path), _loading(path), _loading(top)]


def test_lists_of_files_and_names(sess, headless_ui):
    """A cell array of names loads each file in turn (the last one current); ``name`` gives each
    its name (name{p} for pathStr{p}); a text name names the one file; names beyond the files
    are ignored."""
    v, group_dir = sess
    for n in ("a", "b"):
        _save(os.path.join(group_dir, f"{n}.mat"), {n: _analysis(n)})
    FS.load_analysis(v, ["a", "b.mat"], name=["A1", "B1"])
    assert view_get(v, "analysisNames") == ["A1", "B1"]
    assert view_get(v, "currentAnalysis") == 2
    FS.load_analysis(v, "a", name="renamed")
    assert view_get(v, "analysisNames") == ["A1", "B1", "renamed"]
    assert view_get(v, "currentAnalysis") == 3
    FS.load_analysis(v, ("b",), name=["B2", "unused"])
    assert view_get(v, "analysisNames") == ["A1", "B1", "renamed", "B2"]
    FS.load_analysis(v, np.array(["a", "b"], dtype=object))       # (a cell array read from a file)
    assert view_get(v, "analysisNames") == ["A1", "B1", "renamed", "B2", "a", "b"]
    assert _loading_messages(headless_ui) == [
        _loading(os.path.join(group_dir, f)) for f in ("a.mat", "b.mat", "a.mat", "b.mat",
                                                        "a.mat", "b.mat")]
    assert headless_ui.warnings == []


def test_too_few_names_are_refused_before_anything_loads(sess, headless_ui):
    """DEVIATION: MATLAB's ``name{p}`` fails at the first file without a name, after loading
    the files before it -- also for a text name given with two files (``name = {name}``); here
    ValueError before anything is loaded or printed."""
    v, group_dir = sess
    for n in ("a", "b"):
        _save(os.path.join(group_dir, f"{n}.mat"), {n: _analysis(n)})
    for name in ("A", ["A"]):
        with pytest.raises(ValueError, match="2 analyses to load but 1 name given"):
            FS.load_analysis(v, ["a", "b"], name=name)
    assert view_get(v, "numberofAnalyses") == 0 and headless_ui.messages == []


def test_a_file_not_found_is_a_warning_and_the_next_one_loads(sess, headless_ui):
    """mrWarnDlg(['Analysis ',pathStr{p},' not found.']) naming the file as built (not the
    <name>/<name>.mat tried after it); no exception; the next file loads, with its own name
    from the list (name{p})."""
    v, group_dir = sess
    b = _save(os.path.join(group_dir, "b.mat"), {"b": _analysis("b")})
    assert FS.load_analysis(v, ["missing", "b"], name=["M", "B"]) is v
    assert headless_ui.warnings == [
        f"Analysis {os.path.join(group_dir, 'missing.mat')} not found."]
    assert view_get(v, "analysisNames") == ["B"] and view_get(v, "currentAnalysis") == 1
    assert _loading_messages(headless_ui) == [_loading(b)]


def test_the_analysis_is_the_first_variable_named_after_it(sess):
    """``analysis = s.(varNames{1}); analysis.name = varNames{1}``: the variable's name -- not
    the struct's name field, nor the file's name --, a later variable ignored; ``name`` wins."""
    v, group_dir = sess
    _save(os.path.join(group_dir, "file.mat"),
          {"zVariable": _analysis("structName", atype="erAnal"),
           "aOther": _analysis("other", atype="glmAnal")})
    FS.load_analysis(v, "file")
    assert view_get(v, "analysisNames") == ["zVariable"]
    assert view_get(v, "analysisType") == "erAnal"
    FS.load_analysis(v, "file", name="given")
    assert view_get(v, "analysisNames") == ["zVariable", "given"]


def test_an_analysis_of_another_group_is_installed_with_viewsets_warning(sess, headless_ui):
    """viewSet newAnalysis, as MATLAB's: an analysis whose groupName is not the current
    group's is its warning '(viewSet:newAnalysis) Analysis is incompatible with group: Raw',
    and installed all the same."""
    v, group_dir = sess
    _save(os.path.join(group_dir, "other.mat"), {"other": _analysis("other", group="Averages")})
    FS.load_analysis(v, "other")
    assert headless_ui.warnings == [
        "(viewSet:newAnalysis) Analysis is incompatible with group: Raw"]
    assert view_get(v, "analysisNames") == ["other"]


# ------------------------------------------------------------------------- the file dialog
def test_without_a_path_the_file_dialog_asks(sess, headless_ui, monkeypatch, tmp_path):
    """mlrGetPathStrDialog(startPathStr,'Choose one or more analyses','*.mat','on'): mlr.ui's
    file dialog, several files at once, in the group's folder; Cancel (the recording
    interface's answer) loads nothing and prints nothing; '' and [] are no path either
    (ieNotDefined); ``start_path`` is where it opens -- the session's folder (MATLAB's pwd in
    mrLoadRet) when that is no folder. The files chosen load as they are (a chosen file not
    named '.mat' too), in their order, named by ``name`` when it is given; a single path
    answered as a text loads too."""
    v, group_dir = sess
    assert FS.load_analysis(v) is v
    call = headless_ui.calls_to("get_file")[-1]
    assert call.args == ("Choose one or more analyses",)
    assert call.kwargs["start_path"] == group_dir and call.kwargs["filterspec"] == "*.mat"
    assert call.kwargs["multi_select"] is True
    assert view_get(v, "analysisNames") is None and headless_ui.messages == []
    for empty in ("", []):
        FS.load_analysis(v, empty)
    assert len(headless_ui.calls_to("get_file")) == 3
    other = tmp_path / "other"
    a = _save(other / "a.mat", {"a": _analysis("a")})
    odd = _save(other / "odd.name", {"odd": _analysis("odd")})
    FS.load_analysis(v, start_path=str(other))
    assert headless_ui.calls_to("get_file")[-1].kwargs["start_path"] == str(other)
    FS.load_analysis(v, start_path=str(tmp_path / "nonexistent"))
    assert headless_ui.calls_to("get_file")[-1].kwargs["start_path"] == mlr.home_dir
    assert view_get(v, "analysisNames") is None and headless_ui.warnings == []
    monkeypatch.setattr(headless_ui, "get_file", lambda *args, **kw: headless_ui._record(
        "get_file", *args, **kw) or [odd, a])
    FS.load_analysis(v)
    assert view_get(v, "analysisNames") == ["odd", "a"]
    assert view_get(v, "currentAnalysis") == 2
    FS.load_analysis(v, name=["first", "second"])
    assert view_get(v, "analysisNames") == ["odd", "a", "first", "second"]
    assert _loading_messages(headless_ui) == [_loading(odd), _loading(a)] * 2
    monkeypatch.setattr(headless_ui, "get_file", lambda *args, **kw: a)
    FS.load_analysis(v, name="fromText")
    assert view_get(v, "analysisNames")[-1] == "fromText"
    assert headless_ui.warnings == []


# ------------------------------------------------------------------------- deviations
def test_an_absolute_path_is_the_file_itself(sess, headless_ui, monkeypatch, tmp_path):
    """DEVIATION: MATLAB's fullfile pastes an absolute path under startPathStr (<group
    folder>/<the path>.mat, where no file is found); here it is the file itself -- a text or an
    os.PathLike, with or without '.mat' --, as is a path starting with '~' (the home folder).
    MATLAB's own way to a file elsewhere, its folder as startPathStr, works as in MATLAB; a
    relative name holding '/./' or a doubled separator is joined as fullfile joins it."""
    v, group_dir = sess
    elsewhere = tmp_path / "elsewhere"
    path = _save(elsewhere / "x.mat", {"x": _analysis("x")})
    FS.load_analysis(v, path)
    FS.load_analysis(v, elsewhere / "x")
    FS.load_analysis(v, "x", str(elsewhere), "fromStart")
    assert view_get(v, "analysisNames") == ["x", "fromStart"]
    assert _loading_messages(headless_ui) == [_loading(path)] * 3
    monkeypatch.setenv("HOME", str(elsewhere))
    FS.load_analysis(v, os.path.join("~", "x"), name="fromHome")
    assert view_get(v, "analysisNames") == ["x", "fromStart", "fromHome"]
    assert headless_ui.warnings == []
    FS.load_analysis(v, os.path.join(".", "missing"), str(elsewhere) + os.sep)
    FS.load_analysis(v, "sub" + os.sep + os.sep + "missing", str(elsewhere))
    assert headless_ui.warnings == [
        f"Analysis {os.path.join(str(elsewhere), 'missing.mat')} not found.",
        f"Analysis {os.path.join(str(elsewhere), 'sub', 'missing.mat')} not found."]


def test_a_file_holding_no_analysis_is_a_warning_and_the_next_one_loads(sess, headless_ui):
    """DEVIATION (MATLAB stops with an error, the files before it loaded): a file that is no MAT
    file, one holding no variable, one whose first variable is not a struct, one whose first
    variable is a struct without a groupName (isanalysis' required field: MATLAB warns 'Invalid
    analysis', then fails on analysis.groupName) -- each a warning naming the file, after its
    'Loading analysis' line, nothing installed from it, and the next file loads; no error is
    reported."""
    v, group_dir = sess
    junk = os.path.join(group_dir, "junk.mat")
    with open(junk, "w") as f:
        f.write("not a MAT file\n")
    empty = _save(os.path.join(group_dir, "empty.mat"), {})
    number = _save(os.path.join(group_dir, "number.mat"), {"x": np.ones((2, 2))})
    nogroup = _save(os.path.join(group_dir, "nogroup.mat"),
                    {"s": MatStruct(name="s", type="corAnal", params=MatStruct())})
    good = _save(os.path.join(group_dir, "good.mat"), {"good": _analysis("good")})
    FS.load_analysis(v, ["junk", "empty", "number", "nogroup", "good"])
    assert view_get(v, "analysisNames") == ["good"]
    w = headless_ui.warnings
    assert len(w) == 4, w
    assert w[0].startswith(f"(loadAnalysis) Could not read {junk}: ")
    assert w[0].endswith(". No analysis loaded from it")
    assert w[1] == f"(loadAnalysis) {empty} holds no variables: no analysis loaded from it"
    assert w[2] == (f"(loadAnalysis) The first variable of {number}, x, is not an analysis (a "
                    "struct with a groupName field): no analysis loaded from it")
    assert w[3] == (f"(loadAnalysis) The first variable of {nogroup}, s, is not an analysis (a "
                    "struct with a groupName field): no analysis loaded from it")
    assert _loading_messages(headless_ui) == [_loading(p) for p in (junk, empty, number, nogroup,
                                                                     good)]
    assert not headless_ui.errors


# ------------------------------------------------------------------------- the message box
def test_with_verbose_the_message_is_a_window_while_the_file_loads(sess, headless_ui):
    """mrMsgBox with the 'verbose' preference 'Yes': MATLAB's msgbox shows 'Loading analysis:
    ...' until mrCloseDlg closes it after viewSet newAnalysis -- here a progress window holding
    the text, opened before the file is read and closed after the analysis is installed (also
    when the file holds no analysis), nothing printed. The busy cursor is on while the files
    load (once, around them all)."""
    v, group_dir = sess
    prefs.set_pref("verbose", "Yes")
    a = _save(os.path.join(group_dir, "a.mat"), {"a": _analysis("a")})
    FS.load_analysis(v, "a")
    calls = headless_ui.calls
    names = [c.name for c in calls]
    assert names[0] == "wait_cursor"
    assert [c.args for c in headless_ui.calls_to("progress")] == [(_loading(a),)]
    i, j = names.index("progress"), names.index("progress_close")
    assert any(c.name == "gui_set" and c.args[0] == "analysisPopup" for c in calls[i:j])
    assert calls[j].args == (_loading(a),)
    assert _loading_messages(headless_ui) == [] and view_get(v, "analysisNames") == ["a"]
    headless_ui.calls.clear()
    junk = os.path.join(group_dir, "junk.mat")
    with open(junk, "w") as f:
        f.write("not a MAT file\n")
    FS.load_analysis(v, ["junk", "missing"])
    assert [c.name for c in headless_ui.calls] == ["wait_cursor", "progress", "progress_update",
                                                    "warn", "progress_close", "warn"]
    assert headless_ui.warnings[1] == \
        f"Analysis {os.path.join(group_dir, 'missing.mat')} not found."


# ------------------------------------------------------------------------- nothing is written
def test_a_session_open_read_only_loads_and_nothing_is_written(sess, headless_ui, monkeypatch):
    """Loading writes nothing -- no file, no folder (MATLAB's viewGet dataDir would make the
    group's folder; a start folder that is not there is not made either) --, so with the
    session open read-only (the GUI's --read-only: mlr.read_only) analyses load as before: by
    name, through the <name>/<name>.mat fallback, from the dialog; the session's folder is
    unchanged."""
    v, group_dir = sess
    _save(os.path.join(group_dir, "corAnal", "corAnal.mat"), {"corAnal": _analysis("corAnal")})
    b = _save(os.path.join(group_dir, "b.mat"), {"b": _analysis("b")})
    root = mlr.home_dir
    mlr.read_only = True
    before = _tree(root)
    FS.load_analysis(v, "corAnal")
    monkeypatch.setattr(headless_ui, "get_file", lambda *args, **kw: [b])
    FS.load_analysis(v)
    FS.load_analysis(v, "x", os.path.join(root, "notThere"))
    assert view_get(v, "analysisNames") == ["corAnal", "b"]
    assert headless_ui.warnings == [
        f"Analysis {os.path.join(root, 'notThere', 'x.mat')} not found."]
    assert _tree(root) == before and not os.path.exists(os.path.join(root, "notThere"))
