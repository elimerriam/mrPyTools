"""Tests for core/selectinlist.py: MATLAB's selectInList (mrLoadRet/GUI/selectInList.m) ported
line by line -- the lists of each kind, the titles, the preselection rules, 'All', and how
buttondlg's answers come back (OK, OK with nothing chosen, Cancel, the window's close button) --,
checked against a literal transcription of selectInList.m and buttondlg on random cases, and
the callers that use it (GLM_v2's dialogs and interrogators, Apply MotionComp Transforms, ROI >
Transform, ROI > Remove > Many, File > ROI > Save Many)."""

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools.core import paramsinfo as P
from mrpytools.core import selectinlist as S
from mrpytools.core.mlr import mlr
from mrpytools.core.validate import isanalysis, isoverlay
from mrpytools.core.view import view_get, view_set
from mrpytools.io.anat import load_anat
from mrpytools.io.matfile import MatStruct, MatStructArray
from mrpytools.mlab import cell_row
from mrpytools.roi import ops

DIMS = (4, 5, 3)


@pytest.fixture
def sv(tmp_path, headless_ui):
    """Three scans (scan1-3, run01-03.nii) in Raw, an empty group 'Other', two bases, an
    analysis with overlays co, amp, ph and three ROIs; scan 2, the second ROI and ph current."""
    root = tmp_path / "s"
    rng = np.random.default_rng(1)
    v = make_session(str(root), [rng.random(DIMS + (2,)).astype(np.float32) for _ in range(3)],
                     junk=0)
    view_set(v, "newGroup", "Other")
    ts = str(root / "Raw" / "TSeries")
    load_anat(v, "run01.nii", ts)
    load_anat(v, "run02.nii", ts)
    ovs = MatStructArray([isoverlay(MatStruct(
        groupName="Raw", name=n, params=MatStruct(), range=np.array([[0.0, 1.0]]),
        clip=np.array([[0.0, 1.0]]), data=cell_row([rng.random(DIMS) for _ in range(3)])))[1]
        for n in ("co", "amp", "ph")])
    view_set(v, "newAnalysis", isanalysis(MatStruct(
        name="test", groupName="Raw", type="dummy", overlays=ovs, curOverlay=3.0,
        params=MatStruct(), d=cell_row([None, None, None])))[1])
    for name in ("left", "right", "both"):
        ops.new_roi(v, name=name, xform=np.eye(4), voxel_size=[1, 1, 1],
                    coords=np.array([[1.0], [1.0], [1.0], [1.0]]))
    view_set(v, "curROI", 2)
    view_set(v, "curGroup", 1)
    view_set(v, "curScan", 2)
    yield v
    mlr.reset()


class Answers:
    """``mlr.ui.select_from_list`` answering in turn from ``answers``: a list of 1-based
    numbers, None (Cancel: noted 'cancel' unless ``note`` says otherwise), or ('none', how) --
    None with the dialog's end noted as ``how`` ('ok', 'cancel', 'window') or not at all (None).
    Records each list as (title, items, preselected, default)."""

    def __init__(self, monkeypatch, *answers):
        self.answers = list(answers)
        self.seen = []
        monkeypatch.setattr(mlr.ui, "select_from_list", self)

    def __call__(self, title, items, preselected=None, *, default=None):
        self.seen.append((title, list(items), list(preselected or []), default))
        a = self.answers.pop(0)
        if isinstance(a, tuple):
            if a[1] is not None:
                P.note_dialog_end(a[1])
            return None
        if a is None:
            P.note_dialog_end(P.DIALOG_CANCEL)
            return None
        P.note_dialog_end(P.DIALOG_OK)
        return list(a)


# ---------------------------------------------------------------------------------------------
# the lists
# ---------------------------------------------------------------------------------------------
def test_scans_list_title_preselection_and_all(sv, monkeypatch):
    """'scans': sprintf('%i:%s (%s)', i, description, tSeriesFile) for each scan, 'All' last,
    the current scan ticked, title 'Choose Scans' -- also for a title given as '' or [] (empty:
    ieNotDefined takes it as not given; computeImageSNR and computeTemporalSNR pass []); the
    numbers chosen come back ascending and once each, 'All' gives every scan."""
    v = sv
    ask = Answers(monkeypatch, [1, 3], [3, 1, 3], [4], [2, 4], [2], [1], [1])
    assert S.select_in_list(v, "scans") == [1, 3]
    title, items, pre, default = ask.seen[-1]
    assert title == "Choose Scans" and default is None
    assert items == ["1:scan1 (run01.nii)", "2:scan2 (run02.nii)", "3:scan3 (run03.nii)", "All"]
    assert pre == [2]
    assert S.select_in_list(v, "Scans") == [1, 3]                  # any case
    assert S.select_in_list(v, "scan", "") == [1, 2, 3]            # 'All'; '' is no title
    assert ask.seen[-1][0] == "Choose Scans"
    assert S.select_in_list(v, "scans", "Select scans to analyse", None, 1) == [1, 2, 3]
    assert ask.seen[-1][0] == "Select scans to analyse"
    assert S.select_in_list(v, "scans", group_num=1) == [2]       # the group given
    assert ask.seen[-1][1][:3] == items[:3]
    assert S.select_in_list(v, "scans", [], [1, 2, 3]) == [1]      # selectInList(v,'scans',[],..)
    assert ask.seen[-1][:3] == ("Choose Scans", items, [1, 2, 3])  # (not the title '[]')
    assert S.select_in_list(v, "overlays", np.zeros((0, 0))) == [1]
    assert ask.seen[-1][0] == "Choose Overlays"


def test_the_other_kinds(sv, monkeypatch):
    """overlays, analyses, bases, ROIs, groups: their names, the current one(s) ticked, the
    default titles of MATLAB's types ('Analysis' for analyses); one entry has no 'All'."""
    v = sv
    view_set(v, "curROI", [1, 3])                                  # two ROIs selected
    ask = Answers(monkeypatch, [1], [1], [2], [3], [1], [1])
    assert S.select_in_list(v, "overlays") == [1]
    assert ask.seen[-1][:3] == ("Choose Overlays", ["co", "amp", "ph", "All"], [3])
    assert S.select_in_list(v, "analysis") == [1]
    assert ask.seen[-1][:3] == ("Choose Analysis", ["test"], [1])  # one: no 'All'
    assert S.select_in_list(v, "BASES") == [2]
    assert ask.seen[-1][0] == "Choose Bases" and ask.seen[-1][1][-1] == "All"
    assert len(ask.seen[-1][1]) == 3 and ask.seen[-1][2] == [int(view_get(v, "currentBase"))]
    assert S.select_in_list(v, "roi") == [3]
    assert ask.seen[-1][:3] == ("Choose ROIs", ["left", "right", "both", "All"], [1, 3])
    assert S.select_in_list(v, "groups") == [1]
    assert ask.seen[-1][:3] == ("Choose Groups", ["Raw", "Other", "All"], [1])
    assert S.select_in_list(v, "group", "Pick a group", [2]) == [1]
    assert ask.seen[-1][:3] == ("Pick a group", ["Raw", "Other", "All"], [2])


def test_preselection_rules(sv, monkeypatch):
    """preselected given -- even empty -- replaces the current one; nothing is ticked when one
    of the numbers is 0 (``if ~nnz(~preselected)``); numbers beyond the list are not ticked, as
    in MATLAB (buttondlg reads only as many defaults as there are entries); numbers that are not
    positive integers (2.5, NaN) are not ticked, where MATLAB fails; 'All' can be ticked."""
    v = sv
    cases = [([], []), ([1, 0], []), ([3, 1], [3, 1]), ([5, 2], [2]), ([4], [4]),
             (np.array([[1.0, 2.0]]), [1, 2]), (2.5, []), (np.nan, []), (2, [2])]
    ask = Answers(monkeypatch, *([[1]] * len(cases)))
    for given, ticked in cases:
        S.select_in_list(v, "scans", None, given)
        assert ask.seen[-1][2] == ticked, given


def test_how_the_dialog_ended(sv, monkeypatch):
    """buttondlg's answers: OK with nothing chosen is [] (1 x 0), Cancel None (0 x 0), the
    window's close button ``closed`` (0 x 1; None unless given). A dialog end noted before the
    list opened does not count."""
    v = sv
    gone = object()
    ask = Answers(monkeypatch, ("none", "ok"), ("none", "cancel"), ("none", "window"),
                  ("none", "window"), [], ("none", None), ("none", None))
    assert S.select_in_list(v, "rois") == []
    assert S.select_in_list(v, "rois") is None
    assert S.select_in_list(v, "rois") is None
    assert S.select_in_list(v, "rois", closed=gone) is gone
    assert S.select_in_list(v, "rois") == []                       # an empty answer: OK, none
    assert S.select_in_list(v, "rois", closed=gone) is None        # nothing noted: Cancel
    P.note_dialog_end(P.DIALOG_CLOSED)                             # (an earlier dialog's end)
    assert S.select_in_list(v, "rois", closed=gone) is None
    assert len(ask.seen) == 7


def test_without_a_gui(sv, headless_ui):
    """No GUI: the dialog answers ``default`` -- None, nothing (cancelled); PRESELECTED, the
    entries ticked ('All' among them gives every number)."""
    v = sv
    assert S.select_in_list(v, "scans") is None
    call = headless_ui.calls_to("select_from_list")[-1]
    assert call.args[1][-1] == "All" and call.args[2] == [2] and call.kwargs["default"] is None
    assert S.select_in_list(v, "scans", None, [1, 3], default=S.PRESELECTED) == [1, 3]
    assert headless_ui.calls_to("select_from_list")[-1].kwargs["default"] == [1, 3]
    assert S.select_in_list(v, "scans", None, [4], default=S.PRESELECTED) == [1, 2, 3]
    assert S.select_in_list(v, "scans", None, [1, 0], default=S.PRESELECTED) == []


def test_nothing_to_choose_and_unknown_types(sv, headless_ui, monkeypatch):
    """Nothing to choose from: MATLAB's warning and None, no dialog -- also for a group without
    scans, where MATLAB fails (``names`` is never defined); an unknown type: its warning."""
    v = sv
    n = len(headless_ui.calls_to("select_from_list"))
    assert S.select_in_list(v, "scans", None, None, 2) is None      # group 'Other': no scans
    assert headless_ui.warnings[-1] == "(selectInList) No Scans found!"
    assert S.select_in_list(v, "frames") is None
    assert headless_ui.warnings[-1] == "(selectInList) Unknown type 'frames'"
    view_set(v, "deleteROI", [1, 2, 3])
    assert S.select_in_list(v, "rois", "Select ROIs to remove") is None
    assert headless_ui.warnings[-1] == "(selectInList) No ROIs found!"
    view_set(v, "deleteAnalysis", 1)
    assert S.select_in_list(v, "overlays") is None
    assert headless_ui.warnings[-1] == "(selectInList) No Overlays found!"
    assert len(headless_ui.calls_to("select_from_list")) == n


def test_select_scans_is_select_in_list_as_a_list(sv, monkeypatch, headless_ui):
    """select_scans -- selectInList(view,'scans') for the callers that only test isempty (the
    Plots menu's Select Scan items, importOverlay, Copy scan(s)..., deleteScans) -- is
    select_in_list's list with [] for every empty answer, in the core layer (it was a copy in
    plot/plots.py, which edit/ imported upwards); plot/plots.py re-exports it."""
    from mrpytools.plot import plots
    v = sv
    assert plots.select_scans is S.select_scans
    ask = Answers(monkeypatch, [2], [1, 4], None, ("none", "window"), ("none", "ok"), [1])
    assert S.select_scans(v) == [2]
    assert ask.seen[-1] == ("Choose Scans", ["1:scan1 (run01.nii)", "2:scan2 (run02.nii)",
                                             "3:scan3 (run03.nii)", "All"], [2], None)
    assert S.select_scans(v, None, "Select Scans to copy") == [1, 2, 3]          # 'All'
    assert ask.seen[-1][0] == "Select Scans to copy"
    assert S.select_scans(v) == [] and S.select_scans(v) == [] and S.select_scans(v) == []
    assert S.select_scans(v, 1) == [1]
    n = len(ask.seen)
    assert S.select_scans(v, 2) == []                                # group 'Other': no scans
    assert headless_ui.warnings[-1] == "(selectInList) No Scans found!" and len(ask.seen) == n


def test_scan_entries_are_matlabs_sprintf():
    """sprintf('%i:%s (%s)', i, description, file): an empty text fills its %s with nothing
    (his MATLAB, 2026-12-05: sprintf('[%s|%s]', '', 'x') is '[|x]'); an empty number has no
    value -- sprintf takes the values of its arguments in turn, so with a description [] the
    file name fills the first %s and the text stops before the %s left without a value."""
    assert S.scan_entry(1, "cw", "run01.nii") == "1:cw (run01.nii)"
    assert S.scan_entry(2.0, "", "run02.nii") == "2: (run02.nii)"
    assert S.scan_entry(3, None, "x.nii") == "3:x.nii ("
    assert S.scan_entry(4, np.zeros((0, 0)), "y.nii") == "4:y.nii ("
    assert S.scan_entry(5, "", "") == "5: ()"
    assert S.scan_entry(6, "a b: c", "z.nii") == "6:a b: c (z.nii)"
    assert S.scan_entry(7, None, None) == "7:"
    assert S.scan_entry(8, "", None) == "8: ("
    assert S.scan_entry(9, np.zeros((1, 0)), "") == "9: ("
    assert S.list_entries(None, "nonsense") is None


def test_prf_scan_list_writes_selectscans_entries(sv, monkeypatch):
    """pRFGUI's scan list is selectScans.m's (deprecated, without 'All', nothing ticked), whose
    entries are sprintf('%i:%s (%s)', ...) as selectInList's: a description that is MATLAB's []
    is '2:run02.nii (' (scan_entry; until 2026-12-16 '2:None (run02.nii)'), an empty text
    '3: (run03.nii)'."""
    from mrpytools.analysis.prf import gui as G
    v = sv
    mlr.groups[0].scanParams[1].description = None                 # MATLAB's []
    mlr.groups[0].scanParams[2].description = ""
    ask = Answers(monkeypatch, [1, 3])
    assert G._select_scans(v) == [1, 3]
    assert ask.seen[-1][:3] == ("Choose scans", ["1:scan1 (run01.nii)", "2:run02.nii (",
                                                 "3: (run03.nii)"], [])


# ---------------------------------------------------------------------------------------------
# against a literal transcription of selectInList.m (and buttondlg's answers)
# ---------------------------------------------------------------------------------------------
def _matlab_preselection(number_in_view, preselected):
    """selectInList.m:91-96: preselection = zeros(1,numberInView); if ~nnz(~preselected),
    preselection(preselected) = 1 -- the boxes buttondlg ticks (it shows numberInView)."""
    preselection = [0] * number_in_view
    if not sum(1 for p in preselected if p == 0):
        for p in preselected:
            while p > len(preselection):          # MATLAB grows the vector
                preselection.append(0)
            preselection[p - 1] = 1
    return [k + 1 for k in range(number_in_view) if preselection[k]]


def _matlab_number_list(number_in_view, i_sel):
    """selectInList.m:98-108 with buttondlg's reply: None (Cancel, 0 x 0), 'close' (0 x 1) or
    the 0/1 values of the boxes after OK."""
    if i_sel is None:
        return "0x0"
    if i_sel == "close":
        return "0x1"
    if number_in_view > 1 and i_sel[-1]:
        return list(range(1, number_in_view))     # 1:numberInView-1
    return [k + 1 for k, s in enumerate(i_sel) if s]


def test_random_cases_against_matlabs_code(tmp_path, monkeypatch, headless_ui):
    """ROI lists of 1 to 5 entries, random preselections (0s, numbers past the list) and random
    answers (OK with any boxes ticked, Cancel, the close button): the boxes ticked and the
    numbers returned are MATLAB's."""
    rng = np.random.default_rng(7)
    v = make_session(str(tmp_path / "s"), [np.ones(DIMS + (2,), np.float32)], junk=0)
    closed = object()
    try:
        for n_rois in range(1, 6):
            if n_rois > 1:
                ops.new_roi(v, name=f"r{n_rois}", xform=np.eye(4), voxel_size=[1, 1, 1],
                            coords=np.array([[1.0], [1.0], [1.0], [1.0]]))
            else:
                ops.new_roi(v, name="r1", xform=np.eye(4), voxel_size=[1, 1, 1],
                            coords=np.array([[1.0], [1.0], [1.0], [1.0]]))
            number_in_view = n_rois + (1 if n_rois > 1 else 0)
            for _ in range(25):
                pre = [int(p) for p in rng.integers(0, number_in_view + 3,
                                                    size=rng.integers(0, 4))]
                kind = rng.integers(0, 4)
                if kind == 0:
                    i_sel = None
                elif kind == 1:
                    i_sel = "close"
                else:
                    i_sel = [int(b) for b in rng.integers(0, 2, size=number_in_view)]
                seen = {}

                def answer(title, items, preselected=None, *, default=None, _i=i_sel):
                    seen["pre"] = sorted(set(preselected or []))
                    seen["n"] = len(items)
                    if _i is None:
                        P.note_dialog_end(P.DIALOG_CANCEL)
                        return None
                    if _i == "close":
                        P.note_dialog_end(P.DIALOG_CLOSED)
                        return None
                    P.note_dialog_end(P.DIALOG_OK)
                    return [k + 1 for k, s in enumerate(_i) if s] or None   # (QtUI: None)
                monkeypatch.setattr(mlr.ui, "select_from_list", answer)
                got = S.select_in_list(v, "rois", None, pre, closed=closed)
                want = _matlab_number_list(number_in_view, i_sel)
                assert seen["n"] == number_in_view
                assert seen["pre"] == _matlab_preselection(number_in_view, pre), (n_rois, pre)
                if want == "0x0":
                    assert got is None
                elif want == "0x1":
                    assert got is closed
                else:
                    assert got == want, (n_rois, pre, i_sel)
    finally:
        mlr.reset()


# ---------------------------------------------------------------------------------------------
# the callers
# ---------------------------------------------------------------------------------------------
def test_glmv2_callers(sv, monkeypatch, headless_ui):
    """GLM_v2's interrogators use the core function itself; glmAnalysisGUI's scan list
    (dialogs._select_scans) answers CLOSED for the close button, None for Cancel, [] for OK
    with nothing chosen and, without a GUI, the scans it preselects; so do Apply MotionComp
    Transforms' scan lists (applymotioncomp._select_scans, its own CLOSED), which answer None
    without a GUI."""
    from mrpytools.analysis import applymotioncomp as AMC
    from mrpytools.analysis.glmv2 import dialogs as D
    from mrpytools.plot import glmv2_interrogators as G
    v = sv
    assert G.select_in_list is S.select_in_list
    assert D._select_scans(v, "Select scans to analyse", [1, 2], 1) == [1, 2]   # (no GUI)
    assert AMC._select_scans(v, "Select target scans", [1, 2], 1) is None       # (no GUI)
    ask = Answers(monkeypatch, ("none", "window"), ("none", "cancel"), ("none", "ok"), [4],
                  ("none", "window"), ("none", "cancel"), ("none", "ok"), [3, 1])
    assert D._select_scans(v, "Select scans to analyse", [2], 1) is D.CLOSED
    assert D._select_scans(v, "Select scans to analyse", [2], 1) is None
    assert D._select_scans(v, "Select scans to analyse", [2], 1) == []
    assert D._select_scans(v, "Select scans to analyse", [2], 1) == [1, 2, 3]
    assert ask.seen[-1][:3] == ("Select scans to analyse", ["1:scan1 (run01.nii)",
                                "2:scan2 (run02.nii)", "3:scan3 (run03.nii)", "All"], [2])
    assert ask.seen[-1][3] == [2]                                  # (the no-GUI answer)
    assert AMC._select_scans(v, "Select target scans", [1, 2, 3], 1) is AMC.CLOSED
    assert AMC._select_scans(v, "Select target scans", [1, 2, 3], 1) is None
    assert AMC._select_scans(v, "Select target scans", [1, 2, 3], 1) == []
    assert AMC._select_scans(v, "Select target scans", [1, 2, 3], 1) == [1, 3]
    assert ask.seen[-1][:3] == ("Select target scans", ask.seen[-2][1], [1, 2, 3])
    assert ask.seen[-1][3] is None                                 # (no GUI: nothing)
    assert AMC._select_scans(v, "Select target scans", [1], 2) is None   # no scans in Other
    assert headless_ui.warnings[-1] == "(selectInList) No Scans found!"


def test_roi_callers(sv, monkeypatch, tmp_path):
    """ROI > Transform's ROI list (transform._select_rois: None for Cancel and for OK with
    nothing chosen), ROI > Remove > Many and File > ROI > Save Many: MATLAB's
    selectInList(view,'rois',title) -- 'All', the current ROI ticked."""
    from mrpytools.roi import commands as C
    from mrpytools.roi import transform as T
    v = sv
    ask = Answers(monkeypatch, ("none", "cancel"), ("none", "ok"), [4], [2], None, [1])
    assert T._select_rois(v) is None
    assert T._select_rois(v) is None
    assert T._select_rois(v) == [1, 2, 3]
    assert ask.seen[-1][:3] == ("Choose ROIs", ["left", "right", "both", "All"], [2])
    assert C.cmd_remove_rois(v, "many") and view_get(v, "roiNames") == ["left", "both"]
    assert ask.seen[-1][:3] == ("Select ROIs to remove", ["left", "right", "both", "All"], [2])
    assert not C.cmd_remove_rois(v, "many")                        # cancelled
    monkeypatch.setattr(mlr, "ask", lambda q, c=None, d=None: d)    # (overwrite? the default)
    files = C.cmd_save_rois(v, "many")
    assert [f.rsplit("/", 1)[-1] for f in files] == ["left.mat"]
    title, items, pre, _ = ask.seen[-1]
    assert title == "Select ROI(s) to save" and items == ["left", "both", "All"]
