"""Tests for analysis/glmv2/dialogs.py (GLM_v2's glmAnalysisGUI and its dialogs) and
analysis/glmv2/plotstims.py (plotStims), mostly on the 7T event-related session (read only: the
dialogs never save; Show Design only builds figures).

The dialogs are answered by a script (:class:`Script`): each answer is the dialog's own defaults
updated with the values a user would enter, or 'cancel' (Cancel / Esc) or 'close' (the window's
close button), which the GUI's dialog notes through core/paramsinfo.py (note_dialog_end)."""

import numpy as np
import pytest

from mrpytools.analysis.glmv2 import dialogs as D
from mrpytools.analysis.glmv2.plotstims import plot_frame, plot_stims, random_colors, stims_panel
from mrpytools.core.mlr import close_session
from mrpytools.core.paramsinfo import defaults_of, note_dialog_end, parse_params_info
from mrpytools.core.view import view_get, view_set
from mrpytools.io.matfile import MatOpaque, MatStruct

GLM = "GLM parameters"
HRF = "Set model HRF parameters"
SCAN = "Set Scan Parameters"
DESIGN = "Set design parameters"
STATS = "Statistics Menu (Contrasts, parametricT-tests and F-tests)"
ADVANCED = "Advanced Statistics Menu"


class Script:
    """Scripted answers for ``mlr.ui``'s dialogs: ``answers`` is a list of ``(title, answer)``
    in the order the dialogs must come; ``answer`` a dict of field values (on top of the
    dialog's defaults), a function ``(params_info, values) -> dict``, 'cancel' or 'close'.
    ``scans``: the answers of selectInList (a list of 1-based numbers, 'cancel' or 'close').
    Records the dialogs in ``seen`` (title, paramsInfo) and the lists in ``lists``."""

    def __init__(self, ui, answers, scans=()):
        self.answers = list(answers)
        self.scans = list(scans)
        self.seen, self.lists = [], []
        ui.params_dialog = self.params_dialog
        ui.select_from_list = self.select_from_list

    def params_dialog(self, title, params_info, defaults=None, **kwargs):
        assert self.answers, f"unexpected dialog {title!r}"
        want, answer = self.answers.pop(0)
        assert title == want, f"dialog {title!r} where the script expects {want!r}"
        self.seen.append((title, params_info))
        if answer in ("cancel", "close"):
            note_dialog_end("cancel" if answer == "cancel" else "window")
            return None
        vals = defaults_of(parse_params_info(params_info))
        vals.update(defaults or {})
        if callable(answer):
            answer = answer(params_info, vals)
        vals.update(answer or {})
        note_dialog_end("ok")
        return vals

    def select_from_list(self, title, items, preselected=None, **kwargs):
        assert self.scans, f"unexpected list {title!r}"
        self.lists.append((title, list(items), list(preselected or [])))
        answer = self.scans.pop(0)
        if answer in ("cancel", "close"):
            note_dialog_end("cancel" if answer == "cancel" else "window")
            return None
        return answer

    @property
    def titles(self):
        return [t for t, _ in self.seen]

    def info(self, title, k=-1):
        """The paramsInfo of the k-th dialog titled ``title``."""
        return [i for t, i in self.seen if t == title][k]

    def done(self):
        assert not self.answers and not self.scans, f"answers left: {self.answers} {self.scans}"


def _rows(info):
    return {r[0]: r for r in info}


@pytest.fixture
def er_view(er_session_dir):
    """A view on the 7T session (current group Raw, as it opens)."""
    from mrpytools.core.mlr import open_session
    from mrpytools.core.view import new_view
    open_session(er_session_dir)
    yield new_view()
    close_session()


def _defaults(v, **kw):
    return D.glm_analysis_gui(v, default_params=True, group_name="Concatenation", **kw)


def _sp(params, scan=1):
    return params.scanParams.ravel(order="F")[scan - 1]


# ==============================================================================================
# without data
# ==============================================================================================
def test_cell_varnames_are_written_and_read_as_matlab_cell_literals():
    """getGlmScanParamsGUI.m:156-173 writes a cell varname as text and :228-233 evals it back."""
    assert D._cell_literal_text(["location", "orientation"]) == "{'location','orientation'}"
    assert D._cell_literal_text([["a", "b"], "c"]) == "{{'a','b'},'c'}"
    assert D._eval_cell_literal("{'location','orientation'}") == ["location", "orientation"]
    assert D._eval_cell_literal("{{'a','b'},'c'}") == [["a", "b"], "c"]
    assert D._eval_cell_literal("{'it''s' 'x'}") == ["it's", "x"]
    for bad in ("{'a',b}", "{'a'", "{1,2}", "'a'}"):
        with pytest.raises(ValueError):
            D._eval_cell_literal(bad)


def test_event_related_pre_process(headless_ui):
    """eventRelatedPreProcess: nothing for '', stimvolShift and tr; a MATLAB function cannot run
    (NotImplementedError); other text warns and fails, as MATLAB does for a name it cannot find."""
    d = MatStruct(stimvol=[np.array([1.0, 5.0]), np.array([3.0])], tr=1.5)
    same, failure = D.event_related_pre_process(d, "")
    assert same is d and failure == 0
    out, failure = D.event_related_pre_process(d, "stimvolShift=2 tr=2")
    assert failure == 0 and out.tr == 2.0 and d.tr == 1.5
    np.testing.assert_array_equal(out.stimvol[0], [3.0, 7.0])
    assert headless_ui.messages == ["Shifting by 2 volumes", "Setting TR to 2.00"]
    with pytest.raises(NotImplementedError):
        D.event_related_pre_process(d, "myPreprocess")
    with pytest.raises(NotImplementedError):
        D.event_related_pre_process(d, "run=fix(d)")
    out, failure = D.event_related_pre_process(d, "not a function")
    assert failure == 1 and "Could not run pre process function" in headless_ui.warnings[-1]


def test_try_pre_process_warns_when_it_fails(headless_ui, monkeypatch):
    """The preprocess field's callback: getStimvol and the pre-processing on the scan; a failure
    -- also a MATLAB function, which cannot run here -- is a warning, not an error dialog."""
    monkeypatch.setattr(D, "get_stimvol", lambda d, sp, **k: d)
    d = MatStruct(stimvol=[np.array([1.0])], tr=1.0)
    assert D.try_pre_process(MatStruct(preprocess=""), d) is None and not headless_ui.warnings
    D.try_pre_process(MatStruct(preprocess="stimvolShift=1"), d)
    assert not headless_ui.warnings
    D.try_pre_process(MatStruct(preprocess="myFunction"), d)
    assert headless_ui.warnings[-1] == ("(getScanParamsGUI) There was a problem running "
                                        "pre-processing function myFunction")


def test_convert_stim_to_ev_matrix_removes_empty_evs_and_sets_durations(headless_ui):
    """convertStimToEVmatrix: the rows of the design dialog into stimToEVmatrix, an EV that no
    stimulus feeds removed (with a message), the duration from its mode, computeTtests; each
    scan's params get their rows, stimNames and the timing fields, with paramInfo entries."""
    names = ["a=1", "a=2", "b"]
    temp = D.mr_params_default([
        ["numberEVs", 3.0], ["EVnames", ["A", "B", "C"], "type=stringarray"],
        ["a_eq_1", np.array([[1.0, 0.0, 0.0]])], ["a_eq_2", np.array([[1.0, 0.0, 0.0]])],
        ["b", np.array([[0.0, 0.0, 1.0]])],
        ["stimDurationMode", ["Set value", "Block"]], ["stimDuration", 2.0, "type=numeric"],
        ["supersamplingMode", ["Set value"]], ["estimationSupersampling", 1.0],
        ["designSupersampling", 1.0], ["acquisitionDelay", 0.75],
        ["showDesign", 0, "type=pushbutton"], ["numberContrasts", 2.0],
        ["computeTtests", 0.0, "type=checkbox"], ["numberFtests", 0.0],
        ["outputEstimatesAsOverlays", 0.0, "type=checkbox"]])
    params = MatStruct(hrfModel="hrfDoubleGamma", numberEVs=3.0, scanNum=np.array([[1.0, 2.0]]))
    params2, sps = D.convert_stim_to_ev_matrix(params, temp, [None, MatStruct(scan="2")],
                                               names, [names, ["b", "a=2"]], 1.5)
    assert headless_ui.messages == ["(getGlmEVParamsGUI) Removing EV 'B' because it is empty"]
    assert params2.numberEVs == 2.0 and params2.EVnames == ["A", "C"] and params2.computeTtests == 1.0
    np.testing.assert_array_equal(sps[0].stimToEVmatrix, [[1, 0], [1, 0], [0, 1]])
    np.testing.assert_array_equal(sps[1].stimToEVmatrix, [[0, 1], [1, 0]])
    assert list(sps[1].stimNames.ravel()) == ["b", "a=2"] and sps[1].scan == "2"
    # 'Set value': rounded to a multiple of the (supersampled) frame period, at least one
    assert sps[0].stimDuration == 1.5 and sps[0].stimDurationMode == "Set value"
    assert [e[0] for e in sps[0].paramInfo] == ["stimToEVmatrix", "stimNames", "stimDurationMode",
                                                "stimDuration", "supersamplingMode",
                                                "designSupersampling", "estimationSupersampling",
                                                "acquisitionDelay"]
    for f in ("stimDurationMode", "showDesign", "a_eq_1"):
        assert f not in params2
    assert temp.numberEVs == 3.0 and "a_eq_1" in temp          # (the input is not changed)


def test_random_colors_and_plot_frame():
    """randomColors keeps adjacent events' colours apart: hsv(n)*.7 in the cycle of steps
    round(n/2); plotFrame: a rectangle, or diagonal stripes for several stimuli at once."""
    np.testing.assert_allclose(random_colors(5)[0], [0.0, 0.28, 0.7])     # row 4 of hsv(5)*.7
    assert random_colors(0).shape == (0, 3)
    one = plot_frame(0.0, 2.0, -1.0, 2.0, [[1, 0, 0]])
    assert len(one) == 1 and one[0][0].tolist() == [0, 2, 2, 0] and one[0][1].tolist() == [2, 2, -1, -1]
    two = plot_frame(0.0, 2.0, -1.0, 2.0, [[1, 0, 0], [0, 1, 0]])
    assert len(two) == 4 and [k for *_, k in two] == [0, 0, 1, 1]
    np.testing.assert_allclose(two[0][0], [0, 1, 0, 0])
    np.testing.assert_allclose(two[0][1], [2, 2, 0.5, 2])


def test_plot_stims_draws_blocks_and_run_transitions():
    """plotStims: runs of frames with the same stimuli are one block from first*framePeriod to
    last*framePeriod; a stimulus never on is not drawn (hStims 0); the run transitions at the
    end of each run but the last; xlim 0..rows*framePeriod, ylim widened by a fifth."""
    m = np.zeros((10, 4))
    m[1:3, 0] = 1
    m[5, :2] = 1
    m[8, 2] = 1
    sp = plot_stims(m, None, 1.5, None, (0.0, 1.0), np.array([[1, 5], [6, 10]]))
    assert sp.drawn == [True, True, True, False] and sp.stim_traces[3] is None
    assert sp.xlim == (0.0, 15.0) and sp.ylim == pytest.approx((-0.2, 1.24))  # plotStims.m:46-47
    assert sp.transitions == [7.5] and sp.vlines == [(7.5, (0, 0, 0), ":")]
    blocks0 = [(x.min(), x.max()) for x, _y, _c, k in sp.patches if k == 0]
    assert (1.5, 4.5) in blocks0                         # frames 2-3 (rows 1, 2): 1.5 s .. 4.5 s
    t = sp.stim_traces[2]
    assert np.isnan(t.x).sum() == 0 and t.x.tolist() == [12.0, 13.5, 13.5, 12.0, 12.0]
    panel = stims_panel(sp, legend=["A", "B", "C", "D"])
    assert [tr.label for tr in panel.traces] == ["A", "B", "C", "Run Transitions"]
    assert panel.xlabel == "Time (s)" and panel.legend
    # the cell form (stimCell2Mat applies the durations)
    sp2 = plot_stims([np.array([2.0, 6.0]), np.array([9.0])], [np.array([2.0, 1.0]), np.array([1.0])],
                     1.0, [[1, 0, 0], [0, 0, 1]])
    assert sp2.xlim == (0.0, 9.0)
    assert sorted((x.min(), x.max()) for x, _y, _c, k in sp2.patches if k == 0) == [(1.0, 3.0), (5.0, 6.0)]


# ==============================================================================================
# the 7T session
# ==============================================================================================
@pytest.mark.session
def test_default_params_on_the_7t_session(er_view, headless_ui):
    """glmAnalysisGUI with defaultParams on the Concatenation scan: MATLAB's defaults all the
    way (double-gamma HRF, the first variable 'location', its two conditions as the EVs, an
    identity contrast per EV, FDR, no F-test), the contingent fields [] (covCorrection,
    nonLinearityCorrection, fweAdjustment, bootstrapIntervals off), and the scan's params."""
    p = _defaults(er_view)
    assert list(p.keys())[:7] == ["hrfParams", "groupName", "scanNum", "saveName", "hrfModel",
                                  "analysisVolume", "spatialSmoothing"]
    assert p.groupName == "Concatenation" and p.scanNum == 1.0 and p.saveName == "GLM"
    assert p.hrfModel == "hrfDoubleGamma" and p.analysisVolume == "Whole volume"
    assert p.spatialSmoothing == 0.0 and p.smoothingPlane == "Axial" and p.covCorrection == 0.0
    for f in ("covEstimationAreaSize", "covEstimationPlane", "covEstimationBrainMask",
              "saturationThreshold", "covCorrectionMethod", "covEstimation", "covFactorization",
              "fweMethod", "alphaConfidenceIntervals"):
        assert p[f] is None, f
    assert p.hrfParams.description == "Double Gamma Function" and p.hrfParams.x == 6.0
    assert "maxModelHrf" not in p.hrfParams                 # (a one-output call of the model)
    assert p.numberEVs == 2.0 and p.EVnames == ["location=-9", "location=9"]
    np.testing.assert_array_equal(p.contrasts, np.eye(2))
    assert p.numberContrasts == 2.0 and p.computeTtests == 1.0 and p.numberFtests == 0.0
    assert p.restrictions.shape == (0, 0) and p.fTestNames.shape == (0, 0)
    assert p.tTestSide == "Both" and p.componentsToTest == 1.0 and p.componentsCombination == "Or"
    assert p.fdrAdjustment == 1.0 and p.fweAdjustment == 0.0 and p.alphaContrastOverlay == "FDR"
    assert p.statisticalThreshold == 0.05 and p.testOutput == "P value" and p.TFCE == 0.0
    assert p.fdrMethod == "Adaptive Step-up" and p.nResamples == 10000.0
    sp = _sp(p)
    assert sp.scan == "1: Concatenation of MotionComp: [1-10]"
    assert sp.description == "GLM analysis of Concatenation: 1" and sp.subsetBox == "[1 120;1 120;1 52]"
    assert sp.varname == "location" and sp.taskNum == 1.0 and sp.segmentNum == 1.0
    assert sp.highpassDesign == 1.0 and sp.sameForNextScans is True and sp.scanNum == 1.0
    np.testing.assert_array_equal(sp.stimToEVmatrix, np.eye(2))
    assert list(sp.stimNames.ravel()) == ["location=-9", "location=9"]
    assert sp.stimDurationMode == "Event-related" and sp.stimDuration == 1.5
    assert sp.supersamplingMode == "Set value" and sp.designSupersampling == 1.0
    assert sp.estimationSupersampling == 1.0 and sp.acquisitionDelay == 0.75
    assert [e[0] for e in sp.paramInfo][:4] == ["scan", "description", "preprocess", "subsetBox"]
    names = [e[0] for e in p.paramInfo]
    assert names[:3] == ["groupName", "saveName", "hrfModel"] and "TFCE" in names
    assert "showDesign" not in names and "restrictions" in names and "fTestNames" in names
    assert not headless_ui.warnings


def _same_info(a, b) -> bool:
    """Two paramInfo values alike (entries of str, numbers, arrays, cells, function handles)."""
    if isinstance(a, MatOpaque) or isinstance(b, MatOpaque):
        return isinstance(a, MatOpaque) and isinstance(b, MatOpaque) and a.mxclass == b.mxclass
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b) \
            and all(_same_info(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.dtype == object or b.dtype == object:
            return a.shape == b.shape and all(_same_info(x, y)
                                              for x, y in zip(a.ravel(), b.ravel()))
        return a.shape == b.shape and np.array_equal(a, b)
    return type(a) is type(b) and a == b


@pytest.mark.session
def test_the_dialogs_without_a_gui_answer_as_the_defaults(er_view, headless_ui):
    """Without a GUI every dialog answers with its defaults: the same params as defaultParams,
    paramInfo included -- MATLAB's mrParamsDialog and mrParamsDefault both keep the paramsInfo as
    given (mrParamsDialog.m:482 returns mrParamsGet(vars) of its own argument)."""
    a = _defaults(er_view)
    b = D.glm_analysis_gui(er_view, group_name="Concatenation")
    assert [k for k in a.keys()] == [k for k in b.keys()]
    for k in a.keys():
        if k in ("paramInfo", "scanParams", "hrfParams"):
            continue
        assert D._isequal(a[k], b[k]) or (a[k] == b[k]), k
    for k in _sp(a).keys():
        if k != "paramInfo":
            va, vb = _sp(a)[k], _sp(b)[k]
            assert (np.array_equal(np.asarray(va, dtype=object), np.asarray(vb, dtype=object))
                    if not isinstance(va, str) else va == vb), k
    assert _same_info(a.paramInfo, b.paramInfo)
    assert _same_info(_sp(a).paramInfo, _sp(b).paramInfo)
    # the given entries: the design dialog's empty stimDuration stays [] (mrParamsParse's vars,
    # which the port stored before, hold '')
    rows = {e[0]: e for e in _sp(b).paramInfo}
    assert rows["stimDuration"][1] is None
    assert [c.args[0] for c in headless_ui.calls_to("params_dialog")] == [GLM, HRF, SCAN, DESIGN, STATS]


@pytest.mark.session
def test_a_session_through_the_dialogs(er_view, headless_ui):
    """The dialogs in MATLAB's order, with a user's answers: the variable location_x_orientation
    (four conditions), two EVs combining them, a contrast, an F-test, and the advanced menu
    (outputStatistic). The Concatenation group has one scan: no scan list."""
    def design(info, vals):
        rows = _rows(info)
        assert rows["EVnames"][2] == "type=stringarray"
        names = [r for r in rows if r.startswith("location")]
        assert len(names) == 4 and rows[names[0]][1].shape == (1, 4)
        return {"numberEVs": 4.0, "numberFtests": 1.0, "numberContrasts": 1.0}

    s = Script(headless_ui, [
        (GLM, {"groupName": "Concatenation", "saveName": "myGLM"}),
        (HRF, {"includeDerivative": 1}),
        (SCAN, {"varname": "location_x_orientation"}),
        (DESIGN, design),
        (STATS, {"contrasts": np.array([[1.0, -1.0, 0.0, 0.0]]),
                 "restriction_1": np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]]),
                 "fTest_1": "orientation", "showAdvancedStatisticMenu": 1}),
        (ADVANCED, {"outputStatistic": 1, "testOutput": "Z value"})])
    p = D.glm_analysis_gui(er_view)
    s.done()
    assert s.titles == [GLM, HRF, SCAN, DESIGN, STATS, ADVANCED]
    assert p.saveName == "myGLM" and p.hrfParams.includeDerivative == 1.0
    assert _sp(p).varname == "location_x_orientation" and p.numberEVs == 4.0
    np.testing.assert_array_equal(p.contrasts, [[1, -1, 0, 0]])
    assert p.numberContrasts == 1.0 and p.numberFtests == 1.0 and p.fTestNames.tolist() == [["orientation"]]
    assert p.restrictions.shape == (1, 1) and p.restrictions[0, 0].shape == (3, 4)
    assert p.componentsToTest.tolist() == [[1.0, 1.0]]     # two components with the derivative
    assert p.outputStatistic == 1.0 and p.testOutput == "Z value"
    stats = _rows(s.info(STATS))
    assert stats["contrasts"][1].shape == (1, 4) and stats["restriction_1"][1].shape == (3, 4)
    assert stats["EVnames"][3] == "editable=0" and stats["componentsToTest"][2] == "visible=1"
    assert headless_ui.warnings == []


@pytest.mark.session
@pytest.mark.parametrize("where, back_to", [
    (HRF, GLM), (SCAN, HRF), (DESIGN, SCAN), (STATS, DESIGN), (ADVANCED, STATS)])
def test_cancel_goes_back_one_step(er_view, headless_ui, where, back_to):
    """Cancel in a dialog shows the one before it again (with one scan there is no scan list, so
    the scan dialog goes back to the HRF model's); the analysis then goes on."""
    order = [GLM, HRF, SCAN, DESIGN, STATS, ADVANCED]
    answers = []
    for title in order[:order.index(where) + 1]:
        answers.append((title, {"showAdvancedStatisticMenu": 1} if title == STATS else {}))
    answers[-1] = (where, "cancel")
    for title in order[order.index(back_to):]:
        answers.append((title, {"showAdvancedStatisticMenu": 1} if title == STATS else {}))
    s = Script(headless_ui, answers)
    p = D.glm_analysis_gui(er_view, group_name="Concatenation")
    s.done()
    assert p is not None and p.showAdvancedStatisticMenu == 1.0


@pytest.mark.session
@pytest.mark.parametrize("where", [GLM, HRF, SCAN, DESIGN, STATS, ADVANCED])
def test_the_close_button_cancels_everything(er_view, headless_ui, where):
    """The window's close button abandons the analysis from any dialog (MATLAB's zeros(0,1)); in
    the first dialog Cancel does too."""
    order = [GLM, HRF, SCAN, DESIGN, STATS, ADVANCED]
    answers = [(t, {"showAdvancedStatisticMenu": 1} if t == STATS else {})
               for t in order[:order.index(where)]] + [(where, "close")]
    s = Script(headless_ui, answers)
    assert D.glm_analysis_gui(er_view, group_name="Concatenation") is None
    s.done()
    s = Script(headless_ui, [(GLM, "cancel")])
    assert D.glm_analysis_gui(er_view, group_name="Concatenation") is None


@pytest.mark.session
def test_options_not_ported_are_refused(er_view, headless_ui):
    """Choosing an option that is not ported warns and shows the dialog again with the choice
    reset: hrfFslFlobs (back to the model before), covCorrection, spatialSmoothing; in the
    advanced menu bootstrap tests and TFCE (whose box is disabled without FSL)."""
    s = Script(headless_ui, [
        (GLM, {"hrfModel": "hrfFslFlobs", "covCorrection": 1, "spatialSmoothing": 2.0}),
        (GLM, {}), (HRF, {}), (SCAN, {}), (DESIGN, {}),
        (STATS, {"showAdvancedStatisticMenu": 1}),
        (ADVANCED, {"bootstrapTests": 1, "bootstrapIntervals": 1}), (ADVANCED, {})])
    p = D.glm_analysis_gui(er_view, group_name="Concatenation")
    s.done()
    assert headless_ui.warnings[:3] == [
        "(glmAnalysisGUI) The HRF model hrfFslFlobs (FSL's FLOBS) is not ported yet",
        "(glmAnalysisGUI) Correlated-noise correction (covCorrection) is not ported yet",
        "(glmAnalysisGUI) Spatial smoothing (spatialSmoothing > 0) is not ported yet"]
    second = _rows(s.info(GLM, 1))
    assert second["hrfModel"][1][0] == "hrfDoubleGamma" and second["covCorrection"][1] == 0.0
    assert second["spatialSmoothing"][1] == 0.0
    assert headless_ui.warnings[3:] == [
        "(getGlmAdvancedStatisticParamsGUI) Bootstrap tests (bootstrapTests) is not ported yet",
        "(getGlmAdvancedStatisticParamsGUI) Bootstrap confidence intervals (bootstrapIntervals) "
        "is not ported yet"]
    advanced = _rows(s.info(ADVANCED, 1))
    assert advanced["bootstrapTests"][1] == 0.0 and "enable=0" in advanced["TFCE"]
    assert p.hrfModel == "hrfDoubleGamma" and p.covCorrection == 0.0 and p.bootstrapTests == 0.0


@pytest.mark.session
def test_options_not_ported_raise_in_script_mode(er_view, headless_ui):
    """With defaultParams (or no GUI) a params struct that asks for an option that is not ported
    raises: resetting it would silently compute another analysis."""
    for field, value in (("covCorrection", 1.0), ("spatialSmoothing", 1.0),
                         ("hrfModel", "hrfFslFlobs"), ("bootstrapTests", 1.0)):
        with pytest.raises(NotImplementedError, match="not ported"):
            _defaults(er_view, params=MatStruct({field: value}))
    with pytest.raises(NotImplementedError):
        D.glm_analysis_gui(er_view, params=MatStruct(covCorrection=1.0), group_name="Concatenation")


@pytest.mark.session
def test_changing_the_number_of_evs_redraws_the_design_dialog(er_view, headless_ui):
    """A new number of EVs shows the design dialog again with that many EVs -- the new ones
    unnamed (FIX: MATLAB R2025b stops with 'Colon operands must be real scalars' there, older
    MATLABs blanked every name but the first) -- and a row per stimulus that wide; then the
    names must be filled and different; an EV no stimulus feeds is removed."""
    def stims(info):
        return [r for r in _rows(info) if r.startswith("location")]

    def check3(info, vals):
        rows = _rows(info)
        assert rows["numberEVs"][1] == 3.0
        assert rows["EVnames"][1] == ["location=-9 and orientation=45",
                                      "location=-9 and orientation=135", ""]
        assert rows["location_eq__9_and_orientation_eq_45"][1].tolist() == [[1.0, 0.0, 0.0]]
        st = stims(info)
        return {"EVnames": ["a", "a", "c"], st[0]: np.array([[1.0, 0, 0]]),
                st[1]: np.array([[0, 1.0, 0]]), st[2]: np.array([[0, 0, 1.0]]),
                st[3]: np.array([[0, 0, 1.0]])}

    def three_names(info, vals):
        assert _rows(info)["EVnames"][1] == ["a", "a", "c"]
        st = stims(info)
        return {"EVnames": ["left", "unused", "right"], st[0]: np.array([[1.0, 0, 0]]),
                st[1]: np.array([[1.0, 0, 0]]), st[2]: np.array([[0, 0, 1.0]]),
                st[3]: np.array([[0, 0, 1.0]])}

    # the first design dialog shows the 4 conditions' EVs: 2, then 3 (one more, unnamed)
    s = Script(headless_ui, [(GLM, {}), (HRF, {}), (SCAN, {"varname": "location_x_orientation"}),
                             (DESIGN, {"numberEVs": 2.0}), (DESIGN, {"numberEVs": 3.0}),
                             (DESIGN, check3), (DESIGN, three_names), (STATS, {})])
    p = D.glm_analysis_gui(er_view, group_name="Concatenation")
    s.done()
    assert "All the EV names must be different" in headless_ui.warnings
    assert "(getGlmEVParamsGUI) Removing EV 'unused' because it is empty" in headless_ui.messages
    assert p.EVnames == ["left", "right"] and p.numberEVs == 2.0
    np.testing.assert_array_equal(_sp(p).stimToEVmatrix, [[1, 0], [1, 0], [0, 1], [0, 1]])


@pytest.mark.session
def test_empty_contrasts_and_f_tests_are_discarded(er_view, headless_ui):
    """An all-zero contrast row or restriction matrix is discarded with a warning, and the
    numbers follow; non-orthogonal contrasts are only a warning; an alpha overlay of FWE turns
    the FWE adjustment on."""
    s = Script(headless_ui, [
        (GLM, {}), (HRF, {}), (SCAN, {}), (DESIGN, {"numberFtests": 2.0}),
        (STATS, {"contrasts": np.array([[1.0, 1.0], [0.0, 0.0]]),
                 "restriction_1": np.array([[0.0, 0.0]]), "restriction_2": np.array([[1.0, -1.0]]),
                 "fTest_2": "diff", "alphaContrastOverlay": "FWE"})])
    p = D.glm_analysis_gui(er_view, group_name="Concatenation")
    s.done()
    assert headless_ui.warnings == [
        "(getGlmTestParamsGUI) Discarding empty contrast",
        "(getGlmTestParamsGUI) Discarding F-test with empty restriction matrix.",
        "(getTestParamsGUI) setting params.fweAdjustment to Yes because it is the selected "
        "contrast overlay alpha"]
    np.testing.assert_array_equal(p.contrasts, [[1, 1]])
    assert p.numberContrasts == 1.0 and p.numberFtests == 1.0 and list(p.fTestNames.ravel()) == ["diff"]
    assert p.restrictions[0, 0].tolist() == [[1.0, -1.0]] and p.fweAdjustment == 1.0
    stats = _rows(s.info(STATS))
    assert stats["fTest_1"][1] == "fTest 1" and stats["restriction_1"][1].shape == (1, 2)


@pytest.mark.session
def test_several_scans_through_the_scan_list(er_view, headless_ui):
    """A group of several scans (MotionComp): selectInList with '<n>:<description> (<file>)'
    and 'All', the current scan preselected; Cancel there goes back to the HRF model, the close
    button cancels; 'Use the same parameters for all scans' copies the first scan's answers --
    with MATLAB's description quirk (the group name's first letter twice)."""
    g = view_get(er_view, "groupNum", "MotionComp")
    view_set(er_view, "curGroup", g)
    view_set(er_view, "curScan", 2)
    s = Script(headless_ui, [(GLM, {}), (HRF, {}), (HRF, {}),
                             (SCAN, {"varname": "orientation"}), (DESIGN, {}), (STATS, {})],
               scans=["cancel", [1, 3]])
    p = D.glm_analysis_gui(er_view)
    s.done()
    title, items, pre = s.lists[0]
    assert title == "Select scans to analyse" and items[-1] == "All" and len(items) == 11
    assert items[0].startswith("1:") and items[0].endswith(")") and pre == [2]
    assert s.lists[1][2] == [2]
    assert p.groupName == "MotionComp" and p.scanNum.tolist() == [[1.0, 3.0]]
    sp1, sp3 = _sp(p, 1), _sp(p, 3)
    assert sp1.varname == sp3.varname == "orientation" and p.scanParams.ravel()[1] is None
    assert sp3.description == "GLM analysis of MMotionComp: 3"
    assert sp3.scan == view_get(er_view, "description", 3, g)       # (no '3: ' here, as MATLAB)
    scan_rows = _rows(s.info(SCAN))
    assert "sameForNextScans" in scan_rows and scan_rows["sameForNextScans"][1] is True
    s = Script(headless_ui, [(GLM, {}), (HRF, {})], scans=["close"])
    assert D.glm_analysis_gui(er_view) is None
    s.done()
    # all scans
    s = Script(headless_ui, [(GLM, {}), (HRF, {}), (SCAN, {"varname": "orientation"}),
                             (DESIGN, {}), (STATS, {})], scans=[[11]])
    p = D.glm_analysis_gui(er_view)
    s.done()
    assert np.ravel(p.scanNum).tolist() == [float(k) for k in range(1, 11)]


@pytest.mark.session
def test_show_design_builds_the_two_figures(er_view, headless_ui):
    """The design dialog's Show Design button (plotExperimentalDesign): 'plotExperimentalDesign'
    with each EV's stimuli over time (and the run transitions) in the left seven eighths and
    their legend in a panel of its own in the eighth right of them (getSubplotPosition's [7 1];
    the legend was inside the axes, over the boxes), and 'plotDesignMatrix' with the design
    matrix as an image in the top seven rows of eight, its tick labels blank and its columns
    labelled by rotated text hanging into the eighth row (the ticks showed '1'..'4' under the
    labels, which had no room), the run transitions as dashed red lines, their dashed legend
    under the colour bar."""
    from mrpytools.plot.figure import BLACK, RED
    s = Script(headless_ui, [(GLM, {}), (HRF, {}), (SCAN, {"varname": "location_x_orientation"}),
                             (DESIGN, {}), (STATS, {})])
    D.glm_analysis_gui(er_view, group_name="Concatenation")
    info = s.info(DESIGN)
    row = _rows(info)["showDesign"]
    callback = row[row.index("callback") + 1]
    design, matrix = callback(defaults_of(parse_params_info(info)))
    assert [f.spec.name for f in headless_ui.figures] == ["plotExperimentalDesign", "plotDesignMatrix"]
    assert (design.nrows, design.ncols) == (1, 8) and len(design.panels) == 2
    panel, legend = design.panels
    assert (panel.row, panel.col, panel.colspan) == (0, 0, 7) and not panel.legend
    assert len(panel.traces) == 4 and all(t.style == "fill" for t in panel.traces)
    assert panel.xlim == (0.0, 2520.0) and len(panel.vlines) == 9      # 10 runs of 168 frames
    assert (legend.row, legend.col, legend.colspan) == (0, 7, 1)
    assert legend.legend and legend.axis_off and not legend.title
    labels = [t.label for t in legend.traces]
    assert len(labels) == 5 and labels[0] == "location=-9 and orientation=45" and \
        labels[-1] == "Run Transitions"
    assert [t.style for t in legend.traces] == ["fill"] * 4 + ["line"]
    assert [t.color for t in legend.traces[:4]] == [t.color for t in panel.traces]
    assert (legend.traces[-1].linestyle, legend.traces[-1].color) == (":", BLACK)
    # the entries are drawn outside the legend panel's limits: only the legend shows
    assert all(np.nanmax(t.x) < legend.xlim[0] for t in legend.traces)
    assert (matrix.nrows, matrix.ncols) == (8, 1) and len(matrix.panels) == 2
    m, matrix_legend = matrix.panels
    assert (m.row, m.col, m.rowspan) == (0, 0, 7) and not m.legend and not m.traces
    assert m.image.data.shape == (1680, 4) and m.ylabel == "Scans" and m.colorbar is not None
    assert m.xticks == [1, 2, 3, 4] and m.xticklabels == [""] * 4
    assert m.texts[0].text == "location=-9 and orientation=45 - Component 1"
    assert all(t.rotation == 45 and t.y == 1680.5 for t in m.texts) and len(m.texts) == 4
    assert len(m.hlines) == 9 and m.hlines[0][2] == "--" and m.hlines[0][1] == RED
    assert (matrix_legend.row, matrix_legend.col) == (7, 0) and matrix_legend.legend
    assert [(t.label, t.style, t.linestyle, t.color) for t in matrix_legend.traces] == \
        [("Run transitions", "line", "--", RED)]                   # MATLAB's '--r'


def test_show_design_draws_the_design_of_the_statistics_asked_for(tmp_path, monkeypatch,
                                                                  headless_ui):
    """Show Design draws the design the analysis will be computed with: on a concatenation that
    concatTSeries detrended, the port's design -- detrended like the data -- in the default
    dialogs, MATLAB's makeDesignMatrix (no detrend) in those of a ``matlab=True`` analysis
    (glmAnalysis' and Recompute's of an analysis recording 'matlab'): each is the design the
    driver's prepare stage makes with the same switch."""
    import os
    from _session_factory import make_session
    from mrpytools.analysis.concat import concat_tseries
    from mrpytools.analysis.glmv2 import analysis as GA
    from mrpytools.core.mlr import mlr
    from mrpytools.io import matfile
    from mrpytools.mlab import cell_row
    rng = np.random.default_rng(2)
    datas = [(1000 + rng.standard_normal((2, 2, 1, 41))).astype(np.float32) for _ in range(2)]
    root = str(tmp_path / "s")
    v = make_session(root, datas, junk=1, tr=1.5, monkeypatch=monkeypatch)
    monkeypatch.setattr(mlr, "disp", lambda m: None)
    shown = {}
    try:
        os.makedirs(os.path.join(root, "Etc"))
        for s in (1, 2):
            matfile.savemat(os.path.join(root, "Etc", f"stim{s}.mat"),
                            {"stimvol": cell_row([np.arange(3.0, 34, 10.0).reshape(1, -1),
                                                  np.arange(8.0, 34, 10.0).reshape(1, -1)]),
                             "stimNames": cell_row(["A", "B"])})
            view_set(v, "curScan", s)
            view_set(v, "stimfilename", f"stim{s}.mat")
        concat_tseries(v, concat_tseries(v, just_get_params=True, default_params=True))
        view_set(v, "curGroup", 2)
        for matlab in (False, True):
            s = Script(headless_ui, [(GLM, {}), (HRF, {}), (SCAN, {}), (DESIGN, {}), (STATS, {})])
            p = D.glm_analysis_gui(v, group_name="Concatenation", matlab=matlab)
            s.done()
            info = s.info(DESIGN)
            row = _rows(info)["showDesign"]
            callback = row[row.index("callback") + 1]
            _, matrix = callback(defaults_of(parse_params_info(info)))
            shown[matlab] = np.asarray(matrix.panels[0].image.data)
            job = GA.prepare_glm_analysis(v, p, save=False, matlab=matlab)
            np.testing.assert_allclose(shown[matlab], np.asarray(job.scans[0].d.scm), rtol=0,
                                       atol=1e-12)
        assert np.abs(shown[True] - shown[False]).max() > 1e-4
    finally:
        close_session()


def test_show_design_axes_follow_the_scans_lengths(tmp_path, monkeypatch, headless_ui):
    """plotExperimentalDesign shortens each scan's axes from its left edge by its length over
    the longest's (getGlmEVParamsGUI.m:452-460): scans of 60 and 30 frames -- in the grid of
    eighths cut in three, the axes span 21 and 11 (10.5 rounded) of the seven eighths' 21
    columns, each legend the last eighth (3 columns from column 21). A scan without run
    transitions has no 'Run Transitions' entry; the design matrix figure has a column per scan,
    no run-transitions legend."""
    import os
    from _session_factory import make_session
    from mrpytools.core.mlr import mlr
    from mrpytools.io import matfile
    from mrpytools.mlab import cell_row
    rng = np.random.default_rng(1)
    datas = [1000 + rng.standard_normal((4, 5, 3, 61)).astype(np.float32),
             1000 + rng.standard_normal((4, 5, 3, 31)).astype(np.float32)]
    root = str(tmp_path / "s")
    v = make_session(root, datas, junk=1, tr=1.5, monkeypatch=monkeypatch)
    mlr.groups[0].scanParams[1].nFrames = 30.0      # (make_session gives every scan the first's)
    try:
        os.makedirs(os.path.join(root, "Etc"), exist_ok=True)
        for s, n in ((1, 60), (2, 30)):
            name = f"stim{s}.mat"
            onsets = [np.arange(3.0, n, 10.0).reshape(1, -1), np.arange(8.0, n, 10.0).reshape(1, -1)]
            matfile.savemat(os.path.join(root, "Etc", name),
                            {"stimvol": cell_row(onsets), "stimNames": cell_row(["A", "B"])})
            view_set(v, "curScan", s)
            view_set(v, "stimfilename", name)
        s = Script(headless_ui, [(GLM, {}), (HRF, {}), (SCAN, {}), (DESIGN, {}), (STATS, {})],
                   scans=[[1, 2]])
        D.glm_analysis_gui(v)
        info = s.info(DESIGN)
        row = _rows(info)["showDesign"]
        callback = row[row.index("callback") + 1]
        design, matrix = callback(defaults_of(parse_params_info(info)))
    finally:
        close_session()
    assert (design.nrows, design.ncols) == (2, 24)
    axes = [p for p in design.panels if p.tag.startswith("design")]
    legends = [p for p in design.panels if p.tag.startswith("legend")]
    assert [(p.row, p.col, p.colspan) for p in axes] == [(0, 0, 21), (1, 0, 11)]
    assert [(p.row, p.col, p.colspan) for p in legends] == [(0, 21, 3), (1, 21, 3)]
    assert [[t.label for t in p.traces] for p in legends] == [["A", "B"], ["A", "B"]]
    assert (matrix.nrows, matrix.ncols) == (8, 2)
    assert [(p.row, p.col, p.rowspan, p.colorbar is not None) for p in matrix.panels] == \
        [(0, 0, 7, False), (0, 1, 7, True)]


@pytest.mark.session
def test_recompute_from_the_params_it_made(er_view, headless_ui):
    """Recompute: the params fed back (with defaultParams) give the same params, the save name
    included (kept since 2026-12-06; MATLAB's glmAnalysisGUI, matlab=True, replaces it by the
    current analysis' name -- none here: '')."""
    s = Script(headless_ui, [(GLM, {"saveName": "x"}), (HRF, {}),
                             (SCAN, {"varname": "location_x_orientation"}), (DESIGN, {}),
                             (STATS, {"tTestSide": "Left"})])
    first = D.glm_analysis_gui(er_view, group_name="Concatenation")
    s.done()
    del headless_ui.params_dialog                     # (the dialogs answer as without a GUI)
    again = D.glm_analysis_gui(er_view, params=first, default_params=True)
    assert again.saveName == "x"
    assert D.glm_analysis_gui(er_view, params=first, default_params=True,
                              matlab=True).saveName == ""
    for k in first.keys():
        if k in ("saveName", "paramInfo", "scanParams", "hrfParams"):
            continue
        a, b = first[k], again[k]
        same = (a == b) if isinstance(a, str) or a is None else \
            np.array_equal(np.asarray(a, dtype=object), np.asarray(b, dtype=object))
        assert same, k
    for k in ("varname", "stimToEVmatrix", "stimDuration", "acquisitionDelay"):
        assert np.array_equal(np.asarray(_sp(first)[k], dtype=object),
                              np.asarray(_sp(again)[k], dtype=object)), k


def _matlab_cell(items, shape=None):
    out = np.empty((1, len(items)) if shape is None else shape, dtype=object)
    for k, x in enumerate(items):
        out.flat[k] = x
    return out


def _matlab_info(rows):
    """paramInfo as a MAT file holds it: a 1 x n cell of 1 x k cells, function handles opaque."""
    return _matlab_cell([_matlab_cell(r) for r in rows])


@pytest.mark.session
def test_params_of_a_matlab_made_analysis_load_and_recompute(er_view, headless_ui):
    """A glmAnal's params as MATLAB stored them -- cells as object arrays, paramInfo with function
    handles, the tseriesFile defaultReconcileParams added, hrfParams.maxModelHrf the driver added
    -- go through glmAnalysisGUI: tseriesFile dropped, the values kept."""
    sp = MatStruct(scan="1: Concatenation of MotionComp: [1-10]",
                   description="GLM analysis of Concatenation: 1", preprocess="",
                   subsetBox="[1 120;1 120;1 52]", sameForNextScans=True, highpassDesign=1.0,
                   projectOutGlobalComponent=1.0, segmentNum=1.0, varname="orientation",
                   paramInfo=_matlab_info([["scan", "x", "type=statictext"],
                                           ["preprocess", "", "callback",
                                            _matlab_cell([MatOpaque("function_handle"),
                                                          MatStruct(tr=1.5)]), "passParams=1"]]),
                   taskNum=1.0, stimToEVmatrix=np.array([[1.0, 0.0], [0.0, 1.0]]),
                   stimNames=_matlab_cell(["orientation=45", "orientation=135"]),
                   stimDurationMode="Event-related", stimDuration=1.5,
                   supersamplingMode="Set value", designSupersampling=1.0,
                   estimationSupersampling=1.0, acquisitionDelay=0.75, scanNum=1.0)
    params = MatStruct(
        hrfParams=MatStruct(description="Double Gamma Function", x=6.0, y=16.0, z=6.0,
                            includeDerivative=0.0, displayHRF=0.0, maxModelHrf=0.123,
                            paramInfo=_matlab_info([["x", 6.0]])),
        groupName="Concatenation", scanNum=1.0, saveName="GLM", hrfModel="hrfDoubleGamma",
        analysisVolume="Whole volume", spatialSmoothing=0.0, smoothingPlane="Axial",
        covCorrection=0.0, covEstimationAreaSize=None, covEstimationPlane=None,
        covEstimationBrainMask=None, nonLinearityCorrection=0.0, saturationThreshold=None,
        paramInfo=_matlab_info([["groupName", _matlab_cell(["Concatenation"])]]),
        scanParams=_matlab_cell([sp]), numberEVs=2.0, numberContrasts=1.0, computeTtests=1.0,
        numberFtests=1.0, outputEstimatesAsOverlays=0.0,
        EVnames=_matlab_cell(["orientation=45", "orientation=135"]),
        contrasts=np.array([[1.0, -1.0]]), tTestSide="Right", componentsToTest=1.0,
        componentsCombination="Or", fdrAdjustment=1.0, fweAdjustment=0.0,
        alphaContrastOverlay="FDR", statisticalThreshold=0.01, showAdvancedStatisticMenu=0.0,
        fTestNames=_matlab_cell(["both"]),
        restrictions=_matlab_cell([np.array([[1.0, 0.0]])], shape=(1, 1)),
        testOutput="Z value", outputStatistic=0.0, parametricTests=1.0, bootstrapTests=0.0,
        permutationTests=0.0, bootstrapIntervals=0.0, alphaConfidenceIntervals=None, TFCE=0.0,
        tseriesFile=_matlab_cell(["tseries-260102-100000.nii"]))
    p = D.glm_analysis_gui(er_view, params=params, default_params=True)
    assert "tseriesFile" not in p and "tseriesFile" in params
    assert p.tTestSide == "Right" and p.statisticalThreshold == 0.01 and p.testOutput == "Z value"
    assert p.EVnames == ["orientation=45", "orientation=135"] and p.numberContrasts == 1.0
    np.testing.assert_array_equal(p.contrasts, [[1, -1]])
    assert list(p.fTestNames.ravel()) == ["both"] and p.restrictions[0, 0].tolist() == [[1.0, 0.0]]
    assert "maxModelHrf" not in p.hrfParams and p.hrfParams.x == 6.0
    assert _sp(p).varname == "orientation" and _sp(p).stimToEVmatrix.tolist() == [[1, 0], [0, 1]]
    assert params.hrfParams.maxModelHrf == 0.123            # (the input is not changed)


@pytest.mark.session
def test_old_glm_params_are_converted(er_view, headless_ui):
    """convertOldGlmParams first: an old analysis' hrfDiffGamma, contrast and incDeriv, its scans'
    trSupersampling."""
    old = MatStruct(hrfModel="hrfDiffGamma", contrast=np.array([[1.0, -1.0]]),
                    hrfParams=MatStruct(incDeriv=0.0, x=6.0, y=16.0, z=6.0),
                    scanParams=[MatStruct(trSupersampling=1.0, varname="location", taskNum=1.0,
                                          segmentNum=1.0, preprocess="")], scanNum=1.0,
                    groupName="Concatenation")
    p = D.glm_analysis_gui(er_view, params=old, default_params=True)
    assert p.hrfModel == "hrfDoubleGamma" and "contrast" not in p
    np.testing.assert_array_equal(p.contrasts, [[1, -1]])
    assert p.hrfParams.includeDerivative == 0.0 and "incDeriv" not in p.hrfParams
    assert "trSupersampling" not in _sp(p) and _sp(p).designSupersampling == 1.0


@pytest.mark.session
def test_script_mode_gives_up_instead_of_asking_for_ever(er_view, headless_ui):
    """Where MATLAB would ask again -- or, by default, go back to a dialog that cannot change --
    for ever, script mode returns None after the warning (here: EV names that are the same)."""
    p = _defaults(er_view, params=MatStruct(EVnames=["same", "same"]))
    assert p is None and "All the EV names must be different" in headless_ui.warnings


@pytest.mark.session
def test_analysis_volume_and_subset_box(er_view, headless_ui):
    """'Loaded ROI(s)' without an ROI falls back to the whole volume (a warning); for a subset
    box the box is editable, for the whole volume shown as text (editable=0) and set to the scan's
    dimensions."""
    p = _defaults(er_view, params=MatStruct(analysisVolume="Loaded ROI(s)"))
    assert p.analysisVolume == "Whole volume"
    assert headless_ui.warnings == ["(glmAnalysisGUI) No ROI loaded, switching to Whole Volume"]
    s = Script(headless_ui, [(GLM, {"analysisVolume": "Subset box"}), (HRF, {}),
                             (SCAN, {"subsetBox": "[10 20;10 20;1 5]"}), (DESIGN, {}), (STATS, {})])
    p = D.glm_analysis_gui(er_view, group_name="Concatenation")
    assert "editable=1" in _rows(s.info(SCAN))["subsetBox"] and _sp(p).subsetBox == "[10 20;10 20;1 5]"
    s = Script(headless_ui, [(GLM, {}), (HRF, {}), (SCAN, {"subsetBox": "[10 20;10 20;1 5]"}),
                             (DESIGN, {}), (STATS, {})])
    p = D.glm_analysis_gui(er_view, group_name="Concatenation")
    assert "editable=0" in _rows(s.info(SCAN))["subsetBox"] and _sp(p).subsetBox == "[1 120;1 120;1 52]"


@pytest.mark.session
def test_no_stimfile_cancels(er_view, headless_ui, monkeypatch):
    """A scan without a stimfile: glmAnalysisGUI warns and cancels."""
    real = view_get

    def no_stimfile(v, param, *args):
        return None if str(param).lower() == "stimfile" else real(v, param, *args)
    monkeypatch.setattr(D, "view_get", no_stimfile)
    assert _defaults(er_view) is None
    assert headless_ui.warnings == ["(glmAnalysisGUI) No stim file linked to scan."]


def test_the_hrf_model_is_asked_through_the_cores_feval_hrf(monkeypatch):
    """glmAnalysisGUI.m:174 asks the HRF model for its params only (one output): through the
    core's feval_hrf with nargout=1 when it takes it; otherwise the model's params without the
    maxModelHrf that computing the model adds."""
    from mrpytools.analysis.glmv2 import hrf as H
    calls = []

    def without_nargout(name, params, sample_duration, sample_delay=None, default_params=False):
        calls.append((name, sample_duration, sample_delay, default_params))
        return MatStruct(description="d", x=6.0, maxModelHrf=0.2), np.ones((3, 1))
    monkeypatch.setattr(H, "feval_hrf", without_nargout)
    p, hrf = D._feval_hrf("hrfDoubleGamma", MatStruct(), 1.5, 0.75, True, nargout=1)
    assert "maxModelHrf" not in p and p.x == 6.0 and calls == [("hrfDoubleGamma", 1.5, 0.75, True)]
    p, hrf = D._feval_hrf("hrfDoubleGamma", MatStruct(), 1.5, 0.75, True, nargout=2)
    assert p.maxModelHrf == 0.2 and hrf.shape == (3, 1)

    def with_nargout(name, params, sample_duration, sample_delay=None, default_params=False, *,
                     nargout=2):
        calls.append(nargout)
        return MatStruct(description="d"), None
    monkeypatch.setattr(H, "feval_hrf", with_nargout)
    D._feval_hrf("hrfBoxcar", MatStruct(), 1.5, 0.75, False, nargout=1)
    assert calls[-1] == 1


# ==============================================================================================
# review fixes (2026-11-28)
# ==============================================================================================
@pytest.mark.session
def test_a_not_ported_option_shows_the_advanced_menu_even_unasked(er_view, headless_ui):
    """Params asking for bootstrap tests and intervals with the advanced menu off (a Recompute of
    a MATLAB analysis): the advanced menu comes up with both reset and a warning each -- the port
    reset them behind the user's back and ran without them. Cancel there goes back to the
    statistics menu, after which the advanced menu comes up again; OK goes on."""
    s = Script(headless_ui, [(GLM, {}), (HRF, {}), (SCAN, {}), (DESIGN, {}), (STATS, {}),
                             (ADVANCED, "cancel"), (STATS, {}), (ADVANCED, {})])
    p = D.glm_analysis_gui(er_view, params=MatStruct(bootstrapTests=1.0, bootstrapIntervals=1.0,
                                                     showAdvancedStatisticMenu=0.0),
                           group_name="Concatenation")
    s.done()
    refused = ["(getGlmAdvancedStatisticParamsGUI) Bootstrap tests (bootstrapTests) is not "
               "ported yet",
               "(getGlmAdvancedStatisticParamsGUI) Bootstrap confidence intervals "
               "(bootstrapIntervals) is not ported yet"]
    assert headless_ui.warnings == refused + refused
    advanced = _rows(s.info(ADVANCED))
    assert advanced["bootstrapTests"][1] == 0.0 and advanced["bootstrapIntervals"][1] == 0.0
    assert p.bootstrapTests == 0.0 and p.bootstrapIntervals == 0.0
    assert p.showAdvancedStatisticMenu == 0.0


@pytest.mark.session
def test_a_not_ported_option_raises_once_default_params_turns_on(er_view, headless_ui):
    """A design without contrasts and F-tests turns defaultParams on (glmAnalysisGUI.m:280): no
    dialog follows, so params that ask for an option not ported raise NotImplementedError (the
    port reset it silently -- 'strict' was computed before defaultParams changed)."""
    s = Script(headless_ui, [(GLM, {}), (HRF, {}), (SCAN, {}),
                             (DESIGN, {"numberContrasts": 0.0, "numberFtests": 0.0})])
    with pytest.raises(NotImplementedError, match="bootstrapIntervals"):
        D.glm_analysis_gui(er_view, params=MatStruct(bootstrapIntervals=1.0),
                           group_name="Concatenation")
    s.done()
    # the advanced menu by itself: with the defaults, or with nobody to ask, it raises whatever
    # its caller says (refuse_raises only adds cases)
    q = _defaults(er_view).copy(deep=False)
    q.bootstrapTests = 1.0
    for use_default, interactive in ((True, True), (False, False)):
        if not interactive:
            del headless_ui.params_dialog              # (UserInterface's: nobody to ask)
        with pytest.raises(NotImplementedError, match="bootstrapTests"):
            D.get_glm_advanced_statistic_params_gui(er_view, q, use_default, refuse_raises=False)


@pytest.mark.session
def test_the_phase_popup_starts_on_the_stored_task_and_phase(er_view, headless_ui, monkeypatch):
    """getGlmScanParamsGUI with two tasks of two phases and stored taskNum 2 / phaseNum 2: the
    phase popup holds a list per task, task 2's with the stored phase on top, and the dialog
    answered as it opens gives phaseNum 2 (the port's dialog selected phase 1: MATLAB's start-up
    buttonHandler switches to task 2's list and selects its first entry); with defaultParams too
    (FIX: MATLAB's mrParamsDefault takes phase 1, the first entry of task 1's list)."""
    g = view_get(er_view, "groupNum", "Concatenation")
    real = view_get
    from mrpytools.mlab import cell_row
    sf = D._cell_list(real(er_view, "stimfile", 1, g))[0].copy(deep=False)
    sf.task = cell_row([cell_row([t[0], t[0]]) for t in D._task_list(sf.task)])

    def two_phases(v, param, *args):
        return [sf] if str(param).lower() == "stimfile" else real(v, param, *args)
    monkeypatch.setattr(D, "view_get", two_phases)
    params = MatStruct(groupName="Concatenation", scanNum=1.0, analysisVolume="Whole volume",
                       covCorrection=0.0,
                       scanParams=[MatStruct(taskNum=2.0, phaseNum=2.0, varname="location")])
    s = Script(headless_ui, [(SCAN, {})])
    sps, _ = D.get_glm_scan_params_gui(er_view, params)
    s.done()
    rows = _rows(s.info(SCAN))
    assert list(rows["taskNum"][1].ravel()) == [2.0, 1.0]
    assert rows["phaseNum"][3] == "contingent=taskNum"
    assert [list(x.ravel()) for x in rows["phaseNum"][1].ravel()] == [[1.0, 2.0], [2.0, 1.0]]
    assert sps[0].taskNum == 2.0 and sps[0].phaseNum == 2.0
    sps, _ = D.get_glm_scan_params_gui(er_view, params, use_default=True)
    assert sps[0].taskNum == 2.0 and sps[0].phaseNum == 2.0
    # MATLAB's mrParamsDefault: the first entry of the first list (task 1's), phase 1
    sps, _ = D.get_glm_scan_params_gui(er_view, params, use_default=True,
                                       fix_contingent_popups=False)
    assert sps[0].taskNum == 2.0 and sps[0].phaseNum == 1.0


@pytest.mark.session
@pytest.mark.parametrize("matlab,phase", [(False, 2.0), (True, 1.0)])
def test_the_statistics_switch_reaches_the_phase_popup(er_view, headless_ui, monkeypatch,
                                                       matlab, phase):
    """glmAnalysis(..., 'justGetParams=1', 'defaultParams=1') on params of task 2, phase 2 (a
    stimfile of two tasks of two phases each): the default analyses the stored phase, matlab=True
    phase 1, as MATLAB's mrParamsDefault (docs/differences.md) -- glmAnalysisGUI gets the switch
    and every dialog's mrParamsDefault with it (the port dropped it: phase 2 both ways)."""
    from mrpytools.analysis.glmv2 import analysis as GA
    from mrpytools.mlab import cell_row
    g = view_get(er_view, "groupNum", "Concatenation")
    real = view_get
    sf = D._cell_list(real(er_view, "stimfile", 1, g))[0].copy(deep=False)
    main = D._task_list(sf.task)[0]                  # (task 1 is the experiment, 2 the fixation)
    sf.task = cell_row([cell_row([main[0], main[0]]), cell_row([main[0], main[0]])])

    def two_tasks(v, param, *args):
        return [sf] if str(param).lower() == "stimfile" else real(v, param, *args)
    monkeypatch.setattr(D, "view_get", two_tasks)
    real_stimvol = D.get_stimvol

    def first_phase(d, var, **k):       # (the stim volumes of the real stimfile's task 1)
        var = var.copy(deep=False)
        var.taskNum, var.phaseNum = 1.0, 1.0
        return real_stimvol(d, var, **k)
    monkeypatch.setattr(D, "get_stimvol", first_phase)
    params = MatStruct(groupName="Concatenation", scanNum=1.0,
                       scanParams=[MatStruct(taskNum=2.0, phaseNum=2.0, varname="location")])
    p = GA.glm_analysis(er_view, params, just_get_params=True, default_params=True, matlab=matlab)
    assert p is not None and _sp(p).taskNum == 2.0 and _sp(p).phaseNum == phase


@pytest.mark.session
def test_block_durations_go_through_get_stimvol(er_view, headless_ui, monkeypatch):
    """getStimvol takes GLM_v2's timing fields itself (analysis/stimvol.py): 'Block' durations
    pass the design dialog and Show Design draws them; dialogs._get_stimvol, which
    plot/roiconfidence.py imports, is an alias of it."""
    s = Script(headless_ui, [(GLM, {}), (HRF, {}), (SCAN, {}),
                             (DESIGN, {"stimDurationMode": "Block"}), (STATS, {})])
    p = D.glm_analysis_gui(er_view, group_name="Concatenation")
    s.done()
    assert _sp(p).stimDurationMode == "Block" and _sp(p).stimDuration is None
    info = s.info(DESIGN)
    row = _rows(info)["showDesign"]
    callback = row[row.index("callback") + 1]
    design, matrix = callback({**defaults_of(parse_params_info(info)), "stimDurationMode": "Block"})
    assert design.panels[0].traces and matrix.panels[0].image.data.shape[1] == 2
    seen = []
    monkeypatch.setattr(D, "get_stimvol", lambda d, var: seen.append(var) or d)
    assert D._get_stimvol("d", None, need_durations=False) == "d" and seen == [None]


def test_script_contrasts_given_as_python_lists(tmp_path, monkeypatch, headless_ui):
    """A script's contrasts given as Python lists -- rows of numbers, MATLAB's numeric matrix --
    are kept: MATLAB's isnumeric test in getGlmTestParamsGUI (meant for eventRelatedGlm's text
    contrasts 'None' / 'All', getGlmTestParamsGUI.m:19-22) took them as non-numeric and replaced
    them by eye(numberContrasts, numberEVs) without a word -- [[-1, 1]] tested the first EV
    alone, a third row of zeros was discarded. Arrays, lists and tuples give the same params;
    text, and ragged rows, keep MATLAB's rule."""
    import os
    from _session_factory import make_session
    from mrpytools.analysis.concat import concat_tseries
    from mrpytools.core.mlr import mlr
    from mrpytools.io import matfile
    from mrpytools.mlab import cell_row
    rng = np.random.default_rng(3)
    datas = [(1000 + rng.standard_normal((2, 2, 1, 41))).astype(np.float32) for _ in range(2)]
    root = str(tmp_path / "s")
    v = make_session(root, datas, junk=1, tr=1.5, monkeypatch=monkeypatch)
    monkeypatch.setattr(mlr, "disp", lambda m: None)
    try:
        os.makedirs(os.path.join(root, "Etc"))
        for s in (1, 2):
            matfile.savemat(os.path.join(root, "Etc", f"stim{s}.mat"),
                            {"stimvol": cell_row([np.arange(3.0, 34, 10.0).reshape(1, -1),
                                                  np.arange(8.0, 34, 10.0).reshape(1, -1)]),
                             "stimNames": cell_row(["A", "B"])})
            view_set(v, "curScan", s)
            view_set(v, "stimfilename", f"stim{s}.mat")
        concat_tseries(v, concat_tseries(v, just_get_params=True, default_params=True))
        view_set(v, "curGroup", 2)
        want = np.array([[-1.0, 1.0], [1.0, 1.0], [0.0, 2.0]])
        for given in (want, want.tolist(), tuple(tuple(r) for r in want.tolist()),
                      [[-1, 1], [1, 1], [0, 2]]):
            p = _defaults(v, params={"contrasts": given})
            np.testing.assert_array_equal(np.asarray(p.contrasts, float), want)
            assert float(p.numberContrasts) == 3 and isinstance(p.contrasts, np.ndarray)
        p = _defaults(v, params={"contrasts": [-1, 1]})                     # one row
        np.testing.assert_array_equal(np.asarray(p.contrasts, float), [[-1, 1]])
        # text and ragged rows: MATLAB's rule (eye(numberContrasts, numberEVs))
        assert D._numeric_sequence_as_matrix(MatStruct(contrasts=[[1, 0], [1]]), "contrasts") \
            .contrasts == [[1, 0], [1]]
        assert D._numeric_sequence_as_matrix(MatStruct(contrasts="all"), "contrasts") \
            .contrasts == "all"
    finally:
        close_session()


# ==============================================================================================
# scripts: MATLAB's silent rules said, the analysis' name, a scan's params (2026-12-06)
# ==============================================================================================
@pytest.fixture
def syn_view(tmp_path, monkeypatch):
    """A synthetic session (tests/_session_factory.py): two scans of 2 x 2 x 1 voxels and 40
    frames after a junk frame, stimvol stimfiles of three conditions A, B, C; the view on Raw,
    scan 1. ``mlr.disp``'s messages in ``syn_view.messages`` is not kept: see the tests."""
    import os
    from _session_factory import make_session
    from mrpytools.core.mlr import mlr
    from mrpytools.io import matfile
    from mrpytools.mlab import cell_row
    rng = np.random.default_rng(4)
    datas = [(1000 + rng.standard_normal((2, 2, 1, 41))).astype(np.float32) for _ in range(2)]
    root = str(tmp_path / "s")
    v = make_session(root, datas, junk=1, tr=1.5, monkeypatch=monkeypatch)
    monkeypatch.setattr(mlr, "disp", lambda m: None)
    os.makedirs(os.path.join(root, "Etc"))
    for s in (1, 2):
        matfile.savemat(os.path.join(root, "Etc", f"stim{s}.mat"),
                        {"stimvol": cell_row([np.arange(3.0, 34, 10.0).reshape(1, -1),
                                              np.arange(8.0, 34, 10.0).reshape(1, -1),
                                              np.arange(5.0, 34, 10.0).reshape(1, -1)]),
                         "stimNames": cell_row(["A", "B", "C"])})
        view_set(v, "curScan", s)
        view_set(v, "stimfilename", f"stim{s}.mat")
    view_set(v, "curScan", 1)
    yield v
    close_session()


def test_script_mode_says_when_matlabs_rules_replace_given_values(syn_view, headless_ui):
    """getGlmTestParamsGUI's rules for values that do not fit (MATLAB's, kept): contrasts that
    are not a matrix of numbers with a column per EV become eye(numberContrasts, numberEVs),
    restrictions whose number differs from numberFtests (or whose first matrix has another number
    of columns) empty matrices, which are discarded, componentsToTest of another length ones.
    In script mode each says so first (MATLAB: without a word); 'all' and values that fit say
    nothing; matlab=True keeps MATLAB's silence; a dialog shows the values instead."""
    from mrpytools.core.mlr import mlr
    v = syn_view
    mlr.warn = headless_ui.warn

    def run(params, **kw):
        n = len(headless_ui.warnings)
        p = D.glm_analysis_gui(v, params, default_params=True, scan_list=[1], **kw)
        return p, headless_ui.warnings[n:]

    p, said = run({"contrasts": [[1, 0, 0], [1]]})          # rows of different lengths
    np.testing.assert_array_equal(p.contrasts, np.eye(1, 3))
    assert said == ["(getGlmTestParamsGUI) params.contrasts is not a matrix of numbers (rows of "
                    "different lengths, or values that are not numbers): replaced by eye(1,3), "
                    "each of the first EVs alone (MATLAB's rule, getGlmTestParamsGUI.m:19-22). "
                    "Give a row of numbers per contrast with one column per EV (3 here)"]
    p, said = run({"contrasts": [[1, -1], [0, 1]]})
    np.testing.assert_array_equal(p.contrasts, np.eye(2, 3))
    assert said[0].startswith("(getGlmTestParamsGUI) params.contrasts has 2 columns for 3 EVs: "
                              "replaced by eye(2,3)")
    p, said = run({"contrasts": "None"})                    # eventRelatedGlm's text
    np.testing.assert_array_equal(p.contrasts, np.eye(1, 3))
    assert said[0].startswith("(getGlmTestParamsGUI) params.contrasts is text ('None'): "
                              "replaced by eye(1,3)")
    p, said = run({"contrasts": "all"})                     # MATLAB's own request: every EV
    np.testing.assert_array_equal(p.contrasts, np.eye(3))
    assert said == []
    # restrictions: a forgotten outer list (two one-row F-tests for numberFtests 1)
    p, said = run({"numberFtests": 1, "restrictions": [[1, -1, 0], [1, 1, -2]]})
    assert p.numberFtests == 0 and np.size(p.restrictions) == 0
    assert said == [
        "(getGlmTestParamsGUI) params.restrictions holds 2 F-tests but numberFtests is 1: "
        "replaced by 1 empty restriction matrix, which is discarded (MATLAB's rule, "
        "getGlmTestParamsGUI.m:40-46). params.restrictions holds one restriction matrix per "
        "F-test -- a list of matrices, a row per contrast tested; a 2-D numpy array alone is one "
        "F-test: one F-test of the rows [1, -1, 0] and [0, 1, -1] is [[[1, -1, 0], [0, 1, "
        "-1]]] --, and numberFtests says how many there are",
        "(getGlmTestParamsGUI) Discarding F-test with empty restriction matrix."]
    p, said = run({"restrictions": [np.eye(3)]})            # without numberFtests: 0
    assert p.numberFtests == 0 and len(said) == 1
    assert said[0].startswith("(getGlmTestParamsGUI) params.restrictions holds 1 F-test but "
                              "numberFtests is 0: the F-tests are dropped (MATLAB's rule")
    p, said = run({"numberFtests": 1, "restrictions": [[[1, -1]]]})
    assert said[0].startswith("(getGlmTestParamsGUI) params.restrictions has 2 columns in its "
                              "first matrix for 3 EVs: replaced by 1 empty restriction matrix")
    # restrictions that fit: one F-test as a list of rows in a list, or a 2-D array alone
    for given in ([[[1, -1, 0], [1, 1, -2]]], np.array([[1.0, -1, 0], [1, 1, -2]])):
        p, said = run({"numberFtests": 1, "restrictions": given})
        assert said == [] and p.numberFtests == 1 and p.restrictions.shape == (1, 1)
        np.testing.assert_array_equal(p.restrictions[0, 0], [[1, -1, 0], [1, 1, -2]])
    p, said = run({"componentsToTest": [1, 1]})             # one component (hrfDoubleGamma)
    np.testing.assert_array_equal(p.componentsToTest, [[1.0]])
    assert said == ["(getGlmTestParamsGUI) params.componentsToTest has 2 entries for the 1 "
                    "component of each EV (hrfDoubleGamma): replaced by ones(1,1), every "
                    "component tested (MATLAB's rule, getGlmTestParamsGUI.m:54-56)"]
    # matlab=True: MATLAB's silence (its own warnings only)
    p, said = run({"numberFtests": 1, "restrictions": [[1, -1, 0], [1, 1, -2]],
                   "contrasts": "None", "componentsToTest": [1, 1]}, matlab=True)
    assert said == ["(getGlmTestParamsGUI) Discarding F-test with empty restriction matrix."]
    # a dialog shows the values: nothing said
    s = Script(headless_ui, [(GLM, {}), (HRF, {}), (SCAN, {}), (DESIGN, {}), (STATS, {})])
    n = len(headless_ui.warnings)
    p = D.glm_analysis_gui(v, {"contrasts": [[1, -1]]}, scan_list=[1])
    s.done()
    np.testing.assert_array_equal(p.contrasts, np.eye(1, 3))
    assert headless_ui.warnings[n:] == []
    # a GUI session whose design dialog asks for no contrast and no F-test: the statistics menu
    # then answers with its defaults (glmAnalysisGUI.m:280) -- the user chose the numbers,
    # nothing said about the F-test the params held
    s = Script(headless_ui, [(GLM, {}), (HRF, {}), (SCAN, {}),
                             (DESIGN, {"numberContrasts": 0.0, "numberFtests": 0.0})])
    n = len(headless_ui.warnings)
    p = D.glm_analysis_gui(v, {"numberFtests": 1, "restrictions": [np.eye(3)]}, scan_list=[1])
    s.done()
    assert p.numberFtests == 0 and headless_ui.warnings[n:] == []


def test_a_name_that_cannot_be_saved_is_asked_again_in_the_dialog(syn_view, headless_ui):
    """FIX (the user's decision, 2026-12-06): the analysis dialog refuses a saveName that is not
    a MATLAB variable name -- a warning and the dialog again, with the name typed --, MATLAB's
    (matlab=True) does not (the driver refuses it before computing, analysis.py). A name given
    is kept; Recompute's save_name is the name to start from, unless matlab=True (MATLAB's
    replacement by the current analysis' name)."""
    from mrpytools.core.mlr import mlr
    v = syn_view
    mlr.warn = headless_ui.warn
    s = Script(headless_ui, [(GLM, {"saveName": "my GLM"}), (GLM, {"saveName": "myGLM"}),
                             (HRF, {}), (SCAN, {}), (DESIGN, {}), (STATS, {})])
    p = D.glm_analysis_gui(v, scan_list=[1])
    s.done()
    assert p.saveName == "myGLM"
    assert _rows(s.info(GLM, 0))["saveName"][1] == "GLM"
    assert _rows(s.info(GLM, 1))["saveName"][1] == "my GLM"
    assert headless_ui.warnings[-1] == (
        "(glmAnalysisGUI) The analysis cannot be saved under the name 'my GLM': it is not a "
        "MATLAB variable name -- the analysis is saved as <group>/<type>/<saveName>.mat holding "
        "a MATLAB variable of that name, so saveName must be a MATLAB variable name: a letter, "
        "then letters, digits or underscores, at most 63 characters")
    s = Script(headless_ui, [(GLM, {"saveName": "my GLM"}), (HRF, {}), (SCAN, {}), (DESIGN, {}),
                             (STATS, {})])
    assert D.glm_analysis_gui(v, scan_list=[1], matlab=True).saveName == "my GLM"
    s.done()
    del headless_ui.params_dialog                     # (the dialogs answer as without a GUI)
    given = {"saveName": "given"}
    assert D.glm_analysis_gui(v, given, default_params=True, scan_list=[1]).saveName == "given"
    assert D.glm_analysis_gui(v, given, default_params=True, scan_list=[1],
                              save_name="own").saveName == "own"
    assert D.glm_analysis_gui(v, given, default_params=True, scan_list=[1], save_name="own",
                              matlab=True).saveName == ""      # (no analysis in the view)
    assert D.glm_analysis_gui(v, {}, default_params=True, scan_list=[1],
                              matlab=True).saveName == "GLM"


def test_a_scan_params_entry_without_supersampling_mode_gets_automatic(tmp_path, monkeypatch,
                                                                        headless_ui):
    """convertOldGlmParams.m:63-65 gives every scan params entry without a supersamplingMode
    'Automatic' -- old analyses' params, and a script's partial entry (``"scanParams":
    [{"varname": "orientation"}]``) alike; kept, as MATLAB. For mgl stimfiles getStimvol then
    says '(getStimvol) off TR stim onset is not supported for mgl or afni files. Forcing stim on
    (sub)sample onset' and keeps supersampling 1; for event times off the TR grid the design is
    supersampled (here 3: onsets 0.5 s apart), a different model from the dialog's default
    'Set value' with 1. The default given in full in the entry -- "supersamplingMode": "Set
    value" with designSupersampling and estimationSupersampling 1 -- keeps it."""
    import os
    from _session_factory import make_session
    from _tutorial_data import write_mgl_stimfile
    from mrpytools.core.mlr import mlr
    from mrpytools.io import matfile
    from mrpytools.mlab import cell_row
    rng = np.random.default_rng(6)
    datas = [(1000 + rng.standard_normal((2, 2, 1, 41))).astype(np.float32) for _ in range(2)]
    root = str(tmp_path / "s")
    v = make_session(root, datas, junk=1, tr=1.5, monkeypatch=monkeypatch)
    messages = []
    monkeypatch.setattr(mlr, "disp", messages.append)
    off_grid = "(getStimvol) off TR stim onset is not supported for mgl or afni files. " \
               "Forcing stim on (sub)sample onset"
    try:
        os.makedirs(os.path.join(root, "Etc"))
        onsets = np.array([3.0, 9.0, 15.0, 21.0, 27.0, 33.0])
        write_mgl_stimfile(os.path.join(root, "Etc", "mgl1.mat"), onsets,
                           np.array([25.0, 50.0, 100.0, 25.0, 50.0, 100.0]),
                           np.array([0.0, 90.0, 0.0, 90.0, 0.0, 90.0]), 41,
                           "04-Dec-2026 15:02:11", "04-Dec-2026 15:03:13")
        matfile.savemat(os.path.join(root, "Etc", "times2.mat"),
                        {"mylog": MatStruct(stimtimes_s=cell_row([
                            np.array([[4.0, 19.0, 34.0]]), np.array([[11.0, 26.0, 41.0]])])),
                         "stimNames": cell_row(["A", "B"])})
        for s, name in ((1, "mgl1.mat"), (2, "times2.mat")):
            view_set(v, "curScan", s)
            view_set(v, "stimfilename", name)

        def sp_of(scan, entry):
            """The scan params' supersamplingMode, the design's supersampling (getStimvol's, as
            the driver's prepare stage makes the design) and the messages."""
            from mrpytools.analysis.glmv2 import analysis as GA
            del messages[:]
            given = None if entry is None else {"scanParams": [entry] if scan == 1
                                                else [None, entry]}
            p = D.glm_analysis_gui(v, given, default_params=True, scan_list=[scan])
            sp = p.scanParams.ravel(order="F")[scan - 1]
            job = GA.prepare_glm_analysis(v, p, save=False)
            designs.append(np.asarray(job.scans[0].d.scm, dtype=float))
            return sp.supersamplingMode, float(job.scans[0].d.designSupersampling), \
                list(messages)

        designs = []

        # mgl: 'Automatic' says so (per call of getStimvol) and stays at 1 -- the same design
        mode, ds, said = sp_of(1, {"varname": "orientation"})
        automatic = designs[-1]
        assert (mode, ds) == ("Automatic", 1.0) and off_grid in said
        assert said.count(off_grid) == 2                        # (the design dialog, the driver)
        assert sp_of(1, None)[:2] == ("Set value", 1.0) and off_grid not in sp_of(1, None)[2]
        # (the dialog's default given in full: getStimvol.m:209 reads estimationSupersampling
        # whenever the mode is 'Set value' -- without it MATLAB's getStimvol errors)
        set_value = {"supersamplingMode": "Set value", "designSupersampling": 1.0,
                     "estimationSupersampling": 1.0}
        mode, ds, said = sp_of(1, {"varname": "orientation", **set_value})
        assert (mode, ds) == ("Set value", 1.0) and off_grid not in said
        np.testing.assert_array_equal(designs[-1], automatic)
        # event times off the TR grid: 'Automatic' supersamples the design
        assert sp_of(2, None)[:2] == ("Set value", 1.0)
        assert sp_of(2, {"acquisitionDelay": 0.75})[:2] == ("Automatic", 3.0)
        assert sp_of(2, {"acquisitionDelay": 0.75, **set_value})[:2] == ("Set value", 1.0)
    finally:
        close_session()
