"""Tests for the analysis registry (plugins/registry.py) and the built-in registrations
(plugins/builtin.py): the Analysis menu, View/Modify Params & Recompute, the interrogator and
reconcile/merge function tables, and an analysis added by a plugin at run time without touching
the GUI. Qt-free; tests/test_gui.py checks the window's menu against the same description."""

import dataclasses
import importlib
import logging
import os
import sys

import pytest

from mrpytools.analysis import reconcile as rc
from mrpytools.core.mlr import mlr
from mrpytools.core.ui import UserInterface
from mrpytools.core.validate import isanalysis
from mrpytools.core.view import view_get, view_set
from mrpytools.edit import filesave as FS
from mrpytools.gui import logic as L
from mrpytools.io.matfile import MatStruct
from mrpytools.plot import interrogators as I
from mrpytools.plugins import registry as R
from mrpytools.plugins.registry import AnalysisType, MenuCommand

from test_interrogators import sess  # noqa: F401

# The Analysis menu: mrLoadRetGUI.fig's labels, order and separators -- the Motion Compensation
# submenu as MATLAB labels it (Full Motion Comp, Within Scans, Between Scans, Slice Time
# Correction (only), no separator) with GLM_v2Plugin.m:235's Apply MotionComp Transforms
# (analysis/applymotioncomp.py) --, GLM_v2's GLM analysis (v2) after mrLoadRet's GLM Analysis
# (both kept: the user's decision, 2026-11-28), no shortcuts.
# Rows are menu_outline's (depth, kind, label, enabled, shortcut).
OLD_ANALYSIS_MENU = [
    (0, "menu", "Motion Compensation", True, ""),
    (1, "item", "Full Motion Comp", True, ""),
    (1, "item", "Within Scans", True, ""),
    (1, "item", "Between Scans", True, ""),
    (1, "item", "Slice Time Correction (only)", True, ""),
    (1, "item", "Apply MotionComp Transforms", True, ""),
    (0, "item", "Average Time Series", True, ""),
    (0, "item", "Concatenate Time Series", True, ""),
    (0, "separator", "", True, ""),
    (0, "item", "Time Series Statistics", True, ""),
    (0, "item", "Correlation Analysis", True, ""),
    (0, "item", "Event Related Analysis", True, ""),
    (0, "item", "GLM Analysis", True, ""),
    (0, "item", "GLM analysis (v2)", True, ""),
    (0, "separator", "", True, ""),
    (0, "item", "View/Modify Params & Recompute", True, ""),
]

# label -> (module, function the item ran, the name in its status-bar message, wait cursor),
# as the old _ANALYSES table, _analysis_command, _cor_anal, _event_related and
# _event_related_glm had them
OLD_ITEMS = {
    "Full Motion Comp": ("motioncomp", "motion_comp", "Motion compensation", True),
    "Within Scans": ("motioncomp", "motion_comp_within_scan", "Within-scan motion compensation",
                     True),
    "Between Scans": ("motioncomp", "motion_comp_between_scans",
                      "Between-scan motion compensation", True),
    "Slice Time Correction (only)": ("motioncomp", "slice_time_correct", "Slice time correction",
                                     True),
    "Average Time Series": ("average", "average_tseries", "Average time series", True),
    "Concatenate Time Series": ("concat", "concat_tseries", "Concatenate time series", True),
    "Time Series Statistics": ("tsstats", "time_series_stats", "Time series statistics", True),
    "Correlation Analysis": ("coranal", "cor_anal", "Correlation analysis", False),
    "Event Related Analysis": ("eventrelated", "event_related", "Event related analysis", False),
    "GLM Analysis": ("glm", "event_related_glm", "GLM analysis", False),
}

_run = lambda v: None  # noqa: E731


def _items(nodes, out=None):
    out = {} if out is None else out
    for n in nodes:
        if n.is_menu:
            _items(n.children, out)
        else:
            out.setdefault(n.label, n)
    return out


def _install(v, **fields):
    """Install an analysis struct (newAnalysis) with these fields; it becomes the current one."""
    view_set(v, "newAnalysis", isanalysis(MatStruct(groupName="Raw", **fields))[1])


def _lazy_plot(*args, **kwargs):
    return "lazy"


# ------------------------------------------------------------------------------ built-ins
def test_builtin_analysis_menu_is_the_old_one():
    assert R.menu_outline(R.menu_description()) == OLD_ANALYSIS_MENU
    assert R.menu_description() == R.menu_description("/Analysis")


def test_builtin_items_run_the_old_functions(monkeypatch):
    items = _items(R.menu_description())
    for label, (module, fn, title, wait) in OLD_ITEMS.items():
        calls = []
        monkeypatch.setattr(importlib.import_module("mrpytools.analysis." + module), fn,
                            lambda v, _c=calls: _c.append(v) or "params")
        e = R.menu_entry(items[label].name)
        assert e.call("view") == "params" and calls == ["view"], label   # looked up when run
        assert e.title == title and e.wait_cursor is wait, label
        assert e.done_text("params") == f"{title} done" and e.done_text(None) is None, label
    # GLM_v2's glmAnalysis: its driver, given the GUI's job runner (background)
    from mrpytools.analysis.glmv2 import analysis as GA
    glm = R.entry_by_label("GLM analysis (v2)")
    assert R.resolve(glm.run) is GA.glm_analysis and glm.background
    assert glm.done_text("params") == "GLM analysis (v2) done"
    # GLM_v2's Apply MotionComp Transforms: its driver, given the GUI's job runner (background)
    from mrpytools.analysis import applymotioncomp as AMC
    calls = []
    monkeypatch.setattr(AMC, "apply_motion_comp_transform",
                        lambda v, **k: calls.append((v, k)) or "params")
    e = R.entry_by_label("Apply MotionComp Transforms")
    assert e.call("view", runner="r") == "params" and calls == [("view", {"runner": "r"})]
    assert e.background and e.title == "Apply motion compensation transforms"
    assert e.done_text("params") == "Apply motion compensation transforms done"
    assert R.menu_entry("applyMotionCompTransform").path == \
        "/Analysis/Motion Compensation/Apply MotionComp Transforms"
    assert R.entry_by_path("/Analysis/View/Modify Params & Recompute").name == "recomputeAnalysis"


def test_builtin_registrations_resolve_and_name_existing_hooks():
    assert R.check_registry() == []
    assert [(a.name, a.types, a.gui_function, a.reconcile_function, a.merge_function,
             a.default_interrogator) for a in R.analysis_types()] == [
        ("timeSeriesStats", ("timeSeriesStats",), "timeSeriesStatsGUI", "defaultReconcileParams",
         "defaultMergeParams", "timeSeriesStatsPlot"),
        ("corAnal", ("corAnal",), "corAnalGUI", "corAnalReconcileParams", "corAnalMergeParams",
         "corAnalPlot"),
        ("eventRelated", ("erAnal",), "eventRelatedGUI", "defaultReconcileParams",
         "defaultMergeParams", "eventRelatedPlot"),
        ("eventRelatedGlm", ("glmAnal", "glmcAnal"), "eventRelatedGlmGUI",
         "defaultReconcileParams", "defaultMergeParams", "glmContrastPlot"),
        ("glmAnalysis", ("glmAnalStats", "glmAnal", "deconvAnal"), "glmAnalysisGUI",
         "defaultReconcileParams", "defaultMergeParams", "glmPlot")]
    for a in R.analysis_types():
        if a.ui_dialog is not None:          # the mlr.ui hook the driver reads exists
            assert hasattr(UserInterface, a.ui_dialog) and getattr(mlr, a.ui_dialog) is None


def test_old_tables_are_views_onto_the_registry():
    assert I.INTERROGATORS is R.INTERROGATORS and rc.RECONCILE_FUNCTIONS is R.FUNCTIONS
    assert L.interrogator_choices() == ["timecoursePlot", "makeFlat", "searchForVoxel",
                                        "corAnalPlot", "timeSeriesStatsPlot",
                                        "eventRelatedPlot", "glmContrastPlot",
                                        # concatTSeries' projectionAnal (an mrDispOverlay analysis)
                                        "projectOutMeanVectorPlot",
                                        # GLM_v2's interrogatorFunctions, in dir's order
                                        "computeImageSNR", "computeTemporalSNR", "dummy",
                                        "findMaxRoi", "getMaxRoiHrf",
                                        "getOverlayFromGlmAnalysis", "roiBaseOverlayPlot",
                                        "roiHistogram", "roisConfidenceInterval",
                                        # glmAnalysis' own
                                        "glmPlot"]
    assert I.find_interrogator("glmContrastPlot") is I.glm_contrast_plot
    assert I.INTERROGATORS["timecoursePlot"] is I.time_course_plot
    builtins = {"defaultReconcileParams": rc.default_reconcile_params,
                "defaultMergeParams": rc.default_merge_params,
                "corAnalReconcileParams": rc.coranal_reconcile_params,
                "corAnalMergeParams": rc.coranal_merge_params}
    funcs = dict(rc.RECONCILE_FUNCTIONS)
    assert {k: funcs.get(k) for k in builtins} == builtins
    # modules register their own at import: edit/combinebase.py's dummyAnalysisReconcileParams
    # is there once anything imported it -- a whole run imports it while collecting
    # test_combine_basespace.py (his Mac's single-process run of 2026-12-06; the sandbox's runs
    # in parts never had both files in one process)
    assert set(funcs) - set(builtins) <= {"dummyAnalysisReconcileParams"}, sorted(funcs)
    # register_function replaces as it always did; the dict operations still work
    f, g = (lambda *a: ("f", None)), (lambda *a: ("g", None))
    rc.register_function("myMerge", f)
    rc.register_function("myMerge", g)
    assert R.get_function("myMerge") is g and rc.feval("myMerge", "G", 1)[0] == "g"
    del rc.RECONCILE_FUNCTIONS["myMerge"]
    assert not rc.has_function("myMerge") and R.get_function("myMerge") is None
    I.INTERROGATORS["extraPlot"] = _lazy_plot
    assert L.interrogator_choices()[-1] == "extraPlot"
    assert L.check_interrogator("extraPlot", "corAnalPlot") == "extraPlot"
    assert I.INTERROGATORS.pop("extraPlot") is _lazy_plot and "extraPlot" not in I.INTERROGATORS


def test_function_references_are_looked_up_when_used(monkeypatch):
    ref = f"{__name__}:_lazy_plot"                    # this module, as pytest imported it
    R.register_interrogator("lazyPlot", ref)
    assert "lazyPlot" in R.INTERROGATORS and R.INTERROGATORS.ref("lazyPlot") == ref
    assert I.find_interrogator(" lazyPlot ") is _lazy_plot
    monkeypatch.setattr(sys.modules[__name__], "_lazy_plot", lambda *a, **k: "patched")
    assert I.find_interrogator("lazyPlot")() == "patched"
    R.register_interrogator("lazyPlot", ref)                              # the same: no error
    R.register_interrogator("brokenPlot", f"{__name__}:no_such_function")
    assert any("brokenPlot" in p for p in R.check_registry())
    with pytest.raises(AttributeError):
        I.find_interrogator("brokenPlot")                                 # fails loudly


# -------------------------------------------------------------- View/Modify Params & Recompute
def test_recompute_finds_the_analysis_by_its_gui_function(sess, monkeypatch):  # noqa: F811
    v, _ = sess
    calls = []
    monkeypatch.setattr(importlib.import_module("mrpytools.analysis.coranal"), "cor_anal",
                        lambda v: calls.append("corAnal") or "params")
    monkeypatch.setattr(importlib.import_module("mrpytools.analysis.glmv2.analysis"),
                        "recompute_glm_analysis",
                        lambda v, a, **k: calls.append(("glmv2", a.guiFunction)))   # cancelled
    out = R.recompute_analysis(v)          # the fixture's corAnal has no guiFunction: its type
    assert out.analysis_type is R.analysis_type("corAnal") and out.result == "params"
    assert calls == ["corAnal"] and R.recompute_done(out) == "Correlation analysis done"
    # GLM_v2's Recompute (GLM_v2Plugin.m:633-637) takes over eventRelatedGlm's analyses
    _install(v, name="glmc", type="glmcAnal", guiFunction="eventRelatedGlmGUI")
    out = R.recompute_analysis(v)
    assert out.analysis_type is R.analysis_type("glmAnalysis")
    assert calls[-1] == ("glmv2", "eventRelatedGlmGUI") and out.result is None
    assert R.recompute_done(out) is None
    # GLM_v2 makes 'glmAnal' analyses too, with its own guiFunction: recomputed as GLM_v2's
    _install(v, name="v2", type="glmAnal", guiFunction="glmAnalysisGUI")
    R.recompute_analysis(v)
    assert calls[-1] == ("glmv2", "glmAnalysisGUI")
    _install(v, name="other", type="glmAnal", guiFunction="otherGlmGUI")
    with pytest.raises(RuntimeError, match="'glmAnal' analyses made by otherGlmGUI is not "
                                           "available"):
        R.recompute_analysis(v)
    _install(v, name="prf", type="pRFAnal", guiFunction="pRFGUI")
    with pytest.raises(RuntimeError) as e:
        R.recompute_analysis(v)
    assert str(e.value) == ("Recomputing 'pRFAnal' analyses is not available (only corAnal, "
                            "erAnal, glmAnal and glmAnalStats are ported)")
    _install(v, name="ts", type="timeSeriesStats", guiFunction="timeSeriesStatsGUI")
    with pytest.raises(RuntimeError, match="Recomputing 'timeSeriesStats' analyses is not "):
        R.recompute_analysis(v)
    while view_get(v, "numberofAnalyses"):
        view_set(v, "deleteAnalysis", 1)
    with pytest.raises(RuntimeError, match="No current analysis"):
        R.recompute_analysis(v)
    assert calls == ["corAnal", ("glmv2", "eventRelatedGlmGUI"), ("glmv2", "glmAnalysisGUI")]


# ------------------------------------------------------------------ a plugin, end to end
FAKE_PLUGIN = '''
"""A plugin for tests/test_plugins.py: one registration, nothing else."""
from mrpytools.plugins import AnalysisType, register_analysis

CALLS = []


def fake_analysis(v, params=None):
    CALLS.append(("run", v, params))
    return "fake params"


def fake_plot(v, overlay_num, scan, x, y, z, roi=None, shift_down=False):
    CALLS.append(("plot", x, y, z))
    return "a figure"


def fake_merge_params(group_name, old_params, new_params, old_data=None, new_data=None):
    CALLS.append(("merge", group_name))
    merged = new_params.copy(deep=False)
    merged.fakeMerged = 1.0
    return merged, new_data


register_analysis(AnalysisType(
    name="fakeAnalysis", type="fakeAnal", label="Fake Analysis",
    after="/Analysis/Correlation Analysis", run=fake_analysis, gui_function="fakeAnalysisGUI",
    merge_function="fakeMergeParams", functions={"fakeMergeParams": fake_merge_params},
    interrogators={"fakePlot": fake_plot}))
'''


def test_a_plugin_analysis_is_one_registration(sess, tmp_path, monkeypatch):  # noqa: F811
    """A plugin module registers an analysis; without any change to the GUI code it appears in
    the Analysis menu, View/Modify Params & Recompute runs it, its interrogator is found and
    File > Analysis > Save's Merge calls its merge function through feval."""
    import mrpytools.plugins as P
    v, _ = sess
    (tmp_path / "plugins").mkdir()
    (tmp_path / "plugins" / "fake_test_plugin.py").write_text(FAKE_PLUGIN)
    monkeypatch.setattr(P, "__path__", list(P.__path__) + [str(tmp_path / "plugins")])
    importlib.invalidate_caches()
    try:
        (plugin,) = R.load_plugins(["fake_test_plugin"])
        assert R.load_plugins("fake_test_plugin") == [plugin]       # imported once
        # the menu: right after Correlation Analysis, enabled
        assert R.menu_outline(R.menu_description()) == (
            OLD_ANALYSIS_MENU[:11] + [(0, "item", "Fake Analysis", True, "")]
            + OLD_ANALYSIS_MENU[11:])
        assert R.entry_enabled("fakeAnalysis", v)
        # View/Modify Params & Recompute on an analysis it made
        _install(v, name="fake", type="fakeAnal", function="fakeAnalysis",
                 guiFunction="fakeAnalysisGUI", mergeFunction="fakeMergeParams",
                 params=MatStruct(x=1.0))
        out = R.recompute_analysis(v)
        assert out.result == "fake params" and plugin.CALLS[-1] == ("run", v, None)
        assert R.recompute_done(out) == "Fake Analysis done"
        assert R.check_analysis_struct(view_get(v, "analysis")) == []
        # its interrogator
        assert I.find_interrogator("fakePlot") is plugin.fake_plot
        assert L.interrogator_choices()[-1] == "fakePlot"
        assert I.run_interrogator(v, "fakePlot", [2, 3, 1]) == "a figure"
        # its merge function: feval, and saving with Merge (which refuses unknown ones)
        assert rc.has_function("fakeMergeParams")
        merged, data = rc.feval("fakeMergeParams", "Raw", MatStruct(a=1.0), MatStruct(b=2.0),
                                None, "new data")
        assert merged.fakeMerged == 1.0 and merged.b == 2.0 and data == "new data"
        monkeypatch.setattr(mlr, "warn", lambda m: None)
        path = FS.save_analysis(v)
        assert FS.save_analysis(v, method="Merge") == path
        assert view_get(v, "analysisParams").fakeMerged == 1.0
        assert plugin.CALLS[-1] == ("merge", "Raw")
    finally:
        sys.modules.pop("mrpytools.plugins.fake_test_plugin", None)
        vars(P).pop("fake_test_plugin", None)


def test_load_plugins_errors():
    with pytest.raises(ImportError, match="there is no plugin 'noSuchPlugin'"):
        R.load_plugins(["noSuchPlugin"])
    with pytest.raises(ValueError, match="not a plugin name"):
        R.load_plugins(["../elsewhere"])
    assert R.load_plugins("builtin, registry") == [sys.modules["mrpytools.plugins.builtin"],
                                                   sys.modules["mrpytools.plugins.registry"]]


# --------------------------------------------------------------------- menu and registration
def test_menu_placement(caplog):
    R.register_command(MenuCommand(name="first", label="First", run=_run, after="/Analysis/"))
    R.register_command(MenuCommand(name="a1", label="After Average 1", run=_run,
                                   after="/Analysis/Average Time Series"))
    R.register_command(MenuCommand(name="a2", label="After Average 2", run=_run,
                                   after="/Analysis/Average Time Series", separator=True))
    R.register_command(MenuCommand(name="inMC", label="In Motion Comp", run=_run,
                                   menu="/Analysis/Motion Compensation",
                                   after="/Analysis/Motion Compensation/Within Scans"))
    R.register_command(MenuCommand(name="tool", label="Tool", run=_run,
                                   menu="/Analysis/Plugin Tools", shortcut="Ctrl+Alt+P"))
    R.register_command(MenuCommand(name="lost", label="Lost", run=_run,
                                   after="/Analysis/Nothing Here"))
    with caplog.at_level(logging.WARNING, logger="mrpytools.plugins"):
        desc = R.menu_description()
    assert "no item /Analysis/Nothing Here" in caplog.text
    assert [n.label for n in desc] == [
        "First", "Motion Compensation", "Average Time Series", "After Average 1",
        "After Average 2", "Concatenate Time Series", "Time Series Statistics",
        "Correlation Analysis", "Event Related Analysis", "GLM Analysis", "GLM analysis (v2)",
        "View/Modify Params & Recompute", "Plugin Tools", "Lost"]
    assert desc[4].separator and desc[12].is_menu and desc[12].children[0].shortcut == "Ctrl+Alt+P"
    assert [c.label for c in desc[1].children] == [
        "Full Motion Comp", "Within Scans", "In Motion Comp", "Between Scans",
        "Slice Time Correction (only)", "Apply MotionComp Transforms"]
    assert (1, "item", "Tool", True, "Ctrl+Alt+P") in R.menu_outline(desc)


def test_placeholder_is_replaced_in_place():
    """(No built-in placeholder is left since Edit Stimfile and View in mlrVol were ported: the
    test makes its own.)"""
    R.register_command(MenuCommand(name="laterItem", label="Later Item", menu="/Edit/Scan"))
    assert not R.entry_enabled("laterItem")
    before = R.menu_outline(R.menu_description("/Edit/Scan"))
    cmd = R.register_command(MenuCommand(name="laterItem", label="Later Item",
                                         menu="/Edit/Scan", run=lambda v: "ok"))
    assert R.menu_outline(R.menu_description("/Edit/Scan")) == [
        (d, k, label, True if label == "Later Item" else on, s)
        for d, k, label, on, s in before]
    assert R.menu_entry("laterItem") is cmd and R.entry_enabled("laterItem")


def test_conflicting_registrations_are_refused():
    before = R.snapshot()
    with pytest.raises(ValueError, match="'corAnal' is already registered"):
        R.register_command(MenuCommand(name="corAnal", label="Other", run=_run))
    with pytest.raises(ValueError, match="already registered as 'corAnal'"):
        R.register_command(MenuCommand(name="x", label="Correlation Analysis", run=_run))
    with pytest.raises(ValueError, match="guiFunction 'corAnalGUI'"):
        R.register_analysis(AnalysisType(name="x", type="x", label="X", run=_run,
                                         gui_function="corAnalGUI"))
    with pytest.raises(ValueError, match="interrogator 'corAnalPlot' is already registered"):
        R.register_analysis(AnalysisType(name="x", type="x", label="X", run=_run,
                                         interrogators={"corAnalPlot": _run}))
    with pytest.raises(ValueError, match="only items of /Analysis, /Plots"):
        R.register_command(MenuCommand(name="x", label="X", run=_run, menu="/View"))
    with pytest.raises(ValueError, match="the window builds '/Edit/ROI' itself"):
        R.register_command(MenuCommand(name="x", label="X", run=_run, menu="/Edit/ROI"))
    with pytest.raises(ValueError, match="is a menu of the window"):
        R.register_command(MenuCommand(name="x", label="Group", run=_run, menu="/Edit"))
    with pytest.raises(ValueError, match="'/Edit/Scan' is a submenu"):
        R.register_command(MenuCommand(name="x", label="Scan", run=_run, menu="/Edit"))
    with pytest.raises(ValueError, match="only items of"):
        R.register_command(MenuCommand(name="x", label="X", run=_run, menu="/File"))
    with pytest.raises(ValueError, match="not a submenu"):
        R.register_command(MenuCommand(name="x", label="X", run=_run,
                                       menu="/Analysis/GLM Analysis"))
    with pytest.raises(ValueError, match="is a submenu"):
        R.register_command(MenuCommand(name="x", label="Motion Compensation", run=_run))
    with pytest.raises(ValueError, match="already registered"):
        R.register_function("corAnalMergeParams", _run)
    with pytest.raises(ValueError, match="not a function name"):
        R.register_interrogator("not a name", _run)
    with pytest.raises(TypeError):
        R.register_analysis(MenuCommand(name="x", label="X", run=_run))
    assert R.snapshot() == before            # refused registrations change nothing
    # replace=True takes the old entry's place
    R.register_command(MenuCommand(name="averageTSeries", label="Average Time Series", run=_run,
                                   title="Mine"), replace=True)
    assert R.menu_outline(R.menu_description()) == OLD_ANALYSIS_MENU
    assert R.menu_entry("averageTSeries").title == "Mine"
    R.restore(before)
    assert R.menu_entry("averageTSeries").title == "Average time series"


def test_records_check_their_fields():
    with pytest.raises(TypeError):
        MenuCommand(name="x", label="X", run="not a reference")
    with pytest.raises(ValueError):
        MenuCommand(name="x", label="X", menu="Analysis")
    with pytest.raises(ValueError):
        MenuCommand(name="", label="X")
    with pytest.raises(ValueError):
        AnalysisType(name="x", type="x", label="X")                      # no driver
    with pytest.raises(ValueError):
        AnalysisType(name="x", type="x", label="X", run="m:f", interrogators={"a b": "m:f"})
    at = AnalysisType(name="x", type="t", other_types="u", label="X/Y", run="pkg.mod:f",
                      interrogators=["aPlot", "bPlot"])
    assert at.types == ("t", "u") and at.default_interrogator == "aPlot" and at.title == "X/Y"
    assert at.path == "/Analysis/X/Y" and dict(at.interrogators) == {"aPlot": None, "bPlot": None}
    assert at.recompute is True and at.prepare is at.compute is at.install is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        at.label = "Z"
    assert dataclasses.replace(at, label="Z").path == "/Analysis/Z"


def test_enable_if_rules():
    R.register_command(MenuCommand(name="needsView", label="Needs View", run=_run,
                                   enable_if=lambda v: v is not None))
    R.register_command(MenuCommand(name="broken", label="Broken", run=_run,
                                   enable_if=lambda v: 1 / 0))
    assert not R.entry_enabled("needsView", None) and R.entry_enabled("needsView", "a view")
    assert R.entry_enabled("broken", "a view")             # a failing rule leaves it enabled
    R.register_command(MenuCommand(name="placeholder", label="Placeholder"))   # (run=None)
    assert not R.entry_enabled("placeholder") and not R.entry_enabled("noSuchEntry")
    rows = R.menu_outline(R.menu_description())
    assert (0, "item", "Needs View", True, "") in rows   # the static description: enabled


# ------------------------------------------------------------- the other registry menus
# mrLoadRetGUI.fig's labels and order, with mrOpenWindow's, DefaultPlugin's and GLM_v2Plugin's
# changes (3D Viewer, Export for Analysis, Export Images, Copy scan(s)..., Unlink Stimfile, the
# Link Stimfile separator, Select Plugins). Rows are menu_outline's; disabled = not ported yet.
REGISTRY_OUTLINES = {
    "/Plots": [
        (0, "menu", "Mean Time Series", True, ""),
        (1, "item", "Current ROI, Current Scan", True, ""),
        (1, "item", "Current ROI, Select Scan", True, ""),
        (1, "item", "Current ROI, All Scans", True, ""),
        (1, "item", "All ROIs, Current Scan", True, ""),
        (1, "item", "All ROIs, Select Scan", True, ""),
        (1, "item", "All ROIs, All Scans", True, ""),
        (0, "menu", "Mean Fourier Amp", True, ""),
        (1, "item", "Current ROI, Current Scan", True, ""),
        (1, "item", "Current ROIs, Select Scans", True, ""),
        (1, "item", "Current ROI, All Scans", True, ""),
        (1, "item", "All ROIs, Current Scan", True, ""),
        (1, "item", "All ROIs, Select Scans", True, ""),
        (1, "item", "All ROIs, All Scans", True, ""),
        (0, "item", "Motion Correction Matrices", True, ""),
        (0, "item", "Display EPI Images", True, ""),
        (0, "item", "Spike detection", True, ""),
        (0, "item", "Flat Viewer", True, ""),
        (0, "item", "3D Viewer", True, ""),
        (0, "menu", "Calculate Distance", True, ""),
        (1, "item", "Calculate Distance (segments)", True, "")],
    "/Overlays": [(0, "item", "Combine/Transform Overlays", True, "")],
    "/File/Import": [(0, "item", "Group", True, ""), (0, "item", "Time Series", True, ""),
                     (0, "item", "Overlay", True, "")],
    "/File/Export": [(0, "item", "Export for Analysis", True, ""),
                     (0, "item", "Anatomy", True, ""), (0, "item", "Time Series", True, ""),
                     (0, "item", "Overlay", True, ""), (0, "item", "ROI", True, ""),
                     (0, "item", "Export Images", True, "")],
    "/Edit/Scan": [
        (0, "item", "Add Scan", True, ""), (0, "item", "Copy scan(s)...", True, ""),
        (0, "item", "Paste Scan", True, ""), (0, "item", "Delete Scan", True, ""),
        (0, "menu", "Transforms", True, ""), (1, "item", "sform", True, ""),
        (1, "item", "scan2base", True, ""),
        (0, "separator", "", True, ""), (0, "item", "Link Stimfile", True, ""),
        (0, "item", "Unlink Stimfile", True, ""), (0, "item", "Set Stimfiles...", True, ""),
        (0, "item", "Edit Stimfile", True, ""),
        (0, "separator", "", True, ""), (0, "item", "View in mlrVol", True, ""),
        (0, "separator", "", True, ""), (0, "item", "Dicom Info", True, "Ctrl+D"),
        (0, "item", "Info", True, "Ctrl+I")],
    "/Edit": [(0, "separator", "", True, ""), (0, "item", "Select Plugins", True, "")],
    # mrLoadRetGUI.fig's items of these sections, mrOpenWindow.m:96's Export surface, and
    # mrPyTools' own Import FreeSurfer subject... (the window's Load / Save items around them)
    "/File/Base anatomy": [
        (0, "item", "Use current scan", True, ""), (0, "separator", "", True, ""),
        (0, "item", "Export surface", True, ""), (0, "separator", "", True, ""),
        (0, "item", "Import flat", True, ""), (0, "item", "Import surface", True, ""),
        (0, "item", "Import FreeSurfer subject...", True, "")],
    "/File/ROI": [(0, "item", "Load from volume directory", True, ""),
                  (0, "separator", "", True, ""), (0, "item", "Import", True, "")],
    # GLM_v2Plugin.m:265's Transform, after the window's Combine
    "/ROI": [(0, "item", "Transform", True, "")],
}


def test_builtin_registry_menus_are_matlabs():
    assert set(REGISTRY_OUTLINES) | {"/Analysis"} == set(R.REGISTRY_MENUS)
    for menu, rows in REGISTRY_OUTLINES.items():
        assert R.menu_outline(R.menu_description(menu)) == rows, menu
    # every built-in entry is in exactly one registry menu
    names = [e.name for m in R.REGISTRY_MENUS for e in R.menu_entries(m)]
    assert sorted(names) == sorted(e.name for e in R.commands() + R.analysis_types())
    assert R.check_registry() == []


def test_registry_menu_sections():
    assert R.menu_section("/Edit/Scan/Transforms") == "/Edit/Scan"
    assert R.menu_section("/Plots/Mean Time Series") == "/Plots"
    assert R.menu_section("/Edit") == "/Edit" and R.menu_section("/Edit/My Tools") == "/Edit"
    assert R.menu_section("/Edit/ROI") is None and R.menu_section("/View") is None
    assert R.menu_section("/File") is None and R.menu_section("/File/Export") == "/File/Export"
    assert R.menu_section("/File/Base anatomy") == "/File/Base anatomy"
    assert R.menu_section("/File/ROI") == "/File/ROI" and R.menu_section("/File/Analysis") is None
    # the ROI menu's section: its window-built submenus (the drawing tools, Restrict, Remove,
    # Convert, Show) take no registration
    assert R.menu_section("/ROI") == "/ROI" and R.menu_section("/ROI/My Tools") == "/ROI"
    for sub in ("Create", "Add", "Subtract", "Restrict", "Remove", "Convert", "Show"):
        assert R.menu_section(f"/ROI/{sub}") is None, sub
        with pytest.raises(ValueError, match=f"the window builds '/ROI/{sub}' itself"):
            R.register_command(MenuCommand(name="x", label="X", run=_run, menu=f"/ROI/{sub}"))
        with pytest.raises(ValueError, match="is a menu of the window"):
            R.register_command(MenuCommand(name="x", label=sub, run=_run, menu="/ROI"))
    assert [e.name for e in R.menu_entries("/ROI")] == ["transformRoiMenuItem"]
    R.register_command(MenuCommand(name="myRoiTool", label="My ROI Tool", menu="/ROI", run=_run))
    assert [n.label for n in R.menu_description("/ROI")] == ["Transform", "My ROI Tool"]
    assert [e.name for e in R.menu_entries("/Edit")] == ["selectPluginMenuItem"]
    assert "infoScanMenuItem" in [e.name for e in R.menu_entries("/Edit/Scan")]
    # a plugin's items: in the /Edit section after Select Plugins, in a submenu of Edit > Scan,
    # and a new submenu at the end of the Plots menu
    R.register_command(MenuCommand(name="myEdit", label="My Edit", menu="/Edit", run=_run))
    R.register_command(MenuCommand(name="myXform", label="qform", run=_run,
                                   menu="/Edit/Scan/Transforms",
                                   after="/Edit/Scan/Transforms/sform"))
    R.register_command(MenuCommand(name="myPlot", label="My Plot", menu="/Plots/My Plots",
                                   run=_run))
    assert [n.label for n in R.menu_description("/Edit")] == ["Select Plugins", "My Edit"]
    xf = next(n for n in R.menu_description("/Edit/Scan") if n.label == "Transforms")
    assert [c.label for c in xf.children] == ["sform", "qform", "scan2base"]
    assert R.menu_description("/Plots")[-1].label == "My Plots"
    assert "myXform" not in [e.name for e in R.menu_entries("/Edit")]


def test_a_placeholder_of_another_menu_is_replaced_in_place():
    """A placeholder in /Edit/Scan (as Edit Stimfile and View in mlrVol were until their ports):
    a later port (or a plugin) registers the same name or menu path, and the item is enabled
    where it was."""
    R.register_command(MenuCommand(name="aPlaceholderMenuItem", label="A placeholder",
                                   menu="/Edit/Scan", after="/Edit/Scan/Unlink Stimfile"))
    R.register_command(MenuCommand(name="bPlaceholderMenuItem", label="B placeholder",
                                   menu="/Edit/Scan", separator=True,
                                   after="/Edit/Scan/A placeholder"))
    before = R.menu_outline(R.menu_description("/Edit/Scan"))
    R.register_command(MenuCommand(name="aPlaceholderMenuItem", label="A placeholder",
                                   menu="/Edit/Scan", after="/Edit/Scan/Unlink Stimfile",
                                   run=_run))                                       # by name
    after = R.menu_outline(R.menu_description("/Edit/Scan"))
    i = before.index((0, "item", "A placeholder", False, ""))
    assert after[i] == (0, "item", "A placeholder", True, "") and \
        after[:i] + after[i + 1:] == before[:i] + before[i + 1:]
    before = R.menu_outline(R.menu_description("/Edit/Scan"))
    R.register_command(MenuCommand(name="bByPath", label="B placeholder", menu="/Edit/Scan",
                                   separator=True, after="/Edit/Scan/A placeholder",
                                   run=_run))                                       # by path
    after = R.menu_outline(R.menu_description("/Edit/Scan"))
    i = before.index((0, "item", "B placeholder", False, ""))
    assert after[i] == (0, "item", "B placeholder", True, "") and \
        after[:i] + after[i + 1:] == before[:i] + before[i + 1:]
    assert R.menu_entry("bPlaceholderMenuItem") is None
    # the idiom that keeps a placeholder's rules (Flat Viewer: enabling and label by base type)
    fv = R.register_command(dataclasses.replace(R.menu_entry("flatViewerMenuItem"), run=_run),
                            replace=True)
    assert fv.enable_if is not None and fv.label_for is not None and fv.run is _run


def test_file_base_anatomy_and_roi_sections(monkeypatch):
    """File > Base anatomy's imports run edit/surfaces.py's commands with the view (looked up when
    run) and name the new base in the status bar, as the window's _import_command did; Use
    current scan, Export surface and File > ROI's two items run their ports (edit/baseanatomy.py,
    roi/ops.py, roi/importold.py), Export surface only for a surface base; a plugin's item put
    after Import surface (mlrAnatomy's Make plane) comes after mrPyTools' own Import FreeSurfer
    subject..., at the end of the imports."""
    from mrpytools.edit import surfaces as SURF
    for name, fn in (("importFlatMenuItem", "import_flat"),
                     ("importSurfaceMenuItem", "import_surface"),
                     ("importFreeSurferMenuItem", "import_freesurfer")):
        calls = []
        monkeypatch.setattr(SURF, fn, lambda v, *a, _c=calls: _c.append(v) or MatStruct(name="b1"))
        e = R.menu_entry(name)
        out = e.call("view")
        assert calls == ["view"] and e.done_text(out) == "Imported base anatomy: b1", name
        assert e.done_text(None) is None and not e.concurrent and R.entry_enabled(e, None), name
    from mrpytools.edit import baseanatomy as BA
    from mrpytools.roi import importold as IO
    from mrpytools.roi import ops as ROPS
    for name, module, fn, result, text in (
            ("useCurrentScanMenuItem", BA, "use_current_scan", "tseries-1",
             "Loaded the current scan as base anatomy tseries-1"),
            ("mlrExportSurface", BA, "mlr_export_surface", "/tmp/x/left.obj",
             "Exported the surface to left.obj"),
            ("loadFromVolumeDirectoryROIMenuItem", ROPS, "load_roi_from_volume_directory", 2,
             "Loaded 2 ROIs"),
            ("importROIMenuItem", IO, "import_roi_command", ["a", "b"], "Imported 2 ROIs: a, b")):
        calls = []
        monkeypatch.setattr(module, fn, lambda v, *a, _c=calls, _r=result: _c.append(v) or _r)
        e = R.menu_entry(name)
        assert e.done_text(e.call("view")) == text and calls == ["view"], name
        assert e.done_text(None) is None, name
    assert R.menu_entry("useCurrentScanMenuItem").wait_cursor
    assert R.menu_entry("mlrExportSurface").concurrent      # (it only reads the view)
    monkeypatch.setattr(BA, "surface_base", lambda v: v == "surface")
    assert R.entry_enabled("mlrExportSurface", "surface")
    assert not R.entry_enabled("mlrExportSurface", "flat")
    assert R.entry_enabled("useCurrentScanMenuItem", "flat")
    assert R.menu_entry("importROIMenuItem").path == "/File/ROI/Import"
    R.register_command(MenuCommand(name="planeX", label="Plane X", menu="/File/Base anatomy",
                                   after="/File/Base anatomy/Import surface", separator=True,
                                   run=_run))
    R.register_command(MenuCommand(name="labelX", label="Label X", menu="/File/ROI",
                                   after="/File/ROI/Import", run=_run))
    assert R.menu_outline(R.menu_description("/File/Base anatomy"))[-4:] == [
        (0, "item", "Import surface", True, ""),
        (0, "item", "Import FreeSurfer subject...", True, ""),
        (0, "separator", "", True, ""), (0, "item", "Plane X", True, "")]
    assert [n.label for n in R.menu_description("/File/ROI")] == [
        "Load from volume directory", "Import", "Label X"]
    with pytest.raises(ValueError, match="only items of"):
        R.register_command(MenuCommand(name="x", label="X", run=_run, menu="/File/Overlay"))


def test_view_installs_are_registrations(headless_ui):
    """register_view_install: run in registration order by run_view_installs (mlrPlugin(v)); a
    name registered again keeps its place; an install that raises is reported and the others
    still run; snapshot/restore undo the registrations (tests/conftest.py)."""
    before = R.snapshot()
    calls = []
    R.register_view_install(lambda v: calls.append(("a", v)), name="plugA")

    def broken(v):
        raise RuntimeError("no install")
    R.register_view_install(broken, name="plugB")
    R.register_view_install(lambda v: calls.append(("c", v)), name="plugC")
    R.register_view_install(lambda v: calls.append(("a2", v)), name="plugA")     # replaced
    assert list(R.view_installs())[-3:] == ["plugA", "plugB", "plugC"]
    assert R.run_view_installs("view") == [n for n in R.view_installs() if n != "plugB"]
    assert calls[-2:] == [("a2", "view"), ("c", "view")]
    assert len(headless_ui.errors) == 1 and "Could not install plugin plugB" in \
        headless_ui.errors[0].text and "no install" in headless_ui.errors[0].text
    headless_ui.errors.clear()
    with pytest.raises(ValueError, match="give the plugin's name"):
        R.register_view_install(lambda v: None)          # not a plugin module's function
    with pytest.raises(TypeError):
        R.register_view_install("not a reference", name="x")
    R.register_view_install("mrpytools.plugins.someplug:install")    # named by its module
    assert "someplug" in R.view_installs()
    R.restore(before)
    assert "plugA" not in R.view_installs() and "someplug" not in R.view_installs()
    assert R.snapshot() == before


def test_check_registry_resolves_the_view_installs():
    """A view install's 'module:attribute' reference is checked with the rest: one that does not
    import, or names something that cannot be called, would otherwise surface only when a
    window opens (run_view_installs)."""
    assert R.check_registry() == []
    R.register_view_install("mrpytools.plugins.noSuchPlugin:install", name="noSuchPlugin")
    R.register_view_install("mrpytools.plugins.registry:REGISTRY_MENUS", name="notCallable")
    R.register_view_install("mrpytools.plugins.registry:no_such_function", name="noAttribute")
    R.register_view_install(lambda v: None, name="aFunction")
    problems = R.check_registry()
    assert len(problems) == 3, problems
    assert problems[0].startswith("view install 'noSuchPlugin': "
                                  "'mrpytools.plugins.noSuchPlugin:install' does not import "
                                  "(ModuleNotFoundError")
    assert problems[1] == ("view install 'notCallable': "
                           "'mrpytools.plugins.registry:REGISTRY_MENUS' is not callable")
    assert problems[2].startswith("view install 'noAttribute': ") and "AttributeError" in \
        problems[2]


def test_check_registry_names_a_recomputed_gui_function_nothing_registers():
    """``recomputes`` names guiFunctions of other registrations; one that no registration has
    (a typo, or the registration it meant is gone) is reported with the other unregistered
    names. recompute_type_of is part of the package's API (mrpytools.plugins)."""
    import mrpytools.plugins as P
    assert P.recompute_type_of is R.recompute_type_of and "recompute_type_of" in P.__all__
    assert R.check_registry() == []
    R.register_analysis(AnalysisType(name="takeOver", type="takeOverAnal", label="Take over",
                                     run="mrpytools.analysis.coranal:cor_anal",
                                     gui_function="takeOverGUI",
                                     recomputes=("corAnalGUI", "eventRelatedGLMGUI")))
    assert R.check_registry() == ["takeOver: recomputed guiFunction 'eventRelatedGLMGUI' is not "
                                  "registered"]
    assert P.recompute_type_of(MatStruct(type="corAnal", guiFunction="corAnalGUI")).name == \
        "takeOver"


def test_args_concurrent_and_call():
    calls = []

    def run(v, rois, scans, *more, **kw):
        calls.append((v, rois, scans, more, kw))
        return "ok"
    e = R.register_command(MenuCommand(name="argsCmd", label="Args", menu="/Plots", run=run,
                                       args=["all", "select"], concurrent=True))
    assert e.args == ("all", "select") and e.concurrent and not e.background
    assert e.call("view") == "ok" and calls[-1] == ("view", "all", "select", (), {})
    e.call("view", 7, runner="r")
    assert calls[-1] == ("view", "all", "select", (7,), {"runner": "r"})
    with pytest.raises(TypeError):
        MenuCommand(name="x", label="X", args="current")
    with pytest.raises(TypeError):
        MenuCommand(name="x", label="X", concurrent="yes")
    plots = [e for e in R.menu_entries("/Plots") if e.run is not None]
    # the plots only read: they may run while an analysis computes -- or compute in the
    # background themselves (Spike detection), which makes them wait for another job
    assert plots and all(e.concurrent or e.background for e in plots)
    assert not any(e.concurrent for e in R.menu_entries("/Analysis"))


def test_labels_and_submenu_enabling():
    R.register_command(MenuCommand(name="dyn", label="Static", menu="/Plots", run=_run,
                                   label_for=lambda v: "For " + str(v)))
    R.register_command(MenuCommand(name="dynBroken", label="Static 2", menu="/Plots", run=_run,
                                   label_for=lambda v: 1 / 0))
    R.register_command(MenuCommand(name="dynEmpty", label="Static 3", menu="/Plots", run=_run,
                                   label_for=lambda v: ""))
    assert R.entry_label("dyn", "flat") == "For flat" and R.menu_entry("dyn").path == "/Plots/Static"
    assert R.entry_label("dynBroken", "flat") == "Static 2"      # a failing rule: the label
    assert R.entry_label("dynEmpty", "x") == "Static 3" and R.entry_label("nothing") is None
    # a submenu is enabled when one of its items is (statically: has something to run)
    R.register_command(MenuCommand(name="ph1", label="Later", menu="/Plots/Not Yet"))
    rows = R.menu_outline(R.menu_description("/Plots"))
    assert (0, "menu", "Not Yet", False, "") in rows and (1, "item", "Later", False, "") in rows
    R.register_command(MenuCommand(name="ph2", label="Now", menu="/Plots/Not Yet", run=_run))
    assert (0, "menu", "Not Yet", True, "") in R.menu_outline(R.menu_description("/Plots"))


def test_interrogator_background_flag(monkeypatch):
    assert R.INTERROGATORS.options["makeFlat"] == {"background": True}
    assert R.interrogator_acts("makeFlat") and I.acts_in_background(" makeFlat ")
    assert not R.interrogator_acts("corAnalPlot") and not R.interrogator_acts("noSuchOne")
    before = R.snapshot()

    def acting(*a, **k):
        return None
    R.register_interrogator("actingPlot", acting, background=True)
    assert R.interrogator_acts("actingPlot")
    # the older convention, a function attribute, is still honoured
    def flagged(*a, **k):
        return None
    flagged.background = True
    R.register_interrogator("flaggedPlot", flagged)
    assert R.interrogator_acts("flaggedPlot") and "flaggedPlot" not in R.INTERROGATORS.options
    # re-registering without the flag, or assigning the table entry, clears it
    R.register_interrogator("actingPlot", acting, replace=True)
    assert not R.interrogator_acts("actingPlot")
    R.register_interrogator("actingPlot", acting, background=True, replace=True)
    R.INTERROGATORS["actingPlot"] = acting
    assert not R.interrogator_acts("actingPlot")
    with pytest.raises(TypeError):
        R.register_interrogator("x", acting, background="yes")
    R.restore(before)
    assert "actingPlot" not in R.INTERROGATORS and R.interrogator_acts("makeFlat")
    # run_interrogator hands the runner to an acting interrogator only
    seen = []
    R.register_interrogator("runnerPlot", lambda *a, **k: seen.append(sorted(k)) or None,
                            background=True)
    monkeypatch.setattr(I, "roi_hits", lambda v, base: [])
    monkeypatch.setattr(I, "view_get", lambda v, name, *a: 1)
    monkeypatch.setattr(I, "set_mouse_down_coords", lambda *a: None)
    I.run_interrogator("view", "runnerPlot", [1, 2, 3], runner="R")
    assert seen == [["runner", "shift_down"]]


@pytest.mark.session
def test_base_type_rules(session_dir, monkeypatch):
    """mlrGuiSet 'baseType': Calculate Distance only for flats; Flat Viewer disabled for
    volumes and called Surface Viewer for surfaces."""
    from mrpytools.core.lastview import mr_open_window
    from mrpytools.core.mlr import open_session
    from mrpytools.plugins.builtin import flat_base, flat_or_surface_base, flat_viewer_label
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    open_session(session_dir)
    try:
        v = mr_open_window(figure=1.0)
        expect = {3: (True, True, "Flat Viewer"), 1: (False, True, "Surface Viewer"),
                  5: (False, False, "Flat Viewer")}
        for base, (calc, viewer, label) in expect.items():
            view_set(v, "curBase", base)
            assert (flat_base(v), flat_or_surface_base(v), flat_viewer_label(v)) == \
                (calc, viewer, label), base
            assert R.entry_enabled("calcDistMenuItemSeg", v) is calc
            assert R.entry_label("flatViewerMenuItem", v) == label
            assert R.entry_enabled("flatViewerMenuItem", v) is viewer
        assert not flat_base(None) and flat_viewer_label(None) == "Flat Viewer"
    finally:
        mlr.reset()


# ------------------------------------------------- Edit > Select Plugins (edit/plugins.py)
# MATLAB's selection on the user's Mac (HANDOFF.md): Default and GLM_v2 are built into the port,
# the others are MATLAB plugins mrPyTools does not have
USERS_PLUGINS = ["Default", "GLM_v2", "mlrAnatomy", "pRF", "pRFNext", "gru", "pRFv2"]

PLUGIN_SOURCES = {
    "goodplug.py": '"""A plugin for the tests: it\nadds a menu item.\n\nMore help here."""\n'
                   'import mrpytools.plugins.registry as R\n'
                   'from mrpytools.plugins.registry import MenuCommand\n'
                   'R.register_command(MenuCommand(name="goodPlugItem", label="Good Plug",\n'
                   '                               menu="/Plots", run=lambda v: "ran"))\n',
    "nodoc.py": "X = 1\n",
    "broken.py": '"""Fails when imported."""\nraise RuntimeError("broken plugin")\n',
    "syntaxerr.py": "def (:\n",
    "_private.py": '"""not a plugin"""\n',
}


@pytest.fixture
def plugin_dir(tmp_path, monkeypatch):
    """A directory of plugin modules added to mrpytools.plugins' path; whatever the test
    imports from it is forgotten afterwards."""
    import mrpytools.plugins as P
    d = tmp_path / "plugins"
    d.mkdir()
    for name, src in PLUGIN_SOURCES.items():
        (d / name).write_text(src)
    (d / "subplug").mkdir()
    (d / "subplug" / "__init__.py").write_text('"""A plugin that is a package."""\n')
    monkeypatch.setattr(P, "__path__", list(P.__path__) + [str(d)])
    importlib.invalidate_caches()
    yield d
    for name in ("goodplug", "nodoc", "broken", "syntaxerr", "subplug", "_private"):
        sys.modules.pop(f"mrpytools.plugins.{name}", None)
        vars(P).pop(name, None)


@pytest.fixture
def prefs_file(tmp_path, monkeypatch):
    """A preferences file as MATLAB's saveMrDefaults writes it -- figloc and prefs, the user's
    selectedPlugins -- at MRPY_MRDEFAULTS."""
    import numpy as np
    from mrpytools.core import prefs
    from mrpytools.io import matfile
    path = tmp_path / ".mrDefaults.mat"
    figloc = MatStruct(mrLoadRetGUI=np.array([[10.0, 20.0, 800.0, 600.0]]),
                       graphFigure=np.array([[1.0, 2.0, 3.0, 4.0]]))
    p = MatStruct(site="NIH", verbose="No", magnet=prefs.cellstr(["GE Discovery MR750", "other"]),
                  corticalDepthBins=11.0, mlrVolDisplayControls=False,
                  selectedPlugins=prefs.cellstr(USERS_PLUGINS), pluginPaths="",
                  interpMethod="nearest")
    matfile.savemat(str(path), {"figloc": figloc, "prefs": p}, compress=False)
    monkeypatch.setenv("MRPY_MRDEFAULTS", str(path))
    prefs.reload_prefs()
    yield path
    monkeypatch.delenv("MRPY_MRDEFAULTS")
    prefs.reload_prefs()


def _saved(path):
    from mrpytools.io import matfile
    return matfile.loadmat(str(path))


_TEST_PLUGINS = ["broken", "goodplug", "nodoc", "subplug", "syntaxerr"]


def _test_plugins():
    """available_plugins() restricted to plugin_dir's modules (the port may have its own)."""
    return {k: t for k, t in R.available_plugins().items() if k in _TEST_PLUGINS}


def test_available_plugins_lists_modules_without_importing_them(plugin_dir):
    all_ = R.available_plugins()
    assert list(all_) == sorted(all_) and "_private" not in all_
    assert not set(R.NOT_PLUGINS) & set(all_)
    avail = _test_plugins()
    assert list(avail) == _TEST_PLUGINS
    assert avail["goodplug"] == "A plugin for the tests: it adds a menu item."
    assert avail["subplug"] == "A plugin that is a package."
    assert avail["nodoc"] == avail["syntaxerr"] == R.NO_PLUGIN_HELP
    assert avail["broken"] == "Fails when imported."
    assert not any(f"mrpytools.plugins.{n}" in sys.modules for n in avail)     # none imported
    assert R.menu_entry("goodPlugItem") is None


def test_plugin_names():
    assert all(R.is_plugin_name(n) for n in R.available_plugins())   # (mlrAnatomy ships)
    assert "mlrAnatomy" in R.available_plugins()
    assert R.is_plugin_name("pRF") and R.is_plugin_name("GLM_v2")
    assert not any(R.is_plugin_name(n) for n in ("_x", "1x", "a-b", "", "x" * 64, None))


def test_merge_selection_keeps_what_the_port_does_not_manage():
    from mrpytools.edit.plugins import merge_selection
    assert merge_selection(USERS_PLUGINS, ["newplug"], ["newplug"]) == USERS_PLUGINS + ["newplug"]
    assert merge_selection(USERS_PLUGINS, ["newplug"], []) == USERS_PLUGINS
    # a Python plugin with a MATLAB plugin's name is that plugin: unticking it removes the name
    assert merge_selection(USERS_PLUGINS, ["pRF", "newplug"], ["newplug"]) == \
        ["Default", "GLM_v2", "mlrAnatomy", "pRFNext", "gru", "pRFv2", "newplug"]
    assert merge_selection(USERS_PLUGINS, ["pRF"], ["pRF"]) == USERS_PLUGINS
    # Default and GLM_v2 are never added or removed, whatever is chosen
    assert merge_selection(["pRF"], ["Default", "pRF"], ["Default"]) == []
    assert merge_selection(["GLM_v2"], ["GLM_v2"], []) == ["GLM_v2"]


def test_plugin_choices_and_dialog(plugin_dir):
    from mrpytools.edit import plugins as EP
    rows = EP.plugin_choices(USERS_PLUGINS + ["goodplug"], _test_plugins())
    assert [(n, k, val) for n, k, val, _ in rows] == [
        ("Default", "builtin", True), ("GLM_v2", "builtin", True),
        ("broken", "python", False), ("goodplug", "python", True), ("nodoc", "python", False),
        ("subplug", "python", False), ("syntaxerr", "python", False),
        ("mlrAnatomy", "notported", False), ("pRF", "notported", False),
        ("pRFNext", "notported", False), ("gru", "notported", False),
        ("pRFv2", "notported", False)]
    info, defaults = EP.plugins_dialog_info(rows)
    assert defaults == {"broken": 0, "goodplug": 1, "nodoc": 0, "subplug": 0, "syntaxerr": 0}
    d = {e[0]: e for e in info}
    assert d["goodplug"][1:3] == [True, "type=checkbox"]
    assert d["goodplug"][3] == "A plugin for the tests: it adds a menu item."
    assert d["Default"][2] == "type=statictext" and "always on" in d["Default"][1]
    assert d["pRF"][2] == "type=statictext" and "not ported" in d["pRF"][1]


def test_select_plugins_changes_only_what_it_should(plugin_dir, prefs_file, headless_ui,
                                                    monkeypatch):
    """Ticking a Python plugin adds its name to the shared preference -- after MATLAB's, which
    stay as they are, in their order -- and writes nothing else in the file; unticking it
    removes it again; Cancel, or OK without a change, writes nothing."""
    import numpy as np
    from mrpytools.core import prefs
    from mrpytools.edit import plugins as EP
    from mrpytools.io import matfile
    before = _saved(prefs_file)
    answers = {}

    def dialog(title, info, defaults=None, **kw):
        assert title == "Choose plugins you wish to install" and kw["modal"]
        return dict(defaults, **answers) if answers is not None else None
    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    answers.update(goodplug=1)
    assert EP.select_plugins() == USERS_PLUGINS + ["goodplug"]
    assert headless_ui.warnings[-1] == EP.RESTART_MESSAGE
    after = _saved(prefs_file)
    sel = after["prefs"].selectedPlugins
    assert isinstance(sel, np.ndarray) and sel.dtype == object and sel.shape == (1, 8)
    assert list(sel.ravel()) == USERS_PLUGINS + ["goodplug"]
    assert matfile.mat_diff(after["figloc"], before["figloc"]) == []
    for f in before["prefs"].keys():
        if f != "selectedPlugins":
            assert matfile.mat_diff(after["prefs"][f], before["prefs"][f]) == [], f
    assert list(after) == ["figloc", "prefs"]
    assert EP.selected_plugins() == USERS_PLUGINS + ["goodplug"]
    # unticked again: the file's selection is MATLAB's again
    answers.update(goodplug=0)
    assert EP.select_plugins() == USERS_PLUGINS
    assert matfile.mat_diff(_saved(prefs_file)["prefs"].selectedPlugins,
                            before["prefs"].selectedPlugins) == []
    # OK without a change, and Cancel: the file is not written
    stamp = os.stat(prefs_file).st_mtime_ns
    n_warnings = len(headless_ui.warnings)
    assert EP.select_plugins() == USERS_PLUGINS
    monkeypatch.setattr(mlr.ui, "params_dialog", lambda *a, **k: None)
    assert EP.select_plugins() is None
    assert os.stat(prefs_file).st_mtime_ns == stamp and len(headless_ui.warnings) == n_warnings
    assert prefs.get_pref("site") == "NIH"


def test_select_plugins_keeps_what_matlab_saved_meanwhile(plugin_dir, prefs_file, monkeypatch):
    """MATLAB saves the whole file whenever it sets a preference: what it saved after mrPyTools
    read the file stays when mrPyTools writes its selection."""
    from mrpytools.edit import plugins as EP
    from mrpytools.io import matfile
    raw = _saved(prefs_file)
    raw["prefs"].interpMethod = "linear"                     # MATLAB: mrSetPref('interpMethod',...)
    raw["figloc"].newFigure = raw["figloc"].graphFigure
    matfile.savemat(str(prefs_file), raw, compress=False)
    monkeypatch.setattr(mlr.ui, "params_dialog", lambda t, i, d=None, **k: dict(d, goodplug=1))
    EP.select_plugins()
    after = _saved(prefs_file)
    assert after["prefs"].interpMethod == "linear" and "newFigure" in after["figloc"]
    assert list(after["prefs"].selectedPlugins.ravel())[-1] == "goodplug"


def test_select_plugins_starts_from_the_selection_in_the_file(plugin_dir, prefs_file,
                                                              monkeypatch):
    """A selection MATLAB saved after mrPyTools read the file (its Select Plugins) is the one
    shown and changed: the names written back are computed from the file's, not from the
    selection cached at start, which would drop MATLAB's new plugin."""
    from mrpytools.core import prefs
    from mrpytools.edit import plugins as EP
    from mrpytools.io import matfile
    raw = _saved(prefs_file)
    raw["prefs"].selectedPlugins = prefs.cellstr(USERS_PLUGINS + ["mrAlign2"])
    matfile.savemat(str(prefs_file), raw, compress=False)     # MATLAB's Select Plugins, meanwhile
    seen = {}

    def dialog(title, info, defaults=None, **kw):
        seen["rows"] = [e[0] for e in info]
        return dict(defaults, goodplug=1)
    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    assert EP.select_plugins() == USERS_PLUGINS + ["mrAlign2", "goodplug"]
    assert "mrAlign2" in seen["rows"]                          # shown as MATLAB's, not ported
    assert list(_saved(prefs_file)["prefs"].selectedPlugins.ravel()) == \
        USERS_PLUGINS + ["mrAlign2", "goodplug"]


@pytest.mark.parametrize("previous, chosen, shape", [
    (["goodplug"], {"goodplug": 0}, (0, 0)),          # none left: MATLAB's {}
    ([], {"goodplug": 1}, (1, 1))])                   # one: still a cell, never a char array
def test_select_plugins_always_writes_a_cellstr(plugin_dir, tmp_path, monkeypatch, previous,
                                                chosen, shape):
    import numpy as np
    from mrpytools.core import prefs
    from mrpytools.edit import plugins as EP
    path = tmp_path / "prefs.mat"
    monkeypatch.setenv("MRPY_MRDEFAULTS", str(path))
    prefs.reload_prefs()
    if previous:
        prefs.set_pref("selectedPlugins", prefs.cellstr(previous), save=True)
    monkeypatch.setattr(mlr.ui, "params_dialog", lambda t, i, d=None, **k: dict(d, **chosen))
    EP.select_plugins()
    sel = _saved(path)["prefs"].selectedPlugins
    assert isinstance(sel, np.ndarray) and sel.dtype == object and sel.shape == shape
    assert all(isinstance(x, str) for x in sel.ravel())
    assert EP.selected_plugins() == [n for n, on in chosen.items() if on]
    prefs.reload_prefs()
    assert EP.selected_plugins() == [n for n, on in chosen.items() if on]


def test_selected_plugins_reads_any_form_of_the_preference(monkeypatch):
    import numpy as np
    from mrpytools.core import prefs
    from mrpytools.edit import plugins as EP
    for value, names in (("", []), ("pRF", ["pRF"]), (["a", "b"], ["a", "b"]),
                         (prefs.cellstr(["x", "y"]), ["x", "y"]),
                         (np.empty((0, 0), dtype=object), []), (3.0, [])):
        prefs.set_pref("selectedPlugins", value)
        assert EP.selected_plugins() == names, value


def test_load_selected_plugins_at_start(plugin_dir, monkeypatch, headless_ui, caplog):
    """What the GUI does before building its window: import the selected Python plugins; one
    that fails is reported and left out; MATLAB's plugins that are not ported are only logged."""
    from mrpytools.core import prefs
    from mrpytools.edit import plugins as EP
    prefs.set_pref("selectedPlugins",
                   prefs.cellstr(["Default", "GLM_v2", "goodplug", "broken", "pRF", "goodplug"]))
    assert EP.plugins_to_load() == ["goodplug", "broken"]
    with caplog.at_level(logging.INFO, logger="mrpytools.plugins"):
        assert EP.load_selected_plugins() == ["goodplug"]
    assert "(mlrPlugin) Installing plugin goodplug" in headless_ui.messages
    assert len(headless_ui.errors) == 1 and "Could not install plugin broken" in \
        headless_ui.errors[0].text and "broken plugin" in headless_ui.errors[0].text
    headless_ui.errors.clear()
    assert "Not ported to mrPyTools, not installed: pRF" in caplog.text
    e = R.menu_entry("goodPlugItem")
    assert e is not None and e.path == "/Plots/Good Plug" and e.call(None) == "ran"
    prefs.set_pref("selectedPlugins", "")
    assert EP.load_selected_plugins() == [] and EP.plugins_to_load() == []


def test_select_plugins_menu_item(prefs_file, headless_ui):
    """Edit > Select Plugins runs the dialog (without a GUI it answers with the current
    selection: nothing is written); it only touches preferences, so it may run while an
    analysis computes."""
    e = R.menu_entry("selectPluginMenuItem")
    assert e.run == "mrpytools.edit.plugins:select_plugins" and e.concurrent
    assert R.entry_enabled(e, None) and e.path == "/Edit/Select Plugins"
    stamp = os.stat(prefs_file).st_mtime_ns
    assert e.call(None) == USERS_PLUGINS
    assert os.stat(prefs_file).st_mtime_ns == stamp and e.done_text(USERS_PLUGINS) is None
    assert headless_ui.calls_to("params_dialog")[-1].args[0] == "Choose plugins you wish to install"
