"""Tests for the analysis registry (plugins/registry.py) and the built-in registrations
(plugins/builtin.py): the Analysis menu, View/Modify Params & Recompute, the interrogator and
reconcile/merge function tables, and an analysis added by a plugin at run time without touching
the GUI. Qt-free; tests/test_gui.py checks the window's menu against the same description."""

import dataclasses
import importlib
import logging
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

# The Analysis menu as gui/mainwindow.py built it by hand before the registry: labels, order,
# separators, the Motion Compensation submenu, the disabled GLM_v2 placeholder, no shortcuts.
# Rows are menu_outline's (depth, kind, label, enabled, shortcut).
OLD_ANALYSIS_MENU = [
    (0, "menu", "Motion Compensation", True, ""),
    (1, "item", "Motion Compensation", True, ""),
    (1, "item", "Within Scan", True, ""),
    (1, "item", "Between Scans", True, ""),
    (1, "separator", "", True, ""),
    (1, "item", "Slice Time Correction Only", True, ""),
    (0, "item", "Average Time Series", True, ""),
    (0, "item", "Concatenate Time Series", True, ""),
    (0, "separator", "", True, ""),
    (0, "item", "Time Series Statistics", True, ""),
    (0, "item", "Correlation Analysis", True, ""),
    (0, "item", "Event Related Analysis", True, ""),
    (0, "item", "GLM Analysis", True, ""),
    (0, "item", "GLM analysis (v2)", False, ""),
    (0, "separator", "", True, ""),
    (0, "item", "View/Modify Params & Recompute", True, ""),
]

# label -> (module, function the item ran, the name in its status-bar message, wait cursor),
# as the old _ANALYSES table, _analysis_command, _cor_anal, _event_related and
# _event_related_glm had them
OLD_ITEMS = {
    "Motion Compensation": ("motioncomp", "motion_comp", "Motion compensation", True),
    "Within Scan": ("motioncomp", "motion_comp_within_scan", "Within-scan motion compensation",
                    True),
    "Between Scans": ("motioncomp", "motion_comp_between_scans",
                      "Between-scan motion compensation", True),
    "Slice Time Correction Only": ("motioncomp", "slice_time_correct", "Slice time correction",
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
    assert R.entry_by_label("GLM analysis (v2)").run is None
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
         "defaultReconcileParams", "defaultMergeParams", "glmContrastPlot")]
    for a in R.analysis_types():
        if a.ui_dialog is not None:          # the mlr.ui hook the driver reads exists
            assert hasattr(UserInterface, a.ui_dialog) and getattr(mlr, a.ui_dialog) is None


def test_old_tables_are_views_onto_the_registry():
    assert I.INTERROGATORS is R.INTERROGATORS and rc.RECONCILE_FUNCTIONS is R.FUNCTIONS
    assert L.interrogator_choices() == ["timecoursePlot", "makeFlat", "corAnalPlot",
                                        "timeSeriesStatsPlot", "eventRelatedPlot",
                                        "glmContrastPlot"]
    assert I.find_interrogator("glmContrastPlot") is I.glm_contrast_plot
    assert I.INTERROGATORS["timecoursePlot"] is I.time_course_plot
    assert dict(rc.RECONCILE_FUNCTIONS) == {
        "defaultReconcileParams": rc.default_reconcile_params,
        "defaultMergeParams": rc.default_merge_params,
        "corAnalReconcileParams": rc.coranal_reconcile_params,
        "corAnalMergeParams": rc.coranal_merge_params}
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
    monkeypatch.setattr(importlib.import_module("mrpytools.analysis.glm"), "event_related_glm",
                        lambda v: calls.append("glm"))                     # cancelled: None
    out = R.recompute_analysis(v)          # the fixture's corAnal has no guiFunction: its type
    assert out.analysis_type is R.analysis_type("corAnal") and out.result == "params"
    assert calls == ["corAnal"] and R.recompute_done(out) == "Correlation analysis done"
    _install(v, name="glmc", type="glmcAnal", guiFunction="eventRelatedGlmGUI")
    out = R.recompute_analysis(v)
    assert calls[-1] == "glm" and out.result is None and R.recompute_done(out) is None
    # GLM_v2 makes 'glmAnal' analyses too, with its own guiFunction: not eventRelatedGlm's
    _install(v, name="v2", type="glmAnal", guiFunction="glmAnalysisGUI")
    with pytest.raises(RuntimeError, match="'glmAnal' analyses made by glmAnalysisGUI is not "
                                           "available"):
        R.recompute_analysis(v)
    _install(v, name="prf", type="pRFAnal", guiFunction="pRFGUI")
    with pytest.raises(RuntimeError) as e:
        R.recompute_analysis(v)
    assert str(e.value) == ("Recomputing 'pRFAnal' analyses is not available (only corAnal, "
                            "erAnal and glmAnal are ported)")       # the old message
    _install(v, name="ts", type="timeSeriesStats", guiFunction="timeSeriesStatsGUI")
    with pytest.raises(RuntimeError, match="Recomputing 'timeSeriesStats' analyses is not "):
        R.recompute_analysis(v)
    while view_get(v, "numberofAnalyses"):
        view_set(v, "deleteAnalysis", 1)
    with pytest.raises(RuntimeError, match="No current analysis"):
        R.recompute_analysis(v)
    assert calls == ["corAnal", "glm"]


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
                                   after="/Analysis/Motion Compensation/Within Scan"))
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
        "Motion Compensation", "Within Scan", "In Motion Comp", "Between Scans",
        "Slice Time Correction Only"]
    assert (1, "item", "Tool", True, "Ctrl+Alt+P") in R.menu_outline(desc)


def test_placeholder_is_replaced_in_place():
    assert not R.entry_enabled("glmAnalysis")
    at = R.register_analysis(AnalysisType(
        name="glmAnalysis", type="glmAnal", other_types=("glmAnalStats", "deconvAnal"),
        label="GLM analysis (v2)", run=lambda v: "ok", gui_function="glmAnalysisGUI"))
    assert R.menu_outline(R.menu_description()) == (
        OLD_ANALYSIS_MENU[:13] + [(0, "item", "GLM analysis (v2)", True, "")]
        + OLD_ANALYSIS_MENU[14:])
    assert R.menu_entry("glmAnalysis") is at and R.entry_enabled("glmAnalysis")
    # 'glmAnal' is shared with eventRelatedGlm: the guiFunction tells them apart
    assert R.analysis_by_type("glmAnal").name == "eventRelatedGlm"
    assert R.analysis_type_of(MatStruct(type="glmAnal", guiFunction="glmAnalysisGUI")) is at
    assert R.analysis_type_of(MatStruct(type="glmAnal", guiFunction=None)).name == \
        "eventRelatedGlm"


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
    assert not R.entry_enabled("glmAnalysis") and not R.entry_enabled("noSuchEntry")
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
        (0, "item", "Display EPI Images", False, ""),
        (0, "item", "Spike detection", False, ""),
        (0, "item", "Flat Viewer", False, ""),
        (0, "item", "3D Viewer", False, ""),
        (0, "menu", "Calculate Distance", True, ""),
        (1, "item", "Calculate Distance (segments)", True, "")],
    "/Overlays": [(0, "item", "Combine/Transform Overlays", False, "")],
    "/File/Import": [(0, "item", "Group", False, ""), (0, "item", "Time Series", False, ""),
                     (0, "item", "Overlay", False, "")],
    "/File/Export": [(0, "item", "Export for Analysis", False, ""),
                     (0, "item", "Anatomy", False, ""), (0, "item", "Time Series", False, ""),
                     (0, "item", "Overlay", False, ""), (0, "item", "ROI", False, ""),
                     (0, "item", "Export Images", False, "")],
    "/Edit/Scan": [
        (0, "item", "Add Scan", False, ""), (0, "item", "Copy scan(s)...", False, ""),
        (0, "item", "Paste Scan", False, ""), (0, "item", "Delete Scan", False, ""),
        (0, "menu", "Transforms", True, ""), (1, "item", "sform", True, ""),
        (1, "item", "scan2base", True, ""),
        (0, "separator", "", True, ""), (0, "item", "Link Stimfile", False, ""),
        (0, "item", "Unlink Stimfile", False, ""), (0, "item", "Edit Stimfile", False, ""),
        (0, "separator", "", True, ""), (0, "item", "View in mlrVol", False, ""),
        (0, "separator", "", True, ""), (0, "item", "Dicom Info", False, "Ctrl+D"),
        (0, "item", "Info", True, "Ctrl+I")],
    "/Edit": [(0, "separator", "", True, ""), (0, "item", "Select Plugins", False, "")],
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
    """Display EPI Images, Combine/Transform Overlays, Select Plugins ...: a later port (or a
    plugin) registers the same name or menu path, and the item is enabled where it was."""
    before = R.menu_outline(R.menu_description("/Plots"))
    R.register_command(MenuCommand(name="plotsDisplayEPIImages", label="Display EPI Images",
                                   menu="/Plots", run=_run))
    after = R.menu_outline(R.menu_description("/Plots"))
    i = before.index((0, "item", "Display EPI Images", False, ""))
    assert after[i] == (0, "item", "Display EPI Images", True, "") and \
        after[:i] + after[i + 1:] == before[:i] + before[i + 1:]
    R.register_command(MenuCommand(name="combineTransformOverlays",
                                   label="Combine/Transform Overlays", menu="/Overlays",
                                   run=_run))                     # by path
    assert R.menu_outline(R.menu_description("/Overlays")) == [
        (0, "item", "Combine/Transform Overlays", True, "")]
    assert R.menu_entry("transformOverlaysMenuItem") is None
    # the idiom that keeps a placeholder's rules (Flat Viewer: enabling and label by base type)
    fv = R.register_command(dataclasses.replace(R.menu_entry("flatViewerMenuItem"), run=_run),
                            replace=True)
    assert fv.enable_if is not None and fv.label_for is not None and fv.run is _run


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
    assert plots and all(e.concurrent for e in plots)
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
            assert not R.entry_enabled("flatViewerMenuItem", v)        # a placeholder still
        assert not flat_base(None) and flat_viewer_label(None) == "Flat Viewer"
    finally:
        mlr.reset()
