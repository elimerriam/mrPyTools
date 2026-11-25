"""The built-in analyses, Analysis-menu commands, interrogators and reconcile/merge functions.

Everything the port has, registered once with the analysis registry (plugins/registry.py), which
imports this module. The order of the registrations below is the order of the Analysis menu and
of the interrogator popup. Adding an analysis means adding one ``register_analysis`` call -- here,
or in a plugin module ``mrpytools.plugins.<name>`` -- and nothing in the GUI.

Functions are named as 'module:attribute' strings, so no analysis module is imported until it is
used. Each analysis driver still writes its MATLAB names (type, function, guiFunction,
reconcileFunction, mergeFunction, the overlays' interrogator) into the analysis struct itself;
the tests check that they match the registrations here. The four analyses run in three stages
(core/jobs.py), named by their ``prepare``/``compute``/``install``; ``background=True`` lets the
GUI compute them in a worker thread with a Cancel button.
"""

from .registry import (AnalysisType, MenuCommand, recompute_analysis, recompute_done,
                       register_analysis, register_command, register_function,
                       register_interrogator)

_A = "mrpytools.analysis."
_I = "mrpytools.plot.interrogators:"
_R = "mrpytools.analysis.reconcile:"


def _stages(module, name):
    """The three stages of an analysis driver ``<module>:<name>``: ``prepare_<name>``,
    ``compute_<name>``, ``install_<name>``."""
    return {stage: f"{_A}{module}:{stage}_{name}" for stage in ("prepare", "compute", "install")}


# -- reconcile / merge functions (feval): isanalysis' and isoverlay's defaults. corAnal's own two
#    come with its registration below.
register_function("defaultReconcileParams", _R + "default_reconcile_params")
register_function("defaultMergeParams", _R + "default_merge_params")

# -- interrogators, in the order of the interrogator popup: mrLoadRet's default interrogators
#    (mrGetPref('defaultInterrogators'): timecoursePlot, makeFlat; searchForVoxel is not ported),
#    then the analyses' (each analysis below names its own). makeFlat acts rather than plots: it
#    makes a flat base in the background (analysis/makeflat.py; its ``background`` attribute)
register_interrogator("timecoursePlot", _I + "time_course_plot")
register_interrogator("makeFlat", _A + "makeflat:make_flat")
register_interrogator("corAnalPlot", _I + "cor_anal_plot")
register_interrogator("timeSeriesStatsPlot", _I + "time_series_stats_plot")
register_interrogator("eventRelatedPlot", _I + "event_related_plot")
register_interrogator("glmContrastPlot", _I + "glm_contrast_plot")

# -- the Analysis menu, top to bottom. ``title`` is the name in the status bar ('<title> done')
#    and in error dialogs; the time-series commands show the wait cursor while they run.
_MC = "/Analysis/Motion Compensation"
register_command(MenuCommand(
    name="motionComp", label="Motion Compensation", menu=_MC, title="Motion compensation",
    run=_A + "motioncomp:motion_comp", wait_cursor=True))
register_command(MenuCommand(
    name="motionCompWithinScan", label="Within Scan", menu=_MC,
    title="Within-scan motion compensation", run=_A + "motioncomp:motion_comp_within_scan",
    wait_cursor=True))
register_command(MenuCommand(
    name="motionCompBetweenScans", label="Between Scans", menu=_MC,
    title="Between-scan motion compensation", run=_A + "motioncomp:motion_comp_between_scans",
    wait_cursor=True))
register_command(MenuCommand(
    name="sliceTimeCorrect", label="Slice Time Correction Only", menu=_MC, separator=True,
    title="Slice time correction", run=_A + "motioncomp:slice_time_correct", wait_cursor=True))
register_command(MenuCommand(
    name="averageTSeries", label="Average Time Series", title="Average time series",
    run=_A + "average:average_tseries", wait_cursor=True))
register_command(MenuCommand(
    name="concatTSeries", label="Concatenate Time Series", title="Concatenate time series",
    run=_A + "concat:concat_tseries", wait_cursor=True))

register_analysis(AnalysisType(
    name="timeSeriesStats", type="timeSeriesStats", label="Time Series Statistics",
    title="Time series statistics", separator=True, run=_A + "tsstats:time_series_stats",
    wait_cursor=True, gui_function="timeSeriesStatsGUI",
    recompute=False,                    # MATLAB names a timeSeriesStatsGUI that does not exist
    interrogators=("timeSeriesStatsPlot",),
    background=True, **_stages("tsstats", "time_series_stats")))
register_analysis(AnalysisType(
    name="corAnal", type="corAnal", label="Correlation Analysis", title="Correlation analysis",
    run=_A + "coranal:cor_anal", gui_function="corAnalGUI",
    reconcile_function="corAnalReconcileParams", merge_function="corAnalMergeParams",
    functions={"corAnalReconcileParams": _R + "coranal_reconcile_params",
               "corAnalMergeParams": _R + "coranal_merge_params"},
    interrogators=("corAnalPlot",), ui_dialog="coranal_dialog",
    background=True, **_stages("coranal", "cor_anal")))
register_analysis(AnalysisType(
    name="eventRelated", type="erAnal", label="Event Related Analysis",
    title="Event related analysis", run=_A + "eventrelated:event_related",
    gui_function="eventRelatedGUI", interrogators=("eventRelatedPlot",),
    ui_dialog="eventrelated_dialog",
    background=True, **_stages("eventrelated", "event_related")))
register_analysis(AnalysisType(
    name="eventRelatedGlm", type="glmAnal", other_types=("glmcAnal",), label="GLM Analysis",
    title="GLM analysis", run=_A + "glm:event_related_glm", gui_function="eventRelatedGlmGUI",
    interrogators=("glmContrastPlot",), ui_dialog="glm_dialog",
    background=True, **_stages("glm", "event_related_glm")))

# GLM_v2's glmAnalysis is not ported: a disabled placeholder, which a plugin registering the name
# 'glmAnalysis' or this menu item replaces in place
register_command(MenuCommand(name="glmAnalysis", label="GLM analysis (v2)"))

register_command(MenuCommand(
    name="recomputeAnalysis", label="View/Modify Params & Recompute", separator=True,
    run=recompute_analysis, done=recompute_done, background=True))
