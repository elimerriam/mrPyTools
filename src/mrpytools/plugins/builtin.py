"""The built-in analyses, menu commands, interrogators and reconcile/merge functions.

Everything the port has, registered once with the analysis registry (plugins/registry.py), which
imports this module. The order of the registrations below is the order of each menu and of the
interrogator popup. Adding an analysis or a menu command means adding one ``register_*`` call --
here, or in a plugin module ``mrpytools.plugins.<name>`` -- and nothing in the GUI.

The menus built from the registry (registry.REGISTRY_MENUS) are the Analysis menu, the Plots
menu (after the window's own Interrogate Overlay), the Overlays menu, File > Import and Export,
the sections of File > Base anatomy and File > ROI between the window's Load and Save items,
the ROI menu's section between Combine and Restrict, Edit > Scan and the Edit section (Select
Plugins). Items not ported yet are disabled placeholders
(``run=None``) with MATLAB's labels, order, separators and shortcuts: a later port enables one by
giving its placeholder a ``run`` here, or a plugin by registering the same name or menu path,
which replaces the placeholder in place. Outside the Analysis menu an entry's name is the Tag of
MATLAB's menu item (mrLoadRetGUI.fig, or the tag the plugin that adds it gives it; mrOpenWindow's
Export for Analysis has none and is named by its function), so ``<name>_Callback`` in
mrLoadRetGUI.m is what it ports.

Functions are named as 'module:attribute' strings, so no analysis module is imported until it is
used. Each analysis driver still writes its MATLAB names (type, function, guiFunction,
reconcileFunction, mergeFunction, the overlays' interrogator) into the analysis struct itself;
the tests check that they match the registrations here. The five analyses run in three stages
(core/jobs.py), named by their ``prepare``/``compute``/``install``; ``background=True`` lets the
GUI compute them in a worker thread with a Cancel button.

``writes_session`` marks what a session open read-only (the GUI's --read-only) refuses before it
runs (plugins/registry.py read_only_refusal): every analysis (an AnalysisType writes by
default), motion compensation, Apply MotionComp Transforms, Average, Concatenate, Spike
detection when it would compute (and save) the spike information, File > Import > Group and Time
Series, Edit > Scan's Add / Paste / Delete Scan, Transforms, Link / Unlink Stimfile, Set
Stimfiles... (port only); the makeFlat interrogator. View/Modify Params & Recompute runs: the
analysis' dialogs show its parameters and
only the recompute after OK is refused (registry.recompute_analysis; refused before its dialog
only for a recompute that computes without the job runner -- none of the built-ins). What only
reads, installs in memory (Combine/Transform, ROI > Transform, the base and ROI imports, Import
Overlay) or writes a file the user chooses (the exports, Edit Stimfile's and mlrVol's own Save)
stays: io/writeguard.py refuses such a file inside the session's folder.
"""

from .registry import (AnalysisType, MenuCommand, recompute_analysis, recompute_done,
                       recompute_writes_session, register_analysis, register_command,
                       register_function, register_interrogator)

_A = "mrpytools.analysis."
_I = "mrpytools.plot.interrogators:"
_R = "mrpytools.analysis.reconcile:"
_P = "mrpytools.plot.plots:"
_E = "mrpytools.edit."


def _stages(module, name):
    """The three stages of an analysis driver ``<module>:<name>``: ``prepare_<name>``,
    ``compute_<name>``, ``install_<name>``."""
    return {stage: f"{_A}{module}:{stage}_{name}" for stage in ("prepare", "compute", "install")}


def _no_message(result):
    """``done`` of commands that show their result in a window or dialog: no status-bar line."""
    return None


# -- enabling rules and labels that follow the base type (mlrGuiSet 'baseType': Calculate
#    Distance only for flats; the Flat Viewer item disabled for volumes and called Surface Viewer
#    for surfaces)
def _base_type(v):
    from ..core.view import view_get
    from ..io.matfile import is_empty
    if v is None or is_empty(view_get(v, "currentBase")):
        return None
    bt = view_get(v, "baseType")
    return None if is_empty(bt) else int(bt)


def flat_base(v) -> bool:
    """mlrGuiSet 'baseType': Calculate Distance is enabled for flat bases only."""
    return _base_type(v) == 1


def flat_or_surface_base(v) -> bool:
    """mlrGuiSet 'baseType': the Flat Viewer item is enabled for flats and surfaces."""
    bt = _base_type(v)
    return bt is not None and bt >= 1


def flat_viewer_label(v) -> str:
    """mlrGuiSet 'baseType': the Flat Viewer item reads 'Surface Viewer' for a surface base."""
    return "Surface Viewer" if _base_type(v) == 2 else "Flat Viewer"


def _no_transforms(result):
    """dispmotioncorrect's disp when a scan has no transforms, in the status bar (a window
    shows the plot otherwise)."""
    return "No associated motion correction transforms" if result is None else None


def spike_detection_writes(v) -> bool:
    """Plots > Spike detection's ``writes_session`` rule: it writes into the session when the
    current scan has no stored spike information -- mlrSpikeDetector then computes it and saves
    it into mrSession.mat (viewSet spikeinfo, saveSession); a stored one is only shown."""
    from ..core.view import view_get
    from ..io.matfile import is_empty
    if v is None:
        return True
    info = view_get(v, "spikeInfo", view_get(v, "curScan"), view_get(v, "curGroup"))
    return info is None or is_empty(info)


# -- reconcile / merge functions (feval): isanalysis' and isoverlay's defaults. corAnal's own two
#    come with its registration below.
register_function("defaultReconcileParams", _R + "default_reconcile_params")
register_function("defaultMergeParams", _R + "default_merge_params")

# -- interrogators, in the order of the interrogator popup: mrLoadRet's default interrogators
#    (mrGetPref('systemInterrogators'), which defaultInterrogators always includes: timecoursePlot,
#    makeFlat, searchForVoxel), then the analyses' (each analysis below names its own). makeFlat
#    acts rather than plots: it makes a flat base in the background (analysis/makeflat.py), so it
#    is given the GUI's job runner and no graph window opens for it -- and it writes a flat patch
#    beside the surfaces (the subject's surfRelax folder) and installs it: a session open read-only
#    refuses the click. searchForVoxel opens its own dialog and marks the voxel on the main image
#    (plot/searchvoxel.py); it returns no figure
register_interrogator("timecoursePlot", _I + "time_course_plot")
register_interrogator("makeFlat", _A + "makeflat:make_flat", background=True,
                      writes_session="it writes a flat patch into the surfaces' folder and "
                                     "installs it as a base")
register_interrogator("searchForVoxel", "mrpytools.plot.searchvoxel:search_for_voxel")
register_interrogator("corAnalPlot", _I + "cor_anal_plot")
register_interrogator("timeSeriesStatsPlot", _I + "time_series_stats_plot")
register_interrogator("eventRelatedPlot", _I + "event_related_plot")
register_interrogator("glmContrastPlot", _I + "glm_contrast_plot")
# -- concatTSeries' projectionAnal (an mrDispOverlay analysis, no registered analysis type) names
#    projectOutMeanVectorPlot in its overlays (analysis/concat.py, plot/projectionplot.py)
register_interrogator("projectOutMeanVectorPlot",
                      "mrpytools.plot.projectionplot:project_out_mean_vector_plot")
# -- GLM_v2's interrogators: GLM_v2Plugin.m:274-287 adds every file of Plugin/GLM_v2/
#    interrogatorFunctions, in the order MATLAB's dir lists them, with mlrAdjustGUI 'add',
#    'interrogator' (MLR.defaultInterrogators: after the default interrogators and the overlay's
#    own in the popup). getOverlayFromGlmAnalysis and roisConfidenceInterval act: they compute
#    in the background (the GUI's job runner), then install overlays / show their figures. The
#    others return their figure (roiHistogram), show their own windows (getMaxRoiHrf,
#    roiBaseOverlayPlot: MATLAB's figure) or print into a text window (findMaxRoi, the SNRs, dummy)
_G2 = "mrpytools.plot.glmv2_interrogators:"
register_interrogator("computeImageSNR", _G2 + "compute_image_snr")
register_interrogator("computeTemporalSNR", _G2 + "compute_temporal_snr")
register_interrogator("dummy", _G2 + "dummy")
register_interrogator("findMaxRoi", _G2 + "find_max_roi")
register_interrogator("getMaxRoiHrf", _G2 + "get_max_roi_hrf")
register_interrogator("getOverlayFromGlmAnalysis",
                      "mrpytools.plot.hdrsinglevalue:get_overlay_from_glm_analysis",
                      background=True)
register_interrogator("roiBaseOverlayPlot", "mrpytools.plot.roibaseoverlay:roi_base_overlay_plot")
register_interrogator("roiHistogram", _G2 + "roi_histogram")
register_interrogator("roisConfidenceInterval",
                      "mrpytools.plot.roiconfidence:rois_confidence_interval", background=True)

# ==============================================================================================
# the Analysis menu, top to bottom. ``title`` is the name in the status bar ('<title> done') and
# in error dialogs; the time-series commands show the wait cursor while they run. Labels as in
# mrLoadRetGUI.fig (the Motion Compensation submenu: Full Motion Comp, Within Scans, Between
# Scans, Slice Time Correction (only)), plus GLM_v2Plugin.m:235's Apply MotionComp Transforms.
# ==============================================================================================
_MC = "/Analysis/Motion Compensation"
register_command(MenuCommand(
    name="motionComp", label="Full Motion Comp", menu=_MC, title="Motion compensation",
    run=_A + "motioncomp:motion_comp", wait_cursor=True, writes_session=True))
register_command(MenuCommand(
    name="motionCompWithinScan", label="Within Scans", menu=_MC,
    title="Within-scan motion compensation", run=_A + "motioncomp:motion_comp_within_scan",
    wait_cursor=True, writes_session=True))
register_command(MenuCommand(
    name="motionCompBetweenScans", label="Between Scans", menu=_MC,
    title="Between-scan motion compensation", run=_A + "motioncomp:motion_comp_between_scans",
    wait_cursor=True, writes_session=True))
register_command(MenuCommand(
    name="sliceTimeCorrect", label="Slice Time Correction (only)", menu=_MC,
    title="Slice time correction", run=_A + "motioncomp:slice_time_correct", wait_cursor=True,
    writes_session=True))
register_command(MenuCommand(               # GLM_v2Plugin.m:235 -> applyMotionCompTransform: its
    name="applyMotionCompTransform", label="Apply MotionComp Transforms", menu=_MC,   # dialogs,
    title="Apply motion compensation transforms",       # then the warps in the background
    run=_A + "applymotioncomp:apply_motion_comp_transform", background=True,
    writes_session=True))
register_command(MenuCommand(
    name="averageTSeries", label="Average Time Series", title="Average time series",
    run=_A + "average:average_tseries", wait_cursor=True, writes_session=True))
register_command(MenuCommand(
    name="concatTSeries", label="Concatenate Time Series", title="Concatenate time series",
    run=_A + "concat:concat_tseries", wait_cursor=True, writes_session=True))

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

# GLM_v2's glmAnalysis (analysis/glmv2/analysis.py). In MATLAB with GLM_v2, GLM_v2Plugin.m:237-238
# relabels mrLoadRet's glmMenuItem 'GLM analysis (v2)' and points it at glmAnalysis, so
# eventRelatedGlm has no item there; both items are kept here (the user's decision, 2026-11-28).
# Its Recompute (GLM_v2Plugin.m:623-658) also takes over the analyses eventRelated and
# eventRelatedGlm made, which MATLAB with GLM_v2 recomputes with glmAnalysisGUI / glmAnalysis
register_analysis(AnalysisType(
    name="glmAnalysis", type="glmAnalStats", other_types=("glmAnal", "deconvAnal"),
    label="GLM analysis (v2)", title="GLM analysis (v2)", run=_A + "glmv2.analysis:glm_analysis",
    gui_function="glmAnalysisGUI", interrogators={"glmPlot": "mrpytools.plot.glmplot:glm_plot"},
    recompute=_A + "glmv2.analysis:recompute_glm_analysis",
    recomputes=("eventRelatedGUI", "eventRelatedGlmGUI"),
    background=True, **_stages("glmv2.analysis", "glm_analysis")))

register_command(MenuCommand(
    name="recomputeAnalysis", label="View/Modify Params & Recompute", separator=True,
    run=recompute_analysis, done=recompute_done, background=True,
    writes_session=recompute_writes_session))     # (read-only: shows the parameters, refuses
#                                                    only the recompute after OK)

# ==============================================================================================
# the Plots menu (mrLoadRetGUI.fig; GLM_v2Plugin.m:271 adds 3D Viewer after Flat Viewer). The
# window's own Plots > Interrogate Overlay comes first, then these. The plots only read, so
# they may run while an analysis computes in the background (``concurrent``).
# ==============================================================================================
_MTS = "/Plots/Mean Time Series"           # mrLoadRetGUI.m:2481-2546 -> plotMeanTSeries
for _tag, _label, _rois, _scans in (
        ("plotMeanTseriesCurrentCurrent", "Current ROI, Current Scan", "current", "current"),
        ("plotMeanTseriesCurrentSelect", "Current ROI, Select Scan", "current", "select"),
        ("plotMeanTseriesCurrentAll", "Current ROI, All Scans", "current", "all"),
        ("plotMeanTseriesAllCurrent", "All ROIs, Current Scan", "all", "current"),
        ("plotMeanTseriesAllSelect", "All ROIs, Select Scan", "all", "select"),
        ("plotMeanTseriesAllAll", "All ROIs, All Scans", "all", "all")):
    register_command(MenuCommand(
        name=_tag, label=_label, menu=_MTS, title="Mean time series",
        run=_P + "mean_tseries_command", args=(_rois, _scans), done=_no_message,
        concurrent=True))
_MFA = "/Plots/Mean Fourier Amp"           # mrLoadRetGUI.m:2549-2609 -> plotMeanFourierAmp
for _tag, _label, _rois, _scans in (
        ("plotMeanFourierAmpCurrentCurrent", "Current ROI, Current Scan", "current", "current"),
        ("plotMeanFourierAmpCurrentSelect", "Current ROIs, Select Scans", "current", "select"),
        ("plotMeanFourierAmpCurrentAll", "Current ROI, All Scans", "current", "all"),
        ("plotMeanFourierAmpAllCurrent", "All ROIs, Current Scan", "all", "current"),
        ("plotMeanFourierAmpAllSelect", "All ROIs, Select Scans", "all", "select"),
        ("plotMeanFourierAmpAllAll", "All ROIs, All Scans", "all", "all")):
    register_command(MenuCommand(
        name=_tag, label=_label, menu=_MFA, title="Mean Fourier amplitude",
        run=_P + "mean_fourier_amp_command", args=(_rois, _scans), done=_no_message,
        concurrent=True))
del _tag, _label, _rois, _scans
register_command(MenuCommand(               # mrLoadRetGUI.m:2612 -> dispmotioncorrect
    name="plotMotionCorrectionMatrices", label="Motion Correction Matrices", menu="/Plots",
    title="Motion correction matrices", run=_P + "motion_correction_command",
    done=_no_transforms, concurrent=True))
register_command(MenuCommand(               # mrLoadRetGUI.m:2624 -> mlrDisplayEPI
    name="plotsDisplayEPIImages", label="Display EPI Images", menu="/Plots",
    title="Display EPI images", run="mrpytools.plot.epi:display_epi_command", done=_no_message,
    concurrent=True))
register_command(MenuCommand(               # mrLoadRetGUI.m:2633 -> mlrSpikeDetector; computes
    name="plotSpikeDetection", label="Spike detection", menu="/Plots",   # in the background;
    title="Spike detection", run="mrpytools.plot.spikes:spike_detection_command",
    done=_no_message, background=True,      # shows a stored spikeInfo while another job runs,
    concurrent=True,                        # refuses (JobBusy, a warning) only to compute; a
    writes_session=spike_detection_writes))  # read-only session refuses only to compute (saves)
register_command(MenuCommand(               # mrLoadRetGUI.m:2642 -> mrFlatViewer / mrSurfViewer
    name="flatViewerMenuItem", label="Flat Viewer", menu="/Plots", title="Flat viewer",
    run="mrpytools.plot.viewers:flat_viewer_command", done=_no_message, concurrent=True,
    enable_if=flat_or_surface_base, label_for=flat_viewer_label))
register_command(MenuCommand(               # GLM_v2Plugin.m:271 -> renderIn3D
    name="viewIn3DMenuItem", label="3D Viewer", menu="/Plots", title="3D viewer",
    run="mrpytools.plot.render3d:render_in_3d_command", done=_no_message, concurrent=True))
register_command(MenuCommand(               # mrLoadRetGUI.m:2749 -> calcDist(v,'segments')
    name="calcDistMenuItemSeg", label="Calculate Distance (segments)",
    menu="/Plots/Calculate Distance", title="Calculate distance",
    run="mrpytools.plot.calcdist:calc_dist_command", enable_if=flat_base, done=_no_message,
    concurrent=True))

# ==============================================================================================
# the Overlays menu (GLM_v2Plugin.m:242-244)
# ==============================================================================================
register_command(MenuCommand(               # -> combineTransformOverlays (edit/combine.py)
    name="transformOverlaysMenuItem", label="Combine/Transform Overlays", menu="/Overlays",
    title="Combine/Transform overlays",
    run=_E + "combine:combine_transform_overlays_command",
    done=lambda names: None if not names else
    f"Installed {len(names)} overlay{'' if len(names) == 1 else 's'}: {', '.join(names)}"))

# ==============================================================================================
# the ROI menu's section, between the window's Combine and its Restrict submenu (GLM_v2Plugin.m:265
# adds Transform after Combine; the window keeps the drawing tools, Combine, Restrict, Undo,
# Remove, Convert and Show)
# ==============================================================================================
register_command(MenuCommand(               # GLM_v2Plugin.m:265 -> transformROIs (roi/transform.py)
    name="transformRoiMenuItem", label="Transform", menu="/ROI", title="Transform ROIs",
    run="mrpytools.roi.transform:transform_rois_command",
    done=lambda names: None if not names else
    f"Installed ROI{'' if len(names) == 1 else 's'}: {', '.join(names)}"))

# ==============================================================================================
# File > Base anatomy and File > ROI: the sections between the window's own items (Base anatomy:
# Load, Load from volume directory before; Save, Save As... after. ROI: Load before; Save
# selected ROI(s), Save Many, Save All after -- their Qt file dialogs are the window's).
# mrLoadRetGUI.fig's labels, order and separators; mrOpenWindow.m:96 adds Export surface after
# Use current scan, with a separator (named by its function: it has no tag). Import FreeSurfer
# subject... is mrPyTools' own (edit/surfaces.py import_freesurfer: mlrImportFreeSurfer, then
# importSurfaceOFF); it is placed after Import surface, where a plugin's item put "after Import
# surface" (mlrAnatomy's Make plane, as MATLAB's mlrAdjustGUI places it) then follows it, after
# the imports. edit/surfaces.py has the import commands.
# ==============================================================================================
def _base_imported(base):
    return None if base is None else f"Imported base anatomy: {base.name}"


_BA = "/File/Base anatomy"
_SU = "mrpytools.edit.surfaces:"
register_command(MenuCommand(               # mrLoadRetGUI.m:739 useCurrentScanMenuItem_Callback:
    name="useCurrentScanMenuItem", label="Use current scan", menu=_BA,     # loadAnat of the
    title="Use current scan", run=_E + "baseanatomy:use_current_scan",    # scan's time series
    wait_cursor=True, done=lambda name: None if name is None else
    f"Loaded the current scan as base anatomy {name}"))
register_command(MenuCommand(               # mrOpenWindow.m:96 -> mlrExportSurface; enabled for a
    name="mlrExportSurface", label="Export surface", menu=_BA, separator=True,    # surface base
    title="Export surface", run=_E + "baseanatomy:mlr_export_surface",          # (viewSet.m:
    enable_if=_E + "baseanatomy:surface_base", concurrent=True,                 # 853-866)
    done=lambda path: _files("Exported the surface to", path)))
register_command(MenuCommand(               # mrLoadRetGUI.m importFlatMenuItem_Callback
    name="importFlatMenuItem", label="Import flat", menu=_BA, separator=True,
    title="Import flat", run=_SU + "import_flat", done=_base_imported))
register_command(MenuCommand(               # mrLoadRetGUI.m importSurfaceMenuItem_Callback
    name="importSurfaceMenuItem", label="Import surface", menu=_BA, title="Import surface",
    run=_SU + "import_surface", done=_base_imported))
register_command(MenuCommand(               # mrPyTools' own
    name="importFreeSurferMenuItem", label="Import FreeSurfer subject...", menu=_BA,
    after=_BA + "/Import surface", title="Import FreeSurfer subject",
    run=_SU + "import_freesurfer", done=_base_imported))
_FR = "/File/ROI"
register_command(MenuCommand(               # mrLoadRetGUI.m:862 loadFromVolumeDirectoryROIMenuItem:
    name="loadFromVolumeDirectoryROIMenuItem", label="Load from volume directory",   # loadROI
    menu=_FR, title="Load ROIs", run="mrpytools.roi.ops:load_roi_from_volume_directory",  # in
    done=lambda n: None if not n else f"Loaded {_plural(n, 'ROI')}"))  # volumeDirectory
register_command(MenuCommand(               # mrLoadRetGUI.m:876 importROIMenuItem_Callback ->
    name="importROIMenuItem", label="Import", menu=_FR, separator=True,   # importROI: old
    title="Import ROI", run="mrpytools.roi.importold:import_roi_command",  # mrLoadRet ROIs
    done=lambda names: None if not names else
    f"Imported {_plural(len(names), 'ROI')}: {', '.join(names)}"))

# ==============================================================================================
# File > Import and File > Export (mrLoadRetGUI.fig; mrOpenWindow.m:93 adds Export for Analysis
# first, GLM_v2Plugin.m:219-220 relabels Image as Export Images). MATLAB's Export > Anatomy and
# Time Series callbacks only say "not yet implemented": so do these. edit/imports.py and
# edit/exports.py have the commands. The imports that add scans check mrSession.mat first
# (core/mlr.py check_session_file); importOverlay installs in memory only, as MATLAB.
# ==============================================================================================
def _files(what, names):
    import os
    if not names:
        return None
    names = [names] if isinstance(names, str) else list(names)
    return f"{what} {', '.join(os.path.basename(str(n)) for n in names)}"


def _scans_imported(names):
    return None if not names else \
        f"Imported {_plural(len(names), 'scan')}: {', '.join(map(str, names))}"


def _overlays_imported(names):
    return None if not names else (f"Installed {_plural(len(names), 'overlay')}: "
                                   f"{', '.join(names)} (save the analysis to keep them)")


_IE = "mrpytools.edit.imports:"
_EX = "mrpytools.edit.exports:"
register_command(MenuCommand(               # mrLoadRetGUI.m:912 -> importGroupScans
    name="importGroupMenuItem", label="Group", menu="/File/Import", title="Import group",
    run=_IE + "import_group_scans", done=_scans_imported, writes_session=True))
register_command(MenuCommand(               # mrLoadRetGUI.m:921 -> importTSeries
    name="importTSeriesMenuItem", label="Time Series", menu="/File/Import",
    title="Import time series", run=_IE + "import_tseries", done=_scans_imported,
    writes_session=True))
register_command(MenuCommand(               # mrLoadRetGUI.m:927 -> importOverlay
    name="importOverlayMenuItem", label="Overlay", menu="/File/Import", title="Import overlay",
    run=_IE + "import_overlay", done=_overlays_imported))
register_command(MenuCommand(               # mrOpenWindow.m:93
    name="mlrExportForAnalysis", label="Export for Analysis", menu="/File/Export",
    title="Export for analysis", run=_EX + "export_for_analysis_command",
    done=lambda path: _files("Exported to", path)))
register_command(MenuCommand(               # mrLoadRetGUI.m:936 (not implemented in MATLAB)
    name="exportAnatomyMenuItem", label="Anatomy", menu="/File/Export", title="Export anatomy",
    run=_EX + "export_anatomy_command", done=_no_message, concurrent=True))
register_command(MenuCommand(               # mrLoadRetGUI.m:940 (not implemented in MATLAB)
    name="exportTSeriesMenuItem", label="Time Series", menu="/File/Export",
    title="Export time series", run=_EX + "export_tseries_command", done=_no_message,
    concurrent=True))
register_command(MenuCommand(               # mrLoadRetGUI.m:944 -> mrExport2SR
    name="exportOverlayMenuItem", label="Overlay", menu="/File/Export", title="Export overlay",
    run=_EX + "export_overlay_command", done=lambda path: _files("Exported the overlay to", path)))
register_command(MenuCommand(               # mrLoadRetGUI.m:954 -> mlrExportROI
    name="exportROIMenuItem", label="ROI", menu="/File/Export", title="Export ROI",
    run=_EX + "export_roi_command", done=lambda paths: _files("Exported the ROI to", paths)))
register_command(MenuCommand(               # GLM_v2Plugin.m:441 exportImage_Callback (a modeless
    name="exportImageMenuItem", label="Export Images", menu="/File/Export",   # dialog: its
    title="Export images", run=_EX + "export_image_command", done=_no_message))  # button exports

# ==============================================================================================
# Edit > Scan (mrLoadRetGUI.fig, as GLM_v2Plugin.m:222-231 changes it: Copy scan(s)..., Unlink
# Stimfile after Link Stimfile, which gets a separator). The information items and Copy only
# read, so they stay usable while an analysis computes (as the information items were before the
# registry built them); the others change the group's scans and wait for it. edit/scans.py has
# the commands.
# ==============================================================================================
def _plural(n, word):
    return f"{n} {word}{'' if n == 1 else 's'}"


def _scan_added(name):
    return None if name is None else f"Added scan {name}"


def _scans_copied(scans):
    return None if not scans else \
        f"Copied {_plural(len(scans), 'scan')} ({', '.join(map(str, scans))}) to the clipboard"


def _scans_pasted(names):
    return None if not names else f"Pasted {_plural(len(names), 'scan')}: {', '.join(names)}"


def _scans_deleted(names):
    return None if not names else \
        f"Deleted {_plural(len(names), 'scan')} ({', '.join(names)}); the files stay (mrCleanDir)"


def _stimfile_linked(name):
    return None if name is None else f"Linked stimfile {name} to the current scan"


def _stimfile_unlinked(scan):
    return None if scan is None else f"Unlinked the stimfile of scan {scan}"


def _stimfiles_set(names):
    """Set Stimfiles...'s status line: how many scans of group 1 have a stimfile now."""
    if names is None:
        return None
    linked = sum(1 for n in names if n)
    return (f"Set stimfiles: {linked} of the {_plural(len(names), 'scan')} of group 1 linked "
            "to a stimfile")


_ES = "/Edit/Scan"
_S = "mrpytools.edit.scans:"
register_command(MenuCommand(               # mrLoadRetGUI.m:1086 addScanMenuItem_Callback
    name="addScanMenuItem", label="Add Scan", menu=_ES, title="Add scan", run=_S + "add_scan",
    done=_scan_added, writes_session=True))
register_command(MenuCommand(               # GLM_v2Plugin.m:528 copyScanCallback (only reads)
    name="copyScanMenuItem", label="Copy scan(s)...", menu=_ES, title="Copy scans",
    run=_S + "copy_scans", done=_scans_copied, concurrent=True))
register_command(MenuCommand(               # GLM_v2Plugin.m:555 pasteScanCallback
    name="pasteScanMenuItem", label="Paste Scan", menu=_ES, title="Paste scan",
    run=_S + "paste_scans", done=_scans_pasted, wait_cursor=True, writes_session=True))
register_command(MenuCommand(               # mrLoadRetGUI.m:1156 -> deleteScans
    name="deleteScanMenuItem", label="Delete Scan", menu=_ES, title="Delete scan",
    run=_S + "delete_scans", done=_scans_deleted, writes_session=True))
register_command(MenuCommand(               # mrLoadRetGUI.m:1171 sformScanMenuItem_Callback and
    name="sformScanMenuItem", label="sform", menu=_ES + "/Transforms", title="Scan sform",  # :1203
    run=_E + "transforms:edit_transform", args=("scan sform",),   # scan2BaseMenuItem_Callback:
    done=lambda text: text, writes_session=True))   # editable dialogs that save mrSession.mat
register_command(MenuCommand(               # (not concurrent: they change the session)
    name="scan2BaseMenuItem", label="scan2base", menu=_ES + "/Transforms", title="scan2base",
    run=_E + "transforms:edit_transform", args=("scan2base",), done=lambda text: text,
    writes_session=True))
register_command(MenuCommand(               # mrLoadRetGUI.m:1253 linkStimfileMenuItem_Callback
    name="linkStimfileMenuItem", label="Link Stimfile", menu=_ES, separator=True,
    title="Link stimfile", run=_S + "link_stimfile", done=_stimfile_linked, writes_session=True))
register_command(MenuCommand(               # GLM_v2Plugin.m:572 unlinkStimfileMenuItem_Callback
    name="unlinkStimfileMenuItem", label="Unlink Stimfile", menu=_ES, title="Unlink stimfile",
    run=_S + "unlink_stimfile", done=_stimfile_unlinked, writes_session=True))
register_command(MenuCommand(               # port only: the lab's gru/mrTools/setStimfile.m as a
    name="setStimfile", label="Set Stimfiles...", menu=_ES,   # dialog (no MATLAB menu item: named
    title="Set stimfiles", run=_E + "setstimfile:set_stimfiles_command",   # by its function);
    done=_stimfiles_set, writes_session=True))  # group 1's links, mrSession.mat saved
register_command(MenuCommand(               # mrLoadRetGUI.m:2773 editStimfileMenuItem_Callback ->
    name="editStimfileMenuItem", label="Edit Stimfile", menu=_ES,   # mgl's editStimfile(v), ported:
    title="Edit stimfile", run="mrpytools.plot.editstimfile:edit_stimfile_command",  # always on,
    done=lambda r: r if isinstance(r, str) else None,   # as MATLAB's; no mgl check; it reads, and
    concurrent=True))                       # its own Save asks; 'No stimfiles...' in the status bar
register_command(MenuCommand(               # mrLoadRetGUI.m:2790 scanViewInMlrVolMenuItem_Callback ->
    name="scanViewInMlrVolMenuItem", label="View in mlrVol", menu=_ES,   # mlrVol(v): always on, as
    separator=True, title="View in mlrVol",  # the .fig's; it reads (frame by frame); its own Save asks
    run="mrpytools.plot.mlrvol:view_in_mlrvol_command",   # for a file; 'Could not find tSeries in
    done=lambda r: r if isinstance(r, str) else None,     # view' in the status bar
    concurrent=True))
register_command(MenuCommand(               # mrLoadRetGUI.m:1232 dicomInfoMenuItem_Callback ->
    name="dicomInfoMenuItem", label="Dicom Info", menu=_ES, separator=True,     # dicomInfo (only
    shortcut="Ctrl+D", title="Dicom info", run=_E + "dicominfo:dicom_info_command",  # reads; its
    done=lambda text: text, concurrent=True))   # 'No dicom info' message in the status bar)
register_command(MenuCommand(
    name="infoScanMenuItem", label="Info", menu=_ES, title="Scan info", shortcut="Ctrl+I",
    run=_E + "info:scan_info", done=_no_message, concurrent=True))

# ==============================================================================================
# the Edit section, after the window's Edit > ROI submenu (DefaultPlugin.m:39)
# ==============================================================================================
register_command(MenuCommand(               # -> mlrPlugin (the selectedPlugins preference)
    name="selectPluginMenuItem", label="Select Plugins", menu="/Edit", separator=True,
    title="Select plugins", run=_E + "plugins:select_plugins", done=_no_message,
    concurrent=True))
