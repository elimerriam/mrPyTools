"""Runs population receptive field analysis.

(The paragraph above is MATLAB's ``pRFv2Plugin('help')``, which Edit > Select Plugins shows.)
The port of the gru plugin pRFv2 (gru/plugins/pRFv2/pRFv2Plugin.m): its install adds, with
mlrAdjustGUI,

* the menu item Analysis > "pRF Analysis (v2)" after Correlation Analysis ('add','menu', no
  separator), which runs pRF (analysis/prf/driver.py) -- here the registration of the analysis
  'pRF' (type 'pRFAnal', guiFunction pRFGUI, mergeFunction pRFMergeParams), which computes in
  the background with progress and Cancel and whose View/Modify Params & Recompute shows the
  parameters read-only, as MATLAB's (analysis/prf/gui.py recompute_prf);
* the interrogator pRFFit ('add','interrogator',{'pRFFit'}: analysis/prf/fit.py, the fit of the
  clicked voxel), with the overlays' own interrogator pRFPlot (plot/prfplot.py).

Loaded at start when the selectedPlugins preference names 'pRFv2' (edit/plugins.py). The
analysis code lives in mrpytools.analysis.prf; this module only registers it. The analysis'
merge function, pRFMergeParams, is also registered by the driver itself (analysis/prf/driver.py
ensure_merge_function, the same reference) when it installs an analysis in a process where this
module was not loaded -- a script --, so that saveAnalysis' Merge finds it as MATLAB finds
pRFMergeParams on its path.
"""

from __future__ import annotations

from .registry import (AnalysisType, register_analysis, register_function,
                       register_interrogator)

__all__ = ["HELP", "MENU_LABEL", "register"]

#: pRFv2Plugin('help')
HELP = "Runs population receptive field analysis."
#: the menu item's label (mlrAdjustGUI 'add','menu')
MENU_LABEL = "pRF Analysis (v2)"

_PRF = "mrpytools.analysis.prf."


def register():
    """The plugin's registrations (made when the module is imported; registering again replaces
    them in place: tests call this after the registry was restored)."""
    register_function("pRFMergeParams", _PRF + "merge:pRFMergeParams", replace=True)
    register_interrogator("pRFPlot", "mrpytools.plot.prfplot:prf_plot", replace=True)
    register_interrogator("pRFFit", _PRF + "fit:prf_fit_interrogator", replace=True)
    register_analysis(AnalysisType(
        name="pRF", type="pRFAnal", label=MENU_LABEL, title="pRF analysis (v2)",
        after="/Analysis/Correlation Analysis", run=_PRF + "driver:pRF",
        gui_function="pRFGUI", reconcile_function="defaultReconcileParams",
        merge_function="pRFMergeParams", functions=("pRFMergeParams",),
        interrogators=("pRFPlot", "pRFFit"), recompute=_PRF + "gui:recompute_prf",
        background=True, prepare=_PRF + "driver:prepare_prf",
        compute=_PRF + "driver:compute_prf", install=_PRF + "driver:install_prf",
        recompute_writes_session=False),    # (its Recompute only shows the parameters)
        replace=True)


register()
