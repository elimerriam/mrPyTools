"""Analyses, menu commands and plugins.

``registry`` defines the records and the registry they go in (the Analysis menu, View/Modify
Params & Recompute, the interrogator and reconcile/merge function tables are built from it),
``builtin`` registers everything the port has, and a plugin is a module ``mrpytools.plugins.<name>``
that :func:`load_plugins` imports, which registers its own::

    from mrpytools.plugins import AnalysisType, register_analysis

    register_analysis(AnalysisType(
        name="pRF", type="pRFAnal", label="pRF Analysis", after="/Analysis/Correlation Analysis",
        run="mrpytools.plugins.prf:prf", gui_function="pRFGUI", merge_function="pRFMergeParams",
        functions={"pRFMergeParams": "mrpytools.plugins.prf:prf_merge_params"},
        interrogators={"pRFFit": "mrpytools.plugins.prf:prf_fit"}))

(this is what MATLAB's pRFPlugin does with mlrAdjustGUI 'add','menu' and 'add','interrogator').
"""

from .registry import (ANALYSIS_MENU, FUNCTIONS, INTERROGATORS, AnalysisType, MenuCommand,
                       MenuNode, analysis_by_gui_function, analysis_by_type, analysis_type,
                       analysis_type_of, analysis_types, check_analysis_struct, check_registry,
                       commands, entry_by_label, entry_by_path, find_interrogator, load_plugins,
                       menu_description, menu_entry, menu_outline, recompute_analysis,
                       register_analysis, register_command, register_function,
                       register_interrogator)

__all__ = ["ANALYSIS_MENU", "FUNCTIONS", "INTERROGATORS", "AnalysisType", "MenuCommand",
           "MenuNode", "analysis_by_gui_function", "analysis_by_type", "analysis_type",
           "analysis_type_of", "analysis_types", "check_analysis_struct", "check_registry",
           "commands", "entry_by_label", "entry_by_path", "find_interrogator", "load_plugins",
           "menu_description", "menu_entry", "menu_outline", "recompute_analysis",
           "register_analysis", "register_command", "register_function",
           "register_interrogator"]
