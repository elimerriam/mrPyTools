"""Analyses, menu commands and plugins.

``registry`` defines the records and the registry they go in (the menus that hold view-level
commands -- Analysis, Plots, Overlays, File > Import / Export, the sections of File > Base anatomy,
File > ROI and the ROI menu, Edit > Scan, Edit's Select Plugins section: ``REGISTRY_MENUS`` -- View/Modify
Params & Recompute, the interrogator and reconcile/merge function tables are built from it),
``builtin`` registers everything the port has, and a plugin is a module
``mrpytools.plugins.<name>`` that :func:`load_plugins` imports, which registers its own::

    from mrpytools.plugins import AnalysisType, MenuCommand, register_analysis, register_command

    register_analysis(AnalysisType(
        name="pRF", type="pRFAnal", label="pRF Analysis", after="/Analysis/Correlation Analysis",
        run="mrpytools.plugins.prf:prf", gui_function="pRFGUI", merge_function="pRFMergeParams",
        functions={"pRFMergeParams": "mrpytools.plugins.prf:prf_merge_params"},
        interrogators={"pRFFit": "mrpytools.plugins.prf:prf_fit"}))
    register_command(MenuCommand(
        name="pRFShowFits", label="Show pRF fits", menu="/Plots",
        run="mrpytools.plugins.prf:show_fits", concurrent=True))

(this is what MATLAB's pRFPlugin does with mlrAdjustGUI 'add','menu' and 'add','interrogator').
What a plugin does for each view whose window opens -- MATLAB's ``<Name>Plugin('install', v)``
adding a panel of controls (core/panels.py) and viewSet callbacks -- is
``register_view_install(install)``; mlrAnatomy (plugins/mlrAnatomy.py) is the example.
"""

from .registry import (ANALYSIS_MENU, FUNCTIONS, INTERROGATORS, REGISTRY_MENUS, WINDOW_MENUS,
                       AnalysisType, MenuCommand, MenuNode, analysis_by_gui_function,
                       analysis_by_type, analysis_type, analysis_type_of, analysis_types,
                       check_analysis_struct, check_registry, commands, entry_by_label,
                       entry_by_path, entry_label, find_interrogator, interrogator_acts,
                       load_plugins, menu_description, menu_entries, menu_entry, menu_outline,
                       menu_section, recompute_analysis, recompute_type_of, register_analysis,
                       register_command, register_function, register_interrogator,
                       register_view_install, run_view_installs, view_installs)

__all__ = ["ANALYSIS_MENU", "FUNCTIONS", "INTERROGATORS", "REGISTRY_MENUS", "WINDOW_MENUS",
           "AnalysisType", "MenuCommand", "MenuNode", "analysis_by_gui_function",
           "analysis_by_type", "analysis_type", "analysis_type_of", "analysis_types",
           "check_analysis_struct", "check_registry", "commands", "entry_by_label",
           "entry_by_path", "entry_label", "find_interrogator", "interrogator_acts",
           "load_plugins", "menu_description", "menu_entries", "menu_entry", "menu_outline",
           "menu_section", "recompute_analysis", "recompute_type_of", "register_analysis",
           "register_command", "register_function", "register_interrogator",
           "register_view_install", "run_view_installs", "view_installs"]
