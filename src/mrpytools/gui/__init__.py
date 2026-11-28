"""The mrLoadRet main window in PySide6 + vispy (Phase 3; notes/06_gui_plan.md).

    python -m mrpytools.gui ~/data/s001720171026        (or: mrpytools gui <session>)

Core code never imports this package; it talks to the user through ``mlr.ui`` (core/ui.py),
which the main window sets to its ``gui.dialogs.QtUI`` while it is open. ``gui.logic``,
``gui.multiaxis``, ``gui.mainscene`` (the main window's 3-D scenes) and ``gui.panellayout``
(the geometry of plugin panels) have no Qt dependency.
"""
