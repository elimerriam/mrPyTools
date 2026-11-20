"""The mrLoadRet main window in PySide6 + vispy (Phase 3; notes/06_gui_plan.md).

    python -m mrpytools.gui ~/data/s001720171026        (or: mrpytools gui <session>)

Core code never imports this package; it talks to the GUI through the hooks in ``mlr``
(gui_set, refresh_display, ask, warn). ``gui.logic`` has no Qt dependency.
"""
