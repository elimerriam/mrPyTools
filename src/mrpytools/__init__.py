"""mrpytools — a Python re-implementation of mrTools (mrLoadRet).

Sub-packages mirror the MATLAB layout:

io        file formats: MAT v5 files, NIfTI, session / analysis / ROI / anatomy files
core      session + view model, viewGet/viewSet, transforms, validation, preferences
analysis  analyses (corAnal)
render    display pipeline (numpy reference renderer and GPU renderer)
gui       Qt main window and dialogs
"""

__version__ = "0.0.1"

# The package logs to the "mrpytools" logger (core/ui.py). Like any library it adds only a
# NullHandler, so nothing is printed unless the application configures logging (the GUI calls
# mrpytools.core.ui.configure_logging; scripts may too, or use logging.basicConfig).
import logging as _logging

_logging.getLogger("mrpytools").addHandler(_logging.NullHandler())
