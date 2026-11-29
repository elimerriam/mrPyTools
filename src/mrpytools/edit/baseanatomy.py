"""File > Base anatomy commands of the registry's section (plugins/builtin.py): Use current scan
(mrLoadRetGUI.m:739 useCurrentScanMenuItem_Callback) and Export surface (mrOpenWindow.m:96 ->
mlrExportSurface.m -> mlrExportOFF.m, io/surfexport.py).

Each is callable from a script without dialogs (a file name given) and asks through ``mlr.ui``
otherwise."""

from __future__ import annotations

import os

import numpy as np

from ..core.mlr import mlr
from ..core.mlrutil import get_last_dir, setext
from ..core.view import view_get
from ..io.matfile import is_empty

__all__ = ["use_current_scan", "mlr_export_surface", "surface_base", "matlab_squeeze",
           "EXPORT_TITLE", "EXPORT_FILTER"]

#: the title of mlrExportSurface's file dialog (mlrExportSurface.m:31)
EXPORT_TITLE = "Export surface to Wavefront obj file"
#: its filters: MATLAB's Wavefront obj, and the STL that mlrExportOFF also writes
EXPORT_FILTER = "Wavefront obj (*.obj);;STL (*.stl)"


def _pwd() -> str:
    """MATLAB's ``pwd`` in mrLoadRet's dialogs: the session directory, where mrLoadRet runs."""
    return mlr.home_dir if mlr.is_open and mlr.home_dir else os.getcwd()


def use_current_scan(v):
    """File > Base anatomy > Use current scan (useCurrentScanMenuItem_Callback): the current
    scan's time series loaded as a base anatomy -- ``loadAnat(v, getLastDir(tSeriesPathStr),
    fileparts(tSeriesPathStr))`` (io/anat.py load_anat; a 4-D series asks which frame, 0 for the
    mean of all) -- and the display refreshed. MATLAB's warning when the file is not there.
    Returns the new base's name, or None (nothing loaded)."""
    from ..io.anat import load_anat
    path = view_get(v, "tSeriesPathStr", view_get(v, "curScan"))
    if is_empty(path) or not os.path.isfile(str(path)):
        mlr.warn("(mrLoadRetGUI) Could not find tSeries %s" % ("" if is_empty(path) else path))
        return None
    path = str(path)
    before = _current_base_data(v)
    load_anat(v, get_last_dir(path), os.path.dirname(path))
    mlr.refresh_display(view_get(v, "viewNum"))
    if _current_base_data(v) is before:
        return None                    # (cancelled, refused, or newBase's name question cancelled)
    return view_get(v, "baseName")


def _current_base_data(v):
    """The data array of the view's current base (None without one): a new array once loadAnat
    added a base or replaced one of the same name."""
    b = view_get(v, "currentBase")
    if is_empty(b):
        return None
    return v.s.baseVolumes[int(b) - 1].get("data")


def surface_base(v) -> bool:
    """Export surface's enabling rule: the current base is a surface (viewSet curBase enables
    the item for baseType 2, viewSet.m:853-866; mrOpenWindow starts it disabled)."""
    if v is None or is_empty(view_get(v, "currentBase")):
        return False
    bt = view_get(v, "baseType")
    return not is_empty(bt) and int(bt) == 2


def matlab_squeeze(a):
    """MATLAB ``squeeze``: the array without its singleton dimensions, at least 2-D (a column
    when one dimension is left: squeeze of 1 x 1 x 3 is 3 x 1); 2-D arrays as they are."""
    a = np.asarray(a)
    if a.ndim <= 2:
        return a
    s = np.squeeze(a)
    if s.ndim == 0:
        return s.reshape(1, 1)
    if s.ndim == 1:
        return s.reshape(-1, 1)
    return s


def mlr_export_surface(v, filename=None):
    """``mlrExportSurface(v)`` (File > Base anatomy > Export surface): the current base's surface
    -- viewGet 'baseSurface': its vertices at the base's cortical depth, x and y swapped as
    MATLAB displays them -- with the vertex colours on screen (refreshMLRDisplay's image of the
    base, ``squeeze``d: the base's colours with the overlays blended in, n x 3; render/
    display.py) written by mlrExportOFF (io/surfexport.py) to ``filename`` -- asked with
    MATLAB's file dialog ('Export surface to Wavefront obj file', '<base name>.obj' in the
    session's folder; the dialog also offers .stl, which mlrExportOFF writes without colours)
    when not given. Returns the file written, or None (cancelled, or mlrExportOFF wrote
    nothing)."""
    from ..io.surfexport import mlr_export_off
    from ..render.display import refresh_display
    if filename is None:
        name = view_get(v, "baseName")
        start = os.path.join(_pwd(), setext(str(name if not is_empty(name) else ""), "obj"))
        filename = mlr.ui.put_file(EXPORT_TITLE, start_path=start, filterspec=EXPORT_FILTER)
        if not filename:
            return None
    s = view_get(v, "baseSurface")
    with mlr.ui.wait_cursor():
        out = refresh_display(v)
        img = out.img if out is not None else None
        vertex_colors = None if img is None or isinstance(img, list) else matlab_squeeze(img)
        return mlr_export_off(os.fspath(filename), s, vertex_colors)
