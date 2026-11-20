"""Opening a view with the last session state, and saving it (mrLastView.mat).

==============================================  ============================================
MATLAB                                          Python
==============================================  ============================================
``mrOpenWindow(viewType, mrLastView)``          :func:`mr_open_window` (non-GUI part)
  restore block (mrOpenWindow.m:104-209)        :func:`restore_last_view`
  ``loadAnatomy`` (no mrLastView)               :func:`load_first_anatomy`
``mlrLoadLastView(filename)``                   :func:`mlr_load_last_view`
``mrSaveView(v)``                               :func:`mr_save_view`
==============================================  ============================================

GUI calls that MATLAB makes on the way (scan/slice sliders, panels, refreshMLRDisplay) go to
the ``mlr.gui_set`` / ``mlr.refresh_display`` hooks, which do nothing without a GUI. Figure
creation, colormap/menu installation and plugins (mlrPlugin) are GUI matters and are skipped.

Typical non-GUI use::

    from mrpytools.core.mlr import open_session
    from mrpytools.core.lastview import mr_open_window, mr_save_view
    open_session("~/data/s001720171026")
    v = mr_open_window()            # bases, analyses, ROIs, group/scan as MATLAB left them
    ...
    mr_save_view(v)                 # writes <homeDir>/mrLastView.mat (MATLAB-readable)
"""

from __future__ import annotations

import fnmatch
import os
import sys

import numpy as np

from ..io import session as session_io
from ..io.matfile import MatStruct, as_list, is_empty
from .mlr import mlr, mr_globals
from .mlrutil import setext, stripext
from .prefs import set_pref
from .validate import isview
from .view import View, new_view, view_get, view_set, from_cell

__all__ = ["mr_open_window", "restore_last_view", "load_first_anatomy", "mlr_load_last_view",
           "mr_save_view"]


def _resolve(path: str) -> str:
    """MATLAB resolves relative names against the current directory, which for mrLoadRet is the
    session directory; we use ``mlr.home_dir``."""
    path = os.path.expanduser(os.fspath(path))
    if not os.path.isabs(path) and mlr.home_dir:
        path = os.path.join(mlr.home_dir, path)
    return path


def _filled(x) -> bool:
    """``~fieldIsNotDefined``-style test on a value: present and not empty."""
    return not is_empty(x)


# ----------------------------------------------------------------------------------------------
# mlrLoadLastView
# ----------------------------------------------------------------------------------------------
def mlr_load_last_view(filename="mrLastView.mat"):
    """[v viewSettings] = mlrLoadLastView(filename): ``(view_struct, viewSettings)`` as stored
    (MATLAB form: cells are object arrays), or ``(None, None)`` with a warning if missing."""
    path = _resolve(setext(os.fspath(filename), "mat"))
    if not os.path.isfile(path):
        mlr.warn(f"(mlrLoadLastView) Could not find {path}")
        return None, None
    return session_io.load_last_view_file(path)


# ----------------------------------------------------------------------------------------------
# mrOpenWindow
# ----------------------------------------------------------------------------------------------
def mr_open_window(view_type: str = "Volume", last_view="mrLastView.mat", figure=None):
    """view = mrOpenWindow(viewType, mrLastView) without the figure.

    ``last_view``: file name (relative to the session directory) of the saved view;
    ``None``/'' starts without it (MATLAB: pass ``[]``), loading the first ``Anatomy/*.img``.
    ``figure``: the window (or figure number) to store in ``view.figure`` before anything is
    restored, as MATLAB creates its window first -- viewSet branches that depend on a figure
    (e.g. sliceOrientation re-setting curSlice, viewSet callbacks) then run as in MATLAB.
    Returns the new :class:`View` (None if no session is open).
    """
    mr_globals()
    v = new_view(view_type)
    if v is None:
        return None
    if figure is not None:
        v.s.figure = figure      # view = viewSet(view,'figure',fig)
    # (figure, figure location, axes, multiAxis radio buttons: GUI)
    n_scans = view_get(v, "nScans")
    mlr.gui_set(v, "nScans", n_scans)
    mlr.gui_set(v, "scan", min(1, n_scans))
    mlr.gui_set(v, "nSlices", 0)
    view_set(v, "showROIs", "all perimeter")
    view_set(v, "labelROIs", 1)
    # (colormap list, 'Export for Analysis' / 'Export surface' menus, mlrPlugin: GUI)

    if not is_empty(last_view) and os.path.isfile(_resolve(f"{stripext(os.fspath(last_view))}.mat")):
        mlr.disp(f"(mrOpenWindow) Loading {last_view}")
        lv, settings = mlr_load_last_view(last_view)
        if not is_empty(lv):
            restore_last_view(v, lv, settings)
    else:
        base_loaded = load_first_anatomy(v)
        if base_loaded:
            mlr.refresh_display(v.view_num)

    # Deviation: MATLAB's mrSetPref also writes ~/.mrDefaults.mat; we only reset it in memory
    set_pref("importROIPath", "")
    return v


def restore_last_view(v: View, last_view, view_settings=None) -> View:
    """The restore block of mrOpenWindow (lines 110-208): install the saved view's bases,
    group/base/scan, analyses, per-group analyses and scan numbers, and ROIs into ``v``.

    ``last_view`` is the view struct as stored (MatStruct, cells as object arrays) or a
    :class:`View`. ``view_settings`` is the stored ``viewSettings`` (panels).
    """
    if isinstance(last_view, View):
        # deep copy: the restored view must not share (mutable) structs with a live view
        last_view = last_view.to_matlab().copy(deep=True)
    if is_empty(last_view):
        return v
    original_fields = list(last_view.keys())
    # [~,mrLastView,unknownFields] = isview(mrLastView): with 3 outputs MATLAB only adds the
    # optional fields (it removes nothing); unknown fields are those the live view lacks
    lv = last_view.copy(deep=False)
    _, filled, _ = isview(last_view)
    for f in filled.keys():
        if f not in lv:
            lv[f] = filled[f]
    unknown = _unknown_fields(lv, original_fields)
    if unknown:
        mlr.disp("(mrOpenWindow) Unknown view field(s): " + " ".join(unknown))
    # presence tests (MATLAB isfield) use lv; values come from s (from_matlab adds
    # empty analyses/ROIs fields and converts cells to lists)
    lvv = View.from_matlab(lv)          # not registered in mlr.views
    s = lvv.s

    base_loaded = False
    if "baseVolumes" in lv:
        bases = as_list(s.baseVolumes)
        if len(bases) >= 1:
            base_loaded = True
            field_added = False
            for b in bases:
                # make sure sliceOrientation is not 0 (isequal: [] is left alone)
                if "sliceOrientation" not in b and field_added:
                    # MATLAB: setting the field on element i of the struct array added it to
                    # every element, as [] -- which isequal([],0) leaves alone
                    b = b.copy(deep=False)
                    b.sliceOrientation = None
                elif "sliceOrientation" not in b or _isequal_zero(b.sliceOrientation):
                    b = b.copy(deep=False)
                    b.sliceOrientation = 1.0
                    field_added = True
                view_set(v, "newBase", b)
        else:
            base_loaded = load_first_anatomy(v)

    view_set(v, "curGroup", s.curGroup)
    mlr.gui_set(v, "nScans", view_get(v, "nScans"))
    if base_loaded:
        view_set(v, "curBase", s.curBase)
        view_set(v, "curScan", s.curScan)
        view_set(v, "displayGyrusSulcusBoundary", view_get(lvv, "displayGyrusSulcusBoundary"))

    if "analyses" in lv:
        for a in s.analyses:
            view_set(v, "newAnalysis", a)
        view_set(v, "curAnalysis", s.curAnalysis)

    if "loadedAnalyses" in lv:
        for g, analyses in enumerate(s.loadedAnalyses, start=1):
            view_set(v, "loadedAnalyses", analyses, g)

    if "groupScanNum" in lv and not is_empty(s.groupScanNum):
        gsn = np.ravel(np.asarray(s.groupScanNum, dtype=float), order="F")
        for g, n in enumerate(gsn, start=1):
            view_set(v, "groupScanNum", float(n), g)

    if "ROIs" in lv:
        for roi in as_list(s.ROIs):
            view_set(v, "newROI", roi)
        view_set(v, "currentROI", s.curROI)
        if "showROIs" in s and _filled(s.showROIs):
            view_set(v, "showROIs", s.showROIs)
        if "labelROIs" in s and _filled(s.labelROIs):
            view_set(v, "labelROIs", s.labelROIs)
        if "roiGroup" in s and _filled(s.roiGroup):
            view_set(v, "roiGroup", list(s.roiGroup))

    # panels that were hidden
    if isinstance(view_settings, MatStruct) and "panels" in view_settings:
        for panel in from_cell(view_settings.panels):
            p = from_cell(panel)
            # if ~panels{i}{4}: hides only a non-empty, all-zero flag (~[] is [] -> false)
            if len(p) >= 4 and not is_empty(p[3]) and not np.any(np.asarray(p[3])):
                mlr.gui_set(v, "hidePanel", p[0])
                # (mlrAdjustGUI(view,'set',panelName,'Checked','off'): GUI)
    mlr.refresh_display(v.view_num)
    return v


def _is_number(x) -> bool:
    return isinstance(x, (int, float, np.number)) and not isinstance(x, (bool, np.bool_))


def _isequal_zero(x) -> bool:
    """MATLAB ``isequal(x, 0)`` (true for a numeric or logical scalar equal to 0)."""
    if x is None or isinstance(x, str):
        return False
    a = np.asarray(x)
    return a.size == 1 and a.dtype.kind in "biuf" and float(a.ravel()[0]) == 0


def _unknown_fields(lv: MatStruct, original_fields) -> list[str]:
    """isview's unknownFields: setdiff(fields of the stored view, fields of the live view
    MLR.views{viewNum}); [] when viewNum does not name a live view."""
    vn = lv.get("viewNum")
    if is_empty(vn) or isinstance(vn, str) or not _is_number(np.ravel(vn)[0]):
        return []          # isview: ~isnumeric(viewNum) -> return (unknownFields = [])
    n = int(np.ravel(vn)[0])
    if n < 1 or n > len(mlr.views) or mlr.views[n - 1] is None:
        return []
    live = set(mlr.views[n - 1].s.keys())
    return sorted(f for f in original_fields if f not in live)


def load_first_anatomy(v: View) -> bool:
    """loadAnatomy (subfunction of mrOpenWindow): with no saved view, load the first
    ``Anatomy/*.img`` (coronal, middle slice for a volume) and switch to the last group.
    Returns baseLoaded."""
    from ..io.anat import load_anat
    anat_dir = view_get(v, "anatomyDir")
    # dir('Anatomy/*.img'). Deviation: dot files (e.g. AppleDouble '._x.img' on Box/SMB
    # volumes, which MATLAB would try and fail to load) and directories are skipped; the
    # match is case-insensitive on macOS like MATLAB's dir there
    try:
        entries = os.listdir(anat_dir)
    except OSError:
        entries = []
    fold = (lambda x: x.lower()) if sys.platform == "darwin" else (lambda x: x)
    names = sorted(f for f in entries if fnmatch.fnmatchcase(fold(f), "*.img")
                   and not f.startswith(".") and os.path.isfile(os.path.join(anat_dir, f)))
    if not names:
        return False
    load_anat(v, names[0])
    if view_get(v, "baseType") == 0:
        view_set(v, "sliceOrientation", "coronal")
        base_dims = np.ravel(view_get(v, "baseDims"))
        idx = view_get(v, "baseSliceIndex")
        view_set(v, "curSlice", float(np.floor(base_dims[idx - 1] / 2)))
    view_set(v, "curGroup", view_get(v, "numberOfGroups"))
    return True


# ----------------------------------------------------------------------------------------------
# mrSaveView
# ----------------------------------------------------------------------------------------------
def mr_save_view(v: View, home_dir=None, compress: bool = False) -> str:
    """mrSaveView(v): write ``view`` and ``viewSettings`` to ``<homeDir>/mrLastView.mat``.

    ``home_dir`` (Python extension) writes elsewhere; ``compress=True`` writes a compressed v7
    file instead of MATLAB's uncompressed -V6 one (MATLAB reads both). Returns the path.
    """
    # (mrSetFigLoc('mrLoadRetGUI', figure position): GUI)
    view_settings = MatStruct()
    view_settings.panels = mlr.panels          # MLR.panels or [] (None)
    if home_dir is None:
        home_dir = view_get(v, "homeDir")
    view = v.to_matlab()
    # view.figure = mlrGetFignum(view): a figure number or [] (never a handle object)
    fig = view.get("figure")
    if _is_number(fig):
        view.figure = float(fig)
    elif not (isinstance(fig, np.ndarray) and fig.dtype.kind in "iuf"):
        view.figure = None
    view_settings.version = 2.0
    try:
        return session_io.save_last_view(home_dir, view, view_settings, compress=compress)
    except Exception as e:   # MATLAB: mrErrorDlg('(mrQuit) Could not save mrLastView.mat')
        from .viewget_analysis import MatlabError
        raise MatlabError(f"(mrQuit) Could not save mrLastView.mat: {e}") from e
