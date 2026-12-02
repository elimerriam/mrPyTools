"""Opening a view with the last session state, and saving it (mrLastView.mat).

==============================================  ============================================
MATLAB                                          Python
==============================================  ============================================
``mrOpenWindow(viewType, mrLastView)``          :func:`mr_open_window` (non-GUI part)
``mrOpenWindow('',[])`` (Window > New Window)    ``mr_open_window(last_view=None, figure=w)``
  restore block (mrOpenWindow.m:104-209)        :func:`restore_last_view`
  ``loadAnatomy`` (no mrLastView)               :func:`load_first_anatomy`
``mlrLoadLastView(filename)``                   :func:`mlr_load_last_view`
``mrSaveView(v)``                               :func:`mr_save_view`
==============================================  ============================================

Not in MATLAB, so that a mrLastView.mat never names a group or scan its mrSession.mat lacks
(MATLAB's mrOpenWindow stops in mrErrorDlg on such a group): :func:`mr_save_view` fits the view
to the mrSession.mat on disk when that may differ from the session in memory (a declined save,
another program's change; :func:`fit_view_to_groups`), and :func:`restore_last_view` shows the
nearest group or scan, with a warning, when the file names one the session lacks.

GUI calls that MATLAB makes on the way (scan/slice sliders, refreshMLRDisplay) go to the
``mlr.gui_set`` / ``mlr.refresh_display`` hooks, which do nothing without a GUI. Figure creation
and colormap/menu installation are GUI matters and are skipped. With a window (``figure=``) the
plugins' view installs run where mrOpenWindow runs mlrPlugin (plugins/registry.py
run_view_installs); the panels they add are core/panels.py's model, whose hidden ones
mrLastView.mat's viewSettings.panels records and the restore hides again.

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

from ..io import matfile
from ..io import session as session_io
from ..io.matfile import MatStruct, MatStructArray, as_list, is_empty
from ..io.writeguard import ReadOnlySessionError
from .mlr import mlr, mr_globals
from .mlrutil import setext, stripext
from .prefs import set_pref
from .validate import isview
from .view import View, new_view, view_get, view_set, from_cell

__all__ = ["mr_open_window", "restore_last_view", "load_first_anatomy", "mlr_load_last_view",
           "mr_save_view", "fit_view_to_groups"]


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

    ``view_type``: empty is 'Volume' (MATLAB's ``ieNotDefined('viewType')``: Window > New Window
    calls ``mrOpenWindow('',[])``). ``last_view``: file name (relative to the session directory)
    of the saved view; ``None``/'' starts without it (MATLAB: pass ``[]``), loading the first
    ``Anatomy/*.img``. ``figure``: the window (or figure number) to store in ``view.figure``
    before anything is restored, as MATLAB creates its window first -- viewSet branches that
    depend on a figure (e.g. sliceOrientation re-setting curSlice, viewSet callbacks) then run as
    in MATLAB, the loaded plugins' view installs (mlrPlugin) run before the restore, and the GUI
    calls on the way (mlrGuiSet, refreshMLRDisplay) reach that window (core/windows.py).
    Returns the new :class:`View` (None if no session is open).
    """
    mr_globals()
    v = new_view(view_type or "Volume")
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
    # (colormap list, 'Export for Analysis' / 'Export surface' menus: GUI)
    # Add plugins (mrOpenWindow.m:101, mlrPlugin(view)): each loaded plugin's install for this
    # view -- its panels and controls (core/panels.py) and viewSet callbacks -- before
    # mrLastView.mat is restored, so that those callbacks follow the bases as they are installed.
    # Only with a window: a script or test that opens a view without one calls a plugin's install
    # itself (plugins/registry.py register_view_install)
    if figure is not None:
        from ..plugins.registry import run_view_installs
        run_view_installs(v)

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

    # Deviation (robust opening): MATLAB's viewSet stops in mrErrorDlg on a group number beyond
    # the session's groups (a mrLastView.mat older than mrSession.mat: written while another
    # program had more groups, or after a declined save). The nearest group is shown instead,
    # with a warning, without the analyses and scan saved for the other group.
    cur_group, same_group = _restorable_group(v, s.curGroup)
    if cur_group is not None:
        view_set(v, "curGroup", cur_group)
    mlr.gui_set(v, "nScans", view_get(v, "nScans"))
    if base_loaded:
        view_set(v, "curBase", s.curBase)
        if same_group:
            view_set(v, "curScan", _restorable_scan(v, s.curScan))
        view_set(v, "displayGyrusSulcusBoundary", view_get(lvv, "displayGyrusSulcusBoundary"))

    if "analyses" in lv and same_group:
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

    # panels that were hidden (mrOpenWindow.m:192-203)
    if isinstance(view_settings, MatStruct) and "panels" in view_settings:
        from .panels import hide_panel
        for panel in from_cell(view_settings.panels):
            p = from_cell(panel)
            # if ~panels{i}{4}: hides only a non-empty, all-zero flag (~[] is [] -> false)
            if len(p) >= 4 and not is_empty(p[3]) and not np.any(np.asarray(p[3])):
                hide_panel(v, str(p[0]))    # mlrGuiSet(view,'hidePanel',panelName): the model
                # (mlrAdjustGUI(view,'set',panelName,'Checked','off'): the window's View menu
                #  item follows the panel's visibility)
    mlr.refresh_display(v.view_num)
    return v


def _is_number(x) -> bool:
    return isinstance(x, (int, float, np.number)) and not isinstance(x, (bool, np.bool_))


def _scalar(x):
    """The first value of a numeric ``x`` as a float; None if empty, NaN or not a number."""
    if x is None or isinstance(x, str):
        return None
    a = np.ravel(np.asarray(x))
    if a.size == 0 or a.dtype.kind not in "biuf":
        return None
    val = float(a[0])
    return None if np.isnan(val) else val


def _restorable_group(v, saved):
    """``(group, same)``: the saved group number if the session has that group (``same``), else
    the nearest group, with a warning (None: the session has no group at all)."""
    n = int(view_get(v, "nGroups") or 0)
    g = _scalar(saved)
    if g is not None and 1 <= g <= n:
        return g, True
    shown = "no group" if g is None else f"group {g:g}"
    if n == 0:
        mlr.warn(f"(mrOpenWindow) mrLastView.mat names {shown}, but the session has no groups")
        return None, False
    near = int(min(max(round(g) if g is not None else 1, 1), n))
    mlr.warn(f"(mrOpenWindow) mrLastView.mat names {shown}, but the session has {n} group"
             f"{'s' if n != 1 else ''} (mrLastView.mat was saved for another version of "
             f"mrSession.mat): showing group {near} ({view_get(v, 'groupName', near)}) instead, "
             "without the scan and analyses saved for the other group")
    return float(near), False


def _restorable_scan(v, saved):
    """The saved scan number if the current group has it (MATLAB's viewSet accepts 0 to
    nScans), else the nearest scan, with a warning."""
    n = int(view_get(v, "nScans") or 0)
    sc = _scalar(saved)
    if sc is not None and 0 <= sc <= n:
        return sc
    near = int(min(max(round(sc) if sc is not None else 1, 1), n)) if n else 0
    mlr.warn(f"(mrOpenWindow) mrLastView.mat names scan "
             f"{'[]' if sc is None else f'{sc:g}'} of group {view_get(v, 'groupName')}, which has "
             f"{n} scan{'s' if n != 1 else ''}: showing scan {near}")
    return float(near)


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
def mr_save_view(v: View, home_dir=None, compress: bool = False) -> str | None:
    """mrSaveView(v): write ``view`` and ``viewSettings`` to ``<homeDir>/mrLastView.mat``.

    ``home_dir`` (Python extension) writes elsewhere; ``compress=True`` writes a compressed v7
    file instead of MATLAB's uncompressed -V6 one (MATLAB reads both). Returns the path.

    Not in MATLAB: mrLastView.mat is made to fit the mrSession.mat beside it. When that file may
    differ from the session in memory -- a save of it was declined (``mlr.unsaved_change``),
    another program changed it, or it is not the file mrPyTools read -- the view's current
    group and scan, its loaded analyses and the scan remembered for each group are mapped onto
    the file's groups (by name) and scans (by file name), and the analyses of a current group
    the file lacks are left out, with a warning (:func:`fit_view_to_groups`): MATLAB (viewSet
    curGroup -> mrErrorDlg) could not open the session otherwise. If that file cannot be read
    (a MAT v7.3 file), mrLastView.mat is not written: a warning, and None is returned. A failed
    write raises MatlabError (mrErrorDlg's text), except in a session open read-only, whose
    ReadOnlySessionError goes on as it is -- nothing written, reported as a warning (declined).
    """
    # (mrSetFigLoc('mrLoadRetGUI', figure position): GUI)
    from .panels import panels_cells
    view_settings = MatStruct()
    # MLR.panels: {name, handle, percentSize, visible} per panel (the handle saved as []), or []
    # without panels; the view's panels (MATLAB writes every panel of MLR.panels -- the same
    # with one window)
    view_settings.panels = panels_cells(v)
    if home_dir is None:
        home_dir = view_get(v, "homeDir")
    s = v.s
    file_groups, problem = _session_groups_to_fit(home_dir)
    if problem is not None:
        mlr.warn(f"(mrSaveView) mrLastView.mat was not written: {problem}")
        return None
    if file_groups is not None:
        s = s.copy(deep=False)
        notes = fit_view_to_groups(s, mlr.groups, file_groups)
        if notes:
            mlr.warn("(mrSaveView) mrLastView.mat was fitted to the mrSession.mat on disk, which "
                     "differs from mrPyTools' session: " + "; ".join(notes))
    view = View(s).to_matlab()
    # view.figure = mlrGetFignum(view): a figure number or [] (never a handle object)
    fig = view.get("figure")
    if _is_number(fig):
        view.figure = float(fig)
    elif not (isinstance(fig, np.ndarray) and fig.dtype.kind in "iuf"):
        view.figure = None
    view_settings.version = 2.0
    try:
        return session_io.save_last_view(home_dir, view, view_settings, compress=compress)
    except ReadOnlySessionError:
        raise                # (a session open read-only: kept as it is -- 'declined', a warning)
    except Exception as e:   # MATLAB: mrErrorDlg('(mrQuit) Could not save mrLastView.mat')
        from .viewget_analysis import MatlabError
        raise MatlabError(f"(mrQuit) Could not save mrLastView.mat: {e}") from e


def _session_groups_to_fit(home_dir):
    """``(groups, problem)``: the groups of ``<home_dir>/mrSession.mat`` when that file may
    differ from the session in memory (else None), or why it cannot be read (else None)."""
    path = os.path.join(os.fspath(home_dir), "mrSession.mat")
    try:
        with open(path, "rb") as f:
            data = f.read()
            st = os.fstat(f.fileno())
    except FileNotFoundError:
        return None, None                   # no session file there: nothing to fit to
    except OSError as e:
        return None, f"{path} cannot be read ({e})"
    current = session_io.SessionStamp.of_bytes(path, data, st)
    stamp = mlr.session_stamp
    if (mlr.unsaved_change is None and stamp is not None and current.path == stamp.path
            and current.same_content(stamp)):
        return None, None                   # the file mrPyTools read or last wrote
    if current.hdf5:
        return None, ("mrSession.mat is now a MAT v7.3 file, which mrPyTools cannot read to fit "
                      "mrLastView.mat to it")
    try:
        groups = matfile.loadmat(data).get("groups")
    except Exception as e:  # noqa: BLE001
        return None, f"mrSession.mat cannot be read ({type(e).__name__}: {e})"
    if not as_list(groups):
        return None, "mrSession.mat has no groups"
    return groups, None


def fit_view_to_groups(s: MatStruct, mem_groups, file_groups) -> list:
    """Make the view struct ``s`` (a shallow copy of a live view's, Python form: lists) refer to
    the groups of a mrSession.mat (``file_groups``) instead of those in memory (``mem_groups``):
    groups are matched by name and scans by file name, as io/session.py session_differences
    does. Sets curGroup and curScan (the nearest group, its first scan, if the current group is
    not in the file -- then without its analyses), and loadedAnalyses, groupScanNum and
    groupSettings with one entry per group of the file. Fields are replaced, never modified in
    place. Returns notes on what changed (empty if the two agree)."""
    mem, disk = as_list(mem_groups), as_list(file_groups)
    mem_names = [str(g.get("name")) for g in mem]
    disk_names = [str(g.get("name")) for g in disk]
    disk_files = [[str(sp.get("fileName")) for sp in as_list(g.get("scanParams"))] for g in disk]

    def to_disk(gi):
        """1-based group in memory -> 1-based group of the file, or None."""
        if 1 <= gi <= len(mem) and mem_names[gi - 1] in disk_names:
            return disk_names.index(mem_names[gi - 1]) + 1
        return None

    def scan_on_disk(gi, si, dj):
        """Scan ``si`` of group ``gi`` in memory -> its number in group ``dj`` of the file (by
        file name; else the nearest scan; 0 stays 0)."""
        n = len(disk_files[dj - 1])
        sps = as_list(mem[gi - 1].get("scanParams")) if 1 <= gi <= len(mem) else []
        if 1 <= si <= len(sps):
            name = str(sps[si - 1].get("fileName"))
            if name in disk_files[dj - 1]:
                return disk_files[dj - 1].index(name) + 1
        return min(max(si, 1), n) if (n and si) else 0

    notes = []
    missing = [n for n in mem_names if n not in disk_names]
    if missing:
        notes.append("not in the file: group" + ("s " if len(missing) > 1 else " ")
                     + ", ".join(missing))
    cg = int(_scalar(s.get("curGroup")) or 1)
    cs = int(_scalar(s.get("curScan")) or 0)
    dj = to_disk(cg)
    if dj is None:
        dj = min(max(cg, 1), len(disk))
        new_cs = 1 if disk_files[dj - 1] else 0
        s.analyses = []
        s.curAnalysis = None
        notes.append(f"the current group, {mem_names[cg - 1] if 1 <= cg <= len(mem) else cg}, is "
                     f"group {disk_names[dj - 1]} instead, without its analyses")
    else:
        new_cs = scan_on_disk(cg, cs, dj)
        if dj != cg:
            notes.append(f"group {disk_names[dj - 1]} is group {dj} in the file, not {cg}")
        if new_cs != cs:
            notes.append(f"the current scan, {cs}, is scan {new_cs} in the file")
    s.curGroup = float(dj)
    s.curScan = float(new_cs)
    la = s.get("loadedAnalyses")
    if isinstance(la, (list, tuple)) and len(la):
        fitted = [None] * len(disk)
        for gi, x in enumerate(la, start=1):
            j = to_disk(gi)
            if j is not None:
                fitted[j - 1] = x
        s.loadedAnalyses = fitted
    gsn = s.get("groupScanNum")
    if not is_empty(gsn):
        old = np.ravel(np.asarray(gsn, dtype=float), order="F")
        fitted = np.zeros((1, len(disk)))
        for gi, x in enumerate(old, start=1):
            j = to_disk(gi)
            if j is not None and x > 0:
                fitted[0, j - 1] = scan_on_disk(gi, int(x), j)
        s.groupScanNum = fitted
    gs = s.get("groupSettings")
    if isinstance(gs, (MatStruct, MatStructArray)) and gs.size:
        fields = list(gs.fieldnames)
        fitted = [MatStruct({f: None for f in fields}) for _ in disk]
        for gi, e in enumerate(as_list(gs), start=1):
            j = to_disk(gi)
            if j is not None:
                fitted[j - 1] = e
        s.groupSettings = MatStructArray(fitted, fields, (1, len(fitted)))
    return notes
