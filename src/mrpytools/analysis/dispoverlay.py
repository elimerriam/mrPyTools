"""mrDispOverlay (mrLoadRet/Analysis/QuickAnalysis/mrDispOverlay.m): maps installed as overlays
-- in a new analysis, or in the view's current analysis, or in an analysis passed in -- and the
analysis saved when asked.

    v, analysis = mr_disp_overlay(maps, scanNum, groupNum, v=None, overlayNames=[...],
                                  saveName='myAnal', range=(-1, 1), clip=(0.1, -0.1), ...)

Arguments as MATLAB's: ``overlay`` one map (x, y, z: the scan's dimensions) or a list of maps;
``scan_num`` one scan (several maps: several overlays of that scan) or a list of scans (a map per
scan, or one map for all of them); ``group_num`` a group number -- or name -- or an analysis
struct, into which the overlays are installed (MATLAB's ``mrDispOverlay(map, 1, erAnal)``); ``v``
the view (None: a new view, deleted at the end when the analysis is saved). The options are
MATLAB's, by their MATLAB names: ``overlayName``, ``overlayNames``, ``cmap``, ``colormapType``,
``range``, ``clip``, ``interrogator``, ``analName``, ``d``, ``params`` (MATLAB's ``'params.x', x``:
a struct or dict copied into each overlay's params) and ``saveName``. A ``range`` / ``clip``
given as a list of numbers is one range (MATLAB's [a b]); a list of pairs (or a cell) one per
overlay, the missing ones the first's; likewise a list of colormaps or of colormap types.

With no current analysis in the view (MATLAB's "bogus analysis") a new one is made: name and
type ``analName`` (default 'mrDispOverlayAnal'), function and guiFunction '', params.scanNum,
reconcileFunction 'defaultReconcileParams', the overlays (function '', reconcileFunction
'defaultReconcileParams', alpha 1, data a cell as long as the group has scans), curOverlay 1 and
``d`` in the scan's place of ``analysis.d``. Otherwise the overlays (and ``d``: viewSet newd) go
into the current analysis -- which ``saveName`` then renames and saves, as MATLAB's.
Defaults as MATLAB's: the colormap the brightest 256 colours of hot(312), colormapType
'setRangeToMax', range and clip the smallest and largest value of all the maps, overlay name
'mrDispOverlay' (numbered for several), interrogator 'timecoursePlot'.

Differences from MATLAB (docs/differences.md "Concatenate: projectOutMeanVector"):

* ``v`` None without ``saveName``: MATLAB starts mrLoadRet (its window) and installs the overlays
  there; a function here cannot open the window, so the overlays go into a new view, which is
  returned (a script shows it with the GUI's own means).
* Installing into an analysis passed in, MATLAB means to take the interrogator of the analysis'
  overlay of the same name (mrDispOverlay.m:167-177), but never sets ``interrogatorFound``, so the
  overlay always gets 'timecoursePlot' -- kept, a visible quirk (the plot a click shows, no
  number); ``fix_interrogator=True`` takes that overlay's interrogator (else 'timecoursePlot').
  An analysis without an overlays field leaves ``interrogator`` undefined in MATLAB (an error):
  'timecoursePlot' here.
* No maps and a new analysis: MATLAB's ``dateString`` is never set (an error); the date is now.
* ``d`` with several scans: ``d{scanNum} = d`` fails in MATLAB; here a clear error.
"""

from __future__ import annotations

import numpy as np

from ..core.mlr import mlr
from ..core.mlrutil import datestr_now, fix_bad_chars
from ..core.view import delete_view, new_view, view_get, view_set
from ..io.matfile import MatStruct, MatStructArray, is_empty
from ..mlab import cell_row, hot

__all__ = ["mr_disp_overlay", "OPTIONS"]

#: the options mrDispOverlay reads (evalargs' names)
OPTIONS = ("overlayName", "overlayNames", "cmap", "colormapType", "range", "clip", "interrogator",
           "analName", "d", "params", "saveName")


def _is_number(x) -> bool:
    if isinstance(x, (bool, np.bool_, str)):
        return False
    try:
        a = np.asarray(x)
    except Exception:  # noqa: BLE001
        return False
    return a.dtype.kind in "iuf" and a.size == 1


def _cell_array(x, kind) -> list:
    """cellArray(x) for the options: a cell (an object array) as its items; a list or tuple as
    one value when it is one -- ``kind`` 'pair' (range, clip): a list of numbers; 'map' (cmap):
    a list of rows, not a list of 2-D colormaps -- else as its items; anything else one item."""
    if isinstance(x, np.ndarray) and x.dtype == object:
        return list(x.ravel(order="F"))
    if isinstance(x, (list, tuple)):
        if kind == "pair" and x and all(_is_number(e) for e in x):
            return [np.asarray(x, dtype=float).reshape(1, -1)]
        if kind == "map" and x and not all(isinstance(e, np.ndarray) and e.ndim == 2
                                           for e in x):
            return [np.asarray(x, dtype=float)]
        return list(x)
    return [x]


def _pair(x):
    return np.asarray(x, dtype=float).reshape(1, -1)


def _maps(overlay) -> list:
    """cellArray(overlay): a list (or a cell) of maps, or one map."""
    if overlay is None:
        return []
    if isinstance(overlay, (list, tuple)):
        return list(overlay)
    if isinstance(overlay, np.ndarray) and overlay.dtype == object:
        return list(overlay.ravel(order="F"))
    return [overlay]


def _scans(scan_num) -> list:
    if scan_num is None or is_empty(scan_num):
        return []
    return [int(round(float(s))) for s in np.ravel(np.asarray(scan_num, dtype=float))]


def mr_disp_overlay(overlay, scan_num, group_num, v=None, *, fix_interrogator=False, **options):
    """``[v, analysis] = mrDispOverlay(overlay, scanNum, groupNum|analysis, <v>, options...)``;
    returns ``(v, analysis)`` -- the view (None when it was made here and deleted) and the
    installed analysis (None when nothing was installed). Module docstring for the arguments;
    ``fix_interrogator`` (not in MATLAB): with an analysis passed in and no ``interrogator``
    option, the interrogator of its overlay of the same name (MATLAB: always 'timecoursePlot')."""
    unknown = sorted(set(options) - set(OPTIONS))
    if unknown:
        raise TypeError(f"(mrDispOverlay) unknown option(s): {', '.join(unknown)} "
                        f"(known: {', '.join(OPTIONS)})")
    opt = options.get
    save_name = opt("saveName")
    view_should_be_deleted = False
    viewing = False
    if v is None:
        v = new_view()
        if v is None:
            raise RuntimeError("(mrDispOverlay) No session open: cannot make a view")
        view_should_be_deleted = save_name is not None
    elif not is_empty(view_get(v, "fignum")):
        viewing = True

    anal = None
    if isinstance(group_num, MatStruct):                     # an analysis struct was passed
        anal = group_num
        group_num = view_get(v, "groupNum", anal.groupName)
        view_set(v, "curGroup", group_num)
        view_set(v, "newAnalysis", anal)
    if isinstance(group_num, str):
        name = group_num
        group_num = view_get(v, "groupNum", name)
        if is_empty(group_num):
            raise ValueError(f"(mrDispOverlay) No group {name}")
    group_num = int(np.ravel(group_num)[0])
    scans = _scans(scan_num)
    if not scans:
        raise ValueError("(mrDispOverlay) No scan given (MATLAB's scanNum(1) fails)")
    view_set(v, "curGroup", group_num)
    mlr.gui_set(v, "scanText", scans[0])
    group_name = view_get(v, "groupName", group_num)

    maps = [np.asarray(m) for m in _maps(overlay)]
    lo, hi = np.inf, -np.inf
    for m in maps:                                           # MATLAB's min/max ignore NaN
        if m.size:
            lo = float(np.fmin(lo, np.nanmin(m) if np.any(~np.isnan(m)) else np.nan))
            hi = float(np.fmax(hi, np.nanmax(m) if np.any(~np.isnan(m)) else np.nan))

    cmap = opt("cmap")
    if cmap is None:
        cmap = hot(312)[-256:]                    # a little bit less on the dark end
    colormap_type = opt("colormapType") or "setRangeToMax"
    rng = opt("range")
    if rng is None:
        rng = [lo, hi]
    clip = opt("clip")
    if clip is None:
        clip = [lo, hi]
    anal_name = opt("analName") or "mrDispOverlayAnal"
    overlay_names = opt("overlayNames")
    overlay_names = None if overlay_names is None else list(_cell_array(overlay_names, "text"))
    overlay_name = opt("overlayName")
    if overlay_name is None:
        overlay_name = "mrDispOverlay" if not overlay_names else str(overlay_names[0])
    overlay_name = fix_bad_chars(str(overlay_name))

    interrogator = opt("interrogator")
    if interrogator is None:
        # mrDispOverlay.m:163-179: never sets interrogatorFound, so an analysis passed in gives
        # 'timecoursePlot' too (kept); fix_interrogator: its overlay of that name's interrogator
        interrogator = "timecoursePlot"
        if anal is not None and fix_interrogator and "overlays" in anal \
                and not is_empty(anal.overlays):
            for o in anal.overlays:
                if str(o.get("name")) == overlay_name and not is_empty(o.get("interrogator")):
                    interrogator = str(o.interrogator)

    ranges = [_pair(x) for x in _cell_array(rng, "pair")]
    clips = [_pair(x) for x in _cell_array(clip, "pair")]
    cmaps = [np.asarray(x, dtype=float) for x in _cell_array(cmap, "map")]
    types = [str(x) for x in _cell_array(colormap_type, "text")]
    if len(scans) == 1:
        n_overlays = len(maps)
        if overlay_names is None:
            overlay_names = [f"{overlay_name}{i}" for i in range(1, n_overlays + 1)]
        overlay_names = list(overlay_names) + [f"{overlay_name}{i}"
                                               for i in range(len(overlay_names) + 1,
                                                              n_overlays + 1)]
        for lst in (ranges, clips, cmaps, types):
            lst.extend(lst[0] for _ in range(len(lst), n_overlays))
    else:
        n_overlays = 1
    mlr.disp(f"(mrDispOverlay) Num overlays: {n_overlays}")

    n_scans = int(view_get(v, "nScans", group_num) or 0)
    extra = options.get("params")
    date = datestr_now()
    built = []
    for k in range(n_overlays):
        o = MatStruct()
        o.name = overlay_name if n_overlays == 1 else str(overlay_names[k])
        o.function = ""
        o.groupName = group_name
        o.reconcileFunction = "defaultReconcileParams"
        data = np.empty((1, n_scans), dtype=object)
        o.data = data
        p = MatStruct()
        if isinstance(extra, (MatStruct, dict)):
            for f, val in extra.items():
                p[f] = val
        p.scanNum = None
        o.params = p
        o.date = date
        o.range = ranges[k]
        o.clip = clips[k]
        o.colormap = cmaps[k]
        o.alpha = 1.0
        o.colormapType = types[k]
        o.interrogator = interrogator
        if n_overlays > 1:
            data[0, scans[0] - 1] = maps[k]
            p.scanNum = float(scans[0])
        else:
            nums = []
            for i, s in enumerate(scans):
                if len(maps) > i:
                    data[0, s - 1] = maps[i]
                elif len(maps) == 1:
                    mlr.disp(f"(mrDispOverlay) Only 1 overlay passed in. Installing that overlay "
                             f"for scan {s}")
                    data[0, s - 1] = maps[0]
                else:
                    mlr.disp(f"(mrDispOverlay) Only {len(maps)} overlays found for {len(scans)} "
                             "scans")
                    if view_should_be_deleted:
                        delete_view(v)
                        v = None
                    return v, None
                nums.append(float(s))
            p.scanNum = np.asarray(nums, dtype=float).reshape(1, -1) if len(nums) != 1 \
                else nums[0]
        built.append(o)

    d = options.get("d")
    has_d = "d" in options
    if is_empty(view_get(v, "curAnalysis")):
        a = MatStruct()                                      # a bogus analysis
        a.name = anal_name
        a.type = anal_name
        a.groupName = group_name
        a.function = ""
        a.guiFunction = ""
        a.params = MatStruct(scanNum=float(scans[0]) if len(scans) == 1
                             else np.asarray(scans, dtype=float).reshape(1, -1))
        a.reconcileFunction = "defaultReconcileParams"
        a.overlays = MatStructArray(built, built[0].fieldnames, (1, len(built))) if maps else None
        a.curOverlay = 1.0
        a.date = date
        if has_d:
            if len(scans) != 1:
                raise ValueError("(mrDispOverlay) 'd' can be installed for one scan only "
                                 "(MATLAB's d{scanNum} = d fails for several)")
            a.d = cell_row([None] * (scans[0] - 1) + [d])
        view_set(v, "newAnalysis", a)
    else:
        for o in (built if maps else []):
            view_set(v, "newOverlay", o)
        if has_d:
            view_set(v, "newd", d, scans[0] if len(scans) == 1 else scans)

    if save_name is not None:
        from ..edit.filesave import save_analysis
        view_set(v, "analysisName", save_name)
        save_analysis(v, save_name)

    if viewing:
        view_set(v, "curGroup", group_num)
        if scans:
            view_set(v, "curScan", scans[0])
        mlr.refresh_display(view_get(v, "viewNum"))
    else:
        view_set(v, "curGroup", group_num)
        if scans:
            view_set(v, "curScan", scans[0])
    cur = view_get(v, "curAnalysis")
    analysis = None if is_empty(cur) else view_get(v, "analysis", cur)
    if view_should_be_deleted:
        delete_view(v)
        v = None
    return v, analysis
