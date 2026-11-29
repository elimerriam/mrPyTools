"""Edit menu commands for sessions, groups, bases, analyses and overlays: ``editSessionGUI``,
``editGroupGUI``, ``editBaseGUI``, Edit Analysis, New Analysis, copy/paste of analyses, bases and
overlays (GLM_v2's Copy overlay(s)... and Paste Overlay), GLM_v2's Copy / Paste sform of a base,
New/Delete Group and the View > Remove
many/all items. Qt-free (dialogs through ``mlr.params_dialog`` and core/selectinlist.py)."""

from __future__ import annotations

import copy

import numpy as np

from ..core.mlr import mlr, save_session
from ..core.mrinit import put_on_top_of_list
from ..core.selectinlist import select_in_list
from ..core.validate import isanalysis, isbase, isoverlay
from ..core.view import view_get, view_set, view_set_tf
from ..io.matfile import MatStruct, as_list, is_empty
from ..mlab import cell_items, cell_row

__all__ = ["edit_base", "default_base_clip", "edit_analysis", "new_analysis", "copy_analysis", "paste_analysis",
           "copy_base", "paste_base", "copy_base_sform", "paste_base_sform", "copy_overlays",
           "paste_overlays", "edit_session", "edit_group", "new_group", "delete_group",
           "remove_many"]


def _num(x):
    return float(np.ravel(x)[0])


def _num_or(x, default):
    """A MATLAB number, or ``default`` for [] (a scan in a session file may have an empty
    junkFrames, nFrames or totalFrames)."""
    return default if is_empty(x) else _num(x)


def _text(x) -> str:
    """A string field for a dialog: '' for [] (``str(None)`` would put the text 'None' in the
    field, and so into mrSession.mat on OK)."""
    if is_empty(x):
        return ""
    return x if isinstance(x, str) else str(x)


# ---------------------------------------------------------------------------------------------- base
def default_base_clip(v):
    """'Set defaults' of Edit Base: clip from the histogram (bins holding more than 1/1000 of the voxels)."""
    data = np.asarray(view_get(v, "base", view_get(v, "curBase")).data, dtype=float).ravel()
    data = data[np.isfinite(data)]
    cnt, edges = np.histogram(data, bins=100)
    centers = (edges[:-1] + edges[1:]) / 2
    good = np.flatnonzero(cnt > data.size / 1000)
    lo, hi = (centers[good.min()], centers[good.max()]) if good.size else (float(data.min()), float(data.max()))
    return float(lo), float(hi), np.array([[float(data.min()), float(data.max())]])


def edit_base(v):
    """editBaseGUI: live edit of name, range, clip and gamma of the current base; Cancel restores."""
    base_num = view_get(v, "curBase")
    if is_empty(base_num):
        mlr.warn("(editBaseGUI) No loaded base anatomy")
        return None
    name = view_get(v, "baseName", base_num)
    rng = np.asarray(view_get(v, "baseRange", base_num), dtype=float).reshape(1, -1)
    clip = np.ravel(view_get(v, "baseClip", base_num))
    gamma = _num(view_get(v, "baseGamma", base_num))
    info = [["baseName", name, "The name of the base anatomy"],
            ["baseRange", rng, "The range of values in the base anatomy"],
            ["baseMin", float(clip[0]), "incdec=[-10 10]", "The lower clip value of the base image."],
            ["baseMax", float(clip[1]), "incdec=[-10 10]", "The upper clip value of the base image"],
            ["baseGamma", gamma, "incdec=[-0.1 0.1]", "minmax=[0 inf]", "The gamma to use to display the base image"]]
    defaults = {"baseName": name, "baseRange": rng, "baseMin": float(clip[0]), "baseMax": float(clip[1]),
                "baseGamma": gamma}
    holder = {}

    def apply(p):
        n = view_get(v, "curBase")
        view_set(v, "baseName", p["baseName"], n)
        view_set(v, "baseRange", np.asarray(p["baseRange"], dtype=float).reshape(1, -1), n)
        view_set(v, "baseMin", float(p["baseMin"]), n)
        view_set(v, "baseMax", float(p["baseMax"]), n)
        view_set(v, "baseGamma", float(p["baseGamma"]), n)
        mlr.refresh_display(view_get(v, "viewNum"))

    def set_defaults(params):
        lo, hi, rng2 = default_base_clip(v)
        new = dict(params, baseMin=lo, baseMax=hi, baseRange=rng2, baseGamma=1.0)
        apply(new)
        d = holder.get("dialog")
        if d is not None and hasattr(d, "set_values"):
            d.set_values(new)

    info.append(["setDefaults", 0, "type=pushbutton", "buttonString=Set defaults", "callback", set_defaults,
                 "passParams=1"])

    def cancel():
        n = view_get(v, "curBase")
        view_set(v, "baseName", name, n)
        view_set(v, "baseRange", rng, n)
        view_set(v, "baseMin", float(clip[0]), n)
        view_set(v, "baseMax", float(clip[1]), n)
        view_set(v, "baseGamma", gamma, n)
        mlr.refresh_display(view_get(v, "viewNum"))

    holder["dialog"] = mlr.params_dialog("Edit base info", info, defaults, callback=apply, cancel_callback=cancel,
                                         modal=False)
    return holder["dialog"]


# ---------------------------------------------------------------------------------------------- analysis
def edit_analysis(v):
    """Edit > Analysis > Edit Analysis. Returns True if applied."""
    if is_empty(view_get(v, "curAnalysis")):
        return False
    g = lambda p: view_get(v, p) if view_get(v, p) is not None else ""
    info = [["name", g("analysisName"), "Name of analysis"],
            ["date", g("analysisDate"), "editable=0", "Date analysis was done (not editable)"],
            ["function", g("analysisFunction"), "editable=0", "Function with which analysis was done (not editable)"],
            ["groupName", g("analysisGroupName"), "editable=0", "Group on which analysis was done (not editable)"],
            ["GUIFunction", g("analysisGUIFunction"), "GUI function for analysis"],
            ["reconcileFunction", g("analysisReconcileFunction"), "Reconcile function for analysis"],
            ["mergeFunction", g("analysisMergeFunction"), "Merge function for analysis"],
            ["type", g("analysisType"), "Type of analysis"],
            ["clipAcrossOverlays", 1 if view_get(v, "clipAcrossOverlays") else 0, "type=checkbox",
             "Clipping behaviour: if 1, only voxels that are inside clipping values in all overlays are displayed; "
             "if 0, only the clipping values of the current overlay and its alpha overlay are taken into account"]]
    params = mlr.params_dialog("Edit analysis", info, {e[0]: e[1] for e in info}, modal=True)
    if params is None:
        return False
    view_set(v, "analysisName", params["name"])
    view_set(v, "analysisGUIFunction", params["GUIFunction"])
    view_set(v, "analysisReconcileFunction", params["reconcileFunction"])
    view_set(v, "analysisMergeFunction", params["mergeFunction"])
    view_set(v, "analysisType", params["type"])
    view_set(v, "clipAcrossOverlays", params["clipAcrossOverlays"])
    return True


def new_analysis(v, name=None):
    """newAnalysis: an empty ('dummy') analysis on the current group (asks for the name)."""
    if name is None:
        p = mlr.params_dialog("New analysis", [["name", "", "Enter name for new analysis: "]], {"name": ""}, modal=True)
        if p is None or not str(p["name"]).strip():
            return False
        name = str(p["name"]).strip()
    a = MatStruct()
    a.name = name
    a.type = "dummy"
    a.groupName = view_get(v, "groupName", view_get(v, "currentGroup"))
    a.function = "dummyAnalysis"
    a.reconcileFunction = "dummyAnalysisReconcileParams"
    a.guiFunction = "dummyAnalysisGUI"
    a.params = None
    a.overlays = None
    a.curOverlay = None
    from ..core.mlrutil import datestr_now
    a.date = datestr_now()
    _, tf = view_set_tf(v, "newAnalysis", a)
    return bool(tf)


def copy_analysis(v):
    a = view_get(v, "analysis")
    mlr.clipboard = [] if a is None else [copy.deepcopy(a)]


def paste_analysis(v):
    clip = list(mlr.clipboard or [])
    ok, a = isanalysis(copy.deepcopy(clip[0])) if clip else (False, None)
    if not ok:
        raise RuntimeError("(paste analysis) Cannot paste. Clipboard does not contain a valid analysis. "
                           "Use Edit -> Analysis -> Copy Analysis.")
    view_set(v, "newAnalysis", a)
    return True


def copy_base(v):
    b = view_get(v, "base")
    mlr.clipboard = [] if b is None else [copy.deepcopy(b)]


def paste_base(v):
    clip = list(mlr.clipboard or [])
    ok, b = isbase(copy.deepcopy(clip[0])) if clip else (False, None)
    if not ok:
        raise RuntimeError("(paste base) Cannot paste. Clipboard does not contain a valid base anatomy. "
                           "Use Edit -> Base Anatomy -> Copy Base Anatomy.")
    view_set(v, "newBase", b)
    return True


def copy_base_sform(v):
    """Edit > Base Anatomy > Transforms > Copy sform (GLM_v2Plugin.m:579 copyBaseSformCallBack):
    ``MLR.clipboard = viewGet(thisView,'baseSform')`` -- the current base's sform as stored
    (whatever its sform_code; eye(4) without a base, viewGet's placeholder), held in the clipboard
    list as the other Copy items hold theirs. Returns the matrix."""
    sform = view_get(v, "baseSform")
    mlr.clipboard = [] if is_empty(sform) else [np.array(sform, dtype=float)]
    return mlr.clipboard[0] if mlr.clipboard else None


def _clipboard_sform():
    """The clipboard's 4 x 4 matrix (Copy sform's), or None: MATLAB's test
    ``all(size(MLR.clipboard)==4)``, here for a numeric 4 x 4 array -- the only value of that size
    a Copy item puts there (MATLAB fails on a clipboard never set: no MLR.clipboard field)."""
    clip = mlr.clipboard
    items = list(clip) if isinstance(clip, (list, tuple)) else ([] if clip is None else [clip])
    if len(items) != 1:
        return None
    m = items[0]
    if isinstance(m, np.ndarray) and m.shape == (4, 4) and m.dtype.kind in "biuf":
        return np.array(m, dtype=float)
    return None


def paste_base_sform(v, *, matlab: bool = False):
    """Edit > Base Anatomy > Transforms > Paste sform (GLM_v2Plugin.m:589 pasteBaseSformCallBack):
    the clipboard's 4 x 4 matrix becomes the current base's sform (viewSet 'baseSform': its
    header's sform44 and srow_x/y/z, the sform_code kept -- a base whose sform_code is 0 keeps
    using its qform, as MATLAB --, the voxel size pixdim(2:4) reset from the matrix: core/
    viewset_session.py), then the display is refreshed: MATLAB's error when the clipboard holds no
    such matrix. Nothing is saved (File > Base anatomy > Save keeps the change).

    Two warnings MATLAB does not give: when the base's sform code is not 1 or 3 -- the pasted sform
    is not used to show it until the code is set (Transforms > sform) --, and when the voxel size
    the pasted matrix implies differs from the base's. FIX (data error): onto such a base the
    voxel size is kept -- MATLAB resets it from the matrix that is not used, so every ROI drawn on
    the base afterwards gets that voxel size with the qform's coordinates (an ROI of 125 voxels
    drawn on a 2 mm base after a 0.9 mm sform was pasted onto it maps to 3 voxels of a 3 mm scan
    instead of 37; to none with MATLAB's signs). ``matlab=True`` resets it as MATLAB.

    The redraw shows the new alignment: MATLAB's refreshMLRDisplay serves the overlay and ROI
    images it cached with the old sform (their cache keys do not hold the base's transform, and
    this callback, unlike mrLoadRetGUI's sform dialog, does not clear the caches), so its
    overlays and ROIs stay where they were until those caches are cleared -- the port has no such
    caches. Returns True."""
    from ..core.viewset_session import implied_voxel_size, set_base_sform
    sform = _clipboard_sform()
    if sform is None:
        raise RuntimeError("(paste base sform) Cannot paste. Clipboard does not contain a valid "
                           "transformation matrix. Use Edit -> Base Anatomy -> Transforms -> Copy "
                           "sform.")
    if not is_empty(view_get(v, "curBase")):
        code = view_get(v, "baseSformCode")
        code = None if is_empty(code) else float(np.ravel(code)[0])
        used = code in (1.0, 3.0)
        reset = used or matlab
        old = np.ravel(np.asarray(view_get(v, "baseVoxelSize"), dtype=float))
        new = np.ravel(implied_voxel_size(sform))
        notes = []
        if not used:
            notes.append("the base's sform_code is %s: the pasted sform is not used to display it "
                         "until the sform code is set to 1 (Edit > Base Anatomy > Transforms > "
                         "sform)" % ("[]" if code is None else "%g" % code))
        if old.size != 3 or not np.allclose(new, old, rtol=1e-6, atol=1e-6):
            notes.append("the pasted sform implies voxels of [%s] mm, the base's are [%s] mm"
                         % (" ".join("%0.2f" % x for x in new),
                            " ".join("%0.2f" % x for x in old)))
        if notes:
            mlr.warn("(paste base sform) %s; its voxel size is %s" % (
                "; ".join(notes), "reset to the pasted sform's" if reset else "kept"))
        set_base_sform(v, sform, reset_voxel_size=reset)
    mlr.refresh_display(view_get(v, "viewNum"))
    return True


def copy_overlays(v):
    """Edit > Overlay > Copy overlay(s)...: GLM_v2's copyOverlayCallback with copyOverlay.m. The
    scans (selectInList(thisView,'scans'): 'Choose Scans', the current scan ticked; not asked
    with one scan), then the overlays of the current analysis (selectInList(thisView,
    'overlays'), not asked with one overlay) -- the overlay list's Cancel goes back to the scan
    list, or ends with one scan; each overlay copied with its data of those scans only, and an
    alpha overlay that was not chosen copied after it. The copies replace the clipboard when
    there are any (else it is left as it was). Returns True when something was copied."""
    while True:                                                     # copyOverlay.m:14-37
        scan_list = list(range(1, _count(view_get(v, "nScans")) + 1))
        if len(scan_list) > 1:
            scan_list = select_in_list(v, "scans")
        if not scan_list:
            return False
        overlay_list = list(range(1, _count(view_get(v, "nOverlays")) + 1))
        if len(overlay_list) > 1:
            overlay_list = select_in_list(v, "overlays")
            if not overlay_list:
                if _count(view_get(v, "nScans")) == 1:
                    return False
                continue                                            # (keepAsking = 1)
        break
    all_names = list(view_get(v, "overlayNames") or [])
    names = [all_names[n - 1] for n in overlay_list]
    overlays = []
    for n in overlay_list:                                          # :42-54
        overlays.append(_scans_of(view_get(v, "overlay", n), scan_list))
        alpha = overlays[-1].get("alphaOverlay")
        if not is_empty(alpha) and alpha not in names:
            names.append(alpha)
            num = view_get(v, "overlayNum", alpha)
            if is_empty(num):        # (MATLAB's viewGet 'overlay' of [] copies the current one)
                mlr.warn(f"(copyOverlay) There is no alpha overlay '{alpha}' to copy")
                continue
            overlays.append(_scans_of(view_get(v, "overlay", num), scan_list))
            mlr.disp(f"(copyOverlay) Alpha overlay '{alpha}' will also be copied")
    if not overlays:
        mlr.disp("(copyOverlay) No overlay have been copied")
        return False
    mlr.disp("(copyOverlay) %i overlays from %i scans have been copied"
             % (len(overlays), len(scan_list)))
    mlr.clipboard = overlays
    return True


def _count(x) -> int:
    return 0 if is_empty(x) else int(np.ravel(x)[0])


def _scans_of(overlay, scan_list):
    """A copy of ``overlay`` whose data are those of ``scan_list`` (``data(scanList)``)."""
    o = copy.deepcopy(overlay)
    data = cell_items(o.data)
    o.data = cell_row([data[s - 1] for s in scan_list])
    return o


def paste_overlays(v):
    """Edit > Overlay > Paste Overlay: GLM_v2's pasteOverlayCallback with pasteOverlay.m. The
    overlays copied (Copy overlay(s)...) go into the current analysis: their scans are the
    current group's first ones when as many, else the scans chosen in selectInList(thisView,
    'scans') -- asked again until as many are chosen; Cancel ends --; resampled into the group's
    scan space (getNewSpaceOverlay with viewGet scan2scan of the first scans) when it is not the
    space of their own group, the other scans' data empty; named '<name> (from <their group>)'
    (their alpha overlay's name too), with defaultReconcileParams and no params. Returns True
    when they were installed."""
    clip = list(mlr.clipboard or [])
    if not clip:                                     # isfield(MLR,'clipboard')
        mlr.warn("(pasteOverlayCallback) There is no overlay to paste.")
        return False
    if not isanalysis(view_get(v, "analysis"))[0]:
        mlr.warn("(pasteOverlay) Overlays must be pasted into an analysis. Use Edit -> "
                 "Analysis -> New Analysis.")
        return False
    n_scans = _count(view_get(v, "nScans"))
    if n_scans == 0:
        mlr.warn("(pasteOverlay) Could not paste overlay because the group is empty (no scan)")
        return False
    checked = [isoverlay(o) for o in clip]
    if not all(ok for ok, _ in checked):             # (MATLAB first errors on overlays(1).data)
        raise RuntimeError("(pasteOverlay) Cannot paste. Clipboard does not contain a valid "
                           "overlay. Use Edit -> Overlay -> Copy Overlay.")
    scan_list = list(range(1, n_scans + 1))
    n_copied = len(cell_items(checked[0][1].data))                 # length(overlays(1).data)
    while len(scan_list) != n_copied:                               # pasteOverlay.m:21-26
        scan_list = select_in_list(v, "scans")
        if not scan_list:
            return False
    cur_group_name = view_get(v, "groupName")
    cur_group_num = view_get(v, "groupNum", cur_group_name)
    pasted = []
    for i, (o, (_, this)) in enumerate(zip(clip, checked), start=1):
        new = copy.deepcopy(o)
        from_group_num = view_get(v, "groupNum", this.groupName)
        scan2scan = view_get(v, "scan2scan", 1, cur_group_num, 1, from_group_num)
        scandims = [int(d) for d in np.ravel(view_get(v, "scandims", 1))[:3]]
        source = cell_items(this.data)
        data = [None] * n_scans
        if not np.all(np.abs(np.asarray(scan2scan, dtype=float) - np.eye(4)) < 1e-6):
            from ..render.basespace import get_new_space_overlay
            # [Ycoords,Xcoords,Zcoords] = meshgrid(1:scandims(2),1:scandims(1),1:scandims(3))
            xs, ys, zs = np.meshgrid(*(np.arange(1.0, d + 1) for d in scandims), indexing="ij")
            for k, s in enumerate(scan_list):
                mlr.disp(f"Overlay {i}, Scan {k + 1}")
                data[s - 1] = get_new_space_overlay(source[k], scan2scan, xs, ys, zs)
        else:
            for k, s in enumerate(scan_list):
                data[s - 1] = source[k]
        new.data = cell_row(data)
        new.groupName = cur_group_name
        new.name = f"{new.name} (from {this.groupName})"
        if "alphaOverlay" in new and not is_empty(new.alphaOverlay):
            new.alphaOverlay = f"{new.alphaOverlay} (from {this.groupName})"
        new.reconcileFunction = "defaultReconcileParams"
        new.params = None
        pasted.append(new)
    view_set(v, "newOverlay", pasted)
    return True


# ---------------------------------------------------------------------------------------------- session / group
def edit_session(v):
    """editSessionGUI: description, subject, operator, magnet, coil, protocol of mrSession.mat (saved)."""
    from ..core.prefs import get_pref
    s = mlr.session
    magnets = get_pref("magnet")
    coils = get_pref("coil")
    magnets = list(magnets[0]) if magnets and isinstance(magnets[0], (list, tuple)) else list(magnets or [])
    coils = list(coils[0]) if coils and isinstance(coils[0], (list, tuple)) else list(coils or [])
    val = lambda k: str(s[k]) if k in s and s[k] is not None else ""
    mg = put_on_top_of_list(val("magnet"), magnets) if val("magnet") else (magnets or [""])
    cl = put_on_top_of_list(val("coil"), coils) if val("coil") else (coils or [""])
    info = [["description", val("description"), "Description of the session"],
            ["subject", val("subject"), "Subject"], ["operator", val("operator"), "Operator"],
            ["magnet", mg, "type=popupmenu", "Magnet"], ["coil", cl, "type=popupmenu", "Coil"],
            ["protocol", val("protocol"), "Protocol"]]
    defaults = {"description": val("description"), "subject": val("subject"), "operator": val("operator"),
                "magnet": mg[0], "coil": cl[0], "protocol": val("protocol")}
    p = mlr.params_dialog("Edit mrSession", info, defaults, modal=True)
    if p is None:
        return False
    for k in defaults:
        s[k] = p[k]
    save_session()
    return True


def edit_group(v):
    """editGroupGUI: description, junk frames and number of frames of every scan of the current group
    (the frames follow the rules of the dialog: junk <= total, nFrames = total - junk). Saved.

    Only what the dialog changed is written, as editGroupGUI changes a field only when it is
    edited: an empty description, junk frames or frames value ([] in the session file) is shown
    as '', 0 and total - junk, and stays [] unless edited (Add Scan opens this dialog on the
    whole group, old scans included). An empty totalFrames leaves the frames unbounded."""
    cur = int(view_get(v, "currentGroup"))
    group = mlr.groups[cur - 1]
    if is_empty(group.scanParams):
        return False
    scans = as_list(group.scanParams)
    info, defaults, totals = [], {}, {}
    for i, sp in enumerate(scans, 1):
        total = _num_or(sp.get("totalFrames"), None)
        totals[i] = total
        junk = _num_or(sp.get("junkFrames"), 0.0)
        nfr = _num_or(sp.get("nFrames"), 0.0 if total is None else max(total - junk, 0.0))
        desc = _text(sp.get("description"))
        top = "inf" if total is None else str(int(total))
        info += [[f"description{i}", desc, f"Description of scan {i} ({sp.fileName})"],
                 [f"junkFrames{i}", junk, "round=1", f"minmax=[0 {top}]",
                  f"Number of junk frames of scan {i} (total frames: "
                  f"{'unknown' if total is None else int(total)})"],
                 [f"nFrames{i}", nfr, "round=1", f"minmax=[0 {top}]",
                  f"Number of frames of scan {i}"]]
        defaults.update({f"description{i}": desc, f"junkFrames{i}": junk, f"nFrames{i}": nfr})
    p = mlr.params_dialog(f"Edit group {group.name}", info, defaults, modal=True)
    if p is None:
        return False
    for i, sp in enumerate(scans, 1):
        total = totals[i]
        if p[f"description{i}"] != defaults[f"description{i}"]:
            sp.description = _text(p[f"description{i}"])
        junk, nfr = float(p[f"junkFrames{i}"]), float(p[f"nFrames{i}"])
        if junk != defaults[f"junkFrames{i}"]:              # changing the junk frames resets nFrames = total - junk
            if total is None:                               # (no total: the frames only as typed)
                sp.junkFrames = junk
                if nfr != defaults[f"nFrames{i}"]:
                    sp.nFrames = nfr
            else:
                junk = min(junk, total)
                sp.junkFrames, sp.nFrames = junk, total - junk
        elif nfr != defaults[f"nFrames{i}"]:
            sp.nFrames = nfr if total is None else min(nfr, total)
    save_session()
    return True


def new_group(v, name=None):
    if name is None:
        p = mlr.params_dialog("New group", [["name", "", "Enter name for new group: "]], {"name": ""}, modal=True)
        if p is None or not str(p["name"]).strip():
            return False
        name = str(p["name"]).strip()
    view_set(v, "newGroup", name)
    return True


def delete_group(v):
    view_set(v, "deleteGroup", view_get(v, "currentGroup"))
    return True


# ---------------------------------------------------------------------------------------------- remove many/all
def remove_many(v, kind: str, which: str = "many"):
    """View > Remove Many / All Base Anatomies | Analyses | Overlays (``kind`` 'base' |
    'analysis' | 'overlay'): mrLoadRetGUI.m's deleteMany* / deleteAll* callbacks. Many:
    selectInList(view, 'bases' | 'analyses' | 'overlays', 'Select <bases | analyses | overlays>
    to remove') (mrLoadRetGUI.m:1921/1943/1977; core/selectinlist.py: 'All' when there are
    several, the current one ticked). The bases are deleted one at a time from the last
    (``for baseNum = fliplr(numBases)``, :1911, :1923: viewSet deleteBase takes one), the
    analyses and overlays at once; Remove All Analyses also forgets the analyses kept for the
    other groups (viewSet loadedAnalyses [] for every group, :1958-1960). Returns True when
    something was removed."""
    names_of = {"base": "baseNames", "analysis": "analysisNames", "overlay": "overlayNames"}
    setter = {"base": "deleteBase", "analysis": "deleteAnalysis", "overlay": "deleteOverlay"}
    plural = {"base": "bases", "analysis": "analyses", "overlay": "overlays"}[kind]
    names = view_get(v, names_of[kind]) or []
    if which == "all":
        nums = list(range(1, len(names) + 1))
    else:
        nums = select_in_list(v, plural, f"Select {plural} to remove")
    if nums:
        if kind == "base":
            for b in sorted(nums, reverse=True):
                view_set(v, setter[kind], b)
        else:
            view_set(v, setter[kind], list(nums))
    if which == "all" and kind == "analysis":
        for g in range(1, _count(view_get(v, "numGroups")) + 1):
            view_set(v, "loadedAnalyses", None, g)
    return bool(nums)
