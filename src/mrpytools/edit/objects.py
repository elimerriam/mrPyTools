"""Edit menu commands for sessions, groups, bases, analyses and overlays: ``editSessionGUI``,
``editGroupGUI``, ``editBaseGUI``, Edit Analysis, New Analysis, copy/paste of analyses, bases and
overlays, New/Delete Group and the View > Remove many/all items. Qt-free (dialogs through
``mlr.params_dialog``)."""

from __future__ import annotations

import copy

import numpy as np

from ..core.mlr import mlr, save_session
from ..core.mrinit import put_on_top_of_list
from ..core.validate import isanalysis, isbase
from ..core.view import view_get, view_set, view_set_tf
from ..io.matfile import MatStruct, as_list, is_empty
from ..roi.commands import select_in_list

__all__ = ["edit_base", "default_base_clip", "edit_analysis", "new_analysis", "copy_analysis", "paste_analysis",
           "copy_base", "paste_base", "copy_overlays", "paste_overlays", "edit_session", "edit_group", "new_group",
           "delete_group", "remove_many"]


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


def copy_overlays(v):
    """Edit > Overlay > Copy overlay(s)...: choose overlays (of the current analysis) to copy."""
    chosen = select_in_list("Select overlays to copy", view_get(v, "overlayNames") or [],
                            [int(x) for x in np.ravel(view_get(v, "curOverlay"))] if not is_empty(view_get(v, "curOverlay")) else [])
    if not chosen:
        return False
    mlr.clipboard = [copy.deepcopy(view_get(v, "overlay", n)) for n in chosen]
    return True


def paste_overlays(v):
    clip = list(mlr.clipboard or [])
    if not clip or not all(isinstance(o, MatStruct) and "colormap" in o and "clip" in o for o in clip):
        raise RuntimeError("(paste overlay) Cannot paste. Clipboard does not contain overlays. "
                           "Use Edit -> Overlay -> Copy overlay(s).")
    view_set(v, "newOverlay", [copy.deepcopy(o) for o in clip])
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
    """View > Remove Many / All Base Anatomies | Analyses | Overlays (``kind`` 'base' | 'analysis' | 'overlay')."""
    names_of = {"base": "baseNames", "analysis": "analysisNames", "overlay": "overlayNames"}
    setter = {"base": "deleteBase", "analysis": "deleteAnalysis", "overlay": "deleteOverlay"}
    names = view_get(v, names_of[kind]) or []
    if which == "all":
        nums = list(range(1, len(names) + 1))
    else:
        # mrLoadRetGUI.m:1921/1943/1977: "Select bases / analyses / overlays to remove"
        plural = {"base": "bases", "analysis": "analyses", "overlay": "overlays"}[kind]
        nums = select_in_list(f"Select {plural} to remove", names) or []
    if not nums:
        return False
    view_set(v, setter[kind], nums)
    return True
