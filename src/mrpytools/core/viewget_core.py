"""Core view_get parameters every other module depends on (ported from viewGet.m).

view, viewtype/type, viewnums, viewnum, homedir, numberofgroups, groupnames, currentgroup,
groupnum, nscans, curscan, curbase, numberofbasevolumes, currentroi, numberofrois.
"""

from __future__ import annotations

import numpy as np

from ..io.matfile import as_list, is_empty
from .mlr import mlr
from .registry import getter, arg, get_group, _scalar


def _idx(x):
    """Stored MATLAB index -> int (None for []; vectors such as a multi-ROI selection as stored)."""
    if is_empty(x):
        return None
    return _scalar(x)


@getter("view")
def _view(v, param, args):
    """view = viewGet(view,'view') / viewGet([],'view',viewNum)"""
    if len(args) == 1:
        n = _scalar(args[0])
        if 0 < n <= len(mlr.views):
            return mlr.views[n - 1]
        return None
    return v


@getter("viewtype", "type")
def _viewtype(v, param, args):
    """viewType = viewGet(view,'viewType')"""
    return v.s.viewType


@getter("viewnums")
def _viewnums(v, param, args):
    """viewNums = viewGet([],'viewnums'): numbers of the open views (None if none)"""
    nums = [i + 1 for i, x in enumerate(mlr.views) if x is not None]
    return np.array([nums], dtype=float) if nums else None


@getter("viewnum")
def _viewnum(v, param, args):
    """viewNum = viewGet(view,'viewNum')"""
    return _idx(v.s.viewNum)


@getter("homedir", "homedirectory", "sessiondirectory")
def _homedir(v, param, args):
    """homeDir = viewGet(view,'homeDir')"""
    return mlr.home_dir


@getter("numberofgroups", "numgroups", "ngroups")
def _ngroups(v, param, args):
    """n = viewGet(view,'numberofGroups')"""
    return len(mlr.groups) if mlr.groups is not None else 0


@getter("groupnames")
def _groupnames(v, param, args):
    """groupNames = viewGet(view,'groupNames')"""
    return [g.name for g in as_list(mlr.groups)]


@getter("currentgroup", "curgroup", "selectedgroup")
def _curgroup(v, param, args):
    """groupNum = viewGet(view,'currentGroup')"""
    return _idx(v.s.curGroup)


@getter("groupnum")
def _groupnum(v, param, args):
    """groupnum = viewGet(view,'groupnum',groupName)  (a valid number is returned as is)"""
    x = arg(args, 1)
    if isinstance(x, str):
        names = [g.name for g in as_list(mlr.groups)]
        hits = [i + 1 for i, n in enumerate(names) if n == x]
        if not hits:
            mlr.disp(f"(viewGet) Could not find group: {x}")
            return None
        return hits[0] if len(hits) == 1 else np.array([hits], dtype=float)
    if x is not None and np.size(x) == 1 and not isinstance(x, str):
        n = _scalar(x)
        if 1 <= n <= _ngroups(v, "ngroups", ()):
            return n
    return None


@getter("nscans", "numberofscans", "numscans")
def _nscans(v, param, args):
    """n = viewGet(view,'nScans',[groupNum])"""
    g = get_group(v, args)
    if g is None:
        return None
    sp = mlr.groups[g - 1].get("scanParams")
    return 0 if sp is None else len(as_list(sp))


@getter("curscan", "currentscan")
def _curscan(v, param, args):
    """scan = viewGet(view,'currentScan')  (1 if empty)"""
    val = v.s.curScan
    return 1 if is_empty(val) else _idx(val)


@getter("curbase", "currentbase")
def _curbase(v, param, args):
    """baseNum = viewGet(view,'currentBase')"""
    return _idx(v.s.curBase)


@getter("numberofbasevolumes", "numbase")
def _numbase(v, param, args):
    """n = viewGet(view,'numberofBaseVolumes')"""
    return len(v.s.baseVolumes) if v.s.baseVolumes is not None else 0


@getter("currentroi", "currentroinum", "curroi")
def _curroi(v, param, args):
    """roiNum = viewGet(view,'currentROI')  (may be a vector with multiple selection)"""
    return _idx(v.s.curROI)


@getter("numberofrois", "numrois", "nrois")
def _nrois(v, param, args):
    """n = viewGet(view,'numberofROIs')"""
    return len(v.s.ROIs) if v.s.ROIs is not None else 0
