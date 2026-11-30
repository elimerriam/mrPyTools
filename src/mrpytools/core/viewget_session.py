"""Session / group / scan view_get parameters (ported from viewGet.m).

Covers the cases of viewGet.m from the start of the ``switch`` through the scan section
(up to, not including, ``'numberofbasevolumes'``), plus the ``volumeGet`` subfunction
(tseriessize, datasize/dims, slicedims, nslices, sliceorder, slicetimes, panelhandle,
callback). Parameters already registered in :mod:`viewget_core` are not repeated here.

Conventions (notes/05_phase1_design.md):

* scan/group numbers are 1-based; ``None`` is MATLAB ``[]``.
* Directory getters never create directories (agreed fix, docs/differences.md).
* Stored structs / numeric arrays are returned as *copies* (MATLAB value semantics: changing
  the returned value must not change the session until viewSet is called). The exception is
  ``loadedAnalyses`` (analyses can be large; callers treat it as read-only).
* MATLAB cells built by viewGet (e.g. auxParam over original scans) are Python lists; cells
  stored in the session (e.g. scanParams.originalFileName) are returned as stored (object
  ndarray).
* Index lists MATLAB computes (scanNum, originalScanNum, scanNumFromDescription) follow the
  convention of viewget_core's ``groupNum``: ``None`` if empty, ``int`` for one match,
  ``(1, n)`` float array for several.
"""

from __future__ import annotations

import os
import re

import numpy as np

from ..io.matfile import MatStruct, MatStructArray, as_list, is_empty
from ..mlab import mlength, mround
from . import xforms
from .mlr import mlr
from .mlrutil import fix_bad_chars
from .prefs import get_pref
from .registry import getter, arg, get_scan_and_group, get_roi_num, _scalar
from .view import view_get

# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
_one_time = set()


def _one_time_warning(key, msg):
    """oneTimeWarning: warn only once per key."""
    if key not in _one_time:
        _one_time.add(key)
        mlr.warn(msg)


def _copy(x):
    """MATLAB value semantics for returned stored values."""
    if isinstance(x, (MatStruct, MatStructArray)):
        return x.copy()
    if isinstance(x, np.ndarray):
        return x.copy()
    return x


def _iscell(x) -> bool:
    return (isinstance(x, np.ndarray) and x.dtype == object) or isinstance(x, list)


def _if_strcmp(a, b) -> bool:
    """``if strcmp(a, b)`` in MATLAB: with a cell ``a`` strcmp is elementwise and ``if`` is
    true only when the result is non-empty and all true; non-char inputs give false."""
    if not isinstance(b, str):
        return False
    if isinstance(a, str):
        return a == b
    if _iscell(a):
        items = as_list(a) if isinstance(a, np.ndarray) else a
        return len(items) > 0 and all(isinstance(x, str) and x == b for x in items)
    return False


def _fileparts(path: str):
    """MATLAB fileparts -> (dir, name, ext) (name may be '' for '.img')."""
    d, base = os.path.split(path)
    i = base.rfind(".")
    if i >= 0:
        return d, base[:i], base[i:]
    return d, base, ""


def _idxvec(lst):
    """MATLAB index vector -> None / int / (1,n) float array (viewget_core convention)."""
    if len(lst) == 0:
        return None
    if len(lst) == 1:
        return int(lst[0])
    return np.array([lst], dtype=float)


def _idxlist(x) -> list:
    """Inverse of :func:`_idxvec`: None / int / array -> list of ints."""
    if is_empty(x):
        return []
    return [int(i) for i in np.asarray(x).ravel(order="F")]


def _group_struct(g):
    """MLR.groups(g) with MATLAB's index error for out-of-range (no negative wrap-around)."""
    g = _scalar(g)
    n = len(mlr.groups) if mlr.groups is not None else 0
    if not isinstance(g, int) or g < 1 or g > n:
        raise IndexError(f"(viewGet) Index exceeds the number of groups ({n}): {g!r}")
    return mlr.groups[g - 1]


def _scan_params(g, s):
    """MLR.groups(g).scanParams(s) (MATLAB index error if out of range)."""
    sp = _group_struct(g).get("scanParams")
    s = _scalar(s)
    if sp is None or not isinstance(s, int) or s < 1 or s > len(sp):
        raise IndexError(f"(viewGet) Index exceeds the number of scans: {s!r}")
    return sp[s - 1]


def _scan_ok(v, s, g) -> bool:
    """``(nscans >= s) & (s > 0)`` with nscans = viewGet(view,'nscans',g)."""
    nscans = view_get(v, "nscans", g)
    if nscans is None or s is None or is_empty(s):
        return False
    return bool(nscans >= s and s > 0)


def _not_ported(*names):
    """Register out-of-scope parameters so that calling them gives an explicit error."""
    def f(v, param, args):
        raise NotImplementedError(f"viewGet '{param}' not ported yet")
    f.__name__ = f"_not_ported_{names[0]}"
    f.__doc__ = f"viewGet '{names[0]}' (not ported yet)"
    getter(*names)(f)


def _group_num_arg(v, args):
    """``if ieNotDefined('varargin'), groupNum = curGroup; else groupNum = varargin{1}; end;
    if isempty(groupNum), groupNum = curGroup; end`` (shared by several dir getters)."""
    if len(args) == 0:
        g = view_get(v, "currentGroup")
    else:
        g = args[0]
    if is_empty(g):
        g = view_get(v, "currentGroup")
    return g


# ----------------------------------------------------------------------------------------------
# session info
# ----------------------------------------------------------------------------------------------
@getter("subject")
def _subject(v, param, args):
    """subject = viewGet(view,'subject')"""
    return mlr.session.subject


@getter("sessiondescription")
def _sessiondescription(v, param, args):
    """description = viewGet(view,'sessionDescription')"""
    return mlr.session.description


@getter("operator")
def _operator(v, param, args):
    """operator = viewGet(view,'operator')"""
    return mlr.session.operator


@getter("magnet")
def _magnet(v, param, args):
    """magnet = viewGet(view,'magnet')"""
    return mlr.session.magnet


@getter("coil")
def _coil(v, param, args):
    """coil = viewGet(view,'coil')"""
    return mlr.session.coil


@getter("protocol")
def _protocol(v, param, args):
    """protocol = viewGet(view,'protocol')"""
    return mlr.session.protocol


# ----------------------------------------------------------------------------------------------
# subdirectories (never created on get -- agreed deviation from MATLAB's mkdir)
# ----------------------------------------------------------------------------------------------
@getter("anatomydir")
def _anatomydir(v, param, args):
    """anatomyDir = viewGet(view,'anatomydir')  (MATLAB mkdirs it; we don't)"""
    return os.path.join(view_get(v, "homedir"), "Anatomy")


@getter("datadir")
def _datadir(v, param, args):
    """dataDir = viewGet(view,'datadir',[groupNum])  (MATLAB mkdirs it; we don't)"""
    g = _group_num_arg(v, args)
    if is_empty(g):
        return None
    view_dir = view_get(v, "homedir")
    groupname = view_get(v, "groupname", g)
    return os.path.join(view_dir, groupname)


@getter("roidir")
def _roidir(v, param, args):
    """roiDir = viewGet(view,'roidir')  (MATLAB mkdirs it; we don't)"""
    return os.path.join(view_get(v, "homedir"), "ROIs")


@getter("etcdir")
def _etcdir(v, param, args):
    """etcDir = viewGet(view,'etcdir')  ([] if <homeDir>/Etc does not exist)"""
    # MATLAB: fullfile(fileparts(viewGet(view,'datadir',1)),'Etc') -- the parent of group 1's
    # directory, i.e. the home dir. (MATLAB's datadir call would also mkdir group 1's dir.)
    etc_dir = os.path.join(os.path.dirname(view_get(v, "datadir", 1)), "Etc")
    if os.path.isdir(etc_dir):
        return etc_dir
    return None


@getter("loadedanalyses")
def _loadedanalyses(v, param, args):
    """loadedanalyses = viewGet(view,'loadedAnalyses',[groupNum])  (returned by reference)"""
    g = _group_num_arg(v, args)
    if not is_empty(g):
        g = _scalar(g)
        la = v.s.get("loadedAnalyses") or []
        if 1 <= g <= len(la):
            return la[g - 1]
    return None


@getter("groupscannum")
def _groupscannum(v, param, args):
    """groupscannum = viewGet(view,'groupscannum',[groupNum])  (defaults to 1)"""
    g = _group_num_arg(v, args)
    val = None
    if not is_empty(g):
        g = _scalar(g)
        gsn = v.s.get("groupScanNum")
        if gsn is not None and 1 <= g <= mlength(gsn):
            val = _scalar(np.asarray(gsn).ravel(order="F")[g - 1])
    if is_empty(val):
        val = 1
    return val


@getter("tseriesdir")
def _tseriesdir(v, param, args):
    """tseriesdir = viewGet(view,'tseriesdir',[groupNum])  (MATLAB mkdirs it; we don't)"""
    g = _group_num_arg(v, args)
    if is_empty(g):
        return None
    return os.path.join(view_get(v, "datadir", g), "TSeries")


@getter("analysisdir")
def _analysisdir(v, param, args):
    """analysisdir = viewGet(view,'analysisdir',[groupNum],[analysisNum])  (no mkdir)"""
    if len(args) == 0:
        group_num = view_get(v, "currentGroup")
        analysis_num = view_get(v, "currentAnalysis")
    elif len(args) == 1:
        group_num = args[0]
        analysis_num = view_get(v, "currentAnalysis")
    elif len(args) == 2:
        group_num, analysis_num = args[0], args[1]
    else:
        # MATLAB quirk: with >2 arguments groupNum is never assigned -> undefined variable error
        raise NameError("(viewGet:analysisdir) Undefined function or variable 'groupNum'.")
    if is_empty(group_num):
        group_num = view_get(v, "currentGroup")
    if is_empty(analysis_num):
        mlr.warn("(viewGet) No analysis is loaded")
        return None
    analysis_num = _scalar(analysis_num)
    analyses = v.s.analyses or []
    if not isinstance(analysis_num, int) or analysis_num < 1 or analysis_num > len(analyses):
        raise IndexError(f"(viewGet:analysisdir) Index exceeds the number of analyses: {analysis_num!r}")
    analysis = analyses[analysis_num - 1]
    if not is_empty(group_num) and not is_empty(analysis):
        data_dir = view_get(v, "datadir", group_num)
        return os.path.join(data_dir, analysis.type)
    return None


@getter("overlaydir")
def _overlaydir(v, param, args):
    """overlaydir = viewGet(view,'overlaydir',[groupNum],[analysisNum])"""
    return view_get(v, "analysisdir", *args)


# ----------------------------------------------------------------------------------------------
# groups
# ----------------------------------------------------------------------------------------------
@getter("group")
def _group(v, param, args):
    """groupStructure = viewGet(view,'group',[groupNum])"""
    g = _group_num_arg(v, args)
    return _copy(_group_struct(g))


@getter("groupname")
def _groupname(v, param, args):
    """groupName = viewGet(view,'groupName',[groupNum])  (groupNum may be a name)"""
    if len(args) == 0:
        g = view_get(v, "currentGroup")
    elif isinstance(args[0], str):
        g = view_get(v, "groupNum", args[0])
    else:
        g = args[0]
    if is_empty(g):
        # MATLAB quirk: an unknown group *name* falls back to the current group
        g = view_get(v, "currentGroup")
    return _group_struct(g).name


# ----------------------------------------------------------------------------------------------
# scans
# ----------------------------------------------------------------------------------------------
@getter("scanparams")
def _scanparams(v, param, args):
    """scanParams = viewGet(view,'scanParams',scanNum,[groupNum])"""
    s, g = get_scan_and_group(v, args, param)
    if _scan_ok(v, s, g):
        return _copy(_scan_params(g, s))
    return None


@getter("auxparams")
def _auxparams(v, param, args):
    """auxParams = viewGet(view,'auxParams',scanNum,[groupNum])"""
    s, g = get_scan_and_group(v, args, param)
    if _scan_ok(v, s, g):
        ap = _group_struct(g).get("auxParams")
        # MATLAB: MLR.groups(g).auxParams(s) -> index error if auxParams is shorter
        if ap is None or s > len(ap):
            raise IndexError(f"(viewGet:auxParams) Index exceeds the number of auxParams: {s}")
        return _copy(ap[s - 1])
    return None


@getter("auxparam")
def _auxparam(v, param, args):
    """val = viewGet(view,'auxParam','paramName',[scanNum],[groupNum],[functionptr],<removeEmpties>)

    ``functionptr`` is a Python callable ``f(view, value)``. If the field is absent/empty, the
    values of the original scans are returned as a list (MATLAB cell)."""
    if len(args) < 1:
        mlr.disp("(viewGet) Need to specify paramName for auxParam")
        return None
    s, g = get_scan_and_group(v, tuple(args[1:]))
    if is_empty(g):
        g = view_get(v, "curGroup")
    nscans = view_get(v, "nscans", g)
    val = None
    param_name = fix_bad_chars(args[0])
    fhandle = args[3] if len(args) >= 4 else None
    remove_empties = args[4] if len(args) >= 5 else False
    grp = _group_struct(g)
    ap = grp.get("auxParams") if "auxParams" in grp else None
    if (nscans >= s) and (s > 0) and ("auxParams" in grp) and (mlength(ap) >= s):
        a = as_list(ap)[s - 1]
        if param_name in a:
            if not is_empty(a[param_name]):
                val = _copy(a[param_name])
                # val can still be a cell (scan copied without its original raw scan)
                if _iscell(val) and mlength(val) == 1:
                    val = as_list(val)[0] if isinstance(val, np.ndarray) else val[0]
                if not is_empty(fhandle):
                    if _iscell(val):
                        if isinstance(val, np.ndarray):
                            out = np.empty(val.shape, dtype=object)
                            for idx in np.ndindex(val.shape):
                                out[idx] = fhandle(v, val[idx])
                            val = out
                        else:
                            val = [fhandle(v, x) for x in val]
                    else:
                        val = fhandle(v, val)
    # if the field does not exist, then check original
    if is_empty(val):
        os_, og = view_get(v, "originalScanNum", s, g)
        os_l, og_l = _idxlist(os_), _idxlist(og)
        if os_l:
            val = []
            for osn, ogn in zip(os_l, og_l):
                x = view_get(v, "auxParam", param_name, osn, ogn, fhandle, remove_empties)
                # don't let the cell arrays get too nested
                if _iscell(x) and mlength(x) == 1:
                    x = as_list(x)[0] if isinstance(x, np.ndarray) else x[0]
                val.append(x)
            if remove_empties:
                val = [x for x in val if not is_empty(x)]
    return val


@getter("totalframes")
def _totalframes(v, param, args):
    """n = viewGet(view,'totalFrames',scanNum,[groupNum])"""
    s, g = get_scan_and_group(v, args, param)
    if _scan_ok(v, s, g):
        return _scan_params(g, s).totalFrames
    return None


@getter("junkframestotal", "totaljunkedframes")
def _totaljunkedframes(v, param, args):
    """n = viewGet(view,'totalJunkedFrames',scanNum,[groupNum])"""
    s, g = get_scan_and_group(v, args, param)
    val = None
    if _scan_ok(v, s, g) and "totalJunkedFrames" in _scan_params(g, s):
        val = _copy(_scan_params(g, s).totalJunkedFrames)
    if is_empty(val):
        # MATLAB quirk: length() of originalFileName -- if it were stored as a char string
        # rather than a cell this counts characters.
        num_time_series = max(1, mlength(view_get(v, "originalFilename", s, g)))
        val = np.zeros((1, num_time_series))
    return val


@getter("junkframes")
def _junkframes(v, param, args):
    """n = viewGet(view,'junkFrames',scanNum,[groupNum])"""
    s, g = get_scan_and_group(v, args, param)
    if _scan_ok(v, s, g):
        return _copy(_scan_params(g, s).junkFrames)
    return None


@getter("nframes", "numframes", "nvolumes", "numvolumes")
def _nframes(v, param, args):
    """n = viewGet(view,'nFrames',scanNum,[groupNum])"""
    s, g = get_scan_and_group(v, args, param)
    if _scan_ok(v, s, g):
        return _scan_params(g, s).nFrames
    return None


@getter("frameperiod")
def _frameperiod(v, param, args):
    """framePeriod = viewGet(view,'framePeriod',scanNum,[groupNum])"""
    s, g = get_scan_and_group(v, args, param)
    if is_empty(g):
        g = view_get(v, "currentGroup")
    if _scan_ok(v, s, g):
        return _scan_params(g, s).framePeriod
    return None


@getter("tseriespathstr", "tseriespath")
def _tseriespath(v, param, args):
    """tseriesPath = viewGet(view,'tseriesPath',scanNum,[groupNum])"""
    s, g = get_scan_and_group(v, args, param)
    ngroups = view_get(v, "ngroups")
    if g is not None and (g > 0) and (g <= ngroups):
        if _scan_ok(v, s, g):
            return os.path.join(view_get(v, "tseriesDir", g), _scan_params(g, s).fileName)
    return None


@getter("tseriesfile")
def _tseriesfile(v, param, args):
    """filename = viewGet(view,'tseriesFile',scanNum,groupNum)"""
    s, g = get_scan_and_group(v, args, param)
    sp = _group_struct(g).get("scanParams")
    if s <= mlength(sp):
        # MATLAB has no s > 0 check here: s < 1 is an index error (enforced by _scan_params)
        return _scan_params(g, s).fileName
    return None


@getter("scannum")
def _scannum(v, param, args):
    """[scanNum,groupNum] = viewGet(view,'scanNum',tseriesFileName,[groupNum])

    Always returns the tuple ``(scanNum, groupNum)`` (MATLAB's val, val2); each is None / int /
    (1,n) array. Matching is on the file name without directory and extension."""
    if len(args) == 0:
        raise ValueError("(viewGet) scanNum: Must specify tseriesFileName.")
    _, tseries_file_name, _ = _fileparts(args[0])
    if len(args) > 1:
        group_nums = view_get(v, "groupNum", args[1])
        if is_empty(group_nums):
            mlr.disp("(viewGet) scanNum: Unknown group")
            return None, None
        group_nums = _idxlist(group_nums)
    else:
        group_nums = list(range(1, len(mlr.groups) + 1))
    scan_match, group_match = [], []
    for gn in group_nums:
        for sn, sp in enumerate(as_list(_group_struct(gn).get("scanParams")), start=1):
            _, scan_file_name, _ = _fileparts(sp.fileName)
            if scan_file_name == tseries_file_name:
                scan_match.append(sn)
                group_match.append(gn)
    val, val2 = scan_match, group_match
    unique_groups = sorted(set(group_match))
    if len(unique_groups) != len(group_match):
        val, val2 = [], []
        for ug in unique_groups:
            which = [i for i, gm in enumerate(group_match) if gm == ug]
            if len(which) > 1:
                mlr.warn(
                    "(viewGet:scanNum) !!! Scans %s in group %s have the same filename: %s. "
                    "Returning only scan %i. !!!\nNote this should not happen because tseries "
                    "names for scans are meant to be unique identifiers. You should probably "
                    "delete one of the scans." % (
                        " ".join(str(scan_match[i]) for i in which),
                        view_get(v, "groupName", group_match[which[0]]),
                        view_get(v, "tSeriesFile", scan_match[which[0]], group_match[which[0]]),
                        scan_match[which[0]]))
            val.append(scan_match[which[0]])
            val2.append(group_match[which[0]])
    return _idxvec(val), _idxvec(val2)


@getter("scannumfromdescription")
def _scannumfromdescription(v, param, args):
    """scanNum = viewGet(view,'scanNumFromDescription',description,<groupNum>,<searchType>)"""
    if len(args) == 0:
        mlr.disp("(viewGet) scanNumFromDescription: Must specify description.")
        return None
    search = args[0]
    if len(args) > 1:
        # MATLAB quirk: an unknown group gives groupNum=[] -> nScans/description then use the
        # current group
        group_num = view_get(v, "groupNum", args[1])
    else:
        group_num = view_get(v, "curGroup")
    search_type = args[2] if len(args) > 2 else "anywhere"
    if search_type not in ("anywhere", "anywhereCaseSensitive", "exact",
                           "exactCaseInsensitive", "regexp"):
        mlr.disp(f"(viewGet) scanNumFromDescription: Unknwon searchType {search_type}")
        return None
    val = []
    for sn in range(1, (view_get(v, "nScans", group_num) or 0) + 1):
        d = view_get(v, "description", sn, group_num)
        d = d if isinstance(d, str) else None
        if search_type == "anywhere":
            # MATLAB quirk: strfind with an empty pattern returns [] -> no match
            if d is not None and search != "" and search.lower() in d.lower():
                val.append(sn)
        elif search_type == "anywhereCaseSensitive":
            if d is not None and search != "" and search in d:
                val.append(sn)
        elif search_type == "exact":
            if d is not None and d == search:
                val.append(sn)
        elif search_type == "exactCaseInsensitive":
            if d is not None and d.lower() == search.lower():
                val.append(sn)
        elif search_type == "regexp":
            # MATLAB regexp with an empty match list -> []; Python re syntax is close enough
            # for the patterns used in practice (^, $, character classes, ...)
            if d is not None and search != "" and re.search(search, d) is not None:
                val.append(sn)
    return _idxvec(val)


@getter("originalscannum")
def _originalscannum(v, param, args):
    """[scanNum,groupNum] = viewGet(view,'originalScanNum',scanNum,[groupNum])

    Always returns the tuple ``(scanNums, groupNums)`` (None / int / (1,n) array each)."""
    s, g = get_scan_and_group(v, args, param)
    ofn = view_get(v, "originalFileName", s, g)
    ogn = view_get(v, "originalGroupName", s, g)
    if isinstance(ofn, str) and ofn:
        # MATLAB quirk: brace-indexing a char array errors
        raise TypeError("(viewGet:originalScanNum) Brace indexing is not supported for "
                        "variables of this type (originalFileName is not a cell).")
    names, gnames = as_list(ofn), as_list(ogn)
    osn, ogr = [], []
    for i, name in enumerate(names):
        gnum = view_get(v, "groupNum", gnames[i])
        sn, gn = view_get(v, "scanNum", name, gnum)
        if not is_empty(sn):
            osn.extend(_idxlist(sn)[:1])
            ogr.extend(_idxlist(gn)[:1])
    return _idxvec(osn), _idxvec(ogr)


@getter("originalfilename")
def _originalfilename(v, param, args):
    """originalFileName = viewGet(view,'originalFileName',scanNum,[groupNum])  ([] if same as fileName)"""
    s, g = get_scan_and_group(v, args, param)
    if _scan_ok(v, s, g):
        sp = _scan_params(g, s)
        if "originalFileName" in sp:
            val = _copy(sp.originalFileName)
            if _if_strcmp(val, sp.fileName):
                val = None
            return val
    return None


@getter("originalgroupname")
def _originalgroupname(v, param, args):
    """originalGroupName = viewGet(view,'originalGroupName',scanNum,[groupNum])"""
    s, g = get_scan_and_group(v, args, param)
    if _scan_ok(v, s, g):
        sp = _scan_params(g, s)
        if "originalGroupName" in sp:
            # MATLAB quirk: tests the originalGroupName field but compares originalFileName
            # with fileName (errors if originalFileName is missing)
            val = sp.originalFileName
            if _if_strcmp(val, sp.fileName):
                return None
            return _copy(sp.originalGroupName)
    return None


@getter("niftihdr")
def _niftihdr(v, param, args):
    """hdr = viewGet(view,'niftiHdr',scanNum,[groupNum])"""
    s, g = get_scan_and_group(v, args, param)
    if _scan_ok(v, s, g):
        return _copy(_scan_params(g, s).niftiHdr)
    return None


@getter("sformcode", "scansformcode")
def _sformcode(v, param, args):
    """sformCode = viewGet(view,'sformcode',[scanNum],[groupNum])"""
    s, g = get_scan_and_group(v, args, param)
    if _scan_ok(v, s, g):
        h = _scan_params(g, s).niftiHdr
        return h.sform_code if "sform_code" in h else None
    return None


@getter("scanqformcode")
def _scanqformcode(v, param, args):
    """qformCode = viewGet(view,'scanQformCode',[scanNum],[groupNum])"""
    s, g = get_scan_and_group(v, args, param)
    if _scan_ok(v, s, g):
        h = _scan_params(g, s).niftiHdr
        return h.qform_code if "qform_code" in h else None
    return None


@getter("scanvol2tal")
def _scanvol2tal(v, param, args):
    """xform = viewGet(view,'scanVol2tal',[scanNum],[groupNum])"""
    s, g = get_scan_and_group(v, args, param)
    if _scan_ok(v, s, g):
        return _copy(_scan_params(g, s).vol2tal)
    return None


@getter("scanvol2mag")
def _scanvol2mag(v, param, args):
    """xform = viewGet(view,'scanVol2mag',[scanNum],[groupNum])"""
    s, g = get_scan_and_group(v, args, param)
    if _scan_ok(v, s, g):
        return _copy(_scan_params(g, s).vol2mag)
    return None


@getter("scan2tal")
def _scan2tal(v, param, args):
    """xform = viewGet(view,'scan2tal',[scanNum],[groupNum])  (includes shiftOriginXform)"""
    s, g = get_scan_and_group(v, args, param)
    if _scan_ok(v, s, g):
        return xforms.scan2tal(_scan_params(g, s))
    return None


@getter("scan2mag", "scanxform")
def _scan2mag(v, param, args):
    """xform = viewGet(view,'scan2mag',[scanNum],[groupNum])

    'scanXform' is scan2mag without the shiftOriginXform (old convention)."""
    s, g = get_scan_and_group(v, args, param)
    if _scan_ok(v, s, g):
        sp = _scan_params(g, s)
        code = sp.niftiHdr.get("sform_code")
        if (not is_empty(code) and float(np.asarray(code).ravel()[0]) == 0
                and get_pref("verbose") == "Yes"):
            _one_time_warning(f"noScanSform_{s}_{g}",
                              "(viewGet:scanXform) sform is not set. Using qform to align to "
                              "base anatomy. Run mrAlign then mrUpdateNiftiHdr to fix this")
        if param == "scanxform":
            return xforms.scan_xform(sp)
        return xforms.scan2mag(sp)
    return None


@getter("scan2roi")
def _scan2roi(v, param, args):
    """xform = viewGet(view,'scan2roi',[roiNum],[scanNum],[groupNum])  (includes shiftOriginXform)"""
    s, g = get_scan_and_group(v, args, param, 2)
    nscans = view_get(v, "nscans", g)
    r = get_roi_num(v, args)
    n_rois = view_get(v, "numrois")
    if (not is_empty(r) and not is_empty(s) and nscans is not None
            and nscans >= s and s > 0 and n_rois >= r and r > 0):
        # one-time warnings of the MATLAB case are not reproduced; the matrix is identical
        return xforms.scan2roi(v.s.ROIs[r - 1], _scan_params(g, s))
    return None


@getter("scan2scan")
def _scan2scan(v, param, args):
    """xform = viewGet(view,'scan2scan',[fromScanNum],[fromGroupNum],[toScanNum],[toGroupNum])"""
    s_from, g_from = get_scan_and_group(v, args, param)
    s_to, g_to = get_scan_and_group(v, args, param, 3)
    if _scan_ok(v, s_from, g_from) and _scan_ok(v, s_to, g_to):
        return xforms.scan2scan(_scan_params(g_from, s_from), _scan_params(g_to, s_to))
    return None


@getter("scanqform")
def _scanqform(v, param, args):
    """qform = viewGet(view,'scanQform',[scanNum],[groupNum])"""
    s, g = get_scan_and_group(v, args, param)
    if _scan_ok(v, s, g):
        return xforms.scan_qform(_scan_params(g, s))
    return None


@getter("scansform")
def _scansform(v, param, args):
    """sform = viewGet(view,'scanSform',[scanNum],[groupNum])  (qform44 if sform_code is 0)"""
    s, g = get_scan_and_group(v, args, param)
    if _scan_ok(v, s, g):
        sp = _scan_params(g, s)
        code = sp.niftiHdr.get("sform_code")
        if ("sform_code" in sp.niftiHdr and not is_empty(code)
                and not np.any(np.asarray(code)) and get_pref("verbose") == "Yes"):
            _one_time_warning(f"noScanSform_{s}_{g}",
                              "(viewGet:scanXform) sform is not set. Using qform to align to "
                              "base anatomy. Run mrAlign then mrUpdateNiftiHdr to fix this")
        return xforms.scan_sform(sp)
    return None


@getter("scanvoxelsize")
def _scanvoxelsize(v, param, args):
    """voxelSize = viewGet(view,'scanVoxelSize',scanNum,[groupNum])"""
    s, g = get_scan_and_group(v, args, param)
    if _scan_ok(v, s, g):
        return _copy(_scan_params(g, s).voxelSize)
    return None


@getter("scandims")
def _scandims(v, param, args):
    """dims = viewGet(view,'scanDims',scanNum,[groupNum])"""
    s, g = get_scan_and_group(v, args, param)
    if _scan_ok(v, s, g):
        return _copy(_scan_params(g, s).dataSize)
    return None


@getter("description")
def _description(v, param, args):
    """string = viewGet(view,'description',scanNum,[groupNum])"""
    s, g = get_scan_and_group(v, args, param)
    if _scan_ok(v, s, g):
        return _scan_params(g, s).description
    return None


# out of scope for Phase 1 (design note): registered so the error is explicit
def _prepend_etc(v, filename):
    """viewGetPrependEtc: the stimfile name inside the session's Etc directory.

    ``etcDir`` is None when <homeDir>/Etc does not exist; MATLAB's fullfile([],name) is name."""
    return os.path.join(view_get(v, "etcDir") or "", str(filename))


def _load_stimfile(v, filename):
    """viewGetLoadStimFile: load one stimfile out of Etc and tag it with its ``filetype``."""
    from ..io.matfile import loadmat
    path = _prepend_etc(v, filename)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"(viewGet:viewGetLoadStimfile): Could not find stimfile {path}")
    d = loadmat(path)
    sf = MatStruct()
    for k, val in d.items():
        if not k.startswith("__"):
            sf[k] = val
    if "mylog" in sf:
        sf.filetype = "eventtimes"
        mylog = sf.mylog
        for name in ("stimtimes_s", "stimdurations_s"):
            if name in mylog and not is_empty(mylog[name]):
                c = mylog[name]
                flat = c.ravel(order="F") if isinstance(c, np.ndarray) and c.dtype == object else None
                if flat is not None:
                    for i, e in enumerate(flat):
                        a = np.asarray(e)
                        if a.ndim == 2 and a.shape[0] > 1:
                            flat[i] = a.T
        if "stimNames" in mylog:
            sf.stimNames = mylog.stimNames
            del mylog.stimNames
    elif "stimts" in sf:
        sf.filetype = "afni"
    elif "myscreen" in sf:
        sf.filetype = "mgl"
    elif "stimvol" in sf:
        sf.filetype = "stimvol"
    else:
        sf.filetype = "unknown"
    sf.filename = path
    return sf


@getter("stimfile")
def _stimfile(v, param, args):
    """stimfile = viewGet(view,'stimfile',[scanNum],[groupNum],[removeEmpties]).

    A list of the loaded stimfiles of the scan; for a concatenation or an average these come from
    the original scans (``auxParam`` walks back through ``originalScanNum``)."""
    s, g = get_scan_and_group(v, args, param)
    remove_empties = args[2] if len(args) >= 3 else True
    val = view_get(v, "auxParam", "stimFileName", s, g, _load_stimfile, remove_empties)
    return None if is_empty(val) else _cell_array(val)


@getter("stimfilename")
def _stimfilename(v, param, args):
    """stimFileName = viewGet(view,'stimFileName',[scanNum],[groupNum]): full paths inside Etc."""
    s, g = get_scan_and_group(v, args, param)
    val = view_get(v, "auxParam", "stimFileName", s, g, _prepend_etc, 1)
    return [] if is_empty(val) else _cell_array(val)


def _cell_array(val):
    """cellArray(val): wrap a lone value in a list, leave lists/cells alone."""
    if isinstance(val, list):
        return val
    if isinstance(val, np.ndarray) and val.dtype == object:
        return list(val.ravel(order="F"))
    return [val]


_not_ported("fidinfo")


def _prepend_pre(v, filename):
    """viewGetPrependPre: a Varian fid name inside the session's Pre directory."""
    return os.path.join(view_get(v, "homeDir") or "", "Pre", str(filename))


@getter("fidfilename")
def _fidfilename(v, param, args):
    """fidFileName = viewGet(view,'fidFileName',[scanNum],[groupNum]): the scan's Varian fid
    names (auxParam fidFilename) inside <homeDir>/Pre -- those of the original scans for a
    concatenation or an average --; [] when it has none (only Varian sessions do). Edit > Scan >
    Edit Stimfile looks for a physiology .car file in them (plot/editstimfile.py)."""
    s, g = get_scan_and_group(v, args, param)
    val = view_get(v, "auxParam", "fidFilename", s, g, _prepend_pre, 1)
    return [] if is_empty(val) else _cell_array(val)


@getter("concatinfo")
def _concatinfo(v, param, args):
    """concatInfo = viewGet(view,'concatInfo',[scanNum],[groupNum]): the ``concatInfo`` variable of
    ``<tseriesPath>/<tseriesFile>.mat`` if that file exists (else None)."""
    s, g = get_scan_and_group(v, args, param)
    path = view_get(v, "tseriesPath", s, g)
    if is_empty(path):
        return None
    mat = os.path.splitext(path)[0] + ".mat"
    if os.path.isfile(mat):
        from ..io.matfile import loadmat
        d = loadmat(mat, variable_names=["concatInfo"])
        return d.get("concatInfo")
    return None


_not_ported("stimfileold")
_not_ported("stimfilenameold")


def _mouse_down(v, field):
    vn = view_get(v, "viewNum")
    state = mlr.interrogator.get(vn) if vn is not None else None
    if isinstance(state, dict):
        return state.get(field)
    return None


@getter("mousedownscancoords")
def _mousedownscancoords(v, param, args):
    """scanCoords = viewGet(view,'mouseDownScanCoords')

    The scan voxel of the last click mrInterrogator handled (``MLR.interrogator{viewNum}``; set
    by plot/interrogators.py run_interrogator), [nan nan nan] outside the scan; None before any
    click."""
    return _mouse_down(v, "mouseDownScanCoords")


@getter("mousedownbasecoords")
def _mousedownbasecoords(v, param, args):
    """baseCoords = viewGet(view,'mouseDownBaseCoords')

    The base coordinates of the last click mrInterrogator handled (makeFlat's start point; set
    by plot/interrogators.py run_interrogator), [nan nan nan] off the base; None before any
    click."""
    return _mouse_down(v, "mouseDownBaseCoords")


@getter("spikeinfo")
def _spikeinfo(v, param, args):
    """eyepos = viewGet(view,'spikeinfo',scanNum,[groupNum]);

    The spike detection results stored for the scan (mlrSpikeDetector:
    ``MLR.groups(g).auxParams(s).spikeinfo``), or None -- also when they were computed for
    another time-series file than the scan's now (their ``filename`` is checked)."""
    s, g = get_scan_and_group(v, args, param)
    if is_empty(g) or is_empty(s):
        return None
    if not g > 0:                       # (MATLAB's `if` stops at the first false operand)
        return None
    ap = _group_struct(g).get("auxParams")
    if not (mlength(ap) >= s and s > 0):
        return None
    elem = as_list(ap)[int(s) - 1]
    if "spikeinfo" not in elem:
        return None
    val = elem.spikeinfo
    if isinstance(val, MatStruct) and "filename" in val \
            and not _if_strcmp(val.filename, view_get(v, "tSeriesFile", s, g)):
        return None                     # computed for another file
    return None if is_empty(val) else _copy(val)


_not_ported("eyepos")
_not_ported("eyeposfilename")


def _isfield(x, name) -> bool:
    """MATLAB ``isfield(x, name)``: false for anything that is not a struct."""
    return isinstance(x, MatStruct) and name in x


def _mat_empty(x) -> bool:
    """MATLAB ``isempty`` of a value viewGet holds: [] (None), '' or an array without elements;
    a struct, a logical or a number is not empty."""
    if x is None:
        return True
    if isinstance(x, str):
        return x == ""
    if isinstance(x, (list, tuple)):
        return len(x) == 0
    if isinstance(x, np.ndarray):
        return x.size == 0
    return False


def _number(x):
    """A numeric scalar as a float, else None (text, structs, arrays of several values)."""
    if isinstance(x, (bool, np.bool_)):
        return float(x)
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    if isinstance(x, np.ndarray) and x.dtype.kind in "biuf" and x.size == 1:
        return float(x.ravel()[0])
    return None


@getter("3d")
def _3d(v, param, args):
    """is3d = viewGet(view,'3d',scanNum,[groupNum]);

    Whether the scan's sequence is 3-D, from its dicom headers (viewGet 'dicom'): the
    MRAcquisitionType of a dicomInfo struct as stored (the text '2D' or '3D', as MATLAB returns
    it), or for a header dump (readdicomheader) whether its ACQ.MR_Acquisition_Type_ is '3D' (a
    bool: MATLAB's strcmp). The trailing underscore comes from a blank before the second '//':
    the CTN DICOM dictionary that AFNI's dicom_hdr shares names this element 'ACQ MR Acquisition
    Type ' (a published dicom_hdr excerpt reads '// ACQ MR Acquisition Type //2D', and
    Washington University's dcm_to_4dfp dcmdict.c has the same entry), so such dumps answer; a
    dump written without that blank gives MR_Acquisition_Type and no answer. (Not checked
    against AFNI's own source; MATLAB reads both lines so, and its viewGet 3d of a dump with
    the blank is true: validation/filemenu_check.m, 2026-11-30.) Messages as
    MATLAB's for headers that disagree or are missing. None without dicom information."""
    s, g = get_scan_and_group(v, args, param)
    dicom = view_get(v, "dicom", s, g)
    val = None
    if _mat_empty(dicom):
        return val
    missing = False
    for d in dicom:
        if _isfield(d, "MRAcquisitionType"):
            thisval = d.MRAcquisitionType
        elif _isfield(d, "ACQ") and _isfield(d.ACQ, "MR_Acquisition_Type_"):
            thisval = d.ACQ.MR_Acquisition_Type_ == "3D"
        else:
            missing = True
            thisval = None
        if _mat_empty(val):
            val = thisval
        elif not _mat_empty(thisval) and not _isequal(val, thisval):
            mlr.disp("(viewGet:3D) Data collected with both 3D and 2D sequence types")
    if missing and not _mat_empty(val):
        mlr.disp("(viewGet:3D) Missing dicom headers for some component scans. Assuming all "
                 f"scans are {val}")
    return val


def _isequal(a, b) -> bool:
    try:
        return bool(np.array_equal(np.asarray(a), np.asarray(b)))
    except Exception:  # noqa: BLE001
        return a == b


@getter("tr")
def _tr(v, param, args):
    """tr = viewGet(view,'tr',scanNum,[groupNum]);

    The TR of the pulse sequence in seconds, from the scan's dicom headers (viewGet 'dicom'):
    RepetitionTime / 1000 of a dicomInfo struct, or ACQ.Repetition_Time / 1000 of a header dump
    -- the first header that has one; MATLAB's message when another header's differs. Not
    necessarily the time between volumes (framePeriod). None without dicom information. (A value
    that is not a number -- text MATLAB would divide character by character -- counts as
    missing.)"""
    s, g = get_scan_and_group(v, args, param)
    dicom = view_get(v, "dicom", s, g)
    val = None
    if _mat_empty(dicom):
        return val
    for d in dicom:
        thistr = None
        if _isfield(d, "RepetitionTime"):
            x = _number(d.RepetitionTime)
            thistr = None if x is None else x / 1000
        elif _isfield(d, "ACQ") and _isfield(d.ACQ, "Repetition_Time"):
            x = _number(d.ACQ.Repetition_Time)
            thistr = None if x is None else x / 1000
        if thistr is not None:
            if val is None:
                val = thistr
            elif val != thistr:
                mlr.disp("(viewGet) Data collected with different TR: %0.2f vs %0.2f" % (val, thistr))
    return val


@getter("dicom")
def _dicom(v, param, args):
    """dicom = viewGet(view,'dicom',scanNum,[groupNum]);

    The scan's dicom headers, a list (MATLAB's cellArray): its dicomInfo auxParam -- or, when it
    has none, its original scans' (viewGet 'auxParam') --, else every header dump that viewGet
    'dicomName' finds, read with readdicomheader (io/dicomheader.py). [] when there is neither
    (MATLAB's {}). MATLAB quirk kept: a scan with original scans gets their auxParams, a list of
    None where they have no dicomInfo, which is not empty -- so header dumps are read only for a
    scan without originals (dicomName's own search of the originals never runs)."""
    from ..io.dicomheader import read_dicom_header
    s, g = get_scan_and_group(v, args, param)
    val = view_get(v, "auxParam", "dicomInfo", s, g)
    if _mat_empty(val):
        val = [read_dicom_header(name) for name in view_get(v, "dicomName", s, g) or []]
    if _mat_empty(val):
        return []
    if isinstance(val, list):                       # cellArray: a cell is passed back as it is
        return val
    if isinstance(val, np.ndarray) and val.dtype == object:
        return list(val.ravel(order="F"))
    return [val]


@getter("dicomname")
def _dicomname(v, param, args):
    """dicomName = viewGet(view,'dicomName',scanNum,[groupNum]);

    The dicom header dumps of the scan, a list of paths: ``<tseries name>-header.txt`` beside its
    time series if that is a file, else those of its original scans (viewGet
    'originalScanNum'), in their order; [] when none. (A scan that is its own original -- MATLAB
    recurses until it fails -- is not followed twice.)"""
    s, g = get_scan_and_group(v, args, param)
    return _dicom_names(v, s, g, frozenset())


def _dicom_names(v, s, g, seen) -> list:
    path = view_get(v, "tseriesPath", s, g)
    d, name, _ = _fileparts(str(path)) if not is_empty(path) else ("", "", "")
    first = os.path.join(d, f"{name}-header.txt")
    if os.path.isfile(first):
        return [first]
    names = []
    seen = seen | {(s, g)}
    osn, ogn = view_get(v, "originalScanNum", s, g)
    for os_, og in zip(_idxlist(osn), _idxlist(ogn)):
        if (os_, og) in seen:
            continue
        names.extend(_dicom_names(v, os_, og, seen))
    return names


def _tseries_mat(v, args, param):
    """``[tSeriesPath tSeriesName] = fileparts(viewGet(view,'tSeriesPathStr',s,g))`` and the
    ``<tSeriesPath>/<tSeriesName>.mat`` beside the time series, if it is a file; else None."""
    s, g = get_scan_and_group(v, args, param)
    path = view_get(v, "tSeriesPathStr", s, g)
    if is_empty(path):
        return None
    d, name, _ = _fileparts(str(path))
    mat = os.path.join(d, name + ".mat")
    return mat if os.path.isfile(mat) else None


@getter("transforms")
def _transforms(v, param, args):
    """transforms = viewGet(view,'transforms',scanNum,[groupNum])

    The motion compensation transforms saved beside the scan's time series (the ``transforms``
    variable of ``<tseries name>.mat``, which motionComp, motionCompWithinScan and
    motionCompBetweenScans write -- MATLAB's and analysis/motioncomp.py's): a MATLAB cell (object
    array, 1 x nFrames) of 4 x 4 matrices, as stored. None when there is no such file or
    variable."""
    mat = _tseries_mat(v, args, param)
    if mat is None:
        return None
    from ..io.matfile import loadmat
    return loadmat(mat, variable_names=["transforms"]).get("transforms")


@getter("params")
def _params(v, param, args):
    """params = viewGet(view,'params',scanNum,[groupNum])

    The ``.mat`` file saved beside the scan's time series (``load(<tseries name>.mat)``: a struct
    of all its variables -- for a motion-compensated scan params, transforms, tseriesFileName and
    evalstr; for an averaged or concatenated one its params, concatInfo, ...). None when there is
    no such file."""
    mat = _tseries_mat(v, args, param)
    if mat is None:
        return None
    from ..io.matfile import loadmat
    return MatStruct(loadmat(mat))


# ----------------------------------------------------------------------------------------------
# volumeGet (reached through viewGet's ``otherwise`` branch)
# ----------------------------------------------------------------------------------------------
def _volume_get(*names):
    """Register a volumeGet case: viewGet's ``otherwise`` prints a message for view=[] and
    errors for non-Volume views before dispatching to volumeGet."""
    def deco(f):
        def wrapper(v, param, args):
            if v is None:
                mlr.disp(f"(viewGet) No viewGet for {param}")
                return None
            if str(v.s.viewType).lower() != "volume":
                raise ValueError("Unknown type of View.")
            return f(v, param, args)
        wrapper.__name__ = f.__name__
        wrapper.__doc__ = f.__doc__
        getter(*names)(wrapper)
        return f
    return deco


@_volume_get("tseriessize")
def _tseriessize(v, param, args):
    """tseriessize = viewGet(view,'tseriessize',[scanNum],[groupNum])  ([datasize nframes])"""
    s, g = get_scan_and_group(v, args, param)
    if _scan_ok(v, s, g):
        datasize = view_get(v, "datasize", s, g)
        nframes = view_get(v, "nframes", s, g)
        return np.hstack([np.asarray(datasize, dtype=float).reshape(1, -1),
                          np.asarray(nframes, dtype=float).reshape(1, -1)])
    return None


@_volume_get("datasize", "dims")
def _datasize(v, param, args):
    """datasize = viewGet(view,'datasize',[scanNum],[groupNum])"""
    s, g = get_scan_and_group(v, args, param)
    if _scan_ok(v, s, g):
        return _copy(_scan_params(g, s).dataSize)
    return None


@_volume_get("slicedims")
def _slicedims(v, param, args):
    """slicedims = viewGet(view,'slicedims',[scanNum],[groupNum])"""
    s, g = get_scan_and_group(v, args, param)
    if _scan_ok(v, s, g):
        datasize = np.asarray(view_get(v, "datasize", s, g), dtype=float)
        return datasize.ravel(order="F")[0:2].reshape(1, 2)
    return None


@_volume_get("nslices")
def _nslices(v, param, args):
    """nslices = viewGet(view,'nslices',[scanNum],[groupNum])"""
    s, g = get_scan_and_group(v, args, param)
    if _scan_ok(v, s, g):
        datasize = np.asarray(view_get(v, "datasize", s, g), dtype=float)
        return _scalar(datasize.ravel(order="F")[2])
    return None


@_volume_get("sliceorder")
def _sliceorder(v, param, args):
    """sliceOrder = viewGet(view,'sliceOrder',[scanNum],[groupNum])  (site-dependent)"""
    s, g = get_scan_and_group(v, args, param)
    if not _scan_ok(v, s, g):
        return None
    nslices = view_get(v, "nslices", s, g)
    site = get_pref("site")
    if site == "NYU":
        if nslices % 2 == 1:
            val = list(range(1, nslices + 1, 2)) + list(range(2, nslices, 2))
        else:
            val = list(range(2, nslices + 1, 2)) + list(range(1, nslices, 2))
    elif str(site).lower() == "nottingham":
        # interleave setting on a Philips scanner (7T)
        jump = int(mround(np.sqrt(nslices)))
        val = []
        for i in range(1, jump + 1):
            val += list(range(i, nslices + 1, jump))
    else:
        # MATLAB checks fidInfo = viewGet(view,'fidInfo',s,g) (Varian fid files; not ported).
        # fidInfo is empty exactly when auxParam 'fidFilename' is empty.
        fid = view_get(v, "auxParam", "fidFilename", s, g)
        if is_empty(fid):
            mlr.warn("(viewGet) Slice ordering is unknown for this site. Using default order: "
                     "[1:nslices]. If this is incorrect, then edit viewGet sliceOrder to add "
                     "the convention for your site.")
            val = list(range(1, nslices + 1))
        elif isinstance(fid, list) and all(is_empty(x) for x in fid):
            # MATLAB quirk: for scans derived from originals without fid files, fidInfo is a
            # cell of empties ({[]}) -> fidInfo{1}.sliceOrder errors in MATLAB
            raise TypeError("(viewGet:sliceOrder) Dot indexing is not supported for variables "
                            "of this type (fidInfo{1} is empty).")
        else:
            raise NotImplementedError("viewGet 'sliceOrder' from fidInfo not ported yet")
    return np.array([val], dtype=float)


@_volume_get("slicetimes")
def _slicetimes(v, param, args):
    """sliceTimes = viewGet(view,'sliceTimes',[scanNum],[groupNum])"""
    s, g = get_scan_and_group(v, args, param)
    slice_order = view_get(v, "sliceOrder", s, g)
    nslices = view_get(v, "nslices", s, g)
    val = np.zeros((1, nslices))
    idx = np.asarray(slice_order).ravel(order="F").astype(int) - 1
    val[0, idx] = np.arange(nslices) / nslices
    return val


@_volume_get("panelhandle")
def _panelhandle(v, param, args):
    """h = viewGet(view,'panelHandle','Panel name')  (from mlr.panels: [(name, handle), ...])"""
    if len(args) < 1:
        mlr.disp("(viewGet) Must specify panel name to get panel handle")
        return None
    val = None
    for p in (mlr.panels or []):
        # no break: the last matching panel wins, as in MATLAB
        if p[0] == args[0]:
            val = p[1]
    return val


@_volume_get("callback")
def _callback(v, param, args):
    """callbackFunctionHandles = viewGet(v,'callback',callbackName)  (list of callables)"""
    if len(args) < 1:
        mlr.disp("(viewGet) Need to specify callbackName")
        return []
    # MATLAB compares stored names (case-sensitive) with lower(callbackName)
    return list(mlr.callbacks.get(str(args[0]).lower(), []))
