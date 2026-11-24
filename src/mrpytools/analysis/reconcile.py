"""Reconcile / merge functions for analysis and overlay params (MATLAB ``feval(reconcileFunction,...)``).

Ports of

* ``defaultReconcileParams``  (mrLoadRet/Analysis/defaultReconcileParams.m, incl. its
  ``checkParams`` subfunction and ``mlrFixDescriptionInParams``)
* ``defaultMergeParams``      (mrLoadRet/Analysis/defaultMergeParams.m)
* ``corAnalReconcileParams``  (mrLoadRet/Analysis/CorAnal/corAnalReconcileParams.m)
* ``corAnalMergeParams``      (mrLoadRet/Analysis/CorAnal/corAnalMergeParams.m)

and a name -> function registry used wherever MATLAB calls ``feval(name, ...)``::

    params, data = feval(analysis.reconcileFunction, groupName, params, data)
    merged, mergedData = feval(overlay.mergeFunction, groupName, oldP, newP, oldD, newD)

Calling conventions (Python):

* every reconcile function returns the tuple ``(params, data)`` (MATLAB's two outputs; callers
  that use only the first output take ``[0]``);
* every merge function returns ``(mergedParams, mergedData)``;
* MATLAB cells (``data``, ``params.detrend``, ``params.tseriesFile`` ...) may be passed as
  object ndarrays or Python lists; cells built here are returned as ``(1, n)`` object ndarrays
  (``{}`` as a ``(0, 0)`` object ndarray); numeric rows as ``(1, n)`` float arrays; MATLAB
  ``[]`` as ``None``;
* inputs are never modified (MATLAB value semantics): structs are copied before fields are
  changed.

Register additional (plugin) functions with :func:`register_function`.
"""

from __future__ import annotations

import os
import re

import numpy as np

from ..io.matfile import MatStruct, MatStructArray, as_list, is_empty
from ..core.mlr import mlr
from ..core.prefs import get_pref

__all__ = ["default_reconcile_params", "default_merge_params", "coranal_reconcile_params",
           "coranal_merge_params", "mlr_fix_description_in_params", "RECONCILE_FUNCTIONS",
           "register_function", "feval", "isequal", "isequaln", "mr_str2num"]


# ----------------------------------------------------------------------------------------------
# MATLAB helpers
# ----------------------------------------------------------------------------------------------
def _iscell(x) -> bool:
    return isinstance(x, (list, tuple)) or (isinstance(x, np.ndarray) and x.dtype == object)


def _clist(c) -> list:
    """MATLAB cell (object ndarray / list) -> Python list in linear order; [] -> []."""
    if c is None:
        return []
    if isinstance(c, (list, tuple)):
        return list(c)
    if isinstance(c, np.ndarray):
        if c.dtype == object:
            return list(c.ravel(order="F"))
        if c.size == 0:
            return []
    if isinstance(c, str) and c == "":
        return []
    raise TypeError("Cell contents reference from a non-cell array object.")


def _crow(lst, empty=(1, 0)) -> np.ndarray:
    """Python list -> MATLAB 1xN cell (object ndarray). ``empty`` = shape when N == 0."""
    if len(lst) == 0:
        return np.empty(empty, dtype=object)
    c = np.empty((1, len(lst)), dtype=object)
    for i, x in enumerate(lst):
        c[0, i] = x
    return c


def _cell_empty_like() -> np.ndarray:
    """MATLAB ``{}``."""
    return np.empty((0, 0), dtype=object)


def _cset(lst: list, k: int, value):
    """MATLAB ``c{k} = value`` on a list (grows with [] = None)."""
    while len(lst) < k:
        lst.append(None)
    lst[k - 1] = value


def _cget(c, k: int):
    """MATLAB ``c{k}`` (index error if out of range)."""
    lst = _clist(c)
    if k < 1 or k > len(lst):
        raise IndexError(f"Index exceeds the number of array elements ({len(lst)}).")
    return lst[k - 1]


def _mlength(x) -> int:
    """MATLAB ``length``."""
    if x is None:
        return 0
    if isinstance(x, (MatStruct, MatStructArray)):
        return 0 if x.size == 0 else int(max(x.shape))
    if isinstance(x, np.ndarray):
        return 0 if x.size == 0 else int(max(x.shape))
    if isinstance(x, (list, tuple, str)):
        return len(x)
    return 1


def _nums(x) -> list:
    """Numeric value -> list of numbers (linear order)."""
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return [float(e) for e in x]
    a = np.asarray(x)
    if a.dtype == object:
        return [float(e) for e in a.ravel(order="F")]
    return [float(e) for e in a.astype(float).ravel(order="F")]


def _int(x) -> int:
    return int(round(float(x)))


def _row(lst):
    """list of numbers -> (1, n) float row (MATLAB double row vector)."""
    return np.array([list(lst)], dtype=float).reshape(1, len(lst))


def _isfield(s, name) -> bool:
    return isinstance(s, MatStruct) and name in s


def _isnumeric(x) -> bool:
    """MATLAB isnumeric (logical and char are not numeric; [] is)."""
    if x is None:
        return True
    if isinstance(x, (bool, np.bool_, str)):
        return False
    if isinstance(x, (int, float, np.integer, np.floating, complex)):
        return True
    if isinstance(x, np.ndarray):
        return x.dtype.kind in "iufc"
    return False


def _mshape(x) -> tuple:
    """MATLAB size (trailing singletons beyond 2 dropped)."""
    if x is None:
        return (0, 0)
    if isinstance(x, str):
        return (1, len(x)) if x else (0, 0)
    if isinstance(x, (MatStruct, MatStructArray)):
        shp = tuple(x.shape)
    elif isinstance(x, (list, tuple)):
        shp = (1, len(x)) if x else (0, 0)
    elif isinstance(x, np.ndarray):
        shp = x.shape
        if len(shp) == 0:
            shp = (1, 1)
        elif len(shp) == 1:
            shp = (1, shp[0])
    else:
        shp = (1, 1)
    shp = list(shp)
    while len(shp) > 2 and shp[-1] == 1:
        shp.pop()
    return tuple(int(s) for s in shp)


def isequaln(a, b) -> bool:
    """MATLAB ``isequaln``: like :func:`isequal` but NaN == NaN."""
    return isequal(a, b, _nan=True)


def isequal(a, b, _nan: bool = False) -> bool:
    """MATLAB ``isequal``: same size and values (class ignored for numerics; NaN ~= NaN);
    structs must have the same field *set* (order ignored)."""
    if is_empty(a) and is_empty(b) and not isinstance(a, (MatStruct,)) and not isinstance(b, (MatStruct,)):
        return _mshape(a) == _mshape(b)
    if isinstance(a, MatStructArray) and a.size == 1:
        a = a[0]
    if isinstance(b, MatStructArray) and b.size == 1:
        b = b[0]
    if isinstance(a, MatStruct) or isinstance(b, MatStruct):
        if not (isinstance(a, MatStruct) and isinstance(b, MatStruct)):
            return False
        if set(a.keys()) != set(b.keys()):
            return False
        return all(isequal(a[k], b[k], _nan) for k in a.keys())
    if isinstance(a, MatStructArray) or isinstance(b, MatStructArray):
        if not (isinstance(a, MatStructArray) and isinstance(b, MatStructArray)):
            return False
        if _mshape(a) != _mshape(b) or set(a.fieldnames) != set(b.fieldnames):
            return False
        return all(isequal(x, y, _nan) for x, y in zip(a, b))
    if _iscell(a) or _iscell(b):
        if not (_iscell(a) and _iscell(b)):
            return False
        if _mshape(a) != _mshape(b):
            return False
        return all(isequal(x, y, _nan) for x, y in zip(_clist(a), _clist(b)))
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    # numeric / logical / char compared by value
    try:
        x = np.array([ord(c) for c in a], dtype=float) if isinstance(a, str) else np.asarray(a)
        y = np.array([ord(c) for c in b], dtype=float) if isinstance(b, str) else np.asarray(b)
    except Exception:
        return a == b
    if _mshape(a) != _mshape(b):
        return False
    try:
        xr, yr = x.ravel(order="F"), y.ravel(order="F")
        if _nan and xr.dtype.kind in "fc" and yr.dtype.kind in "fc":
            return bool(np.array_equal(xr, yr, equal_nan=True))
        return bool(np.array_equal(xr, yr))
    except Exception:
        return False


def mr_str2num(s):
    """mrStr2num (subset): parse a number or a bracketed list of numbers; None if not numeric."""
    if not isinstance(s, str):
        return s
    t = s.strip()
    if t.startswith("[") and t.endswith("]"):
        t = t[1:-1]
    toks = [x for x in re.split(r"[\s,;]+", t) if x]
    if not toks:
        return None
    vals = []
    for tok in toks:
        tl = tok.lower()
        try:
            if tl in ("inf", "+inf"):
                vals.append(np.inf)
            elif tl == "-inf":
                vals.append(-np.inf)
            elif tl == "nan":
                vals.append(np.nan)
            else:
                vals.append(float(tok))
        except ValueError:
            return None
    return vals[0] if len(vals) == 1 else _row(vals)


def _view_get(param, *args):
    from ..core.view import view_get
    return view_get(None, param, *args)


def _group_num(group_name):
    return _view_get("groupNum", group_name)


def _num_scans(group_num) -> int:
    if is_empty(group_num):
        # MATLAB viewGet([],'numScans',[]) -> getGroup on an empty view errors
        raise ValueError("(reconcile) unknown group")
    n = _view_get("numScans", group_num)
    return int(n or 0)


def _tseries_file(scan, group_num):
    return _view_get("tseriesFile", scan, group_num)


# ----------------------------------------------------------------------------------------------
# mlrFixDescriptionInParams
# ----------------------------------------------------------------------------------------------
def mlr_fix_description_in_params(params):
    """mlrFixDescriptionInParams: replace '[x...x]' in params.description by group:scans."""
    if _isfield(params, "description") and isinstance(params.description, str) \
            and "[x...x]" in params.description:
        params = params.copy(deep=False)
        desc = params.description
        swaploc = desc.find("[x...x]")
        group_name = params.groupName if _isfield(params, "groupName") else ""
        if _isfield(params, "scanList"):
            scan_nums = _nums(params.scanList)
        elif _isfield(params, "scanNum"):
            scan_nums = _nums(params.scanNum)
        else:
            scan_nums = []
        if len(scan_nums) > 1:
            scan_nums = sorted(scan_nums)
            diffs = np.diff(scan_nums)
            breaks = [i + 1 for i, d in enumerate(diffs) if d > 1] + [len(scan_nums)]
            scan_names = ""
            last = 1
            for this in breaks:
                if this - last > 0:
                    scan_names = "%s,%i-%i" % (scan_names, scan_nums[last - 1], scan_nums[this - 1])
                else:
                    scan_names = "%s,%i" % (scan_names, scan_nums[last - 1])
                last = this + 1
            if len(scan_names) > 1:
                scan_names = " [%s]" % scan_names[1:]
        elif len(scan_nums) == 1:
            scan_names = "%i" % scan_nums[0]
        else:
            scan_names = ""
        if not is_empty(group_name):
            params.description = "%s%s:%s%s" % (desc[:swaploc], group_name, scan_names, desc[swaploc + 7:])
        else:
            params.description = "%s%s%s" % (desc[:swaploc], scan_names, desc[swaploc + 7:])
    return params


# ----------------------------------------------------------------------------------------------
# checkParams (subfunction of defaultReconcileParams) + the part of mrParamsParse it needs
# ----------------------------------------------------------------------------------------------
def _params_parse(param_info) -> list:
    """The subset of mrParamsParse used by checkParams: name, value, type, minmax,
    contingent / contingentOn (incl. the value adjustments made for contingent variables)."""
    from ..core.mlrutil import fix_bad_chars
    entries = _clist(param_info)
    info = []
    for e in entries:
        d = {}
        if not _iscell(e):
            e = [e, "0"]
            d["type"] = "numeric"
        else:
            e = _clist(e)
            if len(e) == 1:
                e = e + ["0"]
                d["type"] = "numeric"
            elif is_empty(e[1]):
                e[1] = ""
                d["type"] = "string"
            else:
                if isinstance(e[1], (bool, np.bool_)) or (isinstance(e[1], np.ndarray) and e[1].dtype == bool):
                    e[1] = np.asarray(e[1], dtype=float) if isinstance(e[1], np.ndarray) else float(e[1])
                if _isnumeric(e[1]):
                    d["type"] = "numeric" if np.size(e[1]) == 1 else "array"
                elif _iscell(e[1]):
                    d["type"] = "popupmenu"
                else:
                    d["type"] = "string"
        d["name"] = fix_bad_chars(str(e[0]))
        d["value"] = e[1]
        skip = False
        for j in range(2, len(e)):
            if skip:
                skip = False
                continue
            opt = e[j]
            if not isinstance(opt, str) or opt == "":
                continue
            eq = opt.find("=")
            sp = opt.find(" ")
            if eq < 0:
                if sp < 0 and j < len(e) - 1:
                    d[opt] = e[j + 1]
                    skip = True
            elif sp < 0 or sp > eq:
                val = opt[eq + 1:]
                num = mr_str2num(val)
                d[opt[:eq]] = num if num is not None else val
        d["type"] = str(d["type"]).lower()
        info.append(d)
    for i, d in enumerate(info):
        if "group" in d:
            d["contingent"] = d["group"]
        if "contingent" in d:
            cont = d["contingent"]
            if is_empty(cont):
                break
            found = False
            for j, dj in enumerate(info):
                if cont == dj["name"]:
                    found = True
                    d["contingentOn"] = j
            if found:
                val = d["value"]
                if d["type"] == "popupmenu":
                    vl = _clist(val)
                    if vl and _iscell(vl[0]):
                        d["value"] = vl[0]
                elif _iscell(val):
                    vl = _clist(val)
                    d["value"] = vl[0] if vl else None
                if _isnumeric(d["value"]) and d["type"] not in ("checkbox", "array"):
                    d["value"] = _num2str(d["value"])
    return info


def _num2str(x) -> str:
    vals = _nums(x)
    out = []
    for v in vals:
        out.append(str(int(v)) if float(v).is_integer() else "%.4g" % v)
    return "  ".join(out)


def _check_params(params):
    """checkParams (defaultReconcileParams.m): validate params against params.paramInfo."""
    if not _isfield(params, "paramInfo"):
        return params
    params = params.copy(deep=False)
    info = _params_parse(params.paramInfo)
    for d in info:
        name = d["name"]
        use_default = False
        if name not in params:
            use_default = True
        else:
            if d["type"] == "numeric":
                if not _isnumeric(params[name]):
                    use_default = True
                if "minmax" in d:
                    mm = _nums(d["minmax"])
                    x = np.asarray(_nums(params[name]))
                    if x.size and np.all(x < mm[0]):
                        mlr.disp("(defaultReconcileParams) %s out of range. Setting to min=%f" % (name, mm[0]))
                        params[name] = mm[0]
                    elif x.size and np.all(x > mm[1]):
                        mlr.disp("(defaultReconcileParams) %s out of range. Setting to max=%f" % (name, mm[1]))
                        params[name] = mm[1]
            elif d["type"] == "checkbox":
                x = params[name]
                if is_empty(x) or not any(v in (0.0, 1.0) for v in _nums(x)[:1]):
                    use_default = True
        if use_default:
            if "contingent" in d and "contingentOn" in d:
                ctrl = info[d["contingentOn"]]
                if ctrl["name"] in params:
                    cv = params[ctrl["name"]]
                else:
                    cv = ctrl["value"]
                    if _iscell(cv):
                        cv = _clist(cv)[0]
                if isinstance(cv, str):
                    cv = mr_str2num(cv)
                if cv is not None and np.size(cv) == 1 and float(np.asarray(cv, dtype=float).ravel()[0]) == 0:
                    params[name] = None
                    continue
            val = d["value"]
            params[name] = _clist(val)[0] if _iscell(val) else val
            if _isnumeric(params[name]):
                mlr.disp("(defaultReconcileParams) Using default value for %s (%s)" % (name, _num2str(params[name])))
            else:
                mlr.disp("(defaultReconcileParams) Using default value for %s (%s)" % (name, params[name]))
    return params


# ----------------------------------------------------------------------------------------------
# defaultReconcileParams
# ----------------------------------------------------------------------------------------------
_MISSING = object()


def default_reconcile_params(group_name, params, data=None):
    """[params data] = defaultReconcileParams(groupName,params,[data]) -> (params, data)

    Matches params.scanList/scanNum to the group's current scans through params.tseriesFile
    (adding tseriesFile the first time), reordering data and params.scanParams accordingly."""
    if is_empty(data):
        data = None
    # get group name
    if is_empty(group_name):
        if _isfield(params, "groupName"):
            group_name = params.groupName
        else:
            group_name = ""
    group_num = None
    if not is_empty(group_name):
        group_num = _group_num(group_name)

    # cell array of params: reconcile each one
    if _iscell(params):
        params_l = _clist(params)
        data_len = _mlength(data)
        n = _num_scans(group_num)
        new_data = [None] * n
        new_params = [None] * n
        for i in range(1, len(params_l) + 1):
            if not is_empty(params_l[i - 1]):
                if data_len >= i:
                    this_params, this_data = default_reconcile_params(group_name, params_l[i - 1], data)
                    if _isfield(this_params, "scanNum"):
                        if not is_empty(this_params.scanNum):
                            for sn in _nums(this_params.scanNum):
                                sn = _int(sn)
                                _cset(new_params, sn, this_params)
                                _cset(new_data, sn, _cget(this_data, sn))
                    elif not is_empty(this_params):
                        _cset(new_params, i, this_params)
                        _cset(new_data, i, _cget(this_data, i))
                else:
                    # MATLAB quirk: the reconciled params are stored in params{i}, which is
                    # then discarded (params = newParams below), so this entry ends up empty
                    params_l[i - 1] = default_reconcile_params(group_name, params_l[i - 1])[0]
        return _crow(new_params), _crow(new_data)

    # params generated by mrParamsDialog: check consistency against paramInfo
    if str(get_pref("checkParamsConsistency")).lower() == "yes":
        params = _check_params(params)

    # description with [x...x]
    params = mlr_fix_description_in_params(params)

    if not isinstance(params, MatStruct):
        return params, data
    params = params.copy(deep=False)

    # get scan numbers
    if "scanList" in params:
        scan_list_name = "scanList"
    elif "scanNum" in params:
        scan_list_name = "scanNum"
    elif "tseriesFile" in params:
        scan_list_name = "scanList"
        params.scanList = _row(range(1, _mlength(params.tseriesFile) + 1))
    else:
        scan_list_name = ""

    scan_fields = []
    if "scanParams" in params:
        scan_fields.append("scanParams")

    if scan_list_name and not is_empty(params[scan_list_name]):
        scan_list = [_int(x) for x in _nums(params[scan_list_name])]
        if "tseriesFile" not in params:
            # first time: generate tseriesFile from the scan numbers
            params.tseriesFile = _crow([_tseries_file(s, group_num) for s in scan_list])
        else:
            n = _num_scans(group_num)
            new_scan_nums = []
            new_tseries_file = []
            new_data = [None] * n
            new_scan_fields = {f: [None] * n for f in scan_fields}
            tseries = _clist(params.tseriesFile)
            for tnum in range(1, len(tseries) + 1):
                this_scan_num = _view_get("scanNum", tseries[tnum - 1], group_num)[0]
                if is_empty(this_scan_num):
                    mlr.disp("(defaultReconcileParams) Ignoring scan with tseriesFilename: %s because it no longer exists"
                             % tseries[tnum - 1])
                elif len(scan_list) < tnum:
                    mlr.disp("(defaultReconcileParms) No associated scanParams/scanNum for analysis on %s"
                             % tseries[tnum - 1])
                else:
                    this_scan_num = _int(_nums(this_scan_num)[0])
                    new_scan_nums.append(this_scan_num)
                    for f in scan_fields:
                        _cset(new_scan_fields[f], this_scan_num, _cget(params[f], scan_list[tnum - 1]))
                    new_tseries_file.append(tseries[tnum - 1])
                    if data is not None:
                        d = _cget(data, scan_list[tnum - 1])
                        if _isfield(d, "filename"):
                            d = d.copy(deep=False)
                            d.filename = tseries[tnum - 1]
                            d.filepath = os.path.join(os.path.dirname(str(d.filepath)), tseries[tnum - 1])
                        _cset(new_data, this_scan_num, d)
            params[scan_list_name] = _row(new_scan_nums) if new_scan_nums else None
            params.tseriesFile = _crow(new_tseries_file, empty=(0, 0))
            if not new_scan_nums:
                mlr.disp("(defaultReconcileParams) All the previous scans that had been analyzed in this analysis no longer exist.")
                data = _cell_empty_like()
            else:
                if data is not None:
                    data = _crow(new_data)
            for f in scan_fields:
                if not new_scan_nums:
                    params[f] = _cell_empty_like()
                else:
                    params[f] = _crow(new_scan_fields[f])

    # MATLAB quirk: scanParams are reconciled but the result is discarded
    if "scanParams" in params and _iscell(params.scanParams) and not is_empty(params.scanParams):
        default_reconcile_params(group_name, params.scanParams)

    return params, data


# ----------------------------------------------------------------------------------------------
# defaultMergeParams
# ----------------------------------------------------------------------------------------------
def _copy_cellish(x):
    """Copy a cell container (elements shared) so assignments don't touch the input."""
    if x is None:
        return None
    if _iscell(x):
        return _clist(x)
    return x


def default_merge_params(group_name, old_params, new_params, old_data=None, new_data=None):
    """[mergedParams mergedData] = defaultMergeParams(groupName,oldParams,newParams,[oldData],[newData])"""
    if is_empty(old_data):
        old_data = None
    if is_empty(new_data):
        new_data = None

    # cell array of parameters
    if _iscell(new_params):
        merged = _clist(new_params)
        merged_data = _copy_cellish(new_data)
        old_l = _clist(old_params)
        for i in range(1, len(old_l) + 1):
            if is_empty(_cget(new_params, i)) and not is_empty(old_l[i - 1]):
                _cset(merged, i, old_l[i - 1])
                if _mlength(old_data) >= i:
                    if merged_data is None or not isinstance(merged_data, list):
                        merged_data = [] if merged_data is None else _clist(merged_data)
                    _cset(merged_data, i, _cget(old_data, i))
        md = _crow(merged_data) if isinstance(merged_data, list) else merged_data
        return _crow(merged), md

    merged = new_params.copy(deep=False) if isinstance(new_params, MatStruct) else new_params
    merged_data = new_data

    if _isfield(old_params, "scanList") and _isfield(new_params, "scanList"):
        scan_list_name = "scanList"
    elif _isfield(old_params, "scanNum") and _isfield(new_params, "scanNum"):
        scan_list_name = "scanNum"
    else:
        scan_list_name = ""

    scan_fields = []
    if _isfield(old_params, "scanParams") and _isfield(new_params, "scanParams"):
        scan_fields.append("scanParams")

    if scan_list_name:
        merged_list = _nums(merged[scan_list_name])
        merged_tseries = _clist(merged.get("tseriesFile"))
        merged_fields = {f: _clist(merged[f]) for f in scan_fields}
        md = None if merged_data is None else _clist(merged_data)
        changed = False
        old_list = _nums(old_params[scan_list_name])
        for i in range(1, len(old_list) + 1):
            this_scan_num = old_list[i - 1]
            if this_scan_num not in merged_list:
                changed = True
                merged_list.append(this_scan_num)
                merged_tseries.append(_cget(old_params.tseriesFile, i))
                for f in scan_fields:
                    # mergedParams.(f)(thisScanNum) = oldParams.(f)(thisScanNum)
                    _cset(merged_fields[f], _int(this_scan_num), _cget(old_params[f], _int(this_scan_num)))
                if new_data is not None:
                    if _mlength(old_data) >= this_scan_num:
                        _cset(md, _int(this_scan_num), _cget(old_data, _int(this_scan_num)))
                    else:
                        _cset(md, _int(this_scan_num), None)
        if changed:
            merged[scan_list_name] = _row(merged_list)
            merged.tseriesFile = _crow(merged_tseries)
            for f in scan_fields:
                merged[f] = _crow(merged_fields[f])
            if md is not None:
                merged_data = _crow(md)
    return merged, merged_data


# ----------------------------------------------------------------------------------------------
# corAnalReconcileParams / corAnalMergeParams
# ----------------------------------------------------------------------------------------------
def _strcmp_any(tseriesfile) -> bool:
    """``if strcmp(params.tseriesfile,'any')`` (a cell gives an array: true only if all match)."""
    if isinstance(tseriesfile, str):
        return tseriesfile == "any"
    if _iscell(tseriesfile):
        lst = _clist(tseriesfile)
        return bool(lst) and all(isinstance(x, str) and x == "any" for x in lst)
    return False


def coranal_reconcile_params(group_name, params=None, data=None):
    """[newparams,newdata] = corAnalReconcileParams(groupName,[params],[data]) -> (params, data)"""
    group_num = _group_num(group_name)
    n = _num_scans(group_num)

    newp = MatStruct()
    newp.groupName = group_name
    newp.recompute = np.zeros((1, n))
    newp.ncycles = np.zeros((1, n))
    detrend = ["Highpass"] * n
    trig = ["Sine"] * n
    spatialnorm = ["Divide by mean"] * n
    tseriesfile = [_tseries_file(s, group_num) for s in range(1, n + 1)]

    if is_empty(data):
        data = [None] * n
    newdata = [None] * n

    if not is_empty(params):
        p_trig = params.trigonometricFunction if "trigonometricFunction" in params else None
        if "trigonometricFunction" not in params:
            # parameter introduced later: default value
            p_trig = _crow(["Sine"] * _mlength(params.spatialnorm))
        recompute = np.asarray(params.recompute, dtype=float).ravel(order="F")
        ncycles = np.asarray(params.ncycles, dtype=float).ravel(order="F")
        any_match = _strcmp_any(params.tseriesfile)
        for scan in range(1, n + 1):
            tsf = _tseries_file(scan, group_num)
            if any_match:
                match = [scan]
            else:
                match = [i + 1 for i, x in enumerate(_clist(params.tseriesfile))
                         if isinstance(x, str) and isinstance(tsf, str) and x == tsf]
            if match:
                if len(match) > 1:
                    # MATLAB errors (vector assigned into a scalar position)
                    raise ValueError("In an assignment A(I) = B, the number of elements in B and I must be the same.")
                m = match[0]
                newp.recompute[0, scan - 1] = recompute[m - 1]
                newp.ncycles[0, scan - 1] = ncycles[m - 1]
                detrend[scan - 1] = _cget(params.detrend, m)
                spatialnorm[scan - 1] = _cget(params.spatialnorm, m)
                trig[scan - 1] = _cget(p_trig, m)
                tseriesfile[scan - 1] = tsf
                if _mlength(data) >= m:
                    newdata[scan - 1] = _cget(data, m)
    newp.detrend = _crow(detrend)
    newp.trigonometricFunction = _crow(trig)
    newp.spatialnorm = _crow(spatialnorm)
    newp.tseriesfile = _crow(tseriesfile)
    return newp, _crow(newdata)


def coranal_merge_params(group_name, old_params, new_params, old_data=None, new_data=None):
    """[mergedParams,mergedData] = corAnalMergeParams(groupName,oldParams,newParams,[oldData],[newData])

    Scans with ``newParams.recompute(scan) == 0`` take their params and data from the old ones."""
    if is_empty(old_data):
        old_data = None
    if is_empty(new_data):
        new_data = None
    merged = new_params.copy(deep=False)
    merged_data = new_data

    group_num = _group_num(group_name)
    n = _num_scans(group_num)

    num_fields = {f: np.array(merged[f], dtype=float).reshape(1, -1) for f in ("recompute", "ncycles")}
    cell_fields = ["detrend", "spatialnorm", "tseriesfile", "trigonometricFunction"]
    cells = {f: _clist(merged[f]) for f in cell_fields if f in merged}
    md = None
    new_recompute = np.asarray(new_params.recompute, dtype=float).ravel(order="F")
    for scan in range(1, n + 1):
        if not new_recompute[scan - 1]:
            for f in ("recompute", "ncycles"):
                num_fields[f] = _num_set(num_fields[f], scan,
                                         np.asarray(old_params[f], dtype=float).ravel(order="F")[scan - 1])
            for f in ("detrend", "spatialnorm", "tseriesfile"):
                _cset(cells[f], scan, _cget(old_params[f], scan))
            # FIX (docs/differences.md): MATLAB does not carry over trigonometricFunction
            if "trigonometricFunction" in cells and "trigonometricFunction" in old_params:
                _cset(cells["trigonometricFunction"], scan, _cget(old_params.trigonometricFunction, scan))
            if _iscell(old_data):
                if md is None:
                    md = _clist(merged_data) if merged_data is not None else []
                _cset(md, scan, _cget(old_data, scan))
    for f in ("recompute", "ncycles"):
        merged[f] = num_fields[f]
    for f, lst in cells.items():
        merged[f] = _crow(lst)
    if md is not None:
        merged_data = _crow(md)
    return merged, merged_data


def _num_set(row, k, value):
    """MATLAB ``x(k) = value`` on a row vector (grows with zeros)."""
    row = np.asarray(row, dtype=float).reshape(1, -1)
    if row.shape[1] < k:
        row = np.hstack([row, np.zeros((1, k - row.shape[1]))])
    row[0, k - 1] = value
    return row


# ----------------------------------------------------------------------------------------------
# registry / feval
# ----------------------------------------------------------------------------------------------
RECONCILE_FUNCTIONS = {
    "defaultReconcileParams": default_reconcile_params,
    "defaultMergeParams": default_merge_params,
    "corAnalReconcileParams": coranal_reconcile_params,
    "corAnalMergeParams": coranal_merge_params,
}


def register_function(name: str, func):
    """Make ``func`` callable as ``feval(name, ...)`` (plugins' reconcile/merge functions)."""
    RECONCILE_FUNCTIONS[name] = func


def has_function(name) -> bool:
    """True when ``feval(name, ...)`` runs a real function rather than the pass-through it uses
    for unknown names (which, for a merge, would keep only the new params and data)."""
    return callable(name) or (isinstance(name, str) and name in RECONCILE_FUNCTIONS)


def feval(name, *args):
    """MATLAB ``feval(name, args...)`` for reconcile/merge functions.

    Returns the function's output tuple. Unknown names: ``mlr.warn`` and the inputs are
    returned unchanged — ``(params, data)`` for a reconcile call ``(groupName, params[, data])``,
    ``(newParams, newData)`` for a merge call ``(groupName, oldP, newP, oldD, newD)``."""
    f = RECONCILE_FUNCTIONS.get(name) if isinstance(name, str) else (name if callable(name) else None)
    if f is not None:
        return f(*args)
    mlr.warn(f"(feval) Unknown reconcile/merge function {name}; params and data left unchanged")
    if len(args) >= 5:
        return args[2], args[4]
    if len(args) == 4:
        return args[2], None
    return (args[1] if len(args) > 1 else None), (args[2] if len(args) > 2 else None)
