"""pRFv2's ``merge/pRFMergeParams.m``: how saveAnalysis' Merge joins a pRF analysis with the one
already in its file (edit/filesave.py save_analysis; the analysis and its overlays name it as
their mergeFunction).

* For the overlays (params and data are cells, one per scan): a scan the new analysis did not
  compute takes the old one's params and data; for a scan both computed, the old values fill the
  new overlay's NaN voxels (a continued analysis computed other voxels: pRFGUI's
  continueAnalysis).
* For the analysis (params a struct, data its ``d`` cell): a scan only the old analysis had is
  added to the merged scan list (with its tseriesFile and scanParams) with its ``d``; for a scan
  both had, the merged ``d`` holds the new voxels' linearCoords, params and r followed by those of
  the old voxels the new run did not compute (in their sorted linear order, MATLAB's setdiff).

A scan only in the old file whose ``d`` is missing (MATLAB errors indexing it) keeps the new
analysis' ``d``; an old analysis without ``d`` for a scan both computed keeps the new one's.
"""

from __future__ import annotations

import numpy as np

from ...io.matfile import MatStruct, is_empty
from ...mlab import as_cell_items, cell_row

__all__ = ["pRFMergeParams", "prf_merge_params"]


def _iscell(x) -> bool:
    return isinstance(x, (list, tuple)) or (isinstance(x, np.ndarray) and x.dtype == object)


def _items(x) -> list:
    if x is None or (not _iscell(x) and is_empty(x)):
        return []
    return list(as_cell_items(x))


def _empty(x) -> bool:
    return x is None or is_empty(x)


def _isnumeric(x) -> bool:
    return isinstance(x, (np.ndarray, float, int, np.floating, np.integer)) and \
        not (isinstance(x, np.ndarray) and x.dtype == object)


def _set(lst, i, value):
    """MATLAB's ``c{i} = value`` on a list (1-based, grows with [])."""
    while len(lst) < i:
        lst.append(None)
    lst[i - 1] = value


def _vec(x) -> np.ndarray:
    if _empty(x):
        return np.zeros(0)
    return np.ravel(np.asarray(x, dtype=float), order="F")


def pRFMergeParams(groupName, oldParams, newParams, oldData=None, newData=None):
    """``[mergedParams mergedData] = pRFMergeParams(groupName,oldParams,newParams,oldData,
    newData)`` -> ``(mergedParams, mergedData)`` (module docstring)."""
    if _iscell(newParams):
        merged_p = _items(newParams)
        merged_d = _items(newData)
        old_p = _items(oldParams)
        old_d = _items(oldData)
        new_d = _items(newData)
        for i in range(1, len(old_p) + 1):
            new_i = merged_p[i - 1] if i <= len(merged_p) else None
            if _empty(new_i) and not _empty(old_p[i - 1]):
                _set(merged_p, i, old_p[i - 1])
                if len(old_d) >= i:
                    _set(merged_d, i, old_d[i - 1])
        for k in range(1, len(merged_d) + 1):
            if (len(new_d) >= k and len(old_d) >= k and not _empty(new_d[k - 1])
                    and not _empty(old_d[k - 1]) and _isnumeric(new_d[k - 1])
                    and _isnumeric(old_d[k - 1])):
                old = np.asarray(old_d[k - 1], dtype=float)
                new = np.asarray(new_d[k - 1], dtype=float)
                cur = np.array(merged_d[k - 1], dtype=float, copy=True)
                if old.shape == cur.shape:
                    take = ~np.isnan(old) & np.isnan(cur)
                    cur[take] = old[take]
                if new.shape == cur.shape:
                    take = ~np.isnan(new) & np.isnan(cur)
                    cur[take] = new[take]
                merged_d[k - 1] = cur
        return cell_row(merged_p), cell_row(merged_d)

    merged_p = newParams.copy(deep=False) if isinstance(newParams, MatStruct) else newParams
    merged_d = _items(newData) if newData is not None else None
    if isinstance(oldParams, MatStruct) and isinstance(newParams, MatStruct):
        if "scanList" in oldParams and "scanList" in newParams:
            name = "scanList"
        elif "scanNum" in oldParams and "scanNum" in newParams:
            name = "scanNum"
        else:
            name = ""
    else:
        name = ""
    scan_fields = ["scanParams"] if (name and "scanParams" in oldParams
                                     and "scanParams" in newParams) else []
    if name:
        old_d = _items(oldData)
        new_d = _items(newData)
        scans = list(_vec(merged_p[name]))
        tseries = _items(merged_p.get("tseriesFile"))
        old_ts = _items(oldParams.get("tseriesFile"))
        for f in scan_fields:
            merged_p[f] = _items(merged_p[f])
        for i, this_scan in enumerate(_vec(oldParams[name])):
            s = int(this_scan)
            if this_scan not in scans:
                scans.append(this_scan)
                tseries.append(old_ts[i] if i < len(old_ts) else None)
                for f in scan_fields:
                    old_f = _items(oldParams[f])
                    _set(merged_p[f], s, old_f[s - 1] if len(old_f) >= s else None)
                if merged_d:                     # (MATLAB: if ~isempty(newData))
                    _set(merged_d, s, old_d[s - 1] if len(old_d) >= s else None)
            else:
                od = old_d[s - 1] if len(old_d) >= s else None
                nd = new_d[s - 1] if len(new_d) >= s else None
                if not isinstance(od, MatStruct) or not isinstance(nd, MatStruct):
                    continue
                old_lin = _vec(od.linearCoords)
                new_lin = _vec(nd.linearCoords)
                # [dump missingPoints] = setdiff(old, new): sorted values, first occurrences
                values, first = np.unique(old_lin, return_index=True)
                keep = ~np.isin(values, new_lin)
                missing = first[keep]
                md = nd.copy(deep=False)
                md.linearCoords = np.concatenate([new_lin, old_lin[missing]]).reshape(1, -1)
                op = np.asarray(od.params, dtype=float)
                npr = np.asarray(nd.params, dtype=float)
                md.params = np.hstack([npr.reshape(npr.shape[0], -1),
                                       op.reshape(op.shape[0], -1)[:, missing]])
                orr = np.asarray(od.r, dtype=float)
                nr = np.asarray(nd.r, dtype=float)
                orr = orr.reshape(old_lin.size, -1) if orr.size else orr.reshape(0, nr.shape[1])
                md.r = np.vstack([nr.reshape(new_lin.size, -1), orr[missing, :]])
                _set(merged_d, s, md)
        merged_p[name] = np.asarray(scans, dtype=float).reshape(1, -1)
        merged_p.tseriesFile = cell_row(tseries)
        for f in scan_fields:
            merged_p[f] = cell_row(merged_p[f])
    return merged_p, (cell_row(merged_d) if merged_d is not None else newData)


#: snake_case name of :func:`pRFMergeParams`
prf_merge_params = pRFMergeParams
