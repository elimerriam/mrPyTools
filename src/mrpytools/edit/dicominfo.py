"""Edit > Scan > Dicom Info (mrLoadRet/File/dicomInfo.m; mrLoadRetGUI.m:1232
dicomInfoMenuItem_Callback, Ctrl-D): the dicom header of a scan in a read-only parameter dialog.

The header is viewGet 'dicom' (core/viewget_session.py): the scan's dicomInfo auxParam -- the
struct MATLAB's dicominfo returned, which the import stored -- or its original scans', else the
header dump beside the time series read by readdicomheader (io/dicomheader.py). (MATLAB quirk
kept: for a scan made from others -- an average, a concatenation, a motion compensation -- the
original scans' auxParams answer first, empty or not, so their header dumps are never read and
Dicom Info shows nothing when they have no dicomInfo.) Two layouts, as MATLAB's:

* a header dump (it has an ``ACQ`` group: NYU's): a ``dicomFileNum`` field (1 to the number of
  headers, arrows) and, for the header it selects, the original file (``<group>: <file>`` of the
  scan's originalGroupName / originalFileName, or 'unknown') and every field of the first
  header's ACQ group -- each row's value a cell with an entry per header, ``contingent`` on
  dicomFileNum (the dialog shows the entry of the header chosen: core/paramsinfo.py
  ContingentValue);
* a dicomInfo struct (Stanford's): the fields RepetitionTime, EchoTime, FlipAngle, ... that the
  first header has, one row each.

:func:`dicom_info_params` builds MATLAB's paramsInfo exactly (validation/filemenu_check.m records
MATLAB's); :func:`dicom_info` shows it -- with the values as text in the form MATLAB's dialog
shows them -- and :func:`dicom_info_command` is the menu item. What differs from MATLAB
(docs/differences.md, "File and Edit menu items"):

* MATLAB's dialog shows a header dump's numbers with '%g' -- six significant digits: its
  buttonHandler puts the number itself into the text field, which writes it so (a device serial
  number 1234567 reads 1.23457e+06) --; here they are num2str's text, the text mrParamsParse
  gives the first value (1234567). ``matlab=True`` shows MATLAB's '%g'.
* a header that lacks a field of the first header's ACQ group shows '' there (MATLAB fails on the
  missing field and shows nothing);
* MATLAB's dicomInfo makes a new view (newView) at every call and leaves it in MLR.views; the
  menu item uses the window's view, a script an open view (a new one only when there is none).
"""

from __future__ import annotations

import numpy as np

from ..core.mlr import mlr
from ..core.view import view_get
from ..io.matfile import MatStruct, as_list, is_empty
from ..mlab import cell_row, num2str, sprintf_i

__all__ = ["dicom_info_params", "dicom_info_display", "dicom_info", "dicom_info_command",
           "STANFORD_FIELDS", "TITLE"]

#: the dialog's title (dicomInfo.m:75)
TITLE = "Dicom parameters"

#: the fields dicomInfo.m:66 shows of a dicomInfo struct, in its order
STANFORD_FIELDS = ("RepetitionTime", "EchoTime", "FlipAngle", "ReceiveCoilName",
                   "MRAcquisitionType", "SliceThickness", "Width", "Height",
                   "SpacingBetweenSlices", "PercentSampling", "PercentPhaseFieldOfView", "SAR",
                   "BitDepth", "AcquisitionDate", "AcquisitionTime", "ScanningSequence",
                   "SequenceVariant", "NumberOfAverages", "EchoNumber")


def _names(x) -> list:
    """A viewGet cell of names (originalFileName / originalGroupName) as a list; [] for []."""
    if is_empty(x):
        return []
    if isinstance(x, str):
        return [x]
    return [str(n) for n in as_list(x)]


def _no_info_text(v, scan_num, group_num) -> str:
    """dicomInfo.m's 'No dicom info for scan: %i in group: %s' (a scan given as a one-element
    array too)."""
    scan = np.ravel(np.asarray(scan_num, dtype=float))
    return ("(dicomInfo) No dicom info for scan: %s in group: %s"
            % ("".join(sprintf_i(x) for x in scan), view_get(v, "groupName", group_num)))


def dicom_info_params(v, scan_num, group_num):
    """The paramsInfo dicomInfo.m builds for scan ``scan_num`` of group ``group_num`` (1-based),
    entries as lists and each per-header value list a cell (object array) -- or None when the
    scan has no dicom information (MATLAB's message, through ``mlr.disp``). An empty list when
    the header is a struct holding none of :data:`STANFORD_FIELDS` (MATLAB then shows no
    dialog)."""
    dicom = view_get(v, "dicom", scan_num, group_num)
    original_file = _names(view_get(v, "originalFileName", scan_num, group_num))
    original_group = _names(view_get(v, "originalGroupName", scan_num, group_num))
    if is_empty(dicom):
        mlr.disp(_no_info_text(v, scan_num, group_num))
        return None
    n = len(dicom)
    info = [["dicomFileNum", 1, "round=1", "incdec=[-1 1]", "minmax=[1 %i]" % n]]
    first = dicom[0]
    if isinstance(first, MatStruct) and "ACQ" in first:
        # the dicom header from nyu: a row per field of the first header's ACQ group, a value per
        # header, the header shown chosen by dicomFileNum
        originals = []
        for i in range(n):
            if len(original_file) > i:
                group = original_group[i] if i < len(original_group) else ""
                originals.append(f"{group}: {original_file[i]}")
            else:
                originals.append("unknown")
        info.append(["original", cell_row(originals), "editable=0",
                     "contingent=dicomFileNum", "type=string"])
        fields = list(first.ACQ.keys()) if isinstance(first.ACQ, MatStruct) else []
        for field in fields:
            values = []
            for d in dicom:
                acq = d.ACQ if isinstance(d, MatStruct) and "ACQ" in d else None
                values.append(acq[field] if isinstance(acq, MatStruct) and field in acq else "")
            info.append([field, cell_row(values), "editable=0", "contingent=dicomFileNum",
                         "type=string"])
    else:
        # the dicom header from stanford (dicominfo's struct): the first header only
        info = []
        if isinstance(first, MatStruct):
            for field in STANFORD_FIELDS:
                if field in first:
                    info.append([field, first[field], "editable=0"])
    return info


def _uicontrol_text(x) -> str:
    """What MATLAB's text field shows for a value set as its String (buttonHandler's
    ``set(h,'String',value)``): text as it is, a number with '%g' (core/panels.py)."""
    from ..core.panels import uicontrol_number_text
    if isinstance(x, str):
        return x
    if isinstance(x, (bool, np.bool_, int, float, np.integer, np.floating)) or \
            (isinstance(x, np.ndarray) and x.dtype.kind in "biuf" and x.size):
        return uicontrol_number_text(x)
    return "" if x is None else str(x)


def _num2str_text(x) -> str:
    if isinstance(x, str):
        return x
    if isinstance(x, (bool, np.bool_, int, float, np.integer, np.floating)) or \
            (isinstance(x, np.ndarray) and x.dtype.kind in "biuf" and x.size):
        return num2str(x)
    return "" if x is None else str(x)


def _scalar_number(x):
    """A numeric scalar as a float, else None."""
    if isinstance(x, (bool, np.bool_, int, float, np.integer, np.floating)):
        return float(x)
    if isinstance(x, np.ndarray) and x.dtype.kind in "biuf" and x.size == 1:
        return float(x.ravel()[0])
    return None


def dicom_info_display(info, *, matlab: bool = False):
    """``info`` (:func:`dicom_info_params`) with every value as the text MATLAB's dialog shows:
    a header dump's per-header values as num2str writes them (``matlab=True``: '%g', as MATLAB's
    text field writes the number its buttonHandler puts there), a dicomInfo struct's numbers as
    thisNum2str writes them ('%.6f' unless whole, as mrParamsDialog shows a number). The rows
    keep their options; dicomFileNum stays a number (its field has arrows)."""
    from ..core.paramsinfo import this_num2str
    text = _uicontrol_text if matlab else _num2str_text
    out = []
    for row in info:
        name, value, *options = row
        if isinstance(value, np.ndarray) and value.dtype == object:
            value = cell_row([text(x) for x in value.ravel(order="F")])
        elif name != "dicomFileNum" and _scalar_number(value) is not None:
            value = this_num2str(_scalar_number(value))
        out.append([name, value, *options])
    return out


def dicom_info(scan_num, group_num, view=None, *, matlab: bool = False):
    """``dicomInfo(scanNum, groupNum)``: show the dicom header of the scan in a read-only dialog
    titled 'Dicom parameters' (mlr.ui.params_dialog, modal; what it answers is not used, as
    MATLAB's). Returns MATLAB's paramsInfo (:func:`dicom_info_params`) -- None when there is no
    dicom information (MATLAB's message), [] when a dicomInfo struct holds none of the fields
    shown (no dialog, as MATLAB's mrParamsDialog with an empty list). ``view``: the view to read
    with -- viewGet 'dicom' of a given scan and group does not depend on it; without one, an open
    view, else a new one (MATLAB makes a new view at every call and leaves it). ``matlab=True``
    shows a header dump's numbers as MATLAB's dialog does ('%g')."""
    from ..core.view import new_view
    v = view
    if v is None:
        live = mlr.live_views()
        v = live[0] if live else new_view()
    info = dicom_info_params(v, scan_num, group_num)
    if info:
        mlr.ui.params_dialog(TITLE, dicom_info_display(info, matlab=matlab), None, modal=True)
    return info


def dicom_info_command(v):
    """Edit > Scan > Dicom Info (dicomInfoMenuItem_Callback): :func:`dicom_info` of the view's
    current scan and group. Returns MATLAB's 'No dicom info ...' message for the status bar when
    the scan has none (MATLAB prints it in the command window), else None."""
    s = view_get(v, "curScan")
    g = view_get(v, "curGroup")
    if is_empty(s) or is_empty(g):                  # (an empty group: no scan to ask about)
        return "(dicomInfo) No dicom info for scan:  in group: %s" % (
            "" if is_empty(g) else view_get(v, "groupName", g))
    info = dicom_info(s, g, view=v)
    return _no_info_text(v, s, g) if info is None else None
