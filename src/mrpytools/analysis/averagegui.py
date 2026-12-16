"""The state and callbacks of ``averageTSeriesGUI`` (mrLoadRet/Analysis/AverageTSeries/
averageTSeriesGUI.m), Qt-free: what Analysis > Average Time Series shows. A figure of
uicontrols in MATLAB (the GUIDE layout of averageTSeriesGUI.fig); here the same controls are the
properties and methods of :class:`AverageGuiModel`, and gui/mcdialogs.py's AverageTSeriesDialog
only draws them and passes the user's edits on.

The figure's controls, top to bottom: 'ave group' popup ('New' first, then the session's groups and
'Averages'), 'interpolation method' popup, 'base scan' popup, 'Scan' number with '<' and '>' and
'Copy', the scan's description, 'include in average', 'shift', 'reverse', OK and Cancel. The
include / shift / reverse settings are per scan -- the controls show those of the scan in the
Scan box. MATLAB's handles are the model's fields (``include``, ``shift``, ``reverse``,
``tseriesfiles``, ``description``); the callbacks are methods of the same names
(:meth:`forward`, :meth:`backward`, :meth:`scan_text_edited`, :meth:`copy`,
:meth:`include_toggled`, :meth:`shift_text_edited`, :meth:`reverse_toggled`,
:meth:`select_ave_group`), :meth:`params` is the OutputFcn and :meth:`cancel` the Cancel button.

Differences from MATLAB (docs/differences.md): a typed shift that is not a number puts the old shift
back (MATLAB stores NaN, which fails later in circshift), and a typeset minus sign (U+2212, as in a
pasted "−4") reads as '-'; 'New' in the group popup with Cancel or an empty name keeps the group
selected before (MATLAB leaves 'New' selected, and a group named 'New' would be made, or one named
'' fail); the interpolation popup lists the methods that warp (all four of MATLAB's once 'cubic' and
'spline' are ported)."""

from __future__ import annotations

import math

import numpy as np

from ..core.view import view_get
from ..io.matfile import MatStruct, is_empty
from ..mlab import as_row, cell_row, mround, num2str, str2double

__all__ = ["AverageGuiModel", "NEW_GROUP"]

#: the first entry of the 'ave group' popup: asks for the name of a new group
NEW_GROUP = "New"


#: the minus sign of typeset text (U+2212): what a value copied from a web page, a PDF or a
#: tutorial's prose holds where a typed one has '-'
TYPESET_MINUS = "\u2212"


def _typed_number(text) -> float:
    """averageTSeriesGUI's ``str2double(get(h,'String'))`` of a box's text: mlab.str2double --
    MATLAB's rules: '1,000' is 1000, '0x10' 16, '1_0' and '1d3' NaN (Python's float() reads
    '1_0' as 10 and refuses the other two; the port used it until 2026-12-16) --, NaN if the text
    holds no number. Port leniency (docs/differences.md): a typeset minus sign
    (:data:`TYPESET_MINUS`) reads as '-' -- MATLAB's str2double gives NaN for "−4", and a pasted
    shift then did not count (the port put the old shift back: an average made without its
    shift). A complex number ('2i') is NaN here, as before: the Scan and shift boxes take a real
    number (MATLAB fails further on, at setScan's description or circshift)."""
    value = str2double(str(text).replace(TYPESET_MINUS, "-"))
    return float("nan") if isinstance(value, complex) else float(value)


class AverageGuiModel:
    """``averageTSeriesGUI('groupName', groupName, 'params', params)``'s handles: build it (the
    OpeningFcn), let a view call its callbacks, then read :meth:`params` (the OutputFcn: None after
    Cancel). ``interp_methods``: the entries of the interpolation popup (default: the methods
    that warp, :func:`mrpytools.analysis.average.warp_methods`)."""

    def __init__(self, group_name, params=None, *, interp_methods=None):
        from .average import average_reconcile_params, warp_methods
        if group_name is None and params is not None and "groupName" in params:
            group_name = params.groupName
        if group_name is None:
            raise ValueError("Must initialize with either params or groupName.")
        names = list(view_get(None, "groupNames") or [])
        if "Averages" not in names:
            names.append("Averages")
        group_num = view_get(None, "groupNum", group_name)
        if is_empty(group_num) or group_num == 0:
            raise ValueError(f"group {group_name} not found.")
        n = int(view_get(None, "nscans", group_num))
        params = (average_reconcile_params(group_name) if params is None
                  else average_reconcile_params(group_name, params))
        self.group_name = params.groupName
        self.group_num = group_num
        self.n_scans = n
        self.description = params.description
        self.file_name = None
        self.tseriesfiles = [view_get(None, "tseriesFile", s, group_num) for s in range(1, n + 1)]
        scan_list = [int(s) for s in np.ravel(params.scanList)]
        self.include = np.zeros(n)
        self.include[[s - 1 for s in scan_list]] = 1
        self.shift = np.zeros(n)
        self.shift[[s - 1 for s in scan_list]] = np.ravel(params.shiftList)
        self.reverse = np.zeros(n)
        self.reverse[[s - 1 for s in scan_list]] = np.ravel(params.reverseList)
        # interpolation popup
        self.interp_methods = list(interp_methods if interp_methods is not None else warp_methods())
        if params.interpMethod not in self.interp_methods:
            self.interp_methods.append(params.interpMethod)
        self.interp_method = params.interpMethod
        # base scan popup: '1' ... 'n'
        self.base_scans = [str(s) for s in range(1, n + 1)]
        self.base_scan = int(np.ravel(params.baseScan)[0])
        # ave group popup: 'New', then the groups (and the params' group if it is none of them)
        self.ave_groups = [NEW_GROUP] + names
        if params.aveGroupName not in self.ave_groups:
            self.ave_groups.append(params.aveGroupName)
        self.ave_group_index = self.ave_groups.index(params.aveGroupName)
        self.cancelled = False
        self.scan = 1
        self.set_scan(1)

    # -- what the controls show for the current scan (setScan) ---------------------------------
    @property
    def scan_text(self):
        return num2str(self.scan)

    @property
    def description_text(self):
        """The 'description' text: the scan's own description."""
        return view_get(None, "description", self.scan, self.group_num)

    @property
    def include_checked(self):
        return bool(self.include[self.scan - 1])

    @property
    def shift_text(self):
        return num2str(self.shift[self.scan - 1])

    @property
    def reverse_checked(self):
        return bool(self.reverse[self.scan - 1])

    @property
    def ave_group_name(self):
        return self.ave_groups[self.ave_group_index]

    def set_scan(self, cur_scan):
        """``setScan(handles, curScan)``: the scan, rounded and kept between 1 and nScans (a
        number that is none -- text typed in the Scan box -- gives scan 1, as MATLAB's
        ``min(max(1, NaN), nScans)``)."""
        cur = float(mround(float(cur_scan)))
        cur = 1.0 if math.isnan(cur) else max(1.0, cur)
        self.scan = int(min(cur, self.n_scans))
        return self.scan

    # -- callbacks -------------------------------------------------------------------------------
    def forward(self):
        """The '>' button."""
        return self.set_scan(_typed_number(self.scan_text) + 1)

    def backward(self):
        """The '<' button."""
        return self.set_scan(_typed_number(self.scan_text) - 1)

    def scan_text_edited(self, text):
        """scanText_Callback: the scan typed in the Scan box."""
        return self.set_scan(_typed_number(text))

    def copy(self):
        """The 'Copy' button: the current scan's include, shift and reverse for every scan."""
        i = self.scan - 1
        self.include[:] = self.include[i]
        self.shift[:] = self.shift[i]
        self.reverse[:] = self.reverse[i]

    def include_toggled(self, value):
        """includeCheckbox_Callback."""
        self.include[self.scan - 1] = 1.0 if value else 0.0

    def reverse_toggled(self, value):
        """reverseCheckbox_Callback."""
        self.reverse[self.scan - 1] = 1.0 if value else 0.0

    def shift_text_edited(self, text):
        """shiftText_Callback: ``round(str2double(text))`` is the scan's shift. Text that is no number
        puts the old shift back. Returns the text the box shows."""
        value = float(mround(_typed_number(text)))
        if not (math.isnan(value) or math.isinf(value)):
            self.shift[self.scan - 1] = value
        return self.shift_text

    def select_base_scan(self, scan):
        """baseScanPopup_Callback: the popup's value is the scan number."""
        self.base_scan = int(scan)

    def select_interp_method(self, name):
        """interpMethodPopup_Callback."""
        if name in self.interp_methods:
            self.interp_method = name

    def select_ave_group(self, index, ask_name=None):
        """aveGroupPopup_Callback for the entry ``index`` (0-based; 0 is 'New'): 'New' asks
        ``ask_name()`` (inputdlg 'Enter name for new group: ', None for Cancel) and, for a name, adds it
        to the list and selects it. Returns the selected index."""
        if index != 0:
            self.ave_group_index = int(index)
            return self.ave_group_index
        name = ask_name() if ask_name is not None else None
        if name is not None and str(name).strip() != "":
            name = str(name)
            if name in self.ave_groups[1:]:                  # (a name that exists is selected)
                self.ave_group_index = self.ave_groups.index(name, 1)
            else:
                self.ave_groups.append(name)
                self.ave_group_index = len(self.ave_groups) - 1
        return self.ave_group_index

    def cancel(self):
        """The Cancel button (or the window's close button)."""
        self.cancelled = True

    # -- the result ------------------------------------------------------------------------------
    def params(self):
        """``averageTSeriesGUI_OutputFcn``: None if cancelled, else the params of the controls,
        reconciled with the group (averageTSeriesReconcileParams)."""
        if self.cancelled:
            return None
        from .average import average_reconcile_params
        scan_list = [i + 1 for i in range(self.n_scans) if self.include[i]]
        p = MatStruct()
        p.scanList = as_row(scan_list)
        p.tseriesfiles = cell_row([self.tseriesfiles[s - 1] for s in scan_list])
        p.shiftList = as_row([self.shift[s - 1] for s in scan_list])
        p.reverseList = as_row([self.reverse[s - 1] for s in scan_list])
        p.baseScan = float(self.base_scan)
        p.groupName = self.group_name
        p.aveGroupName = self.ave_group_name
        p.interpMethod = self.interp_method
        p.description = self.description
        p.fileName = self.file_name
        return average_reconcile_params(self.group_name, p)
