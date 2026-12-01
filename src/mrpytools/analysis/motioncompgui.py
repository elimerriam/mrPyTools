"""The parts of ``motionCompGUImrParams`` (mrLoadRet/Analysis/MotionComp/motionCompGUImrParams.m)
that are more than rows of a parameter dialog, Qt-free: the per-scan rows and the crop region
button. This is what Analysis > Motion Compensation > Full Motion Comp / Within Scans / Between
Scans shows -- an mrParamsDialog (the port's :func:`~mrpytools.analysis.motioncomp.motion_comp_dialog`)
whose 'include', 'scanNum', 'tseriesfiles' and 'descriptions' rows are ``group=scanNum`` rows
(one value per scan, the dialog shows those of the scan in 'scanNum') and whose 'crop' row is a
push button, 'Set crop region', that runs ``selectCropRegion`` (plot/cropregion.py).

:class:`MotionCompDialogState` holds MATLAB's cells ``includeScans``, ``tseriesfiles`` and
``descriptions`` and the crop; its rows carry callbacks that a parameter dialog with field
callbacks runs (core/ui.py FieldCallbacks; ``mlr.ui.params_set`` shows the new scan's values in the
dialog the callback belongs to, as mrParamsSet does in MATLAB's group callback), so the generic
dialog needs no per-scan table of its own. (MATLAB's other figure GUI for this analysis,
motionCompGUI.m with motionCompGUI.fig, is not ported: it stops at its first lines, reading
``params.correctIntensityContrast``, a field no params struct has; only sliceTimeCorrect.m calls
it. docs/differences.md.)"""

from __future__ import annotations

import numpy as np

from ..core.mlr import mlr
from ..core.ui import report_error
from ..io.matfile import is_empty
from ..io.tseries import load_tseries
from ..plot.cropregion import select_crop_region

__all__ = ["MotionCompDialogState"]


def _strs(x):
    return [str(s) for s in np.ravel(x, order="F")] if not isinstance(x, str) else [x]


class MotionCompDialogState:
    """What motionCompGUImrParams keeps outside the dialog: ``include`` (a 0 / 1 per scan),
    ``tseriesfiles`` and ``descriptions`` (a text per scan: the targets' of ``params``, 'Motion
    compensation of <group> scan <n>' for the others, as MATLAB writes them) and ``crop`` (None or a
    2 x 3 array). ``scan_list``: the scans to include instead of ``params.targetScans`` (the
    defaultParams branch's ``mrParams.include(scanList) = 1``)."""

    def __init__(self, group_name, group_num, n_scans, params, *, scan_list=None):
        self.group_name, self.group_num, self.n_scans = group_name, group_num, int(n_scans)
        n = self.n_scans
        targets = [int(s) for s in np.ravel(params.targetScans)]
        self.include = np.zeros(n)
        self.include[[s - 1 for s in targets]] = 1
        if scan_list is not None:
            scans = [int(s) for s in np.ravel(scan_list)]
            if scans and (min(scans) < 1 or max(scans) > n):
                raise ValueError("(motionCompGUImrParams) scanList include scans that do not exist")
            self.include[:] = 0
            self.include[[s - 1 for s in scans]] = 1
        from ..core.view import view_get
        self.tseriesfiles = [view_get(None, "tseriesFile", s, group_num) for s in range(1, n + 1)]
        given = _strs(params.descriptions) if not is_empty(params.descriptions) else []
        self.descriptions = []
        for scan in range(1, n + 1):
            m = targets.index(scan) if scan in targets else None
            self.descriptions.append(given[m] if m is not None and m < len(given)
                                     else f"Motion compensation of {group_name} scan {scan}")
        crop = params.get("crop")
        self.crop = None if is_empty(crop) else np.array(crop, dtype=float).reshape(2, 3)
        self.scan = 1                           # the scan the rows show (scanNum)
        self.selector = None

    # -- the rows (paramsInfo{13}..{16}) --------------------------------------------------------
    def scan_rows(self):
        """The four ``group=scanNum`` rows in MATLAB's order: include, scanNum, tseriesfiles,
        descriptions -- with the callbacks that keep the per-scan values."""
        n = self.n_scans
        return [["include", bool(self.include[0]), "type=checkbox", "group=scanNum", "callback",
                 self.include_changed, "Check this to include a particular scan, uncheck to skip"],
                ["scanNum", 1.0, "incdec=[-1 1]", f"minmax=[1 {n}]", "round=1", "callback",
                 self.scan_num_changed,
                 "Scan selector. Use this to choose which scans to include"],
                ["tseriesfiles", self.tseriesfiles[0], "group=scanNum", "type=string", "editable=0",
                 "Filename of scan"],
                ["descriptions", self.descriptions[0], "group=scanNum", "type=string", "editable=0",
                 "Scan description"]]

    def _scan_of(self, values):
        try:
            k = int(round(float(np.ravel(values["scanNum"])[0])))
        except (KeyError, TypeError, ValueError):
            return self.scan
        return min(max(k, 1), self.n_scans)

    def scan_num_changed(self, values):
        """The scan selector moved: the scan's include, file name and description are shown (mrParamsDialog
        shows the scan's value of every ``group=scanNum`` row)."""
        self.scan = self._scan_of(values)
        k = self.scan - 1
        mlr.ui.params_set({"include": int(self.include[k]), "tseriesfiles": self.tseriesfiles[k],
                           "descriptions": self.descriptions[k]})

    def include_changed(self, values):
        """The include box of the scan shown was ticked or cleared."""
        self.scan = self._scan_of(values)
        self.include[self.scan - 1] = 1.0 if values.get("include") else 0.0

    def finish(self, values):
        """The dialog's values at OK: the shown scan's include box is the one the user left."""
        self.scan = self._scan_of(values)
        if "include" in values:
            self.include[self.scan - 1] = 1.0 if values["include"] else 0.0

    @property
    def target_scans(self):
        """``find(include)``: the scans to compensate, 1-based."""
        return [s + 1 for s in range(self.n_scans) if self.include[s]]

    # -- the crop button (thisSelectCropRegion) --------------------------------------------------
    def first_frame(self, base_scan):
        """``loadTSeries(view, params.baseScan, 'all', 1)``: the first frame of the base scan as a 3-D
        volume. MATLAB's new view is on the session's first group whatever group is compensated; the
        scan is read from this group (docs/differences.md)."""
        vol = np.asarray(load_tseries(None, int(base_scan), "all", 1, group=self.group_num))
        return vol[..., 0] if vol.ndim == 4 else vol

    def set_crop_region(self, values):
        """The 'Set crop region' button (``crop = selectCropRegion(volume)``): the picker opens on the
        base scan's first frame and the region it ends with becomes the crop. The dialog stays usable
        meanwhile; OK ends the picker (:meth:`close`), keeping the crop it had."""
        self.close()
        try:
            base = int(round(float(np.ravel(values.get("baseScan", 1))[0])))
            volume = self.first_frame(base)
            self.selector = select_crop_region(volume, on_done=self._crop_chosen)
        except Exception as e:  # noqa: BLE001  (a failed load must not escape the dialog's button)
            report_error(e, "(callback of crop)")
        return self.crop

    def _crop_chosen(self, crop):
        if crop is not None:
            self.crop = np.array(crop, dtype=float).reshape(2, 3)

    def close(self):
        """End a crop picker still open."""
        sel, self.selector = self.selector, None
        if sel is not None:
            sel.close()
