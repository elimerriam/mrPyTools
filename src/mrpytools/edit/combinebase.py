"""Combine/Transform Overlays in a flat map's base space: combineTransformOverlays' ``baseSpace``,
``baseSpaceInterp`` and ``exportToNewGroup`` (GLM_v2/combineTransformOverlays.m, lines 94-109,
118-153, 357-481, 495-525), for the part of it that is not the combination itself.

* :func:`prepare` -- the flat base (the only one MATLAB's code works for) and what it needs.
* :meth:`BaseSpace.to_base_space` -- every overlay of a scan resampled to the flat's pixels at
  every cortical depth (render/basespace.py get_base_space_overlay: getBaseSpaceOverlay).
* :meth:`BaseSpace.masks` -- ``maskOverlay`` with the boxInfo of the flat (``clip`` /
  ``alphaClip``): the overlays resampled again at the flat's coordinates (render/overlay.py
  mask_overlay: getOverlayBox, with corAnal's complex interpolation) and compared with their
  clip ranges.
* :meth:`BaseSpace.project_back` -- the result put back into the scan: each scan voxel takes the
  mean of the flat pixels (all cortical depths) whose coordinates round to it (NaN where there is
  none, or where one of them is NaN: MATLAB sums them).
* :func:`export_to_new_group` -- the result left in the flat's space: a group '<base>Volume' with
  one scan (the flat's image repeated at every depth), a volume base of that name, a dummy
  analysis and the overlays; written the way analysis/concat.py writes a new group -- everything
  that can fail is checked first, and a failure half-way takes out what was made (the group, its
  folders where this command made them, the scan and base files, the base and analysis in the
  view) and says so.

What is fixed here against MATLAB's code, each with the switch ``matlab=True`` (docs/differences.md,
'Combine/Transform Overlays: base space'): the transform of the *current* scan used for every
scan (and the last scan's dimensions for the put-back); the put-back's test for pixels outside
the patch (made on the transformed coordinates, where the origin of the base's frame is not
zero); the exported base's file name (saveAnat is given the scan's file name with its extension).
Crashes fixed without a switch: in R2025b every run with baseSpace (without exportToNewGroup)
fails at the put-back -- its sub2ind refuses the NaN subscripts of the flat's pixels outside the
scan ('Out of range subscript.', combineTransformOverlays.m:443; combinebase_check, 2026-12-01)
--, where :meth:`BaseSpace.project_back` leaves those pixels out as MATLAB's code does when
sub2ind lets NaN through; and a scan without data, on which getNewSpaceOverlay fails, stays empty.
"""

from __future__ import annotations

import logging
import os

import numpy as np

from ..core.mlr import check_session_file, mlr, save_session
from ..core.prefs import get_pref
from ..analysis.reconcile import register_function
from ..core.view import view_get, view_set
from ..io import nifti
from ..io.matfile import MatStruct, as_list, is_empty
from ..mlab import mround
from ..render.base import get_base_slice
from ..render.basespace import get_base_space_overlay, interp_method_or_default
from ..render.overlay import mask_overlay

__all__ = ["BaseSpace", "prepare", "export_group_name", "export_plan", "export_to_new_group",
           "ExportCancelled", "SAME_AS_DISPLAY"]

log = logging.getLogger("mrpytools")

SAME_AS_DISPLAY = "Same as display"
EXPORT_SUFFIX = "Volume"


class ExportCancelled(Exception):
    """exportToNewGroup stopped by the user's answer to a question, before anything was
    written."""


# ==============================================================================================
# the flat base
# ==============================================================================================
def _base_type(v):
    if is_empty(view_get(v, "currentBase")):
        return None
    bt = view_get(v, "baseType")
    return None if is_empty(bt) else int(bt)


def prepare(v, params, matlab=False):
    """The flat map the overlays are resampled to (the view's current base), for ``params``
    (baseSpaceInterp). Raises NotImplementedError for any other base: MATLAB disables the option
    for them in its dialog and its code does not work for them (a volume cannot be put back --
    'keyboard %not implemented' --, a surface is refused by getBaseSpaceOverlay)."""
    bt = _base_type(v)
    if bt != 1:
        what = "there is no base" if bt is None else f"the current base is a {('volume', 'flat map', 'surface')[bt]}"
        raise NotImplementedError("(combineTransformOverlays) baseSpace (and exportToNewGroup) "
                                  f"work for flat maps only: {what}")
    interp = params.get("baseSpaceInterp")
    interp = None if is_empty(interp) or str(interp) == SAME_AS_DISPLAY else str(interp)
    return BaseSpace(v, interp, matlab)


class BaseSpace:
    """One run's resampling to the current flat base (``baseSpace`` of combineTransformOverlays).
    ``interp`` None = 'Same as display' (the interpMethod preference); ``matlab``: MATLAB's
    transform of the current scan for every scan."""

    def __init__(self, v, interp, matlab=False):
        self.base_num = int(view_get(v, "currentBase"))
        self.interp = interp
        self.method = interp_method_or_default(interp)
        self.matlab = bool(matlab)
        self.dims = [int(d) for d in np.ravel(view_get(v, "basedims", self.base_num))]
        self.base_name = str(view_get(v, "currentBaseName"))
        self.depth_bins = int(float(np.ravel(get_pref("corticalDepthBins"))[0]))
        self.coords = None            # (rows, cols, depths, 3): the flat's voxel coordinates
        self.voxel_size = None        # the estimated voxel size getBaseSpaceOverlay returns
        self._back = {}               # scan -> (base indices, scan voxel indices, nVoxels, dims)

    # ------------------------------------------------------------------------------------------
    def base2scan(self, v, scan):
        """viewGet 'base2scan' for ``scan`` (MATLAB: the current scan's for every scan)."""
        s = None if self.matlab else scan
        x = view_get(v, "base2scan", s, None, self.base_num)
        if is_empty(x):
            raise RuntimeError(f"(combineTransformOverlays) no base2scan transform for scan {scan}")
        return np.asarray(x, dtype=float)

    def scan_dims(self, v, scan):
        return tuple(int(d) for d in np.ravel(view_get(v, "dims", scan))[:3])

    # ------------------------------------------------------------------------------------------
    def to_base_space(self, v, scan, arrays):
        """``getBaseSpaceOverlay(thisView, overlayData(i).data{scan}, [], [], baseSpaceInterp)``
        for each array of ``arrays`` (None stays None): arrays of one size are resampled in one
        call, the overlays as a 4th dimension (getNewSpaceOverlay's own loop: the same values).
        Returns the list of (rows, cols, depths) arrays."""
        out = [None] * len(arrays)
        groups = {}
        for i, a in enumerate(arrays):
            if a is not None:
                groups.setdefault(np.shape(a), []).append(i)
        for shape, idx in groups.items():
            stack = np.stack([np.asarray(arrays[i], dtype=float) for i in idx], axis=-1) \
                if len(idx) > 1 else np.asarray(arrays[idx[0]], dtype=float)
            new, vox, coords = get_base_space_overlay(
                v, stack, None if self.matlab else scan, self.base_num, self.interp,
                self.depth_bins, None, return_coords=True)
            if new is None:
                raise RuntimeError("(combineTransformOverlays) the overlay could not be resampled "
                                   "to the base")
            new = np.asarray(new, dtype=float)
            if coords is not None:
                self.coords = np.asarray(coords, dtype=float)
            if self.coords is not None:
                # (rows, cols, depths, n): an axis of length 1 (corticalDepthBins = 1) may have
                # been dropped by the resampling; the values keep their column-major order
                target = tuple(self.coords.shape[:3])
                if new.size != int(np.prod(target)) * len(idx):
                    raise RuntimeError("(combineTransformOverlays) the overlay resampled to the "
                                       f"base has size {list(new.shape)}, not {list(target)} "
                                       f"(x {len(idx)})")
                new = new.reshape(target + (len(idx),), order="F")
            elif len(idx) == 1 or new.ndim == 3:
                new = new[..., None]
            for k, i in enumerate(idx):
                out[i] = np.array(new[..., k])
            self.voxel_size = [float(x) for x in vox]
        return out

    # ------------------------------------------------------------------------------------------
    def masks(self, v, overlay_nums, scans):
        """``maskOverlay(thisView, overlayNums, scans, boxInfo)`` with combineTransformOverlays'
        boxInfo of the flat (base2overlay the base2scan transform, the flat's coordinates at the
        current slice and rotation, every cortical depth [0 1], baseSpaceInterp, NaN outside):
        one list entry per scan of (rows, cols, depths, n) booleans. The coordinates of a pixel are
        taken one depth at a time (the boxInfo's [0 1] range is every depth; render/overlay.py's
        getOverlayBox takes the view's displayed range): the same values."""
        base_type = 1
        slice_index = view_get(v, "baseSliceIndex", self.base_num)
        _, _, ch = get_base_slice(v, view_get(v, "curSlice"), slice_index,
                                  float(view_get(v, "rotate") or 0), self.base_num, base_type)
        if ch is None:
            raise RuntimeError("(combineTransformOverlays) the flat map has no coordinates")
        ch = np.asarray(ch, dtype=float)
        n_depths = ch.shape[2] if ch.ndim == 3 else 1
        out = []
        for s in scans:
            b2s = self.base2scan(v, s)
            per_depth = []
            for k in range(n_depths):
                box = {"baseNum": self.base_num, "base2overlay": b2s,
                       "baseCoordsHomogeneous": ch[:, :, k:k + 1], "baseDims": [self.dims[0],
                                                                                self.dims[1], 1],
                       "interpMethod": self.method, "interpExtrapVal": np.nan,
                       "corticalDepth": [0.0, 1.0]}
                masks, _, _ = mask_overlay(v, list(overlay_nums), [s], box)
                per_depth.append(masks[0])                  # (rows, cols, 1, n)
            out.append(np.concatenate(per_depth, axis=2))
        return out

    # ------------------------------------------------------------------------------------------
    def _back_map(self, v, scan):
        """Which scan voxel each flat pixel (every depth) falls in: combineTransformOverlays'
        overlayCoordsMap / overlayIndexMap. Returns (pixel numbers, voxel numbers) -- 0-based,
        column-major, of the pixels that fall inside the scan -- and the scan's dimensions."""
        if self.coords is None:
            raise RuntimeError("(combineTransformOverlays) no base coordinates: nothing was "
                               "resampled")
        dims = self.scan_dims(v, scan)        # (MATLAB: scanDims of that scan's loop pass)
        key = (scan, dims)
        if key in self._back:
            return self._back[key]
        b2s = self.base2scan(v, scan)
        flat = np.reshape(self.coords, (-1, 3), order="F")            # reshape(coords, N, 3)
        h = np.vstack([flat.T, np.ones((1, flat.shape[0]))])
        oc = (b2s @ h)[:3].T
        if self.matlab:
            oc[np.all(oc == 0, axis=1)] = np.nan                  # all(~overlayCoordsMap,2)
        else:
            oc[np.all(flat == 0, axis=1)] = np.nan                # the pixels off the patch
        oc = mround(oc)
        d = np.array(dims, dtype=float)
        with np.errstate(invalid="ignore"):
            outside = np.any((oc > d) | (oc < 1), axis=1)
        oc[outside] = np.nan
        ok = ~np.isnan(oc).any(axis=1)
        pix = np.nonzero(ok)[0]
        o = oc[ok].astype(np.int64) - 1
        vox = o[:, 0] + dims[0] * (o[:, 1] + dims[1] * o[:, 2])
        res = (pix, vox, dims)
        self._back[key] = res
        return res

    def project_back(self, v, scan, data):
        """The result of the combination in the flat's space (rows, cols, depths) put back into
        ``scan``: the sum of the values of the pixels that fall in each voxel over their number
        (a NaN among them makes the voxel NaN; a voxel without any is 0/0 = NaN)."""
        data = np.asarray(data, dtype=float)
        if self.coords is not None and data.shape != self.coords.shape[:3]:
            raise ValueError("(combineTransformOverlays) the result has size "
                             f"{list(data.shape)} where the base space has "
                             f"{list(self.coords.shape[:3])}: it cannot be put back into the scan")
        pix, vox, dims = self._back_map(v, scan)
        if self.matlab:
            # MATLAB builds the index map with each scan's dimensions but accumulates into
            # zeros(scanDims) and reshapes with the *last* scan's
            dims = self.scan_dims(v, int(view_get(v, "nScans")))
            if vox.size and int(vox.max()) >= int(np.prod(dims)):
                raise IndexError("(combineTransformOverlays) Index exceeds the number of array "
                                 "elements: the scan's voxel numbers are larger than the last "
                                 "scan's size (MATLAB's scanDims is the last scan's)")
        n = int(np.prod(dims))
        vals = data.ravel(order="F")[pix]
        sums = np.bincount(vox, weights=vals, minlength=n)
        counts = np.bincount(vox, minlength=n)
        with np.errstate(invalid="ignore", divide="ignore"):
            res = sums / counts
        return res.reshape(dims, order="F")


# ==============================================================================================
# exportToNewGroup
# ==============================================================================================
def export_group_name(v) -> str:
    """The group (and base, scan file) name: ``[viewGet(thisView,'currentBaseName') 'Volume']``."""
    return str(view_get(v, "currentBaseName")) + EXPORT_SUFFIX


def _extension():
    return str(get_pref("niftiFileExtension") or ".img")


def _stem(path):
    return os.path.splitext(path)[0]


def _image_files(path):
    """The files a NIfTI written at ``path`` is made of (cbiWriteNifti's)."""
    _, hdr, img = nifti.nifti_paths(path)
    return list(dict.fromkeys((hdr, img)))


def export_plan(v, bs, n_scans, matlab=False, has_data=True):
    """Everything exportToNewGroup needs to know and everything that makes it refuse, before
    anything is written. Returns a dict: name, exists (the group is there already), tseries_path,
    anatomy_path (where saveAnat will write), scan_dims. Raises ValueError for what would make
    MATLAB leave a half-made group (or overwrite a file), ExportCancelled when the user declines
    to overwrite an anatomy file."""
    if not has_data:
        raise ValueError("(combineTransformOverlays) exportToNewGroup: none of the selected "
                         "overlays has data in any scan: nothing to export (MATLAB's newOverlay "
                         "would install nothing); nothing was written")
    name = export_group_name(v)
    ext = _extension()
    depth_bins = bs.depth_bins
    dims = (bs.dims[0], bs.dims[1], depth_bins)
    names = view_get(v, "groupNames") or []
    plan = {"name": name, "exists": name in names, "scan_dims": dims}
    if plan["exists"]:
        gnum = int(view_get(v, "groupNum", name))
        ns = int(view_get(v, "nScans", gnum) or 0)
        if ns != n_scans:
            raise ValueError(
                f"(combineTransformOverlays) exportToNewGroup: the group {name} has {ns} scan(s) "
                f"and the overlays to export have {n_scans} (one per scan of this group): MATLAB "
                "installs nothing then; nothing was written")
        for s in range(1, ns + 1):
            got = tuple(int(x) for x in np.ravel(view_get(v, "dims", s, gnum))[:3])
            if got != dims:
                raise ValueError(
                    f"(combineTransformOverlays) exportToNewGroup: scan {s} of the group {name} "
                    f"is {list(got)} voxels and the overlays in the flat's space are "
                    f"{list(dims)}; nothing was written")
        return plan
    if n_scans != 1:
        raise ValueError(
            "(combineTransformOverlays) exportToNewGroup makes a group with one scan (the flat "
            f"map as a volume) and the overlays have {n_scans} scans: MATLAB makes the group, "
            "the scan and the base and then refuses the overlays ('Incorrect number of scans'); "
            "nothing was written. Use a group with one scan, or leave exportToNewGroup off")
    if name in (view_get(v, "baseNames") or []):
        raise ValueError(
            f"(combineTransformOverlays) exportToNewGroup: a base named {name} is already loaded "
            "(MATLAB would save the wrong base under that name); remove it first "
            "(View > Remove Base Anatomy) -- nothing was written")
    gdir = os.path.join(mlr.home_dir, name)
    tdir = os.path.join(gdir, "TSeries")
    plan["tseries_path"] = os.path.join(tdir, name + ext)
    for f in _image_files(plan["tseries_path"]):
        if os.path.lexists(f):
            raise ValueError(f"(combineTransformOverlays) exportToNewGroup: {f} exists already "
                             "(a group of that name was removed without its files?): it is "
                             "not overwritten -- move it away; nothing was written")
    anat_name = (name + ext + ext) if matlab else (name + ext)
    anat_path = os.path.join(view_get(v, "anatomyDir"), anat_name)
    plan["anatomy_path"] = anat_path
    existing = [f for f in _image_files(anat_path) + [_stem(anat_path) + ".mat"]
                if os.path.lexists(f)]
    if existing and str(get_pref("overwritePolicy")) != "Overwrite":
        if mlr.ask(f"{anat_path} already exists. Overwrite?", ["Yes", "No"], "No") != "Yes":
            raise ExportCancelled(f"{anat_path} was not overwritten; nothing was written")
    plan["anatomy_existing"] = existing
    return plan


def _flat_image(v, bs):
    """``base.im``: the flat's image as the display caches it (getBaseSlice at the current slice
    and rotation, NaN where the rotation leaves no pixel)."""
    slice_index = view_get(v, "baseSliceIndex", bs.base_num)
    im, _, _ = get_base_slice(v, view_get(v, "curSlice"), slice_index,
                              float(view_get(v, "rotate") or 0), bs.base_num, 1)
    if is_empty(im):
        raise RuntimeError("(combineTransformOverlays) the flat map has no image")
    return np.asarray(im, dtype=float)


def _volume_header(v, bs):
    """The header of the exported volume: the flat's base header with float32 data and, when the
    estimated voxel size (the two in-plane sizes averaged) differs from the base's, that voxel
    size as qform and sform with no offset: 'an arbitrary space'."""
    bv = view_get(v, "baseVolume", bs.base_num)
    hdr = bv.hdr.copy()
    hdr["bitpix"] = 32.0
    hdr["datatype"] = 16.0
    hdr["is_analyze"] = 1.0
    hdr["scl_slope"] = 1.0
    hdr["endian"] = "l"
    voxel = [float(x) for x in bs.voxel_size]
    voxel[0] = voxel[1] = float(np.mean(voxel[:2]))
    base_voxel = [float(x) for x in np.ravel(view_get(v, "basevoxelsize", bs.base_num))]
    if any(a != b for a, b in zip(voxel, base_voxel)):
        hdr["pixdim"] = np.array([0.0, voxel[0], voxel[1], voxel[2], 0.0, 0.0, 0.0,
                                  0.0]).reshape(8, 1)
        q = np.diag([voxel[0], voxel[1], voxel[2], 1.0])      # (MATLAB: diag([voxelSize 0]))
        hdr["qform44"] = q
        hdr["sform44"] = q.copy()
    return hdr


def _dummy_analysis(name):
    from ..core.mlrutil import datestr_now
    a = MatStruct()
    a["name"] = "combineTransformOverlays"
    a["type"] = "dummy"
    a["groupName"] = name
    a["function"] = ""
    a["reconcileFunction"] = "dummyAnalysisReconcileParams"
    a["guiFunction"] = ""
    a["params"] = None
    a["overlays"] = None
    a["curOverlay"] = None
    a["date"] = datestr_now()
    return a


def dummy_analysis_reconcile_params(group_name, params, data=None):
    """dummyAnalysisReconcileParams.m: ``newparams = []; newdata = []``."""
    return None, None


# (the port had no function of that name: an analysis that names it -- this one, Edit > Analysis >
# New Analysis -- made feval warn 'Unknown reconcile/merge function')
register_function("dummyAnalysisReconcileParams", dummy_analysis_reconcile_params)


def export_to_new_group(v, bs, overlays, n_scans, matlab=False, plan=None):
    """combineTransformOverlays' ``exportToNewGroup``: the group '<base>Volume' (made, with its
    scan, volume base and dummy analysis, when it is not there yet; else switched to), the view on
    it, and ``overlays`` (overlay structs whose ``groupName`` is that group, data in the flat's
    space) installed in its current analysis. Returns the names of the overlays installed.

    MATLAB's order is kept: newGroup (mrSession.mat saved), the scan's file, newScan (saved),
    newAnalysis, loadAnat + saveAnat of the volume base, newOverlay. A failure after the first
    write undoes what was done and raises the error (:func:`_rollback`)."""
    if plan is None:
        plan = export_plan(v, bs, n_scans, matlab)
    name = plan["name"]
    ext = _extension()
    orig = {"group": int(view_get(v, "currentGroup")), "base": view_get(v, "currentBase")}
    made = {"group": None, "files": [], "analysis": None, "base": None, "backups": []}
    n_overlays_before = None
    try:
        _check_overlays(v, overlays, plan)
        if plan["exists"]:
            log.info("(combineTransformOverlays) Installing output overlays in group %s.", name)
            view_set(v, "currentGroup", name)
            base_num = view_get(v, "baseNum", name)
            if not is_empty(base_num):
                view_set(v, "currentBase", base_num)
        else:
            mlr.disp(f"(combineTransformOverlays) Creating group {name}.")
            check_session_file("Combine/Transform Overlays")
            _make_group(v, bs, plan, made, ext, matlab)
        if is_empty(view_get(v, "currentAnalysis")):
            _make_analysis(v, name, made)
        names = [str(o["name"]) for o in overlays]
        # not in MATLAB (its newOverlay replaces an overlay of the same name -- merging the scans
        # that have data when the params are equal -- in the group's *current* analysis, which
        # this command could not undo): refused
        taken = view_get(v, "overlayNames") or []
        same = [n for n in dict.fromkeys(names) if n in taken]
        if same:
            raise ValueError(
                f"(combineTransformOverlays) exportToNewGroup: the current analysis of group "
                f"{name} has an overlay named {', '.join(same)} already: it is not replaced or "
                "merged -- give the output another name (outputName) or delete that overlay "
                "first; nothing was written")
        if len(set(names)) != len(names):
            raise ValueError("(combineTransformOverlays) exportToNewGroup: two output overlays "
                             "have the same name (newOverlay would merge or replace one): give "
                             "them different names (outputName); nothing was written")
        n_overlays_before = int(view_get(v, "numberofOverlays") or 0)
        view_set(v, "newOverlay", overlays)
        got = view_get(v, "overlayNames") or []
        if not all(n in got for n in names):
            raise RuntimeError("(combineTransformOverlays) the overlays were not installed in "
                               f"group {name} (see the warnings above)")
        if int(view_get(v, "numberofOverlays") or 0) != n_overlays_before + len(names):
            raise RuntimeError("(combineTransformOverlays) the overlays were not all installed "
                               f"in group {name} (see the warnings above)")
        _drop_backups(made)
        return names
    except BaseException:
        problems = _rollback(v, name, plan, made, orig, n_overlays_before)
        if made["group"] is not None or made["files"] or made["analysis"] is not None \
                or made["base"] is not None or problems:
            mlr.warn("(combineTransformOverlays) exportToNewGroup stopped with an error, so what "
                     "it had made was taken out again" + "".join(f"; {p}" for p in problems))
        raise


def _check_overlays(v, overlays, plan):
    """What viewSet newOverlay would refuse or cut short on (it warns and returns or continues,
    leaving the overlays before it installed), checked before anything is written: every overlay
    valid, one data cell per scan of the group, at least one scan with data, and the flat's
    size where there is data."""
    from ..core.validate import isoverlay
    from ..mlab import cell_items
    dims = tuple(int(d) for d in plan["scan_dims"])
    if plan["exists"]:
        n_scans = int(view_get(v, "nScans", int(view_get(v, "groupNum", plan["name"]))))
    else:
        n_scans = 1
    for o in overlays:
        label = str(o.get("name")) if isinstance(o, MatStruct) and "name" in o else "[unknown]"
        ok, _ = isoverlay(o)
        if not ok:
            raise ValueError(f"(combineTransformOverlays) exportToNewGroup: the overlay {label} "
                             "is not a valid overlay; nothing was written")
        cells = cell_items(o["data"]) if not is_empty(o["data"]) else []
        if len(cells) != n_scans:
            raise ValueError(f"(combineTransformOverlays) exportToNewGroup: the overlay {label} "
                             f"has data for {len(cells)} scan(s) where the group has {n_scans}: "
                             "newOverlay would not install it; nothing was written")
        if all(is_empty(c) for c in cells):
            raise ValueError(f"(combineTransformOverlays) exportToNewGroup: the overlay {label} "
                             "has no data in any scan: newOverlay would not install it; "
                             "nothing was written")
        for c in cells:
            if is_empty(c):
                continue
            size = tuple(np.shape(c)) + (1,) * (3 - np.ndim(c))
            if size != dims:
                raise ValueError(f"(combineTransformOverlays) exportToNewGroup: the overlay "
                                 f"{label} is {list(size)} where the group's scans are "
                                 f"{list(dims)}; nothing was written")


def _backup_name(path):
    """A name next to ``path`` that nothing has."""
    n = 0
    while True:
        cand = f"{path}.mrpytools-backup{n if n else ''}"
        if not os.path.lexists(cand):
            return cand
        n += 1


def _drop_backups(made):
    for _, bak in made.get("backups", []):
        try:
            if os.path.lexists(bak):
                os.remove(bak)
        except OSError as e:
            mlr.warn(f"(combineTransformOverlays) the backup {bak} of an overwritten file was "
                     f"not deleted ({e})")
    made["backups"] = []


def _make_group(v, bs, plan, made, ext, matlab):
    """The new group, its one scan (the flat's image at every depth), the volume base."""
    name = plan["name"]
    gdir = os.path.join(mlr.home_dir, name)
    new_group = (name, gdir, not os.path.isdir(gdir), not os.path.isdir(os.path.join(gdir, "TSeries")))
    made["new_group"] = new_group
    made["group"] = None
    try:
        view_set(v, "newGroup", name)
    except BaseException:
        if not is_empty(view_get(v, "groupNum", name)):
            made["group"] = int(view_get(v, "groupNum", name))      # added before it failed
        raise
    made["group"] = int(view_get(v, "groupNum", name))
    g = mlr.groups[made["group"] - 1]
    made["scan_state"] = (g.get("scanParams"), g.get("auxParams"))
    view_set(v, "currentGroup", name)
    im = _flat_image(v, bs)
    hdr = _volume_header(v, bs)
    volume = np.repeat(im[:, :, None], bs.depth_bins, axis=2)
    tdir = view_get(v, "tseriesDir")
    os.makedirs(tdir, exist_ok=True)
    path = os.path.join(tdir, name + ext)
    files = _image_files(path)
    made["files"] = []                       # recorded before writing: a half-written file goes too
    made["files"].extend(files)
    nifti.write_nifti(path, volume, hdr, "float32")
    sp = MatStruct()
    sp["fileName"] = name + ext
    view_set(v, "newScan", sp)               # (saves mrSession.mat)
    made["scan"] = True
    _make_analysis(v, name, made)
    # the flat map as a volume: loadAnat of the scan's file, then saveAnat
    from ..edit.filesave import save_base
    from ..io.anat import load_anat
    made["bases_before"] = int(view_get(v, "numberofBaseVolumes") or 0)
    load_anat(v, name + ext, tdir)
    if str(view_get(v, "currentBaseName")) != name:
        raise RuntimeError(f"(combineTransformOverlays) the volume {name} was not loaded as a "
                           "base anatomy")
    made["base"] = int(view_get(v, "currentBase"))
    anat_path = plan["anatomy_path"]
    made["anatomy_dir"] = None if os.path.isdir(os.path.dirname(anat_path)) \
        else os.path.dirname(anat_path)               # (save_base makes the folder if missing)
    # an anatomy file that is there (the user agreed to overwrite it) is moved aside, not
    # overwritten: a failure later puts it back (_rollback), the end of the command deletes it
    afiles = _image_files(anat_path) + [_stem(anat_path) + ".mat"]
    made["anatomy_files"] = list(afiles)
    for f in afiles:
        if os.path.lexists(f):
            bak = _backup_name(f)
            os.replace(f, bak)
            made["backups"].append((f, bak))
    # saveAnat comes first, as in MATLAB: the sidecar holds the base as loadAnat made it (its
    # clip from the image, rotate 90 -- combinebase_check recorded both in R2025b), and only the
    # view's base gets clip [0 1] and rotate 0 afterwards
    written = save_base(v, name, confirm=False, save_as=anat_path)
    if written is None:
        raise RuntimeError("(combineTransformOverlays) the volume base was not saved")
    view_set(v, "baseMin", 0.0)              # thisView.baseVolumes(thisView.curBase).clip=[0 1]
    view_set(v, "baseMax", 1.0)
    view_set(v, "rotate", 0.0)               # (MATLAB's comment says it doesn't work: it does)


def _make_analysis(v, name, made):
    n_before = int(view_get(v, "numberofAnalyses") or 0)
    mlr.disp("(combineTransformOverlays) Creating Analysis combineTransformOverlays.")
    view_set(v, "newAnalysis", _dummy_analysis(name))
    view_set(v, "clipAcrossOverlays", 0.0)
    if int(view_get(v, "numberofAnalyses") or 0) > n_before:
        made["analysis"] = int(view_get(v, "numberofAnalyses"))


def _rollback(v, name, plan, made, orig, n_overlays_before):
    """What exportToNewGroup made, taken out in reverse order; returns the problems met (the
    command's own error is the one raised). A group that was there before keeps everything it
    had: only its new overlays (none: they are installed last), a dummy analysis and a base this
    command added go."""
    from ..analysis.concat import _forget_new_group, _remove_made_folders
    problems = []

    def attempt(what, fn):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            problems.append(f"{what} ({e})")

    if made.get("bases_before") is not None:
        def drop_base():                 # every base this command added (load_anat's, by number)
            while int(view_get(v, "numberofBaseVolumes") or 0) > made["bases_before"]:
                view_set(v, "deleteBase", int(view_get(v, "numberofBaseVolumes")))
        attempt("the volume base was not taken out of the view", drop_base)
    for f in made.get("anatomy_files", []) if made.get("base") is not None else []:
        if os.path.lexists(f):
            attempt(f"{f} was not deleted", lambda f=f: os.remove(f))
    for f, bak in made.get("backups", []):       # the anatomy files that were overwritten
        attempt(f"{f} was not restored from {bak}", lambda f=f, bak=bak: os.replace(bak, f))
    if made.get("anatomy_dir") and os.path.isdir(made["anatomy_dir"]):
        attempt(f"the folder {made.get('anatomy_dir')} was left",
                lambda: os.rmdir(made["anatomy_dir"]))      # (only if empty)
    if made["group"] is None and n_overlays_before is not None:
        def drop_overlays():             # an existing group: the overlays newOverlay did install
            if str(view_get(v, "groupName")) != name:
                return
            n = int(view_get(v, "numberofOverlays") or 0)
            if n > n_overlays_before:
                view_set(v, "deleteOverlay", list(range(n_overlays_before + 1, n + 1)))
        attempt("the overlays installed so far were not taken out", drop_overlays)
    if made["group"] is None and made.get("analysis") is not None:
        def drop_analysis():
            view_set(v, "deleteAnalysis", made["analysis"])
        attempt("the dummy analysis was not taken out", drop_analysis)
    resave = False
    if made["group"] is not None:
        gnum = int(view_get(v, "groupNum", name) or made["group"])
        g = mlr.groups[gnum - 1] if gnum <= len(mlr.groups) else None
        if g is not None and str(g.get("name")) == name:
            if made.get("scan_state") is not None:
                g.scanParams, g.auxParams = made["scan_state"]
            for f in made["files"]:
                if os.path.lexists(f):
                    attempt(f"{f} was not deleted", lambda f=f: os.remove(f))
            _, p = _forget_new_group(v, gnum, made["new_group"], remove_folders=False)
            problems += p
            try:
                save_session()
                problems += _remove_made_folders(made["new_group"])
            except Exception as e:  # noqa: BLE001
                problems.append(f"mrSession.mat was not saved again ({e}): it lists the group "
                                f"{name} until the session is saved")
        else:
            problems.append(f"the group {name} was not found again: it was not taken out")
    elif made["files"]:
        for f in made["files"]:
            if os.path.lexists(f):
                attempt(f"{f} was not deleted", lambda f=f: os.remove(f))

    def back():                                           # the view where it was
        if orig["group"] <= int(view_get(v, "nGroups")):
            view_set(v, "currentGroup", orig["group"])
        if not is_empty(orig["base"]) and int(orig["base"]) <= int(view_get(v, "numberofBaseVolumes") or 0):
            view_set(v, "currentBase", orig["base"])
    attempt("the view was not put back on its group", back)
    return problems
