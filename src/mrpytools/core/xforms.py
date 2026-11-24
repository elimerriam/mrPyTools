"""Coordinate transforms, ported from viewGet.m.

All transforms map **MATLAB 1-based voxel coordinates** (``[x y z 1]'`` column vectors) of
one image to another, exactly like the corresponding viewGet calls: they include MATLAB's
``shiftOriginXform`` (a translation by -1 that turns 1-based coordinates into NIfTI's 0-based
ones before the sform is applied). Keep coordinates 1-based and subtract 1 only when indexing
numpy arrays.

The functions take the structures directly (scanParams, base, ROI) so they can be used
without a view; the view layer calls them with the current objects.

MATLAB quirks kept on purpose (agreed in PLAN.md): with sform_code 0, ``base2mag`` uses the
qform of the *current* base and ``base2scan``'s fallback uses the *current* scan's and base's
qforms. Pass ``cur_base_qform`` / ``cur_scan_qform`` to reproduce that; by default each
object's own qform is used (identical whenever the requested object is the current one).
"""

from __future__ import annotations

import warnings

import numpy as np

from ..io.matfile import MatStruct, is_empty

__all__ = [
    "shift_origin_xform", "scan_sform", "scan_qform", "scan2mag", "scan2tal", "scan_xform",
    "base_sform", "base_qform", "base2mag", "base2tal", "base_xform", "base2base", "base2scan",
    "scan2scan", "roi2mag", "roi2tal", "roi_xform", "base2roi", "scan2roi", "roi2roi",
    "get_permutation_matrix", "slice_index", "inv",
]

# oneTimeWarning: the keys already warned about. MATLAB names a warning after the scan, group
# and base numbers (e.g. 'scanBaseMismatch_s_g_b'), so keys are such stable values, never id()s:
# an id is reused once its object is freed, which would silence a warning about a new object.
# Like MATLAB's global gMLRWarning, the set lives as long as the process.
_warned = set()


def _one_time_warning(key, msg):
    """oneTimeWarning(name, text): warn once per ``key``; ``key`` None (no stable identity
    given) warns every time (Python's warning filter still shows a repeat once per place)."""
    if key is None or key not in _warned:
        if key is not None:
            _warned.add(key)
        warnings.warn(msg, stacklevel=3)


def shift_origin_xform(origin=(0, 0, 0)) -> np.ndarray:
    """shiftOriginXform.m: eye(4) with translation ``origin - 1`` (default [-1 -1 -1])."""
    x = np.eye(4)
    x[:3, 3] = np.asarray(origin, dtype=float) - 1
    return x


S = shift_origin_xform()
_INV_S = np.linalg.inv(S)


def inv(m):
    return np.linalg.inv(np.asarray(m, dtype=float))


def _m(v):
    """MATLAB matrix value -> 4x4 float array, or None if empty."""
    if is_empty(v):
        return None
    return np.asarray(v, dtype=float)


def _code(v):
    """sform_code value -> float or None ([] compares false with everything in MATLAB)."""
    if is_empty(v):
        return None
    return float(np.asarray(v).ravel()[0])


# ----------------------------------------------------------------------------------------------
# scans (scanParams structs)
# ----------------------------------------------------------------------------------------------
def scan_sform(sp: MatStruct):
    """viewGet 'scanSform': hdr.sform44 if sform_code ~= 0 else hdr.qform44."""
    h = sp.niftiHdr
    if "sform_code" not in h:
        return None
    if _code(h.sform_code):
        return _m(h.sform44)
    return _m(h.get("qform44"))


def scan_qform(sp: MatStruct):
    """viewGet 'scanQform'."""
    return _m(sp.niftiHdr.get("qform44"))


def scan2mag(sp: MatStruct):
    """viewGet 'scan2mag'."""
    code = _code(sp.niftiHdr.get("sform_code"))
    sf = scan_sform(sp)
    if sf is None:
        return None
    if code == 1:
        return sf @ S
    if code == 3:
        v2t, v2m = _m(sp.get("vol2tal")), _m(sp.get("vol2mag"))
        if v2t is not None and v2m is not None:
            return v2m @ inv(v2t) @ sf @ S
        return None
    if code == 0:
        q = _m(sp.niftiHdr.get("qform44"))
        return None if q is None else q @ S
    return None


def scan_xform(sp: MatStruct):
    """viewGet 'scanXform' = scan2mag without the origin shift."""
    m = scan2mag(sp)
    return None if m is None else m @ _INV_S


def scan2tal(sp: MatStruct):
    """viewGet 'scan2tal'."""
    code = _code(sp.niftiHdr.get("sform_code"))
    sf = scan_sform(sp)
    if sf is None:
        return None
    if code == 3:
        return sf @ S
    if code == 1:
        v2t, v2m = _m(sp.get("vol2tal")), _m(sp.get("vol2mag"))
        if v2t is not None and v2m is not None:
            return v2t @ inv(v2m) @ sf @ S
    return None


# ----------------------------------------------------------------------------------------------
# bases
# ----------------------------------------------------------------------------------------------
def base_sform(b: MatStruct):
    """viewGet 'baseSform' (hdr.sform44 regardless of sform_code)."""
    return _m(b.hdr.get("sform44")) if b is not None else np.eye(4)


def base_qform(b: MatStruct):
    return _m(b.hdr.get("qform44")) if b is not None else np.eye(4)


def base2mag(b: MatStruct, cur_base_qform=None):
    """viewGet 'base2mag' (None if no base)."""
    if b is None:
        return None
    code = _code(b.hdr.get("sform_code"))
    sf = base_sform(b)
    if sf is None:
        return None
    if code == 1:
        return sf @ S
    if code == 3:
        v2m, v2t = _m(b.get("vol2mag")), _m(b.get("vol2tal"))
        if v2m is not None and v2t is not None:
            return v2m @ inv(v2t) @ sf @ S
        return None
    if code == 0:
        q = _m(cur_base_qform) if cur_base_qform is not None else base_qform(b)
        return None if q is None else q @ S
    warnings.warn(f"(base2mag) Unknown sform_code: {code}")
    return None


def base_xform(b: MatStruct, cur_base_qform=None):
    m = base2mag(b, cur_base_qform)
    return None if m is None else m @ _INV_S


def base2tal(b: MatStruct):
    """viewGet 'base2tal' (None if no base)."""
    if b is None:
        return None
    code = _code(b.hdr.get("sform_code"))
    sf = base_sform(b)
    if sf is None:
        return None
    if code == 3:
        return sf @ S
    if code == 1:
        v2m, v2t = _m(b.get("vol2mag")), _m(b.get("vol2tal"))
        if v2m is not None and v2t is not None:
            return v2t @ inv(v2m) @ sf @ S
    return None


def base2base(b_to: MatStruct, b_from: MatStruct):
    """viewGet 'base2base' (from -> to)."""
    t, f = base2mag(b_to), base2mag(b_from)
    if t is None or f is None:
        return None
    return inv(t) @ f


def base2scan(sp: MatStruct, b: MatStruct, cur_scan_qform=None, cur_base_qform=None,
              warn_key=None):
    """viewGet 'base2scan': base 1-based coords -> scan 1-based coords.

    ``warn_key`` names the (scan, base) pair for the one-time warnings, as the numbers in
    MATLAB's warning names do: viewGet passes ``(scanNum, groupNum, baseNum)``. Without it a
    warning is not de-duplicated here."""
    def key(name):
        return None if warn_key is None else (name, *warn_key)

    s2t = scan2tal(sp)
    if s2t is not None:
        b2t = base2tal(b)
        if b2t is not None:
            return inv(s2t) @ b2t                                    # CASE 1
        s2m = scan2mag(sp)
        if s2m is not None:
            b2m = base2mag(b, cur_base_qform)
            if b2m is not None:
                _one_time_warning(key("scanBaseMismatch"),
                                  "Ignoring the scan talairach transformation because the base "
                                  "has none; converting through magnet coordinates")
                return inv(s2m) @ b2m                                # CASE 2
            _one_time_warning(key("noBaseXform"), "Base has no magnet/talairach transform; "
                              "using identity")
            return np.eye(4)
        _one_time_warning(key("incompatibleBaseScan"),
                          "Scan and base are not compatible; using identity")
        return np.eye(4)
    s2m = scan2mag(sp)
    if s2m is not None:
        b2m = base2mag(b, cur_base_qform)
        if b2m is not None:
            if base2tal(b) is not None:
                _one_time_warning(key("baseTalIgnored"),
                                  "Ignoring the base talairach transformation because the scan "
                                  "has none; converting through magnet coordinates")
            return inv(s2m) @ b2m                                    # CASE 3
        # CASE 4: qform fallback (MATLAB uses the *current* scan's and base's qforms)
        sq = _m(cur_scan_qform) if cur_scan_qform is not None else scan_qform(sp)
        bq = _m(cur_base_qform) if cur_base_qform is not None else base_qform(b)
        if sq is not None and bq is not None:
            return inv(sq @ S) @ bq @ S
        return np.eye(4)
    _one_time_warning(key("unknownSformCode"), "Scan is neither in magnet nor talairach "
                      "space; using identity")
    return np.eye(4)


def scan2scan(sp_from: MatStruct, sp_to: MatStruct):
    """viewGet 'scan2scan' (from -> to)."""
    tf = scan2tal(sp_from)
    if tf is not None:
        tt = scan2tal(sp_to)
        if tt is not None:
            return np.eye(4) if np.array_equal(tt, tf) else inv(tt) @ tf
        mf = scan2mag(sp_from)
        if mf is not None:
            mt = scan2mag(sp_to)
            if mt is not None:
                return np.eye(4) if np.array_equal(mt, mf) else inv(mt) @ mf
        return np.eye(4)
    mf = scan2mag(sp_from)
    if mf is not None:
        mt = scan2mag(sp_to)
        if mt is not None:
            return np.eye(4) if np.array_equal(mt, mf) else inv(mt) @ mf
        return np.eye(4)
    return np.eye(4)


# ----------------------------------------------------------------------------------------------
# ROIs
# ----------------------------------------------------------------------------------------------
def roi2mag(r: MatStruct):
    """viewGet 'roi2mag'."""
    code = _code(r.get("sformCode"))
    x = _m(r.get("xform"))
    if code == 1:
        return x @ S
    if code == 0:
        return (np.eye(4) if x is None else x) @ S
    if code == 3:
        v2t, v2m = _m(r.get("vol2tal")), _m(r.get("vol2mag"))
        if v2t is not None and v2m is not None:
            return v2m @ inv(v2t) @ x @ S
    return None


def roi_xform(r: MatStruct):
    m = roi2mag(r)
    return None if m is None else m @ _INV_S


def roi2tal(r: MatStruct):
    """viewGet 'roi2tal'."""
    code = _code(r.get("sformCode"))
    x = _m(r.get("xform"))
    if code == 3:
        return x @ S
    if code == 1:
        v2t, v2m = _m(r.get("vol2tal")), _m(r.get("vol2mag"))
        if v2t is not None and v2m is not None:
            return v2t @ inv(v2m) @ x @ S
    return None


def _to_roi(r, from2tal, from2mag_fn):
    r2t = roi2tal(r)
    if r2t is not None:
        if from2tal is not None:
            return inv(r2t) @ from2tal
        r2m = roi2mag(r)
        if r2m is not None:
            f2m = from2mag_fn()
            if f2m is not None:
                return inv(r2m) @ f2m
        return np.eye(4)
    r2m = roi2mag(r)
    if r2m is not None:
        f2m = from2mag_fn()
        if f2m is not None:
            return inv(r2m) @ f2m
        return np.eye(4)
    return np.eye(4)


def base2roi(r: MatStruct, b: MatStruct, cur_base_qform=None):
    """viewGet 'base2roi': base 1-based coords -> ROI coords."""
    return _to_roi(r, base2tal(b), lambda: base2mag(b, cur_base_qform))


def scan2roi(r: MatStruct, sp: MatStruct):
    """viewGet 'scan2roi': scan 1-based coords -> ROI coords."""
    return _to_roi(r, scan2tal(sp), lambda: scan2mag(sp))


def roi2roi(r_from: MatStruct, r_to: MatStruct):
    """viewGet 'roi2roi' (from -> to)."""
    tf = roi2tal(r_from)
    if tf is not None:
        tt = roi2tal(r_to)
        if tt is not None:
            return np.eye(4) if np.array_equal(tt, tf) else inv(tt) @ tf
        mf = roi2mag(r_from)
        if mf is not None:
            mt = roi2mag(r_to)
            if mt is not None:
                return np.eye(4) if np.array_equal(mt, mf) else inv(mt) @ mf
        return np.eye(4)
    mf = roi2mag(r_from)
    if mf is not None:
        mt = roi2mag(r_to)
        if mt is not None:
            return np.eye(4) if np.array_equal(mt, mf) else inv(mt) @ mf
        return np.eye(4)
    return np.eye(4)


# ----------------------------------------------------------------------------------------------
# permutation matrix (for flats/surfaces)
# ----------------------------------------------------------------------------------------------
def get_permutation_matrix(hdr: MatStruct):
    """getPermutationMatrix.m: (permutationMatrix, sliceIndex[sag, cor, axial]) (1-based idx)."""
    code = _code(hdr.get("sform_code"))
    if code is not None and code >= 1:
        x = np.asarray(hdr.sform44, dtype=float)[:3, :3]
    else:
        x = np.asarray(hdr.qform44, dtype=float)[:3, :3]
    q, _ = np.linalg.qr(np.linalg.inv(x))
    P = np.abs(q)
    idx = [int(np.argmax(P @ e)) + 1 for e in np.eye(3)]
    return P, idx


def slice_index(P, orientation: int) -> int:
    """1-based slice dimension for orientation 1=sagittal, 2=coronal, 3=axial."""
    return int(np.argmax(np.asarray(P, float) @ np.eye(3)[orientation - 1])) + 1
