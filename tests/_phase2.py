"""Replay of validation/phase2_steps.txt (display states) and comparison with MATLAB's
reference_phase2.mat (validation/phase2_check.m). Used by tests/test_phase2_reference.py."""

from __future__ import annotations

import os

import numpy as np

from _phase1 import VALIDATION_DIR, parse_tokens
from mrpytools.io.matfile import MatStruct, is_empty


def load_steps():
    with open(os.path.join(VALIDATION_DIR, "phase2_steps.txt")) as f:
        lines = [l.split("#", 1)[0].strip() for l in f]
    return [parse_tokens(l) for l in lines if l]


def _sq(a):
    return None if a is None else np.squeeze(np.asarray(a))


def capture_render(v, out):
    """The fields phase2_check.m records, from a refresh_display() result."""
    from mrpytools.core.view import view_get
    ov = out.overlays
    r = {"kind": "render", "img": _sq(out.img), "baseIm": _sq(out.base.im),
         "baseRGB": _sq(out.base.RGB), "cursliceBaseCoords": _sq(view_get(v, "cursliceBaseCoords"))}
    if ov is not None and not is_empty(ov.get("RGB")):
        r["overlayIm"] = _sq(ov.overlayIm)
        r["overlayRGB"] = _sq(ov.RGB)
        r["alphaMaps"] = _sq(ov.alphaMaps[:, :, 0, :])
        r["colorRange"] = None if ov.get("colorRange") is None else np.asarray(ov.colorRange)
        r["overlayCoords"] = _sq(ov.coords)
    else:
        for k in ("overlayIm", "overlayRGB", "alphaMaps", "colorRange", "overlayCoords"):
            r[k] = None
    r["rois"] = []
    for k, q in enumerate(out.roi or [], start=1):
        if q is None:
            continue
        lines = q.get("lines")
        r["rois"].append({"num": k, "color": q.color,
                          "linesX": None if lines is None else lines.x,
                          "linesY": None if lines is None else lines.y,
                          "vertices": q.get("vertices")})
    return r


def capture_mask_linear(v):
    from mrpytools.core.view import view_get
    from mrpytools.render.base import get_base_slice
    from mrpytools.render.overlay import mask_overlay
    b = view_get(v, "currentBase")
    bt = int(view_get(v, "baseType", b))
    rotate = float(view_get(v, "rotate")) if bt < 2 else 0.0
    im, coords, ch = get_base_slice(v, view_get(v, "curSlice"), view_get(v, "baseSliceIndex", b), rotate, b, bt)
    box = {"base2overlay": view_get(v, "base2scan", None, None, b), "baseCoordsHomogeneous": ch,
           "baseDims": [im.shape[0], im.shape[1], 1], "baseNum": b, "interpMethod": "linear"}
    cur = [int(x) for x in np.ravel(view_get(v, "currentOverlay"))]
    masks, vals, _ = mask_overlay(v, cur, [view_get(v, "curScan")], box)
    return {"kind": "masklinear", "masks": _sq(masks[0]), "values": _sq(vals[0])}


def replay(v, fig_color=None):
    """Run the steps; returns ({label: capture}, {step number: error message})."""
    from mrpytools.core.view import view_get, view_set
    from mrpytools.io.anat import load_anat
    from mrpytools.render.display import refresh_display
    caps, errors = {}, {}
    for n, s in enumerate(load_steps(), start=1):
        try:
            if s[0] == "render":
                caps[s[1]] = capture_render(v, refresh_display(v, fig_color=fig_color))
            elif s[0] == "masklinear":
                caps[s[1]] = capture_mask_linear(v)
            elif s[0] == "set":
                view_set(v, s[1], s[2] if len(s) > 2 else None, *s[3:])
            elif s[0] == "overlayField":
                a = view_get(v, "currentAnalysis")
                cur = view_get(v, "currentOverlay")
                for o in ([] if is_empty(a) or is_empty(cur) else np.ravel(cur)):
                    a = int(a)
                    v.s.analyses[a - 1].overlays[int(o) - 1][s[1]] = s[2]
            elif s[0] == "loadAnat":
                load_anat(v, s[1], s[2] if len(s) > 2 else None)
            else:
                raise ValueError(f"unknown step {s[0]}")
        except Exception as e:
            errors[n] = f"{type(e).__name__}: {e}"
    return caps, errors


# ---------------------------------------------------------------------------- comparison
def _arr(x):
    if x is None or (isinstance(x, np.ndarray) and x.size == 0):
        return None
    return np.squeeze(np.asarray(x, dtype=float))


def compare_field(label, name, m, p, atol, rtol=0.0, frac_ok=0.0):
    """Returns (summary, failure message or None). ``frac_ok``: tolerated fraction of elements
    beyond tolerance (rounding ties)."""
    m, p = _arr(m), _arr(p)
    if m is None and p is None:
        return f"{name}: both empty", None
    if m is None or p is None:
        return None, f"[{label}] {name}: MATLAB {'empty' if m is None else m.shape} vs Python {'empty' if p is None else p.shape}"
    if m.shape != p.shape:
        return None, f"[{label}] {name}: shape {m.shape} (MATLAB) vs {p.shape} (Python)"
    nan_m, nan_p = np.isnan(m), np.isnan(p)
    nan_bad = int(np.sum(nan_m != nan_p))
    both = ~nan_m & ~nan_p
    d = np.abs(m - p)
    tol = atol + rtol * np.abs(m)
    bad = (d > tol) & both
    n_bad = int(bad.sum()) + nan_bad
    frac = n_bad / max(1, m.size)
    mx = float(d[both].max()) if np.any(both) else 0.0
    summary = f"{name}: max diff {mx:.3g}, {n_bad}/{m.size} beyond tol ({frac:.2%}), NaN mismatches {nan_bad}"
    if frac > frac_ok:
        return summary, f"[{label}] {summary}"
    return summary, None
