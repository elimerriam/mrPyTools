"""Colormaps by name: MATLAB's standard ones and mrTools' ``colormapFunctions`` (the Edit
Overlay dialog's colormap list). ``make_colormap(name, num_colors, num_grays)`` returns an
(n, 3) array like ``eval(sprintf('%s(%i)',name,numColors))`` in editOverlayGUImrParams."""

from __future__ import annotations

import numpy as np

from .mlrutil import gray, hot, hsv, jet

__all__ = ["BUILTIN_COLORMAPS", "TWO_ARG_COLORMAPS", "make_colormap", "pink", "cool", "bone", "copper", "flag"]


def _ramp(m):
    return np.arange(m) / max(m - 1, 1)


def cool(m=256):
    r = _ramp(m)
    return np.column_stack([r, 1 - r, np.ones(m)])


def copper(m=256):
    r = _ramp(m)
    return np.minimum(np.column_stack([1.25 * r, 0.7812 * r, 0.4975 * r]), 1.0)


def bone(m=256):
    return (7 * gray(m) + hot(m)[:, ::-1]) / 8


def pink(m=256):
    return np.sqrt((2 * gray(m) + hot(m)) / 3)


def flag(m=256):
    f = np.array([[1.0, 0, 0], [1, 1, 1], [0, 0, 1], [0, 0, 0]])
    return np.tile(f, (int(np.ceil(m / 4)), 1))[:m]


def _circshift(a, k):
    return np.roll(a, int(k), axis=0)


def cmap_hsv(n):
    """cmapHSV: hsv with the magenta/blue boundary in the middle."""
    magenta = np.array([0.1, 0, 1])
    mp = hsv(n)
    idx = int(np.argmin(np.abs(mp - magenta).sum(axis=1))) + 1          # 1-based, first minimum
    shift = -int(np.floor(idx - n / 2 + 0.5))
    return _circshift(mp, shift)


def cool_cmap(num_grays, num_colors):
    return np.vstack([gray(num_grays), cool(num_colors)])


def red_green_cmap(num_grays, num_colors):
    i = np.arange(1, num_colors + 1)
    ramp = np.column_stack([(i / num_colors) ** 0.5, (1 - i / num_colors) ** 0.5, np.zeros(num_colors)])
    return np.vstack([gray(num_grays), ramp])


def rygb_cmap(num_grays, num_colors):
    nr = num_colors // 4
    ny = num_colors // 2 - nr
    ng = (3 * num_colors) // 4 - nr - ny
    nb = num_colors - ng - ny - nr
    blocks = [np.tile(c, (n, 1)) for n, c in ((nr, [1, 0, 0]), (ny, [1, 1, 0]), (ng, [0, 1, 0]), (nb, [0, 0, 1]))]
    return np.vstack([gray(num_grays)] + blocks)


def overlap_cmap(num_grays, num_colors):
    c = np.zeros((num_colors, 3))
    third = num_colors / 3
    c[:int(third), 0] = 0.7
    c[int(third):int(2 * third), 1] = 0.7
    c[int(2 * third) - 1:, 2] = 0.7                  # numGrays+2*numColors/3 : end (overlaps one row, as MATLAB)
    return np.vstack([gray(num_grays), c])


def bicolor_cmap(num_grays, num_colors):
    rng = np.linspace(-1, 1, num_colors)
    neg = int(np.sum(rng < 0))
    colors = np.zeros((num_colors, 3))
    colors[neg - 1] = 0                                      # black where it crosses
    colors[:neg - 1] = cool(neg - 1)[::-1]
    colors[neg:] = hot(num_colors - neg)
    return np.vstack([gray(num_grays), colors])


def hsv_double_cmap(num_grays, num_colors, symmetric=1):
    lo, hi = num_colors // 2, int(np.ceil(num_colors / 2))
    second = hsv(hi)[::-1] if symmetric else hsv(hi)
    return np.vstack([gray(num_grays), hsv(lo), second])


def extended_hsv_cmap(num_grays, num_colors, rng=1.2):
    n_hsv = int(np.floor(num_colors / rng + 0.5))
    extra = num_colors - n_hsv
    m = cmap_hsv(n_hsv)
    return np.vstack([gray(num_grays), m, m[:extra]])


BUILTIN_COLORMAPS = ["default", "hot", "hsv", "pink", "cool", "bone", "copper", "flag", "gray", "jet"]
_ONE_ARG = {"hot": hot, "hsv": hsv, "pink": pink, "cool": cool, "bone": bone, "copper": copper, "flag": flag,
            "gray": gray, "jet": jet}
_TWO_ARG = {"hsvDoubleCmap": hsv_double_cmap, "cmapExtendedHSV": extended_hsv_cmap, "cmapHSV": None,
            "overlapCmap": overlap_cmap, "redGreenCmap": red_green_cmap, "rygbCmap": rygb_cmap,
            "bicolorCmap": bicolor_cmap, "coolCmap": cool_cmap}
TWO_ARG_COLORMAPS = [k for k in _TWO_ARG if _TWO_ARG[k] is not None]


def make_colormap(name, num_colors=256, num_grays=0):
    """The colormap ``name`` ('default' is not handled here). Functions that take (numGrays, numColors)
    in mrTools (e.g. ``overlapCmap``) get both; the standard ones only ``num_colors``. Returns None for
    an unknown name."""
    num_colors, num_grays = int(num_colors), int(num_grays)
    if name in _ONE_ARG:
        return _ONE_ARG[name](num_colors)
    if name == "cmapHSV":
        return cmap_hsv(num_colors)
    if name in _TWO_ARG and _TWO_ARG[name] is not None:
        return _TWO_ARG[name](num_grays, num_colors)
    return None
