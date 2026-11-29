"""ROI > Transform: GLM_v2's transformROIs (Plugin/GLM_v2/transformROIs.m) and the transform
functions of Plugin/GLM_v2/transformROIFunctions -- expandROI and divideROI.

transformROIs asks for a transform function, the space the ROIs are converted into first (their
own 'Native' space, the current scan's or the current base's), whether the function gets one ROI
at a time or all of them at once, and additional arguments; then for the ROIs chosen in a list it
calls the function and installs every ROI it returns with viewSet 'newROI' (whose dialog asks for
another name, or whether to replace, when a name is taken -- expandROI keeps the ROI's name;
divideROI names its parts '<name>_001', ...). Everything is asked through ``mlr.ui``::

    from mrpytools.roi.transform import transform_rois, expand_roi, divide_roi
    names = transform_rois(v, {"transformFunction": "expandROI", "additionalArgs": "2,cube",
                               "roiSpace": "Native", "passRoiMode": "One ROI at a time"}, [1])
    roi = expand_roi(view_get(v, "roi", 1), 1, "sphere")      # a function on its own

A transform function is one registration (as a combine function or a flattening method is)::

    register_transform_function("myTransform", my_transform, help="...")

``my_transform(roi, *additional_args)`` gets an ROI (a MatStruct, a copy it may change; with
'All ROIs at once' and several ROIs a MatStructArray of them, MATLAB's struct array) and returns
an ROI, a list or MatStructArray of ROIs, or None (MATLAB's ``[]``: nothing installed). The
dialog lists the registered functions, sorted as MATLAB's sort sorts their names (character
codes: capitals first), after 'User Defined' -- whose customTransformFunction field names any
registered function --, plus the files of the folders the 'roiTransformPaths' preference names
(comma-separated; MATLAB lists their .m files): ``name.py`` defining a Python function ``name``
is loaded and called; ``name.m`` is MATLAB code, which cannot run here -- it is listed as MATLAB
lists it, and choosing it says so (the warning MATLAB gives when its function fails).

The additional arguments are MATLAB's: split at commas (strtok: a vector is written with spaces,
'[2 1 1]'), each argument that str2num can read (numbers, MATLAB expressions of numbers, quoted
text) evaluated in the call, any other text passed as text ('cube'). Deviations
(docs/differences.md, "ROI > Transform and Apply MotionComp Transforms"): an argument is
evaluated by the evaluator of Combine/Transform Overlays (combine/mexpr.py), so a word that names
a MATLAB function (``sphere``, which MATLAB's str2num calls) is text here; Cancel in the ROI list
ends the command (MATLAB asks for the function again, with only the function chosen before in the
popup); expandROI's crashes, asymmetries and degenerate kernels (a sphere's strict '<', margins of
0) and divideROI's failure on ROIs in their native space are fixed, and divideROI skips an ROI
without voxels with a warning (``matlab=True`` reproduces MATLAB, see each function).
"""

from __future__ import annotations

import ast
import copy
import importlib.util
import os
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from ..core.mlr import mlr
from ..core.prefs import get_pref
from ..io.matfile import MatStruct, MatStructArray, as_list, is_empty
from ..mlab import num2str

__all__ = ["TransformFunction", "TRANSFORM_FUNCTIONS", "register_transform_function",
           "transform_function_names", "find_transform_function", "transform_function_help",
           "expand_roi", "divide_roi", "parse_arguments", "transform_rois",
           "transform_rois_command", "EXPAND_KERNELS", "PASS_ROI_MODES", "TITLE",
           "EXPAND_HELP", "DIVIDE_HELP"]

#: expandROI's kernels
EXPAND_KERNELS = ("sphere", "cube", "disc", "square")
#: transformROIs' passRoiMode popup
PASS_ROI_MODES = ("One ROI at a time", "All ROIs at once")
#: transformROIs' dialog title
TITLE = "Choose an ROI transformation function"

#: help expandROI (expandROI.m's comment block), then what mrPyTools does differently
EXPAND_HELP = """\
expandROI.m

       $Id: expandROI.m 1969 2010-12-19 19:14:32Z julien $
     usage: transformedRoi = expandROI(roi,margin,<kernelType>)
        by: julien besle
      date: 11/01/2011

   purpose: expands roi coordinates in 3D by margin voxels
     input:   - margin: number of voxels that will be added (removed if negative) around the ROI.
kernelType:   - (optional) type of kernel to convolve the ROI with:
                    sphere (default), cube, disc or square.
                    the margin is the radius of the sphere/disc or the half-side of the square/cube
                    discs and squares are in the X-Y plane

mrPyTools: a sphere or disc of radius m holds the voxels at a distance of at most m, so a margin
of m adds m voxels along the axes (MATLAB's strict "<" leaves out the distance m: a margin of 1
adds nothing, and a margin of [2 2 1] gives a flat 3x3 square). A margin of 0 along an axis gives
the kernel no extent along it, so a margin of 0 changes nothing (in MATLAB a 0 empties the kernel
-- 0/0 in a sphere's or disc's formula, a dimension of size 0 in a cube's or square's -- so a
margin of 0 empties the ROI, and a negative margin with a 0 element returns the whole box around
it). A cube or square of half-side m is 2m+1 voxels wide, centred on each voxel (MATLAB's is 2m
wide: m voxels are added below and m-1 above). Discs and squares accept positive margins and a
3-element margin (MATLAB refuses the first, "All elements of margin must have the same sign", and
fails on the second). As in MATLAB, a positive margin with a 0 element ([2 2 0]) is refused for a
sphere or cube (use a disc or square for the x-y plane).
"""

#: help divideROI (divideROI.m's comment block), then what mrPyTools does differently
DIVIDE_HELP = """\
divideROI.m

       $Id: divideROI.m 1969 2010-12-19 19:14:32Z julien $
     usage: rois = divideROI(roi,numberX,numberY,numberZ,<matchNumberVoxels>)
        by: julien besle
      date: 27/01/2011

   purpose: divide ROI into subROIs of (nearly) identical sizes
     input:   - numberX,numberY,numberZ" number of divisions in the X,Y,Z directions
              - matchNumberVoxels: if 1, discard voxels to equate number of voxels per ROI (default=0)

mrPyTools: the default of matchNumberVoxels is 1, as in MATLAB's code (its help says 0). An ROI
in its native space (4-row coordinates) is divided too (MATLAB's reshape into 3 rows fails). An
ROI without voxels is skipped with a warning (MATLAB returns numberX*numberY*numberZ ROIs without
voxels).
"""


# ==============================================================================================
# the table of transform functions
# ==============================================================================================
@dataclass(frozen=True)
class TransformFunction:
    """A transform function of the dialog's list: ``function`` (None for a file found in a
    'roiTransformPaths' folder, loaded when called), its ``help`` text, where it comes from
    ('mrTools' for expandROI and divideROI, 'plugin', or the folder) and the file's ``path``."""
    name: str
    function: Optional[Callable] = None
    help: str = ""
    origin: str = "plugin"
    path: Optional[str] = None

    def resolve(self):
        """The callable: the registered function, a folder's ``name.py`` loaded now, or -- for a
        MATLAB file -- a RuntimeError saying that it cannot run."""
        if self.function is not None:
            return self.function
        if self.path is not None and self.path.lower().endswith(".py"):
            return _load_py_function(self.path, self.name)
        raise RuntimeError(
            f"(transformROIs) {self.name} is a MATLAB function ({self.path}): MATLAB code cannot "
            f"run in mrPyTools. Write {self.name}.py, defining a Python function {self.name}, in "
            "the same folder (a 'roiTransformPaths' folder), or register one "
            "(roi/transform.py register_transform_function).")


#: the registered transform functions, by MATLAB-style name
TRANSFORM_FUNCTIONS: dict = {}


def register_transform_function(name, function, *, help=None, replace=False, origin="plugin"):
    """Add ``function`` to ROI > Transform's functions under the MATLAB-style ``name`` (the
    Python counterpart of a .m file in transformROIFunctions or a 'roiTransformPaths' folder).
    ``function(roi, *additional_args)`` returns an ROI, a list of ROIs or None (module
    docstring). ``help`` is what the dialog's help button shows (default: the docstring).
    Returns ``function``."""
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError(f"a transform function needs a MATLAB-style name, got {name!r}")
    if not callable(function):
        raise TypeError(f"transform function {name!r}: {function!r} is not callable")
    if name in TRANSFORM_FUNCTIONS and not replace:
        raise ValueError(f"transform function {name!r} is already registered (replace=True)")
    text = help if help is not None else (function.__doc__ or "")
    TRANSFORM_FUNCTIONS[name] = TransformFunction(name, function, text, origin)
    return function


def _pref_folders():
    """commaDelimitedToCell(mrGetPref('roiTransformPaths')): the folders, '~' expanded (an
    empty name -- MATLAB's dir('/*.m') -- is skipped)."""
    text = get_pref("roiTransformPaths") or ""
    if isinstance(text, (list, tuple)):
        text = ",".join(str(t) for t in text)
    folders, rest = [], str(text)
    while rest:
        tok = rest.lstrip(",")
        cut = tok.find(",")
        folder, rest = (tok, "") if cut < 0 else (tok[:cut], tok[cut:])
        if folder:
            folders.append(os.path.expanduser(folder))
    return folders


def _folder_functions() -> dict:
    """{name: TransformFunction} of the .m and .py files in the preference's folders (a .py file
    wins over a .m file of the same name; registered names are not replaced)."""
    out = {}
    for folder in _pref_folders():
        try:
            entries = sorted(os.listdir(folder))
        except OSError:
            continue
        for f in entries:
            base, ext = os.path.splitext(f)
            ext = ext.lower()
            if ext not in (".m", ".py") or not base.isidentifier() or base in TRANSFORM_FUNCTIONS:
                continue
            if base in out and (ext == ".m" or out[base].path.lower().endswith(".py")):
                continue
            out[base] = TransformFunction(base, None, "", folder, os.path.join(folder, f))
    return out


def _load_py_function(path, name):
    spec = importlib.util.spec_from_file_location(f"mrpytools_roi_transform_user_{name}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"(transformROIs) cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, name, None)
    if not callable(fn):
        raise RuntimeError(f"(transformROIs) {path} defines no function {name}")
    return fn


def _py_help(path, name) -> str:
    """The help of a folder's ``name.py`` without running the file: the docstring of its
    function ``name`` (or, if that has none, the module's), read with ``ast``."""
    try:
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=path)
    except (OSError, SyntaxError, ValueError) as e:
        return f"(transformROIs) cannot read {path}: {e}"
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            doc = ast.get_docstring(node)
            if doc:
                return doc.strip()
            break
    return (ast.get_docstring(tree) or "").strip()


def transform_function_names(include_folders=True) -> list:
    """The functions the dialog lists after 'User Defined' (transformROIs.m:12-26): the
    registered ones and the preference folders' files, sorted as MATLAB's sort sorts text."""
    names = set(TRANSFORM_FUNCTIONS)
    if include_folders:
        names |= set(_folder_functions())
    return sorted(names)


def find_transform_function(name):
    """The callable of the transform function ``name`` -- what transformROIs' eval of
    ``name(rois{iCall}, ...)`` calls. Raises (MATLAB: 'Unrecognized function or variable')
    for a name that is neither registered nor in a 'roiTransformPaths' folder, and for a MATLAB
    file (it cannot run)."""
    name = str(name).strip() if name is not None else ""
    entry = TRANSFORM_FUNCTIONS.get(name) or _folder_functions().get(name)
    if entry is None:
        raise NameError(f"Unrecognized function or variable '{name}'.")
    return entry.resolve()


def transform_function_help(name) -> str:
    """What the dialog's 'Print transformFunction Help' button shows for ``name`` (MATLAB:
    ``help(name)``); '' when there is none. A folder's ``name.py`` is read, not run."""
    entry = TRANSFORM_FUNCTIONS.get(name) or _folder_functions().get(name)
    if entry is None:
        return ""
    if entry.function is not None:
        return entry.help.strip()
    if entry.path.lower().endswith(".py"):
        return _py_help(entry.path, name)
    return f"{name}: a MATLAB function ({entry.path}); MATLAB code cannot run in mrPyTools."


# ==============================================================================================
# helpers
# ==============================================================================================
def _one_roi(roi, fname):
    """The ROI a function gets: a struct array of one ROI is that ROI; MATLAB's ``roi.coords`` of
    several (or none) fails, as here."""
    if isinstance(roi, MatStructArray):
        if len(roi) == 1:
            return roi[0]
        raise ValueError(f"({fname}) Expected one output from a curly brace or dot indexing "
                         f"expression, but there were {len(roi)} results.")
    if not isinstance(roi, MatStruct):
        raise TypeError(f"({fname}) Dot indexing is not supported for variables of this type.")
    return roi


def _coords_rows(roi, fname):
    """``roi.coords`` as a float array with 3 or 4 rows; an ROI without coordinates raises (what
    expandROI does in MATLAB; divideROI checks for one before)."""
    c = roi.get("coords")
    if is_empty(c):
        # (expandROI.m:67: min of a 3x0 array is 3x0, then boxCoords(:,1) -- 'Index in position 2
        # exceeds array bounds')
        raise IndexError(f"({fname}) the ROI {roi.get('name', '')} has no coordinates "
                         "(Index in position 2 exceeds array bounds)")
    c = np.asarray(c, dtype=float)
    if c.ndim != 2 or c.shape[0] < 3:
        raise ValueError(f"({fname}) roi.coords must be a 3 x N or 4 x N array")
    return c


def _number(x, what):
    """A scalar argument (MATLAB arithmetic uses its first element)."""
    a = np.ravel(np.asarray(x, dtype=float))
    if a.size == 0:
        raise ValueError(f"{what} is empty")
    return float(a[0])


def _dilate_same(volume, kernel) -> np.ndarray:
    """``logical(convn(volume, kernel, 'same'))`` for a volume and a kernel of zeros and ones:
    True where a non-zero kernel element meets a non-zero voxel. MATLAB's 'same' is the central
    part of the full convolution starting at ``floor(size(kernel)/2)`` (as conv2,
    render/imgproc.py conv2_same): an input voxel j reaches the output voxels j + k - off for the
    kernel's non-zero elements k (0-based), off = size//2 -- for an even size, one more voxel
    below than above. Sums of zeros and ones are exact, so 'non-zero' is 'overlaps'."""
    vol = np.asarray(volume) != 0
    k = np.asarray(kernel) != 0
    k = k.reshape(k.shape + (1,) * (3 - k.ndim))
    vol = vol.reshape(vol.shape + (1,) * (3 - vol.ndim))
    out = np.zeros(vol.shape, dtype=bool)
    n = vol.shape
    off = [s // 2 for s in k.shape]
    for a, b, c in zip(*np.nonzero(k)):
        d = (a - off[0], b - off[1], c - off[2])
        src, dst = [], []
        for ax in range(3):
            lo, hi = max(0, -d[ax]), min(n[ax], n[ax] - d[ax])
            if lo >= hi:
                break
            src.append(slice(lo, hi))
            dst.append(slice(lo + d[ax], hi + d[ax]))
        else:
            out[tuple(dst)] |= vol[tuple(src)]
    return out


# ==============================================================================================
# expandROI
# ==============================================================================================
def _expand_kernel(kernel_type, m, matlab=False) -> np.ndarray:
    """expandROI.m:82-97: the kernel for the margins ``m`` (three whole numbers >= 0, the third 0
    for a disc or square), as a boolean array.

    MATLAB's (``matlab``): a sphere or disc keeps the grid points at a normalized distance
    ``sqrt((x/m1)^2 + ...) < 1`` -- an element of 0 makes it 0/0, NaN, so every point fails --
    and a cube or square is ``ones(2*m)``, 2m wide (empty for an element of 0).

    mrPyTools': a sphere or disc keeps the points at a normalized distance of at most 1, compared
    in integers -- (x*m2*m3)^2 + (y*m1*m3)^2 + (z*m1*m2)^2 <= (m1*m2*m3)^2 over the axes whose
    margin is not 0 (no rounding ties) --, and a cube or square is 2m+1 wide: along an axis of
    margin 0 every kernel is one voxel thick, so a margin of 0 is the one-voxel kernel."""
    mi = np.asarray(m, dtype=float).astype(np.int64)
    if kernel_type in ("cube", "square"):
        axes = 3 if kernel_type == "cube" else 2
        width = 2 * mi[:axes] + (0 if matlab else 1)
        return np.ones(tuple(int(x) for x in width), dtype=bool)
    axes = 3 if kernel_type == "sphere" else 2
    grids = np.meshgrid(*[np.arange(-k, k + 1, dtype=np.int64) for k in mi[:axes]],
                        indexing="ij")
    if matlab:
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.sqrt(sum((g / float(k)) ** 2 for g, k in zip(grids, mi[:axes])))
        return r < 1
    used = [i for i in range(axes) if mi[i] > 0]
    prod = 1
    for i in used:
        prod *= int(mi[i])
    total = np.zeros(grids[0].shape, dtype=np.int64)
    for i in used:
        total += (grids[i] * (prod // int(mi[i]))) ** 2
    return total <= prod * prod


def expand_roi(roi, margin, kernel_type=None, *, matlab=False):
    """``roi = expandROI(roi,margin,<kernelType>)`` (expandROI.m): the ROI's voxels dilated --
    or, for a negative margin, eroded -- by ``margin`` voxels with a 'sphere' (default), 'cube',
    'disc' or 'square' kernel (discs and squares in the x-y plane). ``margin`` is one number, or
    one per axis (3; 2 for a disc or square). Returns a copy of the ROI with the new coordinates
    (3 x N, in the order of MATLAB's find over the box: x fastest), or None after a warning
    (an unknown kernel, a margin of the wrong length or with elements of both signs -- a 0 counts
    as not positive, as in MATLAB) -- MATLAB's ``[]``. Raises where MATLAB's code fails (an ROI
    without coordinates, a margin that is not a whole number, several ROIs).

    The arithmetic is MATLAB's: the ROI is put in a box (its extent plus the margin), convolved
    with the kernel ('same'), and the voxels where the result is non-zero are the new ROI (for
    trimming, the complement of the dilated complement). The kernels: :func:`_expand_kernel`.

    Fixed (``matlab=True`` reproduces MATLAB): a sphere or disc of radius m holds the voxels at a
    distance of at most m (MATLAB's strict ``< 1`` leaves out the distance m itself: a margin of 1
    adds nothing, a sphere of margin [2 2 1] is a flat 3x3 square); a margin of 0 along an axis
    gives the kernel no extent along that axis, so a margin of 0 changes nothing (MATLAB's 0
    empties the kernel: a margin of 0 empties the ROI, a negative margin with a 0 element --
    accepted by its sign check -- returns the whole box); the cube and square kernels are 2m+1
    voxels wide (MATLAB's ``ones(2*margin)`` is 2m wide, so with convn's 'same' it adds m voxels
    below and m-1 above, shifting the ROI); a disc or square with positive margins is accepted
    (MATLAB's sign check sees the third element, 0, as of the other sign, and refuses every
    positive margin); a 3-element margin of a disc or square drops the third element (MATLAB's
    ``margin(1:2)`` fails at the box computation, expandROI.m:67)."""
    roi = _one_roi(roi, "expandROI")
    # expandROI.m:22-29
    if is_empty(kernel_type):
        kernel_type = "sphere"
    if not isinstance(kernel_type, str):
        # (MATLAB's ismember of a number in a cell of text fails)
        raise TypeError("(expandROI) ismember: Input A of class double and input B of class cell "
                        "must be cell arrays of character vectors, unless one is a character "
                        "vector.")
    if kernel_type not in EXPAND_KERNELS:
        mlr.warn(f"(expandROI) unknown kernel type {kernel_type}")
        return None
    planar = kernel_type in ("disc", "square")
    m = np.ravel(np.asarray(margin, dtype=float))
    # expandROI.m:31-55
    if m.size == 1:
        m = np.array([m[0], m[0], 0.0 if planar else m[0]])
    elif m.size == 2:
        if planar:
            m = np.array([m[0], m[1], 0.0])
        else:
            mlr.warn("(expandROI) margin must be a 1 or 3 element vector")
            return None
    elif m.size == 3:
        if planar:
            # expandROI.m:48 margin = margin(1:2); (fails at line 67 -- fixed: the third is 0)
            m = m[:2] if matlab else np.array([m[0], m[1], 0.0])
            mlr.warn("(expandROI) Ignoring third element of margin")
    else:
        mlr.warn("(expandROI) margin must be a 1, 2 or 3 element vector")
        return None
    # expandROI.m:57-61: diff(margin>0,2) -- non-zero unless all of margin>0 are equal (empty,
    # so no refusal, for MATLAB's 2-element margin). For a disc or square MATLAB's margin is
    # [m m 0], whose 0 counts as not positive: every positive margin is refused (fixed: only the
    # first two elements are compared)
    positive = (m > 0) if (matlab or not planar) else (m[:2] > 0)
    if positive.size >= 2 and not (matlab and positive.size == 2) and \
            np.any(positive != positive[0]):
        mlr.warn("(expandROI) All elements of margin must have the same sign")
        return None
    if m.size == 2:                         # matlab=True, a disc or square given 3 elements
        raise ValueError("(expandROI) Arrays have incompatible sizes for this operation. "
                         "(expandROI.m:67: margin(1:2) against 3 coordinates)")
    trim = bool(np.any(m < 0))
    m = np.abs(m)
    if np.any(m != np.round(m)):
        raise ValueError("(expandROI) Index in position 1 is invalid. Array indices must be "
                         "positive integers or logical values. (the margin is not a whole "
                         "number of voxels)")
    coords = _coords_rows(roi, "expandROI")[:3]
    if np.any(coords != np.round(coords)):
        raise ValueError("(expandROI) Index in position 1 is invalid. Array indices must be "
                         "positive integers or logical values. (roi.coords are not voxels)")
    # expandROI.m:67-76: the box, shifted to start at 1
    box = np.column_stack([coords.min(axis=1) - m, coords.max(axis=1) + m])
    voxel_shift = -box[:, 0] + 1
    box = box + voxel_shift[:, None]
    roi_coords = coords + voxel_shift[:, None]
    dims = tuple(int(x) for x in box[:, 1])
    volume = np.zeros(dims, dtype=bool)
    volume[tuple(roi_coords.astype(np.int64) - 1)] = True
    if trim:
        volume = ~volume
    # expandROI.m:82-104: the kernel, convn 'same', the voxels where it is non-zero
    volume = _dilate_same(volume, _expand_kernel(kernel_type, m, matlab))
    if trim:
        volume = ~volume
    lin = np.flatnonzero(volume.ravel(order="F"))
    x, y, z = np.unravel_index(lin, dims, order="F")
    out = roi.copy(deep=False)
    out.coords = np.vstack([x + 1 - voxel_shift[0], y + 1 - voxel_shift[1],
                            z + 1 - voxel_shift[2]]).astype(float)
    return out


# ==============================================================================================
# divideROI
# ==============================================================================================
def _sortrows(a, columns):
    """MATLAB ``sortrows(a, columns)`` (positive column numbers, 1-based; stable)."""
    if a.shape[0] == 0:
        return a
    keys = tuple(a[:, c - 1] for c in reversed(columns))
    return a[np.lexsort(keys)]


def _unique_rows(a):
    """MATLAB ``unique(a,'rows')``: sorted (by the first column, then the next, ...), unique."""
    if a.shape[0] == 0:
        return a
    return np.unique(a, axis=0)


def divide_roi(roi, number_x, number_y, number_z, match_number_voxels=None, *, rand=None,
               matlab=False):
    """``rois = divideROI(roi,numberX,numberY,numberZ,<matchNumberVoxels>)`` (divideROI.m): the
    ROI cut into numberX x numberY x numberZ ROIs of equal numbers of voxels -- along x (its
    voxels sorted by x, y, z and cut into numberX runs), then each part along y (sorted by y, z,
    x), then along z (sorted by z, x, y) -- named '<name>_001', '<name>_002', ... (z fastest,
    then y, then x). When the voxels do not divide evenly, ``match_number_voxels`` (default 1,
    as MATLAB's code; its help says 0) drops the first ones in x, y, z order, with a message;
    0 instead duplicates randomly chosen voxels -- ``rand(n)``, n uniform numbers in [0, 1),
    default numpy's legacy global generator (the Mersenne twister, as MATLAB's rand; MATLAB's
    ``rng(s,'twister')`` is ``np.random.RandomState(s).random_sample`` for s > 0) -- which each
    part then counts once. Returns the list of ROIs (copies of ``roi``, 3 x N coordinates), or
    None for an ROI without voxels (below).

    Fixed (``matlab=True`` reproduces MATLAB): an ROI in its native space has 4-row
    coordinates, which MATLAB's ``reshape(roisCoords,[3 ...])`` (divideROI.m:52) cannot cut
    into 3 rows -- divideROI then works only on converted ROIs ('Current scan' / 'Current base');
    the first three rows are used (the order of unique's rows is the same). An ROI without
    voxels -- an empty ROI, or one outside the scan converted to its space -- is skipped with a
    warning (None: nothing installed, transformROIs goes on with the next ROI); MATLAB divides
    it into numberX*numberY*numberZ ROIs without voxels (unique of no voxels, rem(0,n) and the
    reshapes of no elements are valid), which transformROIs installs."""
    if isinstance(roi, MatStructArray) and len(roi) > 1:
        mlr.warn("(divideROI) pass only one ROI at a time")
    roi = _one_roi(roi, "divideROI")
    if is_empty(match_number_voxels):
        match_number_voxels = 1
    nx, ny, nz = (_number(n, "divideROI: the number of divisions")
                  for n in (number_x, number_y, number_z))
    if any(n != np.round(n) or n < 0 or not np.isfinite(n) for n in (nx, ny, nz)):
        # (MATLAB's reshape refuses sizes that are not whole numbers)
        raise ValueError("(divideROI) Size arguments must be real integers. (numberX, numberY "
                         f"and numberZ: {num2str(nx)} {num2str(ny)} {num2str(nz)})")
    parts = nx * ny * nz
    if parts == 0 or not np.isfinite(parts):
        # (MATLAB: rem(n,0) is NaN, and 'if NaN' fails)
        raise ValueError("(divideROI) NaN's cannot be converted to logicals. (a number of "
                         "divisions is 0)")
    if is_empty(roi.get("coords")):
        if not matlab:
            mlr.warn(f"(divideROI) ROI {roi.get('name', '')} has no voxels: nothing to divide, "
                     "skipping it")
            return None
        out = []
        for i in range(int(parts)):
            r = roi.copy(deep=False)
            r.coords = np.zeros((3, 0))                           # unique(zeros(0,3),'rows')'
            r.name = "%s_%03d" % (roi.name, i + 1)
            out.append(r)
        return out
    coords = _coords_rows(roi, "divideROI")
    if not matlab:
        coords = coords[:3]
    rois_coords = _unique_rows(coords.T).T                       # divideROI.m:32
    total = rois_coords.shape[1]
    extra = float(np.fmod(total, parts))                          # rem
    if extra:
        if _number(match_number_voxels, "matchNumberVoxels"):
            mlr.disp("(divideROI) Discarding %d voxels in order to divide in equal rois" % extra)
            rois_coords = rois_coords[:, int(extra):]
        else:
            # randomly duplicate voxels that will be discarded later (divideROI.m:43-46)
            added = int(parts - extra)
            draw = (rand or np.random.random_sample)(added)
            idx = np.ceil(total * np.ravel(np.asarray(draw, dtype=float))).astype(np.int64) - 1
            rois_coords = np.hstack([rois_coords, rois_coords[:, idx]])
            rois_coords = _sortrows(rois_coords.T, list(range(1, rois_coords.shape[0] + 1))).T
        total = rois_coords.shape[1]
    nrows = rois_coords.shape[0]
    shape = [3, total / nx, nx]
    if nrows * total != int(np.prod(shape)) or any(s != int(s) for s in shape):
        raise ValueError("(divideROI) Number of elements must not change. Use [] as one of the "
                         "size inputs to automatically calculate the appropriate size for that "
                         "dimension. (reshape of %d x %d coordinates into [%s])"
                         % (nrows, total, " ".join(num2str(s) for s in shape)))
    n_x, n_y, n_z = int(nx), int(ny), int(nz)
    # divideROI.m:52-57: along x
    rc = rois_coords.reshape((3, total // n_x, n_x), order="F").copy()
    for x in range(n_x):
        rc[:, :, x] = _sortrows(rc[:, :, x].T, [2, 3, 1]).T
    # divideROI.m:59-66: along y, then sort for z
    rc = rc.reshape((3, total // n_x // n_y, n_y, n_x), order="F").copy()
    for x in range(n_x):
        for y in range(n_y):
            rc[:, :, y, x] = _sortrows(rc[:, :, y, x].T, [3, 1, 2]).T
    # divideROI.m:68: along z, one ROI per page
    rc = rc.reshape((3, total // n_x // n_y // n_z, n_z * n_y * n_x), order="F")
    rois = []
    for i in range(rc.shape[2]):
        r = roi.copy(deep=False)
        r.coords = _unique_rows(rc[:, :, i].T).T.astype(float)   # discard duplicate voxels
        r.name = "%s_%03d" % (roi.name, i + 1)
        rois.append(r)
    return rois


register_transform_function("divideROI", divide_roi, help=DIVIDE_HELP, origin="mrTools")
register_transform_function("expandROI", expand_roi, help=EXPAND_HELP, origin="mrTools")


# ==============================================================================================
# transformROIs
# ==============================================================================================
class _Code(str):
    """An additional argument that transformROIs' eval evaluates (the text str2num could read)."""


def _str2num_reads(token) -> bool:
    """MATLAB's ``~isempty(str2num(token))``: the text evaluates, in brackets, to something
    non-empty -- a number, an array, logical, or quoted text (whose character codes str2num
    returns). Through core/mlrutil.py str2num and the expression evaluator (combine/mexpr.py)."""
    from ..core.mlrutil import str2num
    if str2num(token) is not None:
        return True
    try:
        from ..combine import builtins as B
        from ..combine.mexpr import evaluate
        value = evaluate(f"[{token}]", resolve=B.BUILTINS.get)
    except Exception:  # noqa: BLE001  (str2num returns [] for what it cannot evaluate)
        return False
    return isinstance(value, str) and value != ""


def parse_arguments(argument_string, separator=","):
    """transformROIs' parseArguments (transformROIs.m:141-159): the arguments in
    ``argument_string``, split at ``separator`` with strtok (leading separators skipped, a
    trailing one gives an empty argument); text that str2num can read is kept as code for the
    call to evaluate (a :class:`_Code`), any other text is passed as text -- MATLAB's quotes.
    Returns the list (what the call's eval gets after the ROI)."""
    from ..combine.mexpr import strtok
    out = []
    remain = "" if argument_string is None else str(argument_string)
    while remain:
        token, remain = strtok(remain, separator)
        out.append(_Code(token) if _str2num_reads(token) else str(token))
    return out


def _evaluate_args(parsed):
    """The values of the parsed arguments in the call (MATLAB evaluates the text in the eval of
    the function call; an expression that does not parse there -- '1 2' -- fails the call)."""
    from ..combine import builtins as B
    from ..combine.mexpr import evaluate
    return [evaluate(str(a), resolve=B.BUILTINS.get) if isinstance(a, _Code) else str(a)
            for a in parsed]


def _function_string(parsed) -> str:
    """transformROIs.m:116-120: ',arg1,arg2);' -- the text its warning names. Text arguments
    are quoted, as MATLAB's parseArguments quotes them."""
    s = "".join("," + (str(a) if isinstance(a, _Code) else f"'{a}'") for a in parsed)
    return s + ");"


def _print_help(values):
    """The dialog's 'Print transformFunction Help' button (transformROIs.m:161-172)."""
    name = values.get("transformFunction")
    if name == "User Defined":
        mlr.warn("(transformROIs) Please select a combination function")
        return
    text = transform_function_help(name)
    if not text:
        mlr.warn("(transformROIs) No help available")
        return
    mlr.ui.text_window(text, title=f"Help: {name}")


def _params_info(functions_menu, custom, space_menu):
    """transformROIs.m:37-44."""
    return [
        ["transformFunction", list(functions_menu), "type=popupmenu",
         "name of the function to apply. This is a list of existing functions in the "
         "transformROIFunctions directory. To get help for a specific function, type 'help "
         "functionName'. To use another function, select 'User Defined' and type the function "
         "name below"],
        ["customTransformFunction", custom,
         "name of the function to apply. You can use any custom matlab function on the path that "
         "accepts an ROI structure as argument and output a new ROI structure. In mrPyTools: a "
         "registered Python transform function (roi/transform.py) or a name.py file in a "
         "'roiTransformPaths' folder; MATLAB code cannot run."],
        ["passRoiMode", list(PASS_ROI_MODES),
         "Sepcifies if the transform function accepts one or several ROIs as inputs"],
        ["roiSpace", list(space_menu),
         "In which space should the coordinates be converted before being passed"],
        ["additionalArgs", "",
         "Additional arguments to the transform function. These arguments will be input at the "
         "end of each function call. They must be separated by commas. "],
        ["printHelp", 0, "type=pushbutton", "callback", _print_help, "passParams=1",
         "buttonString=Print transformFunction Help",
         "Prints transformation function help in command window"],
    ]


def _current_base_string(v) -> str:
    from ..core.view import view_get
    name = view_get(v, "baseName")
    return f"Current Base ({'' if is_empty(name) else name})"


def _select_rois(v):
    """selectInList(thisView,'rois'): the ROIs chosen ('All' when there are several), the current
    ROI(s) ticked; None when cancelled or nothing was chosen (or there is no ROI)."""
    from ..core.view import view_get
    names = list(view_get(v, "roiNames") or [])
    n = len(names)
    if n == 0:
        mlr.warn("(selectInList) No ROIs found!")
        return None
    items = names + (["All"] if n > 1 else [])
    cur = view_get(v, "currentROI")
    pre = [] if is_empty(cur) else [int(x) for x in np.ravel(cur)]
    pre = [p for p in pre if 1 <= p <= n] if all(pre) else []
    chosen = mlr.ui.select_from_list("Choose ROIs", items, pre)
    chosen = [int(c) for c in np.ravel(chosen)] if chosen is not None else []
    if not chosen:
        return None
    if n > 1 and (n + 1) in chosen:
        return list(range(1, n + 1))
    return sorted(c for c in chosen if 1 <= c <= n)


def _ask(v):
    """transformROIs.m:10-64: the dialog, 'User Defined', the ROI list. Returns (params, roi
    list), or (None, None) when cancelled."""
    functions_menu = ["User Defined"] + transform_function_names()
    space_menu = ["Native", "Current scan", _current_base_string(v)]
    values = mlr.ui.params_dialog(TITLE, _params_info(functions_menu, "", space_menu), None)
    if values is None:
        return None, None
    params = {k: values[k] for k in ("transformFunction", "customTransformFunction",
                                     "passRoiMode", "roiSpace", "additionalArgs") if k in values}
    if params.get("transformFunction") == "User Defined":
        params["transformFunction"] = params.get("customTransformFunction", "")
    # (MATLAB asks for the function again when no ROI is chosen -- with only the function chosen
    # before in its popup; here Cancel ends the command)
    roi_list = _select_rois(v)
    if roi_list is None:
        return None, None
    return params, roi_list


def _space(v, params):
    """'Native', 'Current scan' or 'base' for params.roiSpace (MATLAB compares it with the
    current base's string; any 'Current Base (...)' is the current base here)."""
    space = str(params.get("roiSpace") or "Native")
    if space == "Native" or space == "Current scan":
        return space
    if space.lower().startswith("current base"):
        return "base"
    raise ValueError(f"(transformROIs) unknown roiSpace {space!r}: 'Native', 'Current scan' or "
                     f"{_current_base_string(v)!r}")


def _installed_roi_num(before, after) -> int:
    """The number of the ROI viewSet newROI has just installed, from the view's ROIs ``before``
    and ``after`` the call: the last one when the list grew; after a 'replace' answer in newROI's
    name dialog the list keeps its length and the new ROI takes the replaced one's place
    (viewSet.m:2046-2061). newROI rebuilds the list from shallow copies, so every other ROI keeps
    its field values (the same objects): the installed one is the ROI whose values are not those
    of the ROI that was in its place (as roi/fslabel.py finds it)."""
    if len(after) != len(before):
        return len(after)
    for i, (old, new) in enumerate(zip(before, after), start=1):
        if any(new.get(f) is not old[f] for f in old.keys()):
            return i
    return len(after)


def transform_rois(v, params=None, roi_list=None):
    """``transformROIs(thisView)`` (GLM_v2's transformROIs.m): the dialog (when ``params`` is
    None) -- transformFunction ('User Defined' takes customTransformFunction), passRoiMode,
    roiSpace, additionalArgs -- and the ROIs to transform (selectInList; ``roi_list``: their
    numbers), then for each ROI (or once for all of them) a copy converted to the chosen space
    (getROICoordinates: rounded, unique, inside the scan; its xform, sformCode, vol2mag, vol2tal
    and voxelSize those of the scan or base) is passed to the function with the additional
    arguments, and each ROI it returns is installed with viewSet 'newROI'. An error in the
    function is a warning naming the arguments, after which the command stops (the ROIs
    installed before stay), as MATLAB's try/catch does; the display is redrawn when an ROI was
    installed. Returns the names of the ROIs installed (as newROI's dialog left them), [] when
    none was, None when cancelled."""
    from ..core.roi_coords import get_roi_coordinates
    from ..core.view import view_get, view_set_tf
    if params is None:
        params, chosen = _ask(v)
        if params is None:
            return None
        if roi_list is None:
            roi_list = chosen
    else:
        params = dict(params.items()) if isinstance(params, MatStruct) else dict(params)
        params.setdefault("passRoiMode", PASS_ROI_MODES[0])
        params.setdefault("roiSpace", "Native")
        params.setdefault("additionalArgs", "")
        if params.get("transformFunction") == "User Defined":
            params["transformFunction"] = params.get("customTransformFunction", "")
        if roi_list is None:
            roi_list = _select_rois(v)
            if roi_list is None:
                return None
    roi_list = [int(r) for r in np.ravel(roi_list)]
    fname = str(params.get("transformFunction") or "")
    all_at_once = params.get("passRoiMode") == PASS_ROI_MODES[1]
    space = _space(v, params)
    # transformROIs.m:66-84: the space's transforms
    if space == "base":
        base_num = view_get(v, "currentBase")
        if is_empty(base_num):
            raise RuntimeError("(transformROIs) No base anatomy is loaded: cannot convert the "
                               "ROIs into the current base's space")
        new = {"xform": view_get(v, "baseXform", base_num),
               "sformCode": view_get(v, "baseSformCode", base_num),
               "vol2mag": view_get(v, "baseVol2mag", base_num),
               "vol2tal": view_get(v, "baseVol2tal", base_num),
               "voxelSize": view_get(v, "baseVoxelSize", base_num)}
        which_volume = 0
    elif space == "Current scan":
        new = {"xform": view_get(v, "scanXform"), "sformCode": view_get(v, "scanSformCode"),
               "vol2mag": view_get(v, "scanVol2mag"), "vol2tal": view_get(v, "scanVol2tal"),
               "voxelSize": view_get(v, "scanVoxelSize")}
        which_volume, base_num = None, None
    space_text = str(params.get("roiSpace"))
    # transformROIs.m:86-111: the ROIs, converted
    rois, together = [], []
    n_rois = int(view_get(v, "numberofROIs") or 0)
    for r in roi_list:
        if not 1 <= r <= n_rois:
            raise ValueError(f"(transformROIs) there is no ROI {r} (the view has {n_rois})")
        roi = view_get(v, "roi", r).copy(deep=True)      # a copy: the function may change it
        if space != "Native":
            mlr.disp(f"(convertROI) Converting ROI {r}:{roi.name} to {space_text} coordinate "
                     "space")
            if not is_empty(roi.get("coords")):
                coords, _ = get_roi_coordinates(v, r, which_volume, None, base_num=base_num)
                roi.coords = None if coords is None else np.array(coords, dtype=float)
            else:
                mlr.warn(f"(convertROI) ROI {r}:{roi.name} has empty coordinates in "
                         "transformation, skipping conversion...")
            for field, value in new.items():
                roi[field] = copy.deepcopy(value)
        if all_at_once:
            together.append(roi)
        else:
            rois.append(roi)
    if all_at_once:
        # rois{1}(cRoi) = roi: a struct array (one ROI: that struct)
        rois = [together[0] if len(together) == 1 else MatStructArray(together)]
    # transformROIs.m:113-120: the arguments
    parsed = parse_arguments(params.get("additionalArgs"))
    function_string = _function_string(parsed)
    installed, need_refresh = [], False
    fn = None
    for arg in rois:
        if not all_at_once:
            mlr.disp(f"(transformROI) Calling {fname} for ROI {arg.name}")
        try:                                              # transformROIs.m:126-131
            if fn is None:            # (looked up once: a folder's name.py is loaded once)
                fn = find_transform_function(fname)
            result = fn(arg, *_evaluate_args(parsed))
        except Exception as e:  # noqa: BLE001  (MATLAB's catch: a warning, then return)
            mlr.warn(f"(transformROI) There was an error evaluating function {function_string}:"
                     f"\n{type(e).__name__}: {e}")
            return installed
        for out in as_list(result):                      # transformROIs.m:132-135
            before = as_list(v.s.ROIs)
            _, ok = view_set_tf(v, "newROI", out)
            need_refresh = True
            if ok:
                num = _installed_roi_num(before, as_list(v.s.ROIs))
                installed.append(view_get(v, "roiName", num))
    if need_refresh:
        mlr.refresh_display(view_get(v, "viewNum"))
    return installed


def transform_rois_command(v):
    """ROI > Transform (GLM_v2Plugin.m:265, transformROIsCallback): :func:`transform_rois` with
    its dialogs."""
    return transform_rois(v)
