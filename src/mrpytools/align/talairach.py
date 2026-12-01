"""mrAlign's Talairach tool: talairach.m (mrTools/mrAlign/talairach.m) and the Talairach menu's
Set Talairach Tranform (mrAlignGUI.m setTalXform_Callback).

``talinfo = talairach(filename)`` (or ``talairach(talinfo)``) shows a volume in three windows --
sagittal, coronal and axial slices through the current point, each a slice of the volume as it is
viewed (``viewVol``: the volume turned by ``vol2view``), gamma-corrected (0.4) into 256 grey
levels -- beside the dialog 'Set Talairach Points'. A click in a window moves the current point
(red); the dialog's currentX/Y/Z step or type it (volume coordinates); 'setPoint' stores it as
one of the eight reference points AC, PC, SAC, IAC, PPC, AAC, LAC, RAC (drawn yellow); the point
fields type them; 'displayPlane' draws the AC-PC-SAC axis or plane through AC in cyan;
'straighten' turns the view (AC-PC in the sagittal and axial planes, AC-SAC in the coronal one,
both, or back), 'showPoint' moves the current point to a reference point. OK returns the points
and ``vol2view``; Cancel returns ``[]``. setTalXform_Callback runs it on the destination volume,
initialised from the volume base's ``talInfo``, else from its ``vol2tal`` (the points the
canonical Talairach coordinates map to), else from scratch, and on OK makes ``vol2tal`` --
``talPoints * pinv(points)`` -- stores it with ``talInfo`` in the base and saves the volume's base
.mat, then enables Export Talairach to mrLR4.5.

The port (notes/05 "A plot is a FigureSpec", notes/06): :class:`Talairach` holds MATLAB's global
``gTalairach`` with one method per handler -- :meth:`~Talairach.mouse_down`
(mouseDownHandler), :meth:`~Talairach.controls_changed` (talairachControlsHandler),
:meth:`~Talairach.end_handler` / :meth:`~Talairach.ok` / :meth:`~Talairach.cancel` (endHandler,
cancelHandler), :meth:`~Talairach.disp_volume_slice`, :meth:`~Talairach.refresh_display`,
:meth:`~Talairach.calc_acpc_slice_coords`, :meth:`~Talairach.xform_vol2view` /
:meth:`~Talairach.xform_view2vol` -- all Qt-free. The three windows are three FigureSpecs shown
with ``mlr.ui.show_figure`` under MATLAB's mlrSmartfig names 'talairach1', 'talairach2' and
'talairach3' (three windows, as MATLAB's three figures: each moves on its own, and a click goes to
the view it is in); the dialog is a modeless ``mlr.ui.params_dialog`` whose one callback is
:meth:`~Talairach.controls_changed`. MATLAB waits in ``uiwait`` and returns talinfo; here the tool
returns at once and calls ``on_done(talinfo)`` (None for Cancel) when it ends. Without a GUI no
dialog opens: scripts and tests call the methods (:meth:`~Talairach.edit`,
:meth:`~Talairach.step`, :meth:`~Talairach.click`, :meth:`~Talairach.ok`, ...).

Each view is MATLAB's ``image(slice)`` with ``axis square`` and then ``axis on``: the slice is
stretched to a square axes box (the coronal and axial views of a 176 x 256 x 256 volume too), with
x and y labels and ticks -- the y tick labels flipped as dispVolumeSlice flips them. A FigureSpec
has no 'axis square', so the image is placed on a unit square (``equal``, ``xdata`` / ``ydata``)
and the click handler maps the unit square back to MATLAB's pixel coordinates (CurrentPoint); the
ticks are MATLAB's default ones for the axis (a step of 1, 2 or 5 times a power of ten, at most
ten ticks: :func:`auto_ticks`) at their places on the square. The colormap is MATLAB's
``[gray; yellow; cyan; red; magenta; magenta]`` (1536 rows: :func:`talairach_colormap`), the
image's values index it directly (``image``): grey levels 0-256, a reference point 512 (yellow),
the current point 1024 (red), the plane ``value/2 + 640`` (cyan). The windows have no title, as
MATLAB's (mlrSmartfig names no figure; NumberTitle off); they have the graph windows' File menu
(Save As..., Print...), where MATLAB sets MenuBar 'none'. MATLAB's crosshair pointer is
:attr:`Talairach.pointer` (a FigureSpec sets no pointer).

MATLAB errors fixed (docs/differences.md, 'mrAlign: the image, the Talairach tool, Check
Alignment'), with ``matlab=True`` where a number changes:

* talairachControlsHandler sets ``pos(3) = currentPos(2)``: whenever the dialog's coordinates
  change, the axial view shows slice currentY and the current point is drawn at z = y -- stepping
  currentZ moves nothing. Fixed (``pos(3) = currentPos(3)``); ``matlab=True`` keeps MATLAB's.
* A current point outside the view volume -- a click outside the image writes its coordinates
  into the dialog (MATLAB's check refuses the click but sets the fields anyway), a point typed or
  shown that a straightened view puts outside -- makes MATLAB's next redraw fail (index error;
  the views stop following). The port takes the views to the nearest slice instead; the dialog
  keeps the numbers, the points stored are MATLAB's.
* Points initialised from ``vol2tal`` are columns in MATLAB (``points(1:3,k)``): OK then fails in
  setTalXform_Callback (``talPoints*pinv(points)``: 4x8 times 24x4), and a straightened view draws
  them in the wrong places. They are rows here.
* Closing one of the three windows runs endHandler (MATLAB's DeleteFcn): the three windows close,
  and the dialog stays -- its OK / Cancel end the tool, as in MATLAB, where the ``uiresume`` of
  that endHandler goes to the current figure, not the one talairach waits on (talairach's bare
  ``uiwait`` waits on the figure current when it began: mrParamsDialog's hidden help figure,
  made last). The dialog's edits then change the points without drawing (MATLAB's change them
  too, then fail on the deleted figures: 'Argument must be a Figure object'). Recorded in MATLAB
  R2025b (validation/mraligndisplay_check.m, run 'closefig': the dialog stayed, its OK returned
  the points).
* The 4-D volume's 'Choose volume' dialog cancelled, or a file that does not exist: MATLAB returns
  the talinfo it was given (setTalXform_Callback then fails, or saves the old points); here the
  tool ends as Cancel (``on_done(None)``).
* setTalXform_Callback's ``eval(sprintf('save %s base', matFilename))`` fails on a path with a
  blank; the base .mat is written with io/matfile.py (MATLAB's default v7 format) whatever the
  path. Not in read-only mode (``state.read_only``): Set Talairach Tranform is refused there.
* OK after another destination was loaded while the tool was open: MATLAB's setTalXform_Callback,
  waiting in talairach's ``uiwait`` while mrAlign's other callbacks run, then stores the first
  volume's points as the new destination's vol2tal / talInfo and saves them into the new volume's
  .mat. Here nothing is stored or saved (:data:`DESTINATION_CHANGED_WARNING`; no switch: it would
  only write one volume's points into another's file); :func:`cancel_current_tool` ends an open
  tool, for a command that loads a destination.
* A second tool opened while one is open cancels the first (MATLAB's second call takes over the
  global and the dialog while the first call still waits).

The dialog's close button is Cancel here, as every modeless dialog's in the port (the tool ends,
nothing is returned). MATLAB's does nothing -- recorded in MATLAB R2025b
(validation/mraligndisplay_check.m, run 'closebutton'): mrParamsDialog's altCloseHandler sets
``gParams.ok = -1`` and calls ``uiresume`` on the current figure -- the dialog clicked --, not on
the hidden help figure talairach waits on, so the dialog and the three windows stay and talairach
goes on waiting; its OK or Cancel then end it as usual.

The dialog's numbers are kept exactly: MATLAB's mrParamsDialog writes a number that is not an
integer with '%.6f' and its callback reads every field back from that text, so after any edit
MATLAB's points are rounded to 6 decimals (only points that are not whole voxels -- from a
vol2tal, or typed -- differ, in the 7th decimal).

Not ported: talairach.m's slice cache (``mrCache('init',50)``, ``getCacheID``) and
``sliceCoords``, which nothing reads. The 'Warping volume' resampling is done 2^20 voxels at a
time (MATLAB's warpAffine3 makes the coordinates of the whole volume at once: ~1.5 GB for a
256^3 volume).
"""

from __future__ import annotations

import math
import os

import numpy as np

from .. import mlab
from ..core.mlr import mlr
from ..io.matfile import MatStruct, is_empty
from ..plot.figure import FigureSpec, Image, Panel
from ..render.imgproc import interp3

__all__ = ["talairach", "Talairach", "set_tal_xform", "talairach_colormap", "get_rot_matrix",
           "vol2view_vol", "auto_ticks", "matlab_pinv", "tal_points_matrix", "points_to_vol2tal",
           "vol2tal_to_points", "current_tool", "cancel_current_tool", "REF_POINTS",
           "TAL_COORDINATES", "DISPLAY_PLANES", "STRAIGHTEN", "VIEW_LABELS", "FIGURE_NAMES",
           "DIALOG_TITLE", "GAMMA", "DESTINATION_CHANGED_WARNING"]

#: the eight reference points (gTalairach.refPoints)
REF_POINTS = ("AC", "PC", "SAC", "IAC", "PPC", "AAC", "LAC", "RAC")
#: setTalXform_Callback's canonical Talairach coordinates of the points (mm)
TAL_COORDINATES = {"AC": (0, 0, 0), "PC": (0, -24, 0), "SAC": (0, 0, 72), "IAC": (0, 0, -42),
                   "PPC": (0, -102, 0), "AAC": (0, 68, 0), "LAC": (-62, 0, 0),
                   "RAC": (62, 0, 0)}
#: initTalairachControls' popups
DISPLAY_PLANES = ("None", "AC-PC-SAC axis", "AC-PC-SAC axial plane", "AC-PC-SAC coronal plane",
                  "AC-PC-SAC sagittal plane")
STRAIGHTEN = ("None", "Revert to original", "AC-PC", "AC-SAC", "AC-PC-SAC")
#: dispVolumeSlice's titles (under the file name)
VIEW_LABELS = ("sagittal (left-right)", "coronal (back-front)", "axial (bottom-top)")
#: mlrSmartfig's names of the three figures: the named windows here
FIGURE_NAMES = ("talairach1", "talairach2", "talairach3")
DIALOG_TITLE = "Set Talairach Points"
#: gTalairach.gamma
GAMMA = 0.4
#: what dispVolumeSlice writes into the slice: a reference point, the current point, the plane
YELLOW, RED, CYAN_OFFSET = 512.0, 1024.0, 640.0
#: set_tal_xform's OK after another destination was loaded while the tool was open
DESTINATION_CHANGED_WARNING = ("(mrAlignGUI) The destination changed while the Talairach tool "
                               "was open: not saved")

_STRAIGHTEN_HELP = ("Rotate display to straighten across desired points. AC-PC will straighten in "
                    "the sagittal and axial planes. AC-SAC will straighten only the coronal view. "
                    "AC-PC-SAC applies both AC-PC and AC-SAC straightens.")
_CHUNK = 1 << 20            # voxels warped at a time
_CURRENT = [None]           # the open tool (MATLAB's global gTalairach)


def current_tool():
    """The Talairach tool open now, or None."""
    t = _CURRENT[0]
    return t if t is not None and not t.ended else None


def cancel_current_tool(reason=None) -> bool:
    """Cancel the Talairach tool open now, if there is one, as its Cancel does (``on_done(None)``:
    nothing stored or saved); ``reason``, when given, is printed first (``mlr.disp``). Returns
    True when a tool was open. For mrAlign's commands that replace the destination (File > Load
    Destination, Reload Source as Destination): a tool started on the previous destination should
    not outlive it -- its OK would be refused anyway (:func:`set_tal_xform`)."""
    t = current_tool()
    if t is None:
        return False
    if reason:
        mlr.disp(str(reason))
    t.cancel()
    return True


# ==============================================================================================
# MATLAB pieces
# ==============================================================================================
def talairach_colormap() -> np.ndarray:
    """initHandler's ``myColormap = [g;y;c;r;m;m]``: gray(256) and its yellow (no blue), cyan
    (no red), red (red only) and magenta (no green, twice) versions -- 1536 x 3."""
    g = mlab.gray(256)
    y = g.copy()
    y[:, 2] = 0
    c = g.copy()
    c[:, 0] = 0
    m = g.copy()
    m[:, 1] = 0
    r = g.copy()
    r[:, 1:3] = 0
    return np.vstack([g, y, c, r, m, m])


def get_rot_matrix(point1, point2, plane, *, say=None, warn=None) -> np.ndarray:
    """talairach.m's getRotMatrix(point1, point2, plane): the 4x4 rotation in the 'xy', 'yz' or
    'xz' plane by the angle of the line point1 -> point2 (``-asin(dx/h)`` for xy, ``asin(dz/h)``
    for yz, ``asin(dx/h)`` for xz, h the hypotenuse with dy, dy, dz); identity with a warning when
    the two points coincide in that plane. Prints the angle in degrees, as MATLAB."""
    say = mlr.disp if say is None else say
    warn = mlr.warn if warn is None else warn
    p1 = np.ravel(np.asarray(point1, dtype=float))
    p2 = np.ravel(np.asarray(point2, dtype=float))
    if plane == "xy":
        opposite, adjacent = p1[0] - p2[0], p1[1] - p2[1]
    elif plane == "yz":
        opposite, adjacent = p1[2] - p2[2], p1[1] - p2[1]
    elif plane == "xz":
        opposite, adjacent = p1[0] - p2[0], p1[2] - p2[2]
    else:
        raise ValueError(f"(talairach) unknown plane {plane!r}")
    hypotenuse = math.sqrt(opposite ** 2 + adjacent ** 2)
    if hypotenuse == 0:
        warn("(talairach) %s angle of rotation invalid" % plane)
        return np.eye(4)
    if plane == "xy":
        angle = -math.asin(opposite / hypotenuse)
        c, s = math.cos(angle), math.sin(angle)
        rot = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    elif plane == "yz":
        angle = math.asin(opposite / hypotenuse)
        c, s = math.cos(angle), math.sin(angle)
        rot = np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])
    else:
        angle = math.asin(opposite / hypotenuse)
        c, s = math.cos(angle), math.sin(angle)
        rot = np.array([[c, 0, -s, 0], [0, 1, 0, 0], [s, 0, c, 0], [0, 0, 0, 1.0]])
    say("(talairach) %s rotation = %0.1f deg" % (plane, angle * 180 / math.pi))
    return rot


_SWAP_XY = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def _warp_linear(inp, A, bad_val=np.nan, chunk=_CHUNK) -> np.ndarray:
    """warpAffine3(in, A, badVal, [], 'linear') -- analysis/registration.py warp_affine3's
    'linear' branch (myCinterp3's edge move included) -- a block of slices at a time, so that
    the coordinates of a whole 256^3 volume are never held at once."""
    inp = np.asarray(inp, dtype=float)
    if inp.ndim == 2:
        inp = inp[:, :, None]
    A = np.asarray(A, dtype=float)[:3]
    ny, nx, nz = inp.shape
    out = np.empty((ny, nx, nz))
    per = ny * nx
    step = max(1, int(chunk) // max(per, 1))
    # meshgrid(1:Nx, 1:Ny, ...) flattened column-major: y fastest, then x, then z
    xg, yg = np.meshgrid(np.arange(1, nx + 1, dtype=float), np.arange(1, ny + 1, dtype=float))
    xcol, ycol = xg.ravel(order="F"), yg.ravel(order="F")
    for z0 in range(0, nz, step):
        z1 = min(nz, z0 + step)
        m = z1 - z0
        coords = np.vstack([np.tile(xcol, m), np.tile(ycol, m),
                            np.repeat(np.arange(z0 + 1, z1 + 1, dtype=float), per),
                            np.ones(per * m)])
        w = A @ coords
        del coords
        for axis, n in ((0, nx), (1, ny), (2, nz)):
            if n > 1:
                w[axis][w[axis] == n] -= 0.00000001
        out[:, :, z0:z1] = interp3(inp, w[0], w[1], w[2], "linear", bad_val).reshape(
            (ny, nx, m), order="F")
    return out


def vol2view_vol(vol, view2vol) -> np.ndarray:
    """talairach.m's vol2viewVol(vol, view2vol): the volume as viewed -- each view voxel sampled
    (trilinear, NaN outside) at ``view2vol`` of it -- or the volume itself when ``view2vol`` is
    exactly the identity."""
    view2vol = np.asarray(view2vol, dtype=float)
    if np.array_equal(view2vol, np.eye(4)):
        return vol
    mlr.disp("Warping volume")
    with mlr.ui.wait_cursor():
        # warpAffine3 uses yx, not xy
        return _warp_linear(vol, _SWAP_XY @ view2vol @ _SWAP_XY, np.nan)


def auto_ticks(lo, hi, max_ticks=10) -> list:
    """The ticks MATLAB puts on an axis from ``lo`` to ``hi`` by default: the multiples of the
    smallest step 1, 2 or 5 times a power of ten that gives at most ``max_ticks`` of them
    (an image of 256 rows: 50 ... 250; of 176: 20 ... 160). An approximation of MATLAB's rule,
    which also weighs the axes' size in pixels."""
    lo, hi = float(lo), float(hi)
    if not hi > lo:
        return [lo]
    k = math.floor(math.log10((hi - lo) / max_ticks)) - 1
    while True:
        for m in (1, 2, 5):
            step = m * 10.0 ** k
            first = math.ceil(lo / step - 1e-9)
            last = math.floor(hi / step + 1e-9)
            if last - first + 1 <= max_ticks:
                return [float(mlab.mround(i * step * 1e9) / 1e9) for i in range(first, last + 1)]
        k += 1


def matlab_pinv(a) -> np.ndarray:
    """MATLAB's pinv(A): the SVD's singular values above ``max(size(A)) * eps(max(s))``,
    ``X = (V .* (1./s).') * U'``."""
    a = np.asarray(a, dtype=float)
    if a.size == 0:
        return np.zeros(a.shape[::-1])
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    tol = max(a.shape) * np.spacing(np.max(np.abs(s)))
    r = int(np.sum(s > tol))
    v = vt[:r].T
    return (v * (1.0 / s[:r])[None, :]) @ u[:, :r].T


def tal_points_matrix() -> np.ndarray:
    """setTalXform_Callback's ``talPoints``: the canonical coordinates of the eight points as
    columns, with a row of ones (4 x 8)."""
    t = np.array([TAL_COORDINATES[n] for n in REF_POINTS], dtype=float).T
    return np.vstack([t, np.ones((1, len(REF_POINTS)))])


def _point_row(v) -> np.ndarray:
    """A point as MATLAB's 1x3 row (an empty or short one padded with 0)."""
    if v is None or is_empty(v):
        return np.zeros(3)
    a = np.ravel(np.asarray(v, dtype=float))
    out = np.zeros(3)
    out[:min(3, a.size)] = a[:3]
    return out


def points_to_vol2tal(talinfo) -> np.ndarray:
    """setTalXform_Callback on OK: ``points = [AC;PC;...;RAC]'`` with a row of ones, ``vol2tal
    = talPoints * pinv(points)``."""
    get = (lambda n: talinfo[n]) if isinstance(talinfo, (dict, MatStruct)) else None
    points = np.array([_point_row(get(n)) for n in REF_POINTS]).T
    points = np.vstack([points, np.ones((1, len(REF_POINTS)))])
    return tal_points_matrix() @ matlab_pinv(points)


def vol2tal_to_points(vol2tal) -> dict:
    """setTalXform_Callback's initialisation from a ``vol2tal``: ``points =
    pinv(vol2tal) * talPoints``, point k the first three rows of column k (1x3 rows here; MATLAB
    keeps 3x1 columns, which fail later -- module docstring)."""
    pts = matlab_pinv(np.asarray(vol2tal, dtype=float)) @ tal_points_matrix()
    return {n: pts[:3, k].reshape(1, 3).copy() for k, n in enumerate(REF_POINTS)}


def _done(on_done, value):
    if on_done is not None:
        on_done(value)


# ==============================================================================================
# the tool
# ==============================================================================================
class Talairach:
    """One talairach tool: MATLAB's ``gTalairach`` and its handlers (module docstring).

    ``vol`` the volume (3-D doubles), ``dim`` its size, ``view_vol`` the volume as viewed,
    ``vol2view`` (4x4), ``pos`` the current point in view coordinates (1-based, a list of three),
    ``points`` the reference points (name -> 3 numbers, volume coordinates), ``display_points``,
    ``acpc_slice_coords`` (4 x N, or None), ``images`` the three views' images as drawn (the
    values ``image`` indexes the colormap with), ``handles`` the three figures, ``dialog`` the
    controls (None without a GUI), ``shown`` the values the dialog shows, ``pointer`` each
    window's pointer ('crosshair' or 'arrow'), ``ended``, ``ok``. ``on_done(talinfo)`` is called
    once when the tool ends (None for Cancel)."""

    def __init__(self, vol, hdr, talinfo, *, on_done=None, matlab=False):
        vol = np.asarray(vol)
        if vol.ndim == 2:
            vol = vol[:, :, None]
        if vol.ndim != 3:
            raise ValueError(f"(talairach) a 3-D volume is needed, got shape {vol.shape}")
        self.vol = vol.astype(float, copy=False)
        self.hdr = hdr
        self.talinfo_in = talinfo
        self.filename = str(talinfo.filename)
        self.on_done = on_done
        self.matlab = bool(matlab)
        self.dim = tuple(int(d) for d in self.vol.shape)
        self.gamma = GAMMA
        self.pos = [int(mlab.mround(d / 2)) for d in self.dim]
        self.cmap = talairach_colormap()
        self.acpc_slice_coords = None
        self.slice_num = [None, None, None]
        self.points = {n: _point_row(talinfo.get(n) if n in talinfo else None)
                       for n in REF_POINTS}
        self.display_points = 1
        v2v = talinfo.get("vol2view") if "vol2view" in talinfo else None
        self.vol2view = (np.eye(4) if v2v is None or is_empty(v2v)
                         else np.asarray(v2v, dtype=float).reshape(4, 4).copy())
        self.view_vol = vol2view_vol(self.vol, np.linalg.inv(self.vol2view))
        self.pointer = ["crosshair"] * 3
        self.images = [None, None, None]
        self.handles = [None, None, None]
        self.dialog = None
        self.shown = {}
        self.ended = False
        self.ok = None
        self.init = 1
        self._shutdown = False
        self._generation = 0
        self._panels = [None, None, None]

    # -- start --------------------------------------------------------------------------------
    def start(self):
        """initHandler's end: the three views drawn (sagittal, coronal, axial), then the
        controls (initTalairachControls)."""
        old = current_tool()
        if old is not None and old is not self:
            mlr.disp("(talairach) Cancelling the Talairach tool already open")
            old.cancel()
        _CURRENT[0] = self
        self.refresh_display()
        self.open_controls()
        return self

    # -- coordinates --------------------------------------------------------------------------
    def xform_vol2view(self, vol_coords) -> np.ndarray:
        """xformVol2View: ``round(vol2view * [coords 1]')`` -- one point (3 numbers) or N x 3."""
        c = np.asarray(vol_coords, dtype=float)
        if c.size == 3 and c.ndim <= 2 and (c.ndim == 1 or c.shape[0] == 1):
            out = mlab.mround(self.vol2view @ np.append(c.ravel(), 1.0))
            return np.asarray(out[:3], dtype=float)
        c = c.reshape(-1, 3)
        h = np.column_stack([c, np.ones(c.shape[0])])
        return np.asarray(mlab.mround(self.vol2view @ h.T)[:3].T, dtype=float)

    def xform_view2vol(self, view_coords) -> np.ndarray:
        """xformView2Vol: ``round(inv(vol2view) * [coords 1]')`` of one point (its first three
        elements; MATLAB returns the 4x1)."""
        c = np.ravel(np.asarray(view_coords, dtype=float))[:3]
        out = mlab.mround(np.linalg.inv(self.vol2view) @ np.append(c, 1.0))
        return np.asarray(out[:3], dtype=float)

    def _set_pos(self, new):
        """gTalairach.pos = new -- taken into the view volume (MATLAB: an index error at the next
        redraw); a coordinate that is no number keeps its value."""
        out = list(self.pos)
        for i, v in enumerate(np.ravel(np.asarray(new, dtype=float))[:3]):
            if np.isfinite(v):
                out[i] = int(min(max(int(v), 1), self.dim[i]))
        self.pos = out

    # -- ACPC plane ---------------------------------------------------------------------------
    def calc_acpc_slice_coords(self, slice_plane) -> np.ndarray:
        """calcACPCSliceCoords(slicePlane): the volume coordinates (4 x N) of the AC-PC-SAC axis
        -- three lines through AC -- or of a plane through AC (a grid of -dim(1):dim(1)
        squared), turned by the AC-PC and AC-SAC rotations (each getRotMatrix prints its angle).
        None for 'None'."""
        if slice_plane == "None":
            return None
        AC, PC, SAC = (self.points[n] for n in ("AC", "PC", "SAC"))
        ac_offset = np.array([[1, 0, 0, AC[0]], [0, 1, 0, AC[1]], [0, 0, 1, AC[2]],
                              [0, 0, 0, 1.0]])
        line = np.arange(-self.dim[0], self.dim[0] + 1, dtype=float)
        x, y = np.meshgrid(line, line)
        n = x.size
        init = np.vstack([x.ravel(order="F"), y.ravel(order="F"), np.zeros(n), np.ones(n)])
        if slice_plane == "AC-PC-SAC axis":
            z = np.zeros(line.size)
            init = np.vstack([np.concatenate([line, z, z]), np.concatenate([z, line, z]),
                              np.concatenate([z, z, line]), np.ones(3 * line.size)])
            m = None
        elif slice_plane == "AC-PC-SAC axial plane":
            m = None
        elif slice_plane == "AC-PC-SAC coronal plane":
            m = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
        elif slice_plane == "AC-PC-SAC sagittal plane":
            m = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1.0]])
        else:
            raise ValueError(f"(talairach) unknown displayPlane {slice_plane!r}")
        out = (ac_offset @ get_rot_matrix(AC, PC, "xy") @ get_rot_matrix(AC, PC, "yz")
               @ get_rot_matrix(AC, SAC, "xz"))
        if m is not None:
            out = out @ m
        return out @ init

    # -- drawing ------------------------------------------------------------------------------
    def _acpc_view_coords(self):
        if self.acpc_slice_coords is None:
            return np.zeros((1, 3))
        return self.xform_vol2view(np.asarray(self.acpc_slice_coords)[:3].T)

    def disp_volume_slice(self, slice_dim, slice_num, acpc_view_coords=None) -> np.ndarray:
        """dispVolumeSlice(sliceDim, sliceNum) without the drawing: the image of view
        ``slice_dim`` (1 sagittal, 2 coronal, 3 axial) at slice ``slice_num`` of the view volume
        -- ``256 * ((slice-min)/(max-min)).^gamma``, the plane's pixels ``value/2 + 640``, the
        reference points 512 and the current point 1024 (while displayPoints is on), then
        ``flipud(slice')`` -- the values ``image`` maps into :func:`talairach_colormap`."""
        self.slice_num[slice_dim - 1] = slice_num
        other = [d for d in (1, 2, 3) if d != slice_dim]
        k = int(slice_num) - 1
        if slice_dim == 1:
            sl = self.view_vol[k, :, :]
        elif slice_dim == 2:
            sl = self.view_vol[:, k, :]
        else:
            sl = self.view_vol[:, :, k]
        sl = np.array(sl, dtype=float)
        finite = sl[~np.isnan(sl)]
        smax = float(finite.max()) if finite.size else np.nan     # MATLAB's max skips NaN
        smin = float(finite.min()) if finite.size else np.nan
        with np.errstate(invalid="ignore", divide="ignore"):
            sl = (sl - smin) / (smax - smin)
            sl = 256 * (sl ** self.gamma)
        s_min = [1, 1, 1]
        s_max = list(self.dim)
        s_min[slice_dim - 1] = s_max[slice_dim - 1] = slice_num
        s_min, s_max = np.array(s_min, dtype=float), np.array(s_max, dtype=float)
        coords = self._acpc_view_coords() if acpc_view_coords is None else acpc_view_coords
        sel = np.all(coords >= s_min, axis=1) & np.all(coords <= s_max, axis=1)
        if np.any(sel):
            c = coords[sel]
            r = c[:, other[0] - 1].astype(np.intp) - 1
            q = c[:, other[1] - 1].astype(np.intp) - 1
            sl[r, q] = sl[r, q] / 2 + CYAN_OFFSET
        if self.display_points:
            for name in REF_POINTS:
                t = self.xform_vol2view(self.points[name])
                if np.all(t >= s_min) and np.all(t <= s_max):
                    sl[int(t[other[0] - 1]) - 1, int(t[other[1] - 1]) - 1] = YELLOW
            p = np.asarray(self.pos, dtype=float)
            if np.all(p >= s_min) and np.all(p <= s_max):
                sl[int(p[other[0] - 1]) - 1, int(p[other[1] - 1]) - 1] = RED
        return np.flipud(sl.T)

    def refresh_display(self):
        """refreshTalairachDisplay: the three views at the current point, redrawn."""
        coords = self._acpc_view_coords()
        for view in (1, 2, 3):
            self.images[view - 1] = self.disp_volume_slice(view, self.pos[view - 1], coords)
            self._panels[view - 1] = self._panel(view)
        self._draw()

    def _panel(self, view) -> Panel:
        img = self.images[view - 1]
        nrows, ncols = img.shape
        other = [d for d in (1, 2, 3) if d != view]
        image = Image(img, cmap=self.cmap, direct=True,
                      xdata=(0.5 / ncols, 1 - 0.5 / ncols), ydata=(0.5 / nrows, 1 - 0.5 / nrows),
                      n_colors=self.cmap.shape[0])
        xt = auto_ticks(0.5, ncols + 0.5)
        yt = auto_ticks(0.5, nrows + 0.5)
        # set(gca,'YTickLabel',flipud(get(gca,'YTickLabel')));
        # set(gca,'YTick',YLim(2)-fliplr(get(gca,'YTick'))): tick t moves to YLim(2)-t
        ylim2 = nrows + 0.5
        y_pos = [ylim2 - t for t in yt[::-1]]
        return Panel(0, 0, title=f"{self.filename}\n{VIEW_LABELS[view - 1]}",
                     xlabel="xyz"[other[0] - 1], ylabel="xyz"[other[1] - 1], image=image,
                     equal=True,
                     xticks=[(t - 0.5) / ncols for t in xt],
                     xticklabels=[mlab.num2str(t) for t in xt],
                     yticks=[(p - 0.5) / nrows for p in y_pos],
                     yticklabels=[mlab.num2str(t) for t in yt[::-1]],
                     tag=FIGURE_NAMES[view - 1])

    def spec(self, view) -> FigureSpec:
        """View ``view``'s figure (1-3): one panel, the click handler. No title, as MATLAB's."""
        return FigureSpec("", 1, 1, [self._panels[view - 1]],
                          on_click=lambda i, x, y, mods, v=view: self._on_click(v, x, y))

    def view_ticks(self, view) -> dict:
        """What view ``view``'s axes show in MATLAB's units (pixels): its XTick / XTickLabel
        and the flipped YTick / YTickLabel."""
        img = self.images[view - 1]
        nrows, ncols = img.shape
        xt = auto_ticks(0.5, ncols + 0.5)
        yt = auto_ticks(0.5, nrows + 0.5)
        return {"xtick": xt, "xticklabel": [mlab.num2str(t) for t in xt],
                "ytick": [nrows + 0.5 - t for t in yt[::-1]],
                "yticklabel": [mlab.num2str(t) for t in yt[::-1]]}

    def _draw(self):
        if self.ended:
            return
        for view in (1, 2, 3):
            h = self.handles[view - 1]
            spec = self.spec(view)
            if h is None:
                h = mlr.ui.show_figure(spec, name=FIGURE_NAMES[view - 1])
                h.on_close(lambda v=view: self._figure_closed(v))
                self.handles[view - 1] = h
            elif not h.closed:
                h.update(spec)

    # -- mouse --------------------------------------------------------------------------------
    def _on_click(self, view, xn, yn):
        """The window's click (on the unit square the image is drawn on): MATLAB's CurrentPoint
        in pixels, then mouseDownHandler. The tool redraws the views itself."""
        img = self.images[view - 1]
        nrows, ncols = img.shape
        self.mouse_down(view, 0.5 + float(xn) * ncols, 0.5 + float(yn) * nrows)
        return None

    def click(self, view, x, y):
        """A click at MATLAB's CurrentPoint (x = column, y = row of the image as shown) of view
        ``view`` (1-3): :meth:`mouse_down`."""
        return self.mouse_down(view, x, y)

    def mouse_down(self, view, x, y):
        """mouseDownHandler: ``round`` the point; the row counts from the bottom (the slice is
        drawn flipped); inside the image -- strictly below the last row and column, MATLAB's
        test -- the current point moves there (crosshair pointer), outside the pointer becomes an
        arrow; the views are redrawn and the dialog's currentX/Y/Z set to the point clicked (in
        volume coordinates) -- also when the click was refused, as MATLAB does."""
        if self.ended:
            return None
        mouse_x = int(mlab.mround(float(x)))
        mouse_y = int(mlab.mround(float(y)))
        d = self.dim
        if view == 1:
            a = (1, 2, 3)
            mouse_y = d[2] - mouse_y + 1
            px, py, pz = self.pos[0], mouse_x, mouse_y
        elif view == 2:
            a = (2, 1, 3)
            mouse_y = d[2] - mouse_y + 1
            px, py, pz = mouse_x, self.pos[1], mouse_y
        elif view == 3:
            a = (3, 1, 2)
            mouse_y = d[1] - mouse_y + 1
            px, py, pz = mouse_x, mouse_y, self.pos[2]
        else:
            return None
        if 0 < mouse_x < d[a[1] - 1] and 0 < mouse_y < d[a[2] - 1]:
            self.pos[a[1] - 1] = mouse_x
            self.pos[a[2] - 1] = mouse_y
            self.pointer[a[0] - 1] = "crosshair"
        else:
            self.pointer[a[0] - 1] = "arrow"
        self.refresh_display()
        current = self.xform_view2vol([px, py, pz])
        self._params_set({"currentX": float(current[0]), "currentY": float(current[1]),
                          "currentZ": float(current[2])})
        return list(self.pos)

    # -- the controls -------------------------------------------------------------------------
    def params_info(self) -> list:
        """initTalairachControls' paramsInfo."""
        top = ["None", *REF_POINTS]
        rows = [["setPoint", list(top), "Use this point for which talairach coordinate"]]
        for i, a in enumerate("XYZ"):
            rows.append([f"current{a}", float(self.pos[i]), "incdec=[-1 1]",
                         "minmax=[1 %i]" % self.dim[i],
                         f"The current selected point {a.lower()} coordinate"])
        for name in REF_POINTS:
            rows.append([name, self.points[name].reshape(1, 3).copy(), f"Talairach point {name}"])
        rows.append(["displayPlane", list(DISPLAY_PLANES), "Which plane to display"])
        rows.append(["displayPoints", 1, "type=checkbox", "Display point in yellow"])
        rows.append(["straighten", list(STRAIGHTEN), _STRAIGHTEN_HELP])
        rows.append(["showPoint", list(top), "Change to display to show selected point"])
        return rows

    def open_controls(self):
        """mrParamsDialog(paramsInfo, 'Set Talairach Points', [], @talairachControlsHandler, [],
        @endHandler, @cancelHandler): modeless, its one callback :meth:`controls_changed`."""
        from ..core.paramsinfo import defaults_of, parse_params_info
        self._generation += 1
        gen = self._generation
        info = self.params_info()
        self.shown = defaults_of(parse_params_info(info))
        self.dialog = mlr.ui.params_dialog(
            DIALOG_TITLE, info, dict(self.shown),
            callback=lambda p, g=gen: self._dialog_callback(g, p),
            ok_callback=lambda p=None, g=gen: self._dialog_ok(g),
            cancel_callback=lambda g=gen: self._dialog_cancel(g))
        return self.dialog

    def _dialog_callback(self, gen, values):
        if gen == self._generation and not self.ended:
            self.controls_changed(values)

    def _dialog_ok(self, gen):
        if gen == self._generation and not self.ended:
            self.dialog = None
            self.ok_pressed()

    def _dialog_cancel(self, gen):
        if gen == self._generation and not self.ended:
            self.dialog = None
            self.cancel()

    def _params_set(self, values):
        """mrParamsSet(params): the dialog shows ``values`` (no callback runs)."""
        values = {k: v for k, v in dict(values).items() if k in self.shown}
        self.shown.update(values)
        d = self.dialog
        if d is None:
            return
        try:
            d.set_values(values)
        except RuntimeError:             # (the dialog's window is gone)
            self.dialog = None

    def controls_changed(self, values):
        """talairachControlsHandler(params) -- ``values`` the dialog's (all of them, as
        mrParamsGet gives them, or only those that changed): the current point follows
        currentX/Y/Z; 'setPoint' stores it into that point (and goes back to 'None'); the points
        are taken; 'displayPlane' computes the plane; 'displayPoints'; 'showPoint' moves to a
        point (unless one of its coordinates is <= 0); 'straighten' turns the view (each
        straighten starts from the volume itself); the views are redrawn."""
        if self.ended:
            return
        params = dict(self.shown)
        params.update(dict(values))
        self.shown.update(params)
        cx, cy, cz = (float(np.ravel(params[k])[0]) for k in ("currentX", "currentY", "currentZ"))
        current = self.xform_vol2view([cx, cy, cz])
        if np.any(current != np.asarray(self.pos, dtype=float)):
            third = current[1] if self.matlab else current[2]     # MATLAB: pos(3)=currentPos(2)
            self._set_pos([current[0], current[1], third])
        set_point = str(params["setPoint"])
        if set_point != "None":
            p = _point_row(params[set_point]).reshape(1, 3)
            p[0, 0], p[0, 1], p[0, 2] = cx, cy, cz
            params[set_point] = p
            params["setPoint"] = "None"
            self._params_set(params)
        for name in REF_POINTS:
            self.points[name] = _point_row(params[name])
        plane = str(params["displayPlane"])
        self.acpc_slice_coords = (self.calc_acpc_slice_coords(plane) if plane != "None"
                                  else None)
        self.display_points = params["displayPoints"]
        show = str(params["showPoint"])
        if show != "None":
            pt = self.points[show]
            if not np.any(pt <= 0):
                self._set_pos(self.xform_vol2view(pt))
                params["currentX"], params["currentY"], params["currentZ"] = (
                    float(pt[0]), float(pt[1]), float(pt[2]))
            params["showPoint"] = "None"
            self._params_set(params)
        straighten = str(params["straighten"])
        if straighten != "None":
            self._straighten(straighten, params)
            params["straighten"] = "None"
            self._params_set(params)
        self.refresh_display()

    def _straighten(self, how, params):
        """talairachControlsHandler's straighten: vol2view from the AC-PC / AC-SAC rotations
        about the volume's centre (``inv(centerOffset) * inv(rotMatrix) * centerOffset``), the
        view volume warped, the current point taken into the new view."""
        self.vol2view = np.eye(4)
        d = self.dim
        center = np.array([[1, 0, 0, -d[0] / 2], [0, 1, 0, -d[1] / 2], [0, 0, 1, -d[2] / 2],
                           [0, 0, 0, 1.0]])
        AC = self.xform_vol2view(self.points["AC"])
        PC = self.xform_vol2view(self.points["PC"])
        SAC = self.xform_vol2view(self.points["SAC"])
        if how == "AC-PC":
            rot = get_rot_matrix(AC, PC, "xy") @ get_rot_matrix(AC, PC, "yz")
        elif how == "AC-SAC":
            rot = get_rot_matrix(AC, SAC, "xz")
        elif how == "AC-PC-SAC":
            rot = (get_rot_matrix(AC, PC, "xy") @ get_rot_matrix(AC, PC, "yz")
                   @ get_rot_matrix(AC, SAC, "xz"))
        elif how == "Revert to original":
            rot = np.eye(4)
        else:
            raise ValueError(f"(talairach) unknown straighten {how!r}")
        self.vol2view = np.linalg.inv(center) @ np.linalg.inv(rot) @ center
        self.view_vol = vol2view_vol(self.vol, np.linalg.inv(self.vol2view))
        cx, cy, cz = (float(np.ravel(params[k])[0]) for k in ("currentX", "currentY", "currentZ"))
        self._set_pos(self.xform_vol2view([cx, cy, cz]))

    # -- what a user does in the dialog (scripts and tests) -----------------------------------
    def edit(self, **changes):
        """The user changes these fields of the dialog, one after the other (each change runs
        the callback, as MATLAB's buttonHandler does): ``tool.edit(setPoint='AC')``,
        ``tool.edit(currentZ=40)``, ``tool.edit(PC=[88, 60, 70])``."""
        for k, v in changes.items():
            if k not in self.shown:
                raise KeyError(f"(talairach) no field {k!r} in the dialog")
            if k in REF_POINTS:
                v = _point_row(v).reshape(1, 3)
            self.shown[k] = v
            if self.dialog is not None:
                self._params_set({k: v})
            self.controls_changed({k: v})

    def step(self, name, incdec):
        """An arrow of currentX/Y/Z: the value plus ``incdec`` -- nothing when that leaves
        [1, dim] (mrParamsDialog's minmax check puts the old value back and calls nothing)."""
        i = "XYZ".index(name[-1])
        val = float(np.ravel(self.shown[name])[0]) + float(incdec)
        if val < 1 or val > self.dim[i]:
            return
        self.edit(**{name: val})

    # -- the end ------------------------------------------------------------------------------
    def end_handler(self, ok=None):
        """endHandler(ok): the three views closed (once: ``shutdown`` stops the close callbacks
        from coming back here), ``ok`` noted (1 without an argument)."""
        if not self._shutdown:
            self._shutdown = True
            try:
                for i, h in enumerate(self.handles):
                    if h is not None and not h.closed:
                        h.close()
            finally:
                self._shutdown = False
            self.ok = 1 if ok is None else int(ok)
        self.init = 0

    def ok_pressed(self):
        """The dialog's OK (okHandler -> endHandler): the tool ends with the points."""
        self.end_handler()
        self._finish()

    def cancel(self):
        """The dialog's Cancel (cancelHandler -> endHandler(0)) -- here its close button too
        (module docstring): the tool ends with nothing."""
        self.end_handler(0)
        self._finish()

    def _figure_closed(self, view):
        """The user closed view ``view``'s window: MATLAB's DeleteFcn, ``talairach('end',1)`` ->
        endHandler -- the views close, the dialog stays (module docstring). (The closed handle
        is kept, so that no redraw opens the window again.)"""
        if self.ended or self._shutdown:
            return
        self.end_handler()

    def talinfo(self) -> MatStruct:
        """What talairach returns: the talinfo it was given with the points (1x3 rows) and
        ``vol2view``."""
        t = self.talinfo_in.copy(deep=False)
        for name in REF_POINTS:
            t[name] = self.points[name].reshape(1, 3).copy()
        t.vol2view = self.vol2view.copy()
        return t

    def _finish(self):
        if self.ended:
            return
        self.ended = True
        self._generation += 1
        result = self.talinfo() if self.ok else None
        d, self.dialog = self.dialog, None
        if d is not None:
            try:
                d.close()
            except RuntimeError:
                pass
        for h in self.handles:
            if h is not None and not h.closed:
                h.close()
        if _CURRENT[0] is self:
            _CURRENT[0] = None
        self.view_vol = None
        _done(self.on_done, result)

    def close(self):
        """Close the tool as Cancel (a script's way out)."""
        if not self.ended:
            self.cancel()


# ==============================================================================================
# talairach(filename | talinfo)
# ==============================================================================================
def talairach(event, *, on_done=None, matlab=False):
    """``talinfo = talairach(filename)`` / ``talairach(talinfo)``: open the tool on the volume
    (a NIfTI file; talinfo needs its ``filename`` and may hold the points and ``vol2view``).
    Returns the :class:`Talairach` tool (None when it could not start); ``on_done(talinfo)`` is
    called when it ends -- the talinfo with the points and vol2view on OK, None on Cancel (and
    when it could not start)."""
    if isinstance(event, dict):
        event = MatStruct(event)
    if isinstance(event, MatStruct):
        if "filename" not in event:
            mlr.disp("(talairach) Input tal strucutre must have a filename")
            _done(on_done, None)
            return None
        talinfo = event.copy(deep=False)
    elif isinstance(event, (str, os.PathLike)):
        talinfo = MatStruct()
        talinfo.filename = os.fspath(event)
    else:
        raise TypeError(f"(talairach) a file name or a talinfo struct, got {type(event).__name__}")
    return _init_handler(talinfo, on_done, matlab)


def _init_handler(talinfo, on_done, matlab):
    """initHandler: read the header (warn unless an LPI qform), choose a frame of a 4-D volume,
    read it, make the tool and show it."""
    from ..io.mlrimage import disp_header, get_axis_labels, read_nifti_header
    from ..io.nifti import read_nifti
    fname = str(talinfo.filename)
    # (MATLAB adds '.img' when getext(filename, 'nii') is false -- it never is: dead code)
    if not os.path.isfile(fname):
        mlr.disp("(talairach) Could not open file %s" % fname)
        _done(on_done, None)
        return None
    hdr = read_nifti_header(fname)
    if hdr is not None and float(np.ravel(hdr.qform_code)[0]) == 1:
        labels = get_axis_labels(hdr.qform44)
        if labels is not None and labels.orient != "LPI":
            mlr.disp(disp_header())
            mlr.warn("(talairach) !!!! Volume %s is in %s orientation and should be LPI -> see "
                     "mlrImageLoad to reorient volume !!!!" % (fname, labels.orient))
            mlr.disp(disp_header())
        else:
            mlr.disp("(talairach) Volume %s is in LPI orientation" % fname)
    do_mean, subset = False, None
    nvols = int(np.ravel(hdr.dim)[4]) if hdr is not None and np.size(hdr.dim) > 4 else 1
    if nvols > 1:
        info = [["volNum", 0, "incdec=[-1 1]", "round=1", "minmax=[0 %i]" % nvols,
                 "Choose volume number to display (0 for mean)"]]
        params = mlr.ui.params_dialog("Choose volume to use (0 for mean)", info)
        if params is None:
            _done(on_done, None)
            return None
        vol_num = int(np.ravel(params["volNum"])[0])
        if vol_num != 0:
            subset = [None, None, None, vol_num]
        else:
            do_mean = True
    with mlr.ui.wait_cursor():
        vol, vhdr = read_nifti(fname, subset) if subset is not None else read_nifti(fname)
        vol = np.asarray(vol, dtype=float)
        if do_mean and vol.ndim == 4:
            vol = vol.mean(axis=3)
    tool = Talairach(vol, vhdr, talinfo, on_done=on_done, matlab=matlab)
    return tool.start()


# ==============================================================================================
# Talairach > Set Talairach Tranform
# ==============================================================================================
def _present(v) -> bool:
    return v is not None and not is_empty(v)


def set_tal_xform(state, on_done=None, *, matlab=False):
    """setTalXform_Callback: the Talairach tool on the destination volume, initialised from the
    volume base's ``talInfo`` (its filename set to the volume's path), else from its ``vol2tal``
    (:func:`vol2tal_to_points`, ``vol2view`` the identity), else from scratch. On OK:
    ``vol2tal = talPoints * pinv(points)`` (:func:`points_to_vol2tal`) and ``talInfo`` go into
    ``state.vol_base``, the base (isbase, with ``data`` and ``hdr`` emptied) is saved as
    ``<volume without extension>.mat`` and Export Talairach to mrLR4.5 is enabled. Returns the
    tool (None when refused: no volume, or read-only mode); ``on_done(talinfo)`` is called when
    it ends (None on Cancel).

    The points belong to the destination the tool started on. The tool is modeless (MATLAB's
    callback waits in talairach's ``uiwait``, while mrAlign's other callbacks still run), so the
    destination can be replaced while it is open; MATLAB's OK then stores the first volume's
    points in whatever ``ALIGN.volBase`` / ``ALIGN.volumePath`` hold -- the new volume's base and
    .mat. Here an OK after ``state.volume_path`` changed stores and saves nothing
    (:data:`DESTINATION_CHANGED_WARNING`, ``on_done(None)``); the same destination loaded again
    (or its base changed by Set Base Coordinate Frame) takes the points as usual, into the base it
    holds then, as MATLAB. :func:`cancel_current_tool` ends the tool when a destination loads."""
    from ..core.mlrutil import stripext
    if not state.volume_path or state.vol_base is None:
        mlr.warn("(mrAlignGUI) Load a destination volume before setting its Talairach transform")
        _done(on_done, None)
        return None
    destination = str(state.volume_path)
    mat_filename = "%s.mat" % stripext(destination)
    if state.read_only:
        mlr.warn("(mrAlignGUI) Read-only mode: Set Talairach Tranform would save %s -- not done"
                 % mat_filename)
        _done(on_done, None)
        return None

    def finish(talinfo):
        if talinfo is not None:
            if state.vol_base is None or str(state.volume_path) != destination:
                mlr.warn(DESTINATION_CHANGED_WARNING)
                talinfo = None
            else:
                _store_and_save(state, talinfo, mat_filename)
        _done(on_done, talinfo)

    vb = state.vol_base
    if isinstance(vb, dict):
        vb = state.vol_base = MatStruct(vb)
    tal_info = vb.get("talInfo") if isinstance(vb, MatStruct) else None
    vol2tal = vb.get("vol2tal") if isinstance(vb, MatStruct) else None
    if _present(tal_info):
        t = tal_info.copy(deep=False) if isinstance(tal_info, MatStruct) else MatStruct(tal_info)
        t.filename = destination
        return talairach(t, on_done=finish, matlab=matlab)
    if _present(vol2tal):
        t = MatStruct()
        for name, p in vol2tal_to_points(vol2tal).items():
            t[name] = p
        t.filename = destination
        t.vol2view = np.eye(4)
        return talairach(t, on_done=finish, matlab=matlab)
    return talairach(destination, on_done=finish, matlab=matlab)


def _store_and_save(state, talinfo, mat_filename):
    """setTalXform_Callback after OK: vol2tal and talInfo into ALIGN.volBase, the base saved
    (``[tf base] = isbase(ALIGN.volBase); base.data = []; base.hdr = []; save``), Export
    Talairach enabled."""
    from ..core.validate import isbase
    from ..io import matfile
    vb = state.vol_base
    vb = vb.copy(deep=False) if isinstance(vb, MatStruct) else MatStruct(vb)
    vb.vol2tal = points_to_vol2tal(talinfo)
    vb.talInfo = talinfo
    state.vol_base = vb
    _tf, base = isbase(vb)
    base = base.copy(deep=False)
    base.data = None
    base.hdr = None
    if state.read_only:          # (switched on while the tool was open)
        mlr.warn("(mrAlignGUI) Read-only mode: %s not saved" % mat_filename)
    else:
        matfile.savemat(mat_filename, {"base": base})
    state.gui.menu_enabled["exportTal2Session"] = True
