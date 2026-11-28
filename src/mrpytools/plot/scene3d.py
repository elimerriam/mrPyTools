"""3-D scenes as data: what a MATLAB 3-D figure shows, and what clicks, keys and mouse moves do.

The 3-D counterpart of plot/figure.py. MATLAB code draws surfaces and slices with ``patch``,
``surface``, ``plot3`` and ``image``, and turns them with ``view(az, el)``, ``camup`` and
``rotate3d``. Here a viewer returns a :class:`Scene` instead: a list of items --

* :class:`Mesh`: a triangle mesh (``patch('vertices', v, 'faces', f, ...)``) with one colour per
  vertex (``'FaceVertexCData'`` truecolour with ``'facecolor', 'interp'``) or one colour, an
  alpha (``FaceAlpha``) and optional lighting;
* :class:`Lines`: line strips or segments (``plot3``; an ROI's outline in 3-D);
* :class:`Points`: dots (``plot(x, y, '.')`` / ``plot3``), one colour or one per point;
* :class:`ImagePlane`: an RGB image placed on a plane in 3-D (``imagesc`` of a slice in a 2-D
  view, or a textured slice ``surface(X, Y, Z, C)`` in 3-D);

-- a :class:`Camera` (MATLAB's ``view(az, el)`` and ``camup``), a title (``title(...)``), a
status line, the axes' directions (``XDir`` / ``YDir`` / ``ZDir``) and data aspect (``daspect``),
and optional handlers that turn a click, a key, a mouse move or a turn of the camera by the
user into a new Scene. Every number (coordinates, colours) is computed when the scene is built,
so viewers are tested without Qt; a window only draws (gui/sceneview.py, with vispy: the scene
windows of gui/scenewindow.py and the main window's 3-D views). A scene
is shown with ``mlr.ui.show_scene(scene, name=...)`` (core/ui.py), which returns a handle with
``update(scene)``, ``close()`` and ``on_close(fn)``.

Coordinates are MATLAB's data coordinates; a reversed axis (``ydir='reverse'``, what ``image``
gives an axes) is mirrored by the window, not in the data, and a click reports data coordinates.

Interaction, as plain functions given their state by closure (as in plot/figure.py)::

    def on_click(hit, modifiers):     # hit: a Hit (or None: the background); modifiers as
        return new_scene              #   plot/figure.py MODIFIERS; None: nothing changes
    def on_move(hit):                 # the mouse moved (hit None: over nothing); at most ~30/s
        return new_scene
    def on_key(key):                  # 'left', 'escape', ... or the character (figure.KEYS)
        return new_scene
    def on_camera(azimuth, elevation, up):  # the user turned an interactive camera with the
        return new_scene              #   mouse (MATLAB's rotate3d): MATLAB's view and camup

A window redraws only what changed: items of the new scene that are the very objects it shows
are kept; a :class:`Mesh` whose ``vertices`` are the same array as those of the mesh it replaces
(the one with the same ``tag``; untagged: the one at the same place) keeps its visual and its vertex
positions on the GPU (:func:`same_vertices`): only what differs is uploaded -- new colours (a
surface's colours change on every overlay edit, its geometry rarely; n x 4 floats, 2.25 MB for a
140k-vertex hemisphere) and/or new faces (a translucent mesh's faces re-ordered for a turned
view; :func:`same_geometry` when the faces are the same array too); the camera is moved only
when the new scene's :class:`Camera` differs from the last one (so a user's turn of an
interactive camera stays until the scene asks for another view -- after a turn, the turned view
counts as the last one). An item shown is therefore never modified in place -- build a new one.
Tests call :func:`dispatch_click` / :func:`dispatch_key` / :func:`dispatch_move` /
:func:`dispatch_camera` or the handle's ``click`` / ``key`` / ``move`` / ``camera_moved``.

Transparency and lighting (renderIn3D, plot/render3d.py): a mesh with an alpha below 1 (its
``alpha`` or a per-vertex alpha) is drawn after the opaque items and does not hide the
translucent faces behind it (:attr:`Mesh.translucent`; order its faces back to front for the
blending to be right; translucent meshes themselves are drawn from the farthest to the nearest).
How the window draws each item -- its draw order, depth test, depth writes and polygon offset --
is decided here too (:func:`draw_states`, Qt-free and tested), the window only applies it. A
mesh with ``polygon_offset`` has the lines lying on its faces drawn in front of them (MATLAB draws
a patch's edges over its faces). MATLAB's lighting -- ``lighting phong`` (here per vertex)
with ``camlight`` s and the patches' AmbientStrength, DiffuseStrength, SpecularStrength, ... -- is
computed into the colours when the scene is built, with OpenGL's lighting model (Blinn-Phong):
:class:`Lighting`, :func:`camlight_direction`, :func:`lit_colors`, :func:`face_normals`,
:func:`vertex_normals` (Qt-free and tested; the window draws such a mesh unlit). A scene's
``limits`` are MATLAB's axis limits (``axis tight`` once): the window fits its camera to them
instead of to whatever is shown, so hiding an item does not refit the view, and mirroring an axis
(XDir) keeps the zoom (:func:`scene_data_bounds` stays the same).
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .figure import normalize_modifiers

__all__ = ["Mesh", "Lines", "Points", "ImagePlane", "Camera", "Scene", "Hit", "AXIS_DIRS",
           "MATLAB_FIGURE_COLOR", "matlab_view_direction", "turntable_angles",
           "camera_from_turntable", "plane_transform", "plane_corners", "ray_plane_hit",
           "item_bounds", "scene_bounds", "scene_data_bounds", "axis_signs", "mirror_points",
           "same_geometry", "same_vertices", "dispatch_click", "dispatch_key", "dispatch_move",
           "dispatch_camera",
           "Lighting", "camlight_direction", "lit_colors", "face_normals", "vertex_normals",
           "DrawState", "draw_states", "scene_view_direction", "OPAQUE_ORDER",
           "TRANSLUCENT_ORDER", "ON_TOP_ORDER"]

#: XDir / YDir / ZDir values.
AXIS_DIRS = ("normal", "reverse")
#: MATLAB's default figure colour (R2014b and later): the background of a viewer's window.
MATLAB_FIGURE_COLOR = (0.94, 0.94, 0.94)


def _rgb(c) -> tuple:
    c = tuple(float(x) for x in np.ravel(np.asarray(c, dtype=float))[:4])
    if len(c) not in (3, 4):
        raise ValueError(f"a colour is RGB or RGBA, got {c}")
    return c


def _points(a, what) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError(f"{what}: an n x 3 array of x, y, z, got shape {a.shape}")
    return a


def _colours(c, n, what):
    """Per-vertex colours: None, or an n x 3 (RGB) / n x 4 (RGBA) array of 0-1 values."""
    if c is None:
        return None
    a = np.asarray(c, dtype=float)
    if a.ndim != 2 or a.shape[0] != n or a.shape[1] not in (3, 4):
        raise ValueError(f"{what}: colours are n x 3 or n x 4 with n = {n}, got shape {a.shape}")
    return a


# ----------------------------------------------------------------------------------------------
# items
# ----------------------------------------------------------------------------------------------
@dataclass(eq=False)
class Mesh:
    """A triangle mesh: ``patch('vertices', vertices, 'faces', faces, ...)``.

    * ``vertices``: n x 3 data coordinates; ``faces``: m x 3 vertex indices, **0-based** (MATLAB's
      are 1-based: pass ``tris - 1``).
    * ``colors``: n x 3 (or n x 4, with alpha) per-vertex colours 0-1, interpolated across the
      faces (``'FaceVertexCData'`` truecolour, ``'facecolor', 'interp'``); None: ``color`` for
      the whole mesh.
    * ``alpha``: ``FaceAlpha`` (1 opaque); with n x 4 ``colors`` each vertex's alpha is also
      multiplied in (``'FaceVertexAlphaData'``; renderIn3D's overlay cubes). A mesh with any
      alpha below 1 is :attr:`translucent`.
    * ``lighting``: lit by the window's light; False: unlit, the colours as given (the viewers'
      patches; renderIn3D computes MATLAB's lighting into the colours: :func:`lit_colors`).
    * ``tag``: a name for handlers; ``pickable``: clicks and moves over it report a vertex.
    * ``polygon_offset``: lines lying on its faces are drawn in front of them -- the faces' depth
      is pushed back a hair (OpenGL's polygon offset) -- as MATLAB draws a patch's edges over
      its faces (renderIn3D's opaque ROI faces under their edges, two items here).
    """
    vertices: np.ndarray
    faces: np.ndarray
    colors: Optional[np.ndarray] = None
    color: tuple = (0.7, 0.7, 0.7)
    alpha: float = 1.0
    lighting: bool = False
    tag: str = ""
    pickable: bool = True
    polygon_offset: bool = False

    def __post_init__(self):
        self.vertices = _points(self.vertices, "Mesh vertices")
        f = np.asarray(self.faces)
        if f.ndim != 2 or f.shape[1] != 3:
            raise ValueError(f"Mesh faces: an m x 3 array of 0-based indices, got {f.shape}")
        if f.size and (f.min() < 0 or f.max() >= len(self.vertices)):
            raise ValueError(f"Mesh faces index vertices {int(f.min())}..{int(f.max())} of "
                             f"{len(self.vertices)} (0-based)")
        self.faces = f.astype(np.int64, copy=False)
        self.colors = _colours(self.colors, len(self.vertices), "Mesh colors")
        self.color = _rgb(self.color)

    @property
    def translucent(self) -> bool:
        """True when some of the mesh is see-through: ``alpha`` below 1 or a per-vertex alpha
        (n x 4 ``colors``) below 1. The window draws it after the opaque items, without hiding
        the translucent faces behind it."""
        if float(self.alpha) < 1.0:
            return True
        c = self.colors
        return c is not None and c.shape[1] == 4 and len(c) > 0 and bool(np.nanmin(c[:, 3]) < 1)


@dataclass(eq=False)
class Lines:
    """Lines through ``points`` (n x 3): ``connect`` 'strip' -- one polyline (``plot3``) -- or
    'segments' -- point pairs (0-1, 2-3, ...; an ROI's edges). ``width`` in pixels. ``on_top``:
    drawn over everything, last and without a depth test (the main window's ROI-tool preview on
    a surface, which MATLAB draws over the patch); False: hidden behind nearer surfaces."""
    points: np.ndarray
    color: tuple = (0.0, 0.0, 0.0)
    width: float = 1.0
    connect: str = "strip"
    tag: str = ""
    on_top: bool = False

    def __post_init__(self):
        self.points = _points(self.points, "Lines points")
        if self.connect not in ("strip", "segments"):
            raise ValueError(f"Lines connect: 'strip' or 'segments', got {self.connect!r}")
        if self.connect == "segments" and len(self.points) % 2:
            raise ValueError("Lines with connect='segments' need an even number of points")
        self.color = _rgb(self.color)


@dataclass(eq=False)
class Points:
    """Dots at ``points`` (n x 3): ``plot(x, y, '.')`` / ``plot3``. ``colors`` (n x 3) one per
    point, or ``color`` for all; ``size`` in pixels (MATLAB's '.' with MarkerSize 1 is a dot
    of about 2). ``on_top``: drawn over everything (a 2-D view's marks over its image); False:
    hidden behind nearer surfaces. ``pickable``: moves and clicks report the nearest point.
    ``toward_viewer`` (pixels, for dots that are not on top): each dot is drawn that many screen
    pixels' worth nearer the viewer along its line of sight, so that the surface around the
    vertex it marks does not cut it -- a dot is a flat sprite at its centre's depth -- while the
    far side of the surface still hides it (searchForVoxel's mark: MATLAB's plot3 point;
    plot/mainimage.py toward_viewer). The window places the dots again when its camera moves;
    0: drawn at the points."""
    points: np.ndarray
    colors: Optional[np.ndarray] = None
    color: tuple = (0.0, 0.0, 0.0)
    size: float = 2.0
    on_top: bool = True
    tag: str = ""
    pickable: bool = False
    toward_viewer: float = 0.0

    def __post_init__(self):
        self.points = _points(self.points, "Points points")
        self.colors = _colours(self.colors, len(self.points), "Points colors")
        self.color = _rgb(self.color)
        t = float(self.toward_viewer)
        if not math.isfinite(t) or t < 0:
            raise ValueError(f"Points toward_viewer: pixels, finite and >= 0, got {t}")
        self.toward_viewer = t


@dataclass(eq=False)
class ImagePlane:
    """An image on a plane: ``image`` (rows x cols x 3 RGB, 0-1 floats or uint8; build it with
    plot/figure.py ``image_rgb8``) placed by ``transform``, a 4 x 4 matrix taking MATLAB's image
    axes coordinates -- x = column, y = row, pixel centres at 1..n (the coordinates of
    ``imagesc`` and of figure.Image) -- as ``[x, y, 0, 1]`` to data coordinates
    (:func:`plane_transform`). Pixels are drawn as squares (nearest neighbour). ``pickable``:
    moves and clicks over it report the image coordinates (:class:`Hit` ``x``/``y``).
    ``polygon_offset``: lines lying on the plane are drawn in front of it (the main window's
    multi-axis 3-D panel: ROI lines on the slice planes; gui/mainscene.py)."""
    image: np.ndarray
    transform: np.ndarray = field(default_factory=lambda: np.eye(4))
    tag: str = ""
    pickable: bool = True
    polygon_offset: bool = False

    def __post_init__(self):
        img = np.asarray(self.image)
        if img.ndim != 3 or img.shape[2] not in (3, 4) or img.shape[0] < 1 or img.shape[1] < 1:
            raise ValueError(f"ImagePlane image: rows x cols x 3, got shape {img.shape}")
        self.image = img
        t = np.asarray(self.transform, dtype=float)
        if t.shape != (4, 4):
            raise ValueError(f"ImagePlane transform: 4 x 4, got {t.shape}")
        self.transform = t

    @property
    def shape(self) -> tuple:
        """(rows, cols)."""
        return self.image.shape[:2]


def plane_transform(origin=(0.0, 0.0, 0.0), x_axis=(1.0, 0.0, 0.0), y_axis=(0.0, 1.0, 0.0)):
    """The :class:`ImagePlane` transform that puts image axes coordinates (x, y) at
    ``origin + x * x_axis + y * y_axis``: ``plane_transform()`` is the image in the z = 0 plane at
    its own coordinates; ``plane_transform(y_axis=(0, -1, 0))`` the same with rows going down
    the y axis."""
    t = np.eye(4)
    t[:3, 0] = np.ravel(np.asarray(x_axis, dtype=float))[:3]
    t[:3, 1] = np.ravel(np.asarray(y_axis, dtype=float))[:3]
    t[:3, 2] = np.cross(t[:3, 0], t[:3, 1])
    t[:3, 3] = np.ravel(np.asarray(origin, dtype=float))[:3]
    return t


def plane_corners(plane: ImagePlane) -> np.ndarray:
    """The 4 x 3 data coordinates of the corners of the area the image covers (half a pixel
    beyond the first and last pixel centres, as figure.image_extent)."""
    rows, cols = plane.shape
    uv = np.array([[0.5, 0.5], [cols + 0.5, 0.5], [cols + 0.5, rows + 0.5], [0.5, rows + 0.5]])
    h = np.column_stack([uv, np.zeros(4), np.ones(4)])
    return (plane.transform @ h.T)[:3].T


def ray_plane_hit(p0, p1, plane: ImagePlane):
    """Where the line through data points ``p0`` and ``p1`` (a pointer's ray) meets the plane of
    ``plane``: ``(x, y)`` in the image's axes coordinates if that is on the image (within its
    extent), else None (also when the ray runs along the plane)."""
    t = plane.transform
    o, ex, ey = t[:3, 3], t[:3, 0], t[:3, 1]
    n = np.cross(ex, ey)
    p0 = np.asarray(p0, dtype=float)[:3]
    d = np.asarray(p1, dtype=float)[:3] - p0
    den = float(n @ d)
    if abs(den) < 1e-12 * max(1.0, float(np.linalg.norm(n) * np.linalg.norm(d))):
        return None
    s = float(n @ (o - p0)) / den
    q = p0 + s * d - o
    # solve q = x * ex + y * ey (least squares: exact on the plane)
    m = np.column_stack([ex, ey])
    xy, *_ = np.linalg.lstsq(m, q, rcond=None)
    x, y = float(xy[0]), float(xy[1])
    rows, cols = plane.shape
    if 0.5 <= x <= cols + 0.5 and 0.5 <= y <= rows + 0.5:
        return x, y
    return None


# ----------------------------------------------------------------------------------------------
# the camera
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Camera:
    """MATLAB's ``view(azimuth, elevation)`` and ``camup(up)`` (up is (0, 0, 1) or
    (0, 0, -1): setViewAngle in mrSurfViewer/mrFlatViewer turns it over the top), orthographic
    (MATLAB axes' default Projection; ``camva`` only zooms then). ``interactive``: the user may
    turn it with the mouse and zoom with the wheel (MATLAB's ``rotate3d`` / the figure toolbar),
    which the window reports to the scene's ``on_camera``; otherwise the view stays as given
    (and a 2-D view -- elevation 90 -- fits its contents exactly)."""
    azimuth: float = 0.0
    elevation: float = 0.0
    up: tuple = (0.0, 0.0, 1.0)
    interactive: bool = False

    def __post_init__(self):
        up = tuple(float(x) for x in np.ravel(np.asarray(self.up, dtype=float))[:3])
        if up not in ((0.0, 0.0, 1.0), (0.0, 0.0, -1.0)):
            raise ValueError(f"Camera up: (0, 0, 1) or (0, 0, -1), got {up}")
        object.__setattr__(self, "up", up)
        object.__setattr__(self, "azimuth", float(self.azimuth))
        object.__setattr__(self, "elevation", float(self.elevation))

    @property
    def is_top_view(self) -> bool:
        """A 2-D view: straight down the z axis, x to the right (``view(0, 90)`` with camup
        +z, not interactive)."""
        return (not self.interactive and self.up[2] > 0 and _wrap180(self.azimuth) == 0.0
                and self.elevation == 90.0)


def _wrap180(a) -> float:
    """``a`` in (-180, 180]."""
    a = math.fmod(float(a), 360.0)
    if a > 180.0:
        a -= 360.0
    elif a <= -180.0:
        a += 360.0
    return a + 0.0


def matlab_view_direction(azimuth, elevation) -> np.ndarray:
    """The unit vector from the camera target toward the camera for MATLAB's ``view(az, el)``:
    ``[sin(az) cos(el), -cos(az) cos(el), sin(el)]`` (azimuth measured from the negative y axis,
    counterclockwise seen from above)."""
    a, e = math.radians(float(azimuth)), math.radians(float(elevation))
    return np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])


def turntable_angles(camera: Camera) -> tuple:
    """``(azimuth, elevation, up)`` of a vispy ``TurntableCamera`` showing what MATLAB shows
    for ``camera`` (orthographic, XDir/YDir/ZDir 'normal' -- reversed axes are mirrored in the
    data). With up '+z' vispy's angles are MATLAB's (both measure the azimuth from -y,
    counterclockwise; checked numerically against vispy 0.17's camera matrices). vispy keeps
    the elevation within +-90, so a MATLAB elevation beyond +-90 is first written as the same
    viewpoint seen from the other side (azimuth + 180, elevation 180 - el), and MATLAB's camup
    (0, 0, -1) is vispy's up '-z' with both angles negated."""
    az, el = _wrap180(camera.azimuth), _wrap180(camera.elevation)
    if el > 90.0:
        az, el = _wrap180(az + 180.0), 180.0 - el
    elif el < -90.0:
        az, el = _wrap180(az + 180.0), -180.0 - el
    if camera.up[2] > 0:
        return az, el, "+z"
    return _wrap180(-az), -el + 0.0, "-z"


def camera_from_turntable(azimuth, elevation, up="+z") -> tuple:
    """MATLAB's ``(az, el, camup)`` for a vispy TurntableCamera's angles (the inverse of
    :func:`turntable_angles`): with up '-z' the view is written as setViewAngle writes such a
    view -- the elevation beyond +-90 (180 - e for e >= 0, -180 - e otherwise), the azimuth
    turned by 180."""
    az, el = _wrap180(azimuth), float(elevation)
    if str(up) == "+z":
        return az, el, (0.0, 0.0, 1.0)
    a, e = _wrap180(-az), -el
    if e >= 0:
        return _wrap180(a + 180.0), 180.0 - e, (0.0, 0.0, -1.0)
    return _wrap180(a + 180.0), -180.0 - e, (0.0, 0.0, -1.0)


# ----------------------------------------------------------------------------------------------
# the scene
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Hit:
    """What is under the mouse: ``item`` (index into ``scene.items``) and, for a :class:`Mesh`
    or :class:`Points`, the 0-based ``vertex``; for an :class:`ImagePlane` the image axes
    coordinates ``x`` (column) and ``y`` (row), pixel centres at integers (MATLAB's
    CurrentPoint on an ``imagesc``). ``position``: the data coordinates, when known."""
    item: int
    vertex: Optional[int] = None
    x: Optional[float] = None
    y: Optional[float] = None
    position: Optional[tuple] = None


@dataclass(eq=False)
class Scene:
    """A 3-D figure: ``name`` (the window title, MATLAB's figure 'name'), ``items`` (drawn in
    order), ``camera``, ``title`` (MATLAB's ``title``, shown above the view; '\\n' for several
    lines), ``status`` (a line of text under the view: mrSurfViewer's position readout),
    ``bgcolor`` (the figure colour), ``xdir`` / ``ydir`` / ``zdir`` ('normal' or 'reverse':
    the axes' XDir...), ``aspect`` (MATLAB's ``daspect``: data units per unit of length on each
    axis), ``limits`` (MATLAB's XLim / YLim / ZLim as ``((xmin, xmax), (ymin, ymax), (zmin,
    zmax))`` in data coordinates, or None: the extent of the items -- the window fits its camera
    to them), and the handlers of the module docstring."""
    name: str
    items: list = field(default_factory=list)
    camera: Camera = field(default_factory=Camera)
    title: str = ""
    status: str = ""
    bgcolor: tuple = MATLAB_FIGURE_COLOR
    xdir: str = "normal"
    ydir: str = "normal"
    zdir: str = "normal"
    aspect: tuple = (1.0, 1.0, 1.0)
    on_click: Optional[Callable] = None
    on_key: Optional[Callable] = None
    on_move: Optional[Callable] = None
    on_camera: Optional[Callable] = None
    limits: Optional[tuple] = None

    def __post_init__(self):
        for d in (self.xdir, self.ydir, self.zdir):
            if d not in AXIS_DIRS:
                raise ValueError(f"axis direction: one of {AXIS_DIRS}, got {d!r}")
        a = tuple(float(x) for x in np.ravel(np.asarray(self.aspect, dtype=float)))
        if len(a) != 3 or min(a) <= 0:
            raise ValueError(f"aspect: three positive numbers, got {self.aspect}")
        self.aspect = a
        self.bgcolor = _rgb(self.bgcolor)[:3]
        if self.limits is not None:
            lim = np.asarray(self.limits, dtype=float)
            if lim.shape != (3, 2) or not np.all(np.isfinite(lim)) or np.any(lim[:, 1] < lim[:, 0]):
                raise ValueError(f"limits: ((xmin, xmax), (ymin, ymax), (zmin, zmax)), finite and "
                                 f"increasing, got {self.limits}")
            self.limits = tuple((float(lo), float(hi)) for lo, hi in lim)
        for it in self.items:
            if not isinstance(it, (Mesh, Lines, Points, ImagePlane)):
                raise TypeError(f"a scene item is a Mesh, Lines, Points or ImagePlane, got "
                                f"{type(it).__name__}")

    @property
    def interactive(self) -> bool:
        """True when the scene reacts to clicks, keys, moves or camera turns."""
        return any(f is not None for f in (self.on_click, self.on_key, self.on_move,
                                           self.on_camera))

    def item(self, tag):
        """The (first) item tagged ``tag``, or None."""
        return next((it for it in self.items if getattr(it, "tag", "") == tag), None)


def axis_signs(scene: Scene) -> np.ndarray:
    """(+-1, +-1, +-1): -1 for a reversed axis, divided by the data aspect -- what the window
    multiplies data coordinates by before drawing."""
    s = np.array([-1.0 if d == "reverse" else 1.0 for d in (scene.xdir, scene.ydir, scene.zdir)])
    return s / np.asarray(scene.aspect, dtype=float)


def mirror_points(scene: Scene, points) -> np.ndarray:
    """``points`` (n x 3 data coordinates) as the window draws them (:func:`axis_signs`)."""
    return np.asarray(points, dtype=float) * axis_signs(scene)


def item_bounds(item):
    """``(lo, hi)``: the item's bounding box in data coordinates (3-vectors), or None when it
    has no finite point."""
    if isinstance(item, ImagePlane):
        pts = plane_corners(item)
    elif isinstance(item, Mesh):
        pts = item.vertices
    else:
        pts = item.points
    pts = np.asarray(pts, dtype=float)
    pts = pts[np.all(np.isfinite(pts), axis=1)] if pts.size else pts
    if not pts.size:
        return None
    return pts.min(axis=0), pts.max(axis=0)


def scene_data_bounds(scene: Scene):
    """``(lo, hi)`` of everything in the scene -- or its ``limits`` when it has them -- in data
    coordinates (not mirrored), or None for an empty scene. When only the axes' directions
    change (MATLAB's Reverse X Axis) this stays, and the window keeps its zoom."""
    if scene.limits is not None:
        lim = np.asarray(scene.limits, dtype=float)
        return lim[:, 0].copy(), lim[:, 1].copy()
    boxes = [b for b in (item_bounds(it) for it in scene.items) if b is not None]
    if not boxes:
        return None
    return (np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0))


def scene_bounds(scene: Scene):
    """``(lo, hi)`` of everything in the scene -- or of its ``limits`` when it has them -- in the
    window's (mirrored) coordinates, or None for an empty scene."""
    box = scene_data_bounds(scene)
    if box is None:
        return None
    s = axis_signs(scene)
    c = np.vstack([box[0] * s, box[1] * s])
    return c.min(axis=0), c.max(axis=0)


def same_geometry(old, new) -> bool:
    """True when ``new`` can be shown by recolouring ``old``: two meshes with the very same
    ``vertices`` and ``faces`` arrays, both coloured per vertex or both in one colour, lit
    alike."""
    return same_vertices(old, new) and old.faces is new.faces


def same_vertices(old, new) -> bool:
    """True when ``new`` can be shown by keeping the visual of ``old`` and its vertex positions:
    two meshes with the very same ``vertices`` array, both coloured per vertex or both in one
    colour, lit alike -- their faces and colours may differ (a translucent mesh whose faces were
    re-ordered for a turned view, a recolour): the window uploads only those
    (:func:`same_geometry`: the faces are the same array too, a recolour at most)."""
    return (isinstance(old, Mesh) and isinstance(new, Mesh) and old.vertices is new.vertices
            and (old.colors is None) == (new.colors is None)
            and old.lighting == new.lighting)


# ----------------------------------------------------------------------------------------------
# how the window draws each item (OpenGL state), decided without Qt
# ----------------------------------------------------------------------------------------------
#: Draw orders: opaque items first, then the translucent meshes (from the farthest to the
#: nearest, within [TRANSLUCENT_ORDER, TRANSLUCENT_ORDER + 1)), the points drawn on top last.
OPAQUE_ORDER = 0.0
TRANSLUCENT_ORDER = 5.0
ON_TOP_ORDER = 10.0


@dataclass(frozen=True)
class DrawState:
    """How the window draws one item (gui/sceneview.py applies it as the visual's OpenGL
    state): ``order`` (items are drawn in increasing order), ``depth_test``, ``depth_write``
    (glDepthMask; off for a translucent mesh, so that its faces neither hide each other nor what
    is drawn after it) and ``polygon_offset`` (glPolygonOffset fill: the faces pushed back a
    hair, so that lines lying on them are drawn in front). Every item gets every setting:
    OpenGL keeps such state until something sets it again, so an item that left it out would
    inherit the previous item's (a translucent mesh's depth writes off made later frames keep
    their old depth)."""
    order: float = OPAQUE_ORDER
    depth_test: bool = True
    depth_write: bool = True
    polygon_offset: bool = False


def scene_view_direction(scene: Scene) -> np.ndarray:
    """The unit direction from the target toward the camera in the window's coordinates (data
    times :func:`axis_signs`): MATLAB's view direction of the scene's camera (camup only rolls
    the picture)."""
    return matlab_view_direction(scene.camera.azimuth, scene.camera.elevation)


#: the centres draw_states has computed, per point array: id -> (weak reference, centre). Items
#: are never modified once shown (module docstring), so an array's centre stays; translucent
#: meshes share their surface's vertex array (the main window's ROI patches: 140k vertices each),
#: and the order is needed at every redraw, a turn of the camera included
_CENTRES: dict = {}
_CENTRES_LIMIT = 32


def _centre(item) -> np.ndarray:
    pts = item.vertices if isinstance(item, Mesh) else getattr(item, "points", None)
    if pts is None:
        return np.zeros(3)
    hit = _CENTRES.get(id(pts))
    if hit is not None and hit[0]() is pts:
        return hit[1]
    p = np.asarray(pts, dtype=float)
    p = p[np.all(np.isfinite(p), axis=1)] if p.size else p
    centre = p.mean(axis=0) if len(p) else np.zeros(3)
    try:
        ref = weakref.ref(pts)
    except TypeError:                                   # (not an ndarray: not kept)
        return centre
    while len(_CENTRES) >= _CENTRES_LIMIT:
        _CENTRES.pop(next(iter(_CENTRES)))
    _CENTRES[id(pts)] = (ref, centre)
    return centre


def draw_states(scene: Scene) -> list:
    """The :class:`DrawState` of each item of ``scene``, in order: opaque items (meshes, lines,
    image planes, depth-tested points) at :data:`OPAQUE_ORDER`, writing depth; translucent meshes
    (:attr:`Mesh.translucent`) after them without writing depth, ordered back to front among
    themselves by their centre's distance along the view direction (each mesh is drawn whole:
    the scene orders its faces; two translucent meshes that interpenetrate blend in one order
    only); points and lines drawn on top (``on_top``) last, without a depth test.
    ``polygon_offset`` as the mesh asks."""
    states, translucent = [], []
    for i, it in enumerate(scene.items):
        if isinstance(it, Mesh) and it.translucent:
            translucent.append(i)
            states.append(None)
        elif isinstance(it, (Points, Lines)) and it.on_top:
            states.append(DrawState(ON_TOP_ORDER, depth_test=False))
        else:
            offset = isinstance(it, (Mesh, ImagePlane)) and bool(it.polygon_offset)
            states.append(DrawState(OPAQUE_ORDER, polygon_offset=offset))
    if translucent:
        view = scene_view_direction(scene)
        signs = axis_signs(scene)
        depth = np.array([float((_centre(scene.items[i]) * signs) @ view) for i in translucent])
        for rank, k in enumerate(np.argsort(depth, kind="stable")):
            i = translucent[int(k)]
            states[i] = DrawState(TRANSLUCENT_ORDER + rank / len(translucent), depth_write=False,
                                  polygon_offset=bool(scene.items[i].polygon_offset))
    return states


# ----------------------------------------------------------------------------------------------
# MATLAB's lighting, computed into the colours
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Lighting:
    """The reflectance of a lit MATLAB patch or surface: ``AmbientStrength`` (0.3),
    ``DiffuseStrength`` (0.6), ``SpecularStrength`` (0.9), ``SpecularExponent`` (10),
    ``SpecularColorReflectance`` (1: highlights in the light's colour, white), with
    ``BackFaceLighting`` 'reverselit' (a face turned away from the camera is lit as if it faced
    it) -- MATLAB's defaults, used with OpenGL's lighting model (:func:`lit_colors`).
    renderIn3D's overlay cubes: ``Lighting(ambient=0.5, specular=0.3)``."""
    ambient: float = 0.3
    diffuse: float = 0.6
    specular: float = 0.9
    exponent: float = 10.0
    color_reflectance: float = 1.0


def _unit(v):
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def camlight_direction(camera: Camera, azimuth, elevation) -> np.ndarray:
    """The unit direction (in the window's coordinates: data times :func:`axis_signs`) toward a
    light MATLAB's ``camlight(azimuth, elevation)`` makes for the view ``camera``: the camera's
    position turned by ``azimuth`` to its right and ``elevation`` up around the target --
    ``camlight(0, 0)`` is a headlight, ``camlight(90, 45)`` right of the view and above it
    (renderIn3D's two lights: (90, 45) and (-90, -45), opposite each other). MATLAB's light is
    then fixed in the axes (a later turn of the view does not move it) and 'local' at the
    camera's distance, many times the scene's size: taken here as directional."""
    v = matlab_view_direction(camera.azimuth, camera.elevation)
    up = np.asarray(camera.up, dtype=float)
    u = up - (up @ v) * v
    if np.linalg.norm(u) < 1e-9:                    # looking along the up vector
        a = math.radians(camera.azimuth)
        u = np.array([-math.sin(a), math.cos(a), 0.0]) * (1.0 if up[2] > 0 else -1.0) \
            * (1.0 if v[2] > 0 else -1.0)
    u = _unit(u)
    r = np.cross(u, v)                              # the screen's right
    a, e = math.radians(float(azimuth)), math.radians(float(elevation))
    return _unit(math.cos(e) * (math.cos(a) * v + math.sin(a) * r) + math.sin(e) * u)


def face_normals(points, faces) -> np.ndarray:
    """Unit normals of triangles (m x 3 vertex indices into the n x 3 ``points``), zero for a
    degenerate one."""
    p = np.asarray(points, dtype=float)
    f = np.asarray(faces, dtype=np.int64)
    n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    return np.divide(n, norm, out=np.zeros_like(n), where=norm > 0)


def vertex_normals(points, faces) -> np.ndarray:
    """Unit vertex normals: at each vertex the sum of the (area-weighted) normals of its
    triangles, as MATLAB's VertexNormals for a mesh lit with interpolated normals."""
    p = np.asarray(points, dtype=float)
    f = np.asarray(faces, dtype=np.int64)
    n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    acc = np.zeros_like(p)
    for k in range(3):
        np.add.at(acc, f[:, k], n)
    norm = np.linalg.norm(acc, axis=1, keepdims=True)
    return np.divide(acc, norm, out=np.zeros_like(acc), where=norm > 0)


def lit_colors(normals, colors, view_dir, lights, lighting: Lighting = Lighting()) -> np.ndarray:
    """The lit colour of surface elements (vertices, or faces whose vertices are their own) with
    unit ``normals`` (k x 3, window coordinates; zero for none) and colours ``colors`` (k x 3
    RGB, or k x 4: the alpha is kept as it is) seen from ``view_dir`` (the unit direction toward
    the camera: :func:`matlab_view_direction`) under white directional ``lights`` (unit
    directions toward each light: :func:`camlight_direction`), with a MATLAB patch's material
    parameters (:class:`Lighting`) in OpenGL's classic lighting model -- Blinn-Phong, the
    highlight from the half vector, as in the OpenGL renderer renderIn3D asks for::

        ambient * C + sum_i (diffuse * max(0, n.L_i) * C
                             + specular * max(0, n.H_i)^exponent * S)     (n.L_i > 0 only)

    with ``H_i = (L_i + V) / |L_i + V|``, ``S`` the highlight colour (``color_reflectance`` *
    white + (1 - ``color_reflectance``) * C) and ``n`` turned toward the camera first
    ('reverselit'); clipped to 0-1. (The reflection-vector form ``max(0, R_i.V)^exponent`` gives
    much smaller highlights for the same exponent: 30 degrees off the mirror direction it is
    0.24 where the half vector gives 0.71.) Not compared with MATLAB's pixels. A new k x 3 (or
    k x 4) array."""
    c = np.asarray(colors, dtype=float)
    rgb = c[:, :3]
    n = np.asarray(normals, dtype=float).reshape(-1, 3)
    v = _unit(np.ravel(np.asarray(view_dir, dtype=float))[:3])
    side = n @ v
    n = n * np.where(side < 0, -1.0, 1.0)[:, None]
    diffuse = np.zeros(len(n))
    spec = np.zeros(len(n))
    for light in lights:
        L = _unit(np.ravel(np.asarray(light, dtype=float))[:3])
        nl = n @ L
        lit = nl > 0
        diffuse += np.where(lit, nl, 0.0)
        if lighting.specular:
            h = _unit(L + v)                     # (zero when the light faces the camera: unlit)
            nh = np.clip(n @ h, 0.0, None)
            spec += np.where(lit, nh ** float(lighting.exponent), 0.0)
    highlight = lighting.color_reflectance + (1.0 - lighting.color_reflectance) * rgb
    out = (lighting.ambient * rgb + lighting.diffuse * diffuse[:, None] * rgb
           + lighting.specular * spec[:, None] * highlight)
    out = np.clip(np.nan_to_num(out), 0.0, 1.0)
    if c.shape[1] == 4:
        out = np.column_stack([out, c[:, 3]])
    return out


# ----------------------------------------------------------------------------------------------
# interaction
# ----------------------------------------------------------------------------------------------
def _checked(scene, result, what):
    if result is not None and not isinstance(result, Scene):
        raise TypeError(f"({scene.name} {what}) a handler returns a Scene or None, got "
                        f"{type(result).__name__}")
    return result


def _hit(hit):
    if hit is None or isinstance(hit, Hit):
        return hit
    raise TypeError(f"a hit is a scene3d.Hit or None, got {type(hit).__name__}")


def dispatch_click(scene: Scene, hit, modifiers=()):
    """Call ``scene.on_click(hit, modifiers)``: the new Scene, or None."""
    if scene is None or scene.on_click is None:
        return None
    return _checked(scene, scene.on_click(_hit(hit), normalize_modifiers(modifiers)), "on_click")


def dispatch_move(scene: Scene, hit):
    """Call ``scene.on_move(hit)``: the new Scene, or None."""
    if scene is None or scene.on_move is None:
        return None
    return _checked(scene, scene.on_move(_hit(hit)), "on_move")


def dispatch_key(scene: Scene, key: str):
    """Call ``scene.on_key(key)``: the new Scene, or None."""
    if scene is None or scene.on_key is None:
        return None
    if not isinstance(key, str) or not key:
        raise ValueError(f"a key is a non-empty string, got {key!r}")
    return _checked(scene, scene.on_key(key), "on_key")


def dispatch_camera(scene: Scene, azimuth, elevation, up=(0.0, 0.0, 1.0)):
    """Call ``scene.on_camera(azimuth, elevation, up)`` (MATLAB's view and camup after the
    user turned the camera): the new Scene, or None."""
    if scene is None or scene.on_camera is None:
        return None
    up = tuple(float(x) for x in np.ravel(np.asarray(up, dtype=float))[:3])
    return _checked(scene, scene.on_camera(float(azimuth), float(elevation), up), "on_camera")
