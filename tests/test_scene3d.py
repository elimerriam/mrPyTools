"""plot/scene3d.py: the Qt-free 3-D scene description -- items, the MATLAB camera and its vispy
equivalent, image planes, bounds, handlers."""

import math

import numpy as np
import pytest

from mrpytools.plot import scene3d as S


# ----------------------------------------------------------------------------------------------
# the camera: MATLAB's view(az, el) / camup and vispy's TurntableCamera
# ----------------------------------------------------------------------------------------------
def _matlab_frame(az, el, up):
    """MATLAB's screen frame for view(az, el) with camup(up): (right, up, toward the camera),
    from the View definition (azimuth from -y, counterclockwise; elevation up)."""
    d = S.matlab_view_direction(az, el)
    f = -d
    r = np.cross(f, np.asarray(up, dtype=float))
    r /= np.linalg.norm(r)
    return np.r_[r, np.cross(r, f), d]


def _vispy_rotate(angle, axis):
    """vispy 0.17's util.transforms.rotate (a matrix for row vectors), copied."""
    angle = math.radians(angle)
    x, y, z = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    c, s = math.cos(angle), math.sin(angle)
    cx, cy, cz = (1 - c) * x, (1 - c) * y, (1 - c) * z
    return np.array([[cx * x + c, cy * x - z * s, cz * x + y * s, 0.0],
                     [cx * y + z * s, cy * y + c, cz * y - x * s, 0.0],
                     [cx * z - y * s, cy * z + x * s, cz * z + c, 0.0],
                     [0.0, 0.0, 0.0, 1.0]]).T


def _vispy_frame(azimuth, elevation, up):
    """The camera frame of a vispy 0.17 TurntableCamera (roll 0, orthographic), as its
    _update_camera_pos builds it: the camera's axes (x right, y up, z toward the viewer) mapped
    to the scene by affine_map(camera axes -> right/up/forward) . rotate(elevation, -right) .
    rotate(azimuth, up). Rows of the 3 x 3 part: right, up, toward the camera."""
    upv, forward = {"+z": ((0, 0, 1), (0, 1, 0)), "-z": ((0, 0, -1), (0, 1, 0))}[up]
    upv, forward = np.asarray(upv, float), np.asarray(forward, float)
    right = np.cross(forward, upv)
    a = np.eye(4)
    a[0, :3], a[1, :3], a[2, :3] = right, upv, -forward
    m = a @ _vispy_rotate(elevation, -right) @ _vispy_rotate(azimuth, upv)
    return np.r_[m[0, :3], m[1, :3], m[2, :3]]


VIEWS = [(0, 0, 1), (90, 0, 1), (30, 0, 1), (0, 30, 1), (30, 30, 1), (-45, 60, 1),
         (120, -20, 1), (-170, 89, 1), (0, 90, 1), (45, -90, 1),
         (0, 120, -1), (30, 150, -1), (-60, -120, -1), (10, 91, -1), (10, -91, -1),
         (45, 100, -1), (-170, 135, -1), (77, 180, -1), (5, -180, -1),
         # camup and elevation combinations setViewAngle does not make
         (20, 40, -1), (20, 140, 1), (-100, -150, 1)]


@pytest.mark.parametrize("az,el,upz", VIEWS)
def test_turntable_angles_reproduce_matlabs_view(az, el, upz):
    """vispy's camera set from turntable_angles shows what MATLAB's view(az, el) with
    camup([0 0 upz]) shows: the same right, up and viewing directions."""
    cam = S.Camera(az, el, up=(0, 0, upz))
    va, ve, vu = S.turntable_angles(cam)
    assert -90 <= ve <= 90 and -180 < va <= 180 and vu in ("+z", "-z")
    np.testing.assert_allclose(_vispy_frame(va, ve, vu), _matlab_frame(az, el, (0, 0, upz)),
                               atol=1e-12)


@pytest.mark.parametrize("az,el,upz", VIEWS)
def test_camera_from_turntable_is_the_inverse(az, el, upz):
    va, ve, vu = S.turntable_angles(S.Camera(az, el, up=(0, 0, upz)))
    maz, mel, mup = S.camera_from_turntable(va, ve, vu)
    np.testing.assert_allclose(_matlab_frame(maz, mel, mup), _matlab_frame(az, el, (0, 0, upz)),
                               atol=1e-12)
    if vu == "-z":                      # written as setViewAngle writes it: beyond +-90
        assert abs(mel) >= 90 and mup == (0.0, 0.0, -1.0)


def test_plain_views_are_vispys_angles():
    assert S.turntable_angles(S.Camera(30, 40)) == (30.0, 40.0, "+z")
    assert S.turntable_angles(S.Camera(-91, -91, up=(0, 0, -1)))[2] == "-z"
    assert S.Camera(0, 90).is_top_view and S.Camera(360, 90).is_top_view
    assert not S.Camera(0, 90, interactive=True).is_top_view
    assert not S.Camera(0, 89).is_top_view and not S.Camera(0, 90, up=(0, 0, -1)).is_top_view
    with pytest.raises(ValueError):
        S.Camera(up=(0, 1, 0))
    assert S.Camera(10, 20) == S.Camera(10.0, 20.0)       # value comparison (the window's test)


# ----------------------------------------------------------------------------------------------
# items, planes, bounds
# ----------------------------------------------------------------------------------------------
def test_items_check_their_arrays():
    v = np.zeros((4, 3))
    m = S.Mesh(v, [[0, 1, 2], [1, 2, 3]], colors=np.ones((4, 3)))
    assert m.faces.dtype == np.int64 and m.color == (0.7, 0.7, 0.7)
    with pytest.raises(ValueError):
        S.Mesh(v, [[0, 1, 4]])                     # 0-based: 4 is out of range
    with pytest.raises(ValueError):
        S.Mesh(v, [[0, 1, 2]], colors=np.ones((3, 3)))
    with pytest.raises(ValueError):
        S.Lines(np.zeros((3, 3)), connect="segments")
    with pytest.raises(ValueError):
        S.Points(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        S.ImagePlane(np.zeros((3, 4)))
    with pytest.raises(TypeError):
        S.Scene("x", [object()])
    with pytest.raises(ValueError):
        S.Scene("x", ydir="flipped")
    with pytest.raises(ValueError):
        S.Scene("x", aspect=(1, 0, 1))


def test_plane_transform_corners_and_ray_hits():
    img = np.zeros((10, 20, 3), np.uint8)              # 10 rows, 20 columns
    flat = S.ImagePlane(img)                           # z = 0, at its own coordinates
    np.testing.assert_allclose(S.plane_corners(flat),
                               [[0.5, 0.5, 0], [20.5, 0.5, 0], [20.5, 10.5, 0], [0.5, 10.5, 0]])
    assert S.ray_plane_hit((3, 4, 10), (3, 4, -10), flat) == (3.0, 4.0)
    assert S.ray_plane_hit((30, 4, 10), (30, 4, -10), flat) is None          # off the image
    assert S.ray_plane_hit((3, 4, 10), (5, 4, 10), flat) is None             # along the plane
    # rows going down the y axis (an imagesc shown with YDir reverse), placed in 3-D
    down = S.ImagePlane(img, transform=S.plane_transform(origin=(1, 2, 3), y_axis=(0, -1, 0)))
    x, y = S.ray_plane_hit((8, -4, 0), (8, -4, 10), down)                    # point (8, -4, 3)
    assert (x, y) == pytest.approx((7.0, 6.0))
    oblique = S.ImagePlane(img, transform=S.plane_transform(x_axis=(0, 1, 0), y_axis=(0, 0, 1)))
    assert S.ray_plane_hit((-5, 2, 3), (5, 2, 3), oblique) == pytest.approx((2.0, 3.0))


def test_bounds_follow_the_axis_directions_and_aspect():
    m = S.Mesh([[0, 0, 0], [2, 4, 6], [1, 1, 1]], [[0, 1, 2]])
    p = S.Points([[-1, 10, 0]])
    lo, hi = S.scene_bounds(S.Scene("x", [m, p]))
    np.testing.assert_allclose(lo, [-1, 0, 0])
    np.testing.assert_allclose(hi, [2, 10, 6])
    lo, hi = S.scene_bounds(S.Scene("x", [m, p], xdir="reverse", aspect=(1, 2, 3)))
    np.testing.assert_allclose(lo, [-2, 0, 0])
    np.testing.assert_allclose(hi, [1, 5, 2])
    np.testing.assert_allclose(S.mirror_points(S.Scene("x", ydir="reverse"), [[1, 2, 3]]),
                               [[1, -2, 3]])
    assert S.scene_bounds(S.Scene("empty")) is None
    assert S.item_bounds(S.Points(np.full((2, 3), np.nan))) is None


def test_same_geometry_is_a_colour_only_change():
    v, f = np.zeros((3, 3)), np.array([[0, 1, 2]])
    a = S.Mesh(v, f, colors=np.zeros((3, 3)))
    b = S.Mesh(a.vertices, a.faces, colors=np.ones((3, 3)))
    assert S.same_geometry(a, b)
    assert not S.same_geometry(a, S.Mesh(v.copy(), f, colors=np.ones((3, 3))))
    assert not S.same_geometry(a, S.Mesh(a.vertices, a.faces))           # one colour now
    assert not S.same_geometry(a, S.Points(v))


# ----------------------------------------------------------------------------------------------
# handlers
# ----------------------------------------------------------------------------------------------
def test_dispatch_runs_the_handlers_and_checks_what_they_return():
    got = []
    new = S.Scene("new")

    def click(hit, mods):
        got.append(("click", hit, mods))
        return new
    scene = S.Scene("s", on_click=click, on_move=lambda hit: got.append(("move", hit)),
                    on_key=lambda k: None, on_camera=lambda a, e, u: got.append((a, e, u)))
    assert scene.interactive
    hit = S.Hit(0, vertex=5)
    assert S.dispatch_click(scene, hit, ["shift"]) is new
    assert got[-1] == ("click", hit, frozenset({"shift"}))
    assert S.dispatch_move(scene, None) is None and got[-1] == ("move", None)
    assert S.dispatch_key(scene, "left") is None
    assert S.dispatch_camera(scene, 10, 20, (0, 0, -1)) is None and got[-1] == (10.0, 20.0,
                                                                                (0.0, 0.0, -1.0))
    with pytest.raises(ValueError):
        S.dispatch_key(scene, "")
    with pytest.raises(TypeError):
        S.dispatch_click(scene, (0, 5))                 # not a Hit
    bad = S.Scene("bad", on_key=lambda k: "not a scene")
    with pytest.raises(TypeError):
        S.dispatch_key(bad, "a")
    plain = S.Scene("plain")
    assert not plain.interactive and S.dispatch_click(plain, hit) is None
    assert S.Scene("t", [S.Points(np.zeros((1, 3)), tag="dots")]).item("dots") is not None


# ----------------------------------------------------------------------------------------------
# axis limits, translucency and MATLAB's lighting (renderIn3D, step 4b)
# ----------------------------------------------------------------------------------------------
def test_limits_fit_the_camera_instead_of_the_items():
    """A scene's limits (MATLAB's XLim/YLim/ZLim after axis tight) are what the window fits its
    camera to, mirrored and scaled like the data; None: the items' extent."""
    pts = np.array([[0.0, 0, 0], [1, 2, 3]])
    sc = S.Scene("s", [S.Points(pts)], limits=((-1, 4), (0, 5), (2, 3)), xdir="reverse",
                 aspect=(2, 1, 1))
    assert sc.limits == ((-1.0, 4.0), (0.0, 5.0), (2.0, 3.0))
    lo, hi = S.scene_bounds(sc)
    assert np.allclose(lo, [-2, 0, 2]) and np.allclose(hi, [0.5, 5, 3])
    lo, hi = S.scene_bounds(S.Scene("s", [S.Points(pts)]))
    assert np.allclose(lo, [0, 0, 0]) and np.allclose(hi, [1, 2, 3])
    for bad in (((0, 1), (0, 1)), ((1, 0), (0, 1), (0, 1)), ((0, np.nan), (0, 1), (0, 1))):
        with pytest.raises(ValueError):
            S.Scene("s", [], limits=bad)


def test_a_mesh_with_an_alpha_below_one_is_translucent():
    v = np.eye(3)
    f = np.array([[0, 1, 2]])
    assert not S.Mesh(v, f).translucent
    assert S.Mesh(v, f, alpha=0.5).translucent
    assert not S.Mesh(v, f, colors=np.ones((3, 4))).translucent
    c = np.ones((3, 4))
    c[1, 3] = 0.25
    assert S.Mesh(v, f, colors=c).translucent
    assert not S.Mesh(v, f, colors=np.ones((3, 3))).translucent


def test_camlight_directions_are_matlabs():
    """camlight(az, el): the camera position turned right by az and up by el around the target --
    (0, 0) the headlight, (90, 0) the screen's right, (0, 90) its up; renderIn3D's (90, 45) and
    (-90, -45) are opposite each other."""
    cam = S.Camera(0, 0)                               # looking along +y from -y, z up
    assert np.allclose(S.camlight_direction(cam, 0, 0), [0, -1, 0])
    assert np.allclose(S.camlight_direction(cam, 90, 0), [1, 0, 0])
    assert np.allclose(S.camlight_direction(cam, 0, 90), [0, 0, 1])
    v3 = S.Camera(-37.5, 30)                           # view(3)
    for az, el in ((90, 45), (30, 30), (-90, -45), (0, 0)):
        d = S.camlight_direction(v3, az, el)
        right, up, toward = _matlab_frame(-37.5, 30, (0, 0, 1)).reshape(3, 3)
        a, e = math.radians(az), math.radians(el)
        expect = math.cos(e) * (math.cos(a) * toward + math.sin(a) * right) + math.sin(e) * up
        assert np.allclose(d, expect) and np.isclose(np.linalg.norm(d), 1)
    assert np.allclose(S.camlight_direction(v3, 90, 45), -S.camlight_direction(v3, -90, -45))
    top = S.Camera(30, 90)                             # straight down: up is the screen's up
    assert np.allclose(S.camlight_direction(top, 0, 90),
                       [-math.sin(math.radians(30)), math.cos(math.radians(30)), 0], atol=1e-9)


def test_lit_colors_follow_matlabs_reflectance_model():
    """MATLAB's material parameters in OpenGL's lighting model (Blinn-Phong): ambient * C +
    diffuse * max(0, n.L) * C + specular * max(0, n.H)^exp, H the half vector of the light and
    the view, the normal turned toward the camera first ('reverselit'); alpha kept; clipped."""
    lt = S.Lighting()
    c = np.array([[0.5, 0.25, 1.0]])
    view = np.array([0.0, 0.0, 1.0])
    # light along the normal, the camera along it too: full diffuse and specular
    out = S.lit_colors([[0, 0, 1]], c, view, [[0, 0, 1]], lt)
    assert np.allclose(out, np.clip(0.3 * c + 0.6 * c + 0.9, 0, 1))
    # light grazing (perpendicular to the normal): ambient only
    out = S.lit_colors([[0, 0, 1]], c, view, [[1, 0, 0]], lt)
    assert np.allclose(out, 0.3 * c)
    # the normal turned away from the camera is lit as if it faced it
    assert np.allclose(S.lit_colors([[0, 0, -1]], c, view, [[0, 0, 1]], lt),
                       S.lit_colors([[0, 0, 1]], c, view, [[0, 0, 1]], lt))
    # a light behind the face: ambient only, no highlight
    assert np.allclose(S.lit_colors([[0, 0, 1]], c, view, [[0, 0, -1]], lt), 0.3 * c)
    # 45 degrees: diffuse cos(45); the half vector is 22.5 degrees from the normal: highlight
    # cos(22.5)^10 (the reflection-vector form would give cos(45)^10)
    L = np.array([1.0, 0, 1.0]) / math.sqrt(2)
    out = S.lit_colors([[0, 0, 1]], c, view, [L], lt)
    assert np.allclose(out, np.clip(0.3 * c + 0.6 * math.cos(math.pi / 4) * c
                                    + 0.9 * math.cos(math.pi / 8) ** 10, 0, 1))
    # the reviewer's example: the camera 30 degrees off the mirror direction of the light --
    # n.H = cos(15): 0.9 * 0.71 = +0.64 white (R.V = cos(30): 0.9 * 0.24 = +0.21)
    a15 = math.radians(15)
    V30 = np.array([-math.sin(a15), 0, math.cos(a15)])
    out = S.lit_colors([[0, 0, 1]], np.zeros((1, 3)), V30, [L], S.Lighting(ambient=0, diffuse=0))
    assert np.allclose(out, 0.9 * math.cos(a15) ** 10) and abs(out[0, 0] - 0.636) < 1e-3
    # the highlight's exponent and colour reflectance; two lights add
    lt2 = S.Lighting(ambient=0.5, diffuse=0.0, specular=0.3, exponent=2, color_reflectance=0)
    V = np.array([-1.0, 0, 1.0]) / math.sqrt(2)                 # along the reflection of L
    out = S.lit_colors([[0, 0, 1]], c, V, [L], lt2)
    assert np.allclose(out, 0.5 * c + 0.3 * c)
    out = S.lit_colors([[0, 0, 1]], np.array([[0.1, 0.1, 0.1, 0.4]]), view,
                       [[0, 0, 1], [0, 1, 0]], S.Lighting(specular=0))
    assert np.allclose(out, [[0.09, 0.09, 0.09, 0.4]])
    assert np.allclose(S.lit_colors([[0, 0, 0]], c, view, [[0, 0, 1]], lt), 0.3 * c)


def test_face_and_vertex_normals():
    v = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [2, 0, 0]])
    f = np.array([[0, 1, 2], [0, 3, 1], [0, 1, 4]])        # the last is degenerate
    n = S.face_normals(v, f)
    assert np.allclose(n, [[0, 0, 1], [0, 1, 0], [0, 0, 0]])
    vn = S.vertex_normals(v, f)
    assert np.allclose(vn[2], [0, 0, 1]) and np.allclose(vn[3], [0, 1, 0])
    assert np.allclose(vn[0], np.array([0, 1, 1]) / math.sqrt(2))


def test_a_turned_camera_is_the_one_handlers_build():
    """gui/scenewindow.py records ``Camera(*camera_from_turntable(vispy's angles),
    interactive=True)`` as the last camera after the user turns the view: a handler returning the
    turned view (renderIn3D's camera_turned builds ``Camera(az, el, up, interactive=True)`` from
    the angles on_camera gets) compares equal, so the view stays put; the camera from before the
    turn does not, so a scene asking for it again (a typed angle, a reset) moves the view back."""
    before = S.Camera(0, 0, interactive=True)
    for va, ve, vu in ((10.0, 20.0, "+z"), (-37.5, 80.2, "+z"), (100.0, -30.0, "-z"),
                       (0.0, 0.0, "+z")):
        az, el, up = S.camera_from_turntable(va, ve, vu)
        recorded = S.Camera(az, el, up, interactive=True)
        handler = S.Camera(float(az), float(el), tuple(float(x) for x in up), interactive=True)
        assert recorded == handler
        assert (recorded != before) == ((va, ve, vu) != (0.0, 0.0, "+z"))


# ----------------------------------------------------------------------------------------------
# how the window draws each item (3D Viewer review fixes, 2026-11-25)
# ----------------------------------------------------------------------------------------------
def _quad(y, alpha=1.0, **kw):
    """A square in the x-z plane at ``y`` (faces view(0, 0) and view(180, 0))."""
    v = np.array([[-1.0, y, -1], [1, y, -1], [1, y, 1], [-1, y, 1]])
    c = np.ones((4, 4))
    c[:, 3] = alpha
    return S.Mesh(v, [[0, 1, 2], [0, 2, 3]], colors=c, **kw)


def test_every_item_gets_its_full_draw_state():
    """draw_states: opaque items (meshes, lines, image planes, depth-tested points) at order 0
    writing depth; a translucent mesh after them writing no depth (glDepthMask is global OpenGL
    state: every item sets it, else a translucent mesh's 'off' leaks into later frames); points
    on top last without a depth test; polygon offset only where a mesh asks for it."""
    opaque = _quad(0.0)
    behind = _quad(0.0, polygon_offset=True)
    lines = S.Lines(np.zeros((2, 3)))
    plane = S.ImagePlane(np.zeros((2, 2, 3)))
    dots = S.Points(np.zeros((1, 3)), on_top=False)
    marks = S.Points(np.zeros((1, 3)))
    glass = _quad(0.0, alpha=0.5)
    sc = S.Scene("s", [opaque, behind, lines, plane, dots, marks, glass])
    st = S.draw_states(sc)
    assert [s.order for s in st] == [0.0, 0.0, 0.0, 0.0, 0.0, S.ON_TOP_ORDER,
                                     S.TRANSLUCENT_ORDER]
    assert [s.depth_write for s in st] == [True] * 6 + [False]
    assert [s.depth_test for s in st] == [True] * 5 + [False, True]
    assert [s.polygon_offset for s in st] == [False, True] + [False] * 5
    assert S.DrawState() == S.DrawState(0.0, True, True, False)
    assert not _quad(0.0).polygon_offset                       # off by default


def test_translucent_meshes_are_drawn_back_to_front():
    """Translucent meshes come after the opaque items, ordered among themselves from the farthest
    to the nearest along the view direction (their centres), within [5, 6): seen from -y (view(0,
    0)) the mesh at y = 1 first; seen from +y (view(180, 0)) the other way round; a mirrored axis
    is taken into account (the window draws data times axis_signs)."""
    near, far, opaque = _quad(-1.0, 0.5), _quad(1.0, 0.5), _quad(5.0)
    front = S.Scene("s", [near, opaque, far], camera=S.Camera(0, 0))
    o = [s.order for s in S.draw_states(front)]
    assert o[1] == 0.0 and S.TRANSLUCENT_ORDER <= o[2] < o[0] < S.TRANSLUCENT_ORDER + 1
    back = S.Scene("s", [near, opaque, far], camera=S.Camera(180, 0))
    o = [s.order for s in S.draw_states(back)]
    assert o[0] < o[2]
    assert np.allclose(S.scene_view_direction(back), [0, 1, 0], atol=1e-12)
    # along x, mirrored: seen from +x (view(90, 0)), x = 1 is near -- unless XDir is reversed
    left = S.Mesh(np.array([[-1.0, -1, -1], [-1, 1, -1], [-1, 1, 1]]), [[0, 1, 2]],
                  colors=np.tile([1, 1, 1, 0.5], (3, 1)))
    right = S.Mesh(left.vertices + [2.0, 0, 0], left.faces, colors=left.colors)
    side = S.Scene("s", [left, right], camera=S.Camera(90, 0))
    assert [s.order for s in S.draw_states(side)] == [5.0, 5.5]
    mirrored = S.Scene("s", [left, right], camera=S.Camera(90, 0), xdir="reverse")
    assert [s.order for s in S.draw_states(mirrored)] == [5.5, 5.0]


def test_data_bounds_stay_when_an_axis_is_mirrored():
    """scene_data_bounds is the extent in data coordinates -- the same for XDir normal and
    reverse (the window then keeps its zoom, as MATLAB does) -- while scene_bounds is mirrored."""
    pts = S.Points(np.array([[1.0, 2, 3], [4, 6, 9]]))
    a = S.Scene("s", [pts])
    b = S.Scene("s", [pts], xdir="reverse")
    for lo_hi in (S.scene_data_bounds(a), S.scene_data_bounds(b)):
        assert np.allclose(lo_hi[0], [1, 2, 3]) and np.allclose(lo_hi[1], [4, 6, 9])
    lo, hi = S.scene_bounds(b)
    assert np.allclose(lo, [-4, 2, 3]) and np.allclose(hi, [-1, 6, 9])
    lim = S.Scene("s", [pts], limits=((0, 5), (0, 7), (0, 10)), xdir="reverse")
    assert np.allclose(S.scene_data_bounds(lim)[0], [0, 0, 0])
    assert S.scene_data_bounds(S.Scene("empty")) is None


# ----------------------------------------------------------------------------------------------
# the main window's 3-D views on scenes (2026-11-28): on-top lines, marks toward the viewer,
# visuals kept for new faces or colours
# ----------------------------------------------------------------------------------------------
def test_lines_on_top_are_drawn_last_without_a_depth_test():
    """Lines(on_top=True) -- the surface ROI tool's preview path, which MATLAB draws over the
    patch -- get the on-top state of points (last, no depth test); lines are depth-tested by
    default, as before."""
    mesh = _quad(0.0, polygon_offset=True)
    path = S.Lines(np.zeros((3, 3)), color=(1, 1, 1), width=2, on_top=True)
    edges = S.Lines(np.zeros((2, 3)))
    dots = S.Points(np.zeros((2, 3)), on_top=True)
    st = S.draw_states(S.Scene("s", [mesh, path, edges, dots]))
    assert [s.order for s in st] == [S.OPAQUE_ORDER, S.ON_TOP_ORDER, S.OPAQUE_ORDER,
                                     S.ON_TOP_ORDER]
    assert [s.depth_test for s in st] == [True, False, True, False]
    assert [s.polygon_offset for s in st] == [True, False, False, False]
    assert not edges.on_top and S.Lines(np.zeros((2, 3)), (0, 0, 0), 1.0, "segments", "t").tag == "t"


def test_points_toward_viewer_is_pixels():
    """Points.toward_viewer: how many screen pixels' worth a depth-tested dot is drawn nearer the
    viewer (the window applies plot/mainimage.py toward_viewer); 0 by default; negative or not
    finite is refused."""
    assert S.Points(np.zeros((1, 3))).toward_viewer == 0.0
    p = S.Points(np.zeros((1, 3)), size=12.0, on_top=False, toward_viewer=6)
    assert p.toward_viewer == 6.0 and isinstance(p.toward_viewer, float)
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            S.Points(np.zeros((1, 3)), toward_viewer=bad)


def test_same_vertices_keeps_the_visual_for_new_faces_or_colours():
    """same_vertices: the window keeps a mesh's visual and its vertex positions when the new mesh
    has the very same vertex array (faces re-ordered for a turned view, new colours); it uploads
    the faces only when they differ (same_geometry: the faces are the same array too)."""
    v = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    f = np.array([[0, 1, 2], [1, 3, 2]])
    a = S.Mesh(v, f, colors=np.zeros((4, 3)), alpha=0.5)
    reordered = S.Mesh(a.vertices, f[::-1].copy(), colors=a.colors, alpha=0.5)
    recoloured = S.Mesh(a.vertices, a.faces, colors=np.ones((4, 3)), alpha=0.5)
    assert S.same_vertices(a, reordered) and not S.same_geometry(a, reordered)
    assert S.same_vertices(a, recoloured) and S.same_geometry(a, recoloured)
    assert not S.same_vertices(a, S.Mesh(v.copy(), f, colors=a.colors))      # another array
    assert not S.same_vertices(a, S.Mesh(a.vertices, f))                    # one colour now
    assert not S.same_vertices(a, S.Mesh(a.vertices, f, colors=a.colors, lighting=True))
    assert not S.same_vertices(a, S.Points(v)) and not S.same_vertices(S.Points(v), a)


def test_translucent_order_computes_each_arrays_centre_once():
    """draw_states orders translucent meshes by their centres at every redraw (a turn of the
    camera too); meshes sharing a vertex array -- a surface's ROI patches -- share its centre,
    computed once per array (items are never modified once shown), and a new array with other
    values is ordered by its own."""
    v = np.array([[-1.0, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]])
    f = [[0, 1, 2], [0, 2, 3]]
    patch1 = S.Mesh(v, f[:1], color=(1, 0, 0), alpha=0.4)
    patch2 = S.Mesh(patch1.vertices, f[1:], color=(0, 0, 1), alpha=0.4)
    assert S._centre(patch1) is S._centre(patch2)              # one computation per array
    far = S.Mesh(v + [0.0, 5, 0], f, colors=np.ones((4, 4)) * 0.5)
    st = S.draw_states(S.Scene("s", [patch1, patch2, far], camera=S.Camera(0, 0)))
    assert st[2].order < st[0].order and st[2].order < st[1].order      # far drawn first
    moved = S.Mesh(v + [0.0, -5, 0], f, colors=np.ones((4, 4)) * 0.5)   # (another array)
    st = S.draw_states(S.Scene("s", [patch1, moved], camera=S.Camera(0, 0)))
    assert st[0].order < st[1].order                           # now the patches are farther
