"""Tests for gui/viewport.py: the zoom and pan of a 2-D image without a window."""

import numpy as np
import pytest

from mrpytools.gui.viewport import FIT_MARGIN, ZOOM_FEWEST_PIXELS, ZOOM_STEP, Viewport

# (rows, columns), the pixels' aspect (sx, sy), the canvas' (width, height)
GEOMETRIES = [((60, 80), (1.0, 1.0), (480, 360)), ((168, 54), (1.0, 1.0), (892, 670)),
              ((54, 204), (1.0, 1.0), (892, 670)), ((204, 168), (1.0, 1.0), (892, 670)),
              ((96, 96), (1.0, 1.0), (700, 700)), ((64, 64), (1.25, 1.0), (641, 517)),
              ((168, 204), (1.7, 1.0), (950, 640)), ((361, 361), (1.0, 1.0), (1500, 900))]


def viewport(shape=(60, 80), aspect=(1.0, 1.0), canvas=(480, 360), key=None):
    v = Viewport()
    v.show(shape, aspect, key)
    v.resize(canvas)
    return v


def spans(v):
    """Along x and y: the canvas shows the image's whole extent (and the margins)."""
    r = v.rect()
    return tuple(r[2 + k] >= v.extent[k] + 2 * FIT_MARGIN - 1e-9 for k in (0, 1))


def sound(v):
    """No more of the background in view than there has to be: along an axis the view spans the
    image is in the middle, along the others the view ends at the image's edge and margin at the
    most; the zoom within its limits."""
    assert 1.0 <= v.zoom <= v.zoom_max()
    r = v.rect()
    for k in (0, 1):
        size, lo, view = v.extent[k], r[k], r[2 + k]
        if spans(v)[k]:
            assert lo + view / 2 == pytest.approx(size / 2, abs=1e-9)
        else:
            assert lo >= -FIT_MARGIN - 1e-9 and lo + view <= size + FIT_MARGIN + 1e-9
    assert r[2] / r[3] == pytest.approx(v.canvas[0] / v.canvas[1])      # square screen pixels
    return True


@pytest.mark.parametrize("shape, aspect, canvas", GEOMETRIES)
def test_fitted_is_what_set_range_showed(shape, aspect, canvas):
    """Zoom 1 is the view the image had before it could be zoomed: vispy's
    ``set_range(x=(0, w), y=(0, h), margin=0)`` on a camera of aspect 1 -- the range with 0.1
    around it, in the middle, widened along one axis to the canvas' proportions."""
    v = viewport(shape, aspect, canvas)
    w, h = shape[1] * aspect[0], shape[0] * aspect[1]
    assert v.extent == (w, h) and v.zoom == 1.0 and v.center == (w / 2, h / 2)
    x, y, vw, vh = v.rect()
    unit = max((w + 0.2) / canvas[0], (h + 0.2) / canvas[1])
    assert (vw, vh) == pytest.approx((canvas[0] * unit, canvas[1] * unit))
    assert (x + vw / 2, y + vh / 2) == pytest.approx((w / 2, h / 2))
    assert min(vw - (w + 0.2), vh - (h + 0.2)) == pytest.approx(0, abs=1e-9)    # one axis fits exactly
    assert v.unit() == v.fit_unit() == pytest.approx(unit) and v.room() == pytest.approx((0, 0), abs=1e-9)
    assert not v.pan(50, 30) and not v.fit() and not v.zoom_by(0.5)             # nothing to move or fit
    assert sound(v)


def test_no_canvas_yet():
    v = Viewport()
    assert v.zoom == 1.0 and not v.fit() and v.zoom_max() == 1.0    # (nothing shown yet)
    assert v.show((60, 80)) and v.rect() is None and v.unit() is None and v.scene_xy((1, 1)) is None
    assert v.room() == (0.0, 0.0) and not v.pan(5, 5)
    assert v.zoom_by(2.0, (10, 10)) and v.zoom == 2.0 and v.center == (40.0, 30.0)   # about the middle
    v.resize((480, 360))
    assert sound(v)


@pytest.mark.parametrize("shape, aspect, canvas", GEOMETRIES)
def test_zoom_keeps_the_point_under_the_pointer(shape, aspect, canvas):
    """Once the view shows less than the image both ways -- and until it reaches an edge -- the
    image's point under the pointer stays under it; zooming out as far as it goes gives the
    fitted view back."""
    v = viewport(shape, aspect, canvas)
    fitted = v.rect()
    pos = (0.4 * canvas[0], 0.45 * canvas[1])
    assert v.zoom_by(ZOOM_STEP, pos) and v.zoom == ZOOM_STEP
    assert v.unit() == pytest.approx(v.fit_unit() / ZOOM_STEP)
    while any(spans(v)) and v.zoom_by(ZOOM_STEP, pos):
        pass
    assert not any(spans(v))                                        # (smaller than the image both ways)
    for _ in range(3):
        before = v.scene_xy(pos)
        if not v.zoom_by(ZOOM_STEP, pos):
            break
        assert v.scene_xy(pos) == pytest.approx(before, abs=1e-9) and sound(v)
    before = v.scene_xy(pos)
    assert v.zoom_by(1 / ZOOM_STEP, pos) and v.scene_xy(pos) == pytest.approx(before, abs=1e-9)
    while v.zoom_by(1 / ZOOM_STEP, pos):
        assert sound(v)
    assert v.zoom == 1.0 and v.rect() == pytest.approx(fitted, abs=1e-9)


def test_zoom_limits_and_steps():
    assert (ZOOM_FEWEST_PIXELS, ZOOM_STEP) == (8, 1.25)             # (what the documentation says)
    v = viewport((60, 80))                                          # on a canvas of 480 x 360: the height fits
    assert v.zoom_max() == pytest.approx(60.2 / 8)                  # ... 60 pixels and the margins; 8 are left
    n = 0
    while v.zoom_by(ZOOM_STEP):
        n += 1
    assert v.zoom == v.zoom_max() and n == 10 and not v.zoom_by(1.01)    # 1.25 ** 9 < 7.525 < 1.25 ** 10
    assert v.rect()[2:] == pytest.approx((8.0 * 480 / 360, 8.0))
    assert v.fit() and v.zoom == 1.0 and not v.fit()
    # a notch in and a notch out is the fitted image, exactly (and whatever the rounding)
    assert v.zoom_by(ZOOM_STEP) and v.zoom_by(1 / ZOOM_STEP) and v.zoom == 1.0
    v.zoom = 1.0 + 1e-12
    assert v.zoom_by(1.0) and v.zoom == 1.0
    for bad in (0, -2, float("nan"), float("inf")):
        assert not v.zoom_by(bad) and v.zoom == 1.0
    assert v.zoom_by(1e6) and v.zoom == v.zoom_max() and v.zoom_by(1e-6) and v.zoom == 1.0


@pytest.mark.parametrize("shape, aspect, canvas", GEOMETRIES + [
    ((30, 600), (1.0, 1.0), (892, 670)), ((600, 30), (1.0, 1.0), (892, 670)), ((54, 204), (2.4, 1.0), (892, 670)),
    ((204, 54), (0.6, 1.0), (892, 670)), ((80, 60), (1.0, 1.0), (360, 480)), ((6, 300), (1.0, 1.0), (480, 360))])
def test_the_closest_view_shows_eight_pixels_along_the_canvas_smaller_side(shape, aspect, canvas):
    """Whatever the image's shape and its pixels' aspect: as many across or down, more the other
    way -- so every image with more pixels than that can be moved both ways there."""
    v = viewport(shape, aspect, canvas)
    assert v.zoom_by(1e9) and v.zoom == v.zoom_max() > 1
    x, y, vw, vh = v.rect()
    across, down = vw / aspect[0], vh / aspect[1]                   # the image's pixels in view
    assert min(across, down) == pytest.approx(8.0) and sound(v)
    for k, n in ((0, shape[1]), (1, shape[0])):
        assert (v.room()[k] > 0) == (n > (across, down)[k])


def test_zoom_limit_follows_the_canvas_proportions():
    assert viewport((80, 60), canvas=(360, 480)).zoom_max() == pytest.approx(60.2 / 8)     # columns the smaller side
    assert viewport((60, 80), canvas=(200, 1000)).zoom_max() == pytest.approx(80.2 / 8)    # the width fits there
    assert viewport((60, 80), canvas=(960, 720)).zoom_max() == pytest.approx(60.2 / 8)     # not the canvas' size
    assert viewport((361, 400), canvas=(892, 670)).zoom_max() == pytest.approx(361.2 / 8)
    # an image of fewer pixels than that both ways cannot be zoomed (the blank shown without a base)
    for shape in ((2, 2), (7, 7), (1, 1), (5, 7)):
        v = viewport(shape, canvas=(360, 360))
        assert v.zoom_max() == 1.0 and not v.zoom_by(2.0) and v.zoom == 1.0
    assert viewport((8, 8)).zoom_max() == pytest.approx(8.2 / 8)    # (its margins are in the fitted view)
    assert viewport((5, 300), canvas=(360, 360)).zoom_max() == pytest.approx(300.2 / 8)    # a strip: along it
    # without a canvas: by the image's smaller side
    v = Viewport()
    v.show((60, 80))
    assert v.zoom_max() == 7.5
    v.show((300, 16))
    assert v.zoom_max() == 2.0
    v.show((4, 4))
    assert v.zoom_max() == 1.0
    # a canvas of other proportions takes a zoom beyond its limit back
    v = viewport((60, 80), canvas=(200, 1000))
    v.zoom_by(1e9, (10, 10))
    assert v.zoom == pytest.approx(80.2 / 8)
    v.resize((480, 360))
    assert v.zoom == v.zoom_max() == pytest.approx(60.2 / 8) and sound(v)


def test_no_size_along_one_side_is_no_size():
    v = viewport((60, 80))
    v.zoom_by(2.0)
    for size in ((1, 300), (300, 1), (0, 0)):
        v.resize(size)
        assert v.rect() is None and v.unit() is None and v.room() == (0.0, 0.0)
        assert not v.pan(5, 5) and v.zoom == 2.0                    # zoomed, but nothing to move on
    v.resize((300, 2))
    assert v.rect() is not None


def test_fit_from_a_moved_view_is_the_fitted_view():
    v = viewport((60, 80), canvas=(500, 300))
    fitted = v.rect()
    assert v.zoom_by(5.0, (20, 30)) and v.pan(-300, -200) and v.rect() != fitted
    assert v.fit() and v.rect() == pytest.approx(fitted, abs=1e-9)
    assert v.center == pytest.approx((40.0, 30.0), abs=1e-9)


def test_bad_numbers_leave_a_zoomed_view():
    v = viewport((60, 80))
    v.zoom_by(3.0, (100, 100))
    zoom, centre = v.zoom, v.center
    for bad in (0, -2, float("nan"), float("inf"), float("-inf")):
        assert not v.zoom_by(bad) and not v.zoom_by(bad, (10, 10))
        assert (v.zoom, v.center) == (zoom, centre)
    for bad in (float("nan"), float("inf"), float("-inf")):
        assert not v.pan(bad, 0) and not v.pan(3, bad) and v.center == centre
    assert v.zoom_by(1.5, (float("nan"), 10)) and v.center == pytest.approx(centre)    # (about the middle then)
    assert all(np.isfinite(v.rect()))
    v.show((60, 80), (float("nan"), -1.0))                          # an aspect that is none: square pixels
    assert v.aspect == (1.0, 1.0) and v.extent == (80.0, 60.0)


def test_a_small_step_from_the_fitted_view_is_a_step():
    v = viewport((60, 80))
    assert v.zoom_by(1.0005) and v.zoom == 1.0005                   # (a pinch's small magnification)


def test_a_view_just_wider_than_the_image_keeps_its_margins():
    v = viewport((60, 80), canvas=(480, 360))
    v.zoom_by(v.rect()[2] / 80.1)                # the view 80.1 wide: the image is 80, with its margins 80.2
    assert v.rect()[2] == pytest.approx(80.1)
    assert v.pan(-1000, 0)                       # as far as the margin: the view's right edge at 80.1
    assert v.rect()[0] + v.rect()[2] == pytest.approx(80 + FIT_MARGIN)


def test_zoom_about_the_middle():
    v = viewport((60, 80))
    middle = v.scene_xy((240, 180))
    assert middle == pytest.approx((40, 30))
    assert v.zoom_by(3.0) and v.center == pytest.approx((40, 30))
    assert v.scene_xy((240, 180)) == pytest.approx(middle)
    v.pan(-25, 10)
    c = v.center
    assert v.zoom_by(1.5) and v.center == pytest.approx(c)          # (None: the centre stays)


@pytest.mark.parametrize("shape, aspect, canvas", GEOMETRIES)
def test_pan_goes_as_far_as_the_images_edges(shape, aspect, canvas):
    v = viewport(shape, aspect, canvas)
    v.zoom_by(v.zoom_max())
    w, h = v.extent
    unit, room = v.unit(), v.room()
    for k, size in ((0, w), (1, h)):
        assert room[k] == pytest.approx(max(0.0, (size + 0.2) / unit - canvas[k]))
    c = v.center
    assert v.pan(7, -3) == (max(room) > 0)
    if room[0] > 14 and room[1] > 6:                                # (room both ways, from the middle)
        assert v.center == pytest.approx((c[0] - 7 * unit, c[1] + 3 * unit))
        assert v.scene_xy((107, 47)) == pytest.approx((c[0] - canvas[0] * unit / 2 + 100 * unit,
                                                       c[1] - canvas[1] * unit / 2 + 50 * unit))
    for _ in range(200):                                            # the image to the right and down:
        v.pan(500, 500)                                             # its top left corner comes into view
    assert not v.pan(500, 500) and sound(v)
    x, y, vw, vh = v.rect()
    for k, lo in ((0, x), (1, y)):
        if not spans(v)[k]:
            assert lo == pytest.approx(-FIT_MARGIN)
    for _ in range(200):
        v.pan(-500, -500)
    assert not v.pan(-500, -500) and sound(v)
    x, y, vw, vh = v.rect()
    for k, hi in ((0, x + vw), (1, y + vh)):
        if not spans(v)[k]:
            assert hi == pytest.approx(v.extent[k] + FIT_MARGIN)
    total = (v.rect()[0] - (-FIT_MARGIN)) / unit, (v.rect()[1] - (-FIT_MARGIN)) / unit
    assert total == pytest.approx(v.room(), abs=1e-6)               # room: the whole way, in screen pixels


def test_a_letterboxed_axis_stays_in_the_middle():
    """A wide image on a tall canvas, zoomed a little: across, the view is smaller than the
    image and moves; down, it still shows the image's whole height, which stays in the middle."""
    v = viewport((40, 200), canvas=(300, 600))
    assert v.zoom_by(2.0, (10, 10))
    assert spans(v) == (False, True) and v.room()[1] == 0 and v.room()[0] > 0
    assert v.center[1] == 20.0
    assert v.pan(-40, 500) and v.center[1] == 20.0 and sound(v)
    assert not v.pan(0, 500)
    before = v.scene_xy((150, 300))
    assert v.zoom_by(1.25, (150, 300))                              # the pointer on the middle row: stays
    assert v.scene_xy((150, 300)) == pytest.approx(before)


def test_the_view_stays_for_the_same_image():
    v = viewport((60, 80), key=(1.0, 3))
    v.zoom_by(3.0, (100, 100))
    v.pan(11, -9)
    zoom, centre = v.zoom, v.center
    assert not v.show((60, 80), (1.0, 1.0), (1.0, 3))               # a redraw, another slice, an overlay
    assert (v.zoom, v.center) == (zoom, centre)
    assert v.show((60, 80), (1.0, 1.0), (2.0, 3)) and v.zoom == 1.0 and v.center == (40.0, 30.0)   # another base
    v.zoom_by(2.0)
    assert v.show((60, 80), (1.0, 1.0), (2.0, 1)) and v.zoom == 1.0     # another orientation
    v.zoom_by(2.0)
    assert v.show((80, 60), (1.0, 1.0), (2.0, 1)) and v.zoom == 1.0 and v.center == (30.0, 40.0)   # turned
    v.zoom_by(2.0)
    assert v.show((80, 60), (1.5, 1.0), (2.0, 1)) and v.zoom == 1.0 and v.extent == (90.0, 80.0)   # its aspect
    v.zoom_by(2.0)
    assert not v.show((80, 60), (1.5, 1.0), (2.0, 1)) and v.zoom == 2.0
    assert v.show((2, 2)) and v.zoom == 1.0                         # no key: another image all the same


def test_resize_keeps_zoom_and_centre():
    v = viewport((60, 80))
    v.zoom_by(4.0, (60, 300))
    zoom, centre = v.zoom, v.center
    v.resize((640, 500))
    assert v.zoom == zoom and v.center == centre and sound(v)
    assert v.unit() == pytest.approx(max(80.2 / 640, 60.2 / 500) / 4)
    v.resize((3000, 300))                                           # so wide that the width is all in view:
    assert v.zoom == zoom and v.center[0] == 40.0 and sound(v)      # the image's middle there
    v.resize((1, 1))                                                # (no size: nothing to show, nothing lost)
    assert v.rect() is None and v.zoom == zoom


def test_random_zooms_pans_and_resizes_keep_the_view_sound():
    rng = np.random.default_rng(22)
    for shape, aspect, canvas in GEOMETRIES:
        v = viewport(shape, aspect, canvas)
        for _ in range(400):
            what = rng.integers(6)
            if what == 0:
                v.zoom_by(float(np.exp(rng.normal(0, 0.5))), tuple(rng.uniform(-50, 1.2 * max(canvas), 2)))
            elif what == 1:
                v.zoom_by(float(rng.choice([ZOOM_STEP, 1 / ZOOM_STEP])))
            elif what == 2:
                v.pan(*rng.normal(0, 200, 2))
            elif what == 3:
                v.resize(tuple(rng.uniform(40, 2000, 2)))
            elif what == 4:
                v.show(shape, aspect, None)
            else:
                before = v.center
                assert v.pan(*rng.normal(0, 3, 2)) == (v.center != before)
            assert sound(v)
        while v.zoom_by(0.5):
            pass
        v.resize(canvas)
        w, h = v.extent
        assert v.zoom == 1.0 and v.center == pytest.approx((w / 2, h / 2))
