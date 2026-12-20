"""Part 2 of the tutorial -- where an ROI's coordinates live and how they reach other images.
The pictures are the program's own (the image area, as in part 1) and diagrams drawn from the
program's own numbers: the ROI's coordinates, the images' sforms, the voxels its resampling
keeps (diagrams.py). Every number said in the words is measured here and put into them."""
import numpy as np

import diagrams as G
import paint
from mrpytools.core.view import view_get

PART = "PART 2 · COORDINATES"
OVERLAY_ALPHA = 0.72                  # the made-up map's opacity (world.py), for the Alpha slider put back


def _roi(st, name="V1"):
    r = int(view_get(st.v, "roiNum", name))
    return r, view_get(st.v, "roi", r)


def _num(x):
    return ("%g" % float(x))


# ---------------------------------------------------------------------------------------------------
# 8  An ROI is a list of voxels
# ---------------------------------------------------------------------------------------------------
def _struct_card(roi, lit=False):
    """The ROI's fields as the program holds them, in two blocks."""
    c = np.asarray(roi.coords, float)
    n = c.shape[1]
    size, line, pad = 21, 30, 24
    im, d = paint.new_card(1088, 6 * line + 2 * pad + 4)
    KEY, INK, DIM = paint.CODE_KEY, paint.CODE_INK, paint.CODE_DIM

    def row(x, k, key, value, note="", kw=178):
        """A row of the card; returns where its text ends."""
        y = pad + k * line + size * 0.95
        if key:
            paint.draw_text(d, (x, y), key, size, fill=KEY, mono=True)
        w = paint.draw_text(d, (x + kw, y), value, size, fill=INK, mono=True)
        if note:
            w += 16 + paint.draw_text(d, (x + kw + w + 16, y), note, size - 3, fill=DIM)
        return x + kw + w

    x, x2 = pad, 540                            # the two blocks' left edges
    ends = [row(x, 0, "roi.name", "'%s'" % roi.name), row(x, 1, "roi.coords", "4 × %d" % n, "counted from 1")]
    for k, axis in enumerate("xyz"):
        ends.append(row(x, 2 + k, "", " ".join("%3d" % int(q) for q in c[k, :5]) + " …", axis))
    ends.append(row(x, 5, "", " ".join("%3d" % 1 for _ in range(5)) + " …"))
    assert max(ends) <= x2 - 30, ends           # (the first block ends before the second begins)
    if lit:
        d.rounded_rectangle([x2 - 14, pad - 2, x2 - 9, pad + 5 * line + 2], radius=2, fill=paint.ACCENT + (255,))
    vs = np.ravel(np.asarray(roi.voxelSize, float))
    ends = [row(x2, 0, "roi.voxelSize", "[%s]" % " ".join(_num(q) for q in vs), "mm", kw=176)]
    xf = np.asarray(roi.xform, float)
    for k in range(4):
        ends.append(row(x2, 1 + k, "roi.xform" if k == 0 else "", "%2s %2s %2s %7s" % tuple(_num(q) for q in xf[k]),
                        "0-based → mm" if k == 1 else "", kw=176))
    ends.append(row(x2, 5, "roi.createdOnBase", "'%s'" % roi.createdOnBase, kw=236))
    assert max(ends) <= im.size[0] - 16, ends   # (... and the second inside the card)
    return im




def s08_voxels(d):
    st, v = d.st, d.st.v
    r, roi = _roi(st)
    d.wait(0.9)
    d.step(1)
    d.to(60, 96, 0.8)
    d.path([(60, 96), (110, 100), (160, 92), (186, 80), (150, 76), (90, 86), (40, 92)], 2.6)
    d.wait(1.2)
    d.step(2)
    place = (paint.CANVAS_XY[0] + 16, paint.CANVAS_XY[1] + paint.CANVAS[1] - 16 - 232)
    d.card("roi", _struct_card(roi), place)
    d.pointer_shown = False
    d.wait(6.0)
    d.step(3)
    d.card("roi", _struct_card(roi, lit=True), place, seconds=0.05)
    d.wait(6.0)
    d.step(4)
    d.card_off("roi")
    d.menu("Base: volume")                      # (the window's Base popup)
    st.alpha(0.0)                               # (the Alpha slider: the anatomy alone)
    st.show_rois("selected")                    # (ROI > Show > Selected)
    st.base("volume")
    c = np.asarray(roi.coords, float)
    k = int(np.bincount(c[2].astype(int)).argmax())            # the slice that holds most of it
    st.slice(k)
    d.note = "base: volume · slice %d" % k
    d.show(None, 0.6)
    d.dirty()
    d.wait(1.6)
    sel = c[:, c[2] == k]
    x, y = float(sel[0].mean()), 209.0 - float(sel[1].mean())  # (the slice as shown: x across, y up)
    d.pointer_shown = True
    d.to(x, y, 0.8)
    d.wait(0.3)
    d.pinch(4.4, 1.6)
    x0, y0 = st.pos
    d.scroll(560 - x0, 400 - y0, 1.0)
    d.wait(4.2)


# ---------------------------------------------------------------------------------------------------
# 9  Every image has its own grid
# ---------------------------------------------------------------------------------------------------
def _still(d, label, caption):
    """A diagram in place of the image area: no pointer, a caption where the status bar is."""
    d.pointer_shown = False
    d.plate.label = label
    d.caption = caption
    d.note = ""


def s09_grids(d):
    st = d.st
    stages = st.memo["grids"]
    _still(d, "diagram · the head from above, at the volume's slice %d" % st.memo["V1_slice"],
           "The schematic head. The three grids are drawn from the images' own sforms.")
    d.show(stages[0], 0.01)
    d.wait(0.9)
    d.step(1)
    d.wait(5.2)
    d.step(2)
    d.show(stages[1], 0.6)
    d.wait(2.0)
    d.show(stages[2], 0.6)
    d.wait(2.4)
    d.show(stages[3], 0.6)
    d.wait(4.6)
    d.step(3)
    d.show(stages[4], 0.6)
    d.wait(6.8)
    d.step(4)
    d.wait(5.4)


# ---------------------------------------------------------------------------------------------------
# 10  A flat map's pixel is a line through the cortex
# ---------------------------------------------------------------------------------------------------
PROJECT = {"conversionType": "Project through depth", "referenceDepth": 0.5, "minDepth": 0, "depthStep": 0.1,
           "maxDepth": 1, "excludeOtherVoxels": 1}


def s10_depth(d):
    from mrpytools.roi.convert import convert_roi_cortical_depth
    st, v = d.st, d.st.v
    r, _ = _roi(st)
    stages = st.memo["depth"]
    # the image area behind the diagram: the flat map as part 1 left it
    st.zoom(None)
    st.base("flat")
    st.alpha(OVERLAY_ALPHA)
    st.show_rois("all perimeter")
    _still(d, "diagram · the cortex in the volume's slice 89, from above",
           "The schematic head; the voxels marked are the ROI's own coordinates.")
    d.show(stages[0], 0.01)
    d.wait(1.6)
    d.step(1)
    d.show(stages[1], 0.6)
    d.wait(6.0)
    d.step(2)
    d.show(stages[2], 0.6)
    d.wait(6.0)
    d.step(3)
    d.plate.label = "mrLoadRet · image area"
    d.caption = None
    d.note = "base: flat"
    d.show(None, 0.6)
    d.wait(1.4)
    d.menu("Cortical Depth sliders: 0 and 1")
    st.depth(0.0, 1.0)                          # (the window's two Cortical Depth sliders)
    d.dirty()
    d.wait(5.0)
    d.step(4)
    d.menu("ROI", "Convert", "Convert cortical depth")
    d.wait(0.9)
    convert_roi_cortical_depth(v, dict(PROJECT), roi_list=[r])     # (its dialog's defaults; V1 ticked)
    st.refresh()
    d.dirty()
    d.wait(3.6)
    d.menu_off()
    _still(d, "diagram · the cortex in the volume's slice 89, from above",
           "The schematic head; the voxels marked are the ROI's own coordinates.")
    d.show(stages[3], 0.6)
    d.wait(5.0)


# ---------------------------------------------------------------------------------------------------
# 11  Shown on another base
# ---------------------------------------------------------------------------------------------------
def image_xy(st, base_xyz):
    """Where the base's voxel ``base_xyz`` is on the slice shown: image (x, y) -- found from the
    program's own readout of the voxel under a pixel (gui/logic.py mouse_coords)."""
    from mrpytools.gui import logic as L
    rows, cols = st.iv._shape
    A, B = [], []
    for row in np.linspace(1, rows, 6).round().astype(int):
        for col in np.linspace(1, cols, 6).round().astype(int):
            c = L.mouse_coords(st.v, int(row), int(col))
            if c is not None:
                A.append([row, col, 1.0])
                B.append(np.ravel(c["base"])[:3])
    M, *_ = np.linalg.lstsq(np.array(A), np.array(B), rcond=None)       # base = [row, col, 1] @ M
    axes = np.argsort(-(np.abs(M[0]) + np.abs(M[1])))[:2]
    row, col = np.linalg.solve(M[:2, axes].T, np.asarray(base_xyz, float)[axes] - M[2, axes])
    return float(col), float(row)


def _on_base(d, name, magnify, size, seconds=0.7):
    """The base ``name`` at the slice that holds most of V1, magnified about it; returns V1's
    voxels there (the program's getROIBaseCoords)."""
    from mrpytools.render.rois import get_roi_base_coords
    st, v = d.st, d.st.v
    r, _ = _roi(st)
    st.zoom(None)
    st.base(name)
    bc = np.asarray(get_roi_base_coords(v, int(view_get(v, "baseNum", name)), r), float)
    k = int(np.bincount(bc[2].astype(int)).argmax())
    st.slice(k)
    st.zoom(None)
    x, y = image_xy(st, bc[:3, bc[2] == k].mean(axis=1))
    st.move(st.xy(x, y))
    st.pinch(magnify - 1.0)
    px, py = st.pos
    st.wheel(pixels=(0, 0), phase="ScrollBegin")
    st.wheel(pixels=(int(round(560 - px)), int(round(410 - py))), phase="ScrollUpdate")
    st.wheel(pixels=(0, 0), phase="ScrollEnd")
    d.note = "base: %s · %s mm · V1 here: %d voxels" % (name, size, bc.shape[1])
    d.show(None, seconds)
    d.dirty()
    return bc


def s11_resample(d):
    st = d.st
    stages = st.memo["resample"]
    st.zoom(None)
    st.depth(0.5, 0.5)
    st.alpha(0.0)
    st.show_rois("selected")
    d.pointer_shown = False
    _on_base(d, "volume", 4.4, "1", 0.01)
    d.wait(0.8)
    d.step(1)
    d.menu("Base: volume")
    d.wait(2.6)
    d.menu("Base: anatomy")
    _on_base(d, "anatomy", 4.2, "2.5")
    d.wait(3.2)
    d.menu("Base: epi")
    _on_base(d, "epi", 3.05, "3")
    d.wait(3.6)
    d.menu_off()
    d.step(2)
    _still(d, "diagram · V1 in the scan's grid", "The program's own resampling of V1 into the scan's 3 mm grid.")
    d.show(stages[0], 0.6)
    d.wait(2.6)
    d.show(stages[1], 0.6)
    d.wait(5.6)
    d.step(3)
    d.show(stages[2], 0.6)
    d.wait(3.4)
    d.show(stages[3], 0.6)
    d.wait(5.0)
    d.step(4)
    d.wait(5.6)


# ---------------------------------------------------------------------------------------------------
# 12  From an ROI to data
# ---------------------------------------------------------------------------------------------------
def s12_data(d):
    st = d.st
    f = st.memo["facts"]
    d.pointer_shown = False
    d.note = "base: epi · 3 mm · V1 here: %d voxels" % f["n_epi"]
    d.wait(0.9)
    d.step(1)
    d.wait(5.0)
    d.step(2)
    rows = [(">>>", "from mrpytools.io.roitseries import load_roi_tseries", ""),
            (">>>", "roi = load_roi_tseries(v, 'V1')", ""),
            (">>>", "roi.scanCoords.shape", ""),
            ("", "(3, %d)" % f["n_scan"], "the scan's voxels, counted from 1"),
            (">>>", "roi.tSeries.shape", ""),
            ("", "(%d, %d)" % (f["n_scan"], f["frames"]), "voxels × frames")]
    card = paint.table_card(rows, size=22, key_w=62, width=1088)
    d.card("code", card, (paint.CANVAS_XY[0] + 16, paint.CANVAS_XY[1] + paint.CANVAS[1] - 16 - card.size[1]))
    d.wait(6.0)
    for k in (3, 4, 5):
        d.step(k)
        d.wait(4.0)


# ---------------------------------------------------------------------------------------------------
# 13  To remember
# ---------------------------------------------------------------------------------------------------
def s13_remember(d):
    _still(d, "", "")
    d.show(G.keys_sheet(), 0.01)
    d.wait(0.9)
    for k in range(1, 6):
        d.step(k)
        d.wait(3.4)
    d.wait(2.2)


META = {
    "s08_voxels": dict(
        kicker=PART + " · 1 / 6", title="An ROI is a list of voxels",
        steps=["The outline took {pixels} pixels of the flat map",
               "It keeps voxels, not pixels. Each pixel is looked up in the base's voxel grid: {n} voxels here, "
               "in coords",
               "It also keeps the grid: voxelSize and xform, the matrix from (0-based) voxel indices to "
               "millimetres, both copied from the base it was created on",
               "A flat map has no grid of its own: it borrows the volume it was cut from. Here are the same "
               "voxels in that volume"]),
    "s09_grids": dict(
        kicker=PART + " · 2 / 6", title="Every image has its own grid",
        steps=["After alignment every image carries an sform: voxel indices to millimetres in the canonical "
               "volume's frame, which all aligned images share. mrAlign writes it",
               "So one point of cortex has a different address in each image: the grids differ in voxel size, "
               "tilt and position",
               "Chain two sforms to go from one grid to another. For an ROI and a base: base2roi",
               "An ROI stays on its own grid. Drawing on another base is resampled into it; showing it "
               "elsewhere, or reading its data, resamples a copy"]),
    "s10_depth": dict(
        kicker=PART + " · 3 / 6", title="On a flat map, an ROI is one voxel deep",
        steps=["Each pixel of a flat map (each vertex of a surface) is a line through the cortex: from the "
               "white-matter boundary, depth 0, to the pial surface, depth 1",
               "Drawing takes one voxel per pixel, at the depth on display (the middle of a range). Here "
               "0.5: the ROI is one voxel deep",
               "Show all depths at once and it falls apart: a pixel shows an ROI only if at least half of the "
               "depths shown are in it",
               "ROI > Convert > Convert cortical depth (tick the ROI in its second dialog) projects it "
               "through the cortex: V1's {n} voxels become {n_deep}"]),
    "s11_resample": dict(
        kicker=PART + " · 4 / 6", title="On another base: resampled, its volume kept",
        steps=["The same ROI on three bases: {n_deep} voxels of 1 mm, {n_ana} on the 2.5 mm anatomy, {n_epi} "
               "on the 3 mm scan",
               "Each ROI voxel is filled with points, {points} a side. Each point goes through the transform "
               "and into the voxel of the new grid where it lands",
               "The new voxels are ranked by how full they are and the fullest are kept: as many as give the "
               "ROI's volume back: {n_deep} mm³ ÷ 27 mm³ makes {n_epi}",
               "So an ROI neither swells nor shrinks on a coarser grid. What is stored is not touched: this "
               "is worked out for the base on display"]),
    "s12_data": dict(
        kicker=PART + " · 5 / 6", title="From an ROI to its data",
        steps=["load_roi_tseries (MATLAB's loadROITSeries) reads data the same way: the ROI is resampled "
               "into the scan's grid; voxels inside the scan are kept, each once",
               "It returns their coordinates and time series, voxels × frames: {n_scan} by {frames} here. "
               "Voxels with a NaN are dropped unless keep_nan is set",
               "Project a flat-map ROI through depth first: one voxel deep, V1 would get {n_scan_thin} scan "
               "voxels, not {n_scan}",
               "Convert coordinates puts the ROI, or a copy, on another grid. 'Only adopt xform' keeps the "
               "coordinates and takes that grid's matrix and voxel size",
               "A saved ROI carries coords, xform and voxel size: it loads into any session aligned to the "
               "same volume"]),
    "s13_remember": dict(
        kicker=PART + " · 6 / 6", title="To remember",
        steps=["An ROI is a list of voxels on one grid: coords, voxelSize, xform",
               "The grid is that of the base it was created on; a flat map or a surface lends its volume's",
               "Drawn on a flat map it is one voxel deep: project it through depth before reading data",
               "Other bases and scans get a resampled copy: transformed, ranked, its volume kept",
               "Showing an ROI or reading its data never changes what is stored; drawing, Combine, Restrict, "
               "Undo and Convert do"]),
}


def facts(st):
    """The numbers the words of part 2 say, measured on the session as part 1 left it (and the
    diagrams, drawn from the same numbers: st.memo). The projection through depth is done here
    once, for its numbers, and undone (ROI > Undo): scene 10 does it on screen."""
    from mrpytools.core.roi_coords import get_roi_coordinates
    from mrpytools.io.roitseries import load_roi_tseries
    from mrpytools.render.rois import get_roi_base_coords
    from mrpytools.roi import ops
    from mrpytools.roi.convert import convert_roi_cortical_depth
    v = st.v
    r, roi = _roi(st)
    before = np.asarray(roi.coords, float).copy()
    k = int(np.bincount(before[2].astype(int)).argmax())
    f = {"pixels": st.memo["V1_pixels"], "n": int(before.shape[1])}
    st.memo["V1_slice"] = k
    st.memo["grids"], f["address"] = G.grids(st.world, before, k)
    thin, _ = get_roi_coordinates(v, r, 1)                        # the scan's voxels of V1 as drawn
    f["n_scan_thin"] = int(np.asarray(thin).shape[1])
    assert f["n_scan_thin"] == int(round(f["n"] / 27.0))
    convert_roi_cortical_depth(v, dict(PROJECT), roi_list=[r])
    after = np.asarray(view_get(v, "roiCoords", r), float).copy()
    f["n_deep"] = int(after.shape[1])
    st.memo["depth"] = G.depth(st.world, before, after)
    num = {name: int(view_get(v, "baseNum", name)) for name in ("volume", "anatomy", "epi")}
    kept = {name: np.asarray(get_roi_base_coords(v, b, r), float) for name, b in num.items()}
    f["n_ana"], f["n_epi"] = int(kept["anatomy"].shape[1]), int(kept["epi"].shape[1])
    assert kept["volume"].shape[1] == f["n_deep"]
    roi2base = np.linalg.inv(np.asarray(view_get(v, "base2roi", r, num["epi"]), float))
    st.memo["resample"], rf = G.resample(after, roi2base, np.ravel(view_get(v, "roiVoxelSize", r)),
                                         np.ravel(view_get(v, "baseVoxelSize", num["epi"])), kept["epi"])
    f["points"] = rf["points"][0]
    f["resample"] = rf
    sc, _ = get_roi_coordinates(v, r, 1)
    one = load_roi_tseries(v, "V1")
    ts = np.asarray(one.tSeries)
    f["n_scan"], f["frames"] = int(np.asarray(sc).shape[1]), int(ts.shape[1])
    assert ts.shape[0] == f["n_scan"] == np.asarray(one.scanCoords).shape[1]
    assert f["n_epi"] == int(round(f["n_deep"] / 27.0)) and f["n_ana"] == int(round(f["n_deep"] / 15.625))
    assert ops.undo_roi(v)
    assert np.asarray(view_get(v, "roiCoords", r)).shape[1] == f["n"]
    st.memo["facts"] = f
    return f


ORDER = ["s08_voxels", "s09_grids", "s10_depth", "s11_resample", "s12_data", "s13_remember"]
SCENES = {name: globals()[name] for name in ORDER}
