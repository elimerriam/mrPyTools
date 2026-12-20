# Tutorial 8: Regions of interest: drawing them, and where their coordinates live

A region of interest (ROI) is a set of voxels you name: the voxels a pRF fit is restricted to,
the voxels whose time series you average, a visual area you outlined on a flat map.
[Tutorial 7](07_prf.md) drew one polygon. This tutorial goes through the new drawing tools, and
then through the question that decides whether an ROI means the same thing everywhere: where its
coordinates live, and how they reach the other images of a session.

- **Part 1, drawing (steps 1 to 7):** a polygon whose corners can still be moved, zoom and pan,
  closing and moving an outline, tracing freehand, the brush and its eraser, drawing next to
  ROIs that are already there, and moving a boundary point on a surface.
- **Part 2, coordinates:** what an ROI stores, why every image has a grid of its own, why an ROI
  drawn on a flat map is one voxel deep, what happens when it is shown on another base, and how
  its data are read. A short script shows the numbers.

**There is a film of this tutorial**, seven minutes, without sound, in the same order as the
text. The repository holds its words and layout (the folder `docs/tutorials/08_rois_video`, a
[HyperFrames](https://github.com/heygen-com/hyperframes) project) but not its footage, 65 MB of
video that `tools/roi_tutorial` makes; that folder's `README.md` says how the footage is made
and the film rendered. The text does not need the film: it has the details a film has no room
for. Allow half an hour.

## Before you start

You need a session with a base anatomy loaded ([tutorials 1](01_new_session.md) to
[3](03_alignment.md)). Use your own session and names where the examples say
`~/data/s012320261204`. Steps 1 to 6 work on any 2-D image: a slice of a volume or a flat map.
Step 7 and one section of part 2 need a surface or a flat map of your subject; where you have
none yet, read them and come back later: importing a subject's surfaces and making flat maps is
the subject of a later tutorial. Open the session:

```sh
mrpytools gui ~/data/s012320261204
```

Every drawing tool is in the ROI menu three times. **ROI > Create** asks for a name and a colour
and starts a new ROI; **ROI > Add** adds to the selected ROI; **ROI > Subtract** takes away from
it. Rectangle, Line, Single Voxels and Contiguous Voxels are mrTools' own tools, unchanged (a
line's points are edited as a polygon's corners are); this tutorial is about the others. While a
tool is at work the status bar at the bottom of the window says what clicks and keys do; its
right end counts the pixels the tool would take.

> **If you know MATLAB mrTools:** part 1 is new in mrPyTools. MATLAB's drawROI takes a polygon's
> points with getpts: a point is fixed once it is clicked, and the window has no zoom. Here a
> click still does what getpts does, and a drag edits. Freehand, Brush, Draw Around Other ROIs and
> the M key on surfaces have no MATLAB counterpart. Part 2 is mrTools' own logic: xformROIcoords,
> getROICoordinates, convertROICorticalDepth and loadROITSeries give MATLAB's voxels, except
> where mrPyTools fixes a MATLAB error (docs/differences/menus.md, "ROI > Convert and Show > Set
> Group"). One fix matters here: in MATLAB, Undo after Project through depth leaves an empty
> ROI, so save the ROI before you convert it there.

## Step 1: a polygon whose corners are handles

Choose **ROI > Create > Polygon**, name the ROI, and click the corners of an outline. Until you
accept it, nothing is fixed:

- **Drag a corner** to move it. A press within 6 screen pixels of a corner takes hold of it; the
  pointer shows a hand there.
- **Drag an edge** to pull a new corner out of it, where you pressed.
- **Backspace** (the delete key of a Mac's keyboard) removes the corner under the pointer; with
  no corner under the pointer it removes the last one.
- The pixels the outline would take are **tinted** in the colour the selected ROI is drawn in
  (yellow, unless the selectedROIColor preference says otherwise: not the colour you gave the
  ROI), and the status bar counts them. **F** hides the tint and shows it again.
- **Return** applies the outline to the ROI; Esc cancels. (With the default roiPolygonMethod
  preference a double-click or a right-click finishes too, after adding a last corner where it
  is made.)

A click is still a click: it adds a corner at the end of the outline. Only a drag, 5 screen
pixels or more, edits. Do not press Return yet if you want to try steps 2 and 3 on this outline;
or start another one for them with **ROI > Add > Polygon**.

## Step 2: zoom in, and move the image

A border is easier to follow on a larger image, and you can zoom at any moment, also half-way
through an outline:

- **A pinch** on the trackpad zooms about the pointer. So does a scroll with Command held, and
  the wheel of a mouse.
- **A two-finger scroll** moves the zoomed image. So does a drag with **Space** held, or with
  the middle button.
- **View > Zoom In**, **View > Zoom Out** and **View > Zoom to Fit** (Command and +, -, 0) zoom
  about the middle of what is shown.

The tool keeps working meanwhile: its distances are measured on the screen, so a corner is as
easy to take hold of at any zoom, and the outline is still there when you zoom back out.

## Step 3: close the outline, move all of it

- **A click on the first corner closes the outline** (three corners or more). The status bar
  then reads "Outline closed".
- **A drag that starts inside a closed outline moves all of it**; the pointer shows four arrows
  there. Its shape is kept, and it stays on the image.
- **The arrow keys** nudge the outline by one screen pixel, and by ten with Shift. One screen
  pixel is usually a fraction of an image pixel, more so when you have zoomed in: zoom in for
  finer steps.
- **With the pointer on a corner, the arrow keys move that corner alone**, and go on moving it
  until you move the pointer.
- Backspace away from the corners opens a closed outline again.

## Step 4: freehand

Choose **ROI > Create > Freehand**, hold the mouse button and trace the outline. When you let
go, the outline closes and becomes a polygon: the trace is thinned to the corners that keep its
shape (it stays within 1.5 screen pixels of what you traced, so zoom in for a finer outline).
From there it is step 3's closed outline: drag, add or remove corners, move it, and press Return.

## Step 5: brush and eraser

**ROI > Add > Brush** paints: hold the button and move over the pixels to take.

- **]** and **[** make the brush larger and smaller (its radius goes from 0.71 to 24 image
  pixels; the status bar says it).
- With **Alt** (Option on a Mac) or **Command** held, the brush **unpaints** what you painted.
- **Backspace** takes back the last stroke.
- **Return** applies what is painted to the ROI.

**ROI > Subtract > Brush** is the eraser: what it paints is taken out of the ROI.

## Step 6: draw next to the ROIs that are there

Two neighbouring areas share a border, and no voxel should be in both. Tick
**ROI > Draw Around Other ROIs** (it is off when the window opens), then start a new ROI beside
one that is there (**ROI > Create > Polygon**) and draw generously, right across the neighbour.
The tint leaves out what the other ROIs shown already hold, the status bar says how many pixels
were left out, and the new ROI ends exactly where its neighbour begins. "Shown" is what
**ROI > Show** shows: with only the selected ROI shown, or none, nothing is left out.

## Step 7: on a surface, M picks up a point

On a surface the polygon tool takes vertices. Choose **ROI > Create > Polygon** and click
around the area, three points or more: the boundary runs along the mesh's edges, by the
shortest path from each point to the next. To move a point, put the pointer near it and press
**M**: the boundary point nearest the pointer is picked up and goes with the pointer. You can
still turn the surface with a drag while you carry it. A click puts it down (Esc puts it back
where it was, Backspace removes it). To finish, **Alt-click** (Option on a Mac) or
**Command-click** a vertex inside the boundary: that side is filled.

| Tool | Keys and clicks |
|---|---|
| Polygon, Line | drag a corner; drag an edge for a new corner; Backspace; the arrow keys, one screen pixel (ten with Shift); Return applies |
| Closed outline | click the first corner; a drag inside moves all of it |
| Freehand | trace, let go, then as a closed outline |
| Brush | ] and [ for its size; Alt (Option) or Command unpaints; Backspace takes back a stroke |
| Tint | F |
| Zoom and pan | pinch, Command with a scroll, wheel; two-finger scroll, Space with a drag, middle button |
| Surface | M picks a point up, a click puts it down; Alt-click or Command-click inside fills |

The ROIs you drew are not saved as files until you choose **File > ROI > Save selected ROI(s)**,
but the window remembers them and shows them again the next time it opens. Take the practice
ones out with **ROI > Remove > Selected ROI(s)** or **ROI > Remove > All**, and untick
**ROI > Draw Around Other ROIs**: it stays on until the window closes.

## What an ROI stores

Drawing takes pixels of the image on screen. The ROI does not keep pixels. Each pixel is looked
up in the voxel grid of the base you drew on, and the ROI keeps those voxels:

- `coords`: 4 rows, one column for each voxel: its three indices in that grid, counted from 1,
  and a row of ones;
- `voxelSize`: the size of that grid's voxels, in mm;
- `xform`: the grid's matrix from voxel indices to millimetres, copied from the base's sform
  when the ROI was created. It takes indices counted from 0: `mm = xform . S . coords`, where
  `S` takes one off each index.

So **an ROI lives on the grid of the base it was created on**, for good. A flat map and a
surface have no grid of their own: each of their pixels (vertices) is a place in the volume they
were cut from, and an ROI created on them lives in that volume's voxels.

Create an ROI on the base whose grid it should keep: the canonical volume, a flat map or a
surface for an anatomical area; the scan's own image where each voxel of the analysis matters,
as in tutorial 7. What you add later from another base is resampled into the ROI's grid (see
"On another base" below): add a few voxels of a fine anatomy to an ROI that lives on a coarse
scan and they may not amount to one voxel, and vanish.

## Every image has its own grid

After alignment ([tutorial 3](03_alignment.md)) every image of a session carries an sform: a
matrix from its own voxel indices to millimetres in the canonical volume's frame, which all
aligned images share. The same point of cortex therefore has a different address in each image:
the grids differ in voxel size, in tilt and in position. To go from one grid to another, two
sforms are chained. For a base and an ROI:

```text
base2roi = inv(roi.xform . S) . base.sform . S
```

An ROI stays on its own grid. Showing it on another base, or reading its data, resamples a copy
and leaves what is stored alone. An image that was never aligned (sform code 0) is placed by its
qform, the scanner's own frame of that session, and an ROI created on it belongs to that
session only: align first.

## On a flat map, an ROI is one voxel deep

Each pixel of a flat map, and each vertex of a surface, is a line through the cortex: from the
white-matter boundary, cortical depth 0, to the pial surface, depth 1. Drawing on a flat map
takes one voxel for each pixel, at the depth on display (with a range of depths on display, at
its middle). The ROI is a sheet one voxel deep. Two things follow.

**Shown across all depths, it falls apart.** With the Cortical Depth slider at 0 and the one
below it, max, at 1, a pixel shows an ROI only if at least half of the depths shown are in it
(the roiCorticalDepthDisplayRatio preference, 0.5), and a sheet one voxel deep holds fewer.

**Read as data, it is thin.** See "From an ROI to its data": on a coarser scan a sheet keeps few
voxels.

**ROI > Convert > Convert cortical depth** projects the ROI through the cortex: each pixel
whose voxel at the reference depth is in the ROI gives its voxels at every depth. (The item is
greyed out unless the base on display is a flat map or a surface.) Two dialogs come up. In the
first, keep Project through depth and check two things: referenceDepth is the depth the ROI was
drawn at, and minDepth and maxDepth are 0 and 1 for the whole cortex (they are proposed from the
depths on display). In the second, **tick the ROI** (or "all"): its box is not ticked, and OK
alone converts nothing. The conversion is done on the base the ROI was created on, so have that
flat map loaded.

**ROI > Undo** puts the ROI back if it is the selected ROI: select it before you convert it, and
convert one ROI at a time (after converting another ROI, or several, Undo has nothing to undo).
Save an ROI you would miss first (**File > ROI > Save selected ROI(s)**).

(A polygon drawn on a surface while a range of depths is displayed takes the voxels at every
depth shown, and **ROI > Create > Contiguous Voxels**, which takes the voxels connected to the
one you click, grows through the depths: those ROIs are not one voxel deep.)

## On another base: resampled, its volume kept

When an ROI is shown on a base with another grid, mrTools does this:

1. Each ROI voxel is filled with a lattice of points (5 a side when the new voxels are at
   least as large as the ROI's; more when they are smaller).
2. Every point goes through the transform and into the voxel of the new grid where it lands.
3. The new voxels are ranked by how many points they caught, and the fullest are kept: as many
   as give the ROI's volume back, `round(n x ROI voxel volume / new voxel volume)`.

So an ROI neither swells nor shrinks on a coarser grid. Its shape is another matter: a thin
sheet keeps its volume in a few voxels here and there, and an ROI smaller than half a voxel of
the new grid keeps none.

## From an ROI to its data

`load_roi_tseries` (MATLAB's loadROITSeries) reads data the same way: the ROI is resampled into
the scan's grid, the voxels inside the scan are kept, each once, and their time series are
returned (`tSeries`: voxels by frames; `scanCoords`: their indices in the scan, counted from 1).
Voxels with a NaN in any frame are dropped unless `keep_nan=True`, and the frames include the
junk frames.

The pRF analysis (tutorial 7) restricts differently: for each voxel of the ROI it takes the scan
voxel its centre falls in, without the volume rule. A thin ROI then keeps every scan voxel it
touches, and an ROI of coarse voxels leaves gaps on a finer scan.

**Project a flat-map ROI through depth before you read its data.** In the film, V1 as drawn has
1451 voxels of 1 mm and would get 54 voxels of the 3 mm scan; projected through the cortex it has
5795 and gets 215.

**ROI > Convert > Convert coordinates** makes an ROI on another grid for good: a base's, or the
current scan's. In its dialog choose the grid (destinationSpace) and tick the ROI: its box is
not ticked here either. A second dialog, "Non unique ROI name, please change", then wants a new
name for the result, or its replace box ticked to put the result in the ROI's place. The
dialog's other conversionType, Only adopt xform, keeps the coordinates and takes that grid's
matrix and voxel size: for an ROI whose own base was aligned again after it was drawn. A saved
ROI (**File > ROI > Save selected ROI(s)**) carries its coordinates, xform and voxel size, so it
loads into any session aligned to the same canonical volume.

## The numbers, in a script

This script makes an ROI in memory, a block of voxels at the middle of the canonical volume, and
counts its voxels on the session anatomy and in the scan. It opens the session read-only and
saves nothing; the mrLoadRet window may stay open. Save it outside the session folder as
`roi_grids.py` and run it with `python roi_grids.py` in the mrPyTools environment. Where your
volume or session anatomy has another name, change the two `load_anat` lines: with a file
missing the script says "(loadAnat) File ... not found" and stops with an error a few lines on.

```python
import os

import numpy as np

from mrpytools.core.mlr import close_session, open_session
from mrpytools.core.roi_coords import get_roi_coordinates
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io.anat import load_anat
from mrpytools.render.rois import get_roi_base_coords
from mrpytools.roi.ops import modify_roi, new_roi

np.set_printoptions(precision=3, suppress=True)
surfrelax = os.path.expanduser("~/data/freesurfer/s0123/surfRelax")

open_session("~/data/s012320261204", read_only=True)      # reads only: writes nothing
v = new_view()
load_anat(v, "s0123_mprage_pp.img", surfrelax)            # base 1: the canonical volume
load_anat(v, "anat_t1.nii")                               # base 2: the session anatomy

# an ROI created on the volume: a block of 12 x 10 x 8 voxels at its middle
view_set(v, "curBase", 1)
new_roi(v, name="block")
c = np.ravel(view_get(v, "baseDims")).astype(int) // 2
i, j, k = np.meshgrid(np.arange(c[0] - 6, c[0] + 6), np.arange(c[1] - 5, c[1] + 5),
                      np.arange(c[2] - 4, c[2] + 4), indexing="ij")
coords = np.vstack([i.ravel(), j.ravel(), k.ravel(), np.ones(i.size)])   # 4 x n, counted from 1
modify_roi(v, coords, np.eye(4), view_get(v, "baseVoxelSize"), 1)        # the base's own voxels

r = int(view_get(v, "currentROI"))
roi = view_get(v, "roi", r)
size = np.ravel(roi.voxelSize)
print(f"ROI {roi.name}: coords {roi.coords.shape[0]} x {roi.coords.shape[1]}, voxels of "
      f"{size[0]:g} mm, created on base {roi.createdOnBase}")
print(f"volume: {roi.coords.shape[1] * size.prod():.0f} mm3")
for b in (1, 2):
    name, vox = view_get(v, "baseName", b), np.ravel(view_get(v, "baseVoxelSize", b))
    n = get_roi_base_coords(v, b, r).shape[1]
    print(f"on base {name}, {vox[0]:g} mm: {n} voxels, {n * vox.prod():.0f} mm3")
scan, scan2roi = get_roi_coordinates(v, r, 1)             # scan 1 of the current group
vox = np.ravel(view_get(v, "scanVoxelSize", 1))
print(f"in scan 1, {vox[0]:g} mm: {scan.shape[1]} voxels, {scan.shape[1] * vox.prod():.0f} mm3")
print("base2roi of the session anatomy:")
print(np.asarray(view_get(v, "base2roi", r, 2)))
close_session()
```

For the example it prints:

```text
ROI block: coords 4 x 960, voxels of 2 mm, created on base s0123_mprage_pp
volume: 7680 mm3
on base s0123_mprage_pp, 2 mm: 960 voxels, 7680 mm3
on base anat_t1, 2.5 mm: 492 voxels, 7688 mm3
in scan 1, 3 mm: 284 voxels, 7668 mm3
base2roi of the session anatomy:
[[ 1.245 -0.109  0.006  8.792]
 [ 0.109  1.244 -0.065 -0.982]
 [ 0.     0.065  1.248  7.024]
 [ 0.     0.     0.     1.   ]]
```

What it shows:

- The ROI holds 960 voxels of the volume's 2 mm grid, 7680 mm3. On the 2.5 mm anatomy it is
  492 voxels, in the 3 mm scan 284: each time the count that keeps its volume, to the nearest
  voxel.
- `base2roi` takes the anatomy's voxel indices to the ROI's. Each of its first three columns has
  the length 2.5 / 2, the ratio of the voxel sizes; the diagonal is a little less (1.245) and
  the small terms beside it are there because the two images are tilted against each other; the
  last column is the shift.
- `get_roi_coordinates(v, r, 1)` is what `load_roi_tseries` reads: `scan` holds the scan's
  voxels, 3 x 284, counted from 1, whole numbers stored as floats: `x, y, z = (scan - 1).astype(int)`
  gives a numpy array's indices, as in [tutorial 4](04_event_related.md).

> **If you know MATLAB mrTools:** the script's calls are `newROI`, `modifyROI`,
> `getROIBaseCoords` (refreshMLRDisplay's), `getROICoordinates(v, roiNum, 1)` and
> `viewGet(v, 'base2roi', roiNum, 2)`.

## If something goes wrong

- **An ROI drawn on a flat map looks like scattered specks.** The flat map shows a range of
  cortical depths and the ROI is one voxel deep: set both depth sliders to the depth it was
  drawn at, or project it through depth.
- **An ROI has far fewer voxels in the scan than you expect, or none.** It is thin or small
  against the scan's voxels: project a flat-map ROI through depth; an ROI under half a scan
  voxel in volume keeps nothing. Or it lies outside the scan's slices: voxels outside the scan
  are not counted.
- **Convert cortical depth is greyed out, or changed nothing.** A volume is the base on display;
  or the ROI's box in the second dialog was not ticked; or the base the ROI was created on is
  not loaded; or the reference depth is not the depth it was drawn at (an ROI with under a tenth
  of its voxels there is left alone, with a warning).
- **After Convert cortical depth the ROI has holes, or has lost a part.** The reference depth
  was not the depth it was drawn at, but enough of its voxels were found there for the
  conversion to go ahead with those pixels alone. Undo, and convert again with the right
  reference depth.
- **The arrow keys move the whole outline, not the corner.** The pointer was not on the corner:
  the hand shows when it is.
- **Draw Around Other ROIs leaves nothing out.** The other ROIs are not shown: choose
  **ROI > Show > All Perimeter**.
- **An ROI shows in the wrong place on another base.** One of the two images was not aligned,
  or was aligned again after the ROI was drawn. If it is the other base: align it (tutorial 3)
  and load it again; the ROI needs nothing. If it is the base the ROI was created on: align it,
  load it again, then choose **ROI > Convert > Convert coordinates** with Only adopt xform and
  that base as destinationSpace. With any other grid Only adopt xform misplaces the ROI: it
  keeps the coordinates and takes that grid's matrix.

## About the numbers

The script's numbers come from the stand-in the test suite runs it on (tests/test_tutorial_rois.py):
tutorials 1 to 3's synthetic head, with a canonical volume of 2 mm, a session anatomy of 2.5 mm
and scans of 3 mm. Your images have other sizes and give other counts; the rule is the same. One
line can differ: the scan's count holds only the voxels inside the scan, so where the block lies
outside your scan's slices it is smaller, or 0.

The film's numbers come from a made-up head of its own (tools/roi_tutorial: a 1 mm volume, a flat
map and a surface, a made-up retinotopic map): no subject's data. Its image area is the program's
own drawing, played by the tools' own code; its diagrams are drawn from the program's numbers.

## What's next

Surfaces and flat maps, the subject of a later tutorial: there the visual areas are drawn on
them with the tools of part 1.
