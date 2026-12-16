# Differences from MATLAB mrTools: surfaces, flat maps and 3-D views

Part of [the index of differences from MATLAB](../differences.md).

## FreeSurfer import (2026-11-24)

`io/freesurfer.py` ports freesurfer_fread3/read_surf/read_curv, freeSurfer2off, saveVFF, writeOFF
and mlrImportFreeSurfer, and replaces the `mri_convert` call with Python (load_mgh, reslice to RAS,
crop, NIfTI writer). **Checked against MATLAB's output on 2026-11-24** for the 7T subject (0.7 mm,
cropped to 256^3): the .off and curvature files match MATLAB's vertex for vertex, and the volume's
voxel data, qform and sform are identical (tests/test_freesurfer_import.py, real-data tests run
with a local copy of the subject). One subject only, so other crop sizes rest on the same rules
checked synthetically.

| difference | why | where |
|---|---|---|
| the anatomy is converted in Python, not by FreeSurfer's `mri_convert --out_orientation RAS --cropsize ... --crop ...` | no FreeSurfer installation needed (the owner's request). Only volumes that are a voxel permutation of an RAS volume are handled -- every conformed FreeSurfer volume (T1.mgz, orig.mgz, ...); others raise `NotImplementedError` where mri_convert would interpolate trilinearly. The RAS template keeps the input's dims, voxel sizes and `c_ras` with the centre at voxel `dims/2`, so each flipped axis (x and z for LIA) loses input slice 0 and gets an empty slice 0; values are copied exactly (both confirmed by the identical volume of the 7T subject); a crop window past the edge is clipped, not padded (unconfirmed) | io/freesurfer.py |
| the NIfTI's `descrip` is "mrpytools mri_convert"; dim_info, dim(5:8) and scl_slope are MATLAB's cbiCreateNiftiHeader values (' ', 0, 1) | mri_convert writes "FreeSurfer <build date>". The only real volume available had its header last written by MATLAB, so mri_convert's own values for those three fields are unknown; they do not change how the file is read | io/freesurfer.py |
| mlrImportFreeSurfer creates `outDir` | MATLAB creates the *default* `<pwd>/surfRelax` even when another outDir was chosen in the dialog, and then writes into the chosen one | io/freesurfer.py |
| a missing anatomy gives 1 mm voxels for the surfaces, with MATLAB's message; an existing converted file's voxel size is read from it | MATLAB means this but fails on a misspelt variable (`defautPixelSize`), and with a converted file left from an earlier run it reads `hdr` before it is defined | io/freesurfer.py |
| freeSurfer2off on a quadrangle surface raises; surfaces with one or two triangles work (also in writeOFF) | MATLAB writes faces of four indices under a vertex count of 3, a file loadSurfOFF misreads; `repmat(3,1,length(triangles))` fails for fewer than three faces | io/freesurfer.py |
| freesurfer_read_surf always reads a quadrangle file's faces | MATLAB reads them only with two outputs and then fails on `faces = faces + 1` | io/freesurfer.py |
| load_mgh without RAS information (`goodRASflag` 0) returns FreeSurfer's default coronal (LIA, 1 mm, centre 0) vox2ras; the data keep the file's type; `vol` is not permuted | load_mgh.m returns an empty `M` (mri_convert, which this replaces, uses the default); double would quadruple a uint8 T1; MRIread's row/column swap is not load_mgh's | io/freesurfer.py |

Kept although they change numbers, because the files must be MATLAB's: saveVFF prints the curvature
scale with `%f` (six decimals, so the scale is off by up to 5e-7: up to 0.5% of a typical 1e-4, a
few percent when the largest |curvature| is below 1) and loadVFF decodes one quantum below the value
saved (`65535 - offset` against saveVFF's `+ 32767`).

**Confirmed on real data and fixed (2026-11-24; the owner chose: correct by default, with a switch
to reproduce MATLAB, and a tool for existing bases).** MATLAB's
chain places FreeSurfer surfaces (1/d - 1) voxels beyond where they belong, along +x, +y and +z of
the RAS anatomy, for voxel size d: nothing at 1 mm, 0.43 voxel for the 0.7 mm 7T subject (0.3
mm per axis, 0.52 mm in all). freeSurfer2off subtracts 1 *mm*; importSurfaceOFF's world2array
(xformSurfaceWorld2Array; array2world's origin is `-pixdim(6:8) - 1` and mlrImageReadNiftiHeader
sets pixdim(6:8) = 1) adds 2 *mm* back, so a vertex at tkregister RAS v lands at 1-based
`v/d + 1/d + N/2` instead of `v/d + 1 + N/2`: only one of the two offsets should be in mm, the
other is the 1-based offset of one *voxel*. Evidence:
- MATLAB's own .off files and volume header give a constant offset of 0.4286 voxel on every axis
  (`test_real_surface_offset_in_the_volume`);
- the image agrees: along lh/rh.white the white/grey boundary is sharpest (mean -dI/dn) at
  FreeSurfer's own vertex positions and 10-12% less sharp at MATLAB's (17.4 vs 15.6 and 16.8 vs
  14.8 per mm); the example subject (1 mm), as a control, shows no offset and the same peak
  (validation/surface_offset_check.py).
It moves every vertex -- and so every cortical depth -- 0.5 mm toward right/anterior/superior
against the anatomy and the functional data aligned to it, which matters for laminar work at 7T.
The fix leaves the .off files MATLAB's (io/freesurfer.py still writes them byte for byte) and
corrects at import, in `io.surface.import_surface_off`:
- `fix_freesurfer_offset=None` (default) removes the offset when the .off files sit in a
  FreeSurfer subject's surfRelax directory (`<subject>/surf` exists beside it), i.e. when they
  came from freeSurfer2off; SurfRelax's own surfaces, which importSurfaceOFF maps correctly, are
  left alone. `True` corrects regardless, `False` reproduces MATLAB. A corrected base records the
  voxels subtracted in `coordMap.offsetCorrection` (MATLAB's isbase keeps the field);
  `test_real_import_puts_surfaces_where_freesurfer_has_them` checks the result against
  FreeSurfer's own vertex positions to 1e-3 voxel.
- existing MATLAB-made bases: `io.surface.correct_surface_offset(base)` or
  `mrpytools fix-surface-offset Anatomy/<name>.mat [--voxel-size D]`, which writes
  `<name>_offsetFixed.mat` (base renamed to match; never overwrites) and refuses a base that is
  already corrected. Flat bases made from these surfaces should carry the same offset (their
  coordinates come from the same .off files through the same world2array) and can be corrected
  the same way, with --voxel-size when their coordMap does not name the anatomy -- not yet
  checked on a real sub-millimetre flat base.
Bases re-imported or corrected this way differ from MATLAB-made ones by exactly that offset.
mrTools upstream may want to know.

## Surface import in the menus (2026-11-24)

| MATLAB | mrPyTools | where |
|---|---|---|
| File > Base anatomy > Import surface: importSurfaceOFF asks for an .off file, then mrSurfViewer shows the surfaces in 3-D with popups for outer/inner display and coordinate surfaces, curvature and anatomy | the same file choice and the same popups (each with "Find file") in a parameter dialog, without the 3-D preview; plus a "fixFreeSurferOffset" checkbox, ticked for surfaces inside a FreeSurfer subject (see "FreeSurfer import"); surfaces and curvature with different vertex counts are refused with a warning before importing | edit/surfaces.py |
| mlrImportFreeSurfer is run from the command line; its surfaces are then imported with Import surface | File > Base anatomy > Import FreeSurfer subject...: choose the subject directory; an existing `<subject>/surfRelax` is imported as is (or converted again, on request), otherwise it is written first (io/freesurfer.py, no FreeSurfer installation needed); then the Import surface dialog opens on the left white matter surface | edit/surfaces.py |
| Import flat (importFlatOFF) | ported on 2026-11-24: see "Flat patch import" below | edit/surfaces.py |

## Flat patch import: importFlatOFF and Import flat (2026-11-24)

`io/flat.py` ports importFlatOFF with the file choices of mrFlatViewer, MATLAB's
`griddata(...,'linear')` (no scipy: a sweep-hull Delaunay triangulation -- mapbox/delaunator's
algorithm, Lawson flips as it goes -- with exact orientation/incircle fallbacks, then exact
point-in-triangle tests and barycentric weights on the grid) and blur (corrDn/upConv's 'reflect1'
arithmetic as in the MEX files); `edit/surfaces.py` `import_flat` is File > Base anatomy > Import
flat. **Checked against MATLAB on 2026-11-24**: re-importing the example session's two flat bases
(Anatomy/*_{left,right}_WM_Flat_*_Rad45, made by makeFlat at flatRes 4, thresholded) from
the example subject's surfRelax folder gives, with the default `blur_toolbox="matlabPyrTools"`,
byte-identical .hdr/.img files as saveAnat writes them (data and NaN mask bit-identical), every
non-interpolated field equal (name, coordMap file names and field order, dims, range, clip, type,
vol2mag, vol2tal, permutationMatrix, hdr) and coordMap.innerCoords/outerCoords within 8.6e-14
voxel (28 % of entries differ at all; zero masks identical). tests/test_flat_import.py. ~0.25 s
for those 8k-vertex patches at flatRes 4, 0.8 s for a 41k-vertex patch at flatRes 2, 3 s for a
138k-vertex hemisphere. (Both stored bases
came from makeFlat; no flat made by MATLAB's File > Import flat was available to compare with --
its placement, below, rests on the source and on the arithmetic checked against those bases.)

**Fixed on purpose (2026-11-25): MATLAB's File > Import flat places flats with mrFlatViewer's
header.** The menu calls importFlatOFF without params (mrLoadRetGUI.m:762); that path runs
mrFlatViewer and builds the base from its state (importFlatOFF.m:40-46, 117-125):
`flat.locsInner/locsOuter = gFlatViewer.surfaces.*.vtcs(...)`, `flat.hdr = gFlatViewer.anat.hdr`.
mrFlatViewer put those surfaces in array coordinates with the anatomy's header as cbiReadNifti
reads it (mlrImageReadNifti, mrFlatViewer.m:328, 1355-1362), whose *stored* pixdim(6:8) is
array2world's origin (`-pixdim(6:8) - 1`); makeFlat's call, importFlatOFF(params) (makeFlat.m:205,
348; importFlatOFF.m:64), and importSurfaceOFF use mlrImageReadNiftiHeader's copy, where pixdim(6:8)
is 1. So for an anatomy whose header stores something else the menu's flat lies
(1 - pixdim(6:8))/voxel size voxels lower on each axis than the same patch through makeFlat --
one voxel (1.7 mm) for the example subject, whose `*_mprage_pp.hdr` stores 0 since it was
rewritten (after four of its flat patches were made); nothing for the 7T subject, which stores 1
-- and the base keeps that raw header (pixdim(5:8) = 0 in the saved .hdr). Which placement is
right: the surfaces belong where FreeSurfer has them, and at 1 mm makeFlat's is that one -- the
example subject's lh/rh.white land within 0.01 voxel of FreeSurfer's own vertex positions, where
the white/grey boundary is sharpest (mean -dI/dn 24.5 / 23.6 per mm), while at the menu's
placement it is half as sharp (12.9 / 13.0); freeSurfer2off's "-1 for OFF compatibility" assumes
pixdim(6:8) = 1 (the example subject's header stored 1 before the rewrite, as the patches made
before it show: "makeFlat and mrFlatMesh" below). Overlays and ROIs shown on a menu-imported flat
of the example subject are therefore read one voxel off on each axis. (For SurfRelax's own
surfaces over an anatomy whose header holds a real SurfRelax origin -- none seen -- the stored
value would be the right one, and importSurfaceOFF and makeFlat, like mrPyTools, have misplaced
them since mrTools moved to mlrImageReadNiftiHeader in 2015.)

| MATLAB | mrPyTools | where |
|---|---|---|
| File > Base anatomy > Import flat (and `importFlatOFF('x.off')`): the surfaces placed with cbiReadNifti's header, which becomes the base's (above) | every import places flats as makeFlat does, with mlrImageReadNiftiHeader's header kept as the base's; `import_flat_off(..., fix_menu_import=False)` / `import_flat(v, fix_menu_import=False)` reproduce the menu exactly -- its placement and its raw header (tests: exactly one voxel below the stored makeFlat base inside the patch, 0 outside, on the example subject). Import flat says so (an INFO line) when the anatomy stores pixdim(6:8) other than 1 | io/flat.py, edit/surfaces.py |
| -- | existing bases: `mrpytools check-session <session>` lists the saved (Anatomy/) and mrLastView.mat flat and surface bases whose header stores pixdim(6:8) other than 1, with their offset (a base keeps the header its coordinates were made with, so the header tells: importSurfaceOFF and makeFlat bases store 1); `mrpytools fix-base-origin Anatomy/<name>.img` writes `<name>_originFixed.hdr/.img/.mat` -- the coordinates moved up by (1 - pixdim(6:8))/voxel size inside the patch (`io.flat.correct_header_origin`; coordMap.originCorrection records it), the header copied with pixdim(6:8) = 1 and every other byte as it was; never overwrites. On the example subject the moved menu base equals the stored makeFlat base to 1e-13 voxel. The Flat Viewer follows such a base's own convention (warning that it is affected; "Flat Viewer and Surface Viewer") | cli.py, io/flat.py |

| MATLAB | mrPyTools | where |
|---|---|---|
| griddata 'linear' (scatteredInterpolant on MATLAB's Delaunay triangulation) | own triangulation: values agree to rounding (8.6e-14 voxel above), NaN outside the same convex hull; where four flat vertices are exactly cocircular the Delaunay triangulation is not unique and that quadrilateral may be split the other way (not seen in the real patches) | io/flat.py |
| `blur` is whichever blur.m comes first on the path: mrTools' (the two-tone image is about 0.25/0.75 in its [0 1] range) or matlabPyrTools' (filter normalised to sum 1, so a quarter of that: 0.0625-0.1875, and the last rows/columns of an odd-sized image are treated slightly differently). The example session's flats were made with matlabPyrTools first (their bases also have gamma 0.5) | matlabPyrTools' by default (the owner's choice, 2026-11-24), so new flats are as dark as the ones his MATLAB made, bit for bit; `import_flat_off(..., blur_toolbox="mrTools")` selects mrTools' own. Only the background image's brightness differs: coordinates, and so every value read off an overlay, are the same | io/flat.py |
| flats cut from FreeSurfer surfaces carry MATLAB's surface offset, (1/d - 1) voxels per axis (see "FreeSurfer import") | removed by default as for surfaces: `fix_freesurfer_offset` (None = auto for a FreeSurfer subject's surfRelax, `False` reproduces MATLAB; params may carry `fixFreeSurferOffset`), recorded in coordMap.offsetCorrection. It is applied to the surface vertices before interpolation, so pixels outside the patch stay 0, and on the 7T subject the corrected flat's coordinates equal the corrected surface import's vertex coordinates interpolated on the flat grid exactly | io/flat.py |
| params.anatFileName with a directory part -- '../x.nii', which mrFlatViewer offers for anatomies one directory up -- is used relative to the current directory: loadAnat fails, then `b.vol2mag` errors | taken relative to the flat's directory, where mrFlatViewer loaded it from | io/flat.py |
| coordMap.flatFileName is mrFlatViewer's fixBadChars'd name, which names no file when the real name has characters fixBadChars changes (e.g. a leading digit) | the real file name; the base name is still the fixBadChars'd one | io/flat.py |
| with params (makeFlat) the base is always named after the flat file | an optional params field `flatBaseName` names it (the menu dialog sets it; makeFlat's params have none, so its bases are named as in MATLAB) | io/flat.py |
| vol2mag/vol2tal come from loading the whole anatomy into a temporary view (loadAnat) | read from the anatomy's .mat sidecar, the same values; loadAnat's "No base coordinate frame" warning is kept. flat.blurMap, computed and never used, is skipped | io/flat.py |
| a flat whose parent indexes exceed the chosen surfaces or curvature: index error | refused with a warning naming the sizes | io/flat.py |
| mrFlatViewer checks candidate outer surfaces against the inner list (so the default GM is listed twice and the inflated surface not at all), re-reads the first curvature guess for every candidate, and validates anatomies by loading each volume | each list is checked against itself, the first matching curvature file is used, anatomies are validated by their header; the defaults are MATLAB's | io/flat.py flat_viewer_choices |
| File > Base anatomy > Import flat: importFlatOFF's file dialog, mrFlatViewer (the patch on the surfaces in 3-D, with file popups), then importFlatOFF's 'Flat patch parameters' dialog | the file dialog, then one parameter dialog with mrFlatViewer's file popups (each with "Find file") and importFlatOFF's parameters, plus the fixFreeSurferOffset checkbox, with mrFlatViewer's 3-D view in a window beside it (since 2026-11-25: "Flat Viewer and Surface Viewer"); surfaces and curvature that do not have the patch's parent vertex count are refused before importing (mrFlatViewer drops them from its lists with a warning) | edit/surfaces.py |

Kept: the X-Y swap and the flipped row order ("why is this flip required???"); coordMap.dims is
`hdr.dim([2 3 4])` (importSurfaceOFF uses [3 2 4]); `A(isnan(map)) = 0` on the rows x cols x 3
coordinates zeroes only their first plane before every non-finite value is zeroed (it matters only
for a NaN curvature value inside the patch); the curvature-map scaling `32*(map+1)` for unthresholded
flats.

## makeFlat and mrFlatMesh (2026-11-24)

`flatmesh/` ports flattenSurfaceMFM.m and the mrFlatMesh helpers it calls, MEX files included
(dijkstra.cpp, assignToNearest.c), with a small CSR matrix and BiCGSTAB instead of scipy;
`analysis/makeflat.py` ports makeFlat (mrFlatViewer's start-point/radius branch, loadSurfHandler,
runMrFlatMesh with its winding check, writePatchOFF), registered as the interrogator makeFlat.
**Checked against MATLAB on 2026-11-24** with all 20 flat patches in the local surfRelax copies
of the example subject and the 7T subject (each made by mrFlatMesh: z = 0, the perimeter
vertices last and exactly on the circle of the radius): rerun from their surfaces, centre and radius, the patch's
vertices (patch2parent, set and order) and triangles are identical for all 20, and the files are
byte-identical but for the `#parent_surface` line (the path on the machine that made them) for 19;
in the 20th one coordinate is one float32 ulp (2.3e-10) away. Four of the example subject's
patches, made before its `*_mprage_pp.hdr` was rewritten with pixdim(6:8) = 0 instead of 1, match
with their centre one voxel lower (see the start point below). tests/test_flatmesh.py,
tests/test_makeflat.py. Times: 1 s for an 8k-vertex patch of a 140k-vertex surface, 3.6 s for a
41k-vertex patch of a 266k-vertex 0.7 mm surface, 42 s for a 138k-vertex hemisphere.

Since 2026-11-29 makeFlat shows mrFlatViewer's 3-D view of the patch while its parameters are
chosen, as MATLAB does (plot/viewers.py FlatViewer's radius branch, make_flat_from_radius; the
viewer's own deviations are in "Flat Viewer and Surface Viewer"). makeFlatFromRadius is MATLAB's:
the start vertex by assignToNearest, the distances by the Dijkstra above over find3DNeighbourDists'
edge lengths of the white matter surface in world (mm) coordinates, the patch `distance < radius`
-- its whole-surface Dijkstra takes 0.21 s on the example subject's 140,663-vertex hemisphere in
the sandbox (the edge-length matrix 0.1 s, once per surface; a new radius 5 ms, from the distances
kept, as MATLAB reuses flat.distance), so no bounded search is needed; the wait cursor shows
meanwhile.
tests/test_makeflat_viewer.py checks it against an independent Dijkstra and patch cut, on a
synthetic sphere and on that hemisphere (every distance bit for bit);
validation/flatviewer_check.m records MATLAB's (makeFlatFromRadius copied into a function file,
mrFlatViewer driven through its dialog by a timer, each dialog ended with Cancel; a real flat's
views) for tests/test_flatviewer_reference.py -- run on his Mac on 2026-11-30 (R2025b Update 7,
mrTools 987169c094): makeFlatFromRadius bit for bit in all six cases (start vertices, patches,
triangles, distances), and after every step of the dialogs (18 on the flat base, one on the
surface base, 5 for the real flat) the same fields, patch, title, colours and picture on the
screen ("Flat Viewer and Surface Viewer": the views) -- but where the port fixes MATLAB (the
typed rotation that shows an anatomy slice, the radius patch's stale ROI overlay: below).

| MATLAB | mrPyTools | where |
|---|---|---|
| `X = (speye(size(N)) - N) \ (P * X_zero)`: UMFPACK's sparse LU | BiCGSTAB (the system is not symmetric, so no CG) to a relative residual of 1e-14, then iterative refinement to the rounding floor (~1.5e-15): 1.9e-13 mm from a dense direct solve (numpy.linalg.solve) on a 7828-unknown patch (6.8e-9 mm when stopped at 1e-12), and the float32 coordinates written are MATLAB's in 19 of the 20 patches (above) | flatmesh/sparse.py, flatten.py |
| dijkstra.cpp, a Fibonacci-heap MEX file (dijkstra.m's dijk.m fallback is never reached) | a binary heap (heapq) with the same arithmetic -- the start node at `mxGetEps()`, path sums in the same order -- so the distances, the fixed point `D(v) = min D(u) + w(u,v)`, are MATLAB's bit for bit | flatmesh/mesh.py |
| work whose result makeFlat never reads: flattenSurfaceMFM's curvature blur and distance-map image (griddata), loadSurfHandler's anatomy image and curvature | not done (mrFlatViewer's patch preview -- its own Dijkstra on the inner surface -- is computed since 2026-11-29: it is what the 3-D view shows) | flatmesh/, analysis/makeflat.py |
| flattenMethod 'surfRelax' (SurfRelax's surfcut and FlattenSurface.tcl, with the DYLD_LIBRARY_PATH of the author's machine) | not ported: the popup offers mrFlatMesh and, since 2026-11-25, two methods MATLAB does not have (next section); 'surfRelax' given in params warns and stops | analysis/makeflat.py |
| mrFlatViewer's figure (the graph window) with the patch in 3-D on the surfaces, the patch itself or the volume, and its dialog 'Set parameters for flat patch' (modal: uiwait; the figure's sliders stay usable), whose fields' callbacks redraw the figure | since 2026-11-29 the same viewer (plot/viewers.py FlatViewer's radius branch; "Flat Viewer and Surface Viewer" below) in a window of its own ('makeFlat (mrFlatViewer)') beside makeFlat's dialog, which floats beside the disabled main window (as the import previews: gui/dialogs.py `_exec_floating`) so that the view can be turned with the mouse; every field's callback is MATLAB's and redraws the window, which closes when the dialog ends -- Cancel or the close button ends makeFlat. The rows of the figure's two sliders are dialog rows (rotate, tilt, slice). The dialog returns makeFlat's fields as before (path, flatFileName, radius, x, y, z, the files, startVertex): MATLAB's also holds whichSurface, patchColoring and displayROIs, which nothing after it reads. Without a GUI no window is made and the dialog answers its defaults; then makeFlat's (flatRes, threshold, flattenMethod) | analysis/makeflat.py, plot/viewers.py |
| scripts: none (makeFlat always asks) | `make_flat(v, params={...})`: the values are applied before the dialog as if typed into it, in its order -- flatFileName, radius (setFlatRadius), x / y / z (setFlatStartPoint), the files -- except that a new x, y and z together are **one** start point (the vertex nearest the point they make); typed one after the other in the dialog each runs setFlatStartPoint, as in MATLAB, so the last starts from the others already snapped. Values the dialog returns whose callback has not run (a field typed into, then OK clicked without leaving it) are applied the same way after it | analysis/makeflat.py |
| the anatomy list: the one given first, the folder's .hdr/.nii, those one folder up on top, then every valid one loaded in turn and the list reversed "so that the list matches what is loaded" -- the popup, and so params.anatFileName, heads with the *last* valid anatomy, while the start point (and the x / y / z of the name) were converted with the one given. MATLAB's flat over that other anatomy is still registered through its own sform: only x / y / z come from the given header, and loadSurfHandler places the surfaces and the flattening's centre in the other anatomy's grid | a deliberate deviation: the anatomy given (the clicked base's coordMap.anatFileName) is loaded and heads the popup, as Plots > Flat Viewer's (below), so that x / y / z, the flattening and the flat base use one header; `make_flat(..., matlab_anatomy_order=True)` (also `flat_viewer_radius_params`, `prepare_make_flat`, `FlatViewer`, `flat_viewer_command`) gives MATLAB's order, and so its params.anatFileName and grid. Only a surfRelax folder holding several anatomies tells them apart (the example subject's and the 7T subject's hold one) | plot/viewers.py, analysis/makeflat.py |
| loadSurfHandler (and runMrFlatMesh's header) take an anatFileName with a directory part as it stands, i.e. relative to the current directory -- the session's folder in mrLoadRet --, so an entry of mrFlatViewer's list one folder up ('../name.hdr') fails; mrFlatViewer's initHandler does the same with such a name given (a base's anatFileName) and lists it by its bare name, which it then looks for in the surfaces' folder | a relative name is taken relative to the surfaces' folder (params.path), as importFlatOFF takes it (io/flat.py `_anat_path`), and listed as given; an anatomy found with 'Find file' in another folder is kept by its full path, as MATLAB's switchAnatomy keeps it (`fullfile(pathname, filename)`), one in the folder by its name -- before, the port kept a path relative to the folder, which loadSurfHandler looked for from the working directory (FileNotFoundError), and which, stored as the flat base's coordMap.anatFileName, MATLAB's makeFlat on that base would look for there too | analysis/makeflat.py `_anatomy_file`, plot/viewers.py |
| the clicked point is converted with cbiReadNiftiHeader's array2world, i.e. the anatomy header's stored pixdim(6:8), while surface and flat bases are built with mlrImageReadNiftiHeader's, where pixdim(6:8) is 1: for a header holding 0 there (the example subject's; old SurfRelax/mlrImportFreeSurfer .hdr files) the patch is centred on the vertex nearest a point one voxel up on each axis from the click (1.7 mm at 1 mm). On a base whose FreeSurfer offset was corrected (io/surface.py), or on the volume anatomy of a sub-millimetre FreeSurfer subject, the click is also 1/d - 1 voxels off MATLAB's surface coordinates | the click is mapped to where the surfaces are (`make_flat(..., fix_start_point=False)` reproduces MATLAB). Everything after is MATLAB's: the start point's x/y/z (in the name) are in the array coordinates of the header's stored pixdim(6:8), so a patch is named and computed as MATLAB names and computes it. Base coordinates of the centre = x/y/z + (1 - pixdim(6:8))/d - coordMap.offsetCorrection: name + 1 for the example subject, name - 0.4286 on a corrected base of the 7T subject (tests/test_makeflat.py checks both against MATLAB's patches). The viewer's x / y / z and their snapping are MATLAB's too (array2worldXform of that header, both ways). Its 3-D view, 'Current overlay' colourings and ROI overlay put the surfaces where the base clicked has them (its offset correction removed, as Plots > Flat Viewer places them), so for the example subject the start vertex lies one voxel above the x / y / z shown (slice z + 1 of the 3-D anatomy view); with `fix_start_point=False` the viewer is MATLAB's (its `matlab_coords`). Since 2026-11-29 the corrected conversion also knows a flat made by MATLAB's File > Import flat, whose header keeps the stored pixdim(6:8) (0 for the example subject) and so its coordinates one voxel below mrTools' placement ("Flat patch import"): there MATLAB's conversion, made with the same header, is the right one, and the correction lands on it (before, a click on such a base was one voxel off) | analysis/makeflat.py, plot/viewers.py |
| makeFlat runs in MATLAB's thread | three stages (core/jobs.py): the dialogs and the surfaces in the GUI thread; flattening, writePatchOFF and importFlatOFF in a worker thread with a progress bar and Cancel (cancelling before the patch is written leaves no file); newBase and the redraw in the GUI thread. Without a GUI it runs in one go and returns the base | analysis/makeflat.py |
| an interrogator is called and does what it does; makeFlat opens no figure | interrogators that act declare `background = True` (makeFlat): they get the window's job runner, no graph window opens, and a click is refused with a status-bar message while another job runs. viewGet 'mouseDownBaseCoords'/'mouseDownScanCoords' (were "not ported") are kept by run_interrogator as mouseDownHandler keeps them | plot/interrogators.py, gui/logic.py, gui/mainwindow.py, core/viewget_session.py |
| the interrogator popup lists mrGetPref('defaultInterrogators'): timecoursePlot, makeFlat, searchForVoxel | every registered interrogator: timecoursePlot, makeFlat, searchForVoxel first, then the analyses' | plugins/builtin.py |

Kept, although odd, because they decide the patch or its file: the patch's vertices are the
flood-filled ones in sortrows order of the mid-depth vertices, then the perimeter as walked; each
face lists its vertices sorted, so the flat triangles' winding is mixed, hence the X-Y flip decided
by a majority of faces; `linspace(0, 2*pi, n)` puts the first and last perimeter vertices on one
point; scaleConnectionMatrixToDist weights by the square roots of the edge lengths and findFaceArea
takes square roots again (find3DNeighbourDists has returned lengths, not squares, since 2002); the
flood fill meets the start node again in its second ring; the 10000-step limits; a radius that
takes in the whole closed surface fails, as in MATLAB (findBadPerimNodes on no perimeter).

## makeFlat: conformal and distance-preserving flattening, distortion readout (2026-11-25)

Not in MATLAB (the owner's request). makeFlat's flattenMethod popup offers, besides mrFlatMesh
(the default, unchanged: the files are still MATLAB's byte for byte), **conformal** and
**distance-preserving**; a flat's distortion can be measured and reported (a checkbox, off by
default); the flat base's
background can be its areal or angular distortion. All three flatten the same patch -- mrFlatMesh's
circular cut, now its own function (flatmesh/flatten.py `cut_patch_mfm`, then `solve_patch_mfm`
for mrFlatMesh) -- through a registry, flatmesh/methods.py `FLATTEN_METHODS` (name -> function of
the cut patch returning 2-D coordinates, file suffix, dialog help), so that mris_flatten can be
added as one more entry. No scipy: flatmesh/cholesky.py is a multifrontal sparse Cholesky with a
nested-dissection ordering (a 41k-vertex patch factors in 0.2 s, solves in 25 ms).

| what | how | where |
|---|---|---|
| conformal | least-squares conformal maps (Lévy et al. 2002), free boundary, the two boundary vertices farthest apart pinned, solved directly (relative residual ~3e-14), scaled to the patch's 3-D area. Discrete LSCM can turn over a tangle of tiny triangles (16 in one cluster of the example subject's Rad75 patch, where the map is compressed 50-fold): such a fold is re-embedded locally with Floater's mean-value weights inside a ring that is held, grown until nothing is turned over (there: 22 vertices moved, summary unchanged) | flatmesh/conformal.py |
| distance-preserving | mris_flatten's objective (Fischl, Sereno & Dale 1999): the mean squared *relative* error of the distances between each vertex and its neighbours, measured geodesically on the 3-D patch, plus a barrier on each triangle's flat/3-D area ratio (zero above 0.3, infinite at 0; weight 10) -- no triangle is ever turned over: each step stops at 90% of the step at which the first would (exact, a quadratic per triangle) and must lower the energy. Free boundary; starts from the conformal map (a fold-free mean-value Tutte map if that kept a fold). Minimised by L-BFGS preconditioned with a mesh Laplacian matched to the pair weights, factored once: SMACOF's step is the same gradient step with the Laplacian of *all* pairs, whose factor fills in ~100 times more (they reach 7 mm), so it would need tens of conjugate-gradient products per step instead | flatmesh/distance.py |
| the neighbours | every mesh edge (exact) and, from a hash-chosen quarter of the vertices, up to 12 neighbours per 1 mm distance band out to 7 mm: mris_flatten's "-distances 7 12" (12 at each distance out to 7 rings, ~7 mm at FreeSurfer's 1 mm spacing) in mm rather than rings, since a 0.7 mm mesh has up to 15 rings within 5 mm. ~40 pairs per vertex | flatmesh/geodesic.py |
| geodesic distances | the fast iterative method with Novotni & Klein's point-source update: exact on a plane (1e-13 when converged; to 1e-9 of the radius as run), 0.4% on a rolled sheet's chordal mesh, 3% at most against great circles on a 1.5 mm icosphere. Dijkstra's edge paths (mrFlatMesh's cut) are up to ~15% long. A pair whose geodesic passes through a boundary vertex bends round a notch of the patch's jagged edge; it counts only when the flat distance is *longer* (an isometric map makes it shorter), so that a developable patch has zero energy and zero metric distortion | flatmesh/geodesic.py |
| orientation | each new flat gets mrFlatMesh's handedness (makeFlat's winding check, X-Y flip) and the proper rotation (Procrustes, no scaling or reflection, vertices weighted by area) that best matches mrFlatMesh's flat of the same patch, which is always computed | analysis/makeflat.py `run_flatten` |
| file names | `<name>_conformal.off` / `<name>_distance.off` (any method suffix is added to a typed name too): MATLAB's patches are never overwritten. writePatchOFF's format with the same header and patch2parent as mrFlatMesh's (checked against MATLAB's file of the same patch), so MATLAB's importFlatOFF loads them | analysis/makeflat.py |
| distortion readout | per vertex: areal = log2 of flat/3-D area (a third of each triangle's), normalised so the patch's ratio is 1; angular = log2(s1/s2) of each triangle's 3-D -> 2-D Jacobian, area-weighted to the vertices; metric = mean relative error of its neighbour distances (the same pairs for every method). One line per flat -- median/95th percentile of |areal|, angular and metric, folds, flat/3-D area if not 1, method run time -- through mlr.disp (the log) and the status bar; the numbers in the base: `coordMap.flattenMethod`, `coordMap.distortion` (struct: method, summary, seconds, arealMedian, areal95, angularMedian, angular95, metricMedian, metric95, metricMean, folds, areaRatio, nPairs, neighbourRadius; isbase keeps unknown coordMap fields). Optional since 2026-11-25 (the owner's choice): makeFlat's dialog has a checkbox measureDistortion, off by default, since the geodesic neighbours cost +1.4 s for an 8k-vertex patch, +5 s for 16k, +11 s for 41k. Off, nothing only the readout needs is computed (for mrFlatMesh not even the Patch; no neighbour pairs unless the method needs them, as distance-preserving does), no line is said and coordMap.distortion is not stored (coordMap.flattenMethod always is); a distortion map chosen as baseValues measures it regardless. The checkbox is stored nowhere MATLAB reads | flatmesh/distortion.py, analysis/makeflat.py |
| base image | makeFlat's dialog has a baseValues popup, and importFlatOFF's (Import flat) offers 'areal distortion' and 'angular distortion' besides curvature and thickness, for any flat patch -- MATLAB-made ones too (computed from the patch against the mid-depth surface, interpolated as the curvature is). Never thresholded; clip fixed at [-1 1] (half to double the area) and [0 1] (up to a 2:1 stretch) so flats compare, range widened to include it | io/flat.py |

Validation (2026-11-25; tests/test_flatten_methods.py, tests/test_makeflat.py). A plane sheet rolled
onto an 8 mm cylinder and cut by mrFlatMesh's cut (20 mm): conformal and distance-preserving have
|areal|, angular and metric distortion 0.00/0.00/0.0% (median and 95th percentile); mrFlatMesh
0.23/0.79, 0.78/1.18 and 15%/24%. A 25 mm cap of a 30 mm sphere: conformal angular 0.01, areal
0.10/0.19, metric 3.5%/6.1%; distance-preserving areal 0.02/0.06, metric 1.6%/3.4%, angular
0.06/0.14. Real patches (median/95th percentile over vertices; seconds of the method alone; no
folds in any):

| patch (vertices) | method | \|areal\| | angular | metric | s |
|---|---|---|---|---|---|
| example subject, left 77_44_114 Rad45 (8096) | mrFlatMesh | 0.54/1.68 | 0.50/1.29 | 22.3%/62.3% | 0.3 |
| | conformal | 0.80/2.79 | 0.07/0.18 | 26.3%/70.2% | 0.1 |
| | distance-preserving | 0.11/0.34 | 0.30/0.81 | 7.2%/14.8% | 4.3 |
| example subject, right 114_53_118 Rad45 (8611) | mrFlatMesh | 0.46/1.43 | 0.44/1.31 | 20.0%/52.6% | 0.3 |
| | conformal | 0.77/2.11 | 0.07/0.18 | 23.3%/63.8% | 0.1 |
| | distance-preserving | 0.09/0.29 | 0.27/0.70 | 6.4%/13.0% | 4.1 |
| example subject, left 83_49_122 Rad45 (8967) | mrFlatMesh | 0.50/1.63 | 0.54/1.35 | 21.1%/58.6% | 0.4 |
| | conformal | 0.79/2.62 | 0.07/0.19 | 23.4%/75.0% | 0.1 |
| | distance-preserving | 0.10/0.36 | 0.32/0.85 | 7.5%/15.9% | 5.2 |
| example subject, right 111_55_129 Rad45 (9036) | mrFlatMesh | 0.49/1.45 | 0.47/1.33 | 20.2%/44.6% | 0.3 |
| | conformal | 0.89/2.46 | 0.07/0.18 | 26.2%/78.7% | 0.1 |
| | distance-preserving | 0.10/0.31 | 0.30/0.71 | 7.1%/13.5% | 5.2 |
| example subject, left 88_45_123 Rad75 (20984) | mrFlatMesh | 0.79/2.10 | 0.48/1.23 | 29.3%/84.0% | 1.2 |
| | conformal | 1.05/2.71 | 0.07/0.17 | 30.9%/71.5% | 0.3 |
| | distance-preserving | 0.16/0.54 | 0.47/1.33 | 11.3%/23.0% | 21.9 |
| 7T subject, left 106_27_84 Rad45, 0.7 mm (16446) | mrFlatMesh | 0.48/1.53 | 0.61/1.32 | 21.3%/60.5% | 0.6 |
| | conformal | 0.91/2.39 | 0.06/0.16 | 27.8%/72.1% | 0.2 |
| | distance-preserving | 0.09/0.30 | 0.29/0.72 | 6.7%/13.7% | 10.6 |
| 7T subject, left 106_27_84 Rad75, 0.7 mm (41064) | mrFlatMesh | 0.79/2.09 | 0.63/1.32 | 31.5%/79.1% | 2.3 |
| | conformal | 1.39/2.95 | 0.05/0.14 | 39.4%/94.4% | 0.5 |
| | distance-preserving | 0.16/0.54 | 0.44/1.27 | 10.7%/21.8% | 50.4 |

The distance-preserving times include the conformal start and the geodesic neighbours (2-11 s);
the whole makeFlat job adds the cut and mrFlatMesh's flat (1-4 s) and the import (~1 s): 12 s for
the 16k-vertex 45 mm patch, 54 s for the 41k-vertex one, in the sandbox (Python 3.10, numpy 2.2).
The barrier's setting matters on large patches: with weight 1 and threshold 0.1 the stress
squeezed some triangles of the 41k-vertex patch to 1e-11 of their area, every later step was
limited by them, and after 600 iterations the energy was 6 times what the setting above reaches in
375 (metric 28% against 10.7%).

## Flat Viewer and Surface Viewer (2026-11-25)

Plots > Flat Viewer / Surface Viewer (plot/viewers.py; mrLoadRetGUI's flatViewerMenuItem_Callback,
mrFlatViewer.m, mrSurfViewer.m) and the 3-D views beside File > Base anatomy > Import surface /
Import flat. The windows draw a 3-D scene (plot/scene3d.py) with vispy (gui/scenewindow.py)
instead of a MATLAB figure; every number they show is computed without Qt.

**Fixed on purpose**

| MATLAB | mrPyTools |
|---|---|
| The viewers put the surfaces in array coordinates with the anatomy's header as cbiReadNifti reads it (mlrImageReadNifti), whose stored pixdim(6:8) is 0 for the example subject's anatomy, while importSurfaceOFF and makeFlat's importFlatOFF(params) make the bases with mlrImageReadNiftiHeader's, where it is 1: for those bases every node of the viewer is one voxel off on each axis -- in the 3-D anatomy view the surface outlines sit a voxel off the image, and the 'Current overlay' patch colouring and the ROI overlay read the overlay and the ROIs a voxel off. (A flat made by File > Import flat -- importFlatOFF without params -- is built with the viewer's own header and matches it; that placement is the error there: "Flat patch import") | the convention of the base's own header, which keeps the header its coordinates were made with: pixdim(6:8) = 1 (importSurfaceOFF, makeFlat, mrPyTools' imports) gives mlrImageReadNiftiHeader's placement; another value (a flat from MATLAB's File > Import flat) puts the surfaces (1 - pixdim(6:8))/voxel size voxels lower, where that base has them, with a warning naming the base and `mrpytools fix-base-origin`; less the base's FreeSurfer offset correction (coordMap.offsetCorrection; for the import previews the dialog's checkbox). The viewer's coordinates are the base's coordMap exactly (all four surfaces of the example session's `*_left_WM` base; a menu-made flat's world2array in tests/test_viewers.py). `flat_viewer_command(v, matlab_coords=True)` (and the viewers' `matlab_coords`) reproduce MATLAB |
| The quick flat (a flat base whose .off is missing) compares the flat's array coordinates with the parent surface's *world* coordinates (loadSurfOFF's, never transformed): two voxels apart on each axis at 1 mm. On the session's two flat bases it misses 2.3% / 0.5% of the real patch's vertices and adds 17% / 26% | the parent's vertices are put in array coordinates first (as the flat base was made): all of the real patch's vertices, 6% extra at its border. The vertex and triangle sets are otherwise MATLAB's (a triangle with two or three matched vertices is listed two or three times, as `find` on `ismember(tris, vtcs)` lists it). `world2array=None` in `quick_flat_surface` reproduces MATLAB |
| The quick flat looks for the parent surface in coordMap.path, the flat file in viewGet baseCoordMapPath (which finds the surfRelax folder when coordMap.path has moved) | both in baseCoordMapPath; and when neither file is there the folder is asked for, as MATLAB asks for a surface base (MATLAB shows nothing then, with '... is not a flat file' in the command window) |
| mrFlatViewer's slice slider goes to 256 whatever the anatomy's size; a slice beyond it fails (index error). mrSurfViewer reads slice 0 before clamping it | clamped to the anatomy |
| mrSurfViewer: 'Same as surface' chosen as a coordinate surface tries to load a file of that name and leaves no coordinate surface (that view goes blank) | the display surface |
| mrSurfViewer drops the curvature file it is given and offers the matching .vff files in directory order | the one given goes on top (from the menu: the base's) |
| mrFlatViewer, a curvature that does not match: the popup goes back to its first entry but the curvature shown stays (the reload goes to a surface field, a typo for 'curvFileName') | the first entry's curvature is loaded |
| mrFlatViewer's 3-D anatomy view with the current overlay as patch colouring: a patch vertex without overlay gives plot a NaN colour (an error) | drawn in the default dot colour (white on the white matter, yellow on the gray) |
| The areal-distortion colourings compare the surfaces' triangle areas in *array* coordinates (voxels squared) with the flat's in mm squared: right at 1 mm, but at 0.7 mm every ratio -- and the 'Stretch' / 'Compression' / 'Distortion' numbers of the title -- is half what it is, and which triangles count as stretched shifts | the surfaces' coordinates times the voxel size (mm); `matlab_coords=True` keeps MATLAB's |
| getTriangleArea: a degenerate triangle can make Heron's p(p-a)(p-b)(p-c) slightly negative: an imaginary area, and the colours that follow fail | the modulus, sqrt(\|q\|) (none in the session's patches) |
| mrFlatViewer caches the ROI overlay per surface and never recomputes it, also after the surfaces were switched | recomputed when the surfaces change |
| 'Current overlay' with several overlays selected: squeeze gives N x 3 x n colours and the assignment fails | the first overlay's colours |
| A mrFlatViewer of a flat whose parent surface name is stored without its path lists the flat itself twice in its popup (once without, once with .off) | once |
| mrFlatViewer given an anatomy (from the menu: the base's anatFileName) loads every valid anatomy of its list in turn and keeps the last -- another file when the folder holds several, whose array coordinates the surfaces are then put in (and whose slices are shown) | the anatomy given is loaded and heads the popup; without one, MATLAB's choice (`matlab_anatomy_order=True` of `FlatViewer` / `flat_viewer_command` / makeFlat: MATLAB's always) |
| mrSurfViewer: 'Same as surface' as a coordinate surface keeps the surface initHandler copied when another display surface is chosen, so the coordinate view shows the old surface although importSurfaceOFF then takes the new display surface as the coordinates | the coordinate surface follows the display surface (what the import will use) |
| mrFlatViewer's initHandler tries the first curvature file once per candidate (``curv{1}``: the loop's index unused), so a first .vff of another length ends the viewer ('Could not find a matching .vff curvature file') although a later one matches | the first .vff of the parent's length is loaded and heads the popup (makeFlat's dialog follows since 2026-11-29; before, it stopped as MATLAB does) |
| a patch given by a radius (makeFlat's): the patch view's ROI overlay is computed once and kept, so after a new radius or start point it has the first patch's length (the ROI patch is then not drawn, MATLAB warning about its colour data, or colours other vertices when the lengths agree) | made again for each new patch (the surfaces' overlays are kept, as they do not change) |
| a patch given by a radius: a rotation typed into the text box under a slider (editHandler) in the patch view runs dispVolume(3, hPos) -- anatomy slice hPos replaces the patch, an index error for hPos < 1 -- where the slider turns it | the rotate / tilt rows (one row stands for a slider and its text box) turn the patch as the sliders do |
| 'Find file' in a file popup puts the new list into the wrong control: the dialog's controls are found by guiloc indices (guiloc.filenames = 3, 4 with a view) that count neither the off-by-one of switchFile nor, in makeFlat's dialog, the radius / x / y / z rows. switchFile reads `varentry{whichSurface+1}` (for the outer surface patchColoring's entries, for the inner one the displayROIs box or the path) and writes the file and that list into `varentry{guiloc.filenames+whichSurface}` -- flatFileName for the outer surface; for the inner one makeFlat's radius field (Plots > Flat Viewer: the outer popup); for the curvature, by the surface shown, makeFlat's flatFileName, radius, x or y field (mrFlatViewer.m:1257-1263) --, and switchAnatomy into `varentry{guiloc.filenames+5}`, makeFlat's z field (right for a real flat; mrFlatViewer.m:1160-1166). The file's own popup keeps 'Find file', and the field written holds the file name (OK then returns it as flatFileName, radius or z). In makeFlat's dialog a listed surface or curvature that does not load reads the radius / x / y field's text as a list and errors | the file found joins its own popup (Plots > Flat Viewer, a modeless dialog rebuilt in place) or, in makeFlat's modal dialog, whose popups cannot take a new entry, is asked for when the dialog closes with OK, as the import dialogs ask, and then used; no other field changes |
| a patch given by a radius: an x / y / z typed below 1 is refused and the field gets back varinfo.value -- the value last *typed* into it, or its first one --, which mrParamsSet never updates (mrParamsDialog.m:591-606): a refused x shows the last typed x again, unsnapped, a refused y or z its first value although setFlatStartPoint may have moved it since, and setFlatRadius then names the patch with what the fields show -- a name that does not say where the patch is centred | the field gets back the value it showed (the dialog keeps what mrParamsSet sets: the snapped one), so the x / y / z shown, and the name, are always the start vertex's |
| the graph window closed while the dialog is open: gFlatViewer.f is a Figure object (selectGraphWin / newGraphWin: `h = figure`; closeGraphWin deletes it), so the next edit's dispSurface / dispVolume, `figure(gFlatViewer.f)`, errors on the deleted object and nothing is drawn any more (mrSurfViewer the same) | the window opens again at the next edit |

**Kept on purpose**: the curvature colours -- mrSurfViewer's gray(256) through CLim [-1.2 1.2]
(scaled CData), mrFlatViewer's clip at +-1.2 *then* stretch to the curvature's own range (a patch
whose curvature stays inside +-1.2 gets more contrast than the surface); getPatchColoring as it is
(flattenDistribution writes the bins into the sorted array, so the last few values -- fewer than
the 10 bins -- keep a sorted value; patches of fewer than 10 vertices are not binned at all;
"intermediate values turn to gray" leaves exactly 0.5 gray; areal distortion sets each vertex to
its last triangle's value); the titles of the distortion colourings ('Stretch: max=...x median=...x
mean=...x', NaN where no triangle is stretched; degenerate flat triangles give maxima of 1e13 as in
MATLAB); setViewAngle's 91 for 90 degrees and its camup flip beyond +-90; slice 127 when the 3-D
anatomy view opens and the rotation reset when it is left (switchToVolume / switchToSurface);
mrSurfViewer called with one file looks for its anatomy among .hdr files only and asks for a .nii;
mrSurfViewer's overlay argument draws the curvature itself as a colour under the overlay
(clamped to 0-1); computeROIOverlay's `if roinum ~= selectedROI`: with several ROIs selected the
selected ones take selectedROIColor, and with none selected `roinum ~= []` is false, so every ROI
is drawn in selectedROIColor (unless it is 'none') -- unlike the main window, which colours only
the selected ROI.

Kept too, for a patch given by a radius (makeFlat's, 2026-11-29): its patch view is turned by the
sliders and reset to view(0, 0) by switchToFlat whenever refreshFlatViewer shows it again -- after a
new radius, start point, file or the ROI box --; a new colouring redraws it with dispSurface alone,
whose imagesc(0) leaves it seen from above with y down (View [0 90], YDir 'reverse') until a slider
turns it -- unless the 3-D anatomy was shown before: dispVolume's 'hold on' stays for good, and
imagesc(0) then changes neither the view nor YDir (a real flat's patch view, always seen from
above, then keeps the YDir setViewAngle left: after a surface view it is drawn y up). **This
view-state model (FlatViewer's `_held` / `_top` / `_ydir`, which Plots > Flat Viewer's real flats
follow too) is MATLAB's: flatviewer_check (his run of 2026-11-30, R2025b Update 7) recorded the
axes after every step of makeFlat's dialog (part B: 18 steps on the flat base, one on the surface
base) and of a real flat's sequence Patch, 3D Anatomy, Inner, Patch, a colouring (part C), and at
each MATLAB's figure shows the picture the port's window shows** -- the same View, YDir, NextPlot
('add' exactly from the 3-D anatomy on: the port's `_held`), sliders and camera, compared as the
screen directions of the data axes (tests/test_flatviewer_reference.py; Plots > Flat Viewer on the
session's flat base through part C's sequence too). What MATLAB shows: the surfaces and a turned
radius patch as setViewAngle turns them (from the front at 0 / 0: x right, z up); the patch from
above after a colouring (B steps 4, 6, 7) and a real flat's patch (C step 1): x right, y down, the
camera on the +z side; the 3-D anatomy: imagesc's picture (the first array axis down, the second
right); after the anatomy, the radius patch's colouring keeps the turned view (B step 10) and the
real flat's patch is seen from above with y up (C steps 4, 5). The camera properties MATLAB reports
are data coordinates and a reversed axis is mirrored before the camera looks, so the view from
above with YDir 'reverse' reads CameraUpVector [0 -1 0] -- imagesc's own 2-D view, y increasing
downward (its automatic value after dispVolume's `cla reset`; in a patch view the same vector
frozen by dispSurface's camup('manual'), mode 'manual') -- which is the port's view from above (up
+y in the window) of the data mirrored in y; on held axes view([0 90]) turns setViewAngle's camup
[0 0 1] into [0 1 0] with YDir 'normal': y up, the port's view from above unmirrored. Still
pending MATLAB's check (not recorded; modelled by the same code): a real flat's patch shown right
after the 3-D anatomy (held, YDir 'reverse': y down); a real flat's patch after a surface tilted
beyond +-90 (camup [0 0 -1]) on held axes, where view([0 90]) is taken to give [0 1 0] as it does
from [0 0 1]; a colouring after a turn with the mouse (rotate3d). The areal distortion colourings compare
the parent's triangles with the patch's, which are the same 3-D
triangles in world coordinates (ratios 1 but for rounding: 'Distortion: max=1.00x ...'), offered as
MATLAB offers them; setFlatRadius names the patch with the x / y / z the dialog shows -- the
snapped ones, since every accepted edit of them runs setFlatStartPoint first (MATLAB's refused
entry can bring back an unsnapped one: "Fixed on purpose" above) -- and setFlatStartPoint with the
snapped ones; a radius typed as a fraction is named as sprintf's %i writes it ('Rad4.550000e+01'),
one of Inf (minmax=[1 inf] lets it through) 'RadInf'.

**Unavoidable / presentation**

| MATLAB | mrPyTools |
|---|---|
| the viewer draws into the graph window (selectGraphWin), replacing the plot there | a window of its own ('mrSurfViewer', 'mrFlatViewer'; the import previews 'Import surface (mrSurfViewer)' / 'Import flat (mrFlatViewer)'): one viewer of each kind at a time, as MATLAB's one global each; closing the main window closes the viewers (dialog and window), and a closed viewer lets go of its surfaces and view |
| the two rotation sliders and the slice orientation popup are uicontrols in the figure | rows of the dialog (rotate, tilt, slice, sliceOrientation), always shown; and the view turns with the mouse (MATLAB's rotate3d) -- the dialog's rotate and tilt follow, and a typed angle moves the view from wherever the mouse left it |
| from the menu the dialog is modal (uiwait), but other figures, the main window included, stay usable | modeless (the same, in Qt); OK and Cancel close the viewer. The import dialogs wait for their answer, as MATLAB's do; with their preview they float beside it (not Qt-modal: on macOS a window-modal dialog is a sheet fixed to the main window) and the main window is disabled until they close, so the preview can be turned |
| getPatchColoring runs at every redraw (dispSurface, dispVolume), so 'Current overlay' follows the main window's overlay at the next redraw | at every redraw but a turn of the view or a slice step |
| camva(7) | orthographic like MATLAB's axes (camva only zooms them); the scene is fitted to the window, a 2-D view exactly. The window centres the scene's bounding box; MATLAB looks at CameraTarget, which is the box's centre too, or the vertices' mean ([0 0 0]) when setViewAngle's camtarget([0 0 0]) is followed by a view() that does not change the View (flatviewer_check: the second setViewAngle(0, 0) of initHandler, a new radius on held axes, the surfaces after switchToSurface) -- the picture then sits up to ~3 mm off the port's on a 100 mm surface |
| the ROI overlay is a second patch with FaceAlpha 0.4 over the surface | blended into the vertex colours at 0.4 |
| the 3-D anatomy view of mrFlatViewer keeps its axes and tick labels | no axes |
| the dialog's path field is empty from the menu (MATLAB has cd'd into the folder) | the folder |
| makeFlat's mrFlatViewer: the dialog 'Set parameters for flat patch' is modal (uiwait) and the figure's two sliders stay usable beside it | the sliders are rows of the dialog (rotate, tilt, slice); a turn of the view with the mouse shows in them at the next edit of any field, since the viewer reaches a modal dialog only from inside its callbacks (mrParamsSet = `mlr.ui.params_set`); the window is 'makeFlat (mrFlatViewer)', closed with the dialog |
| switchFile in the 3-D anatomy view sets whichSurface before refreshFlatViewer, so dispSurface runs without switchToSurface and turns the surface by the horizontal slider's value -- there the slice number | the rotation stays (the slice is a row of its own) |
| once the 3-D anatomy was shown ('hold on'), cla keeps the axes' title: a colouring without one (Uniform ...) leaves the last distortion colouring's title | the colouring's own title (none) |

Not ported: mrSurfViewer's volume editing (switched off in MATLAB: editableVolume = 0).
mrFlatViewer for a patch given by start point and radius -- makeFlat's -- is ported since
2026-11-29 (the rows above, and "makeFlat and mrFlatMesh"); with it the outer surface popup
leaves out the surfaces the inner one offers, as MATLAB's does (the example subject's Inf surface
was offered in both).

## 3D Viewer (renderIn3D) (2026-11-25)

Plots > 3D Viewer (plot/render3d.py, plot/voxelmesh.py; GLM_v2's renderIn3D.m, added to the menu
by GLM_v2Plugin.m:271). renderIn3D draws voxels, not isosurfaces: an ROI's cube edges or the
outside faces of its voxels, the overlays' voxels as cubes, the base's slices around the ROIs or a
surface base's two surfaces. The geometry is MATLAB's (makeCubeFaces' faces in its unique/setdiff
order, convert2baseCoords); the window draws a 3-D scene (plot/scene3d.py) with vispy, every
number computed without Qt. The comparison with MATLAB's own figure is
validation/render3d_check.m + tests/test_render3d_reference.py.

**Options**

| MATLAB (the default) | the option |
|---|---|
| Each overlay's colours span its *clip* as the edit boxes round it (`str2num(num2str(overlayClip))`; its 3-D Min/Max sliders span exactly that clip), not the colour range the main window uses (overlayColorRange / overlayRange, setRangeToMax...): co with clip [0.2 1] and range [0 1] gives a voxel of 0.6 colormap row 128 in 3-D, row 154 in the main window. The 3-D figure has no colour bar: the dialog's 'colorRange' row shows the range used | `render_in_3d(v, colors='main window')`: the main window's colour range (render/overlay.py's rules; setRangeToMax and setRangeToMaxAroundZero over the voxels shown in 3-D) |
| An alpha overlay is scaled by its clip, not clamped to 0-1 (the voxels its masks exclude get alpha 0 either way); a setRangeToMax one has that clip narrowed to its values over the whole scan -- on a flat base the whole flat map at the depths shown -- where it passes its own mask, taken before renderIn3D keeps the voxels in the box | `colors='main window'`: the main window's -- the alpha overlay's range (setRangeToMax: its clip narrowed to its values where the overlay is shown, here the voxels in the box), clamped to 0-1 |

**Fixed on purpose**

| MATLAB | mrPyTools |
|---|---|
| On a volume base the ROI voxels "outside the base anatomy" are found by comparing the *scan* coordinates with the base's dimensions: on a base whose axes are not the scan's -- the example session's tseries base, 168 x 54 x 204 against scans of 168 x 204 x 54 -- all 1572 voxels of lV1 are removed and renderIn3D then fails | the voxels whose centre (in base coordinates) lies outside the base; none on that base, none on anat01_mr_0050 (where MATLAB's test removes none either). `fix_outside_voxels=False` reproduces MATLAB; when every voxel goes the warning says they lie outside the base (by MATLAB's test), not that the ROIs have no voxel in the scan, and an ROI emptied that way says so in its row of the dialog |
| Crashes: visible ROIs without a voxel in the scan (min of an empty box); a flat base (setBaseVisibility sets the side slices a flat does not have: an error at the end of renderIn3D and at every turn of the view); a surface base whose cortical depth is one value (`corticalDepth(2)`); several current overlays with alpha overlays (viewGet alphaOverlayExponent gives a vector and `.^` fails; before that, the setRangeToMax test asks viewGet for the colormapType of the whole list of alpha overlays, and the range is taken over every alpha-overlay column at once); an analysis without a current overlay; a group without scans | a warning and nothing drawn for the first and the last two; the flat's image on the far side of the view; both surfaces at that depth; each overlay's own exponent, and each alpha overlay's own colormapType and range (the same as MATLAB's with one current overlay, the only case in which its alpha overlays work) |
| `lighting phong` (renderIn3D.m:564): MATLAB R2025b still accepts it (render3d_check's probe on the owner's Mac, 2026-11-27: no error, FaceLighting stays 'phong'); MathWorks no longer recommends 'phong', and in a MATLAB that refuses it renderIn3D would stop there -- before XDir 'reverse', the Reverse X Axis box, rotate3d and the azimuth and elevation controls, the two camlights and the last save of its state (render3d_check probes this MATLAB: ref.probe; it then runs renderIn3D with 'phong' as 'gouraud') | lit per vertex, as gouraud lighting is |
| No limit on the number of overlay cubes: 'Show all voxels' with a permissive clip in a large box asks for hundreds of thousands of cubes (MATLAB's makeCubeFaces alone builds 12-column rows for six faces a voxel) and runs out of memory | more than 250,000 cubes (about 0.5-1 GB) are not drawn: a warning the first time and a line under the view say how many and what brings the number down ('Restrict to ...', Min.); `render_in_3d(v, max_cubes=...)` changes the limit (0: none) |
| The azimuth and elevation sliders and boxes fail: changeView tests `isnumeric(handle)`, false for graphics objects since R2014b, and then reads `eventdata.Axes` of a uicontrol event (only rotate3d's callback works) | they turn the view (rounded, as MATLAB's changeView rounds) |
| Every overlay unticked in the list: blendOverlays leaves the previous cubes in d and divides their colours by the alpha again | no cubes |
| Show Base unticked: the next turn of the view (setBaseVisibility) shows three slices again, and Reverse X Axis one | the slices stay hidden until Show Base is ticked |
| A clip typed below the clip's minimum (or above its maximum) puts the limit back into the box but keeps the clip that was applied before; for the maximum the limit goes into the *min* box (a typo), and the alpha overlay's boxes are put back to the overlay's clip, not the alpha overlay's | the limit goes back into the box typed in and is applied |
| A flat base's image is a surface of its pixel centres without the row and column the volume slices get: each pixel is drawn half a pixel off along both axes and the box's last row and column are missing | the pixels centred on the flat's voxels, as the volume slices are |

**Kept on purpose**: the ROIs at scan resolution (getROICoordinates in the current scan; on a flat
base the flat-map voxels -- row, column, cortical depth -- whose base voxel is in the ROI);
'Perimeter' is the cube edges that belong to one voxel only (on a flat side of an ROI no line is
drawn), 'Grid' every edge once, 'Opaque' the faces not shared by two voxels, drawn with their edges
in the ROI's colour; each ROI in its own colour (not the main window's selected-ROI colour); the
box around all visible ROIs (floor/ceil; clamped to the base on a volume base only) and 'Show all
voxels' meaning every overlay voxel in that box; the clip values rounded as the boxes show them
(`str2num(num2str())`, also for the colours); once a clip box is used the
voxels at the limit go (`<=` / `>=`; maskOverlay's first mask keeps them); a face two cubes share
drawn with the first cube in renderIn3D's alpha order -- the lower alpha, since MATLAB R2013a's
unique keeps the first occurrence (before R2013a: the last, the higher alpha, as the comment "this
will be important when removing duplicate cube faces" intended); alphas above 0.985 drawn as 1; the
cubes' opacities shown through the figure's alphamap -- MATLAB's default, 64 opacities from 0 to 1,
with renderIn3D's ALim [0 1]: index `fix(alpha*64)+1`, so 0.5 shows as 32/63 = 0.508 and anything
from 63/64 up as 1 (render3d.py `displayed_alpha`; the surfaces' scalar FaceAlpha is not mapped); the
cubes treated as opaque (shared faces left out) only when every alpha is exactly 1 -- and always on
a flat base, so that there a translucent overlay shows its outside faces only; several overlays
blended as premultiplied colours `c*(1-c') + c'` (a screen of the colours) with alphas `a*(1-a') +
a'`; the flat's daspect from `[1/3 1/3 meanThickness/corticalDepthBins]` with meanThickness the mean
*squared* distance between the inner and outer coordinates (in voxels: the depth axis drawn about
2.3 times too thick for the example subject); on a flat the ROI voxels from getBaseSlice's coordinates (rotated
'nearest') and the overlay from getBaseSpaceOverlay's (rotated 'bilinear'), and a flat voxel whose
linear resampling is NaN while its nearest mask passes shown in the colormap's first colour when
another overlay has a value there; the lights fixed in the axes when made (camlight(90,45),
camlight(-90,-45) of view(3)), not following a turn of the view; maskOverlay's cast to
defaultPrecision.

**Unavoidable / presentation**

| MATLAB | mrPyTools |
|---|---|
| the controls are uicontrols in the figure | rows of a modeless dialog 'RenderRois3D' beside the window 'renderIn3D' (closing either closes both, and closing the main window closes them; one figure at a time, as the graph window it replaces; a closed figure lets go of its data): the ROI and overlay listboxes are a checkbox per ROI and per overlay, the sliders numeric fields with arrows (the clip's step 1% of the chosen overlay's clip range, as the slider's, and the alpha overlay's of its clip -- choosing another overlay alone rebuilds the dialog in place with its step; alpha 0.1; azimuth 15, elevation 10 within +-90; a surface's depth the coordMap's depth step); the clip boxes are disabled while several overlays are chosen, as MATLAB disables them; a 'colorRange' row (not editable) shows the range the colours span, since the figure has no colour bar |
| lighting phong (accepted by R2025b; how MATLAB shades it was not measured) with two 'local' camlights; AmbientStrength .5 and SpecularStrength .3 on the cubes, MATLAB's defaults elsewhere; 'reverselit' back faces | MATLAB's material parameters with OpenGL's lighting model (Blinn-Phong: the highlight from the half vector; the reflection-vector form gives far smaller highlights for the same exponent -- 30 degrees off the mirror direction, 0.24 against 0.71), per vertex -- each cube or ROI face has its own four vertices, as in MATLAB's patches, so per face; per vertex for a surface -- computed into the colours; the two lights taken as directional (MATLAB's are at the camera's distance, so their direction changes by a few degrees across the box); recomputed when the view stops turning (during a drag the highlights stay where they were). Not compared with MATLAB's pixels |
| transparency with MATLAB's own sorting | a translucent mesh drawn after the opaque items without writing depth, its faces ordered back to front for the view, and translucent meshes (the cubes, a surface) ordered back to front among themselves by their centres (again when the view stops turning) |
| 'Opaque' ROIs: one patch whose edges MATLAB draws over its faces | the lit faces and the edges are two items at the same depth: the faces are pushed back a hair (OpenGL's polygon offset), so the edges show in front |
| axes with grid, ticks and the labels X, Y, Z; axis tight vis3d | no axes; XDir, daspect, view(3) and the axis-tight extent (the window fits the camera to it once: hiding a slice does not refit the view, and Reverse X Axis keeps the zoom, as MATLAB's camera view angle stays) as MATLAB's |
| the ROI patches of Perimeter and Grid are 2-point polygons | lines |
| tic/toc and fprintf in the command window | mlr.disp messages (the log) |

## Multiple base display and surface contours (2026-11-28)

What refreshMLRDisplay draws for the flags the mlrAnatomy plugin's "Multiple base display" panel
sets (render/multibase.py, render/surfcontours.py, render/display.py; the main window's 3-D views
as scenes: gui/mainscene.py). With ``baseMultiDisplay`` a surface base is drawn into the 3-D axes
of the current surface, or of a volume's multi-axis display, coloured with its own overlays and
ROIs, with its own ``baseAlpha`` (refreshMLRDisplay.m:168-181), its vertices taken into the
current base's frame by getBaseSurface (:598-625); with ``baseMultiDisplayContours`` its WM/GM and
GM/CSF boundaries are drawn as lines over every volume slice shown as an image
(displaySurfaceOnVolume / computeIntersection, :1013-1217). ``baseOverlay`` / ``baseOverlayAlpha``
were already honoured (render/overlay.py add_base_overlays). The comparison with MATLAB is
validation/anatomy_check.m (sections B and C) + tests/test_multibase_reference.py. (The example
session's mrLastView.mat stores baseMultiDisplayContours = 1 for its `*_left_WM` base: its volume bases
now show that surface's contours, as MATLAB shows them.)

**Kept on purpose (MATLAB quirks reproduced)**

| MATLAB | mrPyTools |
|---|---|
| The GM/CSF contours are drawn only when the WM/GM contours of that surface are not empty (:1073 tests `contoursWM` twice, a typo): a slice that cuts only the pial surface -- the top of a gyrus, the top slices of the brain -- shows no line | the same by default; `surface_contours(..., gm_requires_wm=False)` draws them |
| A contour breaks into separate cells where the two triangles sharing an edge lie on opposite sides of it: each computes the edge's crossing from its own lone vertex, the two doubles need not be equal, and the chaining (`ismember(...,'rows')` on exact doubles) does not join them. What is drawn is the same, only the number of line objects differs | the same chaining and arithmetic, so the same cells wherever the vertex coordinates are MATLAB's doubles. They are not always: MATLAB's `base2surf\X` (mldivide's LU solve) and numpy's solve may round the vertex transform differently in the last bit, and that alone changes the cells (in a test with `inv` against `solve`, 46 of 56 contour sets of the example surfaces had other cells: 589 against 609 lines). tests/test_multibase_reference.py therefore checks the geometry within 1e-9 and the chaining exactly on MATLAB's own points |
| `cSurf` (the colour pair of a surface) counts only surfaces whose contours were not cached | counted for every contour surface; with MATLAB's `numberDifferentColors = 1` every surface gets [.9 .4 .9] / [.4 .7 .9] either way |
| The rotation of a volume slice that is not a multiple of 90 draws no contours, with a warning at every redraw; a displayed base without base2mag likewise | the same warnings (`mlr.warn`) at every redraw, nothing drawn |
| computeIntersection's branch for other rotations ("not tested") rotates about the origin and leaves the homogeneous 1 as a third column of the coordinates | kept as written in `compute_intersection` (unreachable from the display, which returns first) |
| In the 3-D-only multi-axis mode the slices' dispBase draws nothing (hAxis = []): no contours there; the 3-D panel never shows contours | the same (the parts of mode 2 have empty `surfaceContours`) |
| getBaseSurface draws a multiDisplay surface at its cortical depth between innerCoords and outerCoords (WM and GM), while the current surface is drawn between innerVtcs and outerVtcs (WM and the inflated surface) | the same |

**Fixed on purpose**

| MATLAB | mrPyTools |
|---|---|
| Each multiDisplay base's dispBase draws the colour bar again (dispColorbar is true at every call), so the colour bar left on screen is the last multiDisplay base's while the current base is coloured with its own: with a setRangeToMax overlay the bar shows the range of the *other* surface's vertices -- the current hemisphere coloured over its values, the numbers under the bar those of the hemisphere drawn beside it -- and with a base overlay on that base no bar at all (addBaseOverlays: cmap = []) | the colour bar of the current base -- of the axial slice in the multi-axis display, the bar MATLAB draws before its loop over the multiDisplay bases --: refresh_display's `colorbarCmap` / `colorbarRange` (the fields the window shows, rather than `out.cmap`). `refresh_display(v, matlab_colorbar=True)`, or render/display.py `MATLAB_COLORBAR = True`, gives MATLAB's |
| The multi-axis 3-D panel sets `daspect(1./baseVoxelSize)` on axes whose X holds base dimension 2 and Y dimension 1, so a voxel of dimension 2 is drawn as long as a voxel of dimension 1 and vice versa: visible only when the voxel sizes of dimensions 1 and 2 differ, as the planes and multiDisplay surfaces stretched by v1/v2 along X (relative to Y) | each axis scaled by its own dimension's voxel size, the true shape -- as the window has always drawn the panel (gui/mainscene.py `multi_axis_scene`'s aspect); the same picture for the user's data (isotropic anatomies, anat01_mr_0050 0.7 mm) and wherever v1 = v2 |
| The 3-D panel's slices are `surf`s over the voxel grid 1..n with 'FaceColor' 'texturemap', which stretches the n pixels of a row over the n - 1 voxel spacings: pixel k is centred at 1 + (k - 1/2)(n - 1)/n instead of k, the image shrunk by (n - 1)/n about its centre -- up to half a voxel off at the edges, visible only zoomed in, against the ROI lines and multiDisplay surfaces MATLAB draws at the voxel centres | each pixel centred on its voxel, as on the 2-D panels (gui/mainscene.py `slice_plane_transform`) |
| Crashes the redraw: a contour surface whose coordMap has no innerCoords, outerCoords or tris, or whose base2mag is empty (base2base [] in `base2surf\...`) | no contours for that surface |
| The contours are cached in the base cache under the base's and the surface's names, slice, orientation and rotation only: after a change of either base's sform they stay where they were until the cache is cleared | the memo's key also holds base2base and the surface's coordinate arrays (by identity), so the contours follow |

**Unavoidable / presentation**

| MATLAB | mrPyTools |
|---|---|
| Each visible ROI on a surface (the current one and every multiDisplay one: their dispBase calls displayROIs) is a separate patch of the whole surface, FaceVertexCData NaN outside the ROI and the ROI's colour in it, 'facecolor' 'interp', FaceAlpha 0.4: a face with a NaN vertex colour is not drawn, so the faces tinted are those whose three vertices are in the ROI | the same, as a translucent mesh per ROI (alpha 0.4, the ROI's colour; displayROIs' order) of those faces over the surface, whose polygon offset lets the patch win the depth test (gui/mainscene.py ROI patches). Until 2026-11-28 the window blended 0.4 of the ROI's colour into the surface's vertex colours instead, which also tinted the faces with only one or two vertices in the ROI: a one-face halo around every ROI |
| MATLAB's `inv` of a singular matrix warns ("Matrix is singular to working precision") and returns Inf: a multiDisplay surface whose base2base is singular (a degenerate sform of the current base or of that surface) gets non-finite vertices and is not drawn, and a contour surface with a singular sform intersects nothing | numpy's `inv` raises, which stopped the redraw: render/multibase.py and render/surfcontours.py catch it and do what MATLAB's Inf leads to -- the warning (the log), NaN vertices (gui/mainscene.py draws no face with a non-finite vertex), no contours. (viewGet base2base itself still raises for a singular base2mag elsewhere) |
| dispBase draws every base of type >= 2 as a patch; rotate3d is turned on only for baseType 2 or multi-axis mode 2 (:158-164), and mrInterrogator turns it off while it is active (mrInterrogator.m:337) and on again at its end (:313-315) | the same: `surface_scene` takes any type >= 2; the scenes' `interactive=None` is MATLAB's rule (a type-3 surface is not turned), and the window passes `interactive=False` while Interrogate Overlay is on |
| `camtarget(mean(vtcs))` (surface) / `camtarget(dims([2 1 3])/2)` (multi-axis) with `camva 9` | the scene's axis limits centred on that point, holding everything drawn; the window fits its camera to them: the same centre, a zoom that shows it all |
| rotate3d's ActionPostCallback (mlrSetRotate3d) sets Rotate and Tilt from the rounded View; the view stays where the mouse left it until the next redraw, whose setMLRViewAngle uses the rounded values | the same (the scene's `on_camera`); camup after such a round trip is always +z, as in MATLAB |
| The contours are `line` objects with the default width (0.5 pt) | returned as polylines with their colour; the width is the window's (surfcontours.CONTOUR_LINE_WIDTH = 0.5) |

**Performance.** The contours are memoised (MATLAB's base-cache entry): on the example session the
left hemisphere (281,322 triangles) on anat01_mr_0050 costs 8-13 ms for a new slice (both
boundaries; 18 ms the first time, when the vertices are taken into the anatomy -- memoised
separately), 0.2 ms for a redraw of the same slice. A redraw without any multiDisplay or contour
base reads the bases' flags in one pass over view.baseVolumes (the same fields viewGet returns):
no measurable cost (a volume's redraw: 12 ms with the corAnal shown). A multiDisplay surface costs
its own overlays (~22 ms for the corAnal on 140k vertices: the right hemisphere with the left one
45 ms a redraw, 23 ms alone). render/base.py's memo keeps the four bases one redraw uses -- the
current base or the multi-axis display's three slices, and the multiDisplay surfaces --, least
recently used first out (core/memo.py), and keys a surface on the slice getBaseSlice really uses
(1: dispBase asks for it at the volume's current slice). Until 2026-11-28 it evicted in insertion
order and keyed on the volume's slice, so every slice step in anat01_mr_0050's multi-axis display
recomputed the left hemisphere's base and one of the other two slices: 85 ms a step (3 bases
computed), now 59 ms (1: the slice that moved); without a multiDisplay surface 39 ms (1.5 bases a
step) against 38 ms (1) (sandbox timings). Memory: a surface's entry is ~91 MB for the 139,799
vertices (coords 1 x nVtx x 3 x 11 depths and coordsHomogeneous 4 x nVtx x 11, doubles), and it
keeps alive the 37 MB depth-coordinate array whose id is in its key (viewGet baseCoordMap's memo
would drop it when evicting it): ~260 MB for the current surface with one multiDisplay surface, at
most ~0.5 GB (four surfaces).

**The window (GUI).** The main window draws its surface display and the multi-axis display's 3-D
panel as these scenes with the program's one 3-D renderer (gui/sceneview.py, also the viewers'
and the 3D Viewer's windows).

| MATLAB | mrPyTools |
|---|---|
| The ROI tool on a surface (drawROI's polygon) takes button presses on the patch, and rotate3d, on for a surface, takes the press too: a press-and-drag turns the view | a click -- a press and a release without the pointer going more than 3 pixels from the press in between -- adds a vertex, and a drag turns the view, also one that comes back to where it started (until 2026-11-28 that counted as a click: a vertex was added and the turn was not passed on to Rotate / Tilt); the second click of a double click adds no vertex. The interrogator, while Interrogate Overlay is on (rotate3d off, as in MATLAB), runs on such a click as well -- at the release, where MATLAB's mouseDownHandler (WindowButtonDownFcn) runs at the press, so a press dragged away runs nothing here |
| A turn of the 3-D-only multi-axis display or of a surface with the mouse moves the Rotate and Tilt sliders (mlrSetRotate3d) | the same; the sliders move without a redraw. Dragging a slider's thumb on a surface turns the view while the thumb moves (MATLAB turns it when the thumb is released) -- as the window did before |
| The surface contours are `line`s 0.5 points wide | 1 pixel wide on screen: OpenGL lines are at least a pixel wide (vispy rounds a smaller width up) |

## mlrAnatomy plugin and FreeSurfer label import (2026-11-28)

Plugin/mlrAnatomy/mlrAnatomyPlugin.m is plugins/mlrAnatomy.py: the "Multiple base display" panel
(a popup of the surface bases; MultiDisplay and Contours checkboxes; Alpha; a base Overlay colour
and its alpha; for a plane base its rotation about X/Y/Z and its centre's shift), the viewSet
'baseChange' / 'curBaseChange' callbacks that keep it current, and File > Base anatomy > Make
plane (mlrAnatomyMakePlaneBase, calcPlaneCoords). The panel is core/panels.py's Qt-free model of
mlrAdjustGUI's panels and controls ('add','panel' / 'add','control' / 'get' / 'set'; mlrGuiSet
'addPanel' / 'dispPanel' / 'hidePanel'), which the window draws as a docked panel; a plugin's
per-view install is plugins/registry.py `register_view_install`, run by core/lastview.py
mr_open_window before mrLastView.mat is restored (mrOpenWindow.m:101). mlrGuiSet 'basePopup' now
runs the 'baseChange' callbacks (viewSet newBase, deleteBase, baseName), as MATLAB's does.
File > ROI > Import Freesurfer Label runs roi/fslabel.py, a port of mrUtilities'
mlrImportFreesurferLabel, mlrGetSurfaceNames and mlrMakeROIFromSurfaceVertices. File > Base
anatomy and File > ROI have registry sections now (Use current scan, Export surface, the
imports; Load from volume directory, Import), into which the plugin's two items go. So File >
Base anatomy's imports (Import flat, Import surface, Import FreeSurfer subject...: the window's
own items before), Make plane and Import Freesurfer Label follow the registry's rule: disabled
while an analysis computes in the background, as every registry item but the plots and Edit >
Scan's information items ("Plots menu, registry menus and figures" above; the window's import
items ran meanwhile). The comparison with MATLAB is validation/anatomy_check.m (sections A, D
and E -- E measures the uicontrol behaviour the panel model assumes) +
tests/test_anatomy_reference.py;
tests/test_mlranatomy.py and test_fslabel.py also check calcPlaneCoords against a literal
transcription of it, the interpolation against values worked out by hand, and the label import
against a direct computation on the example subject's surfRelax files. Its edit boxes read numbers with
core/mlrutil.py's `str2num` / `mr_str2num` (MATLAB's str2num and mrUtilities' mrStr2num); the
panel model's text conversions (num2str, sprintf '%i') are mlab's. When a view is deleted or the
session closes, the panels go with a 'removed' event the window follows (MATLAB's panels die with
their figure). A base with a singular sform no longer stops the redraw: viewGet base2base and
getROIBaseCoords print MATLAB's "Warning: Matrix is singular to working precision." where numpy's
inv raised, base2base is then Inf/NaN as MATLAB's (`Inf(4)*base2mag`), and the ROIs show no
voxels on that base, as in MATLAB.

**Not ported**: the fascicle controls (mrLoadRet/PluginAlt/mlrLife makes fascicle bases): a base
with `fascicles` loads, saves and is listed (as MATLAB lists base type 3) with its fascicles
unchanged, but no fascicle control is shown -- the help text Select Plugins shows is MATLAB's,
which mentions them; the ROI listbox MATLAB has commented out; mlrImportFreesurferLabel's
doTestInMLR; mlrAdjustGUI's 'add','menu' / 'interrogator' / 'colormap' and 'remove' (menus,
interrogators and colormaps are registrations made when a plugin is imported).

**Kept on purpose (MATLAB quirks reproduced)**

| MATLAB | mrPyTools |
|---|---|
| A rotation radio button writes the plane's angle into the edit box with `sprintf('%i',val)`: an angle typed with a decimal (12.5) reads '1.250000e+01' when its axis is chosen again; the slider and the edit box write '%0.1f'; the centre writes '%0.1f' everywhere | the same (`mlab.sprintf_i`) |
| The popup keeps the base it selected when bases are added: a new plane or surface is listed but not selected, and a plane's controls appear only once it is chosen | the same |
| The popup lists base type 3 (mlrLife's fascicle bases) with the surfaces | the same |
| A base overlay that is a string but not one of color2RGB's names is appended to the Overlay popup, which keeps it | the same |
| The plane base copies the volume's fields (its rotate of 90, curCoords, clip, range, gamma, ...): the plane is first shown turned by the volume's rotation | the same |
| calcPlaneCoords: a grid of size(canonical,2) x size(canonical,1) vertices through slice round(dims(3)/2), rotated by rotxy*rotyz*rotxz about dims/2 (not the centre voxel, (dims+1)/2), shifted by (x, y, z); the triangles from the canonical's dims; data by interp3 'linear', 0 outside; the slider rounds to whole degrees (voxels), the edit box to 0.1 and clips to 0..360 (-100..100), `max`/`min` ignoring NaN (an entry 'nan' sets 0, or -100 for the centre) | the same arithmetic (`calc_plane_coords`; render/imgproc.py interp3) |
| Make plane asks only with several volume bases; the one with most voxels first (the first of them on a tie) | the same |
| The plane keeps the volume's data as `plane.canonical`: File > Base anatomy > Save writes it into the base's .mat, and mrLastView.mat holds it (~180 MB as double for anat01_mr_0050, 224 x 320 x 320 as loadAnat orients it) | the same; in memory it is the volume's own array, not a copy |
| The checkboxes, Alpha and Overlay act on the popup's base: with 'empty' (no surface) they set nothing but redraw | the same |
| `mlrAdjustGUI(v,'add','panel',name)` without a size calls the panel 'Default panel' | the same in `adjust_gui` |
| A label's ROI is named after the file ('lh.V1_exvivo.label'); the hemisphere is the name's first part, else asked with 'right' first (the default); the ROI's voxels are `round(d*WM + (1-d)*GM)` at MATLAB's 0:0.1:1 (bit for bit), each once, ordered by their linear index (third coordinate, then second, then first); voxelSize and xform the anatomy's (sform unless its code is 0) | the same |
| mlrMakeROIFromSurfaceVertices stores the imported surface base in `roi.surface` and then calls isroi, which removes the field at once: the ROI returned has none | the same: neither that ROI nor the one viewSet newROI installs carries the surface |
| loadROI selects the last ROI (numberofROIs) after each ROI viewSet newROI installs -- also after a 'replace' answer in newROI's name dialog, which puts the new ROI in the replaced one's place, so that another ROI is selected then | the same for Import Freesurfer Label (as roi/ops.py load_roi does); its status-bar message names the ROI actually installed (renamed in the dialog, or the one replaced) |
| dispPanel puts a panel under the visible panels added before it and moves no other panel: a hidden panel leaves its space empty ('FIX, FIX, FIX - need to shift down panels below this one'), and a panel shown while one above it is hidden can land on another | the same (gui/panellayout.py PanelStack; mlrAnatomy's is the only panel of mrTools' plugins, so this shows only with a plugin of one's own) |
| addPanel puts each panel's View menu item directly below Remove All Overlays (the newest first), the separator above the first panel's item | the same |

**Fixed on purpose**

| MATLAB | mrPyTools |
|---|---|
| Errors in the plane callbacks. With no plane selected (`b.plane` of [], or a base without a plane: the plane controls stay on screen when the popup falls back to 'empty' after the last surface is deleted) MATLAB first sets the controls -- a radio button makes itself the only one selected, the slider writes its rounded value into the edit box, the edit box sets the slider and its own '%0.1f' text -- and then fails at `b.plane` (a radio button) or in calcPlaneCoords. After an entry that is not one number in the rotation or centre box, `round([])` goes on: the slider's Value becomes [], the box '', and calcPlaneCoords fails | the controls change as MATLAB's do, then nothing more happens (there is no plane to change); an entry that is not one number puts the plane's value back into the box (with no plane selected the box keeps the entry) |
| An Alpha or Overlay Alpha entry of several numbers fails (`&&` on a vector) | a bad value: the box shows the base's value again, as for any value outside 0..1 |
| multiBaseOverlay with a Value outside the popup's list, multiBaseListboxSelect for a base no longer there | nothing happens |
| calcPlaneCoords of a 2-D volume (size gives two dimensions) | taken as n x m x 1 |
| mlrMakeROIFromSurfaceVertices: a label of one vertex (squeeze turns its coordinates into a column) and voxels outside the anatomy (sub2ind: 'Out of range subscript.') fail | one vertex works; outside voxels are kept, in the order MATLAB's linear index gives where it succeeds (`fix_out_of_range=False` raises MATLAB's error) |
| mlrImportFreesurferLabel: the directory form given surface names fails (it tests `rightSurfaceNAmes`, a typo); a label without vertices fails (the vertex list is never assigned); a vertex number beyond the surface makes a struct with only a name after the mismatch message (newROI then refuses it); a label that cannot be imported in the directory form becomes a struct with only a colour; a cancelled dialog fails on an unassigned output; mlrGetSurfaceNames for a folder without an anatomy returns names without one (the import then fails) | the typo fixed; an ROI without coordinates (with a message); MATLAB's mismatch message and no ROI; that label left out; None; (None, None) with MATLAB's message |

**Deviations / presentation**

| MATLAB | mrPyTools |
|---|---|
| File > ROI > Import Freesurfer Label prints 'Not yet implemented' | it runs mlrImportFreesurferLabel: one or more .label files are chosen (starting in the volumeDirectory preference); one is imported as mlrImportFreesurferLabel does, several as its directory form does (the surfaces asked once, hsv colours); each is installed with viewSet newROI, and the last ROI selected as loadROI selects (above), then the display is redrawn; the status bar names the ROIs as they were installed |
| importSurfaceOFF puts FreeSurfer surfaces (1/voxel size - 1) voxels off the anatomy, and so the label's voxels | the label import uses the surface import's correction ("FreeSurfer import" above): nothing changes at 1 mm (the example subject); `fix_freesurfer_offset=False` reproduces MATLAB |
| The Alpha and Overlay Alpha boxes read their text with str2num, which evaluates any MATLAB expression in brackets (`[text]`: '1/2' 0.5, 'pi/4' 0.785, '45+10' 55, '45 +10' [45 10], 'pi' 3.14); the plane's boxes with mrStr2num (mrUtilities/MatlabUtilities/mrStr2num.m), which returns [] when a space-delimited word of the text -- lowered, 'nan', 'inf' and '-' taken out -- is a function or an m-file on the path (`exist`: 'pi' alone gives [], while 'pi/4' is one word and not a name, and gives 0.785), and otherwise calls str2num | the same (core/mlrutil.py `str2num`, `mr_str2num`): numbers are read directly, other text is evaluated with Combine/Transform's MATLAB expression evaluator (combine/mexpr.py: MATLAB's matrix rules, operators, constants, the built-ins of combine/builtins.py); for mrStr2num every word that is a MATLAB name counts as a function (a name that is not one cannot be evaluated either, so MATLAB returns [] too). Not evaluated, None (a bad value; the plane box puts the plane's value back): ranges (`1:3`), text (`'a'`, whose character codes MATLAB returns), function handles, functions that make an array of a size given as a number (ones, zeros, NaN(n), Inf(n): MATLAB asks for the memory), hexadecimal literals, and functions the evaluator does not have (rand, ...); a logical result is a number, a complex one None |
| `set(h,'String',number)` writes the number with '%g' (six significant digits: 1/3 '0.333333', 123456.789 '123457'; measured in R2025b by validation/anatomy_check.m section E) | the same (core/panels.py `uicontrol_number_text`); a vector, which no plugin sets and MATLAB was not asked about, as num2str writes it. (The port first assumed num2str's text, '0.33333': section E's first run caught it, 2026-11-28) |
| A popup menu created without a Value (the Overlay popup) starts on its first item (Value 1); radio buttons, checkboxes and sliders made as the plugin makes them start at 0, with MATLAB's Min, Max and SliderStep (measured by section E) | the same |
| mlrAdjustGUI does nothing for a view without a figure; a control added without a panel goes into the main window; a panel added twice is listed twice in MLR.panels; dispPanel / hidePanel resize the image axes and redraw | the panel model works without a window (scripts and tests install a plugin on such a view; the GUI's window draws it); a control is added to a panel only; adding an existing panel returns it; dispPanel / hidePanel change the panel's visibility (the window's layout follows) and call the `mlr.gui_set` hook as MATLAB calls mlrGuiSet |
| The panel's View menu item (checked, after Remove All Overlays) is a uimenu mlrAdjustGUI adds | the window's own item, following the panel's visibility |
| dispPanel narrows the image axes and colour bar to 1 - 0.3 - 0.25 - marginSize of the figure and puts the panels at x 0.75, 0.25 - marginSize wide, stacked from the top ((1 - 2 marginSize) x percentSize high); hidePanel widens them again -- also while another panel is still shown (its `panelsDisplaying` is set and never used), which puts the image under that panel | a column right of the image, 0.25 of the window's width (the window's fixed-width left column keeps its width, notes/06) and as high as the window's central area, the panels at MATLAB's normalized places in it; it shows while one of its panels is visible: the image area (image, colour bar, coordinate line) narrows then, and widens when no panel is visible (with one panel, MATLAB's behaviour). Not floatable, movable or resizable, as MATLAB's. The 0.25 is the column's preferred and largest width: in a window too narrow for it and the image pane's least width (its coordinate readout, the interrogator's popup and box) the column narrows, down to 200 pixels, before the window widens; the readout values share their row instead of claiming their text's width (each keeps the room of a scan coordinate, '[00 00 00]'; a longer value is cut off in a narrow window, as a MATLAB text control's is) |
| uicontrols at normalized Positions in an etched-in uipanel; a text control's text at the top of its box; a slider has arrow buttons | native Qt widgets in macOS's small control size at the same normalized Positions inside an etched-in frame without a title; labels vertically centred and wrapped (the 0.2-wide 'Overlay Alpha' and 'Rotate around' wrap, as MATLAB's); a QSlider has no arrows: the arrow keys (with the focus) step by SliderStep(1), Page Up/Down and a left click in the trough by SliderStep(2), from the control's Value as MATLAB's arrows do -- on every platform: the panel's sliders have their own mouse rules (gui/paneldock.py PanelSliderStyle), as macOS's style would put the thumb under a click in the trough (and move it when grabbed a pixel off its centre); the whole box beside the thumb is the trough (macOS's is a thin bar); holding the button in the trough repeats the step until the thumb reaches the pointer, the last step putting it under the pointer (Qt's auto-repeat); no mouse button sets the value where it clicks; the thumb has 1000 positions or more (1080 for the rotation, so that SliderStep's fractions are whole positions) |
| A slider's Callback runs after each arrow or trough click and when its dragged thumb is released; an edit box's on Return and when it loses the focus after a change | the same, once per action (Qt reports a style's absolute-set click as two moves: the second, like the wheel turned at either end of the range, moves the thumb nowhere and runs nothing); pressing and releasing the thumb without moving it runs nothing; the mouse wheel over a slider that has the focus runs it for each step |
| An edit box with Max - Min > 1 takes several lines | one line (a QLineEdit): no plugin of mrTools makes a multi-line box |
| A control's Units may be 'characters', 'points', 'inches' or 'centimeters' (mlrAdjustGUI's addControl sets 'normalized' first) | 'normalized' and 'pixels' (from the panel's bottom left) are placed as MATLAB places them; the other units as if normalized, with a warning in the log (once per unit) |
| -- | operating a panel's control while an ROI is being drawn or points are being picked (getpts: Calculate Distance) ends the drawing or the picking first (pick_points returns nothing), as every other command of the window does |
| mlrAdjustGUIPanel checks the panel's View item after dispPanel even when there was no room to show the panel | the item stays unchecked (it follows the panel's visibility) |
| Enable 'inactive': the control looks enabled and takes no input | the same; an edit box is read-only (its text can still be selected and copied) |
| A panel (a uipanel) dies with its figure; nothing ever takes an entry out of MLR.panels | deleteView and closing the session take the view's / every panel out of `mlr.panels`, each with a 'removed' event to the panel listeners, so the window removes its dock (core/panels.py, "When panels go away") |
| A callback is `fn(hObject, eventdata, ...)` and gets the view from guidata | `fn(view, control, ...)` (core/panels.py) |
| mrSaveView saves MLR.panels -- every panel, with its uipanel handle -- as viewSettings.panels | the view's panels as `{name, [], percentSize, visible}`, which MATLAB's mrOpenWindow reads (it hides those whose 4th element is false) |
| A plugin's install adds its menu items to each new window (mlrAdjustGUI 'add','menu'), and mlrPlugin runs it from mrOpenWindow for every view | menu items are registered when the plugin module is imported (before the window is built); the per-view part (panel, callbacks) runs from mr_open_window with a window only; an install that fails is reported and the window opens without it (MATLAB's mrOpenWindow stops) |
| Make plane and Import Freesurfer Label have no tag (mlrAdjustGUI names them by their label) | registered as 'mlrAnatomyMakePlaneBase' and 'mlrAnatomyImportFreesurferLabel' (their callbacks' names); Make plane goes after Import surface as MATLAB places it -- after mrPyTools' own Import FreeSurfer subject..., which itself follows Import surface; status-bar messages 'Made plane base: <name>' / 'Imported ROI(s): ...' (MATLAB says nothing) |
| mlrImportFreesurferLabel loads the whole grey matter surface to count its vertices | only its header (the same count) |

**What MATLAB's first run of anatomy_check showed** (2026-11-28, R2025b Update 7): Make plane, the
contours, getBaseSurface and the label import agree; section E found two port errors, both fixed
at once: a uicontrol shows a number given as its String with '%g' (1/3 '0.333333'), where the panel
model had assumed num2str's text ('0.33333'), and num2str keeps at most 16 significant digits
(num2str(1e15/3) = '333333333333333.3'; mlab.num2str gave 19, also in Combine/Transform's
expressions for non-integers of 1e12 and more). The defaults of controls made as mlrAdjustGUI
makes them were as the model assumed.

**A premise that does not hold.** validation/anatomy_check.m (section D) expected
mlrMakeROIFromSurfaceVertices to fail for the example subject once a coordinate along the second dimension
exceeds 176 (`dims = coordMap.dims([2 1 3])`). It does not: importSurfaceOFF stores
`coordMap.dims = hdr.dim([3 2 4])` -- [256 176 256] for this 176 x 256 x 256 anatomy, as MATLAB's
own Anatomy/`*_left_WM.mat` has it --, so the swap gives the anatomy's [176 256 256] and
sub2ind fails only for voxels outside the anatomy (none for the example subject's surfaces: their second
coordinate reaches 208). Region B is then a second successful case; tests/test_anatomy_reference.py
compares whatever the file records (a recorded error must be reproduced with
`fix_out_of_range=False`).

**Performance.** On anat01_mr_0050 (224 x 320 x 320, as loaded): Make plane ~15 ms (71,680
vertices, 142,274 triangles), a rotation or shift ~10 ms, the plane's redraw ~20 ms (1 ms
memoised). The label import reads four surfaces and the curvature (as File > Base anatomy >
Import surface does).
