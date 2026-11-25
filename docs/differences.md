# Differences from MATLAB mrTools

Policy (PLAN.md §3.3, agreed 2026-11-19): reproduce behaviour that changes what users see; fix
crashes and data errors; list every deviation here.

## Fixed on purpose

| MATLAB behaviour | mrPyTools | where |
|---|---|---|
| `viewGet 'datadir'/'tseriesdir'/'roidir'/...` create missing directories as a side effect (recreating pruned `Raw/`) | reading never creates directories; writers create only the directory they write into | io/session.py |
| corAnal merge drops `trigonometricFunction` from old params | (Phase 6) | — |
| `setRangeToMax` for alpha overlays references an undefined variable `clip` (error) | uses the alpha overlay's clip | render/overlay.py |
| `setRangeToMaxAcrossSlices[AndScans]` compare with `colorRange(1)`/`(2)` (linear indexing: overlay 1's row) | each overlay's own row | render/overlay.py |
| surfaces imported from FreeSurfer (mlrImportFreeSurfer's freeSurfer2off, then importSurfaceOFF) land (1/d - 1) voxels off the anatomy on each axis for voxel size d: 0.3 mm per axis at 0.7 mm, nothing at 1 mm (details and evidence: "FreeSurfer import" below) | import_surface_off corrects it by default for surfaces in a FreeSurfer subject's surfRelax (`fix_freesurfer_offset=False` reproduces MATLAB); `mrpytools fix-surface-offset` corrects existing MATLAB-made bases | io/surface.py, cli.py |
| `setRangeToMaxAroundZero` (computeOverlay.m) takes `max(abs(overlayIm(mask)))`, which indexes overlay 1's slab, so a second displayed overlay gets overlay 1's colour range (the setRangeToMax branch uses `overlayIm(:,:,iOverlay)`). Previously listed under "Kept on purpose"; moved 2026-11-23 because it changes the colour scale. | each overlay's own values | render/overlay.py |
| an overlay with no base->scan transform makes maskOverlay return empty images (later code may error) | overlay values NaN: only the base shows | render/overlay.py |
| loadAnat errors (`||` on an empty operand) when a sidecar `base.type` is `[]` | treated as a volume (type 0) | io/anat.py |
| mlrImageHeaderLoad: a NIfTI `dim(1) > 7` with no zero entry leaves `nDim = []` (typo `nDim == 7`) | nDim = 7 | io/mlrimage.py |
| mlrLoadLastView refuses an mrLastView.mat without viewSettings.version >= 2 and renames it to `.mat.old` (R2014b+ cannot load old figure handles) | loaded with a warning; nothing renamed | io/session.py |
| mrOpenWindow's fallback `dir('Anatomy/*.img')` also lists dot files (AppleDouble `._x.img` on Box/SMB volumes sort first and fail to load) and directories | skipped; case-insensitive match on macOS as MATLAB's dir | core/lastview.py |
| mrInit: a scan whose xyzt_units time code is not 8/16/24 gets no framePeriod ([] for later scans; for the first scan the next line errors) | framePeriod `[]` for every such scan | core/mrinit.py |
| fixFramePeriods errors (undefined `timeUnit`) for NIfTI's microseconds code 24 | message says 'microsec' | core/mrinit.py |
| mrInit.m:220 converts a NIfTI time unit of microseconds (code 24) with `pixdim(5)./10e6`, i.e. 1e7, so a 2 s TR is stored as 0.2 s -- inside the 0.01-100 s range fixFramePeriods accepts, so nothing warns. (Previously listed under "Kept on purpose"; moved 2026-11-23 because it changes the TR.) | divides by 1e6 | core/mrinit.py |
| mrInit/makeEmptyMLRDir error on an empty magnet/coil/pulseSequence popup list; getStimFiles errors on an unreadable stimfile or a name like `x171026_stim01.mat` (unused number parse); several stimfiles matching one `stimfileMatchList` prefix error | `''`; skipped; accepted; first match used | core/mrinit.py |
| mrReadme tests `exist('Readme.txt','file')`, which also finds readme.txt files on the MATLAB path (mrTools/readme.txt, mgl/readme.txt; case-insensitive on macOS), so mrInit always asks to replace a Readme.txt that is not in the session | only `<session>/Readme.txt` counts | core/mrinit.py |
| mlrImageOrient accepts an orientation with a non-axis letter (e.g. 'LPX') and then fails indexing with 0 | rejected like other invalid orientations (returns xform `None`) | io/mlrimage.py |
| glmContrastPlot's ROI panel divides the std across the `roin` voxels that pass the r2 cutoff by `sqrt(size(roi.scanCoords,2))`, i.e. by *every* voxel in the ROI (glmContrastPlot.m:188,190), so its error bars are too small by sqrt(roin/nTotal): 3x when 11 of 100 voxels pass. Invisible when nothing is cut off. | divides by sqrt(roin), the n the std was taken over. (Commit 0967456's message wrongly described the MATLAB version as a deliberate quirk.) | plot/interrogators.py |
| corAnalPlot's ROI error bars (corAnalPlot.m:49) are `std(100*roi.tSeries/mean(tseries),1,1)/sqrt(n)`: the spread of the voxels' *raw* intensities scaled by the ROI's grand mean, drawn on the detrended percent series of the ROI mean. Voxel baselines differ by tens of percent, so the bars mostly measure that: about 4x too large on the example session's retinotopy (median 2.9% against 0.74% for its 200 most coherent voxels, voxel-mean CV 41%). | each voxel goes through the same percent conversion as the plotted line (computeCoranal's percentTSeries); the bars are the standard error across voxels (std normalised by N as in MATLAB), n = voxels whose conversion is finite | plot/interrogators.py |
| averageTSeries.m:219,232 adds the scans with `nansum` but divides by `length(scanList)`, so where k of N scans are NaN (outside a warped or motion-compensated scan's field of view) the average is (N-k)/N of the true mean, and 0 where every scan is NaN | divides by the number of scans with data at that voxel and frame (NaN where none); without NaNs the arithmetic is exactly MATLAB's | analysis/average.py |
| timeSeriesStatsPlot.m:39-43 averages, plots and Fourier-transforms the ROI over *every* frame, so its title's Mean/Median/STD/mean-std include the junk frames that the voxel panel and the timeSeriesStats overlays drop (a few bright pre-steady-state frames inflate the STD several-fold); for a one-voxel ROI its `mean(roi.tSeries)` averages over time instead of voxels | junk frames dropped, as for the voxel; the ROI mean is always over voxels | plot/interrogators.py |
| getGlmContrast.m:115 takes the residual degrees of freedom as `length(d.volumes)-size(scm2,2)`, counting only the contrast columns although the null-space columns were fitted too, so every contrast standard error is too small by sqrt((n-nEV)/(n-nC)): 0.9991 for the 7T concatenation (1680 frames), about 0.96 for one 168-frame run with 16 regressors | dof = n - nC - nNull; tests/test_glm_reference.py checks the port equals MATLAB times exactly that factor | analysis/glm.py |
| overlapCmap with numColors not divisible by 3 (Edit Overlay's default of 256 colours, for example): the subscripts `numGrays+numColors/3+1 : numGrays+2*numColors/3` are not integers, so MATLAB errors | the bounds are truncated: 256 colours give red rows 1-85, green 86-170 and blue 170-256 (blue overlapping green by one row, as MATLAB's does when numColors is divisible by 3). viewSet 'overlayCmap' always uses 96 colours, where nothing changes | core/colormaps.py |
| makeFlat centres the patch away from the clicked point: one voxel per axis (1.7 mm at 1 mm) when the anatomy's header holds pixdim(6:8) = 0 (mrFlatViewer reads it with cbiReadNiftiHeader, the bases are built with mlrImageReadNiftiHeader's 1s), and MATLAB's FreeSurfer offset on an offset-corrected base or a sub-millimetre FreeSurfer subject's volume (details: "makeFlat and mrFlatMesh" below) | the click is mapped to where the surfaces are (`fix_start_point=False` reproduces MATLAB); the patch's name and file are computed as MATLAB's | analysis/makeflat.py |

## Kept on purpose (MATLAB quirks reproduced)

| quirk | where |
|---|---|
| `base2mag` with sform_code 0 uses the *current* base's qform; `base2scan` fallback uses the *current* scan's/base's qforms (pass `cur_base_qform`/`cur_scan_qform`) | core/xforms.py |
| `cbiReadNiftiHeader`'s `is_analyze` is `[]` (never true), so qform44/sform44 are always computed | io/nifti.py |
| `cbiCreateNiftiHeader` sets `qform_code` (not `sform_code`) to 1 when an sform exists with sform_code 0 | io/nifti.py |
| `cbiWriteNifti` integer conversion: slope = max/MAXINT (in the data's integer class for integer data), round half away from zero, saturate | io/nifti.py |
| `isscan` rejects scans with any unknown field; `isroi`/`isbase`/`isview` delete unknown fields | core/validate.py |
| unknown colour names in `color2RGB` give white | core/mlrutil.py |
| `mlrImageGetNiftiHeader` copies `pixdim` from the original file header, so after loadAnat's LPI reorientation `base.hdr.pixdim` is *not* permuted (and keeps the TR of a 4-D file); `matlab_datatype` stays 'float32' | io/mlrimage.py |
| `mlrImageReadNiftiHeader` names an `.img` file's header `x.nii` (only a '.hdr' name gives hdr/img names) | io/mlrimage.py |
| mrInit's `isempty('magnet')` (a literal string, never empty): magnet/coil/pulseSequence always go through putOnTopOfList | core/mrinit.py |
| mrInit stores `niftiHdr.hdr_name/img_name` relative to the session (`Raw/TSeries/x.nii`) | core/mrinit.py |
| re-running mrInit on an existing session modifies the loaded `session`/`groups`: other groups, extra session fields and old auxParams are kept | core/mrinit.py |
| `getext` searches the whole path string (an extension-less file in a dotted directory gets part of the path as "extension") | core/mlrutil.py |
| every selected overlay uses the first overlay's alpha; no ROI highlight with several ROIs selected | render/overlay.py, render/rois.py |
| alpha overlays: a negative base with a fractional exponent is complex (real part used); a corAnal amp/ph alpha overlay averaged over depth keeps its complex mean (real part used) | render/overlay.py |
| mrImRotate's arithmetic (nearest ties decided by cos(pi/2) = 6e-17; odd x even 90-degree 'loose' rotations grow by a row/column) | render/imgproc.py |

## Unavoidable

| difference | why |
|---|---|
| graphics handles stored in files (`base.h`, `base.hROI`, ...) are written back as `[]` | they are MATLAB objects; MATLAB treats stale handles as empty |
| function handles and sparse matrices inside session files are written back as `[]` (counted and reported) | not used by mrTools session files in practice |
| MAT v7.3 (HDF5) files cannot be read yet | needs h5py; MATLAB only uses v7.3 for variables > 2 GB |
| `.mat` files written by Python store integer-valued doubles as doubles (MATLAB compresses them to small integer types on disk) | the MATLAB class is identical (double); files are compressed anyway |
| linear interpolation of a base whose grid coincides with the scan grid: pixels exactly on the scan's border (coordinate 1 or n) may be NaN in one implementation and not the other | the last bit of base2scan differs (MATLAB inv vs numpy); 'nearest' (default) is unaffected |
| NaNs are written with MATLAB's bit pattern (sign bit set) | makes re-written NIfTI files byte-identical |
| askuser prompts (no default) in mrInit/mrReadme/fixFramePeriods/makeEmptyMLRDir | without a GUI `mlr.ask` answers **No** to destructive questions (overwrite mrSession.mat, rewrite NIfTI headers, replace Readme.txt, append notes) and **Yes** to continuing into an existing directory | core/mrinit.py |
| coordinates and overlay value under the mouse only show while Plots > Interrogate Overlay is on | always visible in a status line (clicks still call the interrogator only when it is on); Qt layouts and native widgets instead of MATLAB's normalized positions (same controls and rows) | gui (Phase 3; notes/06) |
| mrOpenWindow's `mrSetPref('importROIPath','')` also writes ~/.mrDefaults.mat | reset in memory only (opening a session never writes the prefs file) | core/lastview.py |
| mrSaveView writes `-v7.3` (with a warning) when the view is >= 2 GB | not possible yet (needs h5py); `mr_save_view(compress=True)` writes a compressed v7 file | core/lastview.py |
| restore + save of a session's mrLastView.mat without a GUI leaves `view.figure` and `view.curslice.baseCoords/overlayCoords` empty | they are set by the figure and by refreshMLRDisplay (Phase 2/3) | core/lastview.py |
| the reference renderer has no caches (MATLAB's overlay cache key ignores interpMethod and colormapType, its ROI cache key keeps the depth to 1 digit), so it never shows stale images | the GPU renderer replaces the caches |
| flat 'gyrus/sulcus boundary' uses the Image Processing Toolbox `edge` | `render.imgproc.edge_sobel` (Sobel, automatic threshold, thinning as in edge.m); compared with MATLAB by tests/test_phase5_reference.py (phase5_check.m) | render/imgproc.py |
| `.nii.gz` images are decompressed into a temporary directory (MATLAB gunzips next to the file and deletes it afterwards); `header.hdr.hdr_name/img_name` of an mlrImage header then name the temporary file | never writes into the session; the names are not used downstream |
| loadAnat's mean over the frames of a 4-D file is computed slice by slice | memory (a 4-D tseries is several GB as double); equal up to summation-order rounding (identical on the example session) |
| mlrImage: Agilent fid/fdf and SDT/EDT images, extension-less names (mlrImageParseArgs adds `niftiFileExtension`), `struct('filename',...)` arguments and view/scanNum arguments are not supported | not needed by the v1 callers (loadAnat, tseries headers); raise or return None with a message |
| corAnalPlot with `ncycles == 1`: MATLAB's `mean/std(reshape(...)')` reduce along the wrong dimension and errorbar fails | per-time mean, zero error bars | plot/interrogators.py |
| loadROITSeries / corAnalPlot re-add the clicked ROI struct to a copy of the view (getROICoordinates) just to find its number | the ROI is looked up by name in the view (its last match, as viewGet roiNum) and used by number | io/tseries.py, plot/interrogators.py |
| interrogators draw into MATLAB figures | they return a `FigureSpec` (panels/traces/titles); the GUI draws it with pyqtgraph in a graph window (same layout: 2x3 grid for corAnalPlot, 2x1 for timecoursePlot); only the registered interrogators are available -- timecoursePlot, makeFlat (which makes a flat base instead of plotting: see "makeFlat and mrFlatMesh"), corAnalPlot, timeSeriesStatsPlot, eventRelatedPlot, glmContrastPlot (plugins/builtin.py), plus what Python plugins register; user-written MATLAB interrogators cannot run | plot/interrogators.py, gui/graphwindow.py |
| drawROI 'line': a horizontal line drawn right-to-left or a vertical line drawn upwards gives no voxels (`x1:x2` is empty when x1 > x2) | the points are ordered like the sloped case | roi/draw.py |
| drawROI 'polygon' uses `roipoly`/poly2mask | scan conversion with poly2mask's boundary convention (centres on the bottom/right edge are in, top/left out: exact for vertices on pixel centres, measured). For other vertices a few pixels along the edges (centres within ~0.06 px of an edge, on its inner side) are in Python but not in MATLAB (5 of 143 and 2 of 142 pixels in phase4_check) | roi/draw.py |
| drawROI 'contiguous' tests `base2scan - eye(4) > 1e-6` without `abs` (negative deviations, e.g. flips, are missed, so the scan mask is used unresampled) | uses `abs`: the mask is resampled whenever the base is not in scan space | roi/draw.py |
| drawROI on surfaces | only the Polygon tool (as in MATLAB); the vertex under the mouse is found by projecting the mesh to the screen and taking the nearest vertex of the front-most face under the pointer (MATLAB: select3d); shortest paths use heapq Dijkstra instead of the compiled dijkstrap (no mex needed), ties between equally short paths may differ | roi/surface.py, gui/surfpick.py |
| drawROI blocks on `ginput`/`getpts`; rectangle needs two clicks | event-driven tools (roi/tools.py): rectangle also by press-drag-release, Esc cancels, Backspace removes the last polygon/line point, Enter also ends single-voxel selection; a double-click ends polygon/line without adding a duplicate final point | roi/tools.py |
| ROI dialogs (new ROI, edit, combine) are mrParamsDialog windows; Combine has an extra "Do combination" button | the same fields in the generic parameter dialog; OK does the combination | roi/commands.py |
| saveROI's `pathStr` argument is ignored (reset to [] at the top of the function) | `save_roi(path=...)` honours it | roi/ops.py |

| Edit Overlay: 'userDefinedCmap' calls a MATLAB function; colormap functions come from MATLAB/mrTools | MATLAB's maps (hot, hsv, pink, cool, bone, copper, flag, gray, jet; mlab.py) and all of mrTools' colormapFunctions (core/colormaps.py) are ported once and used by both Edit Overlay and viewSet 'overlayCmap'; a user-defined function name only produces a warning; cmapExtendedHSV uses its default compression 1.2 instead of asking; Edit Overlay calls cmapHSV with numColors only (MATLAB's list passes it numGrays and numColors, which errors) | edit/overlay.py, core/colormaps.py |
| mrParamsDialog (figure with its own layout engine, groups, scan sliders, array tables, plugins' dialogs) | `gui/paramsdialog.py`: one row per parameter (string, numeric with incdec/minmax/round, array as text `[a b]` or `[a b; c d]`, popup, checkbox, pushbutton, statictext, contingent, live callbacks, modeless); `group=` per-scan parameter tables are not supported (mrInit's per-scan parameters are given as one entry per scan) | gui/paramsdialog.py, core/paramsinfo.py |
| Info dialogs print/pop up lots of fields; scanInfo shows stimfile names and the mat file's params | the same read-only parameter lists without stimfile names and extra mat-file params (those viewGet parameters are not ported) | edit/info.py |
| Edit > Preferences writes ~/.mrDefaults.mat (as mrSetPref does) | same: changed preferences are saved to the MATLAB file (set `MRPY_MRDEFAULTS` to use another file) | edit/prefs.py |
| arrow keys do nothing in mrLoadRet (mrAcceleratorKeys is inactive) | View > "Arrow Keys" (off by default): Left/Right slice, Up/Down scan, except while a text field/list/popup/slider has the focus | gui/mainwindow.py |
| Edit Group lets you edit descriptions, junk frames and number of frames in a small window | the same fields in a parameter dialog (changing junk frames resets nFrames = totalFrames - junk, as the MATLAB window does) | edit/objects.py |
| corAnalGUI: stepper dialog with per-scan widgets and a Copy button | one table (row per scan: (Re-)compute, # cycles, detrend, spatialnorm, trigonometricFunction) with "Copy selected row to all scans"; fresh params still default to recompute = 0 and ncycles = 0 (nothing is computed until you tick and enter cycles) | gui/coranaldialog.py |
| corAnal computes slice by slice with a MATLAB waitbar | slice by slice with a progress dialog (`mlr.progress`); the vestigial 'Surface'/'Flat' viewType branches are not ported (volume views only) | analysis/coranal.py |
| Analysis > View/Modify Params & Recompute calls the analysis' GUI function | the analysis registry finds the current analysis by its guiFunction (by its type if it has none) and reruns it through its own dialog (seeded as the Analysis-menu item seeds it): corAnal, erAnal, glmAnal/glmcAnal; other analyses say they are not available (see "Analysis registry" below) | plugins/registry.py |

| Average / Concatenate / Time Series Statistics / Motion Compensation use dedicated figure GUIs (averageTSeriesGUI, concatTSeriesGUI, motionCompGUI with a per-scan table and a crop-region picker) | one generic parameter dialog each (`mlr.params_dialog`): scan lists, shifts and the motion-comp "include" list are typed as numbers (`1 2 3`), the crop region as six numbers `y0 x0 z0 y1 x1 z1` instead of being drawn | analysis/{average,concat,motioncomp}.py |
| Warps accept interpMethod 'nearest', 'linear', 'cubic', 'spline' (interpn) | only 'nearest' and 'linear' (own trilinear/4-D linear in render/imgproc + analysis/registration); 'cubic'/'spline' raise `NotImplementedError` in motion compensation; slice-time interpolation is linear | analysis/registration.py, analysis/motioncomp.py |
| Concatenate: 'projectOutMeanVector' filter option and tSense notch from the GUI | not ported (`NotImplementedError`; the notch can be given as an explicit param) | analysis/concat.py |
| Motion Compensation > Between Scans (and the mean-volume preprocessing generally) keeps slice-time correction on while preprocessing a single mean volume, so with sliceTimeCorrection=1 and baseFrame 'first' `baseF = max(2,1)` indexes past the single frame (error) | slice-time correction is switched off for the mean volumes (they have no slice timing) | analysis/motioncomp.py (`_volume_params`) |
| saveNewTSeries names files `tseries-yymmdd-HHMMSS`; two scans saved in the same second overwrite each other | a taken name moves on one second | io/tseries.py |
| `sqrtm` (estMotionIter3) | real part of the Denman-Beavers iteration (also valid for pure translations, which are defective matrices) | analysis/registration.py |
| motion comp, within scan / between scans / full: results computed by mrTools | validated on synthetic motion (tests/test_motion_estimation.py, test_motioncomp.py); MATLAB comparison of the estimators with validation/motion_check.m + tests/test_motion_reference.py (run 2026-11-21: all quantities agree to <1e-12) | analysis/registration.py |

### Display performance (2026-11-21)

mrLoadRet caches whole rendered images and invalidates them by hand (`viewSet overlayCache 'init'`
and friends). The port keeps the render pipeline itself exact and uncached -- `render/display.py`
is the oracle the Phase 2 pixel tests compare against MATLAB -- and instead memoises a handful of
*pure* intermediate results on the identity of the arrays they are computed from. Each entry holds
references to its inputs, so their ids cannot be reused while it exists (the GUI's surface-geometry
key does the same since 2026-11-23; before that it kept only the ids, and `compute_base` held the
base data but not the coordinate array in its key until 2026-11-24). A cache entry is
therefore impossible to serve for different inputs, and no manual invalidation is needed: when a
base, ROI, analysis or overlay is replaced, the stored array is a new object and the key changes.
This relies on stored arrays being replaced, never modified in place. Since 2026-11-24 the rule
is checked: with `MRPY_STRICT_ARRAYS=1` (set for the whole test suite by tests/conftest.py, off
by default so the GUI never raises) every array viewSet stores -- bases, analyses, overlays, ROIs
and their fields, hence also loadAnat, mrLastView and analysis/ROI loads -- and every array a
memo entry holds is made read-only, so an in-place edit raises where it happens (core/memo.py).
The caches are registered in one place (`core/memo.py`) with their own size limits, and
`close_session` / `delete_view` empty them all, so they no longer keep a closed session's arrays
alive.
Each memo is covered by a test that edits the underlying data and checks the result follows.

| cached | why | invalidated by |
|---|---|---|
| `_depth_coords` (viewGet baseCoordMap): `inner + d*(outer-inner)` per cortical depth | MATLAB recomputes it on every viewGet because the result goes into a *copy* of the coordMap; ~50 ms a call on a 140k-vertex surface, twice per redraw | new inner/outer coords arrays |
| `_surface_vtcs` (viewGet baseSurface) | same, plus it gives the vertex array a stable identity so the GUI can tell the geometry has not moved | new inner/outer vertex arrays, cortical depth |
| `_complex_field` (corAnalInterp): `amp*exp(i*phase)` | formed over every voxel of the scan before sampling, so it cost 60-115 ms per redraw regardless of how much was on screen | `viewSet overlayDataReplace` (builds a new data cell) |
| `_rotate_plan` (mrImRotate): sample grid + nearest-neighbour gather indices | a rotated flat rotates x, y and z at 11 depths -- 33 calls with an identical grid (8.8x) | shape, angle, bbox are the key |
| `get_roi_base_coords` | does not depend on the displayed slice, but `xformROIcoords` supersamples every ROI voxel when the ROI and base grids differ (~200 ms per slice change) | ROI edits replace the coords array; transform and voxel sizes are in the key |
| `compute_base` (last base only) | overlay edits (clip drags, colormaps) do not change the base, but it was recomputed every time (~175 ms for a rotated flat) | slice, orientation, rotation, base data, cortical-depth coords, clip, gamma, NaN colour |

Measured on the example session (`validation/perf_check.py`), `refreshMLRDisplay` went from 845 to
94 ms for the flat, 542 to 96 ms for the surface and 361 to 15 ms for the volume; the window's own
refresh of a surface went from ~656 to 168 ms and rotating one from a full redraw to 37 ms. Those are
*steady-state* figures (the caches are warm, as they are while dragging a clip slider or switching
overlays); the first draw of a new base or slice still pays the full cost.

| rotating or tilting a surface redraws everything | it moves the camera only -- `dispBase` forces `rotate = 0` for surfaces, so the rendered colours are identical -- and follows the slider live instead of waiting for the release (34 ms, was a full redraw). Flats and volumes still redraw, where rotation does change the image | gui/mainwindow.py, gui/imageview.py |
| surfaces are redrawn by re-uploading the whole mesh | when only the colours changed, just the vertex colours are replaced (the geometry is re-uploaded only when the base or cortical depth changes); falls back to a full upload if the vispy build has no `mesh_data.set_vertex_colors` | gui/imageview.py |

### Event-related analysis (2026-11-22)

`analysis/eventrelated.py` (stimconv, makescm, getr2, loadScan, getNumSlicesAtATime,
eventRelated, eventRelatedGUI/getEventRelatedVarname) and `analysis/stimvol.py` (getStimvol plus
the mgl functions getTaskParameters, getStimvolFromVarname, getVarFromParameters,
getTaskVarnames). Validated against the MATLAB analysis stored in the second example session
(`Concatenation/erAnal/erAnal.mat`, 10 runs concatenated, 4 conditions, hdrlen 17 volumes): the
stimulus volumes, the condition names and the design matrix are reproduced exactly, r2 is
bit-identical over all 686,974 non-NaN voxels, and ehdr/ehdrste differ by at most one ulp of the
single precision MATLAB stores them in (3e-8). See tests/test_eventrelated.py.

| difference | why | where |
|---|---|---|
| getStimvol is called once per scan, not once per block of slices | the stim volumes do not depend on which slices are loaded, and MATLAB recomputes an identical answer for every block | analysis/eventrelated.py |
| getr2 works on a chunk of voxels at a time instead of MATLAB's loop over (column, slice) | the voxels are independent, so only the BLAS summation order changes; the chunk is sized from a byte budget rather than the image shape | analysis/eventrelated.py |
| the row-by-row path of eventRelated (when `maxBlocksize` is too small for a single slice) is not ported | it only existed for 2 GB machines; the port raises and asks for a larger maxBlocksize | analysis/eventrelated.py |
| `eventRelatedPreProcess`, `eventRelatedMultiple` (`inplaceConcat`) and `getStimvolFromTraces` (old mgl stimfiles with a stimtrace) raise instead of running | superseded by the standard concatenation and by named task variables; `inplaceConcat` is hard-set to false by eventRelatedGUI itself | analysis/eventrelated.py |
| 'eventtimes' and 'afni' stimfiles, TR supersampling and stimulus durations raise | only mgl and pre-computed 'stimvol' stimfiles are ported; durations are only used by the GLM, which is not ported | analysis/stimvol.py |
| MATLAB's `keyboard` stops in getStimvolFromVarname (segment/phase/task out of range, no trials) | the port raises or returns empty, as elsewhere | analysis/stimvol.py |
| `num2str` for a stimulus value is reimplemented (integers exact, otherwise 5 significant digits) | condition names like `location=-9 and orientation=45` have to match MATLAB's strings character for character, because getStimvol matches conditions across runs by name | analysis/stimvol.py |
| viewGet 'stimfile'/'stimfilename' were "not ported" stubs and now work | needed by getStimvol; they reuse the already-ported `auxParam` recursion, which walks a concatenation back to its original scans | core/viewget_session.py |

An independent review of the port against the MATLAB sources (2026-11-22) found the items above
plus these, in paths the validation data does not reach. They are recorded rather than fixed
because in each case MATLAB's behaviour is a bug or an accident of MATLAB semantics:

| difference | why | where |
|---|---|---|
| `getTaskParameters` on a multi-task stimfile with events past the last trial returns all tasks (padded) | MATLAB's bare `return` skips `experiment = retval`, so it returns *only the offending task* and callers then index the wrong task | analysis/stimvol.py |
| `segmentTrace == 0` enters the event loop | MATLAB tests `if (task{phaseNum}.segmentTrace)`, i.e. truthiness, and skips the loop; the port tests for the field being present. Only reachable for stimfiles with no segment trace, which have no trials either way | analysis/stimvol.py |
| `trialVolume` for `segmentNum > 1` is pre-filled with NaN (so short trials are dropped) | MATLAB never initialises or clears it, so a trial that lacks the segment keeps a *stale volume number from the previous phase* | analysis/stimvol.py |
| the `{...}` cell-array form of a variable name builds `var1=[1] var2=[2 3]` names, and keeps every condition | MATLAB's live branch for cell varnames (getStimvolFromVarname lines 141-198) returns before the code that would make `(a & b)` names, and collapses N conditions into 1 | analysis/stimvol.py |
| a condition name repeated inside one run does not create an empty extra condition | MATLAB's `union` de-duplicates across runs but the port also has to de-duplicate within a run, or the design matrix gains an all-zero column | analysis/stimvol.py |
| `_every_` (makeEveryCombination) raises | it builds variable names by `eval`; use an explicit `a_x_b` cross instead | analysis/stimvol.py |
| `var=[...]` conditions accept number lists and `first:step:last` ranges only | MATLAB `eval`s the string, so any expression works there | analysis/stimvol.py |
| a non-numeric task parameter is kept verbatim instead of raising | MATLAB only needs `size(param,1)` | analysis/stimvol.py |
| `eventRelated` returns the last analysed scan's `d` | MATLAB returns the whole `erAnal.d` cell whenever it has more than one slot, and only ever attaches `r2` to element 1 | analysis/eventrelated.py |
| `getr2` always computes in double | MATLAB inherits single precision from the data when getNumSlicesAtATime drops to it (a ~1e-7 difference); only reachable with a maxBlocksize too small for one slice | analysis/eventrelated.py |
| the per-scan dialog's phaseNum list is not contingent on taskNum | MATLAB's `contingent=taskNum` needs a live dialog dependency; the port offers 1..max phases | analysis/eventrelated.py |
| `sameForAll` descriptions read `Event related analysis of <group>: <n>` | MATLAB's `description(1:groupNameLoc(1))` keeps one extra character, producing `...of CConcatenation: 2` | analysis/eventrelated.py |

### eventRelatedPlot and the canonical-HRF GLM (2026-11-22, later)

`plot/interrogators.py: event_related_plot` (eventRelatedPlot.m) and `analysis/glm.py`
(hrfDiffGamma, makeglm, getGlmContrast, eventRelatedGlm, eventRelatedGlmGUI). Validated by
tests/test_glm_reference.py against `validation/reference_glm.mat`, written by
`validation/glm_check.m` running mrTools' own functions on the 7T session (MATLAB R2025b,
2026-11-22). Agreement, all in double precision and all absolute: hrf 4.7e-16, hrf with
derivative 2.4e-13, design matrix 9.4e-16, ehdr 2.8e-14, ehdrste 5.8e-15, r2 1.7e-14, and the
same for the contrast quantities; stimvol and the condition names are identical. That is
floating-point accumulation order and nothing else.

| difference | why | where |
|---|---|---|
| the voxel time series is always drawn; MATLAB hides it behind a "Plot the time series" button when nFrames > 500 | an interrogator returns a FigureSpec rather than a live figure, and one voxel of a 1680-frame concatenation loads in 0.26 s | plot/interrogators.py |
| no "Compute error bars" or "Save data to workspace" buttons, and no `gEventRelatedPlot` global | they are MATLAB figure callbacks; the error-bar version (getr2timecourse on the ROI mean) is not ported | plot/interrogators.py |
| `d.peak` (peak amplitude fits in the legend and the fitted curves) is ignored | no ported analysis produces a `peak` field | plot/interrogators.py |
| an ROI that is in the click list but not loaded in the view is skipped | MATLAB passes the ROI struct straight to getROICoordinates; the port looks the view's copy up by name, and treating a missing one as empty would make it win the "smallest overlapping ROI" test | plot/interrogators.py |
| the ROI panel averages over voxels even when only one voxel passes the r2 cutoff (eventRelatedPlot and glmContrastPlot) | MATLAB's `mean(ehdr)` then collapses over *conditions* instead (`mean` takes the first non-singleton dimension), plotting one meaningless trace; glmContrastPlot's bars likewise become the std across conditions | plot/interrogators.py |
| an empty `overlayMin` means "no cutoff" | MATLAB's `r2 >= []` is `[]`, so an empty cutoff silently excludes every voxel | plot/interrogators.py |
| the beta overlays' `data` keeps its third dimension for a single-slice scan | MATLAB's `squeeze` drops it, which would make `amp.data{scan}` 2-D while `r2.data{scan}` stays 3-D | analysis/glm.py |
| `analysis.d` is a cell as long as the group | MATLAB grows it only to `max(params.scanNum)` | analysis/glm.py |
| the returned `d` is a copy with `r2` attached, and is always the last analysed scan | MATLAB returns the whole `erAnal.d` cell when it has more than one slot, and only ever attaches `r2` to element 1; its value semantics also mean the returned struct cannot reach back into the installed analysis, which here needs an explicit copy | analysis/glm.py, analysis/eventrelated.py |
| cancelling the HRF-parameter dialog cancels the analysis | MATLAB's `while askForParams` loop re-opens the top-level dialog instead | analysis/glm.py |
| hrf models other than `hrfDiffGamma` raise | the others (hrfBoxcar, hrfDeconvolution, hrfFslFlobs, hrfDoubleGamma) belong to the GLM_v2 plugin, which is not ported | analysis/glm.py |

## Statistics audit of mrTools (2026-11-23)

A sweep of mrLoadRet/Analysis, Plot, Plugin/GLM_v2 and the interrogators for summary statistics
whose n does not match the data they summarise (the glmContrastPlot class of mistake), done by an
independent sub-agent and checked against the source. Everything it found in *ported* code is in
"Fixed on purpose" above (glmContrastPlot, corAnalPlot, averageTSeries, timeSeriesStatsPlot,
getGlmContrast), as is setRangeToMaxAroundZero from the same day's re-check of "Kept on purpose".
It also found a port bug that was not MATLAB's: gethdr ignored `d.hrf`, so for a GLM the "Scaled
HRF" panel and the ROI mean showed raw betas instead of beta*hrf curves (fixed).

Found in code that is **not ported yet** -- fix these when porting:

| MATLAB | what is wrong | effect | reached |
|---|---|---|---|
| GLM_v2/newGlmAnalysis/glmPlot.m:207-210, `sqrt(mean(f.betaSte.^2,3))` | the "ROI estimate standard error (assuming no spatial correlation)" option leaves out the 1/n: the SE of a mean of n independent estimates is sqrt(mean(se^2)/n) | too large by sqrt(nVoxels), 10x at 100 voxels | ROI error-bar menu, option 3 (option 1 is the default) |
| glmPlot.m:241,247 with getGlmStatistics.m:890,893 | the bootstrap confidence interval is stored as its full width and drawn as +- that width | interval drawn twice as wide | only with the "(EXPERIMENTAL)" bootstrapIntervals option |
| GLM_v2/combineTransformOverlayFunctions/coherenceToP.m:19 | applies the one-regressor correlation t-test to a coherence fitted with two regressors (cos and sin) after detrending; the null is F(2, n-3) on C^2 | p about 10x too small near usual thresholds (n=160, C=0.25: 7e-4 instead of 6e-3) | Combine/Transform Overlays |
| combineTransformOverlayFunctions/rmHotellingT2.m:67 vs 70, 77-79 | mean vector from nanmean per variable, but N and the covariance from complete samples only | only when the variables' NaN masks differ | rarely |
| Plot/mlrSpikeDetector.m:121-126,147,156 | with useMedian, the interquartile range is used as if it were the SD | reported z is 0.74x a Gaussian z; the threshold is 1.35x stricter than stated | non-default useMedian box |
| getGlmStatistics.m:962 | in 'Or' mode the "T" overlay is sqrt(F) with more than one numerator degree of freedom, so it is not t-distributed (its p-values are right) | mislabelled statistic | 'Or' contrasts |

Not reachable in MATLAB (they error first or are switched off), so nothing to port as-is:
roisConfidenceInterval.m:103,354; makeCorrelationMap.m:16 (a syntax error, which also makes
erCorrelationPlot unreachable); glmAnalysis's permutation tests (`computeRandP` is undefined);
eventRelatedMultiple (eventRelatedGUI.m:63 forces inplaceConcat off); roiBaseOverlayPlot.m:129
(`meanAndRange` is undefined); projectOutMeanVectorPlot.m:114.

## MATLAB helpers in one module (2026-11-23)

`src/mrpytools/mlab.py` holds the one implementation of each MATLAB-behaviour helper that several
modules had copied (round, colon, length, size, row-vector and cell conversions, MATLAB's
colormaps), and core/colormaps.py the one implementation of mrTools' colormaps. Every result that
the old copies computed is unchanged except these:

| before | now | where |
|---|---|---|
| six of the seven copies of MATLAB's `round`, and two inline formulas, were `sign(x)*floor(abs(x)+0.5)`. The addition rounds, so 0.49999999999999994 gave 1 and the odd integers between 2^52 and 2^53 the next even one (MATLAB: 0 and the integer itself); io/nifti's copy also rounded the modulus of a complex value | `mlab.mround`: MATLAB's result for those inputs, and real and imaginary parts rounded separately as MATLAB does. Nothing in the validation data reaches these inputs | core/viewget_base_roi.py, viewget_session.py, viewset_session.py, validate.py, colormaps.py (from viewset_analysis.py), io/nifti.py, gui/logic.py |
| Edit Overlay knew MATLAB's ten maps and the eight two-argument mrTools maps; any other name in its popup (one added with viewSet 'colormaps', e.g. hotColdCmap) silently left the colormap unchanged. viewSet 'overlayCmap' (and viewSet 'colormaps') did not know pink, bone, copper, flag, rygbCmap, bicolorCmap or cmapExtendedHSV | both paths know every ported colormap, called as MATLAB calls it (rygbCmap and bicolorCmap still raise through 'overlayCmap', where MATLAB errors too: their numColors has no default). Maps both paths already made are identical, bit for bit | core/colormaps.py |
| two helpers raised where MATLAB gives a value or where the other copy did: `length` of a 0-d array (ValueError) and viewSet's cell helper given `''` (TypeError) | 1 (MATLAB's length of a scalar), and an empty cell (as analysis/reconcile.py's copy already did) | mlab.py |

Left as they were because they are not MATLAB's exact colon and the validated results were computed
with them (each could differ from MATLAB in the last bit): `_colon` in analysis/glm.py (hrf sample
times, `first + k*step`), `_colon` in render/rois.py (ROI supersampling offsets: counted back from
`b`, and the middle element is `a + m*d` where MATLAB's colon takes `(a+b)/2`) and the colon in
twoCondCmap. `mlab.mcolon` is MATLAB's algorithm.

Port bugs found while merging and fixed the same day (MATLAB's `round` was not used, so results
differed from MATLAB at exact halves): core/paramsinfo.py rounded a dialog field with `round=1` as
`floor(x+0.5)` (-2.5 gave -2; mrParamsDialog's `round` gives -3), and ignored `round=N` for N > 1
(N-1 decimal digits in MATLAB, now supported); analysis/stimvol.py used `np.round` (halves to even)
for getStimvolFromVarname's `round(varval*10^7)/10^7` and Python's `round` for getStimvol's
`round(stimDuration/tr)`, so a stimulus duration of exactly 2.5 TRs counted as 2 where MATLAB makes
it 3; analysis/eventrelated.py's getNumSlicesAtATime used Python's `round` for its row count. All
now use `mlab.mround`.

## FreeSurfer import (2026-11-24)

`io/freesurfer.py` ports freesurfer_fread3/read_surf/read_curv, freeSurfer2off, saveVFF, writeOFF
and mlrImportFreeSurfer, and replaces the `mri_convert` call with Python (load_mgh, reslice to RAS,
crop, NIfTI writer). **Checked against MATLAB's output on 2026-11-24** for CBPatient4_7T (0.7 mm,
cropped to 256^3): the .off and curvature files match MATLAB's vertex for vertex, and the volume's
voxel data, qform and sform are identical (tests/test_freesurfer_import.py, real-data tests run
with a local copy of the subject). One subject only, so other crop sizes rest on the same rules
checked synthetically.

| difference | why | where |
|---|---|---|
| the anatomy is converted in Python, not by FreeSurfer's `mri_convert --out_orientation RAS --cropsize ... --crop ...` | no FreeSurfer installation needed (the owner's request). Only volumes that are a voxel permutation of an RAS volume are handled -- every conformed FreeSurfer volume (T1.mgz, orig.mgz, ...); others raise `NotImplementedError` where mri_convert would interpolate trilinearly. The RAS template keeps the input's dims, voxel sizes and `c_ras` with the centre at voxel `dims/2`, so each flipped axis (x and z for LIA) loses input slice 0 and gets an empty slice 0; values are copied exactly (both confirmed by the identical CBPatient4_7T volume); a crop window past the edge is clipped, not padded (unconfirmed) | io/freesurfer.py |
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
the RAS anatomy, for voxel size d: nothing at 1 mm, 0.43 voxel for the 0.7 mm CBPatient4_7T (0.3
mm per axis, 0.52 mm in all). freeSurfer2off subtracts 1 *mm*; importSurfaceOFF's world2array
(xformSurfaceWorld2Array; array2world's origin is `-pixdim(6:8) - 1` and mlrImageReadNiftiHeader
sets pixdim(6:8) = 1) adds 2 *mm* back, so a vertex at tkregister RAS v lands at 1-based
`v/d + 1/d + N/2` instead of `v/d + 1 + N/2`: only one of the two offsets should be in mm, the
other is the 1-based offset of one *voxel*. Evidence:
- MATLAB's own .off files and volume header give a constant offset of 0.4286 voxel on every axis
  (`test_real_surface_offset_in_the_volume`);
- the image agrees: along lh/rh.white the white/grey boundary is sharpest (mean -dI/dn) at
  FreeSurfer's own vertex positions and 10-12% less sharp at MATLAB's (17.4 vs 15.6 and 16.8 vs
  14.8 per mm); the 1 mm s0017b, as a control, shows no offset and the same peak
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

## User-interface services, logging and error reports (2026-11-24)

Restructuring step 2 (notes/07): everything the core asks of a user -- MATLAB's disp, mrWarnDlg,
mrErrorDlg, questdlg/askuser, selectInList, uigetfile/uiputfile, mrParamsDialog, mrWaitBar,
mlrGuiSet, refreshMLRDisplay and mrInterrogator's updateInterrogator -- is one interface,
`core/ui.py` `UserInterface`, installed as `mlr.ui` (the main window installs its Qt version
while it is open). Without a GUI every answer is what it was before (the dialogs' defaults), so
no computed result changes. What users see differently:

| MATLAB / before | mrPyTools now | where |
|---|---|---|
| mrErrorDlg opens an errordlg with the message (MATLAB prints the stack in the command window). The port's GUI showed an exception from a widget callback, a redraw or a resync as one 8-second status-bar line "TypeName: message" (menu commands: a warning box with the message only), with no traceback anywhere | the status-bar line as before, plus an error dialog (title as before: ROI, File, Preferences, the analysis or interrogator name; "mrLoadRet" for widget callbacks) whose **Show Details...** holds the full traceback, chained exceptions included; the traceback also goes to stderr and to the log file. One dialog at a time: an error while one is open (a redraw failing behind it) goes to the status bar and the log only | gui/mainwindow.py, gui/dialogs.py, core/ui.py |
| -- | errors while the coordinates under the mouse are computed (hover readout, surface and multi-axis picking) open no dialog, as before (they would fire on every mouse move): their traceback goes to the log file at DEBUG level, once per code location | gui/mainwindow.py |
| an exception nobody catches is printed in the command window | `python -m mrpytools.gui` / `mrpytools gui` install `sys.excepthook`, so uncaught exceptions (including those PySide6 reports from Qt callbacks) get the same dialog and log entry; exceptions in other threads are logged with their traceback; Qt's own warnings go to the log | gui/app.py, core/ui.py |
| -- | the GUI writes a log: `~/Library/Logs/mrpytools/mrpytools.log` on macOS (shown by Console.app; `~/.mrpytools/mrpytools.log` if that folder cannot be written, and on other systems), DEBUG and up, timestamped, rotated at 2 MB with three old files kept; `MRPY_LOG_FILE` chooses another file, `MRPY_LOG_FILE=` (empty) none. The error dialog names the file | core/ui.py configure_logging |
| mrWarnDlg prints "Warning: ..." in the command window (and a warndlg if verbose) | unchanged in the GUI (stderr and the status bar) and in scripts (`warnings.warn`, attributed to the same line as before); now also in the log | core/ui.py |
| disp prints in the command window; the port's GUI printed disp messages on stdout, scripts nowhere | logged at INFO: the GUI shows them on **stderr** (and in the log file); scripts still print nothing unless they configure logging (`logging.basicConfig(level=logging.INFO)` or `mrpytools.core.ui.configure_logging()`) | core/ui.py |

The old hooks (`mlr.warn`, `mlr.disp`, `mlr.ask`, `mlr.params_dialog`, `mlr.progress`,
`mlr.gui_set`, `mlr.refresh_display`, `mlr.update_interrogator`, `mlr.gui_state`, the analysis
dialog hooks) keep their signatures and forward to `mlr.ui`; assigning one still replaces it.
Two hooks that were read but never installed by anything are gone, with their (dead) code paths:
`on_current_overlay_changed` (MATLAB relaunches an open Edit Overlay dialog when the current
overlay changes -- still not ported) and `function_exists` (viewSet 'defaultInterrogators' keeps
every name, as it always did here; MATLAB keeps only m-files on its path).

## Analysis registry (2026-11-24)

Restructuring step 3 (notes/07): each analysis type and Analysis-menu command is one
registration in `plugins/registry.py` (the built-in ones in `plugins/builtin.py`); the Analysis
menu, View/Modify Params & Recompute, the interrogator table and feval's reconcile/merge table
are built from it, and `load_plugins` imports plugin modules that register more (MATLAB:
mlrPlugin, mlrAdjustGUI 'add','menu'/'interrogator'). No computed result changes, and the menu
has the same items, order, separators and submenu. What users can see differently:

| MATLAB / before | mrPyTools now | where |
|---|---|---|
| View/Modify Params & Recompute evals the analysis' `guiFunction`, then its `function`. The port chose by `analysis.type`, so a GLM_v2 analysis (type 'glmAnal', guiFunction glmAnalysisGUI) loaded from a MATLAB session would have been rerun through eventRelatedGlm's dialog | chosen by `guiFunction` as in MATLAB (by type only for an analysis without one): a GLM_v2 'glmAnal' analysis says "Recomputing 'glmAnal' analyses made by glmAnalysisGUI is not available"; corAnal, erAnal, glmAnal/glmcAnal from eventRelatedGlm and their messages are unchanged. MATLAB itself fails on timeSeriesStats (its timeSeriesStatsGUI does not exist): still "not available" | plugins/registry.py recompute_analysis |
| -- | an error in Correlation / Event Related / GLM Analysis or in View/Modify Params & Recompute opens the error dialog titled with that command (it said "ROI"); macOS does not show message-box titles | gui/mainwindow.py `_run_registered` |
| -- | after Motion Compensation, Average, Concatenate or Time Series Statistics fails, the window resyncs and redraws as after the other menu commands (it did not), so whatever the command changed before failing (e.g. a new group) shows | gui/mainwindow.py `_run_registered` |

## Analyses in the background, with Cancel (2026-11-24)

Restructuring step 4 (notes/07): Correlation Analysis, Event Related Analysis, GLM Analysis and
Time Series Statistics run in three stages (core/jobs.py; the convention is in notes/05): after
the dialogs, *prepare* reads what the computation needs from the view and changes nothing,
*compute* works on that plain data without touching the view, *install* installs the result,
redraws and saves. A script's call (`cor_anal(v, params)`, ...) runs the three in a row and gets
the result, return value and side effects it always got -- bit for bit: tests/test_jobs.py
compares the split drivers with frozen copies of the old ones (tests/_legacy_drivers.py),
including saved files, warnings and progress calls. In the GUI, compute runs in a worker thread.
What users see differently:

| MATLAB / before | mrPyTools now | where |
|---|---|---|
| an analysis runs in MATLAB's only thread behind mrWaitBar and the window is frozen until it ends (the port: a window-modal progress dialog; eventRelated takes 80 s on the 7T data) | after its dialogs the analysis computes in a worker thread: the window stays usable for viewing (slices, bases, overlays, ROIs, interrogators, other groups) while a modeless progress dialog shows how far it got | gui/mainwindow.py, gui/jobs.py |
| no Cancel (mrWaitBar has none; Ctrl-C in the command window) | the progress dialog's **Cancel** (or closing that dialog) stops the computation before its next slice block (about a second on the 7T data): nothing is installed or saved, view and session stay as they were, and the status bar says "<analysis> cancelled" | core/jobs.py |
| -- | **one analysis at a time**: while one computes, every Analysis-menu item is disabled (the time-series commands and View/Modify Params & Recompute too); everything else in the window works | gui/mainwindow.py |
| the analysis switches the view to its group before computing | the view goes to the analysis' group when the result is installed -- back to it if the user moved to another group meanwhile -- so a script ends in the same state as before. An analysis that gives up before computing ("No stim volumes found", an unported option), fails or is cancelled now leaves the view on the group it was on (MATLAB and the old port had already switched) | the analysis drivers |
| a warning or error appears when it happens | an error in the computation opens the error dialog (with its traceback) when the job ends. Messages that come out of the computation (percentTSeries' negative-mean warning, getr2's and getGlmContrast's pseudo-inverse notes) are said right after it, in their order; corAnal's "ncycles set to 0" warning is said before computing; "Changing view to group" when installing | core/jobs.py |
| -- | closing the window (or quitting) while an analysis computes cancels it and waits for it to stop (at most 60 s); nothing is installed | gui/mainwindow.py `_stop_jobs` |
| getr2 opens and closes a progress bar of its own for every slice block (the port's mlr.progress did too) | one progress bar per analysis, advanced per slice block | analysis/eventrelated.py, glm.py |
| eventRelated / eventRelatedGlm run loadScan, stimfiles included, again for every slice block (MATLAB too) | loadScan's metadata is read once per scan (the same values; the 7T eventRelated got about 20 % faster), so "(loadScan) Setting total junk frames for all scans to 0" is said once per scan | analysis/eventrelated.py `load_scan_block` |
| -- | Motion Compensation, Average and Concatenate still run in the GUI thread behind a window-modal progress dialog, as before, but the window no longer resyncs or redraws half-way through them (it read half-updated views when the progress dialog let Qt process events) | gui/mainwindow.py `_run_registered` |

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
(Anatomy/x0017b_{left,right}_WM_Flat_*_Rad45, made by makeFlat at flatRes 4, thresholded) from
s0017b/surfRelax gives, with the default `blur_toolbox="matlabPyrTools"`, byte-identical .hdr/.img files as
saveAnat writes them (data and NaN mask bit-identical), every non-interpolated field equal (name,
coordMap file names and field order, dims, range, clip, type, vol2mag, vol2tal, permutationMatrix,
hdr) and coordMap.innerCoords/outerCoords within 8.6e-14 voxel (28 % of entries differ at all; zero
masks identical). tests/test_flat_import.py. ~0.25 s for those 8k-vertex patches at flatRes 4,
0.8 s for a 41k-vertex patch at flatRes 2, 3 s for a 138k-vertex hemisphere.

| MATLAB | mrPyTools | where |
|---|---|---|
| griddata 'linear' (scatteredInterpolant on MATLAB's Delaunay triangulation) | own triangulation: values agree to rounding (8.6e-14 voxel above), NaN outside the same convex hull; where four flat vertices are exactly cocircular the Delaunay triangulation is not unique and that quadrilateral may be split the other way (not seen in the real patches) | io/flat.py |
| `blur` is whichever blur.m comes first on the path: mrTools' (the two-tone image is about 0.25/0.75 in its [0 1] range) or matlabPyrTools' (filter normalised to sum 1, so a quarter of that: 0.0625-0.1875, and the last rows/columns of an odd-sized image are treated slightly differently). The example session's flats were made with matlabPyrTools first (their bases also have gamma 0.5) | matlabPyrTools' by default (the owner's choice, 2026-11-24), so new flats are as dark as the ones his MATLAB made, bit for bit; `import_flat_off(..., blur_toolbox="mrTools")` selects mrTools' own. Only the background image's brightness differs: coordinates, and so every value read off an overlay, are the same | io/flat.py |
| flats cut from FreeSurfer surfaces carry MATLAB's surface offset, (1/d - 1) voxels per axis (see "FreeSurfer import") | removed by default as for surfaces: `fix_freesurfer_offset` (None = auto for a FreeSurfer subject's surfRelax, `False` reproduces MATLAB; params may carry `fixFreeSurferOffset`), recorded in coordMap.offsetCorrection. It is applied to the surface vertices before interpolation, so pixels outside the patch stay 0, and on CBPatient4_7T the corrected flat's coordinates equal the corrected surface import's vertex coordinates interpolated on the flat grid exactly | io/flat.py |
| params.anatFileName with a directory part -- '../x.nii', which mrFlatViewer offers for anatomies one directory up -- is used relative to the current directory: loadAnat fails, then `b.vol2mag` errors | taken relative to the flat's directory, where mrFlatViewer loaded it from | io/flat.py |
| coordMap.flatFileName is mrFlatViewer's fixBadChars'd name, which names no file when the real name has characters fixBadChars changes (e.g. a leading digit) | the real file name; the base name is still the fixBadChars'd one | io/flat.py |
| with params (makeFlat) the base is always named after the flat file | an optional params field `flatBaseName` names it (the menu dialog sets it; makeFlat's params have none, so its bases are named as in MATLAB) | io/flat.py |
| vol2mag/vol2tal come from loading the whole anatomy into a temporary view (loadAnat) | read from the anatomy's .mat sidecar, the same values; loadAnat's "No base coordinate frame" warning is kept. flat.blurMap, computed and never used, is skipped | io/flat.py |
| a flat whose parent indexes exceed the chosen surfaces or curvature: index error | refused with a warning naming the sizes | io/flat.py |
| mrFlatViewer checks candidate outer surfaces against the inner list (so the default GM is listed twice and the inflated surface not at all), re-reads the first curvature guess for every candidate, and validates anatomies by loading each volume | each list is checked against itself, the first matching curvature file is used, anatomies are validated by their header; the defaults are MATLAB's | io/flat.py flat_viewer_choices |
| File > Base anatomy > Import flat: importFlatOFF's file dialog, mrFlatViewer (the patch on the surfaces in 3-D, with file popups), then importFlatOFF's 'Flat patch parameters' dialog | the file dialog, then one parameter dialog with mrFlatViewer's file popups (each with "Find file") and importFlatOFF's parameters, plus the fixFreeSurferOffset checkbox; no 3-D view; surfaces and curvature that do not have the patch's parent vertex count are refused before importing (mrFlatViewer drops them from its lists with a warning) | edit/surfaces.py |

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
**Checked against MATLAB on 2026-11-24** with all 20 flat patches in the local s0017b and
CBPatient4_7T surfRelax copies (each made by mrFlatMesh: z = 0, the perimeter vertices last and
exactly on the circle of the radius): rerun from their surfaces, centre and radius, the patch's
vertices (patch2parent, set and order) and triangles are identical for all 20, and the files are
byte-identical but for the `#parent_surface` line (the path on the machine that made them) for 19;
in the 20th one coordinate is one float32 ulp (2.3e-10) away. Four s0017b patches from September
2017 match with their centre one voxel lower: 0017b_mprage_pp.hdr was rewritten on 2 Oct 2017 with
pixdim(6:8) = 0 instead of 1 (see the start point below). tests/test_flatmesh.py,
tests/test_makeflat.py. Times: 1 s for an 8k-vertex patch of a 140k-vertex surface, 3.6 s for a
41k-vertex patch of a 266k-vertex 0.7 mm surface, 42 s for a 138k-vertex hemisphere.

| MATLAB | mrPyTools | where |
|---|---|---|
| `X = (speye(size(N)) - N) \ (P * X_zero)`: UMFPACK's sparse LU | BiCGSTAB (the system is not symmetric, so no CG) to a relative residual of 1e-14, then iterative refinement to the rounding floor (~1.5e-15): 1.9e-13 mm from a dense direct solve (numpy.linalg.solve) on a 7828-unknown patch (6.8e-9 mm when stopped at 1e-12), and the float32 coordinates written are MATLAB's in 19 of the 20 patches (above) | flatmesh/sparse.py, flatten.py |
| dijkstra.cpp, a Fibonacci-heap MEX file (dijkstra.m's dijk.m fallback is never reached) | a binary heap (heapq) with the same arithmetic -- the start node at `mxGetEps()`, path sums in the same order -- so the distances, the fixed point `D(v) = min D(u) + w(u,v)`, are MATLAB's bit for bit | flatmesh/mesh.py |
| work whose result makeFlat never reads: flattenSurfaceMFM's curvature blur and distance-map image (griddata), mrFlatViewer's patch preview (its own Dijkstra on the inner surface), loadSurfHandler's anatomy image and curvature | not done | flatmesh/, analysis/makeflat.py |
| flattenMethod 'surfRelax' (SurfRelax's surfcut and FlattenSurface.tcl, with the DYLD_LIBRARY_PATH of the author's machine) | not ported: the popup offers mrFlatMesh and, since 2026-11-25, two methods MATLAB does not have (next section); 'surfRelax' given in params warns and stops | analysis/makeflat.py |
| mrFlatViewer: the patch in 3-D on the surfaces or the volume, display popups (whichSurface, patchColoring, displayROIs), and live callbacks -- an edited x/y/z snaps to the nearest surface vertex, an edited radius or start point renames an automatically named patch | one parameter dialog with the other fields (path, flatFileName, radius, x, y, z, the file popups with "Find file"), then makeFlat's (flatRes, threshold, flattenMethod), both through `mlr.ui.ask_params`; the callbacks' effect is applied when the dialog is closed, giving the same params; "Find file" asks for the file then. Its file lists are built as MATLAB builds them (unlike Import flat's, io/flat.py) | analysis/makeflat.py |
| the clicked point is converted with cbiReadNiftiHeader's array2world, i.e. the anatomy header's stored pixdim(6:8), while surface and flat bases are built with mlrImageReadNiftiHeader's, where pixdim(6:8) is 1: for a header holding 0 there (s0017b's since 2 Oct 2017; old SurfRelax/mlrImportFreeSurfer .hdr files) the patch is centred on the vertex nearest a point one voxel up on each axis from the click (1.7 mm at 1 mm). On a base whose FreeSurfer offset was corrected (io/surface.py), or on the volume anatomy of a sub-millimetre FreeSurfer subject, the click is also 1/d - 1 voxels off MATLAB's surface coordinates | the click is mapped to where the surfaces are (`make_flat(..., fix_start_point=False)` reproduces MATLAB). Everything after is MATLAB's: the start point's x/y/z (in the name) are in the array coordinates of the header's stored pixdim(6:8), so a patch is named and computed as MATLAB names and computes it. Base coordinates of the centre = x/y/z + (1 - pixdim(6:8))/d - coordMap.offsetCorrection: name + 1 for s0017b, name - 0.4286 on a corrected CBPatient4_7T base (tests/test_makeflat.py checks both against MATLAB's patches) | analysis/makeflat.py |
| makeFlat runs in MATLAB's thread | three stages (core/jobs.py): the dialogs and the surfaces in the GUI thread; flattening, writePatchOFF and importFlatOFF in a worker thread with a progress bar and Cancel (cancelling before the patch is written leaves no file); newBase and the redraw in the GUI thread. Without a GUI it runs in one go and returns the base | analysis/makeflat.py |
| an interrogator is called and does what it does; makeFlat opens no figure | interrogators that act declare `background = True` (makeFlat): they get the window's job runner, no graph window opens, and a click is refused with a status-bar message while another job runs. viewGet 'mouseDownBaseCoords'/'mouseDownScanCoords' (were "not ported") are kept by run_interrogator as mouseDownHandler keeps them | plot/interrogators.py, gui/logic.py, gui/mainwindow.py, core/viewget_session.py |
| the interrogator popup lists mrGetPref('defaultInterrogators'): timecoursePlot, makeFlat, searchForVoxel | every registered interrogator, makeFlat second (searchForVoxel is not ported) | plugins/builtin.py |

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
| conformal | least-squares conformal maps (Lévy et al. 2002), free boundary, the two boundary vertices farthest apart pinned, solved directly (relative residual ~3e-14), scaled to the patch's 3-D area. Discrete LSCM can turn over a tangle of tiny triangles (16 in one cluster of the s0017b Rad75 patch, where the map is compressed 50-fold): such a fold is re-embedded locally with Floater's mean-value weights inside a ring that is held, grown until nothing is turned over (there: 22 vertices moved, summary unchanged) | flatmesh/conformal.py |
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
| s0017b left 77_44_114 Rad45 (8096) | mrFlatMesh | 0.54/1.68 | 0.50/1.29 | 22.3%/62.3% | 0.3 |
| | conformal | 0.80/2.79 | 0.07/0.18 | 26.3%/70.2% | 0.1 |
| | distance-preserving | 0.11/0.34 | 0.30/0.81 | 7.2%/14.8% | 4.3 |
| s0017b right 114_53_118 Rad45 (8611) | mrFlatMesh | 0.46/1.43 | 0.44/1.31 | 20.0%/52.6% | 0.3 |
| | conformal | 0.77/2.11 | 0.07/0.18 | 23.3%/63.8% | 0.1 |
| | distance-preserving | 0.09/0.29 | 0.27/0.70 | 6.4%/13.0% | 4.1 |
| s0017b left 83_49_122 Rad45 (8967) | mrFlatMesh | 0.50/1.63 | 0.54/1.35 | 21.1%/58.6% | 0.4 |
| | conformal | 0.79/2.62 | 0.07/0.19 | 23.4%/75.0% | 0.1 |
| | distance-preserving | 0.10/0.36 | 0.32/0.85 | 7.5%/15.9% | 5.2 |
| s0017b right 111_55_129 Rad45 (9036) | mrFlatMesh | 0.49/1.45 | 0.47/1.33 | 20.2%/44.6% | 0.3 |
| | conformal | 0.89/2.46 | 0.07/0.18 | 26.2%/78.7% | 0.1 |
| | distance-preserving | 0.10/0.31 | 0.30/0.71 | 7.1%/13.5% | 5.2 |
| s0017b left 88_45_123 Rad75 (20984) | mrFlatMesh | 0.79/2.10 | 0.48/1.23 | 29.3%/84.0% | 1.2 |
| | conformal | 1.05/2.71 | 0.07/0.17 | 30.9%/71.5% | 0.3 |
| | distance-preserving | 0.16/0.54 | 0.47/1.33 | 11.3%/23.0% | 21.9 |
| CBPatient4_7T left 106_27_84 Rad45, 0.7 mm (16446) | mrFlatMesh | 0.48/1.53 | 0.61/1.32 | 21.3%/60.5% | 0.6 |
| | conformal | 0.91/2.39 | 0.06/0.16 | 27.8%/72.1% | 0.2 |
| | distance-preserving | 0.09/0.30 | 0.29/0.72 | 6.7%/13.7% | 10.6 |
| CBPatient4_7T left 106_27_84 Rad75, 0.7 mm (41064) | mrFlatMesh | 0.79/2.09 | 0.63/1.32 | 31.5%/79.1% | 2.3 |
| | conformal | 1.39/2.95 | 0.05/0.14 | 39.4%/94.4% | 0.5 |
| | distance-preserving | 0.16/0.54 | 0.44/1.27 | 10.7%/21.8% | 50.4 |

The distance-preserving times include the conformal start and the geodesic neighbours (2-11 s);
the whole makeFlat job adds the cut and mrFlatMesh's flat (1-4 s) and the import (~1 s): 12 s for
the 16k-vertex 45 mm patch, 54 s for the 41k-vertex one, in the sandbox (Python 3.10, numpy 2.2).
The barrier's setting matters on large patches: with weight 1 and threshold 0.1 the stress
squeezed some triangles of the 41k-vertex patch to 1e-11 of their area, every later step was
limited by them, and after 600 iterations the energy was 6 times what the setting above reaches in
375 (metric 28% against 10.7%).

## Plots menu, registry menus and figures (2026-11-25)

Step 1A of session 8: the Plots menu, the Overlays menu, File > Import / Export, Edit > Scan and
Edit > Select Plugins are built from the registry (plugins/registry.py; one registration per
item, the not-yet-ported ones as disabled placeholders); plots are FigureSpecs shown with
`mlr.ui.show_figure` (graph windows, named windows, click and key handlers); Plots > Mean Time
Series, Mean Fourier Amp, Motion Correction Matrices and Calculate Distance (segments) are
ported. tests/test_plots_reference.py compares them with MATLAB (validation/plots_check.m).

Fixed on purpose (switches reproduce MATLAB):

| MATLAB behaviour | mrPyTools | where |
|---|---|---|
| plotMeanFourierAmp.m takes `nframes` and `framePeriod` from the *first* scan of the list for every scan: the spectrum of a longer scan is cut at the first scan's half length and every frequency of a scan of another length is mislabelled (`meanfft/(nframes/2)` scales it wrongly too); a shorter scan errors. Equal-length scans (the usual case, and every 'Current Scan' item) are unaffected | each scan's own frame count and period (`per_scan_frames=False` reproduces MATLAB, including its error for a shorter scan) | plot/plots.py `plot_mean_fourier_amp` |
| dispmotioncorrect.m's angle `2*acosd(0.5*sqrt(trace(R)+1))` is complex where rounding puts the argument above 1 (a trace a hair above 3: a near-identity transform with a scale above 1), and `plot(theta,'ko')` then draws the imaginary parts against the real parts -- a different plot for the whole scan | the real part is plotted against the image number (0 for those frames); `matlab_complex_angles=True` reproduces MATLAB. The 7T session's 168 transforms have traces below 3, so nothing changes there | plot/plots.py `dispmotioncorrect` |
| calcDist.m 'roi': the euclidean distances from the first point ignore the voxel size (`% JB (06/06/2017): NEED TO ADD SCALING FACTOR SOMEWHERE HERE`), unlike 'segments' and 'pairs' -- voxels, not mm, on a non-1 mm base | scaled to mm (`matlab_roi_euclidean=True` reproduces MATLAB). Not reachable from the menu (only 'segments' is) | plot/calcdist.py |
| calcDist.m's warning about a point far from the surface tests `if (distances>1)` -- the whole vector, so it is said only when *every* point is more than 1 voxel from its nearest vertex -- and prints assignToNearest's *squared* distance as the distance | each point more than 1 voxel from its vertex is reported, with its distance in voxels (`matlab_far_points=True` reproduces MATLAB's test and number) | plot/calcdist.py |
| calcDist.m with a getpts point outside the image: sub2ind errors; a point on the flat image outside the patch (base coordinates 0): measured from the surface vertex nearest the volume's corner, a meaningless distance | a warning naming the point; nothing is computed | plot/calcdist.py `points_to_base_coords` |
| crashes: calcDist(v,'roi') without coordinates (`coords` undefined after "ROI method not implemented"); calcDist 'pairs' with an odd number of coordinates (index beyond the list); tseriesROI of an ROI without coordinates; plotMeanFourierAmp for an ROI with no voxel in a scan (`meanfft(1:floor(nframes/2))` of an empty spectrum) or an ncycles beyond the spectrum | None (after MATLAB's message); the last point ignored, as the getpts branch already does; no voxels (no panel in plotMeanTSeries); an empty panel; no signal marker | plot/calcdist.py, analysis/signalproc.py, plot/plots.py |

What users see differently:

| MATLAB | mrPyTools | where |
|---|---|---|
| Plots > Mean Fourier Amp > '... Select Scans': the callbacks (mrLoadRetGUI.m:2560, 2590) do not check the selection, so a cancelled selectInList falls through plotMeanFourierAmp's `ieNotDefined('scanList')` and plots *every* scan (the Mean Time Series callbacks check it) | a cancelled selection plots nothing, as for Mean Time Series | plot/plots.py `mean_fourier_amp_command` |
| Calculate Distance: getpts on the main axes, blocking; the segments drawn with `line(...,'linewidth',3)` until the redraw; the distances printed in the command window | a point-picking mode on the main image (click adds a point -- the line follows the pointer --, double-click or Enter finishes, Backspace removes the last point, Esc or any other command cancels); the line stays until the redraw; the distances (MATLAB's lines) go to the log and to an information dialog, with any far-point warning; fewer than two points: a warning | plot/calcdist.py, gui/mainwindow.py `pick_points` |
| Calculate Distance with the base's surface folder missing (the session moved to another computer): "Could not find surface file", nothing else | asks for the folder (as mrLoadRetGUI's Flat Viewer item does: "Find anatomy folder from which this flat was created") and remembers it as the base's baseCoordMapPath; cancelled: MATLAB's warning | plot/calcdist.py |
| Motion Correction Matrices on a scan without transforms: "No associated motion correction transforms" in the command window | the same text in the status bar (and the log) | plugins/builtin.py |
| the plots run in MATLAB's only thread (nothing else runs meanwhile) | the plots (Mean Time Series, Mean Fourier Amp, Motion Correction Matrices, Calculate Distance) and Edit > Scan's information items may run while an analysis computes in the background, as the interrogators could; the other registry items wait for it | plugins/registry.py `concurrent` |
| File > Import / File > Export: enabled submenus (Export > Anatomy and Time Series only say "not yet implemented") | a submenu none of whose items is enabled is disabled itself -- File > Import and Export until they are ported; all of MATLAB's items are there (Export > Anatomy and Time Series are disabled placeholders); Edit > Scan has MATLAB's Edit Stimfile placeholder and GLM_v2's separators. Calculate Distance's submenu is disabled except on a flat, as mlrGuiSet 'baseType' disables it | gui/mainwindow.py, plugins/builtin.py |
| -- | Window > New Graph Window opens an empty graph window that becomes the current one (the next plot goes into it, with 'Replace'); a plot window that a later plot replaces keeps its place on the screen | core/ui.py `show_figure` |

Kept on purpose:

| quirk | where |
|---|---|
| Plots > Mean Time Series > 'Current ROI, ...' with no ROI selected plots *every* ROI (plotMeanTSeries' `ieNotDefined('roiList')` default); Mean Fourier Amp > 'Current ROI, ...' shows an empty window (its default is the current ROI) | plot/plots.py |
| mrLoadRetGUI.m:2755 `if ~exist('dijkstra') == 3` (meant to warn when the mrGray MEX is missing) is always false -- `~exist(...)` is 0 or 1 -- so MATLAB never warns; dijkstra is part of the port, so there is nothing to warn about | plot/calcdist.py |
| calcDist maps the picked points through the first cortical depth's base coordinates (`baseCoords(:,:,1)` of a 4-D cursliceBaseCoords) but builds the surface at the mean depth; the nearest vertex absorbs the difference | plot/calcdist.py |
| tseriesROI keeps voxels with NaNs (meanTSeries' nanmean and the Fourier mean skip them frame by frame), unlike loadROITSeries, which drops them; each slice is converted by percentTSeries on its own, the voxels in tseriesROI's order | analysis/signalproc.py |
| dispmotioncorrect's `hline(0)` is visible only when 0 lies within the automatic y range (MATLAB's xaxis freezes the y limits before hline draws): reference lines do not widen the range | gui/graphwindow.py |
| calcDist's messages keep MATLAB's spelling ("betwen", "Euclidian") | plot/calcdist.py |

Unavoidable: pyqtgraph picks its own automatic axis ranges and ticks where MATLAB rounds its
limits to "nice" tick values (the numbers plotted are the same); dispmotioncorrect's `newView`
(a view MATLAB never deletes) has no counterpart -- the transforms come from the same file.

## Display EPI Images and Spike detection (2026-11-25)

Step 2A of session 8: Plots > Display EPI Images (Plot/mlrDisplayEPI.m; plot/epi.py) and Plots >
Spike detection (Plot/mlrSpikeDetector.m; analysis/spikes.py for calcSpikeInfo and the dialog,
plot/spikes.py for the figure and its controller), viewGet 'spikeinfo' (viewSet 'spikeinfo' was
ported before). Both windows are FigureSpecs driven by modeless parameter dialogs, as in MATLAB;
FigureSpec gained colorbars, text in several colours and partial redraws. Compared with MATLAB by
tests/test_spikes_reference.py (validation/spikes_check.m).

Fixed on purpose (switches reproduce MATLAB):

| MATLAB behaviour | mrPyTools | where |
|---|---|---|
| mlrSpikeDetector's spikePlotImage reads the image of frame f as `loadTSeries(v,scan,slice,f)` -- frame f of the file -- while calcSpikeInfo numbered the frames after dropping the junk frames: with junk frames the image, its FFT and the green components shown for a spike come from different frames (junkFrames earlier) | the file's frame junkFrames + f, the frame analysed (`SpikeFigure(..., matlab_frame=True)` / `mlr_spike_detector(..., matlab_frame=True)` reproduces MATLAB). Scans without junk frames (the example sessions') are unaffected | plot/spikes.py `SpikeFigure.file_frame` |
| imageg transposes an image with more rows than columns, but the green boxes of the spike's FFT components stay at their untransposed positions ("why should x and y be inverted (and does that matter ?)"): on such a scan they mark the wrong components | the boxes are transposed with the image (`matlab_boxes=True` reproduces MATLAB). Square or wider images (the example sessions') are unaffected | plot/spikes.py `SpikeFigure._image_panels` |
| crashes: mlrDisplayEPI's 'display all scans' with a scan of a smaller image after a larger one (`epiImage(...,scnaNum) = thisEpi`: an undefined variable); the spike figure of a scan whose slice means are flat (`set(...,'yLim',[a a])`); switching the controller to a scan with more slices than the first (the colour order is the first scan's) | the smaller image padded with NaN as the code intends; a +-1 range; colours for the new scan's slices | plot/epi.py `_all_scans`, plot/spikes.py |

What users see differently:

| MATLAB | mrPyTools | where |
|---|---|---|
| Spike detection computes in MATLAB's only thread, loading each scan whole as double (a 7T scan of 120x120x52x168 is 1 GB) | it computes in the background with a Cancel button (prepare/compute/install, core/jobs.py), one slice at a time; the same arithmetic per slice, the spikes put in MATLAB's order (frame by frame). MATLAB's saveSession after storing the spikeInfo is kept (its second-writer guard may stop it: the spikeInfo then stays in memory) | analysis/spikes.py |
| the parameter dialog's scan selection: mrParamsDialogSelectScans' rows (a scan number with an include checkbox, file name and description per scan, Select all scans) | one `include` row of scan numbers, every scan listed in its help (as Motion Compensation's include row); only the current scan at first, as MATLAB's includeList | analysis/spikes.py `spike_detector_params` |
| the controller dialog has only OK (and Recompute); closing the figure leaves it, and its next callback errors on the missing figure | its Cancel (or close box) closes the figure without storing the spikeInfo; closing the figure closes the dialog. Rebuilding the dialog (a new criterion or scan changes the popup's labels) opens it where the old one was, as MATLAB rebuilds it in place | plot/spikes.py, gui/dialogs.py `params_dialog(replace=...)` |
| after switching scans in the controller, the figure keeps the first scan's name | the name follows the scan shown | plot/spikes.py `figure_name` |
| spikePlotImage switches the view to the spikeInfo's group (`viewSet(v,'curGroup',...)`) at every redraw, and calcSpikeInfo does when computing | the image is read from that group's file directly; the view is put on the group once, when the results are installed | plot/spikes.py, analysis/spikes.py |
| the time-series cursor follows the mouse through the time-series axes' coordinates, so over the spike matrix (x limits half a frame apart) it lags half a frame; the slice labels ('Slices: 1 2 ...') are placed one by one by their text extents | the cursor goes to the frame under the mouse; the labels are one multi-coloured text at the top left (x = 10, as MATLAB's first) | plot/spikes.py |
| mlrDisplayEPI draws a view's images into a new graph window (selectGraphWin 'make new'), which then becomes the window the interrogators' plots replace, and data or files into mlrSmartfig('mlrDisplayEPI') | always the named window 'mlrDisplayEPI' (not a graph window): plots never draw into it and its OK closes only it. One display at a time, as MATLAB's global gMLRDisplayEPI (a second call takes over the first's dialog and leaves its window behind): opening another closes the first, window and dialog | plot/epi.py |
| an edit in the dialog draws twice: mlrDisplayEPICallback with the boxes as edited -- with two display-all boxes ticked, the whole series read as double -- then mlrDisplayEPIdeselectAll's drawing after unticking | one drawing, after unticking; only the slices and frames shown are read (MATLAB reads every slice of the frames shown, so 'all frames' reads the whole series) | plot/epi.py `dialog_callback`, `_ViewSource` |
| mrCache('init',1000): up to 1000 composed images, however large | at most 1000, and at most 256 MB together (`CACHE_BYTES`; the least recently used go first) | plot/epi.py `ImageCache` |
| the dialog's close box does nothing (modeless); the image window closed by the user is re-created by the next drawing, a running movie included | Cancel and the close box close the display like OK; closing the image window stops a movie, and the next edit in the dialog opens the window again | plot/epi.py |
| every image redraw raises the window (`figure(fignum)`) | a figure's updates (clicks, keys, movie frames, dialog edits) leave the windows' order alone, so the dialog stays in front; only a figure's first drawing raises its window | gui/dialogs.py `QtFigureHandle`, gui/graphwindow.py |
| 'Display nifti header' prints to the command window | a text window in a fixed-width font (and the log) | plot/epi.py `show_header`, core/ui.py `text_window` |
| mlrDisplayEPI('x.nii'): setext(v,'hdr') looks for x.hdr only and gives up | the .hdr if there is one, else the file named | plot/epi.py `_open_file` |
| a volume passed in keeps its class: an integer volume's 0-255 image is computed in integers (rounded) | composed in double | plot/epi.py |
| with defaultPrecision 'single', calcSpikeInfo and the EPI composition compute in single precision | the files are read in that precision, the arithmetic is double | analysis/spikes.py, plot/epi.py |

Kept on purpose:

| quirk | where |
|---|---|
| mlrDisplayEPI's frames are the file's frames 1 ... nFrames (junk frames are not skipped; the last junkFrames frames are never shown); slice and frame beyond a smaller scan are clamped in the drawing but not in the dialog | plot/epi.py |
| titles: all frames shown as a montage still read 'frame f/n' (the frame field's value), all scans 'Scan: s' (the scan field's); the time-series title's unbalanced parenthesis ('... at z>4.0)') | plot/epi.py, plot/spikes.py |
| a movie over slices leaves 'display all frames' ticked (a movie of montages); a movie over scans unticks only 'display all scans' | plot/epi.py `animate` |
| the controller's criterion cannot go below the one the spikes were detected with; its popup lists only scans with spike information; OK stores the cursor and criterion in the session's spikeinfo (viewSet) without saving | plot/spikes.py |
| a component of a spike counts when `fft - mean > criterion*std` (z values are stored per component); maxZvalue ignores NaN (0/0 where a component never changes) as MATLAB's max | analysis/spikes.py |
| the nifti header's numbers through MATLAB's `%i` (a voxel size of 2.5 reads 2.500000e+00); the button's name displayNifitHdr | plot/epi.py `nifti_header_text` |

Unavoidable: MATLAB's FFTW and numpy's FFT, and their sums in a different order, differ by
rounding: z values agree to ~1e-12, and a component whose z value equals the criterion to within
that may be found on one side only (tests/test_spikes_reference.py allows exactly those);
pyqtgraph draws the colorbar and its ticks its own way.

## Guard against a second writer of mrSession.mat (2026-11-25)

Not in MATLAB. mrLoadRet keeps the session in memory and saveSession overwrites mrSession.mat
without looking, so with the same session open in MATLAB and in mrPyTools whoever saves last
silently discards what the other added (scans made by averaging, concatenation or motion
compensation, groups, edits). mrPyTools stamps the file when it reads it (open_session) and after
every write (size, mtime and SHA-256; io/session.py `SessionStamp`), and before overwriting it
(core/mlr.py `save_session`) checks that it is still that file.

| what | how | where |
|---|---|---|
| a change | the SHA-256 of the file differs, and so does that of its bytes after the 128-byte MAT header (whose text holds the time of writing: the same session saved again is no change); a file only touched is no change | io/session.py `session_change` |
| the question | `mlr.ui.ask_question`: when mrPyTools read or last wrote the file, when it was modified, its sizes, the groups and scans (by file name) in the file that mrPyTools lacks; Overwrite or Cancel (the default). A deleted file: Save or Cancel | core/mlr.py `save_session` |
| Cancel | raises `SessionChangedError` and writes nothing: the command that saved (viewSet newScan/deleteScan/newGroup/deleteGroup/stimFilename, Edit session/group, Average, Concatenate, Motion compensation, File > Save mrSession) stops; its change stays in memory only. In the window this is a warning in the status bar and the log, not an error dialog (core/ui.py `report_error`: the exception is `declined`). A later save asks again; closing and reopening the session loads the other program's version | core/mlr.py, core/ui.py |
| no GUI | the default, Cancel: scripts get `SessionChangedError`; `save_session(force=True)` overwrites without asking | core/mlr.py |
| Overwrite | the file on disk is first copied to `mrSession.overwritten-<yyyymmdd-HHMMSS>.mat` (mrSession.mat.bak is replaced at every save), then written | io/session.py `keep_overwritten_copy` |
| not compared | a session never read from that file: built in memory by a script, or after viewSet homeDir; mrInit writes its file itself and opening the session stamps it | |
| limits | not a lock (a write in the milliseconds between check and write goes unnoticed); MATLAB has no guard, so saving in MATLAB after mrPyTools still discards mrPyTools' changes. Not done: noticing a change before saving (reload offers, file watching); mrLastView.mat | |

## searchForVoxel, Select Plugins and Edit > Scan (2026-11-25)

**searchForVoxel** (plot/searchvoxel.py) is in the interrogator popup after makeFlat, as in
mrGetPref('systemInterrogators'). A click opens 'Look for voxel'; OK switches base, orientation
and slice and marks the nearest voxels; continuous mode shows the chosen base's three slices
through the voxel under the pointer while the dialog is up.

| MATLAB | mrPyTools | where |
|---|---|---|
| 'Look for voxel' is modal through uiwait, which leaves the main window usable -- continuous mode needs that | a modeless dialog whose OK and Cancel act through its callbacks; the interrogator returns at once. Without a GUI the dialog answers with its defaults (the clicked voxel), as a modal dialog does, and the search runs | plot/searchvoxel.py |
| the dots: `refreshMLRDisplay; hold on; plot(x,y,'.')` on the main axes, gone at the next refreshMLRDisplay | the same lifetime: marks the window's next redraw draws over the image and the redraw after drops (`mlr.interrogator[viewNum]['marks']`); the matching reads the cursliceBaseCoords render.display computes for the new slice, as MATLAB reads its refreshed view | plot/mainimage.py, gui/mainwindow.py, gui/imageview.py |
| multi-axis display: the dots go into whichever axes is current, matched against a cursliceBaseCoords left from the last single-axis display | matched on the current orientation's slice; no dots drawn (the message gives the position) | plot/searchvoxel.py |
| continuous mode replaces the figure's WindowButtonMotionFcn / WindowButtonDownFcn and draws in the current graph window (selectGraphWin: the plot there is replaced) | mouse functions the window calls after its readout (`mouse_moved`) and instead of the interrogator on a click (`mouse_pressed`); a named window 'searchForVoxel', so graph windows keep their plots; closing it ends continuous mode | plot/mainimage.py, gui/logic.py |
| continuous mode draws only when the orientation is 'default' (the panels stay as they were otherwise) | draws for every orientation (the three panels do not depend on it) | plot/searchvoxel.py |
| continuous mode keeps the base2base of the base that was current when the parameters were last set, though the pointer's coordinates are the current base's | base2base recomputed when the main window shows another base | plot/searchvoxel.py |
| redraws the three panels on every mouse move | redraws when the base voxel under the pointer changes (the dot moves by voxels) | plot/searchvoxel.py |
| dispOverlay: computeOverlay for the current base; image() fails with several overlays showing (a 4-D sum) and with none in the slice (no alphaMap) | computeOverlay for the chosen base; the first overlay; none: the plain slice | plot/searchvoxel.py |

Fixed on purpose:

| MATLAB | mrPyTools |
|---|---|
| `viewSet(v,'sliceOrientation',whichSliceOrientation-1)` with {'default','axial','coronal','sagittal'}: 'axial' sets 1, which viewSet calls sagittal, and 'sagittal' sets 3, axial (coronal is right) | the name goes to viewSet: each orientation shows what it says |
| surfaces: `plot3(baseVoxel(1),baseVoxel(2),baseVoxel(3))` in axes that show viewGet baseSurface, whose vertices have x and y swapped: the dot is beside the voxel unless x = y; no search radius | a dot on the vertex whose rounded base coordinates at the displayed depth (the depth the coordinate readout uses) are nearest the voxel, if within maxSearchRadius; MATLAB's warning otherwise |
| the continuousMode checkbox is `'editable',isempty(startBaseNum)`: locked on when there is a volume base, changeable only when there is none (where it can only say "not implemented") | always changeable; on by default with a volume base, as in MATLAB |
| a base without base2scan (not aligned): inv([]) fails | an error naming the base |

Kept: the slice is left as it is when the voxel's slice is outside the base; MATLAB's texts
('No voxel within %f of searched for voxel...', 'Scan voxel [...] projects to [...]', 'BaseCoord:
x y s', 'Voxel: [...] not found in base ...'); maxSearchRadius 5; color2RGB's colour list. Dots
are drawn 6 pixels wide on the image and 12 on a surface (MATLAB's '.' markers at MarkerSize 6
and 30 are drawn a third of that).

**Edit > Select Plugins** (edit/plugins.py). MATLAB lists the plugin directories it finds and
saves the names ticked in the cellstr preference selectedPlugins (~/.mrDefaults.mat); a view
installs them when it opens. The preference is shared with MATLAB:

| | mrPyTools |
|---|---|
| plugins | Python modules `mrpytools.plugins.<name>` (plugins/registry.py `available_plugins`: help from the module docstring, read without importing it); none ship yet. MATLAB's 'pluginPaths' and PluginAlt directories are MATLAB's: not read |
| Default, GLM_v2 | built in (mrPyTools is mrLoadRet as GLM_v2 modifies it): shown as always on; never added to or removed from the preference |
| other names in the preference | the Python plugin of that name if there is one (a checkbox: unticking it removes the name, so MATLAB's plugin of that name goes too -- one preference, one meaning per name); otherwise shown as a MATLAB plugin not ported and kept, in its place |
| what is written | a 1 x n cellstr of the names (`{}` when none): mlrPlugin brace-indexes the preference, so a char array would break every start of mrLoadRet; it ignores names it has no directory for, so a Python-only plugin is harmless to it (MATLAB's own dialog drops such names when OK'd, as it drops any name it does not list) |
| when | only when the selection changed (MATLAB writes on every OK); then mlrPlugin's restart warning |
| loading | gui/app.py loads the selected Python plugins before it builds the window (a restart is needed, as in MATLAB); one that fails to import is reported in the log and on stderr and left out (MATLAB's eval would stop the start) |

**The preferences file** (core/prefs.py `save_prefs`, used by `set_pref(..., save=True)`, so also
by Edit > Preferences): MATLAB saves its whole in-memory copy (figloc and prefs) whenever it sets a
preference. mrPyTools now reads the file again just before writing and replaces only the named
fields (before, it wrote back the copy it had loaded at start, losing what MATLAB had saved
since); it refuses to write a file holding a value it cannot write back (function handles or
objects, which would become []), and writes uncompressed, as MATLAB's `save ... -V6`.

**Edit > Scan** (edit/scans.py): Add Scan, Copy scan(s)... and Paste Scan as GLM_v2 changes them,
Delete Scan (deleteScans), Link Stimfile, Unlink Stimfile. Dicom Info, View in mlrVol and Edit
Stimfile stay placeholders.

| MATLAB | mrPyTools |
|---|---|
| Copy scan(s)... cancelled: `MLR.clipboard = scan` with `scan = []` empties the clipboard | the clipboard is left as it was |
| Paste Scan / Add Scan name new files tseries-<yymmdd / mmddyy>-<HHMMSS>: two within one second get the same name -- copyNiftiFile then asks to overwrite, and Yes leaves both scans pointing at the second one's data (Add Scan's cbiWriteNifti overwrites without asking) | the time moves on by a second until the name is free (as io/tseries.py save_new_tseries already did) |
| Delete Scan: `viewGet(v,'scanNum',file)` without a group finds the file in every group, and the first match's number is deleted in the current group -- another scan when an earlier group has a scan of that file name under another number | the file is looked up in the current group |
| `strcmp(dir, tseriesDir)` / `strcmp(dir, etcDir)`: the same directory spelled another way (a symbolic link) is another directory (Add Scan copies the file, Link Stimfile refuses it) | compared as directories |
| messages in the command window only | also a status-bar line ('Pasted 1 scan: ...'); MATLAB's disp messages go to the log |

Kept: pasted scans keep the copied scan's description, junk frames, frames and original file
and group, take header, voxel size, frames and frame period from the copied file, and lose its
stimfile link (viewSet newScan gives a new scan empty auxParams); Add Scan's mmddyy (where
saveNewTSeries has yymmdd) and its Edit Group dialog; Delete Scan leaves the files (mrCleanDir
removes them); a single scan is copied without asking.
