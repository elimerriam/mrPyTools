# Differences from MATLAB mrTools

Policy (PLAN.md §3.3, agreed 2026-11-19): reproduce behaviour that changes what users see; fix
crashes and data errors; list every deviation here.

## Fixed on purpose

| MATLAB behaviour | mrPyTools | where |
|---|---|---|
| `viewGet 'datadir'/'tseriesdir'/'roidir'/...` create missing directories as a side effect (recreating pruned `Raw/`) | reading never creates directories; writers create only the directory they write into | io/session.py |
| corAnal merge drops `trigonometricFunction` from old params | (Phase 6) | — |
| `setRangeToMax` for alpha overlays calls `clip` where it means the alpha overlay's clip (computeOverlay.m:168/170): with mrTools first on the path that is mrTools' own clip.m, which returns 1 and 2, so the alpha range is [1 2] and nearly every voxel gets full alpha (the alpha overlay has no effect); behind MATLAB's built-in clip (R2024a+) it errors | uses the alpha overlay's clip | render/overlay.py |
| `setRangeToMaxAcrossSlices[AndScans]` compare with `colorRange(1)`/`(2)` (linear indexing: overlay 1's row) | each overlay's own row | render/overlay.py |
| surfaces imported from FreeSurfer (mlrImportFreeSurfer's freeSurfer2off, then importSurfaceOFF) land (1/d - 1) voxels off the anatomy on each axis for voxel size d: 0.3 mm per axis at 0.7 mm, nothing at 1 mm (details and evidence: "FreeSurfer import" below) | import_surface_off corrects it by default for surfaces in a FreeSurfer subject's surfRelax (`fix_freesurfer_offset=False` reproduces MATLAB); `mrpytools fix-surface-offset` corrects existing MATLAB-made bases | io/surface.py, cli.py |
| `setRangeToMaxAroundZero` (computeOverlay.m) takes `max(abs(overlayIm(mask)))`, which indexes overlay 1's slab, so a second displayed overlay gets overlay 1's colour range (the setRangeToMax branch uses `overlayIm(:,:,iOverlay)`). Previously listed under "Kept on purpose"; moved 2026-11-23 because it changes the colour scale. | each overlay's own values | render/overlay.py |
| an overlay with no base->scan transform makes maskOverlay return empty images (later code may error) | overlay values NaN: only the base shows | render/overlay.py |
| loadAnat errors (`||` on an empty operand) when a sidecar `base.type` is `[]` | treated as a volume (type 0) | io/anat.py |
| mlrImageHeaderLoad: a NIfTI `dim(1) > 7` with no zero entry leaves `nDim = []` (typo `nDim == 7`) | nDim = 7 | io/mlrimage.py |
| mlrImageGetAllFilenames (mustNotHaveDotInFilename=1, as mrInit calls it) ignores a file whose name has a '.' other than the extension's and proposes renaming it to `setext(fixBadChars(stripext(name),{'.','_'}),'hdr')` (mlrImageGetAllFilenames.m:73): 'bold_2_5mm.hdr' for 'bold_2.5mm.nii', 'x_y_nii.hdr' for 'x.y.nii.gz' -- a single-file NIfTI renamed .hdr is listed, but its data are looked for in bold_2_5mm.img, so it cannot be read | the warning proposes the file's own extension -- 'bold_2_5mm.nii', 'x_y.nii.gz', 'x_y.hdr' -- as importTSeries' does already (importTSeries.m:69); the rest of the text MATLAB's (2026-12-05) | io/mlrimage.py |
| mlrLoadLastView refuses an mrLastView.mat without viewSettings.version >= 2 and renames it to `.mat.old` (R2014b+ cannot load old figure handles) | loaded with a warning; nothing renamed | io/session.py |
| mrOpenWindow's fallback `dir('Anatomy/*.img')` also lists dot files (AppleDouble `._x.img` on Box/SMB volumes sort first and fail to load) and directories | skipped; case-insensitive match on macOS as MATLAB's dir | core/lastview.py |
| mrInit: a scan whose xyzt_units time code is not 8/16/24 gets no framePeriod ([] for later scans; for the first scan the next line errors) | framePeriod `[]` for every such scan | core/mrinit.py |
| fixFramePeriods errors (undefined `timeUnit`) for NIfTI's microseconds code 24 | message says 'microsec' | core/mrinit.py |
| mrInit.m:220 converts a NIfTI time unit of microseconds (code 24) with `pixdim(5)./10e6`, i.e. 1e7, so a 2 s TR is stored as 0.2 s -- inside the 0.01-100 s range fixFramePeriods accepts, so nothing warns. (Previously listed under "Kept on purpose"; moved 2026-11-23 because it changes the TR.) | divides by 1e6 | core/mrinit.py |
| mrInit/makeEmptyMLRDir error on an empty magnet/coil/pulseSequence popup list; getStimFiles errors on an unreadable stimfile or a name like `x261204_stim01.mat` (unused number parse); several stimfiles matching one `stimfileMatchList` prefix error | `''`; skipped; accepted; first match used | core/mrinit.py |
| mrReadme tests `exist('Readme.txt','file')`, which also finds readme.txt files on the MATLAB path (mrTools/readme.txt, mgl/readme.txt; case-insensitive on macOS), so mrInit always asks to replace a Readme.txt that is not in the session | only `<session>/Readme.txt` counts | core/mrinit.py |
| mlrImageOrient accepts an orientation with a non-axis letter (e.g. 'LPX') and then fails indexing with 0 | rejected like other invalid orientations (returns xform `None`) | io/mlrimage.py |
| glmContrastPlot's ROI panel divides the std across the `roin` voxels that pass the r2 cutoff by `sqrt(size(roi.scanCoords,2))`, i.e. by *every* voxel in the ROI (glmContrastPlot.m:188,190), so its error bars are too small by sqrt(roin/nTotal): 3x when 11 of 100 voxels pass. Invisible when nothing is cut off. | divides by sqrt(roin), the n the std was taken over. (Commit 0967456's message wrongly described the MATLAB version as a deliberate quirk.) | plot/interrogators.py |
| corAnalPlot's ROI error bars (corAnalPlot.m:49) are `std(100*roi.tSeries/mean(tseries),1,1)/sqrt(n)`: the spread of the voxels' *raw* intensities scaled by the ROI's grand mean, drawn on the detrended percent series of the ROI mean. Voxel baselines differ by tens of percent, so the bars mostly measure that: about 4x too large on the example session's retinotopy (median 2.9% against 0.74% for its 200 most coherent voxels, voxel-mean CV 41%). | each voxel goes through the same percent conversion as the plotted line (computeCoranal's percentTSeries); the bars are the standard error across voxels (std normalised by N as in MATLAB), n = voxels whose conversion is finite | plot/interrogators.py |
| averageTSeries.m:219,232 adds the scans with `nansum` but divides by `length(scanList)`, so where k of N scans are NaN (outside a warped or motion-compensated scan's field of view) the average is (N-k)/N of the true mean, and 0 where every scan is NaN | divides by the number of scans with data at that voxel and frame (NaN where none); without NaNs the arithmetic is exactly MATLAB's | analysis/average.py |
| timeSeriesStatsPlot.m:39-43 averages, plots and Fourier-transforms the ROI over *every* frame, so its title's Mean/Median/STD/mean-std include the junk frames that the voxel panel and the timeSeriesStats overlays drop (a few bright pre-steady-state frames inflate the STD several-fold); for a one-voxel ROI its `mean(roi.tSeries)` averages over time instead of voxels | junk frames dropped, as for the voxel; the ROI mean is always over voxels | plot/interrogators.py |
| getGlmContrast.m:115 takes the residual degrees of freedom as `length(d.volumes)-size(scm2,2)`, counting only the contrast columns although the null-space columns were fitted too, so every contrast standard error is too small by sqrt((n-nEV)/(n-nC)): 0.9991 for the 7T concatenation (1680 frames), about 0.96 for one 168-frame run with 16 regressors | dof = n - nC - nNull; tests/test_glm_reference.py checks the port equals MATLAB times exactly that factor | analysis/glm.py |
| overlapCmap with numColors not divisible by 3 (Edit Overlay's default of 256 colours, for example): the subscripts `numGrays+numColors/3+1 : numGrays+2*numColors/3` are not integers, so MATLAB errors | the bounds are truncated: 256 colours give red rows 1-85, green 86-170 and blue 170-256 (blue overlapping green by one row, as MATLAB's does when numColors is divisible by 3). viewSet 'overlayCmap' always uses 96 colours, where nothing changes | core/colormaps.py |
| makeFlat centres the patch away from the clicked point: one voxel per axis (1.7 mm at 1 mm) when the anatomy's header holds pixdim(6:8) = 0 (mrFlatViewer reads it with cbiReadNiftiHeader, the bases are built with mlrImageReadNiftiHeader's 1s), and MATLAB's FreeSurfer offset on an offset-corrected base or a sub-millimetre FreeSurfer subject's volume (details: "makeFlat and mrFlatMesh" below) | the click is mapped to where the surfaces are (`fix_start_point=False` reproduces MATLAB); the patch's name and file are computed as MATLAB's | analysis/makeflat.py |
| Delete Scan (viewSet.m:677 `deleteScan`) removes `scanParams(scanNum)` but not `auxParams(scanNum)`; viewGet reads `auxParams(s)` by scan number (viewGet.m:392-418, guarded only by its length), so from the deleted scan on every scan of the group reads its predecessor's stimfile, dicomInfo, eye position, spike info and fid file -- and so do MotionComp/Average/Concatenation scans made from them (viewGet.m:439-441 falls back to the original scans' entries). Saved into mrSession.mat, MATLAB reads the same shifted links: event-related and GLM designs built from the wrong stimfile, silently. Example session: after deleting Raw's scan 1, scan 1 (run02) reports run01's dicomInfo series number, 16 entries for 15 scans | `auxParams(scanNum)` is removed too when it exists (the struct keeps its fields: a single entry leaves a 1x0 struct, which MATLAB reads as no auxParams, since every reader checks the length); `view_set(v, 'deleteScan', scanNum, False)` and `delete_scans(..., fix_aux_params=False)` reproduce MATLAB; `mrpytools check-session <session>` reports (never fixes) groups with more auxParams than scans, MATLAB's signature, listing each scan's file beside the entry it reads | core/viewset_session.py, edit/scans.py, cli.py |
| warpAffine3 'linear' without a border runs the myCinterp3 MEX (myCinterp3.c), which moves a point lying exactly on the last column, row or slice in by 1e-8 so as not to read past the volume. In a dimension of size 1 that moves every point outside, so a single-slice volume comes back all badVal (NaN in motion compensation, concatenation and averaging with 'linear'). And its sum takes all eight neighbours, so a NaN neighbour of weight 0 (a whole-voxel shift beside NaN voxels, e.g. a scan that was warped before) makes the value NaN | a single slice is interpolated; a NaN neighbour of weight 0 is left out (as interp3). The 1e-8 move itself is reproduced (2026-11-30): a warped concatenation's data then equal MATLAB's to the bit (tests/test_projection_reference.py; they were 7e-8 off at the volume's edges), and tests/test_registration.py compares with a line-by-line transcription of myCinterp3.c | analysis/registration.py |
| A concatenation whose runs do not each have exactly one stimfile. A run whose original scan has no stimfile linked: viewGet 'stimfile' leaves it out of the list (removeEmpties, viewGet.m:332-345), and getStimvol takes the list in order (getStimvol.m:233-412: the i-th stimfile with `junkFrames(i)` and `runTransition(i,:)`), so the events of every run after the missing one are put into the run before it and the last run gets none, without a message -- event-related and GLM designs silently wrong (checked on tutorial 4's synthetic session with run 2 unlinked: stim04's events at run 2's frames, run 4 empty); a missing last run is left without events, as silently. A run linked to two stimfiles is no stimfile too many: viewGet 'auxParam' nests the two in that run's entry (viewGet.m:392-459: an original's cell is unwrapped only when it holds one), so the list has one entry per run and getStimvol stops at `d.stimfile{i}.filetype` of the cell (getStimvol.m:236, an error; the port stopped with an AttributeError) -- so does a run that is an average of scans with a stimfile each. A concatenation linked itself to one stimfile (its own auxParams, which viewGet reads instead of its runs') gives getStimvol one stimfile for its runs: run 1's frames keep their events, every later one is removed ('(getStimvol) Removing <n> event(s) from concatenated scan 1:...'), without another word. pRF (v2)'s getStim takes the same list: checkStimForAverages pairs `stim{i}` with `originalScanNum(i)` (pRFFit.m:936-951), each run after a missing one gets a later run's stimulus, and pRFFit stops at the run after the last entry ('Index exceeds', pRFFit.m:128); a run whose scan is linked to two stops it too (checkStimForAverages compares a cell's `.im`, or indexes `originalScanNum(2)` of a scan made from one) -- but not a run that is an average of scans with one stimfile each: viewGet nests them in the run's entry, pRFGetStimImageFromStimfile recurses, and checkStimForAverages compares the scans' images (differences in fewer than stimImageDiffTolerance percent of the volumes pass with a message, more ask) and keeps the first (pRFFit.m:935-1006) | refused before anything is computed, naming the runs -- their positions from viewGet 'auxParam' 'stimFileName' with removeEmpties 0, which keeps a run without a stimfile in its place (analysis/stimvol.py `stimfile_links`; viewGet 'stimFile' with removeEmpties 0 does too) --, what MATLAB does with it, the commands that link a stimfile and, for a missing run, how to include a run without events on purpose: `(getStimvol) This scan is a concatenation of 4 runs, but 3 stimfiles (261211_stim01.mat, 261211_stim04.mat, 261211_stim05.mat) were found for it: run 2 (MotionComp scan 2, made from Raw scan 2) has no stimfile. Each run needs exactly one stimfile ...`; a run with two: `... run 2 (Raw scan 2) has 2 (ev2.mat, ev3.mat)`; a run that is an average: `... run 1 (Averages scan 1, an average of 2 scans) has 2 (afni1.mat, afni1.mat)` -- for which the message names the way MATLAB takes too, one stimfile linked to the average itself (Edit > Scan > Link Stimfile: a scan's own link is read before those of the scans it was made from); the concatenation linked itself: `(getStimvol) This scan is a concatenation of 4 runs, and it is linked itself to 1 stimfile (ev1.mat), not its runs. MATLAB's getStimvol reads it as run 1's: ...` (without the scan's numbers -- a d a script built -- the count only). A run without events on purpose: a stimvol file holding none (`stimvol = {}`; works in getStimvol whatever the other runs' kind, in MATLAB too -- validation/stimvol_check.m 'concatEmptyRun' --, though Event Related Analysis and GLM Analysis take the variable names from run 1's stimfile, so not as run 1 beside mgl stimfiles, and GLM analysis (v2)'s dialog wants one kind of stimfile in every run). (2026-12-05, tutorial 4; the positions, the run with two and pRF 2026-12-06; the concatenation linked itself, the averages' runs of pRF after the review of 2026-12-06.) `get_stimvol(..., matlab=True)` or `mrpytools.analysis.stimvol.MATLAB_STIMFILES_IN_ORDER = True` reproduces MATLAB's order for a missing run or a concatenation linked itself to fewer stimfiles than runs (validation cases concatMissing2/4, concatOwnLink); a run with several is refused either way (MATLAB's error). pRF (v2): refused only where MATLAB's pRF goes wrong -- another number of entries than of runs, a run whose scan (not an average) has several stimfiles, an average one of whose scans has several: `(pRFFit) This scan is a concatenation of 3 runs, but stimfiles (sv1.mat, sv3.mat) were found for 2 of them: run 2 (...) has no stimfile. ... Otherwise the stimfiles would be taken in order: each run after a missing one would get the stimulus of a later run, and MATLAB's pRF stops with an index error at run 3.` (StimError), before any image is drawn; a concatenation of averages runs as MATLAB's (each average's images compared, the first kept: `check_stim_for_averages`); `get_stim(..., matlab=True)` skips the check. Existing sessions: `mrpytools check-session <session>` reports concatenations whose runs and stimfiles do not pair (cli.py `check_stimfiles`; README.md) | analysis/stimvol.py, analysis/prf/stimulus.py, cli.py |

## Kept on purpose (MATLAB quirks reproduced)

| quirk | where |
|---|---|
| `base2mag` with sform_code 0 uses the *current* base's qform; `base2scan` fallback uses the *current* scan's/base's qforms (pass `cur_base_qform`/`cur_scan_qform`) | core/xforms.py |
| `cbiReadNiftiHeader`'s `is_analyze` is `[]` (never true), so qform44/sform44 are always computed | io/nifti.py |
| `cbiCreateNiftiHeader` sets `qform_code` (not `sform_code`) to 1 when an sform exists with sform_code 0 | io/nifti.py |
| `cbiWriteNifti` integer conversion: slope = max/MAXINT (in the data's integer class for integer data), round half away from zero, saturate; NaN written as 0 for every integer type, int16 included (-32768 only for prec 'short' with short_nan, the one case where cbiWriteNifti's code reaches it) | io/nifti.py |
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
| corAnalPlot (and the other callers of loadROITSeries) hand it the clicked ROI's struct, and loadROITSeries' getROICoordinates installs every struct it is handed in the view itself -- viewSet newROI with replaceDuplicates, which replaces the loaded ROI of that name, and viewSet writes the view into MLR.views (not into a copy of the view; corrected 2026-12-05) | the interrogators look the ROI up by name in the view (its last match, as viewGet roiNum) and pass its number; loadROITSeries never installs anything in the view (section "loadROITSeries" at the end) -- and reads an ROI named with one character with its own voxels, where MATLAB's getROICoordinates reads the current ROI's (same section) | io/roitseries.py, plot/interrogators.py |
| interrogators draw into MATLAB figures | they return a `FigureSpec` (panels/traces/titles); the GUI draws it with pyqtgraph in a graph window (same layout: 2x3 grid for corAnalPlot, 2x1 for timecoursePlot); only the registered interrogators are available -- timecoursePlot, makeFlat (which makes a flat base instead of plotting: see "makeFlat and mrFlatMesh"), corAnalPlot, timeSeriesStatsPlot, eventRelatedPlot, glmContrastPlot (plugins/builtin.py), plus what Python plugins register; user-written MATLAB interrogators cannot run | plot/interrogators.py, gui/graphwindow.py |
| drawROI 'line': a horizontal line drawn right-to-left or a vertical line drawn upwards gives no voxels (`x1:x2` is empty when x1 > x2) | the points are ordered like the sloped case | roi/draw.py |
| drawROI 'polygon' uses `roipoly`/poly2mask | scan conversion with poly2mask's boundary convention (centres on the bottom/right edge are in, top/left out: exact for vertices on pixel centres, measured). For other vertices a few pixels along the edges (centres within ~0.06 px of an edge, on its inner side) are in Python but not in MATLAB (5 of 143 and 2 of 142 pixels in phase4_check) | roi/draw.py |
| drawROI 'contiguous' tests `base2scan - eye(4) > 1e-6` without `abs` (negative deviations, e.g. flips, are missed, so the scan mask is used unresampled) | uses `abs`: the mask is resampled whenever the base is not in scan space | roi/draw.py |
| drawROI on surfaces | only the Polygon tool (as in MATLAB); the vertex under the mouse is found by projecting the mesh to the screen and taking the nearest vertex of the front-most face under the pointer (MATLAB: select3d); shortest paths use heapq Dijkstra instead of the compiled dijkstrap (no mex needed), ties between equally short paths may differ | roi/surface.py, gui/surfpick.py |
| drawROI blocks on `ginput`/`getpts`; rectangle needs two clicks | event-driven tools (roi/tools.py): rectangle also by press-drag-release, Esc cancels, Backspace removes the last polygon/line point, Enter also ends single-voxel selection; a double-click ends polygon/line without adding a duplicate final point | roi/tools.py |
| ROI dialogs (new ROI, edit, combine) are mrParamsDialog windows; Combine has an extra "Do combination" button | the same fields in the generic parameter dialog; OK does the combination | roi/commands.py |
| saveROI's `pathStr` argument is ignored (reset to [] at the top of the function) | `save_roi(path=...)` honours it | roi/ops.py |

| Edit Overlay: 'userDefinedCmap' calls a MATLAB function; colormap functions come from MATLAB/mrTools | MATLAB's maps (hot, hsv, pink, cool, bone, copper, flag, gray, jet; mlab.py) and all of mrTools' colormapFunctions (core/colormaps.py) are ported once and used by both Edit Overlay and viewSet 'overlayCmap'; a user-defined function name only produces a warning; cmapExtendedHSV uses its default compression 1.2 instead of asking; Edit Overlay calls cmapHSV with numColors only (MATLAB's list passes it numGrays and numColors, which errors) | edit/overlay.py, core/colormaps.py |
| mrParamsDialog (figure with its own layout engine, groups, scan sliders, array tables, plugins' dialogs) | `gui/paramsdialog.py`: one row per parameter (string, numeric with incdec/minmax/round, array as text `[a b]` or `[a b; c d]`, popup, checkbox, pushbutton, statictext, contingent, live callbacks, modeless); `group=` rows (updated 2026-12-04): a popup with a list per value of the row it depends on switches with it, each value's choice kept (core/paramsinfo.py ContingentPopup), and the per-scan values of text and number rows are kept by the command's own Qt-free state class, whose rows' callbacks show a scan's values through `mlr.ui.params_set` -- what the user sees is MATLAB's (mrInit's 'Choose group parameters': core/mrinit.py MrInitGroupDialog; motion compensation: analysis/motioncompgui.py); a text typed into a field and not committed is committed before an arrow, a push button, a checkbox, a popup or OK acts, as MATLAB's edit box commits when another control is clicked (section "mrInit's dialogs and `mrpytools init`" at the end) | gui/paramsdialog.py, core/paramsinfo.py, core/mrinit.py |
| Info dialogs print/pop up lots of fields; scanInfo shows stimfile names and the mat file's params | the same read-only parameter lists. Edit > Scan > Info (updated 2026-12-05) has scanInfo's dialog rows in its order with its names and help texts (scanInfo.m:99-139; the help texts were abbreviated before -- MATLAB's typo 'TR. This is retrieved frome the dicom header information.' kept): after the 'Original<i>' rows the stimfiles four to a row, 'stimFilenames1' for one, 'stimFilenames1to4', 'stimFilenames5', ... for more (each file's last path component, joined by ', '; those of the original scans for a scan made from others: viewGet stimFilename flattened by cellArray(...,-1)), help 'Names of associated stimfiles'; at the end the fields of the params struct in the scan's associated mat file (viewGet 'params': a motion-compensated, averaged or concatenated scan's <tseries>.mat), help 'Parameter from associated mat file' -- numeric fields as num2str writes them, text fields as they are; not logical, cell or struct fields, nor tseriesfiles, groupname, description, filename (any case) or a field whose name holds 'groupname'; totalJunkedFrames as num2str writes it, 'type=string' as MATLAB's row (it showed '[0.0]'). A params that is a struct array or no struct, or a mat file that cannot be read, gives no rows where MATLAB errors. Compared with MATLAB's scanInfo by validation/setstimfile_check.m (part C) | edit/info.py |
| Edit > Preferences writes ~/.mrDefaults.mat (as mrSetPref does) | same: changed preferences are saved to the MATLAB file (set `MRPY_MRDEFAULTS` to use another file) | edit/prefs.py |
| arrow keys do nothing in mrLoadRet (mrAcceleratorKeys is inactive) | View > "Arrow Keys" (off by default): Left/Right slice, Up/Down scan, except while a text field/list/popup/slider has the focus | gui/mainwindow.py |
| Edit Group lets you edit descriptions, junk frames and number of frames in a small window | the same fields in a parameter dialog (changing junk frames resets nFrames = totalFrames - junk, as the MATLAB window does) | edit/objects.py |
| corAnalGUI: stepper dialog with per-scan widgets and a Copy button | one table (row per scan: (Re-)compute, # cycles, detrend, spatialnorm, trigonometricFunction) with "Copy selected row to all scans"; fresh params still default to recompute = 0 and ncycles = 0 (nothing is computed until you tick and enter cycles) | gui/coranaldialog.py |
| corAnal computes slice by slice with a MATLAB waitbar | slice by slice with a progress dialog (`mlr.progress`); the vestigial 'Surface'/'Flat' viewType branches are not ported (volume views only) | analysis/coranal.py |
| Analysis > View/Modify Params & Recompute calls the analysis' GUI function | the analysis registry finds the current analysis by its guiFunction (by its type if it has none) and reruns it through its own dialog (seeded as the Analysis-menu item seeds it): corAnal, erAnal, glmAnal/glmcAnal; other analyses say they are not available (see "Analysis registry" below) | plugins/registry.py |

| Average / Motion Compensation (/ Time Series Statistics) dialogs | **updated 2026-11-30** (section "Motion Compensation and Average Time Series: the dialogs" below). Average Time Series: averageTSeriesGUI's own figure (a Qt dialog over a Qt-free model: scan stepping, per-scan include / shift / reverse, Copy, 'New' group) instead of typed lists -- the typed generic dialog stays for scripts and tests without a GUI. Motion Compensation (Full, Within, Between): MATLAB's dialog is motionCompGUImrParams' mrParamsDialog, not the motionCompGUI figure (which cannot start in MATLAB); the port's has its per-scan rows (scan selector, include box, file and description of the scan shown) and 'Set crop region', a picker on the base scan's first frame (selectCropRegion's steps in one window), instead of the typed `include` list and the six typed crop numbers. Time Series Statistics has no GUI function in MATLAB (timeSeriesStatsGUI does not exist). (Concatenate is not one of them: mrTools 987169c094 has no concatTSeriesGUI -- the menu item calls concatTSeries(view), whose mrParamsDialog, selectInList of the scans and warp-base-scan dialog the port shows as MATLAB does) | analysis/{average,averagegui,motioncomp,motioncompgui}.py, plot/cropregion.py, gui/mcdialogs.py |
| Warps accept interpMethod 'nearest', 'linear', 'cubic', 'spline' (interp3 / interpn); warpAffine3's border B (addBorder method 3) | all four, and the border (2026-11-30), **compared with MATLAB R2025b on 2026-12-01** (validation/interp_check.m, tests/test_interp_reference.py: every recorded value equal to 1e-12, every NaN and Inf as MATLAB's): 'cubic' is cubic convolution (Keys, a = -1/2, the edge sample the parabola's: `3 f1 - 3 f2 + f3`; three samples are enough), and -- MATLAB's own fallback -- 'linear' in every dimension when any dimension has two samples; 'spline' the tensor-product not-a-knot spline (the line for two samples, the parabola for three), in every dimension -- the time axis of warpAffineInterp3 and sliceTimeCorrect too (render/interpn.py). NaN or Inf in the data and NaN / Inf query points: the two rows below. Two limits: 1-D 'cubic' is MATLAB's pchip (interp1) and raises NotImplementedError here (no caller interpolates a 1-D array; 1-D 'spline' is allowed); interp2's default extrapval is None like interp3's (NaN, but a 'spline' extrapolates with its end cubics, as MATLAB's does). With a border MATLAB interpolates on the grid `1-B .. n+B`: 'nearest' rounds the warped coordinate itself (the port shifted it by B first, which rounded 6.499999999999999 + 2 up and took the next voxel: fixed 2026-12-01, case #34). sliceTimeCorrect reads its series frame by frame from the file (float32 output; the file is the same bytes as with the whole series in memory). A time series is read frame by frame as floats (a spline the frames whose time-slope coefficients matter, and 2^3 volumes of spatial arrays; every frame of the series is checked once for NaN and Inf -- the frames the spline reads as it reads them, the others in one more pass -- and when one holds either, the whole series is 'linear' -- the row below --, which reads the two frames around each query time); a border of B voxels is MATLAB's `addBorder(.,B,B,3)`, whose four BxB corners stay 0 (kept: they are in what MATLAB interpolates). interp_check.m's part F (the user's re-run of 2026-12-01 21:06) confirmed the rules the two rows below had inferred | analysis/registration.py, render/interpn.py, render/imgproc.py, analysis/motioncomp.py |
| 'cubic' / 'spline' with NaN in the data (measured, interp_check.m part B: a 7x8x6 volume with one NaN); 'spline' with Inf in the data (part F2e) | MATLAB: **'spline'** builds the tensor product as spline.m does, the last griddedInterpolant dimension first, each a vector-valued spline that drops every data site at which any value is NaN (chckxy) -- so every slice across dimension 3 (interp3, interpn; interp2: every row; a time series: every frame) that holds a NaN anywhere is left out and interpolated from the other slices: the result is finite everywhere, the NaN's own node included, but in that slice it is no longer the data (equal to MATLAB to 4e-15); with fewer than two slices left MATLAB errors "Insufficient finite values to interpolate." (part F2c recorded it) -- e.g. an overlay with NaN in every slice (outside a mask). One NaN voxel changes a whole slice: the example session's Averages corAnal amp and ph hold 51 NaN voxels in slices 1-33 and 54, so a 'spline' resampling of them keeps slices 34-53 and *extrapolates* slices 1-33 from them -- at the grid nodes a median relative error of 1e4. **'cubic'** multiplies all 4^N stencil samples, a NaN of weight 0 too: on a NaN's lines the grid positions up to two before and one after it are NaN (exact grid positions arise when a resampling keeps the slices). **+-Inf in the data, 'spline'**: one +Inf makes every value of MATLAB's spline NaN -- its NaN slopes reach every coefficient (measured, F2e: a 5x6x5 volume with one +Inf, interp3 without an extrapval, all 152 queries -- every one inside -- NaN). **Inferred from F2e, and confirmed by part F2f** (added 2026-12-02, probing each; his run of 2026-12-02 12:49 agrees with every probe: tests/test_interp_reference.py `test_f2f_the_inf_rules_inferred_from_f2e`): a -Inf does the same; an extrapval given stays outside; interp2 and 4-D interpn the same; with NaN too, the slices holding a NaN are dropped first and an Inf left in the others does the same -- inside the kept slices' range, beyond which the extrapval stays (F2c's measured rule) --, while an Inf only in a dropped slice changes nothing more. The port: **'spline' of data that hold a NaN -- or an Inf or a -Inf, with or without NaN (the user's decision of 2026-12-02) -- is 'linear' instead, by default** (fixed, the user's decision of 2026-12-01) -- exactly what the same function gives for 'linear', bit for bit: interp3's, interp2's, interpn's (`interpn_linear`), warpAffine3's own 'linear' (myCinterp3's arithmetic with its 1e-8 edge move, with a border interp3's: what interpMethod 'linear' gives, and MATLAB's 'linear' warp to the bit -- interp3's 'linear' would differ from both by 1e-8 of a neighbour on the last column, row and slice), warpAffineInterp3's (interpn 'linear' of the series). Being linear it is NaN only where a NaN sample has a weight (+-Inf where an Inf has one, NaN where an Inf and a -Inf both have), and **NaN outside [1, n] where a spline without extrapval would extrapolate** (the extrapval where one is given -- the warps always give badVal, so nothing changes outside for them). Each call says so through mlr.warn (the GUI: the command window and the status bar; a compute stage, Apply MotionComp Transforms: its job's messages, said when compute is done), naming what the data hold: "(interp3) Data with NaN interpolated with 'linear' instead of 'spline' (MATLAB's spline would drop every slice holding a NaN; matlab=True reproduces it)", "(interp3) Data with Inf interpolated with 'linear' instead of 'spline' (MATLAB's spline would be NaN everywhere; matlab=True reproduces it)" (+Inf, -Inf or both), "(interp3) Data with NaN and Inf interpolated with 'linear' instead of 'spline' (MATLAB's spline would drop every slice holding a NaN and be NaN everywhere if a slice it keeps holds an Inf; matlab=True reproduces it)" (`render.interpn.nonfinite_kind`) -- naming interp2 ('row'), interpn, warpAffine3 or warpAffineInterp3 ('frame') as the case is; each text at most once a minute (`render.interpn.SPLINE_NAN_REPEAT_SECONDS`: the warps of motion compensation, Average and Concatenate go frame by frame, the display (interpMethod 'spline') redraws at every step); a prepared volume (getNewSpaceOverlay: exports, importOverlay, Combine's baseSpaceInterp; mlrImageXform, mlrVol) warns when it is prepared. **A time series is decided once, for all its frames** (2026-12-02; a main-session call, open to the user's veto): when any frame holds a NaN or an Inf, every interpolation of it is 'linear', the warning naming what its frames hold. A series read frame by frame (`render.interpn.LazyLast`) checks each frame once -- the frames a spline reads as it reads them, the others in one more pass -- and remembers the answers (sliceTimeCorrect keeps one per scan: one extra read of each frame per scan); the frame-by-frame warps of a whole series -- motion compensation (within scan, between scans, motionComp's targets and base scan), sliceTimeCorrect, Apply MotionComp Transforms -- decide before their loop and warn once per scan (`analysis.registration.warp_series_method`, `render.interpn.series_fallback`): a scan is never part spline, part linear. Until 2026-12-02 only the frames within ~30 of the query times were looked at: an Inf voxel in frame 60 of 120 made output frames 29-91 'linear' and left the others spline -- for an Inf neither MATLAB's result nor the port's rule --, and motion compensation without slice-time correction decided frame by frame (a NaN in one frame made that frame alone 'linear'). Average and Concatenate (warpAffine3 of each frame, analysis/average.py and concat.py) decide each scan once too (`warp_series_method` before their frame loops, 2026-12-02). A grid a spline cannot take (a dimension of one sample) still errors, with NaN or Inf as without. Finite data: the spline, bit for bit as before. `matlab=True` (interp3, interp2, interpn, Gridded, interp3_prepare, warp_affine3, warp_affine_interp3) or `render.interpn.MATLAB_SPLINE_NAN = True` reproduce MATLAB's rule as before: the slices dropped, MATLAB's "Warning: Columns of data containing NaN values have been ignored during interpolation." printed and its "Insufficient finite values to interpolate." with fewer than two slices left (both texts as part F recorded them, MATLAB:interp3:NaNstrip -- until 2026-12-02 the port printed spline.m's "All data points with NaN in their value will be ignored." and raised spline.m's "There should be at least two data points."), NaN everywhere inside for an Inf in the slices kept -- inside the kept slices' range, the extrapval beyond it (fixed 2026-12-02: with a NaN in the last slice and an Inf in another, z 4.5 and 4.75 were NaN where F2c's rule gives the extrapval) -- for an array and, since 2026-12-02, for a time series read frame by frame (every frame checked once, as above; before, a series was not checked for Inf under MATLAB's rule and its spline was evaluated through the Inf: warpAffineInterp3 of 120 frames with one Inf voxel in frame 60 gave 44 of 60 voxels finite, 13 NaN, 3 Inf, where MATLAB's rule makes every voxel inside NaN -- so the default's "matlab=True reproduces it" was false for a series); the commands' own `matlab=True` (Combine, Concatenate, mlrVol, mlrImageXform) do not switch either NaN rule. **Complex data with an Inf in one part**: numpy multiplies a complex sample by a real weight as by w + 0j, so `Inf * 0` made the other part NaN (7 + Inf j came out NaN + Inf j, at its own node too); MATLAB keeps the parts apart where it multiplies by a real number, and its `j*Inf` is 0 + Inf i (MATLAB does not multiply the zero real part of a pure imaginary number -- its mtimes documentation; `1 + 1i*Inf` is 1 + Inf i), which is what warpAffine3's `resultReal + j*resultImag` relies on; its griddedInterpolant's complex 'linear' is presumed the same (not measured). Since 2026-12-02 'linear' -- interp3's, interp2's, `interpn_linear`, warpAffine3's join of its two parts, so a spline's fallback too -- keeps the other part; finite and NaN values bit for bit as before, signed zeros included (a NaN part still makes the other part NaN, which isnan, abs and angle treat alike); 'cubic' and MATLAB's-rule 'spline' of complex data with an Inf keep numpy's products (their preparation multiplies complex data by real coefficients through BLAS: computing the parts apart would change finite complex results at the rounding level). 'cubic' skips a weight that is exactly 0 by default -- the rule of MATLAB's own 'linear' and of the port's warpAffine3 'linear' --, so a grid position beside a NaN keeps its value; `matlab=True` (the same functions) or `render.interpn.MATLAB_CUBIC_NAN = True` gives MATLAB's NaN. Confirmed by part F (the user's run of 2026-12-01 21:06; every probe agrees): interp2's spline drops the rows (griddedInterpolant sees the columns first), the time series' frames, the fallback 'linear' of a two-sample 'cubic' skips a NaN of weight 0; after the slices with a NaN are dropped the valid range is the kept sites' -- a query beyond the last kept site gets the extrap value (F2c); one +Inf in the data makes every value of MATLAB's spline NaN (F2e: its NaN slopes reach every coefficient; the rest of the Inf rule inferred, above, and confirmed by F2f), reproduced with `matlab=True` (arrays and, since 2026-12-02, series read frame by frame); by default such data are 'linear' since the user's decision of 2026-12-02 (above) -- on F2e the default equals MATLAB's own recorded 'linear' of the same data (tests/test_interp_reference.py; before the decision an array's default was MATLAB's NaN as well, a series read frame by frame evaluated the spline through the Inf) | render/interpn.py, render/imgproc.py, analysis/registration.py, analysis/applymotioncomp.py |
| NaN or Inf query points (measured: every method in interp2, interp3, 3-D and 4-D interpn) | MATLAB: a NaN coordinate gives NaN, also with an extrapval; +-Inf is outside: the extrapval, without one NaN -- but a spline extrapolates, and at +-Inf its nested Horner evaluation gives +-Inf when only the outermost dimension's coordinate is infinite (interp3's x, interpn's first), NaN otherwise. The port the same, for every method (2026-12-01; before, NaN coordinates got the extrapval -- 'nearest' and 'linear' changed only there: finite queries give the same bits as before). Confirmed by part F (2026-12-01 21:06): a NaN coordinate with another one outside gives the extrapval (interp3 applying it to the points outside by comparison); interp3's / interp2's 'nearest' and 'linear' NaN rule; the Horner order for several infinite coordinates; and an infinite coordinate along a dimension of fewer than four samples gives NaN, also the outermost one (its cubic coefficient is an exact 0: 0 * Inf; F4). A NaN warped coordinate in warpAffine3 'linear' (a NaN transform; myCinterp3 would cast the NaN to an index) is NaN | render/interpn.py, render/imgproc.py, analysis/registration.py |
| Concatenate: the tSense notch filter from the GUI | not ported (the dialog does not offer it; `notchFilterForTSense` can be given as an explicit param). Its projectOutMeanVector option is ported (2026-11-29): section "Concatenate: projectOutMeanVector" | analysis/concat.py |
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
The caches are registered in one place (`core/memo.py`) with their own size limits -- the
least recently used entry goes first (since 2026-11-28; before, the oldest) -- and
`close_session` / `delete_view` empty them all, so they no longer keep a closed session's arrays
alive.
Each memo is covered by a test that edits the underlying data and checks the result follows.

MATLAB's display caches themselves are therefore not ported: viewGet's `roiCacheID`,
`baseCacheID` and `overlayCacheID` -- the string keys mrCache looks up, built from the base, ROI
and overlay state, whose only callers are viewGet's and viewSet's own `roiCache` / `baseCache` /
`overlayCache` -- are the only names of viewGet.m and viewSet.m without a port (checked
2026-12-01 against every `case` label: viewSet's 149 names all ported, viewGet's 291 of 294), and
the port's `roiCache` / `baseCache` / `overlayCache` (core/caches.py) keep values under a key the
caller gives instead of computing it from the view, so `viewGet(v,'roiCache')` returns nothing;
they exist so that ported code calling `viewSet(v,'baseCache','init')` keeps working. Not needed
by the port (the user's decision of 2026-12-01: not to be ported).

| cached | why | invalidated by |
|---|---|---|
| `_depth_coords` (viewGet baseCoordMap): `inner + d*(outer-inner)` per cortical depth | MATLAB recomputes it on every viewGet because the result goes into a *copy* of the coordMap; ~50 ms a call on a 140k-vertex surface, twice per redraw | new inner/outer coords arrays |
| `_surface_vtcs` (viewGet baseSurface) | same, plus it gives the vertex array a stable identity so the GUI can tell the geometry has not moved | new inner/outer vertex arrays, cortical depth |
| `_complex_field` (corAnalInterp): `amp*exp(i*phase)` | formed over every voxel of the scan before sampling, so it cost 60-115 ms per redraw regardless of how much was on screen | `viewSet overlayDataReplace` (builds a new data cell) |
| `_rotate_plan` (mrImRotate): sample grid + nearest-neighbour gather indices | a rotated flat rotates x, y and z at 11 depths -- 33 calls with an identical grid (8.8x) | shape, angle, bbox are the key |
| `get_roi_base_coords` | does not depend on the displayed slice, but `xformROIcoords` supersamples every ROI voxel when the ROI and base grids differ (~200 ms per slice change) | ROI edits replace the coords array; transform and voxel sizes are in the key |
| `compute_base` (the four bases one redraw uses -- the current base or the multi-axis display's three slices, and the multiDisplay surfaces; least recently used first out; the last base only until 2026-11-28) | overlay edits (clip drags, colormaps) do not change the base, but it was recomputed every time (~175 ms for a rotated flat) | the slice getBaseSlice uses (capped at the base's size: 1 for a surface or flat), orientation, rotation, base data, cortical-depth coords, clip, gamma, NaN colour |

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
single precision MATLAB stores them in (3e-8). See tests/test_eventrelated.py. (With MATLAB's
model: since 2026-12-06 the port's default design is also detrended like the data, and its
estimates differ from MATLAB's by a few percent -- `event_related(..., matlab=True)` gives
MATLAB's; section "The model detrended like the data".)

| difference | why | where |
|---|---|---|
| getStimvol is called once per scan, not once per block of slices | the stim volumes do not depend on which slices are loaded, and MATLAB recomputes an identical answer for every block | analysis/eventrelated.py |
| getr2 works on a chunk of voxels at a time instead of MATLAB's loop over (column, slice) | the voxels are independent, so only the BLAS summation order changes; the chunk is sized from a byte budget rather than the image shape | analysis/eventrelated.py |
| the row-by-row path of eventRelated (when `maxBlocksize` is too small for a single slice) is not ported | it only existed for 2 GB machines; the port raises and asks for a larger maxBlocksize | analysis/eventrelated.py |
| `eventRelatedPreProcess`, `eventRelatedMultiple` (`inplaceConcat`) and `getStimvolFromTraces` (old mgl stimfiles with a stimtrace) raise instead of running | superseded by the standard concatenation and by named task variables; `inplaceConcat` is hard-set to false by eventRelatedGUI itself | analysis/eventrelated.py |
| 'eventtimes' and 'afni' stimfiles, TR supersampling and stimulus durations raise | (superseded 2026-12-06) every stimfile type, GLM_v2's supersampling and the durations are ported now: section "Stimfiles of every kind in getStimvol" at the end of this file | analysis/stimvol.py |
| MATLAB's `keyboard` stops in getStimvolFromVarname (segment/phase/task out of range, no trials) | the port raises or returns empty, as elsewhere | analysis/stimvol.py |
| `num2str` for a stimulus value is reimplemented (integers exact, otherwise 5 significant digits) | condition names like `location=-9 and orientation=45` have to match MATLAB's strings character for character, because getStimvol matches conditions across runs by name | analysis/stimvol.py |
| viewGet 'stimfile'/'stimfilename' were "not ported" stubs and now work | needed by getStimvol; they reuse the already-ported `auxParam` recursion, which walks a concatenation back to its original scans | core/viewget_session.py |
| `load_scan(v, scan, group)` takes a group's name as well as its number ('Raw'; since 2026-12-08 -- it crashed on a name before), and `d.groupNum` is then the group's **number**, where MATLAB's loadScan keeps what it was given (loadScan.m:48 `d.groupNum = groupNum`: the name); a name the session lacks raises '(loadScan) No group <name>' | scripts and the mrDispOverlay guide name their groups -- the numbers differ between sessions (Concatenation is group 2 or 3) --, and the port's callers read `d.groupNum` as a number | analysis/eventrelated.py `load_scan` |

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
floating-point accumulation order and nothing else. (With MATLAB's makeglm: since 2026-12-06 the
port's default design is also detrended like the data -- `event_related_glm(..., matlab=True)`
gives MATLAB's; section "The model detrended like the data".)

| difference | why | where |
|---|---|---|
| the voxel time series is always drawn; MATLAB hides it behind a "Plot the time series" button when nFrames > 500 | an interrogator returns a FigureSpec rather than a live figure, and one voxel of a 1680-frame concatenation loads in 0.26 s | plot/interrogators.py |
| no "Compute error bars" or "Save data to workspace" buttons, and no `gEventRelatedPlot` global | they are MATLAB figure callbacks; the error bars' computation (getr2timecourse on the ROI mean with the analysis' d.scm) is ported since 2026-12-06 as API -- `event_related_error_bars`, `event_related_plot(..., error_bars=True)` (section "The model detrended like the data") -- the button is not | plot/interrogators.py |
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
| GLM_v2/newGlmAnalysis/glmPlot.m:207-210, `sqrt(mean(f.betaSte.^2,3))` | the "ROI estimate standard error (assuming no spatial correlation)" option leaves out the 1/n: the SE of a mean of n independent estimates is sqrt(mean(se^2)/n) | too large by sqrt(nVoxels), 10x at 100 voxels | ROI error-bar menu, option 3 (option 1 is the default) -- **ported and fixed 2026-11-28** (`fix_roi_ste=False` reproduces MATLAB -- its option-3 bars equal MATLAB's in section F's ROI columns, 2026-11-29; "GLM_v2: glmPlot"). Derived and simulated there: with voxel noise correlated rho, the fixed option 3 is exact only at rho = 0 (at 50 voxels and rho 0.2 it is 0.31 of the true SE, 45% coverage), the default option 1 is the upper bound (exact at rho = 1; 2.2x at rho 0.2); the right one under spatial correlation is the GLM of the ROI's mean time series (MATLAB's commented-out option 4, not ported: open question) |
| glmPlot.m:241,247 with getGlmStatistics.m:890,893 | the bootstrap confidence interval is stored as its full width and drawn as +- that width | interval drawn twice as wide | only with the "(EXPERIMENTAL)" bootstrapIntervals option -- **ported and fixed 2026-11-28** for MATLAB-made analyses that hold intervals (+- half the width, centred on the estimate: only the width of the percentile interval is stored, so a skewed bootstrap distribution's interval, off-centre around the estimate, cannot be drawn where it lies; `fix_bootstrap_ci=False` reproduces MATLAB); the port computes none (bootstrapIntervals not ported) |
| GLM_v2/combineTransformOverlayFunctions/coherenceToP.m:19 | applies the one-regressor correlation t-test to a coherence fitted with two regressors (cos and sin); without detrending the null is F(2, n-3) on C^2, and corAnal's default 'Highpass' detrending removes of the order of nCycles more denominator degrees of freedom | p about 10x too small near usual thresholds (160 frames, 10 cycles, Highpass, C = 0.25: 7.2e-4 instead of 8.6e-3); 28% of white-noise voxels below 0.05 | Combine/Transform Overlays -- **ported and fixed 2026-11-25**: p = (1-C^2)^((n-3)/2) with n corAnal's effective number of frames (150.6 for 160 frames, 10 cycles, Highpass; the dialog proposes it; `matlab=True` reproduces MATLAB; "Combine/Transform Overlays" below) |
| combineTransformOverlayFunctions/rmHotellingT2.m:67 vs 70, 77-79 | mean vector from nanmean per variable, but N and the covariance from complete samples only | only when the variables' NaN masks differ | rarely -- **ported and fixed 2026-11-25** (with the chi-square approximation MATLAB uses from 50 pairs on, also fixed; `matlab=True` reproduces both; a negative T2 from collinear pairs gives P = 1 in both, as MATLAB's cdfs) |
| Plot/mlrSpikeDetector.m:121-126,147,156 | with useMedian, the interquartile range is used as if it were the SD | reported z is 0.74x a Gaussian z; the threshold is 1.35x stricter than stated | non-default useMedian box |
| getGlmStatistics.m:962 | in 'Or' mode the "T" overlay is sqrt(F) with more than one numerator degree of freedom, so it is not t-distributed (its p-values are right) | mislabelled statistic | 'Or' contrasts -- **ported and fixed 2026-11-28**: the T with the F-test's two-sided p (`or_t_statistic='sqrtF'` reproduces MATLAB; "GLM_v2 analysis: design, HRFs and statistics") |
| getGlmStatistics.m:172, 673 | rdf = n-p-1, s2 = RSS/rdf, (X'X)^-1: ignores the ~9 df per run removed by concatTSeries' detrend, high-pass and percent signal, and the design high-pass's effect on the covariance | 7T, 200,000 null voxels: T 5.2-5.4%, deconvolution F 6.8-8.8% at .05 | every concatenation -- **ported and fixed 2026-11-28** (decided with the user): RSS/trace(RV), the OLS sandwich, Satterthwaite rdf (4.9-5.1%; `rdf_mode='matlab'` reproduces MATLAB) |
| transformStatistic.m:120-134 ('Multiple-stage Step-up') | the "FDR-adjusted" map is the rejections at trueNullsEstimationThreshold (raw p where rejected, 1 elsewhere), not adjusted p | a value read off it is not a q-value; thresholding it at another q is wrong | non-default fdrMethod -- **ported and fixed 2026-11-28** (decided with the user): the adjusted p of MATLAB's own procedure (`multistage_step_up='matlab'` reproduces MATLAB) |
| GLM_v2/interrogatorFunctions/roiBaseOverlayPlot.m:140, `[rho,p]=corrcoef([xData yData])` | the correlation's p counts every base voxel as an independent observation, but the overlays are scan-resolution maps interpolated into the base (~27 base voxels per 3 mm scan voxel on a 1 mm base) and both images are spatially smooth | in null simulations 66-89% of the p-values of two independent overlays, and 52-87% of an overlay against an independent smooth anatomy, below .05 | every scatter panel (found 2026-11-28) -- **ported and fixed 2026-11-28**: the modified t-test (Clifford, Richardson & Hemon 1989; Dutilleul 1993), n_eff from both images' spatial autocorrelation: 3.0-5.2% below .05 (`matlab=True` reproduces MATLAB; "GLM_v2 interrogators") |
| roiBaseOverlayPlot.m:117, `boxplot(...,'notch','on')` | the notches (median +- 1.57 IQR/sqrt(n)) count every base voxel | they covered the median 7-28% of the time in null simulations (91% for independent samples) | box plots against a two-valued base, drawn before MATLAB stops at :129 (found 2026-11-28) -- **ported and fixed 2026-11-28**: the location-type effective n under the overlay's autocorrelation: 91-95% |
| roisConfidenceInterval.m:317-320 | totalNRand is split among the combinations (`nBootstrap = round(totalNRand/nCombinations)`) and each combination's percentile interval is taken from its own resamples, then averaged | with 20 or more events per type one resample per combination: every interval of width 0; with 4 resamples the range of 4 values (a ~60% interval) | 'Single-trial Estimates' with 'Deconvolution', which runs when the components' times are whole seconds (found 2026-11-28) -- **ported and fixed 2026-11-28**: the resamples of all combinations pooled as deviations from their combination's mean, the same budget |
| roisConfidenceInterval.m:329, `this_ehdr = ehdr(1:runNumbers(iRun),:,:,:)` | every "combination" of k events is the first k events: the combinations drawn are never used | each k's interval is the bootstrap of one fixed subset, its "actual value" the mean of the first k events | as above -- **ported and fixed 2026-11-28**: each combination's own events |

Not reachable in MATLAB (they error first or are switched off), so nothing to port as-is:
roisConfidenceInterval.m:103,354; makeCorrelationMap.m:16 (a syntax error, which also makes
erCorrelationPlot unreachable); glmAnalysis's permutation tests (`computeRandP` is undefined);
eventRelatedMultiple (eventRelatedGUI.m:63 forces inplaceConcat off); roiBaseOverlayPlot.m:129
(`meanAndRange` is undefined) -- its scatter p (:140) and notches (:117) are reached: rows above; projectOutMeanVectorPlot.m:114 (its `||` fails whenever a second analysis is loaded, so the event-related row is never reached: ported and fixed 2026-11-29, section "Concatenate: projectOutMeanVector").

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

Added 2026-11-25: `mlab.hist` (MATLAB's hist, used by core/validate.py `matlab_hist` for the
base-anatomy display clip and by Display EPI Images' clipping), `mlab.nanmean`, `mlab.prctile`
and `mlab.iqr`. The old `matlab_hist` counted a value lying exactly on an interior bin edge in
the bin above; MATLAB's hist.m shifts its edges by eps ("( ]" intervals) and counts it in the bin
below (`hist(0:10,10)` is `[2 1 1 1 1 1 1 1 1 1]`). A port bug, now MATLAB's rule: it can move the
default clip of an integer-valued anatomy by one histogram bin; the stored clips the validation
data hold are reproduced by both rules.

Added 2026-11-30: MATLAB's default colour order in one place. **Default colours follow R2025a and
later -- the user's MATLAB (R2025b)**: `mlab.COLOR_ORDER` is the light theme's 'gem' palette,
[0.066 0.443 0.745; 0.866 0.329 0; 0.929 0.694 0.125; 0.521 0.086 0.819; 0.231 0.666 0.196;
0.184 0.745 0.937; 0.819 0.015 0.545] (MathWorks' "Graphics and App Themes", orderedcolors), the
colours of what MATLAB draws without a colour of its own (`mlab.series_color(k)`: the k-th series
of an axes); his references hold its first two exactly (editStimfile's car trigger channel, the
two lines of getMaxRoiHrf's figure), where R2014b-R2024b drew [0 0.447 0.741] and
[0.85 0.325 0.098] (kept as `mlab.COLOR_ORDER_R2014B`, which nothing draws with). Four modules had
copied that old order and drew it: hrfDoubleGamma's Display HRF figure (analysis/glmv2/hrf.py),
Edit Stimfile's trigger channel (plot/editstimfile_car.py), roiBaseOverlayPlot's scatter
(plot/roibaseoverlay.py), roiHistogram's bars and getMaxRoiHrf's lines
(plot/glmv2_interrogators.py); they take mlab's colours now, and tests/test_mlab.py fails if a
module spells out a colour of either order again. Orders a function sets itself stay as they
are: glmPlot's and plotConfidenceIntervals' color2RGB orders, jgMatlab's getcolor. Not checked
against a recording: roiHistogram's bars (hist's bar(...,'hist') patch: the check script recorded
its FaceColor 'flat', not the colour; taken to follow bar's default, the colour order since
R2017b) and roiBaseOverlayPlot's scatter (its colour was not recorded). Not changed:
glmContrastPlot's bars, which MATLAB draws in the default order (`bar(econt')`, glmContrastPlot.m:250)
and the port in getcolor's black, red, blue ... (plot/interrogators.py `_plot_econtrast`; in R2014b
and later MATLAB's plotEcontrast presumably errors right after the bars, at its error bars'
`x(2,:)` of `get(get(h(i),'Children'),'XData')`, glmContrastPlot.m:262-264 -- a bar object has no
children -- not yet checked against MATLAB).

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
| -- | **one analysis at a time**: while one computes, every Analysis-menu item is disabled (the time-series commands and View/Modify Params & Recompute too), and so are the other registry items but the plots and Edit > Scan's information items ("Plots menu, registry menus and figures" below); everything else in the window works | gui/mainwindow.py |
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
| plotMeanFourierAmp.m takes `nframes` and `framePeriod` from the *first* scan of the list for every scan: the spectrum of a longer scan is cut at the first scan's half length and every frequency of a scan of another length is mislabelled (`meanfft/(nframes/2)` scales it wrongly too); a scan with fewer than half the first scan's frames errors (`meanfft(1:floor(nframes/2))`). Equal-length scans (the usual case, and every 'Current Scan' item) are unaffected | each scan's own frame count and period (`per_scan_frames=False` reproduces MATLAB, including its error for a scan with fewer than half the first scan's frames) | plot/plots.py `plot_mean_fourier_amp` |
| dispmotioncorrect.m's angle `2*acosd(0.5*sqrt(trace(R)+1))` is complex where rounding puts the argument above 1 (a trace a hair above 3: a near-identity transform with a scale above 1), and `plot(theta,'ko')` then draws the imaginary parts against the real parts -- a different plot for the whole scan | the real part is plotted against the image number (0 for those frames); `matlab_complex_angles=True` reproduces MATLAB. The 7T session's 168 transforms have traces below 3, so nothing changes there | plot/plots.py `dispmotioncorrect` |
| calcDist.m 'roi': the euclidean distances from the first point ignore the voxel size (`% JB (06/06/2017): NEED TO ADD SCALING FACTOR SOMEWHERE HERE`), unlike 'segments' and 'pairs' -- voxels, not mm, on a non-1 mm base | scaled to mm (`matlab_roi_euclidean=True` reproduces MATLAB). Not reachable from the menu (only 'segments' is) | plot/calcdist.py |
| calcDist.m's warning about a point far from the surface tests `if (distances>1)` -- the whole vector, so it is said only when *every* point is more than 1 voxel from its nearest vertex -- and prints assignToNearest's *squared* distance as the distance | each point more than 1 voxel from its vertex is reported, with its distance in voxels (`matlab_far_points=True` reproduces MATLAB's test and number) | plot/calcdist.py |
| calcDist.m with a getpts point outside the image: sub2ind errors; a point on the flat image outside the patch (base coordinates 0): measured from the surface vertex nearest the volume's corner, a meaningless distance | a warning naming the point; nothing is computed | plot/calcdist.py `points_to_base_coords` |
| crashes: calcDist(v,'roi') without coordinates (`coords` undefined after "ROI method not implemented"); calcDist 'pairs' with an odd number of coordinates (index beyond the list); tseriesROI of an ROI without coordinates; plotMeanFourierAmp for an ROI with no voxel in a scan (`meanfft(1:floor(nframes/2))` of an empty spectrum) or an ncycles beyond the spectrum; Plots > Mean Time Series / Mean Fourier Amp > '..., Current Scan' in a group without scans (viewGet 'currentScan' is then 0: tseriesROI indexes scan 0's empty `scanDims([1,2])`, plotMeanFourierAmp its frame count) | None (after MATLAB's message); the last point ignored, as the getpts branch already does; no voxels (no panel in plotMeanTSeries); an empty panel; no signal marker; nothing is plotted (the command returns None, as for a cancelled scan selection) | plot/calcdist.py, analysis/signalproc.py, plot/plots.py |

What users see differently:

| MATLAB | mrPyTools | where |
|---|---|---|
| Plots > Mean Fourier Amp > '... Select Scans': the callbacks (mrLoadRetGUI.m:2560, 2590) do not check the selection, so a cancelled selectInList falls through plotMeanFourierAmp's `ieNotDefined('scanList')` and plots *every* scan (the Mean Time Series callbacks check it) | a cancelled selection plots nothing, as for Mean Time Series | plot/plots.py `mean_fourier_amp_command` |
| Calculate Distance: getpts on the main axes, blocking; the segments drawn with `line(...,'linewidth',3)` until the redraw; the distances printed in the command window | a point-picking mode on the main image (click adds a point -- the line follows the pointer --, double-click or Enter finishes, Backspace removes the last point, Esc or any other command cancels); the line stays until the redraw (painted at once, as MATLAB's drawnow does: `mlr.ui.drawnow`); the wait cursor while the two surfaces load and Dijkstra runs (not while picking: `mlr.ui.wait_cursor`); the distances (MATLAB's lines) go to the log and to an information dialog, with any far-point warning; fewer than two points: a warning, and the surfaces are not loaded (MATLAB loads them, computes nothing and says nothing) | plot/calcdist.py, gui/mainwindow.py `pick_points` |
| Calculate Distance with the base's surface folder missing (the session moved to another computer): "Could not find surface file", nothing else | asks for the folder (as mrLoadRetGUI's Flat Viewer item does: "Find anatomy folder from which this flat was created") and remembers it as the base's baseCoordMapPath; cancelled: MATLAB's warning | plot/calcdist.py |
| Motion Correction Matrices on a scan without transforms: "No associated motion correction transforms" in the command window | the same text in the status bar (and the log) | plugins/builtin.py |
| the plots run in MATLAB's only thread (nothing else runs meanwhile) | the plots (Mean Time Series, Mean Fourier Amp, Motion Correction Matrices, Calculate Distance, Display EPI Images, Spike detection's figure of a stored spikeInfo) and Edit > Scan's information items may run while an analysis computes in the background, as the interrogators could; the other registry items wait for it, and Spike detection refuses to compute meanwhile (a warning: one job at a time). A finished analysis is installed only once no command runs and no points are being picked (as it waits for a modal dialog) | plugins/registry.py `concurrent`, gui/jobs.py |
| File > Import / File > Export: enabled submenus (Export > Anatomy and Time Series only say "not yet implemented") | a submenu none of whose items is enabled is disabled itself -- File > Import and Export until they are ported; all of MATLAB's items are there (Export > Anatomy and Time Series are disabled placeholders); Edit > Scan has MATLAB's Edit Stimfile placeholder and GLM_v2's separators. Calculate Distance's submenu is disabled except on a flat, as mlrGuiSet 'baseType' disables it | gui/mainwindow.py, plugins/builtin.py |
| -- | Window > New Graph Window opens an empty graph window that becomes the current one (the next plot goes into it, with 'Replace'); a plot window that a later plot replaces keeps its place on the screen | core/ui.py `show_figure` |
| plotMeanFourierAmp ends with `zoom on`: clicks and drags in its figure zoom the panels (other plot figures do not zoom) | no graph window pans or zooms with the mouse or the wheel, or has a context menu (pyqtgraph's defaults, turned off as in MATLAB's other figures) | gui/graphwindow.py |

Kept on purpose:

| quirk | where |
|---|---|
| Plots > Mean Time Series > 'Current ROI, ...' with no ROI selected plots *every* ROI (plotMeanTSeries' `ieNotDefined('roiList')` default); Mean Fourier Amp > 'Current ROI, ...' shows an empty window (its default is the current ROI) | plot/plots.py |
| mrLoadRetGUI.m:2755 `if ~exist('dijkstra') == 3` (meant to warn when the mrGray MEX is missing) is always false -- `~exist(...)` is 0 or 1 -- so MATLAB never warns; dijkstra is part of the port, so there is nothing to warn about | plot/calcdist.py |
| tseriesROI keeps voxels with NaNs (meanTSeries' nanmean and the Fourier mean skip them frame by frame), unlike loadROITSeries, which drops them; each slice is converted by percentTSeries on its own, the voxels in tseriesROI's order; an ROI in the scan's slices but outside its field of view gives an nFrames x 0 block (meanTSeries: all NaN; a titled, empty panel) | analysis/signalproc.py |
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
| mlrSpikeDetector's spikePlotImage reads the image of frame f as `loadTSeries(v,scan,slice,f)` -- frame f of the file -- while calcSpikeInfo numbered the frames after dropping the junk frames: with junk frames the image, its FFT and the green components shown for a spike come from different frames (junkFrames earlier) | the file's frame junkFrames + f, the frame analysed (`SpikeFigure(..., matlab_frame=True)` / `mlr_spike_detector(..., matlab_frame=True)` reproduces MATLAB). It matters in the example session: its Raw and MotionComp groups junk 8 frames, so MATLAB shows each spike's image and FFT 8 frames early there; its Averages and Retinotopy groups (and the 7T session's Raw group) have no junk frames and are unaffected | plot/spikes.py `SpikeFigure.file_frame` |
| mlrSpikeDetector's setCriterion on a scan without spikes takes the branch meant for an old spikeInfo (`if spikeInfo.n && isfield(...,'zValue')`, mlrSpikeDetector.m:488-506): a spurious warning "There is no zValue information in spikeInfo, please recompute spike detection for this scan"; `for cSpike = 1:0` leaves `cSpike = []`, so sprintf skips it and `%i` prints the criterion -- the title reads "4 spikes found at z>" for none at criterion 4 --, and OK stores `currentSpikeNumber = []` | no warning; "0 spikes found at z>4.0)" (the title's parenthesis kept); currentSpikeNumber 0 stored. No switch: a count shown and stored | plot/spikes.py `SpikeFigure.set_criterion` |
| imageg transposes an image with more rows than columns, but the green boxes of the spike's FFT components stay at their untransposed positions ("why should x and y be inverted (and does that matter ?)"): on such a scan they mark the wrong components | the boxes are transposed with the image (`matlab_boxes=True` reproduces MATLAB). Square or wider images (the example sessions') are unaffected | plot/spikes.py `SpikeFigure._image_panels` |
| crashes: mlrDisplayEPI's 'display all scans' with a scan of a smaller image after a larger one (`epiImage(...,scnaNum) = thisEpi`: an undefined variable); the spike figure of a scan whose slice means are flat (`set(...,'yLim',[a a])`); switching the controller to a scan with more slices than the first (the colour order is the first scan's) | the smaller image padded with NaN as the code intends; a +-1 range; colours for the new scan's slices | plot/epi.py `_all_scans`, plot/spikes.py |

What users see differently:

| MATLAB | mrPyTools | where |
|---|---|---|
| Spike detection computes in MATLAB's only thread, loading each scan whole as double (a 7T scan of 120x120x52x168 is 1 GB) | it computes in the background with a Cancel button (prepare/compute/install, core/jobs.py), one slice at a time; the same arithmetic per slice, the spikes put in MATLAB's order (frame by frame). MATLAB's saveSession after storing the spikeInfo is kept (its second-writer guard may stop it: the spikeInfo then stays in memory). While another analysis computes, the menu item still shows a stored spikeInfo, and refuses to compute (a warning, before the parameter dialog: one job at a time) | analysis/spikes.py, plot/spikes.py `spike_detection_command` |
| the parameter dialog's scan selection: mrParamsDialogSelectScans' rows (a scan number with an include checkbox, file name and description per scan, Select all scans) | one `include` row of scan numbers and ranges (`1:3`, `1:2:7`, read as str2num would), every scan listed in its help (as Motion Compensation's include row); only the current scan at first, as MATLAB's includeList; what names no scan (inf, nan, a word, 0, 2.5, a scan beyond the group) is ignored with a warning | analysis/spikes.py `spike_detector_params`, `parse_scan_list` |
| the controller dialog has only OK (and Recompute); closing the figure leaves it, and its next callback errors on the missing figure | its Cancel (or close box) closes the figure without storing the spikeInfo; closing the figure closes the dialog. Rebuilding the dialog (a new criterion or scan changes the popup's labels) opens it where the old one was, as MATLAB rebuilds it in place | plot/spikes.py, gui/dialogs.py `params_dialog(replace=...)` |
| after switching scans in the controller, the figure keeps the first scan's name | the name follows the scan shown | plot/spikes.py `figure_name` |
| spikePlotImage switches the view to the spikeInfo's group (`viewSet(v,'curGroup',...)`) at every redraw, and calcSpikeInfo does when computing | the image is read from that group's file directly; the view is put on the group once, when the results are installed | plot/spikes.py, analysis/spikes.py |
| the time-series cursor follows the mouse through the time-series axes' coordinates, so over the spike matrix (x limits half a frame apart) it lags half a frame; the slice labels ('Slices: 1 2 ...') are placed one by one by their text extents | the cursor goes to the frame under the mouse -- moved in place, as MATLAB moves its line, the magenta box too (figure.py `with_cursors`) --; the labels are one multi-coloured text at the top left (x = 10, as MATLAB's first) | plot/spikes.py |
| mlrDisplayEPI draws a view's images into a new graph window (selectGraphWin 'make new'), which then becomes the window the interrogators' plots replace, and data or files into mlrSmartfig('mlrDisplayEPI') | always the named window 'mlrDisplayEPI' (not a graph window): plots never draw into it and its OK closes only it. One display at a time, as MATLAB's global gMLRDisplayEPI (a second call takes over the first's dialog and leaves its window behind): opening another closes the first, window and dialog | plot/epi.py |
| an edit in the dialog draws twice: mlrDisplayEPICallback with the boxes as edited -- with two display-all boxes ticked, the whole series read as double -- then mlrDisplayEPIdeselectAll's drawing after unticking | one drawing, after unticking; only the slices and frames shown are read (MATLAB reads every slice of the frames shown, so 'all frames' reads the whole series) | plot/epi.py `dialog_callback`, `_ViewSource` |
| mrCache('init',1000): up to 1000 composed images, however large | at most 1000, and at most 256 MB together (`CACHE_BYTES`; the least recently used go first) | plot/epi.py `ImageCache` |
| the dialog's close box does nothing (modeless); the image window closed by the user is re-created by the next drawing, a running movie included | Cancel and the close box close the display like OK; closing the image window stops a movie, and the next edit in the dialog, or an Animate button, opens the window again | plot/epi.py |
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
that may be found on one side only (tests/test_spikes_reference.py allows exactly those -- 1e-8
of the criterion, ten times the comparison's 1e-5 when MATLAB read the files in single
precision, which the test then does too); pyqtgraph draws the colorbar and its ticks its own
way.

The histogram of mlrDisplayEPI's clip and of a base anatomy's default clip (isbase.m defaultClip)
is one helper, `mlab.hist`: MATLAB's hist.m, whose edges are shifted by eps ("( ] instead of
[ )"), so that a value on an interior bin edge counts in the bin below -- as MathWorks documents
hist. The base clip's copy (core/validate.py) counted it in the bin above; on the example
session's anatomy the two give the same clip.

## Combine/Transform Overlays (2026-11-25)

Step 3b of session 8: Overlays > Combine/Transform Overlays, GLM_v2's combineTransformOverlays
(edit/combine.py), with the 14 functions of combineTransformOverlayFunctions (combine/
functions.py), the MATLAB expressions its dialog takes (combine/mexpr.py, combine/builtins.py)
and the Statistics Toolbox functions they need, without scipy (specfun.py). Compared with MATLAB
by tests/test_combine_reference.py (validation/combine_check.m: the functions on synthetic
overlays, ~105 MATLAB expressions, the distributions on grids, and combineTransformOverlays
itself in 18 settings on the example session's corAnal, in memory only). Review fixes of the same
day: the effective n for coherenceToP after corAnal's detrending, the record of the arithmetic in
each overlay, PtoZ's p = 0, Hommel in O(n log n), and the evaluator (1./x, a.^b', reductions of
[], Scalar mode with vector arguments).

**MATLAB code in the dialog, without MATLAB.** combineTransformOverlays `str2func`s the combine
function (a name such as `max`, or `@(x,y)x-y`) and parseArguments `eval`s each additional
argument -- the test of maskAwithB, maskBwithA, hardThreshold, maskWithLast and clusterComMax is
itself an anonymous function (`@(x)x<=.05`). The port parses that subset of MATLAB and evaluates
it with numpy, with MATLAB's semantics; it does not offer a Python-expression field. Why: the
params stored in `overlay.params` stay MATLAB's -- MATLAB reruns overlays made here and the port
reruns MATLAB's --, the expressions people type (and the mrTools wiki's) work unchanged, and
MATLAB's rules (NaN, logicals as numbers, implicit expansion along the *first* dimension, 1-based
dimensions, 'omitnan') live in one place. Python code comes in as named functions instead -- the
counterpart of MATLAB's .m files: `combine.register_combine_function` from a plugin, or
`name.py` defining `name` in an 'overlayCombineTransformPaths' folder.

| | supported | not supported (refused, saying so) |
|---|---|---|
| syntax | numbers, 'text', [a b; c d], [], a:b, a:d:b, + - .* ./ .\\ .^ (also after a number: `1./x`, `2.^x`), comparisons, & \| ~ && \|\|, * / \\ ^ ' with a scalar operand (or a vector/matrix transpose), transposes and powers left to right (`a.^b'` is `(a.^b)'`, `2^-1^-2` is 4), parentheses, function calls, @(x,y) expr, @name, true false pi NaN Inf eps | indexing (`x(2)`, `end`, `:`), cell arrays, structures (`s.data`), assignments and statements, complex numbers (`1i`), matrix products/divisions/powers of arrays, chains of three or more powers with a signed exponent (`2^-1^-2^3`) and a transpose after a signed exponent (`2^-x'`): MATLAB evaluates `^-`, `^+`, `^~` "from second from the right to left" (its operator-precedence page; `2^-1^-2^3` is 0.125 there, 64 left to right), an order the port does not reproduce |
| functions | the 14 combine functions; MATLAB's plus minus times rdivide ldivide power eq ne lt le gt ge and or not xor uminus logical double, abs sign sqrt exp expm1 log log2 log10 log1p sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh atan2 hypot floor ceil fix round mod rem nthroot real imag conj angle isnan isinf isfinite gamma gammaln, max min sum prod mean median std var any all nansum nanmean nanmedian nanstd nanvar nanmax nanmin, size numel length ndims isempty squeeze zeros ones, normcdf normpdf norminv tcdf fcdf chi2cdf betainc gammainc erf erfc (builtins.py) | any other function, MATLAB .m files (listed from the preference's folders as MATLAB lists them; choosing one explains), complex results (`sqrt(-1)`, `log(-1)`, a negative number to a fractional power), `round(x,n)`, std/var weight vectors, the 'Structure' type with anything but a Python function |

Fixed on purpose (switches reproduce MATLAB: `matlab=True` on each function or on
`combine_transform_overlays`). The overlays these five functions make -- also when called inside
an anonymous function -- record which arithmetic made them, `params.mrpytoolsStatistics =
'corrected'` (or `'matlab'` with the switch): otherwise they would carry MATLAB's name and params
with different values. MATLAB ignores the field, and the field keeps viewSet newOverlay from
merging a corrected overlay with a MATLAB-computed one of the same name (their params differ). It
is a record, not a parameter: a rerun of these params does not read it (the port drops it from
params given back to it), and MATLAB, which copies params into the overlays it makes, would carry
it along -- remove it before rerunning such params in MATLAB.

| MATLAB behaviour | mrPyTools | where |
|---|---|---|
| coherenceToP: `1-cdf('t', C*sqrt(n-2)/sqrt(1-C^2), n-2)`, the one-regressor correlation test, on corAnal's coherence -- for white noise without detrending a fit of two regressors (cos, sin) after mean removal, whose C^2 is Beta(1, (n-3)/2), i.e. F(2, n-3) (the statistics audit's row); n is "the number of time samples". On the coherence of 10 million simulated white-noise voxels (corAnal's computeCoranal, 160 frames, 10 cycles, its default 'Highpass' detrending) 28% / 7.9% / 1.14% / 0.153% of the p values fall below 0.05 / 0.01 / 0.001 / 1e-4 | p = (1-C^2)^((n-3)/2) without tail loss -- exact for no detrending and an odd number of frames -- with n the *effective* number of frames, `combine.functions.coranal_effective_n(nFrames, nCycles, detrend)`: detrending removes degrees of freedom from the denominator (Highpass, removeBaseline with period nFrames/nCycles, of the order of nCycles of them: 10.4 for 160 frames and 10 cycles, 19.3 for 16 cycles) and with an even number of frames the Nyquist term weighs double. The effective n is 1 + 2 ‖G‖²/‖g‖², G the one-sided DFT of corAnal's (linear) preprocessing and g its row at the stimulus frequency: the n at which Beta(1, (n-3)/2) has the mean of C² under white noise (the ratio of the expectations, within 0.1 of 1 + 2/mean(C²) simulated). 160 frames, 10 cycles: None 161.0 (n+1 for even, n for odd frame counts), Linear 160.5, Quadratic 159.5, Highpass 150.6 (Highpass: 141.7 for 160/16, 113.1 for 120/8, 228.5 for 240/12). Same simulation: with n = 150.6, 5.01% / 1.00% / 0.0995% / 0.0102% (and 0.00105% below 1e-5); with n = 160, 6.00% / 1.32% / 0.151% / 0.0176% (too small); n matched to each simulated quantile: 150.1-150.7; the other settings above equally exact (4 million voxels each). At C = 0.25: 8.6e-3 (n = 150.6) where MATLAB gives 7.2e-4 (6.3e-3 with n = 160). On a corAnal the dialog proposes the effective n (below). Temporal autocorrelation of real fMRI noise still makes p too small, as in MATLAB | combine/functions.py coherence_to_p, coranal_effective_n |
| PtoZ (transformStatistic's 'Z value'): p = 0 taken as 1e-16 (Z = 8.22, below the Z of every p in (0, 1e-16): 9.26 at 1e-20), then `norminv(1-p)`, which loses the tail: Inf for p < 5.6e-17 and off by MATLAB's rounding of 1-p, at most 2^-54/φ(Z) -- 2.4e-12 relative at p = 1e-6, 1.7e-10 at 1e-8, 1.1e-6 at 1e-12, 0.013 at p = 1e-16 (0.05 between 1e-16 and 1e-15) | `-norminv(p)` (5e-16 relative down to the smallest double), which the source's comment calls the better form, and p = 0 as the smallest double, 4.9e-324: Z = 38.47, the largest Z of any double, so Z stays monotone and finite (displayed, counted in clip ranges). Matters with p values computed without tail loss, such as the fixed coherenceToP's (C = 0.9, n = 150.6: p = 6.1e-54, the port's Z 15.4; MATLAB's coherenceToP rounds that p to 0, its PtoZ gives 8.21). p values from MATLAB-style 1-cdf are 0 already below 1.1e-16: their Z is 38.47 here, about 8.2 in MATLAB | p_to_z |
| rmHotellingT2: the mean vector from each variable's non-NaN values (nanmean) while N and the covariance use complete pairs (the audit's row); P from the chi-square approximation `1-chi2cdf(T2,2)` whenever 50 or more pairs are given -- decided on the number of inputs, not the voxel's N -- which is anticonservative (N = 50, T2 = 6: 0.050 instead of the exact 0.0625) | the mean of the complete pairs; P from the exact F(2, N-2) for every N, in closed form (1 + T2/(N-1))^(-(N-2)/2). Collinear pairs make the computed covariance singular to rounding, and T2 (of either sign) is then decided by rounding, in both programs; a negative T2 gives P = 1, as MATLAB's chi2cdf and fcdf (0 for a negative argument) -- the closed forms gave P > 1 or NaN, also with the switch | rm_hotelling_t2 |
| spatialSmooth: gaussianKernel builds the kernel with `meshgrid`, so a FWHM vector [x y z] smooths dimension 1 with y and dimension 2 with x (one number: no difference) | dimension 1 with x | spatial_smooth |
| clusterComMax: `sizes > minSize` although its help says 'minimum number of voxels in cluster': clusters of exactly minSize voxels are dropped | `sizes >= minSize` | cluster_com_max |

Crashes and errors fixed (no switch: MATLAB stops or installs nothing):

| MATLAB | mrPyTools |
|---|---|
| 'Structure': copyFields copies *all* of defaultOverlay's fields into the returned overlay, `data = []` included, so viewSet newOverlay refuses it ('No data in overlay') -- the type never worked | the returned data are kept (the other default fields still win, as copyFields makes them) |
| weightedMeanStd hard-codes the 4th dimension: on a single-slice scan (2-D overlays) every voxel's average is 1 and the result has the wrong size | the overlays' own last dimension |
| alphaClip on an overlay without alpha overlay: viewGet 'overlayNum' returns [] and `alphaOverlayNum(i) = []` deletes the element (or fails for an alphaOverlay of ''), so the last selected overlay without one makes it fail | no alpha overlay: not masked (the code's evident intent: `if alphaOverlayNum(iOverlay) && ...`) |
| the dialog's check 'Anonymous functions cannot be applied recursively' tests the popup value, which never starts with '@', so an anonymous customCombineFunction goes on to an invalid str2func, outside the try: an error | the function actually used is tested: the warning, and the dialog again |
| Scalar mode passes additionalArgs (and the view, with passView) to cellfun itself, which fails on anything but a cell | they go to every call, as the field's help says ('input at the end of each function call') |
| additionalArrayArgs are repeated to the size of scan 1's first overlay (another scan's size fails; an empty scan 1 makes them empty); a non-numeric one is repmat'ed character by character, or fails (a function handle) | repeated to each scan's size; a non-numeric value is passed to every per-voxel call; with 'Structure' an error message (MATLAB fails) |
| maskOverlay (whole volume) sizes every scan like the *current* scan; the clip range comes from cell2mat of all scans, which fails for scans of different sizes | each scan's own size; minimum and maximum without concatenating |
| a parse error in the function (str2func) is not caught; an error in an argument (parseArguments) is mrErrorDlg, i.e. the debugger | warnings, nothing installed |
| no current analysis, or no overlays: the dialog, then errors | a warning before the dialog |
| multipleTestsAdjustment computes Hommel's O(n^2) adjustment for any number of p values (hours for a whole volume) and always, even when only the FDR output is used | only for its second output, in O(n log n) (below): about 0.5 s for a million p values, so whole volumes work |

What users see differently:

| MATLAB | mrPyTools |
|---|---|
| baseSpace, baseSpaceInterp and exportToNewGroup (flat maps only: resample to the flat's base space, combine, project back or export to a new group) | ported (below, 'baseSpace, baseSpaceInterp and exportToNewGroup'): the checkboxes are enabled for a flat map as in MATLAB (a volume, a surface or no base: disabled, and params asking for them raise NotImplementedError, as MATLAB's code does not work for them either) |
| the dialog loops (`while askForParams`) until valid params, or an overlay selection, are given | the same in the window; without a GUI (the dialog answers its defaults), the same answer twice is taken as Cancel instead of looping forever |
| 'Print combineFunction Help' prints MATLAB's help in the command window | a text window with the port's help (MATLAB's help text plus what the port changes); for a built-in, its line of builtins.py; for coherenceToP on a corAnal, also the effective n of its coherence |
| coherenceToP with additionalArgs left empty: an error (n is required) | on a corAnal whose scans share frames, cycles and detrending, the dialog reopens once with the effective number of frames filled in (150.6 for the example session) and a message saying so; additionalArgs' help shows it too (scans that differ: their values, nothing filled in). Stored as text in additionalArgs, so MATLAB reruns it (with its own formula) |
| Scalar mode calls the function voxel by voxel (cellfun) | the same numbers; element-wise functions and anonymous functions made of them are called once on the whole arrays (~1000x faster) when every other argument is a scalar, text or a function handle -- a vector argument goes voxel by voxel and fails as cellfun does ('Non-scalar in Uniform output'), `max(x,[])` reduces each voxel |
| overlays computed in the data's precision (single with defaultPrecision 'single'), clip and range from those values | in double; viewSet newOverlay stores single as before, and clip and range come from the values as stored, so the extremes stay inside the clip (from the double values, float32 rounding could put the maximum above it: masked) |
| func2str in names keeps the anonymous function as MATLAB normalises it | spaces removed and matrix elements comma-separated by the port's own printer (`@(x)x>0.5`): the same text for the usual expressions |

Kept on purpose: the names ('Ouput 1 - max(co,ph)' with MATLAB's typo; the outputName radical;
num2str of additionalArrayArgs, mat2str of additionalArgs); betainc's refusal of an X outside
[0,1], NaN included ('X must be in the interval [0,1].' -- found by combine_check on 2026-11-27:
a betainc of an overlay with NaN voxels fails in MATLAB, and so it does here); parseArguments' splitting at every
comma (an anonymous function cannot contain one; `@(x)max(x,0)` is an error) and its text
fallback, which keeps the token's spaces; numeric additionalArrayArgs with '3D/4D Array', any
other forcing 'Scalar' -- stored so in the params; a new overlay with an existing name replacing
it (viewSet newOverlay); clip and range = [min max] of the values that are not infinite (a
constant result makes clip [c c], which masks everything); clipAcrossOverlays masking with every
overlay of the analysis; the interrogator ''; params as mrParamsDialog returns them, paramInfo
included (its printHelp callback is a function handle, written to files as []), baseSpaceInterp
[] while baseSpace is off.

**baseSpace, baseSpaceInterp and exportToNewGroup (2026-11-30; edit/combinebase.py).** With
`baseSpace` on a flat map, every selected overlay of every scan is resampled to the flat's pixels
at each of the corticalDepthBins cortical depths (getBaseSpaceOverlay: render/basespace.py, the
renderer's own code; 'Same as display' is the interpMethod preference, 'nearest' by default;
'cubic' and 'spline' go to interp3 as MATLAB passes them), `clip` / `alphaClip` mask there
(maskOverlay with combineTransformOverlays' boxInfo: the overlays resampled again at the flat's
coordinates at the view's slice and rotation, with corAnal's complex interpolation for amp and
ph; render/overlay.py `mask_overlay`, called one depth at a time because its getOverlayBox takes
the *view's* displayed depth range where MATLAB's boxInfo asks for [0 1]: the same values), the
function runs on the (pixels x pixels x depths) arrays, and the result is put back into each scan:
every scan voxel takes the sum of the values of the flat pixels -- all depths -- whose coordinates
round to it, divided by their number (NaN where there is none, or where one of them is NaN; METHOD 2
of combineTransformOverlays.m:357-404, 455-481, vectorised with bincount). With `exportToNewGroup`
the result stays in the flat's space and is installed in a group '<base>Volume' instead: a scan
(the flat's image, as the display caches it, repeated at every depth, float32, written to
<group>/TSeries/<group><ext>; its header the base's with the estimated voxel size -- the two
in-plane sizes averaged -- as qform and sform without offset, "an arbitrary space"), a volume base
of that name (loadAnat of the scan, saveAnat into Anatomy, then clip [0 1] and rotate 0 in the
view), the dummy analysis
'combineTransformOverlays' (clipAcrossOverlays 0) and the overlays; a second export goes into the
group that is there (its current analysis, or a dummy one). The window ends on the new group,
base and analysis. Compared with MATLAB by tests/test_combine_basespace.py against the put-back
transcribed statement by statement (METHOD 2's loop of unique(), on sparse columns) and with
validation/combinebase_check.m (suite 'combinebase'; his R2025b run of 2026-12-01): the flat as
the view reads it, getBaseSpaceOverlay's linear resampling (three depths, the voxel size, the
coordinates: to 1e-8) and both exports on the script's copy of the session agree -- the group, the
scan's file and header (dim, pixdim, qform and sform with their codes, datatype), its image, the
volume base and its sidecar, the analysis, the overlays' values, clip and range, mrSession.mat
and the files in Anatomy and TSeries (`matlab=True`: MATLAB's names; the default: the fixed
ones). Every run with baseSpace failed in MATLAB at the put-back (the first row of the crash
table below), so the script's parts A2 (the nearest, cubic and spline resampling; an empty scan)
and B2 (the runs again with a sub2ind that gives a NaN subscript a NaN index: MATLAB's own
put-back), added 2026-12-01, compare those at his next run of it (the tests skip until then).

Fixed on purpose, `matlab=True` reproduces MATLAB:

| MATLAB | mrPyTools |
|---|---|
| getBaseSpaceOverlay is called with scanNum [] (the *current* scan's base2scan for every scan), the put-back uses the current scan's base2scan for every scan and the dimensions of the *last* scan of an earlier loop (`scanDims`), the mask's boxInfo.base2overlay is the current scan's: scans of a group that differ in position or size are resampled and put back with the wrong transform (or fail) | each scan's own base2scan and dimensions |
| the put-back leaves out the flat's pixels off the patch (coordinates 0) with `all(~overlayCoordsMap,2)` -- made on the *transformed* coordinates, where the anatomy's origin is the base2scan translation, never 0: the off-patch pixels count when that point is inside the scan (their values then fill that voxel; usually it is far outside the scan and they drop out as out of range) | the test is made on the flat's coordinates: the pixels off the patch never count |
| exportToNewGroup: saveAnat is given the scan's file name with its extension (`getLastDir(newPathStr)`), so the base is written as `<name>.img.img` (`.nii.nii`) with the sidecar `<name>.img.mat` while the base is called `<name>` | `<name><ext>` and `<name>.mat` |

Crashes and half-made results fixed (no switch: MATLAB stops or installs nothing):

| MATLAB | mrPyTools |
|---|---|
| R2025b: every run with baseSpace and without exportToNewGroup fails at the put-back (combineTransformOverlays.m:443): its sub2ind refuses NaN subscripts ('Out of range subscript.'), and the flat's pixels that fall outside the scan get NaN there -- on the example's flat, and on any flat with a pixel outside the scan: the pixels off the patch and the corners the view's rotation fills have coordinates 0, which base2scan puts at the anatomy's origin, normally outside the scan. Nothing is installed, the error goes to the command window and the window's pointer stays a watch (combinebase_check, 2026-12-01: all 10 runs) | the put-back runs, as MATLAB's code computes it when sub2ind lets NaN through (a NaN index, left out: the code was written for that) -- with `matlab=True` too, whose other switches stay; its values are compared with part B2 of combinebase_check (MATLAB's own code, given such a sub2ind) at his next run of it |
| a group with a scan without data (an empty array): getBaseSpaceOverlay fails on it in getNewSpaceOverlay (`size([])` has two elements where the coordinates have three rows: 'Arrays have incompatible sizes'), before anything is installed -- read from the code; part A2 of combinebase_check records it at his next run | that scan stays empty (nothing resampled, the function not called, an empty scan in the new overlay) |
| exportToNewGroup with a group of more than one scan: the new group has one scan, so after the group, the scan file, the base and the analysis are written (and mrSession.mat saved) newOverlay refuses the overlays ('Incorrect number of scans') | refused before anything is written, unless the group made earlier has as many scans (each scan's result into its scan) |
| exportToNewGroup without baseSpace (script params; the dialog does not offer it): `voxelSize` is undefined and the code fails after the group is made | ValueError before anything is done |
| the group '<base>Volume' exists but its dummy analysis does not (it lives in memory until saved): newOverlay fails on the missing analysis | the dummy analysis is made |
| a failure half-way (a full disk, a refused save, a base of that name already loaded) leaves the group, its folder, the scan, the base files and the analysis | everything this command made is taken out again (the group with remove_group as Concatenate's rollback does, mrSession.mat saved again, the folders it made when empty, the scan and base files it wrote, the base and analysis in the view) and a warning says so; a base of the name already loaded, the files of the scan or a group's data that would be overwritten, or an Anatomy file the overwrite policy asks about, are checked (and asked) first |
| the scan file is written over any file of that name (cbiWriteNifti) | refused if it exists (a group removed without its files): nothing is overwritten silently |
| `any(any((base2scan - eye(4))>1e-6))` (no abs) decides whether the result is put back: a base2scan whose differences from the identity are all negative installs the base-space arrays as overlays of the scan (wrong size, refused by newOverlay) | the result is always put back (or exported) |
| a result whose size is not the base space's: the put-back's indexing fails with an unhelpful error | a ValueError saying so, before anything is installed |
| exportToNewGroup into a group that is there: newOverlay replaces an overlay of the same name in the group's *current* analysis (merging the scans that have data when the params are equal) -- an earlier export's result is overwritten without a word | refused with a message before anything is installed (the overlay is not replaced or merged; give the output another name with outputName, or delete the old overlay); two outputs of one run with one name are refused too |
| exportToNewGroup into a group that is there: newOverlay installs overlay by overlay and `return`s or `continue`s on a bad one (wrong number of scans, wrong size, no data), leaving the ones before it installed | the overlays are checked first (valid, one data cell per scan of the group, at least one scan with data, the flat's size) and refused whole; should newOverlay still stop half-way, the overlays above the number the analysis had are deleted again; none of the selected input overlays having data in any scan is refused before anything is written |
| exportToNewGroup over an existing `<name>.img/.hdr/.mat` in Anatomy (the user answered Yes, or the policy is Overwrite): overwritten | moved aside (`<file>.mrpytools-backup`, a number added if that name is taken) before saveAnat writes, put back if the command fails later, deleted when it succeeds |
| saveAnat's overwrite question tests `exist([pathStr '.mat'],'file')`, which never matches (the sidecar is `<stem>.mat`, pathStr has the extension), so exportToNewGroup never asks and always overwrites | asks ("... already exists. Overwrite?") when one of the three files is there, unless the overwritePolicy preference is Overwrite; 'No' stops before anything is written |
| `hdr.qform44 = diag([voxelSize 0])` | a 1 at (4,4) (the file stores only three rows: the same file -- combinebase_check: the exported headers agree) |
| a new analysis (the dummy one, Edit > Analysis > New Analysis) names the reconcile function dummyAnalysisReconcileParams, which the port did not have: feval warned 'Unknown reconcile/merge function' | the function exists (`[]`, `[]` as MATLAB's) |

Kept as MATLAB's: the new overlay's clip and range are the minimum and maximum of the result *in the
flat's space* (taken before the put-back: wider than the averaged values it stores, never
narrower), over *every* pixel of that space -- those off the patch included, which the
resampling gives values at their coordinate 0 as MATLAB's does, so the range can be wider than
the patch's (combinebase_check: the exports' clip and range agree); a voxel with any NaN pixel --
masked by clip, or outside the scan after the rounding --
is NaN; every depth counts equally; the exported scan's TR is 0 (pixdim(5) = 0); the exported
group has one scan whatever the group of the overlays has; 'Same as display' follows the
interpMethod preference; the volume base is loadAnat's (reoriented to LPI like any volume); the
view's volume base gets clip [0 1] and rotate 0, and the dummy analysis clipAcrossOverlays 0 --
the viewSet calls MATLAB's comments say "don't work" take effect in R2025b (combinebase_check) --
*after* saveAnat, so the base's saved sidecar holds loadAnat's clip (from the image: [0.063125
0.186875] for the example's left flat) and rotate 90, the base's when it is loaded again (the
port saved after setting them until 2026-12-01).
Not done: a volume or surface base (MATLAB: the dialog disables the option; for a volume its code
stops at `keyboard %not implemented`, for a surface getBaseSpaceOverlay warns and returns nothing),
and exporting overlays of a group with several scans into a new group of several.

Statistics checked besides the audit: fdrAdjustment is Benjamini-Hochberg's step-up (R's
p.adjust 'BH': ties equal, m = the non-NaN p values of each volume); the Hommel adjustment is
Wright's (R's p.adjust 'hommel', checked against an independent implementation), computed in
O(n log n) through Hommel's h(a) = #{j : t_j > a}, with t_j the largest Simes p value among the
sets of the j' >= j largest p values: the adjusted p value of p_(i) is min_m max(t_{m+1},
m p_(i)), found by bisection, and the Simes p values come from a divide and conquer over their
monotone minimizers. Equal bit for bit to fweAdjust's O(n^2) loop on ~950,000 adjusted values
(random sets with ties, zeros, ones, tiny values and NaNs, and patterns with exact ties among the
Simes terms; tests/test_combine.py keeps the loop as the reference); weightedMeanStd's width is
the weighted second moment normalised by the sum of the weights (the right definition for a
tuning curve: no sample size is involved), negative responses set to 0; its bias correction
(outputs 3-4) calls meanEstimationBias, which is not part of mrTools (an error in both programs).
A caution kept from MATLAB: with clip or alphaClip, masked voxels become NaN and so are not
counted as tests by fdrAdjustment -- clipping at p < 0.05 and then adjusting makes the adjustment
meaningless.

Special functions (specfun.py): norminv is AS 241 (5e-16 relative against 60-digit references,
down to the smallest subnormal p); normcdf is MATLAB's 0.5*erfc(-z/sqrt(2)) with the standard
library's erfc, whose rounding of z/sqrt(2) gives up to z^2 eps relative in the lower tail (5.7e-15
at z = -8, 1.4e-13 at -37.5; subnormal results below that have fewer digits); betainc and
gammainc continued fractions/series with an lgamma prefactor, whose relative error is about 2 eps
times the magnitudes of its terms and so grows with the degrees of freedom (1e-14 typically,
4e-13 at a+b = 330 against exact rational values; tcdf(-3, nu) 1.4e-13 at nu = 1e3, 6e-12 at
1e4, 2.5e-11 at 1e5, 7.2e-10 at 1e6; gammainc near its centre 4e-10 at a = 1e5, 6e-10 at 1e6);
tcdf, fcdf and chi2cdf follow MATLAB's branches so that `1 - tcdf(...)` rounds as MATLAB's.
Tests compare them with scipy where it is installed.

Evaluator bugs fixed in the review (MATLAB's behaviour, so no table row): the '.' of ./ .^ .\\
after a number was read as a decimal point (`1./x` refused); a transpose after a power bound to
the exponent (`a.^b'` was `a.^(b')`); reductions of [] gave 1x0 (MATLAB: sum([]) = 0, prod([]) =
1, mean/median/std/var([]) = NaN, any([]) false, all([]) true).

## File > Import and File > Export (2026-11-25)

Step 3a of session 8: File > Import > Group / Time Series / Overlay (importGroupScans,
importTSeries, importOverlay: edit/imports.py) and File > Export > Export for Analysis / Overlay /
ROI / Export Images (mlrExportForAnalysis, mrExport2SR, mlrExportROI, GLM_v2's exportImage_Callback
and mrSliceExport: edit/exports.py), with getBaseSpaceOverlay / getNewSpaceOverlay
(render/basespace.py) and a TIFF writer (io/tiff.py). Export > Anatomy and Time Series say what
MATLAB says ('exportAnatomy not yet implemented'). To be compared with MATLAB by
tests/test_export_reference.py once validation/export_check.m has made its reference file (not
yet: until then those tests skip): imwrite's bytes and tags, mrExport2SR and mlrExportROI into
the example session's volume and flat bases, mlrExportForAnalysis (its dialogs answered by
stand-ins), mrSliceExport -- in a mrLoadRet window the script opens and deletes again, since
refreshMLRDisplay, which makes its images, fails for a view without one (it defines `gui` only
for a view with a figure) -- and importOverlay in memory, with refreshMLRDisplay (its last line)
replaced by a stand-in that draws nothing, for the same reason; all files in a temporary folder.
The script's first version ran both of those on a view without a window, so they could only fail
and their tests skip.

Fixed on purpose (switches reproduce MATLAB):

| MATLAB behaviour | mrPyTools | where |
|---|---|---|
| importTSeries sets the frame periods fixFramePeriods corrected (a 1500 "s" TR stored in ms -> 1.5 s) with viewSet 'scanParams', which does not save, while fixFramePeriods has rewritten the copied file's header: mrSession.mat keeps 1500 s, nothing asks about it on quitting, and once the session is reopened every analysis uses a TR of 1500 s | saved into mrSession.mat (a declined save raises and sets `mlr.unsaved_change`, as for any command) (`save_fixed_frame_periods=False`: MATLAB's) | edit/imports.py import_tseries |
| importGroupScans keeps a stimfile of the same name already in this session's Etc and links the imported scan to it, whatever it holds: mgl names stimfiles by date (`261204_stim01.mat`), so sessions recorded the same day collide and the scan gets another run's timing -- event-related and GLM designs built from it, silently | compared byte for byte: the same file is reused; a different one is kept, the source copied as `<name>_<session>.mat` (`_2`, `_3`, ... when that name holds yet another file) and the scan linked to it, with a warning (`rename_different_stimfiles=False`: MATLAB's) | import_group_scans |
| importTSeries copies each file under its own name; copyNiftiFile asks 'File x already exists, overwrite' -- for a file named like one of the group's scans, Yes replaces that scan's data and leaves two scans using one file (the old scan's params no longer describing it); where that scan's file is missing (a pruned TSeries folder) it is copied without a question and becomes that scan's data | refused with a warning naming the scan; nothing copied (`protect_scan_files=False`: MATLAB's question) | io/tseries.py save_new_tseries_file |
| mrExport2SR writes `stripext(name)` + the niftiFileExtension preference, but the save dialog confirmed only the name chosen: choosing a flat base's name with .nii (`*_left_WM_Flat_77_44_114_Rad45.nii`) in Anatomy with the preference at .img overwrites that flat base's .hdr/.img without a word | when the file written is not the one named and exists, `mlr.ui.ask_question` asks first (No, the default and the answer without a GUI: nothing written) (`ask_overwrite=False`: MATLAB's) | edit/exports.py mr_export_2sr |
| importGroupScans reads every auxParam but stimFileName (and volTrigRatio, tSense, fidFilename) with `viewGet(fromView,'auxParam',name)` -- no scan number: the *current* scan of the source group -- for every scan imported, so e.g. one scan's spike detection ends up on all of them | the scan being imported (`aux_params_from_selected_scans=False`: MATLAB's) | edit/imports.py import_group_scans |
| mlrExportROI on a flat map keeps the ROI's voxels within the *flat* header's dimensions (361 x 361 x 1 for the example session's flats) and numbers them in those dimensions, while the flat's voxels are numbered in the volume's (the coordMap's dims, 176 x 256 x 256): every ROI voxel above slice 1 is dropped, and the file is all zeros (the example session's lV1 on the left flat: 0 voxels set -- export_check records MATLAB's own file; fixed: 122178 pixels x depths) | the coordMap's dims for both (`fix_flat=False`: MATLAB's) | edit/exports.py mlr_export_roi |
| mrSliceExport crops with `basedims(1)` for the columns and `basedims(2)` for the rows: right only for some orientations and rotations -- an unrotated axial slice of the example session's 224 x 320 x 320 anatomy is an index error with the default crop, and other slices lose part of the image | the image's own columns and rows (`crop_from_image=False`: MATLAB's, with its index error) | mr_slice_export |
| mrSliceExport's 'one image per depth' (flat maps) moves the depth sliders with mlrGuiSet, which does not change the view's depth: every image shows the depth displayed | the view's depth is set for each image and put back after (`set_depth=False`: MATLAB's) | mr_slice_export |

Crashes and errors fixed (no switch: MATLAB fails or writes nothing useful):

| MATLAB | mrPyTools |
|---|---|
| mlrExportForAnalysis reads `params.pRFAnalysis`, which only a pRF analysis' dialog has: every other export fails | a missing answer is No |
| mlrExportForAnalysis without 'roiFullTimeSeries': `mean(output.roi(iROI).tSeries)` indexes the cell with () and fails | the mean ROI time series over voxels (`mean(tSeries,1)`; MATLAB's mean would average over time for a one-voxel ROI) |
| mlrExportROI with one file name as a char: a misspelt variable (saveFileName) leaves it a char, whose length is compared with the number of ROIs; with a header passed in, `b.originalOrient` of an undefined `b` | a str is one file name; no error |
| importOverlay: with every chosen scan of other dimensions and an empty sform it goes on to resample with [] (the sform is tested only for scans of the same size); OK in the frame list with nothing ticked goes on with no frame | refused with MATLAB's 'dimensions differ ... and overlay sform is empty' (whose image dimensions MATLAB prints as a column, '666' for 6 x 6 x 6: here '6  6  6'); treated as Cancel |
| importOverlay: the scan list cancelled goes on (asks for the file, installs overlays with no data) | stops |
| importTSeries compares the number of scans with the number before the *first* file: a file that was not copied (No to overwriting) counts the previous file's scan again | each file compared with the number before it |
| importGroupScans: a scan whose file was not copied (copyNiftiFile's warning) gets its stimfiles and auxParams on the group's last scan; without an Etc directory viewGet etcDir is [] and the stimfiles are copied into the current directory, where viewGet stimFileName does not look | nothing for that scan; Etc is created |
| importGroupScans with links (its default): linkFile makes the link relative from the paths as written, but the system resolves a link's target from the folder the link really is in, so through a directory link whose real target lies at another depth (a session reached as ~/data/x -> /Volumes/disk/deep/x) the link does not resolve: newScan fails ('Tseries file not found'), the import stops partway and the dangling .hdr/.img/.mat links stay | the relative target is computed from the real paths of both folders, a link that still does not resolve is made absolute, and if a scan cannot be added the files just copied or linked for it are removed (io/tseries.py link_file, save_new_tseries_file) |
| mrExport2SR with no overlay or no base fails in getNewSpaceOverlay; getBaseSpaceOverlay on a surface warns, then fails | a warning, nothing written; MATLAB's warning and nothing |
| mrSliceExport on a multi-axis display: refreshMLRDisplay's img is a cell, cropping it fails; a file name without a folder writes `/im_*.tif` into the root directory; Export Images with no base says 'not implemented for surfaces' | the current slice orientation as the single-axis display shows it; the session directory; 'No base anatomy loaded' |

What users see differently:

| MATLAB | mrPyTools |
|---|---|
| mlrExportForAnalysis saves with `-v7.3` (HDF5; Python reads it with h5py or mat73) | a MAT v7 file (zlib-compressed, as `save` without a version): MATLAB's `load` gives the same `output`; Python reads it with scipy.io.loadmat. mrPyTools has no HDF5 writer (h5py is a compiled package; not added without the user's say). A v7 variable holds at most 2 GB: an export whose `output` would be larger is refused before any time series is read -- its size estimated from the full time series (in defaultPrecision), the ROIs' time series (double), the overlays' data for the scan and the analysis' d, which until 2026-11-25 counted the full time series only (savemat then refused after everything was loaded) |
| getInstances offered when the gru repository is on the path | never available: offered as MATLAB offers it without gru (a box with 'enable=0', which mrPyTools' dialog does not grey out: ticking it has no effect) |
| imwrite's TIFFs are PackBits-compressed | uncompressed: byte for byte the file imwrite writes with 'Compression','none' (tests/test_export_reference.py, against MATLAB R2025b's: the Orientation tag, StripByteCounts as SHORT when the counts fit, libtiff's order of the values after the IFD); the pixels are the same |
| mrSliceExport's montage: `montage(files,'size',[nRows nColumns])` without 'ThumbnailSize', and the image's CData written -- since R2018b montage then resizes the montage to the screen, bicubic, so the file depends on the screen it was made on (two 320 x 179 slices became 1788 x 2000 on the owner's Mac) | the slices' own pixels, tiled (montage's 'ThumbnailSize',[]: what mrSliceExport wrote before R2018b): MATLAB's per-slice images tiled, exactly (tests/test_export_reference.py; MATLAB's resized montage sampled at the same points differs by 0.6 of 255 on average, from the bicubic resize) |
| mrSliceExport's montage is in the order of the directory listing: slice 100 comes between 10 and 11 | scan, then slice order (the same below 100) |
| mrSliceExport deletes every `im*.tif` in the folder first (the user's own files included) and builds the montage from the files it finds there | deletes only the per-image files of earlier exports (`im_<n>_*.tif`); the montage is built from the images just made |
| mrSliceExport without an analysis calls `loadAnalysis(view,'corAnal')`, which looks for `<group>/corAnal.mat` (never there: corAnal saves `<group>/corAnal/corAnal.mat`); without a base it opens loadAnat's file dialog | exports what is displayed; refuses without a base |
| importGroupScans swaps MLR for the other session (switchSession) while its dialogs are up | the other session is read while mrPyTools' is set aside, with no dialog open meanwhile (edit/imports.py switched_session); everything is put back, also after an error |
| importGroupScans pauses one second per scan so that file names differ | no pause: io/tseries.py new_tseries_name moves the time on while a file of that name exists |
| importOverlay's 'useSform' box is disabled when the dimensions or the sform decide it | the box can be clicked (core/paramsinfo.py ignores 'enable=0'); its value is forced afterwards, as MATLAB restores it |
| interpMethod 'spline' or 'cubic' (mrExport2SR's preference, importOverlay's popup) | interp3 'cubic' / 'spline' with MATLAB's rules (render/interpn.py; compared with MATLAB 2026-12-01, see "Warps accept interpMethod" and the NaN rows after it); getNewSpaceOverlay prepares each overlay's volume once and goes overlay by overlay (a spline holds 8 times the volume). An overlay with NaN (outside its mask, say) -- or with Inf, since 2026-12-02 --: 'spline' gives 'linear' instead, with a warning when the overlay is prepared (fixed by default, 2026-12-01: MATLAB leaves out every slice of the overlay that holds a NaN and interpolates the values there from the other slices -- for the example's Averages amp and ph, slices 1-33 extrapolated from 34-53 --, and fails on an overlay with a NaN in every slice: "Insufficient finite values to interpolate."; `render.interpn.MATLAB_SPLINE_NAN = True` reproduces MATLAB; the row "'cubic' / 'spline' with NaN in the data"); 'cubic' is NaN where a NaN sample has a nonzero weight and, unlike MATLAB, keeps the value at a grid position beside a NaN (`matlab=True` reproduces MATLAB's NaN there) |
| the montage figure ('Exported Montage', selectGraphWin + montage) | a FigureSpec image in a graph window |
| -- | importTSeries and importGroupScans check mrSession.mat before copying anything (core/mlr.py check_session_file); importOverlay saves nothing, as MATLAB |

Kept on purpose: MATLAB's messages and file names; importTSeries keeps each file's own name
(copyNiftiFile asks before overwriting one of that name no scan uses) and refuses a name with a
'.' before its extension; a 2-D image is imported as one frame (mlrImageReadNiftiHeader makes it
3-D); importGroupScans links by default and needs both groups' TSeries directories to exist, gives
the scans '<session>:<description>' and no original file or group, and sets auxParams whose value
is a cell of empties (a source scan's originals lacking the field); mrExport2SR's float32 output
with the base's header, and for a flat map `qform44 = sform44 = diag([voxelSize 0])` (a 0 in
(4,4)) and `pixdim = [0 voxelSize 0 0 0 0]`; the flat voxel size estimated with the edge mask taken
from the unrotated coordinates (getBaseSpaceOverlay) or from the rotated ones (mlrExportROI), and
getBaseSpaceOverlay's cortical depths `0:1/(depthBins-1):1` with MATLAB's colon (mlab.mcolon: its
fourth value is 0.30000000000000004, not 3/10, and the flat's coordinates follow it bit for bit);
mlrExportROI's data type is the base's (an int16 base: 32767 with scl_slope 1/32767, which reads
back as 1) and it stops at an ROI with no coordinates in the base, keeping the files written
before; an ROI wholly outside the base gives a file of zeros; cbiWriteNifti writes NaN as 0 for
every integer data type, int16 included (the first case of convertData's switch lists 'int16', so
its short_nan case, NaN -> -32768, is reached only for a precision given as 'short';
io/nifti.py write_nifti, which wrote -32768 for int16 until 2026-11-25); mlrExportForAnalysis'
`output.roi{i}.groupNum` is the group's *name* (loadROITSeries is given the name), its
`output.roi{i}.tSeries` is double whatever defaultPrecision (loadROITSeries copies the voxels into
`nan(n, frames)`; the full time series is in defaultPrecision), and `output.roi` is left out when
there are no ROIs although 'roi' is ticked; importOverlay installs in memory only (save the
analysis to keep the overlays), names them '<name> (<file>)' ('<name>(Frame <n>)' for more than
20 frames), gives them the brightest 256 colours of hot(312) and range and clip the min and max of
the whole image; getBaseSpaceOverlay's "already in the base space" test reads the *current* base's
type; mrSliceExport's default slice list (nSlices:-1:1) counts the current *scan's* slices.

## Concatenate: projectOutMeanVector (2026-11-29)

Analysis > Concatenate Time Series gains MATLAB's projectOutMeanVector option (concatTSeries.m
:74, 121-127, 325-336, 421-426, 440-477): the dialog's last row is its checkbox, with MATLAB's
help; ticked, two lists follow -- 'Select source roi(s) from which mean vector will be computed'
and 'Select target roi(s) from which mean vector will be projected out', 'Whole scan' first, then
the view's ROIs, nothing ticked (projectOutMeanVectorParams.m; analysis/projection.py
`project_out_mean_vector_params`); Cancel, the close button or OK with nothing ticked end the
command. After each scan's filtering and before its percent-signal conversion, the source's mean
time series is projected out of the target's voxels (projectOutMeanVector.m; analysis/projection.py
`project_out_mean_vector`, with its matrix mode `project_out_mean_vector(None, noise, signal)`,
ROI names, numbers or lists, a params struct, removeJunk and nargout); concatInfo gets
`projection{n}` (sourceName and sourceMeanVector, the run's unit vector as a 1 x frames row);
after the concatenation projectionAnal -- overlays r (a single scan) or r1..rN and mean_r, range
[-1 1], clip [0.1 -0.1], MATLAB's cold-hot colormap, setRangeToMaxAroundZero, d the runs'
projections, interrogator projectOutMeanVectorPlot -- is saved in the concatenation group by
mrDispOverlay (analysis/dispoverlay.py `mr_disp_overlay`, a general port: new analysis, the
current analysis, an analysis passed in, several scans, saveName) and loaded again in the view
where it was loaded in that group (concatTSeries.m:466-476: deleted and reloaded; not loaded
otherwise). projectOutMeanVectorPlot (plot/projectionplot.py) draws in the graph window. Scripts:
`params.projectOutMeanVector = 1` and `params.projectOutMeanVectorParams = MatStruct(sourceROI=...,
targetROI=...)` (None: the whole scan; a cell of ROI names). The tSense notch is still not offered
in the dialog (row in "Unavoidable"). Validated against literal transcriptions of
eventRelatedDetrend.m and projectOutMeanVector.m:136-201 (tests/test_projection.py; a warped
concatenation at the warp base scan's voxels, both ways; a concatenation of a concatenation with
an ROI target, both ways), on synthetic sessions end to end, on the example session read only (lV1
out of Averages scan 1, 24 frames passed: nothing saved), and by validation/projection_check.m
(suite 'projection', not run yet).

| MATLAB | mrPyTools | |
|---|---|---|
| concatTSeries passes its own view to projectOutMeanVector, which reads concatInfo, nFrames and the ROIs' scan coordinates from that view's current group and scan -- checked: concatTSeries.m:230 and :235 put that view on the group and on each scan as it is concatenated, so they are that scan's whatever scan the view was on (projection_check's case otherCurrentScan starts from a concatenation's scan) | the same numbers; the scan and group are passed explicitly and the view is not switched | Kept (no error) |
| a warped concatenation projects the scan warped into the warp base scan's grid, but takes the ROIs' voxels (getROICoordinates), 'Whole scan''s dimensions and linearCoords in the scan's own grid (the view's current scan): an ROI's voxels are those of another place -- one voxel off in projection_check's case warp -- and its r lands at those voxels of the overlays; 'Whole scan' fails (reshape) when the scans' voxel counts differ -- with equal counts its numbers and r are right (the linear order is the data's) | the warp base scan's voxels, dimensions and linear coordinates | Fixed (`concat_tseries(..., matlab=True)`) |
| a scan that is itself a concatenation is projected run by run (its own concatInfo, :130-134); r then has a column per run and making the overlays fails (concatTSeries.m:447, `overlay{i}(linearCoords) = r`) after every scan's series is written and before concatInfo is saved -- a new scan without concatInfo, which event-related and GLM analyses take for one run; with runs of different lengths it fails earlier, at projectOutMeanVector.m:199, before that scan's series is written -- no scan at all when it is the first in the list, the earlier scans' series otherwise; the new group is made either way (:158) | the scan is one run, as it is filtered (eventRelatedHighpass over all of it): one mean vector per scan concatenated, which concatInfo.projection{n}, the overlays, projectOutMeanVectorPlot, GLM_v2's effective degrees of freedom and the event-related and GLM_v2 designs (one row per run of the new concatenation) need. The alternative -- each original run projected, r averaged over them -- changes what projection a run had | Fixed (`matlab=True`: MATLAB's errors, and the series it wrote); kept by his decision of 2026-11-30 |
| projectOutMeanVector's write-back of an ROI target into a passed tSeries (:193-196) copies `targetROI.tSeries(:,frameNum)` -- the frame's place in its run -- into the run's frame: the second and later runs of a concatenation get the first run's projected frames at the target's voxels. concatTSeries meets it when a scan concatenated is itself a concatenation (projected run by run, row above): the series it writes (:385, :397) before it fails at the overlays (:447) has run 1's projected frames in run 2's place at the target's voxels | each frame's own column (and concatTSeries projects such a scan as one run, row above) | Fixed (`project_out_mean_vector(..., matlab=True)`; `concat_tseries(..., matlab=True)` writes MATLAB's series) |
| runs of different lengths: `sourceMeanVector(i,:) = meanVector` fails at the second (:199) | sourceMeanVector a cell of rows, one per run | Fixed (`matlab=True`) |
| a time series matrix as target with a view: `targetROI.scanCoords(1,:)` of [] fails (:225), and so does its write-back into a passed tSeries (:194) | no linearCoords; the write-back refused with a message (the matrix has no voxels) | Fixed |
| a source or target ROI with no voxel in the scan fails with another message: with the series passed in (concatTSeries) in thisLoadROITSeries (:327, `roi.scanCoords(1,:)` of an empty array), read from the scan in the arithmetic (:153, :164) | a clear error naming the ROI and the scan; concatTSeries checks every scan's ROIs before it writes anything (a group, a series) -- in MATLAB the error comes after the new group is made, and for a later scan after earlier ones are written | Fixed; Deviation (the check first) |
| a source whose mean time series has a NaN in a run -- every voxel of the source NaN in some frame: nanmean of NaNs (NaN-masked data, the margin of a warped scan) -- or nothing left once detrended and demeaned (a constant or straight-line mean): the unit vector is NaN (0/0) and every target voxel of the run becomes NaN, without a message, and concatTSeries writes them so | `SourceMeanError` naming the source and the run (for concatTSeries the scan, its run of the new concatenation, the warp), raised before anything of that run is projected or written; concatTSeries then takes its unfinished scan out again (row below). (The source in the margin of a warped scan: MATLAB, which takes the ROI in the scan's own grid, finds no voxel there and fails, row above; the port, in the warp base scan's grid, finds the voxels and their NaN) | Fixed (`matlab=True`: MATLAB's NaN) |
| a concatenation that stops half-way -- an error after the first scan's series is written: projectOutMeanVector's, a full disk, out of memory on a large run -- leaves the new scan with the runs written so far and no concatInfo, saved in mrSession.mat: event-related and GLM analyses take it for one run | taken out again, with a warning: the scan out of the group in memory (the analyses of the views on the group reconciled) and, when mrSession.mat was saved with it, out of that file; the files the command wrote (the series, the concatInfo file) deleted -- never one the TSeries folder held before. The group the command made for the concatenation (concatTSeries.m:158), empty again, is taken out too -- of memory and of mrSession.mat, the views on it moved to another group, its folders removed where the command made them and they are empty (the user's decision of 2026-11-30; until then it stayed, as MATLAB's); a group that was there before stays; after a declined save (another program changed mrSession.mat) the group leaves memory only and its folders stay. An error once concatInfo is saved (projectionAnal) leaves the complete concatenation | Fixed (data safety; `concat_tseries(..., matlab=True)` leaves MATLAB's scan and group) |
| loadROIList installs the combined ROI ('Combination_of_...') in the view and deletes it again (combineROIs, deleteROI: the view's current ROI changes); a name not loaded is loaded into the view (loadROI) | the combined ROI -- the union in the lowest-numbered ROI's frame, its name, its voxels -- is never installed; a name not loaded is loaded, as MATLAB's | Deviation (no side effect) |
| params.projectOutMeanVector set by a script without projectOutMeanVectorParams: `Reference to non-existent field` (:327) after the new group is made; a projectOutMeanVectorParams struct without sourceROI or targetROI: projectOutMeanVector's 'Passed in params structure is not valid', then an error; [] is the whole scan out of the whole scan | an error naming the missing field before anything is written (no group); [] as MATLAB | Fixed |
| projectionAnal is saved before concatInfo (concatTSeries.m:463 then :483) | concatInfo first, then projectionAnal: a failure while saving the analysis leaves a complete concatenation | Deviation (data safety) |
| with params from a script, concatTSeries.m:230 and :235 put the caller's view on the source group and on each scan as it is concatenated, and :466/:476 back on that group after the reload: the view ends on the source group's last scan (the dialog path too, which :93 puts on the source group) | the view stays on its scan, and with params on its group (the dialog puts it on the source group, as :93) | Deviation (minor) |
| projectOutMeanVectorPlot.m:114, `strcmp('erAnal',analysisTypes)\|\|strcmp('deconvAnal',analysisTypes)`: with a second analysis loaded in the group the operands are arrays and `\|\|` fails -- the plot fails whenever another analysis is loaded, and its event-related row, which needs one, is never reached | element-wise: drawn, and with 'mean_r' and an erAnal or deconvAnal loaded the event-related row too | Fixed (`project_out_mean_vector_plot(..., matlab=True)`) |
| the event-related row as it would run: getr2timecourse transposes ehdr for one condition (nhdr == 1), after which `ehdr(tnum,rnum,:)` reads other values; an event-related analysis without a d for the scan leaves scm undefined (an error) | each series' responses (getr2 with that analysis' design, per series in percent of its mean, plotted with getcolor / getsymbol and their standard errors); without a d, no row and a message | Fixed (code MATLAB never reached) |
| 'mean_r' over runs of different lengths: the rows cannot be stacked (an error) | a message, no figure | Fixed (`matlab=True`) |
| projectOutMeanVectorPlot reads the run's frames from the clicked scan's concatInfo (:38, :44) before it checks that the overlay has data for the scan (:53): an overlay of a run the scan does not have -- r3 of a three-run concatenation merged into the analysis of a two-run one, clicked in the latter -- fails (an index out of bounds) | the check first: 'Overlay does not exist for scan N', MATLAB's message (also for a run past the scan's runs) | Fixed (`matlab=True`: MATLAB's error) |
| mrDispOverlay without a view and without saveName starts mrLoadRet and installs the overlays there | the same since 2026-12-07: the mrLoadRet window opens and the overlays are installed there (section "mrDispOverlay in the window (2026-12-07)", which also maps MATLAB's two outputs: `show=False`); until then they went into a new view, which was returned | As MATLAB (was a Deviation) |
| mrDispOverlay installing into an analysis passed in means to take the interrogator of its overlay of the same name (mrDispOverlay.m:167-177) but never sets `interrogatorFound`: always 'timecoursePlot'; an analysis without an overlays field leaves `interrogator` undefined (an error) | 'timecoursePlot' too: a visible quirk (which plot a click shows), kept -- `mr_disp_overlay(..., fix_interrogator=True)` takes that overlay's interrogator; without an overlays field 'timecoursePlot' | Kept (`fix_interrogator=True` fixes it); Fixed (the undefined interrogator) |
| mrDispOverlay with no maps (`{}`) and one scan: without overlayNames, `length(overlayNames)` fails at mrDispOverlay.m:197 (the loop that would name the overlays never runs, so overlayNames is never assigned) -- for a new analysis and for the view's current one alike; with overlayNames given, d goes into the current analysis, and a new analysis fails at `dateString` (:294; set only in the overlay loop); `d` with several scans: `d{scanNum} = d` fails | d installed into the current analysis or a new one (dated now); a clear error for several scans | Fixed; Kept (an error) |
| the overlays are 0 outside the target ROI; mean_r is the sum of r_i/n (zeros included); clip [0.1 -0.1] hides values between -0.1 and 0.1 (and the zeros); concatTSeries passes 'colormapType','normal' and then 'colormapType=setRangeToMaxAroundZero' (evalargs keeps the last); overlay names r, r1..rN, mean_r; d's runs without r (it is in the overlays); the view put on the concatenation group and back for the reload; projectOutMeanVector without removeJunk projects frames 1 to nFrames of the data (its documented use: a scan whose junk frames were removed, or removeJunk); a numeric vector is a time series (ROI numbers go in a cell); projectOutMeanVectorPlot uses the current overlay whatever its argument, the first run's index of the voxel for every run, demeans and normalises the stored series (after the percent-signal conversion) and draws 'k.-', 'r.-', 'g.-' | the same | Kept |
| projectOutMeanVectorPlot's Fourier panel: `xaxis(0, n/2)` keeps the y limits MATLAB chose for all the frequencies | x from 0 to n/2, y automatic for what is shown | Unavoidable (minor) |

**Consumers of concatInfo.projection, and the statistics.** What concatTSeries writes is MATLAB's
layout: `concatInfo.projection{r}` for every run r, with `sourceMeanVector` a 1 x m row (m the
run's frames). GLM_v2's effective degrees of freedom (analysis/glmv2/statistics.py
`preprocessing_noise_model`) read it so and model the projection as the slope removed (eventRelated
Detrend without demean) and then (I - uu') applied, on top of the run's filter -- exactly what the
projection does to a target voxel: tests/test_projection.py applies the model's operators to each
voxel's input series and gets what concatTSeries wrote (float32 precision). The projection takes
one degree of freedom per run after 'Detrend and highpass' or 'Detrend only', two after 'None'
(its own detrend removes the slope, which no filter had removed): the operator's rank. The model
assumes every voxel analysed was projected (concatInfo does not say which voxels the target
held): for the voxels outside a target ROI, which lost only what the filter took (nothing after
'None': concatTSeries writes them as they were), it takes out one degree of freedom per run more
than they lost after 'Detrend and highpass' or 'Detrend only', two after 'None' (conservative;
10 or 20 of ~1600 on the 7T design; tests/test_projection.py checks both). GLM_v2's design
(makeDesignMatrix, projectOutGlobalComponent) and the event-related design (makescm,
apply_filtering) project their regressors with the same rows.
Not changed, reported: eventRelatedGlm's getGlmContrast (dof = n - nC - nNull) and getr2's
standard errors (n - k) count none of a concatenation's preprocessing -- the high-pass filter
already, a projection one more degree of freedom per run (two after 'None') --, and
Combine/Transform's coherenceToP suggestion of n models corAnal's own detrending of one run, not a
concatenation's.

## Motion Compensation and Average Time Series: the dialogs (2026-11-30)

What the user sees in MATLAB (mrTools as in ~/proj/mrTools):

* **Analysis > Motion Compensation > Full Motion Comp / Within Scans / Between Scans** call
  motionCompGUImrParams: an mrParamsDialog ('Set motionComp parameters') whose last rows are
  `group=scanNum` rows -- include, scanNum, tseriesfiles, descriptions: the dialog shows those of the
  scan in the scan selector -- and whose `crop` row is the push button 'Set crop region' (enabled with
  gradIntensityCorrection, like robust), which runs selectCropRegion on the base scan's first frame.
  **motionCompGUI.m / motionCompGUI.fig** (a figure with a per-scan table and a 'Crop' button) is called
  only by sliceTimeCorrect.m -- Analysis > Motion Compensation > Slice Time Correction (only) -- and
  cannot start: its OpeningFcn reads `params.correctIntensityContrast` (line 156), a field no params
  struct has since gradIntensityCorrection replaced it, and its OutputFcn would leave
  motionCompReconcileParams without gradIntensityCorrection and driftCorrection. It is **not ported**
  (an earlier note here and HANDOFF's candidate 1 took it for the Motion Compensation dialog).
* **Analysis > Average Time Series** calls averageTSeriesGUI: a modal figure (averageTSeriesGUI.fig).

| MATLAB | mrPyTools | Class |
|---|---|---|
| Slice Time Correction (only): motionCompGUI errors at its first lines ("Reference to non-existent field 'correctIntensityContrast'") | the same dialog as Full Motion Comp (motionCompGUImrParams') | Fixed (crash) |
| Full / Within / Between: the `include` list was typed as numbers and the crop as six numbers (the port's old generic dialog) | MATLAB's rows in MATLAB's order: the scan selector with each scan's include box, file name and description (the callbacks of analysis/motioncompgui.py run through the dialog's field callbacks and `mlr.ui.params_set`, so no table of its own); 'Set crop region' and robust greyed until gradIntensityCorrection is ticked. scanNum is rounded (`round=1`; MATLAB's has only minmax). The descriptions shown are MATLAB's: a scan outside params.targetScans reads 'Motion compensation of <group> scan <n>' | As MATLAB (the port's old rows were the deviation) |
| selectCropRegion blocks (waitforbuttonpress, ginput) in the button's callback; its figure, one axes per slice, names each step in the figure's title; questdlg 'Does this look OK?' (Yes / No / Cancel) | plot/cropregion.py: the same steps in one named window ('selectCropRegion'), the step in the window title as MATLAB's. It does not block: the dialog beside it stays usable; OK or Cancel in the dialog closes the picker and keeps the crop the dialog had; closing the picker's window changes nothing. The question is three buttons under the montage (a QMessageBox from a window beside a disabled main window cannot be answered). The montage is one image of tiles scaled one by one (imagesc each; brighten(0.6) of gray), its tiles decimated beyond 2400 pixels (a 256-slice volume would be 65536 wide) and laid out for a 1440 x 900 screen (MATLAB asks the monitor); the first corner and the rectangle are drawn (ginput draws nothing) | Deviation (display) |
| Cancel at 'Does this look OK?' returns `[1 1 1; size(volume)]` ('Crop aborted') | the same | Kept |
| thisSelectCropRegion loads the base scan from a `newView`'s current group (the first group; the view is never deleted) | the group being compensated (the crop is used on that group's scans; the same when it is Raw), no temporary view | Fixed (data: the volume the crop is drawn on; no switch) |
| the interpolation popup lists nearest, linear, cubic, spline | the methods the warps can do now (`average.warp_methods()`, probing warpAffine3): all four since 'cubic' and 'spline' were ported (row above) | As MATLAB |
| averageTSeriesGUI: the port's old dialog typed scanList, shiftList and reverseList | the figure: 'ave group' popup, 'interpolation method', 'base scan', 'Scan' number with '<' '>' and 'Copy', the scan's description, 'include in average', 'shift', 'reverse', OK, Cancel (analysis/averagegui.py; gui/mcdialogs.py AverageTSeriesDialog, modal). Scripts and tests without a GUI keep the typed generic dialog, which answers its defaults; `params` given to the drivers are used exactly as before | As MATLAB |
| shift typed as text that is no number: `round(str2double)` is NaN, stored; circshift fails at the run | the old shift is put back in the box | Fixed (crash) |
| a shift typed or pasted with a typeset minus sign (U+2212, "−4", as text copied from a web page, a PDF or a tutorial's prose holds it): `str2double` gives NaN, stored as above | read as -4 -- in the shift and Scan boxes (analysis/averagegui.py `_str2double`) and in the generic dialog's typed lists. Before (2026-12-08, found by tutorial 6's review) the port put the old shift back: a pasted "−4" averaged the run without its shift, silently | Deviation (a leniency) |
| a script's shiftList with an entry that is no whole number (-4.6), NaN or Inf: circshift errors at the run | refused before the average's group is made or anything computed: ValueError '(averageTSeries) shiftList: -4.6 is no whole number of frames (a scan is shifted by whole frames, as MATLAB's circshift requires)'; the generic dialog's typed list with that warning, nothing run. Before (2026-12-08) the port's np.roll took int() of it: -4.6 averaged with a shift of -4, without a word (and NaN failed after the group was made). `just_get_params` returns the params unchecked, as MATLAB's | Fixed (data error) |
| 'New' in the ave group popup with Cancel in inputdlg: 'New' stays selected and the run makes a group named 'New'; an empty name is appended and fails in newGroup | the group selected before stays; a name already in the list selects that group | Fixed (data: a stray group; crash) |
| OK with no scan included: the run fails at `scanList(1)` | a warning "(averageTSeries) No scans selected to average", nothing run, nothing made (also for a script's empty scanList) | Fixed (crash) |
| the typed generic dialog (no window: a script's `average_tseries(v, scan_list=[3, 4])` without params) -- the port's own; averageTSeriesGUI's OK sets `params.tseriesfiles = handles.tseriesfiles(scanList)`, the listed scans' files, so that averageTSeriesReconcileParams pairs each listed scan with its own shift and reverse | its params named 'any' for tseriesfiles -- averageTSeriesReconcileParams' rule, kept: every scan of the group, shiftList and reverseList one value per scan of the group --, so the reconcile looked the listed scans' entries up by scan number in lists of one per listed scan: averaging scans 3 and 4 raised IndexError (2026-12-08, found by tutorial 6). Now the listed scans' files, as averageTSeriesGUI's OK sets them; a scan number not in the group is refused with a warning before anything runs | Fixed (crash) |
| the Scan box: text that is no number gives scan 1 (`min(max(1, NaN), nScans)`), a number is rounded and kept between 1 and nScans | the same | Kept |
| the figures have no key handler: Return in a number box commits it, Esc does nothing; the window's close button ends the dialog with `[]` | the same (the buttons are not default buttons). OK, '<', '>' and Copy first commit a number typed and not yet committed (MATLAB's edit box commits when another uicontrol is clicked; a macOS button does not take the focus) | As MATLAB |
| averageTSeriesGUI.m:93 prints the params (no semicolon) | not printed | Cosmetic |
| averageTSeriesGUI's figure cannot be resized | the dialog is fixed-size (the layout's size; Qt's SetFixedSize) | As MATLAB |
| selectCropRegion: a click on the green 'First slice' / 'Last slice' text does nothing (gco is the text, whose Tag is empty, so the loop waits for the next click) | the click selects the tile beneath the text (the picker looks at the position only) | Deviation (harmless: one click more or less) |
| First and last slice the same tile: 'Last slice' and 'First slice' are written over each other at the tile's centre | the same (two texts at one place) | As MATLAB |
| motionCompGUImrParams.m:166 keeps the dialog's answers with `mrSetPref('motionCompDefaultParams', mrParams)`, which writes ~/.mrDefaults.mat: the dialog of a later MATLAB session starts from them | kept in memory only (core/prefs.py `set_pref` without `save`, as for importROIPath): the dialog starts from them until the program ends. The values MATLAB saved there are read, as MATLAB reads them (motionCompReconcileParams: also with defaultParams=1, so a script's starting values may be MATLAB's last settings) (added to this table 2026-12-05; tutorial 2 says so) | Deviation (no number changes) |
| the 'crop' row's help text: the region "is used to sample the intensities ... This does not mean that only the crop region will be used for motion comp (the whole volume will be used)" -- but motionComp.m:205-279 passes the crop to estMotionIter3 / estMotionInterp3, whose estMotion3 (estMotion3.m:93-107) takes its derivatives only at the voxels inside it, and motionCompPreprocessing's drift correction averages each frame over it | the same: the help text as MATLAB's, the crop used as MATLAB's code uses it (analysis/registration.py est_motion3). Docs only: tutorial 2 says what the code does -- draw the region around most of the brain (noted 2026-12-05) | As MATLAB (its help text is wrong) |
| the 'robust' row's help text: "Robust contrast estimator ... This applies to gradIntensityCorrection" -- but motionComp.m:205-210 / :277-279 pass `robust` to estMotionIter3 / estMotionInterp3 as their robustFlag (estMotion3.m:150-151: the robust estimate of the motion itself), and motionCompPreprocessing.m:64 calls estFilIntGrad(tseriesMean, 0) without it; the row is `contingent=gradIntensityCorrection`, so it can be changed only while that box is ticked | the same: the help text as MATLAB's, robust used as MATLAB's code uses it (analysis/registration.py). Docs only: tutorial 2 says what it does (noted 2026-12-05) | As MATLAB (its help text is wrong) |

The hooks: `UserInterface.average_gui` (core/ui.py; None without a GUI, then analysis/average.py asks
through `params_dialog`) and its QtUI method (gui/dialogs.py) that shows gui/mcdialogs.py's dialog.
Motion compensation needs none: its dialog is the generic one. Nothing here changes a number an analysis
computes; `motionComp(view, params)` and the other drivers are given params as before.

Checked against the MATLAB sources only (no MATLAB reference run: the dialogs have no numbers to compare,
and selectCropRegion's clicks are GUI): tests/test_motioncompgui.py replays the steps through the
figure's handlers and the dialog's callbacks through core/ui.py's real FieldCallbacks; tests/test_gui.py
(the last tests) drives the Qt views. Click-through list: the report of this change.

## Guard against a second writer of mrSession.mat (2026-11-25)

Not in MATLAB. mrLoadRet keeps the session in memory and saveSession overwrites mrSession.mat
without looking, so with the same session open in MATLAB and in mrPyTools whoever saves last
silently discards what the other added (scans made by averaging, concatenation or motion
compensation, groups, edits). mrPyTools stamps the file when it reads it (open_session) and when
it writes it (size, mtime, SHA-256 and the bytes; io/session.py `SessionStamp`), and before
overwriting it (core/mlr.py `save_session`) checks that it is still that file.

| what | how | where |
|---|---|---|
| a change | the SHA-256 of the file differs, and so does that of its bytes after the 128-byte MAT header (whose text holds the time of writing: the same session saved again is no change); then the decoded content is compared (`content_digest`: numbers by value as float64, text as UTF-8, empty values alike; field order, classes of structs and cells, dimensions kept), so the same session encoded differently is no change -- MATLAB writes text as UTF-8 and integer-valued doubles as small integer types, mrPyTools UTF-16 and doubles, so MATLAB re-saving a file mrPyTools wrote (Save Session, Edit mrSession > OK) changes both hashes. A file only touched is no change. A file at another real path than the one stamped (viewSet homeDir to a directory holding another session, a re-pointed link) is compared as well; a new directory without a session file is written without a question | io/session.py `session_change` |
| its cost | reading and hashing the example session's 383 kB file: 0.4 ms; decoding it and its digest, only when both hashes differ: ~75 ms per version (~155 ms for both; a version's digest is computed once) | |
| when | the session is serialised first (~60 ms for the example session: ~30 ms serialising, ~27 ms compressing, then fsync, into a temporary file beside mrSession.mat), then the file is checked immediately before the new one is renamed into place -- again after a question, which takes the user's time, and once more, quickly, after the content was found equal by decoding. The stamp is built from the bytes written and the temporary file's stat, never by reading the file back after the rename (where another program's save would be taken for mrPyTools' own) | core/mlr.py `save_session`, io/session.py `PendingSessionFile` |
| the question | `mlr.ui.ask_question`: when mrPyTools read or last wrote the file, when it was modified, its sizes, the groups and scans (by file name) in the file that mrPyTools lacks; Overwrite or Cancel (the default). A deleted file: Save or Cancel. A MAT v7.3 (HDF5) file, which mrPyTools cannot read (saveSession.m passes no format: MATLAB's MAT-file preference decides), is named as such, with what to change in MATLAB (the preference, or `save(...,'-v7')`), and the question then does not advise reopening the session | core/mlr.py `save_session` |
| Cancel | raises `SessionChangedError` and writes nothing: the command that saved (viewSet newScan/deleteScan/newGroup/deleteGroup/stimFilename, Edit session/group, File > Save mrSession) stops; its change stays in memory only, and `mlr.unsaved_change` remembers that until a save succeeds. In the window this is a warning in the status bar and the log, not an error dialog (core/ui.py `report_error`: the exception is `declined`). A later save asks again; closing and reopening the session loads the other program's version | core/mlr.py, core/ui.py |
| commands that save as they work | Average, Concatenate and the four motion-compensation commands ask before they compute or write anything (`check_session_file`, naming the command): Cancel runs nothing and records nothing; Overwrite writes at once, so their own saves ask nothing. If the other program saves while they run and a save is then declined: Concatenate takes its unfinished scan out of memory and deletes its file (kept, it would be a scan without concatInfo, perhaps with only some of its runs, which a later save would keep and event-related or GLM analyses would take for one run; since 2026-11-29 after any other error too, and out of mrSession.mat when it was saved there; since 2026-11-30 also the empty group it made, after a declined save out of memory only: section "Concatenate: projectOutMeanVector"); Average and motion compensation keep the new scan in memory with its sidecar (params, transforms), so that a later save keeps a complete scan | analysis/average.py, concat.py, motioncomp.py |
| quitting | with `mlr.unsaved_change` set the window asks before it closes (`confirm_quit`): Overwrite (Save if the file is gone) and quit, Quit without saving (mrPyTools' unsaved groups and scans are lost; time series files it wrote stay in their TSeries folders, unused), or Cancel (the default: the window stays open, untouched). The question lists what is only in mrPyTools and what is only in the file | core/mlr.py `confirm_quit`, gui/mainwindow.py `closeEvent` |
| mrLastView.mat | made to fit the mrSession.mat beside it when that may differ from the session in memory (a declined save; another program's change): the current group and scan, the loaded analyses and the scan remembered per group are mapped onto the file's groups by name and scans by file name, and the analyses of a current group the file lacks are left out, with a warning -- otherwise MATLAB's mrOpenWindow (viewSet curGroup -> mrErrorDlg -> keyboard) and mrPyTools could not open the session. Not written, with a warning, if that file cannot be read (MAT v7.3). Opening a mrLastView.mat that names a group or scan the session lacks (one written by MATLAB while it had more groups, say) shows the nearest group or scan, with a warning, without the scan and analyses saved for the other group; MATLAB stops in mrErrorDlg | core/lastview.py `mr_save_view`, `fit_view_to_groups`, `restore_last_view` |
| no GUI | the default, Cancel: scripts get `SessionChangedError`; `save_session(force=True)` overwrites without asking | core/mlr.py |
| Overwrite | the version the user agreed to overwrite -- its exact bytes -- is kept as `mrSession.overwritten-<yyyymmdd-HHMMSS>.mat`, then the new file is renamed into place; mrSession.mat.bak (replaced at every save) is written after the rename, from the bytes of the file replaced as last checked (a backup that cannot be written is a warning, not a failed save) | io/session.py `keep_overwritten_copy`, `PendingSessionFile` |
| not compared | a session never read from a file: built in memory by a script; mrInit writes its file itself and opening the session stamps it | |
| limits | not a lock: a write by the other program between the last check and the rename (reading and hashing the file, under a millisecond for the example session) goes unnoticed; MATLAB has no guard, so saving in MATLAB after mrPyTools still discards mrPyTools' changes. Not done: noticing a change before saving (reload offers, file watching) | |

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
| Plots > Interrogate Overlay turned off while continuous mode runs: mrInterrogator's end puts back the figure's original mouse callbacks, so continuous mode stops following the pointer while gCMode stays on and its graph window open (and continuousModeEnd later re-installs the interrogator's handlers with the interrogator off) | turning Interrogate Overlay off or on ends continuous mode (its window closes; mainimage.end_mouse_functions); a continuous mode whose mouse functions are gone, or whose window is closed, is started afresh by the next searchForVoxel instead of being taken as running | gui/mainwindow.py, plot/mainimage.py, plot/searchvoxel.py |
| continuous mode draws only when the orientation is 'default' (the panels stay as they were otherwise) | draws for every orientation (the three panels do not depend on it) | plot/searchvoxel.py |
| continuous mode keeps the number and the base2base of the chosen base as they were when the parameters were last set: once bases are deleted or reordered the number names another base, or none, while the panels go on showing the old base's data; base2base is wrong once the main window shows another base | the chosen base is found again by its name whenever the bases or the main window's base change (base2base, data and type recomputed); a base no longer loaded gives MATLAB's 'Could not compute xform to selected base - has base been aligned?' | plot/searchvoxel.py |
| redraws the three panels on every mouse move | redraws when the base voxel under the pointer changes (the dot moves by voxels) | plot/searchvoxel.py |
| dispOverlay: computeOverlay for the current base; image() fails with several overlays showing (a 4-D sum) and with none in the slice (no alphaMap) | computeOverlay for the chosen base; the first overlay; none: the plain slice | plot/searchvoxel.py |
| the dot on a surface (`plot3`) is drawn where it is in 3-D: hidden behind nearer parts of the surface | depth-tested the same way, and drawn half its width (in scene units) toward the viewer along the line of sight through the vertex, so that the surface around the vertex does not cut it; moved to the new line of sight when the surface is turned | gui/imageview.py, plot/mainimage.py toward_viewer |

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
and 30 are drawn a third of that). Continuous mode starts and ends only when the checkbox
changes (continuousModeCallback, the checkbox's own); other edits only update its parameters
(searchForVoxelCallback): so once a click on the main image or closing its window ended it, it
stays ended while the box stays ticked, until the box is unticked and ticked again.

**Edit > Select Plugins** (edit/plugins.py). MATLAB lists the plugin directories it finds and
saves the names ticked in the cellstr preference selectedPlugins (~/.mrDefaults.mat); a view
installs them when it opens. The preference is shared with MATLAB:

| | mrPyTools |
|---|---|
| plugins | Python modules `mrpytools.plugins.<name>` (plugins/registry.py `available_plugins`: help from the module docstring, read without importing it); none ship yet. MATLAB's 'pluginPaths' and PluginAlt directories are MATLAB's: not read |
| Default, GLM_v2 | built in (mrPyTools is mrLoadRet as GLM_v2 modifies it): shown as always on; never added to or removed from the preference |
| other names in the preference | the Python plugin of that name if there is one (a checkbox: unticking it removes the name, so MATLAB's plugin of that name goes too -- one preference, one meaning per name); otherwise shown as a MATLAB plugin not ported and kept, in its place |
| what is written | a 1 x n cellstr of the names (`{}` when none): mlrPlugin brace-indexes the preference, so a char array would break every start of mrLoadRet; it ignores names it has no directory for, so a Python-only plugin is harmless to it (MATLAB's own dialog drops such names when OK'd, as it drops any name it does not list) |
| the selection shown and changed | read again from the file when the dialog opens (core/prefs.py `reread_pref`; MATLAB uses the copy it loaded at start): the names written back are computed from the file's, so a selection MATLAB saved meanwhile is kept, not replaced by the one mrPyTools read at start |
| when | only when the selection changed (MATLAB writes on every OK); then mlrPlugin's restart warning |
| loading | gui/app.py loads the selected Python plugins before it builds the window (a restart is needed, as in MATLAB); one that fails to import is reported in the log and on stderr and left out (MATLAB's eval would stop the start) |

**The preferences file** (core/prefs.py `save_prefs`, used by `set_pref(..., save=True)`, so also
by Edit > Preferences): MATLAB saves its whole in-memory copy (figloc and prefs) whenever it sets a
preference. mrPyTools now reads the file again just before writing and replaces only the named
fields (before, it wrote back the copy it had loaded at start, losing what MATLAB had saved
since); it refuses to write a file holding a value it cannot write back (function handles or
objects, which would become []), and writes uncompressed, as MATLAB's `save ... -V6`. MATLAB's
`save` rewrites the file in place, so a read at that moment may parse with only the header, or
figloc without prefs, and writing back would leave only the changed preference: a read that
fails or gives no prefs struct with more than 5 fields (saveMrDefaults.m:36-39 never writes
fewer) is tried again after 0.25 s, and if that read is no better the save is refused
(PrefsFileError, nothing written). The one exception: a file that stays byte for byte the same
between the two reads and holds a smaller prefs struct is accepted -- MATLAB never writes one,
mrPyTools does when there is no file yet (it writes just the preferences saved), and refusing it
would refuse mrPyTools' own file for good.

**Edit > Scan** (edit/scans.py): Add Scan, Copy scan(s)... and Paste Scan as GLM_v2 changes them,
Delete Scan (deleteScans), Link Stimfile, Unlink Stimfile. Dicom Info, View in mlrVol and Edit
Stimfile stay placeholders.

| MATLAB | mrPyTools |
|---|---|
| Copy scan(s)... cancelled: `MLR.clipboard = scan` with `scan = []` empties the clipboard | the clipboard is left as it was |
| Paste Scan / Add Scan name new files tseries-<yymmdd / mmddyy>-<HHMMSS>: two within one second get the same name -- copyNiftiFile then asks to overwrite, and Yes leaves both scans pointing at the second one's data (Add Scan's cbiWriteNifti overwrites without asking) | the time moves on by a second while a file of that stem with a NIfTI or .mat extension exists (io/tseries.py `new_tseries_name`, which saveNewTSeries' array path -- averaging, concatenation, motion compensation -- uses too) |
| Delete Scan: deleteScans finds each scan again by its file name (`viewGet(v,'scanNum',file)` without a group: in every group) and deletes the first match's number in the current group -- another scan when an earlier group has a scan of that file name under another number, or when two scans of the group share the file (Add Scan of a file already in the TSeries directory makes such twins): the first twin goes, whichever was chosen, and the one left has the other's description, frames and stimfile | the chosen numbers are deleted, highest first, so that the numbers of the scans still to go do not move (no lookup); its 'Scan for file ... deleted.' lines come in that order |
| Delete Scan leaves the scan's auxParams (stimfile link, dicomInfo, ...) behind, shifting every later scan's ("Fixed on purpose" at the top) | they go with the scan (`delete_scans(..., fix_aux_params=False)`: MATLAB's) |
| Link Stimfile / Unlink Stimfile in a group with no scans: viewSet stimfilename sets nothing but saves mrSession.mat, and nothing is said | refused with a message; no file asked for, nothing saved |
| Add Scan's Edit Group dialog (editGroupGUI) shows a [] description, junk frames or frames value empty and leaves it [] unless edited | shown as '', 0 and total - junk, and left [] unless edited: only what the dialog changed is written (before, a [] description was written back as the text 'None', and an empty number raised after the scan had been added and saved); an empty totalFrames leaves the frames unbounded |
| `strcmp(dir, tseriesDir)` / `strcmp(dir, etcDir)`: the same directory spelled another way (a symbolic link) is another directory (Add Scan copies the file, Link Stimfile refuses it) | compared as directories |
| messages in the command window only | also a status-bar line ('Pasted 1 scan: ...'); MATLAB's disp messages go to the log |

Kept: pasted scans keep the copied scan's description, junk frames, frames and original file
and group, take header, voxel size, frames and frame period from the copied file, and lose its
stimfile link (viewSet newScan gives a new scan empty auxParams); Add Scan's mmddyy (where
saveNewTSeries has yymmdd) and its Edit Group dialog; Delete Scan leaves the files (mrCleanDir
removes them); a single scan is copied without asking. saveNewTSeries with a file name
(io/tseries.py `save_new_tseries_file`, which `save_new_tseries` now calls for a path: before,
it copied the file under the source's own name, where viewSet newScan could not find it) copies
it with copyNiftiFile under scanParams.fileName, or links it (makeLink 1: a symbolic link made
relative to the TSeries directory when possible, as linkFile; 2: a hard link); when the copy does
not happen (a missing partner file, or No to overwriting) no scan is added and no name returned
(MATLAB returns the name).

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

## GLM_v2 analysis: design, HRFs and statistics (2026-11-28)

The computational core of Plugin/GLM_v2/newGlmAnalysis is analysis/glmv2/ (API only until the
driver, glmAnalysis's prepare / compute / install, is written on it): hrf.py (hrfDoubleGamma with
getModelHrf and dispModelHRF, hrfBoxcar, hrfDeconvolution, their dialogs, `feval_hrf`,
`HRF_MODELS`), design.py (makeDesignMatrix, stimCell2Mat, testDesignMatrix, makeContrastNames,
computeNormalEquations, convertOldGlmParams), statistics.py (getGlmStatistics' ordinary least
squares path with T2p / F2p, and the noise model of a concatenation's preprocessing:
`preprocessing_noise_model`, `noise_model_statistics`), adjust.py (transformStatistic:
convertStatistic, fdrAdjust, linearStepUpFdr; fweAdjust; estimateNumberTrueH0), estimates.py
(getEstimates), numerics.py (mrTools' mrDownsample; MATLAB's rem, rank, pinv, inv, mldivide /
mrdivide with MATLAB's tolerances and choices). Line by line, MATLAB's code layout kept (slices,
rows of y, the 60-voxel chunks of the F-tests, the bootstrap loop's single pass) so that the
parts not ported yet slot in where MATLAB has them; compute-stage safe (no mlr, view_get, prefs or
Qt when the `disp` / `warn` callables and getGlmStatistics' `precision` are passed). Asking for a
part not ported -- covCorrection with a method other than 'none', spatialSmoothing, the
saturation (nonLinearityCorrection with hrfDoubleGamma, the model that reports maxModelHrf --
also when params.hrfParams, as the dialogs leave them, does not hold it yet: glmAnalysis.m:325
puts the model's params there before the design), bootstrapTests / bootstrapFweAdjustment /
bootstrapIntervals, TFCE, hrfFslFlobs -- raises NotImplementedError naming the option ("... not
ported yet"). (MATLAB's own permutation tests error: computeRandP is undefined.) analysis/
stimvol.py's get_stimvol takes the scan params' GLM_v2 timing fields (supersamplingMode,
stimDurationMode, stimDuration, the supersampling factors) for the stimfile types ported (mgl,
stimvol): getStimvol.m:133-342 with its messages.

Validated against MATLAB's own analysis in the 7T session (tests/test_glmv2_statistics.py,
read in pieces from Concatenation/erAnal/erAnal.mat, which eventRelated made): GLM_v2's
hrfDeconvolution design for its stimulus volumes (25 s at 1.5 s: 17 lags per condition, the
concatenation's hipass filter applied) is MATLAB's eventRelated design matrix to 5.6e-16, and
getGlmStatistics' estimates and r2 on a 12 x 8 x 2 box are MATLAB's to within half an ulp of the
single precision MATLAB stored them in; with MATLAB's degrees of freedom the standard errors
differ by sqrt((n-p)/(n-p-1)) exactly (getr2 divides by n-p, getGlmStatistics by n-p-1), with the
effective ones (the default, below) by the sandwich's diagonal over trace(RV), exactly. Synthetic
data check the estimates, s2, r2, contrasts, T-tests (all three sides) and F-tests against least
squares and nested models computed independently and the p values against exact finite series
in 60-digit decimals (1e-9); the effective statistics against their definitions on a synthetic
concatenation filtered by concatTSeries' code, the noise model against the full matrices and
against concatTSeries' processing of noise; literal transcriptions of the MATLAB code check
mrDownsample, getModelHrf, stimCell2Mat, makeDesignMatrix, getStimvol's GLM_v2 branches
(tests/test_stimvol.py) and every FDR / FWE / true-nulls method. tools/glmv2_null_simulation.py
(numbers below; tests/test_glmv2_statistics.py runs it with 20,000 voxels) simulates the
false-positive rates on the 7T session's own design and preprocessing. validation/glmv2_check.m
runs glmAnalysis end to end for 14 configurations; tests/test_glmv2_reference.py compares the
HRFs, the stimulus volumes and durations, the design, the statistics and every overlay's values,
and getEstimates, with the fixes below switched to MATLAB's behaviour (it skips until
reference_glmv2.mat is made). (Since 2026-12-06 the port's default design is also detrended like
the data, section "The model detrended like the data": these comparisons, and the deconvolution
design's agreement with eventRelated's above, use MATLAB's makeDesignMatrix, `fix_detrend=False`;
tools/glmv2_null_simulation.py keeps MATLAB's designs, with which its rates below were made.)

| MATLAB behaviour | mrPyTools | where |
|---|---|---|
| FIX (statistic; the user's decision, 2026-11-28): getGlmStatistics tests with rdf = n - p - 1, s2 = RSS/rdf and the covariance s2 (X'X)^-1, as if the residuals were white -- the "-1" for the mean it removes ("SHOULD BE nFrames-size(scm,2)", getGlmStatistics.m:172: the comment is wrong, the -1 right for white noise). But each run of a concatenation was detrended, high-pass filtered and divided by its mean by concatTSeries, which removes ~9 degrees of freedom per run: on the 7T session (10 runs of 168 frames, 0.01 Hz) trace(RV) is 1583.5 for n - p - 1 = 1675 (canonical HRF, 4 EVs) and 1520.2 for 1611 (25 s deconvolution, 68 columns), so s2 is 5.5% too small, while the design's own high-pass makes (X'X)^-1 1.5-5.4% too large. Null simulation (tools/glmv2_null_simulation.py: white noise through concatTSeries' processing, the session's design, 200,000 voxels, binomial s.e. 0.049% / 0.022% / 0.007% at p < .05 / .01 / .001): the canonical T-tests reject 5.19-5.40% / 1.02-1.13% / 0.104-0.126%, its F-tests 5.35-5.50% / 1.08-1.14% / 0.117-0.124%; the deconvolution's single-lag T-tests 5.21-5.41% at .05, its 17-row F-tests 6.83-6.86% / 1.51-1.54% / 0.16-0.19%, 34 rows 7.62% / 1.84% / 0.23%, 68 rows 8.80% / 2.11% / 0.29% (mean(s2) = 0.945 sigma^2) | the noise white before the preprocessing (`rdf_mode='effective'`, the default): residual covariance sigma^2 R V R with V = K K', K the linear part of each run's preprocessing, built from concatInfo with concatTSeries' own filter code (`preprocessing_noise_model`: eventRelatedHighpass's or the detrend alone, a projected mean vector, the division by the mean -- percentSignal, which concatInfo does not keep: `percent_signal=` from the scan's params, default 1); s2 = RSS/trace(RV) (unbiased), the estimates' covariance s2 (X'X)^-1 X'VX (X'X)^-1 (the OLS sandwich, exact for any V) in T and F -- an F-test's numerator the Wald form with it, exactly chi2 of its rows --, Satterthwaite's rdf = trace(RV)^2/trace(RVRV) (1593.1 and 1529.6 here) for the t and F distributions. Same simulation: every test 4.88-5.08% / 0.94-1.04% / 0.090-0.117% (deconvolution F-tests 4.96-5.04%), mean(s2) = 1.000 sigma^2; another seed, 300,000 voxels, canonical: 4.97-5.01% / 0.99-1.02% / 0.097-0.108%. d.rdf is the effective rdf, d.s2 RSS/trace(RV), d.noiseModel (traceRV, traceRVRV, betaCovariance, rdfMatlab, percentSignal, filterType) the model's numbers, which getEstimates uses for its standard errors (betaSte, hdrSte, contrast*Ste: sqrt(s2 diag(c Sigma c')); MATLAB-made analyses have no noiseModel and get (X'X)^-1). A scan without filtering information (not a concatenation; also a concatenation the model cannot fit, after a warning) has V = getGlmStatistics' mean removal, for which these are exactly n - p - 1 and (X'X)^-1: MATLAB's numbers bit for bit. `get_glm_statistics(..., rdf_mode='matlab')` reproduces MATLAB for every scan | statistics.py, estimates.py |
| FIX (statistic): in 'Or' mode with more than one HRF component tested, every contrast becomes an F-test of as many numerator degrees of freedom as components, and the "T (...)" statistic overlay holds sqrt(F) (getGlmStatistics.m:962) -- not t-distributed, so it does not mean what a T means (its p values, from F, are right). Simulated, 20,000 null voxels, 120 frames: with 2 components (hrfDoubleGamma with its derivative, 115 df) 2.2% of the voxels exceed the two-sided 5% t value 1.98 (theory P(F(2,115) > 1.98^2) = 2.25%); with 8 (a 12 s deconvolution) 0.035% (0.044%), median sqrt(F) 0.96. A "T = 2" read off the overlay is p = 0.05 to a scientist, p = 0.02 or 1e-5 in fact | the T with the F-test's two-sided p (`t_equivalent_of_f`: F's upper tail without cancellation, then the t quantile by Newton's method on specfun's t tail, each value iterated until its step is below 1e-12 relative -- 3 tail evaluations per value at rdf ~1600, 6 at ~100 -- accurate to ~1e-12 or better; finite down to p = 2.2e-308): 4.8% / 5.3% of the null voxels above 1.98, and the overlay's T and P agree. Names, colour ranges and the P/Z overlays unchanged. `get_glm_statistics(..., or_t_statistic='sqrtF')` reproduces MATLAB | statistics.py |
| FIX (plot numbers): getEstimates reshapes the contrast standard errors computed from s2 twice (getEstimates.m:199 and 208): with componentsCombination 'Or', two or more components and two or more contrasts the second reshape interleaves them -- contrast 1 gets contrast 2's standard errors (2 contrasts x 2 components: the error bars of [c1k1 c2k1 c1k2 c2k2] become [c1k1 c1k2 c2k1 c2k2] read row-wise). 'Or' is the statistics dialog's default; glmPlot draws these error bars on the contrast estimates | reshaped once (checked against the standard errors computed per contrast and component); `get_estimates(..., fix_contrast_ste_order=False)` reproduces MATLAB | estimates.py |
| FIX (statistic): fdrAdjust 'Multiple-stage Step-up' returns a corrected p, not an adjusted p: the raw p of the hypotheses its procedure rejects at level trueNullsEstimationThreshold, 1 for the others ("the adjustment procedure seems a bit complicated... so I'll leave it for now"), and when every hypothesis passes the last is set to 1 as well -- the "FDR-adjusted P" overlay thresholded at another level does not give that level's rejections, and it hangs on a threshold the overlay does not show | the adjusted p of the same procedure (Benjamini, Krieger & Yekutieli 2006, definition 7's step-up within step-down: reject H(1..k), k = max{i : for all j <= i some l >= j has p(l) <= q l/(m+1-j(1-q))}): each voxel's smallest level of rejection, min(1, max over j <= i of (m+1-j)/(max over l >= j of l/p(l) - j)), O(m); checked against the procedure on grids of q (the same rejections wherever q is not within rounding of a threshold). Benjamini-Hochberg's ten example p at .05: MATLAB's map and the adjusted p reject the same two. `fdr_adjust(..., multistage_step_up='matlab')` (also transform_statistic's) gives MATLAB's map | adjust.py |
| FIX (data): stimCell2Mat applies the durations to the concatenated onsets before splitting them by run (stimCell2Mat.m:17-31, then 45-50), so an event near the end of a run spills into the next run's first samples: `stimCell2Mat({[10 167]}, {[3 3]}, [1 168; 169 336])` stimulates sample 169, the second run's first frame (durations of several frames: 'Set value', 'Block' is cut at the run's end already) | each event clipped to its own run (that of its floored onset); `stim_cell2mat(..., fix_run_spill=False)` (also make_design_matrix's) reproduces MATLAB | design.py |
| FIX (crash): stimCell2Mat clamps floored non-integer onsets to `runTransitions(iRun,:)` although they are run-relative (stimCell2Mat.m:58-59): every onset of a later run lands on that run's absolute first sample, past the end of its matrix, and the copy into the whole matrix errors (the first run is unaffected) | clamped to [1, run length]; `stim_cell2mat(..., fix_rounding_clamp=False)` (also make_design_matrix's) reproduces MATLAB's error | design.py |
| FIX (crash): fdrAdjust 'Adaptive Step-up' with trueNullsEstimationMethod 'Lowest Slope' when the slope estimates never increase (every test very significant): estimateNumberTrueH0 returns [] and `p*...*[]` errors | the number of tests (no adaptation), as fweAdjust does with an empty estimate; `fdr_adjust(..., fix_empty_estimate=False)` raises MATLAB's error | adjust.py |
| FIX (crash): fdrAdjust 'Multiple-stage Step-up' of a test whose p map has no non-NaN value: `correctedP(0:end) = 1` errors and aborts the analysis | the NaN map, in both modes | adjust.py |
| Crashes avoided where MATLAB errors on params it never gets from its dialogs: getGlmStatistics reading params.spatialSmoothing / TFCE without a default, using params.numberContrasts (not its own count) for the 'Or' conversion, getEstimates' betaSte undefined without s2 and with mismatching ehdrste, makeDesignMatrix with fewer hipassfilter cells than runs | missing switches are off; the count of the contrasts given; NaN standard errors; no filter for that run | statistics.py, estimates.py, design.py |
| Kept: p = 1 - cdf in double, floored at 1e-16 (T2p / F2p), and Z = norminv(1-p) with negative Z set to 0 (convertStatistic) -- p is quantized near 1e-16 and Z capped at 8.2095 | as MATLAB, unlike PtoZ (Combine/Transform, -norminv(p)): here p >= 1e-16 always (no infinities), the cap is documented in the advanced dialog's help, and glmAnalysis sets the Z overlays' range and clip to norminv(1-1e-16) = 8.2095 -- a Z without MATLAB's rounding of 1-p would reach 8.2221 and fall outside the clip, hiding the strongest voxels | statistics.py, adjust.py |
| Kept, checked by simulation: every FDR method ('Step-up', 'Adaptive Step-up', 'Two-stage Step-up', 'Multiple-stage Step-down' / 'Step-up'), every FWE method and true-nulls estimate, independent tests, m = 2000, 300-3000 replications: FDR / FWER at or below 0.05 within the Monte-Carlo error in every scenario (the default overlay's 'Adaptive Step-up' with 'Least Squares': 0.0482 +- 0.0017, 0.0495 +- 0.0004, 0.0486 +- 0.0002 with 5%, 10% and 30% alternatives). 'Two-stage Step-up' adjusts its second stage at q, not Benjamini-Krieger-Yekutieli's q/(1+q): its simulated FDR stays below q (0.046-0.048) | as MATLAB | adjust.py |
| Kept (visible quirks): hrfDoubleGamma rebuilds its params from the dialog before getModelHrf, so a `tmax` or `shift` field never applies (get_model_hrf honours them when called directly; a shift drops one sample fewer than shift/0.05: `modelHrf(ceil(shift/dt):end)`); with empty EV components d.ehdr becomes double whatever the precision (`nan(...)`); getEstimates sets estimates exactly 0 to NaN; in 'Or' mode d.mdf loses the contrasts' entries only with outputStatistic; makeContrastNames names an all-zero contrast 'Averag)'; the HRF parameters' paramInfo is kept (its callback a function handle, written as []); 'Multiple-stage Step-up' and 'Step-down' ignore fdrAssumption; getStimvol in 'Automatic' mode replaces a duration that is not a multiple of the frame period by tr*rem(duration, tr) (getStimvol.m:181: 2.4 s at 1.5 s becomes 1.35 s, one frame) and says "rounding stimDuration to ... sec" -- the dialogs round the duration to a multiple first (and MATLAB's rem takes a quotient within rounding of an integer as exact: 3 frames of 0.7 s stay 2.1 s), so only scripts reach it | as MATLAB | hrf.py, statistics.py, estimates.py, design.py, adjust.py, analysis/stimvol.py |
| `[params] = hrfDoubleGamma(...)` with one output returns before getModelHrf, so no maxModelHrf (glmAnalysisGUI's call) | `nargout=1` (keyword of the three models and feval_hrf) returns (params, None) | hrf.py |
| hrfDoubleGamma resets and closes its global figure (the Display HRF button's) also with defaultParams -- harmless in MATLAB's single thread | only when its dialog runs: glmAnalysis' call with defaultParams runs in the compute stage's worker thread and would forget or close the figure of a dialog open in the GUI | hrf.py |
| getGlmStatistics' alloc asks (askuser) when the bytes held pass the maxBlocksize preference -- at every allocation after that | only through an `ask(question) -> bool` callable with `max_blocksize` (None: no question; a compute stage cannot ask, so its prepare stage should check the size) | statistics.py |
| gampdf (Statistics Toolbox; for a shape >= 1 it may go through poisspdf's saddle-point form) | analysis/glm.py's gampdf, which MATLAB's hrfDiffGamma shares (validated there to 4.7e-16); a negative shape gives NaN, 0 gives 0 (NaN at t = 0), as MATLAB | hrf.py |
| mldivide of X'X (symmetric with a positive diagonal: MATLAB factorizes by Cholesky), mrdivide of the F-tests' small matrices, rank and pinv with MATLAB's tolerances (max(size)*eps(max(s)), numpy's are larger), X'X made exactly symmetric (MATLAB's syrk); the derivative's orthogonalization coefficient `d/h` as (d.h)/(h.h) (MATLAB solves it by QR) | the same algorithms; the last bits differ with the BLAS / LAPACK / FFT libraries (1e-15 relative: the design matrices agree to 5.6e-16, the estimates to the single precision MATLAB stores) | numerics.py, design.py |
| Single precision (the defaultPrecision preference, or getNumSlicesAtATime): MATLAB computes the products with single data in single and the adjustments of single p maps in single | the data products in single as well (double matrices cast to single); the F-tests' small solves and the FDR / FWE adjustments in double, stored in single -- within an ulp of single | statistics.py, adjust.py |
| Hommel's adjustment (fweAdjust.m's quadratic loop) and 'Multiple-stage Step-up''s stopping index (a quadratic while loop) | combine/functions.py's O(n log n) Hommel, equal to the loop bit for bit; the stopping index (MATLAB's map) by bisection on each p's first passing step with the same floating-point thresholds, exactly the loop's (checked against it, ties included) | adjust.py |
| getStimvol takes the scan params' GLM_v2 fields (supersamplingMode, stimDurationMode, the supersampling factors): for mgl stimfiles supersampling 1, durations max(1,round(stimDuration/tr)) ('Set value'; 'From file' and no mode: one frame), 'Block' durations to the next event of any type in the run (the last to the run's end), as doubles | the same (analysis/stimvol.py get_stimvol, MATLAB's round for halves), with MATLAB's messages ("off TR stim onset is not supported...", "Stim duration from files not supported...", "rounding stimDuration to %f sec"); its first version made 'Set value' durations int64 -- doubles now. Checked against getStimvol.m written out (tests/test_stimvol.py, on synthetic and the 7T session's stimfiles) and, through glmv2_check.m's runs, against MATLAB | analysis/stimvol.py |

## GLM_v2 analysis: dialogs (2026-11-28)

newGlmAnalysis/glmAnalysisGUI.m, getGlmScanParamsGUI.m (with tryPreProcess),
getGlmEVParamsGUI.m (with convertStimToEVmatrix and plotExperimentalDesign, the design dialog's
Show Design button), getGlmTestParamsGUI.m and getGlmAdvancedStatisticParamsGUI.m are
analysis/glmv2/dialogs.py, line by line (`glm_analysis_gui(v, params, group_name=, scan_list=,
default_params=)` and one function per dialog); plotStims.m (with plotFrame) and mrUtilities'
randomColors are analysis/glmv2/plotstims.py. API only until the driver (glmAnalysis) and its
menu item are registered. The dialogs talk through `mlr.ui` and turn each answer into the struct
MATLAB's own mrParamsDialog returns -- core/paramsinfo.py now has mrParamsParse, mrParamsDefault,
mrParamsGet, mrParamsCopyFields and mrParamsRemoveField (`mr_params_*`): contingent fields whose
control is off are `[]`, numbers are read back from the text MATLAB shows (6 decimals), a string
array's empty fields are dropped -- and combine them with mrParamsCopyFields, so the params carry
MATLAB's `paramInfo` (the fields and their entries as MATLAB's params have them -- the paramsInfo
as given, for a dialog's answer as for mrParamsDefault; a saved analysis' params round-trip). The
parameter dialog (gui/paramsdialog.py) gained the rows these dialogs need:
string arrays (a text field per string: EVnames), arrays of any shape (a grid of fields:
the contrasts matrix, the restriction matrices; one wider than the maxArrayWidthForParamsDialog
preference (25) or taller than maxArrayHeightForParamsDialog (50) is the uneditable text 'Array
too large to display' and answers with the array given, as MATLAB's), 'editable=0' for both (text
instead of fields; a field shown as text stays so when the row it is contingent on turns on --
mrInit's group dialog), 'enable=0' (greyed; mrParamsGet's `[]`), 'incdecType=plusMinus' ('+' above
'−' at a field's right; each field of an array has its own buttons, greyed when a step would leave
'minmax', MATLAB's enableArrows; a field holding no number is not stepped), popups contingent on
another popup that switch their entries with it (phaseNum by taskNum: they start on the list of
the control's value with its first entry -- the stored phase -- selected, and a list left keeps
its choice on top for when its value comes back, as MATLAB's buttonHandler does), cells of
numbers as popups (the dialog answers the entry's text, mrParamsGet the number); a dialog taller
than the screen scrolls.
Validation: validation/glmv2_check.m records every glmAnalysisGUI call (ref.defaultParams) and the
params of its runs; tests/test_glmv2_params_reference.py compares every field, the warnings and a
Recompute of each stored analysis' params; tests/test_glmv2_dialogs.py drives the dialogs with
scripted answers on the 7T session.

| MATLAB behaviour | mrPyTools | where |
|---|---|---|
| Back and cancel: Cancel in a dialog goes back one step, the window's close button abandons the analysis (mrParamsDialog's `[]` vs `zeros(0,1)`, selectInList's buttondlg `0 x 0` vs `0 x 1`) | the same: the dialog notes how it ended (core/paramsinfo.py `last_dialog_end`, set by gui/paramsdialog.py and by QtUI's select_from_list, the scan list); a sub-dialog returns None for Cancel and `dialogs.CLOSED` for the close button. OK in the scan list with no scan chosen goes back, as MATLAB's empty 1 x 0 answer does | analysis/glmv2/dialogs.py, gui/paramsdialog.py, gui/dialogs.py |
| Increasing numberEVs in 'Set design parameters': getGlmEVParamsGUI.m:121 loops from `size(params.EVnames)+1` -- a vector; MATLAB before R2025a took its first element (2) and blanked every EV name but the first; R2025a and later stop with "Colon operands must be real scalars" | FIX: the new EVs get empty names, the others keep theirs | dialogs.py get_glm_ev_params_gui |
| With defaultParams (scripts, glmAnalysis's defaultParams) a check that fails makes MATLAB ask the same mrParamsDefault answer again -- for ever: glmAnalysisGUI.m:155-159's checks, and every "go back" (a failed check of the test dialog -- a one-sided T-test with 'Or' on several components, a restriction matrix whose contrasts are not orthogonal -- returns `[]`, glmAnalysisGUI goes back to the design dialog, which gives the same answer, and so on); also getGlmAdvancedStatisticParamsGUI when its menu is not shown and its checks fail | FIX: glmAnalysisGUI returns None (cancelled) after the warning; the advanced menu not shown goes back to the statistics menu, where it can be asked for. Without a GUI (UserInterface answers every dialog with its defaults) the same. Raising instead was considered (2026-11-28 review) and not taken: None after a warning is what glmAnalysisGUI returns for its other bad input (no stimfile, scans with different frame periods), the driver stops on it, and tests/test_glmv2_params_reference.py compares it with MATLAB's refusals; what cannot be computed (an option not ported, next row) raises | dialogs.py |
| The options not ported (covCorrection, spatialSmoothing > 0, nonLinearityCorrection, hrfFslFlobs, bootstrap and permutation tests, resample-based FWE adjustments, bootstrapIntervals, TFCE) | their fields and rows are MATLAB's; choosing one warns "... is not ported yet" and shows the dialog again with it reset (hrfFslFlobs back to the model before), as MATLAB's own checks bring a dialog back -- the advanced statistics menu too when the statistics menu did not ask for it (params that ask for bootstrap tests with showAdvancedStatisticMenu off, a Recompute of a MATLAB analysis: the reset is always seen, never done behind the user's back); wherever no dialog can show the reset -- script mode (defaultParams, also once glmAnalysisGUI turns it on for a design without contrasts or F-tests, glmAnalysisGUI.m:280), or no GUI -- params that ask for one raise NotImplementedError: resetting would compute another analysis | dialogs.py `NOT_PORTED` |
| An EV name left empty before the last one: mrParamsGet leaves `[]` in the cell and the next check (`sort`) errors; an empty EV (no stimulus feeds it) beyond the names left errors indexing EVnames | "Please enter a name for all the EVs" and the dialog again; the message names it '' | dialogs.py |
| mrParamsRemoveField of tseriesFile errors when the params have no paramInfo | the field is removed | core/paramsinfo.py |
| getStimvol with the scan params' GLM_v2 timing fields (supersamplingMode, stimDurationMode, the supersampling factors) | analysis/stimvol.py's get_stimvol takes them (the dialogs call it directly; `dialogs._get_stimvol` is kept as an alias for plot/roiconfidence.py): 'Event-related', 'Block' and 'Set value' durations; 'From file' is offered only for eventtimes stimfiles, which are not ported (NotImplementedError), and design supersampling above 1 is refused for mgl and stimvol files as MATLAB refuses it | analysis/stimvol.py, dialogs.py |
| eventRelatedPreProcess runs a MATLAB function named by the preprocess string | cannot: NotImplementedError (the preprocess field's own check, tryPreProcess, warns); 'stimvolShift=n' and 'tr=x' are ported | dialogs.py event_related_pre_process |
| selectInList has no no-GUI branch | without a GUI the scan list answers with the scans it preselects | dialogs.py `_select_scans` |
| plotExperimentalDesign draws filled patches (diagonal stripes for simultaneous stimuli), rotated column labels and axes resized to each scan's duration | two FigureSpecs, 'plotExperimentalDesign' and 'plotDesignMatrix' (show_figure, new windows) with the same patches -- a 'fill' Trace per EV, plotFrame's polygons without edges -- and the column labels turned 45 degrees under the axes (not clipped, as MATLAB's text); MATLAB's layout (getSubplotPosition's `[7 1]`, getGlmEVParamsGUI.m:385, :395, :399): each scan's design axes in the left seven eighths of the width and their legend -- a filled box per EV, then plotStims' dotted 'Run Transitions' -- in a panel of its own in the eighth right of them (plotstims.py `stims_legend_panel`; it was inside the axes, over the boxes); the design matrix' axes in the top seven rows of eight, their ticks' own labels blank (`set(...,'XTickLabel','')`; the port showed '1', '2', ... under the rotated labels, which had only the axis' band to hang into), the eighth row left for the labels, the run transitions' dashed red legend ('--r', it was solid) in that row under the last scan's column (MATLAB: below the colour bar); an axes shortened for a shorter scan by a grid of eighths cut in three (MATLAB shortens it continuously from its left edge) | analysis/glmv2/plotstims.py, dialogs.py `plot_experimental_design`, `design_matrix_panel` |
| plotExperimentalDesign's legend names the EVs drawn with `legendStrings = EVnames(h>0)` (getGlmEVParamsGUI.m:388), h plotStims' handles: in R2025b graphics handles are objects, and the same expression in glmPlot's time-series figure (glmPlot.m:560) selected **no** EV in MATLAB's own run (validation/glmv2_check.m section F, 2026-11-29: its legend held only 'Actual Time Series', 'Model Time Series' and 'Run transitions'), so MATLAB's Show Design legend presumably shows only 'Run Transitions' (inferred from glmPlot's identical line; Show Design itself was not recorded) | FIX (visible, the legend identifies the colours): the legend names every EV drawn, as the code means (plotstims.py `drawn`, MATLAB's `hStims > 0` on numbers); not reproduced (plot_experimental_design has no `matlab` switch; glmPlot's `matlab=True` reproduces its own case) | dialogs.py `plot_experimental_design` |
| mrParamsDialog shows a number that is not an integer with '%.6f' and spreads a long dialog over several columns | numeric fields keep the dialog's '%.6g' (mrParamsGet's values are read back as MATLAB's, 6 decimals); a number field -- a lone one or one of an array -- puts the old value back when the new one leaves minmax by more than 1e-11, as MATLAB's buttonHandler (mrParamsDialog.m:575-597; until 2026-11-29 a lone field clamped: Return in mrPrint's upSampleFactor, whose default 0 is below its minmax [1 inf], made it 1, and -1 in roiLineWidth made 0); a tall dialog scrolls | gui/paramsdialog.py |
| paramInfo keeps the callbacks' function handles and, for the preprocess field, the loadScan `d` with all the stimfiles | function handles are placeholders written as `[]`; no `d`. As in MATLAB a dialog's answer keeps the paramsInfo as given (mrParamsDialog.m:482 returns `mrParamsGet(vars)` of its own argument), and a field's callback gets mrParamsParse's entries (`mrParamsGet(gParams.vars)`: `mr_params_get(..., parsed_info=True)`) | core/paramsinfo.py stored_params_info, mr_params_get |
| FIX (data): mrParamsDefault takes a contingent popup's first entry from its *first* list (mrParamsDefault.m:55-58, `varinfo.value{1}`): getGlmScanParamsGUI puts the stored phase on top of the stored task's list, so a script recomputing (defaultParams) an analysis of task 2, phase 2 gets phaseNum 1 and analyses another phase -- the dialog, answered as it opens, gives phase 2 | the first entry of the list of the control's default, as the dialog; `mr_params_default(..., fix_contingent_popups=False)` reproduces MATLAB; glmAnalysisGUI's `fix_contingent_popups=False` (glmAnalysis' `matlab=True`) passes it to every dialog | core/paramsinfo.py mr_params_default |
| mrParamsParse prints its message for an array too large to display at every parse (and appends it to the description) | appended to the description (the row's tooltip), not printed | core/paramsinfo.py |
| Kept (visible quirks): 'covariance estimation ROI mask None is not loaded' when a stored mask 'None' meets a view without ROIs; the scans that take the first scan's parameters get the description 'GLM analysis of CConcatenation: 2' (description(1:groupNameLoc(1)) keeps the group name's first letter) and their bare description as `scan`; projectOutGlobalComponent's default is highpassDesign's; the frame-period check between scans reads the current group; Show Design's titles are the current group's scan descriptions; a design without contrasts or F-tests turns defaultParams on for the rest of glmAnalysisGUI (glmAnalysisGUI.m:280); getGlmScanParamsGUI.m:219's `if a && b any(...)` tests `a && b` only (covCorrection with a subset box: not reachable, covCorrection is refused) | as MATLAB | dialogs.py |
| (Python only: MATLAB has no lists) getGlmTestParamsGUI.m:19-22 replaces contrasts that are not numeric -- eventRelatedGlm's text 'None' / 'All', which convertOldGlmParams brings -- by eye(numberContrasts, numberEVs) | a script's contrasts given as Python lists or tuples of numbers (one row, or rows of equal length) are taken as that matrix, as an array is (and, since 2026-12-06, the cells an analysis the port saved from such lists holds -- contrasts a cell of rows, restrictions a cell in a cell -- are read as their matrices, so that its Recompute keeps them); until 2026-12-06 they failed the isnumeric test and were replaced by eye without a word (`glm_analysis(v, {"contrasts": [[-1, 0, 1]]}, just_get_params=True, default_params=True)` tested the first EV alone; a fourth row became zeros and was discarded). Text and ragged rows keep MATLAB's rule (with a warning in script mode since 2026-12-06: next row). Found while writing tutorial 5, whose script gives its contrasts as lists | dialogs.py `_numeric_sequence_as_matrix` |
| MATLAB's rules for given statistics values that do not fit replace them without a word (in its dialog the change is seen; with defaultParams, a script, it is not): contrasts that are not numeric (text, ragged rows) or have another number of columns than EVs become eye(numberContrasts, numberEVs) (getGlmTestParamsGUI.m:19-22); restrictions whose number differs from numberFtests, or whose first matrix has another number of columns than EVs, become numberFtests empty matrices (:40-46), which are then discarded -- restrictions given without numberFtests (0) vanish, a forgotten outer list of one F-test's rows with numberFtests 1 is discarded; componentsToTest of another length become ones (:54-56) | the same rules; in script mode (defaultParams, or no GUI) each change is said in a warning first (found 2026-12-06 in the reviews of tutorial 5), e.g. "(getGlmTestParamsGUI) params.restrictions holds 2 F-tests but numberFtests is 1: replaced by 1 empty restriction matrix, which is discarded (MATLAB's rule, getGlmTestParamsGUI.m:40-46). params.restrictions holds one restriction matrix per F-test -- ..."; eventRelatedGlm's text contrasts ('None', 'All') say so in a headless Recompute. No warning with `matlab=True` (MATLAB's silence; the reference test compares the dialogs' warnings with MATLAB's), nor in a dialog, which shows the values | dialogs.py `get_glm_test_params_gui` |
| FIX (data; the user's decision, 2026-12-06): glmAnalysisGUI.m:37-41 replaces a saveName given in the params by the view's current analysis' name -- in a view without an analysis '' (the whole analysis is computed, then saveAnalysis' `eval([analysisName,'=analysis;'])` fails on the name, saveAnalysis.m:162-166, and the work is lost), with an erAnal current 'erAnal': the GLM gets its name, replaces it in the view (viewSet newAnalysis, viewSet.m:1328-1340) and is saved as Concatenation/glmAnalStats/erAnal.mat. (A script that sets params.saveName after `justGetParams` keeps its name in MATLAB too.) | a saveName given is kept; only View/Modify Params & Recompute starts from the analysis' own name (`recompute_glm_analysis` passes it: `glm_analysis_gui(..., save_name=)`; MATLAB's current analysis there is the one recomputed). A name that is empty or not a MATLAB variable name (a letter, then letters, digits or underscores, at most 63 characters, not a keyword: isvarname) is refused before anything is computed, in every mode: in the dialog with a warning and the dialog again, by the driver (prepare) with a ValueError -- "(glmAnalysis) The analysis cannot be saved under the name '' (params.saveName): it is empty -- the analysis is saved as <group>/<type>/<saveName>.mat holding a MATLAB variable of that name, so saveName must be a MATLAB variable name: a letter, then letters, digits or underscores, at most 63 characters. Nothing was computed" (MATLAB's saveAnalysis would save 'my GLM' as the variable my_GLM through fixBadChars; refused here as not a variable name, the user's rule). `matlab=True` (glm_analysis' and the dialogs') keeps MATLAB's replacement -- and its failure, now refused before the computation, with a hint to set params.saveName after `just_get_params` | dialogs.py `glm_analysis_gui`, analysis.py `_check_save_name`, `recompute_glm_analysis` |

## GLM_v2 interrogators (2026-11-28)

The nine files of Plugin/GLM_v2/interrogatorFunctions, which GLM_v2Plugin.m:274-287 adds to the
interrogator popup (plugins/builtin.py, after glmContrastPlot, in MATLAB's dir order):
computeImageSNR, computeTemporalSNR, dummy, findMaxRoi, getMaxRoiHrf, getOverlayFromGlmAnalysis,
roiBaseOverlayPlot, roiHistogram, roisConfidenceInterval. Code: plot/glmv2_interrogators.py,
plot/roibaseoverlay.py, plot/hdrsinglevalue.py, plot/roiconfidence.py, and newGlmAnalysis'
getRoisBox / loadScanRois in analysis/glmv2/rois.py (which the GLM driver uses too); tests:
tests/test_glmv2_interrogators.py (synthetic sessions whose every statistic is computed again
independently, and the example sessions read only); null simulations of roiBaseOverlayPlot's
statistics: tools/roibaseoverlay_null_simulation.py; MATLAB check: validation/glmv2plots_check.m
(suite 'glmv2plots'). Three files run a function named otherwise (dummy.m: dummyInterrogator,
getMaxRoiHrf.m: findMaxRoi, getOverlayFromGlmAnalysis.m: hdrSingleValue); MATLAB runs a file by
its name, so do these.

**How they show what they compute.** MATLAB prints findMaxRoi's, getMaxRoiHrf's and the SNRs'
results in its command window: here the same text opens in a text window (`mlr.ui.text_window`)
and goes to the log; with `show=False` they return it with the numbers (a `Report`). Before
computeTemporalSNR's and computeImageSNR's lines MATLAB's command window also shows what loadScan
prints while loadScanRois reads the ROIs' box ('(loadScan) 3D sequence. TR is 1.50', '(loadScan)
Loading scan 1 from group: Averages slices=21:50 of 54 x=84:105 of 168 y=67:94 of 204',
loadScan.m:64,68-94): the text window holds the interrogator's own lines only -- the port reads
the ROIs' voxels without loadScan, and prints loadScan's lines nowhere else either. MATLAB's
`figure` (getMaxRoiHrf, roiBaseOverlayPlot: one per ROI) is a new graph window
(`show_figure(..., new=True)`), selectGraphWin (roiHistogram, roisConfidenceInterval) the
current one. getOverlayFromGlmAnalysis and roisConfidenceInterval are registered with
`background=True`: their dialogs, then their computation in the GUI's job runner (progress bar,
Cancel), then the overlays installed / the figures shown.

**Checked against MATLAB** (validation/glmv2plots_check.m, R2025b Update 7, mrTools 987169c094,
2026-11-29; tests/test_glmv2plots_reference.py): roiHistogram's titles and counts (a click in lV1
and one outside the ROIs); findMaxRoi's printout character for character, with co and with co and
ph, and on the 0.7 mm anatomy with a Talairach transform (`matlab=True`: MATLAB's scan2tal);
computeTemporalSNR's and computeImageSNR's numbers on the example session and on two Raw scans and
two ROIs of the 7T session; roiBaseOverlayPlot's scatter samples, titles, labels and fitted lines
against the volume base and with the overlays interpolated into the 0.7 mm anatomy (`matlab=True`:
MATLAB's p); getMaxRoiHrf's printout and curves (`matlab=True`) and its error on an erAnal;
getOverlayFromGlmAnalysis' four value types; dummy's fraction; num2str's widths (findMaxRoi's
Talairach rows). MATLAB's run also settled what it cannot do: roiBaseOverlayPlot's box plot stops
at meanAndRange, roisConfidenceInterval's Deconvolution path at :250 and plotConfidenceIntervals'
drawing at :324 ("MATLAB errors fixed" below).

### Fixed on purpose (`matlab=True` reproduces MATLAB)

| MATLAB | here | example |
|---|---|---|
| roiBaseOverlayPlot.m:140: corrcoef's p counts every base voxel as an independent observation, but the overlays are scan-resolution maps interpolated into the base (each 3 mm scan value fills ~27 base voxels of a 1 mm base) and both images are spatially smooth | every scatter panel -- overlay against overlay and against the anatomy -- tests r with the modified t-test of Clifford, Richardson & Hemon (1989) and Dutilleul (1993): t = r sqrt((n_eff-2)/(1-r^2)) on n_eff-2 degrees of freedom, n_eff = 1 + 1/Var(r), Var(r) from both images' spatial autocorrelation on the samples the panel correlates. Each overlay's autocorrelation is estimated at scan resolution from its values at the scan voxels the samples are made of (its correlogram: the products of the deviations from the mean pooled by exact distance up to 6 voxels per axis, the mean's bias -- about the variance of the mean on every product -- put back from the pairs farther apart than the first distance whose correlation is not positive, and cut there) and carried to the samples through the interpolation weights W (interp3's, exactly); the other image enters with its values: Var(r given z) = (W'z)'R(W'z) / ((sum_i w_i'R w_i - s'Rs/n) z'z), z the other image's centred values, R the overlay's correlations between scan voxels, s = W'1 -- in expectation over z Dutilleul's tr(B Sx B Sy)/(tr(B Sx) tr(B Sy)); two overlays: the mean of the two conditional variances. So a smooth anatomy counts as smooth, an anatomy of independent voxels as independent. The title ends with `[n=<n_eff>]`; r, the line and the counts are MATLAB's. ~0.3 s per panel for a 300,000-voxel ROI on a 0.7 mm anatomy (FFTs on the box of scan voxels; no pairs of samples) | null simulations (tools/roibaseoverlay_null_simulation.py, 4000 runs per condition; base voxels a third of a scan voxel apart, ROIs of 1419-3375 samples from 160-216 scan voxels; overlays smoothed at FWHM 0, 1, 1.5 and 2 scan voxels, anatomies at 0, 2, 4 and 8 base voxels; linear and nearest interpolation): p < .05 in 3.0-5.2% and p < .01 in 0.1-1.3% of the runs (with the true autocorrelation 2.6-5.2%), where MATLAB's n gives 66-89% for two overlays and 52-87% for an overlay against a smooth anatomy (4.8% against an anatomy of independent voxels, the one case where its n is right), and the first port's n_eff = trace(C)^2/trace(C^2), C = W W' (white scan noise, two overlays only) 4.6-42%. For a true correlation of 0.4 the power is the true-autocorrelation test's: 72% against 70% (two overlays, FWHM 1.5), 84% against 85% (overlay against an anatomy of FWHM 4). The example session, lV1 on its volume base (602 voxels): co against ph p = 0.361 (n_eff 106), MATLAB 0.028; co against the base 0.035 (MATLAB 0.000); ph against the base 0.054 (n_eff 44; MATLAB 0.000) |
| roiBaseOverlayPlot.m:117: boxplot's notches, median +- 1.57 IQR/sqrt(n), with n the group's base voxels (drawn before MATLAB stops at :129) | n = the location-type effective n of the group's samples under the overlay's estimated autocorrelation: n_g times their mean variance over the variance of their mean, n_g sum_i w_i'R w_i / (s_g'R s_g) with s_g = W_g'1 (with white scan noise n sum ||w_i||^2 / ||W'1||^2) | the simulations above: the notch covers the median 91-95% of the time (with the true autocorrelation 91-96%; 91% for independent samples), MATLAB's 7-28%, the first port's trace formula 37-91%, white scan noise's 53-94% (a location's n is not a correlation's: trace(C)^2/trace(C^2) gave 37-80% with linear interpolation) |
| getMaxRoiHrf.m:26,41: the curve is the analysis' HRF model at 0.05 s -- hrfDoubleGamma normalises it to a sum of 1 there (hrfDoubleGamma.m:116) -- times the betas: the response to a 50 ms event, 30 times smaller at a 1.5 s TR than the curve glmPlot draws for the same betas (getEstimates' hdr: the model downsampled to the design's sampling keeping its integral, each sample the sum of 1.5 s of it) | rescaled to glmPlot's units by sampleDuration/dt, sampleDuration = tr/designSupersampling: GLM_v2's own maxModelHrf convention (hrfDoubleGamma.m:127, `maxModelHrf = sampleDuration/dt*max(modelHrf)`), so the printed Max Hrf of one component is maxModelHrf times the beta. A boxcar HRF (ones, not normalised: MATLAB normalises only hrfDoubleGamma and hrfFslFlobs) is unchanged; the latencies keep the 0.05 s grid | beta 2, TR 1.5 s: Max Hrf 0.6316 (maxModelHrf 0.3158 times 2), MATLAB 0.0211. glmPlot's curve peaks at 0.6178: its samples hold 1.5 s of the model each and fall 0.75 s from the peak (2.2% lower; 3.3% at TR 2 s, 0.7% with designSupersampling 3) |
| getMaxRoiHrf.m:42-43,47,52,56: the latencies of the maximum and minimum are `dt*maxSample`, `dt*minSample`, and the curves are plotted against `dt*(1:n)`, but the HRF's first sample is at time 0 (hrfDoubleGamma: `t = 0:dt:tmax`, sampleDelay 0, mrDownsample factor 1 keeps it) | `(maxSample-1)*dt`, the curves from 0 | the default double gamma peaks at 5.00 s; MATLAB prints 5.05 |
| findMaxRoi.m:79,87,95 gives the Talairach coordinates as `round(scan2tal*base_coordinates)`, where scan2tal = base2tal/base2scan takes *scan* coordinates: the scan-to-base transform is applied twice | `base2tal*base_coordinates` (= scan2tal times the scan coordinates) | a 3 mm scan on a 1 mm base (base2scan ~ diag(1/3)): scan voxel (30,30,20) is base voxel (90,90,60), and MATLAB prints the Talairach coordinates of base voxel (270,270,180) -- 180 mm off on each axis; the synthetic test's 1.5 mm base is tens of mm off |
| findMaxRoi without a base anatomy (reachable from a script only: the window needs a base to be clicked): MATLAB fails on `base2scan` of no base, with an unclear error (the port raised numpy's "0-dimensional array given") | FIX (crash, 2026-12-06): a warning, as for a missing ROI or overlay, and nothing printed -- "(findMaxRoi) There is no base anatomy: findMaxRoi gives the base (and Talairach) coordinates of the values it finds, so it needs one -- load a base anatomy first (File > Base anatomy > Load, or File > Base anatomy > Use current scan; in a script, mrpytools.io.anat.load_anat or mrpytools.edit.baseanatomy.use_current_scan)" | a session made by mrInit, no base loaded: `find_max_roi(v, 1, 1, x, y, z, [roi])` warns and returns None (glmv2_interrogators.py) |
| getOverlayFromGlmAnalysis.m:138: `for iScan = 1:size(singleValue,1)` over a 1 x nScans cell: the overlays' range and clip are scan 1's minimum and maximum (`max(-inf, ...)`: NaN ignored, [Inf -Inf] when scan 1 is all NaN); when scan 1 is not chosen the range is `max(-inf, [])` = [], which isoverlay makes [-1 1], the clip too (isoverlay.m:59-61, 104-106) | the minimum and maximum of the finite values over every scan chosen; [-1 1] (isoverlay's) when there is none. The overlays always carry a range and a clip, as MATLAB's (the first port left them out when MATLAB's was [], so viewSet refused every overlay -- 'Cannot install overlay ... invalid' -- and their names were returned all the same); the names returned are those viewSet installed | scan 1's values in [-1, 2], scan 2's in [-3, 5]: MATLAB's clip [-1 2] hides every voxel of scan 2 above 2 or below -1; scan 2 alone: MATLAB's clip [-1 1] |
| computeImageSNR.m:110-114: nanmean and nanstd(x,0) take the first non-singleton dimension, so for an ROI of one voxel they run over time: a one-voxel white matter ROI's "spatial" standard deviation is its temporal one (the image SNR then divides by noise over time), a one-voxel grey matter ROI's signal is its mean over time -- one number for every frame -- and its standard deviation its temporal one | always across voxels, as for larger ROIs: one voxel has a spatial standard deviation of 0 (MATLAB's std of one value), so a one-voxel white matter ROI gives an image SNR of Inf, and a one-voxel grey matter ROI its value at each frame | a one-voxel white matter ROI: MATLAB prints a temporal SNR as the image SNR |
| roisConfidenceInterval.m:329: for k events every "combination" is `ehdr(1:k,...)`, the first k events -- the combinations drawn are never used, so each k's interval is the bootstrap of one fixed subset | each combination's own events (the intent the code states at :376); with all combinations enumerated (fewer than 20 events) the actual value is then the mean of all events for every k | 10 events with values 0, 1, 4, ..., 81: MATLAB's actual value for k = 3 is 1.67 (the first three), here 28.5 (the mean of all ten) |
| roisConfidenceInterval.m:317-320: totalNRand is split among the combinations, `nBootstrap = round(totalNRand/nCombinations)`, and each combination's percentile interval is taken from its own few resamples, then averaged | the resamples of every combination pooled as deviations from their combination's mean; the interval is their lower `round(alpha/2*N)`-th and upper `round((1-alpha/2)*N)`-th of N = nCombinations*nBootstrap -- the same budget; exactly MATLAB's interval when there is one combination | 40 events per type (1000 random combinations, 1 resample each): every MATLAB interval has width 0; here 1.70, 1.27, ..., 0.60 for k = 4, 8, ..., 40 (the bootstrap's 2*1.96*sd/sqrt(k)). 10 events: MATLAB 1.52, 1.61, 1.31, 1.00, 0.95, 1.05, 1.15, 1.51, 1.40 for k = 2 ... 10 (4 resamples each at k = 5: the range of 4 values, a ~60% interval), here 2.86, 2.02, ..., 1.40 |
| roisConfidenceInterval.m:187 samples the GLM's HRF from time 0 (sampleDelay 0), where glmAnalysis -- whose parameters 'From current Analysis' are -- samples it from the scan's acquisitionDelay (default tr/2, which makeDesignMatrix also assumes) | the scan's acquisitionDelay | the single-event estimates of the analysis' own model |
| roiHistogram.m:20-36: "Voxel outside an ROI, using all visible ROIs" (so its help, too) but every loaded ROI is used; and getROICoordinates (:41) leaves the union struct 'All ROIs' added to the view (viewSet newROI) | the visible ROIs; nothing is added to the view. ROIs of different frames (xform or voxel size) are united in the scan's voxels -- MATLAB unites their stored coordinates in the first ROI's frame ("here should check that ROIs are compatible") | with showROIs 'selected' and one of three ROIs selected, MATLAB's histogram holds all three |
| dummy.m:20 reports the fraction of the overlay's values below .05 for scan 1 (`overlay.data{1}`) whatever the scan clicked | the scan clicked | |

### MATLAB errors fixed (the intent is evident)

* **roisConfidenceInterval, GLM.** Written for an older GLM_v2: `params.scanNum(1)` (:103,
  `params` is undefined: the analysis' params are meant) and `analysisParams.testParams.*`
  (:99,129,184: convertOldGlmParams and glmAnalysisGUI keep contrasts, restrictions -- the
  F-tests -- and tTestSide at the top level) error at once; then makeDesignMatrix's stimCell2Mat
  errors ("stimulus onsets and durations are not compatible"): the single events get their own
  onsets but their durations stay grouped by event type -- here they are split too, and a scan's
  stimToEVmatrix (made for the event types) is not applied to the single events; makeDesignMatrix
  is given scan 1's parameters for every scan (:226,244, its 4th argument is the scan): the
  scan's here. `matlab=True` reaches stimCell2Mat's error.
* **roisConfidenceInterval, Deconvolution.** MATLAB R2025b stops at :250, before anything is
  shown: `boot_d = getGlmStatistics(boot_d)` reads `d.emptyEVcomponents` (getGlmStatistics.m:165),
  which only glmAnalysis sets (glmAnalysis.m:373, testDesignMatrix) -- 'Unrecognized field name
  "emptyEVcomponents"' (glmv2plots_check section E, 2026-11-29; the first port assumed MATLAB ran
  until the labels). Here a design without that field has no empty EV component
  (analysis/glmv2/statistics.py), so the path computes, with `matlab=True` too (MATLAB's numbers:
  the first k events). Past :250 MATLAB would stop at the figure's component labels (:467:
  `mat2cell` of `sprintf('Component %2.d', times)` cut every 12 characters, which fails when the
  times `((1:n)-.5)*tr` are not whole seconds -- a 1.5 s TR): 'Component 0.75', ... here. With
  exactly two events of a type MATLAB's event numbers are empty (`rem(0,0)` is NaN) and it errors:
  here k = 2. The figure's name is the analysed scan's description (MATLAB: the current scan's,
  and the names accumulate over the scans).
* **roisConfidenceInterval's figure** (plotConfidenceIntervals): in R2025b -- in any MATLAB since
  R2014b's graphics -- drawPlots stops in its first panel at plotConfidenceIntervals.m:324: the
  error bars go at `mean(get(get(bar,'Children'),'XData'))`, the old graphics' bar patches, but a
  Bar object has no children now, so the position is NaN and errorbar returns several objects
  (1-by-3 for three values), which the 1-by-1 assignment refuses ('Unable to perform assignment
  because the size of the left side is 1-by-1 and the size of the right side is 1-by-3';
  glmv2plots_check section C, 2026-11-29). The error is in the 'Redraw Plots' button's
  CreateFcn, so MATLAB prints it and goes on: the figure keeps its controls, and the curves and
  bars drawPlots made stay hidden (they are shown by switchHistogramCurves, :477-479, which it
  never reaches). Here the figure is drawn.
* **getMaxRoiHrf** on a deconvolution errors: an erAnal's params (convertOldGlmParams makes them
  hrfDeconvolution) have no hrfParams ('Unrecognized field name "hrfParams"'), a deconvAnal's
  identity HRF at 0.05 s does not have the betas' number of components. Here a deconvolution's
  betas are the response, at getEstimates' times `rem(acquisitionDelay,tr) + tr*(0:n-1)` (tr/2
  + tr*k for an erAnal, gethdr's times). `matlab=True` raises MATLAB's errors.
* **getOverlayFromGlmAnalysis.** 'er2beta' fits the design (`size(d.scm,1)` volumes, after the
  junk frames) to loadTSeries' whole series: with junk frames the matrix sizes differ and MATLAB
  errors -- the junk frames are left out (and the series demeaned over the frames fitted).
  'dotProduct' of one condition assigns a vector to one value: 1 here (a response projected on
  itself). An analysis whose `d` is shorter than the group (an erAnal grows it only to its last
  scan) errors at `analysis.d{iScan}`: missing scans are not analysed. For one condition
  `mean(data)` of `squeeze(ehdr(x,y,z,:,range))` averages the *samples* (a column), so 'er2beta'
  convolves the design with one number: here with that condition's response (`matlab=True`:
  MATLAB's number).
* **roiBaseOverlayPlot**: `meanAndRange` (:129,132) exists nowhere in mrTools, so every box plot
  errors. Written as its name and use say: `[string, mean] = meanAndRange(values)`, the string
  '<mean> [<min> <max>]' (%.3g) printed after MATLAB's 'Veins: n/N voxels\t' and put under the
  box plot. An ROI with no voxel in the base is skipped (MATLAB reuses the previous ROI's
  indices under its name, or errors for the first); no visible ROI: a warning (MATLAB: 'rois'
  undefined).
* **dummy** stops in the debugger (`keyboard`): a stopped GUI would freeze, so it does not stop;
  the arguments and the overlay are kept in `plot.glmv2_interrogators.DUMMY_LAST` and passed to
  `keyboard=` (a function) for a console. DUMMY_LAST is emptied when the session closes or a
  view is deleted (core/memo.py clear_all), so that it does not keep their data alive. Several
  selected overlays (a struct array without one `.name`) error in MATLAB: a line each.

### MATLAB errors kept (raised with the reason)

* roisConfidenceInterval with **'Residuals'** bootstrapping (the dialog's default): `[boot_d,
  dump, T, F] = getGlmStatistics(...)` (:354) wants the bootstrap T and F statistics of an older
  getGlmStatistics that resampled residuals; the current one returns `[d, out]` ("Too many
  output arguments") and resamples nothing, and what the old resampling did is not in the code
  (for a GLM MATLAB stops earlier, at :103). Said right after the 'Bootstrap parameters' dialog
  -- a warning and the dialog again with 'Single-trial Estimates' on top (scripts:
  NotImplementedError) -- before glmAnalysisGUI's dialogs and before any data are read.
* roiBaseOverlayPlot on a **flat or surface base**: MATLAB indexes a flat map's image with volume
  coordinates (wrong values, or an index error) and getBaseSpaceOverlay is not implemented for
  surfaces.
* getOverlayFromGlmAnalysis 'delay' and 'diffGammaDelay': MATLAB's own "not yet implemented".

### Kept (as MATLAB)

* roiBaseOverlayPlot's box-plot title '<roi> (<n> voxels, <%> % veins)': n is the number of
  *tissue* voxels (:119,123) -- read as the total it contradicts the percentage -- but MATLAB
  draws this title before meanAndRange stops it (:129), so it is what a MATLAB user sees.
* roisConfidenceInterval's ROI labels '<roi> (<N> voxels)' count the ROI's stored coordinates
  (:148), not its voxels in the scan.
* roisConfidenceInterval's help text for totalNRand, "Number of bootstrap resampling per
  combination", is MATLAB's although neither MATLAB nor the port resamples that many times per
  combination: MATLAB splits totalNRand among the combinations (:317), the port pools the same
  budget (the table above).

### Other differences

* computeTemporalSNR / computeImageSNR after a cancelled scan list: MATLAB goes back to the ROI
  list (computeTemporalSNR.m:31-47, computeImageSNR.m:17-51), its scanList now empty, and then
  does not ask for the scans again (`length(scanList)>1` is false); loadScanRois reads the
  current scan instead (loadScanRois.m:20) and the per-scan loops run zero times -- the printout
  has the ROIs' header lines and no numbers (no error). Here the scan list is asked again (all
  scans preselected). computeImageSNR's grey matter list tells its window's close button
  (buttondlg's 0 x 1: the command ends) from Cancel or OK with nothing chosen (back to the white
  matter list), computeImageSNR.m:33-36: so here. Kept: its scan list's close button goes back
  to the grey matter list as Cancel does -- MATLAB's test for it looks at greyRoiNum, never
  empty there (computeImageSNR.m:42) --; computeTemporalSNR's lists and computeImageSNR's white
  matter list do not tell them apart (any empty answer ends the command or goes back).
* getRoisBox / loadScanRois (analysis/glmv2/rois.py): MATLAB's loadScanRois reads the ROIs' whole
  box with loadScan -- every frame, in the defaultPrecision preference's class -- and keeps the
  voxels in an ROI; here the box is read a part of a slice at a time (at most 32 MB of doubles per
  read, through read_nifti's memory map), only the frames loadScan keeps, and only the ROIs'
  voxels are kept: the same values in the same order and class. lMT and rMT_oriActivation of the
  7T session on its concatenation (opposite hemispheres, 304 voxels, 1680 frames): MATLAB's box
  of 8424 voxels is 113 MB as double; here 24.5 MB are allocated at the peak. A prepare stage
  passes the scans' group (`group=`) instead of switching the view to it.
* roiBaseOverlayPlot samples the overlays at the ROI's base voxels (the values MATLAB's whole
  getBaseSpaceOverlay holds there: a voxel inside the overlay lies in a base slice that is
  resampled, one outside gets NaN either way) instead of resampling the whole base (183 MB per
  overlay on a 0.7 mm anatomy). The box plot is drawn from its numbers (prctile's quartiles,
  whiskers at the extreme values within 1.5 IQR, outliers, notch); the whiskers are solid, the
  outliers red '+' markers.
* roisConfidenceInterval's figure: plotConfidenceIntervals' uicontrols are a modeless dialog
  beside it (the popups rebuild it when the dimension they offer change); a change redraws at
  once (MATLAB's 'Redraw Plots' button is not needed); MATLAB's text under the figure (the
  numbers of combinations and resamples) is a read-only row of the dialog; the asymmetric error
  bars are lines from mean - lower to mean + upper with an x at the mean. The statistical
  threshold lines are not drawn (only the 'Residuals' path, which MATLAB cannot run, makes
  thresholds). MATLAB's glmAnalysisGUI is called with 'useDefault', which it does not read (its
  argument is defaultParams), so its dialogs open even for 'From current Analysis': so here.
  The resampling uses numpy's random numbers (`seed=`): MATLAB's resamples cannot be reproduced.
  The view is put on the analysis' group (:136, the window's group too) when the figures are
  shown, not when the dialogs end: a cancelled or failed computation leaves the view as it was
  (core/jobs.py).
* Tick labels ('0', 'pi/2', ... of a 'ph' histogram; 'Veins', 'Tissue') are the panels'
  `xticklabels` (plot/figure.py), drawn by the graph window.
* getOverlayFromGlmAnalysis' `sampleRange` (text MATLAB evals) takes numbers, `a:b`, `a:s:b` and
  brackets. Its overlays are installed in memory, as MATLAB's viewSet 'newoverlay' (save the
  analysis to keep them).
* Numbers printed as MATLAB prints them: NaN, Inf (sprintf); num2str as R2025b writes it
  (mlab.num2str, num2str.m and int2str.m): integer vectors right-aligned in fields of the largest
  magnitude's digits plus two, with no column for a minus sign -- findMaxRoi's Talairach rows
  '-24 -121  -77' (MATLAB's run; the first port added a sign column: '-24  -121   -77') --, other
  values in '%<d+7>.<d>g' fields. glmv2plots_check's section N records num2str of 33 probes
  (integer vectors with NaN or Inf, powers of ten, other values, matrices; test_num2str_matches_
  matlab compares them all): its first run (2026-11-29) showed two more rules, now mlab.num2str's
  -- NaN and Inf count as 314 for the digits of a non-integer array too ('1.5           NaN
  -Inf', '0.1234568           NaN'; the port had taken max ignoring NaN, an Inf as 16 digits),
  and a scalar goes through the '%g' branch (num2str(1e20) is '1e+20', not int2str's 21 digits;
  whole numbers up to 16 digits print exactly either way). Section N now also probes large whole
  numbers in arrays ([1e20 1], [2^53 1], ...), which keep int2str's exact digits here until
  MATLAB's answer is recorded.

## File > Print... (mrPrint) and printing figures (2026-11-29)

File > Print... (mrLoadRetGUI.m:1003 printMenuItem_Callback -> GUI/mrPrint.m) is
plot/mrprint.py ``mr_print``: refreshMLRDisplay's image (render/display.py), the dialog 'Print
figure options' with mrPrint's rows (``print_params_info``), then the 'Print figure' -- a
FigureSpec, Qt-free -- in the graph window: the image (flat maps masked by maskType, upsampled
with mrTools' upSample/upBlur -- io/flat.py; upSample's edges reflected, as upConv.m computes
them on the owner's MATLAB (the `blur` row below) --, the smoothed ROI outlines painted in by getROIPerimeterRGB -- ``roi_perimeter_rgb``:
blur, then the Image Processing Toolbox's strel('disk',32) closing, imfill 'holes', bwperim and
strel('square',2*width), render/imgproc.py), the ROI lines and their boxed name labels, the colour
bar (the main window's colormap, colorbarTitle, the foreground colour) and the title, on a white
or black figure. A surface base prints as an image too: ``render_surface`` rasterises MATLAB's
unlit 'interp' patches (the bases shown with it, the ROI patches at roiAlpha) seen from
setMLRViewAngle's camera. Scripts: ``mr_print(v, use_default=True)`` (mrPrint(v,'useDefault=1'),
mlrAnatDBPut's call), ``params={...}`` instead of the dialog -- answered as if those values had
been entered: they become their rows' defaults before the others' are worked out, so a row
contingent on one follows it (``{'thresholdCurvature': 1}`` gives the three threshold rows their
defaults, as ticking the box does; mrParamsDefault of the rows as given leaves them ``[]``) --,
``show=False``; the figure is
written to a file with gui/graphwindow.py ``save_figure(spec, 'flat.pdf')``. The morphology is
checked against MATLAB's published neighbourhoods (strel('disk',5): 69 in 9 x 9, 6 strels of 18;
strel('disk',8): 185, 4 strels of 24) and brute-force definitions, getROIPerimeterRGB against a
statement-by-statement transcription (tests/test_mrprint.py), and everything against MATLAB by
validation/mrprint_check.m (suite 'mrprint', not run yet: the morphology on fixed images and
upSample / upBlur / blur with which upConv ran; getROIPerimeterRGB itself on synthetic ROIs --
14 cases, line widths 0 and 1.25 among them --; and mrPrint's own figures harvested from mrLoadRet's
window -- its ROI display, 'all perimeter', recorded -- for the flat map, the volume base and a
non-square flat made from the flat map in memory, default and given options, upsampled images
that are not NaN, and the whichROIisMask cases MATLAB stops on).

**Printing and saving.** MATLAB's mrPrint leaves printing to the figure (its printdlg and
printpreview are commented out, mrPrint.m:451-452): the user prints from the figure's File menu.
Every graph window here has a File menu (on macOS the screen's menu bar while the window is in
front, as MATLAB figures have theirs): Save As... (Shift-Cmd-S; PDF and SVG keep lines and text
as vectors and images at their own pixels, on a page the size of the window, one window pixel a
point; PNG, TIFF, JPEG with twice the window's pixels), Print... (Cmd-P; Qt's print dialog --
macOS's own, whose PDF button saves a PDF too --, the figure fitted to the page) and Close
Window (Cmd-W). A printout is laid out at 72 device pixels an inch so that a 1-pixel line prints
1 point wide (pyqtgraph's pens are cosmetic: their widths are device pixels): the print dialog's
printer starts at the screen's resolution (72 dpi on macOS; a 'high resolution' printer starts at
its highest, 600), and gui/graphwindow.py ``print_view`` asks for 72 only when the printer is
not there already -- QPrinter.setResolution is a request, which macOS's print engine answers
with the printer's nearest supported resolution -- and draws at the resolution the printer
has, pyqtgraph's symbols scaled by resolution/72 (on a printer that keeps another resolution,
lines print one device pixel per window pixel: thinner). Lines and text stay vectors either way.
Both carry the figure's colour. Save As... starts in the home folder (then the last folder used),
not in the session's.

| MATLAB | mrPyTools | |
|---|---|---|
| the ROI labels: the outlines are refreshMLRDisplay's ROIs in ROI-number order (mrPrint.m:32-38), named with `viewGet(v,'roiName',visibleROIs(rnum))` (:389), and visibleROIs puts the selected ROI last (viewGet.m:2335): with several ROIs and the selected one not the last, the names land on the wrong outlines (ROIs 1, 2 with 1 selected: ROI 1's outline is labelled with ROI 2's name and the reverse) | each outline carries its own ROI's name | Fixed (`matlab=True`) |
| the colour bar: `colormap(cmap); colorbar` on an axes showing a true-colour image spans 0 to 1 (its CLim), and gets the main window's tick positions linspace(0.5, 256.5, 5) -- pixel positions of the window's colour-bar image -- with its five labels (:336-344): only the first, the lowest value, falls on the bar, at its middle (confirmed by mrprint_check, 2026-11-30: R2025b keeps the Ticks 0.5 ... 256.5 on the Limits [0 1]). The labels are the rows of num2str's char matrix, right-justified with blanks ('   0' above '1.57'), which MATLAB draws with the blanks -- in the main window's colour bar too | the five labels at 0, 1/4, 1/2, 3/4 and 1 of the bar, where those values are; the labels carry no blanks (here and in the main window's colour bar: a shorter label is not offset by them) | Fixed (`matlab=True`; the blanks: not reproduced) |
| upsampling divides the blurred mask by its maximum (:170): with nothing masked -- maskType 'None' is not, but 'Circular' or 'Remove black' finding no black pixel, as on every flat makeFlat makes (NaN outside the patch) -- 0/0 makes the mask NaN and then the whole image (:211) | the mask stays 0 | Fixed (`matlab=True`) |
| whichROIisMask: its mask comes from getROIPerimeterRGB, which runs only with roiSmooth on a flat map; otherwise `dataMask` is undefined and mrPrint errors (:198-206); getROIPerimeterRGB takes the ROI whose number equals it (`r==params.whichROIisMask`, :552), so a number past the last ROI, a fraction (the dialog takes 1.5: no round=, minmax [0 inf]) or a negative one (a script's params) matches none, `dataMask` stays [] and the sizes disagree (:202): an error; with upsampling the mask has the twice-upsampled canvas' size and on a non-square image the transposed one, and the base's RGB the original size: errors. With roiSmooth the mask ROI gets no smoothed outline (:552-554), the others do | the mask is made whenever it is asked for (also without roiSmooth), at the image's size, the base upsampled as the image; a number that is no ROI's -- past the last, 1.5 (not truncated to ROI 1), -1 -- is ignored with a warning. Without roiSmooth -- MATLAB errors there -- every ROI keeps its lines, the mask ROI's too | Fixed (`matlab=True` raises) |
| getROIPerimeterRGB's canvas is imageSize rows x columns but indexed (column, row) (:480, :535, :542) and painted back transposed (:187-194): on a non-square flat map the ROI pixels in the image rows past its number of columns and in the columns past its number of rows are dropped -- no outline there, and one along the cut | the canvas is columns x rows: every pixel reachable (a square image -- makeFlat's flats are square -- is unchanged) | Fixed (`matlab=True`) |
| roiLineWidth 0 ("Set to 0 if you don't want to display ROIs") with roiSmooth: with filledPerimeter 0 the filter is `exp(-([-0:0]./0).^2)` = exp(-NaN^2) = NaN, so `(e'*e)>.367` is a single 0, conv2 gives 0 everywhere and `(0>0.1)-roiBits` leaves minus the ROI (:574-576): its pixels get minus their colour, black once clipped (:216); with filledPerimeter 1, strel('square',0) (mrprint_check records what R2025b's imdilate makes of it). A width whose double is not whole (1.25) makes strel('square', 2*width) fail (:567) -- 1.5 gives 3, as here | width 0 draws no ROI; strel('square', round(2*width)) | Fixed (`matlab=True`) |
| the multi-axis display: refreshMLRDisplay returns a cell of images and of ROI lists, and mrPrint errors at the image's first numeric use, `img(img<0) = 0` (:216: "Operator '<' is not supported for operands of type 'cell'") | the single-axis image of the current slice orientation (disp_base), with a message | Fixed (`matlab=True` raises) |
| a surface shown with others (multiDisplay): drawn at viewGet 'baseSurface', its own coordinates (:238; refreshMLRDisplay converts them into the current base's frame with getBaseSurface), and with the current base's ROI colours, whatever its vertices (:265-267) | where the main window draws it (refresh_display's altBases), with its own ROIs | Fixed (`matlab=True`) |
| mrPrint takes the colours from the main window's colour-bar image (:99-104): a base whose colour bar the window hides (a base overlay) leaves an old image there -- another overlay's colours -- or none, and then mrPrint errors | no colour bar, with a message | Not reproduced |
| the one-time warning (:446-450) points to the figure's File/Export Setup and eps | the same advice for this window's menus: "...try saving the figure as a PDF or SVG (File > Save As... in its window) and printing that" | Changed text |
| a surface is an OpenGL patch in the figure's axes, framed by camva 9 about the last base's mean vertex (:258-263) | an image of `surface_size` pixels (800) on its long side, framed tightly about the surfaces' projection; an ROI patch shows on the faces where it is in front (MATLAB's coplanar patches can z-fight) | Visible difference (framing) |
| 'Circular' / 'Remove black' look for base pixels <= 0 (:122-149); NaN is not <= 0, so on makeFlat's flats (NaN outside the patch) neither masks anything: the outside shows baseNaNsColor (black by default) | the masks take NaN for black (the user's decision, 2026-11-30; until then kept as MATLAB's): 'Circular' takes the largest circle about the image's centre without a NaN pixel (with roiSmooth off it also clips the ROI lines, as MATLAB's circle does), 'Remove black' the patch itself -- a clean disk or patch on the figure's colour, what MATLAB's masks give on a flat whose outside is 0. `mr_print(..., mask_nan=False)` or `matlab=True` gives MATLAB's | Fixed (`mask_nan=False`, `matlab=True`) |
| getROIPerimeterRGB is given the size of the already upsampled image and multiplies it again (:185, :480): its canvas holds 4 times the upsampled image's pixels at upSampleFactor 1, 16 at 2 | the same outlines, computed only where the image reaches plus a margin wider than every step's reach (the median counts the zeros left out; tests compare with the whole canvas) | Same result |
| getROIPerimeterRGB keeps the ROI pixels strictly inside its canvas (`hiResX<upSampImSize(2)`, `hiResY<upSampImSize(1)`, :535): at upSampleFactor 0 the canvas is the image, so an ROI's pixels in its last row and last column are left out of the smoothed outline (upsampled, the canvas is larger than the image and none are) | kept (the same strict bound, both modes) | Kept quirk |
| `blur` is the first on the path: matlabPyrTools' on the owner's (as for flats). upSample asks upConv for 'zero' edges (upSample.m:34-39), which only the compiled upConv has: neither mrTools nor matlabPyrTools ships one for Apple Silicon (upConv.mexmaci64 at most; the owner's MATLAB is MACA64: every reference file says so), so his MATLAB runs upConv.m -- "THIS CODE IS NOT ACTUALLY USED! (MEX FILE IS CALLED INSTEAD)" -- which warns 'Using REFLECT1 edge-handling' and zero-stuffs and convolves with rconv2, reflecting about the edge pixels: the upsampled image does not darken towards its edges. upBlur and blur ask for 'reflect1', which the M-files compute as the MEX does (to rounding) | matlabPyrTools' blur (`blur_toolbox='mrTools'` the other); upSample with reflected edges (io/flat.py `up_sample(..., edges='reflect1')`, the default; `edges='zero'`, also `mr_print(..., upsample_edges='zero')`: the MEX's, an Intel or Linux MATLAB with the compiled upConv), the MEX's arithmetic; mrprint_check records which upConv ran and the reference test compares upSample with that one | Same as the owner's MATLAB |
| an upSampleFactor of 4 on a 361 x 361 flat map makes MATLAB build a 5776 x 5776 image and its mask (and getROIPerimeterRGB a canvas 4 times larger): GBs, minutes | an upsampled image of more than 16.8 million pixels (4096 x 4096; about 120 bytes a pixel at the peak, measured: ~2 GB) is refused before anything is allocated -- mrPrint warns and makes no figure; upSampleFactor 3 (2888 x 2888) is made; `mr_print(..., max_pixels=None)` lifts the limit | Changed (a guard) |

Pieces mrPrint added to the figures (plot/figure.py, drawn by gui/graphwindow.py): a figure's
colour (`FigureSpec.bgcolor`), a title's colour (`Panel.title_color`), a colour bar with a
colormap of its own over given limits, its own ticks and labels, a title and a colour
(`Colorbar.cmap/limits/ticks/ticklabels/title/title_size/color`), and boxed text
(`Text.edgecolor/backgroundcolor/fontsize`).

## Edit > Scan > Edit Stimfile (2026-11-29)

Edit > Scan > Edit Stimfile runs mgl's `task/editStimfile.m` as mrLoadRetGUI.m:2773
editStimfileMenuItem_Callback calls it, `editStimfile(v)`: plot/editstimfile.py (the editor, the
figure as a FigureSpec, its modeless dialog, mgl's makeTraces and getedges, mrTools'
getSmoothColor), plot/editstimfile_car.py (the physiology rows), io/varian.py (gru/riken's
readcar, jgMatlab's readbit, mrTools' readprocpar), io/matsplice.py (Save's writer) and viewGet
'fidFilename' (core/viewget_session.py, until now not ported). The window 'editStimfile' shows
the current scan's stimfiles -- all those of a concatenation's or an average's original scans, in
the dialog's popup --: the volume trace with every tenth volume numbered and the volume
`volnum` in red, the tasks' segment traces with the volume each trial started in, and for a Varian
scan whose fid directory holds a RIKEN .car file five rows of physiology. Delete volume takes
the selected acquisition pulse out of the stimfile (a spurious trigger that would put every
later trial a volume late), Export hands the struct on, Save writes the stimfile back after a
backup. Scripts: `edit_stimfile(v)`, `edit_stimfile(v, group='Raw')`, `edit_stimfile(v,
scan_num=3, group_num='Concatenation')`, `edit_stimfile('/path/120731_stim01',
car_filename=...)`; `show=False` gives the editor without a window (its `delete_volume()`,
`save(confirm=True)`, `export(path)`, `spec()`). **What it writes**: only Save writes, and only
after its question is answered Yes: the stimfile in the session's Etc folder (the original kept
beside it as `<stimfile>_backup_<YYYY_mm_DD_HH_MM_SS>.mat`, a hard link or a copy) -- and Export
the MAT file the user names in its save dialog (none without a GUI). Validated against literal
hand computations of makeTraces.m and the dialog's callbacks (tests/test_editstimfile.py: also a
stimfile saved with its traces, made by hand), the 7T event-related session's stimfiles (all ten
loaded through its Concatenation; the save round trip on one, a copy of its stimfile 17
(`*_stim17.mat`): a deletion saved and read back by getTaskParameters -- every trial after the
volume one volume earlier, the rest unchanged, the eyetracker's function handles kept) and Save's
writer on files built byte by byte, a copy of that stimfile 17 re-written compressed as MATLAB's
default save writes and a copy of the example session's flat base, which holds an MCOS object
(tests/test_matsplice.py); validation/editstimfile_check.m (suite 'editstimfile') runs MATLAB's
own editStimfile on a copy of that stimfile 17 and harvests its figure, dialog and global through
its callbacks; his R2025b run of 2026-11-30 agrees in all 10 tests (after the trigger channel's
colour -- R2025a+'s default order, "MATLAB helpers in one module" -- and the y-limit model below
followed it).

| MATLAB | mrPyTools | |
|---|---|---|
| mrLoadRetGUI.m:2782 checks that mgl's editStimfile is on the path and warns if not; editStimfile.m:39 checks for mrParamsDialog | mgl's editStimfile and what it calls are part of mrPyTools: no check; the item is always enabled, as MATLAB's (the .fig sets no Enable rule), also while an analysis computes (it reads; its Save asks) | Not needed |
| the dialog is modal (mrParamsDialog without a callback, :132) and the figure closes when it ends (:135); a figure the user closes ends the dialog at its next edit (:333) | a modeless dialog beside the window (the agreed rule for interactive plot windows); OK, Cancel, the dialog's or the window's close button close both at once; one editor at a time -- a second Edit Stimfile closes the first (MATLAB's single global, :90-91) | Changed |
| deleteVolume runs makeTraces again on the myscreen it already made (:282), whose `time` now starts at 0 (makeTraces.m:93): makeTraces.m:33's ramp then starts at 0, so the ticks after the run's last event get times from it -- in stimfile 17 of the 7T event-related session the last 21 ticks run from 444 s after its last event at 474 s, the segment row drawing a line back over the last half minute; in that session's ten runs 2 to 81 ticks, 1.5 to 127 s back. And when no event is at tick 1, the first event's segment starts from that 0, so every time after tick 1 becomes seconds since the stimulus computer started (0, 501, 1002 ... where 0, 1, 2 ... are meant: the traces leave the axis, whose range deleteVolume keeps). editStimfileLoadFiles does the same at loading (:538) a stimfile whose `time` makeTraces already made: one recorded with `myscreen.makeTraces = 1` (endTask.m:25 -> endScreen.m:56-57) gets the stray tail when it is opened; one saved by MATLAB's editStimfile (:194) has it already (the ramp from 0 puts it back where it was) | the traces are made again from the stimfile's own time base: its start time (the one number mgl saves in `myscreen.time`), or, for a stimfile whose time is makeTraces' tick-time vector, the time of every tick -- that vector plus the time of tick 1, which makeTraces took from the last event at tick 1 and is worked out from the last event's tick (editstimfile.file_tick_times) --: the events set the times between them, the ticks after the last event keep theirs. A time vector that does not agree with its events goes through makeTraces as in MATLAB (and Save leaves it as it is); one MATLAB's editStimfile saved keeps the stray tail it holds (the ramp from 0 would put it back there anyway) | Fixed (`matlab=True`) |
| Save writes the whole made struct (`save(filename,'-struct','stimfile')`, :194): `myscreen` gains `traces` (13 x 15986 doubles here) and its `time` becomes the tick-time vector -- which a later edit of that file turns into the stray tail above | Save writes only the fields an edit changes into the stimfile and keeps every other byte (io/matsplice.py: the file's elements and the struct's other fields copied as they are -- also `myscreen.eyetracker.callback`'s function handles, which mrPyTools' MAT writer cannot write; the result is read back and checked before it replaces the file): `myscreen.events` (cut to `events.n`, as makeTraces cuts them) and `myscreen.volnum`, and -- for a stimfile that holds them (recorded with `myscreen.makeTraces = 1`, or saved by MATLAB's editStimfile) -- `myscreen.traces` made again from the edited events and its tick-time vector made again, so that what MATLAB reads from the traces follows the edit: getStimvol's acquisition pulses and stimulus times (getStimvolFromTraces, getStimvol.m:459-479) and getTaskParameters' tracesAll (:322-331). (Until 2026-11-29 mrPyTools left such a file's traces and time as they were: they kept the deleted pulse) | Fixed (`matlab=True` writes MATLAB's `time` and `traces`, still spliced) |
| Save's question is askuser(...,false,true): questdlg with Yes preselected (:177); closing the question errors (askuser.m:63, `r(1)` of '') | No preselected, closing it or having no GUI answers No (`save(confirm=True)` for a script); the question also names the original, the backup and the file written, and says when the stimfile changed on disk after it was read | Changed (data safety) |
| the original is renamed to the backup (movefile, :187) before the new file is saved; the backup's name has the second (:182): a second Save in the same second renames the edited file over the first backup -- the original is lost | the new file is written to a temporary file and checked first; then the backup is made under a name no file has -- a hard link to the stimfile (os.link refuses an existing name, so the test and the act are one: `_2`, `_3` ... appended), or, where the file system has no hard links, a copy into a file created exclusively ('xb', then shutil.copystat) -- and the new file is moved over the stimfile (os.replace): the stimfile has its name all along, and a failure at any step leaves it as it was (the backup just made removed, the temporary file too) | Fixed |
| load of a stimfile it cannot read -- a damaged file, a v7.3 (HDF5) file -- errors (:531) | "(editStimfile) Could not read stimfile <file>: <the reason>", then MATLAB's "Unable to load all stimfiles"; nothing opens | Fixed (crash) |
| a stimfile named without '.mat' (an auxParams stimFileName stored so): it is loaded as setext(name,'mat') (:525), but Save tests `mglIsFile(name)` (:185) -- false: "Could not find original ... to make backup of" -- and `save(name)` writes name.mat over the original, without a backup | the file loaded is the one backed up and written | Fixed |
| Export: `assignin('base','stimfile',stimfile)` (:159) | no MATLAB workspace: the struct goes into `mrpytools.plot.editstimfile.workspace['stimfile']` (for a Python console running the GUI) and, in the GUI, into a MAT file of the variable `stimfile` the user names (Cancel: memory only; values the writer cannot write -- the eyetracker's function handles -- become [] with a warning); the button keeps MATLAB's label | Changed |
| a volume number that is not whole (the field has no round=, :120): getVolEvent indexes with it (:477) and errors, the figure left half drawn | no volume: no red line; Delete volume says "(editStimfile:deleteVolume) Volume 1.500000e+00 does not exist" | Fixed (crash) |
| deleting the last remaining volume: `triggers.rising(1)` of [] (:286) errors | the times editStimfileLoadFiles uses without a pulse (:556-563) | Fixed (crash) |
| two stimfiles of the same name (two scans of a group that link the same file): `find(strcmp(...))` gives two indices (:302) and `g.stimfile{g.index}` errors | the first of that name | Fixed (crash) |
| a 'segment' trace number past the traces' rows (a task that never changed segment): `msc.traces(k,:)` errors (:378); a stimfile without traceNames: strncmp errors (:371); a spoofed volume's tick past myscreen.tick: makeTraces grows the time vector but not the traces and plot errors (:340) | a row of zeros; no segment traces; the trace drawn to the shorter of the two, the segment numbers placed at the trace's ticks in the longer time vector, as :385 takes them. (A computed tick below 1 errors in MATLAB's makeTraces too: here "(editStimfile) Could not make the traces of ...") | Fixed (crash) |
| getFilenamesFromView switches the view to the group and scan asked for (viewSet curGroup / curScan, :490, :495): `editStimfile(v,'group=Raw')` leaves the window on Raw's last scan | the stimfiles are read without switching the view (the scan MATLAB's viewSet curGroup would show: the group's remembered one, at most its number of scans); the menu item asks for neither | Changed (no side effect) |
| the zoom (:362-365, zoomCallback): MATLAB's zoom mode, 'Motion' horizontal -- click, Shift-click, double click, a dragged range, the scroll wheel -- and every axes gets the zoomed range | a click zooms in twofold around the time clicked, Shift-, Alt- or right-click zooms out twofold (no further than the whole run), a double click shows the whole run; no dragged range or wheel (graph windows do not pan or zoom with the mouse); every row the same range | Visible difference |
| every redraw -- another volume, another stimfile, Delete volume -- shows the whole run again (clf; axis, :357, :398) | kept; `keep_zoom=True` keeps the zoomed range | Kept (his decision, 2026-11-30) |
| deleteVolume keeps the old axis range (it does not update minTime / maxTime, :285-292): after deleting volume 1 the traces move a TR left inside it | kept | Kept quirk |
| `strncmp(msc.traceNames,'segment',7)` (:371) also takes 'segmentTime', mgl's name for trace 1, the volume trace: the segment row shows the volume pulses too (in the first colour, each numbered with its volume) | kept | Kept quirk |
| the red line and the segment numbers' fallback times are counted from the first event (getVolEvent, :478; :388), the time axis from tick 1's last event (makeTraces writes every event at tick 1 into time(1)): the line sits 36 ms right of its pulse in stimfile 17 of the 7T event-related session | kept | Kept quirk |
| the segment row's and the button, respiration and cardiac rows' y limits are MATLAB's automatic ones (axis(a) after plotting, :397-398, :444-445, :453-454, :462-463): tick-aligned, depending on the axes' size | modelled (editstimfile.auto_limits with AUTO_INTERVALS): the limits rounded outward to the ticks of the smallest step of 1, 2 or 5 times a power of ten that gives at most 4 intervals in a row of the two-row figure, 1 in the seven-row one (subplot makes its axes a quarter as high); where no step gives so few, the smallest step giving the fewest (two, for data on both sides of zero); and a single interval -- ticks only at the ends -- gives the data's own range. Fitted to his R2025b run of editstimfile_check (2026-11-30), whose figure was 559 x 481 in both sections although the script asks for 560 x 420 (R2025b settles a figure's size when it draws it): segment 0..13 -> [0 15] in the two-row figure, [0 13] in the seven-row one; respiration -400..400 -> [-500 500]; buttons 0..2000 and cardio -1000..1000 -> their range. The two-row count is only known to lie between 3 and 6 (a step of 5 for 0..13 -- so at most one interval fits in the seven-row figure's axes, a quarter as high, whatever the figure's size), and the single-interval rule rests on the one segment row | Modelled |
| a car file editStimfile cannot use -- one readcar cannot open, a version-1 file (no `channels`), fewer than 14 channels (the trigger channel), a trigger channel without a pulse -- errors (car.channels(14,:), min([]) ...); an acquisition number past car.acqTriggers or acqTriggerName errors (:429; a procpar of 3 slices and 4 shots -- 12 pulses a volume -- with 19 pulses asks for acqTriggers(25)), before the dialog opens | the physiology rows are turned off with a message, as MATLAB does for a missing car file (:584-587); such a number is not written | Fixed (crash) |
| readcar's version-1 12-bit values: those above 0x7FF have 0xFFF subtracted (one less than two's complement); readprocpar tests the field 'tSesnseAccfactor', so tSenseAccfactor is always 1; editStimfileLoadFiles tests `bit.cardio` again before the respiration rate (:660); makeTraces takes `datenum(myscreen.endtime)` -- days -- for a missing endtimeSecs | kept (none changes what Edit Stimfile shows for the stimfiles and car files in use) | Kept quirks |
| mlrSmartfig('editStimfile') sets no figure name (MATLAB shows 'Figure N') | the window is titled 'editStimfile' | Visible difference |

## ROI > Convert and Show > Set Group (2026-11-29)

ROI > Convert > Convert cortical depth (ROI/convertROICorticalDepth.m), ROI > Convert > Convert
coordinates (ROI/convertROI.m) -- roi/convert.py -- and ROI > Show > Set Group (mrLoadRetGUI.m's
setROIGroupMenuItem_Callback, :2303-2358, with setSpecialGroupAll, setSpecialGroupBeginsWith and
setSpecialGroupContains, :2363-2408) -- roi/groups.py --, Qt-free, their dialogs through
``mlr.ui``, scripts without dialogs (``convert_roi_cortical_depth(v, params)`` converts every ROI
as MATLAB's params argument does; ``roi_list=`` chooses some; ``convert_roi(v, params,
roi_list=...)``; ``set_roi_group(v, names)``). The menu items run them on the view (gui/
mainwindow.py, the ROI menu); Convert cortical depth is enabled on a flat or surface base only,
as mlrGuiSet 'baseType' enables it. Validated against literal transcriptions of
convertROICorticalDepth.m:77-180 (tests/test_roi_convert.py: synthetic flats and surfaces --
MATLAB's round at x.5, voxels shared by several pixels' columns, pixels off the patch -- and
lV1 of the example session on its flat and on the left surface) and by
validation/roimenu_check.m (suite 'roimenu', not run yet): 26 conversions with params, the
dialogs, convertROI, and Set Group with MATLAB's own callbacks driven by a stand-in dialog.

**Set Group's buttons and fields** call mrParamsSet from a callback of a modal dialog: that is
``mlr.ui.params_set(values)`` (core/ui.py), which QtUI applies to the dialog whose callback runs
(gui/paramsdialog.py ``active_dialog``); without a GUI no callback runs.

| MATLAB | mrPyTools | |
|---|---|---|
| Restrict to reference depth removes every voxel of the ROI, then adds back those at the reference depth (convertROICorticalDepth.m:160-168): voxels the flat or surface never shows -- another hemisphere's, outside the patch, between a surface's vertices -- are removed too, although the dialog's help says "voxels that do not exist on this flat map will not be affected" (and excludeOtherVoxels' help: "this option is ignored if restriction is selected") | only the ROI's voxels the base shows are removed before the reference ones are added back. Shown, by the base's geometry: a voxel that the segment of one of its pixels (a surface's vertices) from the inner to the outer surface passes through -- each segment followed exactly, voxel boundary by voxel boundary (roi/convert.py `_crossed_voxels`; a voxel it only touches at an edge or corner does not count; no dilation) -- or a voxel at the reference depth. It does not depend on the corticalDepthBins preference, the depths the display draws (refreshMLRDisplay.m:301-305): counting only those, with 3 bins (0, 0.5, 1) the voxels between them would stay. For an ROI the base shows completely (lV1 on its flat) the same calls as MATLAB's. lV1 on the left surface keeps 23 voxels no vertex's segment passes through, each next to one that does -- the surface samples the cortex at its vertices, the flat lV1 was drawn on between them -- (986 voxels, MATLAB 963; the voxels at the 11 default depths miss 41 of lV1's, at 101 depths 24). Cost: 0.14 s for the left surface's 140,663 vertices (324,450 voxels shown), 0.08 s for a 361 x 361 flat, about 45 MB | Fixed (`matlab=True`); kept by his decision of 2026-11-30 |
| Restrict passes the ROI's base coordinates to modifyROI with 3 rows (:163; only Project adds `roiBaseCoords(4,:) = 1`): xformROIcoords' `xform*coords` fails (4x4 times 3xN) unless the ROI is in the base's own frame and voxel size -- any ROI drawn on the EPI volume, or converted to it, cannot be restricted; the error leaves the current ROI changed and the display not redrawn | the row of ones is added | Fixed (`matlab=True`) |
| a surface's `coordMap.dims` is `hdr.dim([3 2 4])` (importSurfaceOFF.m:174: the first two swapped; viewGet 'baseSurfaceDims' swaps them back), and :113 indexes with it as it is: with an anatomy whose first two dimensions differ (the example subject's, 176 x 256 x 256) mrSub2ind makes every voxel and vertex with y > 176 NaN -- never found, so a projection drops those vertices and the ROI's voxels there are removed (excludeOtherVoxels, restriction), and they count against the 10% rule. (A plane base, mlrAnatomy's Make plane, is type 2 too, but its `coordMap.dims` is the canonical volume's size unswapped, mlrAnatomyPlugin.m:557: MATLAB indexes it rightly) | a surface's anatomy's dimensions, `hdr.dim(2:4)` -- the volume whose array coordinates xformSurfaceWorld2Array maps its vertices into (importSurfaceOFF.m:150-152) --, or without them `coordMap.dims` swapped back (as baseSurfaceDims); a plane base (`plane` not empty: every base of a saved view has the field) keeps its `coordMap.dims` | Fixed (`matlab=True`) |
| viewGet 'baseSurfaceDims' (viewGet.m:1910-1920) swaps `coordMap.dims`' first two entries for every type-2 base: right for a surface (it undoes importSurfaceOFF's swap), wrong for a plane base, whose dims are the canonical volume's as they are (mlrAnatomyPlugin.m:557): [5 4 3] for a 4 x 5 x 3 canonical. Its callers -- drawSurfaceROI.m:155, searchForVoxel.m:372, mlrGetMouseCoords.m:106 -- assign it and never read it (their comment's bounding-box check is not there): they read `coordMap.coords` at the vertex select3d picks, calcPlaneCoords' array coordinates of the canonical, so MATLAB's readout, searchForVoxel and surface ROIs are right on a plane base | the plane base's dims as they are ([4 5 3]); `core.viewget_base_roi.MATLAB_PLANE_SURFACE_DIMS = True` gives MATLAB's swap. The port's readout (gui/logic.py surface_mouse_coords), searchForVoxel's vertex (plot/searchvoxel.py nearest_vertex) and surface ROIs (roi/surface.py) read `coordMap.coords` as MATLAB's do: on a plane made from a 4 x 5 x 3 volume every vertex reads the voxel its value comes from, the voxels with y = 5 included (tests/test_roi_surface.py) -- nothing shown changes | Fixed (getter only; `MATLAB_PLANE_SURFACE_DIMS`) |
| an ROI created on a volume base that is loaded is converted on that base: viewGet baseCoordMap is [] and `baseCoordMap.dims` fails (:113) | the current base (with a message in the form of MATLAB's for a base not loaded: '... because base:<name> which this roi was created on has no cortical depths (it is not a flat or a surface)'); an ROI with no flat or surface to convert on (a script with a volume current) is skipped with a warning | Fixed (`matlab=True`) |
| Project through depth with excludeOtherVoxels calls modifyROI twice, each saving the undo state, so Undo restores the emptied ROI and the ROI before the conversion is lost (the Restrict branch sets prevROIcoords itself for this reason, :169-171) | Undo restores the ROI before the conversion | Fixed (`matlab=True`) |
| an empty depth list (minDepth > maxDepth, or a depthStep of 0, which the dialog allows) empties the ROI (excludeOtherVoxels) and then fails at :155: the loop over no depth leaves roiBaseCoordsLinear `[]` (0x0), and ind2sub's 0x0 outputs assigned to the rows of `roiBaseCoords = []` delete rows it does not have ('Matrix index is out of range for deletion'). Depths whose voxels are all off the volume (a script's depth 1000) do not fail: with the NaNs dropped the projection is 0x1, which is assigned, not deleted, and modifyROI adds nothing -- the ROI is emptied (excludeOtherVoxels) or unchanged | an empty depth list is refused before anything changes, with a warning; a projection that finds no voxel changes nothing, with a warning ('... nothing changed') | Fixed (`matlab=True`: MATLAB's error for the empty list only; roimenu_check's cases lv1_empty and lv1_offVolume record both) |
| the ROI's creation base is read with viewGet by name (:89): a one-character name is taken for a character code (viewGet roiNum, isscalar('a')), and getRoiNum's assert fails ('no roi a found') | by number | Fixed (`matlab=True`) |
| any conversionType other than 'Project through depth' restricts | an unknown conversionType raises (a script's typo) | Deviation (`matlab=True`: MATLAB's) |
| Cancel in the parameter dialog still shows the ROI list, then does nothing; justGetParams also shows it and ignores the answer | Cancel ends the command; `just_get_params` does not ask for the ROIs | Deviation (`matlab=True`: MATLAB's dialogs) |
| the 10% rule ('has less than %0.0f%% coordinates on surface', with ceil: "less than 0%", "less than 10%" for 9.6%) | the same rule and text | Kept |
| excludeOtherVoxels removes every ROI voxel first, also those off the base; the reference depth is projected only if minDepth:depthStep:maxDepth holds it ("skipping the reference depth", the help says, but the code does not skip it); in another frame than the base the removal is xformROIcoords' volume-keeping resampling, which may leave or take voxels at the edges; after restriction voxels at other depths that are also at the reference depth stay ("note that you will still see some voxels on other depths") | the same | Kept |
| the depth list is MATLAB's colon (mcolon: 0:1/3:1 ends at 1 exactly); coordinates rounded with MATLAB's round (x.5 away from zero); ROI checkboxes named fixBadChars of the name (an ROI named 'all' shares the 'all' checkbox) | the same | Kept |
| Convert coordinates with no base loaded: `baseName` is undefined (convertROI.m:18-38) and the command fails | the dialog offers 'current scan' only | Fixed (`matlab=True`) |
| convertROI looks each ROI up by name (:103): for a one-character name viewGet roiNum gives [] and viewGet 'ROI' of [] the current ROI, which is converted (and installed under its own name) instead | by number; the current ROI is put back by number (newROI keeps every ROI's place) | Fixed (`matlab=True`) |
| converting into the current scan of a group without scans installs an ROI without an xform | a warning, nothing installed | Fixed |
| convertROI has no script mode (it always shows its dialog) | `convert_roi(v, params, roi_list=...)`; a destination that is neither a loaded base nor 'current scan' raises | Deviation |
| the dialog's space row of an ROI: the current scan's, the current base's, the first base with the ROI's xform, or 'Unknown/Not loaded'; the voxel size row is added unless the space is the scan's or the current base's -- also when a base is found (its comment says "if we're still here, that means we haven't found the space", but the `break` leaves only the loop); the copy keeps the ROI's name, so newROI's dialog asks for another name or to replace; for 'current scan' only the voxels inside the scan are kept (getROICoordinates); an ROI without coordinates gets the destination's xform after the warning | the same; the rows' names as MATLAB's dialog shows them ('lV1 space' is lV1_space) | Kept |
| Set Group's callbacks set `params.(roiName)` with the ROI's own name: for a name fixBadChars changes (lh.V1_exvivo from File > ROI > Import Freesurfer Label, whose checkbox is lh_period_V1_exvivo) the dynamic field name is invalid, the callback fails and 'all', 'none', 'begins' and 'contains' do nothing (an error in the command window) | the checkbox of that ROI (fixBadChars of its name) is set | Fixed (`matlab=True` raises as MATLAB) |
| 'begins' is strncmp (empty text: every ROI), 'contains' strfind (empty text: none), both case-sensitive; Set Group without ROIs does nothing; OK switches to 'group perimeter' if the ROIs were shown with perimeters, 'group' otherwise ('hide' too) | the same. A field's callback runs when its text changes (core/ui.py FieldCallbacks); a MATLAB edit box may also run it when Return is pressed on unchanged text -- which would re-apply the field after checkboxes were changed by hand | Kept |
| Return in an edit box commits its text and runs its callback; the dialog stays open (mrParamsDialog's Return = OK is the figure's KeyPressFcn, mrParamsDialog.m:46-50, which a key typed into an edit box does not reach) | a text field with a callback of its own -- Set Group's 'begins' and 'contains', and GLM_v2's preprocess field (tryPreProcess) -- the same: Return commits the text, runs the callback and leaves the dialog open (gui/paramsdialog.py `_LiveLineEdit`). A QLineEdit hands Return on to its parents after editingFinished, and QDialog gives it to the default button: Set Group's dialog closed with the callback's result. Return in any other text field of a modal dialog still accepts it (OK), as before | Kept (fields with a callback); Deviation (other text fields of a modal dialog) |
| a modeless mrParamsDialog (one with a callback) has no key handler at all: mrParamsDialog.m:434-435 returns before the KeyPressFcn is set (:466-469), so Return or Esc never ends it | every modeless dialog the same (2026-11-29): Return in any of its text fields -- a lone field, a cell of an array or a string array -- commits the text and runs the callback, and Return elsewhere (a checkbox, a popup, the dialog) and Esc (Cmd-. on macOS) close nothing; a push button with the focus still takes Return (gui/paramsdialog.py `keyPressEvent`). Until then Return in a plain field clicked OK and Esc cancelled, ending what the dialog drives: mlrVol's coordinate dialog closed the viewer, its Controls closed. The dialogs concerned: mlrVol's coordinates and Controls; Display EPI Images; the Flat / Surface Viewer; the 3D Viewer; glmPlot's controls and its time-series EVs; plotConfidenceIntervals; the Spike detector's controller; Edit Stimfile; Edit overlay parameters; Edit base info; Export Slices Parameters; searchForVoxel's 'Look for voxel'. Several are modal in MATLAB (mlrVol's Controls -- no callback, so mrParamsDialog waits in uiwait --, 'Look for voxel' with 'modal=1', Edit base info, the Flat / Surface Viewers' dialogs): there, too, Return typed into a field only commits it, and Esc ends them only when no control has the focus | Kept (text fields); Deviation (Esc in those MATLAB-modal ones) |

## ROI > Transform and Apply MotionComp Transforms (2026-11-28)

GLM_v2's ROI > Transform (Plugin/GLM_v2/transformROIs.m with transformROIFunctions/expandROI.m and
divideROI.m; roi/transform.py) and Analysis > Motion Compensation > Apply MotionComp Transforms
(applyMotionCompTransform.m; analysis/applymotioncomp.py). Validated against literal
transcriptions of the MATLAB code (tests/test_roi_transform.py, tests/test_applymotioncomp.py),
against MATLAB's own motion compensation of the 7T session -- the transforms beside each
MotionComp scan, applied to its Raw scan, give that scan: over all 168 frames of Raw scans 1, 3
and 10, 1 of 377.4 million values differs, by one float32 step (scan 3, frame 118, voxel
(2,84,23): the warped double, 120.8904914855957, lies exactly halfway between two float32 values
and rounds to the even one; MATLAB's lies just beyond); the test checks frames 1-3 written by
compute bit for bit and frames 110-125 within one float32 step, counting the values that differ
-- and by validation/glmv2tools_check.m (suite 'glmv2tools', to run).

**The menus.** The ROI menu has a registry section now (plugins/registry.py REGISTRY_MENUS
'/ROI', between the window's Combine and its Restrict submenu, which is where GLM_v2Plugin.m:265
puts Transform; the window's submenus there -- Create, Add, Subtract, Restrict, Remove, Convert,
Show -- are WINDOW_MENUS: nothing can be registered into them). Transform is the registry item
'transformRoiMenuItem'; Apply MotionComp Transforms is the placeholder 'applyMotionCompTransform'
given its driver.

**ROI > Transform -- transform functions.** MATLAB lists the .m files of transformROIFunctions and
of the folders of the 'roiTransformPaths' preference and evals the one chosen ('User Defined':
any function name typed). Here the functions are Python: expandROI and divideROI are registered,
a plugin registers more (roi/transform.py ``register_transform_function``: one registration), and
'User Defined' names a registered function. In a 'roiTransformPaths' folder ``name.py`` defining
a function ``name`` is loaded -- once per command, not once per ROI -- and called; the help
button reads its docstring without running the file; ``name.m`` is listed as MATLAB lists it, and
choosing it gives the warning of MATLAB's catch, saying that MATLAB code cannot run (as the
'overlayCombineTransformPaths' folders of Combine/Transform Overlays). Duplicate names are listed
once (MATLAB lists a name found twice twice).

**ROI > Transform -- additional arguments.** MATLAB splits the text at commas (strtok: a vector is
written with spaces, '[2 1 1]'), passes each piece that str2num can read as code -- evaluated in
the function call -- and quotes the others. The code is evaluated here by Combine/Transform's
expression evaluator (combine/mexpr.py): numbers and MATLAB expressions of them, as in MATLAB.
MATLAB's str2num evaluates any word that names a MATLAB function, by calling it: ``2,sphere``
gives expandROI the matrix sphere returns and fails (a warning, no ROI), while ``2,cube`` works
(no function cube); here a word the evaluator does not know is text, so ``2,sphere`` works.
Quoted text fails in MATLAB too: str2num gives [] for text, so parseArguments quotes
``'sphere'`` once more (``''sphere''``) and the call does not parse -- a warning, no ROI (MATLAB
R2025b, validation/glmv2tools_check.m, 2026-11-29: ``-1,'sphere'`` installed nothing); here it
is passed as the text. A piece str2num reads but the call cannot ('1 2') fails as in MATLAB.

**ROI > Transform -- the dialogs.** Cancel in the ROI list ends the command (MATLAB asks for the
function again, its popup then holding only the function chosen before; with no ROI loaded
MATLAB asks again and again until the function dialog is cancelled). A script calls
``transform_rois(v, params, roi_list)`` without dialogs (any 'Current Base (...)' is the current
base; MATLAB compares the text with the current base's name). The help button shows MATLAB's help
text (and what mrPyTools does differently) in a text window. The ROIs a function returns are
installed with viewSet 'newROI' -- its dialog asks for another name, or whether to replace, when
the name is taken (expandROI keeps the ROI's name); the current ROI does not change, as in
MATLAB. An error in the function is MATLAB's warning (naming the arguments, as MATLAB's message
does), and the command stops there; MATLAB then skips its redraw although ROIs installed before
the error stay -- the window redraws after every command.

**expandROI.** Fixed by default (``expand_roi(..., matlab=True)`` reproduces MATLAB):

| MATLAB | mrPyTools |
|---|---|
| the cube and square kernels are ``ones(2*margin)``, an even width: convn's 'same' takes the central part from floor(size/2), so a cube of half-side m adds m voxels below the ROI and m-1 above -- the expanded ROI is shifted by half a voxel (a cube of margin 1 grows towards lower x, y and z only; trimming removes the upper layer only) | 2m+1 wide, centred: m voxels on every side |
| a disc or square has the margin [m m 0], and the sign check ``diff(margin>0,2)`` sees the 0 as not positive: every positive margin is refused ("All elements of margin must have the same sign"), so discs and squares only trim | the sign of the two in-plane elements is checked |
| a 3-element margin of a disc or square becomes ``margin(1:2)`` after the warning 'Ignoring third element of margin', and the box computation fails (expandROI.m:67, 3 coordinates against 2 margins) | the third element is ignored (set to 0), as the warning says |
| a sphere or disc of radius m keeps the voxels at a normalized distance strictly smaller than 1, ``sqrt((x/m1)^2 + ...) < 1``: the voxels at the distance m are left out, so a margin of 1 adds nothing (a disc of margin -1 trims nothing), a margin of m adds m-1 voxels along the axes, and a sphere of margin [2 2 1] is a flat 3x3 square | at most 1 -- a margin of m adds m voxels along the axes, as a cube of half-side m does (strel('sphere',m) also includes the distance m) --, compared in integers, (x m2 m3)^2 + (y m1 m3)^2 + (z m1 m2)^2 <= (m1 m2 m3)^2, so that no rounding decides a point at the distance m |
| an element of 0 empties every kernel (0/0 is NaN in a sphere's or disc's formula; ``ones(2*0)`` has a dimension of size 0): a margin of 0 empties the ROI, and a negative margin with a 0 element -- which the sign check lets through -- returns the whole box around the ROI (a 5x5x5 ROI with [-2 -2 0]: 405 voxels) | an element of 0 gives the kernel no extent along that axis: a margin of 0 changes nothing, and [-2 -2 0] trims in the x-y plane only (for a cube, 2*0+1 = 1 already did) |

Kept: a 2-element margin of a sphere or cube, more than 3 elements, mixed signs, and a positive
margin with a 0 element ([2 2 0] for a sphere or cube, [2 0] for a disc: MATLAB's sign check
counts a 0 as not positive; a disc or square covers the x-y plane) are refused with MATLAB's
warnings; an ROI without coordinates, a margin that is not a whole number of voxels and several
ROIs at once ('All ROIs at once') fail as in MATLAB (a warning in transformROIs). The new
coordinates are 3 x N in the order of MATLAB's find over the box (x fastest).

**divideROI.** MATLAB's ``reshape(roisCoords,[3 ...])`` (divideROI.m:52) cannot cut the 4-row
coordinates of an ROI in its native space into 3 rows: in MATLAB divideROI works only with
'Current scan' or 'Current base', whose converted coordinates have 3 rows. Fixed: the first three
rows are used (unique's order is the same). An ROI without voxels -- empty, or outside the scan
when converted to its space -- is skipped with a warning ('(divideROI) ROI <name> has no voxels:
nothing to divide, skipping it'), and transformROIs goes on with the next ROI; MATLAB divides it
into numberX*numberY*numberZ ROIs without voxels (unique of no voxels, rem(0,n) and reshapes of no
elements are all valid, also for 4 rows), which transformROIs installs. ``divide_roi(...,
matlab=True)`` does both as MATLAB does. Kept: matchNumberVoxels defaults to 1, as its code (its
help says 0), dropping the first voxels in x, y, z order; with 0 the voxels duplicated are drawn
with numpy's legacy global generator, the Mersenne twister of MATLAB's rand (``rand=`` takes
another; MATLAB's ``rng(s,'twister')`` is ``np.random.RandomState(s).random_sample`` for s > 0),
but not from MATLAB's state, so a run differs from MATLAB's run as two MATLAB runs do.

**Apply MotionComp Transforms -- three stages.** MATLAB loads each target scan and warps it in one
function (a waitbar per scan), holding the scan twice as double -- 2 GB for a 120 x 120 x 52 x 168
run -- and saves it before the next. Here prepare reads every pair's transforms, motion
compensation params and scan params and says MATLAB's warnings (a pair is skipped when the
motion-compensated scan has no transforms, when their number is not the target's number of
frames, or when the two scans' sforms differ), and checks that the disks have room for the new
scans: their files (503 MB for such a run) plus 64 MB, in the temporary folder (the system's, or
$TMPDIR) and -- when it is on another disk -- in the destination's folder; if not, a warning says
how much is needed and free, and nothing is written. compute warps the frames in the background
with Cancel (one progress bar for all the scans, its text naming the scan), reading a few frames
at a time, and writes each scan's final NIfTI file -- byte for byte saveNewTSeries' (single(), the
same header) -- into a temporary folder: the header first, then each warped frame with an
ordinary write (io/nifti.py NiftiFrameWriter), so memory holds a few frames (about 200 MB for the
7T run, whatever its length) and a full disk is an OSError the job reports, with the temporary
folder removed (a memory-mapped temporary file, as the first version used, is sparse: on a full
disk the write fails outside Python -- SIGBUS on Linux, late or never on macOS). install creates
the destination group if needed and then, scan by scan, moves the file into TSeries
(saveNewTSeries of a file with ``move=True``: a rename on one disk, else a copy after which the
temporary file is removed), adds the scan (viewSet newScan, which saves mrSession.mat) and writes
its .mat file; it reads no time series, so the window does not freeze after the progress bar
closes (the first version loaded each run whole as double there, 2 GB per 7T run; only a copy
across disks still takes its time there -- a TMPDIR on the session's disk avoids it), and each
temporary file is gone as soon as its scan is saved. What is written where: nothing in the
session until install; Cancel or an error during compute leaves nothing anywhere (a job cancelled
after compute had finished removes its temporary folder when it is dropped); if install fails at
a scan, the scans before it stay saved, the failing scan leaves no file in TSeries unless it was
added, and the temporary files left are removed. What MATLAB meets half-way -- after saving the
scans before it -- is found in prepare, before anything is written: a sliceTimeString that is none
of the three (mrErrorDlg 'Invalid slice times'), a motion compensation whose interpMethod is not
ported ('pchip', 'makima'; 'cubic' and 'spline' are accepted since 2026-11-30: this command's
frame-by-frame warp, ``warp_affine_interp3_frames``, hands registration.warp_affine_interp3 an
adapter that reads one frame at a time -- a cubic reads the frames around the ones it needs, a
spline every frame for each warped frame when slice times are corrected, as its time slopes are
global; a target with a NaN (or an Inf, since 2026-12-02) anywhere makes a 'spline' 'linear' for every frame of that scan -- decided once, before the frame loop (2026-12-02: a series is never part spline, part linear) --, its one warning kept by compute and said when
it is done: the row "'cubic' / 'spline' with NaN in the data"), a niftiFileExtension no NIfTI file has, and -- with
``matlab_header=True`` -- a motion compensation base scan that is not a scan of the target group
(MATLAB fails in cbiSetNiftiQform after warping). The session guard asks first
(check_session_file), as the motion compensation commands do.

**Apply MotionComp Transforms -- fixed.** The new scan's qform and sform are the motion-compensated
scan's: its transforms warp each frame into that scan's frame. MATLAB gives it those of the motion
compensation's baseScan *in the target group* (applyMotionCompTransform.m:136-137) -- the same for
motionComp's scans, which carry their base scan's, when the target group's scans correspond (and
the scan2scan check has made sure the two sforms agree) -- but motionCompWithinScan keeps each
scan's own qform and sform (motionCompWithinScan.m:176-181) while its params still name a
baseScan, so MATLAB gives the new scan another scan's sform and misplaces it (in the test, by 5.4
mm). A line in the log says when MATLAB's choice would differ; ``matlab_header=True`` reproduces
MATLAB. Scans that MATLAB's command made from within-scan motion compensations carry the wrong
sform: compare their sform with that of the motion-compensated scan their .mat file's params name.
A motion-compensated scan whose .mat file has no motion compensation params (baseScan,
sliceTimeCorrection, interpMethod) -- e.g. a scan made by this command, whose .mat file holds
applyMotionCompTransform's own params -- makes MATLAB fail at ``motionParams.baseScan``, losing the
scans not yet done; here it is skipped with a warning. The new scan's originalFileName and
originalGroupName are the target scan alone: MATLAB's ``scanParams.originalFileName{1} = ...``
(applyMotionCompTransform.m:192) keeps a target's other originals -- an average's or a
concatenation's -- after the new first one, so the new scan would name scans it was not made from
(mrPyTools' motion compensation does the same, analysis/motioncomp.py). And saveNewTSeries
(io/tseries.py, for every command) removes the file it began if the write fails (MATLAB's
cbiWriteNifti leaves a partial NIfTI in TSeries) or if the scan cannot be added.

**Apply MotionComp Transforms -- not in MATLAB / kept.** 'nearest' interpolation with slice-time
correction is warpAffineInterp3's interpn 'nearest' in MATLAB; analysis/registration.py ports
only 'linear', so it is computed here with interp3's rule (the nearest sample, ties up; badVal
outside [1, n] on any axis) -- glmv2tools_check section C compares it with MATLAB: its case 4
(nearest, 'end of TR') samples one slice halfway between two frames, and interpn is probed at
ties on each axis. With params given there is no dialog (MATLAB shows its dialogs, preset with
the params, even when called with them; ``ask=True``). The scan lists go back as MATLAB's
(applyMotionCompTransform.m:63-95): Cancel, or OK with nothing chosen, in the motion-compensated
list returns to the group dialog (preset with the groups just chosen), in the target list to the
motion-compensated list (the break leaves only the inner loop); the close button of either
list's window cancels. Without a GUI a scan list answers nothing and the command is cancelled
(going back would ask the same questions for ever). Kept: 'motion compensation cancelled' is
mrMsgBox's (a message box when the verbose
preference is 'Yes', else the log); the destination group defaults to the first group (often
Raw); the new scans are named 'Full Motion compensation of <group> scan <n>: <description>';
their .mat file holds evalstr, applyMotionCompTransform's params (with paramInfo after the
dialog), the transforms and tseriesFileName.

## GLM_v2 analysis: the driver and Recompute (2026-11-28)

Plugin/GLM_v2/newGlmAnalysis/glmAnalysis.m is analysis/glmv2/analysis.py, line by line, as the
three stages of notes/05: `glm_analysis(v, params=None, *, just_get_params, default_params,
scan_list, save=True, progress, runner, matlab=False)` (MATLAB's `[thisView, params] =
glmAnalysis(thisView, params, ...)`: the dialogs -- glmAnalysisGUI, analysis/glmv2/dialogs.py --
when no params are given, then `prepare_glm_analysis` (the scans, the voxels to analyse, the slice
blocks, the design, the noise model; changes nothing), `compute_glm_analysis` (the blocks'
statistics, transformStatistic, the analysis struct with its `d` per scan and every overlay; no
mlr, view or Qt: a worker thread in the GUI, with Cancel) and `install_glm_analysis` (viewSet
newAnalysis, the redraw, saveAnalysis into `<group>/<type>/<saveName>.mat`: glmAnalStats,
glmAnal or deconvAnal, merged with an analysis of that name as the overwritePolicy preference
says). Registered in plugins/builtin.py as the analysis `glmAnalysis`: Analysis > GLM analysis
(v2), interrogator glmPlot (plot/glmplot.py), its Recompute GLM_v2's (below). Validation: on
synthetic sessions against least squares computed independently (tests/test_glmv2_analysis.py);
against MATLAB's glmAnalysis for the 14 runs of validation/glmv2_check.m in MATLAB mode -- a box
run and an ROI run again in three blocks (three batches of loads), which MATLAB's runs never use
-- and, for the estimates, in the default mode (tests/test_glmv2_analysis_reference.py, skips until
reference_glmv2.mat is made). On the 7T session (sandbox, 2026-11-28): a 30 x 40 x 3 box in
2.3 s; the whole volume (52 blocks of one 120 x 120 slice, 1680 frames, double) in 111 s, 2.1 s a
block, peak 824 MB; r2 0.355 at the stored erAnal's best voxel (82,34,22), 686,974 voxels with a
value (the erAnal's count).

| MATLAB behaviour | mrPyTools | where |
|---|---|---|
| Statistics (FIX, the user's decision 2026-11-28; section "GLM_v2 analysis: design, HRFs and statistics") | the driver runs the fixed statistics by default -- the effective degrees of freedom of a concatenation (the preprocessing's noise model, built once per scan in prepare from concatInfo and the scan's params.percentSignal -- when that cannot be read, a warning and concatTSeries' default 1), the 'Or' T-equivalent, the adjusted 'Multiple-stage Step-up' p, events kept in their own run, the design detrended like the data (2026-12-06, section "The model detrended like the data") -- and `matlab=True` runs everything as MATLAB does (`statistics_switches`: rdf n - p - 1, sqrt(F), MATLAB's 'Multiple-stage Step-up' map, run spill, makeDesignMatrix without the detrend; mrParamsDefault's contingent popups with `default_params` -- glmAnalysisGUI's `fix_contingent_popups=False`: a task-2, phase-2 analysis recomputed in script mode analyses phase 1, section "GLM_v2 analysis: dialogs"; getEstimates' 'Or' standard-error order for glmPlot). The analysis' params record which: `params.mrpytoolsStatistics` 'corrected' or 'matlab' (Combine/Transform Overlays' field; MATLAB ignores it) -- a record, not a parameter: one given in the params is replaced; `is_matlab_statistics(params)` reads it. View/Modify Params & Recompute recomputes an analysis with the statistics it records -- MATLAB's for 'matlab', dialogs included; the default for 'corrected' and for an analysis without the record (one MATLAB made) -- and saves that record (it switched every analysis to the default statistics, so that with Merge the file held scans computed both ways under one record); `recompute_glm_analysis(v, analysis, save=False)` recomputes without saving | analysis.py |
| GLM_v2Plugin.m:237-238 relabels mrLoadRet's glmMenuItem 'GLM analysis (v2)' and points it at glmAnalysis: MATLAB with GLM_v2 has no menu item for eventRelatedGlm | both items (the user's decision, 2026-11-28): GLM Analysis (eventRelatedGlm) and, after it, GLM analysis (v2) | plugins/builtin.py |
| View/Modify Params & Recompute with GLM_v2 (GLM_v2Plugin.m:623-658, recomputeAnalysisCallback): an analysis whose guiFunction is eventRelatedGUI or eventRelatedGlmGUI is recomputed with glmAnalysisGUI and glmAnalysis (its params converted by convertOldGlmParams), the others with their own functions (with the thisView argument); tseriesFile dropped when the group changed | the same ("GUI = mrLoadRet as modified by GLM_v2"), as one registration: AnalysisType's `recomputes` names the guiFunctions whose Recompute an analysis takes over (plugins/registry.py `recompute_type_of`; a function `recompute` gets the GUI's job runner when the registration is `background`). Visible change: **an erAnal (or eventRelatedGlm's glmAnal / glmcAnal) recomputed becomes a GLM_v2 analysis** -- an erAnal's params give an hrfDeconvolution GLM (convertOldGlmParams: applyFiltering), named as the erAnal (Recompute starts the dialogs from the analysis' own name; MATLAB's glmAnalysisGUI takes the current analysis' name, the same analysis from the menu), type deconvAnal: it replaces the erAnal in the view and is saved as `<group>/deconvAnal/<name>.mat` (the erAnal's file stays) -- as in MATLAB with GLM_v2. FIX (data; the saveAnalysis Merge row below): eventRelatedGlm's r2-only analysis ('glmAnal', named 'glmAnal') recomputed without tests keeps both (Recompute keeps the analysis' name, as glmAnalysisGUI.m:40 does from the menu; glmAnalysis.m:670), so MATLAB merges it into eventRelatedGlm's own file (saveAnalysis.m:78 compares type and group): its other scans keep eventRelatedGlm's d (ehdrste, no nHrfComponents) and scan params (hdrlen, no stimToEVmatrix) under function glmAnalysis -- glmPlot then draws them from the old model and a later Recompute feeds the old scan params to the GLM_v2 dialogs; here saving refuses the merge ("Merge failed"), the file is unchanged and the GLM_v2 analysis stays in the view, unsaved (File > Analysis > Save can rename it) | plugins/registry.py, analysis.py `recompute_glm_analysis` |
| Kept (as MATLAB; seen in the statistics dialog, silent in a headless Recompute): eventRelatedGlm's contrast 'None' or 'All' (eventRelatedGlmGUI.m:50) becomes GLM_v2's `contrasts` (convertOldGlmParams.m:16-21), getGlmEVParamsGUI.m:49-50 counts `size('All',1)` = 1 contrast, getGlmTestParamsGUI.m:16 compares with 'all' case-sensitively, and :19-21 replace the text by `eye(1, numberEVs)`: both recompute as a single T-test of EV 1 (not r2 only, not every EV) | the same: the statistics dialog shows the contrast [1 0 ... 0]; a script's Recompute (no dialog) makes that test, since 2026-12-06 after the statistics dialog's script-mode warning (section "GLM_v2 analysis: dialogs") | dialogs.py |
| The design (getStimvol, the preprocessing, the HRF model, makeDesignMatrix, testDesignMatrix) is made again for every block, its messages with it | made once per scan, in prepare (the same numbers: it does not depend on the data); its messages (getStimvol's, "HRF does not start from zero", "Not enough data in scan ... to estimate all EV components") said once | analysis.py |
| getGlmStatistics' memory question (alloc: askuser at every allocation once the bytes held pass the maxBlocksize preference; No errors '(getGlmStatistics) Analysis aborted') | asked once, in prepare, for the largest block (the same count: the block's d with its data, then the arrays getGlmStatistics allocates), never in compute; No cancels with that message, nothing computed; without a GUI the answer is Yes (the analysis goes on) | analysis.py |
| Permutation tests and permutation-based FWE adjustment: glmAnalysis computes the permutations, then errors (computeRandP is undefined); bootstrap tests, bootstrap FWE adjustment and confidence intervals, TFCE, covCorrection, spatial smoothing, nonLinearityCorrection (hrfDoubleGamma), hrfFslFlobs | not ported (the user's scope, 2026-11-28): refused before anything is read, NotImplementedError naming each (the dialogs already refuse them; scripts' params reach the driver) | analysis.py |
| Crashes on params MATLAB's dialogs do not give, or in rare data: a subset box without its Z row (the dialog's help says "Zs are optional"; subsetBox(3,1) errors), params without subsetBox, a box outside the scan (loadTSeries errors); contrasts, F-tests or componentsToTest that do not fit the design (getGlmStatistics errors in the first block); an EV matrix that does not fit the event types (makeDesignMatrix warns and returns no design: getGlmStatistics errors); outputStatistic without parametricTests (the statistic cell is never made); contrasts without T-tests and without F-tests (makeOverlay indexes a p map never made); scans whose boxes differ in x or z with outputStatistic (cell2mat of the statistics); an all-NaN contrast map (the 95th percentile indexes element 0); a scan params without paramInfo (rmfield of d.varname.paramInfo) | the Z row is the scan's slices, no subsetBox is the whole scan, a box outside is refused with its numbers; the misfits refused in prepare with getGlmStatistics' messages; the analysis stops after makeDesignMatrix's warning; the statistic overlays are made; no P overlay; the scans' values pooled for the T range; range and clip [0 0]; nothing to remove | analysis.py |
| ROI analyses load each load's whole box slab (loadScan) and keep the ROI voxels; loadScan reads the junk frames and drops them | the ROI voxels read a part of a slice at a time (glmv2/rois.py read_box_voxels), only loadScan's frames read -- the same values, in the same order and class | analysis.py |
| (Python only: MATLAB has no lists) values a script puts on the params after `justGetParams` (the pattern `params = glm_analysis(v, design, just_get_params=True, default_params=True)`, then `params.contrasts = ...`) skip the dialogs, which make MATLAB's matrices; a Python list or tuple is saved as a MATLAB cell. Until 2026-12-06 `params.contrasts = [[1, 0, 0], [-1, 0, 1]]` was computed right but saved as a 1 x 2 cell, `restrictions = [[[1, -1, 0], [1, 1, -2]]]` as a cell in a cell, a scan's stimToEVmatrix list as a cell: reloaded, glmPlot raised on every click, View/Modify Params & Recompute replaced the contrasts by eye() and dropped the F-test (or crashed on the stimToEVmatrix), and MATLAB could use none of them (glmAnalysis.m:57-59, glmPlot.m:42-45 expect numeric matrices) | FIX (data, found in the reviews of tutorial 5): the driver (prepare) converts them to MATLAB's forms in both modes -- contrasts a 2-D double matrix; restrictions an n x 1 cell of 2-D double matrices (a list holds one matrix per F-test, a numeric array alone is one F-test); componentsToTest a 1 x n row; each scan's stimToEVmatrix a 2-D double matrix (a dict in scanParams a struct); scanNum a number or a row; one EV name or F-test name given as text a list of it (MATLAB's {'name'}). Text, rows of different lengths and arrays of more than two dimensions are refused before anything is computed ("(glmAnalysis) params.contrasts has rows of different lengths ([2, 1]): a matrix's rows all have one number per column"). With the default statistics the dialogs' counts are then made to describe what is computed, as the dialogs keep them (glmAnalysisGUI.m:296-300) -- numberContrasts = the contrasts' rows, numberFtests = the restriction matrices -- each changed value said in a warning ("(glmAnalysis) params.numberFtests was 0: set to 1, the matrices of params.restrictions (what the analysis computes; a Recompute starts from it)"), so that a Recompute recomputes the same tests (MATLAB's glmAnalysis ignores these fields; with a stale numberFtests a Recompute drops the F-tests; `matlab=True` stores them as given); computeTtests, which glmAnalysis reads, is kept, with a warning when it is 0 with contrasts ("(glmAnalysis) params.computeTtests is 0: the contrasts are not tested (only their values are computed, in 'Add' mode). The design dialog sets it to 1 whenever there are contrasts: set params.computeTtests = 1 to test them" -- a script adding contrasts to a deconvolution's design, made without contrasts, got no test of them without a word). fTestNames of another number than the F-tests (MATLAB errors naming the overlays, after the computation) get the dialog's names 'fTest 1', ... with a warning, in both modes. The column-count error of a restriction now says how F-tests are written | analysis.py `_as_matlab_values`, dialogs.py `numeric_matrix`, `restriction_cell` |
| getGlmStatistics.m:261-262 takes an F-test's numerator degrees of freedom as its restriction matrix's number of rows ("this is provided that contrasts are independent and that they are no more than (regressors -1)"); the statistics dialog only accepts (EVs-1)-row matrices whose rows are pairwise orthogonal, hence independent, but a script's restrictions skip it: [1 -1 0; 0 1 -1; 1 0 -1] (rank 2) gets mdf = 3 and an F computed with the solve of a singular matrix (MATLAB: a singular-matrix warning; numerics.py none) -- the quadratic form is the rank-2 one, so F is 2/3 of what it should be and p too large | FIX (statistic; the user's decision, 2026-12-06: the dialog's check unchanged, scripts may give any full-rank matrix): each F-test as getGlmStatistics expands it (kron the components tested -- in 'Or' mode with several components the contrasts too --, empty EV components removed, rows of zeros removed) must have as many independent rows as rows (MATLAB's rank tolerance); otherwise refused before anything is computed: "(glmAnalysis) F-test 1 ('deficient'): its restriction matrix has 3 rows but rank 2 -- 1 of its rows is a combination of the others. getGlmStatistics counts the rows as the F-test's numerator degrees of freedom (3, where the test has 2), which gives a smaller F and a larger p. Keep 2 linearly independent rows (...). Nothing was computed; glm_analysis(..., matlab=True) computes it as MATLAB does"; likewise a restriction matrix without a non-zero row (MATLAB: F = 0/0). `matlab=True`: MATLAB's computation (mdf = rows), after that text as a warning | analysis.py `_check_f_test_ranks` |
| saveAnalysis always runs | `save=False` installs without saving (scripts, the reference comparison) | analysis.py |
| FIX (data; the main session's call 2026-11-28, open to the user's veto): saveAnalysis' Merge (saveAnalysis.m:77-150) merges the analysis with the file's when their type and group match, whatever function made them -- otherwise "(saveAnalysis) Merge failed. Save analysis aborted." and nothing is written. Types are shared between functions: eventRelatedGlm and GLM_v2's glmAnalysis both make 'glmAnal' (and GLM_v2 recomputes eventRelatedGlm's analyses under their own name), PluginAlt's modelCoranalFromGlm makes 'corAnal' -- the file then holds scans of two models under one analysis, its params and d mixed | an existing analysis made by another function (both `function` fields set and different) takes MATLAB's mismatch path: "Merge failed", the message names both functions and the file; the file is unchanged and the new analysis stays installed, unsaved (File > Analysis > Save asks Merge / Rename / Overwrite). A file without a function field merges as before. `save_analysis(..., fix_function_mismatch=False)` merges as MATLAB (by type and group alone). Every merge the port makes on its own is between analyses of one function (corAnal, eventRelated -- eventRelatedMultiple writes 'eventRelated' too --, eventRelatedGlm, timeSeriesStats, glmAnalysis; the example sessions' corAnal and erAnal files) | edit/filesave.py `save_analysis` |
| loadScan's d.dicom (kept in the analysis' d) | not there (viewGet 'dicom' is ported since 2026-11-29; load_scan does not set it); d.noiseModel (the effective statistics' numbers, glmPlot's standard errors) with the default statistics | analysis.py |
| Kept (visible quirks): getNumSlicesAtATime switches to single precision whenever it would do two rows at a time -- also for a box (or an ROI box) two voxels wide in x, which fits ("Maximum blocksize ... reached. Switching to single precision."), and glmAnalysis keeps the precision for the later scans, while the overlays' NaN volumes take the precision after the loop; reshapeToRoiBox makes ROI analyses' maps double (`NaN(...)`), so their p maps are adjusted in double whatever the precision; a one-EV contrast is named as its EV, and with outputEstimatesAsOverlays it replaces that EV's estimate overlay at install (viewSet newOverlay replaces an overlay of the same name); glmAnalysis' batching of ROI loads counts a load's voxels on the slices from its batch's start (it only groups the loads); the T overlays' range in the statistic's class, the F overlays' in double (`range(2) = min(max(...))` is the maximum); glmAnal.d is 1 x max(scanNum) until viewSet newAnalysis reconciles it; a deconvAnal gets clipAcrossOverlays 1 (isanalysis knows glmAnal and glmAnalStats only); two redraws, before and after saving | as MATLAB | analysis.py |

## Window > New Window: several windows on one session (2026-11-29)

Window > New Window (mrLoadRetGUI.m:1777 newWindowMenuItem_Callback, `mrOpenWindow('',[])`)
opens another mrLoadRet window on the session: gui/mainwindow.py `MainWindow._new_window`, with
core/lastview.py `mr_open_window(last_view=None, figure=window)` for the view. MATLAB keeps a
figure per view (`view.figure`; mlrGuiSet, refreshMLRDisplay, viewGet's GUI branches and getpts
act on the view's own figure; the session, the graph window, the clipboard and the panel list
are shared); here one user interface serves every main window (gui/dialogs.py QtUI, installed as
`mlr.ui` by the first window, joined by the others, put back by the last), and its Qt-free part,
core/windows.py `WindowsUI`, routes a view's `gui_set` / `refresh_display` /
`update_interrogator` / `get_points` / `view_gui_state` to the window its `figure` field holds
(nothing for a view without one: a script's, a deleted one, File > Import > Group's temporary
view) and parents dialogs to the window whose command, redraw or job end runs (else the active
window; not a window whose command waits in a nested event loop, nor a disabled one when another
can take the dialog: `WindowSet.suspended`, `current`). viewGet's GUI branches (alpha,
overlayMin/Max, curClippingOverlay, clippingOverlayList, colorBlending) read the view's window's
widget values (`mlr.ui.view_gui_state(v)`; with one window, or none, the same as before). The
job runner (core/jobs.py, gui/jobs.py) is shared: `JobRunner.stop` cancels the job of a closing
window's view and keeps the runner for the others (gui/jobs.py keeps a runner whose worker
outlives the wait in `_ORPHANS`). Window > New Window joins the asking window's user interface
whatever `mlr.ui` is meanwhile, and every main window is deleted when it closes
(WA_DeleteOnClose; the first one too, gui/app.py: closed while another stays open it was only
hidden, keeping its 3-D scene, image and GPU buffers). While a window's command waits half-way
in a nested event loop, quitting, closing that window and the other windows' session commands
refuse (`WindowSet.busy_window`; the rows below).
Tests: tests/test_windows.py (Qt-free: routing, the asking window, nested loops and busy windows,
the GUI branches, New Window's view, closing, the runner's stop, Delete Scan with another
window's view on the group) and tests/test_gui.py (two windows on the example session and on
synthetic ones: the menu item, routing, Close Window, one analysis at a time and the cancelled
message, a worker outliving the stop, File > Quit and its Cancel, the application's Quit event,
the graph and scene windows' Quit, a floating dialog and a busy window refusing, New Window
failing half-way, the plugin panel per window).

| MATLAB | mrPyTools | |
|---|---|---|
| New Window: newView (the next view number; a deleted view's number is not reused), a mrLoadRetGUI figure, mlrPlugin's installs for the view, then loadAnatomy -- mrLastView.mat is not read: the first `Anatomy/*.img` (a volume coronal at its middle slice; on the example session the left WM surface, `*_left_WM`), the last group (only when an anatomy loaded), no analyses or ROIs, ROIs 'all perimeter' with labels (mrOpenWindow.m:19-25, 74-75, 101, 211-245) | the same; Interrogate Overlay off and the arrow keys off in the new window (each window has its own), its --read-only the asking window's | Kept |
| every mrLoadRet figure opens where mrSetFigLoc saved the last one's position (mrOpenWindow.m:30-35): the new window covers the old one exactly | the asking window's size, 30 pixels right of and below it (the port saves no window position) | Deviation (placement) |
| per view: the bases, group and scan, analyses and loaded analyses, ROIs, display settings, MLR.interrogator{viewNum}, the plugins' panel controls; shared: MLR.session and MLR.groups, MLR.graphFigure (and named figures), MLR.clipboard, the preferences | the same (the 3-D viewers and scene windows are shared too) | Kept |
| viewSet's session-level cases call mlrGuiSet for every live view (a group added, renamed or deleted; scans added or deleted for the views on that group: viewSet.m:225-230, 263-268, 306-330, 640-650, 686-692) but refreshMLRDisplay only for the calling view: another window keeps its old picture -- a group deleted in one window moves another window's view to the next group (deleteGroup's loop) without redrawing it, an analysis reconciled after a scan was deleted shows its old overlays -- until something redraws it | the same mlrGuiSet calls reach each view's window; besides, after the menu commands that can change what another window shows -- the registry's items (the Analysis, Plots and Overlays menus, Edit > Scan, File > Import / Export, ...), the Edit and ROI menus' commands, File > ROI > Load, the Transforms dialogs -- and after Preferences (every window draws with them), the other windows resync and redraw. The window's own controls and the items that change only its view (the popups and sliders, View > Remove Base Anatomy / Analysis / Overlay, File > Base anatomy > Load, File > Analysis > Load, ROI > Show, the ROI tools) redraw only that window | Deviation (display only) |
| reconcileAnalyses reconciles the other views' analyses on the group without their d (viewSet.m:2560-2585: `MLR.views{v}.analyses{a}.params = feval(analysisReconcileFunction,curGroupName,analysisParams)`, where the calling view's d is reconciled with its params, :2540-2545), and deleteScan tells another view's window only the new number of scans (viewSet.m:686-692: mlrGuiSet 'nScans', whose scan box then shows min(curScan, nScans) while view.curScan stays). With two windows on a group, Delete Scan in one leaves the other's view with a d numbered by the old scans -- eventRelatedPlot and glmPlot read viewGet d of a scan: they plot the deleted scan's, or the next scan's, responses, and a later reconcile with d (newAnalysis, when that view comes back to the group) pairs the renumbered params with the old d -- and with a current scan that may be past the end (scan 2 of 1 after a second delete) | the other views' d is reconciled with their params, as the calling view's; their current scan moves as the calling view's does (one back when it was after the deleted scan or the last one): they show the scan they showed, never one past the end (for viewSet newScan their d is reconciled too: one entry longer, the same values). core/viewset_analysis.py reconcile_analyses, viewset_session.py _set_deletescan | FIX (data; `core.viewset_analysis.MATLAB_OTHER_VIEWS = True` reproduces MATLAB) |
| dialogs (questdlg, mrParamsDialog, uigetfile, mrWaitBar ...) belong to no figure; mrWarnDlg prints in the command window | parented to the asking window -- the one whose command asks, else the active one; not one whose command waits in a nested event loop (getpts, a floating dialog, a progress bar: what runs inside that loop asks for its own window), nor a disabled one (a window floating a dialog) when another can take the dialog --; application-modal, as Qt's exec makes them (a dialog whose fields drive a 3-D preview floats beside its disabled window); the synchronous commands' progress bar is window-modal (on macOS a sheet on the window) while one window is open and application-modal while several are; the asking window's status bar shows the warning; a modeless dialog of a window that closes goes on with another window | Deviation (GUI) |
| the window's close button runs mrQuit on every mrLoadRet window (mrOpenWindow.m:24 sets each figure's CloseRequestFcn to @mrQuit): all of them close, MLR is cleared, and mrLastView.mat gets the view of the window opened last (mrQuit.m:40-58: 'Multiple open views found. Using last view opened for mrLastView') -- not necessarily the one clicked or worked in: after New Window, closing the new window with its close button saves its view (the first anatomy, no analyses, no ROIs) as mrLastView.mat, and the next start opens there | the close button and Window > Close Window (Cmd-W, the port's own item) close only that window while others are open, as MATLAB's figure DeleteFcn does (mrLoadRetGUI.m:173-178: deleteView): its view is deleted (its panels with it), an analysis computing for its view is cancelled (nothing installed; another window's goes on; the 'cancelled' message goes to the window that goes on), its interrogator ends (searchForVoxel's continuous mode), nothing is saved. Closing the last window is mrQuit: the unsaved-changes question (the port's guard), its view saved as mrLastView.mat (unless --read-only), the graph and scene windows closed, the session closed. A window in the middle of a command does not close (the busy-window row) | Deviation (his decision of 2026-11-30: a window closes alone) |
| File > Quit: `mrQuit(1,v)` with the window's own view (mrLoadRetGUI.m:1012-1017): mrLastView.mat of that view, every window closed, MLR cleared | the same: one unsaved-changes question for the session, the other windows close first (their views deleted, nothing saved), mrLastView.mat is the Quit window's view (unless --read-only); Cancel at the question closes nothing. Refused while a window is in the middle of a command (the busy-window row) | Kept |
| the figures belong to MATLAB, and quitting MATLAB (Cmd-Q, the Dock) is MATLAB's own business (quit, finish.m); closing an mrLoadRet figure runs its CloseRequestFcn, mrQuit (mrOpenWindow.m:24), which saves mrLastView.mat of the view opened last (mrQuit.m:40-58) and deletes every figure | the application's Quit -- the Dock's Quit, logging out, Cmd-Q while a window without a Quit item of its own is in front: QEvent::Quit, which Qt answers (QApplication::event) by closing every top-level window in no particular order, each main window as one of several but the last, which asks (Cancel left one window open, mrLastView.mat that of whichever closed last) -- is taken by the main windows' application event filter: File > Quit of the asking window (the active main window, else the one activated last), once -- one question, every window closed, mrLastView.mat that window's view (unless --read-only). Cancelled or refused, the event is ignored: the application stays, logging out is cancelled. The graph and scene windows' File menus have Quit (Cmd-Q; on macOS in the application menu while they are in front), the same (gui/dialogs.py request_quit); the scene windows' File menu has Close Window (Cmd-W) too | Deviation (GUI) |
| a synchronous command's mrWaitBar calls drawnow (mrWaitBar.m:33) and a modal mrParamsDialog waits in uiwait (mrParamsDialog.m:472): MATLAB runs other figures' callbacks there, half-way through the command -- File > Quit in another window (mrQuit: every figure deleted, MLR cleared), Delete Scan or Delete Group of the group an Average is reading, another Average -- after which the command fails or works on a changed session | while a window's command waits half-way in a nested event loop -- its synchronous progress bar's processEvents (Average, Concatenate, motion compensation), a dialog floating beside it (GLM_v2's scan dialog, Set Group, the imports' previews), getpts' point picking (Calculate Distance) -- the window is busy (core/windows.py `WindowSet.busy_window`: its code is on the stack, or a command of it is counted): File > Quit and the application's Quit refuse ('Quit stopped: ...' in the status bar), the busy window does not close ('Close stopped: ...'), and the other windows' commands that change the session or open windows refuse ('Another window is in the middle of a command ...': the registry's items that are not concurrent -- the analyses, Average, Concatenate, motion compensation, Delete / Add / Paste Scan, the imports --, the Edit and ROI menus' commands, the Transforms dialogs, Save mrSession, Preferences, New Window); the controls, the ROI tools, the plots and File > Print... still work, and an analysis' end waits. With several windows open the synchronous progress bar is application-modal, so no window's menu runs anything under it. Closing a window, or quitting, while it picks points waits for Esc (one window too) | Deviation (data safety) |
| mrSaveView writes MLR.panels -- every window's panels -- as viewSettings.panels, and mrOpenWindow hides a panel by name for each entry whose visible flag is off: with two windows, a panel hidden in either window comes back hidden | the saved view's own panels (as with one window, "mlrAnatomy plugin" above) | Deviation (as before) |
| one thing at a time (MATLAB's one thread: an analysis blocks every window) | one analysis at a time across the windows: while one computes -- started from either window -- every window's Analysis items are disabled (the plots stay enabled), and its end waits while any window is half-way through a command, picks points or has its code waiting in a nested event loop | Kept (generalised) |
| a plugin's install registers its viewSet callbacks again for every window (MLR.callbacks appends): mlrAnatomy's baseChange / curBaseChange then run once per window opened at every base change of any view (each refreshes that view's own panel) | the same | Kept |
| each window's title is '<session>: <scan description>', without a number (NumberTitle off) | the same (with the session's path) | Kept |
| MLR.interrogator{viewNum} stays after deleteView | goes with the window's view | Deviation (clean-up) |
| no read-only mode: every command writes what it writes (and mrQuit saves mrLastView.mat) | `python -m mrpytools.gui <session> --read-only` (also `mrpytools gui <session> --read-only`; his decision of 2026-12-02): **nothing is written into the session**, by any window of the process -- the flag is the session's (core/mlr.py `mlr.read_only`; set by gui/app.py and by a read-only window when it opens its view, by a script with `open_session(folder, read_only=True)` or `mlr.read_only = True`; Window > New Window's windows are read-only too) **and sticks to the session's folder for the rest of the process** (2026-12-07): closing a session open read-only -- the last window closed (mrQuit), the last view deleted, close_session -- remembers its folder, and opening it again -- `open_session(folder)`, also the implicit reopen of a call that finds no session open (mrGlobals: the current folder's; a second mrDispOverlay window, a script's next call) -- is read-only again, with the warning '(open_session) <folder> was open read-only in this process: opened read-only again -- open_session(<folder>, read_only=False) to write'; `open_session(folder, read_only=False)` makes it writable and forgets it, a session closed writable is forgotten (until then the flag was cleared with the session: a script's second window, or its call after the window closed, was writable again, and closing that window wrote mrLastView.mat into the session). **Refused before they run** -- no dialog, nothing computed; the status bar says "<title>: not run -- the session is open read-only (--read-only), and it writes into the session. Open the session without --read-only to run it." -- with their items enabled (a greyed item reads as not ported here): the registry's items marked `writes_session` (plugins/registry.py `read_only_refusal`): every analysis -- Time Series Statistics, Correlation Analysis, Event Related Analysis, GLM Analysis, GLM analysis (v2), pRF Analysis (v2) --, the four Motion Compensation items and Apply MotionComp Transforms, Average and Concatenate Time Series, Spike detection when it would compute and save the spike information (a stored one is shown), File > Import > Group and Time Series, Edit > Scan > Add / Paste / Delete Scan, Edit > Scan > Transforms > sform and scan2base (a scan's transform is mrSession.mat's), Link / Unlink Stimfile; a click with the makeFlat interrogator; the window's own items that write (gui/mainwindow.py `_session_actions`): File > Base anatomy / Analysis / Overlay / ROI > Save items (Save All, Save Many, ...), Write Readme.txt, Save mrSession, Edit > Edit mrSession, Edit > Group > New / Delete / Edit Group. **Shown, then refused**: View/Modify Params & Recompute opens the analysis' dialogs with its parameters -- corAnal's, GLM analysis (v2)'s (also for the GLM and event-related analyses it takes over); pRF's only shows them anyway -- and refuses only the recompute after OK: "View/Modify Params & Recompute: <analysis> not recomputed -- the session is open read-only (--read-only), and recomputing writes into the session (its parameters were only shown: nothing was computed or saved). ..." (plugins/registry.py `recompute_analysis`: the computation the analysis hands the job runner is refused; a plugin's recompute that computes without the job runner is refused before its dialog); Cancel cancels quietly. **In memory only**: Edit > Base Anatomy > Transforms > sform and base2scan change the base as Paste sform does -- a base lives in the view, not in mrSession.mat -- and skip MATLAB's incidental saveSession: "Changed the sform of <base> (sform code 1; in memory only -- nothing saved: the session is open read-only (--read-only); File > Base anatomy > Save As... can write the base outside the session's folder)". **Below the commands** every writer the window can reach refuses whatever calls it (io/writeguard.py, installed by core/mlr.py, lists them): mrSession.mat, check_session_file, saveAnalysis / saveOverlay / saveAnat / saveROI, saveNewTSeries and the copies, links and moves into a group, viewSet's setters that change mrSession.mat (newGroup, renameGroup, deleteGroup -- before its question --, newScan / updateScan, deleteScan, stimFilename: before the session in memory changes), mrLastView.mat, and any MAT / NIfTI / TIFF / .obj file, mlrImageSave (mlrVol's Save and Save alignment), Edit Stimfile's Save, pRF's saveStimImage (a stimfile reached through a link too), mrSliceExport (Export Images), mrReadme, mlrImportFreesurferLabel's saveDir or a graph window's Save As... for a path inside the session's folder -- compared as written, with symbolic links resolved, and as the file system sees it: the folder's device and inode against the path's and each of its folders' (macOS's /System/Volumes/Data/... firmlink of /Users, a name in another Unicode normalization), and a hard link to a session file -- raise ReadOnlySessionError: a warning in the status bar, no error dialog (also from a dialog's button, without the '(uncaught exception)' of the global hook), and nothing written, not even a temporary file or an empty folder. **Refused wherever they write**: makeFlat's flat patch and Import FreeSurfer subject's conversion (freeSurfer2off, writeOFF, saveVFF, mri_convert's NIfTI), which go into the subject's surfRelax folder -- outside the session, at work the NFS master copy of his FreeSurfer subjects (io/writeguard.py `anywhere`). Kept: what only reads (the plots, the viewers, Info, Dicom Info, Edit Stimfile's and mlrVol's views, Print), what changes the view in memory only (loads, the ROI tools and ROI menu, Combine/Transform Overlays -- its exportToNewGroup refused when chosen --, ROI > Transform, Import Overlay, the base and ROI imports, Use current scan, Make plane, the Edit menu's Copy / Paste / Edit / New Analysis items, Paste / Copy sform), the preferences (~/.mrDefaults.mat: Preferences, Select Plugins) and the files the user names outside the session's folder (File > Export, Base anatomy > Save As..., Export surface, mlrVol's Save, Edit Stimfile's Export). **Main-session calls of 2026-12-02, open to his veto**: View/Modify Params & Recompute shows the parameters in a read-only window and refuses only the recompute, as Spike detection shows a stored result and refuses only to compute (there would be no other way to read a corAnal's, GLM's or event-related analysis' parameters there); the base Transforms change the base in memory without saving (Edit > Scan > Transforms stay refused); makeFlat and Import FreeSurfer subject's conversion stay refused although they write outside the session ("nothing written into the session" read as "nothing of the session's data written": the surfRelax folder is the NFS master copy) | Deviation (data safety) |
| -- (MATLAB has no read-only mode; mrGlobals takes the current folder's session whenever MLR has none) | (2026-12-08) once any session has closed read-only in the process, an **implicit** open -- `new_view()`, mrDispOverlay's window, any call that finds no session open (core/mlr.py `mr_globals`) -- opens **any** current folder's session read-only, with the warning '(mrGlobals) No session was open: opened the current folder's session, <folder>, read-only -- a session was open read-only earlier in this process (<folders>). To work on a session open it yourself: open_session(<folder>, read_only=True), or read_only=False to write' (a folder whose own session closed read-only was already reopened read-only, by the row above, with open_session's warning). Why: a script that opened one session read-only by path, whose window was then closed, would otherwise open the current folder's session -- another session, writable -- at its next call, and closing that window wrote its mrLastView.mat. An explicit `open_session(folder)` is not affected (writable unless that folder's session closed read-only); `open_session(folder, read_only=False)` opens a folder writable | Deviation (data safety) |

## Edit > Scan > View in mlrVol (2026-11-29)

Edit > Scan > View in mlrVol (mrLoadRetGUI.m:2790 scanViewInMlrVolMenuItem_Callback, `mlrVol(v)`;
mrUtilities/File/mlrImage/mlrVol.m): plot/mlrvol.py `view_in_mlrvol_command`, `mlr_vol` (any
image: `mlr_vol(filename)`, `mlr_vol(data, h)`, `mlr_vol(v, 'scanNum=2')`, two images for the
alignment mode) and `MlrVol` (MATLAB's `gVol{sysNum}`, a method per callback); the mlrImage
functions it uses in io/mlrimage.py (`xform_plan` / `image_xform` = mlrImageXform, `orient_plan`
= mlrImageOrient without the data, `image_save` = mlrImageSave, `header_disp_text` =
mlrImageHeaderDisp, `header_edit` / `set_xform` = mlrImageHeaderEdit, `mlrnum2str`,
`make_rot_matrix_3d`). The three views are a FigureSpec (a row per volume) with click and move
handlers; the figure's uicontrols are the modeless 'mlrVol coordinates' dialog, MATLAB's 'mlrVol
Controls' another. Always enabled, as the .fig's; it only reads (its Save asks for a file).
Validated against literal transcriptions of the MATLAB code (tests/test_mlrvol.py: every pixel of
every view maps back to the voxel it shows, for six kinds of qform) and by validation/mlrvol_check.m
(suite 'mlrvol'): mlrVol's own state, images (subimage's CData) and fields for eight
headers, mlrImageXform / mlrImageOrient, mlrnum2str, View in mlrVol on the example session, the
Controls driven through mrParamsDialog's callbacks, and the two-volume mode. His R2025b run of
2026-11-30 agrees in all 8 tests (two alignment steps compared without their second row, which
MATLAB's harvest does not hold: the displayInterpolated row below).

| MATLAB | mrPyTools | |
|---|---|---|
| mlrVol(v): the current scan's file (viewGet tseriesPathStr), every frame, junk frames included; no scan: '(mlrImageParseArgs) Could not find tSeries in view', nothing opens; a missing file: nothing opens | the same; the messages in the status bar ('(mlrVol) Could not load <file>' for a missing file) | Kept |
| mlrImageLoad reads the whole series as doubles (2.4 GB for the example session's Averages scan, 10 GB for the 7T Concatenation) and every transformation copies it | the frames are read from the file when shown (memory-mapped, two kept: one 7T frame is 6 MB) and transformed frame by frame (io/mlrimage.py FrameOp); the same doubles | Deviation (memory) |
| the views (dispVolume, prepareImageForDisplay, mlrVol.m:514-689): the slice clipped where fewer than 0.2% of its voxels lie beyond a bin of its 1000-bin histogram (clipImage), `ceil(256*(x-min)/(max-min))`, a constant slice white (0 if all zero: NaN), transposed and flipped by updateVolAxisInfo so that the views are sagittal (nose right), coronal and axial (left on the left: the neurological convention, mlrVol.m:2083-2086), subimage with gray(256), `axis image`, the axis labels ('left <- X -> right' ...), the title '<file>: Sagittal (<cols>x<rows>)'; a one-slice image's sagittal slice is a row (squeeze of `data(x,:,:)`) | the same numbers and labels (tests/test_mlrvol.py, mlrvol_check.m section A) | Kept |
| subimage converts with ind2rgb8: a NaN pixel (index NaN) shows as the first colour (assumed: the MEX's cast; mlrvol_check.m section A has a NaN voxel) | the first colour (black) | Kept (to be confirmed by the check script) |
| the axes keep their tick marks without labels (`set(a,'XTickLabel','')`, YTickLabel) | no x ticks; the y axis still shows numbers (plot/figure.py has no `yticks`: requested; plot/mlrvol.py passes `yticks=[]` once Panel has it) | Deviation (display) |
| the figure's uicontrols under the views: a field per coordinate with < > buttons, the axis buttons ('X', 'Y', 'Z', 'Volume': they animate), 'Value', the extra fields ('Mag X' ...), Controls, Close; the figure 'Figure <n>'; the pointer a crosshair over the views; Return in a field runs its callback only (an edit box) | the 'mlrVol coordinates' dialog: the same rows (the buttons read 'Animate X' ...), its OK / Cancel / close button close the viewer, as Close; Return in a field applies it and the dialog stays, Esc closes nothing (a modeless dialog has no key handler: gui/paramsdialog.py; until 2026-11-29 Return clicked OK and closed the viewer); the window 'mlrVol: <file>', the dialogs 'mlrVol coordinates: <file>' and 'mlrVol Controls: <file>' (two displays' dialogs told apart; MATLAB has one parameter dialog at a time); the pointer unchanged; an extra field shows its number as the dialog writes numbers ('100' where MATLAB's sprintf('%0.1f') writes '100.0') | Deviation (GUI) |
| the mouse over a view fills the X, Y, Z fields, the value ('%g', as a uicontrol shows a number) and the extra fields; off the views (getMouseCoord empty) they show the cursor's again | the same over a view's panel; between and outside the panels the graph window reports no move, so the fields keep the last voxel until the mouse is over a view again; an edit of a field takes the other coordinates from the cursor -- what MATLAB's fields hold when the pointer is off the views | Deviation (GUI) |
| a click on the second row (two volumes) is mapped onto the first row's axes (getMouseCoord, mlrVol.m:419-430): outside its image, nothing | nothing | Kept |
| textHandler with a coordinate out of the volume (mlrVol.m:166-171) sets the X field to each coordinate in turn: X shows the last coordinate (the frame) and the field typed keeps its number | each field shows its coordinate again; `matlab=True` reproduces MATLAB | Fixed (a wrong number in the X field) |
| a coordinate field's < > buttons (incdecHandler, mlrVol.m:189-218) check the range before setting the field: a step out of the volume does nothing, the field keeps its number, textHandler is not called; an extra field's buttons always set it and run textHandler(-1) | the same, also with `matlab=True` (the dialog's arrow buttons reach `MlrVol.incdec`: gui/paramsdialog.py's `stepping` tells an arrow from typing). Until 2026-11-29 the arrows went through textHandler, so with `matlab=True` an arrow at the edge wrote the frame into the X field | Kept |
| a coordinate typed as NaN errors (`data(NaN,...)`), text that is no number too (str2num gives []) | refused: the field shows its coordinate again | Fixed (crash) |
| 'Canonical magnet' (loadVolume, mlrVol.m:1941-1946): `vol2mag*shiftOriginXform` -- the canonical volume's own xform applied to this image's voxels, right only for the canonical itself; the example session's time series carry a base .mat with the canonical's vol2mag, so View in mlrVol shows 'Mag' coordinates that belong to no voxel | `sform*shiftOriginXform` -- the canonical magnet coordinates the sform gives, the chain the 'Talairach' entry composes (`vol2tal*inv(vol2mag)*sform*shiftOriginXform`); without an sform no 'Canonical magnet' entry (the image's canonical coordinates are not known -- Talairach already needs an sform; the entry appears once an sform is set, Edit header); `matlab=True` reproduces MATLAB, with or without an sform | Fixed (data: coordinates read off) |
| the extra spaces are computed once, at load (mlrVol.m:1930-1952): after Swap / Flip / Shift / Rotate / crop (adjustVol, :1103-1148), Convert to LPI (:1153-1181) or Edit header (:1049-1076) the 'Tal' / 'Mag' fields apply the old header's xform to the new voxel numbers -- after a flip, the coordinates of the mirrored voxel | computed again from the header as it is now (the space shown kept by name; 'Aligned volume' kept); `matlab=True` keeps the load's | Fixed (data: coordinates read off) |
| the Swap and Flip buttons: mrParamsDialog gives a push button's callback the button's value, its initial 0 until the callback's return value 1 has been stored (mrParamsDialog.m:527-548, mrParamsGet), and adjustVol uses that value as the command's (mlrVol.m:1113): the first press runs `mlrImageXform(...,'swapXY',0)` -- nothing changes (only the one-time note shows) -- every later press swaps; the values live in the dialog's varinfo, so the first press after the Controls are opened again is a no-op again | every press transforms; `matlab=True` reproduces the first press's no-op, in each Controls dialog anew | Fixed (a click lost) |
| shiftY and shiftZ call adjustVol with 'shiftX' (their callbackArg, mlrVol.m:1001-1002): shiftX's value (0) -- nothing moves, the field keeps its number | they shift Y and Z; `matlab=True` reproduces MATLAB | Fixed |
| a transformation to the image only while the shift key is held (adjustVol's CurrentModifier, :1116); every step of the alignment listed with the shift key (dispAlignment, :1216) | a checkbox each: 'applyToHeader' in the Controls of one volume, 'dispAllSteps' in the alignment Controls | Deviation (GUI) |
| after a transformation the coordinate is moved by mlrImageXform's xform (new to old voxel numbers, applied to the old coordinate: :1133-1135): a flip lands two voxels off the mirrored voxel, a crop adds a translation in mm (clamped); the coordinate fields keep their old numbers until the mouse moves | the same coordinate; the fields show it | Kept (the fields: Deviation, display) |
| an animation (buttonHandler, :248-275) keeps its own copies of the coordinate and of the volume: a transformation made in the Controls while it runs leaves them stale -- after Swap XZ the cursor jumps back to the old numbers, after a crop the copy's coordinate lies outside the volume (MATLAB clamps the cursor and reads the value from its copy) | a transformation (the Controls, Convert to LPI, Edit header) stops the animation, and each step starts from the volume's coordinate as it is (until 2026-11-29 the port kept a copy too: after a crop, reading the value failed with an IndexError) | Fixed (crash) |
| Convert to LPI keeps the coordinate's numbers (another voxel when the axes change) | the same | Kept |
| mlrImageXform's rotation turns the data about voxel `dim/2` (1-based, :147-166) but the qform and sform about `dim/2` in the 0-based coordinates they take -- voxel `dim/2+1` (:169-170): a rotated image's header is off by `(I-R)*[1 1 1]'` voxels (up to two voxels for 90 degrees) | the header turns about the data's centre; the data as MATLAB's; `matlab=True` reproduces MATLAB (io/mlrimage.py xform_plan) | Fixed (data: a saved header) |
| the crop (adjustDims, :239-250) moves the qform's origin, not the sform's | both move; `matlab=True` reproduces MATLAB | Fixed (data: a saved header, the Talairach and canonical coordinates) |
| a crop of an image without a qform errors (`[] * [xMin yMin zMin 1]'`, :245); a rotation with applyToData=0 errors (rotMatrix undefined, :170); the shift and rotation of a 4-D image error (interpn is given three coordinate arrays for four dimensions, :136, :165) -- the Controls' shift and rotate fields fail on every time series -- and of a one-slice image (griddedInterpolant needs two points per dimension; to be confirmed by mlrvol_check.m section B) | the crop leaves the qform empty; the header turns; every frame is shifted or rotated; a one-slice image too; `matlab=True` raises where MATLAB errors | Fixed (crash) |
| interpMethod 'cubic' or 'spline' (the interpMethod preference) for a shift, a rotation, the alignment overlay, the tethered volume's slices | all four (render/imgproc.py interp3, render/interpn.py; since 2026-11-30 -- before, 'cubic' and 'spline' fell back to 'linear' with a message, and until 2026-11-29 they raised NotImplementedError); only a preference file edited to 'pchip' / 'makima' still falls back to 'linear' with a message. A shift or rotation with the preference at 'cubic' / 'spline' prepares the frame once per block of slices (a spline: 8 times the frame); a 'spline' of a volume with NaN (or Inf, since 2026-12-02) is 'linear', with a warning (fixed by default, 2026-12-01: the row "'cubic' / 'spline' with NaN in the data") | Done (compared with MATLAB, interp_check.m, 2026-12-01: MATLAB's rules, render/interpn.py; 'cubic' beside a NaN and 'spline' of data with NaN: the row "'cubic' / 'spline' with NaN in the data") |
| shift and rotate arguments given with the file name (`mlrVol('x.nii', 'shiftX=0.5')`): mlrImageLoad passes its own default interpMethod 'linear' (mlrImageLoad.m:39, :195), not the preference | the same (until 2026-11-29 the interpMethod preference, 'nearest' by default) | Kept |
| Save volume: uiputfile ('Nifti format' or BSI stimulate format), starting at the volume's file, then mlrImageSave -- the file's own datatype (its NIfTI header's), and `<name>.mat` with the header's base when it has one (mlrImageHeaderSave), written in place: the .mat first, a '.gz' name's old file deleted first and `<name>.nii` written and gzipped beside it (mlrImageSave.m:27-40, :86-89); saving over the file shown replaces it (MATLAB holds the data); Save alignment's dialog starts at the second volume's file | the same names (a '.gz' name is a .nii.gz, 'x.img.gz' too, as MATLAB's; a dot in a folder's name does not count as the extension, MATLAB's getext takes it), written frame by frame (an integer datatype in one piece, up to 256 MB) into a temporary folder beside the target and moved onto it once complete (io/mlrimage.py image_save): a failed save -- a full disk, a frame that cannot be read -- leaves the old files as they were, and a file beside a .nii.gz is not touched. No file an open mlrVol display reads -- in any display, compared by identity (device and inode), so a hard link, a symbolic link or a case variant of the name (the Mac's case-insensitive disk) counts -- nor the .mat holding a shown image's header, is written over: a warning, nothing written (until 2026-11-29 the names' realpaths of the current display only were compared: on the Mac a case variant of the shown time series' name passed, the writer emptied the file and its clean-up deleted it; saving scan.img as scan.nii rewrote scan.mat). Save alignment may write over the second volume's own file when its frames are read straight from it (no load-time transformation, not complex): the display reads it again (refused until 2026-11-29). BSI stimulate format not offered | Deviation (data safety) |
| Edit header (editVolHeader, :1063-1065): mrParamsClose first -- one parameter dialog at a time -- so the Controls go and are opened again with the button | the Controls stay open | Deviation (GUI) |
| Display header: mlrImageHeaderDisp prints the header in the command window (also at every load with verbose 1) | a text window (at load: `mlr.disp`, the log and the terminal) | Deviation (GUI) |
| closeHandler saves mlrVolDisplayControls (whether the Controls were up: OK takes them down, Cancel leaves the preference on) and mlrVolOverlayAlpha into ~/.mrDefaults.mat at every close, and the figure's position (mrSetFigLoc 'mlrVol') | the two preferences the same; the position is not saved | Kept (placement: Deviation) |
| oneTimeWarning's note at the first transformation: a warning dialog when the verbose preference is 'Yes', else printed | the same (`mlr.warn` / `mlr.disp`) | Kept |
| two volumes, `mlrVol(file1, file2)` (no menu item in mrLoadRet: the command line): the second tethered to the first through getVol2vol (sforms, else qforms, else the centres in register, else the identity), its slices interpolated on the first's slice grids (interp3, the interpMethod preference, NaN outside), a second row (its own slices through the matched voxel, or the interpolated ones), a hot(256) overlay with AlphaData on the first row, the alignment Controls | `mlr_vol(file1, file2)` (API only); the overlay blended into the first row's image (what the screen shows of MATLAB's two images); the rest the same | Deviation (display) |
| setTetheredCoord caches the interpolated slices under the second volume's own coordinate (`coord` is reassigned, mlrVol.m:779, 784) but looks them up under the first's (:760), and its 'already updated' test compares the same two (:755): going back to a voxel numbered as an earlier match shows another voxel's overlay, and moving straight to the voxel numbered as the current match keeps the old slices; after a cache hit `coord` is not reassigned, so 'set the coordinate' (:788) gives the second volume the first volume's coordinate, frame included (getMatchingSlice sets it again unless displayInterpolated) | the slices kept under the first volume's coordinate and the second's frame, and recomputed when that pair changes; the second volume keeps its own coordinate; `matlab=True` reproduces MATLAB, the coordinate takeover included (mlrvol_check.m section G records coord2) | Fixed (data: overlay slices of another voxel) |
| adjustAlignment's first line `alignmentSteps(end+1).name = ...` works on the `{}` loadVolume makes (:1503, :1990): the empty field takes the struct, every alignment button and field works (mlrvol_check section G, R2025b) | the same, also with `matlab=True` (until 2026-11-30 the port took MATLAB to error there, and `matlab=True` raised) | Kept |
| the second row with displayInterpolated (dispVolume, :548-555, :584): the second volume interpolated on the first volume's slice grid (the overlay's slice), titled with that image's size (': Sagittal (11x7)' for section G's volumes); without it the second volume's own slice through the matched voxel (getMatchingSlice, ': Sagittal (9x6)'). In his run's harvest two steps -- displayInterpolated ticked, setToIdentity -- held the second row's previous images and titles and a first row without its overlays, while the overlay objects had the new slices: the second volume's redraw (subplot / subimage on the current figure) had gone to another figure's axes, presumably the modal Controls dialog the check's timer drives, made current by a focus event processed in refreshDisplay's drawnow (R2025a+ figures settle focus asynchronously) | as mlrVol.m draws it: the second row redrawn, the overlays on the first; the two steps are compared without their second row (tests/test_mlrvol_reference.py `_second_row_drawn`) | Kept (MATLAB's code) |
| the alignment's flips translate by the first volume's dim, not dim-1 (:1579-1583): one voxel off, which the overlay shows and the shifts correct | the same | Kept |
| Display header of the second volume shows the sform `vols(1).h.qform * vol.xform` (:1094): an error when the first volume has no qform | its own sform then; `matlab=True` raises | Fixed (crash) |
| dispCorrelation: a scatter of the first volume's values against the interpolated second's in the three views (getSmoothColor greys), the title ' m=<slope> r^2:<r2>' per view (pinv and regstats' rsquare: the Statistics Toolbox), dline over the axes' automatic limits | the same numbers; the title shows r² (MATLAB's TeX renders r^2 so); the diagonal from the data's extent | Deviation (display) |
| dispComplex loops `for iVol = gVol{sysNum}.n` (:1420): only the last volume changes | every complex volume; `matlab=True` reproduces MATLAB | Fixed |
| dispComplex recomputes from the complex data as loaded: a transformation made before is lost (the header keeps it) | the same | Kept |
| fft2 / fft3 with FFTW | numpy's FFT (rounding ~1e-12 relative) | Unavoidable |
| images of more than five dimensions get a field per dimension (mlrVol's arithmetic stops at five) | up to five (an error beyond); NIfTI files as cbiReadNifti reads them (a 5-D file's receivers as frames) | Not ported |
| 'canonical' / '.' ask with a Java chooser that takes files and folders (Agilent fdf); fid, fdf, sdt/edt images and their load arguments (kspace, movepro, ...) | a file dialog (files); those formats not ported (io/mlrimage.py) | Not ported |

## File and Edit menu items: Use current scan, Export surface, Load from volume directory, Import ROI, Dicom Info, Copy/Paste sform, the Transforms dialogs (2026-11-29)

File > Base anatomy > Use current scan (mrLoadRetGUI.m:739 useCurrentScanMenuItem_Callback) and
Export surface (mrOpenWindow.m:96 -> mlrExportSurface.m -> mlrExportOFF.m) -- edit/baseanatomy.py,
io/surfexport.py --; File > ROI > Load from volume directory (mrLoadRetGUI.m:862 -> loadROI.m;
roi/ops.py `load_roi`, `load_roi_from_volume_directory`) -- and File > ROI > Load (:855), now
the same loadROI -- and Import (mrLoadRetGUI.m:876 ->
ROI/importROI.m; roi/importold.py); Edit > Scan > Dicom Info (mrLoadRetGUI.m:1232 -> File/
dicomInfo.m, Ctrl-D; edit/dicominfo.py) with viewGet 'dicom', 'dicomName', 'tr' and '3d'
(core/viewget_session.py, until now "not ported") and mrUtilities' readdicomheader
(io/dicomheader.py, numbers only); GLM_v2's Edit > Base Anatomy > Transforms > Paste sform and
Copy sform (GLM_v2Plugin.m:225-226, callbacks :579-600; edit/objects.py `copy_base_sform`,
`paste_base_sform`), which the port's menu lacked; and mrLoadRet's four Transforms dialogs, Edit >
Scan > Transforms > sform / scan2base and Edit > Base Anatomy > Transforms > sform / base2scan
(mrLoadRetGUI.m:1171, 1203, 1634, 1667; edit/transforms.py), editable as MATLAB's -- the port
showed the matrices read-only. Each is callable from a script without dialogs
(a file name, a path list, a scan, a matrix) and asks through `mlr.ui` otherwise; the registry's
placeholders (plugins/builtin.py) run them, Export surface enabled for a surface base only (as
viewSet curBase enables it, viewSet.m:853-866), the others always (as the .fig's); Paste sform and
Copy sform head the window's Transforms submenu in MATLAB's order (each inserted at the top by
mlrAdjustGUI, so Paste above Copy). Dicom Info's header dumps need what mrParamsDialog does with
a text field whose default is a cell and that is contingent on a number field: it shows the
cell's element of that number (buttonHandler's allValues) -- the parameter dialog does that now
for `contingent=` text and number fields (core/paramsinfo.py ContingentValue, gui/paramsdialog.py;
`group=` fields are left as they were). Validated against literal transcriptions of the MATLAB
code (tests/test_filemenu.py, tests/test_dicominfo.py) and by validation/filemenu_check.m (suite
'filemenu', not run yet): readdicomheader on a dump of every kind of line, Use current scan's
base, dicomInfo's rows in seven cases (and viewGet '3d' of a dump whose MR Acquisition Type line
has the blank before '//'), importROI (an empty viewType too), Copy/Paste sform, the viewSet lines
the four Transforms dialogs run (section B5) and every mlrExportOFF file's text, on data the script
makes in a temporary folder.

| MATLAB | mrPyTools | |
|---|---|---|
| Use current scan: loadAnat of the current scan's file (getLastDir / fileparts of viewGet tSeriesPathStr): a 4-D series asks 'Choose which frame of 4D file. 0 for mean' (0: the mean of all frames, junk frames included), the base is named after the file, a time series' .mat (averaging or motion compensation params, no `base`) is read and ignored; '(mrLoadRetGUI) Could not find tSeries ...' when the file is gone | the same (io/anat.py load_anat); the status bar says which base was loaded (MATLAB: nothing) | Kept |
| mlrExportOFF's .obj: `v x y z` with x mirrored as 256 - x ("otherwise the surfaces seem to flip": 256 whatever the volume's size), followed by a grey level or r g b when colours are given, every number '%f' (6 decimals); `f i j k`; no normals, no header. Its .stl: `solid <name>`, per triangle the unit normal cross(v2-v1, v3-v2)/norm -- NaN for a degenerate triangle, a negative zero printed '-0.000000' -- and its three vertices, not mirrored | the same text | Kept |
| mlrExportOFF ignores colours for .stl with its message, then -- the colours now [] -- prints 'Vertex colors must have one entry for every vertex' too; a file name without an extension gets .obj, another extension is refused before the file is opened; colours of the wrong length are ignored with a message, the file written without them | the same messages (`mlr.disp`) | Kept |
| mlrExportOFF opens the output file before it checks a .vff file of colours: one that is missing or empty makes it return with the file open and empty (an existing file of that name is emptied) | the colours are checked first: nothing is written, the file is left as it was | Fixed |
| mlrExportOFF.m:117 checks `size(vertexColors,3)` where it means the colours' second dimension: n x 2 colours pass and writeOBJ fails on their third column after the file is opened (an empty file); n x 1 x 3 colours (an image) pass too and write their first channel as grey | n x 2 (or n x k x 1 with fewer than three values a row) refused with MATLAB's 'Vertex colors must be a grayscale color a r,g,b triplet. Ignoring', the file written without colours; n x 1 x 3 as MATLAB | Fixed |
| Export surface: the base's surface (viewGet baseSurface: inner to outer vertices at the mean cortical depth, x and y swapped as displayed) with refreshMLRDisplay's colours of the current base (the overlays blended in; no ROIs, no multiDisplay bases); uiputfile offers '*.obj' ('<base name>.obj' in MATLAB's current folder) | the same surface and colours (render/display.py refresh_display, `squeeze`d as MATLAB's: n x 3); the dialog offers .obj and .stl (a typed .stl name works in MATLAB too) and starts in the session's folder; a name typed without an extension gets the chosen filter's -- .obj, or .stl -- before the dialog asks about a file to overwrite (gui/dialogs.py put_file's default suffix: Qt's own dialog checked '<name>' while '<name>.obj' was written); enabled for a surface base when the menu opens (MATLAB enables and disables it as the base changes) | Deviation (dialog) |
| (scripts) mlrExportOFF's colours as MATLAB holds them: a 1 x n row of grey values is not one per vertex (ignored) | a 1-D numpy array of n values is one grey value per vertex | Deviation (Python API) |
| Load from volume directory: loadROI with the volumeDirectory preference as start folder (empty: the session's ROI folder; not a folder: MATLAB's current folder), several files at once, 'Some ROIs are already loaded' ('Replace all' / 'Deal with individually': viewSet newROI asks per ROI) when file names are already loaded, each file's first variable the ROI under its name, the last one current. File > ROI > Load (mrLoadRetGUI.m:855): the same loadROI in the session's ROI folder | the same (roi/ops.py load_roi, whose script use with file names gained loadROI's question too; File > ROI > Load goes through it now -- it used the window's own file dialog, without the question and without making the ROI current); the session's folder for MATLAB's current folder; the status bar says how many ROIs were loaded | Kept |
| importROI: mrMsgBox's note every time (when the 'verbose' preference is 'Yes' a msgbox, which does not wait -- mrMsgBox's default is not modal -- else printed); the file dialog in the importROIPath preference, else Inplane/ROIs, else MATLAB's current folder; an Inplane ROI's [y; x; z] made [x; y; z] (also an ROI without a viewType field), any other viewType -- [] included: `isfield(l.ROI,'viewType') && ~strcmp(l.ROI.viewType,'Inplane')` (importROI.m:51) is true for it -- [c3; ny-c2+1; nz-c1+1] with the current base's dimensions (importROI.m:47-60: "not sure why gray rois are different from inplane but this seems to work in conversion"; a Flat ROI converted as a Gray one); the view's viewType, the ROI's color, the base's xform (viewGet baseXform: its sform -- with sform_code 3 through vol2mag/vol2tal -- else its qform) and voxel size, the date; isroi fills sformCode 1 (magnet: what baseXform is), no vol2mag / vol2tal; viewSet newROI asks for another name when one is taken; 'No ROI variable found in mat file' for other files; the last ROI made becomes current by its name -- one renamed by newROI's question leaves the ROI that had the name current --, prevROIcoords cleared | the same (the note a message box that does not wait either: `mlr.ui.info_dialog(..., modal=False)`); the status bar lists the ROIs under the names they were added with (the name newROI's question gave one) | Kept |
| importROI saves the folder of the first file as importROIPath with mrSetPref, which writes ~/.mrDefaults.mat (mrOpenWindow empties it at every start) | in memory only, as core/lastview.py's mrOpenWindow already empties it | Deviation |
| importROI without a base anatomy fails in viewGet 'baseXform' (viewGet.m:1983, `(b > 0) && ...` of the empty base number); a path given as text from a script fails (`pathStr{1}`); an old ROI without a name or a color field, or a struct array `ROI`, fails on the field; integer coordinates keep their class, which xformROIcoords' matrix product later refuses | refused with an error that says to load the anatomy first; a text path is one file; the file's name / isroi's 'blue', each element imported; coordinates as doubles | Fixed (crashes) |
| Dicom Info, Stanford's layout (a dicomInfo auxParam: the struct MATLAB's dicominfo returned): the fields RepetitionTime, EchoTime, FlipAngle, ReceiveCoilName, MRAcquisitionType, SliceThickness, Width, Height, SpacingBetweenSlices, PercentSampling, PercentPhaseFieldOfView, SAR, BitDepth, AcquisitionDate, AcquisitionTime, ScanningSequence, SequenceVariant, NumberOfAverages, EchoNumber the first header has, read-only, numbers shown by mrParamsDialog's thisNum2str ('%.6f' unless whole: 22.600000); none of them: no dialog | the same rows and texts (the port's numeric fields would show '%.6g': the values are passed as MATLAB's text) | Kept |
| Dicom Info, NYU's layout (header dumps, an ACQ group): dicomFileNum (1 to the number of headers), the original file of each ('<group>: <file>' or 'unknown') and the first header's ACQ fields, a value per header, contingent on dicomFileNum; buttonHandler puts each number itself into its text field, which writes it with '%g' -- six significant digits (a device serial number 1234567 reads 1.23457e+06; a time 120533.6875 reads 120534) | the same rows; the numbers as num2str writes them, mrParamsParse's own text for these values (1234567, 120533.6875). `dicom_info(..., matlab=True)` shows MATLAB's '%g' | Fixed (`matlab=True`) |
| dicomInfo.m:47 reads every header's value of each of the first header's ACQ fields: a header without one fails ('Reference to non-existent field') and nothing is shown | '' for the missing value | Fixed (crash) |
| dicomInfo makes a new view (newView) at every call and leaves it in MLR.views; 'No dicom info for scan: %i in group: %s' printed in the command window | the window's view (a script's open view, a new one only when there is none); the message also in the status bar | Deviation |
| viewGet 'dicom': the dicomInfo auxParam, else -- through viewGet auxParam -- the original scans' dicomInfo, a cell with an entry per original even when they are all [] (viewGet.m:392-440, 897-914): so a scan with originals never reaches viewGet dicomName, and an average, concatenation or motion compensation of scans without a dicomInfo auxParam gets {[], []}: Dicom Info then shows nothing and its originals' header dumps are never read; header dumps are read only for a scan without originals | the same | Kept |
| viewGet dicomName follows the original scans, recursively: a scan that is its own original recurses until MATLAB fails | a scan is not followed twice | Fixed (crash) |
| viewGet 'tr' (RepetitionTime / 1000, or ACQ.Repetition_Time / 1000, the first header's; a message when another's differs) and '3d' (a dicomInfo's MRAcquisitionType as stored -- the text '2D' or '3D' --, or whether a dump's ACQ.MR_Acquisition_Type_ is '3D', viewGet.m:854: the trailing '_' is what readdicomheader makes of a blank before the second '//', and the CTN DICOM dictionary AFNI's dicom_hdr shares spells this element 'ACQ MR Acquisition Type ' -- a published dicom_hdr excerpt reads '0018 0023 2 // ACQ MR Acquisition Type //2D', Washington University's dcm_to_4dfp dcmdict.c has the same entry --, so such dumps answer; one without the blank gives MR_Acquisition_Type and no answer. Not checked against AFNI's own source; MATLAB reads both lines so, and its viewGet 3d of a dump with the blank is true (filemenu_check.m, 2026-11-30)) | ported, the same (Edit > Scan > Info's TR row now shows the header's TR, as MATLAB's scanInfo); a TR that is not a number (MATLAB divides the text's character codes) counts as missing | Kept |
| readdicomheader stores a value that str2num reads as one number by evaluating `sprintf('...=%i', x)` -- a whole number exactly, a number with one decimal through '%i''s '%e' (7 significant digits: 12345678.9 becomes 12345680), any other through '%f' (6 decimals: 0.0123456789 becomes 0.012346, 1e-7 becomes 0) --, and anything else (a backslash, several numbers) as text; names are the description's words joined by '_' with `!@#$%^&*()+~`'/` turned into '_' (a trailing blank adds a '_'); lines whose first four characters, group or element are not numbers are skipped (an element 100a, a group 7fe0; an element 00e1 is the number 0e1) | the same (`read_dicom_header`; tested on a dump of every kind of line) | Kept |
| readdicomheader's str2num evaluates the value: '1-2' is stored as -1, '1/2' as 0.5, 'pi' as 3.141593 (and str2num would run any function named there) | a value is a number only when it is written as numbers (`read_dicom_header(..., matlab=True)` evaluates as MATLAB: core/mlrutil.py str2num) | Fixed (`matlab=True`) |
| readdicomheader drops the last character of every line (`length(line)-1`, meant for the newline): the last line of a dump without a final newline loses its last digit (1500 is read 150), and in a CRLF dump every text value keeps its '\r', on which the eval of the next row fails ('Character vector is not terminated properly': MATLAB reads no CRLF dump that has a text value, numbers alone read; filemenu_check.m stopped there on 2026-11-30, and its CRLF case made again fails with that message) | only the line end is dropped (`matlab=True`: MATLAB's, MatlabError for the '\r') | Fixed (`matlab=True`) |
| readdicomheader builds each field with eval: a name with a character a MATLAB name may not hold ('Distance Source-Detector'), a name not starting with a letter, a text value with a quote (O'Brien) or with a CRLF line's '\r' makes it fail -- and with it viewGet 'dicom' and Dicom Info; a dump without one line read leaves its output unset (an error in the caller) | such names get '_' for those characters and an 'x' in front (makeValidName's rule), the quote is kept, the line end dropped, an empty dump gives an empty struct (`matlab=True` raises MatlabError where MATLAB fails) | Fixed (crashes) |
| Copy sform: MLR.clipboard = viewGet baseSform -- the stored sform44 also when the base's sform_code is 0, eye(4) without a base (viewGet's placeholder). Paste sform: `all(size(MLR.clipboard)==4)`, else mrErrorDlg's 'Cannot paste. Clipboard does not contain a valid transformation matrix...'; viewSet baseSform sets sform44 and srow_x/y/z, keeps the sform_code and resets the voxel size from the matrix (the next rows), nothing is saved (File > Base anatomy > Save keeps it), then refreshMLRDisplay | the same; the clipboard holds the matrix as the port's other Copy items hold theirs (the other Pastes refuse it, as MATLAB's tests of a 4 x 4 matrix do) | Kept |
| Paste sform onto a base whose sform_code is 0 (or another code than 1 or 3): the base keeps showing with its qform (viewGet baseXform), so the paste changes nothing visible -- but viewSet baseSform resets its voxel size from the pasted matrix, which is not used: every ROI drawn on the base afterwards gets that voxel size with the qform's coordinates (an ROI of 125 voxels drawn on a 2 mm base after a 0.9 mm sform was pasted maps to 3 voxels of a 3 mm scan instead of 37; to none with MATLAB's signs, next rows); nothing tells the user that the code must be set (in the base sform dialog) for the sform to count | the voxel size is kept, with a warning (status bar) that the pasted sform is not used until the sform code is set to 1 in Transforms > sform; for any base also a warning when the voxel size the pasted matrix implies differs from the base's (the paste of the example's tseries sform onto a 1 mm surface base, say). `paste_base_sform(v, matlab=True)` resets as MATLAB | Fixed (`matlab=True`) |
| Paste sform before any Copy item ran: MLR has no clipboard field (mrGlobals never makes one) and the callback fails | MATLAB's 'Cannot paste ...' error; the test accepts a numeric 4 x 4 only, the one value of that size a Copy item puts there (MATLAB's size test would take any 4 x 4) | Fixed (crash) |
| After Paste sform refreshMLRDisplay draws the overlays and ROIs it cached with the old sform: their cache ids hold neither the base's transform nor its header (viewGet.m:2777-2817, 2884-2975), and pasteBaseSformCallBack, unlike mrLoadRetGUI's sform dialog (mrLoadRetGUI.m:1655-1659), does not clear the caches -- the overlay and the ROIs stay where the old alignment put them on every slice already drawn, until a cache is cleared (alt-click, a clip change) | the display has no such caches (its memos are keyed on the arrays and transforms themselves): the redraw shows the new alignment at once. No switch | Fixed |
| viewSet baseSform (and scanSform) reset pixdim(2:4) -- and a scan's voxelSize -- to diag(R) of `[q r] = qr(sform)` (viewSet.m:1269-1272, 522-526). LAPACK's Householder QR signs that diagonal by a fixed rule unrelated to voxel sizes -- minus the sign of the column's diagonal entry, unless the column is already zero below it (then its own sign) --: a radiological sform (-0.9 alone in its column) gives [-0.9 0.9 0.9] ('The implied pixel dims are being reset to [-0.90 0.90 0.90]'), the example session's anat01_mr_0050 [-0.7 0.7 0.7], the 7T session's EPI [1.8 -1.8 1.8], a FreeSurfer LIA volume [-1 -1 1]. viewGet baseVoxelSize / scanVoxelSize then return negative sizes -- to every ROI drawn afterwards (its voxelSize, saved in its ROI file), to mrLastView.mat's copy of the base header, to mrSession.mat (a scan's voxelSize and pixdim) and to the 3-D view's daspect(1./baseVoxelSize) (refreshMLRDisplay.m:145) -- and xformROIcoords goes wrong whenever an ROI's and its target's voxel sizes differ in sign: the supersampling rate turns negative (xformROIcoords.m:55) or the number of voxels to keep does (:138) -- an ROI drawn on a radiological base before the paste, (0.9 0.9 0.9), shows no voxel on it afterwards ([-0.9 0.9 0.9]); one drawn after the paste has no voxel in a 3 mm scan --, and two negative sizes (LIA's) sample each voxel once instead of 5 x 5 x 5 times, so other voxels are chosen (10 of 20 random oblique 3 mm cases here). The NIfTI files written are not affected: cbiWriteNifti passes the header through cbiCreateNiftiHeader, whose cbiSetNiftiQform recomputes pixdim from the qform of any header that has one (io/nifti.py create_header too) | their magnitudes \|diag(R)\| (the voxel sizes of an sform of rotation and scaling): an ROI survives the paste of a radiological sform onto its base (tests/test_filemenu.py); `core.viewset_session.MATLAB_PIXDIM_SIGNS = True` keeps MATLAB's signs | Fixed (`MATLAB_PIXDIM_SIGNS`) |
| Edit > Scan > Transforms > sform and scan2base, Edit > Base Anatomy > Transforms > sform and base2scan (mrLoadRetGUI.m:1171, 1203, 1634, 1667): mrParamsDialog with the matrix -- 'scanSform' viewGet scanSform (the qform while the scan's sform_code is 0), 'scan2base transformation' inv(viewGet base2scan), 'baseSform' the stored sform44, 'base2scan transformation' viewGet base2scan -- as a 4 x 4 grid and the sform code (editable, incdec, minmax=[0 inf] in the sform dialogs; read-only in the others), then questdlg 'Are you sure you want to change the sform ...' (Yes / No / Cancel); Yes: viewSet scanSform + sformCode, scan2base (the scan's sform base2mag * scan2base * inv(shiftOriginXform), code 1), baseSform + baseSformCode, base2scan (the base's sform scan2mag * base2scan * inv(shiftOriginXform), code 1); saveSession -- also after a base dialog, though a base lives in the view; the roi, overlay and base caches cleared; refreshMLRDisplay | the same dialogs, texts, question and changes (edit/transforms.py; a script gives the matrix: no dialog, no question); saveSession through the session guard (a declined save leaves the change in memory, drawn); the caches: the port's display keeps none (core/caches.py keeps MATLAB's names working); the status bar says what changed -- for a base, that it is in memory until File > Base anatomy > Save. In a session open read-only (--read-only) the base dialogs change the base in memory only and skip the save of mrSession.mat, saying that nothing was saved, while Edit > Scan's two are refused (the read-only row of "Window > New Window", a main-session call open to his veto). Edit > Scan's two wait for a background analysis (they change the session), the window's base items too. Before: a read-only display of the matrices | Kept |
| OK in those dialogs reads every number back from the '%.6f' text the field showed: the matrix -- edited or not -- rounded to 6 decimals | the numbers not edited are kept exactly (the fields show the parameter dialog's '%.6g') | Deviation (precision) |
| The sform dialogs' viewSet scanSform / baseSform reset the voxel size from the matrix whatever the sform code set with it: OK on a base whose code is 0 -- whose sform, never set, reads eye(4) (cbiReadNiftiHeader) -- gives it 1 mm voxels while it is still shown with its qform; a scan's code-0 voxelSize (saved in mrSession.mat) follows a matrix it does not use | the voxel size follows the new sform only when its sform code is then 1 or 3 (scan2base and base2scan set 1); `edit_scan_sform` / `edit_base_sform(..., matlab=True)` reset as MATLAB | Fixed (`matlab=True`) |
| Without a scan or a base the dialogs show an empty matrix (or eye(4)) and change nothing; scan2base / base2scan fail in viewSet when the base / scan has no transform to magnet coordinates; a singular base2scan gives inv's Inf matrix, which OK writes into the scan's sform | a message, no dialog; a singular base2scan is refused | Fixed (crashes) |

## GLM_v2: glmPlot (2026-11-28)

Plugin/GLM_v2/newGlmAnalysis/glmPlot.m (with eventRelatedPlotTSeries, plotModelTSeries,
initializeFigure, plotEhdr, plotBetas, makeScaleEditButton, makeVisible, changeScale) is
plot/glmplot.py, line by line, Qt-free: `glm_plot(v, overlayNum, scanNum, x, y, s, roi)`, the
interrogator of GLM_v2's overlays (registered by the driver, plugins/builtin.py: Plots > Interrogate
Overlay, then a click). What MATLAB draws is kept as a model of its graphics objects (`GAxes`,
`GObject`: lines, error bars, bars in MATLAB's order of creation, with their colours, markers,
visibility; the axes' limits, ticks, titles, labels), from which the FigureSpec is made; the
controls change that model as MATLAB's callbacks change the objects. Its statistics are
get_estimates' (with the analysis' noise model: the effective degrees of freedom of the core).
Validated by tests/test_glmplot.py (synthetic sessions whose GLM is made with the core on data of
known betas: every plotted number computed again independently -- least squares, the standard
errors' formulas, the percent conversion, the FFT --, the colours, the layout, the controls, each
fix and its switch, the ROI standard errors by simulation) and by validation/glmv2_check.m's
section F with tests/test_glmplot_reference.py: MATLAB's glmPlot on three analyses of the 7T
session (a canonical GLM with five contrasts, a deconvolution loaded beside it, two HRF
components), a voxel and two ROIs, in figures of one, two and three columns, its figures and
controls recorded (run on the work Mac 2026-11-29, R2025b Update 7). With `matlab=True` the port
gives every object of those figures as MATLAB's -- order, data, error-bar deltas, colours and
SeriesIndex, markers, visibility --, the titles, labels, limits and set ticks, the uicontrols'
strings, the legends, the popups', scale edits' and toggles' effects, and the time-series figures
(patches, run transitions, series, model, FFTs, legend, 'Subtract'). Section F settled what had
been guessed: the HDR lines' shifted colours, the bars' x limits, an ROI without voxel in the clip
(no error) and `legendString(h>0)` in R2025b (no error: no EV picked) -- the rows below. (One
recording is the script's own: in the voxel case, whose time-series button was pressed after its
scale edits, the FFT axes holds only the model's FFT and plotModelTSeries stops on the deleted
actual-FFT line (glmPlot.m:658) -- the `hold on` of :529, which acts on the current figure, did
not hold the new axes, most likely because changeScale's `axes(axisHandle)` had made the
invisible glmPlot figure current again; roiA's figure of the same voxel, pressed without a scale
edit before, holds both lines. The test compares the line there is.)
`matlab=True` turns every fix below off (each has its keyword too).

| MATLAB behaviour | mrPyTools | where |
|---|---|---|
| FIX (statistic; the audit's row): the ROI error bars "ROI estimate standard error (assuming no spatial correlation)" are `sqrt(mean(se.^2,3))` (glmPlot.m:207-210): the 1/n is left out, the standard error of a mean of n independent estimates being sqrt(mean(se^2)/n) -- too large by sqrt(n) (7.1 times at 50 voxels; with equal standard errors it is the same number as choice 1) | sqrt(mean(se^2)/n) (`fix_roi_ste=False`: MATLAB's). Derived for n voxels whose noise is correlated rho between every pair (variance of the ROI mean sigma^2 c (1+(n-1)rho)/n), ratios to the true standard error: choice 1 (the default, the mean of the voxels' standard errors) sqrt(n/(1+(n-1)rho)) -- the exact value under perfect correlation, an upper bound always; choice 2 (std of the estimates / sqrt(n)) sqrt((1-rho)/(1+(n-1)rho)) for equal true betas (it adds the voxels' true spread); choice 3 fixed 1/sqrt(1+(n-1)rho) -- exact without correlation, as its label says. Simulated (50 voxels, 1000 replications, the canonical design; coverage of +-1.96 SE): rho 0: 7.1 (100%) / 1.00 (95%) / 1.00 (95%); rho 0.05: 3.8 / 0.53 (70%) / 0.54 (71%); rho 0.2: 2.2 / 0.27 (39%) / 0.31 (45%); rho 1: 1.0 (94%) / 0 / 0.14. With the spatially correlated noise of real voxels choice 3 is too small (its label warns) and the default too large: the right one, the standard error of the GLM fitted to the ROI's mean time series (glmPlot.m:212-214, "4) ... later"), is not ported (an open question) | glmplot.py `roi_estimates` |
| FIX (plot numbers; the audit's row): a MATLAB analysis with bootstrap intervals stores each interval's full width (getGlmStatistics.m:890, 893: `upper - lower`) and glmPlot draws it as +- that width (glmPlot.m:241, 247): twice as wide | +- half the width (`fix_bootstrap_ci=False`: MATLAB's). Only MATLAB-made analyses have intervals (the port's statistics and dialogs refuse bootstrapIntervals: not ported); the choice is offered when the analysis has them, as in MATLAB, without values for the responses. The drawn bar has the interval's width, centred on the estimate: MATLAB stores no bounds, only the width of a percentile interval (the sorted resamples' alpha/2 and 1-alpha/2 quantiles, getGlmStatistics.m:887-890), which sits off-centre around the estimate when the bootstrap distribution is skewed -- the bar may then reach beyond one bound and short of the other | glmplot.py `_ste_choices` |
| FIX (plot numbers): the time-series figure converts the series to percent with the mean of every frame, junk frames included, then drops them (glmPlot.m:499-502) -- the GLM converts with the analysed frames' mean, so bright pre-steady-state frames shift the plotted series against the model (5 frames 20% brighter of 165: 0.6%, the size of a response); for an ROI it plots the percent of the voxels' mean series -- each voxel weighted by its baseline -- over every voxel with a time series (glmPlot.m:491-492), while the model averages the estimates of the voxels that have one (nanmean, :494-496), each fitted to its own percent series | the analysed frames, each voxel in percent of its own mean, averaged over the voxels with an estimate: exactly the series the model was fitted to, so actual - model is the mean of their residuals and 'Subtract unchecked EVs' leaves the checked EVs' partial residuals (checked against the voxels' least squares); the window's title says how many voxels that is, 'ROI name Time Series (n=7)' -- every voxel of the ROI with an estimate, as in MATLAB not only the column's voxels in the r2 clip that the button names ('Plot the time series for ROI name (n=6/7)'). `fix_tseries=False`: MATLAB's (and its title) | glmplot.py `tseries_data` |
| FIX (plot numbers): the FFT pairs `abs(fft(x))(k)` -- frequency (k-1)/(n tr) -- with `frequencies(k) = k/(n tr)` (glmPlot.m:521, 594-596): every peak drawn one bin (1/(n tr)) too high | frequency (k-1)/(n tr); `fix_fft_frequencies=False`: MATLAB's | glmplot.py `TSeriesPlot` |
| FIX (crash, plot numbers): with several HRF components plotBetas draws grouped bars (a group per component, a bar per EV) but `errorbar((1:nEV)', econt, econtste)` -- an error bar object per component at x = 1..nEV, not at the bars --, which glmPlot stores into nEV slots (glmPlot.m:292): an error unless there are as many components as EVs, then error bars at the wrong bars (includeDerivative, hrfFslFlobs; 'Or' contrasts too) | an error bar object per EV at its bars' centres (MATLAB's grouped-bar geometry: XEndPoints); `fix_errorbar_positions=False`: MATLAB's positions (`matlab=True` raises MATLAB's error) | glmplot.py `plot_betas` |
| FIX (crash, label): the time-series figure's legend and EV checkboxes. Its EVs are `legendString(h>0)` (glmPlot.m:560), h plotStims' hStims, which plotStims' first assignment makes (plotStims.m:68): a Patch -- a graphics array -- when the first stimulus pattern drawn (`unique(stimOnsets,'rows')`'s first non-empty row) holds one EV, a double array of handles when it holds several. On graphics objects `h>0` is false in R2025b, without an error (section F): no EV in the legend, no EV checkbox -- every recorded figure, events of one EV at a time being the rule. With doubles the EVs drawn are in the legend, and the callback errors where it places their checkboxes, `findobj(legend,'string',name)` (:619-620), which finds nothing since R2014b's legends have no text children. Either way no EV checkbox exists, and 'Subtract unchecked EVs' reads none (whichEVs = []): the model of every EV is drawn and, checked, subtracted -- the residuals of the whole model (the figure opens with the series, its box checked) | every EV drawn in the legend (a filled box in its colour) with a checkbox (the EVs never on count as checked), 'Subtract ...' in the figure's dialog: plotModelTSeries as written -- the model of the EVs checked, the series minus the model of those unchecked. `matlab=True`: MATLAB's legend, no checkbox, its 'Subtract' (TSeriesPlot.matlab_error: the callback's error, with doubles) | glmplot.py `TSeriesPlot` |
| FIX (crash): the voxel column's error-bar popup: its handle array (zeros(nEV+nC, 2, 3)) holds zeros where the ROI choices would be, and `set(hAxes,'visible','off')` on handle 0, the root, errors (makeVisible) -- after hiding the error bars stored before the first zero, all of the voxel's (section F): any choice hides them for good | the choice's error bars shown, the others hidden. `matlab=True`: makeVisible walks MATLAB's handle array (`Column.handles`) and raises its error ('Unrecognized property visible for class Root.') where MATLAB stops | glmplot.py `make_visible` |
| FIX (crash): params without componentsCombination -- an erAnal (eventRelated's deconvolution, its lags as d.ehdr's components) or mrLoadRet's eventRelatedGlm analyses (glmAnal / glmcAnal) with an HRF and its derivative; convertOldGlmParams adds no componentsCombination -- make getEstimates reshape nhdr x nComponents estimates into nhdr values (getEstimates.m:60-69): glmPlot errors on analyses it accepts (glmPlot.m:27). And eventRelatedGlm's `contrast` ('None', 'All' or a vector; convertOldGlmParams.m:16-21 makes it params.contrasts) reaches getEstimates as text, whose characters' codes it reads as a contrast when their number matches the EVs' (getEstimates.m:149) | the components taken as GLM_v2's, combined 'Or' with each tested -- getGlmTestParamsGUI.m:54-58's defaults; eventRelatedGlm too takes a contrast at each HRF component (eventRelatedGlm.m:164-169), never their sum, which 'Add' would draw: the responses are hrf x betas (an erAnal's: its estimates at their lags, with its ehdrste), a contrast is estimated per component; a text contrast is dropped (glmPlot draws contrasts only from d.contrasts, which these analyses lack). `matlab=True`: MATLAB's reshape error | glmplot.py `_estimate_params` |
| FIX (crash, label): an ROI without voxels (getROICoordinates' `[]`: no coordinates, or no transform to the scan) makes glmPlot.m:173 fail indexing it (`scanCoords(1,:)`). An ROI with no voxel in the r2 clip -- or all outside the scan (3 x 0 coordinates) -- gives no voxel: getEstimates returns estimates of no voxel without an error (section F), glmPlot's loop over the error-bar choices runs no time, and the column keeps the previous column's title and error-bar names -- it says it is the voxel; its axes keep MATLAB's automatic limits ([0 1] for the empty bars' axes; the HDR axes around their baseline, [0 60] and [-1 1] in section F) | an empty column titled 'ROI name (n=0/N)' with the clip, only 'No error bars', the same limits (`matlab=True`: MATLAB's error for an ROI without voxels; the stale title and names otherwise); get_estimates of no voxel returns empty estimates of the right shapes (contrasts x components x 0), contrasts or not | glmplot.py, glmv2/estimates.py |
| FIX (crash): a deconvolution analysis loaded with an old GLM analysis without EVnames: `isequal(deconvData.EVnames, glmData.EVnames)` errors | the incompatibility warning | glmplot.py |
| Kept (visible quirk): the colours as MATLAB gives them. With hold on, each plot takes the next colour of the axes' colour order since R2014b (ColorOrderIndex), and in R2020a and later (the user's R2025b) each object's SeriesIndex -- its order of creation in the axes, an explicitly coloured object counted too (the Axes' NextSeriesIndex counts every object) -- picks its colour: the dashed black baseline drawn first (glmPlot.m:277) takes SeriesIndex 1, so each EV's HDR line -- and its error bars -- takes the colour after its EV's, while its markers (MarkerFaceColor colorOrder(iEv,:), glmPlot.m:711) and its bars keep the EV's; the contrasts' error bars are another colour still when there are fewer contrasts than EVs. No number changes, and the legends show each line as drawn (its colour, its marker's face, the black edge), so each curve is identified from its legend as in MATLAB. Checked by section F (R2025b): every object's SeriesIndex, Color, MarkerFaceColor and MarkerEdgeColor -- voxel and ROI columns, the contrasts' error bars, the deconvolution's lines -- as the port gives them | as MATLAB; `consistent_colors=True` gives each line and error bar its EV's colour | glmplot.py |
| Kept (visible quirks): the r2 clip is strict (`r2 > clip(1) & r2 < clip(2)`); getEstimates' exact zeros are NaN (a gap at a response's samples that are exactly 0); a voxel outside the analysis is an empty column, and the figure then has no legends -- MATLAB makes all four (glmPlot.m:378, 392, 403, 416) from the voxel column's first bars and lines while finalizing that column, which it skips when the voxel has no estimate (:369), even when ROI columns are drawn; only the beta axes have the column's title (a deconvolution analysis' columns have none); 'Hide estimated HDR' hides the lines, not their error bars; the deconvolution's lines are drawn without markers when shown; the contrasts' names use 'VS' whatever tTestSide (makeContrastNames' default); the y scales are made once (a popup choice does not rescale); a scale edit's invalid text or a minimum above the maximum changes nothing (MATLAB errors in the callback; here a warning); an ROI's time series is not restricted to the r2 clip (the column's button names the column's voxels; the fixed series' title says how many it averages); the time series and the model's EVs are those of the scan glmPlot was called on (the button's callback holds the view captured then, glmPlot.m:435) | as MATLAB | glmplot.py |
| The figure's uicontrols (popups, edits, buttons at getSubplotPosition's places) | a modeless dialog beside the figure, one row per control: 'Error bars (voxel)' / '(ROI name)' popups, '<Beta / Contrast / HDR / Contrast HDR> max / min (column)' text fields with num2str's text (str2num of the edit, as changeScale), 'Plot the time series for ...' buttons, the deconvolution toggles as checkboxes 'Show deconvoluted HDR' / 'Show estimated HDR' (MATLAB's buttons flip their names); closing the figure closes it. The time-series figure's dialog: a checkbox per EV and 'Subtract unchecked EVs from actual timeseries'; it opens in a new graph window (selectGraphWin(0,'Make new')) | glmplot.py |
| getSubplotPosition's grid ([1.1 1 ... .1 .4] wide, [.8 .6 1 1 .1 .1] high) with the legends in a column of their own | the grid in tenths and fifths (the uicontrol rows are the dialog); each legend a panel without axes, its entries the objects as drawn: bars' and patches' a filled box, lines' the line (colour, width, line style) with its marker (face and edge) | glmplot.py |
| plotEhdr's markers (MarkerSize 8 points, black edges as wide as the line, the EV's face); error bars have 6-point caps; bars no edges; the figure is as wide as the screen and a fifth as high (time series) | markers 8 pixels, black edges 2 pixels, the EV's face (plot/figure.py Trace.markerfacecolor / edgecolor); the model '--r', the run transitions ':k' and their legend samples with those line styles; caps 1.7% of the x range, the graph window's bar edges, the window's size | glmplot.py |
| buttondlg to choose among several deconvolution analyses (glmPlot.m:79-82) | mlr.ui.select_from_list; without a GUI none is chosen (no deconvolution), Cancel returns as MATLAB | glmplot.py |
| loadROITSeries reads the ROI's whole bounding box ('block'); the voxel's time series with loadTSeries | the ROI's voxels read a part of a slice at a time (glmv2/rois.py read_box_voxels) -- fixed: only the analysed frames; the voxel's with load_tseries | glmplot.py |
| the bars' x limits: plotBetas leaves them at the bars' padded extent, [-0.2, n+1.2] for n bars at 1..n (get(XLim) at glmPlot.m:372, the baseline's XData), then they are MATLAB's automatic limits, rounded out to its ticks, whose spacing depends on the axes' width: [-1, n+2] in a figure of one column, [-2, 6] and [-2, 8] (4 and 5 bars) with an ROI column, [-5, 10] in the narrower columns of three (section F); an HDR axes' ticks likewise (0:10:40, 0:20:40 with three columns); an empty axes [0 1], an HDR axes holding only its baseline [0 60] x [-1 1]. They follow MATLAB's window: resizing it changes them | the same baseline; the limits from a model of MATLAB's tick spacing (`matlab_tick_step`: the '%g' labels, each with a character's gap, must fit in `TICK_CHARS` = 39 characters per figure width, the axes' share from getSubplotPosition) fitted to section F's figures, all 18 of whose automatic limits and tick lists it gives (any constant from 38.5 to 39.5 does) -- MATLAB's at the size its graph window had there, fixed (they do not follow the port's window); grouped bars (no recorded figure: MATLAB errors first, glmPlot.m:292) padded the same. The HDR axes' ticks are the graph window's own | glmplot.py `bar_extent`, `matlab_auto_limits` |

## selectInList in one place (2026-11-28)

`core/selectinlist.py` `select_in_list(v, kind, ...)` is mrLoadRet/GUI/selectInList.m, line by
line (scans, overlays, analyses, bases, ROIs, groups; an 'All' entry when there is more than one;
the current item(s) ticked; the numbers ascending, [] for OK with nothing chosen, None for
Cancel, a distinct value for the window's close button; its dialog is mrUtilities' buttondlg,
here `mlr.ui.select_from_list`). It serves GLM_v2's interrogators, the GLM dialogs' scan list,
Apply MotionComp Transforms, ROI > Transform, ROI > Remove > Many, File > ROI > Save Many, View >
Remove Many Base Anatomies / Analyses / Overlays, Edit Overlay's Set many overlays, and GLM_v2's
Edit > Overlay > Copy overlay(s)... and Paste Overlay -- all with MATLAB's list ('All', the
current item ticked) and MATLAB's titles (Remove Many's "Select analyses to remove": the port
wrote "analysiss"; Copy overlay(s)... 'Choose Scans', then 'Choose Overlays'). Other dialogs
still have their own lists (plots.py select_scans, concat, tsstats, glm, eventrelated,
edit/combine): a later consolidation.

| MATLAB | mrPyTools |
|---|---|
| a group without scans fails at `length(names)` | the warning "No Scans found!", no dialog |
| a preselected number that is not a positive integer (0.5, -1, NaN) fails at `preselection(preselected) = 1` (selectInList.m:96; NaN already at `~preselected`, :95) | not ticked. A number beyond the list is not ticked in either: MATLAB's vector grows past the list, but buttondlg reads only the first numel(names) values (buttondlg.m:30-33, 113) |
| a scan entry is `sprintf('%i:%s (%s)', ...)`: an empty text description prints nothing -- `'1: (run01.nii)'` (his MATLAB R2025b, 2026-12-05: `sprintf('[%s\|%s]', '', 'x')` is `'[\|x]'`) --, while an empty number (a description `[]`) gives sprintf no value, so the file name moves into the first %s and the text stops at the second -- `'1:run01.nii ('` | the same (kept). **Corrected 2026-12-05**: the port had assumed that an empty text is skipped as well and listed a description '' as `'1:run01.nii ('` |
| a title given as `[]` (computeImageSNR's and computeTemporalSNR's scan lists): ieNotDefined takes an empty title as not given -- 'Choose Scans' | the same (`[]` had become the window title '[]') |
| View > Remove Many / Remove All Base Anatomies delete the bases one at a time from the last (mrLoadRetGUI.m:1911, 1923: viewSet deleteBase takes one number) | the same -- FIX (crash): the port passed the list to deleteBase, which raised a TypeError and removed nothing |
| View > Remove All Analyses also sets loadedAnalyses to [] for every group (mrLoadRetGUI.m:1958-1960): the analyses kept for the other groups go too | the same (the port removed the current group's only) |
| Edit > Overlay > Copy overlay(s)... (GLM_v2's copyOverlay.m): the scans (not asked with one scan), then the overlays (not asked with one; Cancel goes back to the scans, or ends with one scan); each overlay copied with the chosen scans' data, an alpha overlay not chosen copied after its overlay; nothing copied leaves the clipboard | the same (the port asked for the overlays only, in a plain list titled "Select overlays to copy", and copied every scan's data). An alpha overlay whose name is no overlay any more: MATLAB copies the current overlay in its place (viewGet 'overlay' of []); here a warning, nothing copied for it |
| Edit > Overlay > Paste Overlay (GLM_v2's pasteOverlay.m): into the current analysis; when the group has another number of scans than were copied, selectInList(thisView,'scans') until as many are chosen (Cancel ends); resampled into the group's scan space (getNewSpaceOverlay; scan2scan of the first scans) when it is not that of the overlays' group, the scans not chosen empty; named '<name> (from <group>)', the alpha overlay's name too; defaultReconcileParams, no params | the same (the port installed the copies as they were: refused by viewSet in another group, replacing the originals of the same name in their own). A clipboard without overlays: MATLAB fails at `overlays(1).data` (or, for a struct with data, at its isoverlay check after the scan list); here pasteOverlay's own error, "(pasteOverlay) Cannot paste. Clipboard does not contain a valid overlay. ...", before any dialog; an empty one: "(pasteOverlayCallback) There is no overlay to paste." (MATLAB's message when nothing was ever copied) |

## mrAlign (2026-11-30 / 12-01): the port of mrTools/mrAlign

mrAlign is a program of its own, as in MATLAB: `python -m mrpytools.align` (or `mrpytools align`). Its deviations are listed in four parts: the computations, the File / Manual / Compute Alignment menus and the session exports, the image / Talairach tool / Check Alignment, and the window. MATLAB check scripts: validation/mralign_check.m, mralignfile_check.m, mraligndisplay_check.m (README).

### mrAlign: Compute Alignment, Check Alignment, the numerics (2026-11-30)

computeAlignment.m as a resumable run: align/compute.py `AlignmentRun(state, resolution)` with
`step()` / `answer(choice)` (the protocol is the module's docstring: 'question', 'progress',
'display', 'message', 'done' events, so that a window computes in a worker thread and asks
MATLAB's questions in the GUI thread), `compute_alignment(state, ...)` running one to its end;
checkAlignment.m `check_alignment(state, correction)`; Show Mosaic's data `mosaic_data(state)`;
the joint histogram `joint_histogram(state)`. The numerics in align/numerics.py:
`intensity_contrast_correction` (with estFilIntGrad), `mr_reduce_volume`, `conv_xyz_sep`,
`interp_volume`, `image_mosaic`, `hist2`, `mutual_information`, `clip_range`, `err_gauss_rob`;
MATLAB's own `fminsearch` in mlab; estMotion3's ninth argument `mask` in analysis/registration.py
`est_motion3` (with `return_weights` for its second output). Validated against literal
transcriptions of the MATLAB code (tests/test_align_numerics.py, tests/test_align_compute.py,
a synthetic pair with a known rigid transform recovered to 0.01 voxel) and, once
`validation/mralign_check.m` has run, against MATLAB (tests/test_align_reference.py, suite
`mralign`: the synthetic cases on MATLAB's own arrays, the real pair's coarse run step by step
with MATLAB's intensity-correction fits given to the port's corrections, and end to end with the
port's own fits -- within 0.25 voxel, since fminsearch's paths part at near ties and move a run's
result by up to ~0.1 voxel --, the fine run's first iteration, checkAlignment).

On the real pair (anat01_mr_0050.nii 320 x 320 x 224 at 0.7 mm onto the example subject's surfRelax canonical
176 x 256 x 256 at 1 mm, from the qforms), in the sandbox (4 cores): the coarse run 3.7 s in all
(6 iterations); the fine run 8-14 s an iteration (interpolation 3.6 s, intensity correction 2.9
s, estMotion3 2.9 s), at most 980 MB for the whole process with both volumes loaded as double.

#### Fixed on purpose (`matlab=True` reproduces MATLAB)

| MATLAB | mrPyTools |
|---|---|
| jointHistogramMenuItem_Callback resamples the volume with `ALIGN.xform` alone: the manual rotation and translation in the fields (guiXform), which the image shows, are left out of the histogram (and it fails before that: next table) | `guiXform * xform`, the alignment shown; `joint_histogram(state, matlab_xform=True)` uses `xform` |

#### MATLAB errors fixed (no switch)

| MATLAB | mrPyTools |
|---|---|
| jointHistogramMenuItem_Callback calls `regInplanes`, which mrTools no longer has: the menu item always fails | interpVolume (`interp_volume(volume, xform, size(inplanes))`), then MATLAB's `flipud(hist2(...))`; without both volumes Show Mosaic's warning (MATLAB fails) |
| computeAlignment: an error between `currentlyComputingAlignment = 1` and the end (estMotion3's robust estimator on degenerate data, out of memory, ...) leaves the flag set -- every later Compute Alignment refuses with 'An alignment is already being computed' until mrAlign restarts -- and, with Display Alignment Steps, a half-computed step in ALIGN.xform with no oldXform to undo it | the flag cleared and the xform put back as before the run; `step()` re-raises the error. The same when a window abandons a run while it iterates or asks (`AlignmentRun.close()`; after the iterations: next row) |
| computeAlignment: ALIGN.xform takes the new alignment -- which already holds the fields' manual rotation / translation -- before the slow final resampling and intensity correction for Check Alignment (seconds on a fine run), and the fields and guiXform are reset only after them: meanwhile a redraw (a callback run by mrMsgBox's drawnow) shows guiXform * xform with the manual transform applied twice (2.5 voxels off in the test), and when that correction fails MATLAB stops in this state | the whole new alignment first -- oldXform and the old fields, the corrected volumes cleared, the fields at 0, xform and guiXform (getGuiXform with the new xform, as MATLAB computes it) assigned back to back, xformIsRigidBody -- and only then the resampling; its failure (resampling or intensity correction) is a warning, Show Mosaic recomputes the corrected volumes. Abandoning the run at that point (`AlignmentRun.close()`, the window closing) keeps the complete alignment and skips the corrected volumes; abandoned while it iterates or asks, the state is as before the run |
| computeAlignment prepares the source for Reverse Contrast and Ignore Zero Voxels once, at its start, but re-reads both options at every iteration (the Advanced Alignment Menu is modeless: its checkboxes act during a run). Reverse Contrast switched on during a run fails on the undefined `limit` (`volIC * (pi/limit)`), Ignore Zero Voxels switched on fails on the undefined `inplanesMask` -- either error leaves currentlyComputingAlignment set (above); Reverse Contrast switched off then compares the reversed, scaled source with an unreversed volume without the phase flag (and ends with reversedContrast 0 beside the reversed corrected source); Ignore Zero Voxels switched off keeps passing the last iteration's mask to estMotion3, made at an older xform | both read once, at the start of the run: switched during a run they take effect at the next run (the port's Advanced Alignment Menu leaves its checkboxes enabled while a run computes). Rigid-body, Robust and Display Alignment Steps are read at every iteration, as MATLAB reads them (a change takes effect at the next step); NIter and the minimum voxel sizes at the start, as MATLAB |
| estMotion3's phase flag (Reverse Contrast): the previous port's derivatives cast `exp(1i*vol)` to real (numpy discards the imaginary part with a ComplexWarning), so the estimate used cos(vol) | complex derivatives, as MATLAB (est_motion3's own derivative code, compared bit for bit with a whole-array complex transcription of estMotion3.m; compute_derivatives3, which only tests use, still casts) |
| robustMest: when more than half the residuals are equal (the median absolute deviation is 0) the weights are NaN and MATLAB's svd errors ('Input to SVD must not contain NaN or Inf') | LinAlgError with the reason (the run's state put back) |
| mrReduceVolume: `diag([reductionFactor; 1])` fails for a row voxel size | any shape of voxel size (the message prints it as MATLAB's column) |

#### Kept (as MATLAB)

* computeAlignment's displacement `maxdisp = norm(size' - M(1:3,1:3)*size') + norm(M(1:3,4))` is
  in voxels of the (reduced) source, though the abnormal-displacement question says 'mm'; the
  0.1 threshold is in the same units, so the fine run on a 0.7 mm source needs rotations under
  ~2e-4 rad to stop before NIter (the real pair: 0.14-0.44 after 8 fine iterations).
* 'Maximum number of iterations (N) reached.' is asked whenever the last allowed iteration ran,
  converged or not (`niter == maxIter`); 'Yes' starts N more; answered 'No' the alignment is
  kept. A closed question (empty answer) neither stops the inner loop nor starts another round.
* After a Stop the 'keep' question decides, even when the run had already decided not to keep
  (an aborted intensity correction).
* The corrected volumes computeAlignment leaves for Show Mosaic are the reduced, padded source and
  volume (the coarse run's at 3 mm): Show Mosaic shows those until the alignment changes.
* mrReduceVolume's x/y borders are zero-padded ('same' convolution): the reduced volume's edges
  darken; z repeats the end slices.
* imageMosaic of images under 8 pixels (block size round(max/15) = 0), hist2's ranges of unequal
  lengths and no bin above numel/1000: errors (ValueError here, MATLAB's errors there).
* mutualInformation's default nbins counts MATLAB's `length(a)` (the largest dimension); its
  `Pa` is the marginal over hist2's first dimension (b's) -- names as MATLAB's.
* hist2 leaves out each array's first half bin (`round((v - min)/w)` from 1).

#### Other differences

* **Memory, with MATLAB's arithmetic.** estMotion3 computes the derivatives only at the voxels it
  uses (every second one in the crop), slab by slab, each with computeDerivatives3's operations
  in their order: bit-identical to the previous port on every case tested (motion compensation's
  results do not change). Its robust least squares on more than 1,000,000 equations (only
  mrAlign's fine alignment of a high-resolution source reaches that: 2.7 million) uses a
  blockwise QR (TSQR) and the SVD of the 7 x 7 triangle instead of pinv of the whole matrix:
  the same pseudo-inverse solution to rounding (1e-16 relative measured), 600 MB less; smaller
  systems keep pinv, numpy's operations in numpy's order. With complex derivatives (Reverse
  Contrast's phase flag) the real and imaginary parts of the equations are written straight into
  one real array in MATLAB's `[real(A); imag(A)]` order -- bit for bit what stacking a complex A
  gives, signed zeros included (292 cases tested) -- with no complex copy of the system: about
  260 MB less on a fine run of a 0.7 mm source. intensityContrastCorrection,
  mrReduceVolume and interpVolume work in slabs of slices (MATLAB holds up to six whole-volume
  temporaries); their sums over a volume (the noise's mean, the histogram's mean and variance)
  are added slab by slab: an ulp or so of the sum, as MATLAB's own multithreaded sums vary.
* **Summation orders MATLAB does not document.** conv2's products are added in the kernel's
  order here (a kernel-outer-loop implementation); convZ.m's loop and errGaussRob's 256-term
  sum (left to right) as written. The reference tests allow for an ulp or so per term.
  align/numerics.py's estFilIntGrad sums convZ's taps as convZ.m does; analysis/registration.py
  `est_fil_int_grad` (motion compensation's) adds them in the other order (4e-16 relative apart):
  one helper could serve both.
* **errGaussRob with a negative variance** gives NaN here, where MATLAB's sqrt goes complex and
  fminsearch then compares real parts and sorts by modulus; the port's fminsearch treats NaN as
  the worst point. Only a degenerate histogram leads a fit there.
* **fminsearch** (mlab): MathWorks' fminsearch.m step by step (initial simplex, stable sort,
  the convergence test's eps terms, reflect / expand / contract / shrink); MATLAB's documented
  Rosenbrock run (85 iterations, 159 evaluations, 8.1777e-10) and its iterative display are
  reproduced. x0 of any real type is taken as double (MATLAB refuses a non-double); a complex
  function value raises; OutputFcn and PlotFcns are not ported; the 'simplex' display prints
  numpy's text; the message texts are MATLAB's as remembered (mralign_check records them).
* **Single precision.** Everything is computed in double; MATLAB computes parts of
  intensityContrastCorrection in single when the volumes are (the defaultPrecision preference
  'single').
* **The run's events.** MATLAB's message boxes (mrMsgBox: mrReduceVolume's, 'Please wait:
  interpolating slices, correcting intensity & contrast...', 'Only N slices. Padding ...') are
  'disp' messages, announced before the work they describe; the wait bar is 'progress' (None:
  closed); mrWarnDlg is a 'warn' message. The run calls `state.request_refresh()` once at its end
  from the thread that called `step()` (MATLAB's last refreshAlignDisplay); the displayed steps
  are 'display' events for the caller to redraw. NIter 0 (or less) runs one iteration and asks
  nothing, as MATLAB's `niter == 0` clause does; MATLAB's wait bar then gets `1/0`, the port's a
  full bar (1.0).
* **getGuiXform** is ported twice: align/manual.py `get_gui_xform` (the menus') and a private
  copy in align/compute.py with the same operations (tests/test_align_compute.py compares them).

### mrAlign: File, Manual Alignment and Compute Alignment menus, Export to mrLoadRet-4.5 and Export Talairach -- differences from MATLAB

Port of mrAlignGUI.m's callbacks (src/mrpytools/align/manual.py, fileops.py), saveSform.m and
exportTal2mrLR.m (src/mrpytools/align/session_export.py), 2026-11-30. The MATLAB check is
validation/mralignfile_check.m (suite `mralignfile`, tests/test_align_file_reference.py); the user
ran it on 2026-12-01 (R2025b Update 7), and the rows below say what it recorded where the port
had read MATLAB's behaviour from the source; a point still marked *(to be confirmed)* is not
observed yet.

Bug policy: crashes are fixed; errors that change a number or a file are fixed by default and
`matlab=True` reproduces MATLAB; visible quirks are kept.

#### Fixed by default, `matlab=True` reproduces MATLAB

| what | MATLAB | here | where |
|---|---|---|---|
| Header writes of Save Alignment, Save Alignment to File(s), Set Base Coordinate Frame | mlrImageWriteNiftiHeader rebuilds the header (mlrImageHeaderSave -> mlrImageGetNiftiHeader -> cbiWriteNiftiHeader): only dim, pixdim, datatype, bitpix, vox_offset, xyzt_units and the two transforms survive; scl_slope / scl_inter become 1 / 0 (**the stored values of a scaled integer image -- int16 with a slope, e.g. Philips data converted by dcm2niix -- read differently afterwards**), cal_min / cal_max, descrip, aux_file, intent, slice_start / slice_end / slice_code / slice_duration, toffset and dim_info are reset, qform_code 0 becomes 1, a .hdr's bytes after the 348 are dropped | only the sform rows (bytes 280-327), sform_code (254-255) and the NIfTI magic change; every other byte of the file is kept; the header is read back and checked. The sform_code written is MATLAB's effective one: the destination's code if it is above 1, else 1 (mlrImageGetNiftiHeader's rule; Save Alignment and Save Alignment to File(s) refuse by default a destination whose code is not 1 or 3: below). A .hdr is written to a temporary file and renamed onto it; a .nii's header is rewritten with one 348-byte write | fileops.py `write_sform_into_header` |
| Export to mrLoadRet-4.5's scan headers | saveSform writes mlrImageReadNiftiHeader's rebuilt header with cbiWriteNiftiHeader: the same resets for every scan file of the chosen groups | only the sform rows and sform_code change (the code is basesformcode exactly, also 0, as MATLAB's cbiWriteNiftiHeader writes it); the session's niftiHdr is read back with mlrImageReadNiftiHeader as MATLAB does | session_export.py `save_sform` |
| Load with a cancelled 4-D frame dialog | ALIGN.volumePath / inplanePath (and the destination's base, and the Export Talairach menu item) are already the new file's while the image and header stay the previous file's: a later Save Alignment / Set Base Coordinate Frame writes the previous header into the new file | nothing changes until the load succeeds | `mr_align_load_vol`, `load_inplane` |
| Set Alignment to Identity answered 'Flip X' | flipXMenuItem_Callback composes ALIGN.guiXform -- the old manual rotation / translation, not yet reset -- into the new identity, so the old manual alignment is kept only when the flip is asked for | the fields are reset first: the flipped identity | manual.py `initialize_identity` |
| Import and Compose Alignments, second file without `xform` | `load` puts the second file's variables into the workspace that still holds the first file's: `exist('xform','var')` is true and xform2 = xform1 -- the first alignment composed with itself (also the version test reads the first file's mrAlignVersion) | 'Invalid alignment file.' | `compose_alignment` |
| Export Talairach's sform_code test | `viewGet(v,'scansformcode')` without scan and group reads the view's current scan for every scan: one scan with code 3 skips all, a code-3 scan elsewhere is not skipped | each scan's own code | session_export.py `export_tal2mrlr` |
| Base .mat of Save Alignment / Set Base Coordinate Frame | `fullfile(<image's folder>, [stripext(base.name) '.mat'])`: a base .mat whose stored name differs from the image's (renamed files; a name with a dot) is saved under another name, possibly over an unrelated file | `<image>.mat`, the file Load reads | `base_mat_path` |
| Save Alignment / Set Base Coordinate Frame when `<image>.mat` is not a base file (2026-12-05) | `save <folder>/<name>.mat base` replaces the whole file. When the image is a run of a session -- a MotionComp, Averages or Concatenation scan loaded as source to align its mean (mrTools' usual second step), or reloaded as destination --, `<image>.mat` beside it in `<group>/TSeries` is **the run's own file**: motion compensation's evalstr, params, tseriesFileName and transforms (the motion estimates of Plots > Motion Correction Matrices and viewGet 'transforms'), an average's params, a concatenation's concatInfo. It is replaced by a file holding only `base`, and that information is lost | refused before anything is written (the header neither) when an existing `<image>.mat` holds no `base` variable or cannot be read as a MAT file, with a warning naming the file and what it seems to be: '(mrAlign) <path> is not a base file (it holds evalstr, params, tseriesFileName, transforms: the run's own information, its motion compensation): the alignment was not saved. To store an alignment for this run, use File > Export > Export to mrLoadRet-4.5.' (Set Base Coordinate Frame: '...: nothing was written. Set Base Coordinate Frame would replace that file with the destination's base: to make a base volume of this image, load a copy of it (in another folder) as destination.'). An existing base .mat is replaced, as before. *Not yet for Talairach > Set Talairach Tranform, which saves the destination's `<image>.mat` the same way (align/talairach.py `_store_and_save`).* | fileops.py `base_mat_problem`, `save_align`, `set_base_coordinate_frame` |
| Save Alignment / Save Alignment to File(s) with a destination whose sform_code is not 1 or 3 (2026-12-05) | the sform written is `volumeHdr.sform44 * guiXform * xform` with the effective code. With sform_code 0 the destination's sform44 is the identity (mlrImageReadNiftiHeader), so the source's sform maps its voxels to the destination's **voxel** coordinates, not millimetres, and gets sform_code 1: mrLoadRet places the source by it, tens of millimetres off (a later Reload Source as Destination and Export to mrLoadRet-4.5 copy that frame into every scan, with code 1, so without the export's code-0 warning). With code 2 or 4 (SPM's / FSL's aligned-anatomy and MNI frames) the source keeps the code, which mrLoadRet does not use: viewGet's scan2mag, scan2tal and base2mag handle only codes 0 (the qform), 1 and 3, so a scan with code 2 is placed by the identity matrix, a base anatomy by its qform, each with a one-time command-window warning | code 0: refused before anything is written (Save Alignment to File(s): before its file dialog), with a warning that says why and what to do -- File > Set Base Coordinate Frame on the destination first (it sets the destination's sform to its qform with sform_code 1, writing the destination's header and .mat: on a copy if that folder is not the user's), then save again; codes 2 and 4: a warning (mrLoadRet uses only sform codes 1 and 3, so it will not use this alignment), then saved all the same -- the sform is right in that frame, for programs that use it (main-session call: refusing would block SPM / FSL users of Save Alignment to File(s)). Save Alignment to File(s) follows Save Alignment (the same sform and code) | fileops.py `destination_frame_problem`, `save_align`, `save_align_to_file` |
| Save Resampled Source's base .mat | saved into the current folder (MATLAB's pwd) as `stripext(base.name).mat` -- next to neither the source nor the output, possibly over an unrelated file of that name | not written (the output gets no .mat, as in MATLAB); `matlab=True` writes it into the current folder | `save_aligned_source` |
| Load Destination after a Check Alignment | the corrected volumes stay; Show Mosaic reuses them for the new destination when the new xform happens to equal xformICCorrection | cleared | `mr_align_load_vol` |
| Load Destination without a .mat after another destination (also Reload Source as Destination) | mrAlignLoadVol sets only `name`, `data`, `hdr` and `permutationMatrix` of the existing ALIGN.volBase; isbase keeps every field it finds, so the **previous destination's vol2mag, vol2tal and talInfo** (and range, clip, coordMap, type ...) survive, unless the new volume is canonical (vol2mag) or has sform_code 3 (both) -- and are written later: Save Alignment puts them into the source's base .mat, Set Base Coordinate Frame into the new volume's .mat, Export to mrLoadRet-4.5 into every scan (scanvol2tal / scanvol2mag), Export Talairach (still enabled from before) into scans, ROIs and bases: **wrong Talairach coordinates** | a base of its own (`_new_base`: vol2mag / vol2tal only from the volume's own header) | `mr_align_load_vol` |
| 'mrLoadRet is open on session X? Ok to close and open on X' (Export to mrLoadRet-4.5 / Export Talairach through the file dialog) -- **a main-session decision, open to the user's veto** | asked after every file-dialog pick: uigetfile's folder ends with a file separator and MLR.homeDir does not, so its strcmp never matches -- also when nothing else is open; 'No' aborts the export with '(saveSform) Could not open a view to X'. In mrPyTools mrAlign runs in a process of its own: 'Yes' would close no main window, and 'No' would only abort | asked only when this program really has another session open (real paths compared: a link or a trailing separator is the same folder); after the export a message says that a mrLoadRet window -- mrPyTools' or MATLAB's -- open on that session must close and reopen it to see the new alignment | session_export.py `_open_view` |

#### Fixed (MATLAB fails)

| what | MATLAB | here |
|---|---|---|
| Save Alignment / Set Base Coordinate Frame in a folder whose path has a blank | `eval(sprintf('save %s base', path))` splits the path: fails after the header was written | written (matfile.savemat, a temporary file renamed into place) |
| Save Resampled Destination | `[byteswritten,hdr] = mlrImageWriteNifti(...)`: mlrImageWriteNifti assigns no output -- fails after writing the file, before the base .mat (recorded: 'Output argument "byteswritten" (and possibly others) not assigned a value ...') | the file written, no .mat (what MATLAB leaves on disk) |
| Import and Compose Alignments, Cancel at the second file | the second file is loaded before its test: `load([])` fails (recorded: 'Argument must be a text scalar.') | nothing happens |
| Import from mrAlign-4.2, invalid file | calls the undefined `myErrorDlg` | 'Invalid alignment file.' (MATLAB's mrErrorDlg text) |
| Load Destination, .mat without `base` | `ALIGN.volBase = base` of an undefined variable | taken as no .mat (a base is made, the canonical / Talairach checks run) |
| Load Destination, a single-slice image | `min(ALIGN.coords, ALIGN.volSize)` of a 3- and a 2-element vector | refused with the source's message '(mrAlignGUI) Single-slice images are not supported' |
| Save Alignment / Save Alignment to File(s) / Save Resampled Source / Destination / Export to mrLoadRet-3.1 without a destination (or source) | `ALIGN.volumeHdr.sform44` of [] etc. (some after resampling) | a warning before anything is done |
| Set sform with a source but no destination | srcSform needs `ALIGN.volumeHdr.sform44` | the dialog shows the source's qform and changes nothing |
| Write Tif Image without a destination | refreshAlignDisplay returns no image | '(mrAlignGUI) Nothing to write: load a destination volume first' |
| Reload Source as Destination without a source (menu disabled) | `mrAlignLoadVol([])` | a warning |
| Export Talairach, 'different volume' question | `any(strcmp(sameVol,'Skip'),strcmp(sameVol,''))` makes the second test any()'s dimension -- 0 for every answer but a closed dialog: fails whatever the user answers (recorded for Skip, Continue and Abort: 'Dimension argument must be a positive integer scalar, a vector of unique positive integers, or 'all'.'; with a closed dialog skipScan is undefined) | Skip or a closed dialog skips, Continue sets vol2mag (with MATLAB's message), Abort stops without saving |
| Export Talairach, a group name with characters mrParamsDialog renames | `groupParams.(groupName)` of the raw name | the name mrParamsDialog gave the checkbox (fixBadChars, as saveSform does) |
| Export Talairach with an empty vol2tal (the menu item stays enabled after another volume is loaded whose .mat holds a base without vol2tal; after a volume **without** a .mat MATLAB's vol2tal is not empty but the previous volume's -- the data error above) | viewSet's 4x4 check fails half-way | refused before anything happens |
| A complex number typed into a rotation / translation field ('1+2i') | str2double gives a complex value; getGuiXform's matrix -- ALIGN.guiXform -- becomes complex and the redraw fails (recorded, case `fieldsComplex`: interp3's 'Input coordinates must be real.' in transformInplanes, from refreshAlignDisplay in the field's callback), as every later redraw does until the text is changed | its real part (a complex value with a NaN part is 0, as MATLAB's isnan sees it) | state.py `AlignGui.get_values` |
| A singular matrix in `A \ B` (initial xform, Set sform, initialize from the headers) | warns 'Matrix is singular to working precision.' and goes on | the same warning; the result an LU solve dividing by the zero pivot gives (MATLAB's exact Inf / NaN pattern depends on its BLAS) |

#### Different on purpose (no switch)

* **Data safety before writing a session** (Export to mrLoadRet-4.5): every target file is
  checked first (readable header, writable file, not compressed -- MATLAB fails half-way on a
  .nii.gz) and mrSession.mat against what this program read (check_session_file); a problem
  writes nothing. mrSession.mat is read again after the dialogs if another program changed it
  while they were open (and only this command's view uses it), so that a conflicting save can
  only happen while the files are written. Each scan header's bytes are kept before it is
  written: if a header write fails half-way (also its read-back check), or mrSession.mat cannot
  be saved -- another program changed it during the export and overwriting it was cancelled --,
  every header written is put back as it was, the scans' fields in memory too, and the error
  says that nothing was exported (a header that cannot be put back is named). MATLAB writes
  header after header and saves the session at the end. A destination with sform_code 0 is
  warned about before that code goes into the scans: mrLoadRet ignores a scan's sform when its
  code is 0 and places it by its qform, so the alignment is lost (MATLAB writes it silently;
  `matlab=True` too). Since 2026-12-05 so is one with sform_code 2 or 4 (SPM's / FSL's
  aligned-anatomy and MNI frames; any code but 0, 1 and 3): mrLoadRet places a scan with such a
  code by the identity matrix (session_export.py `SFORM_CODE_UNUSED_WARNING`; a warning, not a
  refusal, as for code 0). The same checks run before Save Alignment, Save Alignment to File(s) (all
  the files chosen: none is written when one cannot be, and those written are put back after a
  failure half-way) and Set Base Coordinate Frame -- for these two also their base .mat: its
  folder writable and an existing .mat writable (MATLAB's save fails on a read-only .mat after
  the header was written; a rename would replace it silently) and a base file (a run's own .mat
  is not replaced: the table above), and the header is put back when
  the .mat cannot be saved --; Save Alignment / Set Base Coordinate Frame first check that the
  file still has the dimensions, data type and data offset it had when it was loaded. A file
  chosen in a save dialog (Export Alignment / to mrLoadRet-3.1, Save Resampled Source /
  Destination, Write Tif Image) that exists read-only, or in a folder that is not writable, is
  refused before anything is written. A non-finite sform (a singular transform) is never
  written.
* **mrLastView.mat** (Export to mrLoadRet-4.5's last step): only the view's baseVolumes field is
  read to list the bases, and the bases left are copied byte for byte (io/matsplice.py
  `remove_struct_array_elements`: the struct array's elements are cut out of the file as they
  are, its dimensions set to MATLAB's after the deletion -- a column stays a column, anything else
  becomes 1 x n --, nothing decoded or re-encoded). This matters because MATLAB's mrSaveView
  saves each base's graphics handle (`baseVolumes(i).h`, a matlab.graphics.primitive.Image or
  Patch: an MCOS object whose contents are in the file's subsystem data) and mrPyTools' MAT writer
  cannot write MCOS objects: the bases left keep their handles' bytes, and the subsystem data is
  kept as it is (the handles of the bases taken out stay in it, unreferenced -- as in a file
  MATLAB loads only one variable of, which mlrLoadLastView's `load(filename,'viewSettings')` does
  with every mrLastView.mat). mrLoadRet sets each base's handle again when it draws
  (refreshMLRDisplay's viewSet 'baseHandle'; viewGet 'baseHandle' returns [] for a stale one).
  Every other field of the view, viewSettings and the subsystem data keep their bytes; the file
  is read through a memory map and written piece by piece (the example session's 219 MB file:
  0.3 s); the result is read back and checked -- byte ranges, the dimensions, the field decoded
  equal to the bases left with as many handles -- before it replaces mrLastView.mat. The bases'
  names shown in 'Choose bases to remove' are checked against the file again just before the
  removal (another program may have saved it while the dialog was open): if they changed nothing
  is removed. A file mrPyTools cannot change (MAT v7.3, big-endian, 2 GB or more, read-only, a
  view that is not a 1x1 struct) is reported before the dialog, with how to remove the bases by
  hand (open the session in mrLoadRet, View > Remove Many Base Anatomies, quit). MATLAB loads and
  re-saves the whole view (-V6; -v7.3 above 2 GB). *(To be confirmed in MATLAB: that it loads a
  file whose subsystem data holds the handles of bases taken out -- `load('mrLastView.mat')` in
  the session after an Export to mrLoadRet-4.5 from mrPyTools that removed a base, on a copy of a
  session; mralignfile_check's session saves real graphics handles in its bases so that its
  Export to mrLoadRet-4.5 case compares MATLAB's removal from such a file with the port's.)* An
  old mrLastView.mat (viewSettings.version < 2) is read as the port's lastview reads it, not
  renamed to mrLastView.mat.old as MATLAB >= R2014b does. A file that cannot be read gives
  MATLAB's message.
* **The views MATLAB leaves open** -- Cancel in saveSform's groups dialog, mrLastView.mat without
  a view, exportTal2mrLR, which never deletes its view -- are deleted (the session is closed
  again when no other view is open). A session open in this program with a window is not closed
  by the 'mrLoadRet is open on session ...' question's Yes (refused with a warning; MATLAB's
  `clear global MLR` would leave that window broken).
* **No `cd`**: saveSform and exportTal2mrLR `cd` into the session folder and stay there (later
  file dialogs start there); here the working directory is not changed.
* **Save Resampled Source of a 4-D source**: written whole (MATLAB's array, the source's data
  type) up to 256 MB as doubles; a larger one frame by frame (float32 for an integer source:
  MATLAB holds `zeros([volSize nFrames])` and runs out of memory).
* **Export Talairach's base loop without a GUI**: the question's default is Yes forever; a
  cancelled file dialog ends the loop (with a GUI the user answers, as in MATLAB). Scripts give
  `rois=` / `bases=` file lists.
* **Quit**: mrSetFigLoc('mrAlignGUI', position) + saveMrDefaults write only `figloc.mrAlignGUI`
  into ~/.mrDefaults.mat (read again just before writing, as core/prefs.py's save_prefs does),
  and only when the window passes its position; the preferences themselves are saved when they
  are set (Edit > Preferences), so there is nothing else to write.
* **Import from FLIRT**: dlmread is MATLAB's own reader; here white space, commas, semicolons
  and tabs separate numbers, rows of different lengths are padded with 0 (dlmread's rule), the
  error text of a non-numeric file is the port's.
* **Dialogs**: questdlg's title is not shown (mlr.ui.ask_question has none; the question text is
  MATLAB's); a dialog closed with its close button answers its default where MATLAB's answers ''.
  Each command shows its dialogs independently (MATLAB's mrParamsDialog closes any open one, so
  opening Set sform closes the Advanced Alignment Menu).
* **The Advanced Alignment Menu's 'rigid' row** has MATLAB's empty option '' left out
  (mrParamsParse skips it; the port's parser would make it a leading blank of the help text).
* **read_only** (`python -m mrpytools.align --read-only`): every command that writes an image,
  header, alignment, TIFF or .mat file, or a session, is refused with a warning before its
  dialogs (no file dialog is shown). Preferences (Edit > Preferences, the window position at
  Quit) are still saved, as the main window does with --read-only.
* **The text fields** are read with MATLAB's str2double rules (mlab.str2double, after its
  str2double.m: '1,000' and the misplaced '1,5' are 1000 and 15 -- commas are taken out --,
  '1_0' and '1d3' are NaN, hence 0; 'Inf' and 'NaN' in any case; the complex forms
  'a+bi', 'bi', 'a+b*i' ...), not Python's float() (which read '1_0' as 10 and '1,000' as
  nothing). R2025b reads hexadecimal text, undocumented: '0x10' is 16 (recorded; the port had
  guessed NaN); a hexadecimal text whose last digit is e or E is NaN here, as MATLAB users report
  of MATLAB (the e taken for an exponent: MATLAB Answers 1450524, 2162895); a hexadecimal point
  or p exponent, binary ('0b101') and the 0x literals' type suffixes ('0x10u8') are NaN here
  *(to be confirmed: mralignfile_check records them since 2026-12-01)*. mralignfile_check
  recorded MATLAB's value of 22 such texts on 2026-12-01 -- all as here --, 37 with str2double's
  own values (NaN kept) since its version of that day.
* **A singular sform / qform** (a corrupt header) does not stop MATLAB (recorded, case
  `volSing`: an sform whose third row is 0): getPermutationMatrix's inv warns 'Matrix is
  singular to working precision.' in the command window, once per call -- twice for a
  destination without a .mat; printed here too --, the rank warning follows and the load goes on
  with the identity as permutation matrix (MATLAB's inv takes the diagonal 3x3 term by term),
  as here. For a singular 3x3 that is not diagonal MATLAB's inv gives Inf entries and the
  permutation matrix would be NaN (not recorded: every orientation button would show the first
  dimension, and the NaN matrix would be saved in the base .mat): the identity here as well.
  (The port had claimed that MATLAB fails in getPermutationMatrix.)

#### Kept as MATLAB (visible quirks)

* viewSet 'scanTalInfo' does not exist: '(viewSet) Unknown parameter scanTalInfo' once per scan
  exported (MATLAB also prints the view struct: not reproduced).
* Export Talairach's base loop shows loadAnat's file dialog once more after 'No' (recorded, case
  `exportTalBases`: the export's questions and file dialogs in MATLAB's order); mrSession.mat
  is saved even when no scan was exported.
* Cancel in Save Alignment to File(s) warns 'File  not found.' (two blanks): R2025b's
  `exist([],'file')` is 0, not an error, so the loop runs once with the dialog's [] (recorded,
  case `saveAlignToFilesCancel`; the port had taken it for a crash and done nothing). Nothing is
  written. Cancel in Import Alignment, at the first file of Import and Compose, in Import from
  mrAlign-4.2 and in Import from FLIRT returns quietly, as MATLAB's `if ~exist(pathstr,'file'),
  return` does (recorded for Import Alignment, case `importCancel`).
* The two mrLoadRet-3.1 / mrAlign-4.2 conversions are not inverses: importing an export gives
  `inv(shiftOriginXform) * M * shiftOriginXform` (export right-multiplies by the shift, import
  left-multiplies by its inverse; MATLAB's comments say neither was tested).
* The canonical-volume warning's two blanks ('treating it  as'); MATLAB passes it as a column of
  characters (`]'`), which only a warndlg (verbose 'Yes') shows one character per line.
* Undo Last Alignment clears the misspelled `ALIGN.oldGuiTranlastion`: oldGuiTranslation stays
  (harmless: the next undo needs a new oldXform, which computeAlignment sets with both).
* Set Base Coordinate Frame says 'Setting sform_code=1' whatever code the header keeps
  (cbiSetNiftiSform changes only a code of 0); Save Alignment keeps the destination's code in
  memory while the file gets the effective one (they differ only for code 0, written with
  `matlab=True`: by default a code other than 1 and 3 is refused).
* Messages and titles as MATLAB spells them ('alignement', 'Set xfrom of source to dest',
  'Talaiarch', 'dentiy', 'whold', 'estiamting', 'Save Resampled Destination' aborting as
  'saveAlignedSource aborted', Write Tif's 'Specify alignment file').
* Every load resets the window to the sagittal button and the fields to 0; the Export Talairach
  menu item, once enabled, stays enabled when another volume is loaded.

### mrAlign: the image, the Talairach tool, Check Alignment (2026-11-30)

mrAlign's image (refreshAlignDisplay.m): align/display.py `refresh_align_display(state)` -> the
rows x cols x 3 doubles MATLAB's `img` holds (None before a volume is loaded), drawn by the window
with row 1 at the top and square pixels (`image(img); axis off; axis image`); `to_rgb8` gives
the bytes. Talairach > Set Talairach Tranform (mrAlignGUI.m setTalXform_Callback) and talairach.m:
align/talairach.py `set_tal_xform(state, on_done)`, `talairach(filename | talinfo, on_done)` and
the tool `Talairach` (MATLAB's `gTalairach`, a method per handler). Check Alignment > Show Mosaic
(checkAlignmentGUI.m/.fig) and Joint Histogram: align/checkfig.py `show_check_alignment(state)`,
`CheckAlignmentGUI`, `show_joint_histogram(state)` (the numbers from align/compute.py). All
Qt-free: the views are FigureSpecs shown with `mlr.ui.show_figure`, MATLAB's controls modeless
parameter dialogs (notes/05, notes/06). Validated against literal transcriptions of the MATLAB
code (tests/test_align_display.py, test_align_talairach.py, test_align_checkfig.py) and against
MATLAB R2025b itself: `validation/mraligndisplay_check.m` (the user's run of 2026-12-01;
tests/test_align_display_reference.py, suite `mraligndisplay`, 41 tests): refreshAlignDisplay's
17 states every pixel to 1e-12; the Talairach tool after every step of seven runs and five Set
Talairach Tranform runs -- the state, the three views' images, titles, labels, pointers and axes,
the dialog's values, whether it is open, the talinfo returned, the base .mat saved; Check
Alignment's figure on 5 and 12 slices and constant slices; the ticks; MATLAB's character size
(align/runner.py MATLAB_CHAR_SIZE, 7.04 x 15.04 pixels, from checkAlignmentGUI's figure in
pixels and characters).

#### Fixed on purpose (`matlab=True` reproduces MATLAB)

| MATLAB | mrPyTools |
|---|---|
| talairachControlsHandler (talairach.m:152) sets `gTalairach.pos(3) = currentPos(2)`: after any change in the dialog the axial view shows slice currentY and the red current point is drawn at z = y in the sagittal and coronal views; stepping or typing currentZ moves nothing (a user aiming the red point by currentZ stores a point the views never showed). Recorded in R2025b: three currentY steps took the axial view to slices 9, 8, 7 with currentY; currentZ 17 moved nothing | `pos(3) = currentPos(3)`; `Talairach(..., matlab=True)` / `talairach(..., matlab=True)` keep MATLAB's (the reference tests replay MATLAB's runs with it) |

#### MATLAB errors fixed (no number changes; no switch)

| MATLAB | mrPyTools |
|---|---|
| A current point outside the view volume fails the next redraw (`viewVol(sliceNum,:,:)`: index error; the views stop following): a click outside the image writes its coordinates into currentX/Y/Z although mouseDownHandler refused it, and the next edit takes them; a point typed or shown that a straightened view puts outside; MATLAB's pos(3) = currentY beyond dim(3). Recorded in R2025b (run 'outside': a click at (40, 40) of the sagittal view, then an edit): pos [12 40 40], the sagittal view redrawn, the coronal view cleared (its `cla` runs before the failing index), the axial view not reached | the views go to the nearest slice (each coordinate taken into 1 ... dim); the dialog keeps the numbers and the points stored are MATLAB's |
| setTalXform_Callback initialised from `volBase.vol2tal` stores the points as columns (`talInfo.AC = points(1:3,1)`): OK then fails (`points = [talInfo.AC;...]'` is 1 x 24; `talPoints*pinv(points)`: 'Incorrect dimensions for matrix multiplication', recorded in R2025b) and a straightened view draws them in the wrong places (xformVol2View of a 3x1 gives a 3x3) | rows (1 x 3), as every other path has them: OK saves vol2tal |
| setTalXform_Callback saves with `eval(sprintf('save %s base', matFilename))`: a path with a blank fails after ALIGN.volBase was changed (R2025b: "'vols/talvol.mat' is not a valid variable name") | io/matfile.py savemat (MATLAB's default v7, compressed), whatever the path |
| setTalXform_Callback waits in talairach's `uiwait` while mrAlign's other callbacks run, then stores the points in whatever `ALIGN.volBase` / `ALIGN.volumePath` hold: after File > Load Destination (or Reload Source as Destination) loaded another volume while the tool was open, OK stores the first volume's points as the new destination's vol2tal / talInfo and saves them into the new volume's .mat | the points belong to the destination the tool started on: OK after `state.volume_path` changed stores and saves nothing -- '(mrAlignGUI) The destination changed while the Talairach tool was open: not saved', `on_done(None)` (no switch: it would only write one volume's points into another's file). The same destination loaded again, or its base changed by Set Base Coordinate Frame, takes the points as MATLAB does. `talairach.cancel_current_tool()` ends an open tool, for a command that loads a destination |
| The 4-D volume's 'Choose volume to use (0 for mean)' cancelled, or a file that does not exist: talairach returns the talinfo it was given -- setTalXform_Callback then fails (from scratch: no AC field) or saves the old points again | the tool ends as Cancel (`on_done(None)`); nothing saved |
| Closing one of the three views runs endHandler (its DeleteFcn, `talairach('end',1)`): the views close and `ok` becomes 1, but `uiresume` goes to the current figure, not the one talairach waits on (talairach's bare `uiwait` waits on the figure current when it began: mrParamsDialog's hidden help figure, made last) -- the dialog stays, and its later edits fail ('Argument must be a Figure object': `figure()` of a deleted window, after the points were changed). Recorded in R2025b (run 'closefig'): the dialog stayed, talairach waited on the help figure, and the dialog's OK returned the points | the views close and the dialog stays; its OK returns the points, Cancel nothing; edits change the points without drawing |
| A second talairach while one is open takes over the global and the dialog while the first call still waits | the first tool is cancelled first |
| checkAlignmentGUI's window closed with its close button: the OutputFcn then reads `handles.output` of a deleted figure (an error) | closing the window or the dialog (OK, Cancel, close button) closes both |
| refreshAlignDisplay: a slice number beyond the volume (an index error) | the nearest slice |

#### Kept (as MATLAB)

- refreshAlignDisplay's own `rescale2rgb`: no gamma, `round(255*t)+1`, and `max(1, min(indices,
  N))` -- MATLAB's min skips NaN, so a NaN voxel of the volume (and every pixel of a constant
  clip, 0/0) takes the colormap's last row: white for gray(256) and for `hot(272)(17:end)`.
  (mrUtilities' rescale2rgb, render/imgproc.py, gives NaN the first row.)
- transformInplanes' rounding of the display xform to 1e-7, the trilinear interp3 with NaN
  outside (a point on the last voxel is inside), `alpha * ~isnan(overlay)`, the Overlay toggle
  showing only the base when off, Transpose then Flip.
- A singular `guiXform * xform` (a degenerate sform): MATLAB's inv prints "Warning: Matrix is
  singular to working precision." and returns Inf, the display xform is all NaN, the overlay all
  NaN -- only the destination shows, and the warning comes at every redraw (`mlr.disp`; numpy's
  inv raises, which made every redraw fail before 2026-12-01).
- mouseDownHandler's strict test `mouseX < dim`: a click on the last row or column of a view is
  refused (the pointer becomes an arrow) -- and the dialog still gets its coordinates.
- The dialog's initial currentX/Y/Z are the view position (`pos`), as initTalairachControls
  writes them, also when a talinfo brings a turned vol2view.
- Each straighten starts from the volume itself (`vol2view = eye(4)` first); getRotMatrix's
  angles (`-asin` in xy, `asin` in yz and xz: the sign of the adjacent side is lost) and its
  printed '(talairach) xy rotation = ... deg' lines (three at every redraw of a plane);
  calcACPCSliceCoords' grid `-dim(1):dim(1)` on every axis; the yellow points and the red
  current point drawn only while displayPoints is on.
- The views: `256*((slice-min)/(max-min)).^0.4` into MATLAB's 1536-row colormap (yellow 512, red
  1024, the plane `value/2+640` in cyan), `flipud(slice')`, `axis square` -- the slice stretched
  to a square box (the coronal and axial views of a 176 x 256 x 256 volume too) --, `axis on`
  with x and y labels, and the y tick labels flipped as dispVolumeSlice flips them (label t at
  row `YLim(2)-t`: half a voxel off the slice it names); the windows untitled (mlrSmartfig names
  no figure; NumberTitle off).
- Closing a view window makes `ok` 1 (MATLAB's endHandler without an argument).
- checkAlignmentGUI: `imagesc` per image with its own colour limits, gray(256), axis image off,
  the titles per correction, the slider's SliderStep `[1/(n-1) 10/(n-1)]` -- also above 1 for
  fewer than 11 slices (R2025b keeps `[0.25 2.5]` for 5 slices, without an error or a warning);
  GUIDE's singleton (a second Show Mosaic reuses the window); the recompute buttons reset the
  slider to 1. The window's colour is the one MATLAB R2025b shows: its theme's default figure
  colour `[0.9608 0.9608 0.9608]` (245/255, `checkfig.WINDOW_COLOR`) -- MATLAB does not show the
  .fig's Color `[0.702 0.702 0.702]` (until 2026-12-01 the port drew that grey). A constant
  slice is drawn mid-grey, as MATLAB's automatic colour limits draw it: for constant data `c`
  MATLAB's CLim is `[c-1 c+1]` (recorded: `[6 8]`, `[-1 1]`, `[-3.5 -1.5]` for 7, 0, -2.5), so
  the slice takes gray(256)'s row 129; each image of the window -- and the joint histogram's --
  is given MATLAB's limits (plot/figure.py `auto_clim`; until 2026-12-01 a constant slice was
  black). Since the user's decision of 2026-12-01 every auto-scaled image window of the port
  (plot/figure.py, `Image(clim=None)`) uses MATLAB's automatic limits, a constant image drawn in
  the colormap's middle colour and its colour bar spanning c-1 ... c+1, as imagesc does.

#### Other differences

- The views are three named windows ('talairach1', 'talairach2', 'talairach3': mlrSmartfig's
  names), the controls a modeless dialog beside them; talairach returns at once and calls
  `on_done(talinfo)` when it ends (MATLAB waits in `uiwait`). checkAlignmentGUI's slider and
  buttons are rows of a modeless dialog beside the images (the slider: a number field whose
  arrows step one slice; its 10-slice step is not offered), its OK the dialog's OK (Cancel and the
  close button close too); MATLAB's `uiwait` blocks nothing else in mrAlign either.
- The Set Talairach Points dialog's close button is Cancel (the tool ends, nothing is returned),
  as every modeless dialog's in the port. MATLAB's does nothing -- recorded in R2025b (part B,
  run 'closebutton'): mrParamsDialog's altCloseHandler sets `gParams.ok = -1` and calls
  `uiresume` on the current figure, the dialog clicked, while talairach's bare `uiwait` waits on
  mrParamsDialog's hidden help figure (the figure current when it began; the same reason the
  view windows' endHandler does not end it, above): the dialog and the three views stay,
  talairach goes on waiting, and its OK or Cancel end it later (the run's Cancel returned `[]`).
  (A close button that ignores the click, as MATLAB's, would need the parameter dialog,
  gui/paramsdialog.py, to refuse its close event.)
- The dialog's numbers: MATLAB's mrParamsDialog writes a number that is not an integer with
  '%.6f' and its callback reads every field back from that text (mrParamsGet), so after any edit
  the points talairachControlsHandler stores are rounded to 6 decimals (a point from a vol2tal:
  11.818182 for 11.8181818...); the port keeps them exactly (its parameter dialog shows '%.6g'
  and returns the numbers not edited as they are, as the Transforms dialogs earlier in this file
  do). Points set by a click or setPoint are whole voxels: no difference; for points that are
  not, the vol2tal saved differs from MATLAB's in the 7th decimal at most.
- The three Talairach views and Check Alignment's window are graph windows, with their File menu
  (Save As..., Print...: gui/graphwindow.py; "the graph windows' File menu is enough", the
  user's answer (g) of 2026-11-30); MATLAB's have no menu bar (talairach.m's initHandler sets
  MenuBar 'none', checkAlignmentGUI.fig has it). The joint histogram's `figure` has MATLAB's
  default menu bar: no difference there.
- Check Alignment's three images are a 1 x 3 grid of equal cells; MATLAB's subplot positions
  (`[.01 .15 .32 .80]`, `[.34 .15 .32 .80]`, `[.67 .15 .32 .80]`: the bottom 15 % holds the
  controls, which are a dialog here) are recorded as `checkfig.AXES_POSITIONS`, with the .fig's
  size and controls (`FIGURE`, `CONTROLS`), but not used -- a FigureSpec has no axes positions.
- `axis square`: a FigureSpec has none, so each view's image is placed on a unit square
  (`equal`) and the click handler maps the square back to MATLAB's pixel coordinates; the ticks
  are MATLAB's default ones as `auto_ticks` approximates them (a step 1, 2 or 5 times a power of
  ten, at most ten ticks; MATLAB also weighs the axes' size in pixels, which mlrSmartfig's saved
  figure positions set) -- validated against MATLAB R2025b's default figure (mraligndisplay_check
  part F, nine image sizes) and the three views of its part B (the same ticks, the y labels
  flipped as described). MATLAB's crosshair pointer over the views is `Talairach.pointer` (a
  FigureSpec sets no pointer).
- The 'Warping volume' of a straighten resamples 2^20 voxels at a time (MATLAB's warpAffine3 makes
  the coordinates of the whole volume at once: ~1.5 GB for 256^3); the values are warpAffine3's
  (myCinterp3's edge move included, analysis/registration.py).
- talairach.m's slice cache (`mrCache('init',50)`, `getCacheID`) and `sliceCoords` are not
  ported: nothing reads them.
- An integer volume is scaled as doubles in refreshAlignDisplay (MATLAB's integer arithmetic
  saturates; cbiReadNifti returns doubles unless the defaultPrecision preference says otherwise);
  a single-precision volume or inplanes are scaled in single precision as MATLAB does (single -
  double is single), interp3 of single inplanes computed in double and returned as single
  (R2025b's image of part A's 'single' case agrees to 1e-12).
- The base and the overlay always have the slice's shape (MATLAB's `squeeze` turns the slice of a
  volume with a dimension of size 1 into a row that no longer lines up with the overlay; such a
  volume already fails elsewhere in mrAlign).
- Joint Histogram: a window titled 'Joint Histogram' (MATLAB's `figure`: 'Figure n') that closes
  at the next key press in it, without blocking mrAlign (MATLAB's `pause`); 'Press a key to
  continue...' goes to the log. In MATLAB the menu item cannot run at all: `regInplanes` is not in
  mrTools (align/compute.py's joint_histogram says what it uses instead).
- Set Talairach Tranform is refused in read-only mode (`state.read_only`: it saves the volume's
  base .mat), also when read-only is switched on while the tool is open.

#### Verified against MATLAB R2025b (validation/mraligndisplay_check.m, 2026-12-01)

What the check recorded that the port had assumed (tests/test_align_display_reference.py):

- The ticks MATLAB chooses (part F, nine image sizes) and the views' y labels, flipped as
  dispVolumeSlice flips them: as `auto_ticks` and the views give them.
- After a refused click the dialog shows the clicked point's coordinates (currentY 40, currentZ
  -19 for a click at (40, 40) of the sagittal view), as the port.
- talairach does not return when a view is closed: the dialog stays and its OK returns the
  points (run 'closefig'); the dialog's close button does nothing (run 'closebutton'; the port's
  is Cancel, above); talairach's `uiwait` waits on mrParamsDialog's hidden help figure at every
  step.
- interp3 'linear' with a NaN inplane voxel of weight 0 (on the grid: left out, as interp2 was
  measured to; between the grid it spreads to its neighbours): part A's 'nan_inplane' and
  'nan_inplane_shift' agree to 1e-12, as do the single-precision case and the other 14 states.
- checkAlignmentGUI's SliderStep above 1 (`10/(n-1)` for n < 11): R2025b keeps it, without an
  error or a warning -- Show Mosaic works for 5 slices, as the port's.
- A constant slice in Check Alignment: MATLAB's automatic CLim `[c-1 c+1]`, mid-grey -- the
  port drew it black until 2026-12-01 (now `auto_clim`, above); the window's colour: R2025b's
  default, not the .fig's grey (now `WINDOW_COLOR`, above).
- R2025b keeps a title of two lines (`sprintf('%s\n...')`) as a cell column of its lines -- the
  same text as the port's.

### mrAlign: the window and the program (2026-12-01)

mrAlign's figure (mrAlignGUI.fig, mrAlignGUI.m's control callbacks and menus) in Qt:
gui/alignwindow.py `AlignWindow`, with its Qt-free side in align/runner.py (the alignment computed
in a worker thread: `AlignmentRunner`; the menu items' commands: `menu_dispatch`; their enabling:
`menu_enabled`; the .fig's layout: `CONTROLS`, `FIGURE_POSITION`, `AXES_POSITION`; MATLAB's figure
Position in characters to and from pixels: `figloc_geometry` / `geometry_figloc`). The program:
`python -m mrpytools.align [--read-only] [destination] [source]` (align/app.py; also `mrpytools
align ...`). Everything the window does is align/'s (state.py, manual.py, fileops.py,
session_export.py, compute.py, display.py, talairach.py, checkfig.py); the window builds the
widgets, forwards the user's actions and shows the state again after each.

Tests: tests/test_align_runner.py (the runner with real worker threads and with deterministic
interleavings, Stop before and during the iterations -- before them no iteration runs, also with
a real worker --, a failing step, a worker that cannot start, a wait bar that cannot close, the
question / end / error waiting while the window cannot handle them, abandoning a run while it
iterates, in its last phase and after it finished, the dispatch over every menu item, the
enabling, the geometry and what Quit saves, the program's arguments) runs anywhere;
tests/test_align_manual.py has the crop region's source check; tests/test_gui_align.py (marker
`gui`: the window on a synthetic NIfTI pair written into tmp_path) on the Mac: `python -m pytest
-m gui tests/test_gui_align.py -rs`.

#### Kept (as MATLAB)

- The menu bar: mrAlignGUI.fig's menus, items, order, separators and submenus (Import, Export),
  MATLAB's labels ('Set Talairach Tranform', 'import from FLIRT alignment text file'), no
  shortcuts (Quit's Cmd-Q is macOS's, as in the main window). Each item's Enable is the .fig's as
  the callbacks change it (Reload Source as Destination after a source; Set Talairach Tranform and
  Set Base Coordinate Frame after a destination; Export Talairach to mrLR4.5 once the destination
  has a vol2tal -- the Talairach tool's OK), read whenever a menu opens.
- The controls in the .fig's arrangement: sagittal / coronal / axial; Slice and its slider, Alpha
  and its slider; Transpose, Flip, Overlay; Translation and Rotation, each field between a '<' and
  a '>'. They keep their size in characters and stay at the bottom left when the window is
  resized (MATLAB's character Units); the image takes the rest of the window (the axes'
  normalized Position).
- The fields hold MATLAB's strings: a value a command sets is num2str's text; what the user types
  stays as typed (text that is no number counts as 0, as str2double's NaN -> 0). The callback runs
  on Return and when the field loses the focus after a change; Esc does nothing.
- The arrows: 1 per click, 10 with Shift, 0.1 with the Command key (MATLAB's CurrentModifier
  'command'; on macOS Qt's Control modifier is the Command key, its Meta modifier the Control key,
  which -- MATLAB's 'control' -- steps 1).
- The sliders: MATLAB's Min / Max / SliderStep (the slice slider setAlignGUI 'nSlices''s 1 ... n,
  [1/(n-1) 10/(n-1)]; the transparency slider MATLAB's default 0 ... 1, [0.01 0.1]); an arrow key
  steps SliderStep(1), Page Up / Down or a click in the trough SliderStep(2) from the value, the
  callback runs when the thumb is released, not while it is dragged (gui/panellayout.py
  SliderScale, gui/paneldock.py PanelSliderStyle: as the plugin panels' sliders).
- The image: refreshAlignDisplay's `image(img); axis off; axis image` -- as large as fits,
  centred, square pixels, nearest-neighbour, no ticks. Before a destination is loaded, the .fig's
  empty axes: a white square with its left and bottom axis lines.
- The title: 'mrAlignGUI', then setAlignTitle's 'mrAlign: <source> -> <destination>'.
- File > Quit: quitMenuItem_Callback -- the state cleared, mrSetFigLoc('mrAlignGUI', Position) and
  saveMrDefaults (align/fileops.py quit_align: only figloc.mrAlignGUI of ~/.mrDefaults.mat is
  written), the window closed. The position is MATLAB's `get(handles.figure1,'Position')`: in the
  figure's Units, characters (mrAlignGUI.fig's), from the bottom left of the primary screen -- the
  file is shared with MATLAB, whose mrAlign opens the window from it (see below for the size of a
  character). The window opens where figloc.mrAlignGUI says (mrGetFigLoc), else at the .fig's
  Position, kept on the screen.
- The window's close button: MATLAB's closereq -- the window closes (axes_DeleteFcn's `clear
  global ALIGN`); no mrSetFigLoc, no saveMrDefaults: nothing is written.
- Compute while an alignment computes: computeAlignment's '(computeAlignment) An alignment is
  already being computed'; Stop Computing with none: '(mrAlignGUI) No Alignment Computation is
  running'.
- The Advanced Alignment Menu's Rigid-body Alignment, Robust Alignment and Display Alignment
  Steps checkboxes work while an alignment computes and act on it from its next iteration:
  computeAlignment reads them in every iteration (estMotion3's rotFlag and robustFlag, the
  displayed step), and the run's `xformIsRigidBody` is the Rigid-body checkbox at its end, also
  when it was switched half-way -- as MATLAB's. Reverse Contrast and Ignore Zero Voxels are read
  once, when a run starts (docs/differences_mralign_compute.md).

#### Different on purpose

| MATLAB | mrPyTools |
|---|---|
| computeAlignment runs in MATLAB's only thread; its drawnow (mrWaitBar, refreshAlignDisplay) runs the menus' callbacks in the middle of it, all of them | the run is stepped in a worker thread (align/runner.py AlignmentRunner: align/compute.py's AlignmentRun); its events reach the window's thread through a queued Qt signal. The window stays usable (view controls, Stop Computing, the Advanced Alignment Menu, Set Crop Region, Set Base Coordinate Frame, Write Tif, Preferences, Talairach, Quit), but what would change the alignment or work on a half-computed one waits for the run's end: the six fields and their arrows, the loads and imports (also the program's `load_destination` / `load_source`, as a script calls them), the saves and exports of the alignment, Manual Alignment's items, Initialize from qform, Undo, Check Alignment (align/runner.py RUN_DISABLED; refused with a status-bar message when run anyway), the Advanced Alignment Menu's identity / qform / sform / undo buttons, and an open Check Alignment window's three recompute buttons. In MATLAB a manual change made meanwhile is overwritten by the run's result, a save or export writes the step the display shows, a load leaves the old pair's alignment written over the new pair's at the end, and Check Alignment -- the menu items or the open window's buttons -- computes (and keeps) corrected volumes of a step |
| A dialog opened by a callback that interrupts computeAlignment's drawnow (Preferences, a file dialog) holds the whole computation until it closes: MATLAB has one thread, and the run resumes only when the interrupting callback returns | the run goes on computing in its worker, but its questions, its end and an error wait while a modal dialog runs its event loop (also the 'Stop it and close mrAlign?' question) or a command of the window waits half-way, and are handled when that is over (tried again every 250 ms, as the main window's analysis ends: gui/jobs.py) -- as in MATLAB, no question of the run opens on top of that dialog, and the window does not change under it |
| Stop Computing while the source's intensity is corrected (before the iterations; MATLAB sets its computing flag only then) says 'No Alignment Computation is running' -- if its callback runs at all -- and the run goes on; MATLAB clears the stop flag when the iterations start | the stop takes effect when the iterations start: MATLAB's '(mrAlignGUI) Cancelling alignment computation...' at once, then -- the worker sets the stop flag at the iterations' first event, before it computes one: no iteration -- the 'Keep Computed Xform ?' question as after any Stop |
| mrWaitBar 'Computing alignment...' has no Cancel button | the wait bar's Cancel (and its close button) is Stop Computing |
| mrMsgBox's 'Please wait: interpolating slices, correcting intensity & contrast...' and the other messages of the run (a message box with the verbose preference, else the command window) | the status bar, until the next one or the run's end (and the log); mrWarnDlg's warnings go to the status bar and the log, as in the main window |
| questdlg's titles ('Continue Iterating?', 'WARNING', 'Keep Computed Xform ?', 'Rigid body after non-rigid body') | the message box's window title (macOS draws no title on a message box: the question alone shows there, as the port's other questions) |
| refreshAlignDisplay calls `figure(handles.figure1)`: every redraw -- each displayed step of a run -- brings the mrAlign window to the front | not raised: the Advanced Alignment Menu, the Talairach tool and Check Alignment's windows stay in front while the image follows |
| Closing the figure while computeAlignment runs deletes it under the run (which then fails at its next refreshAlignDisplay, ALIGN cleared) | the run is stopped first -- after asking 'An alignment is being computed. Stop it and close mrAlign?' when the user clicked the close button; File > Quit asks '... Stop it and quit?' -- and its worker waited for (60 s at most: a fine step of a 0.7 mm source takes 8-14 s; the window paints meanwhile, 'Stopping the alignment computation...' in the status bar, and takes no input). The state goes back to what it was before the run -- unless the run had already ended its iterations with the alignment kept (its last phase, the volume corrected again for Check Alignment; or its end not yet handled): that alignment stays, complete (the fields at 0, guiXform recomputed; without the corrected volumes when the last phase was cut short: Show Mosaic recomputes them), as align/compute.py AlignmentRun.close keeps it. A worker that outlives the 60 s finishes its step alone; what that leaves is not shown |
| A new destination loaded while the Talairach tool is open: the tool goes on with the first volume's points (its OK then writes them into the new destination's base: docs/differences_mralign_display.md) | File > Load Destination and Reload Source as Destination cancel an open Talairach tool once they have replaced the destination ('(mrAlignGUI) A new destination was loaded: the Talairach tool is cancelled'; nothing stored or saved, as its Cancel). A cancelled file dialog, or the same destination loaded again, leaves it open |
| Set Crop Region: `ALIGN.crop = selectCropRegion(ALIGN.inplanes)` -- the source is passed when the callback starts, and selectCropRegion's waitforbuttonpress lets mrAlign's other callbacks run: a source loaded meanwhile gets the old source's region | the selector is asynchronous (align/manual.py crop_inplanes); the region is set only if the source is still the one it was selected on, else '(mrAlignGUI) The source changed while the crop region was being selected: crop not set' and the crop stays as it was |
| The other figures mrAlign opened stay open after its figure is gone (their callbacks then fail on the cleared ALIGN) | the Talairach tool (as its Cancel: nothing saved), Check Alignment's window and dialog, the Advanced Alignment Menu and the graph windows (the crop region's, the joint histograms) close with the window; one that fails to close keeps neither the others open nor the window's interface installed |
| (no counterpart: mrAlign's figure is one of MATLAB's windows) | the application's Quit -- the Dock's, logging out, Cmd-Q while a graph window of mrAlign's is in front -- is File > Quit (the window's position saved), as the main window does. Quit, the application's Quit and the close button are refused (a status-bar message) while a dialog waits for its answer -- a command's, the run's question, the 'Stop it?' question, any modal dialog, also another window's --, and a second close while the window closes is ignored |
| Advanced Alignment Menu a second time opens a second dialog (mrParamsDialog's one global then serves two) | the open dialog is brought to the front |
| A field typed into and not left: clicking a menu item or a button elsewhere takes the focus, so the field's callback runs first | the same order: Qt's menus (and buttons, on macOS) do not take the focus, so the window commits such a field before it runs the command or the control's callback |
| The fields are 7 characters wide (num2str's 5 significant digits with a sign and a point, '-0.12346', are cut) | at least 7 characters, and wide enough for '-000.000' |
| No status bar | a status bar (warnings, the run's messages; 'read-only' with --read-only) |
| figloc.mrAlignGUI in characters of MATLAB's default uicontrol font | the same numbers, converted with MATLAB's character in pixels -- **an assumption until measured on the user's Mac**: 5 x 13 pixels (align/runner.py `MATLAB_CHAR_SIZE`: MATLAB's macOS default uicontrol font taken as Helvetica 10 -- its 'x' 5 pixels wide, 13 pixels between baselines --, a MATLAB pixel on macOS being 1/72 inch, a Qt logical pixel; Qt's own application font would give about 6.6 x 16). Measure in MATLAB: `set(0,'Units','pixels'); p = get(0,'ScreenSize'); set(0,'Units','characters'); c = get(0,'ScreenSize'); set(0,'Units','pixels'); p(3:4) ./ c(3:4)` (pixels per character, width and height) and put the two numbers into `MATLAB_CHAR_SIZE`; validation/mraligndisplay_check.m's checkAlignmentGUI cases record a figure's Position in both units too. The window's controls are laid out in the application font's characters (so that their text fits), so the window cannot be narrower than about 120 of those -- wider than the .fig's 99.8 MATLAB characters --: a window left at that least width (or height) saves the width (height) it was placed with, its top left corner kept, so MATLAB's mrAlign keeps the .fig's size; a window the user made larger saves its own size (align/runner.py `saved_figloc`). A Position that is no valid figure position (or one in pixels: more than four screens large) gives the .fig's |
| `mrAlign` takes no argument | `python -m mrpytools.align [--read-only] [destination] [source]`: the files given are loaded as File > Load Destination (volume) / Load Source (inplane) load a file chosen in their dialog (a 4-D file still asks for its frame); a file that does not exist stops the program before any window opens. --read-only: every command that writes an alignment, header, image, base .mat or session refuses (Quit still writes figloc into ~/.mrDefaults.mat) |

#### Not ported

- mrAlignGUI.m's mutualInformationMenuItem_Callback has no menu item in mrAlignGUI.fig (MATLAB
  cannot reach it either).

## pRF analysis (v2) (2026-12-01 / 12-02): the port of the gru plugin pRFv2

Analysis > pRF Analysis (v2), from gru/plugins/pRFv2 (not mrTools' own Plugin/pRF: the user's decision). Two parts: the fitting core (analysis/prf/fit.py, models.py, hrf.py, optim.py) and the application side (analysis/prf/stimulus.py, driver.py, merge.py, gui.py, plot/prfplot.py, plugins/pRFv2.py). MATLAB check scripts: validation/prffit_check.m and prf_check.m (README), on the user's 7T retinotopy session, read only.

### pRF (v2): the fitting core -- differences from MATLAB

(Part F of the pRFv2 port, 2026-12-01: `src/mrpytools/analysis/prf/fit.py`, `models.py`,
`hrf.py`, `optim.py`. To be merged into docs/differences.md by the main session.)

What is ported: gru/plugins/pRFv2's `pRFFit.m` except its stimulus part (getStim,
checkStimForAverages, pRFGetStimImageFromStimfile: analysis/prf/stimulus.py) -- parseArgs (both
calling conventions), setFitParams with the constraint dialog, the prefit, getModelResidual, the
three algorithms, the outputs, dispModelFit, the interrogator form -- the seven model files
(`models/pRF_*.m`), the HRFs (getCanonicalHRF, getGammaHRF, thisGamma, rmHrfTwogammas),
scaleAndOffset, applyConcatFiltering, `fminsearch/fminsearchbnd.m` (transcribed on top of
mlab.fminsearch) and the lsqnonlin that 'levenberg-marquardt' runs. Not ported:
`fminsearch/fminsearchcon.m` (nothing in pRFv2 calls it). Not in MATLAB: the port's own rfType
'gaussian-elliptical' (model pRF_elliptical, 2026-12-03: the next subsection), the port's own
HRF option 'GLMsingle library' (fitParams.hrfType, 2026-12-03: the subsection after it) and the
port's own rfType 'divNorm-neural' (model pRF_divNormNeural, 2026-12-04: the subsection after
the HRF option's).

API: `pRFFit(v, scanNum, x, y, z, **kw)` with MATLAB's varargin names as keywords (`prf_fit` is
the same function), returning MATLAB's fit struct as a MatStruct or None; `pRFFit(v, overlayNum,
scan, x, y, s, roi, fitTypeParams=..., shift_down=...)` is the interrogator form, and
`prf_fit_interrogator(v, overlayNum, scan, x, y, s, roi, shift_down=False)` the function to
register as the 'pRFFit' interrogator (it returns None: the figure is shown by dispModelFit).
Python-only keywords: `matlab=True` (MATLAB's behaviour where the port fixes something, below),
`disp=` / `warn=` (message sinks; default `mlr.disp` / `mlr.warn` with a view, the logging module
without one), `progress=` (`progress(fraction, text)` while the prefit is computed: MATLAB's
disppercent), `optim_info=` (a dict filled with the optimizer's other outputs, which pRFFit
drops: fval or resnorm, exitflag, output), `concatInfoIsOwn=` (below), `model=` (the model file
to fit, one of `models.model_candidates(rfType)` -- for 'gaussian-DoG-CSS' 'pRF_DoG_CSS' or
'pRF_divNorm' --; the driver and pRFPlot pass an analysis' own: "An analysis keeps its model"
below), `literal_power=` (pRF_DoG_CSS's power as its file writes it, NaN where MATLAB's is
complex; None: `models.DOG_CSS_LITERAL_POWER`), `double=` (the fit's model with double stimulus
products; None: `fit.fit_in_double`). `stim` may also be a
`models.StimOperator` (below). A MATLAB-style argument of the port's own: `hrfIndex=` (a
GLMsingle library HRF, 1-based: the HRF option's subsection below). For the driver:
`fit.prepare_fit_constraints` (also with
`model=`), `fit.fit_in_double`, `fit.check_hrf_type`, `fit.SCAN_LENGTH_WARNING`,
`models.prepare_stim`,
`models.clear_caches`, `models.analysis_model`, `models.dog_css_power`; switches
`fit.MATLAB_LM_SINGLE`, `fit.MATLAB_INTERROGATOR_PREFIT`, `models.DOG_CSS_MODEL`,
`models.DOG_CSS_LITERAL_POWER`.

#### Worker calls

Given `stim`, `concatInfo`, `prefit`, `tSeries`, `framePeriod`, `junkFrames` and `paramsInfo` --
pRF.m's per-voxel call -- pRFFit touches neither `mlr` nor a view (`v` may be None), and imports
nothing of `mrpytools.core` (tests/test_prf_fit.py runs such a call in a spawned process). All
inputs and outputs are picklable. The module switches that change the numbers
(`fit.MATLAB_LM_SINGLE`, `models.DOG_CSS_MODEL`, `models.DOG_CSS_LITERAL_POWER`) are read only
where the call is not given the choice -- `double=`, `model=` (or paramsInfo), `literal_power=`
--, and the driver gives all three to its worker processes: a switch set in the GUI process does
not reach a spawned process (until 2026-12-02 `MATLAB_LM_SINGLE` did not reach them: with it on,
a run in worker processes fitted 'levenberg-marquardt' in double, one in the computing thread in
single).

* A call without a view never asks and never draws: where setFitParams would show the
  'Set parameter constraints' dialog (defaultConstraints off, 'levenberg-marquardt' or
  'nelder-mead-bnd', no initParams given) it raises RuntimeError, and dispFit draws nothing.
  The driver asks first, on the GUI thread, with
  `fit.prepare_fit_constraints(v, scanNum, fitTypeParams, stim, concatInfo=None)`: setFitParams
  up to and including the model's setParams, the dialog and MATLAB's printed '(pRFFit)
  Parameter x [min:... max:...] (1:...)' lines (or the constraints-ignored message) -- what
  MATLAB's first pRFFit call does inside pRF.m --; it returns the paramsInfo (minParams,
  maxParams, initParams, paramNames, paramDescriptions) to pass to every later call, which
  then neither asks nor prints them again (MATLAB's setFitParams skips the block when
  initParams is given). Cancel keeps the default constraints, as MATLAB ('(pRFFit) Using
  default constraints'); None only without a stimulus (MATLAB's pRFFit returns [] before
  setFitParams then).
* `concatInfoIsOwn=True` (a Python-only keyword): the concatInfo given is the one pRFFit would
  have made itself -- the driver builds it in its prepare stage, MATLAB's first call (which
  passes none) makes it --, so its isConcat is kept (false for a plain scan); without it a
  concatInfo passed in is marked isConcat true, as MATLAB marks the one pRF.m passes to the
  voxels' calls (kept below).
* MATLAB's global `gpRFFitStimImage` (getStim's stimulus cache) is analysis/prf/stimulus.py's.
* MATLAB's global `gpRFFitTypeParams` -- the interrogator's parameters, and the last prefit -- is
  kept for the interrogator form only, in a registered memo cache ("pRFFit interrogator",
  cleared by close_session; MATLAB keeps it until `clear global`).
* The stimulus as matrices: `models.prepare_stim(stim, double=False)` returns a
  `StimOperator` -- the stim cell with each `im` Fortran-ordered (single kept single) and its
  frames as pixels x frames matrices (views of the images; with `double=True` double copies,
  made there, once) -- which pRFFit takes as its `stim`. `StimOperator.arrays()` gives the
  operator as named arrays ('x1', 'y1', 't1', 'im1', ..., 'mat1', ... for a double operator
  on single frames, and 'keep1', 'pmat1', ... the pruned frames of the lean objective, below)
  and `StimOperator.from_arrays(d)` rebuilds it, also from np.memmap
  arrays without a copy: the driver writes them once per job to .npy files and the workers
  memory-map them. For 'levenberg-marquardt' the driver prepares a double operator
  (`prepare_stim(stim, double=fit.fit_in_double(fitTypeParams, matlab))`); given a plain stim
  cell, pRFFit converts the frames to double for each call (the right numbers, only slower).
  There is no process-wide cache of double copies any more (until 2026-12-02 a registered memo
  cache kept them per process: up to ~1.7 GB in the GUI process, ~210 MB in each worker);
  `models.clear_caches()`, which the driver calls when a job ends, empties any cache the core
  registers (none now).
* The scan-length warning (pRFFit's mrWarnDlg "Data length of ... does not match stimfile
  length ...") is given by every call with the mismatch -- the first call and each voxel's
  (MATLAB's parfor workers print it once per voxel) -- with the same text for every voxel of a
  scan (`fit.SCAN_LENGTH_WARNING` is its start): a driver relays each warning text once per
  scan.
* The prefit-only result keeps MATLAB's `fit.modelResponse` = the whole prefit matrix (7623 x
  frames: 76 MB for the concatenation) -- a driver should not send it back from a worker.

#### Numerics

* `stim.im` is single in MATLAB (pRFGetStimImageFromStimfile saves it so) and MATLAB's `double
  .* single` is single: `sum(sum(rfModel.*stim.im(:,:,k)))` rounds the RF to single and sums in
  single. The port does the same -- the RF rounded to float32, the products and sums float32 in
  a BLAS matrix product -- so a model time course agrees with MATLAB's to single-precision
  rounding (the order of the sums differs), not bit for bit; everything after the stimulus
  products is double in MATLAB's order of operations. A double stimulus (synthetic tests) is
  computed in double. The prefit's 7623 model responses are computed as matrix products in
  batches of 256 (`PREFIT_BATCH`; MATLAB's parfor over getModelResidual).
* `median` is MATLAB's (an even count: `a + (b-a)/2`); colons (`0:sampleRate:25`, the prefit
  grid, eventRelatedDetrend's `0:1/(n-1):1`) are MATLAB's bit for bit (`mlab.mcolon`); `pinv`
  keeps MATLAB's rank rule `max(size)*eps(norm)`; `corr` is the Statistics Toolbox's Pearson
  (centred by `sum/n`, NaN for a constant series); applyConcatFiltering is transcribed
  (signalproc's eventRelatedDetrend computes the same regression another way).
* **Models that run off say no RuntimeWarning** (2026-12-08; found by tutorial 7): gaussian-css
  fitted with nelder-mead (unbounded) on a voxel without a response can drive its exponent to
  hundreds -- of the 56 voxels without a response in tutorial 7's ROI, 7 ended between 166 and
  536 --;
  the model's values then square beyond float64 (corr's `x'*x`) or reach Inf, and the filter's
  FFT, its product with the filter and the mean taken out give Inf / NaN. numpy said up to eight
  kinds of RuntimeWarning for it (overflow in matmul, fft, ifft; invalid values in fft, ifft,
  multiply, the mean's sum and subtract), once per process -- in every worker process of a run.
  The results are handled where they arrive (scaleAndOffset leaves a model holding Inf / NaN and
  returns the series as the residual; corr's NaN is the nelder-mead objective; MATLAB's arithmetic
  gives the same numbers without a word), so `models.corr` and `models.apply_concat_filtering`
  now compute with these floating-point exceptions quiet, as gaussian_rf, the css power,
  convolveModelResponseWithHRF and the lean objective already did. No number changes (an
  errstate changes none: 13 runaway and ordinary fits of null voxels and the 56 of tutorial 7's,
  bit for bit; tests/test_prf_retinotopy_subject.py, tests/test_prf_models.py).
* getCanonicalHRF is computed again for every run of every evaluation in MATLAB; the port keeps
  the last one per call (the same arguments give the same HRF).
* Subnormal singles: on Raw scan 1, 8 of the 7623 prefit grid points (narrow RFs far from every
  stimulated pixel) have stimulus products that are all subnormal singles (nonzero, below
  2^-126). A BLAS that flushes subnormals to zero (Apple's Accelerate may, MATLAB's may) makes
  such a row 0 -- NaN after the normalisation, never the prefit's choice --, one that does not
  (OpenBLAS in the sandbox) a finite row. The reference test counts these rows and allows
  exactly them to differ.
* **The lean objective of the nonlinear fits** (2026-12-03; `analysis/prf/lean.py`,
  `fit.LEAN_OBJECTIVE`, pRFFit's `lean=`): the optimizers (nelder-mead, nelder-mead-bnd,
  levenberg-marquardt) evaluate the model's own formula -- models.Model's pieces, which
  getModelResponse runs too -- with separable Gaussian RFs (pRF_elliptical, whose RF is not
  separable: its own elliptical_rf at the kept pixels -- the next subsection), the stimulus
  pixels that are zero in
  every frame dropped (`StimOperator.pruned`: made at the lean objective's first use and kept on
  the operator; arrays() adds 'keep{i}' and 'pmat{i}' for the workers, made for the files
  without being kept, `arrays(pruned=False)` leaves them out), the HRF convolution, junk frames
  and filtering as matrices built by pushing impulses through the existing functions, and
  scaleAndOffset / corr in closed form where they provably agree with pinv / corr to rounding --
  elsewhere getModelResidual itself (a slope clipped at 0 or of uncertain sign, within a factor
  1024 of pinv's rank cut, NaN / Inf, subnormal products that change the model; a resampled
  model, a hipass filter of another length or a fitParams value of a type the per-fit cache's
  fingerprint cannot take exactly: the whole fit; 30 evaluations in a row left to it: the rest
  of the fit). Its floating-point exceptions are quiet (as gaussian_rf's and
  convolveModelResponseWithHRF's), so it adds no RuntimeWarning. **Not changed**: every number
  pRFFit reports for given parameters (r2, r, modelResponse, rfModel, canonicalModel), the
  prefit, getModelResponse, pRFPlot and the interrogator (which draws every evaluation, so
  keeps getModelResidual) -- getModelResidual's, bit for bit the code before (23,516 arrays
  compared, every model, precision, matlab, single scan and concatenation with junk frames;
  after the review fixes again 28,004 values -- getModelResidual, the prefit, getModelResponse
  and whole fits with `lean=False` --, also with a blank run).
  **May differ: the optimizer's path, and so a fit's ends** -- its params and with them r2,
  polarAngle, eccentricity, std --, within the optimizer's tolerance. In double
  ('levenberg-marquardt') the lean objective equals getModelResidual's to rounding (-corr
  within 2e-14; the residual vector within ~5 eps of the series' norm, which is up to 1.4e-12
  of the residual's own norm for a near-perfect fit); in single (nelder-mead's, MATLAB's
  precision) the products over the kept pixels are the same dot products in another blocking
  (~1e-7 of their scale; equal where no pixel is dropped). An end moves where a comparison of
  objective values is decided by that rounding: in single precision with an aperture almost
  every nelder-mead end moves (for pRF_gaussian by ~1e-4 of the parameters), within the
  optimizer's tolerance (test_prf_fit_reference.py's criterion; the MATLAB reference tests
  pass); along a flat direction of a model the series hardly determines (gaussian-divs'
  gain, divNorm's constants, pRF_DoG_CSS's surround and amplitudes under levenberg-marquardt)
  the parameters can move by factors at nearly the same r2 (within ~1e-3 on synthetic voxels);
  for voxels that the unbounded nelder-mead drives far off the screen, whether the end's scaled
  model is constant -- r2 0 by default, NaN or a rounding value with `matlab=True` ("The r2 of a
  scaled model that is constant") -- may change. Synthetic voxels (143 x 192 pixels, 108 frames,
  single-threaded, tests/test_prf_lean.py and the benchmark of 2026-12-03): with a disc
  aperture (58 % of the pixels kept) nelder-mead(-bnd) 2.4-3.5 x faster per voxel,
  levenberg-marquardt 2.0-2.4 x, 1 of 84 nelder-mead ends identical; with full-field bars
  (nothing dropped) 1.5-2.2 x and 1.2-1.4 x, 78 of 84 identical; levenberg-marquardt's
  finite-difference Jacobian magnifies any rounding difference, so its ends differ within its
  tolerances. A fit where every evaluation falls back (betaEachScan with a blank run) costs ~2 %
  more than getModelResidual alone (15-20 % before the 30-in-a-row rule). Memory: the pruned
  copy of the frames (the kept part of the stimulus; none when nothing is dropped), only where
  the lean objective runs -- in the computing thread (one worker) on the scan's operator, in a
  worker process memory-mapped from the job's files; the GUI process of a run in worker
  processes makes it only while it writes those files, and a prefit-only run or LEAN_OBJECTIVE
  off in the computing thread never.

#### Fixes by default (`matlab=True` gives MATLAB's)

| what | MATLAB | port |
|---|---|---|
| **'gaussian-DoG-CSS' fits pRF_DoG_CSS.m** (the user's decision of 2026-12-02) | prfModel's `otherwise` runs `@pRF_divNorm` -- its comment says `% 'gaussian-DoG-CSS'`, but "Only need to change this line to specify a new model" was changed to divNorm when divNorm was added --, so pRF_DoG_CSS.m is never run: every analysis MATLAB made with this rfType holds divNorm fits (eight parameters named as divNorm's) | the model its name says, models/pRF_DoG_CSS.m (seven parameters: x, y, rfWidth, surroundWidth, centerAmplitude, surroundAmplitude, exponent), with that file's two bugs fixed (rows below: the frame count on a concatenation; the power of a negative drive sign-preserving, not complex); its constraints, initParams, constraint dialog (its file sets paramMin / paramMax), prefit (initParams(4:end) = [4 1 0 1]: no surround, exponent 1 -- the gaussian's prefit, bit for bit, whichever power), overlays (polarAngle and eccentricity of its centre, rfHalfWidth its rfWidth), canonical and pRFPlot follow. A run that fits it says once "(pRF) 'gaussian-DoG-CSS' fits pRF_DoG_CSS.m; MATLAB's pRFv2 fits the divNorm model for this rfType (its prfModel's catch-all), so analyses made by MATLAB with it are divNorm fits (models.DOG_CSS_MODEL = 'pRF_divNorm' reproduces MATLAB)" (`models.DOG_CSS_WARNING`; prepare, before the constraint dialog; the pRFFit interrogator once per parameters asked) -- and when the run saves its analysis, ". MATLAB's pRFPlot and its Continue cannot use the analysis this run saves (its pRFPlot computes divNorm from these seven parameters and stops; its Continue fits divNorm and stops at the merge)" (`models.DOG_CSS_SAVE_NOTE`; "What MATLAB does with the port's 'gaussian-DoG-CSS' analyses", below). `models.DOG_CSS_MODEL = "pRF_divNorm"` or `matlab=True` (pRFFit's, pRF's) fit MATLAB's divNorm. An analysis that already holds fits keeps its model ("An analysis keeps its model", below) |
| **'levenberg-marquardt' with a single stimulus** | lsqnonlin's forward finite-difference Jacobian (step `sqrt(eps)*|x|`) of a model computed in single precision is rounding noise: measured with the port computing in single as MATLAB (`matlab=True`) on his concatenation, the Jacobian's columns are off by 245-570 %, and the fits stop early (step tolerance) at worse points -- e.g. voxel [68 19 16] rfHalfWidth 0.74 against the optimum's 1.06, r2 0.801 against 0.810 (MATLAB's own fits: the check script) | the fit's model (every evaluation of the nonlinear fit, the final r2, getModelResponse) is computed with the stimulus products in double for 'levenberg-marquardt'; the fits then reach the optimum: on his concatenation the three algorithms agree (parameters within ~2e-3 on the voxels with signal, r2 within 1e-5); on Raw scan 1 'nelder-mead', unconstrained, leaves the screen (x = 87-148 deg on three of four voxels tried, r2 NaN on one), while 'levenberg-marquardt' and 'nelder-mead-bnd' end at the same bound (x = 14.3 or y = 8.1: the stimulus extent rounded) and agree with each other. The prefit stays single (it only picks the start). The other algorithms stay single as MATLAB: their tolerances (1e-4) are far above single rounding. pRFGUI's help says "Levenberg-marquardt seems to get stuck in local minimum": this is probably why. MATLAB's single precision alone (without matlab=True's crashes): `fit.MATLAB_LM_SINGLE = True`. **Open to his decision** (below) |
| gaussian-hdr (pRF_gaussianhdr.m) and pRF_DoG_CSS.m on a concatenation | the model of run i is given `runTransition(i,2)` frames -- the run's END in the concatenation -- so from run 2 on its length is not the run's, and getModelResidual's resample indexes stimT past its end: MATLAB stops ("Index exceeds the number of array elements"). pRF_DoG_CSS.m has the same line (`nFrames = fitParams.concatInfo.runTransition(i,2)`) | the run's own frame count (the same for a single scan: one run's runTransition is [1 nFrames]) |
| **The junk frames the models drop** (2026-12-08; found by tutorial 6, the bug policy: a data error) | the stimulus images cover every volume of a run's stimfile, the junk ones too, while the data of a run lack its junk frames (a concatenation's runs: `concatInfo.junkFrames(i)` / `totalJunkedFrames(i)`; a scan's own junkFrames, which pRFFit adds to totalJunkedFrames once). The model files disagree on what they drop from run i's response: pRF_gaussian.m none (its line is commented out: "Maybe uncomment this later"), pRF_css.m / pRF_diffGaussian.m / pRF_divGaussian.m `junkFrames(i)` when isConcat, pRF_gaussianhdr.m / pRF_DoG_CSS.m / pRF_divNorm.m (and pRFModelTemplate.m) `totalJunkedFrames(i)`. pRF_gaussian's model of a run with junk frames -- 168 frames for a run of 160 on tutorial 6's session (8 junk frames, mglRetinotopy's half cycle) -- is resampled from t = 0, before the stimulus' first time (NaN there), and shifted by the junk frames; on a concatenation the filter spreads the NaN over the run, so the model is NaN in every frame and every voxel's fit fails (r2 NaN): MATLAB's default model cannot fit a concatenation of runs with junk frames. The junkFrames rule drops none on a concatenation of averages (averageTSeries dropped the junk frames: junkFrames 0, totalJunkedFrames 8), whose models are then shifted and resampled. pRFFit's scan-length warning ('(pRFFit) Data length of 160 for scan 1 (concatNum:1) does not match stimfile length 168') comes for every run with junk frames | every model -- MATLAB's files and the port's own 'gaussian-elliptical' and 'divNorm-neural' -- drops the run's `totalJunkedFrames(i)` (`models.Model.junk`, `models.total_junked_frames`; 0 where concatInfo has none). Checked to be the stimfile's volumes before the run's first frame of data in every case (tests/test_prf_retinotopy_subject.py): a scan with junk frames (pRFFit's own concatInfo: its totalJunkedFrames, 0 for a raw scan, plus its junkFrames), a concatenation of raw runs with junk frames (junkFrames plus the frames junked before, per run), a concatenation of averages (averageTSeries' count, the averaged scans' junkFrames), runs without junk frames (0) -- mrTools' convention, which getStimvol uses too (it takes the same count off each run's events). Every model's response then has the run's frames (pRF_gaussianhdr's and pRF_DoG_CSS's allocation, the run's frames, padded to the stimulus'): on tutorial 6's noise-free concatenation of four runs the driver's Gaussian fit returns the truth (2e-3 deg, r2 1 - 1e-7, levenberg-marquardt and nelder-mead-bnd), and every model that contains the Gaussian has the noise-free data as its model at its nested point (within 2e-5 of the range: the data are float32) and returns the truth from its nested start -- which MATLAB's rules made unavailable on runs with junk frames (models.nests_gaussian_in: the model must drop pRF_gaussian's frames). The lean objective, the prefit, the nested start, the GLMsingle library's path and crossval.py's held-out predictions use the same pieces (`matlab` passed to `Model.after` / `drop_junk`). The scan-length warning compares the run's frames with the stimulus' less the junk frames the model drops -- it says when the model will be resampled, stimulus and run not pairing -- with "less its N junk frames" after MATLAB's text where there are some. `matlab=True` keeps each file's own rule (`Model.file_junk`: pRF_elliptical pRF_gaussian's, none; pRF_divNormNeural pRF_divNorm's) and MATLAB's warning. MATLAB's analyses: pRF_gaussian's on runs with junk frames were NaN; the junkFrames models' on a concatenation of averages were shifted (refit them). The user's 7T session has no junk frames: its MATLAB comparisons are unaffected |
| betaEachScan with applyFiltering off and a model that is resampled (its length not the run's) | resample gives the run's model as a column (squeeze of the timeseries' Data; the check script records the orientation, misc.resampleRowData), scaleAndOffset gets `thisModelResponse'` -- a row -- and `pinv(designMatrix)*tSeries` stops (incorrect dimensions) | every run's model and series are columns: it fits |
| **A prefit-only fit's r2 and r** (2026-12-08; found by tutorial 7, the bug policy: a data error) | pRFFit.m reports the prefit's inner product: `tSeriesNorm = (tSeries-mean(tSeries))/sqrt(sum(tSeries.^2))` (line 192), `r = fitParams.prefit.modelResponse*tSeriesNorm`, `fit.r2 = maxr^2`, `fit.r = maxr` (lines 194-208; pRF.m's `r(i,:) = fit.r` puts maxr into every run's column of d.r). The prefit's rows are unit vectors -- each run's model is centred (applyConcatFiltering, line 1076, or line 410 without filtering) before the row is divided by its norm (lines 163/173) --, but the series is divided by the norm of the series before its mean is taken out. A single scan's series has been made mean 0 (percentTSeries with subtractMean, line 70), so maxr is the correlation -- smaller by under 1 % for a scan with junk frames: percentTSeries takes out the mean over the file's frames, before the junk frames are dropped (lines 84-92) --; a concatenation filtered with 'Detrend and highpass' carries concatInfo.hipassfilter (concatTSeries.m lines 416-418), so pRFFit skips percentTSeries (line 69, "not necessary for concats"), and its series is concatTSeries' percent signal: divided by its mean, the mean not subtracted (values around 1: concatTSeries.m lines 69 and 340-355); maxr is then the correlation times sqrt(sum((t-mean(t)).^2)/sum(t.^2)) -- about the series' SD in units of its mean --, and r2 some ten thousand times smaller than the fit's: on tutorial 7's concatenation (1 % noise) 3.2e-5 to 5.5e-5 against the full fits' 0.34-0.52 on the responding voxels (the factor 1/11,000), on his 7T concatenation 0.0012 against 0.81 for voxel [68 19 16] (1/660). (A concatenation made with 'Detrend only' or 'None' carries no hipassfilter: pRFFit's percentTSeries makes its series mean 0, and maxr is the correlation.) The grid point it picks is unaffected (the factor is the same for every grid point), but the r2 overlay of a prefit-only analysis -- and any threshold on it -- means nothing on a concatenation | what the nonlinear fit reports, at the prefit's point: getModelResidual at the prefit's parameters (the best grid point's x, y and rfHalfWidth with the model's initParams(4:end); with the GLMsingle library the joint prefit's HRF) in the fit's precision, r2 by the algorithm's formula -- levenberg-marquardt `1-sum((residual-mean(residual)).^2)/sum((tSeries-mean(tSeries)).^2)`, nelder-mead(-bnd) `corr(modelResponse,tSeries)^2`: the full fit's own code (fit.py `_fit_r2`, `_prefit_only_r2`) -- and r its per-run correlations (1 x runs, as a fit's). On tutorial 7's responding voxels 0.335-0.519 (the full fits 0.339-0.525), on [68 19 16] 0.797 (0.810). The point, bestFitVoxel, the parameters, polarAngle, eccentricity and rfHalfWidth are MATLAB's; a single scan's r2 is MATLAB's to rounding (but for the < 1 % above). A voxel whose best grid point correlates negatively gets what a fit ending there reports -- 0 (scaleAndOffset clips the amplitude at 0: a constant model, the next row) --, where MATLAB squares the negative correlation. The evaluation draws nothing (MATLAB's prefit-only interrogator click draws no fit). Cost: one model evaluation per voxel -- on his 7T concatenation (7623 grid points, 1,244 frames) 2.7 ms per voxel became 9.2 ms (nelder-mead) or 12.4 ms (levenberg-marquardt, in double); a full fit takes 100-400 ms. `matlab=True` (pRFFit's, pRF's): MATLAB's maxr^2 and maxr. Analyses made before -- MATLAB's, the port's before 2026-12-08 -- keep their prefit-only r2 (run them again: a prefit-only run is quick); a continued prefit-only analysis made before would join its new voxels' r2 to the old voxels' MATLAB r2 |
| **The r2 of a scaled model that is constant** (2026-12-11; found by tutorial 7's tests on his Mac) | where scaleAndOffset makes the model a constant -- it clips the amplitude at 0 (`max(beta(1),0)`: the model correlates negatively with the series), or pinv drops the model's column (its rank rule: a model tiny against sqrt(T), an RF the stimulus does not reach -- a voxel without a response can end there, or start there: the prefit normalises each grid point's response, so the tail of an RF off the stimulus competes with the others) -- the fit's r2 is 0/0 up to rounding: NaN where the constant's mean comes out exact, a rounding value where it does not, which one depending on the arithmetic (the reference runs: MATLAB's correlations a few 1e-18 to 1e-17; the port NaN on his Mac's numpy 2.5 where the sandbox's numpy 2.2 gave ~1e-15). maskOverlay lets a NaN through a clip (`| isnan(overlayData)`), so such a voxel shows through a threshold on r2 with its polar angle on one computer and not on another: tutorial 7's voxel (5, 9, 8), without a response, had r2 3e-29 in the sandbox and NaN on his Mac, where it showed in step 5's thresholded map and step 8 counted 127 voxels fitted instead of 128 | r2 0 -- the model explains nothing --, whatever the algorithm, for the fit's r2 and a prefit-only fit's (fit.py `_constant_scaled`: the scaled model constant to 8 ulps; with betaEachScan every run's part): the same on every computer, and hidden by any threshold on r2. The optimizer's objective is unchanged (the fit's path, its parameters, polarAngle, eccentricity, rfHalfWidth and r are as before), and so is a model with a NaN or Inf (r2 NaN). `matlab=True`: the computation's own value |
| the interrogator's prefit | MATLAB's global keeps the last prefit and reuses it for any scan of any group while quickPrefit matches: wrong start points between scans of the same length, an error between scans of different lengths (Raw 168 frames, the concatenation 1244) | reused only for the same group, scan, rfType, model file (and pRF_DoG_CSS's power), flips, time shift, filtering, HRF parameters (canonicalFunction and canonicalParams too) and junk frames (`fit.MATLAB_INTERROGATOR_PREFIT = True` gives MATLAB's reuse for any scan and group -- but never another model's prefit: MATLAB has one model per rfType, while the port's 'gaussian-DoG-CSS' runs pRF_DoG_CSS and, for an analysis MATLAB made, divNorm; until 2026-12-02 the switch reused a divNorm prefit for a pRF_DoG_CSS click) |
| pRF.m's prefit in the interrogator's global | every pRFFit call with a prefit stores it in `gpRFFitTypeParams.prefit`, pRF.m's calls too: after a pRF run with the global empty, the next pRFFit interrogator click took that struct (holding only a prefit) for its parameters and failed (no diffOfGamma field) | not ported: only the interrogator stores its prefit |
| pRFFit's progress display in a fresh MATLAB session | the serial prefit loop calls `disppercent(i/n)`, and `disppercent(inf)` after it, but starts a disppercent (`disppercent(-inf,...)`) only when fitParams.verbose is 1 (pRFFit.m lines 147-180): in a MATLAB session in which nothing has started one yet the global gDisppercent has no field verbose, and pRFFit stops ('Unrecognized field name "verbose"'). Inside mrLoadRet an earlier call has always started one; prffit_check and prf_check, which call pRFFit directly, stopped there in his run of 2026-12-02 (they start one first now) | no global display state: the prefit's progress goes to the job runner's progress bar (or nowhere) |
| setFitParams' constraint dialog for divNorm (rfType 'divNorm'; 'gaussian-DoG-CSS' with `matlab=True` or `models.DOG_CSS_MODEL = "pRF_divNorm"`) | the model sets no paramMin / paramMax (its lines are commented out): MATLAB stops when defaultConstraints is off | the dialog shows no limits (minmax -Inf..Inf). pRF_DoG_CSS.m -- what 'gaussian-DoG-CSS' runs by default -- sets them (`[-inf -inf 0 0 -inf -inf -inf]` to `inf`): its dialog shows them, with its constraints (`[ext(1) ext(2) 0 0 0 -inf -5]` to `[ext(3) ext(4) inf inf inf 0 5]`) |
| no 'algorithm' field (an API call) | setFitParams reads it before setting its default: MATLAB stops (only in the setParams block: a call given initParams -- the voxels' calls -- does not stop; an empty 'algorithm' does not stop either: the constraints-ignored message names no algorithm, then the default is set) | the default 'nelder-mead-bnd' is used. `matlab=True` stops where MATLAB stops, and only there |
| a model longer than the stimulus times (resample) | resamples run i's model on `stim{1}.t`, the first run's times | run i's own `stim{i}.t`; an index error past their end as MATLAB |
| a run's time series and model of different lengths | `keyboard` (the debugger) | ValueError with MATLAB's message |
| an unknown rfType | prints a header, then fails inside the model with an empty RF | ValueError after the header |
| **pRF_DoG_CSS.m's power** (what 'gaussian-DoG-CSS' runs; the user's decision of 2026-12-02) | `power(pPlus*p.B1 + pMinus*p.B2, p.exp)`, after the HRF convolution: wherever that drive is negative -- a surround that outweighs the centre (Gaussians of unit height, so a surround 3 times as wide sums 9 times as much stimulus: on his Raw scan 1 a surround amplitude of -0.1 makes 70 of 168 frames negative, centre 1.5, surround 4 deg), the undershoot of a difference-of-gammas HRF (diffOfGamma: even without a surround) -- a non-integer exponent gives a complex number (the principal value), and the rest of pRFFit gets complex numbers (MATLAB never runs the file, so what follows is not known) | **the sign-preserving power** `sign(drive)*abs(drive)^exponent`, still after the HRF as in the file (`models.dog_css_power`: `|drive|^exponent` negated where the drive is negative, so a drive of exactly 0 keeps the file's `0^exponent`). Equal to the file's wherever MATLAB's is real with an odd integer exponent (1 included) and wherever the drive is not negative; different for a negative drive to an even integer exponent (MATLAB's `|drive|^exponent`, the port's minus that) and where MATLAB's is complex (the port's value is minus its magnitude). `models.DOG_CSS_LITERAL_POWER = True`, pRFFit's `literal_power=True` or `matlab=True` give the file's formula: NaN where MATLAB's is complex (the rest of pRFFit is real), the behaviour until 2026-12-02. With it a run's model is all NaN, once its mean is removed, as soon as one of its frames is: with diffOfGamma every model was NaN at every frame, so every fit failed (on a synthetic bar experiment: levenberg-marquardt never left its start, the prefit's point, nelder-mead stayed next to it, r2 0.96-0.97 for a series the model fits exactly; nelder-mead-bnd ended with r2 NaN); 'levenberg-marquardt' stopped early even without a surround (surroundAmplitude starts on its bound 0, and trial points beyond it were NaN models: exitflag 2 after 18 iterations at r2 0.9989, exponent 0.59 for a true 0.7); a negative surround was never fitted (with a true surroundAmplitude of -0.05 and exponent 0.7, levenberg-marquardt ended at surroundAmplitude 0, r2 0.992). (Until 2026-12-02 this row said that lsqnonlin rejects such a trial point: that holds for the nelder-mead objective, `-corr`, which is NaN; for 'levenberg-marquardt' scaleAndOffset returns a NaN model's time series itself as the residual -- finite, so snls' fault tolerance never sees it: the step is refused by the ratio test, and the Jacobian's finite differences among such points are 0.) With the sign-preserving power the same experiments fit: levenberg-marquardt recovers that true model (x, y, both widths and the exponent to 1e-6, the amplitudes' ratio -0.05 to 3e-7, r2 1 - 1e-13), also with diffOfGamma; nelder-mead fits diffOfGamma models (r2 1 - 4e-13). nelder-mead-bnd keeps surroundAmplitude at its start, which is its bound (the file's maxParams 0): fminsearchbnd's transformation there (x = ub - z^2, z = 0) is flat, so its simplex does not leave it (r2 0.992 for the true -0.05) -- as it would in MATLAB; pRFGUI's default algorithm, nelder-mead, is unbounded. The driver reads the switch when a run is prepared and passes it to its worker processes |

#### An analysis keeps its model (mrPyTools' own, with the 'gaussian-DoG-CSS' decision)

Since 'gaussian-DoG-CSS' fits another model in the port (pRF_DoG_CSS) than in MATLAB (divNorm),
an analysis' rfType no longer tells which model its voxels hold. Every scan's `d` tells it
already: `d.paramsInfo.paramNames` (and the rows of `d.params`) are the model's own --
divNorm's eight names for a MATLAB-made 'gaussian-DoG-CSS' analysis, DoG-CSS's seven for one the
port made (`models.analysis_model(rfType, d)`: the names, else the parameter count, else
nothing). No field is added to the analysis: MATLAB-made analyses have none, and MATLAB reads the
port's analyses back -- its pRFMergeParams handles `d` as a cell (no struct concatenation),
pRFPlot reads fields by name, so an extra field would most likely be harmless, but nothing needs
it. The rule: nothing computes an analysis' voxels with another model than theirs.

* **pRFPlot** (plot/prfplot.py) computes a stored voxel's model time course with the analysis'
  model (pRFFit's `model=`), and fits a voxel the analysis did not fit with it too; it says once
  per analysis "(pRFPlot) The voxels of analysis 'pRF' (rfType 'gaussian-DoG-CSS') were fitted
  with pRF_divNorm.m (MATLAB's pRFv2 fits the divNorm model for 'gaussian-DoG-CSS'): its model time
  courses and fits are computed with it" when that is not what the rfType runs now (which
  analyses it has named is a registered memo cache, emptied with the others when the session
  closes; until 2026-12-02 a module-level set that was never emptied). A shift-click
  fits with the parameters asked again (the dialog's rfType and today's dispatch). `matlab=True`
  does not change a stored analysis' model either. (The analysis does not record pRF_DoG_CSS's
  power: its model time courses follow today's `models.DOG_CSS_LITERAL_POWER` / `matlab=True`.)
  pRFFit itself does the same with parameters
  given: a call given paramsInfo fits the model its paramNames name (getModelResponse without
  paramsInfo: the count of its params -- an old analysis without d.paramsInfo); a `model=` that
  disagrees with them is refused (ValueError).
* **Continue existing analysis** (pRFGUI's dialog: `params.mergeAnalysis`): the new voxels are
  fitted with the model the analysis' voxels were fitted with -- the analysis saveAnalysis will
  merge into: its file `<group>/pRFAnal/<saveName>.mat` when the run saves and the file exists
  (saveAnalysis' Merge joins the file's analysis, not the view's), else the group's analysis of
  that name in the view, else its file --, and prepare says
  "(pRF) Continuing analysis 'pRF': its voxels were fitted with pRF_divNorm.m (MATLAB's pRFv2 fits
  the divNorm model for 'gaussian-DoG-CSS': its prfModel's catch-all), so the new voxels are
  fitted with it too -- one analysis holds the fits of one model (a new analysis with these
  settings would fit pRF_DoG_CSS.m)". Chosen over refusing: Continue means "with the same
  parameters" (pRFGUI's help), and it keeps his MATLAB analyses continuable in the port (MATLAB
  continuing its own analysis fits divNorm too); refusing would leave only a new analysis.
  prepare refuses before anything is computed -- every case where the merge would refuse after
  hours of fitting (until 2026-12-02 only the first was checked, and only on the view's
  analysis): the analysis holds a model the settings cannot run at all (another rfType's: a
  script's params; "(pRF) Analysis 'pRF' cannot be continued with these settings: ..."); the
  view's analysis and its file hold different fits (a view's analysis not saved, a file another
  window wrote: "(pRF) Analysis 'pRF' cannot be continued: the analysis in the view holds fits of
  ..., its file ... holds fits of ... (Save the view's analysis under another name ... or load
  the file's, and continue that one.)") -- before the stimulus is read or the constraint dialog
  asked; the analysis' scans already hold two models or parameter sets (likewise); the settings'
  parameters (prepare_fit_constraints' paramsInfo.paramNames, else their count) are not the
  analysis' -- gaussian-hdr with diffOfGamma switched, 8 parameters against 5 ("... these
  settings would add fits of ... -- saveAnalysis' Merge would not join them"), after the
  constraint dialog, before any voxel. A run that does not save (no merge) continues the view's
  analysis. Also with `matlab=True` (MATLAB would fit its own dispatch and its pRFMergeParams
  then stop at the horzcat of 7- and 8-row params, after the computation).
* **saveAnalysis' Merge** (pRFMergeParams): two analyses whose scans hold fits of different
  models (or parameter sets: gaussian-hdr with and without diffOfGamma) are not merged --
  `merge.ModelMismatch` with both models named (every pair of scans compared), a
  `filesave.MergeRefused`, which saveAnalysis reports as its other refusals: the message said
  (mlr.warn), nothing written, the new analysis kept in the view, None returned; Save All goes
  on with the other analyses; pRF's install (a file changed between prepare and install) says it
  and returns its d. (Until 2026-12-02 the error was raised: out of File > Save, stopping Save
  All at the pRF analysis -- the later ones unsaved -- and out of the install after it had
  installed.) MATLAB's horzcat of the params stops when their lengths differ (7 against 8:
  "Dimensions of arrays being concatenated are not consistent") and mixes silently when they
  agree (e.g. gaussian-hdr's 5 and gaussian-divs' 5) -- and whatever the models when they are
  on different scans (a scan only the old analysis holds is copied over unchecked).
* What MATLAB does with the port's 'gaussian-DoG-CSS' analyses (the run says so when it saves
  one: `models.DOG_CSS_SAVE_NOTE`): its overlays display as any; pRFPlot and its pRFFit compute
  divNorm with seven parameters and stop ("Index exceeds the number of array elements": divNorm's
  getFitParams reads `params(8)`); Continue fits divNorm -- after the whole computation -- and
  its merge stops at the horzcat of 8 and 7 rows, inside saveAnalysis, which leaves two things
  behind: pRF.m's overwritePolicy preference stays 'Merge' (pRF.m sets it before saveAnalysis
  and puts the old value back only after it returns; the preference is saved), and the file's
  analysis stays loaded in the view as 'tmpAnalysis' (saveAnalysis loads it so to merge, and
  deletes it after the merge). Merged with another scan's divNorm fits, MATLAB mixes the two
  models in one analysis without a word.

#### Kept as MATLAB

* **'levenberg-marquardt' is lsqnonlin's default algorithm, trust-region-reflective**: pRFFit
  passes `optimset('MaxIter',inf,'Display',...)` with no 'Algorithm'. The port reconstructs it
  in numpy (optim.py: definev scaling, the 2-D subspace of the scaled Newton step and gradient
  solved exactly by trust/seceqn/rfzero, truncation by `theta = max(.95,1-optnrm)` and the
  reflection, perturb, the ratio test and radius update, forward differences, TolFun = TolX =
  1e-6, MaxFunEvals 100*n). Taken from MATLAB itself (snls.m of R2013a, whose lines a public
  profiler report shows, and the iterative display of lsqnonlin's documentation, where
  Func-count grows by n+1 at every iteration, rejected ones too: funcCount =
  (n+1)*(iterations+1) in its examples): **the Jacobian is computed at every trial point,
  accepted or not** -- so MaxFunEvals (100*n) stops MATLAB after about 100*n/(n+1) iterations,
  and the port counts and stops alike (until 2026-12-02 the port computed it only at accepted
  points: more iterations before MaxFunEvals, a smaller funcCount) --; **a trial residual with
  an Inf, NaN or complex element** (snls' "fault tolerance") is rejected and shrinks the
  region, `delta = min(nrmsx/20,delta/20)`, keeping the last ratio (the port had shrunk it
  4 x more and set the ratio to -Inf); LAMBDA is the gradient at the bounds within
  ActiveConstrTol (sqrt(eps)) of x, lower `g`, upper `-g` (the port had |g| within 1e-6).
  Assumed, not visible in what is public: **the scaled Newton direction is the minimum-norm
  least-squares solution** of `(D*J'*J*D + DG) v = -D*J'*f` (the least-squares problem
  `[J*D; sqrt(DG)] v = -[f; 0]`: what MATLAB's full-bandwidth preconditioner factorises --
  lsqnonlin's default PrecondBandWidth Inf, SubproblemAlgorithm 'factorization' --; MATLAB
  regularises that preconditioner when the matrix is singular, and its conjugate gradients
  stay in the range), with posdef from the matrix's smallest eigenvalue (0 only for negative
  curvature beyond rounding, which a sum of squares cannot have). Until 2026-12-02 the port
  used a Cholesky factorisation: a singular matrix -- a parameter the residual does not depend
  on, a zero Jacobian column -- set posdef 0, which also switched off the first-order exit, and
  the step went along the null direction (an exponential fit with an unused fourth parameter
  stopped with exitflag 3 at a sum of squares of 2.9e-7 instead of 6e-23, the unused parameter
  drifting to 1008); now that parameter stays at its start and the fit is the 3-parameter one,
  iteration for iteration. Also uncertain: the start point's shift into the bounds (the port
  replaces an infeasible start by the box centre, startx) and whether the step test is
  relative in R2025b (its message says "relative size of the current step"; the port tests
  the absolute step against TolX). The check script settles what it can: it records
  output.algorithm, iterations, funcCount (the reference test asserts MATLAB's =
  (n+1)*(iterations+1)), exitflag, firstorderopt, message, resnorm and the solution on clean
  test problems, and one call in pRFFit's own seven-argument form (the objective's extra
  arguments after the options, which R2023a+ could also read as linear constraints); the voxel
  fits are compared at their ends.
* A concatInfo passed in is marked `isConcat = true`, also pRF.m's own single-scan concatInfo
  returned by the first call: with `matlab=True` (the model files' own junk frames) pRF_css /
  pRF_diffGaussian / pRF_divGaussian then drop `concatInfo.junkFrames(i)` frames in the
  per-voxel calls, in the first call (the prefit) not; by default every model drops
  totalJunkedFrames(i), isConcat or not (the row "The junk frames the models drop" above).
  Invisible on his data (no junk frames). (The driver's first call passes its own concatInfo
  with `concatInfoIsOwn=True`, which keeps MATLAB's first-call value.)
* The nelder-mead fits get `(tSeries-mean(tSeries))/var(tSeries.^2)` (a scale: correlation does
  not see it); r2 is then `corr(model, tSeries)^2` with the unscaled series. For an RF run so far
  off the screen that its model is ~1e-14, pinv drops the model (MATLAB's rank rule) and the
  sign of its weight is rounding noise: a negative one is clipped to 0 -- as in MATLAB, though
  not necessarily for the same voxels. (Its r2, 0/0 up to rounding, is reported as 0 since
  2026-12-11: the table above, "The r2 of a scaled model that is constant".)
* 'nelder-mead' is unconstrained: fits can leave the screen (the port's fit of Raw scan 1
  voxel [68 19 16] ends at x = 147 deg).
* The prefit normalises each response by the norm of the response before its mean is taken out
  (`./sqrt(sum(modelResponse.^2))`); the time series likewise -- the grid point it picks is
  MATLAB's (each run's model is centred, and the series' factor is the same for every grid
  point); what a prefit-only fit reports as its r2 and r is fixed by default (the table above,
  "A prefit-only fit's r2 and r").
* parseArgs reads a 'quickPrefit' argument but uses only fitTypeParams' field; setFitParams'
  flip defaults are fields 'xFlip' / 'yFlip' (unused); the scan-length warning prints
  `runTransition(i,2)` where it says "Data length"; the prefit message says "using 1
  processors" (the port's batches run in one process).
* pRFGUI's HRF fields contingent on diffOfGamma (amplitudeRatio, timelag2, tau2, exponent2) are
  [] while it is off: the model files copy them into `p.canonical` as they are and getGammaHRF
  never reads them (until 2026-12-02 the port raised KeyError for them: every run from the
  dialog with its defaults failed). Only a missing field is MATLAB's error. pRF.m's
  `rawParams(:,1)` (a column) is read as the row it equals.
* dispModelFit (the interrogator's live figure, 'pRFFit_getModelResidual') is redrawn at every
  evaluation in MATLAB; the port redraws at most 20 times a second and always shows the last
  evaluation; without a GUI only the last figure is kept; a call without a view draws nothing.
  Its RF panel uses MATLAB's default colormap (plot/prfplot.py's parula). **Fixed by default
  (2026-12-09), `matlab=True` keeps MATLAB's:** the RF is drawn right side up with the
  stimulus' y as the y axis' labels (the RF unflipped, ydir 'normal', MATLAB's `axis xy`);
  MATLAB's `imagesc(stimX(:,1), stimY(1,:), flipud(rfModel'))` (pRFFit.m:487) leaves the axes'
  YDir 'reverse', so its picture is right side up but its y axis is labelled from -h/2 at the
  top to +h/2 at the bottom -- pRFPlot's error, below ("pRFPlot"). The call's `matlab`
  (pRFFit's, the context's) decides; `disp_model_fit(..., matlab=...)` for a direct call.
* The interrogator's parameters are asked through pRFGUI (`analysis/prf/gui.py`:
  `pRFGUI(pRFFitParamsOnly=1, v=v)`, with the call's `matlab`, which reaches the dialog's Display
  stimulus button); a shift-click asks again (MATLAB: CurrentModifier).
* **lsqnonlin's "Square root error in trdog/quad1d"** (found 2026-12-02, open: optim.py, for
  the main session): quad1d finds the step to the trust region's boundary from
  `b = 2*ss'*x` with `sign(b)`, and `sign(0) = 0` loses the positive root -- so when the
  reflected step starts from a step of length 0 (a parameter exactly on its bound whose step
  points out of it: `mmdis = 0`), tau is 0 and quad1d raises, in MATLAB (optim:quad1d:SqrtErr)
  as in the port; nothing catches it, so MATLAB's whole pRF run stops (parfor), and so does
  the port's (the worker's error ends the run). With the sign-preserving power,
  'levenberg-marquardt' fits of 'gaussian-DoG-CSS' reach it: on a synthetic voxel with
  diffOfGamma, surroundWidth at its bound 0 with a step component of -6e-16. (The file's power
  never got that far: its fits stopped at once.)

#### Open to his decision (behaviour unchanged until he answers)

* (Answered 2026-12-02: pRF_DoG_CSS.m's power keeps the drive's sign -- the row in the table
  above; `models.DOG_CSS_LITERAL_POWER` gives the file's formula.)
* **'levenberg-marquardt' in double**: keep the fix as the default (the fit's model with double
  stimulus products: the fits reach the optimum), or MATLAB's single precision (its
  finite-difference Jacobian is rounding noise and the fits stop early at worse points;
  `fit.MATLAB_LM_SINGLE = True` gives it now, without matlab=True's other behaviour)?

#### Validation

* 'gaussian-DoG-CSS' (2026-12-02): tests/test_prf_models.py -- the dispatch (default, matlab,
  DOG_CSS_MODEL), the model of stored parameters, pRF_DoG_CSS against a literal transcription of
  the file, with MATLAB's power (complex for a negative drive to a non-integer exponent) and with
  the sign-preserving one: the default minus MATLAB's magnitude at exactly those frames, the
  transcription's values elsewhere -- but minus them for a negative drive to an even exponent;
  the literal power (the switch, `literal_power=True`, matlab=True) NaN at exactly those frames;
  `models.dog_css_power` (odd exponents as numpy's power, a drive of 0, NaN, rows of their own
  exponents); the frame count on a concatenation (MATLAB's with matlab=True, and
  its index error in getModelResidual; the run's own by default); tests/test_prf_fit.py -- the
  first call's paramsInfo, constraints and prefit (the gaussian's, bit for bit), matlab=True and
  DOG_CSS_MODEL give divNorm, the warning once per run (and the interrogator's once per
  parameters asked), `model=` and parameters given (divNorm's paramsInfo fits divNorm, a
  disagreeing model refused), the constraint dialog's limits, noise-free recovery (no surround:
  centre, width and exponent), the interrogator's prefit kept per model (also under
  MATLAB_INTERROGATOR_PREFIT, which reuses across scans), the sign-preserving power's fits
  (levenberg-marquardt recovers surroundAmplitude -0.05 / exponent 0.7, with and without
  diffOfGamma; nelder-mead fits a diffOfGamma model) and the literal power's old failures (the
  switch and the keyword: diffOfGamma models NaN at every frame, the fits at the prefit's point,
  the surround stuck at 0; `literal_power=False` wins over the switch);
  tests/test_prf_driver.py on synthetic sessions -- the run (seven parameters, the overlays from
  them, one warning -- with DOG_CSS_SAVE_NOTE when it saves --, also in two worker processes that
  really start -- one voxel a task, the pool's start spied on --: the warning said once, by
  prepare, never by a worker; the workers fit the job's model whatever the module switch says
  there), the workers' precision and power (MATLAB_LM_SINGLE, DOG_CSS_LITERAL_POWER: two workers
  give one worker's numbers, and the switches change them), a MATLAB-like
  divNorm-under-'gaussian-DoG-CSS' analysis continued
  (divNorm for the new voxels, the message, the merge: every voxel divNorm), plotted (divNorm
  computed, the note once and its memo emptied by close_session, an unfitted voxel fitted with
  divNorm; a port-made analysis with pRF_DoG_CSS) and merged with a pRF_DoG_CSS analysis
  (reported, None, the file unchanged, the analysis kept), a continue refused before computing --
  another rfType's model, the view's analysis against its file (and continued without saving),
  gaussian-hdr's diffOfGamma switched, two parameter sets in the file --, an install whose merge
  is refused (said, d returned); tests/test_edit_filesave.py -- a merge function's MergeRefused
  reported, Save All going on; validation/prffit_check.m part B's
  `dogCss` (MATLAB's pRF_DoG_CSS.m called directly on Raw scan 1's stimulus, six parameter
  vectors, the complex output as real and imaginary parts) and test_prf_fit_reference.py's
  test_dog_css_model_file and part A's pRF_DoG_CSS case (skip until his run; both compare the
  literal power -- NaN where MATLAB is complex -- and the default -- sign(drive) times MATLAB's
  magnitude hypot(real, imag) -- with frames whose drive is within the single products' rounding
  of 0 left out of the sign tests; checked here on records simulated with perturbed single
  products and complex powers on the synthetic and on Raw scan 1's stimulus: they pass, and a
  record with a complex frame made real, a real frame changed by 1 % or a complex frame's
  magnitude changed by 1 % fails).
* tests/test_prf_models.py: every model file's setParams / getFitParams / getModelResponse
  against literal transcriptions written in the tests (loops over frames, as MATLAB), runs 1
  and 2, isConcat on and off, both frame-count rules; batches equal single evaluations; single
  precision within its bound; the HRFs, scaleAndOffset, applyConcatFiltering, corr, median,
  pinv, resample; pRFGUI's [] HRF fields copied, a missing field MATLAB's error; params as a
  row, a column or a vector; prepare_stim and the StimOperator (views, the double copies made
  once, arrays() / from_arrays() through memory-mapped .npy files without a copy, no
  process-wide cache).
* tests/test_prf_optim.py: fminsearchbnd's transformation transcribed, every bound class, fixed
  and infeasible variables, unbounded = fminsearch exactly; lsqnonlin on linear and nonlinear,
  bounded and unbounded problems (stationarity and KKT signs), counts and limits (funcCount =
  (n+1)*(iterations+1), MaxFunEvals), a parameter the residual ignores (the minimum-norm Newton
  direction: it stays put, the fit is the 3-parameter one iteration for iteration), an
  undefined trial point, the helpers (definev, trust against brute force on the disk, quad1d,
  perturb, startx, the Newton direction); scipy's 'trf' as a cross-check when installed.
* tests/test_prf_fit.py: parameter recovery on a synthetic bar experiment for every rfType
  (noise-free: r2 = 1, centre and width -- and css's exponent, the hdr's lag and width --
  recovered) and every algorithm (with and without noise, a two-run concatenation); the prefit
  picks the true grid point; worker calls (v None, and in a spawned process) equal the view
  calls on his session; the constraint dialog; prepare_fit_constraints (asked once on the GUI
  thread, Cancel = defaults, no dialog with its paramsInfo, RuntimeError without a view);
  concatInfoIsOwn; a StimOperator as stim (also memory-mapped) fits exactly as the stim cell;
  pRFGUI's [] HRF fields; the single-precision Jacobian's columns off by more than 50 %, the
  double one's within 1e-5, MATLAB_LM_SINGLE = matlab=True's fit; the scan-length warning's
  text the same for every voxel; betaEachScan without filtering on a resampled model; the other
  call forms; the interrogator (asked once, kept, shift, the keyed prefit); dispModelFit's
  figure (with a view only).
* validation/prffit_check.m (suite 'prffit') and tests/test_prf_fit_reference.py: the module
  docstring of the test gives the tolerances and why. The check script never writes anything
  but the reference (pRFFit calls only; every fitTypeParams has saveStimImage = 0 and
  recomputeStimImage = 0).

#### Speed and memory (the sandbox: 4 cores, one process, multithreaded BLAS)

| scan | prefit (7623 models) | nelder-mead | nelder-mead-bnd | levenberg-marquardt |
|---|---|---|---|---|
| Raw scan 1 (168 frames) | 1.7 s | 0.35 s / voxel (413 evaluations) | 0.24 s (266) | 0.06 s (45; double) |
| Concatenation scan 1 (1244 frames, 8 runs) | 6.7 s | 0.55 s / voxel (104) | 0.55 s (105) | 0.22 s (23; double) |

(top 10 pRFNext voxels; MATLAB's times come from the check script's tic/toc; the
levenberg-marquardt evaluations counted as MATLAB counts them, the Jacobian at every trial
point, measured again 2026-12-02.) Memory of one process fitting the concatenation: the
stimulus 103 MB (single), the prefit matrix 76 MB, a double StimOperator for
'levenberg-marquardt' 206 MB (the caller's: the driver's workers memory-map one file of it);
peak RSS 485 MB (770 MB with the double operator and the first call's prefit in one process).

### pRF (v2): the port's own rfType 'gaussian-elliptical' (2026-12-03)

(The fitting core: `analysis/prf/models.py` -- `elliptical_rf`, `models._Elliptical`,
`models.stimulus_pixel`, the Model hooks --, `fit.py` -- the constraints left unrounded, the shape
grid, the canonical form --, `lean.py`; tests/test_prf_elliptical.py.
The driver's overlays, pRFGUI and pRFPlot are the application side's.)

**What it is.** An elliptical Gaussian pRF after Silson, Reynolds, Kravitz & Baker (2018, J
Neurosci 38:2294) as corrected (J Neurosci 38:9303): the shape and parameters of AFNI's
Conv_PRF_6 version 1.2 (20 Jun 2018) as its documentation defines them, whose fix the correction
was ("Previously y/x had it along the y-axis. Rotations are now CCW."; the old model survives in
AFNI as get_afni_model_PRF_6_BAD).
In the port's units -- degrees on the stimulus' stimX / stimY, x right, y up (pRF's polarAngle is
`atan2(y, x)`) -- `RF = exp(-(u^2/(2 (R s)^2) + v^2/(2 s^2)))` with `u = dx cos(theta) + dy
sin(theta)`, `v = -dx sin(theta) + dy cos(theta)`, `dx = X - x`, `dy = Y - y`
(`models.elliptical_rf`). Parameters (`paramNames`): x, y, rfWidth = s, the SD along the minor axis
(Conv_PRF_6's sigma), sigmaRatio = R, the major SD over the minor (its sigrat, >= 1), theta, the
counter-clockwise angle of the major axis from +x in radians, in [-pi/2, pi/2) in the results (a
rotation by pi is no change) -- AFNI's theta in sign and orientation on AFNI's own images: its
Conv_PRF_6 v1.2 draws exactly this RF (the AFNI reference below, run by the user on 2026-12-04).
The model's name is
pRF_elliptical; there is no MATLAB file. **MATLAB's pRFv2 cannot fit it** (its prfModel's
`otherwise` would run pRF_divNorm), **and MATLAB's pRFPlot (a voxel's figure) and Continue cannot
use an analysis of it** (they run pRF_divNorm and stop); MATLAB loads such an analysis and shows
its overlays (the application side below; the run says so).

**Why pRFv2's machinery, not AFNI's 3dNLfim.** AFNI fits the amplitude as a parameter, by Simplex
and Powell from random starts. Here the model is fitted exactly as the other rfTypes are -- the
prefit, the HRF (fitParams' canonical, with canonicalFunction), the concatenation's filtering,
scaleAndOffset / correlation, the three optimizers -- so that its fits can be compared with theirs
on the same data (the user's planned model comparison): only the RF differs.

**Nesting.** Everything but the RF is pRF_gaussian's (its frames, the HRF after the RF, its junk
frames -- the run's totalJunkedFrames by default since 2026-12-08, none with matlab=True as
pRF_gaussian.m --, its canonical), and elliptical_rf is written so that sigmaRatio 1 and theta 0
give gaussian_rf's values bit for bit (cos(0) = 1 and sin(0) = 0 exactly: u = dx, v = dy; R*s = s;
gaussian_rf's arithmetic in its order -- also for non-finite parameters: where sin(theta) is
exactly 0 the cross terms are left out, as inf*0 would be NaN): 'gaussian-elliptical' at R = 1,
theta = 0 IS 'gaussian' -- model responses, prefit and getModelResidual np.array_equal (single scan,
concatenation with junk frames, both precisions, matlab on and off: the tests). At R = 1 and
another theta it is the circle to rounding.

**The prefit, the shape grid, the canonical form.** pRFv2's prefit grid holds circles only, and at
R = 1 the fit has no gradient in theta: the model's initParams(4:5) = [1 0] make its prefit
pRF_gaussian's (bit for bit), and **a prefitOnly fit is that circle** (sigmaRatio 1, theta 0; its
rfWidth a point of the prefit grid, which no constraint limits -- for the user's stimulus at least
0.0125 times its width, 2.4 pixels -- as for every rfType). A
nonlinear fit then starts at the best of thirteen start candidates (`Model.start_candidates`, the
user's decision of 2026-12-03): from the prefit's [x0 y0 s0] the circle [x0 y0 s0 1 pi/8] (a
theta that is not 0: fminsearch's initial simplex moves a coordinate that is 0 by only 0.00025, any
other by 5 %), and for R in 1.5, 2, 3 and theta in -67.5, -22.5, 22.5, 67.5 degrees [x0 y0
s0/sqrt(R) R theta] (the prefit circle's area: minor SD times major SD = s0^2; every orientation
within 22.5 degrees of one). For levenberg-marquardt and nelder-mead-bnd, whose constraints bind,
rfWidth and sigmaRatio of every candidate are at least 1.1 times their positive minimum
(`START_MARGIN` = 0.1: the constraints' paragraph below) -- the circle at sigmaRatio 1.1, and an
rfWidth under 1.1 pixel raised to it (never with the user's stimulus, whose prefit's smallest
s0/sqrt(3) is 1.4 pixel; on coarse grids, and under a minimum the user raised, it is); plain
nelder-mead's grid is as it was. Each is evaluated with exactly the objective the optimizer then
minimizes (the same callable: the lean objective where it runs, else getModelResidual's;
nelder-mead(-bnd): -corr on the scaled series; levenberg-marquardt: the sum of squares of the
residual vector); the lowest value is the start -- the first of equal ones, NaN never, a candidate
outside the constraints of levenberg-marquardt / nelder-mead-bnd never (their optimizers would not
start there: fminsearchbnd moves it onto the bound, lsqnonlin replaces an infeasible start by the
box centre; with the raised candidates only a range the user set excludes one), every one NaN: the
prefit's point. pRFFit's `optim_info` gets 'startCandidate' (the
index, 0-based; None) and 'startCandidateValues'; these 13 evaluations are not in funcCount nor in
'lean'. The optimizer's result is then taken in the canonical form (`Model.canonical_params`:
rfWidth and sigmaRatio by their magnitude -- the RF depends on their squares --, 0 < R < 1 swapped
to (s*R, 1/R, theta + pi/2), theta wrapped into [-pi/2, pi/2); NaN, Inf, 0 left), **before**
getFitParams, getModelResidual and r2: every number reported belongs to the canonical parameters
-- for levenberg-marquardt and nelder-mead-bnd within their constraints: with sigmaRatio's minimum
1 their ends are never swapped, and where wrapping theta would leave a range of theta the user
set, the end is reported as the optimizer returned it (the same ellipse; theta then outside
[-pi/2, pi/2), the overlays still canonical). Plain nelder-mead, unconstrained, can end with R < 1,
which the swap maps back.
For the model files these hooks do nothing (no candidates; the parameters as they are): their fits
are what they were, bit for bit (checked against the code before: 1478 results, 12.4 million
values -- getModelResidual, the quick and the full prefit, getModelResponse, prefitOnly, whole fits
with the lean objective off and on, optim_info and the printed lines; every model, both precisions,
matlab on and off, single scan and concatenation with junk frames -- all equal; checked again after
the constraints of 2026-12-03 against the source before the elliptical model: the seven model files
under the three algorithms, both precisions, the quick and the full prefit -- paramsInfo, the
printed constraints, params, r2, r, the verbose lines, optim_info -- equal, and the application
side's differential test passes).

**The constraints (2026-12-03: the user's decision "Floor at 1 pixel").** They bind
levenberg-marquardt and nelder-mead-bnd; pRFv2's plain nelder-mead -- pRFGUI's default algorithm --
ignores constraints, as MATLAB's. **rfWidth's default minimum is one stimulus pixel**
(`models.stimulus_pixel`: the smallest spacing of the stimulus' x and y, over every run of a
concatenation; the user's stimulus images, 192 x 108 pixels: 0.14993 deg, x's -- y's is 0.15166):
a needle -- a minor SD far below a pixel, which noise often gives small pRFs ("Recovery and the
noise floor" below) -- becomes an ellipse with a minor SD of one pixel. setFitParams rounds every
constraint to 0.1 (`round(x*10)/10`, MATLAB's, kept for the model files and for x and y), which
would make this one 0.1 deg for his stimulus and 0 for pixels under 0.05 deg: it is put back
unrounded (`Model.unround_constraints`). rfWidth's paramMin stays 0, the absolute limit, so that
pRFGUI's constraint dialog (defaultConstraints off) can lower the floor, to 0 for needles narrower
than a pixel; the parameter's description says so, there and in the printed constraints
("(pRFFit) Parameter rfWidth [min:0.149929 max:Inf] (3:RF width (std of gaussian along its minor
axis, Conv_PRF_6's sigma; its default minimum is one stimulus pixel, 0 allows needles narrower than
a pixel))"). **sigmaRatio's minimum is 1**, AFNI's domain, and so is its paramMin: with a minimum
of 0, the port's until this decision, the canonical form swapped an end with R < 1 into (s R, 1/R,
theta + pi/2), whose minor SD s R lies below rfWidth's bound -- a 0.6-deg circle fitted with
rfWidth >= 1 and sigmaRatio <= 1.5 came back with an rfWidth of 0.35-0.52 -- and with the floor
would have defeated it. Why it was 0: at sigmaRatio's bound fminsearchbnd's transformation
`R = 1 + z^2` is flat -- z = 0 is a stationary point of nelder-mead-bnd's objective, not a barrier
--, and fminsearch's initial simplex moves a coordinate that is 0 by only 0.00025, so a start
exactly at R = 1 usually stays a circle: on the core tests' 8-direction bars (0.625-deg pixels),
with the circle candidate at R = 1, the R-1.5 truths at 0, 90, -80 and 45 degrees came back as
circles (sigmaRatio 1 to 1e-6) with the full prefit, R 1.2 at 0 and 45 degrees and R 2 at 0 with
the quick one (`test_nelder_mead_bnd_starts_above_sigma_ratio_1`; the same with the lean objective
off, single frames and the series perturbed by 1e-12). So a bounded algorithm's candidates start
**10 % above the lower bounds** of rfWidth and sigmaRatio (`START_MARGIN` = 0.1: the circle at
R = 1.1), and these seven are recovered (sigmaRatio within 1e-3, theta within 1e-2 rad). Why 0.1
(noise-free fits on those bars; margins of 0.01 to 0.5 tried): large enough that a circle's fit
finds its way back to R = 1 -- near a circle the objective is quartic in z (its excess grows as
(R - 1)^2 = z^4), and from margins of 0.01-0.05 some of nelder-mead-bnd's circles stalled where
they started (R - 1 = 0.011-0.051), from 1.1 every one ended within 4e-5 of 1 --; small enough that
the candidate still
stands for the circle in the shape grid's comparison -- a quarter of the way to the grid's next
ratio, 1.5, on a log scale; on 84 random truths with the full prefit it won the comparison on all
21 circles (the exact circle, for plain nelder-mead, on 20), its -corr within 1.2e-3 (median) of
the exact circle's. Larger margins did not do better. **What remains**: a simplex that comes down
to R = 1 from above -- from an elongated candidate or the circle's -- can still stop at the
stationary point, and nelder-mead-bnd then returns a circle for an ellipse, mostly a mild one.
Noise-free: of the 20 elliptical truths of the trap's test set (R 1.2, 1.5, 2, 3 at five
orientations) R 1.2 at -80 degrees with the full prefit and at 10 degrees with the quick one; of
two sets of 84 random truths (minor SD 0.7-2 deg, R 1-3; 0.96-deg steps, a disc) 0 and 2 with the
full prefit (R 1.14 and 1.32), 2 and 4 with the quick one (R 1.10-1.30, one 2.11, one 2.34), where
the minimum of 0 stopped none at R = 1. A restart from an end on the bound (once, from 1.1) removed
half of these in a trial, at a quarter more evaluations, and is not done. With noise, on bars like
the user's (0.15-deg pixels, the full prefit; 1-4 deg, R 1 and 2, noise 0 and 0.5, 240 fits), 7
ended at R = 1 -- all of them 4-deg circles at noise 0.5, where levenberg-marquardt's noise-inflated
sigmaRatios were 1.11-1.37 --, and the other fits matched levenberg-marquardt's (sigmaRatios a
median 1.5e-4 apart). levenberg-marquardt has no such trap (no transformation), but its circles now
end a hair above the bound (R - 1 up to 2e-4 noise-free; before, within 2e-9).

**Cardinal-only bars identify only the two marginal SDs.** A bar sweeping along x sees only the
RF's marginal along x, a Gaussian of variance (R s)^2 cos^2(theta) + s^2 sin^2(theta), and one
sweeping along y its marginal along y: horizontal and vertical bars alone identify these two SDs
and nothing more -- **the ratio and the orientation are both lost**, not only theta's sign. theta
and -theta give identical time courses, and so do an ellipse at 45 degrees and the circle with its
two marginal SDs, s sqrt((R^2 + 1)/2), up to a scale that the regression takes out
(`test_cardinal_bars_identify_only_the_two_marginal_sds`: to rounding, and within 1e-8 of the unit
time course -- the field's truncation of the tails); a one-parameter family of ratios and
orientations fits equally well. tools/prf_elliptical_recovery.py shows it ("Recovery and the noise
floor" below): noise-free R-2 ellipses at 35-55 degrees came back from cardinal bars with a median
sigmaRatio of 1.27. Wedges and rings, or diagonal bars, identify both. The user's sessions do: his
bar runs (143 frames: the 7T retinotopy session's stimfiles 6-11 of its earlier day and 9-12 of
its later one) sweep at 0, 45, 90 and 135 degrees, his 168-frame runs are not bars.

**Circles come back as circles (Lerma-Usabiaga, Winawer & Wandell 2021, J Neurosci 41:2420)** --
they found AFNI's corrected fits returning aspect ratios of 2.5-3 for noise-free circular ground
truth -- is a requirement here, tested on noise-free synthetic voxels (2.5 deg bars in eight
directions, 0.96 deg steps, a disc aperture, 0.625-deg pixels, the quick prefit;
`test_recovery_noise_free`, tolerances derived from the optimizer's: the end's objective excess
within 3 TolFun and each parameter within what that excess allows through the Hessian at the truth,
plus 3 TolX): **levenberg-marquardt** returns every ellipse (R 1.5, 2, 3 at -60, 0, 30, 75 degrees;
sizes 0.5-2 deg, the six of 0.5-0.7 deg with the floor lowered to 0) with every parameter within
2e-9,
and every circle with sigmaRatio within 2e-4 of 1 (its bound since 2026-12-03, near which its
reflective steps shrink); **nelder-mead** circles of 1-2 deg with sigmaRatio 1.000001 to 1.00003
and the ellipses of 1-2 deg within 1e-4 (theta within 0.005 deg). **No algorithm is recommended
for avoiding spurious ellipticity.** On these coarse pixels with the quick prefit nelder-mead can
end small RFs in a needle (a minor SD far below a pixel) from every start, and it sometimes stalls
(the centre off by 0.4-0.6 deg; in one single-precision case at the prefit's x0 = 0, which
fminsearch's initial simplex moves by only 0.00025 -- MATLAB's rule, kept): of 84 random noise-free
truths (0.4-2 deg, R 1-3, 1 deg steps) it failed 10, 9 of them needles (a minor SD under a pixel,
sigmaRatio 3.6-51) at 0.8 deg or less and one stall at 2 deg, where levenberg-marquardt failed none
and nelder-mead-bnd 5 (both with the floor lowered to 0; three of the five stopped at R = 1, above)
-- but with pRFGUI's default, the full prefit, none of the three failed one (pRF_gaussian's
nelder-mead recovers the same small circles either way). In the simulation with the user's 0.15-deg pixels and the full prefit ("Recovery and the
noise floor" below, without the floor) noise-free fits ended in a needle once in 1400 under
levenberg-marquardt and never in 1320 under nelder-mead, and with noise every algorithm gives
needles, on the same voxels. What does differ between them: **levenberg-marquardt and
nelder-mead-bnd honour the floor -- their needles end at a minor SD of one pixel --, plain
nelder-mead does not** (`test_nelder_mead_ignores_the_floor`: a 0.3-deg circle on 0.625-deg pixels
is fitted below it); nelder-mead-bnd can return a circle for a mild ellipse (above); and the time
per voxel ("Speed" below: with the disc levenberg-marquardt 224 ms, nelder-mead-bnd 167,
nelder-mead 246; on the full field 342, 275 and 280). The simulations of "Recovery and the noise
floor" ran without the floor. A paired spot check with it (its 8-direction bars of 0.15-deg pixels,
levenberg-marquardt, circles at noise 1, its first 20 voxels): the 16 needles at 0.5 deg (sigmaRatio
2.2-590) and the 7 at 1 deg (7-330) all ended at a minor SD of one pixel (0.150-0.152 deg) with
sigmaRatio 1.3-11.5 -- the median sigmaRatio 3.9 and 3.2, against 8.4 and 3.8 without the floor;
the other fits' sigmaRatio within 0.12 of theirs: the inflation by noise stays.

**Recovery and the noise floor (tools/prf_elliptical_recovery.py).** The tool runs Lerma-Usabiaga,
Winawer & Wandell's test on this model with noise: synthetic voxels with known pRFs (equal-area SD
0.5-4 deg, sigmaRatio 1-3, random orientation, centres at 2-8 deg eccentricity), the model's own
time courses at the truth (getModelResponse: pRF's HRF and filtering) plus Gaussian noise -- white,
or AR(1) with coefficient 0.3 -- of SD 0.5, 1 or 2 times the signal's (the truth's r2 about 0.8,
0.5, 0.2), fitted exactly as pRF Analysis (v2) fits a voxel (pRFFit through the driver's worker
pool, pRFGUI's defaults with the full prefit, the shape grid, the lean objective); the same voxels
-- centres, orientations, noise -- for every algorithm, size, ratio and noise level. The sandbox's
run of 2026-12-03 (10,440 fits, 20-50 voxels per condition): synthetic bars like his (3 deg wide,
8 directions, 143 frames, 0.15-deg pixels, a +-10.5-deg field), the same bars in the cardinal
directions only (bars4), and his stimuli from the 7T retinotopy session: Raw scan 5 (one bar
run, stimfile 9, 143 frames) and the Concatenation (8 runs, 1244 frames: wedges, rings, bars).
**Noise-free every circle came back circular -- the Lerma-Usabiaga test passed** -- (median
sigmaRatio 1.00, 95 % CI 1.00-1.00, in every condition; the largest error 4e-6 with
levenberg-marquardt, 3e-4 with nelder-mead, 8e-4 with nelder-mead-bnd on the 8-direction bars; one
needle in 1400 levenberg-marquardt fits: a 0.5-deg circle on Raw scan 5, sigmaRatio 10), and every
ellipse (R 1.5, 2, 3) was recovered where the stimulus identifies it -- not under cardinal bars
alone, below -- (sigmaRatio and theta exact in the median; the largest sigmaRatio error 6e-6 with
levenberg-marquardt, 3e-4 with nelder-mead but for one fit 0.09 off, 4e-3 with nelder-mead-bnd
but for one 0.99 off). **With noise sigmaRatio is inflated**, the more the smaller the pRF and the
larger the noise (table 1; at 0.5-1 deg the medians are needles'); an R-2 ellipse's median comes
back too large by 0.06 / 0.20 / 0.65 at 4 deg (theta's median error 3.5 / 6.7 / 12 deg) and by
0.14 / 0.54 / 2.1 at 2 deg (5.5 / 8.9 / 18 deg) on the 8-direction bars; AR(1) noise of the same
SD inflates a little more (2 deg, noise 0.5: 1.33 against 1.25).
nelder-mead gives the same on the same voxels except for the needles: where neither ends in one
(811 of the 1200 paired noisy fits on the 8-direction bars) the two sigmaRatios differ by a median
0.0008 (90 % within 0.025); needles come at about the same rate (363 and 382 of the 1200), but
where both are needles nelder-mead's sigmaRatio is the larger in 73 % (median 1.5 times
levenberg-marquardt's). Needles (a fitted minor SD under one pixel; levenberg-marquardt, circles
and R-2 ellipses, noise 0.5 / 1 / 2): 8-direction bars 47/73/75 % at 0.5 deg, 15/43/62 % at 1 deg,
0/7/32 % at 2 deg, 0/0/9 % at 4 deg; Raw scan 5 45/65/82, 0/20/60, 0/2/40, 0/0/18 %; the
Concatenation 7/18/45, 0/2/8 % and none at 2 and 4 deg. **Detectability** (table 2, the tool's
detectability table): an ellipse is called elliptical when its fitted sigmaRatio exceeds a cut
that a circle of the same condition exceeds with probability at most 5 % -- an order statistic of
the circles of the other voxels (the largest of 19-38, the second largest of 39-58), a bound that
holds whatever sigmaRatio's distribution, by exchangeability (`detection_cut`; an earlier ad-hoc
count's cut, the circles' own 95th percentile, a new circle exceeds up to 9.7 % of the time --
8.7 / 7.5 / 6.5 % for lognormal values at 20 / 30 / 50 circles); where the circles' needles reach
5 % the cut is itself a needle and ellipses are called only by ending in larger needles
(discarding the needles does not rescue it: the remaining circles' cut is then 2.2-34, or too few
remain for one). **Cardinal bars alone (bars4) identify only the RF's two marginal SDs**, along x
and along y: sigmaRatio and theta are both lost, an ellipse at 45 degrees looks like a circle.
Noise-free with levenberg-marquardt, R-2 ellipses whose axis lay within 10 degrees of x or y came
back with sigmaRatio's median 1.95-1.96, those at 35-55 degrees with 1.27 (1.02 to 3.8; theta 38
deg off in the median): the fits end anywhere on the family of ellipses with the same two
marginals (the 8-direction bars: exact). **His stimulus**: Raw scan 5 inflates about as the
synthetic 8-direction bars (a little less at noise 0.5-1, more at noise 2, with more needles); the
Concatenation, with 8.7 times the frames and wedges and rings, far less (2-deg circles at noise 1:
1.12, against 1.55 and 1.36), and an R-2 ellipse of 1 deg is called in 100 % of the voxels at
noise 0.5 and 60 % at noise 1 (the 8-direction bars: 16 % and 6 %). **Uncertain**: the sampling
error (20-50 voxels per condition: a median of 1.25 has the 95 % CI 1.18-1.29 at 50 voxels;
detection rates up to +-13 points at 50 voxels, +-17 at 30, +-20 at 20; the false-positive rate
of the one cut drawn is below 9 % (50 circles) to 15 % (20) with 95 % probability); the noise
(Gaussian, white or AR(1) 0.3, at fixed ratios of SD: physiological noise, drift beyond the
model's filtering and spatially correlated noise are not simulated); the model (the data are the
fitted model's own time courses: an HRF that differs from pRF's, a pRF that is not a Gaussian or a
compressive response would add biases this does not show); one seed; the sandbox's numpy and
OpenBLAS (a fit's end moves within the optimizer's tolerance on another computer).

Table 1, circles' median sigmaRatio with levenberg-marquardt, noise 0.5 / 1 / 2 (nelder-mead the
same where there are no needles):

| equal-area SD | 8-direction bars (50 voxels) | Raw scan 5 (20) | Concatenation (30) |
|---|---|---|---|
| 0.5 deg | 3.6 / 8.1 / 4.9 | 2.9 / 4.1 / 7.3 | 1.38 / 1.87 / 3.8 |
| 1 deg | 1.56 / 3.2 / 4.5 | 1.36 / 2.2 / 5.6 | 1.12 / 1.23 / 1.60 |
| 2 deg | 1.25 / 1.55 / 2.9 | 1.17 / 1.36 / 3.6 | 1.06 / 1.12 / 1.25 |
| 4 deg | 1.17 / 1.38 / 1.96 | 1.15 / 1.30 / 1.74 | 1.05 / 1.10 / 1.22 |

Table 2, detectability with levenberg-marquardt: % of R-2 ellipses (R 1.5 in brackets) called
elliptical at noise 0.5 / 1 / 2; * where the cut is a needle; - not run:

| equal-area SD | 8-direction bars | Raw scan 5 | Concatenation |
|---|---|---|---|
| 0.5 deg | 4* / 4* / 8* (4* / 4* / -) | 5* / 10* / 5* | 3* / 7* / 3* (3* / 3* / 3*) |
| 1 deg | 16* / 6* / 4* (6* / 4* / -) | 45 / 5* / 0* | 100 / 60 / 0* (70 / 17 / 0*) |
| 2 deg | 90 / 10* / 4* (44 / 8* / -) | 100 / 5 / 10* | 100 / 100 / 43 (100 / 83 / 3) |
| 4 deg | 100 / 70 / 8* (86 / 26 / -) | 100 / 65 / 10* | 100 / 100 / 73 (100 / 90 / 13) |

**Speed** (the sandbox, one thread, synthetic 143 x 192 pixels, 108 frames, 9 voxels -- a third
good, a third weak, a third noise; tools/prf_bench.py's stimulus, horizontal and vertical bars, so
that the shape is not identified there: the cost is what it shows): an evaluation of the elliptical
model's lean objective costs about the gaussian's (a disc aperture, 58 % of the pixels kept:
nelder-mead 0.58 against 0.56 ms, levenberg-marquardt 0.83 against 0.85; the full field 0.92
against 0.77 and 1.38 against 1.23), but a fit takes far more evaluations -- five parameters,
theta's valley, the 13 candidates --: per voxel with the disc nelder-mead 246 against 44 ms for the
gaussian (541 evaluations against 173), nelder-mead-bnd 167 against 53 (419 against 197),
levenberg-marquardt 224 against 28 (335 against 45); on the full field 280 against 81 (405 against
181), 275 against 95 (403 against 210) and 342 against 41 (314 against 44) -- measured 2026-12-03
with the floor and sigmaRatio's minimum 1 (which leave nelder-mead's fits as they were; with the
minimum 0 and no floor, levenberg-marquardt took 203 ms and 293 evaluations with the disc, 330 and
302 on the full field, nelder-mead-bnd 258 and 665, 323 and 436). The lean objective builds the
elliptical RF with the
model's own elliptical_rf at the coordinates of the pixels each run group keeps (made once per
operator), 11-16 % faster per voxel than the RF on the full grid with the kept pixels taken (the
same without dropped pixels), and only where both widths it divides by give a positive, finite
2*sd^2 (`Model.rf_widths`: the RF then has no NaN at any pixel -- a NaN at a dropped one would make
getModelResidual's products NaN), else getModelResidual for that evaluation.

**Reported**: pRFFit's fit has the fields x, y, std (rfWidth), sigmaRatio, theta, its params the
canonical five (levenberg-marquardt's and nelder-mead-bnd's within their constraints: the end as
the optimizer returned it where the canonical theta would leave a range the user set); the verbose
line ends "rfHalfWidth=... sigmaRatio=... theta=..." with rfHalfWidth
the overlay's equal-area SD s*sqrt(R) and theta in degrees (NaN for a circle); the interrogator's
figure title adds the shape. For the driver: `Model.extra_overlays` = ('sigmaRatio', 'theta',
'radialDeviation') and `Model.overlay_values(params, polarAngle)` -- rfHalfWidth s*sqrt(R),
sigmaRatio, theta in degrees in [-90, 90), radialDeviation = theta minus the centre's polar angle in
degrees, wrapped to [-90, 90) (0: the major axis radial, +-90 tangential); theta and
radialDeviation NaN where R is exactly 1 (and 0 or NaN); for the model files {'rfHalfWidth':
params[2]}, what pRF.m stores.

**The application side** (2026-12-03: `analysis/prf/driver.py`, `gui.py`, `plot/prfplot.py`;
`merge.py`'s code unchanged; tests/test_prf_elliptical_app.py, the dialog-row test of
tests/test_prf_reference.py, one GUI test in tests/test_gui.py):

* **Overlays.** An analysis of 'gaussian-elliptical' has seven: pRF.m's four -- r2, polarAngle
  (radians), eccentricity (degrees), rfHalfWidth (degrees: here the equal-area SD
  rfWidth*sqrt(sigmaRatio), the SD of the circle of the same area) -- and then the model's own
  (`Model.extra_overlays`, `driver.EXTRA_OVERLAY_SPECS`): **sigmaRatio** (the major SD over the
  minor, >= 1, no unit; range [1 4], clip [1 inf], MATLAB's cool(256): cyan round to magenta
  elongated), **theta** (degrees counter-clockwise from +x, in [-90, 90); range and clip [-90 90],
  hsv(256) -- an axial angle: hsv's cyclic map gives -90 and 90, the same orientation, the same
  colour) and **radialDeviation** (theta minus the centre's polar angle, degrees wrapped to
  [-90, 90): 0 radial, +-90 tangential; as theta); colormapType 'normal', interrogator pRFPlot,
  mergeFunction pRFMergeParams, the four's fields. Every value is the model's
  `overlay_values` of the fit's (canonical) parameters, computed as each block's results come
  in; the overlays are those of the scan's model (`driver.overlay_names`: one analysis, one
  model -- a continued analysis' own model decides, never the settings'), and prepare checks
  that each has display settings before anything is computed.
  **theta and radialDeviation are NaN only where sigmaRatio is exactly 1** (besides voxels
  without a fit) -- in practice only in a prefit-only run, whose fits are the prefit's circles: a
  nonlinear fit practically never ends at exactly 1 (2 of 960 noise-free simulated circles did,
  tools/prf_elliptical_recovery.py). A fitted circle comes back with a finite theta and
  radialDeviation: noise-free with a sigmaRatio a hair above 1 (the median excess 7e-11 with
  levenberg-marquardt, 1e-5 with nelder-mead, 4e-5 with nelder-mead-bnd) and an orientation that
  means nothing; with noise with a sigmaRatio of 1.03-2.4 (white noise of SD 0.5 times the
  signal's) or 1.06-3.3 (1 times; the 5-95 % range of the simulated circles that did not end as
  needles, every size, stimulus and algorithm) and the noise's orientation. **So the theta and
  radialDeviation maps are coloured for circles too: read them, and sigmaRatio itself, only
  where sigmaRatio exceeds the level tools/prf_elliptical_recovery.py gives for circles with the
  stimulus and noise in question** (mask them with sigmaRatio at that level).
  **The other rfTypes keep exactly four overlays with the same values**: rfHalfWidth comes from
  the same hook, whose default is params[2] -- the fit's std pRF.m stores, the same double
  (test_overlay_specs, test_existing_rftypes_keep_their_four_overlays) --; and the driver as it
  was before 'gaussian-elliptical' (test_differential_against_the_source_before, which runs when
  MRPY_PRF_SOURCE_BEFORE names that source's src folder: the old source in a process of its own,
  which checks that it imported that source and that it has no 'gaussian-elliptical'), on copies
  of the same mini session -- 12 voxels of Raw scans 1 and 2 and their concatenation by
  concatTSeries' defaults --, gave the same d, analysis (params and every overlay), messages,
  warnings and saved files but the dates in seventeen runs, the quick prefit unless said: on Raw
  scan 1 'gaussian' with nelder-mead (saved), with levenberg-marquardt (two workers), with
  nelder-mead-bnd (verbose) and with nelder-mead-bnd and the full prefit; 'gaussian-hdr' with
  levenberg-marquardt (one worker, and on 8 voxels two); 'gaussian-css' with nelder-mead;
  'gaussian-diffs' and 'gaussian-divs' (verbose) with levenberg-marquardt; 'gaussian-DoG-CSS'
  prefit only (saved), prefit only with matlab=True (MATLAB's divNorm) and with
  levenberg-marquardt; 'divNorm' with levenberg-marquardt; 'gaussian-css' with
  levenberg-marquardt on 4 voxels (saved) and its Continue (the other 8 voxels, two workers,
  saveAnalysis' Merge into its file); on the concatenation 'gaussian' (saved) and
  'gaussian-DoG-CSS', both with levenberg-marquardt. Not covered there: nelder-mead and
  nelder-mead-bnd for the rfTypes but 'gaussian' ('gaussian-css': nelder-mead only), the prefit
  only and matlab=True but for 'gaussian-DoG-CSS', the full prefit but for 'gaussian', more than
  two workers, a base or ROI restriction. A 1-ulp change in rfHalfWidth or one more warning
  fails it.
* **Messages**, each once per run, at the end of prepare (mlr.warn, as the other warnings of
  prepare: the command window and the GUI's status bar; never from a worker or the install):
  when the run saves, `driver.ELLIPTICAL_SAVE_NOTE`, "(pRF) 'gaussian-elliptical' is mrPyTools'
  own model (pRF_elliptical), which MATLAB's pRFv2 does not have: MATLAB's pRFPlot (a voxel's
  figure) and its Continue cannot use the analysis this run saves (they run pRF_divNorm, its
  prfModel's catch-all, and stop); MATLAB loads it and shows its overlays" -- read from pRFv2's
  and mrTools' code, not run in MATLAB: pRFPlot on a voxel the analysis holds stops in
  pRF_divNorm's getFitParams (params(6) of five); on a voxel it does not hold, and Continue
  (pRF.m:153, pRFFit's first call), divNorm's setParams gives eight parameters and getRFModel an
  empty RF for the unknown rfType, at which the first model response stops; loading (viewSet
  newAnalysis: defaultReconcileParams, newOverlay), pRFPlotROI's circles of rfHalfWidth (the
  equal-area SD) and View/Modify Params (pRFGUI's read-only display) depend on no model. Then --
  last, the one the status bar keeps -- whenever the run fits, with every algorithm (not for a
  prefit-only run, whose fits are circles), `driver.ELLIPTICAL_NOISE_WARNING`, "(pRF)
  'gaussian-elliptical': noise elongates fitted pRFs, with every algorithm. Simulated circles of
  1-2 deg came back with median sigmaRatios of 1.06-3.8 (noise 0.5-1 times the signal, r2
  0.5-0.8), and up to three quarters of the pRFs of 1 deg or less as needles (a minor SD under
  one pixel, a sigmaRatio mostly of 10 to several hundred). Read sigmaRatio, theta and
  radialDeviation only where sigmaRatio exceeds what tools/prf_elliptical_recovery.py gives for
  circles with your stimulus and noise" -- followed by `driver.ELLIPTICAL_FLOOR_SENTENCE`, the
  user's default floor of 2026-12-03: "By default levenberg-marquardt and nelder-mead-bnd keep
  the minor SD at one stimulus pixel or more (the constraint dialog can lower that minimum), so
  that their needles end as ellipses with a minor SD of about one pixel; nelder-mead ignores
  constraints". The
  evidence (tools/prf_elliptical_recovery.py, 10,440 synthetic fits -- run before the floor
  existed: with it, levenberg-marquardt's and nelder-mead-bnd's needles end at one pixel instead
  of below it; the noise inflation stays -- with his stimuli's 0.15-deg
  pixels and pRFGUI's full prefit; synthetic bars in 8 directions, the same in the cardinal
  directions only, one of his bar runs, his concatenation of eight runs): noise-free, needles in
  1 of 1400 levenberg-marquardt fits, 0 of 1320 nelder-mead, 0 of 800 nelder-mead-bnd; with
  noise of 0.5-1 times the signal, circles of 1-2 deg came back with median sigmaRatios from
  1.06 (the concatenation, 2 deg, noise 0.5) to 3.8 (the 8-direction bars, 1 deg, noise 1), and
  needles -- a fitted minor SD under one pixel; their sigmaRatio's median 21, 72 % of them 10 or
  more, 99 % under 500 -- in 7 % (the concatenation) to 45 % (the 8-direction bars) of the fits
  of pRFs of 1 deg or less, up to 76 % for 0.5 deg at noise 1, under levenberg-marquardt and
  nelder-mead alike on the same voxels (577 and 616 of 2560 paired noisy fits; the same voxel a
  needle or not under both in 96 % of the pairs; the median sigmaRatios of 44 of the 80
  conditions within 1 % of each other, the others mostly nelder-mead's larger, where needles
  dominate). On the mini session's 12 real voxels (one wedge-and-ring run) levenberg-marquardt
  and nelder-mead (nelder-mead-bnd not tried) ended nearly every voxel elongated: sigmaRatio
  16-4486 at all 12 with levenberg-marquardt and the quick prefit, 1.6-8620 with nelder-mead;
  1.0-185 and 1.0-7200 with the full prefit. **No
  algorithm is recommended**: the run used to recommend levenberg-marquardt, from the fitting
  core's 84 noise-free fits with the quick prefit on 0.625-deg pixels, where nelder-mead's
  needles go away with the full prefit.
* **Continue and saveAnalysis' Merge**: a continued elliptical analysis fits its new voxels with
  pRF_elliptical, and Merge joins all seven overlays as it joins the four -- saveAnalysis matches
  the overlays by name (their type), and pRFMergeParams' overlay branch knows no names: the new
  run's value where it has one, the file's elsewhere. One analysis never mixes models (the
  checks of "An analysis keeps its model"): continuing a 'gaussian' analysis with rfType
  'gaussian-elliptical', or an elliptical one with 'gaussian', is refused before anything is
  computed, and Merge of another model's analysis into a file holding an elliptical one refuses
  (ModelMismatch), the file unchanged.
* **pRFGUI**: 'gaussian-elliptical' is the rfType popup's last choice, after MATLAB's seven in
  their order (`gui.PORT_ONLY_RF_TYPES`; the default stays 'gaussian'), and the row's help adds a
  sentence (`gui.ELLIPTICAL_HELP`): "gaussian-elliptical (mrPyTools' own: MATLAB's pRFv2 cannot
  fit it, and its pRFPlot and Continue cannot use the analysis) fits an elliptical gaussian with
  Conv_PRF_6's parameterisation (Silson et al. 2018, corrected), in degrees: x, y, rfWidth (the
  std along the minor axis), sigmaRatio (the major std over the minor, at least 1) and theta (the
  major axis' angle counter-clockwise from horizontal, in radians; its overlay in degrees). Noise
  elongates the fits, with every algorithm, and small pRFs (1 deg or less) often end as needles:
  read the shape only where sigmaRatio exceeds what tools/prf_elliptical_recovery.py gives for
  circles with your stimulus." (AFNI's own images agree since 2026-12-04: the AFNI reference
  below; the help still makes no claim about a screen's orientation, which depends on how a
  stimulus dataset is laid out.)
  tests/test_prf_reference.py's dialog-row test compares MATLAB's recorded choices with the
  port's: MATLAB's seven, then this one.
* **pRFPlot**: the title's first line adds the voxel's sigmaRatio and theta (degrees; MATLAB's
  sprintf 'NaN' for a circle), read from their overlays as the four, after rfHalfWidth --
  "[x y z] r^2=... polarAngle=... eccentricity=... rfHalfWidth=... sigmaRatio=1.85 theta=35.20
  gaussian-elliptical [x=... y=...]" --, MATLAB's line unchanged for the other rfTypes; the RF
  panel shows the model's RF, elliptical_rf at the voxel's parameters. For an analysis whose
  model has a shape -- the overlays sigmaRatio and theta among its extra_overlays
  (`prfplot.SHAPE_OVERLAYS`), held by the analysis for the scan -- pRFPlotROI draws each voxel's
  1-SD ellipse at its centre from the voxel's overlays alone, those of the scan pRFPlot was
  called for: semi-axes rfHalfWidth*sqrt(sigmaRatio) along theta and rfHalfWidth/sqrt(sigmaRatio)
  across -- at the install d.params' rfWidth*sigmaRatio and rfWidth (to rounding) --, so that a
  voxel pRFPlot fitted later (one d does not hold, or any voxel with Shift: the new values go
  into the overlays only, d keeps the old fit) shows its new shape; a NaN theta (a circle, or a
  voxel refitted with Shift and an rfType without a shape) gives the circle of rfHalfWidth; at
  plotCircle's points (`prfplot.plot_ellipse`; the area of MATLAB's circle of rfHalfWidth). The
  other rfTypes keep MATLAB's circles; the eccentricity panel plots rfHalfWidth, the equal-area
  SD. A voxel fitted now gets rfHalfWidth and the model's own overlays from the fit's model's
  `overlay_values` (for the model files params[2], MATLAB's fit.std); with Shift and another
  rfType asked, the shape overlays the fit's model does not have get NaN there.

**The AFNI reference (suite afniprf6) -- run by the user on 2026-12-04: the corrected model
agrees, the pre-2018 one is identified.** validation/afni_prf6_check.sh (a POSIX sh script; README.md, "Elliptical pRF: the AFNI
reference") runs AFNI's get_afni_model_PRF_6 (Conv_PRF_6 v1.2) and, where AFNI has it,
get_afni_model_PRF_6_BAD (the pre-2018 model) on a 101 x 101 stimulus for 14 designed parameter
sets (validation/afni_prf6_cases.txt); tests/test_prf_elliptical_afni.py compares AFNI's own
Gaussian images and time courses with the port's. His run (AFNI_26.3.14 'Philip the Arab',
macos_13_ARM_clang, his Mac; validation/reference_afniprf6.nii and .json) proves for the
corrected model: **AFNI's pixel -> (x, y) mapping is the expected one** -- x from the first pixel
index and y from the second, -1 + 2k/(n-1) (model_conv_PRF_6.c's wscale = 2/(nx-1)), inferred
from the circular cases alone (one of 16 candidates fits) --; **every Gaussian image is
elliptical_rf's** at AFNI's parameters converted to that grid, to AFNI's float32 rounding, theta's
sign and the major axis' direction included (the elliptical cases reject theta negated, the
major axis along y at theta 0 and the image transposed); and **every time course is the port's
stimulus product exactly** -- A times the RF summed over each frame's mask over the RF's sum,
demeaned (AFNI's arithmetic as the test transcribes it reproduces 1156 of AFNI's 1162 printed
values exactly and the rest to 1e-6). So 'gaussian-elliptical' computes exactly the ellipse of
Conv_PRF_6 v1.2, the model of Silson et al.'s correction, in AFNI's own (x, y) coordinates of the
stimulus image. Whether AFNI's +y is up or down on a screen depends on how a stimulus dataset is
laid out (model_conv_PRF_6.c's help recommends an LSA dataset, 'keeping L and S as negatives':
then +y would point down on the screen and AFNI's counter-clockwise theta be clockwise in visual
space): a reader comparing Silson et al.'s published angles with the port's (x right, y up)
must check that layout. Two things his first run taught: AFNI 26 prints only '-- have nt = N'
on stdout and the time course on stderr, after its messages, as one line 'result: ...' (the test
and the sidecar's counting read it there since 2026-12-04); and **get_afni_model_PRF_6_BAD
crashed** (exit 139, a segfault) after "** PRF: dset nt = 83, tslen = 144": the pre-2018 program
takes no NT and assumes 144 stimulus frames (AFNI added NT to get_afni_model_PRF_6 alone, 21 Jul
2020). Since the script's version 4 the pre-2018 runs get the 83 designed frames followed by 61
blank ones (exactly 144; the corrected model keeps its 83), and its stand-in programs reproduce
both the crash and AFNI 26's output, so that the permanent self-tests would have caught both.
**The pre-2018 model** (his run of version 4, 2026-12-04 08:29: all 28 runs succeeded; the suite
passes whole, 8 of 8; recorded in the manifest): its convention is the one expected from the v1.2
help -- the ratio along y at theta 0, rotating clockwise, half the cross term -- identified among
eight candidates from AFNI's own images and its time courses (the first 83 of its 144 values, up
to one scale and one offset). So the parameters it reported describe another ellipse than the one
it drew -- what the original 2018 analyses fitted, before Silson et al.'s correction re-ran them
with the fixed code. The ellipses measured from AFNI's images (second moments, in AFNI's units;
the requested sigma is the minor SD):

| case | requested sigma, ratio, theta | v1.2 drew | pre-2018 drew |
|---|---|---|---|
| e_t0 | 0.080, 2.50, 0.0 deg | 0.0800, 2.50, 0.0 deg | 0.0799, 2.50, -90.0 deg |
| e_tp4 | 0.070, 3.00, 45.0 deg | 0.0700, 3.00, 45.0 deg | 0.0793, 1.53, 45.0 deg |
| e_tm4 | 0.070, 3.00, -45.0 deg | 0.0700, 3.00, -45.0 deg | 0.0793, 1.53, -45.0 deg |
| e_t15 | 0.100, 2.00, 85.9 deg | 0.1000, 2.00, 85.9 deg | 0.1000, 1.99, 2.0 deg |
| e_small | 0.025, 1.60, 17.2 deg | 0.0250, 1.60, 17.2 deg | 0.0255, 1.50, 80.6 deg |
| e_oblique | 0.060, 2.00, 68.8 deg | 0.0600, 2.00, 68.8 deg | 0.0622, 1.70, 12.3 deg |
| afni_help | 0.050, 5.00, 22.5 deg | 0.0500, 4.99, 22.5 deg | 0.0526, 2.53, 76.7 deg |

(The large cases, whose Gaussians run off the image, are left out of the moments.) At theta 0 or
90 deg the pre-2018 model only turned the ellipse by 90 deg; elsewhere it also shrank the ratio
(3 at 45 deg drew 1.53) and moved the orientation. Without get_afni_model_PRF_6_BAD (a cmake
build of AFNI may not make it) the sidecar says so and the two tests of the pre-2018 model skip.

### pRF (v2): the port's own HRF option 'GLMsingle library' (2026-12-03)

(The fitting core: `analysis/prf/hrflibrary.py` (new; `data/getcanonicalhrflibrary.tsv`,
`data/GLMsingle_LICENSE.txt`), `fit.py`, `models.py` (`Model.drives`), `lean.py`;
tests/test_prf_hrflibrary.py. The driver, pRFGUI and pRFPlot are the application side's: the
marked place at the end of this subsection.)

**What it is.** MATLAB's pRFv2 has one HRF, its canonical gamma (pRFGUI's timelag, tau,
exponent, optionally a difference of gammas), the same for every voxel; its rfType
'gaussian-hdr' fits the HRF's lag and width per voxel instead. The user's decision of
2026-12-03: an HRF option for every rfType -- `fitParams.hrfType` 'canonical' (pRFv2's, the
default, also when the field is missing: MATLAB's analyses, old scripts) or 'GLMsingle library',
each voxel's HRF chosen from GLMsingle's 20 --, his hypothesis being that choosing from a library
is more efficient and stable than gaussian-hdr's free HRF parameters. Any other hrfType is a
ValueError naming the two values (`hrflibrary.hrf_type`). gaussian-hdr fits its own HRF and
cannot be combined with the library: pRFFit refuses it (ValueError, `fit.LIBRARY_REFUSAL`;
`fit.check_hrf_type(fitTypeParams, model)` lets a driver refuse before computing). MATLAB's
pRFv2 ignores the field (its pRFFit reads only its own).

**The library and its provenance.** GLMsingle (Prince, Charest, Kurzawski, Pyles, Tarr & Kay,
eLife 2022; https://github.com/cvnlab/GLMsingle; BSD 3-Clause, Copyright (c) 2021 Kendrick Kay)
keeps its library as `matlab/utilities/getcanonicalhrflibrary.tsv` (and an identical
`glmsingle/hrf/` copy): 501 rows x 20 columns, each column `spm_hrf(0.1, params)` with
parameters from the Natural Scenes Dataset -- the response to a 0.1-s stimulus sampled at 0.1 s
from 0 to 50 s, written with 5 significant digits (the .m file's "FOR OUR RECORDS" comment);
these responses to a 0.1-s stimulus peak from 2.7 to 5.7 s, in GLMsingle's order
(non-decreasing; the kernels pRF uses, responses to a whole stimulus frame, peak later: below).
The port bundles the file byte for byte (SHA-256
9e7b5c293819dc0d85b0006bc8712459db82d0d2a7695ce7219fde0efb5f0106, `hrflibrary.TSV_SHA256`,
checked when it is read; `.gitattributes` marks `data/` `-text`, so that no checkout converts
its line ends, which the check would refuse) with GLMsingle's license beside it (the BSD notice
must go with every copy) and ships both as package data (pyproject.toml), so a non-editable
install has them.
`hrflibrary.getcanonicalhrflibrary(duration, tr)` is the .m transcribed: duration 0 means 0.1;
each HRF convolved with a boxcar of `max(1, round(duration/0.1))` samples (`conv2`; MATLAB's
round, half away from zero: 0.45 s gives 5 samples where Python's round would give 4; 0.15 s,
1.4999999999999998 samples, gives 1); resampled at `0:tr:(n-1)*0.1` (MATLAB's colon) from the
knots `(0:n-1)*0.1` by `interp1(..., 'pchip')`; each row divided by its maximum. `hrflibrary.pchip`
is a literal port of MATLAB's pchip.m (pchipslopes, pwch, ppval: the interior slopes the weighted
harmonic mean of the secants where they agree in sign, else 0; the non-centred three-point end
slopes with their shape-preserving corrections; Horner on the pp form), with no scipy (the
user's Mac has none). GLMsingle's own Python getcanonicalhrflibrary is not its MATLAB one (it
divides by the library's overall maximum, samples to `ceil(n*0.1)` s and returns float32): the
port follows the MATLAB file. Uncertain: MATLAB's interp1 may compute 'pchip' through
griddedInterpolant, whose order of operations is not public -- the same numbers to rounding is
expected; the MATLAB check below measures it. Against a transcription of the .m written in the
tests from MATLAB's documented algorithm (Fritsch-Carlson slopes as Moler's pchiptx writes them,
the Hermite basis, numpy's convolve for conv2), for durations 0, 0.04, 0.05, 0.15, 0.45 and 1.5
s and TRs 0.1, 0.8, 1, 1.5 and 2 s: within 6.7e-16 (of a peak of 1); each row's maximum exactly
1.

**The kernels at the stimulus' time step, and why.** `hrflibrary.prf_library(dt)` =
`getcanonicalhrflibrary(dt, dt)`, dt the stimulus' time step (pRFFit's `stimDeltaT =
median(diff(stimT))`, at which pRFv2 samples its canonical HRF too). pRFv2 multiplies the RF with
each frame and convolves that series with the HRF sampled at the time step: each frame's product
stands for the stimulus shown during the whole frame, so the matching library response is the
one to a stimulus lasting one time step -- duration dt, not GLMsingle's instantaneous 0.1 s.
(pRFv2's canonical getCanonicalHRF is the gamma's value at the samples, an impulse response;
the library's kernel is its HRF integrated over the frame.) Both are normalised to a peak of 1;
the scale is the regression's either way. At 1.5 s: a boxcar of 15 samples, 35 samples (0 to
51 s; the canonical runs to 25 s); a time step that is not a multiple of 0.1 s gets the nearest
(1.75 s: 1.8 s, the .m's rounding). `hrflibrary.library_hrf(dt, k)` gives kernel k as
getCanonicalHRF gives its HRF (time and hrf rows). **Their peaks**: a response to a stimulus
lasting a whole frame peaks later than GLMsingle's response to 0.1 s -- with frames of 1.5 s
3.4 to 6.5 s after the frame's onset (HRFs 1-20: 3.4, 3.6, 3.7, 3.8, 3.9, 4.0, 4.2, 4.4, 4.6,
4.8, 5.1, 5.3, 5.5, 5.6, 5.9, 6.0, 6.2, 6.4, 6.4, 6.5 s: the 0.1-s responses' peaks plus 0.7-0.8
s; the continuous response, whose pchip has no overshoot), the same at the 7T session's 1.49997
s; as sampled at 1.5 s the largest sample lies at 3.0 s (HRFs 1-3), 4.5 s (4-11), 6.0 s (12-19)
or 7.5 s (20) -- at 1.49997 s 2.99994, 4.49991, 5.99988 and 7.49985 s. (At 1 s: 3.2-6.2 s; at
2 s: 3.7-6.9 s.) hrfIndex keeps GLMsingle's order, which is that of these peaks too
(non-decreasing).

**Where the kernel enters.** Exactly where the canonical HRF does -- `fit._model_time_courses`,
getModelResidual, the lean objective, getModelResponse, dispModelFit: the models do not tell the
two apart (`Model.respond(..., hrf, ...)`) --, so before the nonlinearity for the models that
convolve first (pRF_DoG_CSS: each drive convolved, weighted, summed and powered; pRF_divNorm:
each convolved, then divided) and after it for the others (pRF_gaussian, pRF_css's power,
pRF_diffGaussian, pRF_divGaussian, pRF_elliptical): checked against literal computations
(`test_kernel_before_the_nonlinearity_where_the_model_says`: to 1e-12; the other order differs
by more than 1e-3).

**pRF_divNorm with a kernel that undershoots has poles** (found 2026-12-04, notes/08 "divNorm
with the HRF library"; the port's own rfType 'divNorm-neural' below is the answer the user
chose). pRF_divNorm.m divides the convolved drives, `(gc*conv(p+) + ac)/(gs*conv(p-) + dc) -
ac/dc`. pRFv2's canonical HRF is one gamma, never negative, so its denominator is at least dc;
17 of the library's 20 kernels have an undershoot (down to -0.34 of the peak for HRF 1; HRFs
18-20 none worth the name), as has the canonical difference of gammas (diffOfGamma), so the
convolved surround drive goes below 0 after each stimulation and, the drives being sums over
pixels (hundreds to thousands) against pRF_divNorm's start (surround gain 1, divisive constant
100), the denominator crosses 0 already at the prefit's start: recorded on 0.25-deg pixels by
`test_denominator_with_undershooting_hrfs` (tests/test_prf_divnorm_neural.py) -- below 0 at all
196 quick-grid points with HRF 1, at 100-192 of them with HRFs 2-12, 16 with HRF 13, all 196
with diffOfGamma, at none with the canonical gamma or HRFs 14-20 (with the user's 0.15-deg
pixels HRF 14 too, at 148 of 196). Fits then fail: of the user's 200 V1 voxels divNorm's library
fits ended more than 0.005 below the nested Gaussian's r2 in 117 (the V1 truths run:
levenberg-marquardt, quick prefit); 12 of those 117 fitted again did in 7 (levenberg-marquardt)
and 8 (nelder-mead), none with the canonical gamma (the table in the 'divNorm-neural'
subsection). The poles follow from the undershoot by arithmetic (any HRF that goes negative, the
canonical difference of gammas too); the library is the measured case. Kept as MATLAB's model --
what the user sees matches his MATLAB -- with a warning at the start of such a run
(`driver.DIVNORM_UNDERSHOOT_WARNING`, the application side's).

**The joint prefit** (the user's decision): the prefit grid evaluated with all 20 HRFs --
`fit.prefit_model_responses` computes, for each batch of grid points, the stimulus products
once (`Model.drives`) and the model's respond() with each kernel -- giving 20 x grid points x
frames (`fit.prefit.modelResponse`, 3-D, with `prefit.hrfIndices` 1..20); slab k is bit for bit
the prefit's computation with HRF k (normalised as MATLAB normalises the prefit) before its
rounding to float32. The best (grid point, HRF) pair (`fit.best_prefit_pair`: r against
tSeriesNorm as `best_prefit`, NaN left out, the first of equal values in the order of the HRFs
and then the grid) gives the start -- x, y, rfHalfWidth and the model's initParams(4:end) -- and
the HRF, which the nonlinear fit keeps fixed; pRF_elliptical's shape grid is evaluated with that
HRF. **prefitOnly** returns that pair (the grid point's parameters, `fit.hrfIndex`, r, r2,
bestFitVoxel). **Float32 storage**: the joint prefit is 7623 x 20 x T values -- 66 MB at 108
frames, 0.76 GB at the user's 8-run concatenation of 1,244 frames (1.5 GB as float64; the
canonical prefit, float64 as before, 76 MB) -- held by the driver's workers through one
memory-mapped file. It only picks the start, so it is stored as float32: r is computed with
float32 products (BLAS), whose rounding is at most `(T+2)*u/(1-(T+2)*u)` (u = 2^-24; every
response and tSeriesNorm have norms of at most 1), and every pair within twice that bound of the
largest float32 value is computed again in double -- the choice is the double-precision best of
the stored responses, and a float64 prefit could choose another pair only where the two pairs'
r lie within 2u (1.2e-7) of each other. Measured: on 200 noisy voxels with the full prefit
(8-direction bars, noise 0.5-2 times the signal) float32 and float64 storage chose the same pair
every time; the smallest gap between a voxel's best two pairs was 8.7e-6. Tested also on random
rows with near-ties a float32 ulp apart (`test_float32_storage_and_near_ties`).

**The re-check** (the user's decision): after the fit, in the model's canonical form, the
optimizer's own objective (nelder-mead's -corr on its scaled series, levenberg-marquardt's sum of
squares) is evaluated at the fitted parameters with each of the 20 HRFs -- the lean objective's
values where it has them, the stimulus products computed once and shared (`lean.evaluate_hrfs`:
each value the one its own call gives), getModelResidual's with that HRF elsewhere. The lowest
wins; ties keep the fit's HRF; NaN is never chosen (nelder-mead's -corr is NaN for an HRF whose
model correlates negatively: scaleAndOffset's slope is clipped at 0). Where another HRF wins, the
fit is redone **once** from the fitted parameters with it (its end in the canonical form too, no
second re-check) and the end with the better objective is kept -- in practice the refit's, which
starts below the first end's value; the first end on a tie or a NaN. The outputs (r2, r, the
fields) are getModelResidual's with the final HRF. `optim_info` gets 'hrfIndexPrefit',
'hrfForced', 'hrfRecheckValues' (20 values), 'hrfRefit', 'refit' (that optimizer's
fval/resnorm, exitflag, output, lean), 'hrfRefitKept' and 'hrfIndex'; its 'fval'/'resnorm',
'exitflag', 'output' and 'lean' stay the first optimizer call's; the re-check's evaluations are
counted nowhere (as the shape grid's).

**hrfIndex and the fit's fields.** A library fit returns `fit.hrfIndex` (1-based, a float) --
absent with 'canonical' (its fit struct as before) -- and `fit.canonicalModel`, the voxel's
kernel as MATLAB's canonicalModel is the canonical gamma: MATLAB's fit convolves with
getCanonicalHRF at the stimulus' time step and keeps (and dispModelFit and pRFPlot draw) the same
gamma sampled at the frame period, so the port keeps the response function the fit convolves
with -- to a stimulus lasting one time step -- sampled at the frame period,
`getcanonicalhrflibrary(stimDeltaT, framePeriod)` (`fit._Ctx.library_hrf_shown`;
`hrflibrary.library_hrf(dt, k, tr)`): the fit's own kernel where the time step is the frame
period, the same curve at the frame period's samples where the two differ -- not, there,
getcanonicalhrflibrary(framePeriod, framePeriod), the response to a stimulus as long as a volume
(`test_kernel_shown_at_the_frame_period`: frames of 0.75 s, volumes of 1.5 s). On the 7T session
(a time step of 1.49997 s, frames of 1.5 s) the kernel shown is getcanonicalhrflibrary(1.5, 1.5)
bit for bit, within 1e-4 of the fit's own. getCanonicalHRF's at the frame period otherwise. The
verbose line ends with " hrfIndex=k". pRFFit's `hrfIndex=` (a MATLAB-style argument; None or
NaN: not given; with 'canonical' only those): **getModelResponse** with the library needs it (a
stored voxel's d.hrfIndex: ValueError without) and returns the model with that kernel,
`fit.canonical` that kernel as canonicalModel keeps it and `fit.hrfIndex`; reproduces the fit's
model at its parameters bit for bit (`test_get_model_response_reproduces_the_fit`). A **fit**
given it uses that HRF throughout -- its prefit's slab (a prefit computed without one holds only
that HRF's responses, outside the interrogator), the shape grid, the optimizer -- with no
re-check: a script's or the API's option, as no application path passes hrfIndex to a fit
(pRFPlot's fit now and its Shift refit choose the HRF again, joint prefit and re-check); only
getModelResponse gets a stored voxel's. The **interrogator** computes the joint prefit and keeps
it for its next clicks (those given hrfIndex too); its key holds hrfType (also under
`fit.MATLAB_INTERROGATOR_PREFIT`, which never reuses the other option's prefit); dispModelFit's
title names "GLMsingle library HRF k" and its HRF panel shows that kernel as canonicalModel keeps
it; the re-check's 20 evaluations draw nothing (`fit._Ctx.draw`: with dispFit the objectives are
getModelResidual's, whose figure would otherwise run through HRFs 1-20 before the final one).
Its parameter dialog (the first click, or Shift) answered with a setting pRFFit refuses --
rfType 'gaussian-hdr' with the library -- is refused right after the dialog
(`fit.check_hrf_type`: fit.LIBRARY_REFUSAL) and not kept, so that the next click asks again
instead of raising the same error. A prefit of the other option given to a fit: ValueError.

**The lean objective and its cache.** Each library kernel gets its own constants (the HRF
convolution, junk frames and filtering as matrices) within the fit's fingerprint entry of the
operator's cache, keyed by the library's SHA-256, the index and the kernel's values -- a fit and
its re-check use up to 20 kernels, which never evict one another (CACHE_ENTRIES = 4 fingerprints,
each with all its HRFs: the canonical one too); the fingerprint is computed once per fit. On an
8-run concatenation of 1,244 frames (4 x 168 + 4 x 143) each kernel's matrices take 1.56 MB for
the models that convolve after their nonlinearity and 3.12 MB for pRF_DoG_CSS and pRF_divNorm:
31 and 62 MB per worker for the 20 (per fingerprint; a run fits one). The lean values agree with
getModelResidual's with the same kernel to 2.2e-14 in double, and getModelResidual given the lean
products to 2.0e-14 in single precision (every rfType but gaussian-hdr, both algorithms, a
single scan and a concatenation with junk frames: `test_lean_value_agrees_with_library_hrfs`).

**What stays bit for bit.** With hrfType 'canonical' or absent everything is what it was: a
differential check against the source before (the main session's copy, src_before15), each in a
process of its own, 4,384 results and 42.3 million values -- getModelResidual (full and
justGetModel) and batched model time courses for the eight rfTypes, both objectives, both
precisions, a single scan, a concatenation and one with junk frames, betaEachScan, matlab on and
off; the first calls' prefits (quick and, for every rfType, full), prefitOnly, whole fits with
the three algorithms, the lean objective on and off and matlab on and off (structs, optim_info,
every printed line and warning), getModelResponse -- all equal; the application side's
differential test (seventeen driver runs: tests/test_prf_elliptical_app.py, whose guard now also
accepts a source from before this library) passes against it. Kept as tests:
`test_canonical_defaults_bit_for_bit` (no hrfType, None, '', [], 'canonical': the same prefit,
fits, prefitOnly, getModelResponse, lines and optim_info, no hrfIndex) and
`test_differential_against_the_source_before` (MRPY_PRF_SOURCE_BEFORE; every rfType and
algorithm, the lean objective on and off).

**Recovery and the re-check** (synthetic voxels; 8-direction bars of 33 x 33 pixels of 0.625
deg, 108 frames of 1.5 s; a random library HRF, centre within 7 deg, SD 0.7-4 deg; 40 voxels per
row, 30 for pRF_elliptical; pRFFit's full prefit unless 'quick'; noise as a multiple of the
signal's SD -- r2 about 0.81 at 0.5, 0.53 at 1). Noise-free, the joint prefit chose the true HRF
for every voxel, also off its grid and with the quick prefit, and every fit returned it and the
RF (the core tests: within the optimizer's own tolerances, `test_recovery_noise_free`; no
re-check refitted). With noise:

| algorithm, prefit, noise | prefit's HRF right (+-1) | fit's HRF right (+-1, +-2) | refits (they made it right) | centre error median / 90 % |
|---|---|---|---|---|
| nelder-mead, full, 0.5 | 28 (40) | 29 (40, 40) | 3 (2) | 0.29 / 0.66 deg |
| nelder-mead, full, 1 | 23 (34) | 22 (34, 39) | 1 (0) | 0.67 / 1.20 deg |
| levenberg-marquardt, full, 0.5 | 34 (39) | 35 (39, 40) | 1 (1) | 0.34 / 0.65 deg |
| levenberg-marquardt, full, 1 | 21 (33) | 20 (33, 40) | 3 (1) | 0.57 / 0.97 deg |
| nelder-mead, quick, 0.5 | 28 (40) | 29 (40, 40) | 7 (4) | 0.29 / 0.66 deg |
| levenberg-marquardt, quick, 0.5 | 29 (39) | 34 (39, 40) | 5 (5) | 0.34 / 0.65 deg |
| nelder-mead, gaussian-elliptical, full, 0.5 | 22 (30) | 24 (30, 30) | 2 (2) | 0.27 / 0.68 deg |

The re-check refits rarely after the full prefit (0-8 % of the noisy voxels) and more often after
the quick one (13-18 %), mostly to the true HRF; with noise the HRF is identified to within one
library neighbour (the 20 are close at 1.5 s sampling) in 83-100 % of these voxels. On the speed
runs' voxels below (cardinal bars, 30 voxels) it refitted 1 of 10 good, 1 of 10 weak and 2 of 10
pure-noise voxels -- the last for nothing.

**Against gaussian-hdr and the canonical HRF** (tools/prf_hrf_recovery.py; the user's hypothesis
that the library is "more efficient and stable than allowing each HRF parameter to float
freely"). Synthetic voxels with known circular pRFs (SD 0.5-4 deg, centres at 2-8 deg) and known
HRFs, fitted exactly as pRF Analysis (v2) fits a voxel (FitPool, pRFGUI's defaults, full prefit,
lean objective), three ways on the same voxels: 'gaussian' with the canonical HRF, 'gaussian'
with the library, 'gaussian-hdr'. So that no method wins only because the truth came from its
own family, four kinds of true HRF: random library HRFs; pRFv2 gammas (gaussian-hdr's family:
timelag 0.2-1.8 s, tau 0.4-0.9 s, i.e. time to peak 2.2-6.3 s, FWHM 2.1-4.8 s); SPM double
gammas, the library's own construction (spm_hrf parameter sets that reproduce the 20 library
HRFs within 3.9e-4 of the peak, HRFs 11-20 needing spm_hrf's onset; NSD's own parameters are not
public), each delay and dispersion perturbed by up to +-15 %, the ratio by up to +-30 %, the
onset by +-0.5 s -- in neither family (best library kernel correlation 0.997 in the median,
minimum 0.953; best gamma 0.990, minimum 0.865); and pRFv2's default gamma. Every truth goes
through the model's own code; the noise SD is 0, 0.5 or 1 times the signal's (r2 about 1, 0.8,
0.5), white or AR(1) 0.3. Sandbox run of 2026-12-03/04, 10,530 fits: bars8 with 50 voxels per
condition with levenberg-marquardt (LM) and 30 with nelder-mead (NM), plus his 8-run
concatenation (1,244 frames, read only) at noise 1. (Time to peak, here and below: that of the
kernel the model convolves with -- a gamma's timelag + 5 tau; a library or SPM HRF's response to
one stimulus frame, from its onset, as above: 3.4-6.5 s for the 20 library kernels at 1.5 s, so
that the earliest gamma truths peak up to 1.2 s before any of them.)

- **Efficiency.** Per voxel and worker, canonical / library / gaussian-hdr: bars8 LM 27 / 35 /
  92 ms, NM 57 / 64 / 300 ms; concatenation LM 103 / 128 / 233 ms, NM 266 / 305 / 929 ms. The
  library is 2.6-4.7 times as fast as gaussian-hdr on the bars and 1.8-3.0 times on the
  concatenation, at 1.1-1.3 times the canonical's cost (27/35, 57/64, 103/128, 266/305), plus its joint prefit once per scan (2.9
  against 1.9 s; 17 against 7 s on the concatenation).
- **Stability.** No library or gaussian-hdr fit failed. gaussian-hdr ended the HRF at a timelag
  bound (0 or 3 s) or with an FWHM under 1 s in 30-54 % of the noisy voxels on the bars (36-45 %
  with LM for gamma truths, its own family; 7-17 % on the concatenation), and in 23-32 % of the
  noise-free voxels with library or SPM truths. Its timelag and tau errors were anti-correlated
  (r -0.95 to -0.99): timelag + 5 tau is identified, the parameters singly are not -- even for
  gamma truths at noise 0.5, timelag was off by -1.0 to +1.6 s (10th-90th percentile, LM). The
  bound hits came at true timelags far from the bounds and cost little in the pRF (centre 0.28
  against 0.25 deg). The library's HRF is plausible by construction; with library truth it chose
  the right one of the 20 in 100 / 76 / 43 % of the voxels at noise 0 / 0.5 / 1 (a neighbour in
  100 / 100 / 92 %; 97 % exact on the concatenation).
- **Accuracy.** With noise the library and gaussian-hdr place the centre equally well for every
  kind of truth (sizes 1-4 pooled, noise 0.5, LM: 0.21 against 0.21 deg for library truth, 0.22
  against 0.22 for gamma, 0.23 against 0.24 for SPM; for gamma truths gaussian-hdr is the closer
  in 59-66 % of paired voxels). The library recovers the size better unless the truth is a gamma
  (median absolute error 9.1 against 13.7 % for library truth, 8.5 against 12.2 % for SPM, 10.8
  against 10.8 % for gamma), and the HRF better for library and SPM truths (kernel correlation
  0.99 against 0.95; time to peak off by 0.2 against 0.4-0.5 s), while gaussian-hdr gets a
  gamma's time to peak closer (0.15-0.25 against 0.30-0.35 s). The canonical HRF loses whenever
  the truth is not its own gamma: centre errors 1.5-2 times the library's, 17-35 % of the voxels
  more than 1 deg off (late HRFs), sizes inflated by +210-260 % for 0.5-deg pRFs and +75-115 % at
  1 deg.
- **Uncertain.** The sampling error (30-50 voxels per condition: a median's 95 % CI is about
  +-0.03 deg at noise 0.5); the noise model; whether real HRFs lie inside any of these families;
  gaussian-hdr's start (pRFv2's prefit with the canonical HRF); one seed; sandbox timings.

**Speed and memory** (the sandbox, one thread, OPENBLAS_NUM_THREADS=1; tools/prf_bench.py's
synthetic stimulus: 143 x 192 pixels, 108 frames, full field, bars in the cardinal directions;
pRFGUI's full prefit; 15 voxels -- 12 for pRF_elliptical --, a third good, a third weak, a third
noise; ms per voxel: the prefit's choice, the fit, the re-check and refits):

| rfType, algorithm | canonical | GLMsingle library | gaussian-hdr |
|---|---|---|---|
| gaussian, nelder-mead | 77 (92) | 95 (92) | 365 |
| gaussian, levenberg-marquardt | 33 (38) | 44 (57) | 108 |
| gaussian-elliptical, nelder-mead | 391 | 267 | -- |
| gaussian-elliptical, levenberg-marquardt | 297 | 287 | -- |

(the voxels made with random library HRFs; in brackets made with prf_bench's gamma HRF, like
pRFv2's canonical.) The library costs the per-voxel choice among 20 x 7623 pairs (2.5 ms at 108
frames, 19.6 ms at 1,244, against 0.2 and 2.0 ms), the re-check (about 6 ms at 108 frames: the
20 HRFs' objectives made, one stimulus product, 20 small matrix products) and its refits (2-3 of
these 15 voxels; 4 of 30 in a longer run: 1 good, 1 weak, 2 noise); the fits themselves take
about as many evaluations as the canonical HRF's, more or fewer depending on which HRF the data
were made with (an HRF that does not fit makes the elliptical shape work harder: 391 against 267
ms). gaussian-hdr, which fits its HRF's two parameters, took 2.5-3.8 times as long as the
library (365 against 95 and 108 against 44 ms) and 3.3-4.7 times as long as the canonical HRF;
in the simulation above, with more voxels, 2.6-4.7 times as long as the library on its bars and
1.8-3.0 times on his concatenation. The joint prefit (once per scan): 3.1-3.6 s against 2.2-2.7
s at 108 frames (66 against 6.6 MB); at 1,244 frames (the same stimulus, 143 x 192 pixels) 22.4
s against 7.7 s, 759 MB (float32) against 76 MB, the process' peak RSS 1.23 GB against 0.49 GB
(where it is computed: the first call; the workers map the file). (The simulation's runs, other
stimuli and another load: 2.9 against 1.9 s on its bars of 143 frames, 17 against 7 s on his
concatenation.)

**Memory of a whole-brain run** on his 8-run concatenation (1,244 frames, pRFGUI's full prefit,
20 workers): the joint prefit is 7623 x 20 x 1,244 x 4 B = 0.76 GB -- held twice, as the GUI
process' own copy (its peak RSS ~1.2 GB while computing it, against ~0.5 GB for the canonical
prefit) and as a 0.76-GB .npy file in $TMPDIR that the workers memory-map, whose pages they
share through the file cache (once, not 20 times) --, and each worker keeps the lean constants
of the 20 kernels, 31 MB (62 MB for gaussian-DoG-CSS and divNorm: 1.56 and 3.12 MB a kernel,
"The lean objective and its cache"), 0.6-1.2 GB over 20 workers: roughly 2-2.7 GB on top of a
canonical run while the scan is fitted (the canonical prefit takes 76 MB, the canonical HRF's
constants 1.6-3.1 MB a worker), and 0.76 GB more of $TMPDIR. A pRFPlot click that fits a voxel
now (pRFFit's interrogator) computes its own joint prefit in the GUI process, another 0.76 GB,
kept for the next clicks.

**Open** (for the user): the re-check of voxels without signal costs refits that change nothing
useful (a threshold on r2 before the re-check would avoid them); the joint prefit could be held
far smaller for the models that convolve after their nonlinearity (each pair's response is the
HRF's linear map of the grid point's drive, so r is the drive times the series pushed back
through each kernel: 7623 x T drives and 20 x 7623 norms instead of 20 x 7623 x T responses, the
choice per voxel one matrix product of 7623 x T by T x 20) -- not done: the contract and the
driver's memory-mapped prefit as they are.

#### MATLAB check of the library (validation/hrflib_check.m, suite 'hrflib')

**Run by the user on 2026-12-04 (MATLAB R2025b Update 7): the port is GLMsingle's MATLAB.**
validation/hrflib_check.m records GLMsingle's own getcanonicalhrflibrary (his copy,
~/proj/GLMsingle, commit 1ab54a6) for 119 designed (duration, TR) pairs -- durations 0-4 s incl.
0.25 and 1.25 s, where MATLAB's round and round-half-to-even differ, TRs 0.1-3 s incl. ones that
do not divide 50 s, and (1.5 s, 1.5 s), his stimulus' step --, the stages of three of them, and
MATLAB's interp1 'pchip' on 27 designed vectors (every branch of pchip's slopes and end
corrections, flat steps, sign changes, uneven spacing, 2 and 3 points, queries at knots and
ends); tests/test_prf_hrflibrary_reference.py compares the port with all of it: the library file
is GLMsingle's (its SHA-256), the query times MATLAB's colon, getcanonicalhrflibrary within 0.06
eps of the scale (0.0078 of its derived tolerance, 2(k+3) eps), pchip within 1 eps of the
series' scale (0.125 of its tolerance, 8 eps), the convolution and the stages exact. Recorded in
validation/reference_manifest.json; the comparison passes on his Mac and here.

#### The application side of the HRF option (driver, pRFGUI, pRFPlot)

(2026-12-03: `analysis/prf/gui.py`, `driver.py`, `merge.py`, `plot/prfplot.py`;
tests/test_prf_hrflibrary_app.py, the dialog-row tests of tests/test_prf_reference.py, one GUI
test in tests/test_gui.py.)

* **pRFGUI's row hrfType** (mrPyTools' own: `gui.hrf_type_row`, `gui.PORT_ONLY_FIT_ROWS`): a
  popup of 'canonical' (the default) and 'GLMsingle library' among pRFFit's rows, just before
  the HDR's rows (after dispStimScan, before timelag). Unlike numWorkers it changes what is
  computed: it moves into `params.pRFFit` with MATLAB's rows, the analysis keeps it (in the view
  and in pRF.mat), and the worker processes get it with the rest of fitTypeParams. Its help
  (`gui.HRF_TYPE_HELP`, no '=' in it): "The hemodynamic response function of the model
  (mrPyTools' own row: MATLAB's pRFv2 has only its canonical HRF and ignores this setting).
  canonical: pRFv2's gamma function with the parameters below (timelag, tau, exponent; with
  diffOfGamma minus a second gamma), the same for every voxel. GLMsingle library: each voxel's
  HRF is one of the 20 HRFs of GLMsingle's library (Prince et al. 2022, eLife), derived from the
  Natural Scenes Dataset (Allen et al. 2022, Nature Neuroscience), chosen by the prefit, which is
  evaluated with every HRF, and checked again after the fit (a better HRF at the fitted
  parameters: the fit is redone once with it). The analysis then has the overlay hrfIndex (1 to
  20 in GLMsingle's order, from the earliest-peaking HRF to the latest: as the fit uses them,
  the responses to one frame of the stimulus peak 3.4 to 6.5 s after its onset with frames of
  1.5 s), and timelag, tau, exponent, diffOfGamma and the second gamma's rows are unused. Not
  with rfType gaussian-hdr, which fits its own HRF. MATLAB's pRFPlot and Continue would compute
  such an analysis' voxels with the canonical HRF." (The peaks: the kernels' at the stimulus'
  time step, "The kernels at the stimulus' time step" above -- not GLMsingle's responses to a
  0.1-s stimulus, 2.7 to 5.7 s. The references as GLMsingle's README gives the first -- Prince,
  Charest, Kurzawski, Pyles, Tarr & Kay, eLife 11:e77599 -- and its wiki the second, "the NSD
  data paper": Allen et al., Nature Neuroscience 25:116.) The rows timelag ... stay enabled with
  the library (the help says that they are unused; mrParamsDialog's 'contingent' follows a
  checkbox's 0 or 1, and hrfType is a popup). The read-only display (View/Modify Params)
  shows hrfType in its place -- 'canonical', before timelag, for params without the field
  (MATLAB's analyses, old scripts: they mean the canonical HRF). pRFFitParamsOnly's dialog
  (pRFFit's interrogator, Shift in pRFPlot) has the row too. Like numWorkers, the row departs
  from "same controls and rows". tests/test_prf_reference.py's dialog-row tests compare MATLAB's
  recorded rows -- the main dialog, pRFFitParamsOnly's, the display -- with the port's without
  this row and check its place (right after dispStimScan, right before timelag); MATLAB's params
  have pRFFit's fields without it (`gui.MATLAB_FIT_PARAM_NAMES`; `gui.FIT_PARAM_NAMES` are the
  port's rows).
* **Refused before anything is computed** (prepare, `driver._refuse_hrf_type` --
  fit.check_hrf_type --, before the stimulus is prepared and the constraint dialog asked): rfType
  'gaussian-hdr' with the library, "(pRF) rfType 'gaussian-hdr' fits its own HRF (its timelag and
  tau): it cannot be combined with hrfType 'GLMsingle library' (use hrfType 'canonical', or
  another rfType). Nothing was computed." (fit.LIBRARY_REFUSAL's text), and an hrfType that is
  neither value ("(pRF) hrfType must be 'canonical' or 'GLMsingle library', not 'foo'. Nothing
  was computed."); pRF returns None and installs nothing (mlr.warn: the status bar).
* **What the analysis stores.** A library run's d (each scan's) gets, after MATLAB's fields
  (canonicalModel last), `hrfIndex` -- 1 x voxels in d.params' order, each voxel's library HRF
  (1-based, a whole number from 1 to 20 as a double; NaN where the fit gave nothing) -- and
  `hrfLibrary` (`driver.hrf_library_record`), what reproduces the kernels: `source` 'GLMsingle
  getcanonicalhrflibrary', `sha256` (the bundled file's, `hrflibrary.TSV_SHA256`), `duration` and
  `tr` (both the stimulus' time step, pRFFit's stimDeltaT = median(diff(stimT)): 1.49997 s on the
  7T session's runs), `time` (1 x n, s) and `hrfs` (the 20 kernels, row k hrfIndex k: 20 x 35
  there, 5.6 kB) -- `getcanonicalhrflibrary(duration, tr)` gives them again bit for bit. The
  fits' hrfIndex comes back from the worker processes as a seventh value of each voxel's result
  (`driver._fit_voxels`; a fit with the canonical HRF returns its six values as before).
  canonicalModel (pRF.m's canonical model after each block) is getModelResponse's on the voxel
  found, given that voxel's hrfIndex: its kernel as the fitting core keeps it (the response the
  fit convolves with, sampled at the frame period: "hrfIndex and the fit's fields" above). The
  search (`driver._canonical`) passes over a voxel without a finite hrfIndex -- its fit gave
  nothing, or it is not fitted yet -- without calling pRFFit or saying anything, as the canonical
  HRF's search passes over a voxel whose time series holds a NaN, and stops at the first voxel
  not fitted yet, canonIdx left on it, so that the next block's search starts there (the
  canonical HRF, the same for every voxel, runs on into the later blocks' voxels, reading each
  from the file): canonIdx moves as in a canonical run wherever the voxels that have no fit are
  those with a NaN, with `matlab=True` too (its calls get MATLAB's first-voxel params and the
  HRF of the voxel tried), and where a whole block has no fit the next block's first fitted
  voxel gives the canonical model (`test_canonical_search_with_the_library`). The params keep
  hrfType. A canonical run's d has no new field.
* **The overlay hrfIndex** (`driver.HRF_INDEX_OVERLAY`, `driver.HRF_INDEX_SPEC`): a library
  analysis' overlays are pRF.m's four, the model's own (an elliptical analysis' three) and then
  hrfIndex -- five, or eight for 'gaussian-elliptical' --: range and clip [1 20], MATLAB's
  summer(256) (`driver._summer`, MATLAB's formula: a sequential map no other pRF overlay uses,
  dark green the earliest peak, yellow the latest -- GLMsingle's order, in which the kernels'
  peaks rise: 3.4 to 6.5 s after a frame's onset with frames of 1.5 s), colormapType 'normal',
  interrogator pRFPlot, mergeFunction pRFMergeParams, the four's fields; its values the fits'
  hrfIndex, equal to d.hrfIndex at every voxel of d, NaN elsewhere. Canonical analyses keep their
  four (seven) overlays.
* **Messages.** A library run that saves says once, at the end of prepare (mlr.warn: the status
  bar and command window; never a worker or the install), `driver.LIBRARY_SAVE_NOTE`: "(pRF)
  hrfType 'GLMsingle library' is mrPyTools' own HRF option, which MATLAB's pRFv2 does not have:
  MATLAB's pRFPlot (a voxel's figure) would compute the voxels of the analysis this run saves
  with pRFv2's canonical gamma HRF instead of each voxel's library HRF (d.hrfIndex), and its
  Continue would fit the new voxels with that HRF -- wrong model curves and fits, without an
  error; MATLAB loads the analysis and shows its overlays" -- not for the port's own models
  ('gaussian-elliptical', the port's 'gaussian-DoG-CSS': pRF_elliptical, pRF_DoG_CSS), whose
  own notes say that MATLAB's pRFPlot and Continue cannot use the analysis at all (they stop
  before any HRF); MATLAB's divNorm model of 'gaussian-DoG-CSS' (`matlab=True`) gets it. The
  verbose lines end with " hrfIndex=k" (the fitting core's). Nothing new for the canonical HRF.
* **MATLAB's view of such an analysis** (read from pRFv2's and mrTools' code, not run in MATLAB):
  pRFv2's pRFFit reads neither hrfType nor d.hrfIndex / d.hrfLibrary. Loading the analysis
  (viewSet newAnalysis) shows its five overlays, hrfIndex with its colormap; View/Modify Params
  lists hrfType as one more field; pRFPlotROI depends on no HRF. pRFPlot on a stored voxel
  computes its model with the canonical gamma of the params' timelag, tau and exponent -- a wrong
  curve, the HRF panel "lag: tau:" --, and on a voxel the analysis does not hold fits it with
  that HRF and replaces the four overlays (hrfIndex untouched). Continue fits the new voxels with
  the canonical HRF and pRFv2's pRFMergeParams joins them: the merged d is the new one's, without
  hrfIndex (its params, linearCoords and r joined), while saveAnalysis.m adds the file's hrfIndex
  overlay as it is (an overlay the new analysis lacks), holding the old voxels' values. The
  port's pRFPlot then draws the old voxels with the overlay's hrfIndex and says of the new ones
  that they have none.
* **Continue and saveAnalysis' Merge.** One analysis holds the fits of one HRF setting: a
  continued run (`params.mergeAnalysis`) whose hrfType is not the analysis' -- an analysis
  without hrfType counting as 'canonical' -- is refused before anything is computed, e.g. "(pRF)
  Analysis 'pRFlib' cannot be continued with these settings: its voxels were fitted with hrfType
  'GLMsingle library' and these settings have hrfType 'canonical' -- one analysis holds the fits
  of one HRF setting. Nothing was computed.", as is a run whose view's analysis and file hold
  different settings ("... cannot be continued: its file ... holds fits made with hrfType
  'canonical', the analysis in the view holds fits made with hrfType 'GLMsingle library' -- ...";
  `driver._refuse_other_hrf`, in `_scan_models` after the model checks). pRFGUI's 'Continue
  existing analysis?' continues with the analysis' own params, so only a script or such a
  disagreement meets these. A continued library analysis fits its new voxels with the library.
  pRFMergeParams refuses to join the fits of two HRF settings (`merge.HRFMismatch`, a
  ModelMismatch, which saveAnalysis' Merge says: "(pRFMergeParams) Not merged: the analysis in
  the file holds fits made with hrfType 'canonical', this analysis fits made with hrfType
  'GLMsingle library' -- one analysis cannot hold the fits of two HRF settings. The file is
  unchanged; the new analysis stays in the view (File > Analysis > Save can save it under another
  name)."; `merge.analysis_hrf_type`) and joins d.hrfIndex as it joins params and r -- the new
  voxels', then the file's voxels the new run did not compute, sorted (MATLAB's setdiff); NaN for
  the voxels of a d without one; hrfLibrary the new d's --; saveAnalysis pairs the two hrfIndex
  overlays by name and pRFMergeParams' overlay rule joins them (the new run's value where it has
  one, the file's elsewhere).
* **pRFPlot.** A stored voxel of a library analysis: pRFFit's getModelResponse with its hrfIndex
  -- d.hrfIndex, else the hrfIndex overlay's (a MATLAB-continued analysis' old voxels); with
  neither, "(pRFPlot) Voxel [x y z] of analysis '...' has no hrfIndex (d.hrfIndex, the hrfIndex
  overlay): its fit failed, or it was added by MATLAB's Continue (fitted with the canonical HRF).
  Its model with the GLMsingle library cannot be computed" and no figure -- and the HRF panel
  draws that kernel as the fitting core keeps it (getModelResponse's canonical: the response the
  fit convolved with, sampled at the frame period, as MATLAB's panel samples the canonical gamma)
  titled "HRF k of 20 (GLMsingle)" (`prfplot.HRF_TITLE`) instead of MATLAB's "lag: %0.2f tau:
  %0.2f", which the canonical HRF keeps. A voxel fitted now (pRFFit's interrogator: the joint
  prefit, kept for the next clicks) sets the hrfIndex overlay to the fit's hrfIndex; Shift's
  refit -- whose dialog can change hrfType -- sets it NaN for the canonical HRF, the new index for
  the library; d keeps the old fit. Neither passes hrfIndex to the fit: it chooses the HRF again
  (joint prefit, re-check). A dialog answer pRFFit refuses (rfType 'gaussian-hdr' with the
  library) is refused right after the dialog and not kept: the next click asks again.
* **The joint prefit's memory.** Each scan's first pRFFit call computes the joint prefit in the
  computing thread: 20 x 7623 x frames float32 for pRFGUI's full prefit -- 66 MB at 108 frames,
  0.76 GB at the 8-run concatenation's 1,244 frames (the canonical prefit: 76 MB, float64), a
  peak RSS of ~1.2 GB while it is computed there (the fitting core's measurements above). With
  more than one worker it is written once into the run's temporary folder (Python's tempfile:
  $TMPDIR, else /tmp or the system's) as an .npy file which every worker maps read-only (its
  pages shared through the file cache: once, not once per worker); the GUI process keeps its copy
  for the scan; the folder is removed when the scan's fits end (Cancel and errors too). With the
  workers' lean constants for the 20 kernels (31 MB each, 62 MB for gaussian-DoG-CSS and
  divNorm), a whole-brain library run of the concatenation with 20 workers needs roughly 2-2.7
  GB more memory than a canonical run, and 0.76 GB of the temporary folder; a pRFPlot click that
  fits a voxel now, another 0.76 GB in the GUI process, kept for the next clicks ("Memory of a
  whole-brain run" above).
* **Tests** (tests/test_prf_hrflibrary_app.py, on the mini session: 12 voxels of Raw scan 1 in
  a tmp copy): the row (its place, choices, help, the display, pRFFitParamsOnly); the overlay's
  settings; 'gaussian' with levenberg-marquardt and the quick prefit -- five overlays agreeing
  with the registration, d.hrfIndex equal to the overlay at every voxel and in 1-20, d.hrfLibrary
  reproducing hrflibrary.prf_library at the stimulus' time step, the canonical model the first
  voxel's kernel, one and two workers identical (d, overlays, messages); 'gaussian-elliptical'
  with the library (eight overlays); pRF.mat in the copy holding hrfIndex, hrfLibrary, the
  overlay and hrfType; Continue with two workers merging d.hrfIndex and its overlay; the
  refusals (the other hrfType on Continue both ways, an analysis without hrfType, the view and
  its file disagreeing, saveAnalysis' Merge, gaussian-hdr with the library, an unknown hrfType)
  before the stimulus is prepared; the save note's cases; pRFMergeParams' unit cases; pRFPlot's
  model curve (getModelResponse with the voxel's hrfIndex, bit for bit; not the canonical HRF's;
  d.hrfIndex is the voxel's own fit's HRF: with it the model correlates with the time series as
  d.r says, to 1e-12, with the next HRF it does not), HRF panel (the kernel), the message for a
  voxel without hrfIndex, the fit now and Shift's two settings; and on grid_session's synthetic
  voxels the canonical search (`test_canonical_search_with_the_library`, matlab off and on: the
  first voxels without a fit -- canonIdx and the search's lines as a canonical run's, no
  'failed', no warning -- and a first block without one). The fitting core's tests add the
  kernel shown where the stimulus' time step is not the frame period, the re-check drawing
  nothing in the interrogator, and the interrogator's dialog refused before it is kept
  (tests/test_prf_hrflibrary.py).
* **The canonical HRF unchanged**: `test_differential_canonical_against_the_source_before`
  (MRPY_PRF_SOURCE_BEFORE: the source before the library -- the main session's src_before15;
  the old process checks that it imported that source and that it has no hrflibrary module) runs
  the old driver and pRFPlot in a process of their own and the new ones here, on copies of the
  same mini session (Raw scans 1 and 2), eight runs with the quick prefit: 'gaussian' with
  levenberg-marquardt (no hrfType at all -- MATLAB's analyses, old scripts --, one worker, saved:
  pRF.mat) and with nelder-mead (8 voxels, hrfType 'canonical' as pRFGUI gives it, two workers);
  'gaussian-elliptical' with levenberg-marquardt (4 voxels, 'canonical', saved: pRFell.mat; left
  out against a source without that rfType); 'gaussian-hdr' with nelder-mead-bnd (4 voxels, no
  hrfType); 'gaussian-css' with levenberg-marquardt (4 voxels, 'canonical'); 'divNorm' prefit
  only (no hrfType); 'gaussian-diffs' with levenberg-marquardt on 4 voxels ('canonical', saved:
  pRFdiffs.mat) and its Continue (the other 8 voxels, two workers, saveAnalysis' Merge) -- and
  after each run pRFPlot's figure of one or two stored voxels. The same d, analysis (params and
  every overlay), messages and warnings (the times, process counts and the session's folder
  normalized), figures (titles, traces, images, limits) and saved files, but the dates. Checked
  that it can fail: a d.ver of 2, or a blank added to the HRF panel's title, fails it, and
  pointed at the current source the old process refuses. test_prf_elliptical_app.py's
  differential test (seventeen runs: every rfType of MATLAB's, the three algorithms, the full
  prefit, two workers, matlab=True, a concatenation, a Continue with Merge -- its params now
  carrying hrfType 'canonical', which the old source ignores) passes against the same source.
  Not covered there: nelder-mead and nelder-mead-bnd for every rfType, the full prefit but for
  'gaussian', more than two workers, a base or ROI restriction.

### pRF (v2): the port's own rfType 'divNorm-neural' (2026-12-04)

(The core: `analysis/prf/models.py` `_DivNormNeural` -- model 'pRF_divNormNeural' --, the rfType
lists of `fit.py` and `lean.py`; the application: `gui.py`, `driver.py`, `merge.py`;
tests/test_prf_divnorm_neural.py. The user's decision of 2026-12-04, for the comparison of CSS and
divNorm with the GLMsingle library: notes/08.)

**What it is.** pRFv2's divNorm (models/pRF_divNorm.m, "based on Aqil, Knapen, and Dumoulin,
2021") with the division on the **neural** drives, before the HRF. Per run: p+ and p- are the
centre's and the surround's unnormalised Gaussians (centerWidth and surroundWidth, at x, y) times
each stimulus frame, summed over the pixels -- pRF_divNorm's drives, on its frames
(`zeros(1,nStimFrames)`) --; the neural time course `(gc*p+ + ac)./(gs*p- + dc) - ac/dc` of
these raw drives; then the convolution with the HRF (fitParams' canonical gamma, or with hrfType
'GLMsingle library' the voxel's kernel: the joint prefit and the re-check as for every rfType),
cut to the run's frames as convolveModelResponseWithHRF cuts it; totalJunkedFrames dropped, as
pRF_divNorm.m drops them; then pRFFit's filtering and scaleAndOffset / corr as for every model.
pRF_divNorm.m convolves p+ and p- first and then divides. Everything else is pRF_divNorm.m's:
the parameter names, descriptions and inc/dec, the constraints (x and y within the stimulus
extents; widths, gains and constants at least 0, no maxima; rounded to 0.1 by setFitParams), no
paramMin / paramMax (the constraint dialog shows no limits, as divNorm's), initParams [0 0 4 4 1 1
10 100] (so the prefit grid's points carry divNorm's surround SD 4, gains 1 and constants 10 and
100), the overlays (pRF.m's four, rfHalfWidth = centerWidth; hrfIndex with the library) and the
verbose line. In models.py it is `_DivNorm` with `hrf_first = False` and nothing else changed:
`Model.respond` combines the raw drives, `Model.after` convolves; the lean objective takes the
path of the models that convolve after their nonlinearity (one matrix filter o drop o conv per
run). Two checks of what it is: with a unit-impulse HRF (and a delayed one) 'divNorm-neural' and
'divNorm' give the same time course bit for bit -- they differ only in where the HRF enters --;
at a surround gain of 0 it is the Gaussian's time course times gc/dc (nested: the comparison's
NESTS). There is no MATLAB file.

**Why: the poles of pRF_divNorm.m with the library** (the HRF option's subsection above, "pRF_divNorm
with a kernel that undershoots has poles"). Here the denominator is `gs*p- + dc` of a drive that
is never negative (a stimulus of 0s and 1s times a Gaussian): at least dc, whatever the HRF, while
the surround gain is at least 0 -- positive while dc is above 0: the default constraints (gains
and constants at least 0), which levenberg-marquardt and nelder-mead-bnd keep and plain
nelder-mead ignores (below: its fits can end with gs < 0 or dc <= 0, and then the denominator can
cross 0 here too) -- recorded at the prefit's start for every library kernel and the
joint prefit's 20 x 196 responses all finite (`test_denominator_with_undershooting_hrfs`). The
evidence on 12 of the user's V1 voxels (6 lh, 6 rh, drawn at random among the 117 of 200 whose
divNorm fit ended more than 0.005 below the nested Gaussian's r2 in the V1 truths run --
levenberg-marquardt, quick prefit, the library; read only; notes/08):

| divNorm fitted with | below the Gaussian's r2 by > 0.005 | median r2 difference |
|---|---|---|
| canonical HRF, nelder-mead, full prefit (pRFGUI's defaults: MATLAB's setting) | 0 of 12 | +0.004 |
| canonical HRF, levenberg-marquardt, full prefit | 0 of 12 | +0.004 |
| canonical HRF, levenberg-marquardt, quick prefit | 0 of 12 | +0.004 |
| GLMsingle library, levenberg-marquardt, quick prefit | 7 of 12 | -0.154 |
| GLMsingle library, nelder-mead, quick prefit | 8 of 12 | -0.130 |
| GLMsingle library, levenberg-marquardt, quick prefit, the division before the HRF | 0 of 12 | +0.006 |

The last row is this model (a scratch run then, monkeypatching divNorm's `hrf_first`): its
library fits of the 12 voxels all reached the Gaussian's r2 or more, chose the Gaussian's HRF in
9 of 12 (a neighbouring one in the other 3) and came within -0.004 to +0.018 of CSS's r2
(in-sample). With divNorm-neural the comparison with CSS -- whose exponent also acts before the
HRF -- is like for like.

**Aqil, Knapen & Dumoulin's order, prfpy's.** Their DN model (PNAS 118:e2108713118), fitted with
prfpy's Norm_Iso2DGaussianModel, computes the neural time course from the stimulus through the two
Gaussians and convolves it with the HRF (its return_prediction's prf_amplitude, srf_amplitude,
srf_size, neural_baseline and surround_baseline are gc, gs, surroundWidth, ac and dc here). The
port takes the order, and keeps pRFv2's units and steps: the drives are sums over the stimulus
pixels (prfpy's stimulus_through_prf takes the pixel size, dx, and works in other units, so gains
and constants do not carry over between the two programs), the convolution is pRFv2's (conv, the
first n samples: no padding of the time course's start), the amplitude and offset are
scaleAndOffset's (prfpy fits a BOLD baseline and the amplitude as parameters) and the HRF,
prefit, optimizers and filtering are pRFv2's. tests/test_prf_divnorm_neural.py checks the model
time course against a literal transcription of that order (the division of the drives, numpy's
convolve cut to n, the junk frames, applyConcatFiltering) to 1e-12 of its scale, for the canonical
HRF and library kernels, single and double precision, a single scan and a concatenation with
junk frames -- and that pRF_divNorm.m's order differs from it by more than 1e-3.

**Identified parameters** (as divNorm's): `(gc*p + ac)/(gs*q + dc) - ac/dc = (gc/dc) * ((p +
ac/gc)/((gs/dc)*q + 1) - ac/gc)`, and scaleAndOffset absorbs the factor gc/dc and the constant: the
time course depends on x, y, the two widths, gs/dc and ac/gc -- 6 identified parameters, not 8
(what an information criterion must count) --, and the raw gains and constants move freely
along the two other directions (the noise-free recovery test checks the six: x, y and the widths
within 1e-4 deg, gs/dc and ac/gc within 1e-4 of theirs, r2 = 1 to 1e-9 -- the raw gains and
constants it ends with need not be the truth's: e.g. 1.39, 1.40, 6.97 and 70.0 for the truth's
1, 2, 5 and 100).

**Only the saved rfType names it.** Its parameter names are divNorm's eight, so neither names nor
a count tell the two apart: `models.model_from_params` gives pRF_divNormNeural for rfType
'divNorm-neural' alone (it is no other rfType's candidate), never from names or a count (a
'gaussian-DoG-CSS' analysis with eight parameters stays MATLAB's pRF_divNorm); `analysis_model`,
pRFFit's getModelResponse without paramsInfo, the driver's Continue, saveAnalysis' Merge and pRFPlot
go by the analysis' rfType. A 'divNorm' and a 'divNorm-neural' analysis are two models: Continue
refuses before computing ("cannot be continued with these settings: its voxels were fitted with
pRF_divNorm.m (rfType 'divNorm') and rfType 'divNorm-neural' fits pRF_divNormNeural.m"), and
pRFMergeParams' ModelMismatch adds "('divNorm' and mrPyTools' 'divNorm-neural' have the same
parameters, but 'divNorm' convolves the drives with the HRF before it divides them and
'divNorm-neural' after: two models.)".

**The algorithm: nelder-mead lets the denominator go to 0 or below.** Under the default
constraints (gains and constants >= 0), which levenberg-marquardt and nelder-mead-bnd honour, the
denominator of either divNorm is at least dc (divNorm's only with an HRF that does not
undershoot). pRFv2's nelder-mead -- pRFGUI's default algorithm -- ignores constraints, as
MATLAB's. Measured (2026-12-04, scratch scripts): synthetic voxels on bars in 8 directions over
192 x 108 pixels of 0.15 deg (the user's pixel size), 108 frames; truths either circular Gaussians
(0.6-2 deg at 1.5-6 deg eccentricity, as his V1) or divNorm-neural voxels (gs*max(p-)/dc = 2,
ac/gc half the centre's peak drive), noise 1.2 times the model's SD (r2 about 0.45; his V1
Gaussian median 0.41); fitted with the quick prefit (library) or the full prefit (canonical):

| fitted with | truths | fits | gs < 0 | dc <= 0 | denominator <= 0 somewhere |
|---|---|---|---|---|---|
| divNorm, canonical, nelder-mead | Gaussian | 80 | 20 | 0 | 0 |
| divNorm-neural, canonical, nelder-mead | Gaussian | 80 | 4 | 2 | 2 |
| divNorm-neural, library, nelder-mead | Gaussian | 80 | 2 | 3 | 3 |
| divNorm, library, nelder-mead | Gaussian | 40 | 10 | 1 | 14 |
| divNorm and divNorm-neural, canonical; divNorm-neural, library; nelder-mead | divNorm-neural | 120 | 0 | 0 | 0 |
| divNorm-neural (canonical, library) and divNorm (canonical), levenberg-marquardt; divNorm-neural, canonical, nelder-mead-bnd | Gaussian | 160 | 0 | 0 | 0 |

(divNorm's 20 negative surround gains left its denominator above 0.22 dc here, but nothing keeps
it there; a negative dc makes the denominator cross 0 where p- is small -- a pole at the edges of
each stimulation; 15-21 of 80 nelder-mead fits ended at MaxFunEvals.) So pRFGUI's rfType help
recommends levenberg-marquardt or nelder-mead-bnd for both divNorm types. No refusal and no
switch: the algorithm is the user's choice, as in MATLAB.

**What MATLAB does with such an analysis** (read from pRFv2's code, not run in MATLAB): pRFFit
does not know the rfType -- prfModel's catch-all runs pRF_divNorm, whose getFitParams reads the
eight parameters, and getRFModel makes no RF for an rfType outside its list (`rfModel = []` with an
"Unknown rfType" header) --, so pRFPlot on a voxel the analysis holds (getModelResponse) or not
(the interrogator's fit) and Continue (pRF.m:153, pRFFit's first call) stop at pRF_divNorm's first
stimulus product (`sum(sum(rfModel.*stim.im(:,:,frameNum)))` with an empty rfModel). Were the
rfType added to getRFModel's list, MATLAB would compute pRF_divNorm -- the HRF before the
division, another model -- from these parameters without an error. Loading the analysis, its
overlays, pRFPlotROI's circles and View/Modify Params depend on no model. A run that saves says
once, at the end of prepare (`driver.DIVNORM_NEURAL_SAVE_NOTE`): "(pRF) 'divNorm-neural' is
mrPyTools' own model (pRF_divNormNeural: divNorm with the division before the HRF), which MATLAB's
pRFv2 does not have: MATLAB's pRFPlot (a voxel's figure) and its Continue cannot use the analysis
this run saves (they run pRF_divNorm, its prfModel's catch-all, with no RF for an rfType it does
not know, and stop); MATLAB loads it and shows its overlays" -- and, with the library, not the
library's note (which says less).

**The application.** pRFGUI's rfType popup: its last choice, after 'gaussian-elliptical'
(`gui.PORT_ONLY_RF_TYPES`); the row's help ends with `gui.DIVNORM_NEURAL_HELP`: "divNorm-neural
(mrPyTools' own: MATLAB's pRFv2 cannot fit it, and its pRFPlot and Continue cannot use the
analysis) is divNorm with the division on the neural drives before the HRF, the order of Aqil,
Knapen and Dumoulin (2021) and prfpy, so that its denominator stays positive with any HRF while
the surround gain is at least 0 and the divisive constant above 0 (levenberg-marquardt and
nelder-mead-bnd keep them from going below 0). divNorm convolves the centre and surround drives
with the HRF first: with an HRF that undershoots (hrfType GLMsingle library, or diffOfGamma) its
denominator can cross zero, which follows from the undershoot, and its fits can fail (measured
with the GLMsingle library). nelder-mead ignores the constraints and in simulations drove the
surround gain or the divisive constant of both divNorm types below zero: fit them with
levenberg-marquardt or nelder-mead-bnd."
The driver: pRF.m's four overlays (and hrfIndex), d as divNorm's (eight parameters with divNorm's
names; hrfIndex and hrfLibrary with the library), the worker processes told the rfType with the
rest of fitTypeParams (it alone names the model); pRFPlot: the voxel's model from the registry
(pRF_divNormNeural; the r2 of its curve is the stored r2, bit for bit), MATLAB's title with
rfType divNorm-neural; tools/prf_v1_truths.py fits it as 'divNorm-neural' (nesting the
Gaussian).

**pRFv2's divNorm with an HRF that undershoots: a warning.** A run whose model is pRF_divNorm --
rfType 'divNorm'; 'gaussian-DoG-CSS' with `matlab=True` or `models.DOG_CSS_MODEL = 'pRF_divNorm'`;
the continuation of an analysis MATLAB made with either -- says once, last at the end of prepare
(before anything is computed; prefit-only runs too), when its HRF undershoots
(`driver.hrf_undershoot`: hrfType 'GLMsingle library'; or the canonical HRF with diffOfGamma whose
getCanonicalHRF, sampled every 0.1 s, goes below 0 -- amplitudeRatio > 0 with pRFGUI's second
gamma, never with amplitudeRatio <= 0; pRFv2's single gamma never) `driver.DIVNORM_UNDERSHOOT_WARNING`:
"(pRF) <rfType 'divNorm' (pRFv2's pRF_divNorm) | pRFv2's pRF_divNorm -- the model this run fits
for rfType 'gaussian-DoG-CSS', as MATLAB's pRFv2 does --> convolves the centre's and the
surround's drives with the HRF and then divides, (gc*conv(p+) + ac)/(gs*conv(p-) + dc) - ac/dc,
and <with hrfType 'GLMsingle library' a voxel's HRF can undershoot (17 of the library's 20 do) |
the canonical HRF with diffOfGamma (minus a second gamma) undershoots, by 0.xx of its peak>: the
convolved surround drive goes below 0 after each stimulation, so the denominator can cross 0 --
the model has poles there wherever gs times that undershoot exceeds dc, which follows from the
undershoot itself -- and its fits can fail (measured with the GLMsingle library: of 200 V1 voxels
of a 7T retinotopy session 117 ended more than 0.005 below the nested Gaussian's r2 with
levenberg-marquardt and the quick prefit; 12 of them fitted again did in 7 with
levenberg-marquardt and 8 with nelder-mead, with pRFv2's canonical gamma in none). mrPyTools' own
rfType 'divNorm-neural' divides the drives before the HRF (the order of Aqil, Knapen & Dumoulin
2021 and prfpy): its denominator stays positive with any HRF while the surround gain is at least
0 and the divisive constant above 0 (levenberg-marquardt and nelder-mead-bnd keep them from going
below 0)" -- naming what is fitted (`driver.divnorm_model_text`: a 'gaussian-DoG-CSS' run, with
matlab=True or continuing a MATLAB analysis, is not called rfType 'divNorm'), the diffOfGamma
case's evidence the library's (its poles follow by the same arithmetic). The run goes on:
MATLAB's model, as MATLAB computes it. (Before 2026-12-04's review fixes the text said "7 to 8 of
12 V1 voxels ended below the nested Gaussian's r2" -- 12 voxels re-checked among the 117 of 200
that had failed --, an unconditional "stays positive with any HRF", and "rfType 'divNorm'" for a
'gaussian-DoG-CSS' run.)

**Tests** (tests/test_prf_divnorm_neural.py; ~25 s, the application's on the mini session cut
from the 7T retinotopy session): the registry (the rfType list, the dispatch also with
matlab=True, divNorm's parameters exactly, never inferred from names or counts, analysis_model,
an explicit model checked, getModelResponse without paramsInfo); the time course against prfpy's
order written out (both HRF types, both precisions, junk frames, filters); the unit-impulse HRF
(both divNorms bit for bit equal, through getModelResidual and get_model_response); surround gain
0 = the Gaussian times gc/dc; the lean objective as tests/test_prf_lean.py requires (96 cases,
639 of 672 evaluations lean, largest differences 1.6e-14) and with library kernels (140 of 144);
the denominator record above; a noise-free voxel recovered by levenberg-marquardt (both HRF types:
r2 = 1 to 1e-9, the six identified quantities within 1e-4; the voxel fitted as divNorm does not
reach r2 = 1); the driver's FitPool with 2 worker processes equal to the in-process fits, bit for
bit; pRFGUI's list and help; `hrf_undershoot`; the run's messages in every case above; an analysis
with the library (overlays, d, the file, pRFPlot's curve: its r2 the stored one bit for bit,
divNorm's curve another); Continue and Merge between 'divNorm' and 'divNorm-neural' refused both
ways, the files unchanged, and a divNorm-neural analysis continued and merged. Changed
expectations of existing tests: the rfType lists (tests/test_prf_elliptical.py,
test_prf_elliptical_app.py, test_prf_gui_logic.py, test_prf_reference.py, test_gui.py),
tests/test_prf_crossval.py's truths and its every-rfType case list (the cross-validation now also
runs 'divNorm-neural', both HRF types), tests/test_prf_hrflibrary_app.py's library note test (the
poles' warning after the library note for 'divNorm' and MATLAB's 'gaussian-DoG-CSS').

**The existing rfTypes unchanged** (checked against the source before this work, 2026-12-04):
tests/test_prf_hrflibrary.py's `test_differential_against_the_source_before` (the fitting core:
every one of the eight existing rfTypes, the three algorithms, the lean objective on and off --
the first call's prefit and paramsInfo, a fit's struct, optim_info and printed lines,
getModelResponse, getModelResidual around the fit) passes, bit for bit; and a driver-level check
(a scratch script, the old and the new source each in its own process on copies of the mini
session: `driver.pRF` for each of the eight rfTypes x both hrfTypes x the three algorithms -- 45
runs, gaussian-hdr with the canonical HRF only, 3 voxels each, the quick prefit, one or two
workers) gave the same d (params, r, r2, linearCoords, hrfIndex), overlays and messages -- 4,230
values bit for bit -- but for the one intended difference: the poles' warning in the three runs
of 'divNorm' with the library. (test_prf_elliptical_app.py's and test_prf_hrflibrary_app.py's
driver-level differential tests require a source from before the elliptical model or the
library, and refuse this one.)

### pRF (v2): the port's own option nestedStart (2026-12-04)

(The core: `models.py` -- `Model.nests_gaussian`, `Model.nested_params`, `nested_point`,
`gaussian_frames`, `nests_gaussian_in` --, `fit.py` -- pRFFit's ``nested``, `nested_start_setting`,
`nested_start_wanted`, `nested_start_applies`, `nested_fit_type_params`, `nested_params_info` --;
the application: `gui.py` (the row), `driver.py`, `merge.py`, `crossval.py`;
tests/test_prf_nested_start.py. The user's decision of 2026-12-04, notes/08.)

**What it is.** A model that contains the circular Gaussian as a special case can end its fit in
a local optimum below that Gaussian: in the model-recovery simulation (notes/08) divNorm-neural's
training fits ended below the nested Gaussian in 33, 29 and 12 of 400 folds (Gaussian, CSS and
divNorm-neural truths; quick prefit), fewer but some with the full prefit, and re-analysed with
each such fold given the Gaussian's fit the per-run test's power rose from 31 % to 98 %. The
user's decision (verbatim from the question he answered): "A port-only pRFGUI option: models that
contain the Gaussian are also fitted from the Gaussian's point (divNorm-neural at surround gain 0,
CSS at exponent 1) and the better fit is kept. On by default for divNorm-neural, off by default
for MATLAB's models (CSS still matches MATLAB unless checked). The comparison runs both models
with it on." So pRFFit, given the voxel's Gaussian fit, fits the model from its usual start (the
prefit's point, the start candidates) **and** from the model's nested point at the Gaussian's
fitted parameters, and keeps the end with the lower objective; MATLAB's pRFv2 has no such thing
(and ignores the field).

**The option** -- pRFGUI's row `nestedStart` (mrPyTools' own, right after quickPrefit;
`gui.nested_start_row`, `gui.PORT_ONLY_FIT_ROWS` = ('nestedStart', 'hrfType')): a popup of
'auto' (the default, also what params without the field mean: `fit.nested_start_setting`), 'on'
and 'off'. 'auto' is on for 'divNorm-neural' (`fit.NESTED_AUTO_RF_TYPES`) with an algorithm that
honours the constraints -- levenberg-marquardt or nelder-mead-bnd (`fit.ALGORITHMS_WITH_CONSTRAINTS`;
a missing algorithm is setFitParams' default nelder-mead-bnd) -- and off with plain nelder-mead
(`fit.nested_auto_declined`; the run says why: "Nelder-mead and the bound" below), and off for
every other rfType -- MATLAB's seven and 'gaussian-elliptical', whose numbers do not change --;
never for prefitOnly (no nonlinear fit: `fit.nested_start_wanted`). 'on' is on with any
algorithm, with nelder-mead and a nested point on a bound with a warning. Like hrfType it moves
into `params.pRFFit` and the analysis keeps it (MATLAB ignores it); the read-only display shows it
('auto' for params without it); pRFFitParamsOnly's dialog does not: **pRFFit's interrogator and
pRFPlot's fit of a voxel the analysis does not hold fit from the usual start only** (pRFFit does
not fit the Gaussian itself: the callers -- the driver, crossval -- supply it; open: the
interrogator could, with a second kept prefit). Its help (`gui.NESTED_START_HELP`, no '='): what
it does, which models and at which point, that the Gaussian takes the model's HRF and that with
the library both fits are re-checked before they are compared, its cost, nelder-mead's walk off
a bound (the run warns), why (notes/08), that 'auto' is on for divNorm-neural with
levenberg-marquardt or nelder-mead-bnd only and fits MATLAB's models as MATLAB fits them, and
where it is not used. Any other value -- a script's -- is refused before anything is computed
("(pRF) nestedStart must be 'auto', 'on' or 'off', not 'maybe'. Nothing was computed.");
crossval's prepare_cv raises the same ValueError.

**Nelder-mead and the bound** (the review of 2026-12-04, verified): at the nested point
divNorm-neural's surround gain is 0, its minimum (as gaussian-diffs', gaussian-divs' and
divNorm's: `driver.NESTED_BOUND_TEXT`), where its usual start has 1. Plain nelder-mead -- pRFGUI's
default algorithm -- ignores the constraints: from the bound its simplex walks into negative
surround gains as often as not, and the comparison keeps that end where it fits better. On 30
noisy Gaussian voxels (the test bars, centres within +-7 deg, SD 0.6-3 deg, noise 0.6-1.5 times
the signal's SD) the kept fits had a negative surround gain in 10-14 with the nested start against
1-4 without (the reviewer's three settings: canonical HRF and quick prefit, the library, the full
prefit; this session's rerun, canonical and quick: 11 against 6), a divisive constant of 0 or less
-- a pole -- in 2-4 against 1-4, kept nested ends with normalisation strengths of -13.6 and -6.5
(poles) among them; levenberg-marquardt and nelder-mead-bnd in none. So 'auto' is on for
divNorm-neural only with an algorithm that keeps the constraints, and with plain nelder-mead
the run says once, at the end of prepare (`driver.NESTED_AUTO_OFF_NOTE`): "(pRF) nestedStart
'auto' leaves the nested start off for rfType 'divNorm-neural' with nelder-mead, which ignores
the bound the nested point sits on (surround gain 0, its minimum) and from there walks into
negative surround gains: use levenberg-marquardt or nelder-mead-bnd for the divNorm types, as the
rfType help recommends, and 'auto' fits from the nested start too". 'on' with nelder-mead stays
allowed (the algorithm is the user's choice); where a scan's nested point lies on such a bound the
run warns after the nested start's note (`driver.NESTED_NELDER_MEAD_WARNING`): "(pRF) The nested
start with nelder-mead: nelder-mead ignores the bound the nested point sits on (surround gain 0,
its minimum), so its fits from there can walk into negative surround gains -- for the divisive
models a denominator that crosses zero; levenberg-marquardt and nelder-mead-bnd keep the
constraints (the rfType help recommends them for the divNorm types)". (Not for gaussian-css's
exponent 1 or gaussian-hdr's HRF, which lie inside the constraints; not for pRF_elliptical's
sigmaRatio 1, whose canonical form makes a sigmaRatio below 1 the same ellipse; not for
pRF_DoG_CSS, whose usual start has its surround amplitude at 0 already.)
`test_nelder_mead_from_the_nested_point` documents it (the kept fit still at least the
Gaussian's; surround gains and constants off their bounds), `test_driver_messages` the messages.
A continued run whose 'auto' would be refused against an analysis fitted with the nested start
under the earlier rule says so ("(nestedStart 'auto', which leaves it off for rfType
'divNorm-neural' with nelder-mead)").

**The nested points** (`Model.nested_params`; `models.nested_point` takes the Gaussian's x, y and
|rfWidth| -- its RF depends on the width's square: nelder-mead's negative widths are the same RF
-- and the model's own start values, its initParams, for the parameters that do not matter
there):

| rfType (model) | nested point | equal to pRF_gaussian's time course (up to scale and offset) |
|---|---|---|
| gaussian-hdr (pRF_gaussianhdr) | timelag, tau (and with diffOfGamma amplitudeRatio, timelag2, tau2) at their start values: fitParams' canonical HRF | bit for bit |
| gaussian-css (pRF_css) | css 1 (``power(x, 1)`` is x) | bit for bit |
| gaussian-diffs (pRF_diffGaussian) | surroundGain 0; surroundRatio 2, centerGain 1 (None for a start centre gain <= 0) | bit for bit |
| gaussian-divs (pRF_divGaussian) | surroundGain 0 (``rPlus./(1 + 0*rMinus)``); surroundRatio 2 | bit for bit |
| gaussian-DoG-CSS (pRF_DoG_CSS) | surroundAmplitude 0, exponent 1 (the sign-preserving power and the file's: an exponent of 1 is an integer); surroundWidth 4, centerAmplitude 1 (None for <= 0) -- its start values are B2 0 and exponent 1 already: its prefit is the Gaussian's | bit for bit |
| divNorm (pRF_divNorm; also 'gaussian-DoG-CSS' with matlab=True) | surroundAmplitude 0; surroundWidth 4, centerAmplitude 1, actConst 10, divConst 100 (None for a start gc or dc <= 0) | to rounding: ``(gc*p+ + ac)/dc - ac/dc`` is ``(gc/dc)*p+`` to rounding; within 1.1e-15 of the scale on a single scan, 3.9e-14 with a concatenation's filtering |
| divNorm-neural (pRF_divNormNeural) | as divNorm's (the division before the HRF, linear at gs 0) | to rounding: within 1.4e-15 / 2.0e-14 |
| gaussian-elliptical (pRF_elliptical) | sigmaRatio 1, theta 0 (makeRFGaussian bit for bit) | bit for bit |
| gaussian (pRF_gaussian) | none: it is the Gaussian (`Model.nests_gaussian` False; 'on' does nothing for it, said) | -- |

Verified through pRFFit's getModelResponse (each model scaled to the same series as the Gaussian
at its parameters: equal scaled responses mean equal time courses up to scale and offset), for a
single scan and a two-run concatenation with a hipass filter and a projection, nelder-mead's
single and levenberg-marquardt's double stimulus products, the canonical HRF and library kernels
(gaussian-hdr: canonical only; the library is refused for it), random Gaussian parameters
(`test_nested_point_is_the_gaussian`). **gaussian-hdr has a nested point although the brief that
started this expected none** ("fitted HRF"): at its start values its HRF is fitParams' canonical
gamma, the HRF the Gaussian is fitted with, and the time courses agree bit for bit -- so it
contains the Gaussian (off under 'auto', as every MATLAB model). **Frames**: a model contains the
Gaussian only where it computes the Gaussian's frames (`models.gaussian_frames`; pRF_gaussianhdr
/ DoG_CSS allocate the run's frames). By default every model drops the run's
totalJunkedFrames(i) (since 2026-12-08: "The junk frames the models drop" above), so junk frames
take no nested point away. With matlab=True each file's own rule: pRF_gaussian drops no junk
frames (its line is commented out) while pRF_css / diffGaussian / divGaussian drop a
concatenation's junkFrames(i) and pRF_DoG_CSS / divNorm / gaussianhdr totalJunkedFrames(i); with
junk frames (or a scan's own junk frames the voxels' calls add to totalJunkedFrames:
`fit.voxel_concat_info`) those models have no nested point there -- 'gaussian-elliptical' still
has --, and the run says so for 'on'. (The user's sessions have none: his concatenation's
junkFrames and totalJunkedFrames are 0.)

**Constraints.** The Gaussian is fitted within the model's own constraints on x, y and the width
(`fit.nested_params_info`: the model's paramsInfo's first three -- every model's first three
are x, y and a width; with the default constraints pRF_gaussian's own, but for
pRF_elliptical's one-pixel floor; no second constraint dialog), so its point lies inside them; the
other values are inside the default constraints too, **on a bound** for the surround gains of
gaussian-diffs, gaussian-divs and the divNorms (0, their minimum), DoG-CSS's surroundAmplitude (0,
its maximum) and the elliptical sigmaRatio (1, its minimum) -- the nested point is exactly the
Gaussian only there. levenberg-marquardt (lsqnonlin's trust-region-reflective as ported) starts
on a bound as anywhere feasible -- it replaces only an infeasible start --: a component on its
bound whose gradient points into the box is scaled by 1 (definev's unbounded side), so the steps
move it off the bound, and its finite-difference step is taken into the box; where the gradient
points out it stays (the constrained optimum along it). nelder-mead-bnd's transformation (lb +
z^2) is flat at a bound and fminsearch's initial simplex moves a zero coordinate by 0.00025
(6.25e-8 in the parameter): from the nested point it refines x, y and the width but explores the
surround little -- it keeps the fit at or above the Gaussian, levenberg-marquardt explores from
there. (Moving the point inside by a small amount would not help -- the simplex then spans ~10 %
of a small value -- and by a large one it would no longer be the Gaussian.) Plain nelder-mead has
no constraints: "Nelder-mead and the bound" above. A nested point beyond a bound of an algorithm
with constraints -- only where the user's constraint dialog excludes a value of it, e.g. css >=
1.5 -- is moved onto the bound (the least move into the box); optim_info 'nestedStartClipped' says
where that changes the nested time course (`fit._same_time_course`: the model's time courses at
the two points, each centred and divided by its norm, more than 1e-9 apart): it is then no longer
the Gaussian. A move that does not change it is none: pRF_elliptical's theta at sigmaRatio 1 (a
range of theta that excludes 0), a surround ratio or width at surround gain 0 (gaussian-divs'
minimum 3 above its start value 2), a gain or constant that only scales the time course (the
divNorms' gc, ac, dc at gs 0). (Before 2026-12-04's review fixes any move was flagged.)
pRF_elliptical's nested fit starts at the best of the nested point and the shape grid made around
it (`Model.start_candidates`, as the usual start's), the point itself first (taken on a tie), so
its start is never worse than the Gaussian.

**The Gaussian** (`fit.nested_fit_type_params(fitTypeParams, model)`; the review of 2026-12-04):
(1) **its HRF is the model's.** fitParams' canonicalFunction / canonicalParams -- a script's:
MATLAB's mlrRunPRF.m sets 'rmHrfTwoGammas' -- are read by pRF_gaussian (getFitParams passes them
to getCanonicalHRF) and by the port's pRF_elliptical, which inherits it, but by no other model
file, whose HRF stays the gamma of timelag, tau and exponent. Copied into the Gaussian's
fitTypeParams they made the Gaussian another model's: at its nested point gaussian-css's and
divNorm-neural's time courses differed from that Gaussian's by 39 % of their scale (measured; the
review: 37 %) while `nested_start_applies` said yes. They are dropped from the Gaussian's
fitTypeParams unless the model uses them (`models.Model.uses_canonical_function`: pRF_gaussian,
pRF_elliptical), so that the nested point is the Gaussian's time course again -- bit for bit for
gaussian-css and the elliptical, within 1e-12 of the scale for divNorm-neural
(`test_the_gaussian_takes_the_model_hrf`). (The alternative, no nested point where the HRFs
differ, would have left such scripts without the nested start; the Gaussian is only the nested
start's helper -- what it must be is the Gaussian the model contains, which has the model's HRF.)
With hrfType 'GLMsingle library' the fields matter to neither (the library kernel replaces the
canonical HRF). (2) **its start is raised off a positive width floor** for an algorithm with
constraints, as pRF_elliptical's start candidates are (`fit._start_off_floor`, triggered by the
Gaussian's fitTypeParams field ``nestedGaussian`` 1, which `nested_fit_type_params` sets): with
the elliptical's floor of one stimulus pixel, a prefit width below it (the test bars' 0.5 deg
against 0.625 with the full prefit; never on the user's stimulus, whose smallest prefit width is
2.4 pixels) made lsqnonlin replace the whole start by the box's centre ([0, 0, 1.125]: converged,
in 13-16 iterations instead of 4-11) and put fminsearchbnd on the floor, where its transformation
is flat; now the width is at least 1.1 times the floor (x and y as they are, as the candidates').
A floor of 0 -- every other model's default -- changes nothing (bit for bit), and a 'gaussian'
run, which has no such field, starts where MATLAB's does whatever its constraints
(`test_elliptical_gaussian_start_off_the_floor`).

**pRFFit** (``nested``: the Gaussian's fit -- a pRFFit struct or dict with ``params``, with the
library ``hrfIndex``, optionally ``r2`` -- or its parameter vector): after the usual start's fit
(in the canonical form; with the library its re-check of the 20 HRFs, as a fit without the nested
start), the nested fit (with the library the Gaussian's HRF fixed, a forced hrfIndex that one;
ValueError where the Gaussian's hrfIndex is missing), its end in the canonical form and -- with
the library -- re-checked the same way (at most one refit); the two ends compared by the
optimizer's own objective as getModelResidual computes it (levenberg-marquardt's sum of squares,
nelder-mead's -corr), each with its own final HRF: the lower kept -- the usual end on a tie or
where the nested end is NaN, the nested where only the usual is NaN; an error in the nested fit
or its re-check keeps the usual end. Every optimizer accepts only improvements of its start
(lsqnonlin steps that lower the sum of squares; fminsearch's best vertex), and so does the
re-check (a refit's end only where its objective is lower), so the kept objective is at most the
nested point's, which is the Gaussian's to rounding -- **the kept fit's r2 is at least the
Gaussian's**, rounding aside (`test_kept_fit_never_below_the_gaussian`, within 1e-9: every model
with a nested point under levenberg-marquardt, and gaussian-css and divNorm-neural also under
plain nelder-mead -- the canonical HRF -- and nelder-mead-bnd -- the library; before 2026-12-04's
review fixes the list held plain nelder-mead for gaussian-css only, though this text said "for the
two of the comparison") -- and at most the usual end's: **never below the fit without the nested
start** (the usual end is that fit, its re-check included, bit for bit). The fit gets
``nestedStartWon`` (1 the nested end, 0 the usual, NaN no nested point), optim_info 'nestedStart'
(the start used), 'nestedStartWon', 'nestedStartClipped', 'nestedHrfIndex', 'nestedValues' (the
two compared objectives, each end's final), 'nested' (that optimizer's 'fval'/'resnorm',
'exitflag', 'output', 'lean', the start candidates', with the library the nested end's
re-check -- 'hrfRecheckValues', 'hrfRefit', 'refit', 'hrfRefitKept', 'hrfIndex' --; 'error' where
the nested fit raised -- the usual end then kept: the nested start never costs a fit that would
succeed without it) and 'gaussianR2'; with the library the top-level re-check fields are the
usual end's and 'hrfIndex' the kept end's; the verbose line ends with " nestedStartWon=1
(Gaussian r2=0.43)". Without ``nested`` nothing changes. Ignored by prefitOnly, returnPrefit and
getModelResponse.

**Each end re-checked before the comparison** (2026-12-04, the model-recovery simulation's
finding after the option was built): the two ends were first compared and only the kept one
re-checked, so the kept end could finish below what the other would have reached after its own
re-check -- a usual end whose prefit HRF was not the best loses to the nested end by a little and
then misses its re-check's gain. In the simulation 55, 38 and 44 of 400 divNorm-neural folds
(Gaussian, CSS and divNorm-neural truths) and 1, 15 and 8 CSS folds ended more than 1e-4 below
what the usual start alone reached, by at most 0.007 in training r2; on the test bars 2 of 60
divNorm-neural voxels (library, levenberg-marquardt, quick prefit) by 0.0034 and 0.0065, none
with each end re-checked first (`test_the_ends_compared_after_the_recheck`: on those two the
nested end is the lower before the re-checks and the usual end after them, the fit then the plain
fit's bit for bit). With the canonical HRF nothing changed (no re-check). **Cost** with the
library: the nested end's re-check -- the 20 HRFs' objectives at its parameters, their stimulus
products shared -- and, where it finds a better HRF, one more refit: on the test bars the model's
fit with the nested start took 214 instead of 192 ms per voxel (+11 %; the plain fit 136 ms), the
nested end refitted in 3 of 40 voxels.

**A local optimum, fixed** (`test_a_local_optimum_fixed`): divNorm-neural with the library
(levenberg-marquardt, quick prefit; bars in eight directions, 33 x 33 pixels of 0.625 deg, 108
frames) on a noisy Gaussian voxel (x -2.5, y 2.5, SD 1 deg, library HRF 3, noise 0.9 times the
signal's SD, seed 12): the Gaussian's r2 0.569, the usual start's end 0.541 (the same with the lean
objective off: a basin, not rounding), the plain fit after the library's re-check 0.549; from the
nested start 0.570, kept. In a scratch search on the same stimulus (300 Gaussian truths, centres
within +-7 deg, SD 0.6-3 deg, random library HRF, noise 0.6-1.5 times the signal's SD,
levenberg-marquardt, quick prefit) divNorm-neural's usual end lay more than 0.005 below the
Gaussian's r2 in 19 of 300 voxels with the library and 4 of 300 with the canonical HRF; with the
nested start none, every kept fit at the Gaussian's r2 or above.

**The driver** (pRF.m's run): per scan, where the setting is on and the scan's model contains
the Gaussian in the voxels' calls (`fit.nested_start_applies`), the circular Gaussian's own first
call after the model's -- a normal pRFFit of rfType 'gaussian' with the run's settings
(`fit.nested_fit_type_params(fit_params, model)`: algorithm, hrfType, quickPrefit, the model's
HRF, filtering and stimulus settings, verbose off, nestedGaussian) and `fit.nested_params_info`;
its prefit (with the library the joint one) --, then each voxel's Gaussian fit and the model's fit
with it (`driver._fit_voxels`: the Gaussian's call quiet, its warnings relayed only where the
model's call for the voxel does not give the same text -- percentTSeries' negative-mean warning,
the scan-length one --, so that a voxel's warnings are those without the nested start; the scan's
messages then show the scan-length warning once per scan, `_ScanMessages`, as before. Before
2026-12-04's review fixes a voxel's percentTSeries warning came twice, and this text claimed a
de-duplication per text that only the scan-length warning had). The worker processes get the
Gaussian's fitTypeParams, prefit, paramsInfo and concatInfo in their static data (its prefit as
one more memory-mapped .npy, `nestedPrefitModelResponse.npy`); each voxel's result then has its
hrfIndex (NaN with the canonical HRF) seventh and its nestedStartWon eighth. Each scan's d gets
`nestedStartWon` (`driver.NESTED_WON_FIELD`: 1 x voxels in d.params' order, 1 / 0 / NaN, after
canonicalModel and the library's fields). A run that uses it says once, at the end of prepare
(mlr.warn, before the model notes: `driver.NESTED_START_NOTE`): "(pRF) Nested start
(nestedStart 'auto': on for rfType 'divNorm-neural' with levenberg-marquardt): every voxel is
also fitted from its circular Gaussian fit -- the model at surround gain 0, where its time course
is the Gaussian's -- and the better of the two ends is kept (d.nestedStartWon: 1 that end, 0 the
usual start's), so that no fit ends below the Gaussian it contains (fits of such models can stop
in local optima there). Cost: per voxel a Gaussian fit and a second fit of the model (roughly
twice the time), with the GLMsingle library also the 20 HRFs re-checked at the nested end (and
its refit where another HRF is better), per scan the Gaussian's own prefit, 0.76 GB (scan 1: 7623
grid points x 20 HRFs x 1244 frames, float32), held in this process while the scan is fitted and
written once more to the worker processes' temporary folder" (the numbers the run's: the largest
scan's; the library's clause only with the library, `driver.NESTED_LIBRARY_COST`; the last clause,
`driver.NESTED_POOL_TEXT`, only where worker processes fit -- more than one worker and more than
one task of four voxels in a scan's first block: one worker fits in this process and writes no
folder, which the note claimed before 2026-12-04's review fixes; "nestedStart 'on'", or for a
continued run that follows its analysis "as the analysis this run continues was fitted", in place
of 'auto''s reason). With 'on' where a scan's model does not contain the Gaussian ('gaussian'
itself, junk frames with matlab=True) or for a prefit-only run, it says why the nested start is
not used; with
plain nelder-mead the note or the warning of "Nelder-mead and the bound" above. 'auto' with
MATLAB's models says nothing new.
**Memory**: the Gaussian's prefit is as large as a 'gaussian' run's -- 76 MB canonical (float64),
0.76 GB with the library (float32) at the user's 1,244 frames and the full prefit --, held in the
GUI process beside the model's while the scan is fitted (with the library a peak of roughly 2 x
0.76 GB of prefits there), and -- where worker processes fit -- a second .npy of that size in the
pool's temporary folder ($TMPDIR); the workers map it (shared pages). Both prefits are let go
once the scan is fitted: `FitPool.close` drops the pool's static data (``pool.static`` None) and
compute_prf its own references (the first calls, the static dict, the stimulus operator). Before
2026-12-04's review fixes the closed pool kept its static data until the next scan's pool replaced
it, and compute_prf's references lived on too, so that a multi-scan library run held the last
scan's two prefits while computing the next scan's -- about 4 x 0.76 GB at once. (Every user of
``pool.static`` uses it while the pool is open: collect's one-worker path, and
tools/prf_model_comparison_sim.py, which submits to ``pool.executor`` inside the pool's ``with``
under ``pool._spawning()`` and whose workers read driver._WORKER, their own copy.) **Time**: on the
mini session's three voxels (quick prefit) divNorm-neural's runs took 1.3-2.7 times as long as
before the option (the Gaussian's prefit included); per voxel a Gaussian fit (cheap) and a second
fit of the model, with the library also the nested end's re-check (above: +11 % on the test bars).

**Continue and saveAnalysis' Merge** (one analysis holds, per scan, the fits of one fitting
procedure). A continued run (`params.mergeAnalysis`) whose scan the analysis holds fits of made
otherwise -- with the nested start (its d has nestedStartWon: `merge.nested_start_used`) or
without -- **follows the analysis** where its params have no nestedStart of their own (MATLAB's
analyses, the port's from before the option, a script's: "(pRF) Continuing analysis 'pRF': the
voxels of its scan 1 were fitted with the nested start, so the new voxels are fitted with it too
(these settings have no nestedStart of their own)") and **is refused** where they have one
("(pRF) Analysis 'pRF' cannot be continued with these settings: the voxels of its scan 1 were
fitted with the nested start and these settings fit without it (nestedStart 'off') -- one
analysis holds the fits of one fitting procedure. Nothing was computed."), as is an analysis
whose view and file disagree (`driver._continue_nested`: "(pRF) Analysis 'pRF' cannot be
continued: its file ... holds fits of scan 1 made with the nested start, the analysis in the view
holds fits made without it -- ... Nothing was computed. (Save the view's analysis under another
name ...)"; `test_continue_prefit_only_and_disagreeing_analyses`). pRFGUI's 'Continue existing
analysis?' continues with the analysis' own params, which hold the setting its fits were made
with, or none: it never meets the refusal -- but for an analysis fitted with the nested start
under 'auto' with plain nelder-mead before 2026-12-04's review fixes, whose own 'auto' now leaves
it off (refused, saying so). **A prefit-only run** has no nonlinear fit, so the nested start never
applies to it: its scans are never marked nested (`prepare_prf`: no comparison with the analysis,
``nested and not prefitOnly``), it claims nothing (with 'on' it says that a prefit-only run does
not use it), and pRFMergeParams joins its fits with either kind (`merge.check_models` skips the
comparison where the new analysis' params have prefitOnly on; the merged d.nestedStartWon NaN for
its voxels). Before 2026-12-04's review fixes such a continuation of an analysis fitted with the
nested start was marked nested -- the note claimed the nested start, the compute skipped it --
and saveAnalysis' Merge then refused it (NestedStartMismatch). The reverse cannot be told apart: a
file's d of prefit-only fits looks like one of fits without the nested start, so nonlinear nested
fits are refused there (by Continue and Merge alike). pRFMergeParams refuses to join, for a scan
both hold nonlinear fits of, fits with and without it (`merge.NestedStartMismatch`, a
ModelMismatch, reported by saveAnalysis' Merge as its other refusals: "(pRFMergeParams) Not
merged: for scan 1 the analysis in the file holds fits made with the nested start (nestedStart),
this analysis fits made without it -- ... The file is unchanged; ...") and joins
d.nestedStartWon as d.params (the new voxels, then the file's voxels the new run did not compute).

**crossval.py**: a plan whose fitTypeParams turn the option on (as the driver reads them; the
model containing the Gaussian in the concatenation) has `plan.gaussian`, a plan of rfType
'gaussian' with the same folds (fit.nested_fit_type_params -- the model's HRF --,
fit.nested_params_info); each fold's `prepare()` makes its training first call too (its prefit:
`memory()`'s 'nestedBytes', counted in `memory_report()`), `fit(series)` fits the voxel's Gaussian
on the training runs first (`gaussian_fit`) and the model from both starts (its result has
'nestedStartWon' and 'gaussian'), `static()` carries the Gaussian to the FitPool's workers,
`release()` frees both. Two models on the same voxels share one Gaussian per fold:
`prepare_cv(..., gaussian=other_plan.gaussian)`, checked to fit the Gaussian this plan's own would
(`crossval._check_gaussian_plan`: the same folds, frames, frame period, constraints on x, y and the
width -- an elliptical plan needs its one-pixel floor --, algorithm, prefit grid, prefitOnly,
hrfType, HRF parameters as `nested_fit_type_params` gives them for this plan's model,
applyFiltering, MATLAB mode, precision and lean objective, and with a positive width floor
``nestedGaussian``; else ValueError naming the difference -- before 2026-12-04's review fixes only
folds, frames, algorithm, prefit grid and hrfType were compared). In this process, with the
Gaussian's fold fit given to both (`fold.fit(series, nested=g)`), its prefit is computed and its
fit made once per fold; through `fold.static()` in the driver's FitPool the prefit is still
computed once per fold, but each model's workers fit every voxel's Gaussian again (the same pRFFit
call, the same numbers: `test_crossval_pool_path`) -- tools/prf_model_comparison_sim.py gives the
workers the Gaussian's fold fits with the tasks instead. (Before 2026-12-04's review fixes this
text said "once per fold" for both.) `fit_results` passes each voxel's nestedStartWon on as a
fourth value, which `fold.evaluate(series, *one)` keeps in the fold's result ('nestedStartWon')
and `combine_folds` in its folds; `fold.voxel` likewise (before, fit_results dropped it). No
leakage: the Gaussian's fold fit sees the training runs only (a held-out run's data changed: the
same Gaussian and model fits, bit for bit), and a fold refuses a Gaussian fit made on other runs.
`fold.fit(series, nested=False)` fits without it; a plan whose option is off fits as before.

**What stays bit for bit** (2026-12-04, against the source before this option, the main
session's copy): a driver-level differential check (a scratch script, the old and the new source
each in its own process on copies of the mini session: `driver.pRF` for every MATLAB rfType and
'gaussian-elliptical' x both hrfTypes x the three algorithms -- 45 runs, gaussian-hdr with the
canonical HRF only, 3 voxels each, the quick prefit, the params from each source's own pRFGUI
defaults ('auto'), one worker, two for nelder-mead-bnd) gave the same d (every field, the
stimulus images included), overlays (data, params, settings) and messages -- 108.5 million
values bit for bit; the analyses' params differ only by pRFFit's new field nestedStart 'auto'
(the dialog's row). 'divNorm-neural' changed as intended: d.nestedStartWon and the note; with
levenberg-marquardt the nested start's end was kept in 1 of 3 voxels with each HRF type (r2
+0.0007 canonical, +0.0004 library), with nelder-mead and nelder-mead-bnd in none (r2
unchanged); every voxel's r2 at least 0.0095 above the 'gaussian' run's. Changed expectations of
existing tests: tests/test_prf_divnorm_neural.py (test_messages, test_analysis_and_prf_plot: the
nested start's note first for a fitting divNorm-neural run), tests/test_prf_reference.py and
tests/test_prf_hrflibrary_app.py (the port-only fit rows: nestedStart too).

**The review fixes (2026-12-04, later)**: an independent review of 'divNorm-neural' and the nested
start, and the simulation's finding on the order of the comparison, changed what the sections
above now say: 'auto' off with plain nelder-mead and the warning for 'on' ("Nelder-mead and the
bound"), each end re-checked before the comparison, the Gaussian with the model's HRF and its
start off the elliptical's floor ("The Gaussian"), the clipping flag only where the time course
changes, the Gaussian's warnings once per voxel, the note's temporary folder only with worker
processes and its library clause, the prefits let go after each scan ("Memory"), prefit-only
continuations, crossval's shared-plan check, worker-pool wording and nestedStartWon through
fit_results, and the poles' warning's wording (the 'divNorm-neural' subsection). What stays bit
for bit, checked against the source before these fixes: a driver-level differential check (a
scratch script, the old and the new source each in its own process, each run on its own copy of
the mini session: `driver.pRF` for MATLAB's seven rfTypes and 'gaussian-elliptical' x both
hrfTypes x the three algorithms -- 45 runs, gaussian-hdr with the canonical HRF only; 3 voxels
with one worker for nelder-mead and levenberg-marquardt, 5 voxels with two worker processes for
nelder-mead-bnd; the quick prefit; params from each source's own pRFGUI defaults, nestedStart
'auto'; saved into the copy) gave the same d (every field, the stimulus images included), the
analysis' overlays (data, params, settings) and params, and the same messages -- 160.7 million
values bit for bit -- but for the one intended difference: the poles' warning's new text in the
three runs of 'divNorm' with the library. 'divNorm-neural' changes as described (with
levenberg-marquardt and nelder-mead-bnd and the library the re-check of each end; with plain
nelder-mead no nested start under 'auto'), and so does 'on' for MATLAB's models (the re-check
order with the library, the elliptical's Gaussian start, the clipping flag). Changed expectations
of existing tests: tests/test_prf_divnorm_neural.py (test_messages: with plain nelder-mead 'auto''s
note instead of the nested start's, the note naming the algorithm, the poles' warning's text for
'divNorm' and for MATLAB's 'gaussian-DoG-CSS'; test_prf_gui_lists_the_rftype: the help's new
words; the prefix NESTED_AUTO_NOTE) and tests/test_prf_hrflibrary_app.py (test_the_save_note: the
poles' warning naming what is fitted). New tests (tests/test_prf_nested_start.py):
test_nelder_mead_from_the_nested_point, test_the_ends_compared_after_the_recheck,
test_the_gaussian_takes_the_model_hrf, test_elliptical_gaussian_start_off_the_floor,
test_driver_messages, test_elliptical_auto_equals_off,
test_continue_prefit_only_and_disagreeing_analyses, test_crossval_pool_path,
test_check_gaussian_plan_refusals; extended: test_a_local_optimum_fixed, KEPT_CASES (plain
nelder-mead for divNorm-neural), test_nested_parts_and_clipping (the flag), test_setting_and_auto,
test_gui_row, test_driver, test_fit_pool_gives_the_in_process_numbers (fit_results' fourth value,
the Gaussian's warnings once), test_continue_and_merge, test_merge_unit.

### pRF analysis (v2): the application side -- differences from MATLAB

The port of gru/plugins/pRFv2's stimulus images (helpers/pRFGetStimImageFromStimfile.m and
pRFFit.m's getStim / checkStimForAverages: `analysis/prf/stimulus.py`), the driver (pRF.m:
`analysis/prf/driver.py`), pRFMergeParams (`analysis/prf/merge.py`), pRFGUI
(`analysis/prf/gui.py`), pRFPlot (`plot/prfplot.py`) and the plugin (pRFv2Plugin.m:
`plugins/pRFv2.py`). The fitting core (pRFFit.m, the models, the optimizers) has its own
document (the fitting core above). Validation: tests/test_prf_stimulus.py,
test_prf_driver.py, test_prf_gui_logic.py (Qt-free), the five pRF GUI tests near the end of
tests/test_gui.py (test_prf_*, Mac), and validation/prf_check.m (suite 'prf', tests/test_prf_reference.py:
a part MATLAB could not run fails its test, but for the two errors MATLAB is known to make --
the bar stimfiles' redraw and a restriction to a base that is not loaded --, which are checked
as such).

#### Stimulus images

##### What the saved images are, and how the port draws them

The 7T retinotopy session's eight runs (Raw scans 1-8, stimfiles 4-7 and 9-12 in its Etc folder)
hold a `pRFStimImage` MATLAB saved into them after the scan: 192 x 108 x 168 (wedges, rings) or
x 143 (bars) single, the stimulus at one time per volume, images as mglFrameGrab returns them (row 1 =
the top of the screen), not yet flipped. Measured against those images, MATLAB drew them with
**mgl 2 (OpenGL)**:

* the stimfiles are from an older mglRetinotopy: a wedge mask is one 270-degree pie (centre,
  271 arc points, centre); filled as OpenGL's GL_POLYGON -- a fan of triangles from the first
  vertex -- it leaves the 90-degree wedge. mgl 3's mglPolygon (Metal) zips the vertices into a
  triangle strip, right only for convex polygons: the pie becomes its arc's convex hull and the
  visible wedge a small cap of the disk. The saved wedges are whole 90-degree sectors;
* the stimulus disk (createMaskImage's mglFillOval) is gluDisk's 60-sided polygon (mgl 2's
  mglFillOval.c: 60 slices), not mgl 3's exact circle;
* the screen's visual angle is mglVisualAngleCoordinates with mgl's defaults --
  visualAngleCalibProportion 0.5, square pixels: 0.148732 degrees per pixel in x and y --
  not the display's own settings the stimfile records (calibration proportion 0.36, no square
  pixels: imageWidth 28.636 x imageHeight 16.228 degrees), with which MATLAB makes stim.x /
  stim.y. (A MATLAB inconsistency: the images are drawn at 28.557 x 16.063 degrees, the grid that
  labels them spans 28.636 x 16.228, edge to edge. Kept until 2026-12-08; since, by default, the
  port labels them with the drawn pixels' centres across 28.557 x 16.063 -- "Fixed by default",
  below, "The stimulus' coordinates" --, MATLAB's grid with `matlab=True`.)
* a pixel is covered when its centre is inside a polygon or on its edge, with the vertices on
  OpenGL's 1/256-pixel grid.

`MglScreen(renderer='opengl')` (the default) draws so. Drawn again from the stimfiles (the mask
phase and blank traces, the trials, mglRetinotopy's stored masks and bar centres), the images
agree with the saved ones -- t, x and y bit for bit:

| run | stimulus | pixels that differ | of | share |
|---|---|---|---|---|
| `*_stim04` | wedges | 252 | 3,483,648 | 0.007 % |
| `*_stim05` | wedges | 252 | 3,483,648 | 0.007 % |
| `*_stim06` | rings | 1118 | 3,483,648 | 0.032 % |
| `*_stim07` | rings | 1066 | 3,483,648 | 0.031 % |
| `*_stim09` | bars | 1200 | 2,965,248 | 0.040 % |
| `*_stim10` | bars | 1200 | 2,965,248 | 0.040 % |
| `*_stim11` | bars | 1200 | 2,965,248 | 0.040 % |
| `*_stim12` | bars | 1200 | 2,965,248 | 0.040 % |

What remains are single lines of pixels whose centres lie within a few hundredths of a pixel of
an edge: the wedges' radial edges at multiples of 22.5 degrees (3 pixels a mask), the ring masks'
73-gon near the pixel centres on it, and in 8 frames of each bar run the line next to the screen's
centre when a bar edge is at +-0.375 degrees (0.021 pixel from a pixel centre: the saved images
cover it, the geometry does not). No snapping or tie rule tried (none, 1/16, 1/256 pixel;
inclusive, top-left; a dilation of the masks) removes all of them at once: they come from how
that GPU rounded, which is not recorded. `renderer='metal'` draws as mgl 3 would (strip
polygons, exact circles, the top-left rule); validation/prf_check.m records what MATLAB draws now
(part A) so that the reference test can tell how close it is. Measured on his MATLAB R2025b with
mgl 3 (2026-12-02): the 'metal' renderer equals MATLAB's redraw **bit for bit** on all four wedge
and ring runs, stim04-07 -- no pixel differs; stim04's and stim05's wedges are mgl 3's small caps,
82,614 pixels set where the saved images have 379,176 -- (in the first run stim04's redraw
stopped, the session's first mgl window grabbing frames of another size: prf_check now draws
once before the runs, and in the run of 16:04 every redraw went through), and the bar
runs MATLAB cannot draw again (no stimulus.backgroundType: "Fixed by default", below).

One image costs 192 x 108 x frames x 4 bytes: 13.9 MB a 168-volume run, 103 MB for the
concatenation's eight runs (single, as MATLAB's).

The class of a drawn image is MATLAB's: ``stim.im(1:w,1:h,iImage) = im'`` makes stim.im at the
first image, of that image's class, and casts the later ones to it -- single (mglFrameGrab's)
when the first volume is drawn, double when it is a blank (createMaskImage's
``zeros(size(maskImage))``) or missing from the stimfile (``zeros(screenWidth,screenHeight)``).
The wedge and ring runs come out single; the bar runs, whose first trial is a blank (barAngle
-1), double when drawn again -- their saved images are single all the same: an earlier version
of the code made them. (Only the products' precision in the models follows: 0 and 1 either way.)

##### Fixed by default (`matlab=True` reproduces MATLAB where it does not stop)

* The bar stimfiles (an older mglRetinotopy) have no `stimulus.backgroundType` and no
  `myscreen.backgroundColor`: MATLAB's redraw (updateRetinotopyStimulus2) stops ('Unrecognized
  field name'); the port takes backgroundType 1 (nothing drawn behind the bars) and myscreen.gray.
* A stimfile of today's mglRetinotopy keeps a wedge mask as two semicircles ({topX, bottomX}):
  MATLAB adds xOffset to the cell and stops; the port draws both.
* checkStimfile reads task 2's name before it checks that there is a task 2 (a barsTask run has
  one task): MATLAB stops; and pRFGetStimImageFromStimfile.m:70 then uses task 2 whatever
  checkStimfile found -- the port uses the task found.
* Blank trials of wedges and rings: MATLAB prints 'Blank trials not yet coded here' and stops
  in the debugger (keyboard); the port draws the volume blank when the stimfile's blank trace
  (stimulus.blank at every segment) says so.
* A volume missing from the stimfile is drawn blank as `zeros(screenWidth,screenHeight)`, which
  MATLAB then transposes into the screenWidth x screenHeight image: it stops unless the screen is
  square; the port draws the blank image of the right shape.
* createMaskImage draws the stimulus disk at (0,0) also when mglRetinotopy's masks are offset
  (xOffset / yOffset): the disk follows the offset.
* The stimfile's own tick times are used when makeTraces made them before (myscreen.makeTraces
  = 1): MATLAB's makeTraces run again starts its ramp at 0 (plot/editstimfile.py, as Edit
  Stimfile).
* barsTask / barsFix frames: MATLAB draws the bars' random dots (and a fixation cross), which
  cannot be drawn again (and its threshold turns the whole screen into stimulus); the port
  draws the bar's aperture.
* getStim's cache (MATLAB's global gpRFFitStimImage) is keyed by scan, group, flips and time
  shift only: another session's scan of the same numbers got the old images; the key holds the
  session's folder too -- and (2026-12-08, the review of tutorial 7) the stimfiles the images are
  drawn from, each with its size and modification time: after a link was changed in the open
  window (Edit > Scan > Set Stimfiles..., Link Stimfile) or a stimfile was replaced, MATLAB's
  next fit used the old images until mrLoadRet restarted (``matlab=True`` keeps MATLAB's key).
  It is a registered memo cache (core/memo.py): closing the session or deleting a view empties
  it.
* checkStimForAverages stops in the debugger for an average with a shiftList / reverseList and
  for an average of concatenations (keyboard): the port raises an error with MATLAB's message
  (shiftList / reverseList) or returns nothing after it (the concatenation cases, as MATLAB
  returns [] after its keyboard).
* **The stimulus' coordinates** (2026-12-08, found by tutorial 6; the user's decision, "Fix by
  default" -- Claude's recommendation had been to keep MATLAB's): MATLAB labels the pixels
  `[stim.x stim.y] = ndgrid(-imageWidth/2:imageWidth/(screenWidth-1):imageWidth/2, ...)`
  (pRFGetStimImageFromStimfile.m:139) -- the first and the last pixel AT the edges of the
  stimfile's imageWidth x imageHeight --, while mgl draws the masks, in degrees, on a screen of N
  pixels whose pixel k covers `[-w/2 + k*w/N, -w/2 + (k+1)*w/N]` (mglVisualAngleCoordinates: w
  the device width of the reader's screen). So every position and size fitted on MATLAB's labels
  is stretched by `N/(N-1) * imageWidth/w` against where the stimulus was drawn: N/(N-1) where the
  stimfile's imageWidth is the drawing's width -- an experiment run with mgl's default
  visual-angle settings on a screen whose tenth keeps its proportions; tutorial 6's session: 80/79
  = 1.0127 in x, 60/59 = 1.0169 in y --, and on the user's 7T session, whose display's settings
  were not the drawing's (the paragraph above), 192/191 x 28.636/28.557 = 1.0080 in x and 108/107
  x 16.228/16.063 = 1.0197 in y. The port by default: x / y at the drawn pixels' centres,
  `(k + 1/2 - N/2)*w/N` across the drawing screen's extent (stimulus.py `to_pixel_centres`,
  `device_size`: the stimfile's displayDistance and displaySize with mgl's defaults, or the
  reader's `visual_angle` -- the numbers MglScreen draws with), for a drawn image and a loaded one
  alike; the struct says so (`stim.coordinates = 'pixel centres'`; kept in an analysis' d.stim,
  which MATLAB reads as its own). What derives from the grid follows it: pRFFit's stimX / stimY,
  stimExtents -- the outermost pixel centres -- and the x / y constraints taken from them, the
  prefit grid (fractions of stimWidth / stimHeight), pRF_elliptical's floor of one stimulus pixel
  (w/N: 0.148732 deg on the 7T images, MATLAB's grid 0.14993). Stimfiles keep MATLAB's grid:
  saveStimImage writes the drawn image with it, as MATLAB does (a struct at the centres given to
  `saveStimImageToStimfile` is put back on the stimfile's grid first), so MATLAB reads every
  stimfile as before, and the port reads every saved pRFStimImage -- MATLAB's, an older port's,
  its own -- as MATLAB's grid and moves it to the drawn centres (one that says 'pixel centres',
  written so by another program, is taken at its word). An analysis keeps its stimulus in d.stim
  (pRFPlot draws a stored voxel's RF and model on it); a continued analysis fits its new voxels
  on its own grid -- MATLAB's for an analysis MATLAB made or the port made before 2026-12-08 --,
  said once per scan, and is refused when the view's analysis and its file hold fits on two
  grids; saveAnalysis' Merge refuses to join fits on two grids (`merge.StimGridMismatch`).
  getStim's cache keys the grid. pRFFit takes `pixel_centres=` for the stimulus it reads itself
  (pRFPlot's fit of a voxel the analysis does not hold uses the reader's default: on an analysis
  made on MATLAB's grid its values, written into the overlays, are then on the drawn grid -- plot/
  prfplot.py would pass the analysis' grid). Tutorial 6's quoted corAnal numbers moved (its
  synthetic responses are made on the reader's default grid). `matlab=True` (the reader's,
  get_stim's, pRF's), `pixel_centres=False` or `stimulus.MATLAB_STIM_COORDINATES = True` give
  MATLAB's grid; the MATLAB reference tests (prffit, prf) set the switch.

Kept as MATLAB's error, with a message that says it: a concatenation's volTrigRatio that is a
number, or a cell with fewer values than stimfiles (MATLAB's ``volTrigRatio{i}``: 'Brace indexing
is not supported' / 'Index exceeds ...'): a StimError.

Kept: the y flip MATLAB makes by default (fliplr of each image unless yFlip -- 'yFlipStimulus'
ticked means *no* flip); xFlip flips x (flipud of each x-by-y image); timeShift is circshift
along time; the stimulus disk has no hole at minRadius and no fixation disk (MATLAB's model of the
aperture, which the subject saw with both: a question for the user). (stim.x / stim.y: MATLAB's
grid with `matlab=True` only since 2026-12-08, the bullet above.)

##### saveStimImage

MATLAB loads the stimfile and saves it again whole (`save(filename,'-struct','s')`, its default
MAT format). The port adds or replaces only the variable `pRFStimImage` (compressed, before the
subsystem element), keeps every other variable's bytes, writes a temporary file, reads it back
and compares before it replaces the stimfile -- through a symbolic link, the file it points to
(as MATLAB's save; the link stays). It does not save -- MATLAB's 'Could not load stimfile ...
Unable to save stim image back to stimfile' message with the reason, and the analysis goes on --
when the file is not writable or cannot be rewritten so (a v7.3 (HDF5) or big-endian MAT file,
which MATLAB would save again as v7). In a window opened read-only (``--read-only``) the save is
refused before anything is drawn (status bar: "The session is open read-only: saveStimImage
refused ..."); the stimulus is drawn and used (Display stimulus, pRFFit's interrogator) all the
same. As MATLAB, a stimfile given by name (not a loaded stimfile with `filename`) is not saved.

#### pRF driver (pRF.m)

* **A read-only window refuses the analysis** (mrPyTools' own: MATLAB has no read-only mode).
  Since 2026-12-02 the GUI's `--read-only` means that nothing is written into the session
  (section "Window > New Window", its last row): every analysis -- Correlation analysis, the
  GLMs, event-related, Time Series Statistics and pRF Analysis (v2) alike -- refuses before any
  dialog, with "pRF analysis (v2): not run -- the session is open read-only (--read-only), and it
  writes into the session. Open the session without --read-only to run it." in the status bar
  (the window's refusal, plugins/registry.py `read_only_refusal`; the driver keeps the same check
  as a second line, `READ_ONLY_MESSAGE`): refusing the save is the safer reading of read-only,
  and a run that cannot be saved would waste its hours. `justGetParams` and `save=False`
  (scripts; nothing written) run. View/Modify Params & Recompute of a pRF analysis, which only
  shows its parameters, runs there. The stimulus' saveStimImage is refused the same way
  (above).
* **Prepare / compute / install** (core/jobs.py): the dialog and the reconciliation, then the
  stages; compute runs in a worker thread in the GUI with progress and Cancel. prepare changes
  nothing in the view: MATLAB's pRF sets the view's group first (viewSet curGroup) -- install
  does here -- and getStim / framePeriod read the view's current group and scan; the port names
  the group (`get_stim(..., group_num=)`) and takes the analysed scan's frame period and, for
  pRFFit's concatInfo of a scan that is no concatenation, its junk frames (MATLAB: the view's
  current scan's -- after its viewSet curGroup, the scan that group was left on; `matlab=True`).
* **The constraint dialog in prepare**: MATLAB asks 'Set parameter constraints'
  (defaultConstraints off with 'levenberg-marquardt' / 'nelder-mead-bnd') inside pRFFit's first
  call of each scan, and prints the '(pRFFit) Parameter ... [min max]' lines there; here prepare
  does both (fit.py prepare_fit_constraints, on the GUI thread), and every pRFFit call of the
  computation -- the first one too -- gets those parameters: compute never asks anything or
  draws (dispFit, which params from a script may ask for, is turned off for the computation's
  calls). Cancel in the dialog keeps the default constraints, as MATLAB.
* **The fits in a process pool** (MATLAB's parfor): a concurrent.futures ProcessPoolExecutor of
  'spawn' processes, used for all the blocks of a scan; the stimulus -- models.prepare_stim's
  operator, made once per scan, its frames in double for 'levenberg-marquardt' (fit.py
  fit_in_double) -- and the prefit's model responses go to them as memory-mapped .npy files in a
  temporary folder (written once; removed afterwards, also when the pool fails to start); each
  voxel is fitted alone, so any number of workers gives the same numbers (tested: 1 against 2
  and 3, every value and message equal; and under the switches below) -- with one caveat: one
  worker fits in the GUI process' computing thread, with that process' BLAS threads (see
  **BLAS threads** below). The workers get every choice that changes the numbers as a value --
  the scan's model file, pRF_DoG_CSS's power (`models.DOG_CSS_LITERAL_POWER`, read when the run
  is prepared), the fit's precision (`fit.fit_in_double`, which reads `fit.MATLAB_LM_SINGLE`)
  and the objective (`fit.LEAN_OBJECTIVE`, read when the run is prepared: the job's `lean`) --,
  since a module switch set in the GUI process does not reach a spawned process. A worker
  never touches mlr, a view or Qt; its messages
  come back and are said in voxel order -- pRFFit's scan-length warning, which every voxel's call
  gives (MATLAB prints it per voxel too), once per scan; pRFFit's NaN message with the group's
  name, which a worker's call (no view) cannot ask for. Only each voxel's six results come back
  (a prefit-only fit's modelResponse, the whole prefit, stays in the worker). **Workers**: pRF's
  `n_workers`, else the params' `numWorkers` (pRFGUI's row of mrPyTools' own, below), else the
  preference `pRFNumWorkers` (mrPyTools' own; the dialog sets it for the session, unsaved), else
  every CPU this process may use (core/cpus.py: `os.process_cpu_count()`, else the CPU
  affinity, else `os.cpu_count()`; on Linux at most the CPU quota of the process' cgroup -- a
  container's CPU limit, rounded up --, which none of those counts; on an Apple-silicon Mac all
  of its cores, efficiency cores included: a process there fits fewer voxels, and none waits
  for it). No cap: the old default of at most 8 is gone (it was set while each process' BLAS
  library ran its own threads).
  `numWorkers` says how a run is computed, not what it computes: prepare reads it and the
  analysis never keeps it -- neither the field nor its paramInfo row, in the view or in pRF.mat
  (driver.py `_analysis_params`) --, so MATLAB's pRF, pRFPlot and Continue read a port-made
  analysis' params as their own (and defaultReconcileParams finds no row without its field).
  A run says once, just before MATLAB's first '(pRF) Scan ... running on %i processor(s)'
  (which stays as it is, with the same number): '(pRF) This computer has 16 cores (12
  performance, 4 efficiency); fitting with up to 16 processes' (macOS'
  hw.perflevel0/1.physicalcpu name the two kinds of core; elsewhere '4 cores', or '4 cores
  usable of 8' under a CPU affinity or quota) -- 'up to': a scan starts at most one process per
  task of its first block (4 voxels a task: 16 processes from 61 voxels on, none for 4 voxels
  or fewer, which fit in the computing thread); one worker: '... fitting with 1 process'.
  **BLAS threads**: each worker process sets OPENBLAS_NUM_THREADS, OMP_NUM_THREADS,
  MKL_NUM_THREADS, VECLIB_MAXIMUM_THREADS (macOS Accelerate) and NUMEXPR_NUM_THREADS to 1 in
  its own environment (`FitPool(..., blas_threads=1)`; 0 leaves what it inherits), before numpy
  -- and so its BLAS library -- is loaded there: the pool's initializer is core/cpus.py
  `worker_start`, whose module imports no numpy, and which imports the driver only afterwards
  (named as a string: a function among the initializer's arguments would be unpickled, and
  numpy imported, first); with the parent's main script hidden (below) nothing else imports
  numpy in the child before it (tested in real workers). The GUI process' environment is never
  touched (nothing it starts meanwhile inherits the variables, no other thread sees them). The
  processes are the parallelism: with OpenBLAS (Linux; measured in the Claude sandbox) BLAS
  threads on top of them made 4 workers about 10x slower on synthetic data, while on the
  user's Mac (Apple M1 Ultra, Accelerate) pinned and default threads were within ~5 % for 1 to
  20 workers (tools/prf_bench.py, 2026-12-03, the objective validated against MATLAB,
  nelder-mead). The numbers do not change (each voxel is fitted alone; tools/prf_bench.py
  compares every configuration's parameters) -- but one worker fits in the GUI process'
  computing thread with that process' own BLAS threads (several by default on Linux: OpenBLAS
  starts one per CPU; the prefit always runs there), so 1 against N workers could differ at
  rounding level wherever a BLAS result depends on its thread count: OpenBLAS' float64 dot of
  27,456 elements differs between 1 and 4 threads, its gemv and gemm at the fits' sizes did
  not, and the fits of 1, 2 and 3 workers on the 7T session's voxels
  (test_pool_gives_the_same_numbers) came out equal with OpenBLAS unpinned in the test process
  too (2026-12-03); the sandbox's test runs pin OPENBLAS_NUM_THREADS=1 in every process and
  cannot show such a difference. **The next block
  read ahead**: the block of 240 voxels after the one being fitted is queued -- its coordinates
  sorted into copies, its time series read -- before that block's results are collected, so the
  processes never wait at a block's end (the wait cost 3-14 % at 4 workers, more with more);
  everything that shows keeps its order -- a block's results put in, the workers' messages in
  task order, 'Fitting %i voxels took', the canonical model after the block (whose search reads
  x, y, z and the time series of voxels of later blocks, in their order before sorting), and
  only then the next block's reordering, linearCoords, NaN and '% done' messages --, at most two
  blocks' time series are in memory, and the progress counts every voxel whose fit ended. A
  worker's error in the block read ahead is raised at that block's turn (after the block before
  it, as before) -- when tasks of it failed while the block before was collected, the first of
  them in task order, at once, without waiting for the block's other tasks --; Cancel and a
  dead worker end the run at once (tested: one and 3 processes against a transcription of the
  loop before the read-ahead, every value and message equal in its place -- the times and
  process counts normalized --, also when the canonical search runs past failing voxels into
  the next block and with NaN voxels in the blocks read ahead; Cancel and a killed worker while
  a worker is in a task of the first block, held there by the test, and the next block is
  queued). Cancel -- also while the
  prefit computes (polled every 256 grid points) and before the processes start -- terminates
  the processes; nothing is installed. A worker that dies (killed, out of memory) ends the run
  with an error ('A worker process of the pRF fits ended unexpectedly ...'), the other processes
  terminated, nothing installed (a multiprocessing.Pool waited for ever). The parent's main
  script is hidden from the children while they start (an unguarded script would run again in
  each, and a script that imports numpy would load it there before the BLAS threads are set).
* **Blocks of 240 voxels, as loadROITSeries orders them**: getROICoordinates' unique rows sort
  each block by x, y, z, and the analysis' linearCoords, params and r follow that order -- the
  port sorts the same way. MATLAB reads each block's whole bounding box (up to the whole time
  series); the port reads only the block's voxels (the same double values with the file's
  scaling). MATLAB's getROICoordinates installs each block ROI ('ROI<n>') in its own copy of the
  view, which pRF.m's next viewSet replaces with pRF's copy: no block ROI should stay
  (prf_check records the ROI names after the run; the test accepts only such ROIs there); the
  port installs none.
* **pRFFit's first call**: MATLAB's passes no concatInfo, so pRFFit makes its own (isConcat
  false for a scan that is no concatenation); compute passes the concatInfo prepared the same way
  with ``concatInfoIsOwn`` (fit.py), so it keeps that isConcat -- the prefit (and the stored
  d.concatInfo) as MATLAB's; the voxels' calls get it back and mark it isConcat true, as
  MATLAB's do (which, with matlab=True, changes which junk frames gaussian-css / diffs / divs
  drop; by default every model drops totalJunkedFrames whatever isConcat says).
* **The canonical model** (MATLAB's `global canonIdx`, cleared at the start of a run): after
  each block, pRFFit's getModelResponse on voxel canonIdx, the next voxels when that gives no
  fit. MATLAB passes the first voxel's params whatever voxel it tries (NaN params when that fit
  failed), prints the voxel after the one found, keeps canonIdx past the end of a later scan's
  voxels (an index error), and stops when no voxel gives a fit: fixed (the found voxel's params,
  canonIdx back to 1 for a scan with fewer voxels, an empty canonicalModel with a warning);
  `matlab=True` reproduces MATLAB.
* **crossval** (pRFGUI's last row) is read only by pRFv2's cluster split runner (pRFSplit /
  pRFRunSplits), which is not ported: MATLAB's pRF ignores it and so does the port, with a
  warning that says why.
* **saveAnalysis**: a continued analysis (`params.mergeAnalysis`) saves with Merge without
  touching the overwritePolicy preference (MATLAB sets it to 'Merge' and back -- and leaves it
  'Merge' when the merge stops: "What MATLAB does with the port's 'gaussian-DoG-CSS' analyses",
  in the fitting core above); pRFMergeParams
  is registered for saveAnalysis' Merge (edit/filesave.py refuses a merge function it does not
  have, and reports a merge pRFMergeParams refuses: the install says it and goes on) -- by the
  plugin, and since 2026-12-08 (found by tutorial 7) also by the driver itself when it installs
  an analysis and nothing has registered the name (`driver.ensure_merge_function`, the plugin's
  reference; a function registered under the name is kept): a script that ran pRF without
  `load_plugins(["pRFv2"])` saw its second run with the same saveName stop, after computing
  everything, with "(saveAnalysis) Merge function pRFMergeParams is not available, so the old
  and new analyses cannot be merged. Save analysis aborted." -- nothing saved. Now it merges, as
  in the window and as in MATLAB, where pRFMergeParams is on the path with pRFv2's folder whether
  mrLoadRet selected the plugin or not (no difference from MATLAB left there). A pRF analysis
  loaded from a file and saved over it by a process that neither loaded the plugin nor ran pRF
  still meets the refusal (edit/filesave.py; MATLAB merges).
* **The returned d**: MATLAB adds each scan's r2 in a loop over `length(d)` of the still-empty
  `d`, so it never does; the port adds it (`matlab=True`: without). As MATLAB, d is the new
  analysis' -- before saveAnalysis merged it with the file's.
* **Messages**: the elapsed times as mlrDispElapsedTime writes them ('1 min 5 sec 230 ms');
  '(pRF) Running on scans Raw:1 2 (restrict ...)' without the blank num2str's format leaves
  (num2str trims it).
* **A restriction to a base that is not loaded** ('Base: <name>' of a continued analysis whose
  base is gone): MATLAB's getVoxelRestriction indexes the empty scanCoords and stops ('Index in
  position 1 exceeds array bounds', prf_check part E); the port says '(pRF) Could not find base
  to restrict to: ...' and finds no voxels ('No voxels to analyze ...'): fixed, no switch.
* Kept: 'No voxels to analyze with current restriction' ends the whole run, also after scans
  that were fitted (nothing installed); 'Base: ALL' needs two flat or surface bases; the
  restriction 'None' fits every voxel in x-fastest order; computedVoxels dropped by setdiff
  (then in linear order); the 'Base:' restrictions -- every flat and surface base at the cortical
  depths 0:0.1:1, unique, in linear order -- as pRF.m's (prf_check part E on the session's
  surface base and a flat made from it; synthetic flats and surfaces against a transcription in
  tests/test_prf_driver.py).
* **'gaussian-elliptical'** (mrPyTools' own rfType): its analysis has seven overlays -- the four
  and sigmaRatio, theta, radialDeviation, from the model's overlay_values --; a run that saves
  says once that MATLAB's pRFPlot and Continue cannot use the analysis (MATLAB loads it and shows
  its overlays), and a run that fits, with any algorithm, that noise elongates the fits (small
  pRFs often end as needles: threshold sigmaRatio with tools/prf_elliptical_recovery.py);
  Continue / Merge carry the model's overlays; the other rfTypes are unchanged (four overlays,
  the same values): "the port's own rfType 'gaussian-elliptical'" above, its paragraph "The
  application side".
* **hrfType 'GLMsingle library'** (mrPyTools' own HRF option): such a run's d gets hrfIndex and
  hrfLibrary, its analysis the overlay hrfIndex last; gaussian-hdr with the library and a
  continued run of the other hrfType are refused before anything is computed, saveAnalysis'
  Merge refuses two HRF settings and joins hrfIndex as params; a run that saves says once that
  MATLAB's pRFPlot and Continue would use the canonical HRF; the canonical HRF changes nothing:
  "the port's own HRF option 'GLMsingle library'" above, its part "The application side of the
  HRF option".
* **The stimulus grid of a continued analysis** (2026-12-08, with "The stimulus' coordinates"
  under Stimulus images above): the reader puts x / y at the drawn pixels' centres by default, so
  an analysis MATLAB made -- or the port before 2026-12-08, or with `matlab=True` -- holds fits
  on MATLAB's grid (its d.stim without the port's `coordinates` field). Continue fits the new
  voxels on the grid of the analysis' fits, saying once per scan "(pRF) Continuing analysis
  '<name>': the voxels of its scan <s> were fitted on MATLAB's stimulus grid (x / y from edge to
  edge: N/(N-1) stretched), so the new voxels are fitted on it too -- one analysis holds the fits
  of one stimulus grid (a new analysis with these settings would use the stimulus' pixel centres
  (mrPyTools' default))", and refuses before anything is computed when the view's analysis and
  its file hold fits on two grids; saveAnalysis' Merge refuses to join fits on two grids
  (merge.StimGridMismatch, a ModelMismatch: the file unchanged, the new analysis kept in the
  view). MATLAB continues on its own grid whatever the analysis holds.
* **The junk frames of the models** (2026-12-08): every model drops the run's totalJunkedFrames
  by default ("The junk frames the models drop", the fitting core's fixes above), so the driver's
  default Gaussian fits concatenations of runs with junk frames -- MATLAB's pRF_gaussian.m gives a
  NaN model and fails every voxel there -- and the nested start applies on them; pRFFit's
  scan-length warning, which the driver says once per scan, is no longer given for runs whose
  stimulus is their frames plus their junk frames.

#### pRFGUI

* Kept (visible): the list of analyses to continue puts the current analysis' name on top
  (putOnTopOfList adds it when it is not one of them): with any analysis loaded -- a correlation
  analysis, another plugin's pRFNext -- 'Continue existing analysis?' comes first and lists it.
  Continuing one that is no pRF analysis fails in MATLAB's pRF; the port stops with a message.
* Kept: after OK the view goes to the chosen group (viewSet groupName); the scans are chosen in
  selectScans' list (buttondlg: none ticked); pRFFit's params get an empty paramInfo
  (pRFGUI.m:195-196 truncates params.paramInfo before it copies the rest); with params pRFGUI
  only shows them read-only and returns [] -- so View/Modify Params & Recompute only displays
  (the registry's recompute is that display).
* **Display stimulus shows the images as they were presented -- fixed by default (the user's
  request of 2026-12-09, "please correct the upside-down stimulus"), `matlab=True` keeps
  MATLAB's.** The runs' images concatenated, in mlrVol (plot/mlrvol.py) with imageOrientation 1,
  as MATLAB's -- but not flipped. MATLAB flips y three times on the way: (1)
  pRFGetStimImageFromStimfile.m (helpers/, lines 192-200) flips each image by default ("that
  seems to make everything right in the analysis") -- rightly: mglFrameGrab's rows run from the
  top of the screen, and after the flip stim.im(x, y) is y up, stim.y rising with the second
  index, as mgl drew it (the port's reader does the same; tutorial 6's test checked the wedges
  against mglRetinotopy's geometry and the 7T stimfiles, and the fits recover the truth); (2)
  pRFGUI.m's pRFGUIDispStimulus flips again (`mlrImageXform(im,'flipY')`, "(pRFGUI) Flipping
  image in y dimension so that appears in mlrVol the way it was presented"); (3) mlrVol with
  imageOrientation 1 (updateVolAxisInfo: axisMapping [1 2 3], axisDir [1 1 1]; dispSlice
  transposes and flipuds for axisDir(yDim) == 1) already draws the second index upwards and the
  first to the right. So MATLAB's display is upside down: on tutorial 7's clockwise run the
  wedge the model sees at 45, 22.5, 0, -22.5 degrees (turning clockwise) is drawn at -45, -22.5,
  0, 22.5 (turning counter-clockwise), and a reader checking the runs against what the subject
  saw is misled. The port leaves out flip 2 and says "(pRFGUI) Displaying the stimulus as the fit
  uses it (in mlrVol's Axial view x to the right, y up)" (gui.py DISPLAY_STIMULUS_NOTE);
  `matlab=True` -- pRFGUI's keyword, which reaches the button (fit_params_info binds it), also in
  pRFFitParamsOnly's dialog (pRFFit's ``matlab``) -- flips with MATLAB's message
  (gui.py stimulus_volume, disp_stimulus). The stimulus itself is read as before in both (no
  ``matlab`` for the reader there). Tested: tests/test_prf_gui_logic.py test_stimulus_volume,
  test_display_stimulus_wedges_on_mlrvol_axial (a wedge's angle on the view Axial is its angle in
  the stimulus' coordinates; minus it with `matlab=True`), tests/test_tutorial_prf.py
  test_step4_display_stimulus_in_mlrvol. Display HDR: the named window 'pRFGUIDispHDR'.
* **numWorkers** (mrPyTools' own row, right after restrict; MATLAB's parfor uses the open
  parallel pool and its dialog has no such row): the number of processes that fit the voxels
  at the same time, 1 to this computer's usable cores (minmax, incdec 1, round), by default the
  preference `pRFNumWorkers` within them -- the value chosen last in this session: OK in the
  dialog keeps it as that preference for the session, never written into ~/.mrDefaults.mat
  (MATLAB's) --, else all of them; its help names the computer's cores ('Number of processes
  that fit the voxels at the same time (this computer: 16 cores (12 performance, 4
  efficiency)). Any number gives the same results; fewer keep the computer more responsive.').
  A top-level param (it never reaches pRFFit or the workers' fitTypeParams); the driver reads it
  and leaves it -- the field and its paramInfo row -- out of the analysis (section above), and
  the read-only display (View/Modify Params) does not show it. Not in 'Continue existing
  analysis?' (MATLAB's three rows): a continued run takes the preference, else all the cores.
  tests/test_prf_reference.py compares MATLAB's rows with the port's without this one and
  checks its place. **The row departs from a rule agreed with the user** -- "GUI = mrLoadRet as
  modified by GLM_v2: same controls and rows, Qt layouts, native macOS look" (HANDOFF.md,
  "Decisions agreed with the user") --: it is a row MATLAB's dialog does not have (added
  2026-12-03 with the worker count; without it the count would come from the preference
  `pRFNumWorkers`, set in a script, else every core). Its help's 'Any number gives the same
  results' is what the tests show (1, 2 and 3 workers: every value equal), with the caveat of
  the section above: one worker fits in the GUI process with that process' BLAS threads, so
  1 against N workers could differ at rounding level wherever a BLAS result depends on its
  thread count (OpenBLAS', as on Linux, does for some operations).
* **rfType 'gaussian-elliptical'** (mrPyTools' own: a choice MATLAB's popup does not have, after
  its seven, which keep their order; the default stays 'gaussian'; the row's help adds a
  sentence on it -- what it is, and that noise elongates its fits with every algorithm): "the
  port's own rfType 'gaussian-elliptical'" above, its paragraph "The application side".
* **hrfType** (mrPyTools' own row of pRFFit, just before timelag: 'canonical', the default, or
  'GLMsingle library'; kept with the analysis, unlike numWorkers; the read-only display shows it,
  'canonical' for params without it): "the port's own HRF option 'GLMsingle library'" above, its
  part "The application side of the HRF option".
* **nestedStart** (mrPyTools' own row of pRFFit, right after quickPrefit: 'auto', the default --
  on for 'divNorm-neural' with levenberg-marquardt or nelder-mead-bnd, off with plain nelder-mead
  (said) and for every other rfType --, 'on' or 'off'; kept with the analysis;
  the read-only display shows it, 'auto' for params without it; not in pRFFitParamsOnly's dialog,
  whose interrogator fits from the usual start only): "the port's own option nestedStart" above.
  tests/test_prf_reference.py compares MATLAB's rows with the port's without it and checks its
  place.

#### pRFPlot

* The figure as MATLAB's subplot(5,5,...) grid: time series with the model and the grey
  rectangle, RF, HRF, five stimulus panels (t = 46..50 at first); the mouse over the time series
  (WindowButtonMotionFcn) is the figure's on_move. The time series' axis is MATLAB's ``axis
  tight`` of the first drawing (around the time series and the rectangle at t = 50, before the
  model is drawn): it stays as the rectangle moves, and the mouse is followed inside it. The
  runs' boundaries and the zero lines are vline / hline's dotted black. MATLAB's imagesc of the
  RF uses the default colormap parula: the port's `parula()` interpolates eleven anchors of
  MATLAB's table (within ~0.01; MathWorks' exact table is not public).
* A voxel the analysis did not fit -- or any voxel with Shift -- is fitted by pRFFit's
  interrogator and the four overlays get its values (overlayDataReplace), as MATLAB does.
* **The RF panel and the five stimulus panels are labelled the right way up -- fixed by default
  (2026-12-09, found with the Display stimulus request), `matlab=True` keeps MATLAB's.** MATLAB
  draws `imagesc(stimX(:,1), stimY(1,:), flipud(rfModel'))` (pRFPlot.m:123) and `image(stimX(:,1),
  stimY(1,:), im)` with `im` = flipud of the transposed stimulus (plotStim, pRFPlot.m:179-183) on
  new axes, where imagesc / image set YDir 'reverse' (axis ij) and nothing sets it back: the
  pictures are right side up (flipud puts the highest y in row 1, drawn at the top), but the y
  ticks run from -h/2 at the top to +h/2 at the bottom, so an RF in the upper field sits next to
  a negative label (the title's [x= y=] is right). His MATLAB's recorded figure
  (validation/reference_prf.mat, part D) has YDir 'reverse' on all six axes with the images'
  YData rising from stimY(1,1) < 0. The port draws the images unflipped with ydir 'normal'
  (MATLAB's `axis xy`): each row at its own y, the picture the same, the labels the stimulus'
  y (plot/prfplot.py stimulus_grid_image); the zero lines and the limits (the image's extent) as
  before; the mouse's redraws of the stimulus panels too. `matlab=True` (prf_plot's keyword,
  PRFPlot's) draws MATLAB's flipud in axis ij. pRFFit's dispModelFit has the same RF panel and
  the same fix (the fitting core's section above). Tested: tests/test_prf_gui_logic.py
  test_prf_plot_panels_right_side_up (an RF at y = 3 drawn in the upper half at the axis' +3.25,
  MATLAB's at -3.25), tests/test_prf_fit.py test_disp_model_fit_rf_right_side_up,
  tests/test_prf_reference.py test_prf_plot_figure (`matlab=True` against MATLAB's CData; the
  default's rows from the top are MATLAB's CData, the same picture on the screen),
  tests/test_tutorial_prf.py step 6.
* pRFPlotROI ('pRFPlotROI' window): drawn again only when the ROIs, the r2 minimum, the analysis,
  the scan or the group changed (MATLAB's global gpRFPlotROI); the analysis is compared by name
  and date (MATLAB compares the whole struct). MATLAB's ``axis square`` -- a square box with the
  stimulus' limits, so the RF circles come out as ellipses -- has no FigureSpec equivalent: the
  coverage and centre panels keep the limits with free units (they take their grid cell's
  shape); the eccentricity panel's limits are equal, so its axis square is axis equal. (A
  'square' panel option in plot/figure.py and gui/graphwindow.py would make it exact.) The
  gaussian-hdr histograms get jgMatlab's plotmean, which pRFPlotROI calls when it is on the path
  (it is on the user's): an arrow at the mean from 2/20 to 5/20 of the height below the top, and
  the mean with two decimals more than its leading zeros; arrow.m sizes the head in pixels, here
  it is 1/20 of the height. The histograms' y limits: 0 to the largest count rounded up to
  MATLAB's ticks (the plotmean positions depend on them).
* **'gaussian-elliptical'** (mrPyTools' own rfType): the title adds sigmaRatio and theta,
  pRFPlotROI draws each RF's 1-SD ellipse from the voxel's overlays instead of the circle (the
  circle where theta is NaN; a voxel refitted with Shift shows its new shape), and a voxel
  fitted now gets the model's seven overlays: "the port's own rfType 'gaussian-elliptical'"
  above, its paragraph "The application side". The other rfTypes as MATLAB's.
* **hrfType 'GLMsingle library'** (mrPyTools' own HRF option): a stored voxel's model is
  computed with its d.hrfIndex, the HRF panel draws that kernel (sampled at the frame period, as
  MATLAB's panel the canonical gamma) titled "HRF k of 20 (GLMsingle)", and a voxel fitted now
  sets the hrfIndex overlay too: "the port's own HRF option 'GLMsingle
  library'" above, its part "The application side of the HRF option". The canonical HRF as
  MATLAB's.

#### The plugin

`plugins/pRFv2.py` (loaded at start when selectedPlugins names 'pRFv2', listed in Edit > Select
Plugins with pRFv2Plugin('help')): Analysis > 'pRF Analysis (v2)' right after Correlation
Analysis (mlrAdjustGUI 'add','menu'), the interrogators pRFFit (pRFv2Plugin's 'add',
'interrogator') and pRFPlot (the overlays'), pRFMergeParams.

## The model detrended like the data (2026-12-06)

concatTSeries removes each run's linear trend from the data before its high-pass filter -- 'Detrend
and highpass' (its default: concatTSeries.m:318 -> eventRelatedHighpass.m:149-150) and 'Detrend
only' (concatTSeries.m:320 -> detrendTSeries, :517-520), both eventRelatedDetrend, the slope only
-- and projectOutMeanVector detrends every series it projects (projectOutMeanVector.m:164). The
analyses that rebuild the model with the concatenation's filtering apply the filter and the
projection to its columns but not the detrend: eventRelated's makescm (makescm.m:94-108),
eventRelatedGlm's makeglm (makeglm.m:52-59), GLM_v2's makeDesignMatrix (makeDesignMatrix.m:107-121).
MATLAB's own pRF does detrend the model (pRFFit.m:953-985 applyConcatFiltering, gru pRFv2's
pRFFit.m:1047-1079). Model and data then see different linear operators, and the estimates are
biased. The user's decision (2026-12-06, final): **fix by default, `matlab=True` reproduces
MATLAB** -- amplitudes and r2 then differ from MATLAB-made analyses: by 0.2 to 1.4 % on average
(the response peaks, eventRelated) when a run's events go on to its end or nearly, by 7 % on
average and up to 21 % ('Detrend and highpass'; 'Detrend only' 21 % and up to 36 %) when they stop
two thirds into each run (below).

The size, simulated by tools/model_detrend_simulation.py (`--designs 200`, `--projection`;
noise-free, so that only the model differs; 4 runs x 160 frames, TR 1.5 s, cutoff 0.01 Hz, 3
conditions with canonical responses -- a difference of gammas over 25 s, 17 frames, peaks 1, 0.8
and 0.6 % --, an event every 12-24 s; the data processed as concatTSeries processes them, each
run's baseline set so that the percent-signal conversion divides every run by the same mean: the
port's estimates are then the truth to 5e-13 and MATLAB's bias is isolated; 200 designs, 600
response peaks, per layout). Response peaks of MATLAB's model against the truth, mean (range):
eventRelated, 'Detrend and highpass' -0.17 % (-3.1 to +2.0) with events up to the run's end,
-0.33 % (-2.8 to +1.7) when the last 18 s are blank, -7.2 % (-21.3 to -0.7) with the events (every
9-15 s) in the first two thirds of each run and the rest blank, the shape tilted (the error grows
by 11.5 % of the peak from the first frame of the response to the last); 'Detrend only' -0.73 %
(-4.5 to +2.2), -1.4 % (-7.1 to +2.2), -21 % (-36 to -10, tilted by 27 %); eventRelatedGlm's
canonical betas, 'Detrend and highpass' -0.07 % (-1.4 to +0.8), -0.32 % (-1.9 to +0.5), -2.5 %
(-9.7 to +0.5), 'Detrend only' -0.13 % (-2.8 to +3.2), -0.79 % (-5.9 to +2.9), -19.6 % (-35 to
-9). The misfit also enters the residual -- larger standard errors, smaller r2: on these
noise-free data MATLAB's deconvolution leaves 0.05 %, 0.12 % and 3.3 % of the signal's variance
unexplained ('Detrend and highpass', by layout; up to 4.6 %), 0.33 %, 0.79 % and 11 % ('Detrend
only'; up to 14 %). With a projected mean vector (`--projection`; layouts 'spread' and 'tail'):
'Detrend and highpass' MATLAB -0.48 % (-3.2 to +2.5) and -0.45 % (-3.6 to +2.0), pRF's rule -- the
detrend before the filter only -- -0.29 % (-1.7 to +0.7) and -0.12 % (-1.3 to +0.9); 'None' with a
projection (the data detrended by projectOutMeanVector alone) MATLAB and pRF's rule -0.77 % (-4.6
to +2.3) and -1.4 % (-7.0 to +2.6); the port's model exact in every case -- for the voxels the
projection reached (next paragraph). (The main session's first simulation, random 3-condition
designs of the same size, found -1.4 % on average and up to -4.3 %, events early in a run with a
blank tail the worst, and -10 to -20 % with 'Detrend only'.)

**Voxels outside the projection's target ROI.** projectOutMeanVector detrends and projects only
the voxels of its target ROI (projectOutMeanVector.m:164-180; the target 'Whole scan' --
projectOutMeanVectorParams.m:49-51, an empty targetROI -- takes every voxel); the others keep
concatTSeries' filtering alone. The analyses fit one design to every voxel -- MATLAB's applies the
projection to all of them as well -- and concatInfo does not record which voxels the target held
(`concatInfo.projection{r}` keeps sourceName and sourceMeanVector only, concatTSeries.m:424-425),
so the port cannot give those voxels a design without the projection's detrend: their design
carries a detrend (and, as in MATLAB, a projection) their data never got. The consequence is not a
bias. Each of the two steps removes from every column one direction -- the run's ramp (the
detrend leaves each column without slope, so orthogonal to the centred ramp) and the unit mean
vector u (detrended and demeaned by projectOutMeanVector, so orthogonal to the ramp and to the
constant) -- and the final columns are orthogonal to both; the data's component along them is then
orthogonal to the model and goes into the residual instead of the estimates: with X the columns as
these voxels' preprocessing makes them and M = C P D X the design (C the mean removal), M'(CXb -
Mb) = 0, so the least-squares estimates of noise-free data CXb are b exactly, for any design (with
noise, unbiased). Simulated on the designs above (tools/model_detrend_simulation.py's designs,
truths and concatInfos with a projection, 200 designs a layout, the data of a voxel outside the
target processed without the projection): the port's estimates for these voxels are the truth to
4e-13 in every case, MATLAB's exact after 'None' (where neither data nor design is detrended) and
biased as without a projection otherwise ('Detrend and highpass' early -6.8 %, 'Detrend only' early
-21.5 %). What the extra steps change is the residual: the signal's share along the run's ramp and
along u is counted as unexplained -- 1 - r2 of the noise-free data with the port's design 0.40 to
0.49 % ('Detrend and highpass', by layout; up to 2.4 %), 0.66 to 2.7 % ('Detrend only'; up to
7.6 %), 1.0, 1.7 and 21 % ('None'; up to 28 % with the events early in each run, whose responses
carry a large ramp), MATLAB's 0.43 to 3.4 %, 1.0 to 12.5 % and 0.66 to 2.2 % -- and the design's
columns, shorn of those components, carry less information: the unscaled standard errors
(sqrt(diag(inv(M'M)))) larger than with the projection-free design by 0.5 to 3.1 % on average (up to
14 %, 'None' early), MATLAB's by -1.4 to 5.8 % (up to 26 %). (With a target of 'Whole scan' there
are no such voxels.) GLM_v2's noise model makes the same assumption for the degrees of freedom
(section "Concatenate: projectOutMeanVector", "Consumers of concatInfo.projection, and the
statistics").

Tested by tests/test_model_detrend.py: the rule for every filterType; literal transcriptions of
makescm.m and makeglm.m (tests/test_glmv2_design.py's of makeDesignMatrix.m) are the port's designs
with `fix_detrend=False` -- for 'Detrend and highpass', 'Detrend only', a high-pass filter without a
detrend (made by hand: concatTSeries offers none), no filtering and an old concatInfo with and
without a filter, with and without a projection -- and the fixed designs those literal ones with the
data's detrends inserted; noise-free concatenations processed by a literal transcription of
concatTSeries' steps: the port's eventRelated, eventRelatedGlm and GLM_v2 estimates are the truth
(to 1e-9), MATLAB's model biased exactly where a detrend reached the data; end to end on a session
(analysis/concat.py, the three drivers both ways, their records, eventRelatedPlot's error bars --
also of an ROI that is not loaded); old-style concatenations (concatInfo without filterType,
params.filterType 0 / 1 / 2 in the .mat file) read as the new ones by every driver, GLM_v2's noise
model included, and an old 'Detrend only' one without its params as not detrended;
GLM_v2's Recompute of an erAnal keeps its model, the record's version, Recompute's warning for a
'corrected' without one and Merge's for analyses computed another way (tests/test_glmv2_analysis.py,
test_reconcile.py); Show Design draws the design of the statistics asked for
(tests/test_glmv2_dialogs.py); the analyses' `matlab=True` reaches getStimvol
(tests/test_eventrelated.py), glmContrastPlot and roisConfidenceInterval rebuild the events as the
analysis' record says (tests/test_glmv2_interrogators.py). Every comparison with
MATLAB's output runs MATLAB's model (`matlab=True`, `fix_detrend=False`) and checks that the default
differs where the concatenation detrended (tests/test_eventrelated.py, test_glm_reference.py,
test_glmv2_reference.py, test_glmv2_analysis_reference.py, test_glmv2_design.py,
test_glmv2_statistics.py). The numbers of the paragraph on the voxels outside a projection's target
ROI came from an ad hoc run on the tool's designs (2026-12-06, not kept in tools/); their exact
estimates and r2 below 1 are tested for every filterType (tests/test_model_detrend.py).

| MATLAB behaviour | mrPyTools | where |
|---|---|---|
| FIX (data; the user's decision, 2026-12-06): makescm with applyFiltering (eventRelated's default) filters and projects each run's columns, then removes their mean -- without the detrend concatTSeries applied to the data before its filter, or projectOutMeanVector's before its projection | the columns go through the data's steps in the data's order: the run's detrend (eventRelatedDetrend, the slope only; when the concatenation detrended, next rows), the filter, projectOutMeanVector's detrend and the projection (the steps of the target ROI's voxels; for the others, the paragraph "Voxels outside the projection's target ROI": unbiased all the same), the mean removed. applyFiltering off: nothing of concatInfo, as before. `event_related(..., matlab=True)` / `make_scm(..., fix_detrend=False)`: MATLAB's makescm | analysis/eventrelated.py `make_scm` |
| FIX (data): makeglm removes each column's mean, downsamples and filters (makeglm.m:52-59) -- no detrend | the run's detrend before the filter and the mean removed after it (the data's mean is removed by getr2's / getGlmContrast's percent conversion); `event_related_glm(..., matlab=True)` / `make_glm(..., fix_detrend=False)`: MATLAB's. makeglm applies no projection (MATLAB's, unchanged: the old GLM's model of a projected concatenation still lacks the projection, and so its detrend) | analysis/glm.py `make_glm` |
| FIX (data): makeDesignMatrix removes the mean, filters with highpassDesign, projects with projectOutGlobalComponent -- no detrend | with highpassDesign ("applies to the design matrix the high-pass filter that has been applied to the individual scans") the run's detrend before the filter -- for a 'Detrend only' concatenation too, whose dialog shows no highpassDesign row (getGlmScanParamsGUI.m:178-194 shows it only for a concatInfo with a filter) and keeps its default 1 --; with projectOutGlobalComponent projectOutMeanVector's detrend before the projection; then the mean removed. One more switch of the statistics (`statistics_switches`' `fix_detrend`, off with `glm_analysis(..., matlab=True)`), recorded as the others; Show Design (plotExperimentalDesign) draws the design the analysis will be computed with -- the default's in the default dialogs, MATLAB's (no detrend, events spilling into the next run) in those of `glm_analysis(..., matlab=True)` and of Recompute of an analysis recording 'matlab' (`glm_analysis_gui(..., matlab=...)`; it drew the default design always). The highpassDesign row's help says that it switches the detrend too (the port's addition after MATLAB's text, getGlmScanParamsGUI.m:183, `HIGHPASS_DESIGN_HELP_ADDITION`; saved with the analysis' paramInfo, which the MATLAB reference test of the dialogs compares less this addition) | analysis/glmv2/design.py `make_design_matrix`, analysis.py, dialogs.py |
| When a concatenation detrended: concatTSeries applies eventRelatedHighpass or detrendTSeries by its filterType, compared lower-case, and nothing for any other text, with a message (concatTSeries.m:317-322); it writes concatInfo.filterType for every concatenation (:419) and saves its params beside concatInfo (:483, `save(...,'evalstr','params','concatInfo')`). An older concatTSeries (2008-05 to 2013-08 by the review of 2026-12-06: mrTools commits d4a3ae36 to ad2323d4, not checked here -- no git history in the sandbox) wrote no concatInfo.filterType and kept params.filterType as a number: 0 no filtering, 1 eventRelatedHighpass, 2 detrendTSeries -- an old 'Detrend only' concatenation has neither a filterType nor a hipassfilter in concatInfo, yet its data were detrended. pRFFit detrends the model when concatInfo has no filterType or one containing 'detrend' (pRFFit.m:961: "if concatInfo does not say what it did") | `concat_detrended(concatInfo, filter_type)`: 'Detrend and highpass' and 'Detrend only' in any case -- pRF's rule on every filterType concatTSeries' dialog offers; any other text not (concatTSeries filtered nothing; pRF's rule would detrend an unknown text containing 'detrend'). The filterType is concatInfo's when it is a text; **otherwise params.filterType of the concatenation's .mat file** (`scan_filter_type(v, scan, group)` / `concat_filter_type(concatInfo, params)`: 0, 1, 2 as 'None', 'Detrend and highpass', 'Detrend only' -- `FILTER_TYPE_CODES` --, a text as it is), resolved in the prepare stage of eventRelated, eventRelatedGlm, GLM_v2 (its design and its noise model; the file is read once, with percentSignal) and roisConfidenceInterval, and in GLM_v2's Show Design, and handed to the design builders (`filter_type=`) and to `preprocessing_noise_model(..., filter_type=)`. Only when the file holds no params (or none with a readable filterType, or no file): detrended exactly when concatInfo holds a hipassfilter -- written only from eventRelatedHighpass's output (concatTSeries.m:415-417), which detrends every series before filtering it; without one nothing shows a detrend (pRF's rule detrends whenever filterType is missing). The same reading for GLM_v2's noise model of the effective degrees of freedom (statistics.py `preprocessing_noise_model`), so that an analysis' design and degrees of freedom agree. A scan that is not a concatenation: not detrended -- its data are not either (getr2 and getGlmStatistics only remove the mean): no change | analysis/eventrelated.py `concat_detrended`, `scan_filter_type` |
| (no record) | eventRelated's and eventRelatedGlm's params now record how they were computed, as GLM_v2's do: `params.mrpytoolsStatistics` 'corrected' or 'matlab' (MATLAB ignores the field; a record, not a parameter: one given in the params is replaced) -- and every analysis that writes the record, GLM_v2's included, writes its version, `params.mrpytoolsStatisticsVersion` 2 (`STATISTICS_VERSION`; eventrelated.py `record_statistics`): 'corrected' changed its meaning on 2026-12-06 -- a GLM_v2 analysis recorded 'corrected' before then (no version) was computed with MATLAB's undetrended design. Read by GLM_v2's View/Modify Params & Recompute, which recomputes an erAnal or a glmAnal with the model it records (an analysis without the record -- MATLAB's, or one the port made before 2026-12-06 -- with the default); a 'corrected' without a version is recomputed with the current default -- the design detrended like the data -- after a warning, before computing, that names the scans whose design that changes (a concatenation detrended by concatTSeries with highpassDesign, or projected with projectOutGlobalComponent; nothing is said when none is) and how to keep MATLAB's model (`glm_analysis(..., matlab=True)`, MATLAB's statistics everywhere: Recompute itself follows the record), and it is recorded with the version. saveAnalysis' Merge (defaultMergeParams, analysis/reconcile.py `statistics_merge_warning`): when the saved analysis and the new one were computed another way -- another record or version; no record counts as 'matlab' (MATLAB's model and statistics) -- and the merged analysis keeps saved scans, a warning names both records and those scans; the merge is MATLAB's (the new params, so the new record, over all the scans); only an analysis' params (with scanNum or scanList) are compared -- Combine/Transform Overlays' overlay params carry a record of the same name with another meaning (which of its functions' arithmetic made the values). The plots draw from the analysis' stored design (d.scm) and so follow how it was computed: glmPlot, projectOutMeanVectorPlot's event-related row, eventRelatedPlot's error bars (next row) | eventrelated.py, glm.py, glmv2/analysis.py, reconcile.py |
| eventRelatedPlot's 'Compute error bars' button (eventRelatedPlotComputeErrorBars, eventRelatedPlot.m:353-414): the ROI's voxels with r2 above the cutoff averaged into one series, getr2timecourse with the analysis' d.scm; MATLAB fails on a scan with junk frames (loadROITSeries returns every frame, the design one row per frame after them) and when no voxel passes: `yowsa = meanTimecourse` (:394) errors on the undefined mean before its message '(eventRelatedPlot) No voxels met r2 > ...' (:396) | ported as API (the button is not in the graph window, as before): `event_related_error_bars(v, scan, roi, cutoffr2)` and `event_related_plot(..., error_bars=True)`, which adds them to the ROI panel (MATLAB's hold on); MATLAB's `>` cutoff; the junk frames dropped; no voxel: the message MATLAB never reaches is printed, nothing drawn, None; an ROI that is not loaded (by name, struct or number): '(eventRelatedPlot) ROI ... is not loaded in the view', None | plot/interrogators.py |
| roisConfidenceInterval's single-event designs (makeDesignMatrix, makescm) | detrended like the data, unless `matlab=True` or the analysis records MATLAB's statistics; an old concatenation's filterType from its .mat params (as the analyses) | plot/roiconfidence.py |
| The analyses with the port's `matlab=True` (eventRelated, eventRelatedGlm, GLM_v2's glmAnalysis and its dialogs) called getStimvol with its defaults: a concatenation with a run lacking its stimfile, whose events MATLAB misplaces (stimfiles taken in order: section "Fixed on purpose", its row on a concatenation whose runs do not each have exactly one stimfile), was refused -- `event_related(..., matlab=True)` raised where MATLAB computes | `matlab=True` reaches getStimvol (`get_stimvol(..., matlab=True)`: MATLAB's events); without it getStimvol's defaults and analysis/stimvol.py's module switches decide, as before. The interrogators that rebuild an analysis' events -- glmContrastPlot's deconvolution of the GLM's fit (glmContrastPlot.m:60-73) and roisConfidenceInterval (its getStimvol and its GLM dialogs) -- rebuild them as the analysis' record says (eventrelated.py `analysis_matlab_mode`): MATLAB's for an analysis MATLAB made (no record) or one recording 'matlab' -- the events its estimates were fitted to: a click on a MATLAB-made analysis of such a concatenation draws instead of raising, with a warning once per interrogator, analysis and scan (`note_matlab_events`) that says so and how to have each run's events in their run --, the port's for 'corrected' (which could not have been computed so: the refusal); roisConfidenceInterval's own `matlab=True` asks for MATLAB's whatever the record | analysis/eventrelated.py, glm.py, glmv2/analysis.py, glmv2/dialogs.py, plot/interrogators.py, plot/roiconfidence.py |
| makeglm reads `d.concatInfo.hipassfilter` unconditionally (makeglm.m:35): a 'Detrend only' or 'None' concatenation has none, and eventRelatedGlm fails | (the port's existing crash fix, documented now) no filter, in both modes; with the fix the detrend still applies to a 'Detrend only' concatenation | analysis/glm.py |
| Not changed (pRF, which follows MATLAB's pRFFit): applyConcatFiltering detrends by pRF's rule but leaves out projectOutMeanVector's detrend, so a projected concatenation's model still differs from its data (the bias above: up to 1.7 % with 'Detrend and highpass', 7 % with 'None') | as MATLAB (analysis/prf: a candidate for the same fix) | -- |
| tools/glmv2_null_simulation.py's documented rates (section "GLM_v2 analysis: design, HRFs and statistics") were made with MATLAB's designs | the tool keeps them (`fix_detrend=False`), so its rates and tests/test_glmv2_statistics.py's run of it stand; the effective degrees of freedom model the noise for any design, the detrended one too | tools/glmv2_null_simulation.py |
| The event-related dialogs: getEventRelatedVarname's per-scan dialog (and eventRelatedGlmGUI's) has no title (getEventRelatedVarname.m:118, eventRelatedGlmGUI.m:222), so mrParamsDialog names it 'Set parameters' (mrParamsDialog.m:122-123); the scan list is `selectInList(view,'scans')` (eventRelatedGUI.m:73, eventRelatedGlmGUI.m:109): 'Choose Scans' (selectInList.m:16, 63-64) | the same titles (they were 'Event Related Parameters' and 'Select Scans'); the other titles were MATLAB's already ('Event Related Parameters', 'GLM parameters', 'Input contrast to compute', 'hrfModel:hrfDiffGamma', dispParams' 'Event Related parameters'). Not changed: the scan list is a plain list -- entries '1: description' where selectInList has '1:description (file)' and an 'All' entry, every scan ticked where selectInList ticks the current one | analysis/eventrelated.py, glm.py |

## mrInit's dialogs and `mrpytools init` (2026-12-04)

MATLAB's mrInit (mrLoadRet/Init/mrInit.m), typed at the MATLAB prompt in the session folder, shows
two mrParamsDialogs -- 'Initialize session for mrTools' and 'Choose group parameters' -- and writes
mrSession.mat and Readme.txt. The port's `mr_init` (core/mrinit.py; its files compared with
MATLAB's by tests/test_phase1_reference.py) was reachable from Python only, where its dialogs answer
their defaults (defaultParams=1); `mrpytools init [session]` now shows both. Checked against the
MATLAB sources (mrInit.m:136-179 and 286-314, mrParamsDialog.m:496-716, mrParamsSet.m,
mrParamsGet.m, buttondlg.m): tests/test_mrinit.py drives the group dialog's callbacks through
core/ui.py's FieldCallbacks as QtUI does, tests/test_gui.py (its last tests, on the Mac) the Qt
dialogs and the program.

| MATLAB | mrPyTools | File |
|---|---|---|
| `mrInit` at the MATLAB prompt, in the session folder | `mrpytools init [session]` (default: the current folder; also `python -m mrpytools.gui.initapp`). Before Qt starts the folder is checked: it must hold Raw/TSeries and -- unless it holds an mrSession.mat already, from which mrInit takes the scans -- at least one NIfTI image whose name has no '.' other than the extension's (mlrImageGetAllFilenames ignores the others), and no compressed one (x.nii.gz: below); otherwise what is wrong and the layout expected (Raw/TSeries, Anatomy, Etc) go to stderr, nothing is created, exit status 1 (MATLAB shows the session dialog first, then says '(mrInit) Could not find any valid scans in Raw/TSeries'). The dialogs stand alone (no main window); mrInit's messages go to stderr and to the log (~/Library/Logs/mrpytools/mrpytools.log); an error opens the error dialog with its traceback. It writes what `mr_init` writes, only in the session given. Scripts keep `mr_init` | gui/initapp.py, cli.py |
| 'Choose group parameters': its `group=scanNum` rows show the scan picked with the scanNum stepper; mrParamsDialog's buttonHandler keeps what each row shows for the scan it showed and shows the new scan's (mrParamsDialog.m:609-686); mrParamsSet sets every scan's value of a grouped row | MATLAB's rows, help texts and order, and what the user sees is MATLAB's: core/mrinit.py MrInitGroupDialog keeps the per-scan values, and its rows' callbacks show a scan's values through `mlr.ui.params_set` (QtUI's field callbacks; the generic dialog has no per-scan table of its own, as for motion compensation); the stimFile popup -- a list per scan -- is switched by the dialog itself, each scan's choice kept. In MATLAB only junkFrames has a callback; here scanNum, description, nFrames and stimFile have callbacks of the class too, so Return in description, nFrames or junkFrames commits the text and keeps the dialog open (the dialog's rule for a field with a callback; MATLAB's figure, whose Return = OK does not see keys typed into an edit box, does the same). Without a GUI the dialog answers scan 1's values, and the group params are exactly mrParamsDefault's, as before | core/mrinit.py |
| mrInitJunkFrames: nFrames(scanNum) = totalFrames - junkFrames, shown by mrParamsSet | the same | core/mrinit.py |
| 'Copy parameters' (mrInitCopyParameters): buttondlg of the scans' names; each scan ticked gets the description and junkFrames of the scan shown and nFrames = its own totalFrames - junkFrames; the stimfile is not copied; the scan shown, when ticked, has its nFrames reset; the button keeps the callback's output, the params struct, as its value after any press -- Cancel included: mrInitCopyParameters returns its input when buttondlg's answer is empty (mrInit.m:295) and buttonHandler stores what the callback returns (mrParamsDialog.m:544-548) --, so the params returned hold that struct as 'copy' once the button was pressed | the same, the list through `mlr.ui.select_from_list` (Cancel, the close button or OK with nothing chosen changes nothing; MATLAB's buttondlg gives [], zeros(0,1) or all zeros: the same); the params' 'copy' is '' whether the button was pressed or not (mrParamsDefault's; nothing reads it) | core/mrinit.py |
| an edit box commits its text when the user clicks another control: its callback runs before the control's | the parameter dialog commits the text typed into its focused field and not committed (QLineEdit.isModified) before an arrow, a push button, OK, a checkbox or a popup acts -- the arrows are QToolButtons, which take no focus when clicked on every platform, and push buttons, OK, checkboxes and popups take none on macOS, so the field's editingFinished does not come first: a description typed for scan 1 and then the scan stepper clicked was lost, 'Copy parameters' copied the old text, a modeless dialog's OK callback read the old value (the hide commits the field after it), and a checkbox's or popup's callback ran before the text's. A popup's entry chosen from the list that the commit then switched (the commit changed the field the popup is contingent on: MATLAB's popup opens with the new list) is selected in the new list if it is there, and dropped if not. The commit runs the field's callbacks, which may end the dialog -- a modeless dialog's callback can cancel, close or replace it --: the control then does nothing more (no OK callback after the cancel callback, no OK noted over a Cancel; a push button, an arrow, a checkbox or a popup does nothing on the dialog that went). set_values' changes (mrParamsSet) commit nothing. Nothing happens when no typed text is pending. The field whose own arrow is clicked is not committed first: the arrow steps from the text typed (one callback; MATLAB makes two, the commit's and the step's) | gui/paramsdialog.py |
| buttonHandler calls the dialog's callback and the used control's own callback at every edit that gives a value, changed or not (mrParamsDialog.m:694-716; an invalid number puts the old one back and calls nothing, :589-597) | the dialog calls back only when an edit changed the value, and core/ui.py FieldCallbacks calls the callbacks of the fields whose values changed since the round before -- NaN now counting as the same as NaN in both (2026-12-05). Before, a field holding NaN (a frame count read from an mrSession.mat, 'nan' typed) changed at every round: in mrInit's group dialog a scan switch then ran the callbacks of the NaN fields with the old scan's rows, which wrote them into the new scan's -- junkFrames' also showed the new scan's nFrames as NaN, which was then saved --, and an nFrames typed while junkFrames was NaN snapped back to NaN. MrInitGroupDialog also takes nothing from description, nFrames and junkFrames in the round of a scan switch, whatever looks changed (MATLAB runs no field callback then; the round's values are the old scan's rows); stimFile's callback still keeps the new scan's popup choice | core/ui.py, gui/paramsdialog.py, core/mrinit.py |
| a key typed into an edit box never reaches the figure, whose KeyPressFcn makes Return OK and Esc Cancel: Esc in an edit box does not cancel the dialog | Esc typed into a text field of a modal parameter dialog cancels the whole dialog (QDialog's Esc: _LiveLineEdit swallows only Return) -- what every modal dialog of the port has always done, documented, not changed; a modeless dialog ignores Esc everywhere, as MATLAB's | gui/paramsdialog.py |
| mrSession.mat exists: askuser('(mrInit) mrSession.mat already exists. Overwrite?'); No saves nothing and says nothing | `mr_init(..., overwrite=None)` (the default) asks -- No without a GUI --; `overwrite=True` replaces the file without asking (the old one becomes mrSession.old.mat, as for Yes), `overwrite=False` never replaces it (0 and 1 count as False and True; anything else -- `overwrite='no'` would be true -- raises TypeError before anything is asked or read); when the old file is kept: '(mrInit) mrSession.mat already exists and was not overwritten: nothing saved' | core/mrinit.py |
| a scan whose junkFrames + nFrames exceed its frames is saved without a word (the analyses take frames junkFrames+1 to junkFrames+nFrames of its time series -- averageTSeries.m:174, loadScan.m:111, motionComp.m:223, ... --: past its last frame, an indexing error) | saved as given, with a warning per such scan: '(mrInit) Scan 2 (run02.nii): junkFrames 8 + nFrames 168 = 176 is more than its 168 frames' (its frames: the file's dim(5); 1 for a 3-D image: 'its 1 frame') | core/mrinit.py |
| a scan whose junkFrames or nFrames is NaN, Inf or negative is saved without a word (NaN + nFrames is never more than the frames) | saved as given, with a warning per such value instead of the one above: '(mrInit) Scan 2 (run02.nii): nFrames NaN is not a number of frames' (or junkFrames) (2026-12-05) | core/mrinit.py |
| fixFramePeriods: a frame period below 0.01 s or above 100 s brings askuser('Abnormal frame periods have been detected ...'); No keeps them, says nothing and saves them -- also the answer without a GUI, which a script never sees: a TR stored in ms (1500 s) went into mrSession.mat silently | the same question; when the answer is No, mrInit warns '(mrInit) Abnormal frame period(s) kept as they are: run01.nii 1500 s, run02.nii 0.0015 s' (each file and its frame period, %g); Yes rewrites the headers as before. importTSeries' use of fixFramePeriods says nothing, as before (2026-12-05) | core/mrinit.py |
| mlrImageGetAllFilenames ignores a file with a '.' in its name other than the extension's (mrInit lists no scan of it) and proposes a name ending in '.hdr' (mlrImageGetAllFilenames.m:73), which for a single-file NIfTI makes a file that is listed but cannot be read | the proposed name keeps the file's own extension ('bold_2_5mm.nii' for 'bold_2.5mm.nii'): "Fixed on purpose" at the top of this file (2026-12-05) | io/mlrimage.py |
| a compressed scan, x.nii.gz with no x.nii beside it: mlrImageGetAllFilenames lists it and mrInit makes a scan of it without a word, but its time series cannot be read afterwards -- cbiReadNiftiHeader: 'No support for zipped NIFTI-1 format under Matlab' -- and mrSession.mat names the .gz file | `mr_init` saves it as given, with a warning per such scan ('(mrInit) Scan 2 (run02.nii.gz) is a compressed NIfTI file: its time series cannot be read (in MATLAB neither). Decompress it in Raw/TSeries (gunzip) and make the session again'); `mrpytools init` refuses such a folder before its dialogs (what is wrong, with gunzip, on stderr; nothing created; exit status 1). Reading it raises io/nifti.py's 'No support for zipped NIFTI-1 format (as in cbiReadNiftiHeader)', as before | core/mrinit.py, gui/initapp.py |
| mrInit returns to the prompt | `mrpytools init`'s last line, on stdout, says what happened, decided from mrSession.mat before and after: '(mrInit) Saved <session>/mrSession.mat with N scan(s) in group Raw. Open the session with: mrpytools gui <session>' (exit status 0); '(mrInit) Cancelled: nothing saved in <session>', '(mrInit) Nothing saved: <session>/mrSession.mat was kept as it was' or '(mrInit) Nothing saved in <session> (see the messages above)' (exit status 1); after an error '(mrInit) Stopped by an error ...' (1) -- and when the error came after Yes to 'Overwrite?' had moved the old file to mrSession.old.mat (the save failed: a full disk), '(mrInit) Stopped by an error after moving mrSession.mat to mrSession.old.mat: the session has no mrSession.mat now (see the error above)' (2026-12-05; it said 'nothing saved') | gui/initapp.py |
| Ctrl-C in MATLAB's command window interrupts the running mrInit | `mrpytools init`: Ctrl-C in the terminal ends the program at once while mr_init runs -- SIGINT's default action for that time, the handler before put back afterwards: Python's own handler only sets a flag, which nothing reads while a dialog waits in Qt's event loop, and the KeyboardInterrupt then came at the next Python call as an error report. Nothing is written before the dialogs end, and the writes take milliseconds; no last line is printed then (2026-12-05) | gui/initapp.py |
| (mrLoadRet in a folder without mrSession.mat: no window) | `mrpytools gui` there says how to make one: 'To create a session from the NIfTI files in <session>/Raw/TSeries: mrpytools init <session>' | gui/app.py |

## setStimfile: linking stimfiles to scans (2026-12-05)

The lab's setStimfile (gru/mrTools/setStimfile.m, in the gru repository, not in mrTools), typed at
the MATLAB prompt in a session folder, prints groupInfo('Raw') and one line per mgl stimfile of
Etc (`yymmdd_stimNN.mat`) with the scans of group 1 linked to it, then asks 'Enter association
array or (y to accept current, q to quit): ' until y; each scan of group 1 then gets its stimfile
(viewSet stimFileName) and mrSession.mat is saved. The port: src/mrpytools/edit/setstimfile.py,
with groupInfo's printout as edit/info.py `group_info_lines`. MATLAB's traps are fixed by default
without a switch (an interactive tool; the user's decision of 2026-12-05); MATLAB's texts are kept
wherever the behaviour is the same. Checked against the MATLAB sources (setStimfile.m,
groupInfo.m, viewGet.m, viewSet.m): tests/test_setstimfile.py (literal transcriptions of
listStimfiles' and groupInfo's sprintf's), tests/test_cli.py, tests/test_gui.py (its last tests,
on the Mac); against MATLAB itself: validation/setstimfile_check.m and
tests/test_setstimfile_reference.py (README.md). A review the same day found the traps of the
rows marked "(review)", fixed. Two additions of the port at the user's request of 2026-12-06 (rows
marked "(2026-12-06)"): a flag for a stimfile whose volume count does not match its scan, and the
guess by order skipping a stimfile with too few volumes, as mrInit's stimFile list does.

| MATLAB | mrPyTools | File |
|---|---|---|
| `setStimfile` at the MATLAB prompt, in the session folder (pwd) | three ways in: `mrpytools set-stimfile [session]` (default: the current folder) -- the listing and the question in the terminal, what the core says printed too; exit status 0 saved, 1 nothing saved (q, end of input, no stimfiles, no scans, the save refused or failed: see the save's row), 2 no such folder or no mrSession.mat (said on stderr, with the `mrpytools init` command), 130 after Ctrl-C ('(setStimfile) Interrupted: nothing saved'); `set_stimfile(session_dir=None, association=None)` for scripts -- with `association` (one entry per scan of group 1: a stimfile number, 0 for none, -1 to keep the scan's current link, a file name, '' for none, the scan's current link as stored to keep it, or the text of an answer such as '[2 1 0]') it prints the listing and saves without a question, and raises ValueError before printing or saving anything when the association does not fit; Edit > Scan > Set Stimfiles... in the mrLoadRet window (next row) | cli.py, edit/setstimfile.py |
| (no menu item) | Edit > Scan > Set Stimfiles..., port only, right after Unlink Stimfile (registry name 'setStimfile', `writes_session`: a window opened with --read-only refuses it before the dialog, with the status-bar message 'Set stimfiles: not run -- the session is open read-only ...'; a script calling `set_stimfiles_command` on a read-only session gets ReadOnlySessionError before the dialog): a modal dialog titled 'Set stimfiles for the scans of group 1 (Raw)' -- group 1 as MATLAB's, whatever group the window shows. Two rows per scan: 'ScanNN', a text, '<description>: <totalFrames> volumes' (groupInfo's own dialog row, groupInfo.m:120) -- with ' (not linked now)' added when the scan has no link and its popup starts on a stimfile by the by-order rule (a guess), or ' (linked now: <link>)' when its link is a stimfile's name without '.mat' (OK saves it with '.mat') --, then 'stimfileNN', a popup of None and every stimfile of Etc in MATLAB's order, each '<name>: [<volnum> vols] <starttime> (End: <endtime>)' (mrInit's stimFile popup's text) -- (2026-12-06) followed by ' -- fewer than the scan's <totalFrames>' or ' -- more than the scan's <totalFrames>' when the stimfile counted another number of volumes than this popup's scan has, junk frames included -- for a scan with totalJunkedFrames or a volTrigRatio ' -- fewer than the <n> volume pulses the scan needs' (the volume flags' row) --, and -- for a scan linked now to something that is no listed stimfile (next rows) -- 'Keep: <its link>' last, preset; each popup preset to the association setStimfile starts with (its guesses by order skip a stimfile with too few volumes: the skip's row). The dialog labels a row with its parameter name only, so the text row puts each scan's description and frame count right above its choice; every popup lists the stimfiles in the same order (a Keep entry after them), each flagged for its own scan -- in the entries, not in the text row, so that the flag follows the choice (a popup shows the entry chosen; a text row could only speak of the preset). OK links every scan's choice and saves mrSession.mat once (a kept link stays); Cancel changes nothing; no stimfile in Etc, or no scan in group 1: a warning, no dialog. The status bar: 'Set stimfiles: <k> of the <n> scans of group 1 linked to a stimfile'. The dialog's logic is Qt-free (SetStimfileDialog) | edit/setstimfile.py, plugins/builtin.py |
| the start (setStimfile.m:40-61): a scan's current stimfile when it has exactly one and that one -- its last path component, its extension made '.mat' -- is in the list (strcmp), else the scanNum-th stimfile, else 0 | the same for a scan not linked now -- (2026-12-06) the scanNum-th of the stimfiles the by-order rule does not skip (the skip's row) --, and for a link that is a listed stimfile's file name (or that name without '.mat': MATLAB's stripext rule, y saving the name with '.mat', which MATLAB's loader needs); a scan linked to anything else keeps its link (next row); kept per file rather than per number (the duplicate-number row) | edit/setstimfile.py |
| (review) a scan whose link is no mgl stimfile listed in Etc -- an event-times, AFNI or stimvol file of Etc (viewGet's stimfile types: viewGetLoadStimFile), several files (a scan copied with its originals' links), a file in a folder of Etc ('sub/261204_stim01.mat') or a link stored with a full path ('/elsewhere/Etc/261204_stim03.mat') -- gets the scanNum-th stimfile or 0, and a link in a folder or with a full path the top-level stimfile of the same name (only the last path component is compared); y saves that: the link replaced or removed without a word (a scan linked to Etc/events_run04.mat lost it) | the scan keeps its link unless another stimfile is chosen for it: the listing adds a line per such scan after the stimfiles' -- 'Scan 4 keeps its link events_run04.mat (not an mgl stimfile listed above)' ('... keeps its links a.mat, b.mat (not one mgl stimfile listed above)' for several) --, the help's example shows -1 for it, the dialog presets 'Keep: <link>', y and OK leave it as it is | edit/setstimfile.py |
| (review) the three help lines; the start's stimfile of a scan not linked now is the scanNum-th one, shown as if it were linked | MATLAB's three help lines, then the port's: 'One number for each of the 4 scans of group Raw, e.g. [1 2 3 0] (the association shown above); -1 keeps a scan's current link.' (for one scan: 'One number for the scan of group Raw, e.g. [1] ...; -1 keeps its current link.'); when the start guessed: 'Scans 1, 2 and 3 are not linked now: the stimfiles shown for them are a guess by order (scan n, the n-th stimfile).' ('Scan 2 is not linked now: the stimfile shown for it is a guess by order ...'); (2026-12-06) when the by-order rule skipped a stimfile at or before the turn of the last scan not linked now (the skip's row), the line ends instead '... a guess by order -- the stimfiles in order, one per scan, skipping 261211_stim03.mat (9 volumes, at most a tenth of scan 3's 128).', and when no stimfile is shown for any scan not linked now, 'Scan 1 is not linked now, and no stimfile is shown for it: the guess by order skipped 261204_stim01.mat (2 volumes, at most a tenth of scan 1's 20).'. -1 in an answer or a script keeps the scan's current link -- whatever it is: a listed stimfile (then listed with it), another link (a 'keeps its link' line), nothing for a scan not linked now | edit/setstimfile.py |
| (review) a stimfile numbered 00 ('261204_stim00.mat'): the help says 'Enter a 0 for a scan that is not associated with any stimfile', but the save's `find(0 == stimFileNums)` links it to every scan given 0 (and the listing shows them with it), and the start links it by order | 0 always means no stimfile; the by-order rule leaves that scan unlinked; a scan linked to it now shows -1 in the help's example (never a 0 meaning the file); the help adds '261204_stim00.mat has the number 00, which cannot be typed (0 means no stimfile): choose it in mrLoadRet's Edit > Scan > Set Stimfiles... or by name in a script (set_stimfile); -1 keeps a scan linked to it.'; the stimfiles' numbers in a refusal leave 00 out. (mgl numbers its stimfiles from 01: rare) | edit/setstimfile.py |
| listStimfiles' lines (`name->scans Time: start (End: end) Numvols: N Scan: nFrames...`, `name Time: ...`; each part only when myscreen has the field; the scans' nFrames, not totalFrames) | the same text (then, in scan order, the 'keeps its link' lines and the volume flags: next row) | edit/setstimfile.py |
| (2026-12-06) 'Numvols: N' is myscreen.volnum -- mgl adds one for every volume pulse it receives, junk frames included (mgl/task/tickScreen.m:63-72; only the pulses its ignoreInitialVols setting or a prescan ignores are not counted) --, while 'Scan: n' is the scan's nFrames, after the junk frames: a complete run with 8 junk frames shows 'Numvols: 128 Scan: 120', and nothing marks a stimfile that does not fit its run (a stopped run, missed or extra pulses, another run's stimfile). How many pulses a complete run counts is mrTools' own model of a stimfile and its scan, getStimvol's: it takes the stimfile's volume numbers as pulse numbers, turns them into volumes with the scan's volTrigRatio -- volumes per pulse, `v*r-(r-1)` (getStimvol.m:291-310; the lab's dofmrigru.m sets it from the acquisition, tSense or multi-shot, and CNaP's changeVolTrigRatio.m / meJunkedFrames.m set 1/nslices for a pulse per slice) -- and subtracts totalJunkedFrames, the frames discarded before the scan's file was made (meJunkedFrames.m sets 4), and junkFrames (getStimvol.m:344-353, loadScan.m:117-128): pulse 1 is the first of totalJunkedFrames + totalFrames volumes, so a complete run counts `(totalFrames + totalJunkedFrames) / volTrigRatio` pulses -- its totalFrames when it has neither. The pulses mgl ignored at the start come before pulse 1 in that model, so they are not part of it | port only, the user's request: MATLAB's lines unchanged, then -- with the 'keeps its link' lines, one line per scan in scan order -- a line for each scan whose stimfile in the association shown (linked now, guessed by order, typed, a script's) counted another number of pulses than a complete run of the scan (review of 2026-12-06: the plain comparison with totalFrames flagged every scan of a session with totalJunkedFrames or a volTrigRatio, the lab's CNaP sessions; within less than one pulse of an expectation that is no whole number counts as fitting) -- for a scan with neither the scan's totalFrames: 'Scan 3 has 128 volumes, junk frames included, but 261211_stim03.mat counted 9 (a stopped run, missed volume pulses or another run's stimfile?)', for more '... counted 12 (extra volume pulses or another run's stimfile?)' (a stimfile linked to several scans: a line per scan it does not fit); for a scan with totalJunkedFrames or a volTrigRatio 'Scan 2 has 236 volumes, junk frames included, plus 4 discarded before (totalJunkedFrames), at 2 volume pulses per volume (volTrigRatio 0.5): its stimfile should count 480 volume pulses, but 261204_stim02.mat counted 450 (a stopped run, missed volume pulses or another run's stimfile?)'; when the stimfile says mgl ignored pulses at the start (myscreen.ignoredInitialVols less what was left of ignoreInitialVols, as the lab's dofmricni reads it) the line ends ' -- mgl ignored the run's first 10 volume pulses (ignoreInitialVols) and did not count them'. A scan whose values give no expectation -- a volTrigRatio that is not one positive number, a totalJunkedFrames of several different numbers, no totalFrames -- is not compared, and said: 'Scan 1: the 3 volume pulses 261204_stim01.mat counted are not compared with the scan, as its volTrigRatio is not one positive number ([2  2])'. After MATLAB's lines rather than after each stimfile's own line, so that MATLAB's block stays as MATLAB prints it and every port line is one per scan, as the 'keeps its link' lines. In the dialog an entry whose stimfile does not fit that popup's scan ends ' -- fewer than the scan's 128' or ' -- more than the scan's 10', for a scan with totalJunkedFrames or a volTrigRatio ' -- fewer than the 480 volume pulses the scan needs' (the dialog's row). Never flagged: a stimfile without a count (no myscreen, no volnum) and a kept link -- event-times, AFNI and stimvol files have no volume count. The flags change nothing: y and OK save what is shown. tests/test_setstimfile_reference.py leaves the flag lines out of its comparison with MATLAB's printout by their exact form (`_without_volume_flags`) and checks them separately | edit/setstimfile.py |
| (2026-12-06) the start's by-order rule gives a scan not linked now the scanNum-th stimfile whatever it holds (setStimfile.m:55-56): a run stopped after a few volumes, or a test start, takes a scan, and every later scan gets the stimfile before its own (tutorial 4's session: stimfiles 1-4 for its four runs, the third stopped after 9 volumes). mrInit's stimFile list (matchStimFiles, mrInit.m:319-341) matches in order but passes over a stimfile whose volumes are at most a tenth of the totalFrames ('with tSense etc there may be more totalFrames than vols, so this is just to reject stimfiles with only a few volumes'; mrInit knows neither totalJunkedFrames nor volTrigRatio, set after it) -- comparing the i-th stimfile with the i-th scan, which after a skip is not the run it is matched to, and taking any stimfile past the last scan unchecked; its NaN for a myscreen without volnum fails the comparison, so it passes over such a file too | port only, the user's request: the by-order rule with mrInit's skip -- the stimfiles in order, one for each scan in order, a stimfile whose count is at most a tenth of the pulses a complete run of the scan whose turn it is counts (its totalFrames, or with totalJunkedFrames or a volTrigRatio the volume flags' expectation -- review of 2026-12-06: a pulse per slice multiplies a run's count, tSense divides it; the help line then says '(1 volume pulse, at most a tenth of the 10 scan 2 needs)'; a scan without an expectation skips nothing) passed over (tutorial 4's session: stimfiles 1, 2, 4 and 5); without a skip scan n, the n-th stimfile, as MATLAB's. The count is compared with the scan the stimfile would go to: with runs of one length, the usual case, mrInit's pairing; with runs of different lengths only that scan's frames say whether the stimfile can be that run's (runs of 20, 20, 5 and 50 frames, stimfiles of 20, 1, 20, 5 and 50 volumes: here stimfiles 1, 3, 4 and 5; mrInit's rule compares stimfile 4 with scan 4's 50 frames, skips it, and gives scan 3 stimfile 5; runs of 20 frames and stimfiles of 20, 1, 20, 20 and 2 volumes: scan 4 none here, stimfile 5 by mrInit's rule). The rest of the start as before: a scan linked now keeps its link and takes its turn, a link that is no listed stimfile is kept, a stimfile numbered 00 that can be the run's takes its turn and leaves the scan unlinked, files are kept per file. A stimfile without a count is never skipped: nothing says it cannot be the run's, so the guess stays MATLAB setStimfile's. The help line names what was skipped (the help lines' row); the dialog's presets are the same guesses. mrInit's own stimFile list (core/mrinit.py `_match_stim_files`) keeps MATLAB's rule, unchanged | edit/setstimfile.py |
| Enter (an empty answer): `while (r ~= 'y')` with r = '' ends the loop, and the association shown is saved | asked again: '(setStimfile) Nothing entered. The association shown above is unchanged (y saves it, q quits without saving).' | edit/setstimfile.py |
| `r ~= 'y'` and `r == 'q'` compare character by character: any answer holding a 'y' saves ('ny', '[1 y]', 'yes'); 'q', 'qq', ... quit; 'Y' and 'Q' are str2num'd into [] -- every scan unlinked | y, Y, yes (any case, blanks around ignored) save; q, Q, quit quit; any other answer is an array or refused ('ny': not an array of numbers) | edit/setstimfile.py |
| an answer that is no array of numbers (a typo: '2 1 o 3'): str2num gives [], the listing shows every scan unlinked, and y saves that | refused, the association kept: '(setStimfile) "2 1 o 3" is not an array of numbers. The association shown above is unchanged (y saves it, q quits without saving).' | edit/setstimfile.py |
| numbers that are no stimfile's: those scans are unlinked without a word | refused, naming them: '(setStimfile) No stimfile has number 7 (the stimfiles' numbers: 1 2 3). The association shown above is unchanged (...)' (non-integers, NaN the same) | edit/setstimfile.py |
| an array shorter than the scans: the scans past its end are unlinked; a longer one: the extra numbers are listed (their nFrames empty) and ignored | refused: '(setStimfile) 2 numbers for the 4 scans of group Raw (give one number for each scan, 0 for none). The association shown above is unchanged (...)' -- several problems of one answer in one message, joined by ';' | edit/setstimfile.py |
| str2num evaluates any expression ('quit' would quit MATLAB) | MATLAB's forms of an array: '[1 2 0]', '1 2 0', '1,2,0', '1;2;0', "[1 2 0]'", '[1:3 0]', '3:-1:1' (ranges of number literals up to 10000 values; core/mlrutil.py's str2num refuses ranges), constants (pi, true, ...) and operators -- (review) an operator only where one of its two operands is a single number ('2*[1 1 1 0]', '[1 2 0 3]==1'), checked before anything is evaluated: "[1:10000]'+[1:3000]" broadcast to 30 million values (946 MB) before it was refused, '.*' between two ranges would have made 10^8; an operator between two arrays, even '[1 2]+[3 4]', is refused as not an array of numbers; no function call, text or handle | edit/setstimfile.py |
| a stimfile's number: `str2num(name(12:13))` -- for a name with a prefix no number ('x261204_stim05.mat': 'm0'; assigning str2num's [] then errors: setStimfile stops before printing anything) or the wrong digits ('subj01_261204_stim03.mat': 4, from the date) | the two digits the pattern matched ('x261204_stim05.mat' 5, 'subj01_261204_stim03.mat' 3) | edit/setstimfile.py |
| two stimfiles with one number (261204_stim01.mat and 261205_stim01.mat: a session past midnight): both are listed with the scans of either; at the save `stimFileNames{whichStimFile}` passes both names to viewSet (setStimfile.m:88-92), whose getScanAndGroup (viewSet.m:2702-2716) reads the second name as the scan and the scan number as the group: for a scan whose number is at most the number of groups `nscans >= <the name>` compares character codes and is false, so the scan keeps its old link without a word; for a larger one viewGet(view,'nscans',<scan number>) indexes a group that does not exist (viewSet.m:363) and setStimfile stops with 'Index exceeds the number of array elements' -- after the scans before it were each set and saved (viewSet.m:372). (Code reading, (review): setstimfile_check.m's cases 'duplicate' and 'duplicateKeeps' record what MATLAB does) | the association holds files: each file is listed with its own scans, the start's links and order are kept per file and saved; a typed number two files share is refused: '(setStimfile) Stimfile number 1 is ambiguous: 261204_stim01.mat and 261205_stim01.mat have it (link them by name: Edit > Scan > Set Stimfiles... in mrLoadRet, or set_stimfile with the file names)' | edit/setstimfile.py |
| a stimfile without `myscreen`: listStimfiles errors ('myscreen' undefined) -- or, after a file that has myscreen, prints that file's times, the variable surviving the previous load; one that is no MAT-file: load errors | listed with a note and linkable: '261204_stim08.mat->4 (no myscreen variable: not an mgl stimfile) Scan: 6 ', '(could not be read: <error>)'; only myscreen is read, once (MATLAB loads every stimfile whole at every listing) | edit/setstimfile.py |
| AppleDouble files ('._261204_stim01.mat', macOS's metadata beside a file on a disk not formatted by Apple) and a folder named like a stimfile match the pattern: the first errors in getStimFiles, the second in load | left out | edit/setstimfile.py |
| a group 1 without scans: scanStimFileNums is never made, and setStimfile errors at :65, where listStimfiles' argument is evaluated (groupInfo has printed nothing) | '(setStimfile) Group 1 has no scans: no stimfile to link'; nothing printed before | edit/setstimfile.py |
| an mrSession.mat that cannot be read: load errors; one without session or groups: '(setStimfile) Unrecogonized mrSession format' | '(setStimfile) Could not read <path>: <error>'; MATLAB's text (and its typo) for the second | edit/setstimfile.py |
| the save: viewSet stimFileName for each scan, which saves mrSession.mat every time, then saveSession once more | the links set in memory (viewSet auxParam, the field viewSet stimFileName sets: the file name, [] for none; a kept link untouched) and mrSession.mat saved once -- the same file in the end, and mrSession.mat.bak then holds the session as it was before; it is written to a temporary file beside it and renamed into place, so a failed save leaves it as it was. (review) A session open read-only refuses before anything is printed or asked (ReadOnlySessionError; it printed the listing, asked, said 'Saving stimfile association' and only then refused). Another program's change of mrSession.mat while the question waited is not overwritten without asking (save_session; `mrpytools set-stimfile` answers Cancel). (review) `mrpytools set-stimfile` then says '(setStimfile) Not saved: another program changed mrSession.mat since this command read it (MATLAB's mrLoadRet saving the session, for example), so nothing was saved and that program's changes are kept. Run the command again: mrpytools set-stimfile <session>' (it printed SessionChangedError's text, whose advice is for Python: 'in memory only ... save_session(force=True)'), and for an OSError of the save (permissions, a full disk) '(setStimfile) Not saved: <reason>: <file> (mrSession.mat is unchanged)' (it printed a traceback); exit status 1 for both | edit/setstimfile.py |
| MATLAB's input has no end of input | end of input (Ctrl-D, or a script's answers run out on stdin) quits without saving: '(setStimfile) End of input: nothing saved' | edit/setstimfile.py |
| newView uses MLR when it holds the session in pwd; when MLR holds another session, mrLoadRet running: a warning; not running: mrQuit, then the new session | the open session when it is the one named (another view of it is kept; only the view made is deleted); a window showing another session refuses: "(setStimfile) mrLoadRet's window shows the session in <folder>: use Edit > Scan > Set Stimfiles... there, or close it first"; otherwise the other session is closed and this one opened | edit/setstimfile.py |
| groupInfo('Raw') / groupInfo(groupNum) / groupInfo(group,1) print each scan's lines (groupInfo.m:85-153) | `group_info_lines(v, group, verbose)` returns the same lines (num2str of junkFrames and totalJunkedFrames, %0.1f, %0.4f, %i, the StimFilename and Original Filename lines, the scanSform at verbose >= 1; for an unknown group name viewGet's message and groupInfo's, '(viewGet) Could not find group: <name>' and '(groupInfo): No group <name>' -- recorded by setstimfile_check, 2026-12-05; the port had returned the second only --, and '(groupInfo): No group number <n>'); setStimfile prints them. Not ported: groupInfo without a group (the session's summary with du's disk usage), its return value, its dialog form here (that is edit/info.py `group_info`), and its check that the current folder is the session's (the view names the session). An empty value prints as nothing: for an empty text (a description '') that is what MATLAB's sprintf prints too ('%s' takes the '' and writes nothing); an empty number MATLAB's sprintf skips, so the values after it would move one conversion to the left (an empty frame period would put the first dimension after 'TR='), and `scanVoxelSize(1)` of an empty voxel size errors -- no scan mrInit makes lacks one | edit/info.py |

## loadROITSeries (2026-12-05)

loadROITSeries (mrLoadRet/File/loadROITSeries.m) with all its options -- roiname as a loaded ROI's
name, an ROI file, a number, an ROI struct or a list of them, several scans, a group by number or
name, loadType 'block' / 'vox' / 'none', keepNAN, matchScanNum / matchGroupNum, straightXform, MATLAB's
option strings (getArgs) --: src/mrpytools/io/roitseries.py `load_roi_tseries` (also
`loadROITSeries`; its docstring is the help, which a call without arguments prints, as MATLAB's
`help loadROITSeries`), with getROICoordinates' struct form and getROICoordinatesMatching
(core/roi_coords.py) and getArgs (core/getargs.py: reusable; the older ports' few options are not
moved to it). io/tseries.py's `load_roi_tseries`, the single-ROI, single-scan form that the
interrogators, projectOutMeanVector and mlrExportForAnalysis call, hands over to it: the same
values, now with MATLAB's lines -- the 'took' line, and the NaN lines with their percentage and
group:scan, which the old form printed without (no test checked those texts). API only: mrLoadRet
has no menu item for it. The user's two decisions of 2026-12-05: **the view's ROIs are never
changed**, and **matched voxels outside the target scan get NaN time series**. The crashes are
fixed; MATLAB's data errors -- several struct entries, a previous result passed back in, an ROI
named with one character, a name with another extension, the option texts MATLAB misreads -- are
fixed by default, `matlab=True` reproducing MATLAB. Checked against the MATLAB sources:
tests/test_loadroitseries.py (literal transcriptions of the block load, of MATLAB's block read of a
box of the scan's size and of getROICoordinatesMatching's loop); against MATLAB itself:
validation/loadroitseries_check.m and tests/test_loadroitseries_reference.py (87 cases, README.md;
six of them -- matchGroupUnused, fileDotted, oneChar, oneCharCurROI, matchShiftedBox,
argsUnknownGroup -- and the stand-in checks added after the review of 2026-12-05).

| MATLAB | mrPyTools | File |
|---|---|---|
| getROICoordinates installs every ROI struct it is handed in the view -- viewSet newROI with replaceDuplicates=1 (getROICoordinates.m:56-66) --, and viewSet writes the view it is given into MLR.views: here loadROITSeries' own copy, stale from its viewSet currentGroup on. loadROITSeries hands it every ROI as a struct (rois{end}), so after a call the last ROI read from a file (or passed as a struct) is in the view's ROI menu and the earlier ones are gone again; a struct passed with the name of a loaded ROI replaces that ROI (its voxels); roiGroup gains the name of each ROI loaded, the view's own included (validation/loadroitseries_check.m records the view after every case) | the view's ROIs, ROI menu and roiGroup never change: the coordinates are computed from isroi's normalized copy of the struct -- the same numbers (tested against the installed ROI's for every ROI, scan, group and straightXform) -- the user's decision of 2026-12-05. The view's current group still changes, as in MATLAB | io/roitseries.py, core/roi_coords.py |
| matchScanNum: getROICoordinatesMatching maps the match scan's voxels with round(scan2scan*coords) and checks no bounds; a voxel outside the target scan makes loadTSeries fail ('block': cbiReadNifti's index error on the box, or its 'subset index larger than image dimensions!'; 'vox': sub2ind's 'Out of range subscript'; a slice outside: 'Invalid slice number') -- except in 'block' when the box of the matched voxels has exactly the scan's size in x, y and z but is shifted in x or y (an ROI spanning the field of view, matched a voxel off): cbiReadNifti's contiguous branch then reads the whole file (cbiReadNifti.m:169-195: no fseek when every frame is read), the shift is lost, and every voxel silently gets the series of the voxel at x + 1 - min(x), y + 1 - min(y), those outside included (validation case matchShiftedBox) | those voxels get NaN time series -- 'block' reads the box of the voxels inside, 'vox' none of the others --, said: '(loadROITSeries) 9/27 voxels of ROI rV1 matched from Raw:1 are outside Raw:2 (8x7x5 voxels): their time series are NaN (MATLAB stops with an error)' -- for a box of the scan's size '...: their time series are NaN (MATLAB gives every voxel the series of the voxel at x+1, y+0: a box of the scan's size is read as the whole scan)'; then MATLAB's NaN rule: removed with its 'Deleted ...' line, or kept with keepNAN (the match voxel for voxel preserved). With loadType 'none' they stay in scanCoords: '...: they stay in scanCoords (loadType=none)' -- the user's decision of 2026-12-05, also with `matlab=True` (MATLAB's shifted series are not reproduced) | io/roitseries.py |
| several struct entries: the struct branch adds the struct to the variable roi, which still holds the previous entry's ROIs (the number branch clears it, the file branch replaces it: loadROITSeries.m:128-137), and every field of roi is returned -- {s1, s2} gives s1, s1, s2; {'lV1', s2} lV1, lV1, s2; {'a_file_with_a_and_b', s1} a, b, a, b, s1 (a struct named as one already there replaces it in place) | each entry gives its own ROIs; `matlab=True` reproduces MATLAB (the variable's fields and their order) | io/roitseries.py |
| a struct holding loadROITSeries' output fields (a previous result passed back in): the fields are overwritten one by one -- loadType 'none' keeps the old tSeries (the other scan's, beside the new scanCoords and n), 'vox' writes the new rows into the old array (old rows past the new n survive; another number of frames is an assignment error), matchScanNum keeps the old scan2roi | those nine fields are taken off first: the result describes this call; `matlab=True` reproduces MATLAB (its assignment error included) | io/roitseries.py |
| text values: ('keepNAN','false') and 'keepNAN=false' give the text 'false' (getArgs: mrStr2num refuses the function name), which `if keepNAN` takes as true -- the NaN voxels kept --; ('straightXform','0'): `~'0'` is false, so the straight transform; ('matchScanNum','1'): the character code, scan 49 (every ROI empty); ('matchGroupNum','2'): a group named '2' -- there is none, and MATLAB fails as for any unknown group name (the matchGroupNum row below) | a text value of these four options is read as getArgs reads the text after '=' -- a number, true / false (any case), [] (the default) --, matchGroupNum's a group's name first; a text that cannot be read raises ValueError; `matlab=True` takes keepNAN's and straightXform's texts as true and a one-character matchScanNum as its code, as MATLAB; a text matchGroupNum that names no group is read as a number in both modes (MATLAB fails on it: a crash fix) | io/roitseries.py |
| a path whose last part names a loaded ROI ('/data/s2/ROIs/lV1'): checked with getLastDir, then looked up whole (viewGet roiNum of the path: []), and `[] < 1` in `||` fails -- whether or not the file exists | the file `<path>.mat` when MATLAB's two checks find it (as given -- relative to the current folder --, then in the ROI directory), else the loaded ROI; a bare name is the loaded ROI, as in MATLAB, also when a file of that name exists | io/roitseries.py |
| a numeric vector ([1 2]): one entry, and `[1 2] < 1` in `||` fails; a fraction (1.5) or NaN passes the range test, and viewGet(view,'roi',1.5) fails | a numpy vector is several numbers (a list is MATLAB's cell: [1, 2] in both); a fraction or NaN gets MATLAB's line for a number out of range, '(loadROITSeries) No ROI number 1.500000e+00 (number of ROIs = 5)', and nothing | io/roitseries.py |
| a struct array (the view's ROIs): roiname{1}.name is five names, and fixBadChars of five arguments fails; a variable of an ROI file holding a struct array: rois{end}.scanNum = ... on it fails | each of its ROIs, passed (also inside a list) or a file's variable; an empty one: the line for a variable that is no ROI struct | io/roitseries.py |
| an entry that is no name, number or struct ([], true, a nested cell): `[] < 1` in `||` (loadROITSeries.m:122), or dot indexing on true or a cell, fails -- after the entries before it | '(loadROITSeries) Entry 2 of the ROI list is no ROI name, number or struct: ignored' | io/roitseries.py |
| a struct without a name: roi.(fixBadChars(s.name)) fails | the entry is read: getROICoordinates' '(getROICoordinates) Invalid ROI passed in', n = 0 | io/roitseries.py |
| a file variable that is no struct (a number beside an ROI): rois{end}.scanNum = ... fails, after the ROIs before it; a file that load cannot read: an error | '(loadROITSeries) Variable junk of <file> is no ROI struct: ignored'; '(loadROITSeries) Could not read <file>: <reason>' | io/roitseries.py |
| a name with an extension other than .mat ('V1.5'): stripext takes any extension off. With V1.mat in the current folder the name stays 'V1.5' and load('V1.5') fails (unless a file of that very name exists: read as text); otherwise fullfile(roidir,'V1') is pasted on and, when roidir/V1.mat exists, loaded -- another ROI, without a message ('onlyfile.5' gives onlyfile: validation case fileDotted) --, else 'Could not find roi <roidir>/V1' | looked for and read as 'V1.5.mat' (stripext for '.mat' only); `matlab=True` looks the file up with MATLAB's stripext (a load that fails: the port's '(loadROITSeries) Could not read <file>: <reason>' line) | io/roitseries.py |
| loadType compared with strcmp: any other value ('Block', 1) prints 'Not loading time series (loadType=Block)', then fails on the missing tSeries field (for a previous result passed back in, runs the NaN rule on its old tSeries) | refused before anything is read or changed: "(loadROITSeries) Unknown loadType 'Block': give 'block', 'vox' or 'none'" (ValueError) | io/roitseries.py |
| a group that does not exist: a number past the groups fails in viewGet groupName (loadROITSeries.m:71); an unknown name -- viewGet groupName takes the current group's then ('(viewGet) Could not find group: NoGroup') -- fails in viewSet currentGroup (the same line, its warning, mrErrorDlg) | refused before anything changes (ValueError): '(loadROITSeries) No group NoGroup (groupNum); the groups are Raw, MotionComp' (after viewGet's line, once, for a name) | io/roitseries.py |
| a scan that is not in the group (0, past nScans, a fraction -- also the default scan, read in the group current before the change, when it is no scan of groupNum): getROICoordinates finds no transform ('(getRoiCoordinates) No xform available'; scan 0 means base coordinates there) and the entry gets n = 0; then viewGet concatInfo of that scan calls fileparts([]), which fails after everything was read (loadroitseries_check's probe records whether R2025b's does) | refused before anything is read or changed (ValueError): '(loadROITSeries) Scan 9 is not a scan of group Raw, which has scans 1 to 3' -- for the default scan list with the reason, naming both groups; a text scan list too | io/roitseries.py |
| matchScanNum 0: getROICoordinates' scan 0 means the current base's coordinates, then scan2scan of scan 0 is [] and `[] * coords` fails -- when a base is loaded (and the ROI has voxels in it); in a view without bases there is no transform: every ROI n = 0 ('(getRoiCoordinates) No xform available', 'Matching Raw:2 ROI coordinates to Raw:0'). A fraction or several numbers (|| of a vector) fail | refused (ValueError): 'matchScanNum=[1 2] is no scan number (give one whole number, not 0)'. A match scan past the scans keeps MATLAB's behaviour (below) | io/roitseries.py |
| a matchGroupNum that does not exist: a number past the groups fails (viewGet nscans' index); an unknown name -- also a text that names no group, ('matchGroupNum','2') --: getScanAndGroup prints '(viewGet) Could not find group: Nope' and '(viewGet:getScanAndGroup) Unknown group: Nope' and returns g = [], with which viewGet scan2roi takes the current group, but viewGet scanVoxelSize indexes MLR.groups([]) and fails (getROICoordinates.m:84), after those two lines twice; when matchScanNum is no scan of groupNum, every ROI gets n = 0 after the same lines instead (validation case matchGroupUnknown) | refused before anything is read (ValueError), after getArgs' lines (where MATLAB prints them) and viewGet's first: '(loadROITSeries) No group Nope (matchGroupNum); the groups are Raw, MotionComp'; a text that names no group is read as a number first ('2' is group 2), in both modes | io/roitseries.py |
| an ROI named with one character ('a'), however it is given: getROICoordinates installs the struct it is handed (viewSet newROI) and looks its number up by name (getROICoordinates.m:64); viewGet roiNum's isscalar branch takes 'a' as the number 97 (viewGet.m:2406-2411) -- an ROI only in a view holding 97 --, so every viewGet of the [] falls back to the view's current ROI (getRoiNum, viewGet.m:4760-4762): the current ROI's voxels come back under the name 'a' (in the GUI), or none -- n = 0, no message -- without a current ROI, as in a script's view (validation cases oneChar, oneCharCurROI) | the ROI's own voxels; `matlab=True` reads MATLAB's: the current ROI's (the struct itself where it takes the current ROI's place), none without one, ROI 97 of a view holding as many; with several ROIs selected the first (MATLAB reads its voxels, then fails in viewGet scan2roi on the vector) -- core/roi_coords.py `_matlab_one_character`. Given as text, a one-character name is looked for as a file in both (viewGet roiNum's quirk, kept) | core/roi_coords.py, io/roitseries.py |
| an option is looked at only where it is used: matchGroupNum only with matchScanNum, straightXform only without it, keepNAN only when loadType is not 'none' and a voxel has a NaN -- elsewhere any value passes | each option is read (an unreadable value refused) only where MATLAB uses it: keepNAN with loadType 'block' or 'vox' (before the reading, so also when no voxel has a NaN), straightXform without matchScanNum, matchGroupNum with it | io/roitseries.py |
| Cancel in the ROI dialog: mlrGetPathStrDialog returns [], cellArray makes it an entry, which fails (`[] < 1` in `||`, loadROITSeries.m:122) -- after the view changed group and getArgs printed its lines | [] returned, after the same group change and lines | io/roitseries.py |
| an unknown option is reported ('(loadROITSeries) Unknown argument scanList') and still assigned in loadROITSeries' workspace (getArgs' assignin, under fixBadChars of its name): 'scanList=[1 2]', 'groupNum=2', 'roidir=...' or 'roiname=...' change the call (groupNum: the coordinates and the fields -- groupNum, nFrames -- for that group, the time series read from the view's current one, the NaN line naming that group: validation case argsUnknownGroup) | ignored after the line (core/getargs.py returns it in `invalid` and in `values`, as MATLAB assigns it; loadROITSeries reads its five options only); for a name of one of loadROITSeries' variables that changes MATLAB's call (view, roiname, scanList, groupNum, groupName, roidir, rois, roi) a port-only line follows getArgs': '(loadROITSeries) scanList is a variable of MATLAB's loadROITSeries, which getArgs sets all the same (MATLAB's call changes); ignored here: give the scans as the third argument' (get_args' `note_unknown`) | io/roitseries.py, core/getargs.py |
| an option text that eval cannot read ("loadType='vox", the quote not closed): eval's error | ValueError "(getArgs:loadROITSeries) Could not evaluate ..." (also an error) | core/getargs.py |
| a range in an option text ('matchScanNum=1:3'): str2num makes [1 2 3] | the text stays text (core/mlrutil.py's str2num refuses ranges); none of loadROITSeries' options takes a range: refused as unreadable | core/getargs.py |
| disppercent shows a percentage while it reads, then 'took 0 secs 52 ms'. On his path (2026-12-05) it is mgl's disppercent (mgl/utils, before mrTools' own): '<message>: ' then the percentage overwritten in place with `tput sc` / `tput rc` (the escape sequences ESC 7 / ESC 8, which evalc captures), so a terminal ends with '(loadROITSeries) Loading tSeries for lV1 from Raw: 1: took 0 secs 52 ms'; mrTools' own disppercent.m (mgl not on the path) prints '<message> 00.00% (00 hrs 00 min 00 sec)', backspaces over it and leaves '... Raw: 1 took 0 secs 52 ms' | the line once, when the reading is done, as mgl's leaves it: '(loadROITSeries) Loading tSeries for lV1 from Raw: 1: took 0 secs 52 ms' (core/mlrutil.py `disppercent_time`: the time text both disppercents share -- '2 min 5 secs 3 ms' past a minute, '1 hours 1 min 1 secs 500 ms' past an hour, the milliseconds rounded on their own, '0 secs 1000 ms' included). Until his run the port printed mrTools' own form (no colon) | io/roitseries.py, core/mlrutil.py |
| 'Could not find roi' is followed by `dir(fullfile(roidir,'*.mat'))`'s listing, laid out in columns by the command window | the same names, one line per row of names (80 characters) | io/roitseries.py |
| (MATLAB has no keywords) | the options also as Python keywords: snake_case (load_type, keep_nan, match_scan_num, match_group_num, straight_xform -- what the old single-ROI form took) or MATLAB's names (loadType=..., keepNAN=...; another capitalization gets getArgs' 'Mis-capitalized argument' line), taken after the option strings and counted with them (an option given both ways: getArgs' 'has been set 2 times', the keyword's value); any other keyword raises TypeError ('(loadROITSeries) unknown keyword argument(s): scan, group -- the options are ...'), so that a mistyped keyword cannot be ignored unnoticed; `matlab=` (above) | io/roitseries.py |
| `help loadROITSeries` without arguments | the docstring printed on stdout, [] returned; a view of None (MATLAB's []) makes a new view, as newView | io/roitseries.py |
| getROICoordinates' messages are printed for every caller | printed only when loadROITSeries and getROICoordinatesMatching ask (`messages=True`): the GUI's other callers stay quiet, as before | core/roi_coords.py |

Kept as MATLAB (visible quirks, or no consequence): scanList's default read before the view
changes to groupNum -- the current scan of the group current before --; the view's current group
changed to groupNum, also when the dialog is cancelled; a file in the current folder before the ROI
directory's; a file's every variable an ROI, as stored -- its own name field (not the variable's:
loadROI renames, loadROITSeries does not), not normalized, its fields in their order; the matched
coordinates with 4 rows, not unique, not checked against the target scan (beyond the NaN rows
above), straightXform not used, no scan2roi field; a match scan past the scans giving every ROI
n = 0, with '(getRoiCoordinates) No xform available' and the 'Matching' line; an ROI without
voxels in the scan with n = 0, tSeries [] and scanCoords [] (no coordinates or no transform) or 3 x 0
(all outside), also with loadType 'none' (which otherwise sets no tSeries field); tSeries over every
frame of the file, junk frames included, 'block' in double whatever defaultPrecision, 'vox' in
loadTSeries' class; getArgs' rules (the first occurrence decides the default, the last value is
assigned; its messages, the duplicates' in sorted order); the misspelt `matchgroupNum = groupNum`
(loadROITSeries.m:104), which has no effect -- getROICoordinatesMatching takes groupNum for an
empty matchGroupNum; viewGet roiNum's one-character-name quirk for a name given as text ('x'
compared as the number 120: looked for as a file); the '%i' of a fraction ('1.500000e+00'); True and
False as 1 and 0 for the group, the scans, matchScanNum and matchGroupNum (MATLAB indexes with
them: MLR.groups(true) is group 1; False is no group or scan, refused as 0); getArgs' lines before
the matchGroupNum lookup's.

## Stimfiles of every kind in getStimvol; loadAnalysis; Concatenate's title (2026-12-06)

getStimvol (mrLoadRet/Analysis/EventRelated/getStimvol.m), which places the events of every
event-related analysis (Event Related Analysis, GLM Analysis, GLM analysis (v2) and their
interrogators), reads each of viewGet's stimfile types (viewGetLoadStimFile, viewGet.m:4775-4812):
'mgl' (``myscreen``, ``task``), 'eventtimes' (``mylog.stimtimes_s``, onset times in seconds per
condition, optionally ``mylog.stimdurations_s`` and ``stimNames``), 'afni' (``stimts``, a volumes x
conditions time series: a MAT-file, as AFNI's -stim_file columns; mrTools reads no AFNI text
file) and 'stimvol' (``stimvol``, ``stimNames``). The port read 'mgl' and 'stimvol' only and
raised for the rest; its event-time and AFNI branches are now ported line by line
(src/mrpytools/analysis/stimvol.py `get_stimvol_from_event_times`, `get_stimvol_from_stim_ts`,
`get_stimvol`), with the stimfile refusals of the "Fixed on purpose" row at the top of this file
(a concatenation's run without a stimfile or with several, also in pRF (v2)). The stimfile
linking needed nothing new: viewGet's filetype detection was ported already
(core/viewget_session.py `_load_stimfile`), Edit > Scan > Link Stimfile takes any MAT-file of Etc,
`mrpytools set-stimfile` / Edit > Scan > Set Stimfiles... keep a link that is no mgl stimfile
(section "setStimfile"), Edit > Scan > Info lists the names, and Edit Stimfile shows mgl stimfiles
only, as mgl's editStimfile ('Stimfile ... is missing myscreen variable'). Checked against the
MATLAB sources: tests/test_stimvol.py (getStimvolFromEventTimes and the 'Automatic' factor
written out from the source); against MATLAB itself: validation/stimvol_check.m and
tests/test_stimvol_reference.py (README.md; 52 cases, 15 of them -- volTrigRatio, 'Block' with a
negative time or events out of order, durations that do not pair with the times, 'Set value'
without designSupersampling, a designSupersampling 'Automatic' changes, the concatenation of two
averages, the average of one scan whose Raw scan is linked to two, a stimfile linked to an average
itself, a concatenation linked itself -- added after the review of 2026-12-06; expectations of
MATLAB's crashes are predictions until his run). After that review ``get_stimvol(...,
matlab=True)`` gives MATLAB's result wherever MATLAB gives one (rows below); where MATLAB stops
with an error the port's fix stays, in both modes.

| MATLAB | mrPyTools | File |
|---|---|---|
| event-times stimfiles (getStimvol.m:248-255, getStimvolFromEventTimes :505-521): each event at sample `round(t/(tr/designSupersampling))+1` -- MATLAB's round, half a sample up, counted from the first volume, junk frames included --, its duration `max(1,round(stimDuration/tr'))` for a stimDuration given, else `max(1,round(stimdurations_s/tr'))` per event when the file has durations, else 1; 'From file' empties var.stimDuration for that stimfile and every later one of the call; names from `stimNames` (viewGet moves mylog.stimNames there); no volTrigRatio; junk frames, run lengths and the runs' offsets in samples (:350, :356-358, :409) | ported (the port raised NotImplementedError) | analysis/stimvol.py |
| AFNI stimfiles (getStimvol.m:256-260, getStimvolFromStimTS :527-536): for each column of stimts the volumes where it is not 0 (`find`, NaN counting), junk frames then taken out, durations from stimDuration, names from stimNames | ported; a 1-D array in a struct a script builds is one condition (a MAT-file's are 2-D) | analysis/stimvol.py |
| 'Automatic' supersampling (getStimvol.m:133-207): the remainders of every onset and duration of event-times stimfiles over the frame period, in steps of 0.05 s, their greatest common factor; mgl, AFNI and stimvol files give MATLAB's two messages (no sub-frame onsets, durations not from the file) | ported (the port computed 1 for every stimfile); 'Set value' with a designSupersampling other than 1 for event times (the port refused it as for the other types, :222-229) | analysis/stimvol.py |
| (kept) the run length in samples of a concatenation's run is `diff(runTransition(i,:))*designSupersampling+1` (getStimvol.m:318, :358): (n-1)*s+1 for n frames of s samples, so an event in the last frame's later samples is removed ('Removing 1 event(s) from concatenated scan 3:run03 since they happen after the last volume (103) of the scan ') and in 'Block' the last event's duration ends there; a single scan's is `d.dim(end)*designSupersampling` | the same (stimvol_check 'concatEvAuto' records it) | analysis/stimvol.py |
| mylog.stimtimes_s that is not a cell array: viewGetLoadStimFile's brace indexing stops viewGet 'stimfile' (loadScan, the analyses' dialogs); so does a mylog.stimdurations_s that is not a cell array, or an empty one ([] or {}) in a file with conditions (viewGet.m:4794: `stimdurations_s{iEvent}`) | loaded; getStimvol refuses a non-cell stimtimes_s or stimdurations_s, saying what the file needs ('(getStimvol) ev.mat: mylog.stimtimes_s is not a cell array. An event-times stimfile's mylog.stimtimes_s needs one cell per condition ...'); an empty stimtimes_s is no condition, as MATLAB's length([]); an empty stimdurations_s counts as none -- one sample per event, and with 'From file' MATLAB's line '(getStimvol) Field stimdurations_s missing, using stimDuration = 1 (sub)frame' (crash fixes: no switch) | analysis/stimvol.py |
| mylog.stimdurations_s with fewer conditions than stimtimes_s (an index error), or a condition with another number of durations than of times: getStimvolFromEventTimes keeps both vectors, and getStimvol indexes the durations with the events' masks (getStimvol.m:352, :368) -- more durations than events: the first ones, silently (validation case evMoreDurations); fewer, with an event kept past their end: 'The logical indices contain a true value outside of the array bounds' (evFewerDurations) | refused, naming the file and the condition ('(getStimvol) evMore.mat: condition 1 has 2 event times but 3 durations'); `matlab=True` keeps a condition's vectors as MATLAB does and indexes them with MATLAB's rule (a shorter mask leaves the rest out, a longer one is an error where it holds a true value past the end: `_logical_index`) -- the fewer conditions stay refused (MATLAB's index error) | analysis/stimvol.py |
| 'Block' (getStimvol.m:312-331): an event before the first volume (event times: a negative time) cannot index `stimMatrix(stimvol{iStim},iStim)` (an error); `allDurations(logical(stimMatrix(:,iStim)))'` gives the durations in sample order, one per distinct sample -- for a condition whose events are not in time order, or share a sample, durations go to other events, or there are fewer than events (an error later) | an event before the first volume is left out of the blocks (removed with the junk frames afterwards; validation case evBlockNegative records MATLAB's error), in both modes; each event gets its own duration, in the order of its stimvol -- the same for sorted, distinct events (every mgl stimfile); `matlab=True` gives MATLAB's durations in sample order (validation case evBlockUnsorted: events at frames 7, 3, 11 get 4, 1, 8 -- each other's --, here 1, 4, 8) | analysis/stimvol.py |
| 'Block' (getStimvol.m:312-331) works on the stimfile's samples, which still hold the run's junk frames (they come off at :344-348), but ends the run at `runLength+1`, the run's length without them: the run's last block ends junkFrames (times the design supersampling) early -- a negative duration for an event in the run's last samples (stimvol_check's concatEvBlock: -5) --, and the events in the junk frames or past the run's end, which are removed afterwards, still end the blocks before them (evBlock: the last kept block runs a frame past the run's end, to an event the run no longer has). Found while writing tutorial 5 (2026-12-06) | each run's blocks end at the next event within the run's samples, the last at the run's end; the events outside the run end no block (and are removed as in MATLAB). The same as MATLAB for runs without junk frames whose events are all inside the run. `get_stimvol(..., matlab=True)`: MATLAB's durations (the reference test compares evBlock and concatEvBlock that way, and checks the default's: every duration >= 1, each run's last block ending at the run's end) | analysis/stimvol.py |
| stimvol files (getStimvol.m:261-278): an n x 1 condition turned with '(getStimvol) Stimvol{1} converted from 3x1 to 1x3 array', a matrix refused ('(getStimvol) Stimvol{1} is 2x2 must be 1xn', mrErrorDlg); stimvol = [] or {} no condition; numbers that are not in a cell array (stimvol = [3 6 9]) stop getStimvol at `stimvol{j}` (getStimvol.m:265) | the same (the port flattened silently, and made `stimvol = []` one condition '1' without events); numbers not in a cell array refused, saying what the file needs ('(getStimvol) sv.mat: stimvol is not a cell array. A stimvol file's stimvol needs one cell per condition ...', as a non-cell stimtimes_s; the port had taken them as one condition until the review of 2026-12-06) | analysis/stimvol.py |
| volTrigRatio (getStimvol.m:291-310): '(getStimvol) !!! volTrigRatio is not a scalar for component scan: 2. Ignoring', '... missing entry for component scan: 2. Ignoring'; not for event times | the same (the port had neither message and applied it to event times) | analysis/stimvol.py |
| an unknown stimfile type (getStimvol.m:279-282): '(getStimvol) Unknown stimfile type: unknown', and d returned with `d.stimvol = {}` -- no events, which the analysis then fits; it returns before d.designSupersampling is set, and in the view form before `d = d.stimvol` | refused: ValueError beginning with MATLAB's line ('... (odd.mat holds none of mylog, stimts, myscreen and stimvol: viewGet's stimfile types). MATLAB's getStimvol prints that line and returns no events ...'); `matlab=True` does MATLAB's -- its line, no events (d.stimvol and d.stimDurations empty, d.stimNames as the earlier runs of a concatenation left them, none for a first stimfile, where MATLAB's d has no such field), the supersampling fields set and the view form returning the (empty) stimvols all the same (crash fixes) | analysis/stimvol.py |
| a scan without concatInfo with several stimfiles -- an average (averageTSeries keeps the averaged scans as its originals, so viewGet 'stimfile' lists each one's): '(getStimvol) No concatInfo found for multiple stimfiles' and d returned with the first stimfile's events (getStimvol.m:383-386) -- right for an average of runs of one stimulus sequence, without a word otherwise; and it returns before d.designSupersampling is set (GLM analysis (v2) then fails) and, in the view form, before `d = d.stimvol` | MATLAB's line, then the first stimfile's events, as MATLAB -- an average is not refused, whatever its stimfiles hold (the user's decision of 2026-12-06: an average may be made for another purpose than an event-related analysis). The port reads the other stimfiles too: when every one gives the same names, events and durations it says so in a line of its own ('(getStimvol) The 2 stimfiles of this scan (afni1.mat, afni1.mat) hold the same events: using afni1.mat's'); when they differ it warns, once per average, how ('(getStimvol) This scan has no concatInfo but 2 stimfiles (afni1.mat, afni2.mat), and the events of afni2.mat are not those of afni1.mat (condition 1: 1 of 3 events at another volume, by up to 1 volume): using afni1.mat's events, as MATLAB's getStimvol does. That is right for an average of runs of one stimulus sequence; if the scans averaged showed different sequences, an event-related or GLM analysis of this scan mixes responses to different events ...', naming a concatenation of the runs and a stimfile linked to the average itself -- Edit > Scan > Link Stimfile, read before its originals', in MATLAB too: validation case averageOwnLink); the same for a scan of group Raw linked to several stimfiles (viewGet lists them, none nested); d complete either way. (From the session 16 port until the user's decision the port refused an average whose stimfiles differ.) `get_stimvol(..., matlab=True)`: MATLAB's reading, the other stimfiles not compared. Existing sessions: `mrpytools check-session` notes averages whose stimfiles differ (mgl stimfiles compared trial by trial, whatever variable an analysis names), without counting them as findings | analysis/stimvol.py, cli.py |
| an average's junk frames: its totalJunkedFrames is one number (the last averaged scan's, averageTSeries.m:239), and `junkFrames(i)` fails at the second stimfile ('Index exceeds', getStimvol.m:350) unless loadScan made zeros for every stimfile, which it does only when that number is 0 (loadScan.m:134-139): an average of runs with junk frames stops, and so does the view form on any average | the one number for every stimfile of a scan without concatInfo | analysis/stimvol.py |
| a scan of an average linked to two stimfiles: nested in its entry, `.filetype` of the cell stops getStimvol (getStimvol.m:236); so does a scan made from one scan (a motion-compensated scan, an average of one scan) whose original is linked to two (one entry, nested: validation case oneOriginalTwo) | refused, naming the scan: '(getStimvol) This scan was made from 2 scans, each of which needs one stimfile, but Raw scan 5 has 2 (afni1.mat, afni2.mat). ...'; for a scan made from one: '(getStimvol) This scan (MotionComp scan 2, made from Raw scan 2) takes its stimfile from Raw scan 2, which is linked to 2 (sv2.mat, sv3.mat); a scan needs one. ...' (it said 'made from several scans' until the review of 2026-12-06); both name the way out of linking one stimfile to the scan itself | analysis/stimvol.py |
| getStimvolFromVarname.m:123 '(getStimvolFromVarname) Found one task with multiple phases - extracting phase: 1' (num2str of the phases) | MATLAB's text (the port printed '(getStimvolFromVarname) Found one task with multiple phases') | analysis/stimvol.py |
| getStimvol.m:441-448 sets d.eventRelatedVarname from d.varname when d has the field | the same (the port did not) | analysis/stimvol.py |
| (review of 2026-12-06) getStimvol.m:390-411 merges a concatenation's conditions by name with union, whose list holds each name once (the first stimfile's names first, in their order, then a later one's new names): two conditions of the first stimfile with one name become one, and `d.stimvol(whichStims) = oldStimvol` puts back the last one's events only; two conditions of a later stimfile with one name are both appended to it | the names as union lists them (the port had kept the first stimfile's names as they were, a duplicate one left empty); of two conditions of the first stimfile with one name both are kept, put together as a later run's are -- MATLAB's comment says 'we'll just put stims with identical names together'; `matlab=True` keeps the last one's events, MATLAB's. A single stimfile keeps its two conditions, as MATLAB | analysis/stimvol.py |
| (review of 2026-12-06) 'Set value' without designSupersampling (getStimvol.m:210-213): MATLAB's `warning(...)`, 'Warning: supersampleMode is Set value but no designSupersampling field. Recomputing old GLM result?' (with the warning backtrace on, followed by '> In getStimvol (line 211)' lines), and designSupersampling 1; an empty designSupersampling passes isfield, and MATLAB goes on with [] in its arithmetic -- an event-times file's events vanish (round(t/(tr/[])) is empty), any other stimfile stops it at its first condition with events | the warning's line as MATLAB prints it (the port had printed it as '(getStimvol) supersampleMode ...'); an empty designSupersampling counts as none, with the same line (a crash and data fix, no switch) | analysis/stimvol.py |
| (review of 2026-12-06) getStimvol.m:367 `d.trialNum{i}{iStim} = d.trialNum{i}{iStim}(stimvol{iStim}<=runlen)`: in a concatenation whose earlier run has an mgl stimfile (d.trialNum exists) and whose event-times, AFNI or stimvol run has an event past the run's end, `d.trialNum{i}` of that run does not exist -- an index error; and for an mgl run with events in the junk frames and past the run's end the mask is shorter than trialNum (the junk step filters stimvol, not trialNum), which keeps a prefix of trialNum | no trialNum indexed for a run that has none (a crash fix); the shorter mask applied as MATLAB applies it, a prefix kept (the port's numpy indexing raised there) | analysis/stimvol.py |
| (review of 2026-12-06) -- | existing sessions: `mrpytools check-session <session>` also reports the stimfile links MATLAB's analyses read wrongly -- a concatenation whose runs and stimfiles do not pair (a run without a stimfile, a run linked to several, the concatenation linked itself to fewer stimfiles than runs), a scan made from one linked to several --, naming the runs and stimfiles and what MATLAB did with them; and it notes, without counting it as a finding (the user's decision of 2026-12-06), a scan without concatInfo whose several stimfiles' events differ (an average of scans with a stimfile each, a scan linked to several; mgl stimfiles compared trial by trial, their volumes and every variable's values, whatever variable an analysis names); read only (the session opened with `mlr.read_only`, or a view of the open one made and deleted); a scan whose stimfiles cannot be read is noted, not checked (cli.py `check_stimfiles`) | cli.py |
| concatTSeries.m:85 calls mrParamsDialog(paramsInfo) without a title: its window is mrParamsDialog's 'Set parameters' (mrParamsDialog.m:123); so does the dialog asking for the warp's base scan (concatTSeries.m:115) | the same for both (the port's were titled 'Concatenate time series' and 'Warp base scan'; the status bar's 'Concatenate time series done' and the registry's label are unchanged) | analysis/concat.py |
| a path given by a script is `[stripext(fullfile(startPathStr,pathStr)),'.mat']` (loadAnalysis.m:57-64), and fullfile pastes an absolute path under startPathStr (by default the group's folder: `<group folder>/Users/.../erAnal.mat`), where no file is found ('Analysis ... not found.'); '~' is not expanded | an absolute path -- or one starting with '~', the home folder -- is the file itself, as the port's loadROI and loadOverlay take one (MATLAB's own way, the folder as startPathStr, works as in MATLAB); a start_path starting with '~' is expanded; a relative name is joined as fullfile joins it (one separator, '/./' taken out, separators not repeated); a relative start_path is taken from the working directory (MATLAB's exist/load also search its path) | edit/filesave.py `load_analysis` |
| a file that cannot be read, holds no variable, or whose first variable is not an analysis (not a struct, or a struct without groupName) stops loadAnalysis with an error (load's; `varNames{1}`'s; viewSet newAnalysis' '(viewSet:newAnalysis) Invalid analysis' warning, then `analysis.groupName`'s), the files before it loaded, its message box left open; a folder named like the file passes exist(...,'file') and fails in load | a warning naming the file and why ('(loadAnalysis) Could not read <file>: <reason>. No analysis loaded from it', '(loadAnalysis) <file> holds no variables: no analysis loaded from it', '(loadAnalysis) The first variable of <file>, <variable>, is not an analysis (a struct with a groupName field): no analysis loaded from it'), and the next file loads; a folder is 'Analysis <file> not found.' | edit/filesave.py `load_analysis` |
| a file chosen in the dialog whose name does not end in .mat is read by load() as ASCII data (a MAT file named so fails) | read as a MAT file whatever its name | edit/filesave.py `load_analysis` |
| fewer names than files -- also a text name with a cell of paths (`name = {name}`) -- fail at `name{p}` (loadAnalysis.m:98) for the first file without one, after the files before it loaded | ValueError before anything is loaded: '(loadAnalysis) N analyses to load but M name(s) given: name needs one per file' | edit/filesave.py `load_analysis` |
| `mrMsgBox(['Loading analysis: ',file,'. Please wait'])` ... `mrCloseDlg(h)` (loadAnalysis.m:91, 102): with the 'verbose' preference 'Yes' a msgbox (not modal) shown while the file loads, closed when the analysis is installed; otherwise printed in the command window | printed (mlr.disp: terminal and log) unless 'verbose' is 'Yes'; then a progress window holding the text, shown while the file loads and closed when it is installed, also when the file holds no analysis (an information box cannot be closed by its caller; mrAlign's 'Loading volume. Please wait' is a progress window too, align/fileops.py); in the window a busy cursor while the files load | edit/filesave.py `load_analysis`, `_msg_box` |
| File > Analysis > Load (mrLoadRetGUI.m:799-803): loadAnalysis(view) -- uigetfile 'Choose one or more analyses' in the group's folder (MATLAB's current folder when that is not a folder), several files, only .mat files listed --, then refreshMLRDisplay; viewGet dataDir makes the group's folder when it is missing (viewGet.m:133-135) | the same dialog through mlr.ui (several files; the group's folder, else the session's folder), then resync and redraw; errors in the error dialog, warnings in the status bar; the Qt dialog lists every file (QtUI.get_file does not pass the filterspec on); nothing is written, no folder made, so a window opened read-only loads analyses too; it waits while another window is half-way through a command. (Scripts: `load_analysis(v, 'erAnal')` is MATLAB's `loadAnalysis(v,'erAnal')`; io/session.py's `load_analysis_file` stays the file part, raising for a missing file) | gui/mainwindow.py `_load_analysis` |

## mrDispOverlay in the window (2026-12-07)

The user's request: "a port of mrDispOverlay, which is an incredibly useful and important tool"
-- a map computed in a script shown in the mrLoadRet window, fully interrogable, as MATLAB's
`mrDispOverlay(map, scanNum, groupNum)` starts mrLoadRet with it. His answers: the window opens
in-process (IPython/Jupyter: live, the prompt back; a plain script: waits until it is closed),
`get_mlr_view()` (getMLRView) returns its view so that later calls add to the same window, a
view passed in that has a window is installed into and redrawn, saveName saves without showing;
a terminal command `mrpytools disp-overlay`; the help; the MATLAB check; MATLAB's evalargs
option strings besides the keywords. The port: analysis/dispoverlay.py `mr_disp_overlay` /
`mrDispOverlay`, `get_mlr_view` / `getMLRView`, `wait_for_windows`, `load_overlay_maps`
(Qt-free: the decisions `display_mode`, `event_loop_plan`, `ipython_state`, what happens after
the install and on Ctrl-C, and every refusal), gui/show.py (the window: `open_window`,
`after_open`, `wait_for_windows`), cli.py `disp-overlay`, edit/imports.py's reader shared with
File > Import > Overlay (`image_frames`, `overlay_fit`, `scan_space_frame`; importOverlay's
behaviour unchanged). Validation: validation/dispoverlay_check.m (suite 'dispoverlay'),
tests/test_dispoverlay_reference.py, tests/test_dispoverlay.py, the GUI tests at the end of
tests/test_gui.py. A review the same day (its fixes below, marked "review"): read-only lost when
the session closed (now remembered for the folder: core/mlr.py, the read-only row of "Window >
New Window"), `--name`, the maps stored by reference, show=True with a save name saving the
window's analysis, refusals after the window had opened, the docs.

| MATLAB | mrPyTools | |
|---|---|---|
| no view and no saveName (and one output or none): `v = mrLoadRet` -- mrOpenWindow: newView, the mrLoadRetGUI figure, mrLastView.mat restored (its analyses loaded: the overlays then go into the group's current analysis, if it has one) --, the overlays installed there, the window set to the group and the first scan and redrawn | the same: gui/show.py `open_window` -- a MainWindow on the session, mrLastView.mat restored as `mrpytools gui` does, the selected plugins loaded with the process' first window --, the overlays installed into its view, the window set and redrawn | As MATLAB (until 2026-12-07 a new view, returned) |
| mrDispOverlay opens mrLoadRet first (mrDispOverlay.m:92) and installs an analysis passed in (:114) before anything is checked: a group out of range (viewSet curGroup's mrErrorDlg), an analysis whose group the session lacks, a colormap or option value that cannot be used fail with the window open and the analysis installed | (review) every refusal decided from the arguments and the session comes first -- before the window opens and before viewSet newAnalysis installs an analysis passed in: the group (a number in range -- out of range the same text as viewSet's, '(viewSet) groupNum 7 out of range: [1 2]' --, a name found, an analysis struct's groupName), the scans (given, in range), params a struct, d with one scan only, a colormap name that evaluates, range and clip numbers, a map that holds numbers, malformed option strings, a save name while the session is read-only (ReadOnlySessionError); with no session open the current folder's is opened first (mrGlobals) or the call is refused at once. A map of another size than the scan's is still viewSet newOverlay's warning, not installed (MATLAB's) | Fixed |
| mrDispOverlay's help: "pass ... empty if you don't want to display at all" -- its code takes `[]` as no view (ieNotDefined) and opens mrLoadRet all the same, unless saveName is given or two outputs are asked for | `v=None` (MATLAB's `[]`) opens the window too, as MATLAB's code does ("What the user sees should match his MATLAB as it runs"); `show=False` is "not at all" | As MATLAB (its code, not its help) |
| two outputs, `[v analysis] = mrDispOverlay(...)` without a view: nothing shown -- a new view, the analysis returned, the view deleted (deleteView empties the caller's v) | Python cannot tell how many values the caller takes: `show=False` gives MATLAB's two outputs (v None, the analysis); without it `v, a = mr_disp_overlay(...)` opens the window. `show=True` (port only) opens the window also with a save name: (review) first exactly MATLAB's saveName call -- a new view, a new analysis (analName) saved as <saveName>, the view deleted --, then the window, the overlays installed there without the save, an analysis the window restored keeping its name (until the review the window's restored analysis -- a corAnal, say -- was renamed <saveName> and saved with every overlay it holds); the analysis returned is the window's. With a view that has no window show=True is refused | Unavoidable (the mapping documented in the help) |
| deleteView of the last view clears MLR (deleteView.m): after a saveName call or two outputs without a view, when the session had no other view, MLR is empty -- and the next call's mrGlobals loads the current folder's session again | (review) the view a call makes and deletes (saveName, `show=False`, and its clean-up after a failure) leaves the session open (core/view.py `delete_view(v, keep_session=True)`): a Python script opens its session by path (`open_session`), so closing it would make the script's next call fail -- or open whatever session the current folder holds, writable (it lost read-only that way) | Deviation |
| MATLAB's prompt comes back at once and the window stays live (MATLAB's event loop always runs) | IPython with Qt's event loop (%gui qt, %matplotlib qt): the same; IPython without an event loop (also ipykernel's inline, notebook / nbagg, ipympl / widget backends): Qt's turned on (IPython's enable_gui('qt'), what %gui qt does; a line says so) and the same -- when that fails, the call waits, with a line; Jupyter: the same (a cell does not run inside Qt's loop: ipykernel leaves it when a message arrives and runs it again between cells; ipykernel 7.0.0 and 7.0.1 broke GUI event loops, 7.1.0 fixed them); IPython with another toolkit's loop ('osx', which pyplot turns on with matplotlib's default macosx backend on a Mac, tk, ...): IPython refuses %gui qt while it runs, so the call waits, with a line saying how to get a live window -- `%matplotlib qt` before plotting, or `%gui` (no argument: turns that loop off) then `%gui qt`; `ipython file.py` without -i, a plain script, `python -c`, the plain `python` prompt: the call shows the window and waits until it is closed (matplotlib's show()); inside the mrLoadRet program (a plugin's, an analysis', a callback's code, while Qt's event loop runs): never waits, never a second loop; `block=True` / `block=False` override (not inside a running loop) -- (review) `block=True` waits also after a call into a window's view; a script making several calls: `block=False`, then analysis/dispoverlay.py `wait_for_windows()` (no Qt there; returns at once when no window is open, and inside a running loop) | Deviation (a script has no event loop: without the wait its window would close with it); the automatic %gui qt a call open to his veto |
| Ctrl-C while MATLAB runs: its prompt | in a call that waits: File > Quit of the asking window (mrQuit: mrLastView.mat saved unless read-only), then KeyboardInterrupt; Ctrl-C again stops waiting at once, the windows left as they are -- (review) except while a modal dialog is open: its own event loop runs until it is answered, and the wait ends then (`mrpytools disp-overlay`: exit status 130) | Port only |
| mrLoadRet needs the current folder to hold mrSession.mat ('(mrLoadRet) No mrSession.mat found in current directory'), and refuses when it is not under MLR's homeDir and holds another session (its five lines); mrGlobals takes the current folder's session when MLR has none | the window opens on the session open in the process (`open_session`), wherever the current folder is -- no chdir --; the current folder's session when none is open, as mrGlobals; with neither a clear error (open_session first), before anything opens | Deviation (the port's scripts name their session; MATLAB works in its folder) |
| a second call without a view while a window is open: mrLoadRet opens another window -- each window restores mrLastView.mat, each at the figure position mrLoadRet saved (on top of each other) --, the overlays installed into the new one; getMLRView then returns the last one, '(getView) Multiple figures open, returning last one' | the same (the new window joins the open ones' user interface, graph windows and job runner, as Window > New Window's), opened 30 pixels right of and below the last one | As MATLAB; Deviation (minor: the place) |
| a view passed in that has a figure (getMLRView's): installed into, then viewSet curGroup / curScan and refreshMLRDisplay of that window | the same: the window's controls follow the view (mlrGuiSet) and it redraws; a view no longer live (deleted, its window closed, its session closed) is refused, a view number is taken as viewGet takes it | As MATLAB; Fixed (a dead view) |
| -- (MATLAB runs in one thread) | a call that would open, redraw or wait for a window from a thread other than the main one is refused with a clear message (Qt's windows live in the main thread); into a view without a window it works | Port only |
| closing a window -- its close button (CloseRequestFcn @mrQuit, mrOpenWindow.m:24) -- or File > Quit is mrQuit: mrLastView.mat saved (with the analyses the window holds: the overlays installed; the close button saves the view opened last, File > Quit the window's own), every window closed, `clear global MLR` | (2026-12-08: this row said "the same" for any close) File > Quit, and closing the **last** window, are mrQuit (gui/mainwindow.py `_quit`, closeEvent): mrLastView.mat saved unless read-only, the session closed -- a script's views on it with it --, the interface installed before put back; after a call that waited, the returned view is None. Closing **one of several** windows -- each call without a view opens one -- closes only that window: its view deleted, nothing saved, the session open (MATLAB's figure DeleteFcn: the close-button row of "Window > New Window"). A session open read-only (`open_session(folder, read_only=True)` or `mlr.read_only = True` in the script, or the program's --read-only) gives a read-only window: mrLastView.mat not saved, every writing command refused -- (review) and stays read-only: closing it remembers the folder, which every later call of the process opens read-only again (a second window, a call after the window closed: the read-only row of "Window > New Window"); since 2026-12-08 a call that finds no session open then opens any current folder's session read-only (the row after that one) | As MATLAB (File > Quit, the last window); Deviation (one of several windows: "Window > New Window"); Port only (read-only) |
| -- (mrOpenWindow failing leaves MATLAB's figure half made) | (review) a window whose view fails to open goes again without ending the session -- its view deleted, nothing saved, read-only as it was --, the error raised (gui/show.py `_discard_window`; closing it would be mrQuit when it is the only window: the script's session closed under it, mrLastView.mat written when only the redraw had failed) | Port only |
| -- | without PySide6 (the 'gui' extra), or on Linux without a display (no DISPLAY or WAYLAND_DISPLAY, no off-screen Qt platform: making the QApplication would end the process), the window cannot open: a warning saying so, and the overlays go into a new view without a window, which is returned (with the analysis); `mrpytools disp-overlay` refuses (exit status 1) unless --save-name | Port only |
| MATLAB's values are copies: the maps the overlays hold, the d installed and the analysis returned are the caller's own | (review) the maps are copied once each (a map for several scans one copy; a nested list becomes an array); they were the caller's arrays, so changing one afterwards changed the overlay without the display seeing it. `d` is installed as given and the analysis returned is the view's own struct (view_get's design: what the view holds, not a copy): changing either changes the view's analysis -- the help says so (`analysis.copy(deep=True)` for one of one's own) | Deviation (Python's references, documented); As MATLAB (the maps) |
| getMLRView with no window: mrGlobals makes MLR from the current folder first (its side effect: '(getView) No current MLR is running' is never printed), [] returned without a word | None, without a word; no session opened | Deviation (no side effect) |
| getMLRView with an argument: `help getView` (another function's name) | get_mlr_view's help printed, None returned | Fixed (minor) |
| a group given by name: installed (viewSet curGroup takes a name), saved -- then, when no window shows the overlays (a saveName, two outputs, a view without a figure: mrDispOverlay.m's last `else` branch; with a window its `viewSet(v,'curGroup',groupNum)` takes the whole name), the last `viewSet(v,'curGroup',groupNum(1))` takes the name's first letter: '(viewGet) Could not find group: S', a warning, mrErrorDlg '(viewSet) groupNum ... out of range' (the view made by the call is not deleted) | the group's number throughout: no error | Fixed (a crash after the save) |
| an analName that is no MATLAB name ('my anal'): `a.(analName)` fails before anything is installed | used as given (the analysis named and typed 'my anal') | Fixed |
| overlayNames as one text ('overlayNames=abc'): `overlayNames{1}` fails | one name: 'abc', then 'abc2', ...; (review) a numpy array of texts -- overlayNames or colormapType -- is a list of names (it was joined into one text) | Fixed |
| no maps (`{}`) and one scan: without overlayNames, `length(overlayNames)` fails at mrDispOverlay.m:197 (numOverlays is 0, so the loop that would name the overlays never assigns overlayNames) -- for a new analysis and for the view's current one alike; with overlayNames given, d goes into the current analysis (viewSet newd), and a new analysis fails at `dateString` (:294; set only in the overlay loop) | d installed in both cases, into the current analysis (viewSet newd) or a new one dated now | Fixed |
| a scan the group does not have (scan 5 of 3): no error -- the overlay's data cell grows past the group's scans, viewSet newOverlay warns '(viewSet:newOverlay) Incorrect number of scans in overlay...' and installs no overlay (a new analysis goes in without it), and the last viewSet curScan prints '(viewSet) Scan 5 out of range [1:3]' | refused before anything is opened or installed: '(mrDispOverlay) Scan 5 out of range [1:3] of group Raw: nothing installed' (ValueError) | Deviation (an error where MATLAB warns and installs no overlay) |
| d with several scans into the view's current analysis: the overlays installed, then viewSet newd fails (`(scanNum > 0) && ...` of a vector) | refused before anything is installed (as for a new analysis: section "Concatenate: projectOutMeanVector") | Fixed |
| params that is no struct ('params', 5): `o.params.scanNum = []` fails | refused (TypeError) before anything is installed | Fixed (the same outcome, a clear message) |
| the view made by the call (saveName, two outputs) stays in MLR when the call stops half-way (an error; '(mrDispOverlay) Only N overlays found for M scans', after which two outputs fail: 'Output argument analysis not assigned') | deleted (the session kept: the row of deleteView above); '(mrDispOverlay) Only N overlays ...' returns `(v or None, None)` | Fixed (minor) |
| option strings: evalargs assigns whatever they name in mrDispOverlay's workspace without a word -- a misspelt option is ignored silently, 'v', 'overlay', 'scanNum' or 'groupNum' change the call --; 'name=' with nothing after it is an index error | MATLAB's names read with evalargs' rules (`evalargs`: a number, a quoted text evaluated, a text; 'name', value whatever value is; a name last alone is 1; a non-text skipped; the last assignment counts; 'params.x' builds params); any other name ignored with a line saying so (the four arguments: how to give them); keywords too, by MATLAB's names or snake_case ones (overlay_name, overlay_names, colormap_type, anal_name, save_name), after the strings; a keyword that is no option raises TypeError; 'name=' raises ValueError | Deviation (the port's lines); Kept (an error) |
| `'name=value'` whose value mrStr2num reads as a number goes into evalargs' string as it is, and MATLAB evaluates `name=value` (mrUtilities/MatlabUtilities/evalargs.m:71-73): `'clip=0.1 -0.1'` is 0.1 minus 0.1 = 0 there, `'range=-1 1'` a syntax error ("Invalid expression"), `'x=1:3'` the vector [1 2 3] | (review, documented) the numbers mrStr2num reads are the value -- `'clip=0.1 -0.1'` is [0.1 -0.1], `'range=-1 1'` [-1 1] --; a text that MATLAB's str2num evaluates but the port's does not (`'x=1:3'`) stays the text '1:3'. Write `'clip=[0.1 -0.1]'` to get both programs' [0.1 -0.1] | Deviation (minor: values read, not evaluated) |
| a text where the view goes (`mrDispOverlay(map,1,2,'overlayName=x')`): viewGet fails on it | TypeError: the options follow the view, pass None (MATLAB's []) | Fixed (the message) |
| a numeric overlayName ('overlayName=2' reads as the number 2): fixBadChars fails on it | num2str's text, made a valid name: 'x2' | Fixed (minor) |
| cmap given as a name ('cmap=jet'): installed as the text, which the display cannot use | the colormap that name gives with 256 entries, as viewSet 'overlayCmap' evaluates a name (`name(256)`) -- except (2026-12-08) mrTools' colormaps of grays then colours, redGreenCmap, coolCmap, hsvDoubleCmap, overlapCmap, cmapExtendedHSV, bicolorCmap and rygbCmap (analysis/dispoverlay.py `_GRAYS_THEN_COLOURS`), made with 0 grays and 256 colours: `name(256)` gives 256 grays before the colours (redGreenCmap(256): 256 grays and 96 colours, most values drawn grey), and bicolorCmap(256) / rygbCmap(256) fail (numColors has no default; MATLAB errors too) --; (review) a name not known refused before anything is installed | Port only |
| an empty map among the maps: `min(minOverlay, min([]))` is [], so the default range and clip are [] | the empty map left out of the default range and clip | Fixed (minor) |
| the printout: viewSet newOverlay's disppercent ('(viewSet:newOverlay) Installing overlays for X' and its timing); saveAnalysis' 'Saving <file>...done' | the newOverlay line without the timing; (review) 'Saving <file>...done' as MATLAB's (edit/filesave.py `save_analysis` prints it since 2026-12-07; it printed nothing) | Deviation (minor; code outside mrDispOverlay) |
| -- | `mrpytools disp-overlay <session> <map> [<map> ...]` (port only): image files made by other programs read and checked as File > Import > Overlay reads them (mlrImageLoad: NIfTI .nii / .nii.gz, .hdr/.img, a .mat holding one array; every frame of a 4-D file a map -- (review) a file whose header gives no frame refused with a message naming it (it was skipped without a word) --; dimensions against each scan's: the same as they are -- with --use-sform resampled through the sform when it differs --, others resampled through the file's sform, as importOverlay forces useSform, others without an sform refused with importOverlay's reason, before anything is shown or saved); the maps to the scans by mrDispOverlay's rule (one scan: every map an overlay; several: a map per scan or one for all; other counts refused); overlay names from the files ('<name> (frame k)'); MATLAB's options as flags (--scan, --group by number or name, --name / --overlay-name (review: --name added, his spelling), --overlay-names, --range, --clip, --cmap by name, --colormap-type, --interrogator, --anal-name, --save-name, --read-only, --use-sform, --interp-method); negative numbers in any spelling, '-5e-1' too (review: argparse before Python 3.14 takes it for an option); the window opened and waited for (closing it is mrQuit), or with --save-name the analysis saved without it -- an existing file refused unless --overwrite, --save-name with --read-only refused --; it runs in the session's folder, as `mrpytools gui`; exit statuses 0, 1 (refused before anything is shown or saved, or failed once the window was open: the window closed again without writing), 2 (contradictory flags), 130 (Ctrl-C) | Port only |
