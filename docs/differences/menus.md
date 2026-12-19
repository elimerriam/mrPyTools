# Differences from MATLAB mrTools: menus, dialogs and plots

Part of [the index of differences from MATLAB](../differences.md).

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
| Calculate Distance: getpts on the main axes, blocking; the segments drawn with `line(...,'linewidth',3)` until the redraw; the distances printed in the command window | a point-picking mode on the main image (click adds a point -- the line follows the pointer --, double-click or Enter finishes, Backspace removes the last point, Esc or any other command cancels; the points clicked are getpts' points, one per click wherever it is -- on a point picked before and on the line too, so a path can come back to a point --; since 2026-12-19 a point can also be dragged, a new one dragged out of the line (a dragged point stays on the image), Backspace removes the point under the pointer when the last one is not in its reach, Esc first undoes a press that still holds a point, and the double click ends the picking when its button is released, as the ROI tools' line: docs/differences/general.md, the drawROI rows; the line has a dark surround, and the status bar adds these keys to calcDist's prompt); the line stays until the redraw (painted at once, as MATLAB's drawnow does: `mlr.ui.drawnow`); the wait cursor while the two surfaces load and Dijkstra runs (not while picking: `mlr.ui.wait_cursor`); the distances (MATLAB's lines) go to the log and to an information dialog, with any far-point warning; fewer than two points: a warning, and the surfaces are not loaded (MATLAB loads them, computes nothing and says nothing) | plot/calcdist.py, gui/mainwindow.py `pick_points` |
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
