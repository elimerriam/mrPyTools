# Differences from MATLAB mrTools: mrAlign

Part of [the index of differences from MATLAB](../differences.md).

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
`est_motion3` (with `return_weights` for its second output, and `voxel_size`, which MATLAB's
does not have: the first row of the next table). Validated against literal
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
| **computeAlignment's rigid-body motion is estimated in voxels** (2026-12-23). estMotion3 has no voxel-size input: with the rotation flag its equations' rotation columns are built from the voxel indices (`fz.*y - fy.*z`, `fx.*z - fz.*x`, `fy.*x - fx.*y`, the grids `meshgrid(1:size(vol1,2), ...)`), so the `M` it returns is a rotation and a translation *of voxel coordinates*, and computeAlignment composes it as it is (`M = permuteM * M * permuteM; xform = xform * M`). With cubic voxels that is a rigid-body motion of the head. With others -- a thick-slice inplane anatomy, a run aligned directly, any source whose reduced voxels are not cubes -- it is not: the iterations converge to the best rotation of voxel indices, and what the run adds to the alignment shears the source in millimetres and stops short of the true alignment, while xformIsRigidBody says 1. Measured in the port, which follows MATLAB here line by line (from the headers, Compute Coarse Alignment then Compute Alignment, a head phantom whose true alignment is known -- a rigid-body motion of 3, -2 and 2.5 degrees and 3 to 4 mm --, eight phantoms each; distances at the source's eight corners): source voxels 1.5 x 1.5 x 4.5 mm, 3.3-3.6 mm from the true alignment and 0.8-0.9 mm off any rigid body; 2.5 x 2.5 x 3 mm, 0.7-2.8 mm and 0.5-2.0 mm; 3 x 2 x 2.5 mm, 2.3-4.8 mm and 1.2-1.7 mm; 2 x 2 x 4 mm, 0.2-0.8 mm and up to 0.3 mm (its coarse run works on 4 mm cubes: only the fine run is affected); 2.5 mm cubes, 0.1-0.3 mm, a rigid body. Without noise or interpolation (a smooth function sampled on 2.5 x 2 x 5 mm voxels) the iterated estMotion3 stops 0.62 voxel from the true motion. Read in mrTools' sources (estMotion3.m, computeAlignment.m); MATLAB's own run on a synthetic pair is the suite `mralignvoxels` (README, "mrAlign validation against MATLAB": `tools/mralign_voxels_pair.py`, then `mralign_check` with that pair), **not yet run** | **in millimetres**: estMotion3 gets the sizes of the voxels it works on -- the source's `pixdim(2:4)` times mrReduceVolume's factors, in the arrays' order -- whenever they are not cubes (equal to 1e-5: a header's single precision) and Rigid-body Alignment is on, and writes the same equations in units of length: each derivative divided by its voxel size, each coordinate multiplied by it (analysis/registration.py `est_motion3(..., voxel_size=)`; the result `M = S \ [R t; 0 0 0 1] * S` is composed as before). Each step, and so everything a run adds to the alignment it started from, is then a rigid-body transformation in mm. The same phantoms: 0.08-0.12 mm, 0.2-0.5 mm, 0.2-0.4 mm and 0.12-0.17 mm from the true alignment -- what cubes of those sizes reach --, rigid to rounding (1e-13 mm); on three phantoms each, a stack of only 10 or 12 thick slices, which computeAlignment pads, 0.02-0.23 mm, and with Reverse Contrast 0.3-0.9 mm (MATLAB's way 1.0-5.3); the smooth function: the true motion to 3e-15 voxel. The run says once, in the log and the status bar, '(computeAlignment) The source's voxels are not cubes (1.5 x 1.5 x 4.5 mm): the rigid-body motion is estimated in millimetres. MATLAB's mrAlign estimates it in voxels, ...'. **For such a source mrPyTools computes another alignment than MATLAB, by up to millimetres.** Unchanged: cubic voxels (MATLAB's call with its nine arguments, the same numbers bit for bit); a run without Rigid-body Alignment (an affine motion is the same least-squares fit in voxels and in mm); the displacement `maxdisp` and its 0.1 threshold, still in voxels (below). `AlignmentRun(state, resolution, matlab=True)`, `compute_alignment(..., matlab=True)`, or `compute.MATLAB_VOXEL_RIGID = True` for every run (the window has no switch: it starts its runs without the keyword) estimate in voxels as MATLAB. Not touched: an alignment that is no rigid body before the run stays none, since a run adds a rigid-body motion to it -- one MATLAB's mrAlign computed for such a source, or one turned with the Rotation fields on a destination whose voxels are not cubes (they turn the destination's voxel coordinates, as MATLAB's); and **motion compensation, whose estMotionIter3 / estMotionInterp3 call estMotion3 the same way** (analysis/motioncomp.py: as MATLAB, in voxels -- measured without noise for a 1 degree nod on 2 x 2 x 3 mm voxels: 0.5 mm at the volume's corners where cubes leave 0.2; 1.5 mm for 3 degrees; not changed here) |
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
  ~2e-4 rad to stop before NIter (the real pair: 0.14-0.44 after 8 fine iterations). Also when
  the motion itself is estimated in millimetres (the table above): `M` is that motion in voxel
  coordinates. A run can also settle into two alternating states just above the threshold (the
  robust estimator's; seen once in eight coarse runs of a phantom with either estimate): it
  then goes on to NIter and asks.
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

## mrAlign: the port's own "Compute Alignment with" -- ANTs, AFNI, FSL FLIRT, FreeSurfer bbregister (2026-12-20)

**Compute Alignment > Compute Alignment with > ANTs / AFNI / FSL FLIRT / FreeSurfer bbregister
(boundary-based)**: a submenu and four items mrAlignGUI.fig does not have (align/state.py
`PORT_ONLY_TAGS`). Each opens a dialog of the program's main options, runs the program on the two
loaded images and puts its result into the alignment, as Compute Alignment does with mrTools' own
estimation. MATLAB's mrAlign only reads a matrix computed elsewhere (File > Import > 'import from
FLIRT alignment text file', ported as it is). The programs are optional: the package needs none
of them and stays on numpy alone; an item whose program is not installed says where it looked.

Code: align/external.py (Qt-free: finding the program, the temporary files, the command lines,
the conversions, `ExternalRun` -- a run with `AlignmentRun`'s protocol --, `external_alignment`
for scripts, `external_alignment_menu` the menu command), align/runner.py
`AlignmentRunner.start_external` (the run in the window's worker thread). Tests:
tests/test_align_external.py (the conversions as exact round trips, the readers, the command
lines, the discovery, whole runs with stand-in programs -- these run anywhere --, and each real
program on synthetic volumes with a known answer, skipped where the program is not installed),
tests/test_align_runner.py (the runner), tests/test_gui_align.py (the menu).

### What a run does

- **Linear registration only** -- rigid body, or with scaling / a full affine where the program
  has it: what an xform can hold. Nonlinear warps (ANTs' SyN, 3dQwarp, FNIRT) are not offered.
- **It starts from the alignment mrAlign shows** (`guiXform * xform`), as Compute Alignment does:
  the program refines it. The temporary source file's header holds that alignment, so that the
  program -- told to start from the headers, or given the matching start matrix -- begins there.
  A current alignment that is not a rigid-body transformation in millimetres starts the program
  from the nearest rigid-body alignment with the source's true voxel sizes. That is the case
  after a run with scaling -- a rigid-body run then asks first (the scaling would be dropped;
  computeAlignment's own flag, `xformIsRigidBody`, says that one was computed) --, but also,
  when voxels are not cubes, after a rotation with the Rotation fields, which turn the
  destination's voxel coordinates, and with an alignment that MATLAB's mrAlign computed, whose
  rigid-body estimation works in voxels (mrPyTools' own Compute Alignment estimates in
  millimetres since 2026-12-23 and adds only a rigid-body motion: the first table of this
  file): a message says it, with how far the alignment is from a rigid body. A run with more
  degrees of freedom says so too.
- The two images are written as temporary NIfTI files (32-bit float, NaN and Inf as 0; for
  bbregister only the source: its target is the subject's own volume) in a folder of the
  system's temporary directory, removed when the run ends (kept on request, after a failure --
  the error names it -- and for a result that is asked about). **Nothing is written next to the
  user's data**, so the items work with `--read-only` too.
- The result is kept as computeAlignment keeps one: the previous alignment and the fields' manual
  rotation / translation go to Undo Last Alignment, the fields to 0, `xformIsRigidBody` is
  whether the run had 6 degrees of freedom, the corrected volumes of Check Alignment are cleared
  (it recomputes them). The exact command line, the program's version, the run time and how far
  the alignment moved (millimetres, the largest displacement over the source's eight corners) go
  to the log / the terminal, so that the registration can be repeated outside mrAlign; the last
  of them -- how far the alignment moved, or that the program was stopped -- stays in the
  window's status bar for 20 s.
- Stop Computing (also the wait bar's Cancel) ends the program -- and the programs it started --
  and leaves the alignment as it was: an external program has no half-way result to keep, so
  there is no 'Keep Computed Xform ?' question. Closing the window during a run does the same.
- The wait bar shows the elapsed time, not a fraction: the programs report no usable progress.
- Not used by the external programs in this version: the crop region (a message says so when one
  is set), Ignore Zero Voxels, Robust Alignment, Display Alignment Steps. Reverse Contrast (T2\*)
  and Rigid-body Alignment only choose the dialog's defaults (the cost function or contrast; 6
  degrees of freedom or the program's smallest non-rigid choice).

### The frames and each program's convention

`xform` maps 0-based source voxels to 0-based destination voxels. With `G_d` the destination's
geometry (its qform when qform_code > 0, else its sform made exactly rigid with the true voxel
sizes, else the voxel sizes alone), `H_s` the source's start header (the rigid pose nearest to
`G_d * guiXform * xform`) and `T` the program's map from the source's world to the destination's:
`xform_new = inv(G_d) * T * H_s`. Both temporary files carry qform = sform.

| program | roles | what it writes, and how it is read |
|---|---|---|
| FSL FLIRT | `-in` source, `-ref` destination, `-init` the start | FLIRT ignores the headers but for the voxel sizes and the determinant's sign. `-omat` maps the input's to the reference's "FSL coordinates": voxels times voxel sizes, with the x axis flipped (`i -> Nx-1-i`) when the header's determinant is positive. `xform_new = inv(Sc_d Fl_d) * M * (Sc_s Fl_s)`; the start matrix is built the same way |
| AFNI 3dAllineate, align_epi_anat.py | `-base` (epi) source, `-source` (anat) destination: the cost is computed on the source's grid, as mrAlign's own | AFNI ignores a dataset's obliquity, so both temporary datasets are cardinal: the source keeps its voxels and gets the cardinal header nearest its pose; the destination is resampled (trilinear, numpy) onto a cardinal grid of that frame with its own voxel sizes -- for 3dAllineate only the part within 50 mm of the source, for the script the whole volume (it strips the skull) --, or written as it is when it already is cardinal there. The `aff12.1D` matrix (3dAllineate's `-1Dmatrix_save`; the script's `<anat>_al_mat.aff12.1D`, the same matrix) maps the base's to the source's coordinates in AFNI's DICOM (LPS) millimetres: `T = L * M * L`, `L = diag(-1,-1,1,1)`, then back through the cardinal frame |
| FreeSurfer bbregister | `--mov` source; the target is the subject's `mri/orig.mgz` and surfaces, not the destination file | `--init-header` starts from the source file's header. The `.lta` holds the source-voxel to orig.mgz-voxel matrix (type 0; a RAS-to-RAS file, type 1, is read too): `xform_new = inv(G_d) * vox2ras(orig.mgz) * M`. **The destination must lie in the FreeSurfer subject's scanner frame** (the canonical volume made from that reconstruction): the run compares the destination with orig.mgz through the two headers first and asks before going on when they do not match |
| ANTs antsRegistration | fixed destination, moving source; no initial transform (the headers hold the start) | `<prefix>0GenericAffine.mat`, a MATLAB Level-4 file (read by a reader of its own: io/matfile.py reads Level 5 and 7.3): ITK's transform maps a point of the fixed image to the moving image, `A (p - c) + c + t`, in LPS: `T = L * inv(F) * L` |

### Finding the programs

For each program, in this order: mrPyTools' own environment variable; the program's own
(`FSLDIR`, `FREESURFER_HOME`, `ANTSPATH`); the `PATH`; the running Python's environment and the
usual conda folders (ANTs); the standard install folders (`/Applications/fsl`, `/usr/local/fsl`,
`/Applications/freesurfer`, `/usr/local/freesurfer`, `/Applications/afni`, `~/abin`, ...), where
a folder of version-numbered installs is searched newest first. A candidate counts only if the
program **runs** (a version call): an install that exists but fails to start is passed over, and
named in the "not found" message. The program gets the environment it needs (`FSLDIR` and
`FSLOUTPUTTYPE=NIFTI`; `FREESURFER_HOME`, `SUBJECTS_DIR` and FreeSurfer's `bin` on the PATH;
AFNI's folder on the PATH), whatever the shell mrAlign was started from had set. mrPyTools' own
variables: `MRPY_ANTS_BIN`, `MRPY_AFNI_BIN` (the folder that holds the programs), `MRPY_FSLDIR`,
`MRPY_FREESURFER_HOME` (the installation). The first search runs the programs' version calls
(a second or two, the wait cursor meanwhile; an install that does not answer costs 15 s).

bbregister runs with `NO_FSFAST` set: it sources FreeSurfer's set-up script, which otherwise
**creates `~/matlab/startup.m`** (adding FreeSurfer's MATLAB folders to MATLAB's path) when the
user has none. bbregister does not need FS-FAST: with the variable its result is the same
(checked with the real program), and nothing is written into the home folder. FLIRT and the
AFNI programs write nothing there either (AFNI with `AFNI_DONT_LOGFILE`).

### The dialogs

One dialog per program (`external.params_info`; the same names are the keys of a script's
`params` dict, `external.default_params`). Every dialog ends with `extraOptions` (text added at
the end of the command line) and `keepFiles` (keep the temporary folder).

| program | parameters (the default first) |
|---|---|
| ANTs | `dof` 6 (a Rigid stage), 7 (Rigid, then Similarity), 12 (Rigid, then Affine); `cost` MI, Mattes (mutual information, 32 bins), CC (cross-correlation, radius 4). Four levels (shrink 8x4x2x1, smoothing 3x2x1x0 voxels, at most 1000x500x250x100 iterations), intensities winsorized at 0.5 % and 99.5 % |
| AFNI | `program` 3dAllineate (the volumes as they are), align_epi_anat.py (AFNI's script for an EPI and a T1 anatomy: it strips the anatomy's skull and masks the EPI first); `dof` 6 (shift_rotate), 9 (shift_rotate_scale), 12 (affine_general); `cost` lpc+ZZ with Reverse Contrast, else lpa+ZZ -- also lpc, lpa, nmi, hel, mi, crM, ls; `search` small (3dAllineate -onepass; the script's own 6 degrees and 10 mm), medium (-twopass; -big_move), large (-twopass -maxrot 45 -maxshf 40; -large_move); for the script `anatHasSkull` (on) and `epiStrip` 3dAutomask, 3dSkullStrip, None |
| FSL FLIRT | `dof` 6, 7, 9, 12; `cost` (also the search's) corratio, mutualinfo, normmi, normcorr, leastsq; `search` none (-nosearch: FLIRT refines the start), moderate (rotations up to 20 degrees), full (FLIRT's own 90 degrees) |
| FreeSurfer bbregister | `subject` (the subject's folder: filled in when the destination lies in its `surfRelax` folder beside `mri/orig.mgz`); `contrast` of the source: t2 with Reverse Contrast, else t1; `dof` 6, 9, 12; `init` header (the current alignment), coreg (FreeSurfer's mri_coreg, which does not use it) |

`dof` defaults to 6 with Rigid-body Alignment on, else to the program's smallest other choice
(7 for FLIRT and ANTs, 9 for AFNI and bbregister; MATLAB's own non-rigid option is 7).

### What is checked

- Before the run: the three refusals of computeAlignment, with its texts (an alignment already
  computing; no source or destination; no xform); the program found and running; for bbregister
  a complete subject (`mri/orig.mgz`, `surf/lh.white`, `surf/rh.white`), no space in its path
  (FreeSurfer's scripts fail on one) and FreeSurfer's license file.
- bbregister's destination: the subject's `mri/orig.mgz`, resampled through the two headers,
  is correlated with the destination. A correlation under 0.5 asks before the run -- and so
  does a destination that correlates better when placed 4 mm further along one of the axes
  than where its header puts it: a header a centimetre off still correlates at 0.6 to 0.85
  with the same head, so the correlation alone would pass it, and bbregister's result, right
  for the subject, would be wrong for that destination. (A header 3 mm or more off is noticed
  this way; the same image in the subject's coordinates never is.)
- The result: finite, invertible, last row 0 0 0 1; with 6 degrees of freedom a rigid-body
  transformation to 0.05 mm at the source's corners. A result that fails these is an error (the
  alignment unchanged, the temporary folder kept). A result that moves the source's centre by
  more than 100 mm, turns it by more than 90 degrees, scales it by a factor outside 0.5 ... 2
  or mirrors it is asked about before it is kept.
- A program that ends with an error status, or without its result file: an error dialog whose
  text has, in this order (the box shows the beginning), what happened, the temporary folder,
  which is kept, the lines of the program's output that look like the cause (FLIRT says what is
  wrong first and then prints its whole usage), its last 30 lines and the command line.

### Checked against the real programs (2026-12-21: FSL 6.0.7.24, AFNI 26.3.17, FreeSurfer 8.2.0)

tests/test_align_external.py, on synthetic volumes with a known answer -- a head-like phantom,
FreeSurfer's sample head with a contrast-reversed slab cut out of it as the "EPI", FreeSurfer's
fsaverage for bbregister --, the start 13-15 mm from the truth at the source's corners, the
errors in mm at those corners. The tests skip where a program is not installed.

| program | the conversion, exactly | a run's result |
|---|---|---|
| FSL FLIRT | `flirt -applyxfm -init` with the matrix made from the true alignment reproduces the image (a linear ramp, five headers: mirrored, oblique; in a scratch check 48 more -- every handedness, ten axis orders, oblique, affine truths -- to 0.0001 mm) | 2.0-2.9 mm (0.2-1.4 s); 0.1-0.9 mm when started at the truth; a second run from the first's result 1.3 mm. That is FLIRT's optimiser, not the conversion (other costs, interpolations, bins, a search: 1-4 mm all the same); its searches from 36 and 62 mm away were erratic (2.5 to 21 mm), and with 9 degrees of freedom it ended 3-8 mm away |
| AFNI 3dAllineate | the wrong readings of the matrix (its inverse, no LPS flip) give 12-29 mm; in a scratch check AFNI itself, given the matrix of the truth, reproduced the image to 0.0002 mm for sixteen pairs (resampled or not, mirrored, turned, origins 400 mm away) | 0.03-0.08 mm on the phantom (0.5-0.9 s), 0.006-0.026 mm on the head (2-3 s): cardinal, an oblique destination (resampled), an oblique source, mirrored; 9 / 12 degrees of freedom 0.10 / 0.17 mm; two passes the same in 40-73 s. lpc and lpc+ZZ fail on two images of the same contrast (33-45 mm): they are for a reversed contrast only. Its 9 degrees of freedom scale along the *source's* axes (AFNI's base): a stretch along the destination's axes, oblique to them, is not found (3.8 mm) |
| AFNI align_epi_anat.py | the same matrix as 3dAllineate's: the wrong readings give 21-29 mm | 0.02-0.07 mm on the head with its skull, in 60-100 s (158 s when the destination is resampled for an oblique source; 16 s without skull stripping) |
| FreeSurfer bbregister | the LTA of `tkregister2_cmdl --regheader` agrees with the headers to 0.00004 mm; FreeSurfer applying an LTA made from the truth reproduces the image (both LTA types, six header pairs: 0.0002 mm) | 1.3-1.8 mm on fsaverage whatever the start (6 / 9 / 12 degrees of freedom, --t1 and --t2, 34-82 s): its optimum on that average brain. From a start 58 mm away --init-coreg reaches 1.4 mm, --init-header stays at 52 mm (it only refines) |
| ANTs | **against ITK itself, which ANTs is built on** (SimpleITK in FSL's Python; tests/test_align_external.py, where FSL is installed): ITK reads the two temporary files' frames as the conversion assumes (mirrored, turned, oblique: 0.00001 mm); a transform made from the truth and written by ITK as a `.mat` -- the format of `0GenericAffine.mat` -- is read back and converted to the truth (1e-13 mm); ITK's own resampling with it reproduces the image (0.00004 mm); FreeSurfer's `lta_convert --outitk` gives the same numbers | **antsRegistration itself has never been run** (not installed where this was written): its command line follows ANTs' documentation, and three tests run it wherever it is found. In a scratch check a real ITK registration (Mattes mutual information, three levels) of the phantom pair, read through this path: 13 mm to 0.13-0.27 mm, oblique and mirrored headers and an affine truth among them |

Stop Computing on a running bbregister ended it in 0.16 s, its process group empty within 0.5 s;
on a two-pass 3dAllineate in 0.2 s; the alignment unchanged and the temporary folder gone each
time. In the window, with stand-in programs: Stop before the program starts, while it runs
(also one that ignores the first signal, and its children), while the result is read; closing
the window and File > Quit at those moments -- no process and no temporary folder left, the
alignment as it was. A temporary folder whose path has a space works for every program.

### Not done

- Nonlinear registration; masks or weights from the crop region and Ignore Zero Voxels (FLIRT's
  `-inweight`, 3dAllineate's `-weight`, ANTs' `-x`); FSL's own boundary-based registration
  (`epi_reg`, `flirt -cost bbr`: it needs a white-matter segmentation); FreeSurfer's `mri_coreg`
  as a method of its own; a preference for a program's folder (the environment variables say it).
- The Advanced Alignment Menu has no buttons for the programs (it stays MATLAB's dialog).
- **mrAlign killed from outside while a program runs** (`kill`, a closed terminal; not Ctrl-C,
  which ends the program): the program is in a process group of its own, so it runs on to its
  end -- a minute or two -- and its temporary folder stays in the system's temporary directory.
