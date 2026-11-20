# HANDOFF — status for the next working session

Read this first when resuming (e.g. in a new Claude session on another machine). Then read
PLAN.md (scope/phases), notes/05_phase1_design.md (coding conventions for view_get/view_set),
docs/differences.md (deliberate MATLAB deviations), and notes/01–04 (specs from MATLAB source).

Last updated: 2026-11-20 (second session: Phase 1 complete and validated against MATLAB).

## Decisions already agreed with the user (don't re-ask)

- Python + PySide6 desktop app; **vispy** for both 2D slices and surfaces (no PyVista).
- Must **read and write** existing mrTools session directories so MATLAB keeps working.
- v1 scope: session model + mrInit, volume viewer, flats (display only; flats made in MATLAB)
  and surfaces, ROIs, **corAnal only** (no GLM / eventRelated / pRF / motionComp / mrAlign).
- GUI mirrors mrLoadRet **as modified by the GLM_v2 plugin** (full inventory: notes/03).
- Scripting API: `view_get(v,'curScan')` with MATLAB parameter names (1-based numbers) plus
  snake_case aliases (`v.cur_scan`).
- MATLAB bug policy: FIX alpha-overlay setRangeToMax crash, setRangeToMaxAcrossSlices
  indexing, corAnal merge dropping trigonometricFunction, viewGet mkdir side effects; KEEP
  first-overlay-alpha, no ROI highlight with multi-selection, current-qform transform quirk.
- Preferences come from `~/.mrDefaults.mat`. The user's Mac has one (magnet 'GE Discovery
  MR750', coil 'Nova Medical 32-channel', pulseSequence 'epi'); the Claude sandbox cannot see
  it and falls back to mrGetPref defaults.
- Import name `mrpytools`; repo `~/proj/mrPyTools`.

## Status

**Phase 0 — DONE and validated against MATLAB** (user ran validation/phase0_check.m; all
MATLAB-comparison tests pass). Own MAT v5 reader/writer (`io/matfile.py`; scipy's
`loadmat(mat_dtype=True)` drops imaginary parts), cbiReadNifti/cbiWriteNifti port
(`io/nifti.py`, byte-identical rewrites), session/analysis/ROI/anatomy/mrLastView files
(`io/session.py`), validators (`core/validate.py`), transforms (`core/xforms.py`), prefs.

**Phase 1 — IN PROGRESS.** Done:
- framework: `core/mlr.py` (global `mlr` = MATLAB's MLR), `core/registry.py`
  (`@getter/@setter`, varargin helpers), `core/view.py` (View, new_view, view_get/view_set).
- all of viewGet ported (291 names: `viewget_core/_session/_base_roi/_analysis.py`) and viewSet
  (149 names: `viewset_session/_analysis.py`), reconcile/merge functions
  (`analysis/reconcile.py`). 206 tests pass. Ports were written by sub-agents from the MATLAB
  source and have only been tested in Python — NOT yet compared with MATLAB.
- `io/mlrimage.py` (mlrImageHeaderLoad/Load/IsHeader/GetAxisLabels/Orient/GetNiftiHeader/
  ReadNiftiHeader; `viewset_session.mlr_image_read_nifti_header` is now an alias of
  `mlrimage.read_nifti_header`) and `io/anat.py` (`load_anat` = File/loadAnat.m). Validated on
  the example session: loading `Averages/TSeries/tseries-180216-092303.hdr` (4-D, mean) gives
  exactly the base MATLAB stored in mrLastView.mat (data identical, originalOrient RIA,
  xformFromOriginal, curCoords, full hdr to 1e-10); flat data identical; surface data equal to
  float32 precision. Reviewed by an independent sub-agent; its findings were fixed or listed in
  docs/differences.md. 240 tests pass.
- Note: `tseries-180216-092303.mat` in Averages/TSeries holds a `base` sidecar (rotate 0, clip),
  not averaging params; loadAnat uses it.

- `core/lastview.py`: `mr_open_window` (non-GUI mrOpenWindow incl. the loadAnatomy fallback),
  `restore_last_view`, `mlr_load_last_view`, `mr_save_view`; new hook
  `mlr.refresh_display(view_num)`. On the example session, restore + save reproduces
  MATLAB's mrLastView.mat exactly (all bases/analyses/overlays/ROIs/loadedAnalyses/
  groupScanNum, same field order) except base.h handles, view.figure and view.curslice
  (GUI/refreshMLRDisplay products). Reviewed by a sub-agent; fixes applied. 249 tests pass.

- `core/mrinit.py`: `mr_init` (function form incl. justGetParams/defaultParams, stimfile
  matching, fixFramePeriods, mrReadme, existing-mrSession handling), `make_empty_mlr_dir`;
  `mlrimage.get_all_filenames`/`is_image`. Tested on synthetic Raw/TSeries sessions only
  (the example session's Raw files are not on disk and its Raw group came from another
  importer) -- phase1_check.m must run mrInit in MATLAB on a synthetic directory (Python test
  writes the NIfTIs; see tests/test_mrinit.py `_raw_session`) and compare mrSession.mat and
  Readme.txt. Reviewed by a sub-agent; fixes applied. 263 tests pass.

Remaining Phase 1 work, in order:
1. ~~io/mlrimage.py + loadAnat~~ (done, see above).
2. ~~Restore a view from mrLastView and save it~~ (done, see above).
3. ~~mrInit + makeEmptyMLRDir~~ (done, see above).
4. ~~validation/phase1_check.m~~ -- RUN by the user in MATLAB (2026-11-20), and
   tests/test_phase1_reference.py PASSES: the whole view sequence (13 dumps x ~100 viewGets
   after mrOpenWindow restore, group/scan/overlay/base switches, slice/orientation/rotate/
   clip/gamma/cortical depth, loadAnat, deleteBase, ROI display) matches MATLAB exactly, and
   mrInit's mrSession.mat (all fields, field order, niftiHdr, stimfile auxParams) is
   identical. Fixed on the way: mrInit numeric group-param defaults are 1xN rows. Found a
   MATLAB bug: mrReadme's exist('Readme.txt','file') also finds mrTools/readme.txt on the
   path, so MATLAB always asks to replace a Readme (the user's run answered n, so MATLAB's
   Readme is only the NB note and the Readme comparison is skipped with a warning; a re-run of
   phase1_check answering y would compare it). validation/reference_phase1.mat and
   validation/out/mrinit live in the repo folder (git-ignored), so the sandbox runs these tests
   too. A re-run of phase1_check also records ref.prefs (magnet/coil/pulseSequence).

**Phase 1 is DONE.**

**Phase 2 -- DONE and validated against MATLAB (2026-11-20).** The user ran phase2_check (R2025b):
all 14 renders match MATLAB's refreshMLRDisplay with 0 pixels beyond tolerance (max diff ~3e-8 =
single-precision storage), base/overlay/alpha/coords/colour ranges and ROI outline segments
match; flat linear masks identical; vol_linear differs on one border row (0.6%, last bit of
base2scan, documented). MATLAB primitives measured: nearest ties round up; linear ignores
zero-weight corners (a query on a grid node returns the node value) -- imgproc follows both.
Not done (needed later by the GUI, not by the reference images): colorbar rendering, Contours
line drawing, multi-axis/3D composition, surface camera, gyrus/sulcus boundary (edge()).

Original notes:
`src/mrpytools/render/`: imgproc (mround, interp2/3, mrImRotate, conv2 'same', rescale2rgb,
gray), base (getBaseSlice, base RGB, flat soft edge), overlay (computeOverlay, maskOverlay /
getOverlayBox / corAnalInterp, addBaseOverlays; agreed fixes for the alpha-overlay
setRangeToMax and setRangeToMaxAcrossSlices bugs), display (dispBase without drawing, blending,
`refresh_display(v)` = refreshMLRDisplay's [img base roi overlays]), rois (xformROIcoords,
getROIBaseCoords/ImageCoords, displayROIs outline segments, surface ROI vertex colours). No
caches. Gyrus/sulcus boundary (edge()) not ported. Reviewed by two sub-agents; fixes applied.
`validation/phase2_check.m` + `phase2_steps.txt` (16 renders/masks of the example session:
flat with depth averaging, co/amp/ph, multi-overlay Additive, clip-across, alpha overlay,
setRangeToMax, surface, volume orientations/rot90/rot45/clip/gamma, 0.7 mm anatomy, Retinotopy;
linear-interpolation masks) and a "primitives" section recording MATLAB's nearest tie rule and
linear NaN propagation at grid nodes (both currently ASSUMED in imgproc: ties up via
floor(q+0.5); a NaN neighbour with zero weight propagates). tests/test_phase2_reference.py
compares (tolerances: single precision; <=0.1% image pixels for rounding ties; 2% NaN-border
pixels for linear masks) and prints a summary with -s.

**Next: Phase 3** (PySide6 + vispy main window and GPU 2D viewer, tested pixel-by-pixel against
render/). GUI layout PLANNED with the user (2026-11-20): read `notes/06_gui_plan.md` (decisions:
same rows as mrLoadRet+GLM_v2 but Qt layouts; native macOS look; coordinate readout always
visible; Flat/Surface/3D viewers moved up to Phase 5; milestones 3.1-3.4) and look at
`docs/gui_mockup.html` (interactive replica of the MATLAB window with real renders). Shortcut proposal
(notes/06 section 5) agreed (Contiguous Voxels = Cmd-Option-Q: Cmd-Shift-Q is macOS Log Out).

**Milestone 3.1 (window shell) -- DONE (2026-11-20).** Checked by the user on the Mac with
screenshots: flat, surface and volume bases display; left column fits; selection visible;
coordinate readout works (Qt hover events; vispy alone did not deliver hover moves); clipping
list shows all entries. Next: milestone 3.2 (interrogators corAnalPlot/timecoursePlot with
pyqtgraph, Multi/3D layout, interaction polish). Original notes: (PySide6 6.12,
vispy 0.17, pyqtgraph 0.14 installed in the user's .venv). `src/mrpytools/gui/`: logic.py (no
Qt: widget_state = mlrGuiSet, on_* = mrLoadRetGUI/GLM_v2 callbacks, mouse_coords; tested in
tests/test_gui_logic.py), widgets.py (SliderEdit, MultiSelectList), imageview.py (vispy: image
+ ROI segments, basic surface mesh, mouse mapping), colorbar.py, dialogs.py (mlr.ask/warn ->
Qt), mainwindow.py (left column, menus with unported items disabled, status line, sync/refresh
via mlr.gui_set/refresh_display hooks, mrQuit saves mrLastView unless --read-only), app.py
(`python -m mrpytools.gui <session> [--read-only]`, also `mrpytools gui`). tests/test_gui.py
(pytest-qt, -m gui) for the Mac. Qt code statically reviewed against the user's installed
PySide6/vispy sources (sub-agent found them in .venv/lib/python3.13/site-packages); fixes applied.
Interrogators, multi-axis/3D, dialogs are 3.2-3.4. First run on the Mac (2026-11-20): pytest -m gui 4/4
pass; window opens with the restored state. Fixed after the screenshot: left column didn't fit
(lists too tall), selection invisible in unfocused lists (Dark Mode). The black ROI outline is
correct: the user's pref selectedROIColor = 'black'. The user's MATLAB selectedPlugins =
Default, GLM_v2, mlrAnatomy, pRF, pRFNext, gru, pRFv2 (notes/03 assumed Default+GLM_v2 only;
mlrAnatomy adds a docked panel -- consider later). Tell the user to use --read-only on the test
session (tests rely on its mrLastView.mat). GUI code cannot run in the Claude sandbox: the user runs it.

Then Phase 2 (numpy reference renderer; spec notes/02) — see PLAN.md §4.

## Environment notes

- Second machine (2026-11-20 session): test session master copy is in Box at
  `~/Library/CloudStorage/Box-Box/data/otopy/s001720171026` (it *does* contain MotionComp/
  TSeries). Box folders cannot be mounted in the Claude sandbox, so a local copy (without
  MotionComp) was made with
  `rsync -a --exclude MotionComp ~/Library/CloudStorage/Box-Box/data/otopy/s001720171026/ ~/data/s001720171026/`
  (`~/data` points to `~/dataLocal` there). mrTools there is at commit 987169c0 (5d61372d is not
  in that clone's history; the ported files read identically for loadAnat/mlrImage).
  `~/proj/claudio/wheels` does not exist there: pytest was run in the sandbox by copying the
  pure-Python packages from `.venv/lib/python3.13/site-packages` (+ exceptiongroup, tomli from
  `~/proj/mrtools-python/venv`) into /tmp/pp and `PYTHONPATH=/tmp/pp python3 -m pytest`.
  The sandbox has ~3.9 GB RAM: avoid loading whole 4-D tseries as double.

- Test session: `~/data/s001720171026` (3.7 GB, not in git; set `MRPY_TEST_SESSION` if
  elsewhere). Raw/ and MotionComp/ groups are listed but their files are missing on disk;
  the only ROI (lV1) lives in mrLastView.mat; surface/flat geometry is embedded in
  Anatomy/*.mat.
- mrTools source used: `~/proj/mrTools` at commit 5d61372d (mrLoadRet 4.7).
- `validation/reference_phase0.mat` is generated by MATLAB and git-ignored; re-run
  `phase0_check` on a new machine if you want the 5 MATLAB-comparison tests to run there.
- Install: `python3 -m venv .venv; source .venv/bin/activate.csh` (tcsh; `rehash` after),
  `pip install -e '.[test]'`, `python -m pytest`.
- Claude sandbox notes: the Linux sandbox has no PyPI/GitHub access; scipy/pytest wheels were
  provided in `~/proj/claudio/wheels` (`pip install --no-index --find-links <that dir> scipy
  pytest --break-system-packages`). Git inside a connected folder needs file-delete permission
  or `.git/index.lock` gets stuck. GUI code cannot run in the sandbox — the user runs it.
- User preferences: concise answers, give exact commands to run; user works in tcsh, MATLAB
  R2025b (the phase 2 reference says 25.2.0, R2025b Update 7), NIH vision lab (MGL/EyeLink toolchain).
