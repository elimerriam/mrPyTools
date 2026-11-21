# HANDOFF — status for the next working session

Read this first when resuming (on any machine, in a new Claude session). Then, as needed:
PLAN.md (scope and phases), notes/06_gui_plan.md (GUI decisions and Phase 3 milestones),
notes/05_phase1_design.md (conventions for view_get/view_set code), docs/differences.md
(deliberate deviations from MATLAB), notes/01–04 (specs extracted from the MATLAB source),
docs/gui_mockup.html (interactive replica of the MATLAB window).

Last updated: 2026-11-20 (evening), third working session (interrogators, multi-axis, Phase 4).

## Where things stand

| phase | status |
|---|---|
| 0 — MAT/NIfTI I/O, session files, transforms | **done**, validated against MATLAB (phase0_check) |
| 1 — view model, all of viewGet/viewSet, loadAnat, mrLastView restore/save, mrInit | **done**, validated against MATLAB (phase1_check: every probe matches) |
| 2 — numpy reference renderer (refreshMLRDisplay without graphics) | **done**, validated against MATLAB (phase2_check: 14 renders, 0 pixels beyond tolerance) |
| 3 — PySide6 + vispy GUI | **in progress**: 3.1 (window shell) done and checked on the Mac; 3.2: interrogators done and checked on the Mac; multi/3D layout written, not yet run |
| 4 — ROIs (create/draw/edit/combine/restrict/undo/save/load) | **written**, Qt-free parts tested; GUI + MATLAB comparison (phase4_check) still to run |
| 5 — flats/surfaces | display done earlier; interaction (flat contiguous ROIs, gyrus/sulcus boundary, surface picking/readout/interrogators, surface polygon ROIs) **written**, GUI + MATLAB comparison still to run; viewer windows not started |
| 6 corAnal compute, 7 polish | not started (PLAN.md §4) |

Test suite: ~300 tests (`python -m pytest`); on the Mac also `pytest -m gui tests/test_gui.py`
(4 GUI tests, pass). Tests needing the example session or the MATLAB reference files skip when
those are absent.

## Next step: try Phase 5 (flat/surface interaction) on the Mac, validate against MATLAB

Phase 4 (ROIs) is done and validated by the user (GUI + `phase4_check`). Phase 5 interaction was written next;
Qt-free parts are tested in the sandbox, **the GUI parts and the MATLAB comparison have not been run**:

1. `pytest -m gui tests/test_gui.py` (new `test_surface_hover_picking_and_polygon_tool`).
2. GUI checks: (a) flat map: ROI > Create/Add/Subtract > Contiguous Voxels (Alt/Cmd = all connected regions) -- uses the
   current overlay clip as the mask; "Show Gyrus/Sulcus Boundaries" checkbox (flat only) draws black boundary pixels.
   (b) surface: move the mouse over the brain -> Scan/Base/Magnet readout and overlay value; Plots > Interrogate
   Overlay and click -> corAnalPlot/timecoursePlot at that vertex; ROI > Create > Polygon: click the boundary vertices,
   finish with Alt/Cmd-click (or right-click) on a vertex *inside*; Esc cancels, Backspace removes the last vertex.
   If clicks pick the far side of the brain, flip `SURFACE_FRONT_IS_MIN` in `gui/imageview.py` (the depth direction of
   vispy's canvas transform was not verified); if nothing is picked, `ImageView.pick_surface_vertex` is where to look.
3. MATLAB: `phase5_check('~/data/s001720171026')` then `pytest tests/test_phase5_reference.py -s` (edge() on patterns and
   the flat curvature image; surface polygon ROI for recorded key vertices -- needs dijkstrap compiled, else skipped).
   `edge_sobel` is written from memory of edge.m's Sobel + thinning, so expect to adjust it if the comparison shows pixels
   differing. `phase5_check.m` has not been run.

Not done in Phase 5: Flat/Surface/3D viewer windows, surfaces with multiDisplay drawn into the 3-D panel, surface/slice
contours, surface ROI tools other than Polygon (MATLAB has none), "line" etc. on flats works as for volumes.

Remaining: optional arrow keys; 3.3 GPU renderer (only if browsing feels slow); 3.4 dialogs (ParamsDialog port; Edit
Overlay/Base/Analysis, Preferences, Info dialogs; Analysis > View/Modify Params); Phase 6 corAnal compute; Phase 7 polish.

## What was done: multi-axis display (third session, after the interrogators)

- `gui/multiaxis.py` (Qt-free, 12 tests in tests/test_multiaxis.py): 2-D panels are `rot90(img, 1)`
  (screen right = image row, up = column; same as single axis at rotate 90) with aspect from the in-plane voxel
  sizes; ROI segments mapped to the rotated pixel frame; mouse -> base voxel exactly as mlrGetMouseCoords
  (axis 1: y=row, z=col; axis 2: x=row, z=col; axis 3: x=row, y=col; third coordinate = curCoords);
  3-D planes as 4x4 matrices into the world frame X=-vox2*dim2 (XDir reverse), Y=vox1*dim1, Z=vox3*dim3;
  `view_angles` = setMLRViewAngle.
- `gui/logic.py`: `multi_axis_mode`, `multi_mouse_coords`, `on_multi_click` (sets curCoords + curSlice, only in
  mode 1 as MATLAB), `coords_from_base` (shared with the single-axis readout), `interrogate_coords`.
- `gui/multiview.py` (vispy 2x2 grid / 3-D only) embedded in `ImageView` through a stacked layout;
  `mainwindow._draw_multi`, hover readout and click handling for the panels (the interrogator also fires).
- Not done: surfaces with multiDisplay drawn into the 3-D panel (Phase 5), surface/slice contours,
  colorbar is the axial part's (as MATLAB).

## What was done in the 2026-11-20 evening session (interrogators)

- Qt-free core (all tested in tests/test_interrogators.py, synthetic session; independent review
  against the MATLAB source found only an x-tick endpoint issue, fixed):
  `analysis/signalproc.py` (removeBaseline, percentTSeries, computeCoranal), `io/tseries.py`
  (loadTSeries, loadROITSeries for one ROI + scan), `core/roi_coords.py` (getROICoordinates),
  viewGet `concatInfo` (was a "not ported" stub), `plot/interrogators.py`: `cor_anal_plot` and
  `time_course_plot` return a `FigureSpec` (panels, traces, titles, ticks) instead of drawing;
  `run_interrogator` = mrInterrogator mouseDownHandler (finds the visible ROIs under the click).
- GUI: `gui/graphwindow.py` draws a FigureSpec with pyqtgraph; `gui/mainwindow.py`: click ->
  `logic.interrogate_click` -> graph window (Shift = ignore ROIs); interrogator popup/field wired as
  in mrInterrogator (unknown names revert; `view_set 'interrogator'`; follows overlay changes through
  `mlr.update_interrogator`); Window > New Graph Window; 'graphWindow' preference Replace/Make new.
- MATLAB behaviours kept: ROI plot's error bars are the across-voxel std of the percent series;
  nFrames not divisible by ncycles -> no plot; ncycles 0 -> warning only. Deliberate differences:
  corAnalPlot with 1 cycle gives zero single-cycle error bars (MATLAB's errorbar would fail);
  ROI is found by its number in the view, not re-added to a copy of the view.
- Sandbox test recipe (no scipy/pytest there): copy `_pytest pytest pluggy iniconfig packaging pygments py.py`
  from the Mac venv's site-packages into /tmp/pp, add tiny `tomli.py` / `exceptiongroup.py` shims
  (Python 3.10), write /tmp/pytest.ini with the two markers, then
  `PYTHONPATH=/tmp/pp:src python3 -m pytest -c /tmp/pytest.ini --rootdir=. -q -p no:cacheprovider tests`.

## What was done in the 2026-11-20 session

- Phase 1 finished: `io/mlrimage.py` + `io/anat.py` (loadAnat; the 4-D mean is computed slice by
  slice to bound memory), `core/lastview.py` (mrOpenWindow restore, mlrLoadLastView, mrSaveView;
  `mr_open_window(figure=...)`), `core/mrinit.py` (mrInit function form, makeEmptyMLRDir,
  mrReadme, fixFramePeriods), `validation/phase1_check.m` + shared step/probe files.
- Phase 2: `src/mrpytools/render/` (imgproc, base, overlay, display, rois) and
  `validation/phase2_check.m`. MATLAB behaviours measured with the script's "primitives": nearest
  ties round up; linear interpolation ignores zero-weight corners.
- Phase 3 planned with the user (notes/06, docs/gui_mockup.html) and milestone 3.1 built:
  `src/mrpytools/gui/` — logic.py (no Qt: widget state = mlrGuiSet, on_* = mrLoadRetGUI/GLM_v2
  callbacks, mouse coordinates; tested in tests/test_gui_logic.py), widgets.py, imageview.py
  (vispy), colorbar.py, dialogs.py (mlr.ask/warn → Qt), mainwindow.py, app.py.
- Every new module was reviewed by an independent sub-agent against the MATLAB source (or, for
  Qt, against the user's installed PySide6/vispy sources); findings fixed or documented.

## Decisions agreed with the user (don't re-ask)

- Python + PySide6 desktop app; vispy for 2-D slices and surfaces (no PyVista).
- Read **and write** mrTools session directories so MATLAB keeps working on them.
- v1 scope: session model + mrInit, volume viewer, flats (display only) and surfaces, ROIs,
  **corAnal only** (no GLM / eventRelated / pRF / motionComp / mrAlign).
- GUI = mrLoadRet **as modified by GLM_v2**: same controls and rows, laid out with Qt layouts (not
  MATLAB's normalized positions); native macOS look; **coordinate readout always visible**
  (clicks run the interrogator only when Interrogate Overlay is on); menus P0+P1 first, plus
  Flat/Surface/3D viewers moved up to Phase 5.
- Shortcuts: mrLoadRet's Ctrl+key as Cmd+key, except Cmd-Q = Quit (Contiguous Voxels =
  Cmd-Option-Q; Cmd-Shift-Q is macOS Log Out) and Cmd-W = Close Window (Subtract Polygon =
  Cmd-Shift-W); configurable later in Preferences.
- Scripting API: `view_get(v,'curScan')` with MATLAB names and 1-based numbers, snake_case aliases.
- MATLAB bug policy: fix crashes/data errors (alpha-overlay setRangeToMax, setRangeToMaxAcross-
  Slices indexing, corAnal merge dropping trigonometricFunction, viewGet mkdir side effects,
  mrReadme's exist() on the path, ...); keep visible quirks (first overlay's alpha for all, no ROI
  highlight with several ROIs selected, current-qform transform quirk, ...). All in
  docs/differences.md.
- Import name `mrpytools`; repo github.com/elimerriam/mrPyTools (`~/proj/mrPyTools`).

## Facts about the user's setup worth knowing

- MATLAB **R2025b**; tcsh; NIH vision lab. Prefers concise answers with exact commands to run.
- `~/.mrDefaults.mat` on the work Mac sets e.g. magnet 'GE Discovery MR750', coil 'Nova Medical
  32-channel', pulseSequence 'epi', **selectedROIColor 'black'** (so the selected ROI is drawn
  black — correct). MATLAB's selectedPlugins = Default, GLM_v2, mlrAnatomy, pRF, pRFNext, gru,
  pRFv2 (mlrAnatomy adds a docked panel; consider later).
- GUI code cannot run in the Claude sandbox; the user runs it and sends screenshots. On the Mac
  the vispy canvas did not deliver hover moves — the readout uses Qt hover events (imageview.py).

## Setting up another machine (e.g. home)

1. Code: `git clone https://github.com/elimerriam/mrPyTools.git ~/proj/mrPyTools` (or `git pull`).
2. Python env (tcsh):
   ```
   cd ~/proj/mrPyTools
   python3 -m venv .venv
   source .venv/bin/activate.csh
   pip install -e '.[test,gui]'
   rehash
   python -m pytest              # session/MATLAB tests skip until step 3/4
   ```
3. Example session (3.7 GB, not in git): master copy in Box at
   `~/Library/CloudStorage/Box-Box/data/otopy/s001720171026`. Make a local copy where the tests
   look by default (or set `MRPY_TEST_SESSION`):
   ```
   mkdir -p ~/data
   rsync -a --exclude MotionComp ~/Library/CloudStorage/Box-Box/data/otopy/s001720171026/ ~/data/s001720171026/
   ```
   Open the GUI with `python -m mrpytools.gui ~/data/s001720171026 --read-only` (without
   --read-only, quitting saves mrLastView.mat, and the tests rely on the original file).
4. MATLAB reference files (git-ignored: `validation/reference_phase0/1/2.mat`,
   `validation/out/`): copy them from the work Mac's `~/proj/mrPyTools/validation/` (≈25 MB),
   or re-run `phase0_check`, `phase1_check`, `phase2_check` in MATLAB (see README.md). Without
   them only those comparison tests skip.
5. mrTools source (for porting): `~/proj/mrTools` (github.com/justingardner/mrTools); the work
   Mac's clone is at 987169c0.

## Claude sandbox notes (for the assistant)

- Only the selected folder is mounted; request `~/proj` (mrTools source) and the session copy
  (`~/data/s001720171026` resolves to `~/dataLocal/...` on the work Mac). Box folders cannot be
  mounted in the shell — use a local copy.
- No PyPI/GitHub from the sandbox (pushes are done by the user). pytest: copy the pure-Python
  packages from the user's `.venv/lib/python3.13/site-packages` (_pytest, pytest, py.py, pluggy,
  iniconfig, packaging, pygments) plus exceptiongroup and tomli (e.g. from
  `~/proj/mrtools-python/venv/lib/python3.9/site-packages`) into /tmp/pp, then
  `MRPY_TEST_SESSION=<session> PYTHONPATH=/tmp/pp python3 -m pytest -q -p no:cacheprovider`.
- Git commits from the sandbox: ask for file-delete permission on the repo folder first (else
  `.git/index.lock` sticks); commit as `merriamep <merriamep@nih.gov>`.
- ~3.9 GB RAM: never load a whole 4-D tseries as double. Bash timeout max 600 s.
- pytest's short summary shows only the first line of an assertion message; when the user pastes
  a failure, run the test in the sandbox if the reference files are in the repo folder.
