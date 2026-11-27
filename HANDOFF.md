# HANDOFF — status for the next working session

Read this first when resuming (on any machine, in a new Claude session). The rest of the project
documentation: README.md (install, and the exact MATLAB commands of every validation script),
PLAN.md (the original plan and phases; scope and architecture have moved on, see below),
notes/07_design_review.md (the architecture review and why), notes/05_phase1_design.md (code
conventions: how an analysis, interrogator, menu command, plot or 3-D view is written and
registered), notes/06_gui_plan.md (GUI decisions), docs/differences.md (every deliberate deviation
from MATLAB, and the statistics audit), notes/01–04 (specs extracted from the MATLAB source),
docs/gui_mockup.html (interactive replica of the MATLAB window).

Last updated: 2026-11-27, end of the eighth working session (2026-11-25 to 27).

## Start here (a fresh session)

1. Read this section, "Where things stand", "Open items", "How we work", "Decisions agreed with
   the user" and "Facts about the user's setup". The rest is reference. This file is the whole
   state: Claude's memory notes stay on the computer where they were written, so a session on
   another computer starts from here alone. ~/proj/CLAUDE.md, which the app may load when ~/proj
   is connected, describes a different project (mrtools-python): its conventions (scipy, nibabel,
   black/ruff, tests/unit, ...) do NOT apply here; this repository's CLAUDE.md says so too.
2. Ask the user what to work on and suggest from "Open items" (his pending checks are items 1-2
   there). On a computer other than the work Mac also ask: has he pulled the latest commit (the
   newest should be the HANDOFF commit that follows f6d1cd7); is the venv current (after a pull
   that changed pyproject.toml: `pip install -e '.[test,gui]'`); where are the example data and
   the MATLAB reference files ("Setting up another machine"); is MATLAB R2025b with mrTools there.
3. Connect the folders you need (request_cowork_directory; only ~/proj/mrPyTools is mounted at
   the start): `~/proj` (the MATLAB sources: mrTools, mgl, matlabPyrTools, jgMatlab), the example
   session, the 7T session and the FreeSurfer subjects. On the work Mac these are
   `~/dataLocal/s001720171026` (`~/data/s001720171026` is a symlink to it),
   `~/dataLocal/CB_data/CBPatient4_7T_20240228_scan3/CBPatient4_20240228_scan3` and
   `~/dataLocal/freesurfer`; on another computer ask where they are -- tests that need missing
   data skip. **Never** connect the NFS path `/System/Volumes/Data/misc/...` (listing it hung the
   sandbox's file share for good), and never `/home/...`: the user's home is `/Users/merriamep`,
   and /home can be a network automount.
4. Run the tests in the sandbox: `bash <mnt>/mrPyTools/tools/sandbox_tests.sh setup` once, then
   `... a-d`, `... e-m`, `... n-r`, `... s-z` as four separate shell commands (`<mnt>` is the
   sandbox's mount point, /sessions/<id>/mnt, where the connected folders appear under their own
   names). At the end of session 8: 1372 passed, 28 skipped, with the three data folders and
   ~/proj connected and the eight MATLAB reference files of the work Mac. A part cut off by the
   ~180 s limit (exit status 124, no summary line) has to be split into smaller letter ranges. A
   run fails if a test changed a file in the example data (tests/conftest.py). `setup` copies
   pytest from the repository's `.venv` (the Mac's venv: the sandbox has no pytest) and, for the
   sandbox's Python 3.10, tomli and exceptiongroup from the same `.venv` or from
   ~/proj/mrtools-python's venv; if it says they are missing, ask the user to run
   `pip install -e '.[test,gui]'` in the venv.
5. Git: the sandbox cannot push (no GitHub access); the user pushes from the computer he works on
   and pulls on the next one. Before any git command, ask for delete permission on the repository
   (allow_cowork_file_delete with the sandbox path `<mnt>/mrPyTools/.git/index.lock`); use `git
   --no-optional-locks` for read-only commands and `rm -f .git/index.lock` before each commit;
   commit as `-c user.name=merriamep -c user.email=merriamep@nih.gov`. `git rev-list --count
   origin/main..HEAD` = the commits not yet pushed (as of the last pull; 0 = pushed).
6. Safety rules for the main session too (sub-agents get them in their briefs): never save into
   the example data -- no analysis driver, save_analysis or makeFlat on the real sessions, also
   not from a quick script (they save by default); the GUI on a real session only with
   `--read-only`, and even then an analysis run saves its file; ask before deleting anything in
   his data folders; leave ~/dataLocal/freesurfer/s0108cm (a Box link) alone; no git in
   sub-agents.

## What session 8 did (2026-11-25)

The user chose "smaller ports + infra" plus every item of the Plots menu. Commits 1ba31ff..f6d1cd7
and this HANDOFF; 13 Fable implementation and fix agents, 8 independent Fable reviews. On
2026-11-27 the user ran everything on the work Mac: the GUI tests (72 pass), the full suite (two
failures from numpy 2.5 and the Mac's libm, fixed), and the five new MATLAB check scripts (five
test-side failures, fixed; all eight reference suites present now compare and pass).

- **Plots menu, complete**: Mean Time Series, Mean Fourier Amp, Motion Correction Matrices,
  Display EPI Images, Spike detection (computed in the background; spikeinfo saved into
  mrSession.mat as MATLAB does), Flat Viewer / Surface Viewer, 3D Viewer (GLM_v2's renderIn3D),
  Calculate Distance.
- **Smaller ports**: the searchForVoxel interrogator (with continuous mode); Edit > Select Plugins;
  Edit > Scan (Add / Copy / Paste / Delete Scan, Link / Unlink Stimfile); File > Import (Group,
  Time Series, Overlay) and Export (for Analysis, Overlay, ROI, Images); Overlays >
  Combine/Transform Overlays (the 14 functions, an evaluator for the MATLAB expressions these
  fields take, numpy special functions in specfun.py).
- **Architecture** (decided with the user): the menus that hold view-level commands are built from
  the registry (Analysis, Plots, Overlays, File > Import / Export, Edit > Scan, Edit's Select
  Plugins), so a port is one registration; interactive plot windows extend FigureSpec (image
  panels, colorbars, cursors, click / key / move handlers, `mlr.ui.show_figure`) driven by
  modeless params dialogs; 3-D windows are a Qt-free scene spec (plot/scene3d.py,
  `mlr.ui.show_scene`) drawn by one vispy window (gui/scenewindow.py). notes/05: "A menu command
  is one registration", "A plot is a FigureSpec", "A 3-D view is a scene".
- **Infrastructure**: every pytest run ends with the status of each MATLAB reference suite
  (compared / missing / differs from validation/reference_manifest.json; tools/reference_manifest.py
  updates it; the check scripts now store ref.meta: MATLAB version, mrTools commit);
  `--require-reference`. A guard against a second writer of mrSession.mat (stamp and content
  digest, Overwrite / Cancel, a quit question after a declined save, mrLastView.mat fitted to the
  session file). The data guard in tests/conftest.py. makeFlat's measureDistortion checkbox.
- **MATLAB data errors found and fixed** (each with a switch that reproduces MATLAB; all in
  docs/differences.md). The ones a scientist would care about most:
  - Delete Scan leaves auxParams(scan) in place, so every later scan takes its predecessor's
    stimfile, dicomInfo and spikeinfo -- saved, and read back the same way by MATLAB.
    `mrpytools check-session <dir>` reports affected groups.
  - coherenceToP uses the wrong distribution (28% of white-noise voxels below p = 0.05). The
    corrected p = (1-C^2)^((n-3)/2) needs corAnal's *effective* n under Highpass detrending (150.6
    for 160 frames / 10 cycles; 5.01% below 0.05 in 10 million simulated voxels); the dialog
    proposes it. Also PtoZ, rmHotellingT2, spatialSmooth, clusterComMax.
  - MATLAB's File > Import flat (importFlatOFF via mrFlatViewer) places the surfaces one voxel off
    for anatomies whose header stores pixdim(6:8) = 0 (s0017b); makeFlat's placement is the right
    one (sharpest white/grey boundary). `mrpytools check-session` lists such bases; `mrpytools
    fix-base-origin Anatomy/<flat>.img` writes a corrected copy.
  - importTSeries never saved its frame-period correction (a TR in ms stayed in mrSession.mat);
    importGroupScans linked a same-named but different stimfile and copied the current scan's
    auxParams to every imported scan; mlrExportROI on a flat wrote zeros; plotMeanFourierAmp used
    the first scan's frame count for every scan; the spike detector showed the wrong frame with
    junk frames; renderIn3D dropped ROI voxels by comparing scan coordinates with base dimensions.
- **The example corAnal**: `~/dataLocal/s001720171026/Averages/corAnal/corAnal.mat` was found
  replaced on 2026-11-25 14:38 by a corAnal mrPyTools computed -- the user had run Correlation
  Analysis in the window to try it (not a test, not an agent). He restored MATLAB's file from Box
  on 2026-11-27; the sandbox suite passes against it as it did against the recomputed one (the
  GUI tests read the analyses stored in mrLastView.mat). Kept as safety nets: the suite fails any
  run that changes the example data, and briefs forbid saving on the real session.

## Where things stand

| area | status |
|---|---|
| 0 — MAT/NIfTI I/O, session files, transforms | done, validated against MATLAB (phase0_check, in an earlier session); its reference file is not on the work Mac any more, see Open items |
| 1 — view model, all of viewGet/viewSet, loadAnat, mrLastView, mrInit | done, validated (phase1_check: every probe matches) |
| 2 — numpy reference renderer (refreshMLRDisplay without graphics) | done, validated (phase2_check: 14 renders, 0 pixels beyond tolerance) |
| 3 — PySide6 + vispy GUI | main window, interrogators, dialogs and menus, multi-axis 2x2 and 3-D, error dialogs with tracebacks and a log file: GUI-tested up to session 7. With session 8's menus, plot windows and 3-D windows, the 72 tests of tests/test_gui.py pass on the work Mac (2026-11-27); **the check by hand is pending** (Open items, 2) |
| 4 — ROIs | written and in daily GUI use; Qt-free parts tested; phase4_check **never run** |
| 5 — flats and surfaces | display, imports, makeFlat with three flattening methods; Flat / Surface Viewer and the import dialogs' 3-D previews (session 8: GUI tests pass, check by hand pending); phase5_check **never run** |
| 6 — analyses | corAnal (validated against the stored Retinotopy corAnal), event-related (r2 bit-identical), canonical-HRF GLM (<= 3e-14), timeSeriesStats, averageTSeries, concatTSeries, motion compensation (~1e-13); background with Cancel for corAnal, event-related, GLM, timeSeriesStats, spike detection |
| interrogators | timecoursePlot, makeFlat, searchForVoxel, corAnalPlot, timeSeriesStatsPlot, eventRelatedPlot, glmContrastPlot |
| Plots menu | complete (session 8) |
| File / Edit / Overlays menus | Import / Export, Edit > Scan, Select Plugins, Combine/Transform Overlays (session 8) |
| validation infrastructure | reference status at the end of every run, `--require-reference`, manifest, ref.meta; the data guard |
| 7 — polish | not started (PLAN.md §4) |
| not ported | GLM_v2's newGlmAnalysis (Analysis > GLM analysis (v2)), pRF, mrAlign; Apply MotionComp Transforms; Edit > Scan > Dicom Info / View in mlrVol / Edit Stimfile; File > Base anatomy > Use current scan / Export surface; File > ROI > Load from volume directory / Import; File > Print; Window > New Window; ROI > Transform / Convert; ROI > Show > Set Group; GLM_v2's Copy / Paste sform; Combine's baseSpace / exportToNewGroup; mrFlatViewer's start-point mode (makeFlat's 3-D preview); motion compensation's cubic/spline warps, projectOutMeanVector, crop-region picking |

## Open items

### Awaiting the user

1. The example data. Done 2026-11-27: the Averages corAnal is MATLAB's again (restored from Box),
   as the MATLAB check scripts that load it expect. Still open, on the work Mac:
   - **Do not delete** `~/dataLocal/freesurfer/CBPatient4_7T/surfRelax/
     CBPatient4_7T_left_WM_Flat_106_27_84_Rad75.off` (an earlier note here called it a stray):
     tests/test_flatmesh.py and test_makeflat.py compare mrPyTools with it as MATLAB's patch, but
     it was rewritten on 2026-11-24 23:54, after those tests were committed, and its
     `#parent_surface` line names /tmp/fx/out_cb75 -- a sandbox path: an agent's mrFlatMesh run
     wrote over MATLAB's file (before the data guard existed). Restore MATLAB's from the NFS
     master copy, on the Mac: `set FS = /System/Volumes/Data/misc/data58/merriamep/data/freesurfer`,
     `ls -l $FS/CBPatient4_7T/surfRelax/*106_27_84*`, then `rsync -a
     $FS/CBPatient4_7T/surfRelax/CBPatient4_7T_left_WM_Flat_106_27_84_Rad75.off
     ~/dataLocal/freesurfer/CBPatient4_7T/surfRelax/` and run tests/test_flatmesh.py and
     tests/test_makeflat.py. If the NFS copy does not exist, the patch was never MATLAB's: then
     "the 20 MATLAB-made patches" (docs/differences.md, the validation record) are 19, and the two
     tests need another reference.
   - A 0-byte `~/dataLocal/freesurfer/s0017b/s0017b/surfRelax/x0017b_left_WM_Flat_68_91_124_
     Rad205.off` (2026-11-22, in a doubled s0017b/s0017b folder: an agent's path mistake; no test
     uses it) can be deleted with that folder.
2. **The GUI check.** `python -m pytest -m gui tests/test_gui.py -rs` in the venv: 72 of 72
   (all of tests/test_gui.py) passed on the work Mac on 2026-11-27 (the first run, 70 of 72, failed on two stale test expectations, fixed
   in 31243c4; vispy's own QMouseEvent.pos() deprecation warnings are filtered in pyproject.toml).
   The full suite on the work Mac (numpy 2.5.5): 1393 passed, 2 failed on 2026-11-27 -- uint64 NIfTI
   writing (numpy 2.5 refuses what 2.2 silently wrapped) and a tcdf accuracy test whose bound was
   tighter than the method's documented accuracy; both fixed in 1156349 and confirmed there
   (those two files: 99 passed; 33 warnings there against 13 in the sandbox, the extra ones not
   looked at yet).
   **Still to do: the check by hand** -- open the window and try each new item yourself; the tests
   cannot judge whether a plot looks right or a dialog makes sense. Window for viewing: `python -m
   mrpytools.gui ~/data/s001720171026 --read-only` (it opens on the left flat, group Averages, ROI
   lV1); for the items that save, a copy of the real folder (on the work Mac
   `cp -Rc ~/dataLocal/s001720171026 ~/dataLocal/s0017_copy` -- not of the ~/data symlink, which
   cp would copy as a link), then `python -m mrpytools.gui ~/dataLocal/s0017_copy`. The surface
   and flat bases name the NFS surfRelax folder (their coordMap.path): at work they read the
   surfaces from there; elsewhere a viewer asks for the folder: ~/dataLocal/freesurfer/s0017b/
   surfRelax. An error opens a dialog whose
   Details hold the traceback (also in ~/Library/Logs/mrpytools/mrpytools.log).
   Viewing only:
   1. Plots > Mean Time Series > Current ROI, Current Scan: window "Mean timeseries, group
      Averages". Plots > Mean Fourier Amp > Current ROI, Current Scan: title with Signal / Noise /
      SNR, a red circle at the stimulus frequency.
   2. Plots > Calculate Distance > Calculate Distance (segments): click 2-3 points on the flat,
      double-click the last: a dialog with the distances in mm (Esc cancels).
   3. Plots > Display EPI Images: a dialog and an image window; step slice and frame, tick
      displayAllSlices (a montage), Animate over frames (press again to stop).
   4. Plots > Flat Viewer: a 3-D window (the folded surface, the patch marked) and a dialog; drag to
      rotate. Then Base popup 0017b_left_WM and Plots > Surface Viewer.
   5. Plots > 3D Viewer: lV1 and the voxels of the co overlay inside its clip, in 3-D, with a
      dialog; try Alpha 0.5, roiDisplay Opaque, then rotate (the base slices and ROI lines stay).
   6. Plots > Interrogate Overlay, interrogator searchForVoxel (the field at the bottom right), click
      the image: "Look for voxel"; OK jumps to the volume base and marks the voxel with a dot.
   7. Overlays > Combine/Transform Overlays: coherenceToP with additionalArgs empty, OK: a warning
      and the dialog back with 150.6 filled in; OK, pick co: overlay coherenceToP(co,150.6).
   8. File > Base anatomy > Import surface, 0017b_left_WM.off from the surfRelax folder: the dialog
      beside a 3-D preview that follows its choices; Cancel. Same for Import flat.
   9. Edit > Select Plugins: Default and GLM_v2 built in, his other MATLAB plugins "not ported";
      Cancel.
   In the copy (these save):
   10. Plots > Spike detection, include 1, OK: a progress bar, then a "Spike Detector" figure (four
       panels, a colour bar) and a small dialog; the arrow keys step through the spikes.
   11. Edit > Scan > Copy scan(s)..., Paste Scan (a scan is added), Delete Scan.
   12. File > Export > Overlay to /tmp/co.nii, then File > Import > Overlay of it (a new overlay);
       File > Export > Export Images (writes <session>/Images, shows the montage).
   13. Base 0017b_left_WM, interrogator makeFlat, click the cortex, flattenMethod conformal: a
       progress bar, then a new flat base. Its patch file is written into the base's surfRelax
       folder -- at work the NFS master copy, elsewhere the local copy the tests use: delete the
       new `*_conformal.off` afterwards (or skip this item).
   Optional: Motion Correction Matrices on the 7T session's MotionComp group (three panels);
   Import FreeSurfer subject... (~/dataLocal/freesurfer/CBPatient4_7T); the session guard (the copy
   open in MATLAB and in mrPyTools: New Group in MATLAB, then New Group in mrPyTools -> a question
   naming MATLAB's group; Cancel -> a status-bar warning; Cmd-Q -> the quit question).
3. **His existing data**: `mrpytools check-session <session>` on sessions with flats imported
   through MATLAB's File > Import flat (affected bases: `mrpytools fix-base-origin
   Anatomy/<flat>.img`, then load `<flat>_originFixed`) and on sessions where MATLAB's Delete Scan
   was used (auxParams shift: reported, not fixed automatically).
4. Optional, his call: tell the mrTools maintainers about the MATLAB errors in docs/differences.md
   (FreeSurfer surface offset, makeFlat's start point, the statistics audit, and now Delete Scan's
   auxParams, coherenceToP, the Import flat menu offset, importTSeries' frame periods).

### MATLAB-side validation (MATLAB R2025b, mrTools on the path, mrLoadRet not running)

README.md has each procedure and each suite's test file (tests/_reference.py lists them: phase0's
is tests/test_session_reference.py, the others tests/test_<suite>_reference.py); the end of every
pytest run lists what is missing. After each script: `python tools/reference_manifest.py --update
<suite>`, then that suite's tests with `--require-reference -rs` (per suite: on the whole suite
it fails while phase0/4/5/motion are missing), and commit the manifest. A reference file made
again on one computer must be copied to the others (or they show it as differing from the
manifest).

- First: `addpath ~/proj/mrPyTools/validation; m = referenceMeta('test', {'x'})` -- mrToolsCommit
  should be 40 hex characters (empty: git is not on MATLAB's PATH).
- Done 2026-11-27 on the work Mac (R2025b Update 7, mrTools 987169c094): plots_check, spikes_check,
  combine_check, export_check, render3d_check, recorded in the manifest. The first comparison
  failed in 5 tests, none a port error in the numbers: a multi-line title MATLAB returns as a
  cell of lines; imwrite's Orientation tag and SHORT StripByteCounts (io/tiff.py now writes
  imwrite's file byte for byte); MATLAB's montage resizing to the screen since R2018b (kept at
  full resolution here, documented); betainc refusing NaN (reproduced). All 8 present suites now
  compare and pass with --require-reference.
- Missing: phase0 and motion (made and compared in earlier sessions, on another computer; the
  files are not on the work Mac -- if a computer has them, `--update phase0 motion`); phase4 and
  phase5 (never run). phase0 first needs `mrpytools roundtrip ~/data/s001720171026
  /tmp/s0017_pycopy` in the venv; phase4 runs twice (README.md).
- Optionally re-run phase1, phase2 and glm so the manifest records the mrTools commit.
- Load files written by mrPyTools in mrLoadRet (never checked for analyses): corAnal.mat,
  erAnal.mat, glmAnal.mat, Combine/Transform overlays (they carry params.mrpytoolsStatistics), a
  saved surface base, makeFlat flats (`_conformal` / `_distance`), the exported NIfTIs.

### Development candidates (roughly in the order they'd pay off)

1. GLM_v2's newGlmAnalysis (Analysis > GLM analysis (v2)) as a plugin, with glmPlot and
   getr2timecourse; fix the audited statistics errors while porting. Its plots can now use
   FigureSpec image panels, colorbars, cursors and handlers.
2. pRF as a plugin. His MATLAB has pRF, pRFNext and pRFv2: ask which. Agree the validation rule
   for non-deterministic fits first (notes/07).
3. FreeSurfer's mris_flatten as a fourth flattening method (one registration in
   flatmesh/methods.py; FreeSurfer is installed on the work Mac).
4. The remaining placeholders ("not ported" above).
5. Clean-ups the session-8 agents suggested: one helper for the overlay colour-range rules
   (render/overlay.py and plot/render3d.py duplicate them); roi/draw.py's _flat_mask_space vs
   render/basespace.py; select_scans out of plot/plots.py; a public helper for the preference
   colour names; brighten into mlab; core/paramsinfo.py ignores 'enable=0' and gui/paramsdialog.py
   a checkbox's 'editable'; a `close_if_last` option for delete_view; `mrpytools check-session`
   could report scans whose frame period differs from their file's header (what MATLAB's
   importTSeries left behind); Export for Analysis writes MAT v7 where MATLAB writes v7.3 (an HDF5
   writer needs h5py, a compiled package: his decision); the 20 warnings the work Mac shows in
   tests/test_nifti.py + test_combine.py beyond the sandbox's 13 (numpy 2.5 / macOS libm; not
   looked at: `python -m pytest tests/test_nifti.py tests/test_combine.py -q -W
   ignore::UserWarning` lists them).
6. notes/07 open points: view_get's overhead and the clip min/max computed twice; renderer stages
   before any GPU work; an import-direction (layering) test; colormaps in the registry; an
   overlay-level Merge guard; viewGet's reads of GUI widget state (gui_state) moved onto the view.
7. Phase 7 polish (PLAN.md §4).

## How we work (validated in sessions 7 and 8)

- **Fable sub-agents implement, independent Fable reviews check, the main session integrates.**
  The user asked for Claude Fable (the Agent tool's `model: "fable"`) wherever possible; if that
  model is not offered, use the strongest available and say so. Session 8's loop: two implementation agents per wave on disjoint files (general-purpose,
  `model: "fable"`; 35-65 min, 500-800k tokens each), then a read-only review per step (`Plan`
  type, `model: "fable"`, given the MATLAB files; 15-30 min), then fixer agents per file area.
  Every review found real problems (10-23 findings each, including data-safety bugs and two
  statistics errors); reviewers sometimes misdiagnose, so fixers verify each finding first.
- **Briefs** state the goal, the files the agent owns and those it must not touch -- for shared
  files, the region ("append at the end of tests/test_gui.py", "insert before the Guard section of
  docs/differences.md") --, the MATLAB sources, what is already validated, the rules and the report
  wanted. Agents report the edits they need in files they don't own (a Suite line in
  tests/_reference.py, README rows, test expectations that change when a placeholder is enabled);
  the main session applies them, runs the whole suite and commits per wave with a sectioned
  message.
- **Rules every sub-agent brief needs**: no git at all (any git command can leave a
  `.git/index.lock` that only allow_cowork_file_delete can remove); never touch the NFS path;
  commands are cut off at ~180 s, so tests file by file; **each agent runs the test script with its
  own TMPDIR** (the script deletes every pytest temp dir under $TMPDIR before and after a run);
  **never write into the example data, also not from ad-hoc scripts** (cor_anal, save_analysis,
  the drivers and makeFlat save by default); ~3.9 GB RAM shared by all agents; Python 3.10.
- **Validate against MATLAB's own output first**: a stored analysis or file in an example session
  is a complete reference. Otherwise a check script that calls mrTools' own functions and saves
  `validation/reference_<suite>.mat` with `save(f,'ref','-v7')` and `ref.meta =
  referenceMeta(mfilename, {args})`, never one that runs an analysis driver (which would write into
  the session); register the suite in tests/_reference.py and README.md.
- **The GUI cannot run in the sandbox.** GUI work ends with the user's `python -m pytest -m gui
  tests/test_gui.py -rs` plus a click-through list. The GUI test fixture fails a test whose
  callbacks raised.
- **"Done" includes the GUI entry point**: say how a feature is reached in the window, or that it
  is API-only.
- Every deviation from MATLAB goes into docs/differences.md.
- The package uses numpy only (its own MAT-file layer, griddata, sparse solvers, Dijkstra, special
  functions): scipy is a compiled package the sandbox cannot get. Tests use scipy for a few
  cross-checks when installed. Ask the user before adding a compiled dependency.

## Decisions agreed with the user (don't re-ask)

- Python + PySide6 desktop app; vispy for 2-D slices and surfaces (no PyVista).
- Read **and write** mrTools session directories so MATLAB keeps working on them.
- Scope is set session by session; GLM_v2's newGlmAnalysis and pRF are the next big candidates.
- GUI = mrLoadRet **as modified by GLM_v2**: same controls and rows, Qt layouts, native macOS
  look; **coordinate readout always visible** (clicks run the interrogator only when Interrogate
  Overlay is on). Shortcuts: mrLoadRet's Ctrl+key as Cmd+key, except Cmd-Q = Quit (Contiguous
  Voxels = Cmd-Option-Q) and Cmd-W = Close Window (Subtract Polygon = Cmd-Shift-W).
- Scripting API: `view_get(v,'curScan')` with MATLAB names and 1-based numbers, snake_case aliases.
- **MATLAB bug policy**: keep visible quirks; fix crashes and data errors. The test is "does it
  change a number a scientist reads off a plot or an overlay?" The user reads the MATLAB source
  critically and will challenge a reproduced "quirk". For data errors with real consequences:
  **fix by default, keep a switch that reproduces MATLAB, and provide a tool for existing data**
  (`fix_freesurfer_offset` + `mrpytools fix-surface-offset`; `fix_start_point`; Delete Scan's
  auxParams + `mrpytools check-session`; `fix_menu_import` + `mrpytools fix-base-origin`).
- What the user sees should match his MATLAB as it runs (flats use matlabPyrTools' blur.m, which
  his path picks; by this rule the 3D Viewer uses MATLAB's colour scaling by default --
  `colors='main window'` gives the main window's -- a main-session call, open to his veto).
- Interactive plot windows extend FigureSpec, driven by modeless params dialogs, all logic
  Qt-free -- not bespoke Qt windows (2026-11-25); 3-D windows follow the same idea (the scene spec).
- makeFlat's distortion readout: a checkbox, off by default (2026-11-25).
- FreeSurfer binaries are not required (mri_convert is done in Python). An optional feature may
  call FreeSurfer when it is installed (the mris_flatten idea).
- The architecture (notes/07, notes/05): MATLAB-behaviour helpers in `mlab`; anything the core asks
  of the user through `mlr.ui`; an analysis, interrogator or menu command is one registration in
  `plugins/`; analyses run as prepare/compute/install with compute in the background; tests run
  with stored arrays read-only (strict mode).
- Import name `mrpytools`; repo github.com/elimerriam/mrPyTools (`~/proj/mrPyTools`).

## Facts about the user's setup

- MATLAB **R2025b**; tcsh; NIH vision lab. Prefers concise answers with exact commands to run.
  Wants design-level judgment too, not only the next port.
- Home `/Users/merriamep`. On the work Mac: FreeSurfer installed; mrPyTools' venv
  `~/proj/mrPyTools/.venv` (miniforge's Python 3.13; numpy 2.5.5, PySide6 6.12, pyqtgraph 0.14.0,
  vispy 0.17, pytest-qt 4.5). The GUI writes its log to `~/Library/Logs/mrpytools/mrpytools.log`.
- Data on the work Mac (local copies; the originals of the FreeSurfer subjects are on the NFS
  mount; the example session's master copy is in Box): `~/data/s001720171026` is a symlink to
  `~/dataLocal/s001720171026`
  (retinotopy, corAnal, two MATLAB-made flat bases; Raw and MotionComp junk 8 frames);
  `~/dataLocal/CB_data/CBPatient4_7T_20240228_scan3/CBPatient4_20240228_scan3` (7T event-related,
  carries MATLAB's erAnal, has a MotionComp group); `~/dataLocal/freesurfer/s0017b` (1 mm; its
  anatomy header stores pixdim(6:8) = 0) and `CBPatient4_7T` (0.7 mm): FreeSurfer subjects with
  MATLAB-made surfRelax folders and flat patches. `~/dataLocal/freesurfer/s0108cm/surfRelax` is a
  symlink into Box: leave it alone.
- `~/.mrDefaults.mat` is shared with MATLAB: it sets e.g. magnet 'GE Discovery MR750', coil 'Nova
  Medical 32-channel', pulseSequence 'epi', selectedROIColor 'black' (the tests use MATLAB's
  defaults instead), selectedPlugins = Default, GLM_v2, mlrAnatomy, pRF, pRFNext, gru, pRFv2.
  core/prefs.py save_prefs re-reads the file and replaces only the named preferences; Select
  Plugins never drops MATLAB plugin names.
- On the Mac the vispy canvas did not deliver hover moves; the readout uses Qt hover events.
- The MATLAB sources in ~/proj (porting and validation): mrTools (github.com/justingardner/mrTools;
  the references were made with commit 987169c094), mgl (glm_check), matlabPyrTools (its blur.m
  is first on his MATLAB path: flats) and jgMatlab (getcolor/getsymbol).

## Running the tests

On the Mac (tcsh):

```
cd ~/proj/mrPyTools
source .venv/bin/activate.csh
rehash
python -m pytest -rs                           # everything, GUI tests included
python -m pytest -m gui tests/test_gui.py -rs  # GUI tests only
python -m pytest tests/test_plots_reference.py --require-reference -rs   # one MATLAB suite, strictly
```

(`--require-reference` fails a missing or unrecorded reference: use it per suite, since phase0,
phase4, phase5 and motion are missing everywhere.) Expected on the work Mac now, derived from its
last runs: about 1449 passed, 22 skipped (the four missing suites' tests).

The tests find the data in the places above by default. Elsewhere set `MRPY_TEST_SESSION`,
`MRPY_TEST_ER_SESSION`, `MRPY_TEST_SURFRELAX` (.../s0017b/surfRelax) and `MRPY_TEST_FREESURFER`
(.../CBPatient4_7T); `MRPY_TEST_ER_FULL=1` checks every slice of the 7T event-related analysis.
tests/conftest.py sets `MRPY_STRICT_ARRAYS`, `MRPY_MRDEFAULTS` and `MRPY_LOG_FILE` itself, prints
the MATLAB reference status at the end, and fails the run if a test changed anything in the
example session, the 7T session or the two FreeSurfer subjects (s0017b, CBPatient4_7T) --
`MRPY_CHECK_DATA=0` turns that off. If test_gui.py reports only
"1 skipped", the venv is not active.

In the Claude sandbox (Ubuntu VM, Python 3.10, no pytest, no PyPI): `bash <mnt>/mrPyTools/
tools/sandbox_tests.sh setup` once per VM boot (it copies pytest from the Mac's venv, and tomli/
exceptiongroup from the same venv or ~/proj/mrtools-python's, into /tmp/pp-<uid>), then `... a-d`, `... e-m`,
`... n-r`, `... s-z` as four separate commands (80-125 s each; any letter range works), or
`... tests/test_x.py -k name -x` (the script already passes -q). Expected at the end of session
8: 161 + 626 + 247 + 338 = 1372 passed, 28 skipped (22 for the four missing MATLAB reference
suites -- phase0, phase4, phase5, motion --, 5 scipy cross-checks, the Qt tests). A part cut off
by the ~180 s limit (exit 124, no summary line): split its letter range. pytest's short summary
shows only the first line of an assertion message: re-run a failing test with `-x`.

## Setting up another machine (e.g. home)

Switching computers -- leaving one: the session commits its work and HANDOFF.md, the user pushes
(the sandbox cannot), and the git-ignored files below that this computer has but the other lacks
are copied (validation/reference_*.mat and validation/out/). Arriving: `git pull`; after a change
to pyproject.toml, `pip install -e '.[test,gui]'` in the venv; then `python
tools/reference_manifest.py` says which reference files are here and whether they are the
recorded ones.

1. Code: `git clone https://github.com/elimerriam/mrPyTools.git ~/proj/mrPyTools` (or `git pull`).
2. Python env: Python 3.10 or newer (the work Mac's venv is miniforge's 3.13; Apple's
   /usr/bin/python3 is 3.9, too old). In tcsh (in bash: `source .venv/bin/activate`, no rehash):
   ```
   cd ~/proj/mrPyTools
   python3 -m venv .venv
   source .venv/bin/activate.csh
   pip install -e '.[test,gui]'
   rehash
   python -m pytest              # data/MATLAB tests skip until steps 3-5
   ```
3. Example session (3.7 GB, not in git; master copy in Box), into ~/dataLocal with the same
   ~/data symlink as on the work Mac (the tests and the MATLAB commands use ~/data/s001720171026):
   ```
   mkdir -p ~/dataLocal ~/data
   rsync -a --exclude MotionComp ~/Library/CloudStorage/Box-Box/data/otopy/s001720171026/ ~/dataLocal/s001720171026/
   ln -s ~/dataLocal/s001720171026 ~/data/s001720171026
   ```
   Open the GUI with `python -m mrpytools.gui ~/data/s001720171026 --read-only` (without
   --read-only, quitting saves mrLastView.mat, and the tests rely on the original file). The 7T
   session (13 GB) goes to `~/dataLocal/CB_data/CBPatient4_7T_20240228_scan3/
   CBPatient4_20240228_scan3` (ask the user where its master copy is).
4. FreeSurfer subjects, local copies of what the tests and imports need (from the NFS mount, on
   the Mac, never from the sandbox -- away from work, copy the work Mac's
   ~/dataLocal/freesurfer/s0017b and CBPatient4_7T instead; s0108cm is a Box link, leave it):
   ```
   mkdir -p ~/dataLocal/freesurfer/s0017b ~/dataLocal/freesurfer/CBPatient4_7T/mri
   set FS = /System/Volumes/Data/misc/data58/merriamep/data/freesurfer
   rsync -a $FS/s0017b/surfRelax $FS/s0017b/surf $FS/s0017b/mri ~/dataLocal/freesurfer/s0017b/
   rsync -a $FS/CBPatient4_7T/surf $FS/CBPatient4_7T/surfRelax ~/dataLocal/freesurfer/CBPatient4_7T/
   rsync -a $FS/CBPatient4_7T/mri/T1.mgz ~/dataLocal/freesurfer/CBPatient4_7T/mri/
   ```
5. MATLAB reference files (git-ignored, about 125 MB): the work Mac has eight,
   `validation/reference_{phase1,phase2,glm,plots,spikes,combine,export,render3d}.mat`, and
   `validation/out/mrinit/` (48 kB, written by phase1_check, needed by test_phase1_reference's
   mrInit test). Copy them into ~/proj/mrPyTools/validation/ (validation/reference_manifest.json
   records the files' SHA-256, so `python tools/reference_manifest.py` confirms the copies), or
   make them again with the check scripts ("MATLAB-side validation", README.md), then `--update`
   and commit the manifest -- and copy them back to the work Mac. Without the files their tests
   skip, and the end of every pytest run says which.
6. MATLAB sources in ~/proj: `git clone https://github.com/justingardner/mrTools.git ~/proj/mrTools`
   (the references were made with commit 987169c094: `git -C ~/proj/mrTools checkout 987169c094`
   to reproduce them), and mgl, matlabPyrTools and jgMatlab as on the work Mac (copy them).

## Claude sandbox notes (for the assistant)

- The NFS warning in "Start here" is not theoretical: connecting
  `/System/Volumes/Data/misc/data58/merriamep/data/freesurfer` and listing it wedged the VM's
  virtiofs share ("the VM's host file share is not responding"); only a restart cleared it, and
  until then only the host-side file tools worked. Box folders cannot be mounted in the shell
  either: use local copies.
- Every shell command is cut off at ~180 s (whatever timeout_ms says); `/tmp` does not survive a
  VM restart (re-run `tools/sandbox_tests.sh setup`). pytest's tmp is `$TMPDIR` (`/sessions/<id>/
  tmp`), not /tmp; one full run leaves ~1.5 GB and the disk has ~3 GB free, and a full disk shows
  up as hundreds of OSErrors that look like code bugs (the script cleans up).
- ~3.9 GB RAM: never hold a whole 4-D time series as double. Don't use `ulimit -v` when a script
  memory-maps a large NIfTI (mmap needs the file's size in address space).
- No PyPI or GitHub from the sandbox; web_fetch is blocked for every host, web_search works.
- Tests must not assume a path stored in a session is missing (a surface's coordMap.path exists
  on the Mac but not in the sandbox) or depend on which preferences file is present.
- `copy.copy` on a MatStruct shares the field dict (it uses __slots__): use `.copy(deep=False)`.
- numpy differs: the work Mac has 2.5.5, the sandbox 2.2.6. Under 2.5, `float()`/`int()` of a
  one-element array with ndim > 0 raises TypeError (2.2 only warns: pyproject.toml and the
  sandbox's pytest.ini turn that warning into an error, so the sandbox catches it -- use
  `.item()` or index first), and `np.fix`, `np.typename` and `np.char.chararray` are deprecated
  (use `np.trunc`). `np.where(mask, <Python int>, <array>)` with an int that does not fit the
  array's type wraps silently in 2.2 and raises OverflowError in 2.5: assign into a typed array.
  Check the Mac venv's numpy source (readable under `.venv/lib/python3.13/site-packages/numpy`)
  when in doubt.
- The Mac's libm rounds differently from the sandbox's: accuracy tests need bounds that hold
  across platforms (derived from the documented error model, e.g. specfun's 2*eps times the
  prefactor's terms), not the error measured here -- tcdf at 158 degrees of freedom measured
  1.6e-14 here and moves by up to 1.3e-13 when lgamma is off by one ulp.
- To see which tests failed in the user's last Mac run without asking him: the repository's
  `.pytest_cache/v/cache/lastfailed` (pytest's cache, written by his runs; the sandbox runs with
  the cache disabled, so it stays his).
- The VM (and its /tmp) can outlive a session, and the next session runs as another user who can
  neither read nor delete the previous one's /tmp files: tools/sandbox_tests.sh uses /tmp/pp-<uid>.
- Parallel agents share the sandbox: give each its own TMPDIR for the test script, and tell them
  never to call a saving function (cor_anal, save_analysis, drivers, makeFlat) on the real session.
- ~/proj/mrtools-python is an older, separate Python reimplementation (not ours); ~/proj/CLAUDE.md
  describes that one, and its conventions do NOT apply here.
- MATLAB validation scripts: mrErrorDlg stops in the debugger (keyboard), not catchable by
  try/catch; mrLoadRet's CloseRequestFcn is mrQuit (disconnect it in scripts); MATLAB's
  exist('X','file') searches the path.

## Validation record

| what | against | agreement |
|---|---|---|
| Phase 0/1 (I/O, viewGet/viewSet, mrInit) | phase0/1_check.m | every probe equal |
| Phase 2 renderer | phase2_check.m, 14 renders | 0 pixels beyond tolerance |
| motion compensation estimators and preprocessing | motion_check.m | ~1e-13 |
| corAnal | the session's stored corAnal.mat | co 2.3e-10, amp 1.1e-13, ph 3.3e-12 |
| event-related deconvolution | the 7T session's stored erAnal.mat | r2 bit-identical; ehdr within one float32 ulp |
| GLM (canonical HRF) | glm_check.m | hrf 4.7e-16, design 9.4e-16, ehdr 2.8e-14, r2 1.7e-14 (contrast SEs differ by the documented dof fix) |
| .off surface import | the session's stored 0017b_left_WM.mat | coordMap within 1e-6 |
| FreeSurfer import | CBPatient4_7T's MATLAB-made surfRelax | .off and curvature vertex for vertex; volume data, qform, sform identical |
| importFlatOFF | the session's two stored flat bases (made by makeFlat) | files byte-identical; coordinates within 8.6e-14 voxel (MATLAB's File > Import flat menu path is one voxel off for s0017b: fixed on purpose, docs/differences.md) |
| mrFlatMesh / makeFlat | the 20 MATLAB-made patches | vertex sets and triangles identical; 19 files byte-identical (but for the parent path line) |
| Mean Time Series, Mean Fourier Amp, Motion Correction Matrices, Calculate Distance | plots_check.m (2026-11-27) | 5 tests, values within 1e-10 relative; titles identical |
| spike detection, Display EPI Images | spikes_check.m | the same spikes (773, 524, 75, 40 in four cases); z within 1.7e-13; the figure and the composed EPI images |
| Combine/Transform Overlays | combine_check.m | 13 tests: the 14 functions, 107 MATLAB expressions (and 4 with two outputs), the distributions, combineTransformOverlays itself |
| File > Import / Export | export_check.m | 11 tests: exported overlay, ROI and per-slice images identical (0 values differ); imwrite's TIFF byte for byte; Export for Analysis; importOverlay |
| 3D Viewer (renderIn3D) | render3d_check.m | 9 tests: the cubes, edges and faces, colours and alphas, base slices and surfaces |
| Flat / Surface Viewer | the stored bases | coordinates equal the bases' coordMaps |

## Archive: notes from sessions 1–7

Kept for reference. Their open items have been merged into "Open items" above; where these notes
say something is "not done" or "to run", check that list first. Two things here are no longer how
the code works: the analysis drivers described below (cor_anal, event_related,
event_related_glm) are now thin wrappers over prepare/compute/install stages registered in
plugins/builtin.py (d9467a1): model a new analysis on those and on notes/05, not on these notes.
And not every interrogator returns a FigureSpec any more: makeFlat and searchForVoxel act. Since
session 8, FigureSpec lives in plot/figure.py (re-exported by plot/interrogators.py).

### Session 7 (2026-11-23 to 25)

- **Statistics**: glmContrastPlot's ROI standard error (81e589f); an audit of mrTools for
  statistics whose n doesn't match the data (f58b4ea): five MATLAB data errors fixed on purpose
  (corAnalPlot's ROI error bars ~4x too large on real data, averageTSeries counting NaN scans,
  timeSeriesStatsPlot including junk frames, getGlmContrast's degrees of freedom,
  setRangeToMaxAroundZero), plus mrInit's microsecond divisor and a port bug (gethdr ignored
  d.hrf). MATLAB's round where the port used Python's (4afd0ab: a 2.5-TR stimulus duration).
  Errors in code not yet ported (GLM_v2's glmPlot, coherenceToP, ...) are listed in
  docs/differences.md, section "Statistics audit of mrTools", for whoever ports it.
- **Design review and restructuring**: two independent reviews (Fable and Opus, same brief) in
  notes/07, then its five steps: b04babf (mlab), 3e3c074 (memo registry, strict arrays, shallow
  validators: installing the 7T erAnal went from 833 ms / 414 MB to 1 ms), fc095a2 (mlr.ui,
  logging, error dialogs with tracebacks), 7bf60e1 (plugins registry), d9467a1 (prepare/compute/
  install, background compute with Cancel; bit-identical, proven against the old drivers kept in
  tests/_legacy_drivers.py). The error dialogs exposed a bug the status bar had hidden: the
  multi-axis 3-D panel had never drawn (c5e51f3).
- **Surfaces**: the .off import and the direct FreeSurfer import, validated on real data
  (f342677). Found and fixed (b3f30b3): MATLAB's FreeSurfer chain puts surfaces (1/d - 1) voxels
  off the anatomy on each axis for voxel size d, 0.3 mm per axis at 0.7 mm (shown in the source,
  in MATLAB's own files, and in the image: validation/surface_offset_check.py). Menu items for the
  imports (ee0cb38).
- **Flats**: importFlatOFF (MATLAB's griddata and blur without scipy), mrFlatMesh and the makeFlat
  interrogator, run in the background (d011ff1); flats as dark as the user's MATLAB makes them
  (1514ed8); conformal and distance-preserving flattening and a distortion readout (953166b).
  Fixed on purpose: makeFlat centred patches one voxel per axis off the click for s0017b (the
  anatomy header's stored origin; `fix_start_point=False` reproduces MATLAB).
- **Handoff**: tools/sandbox_tests.sh; the corAnal acceptance test turned out to run and pass in
  the sandbox (Phase 6 validated).

### eventRelatedPlot and the GLM (sixth session, later)

- `plot/interrogators.py`: `event_related_plot` (eventRelatedPlot.m) returning a FigureSpec with
  MATLAB's three subplots — the voxel time series with a coloured line per stimulus onset, the
  estimated responses with standard errors, and the ROI mean over voxels passing the r2 cutoff.
  `Trace` gained `symbol` and `label`, `Panel` gained `legend`, and `gui/graphwindow.py` draws
  both (MATLAB marker characters map to pyqtgraph symbols). `getcolor`/`getsymbol` ported from
  jgMatlab so condition 1 is black with a circle, as in MATLAB.
- `analysis/glm.py`: `gampdf` (so no scipy is needed), `hrf_diff_gamma`, `make_glm`,
  `get_glm_contrast`, `null_space`, the `event_related_glm` driver and `event_related_glm_gui`.
  Contrasts produce a `glmcAnal` with one beta-weight overlay each; `'All'` gives the identity,
  a useful self-check since it makes getGlmContrast reduce to getr2 exactly.
- Checked on the 7T session: 56 s for the whole volume, sensible r2 (max 0.36 against the
  deconvolution's 0.45 — expected with 4 parameters instead of 68), and the segment-range design
  path exercised on real data. For the GUI: the GLM's scan dialog asks for a segment *range*
  (segmentBegin/segmentEnd, 1 and 13 for this task); set segmentEnd to 1 for an impulse design.
  The event-related variable for this session is `location_x_orientation` (hdrlen 25,
  applyFiltering on reproduces the stored analysis).
- Reviewed against the MATLAB source by an independent sub-agent; the real findings are fixed
  (the beta overlays were inheriting r2's `colormapType`; the GLM's scan dialog asked for
  `segmentNum` where MATLAB asks for `segmentBegin`/`segmentEnd`; the returned `d` was mutating
  the already-saved analysis; `downsample(s,1)` shortcut MATLAB's cumsum/diff round trip, which
  costs bit-exactness; `num2str` of a contrast row needs MATLAB's fixed-width padding because the
  result becomes an overlay name).

### Event related analysis (sixth session)

Validated end to end against the 7T orientation experiment (10 runs of 168 frames concatenated to
1680, 120x120x52, TR 1.5). Its `Concatenation/erAnal/erAnal.mat` is a complete reference
(stimvols, design matrix *and* per-voxel estimates), so no new MATLAB script was needed.

- `analysis/eventrelated.py`: `stimconv`, `make_scm`, `get_r2`, `load_scan`,
  `get_num_slices_at_a_time`, `gethdr`, the `event_related` driver and the dialogs
  `event_related_gui` / `event_related_scan_params` (eventRelatedGUI + getEventRelatedVarname).
- `analysis/stimvol.py`: `get_stimvol` plus the mgl functions it needs (`get_task_parameters`,
  `get_stimvol_from_varname`, `get_var_from_parameters`, `get_task_varnames`); handles `_x_`
  crosses, comma lists, `_all_`, `var=[...]` conditions, junk frames and run offsets.
- Agreement with MATLAB: stim volumes and condition names identical; design matrix (with the
  concatenation hipass filter) to 7e-16; r2 bit-identical over all 686,974 non-NaN voxels;
  ehdr/ehdrste within one ulp of float32 (3e-8). 80 s and 2 GB for the whole volume.
- Review fixes: checkEventRelatedParams was missing (recomputing from a saved analysis' params
  would have crashed); num2str precision for non-integers >= 100 (conditions are matched across
  runs by name); several IndexErrors where MATLAB limps on.

### Display performance (fifth session)

`validation/perf_check.py <session> --gui` times refreshMLRDisplay per stage (run it before and
after any change here). Measuring first was essential: the first two things assumed slow (overlay
resampling, GPU upload) were 2% and ~0% of the time. Fixed by removing repeated work, with the
render pipeline left bit-exact: vectorised `_ismember_loc`; memoised cortical-depth coords,
surface vertices, corAnalInterp's amp*exp(i*phase) field, mrImRotate's sample grid,
`get_roi_base_coords` and `compute_base`; surface rotate/tilt are camera-only; surface repaints
no longer re-upload the mesh. refreshMLRDisplay with warm caches: flat 845->94 ms, surface
542->96 ms, volume 361->15 ms; win.refresh() of a surface ~656->168 ms; rotate 37 ms.

### Average / Concatenate / Time Series Statistics / Motion Compensation (fourth session)

Qt-free cores with tests (synthetic multi-scan sessions via tests/_session_factory.py):
`analysis/average.py`, `concat.py`, `tsstats.py` (+ interrogator `timeSeriesStatsPlot`),
`analysis/registration.py` (warpAffine3, estMotion3/Iter3/Interp3, warpAffineInterp3,
estFilIntGrad, robustMest, sqrtm), `analysis/motioncomp.py` (motionComp, within scan, between
scans, sliceTimeCorrect, params + dialog), `io/tseries.py` (`save_new_tseries`, `append_tseries`).
Validated 2026-11-21 (estimators and preprocessing match MATLAB to ~1e-13): run `motion_check` in
MATLAB, then `pytest tests/test_motion_reference.py -s`. Not ported: cubic/spline warps,
projectOutMeanVector, crop-region picking with the mouse.

### corAnal, dialogs and menus (third session)

- `analysis/coranal.py`: `cor_anal` (dialog -> reconcile -> compute slice by slice -> merge with
  the old analysis -> install analysis + co/amp/ph overlays -> save `<group>/corAnal/corAnal.mat`),
  `gui/coranaldialog.py` (per-scan table). `test_recompute_reproduces_the_stored_coranal`
  recomputes each Retinotopy scan with the stored parameters (needs `Retinotopy/TSeries`).
- `core/paramsinfo.py` (parser for mrTools paramsInfo lists) + `gui/paramsdialog.py`;
  `edit/`: `overlay.py` (Edit Overlay), `objects.py` (Edit Base/Analysis/Group/Session, New
  Analysis/Group, copy/paste, remove many/all), `info.py`, `prefs.py` (mrEditPrefs),
  `filesave.py` (save analysis incl. Merge/Rename/Overwrite, overlay, base; load overlays).

### Multi-axis display (third session)

- `gui/multiaxis.py` (Qt-free, tests/test_multiaxis.py): 2-D panels are `rot90(img, 1)` (screen
  right = image row, up = column) with aspect from the in-plane voxel sizes; mouse -> base voxel
  exactly as mlrGetMouseCoords (axis 1: y=row, z=col; axis 2: x=row, z=col; axis 3: x=row,
  y=col); 3-D planes as 4x4 matrices into the world frame X=-vox2*dim2 (XDir reverse),
  Y=vox1*dim1, Z=vox3*dim3 (made invertible in c5e51f3); `view_angles` = setMLRViewAngle.
- `gui/multiview.py` (vispy 2x2 grid / 3-D only) embedded in `ImageView` through a stacked
  layout. Not done: surfaces with multiDisplay in the 3-D panel, surface/slice contours.

### Interrogators (2026-11-20 evening)

- `analysis/signalproc.py` (removeBaseline, percentTSeries, computeCoranal), `io/tseries.py`
  (loadTSeries, loadROITSeries), `core/roi_coords.py` (getROICoordinates), viewGet `concatInfo`,
  `plot/interrogators.py`: interrogators return a `FigureSpec` (panels, traces, titles, ticks)
  instead of drawing; `run_interrogator` = mrInterrogator's mouseDownHandler (finds the visible
  ROIs under the click). `gui/graphwindow.py` draws a FigureSpec with pyqtgraph.
- Note: corAnalPlot's MATLAB error bars were first described here as "the across-voxel std of the
  percent series"; they are the std of the raw intensities over the ROI's grand mean, which made
  them ~4x too large on real data (fixed on purpose in f58b4ea).

### The 2026-11-20 session

- Phase 1 finished: `io/mlrimage.py` + `io/anat.py` (loadAnat; the 4-D mean is computed slice by
  slice to bound memory), `core/lastview.py` (mrOpenWindow restore, mlrLoadLastView, mrSaveView),
  `core/mrinit.py` (mrInit function form, makeEmptyMLRDir, mrReadme, fixFramePeriods),
  `validation/phase1_check.m` + shared step/probe files.
- Phase 2: `src/mrpytools/render/` (imgproc, base, overlay, display, rois) and
  `validation/phase2_check.m`. MATLAB behaviours measured with the script's "primitives": nearest
  ties round up; linear interpolation ignores zero-weight corners.
- Phase 3 planned with the user (notes/06, docs/gui_mockup.html) and milestone 3.1 built
  (`src/mrpytools/gui/`: logic.py without Qt, widgets.py, imageview.py, colorbar.py, dialogs.py,
  mainwindow.py, app.py).
