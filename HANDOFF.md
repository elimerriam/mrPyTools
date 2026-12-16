# HANDOFF — status for the next working session

Read this first when resuming (on any machine, in a new Claude session). The rest of the project
documentation: README.md (install, and the exact MATLAB commands of every validation script),
PLAN.md (the original plan and phases; scope and architecture have moved on, see below),
notes/07_design_review.md and notes/09_design_review_2.md (the two architecture reviews and what
came of them), notes/05_phase1_design.md (code conventions: how an analysis, interrogator, menu
command, plot or 3-D view is written and registered; the layer order and the two ratchet tests),
notes/06_gui_plan.md (GUI decisions), docs/differences.md (the index of every deliberate deviation
from MATLAB, kept by subsystem in docs/differences/, the statistics audit among them),
notes/08_prf_model_comparison.md (pRF model comparison), notes/01–04 (specs extracted from the
MATLAB source), docs/gui_mockup.html (interactive replica of the MATLAB window), and
notes/handoff_history.md (what each session did: this file's history).

Last updated: 2026-12-15/16, session 21 (in progress): **a second design review and its
restructurings** (his choice: review first, then the cross-validated pRF mode). Two independent
reviews (notes/09_design_review_2.md); his picks: pRF's fitting engine extracted
(analysis/prf/pool.py), the record design for cross-validation (analysis/prf/signature.py,
fields.py, core/provenance.py), guard-rail tests (tests/test_layering.py, tests/test_mlab_rule.py)
with the drifted MATLAB-helper copies replaced; docs/differences.md split by subsystem into
docs/differences/ (his yes); this file's history moved to notes/handoff_history.md (his yes). His
session-20b re-run (2026-12-15 15:58): 102 of 102. His answer: a constant scaled model's r2 = 0
stays (Decisions). The status paragraphs of earlier sessions, every "What session N did" and the
notes of sessions 1-10: **notes/handoff_history.md**.

## Start here (a fresh session)

1. Read this section, "Where things stand", "Open items", "How we work", "Decisions agreed with
   the user" and "Facts about the user's setup" -- and **HANDOFF.local.md** in the repository's
   root (not in git: this computer's private notes -- where the data are, the sandbox's folders,
   the backups, the git identity): read it too. The rest is reference. **The repository is
   public since 2026-12-10: never write subject codes, scan dates, data paths or personal
   details into tracked files (code, tests, docs, HANDOFF.md, commit messages)** -- they go into
   HANDOFF.local.md; this file names the data by their roles (step 3), and **the tests find the
   data through environment variables or tests/local_data_paths.json (not in git):
   tests/_example_data.py**. Apart from those private notes this file is the whole state:
   Claude's memory notes stay on the computer where they were written, so a session on another
   computer starts from here alone (and asks the user where the data are). ~/proj/CLAUDE.md,
   which the app may load when ~/proj is connected, describes a different project
   (mrtools-python): its conventions (scipy, nibabel, black/ruff, tests/unit, ...) do NOT apply
   here; this repository's CLAUDE.md says so too.
2. Ask the user what to work on and suggest from "Open items" (his pending checks are items 1-5
   there; **first the Mac/MATLAB runs of session 12** -- mrAlign's three MATLAB scripts, its GUI
   tests and click-through (Open items 0), and session 12 part 1's two scripts, GUI tests and
   click-through ("What session 12 did", its last bullet) --, then the menu round's and the dialog
   gaps' click-through (his questions (a)-(j) are
   answered; every MATLAB script of session 11 is made and passes) --; the rest of the
   dialog gaps is Development candidates item 1). On a computer
   other than the work Mac also ask: has he pulled the latest commit (the newest should be
   "mrAlign: full port ..." / "HANDOFF: ...", or a later one that updated this file); is the venv
   current (after a pull that changed pyproject.toml: `pip install -e '.[test,gui]'`); where are
   the example data and the MATLAB reference files ("Setting up another machine"); is MATLAB
   R2025b with mrTools there.
3. Connect the folders you need (request_cowork_directory; only ~/proj/mrPyTools is mounted at
   the start): `~/proj` (the MATLAB sources: mrTools, mgl, matlabPyrTools, jgMatlab) and the
   data, which this file names by their roles (each with the environment variable the tests read):
   - **the example session**: a retinotopy session -- groups Raw, MotionComp, Averages,
     Retinotopy; MATLAB-made corAnal, flat bases and ROIs (`MRPY_TEST_SESSION`);
   - **the example subject**: its SurfRelax / FreeSurfer subject (`MRPY_TEST_SURFRELAX` = its
     surfRelax folder);
   - **the 7T event-related session** (`MRPY_TEST_ER_SESSION`; MATLAB's erAnal);
   - **the 7T retinotopy session** (`MRPY_TEST_PRF_SESSION`; the pRF tests' data: part prf1
     skips without it);
   - **the 7T subject** (`MRPY_TEST_FREESURFER` = its FreeSurfer folder);
   - **the cloud-linked subject**: a third FreeSurfer subject beside the other two -- leave it
     alone.

   Where they are on the work Mac, which folders to connect and their names in the sandbox:
   HANDOFF.local.md ("Where the data are", "Connecting folders in the sandbox"); on another
   computer ask where they are -- tests that need missing data skip. Commands in this file write
   the data's folders as placeholders -- `<example session>`, `<example subject>` (its FreeSurfer
   folder), `<7T event-related session>`, `<7T retinotopy session>`, `<7T subject>`, and
   `<session copy>` / `<7T copy>` for the click-throughs' copies -- and files inside the data by
   the part of their names that carries no subject code or date (`*_left_WM`,
   `*_mprage_pp.img`, `tseries-<date>-<time>`, `<date>_stim04.mat`): put the real paths in
   (HANDOFF.local.md) before giving such a command to the user. **Never** connect the NFS master
   copy of the FreeSurfer subjects (HANDOFF.local.md, "Never connect": listing it hung the
   sandbox's file share for good), and never `/home/...`: the user's home is not there, and
   /home can be a network automount.
4. Run the tests in the sandbox: `bash <mnt>/mrPyTools/tools/sandbox_tests.sh setup` once, then
   `... a-d`, `... al`, `... e-f`, `... g1`, `... g2`, `... g3`, `... g4`, `... h-m`, `... n-p`, `... prf1`,
   `... prf2`, `... prf3`, `... prf4`, `... q-r`, `... s-s`, `... t-z`, `... tut`, `... tut6`, `... tut7`, `... tut7f` as twenty separate shell commands (since 2026-12-08: t-z leaves out
   test_tutorial*.py -- tut is test_tutorials.py, tut6 tutorial 6's file, tut7 / tut7f tutorial 7's;
   `MRPY_SANDBOX_PYTHONPATH=<folder>` puts a folder of one's own first on the path, e.g. one holding
   the fsync sitecustomize.py, instead of /tmp/pp-<uid>; the script finds the connected data
   sets itself, from tests/local_data_paths.json: each entry's longest trailing part that exists
   under `<mnt>`, a variable already set wins -- **with all five connected, a-d, g2, g4, s-s and
   h-m run past the limit: run `a-b`, `c1`, `c2`, `d-d`, `g2a`, `g2b`, `g4a`, `g4b`, `s1`, `s2`,
   `h-l`, `m-m` in their place (26 parts)**, and t-z's test_session_copy_scan_and_group_ops
   copies the example session's Averages (1.2 GB): with less than ~1.5 GB free add
   `--deselect tests/test_viewset_session.py::test_session_copy_scan_and_group_ops`) (`<mnt>` is the sandbox's
   mount point, /sessions/<id>/mnt, where the connected folders appear under their own names; each
   part takes 20-150 s; g1-g4 split test_g*, which with the GLM_v2 MATLAB references runs past the
   limit; `al` is mrAlign's tests/test_align*.py, which a-d leaves out since 2026-12-01; prf1 /
   prf2 are test_prf*.py's MATLAB reference tests / the rest, split 2026-12-03 when the whole took
   165 s). Two parts may run in parallel (`( ... ) & ( ... ) & wait`), each with its own TMPDIR --
   **made without a dot in its name** (`TMPDIR=$(mktemp -d /tmp/sa$(id -u)XXXXXX)`, not plain
   `mktemp -d`, which makes `tmp.XXXX`): MATLAB's getext, which the port keeps, reads an
   "extension" from a dot anywhere in the path, and two export tests of e-f then fail.
   On 2026-12-16 (session 21, the second design review's restructurings): all pass with **all five data sets connected**, as 27 parts (the 26 above, `al` counted apart): 4968 passed, 39 skipped (scipy, PySide6, the four missing MATLAB references, MRPY_SLOW_TESTS, MRPY_PRF_SOURCE_BEFORE, GLMsingle, three glmv2plots cases MATLAB failed), 0 deselected (2.5 GB free: the 1.2 GB copy ran); all 32 MATLAB / AFNI references present compared, = manifest. Runner used: two parts per shell call, each with its own TMPDIR, logs outside it (a 20-line script in that session's outputs folder; `PYTEST_ADDOPTS=-rs`, not `-rs -q`: with the script's own -q, pytest drops its summary line).
   On 2026-12-10/11 (session 20, the public-repository scrub): all pass with **all five data sets connected**, as the 26 parts above: 4858 passed, 39 skipped (scipy, PySide6, the four missing MATLAB references, MRPY_SLOW_TESTS, MRPY_PRF_SOURCE_BEFORE, GLMsingle), 1 deselected (the 1.2 GB copy: 0.85 GB free); all 32 MATLAB / AFNI references present compared, = manifest. fsync slow: MRPY_SANDBOX_PYTHONPATH with the sitecustomize.py.
   On 2026-12-09 (session 19, tutorials 6-7 and the pRF fixes): all twenty parts pass, 4463 passed, 422 skipped (the 7T retinotopy session connected: prffit, prf, hrflib and afniprf6 compared; the other data folders not). fsync slow: MRPY_SANDBOX_PYTHONPATH with the sitecustomize.py.
   On 2026-12-08 (session 18 part 2, the guide page; his runs read): all sixteen parts pass, 4314 passed, 511 skipped (no data folders; dispoverlay compared: 71 of 71). fsync slow again: the sitecustomize.py below, removed afterwards.
   On 2026-12-07 (session 18, mrDispOverlay): all sixteen parts pass, 4228 passed, 582 skipped (no data folders; the 71 dispoverlay reference tests wait for his MATLAB run). The VM's fsync was slow again: the sitecustomize.py of the next line, removed afterwards.
   On 2026-12-06 (session 17, tutorial 5): all sixteen parts pass, 4185 passed, 511 skipped (no data folders). The VM's fsync took ~0.4 s that night (a-d 2 min 50 s, mostly waiting): a `sitecustomize.py` with `os.fsync = lambda fd: None` in /tmp/pp-<uid> (sandbox only, removed afterwards) brought the parts back to their usual times.
   On 2026-12-06 (session 16 part 2, Averages warned about; his stimvol run read): all sixteen parts pass, 4154 passed, 511 skipped (no data folders; stimvol compared: 55 of 55).
   On 2026-12-06 (session 16, tutorial 4 and the event-related fixes): all sixteen parts pass, 4099 passed, 566 skipped (no data folders; the 55 stimvol reference tests wait for his MATLAB run).
   On 2026-12-05 (session 15 part 6, his loadROITSeries run read): all sixteen parts pass, 3942 passed, 511 skipped (no data folders; loadroitseries compared: 85 of 85).
   On 2026-12-05 (session 15 part 5, loadROITSeries): all sixteen parts pass, 3857 passed, 596 skipped (no data folders; the 85 loadroitseries reference tests wait for his MATLAB run).
   On 2026-12-05 (session 15 part 4, his runs read): all sixteen parts pass, 3778 passed, 511 skipped (no data folders; the suite setstimfile compared: 25 of 25).
   On 2026-12-05 (session 15 part 3, setStimfile): all sixteen parts pass, 3753 passed, 536 skipped (no data folders; the 25 setstimfile reference tests wait for his MATLAB run).
   On 2026-12-05 (session 15 part 2, tutorials 2-3): all sixteen parts pass, 3652 passed, 511 skipped (no data folders).
   On 2026-12-05 (session 15, `mrpytools init` and tutorial 1): all sixteen parts pass, 3621 passed, 511 skipped -- **without
   the four data folders connected** (only ~/proj and the repository: the session-marked tests skip;
   no full-data run yet this session). On 2026-12-04 (session 14 part 5): 4015 passed, 38 skipped. Before (part 3): 3918 passed, 49 skipped (the AFNI suite afniprf6's 8 and the
   MATLAB suite hrflib's 6 skip until he has run their scripts; prf1 = the reference tests --
   prffit, prf, hrflib, afniprf6 with the AFNI script's self-tests --, prf2 the driver-level
   ones, prf3 the rest), every one of the 26 MATLAB reference files present comparing. **Disk**:
   the sandbox's disk filled up that night (part t-z failed with "No space left on device" -- an
   agent's 624 MB scratch folder and a 394 MB one from session 13): before a full run, `df -h /`
   should show ~2 GB free; finished agents' scratch folders (/tmp/<prefix>XXXXXX, named in their
   reports) can go. Before, session 14: 3832 passed, 43 skipped (the 8 tests of the AFNI suite afniprf6
   skip until he has run its script), every one of the 26
   MATLAB reference files present comparing, with the four data folders and ~/proj connected
   (the four missing: phase0, phase4, phase5, motion). prf2 also runs the elliptical model's
   differential test against the source before session 14 when MRPY_PRF_SOURCE_BEFORE names
   such a copy (it skips otherwise; the copy lived in that session's outputs folder). Before,
   session 13: 3753 passed, 35 skipped. Before, on 2026-12-02 (night, session 12
   part 8, after the restore of mrLastView.mat): 3701 passed, 35 skipped. A part cut off by the ~180 s limit (exit
   status 124, no summary line) has to be split into smaller letter ranges or file lists. A
   run fails if a test changed a file in the example data (tests/conftest.py). `setup` copies
   pytest from the repository's `.venv` (the Mac's venv: the sandbox has no pytest) and, for the
   sandbox's Python 3.10, tomli and exceptiongroup from the same `.venv` or from
   ~/proj/mrtools-python's venv; if it says they are missing, ask the user to run
   `pip install -e '.[test,gui]'` in the venv. Quick runs of single files:
   `cd <mnt>/mrPyTools && PYTHONPATH=src:/tmp/pp-$(id -u) python3 -m pytest tests/x.py -q -p
   no:cacheprovider` (never `python3 -I`: it drops PYTHONPATH).
5. Git: the sandbox cannot push (no GitHub access); the user pushes from the computer he works on
   and pulls on the next one. Before any git command, ask for delete permission on the repository
   (allow_cowork_file_delete with the sandbox path `<mnt>/mrPyTools/.git/index.lock`); use `git
   --no-optional-locks` for read-only commands and `rm -f .git/index.lock` before each commit;
   commit as the user (`-c user.name=... -c user.email=...`: his name and email are in
   HANDOFF.local.md, "Git identity"); commit messages follow step 1's rule too.
   `git rev-list --count origin/main..HEAD` = the commits not yet pushed (as of the last pull;
   0 = pushed).
6. Safety rules for the main session too (sub-agents get them in their briefs): never save into
   the example data -- no analysis driver, save_analysis or makeFlat on the real sessions, also
   not from a quick script (they save by default); the GUI on a real session only with
   `--read-only`, which since 2026-12-02 writes nothing into the session: every command that would
   write refuses with a status-bar message before its dialog (the analyses, motion compensation,
   Average, Concatenate, the imports that add scans, Edit > Scan's and Edit > Group's writers, the
   Save items, makeFlat, Import FreeSurfer subject's conversion), and the writers refuse whatever
   calls them (io/writeguard.py, `ReadOnlySessionError`); exports to a file chosen outside the
   session folder still write, and a script is read-only only if it opens the session with
   `open_session(folder, read_only=True)` or sets `mlr.read_only = True` itself -- since
   2026-12-07 read-only then sticks to the folder for the rest of the process (core/mlr.py: a
   session closed read-only is opened read-only again, by open_session, mr_globals or new_view,
   with a warning; `open_session(folder, read_only=False)` undoes it; and since 2026-12-08, once
   any session closed read-only, mr_globals / new_view open EVERY folder read-only); scripts and
   IPython belong outside session folders; ask before deleting anything in
   his data folders; leave the cloud-linked subject alone; no git in sub-agents; and no subject
   code, scan date, data path or personal detail in anything tracked (step 1).

## Where things stand

| area | status |
|---|---|
| 0 — MAT/NIfTI I/O, session files, transforms | done, validated against MATLAB (phase0_check, in an earlier session); its reference file is not on the work Mac any more, see Open items |
| 1 — view model, all of viewGet/viewSet, loadAnat, mrLastView, mrInit | done, validated (phase1_check: every probe matches) |
| 2 — numpy reference renderer (refreshMLRDisplay without graphics) | done, validated (phase2_check: 14 renders, 0 pixels beyond tolerance) |
| 3 — PySide6 + vispy GUI | main window, interrogators, dialogs and menus, multi-axis 2x2 and 3-D, error dialogs with tracebacks and a log file: GUI-tested up to session 7. With session 8's menus, plot windows and 3-D windows, the 72 tests of tests/test_gui.py pass on the work Mac (2026-11-27). Session 9: the main window's 3-D views on the scene renderer (gui/sceneview.py, also under the viewers and the 3D Viewer) and the plugin panel; tests/test_gui.py had 97 tests, all passing on the work Mac (2026-11-28). Session 10 (GLM_v2): 114 tests, all passing on the work Mac (2026-11-29). Session 11 (the menu round: New Window, File > Print..., the graph windows' File menu, Edit Stimfile, View in mlrVol, the ROI menu's and File/Edit items' dialogs; then the dialog gaps' round 1: Concatenate's projectOutMeanVector, makeFlat's 3-D viewer): 159 tests -- his run of 2026-11-30 after the Interrogate Overlay fix (d921b97): 155 passed, the other 4 were the tests' assumptions (fixed in 9360da3; his re-run the same afternoon passed them: his pytest cache lists no GUI failure); **the check by hand of sessions 8 to 11 is pending** (Open items 1, 2 and 4) |
| 4 — ROIs | written and in daily GUI use; Qt-free parts tested; ROI > Convert (cortical depth, coordinates), ROI > Show > Set Group, File > ROI > Load from volume directory / Import (session 11: roimenu_check and filemenu_check pass, 2026-11-29/30); phase4_check **never run** |
| 5 — flats and surfaces | display, imports, makeFlat with three flattening methods; Flat / Surface Viewer and the import dialogs' 3-D previews (session 8: GUI tests pass, check by hand pending); several surfaces drawn together, with transparency, and surface contours on volume slices (session 9); makeFlat's 3-D viewer (mrFlatViewer for a start point and radius, session 11 part 2; flatviewer_check passes, 2026-11-30); phase5_check **never run** |
| 6 — analyses | corAnal (validated against the stored Retinotopy corAnal), event-related (r2 bit-identical), canonical-HRF GLM (<= 3e-14), timeSeriesStats, averageTSeries, concatTSeries (its projectOutMeanVector filter and projectionAnal since session 11 part 2; projection_check passes, 2026-11-30, the warped case bit for bit since warpAffine3's edge move), motion compensation (~1e-13); GLM_v2's glmAnalysis (session 10: Analysis > GLM analysis (v2) -- double-gamma, boxcar and deconvolution HRFs, OLS, T and F tests, FDR/FWE; Recompute; validated end to end against MATLAB, glmv2_check 2026-11-29); Apply MotionComp Transforms (session 10); background with Cancel for corAnal, event-related, GLM, GLM_v2, timeSeriesStats, spike detection, Apply MotionComp Transforms |
| interrogators | timecoursePlot, makeFlat, searchForVoxel, corAnalPlot, timeSeriesStatsPlot, eventRelatedPlot, glmContrastPlot; GLM_v2's glmPlot, roisConfidenceInterval, roiBaseOverlayPlot, findMaxRoi, getMaxRoiHrf, roiHistogram, computeTemporalSNR, computeImageSNR, getOverlayFromGlmAnalysis, dummy (session 10; validated against MATLAB 2026-11-29: glmv2_check section F, glmv2plots_check); projectOutMeanVectorPlot (session 11 part 2) |
| Plots menu | complete (session 8) |
| menus | **every item of mrLoadRet's menus (with GLM_v2 and mlrAnatomy) is ported** -- no placeholder left (session 11: ROI > Convert > Convert cortical depth / Convert coordinates, ROI > Show > Set Group, File > Base anatomy > Use current scan / Export surface, File > ROI > Load from volume directory / Import, Edit > Scan > Dicom Info / Edit Stimfile / View in mlrVol, GLM_v2's Copy / Paste sform and the four Transforms dialogs editable, File > Print..., Window > New Window). Before: Import / Export, Edit > Scan, Select Plugins, Combine/Transform Overlays (session 8); File > Base anatomy and File > ROI built from the registry (session 9); ROI > Transform, Edit > Overlay > Copy overlay(s)... / Paste Overlay as GLM_v2's, selectInList's lists for View > Remove Many, ROI > Remove > Many, File > ROI > Save Many, Set many overlays (session 10). Options inside ported dialogs that are not: the "not ported" row |
| plugins | mlrAnatomy (session 9): the Multiple base display panel (MultiDisplay, Contours, Alpha, Overlay, Overlay Alpha, the plane's rotation and centre), Make plane, File > ROI > Import Freesurfer Label; validated against MATLAB (anatomy_check, 2026-11-28: 11 tests), literal transcriptions of the MATLAB code and the real surfRelax files. Loaded at start from the selectedPlugins preference (his lists it). GLM_v2 (session 10): built in (his MATLAB selects it), the parts in the rows above |
| validation infrastructure | reference status at the end of every run, `--require-reference`, manifest, ref.meta; the data guard; tools/sandbox_gl (vispy rendering in the sandbox, session 9); since session 21 two ratchet tests (notes/05's last section): tests/test_layering.py (no new upward import -- also lazy, string, import-time or through a package `__init__`) and tests/test_mlab_rule.py (no new copy of a MATLAB helper outside mlab/specfun) |
| setStimfile | **ported** (session 15 part 3, 2026-12-05): gru's setStimfile.m as `mrpytools set-stimfile`, `set_stimfile()` and Edit > Scan > Set Stimfiles... (port-only dialog), MATLAB's traps fixed; Scan Info shows the linked stimfiles and the scan's .mat params; **validated against his MATLAB** (setstimfile_check, 2026-12-05 15:31: 25 of 25 after part 4's groupInfo fix) and his Mac's tests pass (GUI 191 of 191; the non-GUI ones 281 of 281 at 3a0d7dc); **the click-through pending** (Open items 00000 (f)) |
| loadROITSeries | **ported with every option** (session 15 part 5, 2026-12-05): io/roitseries.py `load_roi_tseries` = `loadROITSeries` (names, files, paths, numbers, structs, lists, the ROI dialog; scan lists; groups by number or name; loadType block/vox/none, keepNAN, matchScanNum/matchGroupNum, straightXform as Python keywords or MATLAB's getArgs strings; MATLAB's messages and return shapes), its docstring the extensive help; core/getargs.py (getArgs), get_roi_coordinates_matching; his two answers (the view's ROIs untouched; matched voxels outside the scan NaN); API only. **validated against his MATLAB** (loadroitseries_check, 87 cases, 2026-12-05 21:43: 85 of 85 reference tests after the disppercent line followed his path's mgl disppercent); his read of the help pending (Open items 00000 (g)) |
| mrDispOverlay | **shows maps in the window** (session 18, 2026-12-07): `mr_disp_overlay(map, scan, group)` opens the mrLoadRet window in-process (IPython / Jupyter live; a script waits, or `block=False` + `wait_for_windows()`), `get_mlr_view()`, every MATLAB option (keywords or evalargs strings), `mrpytools disp-overlay` for NIfTI maps made by other programs; read-only sticks to the folder (core/mlr.py); save_analysis prints 'Saving <file>...done'. **Validated against his MATLAB** (dispoverlay_check, 2026-12-08: 71 of 71); his GUI tests pass (202 of 203, the error test-side and fixed) and the non-GUI suite (4808). **The guide: docs/mr_disp_overlay.md** (session 18 part 2; its tests pass on his Mac, 2026-12-08 14:59). **Left**: his read of the guide and a click-through (Open items 00000 (j)) |
| tutorials | **docs/tutorials/** (session 15, 2026-12-05): README (conventions) and 1, "Start a session from your NIfTI files" -- for newcomers, with MATLAB notes; tests/test_tutorials.py runs its commands and code end to end. `mrpytools init` (mrInit's two dialogs, core/mrinit.py MrInitGroupDialog, gui/initapp.py): sandbox tests pass, and on his Mac the GUI tests (187 of 187) and the tutorial's tests (65 of 65, 2026-12-05); **the click-through pending** (Open items 00000). Tutorials 2 (motion compensation) and 3 (alignment, mrTools' two-step route) since session 15 part 2, tested end to end on synthetic data; on his Mac their tests and the GUI tests pass (2026-12-05), the click-through and his read pending (Open items 00000 (e)). Tutorial 4, event-related analysis with deconvolution, since session 16 (2026-12-06), tested end to end on a synthetic subject (his runs and read: Open items 00000 (h)). Tutorial 5, GLM_v2 (everything: core path, then HRF models, ROI tests, interrogators), since session 17 (2026-12-06), tested end to end (his runs and read: Open items 00000 (i)). Tutorials 6 (retinotopy with corAnal) and 7 (pRF fitting: core, then going further) since session 19 (2026-12-09), on tutorial 1-3's session with a synthetic retinotopy subject and real mglRetinotopy stimfiles (his runs and read: Open items 00000 (k)). Next candidates: surfaces and flat maps (after their development, his decision) |
| 7 — polish | not started (PLAN.md §4) |
| mrAlign | **ported in full** (session 12 part 2, 2026-12-01: `python -m mrpytools.align`): the window (mrAlignGUI.fig's controls and every menu), computeAlignment coarse / fine in the background, Check Alignment, the Talairach tool, the File menu's loads / saves / imports / exports, Export to mrLoadRet-4.5 and Export Talairach; its 520 Qt-free tests pass in the sandbox, its 27 GUI tests on the work Mac (2026-12-01), and its three MATLAB scripts compare (session 12 part 3: mralign 19, mraligndisplay 41, mralignfile 80 -- 2 more after one re-run of mralignfile_check); **the click-through is pending** (Open items 0) |
| pRF (v2) | **ported** (session 12 part 5, 2026-12-02): gru/plugins/pRFv2 -- Analysis > pRF Analysis (v2), the seven RF models, prefit, Nelder-Mead / bounded Nelder-Mead / lsqnonlin (trust-region-reflective, what MATLAB's 'levenberg-marquardt' runs), stimulus images saved or drawn, process pool with Cancel, pRFPlot / pRFFit interrogators, continue / merge; 'gaussian-DoG-CSS' runs pRF_DoG_CSS.m with a sign-preserving power (his decisions of 2026-12-02); **validated against his MATLAB 2026-12-02** (prffit_check, prf_check: every test passes on his Mac, 22:00, and his GUI tests pass); **the click-through pending** (Open items 00); **faster since session 13** (2026-12-03: the lean objective, every core by default with the dialog row numWorkers, BLAS pinned per worker, no barrier per block; the sandbox suite and both MATLAB references pass; his Mac runs pending, Open items 0000); **an eighth, port-only rfType since session 14, 'gaussian-elliptical'** (Silson et al. 2018 as corrected; an AFNI reference check and a recovery simulation; the AFNI run pending, Open items 0000); **an HRF option for every rfType since session 14 part 3, the GLMsingle library** (joint prefit + re-check; a MATLAB check against GLMsingle pending; his hypothesis simulated: more efficient and stable than gaussian-hdr); not ported: the cluster splitting, mrTools' own Plugin/pRF and pRFNext; **since session 21 (2026-12-15/16, notes/09)** the fitting engine is analysis/prf/pool.py (FitStatic with every fit switch, VoxelFit, fit_voxel, fit_voxels, FitPool), crossval.cross_validate, fit.model_context; the compatibility checks are one module (analysis/prf/signature.py, with a crossValidation key ready), the per-voxel fields one table (fields.py), and each scan's d keeps provenance records (core/provenance.py; they warn, never refuse) -- next: the cross-validated mode |
| not ported | mrTools' own pRF plugin and pRFNext (his decision: v2 only); GLM_v2's later steps (decided: "core first"; their dialog options warn "not ported yet"): correlated-noise correction (covCorrection, GLS), spatial smoothing, saturation (nonLinearity) correction, bootstrap and permutation tests (MATLAB's permutation tests error: computeRandP undefined), TFCE, hrfFslFlobs. Options inside ported dialogs (Development candidates 1; round 1 of them, session 11 part 2, ported Concatenate's projectOutMeanVector and makeFlat's 3-D viewer): motion compensation's cubic/spline warps and its crop region drawn on the image (typed as six numbers now); Combine/Transform Overlays' baseSpace / exportToNewGroup (flat maps); Concatenate's tSense notch from the GUI (decided: left out; an explicit param works). Smaller: 'cubic'/'spline' interpolation elsewhere (Export, importOverlay, mlrVol, which falls back to linear), mlrVol's fid/fdf/sdt formats, BSI stimulate save and images of more than five dimensions; mlrAnatomy's fascicle controls (decided: only PluginAlt/mlrLife makes fascicle bases) |

## Open items

### Awaiting the user

00000. **Session 15 (`mrpytools init` and tutorial 1, 2026-12-05)** -- his runs (none writes into
   a session). DONE 2026-12-05 08:21-08:25 on his Mac (validation/out/gui_results.xml,
   init_tutorial.xml): (a) **187 passed**, 0 failed, 0 skipped -- all eleven new GUI tests and the
   ten session tests whose helpers the first version had shadowed; (b) **65 passed**, 0 skipped --
   the tutorial end to end under macOS's bash, test_cli's session test too. (His
   .pytest_cache/v/cache/lastfailed still lists four AFNI tests from 2026-12-04 07:22: stale,
   fixed that morning.) **Left**: (c) and (d). In the repository's folder, venv active:
   (a) the GUI tests, the whole file (the shared parameter dialog changed):
   ```
   python -m pytest -m gui tests/test_gui.py -rs --junitxml=validation/out/gui_results.xml
   ```
   New tests: test_mrinit_group_dialog_shows_each_scan_and_runs_mrinits_callbacks,
   test_mrinit_group_dialog_keeps_a_description_typed_and_not_committed,
   test_mrinit_group_dialog_nan_frames_are_no_edit_at_a_scan_switch,
   test_params_dialog_commits_pending_text_before_ok_and_push_buttons,
   test_modal_params_dialog_ok_takes_the_text_typed_and_not_committed,
   test_params_dialog_commits_a_typed_array_cell_and_string_array_cell,
   test_params_dialog_commits_pending_text_before_a_checkbox_and_a_popup,
   test_params_dialog_popup_choice_after_a_commit_that_switched_its_list,
   test_params_dialog_does_nothing_more_once_the_commit_ended_it, test_mrpytools_init_end_to_end,
   test_mrpytools_init_reports_an_error_and_puts_back_what_it_changed; and the ten session tests
   whose helpers the first version had shadowed (test_flat_viewer_menu_item_opens_the_viewer,
   test_surface_viewer_menu_item_and_the_camera, test_import_surface_shows_mrsurfviewers_preview,
   test_import_flat_shows_mrflatviewers_preview, test_3d_viewer_menu_item_opens_render_in_3d,
   test_3d_viewer_colour_range_offset_faces_and_closing, test_roi_menu_convert_coordinates,
   test_make_flat_click_shows_mrflatviewer_beside_its_dialog,
   test_make_flat_viewer_values_and_the_second_dialog,
   test_make_flat_viewer_sliders_mouse_and_colourings) must pass as before;
   (b) the tutorial's and mrInit's tests on his Mac (macOS bash 3.2, his numpy):
   ```
   python -m pytest tests/test_tutorials.py tests/test_mrinit.py tests/test_cli.py tests/test_hygiene.py -rs --junitxml=validation/out/init_tutorial.xml
   ```
   (c) click-through, following docs/tutorials/01_new_session.md on copies of two or three runs
   and an anatomy in a NEW folder (its step 1: mkdir, then one `cp -n` per file; never an existing
   session's folder): `mrpytools init <folder>` -- the dialogs come to the front over Terminal;
   hovering shows the help; scanNum's arrows show each scan; a description typed without Return,
   then ▲, is kept; junkFrames sets nFrames; Copy parameters' list copies description and
   junkFrames (not the stimfile); with an mgl stimfile in Etc a stimFile popup per scan; Cancel ->
   "(mrInit) Cancelled: nothing saved in ..."; OK -> the notes question, then the "Saved ..." line;
   `mrpytools info <folder>`; init again -> "Overwrite?" (Yes keeps mrSession.old.mat); Ctrl-C in
   Terminal while a dialog waits ends the program; a Raw/TSeries holding a .nii.gz is refused
   before any dialog; `mrpytools gui <folder>`, File > Base anatomy > Load;
   (d) his read of the tutorial (screenshots of the two dialogs from (c) could go into it).
   Open to his veto: the main-session calls in Decisions, "His answers on the tutorials".
   (e) **Session 15 part 2 (tutorials 2-3, mrAlign fixes)**. DONE 2026-12-05 on his Mac: the GUI
   tests once more (191 of 191, 15:19-15:30, at e924b35: the '~' changes included) and the
   tutorials' tests (in (f)'s run of 15:46: test_tutorials 16, test_align_fileops 87,
   test_align_export 45, all passed). **Left**:
   a click-through of tutorials 2 and 3 on a COPY of a session (one run or two, copied with
   `cp -n` into a new folder as tutorial 1 shows, then `mrpytools init`): Full Motion Comp with
   sliceTimeCorrection unticked, Plots > Motion Correction Matrices, then the alignment with a
   copy of a canonical volume (never the FreeSurfer subjects' own files: Set Base Coordinate Frame
   and Import FreeSurfer subject write there); check that Save Alignment with a MotionComp run as
   source is refused with the new message; his read of both tutorials.
   (f) **Session 15 part 3 (setStimfile, Scan Info)**. DONE 2026-12-05 ("What session 15 part 4
   did"): setstimfile_check in MATLAB (15:31; 24 of 25, the difference fixed: 25 of 25), the
   sprintf line ('[|x]': selectInList's entry fixed), the GUI tests (191 of 191, 15:19-15:30),
   and after part 4's commit 3a0d7dc the non-GUI tests: **281 passed**, 0 failed, 0 skipped
   (15:46:47, 31 s, validation/out/session15c.xml; every test collected ran: test_setstimfile 86,
   test_setstimfile_reference 25 with --require-reference, test_selectinlist 10, test_edit_info
   12, and (e)'s tutorial and mrAlign files), from
   ```
   python -m pytest tests/test_tutorials.py tests/test_setstimfile.py tests/test_setstimfile_reference.py tests/test_selectinlist.py tests/test_align_fileops.py tests/test_align_export.py tests/test_edit_info.py --require-reference -rs --junitxml=validation/out/session15c.xml
   ```
   **Left**: a click-through on a
   COPY of a session: Edit > Scan > Set Stimfiles... (a scan linked to an event-times file keeps
   it), `mrpytools set-stimfile <copy>` in a terminal (y, q, a typo), Edit > Scan > Info on a Raw
   and a MotionComp scan (the stimFilenames rows, the .mat params). (What he ran: in MATLAB
   `addpath ~/proj/mrPyTools/validation`, `setstimfile_check`; then `python
   tools/reference_manifest.py --update setstimfile` -- done by the main session from his file.)
   (g) **Session 15 part 5 (loadROITSeries)**. DONE 2026-12-05 ("What session 15 part 6 did"):
   loadroitseries_check in MATLAB (21:43, 87 cases; recorded in the manifest) and his Mac's pytest
   (21:46: 58 reference failures, all from mgl's disppercent line -- fixed; then 85 of 85 here).
   Then the two test files once more on his Mac: **164 passed**, 0 failed (2026-12-05 21:59,
   validation/out/session15f.xml). **Left**: his read of the help: `help(load_roi_tseries)` in Python, or `load_roi_tseries()`. (What
   he ran in MATLAB: `addpath ~/proj/mrPyTools/validation`, `loadroitseries_check`.)

   (h) **Session 16 (tutorial 4; the model detrend; stimfiles)**. DONE: stimvol_check in MATLAB
   (2026-12-06 12:52, 52 cases, MATLAB's 11 errors each where predicted; recorded in the
   manifest): 55 of 55 reference tests after one test fix (R2025b's evalc marks a warning()'s
   text '[\bWarning: ...]\b ', now read as 'Warning: ...'). **Left**: the whole suite on his Mac (the GUI tests included: Set Stimfiles' flag, Concatenate's
   title, File > Analysis > Load; and the session-based MATLAB comparisons of eventRelated, the GLM
   and GLM_v2, which now run with matlab=True and cannot run in the sandbox), venv active:
   ```
   python -m pytest -rs --junitxml=validation/out/session16.xml
   ```
   His read of tutorial 4 and a click-through on a COPY of an event-related session (steps 1-5 in
   the window). (His answer on the Averages: allowed with a warning -- session 16 part 2.)
   **2026-12-06 afternoon: his full run froze in tests/test_gui.py** (no junit, test unknown).
   Added to tests/test_gui.py: an autouse watchdog (`_no_hanging_dialog`: a Qt modal dialog
   open over 120 s is rejected and the test fails naming it; a test stuck otherwise is named
   on the terminal) and `_answer_dialogs_soon` now cancels the dialogs when an answer raises
   (it left the modal dialog open for ever). Asked him for `python -u -m pytest -m gui
   tests/test_gui.py -v -o faulthandler_timeout=150 |& tee validation/out/gui16.log`, and the
   rest separately: `python -m pytest -m "not gui" -rs --junitxml=validation/out/session16.xml`.
   His GUI run of 15:47-15:51 (validation/out/gui16.log): **192 passed**, 0 failed, in 4 min 20 s
   -- no hang, the watchdog never stepped in (the freeze came during the full run, after the
   other test files: cause unknown; the watchdog now names it if it recurs). **Left**: the
   non-GUI command above (not run yet: pytest's cache has not seen test_model_detrend.py,
   test_stimvol_reference.py, test_load_analysis.py). **Then his non-GUI run of 16:01-16:18**
   (validation/out/session16.xml, 1048 s): 4663 tests, **27 failed, all test-side**, 30 skipped
   (the four missing suites, MRPY_* opt-ins, MATLAB's own failures) -- every session-based
   MATLAB comparison of the analyses passed with matlab=True (test_eventrelated 23 vs the 7T
   erAnal, test_glm_reference 5, test_glmv2_reference 46, glmv2plots 14, glmv2tools 7,
   glmPlot 13, glmv2_params 3, projection 14) and every new test (model_detrend 78, stimvol
   33 + reference 55, setstimfile 100, load_analysis 12, tutorials 20, loadroitseries 85).
   The 27: test_glmv2_analysis_reference 25 (16 compared params without leaving out the new
   `mrpytoolsStatisticsVersion`; 9 subtracted the port's ehdr from MATLAB's squeezed one:
   (x,y,z,n,1) vs (x,y,z,n)), test_interp_cubic::test_spline_against_scipy (SciPy >= 1.13's
   RegularGridInterpolator 'cubic' solves iteratively, ~1e-5; 'cubic_legacy' is the exact old
   one: used when there), test_plugins::test_old_tables_are_views_onto_the_registry (in one
   process, collecting test_combine_basespace.py imports edit/combinebase.py, which registers
   dummyAnalysisReconcileParams: the test now checks the built-ins and allows that one). All
   fixed (2026-12-06 16:30); his re-run of those files at 16:25 (validation/out/session16b.xml):
   **182 passed**, 0 failed (GLM_v2's driver reference 30 of 30 -- its later checks reached for
   the first time since the detrend --, interp_cubic 64 incl. the SciPy spline, plugins 36,
   combine_basespace 52). **Every test run of session 16 is done**; left: his read and
   click-through of tutorial 4.

   (i) **Session 17 (tutorial 5, GLM_v2 fixes, 'Block' durations)**: on his Mac, venv active (the
   GLM_v2 reference tests use the 7T session; the GUI file has no change this time):
   ```
   python -m pytest -m "not gui" tests/test_tutorials.py tests/test_glmv2_analysis.py tests/test_glmv2_dialogs.py tests/test_glmv2_interrogators.py tests/test_glmv2_params_reference.py tests/test_glmv2_analysis_reference.py tests/test_glmv2_reference.py tests/test_stimvol.py tests/test_stimvol_reference.py --require-reference -rs --junitxml=validation/out/session17.xml
   ```
   DONE 2026-12-07 09:23-09:27 (validation/out/session17.xml): **385 passed**, 0 failed, 0
   skipped (test_tutorials 28, glmv2_analysis 70, glmv2_dialogs 45, glmv2_interrogators 75,
   glmv2_params_reference 3, glmv2_analysis_reference 30, glmv2_reference 46, stimvol 33,
   stimvol_reference 55). **Left**: his read of tutorial 5 (with a click-through of its core path
   on a COPY of the session).

   (j) **Session 18 (mrDispOverlay in the window, `mrpytools disp-overlay`, read-only per
   folder, saveAnalysis' line)**: on his Mac, in the repository's folder, venv active (`source
   .venv/bin/activate.csh`, then `rehash`). The GUI tests -- the whole file (conftest and the
   read-only rule changed; 11 new mrDispOverlay tests at its end):
   ```
   python -m pytest -m gui tests/test_gui.py -rs --junitxml=validation/out/gui18.xml
   ```
   the rest (save_analysis' new line and the read-only rule touch many files):
   ```
   python -m pytest -m "not gui" -rs --junitxml=validation/out/session18.xml
   ```
   MATLAB R2025b, mrLoadRet not running, one command at a time (README "mrDispOverlay ...
   validation against MATLAB"; it opens no window and writes only validation/out/dispoverlay/ and
   the reference):
   ```matlab
   addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
   ```
   ```matlab
   dispoverlay_check
   ```
   then (the main session can record the manifest from his file):
   ```
   python -m pytest tests/test_dispoverlay_reference.py --require-reference -rs --junitxml=validation/out/dispoverlay.xml
   ```
   **Click-through** (his example data stay read-only: nothing written, not even mrLastView.mat):
   IPython is not in his venv -- `pip install ipython`, `rehash`, then `ipython`, and in it
   `import numpy as np`, `from mrpytools.core.mlr import open_session`, `from mrpytools.core.view
   import new_view, view_get`, `from mrpytools.analysis.dispoverlay import mr_disp_overlay,
   get_mlr_view`, `open_session("<example session>", read_only=True)`, `v = new_view()`, `m =
   np.random.rand(*[int(d) for d in np.ravel(view_get(v, "scanDims", 1, 3))])`, `mr_disp_overlay(m,
   1, 3)` (the window opens, the line "Qt's event loop turned on", the prompt returns, the window
   stays live; Interrogate Overlay on a click), `mr_disp_overlay(-m, 1, 3, get_mlr_view(),
   overlayName="minus")` (into the same window); close the window, then `open_session(
   "<example session>")` (warns: read-only again) and `mr_disp_overlay(m, 1, 3)` (a read-only
   window); `ls -l <example session>/mrLastView.mat` unchanged. A plain script:
   `python validation/out/dispov_script.py` (written for this; validation/out is ignored by git)
   -- waits until the window is closed; once more with Ctrl-C in the terminal instead. The CLI,
   after a map is written in IPython (`from mrpytools.io import nifti`, `nifti.write_nifti(
   "/tmp/randmap.nii", m.astype(np.float32), view_get(v, "niftiHdr", 1, 3), "float32")`):
   `mrpytools disp-overlay --read-only <example session> /tmp/randmap.nii --scan 1 --group
   Averages --name myMap`. **The osx experiment**: in a new IPython `%gui osx`, then the block
   above with `mr_disp_overlay(m, 1, 3, block=False)`: is the window drawn and does it answer
   clicks while the prompt waits? (If yes, 'osx' on macOS could be treated as 'qt'.) Open to his
   veto: the calls in Decisions, "His answers on mrDispOverlay".
   DONE 2026-12-08 ("What session 18 part 2 did"): the GUI tests 202 of 203 (09:18-09:25; the one
   error test-side, fixed: mrReadme's question under bare_ui), the non-GUI suite 4808 passed
   (09:25-09:44), dispoverlay_check (10:17; recorded) and its reference test 71 of 71 (10:18).
   **Left**: (1) the three tests that waited for his click, and the new guide's test (its figure
   writes a real PNG with his vispy), venv active:
   ```
   python -m pytest -m gui tests/test_gui.py -k "set_stimfiles or glm_plot_markers" -rs --junitxml=validation/out/gui18b.xml
   ```
   ```
   python -m pytest tests/test_dispoverlay_guide.py tests/test_setstimfile.py tests/test_read_only.py tests/test_eventrelated.py tests/test_dispoverlay.py -rs --junitxml=validation/out/session18b.xml
   ```
   (no dialog should appear; the first command's tests take seconds, not minutes); (2) his read of
   docs/mr_disp_overlay.md and a click-through of its quick start on his example data, read-only
   (IPython from his home folder, as the page's setup says), the script above, the CLI line and
   the osx experiment.
   DONE 2026-12-08 14:52 (gui18b.xml, session18b.xml): the six GUI tests **6 of 6 in 3 s** (no
   dialog: the helper fix works); the five files 218 of 219 -- the guide test's figure check read
   the PNG back with vispy.io.read_png, which needs Pillow (not in his venv): now read with zlib
   alone (fixed). **Left**: `python -m pytest tests/test_dispoverlay_guide.py -rs`, and (2).
   DONE 2026-12-08 14:59: the guide's tests pass on his Mac (his pytest cache's lastfailed empty,
   the 14:53 failure cleared), and he pushed (origin/main = 6a4fa8e). **Every test run of session
   18 passes on his Mac. Left: (2)** -- his read of docs/mr_disp_overlay.md, the click-through of
   its quick start (read-only, IPython from his home folder), the script, the CLI line, the osx
   experiment.

   (k) **Session 19 (tutorials 6-7; the pRF fixes)**: on his Mac, venv active. The non-GUI suite
   (the pRF changes touch many files; his 7T session lets the references compare):
   ```
   python -m pytest -m "not gui" -rs --junitxml=validation/out/session19.xml
   ```
   the GUI tests (pRFPlot's on-the-fly fit now passes the analysis' grid; since part 2
   test_prf_plot_interrogator_window also checks that the RF and stimulus panels are upright):
   ```
   python -m pytest -m gui tests/test_gui.py -rs --junitxml=validation/out/gui19.xml
   ```
   Then his read of docs/tutorials/06_retinotopy.md and 07_prf.md, and a click-through on a COPY of
   a retinotopy session (the steps the tests cover only without Qt: corAnal's dialog, Average Time
   Series' dialog, the Clipping overlays list, corAnalPlot; Edit > Select Plugins, drawing the ROI
   polygons, the Min field, "Choose scans" / "Continue existing analysis?", mlrVol and Display HDR,
   the progress bar and Cancel, pRFPlot and Shift-click refits, File > Analysis / ROI > Load).
   Open to his veto: the calls in Decisions, "His answers on tutorials 6-7".

   (l) **Session 20 (the public-repository scrub)**: on his Mac, venv active. Nearly every
   real-data test now finds its files by pattern and the data through tests/local_data_paths.json
   (in his repository folder, not in git: its five paths should be right); this run also covers
   (k)'s:
   ```
   python -m pytest -m "not gui" -rs --junitxml=validation/out/session20.xml
   ```
   ```
   python -m pytest -m gui tests/test_gui.py -rs --junitxml=validation/out/gui20.xml
   ```
   (test_gui.py cannot run in the sandbox: its derived names were checked against the data
   through its helpers only). Then (1) his read of the MATLAB scripts' changes ("What session 20
   did") before any re-run; (2) his call on the git history: leave it (his first answer), or one
   new commit in place of main's history (as for dofmricnap: the history kept in a local branch
   that is never pushed), or a rewrite of the old commits (git filter-repo; clones and forks would
   need cloning again); (3) optionally GitHub's noreply address as the commits' e-mail from now on.
   DONE 2026-12-11 13:12-13:43: the GUI tests 203 of 203, the non-GUI suite 4893 of 4896 -- the 3
   failures (tutorial 7's tests: a voxel's r2 NaN on his Mac) fixed in session 20 part 2. His
   answers: (3) no -- his e-mail stays; the mockup's renders stay. **Left**: (1); (2) is left as
   it is unless he asks; the re-run of the pRF tests and tutorial 7's after part 2's fix:
   ```
   python -m pytest tests/test_tutorial_prf.py tests/test_tutorial_prf_further.py tests/test_prf_fit.py tests/test_prf_fit_reference.py tests/test_prf_reference.py -rs --junitxml=validation/out/session20b.xml
   ```
   and his veto or not on part 2's fix (a constant scaled model's r2 reported as 0).
   DONE 2026-12-15 15:58-16:02 (validation/out/session20b.xml): **102 of 102**, nothing skipped;
   his answer: the r2 = 0 fix stays (Decisions, "His answers of 2026-12-15"). **Left**: (1).

   (m) **Session 21 (the second design review's restructurings; notes/09_design_review_2.md)**:
   on his Mac, venv active. The non-GUI suite (pRF's engine, its records and the guard rails touch
   many files) and the GUI tests (test_gui.py's `_background_tsstats` helper changed: the
   Time Series Statistics scan list is selectInList's now):
   ```
   python -m pytest -m "not gui" -rs --junitxml=validation/out/session21.xml
   ```
   ```
   python -m pytest -m gui tests/test_gui.py -rs --junitxml=validation/out/gui21.xml
   ```
   Then a look at what changes on screen (all toward MATLAB): the overlay Min/Max boxes write
   'NaN' / 'Inf' / '1e+16' (were 'nan' / 'inf' / all digits); the depth, rotate and tilt boxes 5
   significant digits below 1 (a depth of 1/6: '0.16667' -- do the 44 px depth boxes show it
   whole?); Concatenate's "Select Scans" and Time Series Statistics' scan list end with an 'All'
   entry (the same scans ticked as before); a scan whose description is MATLAB's `[]` is listed
   '1:run01.nii (' as MATLAB lists it (pRF's "Choose scans", Concatenate's warp base-scan popup,
   File > Import > Group); the Average dialog reads '1,000' as 1000 and refuses '1_0'; a `[]` in
   the Average and Edit Overlay dialogs shows '' (was 'NaN'). Open to his veto (main-session
   calls, notes/09 and docs/differences/prf.md): **pRF's provenance records** are kept per scan in
   `d.mrpytoolsProvenance` (flat fields: the settings the fits used) and **only warn, never
   refuse**; the record's field names are the switches' (`fit_MATLAB_LM_SINGLE` true for a
   `matlab=True` LM fit, the value the fit used); the Gamma and Alpha boxes keep MATLAB's plain
   num2str ('0.5', where mlrGuiSet writes '0.500000': one line to change, if he wants MATLAB's).

0000a. **Model comparison (session 14 part 5, 2026-12-04)**. DONE: his choice of divNorm ((a):
   the port-only 'divNorm-neural', built), the model-recovery simulation, his choice on local
   optima (the option nestedStart, built, reviewed, fixed) and the simulation again (notes/08
   "Second run"). **Open**: (1) his veto or not on the refinement "'auto' is off with plain
   nelder-mead"; (2) his runs on the Mac: the GUI tests (`python -m pytest -m gui
   tests/test_gui.py -rs`: the rfType list and the nestedStart row changed), the pRF tests
   (`python -m pytest tests/test_prf*.py -rs`), the click-through (the nestedStart row and its
   tooltip; a divNorm-neural run with levenberg-marquardt on an ROI: the note, d.nestedStartWon;
   a divNorm + library run: the poles warning), optionally the simulation with --full-prefit
   (README "pRF model comparison: model recovery (simulation)"); (3) next builds: the driver's
   cross-validated analysis (pRFGUI's crossval box), the comparison tool, then the real data on
   lV1/rV1 (he imports the FreeSurfer V1 labels in the GUI). Also open to his veto: crossval.py's
   calls (notes/08 "Implementation status").

0000. **Sessions 13 and 14 (pRF speed; the elliptical model; the HRF library, 2026-12-03/04):
   his runs** (none writes into a session). DONE 2026-12-03 20:16-20:39: the pRF and GUI tests of
   sessions 13-14 part 2 and the benchmark (d). DONE 2026-12-04 07:19-07:26 ("What session 14
   part 4 did"): (h) hrflib (passes; recorded), (b) the pRF tests (440: all but the AFNI suite's
   4 pass -- one a reader bug fixed since, three the pre-2018 program's crash), (c) the GUI tests
   (176 passed), (a) the AFNI script's first sh run (the corrected model agrees; the pre-2018
   program crashed); DONE 08:29: (a) with version 4 -- all 28 AFNI runs ok, the suite 8 of 8,
   recorded (the pre-2018 model's convention identified: docs/differences.md's table of the
   ellipses it drew). **Left**: (e)-(g).
   (a) Session 14, the AFNI reference (a POSIX sh script since its tcsh version failed, run with
   sh from tcsh; AFNI on the PATH; ~1 minute, untimed; writes only
   validation/reference_afniprf6.nii and .json, and with the redirect its log -- README
   "Elliptical pRF: the AFNI reference"). In the repository's folder:
   ```
   cd ~/proj/mrPyTools
   ```
   first, in the venv, the script's self-tests (seconds, no AFNI: the script itself under his
   /bin/sh and BSD tools with stand-in AFNI programs, also Ctrl-C and failures; nothing written
   into validation/):
   ```
   python -m pytest tests/test_prf_elliptical_afni.py -rs --junitxml=validation/out/afni_prf6_selftests.xml
   ```
   then the real run:
   ```
   sh validation/afni_prf6_check.sh >& validation/out/afni_prf6_check.log
   ```
   (the script prints nothing on the screen then; if the line is cut before `>&` it simply prints
   there; cut after it, tcsh refuses: "Missing name for redirect"; cut after `sh`, an empty sh
   prompt waits: type `exit`). Then (the main session can do
   these two):
   ```
   python tools/reference_manifest.py --update=afniprf6
   ```
   ```
   python -m pytest tests/test_prf_elliptical_afni.py --require-reference -rs
   ```
   If a case fails, the next session reads the sidecar's error text (validation/reference_afniprf6.json)
   and the test's message (what AFNI's image holds). Then docs/differences.md's "The AFNI
   reference (suite afniprf6) -- NOT RUN YET" paragraph and the AFNI-orientation remarks are
   rewritten from the result (incl. whether AFNI's +y is down on screen, i.e. its theta's sense).
   (h) The HRF library against GLMsingle's own MATLAB code (seconds; writes only
   validation/reference_hrflib.mat; README "GLMsingle's HRF library (pRF): validation against
   MATLAB"), in MATLAB:
   ```matlab
   addpath ~/proj/mrPyTools/validation
   ```
   ```matlab
   hrflib_check
   ```
   (then the main session: `python tools/reference_manifest.py --update=hrflib` and
   tests/test_prf_hrflibrary_reference.py with --require-reference.)
   (b) The pRF tests, sessions 13-14 with the HRF library (numpy 2.5.5 / Accelerate; ~5-7 min):
   ```
   python -m pytest tests/test_prf*.py -rs --junitxml=validation/out/prf_session15.xml
   ```
   (c) The GUI tests (pRFGUI has the numWorkers row, the eighth rfType choice and the hrfType row;
   new tests test_prf_dialog_lists_the_elliptical_rftype, test_prf_dialog_has_the_hrf_type_row):
   ```
   python -m pytest -m gui tests/test_gui.py -rs --junitxml=validation/out/gui_results.xml
   ```
   (d) DONE 2026-12-03 20:39 (the benchmark; "What session 14 did", "His runs").
   (e) Optional, the two simulations on his own stimulus (read only on the session; minutes on 20
   cores; validation/out/prf_elliptical_recovery_*.json, prf_hrf_recovery_*.json): README
   "Elliptical pRF: what it can recover (simulation)" and the HRF-recovery section, their
   --session commands for the Concatenation.
   (f) Click-through, in the copy ~/prfcopy of item 00.2 (b) (never the real session unless
   opened read-only). Session 13: Analysis > pRF Analysis (v2) shows numWorkers right after restrict,
   20, arrows 1-20, its help naming "20 cores (16 performance, 4 efficiency)"; run with 12: the
   log says "(pRF) This computer has 20 cores (16 performance, 4 efficiency); fitting with up to
   12 processes", then "running on 12 processor(s)"; Activity Monitor: 12 python processes busy
   throughout, no dip every 240 voxels; the dialog again: 12; after restarting the app: 20, and
   ~/.mrDefaults.mat unchanged; View/Modify Params & Recompute: no numWorkers row; Cancel
   mid-run: the processes vanish, nothing installed, the progress bar never went back.
   Session 14: rfType 'gaussian-elliptical' is the last choice (hover: its help); run it with
   levenberg-marquardt on a small ROI: the noise warning and (saving) the save note appear once;
   seven overlays (sigmaRatio in cool, theta and radialDeviation in hsv); click a fitted voxel:
   the title shows sigmaRatio and theta, the RF panel is elliptical; Interrogate inside the ROI:
   pRFPlotROI draws ellipses; a voxel outside the restriction is fitted now and all seven overlays
   update there; Continue on another restriction merges all seven; once with 'gaussian': four
   overlays, circles. 'Set parameter constraints' (defaultConstraints off): rfWidth's minimum is
   one pixel (~0.15), sigmaRatio's 1. Session 14 part 3 (the HRF library): the hrfType row just
   before timelag (hover: its help, the peak times); hrfType 'GLMsingle library', gaussian,
   levenberg-marquardt, quickPrefit, a small ROI: the save note, five overlays (hrfIndex last,
   yellow-green); pRFPlot on a fitted voxel: the HRF panel's title "HRF k of 20 (GLMsingle)", k
   = the overlay's value; a voxel outside the ROI is fitted now and gets its hrfIndex; Shift-click
   with 'canonical': its hrfIndex blank; View/Modify Params shows hrfType; gaussian-hdr with the
   library: refused in the status bar; Continue on another ROI merges hrfIndex; a default run:
   four overlays and the title "lag: 1.00 tau: 0.60".
   (g) Open to his veto (Decisions): session 13's dialog row, every core as the default, the
   pruning on by default; session 14's circle start at R = 1.1, the overlays' colormaps and
   ranges, no restart for nelder-mead-bnd on the R = 1 bound; part 3's: hrfType saved in every new
   analysis (also 'canonical'), the float32 joint prefit, the re-check on every voxel (noise ones
   included), the kernels as one frame's response, the overlay's summer colormap.
000. DONE 2026-12-02 21:13: **the example session's mrLastView.mat restored from his backup**
   (found rewritten by mrPyTools at 17:10:46 that day: he had opened the GUI on the real session
   without --read-only and quit -- his words; the read-only rule held). The file back is MATLAB's
   (its MAT header and size: HANDOFF.local.md, "Backups"); the 26
   tests that read it pass again (the whole suite: 3701 passed, 35 skipped). Five commands in
   this file that had `--read-only` wrapped onto their next line are on one line now all the
   same.
00. **After his runs of 2026-12-01 and 12-02 (session 12 parts 3-8).**
   1. DONE 2026-12-01 21:06-21:12: the three MATLAB re-runs (interp_check part F,
      combinebase_check A2 / B2, mralignfile_check); all agree after session 12 part 5's fixes.
   2. **pRF (v2)** (session 12 parts 5 and 6) **and the read-only rule (part 6)**. His runs of
      2026-12-02 12:45-12:58 ("What session 12 part 7 did"): the GUI tests all pass but one (a
      test's error, fixed); interp_check's part F2f agrees with every inferred rule (DONE); both pRF
      scripts lost parts to two MATLAB-side problems (pRFFit's disppercent in a fresh session, mgl's
      first window), both fixed in the scripts. His re-runs of 15:26-17:04 ("What session 12 part 8
      did"): **(i)-(iii) DONE** -- prffit_check and prf_check complete; on his Mac every prf test
      and 12 of 15 prffit tests passed, the three others were the tests' tolerances (fixed: all 15
      pass here, also with MRPY_SLOW_TESTS=1); the read-only GUI tests pass; mrprint's cache entry
      was old. His confirmation run (21:13): 14 of 15; test_rf_types' prefit correlations of a
      divNorm voxel differed from MATLAB's by 4e-5 at one of 196 grid points, over PREFIT_R_ATOL
      2e-5 (set from the sandbox's OpenBLAS alone, within 2.6e-6): now 1e-4, the model time
      courses' 1e-4 carried to the correlation (tests/test_prf_fit_reference.py docstring).
      His next run (21:50): 14 of 15 again, one step further: the divNorm fit of [60 26 15]
      ended at -0.93199 against MATLAB's -0.93841 -- MATLAB's fit had stopped by fminsearch's
      evaluation limit (1600 = 200 per parameter, exitflag 0), the Mac's too (a restart from its
      end reaches -0.93841; the sandbox's converged at -0.93843): ends of the budget, not minima,
      where the path decides. Such fits are now compared by their improvement on the common
      start alone (`_budget_stop`); 15 of 15 here, also with MRPY_SLOW_TESTS=1.
      DONE 2026-12-02 22:00: **15 of 15 on his Mac** (his pytest cache empty: no failure left
      anywhere). **Left**: the click-through (copies only for what writes; one file per command, a new folder). The
      earlier steps, for the record: (i) the two pRF scripts
      once more -- README "pRF (v2)"; mrLoadRet not running; `addpath(genpath('~/proj/mrTools'))`,
      `addpath(genpath('~/proj/mgl'))`, `addpath ~/proj/mrPyTools/validation`, then
      `prffit_check('<7T retinotopy session>')` (~10 min) and
      `prf_check('<7T retinotopy session>')` (~5 min; opens an mgl window
      nine times: leave it alone); both read only on the session; then `python
      tools/reference_manifest.py --update prffit prf`; (ii) the reference tests with
      `--junitxml=validation/out/prf_ref.xml`; (iii) `python -m pytest -m gui tests/test_gui.py
      -k read_only_window -rs`. The click-through (these lines with the real paths:
      HANDOFF.local.md, "Commands with the real paths"):
      ```
      mkdir ~/prfcopy
      mkdir ~/prfcopy/Raw
      mkdir ~/prfcopy/Raw/TSeries
      mkdir ~/prfcopy/Etc
      mkdir ~/prfcopy/ROIs
      mkdir ~/prfcopy/Anatomy
      cp -n <7T retinotopy session>/mrSession.mat ~/prfcopy/
      cp -n <7T retinotopy session>/Raw/TSeries/Reg01.nii ~/prfcopy/Raw/TSeries/
      cp -n <7T retinotopy session>/Etc/<date>_stim04.mat ~/prfcopy/Etc/
      cp -n <7T retinotopy session>/ROIs/brainRestrict.mat ~/prfcopy/ROIs/
      cp -n <7T retinotopy session>/Anatomy/*_right_WM.hdr ~/prfcopy/Anatomy/
      cp -n <7T retinotopy session>/Anatomy/*_right_WM.img ~/prfcopy/Anatomy/
      cp -n <7T retinotopy session>/Anatomy/*_right_WM.mat ~/prfcopy/Anatomy/
      ```
      (a) `python -m mrpytools.gui <7T retinotopy session> --read-only`,
      Analysis > pRF Analysis (v2): refused in the status bar, no dialog. (b)
      `python -m mrpytools.gui ~/prfcopy`, group Raw, scan 1, load ROI brainRestrict; Analysis > pRF Analysis
      (v2) (right after Correlation Analysis): the dialog (restrict ROI: brainRestrict, quickPrefit
      and prefitOnly ticked), Display stimulus (mlrVol on the stimulus frames), Display HDR; OK ->
      progress bar; Cancel: nothing installed, no python workers left (Activity Monitor); run
      again to the end: overlays r2, polarAngle, eccentricity, rfHalfWidth, ~/prfcopy/Raw/pRFAnal/
      pRF.mat. (c) Interrogate Overlay with pRFPlot on a fitted voxel: time series, model, RF,
      HRF, five stimulus panels following the mouse (the axis stays). (d) levenberg-marquardt with
      defaultConstraints unticked on a small drawn ROI: 'Set parameter constraints' after the
      scan list, before the progress bar. (e) rfType 'gaussian-DoG-CSS' on the small ROI: one
      warning (it fits pRF_DoG_CSS.m; MATLAB's pRFv2 fits divNorm for it, and MATLAB's pRFPlot and
      Continue cannot use the analysis); seven parameters; with diffOfGamma ticked and
      levenberg-marquardt the fits finish. Delete ~/prfcopy in the Finder afterwards.
      Read-only click-through (part 6), `python -m mrpytools.gui <example session> --read-only`:
      Analysis > Correlation Analysis, GLM analysis (v2), Average Time Series, Motion Compensation >
      Full Motion Comp, pRF Analysis (v2): no dialog, the status-bar message; File > Analysis > Save
      and Edit > Group > New Group: the message; View/Modify Params & Recompute on the corAnal: its
      dialog shows the parameters, OK says 'not recomputed'; Edit > Base Anatomy > Transforms >
      sform, OK, Yes: changed in memory, 'nothing saved'; Edit > Scan > View in mlrVol, Controls >
      Save volume into the session folder: a status-bar warning, nothing written (into ~/Desktop it
      writes); a makeFlat click on the flat: refused; Window > New Window: the new window refuses
      too; Quit: mrLastView.mat's date unchanged.
   3. ANSWERED 2026-12-02 (part 6; "Decisions agreed with the user"): 'gaussian-DoG-CSS' runs
      pRF_DoG_CSS.m, with a sign-preserving power (his sixth answer); levenberg-marquardt in double
      (kept); a read-only window refuses every analysis -- every writer (implemented in general);
      'crossval' ignored with a warning (kept); a spline of data with Inf falls back to linear.
   (Earlier: 3. ANSWERED 2026-12-01 -- spline+NaN -> linear, cubic skip, imagesc grey.)
   4. The GUI tests of session 12 part 1: DONE (2026-12-01 21:36, all pass). Left: their
      click-through ("What session 12 did", last bullet).

00-old. **After his runs of 2026-12-01 (session 12 parts 3 and 4).**
   1. Three MATLAB re-runs, each adding cases (README; mrLoadRet and mrAlign not running,
      `addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation`):
      `mralignfile_check` (initSform / initCodes0 through the Advanced menu's button, 15 more
      str2double texts), `interp_check` (part F), `combinebase_check('<example session>')`
      (parts A2, B2). Then `python tools/reference_manifest.py --update mralignfile interp
      combinebase` and the three suites' tests (`-rs`: read the skip reasons).
   2. DONE 2026-12-01: the GUI tests of session 12 part 1 pass on the work Mac -- the Average and
      crop picker tests at 21:20; the two motion-comp dialog tests, which had pressed 'Set crop
      region' on group Raw (no files on the work Mac; the port's error dialog named the missing
      file), pass at 21:36 on a group with data (2afb496: `_use_group_with_data`). Left: the
      click-through ("What session 12 did", last bullet).
   3. ANSWERED 2026-12-01 (his choices = Claude's recommendations; "Decisions agreed with the
      user"): spline of data with NaN falls back to linear by default; cubic keeps the port's
      zero-weight skip; every auto-scaled image window draws a constant image mid-grey as
      MATLAB's imagesc. Implemented the same afternoon.

0. **mrAlign on the Mac and in MATLAB (session 12 part 2, 2026-12-01).** Status after his runs of
   2026-12-01 morning (part 3 below): steps 1-3 done, the anatomy restored and verified, part 3
   committed; **pending: one re-run of `mralignfile_check` (2 cases), then the click-through (4)**.
   1. DONE 2026-12-01 10:35: the 27 GUI tests of tests/test_gui_align.py pass on the work Mac
      (`cd ~/proj/mrPyTools; source .venv/bin/activate.csh; rehash; python -m pytest -m gui
      tests/test_gui_align.py -rs`).
   2. DONE 2026-12-01 10:36-10:46: the three MATLAB scripts (README "mrAlign validation against
      MATLAB"); their references compared: 119 of 141 agreed at first, and the 22 differences were
      fixed the same morning (part 3) -- mralign 19 of 19, mraligndisplay 41 of 41, mralignfile all
      but 2 that skip until **`mralignfile_check` is run once more** (its initSform / initCodes0
      cases pressed a menu item the .fig does not have -- the script now presses the Advanced
      Alignment Menu's button as MATLAB's users do -- and 15 more str2double texts). Then
      `python tools/reference_manifest.py --update mralign mralignfile mraligndisplay`.
   3. DONE: MATLAB's character size, 7.04 x 15.04 pixels, comes from mraligndisplay_check's record
      (`MATLAB_CHAR_SIZE` in src/mrpytools/align/runner.py; a test pins it).
   4. The click-through. Copies only for anything that writes -- one file per command, `cp -n`
      (see "Commands for the user"; on 2026-12-01 the earlier two-wildcard version of this
      command, split at its line break, overwrote the example session's Anatomy/
      anat01_mr_0050.nii with its .mat; it was restored from his backup; the lines with the real
      paths: HANDOFF.local.md, "Commands with the real paths"):
      ```
      mkdir /tmp/mralign2
      cp -n <example session>/Anatomy/anat01_mr_0050.nii /tmp/mralign2/
      cp -n <example session>/Anatomy/anat01_mr_0050.mat /tmp/mralign2/
      cp -n <example subject>/surfRelax/*_mprage_pp.hdr /tmp/mralign2/
      cp -n <example subject>/surfRelax/*_mprage_pp.img /tmp/mralign2/
      cp -n <example subject>/surfRelax/*_mprage_pp.mat /tmp/mralign2/
      python -m mrpytools.align /tmp/mralign2/*_mprage_pp.img /tmp/mralign2/anat01_mr_0050.nii
      ```
      (title "mrAlign: anat01_mr_0050.nii -> `*_mprage_pp.img`"; `python -m mrpytools.align`
      alone: "mrAlignGUI" and a white square). Controls: the Slice slider (arrow keys 1, trough
      10), Alpha (0.01 / 0.1), the radio buttons (slice direction and slider range), Overlay /
      Transpose / Flip, the fields (Return or Tab), the arrows (click 1, Shift-click 10, Cmd-click
      0.1). Manual Alignment: Set Alignment to Identity, Flip X/Y/Z, Swap XY/YZ/XZ (the fields
      reset to 0), Set sform (three grey 4x4 and an editable srcSform; memory only), Set src to dest
      xform. Compute Alignment: Initialize from Header (qform) (visibly misaligned), Compute Coarse
      Alignment (wait bar, steps drawn, seconds), Compute Alignment (fine: 8-14 s per iteration;
      Stop Computing after a few -> "Keep Computed Xform ?"), Undo Last Alignment, Set / Reset
      Crop Region (the crop selector), Advanced Alignment Menu (modeless, 14 rows; Stop -> "No
      Alignment Computation is running"; its buttons disabled during a run). During a run: Stop
      while "interpolating slices" shows (no iteration runs); close the window in a run's last
      phase (the alignment is kept); Check Alignment's buttons are disabled; Dock > Quit while
      Preferences is open is refused. Check Alignment: Show Mosaic (three images, slider, three
      recompute buttons, OK), Joint Histogram (any key closes it). Talairach: Set Talairach
      Tranform (three views + 'Set Talairach Points': a click moves the red point, setPoint stores
      a yellow one, the currentZ arrows move the axial slice, displayPlane cyan, straighten,
      showPoint; OK **writes** `/tmp/mralign2/*_mprage_pp.mat` and enables Export Talairach;
      Cancel or the dialog's close button saves nothing); load another destination while it is
      open: the tool ends, nothing saved; Load Source while the crop selector is open: the crop is
      not set. File (all **write**: /tmp paths only): Save Alignment (only the sform bytes change;
      reload shows the moved alignment), Save Alignment to File(s), Save Resampled Source /
      Destination, Export Alignment and Import Alignment of it (round trip), Export to
      mrLoadRet-3.1 then Import from mrAlign-4.2 (one voxel off, as MATLAB), Set Base Coordinate
      Frame (`/tmp/mralign2/*_mprage_pp.hdr` and .mat), Write Tif Image; Edit > Preferences (OK
      writes ~/.mrDefaults.mat). The session exports only on a copy
      (`cp -Rc <example session> <session copy>`), mrAlign started in that folder: Export > Export
      to mrLoadRet-4.5 -> "Save alignment to ...?" (the copy's name) -> Yes -> the groups dialog ->
      every scan header gets the
      sform -> "Choose bases to remove" (choose one: afterwards `load('mrLastView.mat')` in MATLAB in
      the copy must work -- README); Talairach > Export Talairach to mrLR4.5 (after a vol2tal).
      `--read-only`: Save Alignment and Set Talairach Tranform refuse in the status bar, before any
      dialog. File > Quit: reopen at the same place and size (MATLAB's mrAlign too); the close
      button saves nothing; closing during a run asks first.
   5. His veto on the calls listed in "What session 12 part 2 did" (last bullet).

1. **The menu round and the dialog gaps' round 1 on the Mac (session 11).** His runs of
   2026-11-30 and their fixes: "Session 11, part 3" above. All six MATLAB scripts are made and
   recorded, and all their tests pass with his files (filemenu_check made again at 14:33,
   mrprint_check at 18:14, its part C, every printed figure, for the first time). The
   GUI tests: his full run after d921b97 gave 155 passed, 4 failed, 1 error, no
   hang; the four were the tests' own assumptions (a real pointer's hover moves; macOS ignoring a
   QMessageBox's title; the example session already holding a base of the scan's name, so newBase
   asks for another name; a synthetic base without curCoords), fixed in 9360da3; after his runs of
   2026-11-30 afternoon his pytest cache lists no failure left (the GUI tests and the morning's
   seven reference entries passed; the last, mrprint's figures, was the test, fixed in 783cb86).
   Left: the click-through. Viewing only (the left flat, group Averages, ROI lV1), one line:
   ```
   python -m mrpytools.gui <example session> --read-only
   ```
   1. ROI > Convert > Convert cortical depth (enabled on a flat or surface base): 'ROI cortical
      depth conversion' (conversionType, referenceDepth, minDepth, depthStep, maxDepth,
      excludeOtherVoxels), then 'Select ROIs to convert cortical depth', lV1. Project through
      depth: lV1 takes the voxels at every depth; ROI > Undo puts it back. Restrict to reference
      depth: only the voxels at the reference depth stay; Undo. On base `*_left_WM`, Restrict
      keeps 986 voxels (MATLAB 963: question (b)). Cancel in the first dialog ends the command.
   2. ROI > Convert > Convert coordinates: 'Select ROIs to convert' (conversionType Convert
      coordinates / Only adopt xform, destinationSpace -- the loaded bases and 'current scan' --,
      a row per ROI with its space): lV1 into 'current scan' -> newROI asks for another name or to
      replace -> the copy in the scan's voxels.
   3. ROI > Show > Set Group: 'Choose ROIs in group' (a checkbox per ROI, all, none, 'begins',
      'contains'): type l + Return in 'begins' -- the ROIs starting with l are ticked and the
      dialog stays open --; OK: only that group is drawn.
   4. File > Base anatomy > Use current scan: 'Choose which frame of 4D file. 0 for mean' -> 1: a
      new current base named after the scan's file (0, the mean of every frame, takes longer).
      File > Base anatomy > Export surface (enabled on a surface base: choose `*_left_WM`): the
      save dialog starts in the session's folder -- **save outside the session**, e.g.
      /tmp/lwm.obj --: a text file of `v` and `f` lines, x mirrored as 256 - x (MATLAB's).
   5. File > ROI > Load from volume directory: the file dialog in the volumeDirectory
      preference's folder (empty: the session's ROIs); choose lV1.mat -> 'Some ROIs are already
      loaded' -> Deal with individually -> newROI's question; Cancel. File > ROI > Import: a note
      that does not wait, then a file dialog for old mrLoadRet ROI files; Cancel.
   6. Edit > Scan > Dicom Info (Cmd-D): 'Dicom parameters', read-only: RepetitionTime 1500,
      EchoTime 22.600000, FlipAngle 65, ... (the scan's dicomInfo, as MATLAB writes it).
   7. Edit > Base Anatomy > Transforms: Paste sform and Copy sform head the submenu (Paste
      first). On anat01_mr_0050 Copy sform, then on `tseries-<date>-<time>` Paste sform: a
      status-bar warning (the pasted matrix implies other voxel sizes, or it is not used until the
      sform code is 1) -- in memory only, not saved. Edit > Base Anatomy > Transforms > sform: the
      4 x 4 grid and sformCode, editable; Cancel.
   8. File > Print...: 'Print figure options' -> OK: a 'Print figure' window -- the flat inside
      its circular mask, white outside (question (e), answered: the masks take the patch's NaN
      outside for black), lV1's smoothed outline with its boxed label, the colour
      bar, the title. Its File menu (in the screen's menu bar while it is in front): Save As...
      /tmp/flat.pdf (vectors) and /tmp/flat.png; Print... (macOS's print dialog; its PDF button
      saves too); Close Window.
   9. Window > New Window: a second window, 30 px down and right, on `*_left_WM` (MATLAB's
      mrOpenWindow: the first anatomy, no analyses, no ROIs). Change its base and scan: the first
      window keeps its own. In the first window start Plots > Calculate Distance (point picking);
      in the second Window > New Window -> 'Another window is in the middle of a command ...' in
      its status bar; Esc in the first ends the picking. The second window's close button closes
      only it (question (a)). Window > New Window again, then File > Quit in the first window: one
      question if anything is unsaved, both close.
   10. Edit > Scan > View in mlrVol (Averages scan 1): 'mlrVol: <file>' (sagittal, coronal, axial)
       and the 'mlrVol coordinates' dialog. Move over the views: X, Y, Z and the value follow.
       Type a Z + Return: the views move and the dialog stays (Esc closes nothing). 'Animate X'
       runs through x (press again to stop). Controls: a Flip button flips at every press
       (MATLAB's first press does nothing), the clip, Display header (a text window). The
       coordinate dialog's close button closes the viewer.
   11. Edit > Scan > Edit Stimfile: "(editStimfile) No stimfiles to load" in the status bar (the
       example session has none).
   Viewing only on the 7T event-related session, one line:
   ```
   python -m mrpytools.gui <7T event-related session> --read-only
   ```
   12. Group Raw, scan 1, Edit > Scan > Edit Stimfile: the 'editStimfile' window (the volume trace,
       every tenth volume numbered, volume 1 in red; the segment traces numbered with the volume
       each trial started in) and the 'Edit Stimfile' dialog. volnum 5: the red line moves; a click
       zooms in twofold, Shift-click out, a double click shows the whole run; Delete volume: the
       later volumes move one back (the axis range kept); Cancel closes both, nothing written.
       Group Concatenation: the dialog's popup lists the ten stimfiles.
   In copies (these save; `cp -Rc <example session> <session copy>`, and the 7T
   copy `<7T copy>` of item 2):
   13. `<session copy>`, Edit > Scan > Transforms > sform: change nothing, OK -> 'Are you sure you want
       to change the sform ...' -> Yes: mrSession.mat saved. Edit > Base Anatomy > Transforms >
       base2scan, OK, Yes: the status bar says the base's change stays in memory until File > Base
       anatomy > Save.
   14. `<session copy>`, Window > New Window; both windows on group Raw, the second on scan 16. In the
       first, Edit > Scan > Delete Scan, scan 1: the second window's scan box reads 15 (the same
       file, renumbered) and it redraws.
   15. `<7T copy>`, Raw scan 1, Edit > Scan > Edit Stimfile: Delete volume, then Save -> the
       question (No preselected) names `Etc/<date>_stim17.mat`, its backup and the file written ->
       Yes: the stimfile rewritten, `<date>_stim17_backup_<backup date>.mat` beside it.
   The dialog gaps' round 1:
   16. In `<session copy>` (since session 12 part 6 a --read-only window refuses the makeFlat click):
       Plots > Interrogate Overlay, makeFlat in
       the interrogator popup, click inside lV1 on the flat: the window 'makeFlat (mrFlatViewer)'
       (the outer surface, the patch in red) and the dialog 'Set parameters for flat patch'
       floating beside the greyed main window; the 3-D window turns with the mouse. Radius 45 +
       Return: the patch shrinks, the name ends in _Rad45.off; x's up arrow: x/y/z snap to the
       surface and the name follows (a short wait cursor); whichSurface Patch: the patch from the
       side, rotate/tilt turn it; patchColoring 'Rostral in red': a top view; 3D Anatomy: slice 127
       with dots; displayROIs with the Inner surface: lV1; close the 3-D window and change a
       popup: it comes back. **End with Cancel** (OK through both dialogs writes a patch into the
       surfRelax folder -- at work the NFS master copy).
   17. `<session copy>`: Analysis > Concatenate Time Series, group Raw, tick projectOutMeanVector (the
       last row), scans 1 and 2; then 'Select source roi(s) from which mean vector will be
       computed' ('Whole scan' first; tick lV1) and 'Select target roi(s) from which mean vector
       will be projected out' (Whole scan): a progress bar, then a new Concatenation scan. In
       group Concatenation, File > Analysis > Load, projectionAnal/projectionAnal.mat: overlays r1,
       r2 and mean_r (cold-hot colours, -1 to 1); Plots > Interrogate Overlay (interrogator
       projectOutMeanVectorPlot), click a voxel: the projection figure in the graph window.
       Cancel in either ROI list ends the command and writes nothing.
   **His answers to questions (a)-(j)** (2026-11-30: "I reviewed all questions and agree with
   your choices"; "Decisions agreed with the user"): kept as the port had them -- (a) a window's
   close button closes only that window; (b) Restrict to reference depth removes only the voxels
   the base shows; (c) positive voxel sizes, the voxel size following a new sform only with code
   1 or 3; (d) Dicom Info's numbers as num2str writes them; (f) Edit Stimfile's redraws show the
   whole run, Save writes only the edited fields; (h) a scan that is a concatenation projected as
   one run; (j) the anatomy makeFlat is given heads its popup. Changed: (e) File > Print's masks
   take a flat's NaN outside for black (`mask_nan` default, `mask_nan=False` / `matlab=True`
   MATLAB's); (i) a concatenation that fails half-way takes out the empty group it made too.
   (g), the graph windows' File menu instead of MATLAB's figure toolbar: enough for now -- he
   named no tool.
2. **GLM_v2 (session 10).** Validated on the Mac on 2026-11-29: the GUI tests and the suite pass,
   and glmv2_check, glmv2plots_check and glmv2tools_check agree with the port ("MATLAB-side
   validation"). Still to do: the click-through below and his questions; optionally
   glmv2plots_check once more (its section N gained 15 num2str probes). The click-through:
   Viewing only, `python -m mrpytools.gui <example session> --read-only`:
   1. ROI menu: Create, Add, Subtract, Combine, Transform, Restrict, ... Transform → expandROI,
      additionalArgs `2,cube` → the ROI list ('All' last, lV1 ticked) → a name (lV1_big): a larger
      ROI; divideROI `2,2,1`, roiSpace Current scan: lV1_001 to lV1_004; `1,disc` grows lV1 in the
      slice plane (MATLAB refuses: documented). The help button shows the function's help.
   2. Plots > Interrogate Overlay, overlay co, then each GLM_v2 interrogator in the popup:
      roiHistogram (click in lV1: "lV1 (602/1572 voxels)"; with ph the x axis runs 0-2π),
      findMaxRoi (a text window), computeTemporalSNR (lV1: "Scan 1: 857 (+/- 10) 92.9 (+/- 30.0)"),
      computeImageSNR (lV1 twice; closing the grey-matter list's window stops it, its Cancel goes
      back to the white-matter list), dummy, roiBaseOverlayPlot (Base `tseries-<date>-<time>` first:
      "ROI anatomy: lV1"; co and ph together: a 2x2 grid whose titles end "[n=...]"; on the flat
      base an error dialog), getMaxRoiHrf ("Wrong type of analysis" with the corAnal).
   3. View > Remove Many Overlays (and Analyses, Base Anatomies): "Select overlays to remove",
      'All' last, the current one ticked; Cancel. Edit > Overlay > Edit Overlay, its 'Set many
      overlays': "Select overlays to modify", the same kind of list.
   In a copy of the 7T event-related session (these save):
   `cp -Rc <7T event-related session> <7T copy>`, then `python -m mrpytools.gui <7T copy>`:
   4. Analysis menu: "GLM analysis (v2)" right after "GLM Analysis". Choose it, group
      Concatenation, design variable location_x_orientation: the dialogs in MATLAB's order (GLM
      parameters, scans, design, statistics; tick "show advanced" for the advanced one, TFCE greyed
      out); in the design dialog the EV names are text fields with +/- rows, and Show Design opens
      two figures -- the experimental design (filled boxes, the legend in its own column right of
      the axes, no light seams between abutting boxes) and the design matrix (column labels turned
      45 degrees below it, no tick numbers, 'Run transitions' dashed). Choosing hrfFslFlobs or
      covCorrection warns "not ported yet" and comes back reset; Cancel goes back one dialog, the
      window's close button ends. OK through: a progress bar with Cancel, then r2, the estimates
      and the P / FDR-adjusted P overlays (saved in the copy's Concatenation folder). Run it again
      and press Cancel during the progress bar: nothing is installed.
   5. glmPlot: Interrogate Overlay, interrogator glmPlot, click a voxel: a 'glmPlot: GLM' window
      (beta and contrast bars, HDR lines with markers and error bars, legends on the right whose
      entries show each line's colour and its markers' colour as drawn) and a '(controls)' dialog.
      'Error bars (voxel)' → 'No error bars' and back; type 2.5 into 'HDR max (voxel)'; click
      inside a shown ROI: a second column; its three error-bar choices; 'Plot the time series...':
      a new window (an ROI's title says how many voxels it averages); untick an EV: the red model
      loses it and its model is subtracted from the black series; close the figure: its dialog
      closes too.
   6. View/Modify Params & Recompute on the GLM analysis: the same dialogs, preset. On the stored
      erAnal: the GLM_v2 dialogs with a deconvolution model; the result replaces the erAnal in the
      view, same name, type deconvAnal (GLM_v2's behaviour).
   7. Analysis > Motion Compensation > Apply MotionComp Transforms: groups MotionComp / Raw /
      MotionComp, motion-compensated scan 1, target scan 1: a progress bar (~20 s), then a new
      MotionComp scan "Full Motion compensation of Raw scan 1: ..." (~500 MB) whose data match
      MotionComp scan 1. Cancel in the motion-compensated list goes back to the group dialog,
      Cancel in the target list back to the motion-compensated list; a list's close button cancels
      the command.
   8. Edit > Overlay > Copy overlay(s)...: 'Choose Scans' (current scan ticked), then 'Choose
      Overlays'; in another group, Edit > Analysis > New Analysis, then Paste Overlay: a scan list
      when the scan counts differ, the overlays named "<name> (from <group>)" and resampled.
   **His questions** (answers change one default or add an option each; docs/differences.md
   has the details):
   - glmPlot's HDR line colours: MATLAB draws each EV's line in the next EV's colour (the black
     baseline takes the first SeriesIndex), while its markers and bars use the EV's own colour
     -- confirmed by his MATLAB run (section F). Kept as MATLAB's (a visible quirk; the legend
     shows both colours). The wave-2 reviewer recommends `consistent_colors=True` as the default
     (line = markers = bars).
   - glmPlot's ROI time series averages every ROI voxel that has an estimate, as MATLAB, not only
     the r2-clipped voxels the column's bars use (the button says "n=6/7"): change?
   - glmPlot's ROI standard error: add MATLAB's commented-out "option 4" (a GLM of the ROI's mean
     time series -- exact under any spatial correlation; option 3 is right only for independent
     voxels)?
   - getMaxRoiHrf's Max Hrf is now in glmPlot's units (the model's peak), so it sits 0.7-3.3%
     above the peak of glmPlot's curve, whose samples each hold one TR of the model and fall off
     the peak (2.2% at TR 1.5 s): acceptable, or match the drawn curve's peak?
   - Saving: a script that computes scans of one analysis with `matlab=True` and others with the
     default merges them under the newer statistics record; refuse that merge too, as a different
     function now is?
   - A `mrpytools check-session` check for scans MATLAB's Apply MotionComp Transforms made from
     within-scan motion compensations (they carry another scan's sform -- misplaced by 5.4 mm in
     the test; the port gives the motion-compensated scan's)?
3. The example data. Done 2026-11-27: the Averages corAnal is MATLAB's again (restored from his
   backup), as the MATLAB check scripts that load it expect. Still open, on the work Mac:
   - **Do not delete** the 7T subject's `surfRelax/*_left_WM_Flat_106_27_84_Rad75.off` (an
     earlier note here called it a stray):
     tests/test_flatmesh.py and test_makeflat.py compare mrPyTools with it as MATLAB's patch, but
     it was rewritten on 2026-11-24 23:54, after those tests were committed, and its
     `#parent_surface` line names a sandbox scratch path (/tmp/fx/...; HANDOFF.local.md): an
     agent's mrFlatMesh run wrote over MATLAB's file (before the data guard existed). Restore
     MATLAB's from the NFS master copy, on the Mac (three commands -- `set FS`, `ls -l`, one
     `rsync -a` --: HANDOFF.local.md, "FreeSurfer subjects"), and run tests/test_flatmesh.py and
     tests/test_makeflat.py. If the NFS copy does not exist, the patch was never MATLAB's: then
     "the 20 MATLAB-made patches" (docs/differences.md, the validation record) are 19, and the two
     tests need another reference.
   - A 0-byte `*_left_WM_Flat_68_91_124_Rad205.off` (2026-11-22) in a doubled subject folder
     inside the example subject's folder (an agent's path mistake; no test uses it; the path:
     HANDOFF.local.md) can be deleted with that folder.
4. **The GUI check (sessions 8 and 9).** The GUI tests pass on the work Mac: all 97 of
   tests/test_gui.py on 2026-11-28 (the 25 of session 9 -- the scene renderer under the main
   window's 3-D views, real mouse events on its canvases, the plugin panel, the registry-built File
   menus -- included), and the whole suite but the section-E test fixed since (the expected
   counts: "Running the tests"). If a 3-D view stays blank all the same -- a surface, the multi-axis
   3-D panel, a viewer, the 3D Viewer, an import preview; vispy logs an OpenGL error -- start the
   window with (one line)
   ```
   env MRPY_SCENE_MESH=vispy python -m mrpytools.gui <example session> --read-only
   ```
   every mesh is then drawn with vispy's own MeshVisual (the same pictures, slower
   recolours: ~24 MB uploaded per overlay change on a hemisphere instead of ~2 MB); tell Claude
   (gui/sceneview.py, "the safety valve"). Notes from the session-8 run: vispy's
   QMouseEvent.pos() deprecation warnings are filtered in pyproject.toml; 33 warnings in
   tests/test_nifti.py + test_combine.py against 13 in the sandbox, not looked at yet.
   **Still to do: the check by hand** -- open the window and try each item yourself; the tests
   cannot judge whether a plot looks right or a dialog makes sense. Window for viewing (it opens on
   the left flat, group Averages, ROI lV1), one line:
   ```
   python -m mrpytools.gui <example session> --read-only
   ```
   for the items that save, a copy of the real folder (`cp -Rc <example session> <session copy>`
   -- of the folder itself, not of the symlink to it (HANDOFF.local.md), which cp would copy as a
   link), then `python -m mrpytools.gui <session copy>`. The surface
   and flat bases name the NFS surfRelax folder (their coordMap.path): at work they read the
   surfaces from there; elsewhere a viewer asks for the folder: the example subject's local
   surfRelax folder (`$MRPY_TEST_SURFRELAX`). An error opens a dialog whose
   Details hold the traceback (also in ~/Library/Logs/mrpytools/mrpytools.log).
   Session 8, viewing only:
   1. Plots > Mean Time Series > Current ROI, Current Scan: window "Mean timeseries, group
      Averages". Plots > Mean Fourier Amp > Current ROI, Current Scan: title with Signal / Noise /
      SNR, a red circle at the stimulus frequency.
   2. Plots > Calculate Distance > Calculate Distance (segments): click 2-3 points on the flat,
      double-click the last: a dialog with the distances in mm (Esc cancels).
   3. Plots > Display EPI Images: a dialog and an image window; step slice and frame, tick
      displayAllSlices (a montage), Animate over frames (press again to stop).
   4. Plots > Flat Viewer: a 3-D window (the folded surface, the patch marked) and a dialog; drag to
      rotate. Then Base popup `*_left_WM` and Plots > Surface Viewer.
   5. Plots > 3D Viewer: lV1 and the voxels of the co overlay inside its clip, in 3-D, with a
      dialog; try Alpha 0.5, roiDisplay Opaque, then rotate (the base slices and ROI lines stay).
   6. Plots > Interrogate Overlay, interrogator searchForVoxel (the field at the bottom right), click
      the image: "Look for voxel"; OK jumps to the volume base and marks the voxel with a dot.
   7. Overlays > Combine/Transform Overlays: coherenceToP with additionalArgs empty, OK: a warning
      and the dialog back with 150.6 filled in; OK, pick co: overlay coherenceToP(co,150.6).
   8. File > Base anatomy > Import surface, `*_left_WM.off` from the surfRelax folder: the dialog
      beside a 3-D preview that follows its choices; Cancel. Same for Import flat.
   9. Edit > Select Plugins: Default and GLM_v2 built in, mlrAnatomy a ticked checkbox (ported in
      session 9), his other MATLAB plugins "not ported"; Cancel.
   In the copy (these save):
   10. Plots > Spike detection, include 1, OK: a progress bar, then a "Spike Detector" figure (four
       panels, a colour bar) and a small dialog; the arrow keys step through the spikes.
   11. Edit > Scan > Copy scan(s)..., Paste Scan (a scan is added), Delete Scan.
   12. File > Export > Overlay to /tmp/co.nii, then File > Import > Overlay of it (a new overlay);
       File > Export > Export Images (writes <session>/Images, shows the montage).
   13. Base `*_left_WM`, interrogator makeFlat, click the cortex, flattenMethod conformal: a
       progress bar, then a new flat base. Its patch file is written into the base's surfRelax
       folder -- at work the NFS master copy, elsewhere the local copy the tests use: delete the
       new `*_conformal.off` afterwards (or skip this item).
   Optional: Motion Correction Matrices on the 7T session's MotionComp group (three panels);
   Import FreeSurfer subject... (the 7T subject's folder); the session guard (the copy
   open in MATLAB and in mrPyTools: New Group in MATLAB, then New Group in mrPyTools -> a question
   naming MATLAB's group; Cancel -> a status-bar warning; Cmd-Q -> the quit question).
   Session 9 (his ~/.mrDefaults.mat selects mlrAnatomy, so the window loads it at start), viewing
   only:
   14. A column right of the image, about a quarter of the window: the Multiple base display panel
       in its top half (etched border, no title): popup `*_left_WM`, MultiDisplay off, Contours
       ticked, the Alpha slider at the right with 1 in the box, Overlay none, Overlay Alpha; no
       plane rows; nothing clipped. Resize: the column keeps a quarter and narrows to ~200 px
       before the window stops shrinking. With Plots > Interrogate Overlay on, moving over the
       image does not widen the window.
   15. View menu: a separator after Remove All Overlays, then Multiple base display (checked):
       unchecking it hides the column and the image widens; check it again.
   16. Base `*_right_WM`; in the panel choose `*_left_WM` and tick MultiDisplay: the left
       hemisphere is drawn too. Drag its Alpha slider and release: translucent on release, the box
       shows the value; with the slider focused the arrow keys step by 0.1, a click in the trough
       by 0.25; typing 2 puts the old value back. Overlay red, then its Overlay Alpha. The colour
       bar is the current surface's.
   17. The surface: hovering fills the readout without lag; dragging turns it and on release
       Rotate/Tilt follow; a drag that ends near its start turns too (no click, no snap back at the
       next slider move); the Rotate/Tilt sliders turn it without a redraw; changing an overlay's
       Max recolours at once; with Interrogate Overlay on the surface does not turn and a click
       runs the interrogator. Tilts beyond 90 now show the brain as MATLAB does.
   18. ROIs on the surface look like MATLAB's: a translucent patch on the faces inside the ROI (no
       halo around it). ROI > Add > Polygon on the surface: clicks add white dots and paths drawn on
       top; a drag turns without adding a vertex; a double click adds one; Esc clears.
   19. The tseries volume: the left hemisphere's contours on the slice (pink WM, blue GM; the
       panel's Contours box, with `*_left_WM` chosen, shows and hides them). Multi: the
       contours on the 2-D panels; readout and clicks in all three panels. 3D: the panel turns
       with the mouse; a multiDisplayed surface is drawn with the slices.
   20. File > Base anatomy: Load, Load from volume directory, Use current scan (grey), --, Export
       surface (grey), --, Import flat, Import surface, Import FreeSurfer subject..., --, Make plane,
       --, Save, Save As.... File > ROI: Load, Load from volume directory (grey), --, Import (grey),
       Import Freesurfer Label, --, Save selected ROI(s), Save Many, Save All.
   21. Make plane (one volume base, the tseries: no dialog): a new current base
       `tseries-<date>-<time>Plane`. Choose it in the panel: the Rotate around and Center rows (X,
       0.0). Click Y: only Y selected, "0" in the box. A click in the rotate slider's trough: 15.0;
       pressing on the thumb without dragging changes nothing; typing 30 + Return turns the plane;
       Center 10 shifts it; choosing another base hides the rows.
   22. File > ROI > Import Freesurfer Label, `<example subject>/label/lh.V1_exvivo.label`,
       then the left GM surface of the example subject's surfRelax folder: a new ROI lh.V1_exvivo on the left
       hemisphere (9,786 voxels; it is not saved unless you save ROIs).
   23. Start ROI > Add > Rectangle, then click MultiDisplay: the tool ends (as for any command).
   24. Optional (one line) -- looks the same, slower recolours:
       ```
       env MRPY_SCENE_MESH=vispy python -m mrpytools.gui <example session> --read-only
       ```
   In the copy (these save): 25. Uncheck View > Multiple base display, quit, reopen the copy: the
   panel comes back hidden, the item unchecked. 26. File > Import > Group, choose a session,
   Cancel: the panel and its View item are still there.
5. **His existing data**: `mrpytools check-session <session>` on sessions with flats imported
   through MATLAB's File > Import flat (affected bases: `mrpytools fix-base-origin
   Anatomy/<flat>.img`, then load `<flat>_originFixed`) and on sessions where MATLAB's Delete Scan
   was used (auxParams shift: reported, not fixed automatically).
6. Optional, his call: tell the mrTools maintainers about the MATLAB errors in docs/differences.md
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
- **Done 2026-11-29 on the work Mac** (R2025b Update 7, mrTools 987169c094): glmv2_check and
  glmv2plots_check, recorded in the manifest. glmv2: everything agrees -- glmAnalysis end to end
  (30 tests: the 12 box configurations, the ROI runs, and since then the same runs forced into
  three slice blocks and three ROI batches), the core functions, the dialogs' params (3 tests,
  after two test-side fixes: MATLAB's ROI state per case, Recompute's stored stimDuration default)
  and glmPlot (13 tests) once the port followed what section F recorded: the bars' x limits are
  MATLAB's automatic ones (tick-aligned, they depend on the column's width: a one-constant model
  of MATLAB's tick spacing, fitted at section F's window size); plotStims widens the y limits
  one side after the other (the top by 24%); R2025b reads markers back as 'square'/'diamond';
  the HDR line colours are shifted as modelled (each EV's line in the next EV's colour, its
  markers in its own); getEstimates of an ROI with no voxel in the clip does not error (the
  column keeps the voxel's title); `legendString(h>0)` (glmPlot.m:560) does not error but picks
  no EV on graphics handles, so MATLAB's time-series legend and checkboxes have no EV (`matlab=
  True` reproduces it; Show Design's identical line, getGlmEVParamsGUI.m:388, presumably the
  same: the port names the EVs, docs/differences.md). glmv2plots: the numbers agree; the
  failures were the test (loadScan's command-window lines in MATLAB's text), the recording
  (R2025b's Visible is an OnOffSwitchState object, which the MAT reader cannot decode: the script
  now saves char(...)) and one port bug -- mlab.num2str padded a column for a minus sign that
  MATLAB's int2str does not ('-24 -121  -77'; it also renamed eventRelatedGlm's contrast
  overlays: 'c 1 -1' now, as MATLAB, was 'c 1  -1').
- glmv2plots_check made again on 2026-11-29 (09:59, recorded): the Visible fix works; its
  section N (num2str of 33 probes) showed the two num2str rules above, fixed.
- glmv2tools_check made on 2026-11-29 (11:25, his third try, recorded in e6a0ad0: the mrErrorDlg
  stand-in let it finish): everything agrees but one documented difference -- quoted text in ROI >
  Transform's arguments fails in MATLAB (str2num gives [] for text, parseArguments quotes it
  again); the port passes the text, and the test skips that case.
- roimenu_check made on 2026-11-29 (21:34, his run, recorded in the manifest): its 6 tests pass
  -- ROI > Convert (26 conversions, the dialogs), convertROI and Set Group agree with MATLAB.
- **Done 2026-11-30 morning on the work Mac** (R2025b Update 7, mrTools 987169c094, mrPyTools
  f6a8a53; recorded in the manifest): mrprint_check (its parts A and B pass, 4 tests; part C, every mrPrint figure, never ran in
  MATLAB -- found later that day, made again at 18:14 below), mlrvol_check,
  flatviewer_check, editstimfile_check -- their failures fixed in 226e081, all pass now: MATLAB
  R2025a+ draws default-coloured lines in the 'gem' palette ([0.066 0.443 0.745], [0.866 0.329
  0], ...: the car trigger line; getMaxRoiHrf's two lines confirm it) -- mlab.COLOR_ORDER, one
  place for every port site; R2025b draws editStimfile's figure at 559 x 481 whatever its saved
  position says; the automatic y limits allow 4 intervals in the two-row figure and 1 in the
  seven-row one (one interval: the data's own range); mlrVol's second row, after
  displayInterpolated and setToIdentity, was redrawn outside the figure the script harvests (the
  overlays match the port pixel for pixel); MATLAB's adjustAlignment works on its {} (no
  error); flatviewer: with YDir 'reverse' MATLAB reports camera up [0 -1 0] for the picture the
  port draws -- the view-state model agrees with MATLAB at every recorded step.
- **Done 2026-11-30 afternoon** (mrPyTools cd97c89; recorded in the manifest): filemenu_check and
  projection_check, after cd97c89 replaced `fopen('all')` (an error since R2025a) with
  openedFiles. Four failures, fixed in 765e537: projection's warped case (MATLAB's warpAffine3
  moves an edge point in by 1e-8 -- now reproduced, the data agree to the bit) and its legend's
  trailing blank; filemenu's pixdim(6:8) (the test session's own) and two dicomInfo cases that
  read scan 2's leftover auxParam in MATLAB (the script clears it now). filemenu's part A was
  skipped: MATLAB's readdicomheader failed on the dump's CRLF line (now a crash case; the dump is
  also read line by line).
- **Done 2026-11-30, 14:33** (mrPyTools 4531e74, recorded): filemenu_check made again -- all 12
  tests pass, part A whole and line by line, the three crash dumps, 'none' and the blank-dump
  case included (details: "Session 11, part 3").
- **Done 2026-11-30, 18:14** (recorded): mrprint_check made again, after its part C (every
  mrPrint figure and dialog) had never run -- part B deletes its view, the only one, and
  deleteView then clears MLR, so part C's mrOpenWindow from the temporary folder found no
  session (its tests skipped with "Dot indexing ...", which the morning's report missed). The
  script makes MLR again from the session first and records each part's error stack. All 7
  tests pass: every printed image equals MATLAB's to 3.3e-16 (details: "Session 11, part 3").
  Nothing of session 11 is left to run in MATLAB.
- **Optionally**, with mrLoadRet not running, after `addpath(genpath('~/proj/mrTools')); addpath
  ~/proj/mrPyTools/validation`: `glmv2plots_check('<example session>',
  '<7T event-related session>')` once more
  (section N gained 15 probes: large whole numbers in arrays, non-integer arrays with Inf), then
  `--update glmv2plots` and tests/test_glmv2plots_reference.py tests/test_mlab.py.
- Done 2026-11-28 on the work Mac (R2025b Update 7, mrTools 987169c094): anatomy_check (the
  mlrAnatomy port; `anatomy_check('<example session>',
  '<example subject>/surfRelax')`), recorded in the manifest. All 56 contour sets
  agree bit for bit (numpy's solve gives MATLAB's mldivide here; the tests would still compare the
  geometry within 1e-9 and the chaining on MATLAB's own points if a platform differed); section E
  showed that a uicontrol writes a number given as its String with '%g', not num2str's text as
  the panel model assumed, and that num2str keeps at most 16 significant digits: both fixed, all
  11 tests pass.
- Done 2026-11-27 on the work Mac (R2025b Update 7, mrTools 987169c094): plots_check, spikes_check,
  combine_check, export_check, render3d_check, recorded in the manifest. The first comparison
  failed in 5 tests, none a port error in the numbers: a multi-line title MATLAB returns as a
  cell of lines; imwrite's Orientation tag and SHORT StripByteCounts (io/tiff.py now writes
  imwrite's file byte for byte); MATLAB's montage resizing to the screen since R2018b (kept at
  full resolution here, documented); betainc refusing NaN (reproduced). All 8 present suites now
  compare and pass with --require-reference.
- Missing: phase0 and motion (made and compared in earlier sessions, on another computer; the
  files are not on the work Mac -- if a computer has them, `--update phase0 motion`; motion's
  comparison of 2026-11-21 predates warpAffine3's edge move of 765e537, so compare it again);
  phase4 and
  phase5 (never run). phase0 first needs, in the venv, one line:
  `mrpytools roundtrip <example session> /tmp/mrpy_phase0_copy` (the folder phase0_check reads);
  phase4 runs twice (README.md).
- Optionally re-run phase1, phase2 and glm so the manifest records the mrTools commit.
- Load files written by mrPyTools in mrLoadRet (never checked for analyses): corAnal.mat,
  erAnal.mat, glmAnal.mat, GLM_v2's glmAnalStats/<name>.mat (with glmPlot on it) and a Recompute's
  deconvAnal, Combine/Transform overlays (they carry params.mrpytoolsStatistics), a
  saved surface base, makeFlat flats (`_conformal` / `_distance`), the exported NIfTIs, a plane
  base (Make plane) saved with File > Base anatomy > Save, and mrLastView.mat's viewSettings.panels
  (MATLAB's mrOpenWindow should hide a panel mrPyTools saved hidden); since session 11 also a
  stimfile saved by Edit Stimfile (MATLAB's editStimfile and getStimvol on it), an image saved
  from View in mlrVol (with its .mat), ROIs made by ROI > Convert and File > ROI > Import, and
  mrSession.mat after the Transforms dialogs.

### Development candidates (roughly in the order they'd pay off)

0. **pRF (v2): more speed, then model comparison** (session 13's review ranked these after what
   it did). Speed: a batched Jacobian for 'levenberg-marquardt' (its n+1 finite-difference
   evaluations as one matrix product through the lean objective: 1.7-2.3x on LM, measured on a
   prototype); a two-pass workflow (prefitOnly, then the nonlinear fit only for voxels above a
   prefit-r2 threshold: 2.5-5x when 20-40 % are kept; the others keep the prefit's values);
   voxel-lockstep batching of the optimizers (each voxel keeps its exact sequence of points, the
   evaluations of B voxels grouped into one product: ~3x more, an estimate; 1-2 weeks, rewrites
   fminsearch/fminsearchbnd/lsqnonlin's control flow); opt-in switches that change numbers, recorded
   in the analysis params (a 2x down-sampled stimulus 2.3x with ~0.05 deg shifts; looser
   nelder-mead tolerances 1.4-2.1x); a switch for the zero-pixel pruning alone (bit-identical
   nelder-mead ends with an aperture at 1.5-2.2x instead of 2.4-3.5x). Whole-brain estimates on
   his Mac after session 13 (20 workers ~9x one; synthetic voxels, a third good / weak / noise):
   gaussian nelder-mead ~10 ms/voxel before (500k voxels ~1.5 h), about half to a third with the
   lean objective -- his re-run of tools/prf_bench.py (Open items 0000) gives the real figure;
   divNorm stays hours. **Model comparison across rfTypes** (his eventual goal, 2026-12-03): the
   fits save r2 per voxel; with the series length and each model's free parameters (plus the
   scale and offset) that gives AIC/BIC under Gaussian residuals -- but the concatenation's
   detrending and high-pass filter remove degrees of freedom and the residuals are
   autocorrelated, so AIC/BIC would be overconfident; cross-validation across runs (fit on some
   runs, r2 on the left-out ones: pRFGUI's crossval, which MATLAB uses only in the cluster split
   runner) is the more robust route. **Proposal written 2026-12-04 at his request:
   notes/08_prf_model_comparison.md** (cross-validated prediction across runs as the primary
   criterion -- 4 balanced folds, cvR2 with the training amplitude, the HRF chosen on training
   data, per-run sign-flip tests within a subject and random effects across subjects --, a
   model-recovery simulation with his stimulus first, whitened AICc/BIC and random-effects BMS as
   cross-checks; five decisions for him at its end). **Session 14 part 5**: his decisions taken,
   crossval.py and the V1 truths built; divNorm with the library has poles (notes/08's last
   section) -- the simulation follows his choice of divNorm (Open items 0000a). Since session 14 'gaussian' and 'gaussian-elliptical'
   are an exactly nested pair (R = 1 is 'gaussian' bit for bit): the natural first comparison --
   and Silson et al.'s own (their correction compared variance explained, t(11) = 2.10) --; the
   simulation tool's circles give the null distribution of the elliptical model's gain for a
   stimulus. Elliptical follow-ups: rewrite the AFNI paragraph from his run (Open items 0000 (a));
   optionally restart nelder-mead-bnd when it ends on sigmaRatio's bound (halves the weak-ellipse
   collapses for ~25 % more evaluations); a MATLAB model file (pRF_elliptical.m) only if he wants
   MATLAB's pRFPlot/Continue to read these analyses (it would need his gru pRFFit's prfModel).
   HRF-library follow-ups (session 14 part 3): skip the re-check below an r2 (it refits noise
   voxels for nothing); for models that convolve after their nonlinearity each (grid point, HRF)
   response is a linear map of the grid point's drive -- using it would shrink the joint prefit
   ~10x (memory and the per-voxel choice: 19.6 -> ~3 ms at 1,244 frames), a driver change; the GUI
   process keeps the 0.76 GB joint prefit during the fits (could be released after the workers'
   files are written); the workers could return optim_info (refit counts) and per-voxel times;
   pRFFit's getModelResponse could take an arbitrary kernel (the simulation tool swaps a library
   kernel temporarily for its SPM truths).
1. **The rest of the dialog gaps** -- ROUND 2 DONE in session 12 (cubic/spline, the Average and
   Motion Compensation dialogs with the crop picker, Combine's baseSpace/exportToNewGroup; see
   "What session 12 did"); what is left of it: Apply MotionComp's frame-by-frame output write, the
   interp_check / combinebase_check results. The text below is the pre-session-12 list, kept for
   its details (his decision of 2026-11-29: "after the menu items"; round 1
   -- Concatenate's projectOutMeanVector and makeFlat's 3-D viewer -- done in session 11 part 2):
   options inside ported dialogs that are refused or typed instead of drawn (docs/differences.md
   rows say where each stops). Analysis > Motion Compensation: the 'cubic' and 'spline' warps
   (NotImplementedError now; MATLAB's interpn) and motionCompGUI's crop region drawn on the image
   (six typed numbers now) -- the dedicated figure GUIs of Average and Motion Compensation
   (averageTSeriesGUI, motionCompGUI's per-scan table; mrTools 987169c094 has no
   concatTSeriesGUI) could come with it; Combine/Transform Overlays' baseSpace and
   exportToNewGroup (flat maps: resample to the flat's base space, combine, project back or export
   to a new group; the checkboxes are disabled now). Left out by his decision: Concatenate's tSense
   notch from the GUI. A check script where MATLAB can make references (motion_check's suite is
   missing on the work Mac: re-make it then), and the usual implement / review / fix loop. Small
   ones that fit in: 'cubic' / 'spline' interpolation for Export, importOverlay and mlrVol
   (render/imgproc.py interp3 has nearest and linear).
2. GLM_v2's later steps (his "core first" decision; each a dialog option that now warns "not
   ported yet"): correlated-noise correction (covCorrection: GLS with the noise model the
   effective degrees of freedom already build), spatial smoothing, saturation (nonLinearity)
   correction, bootstrap tests and intervals, TFCE, hrfFslFlobs (needs FSL's basis files);
   permutation tests error in MATLAB itself (computeRandP undefined). Also: the statistics record
   per scan (scanParams) rather than per analysis, so that a merge keeps each scan's; the
   remaining plain lists that MATLAB asks with selectInList (grep select_from_list); moving the
   ROI menu's other items (Combine, Restrict, Undo, Remove, Find Current ROI) into the /ROI
   registry section (notes/05's rule); Cancel and background running for the motion compensation
   commands (Apply MotionComp Transforms' temporary-file pattern).
3. DONE (session 12 part 5): pRFv2 -- his choice of the three. Left of it: his MATLAB runs and decisions (Open items 00).
   (Old note:) pRF as a plugin. His MATLAB has pRF, pRFNext and pRFv2: ask which. Agree the validation rule
   for non-deterministic fits first (notes/07).
4. FreeSurfer's mris_flatten as a fourth flattening method (one registration in
   flatmesh/methods.py; FreeSurfer is installed on the work Mac).
5. Clean-ups (the session-8 and session-9 agents' list, revised by the second design review,
   notes/09). **At the start of the surface / flat-map work** (both reviewers): one helper for the
   overlay colour-range rules (render/overlay.py and plot/render3d.py duplicate them), one
   flat-geometry helper (three copies: render/base.py 'nearest', render/basespace.py
   `_flat_coords` and roi/draw.py `_flat_mask_space`, 'bilinear'), io/flat.py's numerics (Delaunay,
   griddata, the matlabPyrTools filters, which plot/mrprint.py and analysis/makeflat.py import from
   io) and plot/viewers.py's flat-making numerics into flatmesh/, the surface test fixtures (four
   test modules) into one tests/ helper. DONE in session 21: select_scans out of plot/plots.py
   (core/selectinlist.py), brighten into mlab, the num2str / round / colon / nanmean / sprintf_f /
   isempty copies, paramsinfo's 'enable=0' (it was done long before). Left: eventRelated's and the
   GLM's scan lists are plain lists ('1: description', every scan ticked, no 'All') where MATLAB
   calls selectInList(view,'scans') -- route them through select_in_list as session 21 did for
   Concatenate and Time Series Statistics; the 26 `_num` value converters (17 behaviours) onto one
   `mlab.num` when their modules are next touched (tests/test_mlab_rule.py lists them); the
   io -> core edges (38 of the 57 allowed upward imports: core/mlrutil.py's file-name helpers and
   MatlabError below io would remove 11); gui/paramsdialog.py ignores a checkbox's 'editable'; a `close_if_last` option for
   delete_view; `mrpytools check-session` could report scans whose frame period differs from their
   file's header (what MATLAB's importTSeries left behind); Export for Analysis writes MAT v7
   where MATLAB writes v7.3 (an HDF5 writer needs h5py, a compiled package: his decision); the 20
   warnings the work Mac shows in tests/test_nifti.py + test_combine.py beyond the sandbox's 13
   (numpy 2.5 / macOS libm; not looked at: `python -m pytest tests/test_nifti.py
   tests/test_combine.py -q -W ignore::UserWarning` lists them).
   From session 9: the main window's own sliders (Scan, Slice, Gamma, Rotate, Tilt, Min/Max,
   Alpha) still jump to a click in the trough on macOS where MATLAB steps -- the panel's
   PanelSliderStyle (gui/paneldock.py) could serve them, his call; a multiDisplay surface's overlay
   is recomputed at every slice step of the multi-axis view (~22 ms: an overlay memo keyed on the
   clamped slice would make a step ~37 ms); with the panel shown at the default 1180 px width
   long Base/Magnet readouts are cut until the window is widened (a wider default?); ROI patches
   for type-3 (mlrLife) surfaces, as MATLAB, none.
6. notes/07 open points: view_get's overhead and the clip min/max computed twice; renderer stages
   before any GPU work; an import-direction (layering) test; colormaps in the registry; an
   overlay-level Merge guard; viewGet's reads of GUI widget state (gui_state) moved onto the view.
7. Phase 7 polish (PLAN.md §4).
8. mrAlign follow-ups (after his Mac/MATLAB runs, Open items 0): what the three reference files
   show (the guessed MATLAB behaviours); speed of the fine alignment (8-14 s per iteration on the
   real pair in the sandbox: a dedicated trilinear interpolation would save ~1.5 s, the intensity
   correction's convolutions another chunk); MATLAB_CHAR_SIZE once measured; MATLAB's mutual-
   information registration is not ported (unreachable in MATLAB: no menu item, 'not yet
   implemented'); robust_mest could share est_motion3's block solver; two copies of estFilIntGrad
   (analysis/registration.py, align/numerics.py: 4e-16 apart) could become one.

## How we work (validated in sessions 7 to 11)

- **Fable sub-agents implement, independent Fable reviews check, the main session integrates.**
  The user asked for Claude Fable (the Agent tool's `model: "fable"`) wherever possible; if that
  model is not offered, use the strongest available and say so. Session 8's loop: two implementation agents per wave on disjoint files (general-purpose,
  `model: "fable"`; 35-65 min, 500-800k tokens each), then a read-only review per step (`Plan`
  type, `model: "fable"`, given the MATLAB files; 15-30 min), then fixer agents per file area.
  Every review found real problems (10-23 findings each, including data-safety bugs and two
  statistics errors); reviewers sometimes misdiagnose, so fixers verify each finding first.
  Session 9 ran the same loop with a Qt-free wave, then the GUI wave, reviews running in parallel
  with the next implementation (read-only, told which methods another agent is editing), and a
  checkpoint commit after each step that passed the whole suite. For a GUI review, give the
  reviewer the files as they were before (git show into a scratch folder: agents cannot run git)
  and the diff.
  Session 10 (GLM_v2): wave 1 Qt-free (4 implementers, 4 reviews, 4 fixers), wave 2 the driver,
  glmPlot and the figure/GUI pieces (3, 3, 3). Decisions a review raises that change what a
  scientist reads go to the user with a recommendation (AskUserQuestion; he answered the four
  statistics questions at once); smaller ones the main session decides and records here as
  "open to his veto". Fixers sometimes go beyond the brief (session 10: one ported GLM_v2's
  Copy/Paste Overlay, another moved a legend): their reports say so, and the main session checks
  that part against MATLAB before committing.
  Session 11 (the menu round): three waves of two implementers on disjoint features, each wave's
  two reviews started as soon as its implementers finished (one review per feature, given the
  MATLAB files and the port's files), two fixers, then the whole suite and a commit; the next
  wave's implementers ran while the previous wave was reviewed. Shared GUI files
  (gui/mainwindow.py, gui/paramsdialog.py, tests/test_gui.py) were split by region in the briefs.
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
  the drivers and makeFlat save by default); ad-hoc scripts and their files go into the agent's
  own TMPDIR, never the repository (session 11 found a stray tiny_stim01.mat in its root);
  ~3.9 GB RAM shared by all agents; Python 3.10.
- **Validate against MATLAB's own output first**: a stored analysis or file in an example session
  is a complete reference. Otherwise a check script that calls mrTools' own functions and saves
  `validation/reference_<suite>.mat` with `save(f,'ref','-v7')` and `ref.meta =
  referenceMeta(mfilename, {args})`, never one that runs an analysis driver (which would write into
  the session); register the suite in tests/_reference.py and README.md.
- **The GUI cannot run in the sandbox.** GUI work ends with the user's `python -m pytest -m gui
  tests/test_gui.py -rs` plus a click-through list. The GUI test fixture fails a test whose
  callbacks raised. What can run here since session 9: vispy rendering (tools/sandbox_gl, "Claude
  sandbox notes") -- a scene renderer change can be checked pixel for pixel and upload for upload
  -- and the logic of Qt code through a fake PySide6; neither proves real Qt behaviour (events,
  focus, styles, layouts), so GUI tests still have to run on the Mac.
- **"Done" includes the GUI entry point**: say how a feature is reached in the window, or that it
  is API-only.
- **Commands for the user** (shell lines he pastes into tcsh): each must be harmless if it is cut
  at any space or line break -- one source per `cp` / `rsync` / `mv`, the destination last, `cp
  -n` (never overwrite), no wildcard that can expand to two files of the same folder, never a
  command wrapped over two lines in a message or this file, no `rm -rf` on a path that a cut could
  shorten; copies into a NEW folder (`mkdir` without -p). Why: on 2026-12-01 Claude's
  `cp <example session>/.../anat01_mr_0050.* <example subject>/.../*_mprage_pp.* /tmp/mralign/`
  was split after its first wildcard (this file printed it on two lines), which ran `cp
  anat01_mr_0050.mat anat01_mr_0050.nii` in his example session (restored from his backup).
  The data's folders appear in this file's commands as placeholders ("Start here", step 3): put
  in the real path (HANDOFF.local.md) before giving him a command -- never a placeholder (in
  tcsh, `<` and `>` redirect).
- Every deviation from MATLAB goes into docs/differences.md.
- The package uses numpy only (its own MAT-file layer, griddata, sparse solvers, Dijkstra, special
  functions): scipy is a compiled package the sandbox cannot get. Tests use scipy for a few
  cross-checks when installed. Ask the user before adding a compiled dependency.

## Decisions agreed with the user (don't re-ask)

- Python + PySide6 desktop app; vispy for 2-D slices and surfaces (no PyVista).
- Read **and write** mrTools session directories so MATLAB keeps working on them.
- Scope is set session by session; GLM_v2's core is ported (session 10), every menu item
  (session 11); the dialog gaps are next (his decision), pRF the next big candidate.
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
- The mlrAnatomy port (2026-11-28, his answers): the fascicle controls are not ported (only
  PluginAlt/mlrLife makes fascicle bases); File > ROI > Import Freesurfer Label runs mrUtilities'
  mlrImportFreesurferLabel (MATLAB's plugin item only prints 'Not yet implemented'); **one 3-D
  renderer**: the main window's 3-D views draw scenes (gui/mainscene.py) with gui/sceneview.py,
  as the viewers and the 3D Viewer do; the panel is docked on the right of the main window as
  MATLAB's, toggled by its View menu item, built on a Qt-free model of mlrAdjustGUI's panels
  (core/panels.py).
- Main-session calls of session 9 under the bug policy, open to his veto (docs/differences.md):
  the current base's colour bar where MATLAB leaves the last multiDisplay base's
  (`matlab_colorbar=True`); refreshMLRDisplay.m:1073's GM contours only with WM contours kept
  (`gm_requires_wm=False`); ROIs on surfaces drawn as MATLAB's patches (no halo); the multi-axis
  3-D panel's true proportions and pixel-centred slice textures (invisible on his data); MATLAB's
  slider trough semantics for the panel's sliders (not yet the main window's); the Base anatomy
  imports, Make plane and Import Freesurfer Label disabled while an analysis computes, like every
  registry command.
- The GLM_v2 port (2026-11-28, his answers): **"core first"** -- glmAnalysis with its dialogs,
  every design option, hrfDoubleGamma / hrfBoxcar / hrfDeconvolution, OLS, contrasts with T and F
  tests, FDR/FWE, the overlays, glmPlot, Recompute; later: covCorrection/GLS, spatial smoothing,
  nonLinearity correction, bootstrap, TFCE, hrfFslFlobs. **Both Analysis menu items**: "GLM
  Analysis" (eventRelatedGlm) and "GLM analysis (v2)" (MATLAB with GLM_v2 relabels glmMenuItem, so
  eventRelatedGlm has no item there: a documented deviation). **All the other GLM_v2 parts now**:
  the eight interrogators, ROI > Transform, Apply MotionComp Transforms, mrSliceExport (session 8's
  Export Images).
- GLM_v2 statistics (2026-11-28, his answers; all "fix by default, `matlab=True` reproduces
  MATLAB"): effective degrees of freedom from the per-run preprocessing (Satterthwaite) for the T
  and F tests of a concatenation; roiBaseOverlayPlot's modified t-test (Clifford-Richardson-Hemon
  / Dutilleul) in every scatter panel; getMaxRoiHrf's amplitudes in glmPlot's units; the
  'Multiple-stage Step-up' overlay as adjusted p.
- Main-session calls of session 10, open to his veto (docs/differences.md): stimCell2Mat's events
  no longer spill into the next run; expandROI's sphere and disc include distance r (`<=`, as the
  cube fix and strel); GLM_v2's Recompute takes over erAnal and eventRelatedGlm analyses (GLM_v2's
  own behaviour: "GUI = mrLoadRet as modified by GLM_v2"); Recompute keeps the statistics an
  analysis records; saveAnalysis' Merge refuses another function's analysis
  (`fix_function_mismatch=False`); glmPlot keeps MATLAB's shifted HDR line colours
  (`consistent_colors=True` -- his question, Open items 2), draws no legends when the clicked voxel
  has no estimate (as MATLAB), combines an old analysis' HRF components with 'Or' (the statistics
  dialog's default) and titles an ROI's time series with the number of voxels it averages; Show
  Design's legends in panels of their own beside / below the axes, as MATLAB's; Copy/Paste Overlay
  as GLM_v2's (scans chosen, resampled into another group's scan space); Cancel in Apply MotionComp
  Transforms' and computeImageSNR's lists goes back as MATLAB's, the close button cancels.
- The menu round (2026-11-29, his answers): port **every remaining menu item, all four groups in
  one round**, in this order -- the ROI menu (Convert cortical depth, Convert coordinates, Show >
  Set Group); the small File/Edit items (Use current scan, Export surface, File > ROI > Load from
  volume directory / Import, Dicom Info, GLM_v2's Copy / Paste sform); File > Print and Window >
  New Window; Edit Stimfile and View in mlrVol. **The dialog gaps after the menu items**, as the
  following round (Development candidates 1).
- Main-session calls of session 11, open to his veto (docs/differences.md; his questions (a)-(g),
  answered 2026-11-30 -- below --, were the ones that change what he sees most): the fixes by default with their
  switches (Restrict's shown voxels; surfaces' dims; `MATLAB_PIXDIM_SIGNS`; the voxel size
  following an sform only with code 1 or 3; Dicom Info's num2str; mrPrint's ROI labels, colour bar
  labels and NaN mask; `MATLAB_OTHER_VIEWS`; mlrVol's canonical magnet, extra spaces, header
  rotation, crop sform, Swap / Flip, shiftY / shiftZ; Edit Stimfile's traces from the file's time
  base; `MATLAB_PLANE_SURFACE_DIMS`); modeless dialogs keep Return in their text fields and ignore
  Esc, as MATLAB's (which have no key handler) -- Esc no longer cancels mlrVol's Controls, 'Look
  for voxel', Edit base info or the viewers' dialogs, which are modal in MATLAB; in modal dialogs
  Return in a field with a callback runs it and stays; out-of-range edits put the old value back;
  New Window opens 30 px from the asking window, the other windows resync after menu commands,
  busy windows refuse session commands, one analysis at a time; mrPrint's upsampling edges as his
  Apple-Silicon MATLAB computes them and a 4096 x 4096 memory guard; the Transforms dialogs keep
  unedited numbers exactly (MATLAB rounds to 6 decimals); Edit Stimfile's Save question with No
  preselected and its Export to a MAT file (there is no base workspace); mlrVol's Save guard and
  its two-volume mode as API only.
- The dialog gaps' round 1 (2026-11-29, his words): "adding the projectOutMeanVector filter to
  Concatenate tSeries. We can leave out the tSense notch. After that, work on the makeFlat 3-D
  viewer", with Fable agents (the Agent tool's `model: "fable"`).
- Main-session and fixer calls of round 1, open to his veto (docs/differences.md; his questions
  (h)-(j), answered 2026-11-30 -- below): projectOutMeanVector's fixes by default with `matlab=True` (warped
  scans in the base scan's grid; the ROI write-back; a NaN or empty source mean stops the run;
  rollback on any failure half-way; script params without projectOutMeanVectorParams refused);
  mrDispOverlay's interrogator rule as MATLAB's (`fix_interrogator=True`); the Fortran-order /
  in-place memory savings (bit-identical); makeFlat's viewer floating beside the window as the
  import previews do, 'Find file' asked after OK (MATLAB's field indices overwrite other fields),
  reopening a closed viewer window (MATLAB errors), a mouse turn shown in the rotate/tilt rows at
  the next edit, the view-state model until flatviewer_check part C answers.
- Main-session call of 2026-11-30, open to his veto: MATLAB's default colours in the port follow
  his MATLAB (R2025b): the R2025a+ light-theme 'gem' palette (mlab.COLOR_ORDER;
  COLOR_ORDER_R2014B kept for reference).
- Main-session calls of 2026-11-30 afternoon, open to his veto (docs/differences.md): warpAffine3's
  'linear' moves an edge point in by 1e-8 as myCinterp3.c does (invisible; it makes the warped
  data agree with MATLAB's bit for bit), while its single-slice failure (all badVal) and its NaN
  from a neighbour of weight 0 stay fixed, without a switch; `read_dicom_header(matlab=True)`
  raises where MATLAB's eval fails on a CRLF text value and where no line is read.
- Session 11's questions (a)-(j), his answers of 2026-11-30 (he agreed with Claude's leanings):
  kept -- New Window's close button closes one window (a), Restrict removes only the shown voxels
  (b), positive voxel sizes and the code 1/3 rule (c), Dicom Info's num2str (d), Edit Stimfile's
  whole-run redraws and its Save of the edited fields (f), a concatenation projected as one run
  (h), the given anatomy first in makeFlat (j); changed -- mrPrint's masks see a flat's NaN
  outside (e: `mask_nan` default; `mask_nan=False` / `matlab=True` MATLAB's), a failed
  concatenation takes out the empty group it made (i); the graph windows' File menu is enough
  for now (g).
- Session 12 part 1 (2026-11-30, night): he said "continue" and agreed the Fable loop ("use the
  most advanced Fable agents, as before"); with no item named, Development candidates 1 (dialog gaps
  round 2) was done. Calls open to his veto: "What session 12 did" (cubic/spline unverified until
  interp_check; Slice Time Correction (only) shows the Full Motion Comp dialog since motionCompGUI
  cannot start in mrTools; Combine's baseSpace fixes with `matlab=True`; a same-name overlay
  refused).
- **mrAlign** (2026-11-30, his words before sleeping): "While I am asleep, could you create a full
  port of mrAlign? Again, please use Fable agents." Ported in full overnight (session 12 part 2):
  a program of its own (`python -m mrpytools.align`), every menu and control of mrAlignGUI.fig,
  the bug policy as everywhere (fixes by default, `matlab=True` reproduces MATLAB where a number or
  a file changes). The calls made without him are listed in "What session 12 part 2 did" (last
  bullet) and docs/differences.md "mrAlign": all open to his veto.
- His answers of 2026-12-01 afternoon (session 12 part 4; each his choice of Claude's
  recommendation): **spline interpolation of data that hold a NaN falls back to linear** -- exactly
  what the same function gives for 'linear', with a warning "(interp3) Data with NaN interpolated
  with 'linear' instead of 'spline' (MATLAB's spline would drop every slice holding a NaN;
  matlab=True reproduces it)" said at most once a minute per text
  (render/interpn.py `SPLINE_NAN_REPEAT_SECONDS`); `matlab=True` or
  `render.interpn.MATLAB_SPLINE_NAN = True` give MATLAB's dropped slices; **cubic keeps the port's
  zero-weight skip** (MATLAB's NaN halo with `matlab=True` / `MATLAB_CUBIC_NAN`); **every
  auto-scaled image window uses MATLAB's automatic colour limits**, a constant image mid-grey
  (plot/figure.py: `Image(clim=None)` = `auto_clim`).
- **pRF (v2)** (2026-12-01, his words and answers): "I don't want to port the main pRF analysis.
  Instead, I want to port version 2, which is currently a plugin" (gru/plugins/pRFv2), with Fable
  agents; scope "Core + Levenberg-Marquardt" (no cluster splitting); stimulus images saved and
  drawn ("Both"); validation on his retinotopy session
  (the 7T retinotopy session, read only); fits checked "exact model, derived
  tolerance" (model time courses, HRFs, prefit grid and objective to rounding, the same prefit
  point, parameters and r2 within derived tolerances, parameter recovery on synthetic data).
- **His six answers of 2026-12-02** (session 12 part 6; asked again after an accidental 'go back'
  rewound the conversation; each but the first his choice of Claude's recommendation):
  (1) **'gaussian-DoG-CSS' runs pRF_DoG_CSS.m** (MATLAB's pRFv2 runs pRF_divNorm for it, prfModel's
  catch-all): `models.DOG_CSS_MODEL = "pRF_divNorm"` or `matlab=True` give MATLAB's divNorm; one
  analysis holds one model -- pRFPlot computes an analysis' own model (from d.paramsInfo's names,
  else the params' rows), Continue fits new voxels with the model of the file the merge joins
  (divNorm for his MATLAB analyses, with a message) and refuses before computing when the view's
  analysis and the file disagree, when the analysis holds two models or parameter sets, or when
  the settings' parameters differ; saveAnalysis' Merge refuses two models (filesave.MergeRefused,
  reported as a warning); the run's warning says MATLAB's pRFPlot and Continue cannot use the
  analysis it saves. (6) **pRF_DoG_CSS.m's power keeps the drive's sign**, `sign(x)*|x|^exponent`,
  still after the HRF (the file's `power` is complex wherever the convolved drive is negative --
  a dominant surround, a difference-of-gammas HRF's undershoot -- which made every diffOfGamma fit
  fail, stopped levenberg-marquardt early and never fitted a negative surround):
  `models.DOG_CSS_LITERAL_POWER = True` / `matlab=True` give the file's formula (NaN there).
  (2) **levenberg-marquardt computes its model in double** (kept; `fit.MATLAB_LM_SINGLE`, now also
  reaching the worker processes). (3) **A window opened with --read-only writes nothing into the
  session** -- every analysis and every other writing command refuses before its dialog
  (plugins/registry.py `writes_session`, gui/mainwindow.py), the writers refuse whatever calls
  them (io/writeguard.py `ReadOnlySessionError`, a status-bar warning); main-session calls open to
  his veto: View/Modify Params & Recompute shows the parameters and refuses only the recompute;
  Edit > Base Anatomy > Transforms > sform / base2scan change the base in memory (nothing saved);
  makeFlat and Import FreeSurfer subject's conversion stay refused although they write outside the
  session (the subject's surfRelax folder, at work the NFS master copy). (4) **'crossval' ignored
  with a warning** (kept: only pRFv2's cluster runner reads it). (5) **A spline of data holding
  +-Inf falls back to linear**, as NaN does ("Data with Inf interpolated with 'linear' instead of
  'spline' (MATLAB's spline would be NaN everywhere; matlab=True reproduces it)"); main-session
  call open to his veto: a time series is decided once -- any NaN or Inf in any frame makes the
  whole series 'linear', one warning per series (motion compensation, slice-time correction, Apply
  MotionComp Transforms, Average, Concatenate). Also a main-session call: lsqnonlin's quad1d takes
  MATLAB's `sign(0)` as +1, so a reflected step from a parameter sitting exactly on its bound is
  computed (MATLAB stops with "Square root error in trdog/quad1d"; `optim.MATLAB_QUAD1D` /
  `matlab=True` keep MATLAB's error).
- **His answers of 2026-12-03** (session 13, pRF speed): "I use all of the rfTypes and will
  eventually want to write code to do formal model comparison, comparing the different rfTypes
  (given the number of free parameters in each model)" (Development candidates 0); the lean
  objective and the zero-pixel pruning: "you may try" -- done, on by default (`fit.LEAN_OBJECTIVE`;
  the MATLAB reference tests pass with it); "make the number of cores a settable parameter ...
  and print out the max number of cores based on the machine" -- pRFGUI's port-only row
  numWorkers (after restrict, default all usable cores, remembered for the session, never saved
  into the analysis) and the run's line "(pRF) This computer has 20 cores (16 performance, 4
  efficiency); fitting with up to N processes". Main-session calls open to his veto: the extra
  dialog row (it departs from "same controls and rows" above); the default of every core,
  efficiency cores included (his bench: 20 workers 10.9 ms/voxel against 12.1 with 16); the
  pruning on by default (it moves single-precision nelder-mead ends within the optimizer's
  tolerance wherever a stimulus has an aperture; no switch for it alone yet).
- **His answers on the elliptical model, 2026-12-03** (session 14; each his choice of Claude's
  recommendation): rfType 'gaussian-elliptical' (model pRF_elliptical) with the corrected
  Conv_PRF_6 parameters (Silson et al. 2018 / J Neurosci 38:9303) inside pRFv2's machinery; the
  rfHalfWidth overlay = the equal-area SD rfWidth*sqrt(sigmaRatio); extra overlays sigmaRatio,
  theta and radialDeviation (degrees); a per-voxel shape grid after the circular prefit; AFNI is
  installed on his Mac (the AFNI reference check); after the evidence on needles: **"Floor at 1
  pixel"** -- rfWidth's default minimum one stimulus pixel. Main-session calls open to his veto:
  sigmaRatio's minimum 1 (AFNI's domain, so that the canonical form keeps every bound) with the
  circle start at R = 1.1 (nelder-mead-bnd's flat transform at R = 1); no restart of
  nelder-mead-bnd on the R = 1 bound; the overlays' ranges and colormaps (sigmaRatio cool [1 4];
  theta, radialDeviation hsv [-90 90]); prefitOnly stays circular; theta in radians in the
  parameters, degrees in its overlays.
- **His answers on the HRF library, 2026-12-03** (session 14 part 3; both his choice of Claude's
  recommendation): (1) **an HRF option for every rfType** -- fitParams.hrfType 'canonical' (as
  before) or 'GLMsingle library' -- not a new rfType; gaussian-hdr keeps its fitted HRF and
  cannot be combined with the library; (2) **each voxel's HRF chosen by a joint prefit** over the
  prefit grid x the 20 HRFs, the nonlinear fit with that HRF fixed, then a re-check of the 20 at
  the fitted parameters and at most one refit. Main-session calls open to his veto: hrfType is
  saved in every new analysis's params ('canonical' too; MATLAB ignores it; old analyses without
  it are 'canonical'); the joint prefit stored as float32 (0.76 GB on his concatenation with the
  full prefit); the re-check on every voxel (it refits some noise voxels for nothing: a cut by r2
  is a candidate); the kernels are one stimulus frame's response (getcanonicalhrflibrary(step,
  step)); the hrfIndex overlay's summer colormap and [1 20] range.
- **His answers on model comparison, 2026-12-04** (session 14 part 5, on notes/08's five
  questions; all his choice of the recommendation): (1) cross-validation across runs as the
  primary criterion; (2) 4 folds; (3) cvR2 with the amplitude from the training fit, cvr next to
  it; (4) the ROIs lV1 and rV1, from FreeSurfer's V1 labels (V1_exvivo.thresh); (5) the
  model-recovery simulation first. His example: gaussian-css vs divNorm, both with hrfType
  'GLMsingle library', each choosing its own HRF per voxel. Sessions mixing stimulus types: the
  folds stratified by stimulus type and direction (every training set holds every type), the
  difference reported per type too; leave-one-type-out is a stricter secondary check.
- **His answer on divNorm for the comparison, 2026-12-04** (session 14 part 5; his choice of the
  recommendation): **add a port-only divNorm that divides before the HRF** (Aqil et al.'s /
  prfpy's order) and use it for the CSS comparison with the library; MATLAB's 'divNorm'
  (pRF_divNorm.m: HRF first) stays as it is.
- **His answers on the tutorials, 2026-12-04** (session 15; AskUserQuestion): (1) **build
  `mrpytools init` with MATLAB's mrInit dialogs first**, then the tutorial (he chose this over the
  recommendation to write the tutorial on the script route first); (2) **the reader's own files**
  -- generic instructions for any dcm2niix output, no fixed dataset (not mrTools'
  retinotopyTutorial.tar.gz, not synthetic data); (3) **Markdown in docs/tutorials/**, a test
  running each tutorial's code; (4) **written for newcomers, with "If you know MATLAB mrTools"
  notes**. Main-session calls of session 15, open to his veto (docs/differences.md, "mrInit's
  dialogs and `mrpytools init`"): per-scan rows by a state class (motioncompgui's pattern), not
  generic `group=` support in the dialog; the shared dialog commits a pending text before an
  arrow, push button, checkbox, popup or OK acts; `overwrite=` for scripts; the new warnings;
  `mrpytools init` refuses a Raw/TSeries holding .nii.gz; the dotted-name hint keeps the file's
  extension; Ctrl-C ends `mrpytools init`; Esc in a modal dialog's text field still cancels the
  dialog (documented, not changed).
- **His answers on tutorials 2-3, 2026-12-05** (session 15 part 2; all his choice of the
  recommendation): two tutorials (2 motion compensation, 3 alignment); alignment's main path =
  mrTools' two-step route (session anatomy -> canonical volume, Save Alignment; Reload Source as
  Destination; the mean of MotionComp scan 1, Initialize from Header; Export to mrLoadRet-4.5 to
  all groups) with a box for sessions without an anatomy; slice-time correction: the tutorial
  advises unticking it unless the slice order matches the site preference -- no code change
  (reading dcm2niix's SliceTiming would be a later, port-only feature). Main-session calls open to
  his veto (docs/differences.md): Save Alignment / Set Base Coordinate Frame refuse a non-base
  `<image>.mat`; Save Alignment refuses a destination with sform_code 0 and warns for 2/4 (saves);
  '~' expanded in volumeDirectory; motion compensation's nanmean warning silenced (bit for bit).
- **His answers on setStimfile, 2026-12-05** (session 15 part 3): (1) **three ways to reach it**
  -- `mrpytools set-stimfile [session]` with MATLAB's listing and prompt, a script function
  `set_stimfile(session, association=...)`, and a window dialog Edit > Scan > Set Stimfiles... (he
  chose this over the recommendation of terminal + script only); (2) **MATLAB's traps fixed by
  default** (his choice of the recommendation). Main-session / fixer calls open to his veto
  (docs/differences.md, section "setStimfile"): a link that is not a listed mgl stimfile is kept
  (-1 / "Keep: ..."), not replaced by the by-order guess; stimfile 00 not typeable; one save
  instead of one per scan; Scan Info's rows and help texts made MATLAB's.
- **His answers on tutorial 5, 2026-12-06** (session 17): data = **tutorial 4's session** (my
  recommendation); scope = **"Everything"** -- the core plus HRF models, ROI-based tests and the
  other GLM_v2 interrogators (NOT my recommendation, which was the core: he wants the full picture
  in one tutorial; a core path stays first); **GLM_v2 saveName: a script's given name is kept**,
  only Recompute uses the analysis' own, an empty/invalid name refused before computing,
  `matlab=True` = MATLAB's replacement (my recommendation); **the F-test dialog stays MATLAB's**
  ((EVs - 1) orthogonal rows), scripts may give any full-rank matrix, a rank-deficient one is
  refused (my recommendation). Main-session / fixer calls open to his veto: glmPlot's "Cannot plot
  old deconvolution analysis" on every click kept (MATLAB's); numberContrasts/numberFtests reset
  to the matrices' counts with a warning; missing F-test names become 'fTest n'; 'Block' durations
  fixed by default (found while writing the tutorial).
- **His answers on tutorial 4, 2026-12-05/06** (session 16; all his choice of the
  recommendation): tutorial 4 = **event-related analysis**, **deconvolution** first (GLM_v2 gets its
  own tutorial later); **the model detrended like the data by default** in eventRelated, the old
  GLM and GLM_v2, `matlab=True` keeps MATLAB's (the bias: my simulation, peaks -1.4 % on average,
  up to -4.3 %; events early in each run -7 %, -21 % at worst; 'Detrend only' -10 to -20 %);
  **getStimvol's event-time and AFNI stimfiles ported**; **set-stimfile flags a stimfile whose
  volume count does not fit its scan and its first guess skips one** (mrInit's rule). Main-session
  / fixer calls open to his veto (docs/differences.md): the record's version field
  (`mrpytoolsStatisticsVersion` = 2, also on 'matlab' records), Recompute of an older 'corrected'
  warns and applies the detrend, Merge warns when records differ (no record = 'matlab'); old
  concatInfos without filterType read params.filterType (0/1/2) from their .mat; stimfile pairing
  refused (also the last run) with `stimvol = {}` as the way to include a run without events;
  **his answer of 2026-12-06 (part 2): an Average whose stimfiles differ is allowed -- a warning,
  not a refusal** ("one might want to create an average for a different purpose"): getStimvol takes
  the first's events (MATLAB's) and warns once how the others differ, check-session notes it
  without counting it; set-stimfile's expectation (totalFrames
  + totalJunkedFrames) / volTrigRatio; load_analysis takes an absolute path as the file and warns
  past an unreadable one; MATLAB's dialog titles.
- **His answers on loadROITSeries, 2026-12-05** (session 15 part 5; both his choice of the
  recommendation): (1) **the view's ROIs are never changed** -- MATLAB's getROICoordinates
  installs each ROI struct with viewSet newROI and writes the view back to MLR.views from
  loadROITSeries' stale copy (the last ROI read from a file stays in the view's ROI menu, a struct
  named like a loaded ROI replaces it); the port computes from the struct; (2) **matched voxels
  outside the target scan get NaN time series** (MATLAB's loadTSeries fails, or in one case reads
  the neighbours' series silently), then MATLAB's NaN rule (dropped, or kept with keepNAN).
  Main-session / implementer / fixer calls open to his veto (docs/differences.md, section
  "loadROITSeries"): options as Python keywords as well as MATLAB's getArgs strings, a Python
  keyword that is no option raises TypeError (strings keep getArgs' 'Unknown argument'); unknown
  option strings are ignored -- MATLAB's getArgs assigns them in the function's workspace, so
  'scanList=[1 2]' or 'groupNum=2' change MATLAB's call (a port line says how to give them);
  options MATLAB does not use in a call are not read; text values of keepNAN / straightXform /
  matchScanNum read as numbers / true / false (MATLAB: any text is true; '1' is scan 49) with
  `matlab=True` for MATLAB's; a path whose last part names a loaded ROI is the file `<path>.mat`
  when it exists, else the loaded ROI (MATLAB crashes); 'V1.5' is looked up as V1.5.mat (MATLAB's
  stripext loads ROIs/V1.mat; `matlab=True`); an ROI named with one character gives its own
  voxels (MATLAB: the current ROI's; `matlab=True`); two structs in a list no longer repeat the
  earlier ROIs (`matlab=True`); a previous result passed back in has its old output fields taken
  off (`matlab=True`); scans or groups that do not exist, an unknown loadType, matchScanNum 0 /
  fractions / vectors and an unknown matchGroupNum raise ValueError before anything is read; the
  returned structs are copies (MATLAB's value semantics).
- **His answers on mrDispOverlay, 2026-12-07** (session 18; AskUserQuestion): (1) **open the
  window in-process** (my recommendation): `mr_disp_overlay(map, 1, 2)` opens the mrLoadRet
  window on the session with the map, fully interrogable; in IPython or Jupyter (Qt's event loop,
  %gui qt) the window stays live and the prompt returns, as in MATLAB; `get_mlr_view()` gives its
  view for later calls; a plain `python script.py` waits until the window is closed, like
  matplotlib's show(); (2) **a terminal command too** (NOT my recommendation, which was "File >
  Import > Overlay is enough"): `mrpytools disp-overlay <session> map.nii --scan 1 --group Raw
  --name myMap` for maps made by other programs. Main-session / implementer / fixer calls open to
  his veto (docs/differences.md, "mrDispOverlay in the window (2026-12-07)"): `v=None` opens the
  window (MATLAB's code does so for [] too, though its help says [] means "don't display") and
  `show=False` stands for MATLAB's two outputs; the first call in IPython without an event loop
  turns Qt's on itself (as matplotlib's pyplot does); each call without a view opens another
  window (MATLAB's mrLoadRet does); the plain `python` prompt waits like a script; under another
  toolkit's loop (pyplot's macosx) it waits, with advice (%matplotlib qt before plotting, or %gui
  then %gui qt) -- his osx experiment may change that; no chdir (the window opens on the
  process' session); every refusal before the window opens (MATLAB opens mrLoadRet, then fails);
  a scan out of range refused (MATLAB only warns and installs no overlay); a call from another
  thread refused; `show=True` + saveName = MATLAB's saveName call, then the window; maps copied
  (MATLAB's value semantics), `d` installed as given; option strings' values read as numbers,
  not evaluated ('clip=0.1 -0.1' is MATLAB's 0); an unknown option string ignored with a line;
  the temporary view deleted with the session kept (`delete_view(..., keep_session=True)`);
  **read-only sticks to the folder for the process** (a data-safety fix: core/mlr.py, with
  `open_session(folder, read_only=...)`); **save_analysis prints MATLAB's 'Saving
  <file>...done'** for every analysis; the CLI's defaults (scan 1, group 1, an existing save file
  refused without --overwrite, --read-only with --save-name refused).
- **His answers on the mr_disp_overlay guide, 2026-12-08** (session 18 part 2; both my
  recommendation): **a task-organised user guide page**, docs/mr_disp_overlay.md (not a tutorial
  6), with **examples computed from data** (tSNR, correlation with the stimulus model, a
  difference of conditions), tested like the tutorials. Main-session calls open to his veto: once
  any session closed read-only in the process, an implicit open (mr_globals: new_view,
  mr_disp_overlay's window with no session open) is read-only for every folder, with a warning
  (core/mlr.py); `load_scan` with a group name puts the number into d.groupNum (MATLAB the name);
  cmap names of mrTools' grays-then-colours colormaps give 0 grays and 256 colours; the page's
  figure recipe uses vispy.io.write_png (matplotlib is not in his venv); the page's length (696
  lines, the reviews' additions included).
- **His answers on tutorials 6-7, 2026-12-08** (session 19; AskUserQuestion, all my
  recommendations): (1) **continue tutorials 1-3's 'Retinotopy' session**: tutorial 6 averages
  (CCW / contracting reversed and shifted) and runs corAnal, tutorial 7 fits pRFs on a
  concatenation of the same runs from their mglRetinotopy stimfiles; (2) **the pRF voxels: an ROI
  drawn on slices** (restrict row), an ROI from corAnal's coherence in a script later; (3) **pRF:
  core path, then "Going further"**; no surfaces or flat maps until their development is done.
  **His answers on the pRF stimulus coordinates, 2026-12-08**: (a) **fix MATLAB's N/(N-1) stretch
  by default** (NOT my recommendation, which was to keep MATLAB's), then (b) **label the pixels in
  the degrees mgl drew them in** (my recommendation; MATLAB's labels use the calibration's
  imageWidth): positions and sizes 0.8 % (x) / 2 % (y) smaller than MATLAB's on his 7T stimuli;
  `matlab=True` keeps MATLAB's grid. Main-session calls open to his veto: every pRF model drops
  the runs' totalJunkedFrames by default; prefitOnly's r2 is the fit's own; the driver registers
  its merge function; the stimulus cache keys the linked stimfiles; Average refuses fractional
  shifts and reads U+2212 as minus; mr_globals opens folders read-only after any read-only
  session (session 18 part 2); the data-length message kept as MATLAB's; the tutorials' lengths
  (729 and 934 lines). **His request of 2026-12-09, "please correct the upsidedown stimulus"**:
  Display stimulus shows the images as they were presented (MATLAB's pRFGUIDispStimulus flips
  them once more: upside down in mlrVol), `matlab=True` keeps MATLAB's; with it, a call of mine
  open to his veto: pRFPlot's and dispModelFit's RF / stimulus panels number their y axis upwards
  (MATLAB's imagesc of flipud(...') in axis ij: right-side-up pictures, y ticks upside down).
- **His decision on the public repository, 2026-12-10** (session 20): the repository is public;
  no subject code, scan date, data path or personal detail in any tracked file (code, tests, docs,
  this file, commit messages) -- the data are named by their roles, the private details live in
  HANDOFF.local.md and tests/local_data_paths.json (both not in git). His words on the coded
  identifiers: they are impossible to link to an actual individual, he wants every mention out of
  the repository, but "its not absolutly critical to remove them from the git history": the
  history is left unless he asks (Open items 00000 (l)).
- **His answers on the public repository's details, 2026-12-11** (session 20 part 2): his
  e-mail stays as the commits' author ("thats public anyway"); docs/gui_mockup.html's two renders
  of the example session stay ("they don't contain PII"). Don't re-ask.
- **His answers of 2026-12-15** (session 21, AskUserQuestion, all my recommendations): (1) **the
  r2 of a pRF fit whose scaled model is constant stays 0** (session 20 part 2's fix, fit.py
  `_constant_scaled`; `matlab=True` the computation's value) -- no longer open to veto; (2) **a
  second design review first, then the cross-validated pRF mode**; of its recommendations he chose
  the pRF engine extraction, the record design for cross-validation (fit signature, per-voxel
  field table, provenance record, colormaps checked in prepare) and the guard-rail tests with the
  mlab clean-up -- **not** the test-suite sharding by recorded durations (the 26 hand-kept parts
  stay); (3) **docs/differences.md split by subsystem** into docs/differences/ (the file stays
  as the index); (4) **this file's history moved** to notes/handoff_history.md.
- **His answer on local optima, 2026-12-04** (his choice of the recommendation): a port-only
  pRFGUI option -- models that contain the Gaussian are also fitted from the Gaussian's fitted
  point (divNorm-neural at surround gain 0, CSS at exponent 1, ...) and the better fit is kept;
  **on by default for divNorm-neural, off by default for MATLAB's models** (CSS matches MATLAB
  unless it is checked); the comparison runs both CSS and divNorm-neural with it on; then the
  simulation again.
- viewGet / viewSet coverage (checked 2026-12-01 against every `case` label of mrTools' viewGet.m,
  its volumeGet, and viewSet.m): viewSet's 149 names all ported; viewGet's 291 of 294 -- the
  three left, `roiCacheID`, `baseCacheID`, `overlayCacheID` (mrCache's keys for MATLAB's display
  caches), **not to be ported** (his decision: the port does not need them; docs/differences.md
  "Display performance").
- Import name `mrpytools`; repo github.com/elimerriam/mrPyTools (`~/proj/mrPyTools`).

## Facts about the user's setup

- MATLAB **R2025b**; tcsh; a vision-science lab (HANDOFF.local.md). Prefers concise answers with
  exact commands to run.
  Wants design-level judgment too, not only the next port.
- The work Mac (tools/prf_bench.py, 2026-12-03): **Apple M1 Ultra, 20 cores (16 performance + 4
  efficiency), 128 GB**, macOS 27.2; numpy's BLAS is Accelerate -- pinning BLAS to one thread per
  process changes nothing there (within ~5 %), unlike OpenBLAS in the sandbox (10x); pRF fits
  scale to all 20 cores (old objective, gaussian nelder-mead, synthetic: 98.6 ms/voxel with 1
  worker, 18.5 with 8, 12.1 with 16, 10.9 with 20).
- On the work Mac (his home folder: HANDOFF.local.md): FreeSurfer installed; mrPyTools' venv
  `~/proj/mrPyTools/.venv` (miniforge's Python 3.13; numpy 2.5.5, PySide6 6.12, pyqtgraph 0.14.0,
  vispy 0.17, pytest-qt 4.5). The GUI writes its log to `~/Library/Logs/mrpytools/mrpytools.log`.
- Data on the work Mac (local copies; the originals of the FreeSurfer subjects are on the NFS
  mount; the example session's master copy is in his cloud backup; the paths, and the symlink the
  MATLAB commands use for the example session: HANDOFF.local.md): **the example session**
  (retinotopy, corAnal, two MATLAB-made flat bases; **its Raw and MotionComp groups list 16 scans
  each whose files are not in the work Mac's copy** -- no Raw/ or MotionComp/ folder; only
  Averages (1 scan) and Retinotopy (2 scans) hold time series: a test that reads Raw data fails
  there with "File .../Raw/TSeries/... not found" -- tests/test_gui.py `_use_group_with_data`
  picks a group with data, 2026-12-01);
  **the 7T event-related session** (carries MATLAB's erAnal, has a MotionComp group);
  **the 7T retinotopy session** (36 GB, the pRFv2 port's data
  since 2026-12-01: Raw 1-8 mglRetinotopy runs, 120x120x52, 4 x 168 + 4 x 143 frames, TR 1.5 s,
  stimfiles `Etc/<date>_stim04`..12 with MATLAB-saved pRFStimImage; Raw 9-10 an MT localizer;
  Concatenation 1 = Raw 1-8, 3.7 GB float32; ROIs brain, brainRestrict; a pRFNext analysis --
  another plugin's; read only for the tests: fixture prf_session_dir, the data guard watches it;
  connect it in the sandbox; never load a whole scan there); **the example subject** (1 mm; its
  anatomy header stores pixdim(6:8) = 0) and **the 7T subject** (0.7 mm): FreeSurfer subjects with
  MATLAB-made surfRelax folders and flat patches. The cloud-linked subject's surfRelax folder is a
  symlink into cloud storage: leave it alone.
- `~/.mrDefaults.mat` is shared with MATLAB: it sets e.g. his scanner's magnet and coil names
  (HANDOFF.local.md), pulseSequence 'epi', selectedROIColor 'black' (the tests use MATLAB's
  defaults instead), selectedPlugins = Default, GLM_v2, mlrAnatomy, pRF, pRFNext, gru, pRFv2 (so
  the GUI loads mrPyTools' mlrAnatomy at start: the panel shows; the others are MATLAB-only).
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
phase4, phase5 and motion are missing everywhere.) Expected on the work Mac now, derived from the
sandbox's run of 2026-11-30 evening (with his nineteen reference files, mrprint's made again):
about 2834 passed (2670, the 5 scipy cross-checks, the 159 GUI tests), 25 skipped -- the four
missing suites' 22 tests and the 3 roisConfidenceInterval comparisons MATLAB itself fails (its
figures, its deconvolution path).

The tests find the data through five environment variables -- `MRPY_TEST_SESSION` (the example
session), `MRPY_TEST_ER_SESSION` and `MRPY_TEST_PRF_SESSION` (the 7T event-related and
retinotopy sessions), `MRPY_TEST_SURFRELAX` (the example subject's surfRelax folder) and
`MRPY_TEST_FREESURFER` (the 7T subject's folder) -- or, for any not set, the entries of
tests/local_data_paths.json (not in git; on the work Mac it holds all five: HANDOFF.local.md;
its format: tests/_example_data.py); a data set not configured, or not there: its tests skip.
`MRPY_TEST_ER_FULL=1` checks every slice of the 7T event-related analysis.
tests/conftest.py sets `MRPY_STRICT_ARRAYS`, `MRPY_MRDEFAULTS` and `MRPY_LOG_FILE` itself, prints
the MATLAB reference status at the end, and fails the run if a test changed anything in the
example session, the 7T sessions or the two FreeSurfer subjects (the example subject, the 7T
subject) -- `MRPY_CHECK_DATA=0` turns that off. If test_gui.py reports only
"1 skipped", the venv is not active.

In the Claude sandbox (Ubuntu VM, Python 3.10, no pytest, no PyPI): `bash <mnt>/mrPyTools/
tools/sandbox_tests.sh setup` once per VM boot (it copies pytest from the Mac's venv, and tomli/
exceptiongroup from the same venv or ~/proj/mrtools-python's, into /tmp/pp-<uid>), then `... a-d`,
`... e-f`, `... g1`, `... g2`, `... g3`, `... g4`, `... h-m`, `... n-p`, `... q-r`, `... s-s`, `...
t-z` as eleven separate commands (20-110 s each; any letter range works, g1-g4 are file lists in
the script; give parallel runs their own TMPDIR), or `... tests/test_x.py -k name -x` (the script
already passes -q). Expected on 2026-11-30 evening: 283 + 409 + 89 + 76 + 170 + 134 + 542 + 218 +
311 + 247 + 191 = 2670 passed, 31 skipped (the missing MATLAB reference suites -- phase0,
phase4, phase5, motion: 22 --, glmv2plots' three roisConfidenceInterval comparisons MATLAB
fails, 5 scipy cross-checks, test_gui.py). A part cut off by the ~180 s limit (exit 124, no summary line):
split its letter range. pytest's short summary shows only the first line of an assertion message:
re-run a failing test with `-x`.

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
3. Example session (3.7 GB, not in git; master copy in his cloud backup): copy it from there,
   without its MotionComp folder, into the same layout as on the work Mac -- a local folder and
   a symlink to it, which the MATLAB commands use (the three commands: HANDOFF.local.md,
   "Backups") --, then tell the tests where it is (and where the other data sets are):
   tests/local_data_paths.json (not in git; its format: tests/_example_data.py) or the
   environment variables ("Running the tests").
   Open the GUI with `python -m mrpytools.gui <example session> --read-only` (without
   --read-only, quitting saves mrLastView.mat, and the tests rely on the original file). The 7T
   event-related session (13 GB) goes into the same layout as on the work Mac (HANDOFF.local.md;
   ask the user where its master copy is).
4. FreeSurfer subjects, local copies of what the tests and imports need (from the NFS mount, on
   the Mac, never from the sandbox -- away from work, copy the work Mac's local copies of the
   example subject and the 7T subject instead; the cloud-linked subject is a cloud link, leave
   it): the example subject's surfRelax, surf and mri folders, the 7T subject's surf and
   surfRelax folders and its mri/T1.mgz -- the commands (one `mkdir -p`, `set FS` to the NFS
   master copy, then one rsync per source): HANDOFF.local.md, "FreeSurfer subjects".
   (One source per line on purpose: cut after a second source, a three-source rsync would copy
   into $FS, the NFS master copy -- see "Commands for the user" in "How we work".)
5. MATLAB reference files (git-ignored, about 170 MB): the work Mac has nineteen,
   `validation/reference_{phase1,phase2,glm,plots,spikes,combine,export,render3d,anatomy,glmv2,
   glmv2plots,glmv2tools,roimenu,filemenu,mrprint,editstimfile,mlrvol,projection,flatviewer}.mat`,
   and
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

- The NFS warning in "Start here" is not theoretical: connecting the NFS master copy of the
  FreeSurfer subjects (HANDOFF.local.md, "Never connect") and listing it wedged the VM's
  virtiofs share ("the VM's host file share is not responding"); only a restart cleared it, and
  until then only the host-side file tools worked. Cloud-storage folders (his backups, the
  cloud-linked subject) cannot be mounted in the shell either: use local copies.
- Every shell command is cut off at ~180 s (whatever timeout_ms says); `/tmp` does not survive a
  VM restart (re-run `tools/sandbox_tests.sh setup`). pytest's tmp is `$TMPDIR` (`/sessions/<id>/
  tmp`), not /tmp; one full run leaves ~1.5 GB and the disk has ~3 GB free, and a full disk shows
  up as hundreds of OSErrors that look like code bugs (the script cleans up).
- ~3.9 GB RAM: never hold a whole 4-D time series as double. Don't use `ulimit -v` when a script
  memory-maps a large NIfTI (mmap needs the file's size in address space).
- A TMPDIR for the test script must have no dot in its path (`mktemp -d /tmp/saXXXXXX`, not
  plain `mktemp -d`'s `tmp.XXXX`): getext keeps MATLAB's whole-path search, and two export tests
  of part e-f fail under a dotted directory (session 13). Sub-agents' scratch folders: tell each
  to use its own and never `rm -rf` a pattern in the shared TMPDIR (one fixer deleted the other's
  `tmp.*` folders that way, 2026-12-03).
- No PyPI or GitHub from the sandbox; web_fetch is blocked for every host, web_search works.
- **vispy can draw in the sandbox** (session 9): tools/sandbox_gl/fakegl.py imports vispy from the
  repository's .venv (the Mac venv's pure-Python parts run on the sandbox's Python), gives vispy's
  'osmesa' backend an OpenGL context made with GLX pbuffers on Xvfb (Mesa's llvmpipe, OpenGL 4.5)
  and puts a fake PySide6 in place -- enough to import gui/sceneview.py and gui/multiview.py and
  draw scenes offscreen: `canvas.render()` gives the pixels, tools/sandbox_gl/rec.py records what
  reaches the GPU. `timeout 170 xvfb-run -a python3 -I tools/sandbox_gl/example_render.py` is the
  smoke test. It checks rendering and a drawer's logic, not Qt (widgets, events, focus, styles):
  those run only on the Mac. Agents in session 9 also built throwaway fake-PySide6 harnesses for
  the panel's logic (/tmp; not kept).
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
  the cache disabled, so it stays his). Entries stay until those tests pass again, and a run made
  while agents were editing files (compare the file's mtime with theirs) can list failures of
  half-edited code: ask for the output of a run on a committed state.
- The VM (and its /tmp) can outlive a session, and the next session runs as another user who can
  neither read nor delete the previous one's /tmp files: tools/sandbox_tests.sh uses /tmp/pp-<uid>.
- Parallel agents share the sandbox: give each its own TMPDIR for the test script, and tell them
  never to call a saving function (cor_anal, save_analysis, drivers, makeFlat) on the real session.
- ~/proj/mrtools-python is an older, separate Python reimplementation (not ours); ~/proj/CLAUDE.md
  describes that one, and its conventions do NOT apply here.
- MATLAB validation scripts: mrErrorDlg stops in the debugger (keyboard) when the verbose
  preference is 'No', not catchable by try/catch -- install a stand-in that raises (glmv2tools_check
  made no file twice until it had one); mrLoadRet's CloseRequestFcn is mrQuit (disconnect it in
  scripts); MATLAB's exist('X','file') searches the path. Save R2025b's OnOffSwitchState values and
  other graphics properties with char(...) (the MAT reader cannot decode MCOS objects); evalc's
  text includes loadScan's command-window lines; R2025a+ docks new figures (undock them where
  sizes matter); a timer that must act inside a modal dialog has to poll until the dialog is up and
  re-arm itself; put ~/.mrDefaults.mat back as it was (delete it if the script made it);
  fopen('all') errors since R2025a -- use openedFiles (filemenu_check and projection_check
  stopped at it on 2026-11-30).

## Validation record

| what | against | agreement |
|---|---|---|
| Phase 0/1 (I/O, viewGet/viewSet, mrInit) | phase0/1_check.m | every probe equal |
| Phase 2 renderer | phase2_check.m, 14 renders | 0 pixels beyond tolerance |
| motion compensation estimators and preprocessing | motion_check.m | ~1e-13 |
| corAnal | the session's stored corAnal.mat | co 2.3e-10, amp 1.1e-13, ph 3.3e-12 |
| event-related deconvolution | the 7T session's stored erAnal.mat | r2 bit-identical; ehdr within one float32 ulp |
| GLM (canonical HRF) | glm_check.m | hrf 4.7e-16, design 9.4e-16, ehdr 2.8e-14, r2 1.7e-14 (contrast SEs differ by the documented dof fix) |
| .off surface import | the session's stored `*_left_WM.mat` | coordMap within 1e-6 |
| FreeSurfer import | the 7T subject's MATLAB-made surfRelax | .off and curvature vertex for vertex; volume data, qform, sform identical |
| importFlatOFF | the session's two stored flat bases (made by makeFlat) | files byte-identical; coordinates within 8.6e-14 voxel (MATLAB's File > Import flat menu path is one voxel off for the example subject: fixed on purpose, docs/differences.md) |
| mrFlatMesh / makeFlat | the 20 MATLAB-made patches | vertex sets and triangles identical; 19 files byte-identical (but for the parent path line) |
| Mean Time Series, Mean Fourier Amp, Motion Correction Matrices, Calculate Distance | plots_check.m (2026-11-27) | 5 tests, values within 1e-10 relative; titles identical |
| spike detection, Display EPI Images | spikes_check.m | the same spikes (773, 524, 75, 40 in four cases); z within 1.7e-13; the figure and the composed EPI images |
| Combine/Transform Overlays | combine_check.m | 13 tests: the 14 functions, 107 MATLAB expressions (and 4 with two outputs), the distributions, combineTransformOverlays itself |
| File > Import / Export | export_check.m | 11 tests: exported overlay, ROI and per-slice images identical (0 values differ); imwrite's TIFF byte for byte; Export for Analysis; importOverlay |
| 3D Viewer (renderIn3D) | render3d_check.m | 9 tests: the cubes, edges and faces, colours and alphas, base slices and surfaces |
| Flat / Surface Viewer | the stored bases | coordinates equal the bases' coordMaps |
| mlrAnatomy: Make plane, surface contours, getBaseSurface, the label import, uicontrol defaults (session 9) | anatomy_check.m (2026-11-28); before it, literal transcriptions of the MATLAB code inside the tests and the real surfRelax files (lh.V1_exvivo.label: 9,786 voxels, as an independent computation) | 11 tests: plane vertices and resliced data, the installed plane base, the label ROIs' voxels in MATLAB's order, all 56 contour sets bit for bit, the multiDisplay surface's vertices, the controls' defaults; a number as a uicontrol's String and num2str's 16-digit cap fixed after the first run |
| SurfaceMesh, the scene renderer's mesh (session 9) | vispy's own MeshVisual, both drawn on Mesa in the sandbox (tools/sandbox_gl) | 0 of 307,200 pixels differ on `*_left_WM` |
| GLM_v2: the core, dialogs' params, glmAnalysis, glmPlot, the interrogators, ROI > Transform, Apply MotionComp Transforms (session 10) | glmv2_check, glmv2plots_check and glmv2tools_check (2026-11-29: glmAnalysis end to end in 12 configurations, ROI runs, three-block and three-batch runs, the dialogs' params, glmPlot's figures and controls; the interrogators' texts and figures; expandROI, divideROI, transformROIs, applyMotionCompTransform); before them literal transcriptions of the MATLAB code inside the tests, the 7T session's stored erAnal and MATLAB's own motion compensation of it | all agree (one documented difference: quoted text in ROI > Transform's arguments). Apply MotionComp Transforms: the transforms MATLAB stored beside each MotionComp scan, applied to its Raw scan, give that scan -- 1 of 377.4 million values differs, by one float32 step (a halfway case) |
| GLM_v2 statistics fixes (session 10) | null simulations: tools/glmv2_null_simulation.py (the 7T design through concatTSeries' preprocessing, 200,000 voxels), tools/roibaseoverlay_null_simulation.py (4000 runs per condition) | effective df: every T and F test 4.9-5.1% at p < .05 (MATLAB's n-p-1: 5.2-8.8%); roiBaseOverlayPlot's modified t-test 3.0-5.2% (MATLAB's p: 52-89% for smooth images) |
| ROI > Convert, Show > Set Group (session 11) | roimenu_check.m (his run, 2026-11-29 21:34: 26 conversions, the dialogs, convertROI, Set Group with MATLAB's own callbacks); before it literal transcriptions of convertROICorticalDepth.m inside the tests (synthetic flats and surfaces; lV1 on its flat and on the left surface) | 6 tests pass: every conversion, dialog and Set Group state as MATLAB's (with the documented fixes reproduced by `matlab=True`) |
| File / Edit items: Use current scan, Export surface, Import ROI, Dicom Info, Copy / Paste sform, the Transforms dialogs (session 11) | transcriptions of the MATLAB code (readdicomheader on a dump of every kind of line, mlrExportOFF's text, importROI's conversions); the example session's dicomInfo; filemenu_check.m (his runs, 2026-11-30 afternoon: made again at 14:33 after part A had failed in MATLAB on the dump's CRLF line) | 12 tests pass: readdicomheader on the whole dump and on each of its 26 lines (2 fail alone in MATLAB, as the port's matlab=True), the three dumps MATLAB fails on, Use current scan, Dicom Info's cases (scan 2's leftover auxParam cleared now; 'none' and viewGet 3d of the blank dump as MATLAB's), Import ROI, Copy / Paste sform, the Transforms dialogs, Export surface |
| File > Print... (session 11) | strel's published neighbourhoods (strel('disk',5): 69 pixels in 9 x 9, 6 strels of 18), brute-force morphology, a statement-by-statement transcription of getROIPerimeterRGB; mrprint_check.m (his run, 2026-11-30) | 7 tests pass (his run of 18:14, after the script's part C had never run: part B's deleteView cleared MLR): the morphology, upSample/upBlur/blur, getROIPerimeterRGB's 14 cases; all 11 printed images equal MATLAB's to 3.3e-16 (flat, volume, non-square flat; smoothed outlines, upsampling, a mask by ROI), the ROI lines, labels, titles, colour bars and dialog rows as MATLAB's; the four whichROIisMask cases MATLAB fails on fail in matlab=True too; the documented fixes (and the colour bar labels' blanks) are the only differences |
| Window > New Window (session 11) | Qt-free routing and busy-window tests (tests/test_windows.py), GUI tests with two windows (his runs, 2026-11-30: they pass after d921b97 and 9360da3's test fix) | -- |
| Edit Stimfile (session 11) | hand computations of makeTraces.m; the 7T session's ten stimfiles; a save round trip read back by getTaskParameters' logic; Save's writer on hand-built, compressed and MCOS-holding MAT files; editstimfile_check.m (his run, 2026-11-30) | 10 tests pass (after 226e081: the R2025a+ default colour of the trigger line, the figure size R2025b chooses, the automatic y limits' interval counts) |
| View in mlrVol (session 11) | transcriptions of mlrVol.m (every pixel of every view maps back to its voxel, six kinds of qform); mlrvol_check.m (his run, 2026-11-30) | 8 tests pass (after 226e081: two steps' second row redrawn outside the harvested figure compared on row 1; adjustAlignment without MATLAB's assumed error) |
| Concatenate's projectOutMeanVector, mrDispOverlay, projectOutMeanVectorPlot (session 11 part 2) | literal transcriptions of projectOutMeanVector.m and concatTSeries' order inside the tests (synthetic sessions: warped, unequal runs, concatenations of concatenations, ROI and whole-scan targets), GLM_v2's noise model applied to the voxels' input (float32 precision); projection_check.m (his run, 2026-11-30 afternoon: 11 concatenations, the dialogs, 18 figures) | 14 tests pass (after 765e537: warpAffine3's 1e-8 edge move reproduced -- the warped concatenation's data then equal MATLAB's to the bit, its projection magnitudes to 3e-13 --; the legend's trailing blank) |
| makeFlat's 3-D viewer (session 11 part 2) | makeFlatFromRadius on the example subject against an independent Dijkstra and patch cut (distances bit for bit; radii 75, 45, 1, below eps); makeFlat's params unchanged (tests/test_makeflat.py); flatviewer_check.m (his run, 2026-11-30: A the radius patches, B mrFlatViewer driven through its dialog, C a real flat's view states) | 5 tests pass: A bit for bit; B and C the same pictures at every step (the test now reads MATLAB's camera with its YDir) |
| pRF (v2): the stimulus redraw (session 12 parts 5-8) | prf_check.m part A (his runs, 2026-12-02 12:53 and 16:04: MATLAB R2025b, mgl 3) | the port's 'metal' renderer equals MATLAB's redraw on stim04-07: 0 of 3,483,648 pixels differ each; the saved mgl 2 images against the 'opengl' renderer: 0.007-0.040 % (docs/differences.md) |
| pRF (v2): the fitting core and the application (session 12 parts 5-8) | prffit_check.m and prf_check.m (his runs, 2026-12-02 15:36 and 16:04) | HRFs, model files, scaleAndOffset, filtering, residuals to 1e-11-1e-12; fminsearchbnd, lsqnonlin; 26 voxels x 3 algorithms and 7 rfTypes x 5 voxels within the derived tolerances (tests/test_prf_fit_reference.py); pRF_DoG_CSS.m directly; the probe = the original pRFFit; stim cells, dialogs, pRF on both groups, pRFPlot, getVoxelRestriction (tests/test_prf_reference.py) |
| interpolation: the Inf rules inferred from F2e (session 12 part 6) | interp_check.m part F2f (his run, 2026-12-02 12:49) | every probe as inferred |
| setStimfile, groupInfo's text, scanInfo's stimfile rows (session 15 part 3) | setstimfile_check.m (his run, 2026-12-05 15:31: MATLAB R2025b, the lab's gru setStimfile.m) | 25 tests: groupInfo's printouts, setStimfile's text and saved links in 22 cases (its traps as predicted, the port's fixes compared case by case), scanInfo's rows -- after one fix (an unknown group's two lines, session 15 part 4) |
| loadROITSeries with every option, getROICoordinates' struct form, getROICoordinatesMatching, getArgs (session 15 part 5) | loadroitseries_check.m (his run, 2026-12-05 21:43: MATLAB R2025b, mgl's disppercent on his path) | 85 tests over 87 cases: printouts line by line, every field of every struct returned (coordinates, time series, transforms, concatInfo, framePeriod, nFrames), MATLAB's 19 crashes, the matlab=True switches, MATLAB's side effect on the view's ROIs -- after the port's progress line followed mgl's disppercent |
| getStimvol's stimfiles of every kind (event times, AFNI, stimvol, mgl), concatenations, averages, volTrigRatio, supersampling (session 16) | stimvol_check.m (his run, 2026-12-06 12:52: MATLAB R2025b) | 55 tests over 52 cases: stimvols, names, durations and messages as MATLAB's; MATLAB's misplaced events for a run without a stimfile and its 11 crashes, each where predicted; an average whose stimfiles differ: MATLAB's events, the port's warning added |
| mrDispOverlay's installs and returns, getMLRView, evalargs' option strings (session 18) | dispoverlay_check.m (his run, 2026-12-08 10:17: MATLAB R2025b) | 71 tests over 66 cases: every overlay and analysis field, the saved file and its variable, the view afterwards, the messages (mgl's disppercent with a warning inside it), MATLAB's 10 crashes and its own error, each where predicted -- after a second review corrected three predictions before his run |

