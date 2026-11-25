# HANDOFF — status for the next working session

Read this first when resuming (on any machine, in a new Claude session). The rest of the project
documentation: README.md (install, and the exact MATLAB commands of every validation script),
PLAN.md (the original plan and phases; scope and architecture have moved on, see below),
notes/07_design_review.md (the current architecture and why), notes/05_phase1_design.md (code
conventions, including how an analysis, interrogator or menu command is written and registered
now), notes/06_gui_plan.md (GUI decisions), docs/differences.md (every deliberate deviation from
MATLAB, and the statistics audit), notes/01–04 (specs extracted from the MATLAB source),
docs/gui_mockup.html (interactive replica of the MATLAB window).

Last updated: 2026-11-25, end of the seventh working session (2026-11-23 to 25).

## Start here (a fresh session)

1. Read this section, "Where things stand", "Open items" and "How we work". The rest is reference.
2. Ask the user what to work on; suggest from "Open items". Pending answers from him are listed
   first there.
3. Connect the folders you need (request_cowork_directory; only ~/proj/mrPyTools is mounted at
   the start): `~/proj` (the MATLAB source at ~/proj/mrTools, and the venv the sandbox's pytest
   needs), `~/dataLocal/s001720171026`, `~/dataLocal/CB_data/CBPatient4_7T_20240228_scan3/
   CBPatient4_20240228_scan3` and `~/dataLocal/freesurfer`. **Never** connect the NFS path
   `/System/Volumes/Data/misc/...` (listing it hung the sandbox's file share for good), and never
   `/home/...`: the user's home is `/Users/merriamep`, and /home can be a network automount.
4. Run the tests in the sandbox with `bash <mnt>/mrPyTools/tools/sandbox_tests.sh` (see "Running
   the tests"): `setup` once, then the parts `a-f`, `g-m`, `n-z` as three separate shell commands.
   At the end of session 7: 812 passed, 27 skipped, with the four data folders connected. (With
   ~/proj connected the repository is also visible as `<mnt>/proj/mrPyTools`; it is the same
   folder, and the script works from either.)
5. Git: the sandbox cannot push; the user pushes from the Mac. Before the first commit, ask for
   delete permission on the repository (allow_cowork_file_delete with the sandbox path
   `<mnt>/mrPyTools/.git/index.lock`), then `rm -f .git/index.lock` before each commit; commit as
   `-c user.name=merriamep -c user.email=merriamep@nih.gov`. `git rev-list --count
   origin/main..HEAD` shows how many commits the user still has to push (0 = pushed).

## Session 8 (2026-11-25, in progress)

Agreed with the user at the start (don't re-ask):

- Scope: "smaller ports + infra" plus **every item of the Plots menu** (Display EPI Images
  included). Order, one Fable agent and one commit per step, pairs in parallel on disjoint files:
  1A registry-built menus (Plots, Edit, File, Overlays, not only Analysis) + FigureSpec image
  panels and click handlers + `mlr.ui.show_figure` + Mean Time Series / Mean Fourier Amp / Motion
  Correction Matrices / Calculate Distance, in parallel with 1B validation status made checkable
  (named skipped reference suites, `--require-reference`, a reference-file manifest), a guard
  against MATLAB and Python writing mrSession.mat, and the distortion checkbox; 2A Display EPI
  Images + Spike detection, in parallel with 2B searchForVoxel, Select Plugins, Edit > Scan items;
  3 File > Import/Export + Combine/Transform Overlays; 4 Flat/Surface Viewer + 3D Viewer last.
- Interactive plot windows (mlrDisplayEPI, mlrSpikeDetector; later GLM_v2/pRF plots): **extend
  FigureSpec** (image panels, click handlers) driven by modeless params dialogs as in MATLAB, all
  logic Qt-free; not bespoke Qt windows.
- makeFlat's distortion readout: a **checkbox, off by default**; a distortion map chosen as
  baseValues computes it regardless.
- The GUI checks of makeFlat's new methods and of Import FreeSurfer subject...: not tried yet.
- tools/sandbox_tests.sh now uses per-user paths (/tmp/pp-UID): the VM and its /tmp outlive a
  session, and the next session runs as another user who cannot read the old /tmp/pp.

Progress (commits, all GUI parts untested on the Mac so far):
- 6e9e8a5 steps 1A+1B: registry-built menus (Plots, Overlays, File > Import/Export, Edit > Scan,
  Edit's Select Plugins), FigureSpec images/handlers + `mlr.ui.show_figure`, Mean Time Series,
  Mean Fourier Amp, Motion Correction Matrices, Calculate Distance; MATLAB-reference status at
  the end of every pytest run + `--require-reference` + validation/reference_manifest.json; the
  mrSession.mat second-writer guard; makeFlat's measureDistortion checkbox.
- 6ddc977 steps 2A+2B: Display EPI Images, Spike detection (background job), searchForVoxel
  (with continuous mode), Select Plugins (shared ~/.mrDefaults.mat protected), Edit > Scan
  (Add/Copy/Paste/Delete Scan, Link/Unlink Stimfile).
- cf8c95b: four independent Fable reviews of the above, all findings fixed (session safety on
  a declined save and at quit; Delete Scan's auxParams shift -- a MATLAB data error, now fixed,
  `mrpytools check-session` reports affected groups; plot numbers under the MATLAB switches;
  graph-window behaviour), plus step 3b Combine/Transform Overlays (14 functions, a MATLAB
  expression evaluator, numpy special functions, five statistics errors fixed with switches).
- Sandbox at cf8c95b: 1090 passed, 54 skipped. New MATLAB check scripts waiting to be run:
  plots_check, spikes_check, combine_check (README.md has the commands).
- Next: 3a File > Import/Export, 4a Flat/Surface Viewer (a Qt-free 3-D scene spec drawn by one
  vispy window, the natural extension of the FigureSpec decision), then 3D Viewer (renderIn3D).

## Where things stand

| area | status |
|---|---|
| 0 — MAT/NIfTI I/O, session files, transforms | done, validated against MATLAB (phase0_check); its reference file is missing on this machine now, see Open items |
| 1 — view model, all of viewGet/viewSet, loadAnat, mrLastView, mrInit | done, validated (phase1_check: every probe matches) |
| 2 — numpy reference renderer (refreshMLRDisplay without graphics) | done, validated (phase2_check: 14 renders, 0 pixels beyond tolerance, also after the display caching) |
| 3 — PySide6 + vispy GUI | main window, interrogators, dialogs and menus, multi-axis 2x2 and 3-D (the 3-D panel first drew after c5e51f3), error dialogs with tracebacks and a log file: all GUI-tested on the Mac. 3.3 (GPU renderer) not needed so far |
| 4 — ROIs (create/draw/edit/combine/restrict/undo/save/load) | written and in daily GUI use; Qt-free parts tested; phase4_check (comparison with MATLAB) **never run** |
| 5 — flats and surfaces | display and interaction done and validated. File > Base anatomy > Import surface / Import FreeSurfer subject... / Import flat; the makeFlat interrogator with three flattening methods (below). Flat/Surface/3D viewer windows and the import dialogs' 3-D previews not started; phase5_check **never run** |
| 6 — analyses | corAnal (validated: recomputing both Retinotopy scans reproduces the stored corAnal.mat, co 2.3e-10, amp 1.1e-13, ph 3.3e-12), event-related deconvolution (r2 bit-identical over 686,974 voxels), canonical-HRF GLM and contrasts (<= 3e-14), timeSeriesStats, averageTSeries, concatTSeries, motion compensation (~1e-13, validated 2026-11-21). These four run in the background with Cancel: corAnal, event-related, GLM, timeSeriesStats |
| interrogators | timecoursePlot, corAnalPlot, timeSeriesStatsPlot, eventRelatedPlot, glmContrastPlot, makeFlat |
| 8 — surface import | .off (surfRelax) import and direct FreeSurfer import (no FreeSurfer binaries: mri_convert done in Python), both validated on real data; MATLAB's FreeSurfer surface offset corrected by default |
| makeFlat / flats | importFlatOFF and mrFlatMesh reproduce MATLAB (all 20 MATLAB-made patches; the stored flat bases exactly, image included). New: conformal and distance-preserving flattening of the same circular patch, with a distortion readout (953166b) |
| restructuring (notes/07) | all five steps done and GUI-tested: `mlab` helpers, memo-cache registry and strict arrays, `mlr.ui` interface with logging, the plugins registry, background jobs |
| 7 — polish | not started (PLAN.md §4) |
| not ported | GLM_v2's newGlmAnalysis, pRF, mrAlign, the searchForVoxel interrogator, Combine/Transform Overlays, File > Import/Export, Edit > Scan items, Plots > Mean Time Series / Mean Fourier Amp, Select Plugins, viewer windows |

## What session 7 did (2026-11-23 to 25)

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

## Open items

### Awaiting the user

- The push: at the end of session 7, 14 commits (from 7bf60e1 on) were waiting to be pushed and
  the user was about to push them. Check with `git rev-list --count origin/main..HEAD`.
- GUI check of makeFlat's new flattening methods (953166b) in the window. Click path, on a copy of
  the example session: load a surface base (File > Base anatomy > Load: Anatomy/0017b_left_WM.mat,
  or Import surface from ~/dataLocal/freesurfer/s0017b/surfRelax), turn on Plots > Interrogate
  Overlay, type or pick makeFlat in the interrogator field, click a point on the cortex; in the
  second dialog pick flattenMethod (mrFlatMesh / conformal / distance-preserving) and baseValues
  (curvature, thickness, area or angle distortion). Expect a progress bar with Cancel, then the new
  flat as the current base, `<name>_conformal.off` / `_distance.off` written beside MATLAB's
  patches, and a one-line distortion summary in the status bar. Not reported yet.
- Whether to make the distortion readout optional: it adds 1-11 s to plain mrFlatMesh flats
  (geodesic neighbours). Offered, no answer yet.
- "Import FreeSurfer subject..." in the window: the surfRelax import was confirmed ("works"), this
  path not explicitly.
- Optional, his call: telling the mrTools maintainers about the FreeSurfer surface offset,
  makeFlat's start-point offset and the statistics errors (all in docs/differences.md).

### MATLAB-side validation (needs MATLAB R2025b on the Mac, mrTools on the path)

The check scripts are functions; README.md has each procedure in full. They write git-ignored
`validation/reference_*.mat` files that the skipped reference tests then use.

- ROIs and flats/surfaces were never compared with MATLAB (11 tests skip). With mrLoadRet not
  running and the Image Processing Toolbox installed:
  `addpath ~/proj/mrPyTools/validation; phase4_check('~/data/s001720171026');
  phase5_check('~/data/s001720171026')`, then `python -m pytest tests/test_phase4_reference.py
  tests/test_phase5_reference.py -s`. Phase 4 takes a second pass: that pytest run writes ROI
  files to validation/out/phase4/py_*.mat; run phase4_check once more so MATLAB loads them, then
  pytest again (test_matlab_reads_python_rois).
- `reference_phase0.mat` and `reference_motion.mat` are missing from this machine (both were
  validated in earlier sessions; 11 tests skip): `mrpytools roundtrip ~/data/s001720171026
  /tmp/s0017_pycopy` in the venv, then in MATLAB `phase0_check('~/data/s001720171026',
  '/tmp/s0017_pycopy')` and `addpath(genpath('~/proj/mrTools')); motion_check`.
- Load files written by mrPyTools in mrLoadRet: corAnal.mat, erAnal.mat, glmAnal.mat (File >
  Analysis > Load), a saved surface base and makeFlat flats including `_conformal`/`_distance`
  (File > Base anatomy > Load). Writing files MATLAB can read is an agreed constraint, and it has
  never been checked for analyses.

### Development candidates (roughly in the order they'd pay off)

1. FreeSurfer's `mris_flatten` as a fourth flattening method, the reference to compare against
   (FreeSurfer is installed on the user's Mac; he did not pick it this time). One registration in
   flatmesh/methods.py: write the cut patch as a FreeSurfer surface + `.patch.3d`, run
   `mris_flatten -distances 7 12` in the compute stage (killed on Cancel), read the flat back.
2. GLM_v2's newGlmAnalysis as a plugin (plugins/registry), with glmPlot; fix the unported
   statistics errors listed in docs/differences.md ("Statistics audit of mrTools") while porting;
   getr2timecourse (the "Compute error bars" button). Its plots need FigureSpec image panels and
   buttons (notes/07).
3. pRF as a plugin. Agree the validation rule for non-deterministic fits first (proposal in
   notes/07: model and objective bit-exact, fitted parameters within the fit tolerance, seeded
   runs reproducible).
4. Viewer windows: Flat/Surface/3D viewers (Phase 5), the 3-D previews of mrSurfViewer/
   mrFlatViewer in the import dialogs, surfaces in the multi-axis 3-D panel.
5. Smaller ports: the searchForVoxel interrogator (in the defaultInterrogators preference), Plots >
   Mean Time Series / Mean Fourier Amp, File > Import/Export, Edit > Scan items, Select Plugins
   (the selectedPlugins preference -> plugins.load_plugins), Combine/Transform Overlays, surface
   and slice contours, motion compensation's cubic/spline warps, projectOutMeanVector and
   crop-region picking with the mouse.
6. Open points from notes/07 not yet done: make validation status checkable (name the skipped
   reference suites, a `--require-reference` option, a committed manifest of the reference files
   with their SHA-256, MATLAB version and mrTools commit); guard mrSession.mat against a second
   writer (MATLAB and Python open on the same session); view_get's overhead (~50 us a call) and the
   clip min/max computed twice per user action; split the renderer into stages before any GPU
   work; an import-direction (layering) test; colormaps in the registry; a Merge guard for
   overlays; viewGet's reads of GUI widget state (`gui_state`) moved onto the view. From the
   makeFlat work: acting interrogators' `background` flag as a registry field.
7. Phase 7 polish (PLAN.md §4).

## How we work (validated in session 7)

- **Fable sub-agents implement, the main session reviews.** Each big step went to a Fable
  `general-purpose` sub-agent (Agent tool, `model: "fable"`; ~30-65 min and 440-740k tokens per
  step). The main session then ran the whole suite itself, read the diff and committed one step
  per commit with a detailed message. A brief states the goal, the files the agent owns and the
  ones it must not touch, the MATLAB sources and reference data to validate against, the rules
  (below) and the report wanted. Two agents can run in parallel on disjoint files; only one runs
  the whole suite. One Fable run died on an API 401 error before doing anything; a plain retry
  worked.
- **Rules every sub-agent brief needs**: no git at all (any git command can leave a
  `.git/index.lock` that only allow_cowork_file_delete can remove); never touch the NFS path;
  shell commands are cut off at ~180 s, so tests in parts; clean pytest's temporary directories;
  ~3.9 GB of RAM.
- **Independent review**: read-only review or audit sub-agents (`Plan` type) given the specific
  MATLAB files to read keep finding real bugs; tell them what is already validated.
- **Validate against MATLAB's own output first**: a stored analysis or file in an example session
  (erAnal.mat, corAnal.mat, flat bases, MATLAB-made .off patches) is a complete reference. If
  none exists, write a check script that calls mrTools' own functions and saves
  `validation/reference_*.mat` with `save(f,'ref')` (v7; mrpytools cannot read -v7.3), never
  one that runs an analysis driver, which would write into the user's session.
- **The GUI cannot run in the sandbox.** Every step that touches gui/ ends with the user running
  `python -m pytest -m gui tests/test_gui.py -rs` in the venv plus a short click-through list, and
  he pushes only after that. The GUI test fixture fails a test whose callbacks raised (error
  dialogs are recorded), so old hidden failures surface as test failures.
- **"Done" includes the GUI entry point**: the surface imports were finished as functions but
  their menu items were placeholders, and the user found out by trying. Say how a feature is
  reached in the window, or that it is API-only.
- Every deviation from MATLAB goes into docs/differences.md ("Fixed on purpose", "Kept on
  purpose", "Unavoidable", or a section per feature).
- The package uses numpy only (its own MAT-file layer, griddata, sparse solvers, Dijkstra): scipy
  is a compiled package the sandbox cannot get, so code that needs it could not be tested here.
  Tests use scipy for a few cross-checks when it is installed (pyproject's `test` extra). Not a
  decision the user made; ask him before adding a compiled dependency.

## Decisions agreed with the user (don't re-ask)

- Python + PySide6 desktop app; vispy for 2-D slices and surfaces (no PyVista).
- Read **and write** mrTools session directories so MATLAB keeps working on them.
- Scope: v1 was "viewer + corAnal only"; at the user's request the port has since gained
  event-related, GLM, motion compensation, averaging, concatenation, time-series statistics,
  surface/FreeSurfer/flat imports and makeFlat. Scope is set session by session; GLM_v2 and pRF
  are the next big candidates.
- GUI = mrLoadRet **as modified by GLM_v2**: same controls and rows, Qt layouts, native macOS
  look; **coordinate readout always visible** (clicks run the interrogator only when Interrogate
  Overlay is on). Shortcuts: mrLoadRet's Ctrl+key as Cmd+key, except Cmd-Q = Quit (Contiguous
  Voxels = Cmd-Option-Q) and Cmd-W = Close Window (Subtract Polygon = Cmd-Shift-W).
- Scripting API: `view_get(v,'curScan')` with MATLAB names and 1-based numbers, snake_case aliases.
- **MATLAB bug policy**: keep visible quirks; fix crashes and data errors. The test is "does it
  change a number a scientist reads off a plot or an overlay?" The user reads the MATLAB source
  critically and will challenge a reproduced "quirk". For data errors with real consequences:
  **fix by default, keep a switch that reproduces MATLAB, and provide a tool for existing data**
  (the FreeSurfer surface offset: `fix_freesurfer_offset`, `mrpytools fix-surface-offset`;
  makeFlat's start point: `fix_start_point`). Everything is listed in docs/differences.md.
- What the user sees should match his MATLAB as it runs (e.g. flats use matlabPyrTools' blur.m,
  which his MATLAB path picks; `blur_toolbox="mrTools"` for mrTools' own).
- FreeSurfer binaries are not required (mri_convert is done in Python). An optional feature may
  call FreeSurfer when it is installed (the mris_flatten idea).
- The architecture after the restructuring (notes/07, notes/05): MATLAB-behaviour helpers live in
  `mlab`; anything the core asks of the user goes through `mlr.ui`; an analysis, interrogator or
  menu command is one registration in `plugins/`; analyses run as prepare/compute/install with
  compute in the background; tests run with stored arrays read-only (strict mode).
- Import name `mrpytools`; repo github.com/elimerriam/mrPyTools (`~/proj/mrPyTools`).

## Facts about the user's setup

- MATLAB **R2025b**; tcsh; NIH vision lab. Prefers concise answers with exact commands to run.
  Wants design-level judgment too, not only the next port.
- Home `/Users/merriamep`. FreeSurfer is installed on the Mac. mrPyTools' venv: `~/proj/mrPyTools/
  .venv` (Python 3.13). The GUI writes its log to `~/Library/Logs/mrpytools/mrpytools.log`.
- Data (local copies; the originals of the FreeSurfer subjects are on the NFS mount):
  `~/data/s001720171026` -> `~/dataLocal/s001720171026` (retinotopy, corAnal, two MATLAB-made flat
  bases); `~/dataLocal/CB_data/CBPatient4_7T_20240228_scan3/CBPatient4_20240228_scan3` (7T
  event-related, carries MATLAB's erAnal); `~/dataLocal/freesurfer/s0017b` (1 mm) and
  `CBPatient4_7T` (0.7 mm): FreeSurfer subjects with MATLAB-made surfRelax folders and flat
  patches. `~/dataLocal/freesurfer/s0108cm/surfRelax` is a symlink into Box: leave it alone.
- `~/.mrDefaults.mat` sets e.g. magnet 'GE Discovery MR750', coil 'Nova Medical 32-channel',
  pulseSequence 'epi', selectedROIColor 'black' (the tests use MATLAB's defaults instead). MATLAB's
  selectedPlugins = Default, GLM_v2, mlrAnatomy, pRF, pRFNext, gru, pRFv2.
- On the Mac the vispy canvas did not deliver hover moves; the readout uses Qt hover events.

## Running the tests

On the Mac (tcsh):

```
cd ~/proj/mrPyTools
source .venv/bin/activate.csh
rehash
python -m pytest -rs                           # everything, GUI tests included
python -m pytest -m gui tests/test_gui.py -rs  # GUI tests only
```

The tests find the data in the places above by default. Elsewhere set `MRPY_TEST_SESSION`,
`MRPY_TEST_ER_SESSION`, `MRPY_TEST_SURFRELAX` (.../s0017b/surfRelax) and `MRPY_TEST_FREESURFER`
(.../CBPatient4_7T); `MRPY_TEST_ER_FULL=1` checks every slice of the 7T event-related analysis.
tests/conftest.py sets `MRPY_STRICT_ARRAYS`, `MRPY_MRDEFAULTS` and `MRPY_LOG_FILE` itself. If
test_gui.py reports only "1 skipped", the venv is not active.

In the Claude sandbox (Ubuntu VM, Python 3.10, no pytest, no PyPI): `bash <mnt>/mrPyTools/
tools/sandbox_tests.sh setup` once per VM boot (it copies pytest from the Mac's venv, and tomli/
exceptiongroup from ~/proj/mrtools-python's venv, into /tmp/pp), then `... a-f`, `... g-m`,
`... n-z` as three separate commands, or `... tests/test_x.py -k name -x`. The script finds the
connected data folders and cleans pytest's temporary directories. Expected at the end of session
7: 230 + 295 + 287 = 812 passed, 27 skipped (22 for the missing phase0/4/5/motion reference files,
4 cross-checks against scipy, which the sandbox lacks, and the Qt tests). pytest's short summary
shows only the first line of an assertion message: re-run a failing test with `-x` to see all of it.

## Setting up another machine (e.g. home)

1. Code: `git clone https://github.com/elimerriam/mrPyTools.git ~/proj/mrPyTools` (or `git pull`).
2. Python env (tcsh):
   ```
   cd ~/proj/mrPyTools
   python3 -m venv .venv
   source .venv/bin/activate.csh
   pip install -e '.[test,gui]'
   rehash
   python -m pytest              # data/MATLAB tests skip until steps 3-5
   ```
3. Example session (3.7 GB, not in git; master copy in Box):
   ```
   mkdir -p ~/data
   rsync -a --exclude MotionComp ~/Library/CloudStorage/Box-Box/data/otopy/s001720171026/ ~/data/s001720171026/
   ```
   Open the GUI with `python -m mrpytools.gui ~/data/s001720171026 --read-only` (without
   --read-only, quitting saves mrLastView.mat, and the tests rely on the original file). The 7T
   session goes to `~/dataLocal/CB_data/CBPatient4_7T_20240228_scan3/CBPatient4_20240228_scan3`
   (ask the user where its master copy is).
4. FreeSurfer subjects, local copies of what the tests and imports need (from the NFS mount, on
   the Mac, never from the sandbox):
   ```
   mkdir -p ~/dataLocal/freesurfer/s0017b ~/dataLocal/freesurfer/CBPatient4_7T/mri
   set FS = /System/Volumes/Data/misc/data58/merriamep/data/freesurfer
   rsync -a $FS/s0017b/surfRelax $FS/s0017b/surf $FS/s0017b/mri ~/dataLocal/freesurfer/s0017b/
   rsync -a $FS/CBPatient4_7T/surf $FS/CBPatient4_7T/surfRelax ~/dataLocal/freesurfer/CBPatient4_7T/
   rsync -a $FS/CBPatient4_7T/mri/T1.mgz ~/dataLocal/freesurfer/CBPatient4_7T/mri/
   ```
5. MATLAB reference files (git-ignored `validation/reference_*.mat`): the work Mac has
   reference_glm, reference_phase1 and reference_phase2 (copy them); the others have to be made
   with the check scripts in MATLAB (see "MATLAB-side validation" and README.md).
6. mrTools source (for porting): `~/proj/mrTools` (github.com/justingardner/mrTools).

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
| importFlatOFF | the session's two stored flat bases | files byte-identical; coordinates within 8.6e-14 voxel |
| mrFlatMesh / makeFlat | the 20 MATLAB-made patches | vertex sets and triangles identical; 19 files byte-identical (but for the parent path line) |

## Archive: notes from sessions 1–6

Kept for reference. Their open items have been merged into "Open items" above; where these notes
say something is "not done" or "to run", check that list first. Two things here are no longer how
the code works: the analysis drivers described below (cor_anal, event_related,
event_related_glm) are now thin wrappers over prepare/compute/install stages registered in
plugins/builtin.py (d9467a1): model a new analysis on those and on notes/05, not on these notes.
And not every interrogator returns a FigureSpec any more: makeFlat acts, in the background.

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
