# HANDOFF — status for the next working session

Read this first when resuming (e.g. in a new Claude session on another machine). Then read
PLAN.md (scope/phases), notes/05_phase1_design.md (coding conventions for view_get/view_set),
docs/differences.md (deliberate MATLAB deviations), and notes/01–04 (specs from MATLAB source).

Last updated: 2026-11-20 (second session: mlrImage + loadAnat, mrLastView restore/save, mrInit, phase1_check written).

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
- Preferences come from `~/.mrDefaults.mat` (user currently has none -> mrGetPref defaults).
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
4. **validation/phase1_check.m** -- WRITTEN, waiting for the user's MATLAB run. Design:
   `validation/phase1_steps.txt` (viewSet/loadAnat steps + dump points) and
   `validation/phase1_probes.txt` (~100 viewGet calls per dump) are read by both
   phase1_check.m and tests/_phase1.py (same token grammar). MATLAB opens the session with the
   real mrOpenWindow (window closed afterwards without mrQuit, so mrLastView.mat is not saved)
   and writes validation/reference_phase1.mat; part 2 runs mrInit on a synthetic folder it
   creates in validation/out/mrinit (both git-ignored). tests/test_phase1_reference.py replays
   with `mr_open_window(figure=1.0)` (MATLAB has a window, so figure-gated viewSet branches run)
   and reports every difference. The comparison was dry-run with a fake Python-made reference
   (0 diffs; a single perturbed value is reported). Next: user runs it; fix the differences it
   reports (expect some: e.g. plugins installed by mlrPlugin in MATLAB, return-type
   conventions). Then an independent review, then commit -> Phase 1 done.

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
  R2022b, NIH vision lab (MGL/EyeLink toolchain).
