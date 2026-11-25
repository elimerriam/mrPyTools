# 07 — Design review (2026-11-23)

Two independent, read-only reviews of the overall design were run with an identical brief (the
constraints in HANDOFF.md's "Decisions agreed"), one on Claude Fable 5.2 and one on Claude Opus 5.5,
to find out (a) which structural changes are worth making and (b) whether the stronger model finds
more. This note merges the two reports. Claims marked [checked] were verified against the code;
file:line references are as of commit 0967456.

Both reviews' verdict: the parts that decide whether results can be trusted are well built (the
MAT layer, the viewGet/viewSet registry, Qt-free GUI logic, FigureSpec interrogators, the MATLAB
validation harness, docs/differences.md). The weaknesses are structural and have one cause: the
code grew file by file from a v1 scope of "viewer + corAnal" to event-related, GLM, motion
compensation, averaging, concatenation and tsstats without the scaffolding that growth needs. All
of it gets more expensive with GLM_v2 (~11,700 MATLAB lines) and pRF, so both say: do it first.

## Recommended by both (similar ranking)

1. **One analysis contract / registry.** Adding an analysis means editing 5-7 places: the Analysis
   menu (gui/mainwindow.py:406-419), the `_ANALYSES` table (1012-1018), an if/elif on
   `analysis.type` for Recompute (1060-1073), dialog hooks on `mlr` (core/mlr.py:74-76;
   `eventrelated_dialog`/`glm_dialog` are never installed by the GUI), `INTERROGATORS`
   (plot/interrogators.py), `RECONCILE_FUNCTIONS` (analysis/reconcile.py; `register_function` is
   never called) and two colormap tables. Every driver repeats dialog -> reconcile -> slice loop ->
   install -> refresh -> save. Proposal: an `AnalysisType` record (type, menu path, get_params,
   compute, install, reconcile/merge functions, interrogators, colormaps) from which the menu,
   Recompute and feval are built; later the plugin loader. 1-3 days.
2. **prepare / compute / install, with compute off the GUI thread and a Cancel button.** Analyses
   run synchronously on the GUI thread (event-related 80 s and 2 GB, GLM 56 s); the progress dialog
   has no Cancel and calls processEvents(), so the zero-delay refresh timer can run mid-analysis
   on a half-updated view. compute gets plain data (paths, params, stimvols) and never touches
   `mlr`, a view or Qt; a thread or process pool runs it (pRF's parfor). Numbers stay bit-identical
   because compute calls the same functions on the same arrays. Hard trigger: before pRF.
3. **A UI-services interface instead of global hooks; logging; tracebacks.** `mlr` carries 10
   declared GUI callbacks plus 4 read with getattr (`gui_state`, `update_interrogator`,
   `on_current_overlay_changed`, `function_exists` -- the last two never set); the window installs
   and resets them by hand; `mlr.ask` changes meaning with its argument types; viewGet reads widget
   values from `mlr.gui_state`, so scripted results depend on whether a window is open (MATLAB does
   this too, but it is not needed for file compatibility); closing a window closes the session.
   Errors reach the user as an 8-second status-bar line with no traceback, and nothing uses
   `logging` -- costly when failures are diagnosed from screenshots. Proposal: a `UserInterface`
   protocol (a strict headless version for tests, a Qt version per window), one `report_error()`
   with a Details pane and a log file, `mlr.disp`/`mlr.warn` on top of `logging`.
4. **Layering, and one home for MATLAB-behaviour helpers ("mlab").** Packages import each other in
   cycles (io<->core, core<->analysis, core<->render, analysis<->edit), papered over by ~150
   function-level imports. MATLAB's round exists 7 times; six copies use floor(abs(x)+0.5), which
   is wrong for 0.49999999999999994 and 2^52+1 [checked; edge cases only]. The two colormap ports
   disagree when numColors is not divisible by 3, e.g. overlapCmap rows 85/169 at 256 colours
   [checked; MATLAB itself errors there]. Proposal: a bottom `mlab` module (round, colon, num2str,
   isequal/isempty/length, cells, struct arrays, colormaps), packages arranged by dependency, and a
   small test that fails on an import in the wrong direction.
5. **Enforce the rule the caches rely on.** Six module-level caches keyed on id() are correct only
   if stored arrays are replaced, never modified in place; nothing enforces that, and
   close_session clears none of them. Proposal: mark stored arrays read-only when loaded or
   installed (in-place edits then fail loudly), one cache registry with clear_all(), and later
   per-view change counters.

## Found by one reviewer only

- Fable: the GUI's surface-geometry key stored ids without references, so a reused id could show
  a stale mesh [checked; fixed in 81e589f]. glmContrastPlot converted the whole ehdr to float64
  once per ROI voxel [checked; fixed]. `isanalysis`/`isoverlay` deep-copy whole analyses on every
  install and group switch (MatStruct.copy() is deep by default; ~400 MB for the 7T erAnal)
  [checked; fixed in 3e3c074]. view_get costs ~50 us a call against 1.6 us for direct access, and the clip
  min/max is recomputed twice per user action [open]. Make validation status checkable: report
  skipped validation suites, a `--require-reference` option, a committed manifest of reference
  files (SHA-256, MATLAB version, mrTools commit), an ARCHITECTURE.md enforced by tests [open].
  Guard mrSession.mat against a second writer (MATLAB and Python open on the same session) [open].
  Split the renderer into stages with explicit cache keys before considering a GPU renderer.
- Opus: the test suite read the real ~/.mrDefaults.mat [checked; fixed in 81e589f]. core/xforms.py
  de-duplicates warnings by the id() of objects it does not keep alive [fixed in 3e3c074]. FigureSpec will need
  image panels and buttons for pRF and GLM_v2 plots. Decide the validation rule for
  non-deterministic analyses before porting them (pRF's lsqnonlin/fminsearch, permutation
  statistics): model and objective bit-exact, fitted parameters within the fit tolerance,
  permutation statistics compared as distributions with seeded runs reproducible.
- Both: saveAnalysis's Merge with an unported merge function (e.g. pRFMergeParams) silently kept
  only the new scans [checked; fixed in 81e589f].

## Considered and rejected by both

Typed dataclasses instead of MatStruct (files must round-trip exactly); an explicit Session object
passed everywhere (one session per process is what mrLoadRet users expect); a 0-based Pythonic
API (would mean re-validating everything); a GPU renderer now (a float32 shader cannot match the
double-precision MATLAB output); a reactive/observer model; relaxing bit-exactness.

## How the two reviewers compared

Same diagnosis and nearly the same ranking. Fable reported more concrete defects (four unique
ones, all verified); Opus reported two unique verified issues plus the forward-looking validation
rule, and made one false claim (that the colormap copies are identical -- true only at the
default 96 colours). One run each, at default settings, so weak evidence. The same day a Fable
sub-agent also did the statistics audit (docs/differences.md, section "Statistics audit of mrTools"); its findings checked
out.

## Proposed sequence (all five steps done and GUI-tested, 2026-11-25)

Each step is its own commit and must keep every MATLAB reference test green:

1. **Done (b04babf)**: `mlab` module, one copy of each helper (fixes the round edge cases, unifies
   the colormaps). The import-direction test and the wider layering (moving load_tseries/load_anat
   out of io, reconcile into the model layer, the analysis<->edit cycle) are not done yet; they fit
   naturally with step 3.
2. **Done (fc095a2), GUI-tested**: core/ui.py's UserInterface/HeadlessUI behind `mlr.ui`
   (the old `mlr.warn/ask/...` names forward to it, so call sites and test patches are
   unchanged); logging and a log file; every caught GUI error opens a dialog with the traceback;
   an autouse fixture gives each test a fresh headless UI. Not done: migrating call sites to the
   explicit methods, and moving viewGet's reads of GUI widget state (`gui_state`) onto the view.
3. **Done (7bf60e1), GUI-tested**: src/mrpytools/plugins/ (AnalysisType and MenuCommand
   records, builtin.py registering everything, load_plugins); the Analysis menu, Recompute
   (keyed on guiFunction), interrogator lookup and feval are built from it. Not done: the
   'selectedPlugins' preference, colormaps in the registry, overlay-level merge guard.
4. **Done (d9467a1), GUI-tested**: core/jobs.py (prepare/compute/install, Qt-free
   JobRunner) and gui/jobs.py (compute in a thread, results delivered by a queued signal); corAnal,
   eventRelated, eventRelatedGlm and timeSeriesStats run in the background with a working Cancel;
   one job at a time. Motion compensation, Average and Concatenate stay synchronous.
   tests/_legacy_drivers.py keeps the old drivers to prove the split bit-identical -- update or
   drop it when a driver's numbers are changed on purpose.
5. **Done (3e3c074)**: cache registry (core/memo.py) cleared on close; strict read-only stored
   arrays in the test suite (found no in-place edits, but found and fixed a latent compute_base
   stale-entry bug and several structs edited in place); shallow-copying validators (installing
   the 7T erAnal: 833 ms / 414 MB -> under 1 ms / 0 MB).

Steps 2-4 touch gui/, which cannot run in the sandbox, so each needs a GUI test run on the Mac.
Then GLM_v2 and pRF on top.
