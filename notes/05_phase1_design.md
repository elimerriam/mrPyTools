# 05 — Phase 1 design: View model, view_get / view_set

Conventions every ported viewGet/viewSet case must follow. The framework is in
`src/mrpytools/core/{mlr,registry,view,caches,memo,ui,jobs}.py` -- read those first. (Not to be
confused with core/registry.py, the viewGet/viewSet handler registry: the *analysis* registry is
`plugins/registry.py`, last section.)

## Where things live

| MATLAB | Python |
|---|---|
| `global MLR` | `from mrpytools.core.mlr import mlr` |
| `MLR.homeDir`, `MLR.session`, `MLR.groups` | `mlr.home_dir`, `mlr.session` (MatStruct), `mlr.groups` (MatStructArray, always) |
| `MLR.groups(g).scanParams(s)` | `mlr.groups[g-1].scanParams[s-1]` (scanParams/auxParams are MatStructArray or `None` for an empty group) |
| `MLR.views{n}` | `mlr.views[n-1]` (a `View`, or `None` once deleted) |
| `view.<field>` | `v.s.<field>` (`v.s` is the MATLAB view struct) |
| `view.analyses{a}` | `v.s.analyses[a-1]` (Python list) |
| `view.baseVolumes(b)` / `view.ROIs(r)` | `v.s.baseVolumes[b-1]` / `v.s.ROIs[r-1]` (MatStructArray; `len()` for numel) |
| `view.loadedAnalyses{g}` | `v.s.loadedAnalyses[g-1]` (list, may be shorter than nGroups → treat missing as empty) |
| `view.roiGroup` | `v.s.roiGroup` (list of str) |
| analysis `.overlays(o)` | MatStructArray (or `None`); `overlay.data` is a MATLAB cell: object ndarray (use `as_list` / `to_cell`) |
| `mrGetPref(x)` | `mrpytools.core.prefs.get_pref(x)` |
| `mrWarnDlg(msg)` | `mlr.warn(msg)` (forwards to `mlr.ui.warn`; core/ui.py) |
| `disp(...)` informational | `mlr.disp(msg)` (`mlr.ui.disp`: logged at INFO) |
| `mrErrorDlg` | raise (`MatlabError` in viewGet/viewSet); a GUI handler that catches it calls `core.ui.report_error(e)` |
| `mlrGuiSet(view, p, val)` | `mlr.gui_set(v, p, val)` (keep the call where MATLAB has it) |
| `questdlg` / `selectInList` / `uigetfile` / `uiputfile` / `mrParamsDialog` | new code: `mlr.ui.ask_question(q, choices, default)`, `mlr.ui.select_from_list(title, items, preselected)`, `mlr.ui.get_file(...)` / `put_file(...)`, `mlr.ui.params_dialog(title, paramsInfo, defaults)`; without a GUI they return the default MATLAB's dialog would preselect. The old `mlr.ask(question, choices, default)` still works (dispatches on the type of `choices`) |
| `mrWaitBar` | `with mlr.ui.progress(text) as p: p.update(fraction)` (old style: `mlr.progress(text, fraction)`); an analysis' compute stage reports through its `progress(fraction, text)` argument instead (next-to-last section) |
| `saveSession` | `from mrpytools.core.mlr import save_session; save_session()` |
| `isscan/isroi/...` | `mrpytools.core.validate` |
| transforms | `mrpytools.core.xforms` (already validated against MATLAB — call these, don't re-derive) |
| MATLAB built-ins: `round`, `a:d:b`, `length`, cell and row-vector conversions, `gray`/`hot`/`jet`/... | `mrpytools.mlab` (imports only numpy; add new MATLAB-behaviour helpers there instead of a private copy) |
| `color2RGB`, mrTools' colormapFunctions, colormaps by name | `mrpytools.core.colormaps` |
| `fixBadChars`, `datestr(now)` | `mrpytools.core.mlrutil` |
| `feval(analysis.reconcileFunction/mergeFunction, ...)`, `which(interrogator)` | `analysis.reconcile.feval`, `plot.interrogators.find_interrogator` (tables in `plugins/registry.py`) |
| Analysis menu items, `mlrAdjustGUI` 'add','menu'/'interrogator', `<Name>Plugin('install')` | `plugins.register_analysis` / `register_command` / `register_interrogator`, `plugins.load_plugins` (see below) |
| `[]` | `None` (`is_empty()` from `mrpytools.io.matfile` = MATLAB `isempty`) |

## Writing a case

```python
from .registry import getter, setter, arg, get_scan_and_group, get_group, get_base_num, get_roi_num
from .view import view_get, view_set

@getter("nscans", "numberofscans", "numscans")
def _nscans(v, param, args):
    """n = viewGet(view,'nScans',[groupNum])"""      # first line of the MATLAB help comment
    g = get_group(v, args)
    ...
```

* Register **every alias** of the MATLAB `case {...}` (lower-case). Names must be unique across
  modules (the registry raises on duplicates).
* `args` is `varargin` (tuple); `arg(args, i)` = `varargin{i}` or None. `None` = MATLAB `[]`.
* Port the logic **line by line**, including range checks that return `None` instead of
  raising, and MATLAB quirks (note them in a comment `# MATLAB quirk: ...`). Do not "improve"
  behaviour except the agreed fixes (docs/differences.md): no directory creation on *get*
  (`anatomydir`, `datadir`, `roidir`, `tseriesdir`, `analysisdir`, `etcdir` return the path
  without creating it).
* Return types: stored fields as stored (float scalars, 2-D numpy arrays, str, MatStruct...).
  Counts and indices that MATLAB computes (`nScans`, `groupNum`, `numBase`, ...) as `int`.
  cellstr results (`groupNames`, `roiNames`, ...) as `list[str]`. Computed numeric vectors as
  2-D row arrays `(1, n)` like MATLAB. Multiple outputs (`[val val2]`) → return a tuple
  only for params where MATLAB callers use val2 (e.g. `scanNum` returns `(scanNum, groupNum)`
  only when a second output exists in MATLAB — document in the docstring).
* Setters: signature `(v, param, val, args)`; mutate `v.s` / `mlr` in place; return `None`
  (or `False` for MATLAB's `tf = 0`).
* Never modify a stored array -- or an array view_get returned -- in place: build a new one and
  store that (`viewset_analysis._sa_set_field` does MATLAB's `s(k).field = x` with copy before
  change). The display memo caches key on array identity (core/memo.py); with
  `MRPY_STRICT_ARRAYS=1`, which the test suite sets, stored arrays are read-only and an in-place
  edit raises.
* Out of scope (raise `NotImplementedError("viewGet '<name>' not ported yet")` inside the
  handler, but *register* the names so the error is explicit): stimfile*, fid*, eyepos*,
  dicom/3d/tr, spikeinfo, concatinfo, transforms, params (TSeries .mat), mousedown*,
  curclippingoverlay/clippingoverlaylist/colorblending/alpha&overlaymin/max GUI-slider branches
  (use the stored-value branch), panelhandle, sliceorder/slicetimes site-specific branches
  (implement NYU/nottingham/default-without-fid).
* Never import Qt.

## An analysis is one registration

Every analysis type and Analysis-menu command is registered once with the analysis registry
(`src/mrpytools/plugins/registry.py`); the built-in ones are all in `plugins/builtin.py`, in
menu order. Nothing else needs editing: the Analysis menu (`menu_description`, built into Qt by
gui/mainwindow.py), View/Modify Params & Recompute (`recompute_analysis`), the interrogator
table (`plot/interrogators.py` `INTERROGATORS` / `find_interrogator`) and the feval table
(`analysis/reconcile.py` `RECONCILE_FUNCTIONS` / `feval`) all read the registry.

```python
register_analysis(AnalysisType(
    name="corAnal",                 # the MATLAB function, stored in analysis.function
    type="corAnal",                 # analysis.type (other_types=... for more)
    label="Correlation Analysis",   # menu item; menu="/Analysis" by default, after=... to place it
    title="Correlation analysis",   # status bar '<title> done', error-dialog title
    run="mrpytools.analysis.coranal:cor_anal",   # the driver: run(view, params=None, ...)
    gui_function="corAnalGUI",      # analysis.guiFunction: Recompute finds the analysis by it
    reconcile_function="corAnalReconcileParams", merge_function="corAnalMergeParams",
    functions={"corAnalReconcileParams": "...:coranal_reconcile_params", ...},  # or just names
    interrogators=("corAnalPlot",),  # or {name: function}; default_interrogator = the first
    ui_dialog="coranal_dialog"))    # the mlr.ui hook that may replace its dialog (optional)
```

* Name functions as `'package.module:attribute'` strings: they are imported when first used and
  looked up at every call (no import cycles; monkeypatching a module attribute works).
* Commands that install no analysis struct (motion compensation, averaging, ...) are
  `MenuCommand`s with the same menu fields; `run=None` makes a disabled placeholder that a later
  registration of the same name or menu path replaces in place ("GLM analysis (v2)").
* The driver still writes its MATLAB names into the analysis and overlay structs. Add
  `assert check_analysis_struct(a) == []` to the driver's test so they cannot drift from the
  registration; `check_registry()` must stay empty.
* A plugin is a module `mrpytools.plugins.<name>` that makes these calls when
  `load_plugins([...])` imports it (before the main window is created). Only `/Analysis` items
  can be registered so far. An analysis that runs in three stages (next section) names them with
  `prepare=`/`compute=`/`install=` and sets `background=True`.
* Tests: tests/conftest.py undoes each test's registrations (`snapshot`/`restore`).

## An analysis runs in three stages

Restructuring step 4 (notes/07). The framework is `core/jobs.py` (stages, `Job`, `Task`,
`run_task`, the threaded `BackgroundJob` and the Qt-free `JobRunner`) and `gui/jobs.py` (Qt
delivery); corAnal, eventRelated, eventRelatedGlm and timeSeriesStats follow it -- copy one of
them (tsstats.py is the shortest) for pRF or GLM_v2.

```python
def my_analysis(v, params=None, *, save=True, progress=None, runner=None):   # the driver
    progress = old_style_progress(progress)       # the caller's (text, fraction), mlr.progress
    if params is None:
        params = <dialog>                         # dialogs and reconciliation: before prepare
        if params is None:
            return None
    job = prepare_my_analysis(v, params, save=save)
    if job is None:                               # nothing to do (after mlr.warn)
        return None
    return run_task(Task("myAnalysis", v, job, compute_my_analysis, install_my_analysis),
                    runner, progress)
```

* `prepare(view, params, **options) -> job` (GUI thread): reads from the view everything compute
  needs into a `Job` subclass of plain data (paths, dims, junk frames, slice blocks, stimvols,
  scan params, copies of what install will merge) and **changes nothing** -- no viewSet, no group
  switch: a cancelled or failed job must leave view and session as they were. Pass the group
  number explicitly to every viewGet (`job_group_num(v, params.groupName)`); a function that
  reads the current group (loadScan, getStimvol, loadTSeries) gets the group argument too.
  Messages that depend only on the params are said here.
* `compute(job, progress, cancelled) -> result` (a worker thread in the GUI): **never** `mlr`,
  `view_get`/`view_set`, `get_pref` or Qt. Read time series with `io.tseries.read_tseries` /
  `analysis.eventrelated.load_scan_block` (loadTSeries/loadScan without the view); pass
  `disp=job.messages.disp` / `warn=job.messages.warn` to helpers that would talk to mlr (get_r2,
  get_glm_contrast, compute_coranal). Call `check_cancelled(cancelled)` before each slice block
  and report with `progress(fraction, text)`. Keep MATLAB's blocking and arithmetic: compute calls
  the same functions on the same arrays, so results stay bit-identical. Return a result object
  holding the job.
* `install(view, result) -> value` (GUI thread): put the view on the job's group (as the driver
  did before computing), build and install the analysis and overlays, `mlr.refresh_display`, save
  if `job.save`; return what the driver returns.
* Register with `prepare=`/`compute=`/`install=` and `background=True` (the GUI then passes its
  runner: compute in a worker thread, a progress dialog with Cancel, one job at a time).
  `AnalysisType.run_stages(view, params)` runs the stages without the dialog.
* Tests: compare with the single-call version bit for bit (tests/test_jobs.py `_compare_runs`,
  `_same`), run compute with mlr swapped out (`_mlr_swapped_out`, in a thread), cancel after the
  first block.

## A flattening method is one registration

makeFlat (analysis/makeflat.py) cuts one circular patch (flatmesh/flatten.py `cut_patch_mfm`) and
flattens it with the method its dialog names, from `flatmesh/methods.py`:

```python
register_flatten_method("mris_flatten", flatten_mris, suffix="_mris",
                        help="FreeSurfer's mris_flatten (needs FreeSurfer)")
```

* `flatten_mris(patch, *, disp, progress, cancelled) -> xy`: the patch is a
  `flatmesh.patch.Patch` (vertices in mm, consistently oriented faces, the ordered boundary,
  mrFlatMesh's own flat as `patch.reference`, a `cache` dict to share work such as the geodesic
  neighbour pairs); return n x 2 coordinates in mm. It runs in the compute stage: no mlr, view or
  Qt; poll `cancelled()` between iterations and raise `core.jobs.Cancelled`.
* Nothing else changes: the popup lists the registry; makeFlat gives the result mrFlatMesh's
  handedness and rotation, measures its distortion, writes `<name><suffix>.off` and stores
  `coordMap.flattenMethod` / `coordMap.distortion`. A non-empty suffix keeps MATLAB's patch
  files from being overwritten.

## Tests

Each module gets `tests/test_<module>.py` with synthetic checks plus checks on the example
session (fixture `session_dir`; open with `open_session(session_dir)` + `new_view()`, never
write into the session directory — copy what you need to `tmp_path`). Every test runs with a
fresh recording `HeadlessUI` as `mlr.ui` (autouse fixture `headless_ui` in tests/conftest.py):
ask for it to assert on `headless_ui.calls` / `.warnings` / `.messages`, or assign
`mlr.warn = ...` / monkeypatch the hooks -- nothing needs restoring by hand. A test fails if an
error was reported through `mlr.ui` and it did not clear `headless_ui.errors`. The MATLAB comparison
for Phase 1 is driven by `validation/phase1_check.m` (written after the ports).
