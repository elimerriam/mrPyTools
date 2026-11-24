# 05 — Phase 1 design: View model, view_get / view_set

Conventions every ported viewGet/viewSet case must follow. The framework is in
`src/mrpytools/core/{mlr,registry,view,caches,memo,ui}.py` -- read those first. (Not to be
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
| `mrWaitBar` | `with mlr.ui.progress(text) as p: p.update(fraction)` (old style: `mlr.progress(text, fraction)`) |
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
  can be registered so far. `prepare`/`compute`/`install` are reserved for restructuring step 4.
* Tests: tests/conftest.py undoes each test's registrations (`snapshot`/`restore`).

## Tests

Each module gets `tests/test_<module>.py` with synthetic checks plus checks on the example
session (fixture `session_dir`; open with `open_session(session_dir)` + `new_view()`, never
write into the session directory — copy what you need to `tmp_path`). Every test runs with a
fresh recording `HeadlessUI` as `mlr.ui` (autouse fixture `headless_ui` in tests/conftest.py):
ask for it to assert on `headless_ui.calls` / `.warnings` / `.messages`, or assign
`mlr.warn = ...` / monkeypatch the hooks -- nothing needs restoring by hand. A test fails if an
error was reported through `mlr.ui` and it did not clear `headless_ui.errors`. The MATLAB comparison
for Phase 1 is driven by `validation/phase1_check.m` (written after the ports).
