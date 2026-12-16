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
| `view.figure`, several mrLoadRet windows (Window > New Window), `guidata(view.figure)` | core/windows.py: a view's `mlr.gui_set` / `mlr.refresh_display(viewNum)` / `mlr.update_interrogator` / `mlr.ui.get_points(v)` reach the window its `figure` field holds (nothing for a view without one); viewGet's GUI branches read `mlr.ui.view_gui_state(v)` (never `mlr.ui.gui_state`: the interface's own dict, read only while no window is open); dialogs go to `mlr.ui.window`, the window whose command asks (a window suspended in a nested event loop is skipped). A new MainWindow entry point that changes the session calls `self._wait_for_others()` first (it refuses while another window is busy). Never assume one window or one view |
| `questdlg` / `selectInList` / `uigetfile` / `uiputfile` / `mrParamsDialog` | new code: `mlr.ui.ask_question(q, choices, default)`, `mlr.ui.select_from_list(title, items, preselected)` (MATLAB's selectInList of scans, ROIs, overlays ... with its 'All' entry and preselection: `core.selectinlist.select_in_list(v, kind, title)`), `mlr.ui.get_file(...)` / `put_file(...)`, `mlr.ui.params_dialog(title, paramsInfo, defaults)`; without a GUI they return the default MATLAB's dialog would preselect. The old `mlr.ask(question, choices, default)` still works (dispatches on the type of `choices`). MATLAB's params structs (mrParamsDefault, mrParamsGet, mrParamsCopyFields, mrParamsRemoveField) are core/paramsinfo.py's `mr_params_*`; how the last modal dialog ended (OK / Cancel / the window's close button) is `paramsinfo.last_dialog_end()` (noted by the parameter dialog and by QtUI's select_from_list) |
| `selectGraphWin` / `newGraphWin` / `mlrSmartfig(name)` + `plot`/`image`/`subplot`... | build a `plot.figure.FigureSpec` and `handle = mlr.ui.show_figure(spec)` (`name=` for a persistent named window, `new=True` for selectGraphWin's 'make new'); `handle.update(spec)`, `handle.close()`, `handle.on_close(fn)` -- section "A plot is a FigureSpec" |
| `getpts` on the main axes / `msgbox` | `mlr.ui.get_points(view, prompt)` (n x 2 axes coordinates, x = column, y = row; None if cancelled) / `mlr.ui.info_dialog(text, title=...)` |
| `mrWaitBar` | `with mlr.ui.progress(text) as p: p.update(fraction)` (old style: `mlr.progress(text, fraction)`); an analysis' compute stage reports through its `progress(fraction, text)` argument instead (next-to-last section) |
| `drawnow`, the busy pointer | `mlr.ui.drawnow()` (repaint now; no-op without a GUI), `with mlr.ui.wait_cursor(): ...` |
| `figure`/`selectGraphWin` + plotting, `getpts`, `msgbox` | `mlr.ui.show_figure(spec, name=...)` with a FigureSpec ("A plot is a FigureSpec"), `mlr.ui.get_points(v, prompt)`, `mlr.ui.info_dialog(text)` / `mlr.ui.text_window(text)` |
| 3-D figures: `patch`/`surface`/`plot3`, `view(az,el)`, `camup`, `rotate3d` | build a `plot.scene3d.Scene` and `handle = mlr.ui.show_scene(scene, name=...)` ("A 3-D view is a scene"; mrSurfViewer/mrFlatViewer in plot/viewers.py) |
| `saveSession` | `from mrpytools.core.mlr import save_session; save_session()`; may raise `SessionChangedError` (another program changed mrSession.mat and the user cancelled overwriting it) -- let it propagate |
| `isscan/isroi/...` | `mrpytools.core.validate` |
| transforms | `mrpytools.core.xforms` (already validated against MATLAB — call these, don't re-derive) |
| MATLAB built-ins: `round`, `a:d:b`, `length`, `num2str`, `sprintf('%i')`, cell and row-vector conversions, `gray`/`hot`/`jet`/... | `mrpytools.mlab` (imports only numpy; add new MATLAB-behaviour helpers there instead of a private copy) |
| `color2RGB` (with no argument: `color_names()`, the colorNames preference's too), mrTools' colormapFunctions, colormaps by name | `mrpytools.core.colormaps` |
| `fixBadChars`, `datestr(now)`, `str2num`, `mrStr2num` | `mrpytools.core.mlrutil` |
| `feval(analysis.reconcileFunction/mergeFunction, ...)`, `which(interrogator)` | `analysis.reconcile.feval`, `plot.interrogators.find_interrogator` (tables in `plugins/registry.py`) |
| Analysis, Plots, Overlays, File > Import / Export, File > Base anatomy / ROI, the ROI menu, Edit > Scan menu items, mlrAdjustGUI 'add','menu'/'interrogator' | `plugins.register_analysis` / `register_command` / `register_interrogator`, `plugins.load_plugins` (see below) |
| `<Name>Plugin('install', v)` (what a plugin adds to each view's window) | `plugins.register_view_install` (see below) |
| mlrAdjustGUI 'add','panel' / 'add','control' / 'get' / 'set', mlrGuiSet 'dispPanel' / 'hidePanel', a uicontrol's `get`/`set` | `core.panels.adjust_gui(v, ...)` (MATLAB's arguments), `disp_panel` / `hide_panel`, `control.get(prop)` / `control.set(prop, value)` -- section "A plugin's panel" |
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

## An analysis -- or a menu command -- is one registration

Every analysis type and every view-level menu command is registered once with the analysis
registry (`src/mrpytools/plugins/registry.py`); the built-in ones are all in
`plugins/builtin.py`, in menu order. Nothing else needs editing: the registry menus
(`menu_description`, built into Qt by gui/mainwindow.py), View/Modify Params & Recompute
(`recompute_analysis`), the interrogator table (`plot/interrogators.py` `INTERROGATORS` /
`find_interrogator`) and the feval table (`analysis/reconcile.py` `RECONCILE_FUNCTIONS` /
`feval`) all read the registry.

**Which menus.** A menu that holds view-level commands -- run on the view, asking through
`mlr.ui` -- is built from the registry, one registration per item: `REGISTRY_MENUS` = /Analysis,
/Plots, /Overlays, /File/Import, /File/Export, /Edit/Scan, the /Edit section (Select Plugins
and what plugins add to Edit, between the window's Edit > ROI submenu and Preferences), and the
/File/Base anatomy and /File/ROI sections (Use current scan, Export surface, the imports and what
plugins add there, such as mlrAnatomy's Make plane; Load from volume directory, Import, and
mlrAnatomy's Import Freesurfer Label), and the /ROI section (GLM_v2's Transform and what plugins
add to the ROI menu, between the window's Combine and its Restrict submenu); an item belongs to
the longest of these its menu path
starts with, and submenus of them are made by their first item ('/Plots/Mean Time Series'). The
window keeps hard-coded only the items that need the window itself -- a check state it keeps
(Plots > Interrogate Overlay, which heads the Plots menu above the registry's items; the ROI
Show modes), a Qt file dialog (the Load / Save items: in File > Base anatomy its Load and Load
from volume directory come before the registry's section and its Save and Save As... after it;
in File > ROI its Load comes before, its Save selected ROI(s), Save Many and Save All after), the
ROI drawing tools, Quit, Close Window, New Window -- and the submenus listed in `WINDOW_MENUS`
(Edit > Group, Base Anatomy, Analysis, Overlay, ROI; the ROI menu's Create, Add, Subtract,
Restrict, Remove, Convert, Show), into which nothing can be registered. A new
view-level command goes into the registry, not into mainwindow.py.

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
    # recomputes=("eventRelatedGUI",)  # gui functions whose analyses this type recomputes
    #                                    (GLM_v2: erAnal and eventRelatedGlm analyses -> glmAnalysis;
    #                                    check_registry() reports one that nothing registers)
    # recompute="...:recompute_x"      # View/Modify Params & Recompute as a function (default
    #                                    True: run(view)): recompute(view, analysis), and with
    #                                    runner= (the GUI's job runner) when background=True -- a
    #                                    recompute(v, a) without that keyword raises TypeError there
    ui_dialog="coranal_dialog"))    # the mlr.ui hook that may replace its dialog (optional)

register_command(MenuCommand(       # mrLoadRetGUI.m's plotMeanTseriesCurrentSelect_Callback
    name="plotMeanTseriesCurrentSelect",       # outside /Analysis: the .fig's menu Tag
    label="Current ROI, Select Scan", menu="/Plots/Mean Time Series",
    run="mrpytools.plot.plots:mean_tseries_command", args=("current", "select"),  # run(v, *args)
    title="Mean time series", done=lambda result: None,   # no status line: a window shows it
    concurrent=True))               # may run while an analysis computes (it only reads)

register_command(MenuCommand(       # an enabling rule and a label that follow the view
    name="calcDistMenuItemSeg", label="Calculate Distance (segments)",
    menu="/Plots/Calculate Distance", run="mrpytools.plot.calcdist:calc_dist_command",
    enable_if=flat_base))           # flat_viewer_label / label_for=... for 'Surface Viewer'
```

* Name functions as `'package.module:attribute'` strings: they are imported when first used and
  looked up at every call (no import cycles; monkeypatching a module attribute works).
* Names: an analysis' is its MATLAB function; another menu item's is the Tag of MATLAB's menu
  item (mrLoadRetGUI.fig, or the tag the plugin that adds it gives it), so `<name>_Callback` in
  mrLoadRetGUI.m is what it ports. Labels, order, separators and shortcuts are MATLAB's (read
  them off the .fig: `matfile.loadmat('.../mrLoadRetGUI.fig')['hgS_070000']`, uimenu nodes'
  `properties.Label` / `.Tag`), with the changes of mrOpenWindow, DefaultPlugin and GLM_v2Plugin.
* Commands that install no analysis struct (motion compensation, averaging, the plots, ...) are
  `MenuCommand`s with the same menu fields. `run=None` makes a disabled placeholder; a later
  registration of the same name or menu path replaces it in place -- that is how a later step
  enables an item: give the placeholder in builtin.py its `run`, or, from a plugin,
  `register_command(dataclasses.replace(menu_entry("flatViewerMenuItem"), run=...),
  replace=True)` (which keeps the placeholder's `enable_if` / `label_for`).
* `enable_if(view) -> bool` and `label_for(view) -> str` are applied when the menu opens
  (`gui/logic.py registry_actions_state`; a rule that raises leaves the item enabled / its
  label, logged); a submenu none of whose items is enabled is disabled. `args` follow the view
  in `run(view, *args)`. `concurrent=True`: the item stays enabled while an analysis computes
  in the background (one analysis at a time: everything else waits).
* An interrogator that acts rather than plots (makeFlat) is registered with
  `register_interrogator(name, fn, background=True)`: it gets the GUI's job runner as `runner=`
  and no graph window opens for it (a function attribute `background = True` is still honoured).
* The driver still writes its MATLAB names into the analysis and overlay structs. Add
  `assert check_analysis_struct(a) == []` to the driver's test so they cannot drift from the
  registration; `check_registry()` must stay empty.
* A plugin is a module `mrpytools.plugins.<name>` (a module or a subpackage; the name a MATLAB
  identifier, so that the shared preference can hold it) that makes these calls when
  `load_plugins([...])` imports it. The GUI imports the plugins named in the selectedPlugins
  preference before it creates the main window (gui/app.py -> edit/plugins.py
  `load_selected_plugins`; a change needs a restart, as in MATLAB); Edit > Select Plugins lists
  `available_plugins()` with the first paragraph of each module's docstring as its help (MATLAB's
  `<Name>Plugin('help')`, read without importing). The preference is MATLAB's too: Default and
  GLM_v2 are built in, other names are the plugin module of that name or a MATLAB plugin kept
  untouched (edit/plugins.py docstring). An analysis that runs in three stages (next section)
  names them with `prepare=`/`compute=`/`install=` and sets `background=True`.
* What MATLAB's `<Name>Plugin('install', v)` does for each view -- the panels and controls it adds
  to the window, the viewSet callbacks it registers -- is `register_view_install(fn)` (or
  `'module:attribute'`), made when the module is imported: core/lastview.py mr_open_window runs
  the installs (`run_view_installs(v)`, MATLAB's mlrPlugin) when the view has a window, *before*
  mrLastView.mat is restored (mrOpenWindow.m:101), so the callbacks fill the panel as the bases
  load; a script or test that opens a view without a window calls the install itself. An install
  that raises is reported and the window opens without it. `check_registry()` resolves the
  installs too. Model: plugins/mlrAnatomy.py (`register()` at the end of the module).
* Tests: tests/conftest.py undoes each test's registrations (`snapshot`/`restore`).

## A plugin's panel

MATLAB plugins put uicontrols in a panel on the right of mrLoadRet's window with mlrAdjustGUI;
here the same calls build a Qt-free model (core/panels.py) that a plugin's code reads and writes
as MATLAB's does, and that the window draws:

* `adjust_gui(v, 'add', 'panel', name, percentSize)` -> a `Panel`; `adjust_gui(v, 'add',
  'control', tag, 'panel', name, prop, value, ...)` -> a `Control`; `adjust_gui(v, 'get', tag)`,
  `adjust_gui(v, 'set', tag, prop, value)`. Properties by MATLAB's names (case-insensitive,
  abbreviated as MATLAB allows: 'style', 'pos'), MATLAB's values and defaults: `control.get(prop)`
  / `control.set(prop, value)` are `get(h, prop)` / `set(h, prop, value)` (a number given as
  String becomes num2str's text, `mlab.num2str`).
* A control's Callback is `fn` or `(fn, extra, ...)`, called as `fn(view, control, *extra)` --
  MATLAB's `fn(hObject, eventdata, extra...)` -- when the user operates the control; the window
  calls `user_edit(control, value)`, which changes the control as MATLAB's widget would and runs
  the callback (an error is reported through `mlr.ui`).
* The window follows the model through listeners: `add_listener(fn)` (every panel),
  `panel.add_listener` / `control.add_listener`, with `PanelEvent(kind, panel, control, prop,
  value)` of kind 'panel', 'control', 'property', 'visible' and 'removed' (the view was deleted or
  the session closed: `delete_view` / `close_session` take the panels out of `mlr.panels`).
  core/panels.py's docstring, "For the GUI", is the contract (radio buttons are independent
  toggles, a popup's list and selection arrive as two events, ...).
* Shown and hidden: `disp_panel(v, name)` / `hide_panel(v, name)` (mlrGuiSet 'dispPanel' /
  'hidePanel'); mrLastView.mat keeps which panels were hidden (viewSettings.panels, MATLAB's
  `{name, [], percentSize, visible}`) and the restore hides them again, after the installs.

The window draws each visible panel docked on its right side (gui/paneldock.py).

## A plot is a FigureSpec

MATLAB plot code draws into figures; a port builds a `plot.figure.FigureSpec` instead -- all
numbers computed Qt-free, so tested without a window -- and shows it with `mlr.ui.show_figure`.
The pieces (plot/figure.py):

* `FigureSpec(name, nrows, ncols, panels, font_size=None, on_click=None, on_key=None,
  on_move=None, bgcolor=None)`: `name` is the window title (MATLAB's figure 'name'); the panels
  sit in an `nrows x ncols` grid; `bgcolor` the figure's colour (MATLAB's `set(f,'color',c)`;
  None: white), which a printout or a saved file has too.
* `Panel(row, col, rowspan=1, colspan=1, title, xlabel, ylabel, traces, xlim, ylim, xticks,
  xgrid, vlines, hlines, legend, image, ydir, equal, axis_off, texts, tag, colorbar, cursors)`:
  `row`/`col` 0-based (MATLAB's `subplot(m,n,p)` is row `(p-1)//n`, column `(p-1)%n`;
  `subplot(4,5,[6:8,11:13,16:18])` is `Panel(1, 0, rowspan=3, colspan=3)`); `xlim=None` is axis
  tight; `hlines=[(0.0, BLACK, ':')]` is MATLAB's `hline(0)`; `ydir` 'reverse' draws small y at
  the top (default with an image: what `image` sets); `equal` = `axis equal`/`axis image`;
  `axis_off` = `axis off`; `tag` names the panel for handlers; a title or label with '\n' has
  several lines (MATLAB's cell of lines); `colorbar=Colorbar('southoutside', label)` is MATLAB's
  `colorbar` of the panel's image ('eastoutside' by default; `colorbar_scale(img)` gives its
  range and colours), drawn inside the panel's cell -- or, with `cmap=` (and `limits=`, (0, 1)
  by default), MATLAB's `colormap(cmap); colorbar` beside a true-colour image; `ticks` /
  `ticklabels`, `title` / `title_size` and `color` are its Ticks / TickLabels, Title and Color
  (`colorbar_colors(panel)` gives what it shows); `title_color` is the title's colour;
  `cursors` are Traces drawn on top that
  follow the mouse or the keys (MATLAB's lines moved with `set(h,'XData',...)`).
* `Trace(x, y, style, color, width, err, symbol, label, alpha, edgecolor, linestyle, markerfacecolor)`:
  styles 'line', 'points',
  'linepoints' ('k.-'), 'circles' ('ro'), 'bars', 'fill' (NaN-separated closed polygons filled
  with `color` at `alpha`, an `edgecolor` outline or none: MATLAB's fill/patch; `fill_polygons`);
  `linestyle` '-' '--' ':' '-.'; a marked line's markers take its colour unless
  `markerfacecolor` / `edgecolor` give MATLAB's MarkerFaceColor / MarkerEdgeColor (the edge as
  wide as the line); `MATLAB_COLORS['c']` etc. for line specs.
  NaNs break a line, so one trace can hold many boxes (plot/spikes.py `box_trace`).
* `Image(data, cmap='gray', clim=None, direct=False, xdata=None, ydata=None)`: rows x cols
  values (or rows x cols x 3 true colour). Scaled like `imagesc` with `clim` (`caxis`), or
  indexed like `image` (`direct=True`: value v is colormap row floor(v)); `image_rgb(img)` gives
  exactly MATLAB's colours (NaN and -Inf the first, +Inf the last: the clamped index),
  `image_rgb8(img)` the same as uint8 through a lookup table, block by block (what a window
  draws: 3 bytes a pixel), `image_extent(img)` its extent (pixel centres at 1..n). Lines drawn
  on the panel use the image's coordinates (x = column, y = row), as `hold on; plot(...)`.
* `Text(x, y, text, color, halign, valign, parts, rotation, edgecolor, backgroundcolor,
  fontsize)`: MATLAB's `text` (unclipped, as MATLAB's;
  `rotation` in degrees counter-clockwise, MATLAB's 'Rotation'); `parts=[(string, color),
  ...]` is one line in several colours (a row of `text` calls placed by their extents);
  `edgecolor` / `backgroundcolor` box it (MATLAB's EdgeColor / BackgroundColor), `fontsize` in
  points (mrPrint's ROI labels).

Interaction: `on_click(panel_index, x, y, modifiers)` (data coordinates of that panel -- MATLAB's
`CurrentPoint`; `modifiers` a frozenset of 'shift', 'control', 'alt', 'meta', 'right', 'double'),
`on_key(key)` ('left', 'right', 'up', 'down', 'escape', 'enter', ... or the character) and
`on_move(panel_index, x, y)` (cursors; called at most ~30 times a second) each return a new
FigureSpec, or None for no change. Keep the plot's state in the closure -- or the object -- that
builds the spec. A handler that changes only some panels puts the unchanged Panel objects
themselves into the spec it returns: the window then redraws only the others (`same_layout`; a
cursor that follows the mouse redraws one panel). So a Panel once shown is never modified in
place. A panel whose only change is its cursors is not even redrawn: build the rest once, keep
it, and give each new spec `with_cursors(kept_panel, [cursor_trace])` -- the window replaces the
cursor lines only (`cursors_only`; plot/spikes.py's time-series cursor and magenta box). Tests
call `figure.dispatch_click(spec, ...)` / `dispatch_key` or the handle's `click`/`key`/`move`.

The window (gui/graphwindow.py) behaves as a MATLAB figure: no mouse panning or zooming and no
context menu, blank grid cells keep their place, `on_move` gets at most ~30 moves a second and
always the last position, a redraw asked for by a click or key handler is made just after the
event (never inside pyqtgraph's own dispatch), a key held down is dropped while that redraw is
pending, a figure with `on_key` gets the keyboard when it opens, and the graph window the user
brought to the front last is the one 'Replace' reuses (`FigureHandle.window_activated`). A
command that draws on the main window and then computes in the GUI thread calls
`mlr.ui.drawnow()` (MATLAB's drawnow: calcDist's picked line) and puts the computation -- never a
dialog or point picking -- in `with mlr.ui.wait_cursor():`; both do nothing without a GUI.
Every graph window has a MATLAB figure's File menu: Save As... (`GraphWindow.save_figure(path)`:
PDF / SVG as vectors, PNG / TIFF / JPEG at twice the window's pixels), Print... (Qt's print
dialog; on macOS also Save as PDF) and Close Window; a script writes a FigureSpec to a file
without showing a window with gui/graphwindow.py `save_figure(spec, path)` (File > Print...,
plot/mrprint.py, builds such a print-ready figure).

```python
handle = mlr.ui.show_figure(spec)                  # selectGraphWin ('Replace' reuses the window)
handle = mlr.ui.show_figure(spec, name="mlrDisplayEPI")   # mlrSmartfig: a persistent window
                                                   # (one per name: new=True is ignored there)
handle.update(new_spec, drawnow=True)              # redraw in place; drawnow lets a loop animate
handle.on_close(lambda: state.update(running=False))      # mlrDisplayEPIClose
handle.close()                                     # closeGraphWin
dlg = mlr.ui.params_dialog(title, paramsInfo, defaults, callback=lambda p: handle.update(build(p)),
                           cancel_callback=handle.close)  # a modeless controller, as MATLAB's
dlg2 = mlr.ui.params_dialog(title, newInfo, defaults, callback=..., replace=dlg)  # rebuilt in place
dlg.set_values({"frameNum": 3.0})                  # mrParamsSet (a GUI's dialog; None headless)
mlr.ui.text_window(text, title="Nifti header")     # what MATLAB prints for the user to read
```

The interactive ports are the pattern for later ones (GLM_v2's and pRF's plots): plot/epi.py
(mlrDisplayEPI) and plot/spikes.py (mlrSpikeDetector). Each is a class holding MATLAB's global or
guidata state with one method per MATLAB callback; `spec()` builds the figure from that state.
MATLAB's per-parameter callbacks of a modeless mrParamsDialog (mlrDisplayEPIdeselectAll) run in
the dialog's one callback, which compares the values with the last ones to see what was edited;
mrParamsSet is `dialog.set_values` (the dialog is None without a GUI, so guard it); from a push
button's or a field's callback of a *modal* dialog, which has no handle to it, mrParamsSet is
`mlr.ui.params_set(values)` -- QtUI sets the dialog whose callback runs (gui/paramsdialog.py
`active_dialog`; ROI > Show > Set Group, roi/groups.py). A modeless dialog has no key
handler, as MATLAB's (mrParamsDialog.m:434): Return in a text field applies the value and keeps
the dialog open, Esc closes nothing; a callback tells an arrow press from typing by the dialog's
`stepping` attribute (plot/mlrvol.py). A movie is
MATLAB's loop: draw with `handle.update(spec, drawnow=True)` -- which processes events, so the
dialog's buttons work during it -- and stop when a flag is set or `update` returns False (the
window closed); `pause` is an attribute tests replace. A dialog rebuilt in place (MATLAB calls
mrParamsDialog again to change a popup's entries) is opened with `replace=old`, which closes the
old one -- its cancel_callback runs then, so the callbacks carry a generation number and those
of a replaced dialog are ignored.

A reused window's previous figure goes (its handle is closed, its on_close called). Without a GUI
nothing is drawn: HeadlessUI keeps the handles (`headless_ui.figures[-1].spec`). The window
(gui/graphwindow.py) only draws and maps mouse and key events to the handlers; a figure's first
drawing raises its window, its updates do not. A plot function returns its FigureSpec and shows
it unless `show=False` (plot/plots.py).

## A 3-D view is a scene

The 3-D counterpart of a FigureSpec (plot/scene3d.py): a viewer builds a `Scene` -- all numbers
computed Qt-free -- and shows it with `mlr.ui.show_scene`; gui/sceneview.py draws a scene -- in
a scene window (gui/scenewindow.py) or in the main window (its surface display and the
multi-axis display's 3-D panel are gui/mainscene.py scenes: last bullet below).
plot/viewers.py (mrSurfViewer, mrFlatViewer) and plot/render3d.py (renderIn3D, Plots > 3D
Viewer) are the patterns.

* `Scene(name, items, camera, title, status, bgcolor, xdir/ydir/zdir, aspect, on_click, on_key,
  on_move, on_camera, limits)`: `name` the window title; `title` MATLAB's `title` (a label above
  the view); `status` a line under it; `xdir` etc. 'normal' / 'reverse' (MATLAB's XDir ...:
  mirrored by the window, the data stay MATLAB's); `aspect` MATLAB's `daspect`; `limits` MATLAB's
  XLim/YLim/ZLim after `axis tight` -- the window fits its camera to them rather than to what is
  shown, so hiding an item does not refit the view (None: the items' extent); a change of `xdir`
  alone (the same data extent, `scene_data_bounds`) keeps the zoom and mirrors the camera's
  centre, as MATLAB's Reverse X Axis does.
* Items: `Mesh(vertices, faces, colors, color, alpha, lighting, tag, pickable, polygon_offset)` --
  faces **0-based** (`tris - 1`), `colors` n x 3 (or n x 4: a per-vertex alpha, MATLAB's
  FaceVertexAlphaData) per vertex, unlit unless `lighting`; a colour per *face* (MATLAB's
  'FaceColor','flat') is a colour per vertex of faces that share no vertex
  (plot/voxelmesh.py `quad_mesh`); a mesh with an alpha below 1 is `translucent`: the window draws
  it after the opaque items without writing depth, so order its faces back to front for the view
  (translucent meshes themselves are drawn back to front by their centres); `polygon_offset`:
  lines lying on its faces are drawn in front (renderIn3D's opaque ROI faces under their edges,
  one patch in MATLAB);
  `Lines(points, color, width, connect='strip'|'segments', tag, on_top)` -- `on_top`: drawn
  over everything, last and without a depth test (the surface ROI tool's path in the main
  window); `Points(points, colors, color, size, on_top, tag, pickable, toward_viewer)` --
  `pickable`: a click or move over the dots reports the nearest one; `toward_viewer` (pixels,
  for dots not on top): each dot is drawn that much nearer the viewer along its line of sight,
  so that the surface around the vertex it marks does not cut it while the far side still hides
  it (searchForVoxel's mark on a surface); `ImagePlane(rgb, transform, tag, pickable,
  polygon_offset)` -- an RGB image (build it with figure.image_rgb8, or 0-1 floats) placed by a
  4 x 4 taking MATLAB's image axes coordinates (x = column, y = row, pixel centres at integers)
  to data coordinates (`plane_transform(origin, x_axis, y_axis)`; renderIn3D's base slices);
  `polygon_offset`: lines lying on the plane are drawn in front of it (the multi-axis 3-D
  panel's ROI lines on its slices).
* How the window draws each item -- draw order, depth test, depth writes, polygon offset -- is
  decided Qt-free too: `draw_states(scene)` gives a `DrawState` per item (opaque items first, then
  the translucent meshes back to front, points and lines on top last). The window sets *every*
  setting on every visual at every redraw: OpenGL keeps such state (glDepthMask, polygon offset
  fill) until something sets it again, so a visual that leaves one out inherits the previous
  visual's -- a translucent mesh's depth writes off made the next frames keep their old depth,
  since glClear does not clear depth while writes are off (the canvas also turns them on before
  it clears). vispy draws a view's visuals sorted by their order -- those of equal order in the
  order they were added -- and keeps that sequence until its scene graph changes: when an order
  changes the window makes it sort again without touching a visual (an empty node added and
  taken away), and adds a visual to the scene graph again only when it is out of the scene's
  order among the visuals of its own order (an item inserted before a kept one): re-adding a
  visual re-links its program (its clipping filter is detached and attached again).
* Lighting is computed into the colours, Qt-free (the window draws those meshes unlit):
  `Lighting(ambient, diffuse, specular, exponent, color_reflectance)` -- a MATLAB patch's
  AmbientStrength... (defaults MATLAB's), `camlight_direction(camera, az, el)` (MATLAB's
  `camlight(az, el)`, in the window's coordinates: data times `axis_signs`; fixed in the axes once
  made), `lit_colors(normals, colors, view_dir, lights, lighting)` (ambient + diffuse + specular
  in OpenGL's Blinn-Phong form -- the highlight from the half vector --, 'reverselit'),
  `face_normals` / `vertex_normals`. Compute normals from the mirrored, scaled
  coordinates, relight when the camera stops turning (`on_camera`), and keep the vertex and face
  arrays so that a relit mesh is a recolour.
* `Camera(azimuth, elevation, up, interactive)`: MATLAB's `view(az, el)` and `camup` ((0, 0, 1)
  or (0, 0, -1)), orthographic. vispy's TurntableCamera angles are MATLAB's
  (`turntable_angles`, checked against vispy's matrices in tests/test_scene3d.py; an elevation
  beyond +-90 or camup -z becomes vispy's up '-z'). `interactive`: the mouse turns and zooms it
  (rotate3d); the window reports the turn to `on_camera(az, el, up)` when the button is
  released. A view with `Camera(0, 90)` (not interactive) is 2-D: fitted exactly. A handler that
  only follows a turn (relighting, renderIn3D's slices on the far side) returns a scene whose
  camera is the turned one (`Camera(az, el, up, interactive=True)`): the view does not jump.
* Handlers return a new Scene or None: `on_click(hit, modifiers)`, `on_move(hit)` (~30 a second;
  hit None over nothing), `on_key(key)`. A `Hit` has the `item` index and the 0-based `vertex`
  of a mesh (the front-most face's nearest vertex, as the main window picks) or of pickable
  points, or the image coordinates `x`, `y` on an image plane. A click is a press and a release
  without the pointer going more than a few pixels from the press in between: a drag that comes
  back near its start is a turn of the camera, not a click.
* Redrawing: the window keeps the items that are the very objects it shows; a mesh whose
  `vertices` are the same array as those of the shown mesh with the same tag (untagged: the one
  at the same place; `scene3d.same_vertices`) keeps its visual, its vertex buffer and its
  picking arrays, and gets only what differs -- new colours (n x 4 floats into its colour
  buffer: 2.25 MB for a 140k-vertex hemisphere) and/or new faces (its index buffer: a
  translucent mesh re-ordered for a turned view). The vertex positions of one array are
  uploaded once, into one buffer that every mesh drawn with that array shares (a surface and its
  ROI patches), and only a pickable mesh keeps them for picking (with its faces' screen boxes,
  while the camera stays). The camera moves only when the scene's `Camera` changes -- a turn by
  the user counts as the last camera, so asking for the view from before the turn moves it
  back. So keep item objects (and the centred vertex arrays) across scenes that do not change
  them, and never modify an item shown.
* The safety valve: `MRPY_SCENE_MESH=vispy` in the environment (read once, at import:
  gui/sceneview.py `SCENE_MESH`) draws every Mesh with vispy's own MeshVisual instead of the
  window's indexed mesh -- for a machine whose OpenGL cannot draw that one (vispy logs and
  swallows an error in its draw loop: every 3-D view would stay blank). The same pictures, but
  any change of a mesh's colours uploads its face-indexed positions and colours again (~24 MB
  for a 281k-face hemisphere), new faces make a new visual, and nothing is shared.
* The main window's 3-D views are scenes too, built by gui/mainscene.py (its docstring is the
  API) from refresh_display's output at every redraw: `surface_scene(v, out, extra_items, ...)`
  for a surface base, `multi_axis_scene(v, out, ...)` for the multi-axis display's 3-D panel
  (its 2-D panels are drawn by gui/multiview.py). Items that did not change are the very
  objects, so a redraw uploads only what changed. The window passes `interactive=False` while
  Interrogate Overlay is on (mrInterrogator turns rotate3d off), its marks and the surface ROI
  tool's feedback as `extra_items`, and turns a Hit on item 0 -- the current surface, the only
  pickable item -- into the vertex under the pointer; the Rotate / Tilt sliders and a turn with
  the mouse change only the camera (`scene_with_view`, `scene_with_camera`; the scene's
  on_camera sets rotate and tilt, as mlrSetRotate3d's callback).

```python
handle = mlr.ui.show_scene(scene, name="renderIn3D")   # one window per name (none: a new one)
handle.update(new_scene)                                 # only what changed is redrawn
handle.on_close(fn); handle.close()
handle.click(Hit(0, vertex=12)); handle.camera_moved(30, 20)   # what the window calls; tests too
mlr.ui.draws                                             # False without a GUI: skip previews
```

Without a GUI nothing is drawn: HeadlessUI keeps the handles (`headless_ui.scenes[-1].scene`). A
viewer is a class holding MATLAB's global state with one method per callback and `scene()`; its
dialog is a modeless `params_dialog` whose one callback finds the field edited (plot/viewers.py
`_Viewer`). A modal dialog can drive a window beside it through its fields' own callbacks
(`'callback', fn, 'callbackArg', field` in a paramsInfo row: core/ui.py `FieldCallbacks`, called
by QtUI's dialogs, which then block only the main window): edit/surfaces.py's import previews.
Controls MATLAB puts *in the figure* (renderIn3D's uicontrols) are rows of such a dialog too: a
multi-select listbox becomes a checkbox per entry, a slider a numeric field with arrows, and a
control MATLAB disables (the clip boxes while several overlays are chosen) is `contingent=` on a
hidden checkbox row (`visible=0`) that the viewer sets with `dialog.set_values`; a slider whose
range (and so step) follows a choice is rebuilt with the dialog in place (`params_dialog(...,
replace=old)`, callbacks tagged with a generation so the old dialog's cancel is ignored); what the
figure would show beside the view (renderIn3D's colour range, there being no colour bar) is a
string row with `editable=0`; closing the window closes the dialog (the controls belonged to the
figure), and a closed viewer leaves its module's open-figure slot and lets go of its data.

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
  handedness and rotation, writes `<name><suffix>.off` and stores `coordMap.flattenMethod`. The
  distortion readout (one line in the log and the status bar, `coordMap.distortion`) runs only
  when the dialog's measureDistortion box is ticked (off by default) or baseValues is a
  distortion map (`makeflat.measures_distortion`): its geodesic neighbour pairs cost 1-11 s. A
  method that needs the pairs itself takes them from `patch.neighbour_pairs()`, which caches
  them, so the readout reuses them. A non-empty suffix keeps MATLAB's patch files from being
  overwritten.

## Tests

A test that compares with a MATLAB reference declares
`pytestmark = pytest.mark.matlab_reference('<suite>')` and gets the file with
`_reference.reference('<suite>')`; a new suite is one entry in `tests/_reference.py` SUITES (the
end of every run lists which suites were compared; `--require-reference` makes a missing one
fail; README.md, "Validation status").

Each module gets `tests/test_<module>.py` with synthetic checks plus checks on the example
session (fixture `session_dir`; open with `open_session(session_dir)` + `new_view()`, never
write into the session directory — copy what you need to `tmp_path`). Every test runs with a
fresh recording `HeadlessUI` as `mlr.ui` (autouse fixture `headless_ui` in tests/conftest.py):
ask for it to assert on `headless_ui.calls` / `.warnings` / `.messages`, or assign
`mlr.warn = ...` / monkeypatch the hooks -- nothing needs restoring by hand. A test fails if an
error was reported through `mlr.ui` and it did not clear `headless_ui.errors`. The MATLAB comparison
for Phase 1 is driven by `validation/phase1_check.m` (written after the ports).

## Layers, and the two ratchet tests

The package is layered (design review, notes/07 item 4); a module imports only its own layer and
the layers below it -- **function-level imports included** (they are how the cycles hid). Lowest
first:

| layer | what | why there |
|---|---|---|
| 0 base | the package itself, `mlab`, `specfun` | MATLAB's built-ins and special functions on numpy alone |
| 1 combine | the MATLAB expression evaluator (`mexpr`, `builtins`) and the combine functions | on mlab/specfun only; core's str2num and getArgs evaluate MATLAB expressions with it |
| 2 io | file formats | |
| 3 core | session and view model, viewGet/viewSet, prefs, transforms, `mlr.ui`, jobs -- **and plot/figure.py, plot/scene3d.py, with `plot/__init__.py`** | core/ui.py shows FigureSpecs and Scenes, and every layer builds them; importing either runs `plot/__init__.py` first (an entry `plot.__init__` in `LAYERS`) |
| 4 render, roi, flatmesh | display pipeline, ROI operations, flat maps | |
| 5 plugins | the analysis registry and the plugins | reconcile, the interrogators and the window read the registry; a registration names anything higher as a `'package.module:attribute'` string |
| 6 edit | Edit / File commands, saving | analyses save through edit/filesave.py |
| 7 analysis | the analyses | |
| 8 plot | Plots menu, interrogators, viewers | they read the analyses' results |
| 9 gui, align, cli | the Qt window, mrAlign, the terminal command | |

Modules of one layer may import each other. **tests/test_layering.py** reads the import graph
with `ast` (no module imported, ~0.8 s; one test checks the model against what Python loads, in a
fresh process). An edge is every import of one module of the package by another:

* every `import` / `from ... import` statement, at module level and inside functions, also
  under `if TYPE_CHECKING:`;
* a call of an importer -- `importlib.import_module`, `__import__` (the builtin, importlib's,
  builtins', `__builtins__['__import__']`), `pkgutil.resolve_name`, `runpy.run_module`, under any
  alias -- with a string literal: `importlib.import_module('mrpytools.gui.show')` is an import of
  gui/show.py (cli.py's subcommands import the window so, within their own layer);
* an attribute chain on a package bound by an import (`import mrpytools`, then
  `mrpytools.gui.show.f()`).

Each edge records whether its imports run when the module is imported -- at module level, or in
a function the module itself calls then (`_load()` at module level, a decorator, the `__init__`
of a class instantiated there) -- or only when a function first runs. The test fails on any
import that goes up, except the pairs in its `ALLOWED_UPWARD` -- the 57 that existed when the test
was written (2026-12-15), each with where its imports may sit and why: 30 MODULE (at module
level too) and 27 FUNCTION (only inside functions: the importer loads without the higher layer;
such a pair that gains a module-level import fails -- `from ..gui.show import *` at the top of
analysis/dispoverlay.py passed the first version of the test, and the module then failed to
import without PySide6). Among them: 38 io -> core (io's session-level readers use mlr's
messages, prefs, core/mlrutil.py's file-name helpers and the view: loadTSeries, loadAnat,
loadROITSeries), reconcile's feval from core and edit (notes/07 moves reconcile into the model
layer), five analysis -> plot viewers, core -> plugins (two), and a few more.

Three more lists guard what imports run implicitly:

* **packages** -- importing `a.b.c` runs `a/__init__.py` and `a/b/__init__.py` first. Every
  import reaches the `__init__` files above the module it names; one in a higher layer than that
  module (`plot/__init__.py` above plot/figure.py) fails, so it is placed with the module and checked
  as any module. A package `__init__` that imports modules at module level loads them with every
  module of the package: `EAGER_INITS` lists those `__init__` files (3: flatmesh, plugins,
  analysis/glmv2, each re-exporting its own subsystem). `combine/__init__.py`, whose re-exports made
  core's lazy `from ..combine import builtins` (str2num, getArgs) load combine/functions.py and its
  two upward imports, re-exports through a module `__getattr__` since 2026-12-16;
* **names the test cannot read** -- an importer given a variable or an expression
  (`importlib.import_module(name)`, an f-string), or passed around (`f =
  importlib.import_module`, `getattr(importlib, 'import_module')`), is allowed only in the modules
  `DYNAMIC_IMPORTS` lists (4: plugins/registry.py -- the registrations' `'module:attribute'`
  strings and the plugins' modules --, core/view.py's HANDLER_MODULES, core/cpus.py's worker
  start, analysis/prf/pool.py's FIT_SWITCHES); in those, every string that is exactly the name of
  a module of the package counts as an import of it;
* **import-time reach** -- importing a module loads its module-level imports, theirs, and so on.
  Only the modules `IMPORT_REACH` lists load a higher layer that way (19: the ten io readers with a
  MODULE pair to core, core/roi_coords.py, core/viewset_analysis.py and core/viewset_session.py,
  five edit modules, analysis/motioncompgui.py), through a MODULE pair of their own or one further
  down the chain; a module-level import of one of them from anywhere else -- also from its own
  layer -- fails, so a MODULE pair's reach cannot grow unseen.

Not followed: code run from a string (`exec`), files loaded by path (importlib.util -- the user's
combine and ROI-transform functions, no modules of the package), lookups in `sys.modules`.

**tests/test_mlab_rule.py** does the same for MATLAB-helper copies. A name MATLAB's helpers have
been re-implemented under (`HELPERS`: `_round`/`round_`/`mround`, `num2str`/`_num2str`,
`num2str_row`, `int2str`, `_colon`/`colon`/`mcolon`, `mat2str`, `nanmean`, `brighten`, `_betacf`,
`_num`, `thisNum2str`/`this_num2str`/`num2str6`, `str2double`, `sprintf_f`, `isempty` -- most with
a leading-underscore twin), bound anywhere in a module outside mlab.py and specfun.py, fails: a
`def` or `class` at any depth (a staticmethod, a nested function, a fallback under `try` /
`except`), any assignment (`mround = np.round`, `num2str = functools.partial(...)`, a tuple, a
lambda, a loop or `with` target), any import (`from numpy import round as mround`) -- unless it is
the helper's home (`HELPERS` names one per name: mlab.mround, ..., combine.mexpr.mat2str,
core.paramsinfo.this_num2str, io.matfile.is_empty), binds the home's function (`from ..mlab import
num2str`, also through a re-export, or `_round = mlab.mround`), reuses an allowed copy (`from
.mexpr import _num`), or is in `ALLOWED_COPIES` (35 on 2026-12-16: 29 `_num` -- 26 scalar
converters, each with its own default, and three other functions of that name --, two wrappers of
mlab.num2str, edit/imports.py's dimension text, a wrapper of mat2str, and glmPlot's and the GLM_v2
interrogators' `sprintf_f`, which are mlab.sprintf_f and wait to be replaced by it). Every module
whose text holds a watched name as a word is parsed (~1 s). On 2026-12-16 the wider scan replaced
averageTSeriesGUI's str2double (Python's float(): '1_0' read as 10, '1,000' and '0x10' refused), the
window's overlay Min/Max thisNum2str ('nan', 'inf', '10000000000000000'), two `sprintf_f` copies
and mrAlign's two `isempty` copies by the shared helpers, and renamed gui/panellayout.py's pixel
rounding (`floor(x + 0.5)`, not MATLAB's round) `_round_half_up`.

All these lists are ratchets -- they only shrink:

* A new upward import or a new copy fails with what it is and how to fix it. Fix it rather than
  list it: import from a lower layer or move the code down to the lowest layer that uses it
  (MATLAB's built-ins into mlab.py, tested in tests/test_mlab.py); pass a function in (a callback,
  an `mlr.ui` hook) instead of importing the higher layer; name a registration's function as a
  `'package.module:attribute'` string. A function that follows another rule on purpose gets
  another name. Only when none of that is possible yet, add the pair with a comment saying why
  (a FUNCTION pair when its imports are inside functions only).
* When an upward import or a copy goes, the test fails until its entry is deleted ("the list only
  shrinks") -- delete it in the same change; a MODULE pair whose imports are all inside functions
  now must become FUNCTION.
* A new package goes into `LAYERS` where its imports and its users place it (the test fails
  until it has a layer); a module that belongs to another layer than its package -- like
  plot/figure.py -- gets an entry of its own there, and so does that package's `__init__`.
* Imports by string are edges like any other: an importer's call with a literal name, an
  attribute chain on a bound package. **The one sanctioned way up is the plugin registry's
  `'package.module:attribute'` strings** (plugins/registry.py `resolve`), imported by name when
  first used. A module name in a variable is allowed only in `DYNAMIC_IMPORTS`' modules: write the
  name into the call instead, where the test can read it.
