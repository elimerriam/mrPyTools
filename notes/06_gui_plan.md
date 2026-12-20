# 06 — Phase 3 GUI plan: the mrLoadRet + GLM_v2 main window in PySide6 + vispy

Agreed 2026-11-20 with the user, looking at `docs/gui_mockup.html` (interactive replica of the
MATLAB window at its exact normalized positions, filled with the example session's restored state and
real renders from `mrpytools.render`). Control inventory, callbacks and menu tree: `notes/03`.

## 1. Decisions

| question | decision |
|---|---|
| Geometry | **Same rows, Qt layouts.** Same controls, order, grouping and base-type row swapping as mrLoadRet+GLM_v2, laid out by Qt: fixed-width left column, image area grows with the window, fields wide enough for their text (MATLAB truncates e.g. rotate "73.2558"), HiDPI-safe. Not pixel-identical to MATLAB's normalized positions. |
| Look | **Native macOS widgets** (window background, sliders, popups, lists); only the layout is mrLoadRet's. |
| Coordinate readout | **Always visible** status line under the image: Scan / Base / Magnet (or Talairach) coordinates and the current overlay's raw value at the mouse. Clicking still calls the interrogator only while *Plots ▸ Interrogate Overlay* is checked (then the interrogator popup + function field appear in the same line, as in MATLAB). Deliberate deviation (docs/differences.md). |
| Menu scope | P0 + P1 of notes/03 §3, plus **Plots ▸ Flat Viewer / Surface Viewer / 3D Viewer** moved up from P2 (scheduled with flats/surfaces, Phase 5). Session 8: **every item of the Plots menu**; the menus with view-level commands (Analysis, Plots, Overlays, File ▸ Import / Export, Edit ▸ Scan, Edit ▸ Select Plugins) are built from the registry with MATLAB's labels and order, unported items as disabled placeholders (notes/05, "A menu command is one registration"). |
| Plot windows | Interactive plot windows (mlrDisplayEPI, mlrSpikeDetector, later GLM_v2/pRF plots) **extend FigureSpec** -- image panels, click/key/move handlers -- shown with `mlr.ui.show_figure` and driven by modeless params dialogs as in MATLAB; all logic Qt-free, no bespoke Qt windows (agreed 2026-11-25; notes/05, "A plot is a FigureSpec"). |
| GLM_v2 | Its layout is the **native** layout (multi-select ROI/overlay lists, ROI display-mode popup, clip across overlays + clipping list, min/max cortical depth with Fix Depth Range, gyrus/sulcus checkbox, stacked colorbars, its menu items). The plugin API (notes/03 §5b) is for genuinely optional extras. |
| Earlier decisions | PySide6 + vispy for 2-D and surfaces (no PyVista); scripting API unchanged; GUI never imported by core code (hooks in `mlr`). |

## 2. Window structure

```
QMainWindow  (title "<session dir>: <scan description>", as mlrGuiSet 'scan')
├─ menu bar  (macOS: the global menu bar)  File Edit Window Analysis Overlays View ROI Plots
└─ central QSplitter (horizontal; left side fixed-width by default, user-resizable)
   ├─ LeftColumn (QScrollArea → QWidget, QVBoxLayout of sections; ~260 px at 100 %)
   │   ├─ GroupScanSection    Group [popup]          Scan [slider][edit] (slider hidden if ≤1 scan)
   │   ├─ BaseSection         Base [popup]
   │   │    ├─ QStackedWidget per swapped row (index = baseType):
   │   │    │    row A: Slice [slider][edit]                    | Cortical Depth min [slider][edit]
   │   │    │    row B: (o)sagittal (o)axial (o)coronal         | max [slider][edit]
   │   │    │    row C: (o)Single (o)Multi (o)3D                | [x] Fix Depth Range
   │   │    ├─ Gamma [slider][edit]; Rotate [slider][edit]
   │   │    └─ row D (stacked): Tilt [slider][edit] (surface / multi-axis) | [x] Show Gyrus/Sulcus Boundaries (flat) | empty
   │   ├─ ROISection          ROIs  [x] Display Labels;  Display mode [popup];  [multi-select list]
   │   └─ OverlaySection      Analysis [popup];  Overlays [x] Clip across overlays;  [multi-select list]
   │                          Clipping overlays [list];  Min [edit]  Max [edit];  [min slider];  [max slider];
   │                          Alpha [slider][edit]
   └─ RightPane (QVBoxLayout)
       ├─ ImageView     vispy SceneCanvas: 2-D image (PanZoom camera locked to MATLAB's aspect rules; since
       │                session 22 it zooms and moves -- gui/viewport.py has the arithmetic, without Qt) or
       │                3-D surface (orthographic camera, az/el from rotate/tilt); multi-axis = 2×2 grid of views
       ├─ ColorbarView  one row per selected overlay; 5 ticks (1 overlay) or left/right min/max labels (stacked)
       └─ StatusLine    [Interrogator ▾][function]  Scan [x y z]  Base [x y z]  Magnet [x y z]  <overlay> [value]
                        (the interrogator pair only while Interrogate Overlay is on)
   (RightPane and, beside it, the PanelColumn: plugin panels -- core/panels.py, mlrAnatomy's Multiple
    base display -- 0.25 of the window's width as its preferred width (it narrows to 200 pixels before
    the window widens), panels stacked from the top as mlrGuiSet's dispPanel
    places them, shown while one of its panels is visible; gui/paneldock.py, gui/panellayout.py)
```

Reusable widgets:
* `SliderEdit` — slider + edit box with mrLoadRet semantics: integer vs float steps, MATLAB's
  sliderStep, `clipToSlider` (rotate wraps modulo 360), empty entry restores the old value,
  overlay Min/Max typed outside the range **extend** `overlay.range`, 6-decimal display (min
  floored, max ceiled at 1e-6), cortical depth snapped to the bin grid with the Fix Depth Range
  link.
* `MultiSelectList` — QListWidget with extended selection that reports 1-based index vectors
  (curROI / curOverlay / clipping overlay) and accepts the `"* "` prefixes of the clipping list.

## 3. How the GUI talks to the model (no Qt in core)

* **Controls → model:** each widget callback is the MATLAB callback ported 1:1 (notes/03 §1):
  `view_set(...)`, then `refresh` (debounced: slider drags coalesce to one redraw per frame).
* **Model → controls:** `mlr.gui_set(view, param, value)` is the mlrGuiSet port. The GUI installs a
  `GuiController` whose `gui_set` updates widgets with signals blocked (no feedback loops), including
  the base-type row swaps, enable/disable rules (multi-overlay selection disables Min/Max and the
  clipping list) and menu enabling (Export surface, Calculate Distance, ROI tools on surfaces).
* `mlr.refresh_display(view_num)` → schedule a redraw of that view's window.
* `mlr.ask(...)` → Qt dialogs: a generic **ParamsDialog** (port of mrParamsDialog: string/number/
  popupmenu/checkbox/array/pushbutton, groups and contingencies) used by every edit/analysis
  dialog; QMessageBox for yes/no; QFileDialog for file choices.
* Window lifecycle = mrOpenWindow / mrQuit: `mr_open_window(figure=<window>)` restores
  mrLastView; closing the window calls `mr_save_view` (+ prefs/figure location), as mrQuit.
* **Menus from the registry** (session 8): `MainWindow._add_registry_items(qmenu, path)` fills a
  menu from `plugins.registry.menu_description(path)`; each item runs its entry through
  `_run_registered` (wait cursor, error dialog titled with the entry, '<title> done', one
  analysis at a time except `concurrent` items). When a menu opens, `_update_registered_actions`
  applies `gui/logic.py registry_actions_state` (enabling and label rules, busy state) and
  disables registry submenus with nothing enabled. Interrogate Overlay heads the Plots menu.
* **Graph windows**: plots and interrogators show FigureSpecs with `mlr.ui.show_figure`; the
  window's QtUI binds each figure to a `gui/graphwindow.py` GraphWindow (pyqtgraph: plots,
  `ImageItem` images in RGB from `plot/figure.py image_rgb`, reference lines, texts), keeps the
  current graph window (selectGraphWin's 'Replace' / 'Make new') and named windows, maps clicks
  to panel data coordinates and keys to names for the spec's handlers, and closes them all with
  the main window. Window ▸ New Graph Window opens an empty current graph window.
* **getpts** (`mlr.ui.get_points`, Calculate Distance): `MainWindow.pick_points` runs the ROI
  tools' polyline machinery (roi/tools.py `RoiTool('line')`: click adds, double-click/Enter
  finishes, Backspace removes, Esc cancels) in a local event loop and returns the points in
  axes units; the final line stays until the next redraw.
* **The polygon and line tools' corners are handles** (2026-12-19, his request): until the tool
  finishes, a click does what getpts does and a drag edits -- a dragged corner moves, a dragged
  edge gives a new corner, Backspace removes the corner under the pointer, a click on a polygon's
  first corner closes the outline, Return accepts. The state machine is Qt-free (roi/tools.py,
  "Editing": it measures its pick distances on the screen with the `scale` the window gives it at
  every event, and keeps dragged corners inside the `bounds`); gui/imageview.py gives it Qt's own
  mouse moves -- a move with the left button held as 'drag' (Qt's state of the buttons: vispy's
  moves carry the button of the press it saw, none for a double click's second press),
  unrounded positions -- and draws the handles
  (`set_preview`); the roiPolygonMethod preference says what ends a polygon (getpts / roipoly /
  getptsNoDoubleClick). Since the same session's second part: a drag that starts inside a closed
  outline moves all of it (`RoiTool.moving`, `hot_inside`: the four-arrows cursor), and the arrow
  keys move the corner under the pointer or the whole outline (`RoiTool.nudge`; the window's
  `_nudge_shortcuts`, QShortcuts enabled only while a polygon or line has a corner, so that
  View > Arrow Keys keeps the keys otherwise -- a QShortcut is found before the KeyPress that the
  application-wide filter reads).
* **The pixels a tool would take are tinted and counted** (2026-12-19, his choice):
  `RoiTool.pending()` is what draw_roi would be given if the tool ended now; roi/draw.py
  `pixel_mask` turns it into the image's pixels with the code the *_coords functions use (so the
  picture cannot drift from what is applied: tests/test_roi_tools.py compares them on random
  input); the window (`_tool_fill`, after every tool event, only when the pending input changed)
  gives the mask to `ImageView.set_fill` -- an RGBA Image visual made right after the image, so
  over it and under everything a redraw adds -- and writes the number into a permanent label of
  the status bar (the message area is the hint's). F (`_toggle_fill`) hides the tint.
* **Freehand and Brush** (2026-12-19, his choice; ROI > Create / Add / Subtract, after MATLAB's
  tools): both live in roi/tools.py as strokes of the same press / move-with-the-button / release
  events the polygon's drags use. A freehand trace ends as a closed polygon (`simplify`, 1.5
  screen pixels) and the tool's `outline` turns from None to 'polygon': everything that edits a
  polygon -- the window asks `tool.outline`, not the descriptor -- works on it. The brush keeps
  its strokes as sets of pixels (painted or unpainted, in their order: Backspace pops one) and
  ends with them as `selected`, so draw_roi needs nothing new ('single voxels'); its size is
  `tool.radius`, kept by the window (`_brush_radius`) from one brush to the next. Their
  `pending()` feeds the tint as the other tools' does.
* **ROI > Draw Around Other ROIs** (2026-12-19, his choice: borders shared between neighbouring
  ROIs): a checkable item after Undo -- the window's state, not a preference (MATLAB's
  ~/.mrDefaults.mat is not given a key it does not know). roi/draw.py `draw_roi(keep_out=True)`
  drops, when adding, the coordinates whose voxel another *shown* ROI holds
  (`held_by_other_rois`: viewGet visibleROIs without the current ROI, in the base's voxels as
  the display places them); `other_rois_mask` is the same test on the image's pixels, for the
  tint. The window finds that mask once a redraw (`_others_now`; `_draw` forgets it).
* **The surface polygon's points can be moved** (2026-12-19, his choice: "corner dragging on
  surfaces"). Not by a drag: a press on the 3-D view is vispy's camera's (it turns the surface),
  and what is under a press is only known after a pick; taking the press away from the camera
  would need a press / drag / release protocol in the scene framework (plot/scene3d.py handlers,
  gui/sceneview.py handle_event, core/ui.py SceneHandle). Instead a point is **picked up with M**
  (the one nearest the vertex under the pointer), goes with the hover (`RoiTool.hover_vertex`,
  from the scene's on_move) and is put down by the next click -- the clicks' meaning is
  untouched, the surface can be turned while a point is carried, and nothing in the framework
  changed. The window keeps the paths (`_surf_paths`) and limits a carried point's searches
  (SURFACE_HOVER_LIMIT). If a true drag is wanted later: the framework's protocol is the work.
* **The 2-D image zooms and moves** (2026-12-19, his request; mrLoadRet's window has neither).
  What is shown is a gui/viewport.py `Viewport` -- Qt-free: the image's extent, the canvas' size,
  a zoom (1 = fitted, exactly the view `set_range(margin=0)` gave; the closest view shows 8 image
  pixels along the canvas' smaller side) and a centre kept where no more background shows than
  has to; tests/test_viewport.py. gui/imageview.py is its shell and the camera's only writer
  (`_apply_view` gives it the viewport's rectangle and lays the tools' dark surround out again,
  which is measured in screen pixels); Qt's events are read in the canvas' event filter, before
  vispy -- a wheel's notch zooms about the pointer, a scroll that comes with a phase (a
  trackpad's, a Magic Mouse's) moves the image and zooms it with Command, a pinch
  (ZoomNativeGesture) zooms, a drag with the middle button or with Space held moves it; the
  presses, moves and releases of such a drag are used up there (every button whose press was
  used up has its release used up too), so neither vispy nor an ROI tool sees them. **Not told
  apart by pixelDelta**: Qt's Cocoa plugin gives a classic wheel's notch a distance in pixels too
  (scrollWheel: in qnsview_mouse.mm); the scroll phase is what a classic wheel lacks. After a
  zoom or a move the readout and an ROI tool are told what is under the pointer now, as by a
  move (`_refresh_pointer`: with the buttons the event says are held -- a gesture has none: the
  application's). Space is seen by the window's application-wide key filter (`_pan_key_event`:
  only while the pointer is over the image, the window active, no text being typed, no dialog or
  popup up; its hold ends with the key's release or when the window is left). The zoom and
  place stay while `show_image`'s `view_key` (base number and name, slice orientation), the
  image's shape and its aspect are the same -- a surface or the multi-axis page in between
  changes nothing. `view_changed` (the user's zooms and moves, and resizes; not a redraw that
  fits another image) tells the window, which gives an active ROI tool its new `scale`. View >
  Zoom In / Zoom Out / Zoom to Fit (Ctrl+= and Ctrl++, Ctrl+-, Ctrl+0: Command on the Mac).
* **No key changes a camera** (gui/cameras.py, 2026-12-19, found by the zoom's review): every
  vispy camera resets itself when Backspace reaches its canvas (`BaseCamera.viewbox_key_event`,
  whatever `interactive` says; a PanZoomCamera to the rectangle (0, 0, 1, 1)). The 2-D image's
  camera, the multi-axis panels' and the 3-D renderer's are subclasses that ignore keys.

## 4. Rendering

1. **M1: reference renderer in the window.** `render.display.refresh_display(v)` produces the
   exact MATLAB image; the ImageView shows it as a texture and draws ROI outline segments as line
   visuals. Correct by construction and enough to build and test the whole GUI.
2. **M2: GPU renderer** (PLAN §3.3): base and scan overlays as 3-D float textures; base2scan,
   clip, range, colormap LUT, alpha and blending in a fragment shader; slider drags = uniform
   updates. Accepted when the GPU output equals the reference renderer pixel for pixel in an
   offscreen test (`pytest -m gui` on the Mac), for the Phase 2 states.
3. Surfaces (Phase 5): per-vertex colours from the reference pipeline first, then a vertex-shader
   version; unlit, orthographic, MATLAB az/el; ROI as a per-vertex attribute.

## 5. Keyboard

* mrLoadRet's accelerators (notes/03 §4) as Cmd+key on macOS (Qt maps Ctrl→Cmd), **except** where
  they collide with macOS conventions: proposal — Cmd-Q stays *Quit* (contiguous-ROI create moves to
  Cmd-Option-Q; Cmd-Shift-Q, first proposed, is macOS's Log Out), Cmd-W stays *Close window* (subtract-polygon → Cmd-Shift-W); keep Cmd-A/S/V/Z as
  mrLoadRet's ROI shortcuts because the window has no text-editing focus there (edit boxes keep the
  standard meaning while focused). All configurable in Preferences. *Agreed with the user
  2026-11-20.*
* Arrow keys (mrAcceleratorKeys, inactive in MATLAB): ←/→ slice, ↑/↓ scan when the image has
  focus — opt-in preference.

## 6. Phase 3 milestones (what the user runs on the Mac)

| milestone | content | check |
|---|---|---|
| 3.1 window shell | menus (P0 items wired to existing functions, others disabled), left column with all controls bound to view_get/view_set, base-type row swapping, ImageView with the reference renderer, colorbar, status line, open session → restore mrLastView, quit → save | user opens the example session, browses groups/scans/bases/overlays; `pytest -m gui` smoke tests (pytest-qt) |
| 3.2 interaction | slice/scroll, rotate, gamma, clip/alpha sliders, depth controls, multi-select overlays/ROIs, ROI display modes and labels, mouse readout, Interrogate Overlay with corAnalPlot/timecoursePlot (pyqtgraph graph window) | manual checklist vs MATLAB side by side |
| 3.3 GPU renderer | shader pipeline for volumes and flats; offscreen pixel test vs `render/` | `pytest -m gui` pixel tests; performance targets of PLAN §3.4 |
| 3.4 dialogs | ParamsDialog; Edit Overlay, Edit Base, Preferences, Info dialogs; Analysis ▸ View/Modify Params (corAnal path) | manual |

Phase 4 (ROI drawing/editing), Phase 5 (flats/surfaces + Flat/Surface/3D viewers), Phase 6
(corAnal compute) follow PLAN §4.

## 7. Dependencies

`pip install -e '.[gui]'` adds PySide6, vispy, pyqtgraph (and pytest-qt for GUI tests). The
Claude sandbox cannot run Qt/OpenGL: GUI code is written there, run and screenshotted by the user.
