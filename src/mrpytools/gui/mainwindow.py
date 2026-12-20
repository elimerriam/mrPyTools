"""The main window: mrLoadRet's layout as modified by GLM_v2 (notes/06_gui_plan.md).

Left column (same controls and rows as MATLAB, Qt layouts), image view + colorbar + an always
visible coordinate status line on the right, mrLoadRet's menu tree. The menus that hold
view-level commands -- Analysis, Plots, Overlays, File > Import / Export, the sections of File >
Base anatomy and File > ROI between the window's Load and Save items, the ROI menu's section
after Combine, Edit > Scan and Edit's
Select Plugins section -- are built from the analysis registry (plugins/registry.py
REGISTRY_MENUS; items not ported yet are its disabled placeholders); the items that need the
window itself (file dialogs, Interrogate Overlay, the ROI tools, Quit, ...) are built here. All
behaviour goes through gui/logic.py and the registry's Qt-free commands; this module only builds
widgets, forwards user actions and applies ``logic.widget_state`` back to the widgets.

The panels plugins add to the view (core/panels.py; mlrAnatomy's 'Multiple base display') are
drawn in a column right of the image (gui/paneldock.py PanelColumn: MATLAB's x 0.75, width 0.25
of the figure -- its preferred width: it narrows, to 200 pixels at least, before the window
widens --, panels stacked from the top), shown while one of them is visible -- the image area
narrows then, as mlrGuiSet 'dispPanel' narrows MATLAB's image axes. The window follows the panel
model's events (core/panels.py add_listener, from open_view until the window closes) and puts a
checked item per panel into the View menu after Remove All Overlays (MATLAB's mlrAdjustGUI
addPanel), which hides and shows it. A panel's control, like every command, first ends an ROI
tool or getpts in progress (the column's before_edit hook: _cancel_tool).

A window shows one view (MATLAB's figure per view). Window > New Window opens another on the same
session (mrOpenWindow('',[]): a view of its own, opened without mrLastView.mat); one QtUI serves
every window (core/windows.py routes a view's mlrGuiSet / refreshMLRDisplay to its window,
dialogs to the window that asked) and the windows share the graph windows and the job runner.
Closing one of several windows deletes its view (deleteView); closing the last, or File > Quit
in any (mrQuit), saves its mrLastView.mat and closes the session (closeEvent, _quit); the
application's Quit event (the Dock's Quit, logging out) is File > Quit of the asking window
(_application_quit). While a window's command waits half-way in a nested event loop (its
progress bar, a dialog it floats, the points it picks), quitting, closing that window and the
other windows' commands that change the session refuse (core/windows.py WindowSet.busy_window).

A window opened read-only (``--read-only``; Window > New Window's windows take it) makes the
session read-only for the whole process (core/mlr.py ``mlr.read_only``, set in open_view):
nothing is written into it. The commands that would write refuse before they run -- no dialog,
the status bar says why (core/mlr.py read_only_message): the registry's items marked
``writes_session`` (_run_registered, plugins/registry.py read_only_refusal: every analysis,
motion compensation, Average, Concatenate, the scan-adding imports, Edit > Scan's writers, ...),
a click with the makeFlat interrogator (_interrogate_coords), and the window's own items that
write (_session_act / _session_command: File > ... Save, Write Readme.txt, Save mrSession, Edit
mrSession, Edit > Group's New / Delete / Edit Group). View/Modify Params & Recompute shows the
analysis' parameters and refuses only the recompute after OK (plugins/registry.py
recompute_analysis); Edit > Base Anatomy > Transforms > sform / base2scan change the base in
memory only and say that nothing was saved (edit/transforms.py). The items stay enabled (a
disabled item reads as not ported), and mrLastView.mat is not saved when the last window closes.
Below the commands the writers refuse whatever calls them (io/writeguard.py): such a refusal is
a warning in the status bar, not an error dialog (core/ui.py report_error, ``declined``).
"""

from __future__ import annotations

import contextlib
import os

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..core import panels as CP
from ..core.ui import report_error
from ..core.view import view_get
from ..core.windows import window_method
from ..io.matfile import is_empty
from . import logic as L
from .colorbar import ColorbarView
from .imageview import ImageView, image_aspect
from .paneldock import PanelColumn
from .viewport import ZOOM_STEP
from ..roi import commands as RC
from ..roi import ops as ROPS
from ..roi.draw import draw_roi, pixel_mask
from ..roi.tools import RoiTool
from ..edit import filesave as FS
from ..edit import info as INFO
from ..edit import objects as EO
from ..edit import overlay as EOV
from ..edit import prefs as EPREFS
from ..edit import transforms as TR
from .widgets import MultiSelectList, SliderEdit, blocked

__all__ = ["MainWindow"]

LEFT_WIDTH = 270
JOB_SHUTDOWN_SECONDS = 60       # closing waits this long for a cancelled analysis' worker thread
NEW_WINDOW_OFFSET = 30          # Window > New Window opens this many pixels right of and below


#: Run a method as its window's code (core/windows.py window_method: the wrapper keeps a fixed
#: signature, so that PySide6 gives it a signal's arguments).
_in_window = window_method


def _bold(text):
    lab = QtWidgets.QLabel(text)
    f = lab.font()
    f.setBold(True)
    lab.setFont(f)
    return lab


def _combo():
    """A popup that doesn't widen the left column to its longest entry (base names are long)."""
    cb = QtWidgets.QComboBox()
    cb.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    cb.setMinimumContentsLength(8)
    return cb


def _first(x, default=0.0) -> float:
    """The first number of a viewGet value ([] or None: ``default``)."""
    if x is None or is_empty(x):
        return float(default)
    return float(np.ravel(np.asarray(x, dtype=float))[0])


def _hrow(*items, margins=(0, 0, 0, 0)):
    w = QtWidgets.QWidget()
    lay = QtWidgets.QHBoxLayout(w)
    lay.setContentsMargins(*margins)
    lay.setSpacing(6)
    for it in items:
        if it is None:
            lay.addStretch(1)
        elif isinstance(it, tuple):
            lay.addWidget(it[0], it[1])
        else:
            lay.addWidget(it)
    return w


#: while a point of the surface polygon is carried by the pointer, its paths to its neighbours are
#: looked for no further than this many vertices (roi/surface.py shortest_path ``limit``): a
#: search over a whole hemisphere at every move of the mouse would hold the window up
SURFACE_HOVER_LIMIT = 4000


class MainWindow(QtWidgets.QMainWindow):
    # the 3-D view on screen -- the surface display or the multi-axis display's 3-D panel, a
    # gui/mainscene.py Scene -- as (kind 'surface' | 'multi', baseNum, its refresh_display output),
    # so that it is rebuilt without computing the display again when only its extra items (marks,
    # ROI-tool feedback) or its interaction change (_build_scene); None for a 2-D image
    _scene_out = None
    _surface_marks = ()             # an interrogator's marks on the surface: this redraw's items
    _surface_preview = ()           # the surface ROI tool's feedback: scene items
    _tool_prefix = ""               # the active ROI tool's status-bar text: 'Add: ' ... (_show_tool_hint)
    _tool_hint = None               # ... and the text shown last
    _zoom_said = 1.0                # the 2-D image's zoom the status bar said last (_view_changed)
    _nudge_shortcuts = ()           # the arrow keys of the polygon and line tools (_build_tool_shortcuts)
    _fill_on = True                 # the pixels an ROI tool would take are tinted on the image (F: _toggle_fill)
    _fill_key = None                # ... what the tint was last made for,
    _fill_count = None              # ... how many pixels it is (None: no tool that takes pixels),
    _count_label = None             # ... and the status bar's label that says so
    _brush_radius = None            # the brush's size as [ and ] left it (the next brush starts with it)
    _keep_out = False               # ROI > Draw Around Other ROIs: drawing leaves out the voxels they hold
    _others_mask = None             # ... the image's pixels that show them (None: to be found: _others_now)
    _surf_paths = None              # the surface polygon tool's paths between its vertices, kept: {(a, b): path}
    _read_only = False              # opened with --read-only (the read_only property)

    @property
    def read_only(self) -> bool:
        """The window was opened read-only (``--read-only``; Window > New Window's windows take
        it) or the session is (core/mlr.py ``mlr.read_only``, which such a window sets when it
        opens its view): mrLastView.mat is not saved when it closes, and every command that
        writes into the session refuses (_run_registered, _session_command)."""
        from ..core.mlr import mlr
        return bool(self._read_only or mlr.read_only)

    @read_only.setter
    def read_only(self, value):
        self._read_only = bool(value)

    def __init__(self, read_only: bool = False):
        super().__init__()
        self.v = None
        self.read_only = read_only
        # the QtUI of the session's windows (installed as mlr.ui by the first, joined by the
        # others: open_view; core/windows.py routes a view's calls to its window), until closed
        self._ui = None
        #: the widget values viewGet's GUI branches read for this window's view -- MATLAB's
        #: guidata(view.figure) (core/windows.py WindowsUI.view_gui_state; logic.update_gui_state)
        self.gui_state = {}
        self._quit_confirmed = False              # File > Quit asked already (_quit)
        self._closed = False                      # closeEvent accepted (until open_view again)
        self._closing = False                     # closeEvent under way (its job stopped: QtUI._job_state)
        self._state = {}
        self._clip_sel = 1
        self._interrogate = False
        self._arrow_keys = False                  # View > Arrow Keys (opt-in; mrAcceleratorKeys is off in MATLAB)
        self._interrogator = "corAnalPlot"        # MLR.interrogator{viewNum}.interrogator
        self._tool = None                         # active ROI drawing tool (roi/tools.py)
        self._picking = None                      # getpts in progress (pick_points): tool, loop, points
        self._registered_actions = {}             # registry entry name -> QAction
        #: the window's own items that write into the session (_session_act): QAction -> its
        #: title in the read-only refusal (_session_command)
        self._session_actions = {}
        self._registry_menus = {}                 # registry submenu path -> QMenu
        # the plugins' panels (core/panels.py): the View menu's item per panel, and the listener
        # that follows the panel model from open_view until the window closes (one bound
        # method, so that remove_listener finds it)
        self._panel_actions = {}                  # Panel -> its checkable View menu item
        self._panel_listener = self._panel_event
        self._sync_timer = QtCore.QTimer(self)
        self._sync_timer.setSingleShot(True)
        self._sync_timer.setInterval(0)
        self._sync_timer.timeout.connect(self.sync)
        self._refresh_timer = QtCore.QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self.refresh)
        # analyses compute in a worker thread (core/jobs.py, gui/jobs.py), one at a time for the
        # session's windows: _jobs is the job runner their QtUI keeps (set by open_view; None
        # before). A job's end -- install, which may switch the group -- waits while a command
        # runs in any window (its progress bar or drawnow processes events) or getpts picks
        # points in its local event loop (pick_points), as it waits for a modal dialog
        # (_job_can_end)
        self._jobs = None
        self._commands_running = 0                # Analysis-menu commands half-way (no redraws)
        self._build_left()
        self._build_right()
        # the image pane and, right of it, the plugins' panels (shown while one is visible: the
        # image narrows then). A share of the window's width rather than a third splitter pane or
        # a QDockWidget: MATLAB's panels sit at x 0.75, 0.25 of the figure wide, and the user
        # cannot float, move or resize them. The share is the column's preferred (and largest)
        # width, not a fixed one: in a window too narrow for it and the image pane's least width
        # the column narrows (down to 200 pixels) before the window widens -- a fixed share would
        # make Qt widen the window to fit, which widens the column, and so on
        self.rightArea = QtWidgets.QWidget()
        self.panelColumn = PanelColumn(self.rightArea)
        # a panel's control ends an ROI tool or getpts in progress, as every other command does
        self.panelColumn.before_edit = self._cancel_tool
        ra = QtWidgets.QHBoxLayout(self.rightArea)
        ra.setContentsMargins(0, 0, 0, 0)
        ra.setSpacing(0)
        ra.addWidget(self.right, 1)
        ra.addWidget(self.panelColumn, 0)
        self.panelColumn.hide()               # (until one of its panels is visible)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        splitter.addWidget(self.left)
        splitter.addWidget(self.rightArea)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([LEFT_WIDTH, 900])
        self.setCentralWidget(splitter)
        self._build_menus()
        self._build_tool_shortcuts()
        QtWidgets.QApplication.instance().installEventFilter(self)
        # quitting without closing the window (closeEvent stops a running job too)
        QtWidgets.QApplication.instance().aboutToQuit.connect(self._stop_jobs)
        self.statusBar()                      # created now, so the image area doesn't jump later
        # the number of pixels an ROI tool would take (_tool_fill), at the status bar's right end
        self._count_label = QtWidgets.QLabel("")
        self.statusBar().addPermanentWidget(self._count_label)
        self._count_label.hide()
        # a timed message (a zoom's, a menu item's) over an ROI tool's hint: the hint comes back
        self.statusBar().messageChanged.connect(self._status_changed)
        QtWidgets.QApplication.instance().focusChanged.connect(self._enable_nudge_keys)
        self.resize(1180, 820)
        self.panelColumn.fit_width(self.width())

    # ======================================================================================
    # left column
    # ======================================================================================
    def _build_left(self):
        col = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(col)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(4)

        # --- group / scan
        self.groupPopup = _combo()
        self.groupPopup.activated.connect(lambda i: self._do(L.on_group, i + 1))
        lay.addWidget(_hrow(_bold("Group"), (self.groupPopup, 1)))
        self.scanSE = SliderEdit(1, 1, integer=True, edit_width=44)
        self.scanSE.committed.connect(lambda val, t: self._do(L.on_scan, val))
        lay.addWidget(_hrow(_bold("Scan"), (self.scanSE, 1)))

        # --- base
        self.basePopup = _combo()
        self.basePopup.activated.connect(lambda i: self._do(L.on_base, i + 1))
        lay.addWidget(_hrow(_bold("Base"), (self.basePopup, 1)))

        # rows that swap with the base type: page 0 = volume, page 1 = flat/surface
        self.sliceSE = SliderEdit(1, 1, integer=True, edit_width=44)
        self.sliceSE.committed.connect(lambda val, t: self._do(L.on_slice, val))
        self.minDepthSE = SliderEdit(0, 1, edit_width=44)
        self.minDepthSE.committed.connect(lambda val, t: self._depth("min", val))
        self.stackA = QtWidgets.QStackedWidget()
        self.stackA.addWidget(_hrow(QtWidgets.QLabel("Slice"), (self.sliceSE, 1), margins=(10, 0, 0, 0)))
        self.stackA.addWidget(_hrow(QtWidgets.QLabel("Cortical Depth"), (self.minDepthSE, 1), margins=(10, 0, 0, 0)))
        lay.addWidget(self.stackA)

        self.orientGroup = QtWidgets.QButtonGroup(self)
        radios = []
        for k, (label, name) in enumerate((("sagittal", "sagittal"), ("axial", "axial"), ("coronal", "coronal"))):
            rb = QtWidgets.QRadioButton(label)
            rb.clicked.connect(lambda checked, n=name: self._do(L.on_slice_orientation, n))
            self.orientGroup.addButton(rb, k)
            radios.append(rb)
        self.radio_sag, self.radio_ax, self.radio_cor = radios
        self.maxDepthSE = SliderEdit(0, 1, edit_width=44)
        self.maxDepthSE.committed.connect(lambda val, t: self._depth("max", val))
        self.stackB = QtWidgets.QStackedWidget()
        self.stackB.addWidget(_hrow(*radios, None))
        self.stackB.addWidget(_hrow(QtWidgets.QLabel("max"), (self.maxDepthSE, 1), margins=(10, 0, 0, 0)))
        lay.addWidget(self.stackB)

        self.axisGroup = QtWidgets.QButtonGroup(self)
        axis_radios = []
        for k, label in enumerate(("Single", "Multi", "3D")):
            rb = QtWidgets.QRadioButton(label)
            rb.clicked.connect(lambda checked, kk=k: self._do(L.on_multi_axis, kk))
            self.axisGroup.addButton(rb, k)
            axis_radios.append(rb)
        self.linkDepth = QtWidgets.QCheckBox("Fix Depth Range")
        self.linkDepth.setChecked(True)
        self.stackC = QtWidgets.QStackedWidget()
        self.stackC.addWidget(_hrow(*axis_radios, None))
        self.stackC.addWidget(_hrow(self.linkDepth, None, margins=(10, 0, 0, 0)))
        lay.addWidget(self.stackC)

        self.gammaSE = SliderEdit(0, 5, edit_width=44)
        self.gammaSE.set_range(0, 5, 0.01, 0.1)
        self.gammaSE.committed.connect(lambda val, t: self._do(L.on_gamma, val))
        lay.addWidget(_hrow(QtWidgets.QLabel("Gamma"), (self.gammaSE, 1), margins=(10, 0, 0, 0)))
        self.rotateSE = SliderEdit(0, 360, edit_width=56, wrap=True)
        self.rotateSE.set_range(0, 360, 1 / 360, 10 / 360)
        self.rotateSE.committed.connect(lambda val, t: self._set_angle("rotate", val))
        self.rotateSE.moved.connect(lambda val: self._live_angle("rotate", val))
        lay.addWidget(_hrow(QtWidgets.QLabel("Rotate"), (self.rotateSE, 1), margins=(10, 0, 0, 0)))

        self.tiltSE = SliderEdit(0, 360, edit_width=56, wrap=True)
        self.tiltSE.committed.connect(lambda val, t: self._set_angle("tilt", val))
        self.tiltSE.moved.connect(lambda val: self._live_angle("tilt", val))
        self.gyrusCheck = QtWidgets.QCheckBox("Show Gyrus/Sulcus Boundaries")
        self.gyrusCheck.clicked.connect(lambda on: self._do(L.on_gyrus, on))
        self.stackD = QtWidgets.QStackedWidget()
        self.stackD.addWidget(QtWidgets.QWidget())
        self.stackD.addWidget(_hrow(QtWidgets.QLabel("Tilt"), (self.tiltSE, 1), margins=(10, 0, 0, 0)))
        self.stackD.addWidget(_hrow(self.gyrusCheck, None, margins=(20, 0, 0, 0)))
        lay.addWidget(self.stackD)
        for st in (self.stackA, self.stackB, self.stackC, self.stackD):
            st.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Fixed)

        # --- ROIs (GLM_v2)
        lay.addSpacing(6)
        self.labelsCheck = QtWidgets.QCheckBox("Display Labels")
        self.labelsCheck.clicked.connect(lambda on: self._do(L.on_label_rois, on))
        lay.addWidget(_hrow(_bold("ROIs"), self.labelsCheck, None))
        self.displayMode = _combo()
        self.displayMode.addItems([m for m, _ in L.DISPLAY_MODES])
        self.displayMode.activated.connect(lambda i: self._do(L.on_display_mode, i))
        lay.addWidget(_hrow(QtWidgets.QLabel("Display mode"), (self.displayMode, 1), margins=(10, 0, 0, 0)))
        self.roiList = MultiSelectList()
        self.roiList.setMinimumHeight(54)
        self.roiList.selection.connect(lambda sel: self._do(L.on_roi_selection, sel))
        lay.addWidget(self.roiList, 2)

        # --- analysis / overlays (GLM_v2)
        lay.addSpacing(6)
        self.analysisPopup = _combo()
        self.analysisPopup.activated.connect(lambda i: self._do(L.on_analysis, i + 1))
        lay.addWidget(_hrow(_bold("Analysis"), (self.analysisPopup, 1)))
        self.clipAcross = QtWidgets.QCheckBox("Clip across overlays")
        self.clipAcross.clicked.connect(lambda on: self._do(L.on_clip_across, on))
        lay.addWidget(_hrow(_bold("Overlays"), self.clipAcross, None))
        self.overlayList = MultiSelectList()
        self.overlayList.setMinimumHeight(64)
        self.overlayList.selection.connect(lambda sel: self._do(L.on_overlay_selection, sel))
        lay.addWidget(self.overlayList, 3)
        lay.addWidget(QtWidgets.QLabel("Clipping overlays"))
        self.clipList = MultiSelectList(multi=False, fit_rows=4)
        self.clipList.setMinimumHeight(48)
        self.clipList.selection.connect(self._clipping_selected)
        lay.addWidget(self.clipList, 1)
        # Min/Max: the edits on one row, each slider on its own row (as GLM_v2 lays them out)
        self.minSE = SliderEdit(0, 1, edit_width=90)
        self.maxSE = SliderEdit(0, 1, edit_width=90)
        self.minSE.formatter = self.maxSE.formatter = L.this_num2str
        self.minSE.committed.connect(lambda val, t: self._do(L.on_overlay_min, val, self.minSE.range(), t))
        self.maxSE.committed.connect(lambda val, t: self._do(L.on_overlay_max, val, self.maxSE.range(), t))
        lay.addWidget(_hrow(QtWidgets.QLabel("Min"), self.minSE.edit, None, QtWidgets.QLabel("Max"), self.maxSE.edit))
        lay.addWidget(self.minSE.slider)
        lay.addWidget(self.maxSE.slider)
        self.alphaSE = SliderEdit(0, 1, edit_width=44)
        self.alphaSE.set_range(0, 1, 0.1, 0.5)
        self.alphaSE.committed.connect(lambda val, t: self._do(L.on_alpha, val))
        lay.addWidget(_hrow(QtWidgets.QLabel("Alpha"), (self.alphaSE, 1), margins=(10, 0, 0, 0)))

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(col)
        scroll.setMinimumWidth(LEFT_WIDTH)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.left = scroll

    # ======================================================================================
    # right pane: image, colorbar, status line
    # ======================================================================================
    def _build_right(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(4, 8, 8, 4)
        bg = self.palette().color(QtGui.QPalette.ColorRole.Window)
        self.imageView = ImageView(bgcolor=(bg.redF(), bg.greenF(), bg.blueF()))
        self.imageView.mouse_pixel.connect(self._mouse_moved)
        self.imageView.clicked.connect(self._mouse_clicked)
        self.imageView.pointer.connect(self._tool_pointer)
        self.imageView.view_changed.connect(self._view_changed)
        self.imageView.scroll_unused.connect(lambda: self.show_message(
            "Zoom: a pinch, a scroll with Command held, or View > Zoom In (a scroll moves the zoomed image)", 5000))
        self.imageView.surface_pointer.connect(self._surface_pointer)
        self.imageView.multi_pixel.connect(self._multi_moved)
        self.imageView.multi_clicked.connect(self._multi_clicked)
        self._multi_shapes = {}
        lay.addWidget(self.imageView, 1)
        self.colorbar = ColorbarView()
        lay.addWidget(self.colorbar)

        status = QtWidgets.QWidget()
        sl = QtWidgets.QHBoxLayout(status)
        sl.setContentsMargins(0, 2, 0, 2)
        self.interrogatorPopup = QtWidgets.QComboBox()
        self.interrogatorPopup.addItems(["Interrogator"] + L.interrogator_choices())
        self.interrogatorPopup.activated.connect(lambda i: self._interrogator_chosen(i))
        self.interrogatorEdit = QtWidgets.QLineEdit(self._interrogator)
        self.interrogatorEdit.setFixedWidth(140)
        self.interrogatorEdit.editingFinished.connect(self._interrogator_edited)
        sl.addWidget(self.interrogatorPopup)
        sl.addWidget(self.interrogatorEdit)
        self._readouts = {}
        # the readouts share the row's width (stretch) instead of claiming their text's: a
        # QLabel's least width is its text's, so a long coordinate made the image pane's least
        # width -- and the window -- wider (with the panels' column showing, again and again). A
        # value keeps the room of a short scan coordinate; a longer one is cut off only in a
        # window too narrow for it (with the panel and the interrogator's popup and box showing,
        # the window's least width stays below its default 1180 pixels)
        least = self.fontMetrics().horizontalAdvance("[00 00 00]") + 4
        for key, title in (("scan", "Scan"), ("base", "Base"), ("third", "Magnet"), ("overlay", "")):
            box = QtWidgets.QVBoxLayout()
            t = QtWidgets.QLabel(title)
            val = QtWidgets.QLabel("")
            for lab in (t, val):
                lab.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                lab.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,
                                  QtWidgets.QSizePolicy.Policy.Preferred)
            val.setMinimumWidth(least)
            box.addWidget(t)
            box.addWidget(val)
            sl.addLayout(box, 2 if key == "overlay" else 1)
            self._readouts[key] = (t, val)
        lay.addWidget(status)
        self._set_interrogate(False)
        self.right = w

    # ======================================================================================
    # menus (notes/03 section 3). The registry's menus (plugins/registry.py REGISTRY_MENUS) are
    # filled from its description, each in one place below; the rest is the window's own.
    # ======================================================================================
    def _build_menus(self):
        mb = self.menuBar()
        self._roi_show_actions = {}

        def menu(parent, title):
            return parent.addMenu(title)

        act = self._act
        # the window's own items that write into the session: refused in a read-only one
        # (_session_act, _session_command)
        sact = self._session_act

        f = menu(mb, "File")
        # File > Base anatomy and File > ROI: the window's Load and Save items (their Qt file
        # dialogs) around the registry's section (plugins/registry.py '/File/Base anatomy': Use
        # current scan, Export surface, the imports and what plugins add -- mlrAnatomy's Make
        # plane; '/File/ROI': Load from volume directory, Import and what plugins add --
        # mlrAnatomy's Import Freesurfer Label)
        b = menu(f, "Base anatomy")
        act(b, "Load", self._load_anat)
        act(b, "Load from volume directory", lambda: self._load_anat(volume_dir=True))
        self._add_registry_items(b, "/File/Base anatomy")
        # Save As... writes the file the user names (inside the session's folder refused:
        # io/writeguard.py)
        sact(b, "Save", "Save base anatomy", "_file_command", lambda v: FS.save_base(v),
             "Saved base anatomy", sep=True)
        act(b, "Save As...", self._save_base_as)
        b.aboutToShow.connect(self._update_registered_actions)
        a = menu(f, "Analysis")
        act(a, "Load", self._load_analysis)
        sact(a, "Save", "Save analysis", "_file_command",
             lambda v: FS.save_analysis(v, confirm=True), "Saved analysis", sep=True)
        sact(a, "Save All", "Save all analyses", "_file_command",
             lambda v: FS.save_all_analyses(v, confirm=True), "Saved all analyses")
        o = menu(f, "Overlay")
        act(o, "Load", self._load_overlay)
        sact(o, "Save", "Save overlay", "_file_command",
             lambda v: FS.save_overlay(v, confirm=True), "Saved overlay")
        sact(o, "Save All", "Save all overlays", "_file_command",
             lambda v: FS.save_all_overlays(v, confirm=True), "Saved all overlays")
        r = menu(f, "ROI")
        act(r, "Load", self._load_roi)
        self._add_registry_items(r, "/File/ROI")
        sact(r, "Save selected ROI(s)", "Save ROIs", "_save_rois", "selected", sep=True)
        sact(r, "Save Many", "Save ROIs", "_save_rois", "many")
        sact(r, "Save All", "Save ROIs", "_save_rois", "all")
        r.aboutToShow.connect(self._update_registered_actions)
        f.addSeparator()
        self._add_registry_submenu(f, "Import", "/File/Import")
        self._add_registry_submenu(f, "Export", "/File/Export")
        sact(f, "Write Readme.txt", "Write Readme.txt", "_file_command",
             lambda v: self._write_readme(v), "Wrote Readme.txt", sep=True)
        sact(f, "Save mrSession", "Save mrSession", "_save_session")
        act(f, "Print...", lambda: self._print_figure(), sep=True)   # mrPrint (plot/mrprint.py)
        act(f, "Quit", self._quit, QtGui.QKeySequence.StandardKey.Quit, sep=True,
            role=QtGui.QAction.MenuRole.QuitRole)
        f.aboutToShow.connect(self._update_registered_actions)

        ed = menu(mb, "Edit")
        sact(ed, "Edit mrSession", "Edit mrSession", "_roi_command", lambda v: EO.edit_session(v))
        g = menu(ed, "Group")
        sact(g, "New Group", "New group", "_roi_command", lambda v: EO.new_group(v))
        sact(g, "Delete Group", "Delete group", "_roi_command", lambda v: EO.delete_group(v))
        sact(g, "Edit Group", "Edit group", "_roi_command", lambda v: EO.edit_group(v))
        act(g, "Info", lambda: self._roi_command(INFO.group_info), sep=True)
        self._add_registry_submenu(ed, "Scan", "/Edit/Scan")
        bb = menu(ed, "Base Anatomy")
        act(bb, "Copy Base Anatomy", lambda: self._roi_command(EO.copy_base))
        act(bb, "Paste Base Anatomy", lambda: self._roi_command(EO.paste_base))
        act(bb, "Edit Base Anatomy", lambda: self._roi_command(EO.edit_base))
        bt = menu(bb, "Transforms")
        # GLM_v2Plugin.m:225-226 adds Copy sform and then Paste sform, each at the top of the
        # submenu: Paste sform above Copy sform, above mrLoadRet's sform and base2scan (the
        # editable dialogs of mrLoadRetGUI.m:1634 and :1667: edit/transforms.py). sform and
        # base2scan save mrSession.mat (MATLAB's, though a base lives in the view): in a
        # read-only session they change the base in memory only, as Paste sform does, and say
        # that nothing was saved (edit/transforms.py _finish)
        act(bt, "Paste sform", lambda: self._roi_command(EO.paste_base_sform))
        act(bt, "Copy sform", lambda: self._roi_command(EO.copy_base_sform))
        act(bt, "sform", lambda: self._edit_transform("base sform"))
        act(bt, "base2scan", lambda: self._edit_transform("base2scan"))
        act(bb, "Info", lambda: self._roi_command(INFO.base_info), sep=True)
        aa = menu(ed, "Analysis")
        act(aa, "New Analysis", lambda: self._roi_command(EO.new_analysis))
        act(aa, "Copy Analysis", lambda: self._roi_command(EO.copy_analysis))
        act(aa, "Paste Analysis", lambda: self._roi_command(EO.paste_analysis))
        act(aa, "Edit Analysis", lambda: self._roi_command(EO.edit_analysis))
        act(aa, "Info", lambda: self._roi_command(INFO.analysis_info), sep=True)
        oo = menu(ed, "Overlay")
        act(oo, "Copy overlay(s)...", lambda: self._roi_command(EO.copy_overlays))
        act(oo, "Paste Overlay", lambda: self._roi_command(EO.paste_overlays))
        act(oo, "Edit Overlay", lambda: self._roi_command(EOV.edit_overlay))
        act(oo, "Info", lambda: self._roi_command(INFO.overlay_info), sep=True)
        rr = menu(ed, "ROI")
        act(rr, "Copy selected ROI(s)", lambda: self._roi_command(ROPS.copy_rois))
        act(rr, "Paste ROI(s)", lambda: self._roi_command(ROPS.paste_rois))
        act(rr, "Edit selected ROI(s)", lambda: self._roi_command(
            lambda v: RC.cmd_edit_rois(v, [] if is_empty(view_get(v, "currentROI")) else np.ravel(view_get(v, "currentROI")))))
        act(rr, "Edit Many ROIs", lambda: self._roi_command(
            lambda v: RC.cmd_edit_rois(v, range(1, int(view_get(v, "numROIs") or 0) + 1))))
        act(rr, "Edit All ROIs", lambda: self._roi_command(RC.cmd_edit_all_rois))
        act(rr, "Info", lambda: self._roi_command(INFO.roi_info), sep=True)
        self._add_registry_items(ed, "/Edit")                 # Select Plugins (DefaultPlugin.m:39)
        act(ed, "Preferences", self._edit_prefs, sep=True, role=QtGui.QAction.MenuRole.NoRole)
        ed.aboutToShow.connect(self._update_registered_actions)

        wm = menu(mb, "Window")
        # New Window: newWindowMenuItem_Callback (mrLoadRetGUI.m:1777), mrOpenWindow('',[]);
        # Close Window is the port's own (Cmd-W: notes/06 section 5)
        act(wm, "New Window", self._new_window)
        act(wm, "New Graph Window", self._new_graph_window)
        act(wm, "Close Window", self.close, QtGui.QKeySequence.StandardKey.Close, sep=True)

        an = menu(mb, "Analysis")
        # the analysis registry's Analysis menu (plugins/registry.py; the built-in entries are in
        # plugins/builtin.py): its items, order, separators, submenus and shortcuts; an item with
        # nothing to run is disabled. Each item runs its registry entry (_run_registered).
        self._add_registry_items(an, "/Analysis")
        an.aboutToShow.connect(self._update_registered_actions)
        ov = menu(mb, "Overlays")
        self._add_registry_items(ov, "/Overlays")
        ov.aboutToShow.connect(self._update_registered_actions)

        vw = menu(mb, "View")
        self._arrow_action = act(vw, "Arrow Keys: Left/Right = slice, Up/Down = scan",
                                 lambda on: setattr(self, "_arrow_keys", bool(on)), checkable=True)
        # the port's: the 2-D image zoomed (gui/imageview.py, "zoom and pan"; also the wheel, a
        # pinch, and Space with a drag to move it) -- mrLoadRet's window has no zoom
        zoom_in = act(vw, "Zoom In", lambda: self._zoom_image(ZOOM_STEP), sep=True)
        zoom_in.setShortcuts([QtGui.QKeySequence("Ctrl+="), QtGui.QKeySequence("Ctrl++")])   # (with Shift too)
        act(vw, "Zoom Out", lambda: self._zoom_image(1 / ZOOM_STEP), shortcut="Ctrl+-")
        act(vw, "Zoom to Fit", lambda: self._zoom_image(None), shortcut="Ctrl+0")
        vw.addSeparator()
        act(vw, "Remove Base Anatomy", lambda: self._remove("deleteBase", "curBase"))
        act(vw, "Remove Many Base Anatomies", lambda: self._roi_command(EO.remove_many, "base", "many"))
        act(vw, "Remove All Base Anatomies", lambda: self._roi_command(EO.remove_many, "base", "all"))
        act(vw, "Remove Analysis", lambda: self._remove("deleteAnalysis", "curAnalysis"), sep=True)
        act(vw, "Remove Many Analyses", lambda: self._roi_command(EO.remove_many, "analysis", "many"))
        act(vw, "Remove All Analyses", lambda: self._roi_command(EO.remove_many, "analysis", "all"))
        act(vw, "Remove Overlay", lambda: self._remove("deleteOverlay", "curOverlay"), sep=True)
        act(vw, "Remove Many Overlays", lambda: self._roi_command(EO.remove_many, "overlay", "many"))
        # the plugins' panels get their items after this one (mlrAdjustGUI addPanel: _dock_panel)
        self._panel_menu_anchor = act(vw, "Remove All Overlays",
                                      lambda: self._roi_command(EO.remove_many, "overlay", "all"))
        self._view_menu = vw
        self._panel_separator = QtGui.QAction(self)
        self._panel_separator.setSeparator(True)

        ro = menu(mb, "ROI")
        cr = menu(ro, "Create")
        act(cr, "New ROI (empty)", lambda: self._roi_command(RC.cmd_new_roi))
        for text, d, key in (("Rectangle", "rectangle", "Ctrl+R"), ("Polygon", "polygon", "Ctrl+P"),
                             ("Line", "line", None),
                             # Cmd-Q stays Quit; Cmd-Shift-Q is macOS Log Out, so Cmd-Option-Q (notes/06 section 5)
                             ("Contiguous Voxels", "contiguous", "Ctrl+Alt+Q"),
                             ("Single Voxels", "single voxels", "Ctrl+T")):
            act(cr, text, lambda checked=False, d=d: self._start_tool(d, 1, create=True), shortcut=key)
        ad = menu(ro, "Add")
        for text, d, key in (("Rectangle", "rectangle", "Ctrl+E"), ("Polygon", "polygon", "Ctrl+O"),
                             ("Line", "line", None), ("Contiguous Voxels", "contiguous", "Ctrl+B"),
                             ("Single Voxels", "single voxels", "Ctrl+N")):
            act(ad, text, lambda checked=False, d=d: self._start_tool(d, 1), shortcut=key)
        su = menu(ro, "Subtract")
        for text, d, key in (("Rectangle", "rectangle", "Ctrl+V"), ("Polygon", "polygon", "Ctrl+Shift+W"),
                             ("Line", "line", None), ("Contiguous Voxels", "contiguous", "Ctrl+Y"),
                             ("Single Voxels", "single voxels", "Ctrl+U")):
            act(su, text, lambda checked=False, d=d: self._start_tool(d, 0), shortcut=key)
        # the port's tools, after MATLAB's (drawROI has neither; roi/tools.py "Freehand", "Brush"):
        # a traced outline that becomes a polygon, and painting the voxels -- Subtract's is the eraser
        for sub, sgn, create in ((cr, 1, True), (ad, 1, False), (su, 0, False)):
            sub.addSeparator()
            for text, d, key in (("Freehand", "freehand", None), ("Brush", "brush", None)):
                act(sub, text, lambda checked=False, d=d, sgn=sgn, create=create:
                    self._start_tool(d, sgn, create=create), shortcut=key)
        act(ro, "Combine", lambda: self._roi_command(RC.cmd_combine))
        # the registry's ROI section (plugins/registry.py '/ROI': GLM_v2's Transform, and what
        # plugins add to the ROI menu), between the window's Combine and Restrict
        self._add_registry_items(ro, "/ROI")
        ro.aboutToShow.connect(self._update_registered_actions)
        rs = menu(ro, "Restrict")
        act(rs, "Selected ROI(s)", lambda: self._roi_command(self._restrict, False), shortcut="Ctrl+X")
        act(rs, "All", lambda: self._roi_command(self._restrict, True))
        self._undo_action = act(ro, "Undo", lambda: self._roi_command(ROPS.undo_roi))
        # the port's (drawROI has nothing of the kind): while checked, the drawing tools leave out the
        # voxels the other ROIs shown hold -- neighbouring ROIs share a border and no voxel
        self._keep_out_action = act(ro, "Draw Around Other ROIs", self._set_keep_out, checkable=True)
        ro.addSeparator()                 # GLM_v2Plugin.m:254: deleteRoiMenu separator on
        rm = menu(ro, "Remove")
        act(rm, "Selected ROI(s)", lambda: self._roi_command(RC.cmd_remove_rois, "selected"))
        act(rm, "Many", lambda: self._roi_command(RC.cmd_remove_rois, "many"))
        act(rm, "All", lambda: self._roi_command(RC.cmd_remove_rois, "all"))
        cv = menu(ro, "Convert")
        # convertRoiCoordsMenuItem / convertCorticalDepthRoiMenuItem (roi/convert.py: convertROI,
        # convertROICorticalDepth); Convert cortical depth only on a flat or surface base, as
        # mlrGuiSet 'baseType' enables it (set when the submenu opens)
        from ..roi import convert as RCV
        from ..roi import groups as RGR
        act(cv, "Convert coordinates", lambda: self._roi_command(RCV.convert_roi_command))
        self._convert_depth_action = act(
            cv, "Convert cortical depth",
            lambda: self._roi_command(RCV.convert_roi_cortical_depth_command))
        cv.aboutToShow.connect(lambda: self._convert_depth_action.setEnabled(
            RCV.cortical_depth_enabled(self.v)))
        ro.addSeparator()
        sh = menu(ro, "Show")
        grp = QtGui.QActionGroup(self)
        for text, mode, key in (("All", "all", None), ("All Perimeter", "all perimeter", "Ctrl+A"),
                                ("Selected", "selected", None), ("Selected Perimeter", "selected perimeter", "Ctrl+S"),
                                ("Group", "group", None), ("Group Perimeter", "group perimeter", "Ctrl+G"),
                                ("Hide", "hide", "Ctrl+Z")):
            if mode == "group":
                sh.addSeparator()
                # setROIGroupMenuItem, before Group as in the .fig (roi/groups.py)
                act(sh, "Set Group", lambda: self._roi_command(RGR.set_roi_group_command))
            elif mode == "hide":
                sh.addSeparator()
            a = act(sh, text, lambda checked=False, m=mode: self._do_set("showROIs", m), shortcut=key, checkable=True)
            grp.addAction(a)
            self._roi_show_actions[mode] = a
        self._labels_action = act(sh, "Labels", lambda *_: self._do(L.on_label_rois, self._labels_action.isChecked()),
                                  shortcut="Ctrl+L", checkable=True, sep=True)
        act(sh, "Find Current ROI", lambda: self._roi_command(ROPS.find_roi), sep=True)

        pl = menu(mb, "Plots")
        # Interrogate Overlay is the window's (its check state); the rest of the Plots menu is
        # the registry's: Mean Time Series, Mean Fourier Amp, Motion Correction Matrices, ...
        self._interrogate_action = act(pl, "Interrogate Overlay",
                                       lambda checked=False: self._set_interrogate(checked),
                                       checkable=True)
        self._add_registry_items(pl, "/Plots")
        pl.aboutToShow.connect(self._update_registered_actions)

    def _act(self, m, text, slot=None, shortcut=None, checkable=False, sep=False, role=None):
        """Add a QAction to menu ``m`` (disabled when there is no ``slot``). ``text`` is shown as
        it is: an '&' is escaped ('&&'), as Qt would take it for a mnemonic marker (MATLAB's
        'View/Modify Params & Recompute')."""
        if sep:
            m.addSeparator()
        a = QtGui.QAction(text.replace("&", "&&"), self)
        if shortcut:
            a.setShortcut(QtGui.QKeySequence(shortcut))
        if checkable:
            a.setCheckable(True)
        if role is not None:
            a.setMenuRole(role)
        if slot is None:
            a.setEnabled(False)
        else:
            a.triggered.connect(slot)
        m.addAction(a)
        return a

    def _add_registry_items(self, qmenu, path):
        """Fill ``qmenu`` with the registry's description of the menu ``path``
        (plugins/registry.py menu_description): its items, order, separators, submenus and
        shortcuts; an item with nothing to run is disabled. Each item runs its registry entry
        (_run_registered); its enabling and label rules are applied when the menu opens."""
        from ..plugins.registry import menu_description

        def add(parent, nodes):
            for node in nodes:
                if node.is_menu:
                    if node.separator:
                        parent.addSeparator()
                    sub = parent.addMenu(node.label)
                    self._registry_menus[node.path] = sub
                    add(sub, node.children)
                    sub.menuAction().setEnabled(node.enabled)
                else:
                    slot = ((lambda checked=False, n=node.name: self._run_registered(n))
                            if node.enabled else None)
                    self._registered_actions[node.name] = self._act(
                        parent, node.label, slot, shortcut=node.shortcut, sep=node.separator)
        nodes = menu_description(path)
        add(qmenu, nodes)
        return nodes

    def _add_registry_submenu(self, parent, label, path):
        """A submenu of a window menu that the registry fills entirely (File > Import, File >
        Export, Edit > Scan); disabled when none of its items is enabled, as the registry's own
        submenus."""
        sub = parent.addMenu(label)
        self._registry_menus[path] = sub
        nodes = self._add_registry_items(sub, path)
        sub.menuAction().setEnabled(any(n.enabled for n in nodes))
        return sub

    # ======================================================================================
    # session / view
    # ======================================================================================
    def open_view(self, last_view="mrLastView.mat", ui=None):
        """mrOpenWindow(viewType, mrLastView): join the user interface of the session's windows
        already open -- ``ui`` (Window > New Window passes its window's), else ``mlr.ui`` when it
        is a QtUI with windows; the first window makes one (gui/dialogs.py QtUI) and installs it
        as ``mlr.ui`` --, create the view with this window as its figure and restore
        ``last_view`` (mrLastView.mat; None: Window > New Window's ``mrOpenWindow('',[])`` -- the
        first anatomy, coronal at its middle slice, the last group, no analyses or ROIs:
        core/lastview.py load_first_anatomy). The window follows the panel model from now on
        (_panel_event): the plugins' installs, which mr_open_window runs before the restore, add
        their panels to the view. A window opened read-only makes the session read-only first
        (core/mlr.py ``mlr.read_only``: nothing is written into it from now on, by any window)."""
        from ..core.lastview import mr_open_window
        from ..core.mlr import mlr
        from .dialogs import QtUI
        self._closed = False
        self._closing = False
        if self._read_only and mlr.is_open:
            mlr.read_only = True
        if self._ui is None:
            if ui is None:
                ui = mlr.ui
                if not (isinstance(ui, QtUI) and ui.windows):
                    ui = None
            if ui is not None:                  # the session's windows: share their UI
                ui.add_window(self)
            else:
                ui = QtUI(self)
                ui.previous_ui = mlr.install_ui(ui)
            self._ui = ui
        self._jobs = self._ui.jobs              # (the windows' runner: one analysis at a time)
        CP.add_listener(self._panel_listener)
        with self._acting():
            self.v = mr_open_window(figure=self, last_view=last_view)
        if self.v is None:
            raise RuntimeError("could not open a view (no mrSession.mat?)")
        if self._read_only:                     # (also a session mr_open_window opened itself)
            mlr.read_only = True
        if self.isActiveWindow():               # (activated before it joined: changeEvent)
            self._ui.windows.activated(self)
        self._adopt_panels()
        self.sync()
        self.refresh()
        self._sync_timer.stop()               # the restore already scheduled both
        self._refresh_timer.stop()

    def closeEvent(self, event):  # noqa: N802
        """Closing the window. While other windows are open on the session it goes alone --
        MATLAB's figure DeleteFcn (mrLoadRetGUI.m:173-178: deleteView): an analysis computing for
        its view is cancelled (nothing of it installed; another window's goes on; the
        'cancelled' message goes to the window that goes on), its interrogator ends, the dialogs
        it parents go on with another window, it stops following the panel model, its view is
        deleted (its panels with it: core/view.py delete_view), and nothing is saved
        (mrLastView.mat is the last window's).

        The last window is mrQuit: if a save of mrSession.mat was declined, ask first
        (core/mlr.py confirm_quit: Overwrite / Quit without saving / Cancel -- Cancel keeps the
        window open, untouched; File > Quit with several windows has asked already); then stop an
        analysis computing in the background (nothing of it is installed), close the graph,
        scene and viewer windows, save mrLastView.mat (unless --read-only; core/lastview.py fits
        it to the mrSession.mat on disk), stop following the panel model and drop the panels,
        forget the session, and put back the user interface that was installed before the first
        window opened (e.g. when started from IPython: the no-GUI behaviour).

        Refused -- the event ignored, the status bar says why -- while the window is busy
        (core/windows.py WindowSet.is_busy): a command of it waits half-way in a nested event
        loop (its progress bar, a dialog it floats, the points it picks), which would go on with
        the view deleted, or the session closed, under it. A closed window lets go of its
        drawing (the 3-D scene and image it kept), also when it is not deleted."""
        from ..core.lastview import mr_save_view
        from ..core.mlr import close_session, confirm_quit
        from ..core.view import delete_view
        if self._closed:                        # (closed already: Qt may ask again; nothing to do)
            event.accept()
            return
        ui = self._ui
        if ui is not None and ui.windows.is_busy(self):
            self.show_message("Close stopped: this window is in the middle of a command (a "
                              "dialog waiting for its answer, points to pick, a progress bar) "
                              "-- finish or cancel it first")
            event.ignore()
            return
        heir = (ui.windows.heir(self, ui._active_window()) if ui is not None
                else self._session_window())
        last = heir is None
        if last and not self._quit_confirmed:
            with self._acting():
                try:
                    go_on = confirm_quit()
                except Exception as e:  # noqa: BLE001  (never leave the window half closed)
                    report_error(e, "Could not check for unsaved changes:", title="mrQuit")
                    go_on = True
            if not go_on:
                event.ignore()
                return
        self._closing = True
        self._sync_timer.stop()
        self._refresh_timer.stop()
        self._stop_jobs(everything=last)
        self._cancel_tool()
        QtWidgets.QApplication.instance().removeEventFilter(self)
        self._end_interrogator()
        if last:
            if ui is not None:
                ui.close_figures()
            if self.v is not None and not self.read_only:
                with self._acting():
                    try:
                        mr_save_view(self.v)
                    except Exception as e:  # noqa: BLE001
                        report_error(e, "Could not save mrLastView.mat:", title="mrQuit")
        else:
            self._hand_over_dialogs(heir)
        self.v = None
        self._drop_panels()
        if last:
            close_session()
        else:
            for view in self._window_views():
                try:
                    delete_view(view)
                except Exception as e:  # noqa: BLE001  (the window closes anyway)
                    report_error(e, "(deleteView)", quiet=True)
        self._leave_ui()
        self._closed = True
        self._closing = False
        # what it drew -- the display's output (3-D scene, its arrays) and the interrogator's
        # marks -- goes now: a window that is only hidden (no WA_DeleteOnClose) keeps nothing
        self._scene_out = None
        self._surface_marks = ()
        self._surface_preview = ()
        self._state = {}
        event.accept()

    def _session_window(self):
        """Another window open on the session, for a window that never joined its user interface
        (closed before open_view ran, or after it failed): its closing must not end the session.
        None when no window is open."""
        from ..core.mlr import mlr
        from .dialogs import QtUI
        ui = mlr.ui
        if isinstance(ui, QtUI):
            return next((w for w in ui.windows if w is not self), None)
        return None

    def _quit(self) -> bool:
        """File > Quit (quitMenuItem_Callback, mrLoadRetGUI.m:1012-1017: ``mrQuit(1,v)`` with this
        window's view). The only window: the same as closing it (closeEvent). With others open:
        the question about unsaved changes once (core/mlr.py confirm_quit; Cancel quits nothing),
        then the other windows close -- their views deleted, nothing saved -- and this one last:
        mrLastView.mat is this window's view (unless --read-only, as MATLAB's mrQuit saves the
        view it is given), and the session closes. A window that refuses to close stops the quit
        there. The application's Quit (the Dock's, logging out, a graph or scene window's File >
        Quit) is this from the asking window (_application_quit).

        Refused -- the status bar says why, nothing closes -- while a window is busy
        (core/windows.py WindowSet.busy_window): its command waits half-way in a nested event
        loop (a progress bar, a dialog it floats, the points it picks), and closing the windows
        and the session under it would leave it working on a deleted view and a closed session.
        Returns True when every window closed (the session too), False otherwise."""
        from ..core.mlr import confirm_quit
        ui = self._ui
        if ui is None:                          # (closed already, or never opened a view)
            if not self._closed:
                self.close()
            return self._closed
        if ui.busy_window() is not None:
            self.show_message("Quit stopped: a window is in the middle of a command (a dialog "
                              "waiting for its answer, points to pick, a progress bar) -- finish "
                              "or cancel it first")
            return False
        others = ui.windows.others(self)
        if others:
            with self._acting():
                try:
                    go_on = confirm_quit()
                except Exception as e:  # noqa: BLE001
                    report_error(e, "Could not check for unsaved changes:", title="mrQuit")
                    go_on = True
            if not go_on:
                return False
            for w in others:
                w.close()
            if any(w in ui.windows for w in others):
                self.show_message("Quit stopped: another window is waiting for the answer to a "
                                  "dialog")
                return False
            self._quit_confirmed = True
        try:
            self.close()
        finally:
            self._quit_confirmed = False
        return self._closed

    def _application_quit(self, event) -> bool:
        """The application's Quit event (QEvent::Quit; eventFilter) -- the Dock's Quit, logging
        out, Cmd-Q while a window without a Quit item of its own is in front, a graph or scene
        window's File > Quit (gui/dialogs.py request_quit). Qt would answer it by closing every
        top-level window in no particular order (QApplication::event: closeAllWindows), each main
        window but the last as one of several and the last asking about unsaved changes --
        Cancel then leaving one window open and mrLastView.mat that of whichever closed last.
        Instead it is File > Quit of the asking window (core/windows.py WindowSet.current: the
        active main window, else the one activated last), once: accepted when every window
        closed -- the application then quits as after its last window -- and ignored (the
        application stays, logging out is cancelled) when the quit was cancelled or refused.
        Returns whether the event was taken (False: not a session window's -- Qt's own)."""
        ui = self._ui
        if ui is None or self._closed or not ui.windows:
            return False
        window = ui.window if ui.window is not None else self
        if window._quit():
            event.accept()
        else:
            event.ignore()
        return True

    def _new_window(self):
        """Window > New Window (newWindowMenuItem_Callback, mrLoadRetGUI.m:1777:
        ``mrOpenWindow('',[])``): another mrLoadRet window on the session with a view of its own
        (newView: the next view number), opened without mrLastView.mat -- the first anatomy
        (Anatomy/*.img), coronal at its middle slice, the last group, no analyses or ROIs; the
        plugins' panels for it; Interrogate Overlay off. It joins this window's user interface
        (core/windows.py) -- whatever ``mlr.ui`` is meanwhile --, graph windows and job runner,
        and takes its --read-only. It opens with this window's size, a little right of and below
        it (MATLAB opens every mrLoadRet window where the last one's position was saved: on top
        of this one). Not while another window is busy (_wait_for_others). Returns the new
        window, or None if it could not open (the error dialog, in this window, says why; the
        half-made window and its view go)."""
        if self.v is None or self._ui is None:
            return None
        if self._wait_for_others():
            return None
        self._cancel_tool()
        w = type(self)(read_only=self.read_only)
        w.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, True)
        w.resize(self.size())
        w.move(self.pos() + QtCore.QPoint(NEW_WINDOW_OFFSET, NEW_WINDOW_OFFSET))
        w.show()
        try:
            w.open_view(last_view=None, ui=self._ui)
        except Exception as e:  # noqa: BLE001  (mrErrorDlg)
            with self._acting():
                report_error(e, "Could not open a new window:", title="New Window")
            w.close()
            return None
        return w

    def _wait_for_others(self) -> bool:
        """True -- the command does not run, the status bar says why -- while another window is
        busy (core/windows.py WindowSet.busy_window): its command waits half-way in a nested
        event loop (a dialog it floats, the points it picks, its progress bar), under which this
        command would run and change the session that one works on (one thing at a time, as in
        MATLAB). For the commands that change the session or open windows: the registry's items
        that are not ``concurrent``, the Edit and ROI menus' commands, the Transforms dialogs,
        Save mrSession, Preferences, New Window."""
        ui = self._ui
        if ui is None or ui.busy_window(exclude=self) is None:
            return False
        self.show_message("Another window is in the middle of a command (a dialog waiting for "
                          "its answer, points to pick, a progress bar): finish or cancel it first")
        return True

    def in_command(self) -> bool:
        """A command of this window is half-way (core/windows.py WindowSet.is_busy): one counted
        in ``_commands_running`` (the registry's commands, a dialog floating beside the window:
        gui/dialogs.py _exec_floating) or getpts' point picking (pick_points)."""
        return bool(self._commands_running) or self._picking is not None

    def _suspended(self):
        """``with self._suspended():`` around a nested event loop of this window's code
        (core/windows.py WindowSet.suspended)."""
        ui = self._ui
        return ui.windows.suspended() if ui is not None else contextlib.nullcontext()

    def _acting(self):
        """``with self._acting():`` -- dialogs, warnings and errors of the block belong to this
        window (core/windows.py WindowSet.acting); before open_view, nothing to say."""
        ui = self._ui
        return ui.windows.acting(self) if ui is not None else contextlib.nullcontext()

    def changeEvent(self, event):  # noqa: N802
        """The window became the active one: it is the window that asks when no command says
        which (core/windows.py WindowSet.current)."""
        super().changeEvent(event)
        if event.type() == QtCore.QEvent.Type.ActivationChange and not self.isActiveWindow():
            image = getattr(self, "imageView", None)
            if image is not None and image.pan_key:      # (Space's release goes to another window)
                image.set_pan_key(False)
        if (event.type() == QtCore.QEvent.Type.ActivationChange and self._ui is not None
                and self.isActiveWindow()):
            self._ui.windows.activated(self)

    def _others_follow(self):
        """After a menu command: the session's other windows resync and redraw -- a command may
        change what they show (a group added, renamed or deleted, scans added or deleted, their
        analyses reconciled with them), where MATLAB redraws only the window whose command ran."""
        ui = self._ui
        if ui is None:
            return
        for w in ui.windows.others(self):
            w.schedule_sync()
            w.schedule_refresh()

    def _window_views(self) -> list:
        """The live views whose figure this window is: its own -- and one mr_open_window made
        before it failed."""
        from ..core.mlr import mlr
        return [v for v in mlr.live_views() if v.s.get("figure") is self]

    def _end_interrogator(self):
        """The window closes: mouse functions an interrogator installed for its view end
        (searchForVoxel's continuous mode closes its window: plot/mainimage.py
        end_mouse_functions) and the view's MLR.interrogator entry goes."""
        from ..core.mlr import mlr
        from ..plot.mainimage import end_mouse_functions
        if self.v is None:
            return
        try:
            end_mouse_functions(self.v)
        except Exception as e:  # noqa: BLE001  (the window closes anyway)
            report_error(e, "(mrInterrogator)", quiet=True)
        if isinstance(mlr.interrogator, dict):
            mlr.interrogator.pop(self.v.view_num, None)

    def _hand_over_dialogs(self, heir):
        """The dialogs this window parents that are still open -- modeless parameter dialogs (a
        viewer's, glmPlot's controls), text windows -- go on with ``heir`` as their parent, where
        they are: MATLAB's dialogs belong to no figure, and Qt would close them with this one."""
        for child in self.children():
            if not (isinstance(child, QtWidgets.QWidget) and child.isWindow()
                    and child.isVisible()):
                continue
            try:
                pos = child.pos()
                child.setParent(heir, child.windowFlags())
                child.move(pos)
                child.show()
            except Exception as e:  # noqa: BLE001  (the window closes anyway)
                report_error(e, "(handing a dialog to another window)", quiet=True)

    def _leave_ui(self):
        """The window leaves the session's user interface: calls for its view reach nothing any
        more. The last window to leave puts back the interface the first one replaced as
        ``mlr.ui`` (unless something installed another one since)."""
        from ..core.mlr import mlr
        ui, self._ui = self._ui, None
        if ui is None:
            return
        ui.remove_window(self)
        if not ui.windows:
            previous, ui.previous_ui = ui.previous_ui, None
            if mlr.ui is ui and previous is not None:
                mlr.install_ui(previous)

    def eventFilter(self, obj, event):  # noqa: N802
        """The window's application-wide event filter: the application's Quit event
        (_application_quit), Space held over the 2-D image (a drag then moves the zoomed image:
        _pan_key_event), and arrow-key navigation (when enabled): left/right slice, up/down
        scan -- not while a text field, list, popup or slider has the keyboard focus."""
        if event.type() == QtCore.QEvent.Type.Quit and isinstance(obj, QtCore.QCoreApplication):
            return self._application_quit(event)
        if event.type() in (QtCore.QEvent.Type.KeyPress, QtCore.QEvent.Type.KeyRelease) \
                and event.key() == QtCore.Qt.Key.Key_Space and self._pan_key_event(event):
            return True
        if self._arrow_keys and event.type() == QtCore.QEvent.Type.KeyPress and self.isActiveWindow() \
                and self.v is not None and not (event.modifiers() & ~QtCore.Qt.KeyboardModifier.KeypadModifier):
            key = {QtCore.Qt.Key.Key_Left: "left", QtCore.Qt.Key.Key_Right: "right", QtCore.Qt.Key.Key_Up: "up",
                   QtCore.Qt.Key.Key_Down: "down"}.get(event.key())
            fw = QtWidgets.QApplication.focusWidget()
            typing = isinstance(fw, (QtWidgets.QLineEdit, QtWidgets.QAbstractItemView, QtWidgets.QComboBox,
                                     QtWidgets.QAbstractSlider, QtWidgets.QAbstractSpinBox))
            if key and not typing:
                self._do(L.on_arrow_key, key)
                return True
        return super().eventFilter(obj, event)

    def _pan_key_event(self, event) -> bool:
        """Space pressed or released (the application's key filter). Held while the pointer is
        over this window's 2-D image, it makes a drag with the left button move the zoomed image
        (gui/imageview.py ``set_pan_key``): the key is used up (True) -- not while a text is
        typed, a dialog or a popup is up, another window is the active one or nothing can be
        zoomed, where Space stays what it is; nor a key that was pressed elsewhere and is still
        held when the pointer comes over the image (its repeats: whoever got the press gets
        them). The state waits for the key's release, seen here whatever has the keyboard; a
        release that never arrives (a menu's own loop took it) leaves the hand over the image
        until Space is tapped once -- that press counts as held, its release ends it -- or the
        window is left (changeEvent)."""
        image = self.imageView
        if event.type() == QtCore.QEvent.Type.KeyRelease:
            if not image.pan_key or event.isAutoRepeat():
                return image.pan_key
            image.set_pan_key(False)
            return True
        if image.pan_key:                         # (held: its repeats)
            return True
        if event.isAutoRepeat():
            return False
        fw = QtWidgets.QApplication.focusWidget()
        typing = isinstance(fw, (QtWidgets.QLineEdit, QtWidgets.QTextEdit, QtWidgets.QPlainTextEdit,
                                 QtWidgets.QAbstractSpinBox))
        if (typing or event.modifiers() or not self.isActiveWindow()
                or QtWidgets.QApplication.activeModalWidget() is not None
                or QtWidgets.QApplication.activePopupWidget() is not None
                or not image.can_zoom() or not image.pointer_inside()):
            return False
        image.set_pan_key(True)
        return True

    def _zoom_image(self, factor):
        """View > Zoom In / Zoom Out (``factor``) / Zoom to Fit (None): the 2-D image, about the
        middle of the view."""
        image = self.imageView
        if not image.can_zoom():
            self.show_message("Zoom: of a single 2-D image (a surface turns and zooms with the mouse)")
        elif factor is None:
            image.zoom_fit()
        elif not image.zoom_at(factor):
            self.show_message("Zoom: the whole image is shown" if factor < 1 else
                              "Zoom: no closer (%.3g times the fitted image)" % image.zoom)

    def _view_changed(self, zoom):
        """The 2-D image was zoomed or moved (gui/imageview.py ``view_changed``): an ROI tool's
        distances are measured on the screen and its feedback is drawn for the screen's pixels,
        so both follow; without a tool the status bar says a new zoom."""
        if self._tool is not None:
            self._tool_scale()
            self._tool_update()
        elif zoom != self._zoom_said:
            self.show_message("Zoom: the whole image" if zoom == 1 else
                              "Zoom %.3g (View > Zoom to Fit: the whole image; Space and a drag, or a "
                              "trackpad's scroll, move it)" % zoom, 4000)
        self._zoom_said = zoom

    def show_message(self, msg, ms=8000):
        self.statusBar().showMessage(str(msg), ms)

    def schedule_sync(self):
        self._sync_timer.start()

    def schedule_refresh(self):
        self._refresh_timer.start()

    # -- the plugins' panels (core/panels.py, drawn by gui/paneldock.py) -------------------------
    def resizeEvent(self, event):  # noqa: N802
        """The panels' column would keep 0.25 of the window's width (MATLAB's normalized panels):
        its preferred width follows the window's (gui/paneldock.py PanelColumn.fit_width)."""
        super().resizeEvent(event)
        column = getattr(self, "panelColumn", None)
        if column is not None:
            column.fit_width(self.width())

    def panel_frame(self, name):
        """The frame that shows the view's panel called ``name`` (gui/paneldock.py PanelFrame:
        ``widget(tag)`` gives a control's Qt widget), or None."""
        return next((self.panelColumn.frame(p) for p in self.panelColumn.panels()
                     if p.name == name), None)

    def _owns_panel(self, panel) -> bool:
        """A panel of this window's view: the view whose figure this window is (``self.v`` is not
        set yet while mr_open_window runs the plugins' installs)."""
        view = panel.view
        return view is not None and (view is self.v or view.s.get("figure") is self)

    def _panel_event(self, event):
        """core/panels.py's listener (add_listener: every view's events reach every listener).
        A panel of this window's view: added -> its frame and View menu item (with the controls
        it has); a control added or changed -> its widget; shown or hidden -> the frame, the
        column and the item's check; 'removed' (its view deleted, the session closed) -> both
        dropped. Other views' panels are ignored. An error is reported, never raised into the
        model (a plugin's install or callback is running)."""
        try:
            panel, kind = event.panel, event.kind
            if kind == "removed":
                self._undock_panel(panel)
                return
            frame = self.panelColumn.frame(panel)
            if frame is None:
                if self._owns_panel(panel):
                    self._dock_panel(panel)     # (as the panel is now: its controls, visibility)
                return
            if kind == "control":
                frame.add_control(event.control)
            elif kind == "property":
                frame.control_changed(event.control, event.prop)
            elif kind == "visible":
                self.panelColumn.panel_visibility(panel)
                self._show_panel_check(panel)
        except Exception as e:  # noqa: BLE001
            report_error(e, "(mlrAdjustGUI) Could not show a change of a panel:")

    def _adopt_panels(self):
        """After mr_open_window: dock the view's panels not docked yet (one added before the
        window listened; the installs mr_open_window runs reach _panel_event)."""
        for panel in CP.view_panels(self.v):
            if self.panelColumn.frame(panel) is None:
                self._dock_panel(panel)

    def _dock_panel(self, panel):
        """mlrAdjustGUI's addPanel in the window: the panel's frame in the column and its
        checkable item in the View menu."""
        self.panelColumn.add_panel(panel)
        a = QtGui.QAction(panel.name.replace("&", "&&"), self)
        a.setCheckable(True)
        a.triggered.connect(lambda checked=False, p=panel: self._toggle_panel(p))
        self._panel_actions[panel] = a
        self._place_panel_actions()
        self._show_panel_check(panel)

    def _undock_panel(self, panel):
        """The panel is gone: its frame and its View menu item go."""
        self.panelColumn.remove_panel(panel)
        a = self._panel_actions.pop(panel, None)
        if a is not None:
            self._view_menu.removeAction(a)
            a.deleteLater()
            self._place_panel_actions()

    def _drop_panels(self):
        """The window closes: it stops following the panel model -- the listener list is global
        and outlives the window (a closed window must get no events of a later session's
        panels) -- and its panels go."""
        CP.remove_listener(self._panel_listener)
        try:
            for panel in list(self._panel_actions):
                self._undock_panel(panel)
            self.panelColumn.clear()
        except Exception as e:  # noqa: BLE001  (never leave the window half closed)
            report_error(e, "(closing the panels)", quiet=True)

    def _place_panel_actions(self):
        """The panels' View menu items after Remove All Overlays, where MATLAB's mlrAdjustGUI
        puts them: each panel's item directly below Remove All Overlays when the panel is added
        (the newest first), a separator above the first panel's item."""
        vw, anchor = self._view_menu, self._panel_menu_anchor
        actions = list(self._panel_actions.values())     # (in the order the panels were added)
        for a in actions + [self._panel_separator]:
            vw.removeAction(a)
        if not actions:
            return
        current = vw.actions()
        i = next(k for k, a in enumerate(current) if a is anchor)
        before = current[i + 1] if i + 1 < len(current) else None
        for a in actions[:0:-1] + [self._panel_separator, actions[0]]:
            if before is None:
                vw.addAction(a)
            else:
                vw.insertAction(before, a)

    def _show_panel_check(self, panel):
        """The panel's View menu item is checked while the panel is visible."""
        a = self._panel_actions.get(panel)
        if a is not None and a.isChecked() != bool(panel.visible):
            a.setChecked(bool(panel.visible))

    @_in_window
    def _toggle_panel(self, panel):
        """View > <panel name> (mlrAdjustGUIPanel): hide the panel if it shows, else show it
        (mlrGuiSet 'hidePanel' / 'dispPanel'). The check follows the panel's visibility, also
        when there is no room to show it (MATLAB checks the item anyway)."""
        if self.v is not None:
            try:
                (CP.hide_panel if panel.visible else CP.disp_panel)(self.v, panel.name)
            except Exception as e:  # noqa: BLE001
                report_error(e, title=panel.name)
        self._show_panel_check(panel)

    # -- analyses in the background (core/jobs.py, gui/jobs.py) --------------------------------
    def _job_state(self, task, state, message, own=True):
        """The job runner's news, in the GUI thread (QtUI._job_state tells every window): a job
        'started' (the Analysis menu's items are disabled until it ends: one analysis at a time,
        in every window), is 'cancelling', or ended -- 'finished' (installed), 'failed' (the
        error dialog is up) or 'cancelled' (nothing installed) -- after which the window
        resyncs; the window of the job's view (``own``, which gets the status-bar ``message``)
        also redraws, as after any menu command."""
        self._update_registered_actions()
        if message:
            self.show_message(message)
        if state in ("finished", "failed", "cancelled"):
            self.schedule_sync()
            if own:
                self.schedule_refresh()

    def _job_can_end(self) -> bool:
        """Whether a job's end may be handled now as far as this window goes: no command half-way
        (its progress bar or drawnow processes events), no getpts in its local event loop."""
        return self._picking is None and not self._commands_running

    def _stop_jobs(self, everything=True):
        """An analysis computing in the background is cancelled and its worker thread waited for
        -- it stops before its next slice block (a few seconds at most for the 7T data); nothing
        is installed. ``everything`` (the last window closes, or the application quits): any
        job, and the runner is shut down; otherwise (one of several windows closes) only a job
        computing for this window's view -- another window's goes on. A worker still running
        after JOB_SHUTDOWN_SECONDS is left to finish on its own and its result is discarded."""
        jobs = self._jobs
        if jobs is None:
            return
        if not everything:
            job = jobs.job
            if job is None or self.v is None or job.task.view is not self.v:
                return
        elif not jobs.busy:
            jobs.shutdown(0)
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            if everything:
                jobs.shutdown(JOB_SHUTDOWN_SECONDS)
            else:
                jobs.stop(JOB_SHUTDOWN_SECONDS)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    @_in_window
    def _do(self, fn, *args):
        """Run a logic callback on the view, then resync the controls and redraw."""
        if self.v is None:
            return
        self._cancel_tool()
        try:
            redraw = fn(self.v, *args)
        except Exception as e:  # noqa: BLE001
            report_error(e)
            redraw = True
        self.schedule_sync()
        if redraw:
            self.schedule_refresh()

    def _surface_camera(self, rotate=None, tilt=None):
        """Turn the surface display's camera instead of redrawing: to the view's Rotate and Tilt,
        or -- while a slider's thumb is dragged -- to the value under it (``rotate`` / ``tilt``,
        the other angle the view's).

        Rotate and tilt change no colour of a surface (``disp_base`` forces ``rotate = 0`` for
        surfaces; MATLAB's slider callbacks call only setMLRViewAngle for baseType 2), so a full
        ``refreshMLRDisplay`` would recompute the whole display to produce what is already on
        screen: the scene shown is seen from the new camera instead (gui/mainscene.py
        scene_with_view / scene_with_camera: the same items, a translucent surface's faces
        re-ordered for the view), and the renderer uploads nothing else. Returns False when the
        display is not a surface on screen, so the caller falls back to a normal redraw -- and
        when seeing it from the new camera failed (reported), so that the redraw shows the new
        angle all the same.
        """
        from ..core.view import view_get
        from . import mainscene as MS
        if self.v is None or int(view_get(self.v, "baseType") or 0) != 2 or L.multi_axis_mode(self.v):
            return False
        scene = self.imageView.surface_scene()
        if scene is None or self._scene_out is None or self._scene_out[0] != "surface":
            return False
        try:
            if rotate is None and tilt is None:
                new = MS.scene_with_view(self.v, scene)
            else:
                new = MS.scene_with_camera(scene, self._view_camera(rotate, tilt, scene.camera.interactive))
            self.imageView.show_surface_scene(new)
        except Exception as e:  # noqa: BLE001
            report_error(e, "(setMLRViewAngle)")
            return False
        return True

    def _view_camera(self, rotate=None, tilt=None, interactive=True):
        """setMLRViewAngle's camera with ``rotate`` / ``tilt`` in place of the view's
        rotateSurface / baseTilt (None: the view's): gui/mainscene.py view_camera."""
        from . import mainscene as MS
        return MS.view_camera(self.v, interactive, rotate=rotate, tilt=tilt)

    @_in_window
    def _set_angle(self, which, value):
        """Rotate/Tilt slider released or typed: store the angle, then move the camera (surfaces)
        or redraw (flats and volumes, where rotate really does change the image; the multi-axis
        display's 3-D panel, as MATLAB redraws it)."""
        if self.v is None:
            return
        self._cancel_tool()
        try:
            (L.on_rotate if which == "rotate" else L.on_tilt)(self.v, value)
        except Exception as e:  # noqa: BLE001
            report_error(e)
            return
        self.schedule_sync()
        if not self._surface_camera():
            self.schedule_refresh()

    def _live_angle(self, which, value):
        """While the Rotate/Tilt thumb is dragged: surfaces follow the cursor (the camera alone
        is free to move); other base types wait for the release, as in MATLAB."""
        self._surface_camera(**{which: value})

    def _scene_turned(self, rotate, tilt):
        """The user turned a 3-D view with the mouse (the scene's on_camera, mlrSetRotate3d's
        ActionPostCallback, has set the view's rotate and tilt): the Rotate and Tilt sliders
        follow, without a redraw (their signals blocked)."""
        self.rotateSE.set_value(rotate)
        self.tiltSE.set_value(tilt)

    def _do_set(self, param, value):
        from ..core.view import view_set
        self._do(lambda v: (view_set(v, param, value), True)[1])

    def _depth(self, which, val):
        lo, hi = self._state.get("depth", (0.5, 0.5))
        ok = self._do(L.on_depth, which, val, self.linkDepth.isChecked(), lo, hi)
        return ok

    def _clipping_selected(self, sel):
        self._clip_sel = sel[0]
        self.schedule_sync()

    # ======================================================================================
    # model -> widgets (mlrGuiSet)
    # ======================================================================================
    @_in_window
    def sync(self):
        if self.v is None:
            return
        if self._commands_running:      # an Analysis-menu command is half-way (its progress bar
            return                      # processes events): _run_registered resyncs after it
        try:
            self._sync()
        except Exception as e:  # noqa: BLE001
            report_error(e, "(mlrGuiSet)")

    def _sync(self):
        from ..core.view import view_get
        s = L.widget_state(self.v)
        self._state = s
        self.setWindowTitle(s["title"])
        with blocked(self.groupPopup, self.basePopup, self.analysisPopup, self.displayMode,
                     self.labelsCheck, self.clipAcross, self.linkDepth, self.gyrusCheck):
            self.groupPopup.clear()
            self.groupPopup.addItems(s["groups"])
            self.groupPopup.setCurrentIndex(s["group"] - 1)
            self.basePopup.clear()
            self.basePopup.addItems(s["bases"])
            if s["base"]:
                self.basePopup.setCurrentIndex(s["base"] - 1)
            self.analysisPopup.clear()
            self.analysisPopup.addItems(s["analyses"])
            if s["analysis"]:
                self.analysisPopup.setCurrentIndex(s["analysis"] - 1)
            self.displayMode.setCurrentIndex(s["displayMode"])
            self.labelsCheck.setChecked(s["labelROIs"])
            self.clipAcross.setChecked(s["clipAcross"])
            self.gyrusCheck.setChecked(s["gyrus"])
        # scan / slice / base rows
        self.scanSE.set_range(1, max(1, s["nScans"]))
        self.scanSE.slider.setVisible(s["nScans"] > 1)
        self.scanSE.set_value(s["scan"])
        page = 0 if s["showSlice"] else 1
        for st in (self.stackA, self.stackB, self.stackC):
            st.setCurrentIndex(page)
        self.stackD.setCurrentIndex(1 if s["showTilt"] else (2 if s["showGyrus"] else 0))
        self.sliceSE.set_range(1, max(1, s["nSlices"]))
        self.sliceSE.set_value(s["slice"])
        with blocked(*self.orientGroup.buttons(), *self.axisGroup.buttons()):
            {1: self.radio_sag, 2: self.radio_cor, 3: self.radio_ax}.get(s["sliceOrientation"], self.radio_sag).setChecked(True)
            self.axisGroup.button(min(2, max(0, s["multiAxis"]))).setChecked(True)
        step = 1 / max(1, s["depthBins"] - 1)
        for se, val in ((self.minDepthSE, s["depth"][0]), (self.maxDepthSE, s["depth"][1])):
            se.set_range(0, 1, step, min(1, 3 * step))
            se.set_value(val)
        self.gammaSE.set_value(s["gamma"])
        self.rotateSE.set_range(0, 360, (15 if s["baseType"] == 2 else 1) / 360, 45 / 360)
        self.rotateSE.set_value(s["rotate"])
        self.tiltSE.set_value(s["tilt"])
        # ROIs
        self.roiList.set_items(s["rois"], s["curROI"])
        for mode, a in self._roi_show_actions.items():
            a.setChecked(mode == s["showROIs"])
        self._labels_action.setChecked(s["labelROIs"])
        # overlays + clipping list + min/max (GLM_v2)
        self.overlayList.set_items(s["overlays"], s["curOverlay"])
        gs = L.update_gui_state(self.v, s["clipAcross"], self._clip_sel)
        self._clip_sel = gs["clippingOverlaysValue"]
        self.clipList.set_items(gs["clippingOverlaysListbox"], [self._clip_sel])
        en = s["overlayControlsEnabled"]
        self.clipList.setEnabled(en)
        mm = L.overlay_minmax_state(self.v, view_get(self.v, "curClippingOverlay")) if s["overlays"] else None
        for se, k in ((self.minSE, 1), (self.maxSE, 2)):
            if mm is None:
                se.setEnabled(False)
                se.set_value(0, "")
                continue
            se.set_range(mm[0][0], mm[0][1])
            se.set_value(mm[k], mm[k + 2])
            se.setEnabled(en)
        self.alphaSE.set_value(s["alpha"])
        self.alphaSE.setEnabled(bool(s["overlays"]))

    # ======================================================================================
    # drawing (refreshMLRDisplay)
    # ======================================================================================
    @_in_window
    def refresh(self):
        if self.v is None:
            return
        if self._commands_running:      # a command is half-way: the view may be too (see sync)
            return
        from ..core.view import view_get
        from ..render.display import refresh_display
        base_num = view_get(self.v, "currentBase")
        # viewGet's GUI branches (clippingOverlayList...) must see the current checkbox state
        L.update_gui_state(self.v, bool(self.clipAcross.isChecked()), self._clip_sel)
        if is_empty(base_num):
            self._scene_out = None
            self.imageView.show_image(np.zeros((2, 2, 3)))
            L.image_marks(self.v)                 # (an interrogator's marks: nothing to draw on)
            self.imageView.set_marks(None)
            self.colorbar.set_colorbar(None, None)
            return
        try:
            out = refresh_display(self.v)             # multi-axis volumes: out.parts = 3 slice orientations
        except Exception as e:  # noqa: BLE001
            report_error(e, "(refreshMLRDisplay)")
            return
        try:
            self._draw(out, base_num)
        except Exception as e:  # noqa: BLE001
            report_error(e, "(refreshMLRDisplay)")

    def _draw_multi(self, out, base_num, mode):
        """baseMultiAxis 1: coronal / sagittal / axial panels + 3-D; 2: the 3-D panel only (a
        gui/mainscene.py scene: the slice planes, their ROI lines, the surfaces drawn with
        them)."""
        from ..core.prefs import get_pref
        from ..core.view import view_get
        from . import multiaxis as M
        parts = out.parts
        vox = np.ravel(view_get(self.v, "baseVoxelSize", base_num)).astype(float)
        panels = {k: M.panel_2d(parts[k - 1], k, vox) for k in (1, 2, 3)} if mode == 1 else {}
        self._multi_shapes = {k: tuple(np.asarray(parts[k - 1].img).shape[:2]) for k in (1, 2, 3)}
        self._scene_out = ("multi", base_num, out)
        self.imageView.show_multi(mode, panels, self._build_scene(),
                                  line_width=float(get_pref("roiContourWidth") or 1))

    def _draw(self, out, base_num):
        from ..core.view import view_get
        self._others_mask = None            # (another slice, an ROI changed: the pixels other ROIs show)
        if self._tool is None:              # (Calculate Distance's line stays until the redraw)
            self.imageView.set_preview([])
        # an interrogator's marks (searchForVoxel): drawn by this redraw over the new image, gone
        # at the next one (plot/mainimage.py); none in the multi-axis display
        marks = L.image_marks(self.v)
        self.imageView.set_marks(None)
        self._scene_out = None
        self._surface_marks = ()
        mode = L.multi_axis_mode(self.v)
        if mode:
            self._draw_multi(out, base_num, mode)
        elif int(view_get(self.v, "baseType") or 0) >= 2:
            # the surface display: a gui/mainscene.py scene -- the surface, the bases drawn with
            # it, its ROIs -- with this redraw's marks and the surface ROI tool's feedback
            self._scene_out = ("surface", base_num, out)
            self._surface_marks = self._surface_mark_items(marks)
            self.imageView.show_surface_scene(self._build_scene())
        else:
            aspect = image_aspect(self.v, base_num, out.sliceIndex, out.rotate)
            from ..core.prefs import get_pref
            # (the zoom stays while the same base is shown in the same orientation: its number and
            #  its name -- a base removed gives its number to the next)
            self.imageView.show_image(out.img, out.roi, aspect, labels=bool(view_get(self.v, "labelROIs")),
                                      roi_names=view_get(self.v, "roiNames"),
                                      line_width=float(get_pref("roiContourWidth") or 1),
                                      contours=out.get("surfaceContours"),
                                      view_key=(_first(base_num, -1), str(view_get(self.v, "baseName", base_num)),
                                                int(out.sliceIndex)))
            self._zoom_said = self.imageView.zoom       # (another image is shown fitted, without a word)
            if self._tool is not None:                  # (a tool at work: its tint, for this image)
                self._tool_fill()
            if marks is not None:
                self.imageView.set_marks(marks)
        # the colour bar MATLAB's figure ends up showing (render/display.py)
        self.colorbar.set_colorbar(out.get("colorbarCmap"), out.get("colorbarRange"))

    # -- the 3-D views (gui/mainscene.py scenes, drawn by gui/sceneview.py) ----------------------
    def _build_scene(self):
        """The 3-D scene of the last redraw -- the surface display, or the multi-axis display's
        3-D panel (gui/mainscene.py) -- from its refresh_display output, with this redraw's marks,
        the surface ROI tool's feedback, and rotate3d off while Interrogate Overlay is on
        (mrInterrogator turns it off when it starts and on when it ends). Built again without
        computing the display: the items that did not change are the very objects, which the
        renderer keeps."""
        from ..core.prefs import get_pref
        from . import mainscene as MS
        kind, _, out = self._scene_out
        interactive = False if self._interrogate else None      # None: MATLAB's rule
        if kind == "surface":
            on_click, on_move = self.imageView.surface_handlers()
            return MS.surface_scene(self.v, out, list(self._surface_marks) + list(self._surface_preview),
                                    bgcolor=self.imageView.bgcolor, on_click=on_click,
                                    on_move=on_move, on_turn=self._scene_turned,
                                    interactive=interactive)
        return MS.multi_axis_scene(self.v, out, bgcolor=self.imageView.bgcolor,
                                   line_width=float(get_pref("roiContourWidth") or 1),
                                   on_turn=self._scene_turned, interactive=interactive)

    def _redraw_scene(self):
        """Show the 3-D view again with its current extra items and interaction (_build_scene):
        the surface ROI tool's feedback changed, or Interrogate Overlay was switched. Nothing when
        no 3-D view is on screen or the current base is no longer the one drawn (a redraw is
        due)."""
        from ..core.view import view_get
        drawn = self._scene_out
        if self.v is None or drawn is None:
            return
        try:
            if _first(view_get(self.v, "currentBase"), -1) != _first(drawn[1], -2):
                return
            scene = self._build_scene()
            if drawn[0] == "surface":
                self.imageView.show_surface_scene(scene)
            else:
                self.imageView.show_multi_scene(scene)
        except Exception as e:  # noqa: BLE001
            report_error(e, "(refreshMLRDisplay)")

    def _surface_mark_items(self, marks):
        """An interrogator's marks on the surface display, as scene items (gui/surfpick.py:
        depth-tested dots at the vertices, half their size toward the viewer)."""
        from ..core.view import view_get
        from .surfpick import surface_mark_items
        if marks is None or not len(marks.vertices):
            return ()
        surf = view_get(self.v, "baseSurface")
        if surf is None or is_empty(surf.get("vtcs")):
            return ()
        return tuple(surface_mark_items(surf.vtcs, marks))

    def _set_surface_preview(self, paths=(), vertices=()):
        """The surface ROI tool's feedback (gui/surfpick.py surface_preview_items: its paths
        between the clicked vertices and the vertices, white, on top) drawn over the surface
        display; none when called without paths and vertices."""
        from ..core.view import view_get
        from .surfpick import surface_preview_items
        items = ()
        if self.v is not None and (len(paths) or len(vertices)):
            surf = view_get(self.v, "baseSurface")
            if surf is not None and not is_empty(surf.get("vtcs")):
                items = tuple(surface_preview_items(surf.vtcs, paths, vertices))
        if not items and not self._surface_preview:
            return
        self._surface_preview = items
        self._redraw_scene()

    # ======================================================================================
    # mouse / interrogator
    # ======================================================================================
    def _mouse_moved(self, row, col):
        try:
            c = L.mouse_coords(self.v, row, col) if (self.v is not None and row) else None
        except Exception as e:  # noqa: BLE001   (every mouse move: logged once, no dialog)
            report_error(e, "(mouse coordinates)", quiet=True)
            c = None
        self._pointer_moved(c)

    def _pointer_moved(self, c):
        """The pointer moved over the main image to coordinates ``c`` (None: off it): the
        coordinate readout, then the mouse-move function an interrogator may have installed
        (searchForVoxel's continuous mode; gui/logic.py mouse_moved)."""
        self._show_coords(c)
        if self.v is not None:
            L.mouse_moved(self.v, c)

    def _show_coords(self, c):
        f = L.format_coords(c)
        self._readouts["scan"][1].setText(f["scan"])
        self._readouts["base"][1].setText(f["base"])
        self._readouts["third"][0].setText(f["thirdLabel"])
        self._readouts["third"][1].setText(f["third"])
        self._readouts["overlay"][0].setText(f["overlayLabel"])
        self._readouts["overlay"][1].setText(f["overlay"])
        if self._tool is None:                    # (an ROI tool shows its own: _tool_cursor)
            self.imageView.setCursor(QtCore.Qt.CursorShape.CrossCursor if (c and c["scan"] is not None)
                                     else QtCore.Qt.CursorShape.ArrowCursor)

    def _surface_pointer(self, kind, vertex, button):
        """Pointer over a displayed surface: readout, interrogator click or the surface-polygon ROI tool."""
        if self.v is None:
            return
        t = self._tool
        if t is not None and t.descriptor == "surface polygon":
            if kind == "press" and vertex >= 0:
                alt, shift = self._tool_modifiers()
                t.press_vertex(vertex, button, alt, shift)
                self._tool_update()
            elif kind == "move" and t.hover_vertex(vertex):     # (a point picked up goes with the pointer)
                self._tool_update()
            return
        try:
            c = L.surface_mouse_coords(self.v, vertex) if vertex >= 0 else None
        except Exception as e:  # noqa: BLE001   (every mouse move: logged once, no dialog)
            report_error(e, "(surface coordinates)", quiet=True)
            c = None
        if kind == "move":
            self._pointer_moved(c)
        elif kind == "press":
            if L.mouse_pressed(self.v, c):        # an interrogator's mouse-down function took it
                return
            if self._interrogate and c is not None:
                self._interrogate_coords(c)

    def _multi_coords(self, axis, row, col):
        try:
            if self.v is None or not axis:
                return None
            return L.multi_mouse_coords(self.v, axis, self._multi_shapes[axis], row, col)
        except Exception as e:  # noqa: BLE001   (every mouse move: logged once, no dialog)
            report_error(e, "(multi-axis coordinates)", quiet=True)
            return None

    def _multi_moved(self, axis, row, col):
        self._pointer_moved(self._multi_coords(axis, row, col))

    def _multi_clicked(self, axis, row, col):
        """mrLoadRetGUI WindowButtonDown (multi-axis 1 only: move curCoords to the clicked voxel),
        then the interrogator as in mrInterrogator's mouse-down handler -- unless an interrogator's
        mouse-down function takes the click (searchForVoxel's continuous mode)."""
        if self.v is None:
            return
        c = self._multi_coords(axis, row, col)
        if L.mouse_pressed(self.v, c):
            return
        if c is None:
            return
        if self._interrogate:
            self._interrogate_coords(c)
        if L.multi_axis_mode(self.v) == 1:
            self._do(L.on_multi_click, axis, self._multi_shapes[axis], row, col)

    def _mouse_clicked(self, row, col):
        """mrInterrogator mouseDownHandler: with Interrogate Overlay on, call the interrogator;
        shift-click ignores ROIs (SelectionType 'extend'). A mouse-down function an interrogator
        installed (searchForVoxel's continuous mode: the click ends it) takes the click first."""
        if self.v is None:
            return
        try:
            c = L.mouse_coords(self.v, row, col)
        except Exception as e:  # noqa: BLE001   (the hover readout's computation: logged once)
            report_error(e, "(mouse coordinates)", quiet=True)
            c = None
        if L.mouse_pressed(self.v, c) or not self._interrogate:
            return
        self._interrogate_coords(c)

    @_in_window
    def _interrogate_coords(self, c):
        """Call the interrogator for the clicked coordinates. One that plots gets its figure
        shown in a graph window (mlr.ui.show_figure: selectGraphWin). One that acts (makeFlat,
        registered with ``background=True``) gets the window's job runner -- refused while
        another job runs, as Analysis-menu items are -- and no graph window; if it changed the
        view without a job (synchronously) the window resyncs and redraws, otherwise the job
        runner does when the job ends (_job_state). One that writes (makeFlat: registered with
        ``writes_session``) is refused in a session open read-only -- nothing runs, the status
        bar says why (plugins/registry.py interrogator_read_only_refusal)."""
        from ..core.jobs import is_background_job
        from ..plot.figure import FigureSpec
        from ..plugins.registry import interrogator_read_only_refusal
        shift = bool(QtWidgets.QApplication.keyboardModifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier)
        acts = L.interrogator_acts(self._interrogator)
        jobs = self._jobs
        if self.v is None or jobs is None:
            return
        refusal = interrogator_read_only_refusal(self._interrogator)
        if refusal is not None:
            self.show_message(refusal)
            return
        if acts and jobs.busy:
            self.show_message(f"{jobs.job.task.title} is still running: wait for it to "
                              "finish, or cancel it, before starting another")
            return
        try:
            spec = L.interrogate_coords(self.v, c, self._interrogator, shift,
                                        runner=jobs if acts else None)
            if isinstance(spec, FigureSpec):
                self._ui.show_figure(spec)
        except Exception as e:  # noqa: BLE001   (mrErrorDlg)
            report_error(e, title=self._interrogator)
            return
        if spec is not None and not isinstance(spec, FigureSpec) and not is_background_job(spec):
            self.schedule_sync()
            self.schedule_refresh()

    @_in_window
    def _interrogator_chosen(self, index):
        """defaultInterrogatorsHandler: picking an entry sets the function field; the popup goes
        back to its title. (This window's code, _in_window: a message on the way is its own.)"""
        if index > 0:
            self._set_interrogator_name(self.interrogatorPopup.itemText(index), store=True)
        self.interrogatorPopup.setCurrentIndex(0)

    @_in_window
    def _interrogator_edited(self):
        """interrogatorHandler: unknown names revert; valid ones become the overlay's interrogator."""
        self._set_interrogator_name(self.interrogatorEdit.text(), store=True)

    def _set_interrogator_name(self, name, store=False):
        from ..core.view import view_set
        new = L.check_interrogator(name, self._interrogator)
        self._interrogator = new
        self.interrogatorEdit.setText(new)
        if store and self.v is not None and new == name.strip():
            try:
                view_set(self.v, "interrogator", new)
            except Exception as e:  # noqa: BLE001
                report_error(e)

    def _update_interrogator(self, view_num, name):
        """mrInterrogator('updateInterrogator'): the overlay/analysis changed; follow its
        interrogator when it is one we can run. (Called through mlr.ui.update_interrogator,
        which core/viewset_analysis.py calls only while Interrogate Overlay is on.)"""
        if self._interrogate and L.check_interrogator(name or "", "") != "":
            self._set_interrogator_name(name)

    @_in_window
    def _set_interrogate(self, on):
        """Plots > Interrogate Overlay (mrInterrogator 'init' / 'end'). The view's interrogator
        state is reset either way, so mouse functions an interrogator installed are ended first
        (searchForVoxel's continuous mode: its window closes; plot/mainimage.py
        end_mouse_functions). (This window's code, _in_window; the item's ``triggered(bool)``
        gives ``on``.)"""
        from ..core.mlr import mlr
        from ..core.view import view_get
        from ..plot.mainimage import end_mouse_functions
        self._interrogate = bool(on)
        act = getattr(self, "_interrogate_action", None)      # not built yet during __init__
        if act is not None and act.isChecked() != self._interrogate:
            act.setChecked(self._interrogate)
        self.interrogatorPopup.setVisible(self._interrogate)
        self.interrogatorEdit.setVisible(self._interrogate)
        if self.v is None:
            return
        try:
            end_mouse_functions(self.v)
        except Exception as e:  # noqa: BLE001
            report_error(e, "(mrInterrogator)")
        vn = view_get(self.v, "viewNum")
        if self._interrogate:
            mlr.interrogator[vn] = {"interrogator": self._interrogator}
            name = view_get(self.v, "interrogator")        # the current overlay's interrogator
            if not is_empty(name):
                self._set_interrogator_name(str(name))
        else:
            mlr.interrogator.pop(vn, None)
        # rotate3d is off while the interrogator is on (mrInterrogator.m:337, :313-315): the 3-D
        # view on screen gets its camera again (gui/mainscene.py interactive)
        self._redraw_scene()

    # -- graph windows (selectGraphWin / newGraphWin): kept by the window's QtUI -------------
    @property
    def _graph_win(self):
        """The current graph window (MLR.graphFigure's first): the one a figure shown with
        'Replace' goes into; None when there is none."""
        h = self._ui.current_figure() if self._ui is not None else None
        return getattr(h, "window", None) if h is not None else None

    @property
    def _graph_windows(self) -> list:
        """The open figure windows (graph windows, then named ones)."""
        return self._ui.figure_windows() if self._ui is not None else []

    def _new_graph_window(self):
        """Window > New Graph Window (newGraphWin): an empty graph window, which becomes the
        current one."""
        from ..plot.figure import FigureSpec
        if self._ui is None:
            return
        try:
            self._ui.show_figure(FigureSpec("Graph", 1, 1), new=True)
        except Exception as e:  # noqa: BLE001   (pyqtgraph missing)
            report_error(e, title="New Graph Window")

    # ======================================================================================
    # menu actions
    # ======================================================================================
    def _load_anat(self, volume_dir=False):
        from ..core.prefs import get_pref
        from ..core.view import view_get
        from ..io.anat import load_anat
        start = os.path.expanduser(str((get_pref("volumeDirectory") if volume_dir else None) or view_get(self.v, "anatomyDir")))
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Choose anatomy file", str(start),
                                                        "Nifti/Analyze files (*.img *.nii *.nii.gz *.hdr)")
        if path:
            self._do(lambda v: (load_anat(v, os.path.basename(path), os.path.dirname(path)), True)[1])

    def _load_analysis(self):
        """File > Analysis > Load (mrLoadRetGUI.m:799 loadAnalysisMenuItem_Callback:
        ``loadAnalysis(view)``, then refreshMLRDisplay): edit/filesave.py load_analysis --
        mlr.ui's file dialog 'Choose one or more analyses' (several files at once) in the
        current group's folder; each file's first variable installed with viewSet newAnalysis
        under its name, the last one current; a file not found, or holding no analysis, is a
        warning in the status bar and the next one loads -- run as the window's commands run
        (_do: the dialog belongs to this window, an error opens the error dialog, then the
        controls resync and the display redraws). It writes nothing, so a window opened
        read-only loads analyses too. Not while another window is half-way through a command
        (_wait_for_others): newAnalysis reconciles with the session that command may be
        changing."""
        if self.v is None or self._wait_for_others():
            return
        self._do(lambda v: (FS.load_analysis(v), True)[1])

    # ======================================================================================
    # ROI commands and drawing tools (Phase 4; roi/commands.py, roi/tools.py)
    # ======================================================================================
    @_in_window
    def _roi_command(self, fn, *args):
        """Run a Qt-free ROI command on the view, then resync the controls and redraw. (The
        Edit menu's commands -- groups, the session, bases, analyses, overlays -- run here too:
        not while another window is busy, _wait_for_others.)"""
        if self.v is None or self._wait_for_others():
            return
        self._cancel_tool()
        try:
            fn(self.v, *args)
        except Exception as e:  # noqa: BLE001   (mrErrorDlg)
            report_error(e, title="ROI")
        self.schedule_sync()
        self.schedule_refresh()
        self._others_follow()

    def _restrict(self, v, all_rois):
        from ..core.view import view_get
        scan = view_get(v, "curScan")
        if all_rois:
            nums = range(1, int(view_get(v, "numberofROIs") or 0) + 1)
        else:
            cur = view_get(v, "currentROI")
            nums = [] if is_empty(cur) else [int(x) for x in np.ravel(cur)]
        for r in nums:
            ROPS.restrict_roi(v, r, scan)

    @_in_window
    def _save_rois(self, which):
        if self.v is None:
            return
        try:
            files = RC.cmd_save_rois(self.v, which)
        except Exception as e:  # noqa: BLE001
            report_error(e, title="Save ROI")
            return
        if files:
            self.show_message("Saved " + ", ".join(os.path.basename(f) for f in files))

    @_in_window
    def _run_registered(self, name):
        """A registry menu item (plugins/registry.py; the Analysis, Plots and Overlays menus,
        File > Import / Export, the sections of File > Base anatomy and File > ROI, Edit > Scan,
        Select Plugins): run the registry's entry ``name`` on the view -- the command asks with
        its own dialogs -- then resync the controls and redraw. The status bar says '<title>
        done' unless it was cancelled (or the entry's ``done`` says otherwise); an exception
        opens the error dialog titled with the entry's title (mrErrorDlg). Entries marked
        ``wait_cursor`` show the wait cursor while they run. An item whose ``enable_if`` rule
        fails for the view (reached by its shortcut) does not run.

        Entries marked ``background`` (the analyses, and Recompute) get the job runner the
        session's windows share: after their dialog the computation runs in a worker thread and
        this returns at once; the runner reports the end (gui/jobs.py, _job_state). One analysis
        at a time, in every window: while a job runs the menus' items are disabled -- except
        those marked ``concurrent`` (the plots) -- and this refuses with a status-bar message;
        so it does for an item that is not ``concurrent`` while another window is busy (its
        command half-way in a nested event loop: _wait_for_others).
        While an entry runs here the window does not resync or redraw -- a synchronous command's
        progress bar processes events, and the zero-delay timers would read a half-updated view.
        Afterwards the session's other windows resync and redraw too (_others_follow).

        A session open read-only (``--read-only``: core/mlr.py ``mlr.read_only``) refuses an
        entry that writes into it (``writes_session``: plugins/registry.py read_only_refusal)
        first of all -- nothing runs, no dialog opens, the status bar says why."""
        from ..plugins.registry import entry_enabled, entry_label, menu_entry, read_only_refusal
        entry = menu_entry(name)
        if self.v is None or entry is None or entry.run is None:
            return
        refusal = read_only_refusal(entry, self.v)
        if refusal is not None:
            self.show_message(refusal)
            return
        jobs = self._jobs
        if jobs.busy and not entry.concurrent:
            self.show_message(f"{jobs.job.task.title} is still running: wait for it to "
                              f"finish, or cancel it, before starting {entry_label(entry, self.v)}")
            return
        if not entry.concurrent and self._wait_for_others():
            return
        if entry.enable_if is not None and not entry_enabled(entry, self.v):
            self.show_message(f"{entry_label(entry, self.v)} is not available here")
            return
        self._cancel_tool()
        if entry.wait_cursor:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        out = error = None
        self._commands_running += 1
        try:
            out = entry.call(self.v, runner=jobs) if entry.background else entry.call(self.v)
        except Exception as e:  # noqa: BLE001   (mrErrorDlg)
            error = e
        finally:
            self._commands_running -= 1
            if entry.wait_cursor:
                QtWidgets.QApplication.restoreOverrideCursor()
        if error is not None:
            report_error(error, title=entry.title)
        else:
            message = entry.done_text(out)        # None while a job computes in the background
            if message:
                self.show_message(message)
        self.schedule_sync()
        self.schedule_refresh()
        self._others_follow()

    def _update_registered_actions(self):
        """A menu with registry items is about to open, or a background job started or ended:
        apply the registry's rules to its items -- ``enable_if`` (enabling) and ``label_for``
        (the text, e.g. Flat Viewer / Surface Viewer) -- disable all but the ``concurrent`` ones
        while a job runs (one analysis at a time), and disable a registry submenu none of whose
        items is enabled (MATLAB disables Calculate Distance for a volume or surface base).
        Placeholders stay disabled. (The rules: gui/logic.py registry_actions_state.)"""
        state = L.registry_actions_state(self.v, list(self._registered_actions),
                                         self._jobs is not None and self._jobs.busy)
        for name, (enabled, text) in state.items():
            action = self._registered_actions[name]
            action.setEnabled(enabled)
            text = text.replace("&", "&&")        # (not a mnemonic: shown as it is, as _act)
            if action.text() != text:
                action.setText(text)
        for path, sub in sorted(self._registry_menus.items(), key=lambda kv: -len(kv[0])):
            sub.menuAction().setEnabled(any(a.isEnabled() for a in sub.actions()
                                            if not a.isSeparator()))

    @_in_window
    def _file_command(self, fn, done_message=None):
        """File-menu save commands: run, report the written file(s) in the status bar."""
        if self.v is None:
            return
        try:
            out = fn(self.v)
        except Exception as e:  # noqa: BLE001
            report_error(e, title="File")
            return
        files = [out] if isinstance(out, str) else list(out or [])
        if files:
            self.show_message((done_message or "Saved") + ": " + ", ".join(os.path.basename(f) for f in files))

    def _read_only_refuses(self, title, what=None) -> bool:
        """True -- the command does not run, the status bar says why (core/mlr.py
        read_only_message) -- when the session is open read-only (``mlr.read_only``: --read-only)
        and the command ``title`` would write into it."""
        from ..core.mlr import mlr, read_only_message
        if not mlr.read_only:
            return False
        self.show_message(read_only_message(title, what))
        return True

    def _session_command(self, title, slot, *args):
        """One of the window's own menu items that write into the session -- File > Base
        anatomy / Analysis / Overlay / ROI > Save items, Write Readme.txt, Save mrSession, Edit >
        Edit mrSession, Edit > Group > New / Delete / Edit Group (_session_act): ``slot(*args)``,
        unless the session is open read-only: then nothing runs, no dialog opens, and the status
        bar says why (_read_only_refuses; the registry's items: _run_registered). (Edit > Base
        Anatomy > Transforms > sform / base2scan run there: they change the base in memory and
        skip their save of mrSession.mat, edit/transforms.py.)"""
        if self._read_only_refuses(title):
            return None
        return slot(*args)

    def _session_act(self, menu, text, title, slot, *args, **kw):
        """Add one of the window's own items that write into the session to ``menu``: its
        action runs ``_session_command(title, <the window's method named slot>, *args)`` -- the
        method looked up when it is chosen, as the other items' lambdas do -- and is recorded in
        ``_session_actions`` with ``title``, its name in the read-only refusal. ``kw``: _act's
        (sep, shortcut). Returns the action."""
        action = self._act(menu, text,
                           lambda: self._session_command(title, getattr(self, slot), *args), **kw)
        self._session_actions[action] = title
        return action

    def _save_base_as(self):
        from ..core.prefs import get_pref
        if self.v is None:
            return
        start = os.path.join(get_pref("volumeDirectory") or "", (view_get(self.v, "baseName") or "base") +
                             (get_pref("niftiFileExtension") or ".img"))
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save base anatomy as...", start, "Nifti files (*.img *.nii)")
        if path:
            self._file_command(lambda v: FS.save_base(v, confirm=False, save_as=path), "Saved base anatomy")

    def _load_overlay(self):
        if self.v is None:
            return
        start = view_get(self.v, "overlaydir")
        if is_empty(start):
            QtWidgets.QMessageBox.warning(self, "Load overlay", "Cannot load an overlay without an analysis")
            return
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Choose one or more overlays", str(start), "MAT files (*.mat)")
        if paths:
            self._roi_command(lambda v: FS.load_overlays(v, paths))

    def _write_readme(self, v):
        from ..core.mlr import mlr
        from ..core.mrinit import mr_readme
        return mr_readme(mlr.session, mlr.groups, mlr.home_dir)

    def _edit_prefs(self):
        if self._wait_for_others():
            return
        with self._acting():
            try:
                changed = EPREFS.edit_prefs()
            except Exception as e:  # noqa: BLE001
                report_error(e, title="Preferences")
                return
        if changed:
            self.show_message("Saved preferences: " + ", ".join(changed))
            self.schedule_refresh()
            self._others_follow()              # (every window draws with the preferences)

    def _build_tool_shortcuts(self):
        """Keys the tools use (Enter finishes, Esc cancels, Backspace removes a point: the one
        under the pointer, else the last); only enabled while a tool is active so they don't
        steal keys from the text fields; [ and ] change the brush's size, F hides and shows the
        tint of the pixels a tool would take. And the arrow keys, with Shift for ten pixels, which
        move a polygon's or line's corner or all of it (roi/tools.py ``RoiTool.nudge``): enabled
        only while such an outline has a corner (_tool_update) -- until then, and with the other
        tools, the arrow keys are View > Arrow Keys' (the slice and the scan)."""
        self._tool_shortcuts, self._nudge_shortcuts = [], []
        for seq, name in (("Return", "enter"), ("Enter", "enter"), ("Escape", "escape"),
                          ("Backspace", "backspace"), ("Delete", "delete"),
                          ("[", "["), ("]", "]"),             # (the brush's size)
                          ("M", "m")):                        # (the surface polygon: a point picked up)
            sc = QtGui.QShortcut(QtGui.QKeySequence(seq), self)
            sc.setEnabled(False)
            sc.activated.connect(lambda n=name: self._tool_key(n))
            self._tool_shortcuts.append(sc)
        self._tool_shortcuts[-1].setAutoRepeat(False)             # (M held: picked up once, not up and down)
        sc = QtGui.QShortcut(QtGui.QKeySequence("F"), self)       # the tint of the pixels inside: _toggle_fill
        sc.setEnabled(False)
        sc.setAutoRepeat(False)
        sc.activated.connect(self._toggle_fill)
        self._tool_shortcuts.append(sc)
        for key in ("Left", "Right", "Up", "Down"):
            for seq, name in ((key, key.lower()), ("Shift+" + key, "shift+" + key.lower())):
                sc = QtGui.QShortcut(QtGui.QKeySequence(seq), self)
                sc.setEnabled(False)
                sc.activated.connect(lambda n=name: self._tool_key(n))
                self._nudge_shortcuts.append(sc)

    def _enable_nudge_keys(self, *_):
        """The arrow keys are the active tool's while it is a polygon or line with a corner that
        can be moved (_build_tool_shortcuts) -- and no text is being typed: a text field gets
        plain Left and Right whatever the shortcuts, but on the Mac not Shift+Left / Right (its
        arrow keys carry the keypad's modifier, which Qt's line edit does not claim with Shift).
        Also called when the keyboard's focus changes."""
        t = self._tool
        typing = isinstance(QtWidgets.QApplication.focusWidget(), (QtWidgets.QLineEdit, QtWidgets.QAbstractSpinBox))
        on = (t is not None and not t.finished and t.outline is not None and t.editable and bool(t.points)
              and not typing)
        for sc in self._nudge_shortcuts:
            if sc.isEnabled() != on:
                sc.setEnabled(on)

    @_in_window
    def _start_tool(self, descriptor, sgn, create=False):
        """ROI > Create/Add/Subtract > <tool>: (create: new ROI first), then wait for the mouse.
        A polygon is taken as the roiPolygonMethod preference says (drawROI.m:268; roi/tools.py,
        "Editing": what ends it -- its corners can be moved until then with every method)."""
        from ..core.prefs import get_pref
        from ..core.view import view_get
        if self.v is None:
            return
        self._cancel_tool()
        if is_empty(view_get(self.v, "curBase")):
            QtWidgets.QMessageBox.warning(self, "ROI", "Load base anatomy before drawing an ROI")
            return
        if L.multi_axis_mode(self.v):
            self.show_message("Draw ROIs in single-axis display (base row: Single)")
            return
        on_surface = int(view_get(self.v, "baseType")) == 2
        if on_surface and descriptor != "polygon":
            self.show_message("On surfaces ROIs can only be drawn with the Polygon tool")
            return
        if create:
            try:
                if RC.cmd_new_roi(self.v) is None:
                    return
            except Exception as e:  # noqa: BLE001
                report_error(e, title="ROI")
                return
            self.sync()
        else:
            cur = view_get(self.v, "currentROI")
            if is_empty(cur):
                QtWidgets.QMessageBox.warning(self, "ROI", "(drawROI) No ROI currently selected.")
                return
            if len(np.ravel(cur)) > 1:
                QtWidgets.QMessageBox.warning(self, "ROI",
                                              "(drawROI) This function cannot be used when several ROIs are selected")
                return
        method = (str(get_pref("roiPolygonMethod") or "getpts") if descriptor in ("polygon", "freehand")
                  else "getpts")
        self._others_mask = None                  # (the other ROIs' pixels are found for this tool's ROI)
        self._tool = RoiTool("surface polygon" if on_surface else descriptor, sgn, method=method)
        if descriptor == "brush" and self._brush_radius:
            self._tool.radius = self._brush_radius
        if on_surface:
            from ..roi.surface import MeshGraph
            surf = view_get(self.v, "baseSurface")
            self._surf_graph = MeshGraph(surf.vtcs, np.asarray(surf.tris, np.int64) - 1)
            self._surf_paths = {}
        self._tool_scale()
        self.imageView.set_tool_active(True)
        for sc in self._tool_shortcuts:
            sc.setEnabled(True)
        self.imageView.setCursor(QtCore.Qt.CursorShape.CrossCursor)
        self._tool_prefix = "New ROI: " if create else ("Add: " if sgn else "Subtract: ")
        self._tool_hint = None
        self._show_tool_hint()
        self._tool_fill()

    def _status_changed(self, text):
        """The status bar's message changed: when a timed one ended while an ROI tool is at work,
        the tool's hint is shown again."""
        if not text and self._tool is not None:
            self._tool_hint = None
            self._show_tool_hint()

    def _show_tool_hint(self):
        """The status bar says the ROI tool's clicks and keys -- again when they change (a
        polygon's outline closed: roi/tools.py ``RoiTool.hint``). Point picking shows its own
        prompt (pick_points)."""
        t = self._tool
        if t is None or (self._picking is not None and t is self._picking["tool"]):
            return
        text = self._tool_prefix + t.hint
        if text != self._tool_hint:
            self._tool_hint = text
            self.statusBar().showMessage(text)
            self.statusBar().setToolTip(text)     # (the bar shows the hint's beginning: all of it by pointing at it)

    def _tool_scale(self):
        """The corners of a polygon or line on the 2-D image can be taken hold of: the tool
        measures its distances to them on the screen (roi/tools.py ``RoiTool.scale``), at the
        image's size now (the window may have been resized since the last event), and keeps a
        dragged corner on the image (``RoiTool.bounds``: the extent of its pixels in axes units,
        0.5 to just under the last pixel's far edge -- a point at that edge itself would round to
        the pixel beyond the image: roi/draw.py line_coords, plot/calcdist.py). A freehand trace
        takes its points by the screen and keeps to the same bounds, as the brush's pixels do."""
        t = self._tool
        if t is not None and t.descriptor != "surface polygon":
            t.scale = self.imageView.pixels_per_unit()
            rows, cols = self.imageView._shape
            t.bounds = ((0.5, 0.5, float(np.nextafter(cols + 0.5, 0)), float(np.nextafter(rows + 0.5, 0)))
                        if rows and cols else None)

    def _tool_modifiers(self):
        m = QtWidgets.QApplication.keyboardModifiers()
        mod = QtCore.Qt.KeyboardModifier
        return bool(m & (mod.AltModifier | mod.ControlModifier)), bool(m & mod.ShiftModifier)   # Alt / Command

    def _tool_pointer(self, kind, x, y, button):
        """The pointer on the 2-D image while a tool is active (gui/imageview.py ``pointer``):
        'press', 'release', 'double' (a double click's second press), 'move' (no button held),
        'drag' (a move with the left button held: the corner of a polygon or line that a press
        took hold of follows it) and 'leave' (the pointer left the image)."""
        t = self._tool
        if t is None:
            return
        alt, shift = self._tool_modifiers()
        self._tool_scale()
        if kind == "press":
            t.press(x, y, button, alt, shift)
        elif kind == "move":
            t.move(x, y, down=False)
        elif kind == "drag":
            t.move(x, y, down=True)
        elif kind == "release":
            t.release(x, y)
        elif kind == "double":                    # (the right button's second press is a right press)
            t.double_click(x, y, alt, shift) if button == 1 else t.press(x, y, button, alt, shift)
        elif kind == "leave":
            t.leave()
        self._tool_update()

    def _tool_key(self, name):
        t = self._tool
        if t is None:
            return
        if name == "m":                           # the surface polygon's: pick a point up, put it down
            if t.descriptor != "surface polygon":
                return
            self._surface_pick_up()
        else:
            t.key(name)
        if t.descriptor == "brush":
            self._brush_radius = t.radius
        self._tool_update()

    def _surface_pick_up(self):
        """M with the polygon tool on a surface: the boundary point nearest the pointer -- by the
        straight distance between the surface's vertices -- is picked up and goes with the pointer
        until a click puts it down (roi/tools.py ``pick_up``); with a point carried, M puts it
        down where the pointer is. A drag still turns the surface, also with a point carried."""
        from ..core.view import view_get
        t = self._tool
        if t.held_vertex is not None:
            if t.hover is not None:
                t.press_vertex(t.hover)
            else:
                self.show_message("The point is put down on the surface: move the pointer onto it", 5000)
            return
        v = t.vertices
        if not v or t.hover is None:
            self.show_message("M picks up a boundary point: put the pointer on the surface near one", 5000)
            return
        vt = np.asarray(view_get(self.v, "baseSurface").vtcs, dtype=float)
        t.pick_up(int(np.argmin(np.linalg.norm(vt[np.asarray(v, dtype=np.int64)] - vt[int(t.hover)], axis=1))))

    def _surface_paths(self, v, held=None):
        """The shortest paths between the surface polygon's successive vertices ``v`` -- kept
        from one event to the next: a point carried by the pointer (number ``held``) changes two
        of them at every move, and those two are looked for no further than SURFACE_HOVER_LIMIT
        vertices (none is shown beyond: the point's place still is; put down, its paths are
        found whatever their length)."""
        from ..roi.surface import shortest_path
        if self._surf_paths is None or len(self._surf_paths) > 4000:
            self._surf_paths = {}
        paths = []
        for k, (a, b) in enumerate(zip(v[:-1], v[1:])):
            p = self._surf_paths.get((a, b))
            if p is None:
                carried = held is not None and held in (k, k + 1)
                p = shortest_path(self._surf_graph, a, b, limit=SURFACE_HOVER_LIMIT if carried else None)
                if p or not carried:              # (a search cut short is not kept)
                    self._surf_paths[(a, b)] = p
            paths.append(p)
        return paths

    def _set_keep_out(self, on=False):
        """ROI > Draw Around Other ROIs (checkable; off when the window opens): while it is on,
        adding to an ROI with a drawing tool leaves out the voxels that another ROI shown holds
        (roi/draw.py draw_roi ``keep_out``), and the tint of the pixels a tool would take leaves
        them out too."""
        self._keep_out = bool(on)
        self._others_mask = self._fill_key = None
        self.show_message("Draw Around Other ROIs: drawing leaves out the voxels of the other ROIs shown"
                          if self._keep_out else "Draw Around Other ROIs: off", 5000)
        if self._tool is not None:
            self._tool_fill()

    def _others_now(self):
        """The pixels of the 2-D image that show a voxel of another ROI shown (roi/draw.py
        other_rois_mask), found once a redraw (_draw forgets them)."""
        if self._others_mask is None:
            from ..roi.draw import other_rois_mask
            mask = None
            try:
                mask = other_rois_mask(self.v)
            except Exception:  # noqa: BLE001   (a picture of what would happen: draw_roi itself reports)
                pass
            shape = tuple(self.imageView._shape)
            self._others_mask = mask if mask is not None and mask.shape == shape else np.zeros(shape, dtype=bool)
        return self._others_mask

    def _tool_fill(self):
        """The pixels the active ROI tool would take if it ended now -- a rectangle to the pointer,
        the inside of a polygon's corners, a line's pixels, the voxels toggled -- are tinted in
        the ROI's colour on the 2-D image, and the status bar's right end says how many they are
        (roi/tools.py ``pending``, roi/draw.py ``pixel_mask``: the geometry draw_roi applies; on
        a base shown turned by an angle that is no multiple of 90 degrees several pixels show one
        voxel). F hides and shows the tint; the number stays."""
        t = self._tool
        iv = self.imageView
        picking = self._picking is not None and t is self._picking["tool"]
        counts = (t is not None and not picking and t.descriptor not in ("surface polygon", "contiguous")
                  and iv.can_zoom())              # (a 2-D image is on screen)
        pending = t.pending() if counts else None
        around = counts and self._keep_out and bool(t.sgn)       # (taking voxels out is not held back)
        key = (counts, None if t is None else t.descriptor,
               None if pending is None else tuple((k, tuple(map(tuple, val))) for k, val in pending.items()),
               tuple(iv._shape), self._fill_on, around, id(self._others_mask) if around else None)
        if key == self._fill_key:
            return
        self._fill_key = key
        left_out = 0
        if pending is None:
            iv.set_fill(None)
            self._fill_count = 0 if counts else None
        else:
            mask = pixel_mask(iv._shape, t.draw_descriptor, **pending)
            if around:
                others = self._others_now()
                self._fill_key = key[:-1] + (id(others),)
                left_out = int((mask & others).sum())
                mask = mask & ~others
            self._fill_count = int(mask.sum())
            iv.set_fill(mask if self._fill_on else None, self._fill_color())
        label = self._count_label
        if label is not None:
            n = self._fill_count
            if n is None:
                label.hide()
            else:
                label.setText("%d pixel%s inside%s (F %s the tint)" % (
                    n, "" if n == 1 else "s", ", %d of other ROIs left out" % left_out if left_out else "",
                    "hides" if self._fill_on else "shows"))
                label.show()

    def _fill_color(self):
        """The colour the current ROI is drawn in (render/rois.py roi_display): the
        selectedROIColor preference -- yellow unless it is set otherwise (mrGetPref's default:
        the first of color2RGB's names) --, or the ROI's own colour when that preference is
        'none'. (A new ROI's own colour is black: a tint that only darkens does not show on a
        dark image.)"""
        from ..core.mlrutil import color2rgb
        from ..core.prefs import get_pref
        from ..core.view import view_get
        try:
            color = get_pref("selectedROIColor")
            if isinstance(color, str) and color == "none":
                color = view_get(self.v, "roiColorRGB")
            elif is_empty(color):
                color = [1.0, 1.0, 1.0]
            rgb = np.asarray(color2rgb(color), dtype=float).ravel()[:3]
            if rgb.size == 3 and np.all(np.isfinite(rgb)):
                return tuple(float(c) for c in np.clip(rgb, 0, 1))
        except Exception:  # noqa: BLE001   (no ROI, a colour that is none)
            pass
        return (1.0, 1.0, 1.0)

    def _toggle_fill(self):
        """F while an ROI tool is active: the tint of the pixels it would take, off and on (not
        with a tool that shows none: picking points, 'contiguous', a surface)."""
        if self._fill_count is None:
            return
        self._fill_on = not self._fill_on
        self._tool_fill()

    def _tool_cursor(self):
        """Over the 2-D image a polygon's or line's corner shows a hand -- open on it, closed while
        a press holds something (a corner, the corner it added, an edge) --, the inside of a
        closed outline, where a drag moves all of it, the four arrows, the cross elsewhere."""
        t = self._tool
        cs = QtCore.Qt.CursorShape
        self.imageView.setCursor(cs.SizeAllCursor if t.hot_inside else
                                 cs.ClosedHandCursor if t.dragging else
                                 cs.OpenHandCursor if t.hot_corner is not None else cs.CrossCursor)

    def _tool_update(self):
        t = self._tool
        if t is None:
            return
        if self._picking is not None and t is self._picking["tool"]:
            if t.done:
                self._finish_picking(t.result.get("points") or [])
            elif t.cancelled:
                self._cancel_tool()
                self.show_message("Point picking cancelled")
            else:
                self.imageView.set_preview(t.preview(), width=3.0, handles=t.handles())
                self._tool_cursor()
                self._enable_nudge_keys()
            return
        if t.done:
            self._finish_tool()
        elif t.cancelled:
            self._cancel_tool()
            self.show_message("ROI drawing cancelled")
        elif t.descriptor == "surface polygon":
            v = t.vertices
            self._set_surface_preview(self._surface_paths(v, t.held_vertex), v)
            self._show_tool_hint()                # (a point picked up, put down)
        else:
            self.imageView.set_preview(t.preview(), handles=t.handles())
            self._tool_fill()
            self._tool_cursor()
            self._show_tool_hint()                # (an outline closed, a trace become one, the brush's size)
            self._enable_nudge_keys()

    def _end_tool(self):
        self._tool = None
        self._tool_hint = None
        self.statusBar().setToolTip("")
        self._surf_paths = None
        self._others_mask = None                  # (the next tool's ROI may be a new one: Create makes it without a redraw)
        self.imageView.set_tool_active(False)
        self._tool_fill()                         # (no tool: the tint and its number go)
        self.imageView.setCursor(QtCore.Qt.CursorShape.CrossCursor)   # (a corner's hand: gone with the tool)
        self._set_surface_preview()
        for sc in list(getattr(self, "_tool_shortcuts", [])) + list(self._nudge_shortcuts):
            sc.setEnabled(False)
        picking = self._picking
        if picking is not None and picking.get("loop") is not None:
            picking["loop"].quit()                # pick_points returns (None unless finished)

    # -- getpts (mlr.ui.get_points: Calculate Distance) ------------------------------------------
    def pick_points(self, prompt=""):
        """MATLAB's getpts on the main image, for ``mlr.ui.get_points``: a point-picking mode --
        a click adds a point (the line so far follows the pointer), a double click or Enter
        finishes, a right/shift click adds a last point and finishes, Backspace removes a point
        (the one under the pointer, else the last), Esc (or any other command) cancels. The
        clicks give getpts' points -- one per click, wherever it is --; until the picking
        finishes a point can also be dragged, and a new one dragged out of the line, as the ROI
        tools' line (roi/tools.py, "Editing"; after ``prompt`` the status bar says that a point
        can be dragged and what Backspace and Esc do). Waits in a local event loop, as getpts
        does, and returns the points as [(x, y)] in axes units of the displayed image (x =
        column, y = row), or None if cancelled. The final line stays drawn until the next redraw
        (calcDist draws it with ``line(xi, yi, 'linewidth', 3)``)."""
        if self.v is None or not self.imageView.image.visible or self.imageView._shape == (0, 0) \
                or L.multi_axis_mode(self.v):
            self.show_message("Points can only be picked on a single 2-D image")
            return None
        self._cancel_tool()
        tool = RoiTool("line", 1)                 # getpts' clicks, as ROI > Create > Line uses
        self._tool = tool
        self._picking = {"tool": tool, "loop": None, "points": None}
        self._tool_scale()
        self.imageView.set_tool_active(True)
        for sc in self._tool_shortcuts:
            sc.setEnabled(True)
        self.imageView.setCursor(QtCore.Qt.CursorShape.CrossCursor)
        self.statusBar().showMessage((prompt or "Click to add a point, double-click to finish")
                                     + " (drag a point to move it, Backspace removes one, Esc cancels; the arrow"
                                       " keys move the point under the pointer, else all)")
        loop = QtCore.QEventLoop()
        self._picking["loop"] = loop
        try:
            if self._tool is tool:                # (not already ended)
                with self._suspended():           # (what runs in the loop is not asked by this
                    loop.exec()                   #  window's suspended command: core/windows.py)
        finally:
            picking, self._picking = self._picking, None
            if self._tool is tool:
                self._end_tool()
        return picking["points"] if picking is not None else None

    def _finish_picking(self, points):
        picking = self._picking
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        picking["points"] = pts
        self._end_tool()
        self.statusBar().clearMessage()
        if len(pts) >= 2:
            self.imageView.set_preview([(pts, False)], width=3.0)

    def _cancel_tool(self):
        if self._tool is not None:
            self._end_tool()
            self.statusBar().clearMessage()

    @_in_window
    def _finish_tool(self):
        t = self._tool
        self._end_tool()
        self.statusBar().clearMessage()
        result = dict(t.result)
        if self._keep_out:                        # ROI > Draw Around Other ROIs
            result["keep_out"] = True
        try:
            draw_roi(self.v, t.draw_descriptor, t.sgn, **result)
        except Exception as e:  # noqa: BLE001
            report_error(e, title="ROI")
        self.schedule_sync()
        self.schedule_refresh()

    def _load_roi(self):
        """File > ROI > Load (mrLoadRetGUI.m:855 loadROIMenuItem_Callback): loadROI -- roi/ops.py
        load_roi: its file dialog in the session's ROI folder, MATLAB's 'Some ROIs are already
        loaded' question for names already loaded, the last ROI loaded made current -- then the
        redraw; the status bar says how many were loaded."""
        self._load_rois(lambda v: ROPS.load_roi(v))

    @_in_window
    def _load_rois(self, load):
        if self.v is None:
            return
        self._cancel_tool()
        try:
            added = load(self.v)
        except Exception as e:  # noqa: BLE001   (mrErrorDlg)
            report_error(e, title="Load ROI")
            added = None
        if added:
            self.show_message(f"Loaded {added} ROI" + ("" if added == 1 else "s"))
        self.schedule_sync()
        self.schedule_refresh()
        self._others_follow()

    @_in_window
    def _edit_transform(self, which):
        """Edit > Base Anatomy > Transforms > sform / base2scan (mrLoadRetGUI.m:1634, :1667):
        MATLAB's editable dialogs (edit/transforms.py) -- the matrix and the sform code, the
        'Are you sure ...' question, then the change, saveSession (through the session guard)
        and the redraw; the status bar says what changed. In a session open read-only they run
        too -- the base lives in the view, not in mrSession.mat --: the change stays in memory, as
        Paste sform's, the save is skipped and the status bar says that nothing was saved. They
        change the session, so they wait for a background analysis, as the registry's items that
        are not ``concurrent`` do (Edit > Scan > Transforms is one of those), and for another
        window that is busy."""
        if self.v is None or self._wait_for_others():
            return
        jobs = self._jobs
        if jobs is not None and jobs.busy:
            self.show_message(f"{jobs.job.task.title} is still running: wait for it to finish, "
                              "or cancel it, before changing the base's transforms")
            return
        self._cancel_tool()
        text = None
        try:
            text = TR.edit_transform(self.v, which)
        except Exception as e:  # noqa: BLE001   (mrErrorDlg; a declined save: a warning)
            report_error(e, title=TR.TITLES[which])
        if text:
            self.show_message(text)
        self.schedule_sync()
        self.schedule_refresh()
        self._others_follow()

    def _save_session(self):
        from ..core.mlr import save_session
        if self._wait_for_others():
            return
        with self._acting():
            try:
                save_session()
                self.show_message("mrSession.mat saved")
            except Exception as e:  # noqa: BLE001
                report_error(e, title="Save mrSession")

    def _remove(self, setter, getter):
        from ..core.view import view_get, view_set
        cur = view_get(self.v, getter)
        if is_empty(cur):
            return
        self._do(lambda v: (view_set(v, setter, cur), True)[1])

    # -- File > Print... (mrLoadRetGUI.m:1003 printMenuItem_Callback -> mrPrint) ---------------
    @_in_window
    def _print_figure(self):
        """File > Print...: mrPrint (plot/mrprint.py) -- its 'Print figure options' dialog, then
        the print-ready figure in the graph window ('Print figure'), whose own File menu prints
        it (Print...: Qt's print dialog, on macOS also Save as PDF) and saves it (Save As...:
        PDF, SVG, PNG, TIFF, JPEG). It only reads the view, so it runs while an analysis
        computes too. A tool in progress (ROI drawing, point picking) ends first. Runs as this
        window's code (_in_window): its dialog belongs to this window -- also while another
        window floats a dialog (that one is disabled) --, so the menu item calls it with a
        lambda (a Qt signal would pass its own argument to the wrapper)."""
        from ..plot.mrprint import mr_print
        if self.v is None:
            return
        self._cancel_tool()
        try:
            spec = mr_print(self.v)
        except Exception as e:  # noqa: BLE001   (mrErrorDlg)
            report_error(e, title="Print")
            return
        if spec is not None:
            self.show_message("Print figure: its window's File > Print... prints it, "
                              "File > Save As... saves it as PDF, SVG or PNG")
