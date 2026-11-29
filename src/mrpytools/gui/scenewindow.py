"""The window a 3-D scene is drawn in (plot/scene3d.py): mrSurfViewer's and mrFlatViewer's
surfaces, patches and anatomy slices, renderIn3D's ROIs, overlay cubes and base slices or
surfaces, the import dialogs' previews.

A thin window around the program's one 3-D renderer (gui/sceneview.py: SceneView, its
SceneDrawer), which draws the scene and maps the mouse and keys to its handlers -- the main
window draws its own 3-D views with the same renderer. The window shows the scene of one
:class:`~mrpytools.core.ui.SceneHandle` (``handle``, which the drawer calls on clicks, moves,
keys and camera turns): the title is a label above the view (MATLAB's ``title``), the status line
one below it; a new scene brings the window to the front and gives its view the keyboard, its
updates do not; closing the window tells the handle. Its File menu (on macOS the screen's menu
bar while the window is in front) has Close Window (Cmd-W) and Quit (Cmd-Q, the application's:
File > Quit of the asking main window, gui/dialogs.py request_quit).
"""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from .sceneview import (CLICK_SLOP, MOVE_INTERVAL, POINT_PICK, POLYGON_OFFSET,  # noqa: F401
                        SceneView, _Canvas, gl_state_of, scene_key_name, visual_gl_states)

__all__ = ["SceneWindow", "scene_key_name", "gl_state_of", "visual_gl_states", "MOVE_INTERVAL",
           "CLICK_SLOP", "POLYGON_OFFSET"]


class SceneWindow(QtWidgets.QMainWindow):
    """A top-level window drawing a :class:`~mrpytools.plot.scene3d.Scene`; ``handle`` is the
    :class:`~mrpytools.core.ui.SceneHandle` whose scene it shows. ``scene_view`` is the
    gui/sceneview.py SceneView inside it (``drawer`` its SceneDrawer; ``canvas``, ``view``,
    ``cam``, ``spec`` and the drawn items are the drawer's)."""

    closed = QtCore.Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setWindowTitle("Scene")
        self.resize(700, 650)
        central = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(central)
        lay.setContentsMargins(4, 4, 4, 4)
        self.title_label = QtWidgets.QLabel("")
        self.title_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignHCenter)
        self.title_label.setVisible(False)
        lay.addWidget(self.title_label)
        self.scene_view = SceneView(error_title=self.windowTitle, take_focus=True)
        lay.addWidget(self.scene_view, 1)
        self.status_label = QtWidgets.QLabel("")
        lay.addWidget(self.status_label)
        self.setCentralWidget(central)
        self.drawer = self.scene_view.drawer
        self.drawer.on_drawn = self._scene_drawn
        self._build_menu()

    def _build_menu(self):
        """The window's File menu: Close Window (Cmd-W) and Quit (Cmd-Q; on macOS in the
        application menu) -- the application's Quit, File > Quit of the asking main window
        (gui/dialogs.py request_quit), as the main windows' and graph windows' Quit."""
        m = self.menuBar().addMenu("File")
        self.close_action = QtGui.QAction("Close Window", self)
        self.close_action.setShortcut(QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.Close))
        self.close_action.setMenuRole(QtGui.QAction.MenuRole.NoRole)
        self.close_action.triggered.connect(lambda checked=False: self.close())
        m.addAction(self.close_action)

        def quit_application(checked=False):
            from .dialogs import request_quit
            request_quit()
        m.addSeparator()
        self.quit_action = QtGui.QAction("Quit", self)
        self.quit_action.setShortcut(QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.Quit))
        self.quit_action.setMenuRole(QtGui.QAction.MenuRole.QuitRole)
        self.quit_action.triggered.connect(quit_application)
        m.addAction(self.quit_action)

    # -- the drawer's parts, as the window had them ---------------------------------------------
    @property
    def handle(self):
        return self.drawer.handle

    @handle.setter
    def handle(self, handle):
        self.drawer.handle = handle

    @property
    def canvas(self):
        return self.scene_view.canvas

    @property
    def view(self):
        return self.scene_view.view

    @property
    def cam(self):
        return self.drawer.cam

    @property
    def spec(self):
        """The scene drawn."""
        return self.drawer.spec

    @property
    def _drawn(self):
        return self.drawer._drawn

    def hit_at(self, pos):
        """The Hit under canvas position ``pos`` (SceneDrawer.hit_at)."""
        return self.drawer.hit_at(pos)

    def _clicked(self, pos, button, mods, double=False):
        self.drawer._clicked(pos, button, mods, double)

    def _camera_released(self):
        self.drawer._camera_released()

    # -- drawing ----------------------------------------------------------------------------
    def show_scene(self, spec, raise_window=True):
        """Draw ``spec`` and show the window (``raise_window``: also bring it to the front, as
        for a new scene; updates leave the windows' order alone). Asked for while a handler
        runs, the redraw is made just after it."""
        self.drawer.show_scene(spec, raise_window)

    def _scene_drawn(self, spec, raise_window):
        self.setWindowTitle(spec.name)
        self.title_label.setText(spec.title)
        self.title_label.setVisible(bool(spec.title))
        self.status_label.setText(spec.status)
        if raise_window or not self.isVisible():
            self.show()
        if raise_window:
            self.raise_()
            self.activateWindow()
            self.canvas.native.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)

    # -- events -----------------------------------------------------------------------------
    def keyPressEvent(self, ev):  # noqa: N802
        if not self.drawer.key_event(ev):
            super().keyPressEvent(ev)

    def closeEvent(self, event):  # noqa: N802
        handle = self.drawer.handle
        self.drawer.close()
        if handle is not None:
            handle.window_closed()
        self.closed.emit(self)
        event.accept()
