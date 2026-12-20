"""vispy cameras for the program's canvases: what they show is the program's alone to say.

Every vispy camera listens to its canvas' keys and resets itself when Backspace arrives
(``BaseCamera.viewbox_key_event``, whatever ``interactive`` says) -- to the state it had when it
got its view box: for a PanZoomCamera the rectangle (0, 0, 1, 1), the image's first pixel filling
the canvas. The canvases here set their cameras themselves (gui/imageview.py from its Viewport,
gui/multiview.py's panels, gui/sceneview.py from the scene's Camera), and a key must not change
the view behind their backs -- Backspace least of all: it is a key of the ROI tools, and pressed
once more after a tool has ended it reaches the canvas (a click or a wheel turn gives the canvas
the keyboard).
"""

from __future__ import annotations

import vispy

vispy.use(app="pyside6")
from vispy import scene  # noqa: E402

__all__ = ["ImageCamera", "TurnCamera"]


class _KeysLeftAlone:
    """No key changes the camera (vispy's handler: Backspace resets it)."""

    def viewbox_key_event(self, event):
        pass


class ImageCamera(_KeysLeftAlone, scene.PanZoomCamera):
    """The camera of a 2-D image: square screen pixels, the image's rows going down, and no
    mouse handling of its own -- its rectangle is set by the widget."""

    def __init__(self):
        super().__init__(aspect=1, flip=(False, True, False))
        self.interactive = False


class TurnCamera(_KeysLeftAlone, scene.TurntableCamera):
    """The 3-D renderer's camera (gui/sceneview.py sets its angles from the scene's Camera)."""
