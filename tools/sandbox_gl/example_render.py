"""Smoke test of the sandbox renderer (fakegl.py): a SceneDrawer draws a four-colour square.

    timeout 170 xvfb-run -a python3 -I -B tools/sandbox_gl/example_render.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fakegl  # noqa: E402  (first: the fake Qt and the GL context)
import numpy as np  # noqa: E402

import rec  # noqa: E402

sv = fakegl.load_gui_module("sceneview")
from mrpytools.plot.scene3d import Camera, Mesh, Scene  # noqa: E402

c = sv._Canvas(keys=None, show=False, size=(200, 160), bgcolor=(0.2, 0.2, 0.2))
view = c.central_widget.add_view()
d = sv.SceneDrawer(c, view)
verts = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [10, 10, 0]], float)
faces = np.array([[0, 1, 2], [1, 3, 2]])
cols = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]], float)
d.show_scene(Scene("t", [Mesh(verts, faces, colors=cols)], camera=Camera(0, 90)))
img = c.render()
print("render shape", img.shape, "colours", len(np.unique(img.reshape(-1, 4), axis=0)))
print("centre pixel", img[80, 100], "corner", img[2, 2])
print("uploads:", rec.summary(rec.take()))
