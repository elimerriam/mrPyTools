"""Build small synthetic sessions (several scans) for the analysis tests."""

import os

import numpy as np

from mrpytools.core.mlr import mlr, open_session
from mrpytools.core.mrinit import mr_init
from mrpytools.core.ui import HeadlessUI, use_ui
from mrpytools.core.view import new_view
from mrpytools.io import nifti
from mrpytools.io.matfile import MatStruct


def make_session(root, datas, *, junk=1, tr=1.5, pix=(2.0, 2.0, 3.0), translations=None, descriptions=None, monkeypatch=None):
    """``datas``: list of (nx, ny, nz, T) arrays, one scan each (files run01.nii ...). ``translations``: per-scan
    sform translation in mm (to make scan2scan non-identity). Returns an open view on group 1."""
    ts = os.path.join(root, "Raw", "TSeries")
    os.makedirs(ts)
    for i, d in enumerate(datas, 1):
        pd = np.ones((8, 1))
        pd[1:4, 0] = pix
        pd[4, 0] = tr
        q = np.diag([*pix, 1.0])
        s = q.copy()
        if translations is not None:
            s[:3, 3] = translations[i - 1]
        h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=q, qform_code=1.0, sform44=s, sform_code=1.0)
        nifti.write_nifti(os.path.join(ts, f"run{i:02d}.nii"), np.asarray(d, dtype=np.float32), h, "float32")
    if monkeypatch is not None:
        monkeypatch.setattr(mlr, "warn", lambda m: None)
    # mr_init under a no-GUI interface of its own: mrReadme's question 'Do you want to append any
    # notes?' then takes its default (No) whatever interface the test installed -- under a QtUI
    # (test_gui.py's bare_ui) it was a real modal message box waiting for a click (his GUI runs:
    # 55-222 s answered by hand, or the 120 s watchdog)
    with use_ui(HeadlessUI()):
        sp, gp = mr_init(home_dir=root, just_get_params=True, default_params=True)
        n = len(datas)
        T = datas[0].shape[3]
        gp.update(description=descriptions or [f"scan{i}" for i in range(1, n + 1)],
                  junkFrames=[junk] * n, nFrames=[T - junk] * n)
        mr_init(sp, gp, home_dir=root)
    open_session(root)
    return new_view()
