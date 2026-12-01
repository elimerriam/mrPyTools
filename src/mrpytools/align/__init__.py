"""mrAlign: aligning a source ("inplane") anatomy to a destination (volume) anatomy.

Port of mrTools' mrAlign (mrTools/mrAlign/: mrAlign.m, mrAlignGUI.m/.fig, computeAlignment.m,
refreshAlignDisplay.m, checkAlignment*.m, talairach.m, exportTal2mrLR.m, ...). A program of its
own, as in MATLAB (mrLoadRet has no menu item for it): ``python -m mrpytools.align`` opens the
mrAlign window.

Layout (the same split as the rest of the port: everything Qt-free, the window a thin view):

* :mod:`.state` -- :class:`~mrpytools.align.state.AlignState`, MATLAB's ``global ALIGN`` plus
  what mrAlignGUI's controls hold (the rotation / translation text fields, the slice slider, the
  toggles, the enabled menu items, the title).
* :mod:`.numerics` -- intensityContrastCorrection (with MATLAB's fminsearch), mrReduceVolume,
  interpVolume, imageMosaic, hist2, mutualInformation, clipRange.
* :mod:`.compute` -- computeAlignment as a resumable run, checkAlignment, the joint histogram.
* :mod:`.fileops`, :mod:`.manual`, :mod:`.session_export` -- the File, Manual Alignment and
  Compute Alignment menus' commands, Export to mrLoadRet-4.5 (saveSform) and Export Talairach
  (exportTal2mrLR).
* :mod:`.display` -- refreshAlignDisplay as an RGB image; :mod:`.talairach` -- talairach.m and
  the Talairach menu; :mod:`.checkfig` -- checkAlignmentGUI and the joint histogram figure.
* :mod:`.runner` -- the Qt-free side of the window: the background runner of an alignment
  (worker thread, events posted to the GUI thread), the menu dispatch, what is disabled during a
  run, the .fig's layout and the figure location in MATLAB's characters.
* :mod:`.app` / ``__main__`` -- ``python -m mrpytools.align [--read-only] [destination]
  [source]`` (also ``mrpytools align``); the window itself is gui/alignwindow.py.
"""
