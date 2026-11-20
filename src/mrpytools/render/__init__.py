"""Reference renderer: an exact numpy port of mrLoadRet's display pipeline (refreshMLRDisplay).

It is slow on purpose: its job is to be the ground truth that the GPU renderer (Phase 3) is
tested against, and to be checked pixel by pixel against MATLAB (validation/phase2_check.m).

Modules
-------
imgproc   MATLAB image primitives: round, interp2, mrImRotate, conv2 'same', rescale2rgb, ...
base      getBaseSlice and the base RGB (gray/gamma, NaN colour, flat soft edge)
"""
