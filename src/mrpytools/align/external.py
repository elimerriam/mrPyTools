"""Alignments computed by other packages' programs (the port's own menu, Compute Alignment >
Compute Alignment with): FSL FLIRT, ANTs antsRegistration, AFNI 3dAllineate or
align_epi_anat.py, and FreeSurfer bbregister. MATLAB's mrAlign has nothing like it: its
Compute Alignment (align/compute.py) is the only alignment it computes.

Everything here is Qt-free. The window (gui/alignwindow.py) reaches it through
align/runner.py: :data:`MENU_COMMANDS` opens a program's dialog, the runner steps an
:class:`ExternalRun` in its worker thread exactly as it steps align/compute.py's AlignmentRun.

What a run does
===============
``state.xform`` maps 0-based source ("inplane") voxels to 0-based destination ("volume") voxels;
the alignment in force is ``X0 = state.gui_xform @ state.xform`` (the fields' manual rotation and
translation included). A run

1. refuses as computeAlignment does (the same three warnings: an alignment already computing,
   no source or destination, no xform) and when the program is not found (:func:`find_tool`; the
   warning says where it looked and how to point to an installation);
2. writes the source and -- but for bbregister -- the destination as temporary NIfTI files
   (float32, NaN and Inf as 0, qform = sform, both codes 1) whose headers put the two volumes
   where ``X0`` has them, so that the program starts from the current alignment;
3. runs the program (:func:`find_tool`'s executable, its output in a log file, Stop Computing
   ends it), reads the matrix it wrote and converts it to the new ``xform``;
4. keeps the result exactly as computeAlignment's run does: the old xform and the fields' old
   values for Compute Alignment > Undo Last Alignment, the fields at 0, ``gui_xform``
   recomputed, ``xform_is_rigid_body`` (6 degrees of freedom or not), the corrected volumes of
   Check Alignment cleared, ``state.request_refresh()``. A run that is stopped, fails or is
   abandoned leaves the state exactly as it was.

Only linear alignments are computed (rigid body, with scaling, affine: the ``dof`` parameter).
The crop region and Ignore Zero Voxels are not used (a message says so when a crop is set); the
programs see the whole volumes.

The frames
==========
``G_d`` (:func:`destination_frame`) takes 0-based destination voxels to mm: the destination
header's qform when its code is set; else its sform, made a rotation with the true voxel sizes;
else the voxel sizes alone. ``G_d @ X0`` then puts the source's voxels in the same mm. A NIfTI
qform can only hold a rotation (proper or mirrored) with the voxel sizes, so the source's
temporary header is ``H`` (:func:`nearest_rigid_pose`), the pose of that kind nearest to
``G_d @ X0``: the rotation is the polar factor of ``G_d @ X0`` with the voxel sizes divided out,
the source's centre voxel stays where it is. When ``H`` and ``G_d @ X0`` differ by more than
:data:`RIGID_TOLERANCE_MM` at one of the source's 8 corners, the current alignment is not a
rigid-body transformation in mm: the scaling and shear are not given to the program. That
happens after an alignment with 7, 9 or 12 parameters, but also in ordinary use when voxels are
not cubes: after a rotation with mrAlign's fields, which turn the alignment in the destination's
voxels, and with an alignment that MATLAB's mrAlign computed -- its rigid-body Compute Alignment
estimates the rotation in the source's voxels (measured on a phantom with source voxels of 2.5 x
2.5 x 3 mm and a motion of 1 to 3 degrees: 0.7 to 1.8 mm at the source's corners; nothing with
cubic voxels). mrAlign's own Compute Alignment here estimates in millimetres since 2026-12-23
and adds only a rigid-body transformation (align/compute.py; its ``matlab=True`` reproduces
MATLAB's). So a run with 6 degrees of freedom asks first (the default answer is No) only when
an alignment with scaling was computed -- computeAlignment's own flag,
``state.xform_is_rigid_body`` False: its scaling would be dropped --; otherwise, and with more
degrees of freedom, a message says it.

Every conversion back is done in voxels, with the frames *as the temporary files hold them*
(the float32 header read back): ``X_new = inv(dst file frame) @ T @ (src file frame)``, ``T``
the program's transformation between the two files' mm. The choice of those mm is ours and
drops out, so no approximation enters the result.

The programs
============
**FSL FLIRT** (``flirt -in source -ref destination -omat out.mat -init init.mat -dof N -cost C
-searchcost C``). FLIRT's matrices work in its own mm: voxel index times voxel size, the first
axis counted from the other end (``i -> Nx-1-i``) when the header's determinant is positive
(:func:`fsl_frame`). ``-init`` is the current alignment in those terms, the ``-omat`` matrix
``M`` gives ``X_new = inv(F_dst) @ M @ F_src`` (:func:`flirt_to_xform`).

**AFNI 3dAllineate** (``3dAllineate -base source -source destination -1Dmatrix_save
out.aff12.1D -warp W -cost C``, no ``-prefix``: nothing is resampled by AFNI). AFNI programs
ignore a rotation in a header, so its two files are written in a world of their own in which
the *source keeps its voxels and has a cardinal header* (:func:`cardinal_frame`: the axes
nearest to ``H``'s, the centre voxel in place). In that world the destination's frame is
``inv(Q) @ G_d`` with ``Q = H @ inv(H0)``: when that is cardinal too (to
:data:`CARDINAL_TOLERANCE`) the destination is written as it is, otherwise it is *resampled by
numpy* (trilinear; align/numerics.py interp_volume) onto a cardinal grid of its own voxel sizes
(:func:`cardinal_grid`) that covers its bounding box, limited to :data:`AFNI_MARGIN_MM` around
the source. AFNI's "base" is mrAlign's source and AFNI's "source" is mrAlign's destination: the
matrix saved maps base to source coordinates (``x_destination = M @ x_source``) in AFNI's
DICOM (LPS) mm, so ``T = L @ M @ L`` with ``L = diag(-1, -1, 1, 1)`` (:func:`afni_to_world`).

**AFNI align_epi_anat.py** (``python align_epi_anat.py -anat destination -epi source -epi_base 0
-volreg off -tshift off -deoblique off -suffix _al -anat_has_skull yes|no -epi_strip S -cost
C``; run with this Python, AFNI's folder first on the PATH). The same two files as for
3dAllineate, the destination's grid not limited (the script strips the skull of the whole
head). The script aligns the anatomy to the EPI and writes
``destination_al_mat.aff12.1D``, the same matrix in the same direction as 3dAllineate's (it
calls ``3dAllineate -base <EPI> -source <anatomy>`` itself).

**FreeSurfer bbregister** (``bbregister --s subject --sd SUBJECTS_DIR --mov source
--init-header --t1|--t2 --6|--9|--12 --lta out.lta --tmp dir``). bbregister aligns the source
to the *subject's surfaces*, not to the destination's image: the destination only has to be in
the subject's scanner coordinates (its header related to ``mri/orig.mgz``'s), which a run
checks before it starts (:func:`subject_match`: the subject's ``orig.mgz`` resampled through
the two headers onto the destination, correlated with it; the run asks below
:data:`SUBJECT_MIN_CORRELATION`, and also when the destination correlates better
:data:`SUBJECT_SHIFT_MM` further along an axis than where its header puts it -- a header a
centimetre off still correlates well). The source is written with ``H`` in those
coordinates, ``--init-header`` starts bbregister there. The LTA it writes holds the matrix from
the source's voxels to ``orig.mgz``'s (type 0) or between the two scanner coordinates (type 1):
:func:`lta_to_xform`. bbregister runs with ``NO_FSFAST`` set, or FreeSurfer's set-up script,
which it sources, creates ``~/matlab/startup.m`` when the user has none.

**ANTs** (``antsRegistration -d 3 --float 0 -o out_ -n Linear -w [0.005,0.995] -u 0 -z 1 -t
Rigid[0.1] -m MI[destination,source,1,32,Regular,0.25] -c [1000x500x250x100,1e-6,10] -f 8x4x2x1
-s 3x2x1x0vox -v 1``, a second stage ``Similarity[0.1]`` or ``Affine[0.1]`` for 7 or 12 degrees
of freedom). The destination is ANTs' fixed image, the source its moving image.
``out_0GenericAffine.mat`` is a MATLAB Level-4 MAT-file (:func:`read_mat_v4`, a private reader)
with ITK's 12 numbers (``A`` row by row, then ``t``) and the centre ``c``: ITK's transform takes
*fixed* to *moving* points in LPS mm, ``p_moving = A @ (p_fixed - c) + c + t``, so ``T = L @
inv(F) @ L`` with ``F = [A, c + t - A @ c]`` (:func:`itk_to_world`).

Checked against the real programs (tests/test_align_external.py; FSL 6.0.7.24, AFNI 26.3.17 and
FreeSurfer 8.2.0 on macOS, December 2026), each from a known motion of 13 to 15 mm at the
source's corners: FLIRT's matrix convention exactly (``flirt -applyxfm`` on a linear ramp, with
mirrored and oblique headers) and its runs to its optimiser's precision (it stops 2 to 3 mm
from the truth, 0.1 to 0.9 mm when started at the truth); 3dAllineate within 0.1 mm of the
truth with cardinal, oblique and mirrored headers (lpa+ZZ, lpc+ZZ, nmi; one pass 1 to 3 s, two
passes 40 to 70 s); align_epi_anat.py within 0.1 mm on a head with its skull (1 to 3 minutes)
and its matrix file and direction; bbregister's LTA exactly (``tkregister2_cmdl --regheader``)
and its runs on fsaverage (1.3 mm from the truth whatever the start, about a minute). ANTs was
not installed where this was written: antsRegistration itself has not been run, and its command
line follows ANTs' documentation. Its conversion is checked against ITK itself, which ANTs is
built on (SimpleITK in FSL's Python): the frames ITK reads from the two temporary files, a
transform written by ITK as a ``.mat`` and read back here, ITK's own resampling with it.

Finding the programs
====================
:func:`find_tool` tries, in this order, and takes the first installation whose program
*actually runs* (a quick version or help call): mrPyTools' own environment variable
(``MRPY_FSLDIR``, ``MRPY_FREESURFER_HOME``, ``MRPY_AFNI_BIN``, ``MRPY_ANTS_BIN``), the
package's own (``FSLDIR``, ``FREESURFER_HOME``, ``ANTSPATH``), the ``PATH``, for ANTs this
Python's ``bin`` and the usual conda folders, then the standard places (:data:`TOOLS`); under
FSL's and FreeSurfer's standard folders the version-numbered subfolders first, newest first.
An installation that is there but does not run is passed over and named in the warning when
none is found. A found program is remembered for the process (:func:`clear_tool_cache`
forgets; a changed environment variable is noticed without it).

Running them
============
The program runs in its own process group (so Stop Computing, closing the window or an error
ends it with everything it started), with no terminal input, its output in ``log.txt`` of the
temporary folder (``tempfile.mkdtemp(prefix='mrAlign_<method>_')``), which is also its working
directory. The run polls it every :data:`POLL_SECONDS`, looks at
``state.stop_computing_alignment`` each time and moves the wait bar's clock. A program that ends
with an error status, or without a readable result, raises :class:`ExternalToolError` -- what
happened, the temporary folder, which is then kept, the lines of the log that look like the
cause, its last lines, the command line. Otherwise the folder is removed, unless the
``keepFiles`` parameter is set. (A process that is killed from outside -- not Ctrl-C -- leaves
its program running to its end, and the folder.)

The run protocol is align/compute.py AlignmentRun's (``step()``, ``answer()``, ``close()``,
``messages``, ``result``, ``finished``, ``last_question``; the events 'question', 'progress',
'message' and 'done'), with the run's own :attr:`ExternalRun.title` and
:attr:`ExternalRun.question_titles`. ``state.currently_computing_alignment`` is set from the
wait bar's first event until the program has ended, so that Stop Computing reaches the run.

For scripts::

    from mrpytools.align import external
    params = external.default_params(state, 'flirt')      # a dict; change what you need
    params['dof'] = 12
    xform = external.external_alignment(state, 'flirt', params)     # None: nothing changed

(a question gets its default answer, 'No', and is said as a warning, unless ``ask=`` answers
it).
"""

from __future__ import annotations

import functools
import itertools
import os
import re
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

from ..io import nifti as nifti_io
from ..io.matfile import MatStruct, is_empty
from . import numerics as nm
from .compute import _get_gui_xform

__all__ = ["METHODS", "TOOLS", "MENU_COMMANDS", "QUESTION_TITLES", "ExternalRun",
           "ExternalTool", "ExternalToolError", "external_alignment", "external_alignment_menu",
           "default_params", "params_info", "check_params", "guess_subject", "find_tool",
           "tool_candidates", "tool_not_found_text", "clear_tool_cache", "freesurfer_license",
           "destination_frame", "nearest_rigid_pose", "polar_rotation", "nearest_cardinal",
           "cardinal_frame", "is_cardinal", "snap_cardinal", "cardinal_grid", "resample_volume",
           "corner_displacement", "alignment_frames", "xform_from_world", "fsl_frame",
           "flirt_init_matrix", "flirt_to_xform", "afni_to_world", "itk_to_world",
           "lta_to_xform", "lta_geometry_frame", "subject_overlap", "subject_match",
           "read_flirt_matrix",
           "read_aff12", "read_lta", "read_mat_v4", "read_itk_affine", "write_volume",
           "flirt_command", "allineate_command", "align_epi_anat_command", "bbregister_command",
           "ants_command", "LPS", "RIGID_TOLERANCE_MM", "RESULT_RIGID_TOLERANCE_MM",
           "IMPLAUSIBLE_MM", "IMPLAUSIBLE_DEGREES", "PLAUSIBLE_SCALES", "CARDINAL_TOLERANCE",
           "AFNI_MARGIN_MM", "SUBJECT_MIN_CORRELATION", "SUBJECT_SHIFT_MM",
           "SUBJECT_SHIFT_MARGIN", "POLL_SECONDS", "KILL_GRACE_SECONDS", "CHECK_TIMEOUT",
           "LOG_TAIL_LINES"]

# ==============================================================================================
# constants
# ==============================================================================================
#: the current alignment counts as a rigid-body transformation (in mm) when the nearest rigid
#: pose is within this many mm of it at each of the source's 8 corners
RIGID_TOLERANCE_MM = 0.01
#: a program asked for 6 degrees of freedom must return a rigid-body transformation within this
#: many mm at the source's corners (the matrices are written with 6 to 10 digits)
RESULT_RIGID_TOLERANCE_MM = 0.05
#: a result that moves the source's centre by more than this many mm, turns it by more than this
#: many degrees, scales it by a factor outside :data:`PLAUSIBLE_SCALES` or mirrors it is asked
#: about before it is kept
IMPLAUSIBLE_MM = 100.0
IMPLAUSIBLE_DEGREES = 90.0
PLAUSIBLE_SCALES = (0.5, 2.0)
#: a frame counts as cardinal (AFNI: "plumb") when its axes are within this of the world's
#: (as direction cosines; AFNI itself calls a dataset oblique beyond about 0.01 degree = 1.7e-4)
CARDINAL_TOLERANCE = 1e-4
#: 3dAllineate: the resampled destination's grid reaches this many mm beyond the source's box
AFNI_MARGIN_MM = 50.0
#: bbregister: the least correlation between the destination and the subject's orig.mgz
#: (resampled through the headers) for the run to start without asking
SUBJECT_MIN_CORRELATION = 0.5
#: ... and the destination is also tried this many mm further along each axis: when it
#: correlates better there than where its header puts it, by more than the margin, its header
#: is not in the subject's coordinates (a header a centimetre off still correlates at 0.6-0.85)
SUBJECT_SHIFT_MM = 4.0
SUBJECT_SHIFT_MARGIN = 0.002
#: seconds between two looks at the running program (and at Stop Computing)
POLL_SECONDS = 0.2
#: seconds a stopped program gets to end by itself (SIGTERM) before it is killed (SIGKILL)
KILL_GRACE_SECONDS = 2.0
#: seconds a program gets to answer the version / help call that shows it runs
CHECK_TIMEOUT = 15.0
#: lines of the program's log quoted in an :class:`ExternalToolError`
LOG_TAIL_LINES = 30
#: the wait bar's fixed stages: writing the volumes, the program running, reading the result
_STAGE_WRITE, _STAGE_RUN, _STAGE_READ = 0.0, 0.1, 0.9

#: RAS mm <-> LPS mm (AFNI's DICOM coordinates, ITK's): its own inverse
LPS = np.diag([-1.0, -1.0, 1.0, 1.0])

_YES_NO = ("Yes", "No")
_NO_ANSWER = object()
_TAG = "(externalAlignment)"

#: computeAlignment's three refusals (align/compute.py AlignmentRun; MATLAB's spelling)
_ALREADY_COMPUTING = "(computeAlignment) An alignment is already being computed"
_NO_VOLUMES = ("(computeAlignment) Load source and destination volumes before computing "
               "alignment")
_NO_XFORM = ("(computeAlignment) Initialize aligment or load a previously saved alignment before "
             "computing.")

#: the questions' titles, by key (the dialogs' window titles)
QUESTION_TITLES = {
    "not_rigid": "Not a rigid-body alignment",
    "subject_mismatch": "Destination and FreeSurfer subject",
    "implausible": "Keep the computed alignment?",
}

_DOF_TEXT = {6: "6 (rigid body)", 7: "7 (rigid body and one scale)",
             9: "9 (rigid body and three scales)", 12: "12 (affine)"}

#: The methods, in the menu's order: key -> its label (the menu item, the messages), the
#: dialog's and the error box's title, and each parameter's choices (the first is not the
#: default: :func:`default_params`).
METHODS = {
    "ants": {
        "label": "ANTs",
        "title": "Compute Alignment with ANTs",
        "dof": (6, 7, 12),
        "cost": ("MI", "Mattes", "CC"),
    },
    "afni": {
        "label": "AFNI",
        "title": "Compute Alignment with AFNI",
        "program": ("3dAllineate", "align_epi_anat.py"),
        "dof": (6, 9, 12),
        "cost": ("lpc+ZZ", "lpa+ZZ", "lpc", "lpa", "nmi", "hel", "mi", "crM", "ls"),
        "search": ("small", "medium", "large"),
        "epiStrip": ("3dAutomask", "3dSkullStrip", "None"),
    },
    "flirt": {
        "label": "FSL FLIRT",
        "title": "Compute Alignment with FSL FLIRT",
        "dof": (6, 7, 9, 12),
        "cost": ("corratio", "mutualinfo", "normmi", "normcorr", "leastsq"),
        "search": ("none", "moderate", "full"),
    },
    "bbregister": {
        "label": "FreeSurfer bbregister",
        "title": "Compute Alignment with FreeSurfer bbregister",
        "contrast": ("t2", "t1"),
        "dof": (6, 9, 12),
        "init": ("header", "coreg"),
    },
}

#: what the popups show after a choice's key (the dialog answers with the whole entry; only its
#: first word is read back)
_CHOICE_TEXT = {
    ("flirt", "search"): {
        "none": "none (refine the current alignment)",
        "moderate": "moderate (rotations up to 20 degrees)",
        "full": "full (rotations up to 90 degrees)"},
    ("afni", "search"): {
        "small": "small (one pass)",
        "medium": "medium (two passes)",
        "large": "large (two passes, up to 45 degrees and 40 mm)"},
    ("bbregister", "contrast"): {
        "t2": "t2 (source: gray matter brighter than white)",
        "t1": "t1 (source: white matter brighter than gray)"},
    ("bbregister", "init"): {
        "header": "header (start from the current alignment)",
        "coreg": "coreg (FreeSurfer's own start, mri_coreg)"},
}


class ExternalToolError(RuntimeError):
    """An external program failed: it could not be started, ended with an error status, or left
    no readable result. ``str()`` is the whole report, what matters most first (an error box
    shows only its beginning): what happened, the temporary folder, which is kept, the lines
    of the program's output that look like the cause, its last lines, the command line. The
    pieces are in ``command`` (the argument list), ``returncode``, ``log_errors``,
    ``log_tail`` and ``folder``."""

    def __init__(self, text, command=None, returncode=None, log_tail="", folder=None,
                 log_errors=""):
        self.summary = str(text)
        self.command = list(command) if command is not None else None
        self.returncode = returncode
        self.log_tail = log_tail
        self.log_errors = log_errors
        self.folder = folder
        parts = [self.summary]
        if folder:
            parts.append(f"The temporary files were kept in {folder}")
        if log_errors:
            parts.append("Lines of the program's output that look like the cause:\n" + log_errors)
        if log_tail:
            parts.append("The program's last lines:\n" + log_tail)
        if self.command:
            parts.append("Command: " + _command_text(self.command))
        super().__init__("\n".join(parts))


def _command_text(argv) -> str:
    """A command line as it would be typed in a shell (the arguments quoted where needed)."""
    return " ".join(shlex.quote(str(a)) for a in argv)


def _method_key(method) -> str:
    """The key of :data:`METHODS` for ``method``; anything else raises ValueError."""
    if isinstance(method, str) and method in METHODS:
        return method
    raise ValueError(f"externalAlignment: no method {method!r} (one of "
                     f"{', '.join(repr(k) for k in METHODS)})")


# ==============================================================================================
# the frames
# ==============================================================================================
def _m44(a) -> np.ndarray:
    return np.array(a, dtype=float).reshape(4, 4)


def _vox3(voxel_size) -> np.ndarray:
    v = np.abs(np.asarray(voxel_size, dtype=float).ravel()[:3])
    if v.size != 3 or not np.all(np.isfinite(v)) or np.any(v <= 0):
        raise ValueError(f"externalAlignment: voxel sizes {voxel_size!r} (three positive numbers)")
    return v


def _corners(shape) -> np.ndarray:
    """The 8 corner voxels (0-based, centres of the corner voxels) of a volume: 4 x 8."""
    n = np.asarray(shape, dtype=float).ravel()[:3] - 1
    return np.array([[i, j, k, 1.0] for i in (0.0, n[0]) for j in (0.0, n[1])
                     for k in (0.0, n[2])]).T


def _centre(shape) -> np.ndarray:
    """The centre voxel (0-based) of a volume: ``(n - 1) / 2``."""
    return (np.asarray(shape, dtype=float).ravel()[:3] - 1) / 2


def corner_displacement(A, B, shape) -> float:
    """The largest distance between where the 4x4s ``A`` and ``B`` put the 8 corner voxels of a
    volume of ``shape`` (in the units ``A`` and ``B`` map to)."""
    c = _corners(shape)
    d = (_m44(A) @ c - _m44(B) @ c)[:3]
    return float(np.sqrt((d * d).sum(axis=0)).max())


def polar_rotation(B) -> np.ndarray:
    """The orthogonal 3x3 nearest to ``B`` (the factor ``U @ V'`` of its polar decomposition):
    a rotation when ``det B > 0``, a rotation with a mirror when ``det B < 0`` -- the
    handedness is kept."""
    U, _s, Vt = np.linalg.svd(np.asarray(B, dtype=float).reshape(3, 3))
    return U @ Vt


def nearest_rigid_pose(A, voxel_size, shape) -> np.ndarray:
    """The frame a NIfTI qform can hold that is nearest to the 4x4 ``A`` (0-based voxels of a
    volume of ``shape`` -> mm): ``[R @ diag(voxel_size), t]`` with ``R`` the polar factor of
    ``A``'s 3x3 with the voxel sizes divided out (:func:`polar_rotation`: mirrored when ``A``
    is) and ``t`` such that the centre voxel ``(n - 1) / 2`` goes where ``A`` puts it."""
    A = _m44(A)
    vox = _vox3(voxel_size)
    H = np.eye(4)
    H[:3, :3] = polar_rotation(A[:3, :3] / vox) * vox
    c = _centre(shape)
    H[:3, 3] = A[:3, :3] @ c + A[:3, 3] - H[:3, :3] @ c
    return H


def _hdr_get(hdr, name):
    """A header's field (io/nifti.py: a MatStruct; a dict too); None when absent or empty."""
    if hdr is None or isinstance(hdr, (str, bytes)):
        return None
    try:
        value = hdr.get(name) if hasattr(hdr, "get") else getattr(hdr, name, None)
    except Exception:  # noqa: BLE001  (an odd header: as if the field were absent)
        return None
    return None if value is None or is_empty(value) else value


def _hdr_code(hdr, name) -> float:
    value = _hdr_get(hdr, name)
    try:
        return 0.0 if value is None else float(np.ravel(value)[0])
    except (TypeError, ValueError):
        return 0.0


def _voxel_size(value, hdr) -> np.ndarray:
    """A volume's voxel sizes: the state's (``volume_voxel_size`` / ``inplane_voxel_size``),
    else the header's ``pixdim(2:4)``, else 1 mm."""
    for candidate in (value, None if _hdr_get(hdr, "pixdim") is None
                      else np.ravel(_hdr_get(hdr, "pixdim"))[1:4]):
        if candidate is None or is_empty(candidate):
            continue
        try:
            return _vox3(candidate)
        except ValueError:
            continue
    return np.ones(3)


def destination_frame(hdr, voxel_size, shape) -> np.ndarray:
    """``G_d``: 0-based destination voxels -> mm. The header's ``qform44`` as it is when
    ``qform_code > 0``; else its ``sform44`` when ``sform_code > 0``, made a rotation with the
    true voxel sizes (:func:`nearest_rigid_pose`: a temporary file's header can hold nothing
    else); else -- no header, or neither code set -- ``diag(voxel_size)``."""
    q = _hdr_get(hdr, "qform44")
    if q is not None and _hdr_code(hdr, "qform_code") > 0:
        return _m44(q)
    s = _hdr_get(hdr, "sform44")
    if s is not None and _hdr_code(hdr, "sform_code") > 0:
        return nearest_rigid_pose(s, voxel_size, shape)
    vox = _vox3(voxel_size)
    return np.diag([vox[0], vox[1], vox[2], 1.0])


def alignment_frames(state) -> SimpleNamespace:
    """The frames of a run on ``state`` (module docstring): ``shape_s`` / ``shape_d`` and
    ``vox_s`` / ``vox_d`` (the two volumes' sizes and voxel sizes), ``G_d``, ``X0`` (the
    alignment in force, ``gui_xform @ xform``), ``A = G_d @ X0``, ``H`` (the source's
    temporary frame: :func:`nearest_rigid_pose` of ``A``), ``misfit`` (mm: the largest distance
    between ``H`` and ``A`` at the source's corners) and ``rigid`` (``misfit <=``
    :data:`RIGID_TOLERANCE_MM`)."""
    source, destination = np.asarray(state.inplanes), np.asarray(state.volume)
    if source.ndim != 3 or destination.ndim != 3:
        raise ValueError(f"externalAlignment: the source ({source.ndim}-D) and the destination "
                         f"({destination.ndim}-D) must be 3-D volumes")
    f = SimpleNamespace()
    f.shape_s, f.shape_d = tuple(source.shape), tuple(destination.shape)
    f.vox_s = _voxel_size(state.inplane_voxel_size, state.inplane_hdr)
    f.vox_d = _voxel_size(state.volume_voxel_size, state.volume_hdr)
    f.G_d = destination_frame(state.volume_hdr, f.vox_d, f.shape_d)
    f.X0 = _m44(state.gui_xform) @ _m44(state.xform)
    if not np.all(np.isfinite(f.X0)) or abs(np.linalg.det(f.X0[:3, :3])) < 1e-12:
        raise ValueError("externalAlignment: the current alignment (guiXform * xform) cannot be "
                         "inverted")
    f.A = f.G_d @ f.X0
    f.H = nearest_rigid_pose(f.A, f.vox_s, f.shape_s)
    f.misfit = corner_displacement(f.H, f.A, f.shape_s)
    f.rigid = f.misfit <= RIGID_TOLERANCE_MM
    return f


def nearest_cardinal(R) -> np.ndarray:
    """The signed permutation matrix nearest to the orthogonal 3x3 ``R``: of the 24 with
    ``R``'s handedness (rotations by multiples of 90 degrees; with a mirror when ``det R <
    0``) the one with the largest ``trace(P' R)``."""
    R = np.asarray(R, dtype=float).reshape(3, 3)
    handed = 1.0 if np.linalg.det(R) >= 0 else -1.0
    best, score = None, -np.inf
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            P = np.zeros((3, 3))
            for col in range(3):
                P[perm[col], col] = signs[col]
            if np.linalg.det(P) * handed < 0:
                continue
            s = float(np.sum(P * R))
            if s > score:
                best, score = P, s
    return best


def cardinal_frame(H, voxel_size, shape) -> np.ndarray:
    """``H0``: the cardinal frame (each voxel axis along a world axis, :func:`nearest_cardinal`,
    times the voxel sizes) nearest to the frame ``H`` of a volume of ``shape``, its centre voxel
    where ``H`` puts it. AFNI's programs get the source with this header."""
    H = _m44(H)
    vox = _vox3(voxel_size)
    H0 = np.eye(4)
    H0[:3, :3] = nearest_cardinal(polar_rotation(H[:3, :3] / vox)) * vox
    c = _centre(shape)
    H0[:3, 3] = H[:3, :3] @ c + H[:3, 3] - H0[:3, :3] @ c
    return H0


def _axes(M):
    """A frame's 3x3 as (direction cosines, column lengths)."""
    A = _m44(M)[:3, :3]
    n = np.sqrt((A * A).sum(axis=0))
    return A / n, n


def is_cardinal(M, tol=CARDINAL_TOLERANCE) -> bool:
    """Whether the frame ``M``'s voxel axes run along the world's axes, each direction cosine
    within ``tol`` of 0 or +-1."""
    D, _n = _axes(M)
    P = np.round(D)
    return bool(np.abs(D - P).max() <= tol and abs(abs(np.linalg.det(P)) - 1) < 1e-9)


def snap_cardinal(M, shape) -> np.ndarray:
    """The frame ``M`` (cardinal to :data:`CARDINAL_TOLERANCE`) with its axes exactly along the
    world's, the columns' lengths kept and the centre voxel of a volume of ``shape`` where
    ``M`` puts it."""
    M = _m44(M)
    D, n = _axes(M)
    out = np.eye(4)
    out[:3, :3] = np.round(D) * n
    c = _centre(shape)
    out[:3, 3] = M[:3, :3] @ c + M[:3, 3] - out[:3, :3] @ c
    return out


def cardinal_grid(M, shape, box=None):
    """The cardinal grid a volume of ``shape`` with the oblique frame ``M`` is resampled onto:
    ``(frame, shape)`` -- the axes nearest to ``M``'s (:func:`nearest_cardinal`) with ``M``'s
    own voxel sizes, covering the bounding box of the volume's 8 corner voxels. ``box``: ``(lo,
    hi)``, two world points; the grid then covers only the part of that bounding box inside
    ``box`` (all of it when the two do not meet)."""
    M = _m44(M)
    D, n = _axes(M)
    P = nearest_cardinal(polar_rotation(D))
    corners = (M @ _corners(shape))[:3]
    lo, hi = corners.min(axis=1), corners.max(axis=1)
    if box is not None:
        blo = np.maximum(lo, np.asarray(box[0], dtype=float))
        bhi = np.minimum(hi, np.asarray(box[1], dtype=float))
        if np.all(bhi > blo):
            lo, hi = blo, bhi
    frame = np.eye(4)
    frame[:3, :3] = P * n
    size = [1, 1, 1]
    for j in range(3):                      # the grid's axis j runs along the world's axis k
        k = int(np.argmax(np.abs(P[:, j])))
        size[j] = int(np.ceil((hi[k] - lo[k]) / n[j] - 1e-6)) + 1
        frame[k, 3] = lo[k] if P[k, j] > 0 else hi[k]
    return frame, tuple(size)


def resample_volume(volume, frame, grid_frame, grid_shape) -> np.ndarray:
    """``volume`` (its voxels -> mm: ``frame``) resampled trilinearly onto the grid
    ``grid_frame`` / ``grid_shape`` (float32; 0 beyond the volume; a NaN or Inf voxel counts as
    0): ``out[v] = volume(inv(frame) @ grid_frame @ v)``, align/numerics.py interp_volume a
    few million points at a time."""
    vol = np.asarray(volume)
    if vol.dtype.kind == "f" and not np.all(np.isfinite(vol)):
        vol = np.nan_to_num(vol, nan=0.0, posinf=0.0, neginf=0.0)
    X = np.linalg.solve(_m44(frame), _m44(grid_frame))
    n1, n2, n3 = (int(s) for s in grid_shape)
    out = np.empty((n1, n2, n3), dtype=np.float32)
    step = max(1, 4_000_000 // max(1, n1 * n2))
    for z0 in range(0, n3, step):
        z1 = min(z0 + step, n3)
        shift = np.eye(4)
        shift[2, 3] = z0
        out[:, :, z0:z1] = nm.interp_volume(vol, X @ shift, (n1, n2, z1 - z0), 0.0)
    return out


def xform_from_world(T, src_frame, dst_frame, file_to_dst=None) -> np.ndarray:
    """The xform (0-based source voxels -> 0-based destination voxels) of a transformation ``T``
    between the mm of two files: ``inv(dst_frame) @ T @ src_frame``, the two frames as the files
    hold them. ``file_to_dst``: the 4x4 from the destination *file's* voxels to the
    destination's own (a destination written resampled: AFNI), applied last."""
    X = np.linalg.solve(_m44(dst_frame), _m44(T) @ _m44(src_frame))
    return X if file_to_dst is None else _m44(file_to_dst) @ X


# ==============================================================================================
# the programs' conventions
# ==============================================================================================
def fsl_frame(frame, voxel_size, shape) -> np.ndarray:
    """0-based voxels -> FLIRT's own mm for a file with the header ``frame``, the voxel sizes
    ``voxel_size`` (its pixdim) and ``shape``: the index times the voxel size, the first axis
    counted from its other end (``i -> Nx - 1 - i``) when ``det(frame[:3, :3]) > 0`` (FSL's
    "neurological" storage)."""
    vox = _vox3(voxel_size)
    F = np.diag([vox[0], vox[1], vox[2], 1.0])
    if np.linalg.det(_m44(frame)[:3, :3]) > 0:
        F[0, 0] = -vox[0]
        F[0, 3] = vox[0] * (float(np.ravel(shape)[0]) - 1)
    return F


def flirt_init_matrix(X0, src_fsl, dst_fsl) -> np.ndarray:
    """FLIRT's ``-init`` matrix for the xform ``X0`` (source voxels -> destination voxels):
    ``dst_fsl @ X0 @ inv(src_fsl)``, the two files' :func:`fsl_frame`."""
    return _m44(dst_fsl) @ _m44(X0) @ np.linalg.inv(_m44(src_fsl))


def flirt_to_xform(M, src_fsl, dst_fsl) -> np.ndarray:
    """The xform of FLIRT's ``-omat`` matrix ``M`` (``flirt -in source -ref destination``: the
    source's FLIRT mm -> the destination's): ``inv(dst_fsl) @ M @ src_fsl``."""
    return np.linalg.solve(_m44(dst_fsl), _m44(M) @ _m44(src_fsl))


def afni_to_world(M) -> np.ndarray:
    """An AFNI matrix (``3dAllineate -1Dmatrix_save``, align_epi_anat.py's ``_mat.aff12.1D``;
    DICOM = LPS mm) in the files' RAS mm: ``L @ M @ L``. With AFNI's base = mrAlign's source and
    AFNI's source = mrAlign's destination it is the ``T`` of :func:`xform_from_world`: source mm
    -> destination mm."""
    return LPS @ _m44(M) @ LPS


def itk_to_world(A, t, c) -> np.ndarray:
    """An ITK affine transform (antsRegistration's ``0GenericAffine.mat``: the 3x3 ``A``, the
    translation ``t``, the centre ``c``; LPS mm) as the ``T`` of :func:`xform_from_world`. ITK's
    transform takes the *fixed* image's points to the moving image's, ``p_moving = A @ (p_fixed
    - c) + c + t``; with the destination fixed and the source moving, source mm -> destination
    mm in RAS is ``L @ inv(F) @ L``, ``F = [A, c + t - A @ c]``."""
    A = np.asarray(A, dtype=float).reshape(3, 3)
    t = np.asarray(t, dtype=float).ravel()[:3]
    c = np.asarray(c, dtype=float).ravel()[:3]
    F = np.eye(4)
    F[:3, :3] = A
    F[:3, 3] = c + t - A @ c
    return LPS @ np.linalg.inv(F) @ LPS


def lta_geometry_frame(geometry) -> np.ndarray:
    """0-based voxels -> scanner RAS mm of an LTA's volume geometry (:func:`read_lta`):
    ``[Mdc * voxelsize, cras - Mdc * voxelsize @ (volume / 2)]``, ``Mdc``'s columns xras, yras,
    zras (FreeSurfer's vox2ras)."""
    size = np.asarray(geometry["voxelsize"], dtype=float)
    M = np.eye(4)
    M[:3, :3] = np.column_stack([geometry["xras"], geometry["yras"], geometry["zras"]]) * size
    M[:3, 3] = (np.asarray(geometry["cras"], dtype=float)
                - M[:3, :3] @ (np.asarray(geometry["volume"], dtype=float) / 2))
    return M


def lta_to_xform(lta, G_d, src_frame=None, orig_frame=None) -> np.ndarray:
    """The xform of bbregister's LTA (:func:`read_lta`) for a destination with the frame
    ``G_d`` in the subject's scanner mm. Type 0 (LINEAR_VOX_TO_VOX): the matrix takes the source
    file's voxels to ``orig.mgz``'s, so ``inv(G_d) @ V @ M`` with ``V`` orig.mgz's voxels ->
    scanner mm (the LTA's own destination geometry; without one, ``orig_frame``). Type 1
    (LINEAR_RAS_TO_RAS): the matrix takes the source's scanner mm to the subject's, so ``inv(G_d)
    @ M @ S`` with ``S`` the source file's frame -- ``src_frame``, the frame the file was written
    with, when it is given (a matrix between mm does not depend on how the LTA describes the
    volume), else the LTA's source geometry. Other types raise ValueError."""
    M = _m44(lta["matrix"])
    if lta["type"] == 0:
        V = lta_geometry_frame(lta["dst"]) if lta.get("dst") else orig_frame
        if V is None:
            raise ValueError("the LTA has no destination geometry, and no frame of orig.mgz was "
                             "given")
        return np.linalg.solve(_m44(G_d), _m44(V) @ M)
    if lta["type"] == 1:
        S = src_frame if src_frame is not None else (
            lta_geometry_frame(lta["src"]) if lta.get("src") else None)
        if S is None:
            raise ValueError("the LTA has no source geometry, and no source frame was given")
        return np.linalg.solve(_m44(G_d), M @ _m44(S))
    raise ValueError(f"an LTA of type {lta['type']} (0, LINEAR_VOX_TO_VOX, and 1, "
                     "LINEAR_RAS_TO_RAS, are read)")


# ==============================================================================================
# the files
# ==============================================================================================
def read_flirt_matrix(path) -> np.ndarray:
    """A FLIRT matrix file (``-omat``, ``-init``): 16 numbers, 4 rows of 4."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        words = f.read().split()
    try:
        values = [float(w) for w in words]
    except ValueError:
        raise ValueError(f"{path}: not a FLIRT matrix (it holds text that is not a number)") \
            from None
    if len(values) != 16:
        raise ValueError(f"{path}: {len(values)} numbers (a FLIRT matrix has 16)")
    return np.array(values).reshape(4, 4)


def _write_flirt_matrix(path, M) -> None:
    with open(path, "w", encoding="ascii") as f:
        for row in _m44(M):
            f.write("  ".join(f"{v:.12g}" for v in row) + "\n")


def read_aff12(path) -> np.ndarray:
    """An AFNI ``.aff12.1D`` file's first matrix as a 4x4: 12 numbers on one line, the three
    rows of ``[R t]`` one after the other; lines (or line ends) after ``#`` are comments."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            text = line.split("#", 1)[0].strip()
            if not text:
                continue
            try:
                values = [float(w) for w in text.split()]
            except ValueError:
                raise ValueError(f"{path}: not an aff12.1D matrix (it holds text that is not a "
                                 "number)") from None
            if len(values) != 12:
                raise ValueError(f"{path}: {len(values)} numbers on its first line (an aff12.1D "
                                 "matrix has 12)")
            M = np.eye(4)
            M[:3, :] = np.array(values).reshape(3, 4)
            return M
    raise ValueError(f"{path}: no matrix in the file")


_LTA_GEOMETRY = ("volume", "voxelsize", "xras", "yras", "zras", "cras")


def read_lta(path) -> dict:
    """A FreeSurfer ``.lta`` file's first transform: ``{'type': int, 'matrix': 4x4, 'src':
    geometry or None, 'dst': geometry or None, 'subject': str or None}``. ``#`` starts a comment
    anywhere on a line (``type      = 0 # LINEAR_VOX_TO_VOX``). A geometry -- the 'src volume
    info' / 'dst volume info' block, when its ``valid`` is 1 -- holds ``volume`` (the three
    sizes), ``voxelsize``, ``xras``, ``yras``, ``zras`` and ``cras`` as arrays
    (:func:`lta_geometry_frame`)."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = [ln.split("#", 1)[0].strip() for ln in f.read().splitlines()]
    lines = [ln for ln in lines if ln]
    out = {"type": None, "matrix": None, "src": None, "dst": None, "subject": None}
    i = 0
    while i < len(lines):
        ln = lines[i]
        i += 1
        m = re.match(r"^type\s*=\s*(-?\d+)\s*$", ln)
        if m:
            out["type"] = int(m.group(1))
            continue
        if out["matrix"] is None and re.match(r"^\d+\s+4\s+4$", ln):
            try:
                rows = [[float(w) for w in lines[i + r].split()] for r in range(4)]
            except (IndexError, ValueError):
                raise ValueError(f"{path}: the LTA's matrix is not 4 rows of 4 numbers") from None
            if any(len(r) != 4 for r in rows):
                raise ValueError(f"{path}: the LTA's matrix is not 4 rows of 4 numbers")
            out["matrix"] = np.array(rows)
            i += 4
            continue
        m = re.match(r"^(src|dst) volume info$", ln)
        if m:
            block = {}
            while i < len(lines) and "=" in lines[i]:
                name, _eq, value = lines[i].partition("=")
                block[name.strip()] = value.strip()
                i += 1
            if block.get("valid", "0").split()[:1] == ["1"]:
                try:
                    out[m.group(1)] = {k: np.array([float(w) for w in block[k].split()])
                                       for k in _LTA_GEOMETRY}
                except (KeyError, ValueError):
                    raise ValueError(f"{path}: the LTA's {m.group(1)} volume info is "
                                     "incomplete") from None
                if any(v.size != 3 for v in out[m.group(1)].values()):
                    raise ValueError(f"{path}: the LTA's {m.group(1)} volume info is incomplete")
            continue
        m = re.match(r"^subject\s+(\S+)$", ln)
        if m:
            out["subject"] = m.group(1)
    if out["type"] is None or out["matrix"] is None:
        raise ValueError(f"{path}: not an LTA file (no 'type' line or no matrix)")
    return out


_V4_PRECISION = {0: "f8", 1: "f4", 2: "i4", 3: "i2", 4: "u2", 5: "u1"}


def read_mat_v4(path) -> dict:
    """The variables of a MATLAB Level-4 MAT-file (what ITK writes a transform's ``.mat`` as):
    name -> 2-D float array. Each variable is five int32 -- ``type``, ``mrows``, ``ncols``,
    ``imagf``, ``namlen`` --, the name with its closing NUL, and ``mrows * ncols`` numbers column
    by column (an imaginary part, when ``imagf`` is set, is skipped). ``type = M*1000 + O*100 +
    P*10 + T``: ``M`` 0 little-endian, 1 big-endian (the others -- VAX, Cray -- are refused);
    ``P`` 0 double, 1 single, 2 int32, 3 int16, 4 uint16, 5 uint8; ``T`` the matrix type (read
    as numbers whatever it is). A file that is something else (a Level-5 MAT-file, a text
    transform) raises ValueError."""
    with open(path, "rb") as f:
        data = f.read()
    out = {}
    pos = 0
    while pos < len(data):
        if len(data) - pos < 20:
            raise ValueError(f"{path}: a MATLAB Level-4 MAT-file cut short ({len(data) - pos} "
                             "bytes after its last variable)")
        order = "<"
        head = struct.unpack_from("<5i", data, pos)
        if not 0 <= head[0] < 5000:
            order = ">"
            head = struct.unpack_from(">5i", data, pos)
        mopt, mrows, ncols, imagf, namlen = head
        machine, rest = divmod(mopt, 1000)
        zero, rest = divmod(rest, 100)
        precision, _matrix_type = divmod(rest, 10)
        if (not 0 <= mopt < 5000 or machine > 1 or zero != 0 or precision not in _V4_PRECISION
                or mrows < 0 or ncols < 0 or not 0 < namlen <= 4096
                or (machine == 1) != (order == ">")):
            what = " (it is a Level-5 MAT-file)" if data[:10] == b"MATLAB 5.0" else ""
            raise ValueError(f"{path}: not a MATLAB Level-4 MAT-file with IEEE numbers{what}")
        pos += 20
        name = data[pos:pos + namlen].split(b"\0", 1)[0].decode("latin-1")
        pos += namlen
        dtype = np.dtype(order + _V4_PRECISION[precision])
        count = mrows * ncols
        size = count * dtype.itemsize
        if pos + size * (2 if imagf else 1) > len(data):
            raise ValueError(f"{path}: a MATLAB Level-4 MAT-file cut short (the variable "
                             f"{name!r})")
        values = np.frombuffer(data, dtype=dtype, count=count, offset=pos)
        out[name] = values.astype(float).reshape((mrows, ncols), order="F")
        pos += size * (2 if imagf else 1)
    return out


_ITK_AFFINE = re.compile(r"^(AffineTransform|MatrixOffsetTransformBase)_(double|float)_3_3$")


def read_itk_affine(path):
    """``(A, t, c)`` of an ITK 3-D affine transform's ``.mat`` file (antsRegistration's
    ``<prefix>0GenericAffine.mat``): the variable ``AffineTransform_double_3_3`` (or
    ``_float_``; ``MatrixOffsetTransformBase_*_3_3`` too) holds 12 numbers -- the 3x3 ``A`` row
    by row, then ``t`` --, the variable ``fixed`` the centre ``c``. Anything else raises
    ValueError naming what the file holds."""
    variables = read_mat_v4(path)
    name = next((n for n in variables if _ITK_AFFINE.match(n)), None)
    if name is None or variables[name].size != 12 or "fixed" not in variables \
            or variables["fixed"].size != 3:
        held = ", ".join(f"{n} ({v.size} numbers)" for n, v in variables.items()) or "nothing"
        raise ValueError(f"{path}: no 3-D affine transform (a variable AffineTransform_double_3_3 "
                         f"of 12 numbers and a variable fixed of 3); the file holds: {held}")
    p = np.ravel(variables[name], order="F")
    return p[:9].reshape(3, 3), p[9:12].copy(), np.ravel(variables["fixed"], order="F").copy()


def write_volume(path, data, frame):
    """A temporary NIfTI file for a program: ``data`` as float32 with NaN and Inf as 0, the
    header's qform and sform both ``frame`` (0-based voxels -> mm; a rotation, mirrored or not,
    with the voxel sizes), both codes 1. Returns ``(frame, voxel_size)`` as the file holds them
    -- the float32 sform and pixdim read back, what the program sees and what the conversions
    use. A frame the header cannot hold (it scales or shears beyond rounding) raises
    ValueError."""
    frame = _m44(frame)
    out = np.array(data, dtype=np.float32)
    if out.ndim != 3:
        raise ValueError(f"externalAlignment: a {out.ndim}-D volume (3-D volumes are written)")
    if not np.all(np.isfinite(out)):
        np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    hdr = MatStruct()
    hdr.qform44 = frame
    hdr.sform44 = frame
    hdr.qform_code = 1.0
    hdr.sform_code = 1.0
    nifti_io.write_nifti(path, out, hdr, "float32")
    back = nifti_io.read_header(path)
    held = _m44(back.sform44)
    scale = max(1.0, float(np.abs(frame[:3, 3]).max()))
    for name in ("sform44", "qform44"):
        if not np.allclose(_m44(back[name]), frame, rtol=0, atol=1e-4 * scale):
            raise ValueError("externalAlignment: a NIfTI header cannot hold this frame (the "
                             f"{name[:5]} read back differs from the one written)")
    return held, _vox3(np.ravel(back.pixdim)[1:4])


# ==============================================================================================
# the command lines
# ==============================================================================================
def flirt_command(program, source, destination, omat, init, dof=6, cost="corratio",
                  search="none", extra=()) -> list:
    """``flirt -in source -ref destination -omat omat -init init -dof N -cost C -searchcost C``
    and the search: 'none' ``-nosearch`` (FLIRT refines the ``-init`` alignment), 'moderate'
    ``-searchrx -20 20 -searchry -20 20 -searchrz -20 20``, 'full' nothing (FLIRT's own +-90
    degrees). ``extra``: arguments added at the end."""
    argv = [program, "-in", source, "-ref", destination, "-omat", omat, "-init", init,
            "-dof", str(int(dof)), "-cost", cost, "-searchcost", cost]
    if search == "none":
        argv.append("-nosearch")
    elif search == "moderate":
        for axis in "xyz":
            argv += [f"-searchr{axis}", "-20", "20"]
    elif search != "full":
        raise ValueError(f"FSL FLIRT: search {search!r} ('none', 'moderate' or 'full')")
    return argv + list(extra)


_ALLINEATE_WARP = {6: "shift_rotate", 9: "shift_rotate_scale", 12: "affine_general"}
_ALLINEATE_SEARCH = {"small": ["-onepass"], "medium": ["-twopass"],
                     "large": ["-twopass", "-maxrot", "45", "-maxshf", "40"]}


def allineate_command(program, source, destination, matrix, dof=6, cost="lpa+ZZ",
                      search="small", extra=()) -> list:
    """``3dAllineate -base source -source destination -1Dmatrix_save matrix -warp W -cost C``
    (AFNI's base is mrAlign's source: module docstring) with ``-source_automask+4`` for the
    local-correlation costs (lpc, lpa and their + variants: align_epi_anat.py's own setting)
    and the search: 'small' ``-onepass``, 'medium' ``-twopass``, 'large' ``-twopass -maxrot 45
    -maxshf 40``. ``W``: shift_rotate (6), shift_rotate_scale (9), affine_general (12)."""
    argv = [program, "-base", source, "-source", destination, "-1Dmatrix_save", matrix,
            "-warp", _ALLINEATE_WARP[int(dof)], "-cost", cost]
    if cost.startswith(("lpc", "lpa")):
        argv.append("-source_automask+4")
    return argv + _ALLINEATE_SEARCH[search] + list(extra)


#: align_epi_anat.py's own 3dAllineate options (its -Allineate_opts default) with the 9
#: parameter warp instead of the affine one
_AEA_NINE = "-weight_frac 1.0 -maxrot 6 -maxshf 10 -warp srs -source_automask+4"
_AEA_SEARCH = {"small": [], "medium": ["-big_move"], "large": ["-large_move"]}


def align_epi_anat_command(python, script, source, destination, dof=6, cost="lpc+ZZ",
                           search="small", anat_has_skull=True, epi_strip="3dAutomask",
                           extra=()) -> list:
    """``python align_epi_anat.py -anat destination -epi source -epi_base 0 -volreg off -tshift
    off -deoblique off -suffix _al -anat_has_skull yes|no -epi_strip S -cost C`` and: 6 degrees
    of freedom ``-rigid_body``; 9 ``-Allineate_opts`` with the script's own options and ``-warp
    srs``; 12 nothing (the script's affine); the search 'small' nothing (the script's one pass,
    6 degrees and 10 mm), 'medium' ``-big_move`` (two passes), 'large' ``-large_move`` (two
    passes, 45 degrees and 40 mm; ``-giant_move`` without its centre-of-mass start, which would
    throw the current alignment's position away). The matrix is written as
    ``<destination's name>_al_mat.aff12.1D`` in the working directory."""
    argv = [python, script, "-anat", destination, "-epi", source, "-epi_base", "0",
            "-volreg", "off", "-tshift", "off", "-deoblique", "off", "-suffix", "_al",
            "-anat_has_skull", "yes" if anat_has_skull else "no", "-epi_strip", epi_strip,
            "-cost", cost]
    if int(dof) == 6:
        argv.append("-rigid_body")
    elif int(dof) == 9:
        argv += ["-Allineate_opts", _AEA_NINE]
    elif int(dof) != 12:
        raise ValueError(f"AFNI align_epi_anat.py: {dof} degrees of freedom (6, 9 or 12)")
    return argv + _AEA_SEARCH[search] + list(extra)


def bbregister_command(program, subject, subjects_dir, source, lta, tmp, dof=6, contrast="t2",
                       init="header", extra=()) -> list:
    """``bbregister --s subject --sd subjects_dir --mov source --init-header|--init-coreg
    --t1|--t2 --6|--9|--12 --lta lta --tmp tmp``. ``contrast`` is the *source's*: 't2' gray
    matter brighter than white (EPI / BOLD, T2), 't1' white brighter than gray."""
    if int(dof) not in (6, 9, 12) or contrast not in ("t1", "t2") or init not in ("header",
                                                                                 "coreg"):
        raise ValueError(f"FreeSurfer bbregister: dof {dof!r} (6, 9, 12), contrast {contrast!r} "
                         f"('t1', 't2') or init {init!r} ('header', 'coreg')")
    return [program, "--s", subject, "--sd", subjects_dir, "--mov", source, f"--init-{init}",
            f"--{contrast}", f"--{int(dof)}", "--lta", lta, "--tmp", tmp] + list(extra)


_ANTS_METRIC = {"MI": "MI[{f},{m},1,32,Regular,0.25]",
                "Mattes": "Mattes[{f},{m},1,32,Regular,0.25]",
                "CC": "CC[{f},{m},1,4,Regular,0.25]"}
_ANTS_SECOND_STAGE = {6: None, 7: "Similarity[0.1]", 12: "Affine[0.1]"}


def ants_command(program, source, destination, prefix, dof=6, cost="MI", extra=()) -> list:
    """``antsRegistration -d 3 --float 0 -o prefix -n Linear -w [0.005,0.995] -u 0 -z 1 -t
    Rigid[0.1] -m MI[destination,source,1,32,Regular,0.25] -c [1000x500x250x100,1e-6,10] -f
    8x4x2x1 -s 3x2x1x0vox`` -- the destination fixed, the source moving --, for 7 or 12 degrees
    of freedom a second stage (``Similarity[0.1]`` / ``Affine[0.1]``) with the same metric and
    levels, then ``-v 1``. ``cost``: 'MI', 'Mattes' (both mutual information, 32 bins) or 'CC'
    (cross-correlation, radius 4). With ``-z 1`` the stages are written as one transform,
    ``<prefix>0GenericAffine.mat``."""
    metric = _ANTS_METRIC[cost].format(f=destination, m=source)
    levels = ["-c", "[1000x500x250x100,1e-6,10]", "-f", "8x4x2x1", "-s", "3x2x1x0vox"]
    argv = [program, "-d", "3", "--float", "0", "-o", prefix, "-n", "Linear",
            "-w", "[0.005,0.995]", "-u", "0", "-z", "1", "-t", "Rigid[0.1]", "-m", metric] + levels
    second = _ANTS_SECOND_STAGE[int(dof)]
    if second is not None:
        argv += ["-t", second, "-m", metric] + levels
    return argv + ["-v", "1"] + list(extra)


# ==============================================================================================
# finding the programs
# ==============================================================================================
#: How each method's program is found (:func:`find_tool`): the package's name; mrPyTools' own
#: environment variable and the package's own; 'root' -- the folders tried are installations
#: whose ``bin`` holds the programs (FSLDIR, FREESURFER_HOME) -- or 'bin' -- they hold the
#: programs themselves --; the programs needed (the first is the one searched for) and those
#: taken along when they are there; the calls that show the programs run -- per program the
#: argument lists tried in turn until one ends with exit status 0 (an antsRegistration too old
#: for ``--version`` answers ``-h``) --; the standard folders, with their version-numbered
#: subfolders first when ``versions`` is set; and whether this Python's ``bin`` and the usual
#: conda folders are tried too.
TOOLS = {
    "ants": {
        "package": "ANTs", "variable": "MRPY_ANTS_BIN", "own": ("ANTSPATH",), "layout": "bin",
        "programs": ("antsRegistration",), "optional": (),
        "check": (("antsRegistration", ("--version",), ("-h",)),),
        "standard": ("/opt/ANTs/bin", "/usr/local/ANTs/bin", "~/ANTs/bin", "~/ants/bin",
                     "/Applications/ANTs/bin"),
        "versions": False, "python": True,
    },
    "afni": {
        "package": "AFNI", "variable": "MRPY_AFNI_BIN", "own": (), "layout": "bin",
        "programs": ("3dAllineate",), "optional": ("align_epi_anat.py",),
        "check": (("3dAllineate", ("-help",)),),
        "standard": ("/Applications/afni", "~/abin", "/usr/local/abin", "/opt/afni",
                     "/usr/lib/afni/bin"),
        "versions": False, "python": False,
    },
    "flirt": {
        "package": "FSL", "variable": "MRPY_FSLDIR", "own": ("FSLDIR",), "layout": "root",
        "programs": ("flirt",), "optional": (),
        "check": (("flirt", ("-version",)),),
        "standard": ("/Applications/fsl", "/usr/local/fsl", "/opt/fsl", "~/fsl",
                     "/usr/share/fsl"),
        "versions": True, "python": False,
    },
    "bbregister": {
        "package": "FreeSurfer", "variable": "MRPY_FREESURFER_HOME",
        "own": ("FREESURFER_HOME",), "layout": "root",
        "programs": ("bbregister", "mri_segreg"), "optional": (),
        "check": (("bbregister", ("--version",)), ("mri_segreg", ("--version",))),
        "standard": ("/Applications/freesurfer", "/usr/local/freesurfer", "/opt/freesurfer"),
        "versions": True, "python": False,
    },
}
#: the conda (and Homebrew) folders whose ``bin`` -- and ``envs/*/bin`` -- are tried for ANTs
_CONDA_ROOTS = ("~/miniforge3", "~/mambaforge", "~/miniconda3", "~/anaconda3", "/opt/miniconda3",
                "/opt/homebrew", "/usr/local")

_FOUND: dict = {}       # (method, the environment variables read) -> ExternalTool
_SEARCHED: dict = {}    # method -> the last search's installations that are there but do not run


class ExternalTool:
    """A program :func:`find_tool` found: ``method``; ``folder`` (FSL's and FreeSurfer's
    installation -- FSLDIR, FREESURFER_HOME --, AFNI's and ANTs' folder of programs);
    ``programs`` (name -> full path; AFNI's has 'align_epi_anat.py' when the script is there);
    ``version`` (a text); ``env`` (the environment variables its process gets on top of this
    process's) and ``path`` (the folders put first on its PATH); ``origin`` (where it was found:
    '$FSLDIR', 'the PATH', a standard folder)."""

    def __init__(self, method, folder, programs, version="", env=None, path=(), origin=""):
        self.method = method
        self.folder = folder
        self.programs = dict(programs)
        self.version = version
        self.env = dict(env or {})
        self.path = list(path)
        self.origin = origin

    def environment(self, extra=None) -> dict:
        """The environment of the program's process: this process's, then ``env``, ``path``
        first on the PATH, then ``extra``."""
        env = dict(os.environ)
        env.update(self.env)
        if self.path:
            rest = env.get("PATH", "")
            env["PATH"] = os.pathsep.join(self.path + ([rest] if rest else []))
        env.update(extra or {})
        return env

    def __repr__(self):
        return f"ExternalTool({self.method!r}, {self.folder!r}, version={self.version!r})"


def _tool_environment(method, folder):
    """``(env, path)`` of a method's program installed in ``folder``."""
    if method == "flirt":
        return {"FSLDIR": folder, "FSLOUTPUTTYPE": "NIFTI"}, []
    if method == "bbregister":
        # NO_FSFAST: bbregister sources FreeSurfer's set-up script (sources.csh ->
        # FreeSurferEnv.csh), which -- unless this is set -- creates ~/matlab/startup.m when the
        # user has none. bbregister does not need FS-FAST (checked with the real program).
        return ({"FREESURFER_HOME": folder, "FSFAST_HOME": os.path.join(folder, "fsfast"),
                 "MNI_DIR": os.path.join(folder, "mni"), "FSF_OUTPUT_FORMAT": "nii",
                 "NO_FSFAST": "1"},
                [os.path.join(folder, "bin")])
    if method == "afni":
        return {"AFNI_NIFTI_TYPE_WARN": "NO", "AFNI_DONT_LOGFILE": "YES"}, [folder]
    return {}, [folder]


def _first_line(text) -> str:
    for line in str(text).splitlines():
        if line.strip():
            return line.strip()
    return ""


def _file_line(path) -> str:
    """A small text file's first line ('' when it cannot be read)."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return _first_line(f.read(4096))
    except OSError:
        return ""


def _version_folders(base) -> list:
    """The version-numbered subfolders of ``base`` ('6.0.7.24', '8.2.0', 'v7.4'), the newest
    first -- compared number by number, so 6.0.10 is newer than 6.0.9."""
    try:
        names = os.listdir(base)
    except OSError:
        return []
    found = [n for n in names if re.match(r"^v?\d", n) and os.path.isdir(os.path.join(base, n))]
    return sorted(found, key=lambda n: [int(d) for d in re.findall(r"\d+", n)], reverse=True)


def _subfolders(base) -> list:
    try:
        return sorted(n for n in os.listdir(base) if os.path.isdir(os.path.join(base, n)))
    except OSError:
        return []


def tool_candidates(method) -> list:
    """The installations :func:`find_tool` tries for ``method``, in order, as ``(where from,
    folder)``: mrPyTools' variable, the package's own, the folder of the program on the PATH
    (for a 'root' package the installation above its ``bin``), for ANTs this Python's ``bin``
    and the conda folders (``bin`` and ``envs/*/bin``), then each standard folder -- its
    version-numbered subfolders first, newest first, where the package has them. ``~`` is the
    home folder; a folder is listed once."""
    cfg = TOOLS[_method_key(method)]
    main = cfg["programs"][0]
    out, seen = [], set()

    def add(origin, folder):
        if not folder:
            return
        folder = os.path.abspath(os.path.expanduser(str(folder)))
        if folder not in seen:
            seen.add(folder)
            out.append((origin, folder))

    for name in (cfg["variable"],) + tuple(cfg["own"]):
        add("$" + name, os.environ.get(name))
    on_path = shutil.which(main)
    if on_path:
        folder = os.path.dirname(os.path.abspath(on_path))
        if cfg["layout"] == "root":
            # (FSL also puts <FSLDIR>/share/fsl/bin on the PATH)
            shared = os.path.join("share", "fsl", "bin")
            folder = folder[:-len(shared)].rstrip(os.sep) if folder.endswith(os.sep + shared) \
                else os.path.dirname(folder)
        add("the PATH", folder)
    if cfg["python"]:
        for prefix in (sys.prefix, sys.base_prefix):
            add("this Python's folder", os.path.join(prefix, "bin"))
        for root in _CONDA_ROOTS:
            add(root, os.path.join(root, "bin"))
            envs = os.path.join(os.path.expanduser(root), "envs")
            for name in _subfolders(envs):
                add(root, os.path.join(envs, name, "bin"))
    for base in cfg["standard"]:
        if cfg["versions"]:
            for name in _version_folders(os.path.expanduser(base)):
                add(base, os.path.join(base, name))
        add(base, base)
    return out


def _try(argv, env):
    """Run a quick version / help call: ``(True, its output)`` when it ends with status 0 within
    :data:`CHECK_TIMEOUT`; else ``(False, why)`` -- the first line of what it printed and its
    exit status, or why it could not be started."""
    try:
        p = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, env=env, timeout=CHECK_TIMEOUT)
    except subprocess.TimeoutExpired:
        return False, f"no answer within {CHECK_TIMEOUT:g} s"
    except OSError as e:
        why = e.strerror or str(e)
        first = _file_line(argv[0]) if os.path.isfile(argv[0]) else ""
        if first.startswith("#!"):
            why += f" (it is a script for {first[2:].strip()!r}: is that installed?)"
        return False, why
    out = p.stdout.decode("utf-8", "replace")
    err = p.stderr.decode("utf-8", "replace")
    if p.returncode != 0:
        line = _first_line(err) or _first_line(out)
        return False, (line + " " if line else "") + f"(exit status {p.returncode})"
    return True, out if out.strip() else err


def _version_text(method, folder, output) -> str:
    """What the messages call the installation: the package's release where a file of it says
    so (FSL's etc/fslversion, AFNI's AFNI_version.txt, FreeSurfer's build-stamp.txt), with or
    else the first line the program printed."""
    first = _first_line(output)
    if method == "flirt":
        release = _file_line(os.path.join(folder, "etc", "fslversion"))
        return f"FSL {release} ({first})" if release else (first or "FSL")
    if method == "afni":
        release = _file_line(os.path.join(folder, "AFNI_version.txt"))
        return f"AFNI {release[5:] if release.startswith('AFNI_') else release}" if release \
            else "AFNI (version unknown)"
    if method == "bbregister":
        release = _file_line(os.path.join(folder, "build-stamp.txt"))
        return f"FreeSurfer {release}" if release else f"FreeSurfer ({first})"
    return first if first.lower().startswith("ants") else f"ANTs ({first})"


def _probe(method, folder):
    """Try the installation ``folder``: ``(ExternalTool, None)`` when its programs run; ``(None,
    why)`` when the program is there but something is missing or does not run; ``(None, None)``
    when the program is not there. A folder given one level off -- the ``bin`` itself for a
    'root' package, the folder above ``bin`` for a 'bin' package -- is taken as meant."""
    cfg = TOOLS[method]
    main = cfg["programs"][0]
    root = cfg["layout"] == "root"
    if not os.path.isfile(os.path.join(folder, "bin", main) if root
                          else os.path.join(folder, main)):
        if root and os.path.basename(folder) == "bin" and os.path.isfile(
                os.path.join(folder, main)):
            folder = os.path.dirname(folder)
        elif not root and os.path.isfile(os.path.join(folder, "bin", main)):
            folder = os.path.join(folder, "bin")
        else:
            return None, None
    bin_dir = os.path.join(folder, "bin") if root else folder
    programs = {}
    for name in cfg["programs"]:
        programs[name] = os.path.join(bin_dir, name)
        if not os.path.isfile(programs[name]):
            return None, f"{programs[main]} is there, but {name} is not beside it"
    for name in cfg["optional"]:
        if os.path.isfile(os.path.join(bin_dir, name)):
            programs[name] = os.path.join(bin_dir, name)
    env, path = _tool_environment(method, folder)
    tool = ExternalTool(method, folder, programs, "", env, path)
    output = None
    for name, *attempts in cfg["check"]:
        why = None
        for args in attempts:
            ok, text = _try([programs[name], *args], tool.environment())
            if ok:
                break
            why = text if why is None else why
        if not ok:
            return None, f"{programs[name]} is there but does not run: {why}"
        output = text if output is None else output
    tool.version = _version_text(method, folder, output or "")
    return tool, None


def _environment_key(method) -> tuple:
    cfg = TOOLS[method]
    names = (cfg["variable"],) + tuple(cfg["own"]) + ("PATH", "HOME")
    return (method,) + tuple(os.environ.get(n) for n in names)


def find_tool(method):
    """The program of ``method`` ('ants', 'afni', 'flirt', 'bbregister') as an
    :class:`ExternalTool`, or None when no installation's program runs: the first of
    :func:`tool_candidates` whose programs are there and answer their version / help call with
    status 0 (:data:`TOOLS`; each call may take :data:`CHECK_TIMEOUT` seconds). An installation
    that is there but does not run is passed over and remembered for
    :func:`tool_not_found_text`. A found program is remembered for the process, for as long as
    the environment variables the search reads keep their values and its file is there;
    :func:`clear_tool_cache` forgets."""
    key = _method_key(method)
    cache_key = _environment_key(key)
    tool = _FOUND.get(cache_key)
    if tool is not None:
        if all(os.path.isfile(p) for p in tool.programs.values()):
            return tool
        del _FOUND[cache_key]
    problems = []
    for origin, folder in tool_candidates(key):
        tool, problem = _probe(key, folder)
        if tool is not None:
            tool.origin = origin
            _FOUND[cache_key] = tool
            _SEARCHED[key] = problems
            return tool
        if problem:
            problems.append(problem)
    _SEARCHED[key] = problems
    return None


def clear_tool_cache() -> None:
    """Forget the programs :func:`find_tool` found: the next call searches again."""
    _FOUND.clear()
    _SEARCHED.clear()


def tool_not_found_text(method) -> str:
    """The warning for a program :func:`find_tool` did not find. What to do comes first (a
    status bar shows only a warning's beginning): the variable to set; then how to set it,
    where the search looked, and the installations that are there but do not run (the last
    search's)."""
    key = _method_key(method)
    cfg = TOOLS[key]
    main = cfg["programs"][0]
    variable = cfg["variable"]
    root = cfg["layout"] == "root"
    places = []
    for name in (variable,) + tuple(cfg["own"]):
        value = os.environ.get(name)
        places.append(f"${name} ({value})" if value else f"${name} (not set)")
    places.append("the PATH")
    if cfg["python"]:
        places.append("this Python's bin folder and the usual conda folders")
    for base in cfg["standard"]:
        places.append(base + (" and its version folders" if cfg["versions"] else ""))
    what = f"bin/{main}" if root else main
    text = (f"{_TAG} {METHODS[key]['label']}: {main} ({cfg['package']}) was not found -- set "
            f"{variable} to the folder that holds {what} and choose the menu item again. The "
            f"variable is set in the shell before starting (tcsh: setenv {variable} /its/folder; "
            f"bash, zsh: export {variable}=/its/folder) or in Python (os.environ['{variable}'] = "
            f"'/its/folder'). Looked for {what} in: {'; '.join(places)}.")
    for problem in _SEARCHED.get(key, []):
        text += f" {problem}."
    return text


def freesurfer_license(folder):
    """FreeSurfer's license file for the installation ``folder``: the file ``$FS_LICENSE``
    names, else ``<folder>/license.txt``, else ``<folder>/.license``; None when none is there
    (FreeSurfer's programs then refuse to run)."""
    named = os.environ.get("FS_LICENSE")
    for path in ([named] if named else []) + [os.path.join(folder, "license.txt"),
                                              os.path.join(folder, ".license")]:
        if os.path.isfile(os.path.expanduser(path)):
            return os.path.expanduser(path)
    return None


# ==============================================================================================
# the parameters
# ==============================================================================================
def guess_subject(state) -> str:
    """A modest guess of the destination's FreeSurfer subject folder: when the destination's
    file is in a folder named ``surfRelax`` (where mlrImportFreeSurfer writes the canonical
    volume) whose parent holds ``mri/orig.mgz``, that parent; else ''."""
    path = getattr(state, "volume_path", None)
    if not isinstance(path, str) or not path:
        return ""
    folder = os.path.dirname(os.path.abspath(path))
    if os.path.basename(folder) == "surfRelax":
        subject = os.path.dirname(folder)
        if os.path.isfile(os.path.join(subject, "mri", "orig.mgz")):
            return subject
    return ""


def default_params(state, method) -> dict:
    """The parameters of ``method`` with their defaults for ``state``, in the dialog's order:

    * ``dof`` -- 6 when Rigid-body alignment is on (``state.rigid_body_alignment``), else the
      method's smallest other choice (FLIRT and ANTs 7, AFNI and bbregister 9);
    * ``cost`` (FLIRT 'corratio'; ANTs 'MI'; AFNI 'lpc+ZZ' when Reverse Contrast is on
      (``state.reverse_contrast_alignment``), else 'lpa+ZZ') -- for bbregister ``contrast``, the
      source's: 't2' with Reverse Contrast, else 't1';
    * ``search`` (FLIRT 'none', AFNI 'small') -- for bbregister ``init`` ('header');
    * AFNI: ``program`` ('3dAllineate'), ``anatHasSkull`` (True) and ``epiStrip``
      ('3dAutomask') for align_epi_anat.py;
    * bbregister: ``subject`` (:func:`guess_subject`);
    * ``extraOptions`` ('') and ``keepFiles`` (False).

    The choices are in :data:`METHODS`."""
    key = _method_key(method)
    rigid = bool(getattr(state, "rigid_body_alignment", True))
    reverse = bool(getattr(state, "reverse_contrast_alignment", False))
    dof = 6 if rigid else min(d for d in METHODS[key]["dof"] if d > 6)
    if key == "flirt":
        out = {"dof": dof, "cost": "corratio", "search": "none"}
    elif key == "ants":
        out = {"dof": dof, "cost": "MI"}
    elif key == "afni":
        out = {"program": "3dAllineate", "dof": dof, "cost": "lpc+ZZ" if reverse else "lpa+ZZ",
               "search": "small", "anatHasSkull": True, "epiStrip": "3dAutomask"}
    else:
        out = {"subject": guess_subject(state), "contrast": "t2" if reverse else "t1",
               "dof": dof, "init": "header"}
    out["extraOptions"] = ""
    out["keepFiles"] = False
    return out


_UNDO = "Compute Alignment > Undo Last Alignment brings the previous alignment back"
_SAME_HEAD = "the choice for two images of the same head"
_HELP = {
    ("flirt", "dof"):
        f"Degrees of freedom of the alignment FLIRT computes (flirt -dof). 6: rigid body, "
        f"rotation and translation -- {_SAME_HEAD}. 7: rigid body and one scale factor. 9: a "
        "scale factor along each axis. 12: affine (shear too). With more than 6 FLIRT may "
        "stretch the source: for an image that is distorted or whose voxel sizes are wrong.",
    ("flirt", "cost"):
        "The measure FLIRT minimises (flirt -cost and -searchcost). corratio (correlation ratio, "
        "FLIRT's default) and mutualinfo / normmi (mutual information) work for two images of "
        "different contrast, such as an EPI and a T1-weighted anatomy; normcorr and leastsq only "
        "for two images of the same contrast.",
    ("flirt", "search"):
        "How far from the current alignment FLIRT looks. none: FLIRT refines the current "
        "alignment (flirt -nosearch), for a source already within a few mm and degrees of its "
        "place. moderate: FLIRT first tries rotations up to 20 degrees away (-searchrx, "
        "-searchry, -searchrz -20 20). full: up to 90 degrees, FLIRT's own default. A search can "
        f"end in a wrong alignment: look at the result ({_UNDO}). FLIRT's result is approximate "
        "in any case: in this port's tests it ended 2 to 3 mm, at the source's corners, from the "
        "true alignment.",
    ("ants", "dof"):
        f"Degrees of freedom (antsRegistration's transforms). 6: rigid body (Rigid) -- "
        f"{_SAME_HEAD}. 7: rigid body and one scale factor (a Similarity stage after the rigid "
        "one). 12: affine (an Affine stage after the rigid one).",
    ("ants", "cost"):
        "The measure antsRegistration optimises (-m). MI and Mattes: mutual information (32 "
        "bins), for two images of any contrast. CC: local cross-correlation (radius 4), for two "
        "images of the same contrast; slower.",
    ("afni", "program"):
        "The AFNI program that computes the alignment. 3dAllineate: the two volumes are aligned "
        "as they are (a few seconds; about a minute with a medium or large search). "
        "align_epi_anat.py: AFNI's script for an EPI (the source) and a T1-weighted anatomy (the "
        "destination) -- it removes the anatomy's skull and masks the EPI first, then runs "
        "3dAllineate itself (one to three minutes).",
    ("afni", "dof"):
        f"Degrees of freedom (3dAllineate -warp). 6: rigid body (shift_rotate) -- {_SAME_HEAD}. "
        "9: rigid body and a scale factor along each axis (shift_rotate_scale). 12: affine "
        "(affine_general).",
    ("afni", "cost"):
        "The measure 3dAllineate optimises (-cost). lpc+ZZ: only for a source whose contrast is "
        "the reverse of the destination's -- an EPI or T2-weighted source and a T1-weighted "
        "destination (AFNI's recommendation for them); with two images of the same contrast it "
        "ends far from the right alignment. lpa+ZZ: for two images of the same contrast. lpc "
        "and lpa: the same without the +ZZ refinements. nmi, hel, mi (mutual information, "
        "Hellinger) and crM (correlation ratio): any contrast. ls: least squares, the same "
        "contrast only.",
    ("afni", "search"):
        "How far from the current alignment AFNI looks. small: one pass, a refinement of the "
        "current alignment (3dAllineate -onepass; align_epi_anat.py's own default, at most 6 "
        "degrees and 10 mm). medium: a coarse pass first (3dAllineate -twopass; "
        "align_epi_anat.py -big_move). large: the coarse pass over rotations up to 45 degrees "
        "and shifts up to 40 mm (3dAllineate -twopass -maxrot 45 -maxshf 40; align_epi_anat.py "
        f"-large_move). A search can end in a wrong alignment: look at the result ({_UNDO}).",
    ("afni", "anatHasSkull"):
        "For align_epi_anat.py only (-anat_has_skull). Checked: the destination shows the whole "
        "head, and the script removes the skull first (3dSkullStrip, about a minute). "
        "Unchecked: the destination is already a brain without its skull.",
    ("afni", "epiStrip"):
        "For align_epi_anat.py only (-epi_strip): how the script masks the source. 3dAutomask: "
        "by intensity, safe for a source that covers only part of the brain. 3dSkullStrip: "
        "AFNI's skull stripping, for a whole-brain source. None: the source is used as it is.",
    ("bbregister", "subject"):
        "The FreeSurfer subject's folder (the one that holds mri, surf and label), as a full "
        "path. bbregister aligns the source to this subject's white-matter surfaces "
        "(surf/lh.white, surf/rh.white), so the destination must be an image of this subject in "
        "FreeSurfer's coordinates -- the volume the surfaces were made from, or one with the "
        "same header; the run checks it against mri/orig.mgz before it starts.",
    ("bbregister", "contrast"):
        "The SOURCE's contrast (bbregister --t2 or --t1). t2: gray matter brighter than white "
        "-- an EPI (BOLD) or a T2-weighted image. t1: white matter brighter than gray -- a "
        "T1-weighted inplane anatomy.",
    ("bbregister", "dof"):
        f"Degrees of freedom (bbregister --6, --9, --12). 6: rigid body -- {_SAME_HEAD}. 9: "
        "with a scale factor along each axis. 12: affine.",
    ("bbregister", "init"):
        "Where bbregister starts. header: from the current alignment (--init-header); "
        "bbregister only refines it -- from a centimetre or two away it works, from far away it "
        "stays wrong --, so bring the source close first (Compute Coarse Alignment, or by hand). "
        "coreg: FreeSurfer's own start (--init-coreg, the program mri_coreg), which does not use "
        "the current alignment and finds a source that is far off.",
    (None, "extraOptions"):
        "Options added at the end of the program's command line, written as in a terminal. "
        "Leave empty unless you know the program's options; the messages show the command line "
        "that was run.",
    (None, "keepFiles"):
        "Keep the temporary folder -- the volumes as the program got them, its output and its "
        "log -- instead of removing it at the end; a message says where it is.",
}


def _popup_entries(key, name, default) -> list:
    """A popup's entries, the default first: a choice's key, then what :data:`_CHOICE_TEXT` (or,
    for ``dof``, :data:`_DOF_TEXT`) adds in brackets."""
    texts = _DOF_TEXT if name == "dof" else _CHOICE_TEXT.get((key, name), {})
    ordered = [default] + [c for c in METHODS[key][name] if c != default]
    return [texts.get(c, str(c)) for c in ordered]


def params_info(state, method) -> list:
    """The dialog of ``method`` as mrParamsDialog rows (core/paramsinfo.py): one row per
    parameter of :func:`default_params`, in its order and under its name -- popups for the
    choices (the default first; an entry is the choice's key, some with an explanation in
    brackets: ``'6 (rigid body)'``), checkboxes for ``keepFiles`` and ``anatHasSkull``, text
    fields for ``extraOptions`` and ``subject`` --, each with its help text. What the dialog
    answers is what :class:`ExternalRun` takes as ``params``."""
    key = _method_key(method)
    rows = []
    for name, default in default_params(state, key).items():
        help_text = _HELP.get((key, name)) or _HELP[(None, name)]
        if name in METHODS[key]:
            rows.append([name, _popup_entries(key, name, default), help_text])
        elif isinstance(default, bool):
            rows.append([name, default, "type=checkbox", help_text])
        else:
            rows.append([name, default, "type=string", help_text])
    return rows


def _plain(value):
    """A dialog's value as a plain Python value: a one-element array or list is its element."""
    if isinstance(value, np.ndarray):
        return value.reshape(-1)[0].item() if value.size == 1 else value
    if isinstance(value, (list, tuple)) and len(value) == 1:
        return value[0]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _as_dof(value, choices, label) -> int:
    v = _plain(value)
    n = None
    if isinstance(v, str):
        m = re.match(r"^\s*(\d+)\b", v)
        n = int(m.group(1)) if m else None
    elif isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) == int(v):
        n = int(v)
    if n not in choices:
        raise ValueError(f"{label}: dof {value!r} (the degrees of freedom: "
                         f"{', '.join(str(c) for c in choices)})")
    return n


def _as_choice(value, choices, name, label) -> str:
    v = _plain(value)
    word = v.split()[0] if isinstance(v, str) and v.strip() else None
    if word is not None:
        for c in choices:
            if word == c:
                return c
        for c in choices:
            if word.lower() == c.lower():
                return c
    raise ValueError(f"{label}: {name} {value!r} (one of {', '.join(choices)})")


def _as_flag(value, name, label) -> bool:
    v = _plain(value)
    if isinstance(v, (bool, int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str) and v.strip().lower() in ("1", "true", "yes", "on"):
        return True
    if isinstance(v, str) and v.strip().lower() in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{label}: {name} {value!r} (True or False)")


def _as_text(value, name, label) -> str:
    v = _plain(value)
    if isinstance(v, str):
        return v.strip()
    if isinstance(v, os.PathLike):
        return os.fspath(v)
    raise ValueError(f"{label}: {name} {value!r} (a text)")


def check_params(state, method, params=None) -> dict:
    """The complete, checked parameters of a run: :func:`default_params` with the values of
    ``params`` -- a dict or a MatStruct, such as the dialog's answer (a popup's entry: its first
    word is the choice, ``'6 (rigid body)'`` is 6; a checkbox's 0 / 1) or a script's partial
    dict; None or an empty value leaves the default. Returns a dict with ``dof`` an int, the
    choices their keys of :data:`METHODS`, the checkboxes bools, the texts stripped. A name the
    method does not have, a value that is not one of the choices, or extra options that cannot
    be split as a command line (an unclosed quote) raise ValueError."""
    key = _method_key(method)
    info = METHODS[key]
    label = info["label"]
    out = default_params(state, key)
    if params is None:
        given = {}
    elif hasattr(params, "items"):
        given = {k: v for k, v in params.items() if k != "paramInfo"}
    else:
        raise ValueError(f"{label}: the parameters must be a dict (or the dialog's answer), not "
                         f"{type(params).__name__}")
    unknown = [repr(n) for n in given if n not in out]
    if unknown:
        raise ValueError(f"{label}: no parameter {', '.join(unknown)} (the parameters: "
                         f"{', '.join(out)})")
    for name, value in given.items():
        if value is None or (not isinstance(value, str) and is_empty(value)):
            continue
        if name == "dof":
            out[name] = _as_dof(value, info["dof"], label)
        elif name in info:
            out[name] = _as_choice(value, info[name], name, label)
        elif isinstance(out[name], bool):
            out[name] = _as_flag(value, name, label)
        else:
            out[name] = _as_text(value, name, label)
    try:
        shlex.split(out["extraOptions"])
    except ValueError as e:
        raise ValueError(f"{label}: extraOptions {out['extraOptions']!r} cannot be split into "
                         f"options ({e})") from None
    return out


# ==============================================================================================
# bbregister: the destination and the subject
# ==============================================================================================
def _load_subject(orig):
    """``(volume, vox2ras)`` of a FreeSurfer subject's ``mri/orig.mgz``."""
    from ..io.freesurfer import load_mgh
    mgh = load_mgh(orig)
    subject = np.asarray(mgh.vol)
    if subject.ndim == 4:
        subject = subject[..., 0]
    return subject, _m44(mgh.M)


def _overlap(subject, M, vol, G_d, points) -> float:
    """Pearson's r between the destination ``vol`` (frame ``G_d``) and the subject's volume
    (vox2ras ``M``) resampled at every ``step``-th destination voxel (:func:`subject_overlap`)."""
    step = max(1, int(np.ceil(max(vol.shape) / points)))
    size = [int(np.ceil(n / step)) for n in vol.shape]
    X = np.linalg.solve(M, _m44(G_d) @ np.diag([step, step, step, 1.0]))
    a = nm.interp_volume(subject, X, size)
    b = np.asarray(vol[::step, ::step, ::step], dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if int(ok.sum()) < 100:
        return float("nan")
    a = a[ok] - a[ok].mean()
    b = b[ok] - b[ok].mean()
    norm = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / norm) if norm > 0 else float("nan")


def subject_overlap(volume, G_d, orig, points=48) -> float:
    """How well the destination ``volume`` (frame ``G_d``) and a FreeSurfer subject's
    ``mri/orig.mgz`` (the file ``orig``) agree where their two headers put them: the subject's
    volume is resampled (trilinear) at every ``step``-th destination voxel -- ``step`` such
    that the longest axis gets about ``points`` of them -- and correlated with the destination
    there (Pearson's r over the points inside ``orig.mgz``; NaN when fewer than 100 are, or one
    of the two is constant). The same image in the same coordinates gives close to 1; another
    subject's, or a destination whose header is not in FreeSurfer's scanner coordinates, gives
    about 0."""
    subject, M = _load_subject(orig)
    return _overlap(subject, M, np.asarray(volume), G_d, points)


def subject_match(volume, G_d, orig, points=48):
    """``(r, r_moved, shift)``: :func:`subject_overlap`'s correlation where the two headers put
    the destination and the subject's ``mri/orig.mgz``; the best correlation with the
    destination placed :data:`SUBJECT_SHIFT_MM` further along one of the six directions of the
    mm axes; and that shift (a 3-vector of mm; None when none of the six gives a number). A
    correlation alone does not tell a header that is a centimetre off -- the same head still
    correlates at 0.6 to 0.85 there --, but then one of the six matches *better* than the
    headers' own position; for a destination that is in the subject's coordinates every one
    of them is worse."""
    subject, M = _load_subject(orig)
    vol = np.asarray(volume)
    r = _overlap(subject, M, vol, G_d, points)
    best, shift = float("nan"), None
    for axis in range(3):
        for sign in (1.0, -1.0):
            move = np.eye(4)
            move[axis, 3] = sign * SUBJECT_SHIFT_MM
            moved = _overlap(subject, M, vol, move @ _m44(G_d), points)
            if not np.isnan(moved) and (shift is None or moved > best):
                best, shift = moved, move[:3, 3].copy()
    return r, best, shift


# ==============================================================================================
# running a program
# ==============================================================================================
def _clock(seconds) -> str:
    """Elapsed seconds as m:ss."""
    s = max(0, int(seconds))
    return f"{s // 60}:{s % 60:02d}"


def _log_tail(path, lines=LOG_TAIL_LINES) -> str:
    """The last ``lines`` lines of a log file ('' when it cannot be read) -- without the log's
    own first line, the command (``$ ...``), when the log is that short."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            start = max(0, f.tell() - 200 * lines)
            f.seek(start)
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return ""
    found = text.splitlines()
    if start == 0 and found and found[0].startswith("$ "):
        found = found[1:]
    return "\n".join(found[-lines:])


#: what a line of a program's output that tells the cause of a failure usually holds
_ERROR_WORDS = re.compile(r"error|fatal|unrecogni[sz]ed|unknown|lacking|missing|cannot|can't|"
                          r"could not|not found|no such|invalid|illegal|failed|abort|exception|"
                          r"license|denied|not permitted|segmentation", re.IGNORECASE)
#: lines that hold such a word and say nothing (OpenMP's note about its temporary file)
_ERROR_NOISE = re.compile(r"^OMP: (Warning|Hint)")


def _log_errors(path, limit=6, width=240) -> str:
    """Up to ``limit`` lines of a log file that look like the cause of a failure -- they hold a
    word such as 'error', 'cannot', 'not found', 'invalid' (:data:`_ERROR_WORDS`) --, in their
    order, each cut to ``width`` characters; the log's first line (the command) is left out.
    '' when there is none or the file cannot be read. FLIRT, for one, says what is wrong first
    and then prints its whole usage: the log's last lines do not hold the cause."""
    try:
        with open(path, "rb") as f:
            text = f.read(2_000_000).decode("utf-8", "replace")
    except OSError:
        return ""
    found = []
    for line in text.splitlines()[1:]:
        line = line.strip()
        if (line and line not in found and _ERROR_WORDS.search(line)
                and not _ERROR_NOISE.match(line)):
            found.append(line if len(line) <= width else line[:width] + " ...")
            if len(found) == limit:
                break
    return "\n".join(found)


def _end_process(proc) -> None:
    """End a program that is still running, with everything it started: SIGTERM to its process
    group (the program was started as the leader of its own), :data:`KILL_GRACE_SECONDS` for the
    program to end, then SIGKILL to the group -- also when the program itself has ended by then,
    for what it started. Returns once the program has ended. A program that has already ended
    is left alone."""
    if proc.poll() is not None:
        return

    def send(sig):
        try:
            if hasattr(os, "killpg"):
                os.killpg(proc.pid, sig)
            elif sig == signal.SIGTERM:
                proc.terminate()
            else:
                proc.kill()
        except OSError:                 # (nothing left to signal)
            pass

    send(signal.SIGTERM)
    try:
        proc.wait(timeout=KILL_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        pass
    send(getattr(signal, "SIGKILL", signal.SIGTERM))
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def _implausible(xform, frames):
    """What is implausible about a computed ``xform``, as a phrase ('moves the source's centre
    by 312 mm'), or None: the centre moved by more than :data:`IMPLAUSIBLE_MM`; a scale factor
    outside :data:`PLAUSIBLE_SCALES`; the source mirrored (its handedness is not the start's:
    no program does that on purpose); or turned by more than :data:`IMPLAUSIBLE_DEGREES` from
    where it started."""
    c = np.append(_centre(frames.shape_s), 1.0)
    d = ((frames.G_d @ xform - frames.A) @ c)[:3]
    moved = float(np.sqrt((d * d).sum()))
    new = (frames.G_d @ xform)[:3, :3] / frames.vox_s
    old = frames.A[:3, :3] / frames.vox_s
    scales = np.linalg.svd(new, compute_uv=False)
    said = []
    if moved > IMPLAUSIBLE_MM:
        said.append(f"moves the source's centre by {moved:.0f} mm")
    if scales.min() < PLAUSIBLE_SCALES[0] or scales.max() > PLAUSIBLE_SCALES[1]:
        worst = scales.max() if scales.max() > PLAUSIBLE_SCALES[1] else scales.min()
        said.append(f"scales the source by a factor of {worst:.2f}")
    if np.linalg.det(new) * np.linalg.det(old) < 0:
        said.append("mirrors the source (its handedness is not the start's)")
    else:
        turn = polar_rotation(new) @ polar_rotation(old).T
        angle = float(np.degrees(np.arccos(np.clip((np.trace(turn) - 1) / 2, -1.0, 1.0))))
        if angle > IMPLAUSIBLE_DEGREES:
            said.append(f"turns the source by {angle:.0f} degrees")
    return " and ".join(said) or None


class ExternalRun:
    """An alignment computed by an external program, as a run that can be resumed: align/
    compute.py AlignmentRun's protocol (``step()`` returns the next event -- ``('question', key,
    text, choices, default)``, to be answered with ``answer(choice)`` before the next step;
    ``('progress', fraction, text)``, fraction None closing the wait bar; ``('message', 'warn' |
    'disp', text)``; ``('done', xform or None)`` --, ``close()`` abandons it; ``messages``,
    ``result``, ``finished``, ``last_question``), with its own ``title`` (the menu item, for an
    error's box) and ``question_titles`` (key -> the question's window title).

    ``method``: a key of :data:`METHODS`; ``params``: :func:`check_params` (the dialog's answer,
    a partial dict, None for the defaults). A method or a value that does not exist raises
    ValueError here, before anything runs. The steps, in order:

    * computeAlignment's three refusals, with its texts; the program not found
      (:func:`tool_not_found_text`); AFNI without the script asked for; for bbregister no
      subject, a folder that is not a complete subject (``mri/orig.mgz``, ``surf/lh.white``,
      ``surf/rh.white``) or no FreeSurfer license -- each a 'warn' message, then 'done' None;
    * a message naming the program found, its version and folder;
    * the frames (:func:`alignment_frames`) and the old xform and fields, for Undo; a message
      when a crop region is set (it is not used); when the current alignment is not a
      rigid-body transformation: the question 'not_rigid' for 6 degrees of freedom after an
      alignment computed with scaling (``state.xform_is_rigid_body`` False; 'Yes' goes on,
      anything else ends the run), a message otherwise;
    * bbregister: :func:`subject_overlap`; below :data:`SUBJECT_MIN_CORRELATION` the question
      'subject_mismatch' ('Yes' goes on), else a message with the correlation;
    * the stop flag cleared, then ``state.currently_computing_alignment`` set (in this order: a
      Stop Computing that arrives right then is kept); the wait bar at 0
      ('Writing the volumes for ...'); the temporary files written; a message when the
      destination was resampled for AFNI; the command line as a message, then the environment
      variables it runs with;
    * the program, the wait bar at 0.1 with its clock ('FSL FLIRT is running (0:12)', an event
      every :data:`POLL_SECONDS`); Stop Computing (``state.stop_computing_alignment``) ends
      it: the temporary folder removed, a 'disp' message, the wait bar closed, 'done' None --
      also a Stop pressed while the volumes are written (the program is not started) or
      while the result is read (the result is not kept);
    * the wait bar at 0.9, the result read, converted and checked: finite, last row 0 0 0 1,
      invertible, and for 6 degrees of freedom a rigid-body transformation within
      :data:`RESULT_RIGID_TOLERANCE_MM` -- else :class:`ExternalToolError`, as for a program
      that could not be started or ended with an error status (``step()`` raises it; the
      temporary folder is kept, ``run.folder``);
    * the computing flag cleared, the temporary folder removed (kept with ``keepFiles`` and for
      an implausible result), the wait bar closed; an implausible result (:func:`_implausible`)
      asks 'implausible' ('Yes' keeps it);
    * a message with the run time and how far the alignment moved (``run.seconds``,
      ``run.moved``: the largest displacement of the source's 8 corners, in the destination's
      mm), then the result kept as computeAlignment keeps its own -- ``old_xform`` and the old
      fields, the fields at 0, ``gui_xform`` recomputed, ``xform``, ``xform_is_rigid_body`` (6
      degrees of freedom or not), the corrected volumes cleared -- and
      ``state.request_refresh()``; 'done' with the new xform.

    Until the result is kept, at its very end, the state's alignment is untouched: a run that
    is stopped, declined, closed or fails leaves it exactly as it was (the two computing flags
    cleared)."""

    question_titles = QUESTION_TITLES

    def __init__(self, state, method, params=None):
        self.state = state
        self.method = _method_key(method)
        self.params = check_params(state, self.method, params)
        info = METHODS[self.method]
        self.label = info["label"]
        self.title = info["title"]
        #: what the messages and the wait bar call the program ('AFNI 3dAllineate')
        self.name = (f"{self.label} {self.params['program']}" if self.method == "afni"
                     else self.label)
        self.messages: list = []          # ('warn' | 'disp', text), in order
        self.commands: list = []          # the command lines run (argument lists)
        self.folder = None                # the temporary folder, when it was kept
        self.seconds = None               # the program's run time
        self.moved = None                 # mm between the old and the new alignment
        self.last_question = None         # (key, title, text, choices, default)
        self.result = None
        self.finished = False
        self._pending = None
        self._answer = _NO_ANSWER
        self._kept = None                 # the new alignment, once it is in the state
        self._subject = None              # bbregister: the subject's folder, checked
        self._gen = self._run()

    # -- protocol (align/compute.py AlignmentRun's) ------------------------------------------
    def step(self):
        """Run until the caller is needed; returns the next event. After 'done', every further
        call returns the same 'done' event. An error ends the run (it is raised again here)."""
        if self.finished:
            return ("done", self.result)
        send = None
        if self._pending is not None:
            if self._answer is _NO_ANSWER:
                raise RuntimeError("ExternalRun: answer() the question before the next step()")
            send, self._answer, self._pending = self._answer, _NO_ANSWER, None
        try:
            ev = self._gen.send(send)
        except StopIteration as stop:
            self.finished = True
            self.result = stop.value
            return ("done", self.result)
        except BaseException:
            self.finished = True
            if self._kept is not None:
                self.result = np.array(self._kept, dtype=float)
            raise
        if ev[0] == "question":
            self._pending = ev
        return ev

    def answer(self, choice) -> None:
        """The answer to the question the last step returned (one of its choices; '' or None
        for a question closed without an answer, which counts as 'No')."""
        if self._pending is None:
            raise RuntimeError("ExternalRun: no question is waiting for an answer")
        self._answer = "" if choice is None else choice

    def close(self) -> None:
        """Abandon the run (the window closed): a program that is running is ended with
        everything it started, the temporary folder removed (unless ``keepFiles``), the two
        computing flags cleared, the state's alignment as before the run."""
        if not self.finished:
            self._gen.close()
            self.finished = True
            if self._kept is not None:
                self.result = np.array(self._kept, dtype=float)

    # -- helpers -----------------------------------------------------------------------------
    def _message(self, kind, text):
        self.messages.append((kind, text))
        return ("message", kind, text)

    def _question(self, key, text):
        self.last_question = (key, QUESTION_TITLES[key], text, _YES_NO, "No")
        return ("question", key, text, _YES_NO, "No")

    def _refusal(self, tool):
        """Why the run cannot start although the program was found (a warning's text), or
        None. bbregister: the subject's folder, checked, is kept for the run."""
        p = self.params
        if self.method == "afni" and p["program"] not in tool.programs:
            return (f"{_TAG} AFNI's folder {tool.folder} has no {p['program']}: choose the "
                    "program 3dAllineate, or install a complete AFNI.")
        if self.method != "bbregister":
            return None
        if not p["subject"]:
            return (f"{_TAG} FreeSurfer bbregister aligns the source to a FreeSurfer subject's "
                    "surfaces: give the subject's folder (the one that holds mri, surf and "
                    "label) as the parameter 'subject'.")
        subject = os.path.normpath(os.path.abspath(os.path.expanduser(p["subject"])))
        if not os.path.isdir(subject):
            return f"{_TAG} FreeSurfer bbregister: the subject's folder {subject} does not exist."
        missing = [rel for rel in ("mri/orig.mgz", "surf/lh.white", "surf/rh.white")
                   if not os.path.isfile(os.path.join(subject, *rel.split("/")))]
        if missing:
            return (f"{_TAG} FreeSurfer bbregister: {subject} is not a complete FreeSurfer "
                    f"subject -- it has no {', '.join(missing)} (recon-all makes them).")
        if re.search(r"\s", subject):
            return (f"{_TAG} FreeSurfer bbregister: FreeSurfer's scripts cannot work with a "
                    f"folder whose path has a space in it ({subject}).")
        if freesurfer_license(tool.folder) is None:
            return (f"{_TAG} FreeSurfer bbregister: FreeSurfer's license file was not found (the "
                    f"file $FS_LICENSE names, {os.path.join(tool.folder, 'license.txt')} or "
                    f"{os.path.join(tool.folder, '.license')}), and FreeSurfer's programs do not "
                    "run without it. It is free: https://surfer.nmr.mgh.harvard.edu/registration"
                    ".html")
        self._subject = subject
        return None

    # -- the temporary files and the command, per program --------------------------------------
    def _prepare(self, tool, folder, fr):
        """Write the method's temporary files into ``folder`` and return its job: ``argv`` (the
        command, run in ``folder``: the files by their names there), ``env`` (environment
        variables on top of the tool's), ``notes`` (messages) and ``read()`` (the new xform from
        the program's result file)."""
        return getattr(self, "_prepare_" + self.method)(tool, folder, fr)

    def _extra(self) -> list:
        return shlex.split(self.params["extraOptions"])

    def _prepare_flirt(self, tool, folder, fr):
        st, p = self.state, self.params
        src_frame, src_vox = write_volume(os.path.join(folder, "source.nii"), st.inplanes, fr.H)
        dst_frame, dst_vox = write_volume(os.path.join(folder, "destination.nii"), st.volume,
                                          fr.G_d)
        src_fsl = fsl_frame(src_frame, src_vox, fr.shape_s)
        dst_fsl = fsl_frame(dst_frame, dst_vox, fr.shape_d)
        start = np.linalg.solve(dst_frame, src_frame)   # the alignment the two files stand for
        _write_flirt_matrix(os.path.join(folder, "init.mat"),
                            flirt_init_matrix(start, src_fsl, dst_fsl))
        argv = flirt_command(tool.programs["flirt"], "source.nii", "destination.nii", "out.mat",
                             "init.mat", p["dof"], p["cost"], p["search"], self._extra())

        def read():
            M = read_flirt_matrix(os.path.join(folder, "out.mat"))
            return flirt_to_xform(M, src_fsl, dst_fsl)
        return SimpleNamespace(argv=argv, env={}, notes=[], read=read)

    def _prepare_ants(self, tool, folder, fr):
        st, p = self.state, self.params
        src_frame, _ = write_volume(os.path.join(folder, "source.nii"), st.inplanes, fr.H)
        dst_frame, _ = write_volume(os.path.join(folder, "destination.nii"), st.volume, fr.G_d)
        argv = ants_command(tool.programs["antsRegistration"], "source.nii", "destination.nii",
                            "out_", p["dof"], p["cost"], self._extra())

        def read():
            A, t, c = read_itk_affine(os.path.join(folder, "out_0GenericAffine.mat"))
            return xform_from_world(itk_to_world(A, t, c), src_frame, dst_frame)
        return SimpleNamespace(argv=argv, env={}, notes=[], read=read)

    def _prepare_afni(self, tool, folder, fr):
        st, p = self.state, self.params
        script = p["program"] == "align_epi_anat.py"
        notes = []
        # the world of AFNI's two files: the source with its own voxels and a cardinal header
        H0 = cardinal_frame(fr.H, fr.vox_s, fr.shape_s)
        src_frame, _ = write_volume(os.path.join(folder, "source.nii"), st.inplanes, H0)
        Q = fr.H @ np.linalg.inv(H0)
        D = np.linalg.solve(Q, fr.G_d)          # the destination's frame in that world
        if is_cardinal(D):
            dst_frame, _ = write_volume(os.path.join(folder, "destination.nii"), st.volume,
                                        snap_cardinal(D, fr.shape_d))
            file_to_dst = None
        else:
            box = None
            if not script:                      # (the script strips the skull of a whole head)
                c = (H0 @ _corners(fr.shape_s))[:3]
                box = (c.min(axis=1) - AFNI_MARGIN_MM, c.max(axis=1) + AFNI_MARGIN_MM)
            grid, shape = cardinal_grid(D, fr.shape_d, box)
            dst_frame, _ = write_volume(os.path.join(folder, "destination.nii"),
                                        resample_volume(st.volume, D, grid, shape), grid)
            file_to_dst = np.linalg.solve(D, grid)
            notes.append(f"{_TAG} AFNI's programs do not use a rotation in a header: for the "
                         "program the destination was resampled (trilinear) onto a grid along "
                         f"the source's axes ({shape[0]} x {shape[1]} x {shape[2]} voxels). The "
                         "alignment computed applies to the destination itself.")
        extra = self._extra()
        if script:
            matrix = "destination_al_mat.aff12.1D"
            argv = align_epi_anat_command(sys.executable or "python3",
                                          tool.programs["align_epi_anat.py"], "source.nii",
                                          "destination.nii", p["dof"], p["cost"], p["search"],
                                          p["anatHasSkull"], p["epiStrip"], extra)
        else:
            matrix = "out.aff12.1D"
            argv = allineate_command(tool.programs["3dAllineate"], "source.nii",
                                     "destination.nii", matrix, p["dof"], p["cost"], p["search"],
                                     extra)

        def read():
            T = afni_to_world(read_aff12(os.path.join(folder, matrix)))
            return xform_from_world(T, src_frame, dst_frame, file_to_dst)
        return SimpleNamespace(argv=argv, env={}, notes=notes, read=read)

    def _prepare_bbregister(self, tool, folder, fr):
        st, p = self.state, self.params
        subject = self._subject
        src_frame, _ = write_volume(os.path.join(folder, "source.nii"), st.inplanes, fr.H)
        argv = bbregister_command(tool.programs["bbregister"], os.path.basename(subject),
                                  os.path.dirname(subject), "source.nii", "out.lta", "tmp",
                                  p["dof"], p["contrast"], p["init"], self._extra())

        def read():
            lta = read_lta(os.path.join(folder, "out.lta"))
            orig_frame = None
            if lta["type"] == 0 and not lta.get("dst"):
                from ..io.freesurfer import load_mgh
                orig = os.path.join(subject, "mri", "orig.mgz")
                orig_frame = _m44(load_mgh(orig, header_only=True).M)
            return lta_to_xform(lta, fr.G_d, src_frame, orig_frame)
        return SimpleNamespace(argv=argv, env={"SUBJECTS_DIR": os.path.dirname(subject)},
                               notes=[], read=read)

    # -- the program ---------------------------------------------------------------------------
    def _execute(self, job, tool, folder):
        """Run the job's command in ``folder`` (its own process group, no terminal input, its
        output added to ``log.txt``), yielding the wait bar's event every :data:`POLL_SECONDS`
        while it runs. Returns True when it ended with status 0, False when Stop Computing
        ended it; a program that cannot be started or ends with another status raises
        :class:`ExternalToolError`. However this is left -- the run closed, an error --, a
        program still running is ended (:func:`_end_process`)."""
        st, name = self.state, self.name
        log_path = os.path.join(folder, "log.txt")
        with open(log_path, "ab") as log:
            log.write(("$ " + _command_text(job.argv) + "\n").encode("utf-8", "replace"))
            log.flush()
            try:
                proc = subprocess.Popen(job.argv, stdin=subprocess.DEVNULL, stdout=log,
                                        stderr=subprocess.STDOUT, cwd=folder,
                                        env=tool.environment(job.env), start_new_session=True)
            except OSError as e:
                raise ExternalToolError(f"{_TAG} {name} could not be started ({e}). The "
                                        "alignment is unchanged.", job.argv, None, "",
                                        folder) from None
            started = time.monotonic()
            try:
                while proc.poll() is None:
                    if st.stop_computing_alignment:
                        return False
                    yield ("progress", _STAGE_RUN,
                           f"{name} is running ({_clock(time.monotonic() - started)})")
                    try:
                        proc.wait(timeout=POLL_SECONDS)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                _end_process(proc)
        if proc.returncode != 0:
            raise ExternalToolError(f"{_TAG} {name} ended with an error (exit status "
                                    f"{proc.returncode}). The alignment is unchanged.", job.argv,
                                    proc.returncode, _log_tail(log_path), folder,
                                    _log_errors(log_path))
        return True

    def _result(self, job, folder, fr):
        """The new xform read from the program's result and checked (the class's docstring);
        what cannot be read or used raises :class:`ExternalToolError`."""
        name = self.name
        log_path = os.path.join(folder, "log.txt")
        try:
            new = np.array(job.read(), dtype=float).reshape(4, 4)
        except (OSError, ValueError, KeyError, struct.error) as e:
            raise ExternalToolError(f"{_TAG} {name} ended without a result that can be read "
                                    f"({e}). The alignment is unchanged.", job.argv, 0,
                                    _log_tail(log_path), folder,
                                    _log_errors(log_path)) from None
        problem = None
        if not np.all(np.isfinite(new)):
            problem = "it holds NaN or Inf"
        elif np.abs(new[3] - np.array([0.0, 0.0, 0.0, 1.0])).max() > 1e-6:
            problem = "its last row is not 0 0 0 1"
        elif abs(np.linalg.det(new[:3, :3])) < 1e-9:
            problem = "it cannot be inverted"
        elif self.params["dof"] == 6:
            B = fr.G_d @ new
            off = corner_displacement(nearest_rigid_pose(B, fr.vox_s, fr.shape_s), B, fr.shape_s)
            if off > RESULT_RIGID_TOLERANCE_MM:
                problem = ("it is not a rigid-body transformation although 6 degrees of freedom "
                           f"were asked for (it scales or shears the source by up to {off:.2f} "
                           "mm at its corners; do the extra options ask for more?)")
        if problem is not None:
            raise ExternalToolError(f"{_TAG} The alignment {name} computed cannot be used: "
                                    f"{problem}. The alignment is unchanged.", job.argv, 0,
                                    _log_tail(log_path), folder, _log_errors(log_path))
        new[3] = [0.0, 0.0, 0.0, 1.0]
        return new

    # -- the run -------------------------------------------------------------------------------
    def _run(self):
        st = self.state
        key, p, name = self.method, self.params, self.name
        if st.currently_computing_alignment:
            yield self._message("warn", _ALREADY_COMPUTING)
            return None
        if is_empty(st.volume) or is_empty(st.inplanes):
            yield self._message("warn", _NO_VOLUMES)
            return None
        if is_empty(st.xform):
            yield self._message("warn", _NO_XFORM)
            return None
        tool = find_tool(key)
        if tool is None:
            yield self._message("warn", tool_not_found_text(key))
            return None
        refusal = self._refusal(tool)
        if refusal is not None:
            yield self._message("warn", refusal)
            return None
        yield self._message("disp", f"{_TAG} {name}: {tool.version}, found in {tool.folder} "
                                    f"({tool.origin}).")

        fr = alignment_frames(st)
        old_xform = np.array(st.xform, dtype=float)
        old_trans = st.gui.get_values("trans")
        old_rot = st.gui.get_values("rot")
        if not is_empty(st.crop):
            yield self._message("disp", f"{_TAG} The crop region is not used by {name}: the "
                                        "program gets the whole source and destination volumes.")
        if not fr.rigid:
            what = ("The current alignment is not a rigid-body transformation in mm: it scales or "
                    f"shears the source, by up to {fr.misfit:.2f} mm at its corners (as an "
                    "alignment with more than 6 parameters does -- and, when voxels are not "
                    "cubes, mrAlign's rotation fields and an alignment computed by MATLAB's "
                    "mrAlign).")
            if p["dof"] != 6:
                yield self._message("disp", f"{_TAG} {what} {name} starts from the nearest "
                                            "rigid-body alignment and estimates the scaling "
                                            "itself.")
            elif st.xform_is_rigid_body:
                # No alignment with scaling has been computed (computeAlignment's own flag): the
                # misfit is what the rotation fields leave, which turn the alignment in the
                # destination's voxels, or what a rigid-body estimation in voxels left (MATLAB's
                # mrAlign; here only with matlab=True). Nothing meant is lost: said, not asked.
                yield self._message("disp", f"{_TAG} {what} {name} starts from the nearest "
                                            "rigid-body alignment, and its result is a "
                                            "rigid-body alignment.")
            else:
                answer = yield self._question(
                    "not_rigid", f"{what} {name} starts from the nearest rigid-body alignment, "
                                 "and with 6 degrees of freedom its result is a rigid-body "
                                 "alignment too: that scaling or shear will be dropped. "
                                 "Continue?")
                if answer != "Yes":
                    return None
        if key == "bbregister":
            orig = os.path.join(self._subject, "mri", "orig.mgz")
            r, r_moved, shift = subject_match(st.volume, fr.G_d, orig)
            better = bool(shift is not None and not np.isnan(r)
                          and r_moved - r > SUBJECT_SHIFT_MARGIN)
            if r >= SUBJECT_MIN_CORRELATION and not better:
                yield self._message("disp", f"{_TAG} The destination matches the subject's "
                                            f"mri/orig.mgz where their headers put them "
                                            f"(correlation {r:.2f}).")
            else:
                if np.isnan(r):
                    found = "the two do not overlap"
                elif not better:
                    found = f"correlation {r:.2f}"
                else:
                    axis = int(np.argmax(np.abs(shift)))
                    found = (f"correlation {r:.2f}, but {r_moved:.2f} with the destination "
                             f"{SUBJECT_SHIFT_MM:g} mm further along "
                             f"{'+' if shift[axis] > 0 else '-'}{'xyz'[axis]}: its header seems "
                             "to be off")
                answer = yield self._question(
                    "subject_mismatch",
                    f"The destination does not match {orig} where the two headers put them "
                    f"({found}; the same image in the same coordinates gives close to 1). "
                    "bbregister aligns the source to this subject's surfaces: with a destination "
                    "of another subject, or one whose header is not in FreeSurfer's coordinates, "
                    "the alignment it computes is wrong for the destination. Run bbregister all "
                    "the same?")
                if answer != "Yes":
                    return None

        try:
            folder = tempfile.mkdtemp(prefix=f"mrAlign_{key}_")
        except OSError as e:
            raise ExternalToolError(f"{_TAG} {name}: no temporary folder could be made in "
                                    f"{tempfile.gettempdir()} ({e}). The alignment is "
                                    "unchanged.") from None
        keep = bool(p["keepFiles"])
        new_xform = strange = None
        failed = False
        # The stop flag is cleared BEFORE the run counts as computing: Stop Computing sets it
        # (from the window's thread) only while the run counts as computing, so one that arrives
        # right then is not cleared again. (computeAlignment's order is the other way round.)
        st.stop_computing_alignment = False
        st.currently_computing_alignment = True
        try:
            yield ("progress", _STAGE_WRITE, f"Writing the volumes for {name}...")
            job = self._prepare(tool, folder, fr)
            for note in job.notes:
                yield self._message("disp", note)
            self.commands.append(list(job.argv))
            yield self._message("disp", f"{_TAG} Command (run in {folder}): "
                                        f"{_command_text(job.argv)}")
            added = [f"{k}={v}" for k, v in {**tool.env, **job.env}.items()]
            if tool.path:
                added.append("PATH=" + os.pathsep.join(tool.path + ["$PATH"]))
            if added:
                yield self._message("disp", f"{_TAG} Its environment, on top of this process's: "
                                            f"{' '.join(added)}")
            if not st.stop_computing_alignment:
                started = time.monotonic()
                ended = yield from self._execute(job, tool, folder)
                self.seconds = time.monotonic() - started
                if ended and not st.stop_computing_alignment:
                    yield ("progress", _STAGE_READ, f"Reading the result of {name}...")
                    new_xform = self._result(job, folder, fr)
                    strange = _implausible(new_xform, fr)
        except ExternalToolError:
            failed = True               # (the error names the folder: it is kept)
            raise
        finally:
            # however the run leaves this -- the end, Stop, an error, close() --. A Stop
            # Computing pressed up to here counts, also one that arrived while the result was
            # read (the user was told 'Cancelling ...'): looked at before the flags are cleared.
            stopped = bool(st.stop_computing_alignment)
            st.currently_computing_alignment = False
            st.stop_computing_alignment = False
            if stopped:
                new_xform = strange = None
            keep = keep or failed or strange is not None
            if keep:
                self.folder = folder
            else:
                shutil.rmtree(folder, ignore_errors=True)

        kept_files = f" The temporary files were kept in {folder}" if keep else ""
        if new_xform is None:
            yield self._message("disp", f"{_TAG} {name} was stopped: the alignment is "
                                        f"unchanged.{kept_files}")
            yield ("progress", None, "")
            return None
        yield ("progress", None, "")
        self.moved = corner_displacement(fr.G_d @ new_xform, fr.A, fr.shape_s)
        if strange is not None:
            answer = yield self._question(
                "implausible", f"The alignment {name} computed {strange}. That is rarely right: "
                               "the program has probably failed (its files were kept in "
                               f"{folder}). Keep the computed alignment?")
            if answer != "Yes":
                yield self._message("disp", f"{_TAG} The alignment {name} computed was not kept: "
                                            f"the alignment is unchanged.{kept_files}")
                return None
        yield self._message("disp", f"{_TAG} {name} ran for {_clock(self.seconds)}. The new "
                                    f"alignment is at most {self.moved:.2f} mm away from the "
                                    "previous one (the largest displacement of the source's 8 "
                                    f"corners, in the destination's mm). {_UNDO}.{kept_files}")

        # The result kept as computeAlignment keeps its own (align/compute.py), nothing waiting
        # in between: Undo's values, the fields at 0 with guiXform recomputed, the new xform.
        st.corrected_volume = None
        st.corrected_inplanes = None
        st.old_xform = old_xform
        st.old_gui_translation = old_trans
        st.old_gui_rotation = old_rot
        st.gui.set_values("rot", [0, 0, 0])
        st.gui.set_values("trans", [0, 0, 0])
        gui_xform = _get_gui_xform(st, new_xform)
        st.xform = new_xform
        st.gui_xform = gui_xform
        st.xform_is_rigid_body = p["dof"] == 6
        self._kept = np.array(new_xform, dtype=float)
        st.request_refresh()
        return np.array(new_xform, dtype=float)


# ==============================================================================================
# scripts and the menu
# ==============================================================================================
def external_alignment(state, method, params=None, ask=None, progress=None, on_message=None):
    """An external program's alignment run to its end at once (scripts, tests; the window runs
    it in the background, align/runner.py): :class:`ExternalRun` with its questions answered by
    ``ask(key, text, choices, default) -> choice``, its wait bar to ``progress(fraction, text)``
    and its messages to ``on_message(kind, text)`` (default: ``mlr.warn`` / ``mlr.disp``).
    Without ``ask`` every question gets its default answer, 'No' -- the run then ends without
    an alignment --, and the question is said as a warning, so that a script sees why. Returns
    the new xform, which is then in the state (Undo Last Alignment brings the old one back), or
    None when the run did not start, was declined or was stopped -- the state then as before. A
    program that fails raises :class:`ExternalToolError`; whatever interrupts this function (an
    exception of a callback, Ctrl-C), a program that is running is ended."""
    def say(kind, text):
        if on_message is not None:
            on_message(kind, text)
        else:
            from ..core.mlr import mlr
            (mlr.warn if kind == "warn" else mlr.disp)(text)

    run = ExternalRun(state, method, params)
    try:
        while True:
            ev = run.step()
            kind = ev[0]
            if kind == "question":
                _, key, text, choices, default = ev
                if ask is None:
                    say("warn", f"{_TAG} {text} -- answered {default!r} (ask=... of "
                                "external_alignment answers the questions)")
                run.answer(default if ask is None else ask(key, text, choices, default))
            elif kind == "progress":
                if progress is not None:
                    progress(ev[1], ev[2])
            elif kind == "message":
                say(ev[1], ev[2])
            elif kind == "done":
                return ev[1]
    finally:
        run.close()


def external_alignment_menu(state, method, compute=None, params=None):
    """A 'Compute Alignment with' menu item: computeAlignment's three refusals and the program
    not found (their warnings, nothing else); then the method's dialog (:func:`params_info`,
    modal, titled as the menu item: 'Compute Alignment with FSL FLIRT') -- not shown when
    ``params`` is given, a script's answer to it --; then the run: ``compute(method, params)``
    when the hook is given (the window: align/runner.py AlignmentRunner.start_external, which
    runs it in the background and returns whether it started), else
    :func:`external_alignment` (its xform). None when refused or when the dialog was
    cancelled."""
    from ..core.mlr import mlr
    key = _method_key(method)
    if state.currently_computing_alignment:
        mlr.warn(_ALREADY_COMPUTING)
        return None
    if is_empty(state.volume) or is_empty(state.inplanes):
        mlr.warn(_NO_VOLUMES)
        return None
    if is_empty(state.xform):
        mlr.warn(_NO_XFORM)
        return None
    with mlr.ui.wait_cursor():          # (the first search runs the programs' version calls)
        found = find_tool(key)
    if found is None:
        mlr.warn(tool_not_found_text(key))
        return None
    if params is None:
        params = mlr.ui.params_dialog(METHODS[key]["title"], params_info(state, key), modal=True)
        if params is None or (not hasattr(params, "items") and is_empty(params)):
            return None
    if compute is not None:
        return compute(key, params)
    return external_alignment(state, key, params)


#: the 'Compute Alignment with' submenu's items (align/state.py MENU_TAGS) -> their commands,
#: called as ``fn(state, compute=None)``
MENU_COMMANDS = {
    "antsAlignmentMenuItem": functools.partial(external_alignment_menu, method="ants"),
    "afniAlignmentMenuItem": functools.partial(external_alignment_menu, method="afni"),
    "flirtAlignmentMenuItem": functools.partial(external_alignment_menu, method="flirt"),
    "bbregisterAlignmentMenuItem": functools.partial(external_alignment_menu,
                                                     method="bbregister"),
}
