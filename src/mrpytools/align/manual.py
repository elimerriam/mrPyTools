"""mrAlign's window controls and its Manual Alignment and Compute Alignment menus, Qt-free.

One function per callback of mrAlignGUI.m (named after the control's or menu item's Tag), each
taking the :class:`~mrpytools.align.state.AlignState` first and ending with
``state.request_refresh()`` where MATLAB calls ``refreshAlignDisplay(handles)``:

==============================================  ===============================================
MATLAB (mrAlignGUI.m unless said)               here
==============================================  ===============================================
getGuiXform.m                                   :func:`get_gui_xform`
transX_Callback ... rotZ_Callback               :func:`trans_x` ... :func:`rot_z`
                                                (:func:`field_edited`)
incrementTrans / incrementRot (the arrows       :func:`increment_trans` / :func:`increment_rot`,
Rot1L ... Trans3R, pushbutton5)                 :func:`arrow_button` (:data:`ARROW_BUTTONS`)
sagittal/coronal/axialRadioButton_Callback      :func:`sagittal_radio_button` ...
setAlignGUI(handles, 'nSlices', n)              :func:`set_n_slices`
sliceSlider_Callback, transparencySlider_...    :func:`slice_slider`, :func:`transparency_slider`
overlay/transpose/flipButton_Callback           :func:`overlay_button` ... :func:`flip_button`
setAlignTitle                                   :func:`set_align_title`
initializeIdentityMenuItem_Callback             :func:`initialize_identity`
flipX/Y/ZMenuItem, swapXY/YZ/XZmenuItem         :func:`flip_x` ... :func:`swap_xz`
setSform_Callback ('Set sform of source         :func:`set_sform`
directly')
setSourceToDestination_Callback                 :func:`set_source_to_destination`
initializeFromQform/SformMenuItem_Callback      :func:`initialize_from_qform` /
                                                :func:`initialize_from_sform`
cropInplanesMenuItem / setCropRegion,           :func:`crop_inplanes`, :func:`reset_crop`
resetCropInplanesMenuItem
coarse/fineAlignmentMenuItem_Callback           :func:`coarse_alignment`, :func:`fine_alignment`
stopComputingMenuItem_Callback                  :func:`stop_computing`
undoLastAlignmentMenuItem_Callback              :func:`undo_last_alignment`
setAlignmentOption                              :func:`set_alignment_option`
advancedAlignmentMenuItem_Callback              :func:`advanced_alignment_menu`
                                                (:func:`advanced_alignment_params_info`)
==============================================  ===============================================

The user is asked through ``mlr.ui`` only (questdlg -> ``ask_question``, mrParamsDialog ->
``params_dialog``, selectCropRegion -> plot/cropregion.py's figure). The text fields hold
strings, as MATLAB's uicontrols do (:class:`~mrpytools.align.state.AlignGui`): a value a
command sets is ``num2str``'s text and is read back from it (getGuiXform's str2double).

Deviations from MATLAB (docs/differences.md, "mrAlign: File, Manual Alignment and Compute
Alignment menus, ..."):

* :func:`initialize_identity` answered 'Flip X': MATLAB's flipXMenuItem_Callback folds the
  *old* manual rotation and translation (ALIGN.guiXform, not yet reset) into the new identity
  before flipping, so "Set Alignment to Identity" keeps the old manual alignment when the flip
  is asked for (and only then). Fixed by default: the fields are reset first, so the result is
  the flipped identity; ``matlab=True`` reproduces MATLAB.
* :func:`set_sform` with the source loaded but no destination: MATLAB fails
  (``ALIGN.volumeHdr.sform44`` of []); here the dialog shows the source's qform only (and then
  changes nothing, as MATLAB's would without srcSform).
* :func:`undo_last_alignment` with no stored rotation / translation (cannot happen through the
  menus): MATLAB fails in setAlignGUI; here the fields are set to 0.
* A singular matrix in ``A \\ B`` (a corrupt header): numpy raises where MATLAB warns 'Matrix is
  singular to working precision.' and goes on with Inf / NaN entries; :func:`mldivide` warns
  and returns what an LU solve that divides by the zero pivot gives.
"""

from __future__ import annotations

import numpy as np

from .. import mlab
from ..core.mlr import mlr
from ..core.mlrutil import get_last_dir
from ..core.viewget_analysis import MatlabError
from ..io.matfile import MatStruct, is_empty

__all__ = ["get_gui_xform", "field_edited", "trans_x", "trans_y", "trans_z", "rot_x", "rot_y",
           "rot_z", "increment_trans", "increment_rot", "arrow_button", "ARROW_BUTTONS",
           "FIELD_TAGS", "sagittal_radio_button", "coronal_radio_button", "axial_radio_button",
           "set_n_slices", "slice_slider", "transparency_slider", "overlay_button",
           "transpose_button", "flip_button", "set_align_title", "reset_gui_xform",
           "initialize_identity", "flip_x", "flip_y", "flip_z", "swap_xy", "swap_yz", "swap_xz",
           "set_sform", "set_sform_params_info", "set_source_to_destination",
           "initialize_from_qform", "initialize_from_sform", "crop_inplanes", "reset_crop",
           "coarse_alignment", "fine_alignment", "stop_computing", "undo_last_alignment",
           "set_alignment_option", "advanced_alignment_menu", "advanced_alignment_params_info",
           "mldivide", "IDENTITY_QUESTION", "SET_SFORM_TITLE", "SET_SRC_TO_DEST_TITLE",
           "ADVANCED_TITLE", "MENU_COMMANDS"]

#: the six text fields of the window (Tag -> which of AlignGui's lists, index)
FIELD_TAGS = {"transX": ("trans", 0), "transY": ("trans", 1), "transZ": ("trans", 2),
              "rotX": ("rot", 0), "rotY": ("rot", 1), "rotZ": ("rot", 2)}

#: the twelve arrow buttons beside the fields (mrAlignGUI.fig's Tags -> field, axis 1..3, step);
#: the right arrow of rotation 2 is called pushbutton5 in the .fig
ARROW_BUTTONS = {"Rot1L": ("rot", 1, -1), "Rot1R": ("rot", 1, 1),
                 "Rot2L": ("rot", 2, -1), "pushbutton5": ("rot", 2, 1),
                 "Rot3L": ("rot", 3, -1), "Rot3R": ("rot", 3, 1),
                 "Trans1L": ("trans", 1, -1), "Trans1R": ("trans", 1, 1),
                 "Trans2L": ("trans", 2, -1), "Trans2R": ("trans", 2, 1),
                 "Trans3L": ("trans", 3, -1), "Trans3R": ("trans", 3, 1)}

#: initializeIdentityMenuItem_Callback's question (title 'Space Orientation Mismatch ?')
IDENTITY_QUESTION = ("It seems that one of the axes of this source has been previously flipped in "
                     "order for the data to be in right-handed space. Setting the transformation "
                     "matrix to identity will undo this. You should flip one axis before "
                     "continuing. What do you want to do ?")
IDENTITY_TITLE = "Space Orientation Mismatch ?"
SET_SFORM_TITLE = "Set sform of source directly"
SET_SRC_TO_DEST_TITLE = "Set xfrom of source to dest"          # (MATLAB's spelling)
ADVANCED_TITLE = "Advanced Alignment Menu"


# ==============================================================================================
# small MATLAB helpers
# ==============================================================================================
def _lu_solve_with_zero_pivots(a, b):
    """``A \\ B`` as LAPACK's dgetf2 + dgetrs compute it for a singular ``A`` (MATLAB goes on
    after its singular-matrix warning): partial pivoting, a zero pivot leaves its column
    unscaled, and the back substitution (reference dtrsm) divides by the zero pivot -- Inf / NaN
    entries -- skipping zero right-hand sides."""
    a = np.array(a, dtype=float)
    x = np.array(b, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    n = a.shape[0]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for k in range(n):
            p = k + int(np.argmax(np.abs(a[k:, k])))
            if a[p, k] != 0:
                if p != k:
                    a[[k, p]] = a[[p, k]]
                    x[[k, p]] = x[[p, k]]
                a[k + 1:, k] = a[k + 1:, k] / a[k, k]
            if k < n - 1:
                a[k + 1:, k + 1:] -= np.outer(a[k + 1:, k], a[k, k + 1:])
                x[k + 1:] -= np.outer(a[k + 1:, k], x[k])
        for j in range(x.shape[1]):
            for k in range(n - 1, -1, -1):
                if x[k, j] != 0:
                    x[k, j] = x[k, j] / a[k, k]
                    x[:k, j] -= x[k, j] * a[:k, k]
    return x.reshape(np.shape(b))


def mldivide(a, b) -> np.ndarray:
    """MATLAB's ``A \\ B`` for square ``A`` (numpy's LU solve, LAPACK's dgesv as MATLAB's).
    A matrix MATLAB would call close to singular gives its warning text; an exactly singular one
    its 'Matrix is singular to working precision.' and Inf / NaN entries."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    try:
        out = np.linalg.solve(a, b)
    except np.linalg.LinAlgError:
        mlr.warn("Matrix is singular to working precision.")
        return _lu_solve_with_zero_pivots(a, b)
    if np.all(np.isfinite(a)):
        with np.errstate(divide="ignore", invalid="ignore"):
            cond = np.linalg.cond(a, 1)
        rc = 0.0 if not np.isfinite(cond) or cond == 0 else 1.0 / cond
        if rc < np.finfo(float).eps:
            mlr.warn(f"Matrix is close to singular or badly scaled. Results may be inaccurate. "
                     f"RCOND = {rc:e}.")
    return out


def _code(x) -> float:
    """A header's qform_code / sform_code as a number ([] -> 0, as MATLAB's tests read it)."""
    if x is None or is_empty(x):
        return 0.0
    return float(np.ravel(np.asarray(x, dtype=float))[0])


def _header_matrix(hdr, name):
    """A 4x4 of a header (qform44 / sform44), or None when the header lacks it."""
    if hdr is None or not isinstance(hdr, (MatStruct, dict)) or name not in hdr:
        return None
    m = hdr[name]
    return None if m is None or is_empty(m) else np.asarray(m, dtype=float)


def _get(params, name):
    """A dialog's value from a dict or a MatStruct (MATLAB's params.name)."""
    if isinstance(params, dict):
        return params[name]
    return params[name] if name in params else getattr(params, name)


# ==============================================================================================
# getGuiXform, the text fields and the arrows
# ==============================================================================================
def get_gui_xform(state) -> np.ndarray:
    """getGuiXform.m: the 4x4 the rotation and translation fields stand for -- a rotation by
    rotX, rotY, rotZ degrees (getGuiXform's own Euler formula) about the volume voxel
    ``ALIGN.xform * [inplaneSize/2 1]`` (the source's centre where the current xform puts it),
    then the translation. MATLAB's arithmetic step by step: ``prerotXform(:,4) = -volCenter``
    sets its (4,4) to -1 too, and ``transXform * inv(prerotXform) * rotXform * prerotXform``
    is evaluated left to right with the inverse computed."""
    gui = state.gui
    trans = gui.get_values("trans")
    rot = gui.get_values("rot")
    rot = np.pi / 180 * rot
    cosx, sinx = np.cos(rot[0]), np.sin(rot[0])
    cosy, siny = np.cos(rot[1]), np.sin(rot[1])
    cosz, sinz = np.cos(rot[2]), np.sin(rot[2])
    rot_xform = np.eye(4)
    rot_xform[0, 0] = cosz * cosy + sinz * sinx * siny
    rot_xform[0, 1] = sinz * cosy - cosz * sinx * siny
    rot_xform[0, 2] = cosx * siny
    rot_xform[1, 0] = -sinz * cosx
    rot_xform[1, 1] = cosz * cosx
    rot_xform[1, 2] = sinx
    rot_xform[2, 0] = sinz * sinx * cosy - cosz * siny
    rot_xform[2, 1] = -cosz * sinx * cosy - sinz * siny
    rot_xform[2, 2] = cosx * cosy
    inp_center = np.ones(4)
    inp_center[:3] = np.asarray(list(state.inplane_size)[:3], dtype=float) / 2
    vol_center = np.asarray(state.xform, dtype=float) @ inp_center
    prerot = np.eye(4)
    prerot[:, 3] = -vol_center
    trans_xform = np.eye(4)
    trans_xform[:3, 3] = trans
    return ((trans_xform @ np.linalg.inv(prerot)) @ rot_xform) @ prerot


def reset_gui_xform(state) -> None:
    """``setAlignGUI(handles,'rot',[0 0 0]); setAlignGUI(handles,'trans',[0 0 0]);
    ALIGN.guiXform = getGuiXform(handles);`` -- what nearly every command does after it sets
    ALIGN.xform."""
    state.gui.set_values("rot", [0, 0, 0])
    state.gui.set_values("trans", [0, 0, 0])
    state.gui_xform = get_gui_xform(state)


def field_edited(state, tag=None, text=None) -> np.ndarray:
    """transX_Callback ... rotZ_Callback: the user typed into a field -- ``text`` (if given) is
    put into the field ``tag`` ('transX' ... 'rotZ'), then ``ALIGN.guiXform = getGuiXform``.
    Returns the new gui xform."""
    if tag is not None and text is not None:
        which, i = FIELD_TAGS[tag]
        values = list(getattr(state.gui, which))
        values[i] = str(text)
        setattr(state.gui, which, values)
    state.gui_xform = get_gui_xform(state)
    state.request_refresh()
    return state.gui_xform


def trans_x(state, text=None):
    """transX_Callback."""
    return field_edited(state, "transX", text)


def trans_y(state, text=None):
    """transY_Callback."""
    return field_edited(state, "transY", text)


def trans_z(state, text=None):
    """transZ_Callback."""
    return field_edited(state, "transZ", text)


def rot_x(state, text=None):
    """rotX_Callback."""
    return field_edited(state, "rotX", text)


def rot_y(state, text=None):
    """rotY_Callback."""
    return field_edited(state, "rotY", text)


def rot_z(state, text=None):
    """rotZ_Callback."""
    return field_edited(state, "rotZ", text)


def _increment(modifiers) -> float:
    """incrementTrans' step: 1, 10 with 'shift', 0.1 with 'command' (MATLAB tests shift first)."""
    mods = {str(m).lower() for m in (modifiers or ())}
    if "shift" in mods:
        return 10.0
    if "command" in mods:
        return 0.1
    return 1.0


def _increment_field(state, which, axis, incdec, modifiers):
    trans = state.gui.get_values("trans")          # getAlignGUI (str2double, NaN -> 0)
    rot = state.gui.get_values("rot")
    values = trans if which == "trans" else rot
    values[int(axis) - 1] = values[int(axis) - 1] + incdec * _increment(modifiers)
    state.gui.set_values(which, values)
    state.gui_xform = get_gui_xform(state)
    state.request_refresh()
    return state.gui_xform


def increment_trans(state, axis, incdec, modifiers=()):
    """incrementTrans(handles, axisnum, incdec): translation ``axis`` (1..3) changed by
    ``incdec`` (-1 / 1) times 1 -- 10 with the Shift key, 0.1 with the Command key held
    (``modifiers``: MATLAB's CurrentModifier names, 'shift', 'control', 'alt', 'command'; the
    window passes 'command' for the Mac's Command key) --, the fields rewritten with num2str's
    text, guiXform recomputed."""
    return _increment_field(state, "trans", axis, incdec, modifiers)


def increment_rot(state, axis, incdec, modifiers=()):
    """incrementRot(handles, axisnum, incdec): as :func:`increment_trans` for rotation
    ``axis`` (degrees)."""
    return _increment_field(state, "rot", axis, incdec, modifiers)


def arrow_button(state, tag, modifiers=()):
    """Rot1L_Callback ... Trans3R_Callback (and pushbutton5_Callback, rotation 2's right
    arrow): the arrow button ``tag`` of :data:`ARROW_BUTTONS`."""
    which, axis, step = ARROW_BUTTONS[tag]
    return _increment_field(state, which, axis, step, modifiers)


# ==============================================================================================
# orientation, sliders, toggles, title
# ==============================================================================================
def set_n_slices(state, n) -> None:
    """setAlignGUI(handles, 'nSlices', n): the slice slider's Min 1, Max n and SliderStep
    [1/(n-1) 10/(n-1)] (Inf for a single slice, as MATLAB's arithmetic gives)."""
    n = float(n)
    gui = state.gui
    gui.slice_min = 1.0
    gui.slice_max = n
    if n - 1 == 0:
        gui.slice_step = (float("inf"), float("inf"))
    else:
        gui.slice_step = (1.0 / (n - 1), 10.0 / (n - 1))


def _radio_button(state, name, axis):
    state.gui.orientation = name
    perm = np.asarray(state.volume_permutation, dtype=float)
    e = np.zeros(3)
    e[axis] = 1.0
    state.slice_orientation = int(np.argmax(perm @ e)) + 1    # [m,index] = max(P * e')
    set_n_slices(state, list(state.vol_size)[state.slice_orientation - 1])
    # (the slider shows ALIGN.coords(ALIGN.sliceOrientation): AlignGui keeps no copy)
    state.request_refresh()


def sagittal_radio_button(state):
    """sagittalRadioButton_Callback: the volume dimension that runs left-right
    (``max(volumePermutation * [1 0 0]')``) becomes the slice orientation; the slider's range
    follows it."""
    _radio_button(state, "sagittal", 0)


def coronal_radio_button(state):
    """coronalRadioButton_Callback (``volumePermutation * [0 1 0]'``)."""
    _radio_button(state, "coronal", 1)


def axial_radio_button(state):
    """axialRadioButton_Callback (``volumePermutation * [0 0 1]'``)."""
    _radio_button(state, "axial", 2)


def slice_slider(state, value):
    """sliceSlider_Callback: ``ALIGN.coords(sliceOrientation) = round(value)`` (MATLAB's round,
    halves away from zero)."""
    so = int(state.slice_orientation)
    coords = list(state.coords)
    coords[so - 1] = int(mlab.mround(float(value)))
    state.coords = coords
    state.request_refresh()


def transparency_slider(state, value=None):
    """transparencySlider_Callback: the alpha slider moved (``value`` 0..1, if given); only a
    redraw (refreshAlignDisplay reads the slider)."""
    if value is not None:
        state.gui.alpha = float(value)
    state.request_refresh()


def overlay_button(state, value=None):
    """overlayButton_Callback: the Overlay toggle (``value``, if given); only a redraw."""
    if value is not None:
        state.gui.overlay = bool(value)
    state.request_refresh()


def transpose_button(state, value=None):
    """transposeButton_Callback: the Transpose toggle; only a redraw."""
    if value is not None:
        state.gui.transpose = bool(value)
    state.request_refresh()


def flip_button(state, value=None):
    """flipButton_Callback: the Flip toggle; only a redraw."""
    if value is not None:
        state.gui.flip = bool(value)
    state.request_refresh()


def set_align_title(state) -> str:
    """setAlignTitle: the figure's name 'mrAlign: <source file> -> <destination file>' (getLastDir
    of each path, '(none)' when not loaded)."""
    volume_name = get_last_dir(state.volume_path) if state.volume_path else "(none)"
    inplane_name = get_last_dir(state.inplane_path) if state.inplane_path else "(none)"
    state.gui.title = f"mrAlign: {inplane_name} -> {volume_name}"
    return state.gui.title


# ==============================================================================================
# Manual Alignment menu
# ==============================================================================================
def _compose_and(state, m) -> None:
    """``xform = ALIGN.guiXform * ALIGN.xform; ALIGN.xform = xform * m``, the fields reset, a
    redraw: the Flip and Swap items."""
    xform = np.asarray(state.gui_xform, dtype=float) @ np.asarray(state.xform, dtype=float)
    state.xform = xform @ np.asarray(m, dtype=float)
    reset_gui_xform(state)
    state.request_refresh()


def _inplane_size(state, i) -> float:
    return float(list(state.inplane_size)[i])


def flip_x(state):
    """flipXMenuItem_Callback: the source's first axis reversed (``[-1 0 0 inplaneSize(1)]``),
    after folding the manual rotation / translation into the xform."""
    _compose_and(state, [[-1, 0, 0, _inplane_size(state, 0)], [0, 1, 0, 0], [0, 0, 1, 0],
                         [0, 0, 0, 1]])


def flip_y(state):
    """flipYMenuItem_Callback (the second axis)."""
    _compose_and(state, [[1, 0, 0, 0], [0, -1, 0, _inplane_size(state, 1)], [0, 0, 1, 0],
                         [0, 0, 0, 1]])


def flip_z(state):
    """flipZMenuItem_Callback (the third axis)."""
    _compose_and(state, [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, _inplane_size(state, 2)],
                         [0, 0, 0, 1]])


def swap_xy(state):
    """swapXYmenuItem_Callback: the source's first two axes exchanged."""
    _compose_and(state, [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


def swap_yz(state):
    """swapYZmenuItem_Callback."""
    _compose_and(state, [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])


def swap_xz(state):
    """swapXZmenuItem_Callback."""
    _compose_and(state, [[0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]])


def initialize_identity(state, answer=None, *, matlab: bool = False):
    """initializeIdentityMenuItem_Callback ('Set Alignment to Identity', also the Advanced
    Alignment Menu's first button): ``ALIGN.xform = volumeXform \\ inplaneXform`` with the voxel
    sizes on the diagonals -- the identity in millimetres --, the fields reset.

    When both headers have an sform (codes not 0) whose determinants differ in sign, MATLAB
    first asks :data:`IDENTITY_QUESTION` ('Space Orientation Mismatch ?': 'Flip X' / 'Do
    nothing', 'Do nothing' preselected); 'Flip X' then flips the source's first axis
    (:func:`flip_x`). ``answer`` answers that question for a script. Without both images loaded:
    the warning '(mrAlignGUI) Load source and destination'.

    MATLAB's flip uses ALIGN.guiXform before the fields are reset, so with 'Flip X' it keeps the
    old manual rotation / translation in the result; fixed by default (the flipped identity),
    ``matlab=True`` reproduces it. Returns MATLAB's dummy ([] -> None)."""
    vol, inp = state.volume_hdr, state.inplane_hdr
    if vol is None or inp is None or is_empty(vol) or is_empty(inp):
        mlr.warn("(mrAlignGUI) Load source and destination")
        return None
    reply = ""
    inp_s, vol_s = _header_matrix(inp, "sform44"), _header_matrix(vol, "sform44")
    if (_code(inp.get("sform_code")) and _code(vol.get("sform_code")) and inp_s is not None
            and vol_s is not None and np.linalg.det(inp_s) * np.linalg.det(vol_s) < 0):
        if answer is not None:
            reply = answer
        else:
            reply = mlr.ui.ask_question(IDENTITY_QUESTION, ["Flip X", "Do nothing"], "Do nothing")
        reply = "" if reply is None else str(reply)
    inplane_xform = np.eye(4)
    volume_xform = np.eye(4)
    for i in range(3):
        inplane_xform[i, i] = float(np.ravel(state.inplane_voxel_size)[i])
        volume_xform[i, i] = float(np.ravel(state.volume_voxel_size)[i])
    state.xform = mldivide(volume_xform, inplane_xform)
    state.xform_is_rigid_body = True
    if reply in ("Flip X", "Flip Y", "Flip Z"):     # (only 'Flip X' is offered)
        if not matlab:
            reset_gui_xform(state)                   # the fix: no old manual alignment kept
        {"Flip X": flip_x, "Flip Y": flip_y, "Flip Z": flip_z}[reply](state)
    reset_gui_xform(state)
    state.request_refresh()
    return None


def set_sform_params_info(state) -> list:
    """The rows of setSform_Callback's dialog: destQform and destSform (not editable) when the
    destination is loaded, srcQform (not editable) and srcSform -- ``volumeHdr.sform44 *
    guiXform * xform``, editable -- when the source is (srcSform needs the destination too)."""
    info = []
    vol, inp = state.volume_hdr, state.inplane_hdr
    if vol is not None and not is_empty(vol):
        info.append(["destQform", np.asarray(vol.qform44, dtype=float), "editable=0",
                     "Qform is the transformation to magnet coordinates"])
        info.append(["destSform", np.asarray(vol.sform44, dtype=float), "editable=0",
                     "Sform is set by mrAlign to be to the transfomration to the coordinates of "
                     "the base volume anatomy"])
    if inp is not None and not is_empty(inp):
        info.append(["srcQform", np.asarray(inp.qform44, dtype=float), "editable=0",
                     "Qform is the transformation to magnet coordinates"])
        if vol is not None and not is_empty(vol):
            src = (np.asarray(vol.sform44, dtype=float) @ np.asarray(state.gui_xform, dtype=float)
                   @ np.asarray(state.xform, dtype=float))
            info.append(["srcSform", src, "Sform is set by mrAlign to be to the transfomration "
                                          "to the coordinates of the base volume anatomy"])
    return info


def set_sform(state, src_sform=None):
    """setSform_Callback (Manual Alignment > Set sform): the dialog 'Set sform of source
    directly' (:func:`set_sform_params_info`); OK sets ``ALIGN.inplaneHdr.sform44`` to srcSform
    -- in memory only: nothing is written (File > Save Alignment writes the header) -- and
    ``ALIGN.xform = volumeHdr.sform44 \\ srcSform``, the fields reset. ``src_sform`` (a 4x4)
    answers the dialog for a script. Nothing loaded: no dialog (mrParamsDialog of an empty list
    returns []). Returns the new xform, or None."""
    state.gui_xform = get_gui_xform(state)
    info = set_sform_params_info(state)
    if not info:
        return None
    if src_sform is not None:
        names = [row[0] for row in info]
        if "srcSform" not in names:
            return None
        params = {"srcSform": np.asarray(src_sform, dtype=float)}
    else:
        params = mlr.ui.params_dialog(SET_SFORM_TITLE, info, modal=True)
    if params is None or "srcSform" not in params:
        return None
    new = np.asarray(_get(params, "srcSform"), dtype=float).reshape(4, 4)
    hdr = state.inplane_hdr.copy(deep=False)
    hdr.sform44 = new
    state.inplane_hdr = hdr
    state.xform = mldivide(np.asarray(state.volume_hdr.sform44, dtype=float), new)
    reset_gui_xform(state)
    state.request_refresh()
    return state.xform


def set_source_to_destination(state, xform=None):
    """setSourceToDestination_Callback (Manual Alignment > Set src to dest xform): the dialog
    'Set xfrom of source to dest' with srcToDestXform = ``guiXform * xform`` (editable; shown
    only when both images are loaded -- otherwise no dialog); OK sets ``ALIGN.xform`` to it and
    resets the fields. ``xform`` answers the dialog for a script. Returns the new xform, or
    None."""
    state.gui_xform = get_gui_xform(state)
    vol, inp = state.volume_hdr, state.inplane_hdr
    if vol is None or inp is None or is_empty(vol) or is_empty(inp):
        return None
    current = np.asarray(state.gui_xform, dtype=float) @ np.asarray(state.xform, dtype=float)
    info = [["srcToDestXform", current,
             "Transformation from source to destination coordinate system"]]
    if xform is not None:
        params = {"srcToDestXform": np.asarray(xform, dtype=float)}
    else:
        params = mlr.ui.params_dialog(SET_SRC_TO_DEST_TITLE, info, modal=True)
    if params is None:
        return None
    state.xform = np.asarray(_get(params, "srcToDestXform"), dtype=float).reshape(4, 4)
    reset_gui_xform(state)
    state.request_refresh()
    return state.xform


# ==============================================================================================
# Compute Alignment menu
# ==============================================================================================
def _initialize_from(state, which):
    q = which == "qform"
    name = "qform44" if q else "sform44"
    code = "qform_code" if q else "sform_code"
    vol, inp = state.volume_hdr, state.inplane_hdr
    # ~isfield(ALIGN.volumeHdr,'qform44') || ~isfield(ALIGN.inplaneHdr,'qform44')
    if (not isinstance(vol, (MatStruct, dict)) or not isinstance(inp, (MatStruct, dict))
            or name not in vol or name not in inp):
        mlr.warn("(mrAlignGUI) Need to load both src and dest images")
        return None
    if is_empty(vol[name]):
        raise MatlabError("No alignment information in the volume header.")
    if not is_empty(vol.get(code)) and not _code(vol.get(code)):
        mlr.warn(f"(mrAlignGUI) Volume {code} is not set.")
    if is_empty(inp[name]):
        raise MatlabError("No alignment information in the inplane header.")
    if not is_empty(inp.get(code)) and not _code(inp.get(code)):
        mlr.warn(f"(mrAlignGUI) Inplanes {code} is not set.")
    state.xform = mldivide(np.asarray(vol[name], dtype=float), np.asarray(inp[name], dtype=float))
    reset_gui_xform(state)
    state.request_refresh()
    return state.xform


def initialize_from_qform(state):
    """initializeFromQformMenuItem_Callback (Compute Alignment > Initialize Alignment from Header
    (qform)): ``ALIGN.xform = volumeHdr.qform44 \\ inplaneHdr.qform44``, the fields reset;
    warnings for a qform_code of 0; '(mrAlignGUI) Need to load both src and dest images' when
    one is missing. Returns the xform (None when refused)."""
    return _initialize_from(state, "qform")


def initialize_from_sform(state):
    """initializeFromSformMenuItem_Callback (the Advanced Alignment Menu's 'Initialize Alignment
    from Header Sform'): as :func:`initialize_from_qform` with the sforms (the last saved
    alignment)."""
    return _initialize_from(state, "sform")


def crop_inplanes(state):
    """cropInplanesMenuItem_Callback / the Advanced menu's setCropRegion: ``ALIGN.crop =
    selectCropRegion(ALIGN.inplanes)`` -- plot/cropregion.py's selector figure, asynchronous:
    ``state.crop`` is set (selectCropRegion's 1-based ``[[y0 x0 z0], [y1 x1 z1]]``; the whole
    volume for its Cancel) when the user finishes; closing the window leaves it as it was
    (MATLAB's waitforbuttonpress fails there). No source loaded: MATLAB's warning
    '(selectCropRegion) The source volume is empty' and ``ALIGN.crop = []``. Returns the
    :class:`~mrpytools.plot.cropregion.CropSelector` (None without a source).

    The region belongs to the source it was selected on: if another source was loaded while the
    selector was open (``state.inplanes`` is no longer the same array), finishing sets nothing
    and warns '(mrAlignGUI) The source changed while the crop region was being selected: crop
    not set'. (MATLAB evaluates ``ALIGN.inplanes`` before selectCropRegion waits, and its
    waitforbuttonpress lets mrAlign's other callbacks run: a source loaded meanwhile gets the
    old source's region.)"""
    from ..plot.cropregion import select_crop_region
    if state.inplanes is None or np.size(state.inplanes) == 0:
        select_crop_region(None)                 # (its warning)
        state.crop = None
        return None
    source = state.inplanes

    def done(crop):
        if crop is None:
            return
        if state.inplanes is not source:
            mlr.warn("(mrAlignGUI) The source changed while the crop region was being "
                     "selected: crop not set")
            return
        state.crop = np.asarray(crop, dtype=float).reshape(2, 3)

    return select_crop_region(np.asarray(source), on_done=done)


def reset_crop(state):
    """resetCropInplanesMenuItem_Callback: ``ALIGN.crop = []`` (no redraw, as MATLAB)."""
    state.crop = None


def _default_compute(state):
    def compute(resolution):
        from .compute import compute_alignment
        return compute_alignment(state, resolution)
    return compute


def coarse_alignment(state, compute=None):
    """coarseAlignmentMenuItem_Callback: ``computeAlignment('coarse', handles)`` -- ``compute``
    (the window's background runner, ``compute(resolution)``) or, by default,
    align.compute.compute_alignment run here."""
    return (compute or _default_compute(state))("coarse")


def fine_alignment(state, compute=None):
    """fineAlignmentMenuItem_Callback: ``computeAlignment('fine', handles)`` (see
    :func:`coarse_alignment`)."""
    return (compute or _default_compute(state))("fine")


def stop_computing(state):
    """stopComputingMenuItem_Callback: while an alignment computes, ask it to stop
    (``ALIGN.stopComputingAlignment = 1``) with '(mrAlignGUI) Cancelling alignment computation.
    This might take some time. Please wait...'; otherwise '(mrAlignGUI) No Alignment Computation
    is running'."""
    if state.currently_computing_alignment:
        state.stop_computing_alignment = True
        mlr.warn("(mrAlignGUI) Cancelling alignment computation. This might take some time. "
                 "Please wait...")
    else:
        mlr.warn("(mrAlignGUI) No Alignment Computation is running")


def undo_last_alignment(state):
    """undoLastAlignmentMenuItem_Callback: the xform before the last computed alignment and the
    manual rotation / translation of then are put back ('(mrAlignGUI) There is no stored
    alignment' when there is none). MATLAB then clears oldGuiRotation and -- misspelled --
    ``ALIGN.oldGuiTranlastion``, a new field: oldGuiTranslation stays as it was (harmless: the
    next undo needs a new oldXform, which computeAlignment sets with both). Returns the xform
    (None when there is nothing to undo)."""
    if state.old_xform is None or is_empty(state.old_xform):
        mlr.warn("(mrAlignGUI) There is no stored alignment")
        return None
    state.xform = np.asarray(state.old_xform, dtype=float)
    state.old_xform = None
    rot = state.old_gui_rotation
    trans = state.old_gui_translation
    state.gui.set_values("rot", [0, 0, 0] if rot is None or is_empty(rot) else rot)
    state.gui.set_values("trans", [0, 0, 0] if trans is None or is_empty(trans) else trans)
    state.gui_xform = get_gui_xform(state)
    state.old_gui_rotation = None
    # ALIGN.oldGuiTranlastion = [] (sic): oldGuiTranslation is not cleared
    state.request_refresh()
    return state.xform


_OPTION_FIELDS = {"robust": "robust_alignment", "rigid": "rigid_body_alignment",
                  "reverse": "reverse_contrast_alignment", "ignore": "ignore_zero_voxels",
                  "display": "display_alignment_steps"}


def set_alignment_option(state, option, params):
    """setAlignmentOption(option, params): the Advanced Alignment Menu's checkbox ``option``
    ('robust', 'rigid', 'reverse', 'ignore', 'display') sets ALIGN's option from
    ``params.<option>`` (a dict or a MatStruct). Another option does nothing (MATLAB's switch)."""
    attr = _OPTION_FIELDS.get(option)
    if attr is None:
        return
    value = _get(params, option)
    setattr(state, attr, bool(np.ravel(np.asarray(value, dtype=float))[0]))


def _default_stop(state):
    return lambda: stop_computing(state)


def advanced_alignment_params_info(state, *, compute=None, stop=None) -> list:
    """The rows of advancedAlignmentMenuItem_Callback's dialog, as mrAlignGUI.m builds them:
    five push buttons (identity, qform, sform, set / reset crop), five checkboxes (robust, rigid,
    reverse, ignore, display, each with setAlignmentOption as its callback and its name as
    callbackArg), four push buttons (coarse, fine, stop, undo), with MATLAB's buttonStrings and
    help texts (spelling kept). ``compute(resolution)`` and ``stop()`` are the window's hooks
    (defaults: align.compute.compute_alignment here, :func:`stop_computing`). (MATLAB's 'rigid'
    row has an empty option '' that mrParamsParse skips: left out.)"""
    compute = compute or _default_compute(state)
    stop = stop or _default_stop(state)

    def set_option(option_name, params):
        set_alignment_option(state, option_name, params)

    return [
        ["identity", 0, "type=pushbutton", "buttonString=Set Alignment to Identity", "callback",
         lambda: initialize_identity(state), "passCallbackOutput=0",
         "Sets the transformation to dentiy, taking into account differences in voxel sizes "
         "between the source and destination volumes."],
        ["qform", 0, "type=pushbutton", "buttonString=Initialize Alignment from Header Qform",
         "callback", lambda: initialize_from_qform(state), "passCallbackOutput=0",
         "Sets the transformation to the qform matrix of the NIFTI header. This will revert "
         "back to the original alignment of the volumes right off the scanner."],
        ["sform", 0, "type=pushbutton", "buttonString=Initialize Alignment from Header Sform",
         "callback", lambda: initialize_from_sform(state), "passCallbackOutput=0",
         "Sets the transformation to the sform matrix of the NIFTI header. This will revert "
         "back to the last saved alignment."],
        ["set", 0, "type=pushbutton", "buttonString=Set Crop Region", "callback",
         lambda: crop_inplanes(state), "passCallbackOutput=0",
         "Sets a 3D box in the source volume that constrains the alignment estimation. Voxels "
         "outside this box are ignored in the motion estimation"],
        ["reset", 0, "type=pushbutton", "buttonString=Reset Crop Region", "callback",
         lambda: reset_crop(state), "passCallbackOutput=0",
         "Resets the 3D box to the whold source volume."],
        ["robust", int(bool(state.robust_alignment)), "type=checkbox",
         "buttonString=Robust Alignment", "callback", set_option, "callbackArg", "robust",
         "Uses robust non-linear iterative motion estimation algorithm."],
        ["rigid", int(bool(state.rigid_body_alignment)), "type=checkbox",
         "buttonString=Rigid-body Alignment", "callback", set_option, "callbackArg", "rigid",
         "Restricts the search space to rigid transformations (=6 degrees of freedom). If "
         "unchecked, an additional parameter of scaling is estiamting (7DOF)"],
        ["reverse", int(bool(state.reverse_contrast_alignment)), "type=checkbox",
         "buttonString=Reverse Contrast (T2*)", "callback", set_option, "callbackArg", "reverse",
         "Reverses the source image contrast and treats the voxel values as periodic (phases of "
         "complex number on the unit circle). This is used mainly to align high-resolution "
         "T2(*)-weighted images to T1-weighted images"],
        ["ignore", int(bool(state.ignore_zero_voxels)), "type=checkbox",
         "buttonString=Ignore Zero Voxels", "callback", set_option, "callbackArg", "ignore",
         "Ignores voxels that are exactly 0 in the source and destination volumes"],
        ["display", int(bool(state.display_alignment_steps)), "type=checkbox",
         "buttonString=Display Alignment Steps", "callback", set_option, "callbackArg",
         "display",
         "Displays the new alignment in the main window at each iteration of the computation"],
        ["coarse", 0, "type=pushbutton", "buttonString=Compute Coarse Alignment", "callback",
         lambda: compute("coarse"), "passCallbackOutput=0",
         "Downsamples the images to a minimum of 3 mm resolution in all dimensions (2mm for "
         "reverse contrast) and computes the alignment"],
        ["fine", 0, "type=pushbutton", "buttonString=Compute Fine Alignment", "callback",
         lambda: compute("fine"), "passCallbackOutput=0",
         "Computes the alignment at the native volume resolution (to a 1mm minimum voxels; .5 "
         "for reverse contrast)"],
        ["stop", 0, "type=pushbutton", "buttonString=Stop Computing", "callback",
         lambda: stop(), "passCallbackOutput=0", "Stops the current computation"],
        ["undo", 0, "type=pushbutton", "buttonString=Undo Last Alignment", "callback",
         lambda: undo_last_alignment(state), "passCallbackOutput=0",
         "Undoes the last computed alignment and restore any manual alignment pre-existing to "
         "this alignment computation."],
    ]


def advanced_alignment_menu(state, *, compute=None, stop=None):
    """advancedAlignmentMenuItem_Callback: the modeless dialog 'Advanced Alignment Menu'
    (``mrParamsDialog(paramsInfo, title, 'modal=0')``; rows: :func:`advanced_alignment_params_info`)
    -- the push buttons run their commands, a checkbox sets its option at once. Returns the
    dialog (None without a GUI)."""
    info = advanced_alignment_params_info(state, compute=compute, stop=stop)
    return mlr.ui.params_dialog(ADVANCED_TITLE, info, modal=False)


#: mrAlignGUI.fig's menu items (state.MENU_TAGS) this module implements: Tag -> function, each
#: called as ``fn(state)`` (coarse / fine / Advanced also take the window's ``compute=`` and
#: ``stop=`` hooks)
MENU_COMMANDS = {
    "initializeIdentityMenuItem": initialize_identity, "flipXMenuItem": flip_x,
    "flipYMenuItem": flip_y, "flipZMenuItem": flip_z, "swapXYmenuItem": swap_xy,
    "swapYZmenuItem": swap_yz, "swapXZmenuItem": swap_xz, "setSform": set_sform,
    "setSourceToDestination": set_source_to_destination,
    "initializeFromQformMenuItem": initialize_from_qform, "cropInplanesMenuItem": crop_inplanes,
    "resetCropInplanesMenuItem": reset_crop, "coarseAlignmentMenuItem": coarse_alignment,
    "fineAlignmentMenuItem": fine_alignment, "stopComputingMenuItem": stop_computing,
    "undoLastAlignmentMenuItem": undo_last_alignment,
    "advancedAlignmentMenuItem": advanced_alignment_menu,
}
