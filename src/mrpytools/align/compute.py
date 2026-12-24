"""mrAlign's Compute Alignment and Check Alignment menus' work (mrTools/mrAlign/):

=============================================  =================================================
MATLAB                                         here
=============================================  =================================================
computeAlignment.m (resolution, handles)       :class:`AlignmentRun` (resumable, Qt-free) and
                                               :func:`compute_alignment` (a whole run at once)
checkAlignment.m (correction)                  :func:`check_alignment`
mrAlignGUI.m showMosaicMenuItem_Callback       :func:`mosaic_data` (the data; the figure is
                                               align/checkfig.py)
mrAlignGUI.m jointHistogramMenuItem_Callback   :func:`joint_histogram` (the histogram; the figure
                                               is align/checkfig.py)
=============================================  =================================================

The numerical pieces are align/numerics.py's (intensityContrastCorrection, mrReduceVolume,
interpVolume, imageMosaic, hist2) and analysis/registration.py's est_motion3 (estMotion3 with its
mask argument, and with the voxel sizes MATLAB's does not have: a rigid-body motion is estimated
in millimetres, :data:`MATLAB_VOXEL_RIGID`). getGuiXform.m is ported a second time here
(:func:`_get_gui_xform`, the same operations as align/manual.py's ``get_gui_xform``), so that
this module does not depend on the menus' module.

The run protocol (for the window: the heavy work in a worker thread, MATLAB's questions in the GUI
thread)::

    run = AlignmentRun(state, resolution='fine')       # or 'coarse'
    while True:
        ev = run.step()                 # computes until the caller is needed
        if ev[0] == 'question':         # ('question', key, text, choices, default)
            run.answer(choice)          #  -- before the next step(); QUESTION_TITLES[key] is
                                        #  questdlg's title
        elif ev[0] == 'progress':       # ('progress', fraction, text): mrWaitBar; fraction None:
            ...                         #  the wait bar closes (mrCloseDlg)
        elif ev[0] == 'display':        # ('display', xform): displayAlignmentSteps -- state.xform
            ...                         #  holds this iteration's alignment; redraw
        elif ev[0] == 'message':        # ('message', 'warn' | 'disp', text): mrWarnDlg, or a
            ...                         #  mrMsgBox / disp (also in run.messages, in order)
        elif ev[0] == 'done':           # ('done', xform or None): computeAlignment's output
            break

``step()`` never touches Qt or ``mlr``; the one exception is the end, where the run calls
``state.request_refresh()`` (MATLAB's last refreshAlignDisplay) from the thread that called
``step()``. Stop Computing sets ``state.stop_computing_alignment``; the run looks at it where
MATLAB's while conditions do (before each iteration). A step that raises ends the run (``step()``
re-raises; while it iterates the state is left as before the run, the computing flag cleared).
Once the iterations have ended with the alignment kept, the state holds the whole new alignment
before the last phase (the volume resampled and corrected for Check Alignment) starts: a failure
there only warns, and ``close()`` then keeps the alignment (:meth:`AlignmentRun.close`).
"""

from __future__ import annotations

import numpy as np

from .. import mlab
from ..analysis.registration import est_motion3, voxel_size_scale
from ..io.matfile import is_empty
from . import numerics as nm

__all__ = ["AlignmentRun", "compute_alignment", "check_alignment", "mosaic_data",
           "joint_histogram", "QUESTION_TITLES", "QUESTION_TEXTS", "MINDISP", "MAX_DISP_LIMIT",
           "CB", "SC", "NZ_LIMIT", "PERMUTE_M", "MATLAB_VOXEL_RIGID"]

# computeAlignment.m's constants
MINDISP = 0.1            # displacement that ends the iterations
MAX_DISP_LIMIT = 50      # displacement taken as abnormal behaviour of the estimation
CB = 2.5                 # robust estimation's cutoff
SC = 2                   # robust estimation's scale
NZ_LIMIT = 16            # fewer slices than this: the first and last slices are replicated twice
PERMUTE_M = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])  # swaps x and y
_LIMIT = nm.ICC_LIMIT    # intensityContrastCorrection's threshold, for the reverse contrast scale

#: computeAlignment's rigid-body motion, for every run that does not say (``matlab=None``). False
#: (the default): estimated in millimetres -- estMotion3 gets the (reduced) source's voxel sizes
#: (analysis/registration.py est_motion3, ``voxel_size``) --, a rigid-body transformation whatever
#: the voxels' shape. True: in voxels, as MATLAB -- estMotion3 knows no voxel size, so its
#: rotation turns the voxel coordinates: with source voxels that are not cubes the alignment
#: computed is not a rigid-body transformation in millimetres and stops millimetres from the one
#: that is (docs/differences/mralign.md). With cubic voxels the two are the same call and the
#: same numbers; a run without Rigid-body Alignment is not concerned.
MATLAB_VOXEL_RIGID = False

#: questdlg's titles, by the question's key
QUESTION_TITLES = {
    "rigid_after_nonrigid": "Rigid body after non-rigid body",
    "abnormal_displacement": "Continue Iterating?",
    "max_iterations": "WARNING",
    "keep_xform": "Keep Computed Xform ?",
}
#: the questions' fixed texts (abnormal_displacement and max_iterations are built with numbers)
QUESTION_TEXTS = {
    "rigid_after_nonrigid": "Non-rigid body has previously been performed and current xform might "
                            "include non-rigid body transformations. Are you sure you want to "
                            "continue ?",
    "keep_xform": "Do you want to keep the newly computed xform ?",
}
_YES_NO = ("Yes", "No")
_WAIT_IC = "Please wait: interpolating slices, correcting intensity & contrast..."
_NO_ANSWER = object()


def _mm(A, B):
    """Small matrix products with the products added in order (numerics._mm)."""
    return nm._mm(A, B)


def _mldivide(A, B):
    """MATLAB's ``A \\ B`` for a square A (LU with partial pivoting)."""
    return np.linalg.solve(np.asarray(A, dtype=float), np.asarray(B, dtype=float))


def _mrdivide(A, B):
    """MATLAB's ``A / B`` = ``(B' \\ A')'``."""
    return np.linalg.solve(np.asarray(B, dtype=float).T, np.asarray(A, dtype=float).T).T


def _get_gui_xform(state, xform=None) -> np.ndarray:
    """getGuiXform.m (a private copy of align/manual.py's ``get_gui_xform``, the same
    operations): the rotation rotX, rotY, rotZ (degrees) about the volume voxel ``ALIGN.xform *
    [inplaneSize/2 1]``, then the translation -- ``transXform * inv(prerotXform) * rotXform *
    prerotXform`` left to right, ``prerotXform(:,4) = -volCenter`` (its (4,4) -1 too).
    ``xform``: the ALIGN.xform to use instead of ``state.xform`` (the end of a run computes the
    new guiXform before it assigns the two)."""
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
    vol_center = np.asarray(state.xform if xform is None else xform, dtype=float) @ inp_center
    prerot = np.eye(4)
    prerot[:, 3] = -vol_center
    trans_xform = np.eye(4)
    trans_xform[:3, 3] = trans
    return ((trans_xform @ np.linalg.inv(prerot)) @ rot_xform) @ prerot


def _pad_slices(a):
    """``cat(3, a(:,:,1), a(:,:,1), a, a(:,:,end), a(:,:,end))``."""
    return np.concatenate([a[:, :, :1], a[:, :, :1], a, a[:, :, -1:], a[:, :, -1:]], axis=2)


def _nonzero_mask(a):
    """``m = a; m(isnan(m)) = 0; m = logical(m)``."""
    return (a != 0) & ~np.isnan(a)


def _norm3(v) -> float:
    """MATLAB's ``norm`` of a 3-vector (sqrt of the sum of squares)."""
    v = np.asarray(v, dtype=float).ravel()
    return float(np.sqrt(np.sum(v * v)))


def _sizes_text(sizes) -> str:
    """Voxel sizes as '1.5 x 1.5 x 4.5': num2str's text of each, with more digits when that
    shows sizes that differ as equal (2, 2 and 2.00003 are not cubes)."""
    values = [float(s) for s in np.ravel(sizes)]
    texts = [mlab.num2str(v) for v in values]
    if len(set(texts)) < len(set(values)):
        texts = ["%.9g" % v for v in values]
    return " x ".join(texts)


def _estimation_voxel_size(voxel_size, reduction_matrix):
    """The sizes of the voxels estMotion3 works on -- the source's ``voxel_size`` times the
    diagonal of its reduction matrix (mrReduceVolume reduces each dimension by its own factor)
    -- and whether a rigid-body motion needs them: ``(sizes, None)`` when they are not cubes,
    ``(None, None)`` when they are (analysis/registration.py ``voxel_size_scale``: MATLAB's
    estimate in voxels is a rigid-body motion then), ``(None, text)`` when the source has no
    usable voxel sizes (``text``: what it has)."""
    if voxel_size is None or is_empty(voxel_size):
        return None, "none"
    try:
        sizes = np.abs(np.asarray(voxel_size, dtype=float).ravel())
    except (TypeError, ValueError):
        return None, str(voxel_size)
    text = _sizes_text(sizes)
    if sizes.size != 3:
        return None, text
    reduced = sizes * np.asarray(np.diag(reduction_matrix), dtype=float)[:3]
    try:
        cubes = voxel_size_scale(reduced) is None
    except ValueError:
        return None, text
    return (None, None) if cubes else (reduced, None)


def _millimetres_message(sizes, reduced) -> str:
    """What a run says once when it estimates its rigid-body motion with the voxel sizes."""
    return ("(computeAlignment) The source's voxels are not cubes (" + _sizes_text(sizes) + " mm"
            + (" after the reduction" if reduced else "") + "): the rigid-body motion is "
            "estimated in millimetres. MATLAB's mrAlign estimates it in voxels, which is not a "
            "rigid-body motion with such voxels (in a script, matlab=True reproduces MATLAB).")


def _no_voxel_size_message(what) -> str:
    """What a run says once when the source's voxel sizes cannot be used."""
    return ("(computeAlignment) The source's voxel sizes (" + what + ") cannot be used: the "
            "rigid-body motion is estimated in voxels, as MATLAB's mrAlign estimates it -- a "
            "rigid-body motion in millimetres only if the voxels are cubes.")


class AlignmentRun:
    """computeAlignment.m (``computeAlignment(resolution, handles)``) as a run that can be
    resumed: the protocol is in the module's docstring. Every step of MATLAB's function, in its
    order:

    * the refusals: an alignment already computing, no source or destination volume, no xform
      (mrWarnDlg's texts, 'done' None);
    * the minimum voxel sizes: fine -- the destination not reduced (0), the source to
      ``min_fine_voxel_size`` (``min_epi_fine_voxel_size`` with Reverse Contrast); coarse --
      both to ``min_coarse_voxel_size`` (``min_epi_coarse_voxel_size``);
    * ``oldXform``, the fields' old translation and rotation, ``xform = guiXform * xform``; the
      question when a rigid-body alignment follows a non-rigid one ('No' ends the run);
    * the destination reduced (mrReduceVolume); the Ignore Zero Voxels mask of the source taken
      before its intensity correction; the source's intensity/contrast correction on the whole
      volume, then reduced; ``xform = volumeReductionMatrix \\ xform * inplanesReductionMatrix``,
      the crop divided by the reduction factor (floor), the mask reduced (``mask+0``, ``> .8``);
      Reverse Contrast: the source times ``pi/4`` and negated; fewer than 16 slices: the first
      and last slices twice on each side (the crop's z + 2);
    * the iterations: each resamples the destination at ``xform`` (interpVolume), pads, masks
      the voxels zero or NaN in either volume, corrects its intensity (a failure warns 'A
      problem has occurred during intensity/contrast correction. <message>. Aborting ...' and
      keeps the old xform), scales it for Reverse Contrast, estimates the motion (estMotion3:
      rigid / robust / phase per the options, the crop, CB 2.5, SC 2, the mask -- and, for a
      rigid-body motion on voxels that are not cubes, their sizes: below), swaps x and y
      (``permuteM * M * permuteM``), ``xform = xform * M`` and ``maxdisp = norm(size' -
      M(1:3,1:3)*size') + norm(M(1:3,4))``; with Display Alignment Steps ``state.xform`` is
      set to the alignment so far and a 'display' event asks for a redraw; a displacement over
      50 asks 'Continue Iterating?' ('No' keeps the old xform); until ``maxdisp <= 0.1`` or
      ``n_iter`` iterations -- then 'Maximum number of iterations (200) reached.' asks whether
      to go on (MATLAB asks it also when the last iteration converged);
    * Stop Computing: 'Do you want to keep the newly computed xform ?';
    * kept: oldXform, the old fields, the new ``xform`` with the fields set to 0 and
      ``gui_xform`` recomputed (assigned together, before anything waits), ``xform_is_rigid_body``;
      then the volume resampled and corrected again for Check Alignment (``corrected_volume``;
      ``corrected_inplanes`` the source as corrected above), ``reversed_contrast`` and
      ``xform_ic_correction``; not kept: the old xform back. Reverse Contrast and Ignore Zero
      Voxels are read once, at the start (MATLAB re-reads them every iteration; Rigid-body,
      Robust and Display Alignment Steps are read every iteration, as MATLAB's).

    Fixed (docs/differences_mralign_compute.md): an error half way through leaves no alignment
    marked as computing for ever, and the xform as before the run (MATLAB's flag stays set --
    every later computeAlignment refuses -- and a displayed step stays in ALIGN.xform); MATLAB
    sets the new xform before its slow final resampling and resets the fields and guiXform only
    after it, so a redraw meanwhile, or a failure there (MATLAB stops), applies the fields' manual
    rotation twice -- here the whole alignment is in the state first, and a failure of the final
    resampling or intensity correction only warns (the corrected volumes cleared, Check Alignment
    recomputes them); a Reverse Contrast or Ignore Zero Voxels switched during a run takes effect
    at the next run (MATLAB fails on an undefined ``limit`` / ``inplanesMask``, or keeps a stale
    mask).

    Fixed, with a switch (``matlab=True``, or :data:`MATLAB_VOXEL_RIGID` for every run; docs/
    differences/mralign.md): **the rigid-body motion is estimated in millimetres.** MATLAB's
    estMotion3 gets no voxel size, so with Rigid-body Alignment each step is a rotation and a
    translation of the (reduced) source's *voxel coordinates*, and so is everything a run adds
    to the alignment it started from. With cubic voxels that is a rigid-body motion; with
    others -- a thick-slice inplane anatomy, a run aligned directly -- it is not, and the run
    converges to the nearest thing a rotation of voxel indices can do: measured on a phantom,
    1 to 3.5 mm from the true rigid-body alignment at the source's corners for a tilt of 3
    degrees, where cubic voxels end at 0.3 mm. Here estMotion3 gets the sizes of the voxels it
    works on (the source's ``inplane_voxel_size`` times the reduction factors) whenever they
    are not cubes and Rigid-body Alignment is on, and estimates the same rotation and
    translation in units of length (analysis/registration.py est_motion3, ``voxel_size``): what
    a run adds is then a rigid-body transformation in millimetres. The run says so once
    ('disp'). Cubic voxels (equal to registration.VOXEL_SIZE_TOLERANCE): MATLAB's call and
    MATLAB's numbers, bit for bit; without Rigid-body Alignment: no difference (an affine
    motion is the same fit in either unit). :attr:`voxel_size` holds the sizes used (None:
    estimated in voxels). ``maxdisp`` and its 0.1 threshold stay in voxels, as MATLAB's."""

    def __init__(self, state, resolution: str = "fine", *, matlab=None):
        self.state = state
        self.resolution = resolution
        self.matlab = MATLAB_VOXEL_RIGID if matlab is None else bool(matlab)
        self.voxel_size = None            # the voxel sizes given to estMotion3 (None: in voxels)
        self.messages: list = []          # ('warn' | 'disp', text), in MATLAB's order
        self.iterations = 0               # iterations computed in all
        self.maxdisp = None               # the last iteration's displacement
        self.last_question = None         # (key, title, text, choices, default)
        self.result = None
        self.finished = False
        self._pending = None
        self._answer = _NO_ANSWER
        self._buffer: list = []           # messages from inside the numerical functions
        self._kept = None                 # the new alignment, once it is in the state
        self._gen = self._run()

    # -- protocol ------------------------------------------------------------------------------
    def step(self):
        """Compute until the caller is needed; returns the next event (module docstring). After
        'done', every further call returns the same 'done' event."""
        if self.finished:
            return ("done", self.result)
        send = None
        if self._pending is not None:
            if self._answer is _NO_ANSWER:
                raise RuntimeError("AlignmentRun: answer() the question before the next step()")
            send, self._answer, self._pending = self._answer, _NO_ANSWER, None
        try:
            ev = self._gen.send(send)
        except StopIteration as stop:
            self.finished = True
            self.result = stop.value
            return ("done", self.result)
        except BaseException:
            self.finished = True
            if self._kept is not None:          # (the alignment was already kept: close())
                self.result = np.array(self._kept, dtype=float)
            raise
        if ev[0] == "question":
            self._pending = ev
        return ev

    def answer(self, choice) -> None:
        """The answer to the question the last step returned (one of its choices; '' or None for
        a questdlg closed with its close button: MATLAB's empty answer)."""
        if self._pending is None:
            raise RuntimeError("AlignmentRun: no question is waiting for an answer")
        self._answer = "" if choice is None else choice

    def close(self) -> None:
        """Abandon the run (the window closed). While it iterates or asks a question the state
        is left as before the run. Once the iterations have ended with the alignment kept (the
        last phase: the volume resampled and corrected again for Check Alignment), the new
        alignment stays -- it is complete, the fields at 0 and guiXform recomputed with it --
        and only the corrected volumes are not made (Show Mosaic recomputes them); the 'done'
        that ``step()`` returns after that carries the new xform, as the finished run's
        would."""
        if not self.finished:
            self._gen.close()
            self.finished = True
            if self._kept is not None:
                self.result = np.array(self._kept, dtype=float)

    # -- helpers -------------------------------------------------------------------------------
    def _message(self, kind, text):
        self.messages.append((kind, text))
        return ("message", kind, text)

    def _collect(self, text):
        """The disp of the numerical functions (fminsearch's, intensityContrastCorrection's)."""
        self._buffer.append(text)

    def _flush(self):
        out, self._buffer = self._buffer, []
        return [self._message("disp", t) for t in out]

    def _question(self, key, text):
        self.last_question = (key, QUESTION_TITLES[key], text, _YES_NO, "No")
        return ("question", key, text, _YES_NO, "No")

    # -- computeAlignment.m ----------------------------------------------------------------------
    def _run(self):
        st = self.state
        if st.currently_computing_alignment:
            yield self._message("warn", "(computeAlignment) An alignment is already being computed")
            return None
        if is_empty(st.volume) or is_empty(st.inplanes):
            yield self._message("warn", "(computeAlignment) Load source and destination volumes "
                                        "before computing alignment")
            return None
        if is_empty(st.xform):
            yield self._message("warn", "(computeAlignment) Initialize aligment or load a "
                                        "previously saved alignment before computing.")
            return None
        reverse = bool(st.reverse_contrast_alignment)
        if self.resolution == "fine":
            min_volume_voxel = 0
            min_inplane_voxel = st.min_epi_fine_voxel_size if reverse else st.min_fine_voxel_size
        elif self.resolution == "coarse":
            min_volume_voxel = st.min_epi_coarse_voxel_size if reverse else st.min_coarse_voxel_size
            min_inplane_voxel = min_volume_voxel
        else:
            raise ValueError(f"computeAlignment: resolution {self.resolution!r} ('fine' or "
                             "'coarse')")
        crop = None if is_empty(st.crop) else np.array(st.crop, dtype=float).reshape(2, 3)
        old_xform = np.array(st.xform, dtype=float)
        old_trans = st.gui.get_values("trans")
        old_rot = st.gui.get_values("rot")
        xform = _mm(st.gui_xform, st.xform)
        if st.rigid_body_alignment and not st.xform_is_rigid_body:
            answer = yield self._question("rigid_after_nonrigid",
                                          QUESTION_TEXTS["rigid_after_nonrigid"])
            if answer == "No":
                return None

        # reduce the destination, if needed
        text = nm.reduction_message(st.volume_voxel_size, min_volume_voxel, "Volume")
        if text is not None:
            yield self._message("disp", text)
        volume, vol_rm = nm.mr_reduce_volume(st.volume, st.volume_voxel_size, min_volume_voxel,
                                             "Volume", disp=self._collect)
        self._buffer.clear()
        ignore_zero = bool(st.ignore_zero_voxels)
        # the mask is computed before the intensity/contrast correction
        inplanes_mask = _nonzero_mask(np.asarray(st.inplanes)) if ignore_zero else None

        # intensity & contrast of the source (better on the whole source), then reduced
        yield self._message("disp", _WAIT_IC)
        inp_ic = nm.intensity_contrast_correction(st.inplanes, crop, disp=self._collect)
        for ev in self._flush():
            yield ev
        text = nm.reduction_message(st.inplane_voxel_size, min_inplane_voxel, "Inplanes")
        if text is not None:
            yield self._message("disp", text)
        inp_ic, inp_rm = nm.mr_reduce_volume(inp_ic, st.inplane_voxel_size, min_inplane_voxel,
                                             "Inplanes", disp=self._collect)
        self._buffer.clear()
        xform = _mm(_mldivide(vol_rm, xform), inp_rm)
        # The sizes of the voxels the motion is estimated on, for a rigid-body motion in
        # millimetres: None with cubes -- then estMotion3 is called exactly as MATLAB calls it --,
        # with matlab=True, and for a source without usable voxel sizes (said once).
        est_voxel_size, no_voxel_size = None, None
        if not self.matlab:
            est_voxel_size, no_voxel_size = _estimation_voxel_size(st.inplane_voxel_size, inp_rm)
        notice = None                     # said once, at the first rigid-body step
        if est_voxel_size is not None:
            notice = _millimetres_message(est_voxel_size, not np.array_equal(inp_rm, np.eye(4)))
        elif no_voxel_size is not None:
            notice = _no_voxel_size_message(no_voxel_size)
        if crop is not None:
            factor = np.diag(inp_rm)[:3]
            crop = np.floor(crop / factor[None, :])
        if ignore_zero:
            text = nm.reduction_message(st.inplane_voxel_size, min_inplane_voxel, "Mask")
            if text is not None:
                yield self._message("disp", text)
                reduced, _ = nm.mr_reduce_volume(inplanes_mask.astype(float),
                                                 st.inplane_voxel_size, min_inplane_voxel, "Mask",
                                                 disp=self._collect)
                self._buffer.clear()
                inplanes_mask = reduced > .8      # (exclude voxels mixed with zeros)
        if reverse:
            inp_ic *= np.pi / _LIMIT
            np.negative(inp_ic, out=inp_ic)

        # too few slices: replicate the first and last ones (the derivatives lose 2 on each side)
        inplanes_size = tuple(int(s) for s in inp_ic.shape[:3])
        padded = inplanes_size[2] < NZ_LIMIT
        if padded:
            yield self._message("disp", f"Only {inp_ic.shape[2]} slices. Padding by replicating "
                                        "first and last slice.")
            inp_ic = _pad_slices(inp_ic)
            if ignore_zero:
                inplanes_mask = _pad_slices(inplanes_mask)
            if crop is not None:
                crop[:, 2] = crop[:, 2] + 2

        # iterate until the approximate maximum displacement is under MINDISP or NIter iterations
        keep_iterating = "Yes"
        maxdisp = MINDISP + 1
        max_iter = st.n_iter
        st.currently_computing_alignment = True
        st.stop_computing_alignment = False
        save_new = "Yes"
        completed = False
        try:
            while keep_iterating == "Yes" and not st.stop_computing_alignment:
                niter = 0
                yield ("progress", 0.0, "Computing alignment...")
                while (((maxdisp > MINDISP) and (niter < max_iter)) or niter == 0) \
                        and not st.stop_computing_alignment:
                    niter += 1
                    self.iterations += 1
                    # (mrWaitBar(niter/maxIter): NIter 0 or less still runs one iteration, as
                    # MATLAB's niter == 0 clause does; its bar shows full instead of 1/0)
                    yield ("progress", niter / max_iter if max_iter > 0 else 1.0,
                           "Computing alignment...")
                    vol_interp = nm.interp_volume(volume, xform, inplanes_size)
                    if padded:
                        vol_interp = _pad_slices(vol_interp)
                    mask = None
                    if ignore_zero:
                        mask = _nonzero_mask(vol_interp) & inplanes_mask
                    try:
                        vol_ic = nm.intensity_contrast_correction(vol_interp, crop,
                                                                  disp=self._collect,
                                                                  overwrite_input=True)
                    except Exception as exc:  # noqa: BLE001  (MATLAB's catch of any error)
                        del vol_interp
                        for ev in self._flush():
                            yield ev
                        yield self._message("warn", "A problem has occurred during "
                                                    "intensity/contrast correction. "
                                                    f"{exc}. Aborting ...")
                        save_new = "No"
                        break
                    del vol_interp
                    for ev in self._flush():
                        yield ev
                    if reverse:
                        vol_ic *= np.pi / _LIMIT
                    rigid = bool(st.rigid_body_alignment)
                    extra = {}
                    if rigid:
                        # a rigid-body motion on voxels that are not cubes is estimated in
                        # millimetres: their sizes go to estMotion3 (MATLAB's call otherwise)
                        if est_voxel_size is not None:
                            extra["voxel_size"] = est_voxel_size
                            self.voxel_size = np.array(est_voxel_size, dtype=float)
                        if notice is not None:
                            yield self._message("disp", notice)
                            notice = None
                    M = est_motion3(inp_ic, vol_ic, rigid, bool(st.robust_alignment), reverse,
                                    crop, CB, SC, mask, **extra)
                    del vol_ic, mask
                    # estMotion3's [y,x,z]: swap x and y on both sides
                    M = _mm(_mm(PERMUTE_M, M), PERMUTE_M)
                    xform = _mm(xform, M)
                    size_v = np.asarray(inplanes_size, dtype=float)
                    maxdisp = _norm3(size_v - _mm(M[:3, :3], size_v[:, None]).ravel()) \
                        + _norm3(M[:3, 3])
                    self.maxdisp = maxdisp
                    if st.display_alignment_steps:
                        st.xform = _mrdivide(_mm(_mldivide(st.gui_xform, vol_rm), xform), inp_rm)
                        yield ("display", st.xform)
                    if maxdisp > MAX_DISP_LIMIT:
                        text = ("The estimated displacement seems abnormally large ("
                                + mlab.num2str(maxdisp) + "mm). "
                                + "If problem persists, try Ignoring zero voxels or switching "
                                  "off Robust alignment. "
                                + "Do you want to continue iterating? ")
                        keep_iterating = yield self._question("abnormal_displacement", text)
                        if keep_iterating == "No":
                            save_new = "No"
                            break
                if niter == max_iter:
                    yield ("progress", None, "")
                    text = (f"Maximum number of iterations ({mlab.num2str(max_iter)}) reached.\n"
                            "Continue Iterating?")
                    keep_iterating = yield self._question("max_iterations", text)
                else:
                    yield ("progress", None, "")
                    keep_iterating = "No"
            st.currently_computing_alignment = False
            if st.stop_computing_alignment:
                st.stop_computing_alignment = False
                save_new = yield self._question("keep_xform", QUESTION_TEXTS["keep_xform"])
            completed = True
        finally:
            if not completed:
                # an error, or the run abandoned: as before the run (MATLAB leaves its flag set)
                st.currently_computing_alignment = False
                st.stop_computing_alignment = False
                st.xform = old_xform

        if save_new == "Yes":
            # The new alignment first, whole, before anything that waits or can fail: xform now
            # holds the fields' manual rotation / translation, so the fields go to 0 and guiXform
            # is recomputed with it, the two assigned back to back -- a redraw during the slow
            # part below, an abandoned run (close) or an error there never sees guiXform * xform
            # apply the manual transform twice (MATLAB resets the fields only at its very end).
            # MATLAB's order otherwise: getGuiXform reads the zeroed fields and the new xform.
            new_xform = _mrdivide(_mm(vol_rm, xform), inp_rm)
            st.corrected_volume = None              # (the old ones belong to the old alignment)
            st.corrected_inplanes = None
            st.old_xform = old_xform
            st.old_gui_translation = old_trans
            st.old_gui_rotation = old_rot
            st.gui.set_values("rot", [0, 0, 0])
            st.gui.set_values("trans", [0, 0, 0])
            gui_xform = _get_gui_xform(st, new_xform)
            st.xform = new_xform
            st.gui_xform = gui_xform
            st.xform_is_rigid_body = bool(st.rigid_body_alignment)
            self._kept = np.array(new_xform, dtype=float)
            # then the volume resampled and corrected at the final xform, for Check Alignment
            # (a failure only warns: the alignment is complete, Show Mosaic recomputes them)
            yield self._message("disp", _WAIT_IC)
            corrected, failure, vol_interp = None, None, None
            try:
                vol_interp = nm.interp_volume(volume, xform, inplanes_size)
                if padded:
                    vol_interp = _pad_slices(vol_interp)
                corrected = nm.intensity_contrast_correction(vol_interp, crop, disp=self._collect,
                                                             overwrite_input=True)
            except Exception as exc:  # noqa: BLE001  (MATLAB stops here: fixed, see the class)
                corrected, failure = None, exc
            vol_interp = None
            for ev in self._flush():
                yield ev
            if failure is not None:
                yield self._message("warn", "(computeAlignment) The volume could not be "
                                            f"corrected at the new alignment ({failure}); the "
                                            "alignment is kept, Check Alignment will recompute "
                                            "it.")
            if corrected is not None:
                if reverse:
                    corrected *= np.pi / _LIMIT
                st.corrected_volume = corrected
                st.corrected_inplanes = inp_ic
            st.reversed_contrast = 1 if reverse else 0
            st.xform_ic_correction = np.array(st.xform, dtype=float)
        else:
            st.xform = old_xform
        output = np.array(st.xform, dtype=float)
        st.request_refresh()
        return output


def compute_alignment(state, resolution: str = "fine", ask=None, progress=None, on_display=None,
                      on_message=None, *, matlab=None):
    """``outputXform = computeAlignment(resolution, handles)`` run to its end at once (scripts,
    tests, the window without a worker thread): :class:`AlignmentRun` with MATLAB's questions
    answered by ``ask(key, text, choices, default) -> choice`` (default: the default button,
    'No'), its wait bar to ``progress(fraction, text)``, its displayed steps to
    ``on_display(xform)`` (default ``state.request_refresh()``) and its messages to
    ``on_message(kind, text)`` (default ``mlr.warn`` / ``mlr.disp``). ``matlab=True``: the
    rigid-body motion estimated in voxels, as MATLAB (None: :data:`MATLAB_VOXEL_RIGID`; it
    matters only for a source whose voxels are not cubes). Returns the output xform (None when
    the run did not start or was declined)."""
    run = AlignmentRun(state, resolution, matlab=matlab)
    while True:
        ev = run.step()
        kind = ev[0]
        if kind == "question":
            _, key, text, choices, default = ev
            run.answer(default if ask is None else ask(key, text, choices, default))
        elif kind == "progress":
            if progress is not None:
                progress(ev[1], ev[2])
        elif kind == "display":
            if on_display is not None:
                on_display(ev[1])
            else:
                state.request_refresh()
        elif kind == "message":
            if on_message is not None:
                on_message(ev[1], ev[2])
            else:
                from ..core.mlr import mlr
                (mlr.warn if ev[1] == "warn" else mlr.disp)(ev[2])
        elif kind == "done":
            return ev[1]


def check_alignment(state, correction, *, disp=None):
    """``[inplanes, volume, mosaic] = checkAlignment(correction)``: the destination resampled
    at the inplanes' grid by ``guiXform * xform`` and a checkerboard of the two (imageMosaic).
    ``correction`` 0: none; 1: intensity/contrast correction of the source (on the whole source,
    then reduced to ``min_fine_voxel_size``) and of the resampled volume (with the crop divided
    by the reduction factor); 2: the same and Reverse Contrast (the source ``-inplanes*pi/4``,
    the volume ``*pi/4``; the source reduced to ``min_epi_fine_voxel_size``). The destination is
    never reduced (minimum 0). With a correction the results are kept for Show Mosaic:
    ``xform_ic_correction = guiXform*xform``, ``corrected_inplanes``, ``corrected_volume``,
    ``reversed_contrast = correction-1``. MATLAB's message boxes go to ``disp`` (default
    ``mlr.disp``)."""
    if disp is None:
        from ..core.mlr import mlr
        disp = mlr.disp
    st = state
    correction = int(correction)
    disp(_WAIT_IC)
    volume, vol_rm = nm.mr_reduce_volume(st.volume, st.volume_voxel_size, 0, "Volume", disp=disp)
    if correction:
        inplanes = nm.intensity_contrast_correction(st.inplanes, st.crop, disp=disp)
    else:
        inplanes = st.inplanes
    min_inplane = st.min_epi_fine_voxel_size if correction == 2 else st.min_fine_voxel_size
    inplanes, inp_rm = nm.mr_reduce_volume(inplanes, st.inplane_voxel_size, min_inplane,
                                           "Inplanes", disp=disp)
    xform = _mm(_mm(_mldivide(vol_rm, st.gui_xform), st.xform), inp_rm)
    volume = nm.interp_volume(volume, xform, np.shape(inplanes)[:3])
    if correction:
        crop = st.crop
        if not is_empty(crop):
            factor = np.diag(inp_rm)[:3]
            crop = np.floor(np.array(crop, dtype=float).reshape(2, 3) / factor[None, :])
        volume = nm.intensity_contrast_correction(volume, crop, disp=disp, overwrite_input=True)
        if correction == 2:
            inplanes = -np.asarray(inplanes) * (np.pi / _LIMIT)
            volume = volume * (np.pi / _LIMIT)
        st.xform_ic_correction = st.composed_xform
        st.corrected_inplanes = inplanes
        st.corrected_volume = volume
        st.reversed_contrast = correction - 1
    mosaic = nm.image_mosaic(volume, inplanes)
    return inplanes, volume, mosaic


def mosaic_data(state, *, disp=None):
    """showMosaicMenuItem_Callback's data: ``(inplanes, mosaic, volume, correction)`` for
    checkAlignmentGUI -- the volumes the last correction left (a computed alignment, or a check
    with correction) when they exist and ``xform_ic_correction`` is still ``guiXform * xform``
    (``isequal``), else :func:`check_alignment` with ``reversed_contrast + 1``. Warns and
    returns None without both volumes ('(mrAlignGUI) Load Volume and Load Inplanes before
    checking alignment.') or without an xform ('(mrAlignGUI) Load, Initialize, or Compute the
    alignment before checking it.')."""
    from ..core.mlr import mlr
    st = state
    if is_empty(st.volume) or is_empty(st.inplanes):
        mlr.warn("(mrAlignGUI) Load Volume and Load Inplanes before checking alignment.")
        return None
    if is_empty(st.xform):
        mlr.warn("(mrAlignGUI) Load, Initialize, or Compute the alignment before checking it.")
        return None
    same = (not is_empty(st.xform_ic_correction)
            and np.shape(st.xform_ic_correction) == (4, 4)
            and np.array_equal(np.asarray(st.xform_ic_correction, dtype=float),
                               st.composed_xform))
    if same and not is_empty(st.corrected_inplanes) and not is_empty(st.corrected_volume):
        inplanes = st.corrected_inplanes
        volume = st.corrected_volume
        mosaic = nm.image_mosaic(volume, inplanes)
    else:
        inplanes, volume, mosaic = check_alignment(st, int(st.reversed_contrast) + 1, disp=disp)
    return inplanes, mosaic, volume, int(st.reversed_contrast) + 1


def joint_histogram(state, *, matlab_xform: bool = False, disp=None):
    """jointHistogramMenuItem_Callback's histogram: ``flipud(hist2(inplanes,
    interpolatedVolume))`` (align/checkfig.py draws ``log`` of it), the destination resampled at
    the source's grid at full resolution (interpVolume). MATLAB fails here (it calls
    ``regInplanes``, which mrTools no longer has); fixed with interpVolume, and with the
    alignment shown -- ``guiXform * xform`` -- where MATLAB passes ``ALIGN.xform`` alone (the
    manual rotation and translation left out): ``matlab_xform=True`` uses ``xform``. Without
    both volumes: the Show Mosaic warning and None (MATLAB fails). The message box 'Wait while
    interpolating the inplanes...' goes to ``disp`` (default ``mlr.disp``)."""
    from ..core.mlr import mlr
    if disp is None:
        disp = mlr.disp
    st = state
    if is_empty(st.volume) or is_empty(st.inplanes):
        mlr.warn("(mrAlignGUI) Load Volume and Load Inplanes before checking alignment.")
        return None
    xform = np.asarray(st.xform, dtype=float) if matlab_xform else st.composed_xform
    disp("Wait while interpolating the inplanes...")
    inplanes = np.asarray(st.inplanes)
    interpolated = nm.interp_volume(st.volume, xform, inplanes.shape[:3])
    h, _widths, _bins = nm.hist2(inplanes, interpolated)
    return np.flipud(h)
