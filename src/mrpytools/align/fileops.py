"""mrAlign's File and Edit menus, Qt-free: loading the destination (volume) and source (inplane)
anatomies, saving the alignment into NIfTI headers, resampling, importing and exporting
alignments, Set Base Coordinate Frame, the TIFF, Quit and Preferences.

One function per mrAlignGUI.m callback (named after the menu item's Tag), the
:class:`~mrpytools.align.state.AlignState` first. ``path=None`` asks through ``mlr.ui`` as MATLAB
does (mlrGetPathStrDialog / putPathStrDialog: a file dialog started in pwd -- the volumeDirectory
preference for the destination, '~' in it the home folder as MATLAB's exist / chdir take it); a
script passes the path.

==================================================  ==========================================
mrAlignGUI.m                                        here
==================================================  ==========================================
loadVolMenuItem_Callback / mrAlignLoadVol           :func:`load_vol` / :func:`mr_align_load_vol`
loadInplaneMenuItem_Callback                        :func:`load_inplane`
loadSourceAsDestination_Callback                    :func:`load_source_as_destination`
saveAlignMenuItem_Callback                          :func:`save_align`
saveAlignToFileMenuItem_Callback                    :func:`save_align_to_file`
saveAlignedSourceMenuItem_Callback                  :func:`save_aligned_source`
saveResampledDestination_Callback                   :func:`save_resampled_destination`
importAlignMenuItem_Callback                        :func:`import_align`
composeAlignmentMenuItem_Callback                   :func:`compose_alignment`
importOldAlignMenuItem_Callback                     :func:`import_old_align`
importAlignFromFlirtMenuItem_Callback               :func:`import_align_from_flirt`
exportAlignMenuItem_Callback                        :func:`export_align`
exportOldAlignMenuItem_Callback                     :func:`export_old_align`
setBaseCoordinateFrameMenuItem_Callback             :func:`set_base_coordinate_frame`
writeTifMenuItem_Callback                           :func:`write_tif`
quitMenuItem_Callback                               :func:`quit_align` (:func:`get_fig_loc`)
prefMenu_Callback (mrEditPrefs)                     :func:`edit_preferences`
==================================================  ==========================================

(Export to mrLoadRet-4.5 and Export Talairach are in :mod:`.session_export`.)

Writing files -- data safety. ``state.read_only`` refuses every command here that writes an
image, header, alignment or .mat file, before any dialog (Edit > Preferences and the window
position saved at Quit still write ~/.mrDefaults.mat, as the main window does with --read-only).
A NIfTI header
is changed in place only through :func:`write_sform_into_header`: by default only the bytes of
the sform rows and sform_code (and the NIfTI magic) change -- every other byte of the file is
kept --, a .hdr file is written to a temporary file beside it and renamed onto it, a .nii's
348-byte header is rewritten with one write at the start of the file (the data are never
touched), and the header is read back and checked. Before any header is written every file the
command will write is checked (:func:`header_write_problem`: a readable NIfTI header, writable,
not compressed; the base .mat of Save Alignment / Set Base Coordinate Frame too: its folder
writable, an existing .mat writable -- MATLAB's save fails on a read-only one, where the rename
would replace it) -- none is written when one cannot be --, and each header's bytes are kept
before it is written: should a write fail half-way (its read-back check too) or the base .mat
not be saved, every header written is put back as it was. Save Alignment and Set Base
Coordinate Frame check that the file still has the layout it had when loaded, and a non-finite
sform is refused. A file chosen in a save dialog that exists read-only is refused too (MATLAB
fails on it). New images go through io/mlrimage.py
image_save (a temporary folder, moved into place when complete; 4-D frame by frame). A base
.mat is written by matfile.savemat (a temporary file renamed into place).

MATLAB's bugs fixed here (by default; ``matlab=True`` reproduces those that change a number or a
file), all listed in docs/differences.md ("mrAlign: File, Manual Alignment and Compute Alignment
menus, ..."):

* the header write (Save Alignment, Save Alignment to File(s), Set Base Coordinate Frame):
  MATLAB's mlrImageWriteNiftiHeader rebuilds the header from scratch (mlrImageGetNiftiHeader),
  resetting scl_slope / scl_inter to 1 / 0 -- the stored values of a scaled integer image change
  --, cal_min / cal_max, descrip, aux_file, intent, the slice-timing fields and toffset, and
  setting qform_code 1; here only the sform changes. The sform_code written is MATLAB's
  effective one (the volume's if it is above 1, else 1).
* Load: a cancelled 4-D frame dialog left MATLAB with the new file's path (and, for the
  destination, its base) but the previous image and header -- a later Save Alignment / Set Base
  Coordinate Frame then wrote the previous header into the new file; here nothing changes until
  the load succeeds. A destination .mat without a ``base`` variable crashed MATLAB (it is taken
  as no .mat); a single-slice destination crashed it (refused, as the source is). The corrected
  volumes of a previous Check Alignment are cleared when a new destination is loaded (MATLAB
  keeps them, and Show Mosaic can reuse them for the new destination). A destination without a
  .mat gets a base of its own: MATLAB sets only name, data, hdr and permutationMatrix of the
  existing ALIGN.volBase, so the previous destination's vol2mag, vol2tal and talInfo survive and
  are written by Save Alignment, Set Base Coordinate Frame, Export to mrLoadRet-4.5 and Export
  Talairach (wrong Talairach coordinates).
* the base .mat of Save Alignment / Set Base Coordinate Frame goes to ``<image>.mat`` -- the file
  Load reads -- where MATLAB names it after ``base.name`` (different when the .mat's base was
  saved under another name); MATLAB's ``eval('save <path> base')`` failed for a path with a blank.
* Save Alignment / Set Base Coordinate Frame replace ``<image>.mat`` whole (``save <path>
  base``, mrAlignGUI.m:562 / :954). When the image is a run of a session -- a MotionComp,
  Averages or Concatenation scan loaded to align its mean, mrTools' usual second step (or
  reloaded as destination) --, that file is the run's own, beside it in <group>/TSeries: motion
  compensation's evalstr, params and transforms (Plots > Motion Correction Matrices, viewGet
  'transforms'), an average's params, a concatenation's concatInfo. MATLAB replaces it by a file
  holding only ``base``, and that information is lost. Refused here, before anything is written
  (the header neither), when the existing file holds no ``base`` variable or is not a MAT file
  (:func:`base_mat_problem`); ``matlab=True`` overwrites it as MATLAB. An existing base .mat is
  replaced as in MATLAB.
* Save Alignment and Save Alignment to File(s) (mrAlignGUI.m:550-553 / :570-585) with a
  destination whose sform_code is not 1 or 3 -- the only codes mrLoadRet uses (viewGet.m:1101-1109
  scan2mag, :1987 base2mag) -- warn first (:func:`destination_frame_problem`; ``matlab=True``
  writes as MATLAB), and for code 0 refuse before anything is written. Code 0: the
  destination's sform reads as the identity (mlrImageReadNiftiHeader; mrAlignGUI.m:341), so
  MATLAB writes an sform that maps the source's voxels to the destination's *voxels*, not
  millimetres, with sform_code 1 (tens of millimetres off in mrLoadRet; Reload Source as
  Destination and Export to mrLoadRet-4.5 then copy that frame into every scan, with code 1).
  Codes 2 and 4 (SPM's / FSL's aligned-anatomy and MNI frames): the source keeps the code, which
  mrLoadRet does not use (a scan is then placed by the identity matrix, a base anatomy by its
  qform); the alignment is saved after the warning (it is right in that frame, for other
  programs).
* Save Resampled Source / Destination: MATLAB writes the source's base .mat into the current
  folder (Source; Destination fails before it); not written here (``matlab=True``: written for
  Save Resampled Source as MATLAB). 4-D sources are resampled and written frame by frame.
* Cancel in the second file of Import and Compose crashed MATLAB (it loads [] before its test);
  a second file without ``xform`` was composed with the first file's xform (variables of the
  first load persist); Import from mrAlign-4.2 called the undefined myErrorDlg for an invalid
  file. (Cancel in the other import dialogs returns quietly in MATLAB too -- R2025b's
  ``exist([],'file')`` is 0 --, and Cancel in Save Alignment to File(s) warns 'File  not
  found.' as MATLAB's does: recorded by mralignfile_check.)
"""

from __future__ import annotations

import os
import re
import shutil
import struct as _struct
import tempfile

import numpy as np

from .. import mlab
from ..core.mlr import mlr
from ..core.mlrutil import stripext
from ..core.prefs import get_pref
from ..core.viewget_analysis import MatlabError
from ..io import matfile
from ..io import nifti as nifti_io
from ..io.matfile import MatStruct, is_empty
from . import manual
from .manual import mldivide, reset_gui_xform, set_align_title

__all__ = ["load_vol", "mr_align_load_vol", "load_inplane", "load_source_as_destination",
           "save_align", "save_align_to_file", "save_aligned_source",
           "save_resampled_destination", "import_align", "compose_alignment", "import_old_align",
           "import_align_from_flirt", "export_align", "export_old_align",
           "set_base_coordinate_frame", "write_tif", "quit_align", "get_fig_loc",
           "edit_preferences", "write_sform_into_header", "get_path_str_dialog",
           "put_path_str_dialog", "refuse_read_only", "NIFTI_FILTER", "FRAME_DIALOG_TITLE",
           "CANONICAL_WARNING", "TALAIRACH_WARNING", "effective_sform_code", "base_mat_path",
           "header_write_problem", "base_mat_problem", "destination_frame_problem",
           "MENU_COMMANDS"]

#: mlrGetPathStrDialog's {'*.img;*.nii','NIFTI Files'} as a Qt filter (a name typed without an
#: extension gets '.img', as uiputfile appends the first pattern's)
NIFTI_FILTER = "NIFTI Files (*.img *.nii)"
FRAME_DIALOG_TITLE = "Choose which frame of 4D file. 0 for mean"
_FRAME_HELP = ("This volume is a 4D file, to display it as an anatomy you need to choose a "
               "particular time point or take the mean over all time points. Setting this value "
               "to 0 will compute the mean, otherwise you can select a particular timepoint to "
               "display")

#: mrAlignLoadVol's warnings for a destination without a .mat (MATLAB's concatenated texts)
CANONICAL_WARNING = (
    "Attention mrLoadRet users: This destination volume seems to be a canonical base volume "
    "(The qform is equal to the sform). We are treating it  as the main volume to which "
    "everything will be aligned. In particular, we are setting its qform to be the vol2mag. If "
    "this is correct, then you should save this by using Set Base Coordinate Frame in the File "
    "menu (and then you will not see this message again). If it is incorrect, you may want to "
    "reset the vol2mag.")
TALAIRACH_WARNING = (
    "Attention mrLoadRet users: This destination volume seems to be a canonical base volume "
    "with Talairach coordinates defined. Using the transformation of this volume to Talairach "
    "space (e.g. its s-form) as the base.vol2tal, and using its transformation to magnet space "
    "(e.g. its qform) as base.vol2mag. If this is not correct, then you need to fix the base "
    "structure in mrLoadRet.")
_NO_SFORM_VOLUME = (
    "(mrAlignGUI) No base coordinate frame (i.e. sform_code = 0) in the volume header. Usually "
    "this is because the volume is straight off the magnet and has never had its base "
    "coordinate frame set. If this is a canonical base volume which you wish to align inplanes "
    "to, you should Set Base Coordinate Frame from the File menu.")
_NO_SFORM_INPLANE = (
    "(mrAlignGUI) No base coordinate frame (i.e. sform_code = 0) in the inplane header. Usually "
    "this is because this inplane has not yet been aligned.")
_OLD_VERSION = ("(mrAlignGUI) This alignment file appears to correspond to an older version of "
                "mrAlign.")


# ==============================================================================================
# helpers: dialogs, read-only, MATLAB numbers
# ==============================================================================================
def _start_folder(start) -> str:
    """The folder a file dialog starts in (mlrGetPathStrDialog.m:20 / putPathStrDialog.m:18:
    ``if ~exist(startPathStr,'dir'), startPathStr = pwd; end``, then ``chdir(startPathStr)``,
    :36 / :31): ``start`` with '~' expanded -- MATLAB's exist and chdir take '~' as the home
    folder on macOS and Linux, so a volumeDirectory preference '~/data' in ~/.mrDefaults.mat
    works there --, pwd when it is empty or not a folder."""
    start = os.path.expanduser(os.fspath(start)) if start else ""
    if not start or not os.path.isdir(start):
        start = os.getcwd()
    return start


def get_path_str_dialog(start, title, filterspec=None, multiselect=False):
    """mlrGetPathStrDialog(startPath, title, filterspec, multiselect): uigetfile started in
    ``start`` ('~' expanded; pwd when that is not a folder: :func:`_start_folder`). Returns the
    full path -- a list with ``multiselect`` --, or None when cancelled."""
    start = _start_folder(start)
    got = mlr.ui.get_file(title, start_path=start, filterspec=filterspec,
                          multi_select=bool(multiselect))
    if got is None or (isinstance(got, (list, tuple)) and not got):
        return None
    if multiselect:
        got = [got] if isinstance(got, (str, os.PathLike)) else list(got)
        return [os.fspath(p) for p in got]
    return os.fspath(got)


def put_path_str_dialog(start, title, filterspec=None):
    """putPathStrDialog(startPath, title, filterspec): uiputfile started in ``start`` ('~'
    expanded; pwd when that is not a folder). Returns the full path, or None when cancelled."""
    start = _start_folder(start)
    got = mlr.ui.put_file(title, start_path=start, filterspec=filterspec)
    return os.fspath(got) if got else None


def refuse_read_only(state, what, target=None) -> bool:
    """True (after a warning) when ``state.read_only`` forbids the command ``what``, which
    would write ``target``."""
    if not getattr(state, "read_only", False):
        return False
    where = f" ({target})" if target else ""
    mlr.warn(f"(mrAlign) Read-only: {what} writes files{where}; nothing was written")
    return True


def _code(x) -> float:
    if x is None or is_empty(x):
        return 0.0
    return float(np.ravel(np.asarray(x, dtype=float))[0])


def _rank(m) -> int:
    """MATLAB's ``rank(A)``: singular values above ``max(size(A)) * eps(max(s))``."""
    a = np.asarray(m, dtype=float)
    if a.size == 0:
        return 0
    if not np.all(np.isfinite(a)):
        return 0                                   # (MATLAB's svd refuses NaN / Inf)
    s = np.linalg.svd(a, compute_uv=False)
    tol = max(a.shape) * mlab.eps_of(float(s.max()))
    return int(np.sum(s > tol))


def _matlab_size(a) -> tuple:
    """MATLAB's size(): trailing singleton dimensions beyond 2 dropped."""
    s = list(np.shape(a))
    while len(s) > 2 and s[-1] == 1:
        s.pop()
    return tuple(int(x) for x in s)


def _pixdim3(hdr) -> np.ndarray:
    """``hdr.pixdim([2 3 4])``."""
    return np.asarray(hdr.pixdim, dtype=float).ravel()[1:4].copy()


def effective_sform_code(code) -> float:
    """The sform_code MATLAB's mlrImageWriteNiftiHeader writes for a header whose sform_code is
    ``code``: mlrImageGetNiftiHeader sets 1 for any sform and keeps the header's code only when
    it is above 1."""
    c = _code(code)
    return c if c > 1 else 1.0


def _clip_range(image):
    from .numerics import clip_range
    return np.asarray(clip_range(image), dtype=float).ravel()


def _interp_volume(vol, xform, out_size):
    from .numerics import interp_volume
    return interp_volume(vol, xform, tuple(int(x) for x in out_size))


# ==============================================================================================
# headers
# ==============================================================================================
def _nifti_names(path):
    single, hdr_name, img_name = nifti_io.nifti_paths(os.fspath(path))
    return bool(single), hdr_name, img_name


def _read_header_bytes(path) -> bytes:
    """The header bytes of a NIfTI file: the whole .hdr file of a pair, the first 348 bytes of a
    .nii."""
    single, hdr_name, _ = _nifti_names(path)
    with open(hdr_name, "rb") as f:
        raw = f.read(348) if single else f.read()
    if len(raw) < 348:
        raise ValueError(f"{hdr_name}: file too short for a NIfTI-1 header")
    return raw


def _endian(raw) -> str:
    for e in ("<", ">"):
        if _struct.unpack_from(e + "i", raw, 0)[0] == 348:
            return e
    raise ValueError("Incorrect header size (should be 348 bytes)")


def _patched_header(raw, sform, sform_code, single) -> bytes:
    """``raw`` (the file's header bytes) with sform_code (bytes 254-255), srow_x/y/z (280-327)
    and the magic (344-347, 'n+1' / 'ni1' as MATLAB's cbiWriteNiftiHeader writes it) replaced;
    every other byte kept."""
    e = _endian(raw)
    b = bytearray(raw)
    _struct.pack_into(e + "h", b, 254, int(round(float(sform_code))))
    rows = np.asarray(sform, dtype=float).reshape(4, 4)[:3, :].ravel()
    _struct.pack_into(e + "12f", b, 280, *[float(x) for x in rows])
    b[344:348] = b"n+1\x00" if single else b"ni1\x00"
    return bytes(b)


def _cbi_header_bytes(h, path) -> bytes:
    """What MATLAB's cbiWriteNiftiHeader(h, path) writes: the 348 bytes of the header struct
    ``h`` (magic set from the file name, h.endian's byte order)."""
    single, hdr_name, img_name = _nifti_names(path)
    h = h.copy(deep=False)
    h.single_file, h.hdr_name, h.img_name = float(single), hdr_name, img_name
    h.magic = ("n+1" if single else "ni1") + "\x00"
    return nifti_io._header_bytes(h, nifti_io._endian_code(h))


def _mlr_image_write_nifti_header_bytes(hdr, path) -> bytes:
    """What MATLAB's mlrImageWriteNiftiHeader(hdr, path) writes: the header rebuilt by
    mlrImageHeaderSave -> mlrImageGetNiftiHeader (dim, pixdim, qform and sform set again; only
    datatype, endian, bitpix, vox_offset, xyzt_units and pixdim copied), then
    cbiWriteNiftiHeader."""
    from ..io import mlrimage
    rebuilt = mlrimage.get_nifti_header(hdr)
    if rebuilt is None:
        raise MatlabError("(mlrImageHeaderSave) Invalid header")
    return _cbi_header_bytes(rebuilt, path)


def _put_header_bytes(path, data, *, truncate=False):
    """Write header bytes into the file of ``path``: a .nii's first 348 bytes in place (one
    write; the data are not touched), a .hdr through a temporary file beside it renamed onto it
    (with ``truncate`` the .hdr becomes exactly ``data``, as MATLAB's fopen 'w' leaves it;
    otherwise any bytes after the 348 are kept). Symbolic links are written through."""
    single, hdr_name, _ = _nifti_names(path)
    real = os.path.realpath(hdr_name)
    if single:
        if len(data) != 348:
            data = bytes(data[:348])
        with open(real, "r+b") as f:
            f.seek(0)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        return real
    with open(real, "rb") as f:
        old = f.read()
    new = bytes(data[:348]) if truncate else bytes(data[:348]) + old[348:]
    fd, tmp = tempfile.mkstemp(prefix=".mrpy_", suffix=".hdr", dir=os.path.dirname(real))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(new)
            f.flush()
            os.fsync(f.fileno())
        try:
            shutil.copymode(real, tmp)
        except OSError:
            pass
        os.replace(tmp, real)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return real


def _check_written(path, sform, sform_code):
    """Read the header back: its sform and sform_code must be the ones written (float32)."""
    h = nifti_io.read_header(path)
    want = np.asarray(sform, dtype=float).reshape(4, 4)[:3, :].astype(np.float32).astype(float)
    got = np.vstack([np.ravel(h.srow_x), np.ravel(h.srow_y), np.ravel(h.srow_z)])
    if int(round(float(h.sform_code))) != int(round(float(sform_code))) or \
            not np.array_equal(got, want):
        raise OSError(f"the header of {path} does not read back as written")


def write_sform_into_header(path, sform, sform_code, *, matlab_header=None):
    """Write ``sform`` and ``sform_code`` into the NIfTI header of the file ``path``.

    Default: only the bytes of srow_x/y/z and sform_code change (and the magic is the NIfTI one
    for the file type, as MATLAB writes it); every other byte of the header -- scl_slope,
    descrip, the qform, the slice-timing fields, the unused Analyze bytes -- stays as it is, and
    the header is read back and checked. ``matlab_header``: MATLAB's way instead -- these
    348 bytes (:func:`_mlr_image_write_nifti_header_bytes` or :func:`_cbi_header_bytes`)
    replace the header (a .hdr file then has exactly 348 bytes, as MATLAB leaves it). Returns
    the header file written."""
    single, _, _ = _nifti_names(path)
    if matlab_header is not None:
        return _put_header_bytes(path, matlab_header, truncate=True)
    if not np.all(np.isfinite(np.asarray(sform, dtype=float))):
        raise ValueError(f"(mrAlign) the sform for {path} is not finite (NaN or Inf: a singular "
                         "transform); nothing was written")
    raw = _read_header_bytes(path)
    written = _put_header_bytes(path, _patched_header(raw, sform, sform_code, single))
    _check_written(path, sform, sform_code)
    return written


def header_write_problem(path):
    """Why the NIfTI header of ``path`` cannot be written safely, or None: it must read as a
    NIfTI-1 header, not be compressed (.gz: MATLAB fails half-way too), and its header file (and,
    for a .hdr, its folder: the temporary file) must be writable. Checked for every file before
    the first one is written."""
    path = os.fspath(path)
    if path.endswith((".gz", ".Z")):
        return f"{path} is compressed (MATLAB cannot write its header either)"
    try:
        single, hdr_name, _ = _nifti_names(path)
        nifti_io.read_header(path)
    except (OSError, ValueError) as e:
        return f"{path}: {e}"
    real = os.path.realpath(hdr_name)
    if not os.access(real, os.W_OK):
        return f"{hdr_name} is not writable"
    if not single and not os.access(os.path.dirname(real), os.W_OK):
        return f"the folder of {hdr_name} is not writable"
    return None


def _same_layout(hdr_a, hdr_b) -> bool:
    """Two headers describe the same data layout (dim, datatype, vox_offset)."""
    try:
        return (np.array_equal(np.ravel(hdr_a.dim)[:5].astype(float),
                               np.ravel(hdr_b.dim)[:5].astype(float))
                and float(hdr_a.datatype) == float(hdr_b.datatype)
                and float(hdr_a.vox_offset) == float(hdr_b.vox_offset))
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def _header_key(path) -> str:
    """The real path of the file holding the header of ``path`` (a pair's .hdr): two names of
    one header file -- x.img and x.hdr, a link -- are one key."""
    return os.path.realpath(_nifti_names(path)[1])


def _header_backup(path) -> bytes:
    """What :func:`_put_header_back` writes back: the whole .hdr file of a pair, a .nii's first
    348 bytes -- taken before a header is written, so that a command that fails half-way can
    leave every file as it was."""
    return _read_header_bytes(path)


def _put_header_back(path, original) -> None:
    """``original`` (:func:`_header_backup`'s bytes) written back as the header of ``path``: a
    .nii's first 348 bytes in place, a .hdr file whole -- also the bytes after its 348, which
    MATLAB's way drops -- through a temporary file renamed onto it; read back and compared
    (OSError when it does not read back as it was)."""
    single, hdr_name, _ = _nifti_names(path)
    real = os.path.realpath(hdr_name)
    original = bytes(original)
    if single:
        with open(real, "r+b") as f:
            f.seek(0)
            f.write(original[:348])
            f.flush()
            os.fsync(f.fileno())
    else:
        fd, tmp = tempfile.mkstemp(prefix=".mrpy_", suffix=".hdr", dir=os.path.dirname(real))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(original)
                f.flush()
                os.fsync(f.fileno())
            try:
                shutil.copymode(real, tmp)
            except OSError:
                pass
            os.replace(tmp, real)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    if _read_header_bytes(path) != original:
        raise OSError(f"the header of {path} does not read back as it was")


def _put_headers_back(originals) -> list:
    """Every header of ``originals`` ({key: (path, bytes)}, newest first) put back as it was;
    returns '<path> (<why>)' for each that could not be."""
    failed = []
    for path, original in reversed(list(originals.values())):
        try:
            _put_header_back(path, original)
        except Exception as e:  # noqa: BLE001  (the others are still put back)
            failed.append(f"{path} ({type(e).__name__}: {e})")
    return failed


def _undone_text(what, n, failed) -> str:
    """The end of a warning after a failed write: what was put back (and what could not be);
    ``n`` headers had been written or were being written."""
    if not n:
        text = f"{what}: no header had been written"
    elif n == 1:
        text = f"{what}: the header it wrote (or was writing) was put back as it was"
    else:
        text = (f"{what}: the headers of the {n} files it wrote (or was writing) were put back "
                "as they were")
    if failed:
        text += ("; COULD NOT BE PUT BACK (their header holds the new sform): "
                 + "; ".join(failed))
    return text


def _target_problem(path):
    """Why a file cannot be written at ``path`` as MATLAB's save / fopen would write it -- its
    folder must exist and be writable (the temporary file renamed into place), an existing file
    must be writable (MATLAB's save fails on a read-only file, where a rename would silently
    replace it) -- or None."""
    path = os.fspath(path)
    real = os.path.realpath(path)
    folder = os.path.dirname(real) or os.curdir
    if not os.path.isdir(folder):
        return f"the folder of {path} does not exist"
    if os.path.lexists(real) and not os.access(real, os.W_OK):
        return f"{path} is not writable"
    if not os.access(folder, os.W_OK):
        return f"the folder of {path} is not writable"
    return None


# ==============================================================================================
# base .mat files
# ==============================================================================================
def base_mat_path(image_path, base=None, *, matlab=False):
    """The .mat a base struct of the image ``image_path`` is saved to: ``<image>.mat`` (the file
    Load reads); with ``matlab=True`` MATLAB's ``fullfile(fileparts(imagePath),
    [stripext(base.name) '.mat'])``."""
    if not matlab or base is None:
        return stripext(os.fspath(image_path)) + ".mat"
    name = str(base.get("name") or "")
    folder = os.path.dirname(os.fspath(image_path))
    # MATLAB's fullfile joins with one separator even when name starts with one
    return os.path.join(folder, stripext(name).lstrip(os.sep) + ".mat")


def _base_for_mat(base) -> MatStruct:
    """``base.data = []; base.hdr = [];``"""
    b = base.copy(deep=False)
    b.data = None
    b.hdr = None
    return b


def _save_base_mat(base, mat_path) -> str:
    """``save <mat_path> base`` (MATLAB's default format: v7, compressed), atomically."""
    matfile.savemat(mat_path, {"base": base})
    return mat_path


def _load_base(mat_path):
    """``load(matFilename)``'s ``base`` (a MatStruct), or None when the file has none."""
    contents = matfile.loadmat(mat_path)
    base = contents.get("base")
    return base.copy(deep=False) if isinstance(base, MatStruct) else None


def _not_a_base_file(mat_path):
    """``(description, run)`` when an existing file ``mat_path`` is not a base file -- a MAT file
    holding a ``base`` variable --, ``run`` telling whether it looks like a run's own .mat (the
    file motion compensation (motionComp*.m), averageTSeries, concatTSeries,
    applyMotionCompTransform and sliceTimeCorrect save beside a new scan in <group>/TSeries:
    evalstr, params and tseriesFileName, with transforms / transform or concatInfo); None when
    there is no file or it is a base file. Only the variables' names are read (matfile.whosmat)."""
    if not os.path.lexists(mat_path):
        return None
    try:
        names = [w[0] for w in matfile.whosmat(mat_path)]
    except Exception as e:  # noqa: BLE001  (whatever it is, it is not a base file)
        return (f"{mat_path} is not a base file (it could not be read as a MAT file: "
                f"{type(e).__name__}: {e})", False)
    if "base" in names:
        return None
    held = ("it holds " + ", ".join(names[:8]) + (", ..." if len(names) > 8 else "")
            if names else "it holds no variable")
    if "concatInfo" in names:
        kind = "its concatenation"
    elif "transforms" in names or "transform" in names:
        kind = "its motion compensation"
    elif "evalstr" in names or "tseriesFileName" in names:
        kind = "how it was made (e.g. by averaging)"
    else:
        return f"{mat_path} is not a base file ({held})", False
    return f"{mat_path} is not a base file ({held}: the run's own information, {kind})", True


def base_mat_problem(mat_path):
    """Why the existing file ``mat_path`` must not be replaced by a base .mat, or None (no file
    there, or a base file: one holding a ``base`` variable, which is replaced as MATLAB does).

    MATLAB's ``save <image>.mat base`` (Save Alignment mrAlignGUI.m:562, Set Base Coordinate
    Frame :954, Set Talairach Tranform :1584) replaces whatever the file holds. Beside a run of a
    session -- a MotionComp, Averages or Concatenation scan loaded into mrAlign to align its
    mean -- ``<image>.mat`` is the run's own file (motion compensation's evalstr, params and
    transforms: Plots > Motion Correction Matrices, viewGet 'transforms'; a concatenation's
    concatInfo): replacing it loses them. Not in MATLAB. Returns '<path> is not a base file (it
    holds <variables>[: the run's own information, <what it seems to be>])', or '... (it could
    not be read as a MAT file: ...)'."""
    found = _not_a_base_file(os.fspath(mat_path))
    return None if found is None else found[0]


#: what the NIfTI sform codes mrLoadRet does not use mean (NIfTI-1's NIFTI_XFORM_ALIGNED_ANAT and
#: NIFTI_XFORM_MNI_152)
_SFORM_CODE_MEANING = {2: "aligned to another anatomy, as SPM or FSL write it",
                       4: "MNI-152 space, as SPM or FSL write it"}


def destination_frame_problem(code, prefix="(mrAlign)", result="The alignment was not saved"):
    """The warning when an alignment cannot be saved into a source's header because the
    destination's sform_code is ``code``, or None for codes 1 and 3 -- the only ones mrLoadRet
    uses (viewGet.m:1101-1109 'scan2mag', :1987 'base2mag'; core/xforms.py). Not in MATLAB.

    Code 0: the destination's sform44 reads as the identity (mlrImageReadNiftiHeader,
    mrAlignGUI.m:341; io/nifti.py), so ``volumeHdr.sform44 * guiXform * xform``
    (mrAlignGUI.m:550 / :570) maps the source's voxels to the destination's voxels, not
    millimetres, and the source gets sform_code 1 (:func:`effective_sform_code`): mrLoadRet
    places it by that wrong sform. Codes 2 and 4 (and any other): the source keeps the code,
    which mrLoadRet does not use -- a scan whose sform_code is 2 is placed by the identity matrix
    ('Scan is neither in Magnet space nor in Talairach Space', viewGet 'base2scan'), a base
    anatomy by its qform. ``prefix`` / ``result``: the command's tag and, for code 0, what it
    did ('The alignment was not saved'). The callers refuse for code 0 only -- the numbers would
    be wrong -- and save for 2 and 4 after this warning: the sform is right in the destination's
    own frame, for programs that use those codes (SPM, FSL), only mrLoadRet will not use it."""
    c = _code(code)
    if c in (1.0, 3.0):
        return None
    if c == 0:
        return (f"{prefix} The destination volume's sform_code is 0 (no base coordinate frame): "
                "its sform reads as the identity, so the sform saved would map the source to the "
                "destination's voxels, not to millimetres, and with sform_code 1 mrLoadRet would "
                f"place the source by it, wrongly. {result}. Use File > Set Base Coordinate Frame "
                "first -- it sets the destination's sform to its qform, with sform_code 1, and "
                "writes the destination's header and its .mat (work on a copy if that folder is "
                "not yours) --, then save the alignment again.")
    shown = "%g" % c
    meaning = _SFORM_CODE_MEANING.get(c, "a code mrLoadRet does not know")
    return (f"{prefix} The destination volume's sform_code is {shown} ({meaning}): mrLoadRet "
            "uses only sform codes 1 (scanner anatomy) and 3 (Talairach) -- a scan or base "
            f"anatomy whose sform_code is {shown} is not placed by its sform --, so mrLoadRet will "
            "not use this alignment. Saved all the same (it is right in the destination's own "
            "frame, for programs that use that code). For mrLoadRet, align to a destination whose "
            "sform_code is 1 or 3 (e.g. the canonical volume that mrLoadRet's File > Base anatomy "
            "> Import FreeSurfer subject makes).")


def _permutation(hdr) -> np.ndarray:
    """getPermutationMatrix(hdr): ``abs(q)`` of ``qr(inv(xform))`` (the sform's 3x3 when its
    code is set, else the qform's).

    A singular xform (a corrupt header, which the rank warnings report) does not stop MATLAB:
    inv warns 'Matrix is singular to working precision.' in the command window (printed here
    too, once per call as MATLAB's -- mrAlignLoadVol calls it twice for a volume without a .mat)
    and the load goes on. For a diagonal 3x3 -- an axis-aligned header with a zero row -- the
    permutation matrix is the identity (recorded by mralignfile_check, case volSing: MATLAB's
    inv evidently takes a diagonal matrix term by term, and qr leaves the identity); the
    identity here too. For a singular 3x3 that is not diagonal MATLAB's inv gives Inf entries
    and the permutation matrix would be NaN (not recorded: every orientation button would then
    show the first dimension, and the NaN matrix would go into the base .mat); here the identity
    as well."""
    from ..core.xforms import get_permutation_matrix
    try:
        perm = get_permutation_matrix(hdr)[0]
    except np.linalg.LinAlgError:
        mlr.disp("Warning: Matrix is singular to working precision.")
        return np.eye(3)
    return perm if np.all(np.isfinite(perm)) else np.eye(3)


def _new_base(path, data, hdr):
    base = MatStruct()
    base.name = os.fspath(path)
    base.data = data
    base.hdr = hdr
    base.permutationMatrix = _permutation(hdr)
    return base


def _isbase(base):
    from ..core.validate import isbase
    return isbase(base)[1]


# ==============================================================================================
# loading
# ==============================================================================================
def _read_image(path, what):
    """mlrImageReadNifti(path) (cbiReadNifti: double data, the file's header), with mrMsgBox's
    'Loading <what>. Please wait' shown meanwhile."""
    with mlr.ui.progress(f"Loading {what}. Please wait"):
        data, hdr = nifti_io.read_nifti(path)
    return data, hdr


def _choose_frame(data, hdr):
    """The 4-D dialog: the frame chosen (data[..., f-1]) or the nanmean over frames (0); None
    when cancelled."""
    n = int(round(float(np.ravel(hdr.dim)[4])))
    info = [["frameNum", 0, "incdec=[-1 1]", f"minmax=[0 {n}]", _FRAME_HELP]]
    params = mlr.ui.params_dialog(FRAME_DIALOG_TITLE, info, modal=True)
    if params is None:
        return None
    f = float(np.ravel(np.asarray(params["frameNum"], dtype=float))[0])
    if f == 0:
        return mlab.nanmean(data, axis=3)
    if f != int(f) or not 1 <= f <= data.shape[3]:
        raise MatlabError(f"(mrAlignGUI) frameNum {mlab.num2str(f)} is not a frame of this file "
                          f"(1 to {data.shape[3]}, or 0 for the mean)")
    return data[:, :, :, int(f) - 1]


def load_vol(state, path=None, *, matlab: bool = False):
    """loadVolMenuItem_Callback (File > Load Destination (volume)): 'Choose vAnatomy file' in the
    volumeDirectory preference's folder (pwd if it is empty; '~' in it is the home folder, as
    mlrGetPathStrDialog's exist / chdir take it in MATLAB -- :func:`get_path_str_dialog`), then
    :func:`mr_align_load_vol`. Returns True when a volume was loaded."""
    if path is None:
        init = get_pref("volumeDirectory")
        if isinstance(init, (list, tuple)):
            init = init[0] if init else ""
        if init is None or is_empty(init):
            init = os.getcwd()
        path = get_path_str_dialog(init, "Choose vAnatomy file", NIFTI_FILTER)
        if path is None:
            return False
    return mr_align_load_vol(state, path, matlab=matlab)


def mr_align_load_vol(state, path, *, matlab: bool = False):
    """mrAlignLoadVol(pathStr): load the destination.

    The image and its header (mlrImageReadNifti); its base: the ``base`` of ``<image>.mat`` if
    there is one -- its vol2tal enables Talairach > Export Talairach --, else one made here,
    whose vol2mag is the qform when the qform equals the sform (to 1e-5) with an sform_code
    (:data:`CANONICAL_WARNING`) and whose vol2tal / vol2mag are the sform / qform when the
    sform_code is 3 (:data:`TALAIRACH_WARNING`; Export Talairach enabled); isbase. Warnings for a
    qform / sform that is not of full rank; a 4-D file asks 'Choose which frame of 4D file. 0
    for mean' (0: nanmean over frames); warnings for a qform_code / sform_code of 0. Then
    volume, header, permutation matrix, volSize, voxel size (pixdim(2:4)), coords clamped to the
    volume, the display clip; xform = volume sform \\ inplane sform when both have an sform
    (else the qforms when both have one, else the identity); the fields reset, the slider and
    the sagittal button, a redraw, the title; Set Talairach Tranform and Set Base Coordinate
    Frame enabled.

    Fixed (module docstring): nothing changes before the load succeeds (``matlab=True``: the
    path and the base are set before the 4-D dialog, as MATLAB); a .mat without ``base`` is no
    .mat; a single-slice image is refused; the previous Check Alignment's corrected volumes are
    cleared (``matlab=True`` keeps them); a destination without a .mat gets a base of its own --
    MATLAB sets only name, data, hdr and permutationMatrix of the existing ALIGN.volBase, so the
    previous destination's vol2mag, vol2tal and talInfo (and range, clip, ...) survive and are
    written later by Save Alignment, Set Base Coordinate Frame, Export to mrLoadRet-4.5 and
    Export Talairach (``matlab=True`` reproduces that). Returns True when loaded."""
    path = os.fspath(path)
    if matlab:
        state.volume_path = path
    data, hdr = _read_image(path, "volume")
    if data is None or np.size(data) == 0:
        return False
    if data.ndim < 3:
        mlr.warn("(mrAlignGUI) Single-slice images are not supported")
        return False
    mat_path = stripext(path) + ".mat"
    base = _load_base(mat_path) if os.path.isfile(mat_path) else None
    enable_tal = False
    if base is None:
        if matlab and isinstance(state.vol_base, MatStruct):
            # MATLAB sets only these four fields of the existing ALIGN.volBase: the previous
            # destination's vol2mag, vol2tal, talInfo, range, clip ... survive isbase
            base = state.vol_base.copy(deep=False)
            base.name = os.fspath(path)
            base.data = data
            base.hdr = hdr
            base.permutationMatrix = _permutation(hdr)
        else:
            base = _new_base(path, data, hdr)
        round_err = 100000
        q44 = np.asarray(hdr.qform44, dtype=float)
        s44 = np.asarray(hdr.sform44, dtype=float)
        if _code(hdr.sform_code) != 0 and np.array_equal(mlab.mround(q44 * round_err),
                                                         mlab.mround(s44 * round_err)):
            mlr.warn(CANONICAL_WARNING)
            base.vol2mag = q44
        if _code(hdr.sform_code) == 3:
            mlr.warn(TALAIRACH_WARNING)
            base.vol2tal = s44
            base.vol2mag = q44
            enable_tal = True
    elif not is_empty(base.get("vol2tal")):
        enable_tal = True
    base = _isbase(base)
    if matlab:
        state.vol_base = base
        if enable_tal:
            state.gui.menu_enabled["exportTal2Session"] = True
    if _rank(hdr.qform44) != 4:
        mlr.warn("(mrAlignGUI) Volume qform is not full rank (This is probably a corrupted file")
    if _rank(hdr.sform44) != 4:
        mlr.warn("(mrAlignGUI) Volume sform is not full rank (This is probably a corrupted file")
    vol = data
    if data.ndim == 4:
        vol = _choose_frame(data, hdr)
        if vol is None:
            return False
    vol = np.asarray(vol)
    if vol.ndim < 3:
        mlr.warn("(mrAlignGUI) Single-slice images are not supported")
        return False
    if not _code(hdr.qform_code):
        mlr.warn("(mrAlignGUI) No alignment information in the volume header.")
    if not _code(hdr.sform_code):
        mlr.warn(_NO_SFORM_VOLUME)
    permutation = _permutation(hdr)
    # -- commit
    state.volume_path = path
    state.vol_base = base
    if enable_tal:
        state.gui.menu_enabled["exportTal2Session"] = True
    state.volume = vol
    state.volume_hdr = hdr
    state.volume_permutation = permutation
    state.vol_size = _matlab_size(vol)
    state.volume_voxel_size = _pixdim3(hdr)
    state.coords = [int(min(c, s)) for c, s in zip(list(state.coords), state.vol_size)]
    state.volume_clip = _clip_range(vol)
    if not matlab:
        state.corrected_inplanes = None
        state.corrected_volume = None
    xform = np.eye(4)
    inp = state.inplane_hdr
    if inp is not None and not is_empty(inp):
        if _code(inp.sform_code) and _code(hdr.sform_code):
            xform = mldivide(hdr.sform44, inp.sform44)
        elif _code(inp.qform_code) and _code(hdr.qform_code):
            xform = mldivide(hdr.qform44, inp.qform44)
    state.xform = xform
    reset_gui_xform(state)
    manual.set_n_slices(state, state.vol_size[int(state.slice_orientation) - 1])
    manual.sagittal_radio_button(state)
    state.request_refresh()
    set_align_title(state)
    state.gui.menu_enabled["setTalXform"] = True
    state.gui.menu_enabled["setBaseCoordinateFrameMenuItem"] = True
    return True


def load_inplane(state, path=None, *, matlab: bool = False):
    """loadInplaneMenuItem_Callback (File > Load Source (inplane)): 'Choose inplane anatomy file'
    in pwd. A single-slice image is refused ('(mrAlignGUI) Single-slice images are not
    supported'). Its base: the ``base`` of ``<image>.mat`` when that file holds one, else one made
    here (vol2mag and vol2tal [], inherited from the destination at Save Alignment); isbase.
    Warnings for a qform (or, with an sform_code, sform) not of full rank; the 4-D frame dialog;
    warnings for a qform_code / sform_code of 0. Then the source, its clip, header, size and
    voxel size; xform from the sforms (both codes set), else the qforms ('(mrAlignGUI)
    Initializing transformation from qforms.'), else the identity ('(mrAlignGUI) Initializing
    transformation to identity.', also without a destination); xformICCorrection = xform, the
    corrected volumes cleared, xformIsRigidBody, the crop region reset; Reload Source as
    Destination enabled; the fields reset, a redraw, the title.

    Fixed: nothing changes before the load succeeds (MATLAB set the path before the 4-D dialog:
    a Cancel left the new path with the old header, which Save Alignment then wrote into the new
    file; ``matlab=True`` reproduces it). Returns True when loaded."""
    if path is None:
        path = get_path_str_dialog(os.getcwd(), "Choose inplane anatomy file", NIFTI_FILTER)
        if path is None:
            return False
    path = os.fspath(path)
    data, hdr = _read_image(path, "inplanes")
    if data is None or np.size(data) == 0:
        return False
    if data.ndim < 3 or data.shape[2] == 1:              # size(vData,3)==1
        mlr.warn("(mrAlignGUI) Single-slice images are not supported")
        return False
    if matlab:
        state.inplane_path = path
    mat_path = stripext(path) + ".mat"
    base = _load_base(mat_path) if os.path.isfile(mat_path) else None
    if base is None:
        base = _new_base(path, data, hdr)
        base.vol2mag = None
        base.vol2tal = None
    base = _isbase(base)
    if matlab:
        state.inplane_base = base
    if _rank(hdr.qform44) != 4:
        mlr.warn("(mrAlignGUI) Volume qform is not full rank (This is probably a corrupted file")
    if _code(hdr.sform_code) and _rank(hdr.sform44) != 4:
        mlr.warn("(mrAlignGUI) Volume sform is not full rank (This is probably a corrupted file")
    inp = data
    if data.ndim == 4:
        inp = _choose_frame(data, hdr)
        if inp is None:
            return False
    inp = np.asarray(inp)
    if not _code(hdr.qform_code):
        mlr.warn("(mrAlignGUI) No scanner alignment information in the inplane header.")
    if not _code(hdr.sform_code):
        mlr.warn(_NO_SFORM_INPLANE)
    # -- commit
    state.inplane_path = path
    state.inplane_base = base
    state.inplanes = inp
    state.inplanes_clip = _clip_range(inp)
    state.inplane_hdr = hdr
    state.inplane_size = _matlab_size(inp)
    state.inplane_voxel_size = _pixdim3(hdr)
    xform = np.eye(4)
    vol = state.volume_hdr
    if vol is not None and not is_empty(vol):
        if _code(hdr.sform_code) and _code(vol.sform_code):
            xform = mldivide(vol.sform44, hdr.sform44)
        elif _code(hdr.qform_code) and _code(vol.qform_code):
            xform = mldivide(vol.qform44, hdr.qform44)
            mlr.warn("(mrAlignGUI) Initializing transformation from qforms.")
        else:
            mlr.warn("(mrAlignGUI) Initializing transformation to identity.")
    else:
        mlr.warn("(mrAlignGUI) Initializing transformation to identity.")
    state.xform = xform
    state.xform_ic_correction = xform
    state.corrected_inplanes = None
    state.corrected_volume = None
    state.xform_is_rigid_body = True
    state.crop = None
    state.gui.menu_enabled["loadSourceAsDestination"] = True
    reset_gui_xform(state)
    state.request_refresh()
    set_align_title(state)
    return True


def load_source_as_destination(state, *, matlab: bool = False):
    """loadSourceAsDestination_Callback (File > Reload Source as Destination):
    ``mrAlignLoadVol(ALIGN.inplanePath)`` (enabled once a source is loaded; without one: a
    warning, where MATLAB fails)."""
    if not state.inplane_path:
        mlr.warn("(mrAlignGUI) Load a source (inplane) first")
        return False
    return mr_align_load_vol(state, state.inplane_path, matlab=matlab)


# ==============================================================================================
# saving the alignment
# ==============================================================================================
def _current_sform(state) -> np.ndarray:
    """``ALIGN.volumeHdr.sform44 * ALIGN.guiXform * ALIGN.xform``."""
    return (np.asarray(state.volume_hdr.sform44, dtype=float)
            @ np.asarray(state.gui_xform, dtype=float) @ np.asarray(state.xform, dtype=float))


def save_align(state, *, matlab: bool = False):
    """saveAlignMenuItem_Callback (File > Save Alignment): the source's header gets sform =
    ``volumeHdr.sform44 * guiXform * xform`` with the destination's sform_code, written into the
    source's file; the source's base inherits the destination's vol2mag and vol2tal and is saved
    (data and hdr emptied) as its .mat.

    Writes two files of the source: its header (only the sform and sform_code change by
    default -- :func:`write_sform_into_header`; ``matlab=True``: MATLAB's rebuilt header) and its
    base .mat (``<image>.mat``; ``matlab=True``: named after base.name as MATLAB). The header is
    first checked to still describe the data loaded (dims, data type, offset) -- the file may
    have changed since. Without a source: '(mrAlign) You have not yet loaded an inplane - no
    alignement to save'; without a destination: a warning (MATLAB fails). Returns the header
    file written, or None.

    Refused before anything is written (not in MATLAB; ``matlab=True`` writes as MATLAB does):
    a destination whose sform_code is 0 (:func:`destination_frame_problem`: the sform saved would
    map to the destination's voxels; codes 2 and 4, which mrLoadRet does not use, only warn);
    an existing ``<image>.mat`` that is not a base file (:func:`base_mat_problem`), e.g. the
    source is a MotionComp run and that file holds its motion compensation's transforms:
    '(mrAlign) <path> is not a base file (it holds evalstr, params, tseriesFileName, transforms:
    the run's own information, its motion compensation): the alignment was not saved. To store
    an alignment for this run, use File > Export > Export to mrLoadRet-4.5.'"""
    if state.inplane_hdr is None or is_empty(state.inplane_hdr):
        mlr.warn("(mrAlign) You have not yet loaded an inplane - no alignement to save")
        return None
    if state.volume_hdr is None or is_empty(state.volume_hdr):
        mlr.warn("(mrAlign) You have not yet loaded a destination volume - no alignment to save")
        return None
    path = state.inplane_path
    if refuse_read_only(state, "Save Alignment", path):
        return None
    if not matlab:
        problem = destination_frame_problem(state.volume_hdr.get("sform_code"))
        if problem:
            mlr.warn(problem)
            if _code(state.volume_hdr.get("sform_code")) == 0:
                return None             # (codes 2 and 4: saved after the warning)
    mlr.disp("(mrAlign) Saving alignment to file...")
    sform = _current_sform(state)
    new_hdr = nifti_io.set_sform(state.inplane_hdr.copy(deep=False), sform)
    new_hdr.sform_code = state.volume_hdr.sform_code
    base = state.inplane_base.copy(deep=False) if isinstance(state.inplane_base, MatStruct) \
        else MatStruct()
    vol_base = state.vol_base if isinstance(state.vol_base, MatStruct) else MatStruct()
    base.vol2mag = vol_base.get("vol2mag")
    base.vol2tal = vol_base.get("vol2tal")
    mat_path = base_mat_path(path, base, matlab=matlab)
    if not os.path.isdir(os.path.dirname(os.path.abspath(mat_path))):
        raise MatlabError(f"Unable to write file {mat_path}: No such file or directory.")
    if not matlab:
        found = _not_a_base_file(mat_path)
        if found is not None:
            text, run = found
            mlr.warn(f"(mrAlign) {text}: the alignment was not saved. " + (
                "To store an alignment for this run, use File > Export > Export to "
                "mrLoadRet-4.5." if run else
                "Save Alignment would replace that file with the source's base: move it "
                "elsewhere, then save again."))
            return None
    problem = header_write_problem(path) or _target_problem(mat_path)
    if problem:
        mlr.warn(f"(mrAlign) The alignment was not saved: {problem}")
        return None
    on_disk = nifti_io.read_header(path)
    if not _same_layout(on_disk, state.inplane_hdr):
        mlr.warn(f"(mrAlign) {path} no longer has the dimensions / data type it had when it was "
                 "loaded: the alignment was not saved (load the source again)")
        return None
    original = _header_backup(path)
    try:
        if matlab:
            written = write_sform_into_header(
                path, sform, None,
                matlab_header=_mlr_image_write_nifti_header_bytes(new_hdr, path))
        else:
            written = write_sform_into_header(path, sform,
                                              effective_sform_code(new_hdr.sform_code))
        _save_base_mat(_base_for_mat(base), mat_path)
    except BaseException as e:
        failed = _put_headers_back({path: (path, original)})
        mlr.warn(_undone_text(f"(mrAlign) The alignment was not saved ({type(e).__name__}: {e})",
                              1, failed))
        raise
    state.inplane_hdr = new_hdr
    state.inplane_base = base
    return written


def save_align_to_file(state, paths=None, *, matlab: bool = False):
    """saveAlignToFileMenuItem_Callback (File > Save Alignment to File(s)): 'Choose one or more
    nifti files' (several may be chosen); each gets the alignment's sform (``volumeHdr.sform44 *
    guiXform * xform``) and the destination's sform_code in its header; a missing file gives
    'File <path> not found.' Only the headers change (:func:`write_sform_into_header`; ``matlab=
    True``: MATLAB's rebuilt header). Cancel warns 'File  not found.', as MATLAB's loop does with
    the dialog's [] (R2025b's ``exist([],'file')`` is 0: recorded by mralignfile_check, case
    saveAlignToFilesCancel), and writes nothing. Without a destination: a warning (MATLAB
    fails). A destination whose sform_code is 0 is refused before the dialog, and one whose code
    is 2 or 4 warned about, as by :func:`save_align` (:func:`destination_frame_problem`; not in
    MATLAB, ``matlab=True`` writes as MATLAB). Returns the files written."""
    if state.volume_hdr is None or is_empty(state.volume_hdr):
        mlr.warn("(mrAlignGUI) Load a destination volume first: the alignment's sform is the "
                 "destination's sform times the alignment")
        return []
    if refuse_read_only(state, "Save Alignment to File(s)",
                        None if paths is None else ", ".join(
                            [os.fspath(paths)] if isinstance(paths, (str, os.PathLike))
                            else [os.fspath(p) for p in paths])):
        return []
    if not matlab:
        problem = destination_frame_problem(
            state.volume_hdr.get("sform_code"), "(mrAlignGUI)",
            "The alignment was not saved to any file (nothing written)")
        if problem:
            mlr.warn(problem)
            if _code(state.volume_hdr.get("sform_code")) == 0:
                return []               # (codes 2 and 4: saved after the warning)
    sform = _current_sform(state)
    sform_code = state.volume_hdr.sform_code
    if paths is None:
        paths = get_path_str_dialog(os.getcwd(), "Choose one or more nifti files", NIFTI_FILTER,
                                    multiselect=True)
        if paths is None:
            mlr.warn("File  not found.")         # (['File ',[],' not found.'])
            return []
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    paths = [os.fspath(p) for p in paths]
    problems = [p for p in (header_write_problem(f) for f in paths if os.path.exists(f)) if p]
    if not matlab and not np.all(np.isfinite(sform)):
        problems.insert(0, "the alignment's sform is not finite (NaN or Inf)")
    if problems:
        mlr.warn("(mrAlignGUI) The alignment was not saved to any file (nothing written): "
                 + "; ".join(problems))
        return []
    written, originals = [], {}
    p = None
    try:
        for p in paths:
            if os.path.exists(p):
                key = _header_key(p)
                if key not in originals:
                    originals[key] = (p, _header_backup(p))
                if matlab:
                    from ..io import mlrimage
                    h = mlrimage.read_nifti_header(p)
                    h = nifti_io.set_sform(h, sform)
                    h.sform_code = sform_code
                    written.append(write_sform_into_header(
                        p, sform, None, matlab_header=_mlr_image_write_nifti_header_bytes(h, p)))
                else:
                    written.append(write_sform_into_header(p, sform,
                                                           effective_sform_code(sform_code)))
            else:
                mlr.warn(f"File {p} not found.")
    except BaseException as e:
        failed = _put_headers_back(originals)
        mlr.warn(_undone_text(f"(mrAlignGUI) Writing the header of {p} failed ({type(e).__name__}"
                              f": {e}); the alignment was not saved to any file",
                              len(originals), failed))
        raise
    return written


# ==============================================================================================
# resampling
# ==============================================================================================
def _write_image(path, data, hdr, *, shape=None, frames=None):
    """mlrImageWriteNifti(path, data, hdr) = mlrImageSave (io/mlrimage.py image_save: written
    in a temporary folder and moved into place)."""
    from ..io import mlrimage
    return mlrimage.image_save(path, data, hdr, shape=shape, frames=frames)


def save_aligned_source(state, path=None, *, matlab: bool = False):
    """saveAlignedSourceMenuItem_Callback (File > Save Resampled Source): the source file is read
    again and resampled into the destination's grid (interpVolume with inv(guiXform * xform),
    linear, NaN outside; a 4-D source frame by frame -- 'Computing alignment...'), its header
    given the destination's sform and qform (cbiSetNiftiSform / cbiSetNiftiQform: the voxel
    sizes become the destination's), and written to 'Specify a nifti filename' (mlrImageWriteNifti:
    the source's data type). Without a source: MATLAB's error; Cancel: '(mrAlignGUI)
    saveAlignedSource aborted'.

    MATLAB then saves the source's base .mat into the current folder (stripext(base.name).mat);
    not done here (``matlab=True`` does it). Without a destination MATLAB fails after
    resampling: refused first here (before the dialog, as read-only is). Returns the file
    written, or None."""
    if state.inplanes is None or np.size(state.inplanes) == 0:
        raise MatlabError("saveAlignedSource: Must load source (inplanes) first before it can be "
                          "resampled and saved")
    if state.volume_hdr is None or is_empty(state.volume_hdr):
        mlr.warn("(mrAlignGUI) Load a destination volume first: the source is resampled into "
                 "the destination's grid")
        return None
    if refuse_read_only(state, "Save Resampled Source", None if path is None else path):
        return None
    if path is None:
        path = put_path_str_dialog(os.getcwd(), "Specify a nifti filename", NIFTI_FILTER)
        if path is None:
            mlr.warn("(mrAlignGUI) saveAlignedSource aborted")
            return None
    path = os.fspath(path)
    mat_path = None
    if matlab:
        mat_path = os.path.join(os.getcwd(), stripext(str(
            (state.inplane_base.get("name") if isinstance(state.inplane_base, MatStruct)
             else None) or "")) + ".mat")
    problem = _target_problem(path) or (_target_problem(mat_path) if mat_path else None)
    if problem:
        mlr.warn(f"(mrAlignGUI) Nothing was written: {problem}")
        return None
    data, hdr = nifti_io.read_nifti(state.inplane_path)
    xform = np.asarray(state.gui_xform, dtype=float) @ np.asarray(state.xform, dtype=float)
    inv_xform = np.linalg.inv(xform)
    vol_size = tuple(int(x) for x in list(state.vol_size)[:3])
    hdr = nifti_io.set_sform(hdr.copy(deep=False), state.volume_hdr.sform44)
    hdr = nifti_io.set_qform(hdr, state.volume_hdr.qform44)
    if data.ndim == 3:
        out = _interp_volume(data, inv_xform, vol_size)
        written = _write_image(path, out, hdr)
    elif data.ndim == 4:
        from ..io.mlrimage import SAVE_WHOLE_BYTES
        n_frames = data.shape[3]
        progress = mlr.ui.progress("Computing alignment...")
        try:
            if 8 * int(np.prod(vol_size)) * n_frames <= SAVE_WHOLE_BYTES:
                # MATLAB's interpData = zeros([volSize,nFrames]), written whole (the source's
                # data type, an integer one scaled as cbiWriteNifti scales it)
                out = np.zeros(vol_size + (n_frames,))
                for f in range(n_frames):
                    progress.update((f + 1) / n_frames)
                    out[:, :, :, f] = _interp_volume(data[:, :, :, f], inv_xform, vol_size)
                written = _write_image(path, out, hdr)
            else:
                # too large to hold: frame by frame (float32 for an integer source)
                def frame(k):
                    progress.update(k / n_frames)
                    return _interp_volume(data[:, :, :, k - 1], inv_xform, vol_size)
                written = _write_image(path, None, hdr, shape=vol_size + (n_frames,),
                                       frames=frame)
        finally:
            progress.close()
    else:
        raise MatlabError("saveAlignedSource: Invalid source volume, must be either 3D or 4D")
    if matlab and written is not None:
        base = state.inplane_base.copy(deep=False) if isinstance(state.inplane_base, MatStruct) \
            else MatStruct()
        vol_base = state.vol_base if isinstance(state.vol_base, MatStruct) else MatStruct()
        base.vol2mag = vol_base.get("vol2mag")
        base.vol2tal = vol_base.get("vol2tal")
        state.inplane_base = base
        _save_base_mat(_base_for_mat(base), mat_path)
    return written


def save_resampled_destination(state, path=None):
    """saveResampledDestination_Callback (File > Save Resampled Destination): the destination
    resampled into the source's slices -- voxels of the destination's in-plane size and the
    source's slice thickness, covering the source's field of view (``round(inplaneFOV ./
    outputVoxSize(1:2))`` by the source's number of slices), xform = ``guiXform * xform *
    voxSizeXform`` --, a new float32 header with qform = sform = ``volumeHdr.qform44 * xform`` and
    pixdim(2:4) the output voxel size, written to 'Specify a nifti filename'.

    MATLAB writes the file and then fails (``[byteswritten,hdr] = mlrImageWriteNifti(...)``:
    mlrImageWriteNifti assigns no output), before its base .mat into the current folder: the
    file is written here and the .mat not, as MATLAB leaves it. Without a source: MATLAB's error
    (its text says saveAlignedSource); without a destination: a warning (MATLAB fails), before
    the dialog. Returns the file written, or None."""
    if state.inplanes is None or np.size(state.inplanes) == 0:
        raise MatlabError("saveAlignedSource: Must load source (inplanes) first before it can be "
                          "resampled and saved")
    if state.volume is None or state.volume_hdr is None or state.volume_voxel_size is None:
        mlr.warn("(mrAlignGUI) Load a destination volume first: it is the volume resampled")
        return None
    if refuse_read_only(state, "Save Resampled Destination", None if path is None else path):
        return None
    if path is None:
        path = put_path_str_dialog(os.getcwd(), "Specify a nifti filename", NIFTI_FILTER)
        if path is None:
            mlr.warn("(mrAlignGUI) saveAlignedSource aborted")
            return None
    path = os.fspath(path)
    problem = _target_problem(path)
    if problem:
        mlr.warn(f"(mrAlignGUI) Nothing was written: {problem}")
        return None
    vv = np.ravel(np.asarray(state.volume_voxel_size, dtype=float))
    iv = np.ravel(np.asarray(state.inplane_voxel_size, dtype=float))
    out_vox = np.array([vv[0], vv[1], iv[2]])
    vox_xform = np.diag(np.concatenate([out_vox / iv[:3], [1.0]]))
    xform = (np.asarray(state.gui_xform, dtype=float) @ np.asarray(state.xform, dtype=float)
             @ vox_xform)
    isize = list(state.inplane_size)
    fov = np.asarray(isize[:2], dtype=float) * iv[:2]
    vol_size = [int(x) for x in mlab.mround(fov / out_vox[:2])] + [int(isize[2])]
    out = _interp_volume(np.asarray(state.volume), xform, vol_size)
    hdr = nifti_io.create_header(data=out)
    m = np.asarray(state.volume_hdr.qform44, dtype=float) @ xform
    hdr = nifti_io.set_qform(hdr, m)
    hdr = nifti_io.set_sform(hdr, m)
    pd = np.asarray(hdr.pixdim, dtype=float).reshape(-1, 1).copy()
    pd[1:4, 0] = out_vox
    hdr.pixdim = pd
    return _write_image(path, out, hdr)


# ==============================================================================================
# importing and exporting alignments
# ==============================================================================================
def _load_alignment_file(path):
    """``load(pathstr)``: the variables of a MAT file."""
    return matfile.loadmat(os.fspath(path))


def _old_version(contents) -> bool:
    """``~exist('mrAlignVersion','var') | ~isnumeric(mrAlignVersion) | (mrAlignVersion <
    ALIGN.version)`` -- short-circuited, as MATLAB's | in an if."""
    from .state import MRALIGN_VERSION
    if "mrAlignVersion" not in contents:
        return True
    v = contents["mrAlignVersion"]
    if isinstance(v, str) or not isinstance(v, (int, float, np.ndarray, np.number)) \
            or isinstance(v, bool):
        return True
    arr = np.asarray(v)
    if arr.dtype.kind not in "iuf":                 # (isnumeric(logical) is false too)
        return True
    if arr.size == 0:
        return False                                # ([] < x is empty: false in an if)
    return bool(np.all(arr.astype(float) < MRALIGN_VERSION))


def _xform_of(contents, *, check=True):
    """The file's ``xform`` (a 4x4), or MATLAB's mrErrorDlg('Invalid alignment file.')."""
    if "xform" not in contents:
        raise MatlabError("Invalid alignment file.")
    x = np.asarray(contents["xform"], dtype=float)
    if check and x.shape != (4, 4):
        raise MatlabError("Invalid alignment file.")
    return x


def _ask_existing(title, path, filterspec="*.mat"):
    """``pathstr = mlrGetPathStrDialog(pwd, title, filterspec)``: None when cancelled or not a
    file (MATLAB: ``if ~exist(pathstr,'file'), return``)."""
    if path is None:
        path = get_path_str_dialog(os.getcwd(), title, filterspec)
        if path is None:
            return None
    path = os.fspath(path)
    return path if os.path.exists(path) else None


def _install_xform(state, xform):
    state.xform = np.asarray(xform, dtype=float)
    reset_gui_xform(state)
    state.request_refresh()
    return state.xform


def import_align(state, path=None):
    """importAlignMenuItem_Callback (File > Import > Import Alignment): a .mat with ``xform`` (and
    ``mrAlignVersion``) becomes ALIGN.xform, the fields reset. An old or missing mrAlignVersion
    warns '(mrAlignGUI) This alignment file appears to correspond to an older version of
    mrAlign. You may need to use "Import" from the "File" menu.'; no xform: MATLAB's error
    'Invalid alignment file.' (also for an xform that is not 4x4: MATLAB fails later). Returns
    the xform, or None (Cancel)."""
    path = _ask_existing("Choose alignment file", path)
    if path is None:
        return None
    contents = _load_alignment_file(path)
    if _old_version(contents):
        mlr.warn(_OLD_VERSION + ' You may need to use "Import" from the "File" menu.')
    return _install_xform(state, _xform_of(contents))


def compose_alignment(state, paths=None, *, matlab: bool = False):
    """composeAlignmentMenuItem_Callback (File > Import > Import and Compose Alignments): two
    alignment files, 'Choose first alignment file' and 'Choose second alignment file'; ALIGN.xform
    = ``xform2 * xform1``, the fields reset. Each file: the old-version warning, MATLAB's error
    'Invalid alignment file.' without an xform.

    Fixed: Cancel at the second file does nothing (MATLAB loads [] first and fails); a second
    file without ``xform`` is an invalid file -- MATLAB's ``exist('xform','var')`` still sees the
    first file's, so it composes xform1 with itself (``matlab=True`` reproduces that, and the
    version test on the first file's mrAlignVersion). ``paths``: the two files for a script.
    Returns the xform, or None."""
    p1, p2 = (paths if paths is not None else (None, None))
    p1 = _ask_existing("Choose first alignment file", p1)
    if p1 is None:
        return None
    first = _load_alignment_file(p1)
    if _old_version(first):
        mlr.warn(_OLD_VERSION)
    xform1 = _xform_of(first)
    if p2 is None:
        p2 = get_path_str_dialog(os.getcwd(), "Choose second alignment file", "*.mat")
        if p2 is None:
            return None
    p2 = os.fspath(p2)
    if not os.path.exists(p2):
        return None
    second = _load_alignment_file(p2)
    if matlab:
        merged = dict(first)
        merged.update(second)
        second = merged
    if _old_version(second):
        mlr.warn(_OLD_VERSION)
    xform2 = _xform_of(second)
    return _install_xform(state, xform2 @ xform1)


def import_old_align(state, path=None):
    """importOldAlignMenuItem_Callback (File > Import > Import from mrAlign-4.2 (or earlier)): a
    .mat with ``rot``, ``trans`` and ``scaleFac``: ``xform = S2*Mi*inv(S1)`` (S1, S2 the
    diagonals of scaleFac's rows, Mi = [rot trans]), its rows permuted [3 1 2], rows 2 and 3
    negated and shifted by volSize(2) and volSize(3), then ``inv(shiftOriginXform) * xform``;
    the fields reset. A file without the three variables: 'Invalid alignment file.' (MATLAB
    calls the undefined myErrorDlg). Returns the xform, or None."""
    path = _ask_existing("Choose alignment file", path)
    if path is None:
        return None
    c = _load_alignment_file(path)
    if not all(k in c for k in ("rot", "trans", "scaleFac")):
        raise MatlabError("Invalid alignment file.")
    from ..core.xforms import shift_origin_xform
    scale = np.asarray(c["scaleFac"], dtype=float)
    rot = np.asarray(c["rot"], dtype=float).reshape(3, 3)
    trans = np.ravel(np.asarray(c["trans"], dtype=float), order="F")
    s1 = np.eye(4)
    s1[:3, :3] = np.diag(scale[0, :3])
    s2 = np.eye(4)
    s2[:3, :3] = np.diag(scale[1, :3])
    mi = np.eye(4)
    mi[:3, :3] = rot
    mi[:3, 3] = trans[:3]
    xform = (s2 @ mi) @ np.linalg.inv(s1)
    xform = xform[[2, 0, 1, 3], :]
    vs = [float(x) for x in list(state.vol_size)]
    xform[1, :] = -xform[1, :]
    xform[1, 3] = xform[1, 3] + vs[1]
    xform[2, :] = -xform[2, :]
    xform[2, 3] = xform[2, 3] + vs[2]
    xform = np.linalg.inv(shift_origin_xform()) @ xform
    return _install_xform(state, xform)


def _dlmread(path) -> np.ndarray:
    """MATLAB's dlmread(filename) of a numeric text file, delimiter guessed (white space,
    commas, semicolons or tabs; repeated white space is one delimiter); rows of different lengths
    padded with 0. Raises ValueError for text that is not numbers or a file with none."""
    with open(path, "r", encoding="latin-1") as f:
        text = f.read()
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        toks = [t for t in re.split(r"[,;]\s*|\s+", line) if t != ""]
        try:
            rows.append([float(t) for t in toks])
        except ValueError:
            raise ValueError(f"Mismatch between file and format character vector.\nTrouble "
                             f"reading 'Numeric' field from file: {line!r}") from None
    if not rows:
        raise ValueError("Empty file or no numeric data")
    n = max(len(r) for r in rows)
    return np.array([r + [0.0] * (n - len(r)) for r in rows], dtype=float)


def import_align_from_flirt(state, path=None):
    """importAlignFromFlirtMenuItem_Callback (File > Import > import from FLIRT alignment text
    file): a text file of a 4x4 (dlmread) whose last element is 1; its translations (mm) are
    divided by the destination's voxel size; ALIGN.xform, the fields reset. Without a
    destination: '(mrAlignGUI) You must load source and destination volumes before importing an
    alignment'; an unreadable file: '(mrAlignGUI) Invalid FLIRT alignment file.' (and the
    error); not a 4x4 ending in 1: '(mrAlignGUI) Invalid transformation matrix in FLIRT
    alignment file.' (and the matrix). Returns the xform, or None."""
    if state.volume_voxel_size is None or np.size(state.volume_voxel_size) == 0:
        mlr.warn("(mrAlignGUI) You must load source and destination volumes before importing an "
                 "alignment")
        return None
    path = _ask_existing("Choose FLIRT alignment text file", path, "*.*")
    if path is None:
        return None
    try:
        xform = _dlmread(path)
    except (OSError, ValueError, UnicodeDecodeError) as e:
        mlr.warn("(mrAlignGUI) Invalid FLIRT alignment file.")
        mlr.disp(str(e))
        return None
    if xform.shape != (4, 4) or abs(xform[3, 3] - 1) > 1e-7:
        mlr.warn("(mrAlignGUI) Invalid transformation matrix in FLIRT alignment file.")
        mlr.disp(str(xform))
        return None
    vv = np.ravel(np.asarray(state.volume_voxel_size, dtype=float))[:3]
    xform[:3, 3] = xform[:3, 3] / vv
    return _install_xform(state, xform)


def _mat_name(path) -> str:
    """MATLAB's save: a name without an extension gets '.mat'."""
    path = os.fspath(path)
    return path if os.path.splitext(path)[1] else path + ".mat"


def export_align(state, path=None):
    """exportAlignMenuItem_Callback (File > Export > Export Alignment): ``xform = guiXform *
    xform`` and ``mrAlignVersion`` (ALIGN.version, 4.7) saved to 'Specify alignment file' --
    MATLAB's ``save(pathstr,'xform','mrAlignVersion')``: a MAT v7 file (compressed), '.mat'
    added to a name without an extension. Returns the file written, or None (Cancel)."""
    xform = np.asarray(state.gui_xform, dtype=float) @ np.asarray(state.xform, dtype=float)
    version = float(state.version)
    if refuse_read_only(state, "Export Alignment", None if path is None else _mat_name(path)):
        return None
    if path is None:
        path = put_path_str_dialog(os.getcwd(), "Specify alignment file", "*.mat")
        if path is None:
            return None
    path = _mat_name(path)
    problem = _target_problem(path)
    if problem:
        mlr.warn(f"(mrAlignGUI) The alignment was not exported: {problem}")
        return None
    matfile.savemat(path, {"xform": xform, "mrAlignVersion": version})
    return path


def export_old_align(state, path=None):
    """exportOldAlignMenuItem_Callback (File > Export > Export to mrLoadRet-3.1 (or earlier)):
    the reverse of :func:`import_old_align` -- ``guiXform * xform * shiftOriginXform``, rows 3
    and 2 shifted and negated, permuted [2 3 1]; scaleFac = [1./inplaneVoxelSize;
    1./volumeVoxelSize]; trans = b ./ scaleFac(2,:); rot = ``diag(scaleFac(2,:)) \\ A /
    diag(1./scaleFac(1,:))``; mrAlignVersion 'exported from mrAlign 4.7' -- saved (rot, trans,
    scaleFac, mrAlignVersion) to 'Specify alignment file'. Both images must be loaded (MATLAB
    fails without them). Returns the file written, or None."""
    if state.inplane_voxel_size is None or state.volume_voxel_size is None:
        mlr.warn("(mrAlignGUI) Load source and destination before exporting to mrLoadRet-3.1 "
                 "(scaleFac needs both voxel sizes)")
        return None
    if refuse_read_only(state, "Export to mrLoadRet-3.1",
                        None if path is None else _mat_name(path)):
        return None
    from ..core.xforms import shift_origin_xform
    xform = np.asarray(state.gui_xform, dtype=float) @ np.asarray(state.xform, dtype=float)
    xform = xform @ shift_origin_xform()
    vs = [float(x) for x in list(state.vol_size)]
    xform[2, 3] = xform[2, 3] - vs[2]
    xform[2, :] = -xform[2, :]
    xform[1, 3] = xform[1, 3] - vs[1]
    xform[1, :] = -xform[1, :]
    xform = xform[[1, 2, 0, 3], :]
    iv = np.ravel(np.asarray(state.inplane_voxel_size, dtype=float))[:3]
    vv = np.ravel(np.asarray(state.volume_voxel_size, dtype=float))[:3]
    scale_fac = np.vstack([1.0 / iv, 1.0 / vv])
    b = xform[:3, 3].copy()
    a = xform[:3, :3]
    trans = (b / scale_fac[1, :]).reshape(1, 3)
    rot = np.linalg.solve(np.diag(scale_fac[1, :]), a)               # diag(s2) \ A
    rot = np.linalg.solve(np.diag(1.0 / scale_fac[0, :]).T, rot.T).T  # ... / diag(1./s1)
    version = "exported from mrAlign " + mlab.num2str(float(state.version))
    if path is None:
        path = put_path_str_dialog(os.getcwd(), "Specify alignment file", "*.mat")
        if path is None:
            return None
    path = _mat_name(path)
    problem = _target_problem(path)
    if problem:
        mlr.warn(f"(mrAlignGUI) The alignment was not exported: {problem}")
        return None
    matfile.savemat(path, {"rot": rot, "trans": trans, "scaleFac": scale_fac,
                           "mrAlignVersion": version})
    return path


# ==============================================================================================
# Set Base Coordinate Frame, Write Tif, Quit, Preferences
# ==============================================================================================
def set_base_coordinate_frame(state, *, matlab: bool = False):
    """setBaseCoordinateFrameMenuItem_Callback (File > Set Base Coordinate Frame): makes the
    DESTINATION a canonical base. sform_code 3 (Talairach): its base's vol2tal / vol2mag become
    its sform / qform ('(mrAlignGUI) Talairach volume (sform_code=3). Setting vol2tal and vol2mag
    fields'), no header written. Otherwise its sform is set to its qform -- cbiSetNiftiSform:
    sform_code 0 becomes 1, another code stays -- and written into the destination's header
    ('(mrAlignGUI) Setting sform_code=1 and sform equal to qform and saving in nifti header'),
    vol2mag = qform. Then the base (data and hdr emptied) is saved as its .mat ('(mrAlignGUI)
    Saving <name>.mat file').

    Writes into the destination's files (at work a FreeSurfer surfRelax volume: use a copy when
    trying it): only the sform rows and code of the header change (``matlab=True``: MATLAB's
    rebuilt header, which also resets scl_slope etc.); the .mat is ``<image>.mat`` (``matlab=
    True``: named after base.name). An existing ``<image>.mat`` that is not a base file -- the
    destination is a run of a session (Reload Source as Destination of a MotionComp run) and that
    file is its own, :func:`base_mat_problem` -- is not replaced: nothing is written (not in
    MATLAB, whose save replaces it; ``matlab=True`` does too). Returns the .mat written, or
    None."""
    vol = state.volume_hdr
    if vol is None or is_empty(vol):
        mlr.warn("(mrAlignGUI) Load a destination volume first")
        return None
    path = state.volume_path
    if refuse_read_only(state, "Set Base Coordinate Frame", path):
        return None
    base = state.vol_base.copy(deep=False) if isinstance(state.vol_base, MatStruct) \
        else MatStruct(name=path)
    mat_path = base_mat_path(path, base, matlab=matlab)
    if not os.path.isdir(os.path.dirname(os.path.abspath(mat_path))):
        raise MatlabError(f"Unable to write file {mat_path}: No such file or directory.")
    if not matlab:
        found = _not_a_base_file(mat_path)
        if found is not None:
            mlr.warn(f"(mrAlignGUI) {found[0]}: nothing was written. Set Base Coordinate Frame "
                     "would replace that file with the destination's base: to make a base volume "
                     "of this image, load a copy of it (in another folder) as destination.")
            return None
    problem = _target_problem(mat_path)
    if problem:
        mlr.warn(f"(mrAlignGUI) Nothing was written: {problem}")
        return None
    code = _code(vol.sform_code)
    original = None
    if code == 3:
        mlr.disp("(mrAlignGUI) Talairach volume (sform_code=3). Setting vol2tal and vol2mag "
                 "fields")
        base.vol2tal = np.asarray(vol.sform44, dtype=float)
        base.vol2mag = np.asarray(vol.qform44, dtype=float)
        new_hdr = vol
    else:
        sform = np.asarray(vol.qform44, dtype=float)
        new_hdr = nifti_io.set_sform(vol.copy(deep=False), sform)
        problem = header_write_problem(path)
        if problem:
            mlr.warn(f"(mrAlignGUI) Nothing was written: {problem}")
            return None
        on_disk = nifti_io.read_header(path)
        if not _same_layout(on_disk, vol):
            mlr.warn(f"(mrAlignGUI) {path} no longer has the dimensions / data type it had when "
                     "it was loaded: nothing was written (load the destination again)")
            return None
        original = _header_backup(path)
        try:
            if matlab:
                write_sform_into_header(
                    path, sform, None,
                    matlab_header=_mlr_image_write_nifti_header_bytes(new_hdr, path))
            else:
                write_sform_into_header(path, sform, effective_sform_code(new_hdr.sform_code))
        except BaseException as e:
            failed = _put_headers_back({path: (path, original)})
            mlr.warn(_undone_text(f"(mrAlignGUI) Writing the header of {path} failed "
                                  f"({type(e).__name__}: {e})", 1, failed))
            raise
        base.vol2mag = sform
        mlr.disp("(mrAlignGUI) Setting sform_code=1 and sform equal to qform and saving in nifti "
                 "header")
    mlr.disp(f"(mrAlignGUI) Saving {os.path.basename(mat_path)} file")
    try:
        written = _save_base_mat(_base_for_mat(base), mat_path)
    except BaseException as e:
        failed = _put_headers_back({path: (path, original)}) if original is not None else []
        mlr.warn(_undone_text(f"(mrAlignGUI) {os.path.basename(mat_path)} could not be saved "
                              f"({type(e).__name__}: {e})", int(original is not None), failed))
        raise
    state.volume_hdr = new_hdr
    state.vol_base = base
    return written


def write_tif(state, path=None):
    """writeTifMenuItem_Callback (File > Write Tif Image): 'Specify alignment file' (sic, *.tif),
    then the image the window shows (display.refresh_align_display, after Transpose / Flip) as an
    8-bit TIFF -- imwrite of a double RGB image in [0, 1] is im2uint8's round(255 * x)
    (io/tiff.py, uncompressed where MATLAB packs bits: the same pixels). Without a destination
    MATLAB fails (refreshAlignDisplay returns no image): a warning here. Returns the file
    written, or None."""
    if refuse_read_only(state, "Write Tif Image", None if path is None else path):
        return None
    if path is None:
        path = put_path_str_dialog(os.getcwd(), "Specify alignment file", "*.tif")
        if path is None:
            return None
    path = os.fspath(path)
    problem = _target_problem(path)
    if problem:
        mlr.warn(f"(mrAlignGUI) Nothing was written: {problem}")
        return None
    from .display import refresh_align_display
    img = refresh_align_display(state)
    if img is None or np.size(img) == 0:
        mlr.warn("(mrAlignGUI) Nothing to write: load a destination volume first")
        return None
    from ..io.tiff import write_tiff
    return write_tiff(path, np.asarray(img, dtype=float))


def get_fig_loc(name="mrAlignGUI"):
    """mrGetFigLoc(name): the figure position (MATLAB's [left bottom width height] from the
    screen's bottom left, in the figure's Units when it was saved -- characters for mrAlignGUI,
    whose .fig has Units 'characters'; align/runner.py converts) saved in ~/.mrDefaults.mat's
    figloc, or None."""
    from ..core import prefs
    prefs.get_pref("verbose")                      # (loads the file once)
    raw = prefs._state.get("raw") or {}
    figloc = raw.get("figloc") if isinstance(raw, dict) else None
    if isinstance(figloc, MatStruct) and name in figloc and not is_empty(figloc[name]):
        return np.asarray(figloc[name], dtype=float).ravel()
    return None


def _set_fig_loc(name, position) -> str:
    """mrSetFigLoc(name, pos) + saveMrDefaults: ``figloc.<name> = pos`` in the preferences file,
    nothing else changed (the file is read again just before writing, as core/prefs.py's
    save_prefs does; a file that cannot be written back whole is left alone)."""
    from ..core import prefs
    fn = prefs._state.get("file") or prefs.defaults_filename()
    raw = {}
    if os.path.isfile(fn):
        raw = prefs._read_prefs_file(fn, "the window position was not saved")
        if prefs._has_opaque(raw):
            raise prefs.PrefsFileError(f"{fn} holds values mrPyTools cannot write back: the "
                                       "window position was not saved")
    raw = dict(raw)
    figloc = raw.get("figloc")
    figloc = figloc.copy(deep=False) if isinstance(figloc, MatStruct) else MatStruct()
    figloc[name] = np.asarray(position, dtype=float).reshape(1, -1)
    raw["figloc"] = figloc
    if "prefs" not in raw:
        raw["prefs"] = MatStruct(**dict(prefs._state.get("prefs") or {}))
    matfile.savemat(fn, raw, compress=False)
    prefs._state["raw"] = raw
    prefs._state["file"] = fn
    return fn


def _clear_state(state):
    """``clear global ALIGN``: every field back to what mrAlign starts with (read_only kept, the
    redraw hook dropped)."""
    from .state import new_state
    fresh = new_state(read_only=state.read_only)
    for name in fresh.__dataclass_fields__:
        setattr(state, name, getattr(fresh, name))
    state.refresh_hook = None


def quit_align(state, position=None):
    """quitMenuItem_Callback (File > Quit): ``clear global ALIGN`` (the state cleared), then
    mrSetFigLoc('mrAlignGUI', position) and saveMrDefaults -- the window's position (MATLAB's
    [left bottom width height]) stored in ~/.mrDefaults.mat's figloc when ``position`` is given
    (the preferences themselves are saved when they are set: nothing else to write). The window
    closes itself. Returns the preferences file written, or None."""
    _clear_state(state)
    if position is None:
        return None
    try:
        return _set_fig_loc("mrAlignGUI", position)
    except Exception as e:  # noqa: BLE001  (quitting must not fail on the preferences file)
        mlr.warn(f"(mrAlignGUI) The window position was not saved: {e}")
        return None


def edit_preferences(state=None):
    """prefMenu_Callback (Edit > Preferences): mrEditPrefs -- the main window's Edit >
    Preferences dialog (edit/prefs.py); changed preferences are saved into ~/.mrDefaults.mat.
    Returns the changed values (None if cancelled)."""
    from ..edit.prefs import edit_prefs
    return edit_prefs()


#: mrAlignGUI.fig's menu items (state.MENU_TAGS) this module implements: Tag -> function, each
#: called as ``fn(state)`` (Quit also takes the window's ``position=``)
MENU_COMMANDS = {
    "loadVolMenuItem": load_vol, "loadInplaneMenuItem": load_inplane,
    "loadSourceAsDestination": load_source_as_destination, "saveAlignMenuItem": save_align,
    "saveAlignToFileMenuItem": save_align_to_file,
    "saveAlignedSourceMenuItem": save_aligned_source,
    "saveResampledDestination": save_resampled_destination,
    "importAlignMenuItem": import_align, "composeAlignmentMenuItem": compose_alignment,
    "importOldAlignMenuItem": import_old_align,
    "importAlignFromFlirtMenuItem": import_align_from_flirt,
    "exportAlignMenuItem": export_align, "exportOldAlignMenuItem": export_old_align,
    "setBaseCoordinateFrameMenuItem": set_base_coordinate_frame,
    "writeTifMenuItem": write_tif, "quitMenuItem": quit_align, "prefMenu": edit_preferences,
}
