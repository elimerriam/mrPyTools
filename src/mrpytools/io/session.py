"""Reading and writing mrTools session files.

=====================================  =====================================================
MATLAB                                 here
=====================================  =====================================================
loadSession / saveSession              :func:`load_session` / :func:`save_session`
load(analysis) in loadAnalysis         :func:`load_analysis_file`
save in saveAnalysis (no merge)        :func:`save_analysis_file`
loadROI / saveROI (file part)          :func:`load_roi_file` / :func:`save_roi_file`
base sidecar <anat>.mat                :func:`load_base_sidecar` / :func:`save_base_sidecar`
mlrLoadLastView / mrSaveView           :func:`load_last_view` / :func:`save_last_view`
=====================================  =====================================================

These functions only deal with files; installing analyses/ROIs/bases into a view (with
reconcile, merge, etc.) is done by the view layer, as in MATLAB's viewSet.

Nothing here creates directories as a side effect of *reading* (MATLAB's viewGet does, which
recreates pruned Raw/ folders); writers create the directory they write into.

A second writer (not in MATLAB): the same session may be open in MATLAB's mrLoadRet and here, and
whoever saves mrSession.mat last silently discards what the other added. So the file is stamped
when it is read (:func:`load_session` with ``return_stamp``) and written
(:class:`PendingSessionFile` builds the stamp from the bytes it writes): its size, mtime, the
SHA-256 of its bytes and the bytes themselves (:class:`SessionStamp`); :func:`session_change`
tells whether the file on disk is still the one stamped -- the same bytes, or the same content
written differently (:func:`content_digest`) --, :func:`session_differences` what overwriting it
would discard. core/mlr.py's ``save_session`` serialises the session first
(:class:`PendingSessionFile`), checks the file immediately before renaming the new one into
place, asks before overwriting a changed file and raises :class:`SessionChangedError` when it may
not.

Read-only (the GUI's --read-only): every writer here asks io/writeguard.py first, with the path
it is about to write; inside the folder of a session open read-only it raises
``ReadOnlySessionError`` and writes nothing (files elsewhere -- a test's tmp_path, an ROI saved
into another folder -- are written).
"""

from __future__ import annotations

import datetime
import functools
import hashlib
import os
import shutil
import struct
import tempfile
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import matfile
from .matfile import MatStruct, MatStructArray, MatOpaque, as_list, is_empty
from .writeguard import check_write
from ..core.mlrutil import fix_bad_chars, stripext, get_last_dir
from ..core.validate import isscan

__all__ = [
    "load_session", "save_session", "load_analysis_file", "save_analysis_file", "analysis_path",
    "load_roi_file", "save_roi_file", "load_base_sidecar", "save_base_sidecar",
    "load_last_view", "save_last_view", "SessionFileError", "SessionChangedError",
    "SessionStamp", "SessionChange", "session_stamp", "session_change", "session_differences",
    "keep_overwritten_copy", "content_digest", "PendingSessionFile", "format_time",
]


class SessionFileError(Exception):
    pass


class SessionChangedError(SessionFileError):
    """mrSession.mat was **not** written: another program (MATLAB's mrLoadRet, another
    mrPyTools) changed it since this one read or last wrote it, and overwriting it was declined
    -- or there was nobody to ask (no GUI). ``change`` is the :class:`SessionChange`. What the
    command changed is in memory only; ``core.mlr.save_session(force=True)`` overwrites.

    ``declined``: core/ui.py ``report_error`` shows ``summary`` as a warning (log and status
    bar) instead of an error dialog with a traceback -- in the GUI the user has just answered
    Cancel to the question that explained it all. ``summary`` may be given (a command that was
    not run at all: core/mlr.py ``check_session_file``)."""

    declined = True
    summary = ("mrSession.mat was not saved (another program changed it, and overwriting it was "
               "cancelled): this command's change is in memory only")

    def __init__(self, message, change=None, summary=None):
        super().__init__(message)
        self.change = change
        if summary:
            self.summary = summary


# ----------------------------------------------------------------------------------------------
# mrSession.mat
# ----------------------------------------------------------------------------------------------
#: a MAT file's header: 116 bytes of text (which hold the time it was written), subsystem
#: offset, version, endian indicator; the variables follow
MAT_HEADER_BYTES = 128
#: how a MAT v7.3 file (HDF5, which mrpytools cannot read) starts
_V73_HEADER = b"MATLAB 7.3 MAT-file"


def _session_file(home_dir) -> str:
    return os.path.join(os.fspath(home_dir), "mrSession.mat")


@dataclass(frozen=True)
class SessionStamp:
    """mrSession.mat as this program last read or wrote it: the file's real path, size,
    modification time (ns) and the SHA-256 of its bytes -- and of its bytes after the 128-byte
    MAT header, whose text holds the time the file was written, so that a save of the same
    session counts as no change. ``taken``: when the stamp was taken (seconds since the
    epoch). ``data``: the bytes themselves, kept for :attr:`content_digest` (computed only when
    both hashes differ), for the copy kept when the file is overwritten and for the backup
    (``mode``: the file's permission bits)."""
    path: str
    size: int
    mtime_ns: int
    sha256: str
    content_sha256: str
    taken: float = field(default=0.0, compare=False)
    data: bytes | None = field(default=None, compare=False, repr=False)
    mode: int | None = field(default=None, compare=False, repr=False)

    @classmethod
    def of_bytes(cls, path, data: bytes, st=None) -> "SessionStamp":
        """The stamp of ``data``, the bytes of ``path`` (``st``: their os.stat result)."""
        st = st if st is not None else os.stat(path)
        data = bytes(data)
        return cls(path=os.path.realpath(os.fspath(path)), size=len(data), mtime_ns=st.st_mtime_ns,
                   sha256=hashlib.sha256(data).hexdigest(),
                   content_sha256=hashlib.sha256(data[MAT_HEADER_BYTES:]).hexdigest(),
                   taken=time.time(), data=data, mode=st.st_mode & 0o7777)

    @property
    def hdf5(self) -> bool:
        """A MAT v7.3 (HDF5) file, which mrpytools cannot read (MATLAB saves mrSession.mat in
        the format its MAT-file preference names: saveSession.m passes no version)."""
        return self.data is not None and self.data[:len(_V73_HEADER)] == _V73_HEADER

    @functools.cached_property
    def content_digest(self) -> str | None:
        """:func:`content_digest` of the decoded file (None if it cannot be decoded, e.g. a
        v7.3 file): equal for the same session written by MATLAB and by mrPyTools, which encode
        it differently (MATLAB: text as UTF-8, integer-valued doubles as small integer types;
        mrPyTools: UTF-16 and doubles). Computed on first use (~60 ms for the example
        session's 383 kB file) and kept."""
        if self.data is None or self.hdf5:
            return None
        try:
            return content_digest(matfile.loadmat(self.data))
        except Exception:  # noqa: BLE001  (not a MAT file mrpytools reads: cannot tell)
            return None

    def same_content(self, other) -> bool:
        """True if ``other`` is the same file, the same session saved again (the bytes after the
        header are equal) or the same content encoded differently (:attr:`content_digest`)."""
        if other is None:
            return False
        if self.sha256 == other.sha256 or self.content_sha256 == other.content_sha256:
            return True
        mine = self.content_digest
        return mine is not None and mine == other.content_digest


def _read_stamped(path):
    """The bytes of ``path`` and their :class:`SessionStamp` (stat of the file read, so that a
    file replaced meanwhile cannot mix two versions)."""
    with open(path, "rb") as f:
        data = f.read()
        st = os.fstat(f.fileno())
    return data, SessionStamp.of_bytes(path, data, st)


def session_stamp(home_dir) -> SessionStamp | None:
    """The stamp of ``<home_dir>/mrSession.mat`` as it is now, or None if there is none."""
    try:
        return _read_stamped(_session_file(home_dir))[1]
    except FileNotFoundError:
        return None


# ----------------------------------------------------------------------------------------------
# the content of a MAT file, independent of how it is encoded
# ----------------------------------------------------------------------------------------------
def content_digest(value) -> str:
    """SHA-256 of a canonical form of decoded MAT-file content (``matfile.loadmat``'s result:
    ``{name: value}``, or any value), the same whichever program wrote the file. Types are
    normalised where MATLAB and mrPyTools may choose differently for the same value: numbers
    and logicals by value as float64 (NaN as one NaN, -0 as 0), with their MATLAB dimensions;
    text as UTF-8; empty numeric arrays, empty text and ``[]`` alike. Kept: struct field order
    and classes, struct and cell dimensions, the variables (by name). Raises TypeError for a
    value it does not know (the caller then cannot tell, and treats the file as changed)."""
    h = hashlib.sha256()
    _digest(h, value)
    return h.hexdigest()


def _put(h, tag: bytes, *parts: bytes):
    h.update(tag)
    for p in parts:
        h.update(struct.pack("<Q", len(p)))
        h.update(p)


def _dims_bytes(shape) -> bytes:
    dims = [int(x) for x in shape] or [1, 1]
    if len(dims) == 1:
        dims = [1] + dims
    while len(dims) > 2 and dims[-1] == 1:
        dims.pop()
    return struct.pack(f"<{len(dims)}Q", *dims)


def _numbers(a: np.ndarray) -> bytes:
    a = np.asarray(a, dtype=np.float64)
    a = np.where(np.isnan(a), np.nan, a) + 0.0          # one NaN; -0 + 0 = +0
    return a.astype("<f8").tobytes(order="F")


def _digest(h, x):
    if x is None:
        _put(h, b"E")
    elif isinstance(x, dict):                           # the variables of a file
        _put(h, b"V", struct.pack("<Q", len(x)))
        for name in sorted(x):
            _put(h, b"n", str(name).encode("utf-8"))
            _digest(h, x[name])
    elif isinstance(x, (MatStruct, MatStructArray)):
        elems = as_list(x)
        fields = list(x.fieldnames)
        _put(h, b"S", str(matfile.mat_classname(x) or "").encode("utf-8"), _dims_bytes(x.shape),
             "\x00".join(fields).encode("utf-8"))
        for e in elems:
            for f in fields:
                _digest(h, e.get(f))
    elif isinstance(x, str):
        if x:
            _put(h, b"T", x.encode("utf-8", errors="surrogatepass"))
        else:
            _put(h, b"E")
    elif isinstance(x, MatOpaque):
        _put(h, b"O", str(x.mxclass).encode("utf-8"), str(x.classname).encode("utf-8"))
    elif isinstance(x, (bool, int, float, np.bool_, np.integer, np.floating)):
        _put(h, b"N", _dims_bytes((1, 1)), _numbers(np.asarray([x])))
    elif isinstance(x, (complex, np.complexfloating)):
        z = np.asarray([x], dtype=np.complex128)
        _put(h, b"Z", _dims_bytes((1, 1)), _numbers(z.real), _numbers(z.imag))
    elif isinstance(x, np.ndarray):
        kind = x.dtype.kind
        if kind == "O":                                 # cell
            _put(h, b"C", _dims_bytes(x.shape))
            for e in x.ravel(order="F"):
                _digest(h, e)
        elif x.size == 0 and kind in "biufcUS":
            _put(h, b"E")
        elif kind in "US":                              # char matrix
            chars = "".join(str(c) for c in x.ravel(order="F"))
            _put(h, b"t", _dims_bytes(x.shape), chars.encode("utf-8", errors="surrogatepass"))
        elif kind == "c":
            _put(h, b"Z", _dims_bytes(x.shape), _numbers(x.real), _numbers(x.imag))
        elif kind in "biuf":
            _put(h, b"N", _dims_bytes(x.shape), _numbers(x))
        else:
            raise TypeError(f"content_digest: unsupported array dtype {x.dtype}")
    else:
        raise TypeError(f"content_digest: unsupported value {type(x).__name__}")


# ----------------------------------------------------------------------------------------------
# what changed
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SessionChange:
    """mrSession.mat is not the file this program last read or wrote: ``recorded`` is the stamp
    then, ``current`` the stamp now (None: the file is gone)."""
    path: str
    recorded: SessionStamp
    current: SessionStamp | None

    @property
    def moved(self) -> bool:
        """The file is another one than the file stamped (``recorded.path``): the session's
        directory changed (viewSet homeDir) to one holding another mrSession.mat, or a link was
        re-pointed."""
        return self.current is not None and self.current.path != self.recorded.path

    def describe(self) -> str:
        """'at 10:32:05; modified 10:41:17, now 391 kB, was 383 kB' -- when this program read or
        last wrote the file, when it was modified since and how its size changed ('...; the file
        is gone now' if it is); dates are added for another day."""
        text = f"at {_when(self.recorded.taken)}"
        if self.current is None:
            return text + "; the file is gone now"
        return (text + f"; modified {_when(self.current.mtime_ns / 1e9)}, now "
                f"{_kb(self.current.size)}, was {_kb(self.recorded.size)}")


def format_time(seconds) -> str:
    """'10:41:17' (seconds since the epoch, local time); the date is added for another day."""
    t = datetime.datetime.fromtimestamp(seconds)
    return t.strftime("%H:%M:%S" if t.date() == datetime.date.today() else "%Y-%m-%d %H:%M:%S")


_when = format_time


def _kb(n) -> str:
    return f"{n / 1000:.0f} kB" if n >= 10_000 else f"{n} bytes"


_UNREAD = object()


def session_change(home_dir, recorded: SessionStamp | None,
                   current=_UNREAD) -> SessionChange | None:
    """How ``<home_dir>/mrSession.mat`` differs from ``recorded`` -- the stamp of what this
    program read or last wrote -- or None: the same file, the same session saved again or the
    same content encoded differently (:meth:`SessionStamp.same_content`), or nothing to compare
    with (no stamp: a session made in memory; a home directory changed to one without a
    mrSession.mat). A file at another real path than the one stamped (viewSet homeDir to a
    directory holding another session; a re-pointed link) is compared all the same
    (:attr:`SessionChange.moved`). ``current``: the stamp of the file as the caller has just
    read it (None: there is none); by default it is read here."""
    if recorded is None:
        return None
    path = _session_file(home_dir)
    if current is _UNREAD:
        current = session_stamp(home_dir)
    if current is None and os.path.realpath(path) != recorded.path:
        return None                         # a new place with no session file: nothing to lose
    if current is not None and current.same_content(recorded):
        return None
    return SessionChange(path=path, recorded=recorded, current=current)


def session_differences(disk_groups, memory_groups, limit: int = 6) -> list:
    """What overwriting a changed mrSession.mat with ``memory_groups`` would discard, as far as
    its groups and scans tell (scans are known by their file names): groups, and scans of a
    group, that are in the file (``disk_groups``) and not in memory. Lines of text, at most
    ``limit`` (then '... and n more'); empty if no group or scan would go -- other fields
    (descriptions, frame counts, stimulus files, ...) may still differ."""
    def scans(groups):
        out = {}
        for g in as_list(groups):
            out.setdefault(str(g.get("name")), []).extend(
                str(sp.get("fileName")) for sp in as_list(g.get("scanParams")))
        return out
    disk, mem = scans(disk_groups), scans(memory_groups)
    lines = []
    for name, files in disk.items():
        if name not in mem:
            lines.append(f"group {name} ({len(files)} scan{'s' if len(files) != 1 else ''})")
            continue
        only = [f for f in files if f not in mem[name]]
        if only:
            shown = ", ".join(only[:3]) + (", ..." if len(only) > 3 else "")
            lines.append(f"{len(only)} scan{'s' if len(only) != 1 else ''} of group {name} "
                         f"({shown})")
    if len(lines) > limit:
        lines = lines[:limit - 1] + [f"... and {len(lines) - limit + 1} more"]
    return lines


def keep_overwritten_copy(home_dir, stamp: SessionStamp | None = None) -> str | None:
    """Keep ``<home_dir>/mrSession.mat`` as ``mrSession.overwritten-<yyyymmdd-HHMMSS>.mat``
    (another name if that exists) before it is overwritten although another program changed it:
    that program's version stays recoverable (mrSession.mat.bak is replaced at every save).
    With ``stamp`` (with its bytes) the copy is exactly the version stamped -- the one the user
    agreed to overwrite --, else the file on disk is copied. Returns the copy's path, or None if
    there is nothing to keep."""
    path = _session_file(home_dir)
    check_write(path, what="mrSession.mat (the copy kept before overwriting it)")
    if stamp is None or stamp.data is None:
        if not os.path.isfile(path):
            return None
    stem = os.path.join(os.path.dirname(path),
                        "mrSession.overwritten-" + time.strftime("%Y%m%d-%H%M%S"))
    out, k = stem + ".mat", 1
    while os.path.exists(out):
        k += 1
        out = f"{stem}-{k}.mat"
    if stamp is None or stamp.data is None:
        shutil.copy2(path, out)
    else:
        _write_copy(out, stamp)
    return out


def _umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


def _write_copy(dst, stamp: SessionStamp):
    """Write the bytes of ``stamp`` to ``dst`` (atomically) with the stamped file's permission
    bits and modification time, as shutil.copy2 would have copied it."""
    d = os.path.dirname(os.path.abspath(dst))
    fd, tmp = tempfile.mkstemp(prefix=".mrpy_", suffix=".mat", dir=d)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(stamp.data)
        os.chmod(tmp, stamp.mode if stamp.mode is not None else 0o666 & ~_umask())
        os.utime(tmp, ns=(stamp.mtime_ns, stamp.mtime_ns))
        os.replace(tmp, dst)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


class PendingSessionFile:
    """mrSession.mat about to be written: ``session`` and ``groups`` serialised, compressed and
    fsynced to a temporary file beside the file it will replace (MATLAB's default v7 format;
    through a link, as matfile.savemat writes). All the slow work is done when this is made, so
    that a check of the file on disk can come immediately before :meth:`commit` renames the new
    file into place (core/mlr.py ``save_session``); :meth:`discard` removes it instead.

    ``stamp`` is the :class:`SessionStamp` of the bytes written and of the temporary file's stat
    (a rename keeps size and mtime) -- never of the file read back after the rename, which might
    by then be another program's. ``path``: <home_dir>/mrSession.mat."""

    def __init__(self, home_dir, session, groups):
        self.path = _session_file(home_dir)
        self.target = os.path.realpath(self.path)
        self.tmp = None
        self.backup_problem = None
        check_write(self.path, what="mrSession.mat")    # (before the temporary file is made)
        mode = (os.stat(self.target).st_mode & 0o7777 if os.path.exists(self.target)
                else 0o666 & ~_umask())
        fd, self.tmp = tempfile.mkstemp(prefix=".mrpy_", suffix=".mat",
                                        dir=os.path.dirname(self.target))
        os.close(fd)
        try:
            matfile.savemat(self.tmp, {"session": session, "groups": groups}, atomic=False)
            os.chmod(self.tmp, mode)    # mkstemp makes it 0600; keep the file readable by the lab
            with open(self.tmp, "r+b") as f:
                data = f.read()
                f.flush()
                os.fsync(f.fileno())
                st = os.fstat(f.fileno())
            self.stamp = SessionStamp.of_bytes(self.target, data, st)
        except BaseException:
            self.discard()
            raise

    def commit(self, replaced: SessionStamp | None = None, backup: bool = True) -> SessionStamp:
        """Rename the new file into place; then, with ``backup``, write ``replaced`` -- the stamp
        (with its bytes) of the file just replaced, as the caller last checked it -- to
        mrSession.mat.bak. A backup that cannot be written does not undo the save: its reason is
        kept in ``backup_problem``. Returns :attr:`stamp`."""
        os.replace(self.tmp, self.target)
        self.tmp = None
        if backup and replaced is not None and replaced.data is not None:
            try:
                _write_copy(self.path + ".bak", replaced)
            except OSError as e:
                self.backup_problem = f"mrSession.mat.bak was not written ({e})"
        return self.stamp

    def discard(self):
        """Remove the temporary file (nothing is written); a no-op after :meth:`commit`."""
        if self.tmp is not None:
            try:
                os.unlink(self.tmp)
            except OSError:
                pass
            self.tmp = None


def load_session(home_dir, validate: bool = True, return_stamp: bool = False):
    """loadSession: returns ``(session, groups, problems)`` -- and, with ``return_stamp``, the
    :class:`SessionStamp` of the bytes read as a fourth value.

    ``groups`` is kept exactly as stored (a :class:`MatStructArray` for several groups, a
    :class:`MatStruct` for one). With ``validate`` every scanParams goes through
    :func:`isscan` (defaults filled, fields sorted), as MATLAB does on load; ``problems``
    lists scans MATLAB would report as invalid.
    """
    path = _session_file(home_dir)
    if not os.path.isfile(path):
        raise SessionFileError(f"No mrSession.mat in {home_dir}")
    data, stamp = _read_stamped(path)
    d = matfile.loadmat(data)
    if "session" not in d:
        raise SessionFileError("No session variable in mrSession.mat (probably wrong version file)")
    session = d["session"]
    groups = d.get("groups")
    problems = []
    if validate and groups is not None:
        for gi, g in enumerate(as_list(groups)):
            sp = g.get("scanParams")
            scans = as_list(sp)
            if not scans:
                continue
            new = []
            for si, s in enumerate(scans):
                tf, s2 = isscan(s)
                if not tf:
                    problems.append(f"Scan {si + 1} in group {gi + 1} ({g.get('name')}) is invalid")
                new.append(s2)
            if isinstance(sp, MatStruct):
                g.scanParams = new[0]
            else:
                g.scanParams = MatStructArray(new, None, sp.shape)
    if return_stamp:
        return session, groups, problems, stamp
    return session, groups, problems


def save_session(home_dir, session, groups, backup: bool = True) -> str:
    """saveSession's file part: write mrSession.mat (MATLAB default v7 format).

    With ``backup`` the file replaced is kept as ``mrSession.mat.bak``. Writes whatever is on
    disk: the check against a second writer is core/mlr.py's ``save_session``.
    """
    pending = PendingSessionFile(home_dir, session, groups)
    try:
        pending.commit(session_stamp(home_dir) if backup else None, backup=backup)
    finally:
        pending.discard()
    if pending.backup_problem:
        warnings.warn(f"(saveSession) {pending.backup_problem}")
    return pending.path


# ----------------------------------------------------------------------------------------------
# analyses
# ----------------------------------------------------------------------------------------------
def analysis_path(home_dir, analysis: MatStruct, name: str | None = None) -> str:
    """<home>/<groupName>/<analysis.type>/<name>.mat (viewGet 'analysisdir' + saveAnalysis)."""
    name = name or analysis.name
    return os.path.join(os.fspath(home_dir), analysis.groupName, analysis.type, name + ".mat")


def load_analysis_file(path, name: str | None = None) -> MatStruct:
    """The file part of loadAnalysis: first variable of the file; ``name`` := variable name
    (or the ``name`` argument). Validation/reconcile happen when installing into a view."""
    path = os.fspath(path)
    if not path.endswith(".mat"):
        path = stripext(path) + ".mat"
    if not os.path.isfile(path):
        # loadAnalysis also tries <dir>/<name>/<name>.mat
        alt = os.path.join(os.path.dirname(path), stripext(get_last_dir(path)), get_last_dir(path))
        if os.path.isfile(alt):
            path = alt
        else:
            raise FileNotFoundError(f"Analysis {path} not found.")
    d = matfile.loadmat(path)
    if not d:
        raise SessionFileError(f"{path} contains no variables")
    var, analysis = next(iter(d.items()))
    if not isinstance(analysis, MatStruct):
        raise SessionFileError(f"{path}: first variable is not a struct")
    analysis.name = name if name is not None else var
    return analysis


def save_analysis_file(analysis: MatStruct, path=None, home_dir=None) -> str:
    """The write part of saveAnalysis (overwrite; merging is done by the view layer).

    The file name is ``<analysis.name>.mat``; the variable name is fixBadChars(name).
    """
    if path is None:
        if home_dir is None:
            raise ValueError("give path or home_dir")
        path = analysis_path(home_dir, analysis)
    check_write(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    var = fix_bad_chars(analysis.name)
    matfile.savemat(path, {var: analysis})
    return path


# ----------------------------------------------------------------------------------------------
# ROIs
# ----------------------------------------------------------------------------------------------
def load_roi_file(path) -> MatStruct:
    """The file part of loadROI: first variable; ``roi.name`` := variable name."""
    path = stripext(os.fspath(path)) + ".mat"
    d = matfile.loadmat(path)
    if not d:
        raise SessionFileError(f"{path} contains no variables")
    var, roi = next(iter(d.items()))
    if not isinstance(roi, MatStruct):
        raise SessionFileError(f"{path}: first variable is not a struct")
    roi.name = var
    return roi


def save_roi_file(roi: MatStruct, roi_dir) -> str:
    """The write part of saveROI: <roiDir>/<fixBadChars(name)>.mat with that variable name."""
    var = fix_bad_chars(roi.name)
    path = os.path.join(os.fspath(roi_dir), var + ".mat")
    check_write(path)
    os.makedirs(os.fspath(roi_dir), exist_ok=True)
    matfile.savemat(path, {var: roi})
    return path


# ----------------------------------------------------------------------------------------------
# base anatomy sidecar
# ----------------------------------------------------------------------------------------------
def load_base_sidecar(image_path) -> MatStruct | None:
    """Return the ``base`` struct stored in <stem>.mat next to an anatomy image, or None.

    (A tseries sidecar may contain averaging/motion-comp params instead; then None.)"""
    mat = stripext(os.fspath(image_path)) + ".mat"
    if not os.path.isfile(mat):
        return None
    d = matfile.loadmat(mat)
    b = d.get("base")
    return b if isinstance(b, MatStruct) else None


def save_base_sidecar(base: MatStruct, image_path) -> str:
    """saveAnat's sidecar: ``base`` with data=[] and hdr=[] and handle fields emptied."""
    mat = stripext(os.fspath(image_path)) + ".mat"
    check_write(mat)
    b = base.copy(deep=False)
    b.data = None
    b.hdr = None
    for f in ("h", "hROI"):
        if f in b:
            b[f] = None
    matfile.savemat(mat, {"base": b})
    return mat


# ----------------------------------------------------------------------------------------------
# mrLastView.mat
# ----------------------------------------------------------------------------------------------
def load_last_view(home_dir):
    """mlrLoadLastView: returns ``(view, viewSettings)`` or ``(None, None)`` if absent."""
    return load_last_view_file(os.path.join(os.fspath(home_dir), "mrLastView.mat"))


def load_last_view_file(path):
    """mlrLoadLastView(filename): ``(view, viewSettings)`` from a given file, or ``(None, None)``.

    Deviation: MATLAB >= R2014b refuses a file whose viewSettings.version is < 2 (old-style
    figure handles) and renames it to mrLastView.mat.old; we can read such files, so we load
    them with a warning and never rename anything."""
    path = os.fspath(path)
    if not os.path.isfile(path):
        return None, None
    d = matfile.loadmat(path)
    vs = d.get("viewSettings")
    view = d.get("view")
    ver = vs.get("version") if isinstance(vs, MatStruct) else None
    if ver is None or float(ver) < 2.0:
        warnings.warn(f"{path} has no viewSettings.version >= 2 (old-style figure handles); "
                      "MATLAB >= R2014b would rename it to mrLastView.mat.old. Loading it anyway.")
    return view, vs


def _clear_handles(view: MatStruct) -> MatStruct:
    """Copy of a view with graphics handles replaced by [] (they cannot be written)."""
    v = view.copy(deep=False)
    bases = v.get("baseVolumes")
    if isinstance(bases, (MatStruct, MatStructArray)):
        nb = bases.copy(deep=False) if isinstance(bases, MatStructArray) else bases.copy(deep=False)
        for b in as_list(nb):
            for f in ("h", "hROI"):
                if f in b:
                    b[f] = None
        v.baseVolumes = nb
    if "figure" in v and not isinstance(v.figure, (float, int)):
        v.figure = None
    return v


def save_last_view(home_dir, view: MatStruct, view_settings: MatStruct | None = None,
                   compress: bool = False) -> str:
    """mrSaveView's file part: ``view`` + ``viewSettings`` (version 2.0, panels as given).

    MATLAB writes this file with ``-V6`` (uncompressed); ``compress=True`` writes a much
    smaller v7 file that MATLAB also reads.
    """
    path = os.path.join(os.fspath(home_dir), "mrLastView.mat")
    check_write(path)
    vs = view_settings.copy(deep=False) if view_settings is not None else MatStruct(panels=None)
    vs.version = 2.0
    v = _clear_handles(view)
    matfile.savemat(path, {"view": v, "viewSettings": vs}, compress=compress)
    return path
