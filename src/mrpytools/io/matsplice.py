"""Rewrite some fields of one struct variable in a MAT v5 file and keep every other byte.

io/matfile.py reads what it cannot represent -- function handles, MCOS objects, sparse arrays --
as :class:`~mrpytools.io.matfile.MatOpaque` placeholders and writes them back as ``[]``. An mgl
stimfile holds such values (``myscreen.eyetracker.callback`` is a struct of function handles), so
a stimfile edited in mrPyTools -- Edit > Scan > Edit Stimfile's Delete volume changes
``myscreen.events`` and ``myscreen.volnum`` (plot/editstimfile.py) -- is not re-encoded as a
whole: :func:`replace_struct_fields` copies the file's top-level elements as they are and
re-encodes only the named fields of one 1x1 struct variable, whose other fields keep their bytes
too (the function handles among them).

The result is written to a temporary file next to the destination, read back and compared with
what was meant (the new fields as given, every other variable and field as in the source file),
and only then renamed into place. A big-endian file, a struct array, an object, a field that
would hold a placeholder or an added field whose name MATLAB would refuse raise
:class:`~mrpytools.io.matfile.MatFileError` before anything is written.

:func:`remove_struct_array_elements` deletes elements of a struct array held in a field of a 1x1
struct variable -- MATLAB's ``view.baseVolumes(baselist) = []``, Export to mrLoadRet-4.5's last
step (align/session_export.py) -- without decoding or re-encoding anything: the elements left are
copied byte for byte, so the graphics handles mrSaveView stores in ``baseVolumes(i).h`` (MCOS
objects, which the writer cannot write) keep their bytes, and the subsystem data they refer to by
object number is kept as it is. It reads the file through a memory map and writes it piece by
piece, so a mrLastView.mat of a few hundred MB is not held in memory twice; its check compares
byte ranges instead of decoding the whole file twice.
"""

from __future__ import annotations

import os
import struct as _struct
import tempfile
import time
import zlib

from .matfile import (MatFileError, MatOpaque, _Reader, _read_header, _valid_varname, _Writer,
                      loadmat, mat_diff, miCOMPRESSED, miINT8, miINT32, miMATRIX, mxOPAQUE,
                      mxSTRUCT)
from .writeguard import check_write

__all__ = ["replace_struct_fields", "top_level_elements", "remove_struct_array_elements",
           "struct_array_deletion_problem", "struct_array_layout", "read_struct_field"]


def _contains_opaque(v) -> bool:
    """Whether ``v`` holds a value the writer would turn into ``[]``."""
    return _count_opaque(v) > 0


def top_level_elements(buf: bytes, reader: _Reader) -> list:
    """The file's top-level data elements as ``(start, next, mdtype, name)``: ``name`` is the
    variable's name, or None for the subsystem data (the element the header's subsystem offset
    points to). (An opaque variable -- an MCOS object such as a graphics handle -- has its name
    right after its flags, without dimensions: read as io/matfile.py's read_matrix reads it.)"""
    out = []
    pos, n = 128, len(buf)
    subsys = reader.subsys_offset()
    while pos + 8 <= n:
        mdtype, nbytes, ds, nxt = reader.read_tag(buf, pos)
        if nxt > n:
            raise MatFileError(f"truncated MAT file: an element at byte {pos} runs past its end")
        if pos == subsys:
            out.append((pos, nxt, mdtype, None))
            pos = nxt
            continue
        if mdtype == miCOMPRESSED:
            head = zlib.decompressobj().decompress(bytes(buf[ds:ds + nbytes]), 4096)
            data, start = head, reader.read_tag(head, 0)[2]
        elif mdtype == miMATRIX:
            data, start = buf, ds
        else:
            raise MatFileError(f"unexpected top-level data type {mdtype}")
        flags, p = reader.read_numeric(data, start)        # array flags
        if int(flags[0]) & 0xFF != mxOPAQUE:
            _, p = reader.read_numeric(data, p)            # dimensions
        _, name_b, _ = reader.read_raw(data, p)
        out.append((pos, nxt, mdtype, name_b.decode("latin-1").rstrip("\x00")))
        pos = nxt
    return out


def _parse_struct(data: bytes, start: int, nbytes: int, reader: _Reader, var_name: str):
    """The pieces of a 1x1 struct's miMATRIX body that starts at ``start``: the raw bytes of its
    flags, dimensions and name sub-elements, its field names, and each field's raw element."""
    end = start + nbytes
    flags, p_dims = reader.read_numeric(data, start)
    mxc = int(flags[0]) & 0xFF
    if mxc != mxSTRUCT:
        raise MatFileError(f"variable {var_name!r} is not a struct (MATLAB class {mxc})")
    dims, p_name = reader.read_numeric(data, p_dims)
    if tuple(int(d) for d in dims) != (1, 1):
        raise MatFileError(f"variable {var_name!r} is a {tuple(int(d) for d in dims)} struct "
                           f"array, not a 1x1 struct")
    _, _, p = reader.read_raw(data, p_name)
    head = bytes(data[start:p])                            # flags, dims and name, as they are
    fl, p = reader.read_numeric(data, p)
    flen = int(fl[0])
    _, names_b, p = reader.read_raw(data, p)
    nf = len(names_b) // flen if flen else 0
    names = [names_b[i * flen:(i + 1) * flen].split(b"\x00")[0].decode("latin-1")
             for i in range(nf)]
    fields = []
    for f in names:
        mdtype, _nb, _eds, nxt = reader.read_tag(data, p)
        if mdtype != miMATRIX:
            raise MatFileError(f"field {f!r} of {var_name!r} is not a matrix element")
        fields.append((f, bytes(data[p:nxt])))
        p = nxt
    if p > end:
        raise MatFileError(f"variable {var_name!r}: its fields run past the element's end")
    return head, fields


def _struct_element(head: bytes, fields: list) -> bytes:
    """A miMATRIX element of a struct from its head (flags, dims, name) and ``[(name,
    raw_element)]``: the field-name length is the longest name + 1, as MATLAB writes it."""
    names = [f for f, _ in fields]
    flen = max((len(f) for f in names), default=0) + 1
    if flen > 64:
        raise MatFileError("a struct field name longer than 63 characters")
    body = head + _Writer.elem(miINT32, _struct.pack("<i", flen))
    body += _Writer.elem(miINT8, b"".join(f.encode("latin-1").ljust(flen, b"\x00")
                                          for f in names))
    body += b"".join(raw for _, raw in fields)
    return _struct.pack("<II", miMATRIX, len(body)) + body


def _encode_field(name: str, value) -> bytes:
    if _contains_opaque(value):
        raise MatFileError(f"field {name!r}: a value mrPyTools cannot write (function handle, "
                           f"object or sparse array)")
    return _Writer().matrix(value)


def _header(original: bytes, subsys: int, header_text) -> bytes:
    """A new 128-byte header: the text, the subsystem offset (as it was when there is none),
    the original version and endian bytes."""
    if header_text is None:
        header_text = ("MATLAB 5.0 MAT-file, Platform: mrpytools, Created on: "
                       + time.strftime("%a %b %d %H:%M:%S %Y"))
    text = header_text.encode("latin-1")[:116].ljust(116, b" ")
    raw = original[116:124]
    sub = raw if raw in (b"\x00" * 8, b" " * 8) else _struct.pack("<Q", subsys)
    return text + sub + original[124:128]


def replace_struct_fields(src_path, dst_path, var_name: str, fields: dict, *,
                          header_text: str | None = None, verify: bool = True) -> dict:
    """Write ``dst_path``: the MAT file ``src_path`` with the fields ``fields`` ({name: value})
    of its 1x1 struct variable ``var_name`` replaced -- a name the struct does not have is added
    after its fields -- and every other byte of every other field and variable kept.

    The new element is compressed if the old one was (miCOMPRESSED), plain otherwise (mgl saves
    its stimfiles uncompressed); a subsystem element after it keeps its contents, the header its
    new offset. With ``verify`` the written file is read back before it replaces ``dst_path``:
    the replaced fields must read back equal to ``fields`` and everything else equal to the
    source. ``src_path`` and ``dst_path`` may be the same file (it is replaced atomically).
    Returns ``{'replaced': [...], 'added': [...], 'compressed': bool}``. Inside the folder of a
    session open read-only nothing is written (io/writeguard.py)."""
    check_write(dst_path)
    buf, e, _ = _read_header(src_path)
    if e != "<":
        raise MatFileError("a big-endian MAT file cannot be edited in place")
    reader = _Reader(buf, e)
    elements = top_level_elements(buf, reader)
    hits = [k for k, el in enumerate(elements) if el[3] == var_name]
    if not hits:
        raise MatFileError(f"no variable {var_name!r} in {src_path}")
    k = hits[-1]                       # (MATLAB's load keeps the last of two of the same name)
    start, nxt, mdtype, _ = elements[k]
    _, nbytes, ds, _ = reader.read_tag(buf, start)
    if mdtype == miCOMPRESSED:
        data = zlib.decompress(bytes(buf[ds:ds + nbytes]))
        _, nb2, ds2, _ = reader.read_tag(data, 0)
        head, old = _parse_struct(data, ds2, nb2, reader, var_name)
    else:
        head, old = _parse_struct(buf, ds, nbytes, reader, var_name)
    new_fields, replaced, added = [], [], []
    for f, raw in old:
        if f in fields:
            new_fields.append((f, _encode_field(f, fields[f])))
            replaced.append(f)
        else:
            new_fields.append((f, raw))
    for f, value in fields.items():
        if f not in dict(old):
            if not _valid_varname(f):
                raise MatFileError(f"{f!r} cannot be a field of {var_name!r}: a MATLAB field "
                                   f"name starts with a letter and has at most 63 letters, "
                                   f"digits and underscores")
            new_fields.append((f, _encode_field(f, value)))
            added.append(f)
    element = _struct_element(head, new_fields)
    if mdtype == miCOMPRESSED:
        z = zlib.compress(element, 6)
        element = _struct.pack("<II", miCOMPRESSED, len(z)) + z
    delta = len(element) - (nxt - start)
    subsys = reader.subsys_offset()
    if subsys > start:
        subsys += delta
    out = _header(buf, subsys, header_text) + bytes(buf[128:start]) + element + bytes(buf[nxt:])
    dst = os.path.realpath(os.fspath(dst_path))
    d = os.path.dirname(dst)
    if os.path.exists(dst):
        mode = os.stat(dst).st_mode & 0o7777
    elif os.path.exists(os.fspath(src_path)):
        mode = os.stat(os.fspath(src_path)).st_mode & 0o7777
    else:                                                 # pragma: no cover
        mode = 0o644
    fd, tmp = tempfile.mkstemp(prefix=".mrpy_", suffix=".mat", dir=d)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(out)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, mode)
        if verify:
            _verify(src_path, tmp, var_name, fields)
        os.replace(tmp, dst)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return {"replaced": replaced, "added": added, "compressed": mdtype == miCOMPRESSED}


def _count_opaque(v) -> int:
    """How many placeholders ``v`` holds."""
    import numpy as np

    from .matfile import MatStruct, MatStructArray
    if isinstance(v, MatOpaque):
        return 1
    if isinstance(v, (MatStruct, dict)):
        return sum(_count_opaque(x) for x in v.values())
    if isinstance(v, MatStructArray):
        return sum(_count_opaque(e) for e in v)
    if isinstance(v, (list, tuple)):
        return sum(_count_opaque(x) for x in v)
    if isinstance(v, np.ndarray) and v.dtype == object:
        return sum(_count_opaque(x) for x in v.ravel())
    return 0


def _verify(src_path, new_path, var_name, fields):
    """The file written reads back as meant: the new fields equal ``fields``, the rest the
    source's -- and it holds as many placeholders (function handles ...) as the source less
    those of the replaced fields (mat_diff alone takes a placeholder for the ``[]`` the writer
    would make of it, so this count is what shows that they were kept)."""
    before, info_b = loadmat(src_path, return_info=True)
    after, info_a = loadmat(new_path, return_info=True)
    if list(before) != list(after):
        raise MatFileError(f"the rewritten file has the variables {list(after)}, not "
                           f"{list(before)}")
    for name, value in before.items():
        if name != var_name:
            diff = mat_diff(value, after[name], name)
            if diff:
                raise MatFileError(f"the rewritten file changed {diff[0]}")
    s_old, s_new = before[var_name], after[var_name]
    for f in s_old.keys():
        want = fields[f] if f in fields else s_old[f]
        diff = mat_diff(want, s_new.get(f), f"{var_name}.{f}")
        if diff:
            raise MatFileError(f"the rewritten file differs from what was meant: {diff[0]}")
    for f in fields:
        if f not in s_new:
            raise MatFileError(f"the rewritten file lacks {var_name}.{f}")
        diff = mat_diff(fields[f], s_new[f], f"{var_name}.{f}")
        if diff:
            raise MatFileError(f"the rewritten file differs from what was meant: {diff[0]}")
    gone = sum(_count_opaque(s_old[f]) for f in fields if f in s_old)
    if info_a["n_opaque"] != info_b["n_opaque"] - gone:
        raise MatFileError(f"the rewritten file holds {info_a['n_opaque']} function handles or "
                           f"objects, not {info_b['n_opaque'] - gone}")


# ==============================================================================================
# deleting elements of a struct array held in a field, byte for byte
# ==============================================================================================
_CHUNK = 1 << 24


class _Mapped:
    """A MAT file's bytes for reading: a read-only memory map (the whole file read where a map
    cannot be made). ``buf`` supports slicing, ``struct.unpack_from`` and ``numpy.frombuffer``,
    as io/matfile.py's reader needs."""

    def __init__(self, path):
        import mmap
        self.path = os.fspath(path)
        self._f = open(self.path, "rb")
        self._mm = None
        try:
            try:
                self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
                self.buf = self._mm
            except (OSError, ValueError):                  # (an empty file; no mmap there)
                self.buf = self._f.read()
        except BaseException:
            self._f.close()
            raise

    def close(self):
        self.buf = None
        if self._mm is not None:
            try:
                self._mm.close()
            except BufferError:            # (a view of it still alive: unmapped when collected)
                pass
            self._mm = None
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _mat_endian(buf) -> str:
    """io/matfile.py _read_header's checks on a file's bytes: '<' or '>', else MatFileError."""
    if len(buf) < 128:
        raise MatFileError("file too short to be a MAT file")
    text = bytes(buf[:116]).decode("latin-1", errors="replace")
    if text.startswith("MATLAB 7.3 MAT-file"):
        raise MatFileError("it is a MAT v7.3 (HDF5) file, which mrPyTools cannot read or write")
    ind = bytes(buf[126:128])
    if ind == b"IM":
        return "<"
    if ind == b"MI":
        return ">"
    raise MatFileError("not a MAT v5 file (no endian indicator); MAT v4 is not supported")


def struct_array_layout(data, start: int, nbytes: int, reader: _Reader, what: str) -> dict:
    """Where the parts of a struct's miMATRIX body -- a 1x1 struct or a struct array of any
    size -- that starts at ``start`` in ``data`` are, as offsets (nothing copied or decoded):
    ``dims``; ``flags``, ``dims_at``, ``name``, ``names``: the (start, end) of the array-flags,
    dimensions, array-name and field-name-length-and-names sub-elements; ``fieldnames``;
    ``elements``: for each element, in MATLAB's column-major order, the (start, end) of each
    field's raw element; ``end``: where the last one ends. An object (mxOBJECT), another class
    or a body that runs past its end raises MatFileError."""
    if nbytes < 16:
        raise MatFileError(f"{what} is not a struct (an empty element)")
    end = start + nbytes
    flags, p_dims = reader.read_numeric(data, start)
    mxc = int(flags[0]) & 0xFF if len(flags) else -1
    del flags
    if mxc != mxSTRUCT:
        raise MatFileError(f"{what} is not a struct (MATLAB class {mxc})")
    dims_a, p_name = reader.read_numeric(data, p_dims)
    dims = tuple(int(d) for d in dims_a)
    del dims_a
    _, _, p_names = reader.read_raw(data, p_name)
    fl, p = reader.read_numeric(data, p_names)
    flen = int(fl[0]) if len(fl) else 0
    del fl
    _, names_b, p_first = reader.read_raw(data, p)
    nf = len(names_b) // flen if flen else 0
    names = [names_b[i * flen:(i + 1) * flen].split(b"\x00")[0].decode("latin-1")
             for i in range(nf)]
    if p_first > end:
        raise MatFileError(f"{what}: its field names run past the element's end")
    n = 1
    for d in dims:
        n *= d
    elements, p = [], p_first
    for _ in range(n):
        spans = []
        for f in names:
            if p + 8 > end:
                raise MatFileError(f"{what}: its fields run past the element's end")
            mdtype, _nb, _eds, nxt = reader.read_tag(data, p)
            if mdtype != miMATRIX:
                raise MatFileError(f"field {f!r} of {what} is not a matrix element")
            if nxt > end:
                raise MatFileError(f"{what}: its fields run past the element's end")
            spans.append((p, nxt))
            p = nxt
        elements.append(spans)
    return {"dims": dims, "flags": (start, p_dims), "dims_at": (p_dims, p_name),
            "name": (p_name, p_names), "names": (p_names, p_first), "fieldnames": names,
            "elements": elements, "end": p}


def _variable(buf, reader: _Reader, var_name: str, path):
    """``(elements, target, data, body_start, body_nbytes)``: the file's top-level elements,
    the last one named ``var_name`` (start, next, mdtype) -- MATLAB's load keeps the last of
    two -- and where its miMATRIX body is: in ``buf``, or in ``data``, its decompressed bytes."""
    elements = top_level_elements(buf, reader)
    hits = [el for el in elements if el[3] == var_name]
    if not hits:
        raise MatFileError(f"no variable {var_name!r} in {path}")
    start, nxt, mdtype, _ = hits[-1]
    _, nbytes, ds, _ = reader.read_tag(buf, start)
    if mdtype == miCOMPRESSED:
        data = zlib.decompress(bytes(buf[ds:ds + nbytes]))
        m2, nb2, ds2, _ = reader.read_tag(data, 0)
        if m2 != miMATRIX:
            raise MatFileError("compressed element does not contain a matrix")
        return elements, (start, nxt, mdtype), data, ds2, nb2
    return elements, (start, nxt, mdtype), buf, ds, nbytes


def _field_layout(data, ds, nb, reader, var_name, field):
    """``(outer, k, inner)``: the 1x1 struct ``var_name``'s layout, the index of ``field`` among
    its fields and the field's own (struct array) layout."""
    outer = struct_array_layout(data, ds, nb, reader, f"variable {var_name!r}")
    if outer["dims"] != (1, 1):
        raise MatFileError(f"variable {var_name!r} is a {outer['dims']} struct array, not a 1x1 "
                           "struct")
    if field not in outer["fieldnames"]:
        raise MatFileError(f"variable {var_name!r} has no field {field!r}")
    k = outer["fieldnames"].index(field)
    fs, _ = outer["elements"][0][k]
    _, fnb, fds, _ = reader.read_tag(data, fs)
    inner = struct_array_layout(data, fds, fnb, reader, f"{var_name}.{field}")
    return outer, k, inner


def read_struct_field(path, var_name: str, field: str):
    """``var_name.field`` of the MAT file ``path`` (``var_name`` a 1x1 struct), decoded alone by
    io/matfile.py's reader -- the rest of the file is neither held in memory nor decoded (the
    file is memory-mapped). Raises KeyError when the struct has no such field, MatFileError for
    a file or variable this cannot read."""
    with _Mapped(path) as m:
        e = _mat_endian(m.buf)
        reader = _Reader(m.buf, e)
        _els, _t, data, ds, nb = _variable(m.buf, reader, var_name, path)
        outer = struct_array_layout(data, ds, nb, reader, f"variable {var_name!r}")
        if outer["dims"] != (1, 1):
            raise MatFileError(f"variable {var_name!r} is a {outer['dims']} struct array, not "
                               "a 1x1 struct")
        if field not in outer["fieldnames"]:
            raise KeyError(field)
        fs, _ = outer["elements"][0][outer["fieldnames"].index(field)]
        _, fnb, fds, _ = reader.read_tag(data, fs)
        value = _Reader(data, e).read_matrix(data, fds, fnb)[1]
        del data, reader
        return value


def struct_array_deletion_problem(path, var_name: str, field: str):
    """Why :func:`remove_struct_array_elements` cannot delete elements of ``var_name.field`` in
    the MAT file ``path`` -- or None: it must be a little-endian MAT v5 file (not v7.3), whose
    ``var_name`` is a 1x1 struct with a struct-array field ``field``; the file must be writable
    (MATLAB's save fails on a read-only file, where the rename used here would replace it) and
    its folder too (the temporary file). Reads only the file's structure."""
    path = os.fspath(path)
    try:
        with _Mapped(path) as m:
            e = _mat_endian(m.buf)
            if e != "<":
                return "it is a big-endian MAT file"
            reader = _Reader(m.buf, e)
            _els, _t, data, ds, nb = _variable(m.buf, reader, var_name, path)
            _field_layout(data, ds, nb, reader, var_name, field)
            del data, reader
    except (OSError, MatFileError, ValueError, IndexError, zlib.error, _struct.error) as exc:
        return str(exc)
    real = os.path.realpath(path)
    if not os.access(real, os.W_OK):
        return f"{path} is not writable"
    if not os.access(os.path.dirname(real) or os.curdir, os.W_OK):
        return f"the folder of {path} is not writable"
    return None


def _dims_after_deletion(dims, n_left) -> tuple:
    """MATLAB's shape after ``x(idx) = []`` took elements out: a column vector stays a column
    (n x 1); anything else -- a row, a 1x1, a matrix or an N-D array, indexed linearly --
    becomes a row (1 x n)."""
    if len(dims) == 2 and dims[1] == 1 and dims[0] != 1:
        return (int(n_left), 1)
    return (1, int(n_left))


def _merged(pieces) -> list:
    """Adjacent byte ranges of the same buffer joined into one (``(buf, start, end)`` pieces;
    ``bytes`` pieces stay as they are)."""
    out = []
    for p in pieces:
        if isinstance(p, tuple) and out and isinstance(out[-1], tuple) and \
                out[-1][0] is p[0] and out[-1][2] == p[1]:
            out[-1] = (p[0], out[-1][1], p[2])
        elif not isinstance(p, tuple) or p[2] > p[1]:
            out.append(p)
    return out


def _pieces_len(pieces) -> int:
    return sum((p[2] - p[1]) if isinstance(p, tuple) else len(p) for p in pieces)


def _joined(pieces) -> bytes:
    return b"".join(bytes(p[0][p[1]:p[2]]) if isinstance(p, tuple) else p for p in pieces)


def _write_pieces(fh, pieces):
    for p in pieces:
        if isinstance(p, tuple):
            src, s, e = p
            while s < e:
                n = min(_CHUNK, e - s)
                fh.write(src[s:s + n])
                s += n
        else:
            fh.write(p)


def _same_bytes(a, a0, a1, b, b0, b1) -> bool:
    """``a[a0:a1] == b[b0:b1]``, compared a chunk at a time."""
    if a1 - a0 != b1 - b0:
        return False
    while a0 < a1:
        n = min(_CHUNK, a1 - a0)
        if a[a0:a0 + n] != b[b0:b0 + n]:
            return False
        a0 += n
        b0 += n
    return True


def remove_struct_array_elements(src_path, dst_path, var_name: str, field: str, remove, *,
                                 header_text: str | None = None, verify: bool = True) -> dict:
    """Write ``dst_path``: the MAT file ``src_path`` with the elements ``remove`` (0-based linear
    indices) of the struct array ``var_name.field`` taken out -- MATLAB's ``var.field(idx) =
    []`` -- and every other byte of the file kept.

    ``var_name`` must be a 1x1 struct variable and ``field`` one of its fields holding a struct
    array (of any shape). Nothing is decoded or re-encoded: the elements left are copied byte for
    byte -- values io/matfile.py cannot write (graphics handles and other MCOS objects, function
    handles, sparse arrays) keep their bytes, and the subsystem data the MCOS objects refer to by
    number is kept as it is (the objects of the elements taken out stay in it, unreferenced, as
    in a file MATLAB loads one variable of) --; the array's dimensions become MATLAB's after the
    deletion (a column stays a column, anything else becomes a row: 1 x n, 1 x 0 when nothing is
    left); the struct's other fields, the other variables and the subsystem data keep their bytes
    (the header gets a new text and the subsystem's new offset). The variable stays compressed if
    it was (rebuilt in memory then), plain otherwise (read through a memory map and written piece
    by piece).

    The file is written to a temporary file beside ``dst_path``, checked (``verify``: read back,
    every other variable, the subsystem data, every other field and each element left must be
    byte-identical to the source's, the dimensions as meant, and the field decoded by
    io/matfile.py must equal the source's elements left, with as many placeholders as they hold)
    and only then renamed onto ``dst_path`` (which may be ``src_path``). An index out of range, a
    big-endian or v7.3 file, a variable that is not a 1x1 struct or a field that is not a struct
    array raise MatFileError before anything is written; with no index nothing is written.
    Returns ``{'kept': [0-based indices left], 'shape': (rows, cols), 'compressed': bool,
    'written': bool}``. Inside the folder of a session open read-only nothing is written
    (io/writeguard.py)."""
    check_write(dst_path)
    src_path = os.fspath(src_path)
    dst = os.path.realpath(os.fspath(dst_path))
    tmp = None
    with _Mapped(src_path) as m:
        buf = m.buf
        e = _mat_endian(buf)
        if e != "<":
            raise MatFileError("a big-endian MAT file cannot be edited in place")
        reader = _Reader(buf, e)
        elements, target, data, ds, nb = _variable(buf, reader, var_name, src_path)
        start, nxt, mdtype = target
        outer, k, inner = _field_layout(data, ds, nb, reader, var_name, field)
        n = len(inner["elements"])
        drop = set()
        for i in remove:
            i = int(i)
            if not 0 <= i < n:
                raise MatFileError(f"element {i + 1} of {var_name}.{field} does not exist (it has "
                                   f"{n}): MATLAB's 'Matrix index is out of range for deletion'")
            drop.add(i)
        kept = [i for i in range(n) if i not in drop]
        compressed = mdtype == miCOMPRESSED
        if not drop:
            return {"kept": kept, "shape": inner["dims"], "compressed": compressed,
                    "written": False}
        dims = _dims_after_deletion(inner["dims"], len(kept))
        # the field: its flags, the new dimensions, its name and field names as they were, then
        # the elements left
        field_pieces = [(data, *inner["flags"]), _Writer.elem(miINT32, _struct.pack("<ii", *dims)),
                        (data, *inner["name"]), (data, *inner["names"])]
        for i in kept:
            spans = inner["elements"][i]
            if spans:
                field_pieces.append((data, spans[0][0], spans[-1][1]))
        field_pieces = _merged(field_pieces)
        field_element = [_struct.pack("<II", miMATRIX, _pieces_len(field_pieces))] + field_pieces
        # the struct: its flags, dimensions, name and field names as they were, its fields
        pieces = [(data, outer["flags"][0], outer["names"][1])]
        for j, (s, e2) in enumerate(outer["elements"][0]):
            pieces.extend(field_element if j == k else [(data, s, e2)])
        pieces = _merged(pieces)
        body_len = _pieces_len(pieces)
        if body_len > 0xFFFFFFFF - 8:
            raise MatFileError(f"variable {var_name!r} would exceed 4 GB")
        element = [_struct.pack("<II", miMATRIX, body_len)] + pieces
        if compressed:
            z = zlib.compress(_joined(element), 6)
            element = [_struct.pack("<II", miCOMPRESSED, len(z)), z]
        delta = _pieces_len(element) - (nxt - start)
        subsys = reader.subsys_offset()
        if subsys > start:
            subsys += delta
        out = [_header(bytes(buf[:128]), subsys, header_text), (buf, 128, start)] + element + \
            [(buf, nxt, len(buf))]
        d = os.path.dirname(dst)
        if os.path.exists(dst):
            mode = os.stat(dst).st_mode & 0o7777
        else:
            mode = os.stat(src_path).st_mode & 0o7777
        fd, tmp = tempfile.mkstemp(prefix=".mrpy_", suffix=".mat", dir=d)
        try:
            with os.fdopen(fd, "wb") as fh:
                _write_pieces(fh, out)
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp, mode)
            if verify:
                _verify_deletion(buf, data, elements, target, outer, k, inner, kept, dims, tmp,
                                 var_name, field)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        finally:
            del out, pieces, element, field_pieces, data, reader, buf
    try:
        os.replace(tmp, dst)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return {"kept": kept, "shape": dims, "compressed": compressed, "written": True}


def _verify_deletion(src_buf, data, src_elements, target, outer, k, inner, kept, dims, new_path,
                     var_name, field):
    """The file written at ``new_path`` reads back as meant (see remove_struct_array_elements);
    raises MatFileError otherwise."""
    from .matfile import MatStructArray, as_list
    what = f"{var_name}.{field}"
    with _Mapped(new_path) as m2:
        nbuf = m2.buf
        e = _mat_endian(nbuf)
        r2 = _Reader(nbuf, e)
        new_elements = top_level_elements(nbuf, r2)
        if [(el[2], el[3]) for el in new_elements] != [(el[2], el[3]) for el in src_elements]:
            raise MatFileError("the rewritten file's variables are not the source's (or its "
                               "subsystem data is not where its header says)")
        ti = [i for i, el in enumerate(src_elements) if tuple(el[:3]) == tuple(target)][-1]
        for i, (a, b) in enumerate(zip(src_elements, new_elements)):
            if i != ti and not _same_bytes(src_buf, a[0], a[1], nbuf, b[0], b[1]):
                raise MatFileError(f"the rewritten file changed {a[3] or 'the subsystem data'}")
        ns, _nn, nm, _ = new_elements[ti]
        _, nnb, nds, _ = r2.read_tag(nbuf, ns)
        if nm == miCOMPRESSED:
            ndata = zlib.decompress(bytes(nbuf[nds:nds + nnb]))
            _, nnb, nds, _ = r2.read_tag(ndata, 0)
        else:
            ndata = nbuf
        nouter, nk, ninner = _field_layout(ndata, nds, nnb, r2, var_name, field)
        if nouter["fieldnames"] != outer["fieldnames"] or nk != k or not _same_bytes(
                data, outer["flags"][0], outer["names"][1], ndata, nouter["flags"][0],
                nouter["names"][1]):
            raise MatFileError(f"the rewritten file changed the struct {var_name!r} itself")
        for j, ((s, e1), (s2, e2)) in enumerate(zip(outer["elements"][0],
                                                    nouter["elements"][0])):
            if j != k and not _same_bytes(data, s, e1, ndata, s2, e2):
                raise MatFileError(f"the rewritten file changed {var_name}.{outer['fieldnames'][j]}")
        if ninner["dims"] != tuple(dims) or ninner["fieldnames"] != inner["fieldnames"] or \
                len(ninner["elements"]) != len(kept):
            raise MatFileError(f"the rewritten {what} is {ninner['dims']}, not {tuple(dims)}")
        for part in ("flags", "name", "names"):
            if not _same_bytes(data, *inner[part], ndata, *ninner[part]):
                raise MatFileError(f"the rewritten file changed {what}'s {part}")
        for j, i in enumerate(kept):
            a, b = inner["elements"][i], ninner["elements"][j]
            if a and not _same_bytes(data, a[0][0], a[-1][1], ndata, b[0][0], b[-1][1]):
                raise MatFileError(f"the rewritten file changed element {i + 1} of {what}")
        # decoded: the field reads back as the source's elements left
        fs, _ = outer["elements"][0][k]
        _, fnb, fds, _ = _Reader(data, e).read_tag(data, fs)
        old = _Reader(data, e).read_matrix(data, fds, fnb)[1]
        fs2, _ = nouter["elements"][0][k]
        _, fnb2, fds2, _ = r2.read_tag(ndata, fs2)
        rd = _Reader(ndata, e)
        new = rd.read_matrix(ndata, fds2, fnb2)[1]
        olds = as_list(old)
        want_elems = [olds[i] for i in kept]
        want = MatStructArray(want_elems, list(inner["fieldnames"]), dims)
        diff = mat_diff(want, new, what)
        if diff:
            raise MatFileError(f"the rewritten file differs from what was meant: {diff[0]}")
        n_want = sum(_count_opaque(x) for x in want_elems)
        if rd.n_opaque != n_want:
            raise MatFileError(f"the rewritten {what} holds {rd.n_opaque} graphics handles, "
                               f"objects or function handles, not {n_want}")
        del ndata, r2, nbuf, rd
