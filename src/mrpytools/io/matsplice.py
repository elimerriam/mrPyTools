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

__all__ = ["replace_struct_fields", "top_level_elements"]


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
    Returns ``{'replaced': [...], 'added': [...], 'compressed': bool}``."""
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
