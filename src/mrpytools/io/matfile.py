"""MATLAB-faithful reading and writing of MAT v5 files (the format mrTools uses).

Why not scipy.io? Two problems matter for round-tripping mrTools files:

* ``loadmat(mat_dtype=False)`` returns the *storage* type: MATLAB writes integer-valued doubles
  as uint8/uint16 on disk, so ``nFrames`` comes back as uint8 and would be written back as uint8.
* ``loadmat(mat_dtype=True)`` fixes that but silently discards imaginary parts (scipy 1.15).

This module parses the format itself and returns values in a lossless Python representation:

=============================  ==========================================================
MATLAB                         Python
=============================  ==========================================================
0x0 double ``[]``              ``None``
1x1 double / logical           ``float`` / ``bool`` (``complex`` for complex double)
1x1 of another class           numpy scalar of that dtype (``np.float32(1)``, ``np.int32``)
other numeric/logical arrays   ``np.ndarray`` with the MATLAB shape (always >= 2-D)
1xN or 0x0 char                ``str``
other char arrays              ``np.ndarray`` of dtype ``'<U1'`` with the MATLAB shape
cell array                     ``np.ndarray`` of dtype ``object`` with the MATLAB shape
1x1 struct                     :class:`MatStruct`
other struct arrays            :class:`MatStructArray` (keeps shape and field names, even 0x0)
old-style object               :class:`MatStruct`; class name via :func:`mat_classname`
graphics handles / opaque /    :class:`MatOpaque` placeholder; written back as ``[]``
function handles / sparse
=============================  ==========================================================

The writer accepts the same representation (plus ``int`` -> double, ``dict`` -> struct,
``list``/``tuple`` -> 1xN cell, 1-D arrays -> row vectors).

MATLAB index order is kept: arrays are read in Fortran order with MATLAB's dimensions, so
``value[i-1, j-1]`` is MATLAB's ``value(i, j)``.
"""

from __future__ import annotations

import io
import os
import struct as _struct
import tempfile
import time
import warnings
import zlib
from collections.abc import Iterable

import numpy as np

from .writeguard import check_write

__all__ = [
    "MatStruct",
    "MatStructArray",
    "MatOpaque",
    "MatFileError",
    "loadmat",
    "savemat",
    "whosmat",
    "is_empty",
    "as_list",
    "matequal",
    "mat_diff",
    "mat_classname",
]


class MatFileError(Exception):
    """Raised for files that cannot be read/written by this module."""


# ----------------------------------------------------------------------------------------------
# data types (MAT-file format spec, "MATLAB Level 5 MAT-file format")
# ----------------------------------------------------------------------------------------------
miINT8, miUINT8, miINT16, miUINT16, miINT32, miUINT32 = 1, 2, 3, 4, 5, 6
miSINGLE, miDOUBLE, miINT64, miUINT64 = 7, 9, 12, 13
miMATRIX, miCOMPRESSED, miUTF8, miUTF16, miUTF32 = 14, 15, 16, 17, 18

_MI_DTYPE = {
    miINT8: "i1", miUINT8: "u1", miINT16: "i2", miUINT16: "u2", miINT32: "i4", miUINT32: "u4",
    miSINGLE: "f4", miDOUBLE: "f8", miINT64: "i8", miUINT64: "u8",
}

mxCELL, mxSTRUCT, mxOBJECT, mxCHAR, mxSPARSE = 1, 2, 3, 4, 5
mxDOUBLE, mxSINGLE, mxINT8, mxUINT8, mxINT16, mxUINT16 = 6, 7, 8, 9, 10, 11
mxINT32, mxUINT32, mxINT64, mxUINT64, mxFUNCTION, mxOPAQUE = 12, 13, 14, 15, 16, 17

_MX_DTYPE = {
    mxDOUBLE: np.float64, mxSINGLE: np.float32, mxINT8: np.int8, mxUINT8: np.uint8,
    mxINT16: np.int16, mxUINT16: np.uint16, mxINT32: np.int32, mxUINT32: np.uint32,
    mxINT64: np.int64, mxUINT64: np.uint64,
}
# numpy dtype -> (mx class, mi type) for writing
_NP_TO_MX = {
    np.dtype(np.float64): (mxDOUBLE, miDOUBLE), np.dtype(np.float32): (mxSINGLE, miSINGLE),
    np.dtype(np.int8): (mxINT8, miINT8), np.dtype(np.uint8): (mxUINT8, miUINT8),
    np.dtype(np.int16): (mxINT16, miINT16), np.dtype(np.uint16): (mxUINT16, miUINT16),
    np.dtype(np.int32): (mxINT32, miINT32), np.dtype(np.uint32): (mxUINT32, miUINT32),
    np.dtype(np.int64): (mxINT64, miINT64), np.dtype(np.uint64): (mxUINT64, miUINT64),
}
_MX_NAME = {
    mxCELL: "cell", mxSTRUCT: "struct", mxOBJECT: "object", mxCHAR: "char", mxSPARSE: "sparse",
    mxFUNCTION: "function_handle", mxOPAQUE: "opaque",
}

_FLAG_COMPLEX, _FLAG_GLOBAL, _FLAG_LOGICAL = 0x0800, 0x0400, 0x0200


# ----------------------------------------------------------------------------------------------
# container types
# ----------------------------------------------------------------------------------------------
class MatStruct:
    """A 1x1 MATLAB struct: ordered fields with attribute and item access.

    MATLAB treats a scalar struct as a 1x1 struct array, so ``s[0]`` is ``s`` itself,
    ``len(s) == 1`` and iterating yields ``s`` once. Use :meth:`keys`/:meth:`items` for
    fields.
    """

    __slots__ = ("_fields", "_classname")

    def __init__(self, fields=None, _classname: str | None = None, **kwargs):
        object.__setattr__(self, "_fields", {})
        object.__setattr__(self, "_classname", _classname)
        if fields:
            for k, v in dict(fields).items():
                self._fields[k] = v
        for k, v in kwargs.items():
            self._fields[k] = v

    # field access ------------------------------------------------------------------------
    def __getattr__(self, name):
        try:
            return object.__getattribute__(self, "_fields")[name]
        except KeyError:
            raise AttributeError(f"MatStruct has no field '{name}'") from None

    def __setattr__(self, name, value):
        if name in ("_fields", "_classname"):
            object.__setattr__(self, name, value)
        else:
            self._fields[name] = value

    def __delattr__(self, name):
        try:
            del self._fields[name]
        except KeyError:
            raise AttributeError(name) from None

    def __getitem__(self, key):
        if isinstance(key, str):
            return self._fields[key]
        if key in (0, -1):
            return self
        raise IndexError("index out of range for a 1x1 struct")

    def __setitem__(self, key, value):
        if not isinstance(key, str):
            raise TypeError("MatStruct item assignment needs a field name")
        self._fields[key] = value

    def __contains__(self, name):
        return name in self._fields

    def __len__(self):
        return 1

    def __iter__(self):
        yield self

    @property
    def shape(self):
        return (1, 1)

    @property
    def size(self):
        return 1

    def keys(self):
        return self._fields.keys()

    def values(self):
        return self._fields.values()

    def items(self):
        return self._fields.items()

    @property
    def fieldnames(self) -> list[str]:
        return list(self._fields)

    def get(self, name, default=None):
        return self._fields.get(name, default)

    def isfield(self, name) -> bool:
        return name in self._fields

    def rmfield(self, name):
        self._fields.pop(name, None)

    def setdefault(self, name, default):
        return self._fields.setdefault(name, default)

    def orderfields(self):
        """Sort fields alphabetically in place (MATLAB ``orderfields``; ASCII order)."""
        object.__setattr__(self, "_fields", {k: self._fields[k] for k in sorted(self._fields)})
        return self

    def copy(self, deep: bool = True) -> "MatStruct":
        if not deep:
            return MatStruct(dict(self._fields), _classname=self._classname)
        return MatStruct({k: _deepcopy(v) for k, v in self._fields.items()}, _classname=self._classname)

    def __repr__(self):
        inner = ", ".join(f"{k}={_short_repr(v)}" for k, v in self._fields.items())
        cn = f"<{self._classname}> " if self._classname else ""
        return f"MatStruct({cn}{inner})"

    def __dir__(self):
        return list(super().__dir__()) + list(self._fields)

    # pickling support (``__slots__`` + ``__getattr__``)
    def __getstate__(self):
        return (self._fields, self._classname)

    def __setstate__(self, state):
        object.__setattr__(self, "_fields", state[0])
        object.__setattr__(self, "_classname", state[1])


class MatStructArray:
    """A MATLAB struct array of any shape other than 1x1 (including 0x0 with field names).

    Elements are :class:`MatStruct` objects sharing the same field names. Integer indexing
    is MATLAB linear indexing (column-major), 0-based. ``len`` is the number of elements.
    """

    __slots__ = ("_elems", "_fieldnames", "_classname")

    def __init__(self, elements=None, fieldnames=None, shape=None, classname=None):
        elems = list(elements) if elements is not None else []
        if fieldnames is None:
            fieldnames = []
            for e in elems:
                for k in e.keys():
                    if k not in fieldnames:
                        fieldnames.append(k)
        self._fieldnames = list(fieldnames)
        if shape is None:
            shape = (1, len(elems)) if elems else (0, 0)
        shape = tuple(int(s) for s in shape)
        if len(shape) == 1:  # MATLAB has no 1-D arrays
            shape = (1, shape[0])
        if int(np.prod(shape)) != len(elems):
            raise ValueError(f"shape {shape} does not match {len(elems)} elements")
        arr = np.empty(len(elems), dtype=object)
        for i, e in enumerate(elems):
            arr[i] = e
        self._elems = arr.reshape(shape, order="F") if len(shape) else arr
        self._classname = classname
        self._sync_fields()

    # internal ------------------------------------------------------------------------------
    def _sync_fields(self):
        for e in self._flat():
            for k in e.keys():
                if k not in self._fieldnames:
                    self._fieldnames.append(k)
        for e in self._flat():
            for k in self._fieldnames:
                if k not in e:
                    e[k] = None

    def _flat(self):
        return list(self._elems.ravel(order="F"))

    # API ----------------------------------------------------------------------------------
    @property
    def shape(self):
        return self._elems.shape

    @property
    def size(self):
        return int(self._elems.size)

    @property
    def fieldnames(self) -> list[str]:
        return list(self._fieldnames)

    def keys(self):
        return list(self._fieldnames)

    def __len__(self):
        return self.size

    def __iter__(self):
        return iter(self._flat())

    def __getitem__(self, idx):
        if isinstance(idx, str):  # MATLAB's [s.field] style access -> list
            return [e[idx] for e in self._flat()]
        if isinstance(idx, (int, np.integer)):
            flat = self._flat()
            return flat[idx]
        raise TypeError("MatStructArray supports integer (linear) indexing or field names")

    def __setitem__(self, idx, value):
        if not isinstance(value, MatStruct):
            raise TypeError("elements must be MatStruct")
        flat = self._flat()
        flat[idx] = value
        arr = np.empty(len(flat), dtype=object)
        for i, e in enumerate(flat):
            arr[i] = e
        self._elems = arr.reshape(self.shape, order="F")
        self._sync_fields()

    def append(self, value: MatStruct):
        """Append an element (array becomes/stays a row vector 1xN)."""
        if not isinstance(value, MatStruct):
            raise TypeError("elements must be MatStruct")
        if self.size and self.shape[0] != 1 and len(self.shape) == 2 and self.shape[1] != 1:
            raise ValueError("append only supported for vectors")
        flat = self._flat() + [value]
        column = len(self.shape) == 2 and self.shape[1] == 1 and self.shape[0] > 1
        arr = np.empty(len(flat), dtype=object)
        for i, e in enumerate(flat):
            arr[i] = e
        self._elems = arr.reshape((len(flat), 1) if column else (1, len(flat)))
        self._sync_fields()

    def remove(self, idx: int):
        """Delete element ``idx`` (0-based) of a vector struct array."""
        flat = self._flat()
        del flat[idx]
        column = len(self.shape) == 2 and self.shape[1] == 1 and self.shape[0] > 1
        arr = np.empty(len(flat), dtype=object)
        for i, e in enumerate(flat):
            arr[i] = e
        if not flat:
            self._elems = arr.reshape((0, 0)) if self.shape == (0, 0) else arr.reshape((1, 0))
        else:
            self._elems = arr.reshape((len(flat), 1) if column else (1, len(flat)))

    def add_field(self, name, default=None):
        if name not in self._fieldnames:
            self._fieldnames.append(name)
        for e in self._flat():
            if name not in e:
                e[name] = _deepcopy(default)

    def orderfields(self):
        self._fieldnames.sort()
        for e in self._flat():
            e.orderfields()
        return self

    def copy(self, deep: bool = True) -> "MatStructArray":
        elems = [e.copy(deep) for e in self._flat()]
        return MatStructArray(elems, self._fieldnames, self.shape, self._classname)

    def __repr__(self):
        return f"MatStructArray(shape={self.shape}, fields={self._fieldnames})"


class MatOpaque:
    """Placeholder for values this module cannot represent (graphics handles, MCOS objects,
    function handles, sparse matrices). Written back as ``[]``."""

    __slots__ = ("mxclass", "classname", "info")

    def __init__(self, mxclass: str, classname: str = "", info=None):
        self.mxclass = mxclass
        self.classname = classname
        self.info = info

    def __repr__(self):
        cn = f" {self.classname}" if self.classname else ""
        return f"MatOpaque({self.mxclass}{cn})"


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def _short_repr(v):
    if isinstance(v, np.ndarray):
        return f"<{v.dtype} {'x'.join(map(str, v.shape))}>"
    if isinstance(v, (MatStruct, MatStructArray)):
        return f"<struct {'x'.join(map(str, v.shape))}>"
    r = repr(v)
    return r if len(r) < 40 else r[:37] + "..."


def _deepcopy(v):
    if isinstance(v, (MatStruct, MatStructArray)):
        return v.copy(True)
    if isinstance(v, np.ndarray):
        if v.dtype == object:
            out = np.empty(v.shape, dtype=object)
            for idx in np.ndindex(v.shape):
                out[idx] = _deepcopy(v[idx])
            return out
        return v.copy()
    return v


def is_empty(v) -> bool:
    """MATLAB ``isempty``."""
    if v is None:
        return True
    if isinstance(v, str):
        return len(v) == 0
    if isinstance(v, (MatStruct,)):
        return False
    if isinstance(v, MatStructArray):
        return v.size == 0
    if isinstance(v, np.ndarray):
        return v.size == 0
    if isinstance(v, (list, tuple)):
        return len(v) == 0
    return False


def as_list(v) -> list:
    """Elements of a struct array / cell array / scalar as a Python list.

    ``None``/empty -> ``[]``; :class:`MatStruct` -> ``[s]``; struct array -> its elements in
    linear order; cell (object ndarray) -> elements in linear (column-major) order.
    """
    if v is None:
        return []
    if isinstance(v, MatStruct):
        return [v]
    if isinstance(v, MatStructArray):
        return list(v)
    if isinstance(v, np.ndarray):
        return list(v.ravel(order="F"))
    if isinstance(v, (list, tuple)):
        return list(v)
    if isinstance(v, str) and v == "":
        return []
    return [v]


# ----------------------------------------------------------------------------------------------
# reader
# ----------------------------------------------------------------------------------------------
class _Reader:
    def __init__(self, buf: bytes, endian: str):
        self.buf = buf
        self.e = endian  # '<' or '>'
        self.u32 = _struct.Struct(endian + "I")
        self.n_opaque = 0

    # elements --------------------------------------------------------------------------------
    def read_tag(self, buf, pos):
        word = self.u32.unpack_from(buf, pos)[0]
        if word >> 16:  # small data element: type in low 2 bytes, size in high 2 bytes
            mdtype = word & 0xFFFF
            nbytes = word >> 16
            return mdtype, nbytes, pos + 4, pos + 8
        mdtype = word
        nbytes = self.u32.unpack_from(buf, pos + 4)[0]
        dstart = pos + 8
        if mdtype == miCOMPRESSED:
            nxt = dstart + nbytes
        else:
            nxt = dstart + ((nbytes + 7) // 8) * 8
        return mdtype, nbytes, dstart, nxt

    def read_numeric(self, buf, pos):
        mdtype, nbytes, ds, nxt = self.read_tag(buf, pos)
        if mdtype not in _MI_DTYPE:
            raise MatFileError(f"unexpected data type {mdtype} for numeric element")
        dt = np.dtype(_MI_DTYPE[mdtype]).newbyteorder(self.e)
        arr = np.frombuffer(buf, dtype=dt, count=nbytes // dt.itemsize, offset=ds)
        return arr, nxt

    def read_raw(self, buf, pos):
        mdtype, nbytes, ds, nxt = self.read_tag(buf, pos)
        return mdtype, bytes(buf[ds:ds + nbytes]), nxt

    # variables --------------------------------------------------------------------------------
    def subsys_offset(self) -> int:
        raw = self.buf[116:124]
        if raw in (b"\x00" * 8, b" " * 8):
            return 0
        return int(np.frombuffer(raw, dtype=np.dtype("u8").newbyteorder(self.e))[0])

    def read_variables(self, only=None):
        buf = self.buf
        pos = 128
        out = {}
        n = len(buf)
        subsys = self.subsys_offset()
        while pos + 8 <= n:
            mdtype, nbytes, ds, nxt = self.read_tag(buf, pos)
            if pos == subsys:
                # MATLAB "subsystem" data (__function_workspace__): holds the contents of
                # MCOS objects such as graphics handles. Not representable -> skipped.
                pos = nxt
                continue
            if mdtype == miCOMPRESSED:
                data = zlib.decompress(bytes(buf[ds:ds + nbytes]))
                m2, nb2, ds2, _ = self.read_tag(data, 0)
                if m2 != miMATRIX:
                    raise MatFileError("compressed element does not contain a matrix")
                name, value = self.read_matrix(data, ds2, nb2, want_name=True, only=only)
            elif mdtype == miMATRIX:
                name, value = self.read_matrix(buf, ds, nbytes, want_name=True, only=only)
            else:
                raise MatFileError(f"unexpected top-level data type {mdtype}")
            if name is not None and name != "__function_workspace__":
                if only is None or name in only:
                    out[name] = value
            pos = nxt
        return out

    def read_matrix(self, buf, ds, nbytes, want_name=False, only=None):
        """Parse the body of a miMATRIX element starting at ``ds``. Returns (name, value)."""
        if nbytes == 0:
            return "", None
        end = ds + nbytes
        flags, p = self.read_numeric(buf, ds)
        fword = int(flags[0])
        mxc = fword & 0xFF
        if mxc == mxOPAQUE:
            # opaque: name, type system, class name, then contents (skipped)
            _, name_b, p = self.read_raw(buf, p)
            name = name_b.decode("latin-1").rstrip("\x00")
            classname = ""
            try:
                _, _ts, p2 = self.read_raw(buf, p)
                _, cn, _ = self.read_raw(buf, p2)
                classname = cn.decode("latin-1").rstrip("\x00")
            except Exception:  # pragma: no cover - best effort only
                pass
            self.n_opaque += 1
            return name, MatOpaque("opaque", classname)
        dims, p = self.read_numeric(buf, p)
        dims = tuple(int(d) for d in dims)
        _, name_b, p = self.read_raw(buf, p)
        name = name_b.decode("latin-1").rstrip("\x00")
        if want_name and only is not None and name not in only:
            return name, None
        if mxc in _MX_DTYPE:
            return name, self._numeric(buf, p, dims, mxc, fword)
        if mxc == mxCHAR:
            return name, self._char(buf, p, end, dims)
        if mxc == mxCELL:
            n = int(np.prod(dims))
            cell = np.empty(n, dtype=object)
            for i in range(n):
                mdtype, nb, eds, nxt = self.read_tag(buf, p)
                if mdtype != miMATRIX:
                    raise MatFileError("cell element is not a matrix")
                cell[i] = self.read_matrix(buf, eds, nb)[1]
                p = nxt
            return name, cell.reshape(dims, order="F")
        if mxc in (mxSTRUCT, mxOBJECT):
            classname = None
            if mxc == mxOBJECT:
                _, cn, p = self.read_raw(buf, p)
                classname = cn.decode("latin-1").rstrip("\x00")
            fl, p = self.read_numeric(buf, p)
            flen = int(fl[0])
            _, fn_b, p = self.read_raw(buf, p)
            nf = len(fn_b) // flen if flen else 0
            fields = [fn_b[i * flen:(i + 1) * flen].split(b"\x00")[0].decode("latin-1") for i in range(nf)]
            n = int(np.prod(dims))
            elems = []
            for _i in range(n):
                f = {}
                for fname in fields:
                    mdtype, nb, eds, nxt = self.read_tag(buf, p)
                    if mdtype != miMATRIX:
                        raise MatFileError("struct field is not a matrix")
                    f[fname] = self.read_matrix(buf, eds, nb)[1]
                    p = nxt
                elems.append(MatStruct(f, _classname=classname))
            if dims == (1, 1):
                return name, elems[0]
            return name, MatStructArray(elems, fields, dims, classname)
        if mxc == mxSPARSE:
            self.n_opaque += 1
            return name, MatOpaque("sparse")
        if mxc == mxFUNCTION:
            self.n_opaque += 1
            return name, MatOpaque("function_handle")
        self.n_opaque += 1
        return name, MatOpaque(f"class{mxc}")

    def _numeric(self, buf, p, dims, mxc, fword):
        real, p = self.read_numeric(buf, p)
        dtype = _MX_DTYPE[mxc]
        is_logical = bool(fword & _FLAG_LOGICAL)
        if fword & _FLAG_COMPLEX:
            imag, p = self.read_numeric(buf, p)
            cdt = np.complex64 if dtype == np.float32 else np.complex128
            arr = np.empty(real.shape, dtype=cdt)
            arr.real = real
            arr.imag = imag
        elif is_logical:
            arr = real.astype(bool)
        else:
            arr = real.astype(dtype)  # copies (frombuffer arrays are read-only)
        if int(np.prod(dims)) != arr.size:
            raise MatFileError(f"element count {arr.size} does not match dims {dims}")
        arr = arr.reshape(dims, order="F")
        # scalar / empty conventions
        if dims == (0, 0) and arr.dtype == np.float64:
            return None
        if arr.size == 1 and len(dims) == 2:
            v = arr.reshape(())[()]
            if is_logical:
                return bool(v)
            if arr.dtype == np.float64:
                return float(v)
            if arr.dtype == np.complex128:
                return complex(v)
            return v  # numpy scalar keeps the class
        return np.ascontiguousarray(arr) if arr.ndim <= 1 else arr

    def _char(self, buf, p, end, dims):
        n = int(np.prod(dims))
        if n == 0:
            if dims == (0, 0) or (len(dims) == 2 and dims[0] == 1):
                return "" if dims == (0, 0) else np.zeros(dims, dtype="<U1")
            return np.zeros(dims, dtype="<U1")
        mdtype, nbytes, ds, nxt = self.read_tag(buf, p)
        raw = bytes(buf[ds:ds + nbytes])
        is_row = len(dims) == 2 and dims[0] == 1
        if mdtype in (miUTF8,):
            s = raw.decode("utf-8", errors="replace")
        elif mdtype in (miUINT16, miUTF16, miINT16):
            if is_row:
                # MATLAB chars are UTF-16 code units: combine surrogate pairs for strings
                enc = "utf-16-le" if self.e == "<" else "utf-16-be"
                s = raw.decode(enc, errors="surrogatepass")
                try:
                    s.encode("utf-8")
                except UnicodeEncodeError:  # lone surrogates: keep code units
                    s = "".join(map(chr, np.frombuffer(raw, dtype=np.dtype("u2").newbyteorder(self.e))))
                return s
            codes = np.frombuffer(raw, dtype=np.dtype("u2").newbyteorder(self.e))
            s = "".join(map(chr, codes))
        elif mdtype in (miUINT8, miINT8):
            s = raw.decode("latin-1")
        elif mdtype in (miUTF32, miUINT32, miINT32):
            codes = np.frombuffer(raw, dtype=np.dtype("u4").newbyteorder(self.e))
            s = "".join(map(chr, codes))
        else:
            raise MatFileError(f"unsupported char data type {mdtype}")
        if is_row:
            return s
        if len(s) != n:  # multibyte utf-8 etc.
            s = s[:n].ljust(n)
        if len(dims) == 2 and dims[0] == 1:
            return s
        chars = np.array(list(s), dtype="<U1")
        return chars.reshape(dims, order="F")


def _read_header(path_or_bytes):
    if isinstance(path_or_bytes, (bytes, bytearray, memoryview)):
        buf = bytes(path_or_bytes)
    else:
        with open(path_or_bytes, "rb") as f:
            buf = f.read()
    if len(buf) < 128:
        raise MatFileError("file too short to be a MAT file")
    text = buf[:116].decode("latin-1", errors="replace")
    if text.startswith("MATLAB 7.3 MAT-file"):
        raise MatFileError(
            "MAT v7.3 (HDF5) files are not supported yet (needs h5py); "
            "in MATLAB re-save with save(...,'-v7') if possible"
        )
    endian_ind = buf[126:128]
    if endian_ind == b"IM":
        e = "<"
    elif endian_ind == b"MI":
        e = ">"
    else:
        raise MatFileError("not a MAT v5 file (no endian indicator); MAT v4 is not supported")
    return buf, e, text.rstrip(" \x00")


def loadmat(path, variable_names: Iterable[str] | None = None, return_info: bool = False):
    """Load a MAT v5 file. Returns ``{name: value}`` (see module docstring for types).

    ``variable_names`` restricts which variables are converted (others are skipped cheaply
    when stored uncompressed). With ``return_info=True`` returns ``(vars, info)`` where info
    has the header text and the number of opaque values that will not survive a re-write.
    """
    buf, e, header = _read_header(path)
    r = _Reader(buf, e)
    only = set(variable_names) if variable_names is not None else None
    out = r.read_variables(only)
    if return_info:
        return out, {"header": header, "n_opaque": r.n_opaque, "endian": e}
    return out


def whosmat(path) -> list[tuple[str, tuple, str]]:
    """List variables as (name, dims, class) without converting the data."""
    buf, e, _ = _read_header(path)
    r = _Reader(buf, e)
    res = []
    pos, n = 128, len(buf)
    subsys = r.subsys_offset()
    while pos + 8 <= n:
        mdtype, nbytes, ds, nxt = r.read_tag(buf, pos)
        if pos == subsys:
            pos = nxt
            continue
        data, start = buf, ds
        if mdtype == miCOMPRESSED:
            d = zlib.decompressobj()
            data = d.decompress(bytes(buf[ds:ds + nbytes]), 4096)
            _, _, start, _ = r.read_tag(data, 0)
        flags, p = r.read_numeric(data, start)
        mxc = int(flags[0]) & 0xFF
        if mxc == mxOPAQUE:
            _, nm, _ = r.read_raw(data, p)
            res.append((nm.decode("latin-1").rstrip("\x00"), (), "opaque"))
        else:
            dims, p = r.read_numeric(data, p)
            _, nm, _ = r.read_raw(data, p)
            cls = _MX_NAME.get(mxc) or np.dtype(_MX_DTYPE.get(mxc, np.float64)).name
            res.append((nm.decode("latin-1").rstrip("\x00"), tuple(int(x) for x in dims), cls))
        pos = nxt
    return res


# ----------------------------------------------------------------------------------------------
# writer
# ----------------------------------------------------------------------------------------------
class _Writer:
    def __init__(self):
        self.n_dropped = 0

    @staticmethod
    def elem(mdtype: int, data: bytes) -> bytes:
        n = len(data)
        if 0 < n <= 4:  # small data element format, as MATLAB writes it
            return _struct.pack("<HH", mdtype, n) + data + b"\x00" * (4 - n)
        pad = (-n) % 8
        return _struct.pack("<II", mdtype, n) + data + b"\x00" * pad

    def matrix(self, value, name: str = "") -> bytes:
        body = self.matrix_body(value, name)
        return _struct.pack("<II", miMATRIX, len(body)) + body

    def _header(self, mxc, dims, name, flags=0):
        fl = self.elem(miUINT32, _struct.pack("<II", (flags | mxc), 0))
        dm = self.elem(miINT32, np.asarray(dims, dtype="<i4").tobytes())
        nm = self.elem(miINT8, name.encode("latin-1"))
        return fl + dm + nm

    def matrix_body(self, v, name: str) -> bytes:
        # --- None / scalars -------------------------------------------------------------------
        if v is None:
            return self._header(mxDOUBLE, (0, 0), name) + self.elem(miDOUBLE, b"")
        if isinstance(v, MatOpaque):
            self.n_dropped += 1
            return self._header(mxDOUBLE, (0, 0), name) + self.elem(miDOUBLE, b"")
        if isinstance(v, str):  # before np.generic: np.str_ is both
            return self._char_str(str(v), name)
        if isinstance(v, (bool, np.bool_)):
            return self._numeric(np.array([[bool(v)]]), name)
        if isinstance(v, (int,)) and not isinstance(v, bool):
            return self._numeric(np.array([[float(v)]]), name)
        if isinstance(v, float):
            return self._numeric(np.array([[v]], dtype=np.float64), name)
        if isinstance(v, complex):
            return self._numeric(np.array([[v]], dtype=np.complex128), name)
        if isinstance(v, np.generic):
            return self._numeric(np.array(v).reshape(1, 1), name)
        if isinstance(v, MatStruct):
            return self._struct([v], (1, 1), list(v.keys()), name, v._classname)
        if isinstance(v, MatStructArray):
            return self._struct(list(v), v.shape, v.fieldnames, name, v._classname)
        if isinstance(v, dict):
            return self._struct([MatStruct(v)], (1, 1), list(v.keys()), name, None)
        if isinstance(v, (list, tuple)):
            arr = np.empty((1, len(v)), dtype=object)
            for i, x in enumerate(v):
                arr[0, i] = x
            return self._cell(arr, name)
        if isinstance(v, np.ndarray):
            if v.dtype == object:
                return self._cell(_matlab_shape(v), name)
            if v.dtype.kind in "US":
                return self._char_array(v, name)
            return self._numeric(v, name)
        raise TypeError(f"cannot write value of type {type(v).__name__} to a MAT file")

    def _numeric(self, a: np.ndarray, name: str) -> bytes:
        a = _matlab_shape(a)
        flags = 0
        if a.dtype == np.bool_:
            flags |= _FLAG_LOGICAL
            body_dt = (mxUINT8, miUINT8)
            a = a.astype(np.uint8)
        elif a.dtype.kind == "c":
            flags |= _FLAG_COMPLEX
            body_dt = (mxSINGLE, miSINGLE) if a.dtype == np.complex64 else (mxDOUBLE, miDOUBLE)
        elif a.dtype == np.float16:
            a = a.astype(np.float32)
            body_dt = (mxSINGLE, miSINGLE)
        else:
            try:
                body_dt = _NP_TO_MX[a.dtype.newbyteorder("=")]
            except KeyError:
                raise TypeError(f"unsupported numeric dtype {a.dtype}") from None
        mxc, mi = body_dt
        out = self._header(mxc, a.shape, name, flags)
        ldt = np.dtype(_MI_DTYPE[mi]).newbyteorder("<")
        if flags & _FLAG_COMPLEX:
            out += self.elem(mi, np.ravel(a.real, order="F").astype(ldt).tobytes())
            out += self.elem(mi, np.ravel(a.imag, order="F").astype(ldt).tobytes())
        else:
            out += self.elem(mi, np.ravel(a, order="F").astype(ldt).tobytes())
        return out

    @staticmethod
    def _char_codes(s: str) -> bytes:
        """UTF-16 code units (MATLAB char), little endian; non-BMP -> surrogate pairs."""
        return s.encode("utf-16-le", errors="surrogatepass")

    def _char_str(self, s: str, name: str) -> bytes:
        b = self._char_codes(s)
        dims = (0, 0) if len(b) == 0 else (1, len(b) // 2)
        return self._header(mxCHAR, dims, name) + self.elem(miUINT16, b)

    def _char_array(self, a: np.ndarray, name: str) -> bytes:
        if a.dtype.kind == "S":
            a = a.astype("U")
        if a.dtype.itemsize // 4 > 1:
            # array of strings -> char matrix, one row per string (space padded)
            strs = [str(x) for x in a.ravel(order="F")]
            width = max((len(x) for x in strs), default=0)
            a = np.array([list(x.ljust(width)) for x in strs], dtype="<U1").reshape(len(strs), width)
        a = _matlab_shape(a)
        codes = np.fromiter((min(ord(c), 0xFFFF) for c in a.ravel(order="F").tolist()),
                            dtype="<u2", count=a.size)
        return self._header(mxCHAR, a.shape, name) + self.elem(miUINT16, codes.tobytes())

    def _cell(self, a: np.ndarray, name: str) -> bytes:
        out = self._header(mxCELL, a.shape, name)
        for x in a.ravel(order="F"):
            out += self.matrix(x)
        return out

    def _struct(self, elems, shape, fields, name, classname) -> bytes:
        for f in fields:
            if not _valid_varname(f):
                raise MatFileError(f"invalid MATLAB struct field name: {f!r}")
        # MATLAB writes the field-name length as longest name + 1 (compact element)
        flen = max((len(f) for f in fields), default=0) + 1
        mxc = mxOBJECT if classname else mxSTRUCT
        out = self._header(mxc, _matlab_dims(shape), name)
        if classname:
            out += self.elem(miINT8, classname.encode("latin-1"))
        out += self.elem(miINT32, _struct.pack("<i", flen))  # 4 bytes -> small element
        names = b"".join(f.encode("latin-1").ljust(flen, b"\x00") for f in fields)
        out += self.elem(miINT8, names)
        for e in elems:
            for f in fields:
                out += self.matrix(e.get(f, None) if isinstance(e, MatStruct) else None)
        return out


def _header_bytes(text: str | None = None) -> bytes:
    if text is None:
        text = "MATLAB 5.0 MAT-file, Platform: mrpytools, Created on: " + time.strftime(
            "%a %b %d %H:%M:%S %Y"
        )
    h = text.encode("latin-1")[:116].ljust(116, b" ")
    return h + b"\x00" * 8 + _struct.pack("<H", 0x0100) + b"IM"


def savemat(path, variables: dict, compress: bool = True, atomic: bool = True,
            header_text: str | None = None) -> int:
    """Write ``variables`` ({name: value}) to a MAT v5 file.

    ``compress=True`` matches MATLAB's default ``save`` (v7); ``compress=False`` matches
    ``save -v6`` (used for mrLastView.mat). Writes to a temporary file and renames it into
    place when ``atomic``. Returns the number of opaque values that were written as ``[]``.
    Inside the folder of a session open read-only (the GUI's --read-only) nothing is written:
    io/writeguard.py raises ``ReadOnlySessionError`` first.
    """
    check_write(path)
    w = _Writer()
    chunks = [_header_bytes(header_text)]
    for name, value in variables.items():
        if not _valid_varname(name):
            raise MatFileError(f"invalid MATLAB variable name: {name!r}")
        m = w.matrix(value, name)
        if len(m) > 2**31 - 1:
            raise MatFileError(f"variable {name} exceeds 2 GB; MATLAB needs -v7.3 for this")
        if compress:
            z = zlib.compress(m, 6)
            chunks.append(_struct.pack("<II", miCOMPRESSED, len(z)) + z)
        else:
            chunks.append(m)
    data = b"".join(chunks)
    path = os.path.realpath(os.fspath(path))  # write through symlinks, don't replace them
    if atomic:
        d = os.path.dirname(path)
        if os.path.exists(path):
            mode = os.stat(path).st_mode & 0o7777
        else:
            umask = os.umask(0)
            os.umask(umask)
            mode = 0o666 & ~umask
        fd, tmp = tempfile.mkstemp(prefix=".mrpy_", suffix=".mat", dir=d)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp, mode)  # mkstemp creates 0600; keep the file readable by the lab
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    else:
        with open(path, "wb") as f:
            f.write(data)
    return w.n_dropped


def _matlab_dims(shape) -> tuple:
    """MATLAB dimensions: at least 2, trailing singleton dimensions (beyond 2) dropped."""
    dims = [int(x) for x in shape]
    if len(dims) == 0:
        dims = [1, 1]
    elif len(dims) == 1:
        dims = [1, dims[0]]
    while len(dims) > 2 and dims[-1] == 1:
        dims.pop()
    return tuple(dims)


def _matlab_shape(a: np.ndarray) -> np.ndarray:
    dims = _matlab_dims(a.shape)
    return a.reshape(dims, order="F") if dims != a.shape else a


def mat_classname(v) -> str | None:
    """Class name of an old-style MATLAB object read from a file (None for plain structs)."""
    return getattr(v, "_classname", None)


def _valid_varname(name: str) -> bool:
    return (
        isinstance(name, str) and 0 < len(name) <= 63 and name[0].isalpha()
        and all(c.isalnum() or c == "_" for c in name) and name.isascii()
    )


# ----------------------------------------------------------------------------------------------
# comparison (used by tests and round-trip checks)
# ----------------------------------------------------------------------------------------------
def _norm(v):
    """Canonical (class, shape, payload) view of a value for comparison."""
    if v is None:
        return ("double", (0, 0), None)
    if isinstance(v, MatOpaque):
        return ("double", (0, 0), None)  # what it becomes on write
    if isinstance(v, bool) or isinstance(v, np.bool_):
        return ("logical", (1, 1), np.array([[bool(v)]]))
    if isinstance(v, int):
        return ("double", (1, 1), np.array([[float(v)]]))
    if isinstance(v, float):
        return ("double", (1, 1), np.array([[v]]))
    if isinstance(v, complex):
        return ("double", (1, 1), np.array([[v]]))
    if isinstance(v, np.generic):
        a = np.array(v).reshape(1, 1)
        return (_cls_of(a), (1, 1), a)
    if isinstance(v, str):
        return ("char", (0, 0) if v == "" else (1, len(v)), v)
    if isinstance(v, np.ndarray):
        if v.dtype.kind in "US" and v.dtype.itemsize // 4 > 1:
            return ("char", v.shape, v)  # array of strings (written as a char matrix)
        w = _matlab_shape(v)
        if v.dtype == object:
            return ("cell", w.shape, w)
        if v.dtype.kind in "US":
            return ("char", w.shape, w)
        return (_cls_of(w), w.shape, w)
    if isinstance(v, MatStruct):
        return ("struct", (1, 1), v)
    if isinstance(v, MatStructArray):
        return ("struct", v.shape, v)
    if isinstance(v, dict):
        return ("struct", (1, 1), MatStruct(v))
    if isinstance(v, (list, tuple)):
        a = np.empty((1, len(v)), dtype=object)
        for i, x in enumerate(v):
            a[0, i] = x
        return ("cell", a.shape, a)
    return (type(v).__name__, (), v)


def _cls_of(a: np.ndarray) -> str:
    if a.dtype == np.bool_:
        return "logical"
    if a.dtype.kind == "c":
        return "single" if a.dtype == np.complex64 else "double"
    return {np.float64: "double", np.float32: "single"}.get(a.dtype.type, a.dtype.name)


def mat_diff(a, b, path: str = "", rtol: float = 0.0, atol: float = 0.0, out=None,
             max_diffs: int = 50, ignore_field_order: bool = False) -> list[str]:
    """List differences between two values (class, shape, field names, contents).

    Exact by default; NaNs compare equal. Returns a list of human-readable strings.
    """
    if out is None:
        out = []
    if len(out) >= max_diffs:
        return out
    ca, sa, pa = _norm(a)
    cb, sb, pb = _norm(b)
    if ca != cb:
        out.append(f"{path or '<root>'}: class {ca} != {cb}")
        return out
    if tuple(sa) != tuple(sb):
        out.append(f"{path or '<root>'}: shape {sa} != {sb}")
        return out
    if ca == "struct":
        fa = pa.fieldnames
        fb = pb.fieldnames
        if (sorted(fa) != sorted(fb)) if ignore_field_order else (fa != fb):
            out.append(f"{path or '<root>'}: fields {fa} != {fb}")
            return out
        ea = as_list(pa)
        eb = as_list(pb)
        multi = len(ea) != 1
        for i, (x, y) in enumerate(zip(ea, eb)):
            for f in fa:
                p = f"{path}[{i}].{f}" if multi else (f"{path}.{f}" if path else f)
                mat_diff(x[f], y[f], p, rtol, atol, out, max_diffs, ignore_field_order)
        return out
    if ca == "cell":
        for idx in np.ndindex(pa.shape):
            mat_diff(pa[idx], pb[idx], f"{path}{{{','.join(str(i + 1) for i in idx)}}}",
                     rtol, atol, out, max_diffs, ignore_field_order)
        return out
    if ca == "char":
        if isinstance(pa, str) and isinstance(pb, str):
            if pa != pb:
                out.append(f"{path}: '{pa[:40]}' != '{pb[:40]}'")
        elif not np.array_equal(np.asarray(pa), np.asarray(pb)):
            out.append(f"{path}: char arrays differ")
        return out
    if pa is None and pb is None:
        return out
    if not isinstance(pa, np.ndarray):
        if pa != pb:
            out.append(f"{path}: {pa!r} != {pb!r}")
        return out
    if pa.dtype != pb.dtype:
        out.append(f"{path}: dtype {pa.dtype} != {pb.dtype}")
        return out
    if pa.dtype.kind in "fc":
        ok = np.allclose(pa, pb, rtol=rtol, atol=atol, equal_nan=True) if (rtol or atol) else \
            np.array_equal(pa, pb, equal_nan=True)
    else:
        ok = np.array_equal(pa, pb)
    if not ok:
        out.append(f"{path}: values differ")
    return out


def matequal(a, b, **kw) -> bool:
    """True if :func:`mat_diff` finds no differences."""
    return not mat_diff(a, b, **kw)
