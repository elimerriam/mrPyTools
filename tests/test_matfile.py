"""Tests for mrpytools.io.matfile (MAT v5 reader/writer)."""

import io
import os
import zlib

import numpy as np
import pytest

from mrpytools.io import matfile as mf
from mrpytools.io.matfile import MatStruct, MatStructArray, MatOpaque


def roundtrip(tmp_path, variables, compress=True):
    p = tmp_path / "t.mat"
    mf.savemat(p, variables, compress=compress)
    return mf.loadmat(p)


def sample_vars():
    nested = MatStruct(a=1.0, b="text", c=np.arange(6.0).reshape(2, 3))
    arr = MatStructArray([MatStruct(x=1.0, y="a"), MatStruct(x=None, y="")])
    cell = np.empty((2, 2), dtype=object)
    cell[0, 0] = 1.0
    cell[1, 0] = "abc"
    cell[0, 1] = np.zeros((0, 0), dtype=object)
    cell[1, 1] = nested
    return {
        "empty_double": None,
        "empty_char": "",
        "empty_cell": np.empty((0, 0), dtype=object),
        "empty_struct": MatStructArray([], ["f1", "f2"], (0, 0)),
        "scalar": 1.5,
        "integer_valued": 160.0,
        "logical": True,
        "logical_vec": np.array([[True, False, True]]),
        "single": np.float32(2.5),
        "int32_mat": np.arange(6, dtype=np.int32).reshape(2, 3),
        "uint8_vec": np.array([[1, 2, 255]], dtype=np.uint8),
        "int64": np.array([[-(2**40), 2**40]], dtype=np.int64),
        "column": np.arange(8.0).reshape(8, 1),
        "nd": np.arange(24.0).reshape(2, 3, 4),
        "complex": np.array([[1 + 2j, 3 - 4j]]),
        "complex_scalar": 1 - 1j,
        "complex_single": np.array([[1 + 2j]], dtype=np.complex64),
        "nan_inf": np.array([[np.nan, np.inf, -np.inf]]),
        "string": "hello world",
        "padded": "ab\x00\x00  ",
        "unicode": "µm ±1°",
        "char_matrix": np.array([["a", "b", "c"], ["d", "e", "f"]], dtype="<U1"),
        "char_row_empty": np.zeros((1, 0), dtype="<U1"),
        "nested": nested,
        "struct_array": arr,
        "column_struct": MatStructArray([MatStruct(q=1.0), MatStruct(q=2.0)], None, (2, 1)),
        "cell": cell,
        "object": MatStruct(val=3.0, _classname="myclass"),
        "long_fields": MatStruct({"a" * 40: 1.0, "b": 2.0}),
    }


@pytest.mark.parametrize("compress", [True, False])
def test_roundtrip_all_types(tmp_path, compress):
    v = sample_vars()
    r = roundtrip(tmp_path, v, compress)
    assert list(r) == list(v)
    for k in v:
        assert mf.mat_diff(v[k], r[k], k) == [], k


def test_types_on_read(tmp_path):
    r = roundtrip(tmp_path, sample_vars())
    assert r["empty_double"] is None
    assert r["empty_char"] == ""
    assert isinstance(r["scalar"], float) and r["scalar"] == 1.5
    assert isinstance(r["logical"], bool) and r["logical"] is True
    assert isinstance(r["single"], np.float32)
    assert r["column"].shape == (8, 1)
    assert r["nd"].shape == (2, 3, 4)
    assert np.array_equal(r["nd"], np.arange(24.0).reshape(2, 3, 4))  # Fortran order preserved
    assert r["complex"].dtype == np.complex128 and r["complex"][0, 1] == 3 - 4j
    assert isinstance(r["complex_scalar"], complex)
    assert r["padded"] == "ab\x00\x00  "  # NULs are preserved (scipy turns them into spaces)
    assert r["unicode"] == "µm ±1°"
    assert isinstance(r["nested"], MatStruct) and r["nested"].b == "text"
    sa = r["struct_array"]
    assert isinstance(sa, MatStructArray) and sa.shape == (1, 2) and sa[1].x is None
    es = r["empty_struct"]
    assert isinstance(es, MatStructArray) and es.shape == (0, 0) and es.fieldnames == ["f1", "f2"]
    assert r["cell"].dtype == object and r["cell"].shape == (2, 2)
    assert mf.mat_classname(r["object"]) == "myclass"


def test_python_conveniences(tmp_path):
    r = roundtrip(tmp_path, {"i": 3, "d": {"a": 1, "b": [1.0, "x"]}, "v": np.arange(3.0)})
    assert r["i"] == 3.0 and isinstance(r["i"], float)  # Python int -> MATLAB double
    assert isinstance(r["d"], MatStruct) and r["d"].b.shape == (1, 2)  # list -> 1xN cell
    assert r["v"].shape == (1, 3)  # 1-D -> row vector


def test_opaque_written_as_empty(tmp_path):
    r = roundtrip(tmp_path, {"s": MatStruct(h=MatOpaque("opaque", "matlab.graphics.primitive.Image"))})
    assert r["s"].h is None


def test_matstruct_matlab_semantics():
    s = MatStruct(a=1.0)
    assert s[0] is s and len(s) == 1 and list(s) == [s]
    s.b = 2.0
    assert s.fieldnames == ["a", "b"]
    s.z = 0.0
    s.c = 0.0
    s.orderfields()
    assert s.fieldnames == ["a", "b", "c", "z"]
    arr = MatStructArray([MatStruct(a=1.0)])
    arr.append(MatStruct(b=2.0))
    assert arr.shape == (1, 2) and arr.fieldnames == ["a", "b"] and arr[0].b is None
    assert arr["a"] == [1.0, None]
    arr.remove(0)
    assert arr.shape == (1, 1) and arr[0].b == 2.0
    assert mf.as_list(None) == [] and mf.as_list(s) == [s]


def test_v73_rejected(tmp_path):
    p = tmp_path / "v73.mat"
    p.write_bytes(b"MATLAB 7.3 MAT-file, Platform: x".ljust(128, b" "))
    with pytest.raises(mf.MatFileError, match="7.3"):
        mf.loadmat(p)


def test_invalid_varname(tmp_path):
    with pytest.raises(mf.MatFileError):
        mf.savemat(tmp_path / "x.mat", {"1bad": 1.0})


def test_whosmat(tmp_path):
    p = tmp_path / "w.mat"
    mf.savemat(p, {"a": np.zeros((3, 4)), "s": MatStruct(x=1.0), "c": "abc"})
    w = dict((n, (d, c)) for n, d, c in mf.whosmat(p))
    assert w["a"] == ((3, 4), "float64") and w["s"][1] == "struct" and w["c"] == ((1, 3), "char")


def test_big_endian_and_small_elements():
    """Hand-built big-endian file with small data elements (as old MATLAB versions wrote)."""
    import struct as st

    def elem(t, data):
        n = len(data)
        if n <= 4:
            return st.pack(">HH", n, t) + data.ljust(4, b"\x00")
        return st.pack(">II", t, n) + data + b"\x00" * ((-n) % 8)

    body = (elem(6, st.pack(">II", 6, 0)) + elem(5, st.pack(">ii", 1, 2)) + elem(1, b"x")
            + elem(2, bytes([7, 9])))  # uint8 storage of a double array
    mat = st.pack(">II", 14, len(body)) + body
    hdr = b"MATLAB 5.0 MAT-file".ljust(116, b" ") + b"\x00" * 8 + st.pack(">H", 0x0100) + b"MI"
    r = mf.loadmat(hdr + mat)
    assert r["x"].dtype == np.float64 and r["x"].tolist() == [[7.0, 9.0]]


# scipy's loadmat(mat_dtype=True) drops imaginary parts (why io/matfile.py exists); expected here
@pytest.mark.filterwarnings("ignore::numpy.exceptions.ComplexWarning")
def test_scipy_can_read_our_files(tmp_path):
    sio = pytest.importorskip("scipy.io")
    v = sample_vars()
    del v["object"]  # scipy reads old-style objects differently
    p = tmp_path / "s.mat"
    mf.savemat(p, v)
    r = sio.loadmat(p, struct_as_record=True, squeeze_me=False)
    assert np.array_equal(r["nd"], v["nd"])
    assert r["complex"].dtype == np.complex128 and np.array_equal(r["complex"], v["complex"])
    assert r["string"][0] == "hello world"
    r2 = sio.loadmat(p, struct_as_record=True, squeeze_me=False, mat_dtype=True)
    assert r2["logical"].dtype == bool  # logical flag is set (storage is uint8)
    assert r2["integer_valued"].dtype == np.float64


def test_we_read_scipy_files(tmp_path):
    sio = pytest.importorskip("scipy.io")
    p = tmp_path / "s.mat"
    sio.savemat(p, {"a": np.arange(6.0).reshape(2, 3), "s": {"x": 1.0, "y": "z"}, "c": np.array([[1 + 1j]])},
                do_compression=True)
    r = mf.loadmat(p)
    assert np.array_equal(r["a"], np.arange(6.0).reshape(2, 3))
    assert r["s"].y == "z" and r["c"] == 1 + 1j


# ---------------------------------------------------------------- review follow-ups
def test_savemat_preserves_permissions_and_symlinks(tmp_path):
    p = tmp_path / "perm.mat"
    mf.savemat(p, {"a": 1.0})
    os.chmod(p, 0o664)
    mf.savemat(p, {"a": 2.0})
    assert (os.stat(p).st_mode & 0o777) == 0o664
    link = tmp_path / "link.mat"
    os.symlink(p, link)
    mf.savemat(link, {"a": 3.0})
    assert os.path.islink(link) and mf.loadmat(p)["a"] == 3.0
    new = tmp_path / "new.mat"
    mf.savemat(new, {"a": 1.0})
    assert (os.stat(new).st_mode & 0o044) != 0 or (os.umask(0o022) & 0o044)  # not forced to 0600


def test_numpy_str_and_non_bmp(tmp_path):
    arr = np.array(["abc", "de"])
    r = roundtrip(tmp_path, {"s": arr[0], "emoji": "a\U0001F600b"})
    assert r["s"] == "abc"
    assert r["emoji"] == "a\U0001F600b"


def test_invalid_field_name_rejected(tmp_path):
    with pytest.raises(mf.MatFileError):
        mf.savemat(tmp_path / "f.mat", {"s": MatStruct({"bad-name": 1.0})})


def test_trailing_singletons_dropped(tmp_path):
    r = roundtrip(tmp_path, {"a": np.zeros((2, 3, 1, 1)), "c": np.array(["x", "y"], dtype="<U1")})
    assert r["a"].shape == (2, 3)
    assert r["c"] == "xy"  # 1-D char array -> row


def test_compact_field_name_length_like_matlab(tmp_path):
    p = tmp_path / "c.mat"
    mf.savemat(p, {"s": MatStruct({"abcdefghijklmnop": 1.0, "b": 2.0})}, compress=False)
    raw = p.read_bytes()
    # small element: type miINT32 (5), 4 bytes, value = longest name (16) + 1
    assert bytes.fromhex("0500040011000000") in raw


def test_struct_array_1d_shape_is_made_2d():
    a = MatStructArray([MatStruct(x=1.0), MatStruct(x=2.0)], None, (2,))
    assert a.shape == (1, 2)


def test_sparse_counted_as_dropped(tmp_path):
    sp = pytest.importorskip("scipy.sparse")
    sio = pytest.importorskip("scipy.io")
    p = tmp_path / "sp.mat"
    sio.savemat(p, {"m": sp.eye(3, format="csc")})
    d, info = mf.loadmat(p, return_info=True)
    assert isinstance(d["m"], MatOpaque) and info["n_opaque"] == 1


def test_field_named_classname_is_a_field(tmp_path):
    s = MatStruct(classname="not a class")
    assert s["classname"] == "not a class" and mf.mat_classname(s) is None
    r = roundtrip(tmp_path, {"s": s})
    assert r["s"].classname == "not a class"
