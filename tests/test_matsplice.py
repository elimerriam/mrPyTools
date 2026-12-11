"""io/matsplice.py: replace_struct_fields rewrites some fields of one struct variable of a MAT v5
file and keeps every other byte -- the writer of Edit > Scan > Edit Stimfile's Save
(plot/editstimfile.py; tests/test_editstimfile.py has the editor's side). On synthetic files built
here byte by byte (a function handle in the struct, a top-level MCOS object, the subsystem element
the header points to; plain and compressed as MATLAB's default -v7 save writes them), and on
copies of real files: the 7T session's stimfile re-wrapped compressed, and the example session's
flat base, which holds an MCOS object (a graphics handle) and subsystem data."""

import glob
import os
import shutil
import struct
import zlib

import numpy as np
import pytest

import _example_data
from mrpytools.io import matsplice
from mrpytools.io.matfile import (MatFileError, MatOpaque, MatStruct, MatStructArray, _Reader,
                                  _read_header, _Writer, loadmat, mat_diff, miCOMPRESSED, miINT8,
                                  miINT32, miMATRIX, miUINT32, mxFUNCTION, mxOPAQUE, mxSTRUCT,
                                  savemat)
from mrpytools.io.matsplice import replace_struct_fields, top_level_elements


# ==============================================================================================
# synthetic MAT files, byte by byte
# ==============================================================================================
def _function_handle(name=""):
    """A function-handle element (mxFUNCTION): flags, dimensions, name, then a struct as MATLAB
    stores the handle (io/matfile.py reads it as a placeholder, which its writer cannot write)."""
    body = _Writer.elem(miUINT32, struct.pack("<II", mxFUNCTION, 0))
    body += _Writer.elem(miINT32, np.array([1, 1], "<i4").tobytes())
    body += _Writer.elem(miINT8, name.encode("latin-1"))
    body += _Writer().matrix(MatStruct(function="@(x)x+1", type="anonymous"))
    return struct.pack("<II", miMATRIX, len(body)) + body


def _myscreen():
    """A 1x1 struct 'myscreen' whose field 'callback' holds a function handle."""
    w = _Writer()
    head = w._header(mxSTRUCT, (1, 1), "myscreen")
    fields = [("volnum", w.matrix(3.0)),
              ("events", w.matrix(MatStruct(n=2.0, tracenum=np.array([[1.0, 1.0]])))),
              ("time", w.matrix(10.0)),
              ("callback", _function_handle())]
    return matsplice._struct_element(head, fields)


def _opaque(name="obj", classname="datetime"):
    """A top-level MCOS object: flags (mxOPAQUE), its name -- right after the flags, without
    dimensions --, the type system 'MCOS', the class name and the object's reference into the
    subsystem data (a uint32 column)."""
    body = _Writer.elem(miUINT32, struct.pack("<II", mxOPAQUE, 0))
    body += _Writer.elem(miINT8, name.encode("latin-1"))
    body += _Writer.elem(miINT8, b"MCOS")
    body += _Writer.elem(miINT8, classname.encode("latin-1"))
    body += _Writer().matrix(np.array([[0xDD000000, 2, 1, 1, 1, 1]], dtype=np.uint32).T)
    return struct.pack("<II", miMATRIX, len(body)) + body


def _subsystem():
    return _Writer().matrix(np.arange(40, dtype=np.uint8).reshape(-1, 1))


def write_mat(path, elements, subsys=None, compress=False, endian=b"IM"):
    """A MAT v5 file of the raw top-level ``elements`` (each wrapped in miCOMPRESSED with
    ``compress``); the header's subsystem offset points at element number ``subsys``."""
    chunks = []
    for el in elements:
        if compress:
            z = zlib.compress(el, 6)
            el = struct.pack("<II", miCOMPRESSED, len(z)) + z
        chunks.append(el)
    offset = 0
    if subsys is not None:
        offset = 128 + sum(len(c) for c in chunks[:subsys])
    text = b"MATLAB 5.0 MAT-file, Platform: test".ljust(116, b" ")
    version = struct.pack("<H", 0x0100) if endian == b"IM" else struct.pack(">H", 0x0100)
    with open(path, "wb") as fh:
        fh.write(text + struct.pack("<Q", offset) + version + endian + b"".join(chunks))
    return str(path)


def _elements(path):
    buf, e, _ = _read_header(path)
    r = _Reader(buf, e)
    return buf, r, top_level_elements(buf, r)


def _no_temp_files(d):
    return not [f for f in os.listdir(d) if f.startswith(".mrpy_")]


# ==============================================================================================
# the synthetic files
# ==============================================================================================
def test_top_level_names_of_an_mcos_object_and_the_subsystem(tmp_path):
    """An MCOS variable's name follows its flags directly (no dimensions): it is read as 'obj',
    not as the type system 'MCOS'; the element the header points to is the subsystem data."""
    for compress in (False, True):
        p = write_mat(tmp_path / f"s{int(compress)}.mat", [_myscreen(), _opaque(), _subsystem()],
                      subsys=2, compress=compress)
        _, r, els = _elements(p)
        assert [el[3] for el in els] == ["myscreen", "obj", None]
        assert els[2][0] == r.subsys_offset()
        assert [el[2] for el in els] == [miCOMPRESSED if compress else miMATRIX] * 3
        v, info = loadmat(p, return_info=True)
        assert list(v) == ["myscreen", "obj"] and info["n_opaque"] == 2
        assert isinstance(v["obj"], MatOpaque) and v["obj"].classname == "datetime"


@pytest.mark.parametrize("compress", [False, True])
def test_replace_keeps_the_handle_the_object_and_the_subsystem(tmp_path, compress):
    """Replacing myscreen.volnum and .events (and adding a field): the function handle in the
    struct keeps its bytes, the MCOS variable and the subsystem element are copied as they are,
    the header's offset follows the subsystem element, a compressed variable stays compressed
    (MATLAB's default -v7 save), and the file reads back with both placeholders."""
    src = write_mat(tmp_path / "src.mat", [_myscreen(), _opaque(), _subsystem()], subsys=2,
                    compress=compress)
    dst = str(tmp_path / "dst.mat")
    events = MatStruct(n=1.0, tracenum=np.array([[1.0]]))
    out = replace_struct_fields(src, dst, "myscreen", {"volnum": 2.0, "events": events,
                                                       "traces": np.zeros((2, 5))})
    assert out == {"replaced": ["volnum", "events"], "added": ["traces"],
                   "compressed": compress}
    b0, r0, e0 = _elements(src)
    b1, r1, e1 = _elements(dst)
    assert [el[3] for el in e1] == ["myscreen", "obj", None]
    assert e1[0][2] == (miCOMPRESSED if compress else miMATRIX)
    for k in (1, 2):                                      # the object, the subsystem element
        assert b0[e0[k][0]:e0[k][1]] == b1[e1[k][0]:e1[k][1]]
    assert r1.subsys_offset() == e1[2][0] != r0.subsys_offset()
    assert b1[116:124] == struct.pack("<Q", e1[2][0]) and b1[124:128] == b0[124:128]
    v, info = loadmat(dst, return_info=True)
    assert info["n_opaque"] == 2
    ms = v["myscreen"]
    assert list(ms.keys()) == ["volnum", "events", "time", "callback", "traces"]
    assert ms.volnum == 2.0 and ms.time == 10.0 and not mat_diff(ms.events, events)
    assert isinstance(ms.callback, MatOpaque) and ms.callback.mxclass == "function_handle"
    # the handle's raw bytes, inside the struct
    data = b1 if not compress else zlib.decompress(b1[e1[0][0] + 8:e1[0][1]])
    assert _function_handle() in data
    assert _no_temp_files(tmp_path)


def test_in_place_and_header_text(tmp_path):
    p = write_mat(tmp_path / "s.mat", [_myscreen(), _subsystem()], subsys=1)
    replace_struct_fields(p, p, "myscreen", {"volnum": 7.0}, header_text="hello")
    assert loadmat(p)["myscreen"].volnum == 7.0
    assert _read_header(p)[2].startswith("hello")
    assert _no_temp_files(tmp_path)


def test_no_subsystem_offset_stays_as_it_was(tmp_path):
    """A header without a subsystem offset (zeros or spaces, as MATLAB writes either) keeps
    those bytes."""
    for raw in (b"\x00" * 8, b" " * 8):
        p = write_mat(tmp_path / "s.mat", [_myscreen()])
        with open(p, "r+b") as fh:
            fh.seek(116)
            fh.write(raw)
        replace_struct_fields(p, p, "myscreen", {"volnum": 1.0})
        assert open(p, "rb").read()[116:124] == raw


def test_refusals_write_nothing(tmp_path):
    """What the splice refuses -- before anything is written: a big-endian file, no such
    variable, a variable that is not a 1x1 struct (a number, a struct array, an old-style
    object), a value its writer cannot write (a placeholder), an added field name MATLAB would
    refuse."""
    d = tmp_path / "r"
    d.mkdir()
    dst = str(d / "dst.mat")

    def refused(src, fields, match, var="myscreen"):
        before = open(src, "rb").read()
        with pytest.raises(MatFileError, match=match):
            replace_struct_fields(src, dst, var, fields)
        assert not os.path.exists(dst) and open(src, "rb").read() == before
        assert _no_temp_files(d)

    refused(write_mat(d / "be.mat", [_myscreen()], endian=b"MI"), {"volnum": 1.0},
            "big-endian")
    plain = str(d / "plain.mat")
    savemat(plain, {"x": 1.0, "myscreen": 1.0})
    refused(plain, {"volnum": 1.0}, "no variable 'nothing'", var="nothing")
    refused(plain, {"volnum": 1.0}, r"'myscreen' is not a struct \(MATLAB class 6\)")
    sa = str(d / "sa.mat")
    savemat(sa, {"myscreen": MatStructArray([MatStruct(a=1.0), MatStruct(a=2.0)], ["a"],
                                            (1, 2))})
    refused(sa, {"a": 3.0}, r"is a \(1, 2\) struct array")
    obj = str(d / "obj.mat")
    savemat(obj, {"myscreen": MatStruct({"a": 1.0}, _classname="myclass")})
    refused(obj, {"a": 3.0}, r"is not a struct \(MATLAB class 3\)")
    src = write_mat(d / "s.mat", [_myscreen()])
    refused(src, {"callback": MatOpaque("function_handle")}, "a value mrPyTools cannot write")
    refused(src, {"events": MatStruct(cb=MatOpaque("function_handle"))},
            "a value mrPyTools cannot write")
    for bad in ("2volumes", "has space", "x" * 64, "ä"):
        refused(src, {bad: 1.0}, "cannot be a field of 'myscreen'")
    replace_struct_fields(src, dst, "myscreen", {"x" * 63: 1.0})     # (63 characters: allowed)
    assert "x" * 63 in loadmat(dst)["myscreen"]


def test_the_read_back_check_catches_a_wrong_write(tmp_path, monkeypatch):
    """The file written is read back before it replaces the destination: a field written other
    than meant, or a function handle lost on the way (which compares equal to the [] the writer
    makes of it: the placeholder count catches it), stops the save; the destination is
    untouched and no temporary file is left."""
    src = write_mat(tmp_path / "s.mat", [_myscreen(), _opaque(), _subsystem()], subsys=2)
    dst = str(tmp_path / "dst.mat")
    with open(dst, "wb") as fh:
        fh.write(b"old")
    encode = matsplice._encode_field
    with monkeypatch.context() as m:
        m.setattr(matsplice, "_encode_field",
                  lambda name, value: encode(name, 99.0 if name == "volnum" else value))
        with pytest.raises(MatFileError, match="differs from what was meant: myscreen.volnum"):
            replace_struct_fields(src, dst, "myscreen", {"volnum": 2.0})
    assert open(dst, "rb").read() == b"old" and _no_temp_files(tmp_path)
    element = matsplice._struct_element
    with monkeypatch.context() as m:
        m.setattr(matsplice, "_struct_element", lambda head, fields: element(
            head, [(f, _Writer().matrix(None) if f == "callback" else raw)
                   for f, raw in fields]))
        with pytest.raises(MatFileError, match="holds 1 function handles or objects, not 2"):
            replace_struct_fields(src, dst, "myscreen", {"volnum": 2.0})
    assert open(dst, "rb").read() == b"old" and _no_temp_files(tmp_path)
    replace_struct_fields(src, dst, "myscreen", {"volnum": 2.0})    # (and without the faults)
    assert loadmat(dst)["myscreen"].volnum == 2.0


def test_truncated_file(tmp_path):
    p = write_mat(tmp_path / "s.mat", [_myscreen(), _opaque()])
    raw = open(p, "rb").read()
    with open(p, "wb") as fh:
        fh.write(raw[:-16])
    with pytest.raises(MatFileError, match="truncated MAT file"):
        replace_struct_fields(p, str(tmp_path / "d.mat"), "myscreen", {"volnum": 1.0})


# ==============================================================================================
# copies of real files (read only: the copies are made in tmp_path)
# ==============================================================================================
def _rewrap_compressed(src, dst):
    """The file with every top-level element in a miCOMPRESSED element, as MATLAB's default
    (-v7) save writes them (mgl saves its stimfiles uncompressed)."""
    buf, r, els = _elements(src)
    out = bytearray(buf[:128])
    for start, nxt, _md, _name in els:
        z = zlib.compress(bytes(buf[start:nxt]), 1)
        out += struct.pack("<II", miCOMPRESSED, len(z)) + z
    with open(dst, "wb") as fh:
        fh.write(bytes(out))


def test_real_stimfile_compressed(er_session_dir, tmp_path):
    """The 7T event-related session's stimfile 17 (Etc/*_stim17.mat) re-wrapped compressed: its
    myscreen's events and volnum replaced, the eight function handles and objects of
    myscreen.eyetracker kept, the other variables' elements byte for byte, the new myscreen
    compressed again."""
    plain = str(tmp_path / "plain.mat")
    shutil.copyfile(_example_data.find_one(os.path.join(er_session_dir, "Etc"), "*_stim17.mat"),
                    plain)
    comp = str(tmp_path / "comp.mat")
    _rewrap_compressed(plain, comp)
    before = loadmat(comp)
    ev = before["myscreen"].events
    n = int(np.ravel(ev.n)[0])
    cut = MatStruct({k: (np.asarray(val)[:, :n - 1] if np.size(val) == np.size(ev.tracenum) else
                         val) for k, val in ev.items()})
    cut.n = float(n - 1)
    dst = str(tmp_path / "dst.mat")
    out = replace_struct_fields(comp, dst, "myscreen", {"events": cut, "volnum": 167.0})
    assert out["compressed"] and out["replaced"] == ["volnum", "events"]   # (the file's order)
    v, info = loadmat(dst, return_info=True)
    assert info["n_opaque"] == 8 and v["myscreen"].volnum == 167.0
    assert int(np.ravel(v["myscreen"].events.n)[0]) == n - 1
    b0, _, e0 = _elements(comp)
    b1, _, e1 = _elements(dst)
    assert [el[3] for el in e0] == [el[3] for el in e1]
    for x, y in zip(e0, e1):
        assert y[2] == miCOMPRESSED
        if x[3] != "myscreen":
            assert b0[x[0]:x[1]] == b1[y[0]:y[1]], x[3]


def test_real_flat_base_with_an_mcos_object(session_dir, tmp_path):
    """The example session's left Rad45 flat base (Anatomy/*_left_WM_Flat_77_44_114_Rad45.mat: one
    variable, 'base', compressed, whose field 'h' is a graphics handle -- an MCOS object, stored in
    the subsystem data at the file's end): renaming the base keeps the object's subsystem element
    byte for byte and points the header at its new place."""
    anat, pattern = os.path.join(session_dir, "Anatomy"), "*_left_WM_Flat_77_44_114_Rad45.mat"
    if not glob.glob(os.path.join(glob.escape(anat), pattern)):
        pytest.skip("the example session's flat base is not there")
    src = _example_data.find_one(anat, pattern)
    copy = str(tmp_path / "flat.mat")
    shutil.copyfile(src, copy)
    dst = str(tmp_path / "out.mat")
    out = replace_struct_fields(copy, dst, "base", {"name": "renamed"})
    assert out == {"replaced": ["name"], "added": [], "compressed": True}
    b0, r0, e0 = _elements(copy)
    b1, r1, e1 = _elements(dst)
    assert [el[3] for el in e1] == ["base", None]
    assert r0.subsys_offset() == e0[1][0] and r1.subsys_offset() == e1[1][0]
    assert b0[e0[1][0]:e0[1][1]] == b1[e1[1][0]:e1[1][1]]
    v, info = loadmat(dst, return_info=True)
    assert info["n_opaque"] == 1 and v["base"].name == "renamed"
    assert isinstance(v["base"].h, MatOpaque) and "Image" in v["base"].h.classname
