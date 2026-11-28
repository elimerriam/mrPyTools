"""Tests for core/paramsinfo.py (paramsInfo parsing and value text <-> value)."""

import numpy as np

from mrpytools.core.paramsinfo import defaults_of, format_value, parse_numbers, parse_params_info, parse_value


def test_kinds_from_defaults():
    info = [["a", 3], ["b", 0.5], ["c", "text"], ["d", True], ["e", ["x", "y"]], ["f", np.array([[1.0, 2.0]])],
            ["g", 0, "type=checkbox"], ["h", ["u", "v"], "type=popupmenu"], ["i", "txt", "type=statictext"]]
    k = {p.name: p.kind for p in parse_params_info(info)}
    assert k == {"a": "numeric", "b": "numeric", "c": "string", "d": "checkbox", "e": "popupmenu", "f": "array",
                 "g": "checkbox", "h": "popupmenu", "i": "statictext"}
    d = defaults_of(parse_params_info(info))
    assert d["e"] == "x" and d["g"] == 0 and d["d"] == 1 and d["a"] == 3 and "i" not in d


def test_options_and_key_value_pairs():
    cb = lambda *a: None
    ps = parse_params_info([
        ["shift", 0, "incdec=[-16 16]", "minmax=[-100 100]", "round=1", "shift the colormap"],
        ["go", 0, "type=pushbutton", "callback", cb, "callbackArg", 7, "buttonString=Do it", "passParams=1",
         "Press to do it"],
        ["dep", 1.5, "contingent=flag", "visible=0", "editable=0"],
        ["t", "x", ("type", "string"), {"minmax": "[1 2]"}]])
    s, g, dep, t = ps
    assert s.incdec == (-16.0, 16.0) and s.minmax == (-100.0, 100.0) and s.round and s.description == "shift the colormap"
    assert g.kind == "pushbutton" and g.callback is cb and g.callback_arg == 7 and g.button_string == "Do it"
    assert g.pass_params and g.description == "Press to do it"
    assert dep.contingent == "flag" and not dep.visible and not dep.editable
    assert t.minmax == (1.0, 2.0)


def test_numbers_and_values():
    assert parse_numbers("[1 -2.5, 3e2]") == [1.0, -2.5, 300.0] and parse_numbers("abc") == []
    num = parse_params_info([["n", 1.0, "minmax=[0 10]", "round=1"]])[0]
    assert parse_value(num, "7.6", 1.0) == 8.0 and parse_value(num, "99", 1.0) == 10.0 and parse_value(num, "x", 4.0) == 4.0
    arr = parse_params_info([["r", np.array([[0.0, 1.0]])]])[0]
    out = parse_value(arr, "[0.25 2]", np.array([[0.0, 1.0]]))
    np.testing.assert_array_equal(out, [[0.25, 2.0]])
    np.testing.assert_array_equal(parse_value(arr, "[1 2 3]", np.array([[0.0, 1.0]])), [[0.0, 1.0]])   # wrong length
    assert format_value(num, 3.0) == "3" and format_value(num, 0.1234567) == "0.123457"
    assert format_value(arr, np.array([[0.0, 0.5]])) == "[0 0.5]"
    s = parse_params_info([["s", "a"]])[0]
    assert parse_value(s, "hello", "a") == "hello" and format_value(s, "hello") == "hello"


# ------------------------------------------------------------------------------------------------
# the kinds and options GLM_v2's dialogs need (2026-11-28)
# ------------------------------------------------------------------------------------------------
from mrpytools.core import paramsinfo as P
from mrpytools.io.matfile import MatOpaque, MatStruct


def test_new_kinds_and_options():
    """'type=stringarray' (a cell of strings), arrays of any shape, an empty array as MATLAB's
    '' (a string field), a cell of numbers as a popupmenu that answers numbers, a cell of cells
    switched by its control (allValues), 'enable=0', 'incdecType=plusMinus', 'contingentNot'."""
    ps = parse_params_info([
        ["EVnames", ["a", "b"], "type=stringarray", "names"],
        ["contrasts", np.eye(2, 3), "incdec=[-1 1]", "incdecType=plusMinus"],
        ["none", np.zeros((0, 3))],
        ["taskNum", np.array([2.0, 1.0], dtype=object), "the task"],
        ["phaseNum", np.array([np.array([1.0], dtype=object), np.array([1.0, 2.0], dtype=object)],
                              dtype=object), "contingent=taskNum"],
        ["TFCE", 0, "enable=0", "type=checkbox"],
        ["other", 1.0, "contingentNot=TFCE"],
        ["empty", [], "type=stringArray"]])
    k = {p.name: p for p in ps}
    assert k["EVnames"].kind == "stringarray" and k["EVnames"].default == ["a", "b"]
    assert k["contrasts"].kind == "array" and k["contrasts"].incdec_type == "plusMinus"
    assert k["none"].kind == "string" and k["none"].default == ""
    assert k["taskNum"].kind == "popupmenu" and k["taskNum"].options == ["2", "1"]
    assert k["taskNum"].popup_numeric
    assert k["phaseNum"].all_values == [["1"], ["1", "2"]] and k["phaseNum"].options == ["1"]
    assert not k["TFCE"].enable and k["other"].contingent == "TFCE" and k["other"].contingent_not
    assert k["empty"].kind == "stringarray" and k["empty"].default == []
    d = defaults_of(ps)
    assert d["EVnames"] == ["a", "b"] and d["taskNum"] == "2" and d["phaseNum"] == "1"
    assert d["empty"] == []
    np.testing.assert_array_equal(d["contrasts"], np.eye(2, 3))


def test_fields_as_mrparamsdialog_reads_and_steps_them():
    """thisNum2str; a field's number read with mrStr2num, rounded, and the old value back when it
    leaves minmax (MATLAB does not clamp); the buttons step from the number shown; enableArrows."""
    assert P.this_num2str(3.0) == "3" and P.this_num2str(0.05) == "0.050000"
    assert P.this_num2str(float("nan")) == "NaN" and P.this_num2str(-np.inf) == "-Inf"
    assert P.number_text(0.75) == "0.75" and P.number_text(2.0) == "2"
    p = parse_params_info([["c", np.zeros((2, 2)), "minmax=[-1 1]", "round=1", "incdec=[-1 1]"]])[0]
    assert P.parse_field(p, "0.6", 0.0) == 1.0              # rounded
    assert P.parse_field(p, "3", 0.0) == 0.0                # outside minmax: previous
    assert P.parse_field(p, "x", -1.0) == -1.0 and P.parse_field(p, "1 2", 0.0) == 0.0
    assert P.step_field(p, "0", 1, 0.0) == 1.0 and P.step_field(p, "1", 1, 1.0) == 1.0
    assert P.arrows_enabled(p, 1.0) == (True, False) and P.arrows_enabled(p, -1.0) == (False, True)
    free = parse_params_info([["n", 1.0, "incdec=[-1 1]"]])[0]
    assert P.arrows_enabled(free, 1e9) == (True, True)


def test_enabled_fields_and_contingent_popups():
    """A field contingent on another is disabled while that one is 0 -- only a 0: a popup of words
    never disables (buttonHandler); 'enable=0' always is; a contingent popup shows the list of
    its control's value."""
    ps = parse_params_info([
        ["flag", 0, "type=checkbox"], ["dep", 2.0, "contingent=flag"],
        ["notDep", 2.0, "contingentNot=flag"], ["word", ["a", "b"]], ["byWord", 1.0, "contingent=word"],
        ["off", 1.0, "enable=0"],
        ["taskNum", np.array([1.0, 2.0], dtype=object)],
        ["phaseNum", np.array([np.array(["x"], dtype=object), np.array(["y", "z"], dtype=object)],
                              dtype=object), "contingent=taskNum"]])
    on = P.enabled_fields(ps, defaults_of(ps))
    assert not on["dep"] and on["notDep"] and on["byWord"] and not on["off"] and on["flag"]
    on = P.enabled_fields(ps, {**defaults_of(ps), "flag": 1})
    assert on["dep"] and not on["notDep"]
    phase = [p for p in ps if p.name == "phaseNum"][0]
    assert P.popup_options(phase, {"taskNum": "1"}) == ["x"]
    assert P.popup_options(phase, {"taskNum": "2"}) == ["y", "z"]
    assert P.popup_options(phase, {"taskNum": "7"}) == ["x"]


def test_mr_params_parse_keeps_matlabs_quirks():
    """Names through fixBadChars; a single word followed by a value is a key/value pair; logical
    defaults become numbers; a numeric default is put inside minmax in ``vars`` only; a numeric
    entry contingent on another keeps its value as num2str's text; popuptype."""
    vars_, info = P.mr_params_parse([
        ["a b", True, "type=checkbox"],
        ["n", 12.0, "minmax=[0 10]", "a description with spaces"],
        ["c", 0.123456789, "contingent=a_b"],
        ["t", np.array([1.0, 2.0], dtype=object)],
        ["s", ["u", "v"], "passValue", 1],
        ["e", None]])
    assert [v[0] for v in vars_] == ["a_b", "n", "c", "t", "s", "e"]
    assert vars_[0][1] == 1.0 and info[0]["type"] == "checkbox"
    assert vars_[1][1] == 10.0 and info[1]["value"] == 12.0          # (clamped in vars only)
    assert info[1]["minmax"].tolist() == [[0.0, 10.0]] and info[1]["description"] == \
        "a description with spaces"
    assert info[2]["value"] == "0.12346" and info[2]["contingentOn"] == 0
    assert info[0]["controls"] == [2]
    assert info[3]["popuptype"] == "numeric" and info[4]["popuptype"] == "string"
    assert info[4]["passValue"] == 1 and info[5]["type"] == "string" and vars_[5][1] == ""


def test_mr_params_default_is_matlabs():
    """mrParamsDefault: a popupmenu's first entry (a number for a cell of numbers), [] for an entry
    contingent on one whose default is 0, static text and push buttons their values, numbers for
    numeric types (num2str's text read back for a contingent one), and paramInfo = the
    paramsInfo with the callbacks as function handles."""
    cb = lambda *a: None  # noqa: E731
    info = [["scan", "1: x", "type=statictext"],
            ["model", ["b", "a"], "type=popupmenu"],
            ["task", np.array([2.0, 1.0], dtype=object)],
            ["on", 0, "type=checkbox"], ["area", 20.0, "contingent=on"],
            ["on2", 1, "type=checkbox"], ["area2", 0.123456789, "contingent=on2"],
            ["names", ["p", "q"], "type=stringarray"],
            ["m", np.eye(2)], ["dur", None, "type=numeric"],
            ["go", 0, "type=pushbutton", "callback", cb, "passParams=1"],
            ["pre", "", "callback", cb]]
    p = P.mr_params_default(info)
    assert list(p.keys()) == ["scan", "model", "task", "on", "area", "on2", "area2", "names", "m",
                              "dur", "go", "pre", "paramInfo"]
    assert p.scan == "1: x" and p.model == "b" and p.task == 2.0 and p.on == 0.0
    assert p.area is None and p.area2 == 0.12346 and p.names == ["p", "q"] and p.dur is None
    np.testing.assert_array_equal(p.m, np.eye(2))
    assert p.go == 0.0 and p.pre == ""
    stored = p.paramInfo
    assert isinstance(stored[10][4], MatOpaque) and stored[10][4].mxclass == "function_handle"
    assert isinstance(stored[11][3], MatOpaque) and stored[0] == ["scan", "1: x", "type=statictext"]


def test_mr_params_get_is_what_matlabs_dialog_returns():
    """mrParamsGet from the dialog's values: [] for disabled fields (contingent off, enable=0),
    numbers read back from the text MATLAB shows (6 decimals), a string array's empty fields
    dropped (trailing ones shorten it, an inner one leaves []), numeric popups as numbers,
    checkboxes 0/1, static text, paramInfo = the parsed entries."""
    info = [["scan", "s", "type=statictext"],
            ["flag", 0, "type=checkbox"], ["dep", 2.0, "contingent=flag"],
            ["x", 0.123456789], ["m", np.array([[0.5, 1.0 / 3.0]])],
            ["names", ["a", "b", "c"], "type=stringarray"],
            ["task", np.array([1.0, 2.0], dtype=object)],
            ["TFCE", 0, "type=checkbox", "enable=0"], ["empty", None, "type=numeric"]]
    vals = defaults_of(parse_params_info(info))
    p = P.mr_params_get(info, vals)
    assert p.scan == "s" and p.flag == 0.0 and p.dep is None and p.x == 0.123457
    np.testing.assert_array_equal(p.m, [[0.5, 0.333333]])
    assert p.names == ["a", "b", "c"] and p.task == 1.0 and p.TFCE is None and p.empty is None
    p = P.mr_params_get(info, {**vals, "flag": 1, "names": ["a", "b", ""], "task": "2"})
    assert p.dep == 2.0 and p.names == ["a", "b"] and p.task == 2.0
    assert P.mr_params_get(info, {**vals, "names": ["a", "", "c"]}).names == ["a", None, "c"]
    assert P.mr_params_get(info, {**vals, "names": ["", "", ""]}).names is None
    assert P.mr_params_get(info, vals, get_unenabled=True).dep == 2.0
    assert [e[0] for e in p.paramInfo] == [e[0] for e in info]


def test_mr_params_copy_fields_and_remove_field():
    """mrParamsCopyFields copies the fields that have a paramInfo entry (or the named ones), with
    their entries (replacing one of the same name, else appended) into a copy; a struct without
    paramInfo warns; mrParamsRemoveField removes field and entry. MATLAB quirks: the named fields'
    positions among fieldnames(params1) index its paramInfo; an existing but empty paramInfo
    makes MATLAB fail (foundParam never set)."""
    import pytest
    p1 = P.mr_params_default([["a", 1.0], ["b", "x"], ["c", 3.0]])
    p2 = MatStruct(z=0.0)
    out = P.mr_params_copy_fields(p1, p2)
    assert list(out.keys()) == ["z", "paramInfo", "a", "b", "c"] and "paramInfo" not in p2
    assert [e[0] for e in out.paramInfo] == ["a", "b", "c"]
    p3 = P.mr_params_default([["b", "y", "another description"]])
    out2 = P.mr_params_copy_fields(p3, out)
    assert out2.b == "y" and [e[0] for e in out2.paramInfo] == ["a", "b", "c"]
    assert out2.paramInfo[1][2] == "another description" and out.b == "x"
    some = P.mr_params_copy_fields(p1, MatStruct(), ["c", "a"])
    assert list(some.keys()) == ["paramInfo", "c", "a"] and [e[0] for e in some.paramInfo] == ["c", "a"]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert P.mr_params_copy_fields(MatStruct(a=1.0), p2) is p2
    with pytest.raises(NameError):
        P.mr_params_copy_fields(p1, MatStruct(paramInfo=[]))
    r = P.mr_params_remove_field(out, "b")
    assert "b" not in r and [e[0] for e in r.paramInfo] == ["a", "c"] and "b" in out
    with pytest.raises(KeyError):
        P.mr_params_remove_field(out, "nope")


def test_params_with_paraminfo_can_be_saved(tmp_path):
    """A params struct with its paramInfo -- callbacks stored as function handles -- writes to a
    MAT file and reads back (the handles as [] , as MATLAB reads a handle it cannot resolve
    differently, but the struct is complete)."""
    from mrpytools.io import matfile
    p = P.mr_params_default([["a", 1.0, "callback", lambda v: None], ["names", ["x", "y"],
                                                                       "type=stringarray"]])
    path = tmp_path / "p.mat"
    matfile.savemat(str(path), {"p": p})
    back = matfile.loadmat(str(path))["p"]
    assert back.a == 1.0 and list(back.names.ravel()) == ["x", "y"]
    assert back.paramInfo.shape == (1, 2)


def test_dialog_end_notes():
    """How the last dialog ended: OK, Cancel, or the window's close button."""
    P.reset_dialog_end()
    assert P.last_dialog_end() is None
    P.note_dialog_end(P.DIALOG_CLOSED)
    assert P.last_dialog_end() == "window"
    P.reset_dialog_end()
    assert P.last_dialog_end() is None
