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
