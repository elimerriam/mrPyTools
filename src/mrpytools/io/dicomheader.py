"""readdicomheader (mrUtilities/File/Dicom/readdicomheader.m): the text dump of a DICOM header
that viewGet 'dicom' reads when a scan has no dicomInfo auxParam -- a ``<tseries name>-header.txt``
file beside the time series, as AFNI's ``dicom_hdr`` prints a header, one element per line::

    0018 0080        4 [1014    ] //            ACQ Repetition Time//1500

(group, element, length, [offset], then ``//<group name> <element name>//<value>``). Every line
whose first four characters read as a number and whose group and element tokens do too becomes a
field ``retval.<group name>.<element name>``: the words of the name joined by '_', the
characters ``!@#$%^&*()+~`'/`` turned into '_'. A value holding a backslash or that is not one
number stays text; one number is stored as MATLAB's eval of ``sprintf('%i')`` -- a whole number
exactly, one with a single decimal through ``%i``'s '%e' (7 significant digits), any other
through '%f' (6 decimals).

Numbers only (no pydicom, no MATLAB). What it does differently from MATLAB by default, each fixed
on purpose (``matlab=True`` reads as MATLAB does; docs/differences.md, "File and Edit menu
items"):

* a value is a number only when it is written as numbers -- MATLAB's str2num *evaluates* it, so
  '1-2' became -1, '1/2' 0.5 and 'pi' 3.1416 (``matlab=True`` uses core/mlrutil.py's str2num,
  which evaluates as MATLAB does);
* the value runs to the end of its line -- MATLAB drops the line's last character
  (``length(line)-1``, the newline), so the last value of a file that does not end with a
  newline lost its last digit (1500 read 150), and in a CRLF file every text value ends in
  '\\r', on which MATLAB's eval fails (a carriage return ends its line inside the quotes:
  'Character vector is not terminated properly', filemenu_check.m on 2026-11-30): MATLAB reads
  no CRLF dump that has a text value (numbers read, str2num takes the '\\r' as a blank);
* a name MATLAB cannot make a field of -- a character left over that a MATLAB name may not hold
  ('-', '.', ...), a name not starting with a letter -- has those characters turned into '_' and
  an 'x' in front (matlab.lang.makeValidName's rule); a text value holding a quote is kept as it
  is. MATLAB's eval fails on all of these, and with it viewGet 'dicom' and Dicom Info
  (``matlab=True`` raises MatlabError there, and for the '\\r' of a CRLF text value);
* a file with no line read gives an empty struct (MATLAB: an error, its output never set;
  ``matlab=True`` raises MatlabError).
"""

from __future__ import annotations

import os
import re

import numpy as np

from ..io.matfile import MatStruct

__all__ = ["read_dicom_header", "strtok", "WHITESPACE", "literal_str2num", "printed_value"]

#: strtok's default delimiters: char(9:13) and the space
WHITESPACE = "\t\n\v\f\r "
#: the characters readdicomheader.m:61 turns into '_' ('' in its string is one quote)
_NONALPHA = "!@#$%^&*()+~`'/"
# one number as MATLAB writes one: digits, a decimal point, an exponent; Inf and NaN
_LITERAL = re.compile(r"[+-]?(?:(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|Inf|inf|NaN|nan)")
_SEPARATORS = re.compile(r"[\s,;]+")
_VALID_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


def strtok(text: str, delimiters: str = WHITESPACE):
    """MATLAB ``[token, remain] = strtok(str)``: the first token after leading delimiters, and
    the rest from the delimiter that ends it; ('', '') when there is none."""
    n = len(text)
    i = 0
    while i < n and text[i] in delimiters:
        i += 1
    if i >= n:
        return "", ""
    j = i
    while j < n and text[j] not in delimiters:
        j += 1
    return text[i:j], text[j:]


def literal_str2num(text):
    """``str2num`` restricted to text written as numbers: the numbers of a list separated by
    blanks, commas or semicolons (a float for one, a list for several), or None (MATLAB's []).
    Unlike MATLAB's str2num it evaluates nothing: '1-2', '1/2', 'pi' are not numbers here."""
    if not isinstance(text, str):
        return None
    tokens = [t for t in _SEPARATORS.split(text.strip(WHITESPACE)) if t != ""]
    if not tokens or not all(_LITERAL.fullmatch(t) for t in tokens):
        return None
    values = [float(t) for t in tokens]
    return values[0] if len(values) == 1 else values


def _matlab_str2num(text):
    from ..core.mlrutil import str2num
    return str2num(text)


def printed_value(x: float) -> float:
    """What readdicomheader.m:63-73 stores for the number ``x``: ``eval(sprintf('...=%i;', x))``
    when ``floor(x*10)/10 == x`` -- the whole number itself, or for a number with one decimal
    MATLAB's '%e' (its '%i' of a non-integer), 7 significant digits -- else ``sprintf('%f')``,
    6 decimals (1e-7 reads 0)."""
    x = float(x)
    if np.isnan(x) or np.isinf(x):
        return x                                    # 'NaN' (%f), 'Inf' / '-Inf' (%i)
    with np.errstate(over="ignore"):
        one_decimal = bool(np.floor(x * 10.0) / 10.0 == x)
    if one_decimal:
        if x == np.floor(x):
            return x + 0.0                          # (%i of -0 is '0')
        return float("%e" % x)
    return float("%f" % x)


def _field_name(name: str, matlab: bool, line_num: int) -> str:
    """A field name MATLAB's eval accepts: ``name`` itself, or -- MATLAB fails there -- with the
    characters a MATLAB name may not hold turned into '_' and an 'x' in front of a name that does
    not start with a letter (``matlab=True``: MatlabError, as MATLAB's eval)."""
    if _VALID_NAME.fullmatch(name):
        return name
    if matlab:
        from ..core.viewget_analysis import MatlabError
        raise MatlabError(f"(readdicomheader) line {line_num}: '{name}' is not a valid field name "
                          "(MATLAB's eval fails)")
    fixed = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not re.match(r"[A-Za-z]", fixed):
        fixed = "x" + fixed
    return fixed


def _text_value(valstr: str, matlab: bool, line_num: int) -> str:
    """A text value as MATLAB's ``eval('...=''<valstr>'';')`` leaves it. A quote in it: MATLAB's
    literal ends there -- two quotes in a row are one quote, anything else fails (``matlab=True``:
    MatlabError); a carriage return (a CRLF file's line end, which MATLAB keeps) ends the line
    inside the literal, which fails too; kept as it is otherwise."""
    if not matlab:
        return valstr
    if "\r" in valstr:
        from ..core.viewget_analysis import MatlabError
        raise MatlabError(f"(readdicomheader) line {line_num}: the value {valstr!r} holds a "
                          "carriage return (MATLAB's eval fails: Character vector is not "
                          "terminated properly)")
    if "'" not in valstr:
        return valstr
    if re.fullmatch(r"(?:[^']|'')*", valstr):
        return valstr.replace("''", "'")
    from ..core.viewget_analysis import MatlabError
    raise MatlabError(f"(readdicomheader) line {line_num}: the value {valstr!r} holds a quote "
                      "(MATLAB's eval fails)")


def _lines(data: str, matlab: bool):
    """fgets' lines, each with its newline (the last one without, when the file does not end with
    one)."""
    lines = data.split("\n")
    out = [ln + "\n" for ln in lines[:-1]]
    if lines[-1] != "":
        out.append(lines[-1])
    return out


def _value_part(line: str, start: int, matlab: bool) -> str:
    """``line(idloc(2)+2 : length(line)-1)``: MATLAB drops the line's last character; by
    default only a line end ('\\n', '\\r\\n') is dropped."""
    if matlab:
        return line[start:len(line) - 1]
    end = len(line)
    if line.endswith("\n"):
        end -= 1
        if end > start and line[end - 1] == "\r":
            end -= 1
    return line[start:end]


def read_dicom_header(filename, *, matlab: bool = False):
    """``retval = readdicomheader(filename)``: the header dump in ``filename`` as a MatStruct of
    group structs (``retval.ACQ.Repetition_Time``, ...), field order as the lines first name
    them (a name read again is overwritten in place). A missing file: MATLAB's message
    ('UHOH: Could not find file ...', through ``mlr.disp``) and None. ``matlab=True`` reads as
    MATLAB does (module docstring)."""
    from ..core.mlr import mlr
    filename = os.fspath(filename)
    if not os.path.isfile(filename):
        mlr.disp(f"UHOH: Could not find file {filename}")
        return None
    with open(filename, "rb") as f:
        data = f.read().decode("utf-8", errors="replace")
    str2num = _matlab_str2num if matlab else literal_str2num
    retval = MatStruct()
    for line_num, line in enumerate(_lines(data, matlab), start=1):
        # ignore everything that does not start with a number
        if not (len(line) > 4 and _nonempty(str2num(line[:4]))):
            continue
        group, line = strtok(line)
        element, line = strtok(line)
        _length, line = strtok(line)
        if not (_nonempty(str2num(group)) and _nonempty(str2num(element))):
            continue
        first = line.find("//")
        second = line.find("//", first + 1) if first >= 0 else -1   # (strfind: overlapping)
        if second < 0:
            continue
        idstr = line[first + 2:second]
        valstr = _value_part(line, second + 2, matlab)
        groupname, idstr = strtok(idstr)
        idname = ""
        while idstr != "":
            idtok, idstr = strtok(idstr)
            idname = f"{idname}_{idtok}"
        if groupname == "" or len(idname) <= 1:
            continue
        idname = idname[1:]                                  # remove the initial underscore
        for ch in _NONALPHA:                                 # remove punctuation
            idname = idname.replace(ch, "_")
        groupname = _field_name(groupname, matlab, line_num)
        idname = _field_name(idname, matlab, line_num)
        num = None if "\\" in valstr else str2num(valstr)
        if num is None or np.size(num) != 1:
            value = _text_value(valstr, matlab, line_num)
        else:
            value = printed_value(float(np.ravel(np.asarray(num, dtype=float))[0]))
        if groupname not in retval or not isinstance(retval[groupname], MatStruct):
            retval[groupname] = MatStruct()
        retval[groupname][idname] = value
    if matlab and not retval.keys():
        from ..core.viewget_analysis import MatlabError
        raise MatlabError("(readdicomheader) no line read: its output retval is never set "
                          "(MATLAB's caller fails)")
    return retval


def _nonempty(x) -> bool:
    """``~isempty(str2num(...))``."""
    return x is not None and np.size(x) > 0
