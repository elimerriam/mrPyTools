"""Replay of validation/phase1_steps.txt and comparison with MATLAB's reference_phase1.mat.

Used by tests/test_phase1_reference.py. The token grammar must match parseTokens in
validation/phase1_check.m.
"""

from __future__ import annotations

import os
import re

import numpy as np

from mrpytools.io.matfile import MatStruct, MatStructArray, is_empty

VALIDATION_DIR = os.path.join(os.path.dirname(__file__), "..", "validation")
ERROR_PREFIX = "__ERROR__: "


# ---------------------------------------------------------------------------- parsing
def parse_tokens(line: str) -> list:
    """Split a line into values: "quoted" -> str, [] -> None, [a,b] -> 1xN float array,
    numbers -> float, other words -> str."""
    out = []
    for tok in re.findall(r'"[^"]*"|\S+', line):
        if tok.startswith('"'):
            out.append(tok[1:-1])
        elif tok == "[]":
            out.append(None)
        elif tok.startswith("["):
            out.append(np.array([[float(x) for x in tok[1:-1].split(",") if x]]))
        else:
            try:
                out.append(float(tok))
            except ValueError:
                out.append(tok)
    return out


def _lines(name):
    with open(os.path.join(VALIDATION_DIR, name)) as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip() if not raw.lstrip().startswith("#") else ""
            if line:
                yield line


def load_probes():
    return [parse_tokens(line) for line in _lines("phase1_probes.txt")]


def load_steps():
    return [parse_tokens(line) for line in _lines("phase1_steps.txt")]


def probe_label(p) -> str:
    return " ".join(str(x if not isinstance(x, float) or not x.is_integer() else int(x)) for x in p)


# ---------------------------------------------------------------------------- replay
def _get(v, param, args):
    from mrpytools.core.view import view_get
    try:
        return view_get(v, param, *args)
    except Exception as e:      # MATLAB errors are recorded as ERROR strings too
        return ERROR_PREFIX + f"{type(e).__name__}: {e}"


def replay(v):
    """Run the steps on view ``v``. Returns (dumps, gets, step_errors): dumps = {label: [values
    per probe]}, gets = {label: value}, step_errors = {step number (1-based): message} for
    set/loadAnat steps that raised (MATLAB records the same)."""
    from mrpytools.core.view import view_set
    from mrpytools.io.anat import load_anat
    probes = load_probes()
    dumps, gets, step_errors = {}, {}, {}
    for n, step in enumerate(load_steps(), start=1):
        kind = step[0]
        if kind == "dump":
            dumps[step[1]] = [_get(v, p[0], p[1:]) for p in probes]
        elif kind == "get":
            gets[step[1]] = _get(v, step[2], step[3:])
        elif kind in ("set", "loadAnat"):
            try:
                if kind == "set":
                    view_set(v, step[1], step[2] if len(step) > 2 else None, *step[3:])
                else:
                    load_anat(v, step[1], step[2] if len(step) > 2 else None)
            except Exception as e:
                step_errors[n] = f"{type(e).__name__}: {e}"
        else:
            raise ValueError(f"unknown step {kind}")
    return dumps, gets, step_errors


# ---------------------------------------------------------------------------- comparison
def _norm_str(s: str, homes) -> str:
    for h in homes:
        if h:
            s = s.replace(h.rstrip("/"), "<home>")
    return s


def _seq(x):
    """MATLAB cell / Python list -> list (None if not a sequence of objects)."""
    if isinstance(x, (list, tuple)):
        return list(x)
    if isinstance(x, np.ndarray) and x.dtype == object:
        return list(x.ravel(order="F"))
    if isinstance(x, MatStructArray):
        return list(x)
    return None


def compare(matlab, python, homes, path="", tol=1e-9, out=None):
    """Append human-readable differences between a MATLAB value (as loaded from the .mat
    file) and a Python value to ``out``; returns ``out``."""
    out = [] if out is None else out
    m, p = matlab, python
    if isinstance(m, str) and m.startswith(ERROR_PREFIX):
        if not (isinstance(p, str) and p.startswith(ERROR_PREFIX)):
            out.append(f"{path}: MATLAB errored ({m[len(ERROR_PREFIX):][:120]}), Python returned {_short(p)}")
        return out
    if isinstance(p, str) and p.startswith(ERROR_PREFIX):
        out.append(f"{path}: Python errored ({p[len(ERROR_PREFIX):][:120]}), MATLAB returned {_short(m)}")
        return out
    if is_empty(m) and is_empty(p):
        return out
    if isinstance(m, str) or isinstance(p, str):
        if not (isinstance(m, str) and isinstance(p, str)) or _norm_str(m, homes) != _norm_str(p, homes):
            out.append(f"{path}: MATLAB {_short(m)} vs Python {_short(p)}")
        return out
    if isinstance(m, MatStruct) or isinstance(p, MatStruct):
        if not (isinstance(m, MatStruct) and isinstance(p, MatStruct)):
            out.append(f"{path}: MATLAB {_short(m)} vs Python {_short(p)}")
            return out
        km, kp = set(m.keys()), set(p.keys())
        if km != kp:
            out.append(f"{path}: fields only in MATLAB {sorted(km - kp)}, only in Python {sorted(kp - km)}")
        for k in sorted(km & kp):
            compare(m[k], p[k], homes, f"{path}.{k}", tol, out)
        return out
    sm, sp = _seq(m), _seq(p)
    if sm is not None or sp is not None:
        if sm is None:
            sm = [m]
        if sp is None:
            sp = [p]
        if len(sm) != len(sp):
            out.append(f"{path}: {len(sm)} elements in MATLAB vs {len(sp)} in Python "
                       f"({_short(m)} vs {_short(p)})")
            return out
        for i, (a, b) in enumerate(zip(sm, sp)):
            compare(a, b, homes, f"{path}{{{i + 1}}}", tol, out)
        return out
    try:
        a = np.asarray(m, dtype=complex if np.iscomplexobj(m) or np.iscomplexobj(p) else float)
        b = np.asarray(p, dtype=a.dtype)
    except (TypeError, ValueError):
        if m != p:
            out.append(f"{path}: MATLAB {_short(m)} vs Python {_short(p)}")
        return out
    if a.size != b.size:
        out.append(f"{path}: size {a.shape} in MATLAB vs {b.shape} in Python ({_short(m)} vs {_short(p)})")
        return out
    if isinstance(p, np.ndarray) and p.ndim == 2 and a.ndim == 2 and a.shape != b.shape:
        out.append(f"{path}: shape {a.shape} in MATLAB vs {b.shape} in Python")
    if not np.allclose(a.ravel(order="F"), b.ravel(order="F"), atol=tol, rtol=tol, equal_nan=True):
        out.append(f"{path}: MATLAB {_short(m)} vs Python {_short(p)}")
    return out


def _short(x, n=100) -> str:
    if isinstance(x, np.ndarray):
        if x.size <= 12:
            return np.array2string(x, precision=6, separator=",").replace("\n", "")[:n]
        return f"<{x.dtype} {x.shape}>"
    return repr(x)[:n]
