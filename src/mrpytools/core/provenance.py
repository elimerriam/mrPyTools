"""Records of how an analysis was computed: mrPyTools' own fields in an analysis' files, which
MATLAB carries along or drops but never reads.

This module is the home of such records. Today it holds one:

* **the provenance record** (:data:`PROVENANCE_FIELD`): what made the fits of one scan of an
  analysis -- a struct of plain values only (texts, numbers, logicals; no struct-valued field):
  ``recordVersion`` (:data:`PROVENANCE_VERSION`), ``software`` ('mrPyTools'), ``version`` (the
  port's, ``mrpytools.__version__``), ``commit`` (:data:`GIT_COMMIT`: the git commit of the source
  the process imported, read once when this module is imported -- files read, no process
  started, '' where there is none) and ``matlab`` (the run's ``matlab=True``: MATLAB's
  behaviour), then the settings those fits used, resolved, each under a flat name and present only
  where it acted on them (a pRF run's: analysis/prf/signature.py RECORDED_SETTINGS, taken from the
  scan's pool.FitStatic). **Each scan's d keeps a cell of records**, ``d.mrpytoolsProvenance`` --
  one per run that fitted voxels of that scan, oldest first (:func:`records_of`,
  :func:`record_list`; :func:`join_records` adds a run's record to a scan's list,
  :func:`with_records` stores a list as the d's last field). Written by the pRF driver
  (analysis/prf/driver.py install_prf: a continued
  run appends its record to the list of the analysis it continues) and kept by saveAnalysis'
  Merge (analysis/prf/merge.py pRFMergeParams); compared by Merge and Continue, which warn where
  the settings used or ``matlab`` differ and never refuse (analysis/prf/signature.py). The
  analysis' params keep no record (the params record of 2026-12-15, recordVersion 1, is read by
  nothing and dropped by the next run: driver._analysis_params, :func:`without_provenance`).

**What MATLAB does with it** (read from mrTools' and pRFv2's code, not run): it never shows a d
through mrParamsDialog -- Edit > Analysis > Info lists the analysis' fields without d
(mrLoadRetGUI.m:1355-1356) and only which scans have one (1366-1373), and its "View analysis
parameters" shows the params (1385-1386: mrParamsDisp(a.params), mrParamsDisp's only caller in
mrTools and gru); viewGet 'd' (viewGet.m:3051-3076), defaultReconcileParams (151-157: each d
moved whole with its scan) and saveAnalysis (81-83) pass d's along whole; pRFPlot reads d's named
fields (pRFPlot.m:29-123: linearCoords, r, params, paramsInfo, stim, concatInfo, stimX, stimY);
pRFGUI's Continue copies the analysis' params and reads d{i}.linearCoords (pRFGUI.m:99, 106-111),
and pRF.m makes a new d for each scan it fits (pRF.m:147-164), without a record; pRFMergeParams.m
returns the new analysis' d (25-26) with linearCoords, params and r joined for a scan both
analyses have (97-107) and copies the old d of a scan only the old one has (88-93) -- so a MATLAB
Continue drops the record of every scan it fits (a scan without a record: fits no record
describes, as MATLAB's own) and keeps the others'. Were a record ever shown with mrParamsDisp, a
struct of plain fields shows (mrParamsDisp.m:76-90); a struct whose fields are all structs stops
it (52-92: newParamInfo never assigned) -- why no record field is a struct (the params record of
2026-12-15 had ``switches``, a struct of structs).

The GLMs' statistics record (analysis/eventrelated.py ``STATISTICS_FIELD`` 'corrected' /
'matlab' with ``STATISTICS_VERSION_FIELD``; GLM_v2's, Combine/Transform's) is older and stays
where it is for now; a new record of this kind belongs here.

:func:`read_record` reads one back -- made now or loaded from a file -- as a :class:`Provenance`
whose values compare equal across a MAT round trip (:func:`_plain`: doubles as floats, logicals
as bools, a cell or a list as a tuple of its items, NaN equal to NaN).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .. import __version__
from ..io.matfile import MatStruct

__all__ = ["PROVENANCE_FIELD", "PROVENANCE_VERSION", "SOFTWARE", "FIXED_FIELDS", "NOTE_FIELDS",
           "GIT_COMMIT", "Provenance", "port_version", "git_commit", "provenance_record",
           "is_field_name", "read_record", "record_list", "records_of", "join_records",
           "with_records", "without_records", "without_provenance", "differences", "value_text"]

#: the field of a scan's d holding its records (a cell, one per run, oldest first)
PROVENANCE_FIELD = "mrpytoolsProvenance"
#: the record's own version: 2 since 2026-12-16 (each scan's d, flat fields: recordVersion,
#: software, version, commit, matlab, then the settings used); 1 was the params record of
#: 2026-12-15 (``switches``, a struct per module)
PROVENANCE_VERSION = 2
#: what the record's ``software`` names
SOFTWARE = "mrPyTools"
#: the fields every record begins with, in this order; the settings follow them
FIXED_FIELDS = ("recordVersion", "software", "version", "commit", "matlab")
#: the fixed fields whose differences are a note, not a difference in how the fits were made
NOTE_FIELDS = ("recordVersion", "software", "version", "commit")

_SHA = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")
#: MATLAB's field names: a letter, then letters, digits or underscores, 63 characters at most
_FIELD_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,62}$")
#: the most a file of the repository's metadata is read of (HEAD, a ref, a .git file):
#: refs are one line; packed-refs is read line by line
_SMALL = 4096
#: the one NaN :func:`_plain` gives: tuples compare their items by identity first, so that
#: records holding NaN compare equal (float('nan') != float('nan'))
_NAN = float("nan")


def port_version() -> str:
    """The port's version: ``mrpytools.__version__``."""
    return str(__version__)


# ----------------------------------------------------------------------------------------------
# the git commit, from the files alone
# ----------------------------------------------------------------------------------------------
def _read_small(path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read(_SMALL).strip()


def _repository(package_dir):
    """``(git dir, common dir)`` of the repository the package's source lies in -- only where
    the package is a checkout's own: its folder's parent (a flat layout) or grandparent (the
    ``src`` layout) holds both ``.git`` and a pyproject.toml naming the project mrpytools, so
    that an installed copy inside some other repository (a venv in a project folder) records
    no commit of that repository. None when there is no such repository."""
    parent = os.path.dirname(os.path.abspath(package_dir))
    for root in (parent, os.path.dirname(parent)):
        git = os.path.join(root, ".git")
        project = os.path.join(root, "pyproject.toml")
        if not (os.path.exists(git) and os.path.isfile(project)):
            continue
        with open(project, "r", encoding="utf-8") as f:
            text = f.read(65536)
        if not re.search(r'^\s*name\s*=\s*["\']mrpytools["\']', text, re.MULTILINE):
            continue
        if os.path.isfile(git):                       # (a worktree: "gitdir: <path>")
            line = _read_small(git)
            if not line.startswith("gitdir:"):
                return None
            git = line[len("gitdir:"):].strip()
            if not os.path.isabs(git):
                git = os.path.normpath(os.path.join(root, git))
        common = git
        commondir = os.path.join(git, "commondir")
        if os.path.isfile(commondir):
            c = _read_small(commondir)
            common = c if os.path.isabs(c) else os.path.normpath(os.path.join(git, c))
        return git, common
    return None


def _ref_commit(git, common, ref) -> str:
    """The commit a ref ('refs/heads/main') names: its loose file (in the git dir, then the
    common dir), else its line in packed-refs; '' when neither has it."""
    if not ref.startswith("refs/") or ".." in ref.split("/"):
        return ""
    for base in dict.fromkeys((git, common)):
        path = os.path.join(base, *ref.split("/"))
        if os.path.isfile(path):
            sha = _read_small(path)
            return sha if _SHA.match(sha) else ""
    packed = os.path.join(common, "packed-refs")
    if os.path.isfile(packed):
        with open(packed, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) == 2 and parts[1] == ref and _SHA.match(parts[0]):
                    return parts[0]
    return ""


def _commit_at(package_dir) -> str:
    """The commit checked out in the repository of the package in ``package_dir`` (module
    docstring, :data:`GIT_COMMIT`); '' where there is none. Never raises."""
    try:
        repo = _repository(package_dir)
        if repo is None:
            return ""
        git, common = repo
        head = _read_small(os.path.join(git, "HEAD"))
        if head.startswith("ref:"):
            return _ref_commit(git, common, head[len("ref:"):].strip())
        return head if _SHA.match(head) else ""
    except Exception:  # noqa: BLE001  (OSError, UnicodeError, ...: no commit, never an error)
        return ""


#: The commit (40 hexadecimal digits) checked out in the repository the running package comes
#: from -- read from its ``.git`` files (HEAD, the ref it names, packed-refs; a worktree's
#: ``.git`` file followed), no process started --, or '' when the package is not a checkout of
#: its own (an installed copy), the files are missing or unreadable, or HEAD names nothing.
#: Read once, when this module is imported -- not at the first record: a commit made later (a
#: pull or a commit while the GUI is open) is not the code this process runs. It does not say
#: whether the checked-out files had local changes (that would need git itself).
GIT_COMMIT = _commit_at(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def git_commit() -> str:
    """:data:`GIT_COMMIT` (read when this module was imported)."""
    return GIT_COMMIT


# ----------------------------------------------------------------------------------------------
# the record
# ----------------------------------------------------------------------------------------------
def is_field_name(name) -> bool:
    """Whether ``name`` is a MATLAB field name: a letter, then letters, digits or underscores,
    63 characters at most."""
    return isinstance(name, str) and bool(_FIELD_NAME.match(name))


def _plain_setting(name, value):
    """A setting's value as a record stores it: a logical, a double or a text (ValueError for
    anything else, or a name MATLAB cannot have, or one of the fixed fields')."""
    if not is_field_name(name) or name in FIXED_FIELDS:
        raise ValueError("(provenance) %r cannot be a setting of the record: a MATLAB field name "
                         "(a letter, then letters, digits or underscores, at most 63) other "
                         "than %s" % (name, ", ".join(FIXED_FIELDS)))
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if isinstance(value, str):
        return value
    raise ValueError("(provenance) the setting %s = %r is no logical, number or text: a record "
                     "holds plain values only" % (name, value))


def provenance_record(*, matlab=False, settings=()) -> MatStruct:
    """The provenance record of a run's fits of one scan (module docstring): ``recordVersion``
    (:data:`PROVENANCE_VERSION`), ``software`` ('mrPyTools'), ``version`` (:func:`port_version`),
    ``commit`` (:data:`GIT_COMMIT`, '' when unknown), ``matlab`` (a logical), then ``settings`` --
    ``[(name, value), ...]`` (or a dict) in their order: flat MATLAB field names, each value a
    logical, a number (stored as a double) or a text (ValueError otherwise)."""
    items = list(settings.items()) if isinstance(settings, dict) else list(settings or ())
    rec = MatStruct()
    rec.recordVersion = float(PROVENANCE_VERSION)
    rec.software = SOFTWARE
    rec.version = port_version()
    rec.commit = GIT_COMMIT
    rec.matlab = bool(matlab)
    for name, value in items:
        rec[name] = _plain_setting(name, value)
    return rec


def _plain(value):
    """A record's value as it compares across a MAT round trip: a logical as bool, a number as
    float (every NaN the same NaN), a text as str ('' as None), a cell, a list or an array as the
    tuple of its items in MATLAB's order (one item as that item; none as None, as [] is); a
    struct as the tuple of its (field, value) pairs; anything else as its repr. (io/matfile.py
    saves a list as a cell and loads a cell as an object array: both give the same tuple.)"""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        return value if value else None
    if isinstance(value, (int, float, np.integer, np.floating)):
        f = float(value)
        return _NAN if f != f else f
    if isinstance(value, MatStruct):
        return tuple((str(k), _plain(value[k])) for k in value.keys())
    if isinstance(value, (list, tuple)):
        items = [_plain(x) for x in value]
    elif isinstance(value, np.ndarray):
        if value.dtype.kind in "US":
            text = "".join(str(s) for s in value.ravel(order="F"))
            return text if text else None
        items = [_plain(x.item() if isinstance(x, np.generic) else x)
                 for x in value.ravel(order="F")]
    else:
        return repr(value)
    if not items:
        return None
    return items[0] if len(items) == 1 else tuple(items)


def _text(value) -> str:
    """A text field of a record: '' when missing or empty."""
    v = _plain(value)
    return "" if v is None else str(v)


@dataclass(frozen=True)
class Provenance:
    """A provenance record as read (:func:`read_record`): ``record_version`` (an int; None when
    unreadable), ``software``, ``version``, ``commit`` ('' unknown), ``matlab`` (None when the
    record has none) and ``settings`` -- ``((name, value), ...)`` in the record's order, every
    field after the fixed ones (:data:`FIXED_FIELDS`), the values as :func:`_plain` makes them.
    Equal records give equal Provenances, whether made now or read from a file."""
    record_version: Optional[int]
    software: str
    version: str
    commit: str
    matlab: Optional[bool]
    settings: tuple = field(default=())

    def settings_dict(self) -> dict:
        """The settings as ``{name: value}``."""
        return dict(self.settings)

    def fixed(self, name):
        """The value of fixed field ``name`` (:data:`FIXED_FIELDS`)."""
        return {"recordVersion": self.record_version, "software": self.software,
                "version": self.version, "commit": self.commit, "matlab": self.matlab}[name]


def read_record(rec) -> Optional[Provenance]:
    """A provenance record (a :func:`provenance_record` MatStruct, made now or loaded) as a
    :class:`Provenance`; None when ``rec`` is no struct. A field after the fixed ones is a
    setting whatever it holds (a struct-valued one -- the params record of 2026-12-15's
    ``switches`` -- as the tuple of its fields)."""
    if not isinstance(rec, MatStruct):
        return None
    version = _plain(rec.get("recordVersion"))
    matlab = _plain(rec.get("matlab"))
    return Provenance(
        record_version=int(version) if isinstance(version, float) and np.isfinite(version)
        and version == int(version) else None,
        software=_text(rec.get("software")),
        version=_text(rec.get("version")),
        commit=_text(rec.get("commit")),
        matlab=bool(matlab) if isinstance(matlab, (bool, float)) and matlab == matlab else None,
        settings=tuple((str(k), _plain(rec[k])) for k in rec.keys() if k not in FIXED_FIELDS))


def record_list(d) -> list:
    """The records a scan's ``d`` keeps (its :data:`PROVENANCE_FIELD`: a cell of structs, as
    saved; a lone struct counts as one), as MatStructs, oldest first; [] for a d without any
    (MATLAB's, the port's before 2026-12-16, a scan a MATLAB Continue fitted)."""
    if not isinstance(d, MatStruct):
        return []
    value = d.get(PROVENANCE_FIELD)
    if value is None or isinstance(value, MatStruct):
        return [] if value is None else [value]
    if isinstance(value, (list, tuple)):
        items = list(value)
    elif isinstance(value, np.ndarray) and value.dtype == object:
        items = list(value.ravel(order="F"))
    else:
        return []
    return [x for x in items if isinstance(x, MatStruct)]


def records_of(d) -> tuple:
    """The records of a scan's ``d`` (:func:`record_list`) as :class:`Provenance` s, oldest
    first; () without any."""
    return tuple(read_record(r) for r in record_list(d))


def join_records(old, new) -> list:
    """A scan's records after ``new`` (records or MatStructs) joined ``old``: ``old``, then each
    of ``new`` that is not already there (an equal record: the same :class:`Provenance`) -- the
    records of the runs that fitted the scan's voxels, oldest first, each once."""
    out = list(old)
    seen = [read_record(r) for r in out]
    for r in new:
        p = read_record(r)
        if p is not None and p not in seen:
            out.append(r)
            seen.append(p)
    return out


def with_records(d, records):
    """``d`` (a scan's, in place) with ``records`` (MatStructs, oldest first) as its last field,
    a 1 x n cell; without the field when there are none. Returns ``d``."""
    from ..mlab import cell_row
    if PROVENANCE_FIELD in d:
        d.rmfield(PROVENANCE_FIELD)
    records = list(records)
    if records:
        d[PROVENANCE_FIELD] = cell_row(records)
    return d


def without_records(x):
    """``x`` -- an analysis, loadmat's variables (a dict), a d cell or a scan's d -- without the
    records of its scans' d (shallow copies where something is taken out; ``x`` itself where
    nothing is) and without a params record (:func:`without_provenance`): what a comparison with
    MATLAB's analyses, or with files made before the record, takes."""
    if isinstance(x, dict) and not isinstance(x, MatStruct):
        return {k: without_records(v) for k, v in x.items()}
    if isinstance(x, MatStruct):
        if PROVENANCE_FIELD in x and not isinstance(x.get("params"), MatStruct):
            y = x.copy(deep=False)                 # (a scan's d -- or params -- with records)
            y.rmfield(PROVENANCE_FIELD)
            return y
        y = None
        if isinstance(x.get("params"), MatStruct) and PROVENANCE_FIELD in x.params:
            y = x.copy(deep=False)
            y.params = without_provenance(x.params)
        d = x.get("d")
        if d is not None:
            d2 = without_records(d)
            if d2 is not d:
                y = x.copy(deep=False) if y is None else y
                y.d = d2
        return x if y is None else y
    if isinstance(x, (list, tuple)):
        items = [without_records(v) for v in x]
        return type(x)(items) if any(a is not b for a, b in zip(items, x)) else x
    if isinstance(x, np.ndarray) and x.dtype == object:
        flat = list(x.ravel(order="F"))
        new = [without_records(v) for v in flat]
        if all(a is b for a, b in zip(new, flat)):
            return x
        out = np.empty(x.shape, dtype=object)
        for i, v in enumerate(new):
            out[np.unravel_index(i, x.shape, order="F")] = v
        return out
    return x


def without_provenance(params):
    """``params`` without a params record (the record of 2026-12-15, recordVersion 1, kept as
    the params' last field): a shallow copy when it holds one, else ``params`` itself."""
    if not isinstance(params, MatStruct) or PROVENANCE_FIELD not in params:
        return params
    out = params.copy(deep=False)
    out.rmfield(PROVENANCE_FIELD)
    return out


def differences(a, b) -> tuple:
    """``(made, notes)``: how two :class:`Provenance` s differ -- ``made`` the differences in how
    the fits were made: ``matlab`` (where both say) and every setting both records have (a
    setting only one has did not act on the other's fits), in ``a``'s order; ``notes`` the
    record's version, the software, the port's version and the commit -- each as (name, value of
    ``a``, value of ``b``)."""
    made = []
    if a.matlab is not None and b.matlab is not None and a.matlab != b.matlab:
        made.append(("matlab", a.matlab, b.matlab))
    sb = b.settings_dict()
    for name, value in a.settings:
        if name in sb and (value,) != (sb[name],):
            made.append((name, value, sb[name]))
    notes = [(name, a.fixed(name), b.fixed(name)) for name in NOTE_FIELDS
             if a.fixed(name) != b.fixed(name)]
    return made, notes


def value_text(value) -> str:
    """A record's value as messages show it: True / False, a number without a needless '.0'
    (``%.15g``), a text in single quotes, 'none' for a missing one ('' unknown for a commit)."""
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float):
        return "%.15g" % value
    if isinstance(value, str):
        return "'%s'" % value
    if isinstance(value, tuple):
        return "[%s]" % " ".join(value_text(v) for v in value)
    return str(value)
