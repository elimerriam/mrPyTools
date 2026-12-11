"""Where the tests find the real example data -- without naming it in the repository.

The repository is public, so no subject ID, scan date or data path appears in it. The tests that
read real data (read only: tests/conftest.py's data guard fails a run that changes them) get each
data set's folder from an environment variable, or from tests/local_data_paths.json -- a file
that is NOT in git (.gitignore), written on the computer that holds the data::

    {"MRPY_TEST_SESSION": "~/path/to/the/example/session",
     "MRPY_TEST_ER_SESSION": "~/path/to/the/7T/event-related/session",
     "MRPY_TEST_PRF_SESSION": "~/path/to/the/7T/retinotopy/session",
     "MRPY_TEST_SURFRELAX": "~/path/to/the/example/subject/surfRelax",
     "MRPY_TEST_FREESURFER": "~/path/to/the/7T/FreeSurfer/subject"}

tests/conftest.py puts the file's entries into the environment when the run starts (an
environment variable set already wins). A data set that is not configured, or not there: its
tests skip.

* ``MRPY_TEST_SESSION`` -- the example session: a retinotopy session (groups Raw, MotionComp,
  Averages, Retinotopy; flat bases ``*_left_WM_Flat_77_44_114_Rad45`` and
  ``*_right_WM_Flat_114_53_118_Rad45`` made by MATLAB's makeFlat; MATLAB's corAnal; ROIs).
* ``MRPY_TEST_ER_SESSION`` -- the 7T event-related session (10 runs concatenated, a MATLAB
  eventRelated analysis in Concatenation/erAnal).
* ``MRPY_TEST_PRF_SESSION`` -- the 7T retinotopy session (Raw scans 1-8 with mglRetinotopy
  stimfiles holding MATLAB-saved pRFStimImage variables, 9-10 an MT localizer; Concatenation
  scan 1 = Raw 1-8).
* ``MRPY_TEST_SURFRELAX`` -- the example subject's surfRelax folder (SurfRelax / FreeSurfer:
  ``*_mprage_pp.img``, the surfaces, the flat patches).
* ``MRPY_TEST_FREESURFER`` -- the 7T subject's FreeSurfer folder (surf/, mri/T1.mgz, surfRelax/).

Files inside a data set are found by what they are, not by name: :func:`find_one` (a glob of the
part of the name that is not the subject's ID or the scan's date, e.g.
``*_left_WM_Flat_77_44_114_Rad45.hdr``), :func:`linked_stimfile` (the stimfile a scan is linked
to in the session's mrSession.mat).
"""

from __future__ import annotations

import glob
import json
import os

import pytest

#: the data sets, each an environment variable (module docstring)
NAMES = ("MRPY_TEST_SESSION", "MRPY_TEST_ER_SESSION", "MRPY_TEST_PRF_SESSION",
         "MRPY_TEST_SURFRELAX", "MRPY_TEST_FREESURFER")

#: the computer's own list of where the data sets are (not in git)
LOCAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "local_data_paths.json")


def load_local_paths(path: str = LOCAL_FILE) -> dict:
    """The entries of ``path`` (``{name: folder}``; nothing when there is no such file) put into
    ``os.environ`` where the variable is not set already (``~`` expanded). Returns the entries
    it set. An entry that is not one of :data:`NAMES` is refused (ValueError: a typo would
    otherwise make its tests skip without a word)."""
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        entries = json.load(f)
    if not isinstance(entries, dict):
        raise ValueError(f"{path}: expected a JSON object {{name: folder}}")
    unknown = sorted(set(entries) - set(NAMES))
    if unknown:
        raise ValueError(f"{path}: unknown entr{'y' if len(unknown) == 1 else 'ies'} "
                         f"{', '.join(unknown)} (known: {', '.join(NAMES)})")
    out = {}
    for name, folder in entries.items():
        if folder and not os.environ.get(name):
            os.environ[name] = os.path.expanduser(str(folder))
            out[name] = os.environ[name]
    return out


def data_path(name: str) -> str | None:
    """The folder configured for the data set ``name`` (:data:`NAMES`), ``~`` expanded; None when
    it is not configured or not a folder."""
    if name not in NAMES:
        raise ValueError(f"unknown data set {name!r} (known: {', '.join(NAMES)})")
    p = os.environ.get(name)
    if not p:
        return None
    p = os.path.expanduser(p)
    return p if os.path.isdir(p) else None


def require(name: str) -> str:
    """:func:`data_path`, or skip the test: '<name> not set or not a folder (environment variable
    or tests/local_data_paths.json)'."""
    p = data_path(name)
    if p is None:
        pytest.skip(f"{name} not set or not a folder (an environment variable, or an entry of "
                    "tests/local_data_paths.json: tests/_example_data.py)")
    return p


def find_one(folder: str, pattern: str) -> str:
    """The one file or folder in ``folder`` whose name matches ``pattern`` (a glob, e.g.
    ``'*_left_WM_Flat_77_44_114_Rad45.hdr'``): its path. Skips the test when there is none (the
    data set is not the one the test expects); fails when several match (the pattern must say
    which)."""
    hits = sorted(glob.glob(os.path.join(glob.escape(folder), pattern)))
    if not hits:
        pytest.skip(f"no {pattern} in {os.path.basename(os.path.normpath(folder)) or folder}")
    if len(hits) > 1:
        raise AssertionError(f"{len(hits)} files match {pattern} in {folder}: "
                             f"{[os.path.basename(h) for h in hits]}")
    return hits[0]


def find_name(folder: str, pattern: str) -> str:
    """:func:`find_one`'s file name alone (no folder)."""
    return os.path.basename(find_one(folder, pattern))


def linked_stimfile(session: str, scan: int, group: str = "Raw") -> str:
    """The stimfile scan ``scan`` of ``group`` is linked to in ``session``'s mrSession.mat
    (auxParams.stimFileName; the first, when several): its path in the session's Etc. Skips when
    the scan has none."""
    from mrpytools.io import matfile
    from mrpytools.io.matfile import as_list, is_empty
    s = matfile.loadmat(os.path.join(session, "mrSession.mat"))
    for g in as_list(s["groups"]):
        if str(g.name) != group:
            continue
        aux = as_list(g.get("auxParams")) if "auxParams" in g else []
        if not 1 <= scan <= len(aux):
            break
        name = aux[scan - 1].get("stimFileName") if "stimFileName" in aux[scan - 1] else None
        if isinstance(name, (list, tuple)):
            name = name[0] if name else None
        elif hasattr(name, "dtype") and getattr(name, "dtype", None) == object:
            name = name.ravel(order="F")[0] if name.size else None
        if name is None or is_empty(name):
            break
        return os.path.join(session, "Etc", os.path.basename(str(name)))
    pytest.skip(f"scan {scan} of {group} has no linked stimfile")
