"""The repository is public (since 2026-12-10): no subject ID, scan date, data path or personal
detail may be written into its files.

These tests read every file git would publish -- the tracked files, and the new ones .gitignore
does not hide -- and fail on:

* a path into a real user's home folder (``/Users/<name>/``, ``/home/<name>/``; the examples'
  ``/Users/you/`` and ``/home/someone/`` are fine), a cloud-storage folder;
* the e-mail addresses the commits were made with (git's log) and their user names (six
  characters or more), this computer's user name;
* on a computer that holds the real data (tests/_example_data.py: the environment variables or
  tests/local_data_paths.json): the names that identify the data sets. They are computed here
  from the data, so that the repository itself names none of them: the data folders' names (a
  surfRelax folder: its subject's) and the folders above them in tests/local_data_paths.json, the
  subject codes and scan dates in those names (yymmdd, yyyymmdd, yyyy-mm-dd, dd-Mon-yyyy), the
  stimfiles' date prefixes, the surfaces' subject prefixes, mrSession.mat's subject, the dates in
  the tseries files' names.

The private files (tests/local_data_paths.json, HANDOFF.local.md) must be ignored by git. Not a git
checkout (or no git): the tests skip.
"""

from __future__ import annotations

import datetime
import glob
import json
import os
import re
import subprocess

import pytest

import _example_data

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#: this file (it spells out the generic patterns)
THIS = os.path.relpath(os.path.abspath(__file__), REPO).replace(os.sep, "/")
#: the computer's private files: never published
PRIVATE = ("tests/local_data_paths.json", "HANDOFF.local.md")
#: path components and name parts that name no data set (they may appear in the repository)
GENERIC = {"~", "data", "freesurfer", "surfrelax", "anatomy", "etc", "raw", "users", "home"}
#: always refused: paths into a real user's home folder, cloud storage
GENERIC_PATTERNS = (
    re.compile(rb"/Users/(?!you\b|\.\.\.)[A-Za-z0-9_][A-Za-z0-9_.-]*"),
    re.compile(rb"/home/(?!someone\b|you\b|\.\.\.)[A-Za-z0-9_][A-Za-z0-9_.-]*"),
    re.compile(rb"Library/CloudStorage|Box-Box"),
)
#: e-mail user names that name no one
COMMON_USERS = {"noreply", "no-reply", "github", "admin", "info", "support"}
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
#: the sessions among the data sets (they have mrSession.mat, Etc, Anatomy)
SESSIONS = ("MRPY_TEST_SESSION", "MRPY_TEST_ER_SESSION", "MRPY_TEST_PRF_SESSION")


# ------------------------------------------------------------------------------------------------
# git
# ------------------------------------------------------------------------------------------------
def _git(*args):
    """git's output (bytes), or None when it fails or is missing."""
    try:
        r = subprocess.run(["git", "--no-optional-locks", "-C", REPO, *args],
                           capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None


def _published_files() -> list:
    """Every file git would publish (paths relative to the repository): tracked, or new and not
    hidden by .gitignore. Skips when this is not a git checkout."""
    out = _git("ls-files", "-z", "--cached", "--others", "--exclude-standard")
    if out is None:
        pytest.skip("not a git checkout (or no git): nothing to check")
    names = sorted({n.decode("utf-8", "surrogateescape") for n in out.split(b"\0") if n})
    return [n for n in names if os.path.isfile(os.path.join(REPO, n))]


# ------------------------------------------------------------------------------------------------
# the names that identify the data sets
# ------------------------------------------------------------------------------------------------
def date_forms(year: int, month: int, day: int, short: bool = True) -> set:
    """A date as the data's names and MATLAB's datestr write it: yyyymmdd, yyyy-mm-dd,
    dd-Mon-yyyy, and (``short``) yymmdd. Not a date: nothing."""
    try:
        datetime.date(year, month, day)
    except ValueError:
        return set()
    forms = {f"{year:04d}{month:02d}{day:02d}", f"{year:04d}-{month:02d}-{day:02d}",
             f"{day:02d}-{MONTHS[month - 1]}-{year:04d}"}
    if short:
        forms.add(f"{year % 100:02d}{month:02d}{day:02d}")
    return forms


def dates_in(text: str, short: bool = True) -> set:
    """Every date written yyyymmdd (19xx or 20xx) inside ``text``, in every :func:`date_forms`."""
    out = set()
    for i in range(len(text) - 7):
        piece = text[i:i + 8]
        if re.fullmatch(r"(19|20)\d{6}", piece):
            out |= date_forms(int(piece[:4]), int(piece[4:6]), int(piece[6:]), short)
    return out


def name_tokens(name: str) -> set:
    """A folder's or file's name and the parts of it that identify (a subject code, a date): the
    name itself, its parts (split at _ - .) with four digits or more or with letters and a digit
    in six characters or more, the dates in it."""
    if not name or name.lower() in GENERIC:
        return set()
    out = {name} | dates_in(name)
    for part in re.split(r"[_\-. ]+", name):
        digits = sum(c.isdigit() for c in part)
        if part.lower() not in GENERIC and (
                digits >= 4 or (len(part) >= 6 and digits and any(c.isalpha() for c in part))):
            out.add(part)
    return out


def _session_subject(session: str):
    """mrSession.mat's subject (None when unreadable)."""
    try:
        from mrpytools.io.matfile import loadmat
        s = loadmat(os.path.join(session, "mrSession.mat"), variable_names=["session"])
        return str(s["session"].subject)
    except Exception:       # (not this test's business: a session another test reads)
        return None


def data_tokens(folders: dict, local_entries: dict | None = None, home: str = "",
                read_sessions: bool = True) -> set:
    """The names that identify the data sets configured as ``folders`` (``{name: folder}``, the
    names of tests/_example_data.py) -- see the module docstring. ``local_entries``:
    tests/local_data_paths.json as written (its folders' components below the home folder count
    too); ``home``: the home folder (its user name counts when it is /Users/<name> or
    /home/<name>)."""
    tokens = set()
    for name, folder in folders.items():
        folder = os.path.normpath(folder)
        base = os.path.basename(folder)
        if base.lower() == "surfrelax":                 # (the subject's folder above it)
            base = os.path.basename(os.path.dirname(folder))
        tokens |= name_tokens(base)
        surf_dirs = [folder, os.path.join(folder, "surfRelax")]
        if name in SESSIONS:
            if read_sessions:
                subject = _session_subject(folder)
                if subject:
                    tokens |= name_tokens(subject)
            for stim in glob.glob(os.path.join(glob.escape(folder), "Etc", "*_stim*.mat")):
                m = re.fullmatch(r"(\d{2})(\d{2})(\d{2})_stim\d+\.mat", os.path.basename(stim))
                if m:
                    tokens |= date_forms(2000 + int(m[1]), int(m[2]), int(m[3]))
            for ts in glob.glob(os.path.join(glob.escape(folder), "*", "TSeries", "tseries-*")):
                m = re.match(r"tseries-(\d{2})(\d{2})(\d{2})-(\d{6})", os.path.basename(ts))
                if m:
                    tokens.add(f"{m[1]}{m[2]}{m[3]}-{m[4]}")
                    tokens |= date_forms(2000 + int(m[1]), int(m[2]), int(m[3]), short=False)
            surf_dirs.append(os.path.join(folder, "Anatomy"))
        for d in surf_dirs:
            for side in ("left", "right"):
                for f in glob.glob(os.path.join(glob.escape(d), f"*_{side}_WM.*")):
                    prefix = os.path.basename(f).split(f"_{side}_WM.")[0]
                    tokens |= name_tokens(prefix) if len(prefix) >= 4 else set()
    home = os.path.normpath(home) if home else ""
    for value in (local_entries or {}).values():
        value = str(value or "")
        if value.startswith("~/"):
            rel = value[2:]
        elif home and value.startswith(home + "/"):
            rel = value[len(home) + 1:]
        else:
            rel = os.path.basename(os.path.normpath(value)) if value else ""
        for part in rel.split("/"):
            tokens |= name_tokens(part)
    if re.fullmatch(r"/(Users|home)/[^/]+", home):
        tokens.add(os.path.basename(home))
    return {t for t in tokens if len(t) >= 4}


def matcher(tokens) -> re.Pattern:
    """One case-blind pattern for ``tokens`` (bytes, to search lower-cased text): a token of
    digits alone not inside a longer number, a token of four characters not inside a longer word
    (a short code would otherwise turn up by chance in base64 images and checksums)."""
    alts = []
    for t in sorted(set(tokens), key=len, reverse=True):
        e = re.escape(t.lower().encode())
        if t.isdigit():
            e = rb"(?<![0-9])" + e + rb"(?![0-9])"
        elif len(t) <= 4:
            e = rb"(?<![0-9a-z])" + e + rb"(?![0-9a-z])"
        alts.append(e)
    return re.compile(b"|".join(alts))


def _hits(pattern: re.Pattern, files, lower: bool) -> list:
    """``['file:line: text']`` where ``pattern`` matches in ``files``."""
    out = []
    for rel in files:
        with open(os.path.join(REPO, rel), "rb") as f:
            data = f.read()
        hay = data.lower() if lower else data
        for m in pattern.finditer(hay):
            line = data.count(b"\n", 0, m.start()) + 1
            out.append(f"{rel}:{line}: {m.group().decode('utf-8', 'replace')}")
    return out


def _local_entries() -> dict:
    try:
        with open(_example_data.LOCAL_FILE, encoding="utf-8") as f:
            entries = json.load(f)
    except (OSError, ValueError):
        return {}
    return entries if isinstance(entries, dict) else {}


# ------------------------------------------------------------------------------------------------
# the tests
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", PRIVATE)
def test_private_files_are_not_published(name):
    """tests/local_data_paths.json and HANDOFF.local.md are neither tracked nor publishable."""
    if _git("rev-parse", "--is-inside-work-tree") is None:
        pytest.skip("not a git checkout (or no git)")
    assert _git("ls-files", "--error-unmatch", name) is None, (
        f"{name} is tracked by git: take it out of the index (git rm --cached {name})")
    assert _git("check-ignore", "-q", name) is not None, f"{name} is not in .gitignore"


def test_no_personal_paths_or_addresses():
    """No home folder of a real user or cloud-storage folder; none of the commits' e-mail
    addresses or their user names; not this computer's user name."""
    files = [f for f in _published_files() if f != THIS]
    hits = []
    for pattern in GENERIC_PATTERNS:
        hits += _hits(pattern, files, lower=False)
    personal = set()
    log = _git("log", "--format=%ae")
    for address in (log or b"").decode("utf-8", "replace").split():
        if "@" in address:
            personal.add(address)
            user = address.split("@")[0]
            if len(user) >= 6 and user.lower() not in COMMON_USERS:
                personal.add(user)
    home = os.path.normpath(os.path.expanduser("~"))
    if re.fullmatch(r"/(Users|home)/[^/]+", home) and len(os.path.basename(home)) >= 4:
        personal.add(os.path.basename(home))
    if personal:
        hits += _hits(matcher(personal), files, lower=True)
    assert not hits, ("personal details in the files git would publish (the repository is "
                      "public):\n  " + "\n  ".join(hits[:60]))


def test_no_names_of_the_data():
    """None of the names that identify the configured data sets (module docstring)."""
    folders = {n: p for n in _example_data.NAMES
               if (p := _example_data.data_path(n)) is not None}
    entries = _local_entries()
    if not folders and not entries:
        pytest.skip("no data set configured here (tests/_example_data.py): the data's names are "
                    "not known, so not checked")
    tokens = data_tokens(folders, entries, os.path.expanduser("~"))
    assert tokens, "no name derived from the configured data sets"
    hits = _hits(matcher(tokens), _published_files(), lower=True)
    assert not hits, ("names of the real data in the files git would publish (the repository is "
                      "public; name the data by their roles, tests/_example_data.py):\n  "
                      + "\n  ".join(hits[:60]))


def test_the_names_derived_from_a_data_layout(tmp_path):
    """data_tokens on an invented layout: the folders' names and their codes and dates, the
    stimfiles' dates, the surfaces' prefix, the tseries' date, the local file's folders, the user
    name -- and nothing generic."""
    session = tmp_path / "datastore" / "q0042x20250123"
    for d in ("Etc", "Anatomy", os.path.join("Raw", "TSeries")):
        (session / d).mkdir(parents=True)
    (session / "Etc" / "250124_stim01.mat").write_bytes(b"")
    (session / "Etc" / "notes.mat").write_bytes(b"")
    (session / "Anatomy" / "Q42b_left_WM.hdr").write_bytes(b"")
    (session / "Raw" / "TSeries" / "tseries-190305-101112.img").write_bytes(b"")
    surf = tmp_path / "fs" / "Q42b" / "surfRelax"
    surf.mkdir(parents=True)
    (surf / "Q42b_right_WM.off").write_bytes(b"")
    tokens = data_tokens({"MRPY_TEST_SESSION": str(session), "MRPY_TEST_SURFRELAX": str(surf)},
                         {"MRPY_TEST_SESSION": "~/privateStore/q0042x20250123"},
                         "/Users/someuser", read_sessions=False)
    for t in ("q0042x20250123", "20250123", "250123", "2025-01-23", "23-Jan-2025",   # name
              "250124", "24-Jan-2025",                                             # stimfile
              "Q42b",                                                              # surfaces
              "190305-101112", "20190305", "05-Mar-2019",                          # tseries
              "privateStore", "someuser"):                                         # local, home
        assert t in tokens, t
    for t in ("surfRelax", "Etc", "Anatomy", "data", "datastore", "stim01", "notes", "190305"):
        assert t not in tokens, t
    pat = matcher({"250123", "Q42b"})
    assert pat.search(b"x 250123_stim01 y") and pat.search(b"q42b_left_wm")
    assert not pat.search(b"1250123") and not pat.search(b"2501234")
    assert not pat.search(b"xq42b") and not pat.search(b"q42bx")      # (a short code: words)
