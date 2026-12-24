"""The tutorials in docs/tutorials/ against the code they describe.

* Tutorial 1 end to end, with a scratch HOME: its shell commands run in bash, in order, on
  stand-ins for what dcm2niix wrote (header-only NIfTI files with the names, sizes and frame
  period the tutorial uses: mrInit reads headers only) and for the mgl stimfile; then its Python
  blocks run unchanged ('~' is the scratch HOME); what they make is what the tutorial prints -- the
  Readme.txt shown, the output of ``mrpytools info`` shown, the line ``mrpytools init`` ends with.
  (``mrpytools init`` / ``gui`` themselves need Qt: tests/test_gui.py runs them on the Mac.)
* What the tutorial names exists: the dialogs' titles and rows (in their order), the questions and
  messages it quotes, the menu items it names.
* Its shell commands keep to the rules the tutorials' README states: one plain command per line;
  ``cp`` / ``mv`` with ``-n``, one source and the destination last, no wildcard; ``mkdir`` without
  ``-p``; ``gunzip`` only on copies inside the session folder; no ``rm``; every ``mrpytools``
  subcommand exists -- and any command cut at a space stays harmless.
* The tutorials' index lists every tutorial.
* Tutorials 2 and 3 end to end on a synthetic subject (tests/_tutorial_data.py), after tutorial
  1's commands; tutorial 4 (event-related analysis) on a session of its own with mgl stimfiles
  and known responses: its commands, `mrpytools set-stimfile` answered as it shows, its scripts,
  the window's steps through their Qt-free code; each stage of the analysis checked exactly
  against a transcription of the MATLAB sources (the noise-free fit is the truth), every number
  it shows or claims checked against the truth with bounds derived from the noise.
* Tutorial 5 (GLM analysis, GLM_v2) on tutorial 4's subject with a second region whose response
  comes later (EventRelatedSubject(late=True)): the dialogs it describes, answered as it says
  (titles, rows, messages, Show Design), the analysis they make, its overlays, glmPlot, the
  scripts and their output, the other HRF models, the ROI analysis and the other interrogators;
  every number it quotes is the code's, and its claims are checked against the truth -- noise-free
  fits through the processing, null voxels against the tests' nominal rates, the corrections'
  guarantees -- with bounds derived from the noise.
"""

import ast
import glob
import io
import logging
import math
import os
import re
import shlex
import shutil
import subprocess
from contextlib import redirect_stdout

import numpy as np
import pytest

from mrpytools import cli
from mrpytools.core import prefs
from mrpytools.io import matfile, nifti
from mrpytools.io.matfile import MatStruct, as_list
from mrpytools.mlab import as_cell_items

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TUTORIALS = os.path.join(REPO, "docs", "tutorials")
SRC = os.path.join(REPO, "src", "mrpytools")
NEW_SESSION = os.path.join(TUTORIALS, "01_new_session.md")
SHELLS = ("sh", "shell", "bash", "tcsh", "zsh", "console")


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def _read_differences():
    """docs/differences.md (the index) and every part under docs/differences/, one text: the
    deviations from MATLAB, split out of the one file by subsystem on 2026-12-15."""
    parts = sorted(glob.glob(os.path.join(REPO, "docs", "differences", "*.md")))
    assert parts, "docs/differences/ holds no part"
    return "\n".join(_read(p) for p in [os.path.join(REPO, "docs", "differences.md")] + parts)


def _blocks(text):
    """The fenced code blocks of a Markdown text: (language, code, first line number). A fence
    inside a block quote ('> ```matlab') counts too, its '> ' taken off."""
    out, lang, buf, start = [], None, [], 0
    for n, raw in enumerate(text.splitlines(), start=1):
        line = raw[2:] if raw.startswith("> ") else (raw[1:] if raw == ">" else raw)
        if lang is None:
            m = re.match(r"^```(\w*)\s*$", line)
            if m:
                lang, buf, start = m.group(1), [], n + 1
        elif re.match(r"^```\s*$", line):
            out.append((lang, "\n".join(buf), start))
            lang = None
        else:
            buf.append(line)
    assert lang is None, "a code block is not closed"
    return out


def _prose(text):
    """The text without its code blocks."""
    return re.sub(r"(?ms)^(?:> )?```.*?^(?:> )?```\s*$", "", text)


def _flat_prose(text):
    """The prose as one line (block-quote marks off, line breaks as spaces), so that what wraps
    over two lines -- a quoted message, a menu path -- is matched whole."""
    lines = [l[2:] if l.startswith("> ") else l for l in _prose(text).splitlines()]
    return " ".join(l.strip() for l in lines)


def _tutorials():
    return sorted(f for f in os.listdir(TUTORIALS) if re.match(r"\d\d_.*\.md$", f))


def _words(line):
    return line.split()


def _text_block(text, first_word):
    """The ```text block whose first line starts with ``first_word``, as lines of words (the
    Readme's date line left out)."""
    for lang, code, _ in _blocks(text):
        if lang == "text" and code.lstrip().startswith(first_word):
            return [_words(l) for l in code.splitlines()
                    if l.strip() and not l.startswith("** Readme created:")]
    raise AssertionError(f"no text block starting with {first_word!r}")


def _shell_lines(text):
    return [(line, f"line {n + i}") for lang, code, n in _blocks(text) if lang in SHELLS
            for i, line in enumerate(code.splitlines()) if line.strip()]


# ----------------------------------------------------------------------------------------------
# tutorial 1 end to end
# ----------------------------------------------------------------------------------------------
def _stand_in(path, dims, pix, tr=None):
    """A NIfTI file whose header says ``dims`` (data: 8 voxels; mrInit reads headers only)."""
    nd = len(dims)
    pd = np.ones((8, 1))
    pd[1:4, 0] = pix
    if tr is not None:
        pd[4, 0] = tr
    q = np.diag([*pix, 1.0])
    q[:3, 3] = [-100.0, -110.0, -60.0]
    h = MatStruct(pixdim=pd, xyzt_units=10.0, qform44=q, qform_code=1.0, sform44=q.copy(),
                  sform_code=1.0)
    nifti.write_nifti(path, np.zeros((2, 2, 2) + ((2,) if nd == 4 else ()), np.int16), h,
                      "int16")
    hdr = nifti.read_header(path)
    d = np.zeros((8, 1))
    d[0, 0] = nd
    d[1:1 + nd, 0] = dims
    d[1 + nd:, 0] = 1
    hdr.dim = d
    nifti.write_header(hdr, path)


def _dcm2niix_output(text, folder):
    """Stand-ins for the files the tutorial says dcm2niix wrote (its ```text listing of .nii
    names): the functional runs ('bold' in the name) 104 x 104 x 72 voxels of 2 mm, 168 frames,
    TR 1.5 s; the anatomy 176 x 256 x 256 voxels of 1 mm. Returns the names."""
    names = _dcm2niix_names(text)
    for n in names:
        if "bold" in n:
            _stand_in(os.path.join(folder, n), (104, 104, 72, 168), (2.0, 2.0, 2.0), tr=1.5)
        else:
            _stand_in(os.path.join(folder, n), (176, 256, 256), (1.0, 1.0, 1.0))
    return names


def _dcm2niix_names(text):
    """The names of the files tutorial 1 says dcm2niix wrote (its ```text listing of .nii)."""
    for lang, code, _ in _blocks(text):
        names = code.split()
        if lang == "text" and names and all(n.endswith(".nii") for n in names):
            return names
    raise AssertionError("no listing of the files dcm2niix wrote")


def _run_shell(text, scratch_home, dcm2niix):
    """Run a tutorial's shell lines in bash, in order, with the scratch HOME. ``dcm2niix(folder)``
    stands in for dcm2niix (not installed here), writing what it would have written into its -o
    folder. Skipped: mrpytools (its windows need Qt), the environment's lines, cd (each line runs
    in a shell of its own) and the compressed-file variant (.nii.gz). Returns the lines run."""
    env = dict(os.environ, HOME=scratch_home)
    ran = []
    for line, where in _shell_lines(text):
        words = shlex.split(line)
        if words[0] == "dcm2niix":
            dcm2niix(os.path.expanduser(words[words.index("-o") + 1]))
            continue
        if words[0] in ("mrpytools", "source", "rehash", "cd") or ".nii.gz" in line:
            continue
        r = subprocess.run(["bash", "-c", line], env=env, cwd=scratch_home,
                           capture_output=True, text=True)
        assert r.returncode == 0, f"{where}: {line}\n{r.stderr}"
        ran.append(line)
    return ran


def _run_python(path, n_blocks):
    """Run a tutorial's Python blocks unchanged, in order ('~' is the scratch HOME)."""
    blocks = [(code, n) for lang, code, n in _blocks(_read(path)) if lang == "python"]
    assert len(blocks) == n_blocks, f"{os.path.basename(path)}: {len(blocks)} Python blocks"
    for code, n in blocks:
        exec(compile(code, f"{path}:{n}", "exec"), {"__name__": "tutorial"})


@pytest.fixture
def scratch_home(tmp_path, monkeypatch):
    """A scratch HOME (so that '~' in the tutorial's commands and code is this folder) with the
    reader's DICOM folder and the mgl stimfile the tutorial copies; a preferences file of its own
    (MRPY_MRDEFAULTS): the user's ~/.mrDefaults.mat is neither read nor written."""
    from mrpytools.core.ui import reset_logging
    home = tmp_path / "home"
    (home / "scans" / "s0123_dicom").mkdir(parents=True)
    (home / "stimfiles").mkdir()
    matfile.savemat(str(home / "stimfiles" / "261204_stim01.mat"),
                    {"myscreen": MatStruct(volnum=168.0, starttime="04-Dec-2026 15:02:11",
                                           endtime="04-Dec-2026 15:06:24")})
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("MRPY_MRDEFAULTS", str(tmp_path / "mrDefaults.mat"))
    prefs.reload_prefs()
    try:
        yield str(home)
    finally:
        # (monkeypatch puts back HOME and conftest's isolated preferences file; the next test
        #  reloads them)
        reset_logging()


def test_new_session_from_the_shell_commands_to_the_readme(scratch_home, capsys):
    text = _read(NEW_SESSION)
    ran = _run_shell(text, scratch_home, lambda folder: _dcm2niix_output(text, folder))
    home = os.path.join(scratch_home, "data", "s012320261204")
    assert sorted(os.listdir(os.path.join(home, "Raw", "TSeries"))) == \
        ["run01.nii", "run02.nii", "run03.nii", "run04.nii"]
    assert os.listdir(os.path.join(home, "Anatomy")) == ["anat_t1.nii"]
    assert os.listdir(os.path.join(home, "Etc")) == ["261204_stim01.mat"]
    assert any(l.startswith("cp -n") for l in ran)

    # the Python blocks, unchanged: the preference, the script
    _run_python(NEW_SESSION, 2)
    out = capsys.readouterr().out
    assert "['run01.nii', 'run02.nii', 'run03.nii', 'run04.nii']" in out

    # the preference went into the preferences file given (a 1 x 2 cell, as MATLAB's mrSetPref
    # writes it), not into ~/.mrDefaults.mat
    saved = matfile.loadmat(os.environ["MRPY_MRDEFAULTS"])["prefs"]
    assert [str(x) for x in as_cell_items(saved.magnet)] == ["Siemens Prisma 3T", "other"]
    assert not os.path.exists(os.path.join(scratch_home, ".mrDefaults.mat"))

    # the session: what the script set, and the stimfile paired with scan 1
    d = matfile.loadmat(os.path.join(home, "mrSession.mat"))
    g = as_list(d["groups"])[0]
    scans = as_list(g.scanParams)
    assert [s.description for s in scans] == ["wedges CW", "wedges CCW", "rings expanding",
                                              "rings contracting"]
    assert [float(s.junkFrames) for s in scans] == [8.0] * 4
    assert [float(s.nFrames) for s in scans] == [160.0] * 4
    assert [float(s.framePeriod) for s in scans] == [1.5] * 4
    assert [a.stimFileName for a in as_list(g.auxParams)] == ["261204_stim01.mat", "", "", ""]

    # Readme.txt is the one the tutorial shows (its date line aside)
    readme = [_words(l) for l in _read(os.path.join(home, "Readme.txt")).splitlines()
              if l.strip() and not l.startswith("** Readme created:")]
    assert readme == _text_block(text, "Description:")

    # and so is the output of mrpytools info
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert cli.main(["info", home]) == 0
    assert [_words(l) for l in buf.getvalue().splitlines() if l.strip()] == \
        _text_block(text, "Session:")


def test_new_session_shows_the_last_line_of_mrpytools_init():
    """The line tutorial 1 shows after OK is the one gui/initapp.py prints for a saved session."""
    from mrpytools.gui import initapp
    shown = [l for l in _read(NEW_SESSION).splitlines() if l.startswith("(mrInit) Saved ")]
    assert len(shown) == 1
    home = "/Users/you/data/s012320261204"
    names = ["run01.nii", "run02.nii", "run03.nii", "run04.nii"]
    line, status = initapp._summary(home, None, (1, 2, 3), ({}, {"name": names}), None, False)
    assert status == 0 and shown[0] == line


# ----------------------------------------------------------------------------------------------
# tutorial 1: what it names exists
# ----------------------------------------------------------------------------------------------
def _string_constants():
    """Every string constant of the package's source, f-strings' literal parts included (adjacent
    literals are joined by the parser)."""
    out = set()
    for root, _, files in os.walk(SRC):
        for f in files:
            if f.endswith(".py"):
                for node in ast.walk(ast.parse(_read(os.path.join(root, f)))):
                    if isinstance(node, ast.Constant) and isinstance(node.value, str):
                        out.add(node.value)
    return out


def _table_names(text, heading):
    """The first column of the table under ``heading`` (a '### ...' line)."""
    part = text.split(heading, 1)[1]
    rows = re.findall(r"(?m)^\| ([A-Za-z]\w*) \|", part.split("\n### ", 1)[0].split("\n## ", 1)[0])
    return [r for r in rows if r != "field"]


def test_new_session_names_what_the_code_has():
    from mrpytools.core.mrinit import (MrInitGroupDialog, SESSION_DIALOG_TITLE,
                                       _session_params_info)
    text = _read(NEW_SESSION)
    # the dialogs: titles, and the rows in their order
    assert f'"{SESSION_DIALOG_TITLE}"' in text and f'"{MrInitGroupDialog.TITLE}"' in text
    info, _ = _session_params_info("", "", "", ["m"], ["c"], ["p"], pulse_sequence_type=False)
    assert _table_names(text, "### The session dialog") == [row[0] for row in info]
    dialog = MrInitGroupDialog(["a.nii", "b.nii"], [10, 12], ["", ""], [10, 12], [0, 0],
                               [["s1: ", "None"], ["None", "s1: "]], None)
    rows = [r[0] for r in dialog.rows()]
    assert rows[-1] == "copy" and "buttonString=Copy parameters" in dialog.rows()[-1]
    assert _table_names(text, "### The scan dialog") == rows[:-1]


def _menu_labels():
    """The titles and items of the menus: mrLoadRet's window (gui/mainwindow.py: menu(...),
    act(...), sact(...), _add_registry_submenu(...), and the ROI menu's drawing tools and Show
    modes, made in loops from tuples ("Polygon", "polygon", "Ctrl+P")), the registry's commands
    (plugins/builtin.py: label=..., and the menu paths' parts) and mrAlign's (align/state.py
    MENU_TAGS)."""
    from mrpytools.align.state import MENU_TAGS
    labels = set()
    window = _read(os.path.join(SRC, "gui", "mainwindow.py"))
    labels.update(re.findall(r"\b(?:act|sact|menu|_add_registry_submenu)\(\s*\w+\s*,\s*\"([^\"]+)\"",
                             window))
    labels.update(re.findall(r'\("([A-Z][\w ]*)", "[a-z ]+", (?:"[^"]*"|None)\)', window))
    builtin = _read(os.path.join(SRC, "plugins", "builtin.py"))
    labels.update(re.findall(r'label="([^"]+)"', builtin))
    for path in re.findall(r'"(/[A-Z][^"]*)"', builtin):
        labels.update(part for part in path.split("/") if part)
    for title, items in MENU_TAGS.values():
        labels.add(title)
        labels.update(item[1] for item in items)
    return labels


#: the example names the tutorials use where the code has a placeholder ('Save alignment to %s?')
_EXAMPLES = {"s012320261204": "%s"}


@pytest.mark.parametrize("name", _tutorials())
def test_what_a_tutorial_names_exists(name):
    """The questions and messages a tutorial quotes in bold ("..."; '…' stands for a number or a
    name), and the menu items it names (File > Base anatomy > Load, ...), are in the code."""
    text = _flat_prose(_read(os.path.join(TUTORIALS, name)))
    constants = _string_constants()
    quoted = re.findall(r'\*\*"([^"*]+)"\*\*', text)
    for q in quoted:
        for piece in (p.strip() for p in q.split("…")):
            variants = {piece}
            for example, placeholder in _EXAMPLES.items():
                variants.add(piece.replace(example, placeholder))
            assert any(v in c for v in variants for c in constants), \
                f"{name}: not in the code: {piece!r}"
    menus = re.findall(r"\*\*((?:[A-Z][\w ]*\w > )+[^*]*?)\*\*", text)
    labels = _menu_labels()
    for path in menus:
        for label in path.split(" > "):
            assert label in labels, f"{name}: no menu or menu item {label!r} ({path})"
    if name == "01_new_session.md":
        assert len(quoted) >= 5 and len(menus) >= 7
    else:
        assert len(menus) >= 5


# ----------------------------------------------------------------------------------------------
# every tutorial: its shell commands are safe, its index complete
# ----------------------------------------------------------------------------------------------
_ALLOWED = {"mkdir", "cp", "mv", "gunzip", "dcm2niix", "mrpytools", "source", "rehash", "cd"}
_SESSION_PARTS = ("/Raw/TSeries/", "/Anatomy/", "/Etc/")


def _commands(text):
    """(command line, where) of the shell blocks, and of the inline code spans in the prose that
    are a cp / mv / mkdir / gunzip command (they name a path) or any rm."""
    out = list(_shell_lines(text))
    for m in re.finditer(r"`([^`\n]+)`", _prose(text)):
        span = m.group(1).strip()
        if re.match(r"rm\s", span) or (re.match(r"(cp|mv|mkdir|gunzip)\s", span) and "/" in span):
            out.append((span, f"inline: {span}"))
    return out


def _check_command(line, where, made):
    assert not line.rstrip().endswith("\\"), f"{where}: one command per line"
    assert not re.search(r"[;&|<>!$`'\"]", line), f"{where}: one plain command, nothing quoted"
    words = shlex.split(line)
    cmd, args = words[0], words[1:]
    assert cmd in _ALLOWED, f"{where}: {cmd!r} is not a command the tutorials use"
    opts = [a for a in args if a.startswith("-")]
    paths = [a for a in args if not a.startswith("-")]
    if cmd == "mkdir":
        assert opts == [] and len(paths) == 1, f"{where}: mkdir, one folder, no -p"
        made.add(os.path.normpath(paths[0]))
    elif cmd in ("cp", "mv"):
        assert args[0] == "-n" and opts == ["-n"], f"{where}: {cmd} -n first (never overwrite)"
        assert len(paths) == 2, f"{where}: one source and the destination"
        assert not any(c in line for c in "*?["), f"{where}: no wildcard"
        assert not paths[1].endswith("/"), f"{where}: the destination is the file's new name"
    elif cmd == "gunzip":
        assert opts == [] and paths, f"{where}: gunzip <files>"
        assert all(any(p in a for p in _SESSION_PARTS) for a in paths), \
            f"{where}: gunzip only the copies inside the session folder"
    elif cmd == "dcm2niix":
        out_dir = args[args.index("-o") + 1]
        assert os.path.normpath(out_dir) in made, f"{where}: -o must be a folder made just before"
        assert "-z" in args and args[args.index("-z") + 1] == "n", f"{where}: -z n (uncompressed)"
        assert args[-1] not in (out_dir,) and not args[-1].startswith("-"), \
            f"{where}: the DICOM folder last"
    elif cmd == "mrpytools":
        sub = args[0] if args else "--help"
        with pytest.raises(SystemExit) as e, redirect_stdout(io.StringIO()):
            cli.main([sub, "--help"] if not sub.startswith("-") else [sub])
        assert e.value.code == 0, f"{where}: mrpytools {sub} does not exist"
    elif cmd == "source":
        assert len(paths) == 1 and paths[0].endswith(("bin/activate", "bin/activate.csh")), where
    elif cmd == "cd":
        assert opts == [] and len(paths) == 1, f"{where}: cd <folder>"


def _harmless_prefix(words):
    """What a command cut at a space runs is harmless: a usage error, or less of the same."""
    cmd, args = words[0], words[1:]
    paths = [a for a in args if not a.startswith("-")]
    if cmd in ("cp", "mv"):
        return len(paths) < 2                  # (a usage error: no destination)
    if cmd in ("mkdir", "source"):
        return not paths                       # (a usage error)
    if cmd == "cd":
        return True                            # (the home folder)
    if cmd == "gunzip":
        return True                            # (fewer of the same files)
    if cmd == "dcm2niix":
        return True                            # (the DICOM folder comes last: no input)
    if cmd in ("mrpytools", "rehash"):
        # (info reads; init writes only after its dialogs' OK -- and Yes to 'Overwrite?' when the
        #  folder holds a session --; gui without its path opens the current folder's session, as
        #  MATLAB's mrLoadRet does, and saves its mrLastView.mat when closed: the one prefix that
        #  is not harmless in every folder, accepted because each command sits alone on a line in
        #  a code block, which Markdown never wraps)
        return True
    return False


@pytest.mark.parametrize("name", _tutorials() + ["README.md"])
def test_shell_commands_are_safe(name):
    made = set()
    commands = _commands(_read(os.path.join(TUTORIALS, name)))
    for line, where in commands:
        _check_command(line, f"{name} {where}", made)
        words = shlex.split(line)
        for k in range(1, len(words)):
            assert _harmless_prefix(words[:k]), f"{name} {where}: cut after {words[:k]}"
    if name == "01_new_session.md":
        cps = [l for l, _ in commands if l.startswith("cp ")]
        assert len(cps) >= 5 and any(l.startswith("mv -n ") for l, _ in commands)


def test_the_lint_catches_unsafe_commands():
    """The checks above fail on the commands the rules forbid."""
    bad = ["cp ~/a.nii ~/b/run01.nii", "cp -n ~/scans/*.nii ~/data/x/Raw/TSeries/run01.nii",
           "cp -n ~/a.nii ~/b.nii ~/c/", "mkdir -p ~/data/x", "rm -rf ~/data/x",
           "gunzip ~/scans/run01.nii.gz", "mrpytools initialize ~/x",
           "mv ~/data/x/mrSession.mat ~/data/x/old.mat", "cp -n ~/a.nii ~/data/x/Raw/TSeries/",
           "mrpytools init ~/x > log", "cp -n '~/a b.nii' ~/c.nii", "cp -n $HOME/a.nii ~/c.nii"]
    for line in bad:
        with pytest.raises((AssertionError, SystemExit)), redirect_stdout(io.StringIO()):
            _check_command(line, "lint", set())


def test_the_index_lists_every_tutorial():
    index = _read(os.path.join(TUTORIALS, "README.md"))
    linked = set(re.findall(r"\]\((\d\d_[^)]+\.md)\)", index))
    assert linked == set(_tutorials())


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not found")
def test_bash_is_there():
    """(The end-to-end test runs the commands in bash, as macOS and Linux have it.)"""
    assert subprocess.run(["bash", "-c", "true"]).returncode == 0


# ----------------------------------------------------------------------------------------------
# tutorials 2 and 3: what they name exists; their code end to end on synthetic data
# ----------------------------------------------------------------------------------------------
MOTION = os.path.join(TUTORIALS, "02_motion_compensation.md")
ALIGNMENT = os.path.join(TUTORIALS, "03_alignment.md")


def test_motion_compensation_names_what_the_code_has(tmp_path, monkeypatch):
    """Tutorial 2's dialog title and field table are the dialog's rows, in their order; the
    defaults and the slice orders it describes are the code's."""
    from _session_factory import make_session
    from mrpytools.analysis import motioncomp as mc
    from mrpytools.core.mlr import mlr
    from mrpytools.core.prefs import get_pref, set_pref
    from mrpytools.core.view import view_get
    text = _read(MOTION)
    datas = [np.ones((8, 8, 9, 4), np.float32), np.ones((8, 8, 9, 4), np.float32)]
    v = make_session(str(tmp_path / "s"), datas, monkeypatch=monkeypatch)
    try:
        seen = {}

        def dialog(title, info, defaults=None, **kwargs):
            seen["title"], seen["rows"] = title, [row[0] for row in info]
            return None                                 # (Cancel)
        monkeypatch.setattr(mlr, "params_dialog", dialog)
        assert mc.motion_comp_dialog(v, "Raw", None) is None
        assert f'"{seen["title"]}"' in text
        assert _table_names(text, "## Step 2: run Full Motion Comp") == seen["rows"]
        # slice-time correction is on by default; the site preference's default is NYU's
        assert mc.motion_comp_reconcile_params("Raw").sliceTimeCorrection == 1
        assert get_pref("site") == "NYU"
        # NYU: Siemens' interleave (odd slices first; even first for an even number of slices)
        assert np.ravel(view_get(v, "sliceOrder", 1)).tolist() == [1, 3, 5, 7, 9, 2, 4, 6, 8]
        # any other site: 1, 2, 3, ... with the warning the tutorial quotes
        warned = []
        monkeypatch.setattr(mlr, "warn", warned.append)
        set_pref("site", "NIH")
        assert np.ravel(view_get(v, "sliceOrder", 1)).tolist() == list(range(1, 10))
        assert warned and warned[0].startswith("(viewGet) Slice ordering is unknown for this site")
        # an even number of slices under NYU: the even slices first
        set_pref("site", "NYU")
        v8 = make_session(str(tmp_path / "s8"), [np.ones((8, 8, 8, 4), np.float32)],
                          monkeypatch=monkeypatch)
        assert np.ravel(view_get(v8, "sliceOrder", 1)).tolist() == [2, 4, 6, 8, 1, 3, 5, 7]
    finally:
        mlr.reset()


def test_alignment_names_what_the_code_has():
    """Tutorial 3's mrAlign names: the frame dialog, the Advanced Alignment Menu's buttons, the
    export's dialogs, and `mrpytools align` taking the destination first."""
    from mrpytools.align import fileops, manual
    from mrpytools.align.state import new_state
    text = _read(ALIGNMENT)
    flat = _flat_prose(text)
    assert f'"{fileops.FRAME_DIALOG_TITLE}"' in flat
    buttons = {}
    for row in manual.advanced_alignment_params_info(new_state()):
        for item in row:
            if isinstance(item, str) and item.startswith("buttonString="):
                buttons[row[0]] = item.split("=", 1)[1]
    assert buttons["reverse"] == "Reverse Contrast (T2*)" and "**Reverse Contrast (T2\\*)**" in text
    assert f"**{buttons['fine']}**" in text and f"**{buttons['coarse']}**" in text
    for title in ("Choose groups to export alignment to", "Choose bases to remove"):
        assert f'**"{title}"**' in flat
    # "Other registration programs": the submenu and its items, each program's file, the methods'
    # names for a script and the variables that say where a program is are the code's
    from mrpytools.align import external
    from mrpytools.align.state import MENU_TAGS
    submenu, items = MENU_TAGS["externalAlignmentMenu"]
    assert f"**Compute Alignment > {submenu}**" in flat
    for _tag, label, _sep, _on in items:
        assert f"| **{label}** |" in text, label
    for method, tool in external.TOOLS.items():
        assert f'"{method}"' in flat and f"`{tool['variable']}`" in flat, method
        assert all(f"`{name}`" in flat for name in tool["own"]), method
        assert f"`{tool['programs'][0]}`" in flat, method
    assert "`external.external_alignment(state, \"flirt\")`" in flat
    assert callable(external.external_alignment)
    buf = io.StringIO()
    with pytest.raises(SystemExit), redirect_stdout(buf):
        cli.main(["align", "--help"])
    usage = buf.getvalue()
    assert usage.index("destination") < usage.index("source")


def test_tutorials_1_to_3_end_to_end_on_synthetic_data(scratch_home):
    """Tutorial 1's commands and code on files that hold data -- one subject's head, the session
    in another scanner position than the canonical volume, the runs with known head motion
    (tests/_tutorial_data.py) --, then tutorial 2's script, then tutorial 3's two scripts, as a
    reader would run them. Motion compensation must recover every frame's motion (to a quarter
    of a millimetre); the export must give every run the true transform to the canonical volume
    (to half a millimetre); Save Alignment the session anatomy its own; and the bases of the
    saved view (the session anatomy, loaded in tutorial 1's window) must be taken out of it."""
    from _tutorial_data import ANATOMY_SHAPE, EPI_SHAPE, EPI_VOXEL, Subject, corner_error
    from mrpytools.align import session_export
    from mrpytools.core.lastview import mr_save_view
    from mrpytools.core.mlr import close_session, open_session
    from mrpytools.core.view import new_view, view_get
    from mrpytools.io.anat import load_anat

    subject = Subject()
    t1 = _read(NEW_SESSION)

    def converter(folder):
        names = _dcm2niix_names(t1)
        runs = [n for n in names if "bold" in n]
        anatomy = [n for n in names if "bold" not in n]
        assert len(runs) == 4 and len(anatomy) == 1
        subject.write_scans(folder, runs, anatomy[0])
    _run_shell(t1, scratch_home, converter)
    _run_python(NEW_SESSION, 2)
    home = os.path.join(scratch_home, "data", "s012320261204")

    # ---- tutorial 2
    assert _run_shell(_read(MOTION), scratch_home, None) == []      # (only mrpytools lines)
    _run_python(MOTION, 1)
    open_session(home)
    try:
        v = new_view()
        g = view_get(v, "groupNum", "MotionComp")
        descriptions = ["wedges CW", "wedges CCW", "rings expanding", "rings contracting"]
        assert view_get(v, "nScans", g) == 4
        assert [view_get(v, "description", s, g) for s in range(1, 5)] == \
            [f"Full motion comp of Raw scan {s}: {d}" for s, d in enumerate(descriptions, 1)]
        assert [(view_get(v, "junkFrames", s, g), view_get(v, "nFrames", s, g))
                for s in range(1, 5)] == [(8, 8)] * 4
        # the motion each frame was given, recovered: the transforms saved beside each run are in
        # MATLAB's voxel coordinates (1-based, x and y swapped); frame f relative to frame 1 (which
        # has no motion) is inv(W_f) W_1, the truth qE^-1 M_f qE; compared by how far they move the
        # corners of the volume (on 2026-12-05: within 0.08 mm, the true motion 1-3 mm)
        swap = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        one_based = np.eye(4)
        one_based[:3, 3] = 1
        C = one_based @ swap
        nx, ny, nz = EPI_SHAPE
        corners = np.array([[i, j, k, 1.0] for i in (1, ny) for j in (1, nx) for k in (1, nz)]).T
        errors, motions = [], []
        for s in range(1, 5):
            name = view_get(v, "tseriesFile", s, g)
            side = matfile.loadmat(os.path.join(view_get(v, "tseriesdir", g),
                                                os.path.splitext(name)[0] + ".mat"))
            W = [np.asarray(x, float) for x in np.ravel(side["transforms"])]
            assert len(W) == 16
            for f in range(2, 16):
                truth = C @ np.linalg.solve(subject.qE, subject.motions[s - 1][f] @ subject.qE) \
                    @ np.linalg.inv(C)
                found = np.linalg.solve(W[f], W[0])
                errors.append(EPI_VOXEL * np.abs(((found - truth) @ corners)[:3]).max())
                motions.append(EPI_VOXEL * np.abs(((truth - np.eye(4)) @ corners)[:3]).max())
        print("motion: error at the corners %.3f mm (max), the motion %.2f mm (median)"
              % (max(errors), np.median(motions)))
        assert np.median(motions) > 1.0 and max(errors) < 0.25
    finally:
        close_session()
    # what tutorial 2 shows of `mrpytools info` (sizes and frame counts are the stand-ins')
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert cli.main(["info", home]) == 0

    def shape(lines):
        return [re.sub(r"\d+x\d+x\d+, \d+ frames", "DIMS", " ".join(l.split())) for l in lines]
    shown = [" ".join(w) for w in _text_block(_read(MOTION), "group 'MotionComp'")]
    out = [l for l in buf.getvalue().splitlines() if l.strip()]
    start = [i for i, l in enumerate(out) if "group 'MotionComp'" in l][0]
    assert shape(out[start:start + 5]) == shape(shown)

    # tutorial 1's window, closed: a saved view with the session anatomy as its base
    open_session(home)
    try:
        v = new_view()
        load_anat(v, "anat_t1.nii")
        mr_save_view(v)
    finally:
        close_session()
    last_view = os.path.join(home, "mrLastView.mat")
    assert session_export.last_view_base_names(last_view) == ["anat_t1"]

    # ---- tutorial 3, with the canonical volume where it says it is
    subject.write_volume(os.path.expanduser("~/data/freesurfer/s0123/surfRelax/s0123_mprage_pp.img"))
    # (its shell lines: the copy of a T1 for a canonical anatomy without FreeSurfer; cd and
    #  mrpytools are skipped)
    ran = _run_shell(_read(ALIGNMENT), scratch_home, None)
    assert [l.split()[0] for l in ran] == ["mkdir", "mkdir", "cp"]
    assert os.path.isfile(os.path.expanduser("~/data/anatomy/s0123/s0123_t1.nii"))
    _run_python(ALIGNMENT, 2)
    anat = nifti.read_header(os.path.join(home, "Anatomy", "anat_t1.nii"))
    err = corner_error(anat.sform44, subject.T @ subject.qB_anat, ANATOMY_SHAPE)
    print("session anatomy -> canonical volume: %.3f mm" % err)
    assert err < 0.5 and float(anat.sform_code) == 1
    assert os.path.isfile(os.path.join(home, "Anatomy", "anat_t1.mat"))
    open_session(home)
    try:
        v = new_view()
        for gname in ("Raw", "MotionComp"):
            gg = view_get(v, "groupNum", gname)
            for s in range(1, 5):
                h = nifti.read_header(view_get(v, "tseriesPath", s, gg))
                e = corner_error(h.sform44, subject.T @ subject.qE, EPI_SHAPE)
                assert e < 0.5 and float(h.sform_code) == 1, (gname, s, e)
                np.testing.assert_allclose(view_get(v, "niftiHdr", s, gg).sform44, h.sform44,
                                           atol=1e-4)
    finally:
        close_session()
    assert session_export.last_view_base_names(last_view) == []


# ----------------------------------------------------------------------------------------------
# tutorial 4: event-related analysis -- what it names, and its commands and code end to end
# ----------------------------------------------------------------------------------------------
EVENT_RELATED = os.path.join(TUTORIALS, "04_event_related.md")
ER_HOME = "~/data/s012320261211"
#: the scan dialog's rows that only some stimfiles or scan lists give (the synthetic session's
#: stimfiles hold one task of one phase, and one scan is analysed)
_ER_CONDITIONAL_ROWS = ("taskNum", "phaseNum", "sameForAll")


def _two_sided_z(p):
    """The z whose two-sided Gaussian tail is ``p`` (erfc(z / sqrt(2)) = p), by bisection."""
    lo, hi = 0.0, 40.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if math.erfc(mid / math.sqrt(2)) > p else (lo, mid)
    return hi


#: how many standard errors an estimate may be from its expected value when one of a voxel's 51
#: estimates is tested: two-sided, Bonferroni over the 51, P(any) = 1e-6 for Gaussian errors
#: (5.62; 5.6 would allow 1.09e-6)
_Z = _two_sided_z(1e-6 / 51)
#: the same for one statistic (4.89)
_Z1 = _two_sided_z(1e-6)


def _python_block(path, marker):
    """The one Python block of a tutorial that holds ``marker``: (code, its first line)."""
    found = [(code, n) for lang, code, n in _blocks(_read(path))
             if lang == "python" and marker in code]
    assert len(found) == 1, f"{os.path.basename(path)}: {len(found)} Python blocks with {marker!r}"
    return found[0]


def _exec_block(path, block, replace=None):
    """Run one Python block of a tutorial ('~' is the scratch HOME), unchanged unless ``replace``
    ((old, new): another session's path). Returns the names it defined."""
    code, n = block
    if replace:
        assert replace[0] in code, f"{os.path.basename(path)}:{n} has no {replace[0]!r}"
        code = code.replace(*replace)
    namespace = {"__name__": "tutorial"}
    exec(compile(code, f"{path}:{n}", "exec"), namespace)
    return namespace


def _text_blocks(text, start):
    """The ```text blocks whose first line starts with ``start``, as lists of right-stripped
    lines."""
    return [[l.rstrip() for l in code.splitlines()] for lang, code, _ in _blocks(text)
            if lang == "text" and code.startswith(start)]


def _er_session(scratch_home):
    """Tutorial 4's session as tutorials 1 and 2 leave it (tests/_tutorial_data.py
    EventRelatedSubject): the runs in Raw/TSeries, mrSession.mat made by mr_init (8 junk frames;
    no stimfile in Etc yet, so none linked), the stimfiles in ~/stimfiles, and motion
    compensation by tutorial 2's script, its settings, on this session. Returns (subject, home)."""
    from _tutorial_data import ER_JUNK, EventRelatedSubject
    from mrpytools.core.mrinit import mr_init
    subject = EventRelatedSubject()
    home = os.path.expanduser(ER_HOME)
    for sub in ("Raw", os.path.join("Raw", "TSeries"), "Etc"):
        os.makedirs(os.path.join(home, sub))
    subject.write_runs(os.path.join(home, "Raw", "TSeries"), [f"run0{k}.nii" for k in range(1, 5)])
    subject.write_stimfiles(os.path.expanduser("~/stimfiles"))
    sp, gp = mr_init(home_dir=home, just_get_params=True, default_params=True)
    sp["description"], sp["subject"] = "Contrast response", "s0123"
    gp["description"] = [f"contrast {k}" for k in range(1, 5)]
    gp["junkFrames"] = [ER_JUNK] * 4
    gp["nFrames"] = np.ravel(gp["totalFrames"]) - ER_JUNK
    mr_init(sp, gp, home_dir=home)
    _exec_block(MOTION, _python_block(MOTION, "motion_comp"),
                replace=("~/data/s012320261204", ER_HOME))
    return subject, home


# --- what the analysis computes, written out from the MATLAB sources (independent of the port)
def _detrend(x):
    """eventRelatedDetrend along the last axis: the slope of a least-squares fit of
    [t/(n-1), 1] (t = 0 .. n-1) taken out, the intercept left."""
    x = np.asarray(x, float)
    n = x.shape[-1]
    t = np.arange(n) / (n - 1)
    slope = np.linalg.pinv(np.column_stack([t, np.ones(n)]))[0] @ x.reshape(-1, n).T
    return x - slope.reshape(x.shape[:-1] + (1,)) * t


def _hipass(n, tr, cutoff):
    """eventRelatedHighpass.m's filter for runs of ``n`` frames: ones, 0 below the cutoff,
    1 - exp(-(f - cutoff)^2 / (2 (cutoff/2)^2)) above it (eventRelatedGauss), the negative
    frequencies the mirror of the positive ones, the mean (DC) kept."""
    freqs = np.arange(n) / (n * tr)
    f = np.ones(n)
    f[freqs < cutoff] = 0.0
    above = freqs > cutoff
    f[above] = 1 - np.exp(-(freqs[above] - cutoff) ** 2 / (2 * (cutoff / 2) ** 2))
    if n % 2:                                # hipassfilter(n:-1:round(n/2)+1) = (2:round(n/2))
        f[n - 1:(n + 1) // 2 - 1:-1] = f[1:(n + 1) // 2]
    else:                                    # hipassfilter(n:-1:n/2+2) = hipassfilter(2:n/2)
        f[n - 1:n // 2:-1] = f[1:n // 2]
    f[0] = 1.0
    return f


def _concat_runs(series, filters, junk):
    """concatTSeries' processing of each run (time last; concatTSeries.m with
    eventRelatedHighpass.m): the junk frames dropped, the slope taken out (eventRelatedDetrend),
    the high-pass filter applied in the frequency domain (the real part kept), the run divided
    by its mean (percentSignal); then the runs joined."""
    runs = []
    for x, f in zip(series, filters):
        x = _detrend(np.asarray(x, float)[..., junk:])
        x = np.real(np.fft.ifft(np.fft.fft(x, axis=-1) * f, axis=-1))
        runs.append(x / x.mean(axis=-1, keepdims=True))
    return np.concatenate(runs, axis=-1)


def _processed_means(series, filters, junk):
    """Each run's mean after the detrend and the filter, before percentSignal divides by it."""
    return [float(np.real(np.fft.ifft(np.fft.fft(_detrend(np.asarray(x, float)[junk:])) * f))
                  .mean()) for x, f in zip(series, filters)]


def _percent(y):
    """getr2's conversion of a series to percent signal change: 100 (y - mean) / mean."""
    m = y.mean(axis=-1, keepdims=True)
    return 100 * (y - m) / m


def _model(stimvol, filters, hdrlen, detrend=True):
    """makescm with applyFiltering (makescm.m, stimconv.m) from the events' frames ``stimvol``
    (1-based frames of the concatenation, one array per condition): for each run and condition a
    column per lag, 1 at the frames of the condition's events in the run delayed by the lag, cut
    at the run's end; each column's slope taken out as the data's was -- the port's default;
    ``detrend=False`` is MATLAB's makescm --; the run's high-pass filter; each column's mean
    removed. The columns grouped by condition (every lag of the first, then of the second ...)."""
    starts = np.concatenate([[0], np.cumsum([f.size for f in filters])])
    X = np.zeros((starts[-1], len(stimvol) * hdrlen))
    for r, f in enumerate(filters):
        n = f.size
        for c, vols in enumerate(stimvol):
            frames = np.asarray(vols, int) - 1 - starts[r]
            frames = frames[(frames >= 0) & (frames < n)]
            m = np.zeros((n, hdrlen))
            for lag in range(hdrlen):
                m[frames[frames + lag < n] + lag, lag] = 1.0
            if detrend:
                m = _detrend(m.T).T
            m = np.real(np.fft.ifft(np.fft.fft(m, axis=0) * f[:, None], axis=0))
            X[starts[r]:starts[r + 1], c * hdrlen:(c + 1) * hdrlen] = m - m.mean(axis=0)
    return X


def _run_operator(f):
    """What the processing does to one run's noise, as a matrix (frames x frames): the slope
    taken out, the filter, the mean removed (percentSignal and getr2's percent, to first order
    in noise / baseline, only scale it). Its largest singular value is 1."""
    n = f.size
    D = _detrend(np.eye(n)).T                         # column j: the frame-j impulse detrended
    F = np.real(np.fft.ifft(np.fft.fft(np.eye(n), axis=0) * f[:, None], axis=0))
    return (np.eye(n) - 1.0 / n) @ F @ D


def _noise_covariance(filters):
    """S: the covariance of a voxel's processed noise (block diagonal, one block per run) when
    its noise is white with variance 1 in every frame."""
    blocks = [_run_operator(f) for f in filters]
    starts = np.concatenate([[0], np.cumsum([b.shape[0] for b in blocks])])
    S = np.zeros((starts[-1], starts[-1]))
    for b, i, j in zip(blocks, starts[:-1], starts[1:]):
        S[i:j, i:j] = b @ b.T
    return S


def _white_noise_r2(scm, filters, n_voxels, seed):
    """The r2 of ``n_voxels`` simulated voxels without a response, their noise white in every
    frame, through the processing (a fixed seed)."""
    rng = np.random.default_rng(seed)
    y = np.concatenate([_run_operator(f) @ rng.normal(size=(f.size, n_voxels)) for f in filters])
    fit = np.linalg.qr(scm)[0].T @ y
    return np.einsum("ij,ij->j", fit, fit) / np.einsum("ij,ij->j", y, y)


def _motion_bounds(v, group, corners):
    """From the motion-compensation transforms of every frame of ``group``'s scans (and their
    inverses; MATLAB's voxel coordinates): ``shift``, the largest sum over the axes of the
    displacement at ``corners`` (4 x m, a box's corners -- an affine displacement is largest at
    a corner), and ``rot``, the largest row sum of |R - I| (R: the linear part)."""
    from mrpytools.core.view import view_get
    shift = rot = 0.0
    for s in range(1, int(view_get(v, "nScans", group)) + 1):
        side = matfile.loadmat(os.path.join(view_get(v, "tseriesdir", group), os.path.splitext(
            view_get(v, "tseriesFile", s, group))[0] + ".mat"))
        for W in np.ravel(side["transforms"]):
            W = np.asarray(W, float)
            for M in (W, np.linalg.inv(W)):
                shift = max(shift, np.abs((M - np.eye(4)) @ corners)[:3].sum(axis=0).max())
                rot = max(rot, np.abs(M[:3, :3] - np.eye(3)).sum(axis=1).max())
    return shift, rot


def test_event_related_names_what_the_code_has(scratch_home, caplog, monkeypatch):
    """Tutorial 4's dialogs -- titles and field tables, in the dialogs' order, and the scan
    lists' titles -- are the code's (Concatenate with its warp rows; the event-related
    analysis' two dialogs, run headless through their Qt-free code on a session whose stimfiles
    are mgl-like), and what it says of the varname row (it starts on the first variable in
    alphabetical order, its help lists them) and of sameForAll; then, with mgl's fixation task
    as task 1 in the stimfile, the taskNum row and what taskNum 1 gives (the messages the
    tutorial quotes), and taskNum 2."""
    from _tutorial_data import ER_JUNK, ER_STIMFILES, EventRelatedSubject
    from mrpytools.analysis import concat
    from mrpytools.analysis.eventrelated import (SCAN_LIST_TITLE, SCAN_PARAMS_TITLE,
                                                 event_related)
    from mrpytools.core.mlr import close_session, mlr, open_session
    from mrpytools.core.mrinit import mr_init
    from mrpytools.core.view import new_view
    text = _read(EVENT_RELATED)
    flat = _flat_prose(text)
    home = os.path.expanduser(ER_HOME)
    os.makedirs(os.path.join(home, "Raw", "TSeries"))
    subject = EventRelatedSubject()
    subject.write_runs(os.path.join(home, "Raw", "TSeries"), ["run01.nii", "run02.nii"])
    subject.write_stimfiles(os.path.join(home, "Etc"))
    sp, gp = mr_init(home_dir=home, just_get_params=True, default_params=True)
    gp["junkFrames"] = [ER_JUNK] * 2
    gp["nFrames"] = np.ravel(gp["totalFrames"]) - ER_JUNK
    # mrInit's stimFile list pairs the scans with the stimfiles in order, skipping the stopped
    # run's (9 volumes): what step 1 says of a session whose stimfiles were in Etc at init
    assert [s.split(":")[0] for s in gp["stimFile"]][:2] == [ER_STIMFILES[0][0],
                                                            ER_STIMFILES[1][0]]
    mr_init(sp, gp, home_dir=home)
    open_session(home)
    try:
        v = new_view()
        seen, answers, asked, ask_answers = [], [], [], []

        def dialog(title, info, defaults=None, **kwargs):
            seen.append((title, [row[0] for row in info], info))
            return dict(defaults) if answers.pop(0) == "OK" else None

        def ask(title, info, default=None):
            asked.append(title)
            return [1, 2] if ask_answers.pop(0) == "OK" else None

        def select_from_list(title, items, preselected=None, **kwargs):
            asked.append(title)                 # (Concatenate's list: selectInList's)
            return [1, 2] if ask_answers.pop(0) == "OK" else None
        monkeypatch.setattr(mlr, "params_dialog", dialog)
        monkeypatch.setattr(mlr, "ask", ask)
        monkeypatch.setattr(mlr.ui, "select_from_list", select_from_list)
        answers[:], ask_answers[:] = ["OK"], ["Cancel"]
        assert concat.concat_tseries(v) is None                # its dialog, then the scan list
        title, rows, _ = seen[0]
        assert title == "Set parameters" and asked == ["Select Scans"]
        assert '"Select Scans"' in flat
        monkeypatch.setattr(concat, "_need_to_warp", lambda view: True)
        rows = [row[0] for row in concat.concat_params_info(v)[0]]
        assert _table_names(text, f'### The dialog: "{title}"') == rows
        assert rows.index("warp") == rows.index("percentSignal") + 1

        seen.clear()
        asked.clear()
        answers[:], ask_answers[:] = ["OK", "Cancel"], ["OK"]
        assert event_related(v) is None              # OK, both scans chosen, then Cancel
        (title1, rows1, _), (title2, rows2, info2) = seen
        assert asked == [SCAN_LIST_TITLE] and f'"{SCAN_LIST_TITLE}"' in flat
        assert title2 == SCAN_PARAMS_TITLE == "Set parameters"
        assert f'### The first dialog: "{title1}"' in text
        assert f'### The second dialog: "{title2}"' in text
        assert _table_names(text, "### The first dialog") == rows1
        table = _table_names(text, "### The second dialog")
        # (two scans analysed: the first scan's dialog has sameForAll, ticked)
        assert [r for r in table if r not in _ER_CONDITIONAL_ROWS[:2]] == rows2
        same = [row for row in info2 if row[0] == "sameForAll"][0]
        assert same[1] == 1 and "sameForAll box, ticked by default" in flat
        assert table.index("segmentNum") < table.index("varname")
        source = _read(os.path.join(SRC, "analysis", "eventrelated.py"))
        assert all(f'"{r}"' in source for r in _ER_CONDITIONAL_ROWS)
        varname = [row for row in info2 if row[0] == "varname"][0]
        assert varname[1] == "contrast"
        assert "Analysis variables: contrast, orientation" in varname[2]
        hdrlen = [row for row in info2 if row[0] == "hdrlen"][0]
        assert hdrlen[1] == 25.0 and int(np.ceil(25.0 / 1.5)) == 17
    finally:
        close_session()

    # ---- mgl's fixation task as task 1 (fixStairInitTask made first), the stimulus task 2
    subject.write_stimfiles(os.path.join(home, "Etc"), fixation_task_first=True)
    open_session(home)
    try:
        v = new_view()
        seen.clear()
        answers[:], ask_answers[:] = ["OK", "Cancel"], ["OK"]
        assert event_related(v) is None
        rows = seen[1][1]
        task_row = [row for row in seen[1][2] if row[0] == "taskNum"][0]
        assert "taskNum" in rows and list(task_row[1]) == [1, 2]
        assert "[task{1} myscreen] = fixStairInitTask(myscreen)" in text
        # (default_params: no dialog)
        params = event_related(v, just_get_params=True, default_params=True, scan_list=[1])
        params.scanParams[0, 0].stimvolVarInfo.varname = "contrast"
        assert float(params.scanParams[0, 0].stimvolVarInfo.taskNum) == 1   # (the default)
        caplog.set_level(logging.INFO, logger="mrpytools")
        caplog.clear()
        with pytest.warns(UserWarning, match="No stim volumes found"):
            assert event_related(v, params, save=False) is None
        missing = "(getStimvolFromVarname) Could not find variable contrast in task 1 phase 1"
        assert missing in caplog.text
        assert f'**"No stim volumes found"** after "{missing}"' in flat
        params.scanParams[0, 0].stimvolVarInfo.taskNum = 2.0
        d = event_related(v, params, save=False)
        assert [str(x) for x in np.ravel(d.stimNames)] == ["contrast=25", "contrast=50",
                                                            "contrast=100"]
    finally:
        close_session()


def test_event_related_end_to_end_on_synthetic_data(scratch_home, capsys, caplog,
                                                    monkeypatch):
    """Tutorial 4 on a session with known responses (tests/_tutorial_data.py
    EventRelatedSubject), as a reader runs it after tutorials 1 and 2: the shell commands
    (copies of the stimfiles), `mrpytools set-stimfile` answered as the tutorial does (its
    listings and flag as shown), the script of steps 1 to 3, the window's steps 4-5 through
    their Qt-free code (the overlay's Min, eventRelatedPlot for a voxel and for an ROI drawn and
    saved, Set Stimfiles' flag), the script of step 6 (its output as shown), the scripts without
    mgl, and the refusal of a run without a stimfile.

    Each stage is checked exactly against a transcription of the MATLAB sources (above): the
    concatenation of every voxel against concatTSeries' processing of its MotionComp series, the
    filter, the model against makescm from the true events (the trend taken out: the default),
    every voxel's estimates, standard errors and r2 against least squares with that model, and
    the model against the truth -- noise-free, the fit is the true responses (to 1e-9). Then
    the noisy estimates against what the noise allows, with bounds derived from the noise (SD
    ER_NOISE, white, on a baseline of 120), the processing and motion compensation's resampling
    (its displacements read from its transforms), and the claims the tutorial makes of r2
    without a response (k/n; 99 % below 0.17, by simulation of white noise through the
    processing)."""
    from _tutorial_data import (ER_ACTIVE, ER_CONTRASTS, ER_INTERIOR, ER_JUNK, ER_NOISE, ER_ROI,
                                ER_STIMFILES, ER_TR, ER_UNIFORM, er_box, er_box_coords)
    from mrpytools.analysis.eventrelated import event_related
    from mrpytools.analysis.stimvol import get_stimvol
    from mrpytools.core.mlr import close_session, open_session
    from mrpytools.core.view import new_view, view_get, view_set
    from mrpytools.edit.filesave import load_analysis
    from mrpytools.edit.info import scan_info_fields
    from mrpytools.edit.setstimfile import SetStimfileDialog
    from mrpytools.io.tseries import load_tseries
    from mrpytools.plot.interrogators import event_related_error_bars, event_related_plot
    from mrpytools.roi import ops

    text = _read(EVENT_RELATED)
    flat = _flat_prose(text)
    # (every Python block of the tutorial runs below)
    assert len([b for b in _blocks(text) if b[0] == "python"]) == 4
    caplog.set_level(logging.INFO, logger="mrpytools")
    subject, home = _er_session(scratch_home)
    capsys.readouterr()

    # ---- step 1: the copies, then mrpytools set-stimfile answered as the tutorial shows
    ran = _run_shell(text, scratch_home, None)
    assert [l.split()[0] for l in ran] == ["cp"] * 5
    names = [s[0] for s in ER_STIMFILES]
    assert sorted(os.listdir(os.path.join(home, "Etc"))) == names
    answers = []

    def typed(prompt=""):
        print(prompt)                     # (what the terminal shows, the answer after it)
        return answers.pop(0)
    monkeypatch.setattr("builtins.input", typed)

    def stand_in(lines):
        """(the made-up session's voxel size and matrix in place of the stand-in's)"""
        return [re.sub(r"(voxelSize=|Dims: )\[[^]]*\]", r"\1[...]", l) for l in lines]
    answers[:] = ["1 2 3 4", "1 2 4 5", "y"]
    assert cli.main(["set-stimfile", home]) == 0 and not answers
    out = [l.rstrip() for l in capsys.readouterr().out.splitlines()]
    (first,) = _text_blocks(text, "4: contrast 4")
    (flagged,) = _text_blocks(text, names[0] + "->1 ")
    k = out.index(first[0])
    assert stand_in(out[k:k + len(first)]) == stand_in(first)      # the guess, its help line
    k += len(first)
    assert out[k:k + len(flagged)] == flagged                      # '1 2 3 4': scan 3 flagged
    assert flagged[-2].startswith("Scan 3 has 128 volumes, junk frames included, but "
                                  f"{names[2]} counted 9")
    k += len(flagged)
    listing, prompt = first[4:9], first[-1]
    assert out[k:k + 7] == listing + [prompt, "(setStimfile) Saving stimfile association"]
    assert '"(setStimfile) Saving stimfile association"' in flat   # ('1 2 4 5': as at first)
    assert _text_blocks(text, "1 2 3 4") == [["1 2 3 4"]]
    assert _text_blocks(text, "1 2 4 5") == [["1 2 4 5"]]
    # run again (to see the links) and quit: the same stimfiles, now linked; nothing saved
    answers[:] = ["q"]
    assert cli.main(["set-stimfile", home]) == 1
    out = [l.rstrip() for l in capsys.readouterr().out.splitlines()]
    k = out.index(listing[0])
    assert out[k:k + 5] == listing and not any("not linked now" in l for l in out)
    open_session(home)
    try:
        v = new_view()
        links = [os.path.basename(str(np.ravel(view_get(v, "stimFileName", s, 1))[0]))
                 for s in range(1, 5)]
        assert links == [names[0], names[1], names[3], names[4]]
        # Edit > Scan > Set Stimfiles...: stimfile 3, in scan 3's popup, flagged; stimfile 4 not
        popup = SetStimfileDialog(v).popup_entries(3)
        assert popup[3].endswith(" -- fewer than the scan's 128") and "fewer" not in popup[4]
        assert '"-- fewer than the scan\'s 128"' in flat
    finally:
        close_session()

    # ---- steps 1 to 3 from the script (the window's dialogs: test above), and its messages
    caplog.clear()
    _exec_block(EVENT_RELATED, _python_block(EVENT_RELATED, "concat_tseries"))
    out = caplog.text
    for message in ("(concatTSeries) Loading scan 1 from MotionComp",
                    "(getStimvolFromVarname) Found one task with multiple phases - extracting "
                    "phase: 1", "(getStimvolFromVarname) contrast=25: 8 trials"):
        assert message in out and f'"{message}"' in flat, message
    # (once, with the first run: the MotionComp run's .mat file of settings, no image header)
    header = ("(mlrImageHeaderLoad) Ignoring associated mat file ", " because is not a MLR header")
    lines = [l for l in out.splitlines() if header[0] in l]
    assert len(lines) == 1 and header[1] in lines[0]
    assert f'"{header[0].strip()} ... {header[1].strip()}"' in flat
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert cli.main(["info", home]) == 0

    def shape(lines):
        return [re.sub(r"\d+x\d+x\d+, ", "DIMS, ", " ".join(l.split())) for l in lines]
    info = [l for l in buf.getvalue().splitlines() if l.strip()]
    start = [i for i, l in enumerate(info) if "group 'Concatenation'" in l][0]
    shown = [" ".join(w) for w in _text_block(text, "group 'Concatenation'")]
    assert shape(info[start:start + 2]) == shape(shown)
    # (after step 3 it lists the analysis' file as well, as step 3 says)
    assert [l.strip() for l in info[start + 2:]] == \
        ["analysis file: Concatenation/erAnal/erAnal.mat"]
    assert "`analysis file: Concatenation/erAnal/erAnal.mat`" in text

    open_session(home)
    try:
        v = new_view()
        g = view_get(v, "groupNum", "Concatenation")
        gm = view_get(v, "groupNum", "MotionComp")
        assert view_get(v, "nScans", g) == 1
        assert view_get(v, "description", 1, g) == "Concatenation of MotionComp: [1-4]"
        n_run = 128 - ER_JUNK
        assert (view_get(v, "nFrames", 1, g), view_get(v, "junkFrames", 1, g)) == (4 * n_run, 0)
        assert np.ravel(view_get(v, "totalJunkedFrames", 1, g)).tolist() == [ER_JUNK] * 4
        ci = view_get(v, "concatInfo", 1, g)
        assert np.asarray(ci.runTransition).tolist() == \
            [[1 + r * n_run, (r + 1) * n_run] for r in range(4)]
        assert str(ci.filterType) == "Detrend and highpass"
        filters = [np.ravel(np.asarray(f, float)) for f in np.ravel(ci.hipassfilter)]
        # Edit > Scan > Info on the concatenation: the stimfiles of its four runs (step 1)
        rows = {r[0]: r[1] for r in scan_info_fields(v, 1, g)}
        assert rows["stimFilenames1to4"] == ", ".join(links)

        # -- the filter: eventRelatedHighpass's; its gains as "What the analysis does" gives them
        f = _hipass(n_run, ER_TR, 0.01)
        for fr in filters:
            np.testing.assert_allclose(fr, f, rtol=0, atol=1e-14)
        freqs = np.arange(n_run) / (n_run * ER_TR)
        assert [round(1 / freqs[i]) for i in (2, 3, 4)] == [90, 60, 45]
        assert [round(100 * f[i]) for i in (2, 3, 4)] == [2, 59, 95]
        assert ("a drift with a period of 90 s keeps 2 % of its amplitude, one of 60 s 59 % and "
                "one of 45 s 95 %") in flat
        assert not f[(freqs > 0) & (freqs < 0.01)].any()             # 'one cycle in 100 s'
        fast = (freqs >= 1 / 40) & (freqs <= 1 / (2 * ER_TR))
        at_40_s = 1 - math.exp(-(1 / 40 - 0.01) ** 2 / (2 * 0.005 ** 2))     # (any run length)
        assert f[fast].min() >= 0.98 and at_40_s >= 0.98
        assert "passes periods of 40 s and shorter almost unchanged (at least 98 %)" in flat

        # -- the concatenation: each voxel is concatTSeries' processing of its MotionComp runs
        # (stored as float32: within half a unit in the last place, 2^-24 of the value)
        mc = [np.asarray(load_tseries(v, s, None, None, None, None, "double", gm), float)
              for s in range(1, 5)]
        cc = np.asarray(load_tseries(v, 1, None, None, None, None, "double", g), float)
        Y = _concat_runs(mc, filters, ER_JUNK)
        ok = np.isfinite(cc).all(axis=-1)
        assert np.array_equal(ok, np.isfinite(Y).all(axis=-1)) and ok[er_box(ER_ROI)].all()
        assert np.all(np.abs(cc[ok] - Y[ok]) <= 2.0 ** -24 * np.abs(Y[ok]) + 1e-12)
        # (step 4: voxels without data only at the edges of the volume, here a whole end slice)
        edge = np.ones(ok.shape, bool)
        edge[1:-1, 1:-1, 1:-1] = False
        assert not (~ok & ~edge).any() and (not ok[:, :, 0].any() or not ok[:, :, -1].any())

        # -- the analysis of step 3, loaded as step 6's script loads it: the default model
        view_set(v, "curGroup", g)
        load_analysis(v, "erAnal/erAnal.mat")
        assert view_get(v, "analysisNames") == ["erAnal"]
        assert str(view_get(v, "analysis").params.mrpytoolsStatistics) == "corrected"
        d = view_get(v, "d", 1)
        r2 = np.asarray(view_get(v, "overlayData", 1), float)
        assert view_get(v, "overlayNames") == ["r2"]
        assert [str(x) for x in np.ravel(d.stimNames)] == \
            [f"contrast={c:g}" for c in ER_CONTRASTS]
        hdrlen = int(d.hdrlen)
        scm = np.asarray(d.scm, float)
        n, k = scm.shape
        assert (int(d.nhdr), hdrlen, scm.shape) == (3, 17, (4 * n_run, 3 * 17))
        # the events' frames: each run's trials, minus its junk frames, in the concatenation
        for got, want in zip([np.sort(np.ravel(x)) for x in np.ravel(d.stimvol)],
                             subject.stimvol()):
            assert np.array_equal(got, want)
        assert len(np.ravel(np.ravel(d.stimvol)[0])) == 32                  # 'contrast=25 (n=32)'
        # the model: makescm from the true events, each column detrended like the data
        np.testing.assert_allclose(scm, _model(subject.stimvol(), filters, hdrlen), rtol=0,
                                   atol=1e-12)
        matlab_scm = _model(subject.stimvol(), filters, hdrlen, detrend=False)
        assert np.abs(matlab_scm - scm).max() > 0.01                 # (MATLAB's model differs)

        # -- the fit: every voxel's estimates, standard errors and r2 are least squares with
        # d.scm on its percent series (stored as float32: within 2^-24 of the value)
        pct = _percent(cc[ok])
        B = np.linalg.inv(scm.T @ scm)
        est = pct @ np.linalg.pinv(scm).T
        resid = pct - est @ scm.T
        ssr = np.einsum("ij,ij->i", resid, resid)
        for stored, exact in ((np.asarray(d.ehdr, float)[ok].reshape(-1, k), est),
                              (np.asarray(d.ehdrste, float)[ok].reshape(-1, k),
                               np.sqrt(np.outer(ssr / (n - k), np.diag(B)))),
                              (r2[ok], 1 - ssr / np.einsum("ij,ij->i", pct, pct))):
            np.testing.assert_allclose(stored, exact, rtol=2.0 ** -24, atol=1e-10)

        # -- noise-free, the fit is the truth: with each run's baseline set so that its
        # processed mean is 120 the percent series is the model times the true responses ...
        truth = np.array([subject.response(c, hdrlen) for c in ER_CONTRASTS])
        signal = [120.0 * (1 + subject.response_course(on, c) / 100.0)
                  for on, c, _ in subject.trials]
        means = _processed_means(signal, filters, ER_JUNK)
        level = [x - (m - 120.0) for x, m in zip(signal, means)]
        exact = np.linalg.lstsq(scm, _percent(_concat_runs(level, filters, ER_JUNK)), rcond=None)
        np.testing.assert_allclose(exact[0].reshape(3, hdrlen), truth, rtol=0, atol=1e-9)
        # ... and with the stand-in's baselines (120 in every run: its means a little above,
        # responses included) each run's part is the model times the truth times 120 / its mean
        pct0 = _percent(_concat_runs(signal, filters, ER_JUNK))
        scale = [120.0 / m for m in means]
        np.testing.assert_allclose(pct0, np.concatenate(
            [a * (scm[r * n_run:(r + 1) * n_run] @ truth.ravel()) for r, a in enumerate(scale)]),
            rtol=0, atol=1e-9)
        expected = np.linalg.lstsq(scm, pct0, rcond=None)[0].reshape(3, hdrlen)
        # MATLAB's model on the same noise-free series: its peaks lower, by up to 2.3 % (step 3)
        matlab = np.linalg.lstsq(matlab_scm, pct0, rcond=None)[0].reshape(3, hdrlen)
        rel = (matlab[:, 3] - expected[:, 3]) / expected[:, 3]
        assert (rel < 0).all() and round(100 * np.abs(rel).max(), 1) == 2.3, rel
        assert "by up to 2.3 % here" in flat

        # -- the noisy estimates against what the noise allows. Motion compensation's estimates
        # (from noise alone) displace the voxels around the active block by at most ``shift``
        # (summed over the axes) and rotate by at most ``rot``: its linear interpolation then
        # gives each voxel noise of variance between (1 - 2 shift) and 1 times the raw noise's
        # (the weights (1-d, d) per axis), the mean of N voxels at most (1 + 3 rot)^3 / N times
        # it (each source voxel's total weight), two voxels' noise a correlation of at most
        # 2 shift / (1 - 2 shift), and it leaves the inner voxels' signal exact (their
        # neighbours have the same intensity and response); an edge voxel of the block loses at
        # most ``shift`` of its response. (The box: the active block's voxels, 10-15 x 10-15 x
        # 4-7 in MATLAB's 1-based coordinates, inside 9-16 x 9-16 x 4-7; MATLAB's swap of x and
        # y does not change it.)
        shift, rot = _motion_bounds(v, gm, np.array([[i, j, kk, 1.0] for i in (9, 16)
                                                     for j in (9, 16) for kk in (4, 7)]).T)
        rho_min, spread = 1 - 2 * shift, (1 + 3 * rot) ** 3
        corr = 2 * shift / (1 - 2 * shift)
        sigma = 100 * ER_NOISE / 120.0          # the noise in percent of a baseline of 120
        S = _noise_covariance(filters)
        sd = sigma * np.sqrt(np.diag(B @ scm.T @ S @ scm @ B)).reshape(3, hdrlen)
        inner, active = er_box(ER_INTERIOR), er_box(ER_ACTIVE)
        ehdr = np.asarray(d.ehdr, float)
        mean_inner = ehdr[inner].mean(axis=0)
        z = (mean_inner - expected) / (sd * np.sqrt(spread / inner.sum()))
        assert np.abs(z).max() < _Z, np.abs(z).max()
        assert (np.argmax(mean_inner, axis=1) == 3).all()                  # peak at 5.25 s
        # the standard errors the analysis reports, s sqrt(diag(B)): E[s^2] = sigma^2 a^2
        # tr((I - P) S) / (n - k) for white noise (a = 120 / the run's mean), times the
        # resampling's factor; the mean of s^2 over the inner voxels, its relative SD from the
        # quadratic form's variance and their correlation
        P = scm @ np.linalg.pinv(scm)
        A = (np.eye(n) - P) @ S
        kappa = np.trace(A) / (n - k)
        rel_sd = math.sqrt(2 * np.trace(A @ A)) / np.trace(A)
        m = inner.sum()
        q = _Z1 * rel_sd * math.sqrt((1 + (m - 1) * corr ** 2) / m)
        ratio = math.sqrt(np.mean((np.asarray(d.ehdrste, float)[inner][:, 0, 3]
                                   / (sigma * math.sqrt(B[3, 3]))) ** 2))
        lo = math.sqrt(rho_min * kappa * min(scale) ** 2 * (1 - q))
        hi = math.sqrt(kappa * max(scale) ** 2 * (1 + q))
        assert lo < ratio < hi, (lo, ratio, hi)
        # r2: every active voxel at or above Min = 0.2, every other voxel of the ROI below it
        # (step 5: 'visual (n=144/256)'); without a response about k/n (the tutorial's rule)
        rim = er_box(ER_ROI) & ~active
        assert r2[active].min() >= 0.2 and r2[rim].max() < 0.2
        null = float(np.trace(P @ S) / np.trace(S))       # (equals E[r2] to 2e-7 here)
        far = ~er_box(ER_UNIFORM) & np.isfinite(r2)
        assert round(null, 2) == round(k / n, 2) == round(float(r2[far].mean()), 2) == 0.11
        assert f"{k}/{n} ≈ {k / n:.2f}" in flat and "their average is about 0.11 here" in flat
        # ... and white noise through the processing, simulated: its mean r2 is the null, 99 %
        # stay below 0.17 ('What the analysis does')
        sim = _white_noise_r2(scm, filters, 20000, seed=4)
        assert abs(sim.mean() - null) < _Z1 * sim.std() / math.sqrt(sim.size)
        p = float(np.mean(sim > 0.17))
        assert p + _Z1 * math.sqrt(p * (1 - p) / sim.size) < 0.01, p
        assert "99 % of them stay below 0.17" in flat

        # ---- step 4: Min 0.2; step 5: eventRelatedPlot for a voxel ...
        view_set(v, "overlayMin", 0.2)
        spec = event_related_plot(v, 1, 1, 12, 12, 5)
        panels = {(p_.row, p_.col): p_ for p_ in spec.panels}
        assert set(panels) == {(0, 0), (1, 0)}
        assert [t.label for t in panels[(0, 0)].traces] == \
            ["TSeries"] + [f"contrast={c:g} (n=32)" for c in ER_CONTRASTS]
        assert '"contrast=25 (n=32)"' in flat
        title = panels[(1, 0)].title
        shown = re.search(r'"Voxel \((\d+),(\d+),(\d+)\): r2=([0-9.]+)"', flat)
        assert title.startswith("Voxel (12,12,5): r2=") and shown
        # (the stand-in's voxel, as the tutorial says its coordinates are)
        assert shown.groups()[:3] == ("12", "12", "5")
        assert "24 × 24 × 10 voxels of 3 mm" in flat and "voxel coordinates" in flat
        assert abs(float(title.split("=")[1]) - float(shown.group(4))) <= 0.0015
        assert [t.label for t in panels[(1, 0)].traces] == \
            [f"contrast={c:g}" for c in ER_CONTRASTS]
        np.testing.assert_allclose(panels[(1, 0)].traces[0].x, ER_TR * np.arange(17) + 0.75)
        # ... and for the ROI drawn (in the scan's voxels, as on the base 'Use current scan')
        # and saved with File > ROI > Save selected ROI(s)
        num = ops.new_roi(v, name="visual", color="yellow", xform=view_get(v, "scanSform", 1),
                          voxel_size=view_get(v, "scanVoxelSize", 1),
                          coords=er_box_coords(ER_ROI), sform_code=1.0,
                          vol2mag=view_get(v, "scanVol2mag", 1),
                          vol2tal=view_get(v, "scanVol2tal", 1))
        assert ops.save_roi(v, num, confirm=False) == os.path.join(home, "ROIs", "visual.mat")
        spec = event_related_plot(v, 1, 1, 12, 12, 5, roi=[view_get(v, "roi", num)])
        panel = {(p_.row, p_.col): p_ for p_ in spec.panels}[(1, 1)]
        assert panel.title == "visual (n=144/256)" and '"visual (n=144/256)"' in flat
        for trace, response in zip(panel.traces, ehdr[active].mean(axis=0)):
            np.testing.assert_allclose(trace.y, response, rtol=1e-6)
        # MATLAB's 'Compute error bars' (r2 above the cutoff: the same 144 voxels here)
        bars = event_related_error_bars(v, 1, "visual", 0.2)
        assert bars.n == 144
    finally:
        close_session()

    # ---- step 6's script: what it prints is what the tutorial shows, and its numbers
    capsys.readouterr()
    ns = _exec_block(EVENT_RELATED, _python_block(EVENT_RELATED, "load_roi_tseries"))
    printed = [l for l in capsys.readouterr().out.splitlines()
               if l.strip() and not l.startswith(("(", "Loading analysis: "))]
    shown = [" ".join(w) for w in _text_block(text, "visual:")]
    assert len(printed) == len(shown) == 5
    assert shown[0] == printed[0] == "visual: 144 of 256 voxels have r2 >= 0.2"
    number = r"-?\d+(?:\.\d+)?"
    for line_shown, line_printed in zip(shown[1:], printed[1:]):
        a, b = re.findall(number, line_shown), re.findall(number, line_printed)
        assert re.sub(number, "#", line_shown) == re.sub(number, "#", line_printed)
        # (two or three decimals: one unit more, for a value on a rounding edge that another
        # BLAS's last bits send the other way)
        assert np.allclose([float(x) for x in a], [float(x) for x in b], atol=0.0101)
    # part 2 is MATLAB's 'Compute error bars' (getr2timecourse): the port's function gives it,
    # and it is part 1 -- each voxel's runs divided by their mean, so the mean of the voxels'
    # percent series is the percent series of their mean (ehdr stored as float32)
    np.testing.assert_allclose(ns["est"], bars.ehdr, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(ns["ste"], bars.ehdrste, rtol=1e-9, atol=1e-12)
    assert np.abs(ns["est"] - ns["mean_response"]).max() < 1e-6
    assert (np.argmax(ns["est"], axis=1) == 3).all()                       # 'at 5.25 s'
    # against the truth: the 144 voxels' mean signal is the response scaled by 1 - lambda_t,
    # lambda_t between 0 and L (the edge voxels' losses averaged), so the estimate is the
    # expected one scaled by 1 - L/2, give or take L/2 of the response's norm through the fit's
    # row; plus the noise (as above, the mean of 144 voxels)
    n_active = int(active.sum())
    L = shift * (n_active - int(inner.sum())) / n_active
    course = np.concatenate([subject.response_course(on, c)[ER_JUNK:]
                             for on, c, _ in subject.trials])
    misfit = L / 2 * np.linalg.norm(course) * max(scale)        # (the processing's norm is 1)
    row = np.sqrt(np.diag(B)).reshape(3, hdrlen)[:, 3]
    noise = _Z * sd[:, 3] * math.sqrt(spread / n_active)
    peak = ns["est"][:, 3]
    assert np.all((1 - L) * expected[:, 3] - row * misfit - noise <= peak), peak
    assert np.all(peak <= expected[:, 3] + row * misfit + noise), peak
    # the standard errors of part 2: s from the 144 voxels' mean noise (variance between
    # rho_min sigma^2 / 144 and spread sigma^2 / 144 per frame, through the processing), the
    # sampling of s^2 (rel_sd), and the misfit's share of the residual (at most its norm)
    s = ns["ste"][:, 3] / row
    s_lo = math.sqrt(rho_min * kappa * min(scale) ** 2 * sigma ** 2 / n_active
                     * (1 - _Z1 * rel_sd)) - misfit / math.sqrt(n - k)
    s_hi = math.sqrt(spread * kappa * max(scale) ** 2 * sigma ** 2 / n_active
                     * (1 + _Z1 * rel_sd)) + misfit / math.sqrt(n - k)
    assert np.all((s_lo < s) & (s < s_hi)), (s_lo, s, s_hi)
    with capsys.disabled():
        print("\nevent-related: inner voxels within %.2f SE of the expected estimates (bound "
              "%.2f), their standard errors / the noise's %.3f (bounds %.3f-%.3f); motion "
              "compensation's displacement %.3f voxel; r2 without a response %.4f (expected "
              "%.4f, k/n %.4f), above 0.17 for white noise %.2f %%; MATLAB's model: peaks %s %%"
              % (np.abs(z).max(), _Z, ratio, lo, hi, shift, r2[far].mean(), null, k / n,
                 100 * p, np.round(100 * rel, 2).tolist()))

    # ---- a run without a stimfile: refused, with the message the tutorial quotes
    open_session(home)
    try:
        v = new_view()
        view_set(v, "stimFileName", "", 2, 1)
        view_set(v, "curGroup", "Concatenation")
        params = event_related(v, just_get_params=True, default_params=True)
        params.scanParams[0, 0].stimvolVarInfo.varname = "contrast"
        with pytest.raises(ValueError) as e:
            event_related(v, params, save=False)
        assert str(e.value).startswith(
            f"(getStimvol) This scan is a concatenation of 4 runs, but 3 stimfiles ({names[0]}, "
            f"{names[3]}, {names[4]}) were found for it")
        example = "run 2 (MotionComp scan 2, made from Raw scan 2) has no stimfile"
        assert example in str(e.value) and f'"{example}"' in flat
        assert "stimvol = {}" in str(e.value)               # (how to keep a run without events)
        # the comma of step 3: every trial in two conditions, the model rank-deficient
        view_set(v, "stimFileName", names[1], 2, 1)
        params.scanParams[0, 0].stimvolVarInfo.varname = "contrast,orientation"
        caplog.clear()
        d_comma = event_related(v, params, save=False)
        assert len(np.ravel(d_comma.stimNames)) == 5
        message = ("(getr2) Design covariance matrix (85x85) is rank 68. Using pseudo-inverse "
                   "to invert.")
        assert message in caplog.text and f'"{message}"' in flat
    finally:
        close_session()

    # ---- without mgl: the event-times file of the tutorial's first script, read as MATLAB's
    # getStimvol reads it ...
    _exec_block(EVENT_RELATED, _python_block(EVENT_RELATED, "stimtimes_s"))
    from mrpytools.core.viewget_session import _load_stimfile
    from mrpytools.io.matfile import savemat
    without = flat.split("## Without mgl", 1)[1].split("## If something goes wrong", 1)[0]
    open_session(home)
    try:
        v = new_view()
        sf = _load_stimfile(v, "run01_events.mat")
        assert str(sf.filetype) == "eventtimes"
        dims = np.array([[2, 2, 2, n_run]], float)

        def events_of(stimfile):
            return get_stimvol(MatStruct(stimfile=[stimfile], tr=ER_TR, dim=dims,
                                         junkFrames=np.array([ER_JUNK])), MatStruct())
        dd = events_of(sf)
        assert [x.tolist() for x in dd.stimvol] == [[6, 18, 34], [10, 26], [14, 30, 41]]
        assert [str(x) for x in np.ravel(dd.stimNames)] == \
            [f"contrast={c:g}" for c in ER_CONTRASTS]
        # ... the stimvol file the tutorial says holds the same events ...
        volumes = [[float(x) for x in re.findall(r"\d+", s)]
                   for s in re.findall(r"`(\[[\d, ]+\])`", without)]
        assert volumes == [[14, 26, 42], [18, 34], [22, 38, 49]]
        savemat(os.path.join(home, "Etc", "run01_stimvol.mat"),
                {"stimvol": [np.array(x) for x in volumes], "stimNames": list(dd.stimNames)})
        dv = events_of(_load_stimfile(v, "run01_stimvol.mat"))
        assert [x.tolist() for x in dv.stimvol] == [x.tolist() for x in dd.stimvol]
    finally:
        close_session()
    # ... and an event-times file per run, from the trials' onset times, linked by the
    # tutorial's second script, gives the analysis the mgl stimfiles' events and estimates --
    # its scan dialog without a varname row
    for r, (onsets, contrast, _) in enumerate(subject.trials, start=1):
        times = [(onsets[contrast == c] - 1) * ER_TR for c in ER_CONTRASTS]
        savemat(os.path.join(home, "Etc", f"run0{r}_events.mat"),
                {"mylog": {"stimtimes_s": [np.asarray(t, float) for t in times]},
                 "stimNames": [f"contrast={c:g}" for c in ER_CONTRASTS]})
    _exec_block(EVENT_RELATED, _python_block(EVENT_RELATED, '"stimFileName"'))
    open_session(home)
    try:
        v = new_view()
        assert [os.path.basename(str(np.ravel(view_get(v, "stimFileName", s, 1))[0]))
                for s in range(1, 5)] == [f"run0{r}_events.mat" for r in range(1, 5)]
        view_set(v, "curGroup", "Concatenation")
        params = event_related(v, just_get_params=True, default_params=True)
        sp = params.scanParams[0, 0]
        assert "varname" not in sp.stimvolVarInfo and "varname" not in sp
        d2 = event_related(v, params, save=False)
        for got, want in zip([np.sort(np.ravel(x)) for x in d2.stimvol], subject.stimvol()):
            assert np.array_equal(got, want)
        assert np.allclose(np.asarray(d2.ehdr, float), ehdr, atol=1e-5, equal_nan=True)
    finally:
        close_session()


# ----------------------------------------------------------------------------------------------
# tutorial 5: GLM analysis (GLM_v2) -- what it names, its steps, scripts and claims
# ----------------------------------------------------------------------------------------------
GLM_TUTORIAL = os.path.join(TUTORIALS, "05_glm.md")
#: the dialogs of Analysis > GLM analysis (v2), in their order (dialogs.py)
GLM_TITLES = dict(glm="GLM parameters", hrf="Set model HRF parameters",
                  scan="Set Scan Parameters", design="Set design parameters",
                  stats="Statistics Menu (Contrasts, parametricT-tests and F-tests)",
                  advanced="Advanced Statistics Menu")
#: the tutorial's answers in the dialogs of steps 1 and 2 (the rest: the dialogs' defaults)
GLM_CONTRASTS = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 1]])
GLM_RESTRICTION = np.array([[1.0, -1, 0], [1, 1, -2]])
GLM_ANSWERS = [(GLM_TITLES["glm"], {}), (GLM_TITLES["hrf"], {}), (GLM_TITLES["scan"], {}),
               (GLM_TITLES["design"], {"numberContrasts": 4.0, "numberFtests": 1.0}),
               (GLM_TITLES["stats"], {"contrasts": GLM_CONTRASTS, "fTest_1": "contrast effect",
                                      "restriction_1": GLM_RESTRICTION, "fweAdjustment": 1.0,
                                      "showAdvancedStatisticMenu": 1.0}),
               (GLM_TITLES["advanced"], {"outputStatistic": 1.0})]
#: the voxel the tutorial clicks in `visual` (the stand-in's coordinates, as tutorial 4's)
GLM_VOXEL = (12, 12, 5)


class _Dialogs:
    """Scripted answers for ``mlr.ui``'s dialogs (tests/test_glmv2_dialogs.py's Script): a list
    of (title, answer) in the order the dialogs must come -- the answer a dict of fields on top
    of the dialog's defaults, or 'cancel' / 'close' -- and the answers of the lists. Records each
    dialog's (title, paramsInfo) and each list's title."""

    def __init__(self, ui, answers, lists=()):
        self.answers, self.lists, self.seen, self.list_titles = list(answers), list(lists), [], []
        self.ui = ui
        ui.params_dialog = self.params_dialog
        ui.select_from_list = self.select_from_list

    def params_dialog(self, title, info, defaults=None, **kwargs):
        from mrpytools.core.paramsinfo import defaults_of, note_dialog_end, parse_params_info
        assert self.answers, f"unexpected dialog {title!r}"
        want, answer = self.answers.pop(0)
        assert title == want, f"dialog {title!r} where the tutorial has {want!r}"
        self.seen.append((title, info))
        if answer in ("cancel", "close"):
            note_dialog_end("cancel" if answer == "cancel" else "window")
            return None
        values = defaults_of(parse_params_info(info))
        values.update(defaults or {})
        values.update(answer or {})
        note_dialog_end("ok")
        return values

    def select_from_list(self, title, items, preselected=None, **kwargs):
        self.list_titles.append(title)
        assert self.lists, f"unexpected list {title!r}"
        return self.lists.pop(0)

    def info(self, title, k=-1):
        return [i for t, i in self.seen if t == title][k]

    def done(self):
        """Every answer used; the interface's own dialogs back."""
        for name in ("params_dialog", "select_from_list"):
            self.ui.__dict__.pop(name, None)
        assert not self.answers and not self.lists, (self.answers, self.lists)


def _visible_rows(info):
    """The rows a dialog shows (paramsInfo entries without 'visible=0'), by name, in order."""
    return [row[0] for row in info if "visible=0" not in [x for x in row if isinstance(x, str)]]


def _glm_session(scratch_home, motion_compensated=False):
    """Tutorial 5's session (tests/_tutorial_data.py EventRelatedSubject(late=True)): the runs in
    Raw/TSeries, mrSession.mat by mr_init (8 junk frames), the stimfiles in Etc, then tutorial 4's
    script of steps 1 to 3 -- the links, the concatenation, erAnal -- on the runs of Raw: the
    synthetic subject does not move, and motion compensation would add what the tutorial warns
    of (step 4): its estimates follow the strong responses a little (Freire and Mangin 2001), and
    resampling the frames with them gives the voxels at intensity edges a stimulus-locked change.
    On this session, motion-compensated with tutorial 2's settings and analysed as step 6's script
    does (checked 2026-12-06), 7.0-9.5 % of the voxels without a response pass p < 0.05 in its six
    tests (4.8-5.4 % without motion compensation) and FDR's false share is 11-24 % (2-7 %), which
    the checks of the null voxels below must not see (``motion_compensated``: tutorial 2's script
    first, and the concatenation of MotionComp, for the test of that claim). Then the ROIs visual
    (tutorial 4) and late (this tutorial, step 5), saved. Returns (subject, home)."""
    from _tutorial_data import ER_JUNK, ER_ROI, LATE_ROI, EventRelatedSubject, er_box_coords
    from mrpytools.core.mlr import close_session, open_session
    from mrpytools.core.mrinit import mr_init
    from mrpytools.core.view import new_view, view_get, view_set
    from mrpytools.roi import ops
    subject = EventRelatedSubject(late=True)
    home = os.path.expanduser(ER_HOME)
    for sub in ("Raw", os.path.join("Raw", "TSeries"), "Etc"):
        os.makedirs(os.path.join(home, sub))
    subject.write_runs(os.path.join(home, "Raw", "TSeries"), [f"run0{k}.nii" for k in range(1, 5)])
    sp, gp = mr_init(home_dir=home, just_get_params=True, default_params=True)
    sp["description"], sp["subject"] = "Contrast response", "s0123"
    gp["description"] = [f"contrast {k}" for k in range(1, 5)]
    gp["junkFrames"] = [ER_JUNK] * 4
    gp["nFrames"] = np.ravel(gp["totalFrames"]) - ER_JUNK
    mr_init(sp, gp, home_dir=home)
    subject.write_stimfiles(os.path.join(home, "Etc"))
    if motion_compensated:
        _exec_block(MOTION, _python_block(MOTION, "motion_comp"),
                    replace=("~/data/s012320261204", ER_HOME))
        _exec_block(EVENT_RELATED, _python_block(EVENT_RELATED, "concat_tseries"))
    else:
        _exec_block(EVENT_RELATED, _python_block(EVENT_RELATED, "concat_tseries"),
                    replace=('"MotionComp"', '"Raw"'))
    open_session(home)
    try:
        v = new_view()
        view_set(v, "curGroup", "Concatenation")
        for name, region, color in (("visual", ER_ROI, "yellow"), ("late", LATE_ROI, "green")):
            num = ops.new_roi(v, name=name, color=color, xform=view_get(v, "scanSform", 1),
                              voxel_size=view_get(v, "scanVoxelSize", 1),
                              coords=er_box_coords(region), sform_code=1.0,
                              vol2mag=view_get(v, "scanVol2mag", 1),
                              vol2tal=view_get(v, "scanVol2tal", 1))
            ops.save_roi(v, num, confirm=False)
    finally:
        close_session()
    return subject, home


def _overlays(v, scan=1):
    """The current analysis' overlays: name -> the scan's map (float)."""
    from mrpytools.core.view import view_get
    return {o.name: np.asarray(as_cell_items(o.data)[scan - 1], float)
            for o in view_get(v, "analysis").overlays}


def _glm_truth(subject, filters, late):
    """The percent series of a responding voxel of ``late`` (else visual) without noise, processed
    as concatTSeries processed the runs (each run's baseline 120, responses on it), and each run's
    scale 120 / its processed mean (the noise's, in percent: sigma times it)."""
    from _tutorial_data import ER_JUNK, LATE_AMPLITUDES, LATE_DELAY
    kw = dict(amplitudes=LATE_AMPLITUDES, delay=LATE_DELAY) if late else {}
    signal = [120.0 * (1 + subject.response_course(on, c, **kw) / 100.0)
              for on, c, _ in subject.trials]
    means = _processed_means(signal, filters, ER_JUNK)
    return _percent(_concat_runs(signal, filters, ER_JUNK)), [120.0 / m for m in means]


def _peaks(hrf, betas):
    """The peak of each EV's modelled response, ``hrf`` (samples x components) times its betas
    (EVs x components), and its sample (0-based)."""
    resp = np.asarray(hrf, float) @ np.asarray(betas, float).T
    return resp.max(axis=0), resp.argmax(axis=0)


def _numbers(line):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", line)]


def _same_numbers(shown, computed, where):
    """The numbers of a line the tutorial shows against the line computed: the same text around
    them, each number within one unit of its last shown digit (another BLAS's last bits may move
    a value across a rounding edge); whole numbers (counts) exactly."""
    pattern = r"-?\d+(?:\.\d+)?(?:e-?\d+)?"
    assert re.sub(pattern, "#", shown) == re.sub(pattern, "#", computed), (where, shown, computed)
    for a, b in zip(re.findall(pattern, shown), re.findall(pattern, computed)):
        if "." in a or "e" in a:
            digits = len(a.split(".")[1].split("e")[0]) if "." in a else 0
            assert abs(float(a) - float(b)) <= 1.01 * 10.0 ** -digits or (
                "e" in a and float(a) == float(b)), (where, shown, computed)
        else:
            assert a == b, (where, shown, computed)


# --- what the analysis' statistics give, written out from the MATLAB sources and the truth
def _mlab_true_nulls_least_squares(s):
    """estimateNumberTrueH0.m's 'Least Squares' (Hsueh et al. 2003) for the sorted p values
    ``s``, transcribed: (numberTrueH0, lambda), lambda None where MATLAB's find gives nothing."""
    m = s.size
    i = np.arange(1, m + 1, dtype=float)
    beta = np.cumsum(i) / i ** 2
    x, y = s - beta, i - m * beta
    m0 = min(float(np.sum(x * y) / np.sum(x ** 2)), float(m))
    below = np.flatnonzero((m + 1 - i) / (1 - s) < m0)
    return m0, (float(s[below[0]]) if below.size else None)


def _mlab_adjusted(p, kind):
    """transformStatistic.m's adjusted p of one map (NaN: no test) with the dialogs' default
    methods, transcribed from the MATLAB sources: 'fdr' -- fdrAdjust's 'Adaptive Step-up',
    linearStepUpFdr with min(ceil(numberTrueH0), m) / m, made monotonic from the largest p --,
    'fwe' -- fweAdjust's 'Adaptive Step-down', Holm's p (1 + lambda) min(m - i + 1,
    numberTrueH0) made monotonic from the smallest (m and 0 when lambda is empty) --, bounded by
    1; numberTrueH0 and lambda by 'Least Squares'."""
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    order = np.argsort(p[ok], kind="stable")
    s = p[ok][order]
    m = s.size
    i = np.arange(1, m + 1, dtype=float)
    m0, lam = _mlab_true_nulls_least_squares(s)
    if kind == "fdr":
        q = np.minimum(s * m / i * (min(math.ceil(m0), m) / m), 1.0)
        q = np.minimum.accumulate(q[::-1])[::-1]
    else:
        if lam is None:
            m0, lam = float(m), 0.0
        q = np.minimum(np.maximum.accumulate(s * (1 + lam) * np.minimum(m - i + 1, m0)), 1.0)
    flat = np.empty(m)
    flat[order] = q
    out = np.full(p.shape, np.nan)
    out[ok] = flat
    return out


def _ncf_sf(f, d1, d2, lam):
    """P(F > f) under the noncentral F(d1, d2, lam): the Poisson mixture of central F's,
    sum_j Pois(j; lam / 2) P(Beta(d1/2 + j, d2/2) > d1 f / (d1 f + d2)) (specfun's betainc)."""
    from mrpytools import specfun
    x = d1 * f / (d1 * f + d2)
    total, j = 0.0, 0
    while j <= lam / 2 + 10 * math.sqrt(lam / 2 + 1) + 10:
        w = math.exp(-lam / 2 + j * math.log(lam / 2) - math.lgamma(j + 1)) if lam > 0 \
            else float(j == 0)
        total += w * float(specfun.betainc(x, d1 / 2 + j, d2 / 2, "upper"))
        j += 1
    return total


def _f_quantile(alpha, d1, d2):
    """The F(d1, d2) value whose upper tail is ``alpha`` (bisection on specfun's fcdf)."""
    from mrpytools import specfun
    lo, hi = 0.0, 1000.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if float(specfun.fcdf(mid, d1, d2, "upper")) > alpha else (lo, mid)
    return hi


def _glm_expect(scm, y, scales, S, noise=1.0):
    """What the analysis computes, on average, for a series whose processed noise-free part is
    ``y`` and whose raw noise is white (ER_NOISE on a baseline of 120, times ``noise`` in
    variance -- 1/n for the mean of n voxels --, each run's part scaled by ``scales``), through
    the processing S, fitted with ``scm``: ``b`` the noise-free estimates, ``cov`` their noise
    covariance, ``sigma`` the analysis' covariance per unit s2 (G X'SX G), ``s2n`` and
    ``misfit`` the noise's and the misfit's parts of E[s2] = E[RSS] / tr(RS) (``trrv``), ``s2sd``
    the SD of s2 (the noise's quadratic form and its cross term with the misfit), ``rdf``
    Satterthwaite's degrees of freedom, ``r2`` 1 - E[RSS] / E[TSS] (for E[r2])."""
    from _tutorial_data import ER_NOISE
    n = scm.shape[0]
    pinv = np.linalg.pinv(scm)
    R = np.eye(n) - scm @ pinv
    d = np.repeat(np.asarray(scales, float), n // len(scales))
    V = noise * (100 * ER_NOISE / 120.0) ** 2 * d[:, None] * S * d[None, :]
    RS, RV = R @ S, R @ V
    trrv = float(np.trace(RS))
    G = np.linalg.inv(scm.T @ scm)
    res = R @ y
    rss = float(res @ res) + float(np.trace(RV))
    return dict(b=pinv @ y, cov=pinv @ V @ pinv.T, sigma=G @ scm.T @ S @ scm @ G,
                s2n=float(np.trace(RV)) / trrv, misfit=float(res @ res) / trrv, trrv=trrv,
                s2sd=math.sqrt(2 * float(np.trace(RV @ RV)) + 4 * float(res @ V @ res)) / trrv,
                rdf=trrv ** 2 / float(np.trace(RS @ RS)),
                r2=1 - rss / (float(y @ y) + float(np.trace(V))))


def _expected_t(e, c):
    """The T a contrast ``c`` has on average (_glm_expect's ``e``: its value over its standard
    error with E[s2]), and the SD of T around it (the noise's share of s2; s2's own spread, which
    moves T by half its relative size)."""
    s2 = e["s2n"] + e["misfit"]
    t = float(c @ e["b"]) / math.sqrt(float(c @ e["sigma"] @ c) * s2)
    return t, math.sqrt(e["s2n"] / s2 + (t * e["s2sd"] / (2 * s2)) ** 2)


def _expected_or_t(e, c, n_hrf, rng, draws=20000):
    """The mean and SD of the 'Or' T of a contrast ``c`` on ``n_hrf`` components -- the T whose
    two-sided p is the F-test's (statistics.py t_equivalent_of_f) -- by simulating its F: the
    noncentral chi-square of the contrast's rows (noncentrality from _glm_expect's ``e``), in
    the analysis' units (``kappa``), over s2 (the misfit plus the noise's chi-square)."""
    from mrpytools.analysis.glmv2.statistics import t_equivalent_of_f
    rows = np.kron(np.asarray(c, float)[None, :], np.eye(n_hrf))
    cov = rows @ e["cov"] @ rows.T
    rb = rows @ e["b"]
    lam = float(rb @ np.linalg.solve(cov, rb))
    kappa = float(np.trace(np.linalg.solve(rows @ e["sigma"] @ rows.T, cov))) / n_hrf
    s2 = e["s2n"] + e["misfit"]
    nu = e["rdf"]
    denominator = (e["misfit"] + e["s2n"] * rng.chisquare(nu, draws) / nu) / s2
    f = kappa / s2 * rng.noncentral_chisquare(n_hrf, lam, draws) / n_hrf / denominator
    t = np.asarray(t_equivalent_of_f(f, float(n_hrf), nu), float)
    return float(t.mean()), float(t.std())


def test_glm_hrf_claims():
    """'What the analysis does' on the HRF: hrfDoubleGamma's default model (at 0.05 s, from 0)
    starts about a second after the event (2 % of its peak at 1 s, 20 % at 2 s), peaks at 5 s
    (x - 1), crosses zero after 12 s, is deepest at about 16 s and within 0.5 % of its peak of
    zero after 30 s; its values at the frames add up to 1 and its maximum (maxModelHrf, the
    response's peak per unit estimate) is 0.316 at a TR of 1.5 s; the sampled peak is at 5.25 s."""
    from mrpytools.analysis.glmv2.hrf import hrf_double_gamma
    text = _flat_prose(_read(GLM_TUTORIAL))
    p, h = hrf_double_gamma(None, 0.05, 0.0, True)
    h = np.ravel(h)
    t = 0.05 * np.arange(h.size)
    peak = h.max()
    assert abs(t[h.argmax()] - 5.0) < 0.051 and p.x - 1 == 5.0
    assert 0.01 < np.interp(1.0, t, h) / peak < 0.03 and 0.15 < np.interp(2.0, t, h) / peak < 0.25
    crossing = t[np.flatnonzero((h[:-1] > 0) & (h[1:] <= 0))[0] + 1]
    assert 12.0 <= crossing < 12.2 and abs(t[h.argmin()] - 16.0) < 0.5
    assert np.abs(h[t > 30]).max() < 0.005 * peak
    p15, h15 = hrf_double_gamma(None, 1.5, 0.75, True)
    assert abs(float(np.sum(h15)) - 1) < 1e-6 and round(float(p15.maxModelHrf), 3) == 0.316
    assert 0.75 + 1.5 * int(np.argmax(h15)) == 5.25
    for claim in ("peaks at 5 s, falls below zero after 12 s", "deepest at about 16 s",
                  "back near zero after 30 s", "(0.316 at a TR of 1.5 s)"):
        assert claim in text, claim
    # the undershoot: the negative gamma function peaks at y - 1 = 15 s, the HRF deepest later
    assert p.y - 1 == 15.0 and 15.5 < t[h.argmin()] < 16.5
    assert "(16: at 15 s; the HRF, the difference of the two, is deepest a little later, at " \
           "about 16 s)" in text
    # an estimate is the sum over the frames: its peak per unit, maxModelHrf, grows with the TR
    for tr, shown in ((1.0, 0.21), (2.0, 0.42)):
        p_tr, _ = hrf_double_gamma(None, tr, tr / 2, True)
        assert round(float(p_tr.maxModelHrf), 2) == shown
    assert "the HRF's maximum is 0.21 at a TR of 1 s, 0.42 at 2 s" in text and \
        "`params.hrfParams.maxModelHrf`" in text


def test_glm_adjustment_claims():
    """Step 2's MATLAB note on the adjusted p: thresholded at q, an adjusted p map is its
    method's findings at level q -- except 'Two-stage Step-up', whose first stage runs at
    trueNullsEstimationThreshold (its map changes with it), unlike 'Adaptive Step-up' with
    'Least Squares'; and the dialogs' Return is OK (gui/paramsdialog.py), as step 1 says."""
    from mrpytools.analysis.glmv2.adjust import fdr_adjust
    text = _flat_prose(_read(GLM_TUTORIAL))
    rng = np.random.default_rng(3)
    p = np.concatenate([rng.uniform(size=900), rng.uniform(0, 1e-3, size=100)])
    maps = {}
    for method in ("Two-stage Step-up", "Adaptive Step-up"):
        maps[method] = [fdr_adjust(p, MatStruct(fdrMethod=method, trueNullsEstimationThreshold=q,
                                                fdrAssumption="Independence/Positive dependence",
                                                trueNullsEstimationMethod="Least Squares"))
                        for q in (0.05, 0.2)]
    assert np.abs(maps["Two-stage Step-up"][0] - maps["Two-stage Step-up"][1]).max() > 1e-3
    np.testing.assert_array_equal(*maps["Adaptive Step-up"])
    assert "the adjusted p of every method but 'Two-stage Step-up', thresholded at q, gives that " \
           "method's findings at level q" in text
    assert "In a modal dialog Return is OK" in _read(os.path.join(SRC, "gui", "paramsdialog.py"))
    assert "Return clicks OK: to go from one field to the next, use Tab or the mouse" in text


def test_glm_names_what_the_code_has(scratch_home, headless_ui):
    """Tutorial 5's dialogs as it describes them, answered as it says: their titles and order,
    each field table in the dialog's order (the rows the dialog shows), the conditional rows it
    names, the messages it quotes (the conditions found, the contrasts' and the restriction
    matrix's orthogonality -- the dialog comes back --, a not-ported option, one-sided 'Or'
    tests), Show Design's two windows and labels, the derivative's two rows, the deconvolution's
    and the boxcar's dialogs, the contrast names, and the params the answers give."""
    from mrpytools.analysis.glmv2 import dialogs as D
    from mrpytools.analysis.glmv2.design import make_contrast_names
    from mrpytools.core.mlr import close_session, open_session
    from mrpytools.core.view import new_view, view_get, view_set
    text = _read(GLM_TUTORIAL)
    flat = _flat_prose(text)
    _, home = _glm_session(scratch_home)
    open_session(home)
    try:
        v = new_view()
        view_set(v, "curGroup", "Concatenation")
        headless_ui.calls.clear()
        dialogs = _Dialogs(headless_ui, GLM_ANSWERS)
        params = D.glm_analysis_gui(v)
        dialogs.done()
        assert [t for t, _ in dialogs.seen] == list(GLM_TITLES.values())
        for title in GLM_TITLES.values():
            assert f'"{title}"' in flat, title
        # (one scan: no list; its title is the tutorial's)
        assert '"Select scans to analyse"' in flat and \
            "Select scans to analyse" in _read(os.path.join(SRC, "analysis", "glmv2", "dialogs.py"))
        headings = dict(glm="### The first dialog", hrf="### The HRF's dialog",
                        scan="### The scan's dialog", design="### The design",
                        stats="### The tests", advanced="### The corrections")
        for key, heading in headings.items():
            rows = _visible_rows(dialogs.info(GLM_TITLES[key]))
            assert _table_names(text, heading) == rows, (key, rows)
        # the scan dialog's rows that other stimfiles or scan lists give, named in the text
        source = _read(os.path.join(SRC, "analysis", "glmv2", "dialogs.py"))
        for row in ("taskNum", "phaseNum", "projectOutGlobalComponent", "sameForNextScans"):
            assert f'"{row}"' in source and row in flat, row
        # the messages of the design dialog and of the statistics menu
        for message in ("Getting number of conditions from scan 1", "3 conditions found"):
            assert message in headless_ui.messages and f'"{message}"' in flat, message
        warning = "(getGlmTestParamsGUI) Contrasts are not pairwise orthogonal."
        assert warning in headless_ui.warnings and f'"{warning}"' in flat
        # what the answers give
        np.testing.assert_array_equal(np.asarray(params.contrasts, float), GLM_CONTRASTS)
        (restriction,) = as_cell_items(params.restrictions)
        np.testing.assert_array_equal(np.asarray(restriction, float), GLM_RESTRICTION)
        assert [str(x) for x in np.ravel(params.fTestNames)] == ["contrast effect"]
        assert (float(params.fweAdjustment), float(params.fdrAdjustment),
                float(params.outputStatistic), params.fweMethod, params.fdrMethod,
                params.alphaContrastOverlay, float(params.statisticalThreshold),
                params.trueNullsEstimationMethod, params.tTestSide) == \
            (1.0, 1.0, 1.0, "Adaptive Step-down", "Adaptive Step-up", "FDR", 0.05,
             "Least Squares", "Both")
        sp = params.scanParams[0, 0]
        assert (sp.varname, float(sp.segmentNum), float(sp.highpassDesign),
                float(sp.acquisitionDelay), sp.stimDurationMode, sp.subsetBox) == \
            ("contrast", 1.0, 1.0, 0.75, "Event-related", "[1 24;1 24;1 10]")
        assert [str(x) for x in params.EVnames] == ["contrast=25", "contrast=50", "contrast=100"]
        np.testing.assert_array_equal(np.asarray(sp.stimToEVmatrix, float), np.eye(3))
        assert params.saveName == "GLM" and params.hrfModel == "hrfDoubleGamma"
        assert params.analysisVolume == "Whole volume"
        hrf = dialogs.info(GLM_TITLES["hrf"])
        display = [r for r in hrf if r[0] == "displayHRF"][0]
        assert display.count("buttonString=Display HRF") == 1
        # (Display HRF: the model at the frame times -- the middle of each frame -- in a figure
        # of its own, 'hrfDoubleGamma')
        from mrpytools.analysis.glmv2.hrf import model_hrf_figure
        arg = display[display.index("callbackArg") + 1]
        assert list(arg[1:]) == [1.5, 0.75]
        spec = model_hrf_figure(MatStruct(x=6.0, y=16.0, z=6.0, includeDerivative=0.0), *arg)
        x_ = np.asarray(spec.panels[0].traces[0].x)
        assert spec.name == "hrfDoubleGamma" and np.allclose(x_, 0.75 + 1.5 * np.arange(x_.size))
        assert [(r[0], float(r[1])) for r in hrf if r[0] in "xyz"] == \
            [("x", 6.0), ("y", 16.0), ("z", 6.0)]
        # the condition rows: '=' written '_eq_', each row its own EV; the help's wording
        design = {r[0]: r for r in dialogs.info(GLM_TITLES["design"])}
        for k, name in enumerate(("contrast_eq_25", "contrast_eq_50", "contrast_eq_100")):
            np.testing.assert_array_equal(np.ravel(design[name][1]), np.eye(3)[k])
        assert float(design["numberContrasts"][1]) == 3 and float(design["numberFtests"][1]) == 0
        assert float(design["acquisitionDelay"][1]) == 0.75
        assert "buttonString=Show Design" in design["showDesign"]
        # Show Design: the two windows, the column labels, the transitions
        row = design["showDesign"]
        from mrpytools.core.paramsinfo import defaults_of, parse_params_info
        callback = row[row.index("callback") + 1]
        values = defaults_of(parse_params_info(dialogs.info(GLM_TITLES["design"])))
        figures, matrix = callback(values)
        assert [f.spec.name for f in headless_ui.figures[-2:]] == \
            ["plotExperimentalDesign", "plotDesignMatrix"]
        assert f'"{figures.name}"' in flat and f'"{matrix.name}"' in flat
        labels = [t.text for t in matrix.panels[0].texts]
        assert labels[0] == "contrast=25 - Component 1" and len(labels) == 3
        assert "'contrast=25 - Component 1'" in flat
        assert len(matrix.panels[0].hlines) == 3 and matrix.panels[0].hlines[0][2] == "--"
        # stimDurationMode 'Block' (the guidance after the design table): an event lasts until
        # the next event of any condition in its run (each run's last event aside)
        from mrpytools.analysis.eventrelated import load_scan
        from mrpytools.analysis.stimvol import get_stimvol
        g = view_get(v, "groupNum", "Concatenation")
        block = get_stimvol(load_scan(v, 1, g, 0), MatStruct(
            varname="contrast", stimDurationMode="Block", supersamplingMode="Set value",
            designSupersampling=1.0, estimationSupersampling=1.0))
        onsets = [np.ravel(x) for x in block.stimvol]
        durations = [np.ravel(x) for x in block.stimDurations]
        every = np.sort(np.concatenate(onsets))
        for lo, hi in np.asarray(view_get(v, "concatInfo", 1, g).runTransition):
            run = every[(every >= lo) & (every <= hi)]
            for start, following in zip(run[:-1], run[1:]):
                (duration,) = [dur[ons == start][0] for ons, dur in zip(onsets, durations)
                               if np.any(ons == start)]
                assert duration == following - start
        assert "each event then lasts until the next event of any condition, so the rest blocks " \
               "need events of their own too, the last one included" in flat
        # the contrast names (step 2)
        names = make_contrast_names(GLM_CONTRASTS, params.EVnames)
        assert names[2:] == ["contrast=100", "contrast=25 VS contrast=100"]
        assert make_contrast_names([[1, 0, -1]], params.EVnames) == [names[3]]
        assert f"'{names[3]}'" in flat and "'contrast=100'" in flat

        # a restriction matrix whose rows are not orthogonal: the warning, the dialog again
        headless_ui.calls.clear()
        stats = dict(GLM_ANSWERS[4][1], restriction_1=np.array([[1.0, -1, 0], [0, 1, -1]]))
        dialogs = _Dialogs(headless_ui, GLM_ANSWERS[:4] + [(GLM_TITLES["stats"], stats)]
                           + GLM_ANSWERS[4:])
        assert D.glm_analysis_gui(v) is not None
        dialogs.done()
        refusal = "(getGlmTestParamsGUI) Contrasts for restriction matrix 1 are not pairwise " \
                  "orthogonal."
        assert refusal in headless_ui.warnings and f'"{refusal}"' in flat
        assert '"(getGlmTestParamsGUI) Contrasts for restriction matrix … are not pairwise ' \
               'orthogonal."' in flat
        # an option not ported: the warning, the dialog again with it reset
        headless_ui.calls.clear()
        dialogs = _Dialogs(headless_ui, [(GLM_TITLES["glm"], {"spatialSmoothing": 1.0})]
                           + GLM_ANSWERS)
        p = D.glm_analysis_gui(v)
        dialogs.done()
        assert float(p.spatialSmoothing) == 0 and headless_ui.warnings[0] == \
            "(glmAnalysisGUI) Spatial smoothing (spatialSmoothing > 0) is not ported yet"
        assert '"… is not ported yet"' in flat

        # the HRF with its derivative: two more rows in the statistics menu; one side refused
        headless_ui.calls.clear()
        stats = dict(GLM_ANSWERS[4][1], tTestSide="Right")
        dialogs = _Dialogs(headless_ui, [GLM_ANSWERS[0],
                                         (GLM_TITLES["hrf"], {"includeDerivative": 1.0})]
                           + GLM_ANSWERS[2:4]
                           + [(GLM_TITLES["stats"], stats),
                              (GLM_TITLES["stats"], dict(stats, tTestSide="Both")),
                              GLM_ANSWERS[5]])
        p = D.glm_analysis_gui(v)
        dialogs.done()
        one_sided = ("(getTestParamsGUI) One-sided T-tests on several EV components with 'Or' "
                     "combination are not implemented")
        assert one_sided in headless_ui.warnings and f'"{one_sided}"' in flat
        rows = _visible_rows(dialogs.info(GLM_TITLES["stats"]))
        assert _table_names(text, "### The HRF with its derivative") == \
            ["componentsToTest", "componentsCombination"]
        assert rows[rows.index("restriction_1") + 1:rows.index("fdrAdjustment")] == \
            ["componentsToTest", "componentsCombination"]
        assert p.componentsCombination == "Or"
        np.testing.assert_array_equal(np.ravel(p.componentsToTest), [1, 1])

        # deconvolution and boxcar: their dialogs. The deconvolution's design starts with no
        # contrasts and no F-test, and then the statistics menu does not come (nothing is
        # tested); with numberFtests 1 it comes, its restriction matrix (EVs - 1) x EVs
        for model, title, rows in (("hrfDeconvolution", "Set Deconvolution parameters",
                                    ["description", "hdrlenS"]),
                                   ("hrfBoxcar", "Set Boxcar parameters",
                                    ["description", "delayS", "durationS"])):
            first = [(GLM_TITLES["glm"], {"hrfModel": model}), (title, {}), GLM_ANSWERS[2]]
            if model == "hrfDeconvolution":
                dialogs = _Dialogs(headless_ui, first + [(GLM_TITLES["design"], {})])
                p = D.glm_analysis_gui(v)
                dialogs.done()
                design = {r[0]: r for r in dialogs.info(GLM_TITLES["design"])}
                assert float(design["numberContrasts"][1]) == 0 == \
                    float(design["numberFtests"][1])
                assert all(np.size(r) == 0 for r in as_cell_items(p.get("restrictions"))) and \
                    float(p.numberFtests) == 0 and float(p.numberContrasts) == 0
                assert "with both at 0 the statistics menu is skipped and nothing is tested: " \
                       "set numberFtests to 1" in flat
                answers = first + [(GLM_TITLES["design"], {"numberFtests": 1.0}),
                                   (GLM_TITLES["stats"], {"fTest_1": "contrast effect",
                                                          "restriction_1": GLM_RESTRICTION})]
            else:
                answers = first + [(GLM_TITLES["design"], dict(GLM_ANSWERS[3][1])),
                                   (GLM_TITLES["stats"], {})]
            dialogs = _Dialogs(headless_ui, answers)
            p = D.glm_analysis_gui(v)
            dialogs.done()
            info = dialogs.info(title)
            assert [r[0] for r in info] == rows and f'"{title}"' in flat
            if model == "hrfDeconvolution":
                assert float(info[1][1]) == 25.0 and int(np.ceil(25 / 1.5)) == 17
                restriction = {r[0]: r for r in dialogs.info(GLM_TITLES["stats"])}["restriction_1"]
                assert np.asarray(restriction[1]).shape == (2, 3)
                (given,) = as_cell_items(p.restrictions)
                np.testing.assert_array_equal(np.asarray(given, float), GLM_RESTRICTION)
                assert np.asarray(p.componentsToTest).size == 17 and \
                    p.componentsCombination == "Or"
            else:
                assert (float(info[1][1]), float(info[2][1])) == (0.0, 1.5)
        # the interrogators' popup at the bottom of the window, titled so, and what it lists
        assert '"Interrogator"' in flat and \
            '["Interrogator"]' in _read(os.path.join(SRC, "gui", "mainwindow.py"))
        from mrpytools.gui.logic import interrogator_choices
        listed = re.findall(r"(?m)^- \*\*(\w+)\*\* ", text) + ["glmPlot", "glmContrastPlot"]
        assert len(listed) == 11 and set(listed) <= set(interrogator_choices()), listed
        # step 6: another variable's conditions from the scan dialog's first field -- the
        # script's commented lines, which give the scan dialog's supersampling defaults too:
        # with a varname alone the scan gets 'Automatic' (convertOldGlmParams), which says so
        # for mgl stimfiles without changing the model
        code, _ = _python_block(GLM_TUTORIAL, '"saveName": "GLM_script"')
        comment = re.search(r'(?ms)^# design\["scanParams"\] = (\[.*?\}\])\)?$', code)
        given = ast.literal_eval(re.sub(r"(?m)^#\s*", "", comment.group(1)))
        assert given == [{"varname": "orientation", "supersamplingMode": "Set value",
                          "designSupersampling": 1, "estimationSupersampling": 1}]
        off_tr = ("(getStimvol) off TR stim onset is not supported for mgl or afni files. "
                  "Forcing stim on (sub)sample onset")
        headless_ui.calls.clear()
        p = D.glm_analysis_gui(v, {"scanParams": given}, default_params=True)
        assert [str(x) for x in p.EVnames] == ["orientation=0", "orientation=90"]
        assert p.scanParams[0, 0].supersamplingMode == "Set value"
        assert off_tr not in headless_ui.messages
        p = D.glm_analysis_gui(v, {"scanParams": [{"varname": "orientation"}]},
                               default_params=True)
        assert [str(x) for x in p.EVnames] == ["orientation=0", "orientation=90"]
        assert p.scanParams[0, 0].supersamplingMode == "Automatic"
        assert off_tr in headless_ui.messages and f'"{off_tr}"' in flat
        # ... a saveName given is kept (only Recompute starts from the analysis' own name); a
        # name that is not a MATLAB variable name is refused before anything is computed
        assert D.glm_analysis_gui(v, {"saveName": "GLM_script"}, default_params=True).saveName \
            == "GLM_script"
        from mrpytools.analysis.glmv2.analysis import glm_analysis
        refused = glm_analysis(v, {"saveName": "GLM script"}, just_get_params=True,
                               default_params=True)
        with pytest.raises(ValueError) as e:
            glm_analysis(v, refused, save=False)
        assert str(e.value).startswith("(glmAnalysis) The analysis cannot be saved under the "
                                       "name 'GLM script' (params.saveName): ")
        assert str(e.value).endswith("Nothing was computed")
        assert '"GLM script", with its space, is refused before anything is computed' in flat
        # ... and a restriction matrix given there gets the dialog's check: rows that are not
        # pairwise orthogonal end the script after the dialog's message
        headless_ui.calls.clear()
        assert glm_analysis(v, {"numberFtests": 1, "restrictions": [[[1, -1, 0], [0, 1, -1]]]},
                            just_get_params=True, default_params=True) is None
        assert "(getGlmTestParamsGUI) Contrasts for restriction matrix 1 are not pairwise " \
               "orthogonal." in headless_ui.warnings
        assert "(glmAnalysis) GLM analysis cancelled" in headless_ui.messages
        assert "restriction matrices given in `design` (step 6) go through this check too" in flat
        # ... while one set on params afterwards is checked by the driver: independent rows
        p = glm_analysis(v, {"saveName": "GLM_rank"}, just_get_params=True, default_params=True)
        p.restrictions = [[[1, -1, 0], [0, 1, -1], [1, 0, -1]]]
        p.numberFtests = 1
        with pytest.raises(ValueError) as e:
            glm_analysis(v, p, save=False)
        assert "): its restriction matrix has 3 rows but rank 2 -- " in str(e.value)
    finally:
        close_session()


def _glm_noise(scm, filters, inv_cov=None):
    """The standard deviation of each estimate of ``scm``'s columns for a voxel whose raw noise is
    white with ER_NOISE on a baseline of 120 (in percent; scaled by each run's 120/mean, which the
    callers bound), through the processing; and S, the processed noise's covariance for unit raw
    noise."""
    from _tutorial_data import ER_NOISE
    G = np.linalg.inv(scm.T @ scm) if inv_cov is None else inv_cov
    S = _noise_covariance(filters)
    return 100 * ER_NOISE / 120.0 * np.sqrt(np.diag(G @ scm.T @ S @ scm @ G)), S


def test_glm_end_to_end_on_synthetic_data(scratch_home, capsys, headless_ui):
    """Tutorial 5's core path on its session (_glm_session): the analysis the dialogs of steps 1-2
    make when answered as the tutorial says, saved where it says; its 25 overlays; the degrees of
    freedom from a transcription of the processing (tr(RS), Satterthwaite's) against the port's
    noise model; r2 without a response and in each region against its expectation from the
    truth; the contrast values, glmPlot's responses of a voxel and of the two ROIs against their
    noise-free values (the processed true signal fitted with the analysis' own design) with
    bounds from the noise, and late's spurious decline; the counts of step 4 with the
    corrections' guarantees (the uncorrected rate within binomial bounds of 5 %, the adjusted maps
    MATLAB's procedures transcribed, FDR's false discoveries within Poisson bounds of its
    threshold, FWE's at most 2, late's FWE count and its F-test's count against what the truth
    and the noise give); glmPlot's columns, colours, controls and time-series window; the erAnal
    message; the scripts of step 6, rerun (Merge), and what they print, the ROIs' values, T and F
    against the truth; View/Modify Params & Recompute of the script's analysis; the MATLAB note's
    numbers from the transcribed covariance (MATLAB's residual variance 5 % low, its estimates'
    variance 3 to 7 % high, its T within about 1 %)."""
    from _tutorial_data import (ER_ACTIVE, ER_HRF, ER_ROI, ER_TR, LATE_ACTIVE, LATE_AMPLITUDES,
                                LATE_DELAY, LATE_ROI, er_box)
    from mrpytools.analysis.glmv2.analysis import glm_analysis
    from mrpytools.core.mlr import close_session, open_session
    from mrpytools.core.view import new_view, view_get, view_set
    from mrpytools.edit.filesave import load_analysis
    from mrpytools.plot.glmplot import NO_ERROR_BARS, ROI_STES, SUBTRACT, VOXEL_STE, glm_plot
    from mrpytools.roi.ops import load_roi
    text = _read(GLM_TUTORIAL)
    flat = _flat_prose(text)
    # (both Python blocks of the tutorial run below: step 6's scripts)
    assert len([b for b in _blocks(text) if b[0] == "python"]) == 2
    subject, home = _glm_session(scratch_home)
    A, B = er_box(ER_ACTIVE), er_box(LATE_ACTIVE)
    null = ~(A | B)
    open_session(home)
    try:
        v = new_view()
        view_set(v, "curGroup", "Concatenation")
        # ---- steps 1-2: Analysis > GLM analysis (v2), its dialogs answered as the tutorial says
        dialogs = _Dialogs(headless_ui, GLM_ANSWERS)
        glm_analysis(v)
        dialogs.done()
        assert os.path.isfile(os.path.join(home, "Concatenation", "glmAnalStats", "GLM.mat"))
        assert "`Concatenation/glmAnalStats/GLM.mat`" in text
        analysis = view_get(v, "analysis")
        assert (analysis.name, analysis.type) == ("GLM", "glmAnalStats")
        assert str(analysis.params.mrpytoolsStatistics) == "corrected"
        # ---- step 3: the 25 overlays of the table
        contrasts = ["contrast=25", "contrast=50", "contrast=100", "contrast=25 VS contrast=100"]
        tests = [f"T ({c})" for c in contrasts] + ["F (contrast effect)"]
        expected = ["r2"] + contrasts + tests + [f"P [{t}]" for t in tests] + \
            [f"FDR-adjusted P [{t}]" for t in tests] + [f"FWE-adjusted P [{t}]" for t in tests]
        assert view_get(v, "overlayNames") == expected and "lists 25 overlays" in flat
        for row in ("| r2 |", "| " + ", ".join(contrasts) + " |", "| T (contrast=25) to T "
                    "(contrast=25 VS contrast=100) |", "| F (contrast effect) |",
                    "| P [T (contrast=25)] to P [F (contrast effect)] |"):
            assert row in text, row
        ov = _overlays(v)
        d = view_get(v, "d", 1)
        scm = np.asarray(d.scm, float)
        n, k = scm.shape
        ci = view_get(v, "concatInfo", 1)
        filters = [np.ravel(np.asarray(f, float)) for f in np.ravel(ci.hipassfilter)]
        # ---- "What the analysis does": the degrees of freedom, from the transcribed processing
        # (S: the processed noise's covariance for white raw noise; tr(S) = what the 480 frames
        # hold after it), against the port's noise model: tr(RS) divides the residuals' sum of
        # squares, Satterthwaite's tr(RS)^2 / tr(RSRS) gives the p values' degrees of freedom
        sd_beta, S = _glm_noise(scm, filters)
        removed = (n - np.trace(S)) / 4                   # per run, by the concatenation
        R_ = np.eye(n) - scm @ np.linalg.pinv(scm)
        trace_rv = float(np.trace(R_ @ S))
        satterthwaite = trace_rv ** 2 / float(np.trace(R_ @ S @ R_ @ S))
        assert abs(trace_rv - float(d.noiseModel.traceRV)) < 1e-9 * n
        assert abs(satterthwaite - float(d.rdf)) < 1e-9 * n
        assert (n, k, n - k - 1) == (480, 3, 476)
        assert (round(removed, 1), round(4 * removed), round(trace_rv, 1),
                round(satterthwaite, 1)) == (6.7, 27, 450.3, 453.3), (removed, trace_rv)
        for phrase in ("which takes about 6.7 per run (27 in all), and the three estimates take 3 "
                       "more", "by their effective number of degrees of freedom, 450.3 here",
                       "from the T or F distribution with 453.3 (Satterthwaite's approximation",
                       "would count 476 (480 - 3 - 1)"):
            assert phrase in flat, phrase
        assert int(A.sum() + B.sum()) == 240 and int(null.sum()) == 5520 and A.size == 5760
        assert "The stand-in has 5760 voxels, 5520 of which respond to nothing" in flat
        assert "24 × 24 × 10 voxels of 3 mm, 5760 voxels in all where the example has 104 × 104 " \
               "× 72" in flat and "concatenated from group Raw, without motion compensation" in flat
        assert round(0.05 * 5520) == 276 and "about 276 of those" in flat
        # r2 without a response: about 3/453 on average (its expectation for white raw noise,
        # tr(P S)/tr(S), is 0.0066 here)
        P = scm @ np.linalg.pinv(scm)
        expect_r2 = float(np.trace(P @ S) / np.trace(S))
        r2 = ov["r2"]
        assert abs(r2[null].mean() - expect_r2) < _Z1 * r2[null].std() / math.sqrt(null.sum())
        assert round(expect_r2, 3) == 0.006 and abs(expect_r2 - 3 / 453) < 0.0005
        assert "r2 is about 0.006 on average (about the number of estimates, 3, over the degrees " \
               "of freedom, 453)" in flat
        # the contrast values against the noise-free fit of the processed true signal
        yA, scaleA = _glm_truth(subject, filters, late=False)
        yB, scaleB = _glm_truth(subject, filters, late=True)
        bA = np.linalg.lstsq(scm, yA, rcond=None)[0]
        bB = np.linalg.lstsq(scm, yB, rcond=None)[0]
        spread = max(scaleA + scaleB)
        # r2 in the two regions against its expectation from the truth and the noise (1 -
        # E[RSS] / E[TSS]: within 0.001 of a simulation's mean of 20,000 voxels, 2026-12-06),
        # within the noise of the regions' means
        expA, expB = (_glm_expect(scm, y, sc, S) for y, sc in ((yA, scaleA), (yB, scaleB)))
        for e, m, shown in ((expA, A, 0.33), (expB, B, 0.09)):
            assert abs(r2[m].mean() - e["r2"]) < _Z1 * r2[m].std() / math.sqrt(m.sum()) + 0.002
            assert round(float(r2[m].mean()), 2) == round(e["r2"], 2) == shown, (e["r2"], shown)
        assert "In `visual` it is about 0.33, in `late` only 0.09" in flat
        for b, m, shown in ((bA, A, 6.2), (bB, B, 2.6)):
            got = ov["contrast=100"][m]
            assert abs(got.mean() - b[2]) < _Z * spread * sd_beta[2] / math.sqrt(m.sum())
            assert round(float(got.mean()), 1) == shown
        assert "The overlay contrast=100 is about 6.2 in `visual`" in flat and \
            "In `late` it is about 2.6." in flat
        hrf = np.asarray(d.hrf, float)
        max_hrf = float(analysis.params.hrfParams.maxModelHrf)
        assert round(6.2 * max_hrf) == 2 and "6.2 x 0.316 = 2 %" in flat
        # the p overlays' thresholds; T holds |T| for two-sided tests
        assert (tuple(np.ravel(view_get(v, "overlayClip", expected.index(f"P [{tests[2]}]") + 1)))
                == (0.0, 0.05))
        assert ov[tests[3]][B].min() >= 0 and ov[contrasts[3]][B].min() < 0
        # ... their colours: statsColorMap over p from 0 to 1, its ramp (white, yellow, red) in
        # the first 5 %, flat above, so every p below 1/255 -- 0.001 too -- is white
        (p_overlay,) = [o for o in analysis.overlays if o.name == f"P [{tests[2]}]"]
        cmap = np.asarray(p_overlay.colormap, float)
        assert tuple(np.ravel(p_overlay.range)) == (0.0, 1.0) and cmap.shape[0] == 256
        assert np.all(cmap[0] == 1.0) and int(0.001 * (cmap.shape[0] - 1)) == 0
        assert np.ptp(cmap[:13], axis=0).max() > 0.5 and np.ptp(cmap[13:], axis=0).max() == 0
        assert "The colours stay those of p from 0 to 0.05, so every voxel then shown is white" \
            in flat
        assert "type 0.05 into Max again if you changed it in step 3" in flat
        # ---- step 4: the counts, and the corrections' guarantees. The adjusted maps are
        # MATLAB's procedures with the dialogs' defaults (transcribed: _mlab_adjusted) applied
        # to each raw p map, so the counts below follow from the raw p values
        for test in tests:
            for kind, key in (("fdr", "FDR-adjusted P"), ("fwe", "FWE-adjusted P")):
                np.testing.assert_allclose(ov[f"{key} [{test}]"],
                                           _mlab_adjusted(ov[f"P [{test}]"], kind),
                                           rtol=1e-12, atol=0, equal_nan=True)
        counts = {}
        for key in ("P", "FDR-adjusted P", "FWE-adjusted P"):
            p = ov[f"{key} [T (contrast=100)]"]
            counts[key] = (int(np.sum(p[null] < .05)), int(np.sum(p[A] < .05)),
                           int(np.sum(p[B] < .05)))
        m0 = int(null.sum())
        u, uA, uB = counts["P"]
        assert (uA, uB) == (144, 96)
        # every test's p values of the voxels without a response against their nominal rates:
        # binomial bounds, plus the Satterthwaite approximation's error (docs/differences.md:
        # 4.9-5.1 % at 0.05 in 200,000 simulated voxels). (Not late's voxels for the tests of
        # differences: its true responses are equal, but with this HRF their noise-free
        # estimates differ, step 5 -- checked below.)
        for test in tests:
            p = ov[f"P [{test}]"]
            for alpha, slack in ((0.05, 0.003), (0.01, 0.001)):
                rate = float(np.mean(p[null] < alpha))
                bound = _Z1 * math.sqrt(alpha * (1 - alpha) / null.sum()) + slack
                assert abs(rate - alpha) <= bound, (test, alpha, rate)
        assert abs(u / m0 - 0.05) <= _Z1 * math.sqrt(0.05 * 0.95 / m0) + 0.005, u
        assert f"{u} of the 5520 voxels that respond to nothing ({100 * u / m0:.1f} %)" in flat
        f, fA, fB = counts["FDR-adjusted P"]
        raw = ov["P [T (contrast=100)]"]
        threshold = raw[ov["FDR-adjusted P [T (contrast=100)]"] < .05].max()
        assert f <= m0 * threshold + _Z1 * math.sqrt(m0 * threshold) + 1, (f, threshold)
        assert (fA, fB) == (144, 96) and f"keeps both regions and {f} of those voxels" in flat
        assert f"{round(100 * f / (f + 240))} % of the {f + 240}" in flat
        w, wA, wB = counts["FWE-adjusted P"]
        assert w <= 2 and wA == 144 and f"keeps {'none' if w == 0 else w} of them" in flat
        assert f"{wB} of `late`'s 96" in flat
        # ... late's count against what its noise-free T and the noise give at the FWE map's
        # cut-off (the largest raw p it passes): each voxel passes, independently of the
        # others, with probability Phi((E[T] - t_cut) / sd)
        from mrpytools.analysis.glmv2.statistics import t_upper_quantile
        cut = float(raw[ov["FWE-adjusted P [T (contrast=100)]"] < .05].max())
        t_cut = float(t_upper_quantile(np.array([cut / 2]), float(d.rdf))[0])
        t_late, sd_late = _expected_t(expB, GLM_CONTRASTS[2])
        q = 0.5 * math.erfc((t_cut - t_late) / (sd_late * math.sqrt(2)))
        assert abs(wB - 96 * q) <= _Z1 * math.sqrt(96 * q * (1 - q)) + 1, (wB, 96 * q)
        pf = {key: ov[f"{key} [F (contrast effect)]"] for key in ("P", "FDR-adjusted P",
                                                                  "FWE-adjusted P")}
        assert int(np.sum(pf["P"][A] < .05)) == 144
        # late's F-test of differences: its noise-free estimates differ (step 5), a noncentrality
        # of about 0.4, while the misfit enlarges s2, which shrinks F: about 4 of its 96 voxels
        # pass at 0.05 on average (the noncentral F at F's critical value times s2's inflation;
        # 4.3 % in a simulation of 20,000 such voxels, 2026-12-06), as chance would at 5 %
        rb = GLM_RESTRICTION @ expB["b"]
        lam = float(rb @ np.linalg.solve(GLM_RESTRICTION @ expB["cov"] @ GLM_RESTRICTION.T, rb))
        inflate = (expB["s2n"] + expB["misfit"]) / expB["s2n"]
        q_f = _ncf_sf(_f_quantile(0.05, 2, float(d.rdf)) * inflate, 2, float(d.rdf), lam)
        late_f = int(np.sum(pf["P"][B] < .05))
        assert 0.3 < lam < 0.5 and 4 <= 96 * q_f <= 5 and 4 <= 96 * 0.05 <= 5, (lam, q_f)
        assert late_f <= 96 * q_f + _Z1 * math.sqrt(96 * q_f * (1 - q_f)), (late_f, q_f)
        assert int(np.sum(pf["FDR-adjusted P"][B] < .05)) == 0 == \
            int(np.sum(pf["FWE-adjusted P"][B] < .05))
        assert f"{late_f} of the 96 voxels pass uncorrected, false positives (chance alone " \
               "passes 4 or 5 of them on average), and none after either correction" in flat
        with capsys.disabled():
            print("\nGLM, against the truth: r2 %.4f / %.4f (expected %.4f / %.4f); late's FWE "
                  "count %d (expected %.1f at t > %.2f); late's F-test of differences %d of 96 "
                  "(expected %.1f, noncentrality %.2f, s2 x %.2f by the misfit)"
                  % (r2[A].mean(), r2[B].mean(), expA["r2"], expB["r2"], wB, 96 * q, t_cut,
                     late_f, 96 * q_f, lam, inflate))

        # ---- step 5: glmPlot, a voxel; the r2 overlay's Min 0 first
        view_set(v, "curOverlay", 1)
        gp = glm_plot(v, 1, 1, *GLM_VOXEL, show=False)
        assert gp.name == "glmPlot: GLM" and '"glmPlot: GLM"' in flat
        (col,) = gp.columns
        shown = re.search(r'"Voxel \((\d+),(\d+),(\d+)\)" and "r2=([0-9.]+)"', flat)
        assert col.title[0] == "Voxel (%d,%d,%d)" % GLM_VOXEL and shown
        assert tuple(int(x) for x in shown.groups()[:3]) == GLM_VOXEL     # (the stand-in's)
        assert abs(float(col.title[1].split("=")[1]) - float(shown.group(4))) <= 0.0015
        assert col.options == [VOXEL_STE, NO_ERROR_BARS]
        labels = [p_.ylabel.replace("\n", " ") for p_ in gp.spec().panels if p_.ylabel]
        assert labels == ["Beta Estimates", "Contrast Estimates", "Scaled HRF % Signal change",
                          "Scaled Contrast HRF % Signal change"]
        assert all(f"**{lab}**" in text for lab in labels)
        # (the legends: each EV's curve in the colour after its bar's, its markers in its own)
        evs = ["contrast=25", "contrast=50", "contrast=100"]
        legends = [p_.traces for p_ in gp.spec().panels if [t.label for t in p_.traces] == evs]
        bars, curves = legends[0], legends[1]
        assert [t.color for t in curves[:2]] == [t.color for t in bars[1:]]
        assert [t.markerfacecolor for t in curves] == [t.color for t in bars]
        assert "Each EV's curve takes the colour that follows its bar's, the next EV's" in flat
        e = col.estimates
        np.testing.assert_allclose(np.ravel(e.time), 0.75 + ER_TR * np.arange(hrf.shape[0]))
        peaks = np.nanmax(np.asarray(e.hdr, float).reshape(hrf.shape[0], -1), axis=0)
        when = np.nanargmax(np.asarray(e.hdr, float).reshape(hrf.shape[0], -1), axis=0)
        assert (0.75 + ER_TR * when == 5.25).all()
        expect, _ = _peaks(hrf, bA.reshape(3, 1))
        assert np.all(np.abs(peaks - expect) < _Z * spread * sd_beta * hrf.max())
        assert "peak at %s, %s and %s %% (at 5.25 s)" % tuple(f"{x:.2f}" for x in peaks) in flat
        assert f'"Plot the time series for Voxel ({shown.group(1)},{shown.group(2)},' \
               f'{shown.group(3)})"' in flat and col.button == \
            "Plot the time series for Voxel (%d,%d,%d)" % GLM_VOXEL
        # ... the ROIs' columns: every voxel while Min is 0, then the voxels with r2 > 0.05
        assert load_roi(v, ["visual", "late"]) == 2          # (File > ROI > Load)
        rois = {nm: view_get(v, "roi", nm) for nm in ("visual", "late")}
        gp = glm_plot(v, 1, 1, *GLM_VOXEL, roi=[rois["visual"]], show=False)
        assert gp.columns[1].title[0] == "ROI visual (n=256/256)"
        view_set(v, "overlayMin", 0.05)
        roi_peaks = {}
        for nm, vox, m, b in (("visual", GLM_VOXEL, A, bA), ("late", (5, 12, 5), B, bB)):
            gp = glm_plot(v, 1, 1, *vox, roi=[rois[nm]], show=False)
            c = gp.columns[1]
            total = int(np.count_nonzero(er_box(ER_ROI if nm == "visual" else LATE_ROI)))
            assert c.title == [f"ROI {nm} (n={int(m.sum())}/{total})", "0.050000<r2<1.000000"]
            assert c.options == list(ROI_STES) + [NO_ERROR_BARS]
            assert f"Error bars (ROI {nm})" in [r[0] for r in gp.params_info()]
            h = np.asarray(c.estimates.hdr, float)
            roi_peaks[nm] = h.max(axis=0)
            assert (0.75 + ER_TR * h.argmax(axis=0) == 5.25).all()
            expect, _ = _peaks(hrf, b.reshape(3, 1))
            assert np.all(np.abs(roi_peaks[nm] - expect)
                          < _Z * spread * sd_beta * hrf.max() / math.sqrt(m.sum()))
        assert '"ROI visual (n=144/256)" with "0.050000<r2<1.000000"' in flat
        assert ("`visual`'s responses peak at %s, %s and %s %%, `late`'s at %s, %s and %s %%"
                % tuple(f"{x:.2f}" for x in np.concatenate([roi_peaks["visual"],
                                                           roi_peaks["late"]]))) in flat
        # (late's true responses: 1.5 %, 1.5 s later than visual's, whose peak is at 5.25 s)
        assert set(LATE_AMPLITUDES.values()) == {1.5} and LATE_DELAY * ER_TR == 1.5
        assert 0.75 + ER_TR * (int(np.argmax(ER_HRF)) + LATE_DELAY) == 6.75
        assert "that region's true responses reach 1.5 %, 1.5 s later" in flat
        # (late's noise-free estimates already differ, the HRF's misfit meeting each
        # condition's events, though its true responses are equal: glmPlot's decline is this)
        assert np.all(np.diff(bB) < -0.08) and np.all(np.diff(roi_peaks["late"]) < 0)
        assert "even without noise its estimates would be %.2f, %.2f and %.2f (peaks of %.2f, " \
               "%.2f and %.2f %%)" % (tuple(bB) + tuple(bB * hrf.max())) in flat
        # ... the time-series window
        ts = gp.plot_time_series(0, show=False)
        spec = ts.spec()
        legend = [t.label for p_ in spec.panels for t in p_.traces if t.label]
        assert legend == ["contrast=25", "contrast=50", "contrast=100", "Actual Time Series",
                          "Model Time Series", "Run transitions"]
        model = [t for p_ in spec.panels for t in p_.traces if t.label == "Model Time Series"][0]
        assert model.linestyle == "--" and model.color == (1.0, 0.0, 0.0)
        rows = [r[0] for r in ts.params_info()]
        assert SUBTRACT in [r[0] if isinstance(r[0], str) else "" for r in ts.params_info()] or \
            any(SUBTRACT in str(r) for r in ts.params_info())
        assert f"'{SUBTRACT}'" in flat and len(rows) == 4
        assert [p_.ylabel for p_ in spec.panels if p_.ylabel] == ["Percent Signal Change", "FFT"]
        # ... with tutorial 4's erAnal loaded too: the message, harmless
        headless_ui.calls.clear()
        load_analysis(v, "erAnal/erAnal.mat")
        view_set(v, "curAnalysis", view_get(v, "analysisNum", "GLM"))
        assert glm_plot(v, 1, 1, *GLM_VOXEL, show=False) is not None
        message = "(glmPlot) Cannot plot old deconvolution analysis"
        assert message in headless_ui.warnings and f'"{message}"' in flat

        # the MATLAB note, with the same model: MATLAB's residuals' variance (RSS / (n - p - 1))
        # is too small by the factor trace(RV) / (n - p - 1), its estimates' variance (X'X)^-1
        # too large against the OLS sandwich G X'(C S C) X G (C: the series' centring; transcribed
        # here, and the port's noise model equal to it); the ratio of its T to the port's
        G = np.linalg.inv(scm.T @ scm)
        C = np.eye(n) - 1.0 / n
        sigma = G @ scm.T @ C @ S @ C @ scm @ G
        np.testing.assert_allclose(np.asarray(d.noiseModel.betaCovariance, float), sigma,
                                   rtol=1e-9, atol=1e-15)
        trace_rcsc = float(np.trace(R_ @ C @ S @ C))
        assert abs(trace_rcsc - trace_rv) < 1e-9 * n
        s2_low = 1 - trace_rcsc / (n - k - 1)
        cov_high = [float(c @ G @ c / (c @ sigma @ c)) - 1 for c in GLM_CONTRASTS]
        ratios = [math.sqrt((n - k - 1) / trace_rcsc * (c @ sigma @ c) / (c @ G @ c))
                  for c in GLM_CONTRASTS]
        print("\nGLM: MATLAB's s2 %.1f %% low, its estimates' variance %s %% high, its T / the "
              "port's %s" % (100 * s2_low, np.round(100 * np.array(cov_high), 1).tolist(),
                             np.round(ratios, 4).tolist()))
        assert round(100 * s2_low) == 5 and all(3 < 100 * x < 7 for x in cov_high)
        assert all(abs(r - 1) < 0.0125 for r in ratios)
        assert ("divides the residuals' sum of squares by that number, which makes its estimate of "
                "the noise's variance 5 % too small here; it also takes the estimates' variance as "
                "if the processed noise were independent, 3 to 7 % too large here") in flat
        assert "its T values differ from mrPyTools' by about 1 %" in flat
        differences = _flat_prose(_read_differences())
        assert "the canonical T-tests reject 5.19-5.40%" in differences and "8.80%" in differences
        assert "T 5.2-5.4%, deconvolution F 6.8-8.8% at .05" in differences
        assert "its T-tests passed 5.2 to 5.4 % of the voxels without a response at p < 0.05, " \
               "and a deconvolution's F-tests 6.8 to 8.8 %" in flat
    finally:
        close_session()

    # ---- step 6: the scripts, unchanged; what the second prints is what the tutorial shows
    first = _python_block(GLM_TUTORIAL, '"saveName": "GLM_script"')
    _exec_block(GLM_TUTORIAL, first)
    saved = os.path.join(home, "Concatenation", "glmAnalStats", "GLM_script.mat")
    assert os.path.isfile(saved)
    # (run again: with no window, the question takes its first answer, Merge, said in a line)
    headless_ui.calls.clear()
    _exec_block(GLM_TUTORIAL, first)
    assert [c.args[0] for c in headless_ui.calls_to("params_dialog")] == \
        ["GLM_script.mat already exists"] and \
        "(saveAnalysis) Merging with old analysis" in headless_ui.messages
    assert 'the question "GLM_script.mat already exists" takes its first answer, Merge (the ' \
           'terminal says "(saveAnalysis) Merging with old analysis")' in flat
    capsys.readouterr()
    ns = _exec_block(GLM_TUTORIAL, _python_block(GLM_TUTORIAL, "get_glm_statistics(one"))
    printed = [l.rstrip() for l in capsys.readouterr().out.splitlines()
               if l.strip() and not l.startswith(("(", "Loading analysis: "))]
    (shown,) = _text_blocks(text, "FDR-adjusted p < 0.05")
    assert len(printed) == len(shown), (printed, shown)
    for a, b in zip(shown, printed):
        _same_numbers(a, b, "step 6")
    assert ns["params"].saveName == "GLM_script"
    # the claims about it: the false discoveries (2 to 7 % of each test's voxels), the one of
    # late's surroundings
    fdr, masks = ns["fdr"], ns["masks"]
    shares = []
    for test, p in fdr.items():
        found = p < 0.05
        false = int(np.sum(found & null))
        shares.append(false / int(found.sum()))
    assert 0.02 <= min(shares) and max(shares) < 0.075 and round(100 * min(shares)) == 2 and \
        round(100 * max(shares)) == 7, shares
    assert "2 to 7 %\nof each test's voxels" in text or "2 to 7 % of each test's voxels" in flat
    for test, p in fdr.items():                     # visual: its 144, none of its other voxels
        assert int(np.sum((p < 0.05) & A)) == 144 and int(np.sum((p < 0.05) & masks["visual"]
                                                             & ~A)) == 0, test
    found = fdr["T (contrast=100)"] < 0.05
    assert int(np.sum(found & masks["late"] & ~B)) == 1 and int(np.sum(found & B)) == 96
    assert "the one of `late`'s surroundings in its 97" in flat
    # each ROI as one voxel, against what the truth and the noise give (_glm_expect for the mean
    # of its voxels: their responding share of the processed true series -- every ROI voxel
    # has the baseline 120 --, the noise of the mean of n independent voxels): each value within
    # its noise, each T and F within their spread (the noise's share of s2, and s2's own); the
    # residuals mostly the HRF's misfit, which the test counts as noise
    lines, current = {}, None
    for line in printed:
        if line.startswith(("visual", "late")):
            current = line.split(":")[0]
            assert f"{float(d.rdf):.1f} degrees of freedom" in line
        elif current in ("visual", "late"):
            lines.setdefault(current, []).append(_numbers(line))
    misfit_share = {}
    report = []
    for name, m, y, sc, n_roi in (("visual", A, yA, scaleA, 256), ("late", B, yB, scaleB, 192)):
        e = _glm_expect(scm, m.sum() / n_roi * y, sc, S, noise=1.0 / n_roi)
        for c, numbers in zip(GLM_CONTRASTS, lines[name][:4]):
            value, t, _ = numbers[-3:]
            t_exp, sd = _expected_t(e, c)
            report.append(f"T {t:.2f} ({abs(t_exp):.2f} +/- {sd:.2f})")
            assert abs(value - c @ e["b"]) <= _Z1 * math.sqrt(c @ e["cov"] @ c) + 0.006, \
                (name, c, value, c @ e["b"])
            assert abs(t - abs(t_exp)) <= _Z1 * sd + 0.006, (name, c, t, t_exp, sd)
        for restriction, numbers in zip((GLM_RESTRICTION, np.eye(3)), lines[name][4:]):
            f, _ = numbers[-2:]
            M = np.linalg.inv(restriction @ e["sigma"] @ restriction.T)
            rb, W = restriction @ e["b"], M @ restriction @ e["cov"] @ restriction.T
            q_ = restriction.shape[0]
            s2 = e["s2n"] + e["misfit"]
            f_exp = (float(rb @ M @ rb) + float(np.trace(W))) / q_ / s2
            f_sd = math.sqrt(2 * float(np.trace(W @ W)) + 4 * float(
                rb @ M @ restriction @ e["cov"] @ restriction.T @ M @ rb)) / q_ / s2 + \
                f_exp * e["s2sd"] / s2
            assert abs(f - f_exp) <= _Z1 * f_sd + 0.006, (name, q_, f, f_exp, f_sd)
            report.append(f"F {f:.2f} ({f_exp:.2f} +/- {f_sd:.2f})")
        series = _percent(ns["rois"][name].tSeries.mean(axis=0))
        residual = R_ @ series
        misfit_share[name] = (round(e["misfit"] / (e["misfit"] + e["s2n"]), 2),
                              round(float(e["misfit"] / (residual @ residual / trace_rv)), 2))
    assert all(0.55 < x < 0.75 for x in misfit_share["visual"]), misfit_share
    assert all(0.85 < x < 0.97 for x in misfit_share["late"]), misfit_share
    with capsys.disabled():
        print("GLM, the ROIs' tests against the truth (visual, then late): %s; the misfit's share "
              "of s2 (expected, observed) %s" % ("; ".join(report), misfit_share))
    assert "(about two thirds of them in `visual`, nine tenths in `late`)" in flat
    for phrase in ("For ROIs chosen independently of these data, an ROI's own test is far more "
                   "sensitive", "the tests find no difference between its responses (p 0.13 and "
                   "0.31) -- which is not proof that they are equal", "They still assume noise "
                   "that is independent over time"):
        assert phrase in flat, phrase

    # View/Modify Params & Recompute of the script's analysis: its dialogs start from its
    # settings and name, the F-test of all three EVs shown at its size and kept
    from mrpytools.analysis.glmv2.analysis import recompute_glm_analysis
    open_session(home)
    try:
        v = new_view()
        view_set(v, "curGroup", "Concatenation")
        load_analysis(v, "glmAnalStats/GLM_script.mat")
        dialogs = _Dialogs(headless_ui, [(GLM_TITLES["glm"], {"saveName": "GLM_recomputed"}),
                                         (GLM_TITLES["hrf"], {}), (GLM_TITLES["scan"], {}),
                                         (GLM_TITLES["design"], {}), (GLM_TITLES["stats"], {})])
        recompute_glm_analysis(v, view_get(v, "analysis"), save=False)
        dialogs.done()
        assert {r[0]: r for r in dialogs.info(GLM_TITLES["glm"])}["saveName"][1] == "GLM_script"
        stats = {r[0]: r for r in dialogs.info(GLM_TITLES["stats"])}
        assert np.asarray(stats["restriction_2"][1]).shape == (3, 3)
        assert view_get(v, "analysisNames") == ["GLM_script", "GLM_recomputed"]
        kept = as_cell_items(view_get(v, "analysisParams").restrictions)
        np.testing.assert_array_equal(np.asarray(kept[1], float), np.eye(3))
        assert "a matrix from a script keeps its size there, in **Analysis > View/Modify Params " \
               "& Recompute** for instance" in flat.replace("\n", " ")
    finally:
        close_session()


def test_glm_going_further_on_synthetic_data(scratch_home, capsys, headless_ui):
    """'Going further' on tutorial 5's session, each claim against the code and the truth: the HRF
    with its derivative (no contrast overlays, the T that has the F-test's p, the regions' mean T
    and r2 against what the truth and the noise give -- the 'Or' T by simulating its statistic
    --, glmPlot's responses at the right time but low and alike -- against the noise-free fit with
    the derivative's design --; the MATLAB note's p = 0.02); deconvolution (erAnal's estimates,
    its degrees of freedom, r2 without a response, glmPlot's responses against the truth, the F
    values against their expectation, the noncentralities and a weak response's power, glmPlot's
    question at every click and its toggles); the boxcar's r2; the Z overlay; the ROI analysis'
    voxels and FDR thresholds (MATLAB's procedure transcribed); and every interrogator the
    tutorial lists, its output against a direct computation (roiHistogram, findMaxRoi,
    getMaxRoiHrf, getOverlayFromGlmAnalysis, roiBaseOverlayPlot, roisConfidenceInterval,
    computeTemporalSNR, computeImageSNR, dummy)."""
    from _tutorial_data import ER_ACTIVE, ER_ROI, ER_TR, LATE_ACTIVE, LATE_ROI, er_box
    from mrpytools import specfun
    from mrpytools.analysis.glmv2.analysis import glm_analysis
    from mrpytools.analysis.glmv2.statistics import t_to_p, t_upper_quantile
    from mrpytools.core.mlr import close_session, open_session
    from mrpytools.core.view import new_view, view_get, view_set
    from mrpytools.edit.baseanatomy import use_current_scan
    from mrpytools.edit.filesave import load_analysis
    from mrpytools.plot import glmv2_interrogators as G
    from mrpytools.plot.glmplot import glm_plot
    from mrpytools.plot.hdrsinglevalue import get_overlay_from_glm_analysis
    from mrpytools.plot.roibaseoverlay import roi_base_overlay_plot
    from mrpytools.plot.roiconfidence import rois_confidence_interval
    from mrpytools.roi.ops import load_roi
    text = _read(GLM_TUTORIAL)
    flat = _flat_prose(text)
    subject, home = _glm_session(scratch_home)
    A, B = er_box(ER_ACTIVE), er_box(LATE_ACTIVE)
    null = ~(A | B)
    rim = {"visual": er_box(ER_ROI) & ~A, "late": er_box(LATE_ROI) & ~B}
    design = dict(contrasts=GLM_CONTRASTS, numberFtests=2.0,
                  fTestNames=["contrast effect", "any response"],
                  restrictions=[GLM_RESTRICTION, np.eye(3)], fweAdjustment=1.0,
                  fweMethod="Adaptive Step-down", outputStatistic=1.0)

    def run(v, name, fields):
        params = glm_analysis(v, dict(fields, saveName=name), just_get_params=True,
                              default_params=True)
        assert params.saveName == name                  # (a name given is kept)
        glm_analysis(v, params)
        return params, _overlays(v), view_get(v, "d", 1)

    def roi_columns(v, minimum):
        """glmPlot's ROI columns with the r2 overlay's Min: title, peaks, their times."""
        view_set(v, "curOverlay", 1)
        view_set(v, "overlayMin", minimum)
        out = {}
        for nm, vox in (("visual", GLM_VOXEL), ("late", (5, 12, 5))):
            col = glm_plot(v, 1, 1, *vox, roi=[view_get(v, "roi", nm)], show=False).columns[1]
            h = np.asarray(col.estimates.hdr, float)
            out[nm] = (col.title[0], h.max(axis=0), np.ravel(col.estimates.time)[h.argmax(axis=0)])
        return out

    def peak_sd(scm, hrf, sample, S):
        """The noise SD of each EV's modelled response at ``sample`` for one voxel (percent; the
        run scales are bounded by the caller): Var(h' b) with b's covariance through S."""
        from _tutorial_data import ER_NOISE
        pinv = np.linalg.pinv(scm)
        cov = (100 * ER_NOISE / 120.0) ** 2 * pinv @ S @ pinv.T
        nc = hrf.shape[1]
        return np.array([math.sqrt(hrf[sample] @ cov[e * nc:(e + 1) * nc, e * nc:(e + 1) * nc]
                                   @ hrf[sample]) for e in range(3)])

    open_session(home)
    try:
        v = new_view()
        view_set(v, "curGroup", "Raw")
        assert use_current_scan(v) == "run01"   # (a base: File > Base anatomy > Use current scan)
        view_set(v, "curGroup", "Concatenation")
        assert load_roi(v, ["visual", "late"]) == 2
        ci = view_get(v, "concatInfo", 1)
        filters = [np.ravel(np.asarray(f, float)) for f in np.ravel(ci.hipassfilter)]
        S = _noise_covariance(filters)
        yA, scaleA = _glm_truth(subject, filters, late=False)
        yB, scaleB = _glm_truth(subject, filters, late=True)
        spread = max(scaleA + scaleB)

        # ---- the HRF and its derivative
        p_c, oc, d_c = run(v, "GLM", design)
        p_d, od, d_d = run(v, "GLM_derivative", dict(design, hrfParams={"includeDerivative": 1}))
        assert np.asarray(d_d.hrf).shape[1] == 2 and p_d.componentsCombination == "Or"
        assert "contrast=100" in oc and "contrast=100" not in od and "T (contrast=100)" in od
        rdf = float(d_d.rdf)
        for c in ("contrast=25", "contrast=100", "contrast=25 VS contrast=100"):
            t, p = od[f"T ({c})"], od[f"P [T ({c})]"]
            ok = p > 1e-12
            # (p = 1 - cdf in double: absolute errors of 1e-16)
            np.testing.assert_allclose(t_to_p(t[ok], rdf, "Both"), p[ok], rtol=1e-6, atol=1e-14)
        t_means = {}
        for key, ov in (("canonical", oc), ("derivative", od)):
            t_means[key] = [float(np.mean([ov[f"T (contrast={c})"][m].mean()
                                           for c in (25, 50, 100)])) for m in (A, B)]
        assert (round(t_means["canonical"][1], 1), round(t_means["derivative"][1], 1)) == \
            (5.8, 8.3)
        assert (round(float(oc["r2"][B].mean()), 2), round(float(od["r2"][B].mean()), 2)) == \
            (0.09, 0.20)
        assert "its T values rise from 5.8 to 8.3 on average, r2 from 0.09 to 0.20" in flat
        assert (round(float(od["T (contrast=25)"][A].mean()), 1),
                round(float(oc["T (contrast=25)"][A].mean()), 1)) == (7.2, 7.4)
        assert "(7.2 instead of 7.4 for contrast=25)" in flat
        # ... each region's mean T and r2 against what the truth and the noise give
        # (_glm_expect): the canonical T from its noncentrality, the derivative's 'Or' T -- the T
        # with the F-test's p -- by a simulation of its statistic (_expected_or_t), each within
        # the noise of the mean of the region's independent voxels
        scm_c, scm_d = np.asarray(d_c.scm, float), np.asarray(d_d.scm, float)
        rng = np.random.default_rng(5)
        report = []
        for m, y, sc in ((A, yA, scaleA), (B, yB, scaleB)):
            e_c, e_d = _glm_expect(scm_c, y, sc, S), _glm_expect(scm_d, y, sc, S)
            for c, name in zip(GLM_CONTRASTS[:3], ("contrast=25", "contrast=50", "contrast=100")):
                t_exp, sd = _expected_t(e_c, c)
                got = float(oc[f"T ({name})"][m].mean())
                assert abs(got - t_exp) <= _Z1 * sd / math.sqrt(m.sum()) + 0.02, (name, got, t_exp)
                report.append(f"{got:.2f} ({t_exp:.2f})")
                t_exp, sd = _expected_or_t(e_d, c, 2, rng)
                got = float(od[f"T ({name})"][m].mean())
                assert abs(got - t_exp) <= _Z1 * sd / math.sqrt(m.sum()) + 0.03, (name, got, t_exp)
                report.append(f"{got:.2f} ({t_exp:.2f})")
            for ov, e in ((oc, e_c), (od, e_d)):
                r2_ = ov["r2"][m]
                assert abs(r2_.mean() - e["r2"]) < _Z1 * r2_.std() / math.sqrt(m.sum()) + 0.002
        columns = roi_columns(v, 0.05)
        title, peaks, times = columns["late"]
        assert title == "ROI late (n=96/192)" and (times == 6.75).all()
        scm_d, hrf_d = np.asarray(d_d.scm, float), np.asarray(d_d.hrf, float)
        expect, sample = _peaks(hrf_d, np.linalg.lstsq(scm_d, yB, rcond=None)[0].reshape(3, 2))
        assert (0.75 + ER_TR * sample == 6.75).all() and (np.abs(expect - 1.0) < 0.02).all()
        assert np.all(np.abs(peaks - expect)
                      < _Z * spread * peak_sd(scm_d, hrf_d, 4, S) / math.sqrt(96)), (peaks, expect)
        assert all(round(float(x), 1) == 1.0 for x in peaks)
        assert "6.75 s, and alike for every contrast (step 5's spurious decline is mostly gone) " \
               "-- but at about 1.0 % instead of 1.5 %" in flat
        # (noise-free, the canonical HRF's peaks for late decline by 0.07 %, the derivative's
        # differ by at most 0.02 %)
        canonical = np.asarray(d_c.hrf, float).max() * np.linalg.lstsq(scm_c, yB, rcond=None)[0]
        assert np.ptp(canonical) > 0.06 and np.ptp(expect) < 0.02, (canonical, expect)
        # (MATLAB's 'Or' T: sqrt(F); 1.97, a T's value for p = 0.05, is p = 0.02 for F(2, rdf))
        t_crit = float(t_upper_quantile(np.array([0.025]), rdf)[0])
        p_or = float(np.asarray(specfun.fcdf(t_crit ** 2, 2.0, rdf, "upper")))
        assert round(t_crit, 2) == 1.97 and round(p_or, 2) == 0.02
        assert "a value of 1.97 there -- a T's value for p = 0.05 -- is p = 0.02" in flat
        # the sizes alone: 'Add' with componentsToTest 1 0 tests the HRF's component -- the
        # contrast's value is the HRF components' difference, its T a T-test of it
        p_s, os_, d_s = run(v, "GLM_derivative_size", dict(
            design, hrfParams={"includeDerivative": 1}, componentsCombination="Add",
            componentsToTest=[1, 0]))
        ehdr_s = np.asarray(d_s.ehdr, float)
        np.testing.assert_allclose(os_["contrast=25 VS contrast=100"],
                                   ehdr_s[..., 2, 0] - ehdr_s[..., 0, 0], rtol=1e-6, atol=1e-9)
        ok = os_["P [T (contrast=25 VS contrast=100)]"] > 1e-12
        np.testing.assert_allclose(t_to_p(os_["T (contrast=25 VS contrast=100)"][ok],
                                          float(d_s.rdf), "Both"),
                                   os_["P [T (contrast=25 VS contrast=100)]"][ok], rtol=1e-6,
                                   atol=1e-14)
        assert "to compare their sizes alone, choose Add with componentsToTest `1 0`" in flat

        # ---- deconvolution: erAnal's estimates; r2, F, glmPlot's responses; the toggles
        fields = {k_: val for k_, val in design.items() if k_ != "contrasts"}
        p_x, ox, d_x = run(v, "GLM_deconvolution", dict(fields, hrfModel="hrfDeconvolution"))
        assert view_get(v, "analysisType") == "deconvAnal" and os.path.isfile(os.path.join(
            home, "Concatenation", "deconvAnal", "GLM_deconvolution.mat"))
        assert "saved in the folder `deconvAnal`" in flat
        assert np.ravel(d_x.mdf).tolist() == [34.0, 51.0] and round(float(d_x.rdf)) == 406
        assert "with 34 degrees of freedom in its numerator" in flat
        assert round(float(ox["r2"][null].mean()), 2) == 0.11
        # the F-test of any response in visual: each model's mean F against its expectation from
        # the truth (the noncentral F's mean, shrunk by the misfit's share of s2), within the
        # noise of the mean of the region's voxels; both tests' p at the floor in its voxels
        scm_x = np.asarray(d_x.scm, float)
        lams, rdfs = {}, {}
        for key, scm_, ov, q_ in (("hrf", scm_c, oc, 3), ("deconvolution", scm_x, ox, 51)):
            e = _glm_expect(scm_, yA, scaleA, S)
            lams[key], rdfs[key] = float(e["b"] @ np.linalg.solve(e["cov"], e["b"])), e["rdf"]
            shrink = e["s2n"] / (e["s2n"] + e["misfit"])
            f_exp = (q_ + lams[key]) / q_ * e["rdf"] / (e["rdf"] - 2) * shrink
            f_sd = math.sqrt(2 * (q_ + 2 * lams[key]) / q_ ** 2 * shrink ** 2
                             + f_exp ** 2 * 2 / e["rdf"])
            got = float(ov["F (any response)"][A].mean())
            assert abs(got - f_exp) <= _Z1 * f_sd / math.sqrt(A.sum()) + 0.01, (key, got, f_exp)
            assert float(ov["P [F (any response)]"][A].max()) <= 2e-16
        assert (round(float(ox["F (any response)"][A].mean()), 1),
                round(float(oc["F (any response)"][A].mean()))) == (5.8, 77)
        assert "its F values in `visual` average 5.8, where the HRF's (3 degrees of freedom) " \
               "average 77" in flat and "(p at the floor of 1e-16 in its voxels)" in flat
        # ... the same evidence -- noncentralities of about 235 and 250 (the deconvolution's a
        # little more: it also follows the response's shape) --, but for weak responses
        # deconvolution loses power: a response scaled so that the HRF's F-test finds it 3 times
        # in 4 at 0.05 (noncentrality 9.8), the deconvolution's (its noncentrality scaled alike)
        # finds about once in 4
        assert 225 < lams["hrf"] < 245 and 240 < lams["deconvolution"] < 260, lams
        crit = {k_: _f_quantile(0.05, q_, rdfs[k_]) for k_, q_ in (("hrf", 3),
                                                                    ("deconvolution", 51))}
        lo, hi = 0.0, 50.0
        for _ in range(50):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if _ncf_sf(crit["hrf"], 3, rdfs["hrf"], mid) < 0.75 else (lo, mid)
        weak = _ncf_sf(crit["deconvolution"], 51, rdfs["deconvolution"],
                       hi * lams["deconvolution"] / lams["hrf"])
        assert 0.2 < weak < 0.3, (hi, weak)
        assert "one that the HRF's F-test finds in 3 voxels out of 4 at p < 0.05, the " \
               "deconvolution's finds in about 1 out of 4" in flat
        with capsys.disabled():
            print("\nGLM, going further, against the truth: mean T (expected), canonical then "
                  "derivative, for contrast=25/50/100 in visual then late: %s; F of any response "
                  "in visual: noncentralities %s; a response the HRF's test finds 75 %% of the "
                  "time (noncentrality %.1f): deconvolution %.0f %%"
                  % (", ".join(report), {k_: round(x, 1) for k_, x in lams.items()}, hi,
                     100 * weak))
        columns = roi_columns(v, 0.2)
        truth = {"visual": (yA, A, 3), "late": (yB, B, 4)}
        scm_x, hrf_x = np.asarray(d_x.scm, float), np.eye(17)
        for nm, (title, peaks, times) in columns.items():
            y, m, sample = truth[nm]
            assert title == f"ROI {nm} (n={int(m.sum())}/{256 if nm == 'visual' else 192})"
            assert (times == 0.75 + ER_TR * sample).all()
            expect = np.linalg.lstsq(scm_x, y, rcond=None)[0].reshape(3, 17)[:, sample]
            assert np.all(np.abs(peaks - expect)
                          < _Z * spread * peak_sd(scm_x, hrf_x, sample, S) / math.sqrt(m.sum()))
        # ('What the analysis does': the HRF's one estimate per condition is less noisy than
        # deconvolution's 17 -- the noise SD of a voxel's response at its peak, and of its sum
        # over the frames, same noise, same events)
        scm_c, hrf_c = np.asarray(d_c.scm, float), np.asarray(d_c.hrf, float)
        quieter = peak_sd(scm_x, hrf_x, 3, S) / peak_sd(scm_c, hrf_c, 3, S)
        def area_sd(scm, w):
            pinv = np.linalg.pinv(scm)
            cov = pinv @ S @ pinv.T
            nc = w.size
            return np.array([math.sqrt(w @ cov[e * nc:(e + 1) * nc, e * nc:(e + 1) * nc] @ w)
                             for e in range(3)])
        area = area_sd(scm_x, np.ones(17)) / area_sd(scm_c, np.ones(1))
        assert np.all((1.25 < quieter) & (quieter < 1.35)) and \
            np.all((2.5 < area) & (area < 3.2)), (quieter, area)
        assert "the noise of a voxel's response is a quarter smaller at its peak, and two and a " \
               "half to three times smaller in its sum over the frames" in flat
        late_peaks = columns["late"][1]
        assert "1.%d to\n1.%d %%" % (round(100 * late_peaks.min()) - 100,
                                       round(100 * late_peaks.max()) - 100) in text or \
            "peaking at %.2f to %.2f %%" % (late_peaks.min(), late_peaks.max()) in flat
        assert "`visual`'s at %.2f, %.2f and %.2f %% at 5.25 s" % tuple(columns["visual"][1]) \
            in flat
        # GLM analysis (v2)'s deconvolution is eventRelated's: tutorial 4's erAnal, its estimates
        load_analysis(v, "erAnal/erAnal.mat")
        er_ehdr = np.asarray(view_get(v, "d", 1).ehdr, float)
        np.testing.assert_allclose(np.asarray(d_x.ehdr, float), er_ehdr, rtol=1e-5, atol=1e-5)
        assert "GLM analysis (v2) computes the same numbers as erAnal" in flat
        # glmPlot of the GLM analysis with both deconvolutions loaded: the list at every click,
        # then the toggles
        view_set(v, "curAnalysis", view_get(v, "analysisNum", "GLM"))
        names = view_get(v, "analysisNames")
        decon = [n_ for n_ in names if n_ in ("erAnal", "GLM_deconvolution")]
        chosen = [decon.index("GLM_deconvolution") + 1]
        dialogs = _Dialogs(headless_ui, [], lists=[chosen, chosen])
        glm_plot(v, 1, 1, *GLM_VOXEL, show=False)
        gp = glm_plot(v, 1, 1, *GLM_VOXEL, show=False)
        dialogs.done()
        title = "Choose a deconvolution analysis or press OK if none is required"
        assert dialogs.list_titles == [title, title] and f'"{title}"' in flat
        assert "it asks which at every click" in flat
        rows = [r[0] for r in gp.params_info()]
        assert rows[-2:] == ["Show deconvoluted HDR", "Show estimated HDR"]
        assert "'Show deconvoluted HDR' and 'Show estimated HDR'" in flat

        # ---- a boxcar
        _, ob, _ = run(v, "GLM_boxcar", dict(design, hrfModel="hrfBoxcar"))
        passing = [float(np.mean(ob[f"P [T (contrast={c})]"][A] < .05)) for c in (25, 50, 100)]
        assert round(float(ob["r2"][A].mean()), 3) == 0.016
        assert 0 < min(passing) and max(passing) < 0.6          # ('only some of its voxels')
        assert "`visual`'s r2 is 0.016 instead of 0.33" in flat
        _, ob, _ = run(v, "GLM_boxcar_3_9", dict(design, hrfModel="hrfBoxcar",
                                                 hrfParams={"delayS": 3, "durationS": 6}))
        assert round(float(ob["r2"][A].mean()), 2) == 0.22 and "(delayS 3, durationS 6)" in flat
        assert "r2 0.22" in flat

        # ---- step 3's Z and -log10(P) overlays: thresholds from p = 0.05, capped at p = 1e-16;
        # the Z is norminv(1 - p) of the two-sided p, 0 where p is above 0.5 (no sign)
        for output, name, save_as, clip in (("Z value", "Z", "GLM_Z", (1.64, 8.21)),
                                            ("-log10(P) value", "-log10(P)", "GLM_log10P",
                                             (1.30, 16.0))):
            _, oz, _ = run(v, save_as, dict(design, testOutput=output, fdrAdjustment=0,
                                            fweAdjustment=0))
            k_ = view_get(v, "overlayNames").index(f"{name} [T (contrast=100)]") + 1
            got = np.ravel(view_get(v, "overlayClip", k_))
            assert np.allclose(got, clip, atol=0.005), (output, got)
            if name == "Z":
                z_ = oz["Z [T (contrast=25 VS contrast=100)]"]
                p_ = oc["P [T (contrast=25 VS contrast=100)]"]
                big = p_ > 0.5
                assert big.any() and np.all(z_[big] == 0) and np.nanmin(z_) == 0
                ok_ = ~big & (p_ > 1e-12)
                np.testing.assert_allclose(z_[ok_], np.asarray(specfun.norminv(1 - p_[ok_])),
                                           rtol=1e-6)
        assert "its thresholds start at\n1.64 (p = 0.05)" in text or \
            "its thresholds start at 1.64 (p = 0.05)" in flat
        assert "1.30 for p = 0.05" in flat and "1e-16 (Z 8.21, -log10(P) 16)" in flat
        assert "for a two-sided test 1.64 at p = 0.05, not the 1.96 of a two-sided Z --, never " \
               "negative (0 for p above 0.5) and without the contrast's sign" in flat

        # ---- the ROIs only: 448 voxels; the FDR threshold on the raw p, against the volume's:
        # MATLAB's procedure (transcribed) on each raw p map, where 144 of the 448 voxels differ
        # between 25 and 100 % contrast, against 144 of the volume's 5760
        _, orr, _ = run(v, "GLM_ROIs", dict(design, analysisVolume="Loaded ROI(s)"))
        tested = np.isfinite(orr["r2"])
        assert int(tested.sum()) == 448 and "448 in the example" in flat
        assert int((tested & A).sum()) == 144 and int(A.sum()) == 144 and A.size == 5760
        thresholds = []
        for ov in (orr, oc):
            raw = ov["P [T (contrast=25 VS contrast=100)]"]
            fdr_map = ov["FDR-adjusted P [T (contrast=25 VS contrast=100)]"]
            np.testing.assert_allclose(fdr_map, _mlab_adjusted(raw, "fdr"), rtol=1e-12,
                                       equal_nan=True)
            thresholds.append(float(raw[fdr_map < .05].max()))
        assert (round(thresholds[0], 3), round(thresholds[1], 4)) == (0.025, 0.0008), thresholds
        assert "passes up to a raw p of 0.025, where it stopped at 0.0008 in the whole " \
               "volume" in flat
        assert "144 of the 448 differ between 25 and 100 % contrast, against 144 of the 5760 " \
               "voxels of the whole volume" in flat
        assert "Give this analysis another saveName, such as GLM_ROIs: under the name GLM, Merge " \
               "would replace scan 1's whole-volume results" in flat

        # ---- the interrogators, on the GLM analysis (scan 1, the voxel clicked in visual)
        view_set(v, "curAnalysis", view_get(v, "analysisNum", "GLM"))
        names = view_get(v, "overlayNames")
        roi = {nm: view_get(v, "roi", nm) for nm in ("visual", "late")}
        coords = {nm: (G.roi_scan_coords(v, roi[nm], 1) - 1).astype(int) for nm in roi}
        x, y, z = coords["visual"]
        # roiHistogram
        k_ = names.index("FWE-adjusted P [T (contrast=100)]") + 1
        view_set(v, "curOverlay", k_)
        spec = G.roi_histogram(v, k_, 1, *GLM_VOXEL, [roi["visual"]])
        (panel,) = spec.panels
        passed = int(np.sum(oc["FWE-adjusted P [T (contrast=100)]"][x, y, z] <= 0.05))
        assert panel.title == f"visual ({passed}/256 voxels)" == "visual (144/256 voxels)"
        assert int(np.sum(panel.traces[0].y)) == 144 and '"visual (144/256 voxels)"' in flat
        # findMaxRoi (the contrast's values: its clip is their range, every voxel passes)
        k_ = names.index("contrast=100") + 1
        view_set(v, "curOverlay", k_)
        report = G.find_max_roi(v, k_, 1, *GLM_VOXEL, [roi["visual"]], show=False)
        got = report.values[("contrast=100", "visual")]
        vals = oc["contrast=100"][x, y, z]
        assert got["n"] == got["total"] == 256
        np.testing.assert_allclose([got["max"], got["min"], got["mean"], got["std"], got["rms"]],
                                   [vals.max(), vals.min(), vals.mean(), vals.std(ddof=1),
                                    math.sqrt(np.mean(vals ** 2))], rtol=1e-6)
        # getMaxRoiHrf: the voxel's and the ROI's peaks (maxModelHrf times the mean estimates of
        # all the ROI's voxels), at 5.00 s
        report = G.get_max_roi_hrf(v, k_, 1, *GLM_VOXEL, [roi["visual"]], show=False)
        ehdr = np.asarray(d_c.ehdr, float)[..., 0]
        max_hrf = float(view_get(v, "analysisParams").hrfParams.maxModelHrf)
        voxel = report.values["voxel"]
        np.testing.assert_allclose(voxel["max"], max_hrf * ehdr[tuple(c - 1 for c in GLM_VOXEL)],
                                   rtol=1e-3)
        np.testing.assert_allclose(report.values["visual"]["max"],
                                   max_hrf * ehdr[x, y, z].mean(axis=0), rtol=1e-3)
        assert (np.asarray(voxel["latencyMax"]) == 5.0).all()
        assert ("the voxel's responses peak at %.2f, %.2f and %.2f %% at 5.00 s"
                % tuple(voxel["max"])) in flat
        assert "`visual`'s at %.2f, %.2f and %.2f %%" % tuple(report.values["visual"]["max"]) \
            in flat
        # dummy: the fraction of a p overlay's values below 0.05
        k_ = names.index("P [T (contrast=100)]") + 1
        report = G.dummy(v, k_, 1, *GLM_VOXEL, [roi["visual"]], show=False)
        p = oc["P [T (contrast=100)]"]
        assert abs(report.values["P [T (contrast=100)]"] - np.mean(p < .05)) < 1e-12
        assert "mrpytools.plot.glmv2_interrogators.DUMMY_LAST" in flat and G.DUMMY_LAST
        # roiBaseOverlayPlot: Pearson's r of the overlay and the base at the ROI's voxels, the
        # effective n in the title
        k_ = names.index("contrast=100") + 1
        view_set(v, "curOverlay", k_)
        specs = roi_base_overlay_plot(v, k_, 1, *GLM_VOXEL, [roi["visual"]], show=False)
        assert [s_.name for s_ in specs] == ["ROI anatomy: visual", "ROI anatomy: late"]
        base = np.asarray(view_get(v, "baseData"), float)
        r_ = float(np.corrcoef(base[x, y, z], oc["contrast=100"][x, y, z])[0, 1])
        title = specs[0].panels[0].title
        assert title.startswith("256/256 voxels r=%.2f (p=" % r_)
        assert re.search(r"\[n=\d+\]$", title)
        assert '"ROI anatomy: <ROI name>"' in flat
        # getOverlayFromGlmAnalysis on the deconvolution: 'average' of samples 3 to 6
        view_set(v, "curAnalysis", view_get(v, "analysisNum", "GLM_deconvolution"))
        installed = get_overlay_from_glm_analysis(v, params={"valueType": "average",
                                                             "sampleRange": "3:6"}, scan_list=[1])
        assert installed == [f"average(contrast={c})" for c in (25, 50, 100)]
        new = _overlays(v)
        np.testing.assert_allclose(new["average(contrast=100)"],
                                   np.asarray(d_x.ehdr, float)[:, :, :, 2, 2:6].mean(axis=3),
                                   rtol=1e-6, equal_nan=True)
        assert "'average(contrast=25)'" in flat and "`3:6` (the samples 3.75 to 8.25 s" in flat
        assert [0.75 + ER_TR * (s_ - 1) for s_ in (3, 6)] == [3.75, 8.25]
        # roisConfidenceInterval: refused with the current analysis' contrasts; then a model
        # without contrasts or F-tests: the intervals narrow as 1/sqrt(events), 3-4 times from
        # 2 to 32 events
        view_set(v, "curAnalysis", view_get(v, "analysisNum", "GLM"))
        headless_ui.calls.clear()
        boot = {"bootstrapType": "Single-trial Estimates", "totalNRand": 200,
                "whichROIs": "Loaded ROIs"}
        assert rois_confidence_interval(v, bootstrap_params=boot, seed=1) is None
        refused = ("'Single-trial Estimates' not compatible with contrasts or fTests, please "
                   "redefine parameters")
        assert refused in headless_ui.warnings and f'"{refused}"' in flat
        model = glm_analysis(v, {"numberContrasts": 0, "numberFtests": 0},
                             just_get_params=True, default_params=True)
        (plot,) = rois_confidence_interval(v, bootstrap_params=dict(boot, analysisParams="Define"),
                                           analysis_params=model, seed=1)
        events = plot.axes_values[2]
        assert events[0] == 2 and events[-1] == 32
        width = plot.lower + plot.upper                     # types x estimates x events x ROIs
        ratios = width[:, 0, 0, 0] / width[:, 0, -1, 0]
        assert np.all((ratios > 2.95) & (ratios < 4.05)), ratios
        assert "3 to 4 times narrower with 32 events than with 2" in flat
        # computeTemporalSNR: on Raw about 127 for visual, 150 for its voxels without a response
        # (120 / 0.8; the SD's sampling: 1/sqrt(2 n) per voxel, over 112 voxels x 4 runs); on the
        # Concatenation its temporal mean prints as 1
        view_set(v, "curGroup", "Raw")
        report = G.compute_temporal_snr(v, None, 1, *GLM_VOXEL, None,
                                        roi_list=[view_get(v, "roiNum", "visual")],
                                        scan_list=[1, 2, 3, 4], show=False)
        average = report.values["visual"]["average"]
        from mrpytools.io.tseries import load_tseries
        raw = [np.asarray(load_tseries(v, s_, None, None, None, None, "double"), float)[..., 8:]
               for s_ in range(1, 5)]
        tsnr = np.mean([np.mean(r_[x, y, z].mean(axis=1) / r_[x, y, z].std(axis=1, ddof=1))
                        for r_ in raw])
        assert abs(average[2] - tsnr) < 1e-6 * tsnr and round(average[2]) == 127
        xr, yr, zr = np.nonzero(rim["visual"])
        quiet = np.mean([np.mean(r_[xr, yr, zr].mean(axis=1) / r_[xr, yr, zr].std(axis=1, ddof=1))
                         for r_ in raw])
        # (E[mean / s] for Gaussian noise: 150 (1 + 3 / (4 nu)), nu = 119 degrees of freedom per
        # voxel and run; the SD of s / sigma is 1 / sqrt(2 nu), over 112 voxels x 4 runs)
        nu = 120 - 1
        expect = 120 / 0.8 * (1 + 3 / (4 * nu))
        assert abs(quiet - expect) < _Z1 * 150 / math.sqrt(2 * nu * 112 * 4) + 0.5, quiet
        assert round(quiet / 10) * 10 == 150
        assert "`visual` in the runs of Raw: about 127 (150 in its voxels without a " \
               "response" in flat
        view_set(v, "curGroup", "Concatenation")
        report = G.compute_temporal_snr(v, None, 1, *GLM_VOXEL, None,
                                        roi_list=[view_get(v, "roiNum", "visual")],
                                        scan_list=[1], show=False)
        assert "\tScan 1:\t1 (+/- 0)" in report.text.replace("  Scan", "Scan")
        # computeImageSNR: the grey matter ROI's mean over the white matter ROI's SD across voxels
        view_set(v, "curGroup", "Raw")
        report = G.compute_image_snr(v, None, 1, *GLM_VOXEL, None,
                                     white=view_get(v, "roiNum", "late"),
                                     grey=view_get(v, "roiNum", "visual"), scan_list=[1],
                                     show=False)
        xw, yw, zw = coords["late"]
        expect = np.mean(raw[0][x, y, z].mean(axis=0) / raw[0][xw, yw, zw].std(axis=0, ddof=1))
        assert abs(report.values["scans"][0][4] - expect) < 1e-6 * expect
    finally:
        close_session()


def test_glm_motion_compensation_claim(scratch_home, headless_ui):
    """Step 4's warning, on the stand-in itself: its small head -- about 1500 voxels (intensity
    above 50, midway between the background's 15 and the tissue's 100) in 10 slices, 240 of them
    responding strongly --, motion-compensated with tutorial 2's script and concatenated from
    MotionComp as tutorial 4 does, analysed with step 6's design: its voxels without a response
    pass p < 0.05 at 7 to 10 % in the six tests (5 % without motion compensation: the other
    tests), and FDR's share of false voxels is 11 to 24 % (2 to 7 %)."""
    from _tutorial_data import ER_ACTIVE, ER_SHAPE, LATE_ACTIVE, er_box
    from mrpytools.analysis.glmv2.analysis import glm_analysis
    from mrpytools.core.mlr import close_session, open_session
    from mrpytools.core.view import new_view, view_set
    flat = _flat_prose(_read(GLM_TUTORIAL))
    subject, home = _glm_session(scratch_home, motion_compensated=True)
    A, B = er_box(ER_ACTIVE), er_box(LATE_ACTIVE)
    head = subject.base > 50
    assert round(int(head.sum()), -2) == 1500 and ER_SHAPE[2] == 10 and int((A | B).sum()) == 240
    assert "a small head (about 1500 voxels in 10 slices) of which 240 voxels respond strongly" \
        in flat
    open_session(home)
    try:
        v = new_view()
        view_set(v, "curGroup", "Concatenation")
        design = dict(saveName="GLM_motion", contrasts=GLM_CONTRASTS, numberFtests=2.0,
                      fTestNames=["contrast effect", "any response"],
                      restrictions=[GLM_RESTRICTION, np.eye(3)], fweAdjustment=1.0,
                      fweMethod="Adaptive Step-down", outputStatistic=1.0)
        glm_analysis(v, glm_analysis(v, design, just_get_params=True, default_params=True),
                     save=False)
        ov = _overlays(v)
    finally:
        close_session()
    null = ~(A | B) & np.isfinite(ov["r2"])
    rates, shares = [], []
    for name in [k for k in ov if k.startswith("P [")]:
        rates.append(float(np.mean(ov[name][null] < 0.05)))
        found = ov["FDR-adjusted " + name] < 0.05
        shares.append(int(np.sum(found & null)) / int(found.sum()))
    assert len(rates) == 6 and 0.065 <= min(rates) and max(rates) <= 0.105, rates
    assert 0.10 <= min(shares) and max(shares) <= 0.245, shares
    assert "its voxels without a response passing p < 0.05 rose from 5 % to 7-10 % (depending on " \
           "the test), and FDR's share of false voxels from 2-7 % to 11-24 %" in flat
