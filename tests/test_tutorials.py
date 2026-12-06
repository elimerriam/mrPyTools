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
"""

import ast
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
        monkeypatch.setattr(mlr, "params_dialog", dialog)
        monkeypatch.setattr(mlr, "ask", ask)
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
        # (the made-up session's voxel: inside its 104 x 104 x 72 voxels)
        assert all(1 <= int(c) <= s for c, s in zip(shown.groups()[:3], (104, 104, 72)))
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
