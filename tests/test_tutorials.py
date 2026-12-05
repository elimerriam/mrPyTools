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
"""

import ast
import io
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
    act(...), sact(...), _add_registry_submenu(...)), the registry's commands (plugins/builtin.py:
    label=..., and the menu paths' parts) and mrAlign's (align/state.py MENU_TAGS)."""
    from mrpytools.align.state import MENU_TAGS
    labels = set()
    window = _read(os.path.join(SRC, "gui", "mainwindow.py"))
    labels.update(re.findall(r"\b(?:act|sact|menu|_add_registry_submenu)\(\s*\w+\s*,\s*\"([^\"]+)\"",
                             window))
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
