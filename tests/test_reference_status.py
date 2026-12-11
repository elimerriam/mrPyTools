"""The MATLAB-validation status (tests/_reference.py, tests/conftest.py, tools/reference_manifest.py):
one registry of the reference suites, one skip reason, the end-of-run summary, --require-reference
and the committed manifest validation/reference_manifest.json.

Nothing here needs MATLAB or a reference file: fake suites and MATLAB-like files (written with a
MATLAB header) in a temporary directory stand in for them. The last test runs tests/conftest.py's
hook block in a pytest of its own, to check what a user sees and the exit status.
"""

import glob
import io
import json
import os
import re
import subprocess
import sys
import types

import numpy as np
import pytest

import _example_data
import _reference as R
from mrpytools.io import matfile
from mrpytools.io.matfile import MatStruct

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(TESTS_DIR)
HEADER = "MATLAB 5.0 MAT-file, Platform: MACA64, Created on: Sun Nov 22 17:18:29 2026"
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _write_reference(path, *, meta=True, x=1.0, header=HEADER,
                     arguments=("~/data/example_session",)):
    """A reference file as a check script saves it: ``ref`` with ``ref.meta`` (referenceMeta.m)
    or, for an old one, ref.matlabVersion and ref.homeDir."""
    ref = MatStruct(x=x)
    if meta:
        ref.meta = MatStruct(matlabVersion="25.2.0.3360999 (R2025b) Update 7",
                             date="2026-11-22 17:17:49", computer="MACA64", script="alpha_check",
                             arguments=np.array([list(arguments)], dtype=object),
                             mrToolsDir="/home/someone/proj/mrTools", mrToolsCommit=COMMIT,
                             mrToolsModified=True, mrLoadRetVersion=4.7,
                             mrPyToolsCommit="fedcba9876543210fedcba9876543210fedcba98",
                             mrPyToolsModified=False)
    else:
        ref.matlabVersion = "25.2.0.3360999 (R2025b) Update 7"
        ref.homeDir = "/home/someone/data/example_session"
    matfile.savemat(str(path), {"ref": ref}, header_text=header)


def _no_data_sets(monkeypatch):
    """No data set configured (tests/_example_data.py): what the tests see does not depend on the
    computer's data."""
    for name in R.DATA_NAMES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """Three fake suites in a temporary validation directory; the live tracker's records are
    put back afterwards. No data set is configured."""
    suites = {s.name: s for s in (
        R.Suite("alpha", "reference_alpha.mat", "alpha_check.m", "alpha_check('~/x')",
                ("tests/test_alpha.py",)),
        R.Suite("beta", "reference_beta.mat", "beta_check.m", "beta_check",
                ("tests/test_beta.py",), notes="mrTools on the path"),
        R.Suite("gamma", "reference_gamma.mat", "gamma_check.m", "gamma_check('~/y')",
                ("tests/test_gamma.py",), first="something else first"))}
    vdir = tmp_path / "validation"
    vdir.mkdir()
    monkeypatch.setitem(R.CONFIG, "validation_dir", str(vdir))
    monkeypatch.setitem(R.CONFIG, "manifest", None)
    monkeypatch.setitem(R.CONFIG, "suites", suites)
    monkeypatch.setattr(R.TRACKER, "loaded", {})
    monkeypatch.setattr(R.TRACKER, "required", False)
    _no_data_sets(monkeypatch)
    return vdir


@pytest.fixture
def data_sets(tmp_path, monkeypatch):
    """Data sets as a computer configures them (tests/_example_data.py), in a home folder of
    the test's own: the example session ~/data/sess (also reached through the link ~/datalink),
    its subject's surfRelax ~/fs/s9999z/surfRelax and a FreeSurfer subject ~/fs/Subj7_7T, with
    files named as SurfRelax and mrTools name them; the 7T sessions not configured."""
    home = tmp_path / "home"
    session = home / "data" / "sess"
    surfrelax = home / "fs" / "s9999z" / "surfRelax"
    freesurfer = home / "fs" / "Subj7_7T"
    for f in (session / "Anatomy" / "anat01_mr_0050.nii",
              session / "Anatomy" / "tseries-123456-654321.nii",
              surfrelax / "9999z_mprage_pp.img", surfrelax / "9999z_left_WM.off",
              freesurfer / "surfRelax" / "Subj7_7T_right_WM.off", freesurfer / "surf" / "lh.white"):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"")
    os.symlink(str(home / "data"), str(home / "datalink"))
    monkeypatch.setenv("HOME", str(home))
    _no_data_sets(monkeypatch)
    monkeypatch.setenv("MRPY_TEST_SESSION", str(session))
    monkeypatch.setenv("MRPY_TEST_SURFRELAX", str(surfrelax))
    monkeypatch.setenv("MRPY_TEST_FREESURFER", str(freesurfer))
    return types.SimpleNamespace(home=home, session=session, surfrelax=surfrelax,
                                 freesurfer=freesurfer)


# ----------------------------------------------------------------------------- the registry
def test_every_reference_test_goes_through_the_registry():
    """A test module that compares with a MATLAB reference file declares its suite
    (pytest.mark.matlab_reference) and gets the file from tests/_reference.py -- so that its
    tests skip with the one reason, count in the summary and fail with --require-reference."""
    bad = []
    for path in sorted(glob.glob(os.path.join(TESTS_DIR, "test_*.py"))):
        name = os.path.basename(path)
        if name == os.path.basename(__file__):
            continue
        src = open(path, encoding="utf-8").read()
        files = set(re.findall(r"reference_(\w+)\.mat", src))
        calls = set(re.findall(r"""\breference(?:_path)?\(\s*["'](\w+)["']""", src))
        if re.search(r"\breference_phase0\b", src):          # conftest.py's session fixture
            calls.add("phase0")
        marks = set(re.findall(r"""matlab_reference\(\s*["'](\w+)["']""", src))
        used = files | calls
        for s in sorted(used | marks):
            if s not in R.SUITES:
                bad.append(f"{name}: suite {s!r} is not in tests/_reference.py SUITES")
        if used - marks:
            bad.append(f"{name}: compares with {sorted(used - marks)} without "
                       "pytest.mark.matlab_reference(<suite>)")
        if files - calls:
            bad.append(f"{name}: reads {sorted(files - calls)} without _reference.reference()")
    assert not bad, "\n".join(bad)


def test_the_suites(tmp_path, monkeypatch):
    readme = open(os.path.join(REPO, "README.md"), encoding="utf-8").read()
    for name, s in R.SUITES.items():
        script = os.path.join(REPO, "validation", s.script)
        assert os.path.isfile(script), s.script
        for t in s.tests:
            assert os.path.isfile(os.path.join(REPO, t)), t
        # the data sets only as placeholders: the repository is public (tests/_example_data.py)
        text = " ".join((s.command, s.first, s.notes))
        assert not re.search(r"~/(?!proj/|\.)|/Users/|/home/", text), (name, text)
        assert set(re.findall(r"\{(\w+)\}", text)) <= set(R.DATA_NAMES), (name, text)
        if s.matlab:
            assert s.file == f"reference_{name}.mat" and not s.sidecar
            assert s.command.startswith(s.script[:-2]), s.command
            assert s.script[:-2] in readme, f"README.md has no procedure for {s.script}"
            assert "referenceMeta(mfilename" in open(script).read()
        else:
            # made by a shell script with another program: a NIfTI and its JSON sidecar, both
            # written by the script (named in it), the shell command in README.md
            assert s.file == f"reference_{name}.nii" and s.sidecar == f"reference_{name}.json"
            assert s.command.endswith(f"validation/{s.script}"), s.command
            assert s.command in readme, f"README.md has no procedure for {s.script}"
            text = open(script, encoding="utf-8").read()
            assert s.file in text and s.sidecar in text, s.script
    # the command with the example session's folder on this computer, or its placeholder
    monkeypatch.setenv("MRPY_TEST_SESSION", str(tmp_path))
    assert R.missing_reason("phase4") == (
        "MATLAB reference 'phase4' missing: validation/reference_phase4.mat -- run "
        f"phase4_check('{R._home_short(str(tmp_path))}') in MATLAB")
    monkeypatch.delenv("MRPY_TEST_SESSION")
    assert R.missing_reason("phase4") == (
        "MATLAB reference 'phase4' missing: validation/reference_phase4.mat -- run "
        "phase4_check('<MRPY_TEST_SESSION>') in MATLAB")
    assert R.missing_reason(R.Suite("x", "reference_x.nii", "x_check.tcsh",
                                    "tcsh validation/x_check.tcsh", tool="AFNI",
                                    sidecar="reference_x.json")) == (
        "AFNI reference 'x' missing: validation/reference_x.nii -- run tcsh "
        "validation/x_check.tcsh in the repository's folder (AFNI on the PATH)")


def test_the_data_sets_are_example_datas():
    """tests/_reference.py names the data sets of tests/_example_data.py (its own copy: it
    runs without pytest in tools/reference_manifest.py)."""
    assert R.DATA_NAMES == _example_data.NAMES


def test_the_committed_manifest():
    """validation/reference_manifest.json: readable, entries only for registered suites, each
    with the fields of tests/_reference.py ENTRY_FIELDS (a sidecar suite's also its own); its
    arguments name no data folder (the data sets as $MRPY_TEST_...: the repository is public)."""
    path = os.path.join(REPO, "validation", "reference_manifest.json")
    doc = json.load(open(path, encoding="utf-8"))
    assert doc["format"] == R.MANIFEST_FORMAT and "--update" in doc["about"]
    for name, e in doc["references"].items():
        assert name in R.SUITES, name
        assert set(R.ENTRY_FIELDS) <= set(e), (name, set(R.ENTRY_FIELDS) - set(e))
        assert e["file"] == R.SUITES[name].file and e["script"] == R.SUITES[name].script
        assert re.fullmatch(r"[0-9a-f]{64}", e["sha256"]) and e["size"] > 0
        assert e["matlab_version"] is None or "R20" in e["matlab_version"]
        if R.SUITES[name].sidecar:
            assert e["sidecar"] == R.SUITES[name].sidecar
            assert re.fullmatch(r"[0-9a-f]{64}", e["sidecar_sha256"])
        for a in e["arguments"] or []:
            assert not a.startswith(("~", "/")) or a.startswith(("~/proj/", "/tmp/")), (name, a)
            assert not a.startswith("$") or re.fullmatch(r"\$(\w+)(/.*)?", a).group(1) \
                in R.DATA_NAMES, (name, a)


# ----------------------------------------------------------------------------- the helper
def test_a_missing_reference_skips_with_one_reason_or_fails_when_required(fake, monkeypatch):
    with pytest.raises(pytest.skip.Exception) as e:
        R.reference("gamma")
    assert str(e.value.msg) == (f"MATLAB reference 'gamma' missing: {R._shown(fake)}/"
                                "reference_gamma.mat -- run gamma_check('~/y') in MATLAB, after "
                                "something else first")
    monkeypatch.setattr(R.TRACKER, "required", True)
    with pytest.raises(pytest.fail.Exception, match=r"'gamma' missing: .*\[--require-reference\]"):
        R.reference_path("gamma")
    monkeypatch.setattr(R.TRACKER, "required", False)
    monkeypatch.setenv(R.REQUIRE_ENV, "yes")
    with pytest.raises(pytest.fail.Exception):
        R.reference("gamma")
    with pytest.raises(KeyError, match="no MATLAB reference suite 'delta'"):
        R.reference("delta")


def test_reference_loads_and_records_the_file(fake):
    _write_reference(fake / "reference_alpha.mat", x=3.0)
    ref = R.reference("alpha")
    assert ref.x == 3.0
    rec = R.TRACKER.loaded["alpha"]
    data = open(fake / "reference_alpha.mat", "rb").read()
    import hashlib
    assert rec["sha256"] == hashlib.sha256(data).hexdigest() and rec["size"] == len(data)
    assert rec["created"] == "2026-11-22 17:18:29" and rec["platform"] == "MACA64"
    assert rec["matlab_version"].startswith("25.2") and rec["mrtools_commit"] == COMMIT
    assert rec["mrtools_modified"] is True and rec["script"] == "alpha_check.m"
    assert rec["arguments"] == ["~/data/example_session"]
    _write_reference(fake / "reference_beta.mat", meta=False)
    old = R.file_record(str(fake / "reference_beta.mat"), ref=matfile.loadmat(
        str(fake / "reference_beta.mat"))["ref"])
    assert old["mrtools_commit"] is None and old["arguments"] == ["~/data/example_session"]
    assert old["matlab_version"].startswith("25.2") and old["script"] is None


# ----------------------------------------------------------------------------- the manifest
def test_the_manifest_tool(fake):
    def tool(*args):
        out = io.StringIO()
        code = R.main(list(args), out=out)
        return code, out.getvalue()
    _write_reference(fake / "reference_alpha.mat")
    _write_reference(fake / "reference_beta.mat", meta=False)
    code, text = tool()
    assert code == 0 and "does not exist" in text
    assert re.search(r"alpha\s+unrecorded", text) and re.search(r"gamma\s+missing", text)
    assert "run gamma_check('~/y') in MATLAB, after something else first" in text
    code, text = tool("--update")
    assert code == 0 and "alpha: recorded" in text and "gamma: reference_gamma.mat is not on" in text
    doc = json.load(open(fake / "reference_manifest.json"))
    a, b = doc["references"]["alpha"], doc["references"]["beta"]
    assert list(doc["references"]) == ["alpha", "beta"] and list(a) == list(R.ENTRY_FIELDS)
    assert a["mrtools_commit"] == COMMIT and a["mrtools_modified"] is True
    assert a["arguments"] == ["~/data/example_session"] and a["created"] == "2026-11-22 17:18:29"
    assert b["script"] == "beta_check.m" and b["mrtools_commit"] is None
    assert re.search(r"alpha\s+recorded", tool()[1])
    # the file made again: another hash (MATLAB's header holds the time), reported, not taken
    _write_reference(fake / "reference_alpha.mat",
                     header=HEADER.replace("17:18:29", "18:00:00"))
    code, text = tool()
    assert re.search(r"alpha\s+differs", text) and "DIFFERS from the manifest" in text
    assert "--update alpha" in text
    assert json.load(open(fake / "reference_manifest.json"))["references"]["alpha"] == a
    code, text = tool("--update", "alpha")
    assert "alpha: updated" in text and "beta" not in text.split("wrote")[0]
    assert json.load(open(fake / "reference_manifest.json"))["references"]["alpha"]["created"] \
        == "2026-11-22 18:00:00"
    # a file that is gone keeps its entry (another machine has it)
    os.remove(fake / "reference_beta.mat")
    code, text = tool("--update")
    assert "beta: reference_beta.mat is not on this machine -- its entry is kept" in text
    assert "beta" in json.load(open(fake / "reference_manifest.json"))["references"]
    assert "kept: another machine has the file" in tool()[1]
    assert tool("--update", "nonsense")[0] == 2


# ----------------------------------------------------------------------------- the data sets
def test_the_commands_name_this_computers_folders(data_sets, monkeypatch):
    """A suite's text names the data sets by placeholder; what is shown has this computer's
    folders in their place (a pattern after one: the file it finds), '~' for the home folder,
    and '<MRPY_TEST_...>' for a data set not configured here."""
    text = ("x_check('{MRPY_TEST_SESSION}', '{MRPY_TEST_SURFRELAX}/*_mprage_pp.img', "
            "'{MRPY_TEST_SESSION}/Anatomy/anat01_mr_0050.nii', '{MRPY_TEST_ER_SESSION}')")
    assert R.fill(text) == ("x_check('~/data/sess', '~/fs/s9999z/surfRelax/9999z_mprage_pp.img', "
                            "'~/data/sess/Anatomy/anat01_mr_0050.nii', '<MRPY_TEST_ER_SESSION>')")
    # a pattern that finds no file stays a pattern; other braces are not placeholders
    assert R.fill("{MRPY_TEST_SURFRELAX}/*_nothing.off") == "~/fs/s9999z/surfRelax/*_nothing.off"
    assert R.fill("cellfun(@(x) {x}, {c})") == "cellfun(@(x) {x}, {c})"
    s = R.Suite("x", "reference_x.mat", "x_check.m", "x_check('{MRPY_TEST_SESSION}')",
                first="mrpytools roundtrip {MRPY_TEST_SESSION} /tmp/x_copy")
    assert s.how_to_make() == ("run x_check('~/data/sess') in MATLAB, after mrpytools roundtrip "
                               "~/data/sess /tmp/x_copy")
    # a folder that is not there counts as not configured
    monkeypatch.setenv("MRPY_TEST_SESSION", str(data_sets.home / "gone"))
    assert s.how_to_make() == ("run x_check('<MRPY_TEST_SESSION>') in MATLAB, after mrpytools "
                               "roundtrip <MRPY_TEST_SESSION> /tmp/x_copy")


def test_the_arguments_are_recorded_without_the_data_folders(data_sets):
    """The manifest records a path in a configured data set as $MRPY_TEST_<NAME> and the part
    below it, the subject's ID and the scan's date taken out of the names (also when the path
    reaches the folder through a link); the status shows this computer's folders again."""
    P, S = R.portable_argument, R.shown_argument
    assert P("~/data/sess") == P(str(data_sets.session)) == "$MRPY_TEST_SESSION"
    assert P("~/datalink/sess") == P("~/data/sess/") == "$MRPY_TEST_SESSION"
    assert P("~/data/sess/Anatomy/anat01_mr_0050.nii") == \
        "$MRPY_TEST_SESSION/Anatomy/anat01_mr_0050.nii"
    assert P("~/data/sess/Anatomy/tseries-123456-654321.nii") == \
        "$MRPY_TEST_SESSION/Anatomy/tseries-*-*.nii"
    assert P(str(data_sets.surfrelax / "9999z_mprage_pp.img")) == \
        "$MRPY_TEST_SURFRELAX/*_mprage_pp.img"
    assert P("~/fs/Subj7_7T/surfRelax/Subj7_7T_right_WM.off") == \
        "$MRPY_TEST_FREESURFER/surfRelax/*_right_WM.off"
    assert P("~/fs/Subj7_7T/surf/lh.white") == "$MRPY_TEST_FREESURFER/surf/lh.white"
    # elsewhere: a home folder as ~, numbers and texts as they are, a recorded form kept
    assert P("/home/someone/elsewhere/x") == "~/elsewhere/x"
    assert P("~/proj/gru/plugins/pRFv2") == "~/proj/gru/plugins/pRFv2"
    assert P(20.0) == "20.0" and P("Concatenation") == "Concatenation"
    assert P("$MRPY_TEST_SESSION/Anatomy") == "$MRPY_TEST_SESSION/Anatomy"
    # and back, with this computer's folders (a pattern: the one file it finds)
    for given in ("~/data/sess", "~/data/sess/Anatomy/anat01_mr_0050.nii",
                  "~/fs/s9999z/surfRelax/9999z_mprage_pp.img",
                  "~/fs/Subj7_7T/surfRelax/Subj7_7T_right_WM.off"):
        assert S(P(given)) == given
    assert S("$MRPY_TEST_PRF_SESSION") == "$MRPY_TEST_PRF_SESSION"      # not configured here
    assert S("~/proj/x") == "~/proj/x" and S("20.0") == "20.0"


def test_the_manifest_records_the_data_sets_and_shows_this_computers_folders(fake, data_sets,
                                                                             monkeypatch):
    """--update records a file's arguments as $MRPY_TEST_...; the tool shows them with this
    computer's folders, or as recorded where the data sets are not configured; the arguments
    are for reading only (the SHA-256 decides 'recorded'); a path in no configured data set is
    recorded with a warning."""
    def tool(*args):
        out = io.StringIO()
        return R.main(list(args), out=out), out.getvalue()
    _write_reference(fake / "reference_alpha.mat",
                     arguments=("~/datalink/sess", "~/fs/s9999z/surfRelax/9999z_mprage_pp.img",
                                20.0))
    code, text = tool("--update", "alpha")
    assert code == 0 and "alpha: recorded" in text and "WARNING" not in text
    path = fake / "reference_manifest.json"
    assert json.load(open(path))["references"]["alpha"]["arguments"] == [
        "$MRPY_TEST_SESSION", "$MRPY_TEST_SURFRELAX/*_mprage_pp.img", "20.0"]
    text = tool()[1]
    assert re.search(r"alpha\s+recorded", text)
    assert "alpha_check('~/data/sess', '~/fs/s9999z/surfRelax/9999z_mprage_pp.img', '20.0')" \
        in text
    _no_data_sets(monkeypatch)
    text = tool()[1]
    assert re.search(r"alpha\s+recorded", text)
    assert "alpha_check('$MRPY_TEST_SESSION', '$MRPY_TEST_SURFRELAX/*_mprage_pp.img', '20.0')" \
        in text
    doc = json.load(open(path))
    doc["references"]["alpha"]["arguments"] = ["anything else"]
    with open(path, "w") as f:
        json.dump(doc, f)
    assert re.search(r"alpha\s+recorded", tool()[1])
    _write_reference(fake / "reference_beta.mat", arguments=("/srv/lab/data/sess", "/tmp/copy"))
    code, text = tool("--update", "beta")
    warnings = [line for line in text.splitlines() if "WARNING" in line]
    assert code == 0 and len(warnings) == 1, text
    assert warnings[0].startswith("beta: WARNING: /srv/lab/data/sess lies in no data set "
                                  "configured here") and "/tmp/copy" not in warnings[0]
    assert json.load(open(path))["references"]["beta"]["arguments"] == ["/srv/lab/data/sess",
                                                                        "/tmp/copy"]


# ----------------------------------------------------------------------------- the tracker
def _item(nodeid, suite):
    mark = types.SimpleNamespace(args=(suite,)) if suite else None
    return types.SimpleNamespace(nodeid=nodeid, get_closest_marker=lambda name: mark)


def _report(nodeid, when, outcome, reason=None):
    return types.SimpleNamespace(nodeid=nodeid, when=when, outcome=outcome,
                                 longrepr=("f.py", 1, f"Skipped: {reason}") if reason else None)


def test_the_tracker_counts_and_summarises(fake):
    _write_reference(fake / "reference_alpha.mat")
    _write_reference(fake / "reference_beta.mat", meta=False)
    R.main(["--update"], out=io.StringIO())                      # both recorded
    _write_reference(fake / "reference_beta.mat", meta=False, x=2.0)   # then beta made again
    t = R.Tracker()
    t.collected([_item("a1", "alpha"), _item("a2", "alpha"), _item("b1", "beta"),
                 _item("g1", "gamma"), _item("g2", "gamma"), _item("other", None)])
    for r in (_report("a1", "setup", "passed"), _report("a1", "call", "passed"),
              _report("a2", "setup", "skipped", "example session not available"),
              _report("b1", "call", "failed"), _report("b1", "teardown", "passed"),
              _report("g1", "setup", "skipped", R.missing_reason("gamma")),
              _report("g2", "setup", "skipped", R.missing_reason("gamma")),
              _report("other", "call", "failed")):
        t.report(r)
    assert dict(t.counts["alpha"]) == {"passed": 1, "skipped": 1}
    assert dict(t.counts["gamma"]) == {"missing": 2} and "other" not in t.counts
    session = types.SimpleNamespace(testsfailed=0)
    assert t.finish(session) == [] and session.testsfailed == 0     # not required
    text = "\n".join(line for line, _ in t.summary_lines())
    assert re.search(r"alpha\s+compared\s+1 passed, 1 skipped: sha256 [0-9a-f]{12}, .*"
                     r"MATLAB R2025b Update 7, mrTools 0123456789 \+ local changes; = manifest",
                     text)
    assert re.search(r"beta\s+compared\s+1 failed: .*DIFFERS from the manifest", text)
    assert re.search(r"gamma\s+MISSING\s+2 tests skipped: run gamma_check\('~/y'\) in MATLAB",
                     text)
    assert "2 of 3 MATLAB reference suites compared, 1 missing (2 tests skipped)" in text
    assert "--require-reference makes a missing, unrecorded or uncompared reference fail" in text
    t.configure(required=True)
    problems = t.finish(session)
    assert [p.suite.name for p in problems] == ["beta"] and session.testsfailed == 1
    text = "\n".join(line for line, _ in t.summary_lines())
    assert "FAILED (--require-reference): reference 'beta' differs from" in text
    assert "FAILED (--require-reference): 1 reference file missing" in text
    # with --require-reference every skipped test of a selected suite is listed, with its reason
    assert "skipped: a2 -- example session not available" in text
    # nothing collected: one line
    t2 = R.Tracker()
    t2.finish()
    assert len(t2.summary_lines()) == 1 and "no comparison with MATLAB" in t2.summary_lines()[0][0]


def test_require_reference_fails_a_present_file_nothing_was_compared_with(fake):
    """--require-reference: a selected suite whose file is present but none of whose tests
    compared anything (all skipped for another reason, e.g. a data folder missing) fails the run;
    without it the summary only says 'not compared'. A suite whose tests were not selected is
    'not run', whatever its file."""
    _write_reference(fake / "reference_alpha.mat")
    _write_reference(fake / "reference_beta.mat")
    R.main(["--update"], out=io.StringIO())
    t = R.Tracker()
    t.collected([_item("a1", "alpha"), _item("a2", "alpha"), _item("g1", "gamma")])
    for r in (_report("a1", "setup", "skipped", "example session not available"),
              _report("a2", "call", "skipped", "event-related example session not available"),
              _report("g1", "setup", "skipped", R.missing_reason("gamma"))):
        t.report(r)
    session = types.SimpleNamespace(testsfailed=0)
    assert t.finish(session) == [] and session.testsfailed == 0
    text = "\n".join(line for line, _ in t.summary_lines())
    assert re.search(r"alpha\s+not compared\s+2 skipped", text) and "FAILED" not in text
    assert re.search(r"beta\s+not run\s+\(file present", text)
    assert "skipped: a1" not in text                     # listed only when required
    t.configure(required=True)
    problems = t.finish(session)
    assert [p.suite.name for p in problems] == ["alpha"] and session.testsfailed == 1
    lines = t.summary_lines()
    text = "\n".join(line for line, _ in lines)
    assert "FAILED (--require-reference): reference 'alpha' is present, but none of its 2 tests " \
           "compared anything" in text
    assert "skipped: a1 -- example session not available" in text
    assert "skipped: a2 -- event-related example session not available" in text
    assert "reference 'beta'" not in text                # (not selected: not run)
    assert [m for line, m in lines if line.lstrip().startswith("alpha")] == [{"red": True}]


# ----------------------------------------------------------------------------- a sidecar suite
#: a sidecar as validation/afni_prf6_check.sh writes one (the fields tests/_reference.py reads)
SIDECAR = {"format": 1, "suite": "delta", "script": "delta_check.tcsh", "script_version": 1,
           "arguments": [], "date": "2026-12-04 10:11:12", "utc_offset": "-0500",
           "platform": "Darwin arm64",
           "afni_version": "Precompiled binary macos_13_ARM_clang: Mar 18 2026 (Version "
                           "AFNI_26.0.10 'Claudius')\nanother line",
           "mrpytools_commit": COMMIT, "mrpytools_modified": False, "failed": ["e_t0/bad"]}


def _write_sidecar_reference(vdir, name="delta", **changes):
    """A reference as a sidecar suite's shell script writes it: a NIfTI and its JSON sidecar."""
    from mrpytools.io import nifti
    arr = np.arange(24, dtype=np.float32).reshape(2, 3, 1, 4, order="F")
    nifti.write_nifti(str(vdir / f"reference_{name}.nii"), arr)
    meta = dict(SIDECAR, **changes)
    (vdir / f"reference_{name}.json").write_text(json.dumps(meta), encoding="utf-8")
    return arr, meta


@pytest.fixture
def fake_mixed(tmp_path, monkeypatch):
    """A MATLAB suite and an AFNI-like suite with a sidecar, in a temporary validation folder."""
    suites = {s.name: s for s in (
        R.Suite("alpha", "reference_alpha.mat", "alpha_check.m", "alpha_check('~/x')"),
        R.Suite("delta", "reference_delta.nii", "delta_check.tcsh",
                "tcsh validation/delta_check.tcsh", ("tests/test_delta.py",), tool="AFNI",
                sidecar="reference_delta.json"))}
    vdir = tmp_path / "validation"
    vdir.mkdir()
    monkeypatch.setitem(R.CONFIG, "validation_dir", str(vdir))
    monkeypatch.setitem(R.CONFIG, "manifest", None)
    monkeypatch.setitem(R.CONFIG, "suites", suites)
    monkeypatch.setattr(R.TRACKER, "loaded", {})
    monkeypatch.setattr(R.TRACKER, "required", False)
    _no_data_sets(monkeypatch)
    return vdir


def test_a_sidecar_suite_is_missing_until_both_files_are_there(fake_mixed):
    with pytest.raises(pytest.skip.Exception) as e:
        R.reference("delta")
    assert str(e.value.msg) == (f"AFNI reference 'delta' missing: {R._shown(fake_mixed)}/"
                                "reference_delta.nii -- run tcsh validation/delta_check.tcsh in "
                                "the repository's folder (AFNI on the PATH)")
    _write_sidecar_reference(fake_mixed)
    os.remove(fake_mixed / "reference_delta.json")
    with pytest.raises(pytest.skip.Exception, match=r"'delta' missing: .*reference_delta\.json"):
        R.reference("delta")
    assert R.suite_status(R.CONFIG["suites"]["delta"], {}).state == "missing"
    # the tracker counts the AFNI skip reason as a missing file
    t = R.Tracker()
    t.collected([_item("d1", "delta")])
    t.report(_report("d1", "setup", "skipped", R.missing_reason("delta")))
    assert dict(t.counts["delta"]) == {"missing": 1}


def test_a_sidecar_reference_loads_and_records_both_files(fake_mixed):
    import hashlib
    arr, meta = _write_sidecar_reference(fake_mixed)
    ref = R.reference("delta")
    assert isinstance(ref, R.SidecarReference) and ref.meta == meta
    assert np.array_equal(np.asarray(ref.data).reshape(arr.shape, order="F"), arr)
    nii = open(fake_mixed / "reference_delta.nii", "rb").read()
    side = open(fake_mixed / "reference_delta.json", "rb").read()
    rec = R.TRACKER.loaded["delta"]
    assert rec["sha256"] == hashlib.sha256(nii).hexdigest() == ref.sha256
    assert rec["sidecar_sha256"] == hashlib.sha256(side).hexdigest()
    assert rec["created"] == "2026-12-04 10:11:12" and rec["platform"] == "Darwin arm64"
    assert rec["afni_version"].endswith("(Version AFNI_26.0.10 'Claudius')")
    assert rec["mrpytools_commit"] == COMMIT and rec["mrpytools_modified"] is False
    assert rec["script"] == "delta_check.tcsh" and rec["failed"] == ["e_t0/bad"]
    text = R.describe_file(R.suite_status(R.CONFIG["suites"]["delta"], {}, rec))
    assert "AFNI_26.0.10" in text and "mrPyTools 0123456789" in text
    assert "1 run FAILED in AFNI (e_t0/bad)" in text and "MATLAB" not in text


def test_the_manifest_tool_records_a_sidecar_suite(fake_mixed):
    def tool(*args):
        out = io.StringIO()
        return R.main(list(args), out=out), out.getvalue()
    _write_reference(fake_mixed / "reference_alpha.mat")
    _write_sidecar_reference(fake_mixed)
    code, text = tool()
    assert code == 0 and text.startswith("MATLAB and AFNI reference files in")
    assert re.search(r"delta\s+unrecorded\s+sha256 [0-9a-f]{12}, .*AFNI_26\.0\.10", text)
    assert "tcsh validation/delta_check.tcsh" in text
    assert text.rstrip().endswith("2 of 2 present (0 as the manifest records them), 0 missing.")
    code, text = tool("--update=delta")
    assert code == 0 and "delta: recorded" in text and "alpha" not in text.split("wrote")[0]
    e = json.load(open(fake_mixed / "reference_manifest.json"))["references"]["delta"]
    assert list(e)[:len(R.ENTRY_FIELDS)] == list(R.ENTRY_FIELDS)
    assert e["file"] == "reference_delta.nii" and e["script"] == "delta_check.tcsh"
    assert e["matlab_version"] is None and e["afni_version"].startswith("Precompiled binary")
    assert e["sidecar"] == "reference_delta.json" and e["failed"] == ["e_t0/bad"]
    assert e["created"] == "2026-12-04 10:11:12" and e["arguments"] == []
    assert re.search(r"delta\s+recorded", tool()[1])
    # the sidecar made again (the NIfTI unchanged): the reference differs from the manifest
    _write_sidecar_reference(fake_mixed, date="2026-12-05 09:00:00")
    code, text = tool()
    assert re.search(r"delta\s+differs", text) and "DIFFERS from the manifest" in text
    assert "AFNI_26.0.10)" in text and "--update delta" in text
    assert "delta: updated" in tool("--update", "delta")[1]
    # the sidecar gone: the entry is kept, and the missing file is the one named
    os.remove(fake_mixed / "reference_delta.json")
    code, text = tool("--update", "delta")
    assert "delta: reference_delta.json is not on this machine -- its entry is kept" in text
    assert re.search(r"delta\s+missing\s+\S*reference_delta\.json -- run tcsh "
                     r"validation/delta_check\.tcsh in the repository's folder", text)
    # the closing line says what to do first, for the tools of the missing files only
    assert text.rstrip().endswith(
        "1 of 2 present (0 as the manifest records them), 1 missing. AFNI (delta): its command "
        "above in a shell, in the repository's folder, with AFNI on the PATH.")
    os.remove(fake_mixed / "reference_alpha.mat")
    assert tool()[1].rstrip().endswith(
        "0 of 2 present (0 as the manifest records them), 2 missing. In MATLAB first: addpath "
        "~/proj/mrPyTools/validation, with mrTools on the MATLAB path. AFNI (delta): its command "
        "above in a shell, in the repository's folder, with AFNI on the PATH.")


def test_the_summary_names_both_tools(fake_mixed):
    _write_reference(fake_mixed / "reference_alpha.mat")
    _write_sidecar_reference(fake_mixed)
    R.main(["--update"], out=io.StringIO())
    R.reference("delta")
    t = R.Tracker()
    t.loaded = dict(R.TRACKER.loaded)
    t.collected([_item("a1", "alpha"), _item("d1", "delta")])
    for r in (_report("a1", "call", "passed"), _report("d1", "call", "passed")):
        t.report(r)
    t.configure(required=True)
    assert t.finish() == []
    text = "\n".join(line for line, _ in t.summary_lines())
    assert re.search(r"delta\s+compared\s+1 passed: sha256 [0-9a-f]{12}, .*AFNI_26\.0\.10, "
                     r"mrPyTools 0123456789.*; = manifest", text), text
    assert "2 of 2 MATLAB and AFNI reference suites compared." in text
    assert "FAILED" not in text.replace("1 run FAILED in AFNI", "")
    assert "no comparison with MATLAB or AFNI in this run" in R.Tracker().summary_lines()[0][0]


# ----------------------------------------------------------------------------- end to end
_CONFTEST = '''import os
import sys
sys.path.insert(0, {tests!r})
try:
    import mrpytools  # noqa: F401
except ImportError:
    sys.path.insert(0, {src!r})
import pytest
import _reference
_reference.CONFIG.update(validation_dir={vdir!r}, manifest=None, suites={{
    "demo": _reference.Suite("demo", "reference_demo.mat", "demo_check.m", "demo_check('x')"),
    "absent": _reference.Suite("absent", "reference_absent.mat", "absent_check.m",
                               "absent_check")}})
'''

_TESTS = '''import pytest
from _reference import reference


@pytest.fixture(scope="module")
def absent():
    return reference("absent")


@pytest.mark.matlab_reference("demo")
def test_compares():
    assert reference("demo").x == 1.0


@pytest.mark.matlab_reference("absent")
def test_needs_the_absent_file(absent):
    pass
'''


def _hook_block():
    """The MATLAB reference block of tests/conftest.py, as it is."""
    src = open(os.path.join(TESTS_DIR, "conftest.py"), encoding="utf-8").read()
    start = src.index("# --- MATLAB reference status")
    end = src.index("# --- end of the MATLAB reference status")
    return src[start:end]


def test_require_reference_end_to_end(tmp_path):
    """tests/conftest.py's hooks in a pytest of their own: the summary, --require-reference
    (a missing file: its tests fail) and MRPY_REQUIRE_REFERENCE=1 (a file that is not the
    manifest's: the run fails although its tests pass)."""
    vdir = tmp_path / "validation"
    vdir.mkdir()
    _write_reference(vdir / "reference_demo.mat", meta=False)
    (tmp_path / "conftest.py").write_text(_CONFTEST.format(
        tests=TESTS_DIR, src=os.path.join(REPO, "src"), vdir=str(vdir)) + _hook_block())
    (tmp_path / "test_demo.py").write_text(_TESTS)
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop(R.REQUIRE_ENV, None)

    def run(*args, **extra_env):
        cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-c",
               str(tmp_path / "pytest.ini"), "--rootdir", str(tmp_path), "--basetemp",
               str(tmp_path / "basetemp"), "test_demo.py", *args]
        p = subprocess.run(cmd, cwd=str(tmp_path), env=dict(env, **extra_env),
                           capture_output=True, text=True, timeout=120)
        return p.returncode, p.stdout + p.stderr

    code, out = run()
    assert code == 0, out
    assert re.search(r"demo\s+compared\s+1 passed: .*not in the manifest", out), out
    assert re.search(r"absent\s+MISSING\s+1 test skipped: run absent_check in MATLAB", out), out
    assert "1 passed, 1 skipped" in out
    code, out = run(R.REQUIRE_OPTION)
    assert code == 1 and "1 failed" not in out and "1 error" in out, out
    assert re.search(r"absent\s+MISSING\s+1 test failed", out), out
    assert "FAILED (--require-reference): reference 'demo' is not in" in out, out
    assert "FAILED (--require-reference): 1 reference file missing" in out, out
    # recorded in the manifest (what tools/reference_manifest.py --update writes), then made
    # again: the comparison passes, the run fails
    suite = R.Suite("demo", "reference_demo.mat", "demo_check.m", "demo_check('x')")
    R.write_manifest({"demo": R.manifest_entry(suite, str(vdir / "reference_demo.mat"))},
                     str(vdir / "reference_manifest.json"))
    code, out = run("-k", "compares", MRPY_REQUIRE_REFERENCE="1")
    assert code == 0 and re.search(r"demo\s+compared\s+1 passed: .*= manifest", out), out
    # the deselected test's suite is not run -- not 'MISSING 0 tests skipped', and no FAILED
    # line (the conftest hooks count the tests after pytest's own deselection)
    assert re.search(r"absent\s+not run\s+\(file missing\)", out), out
    assert "FAILED" not in out, out
    _write_reference(vdir / "reference_demo.mat", meta=False,
                     header=HEADER.replace("2026", "2027"))
    code, out = run("-k", "compares", MRPY_REQUIRE_REFERENCE="1")
    assert code == 1 and "1 passed" in out, out
    assert "FAILED (--require-reference): reference 'demo' differs from" in out, out
    assert "reference_manifest.py --update demo" in out, out
