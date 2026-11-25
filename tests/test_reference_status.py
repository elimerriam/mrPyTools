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

import _reference as R
from mrpytools.io import matfile
from mrpytools.io.matfile import MatStruct

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(TESTS_DIR)
HEADER = "MATLAB 5.0 MAT-file, Platform: MACA64, Created on: Sun Nov 22 17:18:29 2026"
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _write_reference(path, *, meta=True, x=1.0, header=HEADER):
    """A reference file as a check script saves it: ``ref`` with ``ref.meta`` (referenceMeta.m)
    or, for an old one, ref.matlabVersion and ref.homeDir."""
    ref = MatStruct(x=x)
    if meta:
        ref.meta = MatStruct(matlabVersion="25.2.0.3360999 (R2025b) Update 7",
                             date="2026-11-22 17:17:49", computer="MACA64", script="alpha_check",
                             arguments=np.array([["~/data/s001720171026"]], dtype=object),
                             mrToolsDir="/Users/someone/proj/mrTools", mrToolsCommit=COMMIT,
                             mrToolsModified=True, mrLoadRetVersion=4.7,
                             mrPyToolsCommit="fedcba9876543210fedcba9876543210fedcba98",
                             mrPyToolsModified=False)
    else:
        ref.matlabVersion = "25.2.0.3360999 (R2025b) Update 7"
        ref.homeDir = "/Users/someone/dataLocal/s001720171026"
    matfile.savemat(str(path), {"ref": ref}, header_text=header)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """Three fake suites in a temporary validation directory; the live tracker's records are
    put back afterwards."""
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
    return vdir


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


def test_the_suites():
    readme = open(os.path.join(REPO, "README.md"), encoding="utf-8").read()
    for name, s in R.SUITES.items():
        assert s.file == f"reference_{name}.mat"
        assert os.path.isfile(os.path.join(REPO, "validation", s.script)), s.script
        assert s.command.startswith(s.script[:-2]), s.command
        for t in s.tests:
            assert os.path.isfile(os.path.join(REPO, t)), t
        assert s.script[:-2] in readme, f"README.md has no procedure for {s.script}"
        assert "referenceMeta(mfilename" in open(os.path.join(REPO, "validation", s.script)).read()
    assert R.missing_reason("phase4") == (
        "MATLAB reference 'phase4' missing: validation/reference_phase4.mat -- run "
        "phase4_check('~/data/s001720171026') in MATLAB")


def test_the_committed_manifest():
    """validation/reference_manifest.json: readable, entries only for registered suites, each
    with the fields of tests/_reference.py ENTRY_FIELDS."""
    path = os.path.join(REPO, "validation", "reference_manifest.json")
    doc = json.load(open(path, encoding="utf-8"))
    assert doc["format"] == R.MANIFEST_FORMAT and "--update" in doc["about"]
    for name, e in doc["references"].items():
        assert name in R.SUITES, name
        assert set(R.ENTRY_FIELDS) <= set(e), (name, set(R.ENTRY_FIELDS) - set(e))
        assert e["file"] == R.SUITES[name].file and e["script"] == R.SUITES[name].script
        assert re.fullmatch(r"[0-9a-f]{64}", e["sha256"]) and e["size"] > 0
        assert e["matlab_version"] is None or "R20" in e["matlab_version"]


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
    assert rec["arguments"] == ["~/data/s001720171026"]
    _write_reference(fake / "reference_beta.mat", meta=False)
    old = R.file_record(str(fake / "reference_beta.mat"), ref=matfile.loadmat(
        str(fake / "reference_beta.mat"))["ref"])
    assert old["mrtools_commit"] is None and old["arguments"] == ["~/dataLocal/s001720171026"]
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
    assert a["arguments"] == ["~/data/s001720171026"] and a["created"] == "2026-11-22 17:18:29"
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
