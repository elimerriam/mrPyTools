"""Compare mrpytools with MATLAB mrTools for Phase 1 (validation/phase1_check.m).

Skipped until validation/reference_phase1.mat exists. The view-sequence test also needs the
example session; the mrInit test needs validation/out/mrinit (written by phase1_check.m).
"""

import os
import shutil
import warnings

import numpy as np
import pytest

import _phase1 as P
from mrpytools.core.lastview import mr_open_window
from mrpytools.core.mlr import mlr, open_session
from mrpytools.io import matfile
from mrpytools.io.matfile import MatStruct, as_list

REF = os.path.join(P.VALIDATION_DIR, "reference_phase1.mat")
INIT_DIR = os.path.join(P.VALIDATION_DIR, "out", "mrinit")
MAX_REPORT = 80


@pytest.fixture(scope="module")
def ref():
    if not os.path.isfile(REF):
        pytest.skip("validation/reference_phase1.mat not found (run validation/phase1_check.m in MATLAB)")
    return matfile.loadmat(REF)["ref"]


@pytest.fixture
def quiet(monkeypatch):
    monkeypatch.setattr(mlr, "warn", lambda m: None)
    yield
    mlr.reset()


def _report(diffs):
    head = "\n".join(diffs[:MAX_REPORT])
    more = f"\n... and {len(diffs) - MAX_REPORT} more" if len(diffs) > MAX_REPORT else ""
    return f"{len(diffs)} difference(s) from MATLAB:\n{head}{more}"


@pytest.mark.session
def test_view_sequence_matches_matlab(ref, session_dir, quiet):
    open_session(session_dir)
    # MATLAB runs with a real window: figure-dependent viewSet branches must run here too
    v = mr_open_window(figure=1.0)
    dumps, gets, step_errors = P.replay(v)
    homes = [ref.homeDir, mlr.home_dir]
    probes = [P.probe_label(p) for p in P.load_probes()]
    m_labels = [str(x) for x in as_list(ref.dumpLabels)]
    assert m_labels == list(dumps), "phase1_steps.txt changed since MATLAB ran: re-run phase1_check"
    # (labels are formatted differently by MATLAB's mat2str, so compare the count)
    assert len(as_list(ref.probeLabels)) == len(probes), \
        "phase1_probes.txt changed since MATLAB ran: re-run phase1_check"
    diffs = []
    # steps that raised
    m_err = {}
    se = ref.stepErrors
    if se is not None and np.size(se):
        se = np.asarray(se, dtype=object).reshape(-1, 2) if not isinstance(se, np.ndarray) or se.ndim != 2 else se
        for row in range(se.shape[0]):
            m_err[int(np.ravel(se[row, 0])[0])] = str(se[row, 1])
    for n in sorted(set(m_err) | set(step_errors)):
        if (n in m_err) != (n in step_errors):
            diffs.append(f"step {n}: MATLAB error {m_err.get(n)!r} vs Python error {step_errors.get(n)!r}")
    for label, m_vals in zip(m_labels, as_list(ref.dumps)):
        m_vals = P._seq(m_vals) or [m_vals]
        for probe, mv, pv in zip(probes, m_vals, dumps[label]):
            P.compare(mv, pv, homes, f"[{label}] {probe}", out=diffs)
    for label, mv in zip([str(x) for x in as_list(ref.getLabels)], P._seq(ref.gets) or [ref.gets]):
        P.compare(mv, gets[label], homes, f"[get {label}]", out=diffs)
    assert not diffs, _report(diffs)


def _readme_lines(text):
    return [l for l in text.splitlines() if not l.startswith("** Readme created:")]


def test_mrinit_matches_matlab(ref, tmp_path, quiet):
    if not os.path.isdir(INIT_DIR):
        pytest.skip("validation/out/mrinit not found (written by phase1_check.m)")
    home = tmp_path / "mrinit"
    for sub in ("Raw", "Etc"):
        shutil.copytree(os.path.join(INIT_DIR, sub), home / sub)
    mi = ref.mrInit
    diffs = []
    # mrInit's session defaults come from the magnet/coil/pulseSequence preferences: use the
    # values MATLAB had (recorded by phase1_check.m), so the result does not depend on which
    # mrDefaults file this machine has
    from mrpytools.core import prefs
    saved = {}
    if "prefs" in ref and isinstance(ref.prefs, MatStruct):
        used = {k: ref.prefs[k] for k in ref.prefs.keys()}
    else:
        # references from before ref.prefs was recorded: only each list's first entry matters
        # for these defaults, and MATLAB's default session params hold exactly that
        d = mi.defaultSessionParams
        used = {k: [d[k]] for k in ("magnet", "coil", "pulseSequence") if k in d}
    for k, val in used.items():
        saved[k] = prefs.get_pref(k)
        prefs.set_pref(k, val)
    try:
        _check_mrinit(mi, home, diffs)
    finally:
        for k, val in saved.items():
            prefs.set_pref(k, val)
    assert not diffs, _report(diffs)


def _check_mrinit(mi, home, diffs):
    from mrpytools.core.mrinit import mr_init
    sp, gp = mr_init(home_dir=str(home), just_get_params=True, default_params=True)
    sp.pop("paramInfo", None)
    gp.pop("paramInfo", None)
    P.compare(mi.defaultSessionParams, MatStruct(sp), [], "defaultSessionParams", out=diffs)
    P.compare(mi.defaultGroupParams, MatStruct(gp), [], "defaultGroupParams", out=diffs)
    # same edits as phase1_check.m
    used_sp = {k: mi.usedSessionParams[k] for k in mi.usedSessionParams.keys()}
    used_gp = {k: mi.usedGroupParams[k] for k in mi.usedGroupParams.keys()}
    mr_init(used_sp, used_gp, home_dir=str(home))
    mine = matfile.loadmat(str(home / "mrSession.mat"))
    P.compare(mi.session, mine["session"], [], "session", out=diffs)
    P.compare(mi.groups, mine["groups"], [], "groups", out=diffs)
    # field order matters for files MATLAB reads back
    if list(mi.session.keys()) != list(mine["session"].keys()):
        diffs.append(f"session field order {list(mi.session.keys())} vs {list(mine['session'].keys())}")
    if list(as_list(mi.groups)[0].keys()) != list(as_list(mine["groups"])[0].keys()):
        diffs.append("groups field order differs")
    m_sp = as_list(as_list(mi.groups)[0].scanParams)
    p_sp = as_list(as_list(mine["groups"])[0].scanParams)
    for i, (a, b) in enumerate(zip(m_sp, p_sp)):
        if list(a.keys()) != list(b.keys()):
            diffs.append(f"scanParams({i + 1}) field order differs")
        if list(a.niftiHdr.keys()) != list(b.niftiHdr.keys()):
            diffs.append(f"scanParams({i + 1}).niftiHdr field order differs")
    m_readme = _readme_lines(str(mi.readme))
    p_readme = _readme_lines(open(home / "Readme.txt").read())
    if m_readme and m_readme[0] == "** NB!":
        # MATLAB's mrReadme tests exist('Readme.txt','file'), which also finds readme.txt files
        # on the MATLAB path (mrTools/readme.txt, mgl/readme.txt; case-insensitive on macOS),
        # so it asks whether to replace a Readme that is not there; answering n only appends
        # the NB note. Python checks the session folder only (docs/differences.md).
        warnings.warn("MATLAB Readme.txt holds only the '** NB!' note (mrReadme's exist() found a "
                      "readme.txt on the MATLAB path and the replace question was answered n); "
                      "Readme comparison skipped. Re-run phase1_check answering y to it.")
    elif m_readme != p_readme:
        for i, (a, b) in enumerate(zip(m_readme + [""] * 99, p_readme + [""] * 99)):
            if a != b:
                diffs.append(f"Readme line {i + 1}: MATLAB {a!r} vs Python {b!r}")
                break
