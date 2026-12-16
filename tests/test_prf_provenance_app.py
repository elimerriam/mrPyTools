"""The provenance records of a pRF analysis (core/provenance.py; analysis/prf/driver.py
install_prf, signature.py, merge.py) and the overlays' colormaps checked in prepare: the record's
content, its place (each scan's d, a cell of records: decision A of 2026-12-16) and its MAT round
trip; the git commit read from the repository's files once, when the module is imported (a fake
checkout in a process of its own); the record in a driver run -- the settings the scan's
pool.FitStatic used, not the module switches at install time --; a continued run that warns
where records differ and appends its record, a merge that warns and keeps each scan's list, never
a refusal (decision B), the order of a continued run's messages, a commit read from a fake .git in
the warning; a colormap that is no colormap refused before anything is computed. On the synthetic
sessions of tests/test_prf_driver.py."""

import os
import subprocess
import sys

import numpy as np
import pytest

from mrpytools.analysis.prf import driver as D
from mrpytools.analysis.prf import fit as FIT
from mrpytools.analysis.prf import lean as LEAN
from mrpytools.analysis.prf import optim as OPT
from mrpytools.analysis.prf import signature as SG
from mrpytools.analysis.prf import stimulus as S
from mrpytools.core import provenance as PV
from mrpytools.core.mlr import close_session, mlr
from mrpytools.core.view import view_get
from mrpytools.io import session as session_io
from mrpytools.io.matfile import MatStruct, loadmat, savemat

from test_prf_driver import (_add_roi, _continue_params, _count_calls, dog_session,
                             matlab_made_dog_css, quick_params)

SHA = "0123456789abcdef0123456789abcdef01234567"
SHA2 = "89abcdef0123456789abcdef0123456789abcdef"
LM = "levenberg-marquardt"
RECORDS_TEXT = "d.mrpytoolsProvenance of each scan lists the runs that fitted its voxels and how"
PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(PV.__file__)))


@pytest.fixture(autouse=True)
def _clean():
    S.clear_stim_cache()
    yield
    S.clear_stim_cache()
    close_session()


def _saved(v, name="pRF"):
    return os.path.join(view_get(v, "homeDir"), "Raw", "pRFAnal", name + ".mat")


def _scan_d(a, scan=1):
    """Scan ``scan``'s d of an analysis (the view's, or one loaded from its file)."""
    d = a.d
    return d[0, scan - 1] if isinstance(d, np.ndarray) else d


def _records(a, scan=1):
    return PV.records_of(_scan_d(a, scan))


# ----------------------------------------------------------------------------------------------
# the record
# ----------------------------------------------------------------------------------------------
def test_record_content_place_and_mat_round_trip(tmp_path):
    """provenance_record: recordVersion 2, software, version (mrpytools.__version__), commit
    (GIT_COMMIT), matlab (a logical), then the settings in their order (numbers as doubles); a
    scan's d keeps its records as a 1 x n cell, its last field, which a MAT round trip gives back
    as the same Provenance s; join_records adds the records a list lacks; without_records takes
    them out of an analysis (and a params record of 2026-12-15)."""
    import mrpytools
    rec = PV.provenance_record(matlab=True, settings=[("fit_LEAN_OBJECTIVE", True),
                                                      ("fit_PREFIT_BATCH", 256)])
    assert list(rec.keys()) == ["recordVersion", "software", "version", "commit", "matlab",
                                "fit_LEAN_OBJECTIVE", "fit_PREFIT_BATCH"]
    assert rec.recordVersion == float(PV.PROVENANCE_VERSION) == 2.0
    assert rec.software == "mrPyTools" and rec.version == mrpytools.__version__
    assert rec.commit == PV.GIT_COMMIT == PV.git_commit() and rec.matlab is True
    assert rec.fit_PREFIT_BATCH == 256.0 and isinstance(rec.fit_PREFIT_BATCH, float)
    other = PV.provenance_record(settings={"fit_LEAN_OBJECTIVE": False})
    d = MatStruct(linearCoords=np.array([[1.0, 2.0]]), params=np.ones((3, 2)))
    assert PV.with_records(d, [rec, other]) is d
    assert list(d.keys())[-1] == PV.PROVENANCE_FIELD
    assert d[PV.PROVENANCE_FIELD].shape == (1, 2)
    path = str(tmp_path / "d.mat")
    savemat(path, {"d": d})
    back = loadmat(path)["d"]
    assert PV.records_of(back) == PV.records_of(d) == (PV.read_record(rec),
                                                       PV.read_record(other))
    assert all(isinstance(r, MatStruct) for r in PV.record_list(back))
    # one record: a 1 x 1 cell (a lone struct is read as one too)
    PV.with_records(d, [rec])
    savemat(path, {"d": d})
    assert PV.records_of(loadmat(path)["d"]) == (PV.read_record(rec),)
    assert PV.records_of(MatStruct(linearCoords=1.0, mrpytoolsProvenance=rec)) == \
        (PV.read_record(rec),)
    # joined: those a list lacks, once, in order; none: the field gone
    assert PV.join_records([rec], [rec.copy(deep=True), other]) == [rec, other]
    assert list(PV.with_records(d, []).keys()) == ["linearCoords", "params"]
    # without_records: d's records and a params record (2026-12-15's) taken out
    a = MatStruct(name="pRF", params=MatStruct(saveName="pRF", mrpytoolsProvenance=rec))
    a.d = np.empty((1, 2), dtype=object)
    a.d[0, 0] = PV.with_records(MatStruct(linearCoords=np.array([[1.0]])), [rec])
    bare = PV.without_records(a)
    assert PV.PROVENANCE_FIELD not in bare.params and PV.PROVENANCE_FIELD not in bare.d[0, 0]
    assert PV.PROVENANCE_FIELD in a.params and PV.PROVENANCE_FIELD in a.d[0, 0]
    assert PV.without_records(bare) is bare
    assert PV.without_provenance(bare.params) is bare.params


def _repo(root, head="ref: refs/heads/main\n", *, loose=SHA, packed=None, project="mrpytools",
          package=None):
    """A checkout's files in ``root``: the package folder src/mrpytools (``package``: a link to
    that folder instead), pyproject.toml naming ``project``, .git/HEAD, a loose ref and / or
    packed-refs. Returns the package folder."""
    pkg = root / "src" / "mrpytools"
    if package is None:
        pkg.mkdir(parents=True)
    else:
        pkg.parent.mkdir(parents=True)
        os.symlink(package, str(pkg))
    if project is not None:
        (root / "pyproject.toml").write_text('[project]\nname = "%s"\nversion = "0"\n' % project)
    git = root / ".git"
    (git / "refs" / "heads").mkdir(parents=True)
    (git / "HEAD").write_text(head)
    if loose is not None:
        (git / "refs" / "heads" / "main").write_text(loose + "\n")
    if packed is not None:
        (git / "packed-refs").write_text("# pack-refs with: peeled fully-peeled sorted\n%s "
                                         "refs/heads/main\n" % packed)
    return str(pkg)


def test_git_commit_read_from_files(tmp_path):
    """The commit is read from the checkout's files -- HEAD, its loose ref, else packed-refs; a
    detached HEAD; a worktree's .git file -- and is '' where the package is no checkout of its
    own (no pyproject.toml naming mrpytools beside .git: an installed copy inside another
    project), the files are missing, or they hold no commit; nothing raises."""
    assert PV._commit_at(_repo(tmp_path / "loose")) == SHA
    assert PV._commit_at(_repo(tmp_path / "packed", loose=None, packed=SHA)) == SHA
    assert PV._commit_at(_repo(tmp_path / "detached", head=SHA + "\n", loose=None)) == SHA
    assert PV._commit_at(_repo(tmp_path / "other", project="someproject")) == ""
    assert PV._commit_at(_repo(tmp_path / "noproject", project=None)) == ""
    assert PV._commit_at(_repo(tmp_path / "garbage", head="not a ref\n")) == ""
    assert PV._commit_at(_repo(tmp_path / "badsha", loose="xyz")) == ""
    assert PV._commit_at(_repo(tmp_path / "escape", head="ref: refs/../../etc/passwd")) == ""
    assert PV._commit_at(str(tmp_path / "nothing" / "src" / "mrpytools")) == ""
    bad = tmp_path / "unreadable"
    _repo(bad)
    (bad / ".git" / "HEAD").write_bytes(b"\xff\xfe\x00 not text")
    assert PV._commit_at(str(bad / "src" / "mrpytools")) == ""
    # a worktree: .git is a file naming its git dir, whose commondir holds the refs
    main = tmp_path / "main"
    _repo(main, loose=None, packed=SHA)
    wt = tmp_path / "wt"
    pkg = wt / "src" / "mrpytools"
    pkg.mkdir(parents=True)
    (wt / "pyproject.toml").write_text('name = "mrpytools"\n')
    gitdir = main / ".git" / "worktrees" / "wt"
    gitdir.mkdir(parents=True)
    (gitdir / "HEAD").write_text("ref: refs/heads/main\n")
    (gitdir / "commondir").write_text("../..\n")
    (wt / ".git").write_text("gitdir: %s\n" % gitdir)
    assert PV._commit_at(str(pkg)) == SHA
    # this process' package: a commit of 40 hexadecimal digits, or '' (an installed copy)
    got = PV.git_commit()
    assert got == PV.GIT_COMMIT and (got == "" or (len(got) == 40 and int(got, 16) >= 0))


def test_git_commit_is_read_once_at_import(tmp_path):
    """In a process that imports the package from a checkout (a fake one: .git, pyproject.toml
    and the package linked in), GIT_COMMIT is that checkout's commit, read when
    core/provenance.py is imported: a commit made afterwards (the ref moved) is not what the
    process' records name -- the code it runs is the code it imported."""
    root = tmp_path / "checkout"
    _repo(root, package=PACKAGE)
    code = ("import os, sys\n"
            "from mrpytools.core import provenance as PV\n"
            "assert PV.__file__.startswith(sys.argv[1]), PV.__file__\n"
            "print(PV.GIT_COMMIT)\n"
            "open(os.path.join(sys.argv[2], '.git', 'refs', 'heads', 'main'), 'w')"
            ".write(sys.argv[3] + '\\n')\n"
            "print(PV.git_commit())\n"
            "print(PV.provenance_record().commit)\n"
            "print(PV._commit_at(os.path.dirname(os.path.dirname(PV.__file__))))\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env.update(PYTHONPATH=str(root / "src"), PYTHONDONTWRITEBYTECODE="1")
    out = subprocess.run([sys.executable, "-c", code, str(root / "src"), str(root), SHA2],
                         env=env, cwd=str(tmp_path), capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == [SHA, SHA, SHA, SHA2]


# ----------------------------------------------------------------------------------------------
# the record in a driver run
# ----------------------------------------------------------------------------------------------
def _spy_statics(monkeypatch):
    """The pool.FitStatic of each scan the driver fits (FitPool's first argument): a list."""
    statics = []
    real = D.FitPool

    def pool(static, *a, **k):
        statics.append(static)
        return real(static, *a, **k)

    monkeypatch.setattr(D, "FitPool", pool)
    return statics


def test_driver_records_the_settings_the_fits_used(tmp_path, monkeypatch):
    """Every scan's d the driver installs keeps the run's record as its last field -- the view's
    analysis, the saved file and the returned d --: made from the scan's pool.FitStatic
    (signature.provenance_record: a levenberg-marquardt fit's objective, lean tunables, precision,
    quad1d and the prefit's batch); the params keep none. ``matlab=True`` records MATLAB's single
    precision and quad1d (the switches say False). Mutant M18 of the review: switches changed
    between compute and install change nothing in the record. A continued run's params that carry
    a params record (2026-12-15's) reach compute without it, and the new analysis keeps none."""
    v, warns, _said = dog_session(tmp_path, monkeypatch)
    _add_roi(v, "part", [[1, 1, 1], [2, 1, 1]])
    statics = _spy_statics(monkeypatch)
    params = quick_params(v, [1], algorithm=LM)
    params.restrict = "ROI: part"
    d = D.pRF(v, params, n_workers=1)
    assert len(statics) == 1
    want = (PV.read_record(SG.provenance_record(statics[0])),)
    a = view_get(v, "analysis")
    saved = loadmat(_saved(v))["pRF"]
    for x in (d, _scan_d(a), _scan_d(saved)):
        assert PV.records_of(x) == want and list(x.keys())[-1 if x is not d else -2] == \
            PV.PROVENANCE_FIELD
    for p in (a.params, saved.params):
        assert PV.PROVENANCE_FIELD not in p
        assert list(p.keys())[:6] == ["groupName", "saveName", "restrict", "paramInfo",
                                      "scanNum", "pRFFit"]
    rec = want[0]
    assert rec.version == PV.port_version() and rec.commit == PV.git_commit()
    assert rec.matlab is False and rec.record_version == PV.PROVENANCE_VERSION
    assert rec.settings == (("fit_LEAN_OBJECTIVE", True), ("lean_MARGIN", 1024.0),
                            ("lean_GIVE_UP_AFTER", 30.0), ("fit_MATLAB_LM_SINGLE", False),
                            ("optim_MATLAB_QUAD1D", False), ("fit_PREFIT_BATCH", 256.0))
    for k in SG.provenance_record(statics[0]).keys():          # (MATLAB-displayable: plain)
        assert isinstance(SG.provenance_record(statics[0])[k], (str, float, bool))
    # matlab=True: what its fits used -- MATLAB's single precision and quad1d
    D.pRF(v, params, n_workers=1, save=False, matlab=True)
    got = _records(view_get(v, "analysis"))[0]
    assert got.matlab is True and got.settings_dict()["fit_MATLAB_LM_SINGLE"] is True and \
        got.settings_dict()["optim_MATLAB_QUAD1D"] is True
    assert not FIT.MATLAB_LM_SINGLE and not OPT.MATLAB_QUAD1D
    # switches changed after compute: the record keeps what the fits used
    job = D.prepare_prf(v, params, n_workers=1, save=False)
    result = D.compute_prf(job, lambda f=None, t=None: None, lambda: False)
    monkeypatch.setattr(FIT, "LEAN_OBJECTIVE", False)
    monkeypatch.setattr(LEAN, "MARGIN", 3.0)
    monkeypatch.setattr(FIT, "PREFIT_BATCH", 9)
    monkeypatch.setattr(OPT, "MATLAB_QUAD1D", True)
    D.install_prf(v, result)
    assert _records(view_get(v, "analysis")) == want
    monkeypatch.setattr(FIT, "LEAN_OBJECTIVE", True)
    monkeypatch.setattr(LEAN, "MARGIN", 2.0 ** 10)
    monkeypatch.setattr(FIT, "PREFIT_BATCH", 256)
    monkeypatch.setattr(OPT, "MATLAB_QUAD1D", False)
    # a continued run's params with a params record (pRFGUI's Continue copies the params)
    D.pRF(v, params, n_workers=1)
    _add_roi(v, "more", [[3, 1, 1]])
    cont = _continue_params(v, "ROI: more")
    cont[PV.PROVENANCE_FIELD] = PV.provenance_record()
    job = D.prepare_prf(v, cont, n_workers=1)
    assert PV.PROVENANCE_FIELD not in job.params and list(job.records_before) == [1]
    D.install_prf(v, D.compute_prf(job, lambda f=None, t=None: None, lambda: False))
    assert PV.PROVENANCE_FIELD not in view_get(v, "analysis").params
    assert PV.PROVENANCE_FIELD not in loadmat(_saved(v))["pRF"].params
    assert not [w for w in warns if "Merging fits" in w or "both ways" in w]


def _warn_spy(pools):
    """mlr.warn recording (text, FitPools started so far): what was said before the fits."""
    said = []

    def warn(text):
        said.append((text, len(pools)))
    mlr.warn = warn
    return said


@pytest.mark.parametrize("rf,fit,matlab", [
    ("gaussian", {"algorithm": LM}, False),
    ("gaussian", {"algorithm": LM}, True),
    ("gaussian", {"algorithm": "nelder-mead", "prefitOnly": 1.0}, False),
    ("gaussian-DoG-CSS", {"algorithm": "nelder-mead-bnd"}, False),
    ("gaussian-DoG-CSS", {"prefitOnly": 1.0}, True),
    ("divNorm-neural", {"algorithm": LM}, False),
])
def test_planned_record_is_the_installed_one(tmp_path, monkeypatch, rf, fit, matlab):
    """The record a run's prepare makes before anything is computed (driver._planned_record: the
    pool.FitStatic its scans will get, without data) is the record its scan's d gets (made from
    the FitStatic its fits used) -- one function for both, signature.provenance_record."""
    v, _warns, _said = dog_session(tmp_path, monkeypatch)
    params = quick_params(v, [1], rfType=rf, **fit)
    job = D.prepare_prf(v, params, n_workers=1, save=False, matlab=matlab)
    planned = D._planned_record(job.params, job.scans[0].model, matlab)
    D.install_prf(v, D.compute_prf(job, lambda f=None, t=None: None, lambda: False))
    assert _records(view_get(v, "analysis")) == (PV.read_record(planned),)


def test_continue_warns_appends_and_the_merge_keeps_each_list(tmp_path, monkeypatch):
    """Decision B, end to end: a continued run whose fits are made with another objective goes
    on (never refused), says so once before anything is computed, and its merge says nothing
    more; the saved scan's d lists both runs' records (the analysis' first: decision A). A merge
    of an independent run made with matlab=True says once how the records differ and keeps every
    record; a run whose record differs only in the commit says nothing; an analysis without
    records (MATLAB's) is compared with nothing."""
    from mrpytools.edit.filesave import save_analysis
    from mrpytools.plugins import pRFv2
    pRFv2.register()
    v, _warns, _said = dog_session(tmp_path, monkeypatch, n_vox=5)
    for name, vox in (("part", [[1, 1, 1], [2, 1, 1]]), ("more", [[3, 1, 1]]),
                      ("last", [[4, 1, 1]]), ("fifth", [[5, 1, 1]])):
        _add_roi(v, name, vox)
    params = quick_params(v, [1], algorithm=LM)
    params.restrict = "ROI: part"
    D.pRF(v, params, n_workers=1)
    first = _records(loadmat(_saved(v))["pRF"])
    assert len(first) == 1 and first[0].settings_dict()["fit_LEAN_OBJECTIVE"] is True
    pools = _count_calls(monkeypatch, D, "FitPool")
    said = _warn_spy(pools)
    monkeypatch.setattr(FIT, "LEAN_OBJECTIVE", False)
    d = D.pRF(v, _continue_params(v, "ROI: more"), n_workers=1)
    assert d is not None and len(pools) == 1
    assert said == [(
        "(pRF) Continuing analysis 'pRF': the voxels of its scan 1 were fitted with "
        "fit.LEAN_OBJECTIVE True and this run fits with fit.LEAN_OBJECTIVE False -- the analysis "
        "will hold fits made both ways (" + RECORDS_TEXT + ")", 0)]
    saved = loadmat(_saved(v))["pRF"]
    assert sorted(np.ravel(_scan_d(saved).linearCoords)) == [1.0, 2.0, 3.0]
    two = _records(saved)
    assert len(two) == 2 and two[0] == first[0]
    assert two[1].settings_dict() == {"fit_LEAN_OBJECTIVE": False, "fit_MATLAB_LM_SINGLE": False,
                                      "optim_MATLAB_QUAD1D": False, "fit_PREFIT_BATCH": 256.0}
    assert list(_scan_d(saved).keys())[-1] == PV.PROVENANCE_FIELD
    monkeypatch.setattr(FIT, "LEAN_OBJECTIVE", True)
    # an independent run of the last voxel with matlab=True, merged into the file: said once
    other = quick_params(v, [1], algorithm=LM)
    other.restrict = "ROI: last"
    D.pRF(v, other, n_workers=1, save=False, matlab=True)
    said.clear()
    save_analysis(v, "pRF", method="Merge")
    assert [t for t, _n in said] == [
        "(pRFMergeParams) Merging fits made differently: for scan 1 the analysis in the file "
        "holds fits made with matlab False, fit.MATLAB_LM_SINGLE False, optim.MATLAB_QUAD1D False, "
        "fit.LEAN_OBJECTIVE False, this analysis fits made with matlab True, fit.MATLAB_LM_SINGLE "
        "True, optim.MATLAB_QUAD1D True, fit.LEAN_OBJECTIVE True. The merged analysis holds both "
        "(" + RECORDS_TEXT + ")"]
    merged = loadmat(_saved(v))["pRF"]
    three = _records(merged)
    assert len(three) == 3 and three[:2] == two and three[2].matlab is True
    assert sorted(np.ravel(_scan_d(merged).linearCoords)) == [1.0, 2.0, 3.0, 4.0]
    # (the analysis holds fits made both ways now: a run like either is said, as it joins them)
    said.clear()
    n_pools = len(pools)
    assert D.pRF(v, _continue_params(v, "ROI: fifth"), n_workers=1) is not None
    assert len(said) == 1 and "both ways" in said[0][0] and said[0][1] == n_pools
    assert len(_records(loadmat(_saved(v))["pRF"])) == 3       # (its record equals the first's)


def test_a_commit_alone_says_nothing(tmp_path, monkeypatch):
    """Records that differ only in the commit (or the port's version): a continued run and a
    merge say nothing, and the scan's d lists the new record (another run)."""
    from mrpytools.edit.filesave import save_analysis
    from mrpytools.plugins import pRFv2
    pRFv2.register()
    v, warns, _said = dog_session(tmp_path, monkeypatch)
    for name, vox in (("part", [[1, 1, 1], [2, 1, 1]]), ("more", [[3, 1, 1]]),
                      ("last", [[4, 1, 1]])):
        _add_roi(v, name, vox)
    params = quick_params(v, [1], algorithm=LM)
    params.restrict = "ROI: part"
    D.pRF(v, params, n_workers=1)
    commit = PV.GIT_COMMIT
    monkeypatch.setattr(PV, "GIT_COMMIT", SHA if commit != SHA else SHA2)
    warns.clear()
    assert D.pRF(v, _continue_params(v, "ROI: more"), n_workers=1) is not None
    other = quick_params(v, [1], algorithm=LM)
    other.restrict = "ROI: last"
    monkeypatch.setattr(PV, "GIT_COMMIT", SHA2 if commit != SHA2 else SHA)
    D.pRF(v, other, n_workers=1, save=False)
    save_analysis(v, "pRF", method="Merge")
    assert not [w for w in warns if "both ways" in w or "Merging fits" in w]
    recs = _records(loadmat(_saved(v))["pRF"])
    assert [r.commit for r in recs] == [commit, SHA if commit != SHA else SHA2,
                                        SHA2 if commit != SHA2 else SHA]
    assert len({r.settings for r in recs}) == 1


def test_continue_says_the_provenance_after_the_model(tmp_path, monkeypatch):
    """Mutant M8 of the review, adapted -- a continued run's messages in order: the model
    followed (an analysis of MATLAB's divNorm for 'gaussian-DoG-CSS'), then the provenance
    (the prefit's batch changed), both before anything is computed; settings whose model is
    refused say the refusal alone, whatever their record. An analysis without records is
    compared with nothing, and the new d lists the run's record alone."""
    v, _warns, _said = dog_session(tmp_path, monkeypatch)
    matlab_made_dog_css(v, monkeypatch)
    _add_roi(v, "more", [[3, 1, 1]])
    pools = _count_calls(monkeypatch, D, "FitPool")
    said = _warn_spy(pools)
    monkeypatch.setattr(FIT, "PREFIT_BATCH", 64)
    assert D.pRF(v, _continue_params(v, "ROI: more"), n_workers=1) is not None
    texts = [t for t, n in said if n == 0]
    assert texts[0].startswith("(pRF) Continuing analysis 'pRF': its voxels were fitted with "
                               "pRF_divNorm.m")
    assert texts[1] == (
        "(pRF) Continuing analysis 'pRF': the voxels of its scan 1 were fitted with "
        "fit.PREFIT_BATCH 256 and this run fits with fit.PREFIT_BATCH 64 -- the analysis will "
        "hold fits made both ways (" + RECORDS_TEXT + ")")
    assert len(_records(view_get(v, "analysis"))) == 2
    # refused for the model: the refusal alone
    cont = _continue_params(v, "ROI: more")
    cont.pRFFit = cont.pRFFit.copy(deep=False)
    cont.pRFFit.rfType = "gaussian-css"
    said.clear()
    assert D.pRF(v, cont, n_workers=1) is None
    assert len(said) == 1 and "cannot be continued with these settings" in said[0][0]
    # an analysis without records (MATLAB's): nothing said, the new d lists its run alone
    path = _saved(v)
    a = session_io.load_analysis_file(path)
    a = PV.without_records(a)
    session_io.save_analysis_file(a, path)
    from mrpytools.edit.filesave import load_analysis
    load_analysis(v, path)
    monkeypatch.setattr(FIT, "PREFIT_BATCH", 32)
    _add_roi(v, "none", [[4, 1, 1]])
    said.clear()
    assert D.pRF(v, _continue_params(v, "ROI: none"), n_workers=1, save=False) is not None
    assert not [t for t, _n in said if "both ways" in t or "Merging fits" in t]
    assert [r.settings_dict()["fit_PREFIT_BATCH"] for r in _records(view_get(v, "analysis"))] \
        == [32.0]


def test_warning_notes_the_commits_read_from_fake_checkouts(tmp_path, monkeypatch):
    """The warning path end to end with commits read from .git folders: an analysis made by one
    checkout's code (its commit read from a fake .git, as core/provenance.py reads it), continued
    by another's with another objective -- the warning notes both commits."""
    sha_a = PV._commit_at(_repo(tmp_path / "a"))
    sha_b = PV._commit_at(_repo(tmp_path / "b", loose=None, packed=SHA2))
    assert (sha_a, sha_b) == (SHA, SHA2)
    v, warns, _said = dog_session(tmp_path, monkeypatch)
    _add_roi(v, "part", [[1, 1, 1], [2, 1, 1]])
    _add_roi(v, "more", [[3, 1, 1]])
    monkeypatch.setattr(PV, "GIT_COMMIT", sha_a)
    params = quick_params(v, [1], algorithm=LM)
    params.restrict = "ROI: part"
    D.pRF(v, params, n_workers=1)
    monkeypatch.setattr(PV, "GIT_COMMIT", sha_b)
    monkeypatch.setattr(FIT, "LEAN_OBJECTIVE", False)
    warns.clear()
    assert D.pRF(v, _continue_params(v, "ROI: more"), n_workers=1) is not None
    assert warns == [
        "(pRF) Continuing analysis 'pRF': the voxels of its scan 1 were fitted with "
        "fit.LEAN_OBJECTIVE True and this run fits with fit.LEAN_OBJECTIVE False -- the analysis "
        "will hold fits made both ways (" + RECORDS_TEXT + ") (also different: commit '%s' / "
        "'%s')" % (SHA, SHA2)]
    assert [r.commit for r in _records(loadmat(_saved(v))["pRF"])] == [SHA, SHA2]


def test_bad_colormap_refused_in_prepare(tmp_path, monkeypatch):
    """An overlay after pRF.m's four whose colormap is neither one of core/colormaps.py's nor in
    driver._COLORMAPS (a misspelled name in EXTRA_OVERLAY_SPECS or HRF_INDEX_SPEC, or a function
    of mlab's that is no colormap) stops prepare -- before anything is computed -- instead of the
    install after the fits; prf_overlays says the same. A colormap that gives no m x 3 map
    (mrLoadRet's two-argument ones) too. The specs as they are resolve to mlab's maps."""
    from mrpytools import mlab
    v, _warns, _said = dog_session(tmp_path, monkeypatch)
    pools = _count_calls(monkeypatch, D, "FitPool")
    firsts = _count_calls(monkeypatch, D, "first_call")
    specs = dict(D.EXTRA_OVERLAY_SPECS)
    specs["theta"] = ((-90.0, 90.0), (-90.0, 90.0), "hsvv")
    monkeypatch.setattr(D, "EXTRA_OVERLAY_SPECS", specs)
    ell = quick_params(v, [1], rfType="gaussian-elliptical", prefitOnly=1.0)
    with pytest.raises(ValueError, match="colormap 'hsvv' is neither a colormap of "
                                         "core/colormaps.py nor in driver._COLORMAPS"):
        D.pRF(v, ell, n_workers=1)
    assert pools == [] and firsts == []
    with pytest.raises(ValueError, match="'hsvv'"):
        D.prf_overlays("Raw", 1, "", extra=("sigmaRatio", "theta"))
    # the HRF library's overlay
    monkeypatch.setattr(D, "HRF_INDEX_SPEC", ((1.0, 20.0), (1.0, 20.0), "sumer"))
    lib = quick_params(v, [1], prefitOnly=1.0, hrfType="GLMsingle library")
    with pytest.raises(ValueError, match="'sumer'"):
        D.prepare_prf(v, lib, n_workers=1, save=False)
    # functions of mlab's that are no colormaps: not called
    for name in ("mcolon", "cell_row", "sprintf_i"):
        assert callable(getattr(mlab, name))
        monkeypatch.setattr(D, "HRF_INDEX_SPEC", ((1.0, 20.0), (1.0, 20.0), name))
        with pytest.raises(ValueError, match="is neither a colormap of core/colormaps.py"):
            D.prepare_prf(v, lib, n_workers=1, save=False)
    # a two-argument colormap of mrLoadRet's: no 256 x 3 map
    monkeypatch.setattr(D, "HRF_INDEX_SPEC", ((1.0, 20.0), (1.0, 20.0), "overlapCmap"))
    with pytest.raises(ValueError, match="not 256 x 3"):
        D.prepare_prf(v, lib, n_workers=1, save=False)
    assert pools == [] and firsts == []
    # the specs as they are: every one resolves, to mlab's map where mlab has it
    monkeypatch.undo()
    for name in list(D.EXTRA_OVERLAY_SPECS) + [D.HRF_INDEX_OVERLAY]:
        rng, clip, cmap = D._overlay_spec(name)
        assert np.shape(cmap) == (256, 3)
    assert np.array_equal(D._colormap("cool"), mlab.cool(256))
    assert np.array_equal(D._colormap("hsv"), mlab.hsv(256))
    assert np.array_equal(D._colormap("summer"), D._summer(256))
