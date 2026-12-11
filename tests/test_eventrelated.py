"""The event-related port against the MATLAB analysis stored in the 7T event-related session.

``Concatenation/erAnal/erAnal.mat`` of that session was written by MATLAB's ``eventRelated`` and
holds the stimulus volumes, the design matrix and the per-voxel estimates, so it is a complete
reference: these tests recompute all of it from the stimfiles and the time series and compare.
They skip when the session is not configured on this machine (``MRPY_TEST_ER_SESSION``:
tests/_example_data.py).

Set ``MRPY_TEST_ER_FULL=1`` to compare every slice instead of a sample (slower).
"""

import os

import numpy as np
import pytest

from mrpytools.analysis.eventrelated import get_r2, load_scan, make_scm, stimconv
from mrpytools.analysis.stimvol import get_stimvol, num2str
from mrpytools.core.mlr import close_session, mlr, open_session
from mrpytools.core.view import new_view, view_get, view_set
from mrpytools.io import matfile
from mrpytools.io.matfile import MatStruct

HDRLEN_SECONDS = 25.0          # params.scanParams{1}.hdrlen of the stored analysis
VARNAME = MatStruct(taskNum=1.0, segmentNum=1.0, varname="location_x_orientation")


@pytest.fixture
def er_view(er_session_dir):
    """A view on the event-related session.

    Function scoped on purpose: the synthetic-session tests in this file call close_session()
    when they finish, so a module-scoped view would go stale halfway through the run."""
    open_session(er_session_dir)
    v = new_view()
    view_set(v, "curGroup", view_get(v, "groupNum", "Concatenation"))
    yield v
    close_session()


@pytest.fixture(scope="module")
def stored(er_session_dir):
    """The stored MATLAB analysis (about 1.5 GB of doubles while it is loaded)."""
    path = os.path.join(er_session_dir, "Concatenation", "erAnal", "erAnal.mat")
    if not os.path.isfile(path):
        pytest.skip("Concatenation/erAnal/erAnal.mat not found in the event-related session")
    a = matfile.loadmat(path)["erAnal"]
    d = a.get("d").flat[0]
    return MatStruct(
        stimvol=[np.asarray(c).ravel() for c in d.get("stimvol").flat],
        stimNames=[str(x) for x in d.get("stimNames").flat],
        scm=np.asarray(d.get("scm")),
        ehdr=np.asarray(d.get("ehdr")), ehdrste=np.asarray(d.get("ehdrste")),
        r2=np.asarray(a.get("overlays").get("data").flat[0]),
        nhdr=float(d.get("nhdr")), hdrlen=float(d.get("hdrlen")), tr=float(d.get("tr")),
        interrogator=str(a.get("overlays").get("interrogator")),
    )


def _d_without_data(v):
    d = load_scan(v, 1, None, 0)
    d.stimfile = view_get(v, "stimFile", 1)
    return d


# --------------------------------------------------------------------------------- stimconv
def test_stimconv_is_a_lagged_stimulus_matrix():
    m = stimconv([1, 0, 0, 1, 0], 3)
    assert m.shape == (5, 3)
    assert np.array_equal(m[:, 0], [1, 0, 0, 1, 0])
    assert np.array_equal(m[:, 1], [0, 1, 0, 0, 1])
    assert np.array_equal(m[:, 2], [0, 0, 1, 0, 0])


def test_num2str_matches_matlab():
    assert num2str(-9.0) == "-9" and num2str(45) == "45" and num2str(0.5) == "0.5"
    assert num2str(np.pi) == "3.1416"


# ------------------------------------------------------------------------- getStimvol (mgl)
@pytest.mark.session
def test_stimvol_from_stimfiles_matches_matlab(er_view, stored, monkeypatch):
    """getStimvol over the 10 mgl stimfiles reproduces the stored stimvol exactly."""
    monkeypatch.setattr(mlr, "disp", lambda m: None)
    d = get_stimvol(_d_without_data(er_view), VARNAME)
    names = [str(x) for x in np.asarray(d.stimNames).ravel()]
    assert names == stored.stimNames
    assert len(d.stimvol) == len(stored.stimvol)
    for i, (got, want) in enumerate(zip(d.stimvol, stored.stimvol)):
        got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
        assert got.size == want.size, f"condition {i}: {got.size} trials, MATLAB had {want.size}"
        assert np.array_equal(got, want), f"condition {i} stim volumes differ"


@pytest.mark.session
def test_stimvols_stay_inside_their_runs(er_view, monkeypatch):
    """Every stim volume of run i falls inside that run's stretch of the concatenation."""
    monkeypatch.setattr(mlr, "disp", lambda m: None)
    d = get_stimvol(_d_without_data(er_view), VARNAME)
    transitions = np.atleast_2d(np.asarray(d.concatInfo.runTransition, dtype=float))
    allvols = np.concatenate([np.asarray(s) for s in d.stimvol])
    assert allvols.min() >= transitions[0, 0]
    assert allvols.max() <= transitions[-1, 1]
    assert allvols.size == np.unique(allvols).size, "a trial ended up in two conditions"


# --------------------------------------------------------------------------------- makescm
@pytest.mark.session
def test_design_matrix_matches_matlab(er_view, stored, monkeypatch):
    """makescm with applyFiltering reproduces the stored (hipass filtered) design matrix -- with
    ``fix_detrend=False``: MATLAB's makescm. The port's default design also gets the linear
    detrend concatTSeries applied to the data (docs/differences.md "The model detrended like the
    data"): it differs from MATLAB's exactly when the concatenation detrended."""
    from mrpytools.analysis.eventrelated import concat_detrended
    monkeypatch.setattr(mlr, "disp", lambda m: None)
    d = get_stimvol(_d_without_data(er_view), VARNAME)
    hdrlen = int(np.ceil(HDRLEN_SECONDS / d.tr))
    fixed = make_scm(d.copy(deep=False), hdrlen, True)
    d = make_scm(d, hdrlen, True, fix_detrend=False)
    assert d.nhdr == stored.nhdr and d.hdrlen == stored.hdrlen
    assert np.asarray(d.scm).shape == stored.scm.shape
    assert np.abs(np.asarray(d.scm) - stored.scm).max() < 1e-12
    differs = np.abs(np.asarray(fixed.scm) - stored.scm).max() > 1e-6
    assert bool(differs) is concat_detrended(d.concatInfo)


@pytest.mark.session
def test_hdrlen_is_rounded_up_in_volumes(er_view, stored):
    """eventRelated passes ceil(hdrlen_seconds / tr) to makescm: ceil(25/1.5) = 17."""
    assert int(np.ceil(HDRLEN_SECONDS / stored.tr)) == int(stored.hdrlen) == 17


# ----------------------------------------------------------------------------------- getr2
@pytest.mark.session
def test_estimates_match_matlab(er_view, stored, monkeypatch):
    """ehdr, ehdrste and r2 recomputed from the time series match the stored analysis -- with
    MATLAB's model (``fix_detrend=False``, what ``event_related(..., matlab=True)`` uses).

    MATLAB stores them as single precision, so the two can differ by one ulp of float32 where
    the double-precision sums happened to land on either side of a rounding boundary.
    """
    monkeypatch.setattr(mlr, "disp", lambda m: None)
    d0 = get_stimvol(_d_without_data(er_view), VARNAME)
    n_slices = int(view_get(er_view, "nSlices", 1))
    slices = (range(1, n_slices + 1) if os.environ.get("MRPY_TEST_ER_FULL")
              else [n_slices // 4, n_slices // 2, (3 * n_slices) // 4])
    compared = 0
    for s in slices:
        d = load_scan(er_view, 1, None, [s, s])
        d.stimvol = d0.stimvol
        d = make_scm(d, int(np.ceil(HDRLEN_SECONDS / d.tr)), True, fix_detrend=False)
        d = get_r2(d, verbose=False)
        for name, got, want in (("ehdr", d.ehdr[:, :, 0], stored.ehdr[:, :, s - 1]),
                                ("ehdrste", d.ehdrste[:, :, 0], stored.ehdrste[:, :, s - 1]),
                                ("r2", d.r2[:, :, 0], stored.r2[:, :, s - 1])):
            got = np.asarray(got, dtype=np.float32)
            want = np.asarray(want, dtype=np.float32)
            assert np.array_equal(np.isfinite(got), np.isfinite(want)), \
                f"slice {s} {name}: NaN/Inf voxels differ from MATLAB"
            fin = np.isfinite(got) & np.isfinite(want)
            if not fin.any():
                continue
            diff = np.abs(got[fin].astype(float) - want[fin].astype(float))
            scale = np.maximum(np.abs(want[fin].astype(float)), 1e-9)
            assert (diff / scale).max() < 1e-5, \
                f"slice {s} {name}: max relative difference {(diff / scale).max():.3e}"
            compared += int(fin.sum())
    assert compared > 0, "no finite voxels were compared"


@pytest.mark.session
def test_r2_is_the_variance_explained(er_view, monkeypatch):
    """r2 = 1 - SSresidual/SStotal, recomputed the long way for a handful of voxels."""
    monkeypatch.setattr(mlr, "disp", lambda m: None)
    d0 = get_stimvol(_d_without_data(er_view), VARNAME)
    s = int(view_get(er_view, "nSlices", 1)) // 2
    d = load_scan(er_view, 1, None, [s, s])
    d.stimvol = d0.stimvol
    d = make_scm(d, int(np.ceil(HDRLEN_SECONDS / d.tr)), True)
    d = get_r2(d, verbose=False)
    scm = np.asarray(d.scm)
    for x, y in ((60, 60), (55, 70), (70, 45)):
        ts = np.asarray(d.data[x, y, 0], dtype=float)
        if not np.isfinite(ts).all():
            continue
        pct = 100.0 * (ts - ts.mean()) / ts.mean()
        beta = np.linalg.pinv(scm) @ pct
        expected = 1.0 - ((pct - scm @ beta) ** 2).sum() / (pct ** 2).sum()
        assert abs(float(d.r2[x, y, 0]) - expected) < 1e-9


# ----------------------------------------------------------------- the overlay MATLAB stored
@pytest.mark.session
def test_stored_analysis_uses_the_eventrelated_interrogator(stored):
    assert stored.interrogator == "eventRelatedPlot"


# ------------------------------------------------------- the driver, on a synthetic session
NX, NY, NZ, NT, JUNK = 4, 3, 2, 61, 1
STIMVOL = [np.array([3.0, 18.0, 33.0, 48.0]), np.array([9.0, 24.0, 39.0, 54.0])]
HDRLEN = 6


@pytest.fixture
def syn_view(tmp_path, monkeypatch):
    """One scan whose voxels respond to condition 1 with a known, delayed response."""
    from _session_factory import make_session
    rng = np.random.default_rng(0)
    response = np.array([0.0, 1.0, 3.0, 2.0, 0.5, 0.0])       # percent signal change, peak at lag 2
    signal = np.zeros(NT - JUNK)
    for onset in STIMVOL[0]:
        for lag, amp in enumerate(response):
            if int(onset) - 1 + lag < signal.size:
                signal[int(onset) - 1 + lag] += amp
    base = 1000.0
    data = np.empty((NX, NY, NZ, NT), dtype=np.float32)
    data[:, :, :, :JUNK] = base
    data[:, :, :, JUNK:] = (base * (1.0 + signal / 100.0))[None, None, None, :]
    data[:, :, :, JUNK:] += rng.normal(0.0, 0.5, size=(NX, NY, NZ, NT - JUNK))
    v = make_session(str(tmp_path), [data], junk=JUNK, monkeypatch=monkeypatch)
    monkeypatch.setattr(mlr, "disp", lambda m: None)
    yield v
    close_session()


def _driver_params(v):
    from mrpytools.analysis.eventrelated import default_eventrelated_params
    p = default_eventrelated_params(v, "Raw", hdrlen=HDRLEN * float(view_get(v, "framePeriod", 1)),
                                    apply_filtering=False, save_name="erAnal")
    return p


def test_event_related_installs_the_analysis_and_overlay(syn_view):
    from mrpytools.analysis.eventrelated import event_related
    d = event_related(syn_view, _driver_params(syn_view), stimvol=STIMVOL, save=False, verbose=False)
    a = view_get(syn_view, "analysis")
    assert a.name == "erAnal" and a.type == "erAnal" and a.function == "eventRelated"
    assert a.guiFunction == "eventRelatedGUI" and a.reconcileFunction == "defaultReconcileParams"
    assert view_get(syn_view, "overlayNames") == ["r2"]
    from mrpytools.plugins.registry import analysis_type_of, check_analysis_struct
    assert analysis_type_of(a).name == "eventRelated" and check_analysis_struct(a) == []
    o = view_get(syn_view, "overlay")
    assert o.interrogator == "eventRelatedPlot" and o.colormapType == "setRangeToMax"
    assert np.asarray(o.colormap).shape == (256, 3)
    assert np.array_equal(np.ravel(o.range), [0.0, 1.0])
    assert d.ehdr.shape == (NX, NY, NZ, 2, HDRLEN) and d.ehdr.dtype == np.float32
    assert d.ehdrste.shape == d.ehdr.shape and d.r2.shape == (NX, NY, NZ)
    assert int(d.nhdr) == 2 and int(d.hdrlen) == HDRLEN
    assert np.asarray(d.scm).shape == (NT - JUNK, 2 * HDRLEN)


def test_event_related_recovers_the_response(syn_view):
    from mrpytools.analysis.eventrelated import event_related
    d = event_related(syn_view, _driver_params(syn_view), stimvol=STIMVOL, save=False, verbose=False)
    hdr1 = np.asarray(d.ehdr)[:, :, :, 0, :].reshape(-1, HDRLEN).mean(axis=0)
    hdr2 = np.asarray(d.ehdr)[:, :, :, 1, :].reshape(-1, HDRLEN).mean(axis=0)
    assert int(np.argmax(hdr1)) == 2, f"peak at lag {np.argmax(hdr1)}, expected 2"
    assert hdr1.max() > 2.0 and np.abs(hdr2).max() < hdr1.max() / 3
    assert np.nanmean(d.r2) > 0.8


def test_event_related_matches_a_plain_least_squares_fit(syn_view):
    """The blocked, vectorised getr2 gives the same answer as a per-voxel lstsq."""
    from mrpytools.analysis.eventrelated import event_related
    d = event_related(syn_view, _driver_params(syn_view), stimvol=STIMVOL, save=False, verbose=False)
    scm = np.asarray(d.scm)
    raw = load_scan(syn_view, 1, None, None)
    for x, y, z in ((0, 0, 0), (2, 1, 1), (3, 2, 0)):
        ts = np.asarray(raw.data[x, y, z], dtype=float)
        pct = 100.0 * (ts - ts.mean()) / ts.mean()
        beta = np.linalg.inv(scm.T @ scm) @ scm.T @ pct
        got = np.asarray(d.ehdr)[x, y, z].reshape(-1)
        assert np.abs(got - beta).max() < 1e-4


def test_load_scan_takes_a_group_name(syn_view):
    """loadScan's group as a name, as MATLAB's viewGets take it (the port crashed: float('Raw'),
    found writing docs/mr_disp_overlay.md, 2026-12-08): the same data, d.groupNum the number."""
    by_number = load_scan(syn_view, 1, 1, None)
    by_name = load_scan(syn_view, 1, "Raw", None)
    assert by_name.groupNum == by_number.groupNum == 1.0
    np.testing.assert_array_equal(np.asarray(by_name.data), np.asarray(by_number.data))
    with pytest.raises(ValueError, match="No group Nowhere"):
        load_scan(syn_view, 1, "Nowhere", None)


def test_event_related_saves_a_loadable_analysis(syn_view, tmp_path):
    from mrpytools.analysis.eventrelated import event_related
    event_related(syn_view, _driver_params(syn_view), stimvol=STIMVOL, save=True, verbose=False)
    path = os.path.join(str(tmp_path), "Raw", "erAnal", "erAnal.mat")
    assert os.path.isfile(path)
    saved = matfile.loadmat(path)["erAnal"]
    assert str(saved.get("type")) == "erAnal" and str(saved.get("function")) == "eventRelated"
    sd = saved.get("d").flat[0]
    assert np.asarray(sd.get("ehdr")).shape == (NX, NY, NZ, 2, HDRLEN)
    assert [str(x) for x in sd.get("stimNames").flat] == ["1", "2"]


def test_get_num_slices_at_a_time_follows_maxblocksize(monkeypatch):
    from mrpytools.analysis import eventrelated as er
    monkeypatch.setattr(er, "get_pref", lambda name: 250000000 if name == "maxBlocksize" else None)
    # 250 MB / (8 bytes * 100 volumes * 64*64) = 76.3 slices
    n_slices, raw, n_rows, precision = er.get_num_slices_at_a_time(100, [64, 64, 20])
    assert n_slices == 76 and abs(raw - 76.293) < 0.01 and n_rows == 64 and precision == "double"
    # a long concatenation of big slices: less than one slice fits, so rows are split
    n_slices, raw, n_rows, precision = er.get_num_slices_at_a_time(1680, [120, 120, 52])
    assert n_slices == 1 and raw < 2 and n_rows == 120


def test_check_eventrelated_params_migrates_old_scan_params():
    """checkEventRelatedParams moves pre-stimvolVarInfo fields where getStimvol expects them.

    This is the path taken when a params structure is read back out of a saved analysis
    (Analysis > View/Modify Params & Recompute)."""
    from mrpytools.analysis.eventrelated import check_eventrelated_params
    from mrpytools.core.view import to_cell
    old = MatStruct(scan="1: a scan", description="d", hdrlen=25.0, preprocess="",
                    taskNum=2.0, phaseNum=1.0, segmentNum=3.0, varname="orientation")
    params = MatStruct(groupName="Raw", saveName="erAnal", scanNum=np.array([[1.0]]),
                       scanParams=to_cell([old]))
    out = check_eventrelated_params(params)
    sp = out.scanParams.ravel(order="F")[0]
    assert "varname" not in sp and "taskNum" not in sp and "segmentNum" not in sp
    info = sp.stimvolVarInfo
    assert info.varname == "orientation" and info.taskNum == 2.0 and info.segmentNum == 3.0
    assert sp.hdrlen == 25.0 and sp.description == "d"      # untouched
    # already-migrated params are left alone
    assert check_eventrelated_params(out).scanParams.ravel(order="F")[0].stimvolVarInfo is info


def test_parse_cond_handles_matlab_ranges():
    from mrpytools.analysis.stimvol import _parse_cond
    assert np.array_equal(_parse_cond("[1 2 3]"), [1, 2, 3])
    assert np.array_equal(_parse_cond("1"), [1])
    assert np.array_equal(_parse_cond("[1:3]"), [1, 2, 3])
    assert np.array_equal(_parse_cond("[0:2:6]"), [0, 2, 4, 6])


# ------------------------------------------------------------------- eventRelatedPlot
def test_getcolor_and_getsymbol_match_matlab():
    """getcolor(i) = 'gkrbcm'(mod(i,6)+1), getsymbol(i) = 'xov^sd<>ph'(mod(i,10)+1)."""
    from mrpytools.plot.interrogators import getcolor, getsymbol
    assert [getsymbol(i) for i in range(1, 11)] == list("ov^sd<>phx")
    assert getcolor(1) == (0, 0, 0) and getcolor(2) == (1, 0, 0) and getcolor(3) == (0, 0, 1)
    assert getcolor(6) == (0, 1, 0)            # wraps back to 'g'


def test_event_related_plot_on_a_synthetic_analysis(syn_view):
    """The interrogator reads the installed analysis and lays out MATLAB's three subplots."""
    from mrpytools.analysis.eventrelated import event_related
    from mrpytools.plot.interrogators import event_related_plot
    event_related(syn_view, _driver_params(syn_view), stimvol=STIMVOL, save=False, verbose=False)
    spec = event_related_plot(syn_view, 1, 1, 2, 1, 1)
    assert spec.name == "eventRelatedPlot" and (spec.nrows, spec.ncols) == (2, 2)
    by_pos = {(p.row, p.col): p for p in spec.panels}
    assert set(by_pos) == {(0, 0), (1, 0)}                 # no ROI was clicked
    ts, hdr = by_pos[(0, 0)], by_pos[(1, 0)]
    assert ts.colspan == 2 and ts.xlabel == "Volume number"
    assert np.size(ts.traces[0].y) == NT - JUNK
    assert len(ts.vlines) == sum(len(s) for s in STIMVOL)  # a line per stimulus onset
    assert [t.label for t in ts.traces[1:]] == ["1 (n=4)", "2 (n=4)"]
    assert hdr.title.startswith("Voxel (2,1,1): r2=") and hdr.ylabel == "% Signal change"
    assert len(hdr.traces) == 2 and hdr.xlim == (0.0, 1.5 * (HDRLEN - 1) + 0.75)
    assert all(t.err is not None for t in hdr.traces)      # errorbar(), not plot()
    assert [t.symbol for t in hdr.traces] == ["o", "v"]


def test_event_related_plot_needs_an_analysis_for_the_scan(syn_view, monkeypatch):
    from mrpytools.plot.interrogators import event_related_plot
    msgs = []
    monkeypatch.setattr(mlr, "disp", msgs.append)
    assert event_related_plot(syn_view, 1, 1, 1, 1, 1) is None
    assert any("Event related not for scan" in m for m in msgs)


@pytest.mark.session
def test_event_related_plot_reads_the_matlab_analysis(er_view, er_session_dir, monkeypatch):
    """Loading MATLAB's erAnal.mat into the view and interrogating a voxel."""
    monkeypatch.setattr(mlr, "disp", lambda m: None)
    from mrpytools.plot.interrogators import event_related_plot
    a = matfile.loadmat(os.path.join(er_session_dir, "Concatenation", "erAnal",
                                     "erAnal.mat"))["erAnal"]
    view_set(er_view, "newAnalysis", a)
    assert view_get(er_view, "overlay").interrogator == "eventRelatedPlot"
    spec = event_related_plot(er_view, 1, 1, 60, 60, 26)
    by_pos = {(p.row, p.col): p for p in spec.panels}
    ts, hdr = by_pos[(0, 0)], by_pos[(1, 0)]
    assert np.size(ts.traces[0].y) == 1680 and len(ts.vlines) == 277
    assert [t.label for t in ts.traces[1:]] == [
        "location=-9 and orientation=45 (n=68)", "location=-9 and orientation=135 (n=70)",
        "location=9 and orientation=45 (n=69)", "location=9 and orientation=135 (n=70)"]
    assert len(hdr.traces) == 4 and np.size(hdr.traces[0].y) == 17
    assert hdr.xlim == (0.0, 24.75)                        # tr*(hdrlen-1) + tr/2
    # the plotted response is exactly what is stored in the analysis
    stored_ehdr = np.asarray(a.get("d").flat[0].get("ehdr"))[59, 59, 25]
    for i, t in enumerate(hdr.traces):
        assert np.allclose(t.y, stored_ehdr[i], rtol=0, atol=0)


# ------------------------------------------------------- MATLAB's round where the port had Python's
def test_stim_duration_in_trs_rounds_halves_away_from_zero():
    """getStimvol.m:337: stimDurations = max(1, round(stimDuration/tr)) with MATLAB's round, so a
    duration of 2.5 or 4.5 TRs is 3 or 5 (Python's round gave 2 and 4)."""
    for dur_s, trs in ((5.0, 3), (9.0, 5), (3.0, 2), (0.5, 1)):
        d = MatStruct(stimfile=[MatStruct(filetype="stimvol", stimvol=[np.array([2.0, 10.0])])],
                      tr=2.0, dim=np.array([[2.0, 2.0, 1.0, 20.0]]))
        out = get_stimvol(d, MatStruct(varname="x", stimDuration=dur_s))
        assert np.asarray(out.stimDurations[0]).tolist() == [trs, trs], dur_s


def test_params_dialog_round_matches_matlab():
    """mrParamsDialog's round=1 is MATLAB's round (-2.5 -> -3; the port had floor(x+0.5) -> -2),
    and an integer round=N > 1 keeps N-1 decimal digits."""
    from mrpytools.core.paramsinfo import parse_params_info, parse_value
    one = parse_params_info([["n", 0.0, "round=1"]])[0]
    assert parse_value(one, "-2.5", 0.0) == -3.0 and parse_value(one, "2.5", 0.0) == 3.0
    assert parse_value(one, "0.49999999999999994", 1.0) == 0.0
    three = parse_params_info([["n", 0.0, "round=3"]])[0]
    assert parse_value(three, "1.23456", 0.0) == pytest.approx(1.23)


# ------------------------------------------- the analyses' matlab=True reaches getStimvol
def test_the_analyses_matlab_switch_reaches_get_stimvol(tmp_path, monkeypatch):
    """A concatenation of three runs whose second has no stimfile: getStimvol refuses it by
    default (analysis/stimvol.py), MATLAB's takes the two stimfiles in order -- run 3's events
    put into run 2, none in run 3. eventRelated, eventRelatedGlm and GLM_v2's glmAnalysis
    refuse it by default and, with ``matlab=True``, compute with MATLAB's events, as MATLAB
    does (recorded 'matlab'); stimvol.py's module switch still decides a default run."""
    from _session_factory import make_session
    from mrpytools.analysis import stimvol as SV
    from mrpytools.analysis.concat import concat_tseries
    from mrpytools.analysis.eventrelated import default_eventrelated_params, event_related
    from mrpytools.analysis.glm import event_related_glm
    from mrpytools.analysis.glmv2 import analysis as GA
    from mrpytools.analysis.glmv2.dialogs import glm_analysis_gui
    from mrpytools.mlab import as_cell_items, cell_row
    rng = np.random.default_rng(3)
    datas = [(1000 + rng.standard_normal((2, 2, 1, 40))).astype(np.float32) for _ in range(3)]
    root = str(tmp_path / "s")
    v = make_session(root, datas, junk=0, tr=1.5, monkeypatch=monkeypatch)
    monkeypatch.setattr(mlr, "disp", lambda m: None)
    try:
        os.makedirs(os.path.join(root, "Etc"))
        for s, shift in ((1, 0.0), (3, 2.0)):                   # run 2 has no stimfile
            matfile.savemat(os.path.join(root, "Etc", f"stim{s}.mat"),
                            {"stimvol": cell_row([np.array([[3.0, 13.0, 23.0]]) + shift,
                                                  np.array([[8.0, 18.0, 28.0]]) + shift]),
                             "stimNames": cell_row(["A", "B"])})
            view_set(v, "curScan", s)
            view_set(v, "stimfilename", f"stim{s}.mat")
        concat_tseries(v, concat_tseries(v, just_get_params=True, default_params=True))
        view_set(v, "curGroup", 2)
        matlab_events = [np.array([3.0, 13.0, 23.0, 45.0, 55.0, 65.0]),
                         np.array([8.0, 18.0, 28.0, 50.0, 60.0, 70.0])]
        er = default_eventrelated_params(v, "Concatenation", scan_list=[1], hdrlen=6.0)
        glm = event_related_glm(v, just_get_params=True, default_params=True, scan_list=[1])
        v2 = glm_analysis_gui(v, default_params=True, group_name="Concatenation", scan_list=[1],
                              matlab=True)
        for run, params in ((event_related, er), (event_related_glm, glm),
                            (GA.glm_analysis, v2)):
            kw = {"save": False} if run is GA.glm_analysis else {"save": False, "verbose": False}
            with pytest.raises(ValueError, match="has no stimfile"):
                run(v, params.copy(deep=False), **kw)
            run(v, params.copy(deep=False), matlab=True, **kw)
            a = view_get(v, "analysis")
            assert a.params.mrpytoolsStatistics == "matlab", run
            got = [np.ravel(np.asarray(s, dtype=float)) for s in as_cell_items(a.d[0, 0].stimvol)]
            assert len(got) == 2, run
            for g, w in zip(got, matlab_events):
                np.testing.assert_array_equal(g, w)
        # stimvol.py's module switch decides a default run (matlab=False passes None)
        monkeypatch.setattr(SV, "MATLAB_STIMFILES_IN_ORDER", True)
        event_related(v, er.copy(deep=False), save=False, verbose=False)
        assert view_get(v, "analysis").params.mrpytoolsStatistics == "corrected"
    finally:
        close_session()
