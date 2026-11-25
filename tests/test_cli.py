"""Tests for cli.py's check-session: the report of groups with more auxParams than scans, which
MATLAB's Delete Scan leaves behind (viewSet deleteScan removes scanParams(n), not auxParams(n))."""

import os

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools import cli
from mrpytools.core.mlr import mlr
from mrpytools.core.view import view_set


@pytest.fixture
def linked(tmp_path, monkeypatch):
    """Three scans linked to s1.mat, s2.mat and s3.mat."""
    rng = np.random.default_rng(0)
    v = make_session(str(tmp_path), [rng.normal(size=(3, 3, 2, 4)).astype(np.float32)
                                     for _ in range(3)], monkeypatch=monkeypatch)
    (tmp_path / "Etc").mkdir()
    for s in (1, 2, 3):
        view_set(v, "stimFilename", f"s{s}.mat", s)
    yield v, tmp_path
    mlr.reset()


def test_check_session_reports_matlabs_delete_scan(linked, capsys):
    v, root = linked
    assert cli.main(["check-session", str(root)]) == 0
    assert "no group has more auxParams than scans" in capsys.readouterr().out
    view_set(v, "deleteScan", 1)                          # mrPyTools' Delete Scan: still clean
    assert cli.check_session(str(root)) == []
    view_set(v, "deleteScan", 1, False)                   # MATLAB's
    stamp = os.stat(root / "mrSession.mat").st_mtime_ns
    (found,) = cli.check_session(str(root))
    name, n_scans, n_aux, rows = found
    assert (name, n_scans, n_aux) == ("Raw", 1, 2)
    assert rows == [(1, "run03.nii", "stimFileName: s2.mat"), (None, "", "stimFileName: s3.mat")]
    assert cli.main(["check-session", str(root)]) == 1
    out = capsys.readouterr().out
    assert "group 'Raw': 1 scan(s) but 2 auxParams entries" in out
    assert "run03.nii" in out and "stimFileName: s2.mat" in out and "Nothing was changed." in out
    assert os.stat(root / "mrSession.mat").st_mtime_ns == stamp          # a report only
    assert cli.main(["check-session", str(root / "Raw")]) == 2         # (no mrSession.mat)
    assert "no mrSession.mat" in capsys.readouterr().out


def test_aux_summary_names_what_identifies_a_run():
    from mrpytools.io.matfile import MatStruct
    fid = np.empty((1, 2), dtype=object)
    fid[0, 0], fid[0, 1] = "a.fid", np.zeros((0, 0))
    aux = MatStruct(stimFileName=None, fidFilename=fid,
                    dicomInfo=MatStruct(SeriesNumber=7.0, SeriesDescription="run01"),
                    spikeinfo=MatStruct(filename="run01.nii"))
    assert cli._aux_summary(aux) == ("fidFilename: a.fid; dicomInfo: series 7 run01; "
                                     "spikeinfo for run01.nii")
    assert cli._aux_summary(MatStruct(auxParams=1.0)).startswith("(no stimfile")
    assert cli._aux_summary(None) == "-"


@pytest.mark.session
def test_check_session_on_the_example_session(session_dir, capsys):
    """The example session (read only) has as many auxParams as scans in every group."""
    assert cli.check_session(session_dir) == []
    assert cli.main(["check-session", session_dir]) == 0
