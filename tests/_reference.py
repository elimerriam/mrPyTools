"""The MATLAB reference suites: one place that knows every comparison with MATLAB -- the file its
tests need (validation/reference_<name>.mat, git-ignored and made by a check script in MATLAB),
the MATLAB command that makes it -- and whether the files present are the ones recorded in the
committed manifest, validation/reference_manifest.json.

A test module that compares with MATLAB marks itself and gets its file through :func:`reference`
(or :func:`reference_path`)::

    from _reference import reference

    pytestmark = pytest.mark.matlab_reference("phase4")

    @pytest.fixture(scope="module")
    def ref():
        return reference("phase4")

A missing file skips the test with one uniform reason -- "MATLAB reference 'phase4' missing:
validation/reference_phase4.mat -- run phase4_check('~/path/to/the/example/session') in MATLAB"
(the folder configured on this computer: "The data sets" below) -- or, with
``pytest --require-reference`` (or ``MRPY_REQUIRE_REFERENCE=1``), fails it. At the end of every
run tests/conftest.py prints a "MATLAB references" section (:class:`Tracker`): each suite compared
(its tests ran) or missing (how many tests skipped, and the command that makes the file), the
file's SHA-256 prefix, the MATLAB version and mrTools commit it was made with when known, and
whether it is the file the manifest records. tools/reference_manifest.py prints the same status
and updates the manifest (:func:`main`). Only the tests a run selects count (-k, -m and --deselect
leave the others out: those suites are "not run").

With --require-reference a selected suite whose file is present but none of whose tests compared
anything (all skipped for another reason -- a data folder missing, say -- or errors) also fails
the run, and every skipped test of a selected suite is listed with its reason (a partial skip
passes, but not silently).

The manifest records the reference_<name>.mat files only. Two suites also read other
MATLAB-made files, which it does not record: phase1 the session mrInit made in MATLAB
(validation/out/mrinit/, test_mrinit_matches_matlab) and phase4 the ROI file MATLAB saved
(validation/out/phase4/rA.mat, test_matlab_saved_roi_loads). Their check script writes them in the
same run as its reference file (README.md, "Validation status", says so).

To add a suite (e.g. 'plots', validation/plots_check.m -> reference_plots.mat): one
:class:`Suite` in :data:`SUITES`, the two declarations above in its test module (in place of its
own skip), then -- once MATLAB has made the file -- ``python tools/reference_manifest.py --update
plots`` and commit the manifest. tests/test_reference_status.py fails while a test module reads a
reference_*.mat without going through this module.

The manifest
------------
The reference files are machine-made and not in git; the manifest is. Per file it records the
SHA-256 and size, when and on which platform MATLAB wrote it (the MAT header), the MATLAB
version, the mrTools commit and whether that checkout had local changes, the mrPyTools commit of
the check script, the script and its arguments -- from the file's ``ref.meta``
(validation/referenceMeta.m, written by every check script since 2026-11-25) or, for older files,
from what they hold (``ref.matlabVersion``; the session as ``ref.homeDir``/``ref.sessionPath``);
unknown fields are null. It is the record of which reference files the validation was last
proven against. MATLAB stores the time in every file it saves, so a file made again -- even on the
same machine, with the same MATLAB and mrTools -- has another hash. The states:

* ``recorded``: the file is the one in the manifest;
* ``differs`` / ``unrecorded``: the file is not the one the manifest records (or has no entry).
  The comparisons run against it all the same and the summary says so; with
  ``--require-reference`` the run then fails (exit status 1) after the tests, because the
  manifest would no longer describe what was compared: if the new file is intended, run
  ``python tools/reference_manifest.py --update <name>`` and commit the manifest;
* ``missing``: the comparisons skip (fail with --require-reference). An entry for a file that is
  not on this machine is kept (another machine has the file), and shown.

The data sets
-------------
The repository is public: no suite's text and no manifest entry names a data set's folder. A
suite's command holds the data sets it needs as placeholders -- '{MRPY_TEST_SESSION}', which a
path inside the folder may follow, a pattern finding its one file
('{MRPY_TEST_SURFRELAX}/*_mprage_pp.img') -- and :func:`fill` puts in the folder configured on
this computer when the text is shown (tests/_example_data.py: the environment variable, or
tests/local_data_paths.json, which tests/conftest.py and tools/reference_manifest.py read); a
data set not configured shows as '<MRPY_TEST_SESSION>'. The manifest records a check script's
arguments the same way (:func:`portable_argument`): a path that is a configured data set's folder
or lies inside one as '$MRPY_TEST_SESSION' and the part below it, where a name that starts with
the subject's ID or the scan's date is '*_<the rest>' ('$MRPY_TEST_SURFRELAX/*_mprage_pp.img');
folders are compared by their real paths too (one reached through a link). The status shows them
with this computer's folders put back (:func:`shown_argument`). ``--update`` warns about a path
argument it could not record so (its data set not configured here). The arguments are for
reading only: whether a file is the one recorded is decided by its SHA-256 alone.

References made with another program
------------------------------------
A suite whose ``tool`` is not 'MATLAB' is made by a shell script with that program (today one:
'afniprf6', AFNI's elliptical pRF model, validation/afni_prf6_check.sh run with sh with AFNI on
the PATH). Its file is a NIfTI and it comes with a JSON ``sidecar`` written in the same run
(validation/reference_<name>.json): the program's version, the date, the platform, the script,
the mrPyTools commit, the runs that failed. Everything above applies, with these differences:
the command is a shell command (how_to_make: "run sh validation/... in the repository's
folder (AFNI on the PATH)"), the skip reason starts with the tool's name ("AFNI reference
'afniprf6' missing: ..."), the reference counts as present only when both files are, the
manifest entry takes its provenance from the sidecar (``<tool>_version``, e.g. afni_version, in
place of matlab_version; created, platform, script, arguments, mrpytools_commit) and records the
sidecar's SHA-256 too -- a sidecar made again makes the entry 'differs' --, and
:func:`reference` returns a :class:`SidecarReference` (the NIfTI's data and header as
mrpytools.io.nifti reads them, and the sidecar as a dict). The end-of-run section and the tool
name the tools ("MATLAB and AFNI references"); with MATLAB suites alone every text is as it was.
The tool's closing line says what to do first for the missing files, per tool (MATLAB's addpath;
an AFNI suite's shell command in the repository's folder with AFNI on the PATH).
"""

from __future__ import annotations

import argparse
import collections
import datetime
import glob
import hashlib
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass

__all__ = ["Suite", "SUITES", "CONFIG", "MARKER", "REQUIRE_OPTION", "REQUIRE_ENV", "reference",
           "reference_path", "missing_reason", "file_record", "ref_provenance", "read_manifest",
           "write_manifest", "manifest_entry", "suite_status", "Status", "Tracker", "TRACKER",
           "main", "SidecarReference", "read_sidecar_reference", "sidecar_provenance",
           "DATA_NAMES", "data_path", "load_local_paths", "fill", "portable_argument",
           "shown_argument"]

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(TESTS_DIR)

MARKER = "matlab_reference"
REQUIRE_OPTION = "--require-reference"
REQUIRE_ENV = "MRPY_REQUIRE_REFERENCE"
TOOL = "python tools/reference_manifest.py"
MATLAB_PATH = "addpath ~/proj/mrPyTools/validation, with mrTools on the MATLAB path"
MANIFEST_FORMAT = 1
ENTRY_FIELDS = ("file", "sha256", "size", "created", "platform", "matlab_version",
                "mrtools_commit", "mrtools_modified", "mrpytools_commit", "script", "arguments",
                "recorded")


@dataclass(frozen=True)
class Suite:
    """One comparison with a reference made outside mrPyTools: the reference file (in
    validation/) its tests need, the script that writes it, the command that runs the script
    (for MATLAB after ``addpath ~/proj/mrPyTools/validation``), the test files, what has to be
    done first, and conditions worth knowing. ``tool``: who makes the file -- 'MATLAB' (a MAT
    file holding ``ref``) or a program run by a shell script ('AFNI': a NIfTI, with the JSON
    ``sidecar`` written beside it; module docstring, "References made with another program").
    The command, ``first`` and ``notes`` name the data sets by placeholder only
    ('{MRPY_TEST_SESSION}'; module docstring, "The data sets"): :meth:`how_to_make` fills them
    in."""
    name: str
    file: str
    script: str
    command: str
    tests: tuple = ()
    first: str = ""
    notes: str = ""
    tool: str = "MATLAB"
    sidecar: str = ""

    @property
    def matlab(self) -> bool:
        return self.tool == "MATLAB"

    def files(self) -> tuple:
        """The files the suite needs: its reference file, and its sidecar if it has one."""
        return (self.file, self.sidecar) if self.sidecar else (self.file,)

    def how_to_make(self) -> str:
        """'run <command> in MATLAB[, after <first>]', with this computer's data folders
        (:func:`fill`)."""
        command, first = fill(self.command), fill(self.first)
        if self.matlab:
            text = f"run {command} in MATLAB"
        else:
            text = f"run {command} in the repository's folder ({self.tool} on the PATH)"
        return text + f", after {first}" if first else text


#: every reference suite, in the order of HANDOFF.md's validation record (README.md has the
#: procedures in full)
SUITES: dict = {s.name: s for s in (
    Suite("phase0", "reference_phase0.mat", "phase0_check.m",
          "phase0_check('{MRPY_TEST_SESSION}', '/tmp/mrpy_phase0_copy')",
          ("tests/test_session_reference.py",),
          first="mrpytools roundtrip {MRPY_TEST_SESSION} /tmp/mrpy_phase0_copy in the venv",
          notes="it also checks that MATLAB reads the Python-written copy"),
    Suite("phase1", "reference_phase1.mat", "phase1_check.m",
          "phase1_check('{MRPY_TEST_SESSION}')", ("tests/test_phase1_reference.py",),
          notes="mrLoadRet not running; answer y, then n, to mrReadme's two questions"),
    Suite("phase2", "reference_phase2.mat", "phase2_check.m",
          "phase2_check('{MRPY_TEST_SESSION}')", ("tests/test_phase2_reference.py",),
          notes="mrLoadRet not running"),
    Suite("phase4", "reference_phase4.mat", "phase4_check.m",
          "phase4_check('{MRPY_TEST_SESSION}')", ("tests/test_phase4_reference.py",),
          notes="mrLoadRet not running, Image Processing Toolbox; run it a second time after "
                "pytest has written validation/out/phase4/py_*.mat"),
    Suite("phase5", "reference_phase5.mat", "phase5_check.m",
          "phase5_check('{MRPY_TEST_SESSION}')", ("tests/test_phase5_reference.py",),
          notes="mrLoadRet not running, Image Processing Toolbox"),
    Suite("motion", "reference_motion.mat", "motion_check.m", "motion_check",
          ("tests/test_motion_reference.py",),
          notes="addpath(genpath('~/proj/mrTools')) first"),
    Suite("glm", "reference_glm.mat", "glm_check.m",
          "glm_check('{MRPY_TEST_ER_SESSION}')",
          ("tests/test_glm_reference.py",), notes="mrTools and mgl on the MATLAB path"),
    Suite("plots", "reference_plots.mat", "plots_check.m",
          "plots_check('{MRPY_TEST_SESSION}', '{MRPY_TEST_ER_SESSION}', '{MRPY_TEST_SURFRELAX}')",
          ("tests/test_plots_reference.py",),
          notes="mrLoadRet not running; addpath(genpath('~/proj/mrTools')) first"),
    Suite("combine", "reference_combine.mat", "combine_check.m",
          "combine_check('{MRPY_TEST_SESSION}')", ("tests/test_combine_reference.py",),
          notes="mrLoadRet not running; addpath(genpath('~/proj/mrTools')) first; needs the "
                "Statistics Toolbox (clusterComMax also the Image Processing Toolbox); the "
                "argument (the session) is optional"),
    Suite("combinebase", "reference_combinebase.mat", "combinebase_check.m",
          "combinebase_check('{MRPY_TEST_SESSION}')", ("tests/test_combine_basespace.py",),
          notes="mrLoadRet not running; addpath(genpath('~/proj/mrTools')) first; the left flat "
                "and the Averages corAnal; read only on the session, the export part runs on a "
                "copy it makes in a temporary folder"),
    Suite("interp", "reference_interp.mat", "interp_check.m", "interp_check",
          ("tests/test_interp_reference.py",),
          notes="mrLoadRet need not be closed; addpath(genpath('~/proj/mrTools')) first; needs no "
                "session and no toolbox: interp3 / interpn / interp2 / warpAffine3 / warpAffineInterp3 "
                "with 'cubic' and 'spline' on random volumes it makes (errors recorded, not raised); "
                "nothing is saved but the reference"),
    Suite("export", "reference_export.mat", "export_check.m",
          "export_check('{MRPY_TEST_SESSION}')", ("tests/test_export_reference.py",),
          notes="mrLoadRet not running; addpath(genpath('~/proj/mrTools')) first; needs the "
                "Statistics Toolbox (nanmean) and the Image Processing Toolbox (montage); "
                "writes only into a temporary folder"),
    Suite("render3d", "reference_render3d.mat", "render3d_check.m",
          "render3d_check('{MRPY_TEST_SESSION}')", ("tests/test_render3d_reference.py",),
          notes="mrLoadRet not running; addpath(genpath('~/proj/mrTools')) first (renderIn3D "
                "is in Plugin/GLM_v2); records renderIn3D's errors and goes on"),
    Suite("spikes", "reference_spikes.mat", "spikes_check.m",
          "spikes_check('{MRPY_TEST_ER_SESSION}', '{MRPY_TEST_SESSION}')",
          ("tests/test_spikes_reference.py",),
          notes="mrLoadRet not running; addpath(genpath('~/proj/mrTools')) first; the second "
                "argument (Averages scan 1, 2.4 GB as double in MATLAB) is optional"),
    Suite("anatomy", "reference_anatomy.mat", "anatomy_check.m",
          "anatomy_check('{MRPY_TEST_SESSION}', '{MRPY_TEST_SURFRELAX}')",
          ("tests/test_anatomy_reference.py", "tests/test_multibase_reference.py"),
          notes="mrLoadRet not running; addpath(genpath('~/proj/mrTools')) first (the "
                "mlrAnatomy plugin and mrUtilities' FreeSurfer label import); writes only into "
                "a temporary folder; section E opens an invisible figure"),
    Suite("glmv2", "reference_glmv2.mat", "glmv2_check.m",
          "glmv2_check('{MRPY_TEST_ER_SESSION}')",
          ("tests/test_glmv2_reference.py", "tests/test_glmv2_params_reference.py",
           "tests/test_glmv2_analysis_reference.py", "tests/test_glmplot_reference.py"),
          notes="mrLoadRet not running; addpath(genpath('~/proj/mrTools')) and "
                "addpath(genpath('~/proj/mgl')) first; runs GLM_v2's glmAnalysis on a few slices "
                "with saveAnalysis replaced by a temporary stub: nothing is written into the "
                "session; section F calls glmPlot with invisible figures, deleted after each case"),
    Suite("glmv2plots", "reference_glmv2plots.mat", "glmv2plots_check.m",
          "glmv2plots_check('{MRPY_TEST_SESSION}', '{MRPY_TEST_ER_SESSION}')",
          ("tests/test_glmv2plots_reference.py",),
          notes="mrLoadRet not running; addpath(genpath('~/proj/mrTools')) first; GLM_v2's "
                "interrogators, their figures deleted at the end"),
    Suite("glmv2tools", "reference_glmv2tools.mat", "glmv2tools_check.m",
          "glmv2tools_check('{MRPY_TEST_SESSION}')",
          ("tests/test_glmv2tools_reference.py",),
          notes="mrLoadRet not running; addpath(genpath('~/proj/mrTools')) first; ROI > "
                "Transform's functions and Apply MotionComp Transforms on data in memory or in a "
                "temporary folder"),
    Suite("roimenu", "reference_roimenu.mat", "roimenu_check.m",
          "roimenu_check('{MRPY_TEST_SESSION}')", ("tests/test_roimenu_reference.py",),
          notes="mrLoadRet not running; addpath(genpath('~/proj/mrTools')) first; ROI > "
                "Convert and ROI > Show > Set Group on views in memory (stand-in dialogs; "
                "nothing is saved into the session)"),
    Suite("filemenu", "reference_filemenu.mat", "filemenu_check.m", "filemenu_check",
          ("tests/test_filemenu_reference.py",),
          notes="mrLoadRet not running; addpath(genpath('~/proj/mrTools')) first; needs no "
                "session: readdicomheader, Use current scan, dicomInfo, importROI, Copy/Paste "
                "sform, the Transforms dialogs' viewSets and mlrExportOFF on data it makes in a "
                "temporary folder"),
    Suite("mrprint", "reference_mrprint.mat", "mrprint_check.m",
          "mrprint_check('{MRPY_TEST_SESSION}')", ("tests/test_mrprint_reference.py",),
          notes="mrLoadRet not running; addpath(genpath('~/proj/mrTools')) first; needs the "
                "Image Processing Toolbox; opens mrLoadRet's window from a temporary folder "
                "(deleted without mrQuit) and mrPrint's figures (closed): nothing is saved "
                "into the session"),
    Suite("editstimfile", "reference_editstimfile.mat", "editstimfile_check.m",
          "editstimfile_check('{MRPY_TEST_ER_SESSION}')", ("tests/test_editstimfile_reference.py",),
          notes="mrLoadRet not running; addpath(genpath('~/proj/mrTools')) and "
                "addpath(genpath('~/proj/mgl')) first; runs mgl's editStimfile on a copy of one "
                "stimfile in a temporary folder (figure and dialog harvested by a timer; Save "
                "answered by a stand-in askuser); section C needs gru/riken's readcar (added from "
                "~/proj/gru when found); puts ~/.mrDefaults.mat back as it was"),
    Suite("mlrvol", "reference_mlrvol.mat", "mlrvol_check.m",
          "mlrvol_check('{MRPY_TEST_SESSION}')", ("tests/test_mlrvol_reference.py",),
          notes="mrLoadRet not running; addpath(genpath('~/proj/mrTools')) first; mlrVol on "
                "volumes it makes and on the session's Averages scan 1 (2.4 GB in memory, as "
                "mlrVol loads it), the Controls through mrParamsDialog's callbacks; displays "
                "closed without closeHandler, ~/.mrDefaults.mat put back: nothing is saved"),
    Suite("projection", "reference_projection.mat", "projection_check.m", "projection_check",
          ("tests/test_projection_reference.py",),
          notes="mrLoadRet not running; addpath(genpath('~/proj/mrTools')) first; needs no "
                "session: concatTSeries with projectOutMeanVector, mrDispOverlay and "
                "projectOutMeanVectorPlot on a session it makes in a temporary folder (stand-in "
                "dialogs; overwritePolicy 'Ask' during the run, ~/.mrDefaults.mat put back)"),
    Suite("flatviewer", "reference_flatviewer.mat", "flatviewer_check.m",
          "flatviewer_check('{MRPY_TEST_SURFRELAX}', '{MRPY_TEST_SESSION}')",
          ("tests/test_flatviewer_reference.py",),
          notes="mrLoadRet not running; addpath(genpath('~/proj/mrTools')) first; part A copies "
                "makeFlatFromRadius into a temporary function file; part B (with the session) runs "
                "mrFlatViewer on a view in memory, part C on a real flat, each driven by a timer "
                "and ended with Cancel (a watchdog cancels a dialog left open): nothing is "
                "written; ~/.mrDefaults.mat put back"),
    Suite("mralign", "reference_mralign.mat", "mralign_check.m",
          "mralign_check('{MRPY_TEST_SURFRELAX}/*_mprage_pp.img', "
          "'{MRPY_TEST_SESSION}/Anatomy/anat01_mr_0050.nii')",
          ("tests/test_align_reference.py",),
          notes="mrLoadRet and mrAlign not running; addpath(genpath('~/proj/mrTools')) first; "
                "part A needs no data; part B (the real pair, read only) opens mrAlignGUI "
                "invisibly and runs computeAlignment coarse and fine (fine NIter 20, the third "
                "argument: 10-20 minutes) and checkAlignment(1), with stand-in dialogs and "
                "recorders (estMotion3, intensityContrastCorrection) on the path; nothing is "
                "saved but the reference; ~/.mrDefaults.mat put back"),
    Suite("mralignvoxels", "reference_mralignvoxels.mat", "mralign_check.m",
          "mralign_check('/tmp/mrpy_align_voxels/destination.nii', "
          "'/tmp/mrpy_align_voxels/source.nii', 200, 'reference_mralignvoxels.mat')",
          ("tests/test_align_voxels_reference.py",),
          first="python tools/mralign_voxels_pair.py /tmp/mrpy_align_voxels in the venv (a new "
                "folder: the synthetic pair, a source of 1.5 x 1.5 x 4.5 mm voxels with a known "
                "alignment)",
          notes="mrLoadRet and mrAlign not running; addpath(genpath('~/proj/mrTools')) first; "
                "mralign_check's parts on that pair -- MATLAB's computeAlignment on source "
                "voxels that are not cubes --, written under the name its fourth argument "
                "gives (the real pair's reference stays); needs no data; a minute"),
    Suite("mralignfile", "reference_mralignfile.mat", "mralignfile_check.m", "mralignfile_check",
          ("tests/test_align_file_reference.py",),
          notes="mrLoadRet and mrAlign not running; addpath(genpath('~/proj/mrTools')) first; "
                "needs no session: mrAlign's callbacks on NIfTI files and a session it makes in a "
                "temporary folder (stand-in dialogs; the mrAlign window reopened for each case); "
                "~/.mrDefaults.mat put back"),
    Suite("mraligndisplay", "reference_mraligndisplay.mat", "mraligndisplay_check.m",
          "mraligndisplay_check", ("tests/test_align_display_reference.py",),
          notes="mrLoadRet and mrAlign not running; addpath(genpath('~/proj/mrTools')) first; "
                "needs no session: refreshAlignDisplay on mrAlign's window, talairach and "
                "setTalXform_Callback driven by a timer (the base .mat they save goes into a "
                "temporary folder), checkAlignmentGUI's figure; ~/.mrDefaults.mat put back"),
    Suite("prffit", "reference_prffit.mat", "prffit_check.m",
          "prffit_check('{MRPY_TEST_PRF_SESSION}')",
          ("tests/test_prf_fit_reference.py",),
          notes="mrLoadRet not running; addpath(genpath('~/proj/mrTools')) first (the script puts "
                "gru/plugins/pRFv2 first on the path itself); pRFFit calls only, read only on the "
                "session (never pRF.m, never saveStimImage); needs the Statistics Toolbox (corr), "
                "the Optimization Toolbox for the lsqnonlin parts (skipped without); ~12-15 min"),
    Suite("prf", "reference_prf.mat", "prf_check.m",
          "prf_check('{MRPY_TEST_PRF_SESSION}')",
          ("tests/test_prf_reference.py",),
          notes="mrLoadRet not running; addpath(genpath('~/proj/mrTools')) and "
                "addpath(genpath('~/proj/mgl')) first; the retinotopy session READ ONLY: part A "
                "redraws the eight Raw runs' stimuli with mgl (opens an mgl window), part C runs "
                "pRF.m on a 6-voxel ROI made in memory with saveAnalysis shadowed by a recorder, "
                "part E a literal transcription of getVoxelRestriction on the session's surface "
                "base (loaded read only) and a flat made from it; the Parallel Computing "
                "Toolbox's Pool.AutoCreate switched off for the run and restored: nothing written "
                "but the reference; ~10 minutes; ~/.mrDefaults.mat put back"),
    Suite("afniprf6", "reference_afniprf6.nii", "afni_prf6_check.sh",
          "sh validation/afni_prf6_check.sh", ("tests/test_prf_elliptical_afni.py",),
          notes="AFNI's get_afni_model_PRF_6 (the elliptical pRF model Conv_PRF_6 v1.2) and, if "
                "AFNI has it, get_afni_model_PRF_6_BAD (the pre-2018 model; without it its two "
                "tests skip) on a stimulus it makes with 3dcalc in a temporary folder; a POSIX "
                "sh script (also from tcsh: sh validation/...) that reads the case table and the "
                "sidecar's writer beside it; needs no data and no MATLAB; should take about a "
                "minute (untimed); writes only the reference and "
                "its sidecar (AFNI's ~/.afni.log switched off)",
          tool="AFNI", sidecar="reference_afniprf6.json"),
    Suite("hrflib", "reference_hrflib.mat", "hrflib_check.m", "hrflib_check",
          ("tests/test_prf_hrflibrary_reference.py",),
          notes="GLMsingle's MATLAB code at ~/proj/GLMsingle (else give its folder: "
                "hrflib_check('<GLMsingle>/matlab')); the script puts its utilities first on the "
                "path and restores the path; needs no session, no mrTools and no toolbox: "
                "GLMsingle's getcanonicalhrflibrary for designed durations and TRs and interp1's "
                "'pchip' on designed vectors; nothing is saved but the reference; seconds"),
    Suite("setstimfile", "reference_setstimfile.mat", "setstimfile_check.m", "setstimfile_check",
          ("tests/test_setstimfile_reference.py",),
          notes="mrLoadRet not running; addpath(genpath('~/proj/mrTools')) first (the script "
                "adds ~/proj/gru/mrTools for setStimfile when it is not on the path); needs no "
                "data: groupInfo, scanInfo and the lab's setStimfile on a session it makes with "
                "mrInit in validation/out/setstimfile/ (also read by the test; scanInfo's rows "
                "in its scaninfo/), setStimfile's input answered by a stand-in input.m written "
                "for each case; besides these only a temporary folder it deletes; "
                "~/.mrDefaults.mat and the path put back; seconds"),
    Suite("loadroitseries", "reference_loadroitseries.mat", "loadroitseries_check.m",
          "loadroitseries_check", ("tests/test_loadroitseries_reference.py",),
          notes="mrLoadRet not running; addpath(genpath('~/proj/mrTools')) first; needs no "
                "data: loadROITSeries (with getROICoordinates and getROICoordinatesMatching) in "
                "87 cases on a session it makes with mrInit in validation/out/loadroitseries/ "
                "(also read by the test), the ROI dialog answered by a stand-in (put back on top "
                "of the path after each case's newView); besides these "
                "only a temporary folder it deletes; verbose and defaultPrecision set for the "
                "run, ~/.mrDefaults.mat and the path put back; seconds"),
    Suite("stimvol", "reference_stimvol.mat", "stimvol_check.m", "stimvol_check",
          ("tests/test_stimvol_reference.py",),
          notes="mrLoadRet not running; addpath(genpath('~/proj/mrTools')) first; needs no "
                "data: getStimvol (with loadScan and viewGet's stimfile) in 52 cases -- "
                "event-time, AFNI and stimvol stimfiles, volTrigRatio, 'Block', durations that "
                "do not pair with the times, a concatenation with a run missing its stimfile or "
                "linked to two or linked itself, averages with several stimfiles or one of their "
                "own, a concatenation of averages -- on a session it makes with mrInit, "
                "concatTSeries and averageTSeries in validation/out/stimvol/ (also read by the "
                "test), mrErrorDlg answered by a stand-in that raises (put back on top of the "
                "path after each case's newView); besides these only a temporary folder it "
                "deletes; verbose and the warning backtrace set for the run, ~/.mrDefaults.mat, "
                "the path and the backtrace put back; seconds"),
    Suite("dispoverlay", "reference_dispoverlay.mat", "dispoverlay_check.m", "dispoverlay_check",
          ("tests/test_dispoverlay_reference.py",),
          notes="mrLoadRet not running; addpath(genpath('~/proj/mrTools')) first; needs no "
                "data and opens no window: mrDispOverlay (with two outputs, saveName or a view "
                "from newView) and getMLRView in 66 cases -- maps for one scan and several, "
                "overlayNames, cmap / colormapType / range / clip as values, cells and strings, "
                "interrogator, analName, params, d (also without maps), saveName (also a name "
                "with a space), a group by name, the view's "
                "current analysis, an analysis passed in -- on a session it makes with mrInit in "
                "validation/out/dispoverlay/ (also read by the test), mrErrorDlg answered by a "
                "stand-in that raises (put back on top of the path in every case); besides these "
                "only a temporary folder it deletes; verbose, defaultPrecision and "
                "overwritePolicy ('Overwrite') set for the run, overlayRangeBehaviour recorded, "
                "~/.mrDefaults.mat and the path put back; seconds"),
)}

#: where the files are, and which suites are active: tests point these elsewhere (``suites``
#: None = :data:`SUITES`, ``manifest`` None = reference_manifest.json in ``validation_dir``)
CONFIG = {"validation_dir": os.path.join(REPO_DIR, "validation"), "manifest": None,
          "suites": None}


def active_suites() -> dict:
    return CONFIG["suites"] if CONFIG["suites"] is not None else SUITES


def validation_dir() -> str:
    return CONFIG["validation_dir"]


def manifest_path() -> str:
    return CONFIG["manifest"] or os.path.join(validation_dir(), "reference_manifest.json")


def _suite(name) -> Suite:
    try:
        return active_suites()[name]
    except KeyError:
        raise KeyError(f"no MATLAB reference suite {name!r} in tests/_reference.py SUITES "
                       f"(known: {', '.join(active_suites())})") from None


def _shown(path) -> str:
    """A path as the messages show it: relative to the repository when inside it."""
    path = os.path.abspath(path)
    try:
        rel = os.path.relpath(path, REPO_DIR)
    except ValueError:                      # (another drive)
        return path
    return path if rel.startswith("..") else rel


# ==============================================================================================
# the data sets in the commands and the manifest's arguments (module docstring, "The data sets")
# ==============================================================================================
#: the data sets: tests/_example_data.py NAMES (the same tuple -- tests/test_reference_status.py
#: checks it --, here too because _example_data imports pytest, and tools/reference_manifest.py
#: may run in a Python without it)
DATA_NAMES = ("MRPY_TEST_SESSION", "MRPY_TEST_ER_SESSION", "MRPY_TEST_PRF_SESSION",
              "MRPY_TEST_SURFRELAX", "MRPY_TEST_FREESURFER")

#: a data set's placeholder in a suite's text, '{MRPY_TEST_SESSION}', and the path inside its
#: folder that may follow it ('/Anatomy/anat01_mr_0050.nii'; a pattern: '/*_mprage_pp.img')
_PLACEHOLDER = re.compile(r"\{(MRPY_TEST_[A-Z_]+)\}((?:/[^\s'\",;()]*)?)")

#: an argument as the manifest records it: '$MRPY_TEST_SESSION', '$MRPY_TEST_SURFRELAX/*_x.img'
_RECORDED = re.compile(r"^\$(MRPY_TEST_[A-Z_]+)((?:/.*)?)$")


def _data_module():
    """tests/_example_data.py -- or None in a Python without pytest, which it imports."""
    try:
        import _example_data
    except ImportError:
        return None
    return _example_data


def data_path(name):
    """The folder configured for the data set ``name`` on this computer, or None:
    tests/_example_data.py data_path (its environment variable, which tests/conftest.py and
    tools/reference_manifest.py set from tests/local_data_paths.json); without pytest the
    environment variable alone."""
    m = _data_module()
    if m is not None:
        return m.data_path(name)
    p = os.environ.get(name)
    p = os.path.expanduser(p) if p else None
    return p if p and os.path.isdir(p) else None


def load_local_paths() -> dict:
    """tests/local_data_paths.json into the environment, as tests/conftest.py does when pytest
    starts (tests/_example_data.py load_local_paths) -- for tools/reference_manifest.py. Nothing
    without pytest."""
    m = _data_module()
    return m.load_local_paths() if m is not None else {}


def _configured() -> list:
    """``[(name, folder)]`` of the data sets configured on this computer."""
    out = []
    for name in DATA_NAMES:
        folder = data_path(name)
        if folder is not None:
            out.append((name, folder))
    return out


def _home_short(path) -> str:
    """``path`` with this user's home folder written '~' (as the commands are typed)."""
    home = os.path.expanduser("~").rstrip(os.sep)
    if home and home != "~" and (path == home or path.startswith(home + os.sep)):
        return "~" + path[len(home):]
    return path


def _in_folder(name, rel=""):
    """The data set ``name``'s folder on this computer, followed by ``rel`` ('' or '/a/b'; a
    pattern there is the one file it matches, if exactly one does), '~' for the home folder --
    or None when the data set is not configured here."""
    folder = data_path(name) if name in DATA_NAMES else None
    if folder is None:
        return None
    inside = rel.strip("/")
    path = os.path.join(folder, inside) if inside else folder
    if any(c in inside for c in "*?["):
        hits = sorted(glob.glob(os.path.join(glob.escape(folder), inside)))
        if len(hits) == 1:
            path = hits[0]
    return _home_short(path)


def fill(text) -> str:
    """A suite's text with its data-set placeholders replaced by this computer's folders:
    '{MRPY_TEST_SESSION}' -> '~/path/to/the/example/session', '{MRPY_TEST_SURFRELAX}/*_x.img' ->
    the one file in that folder; a data set that is not configured -> '<MRPY_TEST_SESSION>'."""
    def one(m):
        path = _in_folder(m.group(1), m.group(2))
        return path if path is not None else f"<{m.group(1)}>{m.group(2)}"
    return _PLACEHOLDER.sub(one, str(text))


def _below(path, folder):
    """The names of the parts of ``path`` below ``folder`` ([] for the folder itself), comparing
    the paths as they are written, then their real paths (a folder reached through a link) --
    None when ``path`` is not inside ``folder``."""
    for p, f in ((os.path.normpath(path), os.path.normpath(folder)),
                 (os.path.realpath(path), os.path.realpath(folder))):
        if p == f:
            return []
        base = f.rstrip(os.sep)
        if p.startswith(base + os.sep):
            return p[len(base) + 1:].split(os.sep)
    return None


def _id_prefixes(folders) -> list:
    """The subject IDs and session names the configured folders carry: each folder's name (for
    a surfRelax folder its subject's) and that name's part before its first '_', where these
    hold a digit; longest first."""
    out = set()
    for folder in folders:
        for f in {os.path.normpath(folder), os.path.realpath(folder)}:
            names = [os.path.basename(f)]
            if names[0] == "surfRelax":
                names.append(os.path.basename(os.path.dirname(f)))
            for n in names:
                for x in (n, n.split("_")[0]):
                    if any(c.isdigit() for c in x):
                        out.add(x)
    return sorted(out, key=lambda x: (-len(x), x))


def _neutral_name(name, prefixes) -> str:
    """A file or folder name inside a data set, without the subject's ID or the scan's date: a
    leading ID -- one of ``prefixes`` (:func:`_id_prefixes`), or a first '_'-separated part with
    four digits or more ('0123x_mprage_pp.img', a date '261204_stim01.mat') -- as '*', and every
    run of six digits or more (a date or a time: 'tseries-<date>-<time>') as '*'."""
    for p in prefixes:
        if name == p:
            return "*"
        if name.startswith(p + "_"):
            return "*_" + re.sub(r"\d{6,}", "*", name[len(p) + 1:])
    head, sep, rest = name.partition("_")
    if sep and sum(c.isdigit() for c in head) >= 4:
        return "*_" + re.sub(r"\d{6,}", "*", rest)
    return re.sub(r"\d{6,}", "*", name)


def portable_argument(arg) -> str:
    """A check script's argument as the manifest records it (module docstring, "The data sets"):
    a path that is a configured data set's folder or lies inside one as '$MRPY_TEST_<NAME>'
    followed by the part below the folder (:func:`_neutral_name`:
    '$MRPY_TEST_SURFRELAX/*_mprage_pp.img'; the deepest folder when two hold it); another path
    with /Users/<name> or /home/<name> as '~/...'; anything else (a number) as text."""
    s = str(arg)
    t = _tilde(s)
    if _RECORDED.match(s) or not t.startswith(("~", "/")):
        return t
    path = os.path.abspath(os.path.expanduser(t))
    configured = _configured()
    found = []
    for name, folder in configured:
        rel = _below(path, folder)
        if rel is not None:
            found.append((len(rel), DATA_NAMES.index(name), name, rel))
    if not found:
        return t
    _, _, name, rel = min(found)
    prefixes = _id_prefixes([folder for _, folder in configured])
    return "$" + name + "".join("/" + _neutral_name(part, prefixes) for part in rel)


def shown_argument(arg) -> str:
    """A recorded argument as the status shows it: '$MRPY_TEST_<NAME>...' with this computer's
    folder put back (:func:`_in_folder`) where the data set is configured; anything else as it
    is."""
    m = _RECORDED.match(str(arg))
    if m is None:
        return str(arg)
    path = _in_folder(m.group(1), m.group(2))
    return path if path is not None else str(arg)


def _outside_data(args) -> list:
    """The recorded arguments that are paths in no configured data set (not '$MRPY_TEST_...')
    and outside the folder that holds this repository (where the code is: ~/proj/...) and the
    temporary folders: a folder of the user's data the manifest -- which is public -- would
    name."""
    allowed = [os.path.dirname(REPO_DIR), tempfile.gettempdir(), "/tmp", "/private/tmp"]
    out = []
    for a in args or []:
        s = str(a)
        if _RECORDED.match(s) or not s.startswith(("~", "/")):
            continue
        path = os.path.abspath(os.path.expanduser(s))
        if not any(_below(path, f) is not None for f in allowed):
            out.append(s)
    return out


def env_requires() -> bool:
    """MRPY_REQUIRE_REFERENCE set to 1/true/yes/on."""
    return os.environ.get(REQUIRE_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def _tools(suites=None) -> list:
    """The tools that make the active suites' files, MATLAB first: ['MATLAB'] or ['MATLAB',
    'AFNI']."""
    out = []
    for s in (suites if suites is not None else active_suites()).values():
        if s.tool not in out:
            out.append(s.tool)
    return sorted(out, key=lambda t: (t != "MATLAB", t)) or ["MATLAB"]


def _tools_label(joiner="and", suites=None) -> str:
    """'MATLAB' (MATLAB suites only: every text as it always was), 'MATLAB and AFNI', ..."""
    t = _tools(suites)
    return t[0] if len(t) == 1 else ", ".join(t[:-1]) + f" {joiner} " + t[-1]


def _missing_file(suite):
    """The path of the first file of ``suite`` (:meth:`Suite.files`) that is not on this
    machine, or None."""
    for name in suite.files():
        path = os.path.join(validation_dir(), name)
        if not os.path.isfile(path):
            return path
    return None


# ==============================================================================================
# what the tests call
# ==============================================================================================
def missing_reason(name_or_suite) -> str:
    """The one reason every test of a suite gives when its file is missing (a suite with a
    sidecar names the sidecar when only that one is missing)."""
    s = name_or_suite if isinstance(name_or_suite, Suite) else _suite(name_or_suite)
    path = _missing_file(s) or os.path.join(validation_dir(), s.file)
    return f"{s.tool} reference '{s.name}' missing: {_shown(path)} -- {s.how_to_make()}"


_MISSING = re.compile(r"\b[A-Za-z][\w-]* reference '([^']+)' missing:")


def reference_path(name) -> str:
    """The path of suite ``name``'s reference file. If it (or its sidecar) is missing, the
    calling test is skipped with :func:`missing_reason` -- failed instead with
    --require-reference."""
    s = _suite(name)
    path = os.path.join(validation_dir(), s.file)
    if _missing_file(s) is not None:
        import pytest
        if TRACKER.required or env_requires():
            pytest.fail(f"{missing_reason(s)} [{REQUIRE_OPTION}]", pytrace=False)
        pytest.skip(missing_reason(s))
    return path


def reference(name):
    """Suite ``name``'s reference: the ``ref`` struct its MATLAB check script saved -- or, for a
    suite made with another program, a :class:`SidecarReference` (skip/fail as
    :func:`reference_path` when a file is missing). The SHA-256 of the bytes loaded and the
    provenance the file (or its sidecar) holds are kept for the end-of-run summary."""
    path = reference_path(name)
    s = _suite(name)
    with open(path, "rb") as f:
        data = f.read()
    if not s.matlab:
        ref = read_sidecar_reference(s, path, data)
        TRACKER.loaded[name] = file_record(path, data, ref.meta, suite=s)
        return ref
    from mrpytools.io import matfile
    ref = matfile.loadmat(data)["ref"]
    TRACKER.loaded[name] = file_record(path, data, ref)
    return ref


@dataclass
class SidecarReference:
    """A reference made with a program other than MATLAB: its data file (a NIfTI -- ``data``
    and ``hdr`` as mrpytools.io.nifti.read_nifti returns them, ``sha256`` of its bytes) and the
    JSON sidecar written with it (``meta``, a dict)."""
    path: str
    sidecar_path: str
    data: object
    hdr: object
    meta: dict
    sha256: str


def _sidecar_path(suite, path) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(path)), suite.sidecar)


def read_sidecar_reference(suite, path, data=None) -> SidecarReference:
    """Read a sidecar suite's NIfTI ``path`` and its sidecar (beside it), without recording
    anything (:func:`reference` records). A sidecar that is not valid JSON raises."""
    if data is None:
        with open(path, "rb") as f:
            data = f.read()
    spath = _sidecar_path(suite, path)
    with open(spath, encoding="utf-8") as f:
        meta = json.load(f)
    if not isinstance(meta, dict):
        raise ValueError(f"{_shown(spath)}: not a JSON object")
    from mrpytools.io import nifti
    arr, hdr = nifti.read_nifti(path)
    return SidecarReference(path, spath, arr, hdr, meta, hashlib.sha256(data).hexdigest())


# ==============================================================================================
# what a file holds
# ==============================================================================================
_HEADER = re.compile(r"Platform:\s*(?P<platform>[^,]+),\s*Created on:\s*(?P<created>.+)$")


def mat_header_info(data) -> dict:
    """``created`` (ISO, local time of the machine that wrote it) and ``platform`` from a MAT
    file's 116-byte header text ('MATLAB 5.0 MAT-file, Platform: MACA64, Created on: Sun Nov 22
    17:18:29 2026'); None when the header does not say."""
    text = bytes(data[:116]).decode("latin-1", "replace").rstrip(" \x00")
    m = _HEADER.search(text)
    if m is None:
        return {"created": None, "platform": None}
    created = m.group("created").strip()
    try:
        created = datetime.datetime.strptime(created, "%a %b %d %H:%M:%S %Y").isoformat(sep=" ")
    except ValueError:
        pass
    return {"created": created, "platform": m.group("platform").strip()}


def _tilde(path: str) -> str:
    """/Users/<name>/... and /home/<name>/... as ~/... (machine-independent in the manifest)."""
    return re.sub(r"^/(?:Users|home)/[^/]+(?=/|$)", "~", str(path))


def _text_or_none(x):
    if x is None:
        return None
    s = str(x).strip()
    return s or None


def _flag_or_none(x):
    import numpy as np
    if x is None or (isinstance(x, np.ndarray) and x.size == 0):
        return None
    return bool(np.ravel(np.asarray(x))[0])


def ref_provenance(ref) -> dict:
    """The provenance a reference holds: ``ref.meta`` (validation/referenceMeta.m: matlabVersion,
    mrToolsCommit, mrToolsModified, mrPyToolsCommit, script, arguments) or, in a file made
    before ref.meta existed, ``ref.matlabVersion`` and the session the script was given, which
    it kept as ``ref.sessionPath`` / ``ref.homeDir``. Fields not known are None; the arguments
    as the manifest records them (:func:`portable_argument`)."""
    from mrpytools.io.matfile import MatStruct, as_list
    out = {"matlab_version": None, "mrtools_commit": None, "mrtools_modified": None,
           "mrpytools_commit": None, "script": None, "arguments": None}
    if not isinstance(ref, MatStruct):
        return out
    meta = ref.get("meta")
    if isinstance(meta, MatStruct):
        out["matlab_version"] = _text_or_none(meta.get("matlabVersion"))
        out["mrtools_commit"] = _text_or_none(meta.get("mrToolsCommit"))
        out["mrtools_modified"] = _flag_or_none(meta.get("mrToolsModified"))
        out["mrpytools_commit"] = _text_or_none(meta.get("mrPyToolsCommit"))
        script = _text_or_none(meta.get("script"))
        out["script"] = script if script is None or script.endswith(".m") else script + ".m"
        if "arguments" in meta:
            out["arguments"] = [portable_argument(a) for a in as_list(meta.get("arguments"))]
    else:
        out["matlab_version"] = _text_or_none(ref.get("matlabVersion"))
        where = _text_or_none(ref.get("sessionPath")) or _text_or_none(ref.get("homeDir"))
        if where:
            out["arguments"] = [portable_argument(where)]
    return out


def file_record(path, data=None, ref=None, suite=None) -> dict:
    """What is known about a reference file: ``file``, ``sha256``, ``size``, ``created`` and
    ``platform`` (MAT header) and, given the loaded ``ref``, its provenance
    (:func:`ref_provenance`). For a ``suite`` made with another program, the provenance comes
    from its sidecar instead (:func:`sidecar_provenance`; ``ref`` may be the sidecar's dict)."""
    if data is None:
        with open(path, "rb") as f:
            data = f.read()
    rec = {"file": os.path.basename(path), "sha256": hashlib.sha256(data).hexdigest(),
           "size": len(data)}
    if suite is not None and not suite.matlab:
        rec.update(sidecar_provenance(suite, path, ref if isinstance(ref, dict) else None))
        return rec
    rec.update(mat_header_info(data))
    if ref is not None:
        rec.update(ref_provenance(ref))
    return rec


def _version_key(suite) -> str:
    """The manifest field of the version of the program that made the file: 'matlab_version',
    'afni_version', ..."""
    return f"{suite.tool.lower()}_version"


def _sidecar_fields(suite) -> tuple:
    """The fields a sidecar suite's manifest entry has beyond :data:`ENTRY_FIELDS`."""
    return (_version_key(suite), "mrpytools_modified", "sidecar", "sidecar_sha256", "failed")


def _first_line(x):
    if x is None:
        return None
    for line in str(x).splitlines():
        if line.strip():
            return line.strip()
    return None


def sidecar_provenance(suite, path, meta=None) -> dict:
    """What the sidecar of a suite made with another program says about its data file
    ``path``: ``created`` (the date it records, local time of the machine that wrote it),
    ``platform``, the program's version (``<tool>_version``, its first line), the mrPyTools
    commit (and whether that checkout had local changes), ``script``, ``arguments``, the runs
    that ``failed`` -- and the sidecar's own name and SHA-256. ``meta``: the sidecar already
    parsed (it is read for the hash anyway). One that cannot be read or parsed: the fields None
    and ``unreadable`` set."""
    spath = _sidecar_path(suite, path)
    out = {"created": None, "platform": None, _version_key(suite): None,
           "mrpytools_commit": None, "mrpytools_modified": None, "script": None,
           "arguments": None, "sidecar": suite.sidecar, "sidecar_sha256": None, "failed": None}
    try:
        with open(spath, "rb") as f:
            raw = f.read()
    except OSError as e:
        out["unreadable"] = f"{suite.sidecar}: {e}"
        return out
    out["sidecar_sha256"] = hashlib.sha256(raw).hexdigest()
    if meta is None:
        try:
            meta = json.loads(raw.decode("utf-8"))
            if not isinstance(meta, dict):
                raise ValueError("not a JSON object")
        except (ValueError, UnicodeDecodeError) as e:
            out["unreadable"] = f"{suite.sidecar}: {type(e).__name__}: {e}"
            return out
    out["created"] = _text_or_none(meta.get("date"))
    out["platform"] = _text_or_none(meta.get("platform"))
    out[_version_key(suite)] = _first_line(meta.get(_version_key(suite)))
    out["mrpytools_commit"] = _text_or_none(meta.get("mrpytools_commit"))
    modified = meta.get("mrpytools_modified")
    out["mrpytools_modified"] = modified if isinstance(modified, bool) else None
    out["script"] = _text_or_none(meta.get("script"))
    args = meta.get("arguments")
    if isinstance(args, list):
        out["arguments"] = [portable_argument(a) for a in args]
    failed = meta.get("failed")
    if isinstance(failed, list):
        out["failed"] = [str(x) for x in failed]
    return out


# ==============================================================================================
# the manifest
# ==============================================================================================
def read_manifest(path=None):
    """``(entries, problem)``: the manifest's ``{suite name: entry}`` and None -- or ``{}`` and
    a message when the file is missing or unreadable."""
    path = path or manifest_path()
    if not os.path.isfile(path):
        return {}, f"{_shown(path)} does not exist"
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        entries = doc["references"]
        if not isinstance(entries, dict) or not all(isinstance(e, dict) for e in entries.values()):
            raise ValueError("'references' must map suite names to objects")
    except (OSError, ValueError, KeyError, TypeError) as e:
        return {}, f"{_shown(path)} is unreadable ({type(e).__name__}: {e})"
    return entries, None


_ABOUT = ("The reference files the comparison tests were last proven against -- "
          "validation/reference_<name>.mat (git-ignored, made by the check scripts in MATLAB) "
          "and, for a suite made with another program, validation/reference_<name>.nii with "
          "its JSON sidecar (made by a shell script, e.g. with AFNI): per file its SHA-256, "
          "size, when and where it was written, the MATLAB version (afni_version for an AFNI "
          "suite), the mrTools commit (mrtools_modified: local changes), the mrPyTools commit "
          "of the check script, the script and its arguments (a data set's folder as "
          "$MRPY_TEST_<NAME>, tests/_example_data.py; null: not known); for a sidecar "
          "suite also the sidecar's SHA-256 and the runs that failed. Made with " + TOOL +
          " --update [NAME ...]; the suites are in tests/_reference.py, the procedures in "
          "README.md.")


def write_manifest(entries, path=None) -> str:
    """Write the manifest: the registered suites' entries in :data:`SUITES` order, then any
    others; each entry's fields in :data:`ENTRY_FIELDS` order. Atomic (temp file + rename)."""
    path = path or manifest_path()
    order = [n for n in active_suites() if n in entries] + sorted(n for n in entries
                                                                  if n not in active_suites())
    refs = {}
    for n in order:
        e = entries[n]
        refs[n] = {k: e.get(k) for k in ENTRY_FIELDS}
        refs[n].update({k: v for k, v in e.items() if k not in ENTRY_FIELDS})
    doc = {"about": _ABOUT, "format": MANIFEST_FORMAT, "references": refs}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)
    return path


def _now() -> str:
    """Now, with the UTC offset (the manifest may be updated on machines in other zones)."""
    return datetime.datetime.now().astimezone().isoformat(sep=" ", timespec="seconds")


def manifest_entry(suite, path=None) -> dict:
    """The manifest entry for ``suite``'s file on disk. The file is loaded for the provenance it
    holds; one mrpytools cannot read (a -v7.3 file) is recorded with what its header says, and
    ``unreadable`` set. A suite made with another program takes its provenance from its sidecar
    (and records the sidecar's SHA-256: :func:`_sidecar_fields`)."""
    path = path or os.path.join(validation_dir(), suite.file)
    with open(path, "rb") as f:
        data = f.read()
    if not suite.matlab:
        rec = file_record(path, data, None, suite=suite)
        if rec.get("script") is None:
            rec["script"] = suite.script
        rec["recorded"] = _now()
        entry = {k: rec.get(k) for k in ENTRY_FIELDS}
        entry.update({k: rec.get(k) for k in _sidecar_fields(suite)})
        if "unreadable" in rec:
            entry["unreadable"] = rec["unreadable"]
        return entry
    ref, problem = None, None
    try:
        from mrpytools.io import matfile
        ref = matfile.loadmat(data).get("ref")
    except Exception as e:  # noqa: BLE001  (record the file anyway; the tests will fail on it)
        problem = f"{type(e).__name__}: {e}"
    rec = file_record(path, data, ref if ref is not None else None)
    if rec.get("script") is None:
        rec["script"] = suite.script
    rec["recorded"] = _now()
    entry = {k: rec.get(k) for k in ENTRY_FIELDS}
    if problem is not None:
        entry["unreadable"] = problem
    return entry


@dataclass
class Status:
    """A suite's file and what the manifest says about it: ``state`` is 'missing', 'recorded'
    (the manifest's file), 'differs' (another file) or 'unrecorded' (no entry). ``record``: the
    file's :func:`file_record` (None if missing); ``entry``: the manifest's (or None)."""
    suite: Suite
    path: str
    state: str
    record: dict | None = None
    entry: dict | None = None

    @property
    def present(self) -> bool:
        return self.state != "missing"

    def known(self, key):
        """A provenance field: from the file if it was loaded, else from the manifest when the
        manifest's entry is for this very file."""
        if self.record is not None and self.record.get(key) is not None:
            return self.record[key]
        if self.entry is not None and self.state in ("recorded", "missing"):
            return self.entry.get(key)
        return None


def suite_status(suite, entries, record=None) -> Status:
    """``suite``'s :class:`Status` against the manifest ``entries``; ``record`` is the
    :func:`file_record` of the bytes its tests loaded, if they did (else the file is hashed). A
    suite with a sidecar is missing when either file is, and recorded only when both are the
    manifest's."""
    path = os.path.join(validation_dir(), suite.file)
    entry = entries.get(suite.name)
    if _missing_file(suite) is not None:
        return Status(suite, path, "missing", None, entry)
    record = record if record is not None else file_record(path, suite=suite)
    if entry is None:
        state = "unrecorded"
    else:
        same = entry.get("sha256") == record["sha256"]
        if suite.sidecar:
            same = same and entry.get("sidecar_sha256") == record.get("sidecar_sha256")
        state = "recorded" if same else "differs"
    return Status(suite, path, state, record, entry)


# ==============================================================================================
# describing it
# ==============================================================================================
def _size(n) -> str:
    if n is None:
        return "?"
    for unit, scale in (("MB", 1e6), ("kB", 1e3)):
        if n >= scale:
            return f"{n / scale:.{1 if n < 10 * scale else 0}f} {unit}"
    return f"{n} bytes"


def _matlab(version):
    """'25.2.0.3360999 (R2025b) Update 7' -> 'MATLAB R2025b Update 7'."""
    if not version:
        return "MATLAB version not recorded"
    m = re.search(r"\((R\d{4}[ab])\)\s*(.*)$", str(version))
    return "MATLAB " + (f"{m.group(1)} {m.group(2)}".strip() if m else str(version))


def _commit(commit, modified, what="mrTools"):
    if not commit:
        return f"{what} commit not recorded"
    return f"{what} {str(commit)[:10]}" + (" + local changes" if modified else "")


def _made(created) -> str:
    return f"made {str(created)[:16]}" if created else "date unknown"


def _tool_version(suite, version) -> str:
    """'MATLAB R2025b Update 7' (:func:`_matlab`), or for another program its release, e.g.
    'AFNI_26.0.10' out of afni -ver's line."""
    if suite.matlab:
        return _matlab(version)
    if not version:
        return f"{suite.tool} version not recorded"
    m = re.search(re.escape(suite.tool) + r"_\d+(?:\.\d+)+", str(version))
    return m.group(0) if m else str(version)[:60]


def describe_file(st: Status) -> str:
    """'sha256 d5b077c6e9b9, 77 kB, made 2026-11-20 14:51, MATLAB R2025b Update 7, mrTools commit
    not recorded' -- for a suite made with another program 'sha256 ..., AFNI_26.0.10, mrPyTools
    0123456789', and the runs that failed there."""
    rec = st.record or {}
    s = st.suite
    parts = [f"sha256 {str(rec.get('sha256'))[:12]}", _size(rec.get("size")),
             _made(st.known("created"))]
    if s.matlab:
        parts += [_matlab(st.known("matlab_version")),
                  _commit(st.known("mrtools_commit"), st.known("mrtools_modified"))]
        return ", ".join(parts)
    parts += [_tool_version(s, st.known(_version_key(s))),
              _commit(st.known("mrpytools_commit"), st.known("mrpytools_modified"), "mrPyTools")]
    failed = st.known("failed")
    if failed:
        shown = ", ".join(failed[:4]) + (", ..." if len(failed) > 4 else "")
        parts.append(f"{len(failed)} run{'s' if len(failed) != 1 else ''} FAILED in {s.tool} "
                     f"({shown})")
    if rec.get("unreadable"):
        parts.append(f"sidecar unreadable ({rec['unreadable']})")
    return ", ".join(parts)


def describe_manifest(st: Status) -> str:
    """What the manifest says about the file: '= manifest', 'not in the manifest', 'DIFFERS from
    the manifest (it records sha256 ..., made ...)'."""
    if st.state == "recorded":
        return "= manifest"
    if st.state == "unrecorded":
        return "not in the manifest"
    s = st.suite
    if st.state == "differs":
        e = st.entry or {}
        return (f"DIFFERS from the manifest (it records sha256 {str(e.get('sha256'))[:12]}, "
                f"{_made(e.get('created'))}, {_tool_version(s, e.get(_version_key(s)))})")
    e = st.entry
    if e is None:
        return "no manifest entry"
    return (f"the manifest records sha256 {str(e.get('sha256'))[:12]}, {_made(e.get('created'))},"
            f" {_tool_version(s, e.get(_version_key(s)))}")


def _fix_hint(name) -> str:
    return (f"if this file is the reference you mean: {TOOL} --update {name}, then commit "
            f"validation/reference_manifest.json")


# ==============================================================================================
# the pytest side (tests/conftest.py)
# ==============================================================================================
def _longrepr_text(longrepr) -> str:
    if longrepr is None:
        return ""
    if isinstance(longrepr, tuple) and len(longrepr) == 3:
        return str(longrepr[2])
    return str(longrepr)


def _skip_reason(text) -> str:
    """'Skipped: example session not available' -> 'example session not available'."""
    text = str(text).strip()
    return text[len("Skipped: "):] if text.startswith("Skipped: ") else (text or "no reason given")


class Tracker:
    """What tests/conftest.py's hooks feed: the suite of each selected test (its
    ``matlab_reference`` marker), their outcomes and the reasons tests were skipped, the files
    they loaded (:func:`reference`). :meth:`finish` checks --require-reference after the tests;
    :meth:`summary` prints the section."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.required = False
        self.suite_of: dict = {}                     # nodeid -> suite name
        self.counts = collections.defaultdict(collections.Counter)
        self.skips = collections.defaultdict(list)   # suite name -> [(nodeid, reason)]
        self.loaded: dict = {}                       # suite name -> file_record of what was loaded
        self.statuses: list | None = None
        self.manifest_problem = None
        self.problems: list = []                     # statuses that fail a required run
        self.uncompared: list = []                   # present, selected, nothing compared

    def configure(self, required=False):
        """--require-reference (or MRPY_REQUIRE_REFERENCE=1)."""
        self.required = bool(required) or env_requires()

    def collected(self, items):
        """The tests this run selected (pytest_collection_finish: after -k/-m/--deselect)."""
        for item in items:
            mark = item.get_closest_marker(MARKER)
            if mark is not None and mark.args:
                self.suite_of[item.nodeid] = str(mark.args[0])

    def report(self, rep):
        """One test report (setup, call or teardown) of a marked test."""
        name = self.suite_of.get(rep.nodeid)
        if name is None:
            return
        c = self.counts[name]
        if getattr(rep, "wasxfail", None) is not None:
            if rep.when == "call" or rep.outcome == "skipped":
                c["xfail"] += 1
            return
        text = _longrepr_text(rep.longrepr)
        m = _MISSING.search(text)
        missing = m is not None and m.group(1) == name
        if rep.when in ("setup", "call") and missing:
            # the reference was missing: skipped, or failed with --require-reference (in the
            # fixture that loads it, or in the test itself)
            c["missing" if rep.outcome == "skipped" else "missing, failed"] += 1
        elif rep.when == "call":
            if rep.outcome in ("passed", "failed"):
                c[rep.outcome] += 1
            elif rep.outcome == "skipped":
                c["skipped"] += 1
                self.skips[name].append((rep.nodeid, _skip_reason(text)))
        elif rep.when == "setup":
            if rep.outcome == "skipped":
                c["skipped"] += 1
                self.skips[name].append((rep.nodeid, _skip_reason(text)))
            elif rep.outcome == "failed":
                c["error"] += 1
        elif rep.outcome == "failed":
            c["error"] += 1

    def compared(self, name) -> bool:
        """True if at least one test of the suite ran its comparison (passed or failed)."""
        c = self.counts.get(name, {})
        return c.get("passed", 0) + c.get("failed", 0) > 0

    def _statuses(self):
        entries, self.manifest_problem = read_manifest()
        self.statuses = [suite_status(s, entries, self.loaded.get(n))
                         for n, s in active_suites().items()]
        return self.statuses

    def finish(self, session=None):
        """After the tests. With --require-reference the run fails (``session.testsfailed``:
        exit status 1) if a suite's tests ran against a file that is not the manifest's, or if a
        selected suite's file is present but none of its tests compared anything (all skipped
        for another reason, e.g. a data folder missing)."""
        self.problems, self.uncompared = [], []
        run = set(self.suite_of.values())
        for st in self._statuses():
            if not self.required:
                continue
            if self.compared(st.suite.name) and st.state in ("differs", "unrecorded"):
                self.problems.append(st)
            elif st.suite.name in run and st.present and not self.compared(st.suite.name):
                self.uncompared.append(st)
        if (self.problems or self.uncompared) and session is not None:
            session.testsfailed += 1
        return self.problems + self.uncompared

    # ------------------------------------------------------------------------------ summary
    def summary_lines(self) -> list:
        """The section's lines: ``(text, markup)`` with markup a dict for TerminalReporter
        (red/yellow/green/bold)."""
        statuses = self.statuses if self.statuses is not None else self._statuses()
        run = set(self.suite_of.values())
        lines = []
        if not run:
            present = [st.suite.name for st in statuses if st.present]
            absent = [st.suite.name for st in statuses if not st.present]
            lines.append((f"no comparison with {_tools_label('or')} in this run (files present: "
                          f"{', '.join(present) or 'none'}; missing: {', '.join(absent) or 'none'})"
                          f" -- {TOOL} shows their status", {}))
            return lines
        width = max(len(n) for n in active_suites())
        n_compared = n_missing = n_skipped = n_failed = 0
        for st in statuses:
            name = st.suite.name
            c = self.counts.get(name, collections.Counter())
            head = f"{name:<{width}}  "
            if name not in run:
                state = "file missing" if not st.present else f"file present, {describe_manifest(st)}"
                lines.append((f"{head}not run     ({state})", {}))
                continue
            if not st.present:
                n_missing += 1
                n = c["missing"] + c["missing, failed"]
                n_skipped += c["missing"]
                n_failed += c["missing, failed"]
                verb = "failed" if c["missing, failed"] else "skipped"
                text = (f"{head}MISSING     {n} test{'s' if n != 1 else ''} {verb}: "
                        f"{missing_reason(st.suite).split(' -- ', 1)[1]}"
                        + (f" ({fill(st.suite.notes)})" if st.suite.notes else ""))
                if st.entry is not None:
                    text += f"; {describe_manifest(st)}"
                lines.append((text, {"red": True} if self.required else {"yellow": True}))
                continue
            counts = ", ".join(f"{c[k]} {k}" for k in ("passed", "failed", "error", "skipped",
                                                        "xfail") if c[k])
            details = f"{describe_file(st)}; {describe_manifest(st)}"
            if self.compared(name):
                n_compared += 1
                bad = c["failed"] or c["error"] or st in self.problems
                markup = {"red": True} if bad else ({"green": True} if st.state == "recorded"
                                                    else {"yellow": True})
                lines.append((f"{head}compared    {counts}: {details}", markup))
            else:
                lines.append((f"{head}not compared  {counts or 'no test ran'}: {details}",
                              {"red": True} if st in self.uncompared else {"yellow": True}))
            if self.required:
                lines.extend(self._skip_lines(name, len(head)))
        total = len(statuses)
        affected = ", ".join(f"{n} test{'s' if n != 1 else ''} {verb}"
                             for n, verb in ((n_skipped, "skipped"), (n_failed, "failed")) if n)
        lines.append((f"{n_compared} of {total} {_tools_label()} reference suites compared"
                      + (f", {n_missing} missing ({affected or 'no test'})" if n_missing else "")
                      + f". Status and manifest: {TOOL}; README.md, 'Validation status'."
                      + ("" if self.required else
                         f" {REQUIRE_OPTION} makes a missing, unrecorded or uncompared "
                         "reference fail."),
                      {"bold": True}))
        if self.manifest_problem:
            lines.append((f"manifest: {self.manifest_problem}",
                          {"red": True} if self.required else {"yellow": True}))
        for st in self.problems:
            what = "differs from" if st.state == "differs" else "is not in"
            lines.append((f"FAILED ({REQUIRE_OPTION}): reference '{st.suite.name}' {what} "
                          f"validation/reference_manifest.json -- {_fix_hint(st.suite.name)}",
                          {"red": True, "bold": True}))
        for st in self.uncompared:
            n = sum(self.counts.get(st.suite.name, {}).values())
            lines.append((f"FAILED ({REQUIRE_OPTION}): reference '{st.suite.name}' is present, but "
                          f"none of its {n} test{'s' if n != 1 else ''} compared anything "
                          "(skipped or errors: reasons above)", {"red": True, "bold": True}))
        if self.required and n_missing:
            lines.append((f"FAILED ({REQUIRE_OPTION}): {n_missing} reference file"
                          f"{'s' if n_missing != 1 else ''} missing (their tests failed above)",
                          {"red": True, "bold": True}))
        return lines

    def _skip_lines(self, name, indent, limit=8) -> list:
        """With --require-reference: the suite's skipped tests and why (a skip that is not a
        missing reference file), at most ``limit`` lines."""
        skips = self.skips.get(name, [])
        out = [(" " * indent + f"skipped: {nodeid.rsplit('::', 1)[-1]} -- {reason}",
                {"yellow": True}) for nodeid, reason in skips[:limit]]
        if len(skips) > limit:
            out.append((" " * indent + f"... and {len(skips) - limit} more skipped",
                        {"yellow": True}))
        return out

    def summary(self, terminalreporter):
        if getattr(terminalreporter.config.option, "collectonly", False):
            return
        terminalreporter.write_sep("=", f"{_tools_label()} references")
        for text, markup in self.summary_lines():
            terminalreporter.write_line(text, **markup)


#: the one tracker of this pytest process (tests/conftest.py)
TRACKER = Tracker()


# ==============================================================================================
# tools/reference_manifest.py
# ==============================================================================================
def _status_lines(statuses, problem, load_unrecorded=True) -> list:
    width = max([len(n) for n in active_suites()] + [6])
    out = []
    for st in statuses:
        head = f"{st.suite.name:<{width}}  {st.state:<10}  "
        if not st.present:
            out.append(head + f"{_shown(_missing_file(st.suite) or st.path)} -- "
                       f"{st.suite.how_to_make()}"
                       + (f" ({fill(st.suite.notes)})" if st.suite.notes else ""))
            if st.entry is not None:
                out.append(" " * len(head) + describe_manifest(st) + " (kept: another machine "
                           "has the file)")
            continue
        if load_unrecorded and st.state != "recorded":
            try:                            # the file's own provenance, to compare
                st.record = manifest_entry(st.suite, st.path)
            except Exception as e:  # noqa: BLE001
                out.append(" " * len(head) + f"(could not read it: {e})")
        out.append(head + describe_file(st))
        args = st.known("arguments")
        if st.suite.matlab:
            script = st.known("script") or st.suite.script
            call = script[:-2] if script.endswith(".m") else script
            shown = None if args is None else ", ".join(repr(shown_argument(a)) for a in args)
            out.append(" " * len(head) + (f"{call}({shown})" if shown is not None
                                          else f"{call} (arguments not recorded)"))
        else:
            out.append(" " * len(head) + fill(st.suite.command)
                       + (f" {' '.join(shown_argument(a) for a in args)}" if args else ""))
        if st.state != "recorded":
            out.append(" " * len(head) + describe_manifest(st) + " -- " + _fix_hint(st.suite.name))
    if problem:
        out.append(f"manifest: {problem}")
    return out


def main(argv=None, out=None) -> int:
    """``python tools/reference_manifest.py [--update [NAME ...]]``: the status of every
    reference file; with --update, record the files present (all, or the suites named) in the
    manifest -- entries of files not on this machine are kept."""
    out = out or sys.stdout
    p = argparse.ArgumentParser(
        prog="python tools/reference_manifest.py",
        description="Status of the reference files (validation/reference_*: MATLAB's .mat files, "
                    "and a NIfTI with its JSON sidecar for a suite made with another program "
                    "such as AFNI) and of validation/reference_manifest.json, which records "
                    "them. --update records the files present.")
    p.add_argument("--update", nargs="*", metavar="NAME", default=None,
                   help="record the files present (all, or only the suites NAME) in the manifest "
                        "(--update=NAME for one suite keeps the name attached: a command cut "
                        "after --update would record every file)")
    p.add_argument("--validation-dir", default=None, help=argparse.SUPPRESS)
    p.add_argument("--manifest", default=None, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.validation_dir:
        CONFIG["validation_dir"] = os.path.abspath(args.validation_dir)
    if args.manifest:
        CONFIG["manifest"] = os.path.abspath(args.manifest)
    suites = active_suites()
    entries, problem = read_manifest()
    if args.update is not None:
        names = args.update or list(suites)
        unknown = [n for n in names if n not in suites]
        if unknown:
            print(f"unknown suite(s): {', '.join(unknown)} (known: {', '.join(suites)})", file=out)
            return 2
        if problem and os.path.isfile(manifest_path()):
            print(f"refusing to replace {problem}: fix or delete it first", file=out)
            return 1
        for n in names:
            s = suites[n]
            path = os.path.join(validation_dir(), s.file)
            old = entries.get(n)
            if _missing_file(s) is not None:
                print(f"{n}: {os.path.basename(_missing_file(s))} is not on this machine -- "
                      + ("its entry is kept" if old else "no entry"), file=out)
                continue
            new = manifest_entry(s, path)
            if (old is not None and old.get("sha256") == new["sha256"]
                    and (not s.sidecar or old.get("sidecar_sha256") == new.get("sidecar_sha256"))):
                print(f"{n}: unchanged (sha256 {new['sha256'][:12]})", file=out)
                continue
            entries[n] = new
            print(f"{n}: {'updated' if old else 'recorded'}: sha256 {new['sha256'][:12]}"
                  + (f" (was {str(old.get('sha256'))[:12]})" if old else ""), file=out)
            outside = _outside_data(new.get("arguments"))
            if outside:
                print(f"{n}: WARNING: {', '.join(outside)} lies in no data set configured here: "
                      "the manifest, which is public, would name it -- configure the data set "
                      "(tests/local_data_paths.json, tests/_example_data.py) and --update "
                      f"{n} again, or edit its arguments before committing", file=out)
            if "unreadable" in new:
                if s.matlab:
                    print(f"{n}: WARNING: mrpytools cannot read {s.file} ({new['unreadable']}); "
                          "the check scripts must save(f, 'ref', '-v7')", file=out)
                else:
                    print(f"{n}: WARNING: its sidecar cannot be read ({new['unreadable']}): "
                          f"run {s.command} again", file=out)
        print(f"wrote {_shown(write_manifest(entries))}", file=out)
        entries, problem = read_manifest()
        print("", file=out)
    statuses = [suite_status(s, entries) for s in suites.values()]
    print(f"{_tools_label()} reference files in {_shown(validation_dir())}/ (manifest: "
          f"{_shown(manifest_path())})", file=out)
    for line in _status_lines(statuses, problem):
        print(line, file=out)
    unknown = sorted(n for n in entries if n not in suites)
    if unknown:
        print(f"manifest entries without a suite in tests/_reference.py: {', '.join(unknown)}",
              file=out)
    n_present = sum(st.present for st in statuses)
    n_rec = sum(st.state == "recorded" for st in statuses)
    print(f"{n_present} of {len(statuses)} present ({n_rec} as the manifest records them), "
          f"{len(statuses) - n_present} missing." + _first_steps(statuses), file=out)
    return 0


def _first_steps(statuses) -> str:
    """What to do before running the commands above of the missing files, per tool: for MATLAB
    the addpath; for another program (AFNI) its shell script in the repository's folder with the
    program on the PATH. '' when nothing is missing."""
    missing = {st.suite.name: st.suite for st in statuses if not st.present}
    if not missing:
        return ""
    steps = []
    for tool in _tools(missing):
        if tool == "MATLAB":
            steps.append(f"In MATLAB first: {MATLAB_PATH}.")
        else:
            names = ", ".join(n for n, s in missing.items() if s.tool == tool)
            steps.append(f"{tool} ({names}): its command above in a shell, in the repository's "
                         f"folder, with {tool} on the PATH.")
    return " " + " ".join(steps)
