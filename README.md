# mrPyTools

A Python re-implementation of [mrTools](https://github.com/justingardner/mrTools) (mrLoadRet) that
keeps mrTools' structure and reads/writes the same session directories, so MATLAB mrTools keeps
working on sessions touched by Python. See [PLAN.md](PLAN.md) for scope and phases and `notes/`
for the detailed specs extracted from the MATLAB source.

**Status:** see HANDOFF.md (current state, open items, how to run the tests). Validated against MATLAB: file I/O, the view model with all of viewGet/viewSet, mrInit, the reference renderer, corAnal, event-related analysis, the canonical-HRF GLM, motion compensation, and the surface, FreeSurfer and flat imports. The mrLoadRet window (PySide6 + vispy): `python -m mrpytools.gui <session> --read-only`.

| module | MATLAB counterpart |
|---|---|
| `mrpytools.io.matfile` | `load`/`save` for MAT v5/v7 files, lossless (classes, shapes, empties, struct arrays, cells) |
| `mrpytools.io.nifti` | `cbiReadNiftiHeader`, `cbiReadNifti`, `cbiWriteNifti`, `cbiCreateNiftiHeader`, quaternion functions |
| `mrpytools.io.mlrimage` | `mlrImageHeaderLoad`, `mlrImageLoad`, `mlrImageOrient`, `mlrImageGetNiftiHeader`, `mlrImageReadNiftiHeader`, ... |
| `mrpytools.io.anat` | `loadAnat` |
| `mrpytools.io.session` | `loadSession`/`saveSession`, analysis/ROI/anatomy-sidecar files, `mlrLoadLastView`/`mrSaveView` |
| `mrpytools.core.validate` | `isscan`, `isanalysis`, `isoverlay`, `isroi`, `isbase`, `isview` |
| `mrpytools.core.xforms` | `viewGet` transforms: `scan2mag`, `base2scan`, `base2roi`, `scan2roi`, ... |
| `mrpytools.core.prefs` | `mrGetPref`/`mrSetPref` (reads your `~/.mrDefaults.mat`) |
| `mrpytools.analysis.signalproc`, `mrpytools.io.tseries`, `mrpytools.plot.interrogators` | `percentTSeries`/`computeCoranal`, `loadTSeries`/`loadROITSeries`, `corAnalPlot`/`timecoursePlot` |
| `mrpytools.core.mlrutil` | `fixBadChars`, `color2RGB`, exact `jet`/`hot`/`hsv`/`gray` |

## Install (macOS, tcsh)

```
cd ~/proj/mrPyTools
python3 -m venv .venv
source .venv/bin/activate.csh        # bash/zsh: source .venv/bin/activate
pip install -e '.[test,gui]'
```

## Run the tests

```
pytest                                              # synthetic tests + example-session tests
setenv MRPY_TEST_SESSION ~/data/s001720171026       # (default location; bash: export ...)
```

Tests marked `session` use the example session; tests comparing against MATLAB are skipped until
`validation/reference_phase0.mat` exists (see below).

## Phase 0 validation against MATLAB

1. Write a Python copy of every session file:

   ```
   mrpytools roundtrip ~/data/s001720171026 /tmp/s0017_pycopy
   ```

2. In MATLAB (with mrTools on the path):

   ```matlab
   addpath ~/proj/mrPyTools/validation
   phase0_check('~/data/s001720171026', '/tmp/s0017_pycopy')
   ```

   This writes `validation/reference_phase0.mat` (transforms etc. computed by mrTools) and checks
   that MATLAB sees the Python-written files as identical to the originals.

3. Run `pytest` again: the MATLAB comparison tests now run too.

## Phase 1 validation against MATLAB

In MATLAB (mrTools on the path, mrLoadRet not running):

```matlab
addpath ~/proj/mrPyTools/validation
phase1_check('~/data/s001720171026')
```

It opens the session with mrOpenWindow (restoring mrLastView.mat), runs the steps in
`validation/phase1_steps.txt` and records the viewGet values in `validation/phase1_probes.txt`,
then runs mrInit on a small synthetic session it creates in `validation/out/mrinit`
(mrReadme asks two questions: answer **y** to "Readme.txt already exists. Do you want to
create a new file called Readme.txt?" -- MATLAB's `exist` finds mrTools/readme.txt on the path --
and **n** to "Do you want to append any notes?"). It writes
`validation/reference_phase1.mat`; the session itself is not modified (the window is closed
without mrQuit). Then run `pytest`: `tests/test_phase1_reference.py` replays the same steps in
Python and lists every difference.

## Phase 2 validation against MATLAB (reference renderer)

```matlab
addpath ~/proj/mrPyTools/validation
phase2_check('~/data/s001720171026')
```

Renders the display states in `validation/phase2_steps.txt` with MATLAB's `refreshMLRDisplay`
(images, overlays, masks, ROI outlines; plus a few interpolation/rotation primitives) into
`validation/reference_phase2.mat`; `pytest tests/test_phase2_reference.py -s` compares them with
`mrpytools.render` and prints a per-render summary. Same safety as phase1_check (window closed
without mrQuit; no dialogs).

## Quick use

```python
import os
from mrpytools.io import session, nifti
from mrpytools.core import xforms
from mrpytools.io.matfile import as_list

home = os.path.expanduser("~/data/s001720171026")
s, groups, problems = session.load_session(home)
grp = as_list(groups)[3]                       # 'Retinotopy'
sp = as_list(grp.scanParams)[0]
ts, hdr = nifti.read_nifti(os.path.join(home, grp.name, "TSeries", sp.fileName),
                           subset=[None, None, 27, None])          # one slice, all frames
view, view_settings = session.load_last_view(home)
roi = view.ROIs
M = xforms.base2scan(sp, as_list(view.baseVolumes)[2])   # flat base -> scan voxels (1-based)
```

Values follow MATLAB conventions: arrays keep MATLAB's shape and index order (`a[i-1, j-1]` is
MATLAB's `a(i,j)`), stored coordinates are 1-based, `[]` is `None`. See the docstring of
`mrpytools/io/matfile.py` for the full mapping.

Deliberate differences from MATLAB are listed in [docs/differences.md](docs/differences.md).

## Phase 4 validation against MATLAB (ROIs)

In MATLAB (mrTools on the path, mrLoadRet not running; needs the Image Processing Toolbox):

```matlab
addpath ~/proj/mrPyTools/validation
phase4_check('~/data/s001720171026')
```

It selects the first volume base, replays ROI creation, rectangle/polygon/line/single-voxel/contiguous
drawing (with recorded mouse input), undo, combineROIs and restrictROI with MATLAB's own functions and
writes `validation/reference_phase4.mat` (the session is not modified). Then `pytest tests/test_phase4_reference.py -s`
replays the same inputs in Python and lists every difference. That test also writes ROI files
`validation/out/phase4/py_*.mat`; run `phase4_check` once more so that MATLAB loads them (isroi + viewSet
newROI), then pytest again: `test_matlab_reads_python_rois` shows whether MATLAB accepts Python-written ROIs.

## Phase 5 validation against MATLAB (flat maps and surfaces)

```matlab
addpath ~/proj/mrPyTools/validation
phase5_check('~/data/s001720171026')
```

records `edge()` on binary patterns and on the restored flat map's curvature image (the gyrus/sulcus
boundary) and drawSurfaceROI's vertex/coordinate logic for a set of key vertices (shortest paths with
MATLAB's `shortestpath` on mrTools' mesh distance matrix, since `dijkstrap` needs compiling), into `validation/reference_phase5.mat`. Then
`pytest tests/test_phase5_reference.py -s` lists every difference.

