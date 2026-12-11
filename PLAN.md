# mrPyTools — plan for a Python re-implementation of mrTools (mrLoadRet)

> **Status, 2026-11-25:** this is the original plan (draft 1). Scope has grown well past v1 (see
> HANDOFF.md, "Decisions agreed"), and the architecture described in §3 was replaced by the one in
> notes/07_design_review.md (mlab, mlr.ui, the plugins registry, prepare/compute/install jobs;
> MatStruct, not typed dataclasses). For the current state and next steps read HANDOFF.md.

Draft 1, 2026-11-19. For review and iteration. Detailed specs live in `notes/`:

| file | contents |
|---|---|
| `notes/01_data_model_io.md` | view struct, full viewGet/viewSet alias tables, on-disk formats, MATLAB-isms for round-trip writing, exact transform formulas, surfaces/flats/cortical depth |
| `notes/02_rendering.md` | refreshMLRDisplay pipeline step by step, overlay resampling/masking/colour/blending, surfaces, ROIs, mouse/interrogator, GPU design sketch, 27 gotchas |
| `notes/03_gui_glmv2.md` | every control of the GLM_v2-modified main window (tags, positions, callbacks), ASCII mock-up, full menu tree with v1 priorities, accelerators, plugin system |
| `notes/04_coranal.md` | corAnal params, exact per-voxel algorithm, storage/merge, corAnalPlot, colormaps |

Source of truth: `~/proj/mrTools` @ `5d61372d` (mrLoadRet 4.7). Test session: the example session (a retinotopy session; tests: `MRPY_TEST_SESSION`).

---

## 1. Goals and scope

**Goal.** A MATLAB-free package that keeps mrLoadRet's structure (session → groups → scans; bases; analyses → overlays; ROIs; view + viewGet/viewSet), reads and writes the same session directories so the lab can move back and forth during the transition, and has fast graphics.

**v1 scope (agreed).**
- Session model: load/save `mrSession.mat`, groups/scans, transforms, `view_get`/`view_set` with the original MATLAB parameter names plus Pythonic aliases; mrInit equivalent.
- Main window mirroring mrLoadRet **as modified by GLM_v2** (single left column, multi-select ROI and overlay lists, clipping-overlay list, cortical depth min/max with "Fix Depth Range", ROI display-mode popup, stacked colorbars).
- Volume bases (single slice, plus Multi/3D if cheap), flat bases (display only — flats are made in MATLAB), surface bases.
- Overlays: clip, range, alpha, alpha-overlay, colormaps, clip-across-overlays, multi-overlay blending, interrogators.
- ROIs: display modes, labels, drawing, edit/combine/undo, load/save.
- corAnal: compute, params dialog, save/merge, corAnalPlot.

**Not in v1.** GLM/eventRelated, pRF, motionComp, average/concat, mrAlign, flattening, atlas tools. The plugin API is designed so these can be added later.

---

## 2. What the source and the session told us (highlights)

- The test session lists four groups (Raw, MotionComp, Averages, Retinotopy) but only Averages and Retinotopy exist on disk. The loader must treat missing tseries as "metadata only", and must **not** create directories as a side effect, which MATLAB's viewGet does.
- The only ROI (`lV1`) lives inside `mrLastView.mat` — there is no `ROIs/` directory. So mrLastView support is a v1 requirement, not a nicety. It is 210 MB because it is saved uncompressed (`-V6`) with full base data.
- Surface and flat base `.mat` files embed all geometry (140k-vertex inner/outer coords, triangles, 361×361 flat coord maps). We can display them without the original `.off` files, whose absolute paths point at another machine.
- Base `.mat` files contain MATLAB graphics handles (`h`, `hROI`) that scipy can read but not write; we write `[]` instead, which MATLAB treats as a stale handle anyway.
- Round-tripping `.mat` files needs care: load with `mat_dtype=True, squeeze_me=False`; keep struct-array vs cell distinctions, 2-D shapes, empty-type distinctions, alphabetical field order; keep unknown fields verbatim. `isscan` *rejects* scans with extra fields, so we must never add any.
- Every stored coordinate is 1-based (ROI coords, coord maps, triangle indices, current-selection indices). Transforms include `shiftOriginXform` (translate −1).
- Rendering in MATLAB recomputes resampling on every slider move (the cache key includes clip/alpha/range), which is why it is slow. Clip, colormap, alpha and blending are all per-pixel functions that belong in a GPU shader.
- The default overlay interpolation is `nearest` (first entry of the `mrGetPref` defaults list; `linear` only if the pref is empty). Your `~/.mrDefaults` may override this.
- Default multi-overlay blending is "Additive" — a commutative closed form `out = 1 − Π(1 − Aᵢ·Cᵢ) + Π(1 − Aᵢ)·base`.
- On surfaces, the drawn mesh morphs between inner and *display-outer* (in this session the inflated surface), while overlay sampling uses white→gray coords. The depth slider therefore changes the drawn shape. We'll reproduce that.
- corAnal: a numpy port already reproduces the stored `Retinotopy/corAnal/corAnal.mat` on one full slice (max error 3e-8 co, 3e-14 amp, 9e-13 ph).

---

## 3. Architecture

### 3.1 Stack

| layer | choice | why |
|---|---|---|
| language | Python ≥ 3.11 | ecosystem (numpy, scipy, nibabel), your lab already has pypcdm |
| GUI | PySide6 (Qt 6) | native desktop, LGPL, good HiDPI on macOS |
| 2D slice / flat rendering | **vispy** with custom GLSL | 3D textures + custom fragment shaders: slice change and clip/alpha/colormap changes become uniform updates only |
| surface rendering | **vispy** mesh (recommended) *or* PyVista/VTK | see open question Q1 |
| plots (interrogators, graph window) | pyqtgraph (fast) with matplotlib for export | |
| I/O | scipy.io (v5 MAT), h5py (v7.3 MAT), nibabel (NIfTI/Analyze) | |

### 3.2 Package layout (mirrors mrLoadRet folders)

```
mrpytools/
  io/            matfile.py   MatStruct wrapper; loadmat/savemat with MATLAB class/shape preservation; v7.3 via h5py
                 nifti.py     cbiReadNifti/cbiWriteNifti semantics on top of nibabel (int16 -32768→NaN, header struct ↔ niftiHdr)
                 session.py   loadSession/saveSession (mrSession.mat)
                 analysis.py  loadAnalysis/saveAnalysis (+ merge), overlays
                 roi.py       loadROI/saveROI, fixBadChars
                 anat.py      loadAnat (LPI reorientation), base sidecar .mat, saveAnat
                 lastview.py  mrLastView.mat read/write (viewSettings.version ≥ 2)
                 surf.py      OFF/VFF readers, importSurfaceOFF/importFlatOFF equivalents (later)
  core/          mlr.py       global MLR-equivalent state (homeDir, session, groups, views, caches)
                 view.py      View object; newView/deleteView
                 viewget.py   view_get: dict of lowercase MATLAB aliases → handlers
                 viewset.py   view_set (with the same side effects: group switching stashes analyses, etc.)
                 validate.py  isscan/isanalysis/isoverlay/isroi/isbase/isview default fill-ins
                 xforms.py    shiftOriginXform, scan2mag, base2scan, base2roi, … (exact formulas from notes/01 §4)
                 prefs.py     mrGetPref/mrSetPref; reads ~/.mrDefaults if present
  analysis/      coranal.py   corAnal driver + compute_coranal + remove_baseline
  render/        reference.py numpy reference renderer = exact port of refreshMLRDisplay (ground truth for tests)
                 slicegl.py   vispy GPU renderer for volume/flat slices (shaders in render/glsl/)
                 surfgl.py    surface renderer
                 colormaps.py MATLAB jet/hot/hsv/gray/… exact, plus colormapFunctions
                 rois.py      ROI→image coords, perimeter edge lists
  gui/           mainwindow.py  GLM_v2 layout (one left column + image axis + colorbar)
                 menus.py       menu tree (P0/P1 items from notes/03)
                 params_dialog.py  generic mrParamsDialog equivalent (used by every edit/analysis dialog)
                 interrogator.py, graphwin.py, dialogs/…
  plugins/       plugin registry: install hooks, add menu items/controls, register interrogators
validation/      MATLAB scripts that dump reference values (transforms, rendered RGB, corAnal) to .mat
tests/           pytest; GUI tests marked `gui` (run on your Mac only)
```

### 3.3 Key design decisions (proposed)

1. **Two renderers.** `render/reference.py` is a slow, exact numpy port of the MATLAB pipeline. It can be tested in my sandbox against MATLAB dumps. The GPU renderer is then tested pixel-by-pixel against the reference on your Mac. That way correctness and speed are separate problems, and I am never debugging shaders blind.
2. **Data stays in MATLAB conventions internally.** Stored coordinates stay 1-based and arrays keep MATLAB index order (nibabel already presents NIfTI in the same order). Conversion to 0-based happens only at numpy indexing. This avoids a whole class of off-by-one bugs and makes round-tripping trivial.
3. **MatStruct wrapper.** Typed dataclasses expose known fields; anything else is carried in `extra` and written back verbatim. All writes are atomic (temp file + rename) with a `.bak` of mrSession.mat.
4. **API.** `view_get(v, 'curScan')`, `view_set(v, 'curOverlay', 2)` accept every MATLAB alias, case-insensitive like MATLAB. Pythonic properties (`v.cur_scan`) are thin aliases over the same handlers. viewGet has ~400 aliases; v1 implements the ones v1 features need (roughly 150) and raises a clear `NotImplementedError` naming the MATLAB param for the rest.
5. **GPU data model.** Volume base and per-scan overlay data are uploaded once as 3D float textures. A slice is a quad with 3D texture coordinates and `base2scan` is a uniform 4×4, so scrolling, clip, alpha, colormap and depth changes cost no CPU work. Nearest/linear sampling and NaN-outside rules are done explicitly in the shader to match `interp3` exactly. Colormaps are 256-entry LUTs with MATLAB's rounding.
6. **Surfaces.** Overlay values are sampled per vertex, then colours are interpolated across faces (matches MATLAB `FaceColor interp`). The camera is orthographic and unlit with MATLAB's az/el convention.
7. **MATLAB bug policy (proposed default).** Reproduce behaviour that changes what users see in normal use; fix crashes and clearly broken edge cases; list every deviation in `docs/differences.md`, as we did for pypcdm. Specific cases are in Q3.

### 3.4 Performance targets

| interaction | target (M-series Mac) |
|---|---|
| slice scroll, 256³ base + 3 overlays | ≥ 60 fps |
| clip / alpha / colormap slider drag | ≥ 60 fps (uniform update only) |
| switch overlay / scan | < 100 ms after first upload |
| surface rotate, 140k vertices × 2 hemispheres | ≥ 60 fps |
| surface recolour after clip change | < 30 ms |
| open test session to first image | < 3 s (no full tseries load) |

---

## 4. Phases

Each phase ends with something you can run, and an acceptance test.

**Phase 0 — I/O and transforms (sandbox-testable).**
MatStruct, NIfTI semantics, mrSession/analysis/ROI/base/mrLastView readers and writers, validation default fill-ins, all transforms.
*Acceptance:* load the test session → write it to a temp dir → reload and compare every leaf (shape, class, value). Transforms equal a MATLAB dump (`validation/dump_xforms.m`) to 1e-10. You open the Python-written copy in MATLAB mrLoadRet once and confirm it works.

**Phase 1 — View model, view_get/view_set, mrInit.**
Session and View objects; group switching semantics; the v1 subset of viewGet/viewSet; mrInit (function + dialog later) that creates mrSession.mat from `Raw/TSeries`.
*Acceptance:* a script that calls a list of viewGet params in MATLAB and Python on the test session gives identical results.

**Phase 2 — Reference renderer (sandbox-testable).**
Base slices for volume/flat/surface, overlay resampling (nearest/linear, complex for corAnal amp/ph), cortical-depth averaging, clip masks incl. clip-across-overlays, colour range modes, alpha/alpha-overlay, Additive and Alpha-blend compositing, flat soft edge, ROI perimeter/voxel outlines.
*Acceptance:* matches RGB images dumped from MATLAB `refreshMLRDisplay` (`validation/dump_display.m`) for ~10 representative states to within 1/255.

**Phase 3 — Main window and GPU 2D viewer (runs on your Mac).**
GLM_v2 layout, P0 menus, base/group/scan/analysis/overlay controls, slice scrolling, orientation radios, rotate, gamma, colorbar(s), mouse-over coordinates, interrogator hook with timecourse plot, mrLastView restore and save on quit.
*Acceptance:* GPU output = reference renderer (offscreen pixel test); performance targets met; you can browse the test session.

**Phase 4 — ROIs.**
Display modes and labels, multi-select list, drawing (rectangle, polygon, single voxels, contiguous), add/remove voxels, undo, new/delete/copy/paste, combine, restrict, load/save (`ROIs/` dir and mrLastView), ROI info.
*Acceptance:* ROIs drawn in Python load in MATLAB with identical coords; lV1 displays identically.

**Phase 5 — Flats and surfaces.**
Flat bases with min/max cortical depth and Fix Depth Range, gyrus/sulcus boundary; surface viewer with rotate/tilt, curvature shading, overlays, ROI patches, vertex picking for interrogators.
*Acceptance:* matches the reference renderer; the surface performance targets are met.

**Phase 6 — corAnal.**
`compute_coranal`, the corAnal driver (slice-chunked, progress bar), params dialog (generic params dialog), merge with existing analysis, save; corAnalPlot interrogator; "View/Modify Params & Recompute".
*Acceptance:* recomputing both Retinotopy scans reproduces the stored corAnal.mat (co ≤ 1e-6, amp/ph ≤ 1e-9); the Python-saved corAnal.mat loads in MATLAB.

**Phase 7 — Polish and packaging.**
Preferences dialog, Edit Overlay/Analysis/Base dialogs, Info dialogs, overlay/ROI NIfTI import/export, Multi/3D axis modes, plugin API with one example plugin, pip-installable package, user docs and a "for mrTools users" mapping table.

Rough ordering rationale: Phases 0 and 2 are the riskiest for correctness and are fully testable in my sandbox, so they come first. Phase 3 is the first point where you need to run things on your Mac.

---

## 5. Validation workflow

- **Sandbox (me):** numpy/scipy only — no Qt or OpenGL. I write and test I/O, transforms, view_get/view_set, the reference renderer and corAnal against MATLAB dumps.
- **Your Mac:** you run `pytest` (includes `gui` tests and GPU-vs-reference pixel tests) and use the app, and send me screenshots or error output.
- **MATLAB dumps:** small scripts in `validation/` that you run once in MATLAB on the test session; they save transforms, viewGet values and rendered RGB images to `validation/reference_*.mat`.
- The test session is 3.7 GB. Tests read only a few slices via memory-mapping; nothing large is copied into the repo.

---

## 6. Open questions for you

**Q1. Surface rendering library.** I recommend vispy for both slices and surfaces (one GL stack, lighter install, shared shaders and colormaps). PyVista/VTK is more feature-rich (picking, lighting, screenshots for free) but adds a second rendering stack and a large dependency. Preference?

**Q2. Repository location.** OneDrive and git don't mix well (sync conflicts inside `.git`). I suggest a local git repo, e.g. `~/proj/mrPyTools`, pushed to GitHub (private or the lab's org). Keep the OneDrive folder, or move?

**Q3. MATLAB bug policy.** Proposed default in §3.3(7). Specific bugs found:
- every selected overlay uses the *first* overlay's alpha;
- the "setRangeToMax" colour-range branch for alpha overlays references an undefined variable (crash);
- `setRangeToMaxAcrossSlices` indexes wrongly for overlays after the first;
- with several ROIs selected none is highlighted;
- some transforms use the *current* scan/base qform instead of the requested one when sform_code = 0;
- corAnal merge drops `trigonometricFunction` from old params;
- viewGet creates missing directories as a side effect.

I propose: fix 2, 3, 6 and 7 (crashes or data errors); keep 1, 4 and 5 for identical display unless you prefer otherwise.

**Q4. Preferences.** Should the Python version read your existing `~/.mrDefaults` (so interpMethod, colour blending, cortical depth bins, ROI colours match what you see in MATLAB), or keep its own preferences file?

**Q5. Names.** Package/import name `mrpytools` (folder `mrPyTools`), app launched with `mrpytools` or `mlr` from the terminal — OK?

**Q6. Python environment.** What do you use on the Mac (conda/mamba, uv, system Python)? I'll target Python 3.11+ and provide an environment file.

**Q7. Menu scope.** *(Answered 2026-11-20: P0+P1, plus Flat/Surface/3D viewers moved up; GUI plan in notes/06.)* `notes/03_gui_glmv2.md` §3 tags every menu item P0/P1/P2/X. Please skim that list and flag anything your lab uses daily that I marked P2 or X.
