# 09 — Design review 2 (2026-12-15)

Three weeks and ~93,000 lines after the first review (notes/07: 2026-11-23, ~35k lines), the
package had grown to ~128k lines (GLM_v2, mrAlign, pRF v2 with its speed work, the elliptical
model, the GLMsingle HRF library and model comparison, setStimfile, loadROITSeries, mrDispOverlay,
mrInit's dialogs, the read-only mode, tutorials 1-7, every menu item). Two independent read-only
reviews were run with an identical brief (both Claude Fable; HEAD 7d60687), asked (a) how the
structure notes/07 put in place held up, (b) what new structural debt costs most, (c) what would
make the next build -- the cross-validated pRF mode of notes/08 section 7 -- costly or
error-prone, and (d) what would burden the later surface and flat-map work. The main session
verified every defect and the key claims in the code before anything reached the user.

## Verdict (both reviews)

The structure of notes/07 held wherever a mechanism enforces it and eroded wherever it was only
a convention. Used by every subsystem added since: the plugin registry (GLM_v2 and pRF v2 are one
registration each; read-only refusals come from its `writes_session` flags), the UI services
(`mlr.ui`; Qt imported only in gui/ and the entry points), prepare / compute / install (11 compute
stages with one signature; pRF's process pool lives inside its compute stage), the cache registry
(18 caches, cleared on close). Eroded, because nothing tested them: **layering** (function-level
imports grew from ~150 to 944, only 18 of them needed to break a cycle; hoisting them would make
a 26-module cycle; the import-direction test planned in notes/07 was never written) and **"one
copy of each MATLAB helper, in mlab"** (17 different `_num` bodies in 29 modules; four num2str
copies giving four answers; the round that notes/07 removed back in the Average dialog). The
largest new debt sat where the next build goes: pRF's fitting engine had implicit interfaces --
a hand-built worker dict (built twice), a variable-length result tuple parsed by `len()`, a pool
hard-wired to one worker function, fit.py's private call context -- already copied into
crossval.py and a tools script that reached into the driver's private internals; the
cross-validated mode would have been a third and fourth copy.

## Defects found (verified)

| defect | effect | fixed |
|---|---|---|
| defaultReconcileParams' num2str with `'%.4g'` | a contingent numeric default stored as text of 4 significant digits (0.123456 -> '0.1235', reads back as another number; MATLAB '0.12346') | mlab.num2str |
| the main window's edit-box formatter | 4 significant digits below 1, where MATLAB's num2str gives 5; an edit reads the text back | mlab.num2str |
| `optim.MATLAB_QUAD1D` not forwarded to pRF's worker processes | with the switch set alone, results depended on the number of workers | pool.FitStatic snapshots every fit switch |
| crossval's t-test used scipy when it imported | the numpy-only rule; values within 2e-14 | specfun.t_upper_tail |
| a new pRF overlay's colormap resolved only at install | a misspelled colormap would fail after hours of fitting | checked in prepare |
| the Average dialog's round and shift text | `floor(abs(x)+0.5)`; a column padded for the minus sign | mlab.mround, mlab.num2str |
| fit.py `_parula` caught every exception | an import error silently changed dispModelFit's colours | ImportError only |
| ROI drawing's depths | `k/(bins-1)` where getBaseSpaceOverlay uses MATLAB's colon | mlab.mcolon |
| HANDOFF's "paramsinfo ignores 'enable=0'" | stale: fixed long before | entry removed |

## Recommendations, and what the user chose

1. **Extract pRF's fitting engine** (both reviewers' first): a pool module with named records, one
   per-voxel fit, a public fit context, the tool's fold loop moved into crossval. Chosen.
2. **The record design for cross-validation**: one fit signature for Merge / Continue / the
   comparison tool, a per-voxel field table, a provenance record, colormaps checked in prepare.
   Chosen.
3. **Guard rails**: an import-direction ratchet test and a test against new copies of MATLAB
   helpers, with the drifted copies replaced. Chosen.
4. **Test-suite sharding by recorded durations** (the sandbox's 26 hand-kept parts). Not chosen.
5. Later, at the start of the surface / flat-map work (both reviewers): one helper for the overlay
   colour-range rules (render/overlay.py and plot/render3d.py duplicate them), one flat-geometry
   helper (three copies: render/base.py, render/basespace.py, roi/draw.py), io/flat.py's numerics
   (Delaunay, griddata, the pyramid filters) and plot/viewers.py's flat-making numerics moved into
   flatmesh/, the surface test fixtures in one helper. Nothing blocks that work.
6. Also raised: docs/differences.md had grown to 945 KB (one table row 9,766 characters) -- split
   by subsystem into docs/differences/ (his yes); HANDOFF.md 363 KB -- its history moved to
   notes/handoff_history.md (his yes).

Considered and rejected by the reviewers: hoisting the deferred imports (cycles, no gain: the
Qt-free package imports in 0.3 s); splitting the big modules by size (each ports one MATLAB tool;
the file-to-file correspondence is what reviews and validation rely on); an abstraction over base
types; a global "MATLAB mode" replacing the 220 `matlab=` parameters (the per-command meanings
are deliberate and documented); a generic process pool in core (only pRF uses processes; mrAlign's
runner asks questions mid-run); splitting gui/mainwindow.py (cohesive, its logic already in
gui/logic.py, and every split costs a Mac round trip). Everything notes/07 rejected still stands.

## What was built (2026-12-15/16), each step reviewed independently and fixed

- **analysis/prf/pool.py**: `FitStatic` (the static data of a scan's or fold's fits, with a
  snapshot of every module switch a fit reads, applied in each worker; the explicit choices --
  lean, precision, power -- written into it so it says what the fits used), `VoxelFit`,
  `first_call`, `fit_voxel` (the one per-voxel pRFFit call, at all four former sites),
  `fit_task`, `fit_voxels` (the read-ahead block loop), `FitPool` (custom workers; a worker the
  processes cannot import is refused at once). driver.py 2,640 -> ~2,160 lines; fit.py's public
  `model_context` / `model_time_course`; crossval's public `cross_validate` (plans' folds checked
  up front); tools use public names only. Before/after on synthetic sessions (21 driver
  configurations x 1 and 2 workers, Continue/merge, crossval, the tools' JSON): identical but for
  the intended changes (the quad1d switch now reaches the workers; the t-test p within 1e-14).
- **analysis/prf/signature.py, fields.py, core/provenance.py**: one record of what decides whether
  fits can be joined, compared key by key with explicit policies whose refusals and messages are
  those of the checks they replaced (384 Continue and 32 Merge combinations identical); a
  `crossValidation` key ready for the cross-validated mode (k, folds, plan version, a full-fit
  flag; labels information only); the per-voxel field table; **provenance records per scan in
  `d.mrpytoolsProvenance`** -- flat fields (MATLAB's mrParamsDisp fails on a struct of structs, and
  MATLAB never displays a d), the settings each scan's fits actually used, the commit read at
  import -- that **warn and never refuse** (the main session's call after the review: no new
  refusal, no lockout when a later version changes a default).
- **tests/test_layering.py**: the layer order mlab/specfun < combine < io < core < render, roi,
  flatmesh < plugins < edit < analysis < plot < gui, align, cli; every import counted, also lazy
  ones (with their level), string imports, imports run at import time through decorators or calls,
  and parent packages' `__init__`; 57 upward pairs allowed (38 of them io -> core), and lists of
  the modules with dynamic imports and of those whose import already reaches a higher layer;
  checked against what Python really loads. **tests/test_mlab_rule.py**: any binding of a watched
  helper name outside mlab/specfun (defs at any depth, assignments, import aliases) fails unless
  listed (35). Both are ratchets: a new entry fails, a vanished one must be deleted.
- The drifted copies replaced (docs/differences/architecture.md, "The second design review"),
  among them visible ones: the overlay Min/Max boxes now write NaN / Inf as MATLAB, four more scan
  lists write a `[]` description as MATLAB's sprintf does, Concatenate's and Time Series
  Statistics' scan lists are selectInList's (with 'All').

## How the reviews compared

The two design reviews agreed on the diagnosis and on the first recommendation. Each found
defects the other missed: one the colormap resolved at install, the Average dialog's minus-sign
spacing and `_parula`; the other the quad1d switch's worker gap and the size of
docs/differences.md; both the reconcile and edit-box num2str copies, the round and the scipy
branch. The reviews of each implementation found real problems again (a test that had lost its
purpose, a worker defined in a script failing with an out-of-memory message, plans with different
folds failing after the fits, five ways round each ratchet, the provenance record's MATLAB display
error and too-strict refusals, one regression in the nested-start check) -- each was fixed with a
test that fails without the fix. One run per reviewer, so weak evidence about the reviewers
themselves; strong evidence, again, that independent reviews pay.
