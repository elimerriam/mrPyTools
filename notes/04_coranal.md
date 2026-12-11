# 04 — corAnal (correlation / Fourier analysis): exact behaviour for the Python port

Source: `~/proj/mrTools/mrLoadRet/` (read-only). File refs are relative to that directory.
Files: `Analysis/CorAnal/{corAnal.m, computeCoranal.m, corAnalGUI.m(+.fig), corAnalReconcileParams.m, corAnalMergeParams.m, corAnalPlot.m}`.
Dependencies: `Analysis/SignalProc/percentTSeries.m`, `Analysis/SignalProc/removeBaseline.m`, `File/loadTSeries.m`, `File/reshapeTSeries.m`,
`File/saveAnalysis.m`, `View/isoverlay.m`, `View/isanalysis.m`, `View/viewSet.m` (newanalysis/newoverlay), `View/viewGet.m` (corAnal getters),
`GUI/maskOverlay.m` (`corAnalInterp`), `GUI/computeOverlay.m` (complex depth averaging).
There is **no `corAnalInterp.m` file**. `corAnalInterp` is a subfunction of `GUI/maskOverlay.m:230`. `eventRelatedHighpass` is **not** used;
corAnal's "Highpass" is `removeBaseline`.

**Verified numerically.** A Python re-implementation of the algorithm below reproduces the stored `Retinotopy/corAnal/corAnal.mat`
(scan 1, slice z=27, all 34,272 voxels): max |Δ| co = 3.0e-8 (co is computed in single precision), amp = 2.8e-14, ph = 8.9e-13.
The stored colormaps match MATLAB `jet(256)`, `hot(256)` and `hsv(256)` exactly (formulas in §6). Scripts: `/tmp/chk/verify.py`, `/tmp/chk/cmaps.py`
(sandbox; not saved).

## 1. Parameters

`params` struct (one entry per scan of the group; cell arrays for strings). Built by `corAnalReconcileParams.m:20-34`:

| field | type | default (new params) | GUI widget (corAnalGUI.fig) |
|---|---|---|---|
| groupName | char | current group | figure label "corAnal" + implicit |
| recompute | 1×nScans numeric | **0 (all zeros!)** | checkbox "(Re-)compute" |
| ncycles | 1×nScans numeric | **0** (the header comment says 1; the code uses `zeros`) | edit "# cycles" (rounded, corAnalGUI.m:213) |
| detrend | cell | `'Highpass'` | popup {None, Highpass, Linear, Quadratic} |
| spatialnorm | cell | `'Divide by mean'` | popup {None, Divide by mean} |
| trigonometricFunction | cell | `'Sine'` (also filled in for old params lacking it, :50-51) | popup {Sine, Cosine} |
| tseriesfile | cell | `viewGet tseriesFile` per scan (e.g. `tseries-<date>-<time>.img`) | — |

Consequence: with fresh defaults nothing is computed. A scan with `ncycles==0` is skipped with a warning (corAnal.m:246-249).
The user must tick (Re-)compute and type #cycles for each scan, or use "Copy" (copies the current scan's settings to all scans, corAnalGUI.m:190-200).

**Example session** (`<example session>/Retinotopy/corAnal/corAnal.mat`, 2 scans):
`recompute=[1 1]`, `ncycles=[10 10]`, `detrend={'Highpass','Highpass'}`, `trigonometricFunction={'Cosine','Cosine'}`,
`spatialnorm={'Divide by mean','Divide by mean'}`, `tseriesfile={'tseries-<date>-<time1>.img','tseries-<date>-<time2>.img'}`.
Each scan: 168×204×54 voxels, 160 frames (float32 Analyze .img/.hdr, vox_offset 0, little-endian), framePeriod 1.5 s, junkFrames 0, nFrames 160
(so 16 frames/cycle and highpassPeriod 16).

### corAnalGUI behaviour (`corAnalGUI.m`)
A modal GUIDE dialog (uiwait). Contents: a scan stepper (`<`, `>`, edit) that shows the scan description; per-scan widgets as in the table above;
Copy; OK/Cancel. On open: `params = corAnalReconcileParams(groupName[,oldParams])` (:79-83). On OK: reconcile again and return params (:118-134).
Cancel returns `[]`, and corAnal then aborts with "corAnal cancelled".
For Qt: use a QDialog with a per-scan table (rows = scans; columns = recompute ☐, ncycles, detrend ▾, spatialnorm ▾, trig ▾, description).
That is strictly more usable than the stepper and keeps the same params.

### Reconcile (`corAnalReconcileParams(groupName, params, data)`)
Rebuilds params so that they index the group's **current** scans, by matching `params.tseriesfile{}` against each scan's tseries filename
(`params.tseriesfile=='any'` matches by position) (:55-71). Unmatched scans get the defaults and empty data.
Data is reordered the same way. This function is called by the GUI, by `viewSet newanalysis` (viewSet.m:1321-1326), by `viewSet newoverlay` per overlay,
and by `saveAnalysis` before merging. Port it as the canonical "params ↔ scans by filename" mapper.

### Merge (`corAnalMergeParams(groupName, oldP, newP, oldData, newData)`)
For each scan with `newP.recompute(scan)==0`: take recompute/ncycles/detrend/spatialnorm/tseriesfile and data from old (:45-53).
Bug to be aware of (don't replicate silently): `trigonometricFunction` is **not** copied from old.

## 2. Driver: `corAnal(view, params, varargin)` (`corAnal.m`)

1. `corAnal = viewGet(view,'corAnal')`: the current analysis if its type is 'corAnal', otherwise the first corAnal-type analysis (viewGet.m:4163-4178).
   `co/amp/ph = viewGet(view,'co'|'amp'|'ph')` look up overlays **by name in the current analysis** (viewGet.m:4185-4202). Gotcha: if the current
   analysis is not the corAnal, the previous maps aren't reused. `oldparams = corAnal.params` (:63-71).
2. Options: `'justGetParams=1'`, `'defaultParams=1'` (params come from reconcile defaults, no GUI) (:58-60, 75-77, 102).
3. If params is not given, run the GUI (seeded with oldparams if present). Otherwise reconcile the given params (:80-93).
4. Switch the view to `params.groupName` if needed (:105-111).
5. If co/amp/ph don't exist, create skeleton overlays `{name, function='corAnal', reconcileFunction, mergeFunction, data=cell(1,nScans)}` (:116-136).
   Existing overlays keep their `data` for scans that aren't recomputed, plus their `clip`, `colormap` and so on.
6. `computeCorrelationAnalysis` (§3) fills `data{scan}` for each `find(params.recompute)`.
7. If oldparams exist, `params = corAnalMergeParams(groupName, oldparams, params)` (:142-144). Set `co/amp/ph.params = params`.
8. Ranges: `co.range=[0 1]`, `ph.range=[0 2π]`, `amp.range=[min max]` over all scans' amp data (NaN-ignoring), or `[0 1]` if empty (:150-167).
9. Colormaps, only if the field is absent: co=`jet(256)`, amp=`hot(256)`, ph=`hsv(256)` (:170-178).
10. `date=datestr(now)`, `interrogator='corAnalPlot'`, `groupName` (:181-194).
11. Analysis struct: `name='corAnal'`, `type='corAnal'`, `groupName`, `function='corAnal'`, `reconcileFunction='corAnalReconcileParams'`,
    `mergeFunction='corAnalMergeParams'`, `guiFunction='corAnalGUI'`, `overlayInterpFunction='corAnalInterp'`, `params`, `date` (:197-206).
12. `viewSet newanalysis` then `newoverlay` ×3, in the order **co, amp, ph** (:207-210). The order matters: `corAnalInterp` assumes ph immediately follows amp.
    `newanalysis` replaces any analysis with the same name (viewSet.m:1330-1343). `newoverlay` replaces same-name overlays and, if the params are
    identical, fills empty scans from the old overlay (viewSet.m:1622-1640).
13. Refresh, then `saveAnalysis(view,'corAnal')` (:216).

Defaults filled in by `isoverlay` (View/isoverlay.m, 2-output form) when the fields are missing: `alpha=1`, `clip=range`, `colorRange=range`,
`colormapType='normal'`, `alphaOverlay=[]`, `alphaOverlayExponent=1`, `type=name`. **Default display:** co clip [0 1], amp clip [ampMin ampMax],
ph clip [0 2π]. Analysis defaults from `isanalysis`: `curOverlay`, `clipAcrossOverlays=1`, `d=[]`.
With pref `overlayRangeBehaviour=='New'`, the range is widened to include the clip.

## 3. Per-scan / per-slice computation

`computeCorrelationAnalysis` (corAnal.m:223-290):
```
for scan in find(recompute):
    co/amp/ph.data{scan} = NaN(volDims)          # volDims = viewGet dims = [nx ny nz] of the scan (nifti order)
    if ncycles(scan)==0: warn; continue
    for slice in 1..nslices:                      # slice = 3rd nifti dim
        junk = scanParams.junkFrames; nfr = scanParams.nFrames
        ts = loadTSeries(view, scan, slice)       # mlrImageReadNifti(path,{[],[],slice,[]},'double') -> [nx ny 1 T]
        ts = reshapeTSeries(ts)                   # squeeze, reshape(nx*ny, T)'  -> T x nVox, column-major (x fastest)
        assert T >= junk+nfr  (mrErrorDlg)
        ts = ts[junk : junk+nfr, :]
        co,amp,ph = computeCoranal(ts, ncycles(scan), detrend{scan}, spatialnorm{scan}, trig{scan})
        data{scan}[:,:,slice] = reshape(..., [nx ny])
```
- Loading is **slice by slice**: one z-slice, all frames, read from the 4-D NIfTI/Analyze file. Precision is pref `defaultPrecision`
  (default 'double', mrGetPref.m:58). For a time-major file layout, a Python memmap of shape (T,nz,ny,nx) reads `img[:, z]`.
  The voxel order is `ts.reshape(T,-1)` with x fastest, and back via `.reshape(ny,nx).T`.
- `reshapeTSeries` uses `squeeze`, so a slice whose nx or ny is 1 would break. Don't copy that.
- The groupNum for loadTSeries defaults to the current group (which corAnal has already switched to).
- The `'Surface'`/`'Flat'` viewType branches (:271-284) are vestigial. viewType is always 'Volume' in modern MLR, so analysis is always in scan space.

### `computeCoranal(tSeries, nCycles, detrend, spatialNorm, trigFn)` (computeCoranal.m)
With N = number of frames after junk removal and k = nCycles:
1. `highpassPeriod = round(N/k)` frames (:14).
2. `ptSeries = percentTSeries(ts, detrend, highpassPeriod, spatialNorm, subtractMean='Yes', temporalNormalization='No')` (:18-23), which does, in order
   (percentTSeries.m:138-192):
   a. spatial normalization: `'None'` → unchanged; `'Divide by mean'` → `ts ./ mean(ts,1)` (warns if any mean < 0).
   b. detrend: `'None'`; `'Highpass'` → `removeBaseline(p, highpassPeriod)`; `'Linear'` → least-squares removal of `[t, 1]`;
      `'Quadratic'` → removal of `[t², t, 1]`, where t = 1..N.
   c. subtract the per-voxel temporal mean. If spatialNorm ≠ 'None', also ×100 (percent signal change).
3. `ft = fft(ptSeries)` along time; keep rows `0..fix(N/2)` (:27-28).
4. `ampFT = 2*|ft|/N` (:29).
5. `amp = ampFT[k]` (row k+1 in MATLAB) (:32).
6. `co = ampFT[k] / sqrt(Σ_{f=0..N/2} ampFT[f]²)`, computed in **single** precision. Voxels where the denominator is not > 0 (zero or NaN) get co = 0 (:33-36).
   The sum includes DC (≈0 after mean removal) and Nyquist. Note there is **no** frequency exclusion: harmonics and the low-frequency residue all count as "noise".
7. Phase (:39-48):
   - `'Sine'`:   `ph = -π/2 - angle(ft[k])`
   - `'Cosine'`: `ph = -angle(ft[k])`
   - then `ph[ph<0] += 2π`, giving ph ∈ [0, 2π).
   Convention: the response is modelled as `amp·cos(2πk·n/N − ph)` (Cosine) or `amp·sin(2πk·n/N − ph)` (Sine), with n = 0..N-1
   (frame index after junk; the time origin is the first kept frame). So **ph is a delay**: a later response gives a larger ph.
   `ph_sine = (ph_cos − π/2) mod 2π`. MATLAB and numpy FFT sign conventions are identical (`X_k = Σ x_n e^{-2πikn/N}`).
8. It also returns `ptSeries` (used by corAnalPlot).

### `removeBaseline(ts, P)` (SignalProc/removeBaseline.m), exact
```
kernel = ones(P)/P ; 2 iterations
pad = [repeat(mean(ts[0:P]),P) ; ts ; repeat(mean(ts[-P:]),P)]           # length N+2P
b = conv_full(conv_full(pad, kernel), kernel)                               # length N+2P+2(P-1)
b = b[P-1 : P-1 + N+2P]                                                     # MATLAB start=floor(2(P-1)/2)+1=P (1-based)
ts_out = ts - b[P : P+N]
```
This is a triangular (boxcar², width 2P−1) low-pass baseline. It is removed **including** the mean, so the output is ≈ zero-mean before step 2c.

### Edge cases to preserve or decide on
- Zero-mean voxels with 'Divide by mean' give 0/0 = NaN, so co = 0, amp = NaN, ph = NaN. The example data has no NaNs (averaged, masked-free volume).
  Its amp max is exactly 200.0 in both scans, probably a degenerate voxel; harmless.
- If N is not divisible by k, `highpassPeriod` is rounded. corAnalPlot then refuses to compute the mean cycle (corAnalPlot.m:70-73).
- co dtype: computed as float32 and stored into a float64 NaN array. For bit-compatibility tests allow ~1e-7. Saving float32 in Python is acceptable.
- viewSet newoverlay casts overlay data to single if pref defaultPrecision=='single' (viewSet.m:1588).

## 4. Storage: `<homeDir>/<groupName>/corAnal/corAnal.mat`

The path is `viewGet analysisdir` = `fullfile(datadir(group), analysis.type)` (viewGet.m:205-240); the directory is created if missing.
The file contains one variable named after the analysis (`corAnal`, via `fixBadChars`) (saveAnalysis.m:173-192). It is saved with default `save`
(MAT v5/v7, so scipy-readable), or `-v7.3` (HDF5) if > 2 GB. Structure observed in the example file:
```
corAnal: clipAcrossOverlays=1, curOverlay=3, d=[], date='<dd-mmm-yyyy HH:MM:SS>', function='corAnal', groupName='Retinotopy',
         guiFunction='corAnalGUI', mergeFunction='corAnalMergeParams', name='corAnal', overlayInterpFunction='corAnalInterp',
         params{groupName,recompute,ncycles,detrend,trigonometricFunction,spatialnorm,tseriesfile}, reconcileFunction='corAnalReconcileParams',
         type='corAnal',
         overlays(1x3 struct, fields alphabetically ordered by isoverlay/orderfields):
           alpha, alphaOverlay, alphaOverlayExponent, clip, colorRange, colormap(256x3), colormapType, data{1xnScans}(nx,ny,nz double),
           date, function, groupName, interrogator, mergeFunction, name, params, range, reconcileFunction, type
```
Display values stored in the example:

| overlay | clip | range / colorRange | colormap | alpha |
|---|---|---|---|---|
| co | **[0.3 1]** (user-set; the default is [0 1]) | [0 1] | jet(256) | 1 |
| amp | [6.47e-4 200] | [6.47e-4 200] | hot(256) | 1 |
| ph | [0 2π] | [0 2π] | hsv(256) | 1 |

All three overlays have `interrogator='corAnalPlot'`, `colormapType='normal'`, `alphaOverlay=[]`, `alphaOverlayExponent=1`, and `type` equal to their name.
**Phase uses hsv (cyclic)**. MATLAB `uint8` values come back from scipy for small integer arrays (e.g. `recompute`, `ncycles`, `range [0 1]`),
so cast them on load.

### Save / merge semantics (`File/saveAnalysis.m`)
If the file exists, pref `overwritePolicy` ∈ {Ask (default; a dialog), Merge, Rename, Overwrite} decides (saveAnalysis.m:42-53).
**Merge:** load the old file as 'tmpAnalysis'; require the same type and groupName; reconcile both param sets; call the analysis mergeFunction on params/d.
For each old overlay, find a new overlay with the same `type` and groupName and merge it with the overlay mergeFunction
(corAnalMergeParams: non-recomputed scans keep old data/params). Old overlays with no match are appended. Finally the old and new analyses are deleted
and the merged one is installed (saveAnalysis.m:53-146). **Rename:** a file dialog, and the analysis is renamed. **Overwrite:** just save.
In-memory "merge" also happens before saving: unrecomputed scans keep the data of the currently loaded co/amp/ph (corAnal.m:116-139).

Recompute path: `Analysis > View/Modify Params & Recompute` → (GLM_v2) `recomputeAnalysisCallback` runs `corAnalGUI('groupName',g,'params',p,'thisView',v)`.
Careful: corAnalGUI's OpeningFcn warns "Invalid initialization argument" for `thisView` but continues. Then it calls `corAnal(v,params)`.

## 5. Display-side special handling (`overlayInterpFunction='corAnalInterp'`)

- **Interpolation into base space** (`GUI/maskOverlay.m:230-300`). For overlays of type `amp` the interpolation runs on `amp·e^{i·ph}`
  (it requires overlay index+1 to be type `ph`). For type `ph` it uses `amp(index−1)·e^{i·ph}`, or `e^{i·ph}` if amp isn't adjacent.
  The interpolated values are then mapped back with `|z|` (amp) or `angle(z)` wrapped to [0,2π) (ph). co is interpolated as a real number.
  This avoids 0/2π wraparound artefacts in phase maps; replicate it in the Python resampler.
- **Cortical-depth averaging on flats/surfaces** (`GUI/computeOverlay.m:43-105`). With several depths and pref `multiSliceProjectionMethod=='Average'`,
  amp and ph are combined into complex numbers, nan-averaged across depths, and converted back. Other overlays are plain nanmean.
- Clipping and alpha follow the generic overlay rules (see 03 notes). Typical retinotopy use: show `ph` with alphaOverlay=`co` or a co clip threshold.

## 6. Colormap formulas (verified to equal the stored arrays)
```
jet(m): n=ceil(m/4); u=[1..n]/n ++ ones(n-1) ++ [n..1]/n; g=ceil(n/2)-(m%4==1)+(1..len(u)); r=g+n; b=g-n
        J[r<=m,R]=u[r<=m]; J[g<=m,G]=u[g<=m]; J[b>0,B]=u[last sum(b>0) elements]       (1-based rows)
hot(m): n=fix(3m/8); R=[1..n]/n ++ ones(m-n); G=zeros(n) ++ [1..n]/n ++ ones(m-2n); B=zeros(2n) ++ [1..m-2n]/(m-2n)
hsv(m): hsv2rgb(h=(0..m-1)/m, s=1, v=1)
```
matplotlib's `jet`/`hot`/`hsv` differ slightly. Generate these exactly, or simply carry the 256×3 array that is stored in each overlay.

## 7. Interrogator `corAnalPlot(view, overlayNum, scan, x, y, z, roi)` (corAnalPlot.m)

- Reads ncycles/detrend/spatialnorm/trig from `viewGet corAnalParams` (viewGet.m:4203-4260; trig defaults to 'Sine' if absent).
  It also reads junkFrames, nFrames and framePeriod for `scan`.
- **Shift-click** (`SelectionType=='extend'`) forces a single-voxel plot. Otherwise, if the click is inside a displayed ROI, it plots the **ROI mean**:
  `loadROITSeries(view, roi{1}, curScan, curGroup)`, `tseries = mean(roi.tSeries,1)'`, and SE `std(100*roi.tSeries/mean(tseries),1,1)'/sqrt(n)`.
  This uses curScan, not `scan`, and shows a one-time hint (:36-52).
- Voxel path: reads only that voxel's time course straight from the NIfTI (`mlrImageReadNifti(path,{x,y,z,[]})`), then removes junk frames (:55-64).
- Recomputes `computeCoranal` on that single series. Single-voxel results equal the map values, since every step is per-voxel (:67).
- Figure (`selectGraphWin`, 2×3 subplots, fontsize 14):
  1. **Top (1:3):** the percent tseries vs time (`t = (0.5..N-0.5)·framePeriod`), black `.-` (errorbars for an ROI), plus the red model
     `amp·cos|sin(2πk n/N − ph)`. Title: `"Times series from voxel [x y z] co=%f amp=%f ph(Sine|Cosine)=%f (%i deg)\n<scan description>"`.
     X ticks every cycle (`N·TR/k`), with grid. Y label "fMRI response (% change in image intensity)" for 'Divide by mean', otherwise "(arbitrary units)".
  2. **Bottom-left (4):** the mean single cycle: `reshape(ptseries, N/k, k)` averaged over cycles, ± SE across cycles, plus the first cycle of the model.
  3. **Bottom-right (5:6):** `|fft(ptseries)|` (unnormalized) for components `0..round(N/2)-1`. The signal at component k is a red circle; the noise
     components `round(2L/3)..L` are green circles (L = number of components shown). Title `"Stimulus (red): %f Noise (Mean of green): %f CNR: %f"`,
     where CNR = signal / mean(noise). Note that this CNR differs from co.
- Related companion plot: `Plots > Mean Fourier Amp` (Plot/plotMeanFourierAmp.m). ROI-mean |FFT|/(N/2), with the noise band = the top third and the signal at ncycles+1.
  The menu calls it with detrend 'Linear'.

## 8. Python port checklist (v1)
- `corAnal(view, params=None, just_get_params=False, default_params=False)`. The Qt GUI → reconcile → compute → merge → install → save mirrors §2.
- A pure function `compute_coranal(ts[T,V], ncycles, detrend, spatialnorm, trig) -> co, amp, ph, pts`, exactly as in §3, with float64 math except co.
  Include `remove_baseline`. Unit-test it against the example corAnal.mat (slice 27 of scan 1 reproduced to ≤3e-8).
- Slice-wise I/O over a memmapped NIfTI/Analyze file. Process slices in chunks and report progress (the MATLAB waitbar is per slice).
  Optionally vectorize the whole volume when it fits in memory (one 168×204×54×160 float64 slab ≈ 2.4 GB, so stay slice- or chunk-wise).
- Overlays: install them in the order co, amp, ph with the default display values in §2 and §4. The interrogator is `corAnalPlot`.
- Reading and writing corAnal.mat must round-trip with MATLAB (scipy `savemat` v5, struct arrays with object cells; field names as listed).
  For files > 2 GB, MATLAB writes v7.3/HDF5, so read those with h5py.
- Complex interpolation for amp/ph, and complex depth-averaging, in the renderer.
- Fix (or at least flag) the `trigonometricFunction` merge omission and the default recompute=0/ncycles=0.
