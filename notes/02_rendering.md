# 02 — How mrLoadRet renders the display (engineering notes for a GPU re-implementation)

Source studied: `~/proj/mrTools` (read-only). Paths below are relative to `mrTools/mrLoadRet/` unless stated
otherwise. `file:N` = line N. Example data: the example session (a retinotopy session).

Conventions used in these notes
- **base coords** are 1-based voxel indices `[i j k]` into `base.data` (MATLAB array order, dim1 = row).
- **scan coords** are 1-based voxel indices into the overlay/scan array.
- **image** is the 2D array that MATLAB draws (`image(img)`): `img(r,c,:)`. On screen, row r goes **down**
  and column c goes **right** (MATLAB `image` default `YDir='reverse'`).
- Prefs are read with `mrGetPref`. If the user never set one, the default is the **first** entry of the
  list (`mrUtilities/MatlabUtilities/mrGetPref.m:54-73`, `:136-147`). The defaults that matter here:
  `interpMethod='nearest'`, `colorBlending='Additive'`, `corticalDepthBins=11`,
  `multiSliceProjectionMethod='Average'`, `overlayRangeBehaviour='Classic'`, `baseNaNsColor='Black'`,
  `roiCorticalDepthDisplayRatio=0.5`, `roiContourWidth=1`, `baseCacheSize=overlayCacheSize=50`,
  `roiCacheSize=100`, `defaultPrecision='double'`, `selectedROIColor='yellow'` (the first entry of
  `color2RGB`'s list. It falls back to white only if the pref is empty).

---------------------------------------------------------------------------------------------------

## 0. Overview of the call graph

```
refreshMLRDisplay(viewNum)                       GUI/refreshMLRDisplay.m:1
 ├─ if volume && baseMultiAxis>0: dispBase() x3 (one per sliceIndex) + 3D texture planes   :61-147
 ├─ else dispBase(gui.axis, ...)                                                            :152
 │    ├─ base = baseCache lookup | getBaseSlice() + rescale2rgb()                           :248-296
 │    ├─ curSliceBaseCoords = mean over selected depth bins                                  :299-308
 │    ├─ overlays = overlayCache lookup | computeOverlay() + addBaseOverlays()               :315-327
 │    │     └─ maskOverlay() → getOverlayBox() → interp3 / corAnalInterp                     GUI/maskOverlay.m
 │    ├─ blend (Alpha blend | Additive | Contours) + gyrus/sulcus boundary                   :331-392
 │    ├─ displayColorbar()                                                                   :418, :563
 │    ├─ draw: image() (vol/flat), surf-texture (multiAxis), patch() (surface)              :439-535
 │    ├─ displayROIs()                                                                       :542, :733
 │    └─ displaySurfaceOnVolume() (surface∩slice contours, volumes only)                    :550, :1013
 ├─ mlrSetRotate3d on/off (surface or 3D)                                                   :157-164
 ├─ other bases with baseMultiDisplay (surfaces drawn into same 3D axis)                     :172-181
 └─ drawnow
```

Every refresh calls `cla(gui.axis)` and **re-creates every graphics object**: the image, each ROI line and
the surface patch (`:56`). Nothing persists between refreshes except the three caches.

---------------------------------------------------------------------------------------------------

## 1. The single-axis pipeline, step by step

### 1.1 Which slice, which orientation (`dispBase` `:213-241`)
- `slice = viewGet(v,'curSlice')` = `base.curCoords(baseSliceIndex)` (`View/viewGet.m:1751-1760`).
- `rotate = viewGet(v,'rotate')` gives `base.rotate` for baseType ≤ 1, and 0 for surfaces
  (`viewGet.m:1719-1732`). In multiAxis mode `rotate` is forced to 0 (`:238-240`).
- `sliceIndex = viewGet(v,'baseSliceIndex')` (`viewGet.m:2290-2316`):
  - surface → 1, flat → 3.
  - volume → `argmax(permutationMatrix * e_sliceOrientation)`, where sliceOrientation 1/2/3 =
    sagittal/coronal/axial (radio buttons).
- **Volumes are reoriented to LPI at load time**: `File/loadAnat.m:150-169` calls
  `mlrImageOrient('LPI',vol,hdr)`, sets `permutationMatrix = eye(3)`, and makes the default
  `base.rotate = 90` and `curCoords = ceil(dims/2)`. So for any NIfTI volume, sliceIndex == sliceOrientation
  (sag = dim1, cor = dim2, axial = dim3). The `.mat` sidecar's old permutationMatrix is ignored for type 0.
  Flats and surfaces keep `getPermutationMatrix(hdr)` (`loadAnat.m:170-175`).

### 1.2 Base slice extraction — `GUI/getBaseSlice.m`
Outputs `baseIm` (2D), `baseCoords` (rows × cols × 3 × nDepths) and `baseCoordsHomogeneous`
(4 × nPix × nDepths). Pixel p = linear index in column-major order of the image.

**Volume (type 0)**, `getBaseSlice.m:27-42,84-91`:

| sliceIndex | image rows | image cols | coords |
|---|---|---|---|
| 1 | dim2 (y) | dim3 (z) | x = slice |
| 2 | dim1 (x) | dim3 (z) | y = slice |
| 3 | dim1 (x) | dim2 (y) | z = slice |

`baseIm = squeeze(baseData(...))`: a direct index with no interpolation. `sliceNum` is clamped to the dim
(`:30,35,39`).

**Rotation** (`:55-68`, `:92-97`) uses `mrImRotate` (`mrUtilities/ImageProcessing/mrImRotate.m`):
- The coordinate maps x,y,z are rotated with **nearest** (so ROI pixels always map to real voxels).
- The image is rotated with **bilinear**. A mask = bilinear-rotated `ones`, and `baseIm(mask==0)=NaN`.
  Border pixels with a fractional mask keep a value blended with the 0 padding. This only happens for
  angles that are not multiples of 90.
- `cropType = 'loose'` for volumes (the output grows to the bounding box of the rotated image) and
  `'crop'` for flats (same size as the input).
- mrImRotate algorithm (`mrImRotate.m:24-58`): for 'loose', pad by `margin = ceil((max(sz)*√2 − sz)/2)` with
  extrapVal 0. Then form the inverse map about the centre `c = (n+1)/2`:
  `x2 = cosθ(x1−x0) − sinθ(y1−y0) + x0`, `y2 = sinθ(x1−x0) + cosθ(y1−y0) + y0`.
  'loose' then drops rows/cols whose source falls entirely outside `[0.5, n+0.5]`. Finally
  `interp2(x1,y1,A,x2,y2,method,0)`.
- Verified numerically (python port of mrImRotate): **rotate=90 on a 176×256 slice equals
  `np.rot90(A, 1)` exactly** (shape 256×176, no fractional mask pixels). Arbitrary angles (e.g. the flat's
  73.26°) produce fractional-mask border pixels. The default volume rotate of 90 is therefore a pure
  transpose+flip: `B[i,j] = A[j, ncols−1−i]` (0-based).

**Flat (type 1)**, `getBaseSlice.m:47-52`. `baseCoordMap = viewGet(v,'baseCoordMap',b)`
(`viewGet.m:1584-1610`) **recomputes** `coords` whenever `coordMap.corticalDepths ≠ 0:1/(bins−1):1`:
```
coords(:,:,1,:,d) = innerCoords + depth_d * (outerCoords − innerCoords),  depth_d = (d−1)/(bins−1)
```
So base coords are a 361×361×3×11 stack (example flat). They are fractional (non-integer) base-volume
coordinates. Pixels **outside the flat have coords = 0** (not NaN). The example flat has 85680 zero entries.
`baseIm` = `baseData(:,:,1)` = flat curvature, NaN outside the flat (28560 NaN pixels in the example).
Flats are rotated with 'crop' (example `base.rotate = 73.2558`).

**Surface (type 2)**: `sliceIndex = 1`, `slice = 1`. `coordMap.coords` has size 1 × nVtx × 1 × 3 and is
recomputed for 11 depths the same way, using `innerCoords`/`outerCoords` (WM and **GM** in base space). The
"image" is 1 × nVtx. `baseIm = squeeze(baseData(1,:,:))` is the per-vertex curvature (1 × 140663 in the
example; the `.img` is padded with NaN past nVtx).

### 1.3 Base intensity → RGB (`refreshMLRDisplay.m:254-290`, `rescale2rgb.m`)
```
cmap = gray(256); clip = base.clip; gamma = base.gamma
v  = min(max(im, clip0), clip1)
idx = round((256−1) * ((v−clip0)/(clip1−clip0))^gamma) + 1      # 1..256
idx = min(256, max(idx, 1))      # NaN → max(NaN,1)=1 → black (MATLAB max ignores NaN)
RGB = cmap(idx,:)
if clip1 == clip0: RGB = clip1 (constant, NOT a colormap lookup)   rescale2rgb.m:52-53
```
`gray(256)` = `linspace(0,1,256)` in each channel. Quantization to 256 levels happens before display.
To be pixel-exact, a shader must reproduce `round()` (half away from zero) on the 0..255 index.

NaN handling:
- **Volume / surface** (`:283-287`): NaN pixels get `backgroundColor`, where `baseNaNsColor` = black
  [0 0 0], white [1 1 1], or 'transparent' = the figure colour (note the `lower()` at `:259`).
- **Flat** (`:271-282`): a soft edge.
  ```
  a = isnan(im)                              # 1 outside flat
  a = conv2(a, ones(4,4), 'same')            # dilate NaN region (even kernel → off-centre by ½ px)
  a = conv2(1 − (a>0), G, 'same')            # G = 7×7 Gaussian, FWHM 3 → σ = 3/2.35482, normalised
  RGB = RGB.*a + (1−a).*bg ; clamp [0,1]
  ```
  `conv2 'same'` zero-pads, so the **image border also fades** to the background. `gaussianKernel2D`:
  `:1219-1228` (`w=ceil(FWHM)=3` → 7×7, centre (4,4)).
  The flat also computes `gyrusSulcusBoundary = edge(im>0.5) & edge(im<0.5)` (Image Processing Toolbox
  `edge`, default Sobel). It assumes curvature is in [0,1] with 0.5 at the fold. (The example flat `.img`
  holds raw values 0.0625–0.1875, so check the value range after loading before relying on this threshold.)
- The base result is cached (§1.8).

### 1.4 Cortical depth selection (`:299-308`)
```
depths = 0:1/(bins−1):1                           # bins = mrGetPref('corticalDepthBins') = 11
sel    = depths >= depthMin−eps & depths <= depthMax+eps
curSliceBaseCoords = mean(base.coords(:,:,:,sel), 4)     # used for mouse + ROI drawing
```
`corticalDepth` = `sort(base.curCorticalDepth)` = [min max] (`viewGet.m:1795-1803`). viewSet snaps both
values to the bin grid: `round(val*(bins−1))/(bins−1)` (`View/viewSet.m:1022-1048`).

### 1.5 Overlay resampling to the image (`computeOverlay.m`, `maskOverlay.m`)
Entry: `computeOverlay(v, base2scan, base.coordsHomogeneous, base.dims, [], baseNum)` (`:318-320`).

**Transform.** `base2scan = inv(scan2mag) * base2mag` (`viewGet.m:2040-2139`). Here
`base2mag = baseSform * shiftOriginXform` and `scan2mag = scanSform * shiftOriginXform`.
`shiftOriginXform` = translation by −1 (`View/shiftOriginXform.m`), so the matrix maps **1-based base
indices → 1-based scan indices**. Talairach and qform fallbacks are in the same viewGet case.

**Which overlays are fetched** (`computeOverlay.m:33-65`):
- `curOverlays` = the selected overlays (GLM_v2 makes the overlay list multi-select). Each one's
  `alphaOverlay` is appended (0 if none).
- If corAnal (`overlayInterpFunction=='corAnalInterp'`) **and** multiple depths **and** projection ==
  'Average', the amp↔ph partner of each overlay is also appended (amp=n → ph=n+1; ph=n → amp=n−1).
- In `maskOverlay` (`maskOverlay.m:292-297`): if `clipAcrossOverlays` is set, **all** overlays in the
  analysis are interpolated (they are all needed for the mask).

**Sampling** (`getOverlayBox`, `maskOverlay.m:380-482`):
1. Keep the depth bins in range (`:405-413`).
2. `overlayCoords = (base2scan * baseCoordsHomogeneous)'` (`:414`). There is no rounding of the matrix here.
   (`getNewSpaceOverlay` rounds the matrix to 1e-7, but that path is used only for export.)
3. If `interpMethod == 'nearest'`: `round()` the coords, then `unique` rows. Only the unique voxels are
   interpolated and then scattered back (`:427-430`, `:470-472`). This is a speed trick with an identical
   result.
4. `interp3(data, c(:,2), c(:,1), c(:,3), method, NaN)` (`:456-458`). Note the X/Y swap: this means
   `data(c1,c2,c3)`. A 2D overlay uses interp2 (`:444-453`). Anything outside `[1, dim]` per axis gives
   **NaN** (extrapVal = NaN, `maskOverlay.m:306-308`). For linear, any NaN neighbour with non-zero weight
   propagates NaN.
5. **corAnal** (`corAnalInterp`, `:488-563`): amp and ph are interpolated as the complex number
   `amp·e^{i·ph}`. The amp overlay returns `abs`. The ph overlay returns `angle` wrapped to `[0, 2π)`. With
   'nearest' this only re-wraps the phase. With 'linear' it is a vector average (real and imag parts
   interpolated separately).
6. Reshape to `[rows cols nDepths nOverlays]`. `overlayCoords` is averaged over depth (`:477-480`).

**Clip mask** (`maskOverlay.m:341-373`). Computed on the *resampled* values, per overlay. `clip` =
`overlays(n).clip`. Bounds are inclusive:
```
if clip1 > clip0:  m = (v>=clip0 & v<=clip1) | isnan(v)
if clip1 < clip0:  m = (v>=clip0 | v<=clip1) | isnan(v)      # wrap-around (e.g. phase)
if clip1 == clip0: m = isnan(v)                               # everything masked
(an overlay that is all-NaN in this box keeps m = true: no constraint)
if clipAcrossOverlays: m_all = AND over all overlays of the analysis; every overlay gets m_all
finally: m(isnan(own value)) = false
```
Because the mask is evaluated per refresh box, "all-NaN overlay = no constraint" is decided **per slice**.

**Depth projection** (`computeOverlay.m:78-139`), when nDepths > 1:
- masks: `any(mask, depth)`. A pixel is shown if it passes the clip at **any** depth.
- 'Average': `nanmean` over depth (NaN-ignoring). For corAnal, amp/ph are first recombined into complex
  values with their partner, averaged, then `abs`/`angle` (wrapped to [0,2π)) (`:86-114`).
- 'Maximum Intensity Projection': signed `max` over depth. The alpha-overlay value is taken from the argmax
  depth (`:118-134`).

### 1.6 Overlay colour and alpha (`computeOverlay.m:141-250`)
For each displayed overlay `i`:

**colorRange** by `colormapType` (`overlayCtype`, default 'normal'; `viewGet.m:3831-3866`):

| ctype | colorRange |
|---|---|
| normal + Classic (default) | `overlay.range` (the slider range, **not** clip) `:199-201` |
| normal + New | `overlay.colorRange`, else `range` (`viewGet.m:3900-3934`) |
| setRangeToMax | `[max(clip0, min(v_masked)), min(max(v_masked), clip1)]` over **this image's** masked pixels `:205-211` |
| setRangeToMaxAroundZero | `±max(|v_masked|)` `:212-221` |
| setRangeToMaxAcrossSlices | clip ∩ [min,max] of the overlay for the scan `:222-231` (bug: indexes `colorRange(1)`/`(2)` linearly, so it is wrong for i>1) |
| setRangeToMaxAcrossSlicesAndScans | same over all scans `:232-241` |

In multiAxis mode, setRangeToMax is promoted to AcrossSlices (`:194-196`).

**RGB**: `rescale2rgb(v, cmap_i, colorRange_i)` with gamma 1 (`:243`).
`idx = round((N−1)(clamp(v)−r0)/(r1−r0))+1`, where N = colormap length (256 for every built-in map:
`viewSet overlaycmap` evaluates `name(256)`, `viewSet.m:1816-1828`). Values outside colorRange saturate.
NaN maps to idx 1, but its alpha is 0.

**alpha map**:
- `alpha` = `overlays(curOverlays(1)).alpha` (fetched once at `:156-158`; `ieNotDefined('alpha')` is true
  only on the first iteration, so **every overlay uses overlay 1's alpha**). The alpha slider sets the same
  value on all selected overlays (`viewSet.m:1938-1954`), so this rarely shows.
- No alpha overlay: `A_i = alpha · mask_i` (0 or alpha) (`:159-160`).
- With alpha overlay `j` (`:161-187`):
  ```
  r = overlays(j).range            # NB: range, not clip/colorRange (the setRangeToMax branch calls `clip`: mrTools' clip.m returns 1 and 2, so the range is [1 2]; behind MATLAB's built-in clip it errors)
  a = (V_j − r0)/(r1 − r0)
  e = alphaOverlayExponent_i;  if e<0: a = 1 − a, e = −e
  a = alpha · a.^e ; a(NaN)=0 ; a = min(a, alpha) ; a = max(a, 0)
  A_i = a · mask_i · mask_j         # mask_j = alpha overlay's own clip mask
  ```
  (A negative `a` with a fractional `e` becomes complex in MATLAB, and the comparisons then use the real
  part. Clamp `a` to ≥0 before `pow` and accept the tiny difference.)
- `alphaMaps` is replicated to 3 channels.

`addBaseOverlays.m` then appends any `base.overlay` (a constant RGB or an X×Y×3 image) as an extra layer
with `baseOverlayAlpha`. It also sets `overlays.cmap = []` (`:343-344`), which **hides the colorbar** even
when real overlays exist. This is used by the mlrAnatomy plugin for multi-base pseudo-colour.

### 1.7 Blending (`refreshMLRDisplay.m:331-392`)
The method is `mrGetPref('colorBlending')`, default **'Additive'**. (`viewGet 'colorblending'` reads a GUI
popup, `viewGet.m:4376`, but refreshMLRDisplay does not use it.) Layer order = order of `curOverlays`
(ascending overlay index, since listbox values are sorted), then base overlays.

- **Alpha blend** (`:334-340`): standard non-commutative "over", bottom→top:
  `img = base; for i: img = A_i·C_i + (1−A_i)·img`.
- **Additive** (`:342-354`) is commutative. Closed form, verified algebraically from the loop:
  ```
  P_i = A_i·C_i                         (premultiplied)
  img = 1 − Π_i (1 − P_i)               ("screen" of premultiplied colours, per channel)
  A   = 1 − Π_i (1 − A_i)
  out = img + (1 − A)·base
  ```
  For one overlay this equals alpha blend. The output is always ≤ 1.
- **Contours** (`:356-373`, `:451-460`): overlay 1 is alpha-blended (or only the base if there is one
  overlay). The next overlay is drawn with MATLAB `contour` at 9 evenly spaced levels across its
  colorRange, coloured through its cmap (`caxis = colorRange`), masked where its alpha == 0. Max 2 overlays.
- **Gyrus/sulcus boundary** (GLM_v2 checkbox, flats only, `:375-380`): boundary pixels are forced to black
  **after** blending.
- No overlays: `img = base.RGB`, colorbar = gray with base clip.

### 1.8 Caches (`mrCache.m`, `viewGet.m:2777-2990`, `viewSet.m:2329-2404`)
LRU string-keyed caches, one set per view (`MLR.caches{viewNum}`). `'add'` evicts the least recently
accessed entry.

| cache | size | key (sprintf) | value |
|---|---|---|---|
| baseCache | 50 | `baseName_slice_sliceIndex_rotate_clip0_clip1_gamma[_bins if curBase is flat/surf]_baseNaNsColor` (`:2828-2874`) | `base` struct: im, coords (all depth bins), coordsHomogeneous, dims, cmap, clip, RGB, gyrusSulcusBoundary |
| overlayCache | 50 | `scan_baseName_slice_sliceIndex_analysis_curOverlay_[all clips]_[ranges]_[colorRanges]_rotate_alpha_[corticalDepth]_clipAcross_projMethod_baseOverlayAlpha_baseOverlay_alphaOverlay_[exponents]_sum(cmap)` (`:2884-2977`) | `overlays` struct: overlayIm, RGB, alphaMaps, cmap, colorRange, coords |
| ROICache | 100 | `matchingBaseName_rotate_{roiName_nCoords}` (the first base with the same baseXform and voxel size, so all flats of one volume share it) (`:2777-2818`) | roiBaseCoords, plus per `baseName[depth]` per sliceIndex {x,y,s} image coords, plus `lines` |
| baseCache (surface∩volume contours) | — | baseCacheID with a 5th arg (surface name; no clip/gamma) | contoursWM/GM |

Observations:
- **Changing clip, alpha, range, colormap or depth invalidates the overlay cache and forces full
  re-interpolation.** This is the biggest waste (§7).
- The overlay key omits `interpMethod`, so changing the pref shows stale overlays until the cache is cleared.
  Alt-key + refresh dumps all caches (`:45-50`).
- The base key for flats contains only the bin count, not the depth (the base holds every bin).
- Clearing: `viewSet(...,'clear',substring)` removes entries whose ID contains the substring
  (`mrCache.m` 'c').

### 1.9 Drawing the 2D image (`:439-503`)
- Single axis: `image(img)` with renderer 'painters'. MATLAB maps pixel (r,c) to the unit square centred
  at (x=c, y=r), with y down.
- Aspect: volumes use `daspect([aspectRatio 1])` from the in-plane voxel sizes, adjusted for rotation
  (`:485-500`; with rotation by θ, `aspect = max(|max(m·[vx 0], m·[0 vy])|, |m·[vx 0] − m·[0 vy]|)`).
  Flats use `axis image` (1:1).
- Axis off, tight to the image (the image fills the axes; no margin logic beyond MATLAB's).

### 1.10 Colorbar (`displayColorbar`, `:563-592`)
- Rows = overlays. Each row is `cmap_i` rendered as 256 pixels (`rescale2rgb(1:256, cmap, [1 256])` =
  identity lookup).
- One overlay: 5 x-ticks at `linspace(0.5, 256.5, 5)` labelled `num2str(linspace(r0, r1, 5)', 3)`
  (3 significant digits).
- Several overlays: y-ticks per row labelled with `colorRange(:,1)` on the left. GLM_v2 adds a 1-pixel-wide
  right axis `colorbarRightBorder` (`Plugin/GLM_v2/GLM_v2Plugin.m:210-211`) labelled with
  `flipud(colorRange(:,2))`.
- The base-only colorbar ignores gamma. `cmap = []` hides it.

---------------------------------------------------------------------------------------------------

## 2. Surface display (baseType 2)

**Geometry** (`viewGet 'baseSurface'`, `viewGet.m:1611-1652`):
```
vtcs = innerVtcs + mean(corticalDepth) * (outerVtcs − innerVtcs)
display vertex = [vtcs(:,2) vtcs(:,1) vtcs(:,3)]     # x/y swapped → plot X = base dim2, plot Y = base dim1
tris = coordMap.tris (1-based)
```
**Gotcha (verified on the example)**: `innerVtcs == innerCoords` (WM), but **`outerVtcs` is the
*display* outer surface, which here is the inflated surface** (`outerSurfaceFileName = *_left_Inf.off`;
the mean |outerVtcs − innerVtcs| is 53.7 mm, while |outerCoords − innerCoords| is 2.7 mm). So the
cortical-depth slider **morphs the drawn mesh** from WM (depth 0) toward the inflated surface (depth 1). At
the default 0.5 the mesh is halfway. In contrast, overlay sampling uses `innerCoords`/`outerCoords`
(WM↔GM) per depth bin (`coordMap.coords`). Keep these two separate.

When a surface is drawn as an extra base on another base (multiDisplay), its anatomical coordinates
(`baseSurfaceCoords`, `viewGet.m:1653-1697`) are mapped by `swapXY·inv(base2base)·swapXY`
(`refreshMLRDisplay.m:598-625`).

**Colour**: `img` (1 × nVtx × 3, already blended exactly as in §1.7 with base = curvature through gray(256)
with `base.clip` (example [−1.5 1.5]) and `base.gamma`) → `squeeze` → nVtx × 3 → `patch(...,
'FaceVertexCData', rgb, 'FaceColor','interp', 'EdgeColor','none', 'FaceAlpha', baseAlpha)` (`:515`). That
is per-vertex truecolour with linear (Gouraud) colour interpolation across faces. The overlay is
resampled **per vertex** (nearest by default), so a face whose vertices differ shows a colour gradient.

**Lighting**: none. refreshMLRDisplay creates no light objects, so the patch renders **unlit** (pure
interpolated vertex colours). Lights only appear in GLM_v2's separate 3D viewer
(`Plugin/GLM_v2/renderIn3D.m:564,601-603`, phong + 2 camlights).

**Camera** (`:518-534`, `GUI/setMLRViewAngle.m`):
- `XDir='reverse'`, `YDir/ZDir='normal'`; `camtarget = mean(vtcs)`; `camva(9)` (view angle 9°; axes
  Projection is MATLAB's default **orthographic**, so camva acts as zoom); `axis image`.
- `view(az = 360 − surfaceRotate, el = −tilt)`. If `rem(tilt,180) ∈ {±90}`, tilt −= 0.1. `camup = [0 0 −1]`
  if `cos(tilt) < 0`, else `[0 0 1]`. Example: surfaceRotate 215, tilt 23.
- Rotate/tilt slider callbacks for surfaces call only `setMLRViewAngle` (no refresh)
  (`GUI/mrLoadRetGUI.m:517-544, 678-705`). Free mouse rotation uses MATLAB `rotate3d`.
  `mlrSetRotate3d.m:265-285` converts the camera back to slider values:
  `tilt = el<0 ? −el : 360−el`, `rot = az<0 ? −az : 360−az`.
- `viewSet 'rotate'` writes `surfaceRotate` for surfaces and 3D views, and `rotate` for flats and
  single-axis volumes (`viewSet.m:963-982`).

**ROIs on surfaces**: see §4.

---------------------------------------------------------------------------------------------------

## 3. Multi-axis / 3D views (volumes only; `baseMultiAxis` 0=axisSingle, 1=axisMulti, 2=axis3D)

Layout (`GUI/mlrGuiSet.m:376-440`): the anatomy area is split into 2×2. sliceAxis(2) is top-left
(coronal, sliceIndex 2), sliceAxis(1) is top-right (sagittal), sliceAxis(3) is bottom-left (axial), and the
main `gui.axis` (3D) is bottom-right. axis3D shows only the main axis (full size).

- `refreshMLRDisplay.m:75-84`: dispBase is called for sliceIndex 1..3 with `slice = curCoords(i)` and
  rotate 0. In axis3D mode it is called with `hAxis=[]`, which only computes images and ROI lines.
- Each 2D slice axis is drawn as a texture on a flat `surf` (`:473-481`), then `view(−90,90)` and
  `YDir reverse`. Net effect: **screen right = image row (first in-plane dim), screen up = image column
  (second in-plane dim)**. This is the same orientation as single-axis with the default rotate=90
  (`rot90(A,1)`), so the two modes agree.
- The 3D panel (`:94-146`) has three textured planes at `curCoords`, in a world frame
  **X = base dim2, Y = base dim1, Z = dim3** (the same swap as surfaces), with CData =
  `permute(img,[2 1 3])`. ROI lines are drawn on each plane. `XDir reverse`, `camva 9`,
  `daspect(1./voxelSize)`, `camtarget = dims([2 1 3])/2`, `setMLRViewAngle` (surfaceRotate/tilt).
- Clicking in a slice axis (`mrLoadRetGUI.m:124-142`) sets `curCoords` from the mouse (§5) and refreshes.
- With multiAxis/3D, surfaces whose `baseMultiDisplay` flag is set are drawn into the same 3D axis
  (`:172-181`).
- **Surface∩slice contours** (`displaySurfaceOnVolume`, `:1013-1088`, `computeIntersection` `:1093-1217`):
  for each surface base with `multiDisplayContours`, transform inner/outer coords into the current base
  (`base2base`). Take triangles that have a vertex in-plane and straddle `slice` (strict `>`). Intersect
  their two crossing edges linearly. Apply the rotation (multiples of 90 only). Chain the segments into
  polylines. Colours: WM `[.9 .4 .9]`, GM `[.4 .7 .9]`. (Bug at `:1073`: the GM draw is gated on
  `contoursWM`.) Cached in baseCache with the surface name.

---------------------------------------------------------------------------------------------------

## 4. ROIs

### 4.1 Which ROIs are drawn and in what colour (`displayROIs`, `:733-1008`)
- `showROIs` ∈ {all, all perimeter, selected, selected perimeter, group, group perimeter, hide}.
  `visibleROIs` (`viewGet.m:2326-2346`): all → `1:n` with the selected ROI moved last (drawn on top);
  selected → curROI (a vector under GLM_v2 multi-select); group → ROIs whose names are in `view.roiGroup`.
  GLM_v2 exposes these as a popup (`GLM_v2Plugin.m:141-161, 408-428`).
- Colour: `roi.color` (name → RGB via `color2RGB`). The selected ROI uses `selectedROIColor` unless that is
  'none' (`:784-801`). With **several** selected ROIs, `r == selectedROI` (a vector compare inside `if`) is
  false, so no highlight colour is applied.
- Labels (`labelROIs`): text at `median` of the line x / y, white text on a black box, edge in ROI colour,
  fontsize 10, centred (`:987-1004`). Not drawn on surfaces.

### 4.2 ROI coords → image pixels (`getROIBaseCoords` `:630-643`, `getROIImageCoords` `:650-727`)
1. `roiBaseCoords = round(xformROIcoords(roi.coords, inv(base2roi), roiVoxelSize, baseVoxelSize))`.
   `xformROIcoords` (`ROI/xformROIcoords.m`): for an identity xform with equal voxel sizes, round + unique.
   Otherwise it supersamples each ROI voxel on an odd grid of `≥4×(in/out size)` per axis, accumulates
   partial volume in output voxels, and keeps the top `round(N_in·vol_in/vol_out)` voxels (volume
   preserving). Cached per ROI/base/rotate.
2. Volume: match on the two in-plane coordinates via linear index (`ismember`). `s` = through-plane coord.
   Then keep only `s == slice` (`:881-883`). The x,y are cached for all slices at once.
3. Flat/surface: round the base coords of every image pixel at each selected depth and match them against
   the ROI voxels. A pixel is in the ROI if it matches in **≥ roiCorticalDepthDisplayRatio (0.5) × nDepths**
   of the selected depth bins (`:686-719`). The cache field is `baseName` + `sprintf('%0.1g', depth)`.
4. `[x,y] = ind2sub(imageDims, idx)`: x = image row, y = image column.

### 4.3 Perimeter / voxel-outline drawing (`:898-977`)
Done without loops. Every ROI pixel contributes 4 unit edges in a (rows+1)×(cols+1) edge lattice:
- Horizontal edges (on screen) at row boundaries x−½ and x+½, spanning column y:
  `vlines = sort(sub2ind(fliplr(dims)+1, [y y], [x x+1]))`.
- Vertical edges at column boundaries: `hlines = sort(sub2ind(dims+1, [x x], [y y+1]))`.
- An edge shared by two ROI pixels appears twice. **'all' / 'selected' / 'group'** (non-perimeter) keep
  one copy, so the outline of **every voxel** is drawn (a grid, not a fill). **'perimeter'** modes drop both
  copies, leaving only the boundary.
- Consecutive collinear edges are merged into runs (`diff ~= 1`). Each run becomes one segment:
  `lines.x = [vty−.5, hly−.5; vby+.5, hry−.5]`, `lines.y = [vtx−.5, hlx−.5; vbx−.5, hrx+.5]`
  (x = column, y = row in axes units). Drawn with `line(..., 'LineWidth', roiContourWidth)`.
- GPU: draw the same edge list as GL_LINES (one VBO per ROI per slice), or rasterise the ROI mask as a
  texture and outline it in a shader (edge where mask(p) ≠ mask(neighbour)). The line approach is easier to
  make pixel-faithful to MATLAB.

### 4.4 Surfaces (`:842-879`)
Per ROI: vertex list y (from 4.2, step 3), a colour array nVtx × 3 that is NaN except the ROI vertices, and a
**second patch on the same mesh** with `FaceAlpha 0.4`, `FaceColor interp`. NaN vertex colours make the
faces touching non-ROI vertices drop out (MATLAB does not draw faces with NaN CData). A face is drawn only if
all 3 vertices are in the ROI. The perimeter code for surfaces is disabled (`if 0`, `:844`). Coplanar
patches rely on MATLAB draw order; on GPU, use a per-vertex ROI attribute in the main surface shader instead
of a second mesh (no z-fighting).

### 4.5 Drawing ROIs (`ROI/drawROI.m`)
All 2D modes convert **image pixels → base coords** through `cursliceBaseCoords` (the depth-averaged coords
for flats, §1.4; rotated with nearest), then call `modifyROI(v, coords, base2roi, baseVoxelSize, sgn)`
(`:345-347`). modifyROI → `xformROIcoords(coords, base2roi, baseVoxSize, roiVoxSize)` (supersampling and
rounding) → union (sgn>0), setdiff (sgn==0) or replace (`ROI/modifyROI.m:26-49`).
- **rectangle** (`:237-265`): `ginput(2)`, rounded and flipped to (row,col). Rejected unless fully inside
  the image. All pixels in the inclusive box.
- **polygon** (`:267-301`): `roipoly` (the pref `roiPolygonMethod` picks getpts / roipoly /
  getptsNoDoubleClick). Pixel included if its centre is inside (MATLAB poly2mask rule).
- **line** (`:303-327`, `ROI/findLinePoints.m`): along each segment, step 1 along the major axis and
  `round` the minor axis. Then `sub2ind(size, round(y), round(x))`.
- **single voxels** (GLM_v2 menus, `:73-114`): click to toggle pixels; Alt/Cmd or right-click ends.
- **contiguous** (`:116-235`): build the scan-space mask (overlay clip mask AND alpha-overlay mask, any over
  overlays) with `maskOverlay` (no box). If the base ≠ scan space or the base is a flat, resample it to the
  base with `getBaseSpaceOverlay(...,'nearest')`. Then 6-connected components (`bwconncomp` or
  `i4block_components`), and take the component under the click (flat: clicked pixel at depth
  `round(mean(ceil(depth*nBins)))`), or all components if Alt/Cmd is held.
- **surface** (polygon only, `ROI/drawSurfaceROI.m`): click boundary vertices, then control-click inside.
  Geodesic paths between successive key vertices (`mlrGetPathBetween`, Dijkstra) give the edge. Flood-fill
  over triangle adjacency from the inside vertex, stopping at the edge. The ROI coords are the union of
  `coordMap.coords` of those vertices **at every depth bin within [minDepth maxDepth]** (unique rows).
- For flats, 2D drawing adds **only the depth-averaged position** (one voxel per pixel).
  `convertROICorticalDepth` is the tool to extend across depths. Pixels outside the flat carry coords
  (0,0,0); filter them in the port.

---------------------------------------------------------------------------------------------------

## 5. Mouse → coordinates, status display, interrogators

### 5.1 `GUI/mlrGetMouseCoords.m`
Returns `coords.base`, `coords.scan`, `coords.tal`, and `coords.inAxis` (−1 none, 0 main, 1..3 slice axis).
- **Single 2D (vol/flat)** (`:85-101`): `c = round(CurrentPoint(1,1))` (axes x = image column),
  `r = round(CurrentPoint(1,2))` (image row). If inside the image:
  `base = cursliceBaseCoords(r, c, :)`, **not rounded** (fractional for multi-depth flats).
- **Multi-axis** (`:47-84`): per slice axis, `mouseX = round(x)`, `mouseY = round(y)`, in-bounds test
  against xLim/yLim, then:
  axis1 (sag): base = [curX, mouseY, mouseX]; axis2 (cor): [mouseY, curY, mouseX];
  axis3 (axial): [mouseY, mouseX, curZ]. The 3D axis itself is not pickable.
- **Surface** (`:102-137`): on new MATLAB, clicking the patch triggers `mrInterrogatorSurfaceCallback`
  (`mrInterrogator.m:556-585`). It takes `e.IntersectionPoint`, finds the **nearest display vertex**
  (Euclidean in display coords), and stores it in the patch UserData. `select3d` reads it back
  (`mrUtilities/ImageProcessing/select3d.m:64`). Then
  `base = round(coordMap.coords(1, vtx, 1, :, max(1, ceil(mean(depth)·nBins))))`. **There is no hover on
  surfaces** (MATLAB gives no motion picking).
- Then `tal = round(base2tal·[base 1])` if a Talairach xform exists.
  `scan = round(base2scan·[base 1])`, set to empty if outside `[1, scanDims]`.

### 5.2 Status display (mrInterrogator text boxes, `GUI/mrInterrogator.m:123-173, 395-404`)
Only active when the interrogator is on. Bottom-left uicontrols:
- `Scan [%i %i %i]` = rounded scan coords.
- `Base [%0.4g %0.4g %0.4g]`.
- `Talairach [%0.4g ...]` if a Talairach xform exists. Otherwise `Magnet [%0.1f ...]` =
  `baseQform·shiftOriginXform·[base 1]` (the *original* qform).
- `Overlay <name>: [%f]` = `viewGet 'overlayDataVal'` = the **raw scan voxel value** of the current overlay
  at the rounded scan coords (`viewGet.m:3541-3553`). This is not the interpolated/displayed value.
- The pointer becomes a full crosshair when scan coords are valid. Without the interrogator, the main GUI
  motion handler only changes the pointer in multiAxis mode (`mrLoadRetGUI.m:107-119`).

### 5.3 Interrogator call (`mrInterrogator.m:211-266`)
On mouse-down with valid scan coords:
```
feval(interrogatorName, view, overlayNum, scanNum, x, y, z, roi)
```
- x,y,z = rounded 1-based **scan** coords.
- overlayNum = `currentOverlay` (can be a vector with GLM_v2).
- roi = a cell array of full ROI structs whose coords, in the current base (`getROICoordinates(v, r, 0)`),
  contain `round(base)`. Only ROIs visible under the current showROIs mode are tested.

`mouseDownBaseCoords` / `mouseDownScanCoords` are stored in `MLR.interrogator{viewNum}`. The default
interrogator is per overlay (`viewGet 'interrogator'`, e.g. corAnal → `corAnalPlot`). The list = prefs
`defaultInterrogators` ∪ {timecoursePlot, makeFlat, searchForVoxel} ∪ files in `interrogatorPaths` ∪ ones
added by plugins (GLM_v2 adds `interrogatorFunctions/*`).

---------------------------------------------------------------------------------------------------

## 6. Cortical depth (core + GLM_v2)

- Core GUI: one `corticalDepthSlider`. Its callback sets min = max (`mrLoadRetGUI.m:389-412`). Slider step
  = `1/(bins−1)`. The initial value is the middle bin (`round((bins−1)/2)/(bins−1)` = 0.5).
- GLM_v2 adds `corticalMaxDepthSlider/Text` and the checkbox **"Fix Depth Range"** (`linkMinMaxDepthCheck`,
  default on) (`GLM_v2Plugin.m:79-98, 306-353`). With the link on, moving either end shifts both and keeps
  the width, rejecting moves that leave [0,1]. The controls are visible only for flats and surfaces.
- The depth range affects:
  1. which bins are sampled for overlays (§1.5), then Average / MIP (`multiSliceProjectionMethod`);
  2. `cursliceBaseCoords` (mean coords) for the mouse and 2D ROI drawing;
  3. ROI display (≥ 50% of bins);
  4. surface display geometry (`mean(depth)` morph, §2);
  5. surface vertex picking (bin at `ceil(mean·nBins)`).
- `corticalDepthBins` (pref, default 11) defines the bin grid `0:1/(bins−1):1` everywhere (base cache key,
  coordMap regeneration). Changing it regenerates `coordMap.coords` lazily.
- GLM_v2's other rendering-relevant additions:
  - multi-select overlay listbox (superimposition; the blending itself is core §1.7);
  - "Clip across overlays" checkbox → `analysis.clipAcrossOverlays`, plus a "Clipping overlays" listbox
    that chooses which overlay the min/max sliders edit (`:178-188, 356-395`);
  - multi-select ROI listbox (`:162-166, 398-406`);
  - ROI display-mode popup and label checkbox;
  - gyrus/sulcus checkbox (`:105-107, 705-710`);
  - right colorbar axis.
  GLM_v2 does **not** override refreshMLRDisplay/computeOverlay; the core reads the extra state through
  viewGet. `Plugin/Default` only adds a menu. `mlrAnatomy` adds the multi-base panel (baseMultiDisplay,
  contours, baseAlpha, baseOverlay colour and alpha, plane reslicing). `PluginAlt/*` has no rendering
  overrides.

---------------------------------------------------------------------------------------------------

## 7. Performance observations

Recomputed on every refresh (cache hit or not):
- `cla` and re-creation of every graphics object, including a new 140k-vertex `patch` for each surface and
  each surface ROI.
- Blending of base + overlays on the CPU (full image, double precision).
- ROI perimeter extraction and line objects. Depth-mean `curSliceBaseCoords`.

Recomputed on cache miss (that is, on **any** new slice, and on any clip/alpha/range/cmap/depth/scan
change for overlays):
- Base: slice extraction (cheap), rotation (mrImRotate interp2 ×4), colormap. The flat soft-edge does two
  `conv2` passes.
- Overlays: the 4×4 matrix × all pixels × depth bins, then `interp3` per overlay. With clipAcrossOverlays
  this covers **every overlay in the analysis**. Then masks, the depth projection, and the colormap.

Which of these steps can move to the GPU:

| step | where | depends on |
|---|---|---|
| base2scan · baseCoord | vertex/fragment shader (a single mat4 per base/scan pair) | xform only |
| overlay sampling (nearest/linear, NaN outside) | fragment shader on a 3D texture (R32F) of scan data | scan, overlay |
| clip mask, clipAcross (AND over overlays), NaN rules | fragment shader (uniform clip arrays) | clip |
| colorRange, rescale (round to 256), colormap | shader + 1D LUT texture (256×RGBA) per overlay | range, cmap |
| alpha, alphaOverlay (pow, clamp) | shader | alpha, exponent |
| Additive / Alpha-blend compositing | shader (closed form §1.7) | — |
| base gray + gamma + NaN colour | shader (base slice in a 2D/3D texture) | clip, gamma |
| depth-bin Average/MIP | shader loop over ≤11 coordinate textures, or precompute per-depth samples | depth range |
| setRangeToMax* | needs a reduction (min/max of masked values): do it on the CPU over the resampled slice, or with a GPU reduction pass | — |

---------------------------------------------------------------------------------------------------

## 8. Recommended GPU design sketch

**Data on the GPU**
- Volume base: a full 3D texture (R32F) of `base.data`. A slice is just a textured quad with 3D texture
  coords, so scrolling = updating one uniform (no CPU work). Rotation = a 2D transform of the quad (it must
  reproduce mrImRotate's 'loose' bounding box and bilinear-with-zero-padding for non-90° angles if
  pixel-exactness at the border matters; 90° multiples are exact transposes/flips).
- Scan overlays: a 3D texture per (scan, overlay) used for display (R32F; corAnal amp/ph stored as RG =
  re/im for linear interpolation, or raw for nearest). Upload lazily and keep an LRU cache of textures,
  replacing mrCache.
- Flat: per-depth-bin coordinate textures (RGB32F, 361×361×11 as a 2D array texture) built CPU-side once per
  base and bin count. The base curvature image and a precomputed soft-edge alpha texture (replicate the
  conv2 steps on the CPU once).
- Surface: VBOs for innerVtcs, outerVtcs (display morph `mix(inner, outer, depth)` in the vertex shader),
  per-depth-bin anatomical coords (for overlay sampling), curvature (float attribute), and the ROI
  membership bitmask attribute.

**Per-fragment (2D) / per-vertex (surface) program**
```
for each selected depth bin d:  bc_d = coords(d)     (volume: the voxel centre itself)
for each overlay i (and alpha overlay j, clip-across set k):
    sc = base2scan · [bc_d, 1]                         # 1-based
    v  = sample(scan_i, sc, nearest|linear)            # NaN if any axis outside [1,dim] (nearest: [0.5,dim+0.5))
    m  = clipmask(v, clip_i) ; ...                     # §1.5 rules, AND across overlays if clipAcross
accumulate per-depth: any(mask), nanmean / complex mean (corAnal), MIP
C_i = LUT_i[ clamp(round(255*(clamp(v,r0,r1)-r0)/(r1-r0)), 0, 255) ]
A_i = alpha * mask_i  or alphaOverlay formula
composite (Additive closed form or ordered over) with base gray(gamma, clip) / NaN colour / flat soft edge
```
- Surfaces: do the overlay sampling **per vertex** (vertex shader, or a compute pass writing an nVtx×RGBA
  buffer). Then let the rasteriser interpolate RGB linearly. That matches MATLAB `FaceColor interp` on
  truecolour. Do **not** sample per fragment, which would be sharper than MATLAB. Unlit. Orthographic camera
  with az/el per §2. ROI: `mix(color, roiColor, 0.4)` only where all 3 face vertices are in the ROI (pass the
  ROI flag as a flat/provoking-vertex attribute, or use a geometry pass), drawn in visibleROIs order.
- Overlays that need data-dependent ranges (setRangeToMax*) need min/max over the masked pixels. Run a
  reduction (or a CPU numpy pass on a downsampled readback) after resampling, before colouring. For exact
  behaviour this is a 2-pass render: pass 1 writes the resampled value + mask to a float FBO; pass 2 colours.
- Cache invalidation then becomes trivial. Clip/alpha/cmap/range changes are **uniform updates only**.
  Slice changes are a uniform. Depth changes are a uniform (bin mask). Only base/scan/analysis changes upload
  textures.

**Overlays as a separate float render target**: render the resampled overlay values (and per-overlay masks)
into an RGBA32F FBO at base-image resolution. The interrogator / status bar can read back the
displayed-value pixel. ROI "contiguous" can reuse it. pyqtgraph's ImageItem with a custom shader, or vispy
gloo, can do this. vispy is the better fit for custom GLSL and 3D textures.

**2D ROI outlines**: build the edge list (§4.3) in numpy per ROI per slice (cheap, vectorised) and draw as
one line VBO per ROI. Cache by (roi, base, sliceIndex, slice, depthKey, rotate).

**3D/multi-axis**: three planes = the same fragment program with a different plane uniform. The 3D view
draws three textured quads in world space (X=dim2, Y=dim1, Z=dim3, X reversed) plus surface meshes
transformed by `swapXY·inv(base2base)·swapXY`.

---------------------------------------------------------------------------------------------------

## 9. Gotchas checklist

Orientation and indexing
1. Image (row, col) = (first, second) remaining base dim; screen y is **down** for single 2D axes. Mouse
   `CurrentPoint(1,1)` is the column and `(1,2)` is the row (`mlrGetMouseCoords.m:86-87`).
2. Default volume `rotate = 90` (set in loadAnat) = `rot90(img, 1)`. Multi-axis uses rotate 0 but
   `view(−90,90)` + YDir reverse, which gives the same on-screen orientation.
3. All base and scan coords are **1-based**. `base2scan` already contains both shiftOriginXforms. In numpy,
   subtract 1 only at the final array index.
4. `interp3(V, c2, c1, c3)`: MATLAB's X is the column. The result equals `V[c1, c2, c3]`.
5. Surfaces and 3D views swap x↔y (`vtcs(:,[2 1 3])`, `swapXY` matrices, `baseDims([2 1 3])`) and set
   `XDir reverse`.
6. tris are 1-based. Surface `.img` curvature is padded past nVtx (int16 dim overflow in the header).
7. Flat pixels outside the patch have coords 0 (not NaN) and image NaN. Filter `coords==0` before any
   coordinate-based operation.

Numerics
8. MATLAB `round` = half away from zero. For non-negative values this equals `floor(x+0.5)`, which also
   matches GL nearest-texel selection for 1-based coords. Nearest valid range = `[0.5, dim+0.5)`.
   Linear = `[1, dim]` strictly, NaN outside. GL texture sampling must be replaced by explicit bounds checks
   (no NaN border colour), and by manual 8-tap fetch for NaN propagation in linear mode.
9. The colormap index is quantised: `round((N−1)·t^γ)+1`. A smooth GPU LUT lookup will differ. Use
   GL_NEAREST on a 256-texel LUT addressed with the same rounding.
10. `clip0 == clip1` in rescale2rgb returns the constant value `clip1` as RGB (base), not a colour.
11. `getOverlayBox` does not round `base2scan` (getNewSpaceOverlay does, to 1e-7). For identity-like
    xforms in float32 shaders, nearest sampling at exact .5 can flip. Compute coords in float64 on the CPU
    for testing, or snap the matrix the way MATLAB does.
12. Phase from corAnalInterp is wrapped to [0, 2π). The clip test runs after resampling (so
    resampled/averaged values are clipped, not scan values).

Behavioural quirks to preserve (or consciously fix)
13. Every overlay uses the first selected overlay's alpha (`computeOverlay.m:156`).
14. The alphaOverlay range uses `overlay.range`. The setRangeToMax branch for alpha overlays calls `clip`, which
    is mrTools' clip.m (returns 1 and 2: range [1 2], nearly full alpha) -- or MATLAB's built-in, which errors.
15. 'Classic' colorRange = the overlay *range* (the slider extent), not clip. The clip only masks.
16. clipAcrossOverlays masks with **all** overlays of the analysis, including undisplayed ones. An overlay
    that is all-NaN in the current slice is ignored for that slice only.
17. Depth averaging: the mask is `any` across depths, the value is `nanmean` (or a complex mean for corAnal).
    MIP takes the signed max.
18. The surface display mesh morphs inner→**display outer (often inflated)** with depth, while sampling uses
    WM→GM coords.
19. `addBaseOverlays` blanks the colorbar (`cmap=[]`).
20. The overlay cache key ignores `interpMethod`. Colour blending comes from the **pref**, not the GUI viewGet.
21. With several selected ROIs no highlight colour is applied. A surface ROI patch shows only faces whose
    3 vertices are all in the ROI (NaN CData). FaceAlpha 0.4.
22. ROI on flats/surfaces is shown where ≥50% of the selected depth bins contain an ROI voxel. Drawing on
    flats adds only the mean-depth voxel.
23. The flat soft edge uses an even 4×4 dilation (centre offset) and zero-padded convolution (the image
    border fades too).
24. `setRangeToMaxAcrossSlices` uses linear indexing `colorRange(1)`/`(2)` (wrong for overlay index > 1).
25. Surface∩volume contours: only drawn for rotations that are multiples of 90. The GM draw is gated on the
    WM contour list.
26. Status-bar overlay value = the raw scan voxel at the rounded scan coord, not the displayed interpolated
    value.
27. Arbitrary-angle rotation: border pixels with a fractional rotation mask keep values blended with 0
    (dark rim). Coords use nearest, so ROI and mouse mapping follow nearest while the image is bilinear.
