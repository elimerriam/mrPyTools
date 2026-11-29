# 03 — mrLoadRet main window as modified by GLM_v2 (engineering notes for the PySide6 port)

Source tree: `~/proj/mrTools` (read-only). Line refs are `file:line` relative to `mrTools/mrLoadRet/`.
Unless stated otherwise, positions are MATLAB normalized figure units `[x y w h]`, origin bottom-left.

## 0. How the final window is built

What happens at startup, in order (this is the sequence to reproduce):

1. `View/mrOpenWindow.m:19-25` creates the view and calls `mrLoadRetGUI('viewNum',n)`. That loads the GUIDE figure
   `GUI/mrLoadRetGUI.fig`, an HG MAT file that `scipy.io.loadmat(..., struct_as_record=False)` can read; the root var is `hgS_070000`.
   Figure properties: tag `figure`, 887x755 px, `MenuBar='none'`, `Color=[.702 .702 .702]`, `Renderer='painters'`, no ResizeFcn hooked
   (everything uses normalized units, so it scales). Callbacks follow the GUIDE convention `mrLoadRetGUI('<tag>_Callback',...)`.
2. `mrLoadRetGUI_OpeningFcn` (`GUI/mrLoadRetGUI.m:33-88`) fills the group popup, sets rotate sliderStep `[1/360 10/360]`,
   selects the sagittal radio button, and hides the cortical-depth controls.
3. `mrOpenWindow.m:41-65`:
   - `gui.marginSize=0.01` and `gui.anatPosition=[0.30 0.21 0.69 0.78]`. **This becomes the effective image-axis position**,
     because `mlrGuiSet(...,'multiAxis',...)` resets the axis to `anatPosition` (`GUI/mlrGuiSet.m:415`). It overrides the GLM_v2 value below.
   - It creates 3 hidden `sliceAxis(1..3)` axes for multi-axis display.
   - It adds the radio buttons `axisSingle`, `axisMulti` and `axis3D` through `mlrAdjustGUI`.
4. `mrOpenWindow.m:78-97` adds colormaps from `colormapFunctions/`, the `File/Export/Export for Analysis` menu item, and
   `File/Base anatomy/Export surface` (disabled until a surface base is loaded; see `View/viewSet.m:855,866`).
5. `mrOpenWindow.m:101` runs `mlrPlugin(view)`, which calls `<Name>Plugin('install',v)` for each plugin in
   `mrGetPref('selectedPlugins')`. Here those are **Default** and **GLM_v2**.
6. `mrOpenWindow.m:104-209` restores `mrLastView.mat` (bases, group, scan, analyses, ROIs, showROIs/labelROIs/roiGroup, panels).

`.fig` uicontrols, before any adjustment: `group, groupPopup, scan, scanSlider, scanText, baseImage("Base"), basePopup, slice,
sliceSlider, sliceText, corticalDepth, corticalDepthSlider, corticalDepthText, sagittal/axial/coronalRadioButton, baseGamma("Base gamma"),
baseGammaSlider(max 5), baseGammaText, rotate, rotateSlider(max 360), rotateText, baseTilt(off), baseTiltSlider(max 360, off), baseTiltText(off),
ROI, roiPopup(popupmenu), analysis, analysisPopup, overlay, overlayPopup(popupmenu), overlayMin("Overlay min"), overlayMinSlider,
overlayMinText, mapMax("Overlay max"), overlayMaxSlider, overlayMaxText, alpha, alphaSlider, alphaText`. Axes: `axis`
`[.2954 .2078 .7012 .7647]` and `colorbar` `[.2943 .1552 .7012 .0451]`. The original layout put ROI near the top (y=.886) and used single-select popups.
GLM_v2 rearranges everything into one left column.

## 1. Inventory of the final controls (GLM_v2-adjusted)

GLM_v2 install block: `Plugin/GLM_v2/GLM_v2Plugin.m:38-293`. Constants (`:50-57`): controlFontSize=10, checkFontSize=11,
popupFontSize=11, labelFontSize=12, sliderHeight=.025, textEditHeight=.035, checkBoxHeight=.025, boldTextLabelHeight=.03.
"CB" = callback. Callbacks without a file prefix are in `GUI/mrLoadRetGUI.m`; `G:` = `GLM_v2Plugin.m`; `W:` = `View/mrOpenWindow.m`.
Every CB ends in `refreshMLRDisplay(viewNum)` unless noted.

### 1a. Group / Scan
| tag | style | label | position | CB → effect |
|---|---|---|---|---|
| group | text, bold | "Group" | [.01 .965 .06 .03] | — (G:60) |
| groupPopup | popupmenu, fs11 | group names | [.08 .955 .20 .035] | `groupPopup_Callback` :237 → `viewSet curGroup` |
| scan | text, bold | "Scan" | [.01 .925 .05 .03] | — |
| scanSlider | slider | — | [.07 .92 .16 .025] | :314 → `mlrGuiSet scanText`, `viewSet curScan`(round). Min=1, Max=nScans, step 1/(n-1); hidden if nScans≤1 (mlrGuiSet.m:589-605) |
| scanText | edit, fs10 | "1" | [.24 .92 .04 .035] | :326 → `viewSet curScan`, `mlrGuiSet scan`; an empty entry restores the old value |

`mlrGuiSet 'scan'` also sets the window title to `"<sessionDir>: <scan description>"` (mlrGuiSet.m:613).

### 1b. Base
| tag | style | label | position | visible when | CB → effect |
|---|---|---|---|---|---|
| baseImage | text bold | "Base" | [.01 .885 .06 .03] | always | — |
| basePopup | popupmenu fs11 | base names | [.07 .875 .21 .035] | always | :290 → `viewSet curBase` (fires registered `baseChange` callbacks, mlrGuiSet.m:63-70) |
| slice | text fs11 | "Slice" | [.02 .845 .05 .03] | baseType==0 | — |
| sliceSlider | slider | — | [.08 .845 .15 .025] | baseType==0 | :360 → `viewSet curSlice` |
| sliceText | edit | — | [.24 .845 .04 .035] | baseType==0 | :372 → clip to slider, then `viewSet curSlice` |
| corticalDepth | text fs11 | "Cortical Depth" (2 lines) | [.02 .815 .07 .055] | baseType≥1 | — |
| corticalDepthSlider (=MIN depth) | slider, step `1/(bins-1)*[1 3]` | — | [.095 .845 .135 .025] | baseType≥1 | :389 → `viewSet corticalMinDepth`. If `linkMinMaxDepthCheck`, shift max by the same delta, rejecting the move if max leaves [0,1] |
| corticalDepthText | edit | "0.5" | [.24 .845 .04 .035] | baseType≥1 | :425, same logic |
| **corticalMaxDepthSlider** (new) | slider, value .5 | — | [.095 .82 .135 .025] | baseType≥1 | G:306 → `viewSet corticalMaxDepth` (linked shift of min when Fix is on) |
| **corticalMaxDepthText** (new) | edit | "0.5" | [.24 .815 .04 .035] | baseType≥1 | G:330 |
| **linkMinMaxDepthCheck** (new) | checkbox, value 1 | "Fix Depth Range" | [.095 .79 .13 .025] | baseType≥1 | no CB; read by the depth callbacks |
| sagittalRadioButton | radio fs11 | "sagittal" | [.01 .815 .10 .025] | baseType==0 | :189 → `viewSet sliceOrientation 'sagittal'` (refresh only if not multiAxis) |
| axialRadioButton | radio | "axial" | [.11 .815 .07 .025] | baseType==0 | :205 → `'axial'` |
| coronalRadioButton | radio | "coronal" | [.19 .815 .10 .025] | baseType==0 | :197 → `'coronal'` |
| axisSingle | radio | "Single" | [.01 .788 .10 .025] | baseType==0 | W:252 `multiAxisCallback` → `viewSet baseMultiAxis 0` |
| axisMulti | radio | "Multi" | [.11 .788 .10 .025] | baseType==0 | → `baseMultiAxis 1` (3 orthogonal slices + 3D in a 2x2 grid; mlrGuiSet.m:390-412) |
| axis3D | radio | "3D" | [.19 .788 .10 .025] | baseType==0 | → `baseMultiAxis 2` |
| baseGamma | text | "Gamma" | [.02 .76 .07 .03] | always | — |
| baseGammaSlider | slider 0..5 | — | [.10 .76 .13 .025] | always | :485 → `viewSet baseGamma` |
| baseGammaText | edit | — | [.24 .755 .04 .035] | always | :491 |
| rotate | text | "Rotate" | [.02 .73 .06 .03] | always | — |
| rotateSlider | slider 0..360 | — | [.09 .73 .14 .025] | always | :678 → `viewSet rotate`. For a surface (baseType 2) it calls `setMLRViewAngle` instead of a refresh. Step [1 45]/360, or [15 45]/360 for surface/3D |
| rotateText | edit | — | [.24 .725 .04 .035] | always | :691; values wrap modulo the slider range (clipToSlider loopFlag) |
| baseTilt | text | "Tilt" | [.02 .70 .03 .03] | surface, or multiAxis 1/2 | — |
| baseTiltSlider | slider 0..360 | — | [.055 .70 .175 .025] | same | :517 → `viewSet tilt` (`setMLRViewAngle` for a surface) |
| baseTiltText | edit | — | [.24 .695 .04 .035] | same | :529 |
| **displayGyrusSulcusBoundaryCheck** (new) | checkbox | "Show Gyrus/Sulcus Boundaries" | [.04 .70 .24 .025] | baseType==1 only | G:705 → `viewSet displayGyrusSulcusBoundary` |

Several pairs share a row and are swapped by baseType in `mlrGuiSet 'baseType'` (mlrGuiSet.m:118-215):
slice ↔ min depth (row .845), radios ↔ max depth (.815-.82), Single/Multi/3D ↔ Fix Depth Range (.79), Tilt ↔ Gyrus/Sulcus (.70).
Changing baseType also enables or disables menus: the Flat Viewer item becomes "Surface Viewer" for surfaces; Calculate Distance is only enabled for flats;
line/rectangle/contiguous/single-voxel ROI tools are disabled for surfaces.

### 1c. ROI
| tag | style | label | position | CB → effect |
|---|---|---|---|---|
| ROI | text bold | "ROIs" | [.01 .665 .08 .03] | — |
| **displayROILabels** (new) | checkbox | "Display Labels" | [.09 .665 .18 .025] | G:431 → `viewSet labelROIs` |
| **roiDisplayMode** (new) | text | "Display mode" | [.02 .635 .12 .025] | — |
| **roiDisplayModePopup** (new) | popupmenu | Selected ROIs (Voxels) / Selected ROIs (Perimeter) / ROIs group (Voxels) / ROIs group (Perimeter) / All ROIs (Voxels) / All ROIs (Perimeter) / Hide | [.14 .63 .14 .035] | G:408 → `viewSet showROIs` ∈ {selected, selected perimeter, group, group perimeter, all, all perimeter, hide} |
| roiPopup → **listbox, Max=2 (multi-select)** | listbox fs10 | ROI names | [.02 .51 .26 .125] | replaced by G:398 `roiList_Callback` → `viewSet curROI <vector>` |

The ROI menu "Show" items and this popup are kept in sync both ways by `mlrGuiSet 'showrois'/'labelrois'` (mlrGuiSet.m:71-116).
The default on window open is `showROIs='all perimeter'`, `labelROIs=1` (W:74-75).

### 1d. Analysis / Overlays
| tag | style | label | position | CB → effect |
|---|---|---|---|---|
| analysis | text bold | "Analysis" | [.01 .48 .08 .03] | — |
| analysisPopup | popupmenu fs11 | analysis names | [.09 .465 .19 .035] | :264 → `viewSet curAnalysis` |
| overlay | text bold | "Overlays" | [.01 .445 .09 .03] | — |
| **clipAcrossOverlays** (new) | checkbox | "Clip across overlays" | [.11 .44 .18 .025] | G:356 → `viewSet clipAcrossOverlays` (per-analysis field). Repopulates the clipping list and the min/max sliders |
| overlayPopup → **listbox, Max=2** | listbox fs10 | overlay names | [.02 .275 .26 .16] | unchanged :277 → `viewSet curOverlay <vector>`. Multi-selection **disables** min/max and the clipping list (mlrGuiSet.m:295-323) and stacks the overlays (multiple colorbars) |
| **clippingOverlays** (new) | text fs12 | "Clipping overlays" | [.02 .24 .25 .03] | — |
| **clippingOverlaysListbox** (new) | listbox | `curOverlay` plus its alphaOverlay; all overlays if clipAcross. Prefix `"* "` = clipped, `"  "` = not clipped (mlrGuiSet.m:437-463) | [.02 .17 .26 .08] | G:385 → sets min/max slider ranges and values from the selected clipping overlay. `viewGet curClippingOverlay` strips the 2-char prefix (viewGet.m:3363) |
| overlayMin | text | "Min" | [.02 .135 .04 .03] | — |
| overlayMinText | edit | — | [.055 .135 .09 .035] | :609 → `viewSet overlayMin <v> curClippingOverlay`. A value below the slider min widens `overlayRange` |
| mapMax | text | "Max" | [.15 .135 .04 .03] | — |
| overlayMaxText | edit | — | [.19 .135 .09 .035] | :567 → `viewSet overlayMax`. A value above the slider max widens `overlayRange` |
| overlayMinSlider | slider (range = overlay.range) | — | [.02 .11 .26 .025] | :603 → `viewSet overlayMin` |
| overlayMaxSlider | slider | — | [.02 .09 .26 .025] | :561 → `viewSet overlayMax` |
| alpha | text | "Alpha" | [.02 .055 .05 .03] | — |
| alphaSlider | slider 0..1, step [.1 .5] | — | [.08 .055 .14 .025] | :646 → `viewSet alpha` (applies to every current overlay, viewSet.m:1938) |
| alphaText | edit | — | [.23 .055 .05 .035] | :652 |

Overlay min/max text display: 6-decimal formatting for non-integers. Min is floored and max is ceiled at 1e-6 (mlrGuiSet.m:325-356, `thisNum2str` :754).

### 1e. Axes and colorbar
| tag | type | position | notes |
|---|---|---|---|
| axis | axes | GLM_v2 sets [.285 .195 .71 .80] (G:212); effective `anatPosition` [.30 .21 .69 .78] | main image. In multiAxis=1 it is split 2x2: `sliceAxis(1..3)` + `axis` bottom-right (mlrGuiSet.m:390-406) |
| colorbar | axes | [.35 .105 .58 .08], fs10 (G:208) | image of the colormap(s); 5 x-ticks over `colorRange`. With several overlays: one row each, left ticks = min, right ticks = max (refreshMLRDisplay.m:563-592) |
| **colorbarRightBorder** (new) | axes | [.929 .105 .001 .08], YAxisLocation right, color none | carries the right-side (max) tick labels for stacked colorbars |
| sliceAxis(1..3) | axes | hidden | created at W:49-57 |

A docked panel (`mlrGuiSet 'dispPanel'`) narrows the axis and colorbar by 0.25 on the right (mlrGuiSet.m:507-543).

### 1f. Coordinate readouts (interrogator only)
**The main window has no permanent coordinate readout.** Readouts appear only while `Plots > Interrogate Overlay` is checked
(`mrInterrogator('init')`, GUI/mrInterrogator.m:313-440). Layout from `getUIControlPos` (:503-518): col c → x = .015 + .065(c-1);
row r → y = .01 + .035(r-1); width = .065*size; h = .035.
| handle | style | position | content |
|---|---|---|---|
| hInterrogatorLabel | popupmenu | [.015 .01 .13 .035] | "Interrogator" + defaults (pref `defaultInterrogators` ∪ system {timecoursePlot, makeFlat, searchForVoxel} ∪ files in pref `interrogatorPaths` ∪ the overlay's own interrogator ∪ `viewGet defaultInterrogators`, i.e. the plugin-registered ones) (:521-551, mrGetPref.m:157-169) |
| hInterrogator | edit | [.145 .015 .195 .035] | name of the current interrogator function; editing it calls `viewSet interrogator` (stored per overlay) |
| hPos / hPosLabel | text | [.34 .01 .13] / [.34 .045 .13] | scan voxel "[x y z]" / "Scan" |
| hPosBase / label | text | [.47 .01 .13] / [.47 .045] | base coords "%0.4g" / "Base" |
| hPosTal / label | text | [.60 .01 .13] / [.60 .045] | Talairach if available; otherwise "Magnet" coordinates = `baseQform*shiftOriginXform*[x y z 1]` (:165-182) |
| hOverlay / hOverlayLabel | text | [.73 .01 .26] / [.73 .045 .26] | overlay value "[%f]" / overlay name |

Mouse move updates these and shows a full-crosshair pointer. Mouse down calls
`feval(interrogator, v, overlayNum, scanNum, x, y, z, roi)` (scan coords). `roi` is a cell array of the ROI structs under the click,
filtered by showROIs (:211-263). On surfaces the clicks go through the patch `ButtonDownFcn` and pick the nearest vertex (:560-586).
For **surfaces** (baseType 2), there's no permanent readout either.

## 2. ASCII mock-up (left column ≈ 29% of width; each line ≈ 0.025 height)

```
y    x: 0.0        0.10       0.20  0.29|                                                        1.0
1.00 +--------------------------------+--------------------------------------------------------------+
.965 |Group [groupPopup...........v]   |                                                              |
.925 |Scan  [==scanSlider====] [ 1 ]   |                                                              |
.885 |Base  [basePopup.............v]  |                                                              |
.845 | Slice [==sliceSlider==] [ 40]   |   (flat: min-depth slider [====] [0.5] on this row)          |
.815 |(o)sagittal (o)axial (o)coronal  |   (flat: "Cortical Depth" + max-depth slider [====] [0.5])   |
.788 |(o)Single   (o)Multi (o)3D       |   (flat: [x] Fix Depth Range)                                |
.760 | Gamma [==baseGamma===] [ 1 ]    |                    axis  (image)                             |
.730 | Rotate[==rotate======] [ 0 ]    |        effective [0.30 0.21 0.69 0.78]                        |
.700 | Tilt[====tilt========] [ 0 ]    |   (flat: [x] Show Gyrus/Sulcus Boundaries)                   |
.665 |ROIs    [x] Display Labels       |                                                              |
.635 | Display mode [All ROIs (Per.)v] |                                                              |
.610 | +-----------------------------+ |                                                              |
.585 | | V1                          | |                                                              |
.560 | | V2d   (roi listbox, multi)  | |                                                              |
.510 | +-----------------------------+ |                                                              |
.480 |Analysis [corAnal............v]  |                                                              |
.445 |Overlays  [ ] Clip across overl. |                                                              |
.420 | +-----------------------------+ |                                                              |
.380 | | co                          | |                                                              |
.355 | | amp  (overlay listbox,multi)| |                                                              |
.330 | | ph                          | |                                                              |
.275 | +-----------------------------+ |                                                              |
.240 | Clipping overlays               |                                                              |
.215 | +-----------------------------+ |                                                              |
.170 | | * co                        | |                                                              |
.135 | Min [0.300000]  Max [1      ]   |   +---------------- colorbar [.35 .105 .58 .08] --------+|  |
.110 | [=======overlayMinSlider====]   |   |0     0.25      0.5      0.75      1                 ||  |
.090 | [=======overlayMaxSlider====]   |   +-----------------------------------------------------+|  |
.055 | Alpha [==alphaSlider==] [ 1 ]   |            Scan        Base        Magnet       co       |
.010 |[Interrogator v][corAnalPlot  ]  |          [64 80 27] [100 120 40] [x y z]   [0.8123]     |
0.00 +--------------------------------+--------------------------------------------------------------+
      (bottom row and readouts visible only while Plots>Interrogate Overlay is checked)
```

## 3. Menu tree after mrOpenWindow + Default + GLM_v2

Display order matches the `.fig`. `placeMenu` (mlrAdjustGUI.m:385-479) rules: a location without a trailing '/' inserts the new item
**after** the referenced item; a trailing '/' inserts it as the **first child**.
Priority for v1 (scope: session model, volume/flat/surface viewing, overlays, ROIs, corAnal):
**P0** = needed for v1; **P1** = cheap and useful in v1; **P2** = later; **X** = out of scope (GLM, ER, pRF, motionComp, mrAlign).
Callbacks without a prefix are `mrLoadRetGUI.m` `<tag>_Callback` (the line number is given). `G:` = GLM_v2Plugin.m. `[+X]` = added by plugin/startup code.

```
File
├─ Base anatomy
│   ├─ Load                              loadAnatomyMenuItem :713 → loadAnat                               P0
│   ├─ Load from volume directory        :720 → loadAnat(v,'',pref volumeDirectory)                      P0
│   ├─ Use current scan                  :739 → loadAnat(tseries file as base)                           P1
│   ├─ [+mrOpenWindow] Export surface (sep, disabled unless surface) → mlrExportSurface                   P2
│   ├─ Import flat (sep)                 :756 → importFlatOFF → viewSet newBase                          P0
│   ├─ Import surface                    :769 → importSurfaceOFF → viewSet newBase                       P0
│   ├─ Save (sep)                        :781 → saveAnat(v,cur,1)                                        P1
│   └─ Save As...                        :788 → saveAnat(v,cur,1,1)                                      P1
├─ Analysis
│   ├─ Load                              :799 → loadAnalysis                                             P0
│   ├─ Save (sep)                        :806 → saveAnalysis(cur)                                        P0
│   └─ Save All                          :815                                                            P0
├─ Overlay
│   ├─ Load                              :827 → loadOverlay                                              P1
│   ├─ Save (sep)                        :834 → saveOverlay                                              P1
│   └─ Save All                          :842                                                            P1
├─ ROI
│   ├─ Load                              :855 → loadROI                                                  P0
│   ├─ Load from volume directory        :862                                                            P1
│   ├─ Import (sep)                      :876 → importROI                                                P2
│   ├─ Save selected ROI(s) (sep)  [label set by G:257]  saveROIMenuItem :883 → saveROI(each current,1)  P0
│   ├─ Save Many                         :891 → selectInList + saveROI                                   P0
│   └─ Save All                          :900                                                            P0
├─ Import (sep)
│   ├─ Group                             :912 → importGroupScans                                         P2
│   ├─ Time Series                       :921 → importTSeries                                            P2
│   └─ Overlay                           :927 → importOverlay (NIfTI → overlay)                          P1
├─ Export
│   ├─ [+mrOpenWindow, first] Export for Analysis → mlrExportForAnalysis                                 P2
│   ├─ Anatomy                           :936 "not yet implemented"                                      —
│   ├─ Time Series                       :940 "not yet implemented"                                      —
│   ├─ Overlay                           :944 → mrExport2SR (overlay → NIfTI in base space)              P1
│   ├─ ROI                               :954 → mlrExportROI (NIfTI)                                     P1
│   └─ Export Images  [G:219-220 relabel + CB G:441 exportImage_Callback → mrParamsDialog → mrSliceExport TIF montage; not for surfaces]  P2
├─ Write Readme.txt (sep)                :994 → createReadme                                             P2
├─ Save mrSession                        :999 → saveSession(1)                                           P0
├─ Print... (sep)                        :1003 → mrPrint                                                 P2
└─ Quit (sep)                            :1012 → mrQuit(1,v) (saves mrLastView)                          P0

Edit
├─ Edit mrSession                        :1023 → editSessionGUI                                          P1
├─ Group
│   ├─ New Group                         :1036 → viewSet newGroup                                        P2
│   ├─ Delete Group                      :1047                                                           P2
│   ├─ Edit Group                        :1056 → editGroupGUI                                            P1
│   └─ Info (sep)                        :1072 → groupInfo                                               P1
├─ Scan
│   ├─ Add Scan                          :1086                                                           P2
│   ├─ Copy scan(s)...  [G:231; CB G:528 multi-scan copy to MLR.clipboard]                               P2
│   ├─ Paste Scan       [CB G:555 → saveNewTSeries each]                                                 P2
│   ├─ Delete Scan                       :1156 → deleteScans                                             P2
│   ├─ Transforms ▸ sform :1171 | scan2base :1203                                                        P1 (editable as MATLAB's since 2026-11-29)
│   ├─ Link Stimfile  (separator turned on by G:224)  :1253                                              P2
│   ├─ [+G:223] Unlink Stimfile  → viewSet stimfilename ''                                               P2
│   ├─ Edit Stimfile                     :2773 (needs mgl)                                               X
│   ├─ View in mlrVol (sep)              :2790                                                           P2
│   ├─ Dicom Info (sep)  Ctrl-D          :1232                                                           P2
│   └─ Info              Ctrl-I          :1242 → scanInfo                                                P0
├─ Base Anatomy
│   ├─ Copy Base Anatomy                 :1599                                                           P2
│   ├─ Paste Base Anatomy                :1606                                                           P2
│   ├─ Edit Base Anatomy                 :1619 → editBaseGUI                                             P1
│   ├─ Transforms
│   │   ├─ [+G:226] Paste sform  (both inserted at the top, so Paste ends up above Copy)  CB G:589      P2
│   │   ├─ [+G:225] Copy sform   CB G:579                                                                P2
│   │   ├─ sform                         :1634                                                           P1
│   │   └─ base2scan                     :1667                                                           P1
│   └─ Info (sep)                        :1698 → baseInfo                                                P0
├─ Analysis
│   ├─ New Analysis                      :1282                                                           P2
│   ├─ Copy Analysis / Paste Analysis    :1293 / :1300                                                   P2
│   ├─ Edit Analysis                     :1313 (name, clipAcrossOverlays, …)                             P1
│   └─ Info (sep)                        :1341                                                           P1
├─ Overlay
│   ├─ Copy overlay(s)...  [G:227-228; CB G:505 → copyOverlay (multi-scan/overlay)]                      P2
│   ├─ Paste Overlay       [CB G:515 → pasteOverlay]                                                     P2
│   ├─ Edit Overlay                      :1457 → editOverlayGUImrParams (colormap, clip, alpha, alphaOverlay, range…)  P0
│   └─ Info (sep)                        :1463 → overlayInfo                                             P1
├─ ROI   (.fig has Checked='on' on this submenu; harmless)
│   ├─ Copy selected ROI(s)  [G:258]     :1475                                                           P1
│   ├─ Paste ROI(s)          [G:259]     :1482                                                           P1
│   ├─ Edit selected ROI(s)  [G:260]     :1507 → editManyROIs(cur)                                       P0
│   ├─ Edit Many ROIs                    :1513                                                           P1
│   ├─ Edit All ROIs                     :1555                                                           P1
│   └─ Info (sep)                        :1587 → roiInfo                                                 P1
├─ [+DefaultPlugin.m:310] Select Plugins (sep) → mlrPlugin (dialog; restart needed)                      P1
└─ Preferences (sep)                     :1705 → mrEditPrefs (cache sizes, interpMethod, corticalDepthBins, ROI color/width…)  P0

Window
├─ New Window                            :1777 → mrOpenWindow('',[])                                     P2
└─ New Graph Window                      :1773 → newGraphWin                                             P1

Analysis
├─ Motion Compensation                                                                                   X
│   ├─ Full Motion Comp :1787 | Within Scans :1794 | Between Scans :1801
│   ├─ Slice Time Correction (only)      :1808
│   └─ [+G:235] Apply MotionComp Transforms → applyMotionCompTransform
├─ Average Time Series                   :1815 → averageTSeries                                          P2
├─ Concatenate Time Series               :1822 → concatTSeries                                           P2
├─ Time Series Statistics (sep)          :1829 → timeSeriesStats (mean/median/tSNR overlays)             P1
├─ Correlation Analysis                  :1837 → corAnal(view)                                           P0  ← the v1 analysis
├─ Event Related Analysis                :1845 → eventRelated                                            X
├─ GLM analysis (v2)   [G:237-238; CB G:616 → glmAnalysis]                                               X
└─ View/Modify Params & Recompute (sep)  [CB replaced by G:623 recomputeAnalysisCallback: eval guiFunction('groupName',g,'params',p,'thisView',v) then analysisFunction(v,params); ER GUIs are mapped to glmAnalysisGUI]  P0 (corAnal path)

Overlays   [+G:242, top-level menu inserted after Analysis]
└─ Combine/Transform Overlays  [+G:244 → combineTransformOverlays]                                       P2

View
├─ Remove Base Anatomy                   :1895 → viewSet deleteBase                                      P0
├─ Remove Many Base Anatomies            :1917                                                           P1
├─ Remove All Base Anatomies             :1906                                                           P1
├─ Remove Analysis (sep)                 :1930                                                           P0
├─ Remove Many Analyses                  :1939                                                           P1
├─ Remove All Analyses                   :1950                                                           P1
├─ Remove Overlay (sep)                  :1964                                                           P0
├─ Remove Many Overlays                  :1973                                                           P1
└─ Remove All Overlays                   :1984                                                           P1
    (panel toggles would be inserted here by mlrAdjustGUI 'add','panel'; none with Default+GLM_v2)

ROI
├─ Create
│   ├─ New ROI (empty)                   :1999 → newROI                                                  P0
│   ├─ Rectangle         Ctrl-R          :2008 → newROI; drawROI 'rectangle',1                           P0
│   ├─ Polygon           Ctrl-P          :2018 → 'polygon'                                               P0
│   ├─ Line                              :2028 → 'line'                                                  P2
│   ├─ Contiguous Voxels Ctrl-Q          :2038 → 'contiguous'                                            P1
│   └─ [+G:262] Single Voxels  Ctrl-T    → newROI; drawROI 'single voxels',1                             P1
├─ Add
│   ├─ Rectangle Ctrl-E :2088 | Polygon Ctrl-O :2096 | Line :2104 | Contiguous Voxels Ctrl-B :2113      P0/P0/P2/P1
│   └─ [+G:263] Single Voxels  Ctrl-N    → drawROI 'single voxels',1                                     P1
├─ Subtract
│   ├─ Rectangle Ctrl-V :2125 | Polygon Ctrl-W :2133 | Line :2141 | Contiguous Voxels Ctrl-Y :2149      P0/P0/P2/P1
│   └─ [+G:264] Single Voxels  Ctrl-U    → drawROI 'single voxels',0                                     P1
├─ Combine                               :2157 → combineROIs (A not B / Intersection / Union / XOR)      P1
├─ [+G:265] Transform → transformROIs (transformROIFunctions/)                                           P2
├─ Restrict
│   ├─ Selected ROI(s)  Ctrl-X [G:255]   :2204 → restrictROI(each current, curScan)                      P1
│   └─ All                               :2216                                                           P1
├─ Undo   [moved here by G:252, from below Remove]  :2228 (prevROIcoords swap; single ROI only)          P0
├─ Remove  (separator on, G:254)
│   ├─ Selected ROI(s)  [G:256]          :2051 → viewSet deleteROI                                       P0
│   ├─ Many                              :2060                                                           P1
│   └─ All                               :2074                                                           P1
├─ Convert  (separator off, G:253)
│   ├─ Convert coordinates               :2258 → convertROI                                              P2
│   └─ Convert cortical depth            :2248 → convertROICorticalDepth (flat/surface only)             P2
└─ Show (sep)   (radio-like checks synced by mlrGuiSet 'showrois')
    ├─ All                               :2271 → viewSet showROIs 'all'                                  P0
    ├─ All Perimeter      Ctrl-A         :2279                                                           P0
    ├─ Selected                          :2287                                                           P0
    ├─ Selected Perimeter Ctrl-S         :2295                                                           P0
    ├─ Set Group (sep)                   :2303 → roiGroup dialog (all/none/begins/contains)              P1
    ├─ Group                             :2411                                                           P1
    ├─ Group Perimeter    Ctrl-G         :2420                                                           P1
    ├─ Hide (sep)         Ctrl-Z         :2429                                                           P0
    ├─ Labels (sep)       Ctrl-L         :2437 → toggle labelROIs                                        P0
    └─ Find Current ROI (sep)            :2451 → findROI (jump to slice containing ROI)                  P1

Plots
├─ Interrogate Overlay (checkable)       :2465 → mrInterrogator init/end                                 P0
├─ Mean Time Series ▸ {Current|All} ROI × {Current|Select|All} Scan   :2484-2547 → plotMeanTSeries      P1
├─ Mean Fourier Amp ▸ same 6 items       :2552-2610 → plotMeanFourierAmp(...,'detrend','Linear')         P1 (corAnal companion)
├─ Motion Correction Matrices            :2612                                                           X
├─ Display EPI Images                    :2624 → mlrDisplayEPI                                           P2
├─ Spike detection                       :2633 → mlrSpikeDetector                                        P2
├─ Flat Viewer / Surface Viewer (label depends on baseType) :2642 → mrFlatViewer / mrSurfViewer          P2
├─ [+G:271] 3D Viewer → renderIn3D                                                                       P2
└─ Calculate Distance ▸ Calculate Distance (segments)  :2749 → calcDist (flat only, needs dijkstra mex)  P2
```

There is no top-level "Plugins" or "Help" menu. Plugin selection lives under Edit, and the figure has `MenuBar='none'`.
Out of scope but worth knowing: the pRF plugin (`Plugin/pRF/pRFPlugin.m:27`) adds `Analysis/pRF Analysis` after Correlation Analysis.
`Plugin/mlrAnatomy` adds a right-docked panel. The session's `mrLastView.mat` has `viewSettings.panels = []`, so no panel plugin is active in this user's setup.

## 4. Keyboard accelerators

MATLAB menu `Accelerator` = Ctrl+key (Cmd on macOS). Assign them as Qt `QKeySequence("Ctrl+<k>")`; Qt maps Ctrl to Cmd on macOS automatically.

| key | item | source |
|---|---|---|
| D | Edit/Scan/Dicom Info | .fig |
| I | Edit/Scan/Info | .fig |
| R / P / Q | ROI/Create Rectangle / Polygon / Contiguous | .fig |
| T | ROI/Create/Single Voxels | G:262 |
| E / O / B | ROI/Add Rectangle / Polygon / Contiguous | .fig |
| N | ROI/Add/Single Voxels | G:263 |
| V / W / Y | ROI/Subtract Rectangle / Polygon / Contiguous | .fig |
| U | ROI/Subtract/Single Voxels | G:264 |
| X | ROI/Restrict/Selected ROI(s) | .fig |
| A / S / G | ROI/Show All Perimeter / Selected Perimeter / Group Perimeter | .fig |
| Z | ROI/Show/Hide | .fig |
| L | ROI/Show/Labels | .fig |

Arrow keys: `GUI/mrAcceleratorKeys.m` maps ←/→ to slice −/+ and ↑/↓ to scan +/−, but its init call is **commented out**
(`View/mrOpenWindow.m:39`), so it is inactive in MATLAB. Suggestion: enable it in Python as an opt-in (focus-aware: only when the image view has focus).
Qt caveats: Ctrl+Q, Ctrl+W and Ctrl+A/S/V/Z collide with platform conventions (Quit, Close, Select-all, Save, Paste, Undo).
On macOS Cmd-Q would shadow "Quit". Keep the mrLoadRet bindings by default, but make them configurable, and use `Qt.ApplicationShortcut` sparingly.

## 5. The plugin system and a proposed Python equivalent

### 5a. MATLAB mechanics
- **Discovery** (`Plugin/mlrPlugin.m:55-111, 219-271`): a plugin is any directory `<Name>/` containing `<Name>Plugin.m`. The search covers
  `mrLoadRet/Plugin/*`, the comma list in pref `pluginPaths`, and `mrLoadRet/PluginAlt/*` (only during install, `altPlugins=1`).
  The first plugin found with a given name wins. `<Name>Plugin('help')` must return a string.
- **Selection**: `mlrPlugin` with no args shows a checkbox dialog and stores the names in pref `selectedPlugins` (:134-195).
  A change requires an MLR restart (:152-154).
- **Install**: `mlrPlugin(v)` evaluates `<Name>Plugin('install',v)` for each selected plugin, in discovery order (:197-212).
  If the return value is a view, it replaces v (GLM_v2 returns the view). Plugins run **before** `mrLastView` is restored
  (mrOpenWindow.m:101 vs 104), so restore must cope with plugin-added controls; GLM_v2's listboxes accept vector `curROI`/`curOverlay`.
- **mlrAdjustGUI(v, command, ...)** (`GUI/mlrAdjustGUI.m`). Items are addressed by tag (a guidata field name), by label, or by the
  full menu path `'/Edit/Scan/Link Stimfile'`. A trailing '/' is retried without it (:152-189).
  - `'set', name, prop, value` (:512-584). Sets an HG property after validating the property name and the enumerated values.
    Special prop `'location'` moves a menu (`placeMenu` mode 'move'). Used for position, fontSize, style (popup→listbox), Max (multi-select),
    callback replacement, label ('Text'/'Label'), separator, enable.
  - `'add','menu', name, location, props...` (:385-479). Inserts after `location`, or as first child if it ends with '/'.
    A `'tag'` prop registers the handle in guidata. A duplicate name is skipped.
  - `'add','control', tag, props...` (:219-277). Creates a normalized `uicontrol`, stored as `guidata.(tag)`. The optional `'panel',name`
    parents it in a docked panel.
  - `'add','axes', tag, props...` (:348-379).
  - `'add','panel', name, fracHeight` (:282-319). Creates a right-docked uipanel `[.75 y .25-margin h]` and a checkable toggle item
    after `/View/Remove All Overlays`. The panel list is stored as `MLR.panels{i}={name,handle,frac,visible}` and saved to
    `mrLastView.viewSettings.panels` (`GUI/mrSaveView.m:27-31`).
  - `'add','interrogator', names` → `viewSet defaultInterrogators` (session-global list `MLR.defaultInterrogators`, viewSet.m:2420-2446).
    These appear in the interrogator popup.
  - `'add','colormap', names` → `viewSet colormaps`. These appear in Edit/Overlay.
  - `'remove','menu', name` → just `Visible off` (:484-507).
  - `'get', name` → handle. `'list'` → prints and returns every tag/label.
- **Registered view callbacks**: `viewSet(v,'callback',name,@fn)` for `baseChange`, `curBaseChange` and `newBase` (viewSet.m:2474-2500).
  They are fired from mlrGuiSet basepopup (mlrGuiSet.m:63-70) and viewSet newBase/curBase (viewSet.m:764,873). mlrAnatomy uses them.
- **Control callback convention**: `fn(hObject, eventdata)` gets the view through `viewGet(guidata(hObject).viewNum,'view')`. The plugin
  calls viewSet and then `refreshMLRDisplay`.
- **GLM_v2-specific side contracts**: core code checks `isfield(handles,'linkMinMaxDepthCheck')`, `'corticalMaxDepthSlider'`,
  `'clippingOverlaysListbox'`, `'clipAcrossOverlays'`, `'roiDisplayModePopup'`, `'displayROILabels'`, `'displayGyrusSulcusBoundaryCheck'`,
  `'colorbarRightBorder'` (mlrGuiSet.m, mrLoadRetGUI.m:389-454, viewGet clippingOverlayList). In other words, the core GUI knows about
  the plugin's widgets. For the port: **build the GLM_v2 layout as the native layout** and keep the plugin API for genuinely optional extras.

### 5b. Proposed Python plugin API (sketch, not code to ship)
- Discovery: entry points group `mrpytools.plugins` plus directories in a `plugin_paths` pref (a folder containing `<name>_plugin.py`).
  Each plugin exposes `NAME`, `HELP`, and `install(ctx)`. A `selected_plugins` pref is kept, with a dialog under Edit ▸ Select Plugins.
- `ctx` (the equivalent of mlrAdjustGUI):
  - `ctx.menu(path) -> QAction|QMenu`; `ctx.add_menu(label, after=path | first_in=path, callback=, shortcut=, separator=, tag=, checkable=)`;
    `ctx.set(tag_or_path, **props)` (text, enabled, visible, separator, shortcut, callback, `location=`); `ctx.remove(path)` (hide).
  - `ctx.add_control(tag, widget_factory, area='left'|panel_name, row_hint=...)`. Use layout-managed areas rather than absolute
    positions; an optional `geometry=(x,y,w,h)` in normalized units keeps the MATLAB layout reproducible.
  - `ctx.add_panel(name, height_frac)` → dock widget on the right, toggled in the View menu, visibility persisted in view settings.
  - `ctx.add_interrogator(name, fn)`, where the fn signature is `fn(view, overlay_num, scan, x, y, z, rois)`; `ctx.add_colormap(name, fn_or_array)`.
  - `ctx.on(event, fn)` for `base_change`, `cur_base_change`, `new_base`, plus Qt-signal equivalents of the viewSet notifications
    (`scan_changed`, `overlay_changed`, ...) so plugins don't poll.
  - `ctx.controls` → tag registry. This replaces `guidata` field lookup and `getHandle` by tag/label/fullLabel.
- Install order: the core layout first (including GLM_v2 features), then plugins, then restore last-view. Restore should tolerate missing plugin state.
- Port the GLM_v2 interrogators directory idea as "every module in `interrogators/` is registered automatically" (G:274-289).
  In v1, register only `corAnalPlot` and `timecoursePlot`.

## 6. Porting notes and gotchas
- Selection model: the ROI and overlay lists are multi-select. `curROI` and `curOverlay` are **vectors**. With more than one overlay selected,
  the min/max/clipping-list widgets are disabled; alpha still applies to every selected overlay.
- `overlayMin/Max` act on `curClippingOverlay` (the selection in the clipping list), **not** on the current overlay.
  `clipAcrossOverlays` lives on the analysis (`analysis.clipAcrossOverlays`, saved in corAnal.mat = 1 in this session).
- Text edits that are typed outside the slider range extend `overlayRange`, either up (max box) or down (min box).
- Cortical-depth values snap to `round(v*(bins-1))/(bins-1)`, with bins = pref `corticalDepthBins` (default 11, mrGetPref.m:69)
  (viewSet.m:1030,1045). With "Fix Depth Range" on, moving either slider shifts both.
- The default ROI display is 'all perimeter' with labels on, but this session's `mrLastView` has `labelROIs=0`.
- The GLM_v2 axis position is overridden by `anatPosition`. Use `[0.30 0.21 0.69 0.78]` as the image area. In Qt, prefer a splitter:
  a fixed-width left control column (~0.29 W) and a right image + colorbar column.
- Bugs and quirks not worth copying: `figure_ResizeFcn` references an undefined `viewNum` (mrLoadRetGUI.m:147-158; not hooked).
  The setItemProperty error path drops into `keyboard` (mlrAdjustGUI.m:555). `exportAnatomy`/`exportTSeries` are unimplemented.
  Copy/Paste sform insertion order is reversed.
