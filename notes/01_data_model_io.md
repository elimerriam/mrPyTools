# 01 — mrTools data model, file I/O and coordinate transforms (spec for pymrtools)

Source studied: `~/proj/mrTools` (mrLoadRet 4.7, `mrLoadRetVersion.m`), and the example session
(a retinotopy session; tests: `MRPY_TEST_SESSION`). All `file:line` references are relative to `mrTools/mrLoadRet/`
unless prefixed with `mrUtilities/`. Line numbers are from the checked-out copy (viewGet.m 4830 lines,
viewSet.m 2732 lines).

Conventions used below:
* "MATLAB index" = 1-based; "py index" = 0-based. `[]` = MATLAB 0x0 double, `''` = 0x0 char.
* "stored" = a field physically present in a struct; "computed" = derived on the fly in viewGet.

---------------------------------------------------------------------------------------------

## 0. Global state architecture (what a Python port must model)

mrTools keeps everything in a global `MLR` (`mrGlobals.m`). On first use it does
`MLR.homeDir = pwd; [MLR.session, MLR.groups] = loadSession(MLR.homeDir)` (mrGlobals.m), plus
`MLR.views = {}`, `MLR.caches = {}`, `MLR.graphFigure = []`, `MLR.version`.
Other optional MLR fields: `MLR.panels` (GUI panels, saved into `viewSettings.panels`),
`MLR.callbacks`, `MLR.interrogator{viewNum}`, `MLR.defaultInterrogators`, `MLR.colormaps`.

* **Session-level data** (session, groups → scanParams/auxParams) lives in `MLR.session` / `MLR.groups`
  and is persisted in `mrSession.mat`.
* **View-level data** (loaded bases, analyses, ROIs, current selections) lives in
  `MLR.views{viewNum}` and is persisted only in `mrLastView.mat` (plus explicit saves of
  analyses / ROIs / anatomies to their own files).
* `viewGet(view, ...)`: `view` may be a view struct, a viewNum (index into `MLR.views`), or `[]` for
  session-level params (viewGet.m:53-56). `viewSet` always writes back to `MLR.views{viewNum}`
  (viewSet.m:76-85, 2519).

Python recommendation: a `Session` object (session + groups, owns mrSession.mat) and one or more
`View` objects (owns the view struct), with `view_get/view_set` facades that accept the MATLAB param
names (see §1.2) so MATLAB code/knowledge maps 1:1.

---------------------------------------------------------------------------------------------

## 1. The view struct and viewGet / viewSet

### 1.1 View struct fields

Created by `newView.m` (and `makeEmptyView.m`, identical except `prevROIcoords=[]`), then
normalised by `isview.m`.

| field | type / default (newView) | meaning |
|---|---|---|
| viewNum | double scalar | index into MLR.views |
| viewType | 'Volume' | only 'Volume' is supported (viewGet.m:4386-4392 errors otherwise) |
| baseVolumes | `struct([])` → 1xN struct array of base structs (§2.6) | loaded anatomies |
| curBase | `[]` or MATLAB index | current base |
| curGroup | 1 | current group (MATLAB index) |
| curScan | 1 | current scan (MATLAB index); viewGet returns 1 if empty (viewGet.m:4267-4270) |
| analyses | `{}` → 1xN **cell** of analysis structs | analyses of the *current group* |
| curAnalysis | `[]` | |
| ROIs | `struct([])` → 1xN struct array | loaded ROIs |
| curROI | `[]` | |
| prevROIcoords | `''` (newView.m) / `[]` (makeEmptyView) | undo buffer for ROI edits; `''` means "never set" |
| showROIs | 'all' (mrOpenWindow then sets 'all perimeter') | one of all, selected, all perimeter, selected perimeter, group, group perimeter, hide (viewSet.m:~1993) |
| labelROIs | 0 (isview optional) | |
| roiGroup | `{}` | cellstr of ROI names in the "group" |
| figure | `[]` (handle; saved as figure *number* in mrLastView, mrSaveView.m:40) | |
| curslice | struct `.baseCoords`, `.overlayCoords` (both `[]`) | cached coords of displayed slice (big; written to mrLastView) |
| loadedAnalyses | `{}` (isview optional) | 1xnGroups cell; element g = cell of analyses stashed when leaving group g |
| groupScanNum | `[]` (isview optional) | 1xnGroups double; last curScan per group |
| groupSettings | `[]` (isview optional) | 1xnGroups struct array with field `curAnalysis` |
| displayGyrusSulcusBoundary | 0 (isview optional) | |

`isview.m:22-35` — with 2 outputs required = {viewNum, viewType, baseVolumes, curBase, curGroup,
analyses, curAnalysis, ROIs, curROI, prevROIcoords, showROIs, figure, curslice, curScan}; optional
defaults: loadedAnalyses `{}`, groupScanNum `[]`, labelROIs 0, roiGroup `{}`, groupSettings `[]`,
displayGyrusSulcusBoundary 0. With exactly 2 outputs it **removes unknown fields**
(isview.m:79-86); `orderfields` is applied (alphabetical field order).

Group switching (viewSet 'curGroup', viewSet.m:113-180): current `view.analyses` are stashed into
`view.loadedAnalyses{oldGroup}`, `groupSettings(oldGroup).curAnalysis` and `groupScanNum(oldGroup)`
are saved, then analyses of the new group are re-installed from `loadedAnalyses{newGroup}`
(each through viewSet 'newAnalysis', i.e. reconciled) and that cache slot cleared.

### 1.2 Param-name normalisation rules

* `viewGet`: `switch lower(param)` (viewGet.m:60). Matching is **case-insensitive exact match**
  against the listed aliases. No stripping of spaces/underscores. Any name not matched falls to
  `volumeGet` (viewGet.m:4380-4393; only when `view` non-empty and viewType 'volume'), which
  prints "Invalid parameter" and returns `[]` for unknown names.
* `viewSet`: `switch lower(param)` (viewSet.m:87); unknown → `mrWarnDlg` (viewSet.m:2516).
* `viewGet(v,'name','help')` prints help (parses the source comments).
* Optional trailing args: empty `[]` means "use current". Helpers:
  `getGroup` (viewGet.m:4681, accepts group *name* too), `getScanAndGroup` (4700; defaults curScan /
  curGroup; group may be a name), `getBaseNum` (4729; default curBase), `getRoiNum` (4747; default
  curROI; accepts ROI name).
* Most getters range-check and return `[]` when out of range (never throw).

Python: implement `view_get(view, param, *args)` with a dict mapping every lowercase alias → handler.

### 1.3 viewGet parameter table

Legend: **S** = stored (returns a field), **C** = computed, **G** = reads GUI handles (Python: GUI
state), **F** = reads files. `[x]` = optional arg. Aliases separated by `/`.

#### Session / directories (view may be `[]`)
| param (aliases) | line | S/C | meaning |
|---|---|---|---|
| view | 62 | S | the view struct, or `MLR.views{n}` if viewNum given |
| viewtype / type | 72 | S | view.viewType |
| viewnums | 75 | C | indices of valid views |
| viewnum | 84 | S | view.viewNum |
| subject, sessiondescription, operator, magnet, coil, protocol | 87-104 | S | `MLR.session.<subject/description/operator/magnet/coil/protocol>` |
| homedir / homedirectory / sessiondirectory | 107 | S | MLR.homeDir |
| anatomydir | 110 | C | `<home>/Anatomy` (**mkdir if missing**) |
| datadir [g] | 117 | C | `<home>/<groupName>` (**mkdir if missing**) |
| roidir | 137 | C | `<home>/ROIs` (**mkdir**) |
| etcdir | 144 | C | `fileparts(datadir(group 1))/Etc` if it exists else `[]` (note: calls datadir(1) ⇒ **creates Raw/**) |
| tseriesdir [g] | 186 | C | `<datadir>/TSeries` (**mkdir**) |
| analysisdir [g] [a] | 205 | C | `<datadir>/<analysis.type>` (**mkdir**) |
| overlaydir | 241 | C | = analysisdir |
| loadedanalyses [g] | 150 | S | view.loadedAnalyses{g} |
| groupscannum [g] | 167 | S | view.groupScanNum(g), default 1 |

#### Group
| param | line | S/C | meaning |
|---|---|---|---|
| numberofgroups / numgroups / ngroups | 245 | C | length(MLR.groups) |
| groupnames | 248 | C | `{MLR.groups.name}` |
| currentgroup / curgroup / selectedgroup | 251 | S | view.curGroup |
| group [g] | 254 | S | MLR.groups(g) |
| groupname [g or name] | 268 | S | group name |
| groupnum name | 286 | C | index of group name (or validated number) |

#### Scan (args `[scanNum],[groupNum]` unless noted)
| param | line | S/C | meaning |
|---|---|---|---|
| nscans / numberofscans / numscans [g] | 302 | C | length(groups(g).scanParams) |
| scanparams s g | 313 | S | scanParams(s) struct |
| auxparams s g | 323 | S | auxParams(s) struct |
| auxparam name s g [fhandle] [removeEmpties] | 392 | C | auxParams(s).(name); if empty, recursively collects from originalScanNum (cell, one per original) |
| stimfile s g [removeEmpties] | 332 | F | loads stimfiles (`Etc/<stimFileName>`), adds `.filetype` ('eventtimes','afni','mgl','stimvol','unknown') and `.filename` |
| stimfilename s g | 347 | C | cell of full paths `Etc/<stimFileName>` (falls back to original scans) |
| fidinfo, fidfilename | 361, 378 | F | Varian `Pre/<fidFilename>` info |
| totalframes | 462 | S | scanParams.totalFrames (frames in file) |
| junkframestotal / totaljunkedframes | 472 | S/C | scanParams.totalJunkedFrames, else zeros(1,nOriginal) — frames already junked upstream |
| junkframes | 493 | S | scanParams.junkFrames (frames still to skip at analysis time) |
| nframes / numframes / nvolumes / numvolumes | 503 | S | scanParams.nFrames (frames to use) |
| frameperiod | 513 | S | scanParams.framePeriod (s); not necessarily TR |
| tseriespathstr / tseriespath | 529 | C | `<tseriesdir(g)>/<fileName>` |
| tseriesfile | 542 | S | scanParams.fileName |
| scannum filename [g] | 551 | C | [scanNum,groupNum] matching fileName (extension ignored); returns 2 outputs |
| scannumfromdescription str [g] [searchType] | 607 | C | scans whose description matches ('anywhere' default, 'exact', 'regexp', …) |
| concatinfo | 671 | F | `concatInfo` variable from `TSeries/<file>.mat` |
| stimfileold, stimfilenameold | 683, 716 | F | legacy versions |
| mousedownscancoords / mousedownbasecoords | 753, 763 | S | MLR.interrogator{viewNum} fields |
| spikeinfo | 773 | S | auxParams.spikeinfo if filename matches |
| eyepos, eyeposfilename | 788, 808 | F | eye-position files in Etc |
| 3d | 840 | F | from DICOM header MRAcquisitionType |
| tr | 870 | F | DICOM RepetitionTime/1000 |
| dicom | 897 | F/S | auxParams.dicomInfo, else reads `TSeries/<file>-header.txt` |
| dicomname | 915 | C | `<tseries>-header.txt` path(s), recursing to originals |
| originalscannum | 937 | C | [scans, groups] of originals (resolved by originalFileName/originalGroupName through 'scannum'); only existing scans returned |
| originalfilename | 950 | S | scanParams.originalFileName (cell) — `[]` if equal to fileName |
| originalgroupname | 967 | S | scanParams.originalGroupName (cell) — `[]` if originalFileName==fileName |
| transforms | 984 | F | `transforms` var from `TSeries/<file>.mat` (motion comp) |
| params | 996 | F | whole `TSeries/<file>.mat` struct |
| niftihdr | 1005 | S | scanParams.niftiHdr |
| sformcode / scansformcode | 1016 | S | niftiHdr.sform_code |
| scanqformcode | 1027 | S | niftiHdr.qform_code |
| scanvol2tal / scanvol2mag | 1038 / 1048 | S | scanParams.vol2tal / vol2mag |
| scan2tal | 1058 | C | §4 |
| scan2mag / scanxform | 1081 | C | §4 (scanxform = scan2mag without shiftOrigin) |
| scan2roi [r] [s] [g] | 1125 | C | §4 |
| scan2scan [sFrom] [gFrom] [sTo] [gTo] | 1212 | C | §4 |
| scanqform / scansform | 1321 / 1331 | S | niftiHdr.qform44 / (sform44 if sform_code≠0 else qform44) |
| scanvoxelsize | 1368 | S | scanParams.voxelSize |
| scandims | 1378 | S | scanParams.dataSize |
| description | 1388 | S | scanParams.description |
| tseriessize (volumeGet) | 4417 | C | [dataSize nFrames] |
| datasize / dims (volumeGet) | 4431 | S | scanParams.dataSize |
| slicedims, nslices (volumeGet) | 4444, 4459 | C | dataSize(1:2), dataSize(3) |
| sliceorder, slicetimes (volumeGet) | 4470, 4509 | C | site-pref dependent; default 1:nslices; sliceTimes(order)=(0:n-1)/n |

#### Base anatomy (args `[baseNum]`)
| param | line | S/C | meaning |
|---|---|---|---|
| numberofbasevolumes / numbase | 1400 | C | length(view.baseVolumes) |
| curbase / currentbase | 1403 | S | view.curBase |
| displaygyrussulcusboundary | 1406 | S | view field, default 0 |
| basenum name | 1414 | C | index by name |
| basevolume / baseanatomy | 1425 | S | baseVolumes(b) |
| currentbasename / curbasename | 1439 | C | name or 'NoBase' |
| basenames | 1448 | C | `{baseVolumes.name}` |
| basename, basedata, basehdr, basehandle, surfaceroihandle | 1461-1495 | S | .name, .data, .hdr, .h, .hROI (handles → [] if stale) |
| base | 1502 | S+validate | baseVolumes(b) passed through `isbase` (adds defaults, strips unknown fields) |
| basecoordmappath [b] | 1510 | S/C | coordMap.path; if dir missing, searches `mrGetPref('volumeDirectory')` for subject dir / surfRelax dirs containing innerCoordsFileName |
| basecoordmap [b] [corticalDepths] | 1584 | C | coordMap with `.coords(:,:,:,:,k) = inner + d_k*(outer-inner)` for d = 0:1/(bins-1):1 (bins = pref corticalDepthBins, default 11); sets `.corticalDepths` |
| basesurface [b] [depth] | 1611 | C | display mesh: vtcs = innerVtcs + mean(depth)*(outerVtcs-innerVtcs), columns swapped [2 1 3]; .tris |
| basesurfacecoords [b] [depth] | 1653 | C | same but from innerCoords/outerCoords (bug: tests `outerVtcs` field) |
| baseclip, baserange, basegamma, basealpha, baseoverlay, baseoverlayalpha, basetype, basedisplayoverlay, basemultidisplay, basemultidisplaycontours, basemultiaxis, basetilt | 1699-1900 | S | same-named base fields (`range`,`gamma`,…, `type` 0/1/2) |
| baserotate | 1706 | S | `.rotate` for flats or single-axis volumes, else `.surfaceRotate` |
| rotate | 1719 | S | current base `.rotate` if baseType≤1 else 0 |
| rotatesurface / surfacerotate | 1733 | S | `.surfaceRotate` for surfaces / multi-axis volumes |
| basecurslice / baseslice / curslice / currentslice | 1752 | C | curCoords(baseSliceIndex), default 1 |
| baserawslice orient slice [b] | 1762 | C | squeeze(data(slice,:,:)) etc. |
| basecorticaldepth / corticaldepth / curcorticaldepth | 1795 | S | sort(curCorticalDepth) (1x2 [min max]) |
| corticalmindepth / …, corticalmaxdepth / … | 1804, 1813 | C | min / max of curCorticalDepth |
| basesliceorientation / sliceorientation | 1822 | S | `.sliceOrientation` (1 sag, 2 cor, 3 axial) |
| basesurfacedims | 1910 | C | coordMap.dims([2 1 3]) for surfaces |
| basedims | 1922 | C | size(data) padded with 1 to 3 dims |
| basecurcoords / curcoords / currentcoordinates | 1934 | S | `.curCoords` (3-vector) |
| base2tal, base2mag / basexform, base2base, base2scan, base2roi | 1944-2226 | C | §4 |
| basevol2tal, basevol2mag | 2227, 2236 | S | base.vol2tal / vol2mag |
| basesform, baseqform, basesformcode | 2245-2280 | S | hdr.sform44 / qform44 / sform_code (eye(4)/[] if no base) |
| basevolpermutation | 2281 | S | base.permutationMatrix (eye(3) if none) |
| basesliceindex | 2290 | C | surfaces→1, flats→3, else index of max(permutation*e_orient) |
| basevoxelsize | 2318 | S | hdr.pixdim([2 3 4])' |

#### ROI (args `[roiNum]`, may be name)
| param | line | S/C | meaning |
|---|---|---|---|
| visiblerois | 2326 | C | from showROIs: all (current drawn last) / selected / group |
| showrois, labelrois | 2347, 2350 | S | view fields |
| numberofrois / numrois / nrois | 2355 | C | |
| currentroi / currentroinum / curroi | 2358 | S | view.curROI |
| roigroup / currentroigroup | 2361 | C | ROI indices whose names are in view.roiGroup |
| roigroupnames / currentroigroupnames | 2372 | S | view.roiGroup (repairs numeric legacy) |
| roinum name | 2390 | C | index (last match if duplicate) |
| roi | 2423 | S | ROIs(r) |
| roinames, roiname | 2430, 2443 | S | names |
| roicoords | 2470 | S | 4xN (or 3xN) MATLAB-index coords in ROI voxel space |
| prevroicoords | 2477 | S | view.prevROIcoords |
| roicolor, roicolorrgb | 2480, 2487 | S/C | color name; RGB via color2RGB |
| roivol2mag, roivol2tal, roisformcode | 2497-2515 | S | ROI fields |
| roi2mag / roixform, roi2tal, roi2roi | 2525-2686 | C | §4 |
| roinotes, roicreatedby, roicreatedonbase, roidisplayonbase, roicreatedfromsession, roibranchnum, roisubjectid, roivoxelsize, roidate | 2687-2776 | S | ROI fields ('' if out of range) |
| roivolume | 2757 | C | prod(voxelSize)*nCoords |

#### Caches (Python: replace with own LRU)
roicacheid / roicache (2777/2819), basecacheid / basecache (2828/2875), overlaycacheid / overlaycache
(2884/2979). IDs are strings built from base name, slice, rotate, ROI names/sizes, overlay clip/range etc.

#### Analysis (args `[analysisNum]` within current group unless groupNum given)
| param | line | S/C | meaning |
|---|---|---|---|
| numberofanalyses / nanalyses / numanalyses [g] | 2994 | C | length(view.analyses) or loadedAnalyses{g} |
| currentanalysis / curanalysis | 3010 | S | view.curAnalysis |
| analysisnum name | 3013 | C | |
| analysis [a] [g] | 3023 | S | view.analyses{a} (or loadedAnalyses{g}{a}) |
| d [scan] [a] | 3051 | S | analyses{a}.d{scan} |
| analysisnames [g], analysisname | 3080, 3101 | S | |
| analysistypes, analysistype | 3117, 3127 | S | `.type` |
| analysisgroupname, analysisfunction, analysisreconcilefunction / reconcilefunction, analysismergefunction / mergefunction, analysisguifunction, analysisparams, analysisdata, analysisdate | 3143-3258 | S | `.groupName .function .reconcileFunction .mergeFunction .guiFunction .params .d .date` |
| overlayinterpfunction | 3271 | S | `.overlayInterpFunction` if present (e.g. 'corAnalInterp') else [] |
| coranal, coranalparams | 4163, 4179 | C | first analysis of type 'corAnal' (current if it is one), its params |
| co, amp, ph | 4185-4202 | C | overlay named co/amp/ph |
| ncycles, detrend, spatialnorm, trigonometricfunction scan | 4203-4262 | S | from corAnal params (per scan; default trig 'Sine') |
| clipacrossoverlays [a] | 4364 | S | analysis.clipAcrossOverlays |

#### Overlay (args `[overlayNum],[analysisNum]`; overlayNum may be a vector for multi-overlay)
| param | line | S/C | meaning |
|---|---|---|---|
| overlays [a] | 3293 | S | struct array |
| numberofoverlays / numoverlays / noverlays | 3309 | C | |
| currentoverlay / curoverlay [a] | 3325 | S | analysis.curOverlay (may be vector) |
| curclippingoverlay / currentclippingoverlay | 3342 | G | |
| clippingoverlaylist | 3367 | G/C | |
| overlaynum name(s) [a] | 3391 | C | |
| overlay [o] [a] | 3418 | S | overlays(o) |
| overlaynames, overlayname, overlaytype | 3453-3533 | S | `.name`, `.type` |
| overlayxform scan | 3534 | C | = scanxform(scan) |
| overlaydataval x y s | 3541 | S | data{curScan}(x,y,s) of current overlay |
| overlaydata scan [o] [a] | 3554 | S | data{scan}; vector o → 4D; scan [] → all; missing → NaN(scanDims) |
| maxoverlaydata, minoverlaydata [o] [a] [scans] | 3620, 3658 | C | |
| overlaydims scan | 3696 | C | size(data{scan}) |
| overlayclip | 3731 | S | `.clip` [min max] |
| alphaoverlay [o] | 3763 | S | `.alphaOverlay` (name of overlay used as alpha) |
| alphaoverlayexponent | 3783 | S | `.alphaOverlayExponent` |
| overlaycmap | 3799 | S | `.colormap` 256x3 |
| overlayctype | 3831 | S | `.colormapType` (default 'normal') |
| overlayrange | 3867 | S | `.range` |
| overlaycolorrange | 3900 | S | `.colorRange` (falls back to range) |
| overlayalpha | 3937 | S | `.alpha` |
| overlaydate | 3969 | S | `.date` |
| interrogator | 4001 | S | `.interrogator` (function name string) |
| overlaygroupname | 4033 | S | `.groupName` |
| overlayparams, overlayreconcilefunction, overlaymergefunction | 4065-4162 | S | `.params .reconcileFunction .mergeFunction` |
| alpha [o] | 4271 | G/S | alpha slider or overlay `.alpha` |
| overlaymin, overlaymax [name] | 4292, 4316 | G/S | slider or `.clip(1)/.clip(2)` |

#### GUI / misc
fignum / figurenumber (4264, view.figure), curscan / currentscan (4267), cursliceoverlaycoords /
curslicebasecoords (4341/4344, view.curslice.*), defaultinterrogators (4347), colormaps (4355),
colorblending (4376, G), panelhandle (volumeGet, MLR.panels), callback (volumeGet, MLR.callbacks).

### 1.4 viewSet parameter list (viewSet.m)

All case-insensitive. Side effects on GUI via mlrGuiSet are omitted. "saves" = calls saveSession.

* Session/group: homedir… (90), viewtype/type (95), currentscan/curscan (102), currentgroup/curgroup
  (113, see §1.1), loadedanalyses val g (181), groupscannum val g (189), renamegroup name [g] (199;
  **moves directory**), groupname (233; = set current group by name), newgroup name (238; validates
  with isgroup, mkdir `<g>/TSeries`, saves), deletegroup g (280; refuses 'Raw'; saves).
* Scan: stimfilename val s g (360; saves), eyepos (374), auxparam name val s g (388; field name passed
  through fixBadChars; *not* saved automatically), spikeinfo (405), frameperiod (413), niftihdr (421),
  scanparams sp s g (429; must pass isscan), scanvol2tal / scanvol2mag (440/454, 4x4 check),
  scanxform (468; sets sform44 and sform_code=1), base2scan M (482; sets **base** sform =
  scan2mag*M*inv(shiftOriginXform), code 1), scan2base M (493; sets **scan** sform =
  base2mag*M*inv(shiftOriginXform), code 1), scansform/sform (504; also resets pixdim(2:4) and voxelSize
  from QR of the matrix), sformcode/scansformcode (528), scanvoxelsize (535), newscan / updatescan
  (543-669, §5.3), deletescan (670; saves).
* Base: newbase (702; isbase-validated, name-uniqueness dialog, becomes current), deletebase (771),
  currentbase/curbase/curanat (794; restores sliceOrientation/rotate/corticalDepth from base fields),
  displaygyrussulcusboundary (880), basecurslice/baseslice/curslice/currentslice (886; writes
  curCoords(sliceIndex)), basesliceorientation/sliceorientation/basesliceindex (914), baserotate/rotate
  (963), basetilt/tilt (984), basecorticaldepth/corticaldepth/curcorticaldepth (998),
  basecorticalmindepth/… (1022), basecorticalmaxdepth/… (1037) (both quantise:
  `round(v*(bins-1))/(bins-1)` and write curCorticalDepth(1)/(2)), basecurcoords/curcoords (1052),
  basecoordmappath (1066), basecoordmap (1074), basemin/basemax (1083/1090 → clip(1)/(2)), baserange
  (1097), base (1105), basegamma (1113), baseoverlay (1125), baseoverlayalpha (1136), basealpha (1144),
  basehandle (1152 → .h), surfaceroihandle (1160 → .hROI), basemultidisplay (1168),
  basemultidisplaycontours (1175), basemultiaxis (1182), basedisplayoverlay (1195), basevol2mag (1202),
  basevol2tal (1210), basetalinfo (1218 → .talInfo), basexform (1226; sform + code 1), basesform
  (1244; keeps code, resets pixdim from QR), basesformcode (1275), basename (1281).
* Analysis: newanalysis (1292, §2.4), interrogator (1363), deleteanalysis (1375), currentanalysis /
  curanalysis (1394), analysisinterrogator (1423), clipacrossoverlays (1436), analysisname (1448),
  analysisguifunction (1459), analysismergefunction (1469), analysisreconcilefunction (1479),
  analysistype (1490), newd d scan [a] (1504 → analyses{a}.d{scan}).
* Overlay: newoverlay (1524, §2.5), deleteoverlay (1670), currentoverlay/curoverlay (1697),
  overlaydatareplace (1759 → data{scan}), overlayname (1789), overlaytype (1803), overlaycmap name
  (1816; evaluates a colormap function, stores 256x3), overlaymin / overlaymax (1830/1852 → clip),
  overlayrange (1901), overlaycolorrange (1922), alpha (1938), alphaoverlay (1956; stores the *name*),
  alphaoverlayexponent (1971).
* ROI: showrois (1990), roigroup (1997), labelrois (2002), newroi roi [replace] (2006; isroi-validated,
  unique-name dialog, appended to roiGroup), deleteroi (2073), currentroi/curroi/selectedroi (2102),
  roicoords (2118; also sets `.date = datestr(now)`), prevroicoords (2130), roicolor, roinotes,
  roivol2mag, roivol2tal, roisformcode, roixform, roivoxelsize, roicreatedby, roibranchnum,
  roicreatedonbase, roicreatedfromsession, roidisplayonbase, roisubjectid, roiname (2134-2328).
* Caches/GUI: roicache, basecache, overlaycache (2329-2406; 'init', 'clear', add), figure (2407),
  curslicebasecoords (2411), cursliceoverlaycoords (2415), defaultinterrogators (2419), colormaps
  (2447), callback (2474; names baseChange/curBaseChange/newBase).

`reconcileAnalyses` (viewSet.m:2526) is called after newscan/deletescan: re-runs every analysis'
reconcileFunction and each overlay's reconcileFunction.

---------------------------------------------------------------------------------------------

## 2. On-disk formats

### 2.1 Directory layout

```
<session>/mrSession.mat            session + groups (saveSession)
<session>/mrLastView.mat           view + viewSettings (mrSaveView, on quit)
<session>/Anatomy/<name>.{img,hdr|nii} + <name>.mat   base anatomies (saveAnat)
<session>/<Group>/TSeries/<file>.{img,hdr|nii}         scans; optional <file>.mat sidecar
<session>/<Group>/TSeries/<file>-header.txt            optional DICOM header text
<session>/<Group>/<analysis.type>/<analysisName>.mat   analyses (saveAnalysis)
<session>/ROIs/<roiName>.mat                           ROIs (saveROI)
<session>/Etc/                                         stimfiles, eyepos
<session>/Pre/                                         Varian fid (optional)
```
Group directory name == group name; no other registry.

**Missing group directories (e.g. Raw/, MotionComp/ pruned in the example):** nothing checks for them at
load. All scan metadata comes from mrSession.mat, so nScans, descriptions, originalFileName chains,
transforms, etc. still work. Failures are lazy: `loadTSeries` errors "File … not found"
(File/loadTSeries.m), `dicomname`/`concatinfo`/`params` return empty. **Side effect**: viewGet
'datadir'/'tseriesdir'/'etcdir' call `mkdir` and silently recreate empty `Raw/` and `Raw/TSeries`
(viewGet.m:133-135, 146, 198-200). Python should *not* mkdir on read; mark scans whose file is missing
as "unavailable" but preserve their scanParams verbatim on write.

### 2.2 mrSession.mat

Written by `saveSession.m:34`: `save(pathStr,'session','groups')` — no version flag ⇒ MATLAB's
default MAT format (v7, compressed; example header "MATLAB 5.0 MAT-file, Platform: MACI64").
`mrInit.m:268/276` and `makeEmptyMLRDir.m:98` likewise. Loaded by `loadSession.m` which passes every
scanParams through `isscan` (2-output form → fills optional defaults, orderfields) (loadSession.m:47-55).

`session` (1x1 struct):
| field | type | example |
|---|---|---|
| mrLoadRetVersion | double | 4.7 |
| description | char | 'classical otopy' |
| subject | char | 's0123' |
| operator | char | 'XY' |
| magnet | char | 'SIEMENS Investigational_Device_7T …' |
| coil | char | 'LifeService' |
| protocol | char | '<pulseSequence>: <pulseSequenceText>' |

`groups` (1xG **struct array**, fields in alphabetical order `auxParams, name, scanParams`):
| field | type |
|---|---|
| name | char |
| scanParams | 1xN struct array (or `[]` for an empty group) |
| auxParams | 1xN struct array (or `[]`); fields free-form |

`scanParams(s)` — required by `isscan.m:24-42`, all present after load:
| field | type | notes |
|---|---|---|
| dataSize | 1x3 double | hdr.dim(2:4)' (x,y,z) |
| description | char | |
| fileName | char | file name only (no path), incl. extension (.img/.nii) |
| fileType | char | 'Nifti' |
| framePeriod | double | seconds |
| junkFrames | double | frames to discard at analysis time |
| nFrames | double | frames used (normally totalFrames-junkFrames) |
| niftiHdr | 1x1 struct | see below |
| originalFileName | 1xK cell of char (or `[]`) | provenance chain (Raw file names) |
| originalGroupName | 1xK cell of char (or `[]`) | |
| totalFrames | double | hdr.dim(5) |
| totalJunkedFrames | double vector or `[]` | frames already removed upstream (per original) |
| vol2mag | 4x4 double or `[]` | canonical-volume vox→magnet (from mrAlign) |
| vol2tal | 4x4 double or `[]` | canonical-volume vox→Talairach |
| voxelSize | 1x3 double | hdr.pixdim(2:4)' |

isscan optional defaults (isscan.m:27-31): originalGroupName `[]`, originalFileName = fileName,
totalJunkedFrames `[]`, vol2tal `[]`, vol2mag `[]`. **Any extra field makes isscan return false**
(isscan.m:76-83: unknown field ⇒ tf=false; loadSession then warns "Scan i in group g is invalid") — do
not add fields to scanParams; put extras in auxParams.

`niftiHdr` (as produced by `mlrImageReadNiftiHeader`/cbiReadNiftiHeader; field order as on disk):
sizeof_hdr, dim_info (1x1 char), dim (8x1), intent_ps (3x1), intent_code, endian ('l'/'b'), datatype,
matlab_datatype (char e.g. 'float32'), bitpix, slice_start, slice_end, pixdim (8x1), vox_offset,
scl_slope, scl_inter, slice_code, xyzt_units, cal_max, cal_min, slice_duration, toffset, descrip
(**1x80 char**), aux_file (**1x24 char**), qform_code, sform_code, quatern_b/c/d, qoffset_x/y/z,
srow_x/y/z (1x4), intent_name (**1x16 char**), magic (char; 0x0 in example), qform44 (4x4),
sform44 (4x4), single_file, hdr_name, img_name (absolute paths at creation time — stale, ignore). All
numerics are MATLAB double (stored on disk with integer compression, see §3). `dim` and `pixdim` are
**column** vectors (8x1). cbiWriteNiftiHeader requires descrip=80, aux_file=24, intent_name=16,
magic=4 bytes, srow_*=4 floats (mrUtilities/File/Nifti/cbiWriteNiftiHeader.m:142-166) — so preserve
these lengths when writing.

`auxParams(s)`: arbitrary. Seen: Raw → `dicomInfo` (struct); others → `auxParams` (=1, dummy created
by viewSet newScan, viewSet.m:622), `stimFileName` (char/`[]`/cell), `volTrigRatio`, `tSense`,
`fidFilename` (cells). Note: when the first scan is added the struct gets a dummy field
`auxParams=1`; later scans copy the field set with empty values (viewSet.m:626-636). All elements of a
struct array share fields, so adding a field to one scan adds it (empty) to all.

### 2.3 TSeries files

NIfTI-1 (.img/.hdr pair `ni1` with vox_offset 0, or .nii `n+1` with vox_offset 352), written by
`cbiWriteNifti(path, single(tseries), hdr, 'float32')` (File/saveNewTSeries.m:71). Data dims
x,y,z,t. Optional sidecar `TSeries/<stem>.mat` containing (by analysis):
averageTSeries → `evalstr, params, tseriesFileName` (Analysis/AverageTSeries/averageTSeries.m:251);
motionComp → `+transforms` (MotionComp/motionComp.m:317); concatTSeries → `evalstr, params, concatInfo`
(ConcatTSeries/concatTSeries.m:483). **Name collision**: `loadAnat` also treats `<stem>.mat` with a
`base` variable as the anatomy sidecar. In the example both Averages and Retinotopy sidecars contain
*only* a `base` struct (the user loaded the tseries as an anatomy and saved it), so the averaging
params were overwritten. Python must tolerate either content.

### 2.4 Analysis .mat

* Path: `<session>/<groupName>/<analysis.type>/<analysisName>.mat` (saveAnalysis.m:35-37; dir from
  viewGet 'analysisdir' = datadir/analysis.type).
* Contains **one variable named `fixBadChars(analysisName)`** holding the analysis struct
  (saveAnalysis.m:176-192). `save` with no flag (v7) unless >2 GB → `-v7.3` (HDF5).
* On load (loadAnalysis.m:92-99) the **first variable** is taken and `analysis.name` is overwritten
  with the *variable name* (or the name argument). Then `viewSet 'newAnalysis'`.
* Overwrite policy (pref overwritePolicy: Ask/Merge/Rename/Overwrite) — Merge reloads the old file,
  reconciles and calls mergeFunction / overlay mergeFunction (saveAnalysis.m:41-160).

Analysis struct (example `corAnal`, fields alphabetical via orderfields):
| field | type | required? (isanalysis 2-out) / default |
|---|---|---|
| name | char | **required** |
| groupName | char | **required**; must equal current group name else warning |
| function | char | `[]` |
| guiFunction | char | `[]` |
| params | struct | `[]` (reconciled on install) |
| date | char (datestr) | datestr(now) |
| type | char | = name (dir name!) |
| overlays | 1xK struct array | `[]` |
| curOverlay | double (may be vector) | `[]` |
| reconcileFunction | char | 'defaultReconcileParams' |
| mergeFunction | char | 'defaultMergeParams' |
| d | 1xnScans cell (per-scan non-overlay results) | `[]` |
| clipAcrossOverlays | double 0/1 | 1 (0 if type glmAnal/glmAnalStats) |
| overlayInterpFunction | char | optional, not defaulted (e.g. 'corAnalInterp') |

(isanalysis.m:47-95). viewSet 'newAnalysis' (viewSet.m:1311-1362): validates, reconciles params
(`feval(reconcileFunction, groupName, params[, d])`), replaces an existing analysis of the same
*name*, strips overlays then re-adds them through 'newOverlay', sets curOverlay.

### 2.5 Overlay struct

isoverlay.m: 2-output required = {groupName, name, params, range}; defaults: function 'unknown',
date now, type = name, alpha 1, clip = range, colorRange = range, colormap jet(256),
interrogator 'timecoursePlot', reconcileFunction 'defaultReconcileParams', mergeFunction
'defaultMergeParams', colormapType 'normal', data `[]`, alphaOverlay `[]`, alphaOverlayExponent 1.
Fix-ups: range empty or not 1x2 → [-1 1]; clip/colorRange not 1x2 → range; pref
overlayRangeBehaviour 'New' widens range to include clip. orderfields applied.

Example overlay fields (corAnal 'co'): alpha 1, alphaOverlay `[]`, alphaOverlayExponent 1, clip
[0.3 1], colorRange [0 1], colormap 256x3 double, colormapType 'normal', data **1xnScans cell** each
dataSize (168x204x54) double or `[]`, date, function 'corAnal', groupName, interrogator 'corAnalPlot',
mergeFunction 'corAnalMergeParams', name 'co', params (struct with per-scan arrays/cells: groupName,
recompute, ncycles, detrend{}, trigonometricFunction{}, spatialnorm{}, tseriesfile{}), range [0 1],
reconcileFunction 'corAnalReconcileParams', type 'co'.

viewSet 'newOverlay' (viewSet.m:1524-1668): reconcile → **data cast to single if pref defaultPrecision
== 'single'** (default 'double', viewSet.m:1587-1591); length(data) must equal nScans; each non-empty
data{s} must match scanDims (2-D padded to [x y 1]); same-name overlay with identical params is
merged per scan.

**Reconciliation is by tseries file name**, not scan index: defaultReconcileParams maps
`params.tseriesFile{i}` → current scan number via viewGet 'scanNum' and reorders data; corAnal uses
`params.tseriesfile` (lower-case f). Scans no longer present are dropped. Python must implement
reconcile for at least defaultReconcileParams and corAnalReconcileParams (Analysis/... ).

### 2.6 Base anatomy: NIfTI + `<name>.mat`

Writer `saveAnat.m:84-111`: path `Anatomy/<baseName><niftiFileExtension>` (pref, default '.img');
`cbiWriteNifti(path, base.data, base.hdr, 'float32')` then `save <stem>.mat base` with
**`base.data = []` and `base.hdr = []`** (the base struct is obtained through viewGet 'base' = isbase-
validated). No version flag (v7).

Reader `loadAnat.m`:
1. `hdr = mlrImageHeaderLoad` → nifti header; 4-D asks for a frame or mean (dialog).
2. `[vol,hdr] = mlrImageLoad` (cbiReadNifti: applies scl_slope/inter; **int16 value -32768 → NaN**;
   un-does the "1-D curvature" reshape, see §6).
3. If `<stem>.mat` has `base`, start from it (loadAnat.m:139-146).
4. If `base.type` missing or 0 (volume): **reorient to LPI**: `[vol hdr base.xformFromOriginal] =
   mlrImageOrient('LPI',vol,hdr)`; `base.originalOrient` = e.g. 'RIA'; permutationMatrix = eye(3);
   default `rotate=90` and `curCoords=ceil(size/2)` if missing (loadAnat.m:151-171). Otherwise
   (flat/surface) `permutationMatrix = getPermutationMatrix(hdr)`.
5. `base.name = <file stem>`, `base.data = vol`, `base.hdr = hdr`, `viewSet 'newBase'` → isbase.

isbase.m (2-output) required = {data, hdr, name, permutationMatrix}; defaults:
range [min max of data], clip = histogram-based defaultClip (isbase.m:158-174), coordMap `[]`,
rotate 0, surfaceRotate 0, tilt 0, curCoords `[]`, sliceOrientation `[]`, type `[]` (→
`~isempty(coordMap)` i.e. 0/1, isbase.m:143), gamma 1, vol2tal `[]`, vol2mag `[]`, talInfo `[]`,
originalOrient `[]`, xformFromOriginal `[]`, alpha 1, displayOverlay true, multiDisplay false,
multiDisplayContours false, multiAxis 0, overlay `[]`, overlayAlpha 0.5, overlays `{}`,
curCorticalDepth `[]`, h `[]`, plane `[]`, fascicles `[]`, hROI `[]`. Unknown fields are
**removed**; legacy `talPoints`→`talInfo`; legacy `curSlice` converted to curCoords; coordMap
validated/upgraded (validateCoordMap, isbase.m:176-258); `base.name = getLastDir(name)`.
(The 1-output form is buggy: `'multiAxis''overlay'` concatenates into one bogus name, so
`isbase(b)` with one output always returns false.)

Base struct fields as seen on disk (32 fields, alphabetical): alpha, clip, coordMap, curCoords,
curCorticalDepth, data, displayOverlay, fascicles, gamma, h, hROI, hdr, multiAxis, multiDisplay,
multiDisplayContours, name, originalOrient, overlay, overlayAlpha, overlays, permutationMatrix, plane,
range, rotate, sliceOrientation, surfaceRotate, talInfo, tilt, type, vol2mag, vol2tal,
xformFromOriginal. Types: `type` is **logical** false for volumes saved by some paths but **double**
1/2 for flats/surfaces; displayOverlay/multiDisplay* logical; others double/char.

**The `h` problem**: `h` (and `hROI`) hold MATLAB graphics objects
(`matlab.graphics.primitive.Image` for flats, `…Patch` for surfaces). When non-empty, MATLAB stores them
as MCOS opaque objects with a `__function_workspace__` variable (seen in both flat and surface .mat
files and in mrLastView.mat). scipy loads them as `MatlabOpaque` and **cannot write them**. MATLAB
itself treats a stale handle as empty (viewGet 'basehandle' → `[]` if `~ishandle`). ⇒ When writing,
always set `h = []` and `hROI = []` (0x0 double). Losing them is harmless.

Coordinate-map structs: see §6.

### 2.7 ROI .mat

* Path `ROIs/<fixBadChars(name)>.mat`; **one variable named after the ROI** containing the ROI struct
  (saveROI.m:59-77; `save` no flag ⇒ v7).
* Load (loadROI.m:84-89): first variable; `roi.name = variableName`; viewSet 'newROI' (isroi).

isroi.m (2-output): required {name, voxelSize, xform}; defaults viewType `[]`, coords `[]`, date now,
color 'blue', notes '', sformCode 1, vol2mag `[]`, vol2tal `[]`, createdBy '', createdOnBase '',
displayOnBase '', createdFromSession '', branchNum `[]`, subjectID `[]`. **Unknown fields removed**;
coords 3xN → 4th row of ones added; voxelSize forced to row; orderfields.

Example ROI (from mrLastView): branchNum [], color 'black', coords 4x1379 double (MATLAB indices in the
ROI's voxel space; row 4 = 1), createdBy '', createdFromSession = the session folder's name, createdOnBase /
displayOnBase = flat base name, date '<dd-mmm-yyyy HH:MM:SS>', name 'lV1', notes '', sformCode 1,
subjectID [], viewType 'Volume', vol2mag 4x4, vol2tal [], voxelSize [1 1 1], xform 4x4 (= sform of
the base on which it was drawn, *without* shiftOrigin; newROI.m:31-39).

### 2.8 mrLastView.mat and viewSettings

Writer `mrSaveView.m:38-49`: `view = v; view.figure = mlrGetFignum(view)` (figure number, a double),
`viewSettings.panels = MLR.panels` (or `[]`), `viewSettings.version = 2.0`,
`save(fullfile(homeDir,'mrLastView'),'view','viewSettings','-V6')` (**v6: uncompressed** — why the
example is 210 MB) or `-v7.3` if view > 2 GB. The *whole* view is saved: baseVolumes **with data and
hdr**, analyses with overlay data, loadedAnalyses, ROIs, curslice coordinate arrays, `h` handles.

Reader `mlrLoadLastView.m`: loads `viewSettings` first; **if `viewSettings.version >= 2.0` it loads
`view`; otherwise on MATLAB ≥ 8.4 it renames the file to `mrLastView.mat.old`** (lines 46-86).
Restore (`View/mrOpenWindow.m:108-210`): `isview` (adds optional fields; warns about unknown
fields), then re-installs each base via viewSet 'newBase' (sliceOrientation 0 → 1), curGroup,
curBase, curScan, displayGyrusSulcusBoundary, analyses via 'newAnalysis' (reconciled!), curAnalysis,
loadedAnalyses, groupScanNum, ROIs via 'newROI', curROI, showROIs, labelROIs, roiGroup, hides panels
whose `panels{i}{4}` is false. If no mrLastView, loads the first `Anatomy/*.img` and selects the last
group.

Example contents: view fields ROIs (1x1 struct), analyses (1x1 cell), baseVolumes (1x5), curAnalysis 1,
curBase 3, curGroup 3, curROI 1, curScan 1, curslice (baseCoords 361x361x3, overlayCoords 361x361x1x3),
displayGyrusSulcusBoundary 0, figure 13, groupScanNum [1 1 1 1], groupSettings (struct, field
curAnalysis), labelROIs false, loadedAnalyses 1x4 cell (elements: 0x0 cell, 0x0 double, 0x0 cell,
1x1 cell) — note mixed empty types, prevROIcoords '' , roiGroup {'lV1'}, showROIs 'all perimeter',
viewNum 1, viewType 'Volume'. viewSettings: panels 0x0 double, version 2.

Python writing mrLastView: write version 2.0; set every base `h=[]`, `hROI=[]`; `figure=[]`; may set
`curslice` arrays to `[]` (recomputed on display); keep `-V6`-like uncompressed or compressed v5 (both
load in MATLAB). Bases must be written **with** `data` and `hdr` (MATLAB re-installs them straight
from the struct via 'newBase', it does not reload from Anatomy/) — either include a base fully or omit
it. If the view would exceed 2 GB, scipy cannot write v7.3: use h5py/hdf5storage, or shrink the file
by omitting loadedAnalyses/analyses (they can be reloaded from their own .mat files).

### 2.9 Preferences
`mrGetPref` (mrUtilities/.../mrGetPref.m) — relevant defaults: defaultPrecision 'double',
niftiFileExtension '.img', corticalDepthBins 11, roiCorticalDepthDisplayRatio 0.5,
overwritePolicy 'Ask', overlayRangeBehaviour 'Classic', interpMethod (empty→'linear'),
multiSliceProjectionMethod, volumeDirectory. Stored in `~/.mrDefaults` (loadMrDefaults).

---------------------------------------------------------------------------------------------

## 3. MATLAB-isms that matter for round-trip writing from Python

1. **MAT versions.** mrSession / analyses / ROIs / base sidecars: MATLAB default `save` (v7, zlib-
   compressed v5 format). mrLastView: `-V6` (uncompressed v5). >2 GB: `-v7.3` (HDF5; scipy can't read
   or write — need h5py/`mat73`/hdf5storage). scipy `savemat(format='5', do_compression=True)` is
   readable by all MATLAB versions mrTools supports.
2. **Integer compression of doubles.** MATLAB stores integer-valued doubles in smaller integer storage
   types (uint8/uint16…) while keeping class double. `scipy.io.loadmat` by default returns the
   *storage* dtype (e.g. `dataSize` comes back uint8, `nFrames` uint8 — 160 fits, 168x204 fits; a value
   >255 would come back uint16!). **Always load with `mat_dtype=True`** (returns class dtype; logicals
   come back as `bool`). Write numerics as float64 unless MATLAB used another class (e.g. overlay data
   may be single; logical fields as bool → scipy writes mxUINT8 with logical flag).
3. **Shapes.** MATLAB has no 1-D arrays. Load with `squeeze_me=False` to keep `(1,1)`, `(1,N)`, `(N,1)`
   distinctions; write explicit 2-D shapes. Important column vectors: niftiHdr.dim, pixdim (8x1),
   intent_ps (3x1). Row vectors: dataSize, voxelSize, clip, range, curCorticalDepth, srow_*, coords
   are 4xN. coordMap arrays are 4-D `(rows, cols, 1, 3)`; surfaces `(1, nVtx, 1, 3)`.
   scipy `oned_as='row'` for any 1-D numpy you pass.
4. **Struct array vs cell array.** groups, scanParams, auxParams, overlays, baseVolumes, ROIs,
   groupSettings are **struct arrays** (numpy structured object arrays shape (1,N)); `view.analyses`,
   `loadedAnalyses`, overlay `data`, analysis `d`, `originalFileName`, params per-scan cells are
   **cell arrays** (numpy object arrays). All elements of a struct array share the same field list (and
   MATLAB code assigns with identical field order — use alphabetical order as produced by
   `orderfields`, which isscan/isanalysis/isoverlay/isroi/isbase/isview all apply).
5. **Empty values.** `[]` (0x0 double) vs `''` (0x0 char) vs `{}` (0x0 cell) vs `struct([])` (0x0
   struct with fields) are distinct in MATLAB and code tests them with isempty/iscell/isstr. E.g.
   `prevROIcoords=''` means "never set"; `loadedAnalyses{g}` may be `{}` or `[]`; `alphaOverlay` `[]`;
   `stimFileName` `[]` or char. scipy round-trip: `np.zeros((0,0))` → `[]`; Python `''` → 0x0 char
   (verified); `np.empty((0,0),dtype=object)` → `{}`. With `struct_as_record=True` scipy reads a 0x0
   struct as a 0x0 structured array that keeps the field names (with `struct_as_record=False` it comes
   back as a fieldless 0x0 object array — field names lost); preserve the dtype to write a 0x0 struct.
6. **char arrays.** Load with `chars_as_strings=False` when you need exact widths (niftiHdr.descrip
   1x80, aux_file 1x24, intent_name 1x16). Verified: scipy writes NUL characters as spaces (NUL
   padding → space padding); width is preserved if you write a fixed-width string — acceptable for
   cbiWriteNiftiHeader (needs exactly 80/24/16 bytes). Pass a Python `str` (not a `U1` array of
   shape (1,N), which scipy writes as a 3-D char array).
7. **1-based indices everywhere stored**: curScan, curGroup, curBase, curAnalysis, curOverlay, curROI,
   groupScanNum, roi.coords, base.curCoords, coordMap coords/innerCoords/outerCoords (MATLAB array
   coords of the canonical anatomy), surface tris (1-based vertex indices), surf.patch2parent,
   params.scanNum/scanList in analyses, overlay data indexing (x,y,z = nifti i,j,k + 1).
8. **Array memory order.** NIfTI voxel (i,j,k) == MATLAB `data(i+1,j+1,k+1)` == nibabel
   `img.dataobj[i,j,k]`; no transposes needed between nibabel and MATLAB arrays (nibabel presents
   Fortran-semantics indexing). scipy loadmat returns arrays with MATLAB index order (Fortran memory);
   keep it.
9. **Logical vs double**: base.type is logical for some volume sidecars, double for flats/surfaces;
   displayOverlay etc. logical; labelROIs logical in mrLastView. Preserve the loaded class.
10. **Opaque/handle fields**: base `h`, `hROI`, `view.figure` (handle → number). Function handles may
    appear in params of some analyses or in MLR.callbacks (not saved). scipy returns `MatlabOpaque`/
    `MatlabFunction`; cannot write → replace with `[]` (or drop analysis field after warning).
11. **fixBadChars** is applied to analysis/ROI names to form MATLAB variable names (saveAnalysis.m:175,
    saveROI.m:57). Variable names must be valid MATLAB identifiers (≤63 chars, start with a letter).
    Python must use the same mapping (mrUtilities fixBadChars: replaces non-alphanumerics with '_',
    etc. — port it exactly).
12. **datestr format** for dates: `datestr(now)` = 'dd-mmm-yyyy HH:MM:SS' (e.g. '04-Dec-2026 09:30:00').

**Recommended Python strategy**
* Reader: `loadmat(path, struct_as_record=True|False, squeeze_me=False, mat_dtype=True,
  chars_as_strings=False/True)`; wrap the raw result in a thin `MatStruct` object that keeps (a) the
  original numpy object, (b) field order, (c) MATLAB class of every leaf. Typed Python dataclasses
  (Scan, Group, Analysis, Overlay, ROI, Base) expose the known fields; **unknown fields are kept in
  an `extra` dict and written back verbatim**.
* Writer: build numpy structured arrays with fields in alphabetical order; explicit 2-D shapes;
  float64 for MATLAB doubles; bool for logicals; object arrays for cells; Python str for char rows;
  replace opaque handles with `np.zeros((0,0))`. `savemat(path, d, format='5',
  do_compression=True, long_field_names=True, oned_as='row')` (mrLastView: do_compression=False to
  mimic -V6, optional).
* Write atomically (temp file + rename) and keep a `.bak` of mrSession.mat.
* Never re-run isscan-like *stripping* on unknown fields when saving; but do apply the same default
  fill-ins on load so Python sees the same struct MATLAB sees.
* Golden tests: load example session → write to temp dir → reload with scipy and compare every leaf
  (shape, class, value); ideally also open in MATLAB once.

---------------------------------------------------------------------------------------------

## 4. Coordinate transforms (exact formulas)

### 4.1 shiftOriginXform
`View/shiftOriginXform.m`: `xform = eye(4); xform(1:3,4) = origin(:) - 1` with default origin [0 0 0]
⇒ **S = translate(-1,-1,-1)**. It maps MATLAB 1-based voxel coords to NIfTI 0-based voxel coords:
`v0 = S * v1`. So `X2mag = sform * S` takes 1-based coords. inv(S) = translate(+1).
Python with 0-based indices: `X2mag_py = sform` (i.e. drop S); but if you keep MATLAB 1-based
coordinates for ROI/coordMap compatibility, use the formulas verbatim.

### 4.2 Scan
Let `Hs = scanParams(s).niftiHdr`, `code = Hs.sform_code`, `Sform = viewGet 'scanSform'` =
`Hs.sform44` if code ≠ 0 else `Hs.qform44` (viewGet.m:1331-1367), `V2M = scanParams.vol2mag`,
`V2T = scanParams.vol2tal`.

* `scan2mag` (viewGet.m:1081-1124):
  * code 1: `Sform * S`
  * code 3: `V2M * inv(V2T) * Sform * S` (empty if V2M or V2T empty)
  * code 0: `Hs.qform44 * S`
* `scanXform` = `scan2mag * inv(S)` (i.e. no shift) (1121-1123). `overlayXform(scan)` = scanXform.
* `scan2tal` (1058-1080): code 3: `Sform * S`; code 1: `V2T * inv(V2M) * Sform * S` (needs both);
  code 0: `[]`.

### 4.3 Base
`Hb = base.hdr`; `Sform_b = Hb.sform44` (viewGet 'baseSform' returns sform44 regardless of code);
`Qform_b = Hb.qform44`.

* `base2mag` (1967-2014): code 1: `Sform_b * S`; code 3: `base.vol2mag * inv(base.vol2tal) * Sform_b *
  S`; code 0: `viewGet(view,'baseqform') * S` — **bug: uses the *current* base's qform, not base b**.
  `baseXform` = base2mag * inv(S).
* `base2tal` (1944-1966): code 3: `Sform_b * S`; code 1: `vol2tal * inv(vol2mag) * Sform_b * S`.
* `base2base(to,[from=cur])` (2015): `inv(base2mag_to) * base2mag_from`.

### 4.4 base2scan (base 1-based coords → scan 1-based coords), viewGet.m:2040-2139
```
if scan2tal nonempty:
    if base2tal nonempty:           M = inv(scan2tal) * base2tal          (CASE 1)
    elif scan2mag & base2mag:       M = inv(scan2mag) * base2mag  (warn)  (CASE 2)
    else                            M = eye(4)                    (warn)
else:
    if scan2mag nonempty:
        if base2mag nonempty:       M = inv(scan2mag) * base2mag          (CASE 3; warn if base2tal)
        else (CASE 4):  M = inv(scanQform*S) * baseQform*S  if both qforms exist, else eye(4)
                        (NB: uses viewGet 'scanQform'/'baseQform' with *current* scan/base)
    else                            M = eye(4)                    (warn)
```
"scan2base" is not a viewGet; it is `inv(base2scan)`. viewSet 'scan2base' / 'base2scan' set sforms
(see §1.4).

### 4.5 ROI
ROI fields: `xform` (= base sform at creation, *no* shift), `sformCode`, `vol2mag`, `vol2tal`,
`voxelSize`, `coords` (1-based, 4xN).
* `roi2mag` (2525-2559): code 1: `xform * S`; code 0: `(xform or eye(4)) * S`; code 3: `vol2mag *
  inv(vol2tal) * xform * S`. `roiXform` = roi2mag * inv(S). Out of range ROI → eye(4).
* `roi2tal` (2560-2580): code 3: `xform * S`; code 1: `vol2tal * inv(vol2mag) * xform * S`.
* `base2roi(r,b)` (2140-2226), `scan2roi(r,s,g)` (1125-1211), `roi2roi(from,to)` (2581-2686),
  `scan2scan` (1212-1320): same four-case logic as base2scan: prefer Talairach if *both* sides have
  it, else magnet if both, else eye(4) (+warnings). scan2scan/roi2roi return exact eye(4) when the two
  matrices are `isequal`.

### 4.6 Using the transforms
* ROI → scan voxels (`ROI/getROICoordinates.m`): `scan2roi = viewGet 'scan2roi'`;
  `scanCoords = round(xformROIcoords(roiCoords, inv(scan2roi), roiVoxelSize, scanVoxelSize))`;
  unique; keep rows 1:3; drop coords outside [1, scanDims]. `xformROIcoords` (ROI/xformROIcoords.m)
  supersamples each input voxel with `sampRate = 2*floor(ceil(inVox./outVox)*4/2)+1` sub-samples
  per axis (offsets ±0.5), accumulates hit fractions per output voxel, and keeps the
  `round(prod(inVox)*N/prod(outVox))` highest-scoring voxels; if xform≈eye and equal voxel sizes,
  just rounds/uniques.
* ROI → base display: `round(xformROIcoords(roiCoords, inv(base2roi), roiVoxelSize, baseVoxelSize))`
  (GUI/refreshMLRDisplay.m:630-647).
* Drawing an ROI on base b: new coords are base coords (1-based) transformed by `base2roi` with
  `modifyROI` (ROI/modifyROI.m:39) and merged/removed.
* Overlay sampling on a base slice (GUI/maskOverlay.m:145-195): `overlayCoords = base2scan *
  baseCoordsHomogeneous` (1-based), then `interp3(data, y, x, z, interpMethod, NaN)` i.e. sampling
  `data(x,y,z)` at 1-based coords, NaN outside. Python: `scipy.ndimage.map_coordinates(data,
  coords-1, order=1 (linear) / 0 (nearest), mode='constant', cval=nan)` **and** explicitly NaN any
  point outside `[1, n]` per axis to mimic interp3 (map_coordinates' constant mode still blends near
  edges). For 'nearest', MATLAB first rounds coords and uniques them.

### 4.7 Volume base reorientation (affects every base transform)
`mlrImageOrient('LPI', vol, hdr)` (mrUtilities/File/mlrImage/mlrImageOrient.m): permutes/flips the
array so that axis 1 runs Left→Right, axis 2 Posterior→Anterior, axis 3 Inferior→Superior (mrTools
names an orientation by the *start* side; **'LPI' == nibabel axcodes ('R','A','S')**). Axis labels
come from the qform (`mlrImageGetAxisLabels`: nearest cardinal direction of each column of
qform(1:3,1:3)). It returns `xform` (new 0-based voxel → old 0-based voxel: rows have ±1 and
translation `dim(i)-1` where flipped) and updates `qform = qform*xform`, `sform = sform*xform`
(if present), pixdim permuted in the mlrImage header. Stored as `base.xformFromOriginal`,
`base.originalOrient`. Example (tseries loaded as base): originalOrient 'RIA', data 168x54x204,
`xformFromOriginal = [-1 0 0 167; 0 0 1 0; 0 -1 0 53; 0 0 0 1]`.
**Quirk**: `mlrImageGetNiftiHeader` copies `pixdim` back from the *original* nifti header
(fieldsToCopyFromOriginalNiftiHeader, mlrImageGetNiftiHeader.m), so `base.hdr.pixdim` is NOT permuted
(example: dims 168x54x204 but pixdim(2:4) = [0.941 0.941 0.99]); viewGet 'baseVoxelSize' therefore
returns un-permuted voxel sizes for reoriented anisotropic volumes. Replicate for compatibility (it
feeds ROI voxelSize and xformROIcoords) or fix knowingly.
Flats/surfaces are *not* reoriented: their hdr is the canonical anatomy's hdr (native orientation),
and their coordMap coords are 1-based array coords of that native-orientation volume.

### 4.8 getPermutationMatrix (mrUtilities/File/Nifti/getPermutationMatrix.m)
`xform = sform44(1:3,1:3)` if sform_code ≥ 1 else qform44(1:3,1:3); `[q,r] = qr(inv(xform))`;
`permutationMatrix = abs(q)`; sliceIndex for sag/cor/axial = argmax of `P*e1`, `P*e2`, `P*e3`.
Used for flats/surfaces (volumes get eye(3) after LPI reorientation).

### 4.9 NIfTI header helpers
* `qform44` from quaternion (cbiQuaternionToHomogeneous.m): standard NIfTI (qfac = pixdim(1), |qfac|<1e-10
  → 1; a = sqrt(1-b²-c²-d²), imaginary → 0); R*diag(pixdim(2), pixdim(3), qfac*pixdim(4)); offsets.
  nibabel's `get_qform()` matches.
* `sform44` = eye(4) unless sform_code > 0, then rows srow_x/y/z (cbiReadNiftiHeader.m end).
* Analyze files (no 'ni1'/'n+1' magic, pair): qform44 = sform44 = `[]`.
* `mlrXFormFromHeader` (mrUtilities/File/Nifti/mlrXFormFromHeader.m): array2world =
  `[diag(pixdim(2:4)), -pixdim(6:8)-1]` (old SurfRelax world); world2array = inv; array2qform =
  qform44 with translation −1 (i.e. qform44*S); array2sform likewise.

---------------------------------------------------------------------------------------------

## 5. TSeries loading and session creation

### 5.1 loadTSeries (File/loadTSeries.m)
`tseries = loadTSeries(view, [scan=curScan], [slice='all'], [frame=[]], [x], [y], [precision=pref
defaultPrecision], [groupNum=curGroup])`:
* path = viewGet 'tseriesPathStr' (`<group>/TSeries/<fileName>`); error if missing.
* Reads with `mlrImageReadNifti → cbiReadNifti(path, {x, y, slice, frame}, precision)`; subsets are
  [min max] ranges (1-based); returns x,y,z,t array (all `totalFrames`).
* **Junk frames are NOT removed by loadTSeries.** Callers do it:
  `tseries(:,:,:, junkFrames+1 : junkFrames+nFrames)` (e.g. Analysis/AverageTSeries/averageTSeries.m:
  173-174, EventRelated/loadScan.m:109-111, timeSeriesStats.m:223-233, SignalProc/tseriesROI.m:78).
* cbiReadNifti scaling: if scl_slope ≠ 0: int16 −32768 → NaN (short_nan), then `data*slope+inter`;
  cast to single if requested. nibabel does slope/inter but **not** the −32768→NaN rule; replicate.
* Frame-count check is commented out (no error if file has ≠ totalFrames).
* Python: use nibabel with `dataobj` slicing (memmap for uncompressed .img/.nii) to avoid loading all
  frames; dims order identical to MATLAB.

Frame semantics: `totalFrames` (in file) ≥ `junkFrames + nFrames`. `totalJunkedFrames` records frames
removed upstream (e.g. averageTSeries sets `junkFrames = 0`, `totalJunkedFrames = junkFrames`,
averageTSeries.m:238-239; example: Raw junk 8, nFrames 160, totalFrames 168; MotionComp same;
Averages junk 0, nFrames 160, totalFrames 160, totalJunkedFrames 8).

### 5.2 mrInit (Init/mrInit.m) — creating mrSession.mat
Session params dialog → `session` struct (mrInit.m:223-229): mrLoadRetVersion, description, subject,
operator, magnet, coil, protocol = sprintf('%s: %s', pulseSequence, pulseSequenceText).
Group 1 named 'Raw'; scans = all 3-D/4-D images in `Raw/TSeries` (mlrImageGetAllFilenames). For each
scan (mrInit.m:233-258):
| field | value |
|---|---|
| dataSize | hdr.dim([2 3 4])' |
| description | user text |
| fileName | file name |
| originalFileName | {fileName} |
| originalGroupName | {'Raw'} |
| fileType | 'Nifti' |
| framePeriod | pixdim(5) scaled by xyzt_units time bits (`bitand(xyzt_units, 0x38)`): 8→s, 16→ms (/1000), 24→"µs" (/10e6 — note: NIfTI µs is 24, viewSet uses 32; and 10e6 = 1e7, both bugs). If no unit matches, framePeriod is unset (error). Values outside [0.01,100] s trigger fixFramePeriods dialog |
| junkFrames | user (default 0) |
| nFrames | user (default totalFrames − junkFrames) |
| niftiHdr | mlrImageReadNiftiHeader(name) |
| totalFrames | hdr.dim(5) |
| voxelSize | hdr.pixdim([2 3 4])' |
then `isscan` adds totalJunkedFrames `[]`, vol2tal `[]`, vol2mag `[]`, orderfields.
auxParams(i).stimFileName = matched `Etc/yymmdd_stimNN.mat` name or '' (mrInit.m:259-268); if no
stimfiles, `groups(1).auxParams = []`. Saves `save mrSession session groups` (backs up an existing one
to mrSession.old.mat) and writes a Readme (mrReadme). `makeEmptyMLRDir` creates Raw/TSeries, Anatomy,
Etc and an mrSession with an empty Raw group (`scanParams = []`, `auxParams = []`).

### 5.3 Adding a scan from code: viewSet 'newScan' (viewSet.m:543-669) / saveNewTSeries
`saveNewTSeries(view, tseries, scanParams, hdr)` writes `<curGroup>/TSeries/tseries-yymmdd-HHMMSS.<ext>`
as float32 then calls viewSet 'newScan'. newScan rebuilds from the file header: fileType 'Nifti',
niftiHdr, voxelSize = pixdim(2:4)', totalFrames = dim(5), junkFrames default 0, nFrames default
totalFrames, dataSize = dim(2:4)', framePeriod from xyzt_units (8: s, 16: ms, 32: µs/10e6, else /1000
— "old Analyze"), originalFileName/GroupName default {fileName}/{curGroupName}; isscan; append;
auxParams: first scan → `struct('auxParams',1)`, later → copy of last scan's fields set to `[]`;
reconcileAnalyses; saveSession.

---------------------------------------------------------------------------------------------

## 6. Surfaces, flats, coordMaps and cortical depth

### 6.1 File formats
* **OFF (SurfRelax binary)** — `File/loadSurfOFF.m`: big-endian. First line 'OFF BINARY', or a patch
  header: '#PATCH', '#parent_surface=<name>', '#parent_dimensions=%i %i %i', '#patch_dimensions=%i %i
  %i', then nPatch lines '#%i %i' (patch vertex → parent vertex, 0-based; stored as
  `patch2parent = a'+1`, Nx2, column 2 = parent index) until 'OFF BINARY'. Then int32 [Nvtcs Ntris
  Nedges]; float32 vtcs (3*Nvtcs, row-major per vertex → `vtcs` Nx3); int32 tris (5 per tri: count,
  v1, v2, v3, color) → `tris = tris(2:4,:)'+1` (Nx3, **1-based**). Coordinates are SurfRelax "world"
  coords (see 4.9 array2world).
* **VFF curvature** — `File/loadVFF.m`: text header lines `size=%i %i %i;` (stored as [a2 a1 a3]),
  `aspect=`, `value=offset scale;`, `bits=`, `byte_order=little_endian;|big_endian;`; header ends with a
  line containing a single form-feed char (0x0C). Data `prod(size)` values of uint<bits>; if 16 bits:
  `(data-(65535-offset))*scale`; then `permute(data,[2 1 3])`. For curvature, result is a vector per
  vertex.
* **mrFlatMesh flats** (`File/loadFlat.m`, legacy): .mat with curvature, gLocs2d, gLocs3d; base
  coords `coords(:,:,1,1) = baseCoords(:,:,3)`, `coords(:,:,1,2) = dim(3) - baseCoords(:,:,1) + 1`,
  `coords(:,:,1,3) = dim(4) - baseCoords(:,:,2) + 1`; dims = hdr.dim([2 3 4])'. No inner/outer, hence
  no cortical depth. Low priority.

### 6.2 importSurfaceOFF (surface base, type 2) — File/importSurfaceOFF.m
Inputs (from mrSurfViewer or a params struct): path, outerSurface, outerCoords, innerSurface,
innerCoords, curv, anatomy (canonical .hdr/.img).
```
base.hdr  = mlrImageReadNiftiHeader(anatomy)          % canonical volume header, NOT reoriented
base.name = <outer coords file stem> (or outer surface)
base.permutationMatrix = getPermutationMatrix(base.hdr)
base.range = base.clip = [-1.5 1.5]
base.vol2tal/vol2mag = from <anatomy>.mat base struct, if present
base.data(1,:,1) = loadVFF(curv)                      % 1 x nVtx curvature
innerSurface, outerSurface, inner (coords), outer (coords) = loadSurfOFF(...) ('Same as surface' → reuse)
each → xformSurfaceWorld2Array(surf, base.hdr)         % vtcs = (world2array * [vtcs 1]')' — 1-based array coords
coordMap.path, innerSurfaceFileName, innerCoordsFileName, outerSurfaceFileName, outerCoordsFileName,
         curvFileName, anatFileName  (names only)
coordMap.innerCoords(1,:,1,1:3) = inner.vtcs          % 1 x nVtx x 1 x 3
coordMap.innerVtcs = innerSurface.vtcs                % nVtx x 3 (display mesh)
coordMap.tris      = innerSurface.tris                % nTri x 3, 1-based
coordMap.outer     = outerSurface file name           % legacy extra field (present in example)
coordMap.outerCoords(1,:,1,1:3) = outer.vtcs
coordMap.outerVtcs = outerSurface.vtcs
coordMap.coords    = coordMap.innerCoords
coordMap.dims      = base.hdr.dim([3 2 4])'           % NOTE swapped for surfaces
base.type = 2
```
Example (the example session's `*_left_WM`): inner = WM (surface & coords), outerSurface = Inf (inflated, display only),
outerCoords = GM; 140663 vertices, 281322 tris; dims [256 176 256]. Display uses Vtcs (inner→outer
interpolation of *display* meshes, viewGet 'baseSurface' with x/y swapped); data sampling uses
Coords.

Saving a surface base: data is 1 x nVtx; NIfTI dim[1..] are int16 so `cbiWriteNifti` reshapes
1xN (N > 32767) to `ceil(N/32767) x 32767` padded with NaN and prefixes `descrip` with `"<N>:"`
(mrUtilities/File/Nifti/cbiWriteNifti.m:48-56, 100-105); cbiReadNifti undoes it when dim(3)==32767
and descrip matches `^[0-9]*:` (cbiReadNifti.m:304-324). Example .hdr: dim = (2, 5, 32767), 655340
bytes. **nibabel will show 5x32767** — Python must implement the same un-reshape (and the same
write convention so MATLAB can read Python-written surfaces).

### 6.3 importFlatOFF (flat base, type 1) — File/importFlatOFF.m
Inputs: flat patch OFF (with #PATCH header), inner/outer coords OFF, curvature VFF, anatomy.
```
inner, outer = loadSurfOFF → xformSurfaceWorld2Array(.., anat.hdr)   (1-based canonical array coords)
whichInx  = flat.patch2parent(:,2)                     % parent vertex (1-based)
locsFlat  = flat.vtcs(:,[2 1 3]); locsFlat(:,1:2) -= min + 1   (shift so min = 1)
locsInner = inner.vtcs(whichInx,:); locsOuter = outer.vtcs(whichInx,:); curvature = curv(whichInx)
imSize = round(max(locsFlat)); x,y = locsFlat(:,1:2) (swapped if flipFlag)
xi = 1:1/flatRes:imSize(1);  yi = flipud((1:1/flatRes:imSize(2))')     % flatRes default 2
map = griddata(x,y,curvature,xi,yi,'linear')           % or thickness = |inner-outer|.*pixdim
baseCoordsInner(:,:,k) = griddata(x,y,locsInner(:,k),xi,yi,'linear'); same for Outer
coords set to 0 where map is NaN or non-finite
threshold (default on): thresholdMap = blur((map > nanmedian(map))*0.5 + 0.25), NaN outside;
   base.data = thresholdMap, range = clip = [0 1]
else curvature: clamp to [-1,1], data = 32*(map+1); range = clip = [min max]
base.hdr = anat.hdr (canonical, native orientation); base.name = flat file stem;
base.vol2mag/vol2tal = from loadAnat of the anatomy; permutationMatrix = getPermutationMatrix(hdr)
coordMap: path, flatFileName, innerCoordsFileName, outerCoordsFileName, curvFileName, anatFileName,
          coords = innerCoords = baseCoordsInner (rows x cols x 1 x 3), outerCoords = baseCoordsOuter,
          dims = hdr.dim([2 3 4])'
base.type = 1
```
(griddata output: rows = length(yi), cols = length(xi); `griddata(x,y,v,xi,yi)` with row vector xi and
column vector yi produces a grid of size [numel(yi) numel(xi)].) Example flat: 361x361, dims
[176 256 256], rotate 73.2558, gamma 0.5, curCorticalDepth [0.5 0.5]. MATLAB's griddata 'linear' is
Delaunay-based — `scipy.interpolate.griddata(method='linear')` is the equivalent (results may differ
slightly at hull edges; not important for round trip since the result is stored).

### 6.4 coordMap validation (isbase.m validateCoordMap, 176-258)
Upgrades legacy layouts (`flatDir`, `innerFileName`, `inner`) to current names. Required fields:
flat (type 1) {path, dims, flatFileName, innerCoordsFileName, outerCoordsFileName, curvFileName,
anatFileName, innerCoords, outerCoords}, optional coords `[]`; surface (type 2) {path, dims,
innerSurfaceFileName, innerCoordsFileName, outerSurfaceFileName, outerCoordsFileName, curvFileName,
anatFileName, innerCoords, outerCoords, innerVtcs, outerVtcs, tris}, optional coords `[]`.
'Same as surface' coords file names are replaced by the surface names. Extra fields (e.g. `outer`)
are kept. `path` is an absolute path on the creating machine
— only needed to re-open the OFF files (viewGet 'baseCoordMapPath' falls back to searching
volumeDirectory).

### 6.5 Cortical depth
* `base.curCorticalDepth` = 1x2 [min max] in [0,1] (example [0.5 0.5]); viewSet quantises to
  `bins = mrGetPref('corticalDepthBins')` (default 11 ⇒ steps of 0.1) (viewSet.m:1022-1050). If empty
  when a flat/surface becomes current, set to the middle bin `round((bins-1)/2)/(bins-1)` = 0.5
  (viewSet.m:845).
* viewGet 'baseCoordMap' (viewGet.m:1584-1610) builds
  `coords(:,:,:,:,k) = innerCoords + depth_k*(outerCoords - innerCoords)`, `depth_k = (k-1)/(bins-1)`,
  shape (rows, cols, 1, 3, bins) (recomputed if `.corticalDepths` differs; not stored on disk —
  the stored `coords` is the inner surface).
* getBaseSlice (GUI/getBaseSlice.m) takes x/y/z = coords(:,:,1,1|2|3,:) → (rows, cols, bins), applies
  rotation per depth, returns `baseCoordsHomogeneous` 4 x nPix x nDepths.
* Selected depths: `slices = depths >= min-eps & depths <= max+eps` (refreshMLRDisplay.m:300-305,
  maskOverlay.m:147-152). Overlay values are sampled at each selected depth and combined according to
  pref multiSliceProjectionMethod ('Average' → nanmean across depths; for corAnal, amp/ph combined as
  complex numbers before averaging, computeOverlay.m:41-110). Displayed base coordinates =
  mean over selected depths of the coords.
* ROIs on flats/surfaces: an image pixel belongs to the ROI if its rounded base coordinate (per
  depth) is in the ROI's base coords, and for multi-depth if the fraction of depths hit ≥
  roiCorticalDepthDisplayRatio (0.5) (refreshMLRDisplay.m:681-725). ROI coords are stored in the
  canonical volume space (base.hdr of the flat = canonical anatomy), so ROIs drawn on a flat are
  directly usable on the volume.

---------------------------------------------------------------------------------------------

## 7. Risks / gotchas (short list)

1. `scipy.io.loadmat` default returns storage dtypes (uint8 for integer-valued doubles) — always
   `mat_dtype=True`, `squeeze_me=False`; otherwise values silently change type/shape on write.
2. Unknown fields: isscan **rejects** extra scanParams fields; isroi/isbase/isview **strip** them.
   Never add custom fields to scanParams/ROI/base; keep unknown loaded fields verbatim.
3. Base sidecar `h`/`hROI` graphics objects (`__function_workspace__`) cannot be written by scipy —
   write `[]`. mrLastView contains them too.
4. mrLastView must have `viewSettings.version >= 2` or modern MATLAB renames it to `.old`. It stores
   full base data; v6 limit 2 GB → v7.3 (HDF5) needed; scipy can't read/write v7.3 (use h5py).
5. viewGet 'datadir'/'tseriesdir'/'etcdir'/'anatomydir'/'roidir' mkdir as a side effect —
   MATLAB recreates pruned Raw/ dirs; Python should not.
6. Volume bases are reoriented to LPI (= RAS+ axcodes) in memory; base.hdr q/sform are rewritten;
   pixdim is *not* permuted (quirk). Saving an anatomy from MATLAB writes the reoriented volume.
   Flats/surfaces are not reoriented and use the canonical header.
7. All stored coordinates are 1-based (ROI coords, coordMap coords, tris, curCoords, indices). Mixing
   with 0-based numpy is the #1 bug source: keep a single internal convention and convert only at
   numpy indexing boundaries (`idx = coords - 1`).
8. Surface curvature NIfTI uses the 32767-width reshape hack with `descrip = "<N>:..."`.
9. int16 NIfTI value −32768 is read as NaN by cbiReadNifti (anat01_mr_0050.nii is int16).
10. Overlay reconcile is keyed by tseries *file names*; renaming/deleting scans drops overlay data.
    corAnal uses `params.tseriesfile`, default uses `params.tseriesFile` + scanList/scanNum.
11. TSeries `<stem>.mat` sidecar can be a `base` (anatomy) struct instead of averaging/motion params.
12. Analysis/ROI file variable names = fixBadChars(name) and on load `name` := variable name; port
    fixBadChars exactly or names will drift.
13. MATLAB bugs to be aware of (replicate or document): base2mag sform_code 0 uses current base's
    qform; base2scan CASE 4 uses current scan/base qforms; basesurfacecoords checks `outerVtcs`;
    mrInit µs time unit (24 vs 32, /10e6); isbase 1-output always false.
14. `save` without a version flag depends on the user's MATLAB preference (could be v7.3 if they
    changed it); always sniff the header (`MATLAB 7.3 MAT-file` → HDF5) when reading.
15. Absolute paths inside files (niftiHdr.hdr_name/img_name, coordMap.path) are absolute paths on
    the creating machine — never trust them for I/O.
