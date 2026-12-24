# Differences from MATLAB mrTools

Policy (PLAN.md §3.3, agreed 2026-11-19): reproduce behaviour that changes what users see; fix
crashes and data errors; list every deviation here.

This file is the index. Every deviation is described in the file of its subsystem under
[docs/differences/](differences/); the text was split out of this file unchanged on
2026-12-15 (it had grown to 945 KB). A new deviation goes into the file of its subsystem; a
new subsystem gets a file of its own, listed here.

## [The general tables and the statistics audit](differences/general.md)

- Fixed on purpose
- Kept on purpose (MATLAB quirks reproduced)
- Unavoidable
- Statistics audit of mrTools (2026-11-23)

## [Architecture (MATLAB helpers, UI services, registry, background jobs, the session-file guard, several windows)](differences/architecture.md)

- MATLAB helpers in one module (2026-11-23)
- User-interface services, logging and error reports (2026-11-24)
- Analysis registry (2026-11-24)
- Analyses in the background, with Cancel (2026-11-24)
- Guard against a second writer of mrSession.mat (2026-11-25)
- Window > New Window: several windows on one session (2026-11-29)
- selectInList in one place (2026-11-28)

## [Surfaces, flat maps and 3-D views](differences/surfaces_flats.md)

- FreeSurfer import (2026-11-24)
- Surface import in the menus (2026-11-24)
- Flat patch import: importFlatOFF and Import flat (2026-11-24)
- makeFlat and mrFlatMesh (2026-11-24)
- makeFlat: conformal and distance-preserving flattening, distortion readout (2026-11-25)
- Flat Viewer and Surface Viewer (2026-11-25)
- 3D Viewer (renderIn3D) (2026-11-25)
- Multiple base display and surface contours (2026-11-28)
- mlrAnatomy plugin and FreeSurfer label import (2026-11-28)

## [Menus, dialogs and plots](differences/menus.md)

- Plots menu, registry menus and figures (2026-11-25)
- Display EPI Images and Spike detection (2026-11-25)
- Combine/Transform Overlays (2026-11-25)
- File > Import and File > Export (2026-11-25)
- searchForVoxel, Select Plugins and Edit > Scan (2026-11-25)
- File > Print... (mrPrint) and printing figures (2026-11-29)
- Edit > Scan > Edit Stimfile (2026-11-29)
- ROI > Convert and Show > Set Group (2026-11-29)
- ROI > Transform and Apply MotionComp Transforms (2026-11-28)
- Edit > Scan > View in mlrVol (2026-11-29)
- File and Edit menu items: Use current scan, Export surface, Load from volume directory, Import ROI, Dicom Info, Copy/Paste sform, the Transforms dialogs (2026-11-29)

## [Analyses (Concatenate, Motion Compensation, Average, the model detrend, stimfiles)](differences/analyses.md)

- Concatenate: projectOutMeanVector (2026-11-29)
- Motion Compensation and Average Time Series: the dialogs (2026-11-30)
- The model detrended like the data (2026-12-06)
- Stimfiles of every kind in getStimvol; loadAnalysis; Concatenate's title (2026-12-06)

## [GLM_v2](differences/glmv2.md)

- GLM_v2 analysis: design, HRFs and statistics (2026-11-28)
- GLM_v2 analysis: dialogs (2026-11-28)
- GLM_v2 interrogators (2026-11-28)
- GLM_v2 analysis: the driver and Recompute (2026-11-28)
- GLM_v2: glmPlot (2026-11-28)

## [MrAlign](differences/mralign.md)

- mrAlign (2026-11-30 / 12-01): the port of mrTools/mrAlign
- mrAlign: the port's own "Compute Alignment with" -- ANTs, AFNI, FSL FLIRT, FreeSurfer bbregister (2026-12-20)

## [PRF (v2): the fitting core and the application side](differences/prf.md)

- pRF analysis (v2) (2026-12-01 / 12-02): the port of the gru plugin pRFv2
- pRF (v2): the fitting core -- differences from MATLAB
- pRF analysis (v2): the application side -- differences from MATLAB

## [PRF (v2): the rfType 'gaussian-elliptical'](differences/prf_elliptical.md)

- pRF (v2): the port's own rfType 'gaussian-elliptical' (2026-12-03)

## [PRF (v2): the HRF option 'GLMsingle library'](differences/prf_hrflibrary.md)

- pRF (v2): the port's own HRF option 'GLMsingle library' (2026-12-03)

## [PRF (v2): the rfType 'divNorm-neural'](differences/prf_divnorm_neural.md)

- pRF (v2): the port's own rfType 'divNorm-neural' (2026-12-04)

## [PRF (v2): the option nestedStart](differences/prf_nested_start.md)

- pRF (v2): the port's own option nestedStart (2026-12-04)

## [Session tools (mrInit, setStimfile, loadROITSeries, mrDispOverlay)](differences/session_tools.md)

- mrInit's dialogs and `mrpytools init` (2026-12-04)
- setStimfile: linking stimfiles to scans (2026-12-05)
- loadROITSeries (2026-12-05)
- mrDispOverlay in the window (2026-12-07)
