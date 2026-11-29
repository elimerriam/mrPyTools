function glmv2_check(sessionDir)
% glmv2_check.m
%
%   usage: glmv2_check(sessionDir)
%  purpose: MATLAB side of the validation of mrpytools' port of GLM_v2's GLM analysis
%           (mrTools/mrLoadRet/Plugin/GLM_v2/newGlmAnalysis: glmAnalysis, glmAnalysisGUI and its
%           four dialogs, the HRF models hrfDoubleGamma / hrfBoxcar / hrfDeconvolution,
%           makeDesignMatrix, getGlmStatistics, transformStatistic, getEstimates). On the 7T
%           event-related session -- group Concatenation, scan 1: 10 runs of 168 frames
%           concatenated to 1680, 120 x 120 x 52 voxels, TR 1.5 s, junk frames 0, mgl stimfiles,
%           variable location_x_orientation with 4 conditions ('location=-9 and orientation=45',
%           'location=-9 and orientation=135', 'location=9 and orientation=45', 'location=9 and
%           orientation=135': 68, 70, 69 and 70 events), concatInfo with a hipass filter per run and
%           no projection -- it builds each configuration's params as Analysis > GLM analysis (v2)
%           does without its dialogs, glmAnalysisGUI('thisView',v,'params',preset,
%           'defaultParams',1) on a view without a window (newView) with the fields a user would
%           set preset, then runs glmAnalysis(thisView,params) end to end on a box of 30 x 40 x 3
%           voxels (or on two small ROIs made in memory) and records the analysis it installs.
%           It also records the HRF models alone, the dialogs' output for settings their checks
%           change or refuse, and transformStatistic / estimateNumberTrueH0 for every FDR and FWE
%           method on one run's raw p-values. Writes <this folder>/reference_glmv2.mat for
%           tests/test_glmv2_reference.py and tests/test_glmv2_params_reference.py.
%
%  Read-only for the user's data: nothing is written into the session. glmAnalysis saves the
%  analysis it has just installed, unconditionally (glmAnalysis.m:1026 saveAnalysis -- which
%  would also make the analysis folder: viewGet 'analysisdir' mkdirs it). For the run, a folder
%  of tempname holding stand-ins (stubs) is put first on the path: saveAnalysis.m, which only
%  records the call (ref.runs(k).saveCalls) and writes nothing, mrErrorDlg.m, which raises the
%  error (mrTools' own mrErrorDlg stops in the debugger -- keyboard -- when the verbose
%  preference is 'No', invisibly here since the command-window text of the calls is captured
%  with evalc; so an error is recorded and the script goes on), and the loop guard
%  (mrParamsDefault.m and glmv2CheckMrParamsDefault.m, below). The folder leaves the
%  path and the disk at the end, also when an error stops the script (onCleanup), and every run
%  first checks that which('saveAnalysis') is the stand-in: a run is not made otherwise. The
%  code these calls run was read for any other write -- glmAnalysis, glmAnalysisGUI,
%  getGlmScanParamsGUI, getGlmEVParamsGUI, getGlmTestParamsGUI,
%  getGlmAdvancedStatisticParamsGUI, the three HRF functions, convertOldGlmParams, getRoisBox,
%  getROICoordinates, loadScan, loadTSeries, mlrImageReadNifti / cbiReadNifti, getStimvol,
%  eventRelatedPreProcess (it returns at once for an empty preprocess string), makeDesignMatrix,
%  stimCell2Mat, testDesignMatrix, computeNormalEquations, getGlmStatistics, transformStatistic,
%  fweAdjust, estimateNumberTrueH0, getEstimates, defaultReconcileParams, mrParamsDefault,
%  mrParamsParse, mrParamsCopyFields, mrParamsRemoveField, copyFields, putOnTopOfList,
%  viewSet curGroup / newAnalysis / newOverlay / deleteAnalysis / newROI / showROIs /
%  currentROI, viewGet stimfile (load of Etc/*.mat), mlrGuiSet, mrWarnDlg, mrWaitBar,
%  oneTimeWarning -- and none writes: refreshMLRDisplay runs only with a window; askuser (a
%  prompt) only in getGlmStatistics' alloc above the maxBlocksize preference, which this script
%  raises to 250e6 in memory for the run when it is lower (restored at the end; nothing is saved
%  to ~/.mrDefaults.mat; results do not depend on it) and in glmAnalysis for TFCE (not used).
%  newView's mlrPath writes the 'lastPath' preference only when vistasoft is also on the path, as
%  for every check script. As a detector, the session folder's listing (names, sizes, dates) is
%  taken before and after: ref.sessionChanges lists any difference (none expected). The figures
%  mrWarnDlg / mrWaitBar may open (verbose 'Yes') are deleted at the end.
%
%  The runs (ref.runs, in this order). All: group Concatenation, scan 1, varname
%  location_x_orientation (taskNum 1, segmentNum 1: the dialogs' defaults), the 4 conditions as 4
%  EVs (stimToEVmatrix eye(4)) unless said otherwise, ordinary least squares, parametric tests,
%  no smoothing, stimDurationMode 'Event-related', acquisitionDelay 0.75 (half the frame period),
%  highpassDesign 1, analysisVolume 'Subset box' with the box ref.box:
%    doubleGamma            (a) hrfDoubleGamma defaults; 5 contrasts (T-tests, two-sided) giving
%                           every form of makeContrastNames' names -- [1 0 0 0], [0 0 2 0],
%                           [1 -1 0 0], [1 1 0 0], [1 -1 1 -1] --; 2 F-tests ('any condition':
%                           eye(4); 'orientation within location': [1 -1 0 0; 0 0 1 -1]); FDR
%                           (default method Adaptive Step-up) and FWE (default Adaptive
%                           Step-down) on; testOutput, outputStatistic, alphaContrastOverlay
%                           ('FDR'), statisticalThreshold (.05) at their defaults
%    derivOr                (b) hrfDoubleGamma with includeDerivative (2 components),
%                           componentsCombination 'Or' (each contrast becomes an F-test on both
%                           components), two-sided; contrasts [1 0 0 0; 1 -1 0 0; 1 -1 1 -1],
%                           F-test [1 -1 0 0; 0 0 1 -1]; FWE on; outputStatistic (T = sqrt(F))
%                           and outputEstimatesAsOverlays on
%    derivAddRight          (b) includeDerivative, 'Add' with componentsToTest [1 0.5], tTestSide
%                           'Right'; contrasts [1 -1 0 0; 0 0 1 -1; 1 1 1 1], F-test
%                           [1 -1 1 -1]; FWE on; outputStatistic
%    derivOneComponentLeft  (b) includeDerivative, 'Or' with componentsToTest [1 0] (one component:
%                           getGlmStatistics makes it 'Add'), tTestSide 'Left'; contrasts
%                           [1 -1 0 0; 0 0 -1 1], F-test eye(4); FWE off; outputStatistic
%    boxcar                 (c) hrfBoxcar delayS 3, durationS 6 (hrf [0 0 1 1 1 1]'); contrasts
%                           [1 -1 0 0; 0 0 1 -1], F-test eye(4); FDR and FWE off,
%                           alphaContrastOverlay 'Uncorrected'
%    deconvolution          (d) hrfDeconvolution hdrlenS 25 (17 components per EV, type
%                           'deconvAnal'); no contrast; F-tests [1 0 0 0] (17 rows) and eye(4)
%                           (68 rows); FWE on; outputStatistic
%    zValue                 (e) as doubleGamma, testOutput 'Z value', fdrMethod 'Step-up',
%                           fweMethod 'Single-step (Bonferroni)', alphaContrastOverlay 'FWE',
%                           outputStatistic
%    log10P                 (e) as doubleGamma, testOutput '-log10(P) value', fdrMethod
%                           'Two-stage Step-up' with fdrAssumption 'None' and
%                           trueNullsEstimationThreshold 0.1, fweMethod 'Hommel',
%                           alphaContrastOverlay 'Uncorrected', statisticalThreshold 0.01
%    pValueMethods          (e) as doubleGamma, testOutput 'P value', fdrMethod 'Multiple-stage
%                           Step-down', fweMethod 'Step-up (Hochberg)', alphaContrastOverlay
%                           'None'; its raw p-values are ref.adjust.p
%    designBlock            stimDurationMode 'Block' (each event lasts until the next one),
%                           highpassDesign 0, 3 EVs from the 4 conditions (stimToEVmatrix
%                           [eye(3); 0 0 0]: the 4th unmodelled); contrasts [1 -1 0; 1 1 -2],
%                           F-test eye(3)
%    designSetValue         stimDurationMode 'Set value' with stimDuration 3 s (2 frames),
%                           acquisitionDelay 0.25 s, supersamplingMode 'Automatic' (it gives 1
%                           for mgl stimfiles); contrasts [1 -1 0 0; 0 0 1 -1], F-test eye(4)
%    designEV               2 EVs combining the conditions (stimToEVmatrix [1 0; 0 1; 1 0; 0 1]:
%                           orientation 45 vs 135), EVnames {'orientation 45','orientation 135'},
%                           contrast [1 -1] with tTestSide 'Right', no F-test,
%                           outputEstimatesAsOverlays, fweMethod 'Step-down (Holm)',
%                           alphaContrastOverlay 'FWE'
%    roiLoaded              (f) analysisVolume 'Loaded ROI(s)' with the two ROIs of ref.rois
%                           (19 voxels around the stored erAnal's best voxel (82,34,22); 6 voxels
%                           elsewhere, 2 of them NaN in the data); box = their enclosing box
%                           [72 83; 1 35; 21 25]; contrasts [1 0 0 0; 1 -1 1 -1], F-test
%                           eye(4); FWE on; outputStatistic
%    roiVisible             (f) as roiLoaded with analysisVolume 'Visible ROI(s)', showROIs
%                           'selected' and ROI 1 current: only ROI 1 (box [81 83; 33 35; 21 23])
%  The brief's (b) -- 'Or' with tTestSide 'Right' on two components -- is refused by
%  getGlmTestParamsGUI.m:210-212 ("One-sided T-tests on several EV components with 'Or'
%  combination are not implemented"): it is the dialog-only case derivOrRight, and the runs split
%  it into derivOr, derivAddRight and derivOneComponentLeft.
%
%  The dialog-only cases (ref.defaultParams entries whose run is ''; nothing is run for them):
%  defaults (nothing preset: the view's group, the whole volume), loadedRoiWithoutRois (switched
%  to 'Whole volume' with a warning), deconvolutionDefaults, boxcarDefaults (durationS = the
%  frame period), emptyContrastAndFtest (the empty contrast and F-test are discarded),
%  restrictionsWithoutNumber (restrictions given without numberFtests are dropped:
%  getGlmEVParamsGUI.m:60-66 counts them only when the params have a field 'params'), emptyEV (an
%  EV no condition feeds is removed; the then empty 4th contrast is discarded), fdrForcedByAlpha
%  and fweForcedByAlpha (alphaContrastOverlay 'FDR' / 'FWE' switches the adjustment on),
%  contrastsAll (contrasts = 'all'), saveNamePreset (glmAnalysisGUI.m:40 replaces a given
%  saveName by the current analysis' name -- none here), numberEVsTooLarge (6 -> 4, and the 6
%  default contrasts made before that cut lose their 2 empty rows), setValueRounding
%  (stimDuration 2.4 s -> 3 s), wholeVolumeIgnoresBox (the subset box string becomes the scan's),
%  visibleRoiWithoutSelection (showROIs 'selected', no current ROI: 'Whole volume'); and two
%  settings the statistics dialog refuses, derivOrRight (above) and nonOrthogonalRestriction (a
%  restriction matrix whose rows are not orthogonal, getGlmTestParamsGUI.m:189-197). Those two
%  cannot go through glmAnalysisGUI with defaultParams: on a refusal getGlmTestParamsGUI returns
%  [] (getGlmTestParamsGUI.m:231-234), glmAnalysisGUI takes it for Cancel and goes back to the
%  design dialog (glmAnalysisGUI.m:284-294, back to :268), whose mrParamsDefault answer is the
%  same, and asks the statistics dialog again -- for ever (each pass also opens a warning
%  dialog). So they record getGlmTestParamsGUI(thisView, params, 1) alone (testDialogCase): params
%  are glmAnalysisGUI's output for an accepted variant (two-sided T-tests; an orthogonal
%  restriction) with the refused setting made; output [] is the refusal. As a safety net against
%  such loops, the folder of stand-ins also holds an mrParamsDefault.m that counts its calls
%  (reset before every glmAnalysisGUI, getGlmTestParamsGUI, glmAnalysis and HRF call) and
%  errors past 60 -- a normal glmAnalysisGUI call makes about 10 -- and otherwise runs a copy of
%  mrTools' own mrParamsDefault.m, written at run time under the name glmv2CheckMrParamsDefault
%  (the same code: only the function line is renamed). It is checked on one call before use, and
%  left out (ref.loopGuard says why) when the copy cannot be made or fails.
%
%  ref layout (MATLAB's 1-based numbers; a "box" is [x1 x2; y1 y2; z1 z2] in scan voxels,
%  inclusive). Every numeric or logical array whose first three dimensions are the scan's
%  (120 x 120 x 52) -- d{1}.ehdr, d{1}.s2, overlays(i).data{1} -- is cropped to its run's box,
%  trailing dimensions kept (ehdr: [box nEVs nComponents]). Function handles become their names
%  ('@name'), MATLAB string objects char, other objects '<class>', sparse matrices full; in every
%  cell array (the dialogs' paramInfo entries) the element after 'callback' or 'callbackArg' is
%  replaced by a one-line description (char): it holds the view, or a loadScan d with all the
%  stimfiles.
%    ref.meta              referenceMeta(mfilename, {sessionDir}): MATLAB version, mrTools commit...
%    ref.matlabVersion     version
%    ref.date              datestr(now)
%    ref.sessionDir        the session folder (~ expanded)
%    ref.prefs             the preferences that steer the run (mrGetPref): verbose,
%                          defaultPrecision (glmAnalysis computes and stores in it; overlays are
%                          single when it is 'single'), maxBlocksize (the user's) and
%                          maxBlocksizeUsed (in force during the run), statisticalTestOutput
%                          (testOutput's default), fslPath (TFCE is 'enable=0' when 'FSL not
%                          installed'), checkParamsConsistency (defaultReconcileParams' checks),
%                          maxArrayWidthForParamsDialog, maxArrayHeightForParamsDialog,
%                          overwritePolicy
%    ref.which             one field per function: which(name,'-all') (a cell; the first entry
%                          ran -- saveAnalysis, mrErrorDlg and (with the loop guard)
%                          mrParamsDefault list the stand-ins first; transformStatistic also
%                          exists in PluginAlt/Nottingham)
%    ref.loopGuard         'on' (the counting mrParamsDefault stand-in was used) or 'off: <why>'
%    ref.session           groupName ('Concatenation'), groupNum, nScans (1), scanNum (1),
%                          description, scanDims ([120 120 52]), nFrames (1680), framePeriod (1.5),
%                          junkFrames, totalJunkedFrames, tseriesFile, stimFileNames (cell),
%                          scanXform, scanVoxelSize, runTransition (10 x 2)
%    ref.box               [61 90; 1 40; 22 24]: every 'Subset box' run's box (30 x 40 x 3; its
%                          y = 1 column, 90 voxels, is NaN in the data; the stored erAnal's best
%                          voxel (82,34,22), r2 0.45, and (73,23,24), r2 0.29, are inside)
%    ref.boxString         '[61 90;1 40;22 24]' (scanParams{1}.subsetBox as preset)
%    ref.rois              1 x 2 struct array, the ROIs of roiLoaded / roiVisible, made in memory in
%                          the scan's own frame (xform, voxel size, sform code of scan 1): name
%                          ('glmv2RoiA', 'glmv2RoiB'), color, coordsGiven (3 x N scan voxels),
%                          scanCoords (getROICoordinates(v,r,1): what glmAnalysis sees), roi (as
%                          installed by viewSet newROI)
%    ref.hrf               1 x N struct array, the HRF models alone: name, model
%                          ('hrfDoubleGamma' | 'hrfBoxcar' | 'hrfDeconvolution'), params (the
%                          hrfParams given), sampleDuration, sampleDelay ([]: not given),
%                          paramsOut and hrf ([nSamples x nComponents]) from feval(model, params,
%                          sampleDuration, sampleDelay, 1), error ('' if none)
%    ref.defaultParams     1 x N struct array, every dialog call (defaultParams = 1, no dialog
%                          shown), in the order made: name, run (the run that used the output;
%                          '' for a dialog-only case), dialog ('glmAnalysisGUI', or
%                          'getGlmTestParamsGUI' for derivOrRight and nonOrthogonalRestriction),
%                          preset (the params given to glmAnalysisGUI; for the test-dialog cases
%                          the accepted variant's preset with the refused setting made), input
%                          (getGlmTestParamsGUI's params: the accepted variant's glmAnalysisGUI
%                          output with the refused setting made; [] for glmAnalysisGUI), output
%                          (the dialog's params; [] when its checks refused the settings), log
%                          (the command-window text: the dialogs' warnings), error, seconds
%    ref.runs              1 x N struct array, one glmAnalysis(thisView, params) each: name,
%                          description, expectVolume ('Subset box' | 'Loaded ROI(s)' |
%                          'Visible ROI(s)'), preset, params (glmAnalysisGUI's output: what
%                          glmAnalysis was given), box (the voxels analysed: ref.box, or for the
%                          ROI runs getRoisBox(v,1,[0 0 0],roiList)), roiList ([] for a box),
%                          roiBoxMask (ROI runs: logical, box-sized, true at ROI voxels), analysis
%                          (viewGet(thisView,'analysis') after the run, cropped: name ('GLM'),
%                          type ('glmAnalStats' | 'deconvAnal'), groupName, function,
%                          reconcileFunction, mergeFunction, guiFunction, params, date, curOverlay,
%                          d (1 x 1 cell; d{1} holds every field glmAnalysis keeps: ehdr [box nEVs
%                          nComponents], s2 [box], scm, hrf, actualhrf, stimvol, stimNames,
%                          stimDurations, trialNum, EVmatrix, EVnames, nhdr, hdrlen,
%                          nHrfComponents, runTransitions, emptyEVcomponents, rdf, mdf, contrasts,
%                          restrictions, fTestNames, acquisitionDelay, designSupersampling,
%                          estimationSupersampling, volumes, dim, tr, concatInfo, varname, ...),
%                          overlays (1 x M struct array: name, data (1 x 1 cell: [box]), range,
%                          clip, colormap, colormapType, alpha, alphaOverlay,
%                          alphaOverlayExponent, interrogator, params (1 x 1 cell: scanParams),
%                          groupName, function, reconcileFunction, mergeFunction, date, ...)),
%                          paramsReturned (glmAnalysis' second output), saveCalls (the names the
%                          saveAnalysis stand-in received: {'GLM'}), estimatesVoxels (n x 3 scan
%                          voxels), estimates and estimatesIndices ([estimates, indices] =
%                          getEstimates(d{1}, convertOldGlmParams(analysis.params),
%                          estimatesVoxels) on the uncropped analysis, as glmPlot calls it:
%                          voxels without a value are dropped, estimatesIndices are the linear
%                          scan indices kept), estimatesError, log (glmAnalysis' command-window
%                          text), error ('' if none; 'not run: ...' when the dialogs did not give
%                          the intended settings), seconds (glmAnalysis alone)
%    ref.adjust            the multiple-comparison adjustments alone: source ('pValueMethods'),
%                          testNames (the two overlays used), p ([box 2]: that run's uncorrected
%                          'P [T (...)]' map of contrast 1 and 'P [F (...)]' map of F-test 1, as
%                          installed, cropped), cases (1 x K struct array: name, params
%                          (fdrAdjustment 1, fweAdjustment 1, testOutput, fdrMethod,
%                          fdrAssumption, fweMethod, trueNullsEstimationMethod,
%                          trueNullsEstimationThreshold), converted (transformStatistic's first
%                          output; [] for 'P value', where it is double(p)), fdr, fwe ([box 2]
%                          each: [converted, fdr, fwe] = transformStatistic(p, 'double',
%                          params)), error), trueH0 (1 x J struct array: method, threshold, test
%                          (1 | 2), numberTrueH0, lambda, error: estimateNumberTrueH0(
%                          p(:,:,:,test), params))
%    ref.sessionChanges    differences in the session folder's listing after the runs (a cell of
%                          'path|bytes|datenum' lines; {} expected)
%    ref.seconds           the whole script's time
%    ref.glmPlot           section F (for tests/test_glmplot_reference.py): glmPlot, the
%                          interrogator of these analyses, called as mrInterrogator calls it
%                          (overlay 1, scan 1, a voxel, ROI structs) on three of the runs made again
%                          with the same presets -- doubleGamma; deconvolution, loaded beside it
%                          (doubleGamma's analysis renamed 'GLM canonical' first, as glmAnalysis
%                          replaces an analysis of the same name), so that glmPlot draws the
%                          deconvolution's responses, hidden, under the GLM's; derivOr, two HRF
%                          components, where MATLAB's plotBetas stores two error bar objects into
%                          four slots -- with every figure invisible (DefaultFigureVisible 'off'
%                          during the section) and deleted after each case (not with
%                          closeGraphWin, which would keep its position in mrDEFAULTS), every case
%                          in try/catch. Fields: runs (1 x 3 struct array: name, params,
%                          analysisName, analysis -- cropped to ref.box as ref.runs' are --, log,
%                          error, seconds); cases (1 x 7 struct array: name ('voxel', 'roiA',
%                          'roisClip', 'roiEmpty', 'deconvolution', 'withDeconvolution', 'derivOr'),
%                          analysisName, analysisType, voxel, roiNums (of ref.rois), roiNames,
%                          clip (the r2 overlay's: clip(1) raised to 0.1 for roisClip and to 0.99
%                          for roiEmpty, put back after), log, error, figureNames, main (the
%                          figure: name; axes, uicontrols, legends and uipanels in the order they
%                          were made -- the figure's Children reversed --; each axes' title, labels,
%                          XLim, YLim, XTick, ColorOrder, Visible and its children in the order
%                          made with their type, Visible and data and look (XData, YData,
%                          YNegativeDelta, YPositiveDelta, XEndPoints, BarWidth, Color, FaceColor,
%                          EdgeColor, LineStyle, LineWidth, Marker, MarkerSize, MarkerFaceColor,
%                          MarkerEdgeColor, SeriesIndex where the object has them); each
%                          uicontrol's style, String, Value, Visible, the name of its callback and,
%                          for changeScale's edits, 'max' or 'min'; each legend's String), actions
%                          (a cell, one struct per control operated -- the error-bar popups of the
%                          voxel and of an ROI set to each entry, the voxel's HDR scale edits, the
%                          'Show deconvoluted HDR' and 'Hide estimated HDR' buttons -- name, the
%                          value set, error ('' if none) and the figure's state after it: the
%                          Visible of every child of every axes, every axes' YLim, the buttons'
%                          String), tseries (a cell, one struct per 'Plot the time series for ...'
%                          button pressed: button (its String), error (the callback's), figure (as
%                          main), actions (the EV checkboxes -- if the callback made them -- and
%                          'Subtract unchecked EVs from actual timeseries' toggled, each with the
%                          YData of the lines of both axes after it))); error
%
%  Not covered (outside the agreed scope, or not offered for this session): covCorrection,
%  spatial smoothing, nonLinearityCorrection, bootstrap and permutation tests, resampling-based
%  FWE, TFCE, hrfFslFlobs; parametricTests off (glmAnalysis then fails with outputStatistic: its
%  statistic cell is only made for parametric tests); a preprocess string (eventRelatedPreProcess
%  is not ported); design or estimation supersampling above 1 and stimDurationMode 'From file'
%  (mgl stimfiles: getStimvol refuses supersampling; 'From file' needs eventtimes stimfiles);
%  several scans (the group has one); a 'Whole volume' run (120 x 120 x 52 x 1680 would take many
%  minutes; the dialogs' output for it is recorded); the Show Design button (plotStims); the
%  other interrogators (suite glmv2plots).
%
%  Run time: each run reads the whole 5 GB time series once (cbiReadNifti reads whole volumes
%  when x or y is restricted), about 5-15 s; with the 31 glmAnalysisGUI calls and the 2
%  getGlmTestParamsGUI calls about 3-5 minutes in all, and about 1-2 minutes more for section F
%  (three runs, the time series of a voxel and an ROI). The file is about 10-25 MB. Needs mrTools
%  (with Plugin/GLM_v2) and mgl on the path,
%  the Statistics and Machine Learning Toolbox, and mrLoadRet not running. ref.meta
%  (referenceMeta.m) records the MATLAB version, the mrTools commit, the date and the arguments.
%
%   example:
%     addpath(genpath('~/proj/mrTools')); addpath(genpath('~/proj/mgl')); addpath ~/proj/mrPyTools/validation
%     glmv2_check('~/dataLocal/CB_data/CBPatient4_7T_20240228_scan3/CBPatient4_20240228_scan3')

if nargin < 1, help glmv2_check; return; end
tTotal = tic;
metaArgs = {sessionDir};
if isstring(sessionDir), sessionDir = char(sessionDir); end
sessionDir = expandHome(sessionDir);
thisDir = fileparts(mfilename('fullpath'));
origDir = pwd;
oldFigs = findall(0, 'Type', 'figure');

GROUP = 'Concatenation';
SCAN = 1;
VARNAME = 'location_x_orientation';
BOX = [61 90; 1 40; 22 24];
SCAN_DIMS = [120 120 52];
N_FRAMES = 1680;
MIN_BLOCKSIZE = 250000000;
% getEstimates' voxels: the best voxel, a strong one, a NaN one (dropped), a corner, two others
BOX_VOXELS = [82 34 22; 73 23 24; 61 1 22; 90 40 24; 75 20 23; 61 2 22];
% for the ROI runs: in ROI A, in ROI B, NaN in ROI B (dropped), in ROI A, outside (dropped)
ROI_VOXELS = [82 34 22; 73 23 24; 72 1 25; 83 35 22; 60 30 22];

global MLR
global mrDEFAULTS
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(glmv2_check) Please quit mrLoadRet first (mrQuit), then run glmv2_check again.');
end
needed = {'glmAnalysis', 'glmAnalysisGUI', 'getGlmScanParamsGUI', 'getGlmEVParamsGUI', ...
          'getGlmTestParamsGUI', 'getGlmAdvancedStatisticParamsGUI', 'hrfDoubleGamma', ...
          'hrfBoxcar', 'hrfDeconvolution', 'makeDesignMatrix', 'getGlmStatistics', ...
          'getEstimates', 'transformStatistic', 'estimateNumberTrueH0', 'getRoisBox', ...
          'convertOldGlmParams', 'loadScan', 'getStimvol', 'getROICoordinates', 'newView', ...
          'viewGet', 'viewSet', 'deleteView', 'mrParamsDefault', 'mrGetPref'};
for i = 1:length(needed)
  if exist(needed{i}, 'file') ~= 2
    error(['(glmv2_check) %s is not on the MATLAB path: addpath(genpath(''~/proj/mrTools'')) ' ...
           'first (GLM_v2 is mrTools/mrLoadRet/Plugin/GLM_v2).'], needed{i});
  end
end
needed = {'getTaskVarnames', 'getStimvolFromVarname'};
for i = 1:length(needed)
  if exist(needed{i}, 'file') ~= 2
    error(['(glmv2_check) mgl''s %s is not on the MATLAB path (the stimfiles are mgl''s): ' ...
           'addpath(genpath(''~/proj/mgl'')) first.'], needed{i});
  end
end
needed = {'gampdf', 'norminv'};
for i = 1:length(needed)
  if exist(needed{i}, 'file') ~= 2
    error('(glmv2_check) %s is missing: the Statistics and Machine Learning Toolbox is needed.', ...
          needed{i});
  end
end
if exist(fullfile(sessionDir, 'mrSession.mat'), 'file') ~= 2
  error('(glmv2_check) No mrSession.mat in %s', sessionDir);
end

ref = struct;
ref.meta = referenceMeta(mfilename, metaArgs);
ref.matlabVersion = version;
ref.date = datestr(now);
ref.sessionDir = sessionDir;

% the maxBlocksize preference as it is in memory now (the clean-up puts it back), the session
% folder's listing (compared at the end), then the clean-up -- registered before the stand-ins
% are made, so that it removes them whatever happens
mrGetPref('verbose');
prefHad = isstruct(mrDEFAULTS) && isfield(mrDEFAULTS, 'prefs') && isstruct(mrDEFAULTS.prefs) ...
          && isfield(mrDEFAULTS.prefs, 'maxBlocksize');
prefValue = [];
if prefHad, prefValue = mrDEFAULTS.prefs.maxBlocksize; end
sessionBefore = folderState(sessionDir);
stubDir = tempname;
cleanupObj = onCleanup(@() cleanUp(origDir, oldFigs, stubDir, prefHad, prefValue)); %#ok<NASGU>
ref.loopGuard = makeStubs(stubDir);
fprintf('(glmv2_check) stand-ins for saveAnalysis and mrErrorDlg in %s (loop guard %s)\n', ...
        stubDir, ref.loopGuard);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the view: group Concatenation, scan 1
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
v = openSession(sessionDir);
viewNum = viewGet(v, 'viewNum');
groupNum = viewGet(v, 'groupNum', GROUP);
if isempty(groupNum)
  error('(glmv2_check) No group %s in %s', GROUP, sessionDir);
end
v = viewSet(v, 'curGroup', groupNum);
v = viewSet(v, 'curScan', SCAN); %#ok<NASGU>
if ~stubActive('saveAnalysis', stubDir) || ~stubActive('mrErrorDlg', stubDir) || ...
   (strcmp(ref.loopGuard, 'on') && ~stubActive('mrParamsDefault', stubDir))
  % newView's mlrPath may have re-added mrTools above the stand-ins: put them first again
  addpath(stubDir);
  clear('saveAnalysis', 'mrErrorDlg', 'mrParamsDefault', 'glmv2CheckMrParamsDefault');
end

ref.prefs = struct;
prefNames = {'verbose', 'defaultPrecision', 'maxBlocksize', 'statisticalTestOutput', 'fslPath', ...
             'checkParamsConsistency', 'maxArrayWidthForParamsDialog', ...
             'maxArrayHeightForParamsDialog', 'overwritePolicy'};
for i = 1:length(prefNames)
  ref.prefs.(prefNames{i}) = mrGetPref(prefNames{i});
end
if isempty(ref.prefs.maxBlocksize) || ~isnumeric(ref.prefs.maxBlocksize) || ...
   ref.prefs.maxBlocksize < MIN_BLOCKSIZE
  % in memory only (getGlmStatistics' alloc would otherwise ask on the command line)
  mrDEFAULTS.prefs.maxBlocksize = MIN_BLOCKSIZE;
end
ref.prefs.maxBlocksizeUsed = mrGetPref('maxBlocksize');

v = viewGet(viewNum, 'view');
S = struct;
S.groupName = GROUP;
S.groupNum = groupNum;
S.nScans = viewGet(v, 'nScans');
S.scanNum = SCAN;
S.description = viewGet(v, 'description', SCAN);
S.scanDims = viewGet(v, 'scanDims', SCAN);
S.nFrames = viewGet(v, 'nFrames', SCAN);
S.framePeriod = viewGet(v, 'framePeriod', SCAN);
S.junkFrames = viewGet(v, 'junkFrames', SCAN);
S.totalJunkedFrames = viewGet(v, 'totalJunkedFrames', SCAN);
S.tseriesFile = viewGet(v, 'tseriesFile', SCAN);
S.stimFileNames = viewGet(v, 'stimFileName', SCAN);
S.scanXform = viewGet(v, 'scanXform', SCAN);
S.scanVoxelSize = viewGet(v, 'scanVoxelSize', SCAN);
S.runTransition = [];
concatInfo = viewGet(v, 'concatInfo', SCAN);
if isstruct(concatInfo) && isfield(concatInfo, 'runTransition')
  S.runTransition = concatInfo.runTransition;
end
clear concatInfo
ref.session = S;
if numel(S.scanDims) < 3 || ~isequal(S.scanDims(1:3), SCAN_DIMS) || ~isequal(S.nFrames, N_FRAMES)
  error(['(glmv2_check) %s scan %i is %s with %s frames, not the 7T session''s 120x120x52 with ' ...
         '1680 frames this script is written for.'], GROUP, SCAN, mat2str(S.scanDims), ...
        mat2str(S.nFrames));
end
boxString = sprintf('[%i %i;%i %i;%i %i]', BOX');
ref.box = BOX;
ref.boxString = boxString;

whichNames = {'glmAnalysis', 'glmAnalysisGUI', 'getGlmScanParamsGUI', 'getGlmEVParamsGUI', ...
              'getGlmTestParamsGUI', 'getGlmAdvancedStatisticParamsGUI', 'hrfDoubleGamma', ...
              'hrfBoxcar', 'hrfDeconvolution', 'makeDesignMatrix', 'stimCell2Mat', ...
              'testDesignMatrix', 'computeNormalEquations', 'getGlmStatistics', 'getEstimates', ...
              'transformStatistic', 'fweAdjust', 'estimateNumberTrueH0', 'makeContrastNames', ...
              'getRoisBox', 'convertOldGlmParams', 'loadScan', 'getStimvol', ...
              'getStimvolFromVarname', 'getTaskVarnames', 'mrDownsample', ...
              'defaultReconcileParams', 'mrParamsDefault', 'saveAnalysis', 'mrErrorDlg', ...
              'gampdf', 'norminv', 'cdf', 'cbiReadNifti'};
ref.which = struct;
for i = 1:length(whichNames)
  w = which(whichNames{i}, '-all');
  if ischar(w), w = {w}; end
  ref.which.(whichNames{i}) = w(:)';
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% A. the HRF models alone: [params, hrf] = feval(model, params, sampleDuration, sampleDelay, 1)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
hrfCases = {
  'doubleGammaDefaults',        'hrfDoubleGamma',   struct(),                                         1.5,  0.75
  'doubleGammaNoDelay',         'hrfDoubleGamma',   struct(),                                         1.5,  []
  'doubleGammaDelay0',          'hrfDoubleGamma',   struct(),                                         1.5,  0
  'doubleGammaDelay025',        'hrfDoubleGamma',   struct(),                                         1.5,  0.25
  'doubleGammaDelayAboveTR',    'hrfDoubleGamma',   struct(),                                         1.5,  2
  'doubleGammaCustom',          'hrfDoubleGamma',   struct('x', 5, 'y', 12, 'z', 4, 'description', 'custom'), 1, 0.5
  'doubleGammaShortY',          'hrfDoubleGamma',   struct('y', 5),                                   1.5,  0.75
  'doubleGammaSupersampled',    'hrfDoubleGamma',   struct(),                                         0.75, 0.375
  'doubleGammaDerivative',      'hrfDoubleGamma',   struct('includeDerivative', 1),                   1.5,  0.75
  'doubleGammaDerivativeCustom','hrfDoubleGamma',   struct('includeDerivative', 1, 'x', 7, 'y', 15, 'z', 3), 2, 1.3
  'doubleGammaIgnoredFields',   'hrfDoubleGamma',   struct('tmax', 30, 'shift', 2),                   1.5,  0.75
  'boxcarDefaults',             'hrfBoxcar',        struct(),                                         1.5,  0.75
  'boxcarDelayed',              'hrfBoxcar',        struct('delayS', 3, 'durationS', 6),              1.5,  0.75
  'boxcarRounding',             'hrfBoxcar',        struct('delayS', 1, 'durationS', 2.2),            1.5,  0.75
  'boxcarHalfSamples',          'hrfBoxcar',        struct('delayS', 2.5, 'durationS', 1),            1,    0.5
  'boxcarSupersampled',         'hrfBoxcar',        struct('delayS', 0.75, 'durationS', 1.25),        0.5,  0.25
  'deconvolutionDefaults',      'hrfDeconvolution', struct(),                                         1.5,  0.75
  'deconvolution12s',           'hrfDeconvolution', struct('hdrlenS', 12),                            1.5,  0.75
  'deconvolutionSupersampled',  'hrfDeconvolution', struct('hdrlenS', 15),                            0.75, 0.375
  'deconvolutionHalfSample',    'hrfDeconvolution', struct('hdrlenS', 3.75),                          1.5,  0.75
  };
hrfList = cell(1, size(hrfCases, 1));
for i = 1:size(hrfCases, 1)
  H = struct;
  H.name = hrfCases{i, 1};
  H.model = hrfCases{i, 2};
  H.params = hrfCases{i, 3};
  H.sampleDuration = hrfCases{i, 4};
  H.sampleDelay = hrfCases{i, 5};
  H.paramsOut = [];
  H.hrf = [];
  H.error = '';
  try
    resetLoopGuard();
    [paramsOut, hrf] = feval(H.model, H.params, H.sampleDuration, H.sampleDelay, 1);
    H.paramsOut = sanitize(paramsOut, [], []);
    H.hrf = hrf;
  catch e
    H.error = errorText(e);
  end
  hrfList{i} = H;
end
ref.hrf = catStructs(hrfList, 'hrf');
fprintf('(glmv2_check) A. %i HRF cases done\n', numel(hrfList));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the presets
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
base = struct;
base.groupName = GROUP;
base.analysisVolume = 'Subset box';
base.hrfModel = 'hrfDoubleGamma';
base.scanParams = {struct('subsetBox', boxString, 'varname', VARNAME)};
baseRoi = base;
baseRoi.analysisVolume = 'Loaded ROI(s)';
baseRoi.scanParams = {struct('varname', VARNAME)};
% (a)'s tests: contrasts giving each form of makeContrastNames' names, two F-tests
tests = setFields(base, 'contrasts', [1 0 0 0; 0 0 2 0; 1 -1 0 0; 1 1 0 0; 1 -1 1 -1], ...
                  'numberFtests', 2, 'restrictions', {eye(4), [1 -1 0 0; 0 0 1 -1]}, ...
                  'fTestNames', {'any condition', 'orientation within location'});
deriv = struct('includeDerivative', 1);

guis = {};
runs = {};

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% B. the dialogs alone (glmAnalysisGUI with defaultParams = 1, nothing run): settings their
%    checks change or refuse
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fprintf('(glmv2_check) B. dialog-only cases (each loads the 10 stimfiles a few times)\n');
guis{end+1} = guiCase(viewNum, 'defaults', struct(), '');
guis{end+1} = guiCase(viewNum, 'loadedRoiWithoutRois', ...
                      struct('groupName', GROUP, 'analysisVolume', 'Loaded ROI(s)'), '');
guis{end+1} = guiCase(viewNum, 'deconvolutionDefaults', ...
                      setFields(base, 'hrfModel', 'hrfDeconvolution'), '');
guis{end+1} = guiCase(viewNum, 'boxcarDefaults', setFields(base, 'hrfModel', 'hrfBoxcar'), '');
% the two settings getGlmTestParamsGUI refuses: through glmAnalysisGUI with defaultParams they
% loop for ever (header), so the statistics dialog is called alone, on glmAnalysisGUI's params
% for an accepted variant (two-sided T-tests; an orthogonal restriction) with the setting made
guis{end+1} = testDialogCase(viewNum, 'derivOrRight', ...
                             setFields(base, 'hrfParams', deriv, 'componentsCombination', 'Or', ...
                                       'componentsToTest', [1 1], 'contrasts', [1 -1 0 0]), ...
                             {'tTestSide', 'Right'});
guis{end+1} = testDialogCase(viewNum, 'nonOrthogonalRestriction', ...
                             setFields(base, 'contrasts', [1 -1 0 0], 'numberFtests', 1, ...
                                       'restrictions', {[1 -1 0 0; 0 0 1 -1]}, ...
                                       'fTestNames', {'not orthogonal'}), ...
                             {'restrictions', {[1 1 0 0; 1 0 0 0]}});
guis{end+1} = guiCase(viewNum, 'emptyContrastAndFtest', ...
                      setFields(base, 'contrasts', [1 0 0 0; 0 0 0 0; 0 1 0 0], ...
                                'numberFtests', 2, 'restrictions', {zeros(3, 4), eye(4)}, ...
                                'fTestNames', {'empty', 'any condition'}), '');
% restrictions without numberFtests: getGlmEVParamsGUI.m:60-66 only counts them when the params
% have a field 'params', so numberFtests is 0 and the restrictions are dropped
guis{end+1} = guiCase(viewNum, 'restrictionsWithoutNumber', ...
                      setFields(base, 'contrasts', [1 -1 0 0], 'restrictions', {eye(4)}, ...
                                'fTestNames', {'any condition'}), '');
p = setFields(base, 'numberEVs', 4, 'EVnames', {'EV a', 'EV b', 'EV c', 'EV d'});
p.scanParams{1}.stimToEVmatrix = [1 0 0 0; 0 1 0 0; 0 0 0 1; 0 0 0 1];
guis{end+1} = guiCase(viewNum, 'emptyEV', p, '');
guis{end+1} = guiCase(viewNum, 'fdrForcedByAlpha', ...
                      setFields(base, 'contrasts', [1 -1 0 0], 'fdrAdjustment', 0, ...
                                'alphaContrastOverlay', 'FDR'), '');
guis{end+1} = guiCase(viewNum, 'fweForcedByAlpha', ...
                      setFields(base, 'contrasts', [1 -1 0 0], 'fweAdjustment', 0, ...
                                'alphaContrastOverlay', 'FWE'), '');
guis{end+1} = guiCase(viewNum, 'contrastsAll', setFields(base, 'contrasts', 'all'), '');
guis{end+1} = guiCase(viewNum, 'saveNamePreset', setFields(base, 'saveName', 'myGLM'), '');
guis{end+1} = guiCase(viewNum, 'numberEVsTooLarge', setFields(base, 'numberEVs', 6), '');
p = base;
p.scanParams{1}.stimDurationMode = 'Set value';
p.scanParams{1}.stimDuration = 2.4;
guis{end+1} = guiCase(viewNum, 'setValueRounding', p, '');
guis{end+1} = guiCase(viewNum, 'wholeVolumeIgnoresBox', ...
                      setFields(base, 'analysisVolume', 'Whole volume'), '');
fprintf('(glmv2_check) B. %i dialog-only cases done\n', numel(guis));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% C. the runs on the subset box
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fprintf('(glmv2_check) C. runs on the box %s (each reads the whole time series once)\n', boxString);
[runs, guis] = addRun(runs, guis, viewNum, stubDir, 'doubleGamma', ...
  ['(a) hrfDoubleGamma defaults; 5 two-sided T-tests (every form of makeContrastNames'' names); ' ...
   '2 F-tests; FDR and FWE at their default methods; testOutput and outputStatistic defaults'], ...
  setFields(tests, 'fweAdjustment', 1), 'Subset box', SCAN, BOX, [], BOX_VOXELS, false);
[runs, guis] = addRun(runs, guis, viewNum, stubDir, 'derivOr', ...
  ['(b) includeDerivative (2 components), componentsCombination Or, two-sided; 3 contrasts, ' ...
   '1 F-test; FWE; outputStatistic and outputEstimatesAsOverlays'], ...
  setFields(base, 'hrfParams', deriv, 'componentsCombination', 'Or', 'componentsToTest', [1 1], ...
            'contrasts', [1 0 0 0; 1 -1 0 0; 1 -1 1 -1], 'numberFtests', 1, ...
            'restrictions', {[1 -1 0 0; 0 0 1 -1]}, ...
            'fTestNames', {'orientation within location'}, 'fweAdjustment', 1, ...
            'outputStatistic', 1, 'outputEstimatesAsOverlays', 1), ...
  'Subset box', SCAN, BOX, [], BOX_VOXELS, false);
[runs, guis] = addRun(runs, guis, viewNum, stubDir, 'derivAddRight', ...
  ['(b) includeDerivative, componentsCombination Add with componentsToTest [1 0.5], ' ...
   'tTestSide Right; 3 contrasts, 1 F-test; FWE; outputStatistic'], ...
  setFields(base, 'hrfParams', deriv, 'componentsCombination', 'Add', ...
            'componentsToTest', [1 0.5], 'tTestSide', 'Right', ...
            'contrasts', [1 -1 0 0; 0 0 1 -1; 1 1 1 1], 'numberFtests', 1, ...
            'restrictions', {[1 -1 1 -1]}, 'fTestNames', {'orientation'}, ...
            'fweAdjustment', 1, 'outputStatistic', 1), ...
  'Subset box', SCAN, BOX, [], BOX_VOXELS, false);
[runs, guis] = addRun(runs, guis, viewNum, stubDir, 'derivOneComponentLeft', ...
  ['(b) includeDerivative, componentsCombination Or with componentsToTest [1 0] (one ' ...
   'component), tTestSide Left; 2 contrasts, 1 F-test; outputStatistic'], ...
  setFields(base, 'hrfParams', deriv, 'componentsCombination', 'Or', ...
            'componentsToTest', [1 0], 'tTestSide', 'Left', ...
            'contrasts', [1 -1 0 0; 0 0 -1 1], 'numberFtests', 1, ...
            'restrictions', {eye(4)}, 'fTestNames', {'any condition'}, 'outputStatistic', 1), ...
  'Subset box', SCAN, BOX, [], BOX_VOXELS, false);
[runs, guis] = addRun(runs, guis, viewNum, stubDir, 'boxcar', ...
  ['(c) hrfBoxcar delayS 3 durationS 6; 2 contrasts, 1 F-test; no FDR/FWE, ' ...
   'alphaContrastOverlay Uncorrected'], ...
  setFields(base, 'hrfModel', 'hrfBoxcar', 'hrfParams', struct('delayS', 3, 'durationS', 6), ...
            'contrasts', [1 -1 0 0; 0 0 1 -1], 'numberFtests', 1, ...
            'restrictions', {eye(4)}, 'fTestNames', {'any condition'}, ...
            'fdrAdjustment', 0, 'fweAdjustment', 0, 'alphaContrastOverlay', 'Uncorrected'), ...
  'Subset box', SCAN, BOX, [], BOX_VOXELS, false);
[runs, guis] = addRun(runs, guis, viewNum, stubDir, 'deconvolution', ...
  ['(d) hrfDeconvolution hdrlenS 25 (17 components); no contrast; 2 F-tests ' ...
   '([1 0 0 0], eye(4)); FWE; outputStatistic'], ...
  setFields(base, 'hrfModel', 'hrfDeconvolution', 'hrfParams', struct('hdrlenS', 25), ...
            'numberFtests', 2, 'restrictions', {[1 0 0 0], eye(4)}, ...
            'fTestNames', {'response to condition 1', 'any response'}, ...
            'fweAdjustment', 1, 'outputStatistic', 1), ...
  'Subset box', SCAN, BOX, [], BOX_VOXELS, false);
[runs, guis] = addRun(runs, guis, viewNum, stubDir, 'zValue', ...
  ['(e) as doubleGamma; testOutput Z value, fdrMethod Step-up, fweMethod Single-step ' ...
   '(Bonferroni), alphaContrastOverlay FWE, outputStatistic'], ...
  setFields(tests, 'testOutput', 'Z value', 'fdrMethod', 'Step-up', 'fweAdjustment', 1, ...
            'fweMethod', 'Single-step (Bonferroni)', 'alphaContrastOverlay', 'FWE', ...
            'outputStatistic', 1), ...
  'Subset box', SCAN, BOX, [], BOX_VOXELS, false);
[runs, guis] = addRun(runs, guis, viewNum, stubDir, 'log10P', ...
  ['(e) as doubleGamma; testOutput -log10(P) value, fdrMethod Two-stage Step-up with ' ...
   'fdrAssumption None and trueNullsEstimationThreshold 0.1, fweMethod Hommel, ' ...
   'alphaContrastOverlay Uncorrected, statisticalThreshold 0.01'], ...
  setFields(tests, 'testOutput', '-log10(P) value', 'fdrMethod', 'Two-stage Step-up', ...
            'fdrAssumption', 'None', 'trueNullsEstimationThreshold', 0.1, ...
            'fweAdjustment', 1, 'fweMethod', 'Hommel', 'alphaContrastOverlay', 'Uncorrected', ...
            'statisticalThreshold', 0.01), ...
  'Subset box', SCAN, BOX, [], BOX_VOXELS, false);
[runs, guis, pSource] = addRun(runs, guis, viewNum, stubDir, 'pValueMethods', ...
  ['(e) as doubleGamma; testOutput P value, fdrMethod Multiple-stage Step-down, fweMethod ' ...
   'Step-up (Hochberg), alphaContrastOverlay None; its raw p-values are ref.adjust.p'], ...
  setFields(tests, 'testOutput', 'P value', 'fdrMethod', 'Multiple-stage Step-down', ...
            'fweAdjustment', 1, 'fweMethod', 'Step-up (Hochberg)', 'alphaContrastOverlay', 'None'), ...
  'Subset box', SCAN, BOX, [], BOX_VOXELS, true);
p = setFields(base, 'numberEVs', 3, 'contrasts', [1 -1 0; 1 1 -2], 'numberFtests', 1, ...
              'restrictions', {eye(3)}, 'fTestNames', {'any condition'});
p.scanParams{1}.stimToEVmatrix = [eye(3); 0 0 0];
p.scanParams{1}.stimDurationMode = 'Block';
p.scanParams{1}.highpassDesign = 0;
[runs, guis] = addRun(runs, guis, viewNum, stubDir, 'designBlock', ...
  ['stimDurationMode Block, highpassDesign 0, 3 EVs from the 4 conditions (the 4th ' ...
   'unmodelled); 2 contrasts, 1 F-test'], p, 'Subset box', SCAN, BOX, [], BOX_VOXELS, false);
p = setFields(base, 'contrasts', [1 -1 0 0; 0 0 1 -1], 'numberFtests', 1, ...
              'restrictions', {eye(4)}, 'fTestNames', {'any condition'});
p.scanParams{1}.stimDurationMode = 'Set value';
p.scanParams{1}.stimDuration = 3;
p.scanParams{1}.acquisitionDelay = 0.25;
p.scanParams{1}.supersamplingMode = 'Automatic';
[runs, guis] = addRun(runs, guis, viewNum, stubDir, 'designSetValue', ...
  ['stimDurationMode Set value with stimDuration 3 s, acquisitionDelay 0.25 s, ' ...
   'supersamplingMode Automatic; 2 contrasts, 1 F-test'], p, 'Subset box', SCAN, BOX, [], ...
  BOX_VOXELS, false);
p = setFields(base, 'numberEVs', 2, 'EVnames', {'orientation 45', 'orientation 135'}, ...
              'contrasts', [1 -1], 'tTestSide', 'Right', 'numberFtests', 0, ...
              'outputEstimatesAsOverlays', 1, 'fweAdjustment', 1, ...
              'fweMethod', 'Step-down (Holm)', 'alphaContrastOverlay', 'FWE');
p.scanParams{1}.stimToEVmatrix = [1 0; 0 1; 1 0; 0 1];
[runs, guis] = addRun(runs, guis, viewNum, stubDir, 'designEV', ...
  ['2 EVs combining the conditions (orientation 45 vs 135), contrast [1 -1] Right, no ' ...
   'F-test, outputEstimatesAsOverlays, fweMethod Step-down (Holm), alphaContrastOverlay FWE'], ...
  p, 'Subset box', SCAN, BOX, [], BOX_VOXELS, false);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% D. the multiple-comparison adjustments alone, on pValueMethods' raw p-values
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
ref.adjust = adjustGrid(pSource, 'pValueMethods');
fprintf('(glmv2_check) D. adjustments done%s\n', errorNote(ref.adjust.error));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% E. two ROIs in memory, in the scan's own frame, and the ROI runs
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
[gx, gy, gz] = ndgrid(80:84, 32:36, 20:24);
ball = [gx(:) gy(:) gz(:)]';
roiA = ball(:, sum((ball - repmat([82; 34; 22], 1, size(ball, 2))).^2, 1) <= 2);
roiB = [72 73 73 73 74 73; 1 1 2 23 23 24; 25 25 25 24 24 24];
roiDefs = {'glmv2RoiA', 'red', roiA; 'glmv2RoiB', 'green', roiB};
roiRecords = {};
try
  v = viewGet(viewNum, 'view');
  for r = 1:size(roiDefs, 1)
    v = addScanROI(v, roiDefs{r, 1}, roiDefs{r, 2}, roiDefs{r, 3});
  end
  for r = 1:size(roiDefs, 1)
    Q = struct;
    Q.name = viewGet(v, 'roiName', r);
    Q.color = roiDefs{r, 2};
    Q.coordsGiven = roiDefs{r, 3};
    Q.scanCoords = getROICoordinates(v, r, SCAN);
    Q.roi = sanitize(viewGet(v, 'roi', r), [], []);
    roiRecords{end+1} = Q; %#ok<AGROW>
  end
  ref.rois = catStructs(roiRecords, 'rois');
  roiError = '';
catch e
  ref.rois = [];
  roiError = errorText(e);
  fprintf('(glmv2_check) E. could not make the ROIs: %s\n', roiError);
end
if isempty(roiError)
  % the Visible ROI(s) dialog with no current ROI (showROIs 'selected')
  v = viewSet(viewGet(viewNum, 'view'), 'showROIs', 'selected'); %#ok<NASGU>
  guis{end+1} = guiCase(viewNum, 'visibleRoiWithoutSelection', ...
                        setFields(baseRoi, 'analysisVolume', 'Visible ROI(s)'), '');
  pRoi = setFields(baseRoi, 'contrasts', [1 0 0 0; 1 -1 1 -1], 'numberFtests', 1, ...
                   'restrictions', {eye(4)}, 'fTestNames', {'any condition'}, ...
                   'fweAdjustment', 1, 'outputStatistic', 1);
  fprintf('(glmv2_check) E. ROI runs\n');
  v = viewSet(viewGet(viewNum, 'view'), 'showROIs', 'all');
  [runs, guis] = addRun(runs, guis, viewNum, stubDir, 'roiLoaded', ...
    ['(f) analysisVolume Loaded ROI(s) (two ROIs, 25 voxels, 2 of them NaN in the data); ' ...
     '2 contrasts, 1 F-test; FWE; outputStatistic'], ...
    pRoi, 'Loaded ROI(s)', SCAN, [], 1:viewGet(v, 'numberOfROIs'), ROI_VOXELS, false);
  v = viewSet(viewGet(viewNum, 'view'), 'currentROI', 1);
  v = viewSet(v, 'showROIs', 'selected');
  [runs, guis] = addRun(runs, guis, viewNum, stubDir, 'roiVisible', ...
    ['(f) analysisVolume Visible ROI(s) with showROIs selected and ROI 1 current; ' ...
     '2 contrasts, 1 F-test; FWE; outputStatistic'], ...
    setFields(pRoi, 'analysisVolume', 'Visible ROI(s)'), 'Visible ROI(s)', SCAN, [], ...
    viewGet(v, 'visibleRois'), ROI_VOXELS, false);
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% F. glmPlot, the interrogator of these analyses, on three runs made again (ref.glmPlot)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fprintf('(glmv2_check) F. glmPlot on doubleGamma, deconvolution and derivOr, made again\n');
gpPresets = {
  'doubleGamma',   setFields(tests, 'fweAdjustment', 1)
  'deconvolution', setFields(base, 'hrfModel', 'hrfDeconvolution', ...
                             'hrfParams', struct('hdrlenS', 25), 'numberFtests', 2, ...
                             'restrictions', {[1 0 0 0], eye(4)}, ...
                             'fTestNames', {'response to condition 1', 'any response'}, ...
                             'fweAdjustment', 1, 'outputStatistic', 1)
  'derivOr',       setFields(base, 'hrfParams', deriv, 'componentsCombination', 'Or', ...
                             'componentsToTest', [1 1], ...
                             'contrasts', [1 0 0 0; 1 -1 0 0; 1 -1 1 -1], 'numberFtests', 1, ...
                             'restrictions', {[1 -1 0 0; 0 0 1 -1]}, ...
                             'fTestNames', {'orientation within location'}, ...
                             'fweAdjustment', 1, 'outputStatistic', 1, ...
                             'outputEstimatesAsOverlays', 1)
  };
ref.glmPlot = glmPlotSection(viewNum, stubDir, gpPresets, BOX, roiError);
fprintf('(glmv2_check) F. %i glmPlot cases done%s\n', numel(ref.glmPlot.cases), ...
        errorNote(ref.glmPlot.error));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the record
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
ref.defaultParams = catStructs(guis, 'defaultParams');
ref.runs = catStructs(runs, 'runs');
deleteView(viewGet(viewNum, 'view'));
clear global MLR
ref.sessionChanges = setxor(sessionBefore, folderState(sessionDir));
if ~isempty(ref.sessionChanges)
  warning('(glmv2_check) the session folder''s listing changed during the run: %s', ...
          strjoin(ref.sessionChanges(:)', '; '));
end
ref.seconds = toc(tTotal);

fprintf('(glmv2_check) summary:\n');
for k = 1:numel(runs)
  R = runs{k};
  nOverlays = 0;
  if isstruct(R.analysis) && isfield(R.analysis, 'overlays')
    nOverlays = numel(R.analysis.overlays);
  end
  if isempty(R.error)
    fprintf('  %-22s ok, %2i overlays, %5.1f s\n', R.name, nOverlays, R.seconds);
  else
    fprintf('  %-22s ERROR: %s\n', R.name, R.error);
  end
end
for k = 1:numel(guis)
  if ~isempty(guis{k}.error)
    fprintf('  dialogs %-22s ERROR: %s\n', guis{k}.name, guis{k}.error);
  end
end

outFile = fullfile(thisDir, 'reference_glmv2.mat');
save(outFile, 'ref', '-v7');
d = dir(outFile);
fprintf(['(glmv2_check) wrote %s (%.1f MB) in %.0f s. Now run python -m pytest ' ...
         'tests/test_glmv2_reference.py tests/test_glmv2_params_reference.py -rs in ' ...
         '~/proj/mrPyTools.\n'], outFile, d.bytes / 1e6, ref.seconds);
if d.bytes > 50e6
  warning('(glmv2_check) the reference file is larger than expected (%.1f MB)', d.bytes / 1e6);
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% helpers
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [runs, guis, P] = addRun(runs, guis, varargin)
% runCase, its run and its glmAnalysisGUI call appended to the lists
[R, G, P] = runCase(varargin{:});
runs{end+1} = R;
guis{end+1} = G;

function [R, G, P] = runCase(viewNum, stubDir, name, description, preset, expectVolume, ...
                             scanNum, runBox, roiList, voxels, wantP)
% one configuration: glmAnalysisGUI's params (defaultParams), checked, then glmAnalysis on them,
% then what it installed (cropped to the box) and getEstimates on a few voxels. An error is
% recorded (R.error), never fatal
R = emptyRun;
R.name = name;
R.description = description;
R.expectVolume = expectVolume;
R.roiList = roiList;
R.estimatesVoxels = voxels;
G = emptyGui;
G.name = name;
G.run = name;
P = [];
try
  [R, G, P] = runCaseBody(R, viewNum, stubDir, preset, expectVolume, scanNum, runBox, ...
                          roiList, voxels, wantP);
catch e
  R.error = ['the script failed here: ' errorText(e)];
  fprintf('(glmv2_check) %s: %s\n', name, R.error);
  removeAnalyses(viewNum);
end

function [R, G, P] = runCaseBody(R, viewNum, stubDir, preset, expectVolume, scanNum, runBox, ...
                                 roiList, voxels, wantP)
global gGlmv2CheckSaveCalls
P = [];
name = R.name;
R.preset = sanitize(preset, [], []);
fprintf('(glmv2_check) %s: glmAnalysisGUI (defaultParams)\n', name);
[G, params] = guiCase(viewNum, name, preset, name);
R.params = G.output;
if ~isempty(G.error)
  R.error = ['not run: glmAnalysisGUI failed: ' G.error];
  fprintf('(glmv2_check) %s: %s\n', name, R.error);
  return
end
v = viewGet(viewNum, 'view');
scanDims = viewGet(v, 'scanDims', scanNum);
scanDims = scanDims(1:3);
if any(strcmp(expectVolume, {'Loaded ROI(s)', 'Visible ROI(s)'}))
  % the box glmAnalysis computes for the ROIs (no margin: no covCorrection, no smoothing)
  try
    [runBox, whichRoi] = getRoisBox(v, scanNum, [0 0 0], roiList);
    R.roiBoxMask = any(whichRoi, 4);
  catch e
    R.error = ['not run: getRoisBox failed: ' errorText(e)];
    fprintf('(glmv2_check) %s: %s\n', name, R.error);
    return
  end
end
R.box = runBox;
problem = checkParams(params, expectVolume, scanNum, runBox);
if isempty(problem) && ~(stubActive('saveAnalysis', stubDir) && stubActive('mrErrorDlg', stubDir))
  problem = sprintf('saveAnalysis is %s, not the stand-in: glmAnalysis would save', ...
                    which('saveAnalysis'));
end
if ~isempty(problem)
  R.error = ['not run: ' problem];
  fprintf('(glmv2_check) %s: %s\n', name, R.error);
  return
end
fprintf('(glmv2_check) %s: glmAnalysis on %s %s\n', name, expectVolume, mat2str(runBox));
gGlmv2CheckSaveCalls = {};
h = @callGlmAnalysis;
v2 = []; pOut = []; err = []; %#ok<NASGU>
t0 = tic;
try
  R.log = evalc('[v2, pOut, err] = h(v, params);');
catch e
  err = e;
end
R.seconds = toc(t0);
clear v2
R.saveCalls = gGlmv2CheckSaveCalls;
if ~isempty(err)
  R.error = errorText(err);
  fprintf('(glmv2_check) %s: glmAnalysis failed: %s\n', name, R.error);
end
R.paramsReturned = sanitize(pOut, [], []);
% what it installed: the view's analyses were all removed after the previous run
v = viewGet(viewNum, 'view');
analysisNum = viewGet(v, 'currentAnalysis');
if ~isempty(analysisNum) && analysisNum > 0
  an = viewGet(v, 'analysis', analysisNum);
  try
    [estimates, indices] = getEstimates(an.d{scanNum}, convertOldGlmParams(an.params), voxels);
    R.estimates = sanitize(estimates, [], []);
    R.estimatesIndices = indices;
  catch e
    R.estimatesError = errorText(e);
  end
  if wantP
    P = pMaps(an, scanNum, runBox);
  end
  R.analysis = sanitize(an, scanDims, runBox);
  clear an
elseif isempty(R.error)
  R.error = 'glmAnalysis installed no analysis';
end
removeAnalyses(viewNum);
fprintf('(glmv2_check) %s: done in %.1f s%s\n', name, R.seconds, errorNote(R.error));

function removeAnalyses(viewNum)
% the view's analyses go (the next run starts from none; memory)
try
  v = viewGet(viewNum, 'view');
  n = viewGet(v, 'numberOfAnalyses');
  if ~isempty(n) && n > 0
    viewSet(v, 'deleteAnalysis', 1:n);
  end
catch
end

function [G, out] = guiCase(viewNum, name, preset, runName)
% glmAnalysisGUI as glmAnalysis calls it with defaultParams = 1 (mrParamsDefault in place of
% every dialog), on the view as it is now. An error is recorded (G.error), never fatal
G = emptyGui;
G.name = name;
G.run = runName;
out = [];
err = [];
t0 = tic;
try
  G.preset = sanitize(preset, [], []);
  v = viewGet(viewNum, 'view');
  h = @callGlmAnalysisGUI;
  G.log = evalc('[out, err] = h(v, preset);');
catch e
  err = e;
end
G.seconds = toc(t0);
if ~isempty(err)
  G.error = errorText(err);
end
try
  G.output = sanitize(out, [], []);
catch e
  G.error = ['sanitize: ' errorText(e)];
end
if isempty(runName)
  if isempty(out)
    outcome = 'refused (no params)';
  elseif isstruct(out) && isfield(out, 'analysisVolume')
    outcome = out.analysisVolume;
  else
    outcome = 'params';
  end
  fprintf('(glmv2_check)   %-28s %s%s\n', name, outcome, errorNote(G.error));
end

function [out, err] = callGlmAnalysisGUI(v, preset)
out = [];
err = [];
try
  resetLoopGuard();
  out = glmAnalysisGUI('thisView', v, 'params', preset, 'defaultParams', 1);
catch e
  err = e;
end

function [out, err] = callGlmTestParamsGUI(v, params)
out = [];
err = [];
try
  resetLoopGuard();
  out = getGlmTestParamsGUI(v, params, 1);
catch e
  err = e;
end

function G = testDialogCase(viewNum, name, acceptedPreset, changes)
% getGlmTestParamsGUI(thisView, params, 1) alone (dialog-only): params are glmAnalysisGUI's
% output for acceptedPreset with the name / value pairs of changes set -- the setting its checks
% refuse, which through glmAnalysisGUI with defaultParams would loop for ever (header). An error
% is recorded (G.error), never fatal
G = emptyGui;
G.name = name;
G.run = '';
G.dialog = 'getGlmTestParamsGUI';
out = [];
err = [];
accepted = [];
t0 = tic;
try
  G.preset = sanitize(setFields(acceptedPreset, changes{:}), [], []);
  v = viewGet(viewNum, 'view');
  h = @callGlmAnalysisGUI;
  evalc('[accepted, err] = h(v, acceptedPreset);');
  if ~isempty(err)
    error('glmv2check:accepted', 'glmAnalysisGUI failed on the accepted variant: %s', ...
          errorText(err));
  end
  if isempty(accepted) || ~isstruct(accepted)
    error('glmv2check:accepted', 'glmAnalysisGUI refused the accepted variant');
  end
  given = setFields(accepted, changes{:});
  G.input = sanitize(given, [], []);
  h2 = @callGlmTestParamsGUI;
  G.log = evalc('[out, err] = h2(v, given);');
catch e
  err = e;
end
G.seconds = toc(t0);
if ~isempty(err)
  G.error = errorText(err);
end
try
  G.output = sanitize(out, [], []);
catch e
  G.error = ['sanitize: ' errorText(e)];
end
if isempty(out)
  outcome = 'refused (no params)';
else
  outcome = 'params';
end
fprintf('(glmv2_check)   %-28s getGlmTestParamsGUI: %s%s\n', name, outcome, errorNote(G.error));

function [v2, pOut, err] = callGlmAnalysis(v, params)
v2 = [];
pOut = [];
err = [];
try
  resetLoopGuard();
  [v2, pOut] = glmAnalysis(v, params);
catch e
  err = e;
end

function resetLoopGuard
% the loop guard's count of mrParamsDefault calls starts again (makeStubs)
global gGlmv2CheckDefaultCalls
gGlmv2CheckDefaultCalls = 0;

function problem = checkParams(params, expectVolume, scanNum, runBox)
% '' if glmAnalysisGUI gave the intended settings and the analysis is small, else why not
problem = '';
if isempty(params) || ~isstruct(params)
  problem = 'glmAnalysisGUI returned no params (its checks refused the settings)';
  return
end
if ~isfield(params, 'analysisVolume') || ~ischar(params.analysisVolume) || ...
   ~strcmp(params.analysisVolume, expectVolume)
  problem = sprintf('analysisVolume is not ''%s''', expectVolume);
  return
end
if ~isfield(params, 'scanNum') || ~isequal(params.scanNum, scanNum)
  problem = sprintf('scanNum is not %i', scanNum);
  return
end
flags = {'spatialSmoothing', 'covCorrection', 'TFCE', 'bootstrapTests', 'permutationTests', ...
         'bootstrapFweAdjustment', 'permutationFweAdjustment'};
for i = 1:length(flags)
  if isfield(params, flags{i}) && ~isempty(params.(flags{i})) && any(params.(flags{i})(:) ~= 0)
    problem = sprintf('%s is on', flags{i});
    return
  end
end
if isempty(runBox) || ~isequal(size(runBox), [3 2]) || any(runBox(:, 2) < runBox(:, 1))
  problem = 'no box';
  return
end
if prod(runBox(:, 2) - runBox(:, 1) + 1) > 20000
  problem = sprintf('the box %s is larger than intended', mat2str(runBox));
  return
end
if strcmp(expectVolume, 'Subset box')
  given = [];
  try
    given = eval(params.scanParams{scanNum}.subsetBox);
  catch
  end
  if ~isequal(given, runBox)
    problem = 'scanParams.subsetBox is not the intended box';
  end
end

function P = pMaps(an, scanNum, runBox)
% the uncorrected p maps of the first T-test and the first F-test ('P [T (...)]', 'P [F (...)]'),
% cropped to the box, as ref.adjust's input
P = struct;
P.names = {};
P.p = [];
P.error = '';
try
  names = {an.overlays.name};
  iT = find(strncmp(names, 'P [T (', 6), 1);
  iF = find(strncmp(names, 'P [F (', 6), 1);
  if isempty(iT) || isempty(iF)
    P.error = 'no uncorrected P [T (...)] / P [F (...)] overlay';
    return
  end
  P.names = names([iT iF]);
  b = runBox;
  pT = an.overlays(iT).data{scanNum};
  pF = an.overlays(iF).data{scanNum};
  P.p = cat(4, pT(b(1,1):b(1,2), b(2,1):b(2,2), b(3,1):b(3,2)), ...
            pF(b(1,1):b(1,2), b(2,1):b(2,2), b(3,1):b(3,2)));
catch e
  P.error = errorText(e);
end

function A = adjustGrid(P, sourceName)
% transformStatistic (FDR, FWE, the test output conversion) and estimateNumberTrueH0 for every
% method the advanced statistics dialog offers, on the same two p maps
A = struct;
A.source = sourceName;
A.testNames = {};
A.p = [];
A.cases = [];
A.trueH0 = [];
A.error = '';
if isempty(P) || ~isempty(P.error) || isempty(P.p)
  if isempty(P)
    A.error = 'no p maps (the source run failed)';
  else
    A.error = ['no p maps: ' P.error];
  end
  return
end
A.testNames = P.names;
A.p = P.p;
indep = 'Independence/Positive dependence';
cases = {
  'stepUp_bonferroni',                       'Step-up',                  indep,  'Single-step (Bonferroni)', 'Least Squares',        0.05, 'P value'
  'stepUpNone_holm',                         'Step-up',                  'None', 'Step-down (Holm)',         'Least Squares',        0.05, 'P value'
  'adaptiveLeastSquares_adaptiveStepDown',   'Adaptive Step-up',         indep,  'Adaptive Step-down',       'Least Squares',        0.05, 'P value'
  'adaptiveLowestSlope_adaptiveSingleStep',  'Adaptive Step-up',         indep,  'Adaptive Single-step',     'Lowest Slope',         0.05, 'P value'
  'adaptiveCutoff_adaptiveStepDown',         'Adaptive Step-up',         indep,  'Adaptive Step-down',       'Raw P-values Cut-off', 0.05, 'P value'
  'adaptiveCutoffNone_adaptiveSingleStep',   'Adaptive Step-up',         'None', 'Adaptive Single-step',     'Raw P-values Cut-off', 0.2,  'P value'
  'adaptiveLowestSlopeNone_adaptiveStepDown','Adaptive Step-up',         'None', 'Adaptive Step-down',       'Lowest Slope',         0.05, 'P value'
  'twoStage_hochberg',                       'Two-stage Step-up',        indep,  'Step-up (Hochberg)',       'Least Squares',        0.05, 'P value'
  'twoStageNone_hommel',                     'Two-stage Step-up',        'None', 'Hommel',                   'Least Squares',        0.2,  'P value'
  'multiStageStepDown_hommel',               'Multiple-stage Step-down', indep,  'Hommel',                   'Least Squares',        0.05, 'P value'
  'multiStageStepUp_hochberg',               'Multiple-stage Step-up',   indep,  'Step-up (Hochberg)',       'Least Squares',        0.05, 'P value'
  'multiStageStepUpNone_bonferroni',         'Multiple-stage Step-up',   'None', 'Single-step (Bonferroni)', 'Least Squares',        0.2,  'P value'
  'zValue_defaults',                         'Adaptive Step-up',         indep,  'Adaptive Step-down',       'Least Squares',        0.05, 'Z value'
  'log10P_stepUp_holm',                      'Step-up',                  indep,  'Step-down (Holm)',         'Least Squares',        0.05, '-log10(P) value'
  };
C = cell(1, size(cases, 1));
for i = 1:size(cases, 1)
  c = struct;
  c.name = cases{i, 1};
  prm = struct;
  prm.fdrAdjustment = 1;
  prm.fweAdjustment = 1;
  prm.testOutput = cases{i, 7};
  prm.fdrMethod = cases{i, 2};
  prm.fdrAssumption = cases{i, 3};
  prm.fweMethod = cases{i, 4};
  prm.trueNullsEstimationMethod = cases{i, 5};
  prm.trueNullsEstimationThreshold = cases{i, 6};
  c.params = prm;
  c.converted = [];
  c.fdr = [];
  c.fwe = [];
  c.error = '';
  try
    [converted, fdr, fwe] = transformStatistic(P.p, 'double', prm);
    if ~strcmp(prm.testOutput, 'P value')
      c.converted = converted;
    end
    c.fdr = fdr;
    c.fwe = fwe;
  catch e
    c.error = errorText(e);
  end
  C{i} = c;
end
A.cases = catStructs(C, 'adjust.cases');
nullMethods = {'Least Squares', 'Lowest Slope', 'Raw P-values Cut-off'};
thresholds = [0.05 0.2];
T = {};
for m = 1:length(nullMethods)
  for t = 1:length(thresholds)
    for k = 1:size(P.p, 4)
      h = struct;
      h.method = nullMethods{m};
      h.threshold = thresholds(t);
      h.test = k;
      h.numberTrueH0 = [];
      h.lambda = [];
      h.error = '';
      try
        prm = struct;
        prm.trueNullsEstimationMethod = nullMethods{m};
        prm.trueNullsEstimationThreshold = thresholds(t);
        [h.numberTrueH0, h.lambda] = estimateNumberTrueH0(P.p(:, :, :, k), prm);
      catch e
        h.error = errorText(e);
      end
      T{end+1} = h; %#ok<AGROW>
    end
  end
end
A.trueH0 = catStructs(T, 'adjust.trueH0');

function R = emptyRun
% every run's fields, in one order (so that the runs make a struct array)
R = struct;
R.name = '';
R.description = '';
R.expectVolume = '';
R.preset = [];
R.params = [];
R.box = [];
R.roiList = [];
R.roiBoxMask = [];
R.analysis = [];
R.paramsReturned = [];
R.saveCalls = {};
R.estimatesVoxels = [];
R.estimates = [];
R.estimatesIndices = [];
R.estimatesError = '';
R.log = '';
R.error = '';
R.seconds = NaN;

function G = emptyGui
% every dialog call's fields, in one order (so that the calls make a struct array)
G = struct;
G.name = '';
G.run = '';
G.dialog = 'glmAnalysisGUI';
G.preset = [];
G.input = [];
G.output = [];
G.log = '';
G.error = '';
G.seconds = NaN;

function s = catStructs(c, what)
% a cell of structs with the same fields as a 1 x N struct array (kept as the cell, with a
% warning, if they cannot be concatenated -- not expected)
if isempty(c)
  s = [];
  return
end
try
  s = [c{:}];
catch e
  warning('(glmv2_check) ref.%s kept as a cell array: %s', what, e.message);
  s = c;
end

function s = setFields(s, varargin)
% s with the fields of the name / value pairs set (cell values as they are)
for i = 1:2:length(varargin)
  s.(varargin{i}) = varargin{i + 1};
end

function x = sanitize(x, scanDims, runBox)
% what the reference keeps of x: function handles as their names ('@name'), string objects as
% char, other objects as '<class>', sparse matrices full; in a cell, the element after a
% 'callback' or 'callbackArg' keyword (an mrParamsDialog entry) as a one-line description; and,
% given scanDims and runBox, every numeric or logical array whose first three dimensions are the
% scan's cropped to the box (trailing dimensions kept)
if isstruct(x)
  f = fieldnames(x);
  for i = 1:numel(x)
    for k = 1:numel(f)
      x(i).(f{k}) = sanitize(x(i).(f{k}), scanDims, runBox);
    end
  end
elseif iscell(x)
  skip = false;
  for i = 1:numel(x)
    if skip
      skip = false;
      continue
    end
    if ischar(x{i}) && any(strcmpi(x{i}, {'callback', 'callbackArg'})) && i < numel(x)
      x{i + 1} = describeValue(x{i + 1});
      skip = true;
    else
      x{i} = sanitize(x{i}, scanDims, runBox);
    end
  end
elseif isa(x, 'function_handle')
  x = handleName(x);
elseif isstring(x)
  if isscalar(x)
    x = char(x);
  else
    x = cellstr(x);
  end
elseif (isnumeric(x) || islogical(x)) && issparse(x)
  x = full(x);
elseif isnumeric(x) || islogical(x)
  if ~isempty(scanDims) && ndims(x) >= 3
    sz = size(x);
    if isequal(sz(1:3), scanDims(1:3))
      b = runBox;
      x = x(b(1,1):b(1,2), b(2,1):b(2,2), b(3,1):b(3,2), :);
      x = reshape(x, [(b(:, 2) - b(:, 1) + 1)' sz(4:end)]);
    end
  end
elseif ischar(x)
  % kept
elseif isobject(x) || isjava(x)
  x = sprintf('<%s>', class(x));
end

function s = describeValue(x)
% a one-line description of a dialog callback or its arguments
if isa(x, 'function_handle')
  s = handleName(x);
elseif iscell(x)
  parts = cell(1, numel(x));
  for i = 1:numel(x)
    parts{i} = describeValue(x{i});
  end
  s = ['{', strjoin(parts, ', '), '}'];
elseif ischar(x) && size(x, 1) <= 1
  s = ['''' x ''''];
elseif (isnumeric(x) || islogical(x)) && ismatrix(x) && numel(x) <= 16 && ~issparse(x)
  s = mat2str(double(x), 17);
else
  sz = sprintf('%ix', size(x));
  s = sprintf('<%s %s>', sz(1:end-1), class(x));
end

function s = handleName(h)
s = func2str(h);
if isempty(s) || s(1) ~= '@'
  s = ['@' s];
end

function s = errorText(e)
% the message and where it was raised (the caller of the mrErrorDlg stand-in)
s = e.message;
st = e.stack;
k = 1;
while k <= numel(st) && strcmp(st(k).name, 'mrErrorDlg')
  k = k + 1;
end
if k <= numel(st)
  s = sprintf('%s (%s, line %i)', s, st(k).name, st(k).line);
end

function s = errorNote(err)
if isempty(err)
  s = '';
else
  s = sprintf(' (error: %s)', err);
end

function tf = stubActive(name, stubDir)
% whether MATLAB finds the stand-in name.m in stubDir first
w = which(name);
[~, leaf] = fileparts(stubDir);
tf = ~isempty(w) && (strcmp(w, fullfile(stubDir, [name '.m'])) || ...
                     ~isempty(strfind(w, [leaf filesep name '.m']))); %#ok<STREMP>

function loopGuard = makeStubs(stubDir)
% the stand-ins, in a folder of tempname put first on the path (cleanUp removes both); returns
% the loop guard's state ('on', or 'off: <why>')
if ~mkdir(stubDir)
  error('(glmv2_check) could not make the folder %s for the stand-ins', stubDir);
end
writeLines(fullfile(stubDir, 'saveAnalysis.m'), {
  'function saveAnalysis(view, analysisName, confirm) %#ok<INUSD>'
  '% SAVEANALYSIS  written by glmv2_check for its run and deleted after it: glmAnalysis.m:1026'
  '% saves the analysis it has just installed into the session, unconditionally. This stand-in'
  '% records the call (the analysis name) and writes nothing.'
  'global gGlmv2CheckSaveCalls'
  'if ~iscell(gGlmv2CheckSaveCalls), gGlmv2CheckSaveCalls = {}; end'
  'if nargin < 2, analysisName = ''''; end'
  'if ~ischar(analysisName), analysisName = num2str(analysisName); end'
  'gGlmv2CheckSaveCalls{end+1} = analysisName;'
  });
writeLines(fullfile(stubDir, 'mrErrorDlg.m'), {
  'function mrErrorDlg(errstr)'
  '% MRERRORDLG  written by glmv2_check for its run and deleted after it: mrTools'' mrErrorDlg'
  '% stops in the debugger (keyboard) unless the verbose preference is ''Yes''; this stand-in'
  '% raises the error, so that glmv2_check records it and goes on.'
  'if nargin < 1, errstr = ''(mrErrorDlg) error''; end'
  'if ~ischar(errstr), errstr = num2str(errstr); end'
  'error(''glmv2check:mrErrorDlg'', ''%s'', errstr);'
  });
% the loop guard: mrTools' own mrParamsDefault.m copied under another name (only its function
% line renamed), behind a stand-in that counts the calls since resetLoopGuard and errors past
% 60 -- read before the folder goes on the path, so which() finds mrTools' file
loopGuard = 'off: mrParamsDefault.m not found as an .m file';
src = which('mrParamsDefault');
[~, ~, ext] = fileparts(src);
if ~isempty(src) && strcmp(ext, '.m')
  txt = fileread(src);
  renamed = regexprep(txt, '^(\s*function\s+(?:[^=\n]*=\s*)?)mrParamsDefault\>', ...
                      '$1glmv2CheckMrParamsDefault', 'once', 'lineanchors');
  if strcmp(renamed, txt)
    loopGuard = sprintf('off: no function line to rename in %s', src);
  else
    fid = fopen(fullfile(stubDir, 'glmv2CheckMrParamsDefault.m'), 'w');
    if fid < 0
      loopGuard = 'off: could not write the copy';
    else
      fwrite(fid, renamed, 'char');
      fclose(fid);
      writeLines(fullfile(stubDir, 'mrParamsDefault.m'), {
        'function params = mrParamsDefault(paramInfo)'
        '% MRPARAMSDEFAULT  written by glmv2_check for its run and deleted after it: mrTools'''
        '% own mrParamsDefault (its copy glmv2CheckMrParamsDefault) behind a counter. With'
        '% defaultParams, glmAnalysisGUI asks for the same default answer again whenever one of'
        '% its checks refuses it -- for ever --, so past 60 calls since glmv2_check reset the'
        '% counter (before each glmAnalysisGUI, getGlmTestParamsGUI, glmAnalysis and HRF call;'
        '% a normal glmAnalysisGUI call makes about 10) this raises an error, which glmv2_check'
        '% records.'
        'global gGlmv2CheckDefaultCalls'
        'if isempty(gGlmv2CheckDefaultCalls), gGlmv2CheckDefaultCalls = 0; end'
        'gGlmv2CheckDefaultCalls = gGlmv2CheckDefaultCalls + 1;'
        'if gGlmv2CheckDefaultCalls > 60'
        '  error(''glmv2check:loop'', [''(glmv2_check) mrParamsDefault called %i times in one '' ...'
        '        ''dialog call: the dialogs loop (a check refuses the default answer, which is '' ...'
        '        ''asked for again)''], gGlmv2CheckDefaultCalls);'
        'end'
        'params = glmv2CheckMrParamsDefault(paramInfo);'
        });
      loopGuard = 'on';
    end
  end
end
addpath(stubDir);
clear('saveAnalysis', 'mrErrorDlg', 'mrParamsDefault', 'glmv2CheckMrParamsDefault');
if strcmp(loopGuard, 'on')
  % check the guard on one call before relying on it; without it the script runs as before
  ok = false;
  try
    resetLoopGuard();
    probe = mrParamsDefault({{'glmv2CheckProbe', 1, 'probe'}});
    ok = stubActive('mrParamsDefault', stubDir) && isstruct(probe) && ...
         isfield(probe, 'glmv2CheckProbe') && isequal(probe.glmv2CheckProbe, 1) && ...
         isfield(probe, 'paramInfo');
  catch e
    loopGuard = ['off: the stand-in failed its check: ' e.message];
  end
  if ~ok
    if strcmp(loopGuard, 'on'), loopGuard = 'off: the stand-in failed its check'; end
    for f = {'mrParamsDefault.m', 'glmv2CheckMrParamsDefault.m'}
      if exist(fullfile(stubDir, f{1}), 'file'), delete(fullfile(stubDir, f{1})); end
    end
    rmpath(stubDir);
    addpath(stubDir);
    clear('mrParamsDefault', 'glmv2CheckMrParamsDefault');
  end
end

function writeLines(fileName, lines)
fid = fopen(fileName, 'w');
if fid < 0
  error('(glmv2_check) could not write %s', fileName);
end
fprintf(fid, '%s\n', lines{:});
fclose(fid);

function removeStubs(stubDir)
% the stand-ins leave the path, MATLAB's memory and the disk
if isempty(stubDir), return; end
try
  if ~isempty(strfind(path, stubDir)) %#ok<STREMP>
    rmpath(stubDir);
  end
catch
end
try
  clear('saveAnalysis', 'mrErrorDlg', 'mrParamsDefault', 'glmv2CheckMrParamsDefault');
catch
end
try
  stubFiles = {'saveAnalysis.m', 'mrErrorDlg.m', 'mrParamsDefault.m', ...
               'glmv2CheckMrParamsDefault.m'};
  for i = 1:length(stubFiles)
    f = fullfile(stubDir, stubFiles{i});
    if exist(f, 'file')
      delete(f);
    end
  end
  if exist(stubDir, 'dir')
    rmdir(stubDir);
  end
catch
end

function cleanUp(origDir, oldFigs, stubDir, prefHad, prefValue)
% whatever happened: the views (the global MLR), the preference raised in memory, the
% stand-ins, the figures made during the run (warning dialogs, wait bars), the folder
global mrDEFAULTS
try
  clear global MLR
catch
end
try
  if isstruct(mrDEFAULTS) && isfield(mrDEFAULTS, 'prefs') && isstruct(mrDEFAULTS.prefs)
    if prefHad
      mrDEFAULTS.prefs.maxBlocksize = prefValue;
    elseif isfield(mrDEFAULTS.prefs, 'maxBlocksize')
      mrDEFAULTS.prefs = rmfield(mrDEFAULTS.prefs, 'maxBlocksize');
    end
  end
catch
end
removeStubs(stubDir);
try
  clear global gGlmv2CheckSaveCalls gGlmv2CheckDefaultCalls
catch
end
try
  newFigs = setdiff(findall(0, 'Type', 'figure'), oldFigs);
  for i = 1:length(newFigs)
    try
      set(newFigs(i), 'CloseRequestFcn', 'closereq');
      delete(newFigs(i));
    catch
    end
  end
catch
end
try
  cd(origDir);
catch
end

function v = openSession(sessionDir)
% a view on the session, without a window (as scripts use mrTools)
cd(sessionDir);
clear global MLR
global MLR %#ok<NUSED>
v = newView;
if isempty(v), error('(glmv2_check) could not open a view on %s', sessionDir); end

function v = addScanROI(v, name, color, coords)
% an ROI in the current scan's own voxels: getROICoordinates returns exactly coords
roi = struct;
roi.name = name;
roi.viewType = 'Volume';
roi.color = color;
roi.voxelSize = viewGet(v, 'scanVoxelSize');
roi.xform = viewGet(v, 'scanXform');
roi.sformCode = viewGet(v, 'scanSformCode');
roi.vol2mag = viewGet(v, 'scanVol2mag');
roi.vol2tal = viewGet(v, 'scanVol2tal');
roi.coords = [coords; ones(1, size(coords, 2))];
v = viewSet(v, 'newROI', roi);

function state = folderState(d)
% the session folder's files, recursively, as 'path|bytes|datenum' lines (hidden files left out)
state = {};
try
  l = dir(fullfile(d, '**', '*'));
  l = l(~strncmp({l.name}, '.', 1));
  state = cell(1, numel(l));
  for i = 1:numel(l)
    state{i} = sprintf('%s|%d|%.6f', fullfile(l(i).folder, l(i).name), l(i).bytes, l(i).datenum);
  end
catch
end

function p = expandHome(p)
if ~isempty(p) && p(1) == '~'
  p = fullfile(getenv('HOME'), p(2:end));
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% section F: glmPlot
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function P = glmPlotSection(viewNum, stubDir, presets, runBox, roiError)
% section F (header, ref.glmPlot): the runs of presets made again -- glmAnalysis with the
% stand-ins in place, so nothing is saved -- and glmPlot's cases on them. The figures are
% invisible during the section (DefaultFigureVisible, put back by onCleanup) and each case
% deletes the figures it made. Every run and case is recorded with its error, never fatal
global MLR
P = struct;
P.runs = {};
P.cases = {};
P.error = '';
oldVisible = get(0, 'DefaultFigureVisible');
restoreVisible = onCleanup(@() set(0, 'DefaultFigureVisible', oldVisible)); %#ok<NASGU>
set(0, 'DefaultFigureVisible', 'off');
if exist('glmPlot', 'file') ~= 2
  P.error = 'glmPlot is not on the MATLAB path';
  P.runs = [];
  P.cases = [];
  return
end
try
  removeAnalyses(viewNum);
  v = viewGet(viewNum, 'view');
  roiNums = [];
  if isempty(roiError)
    roiNums = 1:viewGet(v, 'numberOfROIs');
  end
  firstRoi = roiNums(1:min(1, numel(roiNums)));
  % the canonical GLM alone
  [R, anDG] = glmPlotRun(viewNum, stubDir, presets{1, 1}, presets{1, 2}, runBox);
  if ~isempty(anDG)
    % glmAnalysis replaces an analysis of the same name ('GLM'): this one is kept as another
    MLR.views{viewNum}.analyses{anDG}.name = 'GLM canonical';
    R.analysisName = 'GLM canonical';
    if isstruct(R.analysis), R.analysis.name = 'GLM canonical'; end
  end
  P.runs{end+1} = R;
  if ~isempty(anDG)
    P.cases{end+1} = glmPlotCase(viewNum, 'voxel', anDG, [82 34 22], [], [], ...
                                 {'voxelPopup', 'scale', 'tseries'});
    if ~isempty(roiNums)
      P.cases{end+1} = glmPlotCase(viewNum, 'roiA', anDG, [82 34 22], firstRoi, [], ...
                                   {'roiPopup', 'tseries'});
      P.cases{end+1} = glmPlotCase(viewNum, 'roisClip', anDG, [73 23 24], roiNums, 0.1, {});
      P.cases{end+1} = glmPlotCase(viewNum, 'roiEmpty', anDG, [73 23 24], roiNums(end), ...
                                   0.99, {});
    end
  end
  % the deconvolution, loaded beside it: alone, then under the canonical GLM's responses
  [R, anDC] = glmPlotRun(viewNum, stubDir, presets{2, 1}, presets{2, 2}, runBox);
  P.runs{end+1} = R;
  if ~isempty(anDC)
    P.cases{end+1} = glmPlotCase(viewNum, 'deconvolution', anDC, [82 34 22], firstRoi, [], ...
                                 {'tseries'});
    if ~isempty(anDG)
      P.cases{end+1} = glmPlotCase(viewNum, 'withDeconvolution', anDG, [82 34 22], firstRoi, ...
                                   [], {'deconvButtons'});
    end
  end
  removeAnalyses(viewNum);
  % two HRF components ('Or')
  [R, anDO] = glmPlotRun(viewNum, stubDir, presets{3, 1}, presets{3, 2}, runBox);
  P.runs{end+1} = R;
  if ~isempty(anDO)
    P.cases{end+1} = glmPlotCase(viewNum, 'derivOr', anDO, [82 34 22], [], [], {});
  end
  removeAnalyses(viewNum);
catch e
  P.error = ['the script failed here: ' errorText(e)];
  fprintf('(glmv2_check) F: %s\n', P.error);
  removeAnalyses(viewNum);
end
P.runs = catStructs(P.runs, 'glmPlot.runs');
P.cases = catStructs(P.cases, 'glmPlot.cases');

function [R, analysisNum] = glmPlotRun(viewNum, stubDir, name, preset, runBox)
% a run of section F: glmAnalysisGUI's params (defaultParams) and glmAnalysis on them, checked
% as runCaseBody checks them; the analysis it installed is left in the view (its number is
% returned; [] when the run failed)
R = struct('name', name, 'params', [], 'analysisName', '', 'analysis', [], 'log', '', ...
           'error', '', 'seconds', NaN);
analysisNum = [];
try
  [G, params] = guiCase(viewNum, ['glmPlot:' name], preset, name);
  R.params = G.output;
  if ~isempty(G.error)
    R.error = ['not run: glmAnalysisGUI failed: ' G.error];
  else
    problem = checkParams(params, 'Subset box', 1, runBox);
    if isempty(problem) && ~(stubActive('saveAnalysis', stubDir) && ...
                             stubActive('mrErrorDlg', stubDir))
      problem = sprintf('saveAnalysis is %s, not the stand-in: glmAnalysis would save', ...
                        which('saveAnalysis'));
    end
    if ~isempty(problem)
      R.error = ['not run: ' problem];
    else
      v = viewGet(viewNum, 'view');
      h = @callGlmAnalysis;
      v2 = []; pOut = []; err = []; %#ok<NASGU>
      t0 = tic;
      R.log = evalc('[v2, pOut, err] = h(v, params);');
      R.seconds = toc(t0);
      clear v2 pOut
      if ~isempty(err)
        R.error = errorText(err);
      else
        v = viewGet(viewNum, 'view');
        n = viewGet(v, 'currentAnalysis');
        if isempty(n) || n < 1
          R.error = 'glmAnalysis installed no analysis';
        else
          analysisNum = n;
          an = viewGet(v, 'analysis', n);
          R.analysisName = an.name;
          scanDims = viewGet(v, 'scanDims', 1);
          R.analysis = sanitize(an, scanDims(1:3), runBox);
          clear an
        end
      end
    end
  end
catch e
  R.error = ['the script failed here: ' errorText(e)];
  analysisNum = [];
end
fprintf('(glmv2_check) F. run %s%s\n', name, errorNote(R.error));

function C = glmPlotCase(viewNum, name, analysisNum, voxel, roiNums, clipMin, actions)
% one glmPlot call on the analysis analysisNum, as mrInterrogator makes it (overlay 1, scan 1,
% the voxel, the ROI structs of roiNums), the r2 overlay's clip(1) set to clipMin first (put
% back after); the figure it made recorded (harvestGlmPlot), then the actions done on its
% controls ('voxelPopup', 'roiPopup', 'scale', 'tseries', 'deconvButtons'), each recorded; the
% figures the case made deleted at the end. Errors are recorded (C.error, the actions'), never
% fatal
global MLR
C = emptyGlmPlotCase;
C.name = name;
C.voxel = voxel;
C.roiNums = roiNums;
before = findall(0, 'Type', 'figure');
oldClip = [];
try
  v = viewSet(viewGet(viewNum, 'view'), 'curAnalysis', analysisNum);
  C.analysisName = viewGet(v, 'analysisName', analysisNum);
  C.analysisType = viewGet(v, 'analysisType', analysisNum);
  oldClip = MLR.views{viewNum}.analyses{analysisNum}.overlays(1).clip;
  if ~isempty(clipMin)
    MLR.views{viewNum}.analyses{analysisNum}.overlays(1).clip(1) = clipMin;
  end
  v = viewGet(viewNum, 'view');
  C.clip = viewGet(v, 'overlayClip', 1);
  rois = cell(1, numel(roiNums));
  names = cell(1, numel(roiNums));
  for r = 1:numel(roiNums)
    rois{r} = viewGet(v, 'roi', roiNums(r));
    names{r} = rois{r}.name;
  end
  C.roiNames = names;
  h = @glmPlot;
  x = voxel(1); y = voxel(2); s = voxel(3); %#ok<NASGU>
  C.log = evalc('h(v, 1, 1, x, y, s, rois)');
catch e
  C.error = errorText(e);
end
figs = setdiff(findall(0, 'Type', 'figure'), before);
C.figureNames = cell(1, numel(figs));
main = [];
for i = 1:numel(figs)
  C.figureNames{i} = get(figs(i), 'Name');
  if strncmp(C.figureNames{i}, 'glmPlot', 7)
    main = figs(i);
  end
end
if ~isempty(main)
  try
    C.main = harvestGlmPlot(main);
  catch e
    C.error = [C.error ' (harvest: ' errorText(e) ')'];
  end
  for a = 1:numel(actions)
    try
      switch actions{a}
        case 'voxelPopup'
          C.actions = [C.actions popupActions(main, 1, 'voxelPopup')];
        case 'roiPopup'
          C.actions = [C.actions popupActions(main, 2, 'roiPopup')];
        case 'scale'
          C.actions = [C.actions scaleActions(main, 'scale')];
        case 'deconvButtons'
          C.actions = [C.actions deconvActions(main)];
        case 'tseries'
          C.tseries = tseriesActions(main);
      end
    catch e
      A = struct;
      A.name = actions{a};
      A.value = [];
      A.error = ['the script failed here: ' errorText(e)];
      A.state = [];
      C.actions{end+1} = A;
    end
  end
end
try
  if ~isempty(oldClip)
    MLR.views{viewNum}.analyses{analysisNum}.overlays(1).clip = oldClip;
  end
catch
end
deleteGlmPlotFigures(setdiff(findall(0, 'Type', 'figure'), before));
fprintf('(glmv2_check)   glmPlot %-18s %i figure(s)%s\n', name, numel(figs), errorNote(C.error));

function C = emptyGlmPlotCase
% every glmPlot case's fields, in one order (so that the cases make a struct array)
C = struct;
C.name = '';
C.analysisName = '';
C.analysisType = '';
C.voxel = [];
C.roiNums = [];
C.roiNames = {};
C.clip = [];
C.log = '';
C.error = '';
C.figureNames = {};
C.main = [];
C.actions = {};
C.tseries = {};

function A = popupActions(fig, which, name)
% the which-th error-bar popup set to each of its entries after the first, then back to the
% first, its callback (makeVisible) called each time as MATLAB calls it
A = {};
pops = creationOrder(findobj(fig, 'Type', 'uicontrol', 'Style', 'popupmenu'));
if numel(pops) < which
  return
end
p = pops(which);
strs = get(p, 'String');
for val = [2:numel(strs) 1]
  set(p, 'Value', val);
  a = struct;
  a.name = name;
  a.value = val;
  a.error = invokeCallback(p);
  a.state = figureState(fig);
  A{end+1} = a; %#ok<AGROW>
end

function A = scaleActions(fig, name)
% the voxel's HDR axes (YLabel 'Scaled HRF') scale edits: max set to '2.5', then min to '-1',
% changeScale called each time
A = {};
ax = [];
axs = creationOrder(findobj(fig, 'Type', 'axes'));
for i = 1:numel(axs)
  yl = get(get(axs(i), 'YLabel'), 'String');
  if iscell(yl) && ~isempty(yl) && strcmp(yl{1}, 'Scaled HRF')
    ax = axs(i);
    break
  end
end
if isempty(ax)
  return
end
edits = creationOrder(findobj(fig, 'Type', 'uicontrol', 'Style', 'edit'));
texts = {'max', '2.5'; 'min', '-1'};
for t = 1:size(texts, 1)
  for i = 1:numel(edits)
    cb = get(edits(i), 'Callback');
    if iscell(cb) && numel(cb) >= 3 && isequal(cb{2}, ax) && strcmp(cb{3}, texts{t, 1})
      set(edits(i), 'String', texts{t, 2});
      a = struct;
      a.name = [name ':' texts{t, 1}];
      a.value = texts{t, 2};
      a.error = invokeCallback(edits(i));
      a.state = figureState(fig);
      A{end+1} = a; %#ok<AGROW>
    end
  end
end

function A = deconvActions(fig)
% 'Show deconvoluted HDR' and 'Hide estimated HDR' (makeVisible), each pressed twice
A = {};
btns = creationOrder(findobj(fig, 'Type', 'uicontrol', 'Style', 'pushbutton'));
for i = 1:numel(btns)
  if any(strcmp(get(btns(i), 'String'), {'Show deconvoluted HDR', 'Hide estimated HDR'}))
    for rep = 1:2
      a = struct;
      a.name = get(btns(i), 'String');
      a.value = rep;
      a.error = invokeCallback(btns(i));
      a.state = figureState(fig);
      A{end+1} = a; %#ok<AGROW>
    end
  end
end

function T = tseriesActions(fig)
% every 'Plot the time series for ...' button pressed (eventRelatedPlotTSeries): the figure it
% opened, then its EV checkboxes (in its uipanel, if the callback made them) and 'Subtract
% unchecked EVs from actual timeseries' set to 0 then 1, plotModelTSeries called each time;
% each time-series figure deleted before the next button
T = {};
btns = creationOrder(findobj(fig, 'Type', 'uicontrol', 'Style', 'pushbutton'));
for i = 1:numel(btns)
  str = get(btns(i), 'String');
  if ~strncmp(str, 'Plot the time series', 20)
    continue
  end
  t = struct;
  t.button = str;
  t.error = '';
  t.figure = [];
  t.actions = {};
  before = findall(0, 'Type', 'figure');
  t.error = invokeCallback(btns(i));
  new = setdiff(findall(0, 'Type', 'figure'), before);
  tsFig = [];
  for k = 1:numel(new)
    if ~isempty(findobj(new(k), 'Type', 'axes'))
      tsFig = new(k);
    end
  end
  if ~isempty(tsFig)
    t.figure = harvestGlmPlot(tsFig);
    panel = findobj(tsFig, 'Type', 'uipanel');
    evChecks = [];
    if ~isempty(panel)
      evChecks = creationOrder(findobj(panel(1), 'Type', 'uicontrol', 'Style', 'checkbox'));
    end
    subtract = creationOrder(findobj(tsFig, '-depth', 1, 'Type', 'uicontrol', ...
                                     'Style', 'checkbox'));
    checks = [evChecks(:); subtract(:)];
    for k = 1:numel(checks)
      for val = [0 1]
        set(checks(k), 'Value', val);
        a = struct;
        a.name = get(checks(k), 'String');
        a.value = val;
        a.error = invokeCallback(checks(k));
        a.lines = lineState(tsFig);
        t.actions{end+1} = a;
      end
    end
  end
  T{end+1} = t; %#ok<AGROW>
  deleteGlmPlotFigures(new);
end

function err = invokeCallback(h)
% a uicontrol's Callback as MATLAB calls it when the control is operated ('' or the error)
err = '';
cb = get(h, 'Callback'); %#ok<NASGU>
try
  evalc(['if iscell(cb), feval(cb{1}, h, [], cb{2:end}); ' ...
         'elseif isa(cb, ''function_handle''), cb(h, []); ' ...
         'elseif ischar(cb) && ~isempty(cb), evalin(''base'', cb); end']);
catch e
  err = errorText(e);
end

function H = harvestGlmPlot(fig)
% what a glmPlot figure holds (header, ref.glmPlot): its name; its axes, uicontrols, legends
% and uipanels in the order they were made (the figure's Children reversed)
H = struct;
H.name = get(fig, 'Name');
H.axes = {};
H.uicontrols = {};
H.legends = {};
H.uipanels = {};
kids = creationOrder(get(fig, 'Children'));
for i = 1:numel(kids)
  k = kids(i);
  switch get(k, 'Type')
    case 'axes'
      H.axes{end+1} = harvestGlmAxes(k);
    case 'uicontrol'
      H.uicontrols{end+1} = harvestGlmControl(k);
    case 'legend'
      L = struct;
      L.string = get(k, 'String');
      L.visible = char(get(k, 'Visible'));
      H.legends{end+1} = L;
    case 'uipanel'
      U = struct;
      U.controls = {};
      pk = creationOrder(get(k, 'Children'));
      for j = 1:numel(pk)
        if strcmp(get(pk(j), 'Type'), 'uicontrol')
          U.controls{end+1} = harvestGlmControl(pk(j));
        end
      end
      H.uipanels{end+1} = U;
  end
end

function A = harvestGlmAxes(ax)
% an axes' title, labels, limits, ticks, colour order and its children in the order made
A = struct;
A.title = get(get(ax, 'Title'), 'String');
A.xlabel = get(get(ax, 'XLabel'), 'String');
A.ylabel = get(get(ax, 'YLabel'), 'String');
A.xlim = get(ax, 'XLim');
A.ylim = get(ax, 'YLim');
A.xtick = get(ax, 'XTick');
A.visible = char(get(ax, 'Visible'));
A.colorOrder = get(ax, 'ColorOrder');
kids = creationOrder(get(ax, 'Children'));
A.children = cell(1, numel(kids));
for j = 1:numel(kids)
  A.children{j} = harvestGlmObject(kids(j));
end

function o = harvestGlmObject(h)
% a graphics object's type, Visible and the data and look properties it has
o = struct;
o.type = get(h, 'Type');
o.visible = char(get(h, 'Visible'));
props = {'XData', 'YData', 'YNegativeDelta', 'YPositiveDelta', 'XEndPoints', 'BarWidth', ...
         'Color', 'FaceColor', 'EdgeColor', 'LineStyle', 'LineWidth', 'Marker', 'MarkerSize', ...
         'MarkerFaceColor', 'MarkerEdgeColor', 'SeriesIndex'};
for p = props
  if isprop(h, p{1})
    val = get(h, p{1});
    if isa(val, 'matlab.lang.OnOffSwitchState') || isstring(val)
      val = char(val);
    end
    o.(p{1}) = val;
  end
end

function c = harvestGlmControl(h)
% a uicontrol's style, String, Value, Visible, Enable, the name of its callback and, for
% changeScale's edits, its 'max' / 'min'
c = struct;
c.style = get(h, 'Style');
c.string = get(h, 'String');
c.value = get(h, 'Value');
c.visible = char(get(h, 'Visible'));
c.enable = char(get(h, 'Enable'));
cb = get(h, 'Callback');
c.callback = '';
c.target = '';
if iscell(cb) && ~isempty(cb) && isa(cb{1}, 'function_handle')
  c.callback = func2str(cb{1});
  if numel(cb) >= 3 && ischar(cb{end})
    c.target = cb{end};
  end
elseif isa(cb, 'function_handle')
  c.callback = func2str(cb);
elseif ischar(cb)
  c.callback = cb;
end

function S = figureState(fig)
% after an action: the Visible of every child of every axes (in the order made), every axes'
% YLim and every pushbutton's String
S = struct;
axs = creationOrder(findobj(fig, 'Type', 'axes'));
S.visible = cell(1, numel(axs));
S.ylim = zeros(numel(axs), 2);
for i = 1:numel(axs)
  kids = creationOrder(get(axs(i), 'Children'));
  vis = false(1, numel(kids));
  for k = 1:numel(kids)
    vis(k) = strcmp(char(get(kids(k), 'Visible')), 'on');
  end
  S.visible{i} = vis;
  S.ylim(i, :) = get(axs(i), 'YLim');
end
btns = creationOrder(findobj(fig, 'Type', 'uicontrol', 'Style', 'pushbutton'));
S.buttons = cell(1, numel(btns));
for i = 1:numel(btns)
  S.buttons{i} = get(btns(i), 'String');
end

function L = lineState(fig)
% the YData of every line of every axes (axes and lines in the order made)
axs = creationOrder(findobj(fig, 'Type', 'axes'));
L = cell(1, numel(axs));
for i = 1:numel(axs)
  kids = creationOrder(findobj(axs(i), '-depth', 1, 'Type', 'line'));
  ys = cell(1, numel(kids));
  for k = 1:numel(kids)
    ys{k} = get(kids(k), 'YData');
  end
  L{i} = ys;
end

function h = creationOrder(h)
% graphics children in the order they were made (MATLAB lists the newest first)
h = flipud(h(:));

function deleteGlmPlotFigures(figs)
% the figures go -- not through closeGraphWin, which would keep their position in mrDEFAULTS
global MLR
for i = 1:numel(figs)
  f = figs(i);
  try
    if isfield(MLR, 'graphFigure') && ~isempty(MLR.graphFigure)
      MLR.graphFigure = MLR.graphFigure(MLR.graphFigure ~= f);
    end
  catch
  end
  try
    if ishghandle(f)
      set(f, 'CloseRequestFcn', 'closereq');
      delete(f);
    end
  catch
  end
end
