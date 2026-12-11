function glmv2plots_check(sessionDir, erSessionDir)
% glmv2plots_check.m
%
%   usage: glmv2plots_check(sessionDir, [erSessionDir])
%  purpose: MATLAB side of the validation of mrpytools' ports of GLM_v2's interrogators
%           (mrTools/mrLoadRet/Plugin/GLM_v2/interrogatorFunctions; plot/glmv2_interrogators.py,
%           roibaseoverlay.py, hdrsinglevalue.py, roiconfidence.py). Each interrogator is called
%           as mrInterrogator calls it -- fn(view, overlayNum, scanNum, x, y, z, roi) -- on a
%           view without a window, and the script records what it prints (evalc) and what its
%           figures hold (every axes: position, title, labels, limits, and each child's type and
%           data), or the error it stops with. Writes <this folder>/reference_glmv2plots.mat for
%           tests/test_glmv2plots_reference.py.
%
%           On the example session (sessionDir): Averages scan 1 with its corAnal in memory, lV1
%           of mrLastView.mat and its volume base 5 (tseries-<date>-<time>):
%           A. roiHistogram (co; lV1 clicked; a click outside the ROIs), findMaxRoi (co, then
%              co and ph), computeTemporalSNR (lV1, masked by co), roiBaseOverlayPlot (co and ph
%              against each other and against the base; then against a two-valued base made
%              from base 5, where MATLAB's meanAndRange is undefined), dummy's formula (dummy
%              itself stops in the debugger);
%           A2. the 0.7 mm anatomy Anatomy/anat01_mr_0050.nii as the base, with vol2mag (eye)
%              and vol2tal set: findMaxRoi with Talairach coordinates, roiBaseOverlayPlot with
%              the overlays interpolated into the base (the interpMethod preference);
%           B. a synthetic event-related analysis (random estimates inside lV1's box of scan
%              voxels, NaN elsewhere; stimvols every 20 volumes) for getOverlayFromGlmAnalysis
%              (average, max, dotProduct, er2beta) and getMaxRoiHrf (an erAnal: MATLAB's error),
%              and a synthetic canonical-HRF GLM analysis (glmAnalStats, hrfDoubleGamma) for
%              getMaxRoiHrf; the analyses' arrays are saved so that the tests rebuild them;
%           C. plotConfidenceIntervals (roisConfidenceInterval's figure) on synthetic arrays, in
%              'Estimate Curves' and 'Estimate Histograms' modes (R2025b: drawPlots stops at
%              plotConfidenceIntervals.m:324 in its first panel, printed as a CreateFcn error);
%           E. roisConfidenceInterval's Deconvolution path ('Single-trial Estimates') on
%              Averages scan 1 and lV1, with an erAnal-like analysis in memory whose preprocess
%              'tr=2' makes the components' times whole seconds (MATLAB's labels fail for a
%              1.5 s TR); getStimvol and plotConfidenceIntervals are stand-ins for this run (the
%              first gives fixed events, the second keeps the arrays and axes it is given). Its
%              GLM paths error before computing (docs/differences.md); R2025b stops this path
%              too, at roisConfidenceInterval.m:250 (getGlmStatistics.m:165 reads
%              d.emptyEVcomponents, which only glmAnalysis sets).
%           N. num2str of integer vectors (negative numbers, powers of ten, NaN, Inf), of other
%              values and of matrices: the text the interrogators print and name with
%              (mlab.num2str); each output kept as its rows.
%           On the event-related session (erSessionDir, optional): D. computeTemporalSNR and
%           computeImageSNR on Raw scans 1 and 2 with the ROI files lMT and rMT_oriActivation.
%
%           A figure's Visible properties are kept as text (char): R2025b returns
%           matlab.lang.OnOffSwitchState objects, which a MAT file holds as opaque MCOS values
%           (files made before 2026-11-29 have them, and the Python tests cannot read them).
%
%           The dialogs these interrogators open (selectInList, mrParamsDialog) are answered by
%           temporary stand-ins, written to a folder of tempname and on the path for the run
%           only (section E adds getStimvol and plotConfidenceIntervals there for its run). Read-only: no mrLoadRet window, nothing saved (analyses, ROIs and bases are put
%           in the view in memory with viewSet; getOverlayFromGlmAnalysis installs its overlays
%           in memory, as MATLAB does), every figure deleted at the end. Run it with mrLoadRet
%           not running. ref.meta (referenceMeta.m) records the MATLAB version, the mrTools
%           commit, the date and the arguments.
%
%   example (the example session's folder, and the 7T event-related session's):
%     addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
%     glmv2plots_check('<example session>', '<7T event-related session>')

if nargin < 1, help glmv2plots_check; return; end
if nargin < 2, erSessionDir = ''; end
metaArgs = {sessionDir, erSessionDir};
sessionDir = expandHome(sessionDir);
erSessionDir = expandHome(erSessionDir);
thisDir = fileparts(mfilename('fullpath'));
origDir = pwd;
oldFigs = findall(0, 'Type', 'figure');

global MLR GLMV2PLOTS_ANSWERS GLMV2PLOTS_STIMVOL GLMV2PLOTS_CI
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(glmv2plots_check) Please quit mrLoadRet first (mrQuit), then run glmv2plots_check again.');
end
if exist('roiHistogram', 'file') ~= 2
  error(['(glmv2plots_check) GLM_v2''s interrogators (mrTools/mrLoadRet/Plugin/GLM_v2/' ...
         'interrogatorFunctions) are not on the MATLAB path: addpath(genpath(''~/proj/mrTools'')).']);
end
% the stand-ins for the dialogs, first on the path for this run only
stubDir = makeStubs;
cleanupObj = onCleanup(@() cleanUp(origDir, oldFigs, stubDir)); %#ok<NASGU>
GLMV2PLOTS_ANSWERS = {};

ref = struct;
ref.meta = referenceMeta(mfilename, metaArgs);
ref.matlabVersion = version;
ref.date = datestr(now);
ref.sessionDir = sessionDir;
ref.prefs = struct;
prefNames = {'interpMethod', 'defaultPrecision', 'graphWindow', 'overlayRangeBehaviour'};
for i = 1:length(prefNames)
  ref.prefs.(prefNames{i}) = mrGetPref(prefNames{i});
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the view: Averages scan 1, its corAnal, lV1, base 5
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
v = openSession(sessionDir);
viewNum = viewGet(v, 'viewNum');
lv = load(fullfile(sessionDir, 'mrLastView.mat'), 'view');
v = viewSet(v, 'curGroup', viewGet(v, 'groupNum', 'Averages'));
v = viewSet(v, 'curScan', 1);
v = loadAnalysis(v, 'corAnal/corAnal.mat');                  % (in memory only)
v = viewSet(v, 'curOverlay', 1);
v = viewSet(v, 'newROI', lv.view.ROIs(1));
v = viewSet(v, 'currentROI', 1);
v = viewSet(v, 'showROIs', 'all');
v = viewSet(v, 'newBase', lv.view.baseVolumes(5));
baseNum = viewGet(v, 'currentBase');
clear lv
ref.baseName = viewGet(v, 'baseName', baseNum);
ref.roiName = viewGet(v, 'roiName', 1);
ref.overlayNames = viewGet(v, 'overlayNames');
ref.roiScanCoords = getROICoordinates(v, 1, 1);
c = ref.roiScanCoords;
ref.box = [min(c, [], 2) max(c, [], 2)];                     % lV1's box of scan voxels
click = round(mean(c, 2))';                                  % a voxel inside it ...
inRoi = ismember(c', click, 'rows');
if ~any(inRoi), click = c(:, 1)'; end                        % ... and in lV1
ref.click = click;
roi = {viewGet(v, 'roi', 1)};

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% A. the interrogators on the stored data
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
A = struct;
A.roiHistogram = runCase(@() roiHistogram(v, 1, 1, click(1), click(2), click(3), roi));
A.roiHistogramOutside = runCase(@() roiHistogram(v, 1, 1, 1, 1, 1, {}));
A.findMaxRoi = runCase(@() findMaxRoi(v, 1, 1, click(1), click(2), click(3), roi));
A.findMaxRoiTwo = runCase(@() findMaxRoi(v, [1 3], 1, click(1), click(2), click(3), roi));
GLMV2PLOTS_ANSWERS = {1};                                    % the ROI list: lV1
A.computeTemporalSNR = runCase(@() computeTemporalSNR(v, 1, 1, click(1), click(2), click(3), roi));
A.roiBaseOverlayPlot = runCase(@() roiBaseOverlayPlot(v, [1 3], 1, click(1), click(2), click(3), roi));
% a two-valued base: base 5 above its median
b = viewGet(v, 'base', baseNum);
b.name = 'veinsFromBase5';
b.data = double(b.data > median(b.data(:)));
b.clip = [0 1];
b.range = [0 1];
v = viewSet(v, 'newBase', b);
A.veinBase = viewGet(v, 'baseName');
A.roiBaseOverlayPlotBox = runCase(@() roiBaseOverlayPlot(v, 1, 1, click(1), click(2), click(3), roi));
v = viewSet(v, 'curBase', baseNum);
% dummy (stops in the debugger: its formula, dummy.m:20)
overlay = viewGet(v, 'overlay', 1);
A.dummyFraction = length(find(overlay.data{1} < .05)) / length(find(~isnan(overlay.data{1})));
A.dummyName = viewGet(v, 'analysisName');
ref.A = A;
fprintf('(glmv2plots_check) A done\n');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% A2. the 0.7 mm anatomy as the base: interpolated overlays, Talairach coordinates
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
A2 = struct;
v = loadAnat(v, 'anat01_mr_0050.nii', fullfile(sessionDir, 'Anatomy'));
anatNum = viewGet(v, 'currentBase');
A2.baseName = viewGet(v, 'baseName', anatNum);
A2.vol2tal = [1 0 0 -20; 0 0.9 0.1 15; 0 0 1.1 -7; 0 0 0 1];
v = viewSet(v, 'baseVol2mag', eye(4), anatNum);
v = viewSet(v, 'baseVol2tal', A2.vol2tal, anatNum);
A2.base2tal = viewGet(v, 'base2tal', anatNum);
A2.base2scan = viewGet(v, 'base2scan', 1, [], anatNum);
A2.findMaxRoi = runCase(@() findMaxRoi(v, [1 3], 1, click(1), click(2), click(3), roi));
A2.roiBaseOverlayPlot = runCase(@() roiBaseOverlayPlot(v, [1 3], 1, click(1), click(2), click(3), roi));
v = viewSet(v, 'deleteBase', anatNum);                       % (183 MB)
v = viewSet(v, 'curBase', baseNum);
ref.A2 = A2;
fprintf('(glmv2plots_check) A2 done\n');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% B. synthetic analyses: getOverlayFromGlmAnalysis and getMaxRoiHrf
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
B = struct;
dims = viewGet(v, 'scanDims', 1);
nFrames = viewGet(v, 'nFrames', 1);
bx = ref.box;
nb = (bx(:, 2) - bx(:, 1) + 1)';
rng(1, 'twister');
% an event-related analysis: 2 conditions, 3 samples
B.erBoxEhdr = randn([nb 2 3]);
B.erBoxEhdr(1, 1, 1, :, :) = NaN;                            % one voxel of the box without values
B.stimvol = {5:20:nFrames, 15:20:nFrames};
B.stimNames = {'a', 'b'};
B.tr = viewGet(v, 'framePeriod', 1);
B.nFrames = nFrames;
ehdr = NaN([dims 2 3]);
ehdr(bx(1, 1):bx(1, 2), bx(2, 1):bx(2, 2), bx(3, 1):bx(3, 2), :, :) = B.erBoxEhdr;
d = struct('ehdr', ehdr, 'stimvol', {B.stimvol}, 'stimNames', {B.stimNames}, ...
           'scm', zeros(nFrames, 6), 'nhdr', 2, 'hdrlen', 3, 'tr', B.tr);
clear ehdr
er = makeAnalysis(v, 'glmv2plotsEr', 'erAnal', d, struct('applyFiltering', 0, 'groupName', 'Averages'));
v = viewSet(v, 'newAnalysis', er);
clear er d
cases = {'average', '1:3'; 'max', '2:3'; 'dotProduct', '1:3'; 'er2beta', '1:3'};
B.overlayCases = cases;
for k = 1:size(cases, 1)
  GLMV2PLOTS_ANSWERS = {struct('valueType', cases{k, 1}, 'sampleRange', cases{k, 2})};
  out = runCase(@() getOverlayFromGlmAnalysis(v, 1, 1, click(1), click(2), click(3), roi));
  v = viewGet(viewNum, 'view');
  out.overlays = struct('name', {}, 'boxData', {}, 'range', {}, 'clip', {}, 'type', {});
  for o = 1:viewGet(v, 'numberOfOverlays')
    ov = viewGet(v, 'overlay', o);
    if strncmp(ov.name, [cases{k, 1} '('], length(cases{k, 1}) + 1)
      data = ov.data{1};
      out.overlays(end + 1) = struct('name', ov.name, ...
        'boxData', double(data(bx(1, 1):bx(1, 2), bx(2, 1):bx(2, 2), bx(3, 1):bx(3, 2))), ...
        'range', ov.range, 'clip', ov.clip, 'type', ov.type);
    end
  end
  B.(['hdrSingleValue_' cases{k, 1}]) = out;
  fprintf('(glmv2plots_check) getOverlayFromGlmAnalysis %s done\n', cases{k, 1});
end
B.getMaxRoiHrfErAnal = runCase(@() getMaxRoiHrf(v, 1, 1, click(1), click(2), click(3), roi));
% a canonical-HRF GLM analysis: 2 conditions, 1 component
B.glmBoxEhdr = randn([nb 2 1]);
ehdr = NaN([dims 2 1]);
ehdr(bx(1, 1):bx(1, 2), bx(2, 1):bx(2, 2), bx(3, 1):bx(3, 2), :, :) = B.glmBoxEhdr;
B.glmHrfParams = struct('description', 'Double Gamma Function', 'x', 6, 'y', 16, 'z', 6, ...
                        'includeDerivative', 0);
d = struct('ehdr', ehdr, 'stimvol', {B.stimvol}, 'stimNames', {B.stimNames}, 'tr', B.tr);
clear ehdr
glm = makeAnalysis(v, 'glmv2plotsGlm', 'glmAnalStats', d, ...
                   struct('hrfModel', 'hrfDoubleGamma', 'hrfParams', B.glmHrfParams, ...
                          'groupName', 'Averages'));
v = viewSet(v, 'newAnalysis', glm);
clear glm d
B.getMaxRoiHrf = runCase(@() getMaxRoiHrf(v, 1, 1, click(1), click(2), click(3), roi));
ref.B = B;
fprintf('(glmv2plots_check) B done\n');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% C. plotConfidenceIntervals on synthetic arrays
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
C = struct;
rng(2, 'twister');
sz = [3 2 4 2];                                              % types x components x runs x ROIs
C.actualValue = randn(sz);
C.bootstrapMean = C.actualValue + 0.1 * randn(sz);
C.lowerErrorBar = 0.2 + 0.1 * rand(sz);
C.upperErrorBar = 0.2 + 0.1 * rand(sz);
C.axesNames = {'Beta Estimates', 'TRs', 'Runs', 'ROIs'};
C.axesValues = {1:3, [0.75 2.25], [2 4 6 8], 1:2};
C.axesUnits = {'Beta Estimates', 'Time (sec)', 'events', 'ROIs'};
C.axesLabels = {{'1: a', '2: b', '3: c'}, {'Component 0.75', 'Component 2.25'}, ...
                {'2 events', '4 events', '6 events', '8 events'}, ...
                {{'r1', '(10 voxels)'}, {'r2', '(20 voxels)'}}};
modes = {'Estimate Curves', 'Estimate Histograms'};
for k = 1:length(modes)
  % (drawPlots runs in the Redraw button's CreateFcn: an error there is only printed, as a
  % warning -- evalc keeps the text)
  out = struct('error', '', 'text', '', 'axes', {{}});
  try
    fig = figure('Visible', 'off');
    plotMode = modes{k};
    out.text = evalc(['plotConfidenceIntervals(C.actualValue, C.bootstrapMean, ' ...
                      'C.lowerErrorBar, C.upperErrorBar, [], C.axesNames, C.axesValues, ' ...
                      'C.axesUnits, C.axesLabels, fig, plotMode)']);
    out.axes = harvestFigure(fig);
  catch err
    out.error = err.message;
  end
  C.(strrep(modes{k}, ' ', '')) = out;
end
ref.C = C;
fprintf('(glmv2plots_check) C done\n');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% E. roisConfidenceInterval, Deconvolution, on Averages scan 1 and lV1
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
E = struct;
E.stimvol = {[3 15 27 39 51 63], [9 21 33 45 57 69]};       % two event types, 6 events each
E.stimNames = {'A', 'B'};
GLMV2PLOTS_STIMVOL = E;
GLMV2PLOTS_CI = struct;
writeFile(fullfile(stubDir, 'getStimvol.m'), { ...
  'function [d, stimvol, idealStimvol] = getStimvol(d, varargin)', ...
  '% glmv2plots_check''s stand-in (section E): fixed events', ...
  'global GLMV2PLOTS_STIMVOL', ...
  'd.stimvol = GLMV2PLOTS_STIMVOL.stimvol;', ...
  'd.stimNames = GLMV2PLOTS_STIMVOL.stimNames;', ...
  'd.stimDurations = cellfun(@(x) ones(size(x)), d.stimvol, ''UniformOutput'', false);', ...
  'stimvol = d.stimvol;', ...
  'idealStimvol = d.stimvol;'});
writeFile(fullfile(stubDir, 'plotConfidenceIntervals.m'), { ...
  'function plotConfidenceIntervals(varargin)', ...
  '% glmv2plots_check''s stand-in (section E): keeps what it is given', ...
  'global GLMV2PLOTS_CI', ...
  'names = {''actualValue'', ''bootstrapMean'', ''lowerErrorBar'', ''upperErrorBar'', ...', ...
  '         ''statisticalThreshold'', ''axesNames'', ''axesValues'', ''axesUnits'', ''axesLabels'', ...', ...
  '         ''fig'', ''plotMode''};', ...
  'for i = 1:min(nargin, length(names)), GLMV2PLOTS_CI.(names{i}) = varargin{i}; end', ...
  'if nargin >= 10 && ~isempty(varargin{10})', ...
  '  GLMV2PLOTS_CI.text = get(findobj(varargin{10}, ''Style'', ''text''), ''String'');', ...
  '  GLMV2PLOTS_CI.figureName = get(varargin{10}, ''Name'');', ...
  'end', ...
  'GLMV2PLOTS_CI.fig = [];'});
rehash path;
scanParams = struct('hdrlen', 3, 'preprocess', 'tr=2', 'description', 'glmv2plots_check CI');
E.analysisParams = struct('groupName', 'Averages', 'applyFiltering', 0, 'scanNum', 1, ...
                          'scanParams', {{scanParams}}, ...
                          'tseriesFile', {{viewGet(v, 'tseriesFile', 1)}}, 'inplaceConcat', 0);
ci = makeAnalysis(v, 'glmv2plotsCI', 'erAnal', struct('ehdr', []), E.analysisParams);
v = viewSet(v, 'newAnalysis', ci);
clear ci
E.bootstrapParams = struct('analysisType', 'Deconvolution', ...
  'analysisParams', 'From current Analysis', 'bootstrapType', 'Single-trial Estimates', ...
  'roiAveraging', 'beforeFittingGLM', 'maxNCombinations', Inf, 'totalNRand', 1000, ...
  'confidenceLevel', 0.95, 'whichROIs', 'Loaded ROIs');
% the answers: 'Bootstrap parameters', then eventRelatedGUI's display of the analysis' params
GLMV2PLOTS_ANSWERS = {E.bootstrapParams, struct('analyzedScans', 1)};
E.run = runCase(@() roisConfidenceInterval(v, 1, 1, click(1), click(2), click(3), roi));
E.ci = GLMV2PLOTS_CI;
delete(fullfile(stubDir, 'getStimvol.m'));
delete(fullfile(stubDir, 'plotConfidenceIntervals.m'));
rehash path;
v = viewGet(viewNum, 'view');
ref.E = E;
fprintf('(glmv2plots_check) E done\n');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% N. num2str, which writes the numbers of the interrogators' printouts and names (mlab.num2str):
%    integer vectors with negative numbers, powers of ten, NaN and Inf; other values; matrices
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
N = struct;
N.inputs = {[-24 -121 -77], [1 -1], [1 0 -1], [-5 10], [-20 -85 3], 1:10, [100 5], [0 0 0], ...
            [1 NaN 3], [NaN NaN], [1 Inf -Inf], [-Inf 5], ...
            [0.5 0.25], [1.5 2], [0.5 0.5 -1], [pi 1e-7], [1.5 NaN -Inf], [0.123456789 NaN], ...
            [1e15/3 1], [0.5 -0.25 100.125], ...
            [1 2; -3 40], [1; 2], [0.5 1; 2 0.25], ...
            -0, 1e20, -2.5, 1e-5, 123456.789, NaN, -Inf, pi, eps, 1/3, ...
            2^53, 2^53+2, 12345678901234567, 1e16, 999999999999999, ...
            [1e20 1], [1e16 1], [2^53 1], [1e15 2], [123456789012 1], ...
            [1.5 Inf], [Inf 2.5], [-0.5 NaN 2], [0 0.5], [1e-20 1]};
N.outputs = cell(size(N.inputs));
for k = 1:numel(N.inputs)
  s = num2str(N.inputs{k});
  N.outputs{k} = num2cell(s, 2)';                            % its rows as they are (untrimmed)
end
ref.N = N;
fprintf('(glmv2plots_check) N done\n');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% D. the event-related session: temporal and image SNR
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
D = struct;
if ~isempty(erSessionDir)
  deleteView(v);
  v = openSession(erSessionDir);
  v = viewSet(v, 'curGroup', viewGet(v, 'groupNum', 'Raw'));
  v = viewSet(v, 'curScan', 1);
  v = loadROI(v, {'lMT', 'rMT_oriActivation'});
  D.erSessionDir = erSessionDir;
  D.roiNames = viewGet(v, 'roiNames');
  GLMV2PLOTS_ANSWERS = {[1 2], [1 2]};                       % the ROIs, the scans
  D.computeTemporalSNR = runCase(@() computeTemporalSNR(v, [], 1, 1, 1, 1, {}));
  GLMV2PLOTS_ANSWERS = {2, 1, [1 2]};                         % white, grey, the scans
  D.computeImageSNR = runCase(@() computeImageSNR(v, [], 1, 1, 1, 1, {}));
  fprintf('(glmv2plots_check) D done\n');
end
ref.D = D;
deleteView(v);
clear global MLR

outFile = fullfile(thisDir, 'reference_glmv2plots.mat');
save(outFile, 'ref', '-v7');
fprintf('(glmv2plots_check) wrote %s. Now run pytest tests/test_glmv2plots_reference.py in ~/proj/mrPyTools.\n', outFile);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% helpers
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function out = runCase(fn)
% run one interrogator call: what it prints, the figures it opens (harvested, then deleted),
% the error it stops with, the dialog answers it left unused
global GLMV2PLOTS_ANSWERS
out = struct('text', '', 'error', '', 'figures', {{}}, 'figureNames', {{}}, 'unusedAnswers', 0);
before = findall(0, 'Type', 'figure');
try
  out.text = evalc('fn()');
catch err
  out.error = err.message;
  out.errorId = err.identifier;
end
out.unusedAnswers = length(GLMV2PLOTS_ANSWERS);
GLMV2PLOTS_ANSWERS = {};
figs = setdiff(findall(0, 'Type', 'figure'), before);
for i = 1:length(figs)
  out.figures{end + 1} = harvestFigure(figs(i));
  out.figureNames{end + 1} = get(figs(i), 'Name');
  closeFigure(figs(i));
end

function axesList = harvestFigure(fig)
% every axes of the figure, top left first: position, title, labels, limits, ticks, visibility,
% and each child's type, visibility and data
axesList = {};
ax = findobj(fig, 'Type', 'axes');
pos = zeros(length(ax), 4);
for i = 1:length(ax), pos(i, :) = get(ax(i), 'Position'); end
[~, order] = sortrows([-round(pos(:, 2) * 1000), round(pos(:, 1) * 1000)]);
for i = order'
  a = ax(i);
  s = struct;
  s.position = get(a, 'Position');
  s.visible = char(get(a, 'Visible'));        % (R2025b returns an OnOffSwitchState object)
  s.title = get(get(a, 'Title'), 'String');
  s.xlabel = get(get(a, 'XLabel'), 'String');
  s.ylabel = get(get(a, 'YLabel'), 'String');
  s.xlim = get(a, 'XLim');
  s.ylim = get(a, 'YLim');
  s.xtick = get(a, 'XTick');
  s.xticklabel = get(a, 'XTickLabel');
  ch = get(a, 'Children');
  s.children = {};
  for j = length(ch):-1:1                                    % in the order they were drawn
    h = ch(j);
    t = struct('type', get(h, 'Type'), 'visible', char(get(h, 'Visible')));
    for p = {'XData', 'YData', 'LData', 'UData', 'XEndPoints', 'YEndPoints', 'BarWidth', ...
             'Color', 'FaceColor', 'LineStyle', 'Marker', 'DisplayName', 'SizeData'}
      if isprop(h, p{1})
        t.(p{1}) = get(h, p{1});
      end
    end
    s.children{end + 1} = t;
  end
  axesList{end + 1} = s;
end

function an = makeAnalysis(v, name, type, d, params)
% an analysis struct in mrLoadRet's layout around d, for scan 1 of the current group (an overlay
% 'r2' of zeros, so that isanalysis accepts it)
groupName = viewGet(v, 'groupName');
nScans = viewGet(v, 'nScans');
dims = viewGet(v, 'scanDims', 1);
data = cell(1, nScans);
data{1} = zeros(dims);
ov = struct('name', 'r2', 'groupName', groupName, 'function', 'glmv2plots_check', ...
            'reconcileFunction', 'defaultReconcileParams', 'mergeFunction', 'defaultMergeParams', ...
            'data', {data}, 'params', struct, 'range', [0 1], 'clip', [0 1], 'date', datestr(now));
[~, ov] = isoverlay(ov);
dc = cell(1, nScans);
dc{1} = d;
an = struct('name', name, 'type', type, 'groupName', groupName, 'function', 'glmv2plots_check', ...
            'reconcileFunction', 'defaultReconcileParams', 'mergeFunction', 'defaultMergeParams', ...
            'guiFunction', 'glmv2plots_check', 'params', params, 'overlays', ov, 'curOverlay', 1, ...
            'date', datestr(now));
an.d = dc;
[tf, an] = isanalysis(an);
if ~tf, error('(glmv2plots_check) could not make the analysis %s', name); end

function stubDir = makeStubs
% selectInList and mrParamsDialog that return the next answer of GLMV2PLOTS_ANSWERS (and error
% when there is none: an unexpected dialog)
stubDir = tempname;
mkdir(stubDir);
writeFile(fullfile(stubDir, 'selectInList.m'), { ...
  'function [numberList, names] = selectInList(varargin)', ...
  '% glmv2plots_check''s stand-in: the next prepared answer', ...
  'global GLMV2PLOTS_ANSWERS', ...
  'if isempty(GLMV2PLOTS_ANSWERS), error(''(glmv2plots_check) unexpected selectInList''); end', ...
  'numberList = GLMV2PLOTS_ANSWERS{1};', ...
  'GLMV2PLOTS_ANSWERS(1) = [];', ...
  'names = {};'});
writeFile(fullfile(stubDir, 'mrParamsDialog.m'), { ...
  'function [params, paramsInfo] = mrParamsDialog(paramsInfo, varargin)', ...
  '% glmv2plots_check''s stand-in: the next prepared answer', ...
  'global GLMV2PLOTS_ANSWERS', ...
  'if isempty(GLMV2PLOTS_ANSWERS), error(''(glmv2plots_check) unexpected mrParamsDialog''); end', ...
  'params = GLMV2PLOTS_ANSWERS{1};', ...
  'GLMV2PLOTS_ANSWERS(1) = [];'});
addpath(stubDir);
rehash path;

function writeFile(path, lines)
fid = fopen(path, 'w');
fprintf(fid, '%s\n', lines{:});
fclose(fid);

function v = openSession(sessionDir)
% a view on the session, without a window (as scripts use mrTools)
cd(sessionDir);
clear global MLR
global MLR %#ok<NUSED>
v = newView;
if isempty(v), error('(glmv2plots_check) could not open a view on %s', sessionDir); end

function closeFigure(fig)
% the figure goes (not with closeGraphWin, which saves its position in ~/.mrDefaults.mat)
global MLR
try
  if isfield(MLR, 'graphFigure') && ~isempty(MLR.graphFigure)
    MLR.graphFigure = MLR.graphFigure(MLR.graphFigure ~= fig);
  end
catch
end
try
  if ~isempty(fig) && ishandle(fig), delete(fig); end
catch
end

function cleanUp(origDir, oldFigs, stubDir)
cd(origDir);
try
  rmpath(stubDir);
  rmdir(stubDir, 's');
catch
end
rehash path;
figs = setdiff(findall(0, 'Type', 'figure'), oldFigs);
for i = 1:length(figs), closeFigure(figs(i)); end

function p = expandHome(p)
if ~isempty(p) && p(1) == '~'
  p = fullfile(getenv('HOME'), p(2:end));
end
