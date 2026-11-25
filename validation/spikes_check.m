function spikes_check(erSessionDir, sessionDir)
% spikes_check.m
%
%   usage: spikes_check(erSessionDir, [sessionDir])
%  purpose: MATLAB side of the validation of mrpytools' Plots > Spike detection and Plots >
%           Display EPI Images. Writes <this folder>/reference_spikes.mat for
%           tests/test_spikes_reference.py:
%           - calcSpikeInfo (the local function of mlrSpikeDetector.m, copied at run time from
%             the mrTools checkout on the path into a temporary folder and called there --
%             mlrSpikeDetector itself would call viewSet and saveSession, i.e. write into the
%             session) on the event-related 7T session: Raw scan 1 with criterion 4 (mean and
%             std; and median and iqr), and Raw scan 2 with
%             6 junk frames and 150 frames set in memory (MLR.groups(g).scanParams, never saved)
%             with criterion 5; with sessionDir also Averages scan 1 of the retinotopy session,
%             criterion 6 (MATLAB holds that scan as 2.4 GB of doubles);
%           - the figure mlrSpikeDetector draws for the first and the junk-frame spikeInfo
%             (viewSet 'spikeInfo' in memory, then mlrSpikeDetector(v,scan,group) without the
%             dialog): the figure's name, the cursor and criterion it keeps (guidata), the image,
%             FFT and spike-matrix CData, titles and limits, the boxes and the time series;
%           - mlrDisplayEPI's composed image (CData) and title for a volume made here (stored in
%             the file) and for Raw scan 1 of the 7T session: one slice and frame, all slices,
%             all frames, all scans, slice and frame beyond the scan -- drawn by calling the
%             dialog's own callback (gParams.callback) with those params.
%
%           Read-only: nothing is saved (no saveSession; viewSet and the scanParams change only
%           MLR in memory) and every figure and dialog is deleted directly, without the close
%           functions that remember figure positions in ~/.mrDefaults.mat. Run it with
%           mrLoadRet not running. ref.meta (referenceMeta.m) records the MATLAB version, the
%           mrTools commit, the date and the arguments for validation/reference_manifest.json.
%
%   example:
%     addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
%     spikes_check('~/dataLocal/CB_data/CBPatient4_7T_20240228_scan3/CBPatient4_20240228_scan3', ...
%                  '~/data/s001720171026')

if nargin < 1, help spikes_check; return; end
if nargin < 2, sessionDir = ''; end
% calcSpikeInfo and spikePlotImage call nanmean, which comes with the Statistics and Machine
% Learning Toolbox (mrTools has no nanmean.m): stop now, not half-way. (iqr and prctile, for the
% median case, are part of MATLAB itself since R2022a.)
if exist('nanmean', 'file') == 0 && exist('nanmean', 'builtin') == 0
  error(['(spikes_check) nanmean is not on the MATLAB path: mlrSpikeDetector needs it ' ...
         '(Statistics and Machine Learning Toolbox). Install the toolbox, or put a nanmean.m ' ...
         'on the path, then run spikes_check again.']);
end
metaArgs = {erSessionDir, sessionDir};
erSessionDir = expandHome(erSessionDir);
sessionDir = expandHome(sessionDir);
thisDir = fileparts(mfilename('fullpath'));
origDir = pwd;
cleanupDir = onCleanup(@() cd(origDir));

global MLR
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(spikes_check) Please quit mrLoadRet first (mrQuit), then run spikes_check again.');
end

existingFigures = findobj(0, 'type', 'figure');      % (left alone at the end of each part)
ref = struct;
if exist('referenceMeta', 'file') == 2
  ref.meta = referenceMeta(mfilename, metaArgs);
end
ref.matlabVersion = version;
ref.date = datestr(now);
ref.erSessionDir = erSessionDir;
ref.sessionDir = sessionDir;
ref.prefs.defaultPrecision = mrGetPref('defaultPrecision');   % loadTSeries' precision
ref.prefs.interpMethod = mrGetPref('interpMethod');
ref.prefs.graphWindow = mrGetPref('graphWindow');

% calcSpikeInfo, copied out of mlrSpikeDetector.m into a temporary folder
tmpDir = tempname;
mkdir(tmpDir);
cleanupTmp = onCleanup(@() removeTmp(tmpDir));
ref.calcSpikeInfoSource = extractCalcSpikeInfo(tmpDir);
addpath(tmpDir);

%% ------------------------------------------------------------------ calcSpikeInfo, 7T session
v = openSession(erSessionDir);
g = viewGet(v, 'groupNum', 'Raw');
ref.group = g;
cases = {};
cases{end+1} = struct('name', 'raw1', 'scan', 1, 'criterion', 4, 'useMedian', 0, 'junk', [], 'nFrames', []);
cases{end+1} = struct('name', 'raw1median', 'scan', 1, 'criterion', 4, 'useMedian', 1, 'junk', [], 'nFrames', []);
cases{end+1} = struct('name', 'raw2junk', 'scan', 2, 'criterion', 5, 'useMedian', 0, 'junk', 6, 'nFrames', 150);
ref.spikes = {};
for k = 1:length(cases)
  c = cases{k};
  if ~isempty(c.junk)
    setScanFrames(g, c.scan, c.junk, c.nFrames);              % (in memory only)
  end
  params = struct('criterion', c.criterion, 'useMedian', c.useMedian);
  s = c;
  s.group = g;
  s.junkFrames = viewGet(v, 'junkFrames', c.scan, g);
  s.nFramesUsed = viewGet(v, 'nFrames', c.scan, g);
  s.info = calcSpikeInfo(v, c.scan, g, params);
  ref.spikes{end+1} = s;
  fprintf('(spikes_check) %s: %i spikes\n', c.name, s.info.n);
end

%% ----------------------------------------------------------------- the spike detector figure
ref.figures = {};
for k = [1 length(cases)]
  c = ref.spikes{k};
  f = struct('name', c.name, 'scan', c.scan);
  try
    v = viewSet(v, 'spikeInfo', c.info, c.scan, g);            % (in memory only)
    mlrSpikeDetector(v, c.scan, g);
    h = findobj(0, 'type', 'figure', '-regexp', 'Name', '^Spike Detector');
    h = h(1);
    gData = guidata(h);
    f.figureName = get(h, 'Name');
    si = gData.spikeInfo;
    for fn = {'currentSpike', 'currentFrame', 'currentSlice', 'currentCriterion', 'currentSpikeNumber'}
      if isfield(si, fn{1}), f.(fn{1}) = si.(fn{1}); else, f.(fn{1}) = []; end
    end
    f.image = axesImage(gData.hImagePlot);
    f.fft = axesImage(gData.hFftPlot);
    f.matrix = axesImage(gData.hSpikeMatrix);
    f.matrix.clim = get(gData.hSpikeMatrix, 'CLim');
    f.matrix.ydir = get(gData.hSpikeMatrix, 'YDir');
    f.matrix.greenBoxes = boxCentres(gData.hSpikeMatrix, [0 1 0]);
    f.matrix.cursorBox = boxCentres(gData.hSpikeMatrix, [1 0 1]);
    f.fft.greenBoxes = boxCentres(gData.hFftPlot, [0 1 0]);
    ts = struct;
    ts.title = get(get(gData.hTseriesAxis, 'Title'), 'String');
    ts.xlim = get(gData.hTseriesAxis, 'XLim');
    ts.ylim = get(gData.hTseriesAxis, 'YLim');
    lns = findobj(gData.hTseriesAxis, 'type', 'line');
    ts.nLines = length(lns);
    ts.thickY = [];
    ts.cursorX = [];
    for j = 1:length(lns)
      if get(lns(j), 'LineWidth') == 2, ts.thickY = get(lns(j), 'YData'); end
      if isequal(get(lns(j), 'Color'), [0 0 0]) && numel(get(lns(j), 'XData')) == 2
        ts.cursorX = get(lns(j), 'XData');
      end
    end
    f.tseries = ts;
    f.error = '';
  catch err
    f.error = err.message;
    fprintf('(spikes_check) the figure of %s failed: %s\n', c.name, err.message);
  end
  deleteFigures(existingFigures);
  ref.figures{end+1} = f;
end

%% --------------------------------------------------- mlrDisplayEPI: a volume made here
[x, y, z, t] = ndgrid(1:12, 1:10, 1:4, 1:6);
vol = mod(37 * x + 11 * y .^ 2 + 5 * z .* t + 3 * t, 997);   % integers: many on hist's bin edges
vol(1, 1, :, :) = NaN;
vol(4, 5, 3, 2) = 20000;                                      % outliers the clipping removes
vol(6, 6, 2, 4) = -5000;
e = struct;
e.volume = vol;
e.cases = {};
try
  mlrDisplayEPI(vol);
  e.cases{end+1} = epiCase('initial', [], epiFigure);
  P = {struct('scanNum', 1, 'sliceNum', 3, 'displayAllSlices', 0, 'frameNum', 4, 'displayAllFrames', 0), ...
       struct('scanNum', 1, 'sliceNum', 3, 'displayAllSlices', 1, 'frameNum', 2, 'displayAllFrames', 0), ...
       struct('scanNum', 1, 'sliceNum', 2, 'displayAllSlices', 0, 'frameNum', 2, 'displayAllFrames', 1), ...
       struct('scanNum', 1, 'sliceNum', 9, 'displayAllSlices', 0, 'frameNum', 99, 'displayAllFrames', 0)};
  for k = 1:length(P)
    feval(dialogCallback, P{k});              % mlrDisplayEPICallback, as an edit calls it
    e.cases{end+1} = epiCase(sprintf('volume%i', k), P{k}, epiFigure);
  end
  e.error = '';
catch err
  e.error = err.message;
  fprintf('(spikes_check) mlrDisplayEPI(volume) failed: %s\n', err.message);
end
deleteFigures(existingFigures);
ref.epiVolume = e;

%% ------------------------------------------------ mlrDisplayEPI: Raw scans of the 7T session
e = struct;
e.cases = {};
try
  v = viewSet(v, 'curGroup', g);
  setScanFrames(g, 2, 0, 168);                                % (as on disk again)
  mlrDisplayEPI(v);
  base = struct('scanNum', 1, 'sliceNum', 26, 'displayAllScans', 0, 'displayAllSlices', 0, ...
                'frameNum', 1, 'displayAllFrames', 0);
  P = {base, setfield(setfield(base, 'displayAllSlices', 1), 'frameNum', 100), ...
       setfield(setfield(base, 'displayAllScans', 1), 'frameNum', 50), ...
       setfield(setfield(base, 'displayAllFrames', 1), 'sliceNum', 30)};
  for k = 1:length(P)
    feval(dialogCallback, P{k});
    e.cases{end+1} = epiCase(sprintf('view%i', k), P{k}, epiFigure);
  end
  e.error = '';
catch err
  e.error = err.message;
  fprintf('(spikes_check) mlrDisplayEPI(view) failed: %s\n', err.message);
end
deleteFigures(existingFigures);
ref.epiView = e;
deleteView(v);
clear global MLR

%% -------------------------------------------------- calcSpikeInfo, the retinotopy session
if ~isempty(sessionDir)
  v = openSession(sessionDir);
  ga = viewGet(v, 'groupNum', 'Averages');
  s = struct('name', 'averages1', 'scan', 1, 'criterion', 6, 'useMedian', 0, 'junk', [], 'nFrames', []);
  s.group = ga;
  s.junkFrames = viewGet(v, 'junkFrames', 1, ga);
  s.nFramesUsed = viewGet(v, 'nFrames', 1, ga);
  s.info = calcSpikeInfo(v, 1, ga, struct('criterion', 6, 'useMedian', 0));
  ref.spikes{end+1} = s;
  fprintf('(spikes_check) %s: %i spikes\n', s.name, s.info.n);
  deleteView(v);
  clear global MLR
end

outFile = fullfile(thisDir, 'reference_spikes.mat');
save(outFile, 'ref', '-v7');
fprintf('(spikes_check) wrote %s. Now run pytest tests/test_spikes_reference.py in ~/proj/mrPyTools.\n', outFile);

%% ---------------------------------------------------------------- helpers
function src = extractCalcSpikeInfo(tmpDir)
% the local function calcSpikeInfo of the mlrSpikeDetector.m on the path, as a function file
file = which('mlrSpikeDetector');
if isempty(file), error('(spikes_check) mlrSpikeDetector is not on the MATLAB path'); end
txt = fileread(file);
first = regexp(txt, 'function\s+spikeInfo\s*=\s*calcSpikeInfo\s*\(', 'once');
if isempty(first), error('(spikes_check) no calcSpikeInfo in %s', file); end
rest = regexp(txt(first + 1:end), '\n\s*function\s', 'once');
if isempty(rest), src = txt(first:end); else, src = txt(first:first + rest - 1); end
fid = fopen(fullfile(tmpDir, 'calcSpikeInfo.m'), 'w');
fprintf(fid, '%s\n', src);
fclose(fid);
rehash;

function setScanFrames(g, scan, junkFrames, nFrames)
% a scan's junk frames and frames, in MLR only (never saved)
global MLR %#ok<GVMIS>
MLR.groups(g).scanParams(scan).junkFrames = junkFrames;
MLR.groups(g).scanParams(scan).nFrames = nFrames;

function removeTmp(tmpDir)
if any(strcmp(strsplit(path, pathsep), tmpDir)), rmpath(tmpDir); end
if exist(tmpDir, 'dir'), rmdir(tmpDir, 's'); end

function v = openSession(sessionDir)
% a view on the session, without a window (as scripts use mrTools)
cd(sessionDir);
clear global MLR
global MLR %#ok<NUSED>
v = newView;
if isempty(v), error('(spikes_check) could not open a view on %s', sessionDir); end

function a = axesImage(ax)
% the CData of the image in axes ax, its limits and its title
a = struct;
im = findobj(ax, 'type', 'image');
if isempty(im), a.cdata = []; else, a.cdata = get(im(1), 'CData'); end
a.xlim = get(ax, 'XLim');
a.ylim = get(ax, 'YLim');
a.title = get(get(ax, 'Title'), 'String');

function c = boxCentres(ax, color)
% the centres of the boxes plotted in a colour: (x, y) of each line object of that colour
% (MATLAB draws a box as two lines; the caller takes the unique centres)
c = zeros(0, 2);
lns = findobj(ax, 'type', 'line');
for j = 1:length(lns)
  if isequal(get(lns(j), 'Color'), color)
    xd = get(lns(j), 'XData'); yd = get(lns(j), 'YData');
    c(end+1, :) = [(min(xd) + max(xd)) / 2, (min(yd) + max(yd)) / 2]; %#ok<AGROW>
  end
end
c = unique(c, 'rows');

function s = epiCase(name, params, fignum)
% the composed image mlrDisplayEPI shows now, and its title
s = struct('name', name);
s.params = params;
im = findobj(fignum, 'type', 'image');
s.cdata = get(im(1), 'CData');
s.title = get(get(get(im(1), 'Parent'), 'Title'), 'String');

function deleteFigures(existing)
% the figures and dialogs made since the script started go, without their close functions
% (mrParamsDialog's closeHandler clears gParams as well; mlrDisplayEPIClose clears its global)
global MLR %#ok<GVMIS>
figs = findobj(0, 'type', 'figure');
for j = 1:length(figs)
  if ~any(figs(j) == existing)
    set(figs(j), 'CloseRequestFcn', '');
    delete(figs(j));
  end
end
if isfield(MLR, 'graphFigure'), MLR.graphFigure = []; end
clear global gParams gMLRDisplayEPI

function cb = dialogCallback
% the open mrParamsDialog's callback (for mlrDisplayEPI: mlrDisplayEPICallback)
global gParams %#ok<GVMIS>
cb = gParams.callback;

function f = epiFigure
% the figure mlrDisplayEPI draws into
global gMLRDisplayEPI %#ok<GVMIS>
f = gMLRDisplayEPI.fignum;

function p = expandHome(p)
if ~isempty(p) && p(1) == '~'
  p = fullfile(getenv('HOME'), p(2:end));
end
