function plots_check(sessionDir, erSessionDir, surfRelaxDir)
% plots_check.m
%
%   usage: plots_check(sessionDir, [erSessionDir], [surfRelaxDir])
%  purpose: MATLAB side of the validation of mrpytools' Plots menu (Mean Time Series, Mean
%           Fourier Amp, Motion Correction Matrices, Calculate Distance). Calls mrTools' own
%           functions on the example sessions and writes <this folder>/reference_plots.mat for
%           tests/test_plots_reference.py:
%           - meanTSeries, tseriesROI(...,'detrend','Linear') and the lines plotMeanTSeries and
%             plotMeanFourierAmp draw (XData/YData, limits, titles), for the ROI stored in
%             mrLastView.mat (lV1) on Averages scan 1 and on Retinotopy scans 1-2, each group's
%             corAnal loaded first (as the window has it, so that the stimulus component shows);
%           - calcDist(v,'segments'/'pairs'/'roi',coords) for fixed base coordinates on the
%             left flat base (surfaces from surfRelaxDir when given, else from the path stored
%             in the base);
%           - viewGet 'transforms' and the lines dispmotioncorrect draws for scan 1 of the
%             event-related session's MotionComp group (only when erSessionDir is given), and
%             dispmotioncorrect's angle expression on a synthetic transform list.
%
%           Read-only: no mrLoadRet window is opened, nothing is saved (no saveSession, no
%           analysis driver; loadAnalysis, loadAnat and viewSet change only the views in
%           memory), and the graph figures the plot functions open are closed again. Run it
%           with mrLoadRet not running. ref.meta (referenceMeta.m) records the MATLAB version,
%           the mrTools commit, the date and the arguments for validation/reference_manifest.json.
%
%   example (the example session's folder, the 7T event-related session's and the example
%   subject's surfRelax folder):
%     addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
%     plots_check('<example session>', '<7T event-related session>', ...
%       '<example subject's surfRelax>')

if nargin < 1, help plots_check; return; end
if nargin < 2, erSessionDir = ''; end
if nargin < 3, surfRelaxDir = ''; end
% meanTSeries and plotMeanFourierAmp's dispFourierAmp call nanmean, which comes with the
% Statistics and Machine Learning Toolbox (mrTools has no nanmean.m): stop now, not half-way
if exist('nanmean', 'file') == 0 && exist('nanmean', 'builtin') == 0
  error(['(plots_check) nanmean is not on the MATLAB path: meanTSeries and plotMeanFourierAmp ' ...
         'need it (Statistics and Machine Learning Toolbox). Install the toolbox, or put a ' ...
         'nanmean.m on the path, then run plots_check again.']);
end
metaArgs = {sessionDir, erSessionDir, surfRelaxDir};
sessionDir = expandHome(sessionDir);
erSessionDir = expandHome(erSessionDir);
surfRelaxDir = expandHome(surfRelaxDir);
thisDir = fileparts(mfilename('fullpath'));
origDir = pwd;
cleanupDir = onCleanup(@() cd(origDir));

% the series compared (group, scans) and the flat base and points of calcDist
SERIES = {{'Averages', 1}, {'Retinotopy', [1 2]}};
[~, FLAT] = fileparts(findOne(fullfile(sessionDir, 'Anatomy'), ...
                              '*_left_WM_Flat_77_44_114_Rad45.hdr'));   % (without the subject's ID)
COORDS = [73.4616 41.6690 119.5648; 80.5721 43.9649 116.7831; 84.1781 51.2167 114.6806];

global MLR
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(plots_check) Please quit mrLoadRet first (mrQuit), then run plots_check again.');
end

ref = struct;
if exist('referenceMeta', 'file') == 2
  ref.meta = referenceMeta(mfilename, metaArgs);
end
ref.matlabVersion = version;
ref.date = datestr(now);
ref.sessionDir = sessionDir;
ref.prefs.graphWindow = mrGetPref('graphWindow');
ref.prefs.defaultPrecision = mrGetPref('defaultPrecision');   % loadTSeries' precision

%% ------------------------------------------------- mean time series and Fourier amplitudes
v = openSession(sessionDir);
lv = load(fullfile(sessionDir, 'mrLastView.mat'));
roi = lv.view.ROIs(1);
v = viewSet(v, 'newROI', roi);
ref.roiName = viewGet(v, 'roiName', 1);
ref.series = {};
for k = 1:length(SERIES)
  groupName = SERIES{k}{1};
  scans = SERIES{k}{2};
  g = viewGet(v, 'groupNum', groupName);
  v = viewSet(v, 'curGroup', g);
  v = loadAnalysis(v, 'corAnal/corAnal.mat');          % (in memory only)
  s = struct;
  s.group = groupName;
  s.scans = scans;
  params = viewGet(v, 'analysisParams');
  s.ncycles = params.ncycles;
  for i = 1:length(scans)
    s.nFrames(i) = viewGet(v, 'nFrames', scans(i), g);
    s.framePeriod(i) = viewGet(v, 'framePeriod', scans(i), g);
    s.description{i} = viewGet(v, 'description', scans(i), g);
  end
  % the numbers
  s.meanTSeries = meanTSeries(v, g, 1, scans);
  s.tseriesROI = tseriesROI(v, g, 1, scans, 'detrend', 'Linear');
  % what plotMeanTSeries draws
  plotMeanTSeries(v, g, 1, scans);
  fig = gcf;
  for i = 1:length(scans)
    ax = subplot(length(scans), 1, i);
    ln = findobj(ax, 'type', 'line');
    s.tsX{i} = get(ln(1), 'XData');
    s.tsY{i} = get(ln(1), 'YData');
    s.tsXLim{i} = get(ax, 'XLim');
    s.tsTitle{i} = get(get(ax, 'Title'), 'String');
  end
  s.tsFigureName = get(fig, 'Name');
  closeFigure(fig);
  % what plotMeanFourierAmp draws (as the menu calls it)
  plotMeanFourierAmp(v, g, 1, scans, 'detrend', 'Linear');
  fig = gcf;
  for i = 1:length(scans)
    ax = subplot(length(scans), 1, i);
    lns = findobj(ax, 'type', 'line');
    s.fftX{i} = []; s.fftY{i} = []; s.noiseX{i} = []; s.noiseY{i} = [];
    s.signalX{i} = []; s.signalY{i} = [];
    for j = 1:length(lns)
      ln = lns(j);
      edgeColor = get(ln, 'MarkerEdgeColor');
      if strcmp(get(ln, 'Marker'), '.')                          % plot(f, meanfft, 'k.-')
        s.fftX{i} = get(ln, 'XData'); s.fftY{i} = get(ln, 'YData');
      elseif isnumeric(edgeColor) && isequal(edgeColor, [0.5 0.5 0.5])  % 'MarkerEdgeColor',[.5 .5 .5]
        s.noiseX{i} = get(ln, 'XData'); s.noiseY{i} = get(ln, 'YData');
      else                                                       % plot(f, a, 'ro'): 'auto' edge
        s.signalX{i} = get(ln, 'XData'); s.signalY{i} = get(ln, 'YData');
      end
    end
    s.fftXLim{i} = get(ax, 'XLim');
    s.fftYLim{i} = get(ax, 'YLim');
    s.fftTitle{i} = get(get(ax, 'Title'), 'String');
  end
  s.fftFigureName = get(fig, 'Name');
  closeFigure(fig);
  ref.series{end+1} = s;
  fprintf('(plots_check) %s scans %s done\n', groupName, num2str(scans));
end

%% ------------------------------------------------------------------------------- calcDist
v = loadAnat(v, [FLAT '.hdr'], fullfile(sessionDir, 'Anatomy'));
if ~isempty(surfRelaxDir)
  v = viewSet(v, 'baseCoordMapPath', surfRelaxDir);
end
c = struct;
c.base = viewGet(v, 'baseName');
c.coordMapPath = viewGet(v, 'baseCoordMapPath');
c.corticalDepth = viewGet(v, 'corticalDepth');
c.coords = COORDS;
[c.segmentsDijkstra, c.segmentsEuclidean] = calcDist(v, 'segments', COORDS);
[c.pairsDijkstra, c.pairsEuclidean] = calcDist(v, 'pairs', COORDS(1:2, :));
[c.roiDijkstra, c.roiEuclidean] = calcDist(v, 'roi', COORDS);
ref.calcDist = c;
fprintf('(plots_check) calcDist done: %s mm along the surface\n', num2str(c.segmentsDijkstra));

%% ---------------------------------------------------- motion correction matrices (7T session)
mt = struct;
% dispmotioncorrect's angle on a synthetic list: identity, a 3 degree rotation, and a matrix
% whose trace is a hair above 3 (complex in MATLAB)
th = 3 * pi / 180;
R = {eye(4), [cos(th) -sin(th) 0 0; sin(th) cos(th) 0 0; 0 0 1 0; 0 0 0 1], ...
     diag([1.0000001 1.0000001 1.0000001 1])};
for i = 1:length(R)
  Ri = R{i}(1:3, 1:3);
  theta(i) = 2 * acosd(0.5 * sqrt(trace(Ri) + 1));
end
mt.syntheticTheta = [real(theta); imag(theta)];
mt.syntheticIsComplex = ~isreal(theta);
if ~isempty(erSessionDir)
  deleteView(v);
  v = openSession(erSessionDir);
  g = viewGet(v, 'groupNum', 'MotionComp');
  if ~isempty(g)
    mt.erSessionDir = erSessionDir;
    mt.group = g;
    t = viewGet(v, 'transforms', 1, g);
    M = zeros(length(t), 4, 4);
    for i = 1:length(t), M(i, :, :) = t{i}; end
    mt.transforms = M;
    dispmotioncorrect(v, 'scanNum=1', sprintf('groupNum=%i', g));
    fig = gcf;
    for k = 1:3
      ax = subplot(3, 1, k);
      lns = findobj(ax, 'type', 'line');
      xs = {}; ys = {}; cols = []; styles = {};
      for j = 1:length(lns)
        xs{end+1} = get(lns(j), 'XData'); ys{end+1} = get(lns(j), 'YData');
        cols(end+1, :) = get(lns(j), 'Color'); styles{end+1} = get(lns(j), 'LineStyle');
      end
      p = struct; p.x = xs; p.y = ys; p.colors = cols; p.lineStyles = styles;
      p.xlim = get(ax, 'XLim');
      p.title = get(get(ax, 'Title'), 'String');
      mt.panels{k} = p;
    end
    closeFigure(fig);
    fprintf('(plots_check) dispmotioncorrect done (%i transforms)\n', size(M, 1));
  end
end
ref.motion = mt;
deleteView(v);
clear global MLR

outFile = fullfile(thisDir, 'reference_plots.mat');
save(outFile, 'ref', '-v7');
fprintf('(plots_check) wrote %s. Now run pytest tests/test_plots_reference.py in ~/proj/mrPyTools.\n', outFile);

%% ---------------------------------------------------------------- helpers
function v = openSession(sessionDir)
% a view on the session, without a window (as scripts use mrTools)
cd(sessionDir);
clear global MLR
global MLR %#ok<NUSED>
v = newView;
if isempty(v), error('(plots_check) could not open a view on %s', sessionDir); end

function closeFigure(fig)
% the graph figure goes (not with closeGraphWin, which saves its position in ~/.mrDefaults.mat);
% forgetting it in MLR and deleting it are tried separately, so that one failing does not skip
% the other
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

function p = expandHome(p)
if ~isempty(p) && p(1) == '~'
  p = fullfile(getenv('HOME'), p(2:end));
end

function name = findOne(folder, pattern)
% the name of the one file in folder that matches pattern (a wildcard:
% '*_left_WM_Flat_77_44_114_Rad45.hdr'); an error unless exactly one does
d = dir(fullfile(folder, pattern));
d = d(~[d.isdir]);
if numel(d) ~= 1
  error('(plots_check) %d files match %s in %s: exactly one expected', numel(d), pattern, folder);
end
name = d(1).name;
