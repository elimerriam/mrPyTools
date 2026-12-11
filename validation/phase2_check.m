function phase2_check(sessionDir)
% phase2_check.m
%
%   usage: phase2_check(sessionDir)
%  purpose: MATLAB side of the mrpytools Phase 2 validation (the reference renderer).
%           Opens the session with mrOpenWindow, runs validation/phase2_steps.txt and, at
%           every "render" step, records what refreshMLRDisplay computes:
%             [img base roi overlays] = refreshMLRDisplay(viewNum)
%           (the blended RGB image, base slice/RGB, overlay values/RGB/alpha, ROI outline
%           segments). Writes <this folder>/reference_phase2.mat (single precision) for
%           tests/test_phase2_reference.py.
%
%           The window is closed WITHOUT mrQuit, so mrLastView.mat is not saved and the
%           session is not modified. (As at every mrLoadRet start, mrOpenWindow resets the
%           importROIPath preference.) Do not use the window while this runs.
%           ref.meta (referenceMeta.m) records the MATLAB version, the mrTools commit, the
%           date and the arguments for validation/reference_manifest.json.
%
%   example (the example session's folder):
%     addpath ~/proj/mrPyTools/validation
%     phase2_check('<example session>')

if nargin < 1, help phase2_check; return; end
metaArgs = {sessionDir};                      % the argument as given, for ref.meta
sessionDir = expandHome(sessionDir);
thisDir = fileparts(mfilename('fullpath'));
origDir = pwd;
cleanupDir = onCleanup(@() cd(origDir));
steps = readSpec(fullfile(thisDir, 'phase2_steps.txt'));

ref = struct;
ref.meta = referenceMeta(mfilename, metaArgs);
ref.matlabVersion = version;
ref.mrLoadRetVersion = mrLoadRetVersion;
ref.date = datestr(now);
prefNames = {'interpMethod', 'colorBlending', 'multiSliceProjectionMethod', 'corticalDepthBins', ...
  'baseNaNsColor', 'overlayRangeBehaviour', 'selectedROIColor', 'roiCorticalDepthDisplayRatio', ...
  'defaultPrecision', 'selectedPlugins'};
for i = 1:length(prefNames)
  ref.prefs.(prefNames{i}) = mrGetPref(prefNames{i});
end

% primitives: MATLAB behaviours the renderer depends on (tie rule of nearest, NaN propagation
% of linear at grid nodes), recorded so the Python test can check its implementations
p = struct;
A = [1 2 3; 4 5 6; 7 8 NaN];
p.interp2LinearNaN = interp2(A, [1 2 3 2 1.5], [2 2 2 3 2.5], 'linear');
p.interp2NearestTies = interp2(magic(4), [2.5 1.5 3.5 2], [1 2.5 3.5 1.5], 'nearest');
V = reshape(1:24, 2, 3, 4); V(2,2,2) = NaN;
p.interp3LinearNaN = interp3(V, [2 2 1.5 3], [1 2 1.5 2], [2 2 1.5 4], 'linear');
p.interp3NearestTies = interp3(reshape(1:24, 2, 3, 4), [1.5 2.5], [1.5 1.5], [2.5 3.5], 'nearest');
p.rot90NearestOddEven = mrImRotate(reshape(1:20, 5, 4), 90, 'nearest', 'loose');
B = ones(6, 8); B(:, end) = NaN; B(3, 4) = NaN;
p.rot90BilinearNaN = mrImRotate(B, 90, 'bilinear', 'loose');
p.rot30Bilinear = mrImRotate(reshape(1:42, 6, 7), 30, 'bilinear', 'crop');
p.rot73NearestLoose = mrImRotate(reshape(1:42, 6, 7), 73.2558, 'nearest', 'loose');
p.conv2Same = conv2(magic(6), ones(4, 4), 'same');
p.roundHalf = round([0.5 1.5 2.5 -0.5 -2.5 0.49999999999999994]);
ref.primitives = p;

global MLR
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(phase2_check) Please quit mrLoadRet first (mrQuit), then run phase2_check again.');
end
cd(sessionDir);
clear global MLR
global MLR
oldFigs = findall(0, 'Type', 'figure');
try
  v = mrOpenWindow('Volume', 'mrLastView.mat');
catch err
  newFigs = setdiff(findall(0, 'Type', 'figure'), oldFigs);
  for f = newFigs(:)', closeWithoutSaving(f); end
  rethrow(err);
end
if isempty(v), error('(phase2_check) mrOpenWindow failed'); end
viewNum = v.viewNum;
fig = viewGet(v, 'figNum');
set(fig, 'CloseRequestFcn', 'closereq');   % closing the window must not run mrQuit
cleanupFig = onCleanup(@() closeWithoutSaving(fig));
ref.homeDir = viewGet(v, 'homeDir');
ref.figColor = get(fig, 'Color');      % NaN base pixels if baseNaNsColor is 'transparent'

ref.labels = {}; ref.renders = {}; ref.stepErrors = cell(0, 2);
for n = 1:length(steps)
  s = steps{n};
  try
    switch s{1}
      case 'render'
        % recompute everything (the overlay cache key ignores e.g. colormapType)
        v = viewSet(v, 'baseCache', 'init');
        v = viewSet(v, 'overlayCache', 'init');
        v = viewSet(v, 'roiCache', 'init');
        [img, base, roi, overlays] = refreshMLRDisplay(viewNum);
        v = viewGet(viewNum, 'view');
        r = captureRender(v, img, base, roi, overlays);
        ref.labels{end+1} = s{2};          % appended together, so labels and renders pair up
        ref.renders{end+1} = r;
        fprintf('(phase2_check) render %s\n', s{2});
      case 'masklinear'
        r = captureMaskLinear(v);
        ref.labels{end+1} = s{2};
        ref.renders{end+1} = r;
        fprintf('(phase2_check) masklinear %s\n', s{2});
      case 'set'
        args = s(3:end);
        v = viewSet(v, s{2}, args{:});
      case 'overlayField'
        a = viewGet(v, 'currentAnalysis');
        for o = viewGet(v, 'currentOverlay')
          MLR.views{viewNum}.analyses{a}.overlays(o).(s{2}) = s{3};
        end
        v = viewGet(viewNum, 'view');
      case 'loadAnat'
        if length(s) > 2, v = loadAnat(v, s{2}, s{3}); else, v = loadAnat(v, s{2}); end
      otherwise
        error('(phase2_check) unknown step %s', s{1});
    end
  catch err
    ref.stepErrors(end+1, :) = {n, err.message};
    fprintf('(phase2_check) step %i (%s) errored: %s\n', n, s{1}, err.message);
  end
end
clear cleanupFig
outFile = fullfile(thisDir, 'reference_phase2.mat');
save(outFile, 'ref', '-v7');
fprintf('(phase2_check) wrote %s (%i renders, %i step errors). Now run pytest in ~/proj/mrPyTools.\n', ...
  outFile, length(ref.renders), size(ref.stepErrors, 1));

%% ---------------------------------------------------------------- helpers
function r = captureRender(v, img, base, roi, overlays)
r = struct;
r.kind = 'render';
if iscell(img), error('(phase2_check) multi-axis views are not captured'); end
r.img = single(img);
r.baseIm = single(base.im);
r.baseRGB = single(base.RGB);
r.cursliceBaseCoords = single(viewGet(v, 'cursliceBaseCoords'));
if ~isempty(overlays) && isfield(overlays, 'RGB') && ~isempty(overlays.RGB)
  r.overlayIm = single(overlays.overlayIm);
  r.overlayRGB = single(overlays.RGB);
  r.alphaMaps = single(squeeze(overlays.alphaMaps(:,:,1,:)));
  if isfield(overlays, 'colorRange'), r.colorRange = overlays.colorRange; else, r.colorRange = []; end
  r.overlayCoords = single(squeeze(overlays.coords));
else
  r.overlayIm = []; r.overlayRGB = []; r.alphaMaps = []; r.colorRange = []; r.overlayCoords = [];
end
r.rois = {};
if iscell(roi)
  for k = 1:length(roi)
    if isempty(roi{k}), continue, end
    q = struct('num', k, 'color', [], 'linesX', [], 'linesY', [], 'vertices', []);
    if isfield(roi{k}, 'color'), q.color = roi{k}.color; end
    if isfield(roi{k}, 'lines'), q.linesX = roi{k}.lines.x; q.linesY = roi{k}.lines.y; end
    if isfield(roi{k}, 'vertices'), q.vertices = roi{k}.vertices; end
    r.rois{end+1} = q;
  end
end

function r = captureMaskLinear(v)
baseNum = viewGet(v, 'currentBase');
baseType = viewGet(v, 'baseType', baseNum);
if baseType < 2, rotate = viewGet(v, 'rotate'); else, rotate = 0; end
[im, coords, coordsH] = getBaseSlice(v, viewGet(v, 'curSlice'), viewGet(v, 'baseSliceIndex', baseNum), ...
  rotate, baseNum, baseType);
boxInfo.base2overlay = viewGet(v, 'base2scan', [], [], baseNum);
boxInfo.baseCoordsHomogeneous = coordsH;
boxInfo.baseDims = [size(im) 1];
boxInfo.baseNum = baseNum;
boxInfo.interpMethod = 'linear';
[masks, ovl] = maskOverlay(v, viewGet(v, 'currentOverlay'), viewGet(v, 'curScan'), boxInfo);
r = struct;
r.kind = 'masklinear';
r.masks = masks{1};
r.values = single(ovl{1});

function p = expandHome(p)
if ~isempty(p) && p(1) == '~'
  p = fullfile(getenv('HOME'), p(2:end));
end

function specs = readSpec(filename)
txt = fileread(filename);
lines = regexp(txt, '\r?\n', 'split');
specs = {};
for i = 1:length(lines)
  l = lines{i};
  k = strfind(l, '#');
  if ~isempty(k), l = l(1:k(1)-1); end
  l = strtrim(l);
  if isempty(l), continue, end
  toks = regexp(l, '"[^"]*"|\S+', 'match');
  specs{end+1} = cellfun(@parseToken, toks, 'UniformOutput', false);
end

function val = parseToken(t)
if t(1) == '"'
  val = t(2:end-1);
elseif strcmp(t, '[]')
  val = [];
elseif t(1) == '['
  val = str2num(t);
else
  val = str2double(t);
  if isnan(val), val = t; end
end

function closeWithoutSaving(fig)
try
  if ~isempty(fig) && ishandle(fig)
    set(fig, 'CloseRequestFcn', 'closereq');
    delete(fig);
  end
catch
end
clear global MLR
