function mlrvol_check(sessionDir)
% mlrvol_check.m
%
%   usage: mlrvol_check(sessionDir)
%  purpose: MATLAB side of the validation of Edit > Scan > View in mlrVol (mrUtilities/File/
%           mlrImage/mlrVol.m), ported on 2026-11-29 (plot/mlrvol.py, io/mlrimage.py;
%           docs/differences.md, "Edit > Scan > View in mlrVol"). Writes
%           <this folder>/reference_mlrvol.mat for tests/test_mlrvol_reference.py:
%           A. mlrVol(data, h) on volumes the script makes (9 x 8 x 6 x 3 with a NaN voxel and an
%              outlier) with six kinds of qform, without a qform, and with imageOrientation=1:
%              gVol's axis info (axisDir, axisMapping, viewDim, xDim, yDim, transpose,
%              dispAxisLabels), coord, altXforms; each view's image (the uint8 CData subimage
%              made), title and axis labels; coordinates typed (textHandler) -- the images, the
%              Value field, the extra fields --; and an X typed out of range (the fields then);
%           B. mlrImageXform on a 9 x 8 x 6 volume, each command (and a few together) with
%              'nearest' and 'linear': data, qform, sform, dim, pixdim, xform; a 4-D image's swap,
%              flip and crop; then what errors: a 4-D image's shift and rotation, a one-slice
%              image's shift, a crop without a qform, a rotation with applyToData=0;
%           C. mlrImageOrient to LPI, RAS and ASL for each kind of qform;
%           D. mlrnum2str probes; mlrImageHeaderDisp's text (evalc), with -0 entries;
%           E. mlrVol(v, 'showControls=0') on the session's Averages scan 1 -- what View in mlrVol
%              shows (without the Controls, whatever the mlrVolDisplayControls preference): what it
%              prints, gVol's header and state ('Canonical magnet' from the scan's base .mat), the
%              images of the middle voxel and of voxel [60 120 30] of frame 5, the Value and the
%              extra fields;
%           F. the Controls of a volume, through mrParamsDialog's own callbacks (what a click or
%              an edit runs): clipPercent, Swap XY pressed once and twice, Flip X, shiftY, shiftX,
%              rotateXY, xMin -- the data's size, header, coord, axis labels, altXforms, images
%              and the dialog's fields after each;
%           G. two volumes, mlrVol(d1, h1, d2, h2): vol 2's xform, the interpolated slices, the
%              overlays (CData, AlphaData), the second row; moves that show how the slices are
%              cached; displayInterpolated; dispCorrelation's title; toggleOverlay, overlayAlpha;
%              adjustAlignment's buttons and fields (an error is recorded).
%           Every display is closed without mlrVol's closeHandler (which saves two preferences);
%           ~/.mrDefaults.mat is put back as it was all the same (deleted if the check made it)
%           and the preferences in memory are cleared. Nothing is written into the session (E
%           only reads its time series: 2.4 GB as doubles in memory, as mlrVol loads it). Every
%           section is in try/catch: one that fails records its error. ref.meta
%           (referenceMeta.m) records the MATLAB version, the mrTools commit and the date for
%           validation/reference_manifest.json. Run it with mrLoadRet not running.
%
%   example (the example session's folder):
%     addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
%     mlrvol_check('<example session>')

if nargin < 1
  help mlrvol_check
  return
end
thisDir = fileparts(mfilename('fullpath'));
outName = fullfile(thisDir, 'reference_mlrvol.mat');
ref = struct;
ref.meta = referenceMeta(mfilename, {sessionDir});
sessionDir = mlrReplaceTilde(sessionDir);
origDir = pwd;

global MLR
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(mlrvol_check) Please quit mrLoadRet first (mrQuit), then run it again.');
end
global gVol
global gParams
oldFigs = findall(0, 'Type', 'figure');
prefsFile = mrDefaultsFilename;
prefsExisted = isfile(prefsFile);
prefsBytes = readBytesIfFile(prefsFile);
tmpDir = tempname;
mkdir(tmpDir);
standIns = fullfile(tmpDir, 'standins');
writeStandIns(standIns);
addpath(standIns);
cleanupObj = onCleanup(@() cleanUp(origDir, tmpDir, oldFigs, prefsFile, prefsExisted, ...
                                   prefsBytes, standIns));
ref.matlabVersion = version;
ref.date = datestr(now);
ref.interpMethod = mrGetPref('interpMethod');
ref.verbosePref = mrGetPref('verbose');

kinds = qformKinds;
ref.kindNames = fieldnames(kinds)';

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% A. mlrVol(data, h): axis info, views, coordinates typed
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
cases = [ref.kindNames {'none', 'imageOrientation'}];
ref.a = {};
for k = 1:length(cases)
  c = struct('name', cases{k}, 'error', '');
  try
    d = volData([9 8 6 3], k);
    d(1, 1, 1, :) = nan;
    d(3, 4, 2, 2) = 9999;
    if any(strcmp(cases{k}, {'none'}))
      q = [];
    elseif strcmp(cases{k}, 'imageOrientation')
      q = kinds.oblique;
    else
      q = kinds.(cases{k});
    end
    h = makeHeader([9 8 6 3], q, [], [2 2 3 1]);
    c.data = d;
    c.qform = q;
    c.imageOrientation = double(strcmp(cases{k}, 'imageOrientation'));
    s = openVol({d, h}, sprintf('imageOrientation=%i', c.imageOrientation));
    c.state = harvestState(s);
    c.views = harvestViews(s, 1);
    c.fields = harvestFields(s);
    typeCoord(s, [3 5 2 2]);
    % (a cell given to struct() makes a struct array: the views wrapped in {})
    c.typed = struct('coord', [3 5 2 2], 'state', harvestState(s), ...
                     'views', {harvestViews(s, 1)}, 'fields', harvestFields(s));
    typeCoord(s, [7 6 4 3]);
    c.typed2 = struct('coord', [7 6 4 3], 'views', {harvestViews(s, 1)}, ...
                      'fields', harvestFields(s));
    % X out of range
    set(gVol{s}.hCoordTextbox(1), 'String', '14');
    mlrVol(3, s, 1);
    c.outOfRange = struct('fields', harvestFields(s), 'state', harvestState(s));
    closeVol(s);
  catch err
    c.error = getReport(err, 'extended', 'hyperlinks', 'off');
  end
  ref.a{end+1} = c;
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% B. mlrImageXform
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
b = struct('error', '');
try
  d = volData([9 8 6], 21) + 0.25;
  q = kinds.oblique;
  sf = q * diag([1 1 1.1 1]);
  h = makeHeader([9 8 6], q, sf, [2 2.1 3]);
  b.data = d;
  b.qform = q;
  b.sform = sf;
  b.pixdim = [2 2.1 3];
  commands = {{'swapXY',1}, {'swapXZ',1}, {'swapYZ',1}, {'flipX',1}, {'flipY',1}, ...
              {'flipZ',1}, {'shiftX',2}, {'shiftY',-1.5}, {'shiftZ',1,'shiftX',-1}, ...
              {'rotateXY',30}, {'rotateXZ',-20,'rotateYZ',10}, {'xMin',3,'zMax',4}, ...
              {'yMin',2.6,'yMax',9.4}, {'swapXY',1,'flipZ',1,'xMin',2}, ...
              {'swapXY',1,'applyToHeader',0}, {'rotateXY',90}};
  b.commands = commands;
  b.out = {};
  for interp = {'nearest', 'linear'}
    for k = 1:length(commands)
      o = struct('interp', interp{1}, 'command', {commands{k}}, 'error', '');
      try
        args = [{d, h} commands{k} {'interpMethod', interp{1}, 'verbose', 0}];
        [d2 h2 xform] = mlrImageXform(args{:});
        o.d = d2;
        o.qform = h2.qform;
        o.sform = h2.sform;
        o.dim = h2.dim;
        o.pixdim = h2.pixdim;
        o.xform = xform;
      catch err
        o.error = err.message;
      end
      b.out{end+1} = o;
    end
  end
  % 4-D: swap, flip, crop; then the shift and rotation; a single slice; no qform; no data
  d4 = volData([7 6 5 3], 22);
  h4 = makeHeader([7 6 5 3], kinds.axial, [], [2 2 3 1.5]);
  b.d4 = d4;
  [o4 h4b] = mlrImageXform(d4, h4, 'swapXZ', 1, 'flipY', 1, 'zMin', 2, 'verbose', 0);
  b.d4out = o4;
  b.d4dim = h4b.dim;
  b.d4qform = h4b.qform;
  b.errors = struct;
  b.errors.shift4d = tryXform({d4, h4, 'shiftX', 1, 'verbose', 0});
  b.errors.rotate4d = tryXform({d4, h4, 'rotateXY', 15, 'verbose', 0});
  d1 = volData([7 6 1], 23);
  h1 = makeHeader([7 6 1], kinds.axial, [], [2 2 3]);
  b.d1 = d1;
  b.errors.shiftOneSlice = tryXform({d1, h1, 'shiftX', 1, 'interpMethod', 'nearest', 'verbose', 0});
  b.errors.shiftOneSliceLinear = tryXform({d1, h1, 'shiftX', 1, 'interpMethod', 'linear', 'verbose', 0});
  h0 = makeHeader([9 8 6], [], [], [2 2 3]);
  b.errors.cropNoQform = tryXform({d, h0, 'xMin', 3, 'verbose', 0});
  b.errors.rotateNoData = tryXform({d, h, 'rotateXY', 10, 'applyToData', 0, 'verbose', 0});
catch err
  b.error = getReport(err, 'extended', 'hyperlinks', 'off');
end
ref.b = b;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% C. mlrImageOrient
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
c3 = struct('error', '');
try
  d = volData([7 6 5 2], 31);
  c3.data = d;
  c3.out = {};
  for k = 1:length(ref.kindNames)
    q = kinds.(ref.kindNames{k});
    h = makeHeader([7 6 5 2], q, q, [2 2.5 3 1.5]);
    for orient = {'LPI', 'RAS', 'ASL'}
      [d2 h2 xform] = mlrImageOrient(orient{1}, d, h);
      c3.out{end+1} = struct('kind', ref.kindNames{k}, 'orient', orient{1}, 'd', d2, ...
                             'qform', h2.qform, 'sform', h2.sform, 'pixdim', h2.pixdim, ...
                             'dim', h2.dim, 'xform', xform);
    end
  end
catch err
  c3.error = getReport(err, 'extended', 'hyperlinks', 'off');
end
ref.c = c3;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% D. mlrnum2str, mlrImageHeaderDisp
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
dd = struct('error', '');
try
  probes = {{[12.1 -0.001 10.1;-1.3 -12.4 30.01], 'sigfigs=-1', 'compact=0'}, ...
            {[168 204 54 160], 'sigfigs=0'}, {[0.94117647 0.98999995 1.5]}, {[1 2 3]}, ...
            {2.5}, {[1 nan;-inf 2.5], 'sigfigs=-1', 'compact=0'}, {[1.25 3], 'tabs=1'}, ...
            {0.125}, {-3.4e-08, 'sigfigs=-1'}, {[-2 0 0 10;0 2 0 -20], 'compact=0', 'sigfigs=-1'}, ...
            {[2 0 0]}, {[1.5 2 0], 'compact=1'}, {15, 'compact=1'}, {[0.001 123.456789]}};
  dd.probes = probes;
  dd.out = {};
  for k = 1:length(probes)
    dd.out{end+1} = mlrnum2str(probes{k}{:});
  end
  q = [-0.941176410 -0.000246252275 -0.000259026598 83.8046036; ...
       0.000246252275 3.22150983e-08 -0.989999916 -14.2904234; ...
       -0.000246252275 0.941176442 -3.38862546e-08 -88.5995941; 0 0 0 1];
  h = makeHeader([168 204 54 160], q, kinds.oblique, [0.94117647 0.94117647 0.98999995 1.5]);
  h.vol2mag = [1 0 0 -87.96086121;0 1 0 -100.76449585;0 0 1 -150.45410156;0 0 0 1];
  h.filename = '/x/y/tseries.img';
  h.ext = 'img';
  h.type = 'nifti';
  dd.header = struct('qform', q, 'sform', kinds.oblique, 'vol2mag', h.vol2mag);
  dd.headerText = evalc('mlrImageHeaderDisp(h)');
catch err
  dd.error = getReport(err, 'extended', 'hyperlinks', 'off');
end
ref.d = dd;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% E. mlrVol(v): View in mlrVol on the session's Averages scan 1
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
e = struct('error', '');
v = [];
try
  cd(sessionDir);
  clear global MLR
  v = newView;
  v = viewSet(v, 'curGroup', 'Averages');
  v = viewSet(v, 'curScan', 1);
  e.tseries = viewGet(v, 'tseriesPathStr');
  before = length(gVol);
  % (showControls=0: with the mlrVolDisplayControls preference on -- closeHandler saves it,
  % mrPyTools' viewer too, whenever a viewer is closed with its Controls open -- mlrVol would
  % open the Controls, a modal mrParamsDialog, and evalc would wait for it for ever)
  e.printed = evalc('mlrVol(v, ''showControls=0'');');
  s = length(gVol);
  if s == before, error('(mlrvol_check) mlrVol(v) opened nothing'); end
  vol = gVol{s}.vols(1);
  e.h = struct('dim', vol.h.dim, 'pixdim', vol.h.pixdim, 'qform', vol.h.qform, ...
               'sform', vol.h.sform, 'vol2mag', vol.h.vol2mag, 'vol2tal', vol.h.vol2tal, ...
               'nDim', vol.h.nDim, 'filename', vol.h.filename, 'type', vol.h.type, ...
               'ext', vol.h.ext);
  e.state = harvestState(s);
  e.views = harvestViews(s, 1);
  e.fields = harvestFields(s);
  typeCoord(s, [60 120 30 5]);
  e.typed = struct('coord', [60 120 30 5], 'state', harvestState(s), ...
                   'views', {harvestViews(s, 1)}, 'fields', harvestFields(s));
  closeVol(s);
  clear vol
  gVol{s} = [];
catch err
  e.error = getReport(err, 'extended', 'hyperlinks', 'off');
end
if ~isempty(v), try, deleteView(v); catch, end, end
clear global MLR
cd(origDir);
ref.e = e;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% F. the Controls of one volume, through mrParamsDialog's callbacks
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
f = struct('error', '');
try
  d = volData([10 12 6], 41);
  q = kinds.coronal;
  h = makeHeader([10 12 6], q, q, [2 2 3]);
  f.data = d;
  f.qform = q;
  s = openVol({d, h});
  steps = {{'edit', 'clipPercent', 2}, {'press', 'swapXY'}, {'press', 'swapXY'}, ...
           {'press', 'flipX'}, {'press', 'flipX'}, {'edit', 'shiftY', 1}, ...
           {'edit', 'shiftX', 1}, {'edit', 'rotateXY', 10}, {'edit', 'xMin', 3}};
  % the Controls button (displayControls): its mrParamsDialog is modal (no 'callback' given,
  % mrParamsDialog.m:102-108) and waits in uiwait; a timer runs the steps meanwhile and ends the
  % dialog as its OK button does
  r = runWithControls(s, steps, @harvestOne);
  f.controlNames = r.names;
  f.steps = r.out;
  f.timerError = r.error;
  closeVol(s);
catch err
  f.error = getReport(err, 'extended', 'hyperlinks', 'off');
end
ref.f = f;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% G. two volumes
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
g = struct('error', '');
try
  d1 = volData([12 11 7], 51);
  d2 = volData([10 9 6], 52) / 2;
  q1 = kinds.axial;
  q2 = [-2.2 0 0 12;0 2.1 0 -19;0 0 3.2 -31;0 0 0 1];
  h1 = makeHeader([12 11 7], q1, q1, [2 2 3]);
  h2 = makeHeader([10 9 6], q2, q2, [2.2 2.1 3.2]);
  g.d1 = d1; g.d2 = d2; g.q1 = q1; g.q2 = q2;
  s = openVol({d1, h1, d2, h2});
  g.first = harvestTwo(s);
  % the moves of tests/test_mlrvol.py's cache test: R1 = R0 - [2 0 0], then the voxel numbered
  % as R0's match
  m0 = gVol{s}.vols(2).coord(1:3);
  r0 = gVol{s}.vols(1).coord(1:3);
  g.m0 = m0;
  typeCoord(s, [r0(1)-2 r0(2) r0(3)]);
  g.r1 = harvestTwo(s);
  typeCoord(s, m0);
  g.backToM0 = harvestTwo(s);
  closeVol(s);
  % straight from R0 to the voxel numbered as R0's match
  s = openVol({d1, h1, d2, h2});
  m0 = gVol{s}.vols(2).coord(1:3);
  typeCoord(s, m0);
  g.straightToM0 = harvestTwo(s);
  % the alignment Controls (modal, as in F: a timer runs the steps)
  steps = {{'edit', 'displayInterpolated', 1}, {'edit', 'displayInterpolated', 0}, ...
           {'press', 'toggleOverlay'}, {'edit', 'overlayAlpha', 0.4}, ...
           {'press', 'swapXY'}, {'edit', 'shiftX', 1}, {'press', 'setToIdentity'}, ...
           {'press', 'initFromHeader'}, {'press', 'dispCorrelation'}};
  r = runWithControls(s, steps, @harvestTwoStep);
  g.controlNames = r.names;
  g.steps = r.out(1:end-1);
  g.timerError = r.error;
  if ~isempty(r.out)
    last = r.out{end};
    if isfield(last, 'correlationTitle')
      g.correlationTitle = last.correlationTitle;
      g.correlationXLabel = last.correlationXLabel;
      g.correlationColors = last.correlationColors;
    end
    if ~isempty(last.error), g.correlationError = last.error; end
  end
  closeVol(s);
catch err
  g.error = getReport(err, 'extended', 'hyperlinks', 'off');
end
ref.g = g;

save(outName, 'ref', '-v7');
disp(sprintf('(mlrvol_check) Saved %s', outName));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% helpers
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function k = qformKinds
% the qforms of tests/test_mlrvol.py (QFORMS)
k.axial = [-2 0 0 10;0 2 0 -20;0 0 3 -30;0 0 0 1];
k.ras = [2 0 0 10;0 2 0 -20;0 0 3 -30;0 0 0 1];
k.sagittal = [0 0 -3 10;2 0 0 -20;0 -2 0 -30;0 0 0 1];
k.coronal = [-2 0 0 10;0 0 3 -20;0 2 0 -30;0 0 0 1];
k.oblique = [-1.7 0.9 0 10;1.0 1.7 0.2 -20;0 -0.3 3.0 -30;0 0 0 1];
k.reversed = [0 2 0 10;0 0 -3 -20;-2 0 0 -30;0 0 0 1];

function d = volData(dims, seed)
% deterministic voxel values (many distinct ones), the same each run
n = prod(dims);
k = (0:n-1)';
d = 500 + 60*sin(k*0.7 + seed) + mod(k*37 + seed*11, 23);
d = reshape(round(d), dims);

function h = makeHeader(dim, qform, sform, pixdim)
h = struct;
h.dim = dim;
h.qform = qform;
h.sform = sform;
h.pixdim = pixdim;
[tf h] = mlrImageIsHeader(h);

function s = openVol(images, varargin)
global gVol
before = length(gVol);
args = [images {'verbose=0', 'showControls=0'} varargin];
mlrVol(args{:});
s = length(gVol);
if s == before, error('(mlrvol_check) mlrVol opened nothing'); end

function closeVol(s)
% the figures deleted without closeHandler (which saves two preferences); the Controls closed
global gVol
global gParams
if ~isempty(gParams) && isfield(gParams, 'fignum')
  try, mrParamsClose; catch, end
end
if s <= length(gVol) && ~isempty(gVol{s})
  if isfield(gVol{s}, 'dispCorrelationFig') && ishandle(gVol{s}.dispCorrelationFig)
    delete(gVol{s}.dispCorrelationFig);
  end
  if isfield(gVol{s}, 'fig')
    figs = unique(gVol{s}.fig);
    for i = 1:length(figs)
      if ishandle(figs(i))
        set(figs(i), 'CloseRequestFcn', 'closereq');
        delete(figs(i));
      end
    end
  end
  gVol{s} = [];
end

function typeCoord(s, coord)
% the coordinates typed into the fields, then textHandler (as an edit's callback)
global gVol
for i = 1:length(coord)
  set(gVol{s}.hCoordTextbox(i), 'String', sprintf('%i', coord(i)));
end
mlrVol(3, s, 1);

function r = harvestState(s)
global gVol
vol = gVol{s}.vols(1);
r = struct;
r.axisDir = vol.axisDir;
r.axisMapping = vol.axisMapping;
r.viewDim = vol.viewDim;
r.xDim = vol.xDim;
r.yDim = vol.yDim;
r.transpose = vol.transpose;
r.dispAxisLabels = vol.dispAxisLabels;
r.coord = vol.coord;
r.altNames = vol.altXforms.names;
r.altShortNames = vol.altXforms.shortNames;
r.altXforms = vol.altXforms.xforms;
r.altCurrent = vol.altXforms.currentXform;
r.qform = vol.h.qform;
r.sform = vol.h.sform;
r.dim = vol.h.dim;
r.pixdim = vol.h.pixdim;
r.clipPercent = gVol{s}.clipPercent;

function views = harvestViews(s, row)
% each view of row ``row``: its images (CData; the overlay too, if any), title, labels
global gVol
views = {};
for iView = 1:3
  a = gVol{s}.a(row, iView);
  w = struct;
  ims = findobj(a, 'Type', 'image');
  w.cdata = {};
  for i = 1:length(ims)
    w.cdata{end+1} = get(ims(i), 'CData');
  end
  w.title = get(get(a, 'Title'), 'String');
  w.xlabel = get(get(a, 'XLabel'), 'String');
  w.ylabel = get(get(a, 'YLabel'), 'String');
  w.visible = char(get(a, 'Visible'));
  views{end+1} = w;
end

function r = harvestFields(s)
% what the figure's fields show
global gVol
r = struct;
r.coord = {};
for i = 1:length(gVol{s}.hCoordTextbox)
  r.coord{end+1} = get(gVol{s}.hCoordTextbox(i), 'String');
end
r.value = get(gVol{s}.hValTextbox(1), 'String');
r.extra = {};
r.extraTitles = {};
if isfield(gVol{s}, 'hExtraCoordTextbox')
  for i = 1:length(gVol{s}.hExtraCoordTextbox)
    r.extra{end+1} = get(gVol{s}.hExtraCoordTextbox(i), 'String');
    r.extraTitles{end+1} = get(gVol{s}.hExtraCoordTitle(i), 'String');
  end
end

function r = runWithControls(s, steps, harvester)
% opens the Controls (mlrVol(5,-2,s): the Controls button) -- mrParamsDialog waits in uiwait --
% while a timer runs ``steps`` through the dialog's own callbacks, harvests after each with
% ``harvester`` and then presses OK (mrParamsClose(1): okHandler, controlsCallback, closeHandler).
% The timer ticks every 0.2 s (up to 30 s) until the dialog waits (controlsReady), then stops and
% runs the steps: a tick that comes while mrParamsDialog is still making the dialog returns at
% once, so that the set-up can go on (MATLAB runs one callback at a time: a callback that waited
% there with pause would wait for ever)
global gMlrvolCheck
gMlrvolCheck = struct('s', s, 'harvester', harvester, 'error', '');
gMlrvolCheck.steps = steps;
gMlrvolCheck.out = {};
gMlrvolCheck.names = {};
t = timer('StartDelay', 1, 'Period', 0.2, 'ExecutionMode', 'fixedSpacing', ...
          'TasksToExecute', 150, 'TimerFcn', @controlsTimer);
start(t);
mlrVol(5, -2, s);
try, stop(t); delete(t); catch, end
r = gMlrvolCheck;
clear global gMlrvolCheck

function tf = controlsReady
% whether the Controls dialog is made and waiting: its OK button exists and its KeyPressFcn is
% set -- the last thing mrParamsDialog does before uiwait (mrParamsDialog.m:466-472)
global gParams
tf = false;
if isempty(gParams) || ~isfield(gParams, 'varinfo') || ~isfield(gParams, 'okButton') || ...
    ~isfield(gParams, 'fignum')
  return
end
if ~ishandle(gParams.okButton) || ~ishandle(gParams.fignum(1))
  return
end
tf = ~isempty(get(gParams.fignum(1), 'KeyPressFcn'));

function controlsTimer(t, varargin)
global gMlrvolCheck
global gParams
if ~controlsReady
  % (not made yet -- perhaps this tick came inside mrParamsDialog's own figure() calls: come
  % back at the next tick rather than wait here, which would block the set-up)
  if get(t, 'TasksExecuted') >= get(t, 'TasksToExecute')
    gMlrvolCheck.error = '(mlrvol_check) the Controls dialog did not come up within 30 s';
  end
  return
end
stop(t);
try
  gMlrvolCheck.names = cellfun(@(x) x.name, gParams.varinfo, 'UniformOutput', false);
  for k = 1:length(gMlrvolCheck.steps)
    step = gMlrvolCheck.steps{k};
    st = struct('action', step{1}, 'name', step{2}, 'error', '');
    if length(step) > 2, st.value = step{3}; end
    try
      if strcmp(step{1}, 'press')
        pressControl(step{2});
      else
        editControl(step{2}, step{3});
      end
    catch err
      st.error = err.message;
    end
    st = feval(gMlrvolCheck.harvester, gMlrvolCheck.s, st);
    gMlrvolCheck.out{end+1} = st;
  end
catch err
  gMlrvolCheck.error = getReport(err, 'extended', 'hyperlinks', 'off');
end
try
  mrParamsClose(1);
catch err
  gMlrvolCheck.error = [gMlrvolCheck.error ' / OK: ' err.message];
  try, mrParamsClose; catch, end
end

function st = harvestOne(s, st)
global gVol
st.dataSize = size(gVol{s}.vols(1).data);
st.state = harvestState(s);
st.views = harvestViews(s, 1);
st.fields = harvestFields(s);
st.controls = mrParamsGet;

function st = harvestTwoStep(s, st)
global gVol
st.two = harvestTwo(s);
st.toggleState = gVol{s}.overlayToggleState;
st.overlayAlpha = gVol{s}.overlayAlpha;
if strcmp(st.name, 'dispCorrelation') && isfield(gVol{s}, 'dispCorrelationFig') && ...
    ishandle(gVol{s}.dispCorrelationFig)
  ax = findobj(gVol{s}.dispCorrelationFig, 'Type', 'axes');
  st.correlationTitle = get(get(ax(1), 'Title'), 'String');
  st.correlationXLabel = get(get(ax(1), 'XLabel'), 'String');
  lines = findobj(ax(1), 'Type', 'line');
  st.correlationColors = {};
  for k = 1:length(lines)
    st.correlationColors{end+1} = get(lines(k), 'Color');
  end
end

function r = harvestTwo(s)
% two volumes: vol 2's xform, coords, interpolated slices, cache ids, overlays, both rows
global gVol
v2 = gVol{s}.vols(2);
r = struct;
r.xform = v2.xform;
r.coord1 = gVol{s}.vols(1).coord;
r.coord2 = v2.coord;
r.curCoord2 = v2.curCoord;
r.dispSlice = v2.dispSlice;
r.cacheIds = v2.c.id;
r.overlayCData = {};
r.overlayAlpha = {};
for iView = 1:3
  try
    r.overlayCData{end+1} = get(v2.overlay(iView), 'CData');
    r.overlayAlpha{end+1} = get(v2.overlay(iView), 'AlphaData');
  catch
    r.overlayCData{end+1} = [];
    r.overlayAlpha{end+1} = [];
  end
end
r.row1 = harvestViews(s, 1);
r.row2 = harvestViews(s, 2);
r.altNames = gVol{s}.vols(1).altXforms.names;
r.altXforms = gVol{s}.vols(1).altXforms.xforms;
r.fields = harvestFields(s);
r.displayInterpolated = gVol{s}.displayInterpolated;

function pressControl(name)
% a click on the Controls' push button ``name``: its uicontrol's callback
global gParams
names = cellfun(@(x) x.name, gParams.varinfo, 'UniformOutput', false);
k = find(strcmp(names, name));
if isempty(k), error('(mlrvol_check) no control %s', name); end
mrParamsDialog(k, 1, 1);

function editControl(name, value)
% ``value`` typed into the Controls' field ``name`` (a checkbox ticked), then its callback
global gParams
names = cellfun(@(x) x.name, gParams.varinfo, 'UniformOutput', false);
k = find(strcmp(names, name));
if isempty(k), error('(mlrvol_check) no control %s', name); end
h = gParams.ui.varentry{k}(1, 1);
if strcmp(gParams.varinfo{k}.type, 'checkbox')
  set(h, 'Value', value);
else
  set(h, 'String', num2str(value));
end
mrParamsDialog(k, 1, 1);

function r = tryXform(args)
r = struct('error', '', 'outSize', []);
try
  [d h] = mlrImageXform(args{:});
  r.outSize = size(d);
  r.qform = h.qform;
catch err
  r.error = err.message;
end

function writeStandIns(d)
% mrErrorDlg's stand-in: an error the section's try/catch records (mrTools' own stops in the
% debugger when the verbose preference is 'No')
mkdir(d);
fid = fopen(fullfile(d, 'mrErrorDlg.m'), 'w');
fprintf(fid, '%s\n', 'function mrErrorDlg(errstr)', ...
        '% mlrvol_check''s stand-in: an error the section records', ...
        'error(''mlrvol_check:mrErrorDlg'', ''%s'', errstr);');
fclose(fid);
clear mrErrorDlg

function b = readBytesIfFile(f)
b = [];
if isfile(f)
  fid = fopen(f, 'r');
  b = fread(fid, inf, 'uint8=>uint8');
  fclose(fid);
end

function restorePrefs(prefsFile, prefsExisted, prefsBytes)
if ~prefsExisted
  if isfile(prefsFile)
    delete(prefsFile);
    disp(sprintf('(mlrvol_check) Deleted %s, which mrTools made during the check', prefsFile));
  end
  return
end
if ~isequal(readBytesIfFile(prefsFile), prefsBytes)
  fid = fopen(prefsFile, 'w');
  if fid == -1
    warning('(mlrvol_check) Could not restore %s', prefsFile);
    return
  end
  fwrite(fid, prefsBytes, 'uint8');
  fclose(fid);
  disp(sprintf('(mlrvol_check) Restored %s as it was before', prefsFile));
end

function cleanUp(origDir, tmpDir, oldFigs, prefsFile, prefsExisted, prefsBytes, standIns)
cd(origDir);
if ~isempty(strfind(path, standIns)), rmpath(standIns); end
clear mrErrorDlg
global gParams
if ~isempty(gParams) && isfield(gParams, 'fignum')
  try, mrParamsClose; catch, end
end
newFigs = setdiff(findall(0, 'Type', 'figure'), oldFigs);
for i = 1:length(newFigs)
  try
    set(newFigs(i), 'CloseRequestFcn', 'closereq');
    delete(newFigs(i));
  catch
  end
end
timers = timerfindall;
for i = 1:numel(timers)
  try
    if strcmp(func2str(timers(i).TimerFcn), 'controlsTimer')
      stop(timers(i));
      delete(timers(i));
    end
  catch
  end
end
restorePrefs(prefsFile, prefsExisted, prefsBytes);
clear global mrDEFAULTS
clear global gMlrvolCheck
clear global gVol
clear global gMLRWarning
if isfolder(tmpDir), rmdir(tmpDir, 's'); end
