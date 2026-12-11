function render3d_check(sessionDir)
% render3d_check.m
%
%   usage: render3d_check(sessionDir)
%  purpose: MATLAB side of the validation of mrpytools' Plots > 3D Viewer (GLM_v2's renderIn3D;
%           plot/render3d.py and plot/voxelmesh.py). renderIn3D computes no isosurface: it draws
%           voxels -- an ROI's cube edges (Perimeter, Grid) or the outside faces of its voxels
%           (Opaque), the overlay's voxels as cubes (shared faces once, or not at all when
%           opaque) with their colours and alphas, the base's slices on the sides of the box
%           around the ROIs (or a surface base's inner and outer surfaces) -- and lights them
%           with two camlights. This script runs renderIn3D itself, as its menu item does (a
%           callback object whose guidata holds the view number), on a view of the example
%           session, uses its controls (their uicontrol callbacks; the view turned as rotate3d
%           turns it) and records what the figure then holds: the ROI patches' XData/YData/
%           ZData, the overlay patch's Vertices/Faces/FaceVertexCData/FaceVertexAlphaData, the
%           base surfaces' coordinates, colours and visibility, the lights, the axes, and the
%           arrays renderIn3D keeps in the figure's userdata. Three bases: the 0.7 mm anatomy
%           anat01_mr_0050, the left flat (rotated by 30 degrees) and the left surface of
%           mrLastView.mat; four ROIs: lV1 of mrLastView.mat and three in scan voxels (a single
%           voxel, an L of four, a ball of radius 3); the overlay co of Averages scan 1's corAnal
%           (then co and ph blended, then co with ph as its alpha overlay, then co with amp --
%           made setRangeToMax in memory -- as its alpha overlay, on the anatomy and on the
%           flat). Writes <this folder>/reference_render3d.mat for
%           tests/test_render3d_reference.py.
%
%           Read-only: no mrLoadRet window, nothing saved (corAnal is installed in memory with
%           viewSet newAnalysis, the ROIs with viewSet newROI, the bases with loadAnat and viewSet
%           newBase); the figures renderIn3D draws into are deleted again (not with closeGraphWin,
%           which writes the window's position into ~/.mrDefaults.mat). Every step that runs
%           renderIn3D's code is wrapped: an error there is recorded (ref.*.error, *Error fields)
%           and the run goes on -- some of renderIn3D's paths fail in recent MATLAB (its
%           azimuth/elevation boxes test isnumeric(handle); a flat base has no side slices for
%           setBaseVisibility). Recent MATLAB also removed the 'phong' lighting renderIn3D asks
%           for (renderIn3D.m:564, before its camlights, its controls and its final userdata):
%           the script probes it first (ref.probe) and, if it fails, runs renderIn3D with a
%           temporary lighting.m -- written to a folder of tempname, on the path for the run only
%           -- that makes 'phong' 'gouraud' (what phong lighting now is; ref.probe.lightingShim).
%           It also probes how an edit box stores the number renderIn3D gives as its String
%           (line 468); if not as that number's text, the alpha box gets num2str(alpha) and
%           recomputeOverlay runs again before anything is recorded (*.alphaStringConverted).
%           Run it with mrLoadRet not running. ref.meta (referenceMeta.m) records the MATLAB
%           version, the mrTools commit, the date and the arguments.
%
%   example (the example session's folder):
%     addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
%     render3d_check('<example session>')

if nargin < 1, help render3d_check; return; end
metaArgs = {sessionDir};
sessionDir = expandHome(sessionDir);
thisDir = fileparts(mfilename('fullpath'));
origDir = pwd;
oldFigs = findall(0, 'Type', 'figure');
cleanupObj = onCleanup(@() cleanUp(origDir, oldFigs)); %#ok<NASGU>

global MLR
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(render3d_check) Please quit mrLoadRet first (mrQuit), then run render3d_check again.');
end
if exist('renderIn3D', 'file') ~= 2
  error(['(render3d_check) renderIn3D (mrTools/mrLoadRet/Plugin/GLM_v2) is not on the MATLAB ' ...
         'path: addpath(genpath(''~/proj/mrTools'')) first.']);
end

ref = struct;
ref.meta = referenceMeta(mfilename, metaArgs);
ref.matlabVersion = version;
ref.date = datestr(now);
ref.sessionDir = sessionDir;
ref.prefs = struct;
prefNames = {'corticalDepthBins', 'defaultPrecision', 'interpMethod', 'overlayRangeBehaviour', ...
             'graphWindow'};
for i = 1:length(prefNames)
  ref.prefs.(prefNames{i}) = mrGetPref(prefNames{i});
end
% what this MATLAB makes of 'lighting phong' and of a number as an edit box's String; the
% temporary lighting.m (if one is needed) leaves the path at the end, whatever happens
[ref.probe, shimDir] = probeMatlab;
shimCleanup = onCleanup(@() removeShim(shimDir)); %#ok<NASGU>

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the view: Averages scan 1, its corAnal in memory, lV1 and three ROIs in scan voxels, the bases
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
v = openSession(sessionDir);
viewNum = viewGet(v, 'viewNum');
v = viewSet(v, 'curGroup', viewGet(v, 'groupNum', 'Averages'));
v = viewSet(v, 'curScan', 1);
corAnalFile = fullfile(sessionDir, 'Averages', 'corAnal', 'corAnal.mat');
d = dir(corAnalFile);
ref.corAnalFile = struct('bytes', d.bytes, 'datenum', d.datenum);
s = load(corAnalFile);
v = viewSet(v, 'newAnalysis', s.corAnal);
clear s
v = viewSet(v, 'curOverlay', 1);
l = load(fullfile(sessionDir, 'mrLastView.mat'), 'view');
v = viewSet(v, 'newROI', l.view.ROIs(1));
[gx, gy, gz] = ndgrid(97:103, 82:88, 37:43);
ball = [gx(:) gy(:) gz(:)]';
ball = ball(:, sum((ball - repmat([100; 85; 40], 1, size(ball, 2))).^2, 1) <= 9);
v = addScanROI(v, 'single', 'red', [95; 80; 35]);
v = addScanROI(v, 'ell', 'green', [88 89 88 88; 72 72 73 72; 30 30 30 31]);
v = addScanROI(v, 'ball', 'blue', ball);
v = viewSet(v, 'currentROI', 1);
v = viewSet(v, 'showROIs', 'all');
nROIs = viewGet(v, 'numberOfROIs');
ref.roiNames = cell(1, nROIs);
ref.roiScanCoords = cell(1, nROIs);
ref.syntheticROIs = cell(1, nROIs - 1);
for r = 1:nROIs
  ref.roiNames{r} = viewGet(v, 'roiName', r);
  ref.roiScanCoords{r} = getROICoordinates(v, r);
  if r > 1
    ref.syntheticROIs{r - 1} = viewGet(v, 'roi', r);
  end
end
ref.visibleROIs = viewGet(v, 'visibleROIs');
ref.clipAcrossOverlays = viewGet(v, 'clipAcrossOverlays');
ref.alpha = viewGet(v, 'alpha');
v = loadAnat(v, 'anat01_mr_0050.nii', fullfile(sessionDir, 'Anatomy'));
volBase = viewGet(v, 'currentBase');
v = loadAnat(v, findOne(fullfile(sessionDir, 'Anatomy'), '*_left_WM_Flat_77_44_114_Rad45.hdr'), ...
             fullfile(sessionDir, 'Anatomy'));
flatBase = viewGet(v, 'currentBase');
v = viewSet(v, 'rotate', 30);
v = viewSet(v, 'newBase', l.view.baseVolumes(1));
surfBase = viewGet(v, 'currentBase');
clear l
ref.baseNames = {viewGet(v, 'baseName', volBase), viewGet(v, 'baseName', flatBase), ...
                 viewGet(v, 'baseName', surfBase)};

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% A. the volume base, the overlay co: every control
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
v = viewSet(viewGet(viewNum, 'view'), 'curBase', volBase);
A = baseInfo(v);
[fig, A.error, A.seconds] = render(viewNum);
A.alphaStringConverted = fixAlphaString(fig, v);
A.initial = harvest(fig);
if ~isempty(fig)
  d = get(fig, 'userdata');
  pop = control(fig, 'popupmenu', 'Perimeter');
  set(pop, 'Value', 2); A.gridError = fire(pop); A.grid = harvestRois(fig);
  set(pop, 'Value', 3); A.opaqueError = fire(pop); A.opaque = harvestRois(fig);
  set(pop, 'Value', 1); fire(pop);
  mode = control(fig, 'popupmenu', 'Show all voxels');
  set(mode, 'Value', 2); A.allRoisError = fire(mode); A.allRois = harvestOverlay(fig);
  set(d.hRoiList, 'Value', [1 3]); A.roiListError = fire(d.hRoiList);
  A.roiList = harvestRois(fig);
  set(mode, 'Value', 3); A.selectedRoisError = fire(mode); A.selectedRois = harvestOverlay(fig);
  set(d.hRoiList, 'Value', 1:numel(get(d.hRoiList, 'String'))); fire(d.hRoiList);
  set(mode, 'Value', 1); fire(mode);
  set(d.hOverlayAlphaEdit, 'String', '0.5'); A.alphaError = fire(d.hOverlayAlphaEdit);
  A.alpha = harvestOverlay(fig);
  set(d.hOverlayAlphaEdit, 'String', '1'); fire(d.hOverlayAlphaEdit);
  set(d.hOverlayEditMin, 'String', '0.4'); A.clipError = fire(d.hOverlayEditMin);
  A.clip = harvestOverlay(fig);
  % the view turned as rotate3d turns it: view(), then its ActionPostCallback (changeView)
  A.turnError = turn(fig, 50.4, -20.6); A.turn = harvestBase(fig);
  rx = control(fig, 'checkbox', 'Reverse X Axis');
  set(rx, 'Value', 0); A.reverseError = fire(rx); A.reverse = harvestBase(fig);
  sb = control(fig, 'checkbox', 'Show Base');
  set(sb, 'Value', 0); A.hideBaseError = fire(sb); A.hideBase = harvestBase(fig);
  A.hideTurnError = turn(fig, 120, 10); A.hideTurn = harvestBase(fig);
  % the azimuth box, a uicontrol (changeView tests isnumeric(handle))
  set(d.hAzimuthEdit, 'String', '10'); A.azimuthBoxError = fire(d.hAzimuthEdit);
  A.azimuthBox = harvestBase(fig);
  closeFigure(fig);
end
ref.volume = A;
fprintf('(render3d_check) volume base done%s\n', errorNote(A.error));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% B. the volume base, co and ph blended
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
v = viewSet(viewGet(viewNum, 'view'), 'curOverlay', [1 3]);
B = baseInfo(v);
[fig, B.error, B.seconds] = render(viewNum);
B.alphaStringConverted = fixAlphaString(fig, v);
B.initial = harvestOverlay(fig);
if ~isempty(fig)
  d = get(fig, 'userdata');
  set(d.hOverlayAlphaEdit, 'String', '0.5'); B.alphaError = fire(d.hOverlayAlphaEdit);
  B.alpha = harvestOverlay(fig);
  set(d.hOverlayList, 'Value', 2); B.secondError = fire(d.hOverlayList);
  B.second = harvestOverlay(fig);
  closeFigure(fig);
end
v = viewSet(viewGet(viewNum, 'view'), 'curOverlay', 1); %#ok<NASGU>
ref.blend = B;
fprintf('(render3d_check) two overlays done%s\n', errorNote(B.error));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% F. the flat base (rotated by 30 degrees)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
v = viewSet(viewGet(viewNum, 'view'), 'curBase', flatBase);
F = baseInfo(v);
[fig, F.error, F.seconds] = render(viewNum);
F.alphaStringConverted = fixAlphaString(fig, v);
F.initial = harvest(fig);
if ~isempty(fig)
  pop = control(fig, 'popupmenu', 'Perimeter');
  set(pop, 'Value', 3); F.opaqueError = fire(pop); F.opaque = harvestRois(fig);
  closeFigure(fig);
end
ref.flat = F;
fprintf('(render3d_check) flat base done%s\n', errorNote(F.error));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% S. the surface base: its depths and alphas
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
v = viewSet(viewGet(viewNum, 'view'), 'curBase', surfBase);
S = baseInfo(v);
[fig, S.error, S.seconds] = render(viewNum);
S.alphaStringConverted = fixAlphaString(fig, v);
S.initial = harvest(fig);
if ~isempty(fig)
  d = get(fig, 'userdata');
  if isfield(d, 'hInnerSurfEdit')
    set(d.hInnerSurfEdit, 'String', '0.2'); S.innerDepthError = fire(d.hInnerSurfEdit);
    S.innerDepth = harvestSurfaces(fig);
    set(d.hOuterAlphaEdit, 'String', '0.5'); S.outerAlphaError = fire(d.hOuterAlphaEdit);
    S.outerAlpha = harvestSurfaces(fig);
  end
  closeFigure(fig);
end
ref.surface = S;
fprintf('(render3d_check) surface base done%s\n', errorNote(S.error));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% C. the volume base, co with ph as its alpha overlay
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
v = viewSet(viewGet(viewNum, 'view'), 'curBase', volBase);
v = viewSet(v, 'alphaOverlay', 3, 1);
C = baseInfo(v);
C.alphaOverlay = viewGet(v, 'alphaOverlay', 1);
C.alphaOverlayExponent = viewGet(v, 'alphaOverlayExponent', 1);
[fig, C.error, C.seconds] = render(viewNum);
C.alphaStringConverted = fixAlphaString(fig, v);
C.initial = harvestOverlay(fig);
if ~isempty(fig)
  d = get(fig, 'userdata');
  ua = control(fig, 'checkbox', 'Use Alpha Overlay');
  if ~isempty(ua)
    set(ua, 'Value', 0); C.noAlphaError = fire(ua); C.noAlpha = harvestOverlay(fig);
    set(ua, 'Value', 1); fire(ua);
  end
  if isfield(d, 'hAlphaOverlayEditMin')
    set(d.hAlphaOverlayEditMin, 'String', '3'); C.alphaClipError = fire(d.hAlphaOverlayEditMin);
    C.alphaClip = harvestOverlay(fig);
  end
  closeFigure(fig);
end
ref.alphaOverlay = C;
fprintf('(render3d_check) alpha overlay done%s\n', errorNote(C.error));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% D. co with amp -- made setRangeToMax in memory -- as its alpha overlay: renderIn3D narrows the
%    alpha range to amp's values over the whole scan (on the flat, the whole flat map at the
%    depths shown) before it keeps the voxels in the box (renderIn3D.m:305-312)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
D = struct('error', '');
try
  setOverlayColormapType(viewNum, 2, 'setRangeToMax');
  v = viewSet(viewGet(viewNum, 'view'), 'alphaOverlay', 2, 1);
  v = viewSet(v, 'curBase', volBase);
  D = baseInfo(v);
  D.error = '';
  D.alphaOverlay = viewGet(v, 'alphaOverlay', 1);
  D.alphaOverlayCtype = viewGet(v, 'overlayCtype', 2);
  D.alphaOverlayClip = viewGet(v, 'overlayClip', 2);
catch e
  D.error = e.message;
end
if isempty(D.error)
  [fig, D.error, D.seconds] = render(viewNum);
  D.alphaStringConverted = fixAlphaString(fig, v);
  D.initial = harvestOverlay(fig);
  closeFigure(fig);
  v = viewSet(viewGet(viewNum, 'view'), 'curBase', flatBase);
  D.flat = baseInfo(v);
  [fig, D.flat.error, D.flat.seconds] = render(viewNum);
  D.flat.alphaStringConverted = fixAlphaString(fig, v);
  D.flat.initial = harvestOverlay(fig);
  closeFigure(fig);
end
ref.rangeToMax = D;
fprintf('(render3d_check) setRangeToMax alpha overlay done%s\n', errorNote(D.error));

deleteView(viewGet(viewNum, 'view'));
clear global MLR

outFile = fullfile(thisDir, 'reference_render3d.mat');
save(outFile, 'ref', '-v7');
fprintf(['(render3d_check) wrote %s. Now run pytest tests/test_render3d_reference.py -s in ' ...
         '~/proj/mrPyTools.\n'], outFile);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% helpers
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [probe, shimDir] = probeMatlab
% how this MATLAB takes two things renderIn3D does: 'lighting phong' (renderIn3D.m:564; the
% 'phong' FaceLighting is removed in recent MATLAB, 'gouraud' is what it now is) and a number as
% an edit box's String (line 468). If 'lighting phong' fails, a temporary lighting.m makes it
% 'gouraud' for the run (shimDir: its folder, '' for none).
probe = struct('error', '', 'lightingPhongError', '', 'faceLightingAfterPhong', '', ...
               'lightingShim', 0, 'numericStringError', '', 'numericStringClass', '', ...
               'numericStringValue', []);
shimDir = '';
f = figure('Visible', 'off', 'HandleVisibility', 'off');
try
  ax = axes('Parent', f);
  p = patch('Parent', ax, 'XData', [0 1 0], 'YData', [0 0 1], 'ZData', [0 0 0], ...
            'FaceColor', 'r');
  try
    lighting(ax, 'phong');
    probe.faceLightingAfterPhong = char(get(p, 'FaceLighting'));
  catch e
    probe.lightingPhongError = e.message;
  end
  try
    h = uicontrol('Parent', f, 'Style', 'edit', 'String', 0.5);
    s = get(h, 'String');
    probe.numericStringClass = class(s);
    if ischar(s) || isstring(s)
      probe.numericStringValue = str2num(char(s)); %#ok<ST2NM>
    end
  catch e
    probe.numericStringError = e.message;
  end
catch e
  probe.error = e.message;
end
delete(f);
if ~isempty(probe.lightingPhongError)
  shimDir = makeLightingShim;
  probe.lightingShim = 1;
end

function shimDir = makeLightingShim
% a folder of tempname holding a lighting.m that runs 'lighting phong' as 'lighting gouraud',
% put on the path for the run (removeShim takes it away again)
shimDir = tempname;
mkdir(shimDir);
fid = fopen(fullfile(shimDir, 'lighting.m'), 'w');
fprintf(fid, '%s\n', ...
  'function lighting(varargin)', ...
  '% LIGHTING  written by render3d_check for its run, deleted after it: recent', ...
  '% MATLAB removed the ''phong'' lighting renderIn3D asks for (renderIn3D.m:564),', ...
  '% so it is run as ''gouraud'' (what phong lighting now is): the axes'' patches', ...
  '% and surfaces get that FaceLighting (meshes without faces that EdgeLighting),', ...
  '% as MATLAB''s lighting sets them.', ...
  'if nargin > 1, ax = varargin{1}; method = varargin{2};', ...
  'else, ax = gca; method = varargin{1}; end', ...
  'method = lower(char(method));', ...
  'if strcmp(method, ''phong''), method = ''gouraud''; end', ...
  'kids = [findobj(ax, ''Type'', ''surface''); findobj(ax, ''Type'', ''patch'')];', ...
  'for k = 1:numel(kids)', ...
  '  fc = get(kids(k), ''FaceColor'');', ...
  '  if strcmp(method, ''none'')', ...
  '    set(kids(k), ''FaceLighting'', ''none'', ''EdgeLighting'', ''none'');', ...
  '  elseif ischar(fc) && strcmp(fc, ''none'')', ...
  '    set(kids(k), ''FaceLighting'', ''none'', ''EdgeLighting'', method);', ...
  '  else', ...
  '    set(kids(k), ''FaceLighting'', method, ''EdgeLighting'', ''none'');', ...
  '  end', ...
  'end');
fclose(fid);
addpath(shimDir);

function removeShim(shimDir)
% the temporary lighting.m leaves the path and the disk
if isempty(shimDir), return; end
try
  rmpath(shimDir);
catch
end
clear('lighting');
try
  delete(fullfile(shimDir, 'lighting.m'));
  rmdir(shimDir);
catch
end

function converted = fixAlphaString(fig, v)
% renderIn3D gives its alpha box a number as String (renderIn3D.m:468: viewGet(v,'alpha')) and
% its first recomputeOverlay reads that box with str2num: if this MATLAB did not store the number
% as its text, the box gets num2str(alpha) and recomputeOverlay runs again, as an edit by the user
% would
converted = 0;
if isempty(fig) || ~ishandle(fig), return; end
try
  alpha = viewGet(v, 'alpha');
catch
  return
end
if isempty(alpha), return; end
d = get(fig, 'userdata');
if ~isstruct(d) || ~isfield(d, 'hOverlayAlphaEdit') || ~ishandle(d.hOverlayAlphaEdit), return; end
s = get(d.hOverlayAlphaEdit, 'String');
value = [];
if ischar(s) || isstring(s), value = str2num(char(s)); end %#ok<ST2NM>
if isempty(value) || value(1) ~= alpha(1)
  set(d.hOverlayAlphaEdit, 'String', num2str(alpha(1)));
  fire(d.hOverlayAlphaEdit);
  converted = 1;
end

function setOverlayColormapType(viewNum, overlayNum, ctype)
% overlays(overlayNum).colormapType of the view's current analysis, in memory only (viewSet has
% no parameter for it)
global MLR
analysisNum = viewGet(viewNum, 'currentAnalysis');
MLR.views{viewNum}.analyses{analysisNum}.overlays(overlayNum).colormapType = ctype;

function v = openSession(sessionDir)
% a view on the session, without a window (as scripts use mrTools)
cd(sessionDir);
clear global MLR
global MLR %#ok<NUSED>
v = newView;
if isempty(v), error('(render3d_check) could not open a view on %s', sessionDir); end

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

function info = baseInfo(v)
info = struct;
info.baseName = viewGet(v, 'baseName');
info.baseType = viewGet(v, 'baseType');
info.base2scan = viewGet(v, 'base2scan');
info.baseDims = viewGet(v, 'baseDims');
info.baseVoxelSize = viewGet(v, 'baseVoxelSize');
info.rotate = viewGet(v, 'rotate');
info.corticalDepth = viewGet(v, 'corticalDepth');
info.curOverlay = viewGet(v, 'curOverlay');
info.visibleROIs = viewGet(v, 'visibleROIs');

function [fig, err, seconds] = render(viewNum)
% renderIn3D as its menu item calls it, from a callback object whose guidata has the view
err = '';
fig = [];
h = figure('Visible', 'off', 'HandleVisibility', 'off');
guidata(h, struct('viewNum', viewNum));
t0 = clock;
try
  renderIn3D(h);
catch e
  err = e.message;
end
seconds = etime(clock, t0);
delete(h);
figs = findall(0, 'Type', 'figure');
for k = 1:numel(figs)
  if strncmp(get(figs(k), 'Name'), 'RenderRois3D', 12)
    fig = figs(k);
    return
  end
end

function err = fire(h, eventdata)
% the uicontrol's callback, as a click or an edit calls it
err = '';
if nargin < 2, eventdata = []; end
if isempty(h), err = 'no such control'; return; end
try
  cb = get(h, 'Callback');
  if iscell(cb)
    feval(cb{1}, h, eventdata, cb{2:end});
  elseif isa(cb, 'function_handle')
    feval(cb, h, eventdata);
  elseif ischar(cb) && ~isempty(cb)
    eval(cb);
  end
catch e
  err = e.message;
end

function err = turn(fig, az, el)
% the view turned with the mouse: view(), then rotate3d's ActionPostCallback (changeView)
err = '';
try
  d = get(fig, 'userdata');
  view(d.hMainAxis, az, el);
  err = fire(d.hAzimuthSlider, struct('Axes', d.hMainAxis));
catch e
  err = e.message;
end

function h = control(fig, style, str)
% the uicontrol of this style whose String (its first entry) starts with str
h = [];
c = findobj(fig, 'Type', 'uicontrol', 'Style', style);
for k = 1:numel(c)
  s = get(c(k), 'String');
  if iscell(s), s = s{1}; end
  if ischar(s) && strncmp(s, str, length(str))
    h = c(k);
    return
  end
end

function s = harvest(fig)
% everything the figure shows
s = struct('error', '');
if isempty(fig) || ~ishandle(fig)
  s.error = 'no figure';
  return
end
try
  s.axes = harvestBase(fig);
  s.rois = harvestRois(fig);
  s.overlay = harvestOverlay(fig);
  s.surfaces = harvestSurfaces(fig);
catch e
  s.error = e.message;
end

function s = harvestBase(fig)
% the axes, the lights and the base slices (coordinates, colours, which are shown)
s = struct('error', '');
try
  d = get(fig, 'userdata');
  ax = d.hMainAxis;
  s.name = get(fig, 'Name');
  s.daspect = get(ax, 'DataAspectRatio');
  s.xdir = char(get(ax, 'XDir'));
  [az, el] = view(ax);
  s.view = [az el];
  s.xlim = get(ax, 'XLim'); s.ylim = get(ax, 'YLim'); s.zlim = get(ax, 'ZLim');
  s.cameraPosition = get(ax, 'CameraPosition');
  s.cameraTarget = get(ax, 'CameraTarget');
  s.cameraUpVector = get(ax, 'CameraUpVector');
  lt = findobj(ax, 'Type', 'light');
  s.lightPositions = zeros(numel(lt), 3);
  s.lightStyles = cell(1, numel(lt));
  for k = 1:numel(lt)
    s.lightPositions(k, :) = get(lt(k), 'Position');
    s.lightStyles{k} = char(get(lt(k), 'Style'));
  end
  if isfield(d, 'hAzimuthSlider')
    s.sliders = [get(d.hAzimuthSlider, 'Value') get(d.hElevationSlider, 'Value')];
  end
  s.slices = {};
  if isfield(d, 'hSurface')
    for i = 1:size(d.hSurface, 1)
      for j = 1:size(d.hSurface, 2)
        h = d.hSurface(i, j);
        b = struct('dim', i, 'side', j, 'valid', double(isgraphics(h)));
        if b.valid
          b.x = get(h, 'XData'); b.y = get(h, 'YData'); b.z = get(h, 'ZData');
          b.cdata = get(h, 'CData'); b.visible = char(get(h, 'Visible'));
        end
        s.slices{end + 1} = b;
      end
    end
  end
catch e
  s.error = e.message;
end

function s = harvestRois(fig)
% each ROI patch's data (2 x n edges, or 4 x n faces) and whether it is shown
s = struct('error', '');
try
  d = get(fig, 'userdata');
  n = 0;
  if isfield(d, 'hRoi'), n = numel(d.hRoi); end
  s.x = cell(1, n); s.y = cell(1, n); s.z = cell(1, n);
  s.visible = cell(1, n); s.color = cell(1, n);
  for k = 1:n
    h = d.hRoi(k);
    if isgraphics(h)
      s.x{k} = get(h, 'XData'); s.y{k} = get(h, 'YData'); s.z{k} = get(h, 'ZData');
      s.visible{k} = char(get(h, 'Visible')); s.color{k} = get(h, 'EdgeColor');
    end
  end
  if isfield(d, 'roiIsEmpty'), s.roiIsEmpty = double(d.roiIsEmpty); end
catch e
  s.error = e.message;
end

function s = harvestOverlay(fig)
% the overlay patch and the arrays renderIn3D keeps for it
s = struct('error', '');
if isempty(fig) || ~ishandle(fig)
  s.error = 'no figure';
  return
end
try
  d = get(fig, 'userdata');
  s.name = get(fig, 'Name');
  if isfield(d, 'hOverlay') && isgraphics(d.hOverlay)
    s.vertices = get(d.hOverlay, 'Vertices');
    s.faces = get(d.hOverlay, 'Faces');
    s.cdata = get(d.hOverlay, 'FaceVertexCData');
    s.alpha = get(d.hOverlay, 'FaceVertexAlphaData');
    s.visible = char(get(d.hOverlay, 'Visible'));
  end
  fields = {'overlayScanCoords', 'overlayData', 'overlayMaskData', 'overlayAlpha', ...
            'overlayAlphaData', 'overlayAlphaMaskData', 'overlayRGB', 'cubesScanCoords', ...
            'cubesAlphaData', 'cubesRGB', 'overlayAllRoisIndex', 'overlayRoiIndex', ...
            'overlayClip', 'overlayCurrentClip', 'alphaOverlayList', 'alphaOverlayClip', ...
            'base2scan', 'roiSize', 'nOverlays'};
  s.d = struct;
  for k = 1:numel(fields)
    if isfield(d, fields{k})
      val = d.(fields{k});
      if islogical(val), val = double(val); end
      s.d.(fields{k}) = val;
    end
  end
catch e
  s.error = e.message;
end

function s = harvestSurfaces(fig)
% a surface base's two patches
s = struct('error', '');
try
  d = get(fig, 'userdata');
  names = {'hInnerSurface', 'hOuterSurface'};
  for k = 1:2
    if isfield(d, names{k}) && isgraphics(d.(names{k}))
      h = d.(names{k});
      p = struct;
      p.vertices = get(h, 'Vertices');
      p.faces = get(h, 'Faces');
      p.cdata = get(h, 'FaceVertexCData');
      p.alpha = get(h, 'FaceAlpha');
      p.visible = char(get(h, 'Visible'));
      s.(names{k}(2:end)) = p;
    end
  end
catch e
  s.error = e.message;
end

function closeFigure(fig)
% the graph figure goes (not with closeGraphWin, which saves its position in ~/.mrDefaults.mat);
% forgetting it in MLR and deleting it are tried separately
global MLR
try
  if isfield(MLR, 'graphFigure') && ~isempty(MLR.graphFigure)
    MLR.graphFigure = MLR.graphFigure(MLR.graphFigure ~= fig);
  end
catch
end
try
  if ~isempty(fig) && ishandle(fig)
    set(fig, 'CloseRequestFcn', 'closereq');
    delete(fig);
  end
catch
end

function cleanUp(origDir, oldFigs)
cd(origDir);
newFigs = setdiff(findall(0, 'Type', 'figure'), oldFigs);
for i = 1:length(newFigs)
  try
    set(newFigs(i), 'CloseRequestFcn', 'closereq');
    delete(newFigs(i));
  catch
  end
end

function s = errorNote(err)
if isempty(err)
  s = '';
else
  s = sprintf(' (renderIn3D: %s)', err);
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
  error('(render3d_check) %d files match %s in %s: exactly one expected', numel(d), pattern, ...
        folder);
end
name = d(1).name;
