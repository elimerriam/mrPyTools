function flatviewer_check(surfRelaxDir, sessionDir)
% flatviewer_check.m
%
%   usage: flatviewer_check(surfRelaxDir, [sessionDir])
%  purpose: MATLAB side of the validation of mrpytools' mrFlatViewer for a patch given by a start
%           point and a radius -- makeFlat's 3-D viewer (src/mrpytools/plot/viewers.py: FlatViewer's
%           radius branch, make_flat_from_radius; analysis/makeflat.py flat_viewer_radius_params).
%           Writes <this folder>/reference_flatviewer.mat for tests/test_flatviewer_reference.py:
%           A. makeFlatFromRadius -- mrFlatViewer.m's subfunction, copied verbatim for the calls into
%              a temporary function file -- on the example subject's left white matter surface: a
%              start point near vertex 5000 with radius 75 (and the distance of every vertex from
%              the start vertex), the radius 45 without a new start point
%              (makeFlatFromRadius(flat,45): the distances kept), a start point near vertex 100000
%              with 45, a given world point with 30.5, the radius 1; a start point on the right
%              hemisphere with 60. For each: the start vertex, the start point, patch2parent, tris
%              and the counts.
%           B. (with the example session) mrFlatViewer itself, called as makeFlat calls it --
%              mrFlatViewer(flat, outer, inner, curv, anat, viewNum) with flat.path,
%              flat.parentSurfaceName, flat.startPoint and flat.radius -- on a view of the session
%              without a window: Averages scan 1 with its corAnal installed in memory (overlay co),
%              ROI lV1 of mrLastView.mat, and as the current base the left flat base
%              *_left_WM_Flat_77_44_114_Rad45 (start point [78 45 115], the click of
%              tests/test_makeflat.py) or mrLastView.mat's left surface base (the base coordinates
%              of vertex 5000). A timer polls until the dialog 'Set parameters for flat patch'
%              waits in uiwait, harvests the figure (the patches' Vertices / Faces /
%              FaceVertexCData, the axes' View, CameraUpVector, X/Y/ZDir and title, the sliders,
%              the 3-D anatomy's image and dots) and the dialog's fields (mrParamsGet), then drives
%              whichSurface, patchColoring, displayROIs, radius, x, y and the horizontal slider
%              through the dialog's own callbacks -- the field set, then mrParamsDialog's
%              buttonHandler, as a typed value and Return run it; the slider set, then
%              mrFlatViewer('hSlider'), its Callback; last, an angle typed into the slider's text
%              box, mrFlatViewer('edit'): editHandler, which in the patch view of a radius patch
%              draws anatomy slice hPos -- harvesting after each step, and ends with Cancel: what
%              mrParamsDialog's cancelHandler does (gParams.ok = 0, uiresume), with the dialog's
%              figure named -- cancelHandler itself (mrParamsClose(0)) resumes the current figure,
%              which every drawing step has made the graph window (dispSurface / dispVolume:
%              figure(gFlatViewer.f)), so MATLAB would wait for a button press. A second timer
%              cancels a dialog that is still open once the steps are done or the first timer
%              has given up, and any dialog after 10 minutes: no path leaves MATLAB waiting. Never
%              OK: makeFlat's flattening is never reached and no patch file is written.
%           C. mrFlatViewer of a real flat -- the example subject's
%              *_left_WM_Flat_77_44_114_Rad45.off, called with the patch alone, as importFlatOFF
%              calls it -- driven the same way
%              through whichSurface Patch, 3D Anatomy, Inner (White matter) surface, Patch and
%              the colouring Rostral in red, recording after each the axes' View, YDir, XDir,
%              CameraUpVector (and its mode, CameraPosition / Target), NextPlot and the state:
%              the views the port models (imagesc(0) on axes held since the 3-D anatomy view), not
%              yet checked against MATLAB. Without the session parts A and C run.
%           Read-only: nothing is saved into the session or the surfRelax folder (the view is
%           made with newView in memory and deleted; the function file goes to a folder of
%           tempname, removed at the end); the figures are closed; ~/.mrDefaults.mat, which
%           mrParamsDialog's closeHandler writes (figure positions), is put back as it was --
%           deleted if the check made it -- and MATLAB's preferences in memory (the global
%           mrDEFAULTS) are cleared. mrErrorDlg is a stand-in that raises its error during the
%           script (mrTools' own stops in the debugger when the verbose preference is 'No'). A
%           part that fails is recorded with its error message (its Python tests skip with it).
%           Run it with mrLoadRet not running; it takes a minute or two (each of the three
%           dialogs waits a moment, then closes by itself -- do not press its buttons).
%           ref.meta (referenceMeta.m) records the MATLAB version and the mrTools commit for
%           validation/reference_manifest.json.
%
%           The files and bases named by the subject's ID are found by the rest of their names
%           (*_left_WM.off, *_right_WM.off, *_left_GM.off, *_left_Curv.vff, *_mprage_pp.hdr and
%           *_left_WM_Flat_77_44_114_Rad45.off in surfRelaxDir, *_left_WM_Flat_77_44_114_Rad45.hdr
%           in the session's Anatomy, *_left_WM among the bases of mrLastView.mat): exactly one
%           must match each.
%
%   example (the example subject's surfRelax folder, and the example session's folder):
%     addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
%     flatviewer_check('<example subject's surfRelax>', '<example session>')

if nargin < 1, help flatviewer_check; return; end
if nargin < 2, sessionDir = ''; end
metaArgs = {surfRelaxDir};
if ~isempty(sessionDir), metaArgs{end+1} = sessionDir; end
surfRelaxDir = expandHome(surfRelaxDir);
sessionDir = expandHome(sessionDir);
thisDir = fileparts(mfilename('fullpath'));
origDir = pwd;
tmpDir = tempname;
mkdir(tmpDir);
oldFigs = findall(0, 'Type', 'figure');
prefsFile = mrDefaultsFilename;
prefsExisted = isfile(prefsFile);
prefsBytes = readBytesIfFile(prefsFile);
cleanupObj = onCleanup(@() cleanUp(origDir, tmpDir, oldFigs, prefsFile, prefsExisted, ...
                                   prefsBytes)); %#ok<NASGU>

global MLR
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(flatviewer_check) Please quit mrLoadRet first (mrQuit), then run flatviewer_check again.');
end
needed = {'mrFlatViewer', 'loadSurfOFF', 'findConnectionMatrix', 'find3DNeighbourDists', ...
          'assignToNearest', 'dijkstra', 'mrParamsDialog', 'mrParamsGet'};
for i = 1:length(needed)
  if ~exist(needed{i}, 'file')
    error(['(flatviewer_check) %s is not on the MATLAB path: addpath(genpath(''~/proj/mrTools'')) ' ...
           'first.'], needed{i});
  end
end
if isempty(dir(fullfile(surfRelaxDir, '*_left_WM.off')))
  error('(flatviewer_check) %s has no *_left_WM.off: give the example subject''s surfRelax folder.', ...
        surfRelaxDir);
end

ref = struct;
ref.meta = referenceMeta(mfilename, metaArgs);
ref.matlabVersion = version;
ref.date = datestr(now);
ref.surfRelaxDir = surfRelaxDir;
ref.sessionDir = sessionDir;
ref.which = struct('dijkstra', which('dijkstra'), 'assignToNearest', which('assignToNearest'), ...
                   'mrFlatViewer', which('mrFlatViewer'));
ref.prefs = struct;
prefNames = {'graphWindow', 'selectedROIColor', 'verbose', 'interpMethod', 'colorBlending'};
for i = 1:length(prefNames)
  ref.prefs.(prefNames{i}) = mrGetPref(prefNames{i});
end

% mrTools' mrErrorDlg stops in the debugger (keyboard) when the verbose preference is 'No', and no
% try/catch catches that: a stand-in that raises the error is on the path for the whole script
errorStubDir = fullfile(tmpDir, 'errorstub');
writeLines(fullfile(errorStubDir, 'mrErrorDlg.m'), {
  'function mrErrorDlg(errstr)'
  '% flatviewer_check''s stand-in: an error the part''s try/catch records'
  'error(''flatviewer_check:mrErrorDlg'', ''%s'', errstr);'});
addpath(errorStubDir);
clear mrErrorDlg

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% A. makeFlatFromRadius
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
a = struct('error', '');
try
  radiusDir = fullfile(tmpDir, 'radius');
  writeRadiusFunction(radiusDir);
  addpath(radiusDir);
  clear flatviewerCheckFromRadius
  % the white matter surfaces (<subject>_left_WM.off, <subject>_right_WM.off) and their names
  leftWM = findOne(surfRelaxDir, '*_left_WM.off');
  rightWM = findOne(surfRelaxDir, '*_right_WM.off');
  [~, leftWMName] = fileparts(leftWM);
  [~, rightWMName] = fileparts(rightWM);
  wm = loadSurfOFF(fullfile(surfRelaxDir, leftWM));
  rh = loadSurfOFF(fullfile(surfRelaxDir, rightWM));
  a.nLeft = wm.Nvtcs;
  a.nRight = rh.Nvtcs;
  points = {wm.vtcs(5000,:) + [0.3 -0.2 0.4], [], wm.vtcs(100000,:) + [-0.6 0.1 0.2], ...
            [76 43 113], [], rh.vtcs(7000,:) + [0.25 0.25 -0.5]};
  radii = [75 45 45 30.5 1 60];
  a.points = points;
  a.radii = radii;
  a.cases = cell(1, numel(radii));
  flat = [];
  for k = 1:numel(radii)
    c = struct('error', '');
    try
      if k == 1
        flat = flatviewerCheckFromRadius(struct('path', surfRelaxDir), radii(k), points{k}, ...
                                         leftWMName);
      elseif k == 6
        flat = flatviewerCheckFromRadius(struct('path', surfRelaxDir), radii(k), points{k}, ...
                                         rightWMName);
      elseif isempty(points{k})
        flat = flatviewerCheckFromRadius(flat, radii(k));              % setFlatRadius' call
      else
        flat = flatviewerCheckFromRadius(flat, radii(k), points{k});   % setFlatStartPoint's
      end
      c = radiusCase(flat, k == 1);
    catch err
      c.error = getReport(err, 'extended', 'hyperlinks', 'off');
    end
    a.cases{k} = c;
  end
  fprintf('(flatviewer_check) A. makeFlatFromRadius done\n');
catch err
  a.error = getReport(err, 'extended', 'hyperlinks', 'off');
  fprintf('(flatviewer_check) A. failed: %s\n', err.message);
end
ref.a = a;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% B. mrFlatViewer as makeFlat calls it, driven through its dialog's callbacks
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
b = struct('error', '');
if isempty(sessionDir)
  b.error = 'no session given: part B needs a view (mrFlatViewer converts the start point with viewGet(viewNum,''basexform''))';
else
  try
    v = openSession(sessionDir);
    viewNum = viewGet(v, 'viewNum');
    v = viewSet(v, 'curGroup', viewGet(v, 'groupNum', 'Averages'));
    v = viewSet(v, 'curScan', 1);
    corAnalFile = fullfile(sessionDir, 'Averages', 'corAnal', 'corAnal.mat');
    d = dir(corAnalFile);
    b.corAnalFile = struct('bytes', d.bytes, 'datenum', d.datenum);
    s = load(corAnalFile);
    v = viewSet(v, 'newAnalysis', s.corAnal);
    clear s
    v = viewSet(v, 'curOverlay', 1);
    l = load(fullfile(sessionDir, 'mrLastView.mat'), 'view');
    v = viewSet(v, 'newROI', l.view.ROIs(1));
    v = viewSet(v, 'currentROI', 1);
    v = viewSet(v, 'showROIs', 'all');
    b.alpha = viewGet(v, 'alpha');
    b.roiName = viewGet(v, 'roiName', 1);
    v = loadAnat(v, findOne(fullfile(sessionDir, 'Anatomy'), '*_left_WM_Flat_77_44_114_Rad45.hdr'), ...
                 fullfile(sessionDir, 'Anatomy'));
    flatBase = viewGet(v, 'currentBase');
    lastNames = {l.view.baseVolumes.name};
    v = viewSet(v, 'newBase', l.view.baseVolumes(strcmp(lastNames, oneName(lastNames, '*_left_WM'))));
    surfBase = viewGet(v, 'currentBase');
    clear l
    b.baseNames = {viewGet(v, 'baseName', flatBase), viewGet(v, 'baseName', surfBase)};
    leftWM = findOne(surfRelaxDir, '*_left_WM.off');
    flat = struct('path', surfRelaxDir, 'parentSurfaceName', leftWM, ...
                  'startPoint', [], 'radius', 75);
    files = {findOne(surfRelaxDir, '*_left_GM.off'), leftWM, ...
             findOne(surfRelaxDir, '*_left_Curv.vff'), findOne(surfRelaxDir, '*_mprage_pp.hdr')};
    % B1. the flat base, clicked at [78 45 115]
    v = viewSet(viewGet(viewNum, 'view'), 'curBase', flatBase);
    flat.startPoint = [78 45 115];
    steps = {{'edit', 'radius', 45}, {'edit', 'x', 87}, {'popup', 'whichSurface', 'Patch'}, ...
             {'popup', 'patchColoring', 'Rostral in red'}, {'slider', 'h', 30}, ...
             {'popup', 'patchColoring', 'Compressed areas in red'}, ...
             {'popup', 'patchColoring', 'Uniform'}, {'popup', 'whichSurface', '3D Anatomy'}, ...
             {'popup', 'whichSurface', 'Patch'}, {'popup', 'patchColoring', 'Dorsal in red'}, ...
             {'edit', 'radius', 30}, {'popup', 'whichSurface', 'Inner (White matter) surface'}, ...
             {'popup', 'patchColoring', 'Current overlay'}, {'checkbox', 'displayROIs', 1}, ...
             {'popup', 'patchColoring', 'Current overlay with patch'}, ...
             {'popup', 'whichSurface', 'Patch'}, {'edit', 'y', 40}, ...
             {'slidertext', 'h', 30}};
    b.flatCase = runViewer([{flat} files {viewNum}], steps, false);
    b.flatCase.startPoint = flat.startPoint;
    fprintf('(flatviewer_check) B1. the flat base done\n');
    % B2. the left surface base, clicked at vertex 5000's base coordinates
    v = viewSet(viewGet(viewNum, 'view'), 'curBase', surfBase);
    cm = viewGet(v, 'baseCoordMap');
    inner = reshape(cm.innerCoords, [], 3);
    flat.startPoint = inner(5000, :);
    b.surfCase = runViewer([{flat} files {viewNum}], {{'popup', 'whichSurface', 'Patch'}}, ...
                           false);
    b.surfCase.startPoint = flat.startPoint;
    fprintf('(flatviewer_check) B2. the surface base done\n');
    deleteView(viewGet(viewNum, 'view'));
  catch err
    b.error = getReport(err, 'extended', 'hyperlinks', 'off');
    fprintf('(flatviewer_check) B. failed: %s\n', err.message);
  end
end
ref.b = b;
clear global MLR
clear global gFlatViewer

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% C. mrFlatViewer of a real flat: the views after the 3-D anatomy (held axes)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
c = struct('error', '');
try
  % (out of any session folder: with mrLoadRet not running, selectGraphWin's mrGlobals starts an
  % MLR of the current directory, reading an mrSession.mat it finds there)
  cd(tmpDir);
  realFlat = fullfile(surfRelaxDir, findOne(surfRelaxDir, '*_left_WM_Flat_77_44_114_Rad45.off'));
  if ~isfile(realFlat)
    error('(flatviewer_check) %s is missing', realFlat);
  end
  c.flatFile = realFlat;
  steps = {{'popup', 'whichSurface', 'Patch'}, {'popup', 'whichSurface', '3D Anatomy'}, ...
           {'popup', 'whichSurface', 'Inner (White matter) surface'}, ...
           {'popup', 'whichSurface', 'Patch'}, {'popup', 'patchColoring', 'Rostral in red'}};
  c.realFlat = runViewer({realFlat}, steps, true);
  fprintf('(flatviewer_check) C. the real flat done\n');
catch err
  c.error = getReport(err, 'extended', 'hyperlinks', 'off');
  fprintf('(flatviewer_check) C. failed: %s\n', err.message);
end
ref.c = c;
clear global MLR
clear global gFlatViewer

outFile = fullfile(thisDir, 'reference_flatviewer.mat');
save(outFile, 'ref', '-v7');
fprintf('(flatviewer_check) wrote %s. Now run pytest tests/test_flatviewer_reference.py -rs in ~/proj/mrPyTools.\n', outFile);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% part A helpers
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function writeRadiusFunction(d)
% mrFlatViewer.m's subfunction makeFlatFromRadius as a function file of its own (renamed), so that
% it can be called with given start points and radii
if ~exist(d, 'dir'), mkdir(d); end
src = fileread(which('mrFlatViewer'));
k = strfind(src, 'function flat = makeFlatFromRadius(flat,radius,startPoint,surfFileName)');
e = strfind(src, 'function setFlatRadius(params)');
if isempty(k) || isempty(e) || e(1) < k(1)
  error('(flatviewer_check) mrFlatViewer.m has no makeFlatFromRadius subfunction where expected');
end
body = src(k(1):e(1)-1);
body = strrep(body, 'makeFlatFromRadius', 'flatviewerCheckFromRadius');
fid = fopen(fullfile(d, 'flatviewerCheckFromRadius.m'), 'w');
fprintf(fid, '%s', body);
fclose(fid);

function c = radiusCase(flat, withDistance)
% what the port compares of a radius flat (not the parent surface nor its distance matrix)
c = struct('error', '');
c.startVertex = flat.startVertex;
c.startPoint = flat.startPoint;
c.radius = flat.radius;
c.parentSurfaceName = flat.parentSurfaceName;
c.nParent = flat.nParent;
c.patch2parent = flat.patch2parent;
c.Nvtcs = flat.Nvtcs;
c.tris = flat.tris;
c.Ntris = flat.Ntris;
c.Nedges = flat.Nedges;
c.nPatch = flat.nPatch;
c.vtcsSize = size(flat.vtcs);
c.vtcsFirst = flat.vtcs(1:min(5, end), :);
if withDistance
  c.distance = flat.distance;
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% part B helpers
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function v = openSession(sessionDir)
% a view on the session, without a window (as scripts use mrTools)
cd(sessionDir);
clear global MLR
global MLR %#ok<NUSED>
v = newView;
if isempty(v), error('(flatviewer_check) could not open a view on %s', sessionDir); end

function r = runViewer(args, steps, light)
% mrFlatViewer(args{:}) -- its modal dialog waits in uiwait (mrParamsDialog.m:472) -- while a timer
% runs ``steps`` through the dialog's own callbacks, harvests after each (``light``: the axes' view
% and the state only) and ends the dialog with Cancel (cancelDialog; never OK). The timer ticks
% every 0.2 s (up to 180 s) until the dialog waits (dialogReady), then stops and runs the steps: a
% tick that comes while mrFlatViewer is still loading or making the dialog returns at once, so
% that the set-up can go on (MATLAB runs one callback at a time: a callback that waited there would
% wait for ever). A second timer, the watchdog (every 2 s), cancels a dialog still open once the
% steps are done (a Cancel that did not take) or the first timer has given up, and any dialog 10
% minutes after the start whatever the first timer is doing: no path leaves MATLAB waiting.
global gFlatviewerCheck
gFlatviewerCheck = struct('error', '', 'steps', {steps}, 'out', {{}}, 'initial', [], ...
                          'names', {{}}, 'ready', false, 'busy', false, 'done', false, ...
                          'light', logical(light), 'cancels', 0, 'watchdogCancels', 0, ...
                          'started', tic);
t = timer('Tag', 'flatviewer_check', 'StartDelay', 1, 'Period', 0.2, ...
          'ExecutionMode', 'fixedSpacing', 'BusyMode', 'drop', 'TasksToExecute', 900, ...
          'TimerFcn', @viewerTimer);
w = timer('Tag', 'flatviewer_check', 'StartDelay', 5, 'Period', 2, ...
          'ExecutionMode', 'fixedSpacing', 'BusyMode', 'drop', 'TimerFcn', @watchdogTimer);
start(t);
start(w);
r = struct('error', '');
try
  r.retval = mrFlatViewer(args{:});
catch err
  r.error = getReport(err, 'extended', 'hyperlinks', 'off');
end
stopTimers([t w]);
r.timerError = gFlatviewerCheck.error;
r.ready = gFlatviewerCheck.ready;
r.cancels = gFlatviewerCheck.cancels;
r.watchdogCancels = gFlatviewerCheck.watchdogCancels;
r.names = gFlatviewerCheck.names;
r.initial = gFlatviewerCheck.initial;
r.steps = gFlatviewerCheck.out;
r.stepList = steps;
clear global gFlatviewerCheck

function stopTimers(ts)
for i = 1:numel(ts)
  try, stop(ts(i)); catch, end
  try, delete(ts(i)); catch, end
end

function tf = dialogReady
% whether mrFlatViewer's dialog is made and waiting: its OK button exists and its KeyPressFcn is
% set -- the last thing mrParamsDialog does before uiwait (mrParamsDialog.m:466-472)
global gParams
tf = false;
if isempty(gParams) || ~isstruct(gParams) || ~isfield(gParams, 'varinfo') || ...
    ~isfield(gParams, 'okButton') || ~isfield(gParams, 'fignum') || isempty(gParams.fignum)
  return
end
if ~ishandle(gParams.okButton) || ~ishandle(gParams.fignum(1))
  return
end
tf = ~isempty(get(gParams.fignum(1), 'KeyPressFcn'));

function n = cancelDialog
% the dialog's Cancel as mrParamsDialog's cancelHandler does it -- gParams.ok = 0, uiresume
% (mrParamsDialog.m:877-890) -- with the dialog's figure named: cancelHandler, and so
% mrParamsClose(0), resumes the *current* figure, which every drawing step has made the graph
% window (mrFlatViewer.m dispSurface / dispVolume: figure(gFlatViewer.f)), while mrParamsDialog
% waits in uiwait on its own figure (made current at mrParamsDialog.m:463) -- MATLAB would wait
% for a button press. The current figure is resumed too (harmless when it is not waiting).
% Returns 1 if there was a dialog to cancel, else 0.
global gParams
n = 0;
if isempty(gParams) || ~isstruct(gParams) || ~isfield(gParams, 'fignum') || isempty(gParams.fignum)
  return
end
n = 1;
gParams.ok = 0;
try
  if ishandle(gParams.fignum(1)), uiresume(gParams.fignum(1)); end
catch
end
try
  f = get(groot, 'CurrentFigure');            % (gcf would make a figure when there is none)
  if ~isempty(f), uiresume(f); end
catch
end

function viewerTimer(t, varargin)
global gFlatviewerCheck
ready = false;
try
  ready = dialogReady;
catch
end
if ~ready
  try
    if get(t, 'TasksExecuted') >= get(t, 'TasksToExecute')
      gFlatviewerCheck.error = '(flatviewer_check) the dialog did not come up within 180 s';
      gFlatviewerCheck.done = true;           % (the watchdog cancels it if it comes up later)
    end
  catch
  end
  return
end
try, stop(t); catch, end
gFlatviewerCheck.ready = true;
gFlatviewerCheck.busy = true;
try
  runSteps;
catch err
  gFlatviewerCheck.error = [gFlatviewerCheck.error ' / ' ...
                            getReport(err, 'extended', 'hyperlinks', 'off')];
end
gFlatviewerCheck.busy = false;
gFlatviewerCheck.done = true;
% Cancel (never OK: makeFlat would go on to flatten and write the patch)
gFlatviewerCheck.cancels = gFlatviewerCheck.cancels + cancelDialog;

function watchdogTimer(w, varargin)
% ends a dialog the steps' timer has left open: once the steps are done (a Cancel that did not
% take) or the steps' timer gave up, and any dialog 10 minutes after the start
global gFlatviewerCheck
try
  if isempty(gFlatviewerCheck) || ~isstruct(gFlatviewerCheck), return, end
  late = toc(gFlatviewerCheck.started) > 600;
  if ~late && (gFlatviewerCheck.busy || ~gFlatviewerCheck.done), return, end
  n = cancelDialog;
  gFlatviewerCheck.watchdogCancels = gFlatviewerCheck.watchdogCancels + n;
  if n && late && ~gFlatviewerCheck.done && gFlatviewerCheck.watchdogCancels == 1
    gFlatviewerCheck.error = [gFlatviewerCheck.error ...
                              ' / (flatviewer_check) the dialog was cancelled after 10 minutes'];
  end
catch
end

function runSteps
% the steps through the dialog's callbacks, the dialog's fields and the figure harvested before
% the first and after each
global gFlatviewerCheck
global gParams
gFlatviewerCheck.names = cellfun(@(x) x.name, gParams.varinfo, 'UniformOutput', false);
try
  gFlatviewerCheck.initial = harvestViewer(struct('action', 'initial', 'name', '', ...
                                                  'value', [], 'error', ''));
catch err
  gFlatviewerCheck.initial = struct('action', 'initial', 'name', '', 'value', [], ...
                                    'error', getReport(err, 'extended', 'hyperlinks', 'off'));
end
for k = 1:length(gFlatviewerCheck.steps)
  step = gFlatviewerCheck.steps{k};
  st = struct('action', step{1}, 'name', step{2}, 'value', step{3}, 'error', '');
  try
    switch step{1}
      case 'edit'
        editField(step{2}, step{3});
      case 'popup'
        choosePopup(step{2}, step{3});
      case 'checkbox'
        editField(step{2}, step{3});
      case 'slider'
        moveSlider(step{2}, step{3});
      case 'slidertext'
        typeSliderText(step{2}, step{3});
    end
  catch err
    st.error = getReport(err, 'extended', 'hyperlinks', 'off');
  end
  try
    st = harvestViewer(st);
  catch err
    st.harvestError = getReport(err, 'extended', 'hyperlinks', 'off');
  end
  gFlatviewerCheck.out{end+1} = st;
end

function k = fieldIndex(name)
global gParams
names = cellfun(@(x) x.name, gParams.varinfo, 'UniformOutput', false);
k = find(strcmp(names, name));
if isempty(k), error('(flatviewer_check) the dialog has no field %s', name); end

function editField(name, value)
% ``value`` typed into the dialog's field ``name`` (a checkbox ticked), then its callback
% (mrParamsDialog's buttonHandler, as Return in the field runs it)
global gParams
k = fieldIndex(name);
h = gParams.ui.varentry{k}(1, 1);
if strcmp(gParams.varinfo{k}.type, 'checkbox')
  set(h, 'Value', value);
else
  set(h, 'String', num2str(value));
end
mrParamsDialog(k, 1, 1);

function choosePopup(name, entry)
% ``entry`` chosen in the dialog's popup ``name``, then its callback
global gParams
k = fieldIndex(name);
h = gParams.ui.varentry{k}(1, 1);
i = find(strcmp(get(h, 'String'), entry));
if isempty(i), error('(flatviewer_check) %s has no entry %s', name, entry); end
set(h, 'Value', i(1));
mrParamsDialog(k, 1, 1);

function moveSlider(which, value)
% the figure's slider (h: rotate around z, v: around y) moved to ``value``: its Callback
global gFlatViewer
set(gFlatViewer.hSliders.(which), 'Value', value);
mrFlatViewer(sprintf('%sSlider', which));

function typeSliderText(which, value)
% ``value`` typed into the text box beside a slider: its Callback, editHandler (which, in the
% patch view of a radius patch, calls dispVolume(3, hPos) instead of turning the patch)
global gFlatViewer
set(gFlatViewer.hSliders.(sprintf('%sText', which)), 'String', num2str(value));
mrFlatViewer('edit');

function st = harvestViewer(st)
% the dialog's fields, gFlatViewer's patch and state, and the figure (for a light harvest -- part
% C -- the state, the sliders and the axes' view only). A real flat has no start vertex, start
% point, radius or name
global gFlatViewer gFlatviewerCheck
light = isstruct(gFlatviewerCheck) && isfield(gFlatviewerCheck, 'light') && gFlatviewerCheck.light;
st.params = mrParamsGet;
f = gFlatViewer.flat;
st.flat = struct('Nvtcs', f.Nvtcs, 'Ntris', f.Ntris, 'patchVertices', f.patch2parent(:, 2));
for n = {'startVertex', 'startPoint', 'radius', 'name'}
  if isfield(f, n{1}), st.flat.(n{1}) = f.(n{1}); end
end
st.whichSurface = gFlatViewer.whichSurface;
st.patchColoring = gFlatViewer.patchColoring;
st.displayROIs = gFlatViewer.displayROIs;
st.sliders = struct;
for n = {'h', 'v'}
  hs = gFlatViewer.hSliders.(n{1});
  st.sliders.(n{1}) = struct('value', get(hs, 'Value'), 'visible', char(get(hs, 'Visible')), ...
                             'min', get(hs, 'Min'), 'max', get(hs, 'Max'));
end
st.sliders.hText = get(gFlatViewer.hSliders.hText, 'String');
st.sliders.vText = get(gFlatViewer.hSliders.vText, 'String');
ax = findobj(gFlatViewer.f, 'Type', 'axes');
ax = ax(1);
% (the view: View, YDir and CameraUpVector -- with its mode, auto after a reset by a high-level
% imagesc on axes not held, manual after camup -- tell how the patch is seen from above)
st.axes = struct('view', get(ax, 'View'), 'cameraUpVector', get(ax, 'CameraUpVector'), ...
                 'cameraUpVectorMode', char(get(ax, 'CameraUpVectorMode')), ...
                 'cameraPosition', get(ax, 'CameraPosition'), ...
                 'cameraTarget', get(ax, 'CameraTarget'), ...
                 'xdir', char(get(ax, 'XDir')), 'ydir', char(get(ax, 'YDir')), ...
                 'zdir', char(get(ax, 'ZDir')), 'title', {get(get(ax, 'Title'), 'String')}, ...
                 'nextPlot', char(get(ax, 'NextPlot')));
if light
  return
end
patchVtcs = f.patch2parent(:, 2);
p = findobj(ax, 'Type', 'patch');
st.patches = cell(1, numel(p));
for i = 1:numel(p)
  % (findobj lists the newest first: the ROI overlay before the surface)
  q = struct;
  vt = get(p(i), 'Vertices');
  cdata = get(p(i), 'FaceVertexCData');
  q.nVertices = size(vt, 1);
  q.faceAlpha = get(p(i), 'FaceAlpha');
  q.facesSize = size(get(p(i), 'Faces'));
  if size(vt, 1) <= 50000
    q.vertices = vt;
    q.faces = get(p(i), 'Faces');
    q.cdata = cdata;
  else
    % a whole surface: its colours at the patch's vertices, and its first rows
    q.cdataPatch = cdata(patchVtcs, :);
    q.cdataFirst = cdata(1:1000, :);
    q.verticesFirst = vt(1:5, :);
  end
  st.patches{i} = q;
end
im = findobj(ax, 'Type', 'image');
st.images = cell(1, numel(im));
for i = 1:numel(im)
  st.images{i} = struct('size', size(get(im(i), 'CData')), 'clim', get(ax, 'CLim'));
end
ln = findobj(ax, 'Type', 'line');
st.nLines = numel(ln);
st.lines = {};
for i = numel(ln):-1:max(1, numel(ln) - 5)
  % the first lines plotted (oldest last in findobj's list): the white and gray matter nodes and
  % the patch's nodes when they are drawn in one colour
  st.lines{end+1} = struct('x', get(ln(i), 'XData'), 'y', get(ln(i), 'YData'), ...
                           'color', get(ln(i), 'Color'));
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% general helpers
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function writeLines(f, lines)
% a text file of the given lines (written as they are: no format characters)
d = fileparts(f);
if ~exist(d, 'dir'), mkdir(d); end
fid = fopen(f, 'w');
if fid == -1
  error('(flatviewer_check) Could not write %s', f);
end
for i = 1:numel(lines)
  fprintf(fid, '%s\n', lines{i});
end
fclose(fid);

function b = readBytesIfFile(f)
b = [];
if isfile(f)
  fid = fopen(f, 'r');
  b = fread(fid, inf, 'uint8=>uint8');
  fclose(fid);
end

function restorePrefs(prefsFile, prefsExisted, prefsBytes)
% ~/.mrDefaults.mat as it was before the script (mrParamsDialog's closeHandler saves it): the
% bytes it had, or no file when there was none before -- one the check made is deleted
if ~prefsExisted
  if isfile(prefsFile)
    delete(prefsFile);
    disp(sprintf('(flatviewer_check) Deleted %s, which mrTools made during the check', prefsFile));
  end
  return
end
if ~isequal(readBytesIfFile(prefsFile), prefsBytes)
  fid = fopen(prefsFile, 'w');
  if fid == -1
    warning('(flatviewer_check) Could not restore %s', prefsFile);
    return
  end
  fwrite(fid, prefsBytes, 'uint8');
  fclose(fid);
  disp(sprintf('(flatviewer_check) Restored %s as it was before', prefsFile));
end

function cleanUp(origDir, tmpDir, oldFigs, prefsFile, prefsExisted, prefsBytes)
cd(origDir);
for d = {fullfile(tmpDir, 'radius'), fullfile(tmpDir, 'errorstub')}
  if ~isempty(strfind(path, d{1})), rmpath(d{1}); end
end
clear mrErrorDlg flatviewerCheckFromRadius
% the check's timers first (none may act during the clean-up), then a dialog left open -- an
% interrupted run -- cancelled (never OK) and its figures deleted with the others below
timers = timerfindall('Tag', 'flatviewer_check');
for i = 1:numel(timers)
  try, stop(timers(i)); catch, end
  try, delete(timers(i)); catch, end
end
global gParams
if ~isempty(gParams) && isstruct(gParams) && isfield(gParams, 'fignum')
  try, cancelDialog; catch, end
end
newFigs = setdiff(findall(0, 'Type', 'figure'), oldFigs);
for i = 1:length(newFigs)
  try
    set(newFigs(i), 'CloseRequestFcn', 'closereq');
    delete(newFigs(i));
  catch
  end
end
restorePrefs(prefsFile, prefsExisted, prefsBytes);
% MATLAB keeps the preferences in the global mrDEFAULTS and mrSetPref writes the whole struct
% back: cleared, the next mrGetPref reads the restored file
clear global mrDEFAULTS
clear global gFlatviewerCheck
clear global gFlatViewer
clear global gParams
if exist(tmpDir, 'dir')
  rmdir(tmpDir, 's');
end

function p = expandHome(p)
if ~isempty(p) && p(1) == '~'
  p = fullfile(getenv('HOME'), p(2:end));
end

function name = findOne(folder, pattern)
% the name of the one file in folder that matches pattern (a wildcard: '*_left_WM.off'); an error
% unless exactly one does
d = dir(fullfile(folder, pattern));
d = d(~[d.isdir]);
if numel(d) ~= 1
  error('(flatviewer_check) %d files match %s in %s: exactly one expected', numel(d), pattern, ...
        folder);
end
name = d(1).name;

function name = oneName(names, pattern)
% the one entry of the cell array names that matches pattern (a wildcard: '*_left_WM' -- the whole
% name); an error unless exactly one does
expr = ['^' regexptranslate('wildcard', pattern) '$'];
hits = names(~cellfun(@isempty, regexp(names, expr, 'once')));
if numel(hits) ~= 1
  error('(flatviewer_check) %d of the names %s match %s: exactly one expected', numel(hits), ...
        strjoin(names, ', '), pattern);
end
name = hits{1};
