function projection_check
% projection_check.m
%
%   usage: projection_check
%  purpose: MATLAB side of the validation of Concatenate's projectOutMeanVector, mrDispOverlay
%           and projectOutMeanVectorPlot as mrpytools ported them on 2026-11-29
%           (docs/differences.md, "Concatenate: projectOutMeanVector"). Writes
%           <this folder>/reference_projection.mat for tests/test_projection_reference.py:
%           A. eventRelatedDetrend (both forms, and a row) on a fixed matrix, and
%              projectOutMeanVector's matrix mode -- projectOutMeanVector([], noise, signal), its
%              help's example -- with a one-row and a several-row source (a NaN in it), the
%              inputs kept in the reference;
%           B. on a session the script makes in a temporary folder (mrInit; four float32 scans
%              of 6 x 5 x 4 voxels, 2 x 2 x 3 mm, TR 1.5 s, 22, 26, 22 and 22 frames of which 2
%              junk, a global component -- one series per scan with a weight per voxel -- on
%              noise; scan 4's sform shifted by one voxel in x; the series are kept in the
%              reference) with three ROIs drawn in scan 1's voxels (src, tgt, extra):
%              concatTSeries with params (justGetParams/defaultParams, then changed) in these
%              cases -- the whole scan out of the whole scan (scans 1-3: runs of 20, 24, 20
%              frames), src out of the whole scan (scans 1 2), the whole scan out of tgt (scans
%              1 3), src+extra out of tgt (scan 2: a single run), src out of the whole scan with
%              the view on a concatenation's scan (not one of those concatenated: the view's
%              current scan does not matter, concatTSeries.m:230/235 set it), a warped
%              concatenation (scans 1 4, tgt as target: MATLAB takes tgt's voxels in scan 4's
%              own grid), no filter and no percent signal, a second concatenation into the
%              group of the third case with projectionAnal loaded in the view (saveAnalysis'
%              Merge, the reload), a concatenation of that group's first scan (two equal runs:
%              MATLAB fails making the overlays), the same with src out of tgt (its write-back
%              puts run 1's projected frames in run 2's place at tgt's voxels, in the series it
%              writes before failing) and of the first case's (unequal runs: it fails
%              at sourceMeanVector(2,:)) -- each recorded: the concatenated series, concatInfo,
%              the saved params and projectionAnal.mat (or the error); then the Concatenate
%              dialogs answered by stand-ins (mrParamsDialog, selectInList, buttondlg): the two
%              lists' titles and entries, the params they give, Cancel and OK with nothing ticked;
%              and projectOutMeanVector called on a concatenation of two runs with tgt as target
%              and its tSeries passed (the write-back, two outputs and one), and on a Raw scan
%              read from the view, with and without removeJunk;
%           C. projectOutMeanVectorPlot's figures, harvested (each axes' title, labels, limits,
%              lines and legend): for overlays r1..r3 of the first case at three voxels, its
%              mean_r (MATLAB fails: unequal runs), the merged analysis' r1, mean_r and r, a
%              voxel outside the target, and with a second analysis loaded (the || at :114).
%           The dialogs are answered by stand-ins put on the path for section B only; from
%           section B to the end mrErrorDlg raises the error, which the case records (mrTools'
%           own stops in the debugger when the verbose preference is 'No'). Writes only into a
%           temporary folder, deleted at the end; ~/.mrDefaults.mat is put back as it was --
%           deleted if the check made it -- and the preferences in memory (the global
%           mrDEFAULTS) are cleared; the figures it opens are closed. Run it with mrLoadRet not
%           running. Every case is in try/catch: one that fails is recorded with its error
%           message. ref.meta (referenceMeta.m) records the MATLAB version, the mrTools commit
%           and the date for validation/reference_manifest.json.
%
%   example:
%     addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
%     projection_check

thisDir = fileparts(mfilename('fullpath'));
origDir = pwd;
tmpDir = tempname;
mkdir(tmpDir);
oldFigs = findall(0, 'Type', 'figure');
prefsFile = mrDefaultsFilename;
prefsExisted = isfile(prefsFile);
prefsBytes = readBytesIfFile(prefsFile);
openFiles = openFileIds;
cleanupObj = onCleanup(@() cleanUp(origDir, tmpDir, oldFigs, prefsFile, prefsExisted, ...
                                   prefsBytes, openFiles));

global MLR
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(projection_check) Please quit mrLoadRet first (mrQuit), then run projection_check again.');
end
clear global MLR
global MLR

ref = struct;
ref.meta = referenceMeta(mfilename, {});
ref.matlabVersion = version;
ref.date = datestr(now);
ref.prefs = struct('verbose', mrGetPref('verbose'), ...
                   'overwritePolicy', mrGetPref('overwritePolicy'), ...
                   'defaultPrecision', mrGetPref('defaultPrecision'), ...
                   'niftiFileExtension', mrGetPref('niftiFileExtension'));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% A. eventRelatedDetrend and projectOutMeanVector's matrix mode
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
a = struct('error', '');
try
  t = 1:60;
  X = [sin(t/3) + 0.02*t; cos(t/5) - 0.01*t; (mod(t,7) - 3)/2 + 5]';
  a.detrendInput = X;
  a.detrend0 = eventRelatedDetrend(X);
  a.detrend1 = eventRelatedDetrend(X, 1);
  a.detrendRow = eventRelatedDetrend(X(:,1)', 1);
  rs = RandStream('mt19937ar', 'Seed', 3);
  noise = rand(rs, 1, 200);
  signal = repmat(noise, 30, 1) + rand(rs, 30, 200);
  a.noise = noise;
  a.signal = signal;
  p = projectOutMeanVector([], noise, signal);
  a.single = pickFields(p, {'name', 'n', 'sourceName', 'notes', 'projectionMagnitude', 'r', ...
                            'reconProjectionMagnitude', 'sourceMeanVector', 'tSeries'});
  src = repmat(noise, 4, 1) + 0.1*rand(rs, 4, 200);
  src(2, 7) = nan;
  a.multiSource = src;
  p = projectOutMeanVector([], src, signal);
  a.multi = pickFields(p, {'name', 'n', 'sourceName', 'projectionMagnitude', 'r', ...
                           'reconProjectionMagnitude', 'sourceMeanVector', 'tSeries'});
catch err
  a.error = err.message;
end
ref.matrix = a;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% B. concatTSeries on a session in the temporary folder
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
standInDir = fullfile(tmpDir, 'standins');
writeStandIns(standInDir);
errorStandInDir = fullfile(tmpDir, 'errorstandin');
writeErrorStandIn(errorStandInDir);
addpath(errorStandInDir);
clear mrErrorDlg
global gProj
gProj = struct('dialogs', {{}}, 'buttons', {{}}, 'buttonCalls', {{}}, 'lists', {{}}, ...
               'answers', struct, 'scanList', [], 'saveMethod', 'Merge');
b = struct('error', '');
c = struct;
viewNum = [];
try
  % saveAnalysis asks (Merge, Rename, Overwrite) when projectionAnal.mat exists: 'Ask' (mrTools'
  % default; put back with ~/.mrDefaults.mat at the end), the stand-in answers Merge
  b.overwritePolicyBefore = mrGetPref('overwritePolicy');
  mrSetPref('overwritePolicy', 'Ask');
  b.overwritePolicy = mrGetPref('overwritePolicy');
  sess = fullfile(tmpDir, 'session');
  mkdir(fullfile(sess, 'Raw', 'TSeries'));
  dims = [6 5 4];
  junk = 2;
  totals = [22 26 22 22];
  rs = RandStream('mt19937ar', 'Seed', 11);
  [X, Y, Z] = ndgrid(1:dims(1), 1:dims(2), 1:dims(3));
  base = 100 + 3*X + 2*Y + Z;
  w = 0.5 + mod(X + 2*Y + 3*Z, 5)/4;
  xform = diag([2 2 3 1]);
  b.raw = cell(1, 4);
  b.globalComponent = cell(1, 4);
  for s = 1:4
    T = totals(s);
    g = randn(rs, 1, T);
    noise = randn(rs, [dims T]);
    data = repmat(base, [1 1 1 T]) + 6*repmat(w, [1 1 1 T]).*repmat(reshape(g, 1, 1, 1, T), ...
                                                                       [dims 1]) + noise;
    data = single(data);
    b.raw{s} = data;
    b.globalComponent{s} = g;
    S = xform;
    if s == 4, S(1, 4) = 2; end
    hdr = cbiCreateNiftiHeader(data);
    hdr = cbiSetNiftiQform(hdr, xform);
    hdr = cbiSetNiftiSform(hdr, S);
    hdr.pixdim(5) = 1.5;
    hdr.xyzt_units = 10;
    cbiWriteNifti(fullfile(sess, 'Raw', 'TSeries', sprintf('run%02d.nii', s)), data, hdr, ...
                  'float32');
  end
  b.dims = dims;
  b.junk = junk;
  b.totals = totals;
  b.xform = xform;
  b.scan4Shift = [2 0 0];
  cd(sess);
  [sp, gp] = mrInit([], [], 'justGetParams=1', 'defaultParams=1');
  gp.junkFrames = junk*ones(1, 4);
  gp.nFrames = gp.totalFrames - gp.junkFrames;
  mrInit(sp, gp, 'makeReadme=0');
  clear global MLR
  global MLR
  addpath(standInDir);
  clear mrParamsDialog buttondlg selectInList mrMsgBox refreshMLRDisplay
  v = newView;
  viewNum = viewGet(v, 'viewNum');
  v = viewSet(v, 'curGroup', 'Raw');
  % three ROIs drawn in scan 1's voxels (its xform and voxel size)
  roiDefs = {'src', [1 1 1; 2 1 1; 2 2 1; 3 2 2; 5 4 3; 6 5 4]'; ...
             'tgt', [4 5 3; 3 5 3; 1 4 2; 2 3 4; 6 1 1]'; ...
             'extra', [2 2 1; 1 3 3; 4 4 4]'};
  for k = 1:size(roiDefs, 1)
    roi = struct('name', roiDefs{k, 1}, ...
                 'coords', [roiDefs{k, 2}; ones(1, size(roiDefs{k, 2}, 2))], ...
                 'xform', viewGet(v, 'scanXform', 1), 'voxelSize', viewGet(v, 'scanVoxelSize', 1), ...
                 'sformCode', 1, 'color', 'red');
    v = viewSet(v, 'newROI', roi);
  end
  b.roiNames = roiDefs(:, 1)';
  b.roiCoords = roiDefs(:, 2)';
  b.scanXform = viewGet(v, 'scanXform', 1);
  b.needToWarpScan4 = ~isequal(viewGet(v, 'scan2scan', 1, [], 4), eye(4));

  % 1. the whole scan out of the whole scan, runs of 20, 24, 20 frames
  p = defaultConcatParams(viewNum, 'Raw', '[1 2 3]');
  b.defaultParams = p;
  p = setProjection(p, 'CatWhole', [], []);
  c.wholeWhole = concatCase('wholeWhole', viewNum, p);
  % 2. src out of the whole scan
  p = setProjection(defaultConcatParams(viewNum, 'Raw', '[1 2]'), 'CatSrc', {'src'}, []);
  c.roiSource = concatCase('roiSource', viewNum, p);
  % 3. the whole scan out of tgt (two runs of 20 frames)
  p = setProjection(defaultConcatParams(viewNum, 'Raw', '[1 3]'), 'CatTgt', [], {'tgt'});
  c.roiTarget = concatCase('roiTarget', viewNum, p);
  % 4. src and extra (combined) out of tgt, a single run
  p = setProjection(defaultConcatParams(viewNum, 'Raw', '[2]'), 'CatComb', {'src', 'extra'}, ...
                    {'tgt'});
  c.combined = concatCase('combined', viewNum, p);
  % 5. as 2, with the view on a concatenation's scan (CatWhole, scan 1) when it starts
  p = setProjection(defaultConcatParams(viewNum, 'Raw', '[1 2]'), 'CatSrc2', {'src'}, []);
  w2 = viewGet(viewNum, 'view');
  w2 = viewSet(w2, 'curGroup', viewGet(w2, 'groupNum', 'CatWhole'));
  w2 = viewSet(w2, 'curScan', 1);
  c.otherCurrentScan = concatCase('otherCurrentScan', viewNum, p);
  c.otherCurrentScan.viewGroupBefore = 'CatWhole';
  % 6. a warped concatenation: scan 4 (shifted one voxel) onto scan 1, tgt as target
  p = defaultConcatParams(viewNum, 'Raw', '[1 4]');
  p = setProjection(p, 'CatWarp', [], {'tgt'});
  p.warp = 1;
  p.warpBaseScan = 1;
  p.warpInterpMethod = 'linear';
  c.warp = concatCase('warp', viewNum, p);
  % 7. no filter, no percent signal
  p = setProjection(defaultConcatParams(viewNum, 'Raw', '[1 2]'), 'CatRaw', [], []);
  p.filterType = 'None';
  p.percentSignal = 0;
  c.noFilter = concatCase('noFilter', viewNum, p);
  % 8. a second concatenation into CatTgt with its projectionAnal loaded in the view: Merge,
  %    then the reload (concatTSeries.m:466-476)
  w2 = viewGet(viewNum, 'view');
  catTgt = viewGet(w2, 'groupNum', 'CatTgt');
  w2 = viewSet(w2, 'curGroup', catTgt);
  w2 = loadAnalysis(w2, fullfile('projectionAnal', 'projectionAnal.mat'));
  w2 = viewSet(w2, 'curGroup', viewGet(w2, 'groupNum', 'Raw'));
  p = setProjection(defaultConcatParams(viewNum, 'Raw', '[2]'), 'CatTgt', {'src'}, {'tgt'});
  gProj.dialogs = {};
  c.merge = concatCase('merge', viewNum, p);
  c.merge.dialogTitles = dialogTitles(gProj.dialogs);
  w2 = viewGet(viewNum, 'view');
  c.merge.viewGroupAfter = viewGet(w2, 'groupName');
  w2 = viewSet(w2, 'curGroup', catTgt);
  c.merge.reloaded = analysisRecord(w2);
  w2 = viewSet(w2, 'curGroup', viewGet(w2, 'groupNum', 'Raw'));
  % 9. a concatenation of a concatenation of two equal runs: MATLAB fails making the overlays
  p = defaultConcatParams(viewNum, 'CatTgt', '[1]');
  p = setProjection(p, 'Twice', [], []);
  c.concatEqual = concatCase('concatEqual', viewNum, p);
  % 10. of three unequal runs: MATLAB fails at sourceMeanVector(2,:)
  p = setProjection(defaultConcatParams(viewNum, 'CatWhole', '[1]'), 'Twice2', [], []);
  c.concatUnequal = concatCase('concatUnequal', viewNum, p);
  % 10b. of CatTgt's first scan (two different runs of 20 frames) with src out of tgt: each run
  %      projected and written back -- run 2's tgt voxels get run 1's projected frames
  %      (projectOutMeanVector.m:193-196) -- in the series written (:385) before the failure at
  %      the overlays (:447)
  p = setProjection(defaultConcatParams(viewNum, 'CatTgt', '[1]'), 'Twice3', {'src'}, {'tgt'});
  c.concatEqualRoi = concatCase('concatEqualRoi', viewNum, p);
  % 11. the dialogs: the checkbox, the scans, src as source, the whole scan as target
  gProj.answers = struct('projectOutMeanVector', 1, 'newGroupName', 'CatDlg', 'warp', 0);
  gProj.scanList = [1 2];
  gProj.buttons = {logical([0 1 0 0]), logical([1 0 0 0])};
  gProj.buttonCalls = {};
  gProj.lists = {};
  w2 = viewSet(viewGet(viewNum, 'view'), 'curGroup', viewGet(viewGet(viewNum, 'view'), ...
                                                              'groupNum', 'Raw'));
  c.dialogs = dialogCase('dialogs', viewNum, 'CatDlg');
  % 12. Cancel in the source list; 13. OK with nothing ticked
  gProj.answers = struct('projectOutMeanVector', 1, 'newGroupName', 'CatCancel', 'warp', 0);
  gProj.buttons = {[]};
  gProj.buttonCalls = {};
  c.dialogCancel = dialogCase('dialogCancel', viewNum, 'CatCancel');
  gProj.answers = struct('projectOutMeanVector', 1, 'newGroupName', 'CatNothing', 'warp', 0);
  gProj.buttons = {logical([1 0 0 0]), logical([0 0 0 0])};
  gProj.buttonCalls = {};
  c.dialogNothing = dialogCase('dialogNothing', viewNum, 'CatNothing');

  % projectOutMeanVector itself on CatTgt's scan 1 (two runs) with tgt as target and the
  % series passed: the write-back, with two outputs and with one
  s = struct('error', '');
  try
    w2 = viewGet(viewNum, 'view');
    w2 = viewSet(w2, 'curGroup', catTgt);
    w2 = viewSet(w2, 'curScan', 1);
    tSeries = loadTSeries(w2, 1, 'all', [], [], [], 'double');
    s.input = tSeries;
    [r2, out] = projectOutMeanVector(w2, {'src'}, {'tgt'}, tSeries);
    s.two = pickFields(r2, {'name', 'n', 'sourceName', 'scanCoords', 'projectionMagnitude', 'r', ...
                            'reconProjectionMagnitude', 'sourceMeanVector', 'linearCoords'});
    s.twoTSeriesEmpty = isempty(r2.tSeries);
    s.out = out;
    r1 = projectOutMeanVector(viewGet(viewNum, 'view'), {'src'}, {'tgt'}, tSeries);
    s.one = pickFields(r1, {'tSeries', 'r', 'linearCoords'});
  catch err
    s.error = err.message;
  end
  b.standalone = s;
  % read from a Raw scan (junk frames in the file), with and without removeJunk
  s = struct('error', '');
  try
    w2 = viewGet(viewNum, 'view');
    w2 = viewSet(w2, 'curGroup', viewGet(w2, 'groupNum', 'Raw'));
    w2 = viewSet(w2, 'curScan', 1);
    r = projectOutMeanVector(w2, 'src', 'tgt');
    s.plain = pickFields(r, {'tSeries', 'r', 'scanCoords', 'sourceMeanVector'});
    r = projectOutMeanVector(viewGet(viewNum, 'view'), 'src', 'tgt', [], 'removeJunk', true);
    s.removeJunk = pickFields(r, {'tSeries', 'r', 'scanCoords', 'sourceMeanVector'});
  catch err
    s.error = err.message;
  end
  b.fromView = s;
catch err
  b.error = err.message;
end
b.cases = c;
ref.session = b;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% C. projectOutMeanVectorPlot's figures
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
pc = struct('error', '');
try
  if isempty(viewNum), error('(projection_check) no session (section B failed)'); end
  pc.cases = {};
  w2 = viewGet(viewNum, 'view');
  g = viewGet(w2, 'groupNum', 'CatWhole');
  w2 = viewSet(w2, 'curGroup', g);
  w2 = viewSet(w2, 'curScan', 1);
  w2 = loadAnalysis(w2, fullfile('projectionAnal', 'projectionAnal.mat'));
  voxels = [2 3 2; 1 1 1; 6 5 4];
  for o = {'r1', 'r2', 'r3', 'mean_r'}
    for k = 1:size(voxels, 1)
      pc.cases{end+1} = plotCase('CatWhole', o{1}, 1, voxels(k, :), viewNum);
    end
  end
  % the merged analysis of CatTgt (reloaded in the view): scan 1's r1 and mean_r (two equal
  % runs; tgt's voxel and one outside it), scan 2's r
  w2 = viewSet(viewGet(viewNum, 'view'), 'curGroup', viewGet(w2, 'groupNum', 'CatTgt'));
  for o = {'r1', 'mean_r'}
    pc.cases{end+1} = plotCase('CatTgt', o{1}, 1, [4 5 3], viewNum);
    pc.cases{end+1} = plotCase('CatTgt', o{1}, 1, [2 2 2], viewNum);
  end
  pc.cases{end+1} = plotCase('CatTgt', 'r', 2, [4 5 3], viewNum);
  % a second analysis loaded in the group: the || of :114
  w2 = viewGet(viewNum, 'view');
  dummy = struct('name', 'other', 'type', 'other', 'groupName', 'CatTgt', 'function', '', ...
                 'guiFunction', '', 'params', struct('scanNum', 1), ...
                 'reconcileFunction', 'defaultReconcileParams', 'overlays', [], ...
                 'curOverlay', [], 'date', datestr(now));
  w2 = viewSet(w2, 'newAnalysis', dummy);
  w2 = viewSet(w2, 'curAnalysis', viewGet(w2, 'analysisNum', 'projectionAnal'));
  pc.cases{end+1} = plotCase('CatTgt', 'r1', 1, [4 5 3], viewNum);
  pc.cases{end}.secondAnalysis = 1;
catch err
  pc.error = err.message;
end
ref.plot = pc;

removeStandIns(standInDir);
removeStandIns(errorStandInDir);
cd(origDir);
clear global MLR
clear global gProj

outName = fullfile(thisDir, 'reference_projection.mat');
% plain save (v7): mrpytools cannot read HDF5/-v7.3 files
save(outName, 'ref', '-v7');
disp(sprintf('(projection_check) wrote %s', outName));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function p = defaultConcatParams(viewNum, groupName, scanList)
% concatTSeries' default params for the group's scans (the view put on the group first: the
% dialog's groupName is the view's)
v = viewGet(viewNum, 'view');
v = viewSet(v, 'curGroup', viewGet(v, 'groupNum', groupName));
[~, p] = concatTSeries(v, [], 'justGetParams=1', 'defaultParams=1', ['scanList=' scanList]);
p.warp = 0;

function p = setProjection(p, newGroupName, sourceROI, targetROI)
p.newGroupName = newGroupName;
p.projectOutMeanVector = 1;
p.projectOutMeanVectorParams = struct('sourceROI', [], 'targetROI', []);
p.projectOutMeanVectorParams.sourceROI = sourceROI;
p.projectOutMeanVectorParams.targetROI = targetROI;

function c = concatCase(label, viewNum, params)
% concatTSeries(view, params), then what it made (also after an error)
c = struct('label', label, 'error', '', 'params', params);
try
  v = viewGet(viewNum, 'view');
  evalc('concatTSeries(v, params);');
catch err
  c.error = err.message;
end
c = recordConcat(c, viewNum, params.newGroupName);

function c = dialogCase(label, viewNum, groupName)
% concatTSeries(view) with the stand-in dialogs answering
global gProj
c = struct('label', label, 'error', '');
try
  v = viewGet(viewNum, 'view');
  evalc('concatTSeries(v);');
catch err
  c.error = err.message;
end
c.buttonCalls = gProj.buttonCalls;
c.lists = gProj.lists;
c = recordConcat(c, viewNum, groupName);

function c = recordConcat(c, viewNum, groupName)
% the group's last scan: its series, concatInfo, the params saved with it, projectionAnal.mat
v = viewGet(viewNum, 'view');
g = viewGet(v, 'groupNum', groupName);
c.groupExists = ~isempty(g);
if isempty(g), return, end
s = viewGet(v, 'nScans', g);
c.nScans = s;
if s == 0, return, end
c.scan = s;
c.data = loadTSeries(v, s, 'all', [], [], [], 'double', g);
c.tseriesFile = viewGet(v, 'tseriesFile', s, g);
[tseriesPath, tseriesFile] = fileparts(viewGet(v, 'tseriesPath', s, g));
matName = fullfile(tseriesPath, [tseriesFile '.mat']);
c.hasMat = isfile(matName);
if c.hasMat
  x = load(matName);
  c.concatInfo = x.concatInfo;
  c.savedParams = x.params;
end
f = fullfile(viewGet(v, 'homeDir'), groupName, 'projectionAnal', 'projectionAnal.mat');
c.hasProjectionAnal = isfile(f);
if c.hasProjectionAnal
  x = load(f);
  c.projectionAnal = stripDates(x.projectionAnal);
end

function a = stripDates(a)
% the dates (datestr(now)) are not compared
a.date = '';
for i = 1:numel(a.overlays)
  a.overlays(i).date = '';
end

function r = analysisRecord(v)
% the view's projectionAnal (in its current group): overlays' names, scans, data; d
r = struct('loaded', 0);
n = viewGet(v, 'analysisNum', 'projectionAnal');
if isempty(n), return, end
r.loaded = 1;
a = viewGet(v, 'analysis', n);
r.analysis = stripDates(a);
r.analysisNames = viewGet(v, 'analysisNames');

function titles = dialogTitles(dialogs)
titles = cell(1, numel(dialogs));
for i = 1:numel(dialogs)
  titles{i} = dialogs{i}.title;
end

function c = plotCase(groupName, overlayName, scan, voxel, viewNum)
% projectOutMeanVectorPlot for the overlay and voxel; the figure harvested
c = struct('group', groupName, 'overlayName', overlayName, 'scan', scan, 'voxel', voxel, ...
           'error', '', 'secondAnalysis', 0);
try
  v = viewGet(viewNum, 'view');
  v = viewSet(v, 'curScan', scan);
  names = viewGet(v, 'overlayNames');
  o = find(strcmp(overlayName, names));
  if isempty(o), error('(projection_check) no overlay %s', overlayName); end
  v = viewSet(v, 'curOverlay', o(1));
  c.overlayNum = o(1);
  c.printed = evalc('projectOutMeanVectorPlot(v, o(1), scan, voxel(1), voxel(2), voxel(3), [])');
  c.figure = harvestFigure();
catch err
  c.error = err.message;
end

function f = harvestFigure()
% the current figure's axes, top to bottom then left to right: title, labels, limits, lines in
% the order plotted, legend
fig = gcf;
axs = findobj(fig, 'Type', 'axes');
pos = zeros(numel(axs), 4);
for i = 1:numel(axs)
  pos(i, :) = get(axs(i), 'Position');
end
[~, order] = sortrows([-pos(:, 2) pos(:, 1)]);
axs = axs(order);
f = struct('axes', {cell(1, numel(axs))});
for i = 1:numel(axs)
  ax = axs(i);
  A = struct;
  A.title = get(get(ax, 'Title'), 'String');
  A.xlabel = get(get(ax, 'XLabel'), 'String');
  A.ylabel = get(get(ax, 'YLabel'), 'String');
  A.xlim = get(ax, 'XLim');
  A.ylim = get(ax, 'YLim');
  lines = flipud(findobj(ax, 'Type', 'line'));
  A.lines = cell(1, numel(lines));
  for k = 1:numel(lines)
    L = lines(k);
    A.lines{k} = struct('x', get(L, 'XData'), 'y', get(L, 'YData'), 'color', get(L, 'Color'), ...
                        'lineStyle', char(get(L, 'LineStyle')), 'marker', char(get(L, 'Marker')));
  end
  A.legend = {};
  lg = ax.Legend;
  if ~isempty(lg)
    A.legend = cellstr(lg.String);
  end
  f.axes{i} = A;
end

function s = pickFields(x, names)
s = struct;
for i = 1:numel(names)
  if isfield(x, names{i})
    s.(names{i}) = x.(names{i});
  end
end

function writeLines(f, lines)
fid = fopen(f, 'w');
fprintf(fid, '%s\n', lines{:});
fclose(fid);

function writeStandIns(d)
% stand-ins for section B's dialogs (mrParamsDialog, selectInList, buttondlg) and for
% refreshMLRDisplay and mrMsgBox
mkdir(d);
writeLines(fullfile(d, 'mrParamsDialog.m'), {
  'function [params, params2] = mrParamsDialog(paramsInfo, titleString, varargin)'
  '% projection_check''s stand-in: records the dialog; saveAnalysis'' question gets'
  '% gProj.saveMethod, the warp base scan dialog its default, any other dialog its defaults'
  '% with gProj.answers'
  'global gProj'
  'params2 = [];'
  'if nargin < 2, titleString = ''''; end'
  'gProj.dialogs{end+1} = struct(''title'', titleString, ''paramsInfo'', {paramsInfo});'
  'params = mrParamsDefault(paramsInfo);'
  'if ~isempty(strfind(titleString, ''already exists''))'
  '  params.saveMethod = gProj.saveMethod;'
  '  return'
  'end'
  'if isempty(paramsInfo) || ~strcmp(paramsInfo{1}{1}, ''groupName''), return, end'
  'f = fieldnames(gProj.answers);'
  'for i = 1:length(f)'
  '  params.(f{i}) = gProj.answers.(f{i});'
  'end'});
writeLines(fullfile(d, 'selectInList.m'), {
  'function numberList = selectInList(thisView, type, title, preselected, groupNum)'
  '% projection_check''s stand-in: the scans of gProj.scanList'
  'global gProj'
  'if nargin < 3, title = ''''; end'
  'gProj.lists{end+1} = struct(''type'', type, ''title'', title);'
  'numberList = gProj.scanList;'});
writeLines(fullfile(d, 'buttondlg.m'), {
  'function reply = buttondlg(headerStr, optionStr, defaultValue)'
  '% projection_check''s stand-in: records the question, answers the next of gProj.buttons'
  'global gProj'
  'if nargin < 3, defaultValue = zeros(1, length(optionStr)); end'
  'gProj.buttonCalls{end+1} = struct(''headerStr'', headerStr, ''optionStr'', {optionStr}, ...'
  '                                  ''defaultValue'', defaultValue);'
  'if isempty(gProj.buttons), reply = []; return, end'
  'reply = gProj.buttons{1};'
  'gProj.buttons(1) = [];'});
writeLines(fullfile(d, 'mrMsgBox.m'), {
  'function h = mrMsgBox(msgstr, modal)'
  '% projection_check''s stand-in'
  'h = [];'});
writeLines(fullfile(d, 'refreshMLRDisplay.m'), {
  'function [img, base, roi, overlays, altBase] = refreshMLRDisplay(viewNum)'
  '% projection_check''s stand-in: the views have no window to draw in'
  'img = []; base = []; roi = []; overlays = []; altBase = [];'});

function writeErrorStandIn(d)
% mrErrorDlg's stand-in, in a folder of its own (on the path from section B to the end)
mkdir(d);
writeLines(fullfile(d, 'mrErrorDlg.m'), {
  'function mrErrorDlg(errstr, varargin)'
  '% projection_check''s stand-in: an error the case''s try/catch records (mrTools'' own stops'
  '% in the debugger when the verbose preference is ''No'')'
  'error(''projection_check:mrErrorDlg'', ''%s'', errstr);'});

function removeStandIns(d)
if ~isempty(strfind(path, d))
  rmpath(d);
end
clear mrParamsDialog selectInList buttondlg mrMsgBox refreshMLRDisplay mrErrorDlg

function closeNewFiles(before)
leaked = setdiff(openFileIds, before);
for i = 1:numel(leaked)
  fclose(leaked(i));
end

function b = readBytes(f)
fid = fopen(f, 'r');
b = fread(fid, inf, 'uint8=>uint8');
fclose(fid);

function b = readBytesIfFile(f)
b = [];
if isfile(f)
  b = readBytes(f);
end

function restorePrefs(prefsFile, prefsExisted, prefsBytes)
% ~/.mrDefaults.mat as it was before the script (a graph window's closing saves its place):
% the bytes it had, or no file when there was none before -- one the check made is deleted
if ~prefsExisted
  if isfile(prefsFile)
    delete(prefsFile);
    disp(sprintf('(projection_check) Deleted %s, which mrTools made during the check', prefsFile));
  end
  return
end
if ~isequal(readBytesIfFile(prefsFile), prefsBytes)
  fid = fopen(prefsFile, 'w');
  if fid == -1
    warning('(projection_check) Could not restore %s', prefsFile);
    return
  end
  fwrite(fid, prefsBytes, 'uint8');
  fclose(fid);
  disp(sprintf('(projection_check) Restored %s as it was before', prefsFile));
end

function closeNewFigures(oldFigs)
newFigs = setdiff(findall(0, 'Type', 'figure'), oldFigs);
for i = 1:length(newFigs)
  try
    set(newFigs(i), 'CloseRequestFcn', 'closereq');
    delete(newFigs(i));
  catch
  end
end

function cleanUp(origDir, tmpDir, oldFigs, prefsFile, prefsExisted, prefsBytes, openFiles)
cd(origDir);
removeStandIns(fullfile(tmpDir, 'standins'));
removeStandIns(fullfile(tmpDir, 'errorstandin'));
closeNewFiles(openFiles);
closeNewFigures(oldFigs);
restorePrefs(prefsFile, prefsExisted, prefsBytes);
clear global mrDEFAULTS
clear global gProj
clear global MLR
if exist(tmpDir, 'dir')
  rmdir(tmpDir, 's');
end

function ids = openFileIds
% the identifiers of the files open now: openedFiles (since R2024a; R2025a removed fopen('all'),
% which errors there -- his run of 2026-11-30), fopen('all') before it
if exist('openedFiles') > 0 %#ok<EXIST>
  ids = openedFiles;
else
  ids = fopen('all');
end
