function combinebase_check(sessionDir)
% combinebase_check.m
%
%   usage: combinebase_check(sessionDir)
%  purpose: MATLAB side of the validation of Overlays > Combine/Transform Overlays' baseSpace,
%           baseSpaceInterp and exportToNewGroup (src/mrpytools/edit/combine.py and
%           combinebase.py; tests/test_combine_basespace.py). Writes
%           <this folder>/reference_combinebase.mat. The flat map is the example session's left
%           flat, the overlays the Averages group's stored corAnal (co, amp, ph) with clips
%           [0.05 1] (co) and [0.05 5] (amp) and co as the alpha overlay of amp and ph.
%           A. getBaseSpaceOverlay on co (linear): the flat's voxel size, coordinates and three
%              depths of the resampled overlay;
%           A2. (added 2026-12-01) getBaseSpaceOverlay on co with the other baseSpaceInterp
%              methods, nearest, cubic and spline (three depths each), and on an empty array (a
%              scan without data: an error is recorded);
%           B. combineTransformOverlays(v, params) with baseSpace = 1 in 11 settings (the
%              interpolations nearest, linear, 'Same as display', cubic and spline; one and two
%              overlays; clip, clip with clipAcrossOverlays, alphaClip; a combine function), on the
%              session itself: the new overlays stay in memory, nothing is saved. Per new overlay:
%              name, clip, range, and the data as the voxels that are not NaN (size, linear
%              indices, values, number of NaNs). A run that fails records MATLAB's error message:
%              the Python tests then expect the port's matlab=True to fail too, or say what
%              differs (docs/differences.md). (R2025b, 2026-12-01: every run with baseSpace
%              fails at combineTransformOverlays.m:443, 'Out of range subscript.' -- R2025b's
%              sub2ind refuses the NaN subscripts that the put-back gives the flat's pixels
%              outside the scan.)
%           B2. (added 2026-12-01) the runs of B with baseSpace again, with a stand-in for sub2ind
%              that gives NaN subscripts a NaN index (the computation of MATLAB's sub2ind, whose
%              range checks once let NaN through; every other subscript as MATLAB's): MATLAB's
%              own code then computes the put-back (METHOD 2) that the port's matlab=True
%              reproduces. which('sub2ind') and a probe of the stand-in are recorded.
%           C. exportToNewGroup = 1, on a COPY of the session that this script makes in a
%              temporary folder (mrSession.mat, the flat map's three files, the corAnal): a
%              group, its scan, a base and an analysis are written there (viewSet newGroup /
%              newScan, cbiWriteNifti, saveAnat), a second export goes into the group made;
%              recorded: the groups, the scan's file and header, the base, the analysis, the
%              overlay's data, the files in the copy's TSeries and Anatomy folders.
%           The session itself is only read: its listing and mrSession.mat are compared before and
%           after (ref.sessionUnchanged). Run it with mrLoadRet not running. It needs the
%           Image Processing Toolbox as mrLoadRet does (mrImRotate); the new flat's coordinates
%           are rotated by the view's rotation (73 degrees for the example's flat).
%           mrErrorDlg is replaced by a stand-in that raises (in the script's temp folder, off the
%           path afterwards) and ~/.mrDefaults.mat is put back as it was (deleted if the script
%           made it). Part B sets exportToNewGroup = 0 explicitly. The stand-ins (refreshMLRDisplay,
%           mrErrorDlg, sub2ind) live in the script's temporary folder and are taken off the path
%           at the end, also after an error.
%           ref.meta (referenceMeta.m) records the MATLAB version, the mrTools commit, the date
%           and the arguments for validation/reference_manifest.json; ref.scriptVersion is 2 since
%           parts A2 and B2 (a record without it predates them: the Python tests ask for a re-run).
%
%   example (the example session's folder):
%     addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
%     combinebase_check('<example session>')

if nargin < 1
  error('(combinebase_check) usage: combinebase_check(sessionDir), the example session''s folder');
end
metaArgs = {sessionDir};
sessionDir = expandHome(sessionDir);
thisDir = fileparts(mfilename('fullpath'));
origDir = pwd;
tmpDir = tempname;
mkdir(tmpDir);
oldFigs = findall(0, 'Type', 'figure');
sessionBefore = sessionState(sessionDir);
% ~/.mrDefaults.mat as it is now (mrTools saves it when preferences are set or read for the
% first time): put back as it was by cleanUp, deleted if the check made it
prefsFile = mrDefaultsFilename;
prefsExisted = isfile(prefsFile);
prefsBytes = readBytesIfFile(prefsFile);
errorStubDir = fullfile(tmpDir, 'errorstub');
cleanupObj = onCleanup(@() cleanUp(origDir, tmpDir, oldFigs, errorStubDir, prefsFile, ...
                                   prefsExisted, prefsBytes));

global MLR
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(combinebase_check) Please quit mrLoadRet first (mrQuit), then run combinebase_check again.');
end

cd(sessionDir);
sessionReal = pwd;
cd(origDir);
% the left flat base (found by the part of its name without the subject's ID)
flatName = findOne(fullfile(sessionDir, 'Anatomy'), '*_left_WM_Flat_77_44_114_Rad45.hdr');
corAnalFile = fullfile(sessionDir, 'Averages', 'corAnal', 'corAnal.mat');

ref = struct;
ref.meta = referenceMeta(mfilename, metaArgs);
ref.scriptVersion = 2;          % 2: parts A2 and B2 (2026-12-01)
ref.matlabVersion = version;
ref.date = datestr(now);
ref.sessionDir = sessionDir;
ref.flatName = flatName;
ref.prefs = struct;
prefNames = {'interpMethod', 'niftiFileExtension', 'corticalDepthBins', 'defaultPrecision', ...
             'overwritePolicy'};
for i = 1:length(prefNames)
  ref.prefs.(prefNames{i}) = mrGetPref(prefNames{i});
end

% the stand-in for refreshMLRDisplay (the view has no window to draw in); on the path for the
% calls below only
refreshDir = fullfile(tmpDir, 'refreshstandin');
writeRefreshStandIn(refreshDir);
% part B2's sub2ind (written and put on the path there)
sub2indDir = fullfile(tmpDir, 'sub2indnan');
% mrTools' mrErrorDlg stops in the debugger (keyboard) when the verbose preference is 'No', and
% no try/catch catches that: a stand-in that raises the error instead (in the script's own temp
% folder, taken off the path by cleanUp) lets a case that mrErrorDlg ends be recorded with its
% message and the rest run
writeErrorStub(errorStubDir);
addpath(errorStubDir);
clear mrErrorDlg
fprintf('(combinebase_check) mrErrorDlg raises an error during this script (stand-in in %s)\n', ...
        errorStubDir);

% the analysis: the stored corAnal with co's and amp's clips narrowed (inside the left flat the
% coherence is about 0.04 to 0.5 and the amplitude about 0.05 to 0.9, so these clips mask a few
% percent of the pixels: a voxel with any masked pixel is NaN after the put-back) and co the
% alpha overlay of amp and ph
setup.coClip = [0.05 1];
setup.ampClip = [0.05 5];
setup.alphaOverlay = {'', 'co', 'co'};
ref.setup = setup;
s = load(corAnalFile);
baseAnalysis = s.corAnal;
clear s
baseAnalysis.overlays(1).clip = setup.coClip;
baseAnalysis.overlays(2).clip = setup.ampClip;
for o = 1:3, baseAnalysis.overlays(o).alphaOverlay = setup.alphaOverlay{o}; end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the view of part A and B: Averages scan 1, the corAnal in memory, the left flat as the base
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
bs = struct('error', '');
try
  cd(sessionDir);
  v = newView;
  v = viewSet(v, 'curGroup', viewGet(v, 'groupNum', 'Averages'));
  v = viewSet(v, 'curScan', 1);
  baseAnalysis.clipAcrossOverlays = 0;
  v = viewSet(v, 'newAnalysis', baseAnalysis);
  v = loadAnat(v, flatName, fullfile(sessionDir, 'Anatomy'));
  flatBase = viewGet(v, 'currentBase');
  bs.baseName = viewGet(v, 'baseName', flatBase);
  bs.baseType = viewGet(v, 'baseType', flatBase);
  bs.baseDims = viewGet(v, 'baseDims', flatBase);
  bs.base2scan = viewGet(v, 'base2scan', 1, [], flatBase);
  bs.baseVoxelSize = viewGet(v, 'basevoxelsize', flatBase);
  bs.rotate = viewGet(v, 'rotate');
  bs.curSlice = viewGet(v, 'curSlice');
  bs.corticalDepth = viewGet(v, 'corticalDepth', flatBase);
  bs.scanDims = viewGet(v, 'dims', 1);
  bs.nOverlays = viewGet(v, 'numberofOverlays');

  % A. getBaseSpaceOverlay on co, linear
  co = viewGet(v, 'overlayData', 1, 1);
  [fwd, voxelSize, baseCoords] = getBaseSpaceOverlay(v, co, 1, [], 'linear');
  a = struct;
  a.size = size(fwd);
  a.voxelSize = voxelSize;
  a.coordsSize = size(baseCoords);
  a.depths = [1 6 11];
  a.slices = double(fwd(:,:,a.depths));
  a.coordsFirst = squeeze(baseCoords(180,180,:,:));
  a.nNaN = nnz(isnan(fwd));
  bs.forward = a;
  clear fwd baseCoords

  % A2. the other methods of baseSpaceInterp (nearest, cubic, spline), and an empty array (a scan
  % without data; getNewSpaceOverlay's scanDims of [] has two elements: expected to fail)
  a2 = struct;
  methodNames = {'nearest', 'cubic', 'spline'};
  for m = 1:length(methodNames)
    r2 = struct('error', '');
    try
      fwd = getBaseSpaceOverlay(v, co, 1, [], methodNames{m});
      r2.size = size(fwd);
      r2.slices = double(fwd(:,:,a.depths));
      r2.nNaN = nnz(isnan(fwd));
    catch err
      r2.error = err.message;
      r2.errorStack = stackText(err);
    end
    a2.(methodNames{m}) = r2;
    clear fwd
  end
  r2 = struct('error', '');
  try
    e = getBaseSpaceOverlay(v, [], 1, [], 'linear');
    r2.size = size(e);
    r2.nNaN = nnz(isnan(e));
    r2.class = class(e);
  catch err
    r2.error = err.message;
    r2.errorStack = stackText(err);
  end
  a2.empty = r2;
  bs.forwardMethods = a2;
  clear co e

  % B. combineTransformOverlays with baseSpace
  addpath(refreshDir);
  clear refreshMLRDisplay
  [v, p0] = combineTransformOverlays(v, [], 'justGetParams=1', 'defaultParams=1');
  bs.paramInfoBaseSpaceRow = p0.paramInfo{cellfun(@(c) strcmp(c{1}, 'baseSpace'), p0.paramInfo)};
  p0 = rmfield(p0, 'paramInfo');
  p0.baseSpace = 1;
  p0.baseSpaceInterp = 'linear';
  p0.exportToNewGroup = 0;          % (part B: nothing is exported, whatever the default is)
  cfgs = {};
  cfgs{end+1} = cfg('dbl_linear', p0, 0, 'combineFunction', '@(x)x*2', 'overlayList', 1);
  cfgs{end+1} = cfg('dbl_same', p0, 0, 'combineFunction', '@(x)x*2', 'overlayList', 1, 'baseSpaceInterp', 'Same as display');
  cfgs{end+1} = cfg('dbl_nearest', p0, 0, 'combineFunction', '@(x)x*2', 'overlayList', 1, 'baseSpaceInterp', 'nearest');
  cfgs{end+1} = cfg('diff_two', p0, 0, 'combineFunction', '@(x,y)x-y', 'overlayList', [2 1]);
  cfgs{end+1} = cfg('coherenceToP', p0, 0, 'combineFunction', 'coherenceToP', 'additionalArgs', '160', 'overlayList', 1);
  cfgs{end+1} = cfg('clip_amp', p0, 0, 'combineFunction', '@(x)x', 'clip', 1, 'overlayList', 2);
  cfgs{end+1} = cfg('clip_across', p0, 1, 'combineFunction', '@(x)x', 'clip', 1, 'overlayList', 1);
  cfgs{end+1} = cfg('alphaclip_each', p0, 0, 'combineFunction', '@(x)x', 'alphaClip', 1, 'overlayList', [2 3], 'combinationMode', 'Apply function to each overlay');
  cfgs{end+1} = cfg('dbl_cubic', p0, 0, 'combineFunction', '@(x)x*2', 'overlayList', 1, 'baseSpaceInterp', 'cubic');
  cfgs{end+1} = cfg('dbl_spline', p0, 0, 'combineFunction', '@(x)x*2', 'overlayList', 1, 'baseSpaceInterp', 'spline');
  cfgs{end+1} = cfg('plain_nobase', p0, 0, 'combineFunction', '@(x)x*2', 'overlayList', 1, 'baseSpace', 0, 'baseSpaceInterp', []);
  bs.runs = cell(size(cfgs));
  for k = 1:length(cfgs)
    disp(sprintf('(combinebase_check) run %i of %i: %s', k, length(cfgs), cfgs{k}.label));
    a = baseAnalysis;
    a.clipAcrossOverlays = cfgs{k}.clipAcrossOverlays;
    v = viewSet(v, 'newAnalysis', a);
    bs.runs{k} = runCombine(v, cfgs{k});
  end

  % B2. the runs with baseSpace again, sub2ind letting NaN subscripts through (a stand-in in the
  % script's temporary folder, first on the path for these runs only): R2025b's sub2ind refuses
  % the put-back's NaN subscripts (part B), with the stand-in MATLAB's own code goes on to the
  % put-back
  bs.runsNanSub2indError = '';
  bs.runsNanSub2ind = {};
  try
    writeSub2indStandIn(sub2indDir);
    w = warning('off', 'MATLAB:dispatcher:nameConflict');
    addpath(sub2indDir);
    warning(w);
    rehash path
    clear sub2ind
    bs.whichSub2ind = which('sub2ind');
    % (= [19 NaN NaN] when the stand-in is the one called)
    bs.sub2indProbe = sub2ind([2 3 4], [1 NaN 2], [1 2 NaN], [4 1 1]);
    for k = 1:length(cfgs)
      if ~cfgs{k}.params.baseSpace, continue, end
      disp(sprintf('(combinebase_check) run %i of %i with the NaN sub2ind: %s', k, ...
                   length(cfgs), cfgs{k}.label));
      a = baseAnalysis;
      a.clipAcrossOverlays = cfgs{k}.clipAcrossOverlays;
      v = viewSet(v, 'newAnalysis', a);
      bs.runsNanSub2ind{end+1} = runCombine(v, cfgs{k});
    end
  catch err
    bs.runsNanSub2indError = err.message;
    bs.runsNanSub2indStack = stackText(err);
  end
  if ~isempty(strfind(path, sub2indDir))
    rmpath(sub2indDir);
  end
  clear sub2ind
  rmpath(refreshDir);
  clear refreshMLRDisplay
  deleteView(v);
catch err
  bs.error = err.message;
  bs.errorStack = stackText(err);
  try, rmpath(refreshDir); catch, end
  clear refreshMLRDisplay
  if ~isempty(strfind(path, sub2indDir))
    rmpath(sub2indDir);
  end
  clear sub2ind
end
ref.baseSpace = bs;
cd(origDir);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% C. exportToNewGroup, on a copy of the session in the temporary folder
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
ex = struct('error', '');
copyDir = fullfile(tmpDir, 'sessioncopy');
try
  mkdir(copyDir);
  mkdir(fullfile(copyDir, 'Anatomy'));
  mkdir(fullfile(copyDir, 'Averages'));
  mkdir(fullfile(copyDir, 'Averages', 'corAnal'));
  copyfile(fullfile(sessionDir, 'mrSession.mat'), copyDir);
  [~, flatStem] = fileparts(flatName);
  for e = {'.hdr', '.img', '.mat'}
    copyfile(fullfile(sessionDir, 'Anatomy', [flatStem e{1}]), fullfile(copyDir, 'Anatomy'));
  end
  copyfile(corAnalFile, fullfile(copyDir, 'Averages', 'corAnal'));
  ex.copyDir = copyDir;
  % MLR must be empty now, so that newView reads the COPY's mrSession.mat (never mrQuit: it saves)
  clear global MLR
  cd(copyDir);
  copyReal = pwd;                  % (pwd resolves links: /var is /private/var on a Mac)
  v = newView;
  global MLR
  if isempty(MLR) || ~strcmp(MLR.homeDir, copyReal) || strcmp(MLR.homeDir, sessionReal)
    error('(combinebase_check) the view is not on the copy of the session: stopping before anything is written');
  end
  v = viewSet(v, 'curGroup', viewGet(v, 'groupNum', 'Averages'));
  v = viewSet(v, 'curScan', 1);
  baseAnalysis.clipAcrossOverlays = 0;
  v = viewSet(v, 'newAnalysis', baseAnalysis);
  v = loadAnat(v, flatName, fullfile(copyDir, 'Anatomy'));
  flatBase = viewGet(v, 'currentBase');
  ex.sourceGroup = viewGet(v, 'groupName');
  ex.flatBaseName = viewGet(v, 'baseName', flatBase);
  ex.expectedGroup = [ex.flatBaseName 'Volume'];
  ex.groupsBefore = viewGet(v, 'groupNames');
  addpath(refreshDir);
  clear refreshMLRDisplay
  [v, p0] = combineTransformOverlays(v, [], 'justGetParams=1', 'defaultParams=1');
  p0 = rmfield(p0, 'paramInfo');
  p0.baseSpace = 1;
  p0.baseSpaceInterp = 'linear';
  p0.exportToNewGroup = 1;
  p0.combineFunction = '@(x)x*2';
  p0.overlayList = 1;
  % the first export: the group, scan, base, analysis and overlay are made
  ex.first = struct('error', '');
  try
    v = combineTransformOverlays(v, p0);
    ex.first = recordExport(v, copyDir, ex.expectedGroup);
  catch err
    ex.first.error = err.message;
    ex.first.errorStack = stackText(err);
  end
  % the second: into the group made (the view goes back to the flat and its group)
  ex.second = struct('error', '');
  try
    v = viewSet(v, 'curGroup', viewGet(v, 'groupNum', ex.sourceGroup));
    v = viewSet(v, 'curBase', viewGet(v, 'baseNum', ex.flatBaseName));
    p1 = p0;
    p1.combineFunction = '@(x)x+1';
    v = combineTransformOverlays(v, p1);
    ex.second = recordExport(v, copyDir, ex.expectedGroup);
  catch err
    ex.second.error = err.message;
    ex.second.errorStack = stackText(err);
  end
  rmpath(refreshDir);
  clear refreshMLRDisplay
  deleteView(v);
catch err
  ex.error = err.message;
  ex.errorStack = stackText(err);
  try, rmpath(refreshDir); catch, end
  clear refreshMLRDisplay
end
cd(origDir);
ref.export = ex;
clear global MLR

ref.sessionUnchanged = isequal(sessionBefore, sessionState(sessionDir));
if ~ref.sessionUnchanged
  warning('(combinebase_check) the session folder %s changed while the script ran', sessionDir);
end

outName = fullfile(thisDir, 'reference_combinebase.mat');
% plain save (v7): mrpytools cannot read HDF5/-v7.3 files
save(outName, 'ref', '-v7');
disp(sprintf('(combinebase_check) wrote %s', outName));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function c = cfg(label, p0, clipAcrossOverlays, varargin)
% a run: the default params with some fields changed, and the analysis' clipAcrossOverlays
c.label = label;
c.params = p0;
for i = 1:2:length(varargin)
  c.params.(varargin{i}) = varargin{i+1};
end
c.clipAcrossOverlays = clipAcrossOverlays;

function r = runCombine(v, c)
% combineTransformOverlays on the view (the new overlays stay in memory); what it installed
r = struct;
r.label = c.label;
r.params = c.params;
r.clipAcrossOverlays = c.clipAcrossOverlays;
r.error = '';
n0 = viewGet(v, 'numberofOverlays');
try
  v = combineTransformOverlays(v, c.params);
catch err
  r.error = err.message;
  r.errorStack = stackText(err);
end
n1 = viewGet(v, 'numberofOverlays');
r.names = {}; r.clip = {}; r.range = {}; r.data = {};
for o = n0+1:n1
  ov = viewGet(v, 'overlay', o);
  r.names{end+1} = ov.name;
  r.clip{end+1} = ov.clip;
  r.range{end+1} = ov.range;
  r.data{end+1} = packData(ov.data{1});
end

function p = packData(d)
% an array as its size, the linear indices and values of what is not NaN, and the NaN count
d = double(d);
n = ~isnan(d);
p.size = size(d);
p.idx = find(n);
p.val = d(n);
p.nNaN = nnz(~n);

function r = recordExport(v, copyDir, groupName)
% what exportToNewGroup left in the copy of the session
r = struct('error', '');
r.groupNames = viewGet(v, 'groupNames');
r.groupName = viewGet(v, 'groupName');
r.nScans = viewGet(v, 'nScans');
r.scanDims = viewGet(v, 'dims', 1);
r.baseName = viewGet(v, 'baseName');
r.baseType = viewGet(v, 'baseType');
r.baseDims = viewGet(v, 'baseDims');
r.baseClip = viewGet(v, 'baseClip');
r.baseRotate = viewGet(v, 'rotate');
r.numberofBases = viewGet(v, 'numberofBaseVolumes');
r.analysisName = viewGet(v, 'analysisName');
r.analysisType = viewGet(v, 'analysis').type;
r.overlayNames = viewGet(v, 'overlayNames');
r.nOverlays = viewGet(v, 'numberofOverlays');
r.clipAcrossOverlays = viewGet(v, 'clipAcrossOverlays');
r.overlays = {};
for o = 1:r.nOverlays
  ov = viewGet(v, 'overlay', o);
  s = struct('name', ov.name, 'groupName', ov.groupName, 'type', ov.type, 'clip', ov.clip, ...
             'range', ov.range, 'nData', length(ov.data));
  s.data = packData(ov.data{1});
  r.overlays{end+1} = s;
end
r.tseriesFiles = dirNames(fullfile(copyDir, groupName, 'TSeries'));
r.anatomyFiles = dirNames(fullfile(copyDir, 'Anatomy'));
mrMatFile = fullfile(copyDir, 'mrSession.mat');
g = load(mrMatFile);
r.sessionGroupNames = {g.groups.name};
% the scan's file
ext = mrGetPref('niftiFileExtension');
if isempty(ext), ext = '.img'; end
f = fullfile(copyDir, groupName, 'TSeries', [groupName ext]);
[d, h] = cbiReadNifti(f);
r.scanFile = [groupName ext];
r.scanHdr = struct('dim', h.dim, 'pixdim', h.pixdim, 'datatype', h.datatype, ...
                   'bitpix', h.bitpix, 'qform44', h.qform44, 'sform44', h.sform44, ...
                   'qform_code', h.qform_code, 'sform_code', h.sform_code);
r.scanSize = size(d);
r.scanSlice1 = double(d(:,:,1));
r.scanDepthsEqual = all(arrayfun(@(k) isequaln(d(:,:,k), d(:,:,1)), 1:size(d, 3)));
% the base as saved in the Anatomy folder: the sidecar's base
mats = dir(fullfile(copyDir, 'Anatomy', '*Volume*.mat'));
r.baseSidecars = {mats.name};
if ~isempty(mats)
  s = load(fullfile(copyDir, 'Anatomy', mats(1).name));
  b = s.base;
  r.sidecar = struct('name', b.name, 'type', b.type, 'clip', b.clip, 'rotate', b.rotate);
end

function names = dirNames(d)
% the names in a folder, without '.', '..' and hidden files
if ~exist(d, 'dir')
  names = {};
  return
end
l = dir(d);
names = {l.name};
names = names(~strncmp(names, '.', 1));

function st = sessionState(d)
% a listing of the session folder (names, sizes, dates of the first two levels) and the bytes of
% mrSession.mat and mrLastView.mat's size: compared before and after the script
st = {};
l = dir(d);
for i = 1:length(l)
  if strncmp(l(i).name, '.', 1), continue, end
  st{end+1} = {l(i).name, l(i).bytes, l(i).datenum, l(i).isdir};
  if l(i).isdir
    l2 = dir(fullfile(d, l(i).name));
    for j = 1:length(l2)
      if strncmp(l2(j).name, '.', 1), continue, end
      st{end+1} = {fullfile(l(i).name, l2(j).name), l2(j).bytes, l2(j).datenum, l2(j).isdir};
    end
  end
end
fid = fopen(fullfile(d, 'mrSession.mat'), 'r');
st{end+1} = fread(fid, inf, 'uint8=>uint8');
fclose(fid);

function t = stackText(err)
t = '';
for i = 1:min(5, length(err.stack))
  t = [t sprintf('%s:%i ', err.stack(i).name, err.stack(i).line)];
end

function writeRefreshStandIn(d)
% the stand-in for refreshMLRDisplay: the views here have no window to draw in
mkdir(d);
fid = fopen(fullfile(d, 'refreshMLRDisplay.m'), 'w');
fprintf(fid, 'function [img, base, roi, overlays, altBase] = refreshMLRDisplay(viewNum)\n');
fprintf(fid, '%% combinebase_check''s stand-in: the view has no window to draw in\n');
fprintf(fid, 'img = []; base = []; roi = []; overlays = []; altBase = [];\n');
fclose(fid);

function writeErrorStub(d)
% mrErrorDlg's stand-in: raises the error (recorded by the case's try/catch)
mkdir(d);
fid = fopen(fullfile(d, 'mrErrorDlg.m'), 'w');
fprintf(fid, 'function mrErrorDlg(errstr)\n');
fprintf(fid, '%% combinebase_check''s stand-in: an error the case''s try/catch records (mrTools''\n');
fprintf(fid, '%% own mrErrorDlg stops in the debugger when the verbose preference is ''No'')\n');
fprintf(fid, 'error(''combinebase_check:mrErrorDlg'', ''%%s'', errstr);\n');
fclose(fid);

function writeSub2indStandIn(d)
% part B2's sub2ind: MATLAB's computation (sizes adjusted for trailing singletons and for linear
% indexing of the last dimensions, the subscripts' sizes checked, a subscript out of range an
% error with MATLAB's message), except that a NaN subscript gives a NaN index -- R2025b's sub2ind
% raises 'Out of range subscript.' for it, the range checks of older sub2ind (min and max)
% skipped NaN
if ~exist(d, 'dir'), mkdir(d); end
src = {
  'function ndx = sub2ind(siz, varargin)'
  '% combinebase_check''s stand-in (part B2): MATLAB''s sub2ind, but NaN subscripts give NaN'
  'siz = double(siz(:)'');'
  'nIn = numel(varargin);'
  'if numel(siz) < 2, error(message(''MATLAB:sub2ind:InvalidSize'')); end'
  'if numel(siz) < nIn'
  '  siz = [siz ones(1, nIn - numel(siz))];'
  'elseif numel(siz) > nIn'
  '  siz = [siz(1:nIn-1) prod(siz(nIn:end))];'
  'end'
  's = size(varargin{1});'
  'ndx = zeros(s);'
  'k = 1;'
  'for i = 1:nIn'
  '  x = double(varargin{i});'
  '  if ~isequal(size(x), s), error(message(''MATLAB:sub2ind:SubscriptVectorSize'')); end'
  '  bad = ~isnan(x) & (x < 1 | x > siz(i));'
  '  if any(bad(:)), error(message(''MATLAB:sub2ind:IndexOutOfRange'')); end'
  '  if i == 1'
  '    ndx = x;'
  '  else'
  '    k = k * siz(i-1);'
  '    ndx = ndx + (x - 1) * k;'
  '  end'
  'end'
  };
fid = fopen(fullfile(d, 'sub2ind.m'), 'w');
fprintf(fid, '%s\n', src{:});
fclose(fid);

function b = readBytesIfFile(f)
% the bytes of a file, or [] if there is none
b = [];
if isfile(f)
  fid = fopen(f, 'r');
  b = fread(fid, inf, 'uint8=>uint8');
  fclose(fid);
end

function restorePrefs(prefsFile, prefsExisted, prefsBytes)
% ~/.mrDefaults.mat as it was before the script: the bytes it had, or no file when there was
% none before
if ~prefsExisted
  if isfile(prefsFile)
    delete(prefsFile);
    disp(sprintf('(combinebase_check) Deleted %s, which mrTools made during the check', prefsFile));
  end
  return
end
if ~isequal(readBytesIfFile(prefsFile), prefsBytes)
  fid = fopen(prefsFile, 'w');
  if fid == -1
    warning('(combinebase_check) Could not restore %s', prefsFile);
    return
  end
  fwrite(fid, prefsBytes, 'uint8');
  fclose(fid);
  disp(sprintf('(combinebase_check) Restored %s as it was before', prefsFile));
end

function cleanUp(origDir, tmpDir, oldFigs, errorStubDir, prefsFile, prefsExisted, prefsBytes)
cd(origDir);
if ~isempty(strfind(path, errorStubDir))
  rmpath(errorStubDir);
end
% every other stand-in folder (refreshMLRDisplay, part B2's sub2ind) still on the path after an
% error
entries = strsplit(path, pathsep);
for i = 1:length(entries)
  if strncmp(entries{i}, tmpDir, length(tmpDir))
    rmpath(entries{i});
  end
end
clear mrErrorDlg sub2ind refreshMLRDisplay
newFigs = setdiff(findall(0, 'Type', 'figure'), oldFigs);
for i = 1:length(newFigs)
  try
    set(newFigs(i), 'CloseRequestFcn', 'closereq');
    delete(newFigs(i));
  catch
  end
end
restorePrefs(prefsFile, prefsExisted, prefsBytes);
% mrSetPref writes the whole global mrDEFAULTS back: cleared, the next mrGetPref reads the
% restored file
clear global mrDEFAULTS
if exist(tmpDir, 'dir')
  rmdir(tmpDir, 's');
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
  error('(combinebase_check) %d files match %s in %s: exactly one expected', numel(d), pattern, ...
        folder);
end
name = d(1).name;
