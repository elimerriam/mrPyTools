function glmv2tools_check(sessionDir)
% glmv2tools_check.m
%
%   usage: glmv2tools_check(sessionDir)
%  purpose: MATLAB side of the validation of mrpytools' ROI > Transform (src/mrpytools/roi/
%           transform.py: GLM_v2's transformROIs, expandROI, divideROI) and Analysis > Motion
%           Compensation > Apply MotionComp Transforms (src/mrpytools/analysis/applymotioncomp.py:
%           GLM_v2's applyMotionCompTransform). Writes <this folder>/reference_glmv2tools.mat for
%           tests/test_glmv2tools_reference.py:
%           A. expandROI and divideROI on a synthetic ROI (a closed-form voxel set the Python test
%              rebuilds): every kernel with positive and negative margins, margins of 0 and with
%              a 0 element (MATLAB's kernel is then empty: 0/0, or ones(2*0)), the refusals and
%              errors; divideROI in its three cuts, on 3-row coordinates (as transformROIs passes
%              converted ROIs) and on the native 4-row ones (MATLAB's reshape fails), on an ROI
%              without voxels, and with matchNumberVoxels 0 after rng(20261128,'twister') (and
%              that generator's first numbers, which the Python test compares with numpy's
%              Mersenne twister);
%           B. with the example session (read only), on a view of the Averages group's scan 1
%              with lV1 of mrLastView.mat and the base anat01_mr_0050: getROICoordinates as
%              transformROIs calls it for the scan and the base space, and transformROIs itself
%              in eight cases (the three spaces, one ROI or all at once, 'User Defined', quoted
%              and unquoted text arguments, functions that fail or return nothing), its dialogs
%              answered by stand-ins put on the path for these calls
%              only (mrParamsDialog: the answers below, and a new name for viewSet newROI's
%              'Non unique ROI name' dialog; selectInList: the ROIs below; refreshMLRDisplay:
%              nothing to draw -- the view has no window): the ROIs each case installed;
%           C. applyMotionCompTransform on a small session the script makes in a temporary folder
%              (four closed-form float32 scans, 16 x 18 x 10 x 5, 2 x 2 x 3 mm, TR 1.5 s; mrInit;
%              motionComp on scans 1-2 -- 'the first echo' -- four times: without and with
%              slice-time correction, linear and nearest), then applyMotionCompTransform of each
%              motion compensation onto scans 3-4 into a new group Applied, its dialogs answered
%              by the same stand-ins (the dialog's defaults, the scan lists given), and once
%              with scans that carry no transforms (skipped): the data written, the motion
%              compensations' transforms and params, the new scans' params and .mat files; and
%              interpn's 'nearest' at ties (halfway between two samples on one axis or all),
%              which warpAffineInterp3 uses with nearest interpolation (case 4's slice with
%              slice time 0.5 is sampled halfway between two frames).
%           Read-only for the session given: section B saves nothing (no saveSession, no ROI
%           file, no mrLastView.mat; a folder mrTools makes in it as a side effect is removed if
%           empty, anything else new there is reported); section C works only in the temporary
%           folder (motionComp, saveNewTSeries and saveSession write there: MLR is that
%           session's), deleted at the end. motionComp saves its parameters as the
%           'motionCompDefaultParams' preference: ~/.mrDefaults.mat is put back as it was, and
%           the preferences in memory (the global mrDEFAULTS, which the next mrSetPref would
%           write back whole) are cleared, so that MATLAB reads the file again. Run
%           it with mrLoadRet not running. Every case is in try/catch: one that fails is
%           recorded with its error message and its Python test skips (or compares the error).
%           ref.meta (referenceMeta.m) records the MATLAB version, the mrTools commit, the date
%           and the arguments for validation/reference_manifest.json.
%
%   example (the example session's folder):
%     addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
%     glmv2tools_check('<example session>')

if nargin < 1
  error('(glmv2tools_check) usage: glmv2tools_check(sessionDir), the example session''s folder');
end
metaArgs = {sessionDir};
sessionDir = expandHome(sessionDir);
thisDir = fileparts(mfilename('fullpath'));
origDir = pwd;
tmpDir = tempname;
mkdir(tmpDir);
oldFigs = findall(0, 'Type', 'figure');
sessionBefore = dirNames(sessionDir);
prefsFile = mrDefaultsFilename;
prefsBytes = readBytesIfFile(prefsFile);
cleanupObj = onCleanup(@() cleanUp(origDir, tmpDir, oldFigs, sessionDir, sessionBefore, ...
                                   prefsFile, prefsBytes));

global MLR
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(glmv2tools_check) Please quit mrLoadRet first (mrQuit), then run glmv2tools_check again.');
end

ref = struct;
ref.meta = referenceMeta(mfilename, metaArgs);
ref.matlabVersion = version;
ref.date = datestr(now);
ref.sessionDir = sessionDir;
ref.prefs = struct;
prefNames = {'site', 'defaultPrecision', 'niftiFileExtension', 'verbose'};
for i = 1:length(prefNames)
  ref.prefs.(prefNames{i}) = mrGetPref(prefNames{i});
end

standInDir = fullfile(tmpDir, 'standins');
writeStandIns(standInDir);
% mrTools' mrErrorDlg stops in the debugger (keyboard) when the verbose preference is 'No', and
% no try/catch catches that: a stand-in that raises the error instead is on the path for the
% whole script, so that a case mrErrorDlg ends is recorded with its message and the rest runs
errorStubDir = fullfile(tmpDir, 'errorstub');
writeErrorStub(errorStubDir);
addpath(errorStubDir);
clear mrErrorDlg
fprintf('(glmv2tools_check) mrErrorDlg raises an error during this script (stand-in in %s)\n', ...
        errorStubDir);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% A. expandROI and divideROI on a synthetic ROI
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
a = struct('error', '');
try
  [X, Y, Z] = ndgrid(3:11, -2:6, 5:10);
  sel = (mod(X*7 + Y*3 + Z*5, 4) == 0) | (X + Y == 9);
  a.formula = 'ndgrid(3:11,-2:6,5:10); mod(X*7+Y*3+Z*5,4)==0 | X+Y==9; column-major order';
  roi = struct('name', 'synA', 'coords', [X(sel)'; Y(sel)'; Z(sel)'; ones(1, nnz(sel))], ...
               'xform', eye(4), 'voxelSize', [1 1 1], 'color', 'red');
  a.coords = roi.coords;
  margins = {1, 2, 3, [2 3 1], -1, -2, 1, 2, [1 2 1], -1, 1, -2, 1, -1, [-2 -1], 0, ...
             [1 1 5], [1 2 3 4], 1, [1 -1 1], [2 1], [2 2 0], ...
             0, [-2 -2 0], [-1 -1 0], [-2 0], [2 2 1], [-1 0], 0, 0};
  kernels = {'sphere', 'sphere', 'sphere', 'sphere', 'sphere', 'sphere', 'cube', 'cube', ...
             'cube', 'cube', 'disc', 'disc', 'square', 'square', 'disc', 'sphere', ...
             'square', 'sphere', 'ball', 'sphere', 'sphere', 'sphere', ...
             'cube', 'sphere', 'cube', 'disc', 'sphere', 'square', 'disc', 'square'};
  a.expand = cell(1, length(margins));
  for k = 1:length(margins)
    e = struct('margin', margins{k}, 'kernel', kernels{k}, 'empty', 0, 'coords', [], ...
               'error', '');
    try
      out = expandROI(roi, margins{k}, kernels{k});
      if isempty(out)
        e.empty = 1;
      else
        e.coords = out.coords;
      end
    catch err
      e.error = err.message;
    end
    a.expand{k} = e;
  end
  roi3 = roi;
  roi3.coords = roi.coords(1:3, :);
  cuts = {[2 1 1], [1 2 1], [1 1 3], [2 2 2], [3 2 1], [4 1 2]};
  a.divide = cell(1, length(cuts));
  for k = 1:length(cuts)
    a.divide{k} = divideCase(roi3, cuts{k}, 1);
  end
  a.divideNative = divideCase(roi, [2 1 1], 1);
  empty = roi;
  empty.name = 'synEmpty';
  empty.coords = zeros(4, 0);
  a.divideEmpty = divideCase(empty, [2 3 1], 1);
  rng(20261128, 'twister');
  a.randFirst = rand(1, 5);
  rng(20261128, 'twister');
  a.divideRandom = divideCase(roi3, [3 2 1], 0);
  a.rngSeed = 20261128;
catch err
  a.error = err.message;
end
ref.functions = a;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% B. transformROIs on the example session (read only), its dialogs answered by stand-ins
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
b = struct('error', '');
global gGlmv2tools
try
  cd(sessionDir);
  v = newView;
  viewNum = viewGet(v, 'viewNum');
  v = viewSet(v, 'curGroup', viewGet(v, 'groupNum', 'Averages'));
  v = viewSet(v, 'curScan', 1);
  l = load(fullfile(sessionDir, 'mrLastView.mat'), 'view');
  v = viewSet(v, 'newROI', l.view.ROIs(1));
  clear l
  v = viewSet(v, 'currentROI', 1);
  v = loadAnat(v, 'anat01_mr_0050.nii', fullfile(sessionDir, 'Anatomy'));
  baseNum = viewGet(v, 'currentBase');
  b.roiName = viewGet(v, 'roiName', 1);
  b.roiCoords = viewGet(v, 'roiCoords', 1);
  b.baseName = viewGet(v, 'baseName', baseNum);
  % transformROIs.m:76-94: the coordinates and transforms of the two spaces
  b.scanCoords = getROICoordinates(v, 1, [], [], 'baseNum', []);
  b.baseCoords = getROICoordinates(v, 1, 0, [], 'baseNum', baseNum);
  b.scan = struct('xform', viewGet(v, 'scanXform'), 'sformCode', viewGet(v, 'scanSformCode'), ...
                  'vol2mag', viewGet(v, 'scanVol2mag'), 'vol2tal', viewGet(v, 'scanVol2tal'), ...
                  'voxelSize', viewGet(v, 'scanVoxelSize'));
  b.base = struct('xform', viewGet(v, 'baseXform', baseNum), ...
                  'sformCode', viewGet(v, 'baseSformCode', baseNum), ...
                  'vol2mag', viewGet(v, 'baseVol2mag', baseNum), ...
                  'vol2tal', viewGet(v, 'baseVol2tal', baseNum), ...
                  'voxelSize', viewGet(v, 'baseVoxelSize', baseNum));
  baseString = ['Current Base (' b.baseName ')'];
  % the cases: the dialog's answers, the ROIs chosen, the names newROI's dialog is given. The
  % last one passes the word sphere unquoted: str2num calls MATLAB's sphere function, so
  % expandROI gets a matrix as its kernel and fails (mrPyTools passes the word as text)
  cases = {
    {'expandROI', '', 'One ROI at a time', 'Current scan', '2,cube', 1, {'lV1_scanCube'}}
    {'divideROI', '', 'One ROI at a time', baseString, '2,2,1', 1, {}}
    {'divideROI', '', 'One ROI at a time', 'Native', '2,1,1', 1, {}}
    {'User Defined', 'expandROI', 'One ROI at a time', 'Native', '-1,''sphere''', 1, {'lV1_trim'}}
    {'expandROI', '', 'One ROI at a time', 'Native', '1,disc', 1, {'lV1_disc'}}
    {'expandROI', '', 'All ROIs at once', 'Native', '1,cube', [1 2], {}}
    {'expandROI', '', 'All ROIs at once', 'Native', '2', 2, {'lV1_scanCube2'}}
    {'expandROI', '', 'One ROI at a time', 'Native', '3,sphere', 1, {'lV1_sphereWord'}}};
  b.cases = cell(1, length(cases));
  addpath(standInDir);
  clear mrParamsDialog selectInList refreshMLRDisplay
  for k = 1:length(cases)
    c = cases{k};
    r = struct('transformFunction', c{1}, 'customTransformFunction', c{2}, ...
               'passRoiMode', c{3}, 'roiSpace', c{4}, 'additionalArgs', c{5}, ...
               'roiList', c{6}, 'newNames', {c{7}}, 'error', '');
    try
      gGlmv2tools = struct;
      gGlmv2tools.answers = struct('transformFunction', c{1}, 'customTransformFunction', c{2}, ...
                                   'passRoiMode', c{3}, 'roiSpace', c{4}, 'additionalArgs', c{5});
      gGlmv2tools.roiList = c{6};
      gGlmv2tools.names = c{7};
      before = viewGet(viewNum, 'numberofROIs');
      transformROIs(viewGet(viewNum, 'view'));
      w = viewGet(viewNum, 'view');
      r.roiNames = viewGet(w, 'roiNames');
      r.rois = {};
      for n = before+1:viewGet(w, 'numberofROIs')
        x = viewGet(w, 'roi', n);
        r.rois{end+1} = struct('name', x.name, 'coords', x.coords, 'xform', x.xform, ...
                               'sformCode', x.sformCode, 'voxelSize', x.voxelSize, ...
                               'vol2mag', x.vol2mag, 'vol2tal', x.vol2tal);
      end
    catch err
      r.error = err.message;
    end
    b.cases{k} = r;
  end
  removeStandIns(standInDir);
  deleteView(viewGet(viewNum, 'view'));
catch err
  removeStandIns(standInDir);
  b.error = err.message;
end
cd(origDir);
clear global gGlmv2tools
b.removedFolders = removeNewEmptyDirs(sessionDir, sessionBefore);
ref.transformROIs = b;
clear global MLR

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% C. applyMotionCompTransform on a session made in the temporary folder
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
m = struct('error', '');
global gGlmv2tools
try
  sess = fullfile(tmpDir, 'session');
  mkdir(fullfile(sess, 'Raw', 'TSeries'));
  dims = [16 18 10];
  nFrames = 5;
  kinds = [0 0.5 1 1.5];
  m.dims = dims;
  m.kinds = kinds;
  m.xform = diag([2 2 3 1]);
  m.raw = cell(1, 4);
  for s = 1:4
    data = formulaScan(dims, nFrames, kinds(s));
    m.raw{s} = data;
    hdr = cbiCreateNiftiHeader(data);
    hdr = cbiSetNiftiQform(hdr, m.xform);
    hdr = cbiSetNiftiSform(hdr, m.xform);
    hdr.pixdim(5) = 1.5;
    hdr.xyzt_units = 10;
    cbiWriteNifti(fullfile(sess, 'Raw', 'TSeries', sprintf('run%02d.nii', s)), data, hdr, ...
                  'float32');
  end
  cd(sess);
  [sp, gp] = mrInit([], [], 'justGetParams=1', 'defaultParams=1');
  gp.description = {'echo1 run1', 'echo1 run2', 'echo2 run1', 'echo2 run2'};
  gp.junkFrames = [0 0 0 0];
  gp.nFrames = gp.totalFrames - gp.junkFrames;
  mrInit(sp, gp, 'makeReadme=0');
  clear global MLR
  v = newView;
  viewNum = viewGet(v, 'viewNum');
  rawGroup = viewGet(v, 'groupNum', 'Raw');
  v = viewSet(v, 'curGroup', rawGroup);
  m.sliceTimes = viewGet(v, 'sliceTimes', 3, rawGroup);
  m.descriptions = {viewGet(v, 'description', 3, rawGroup), viewGet(v, 'description', 4, rawGroup)};
  [v, mcp] = motionComp(v, [], 'justGetParams=1', 'defaultParams=1');
  mcp.targetScans = [1 2];
  mcp.baseScan = 1;
  mcp.baseFrame = 'first';
  mcp.crop = [];
  mcp.robust = 0;
  mcp.driftCorrection = 0;
  mcp.gradIntensityCorrection = 0;
  mcp.tSmooth = 0;
  mcp.niters = 3;
  mcp.motionCompGroupName = 'MotionComp';
  if isfield(mcp, 'useMask'), mcp.useMask = 0; end
  settings = {{0, 'middle of TR', 'linear'}, {1, 'middle of TR', 'linear'}, ...
              {0, 'middle of TR', 'nearest'}, {1, 'end of TR', 'nearest'}};
  addpath(standInDir);
  clear mrParamsDialog selectInList refreshMLRDisplay
  m.cases = cell(1, length(settings));
  for k = 1:length(settings)
    r = struct('sliceTimeCorrection', settings{k}{1}, 'sliceTimeString', settings{k}{2}, ...
               'interpMethod', settings{k}{3}, 'error', '');
    try
      p = mcp;
      p.sliceTimeCorrection = settings{k}{1};
      p.sliceTimeString = settings{k}{2};
      p.interpMethod = settings{k}{3};
      motionComp(viewGet(viewNum, 'view'), p);
      w = viewGet(viewNum, 'view');
      mcGroup = viewGet(w, 'groupNum', 'MotionComp');
      mcScans = viewGet(w, 'nScans', mcGroup) + [-1 0];
      r.motionCompScans = mcScans;
      r.transforms = {viewGet(w, 'transforms', mcScans(1), mcGroup), ...
                      viewGet(w, 'transforms', mcScans(2), mcGroup)};
      side1 = viewGet(w, 'params', mcScans(1), mcGroup);
      side2 = viewGet(w, 'params', mcScans(2), mcGroup);
      r.motionParams = {side1.params, side2.params};
      gGlmv2tools = struct('answers', struct, 'roiList', [], 'names', {{}});
      ap = struct('motionCorrectedGroupName', 'MotionComp', 'targetsGroupName', 'Raw', ...
                  'destinationGroupName', 'Applied', 'motionCorrectedScanList', mcScans, ...
                  'targetScanList', [3 4]);
      r.paramsIn = ap;
      [~, apOut] = applyMotionCompTransform(viewGet(viewNum, 'view'), ap);
      r.paramsOut = apOut;
      w = viewGet(viewNum, 'view');
      dg = viewGet(w, 'groupNum', 'Applied');
      n = viewGet(w, 'nScans', dg);
      r.appliedScans = n + [-1 0];
      r.warped = cell(1, 2);
      r.scanParams = cell(1, 2);
      r.sidecar = cell(1, 2);
      for i = 1:2
        sc = n - 2 + i;
        r.warped{i} = loadTSeries(w, sc, 'all', [], [], [], 'single', dg);
        x = viewGet(w, 'scanParams', sc, dg);
        r.scanParams{i} = struct('description', x.description, ...
            'originalFileName', {x.originalFileName}, 'originalGroupName', {x.originalGroupName}, ...
            'junkFrames', x.junkFrames, 'nFrames', x.nFrames, 'totalFrames', x.totalFrames, ...
            'qform44', x.niftiHdr.qform44, 'sform44', x.niftiHdr.sform44, ...
            'fileName', x.fileName);
        r.sidecar{i} = viewGet(w, 'params', sc, dg);
      end
    catch err
      r.error = err.message;
    end
    m.cases{k} = r;
  end
  % scans without transforms (Raw's) as the motion-compensated scans: skipped
  sk = struct('error', '');
  try
    gGlmv2tools = struct('answers', struct, 'roiList', [], 'names', {{}});
    w = viewGet(viewNum, 'view');
    dg = viewGet(w, 'groupNum', 'Applied');
    sk.nBefore = viewGet(w, 'nScans', dg);
    ap = struct('motionCorrectedGroupName', 'Raw', 'targetsGroupName', 'Raw', ...
                'destinationGroupName', 'Applied', 'motionCorrectedScanList', 1, ...
                'targetScanList', 3);
    applyMotionCompTransform(viewGet(viewNum, 'view'), ap);
    sk.nAfter = viewGet(viewGet(viewNum, 'view'), 'nScans', dg);
  catch err
    sk.error = err.message;
  end
  m.skipped = sk;
  % interpn's 'nearest' at ties, called as warpAffineInterp3 calls it (row vectors of query
  % coordinates, extrapolation value NaN): halfway between two samples on one axis, on all four
  ties = struct('error', '');
  try
    ties.volume = reshape(1:81, 3, 3, 3, 3);
    ties.q = [1.5 2.5 2 2 2 2 2 2 2.5 1.5 3.5
              2 2 1.5 2.5 2 2 2 2 2.5 1.5 2
              2 2 2 2 1.5 2.5 2 2 2.5 1.5 2
              2 2 2 2 2 2 1.5 2.5 2.5 1.5 2];
    ties.values = interpn(ties.volume, ties.q(1,:), ties.q(2,:), ties.q(3,:), ties.q(4,:), ...
                          'nearest', NaN);
  catch err
    ties.error = err.message;
  end
  m.nearestTies = ties;
  removeStandIns(standInDir);
  deleteView(viewGet(viewNum, 'view'));
catch err
  removeStandIns(standInDir);
  m.error = err.message;
end
cd(origDir);
clear global gGlmv2tools
clear global MLR
ref.applyMotionComp = m;

outName = fullfile(thisDir, 'reference_glmv2tools.mat');
% plain save (v7): mrpytools cannot read HDF5/-v7.3 files
save(outName, 'ref', '-v7');
disp(sprintf('(glmv2tools_check) wrote %s', outName));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function d = divideCase(roi, cut, match)
% divideROI, then the parts' names and coordinates
d = struct('cut', cut, 'match', match, 'names', {{}}, 'coords', {{}}, 'error', '');
try
  rois = divideROI(roi, cut(1), cut(2), cut(3), match);
  for i = 1:length(rois)
    d.names{end+1} = rois(i).name;
    d.coords{end+1} = rois(i).coords;
  end
catch err
  d.error = err.message;
end

function data = formulaScan(dims, nFrames, kind)
% the scans of section C (the Python test writes the data recorded here)
[X, Y, Z] = ndgrid(1:dims(1), 1:dims(2), 1:dims(3));
data = zeros([dims nFrames]);
for f = 1:nFrames
  dx = 0.3*f; dy = -0.2*f; dz = 0.1*f;
  data(:,:,:,f) = 1000 + 200*sin((X+dx)/4).*cos((Y+dy)/5) + 150*sin((Z+dz)/3 + (X+dx)/7) ...
      + 60*kind*cos((Y+dy)/3) + 20*f;
end
data = single(data);

function writeStandIns(d)
% stand-ins for the dialogs of transformROIs, viewSet newROI and applyMotionCompTransform, and
% for refreshMLRDisplay (the script's views have no window)
mkdir(d);
fid = fopen(fullfile(d, 'mrParamsDialog.m'), 'w');
fprintf(fid, 'function params = mrParamsDialog(paramsInfo, titleString, varargin)\n');
fprintf(fid, '%% glmv2tools_check''s stand-in: newROI''s name dialog gets the next name of\n');
fprintf(fid, '%% gGlmv2tools.names, any other dialog its defaults with gGlmv2tools.answers\n');
fprintf(fid, 'global gGlmv2tools\n');
fprintf(fid, 'if nargin > 1 && strcmp(titleString, ''Non unique ROI name, please change'')\n');
fprintf(fid, '  if isempty(gGlmv2tools.names), params = []; return, end\n');
fprintf(fid, '  params = struct(''roiName'', gGlmv2tools.names{1}, ''replace'', 0);\n');
fprintf(fid, '  gGlmv2tools.names(1) = [];\n');
fprintf(fid, '  return\n');
fprintf(fid, 'end\n');
fprintf(fid, 'params = mrParamsDefault(paramsInfo);\n');
fprintf(fid, 'f = fieldnames(gGlmv2tools.answers);\n');
fprintf(fid, 'for i = 1:length(f)\n');
fprintf(fid, '  params.(f{i}) = gGlmv2tools.answers.(f{i});\n');
fprintf(fid, 'end\n');
fclose(fid);
fid = fopen(fullfile(d, 'selectInList.m'), 'w');
fprintf(fid, 'function [numberList, names] = selectInList(thisView, type, title, preselected, groupNum)\n');
fprintf(fid, '%% glmv2tools_check''s stand-in: the ROIs in gGlmv2tools.roiList, the scans preselected\n');
fprintf(fid, 'global gGlmv2tools\n');
fprintf(fid, 'names = {};\n');
fprintf(fid, 'if any(strcmpi(type, {''rois'', ''roi''}))\n');
fprintf(fid, '  numberList = gGlmv2tools.roiList;\n');
fprintf(fid, 'else\n');
fprintf(fid, '  numberList = preselected;\n');
fprintf(fid, 'end\n');
fclose(fid);
fid = fopen(fullfile(d, 'refreshMLRDisplay.m'), 'w');
fprintf(fid, 'function [img, base, roi, overlays, altBase] = refreshMLRDisplay(viewNum)\n');
fprintf(fid, '%% glmv2tools_check''s stand-in: the view has no window to draw in\n');
fprintf(fid, 'img = []; base = []; roi = []; overlays = []; altBase = [];\n');
fclose(fid);

function writeErrorStub(d)
% mrErrorDlg's stand-in: raises the error (recorded by the case's try/catch)
mkdir(d);
fid = fopen(fullfile(d, 'mrErrorDlg.m'), 'w');
fprintf(fid, 'function mrErrorDlg(errstr)\n');
fprintf(fid, '%% glmv2tools_check''s stand-in: an error the case''s try/catch records (mrTools''\n');
fprintf(fid, '%% own mrErrorDlg stops in the debugger when the verbose preference is ''No'')\n');
fprintf(fid, 'error(''glmv2tools_check:mrErrorDlg'', ''%%s'', errstr);\n');
fclose(fid);

function removeStandIns(d)
if ~isempty(strfind(path, d))
  rmpath(d);
end
clear mrParamsDialog selectInList refreshMLRDisplay

function names = dirNames(d)
% the names in a folder, without '.', '..' and hidden files (.DS_Store, ...)
l = dir(d);
names = {l.name};
names = names(~strncmp(names, '.', 1));

function removed = removeNewEmptyDirs(sessionDir, before)
% folders mrTools makes in the session as a side effect are removed if this script made them and
% they are empty; anything else new in the session folder is reported
removed = {};
added = setdiff(dirNames(sessionDir), before);
for i = 1:length(added)
  p = fullfile(sessionDir, added{i});
  if isfolder(p) && isempty(dirNames(p))
    rmdir(p);
    removed{end+1} = added{i};
    disp(sprintf('(glmv2tools_check) Removed the empty folder %s that mrTools made', p));
  else
    warning('(glmv2tools_check) %s is new in the session folder', p);
  end
end

function b = readBytes(f)
fid = fopen(f, 'r');
b = fread(fid, inf, 'uint8=>uint8');
fclose(fid);

function b = readBytesIfFile(f)
% the bytes of a file, or [] if there is none
b = [];
if isfile(f)
  b = readBytes(f);
end

function restorePrefs(prefsFile, prefsBytes)
% ~/.mrDefaults.mat as it was before the script (motionComp saves motionCompDefaultParams)
if isempty(prefsBytes)
  if isfile(prefsFile)
    warning('(glmv2tools_check) %s was made by mrTools during the check', prefsFile);
  end
  return
end
if ~isequal(readBytesIfFile(prefsFile), prefsBytes)
  fid = fopen(prefsFile, 'w');
  if fid == -1
    warning('(glmv2tools_check) Could not restore %s', prefsFile);
    return
  end
  fwrite(fid, prefsBytes, 'uint8');
  fclose(fid);
  disp(sprintf('(glmv2tools_check) Restored %s as it was before', prefsFile));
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

function cleanUp(origDir, tmpDir, oldFigs, sessionDir, sessionBefore, prefsFile, prefsBytes)
cd(origDir);
removeStandIns(fullfile(tmpDir, 'standins'));
errorStubDir = fullfile(tmpDir, 'errorstub');
if ~isempty(strfind(path, errorStubDir))
  rmpath(errorStubDir);
end
clear mrErrorDlg
closeNewFigures(oldFigs);
removeNewEmptyDirs(sessionDir, sessionBefore);
restorePrefs(prefsFile, prefsBytes);
% MATLAB keeps the preferences in the global mrDEFAULTS and mrSetPref writes the whole struct
% back: with motionComp's motionCompDefaultParams still in memory, the next mrSetPref (a later
% mrLoadRet in this MATLAB session) would write it into the file again. Cleared, the next
% mrGetPref reads the restored file.
clear global mrDEFAULTS
clear global gGlmv2tools
if exist(tmpDir, 'dir')
  rmdir(tmpDir, 's');
end

function p = expandHome(p)
if ~isempty(p) && p(1) == '~'
  p = fullfile(getenv('HOME'), p(2:end));
end
