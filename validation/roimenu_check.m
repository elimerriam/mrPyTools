function roimenu_check(sessionDir)
% roimenu_check.m
%
%   usage: roimenu_check(sessionDir)
%  purpose: MATLAB side of the validation of mrpytools' ROI > Convert (src/mrpytools/roi/
%           convert.py: convertROICorticalDepth -- Convert cortical depth -- and convertROI --
%           Convert coordinates) and ROI > Show > Set Group (src/mrpytools/roi/groups.py:
%           mrLoadRetGUI.m's setROIGroupMenuItem_Callback with setSpecialGroupAll,
%           setSpecialGroupBeginsWith and setSpecialGroupContains). Writes
%           <this folder>/reference_roimenu.mat for tests/test_roimenu_reference.py.
%
%           On the example session (read only), a view of the Averages group's scan 1 with the
%           five bases of mrLastView.mat in its order (1-2 the surfaces *_left_WM / *_right_WM,
%           3-4 the flats, 5 the volume tseries-<date>-<time>; their names found by the parts
%           without the subject's ID or the date: exactly one must match each), the left flat
%           current:
%           A. convertROICorticalDepth with params (MATLAB then converts every ROI: each case
%              has its ROIs alone in the view) in 26 cases -- both conversion types,
%              excludeOtherVoxels 0 and 1, reference / min / max / step settings (0:1/3:1 among
%              them, an empty depth list, and a depth, 1000, whose voxels are all off the
%              volume), lV1 of mrLastView.mat created on the loaded left flat (also with the
%              right flat current), lV1 with roiCreatedOnBase not set, naming
%              a base not loaded and naming the loaded volume, lV1 in the volume's frame (its
%              restriction passes 3-row coordinates to modifyROI), lV1 with right-hemisphere
%              voxels (8000: 15% on the flat; 13000: 10% minus), lV1 and an ROI of surface voxels
%              across y = 176 on the left surface (its coordMap.dims is 256 x 176 x 256), an ROI
%              named 'a', two ROIs at once: each ROI before and after, prevROIcoords (Undo), the
%              current ROI, the error, the warnings (mrWarnDlg's stand-in) and what the command
%              window showed (evalc);
%           B. convertROICorticalDepth's two dialogs (stand-in mrParamsDialog): their rows and
%              defaults for the base's cortical depth [0.5 0.5] and [0.7 0.3], an ROI whose name
%              fixBadChars changes, Cancel in the parameter dialog (MATLAB asks for the ROIs all
%              the same) and in the ROI list;
%           C. convertROI with its dialog answered by the stand-in, newROI's name dialog by the
%              names given: the dialog's rows (the ROIs' spaces: the current scan's, the current
%              base's, another base's, unknown), 'Convert coordinates' into the current scan, the
%              volume, the other flat, a surface, 'Only adopt xform', an ROI named 'a' (the
%              current ROI is converted instead), and a view without a base (an error);
%           D. Set Group: setROIGroupMenuItem_Callback and its three callbacks, written verbatim
%              from mrLoadRetGUI.m (local functions there) into a temporary folder, on a view of
%              ROIs lV1, lV2, rV1 (and lh.V1_exvivo) with the group lV2: the stand-in
%              mrParamsDialog presses the buttons and types into the fields as each case says,
%              calling the rows' callbacks as mrParamsDialog's buttonHandler does
%              (callbackEval), and a stand-in mrParamsSet sets the dialog's fields: the fields
%              after each action, a callback's error, the group and showROIs after OK (or
%              Cancel), and nothing without ROIs.
%           Every case is in try/catch: one that fails is recorded with its error message (the
%           stand-ins' state is reset before each case's try, so a case that fails early records
%           no other case's warnings or dialogs).
%           Nothing is saved into the session (no saveROI, saveSession or mrLastView.mat; a
%           folder mrTools makes in it as a side effect is removed if empty, anything else new
%           there is reported). The stand-ins (mrParamsDialog, mrParamsSet, mrWarnDlg,
%           refreshMLRDisplay, mrErrorDlg -- which would stop in the debugger when the verbose
%           preference is 'No') are on the path for this script only. Run it with mrLoadRet not
%           running. ref.meta (referenceMeta.m) records the MATLAB version, the mrTools commit,
%           the date and the arguments.
%
%   example (the example session's folder):
%     addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
%     roimenu_check('<example session>')

if nargin < 1
  error('(roimenu_check) usage: roimenu_check(sessionDir), the example session''s folder');
end
metaArgs = {sessionDir};
sessionDir = expandHome(sessionDir);
thisDir = fileparts(mfilename('fullpath'));
origDir = pwd;
tmpDir = tempname;
mkdir(tmpDir);
oldFigs = findall(0, 'Type', 'figure');
sessionBefore = dirNames(sessionDir);
cleanupObj = onCleanup(@() cleanUp(origDir, tmpDir, oldFigs, sessionDir, sessionBefore));

global MLR
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(roimenu_check) Please quit mrLoadRet first (mrQuit), then run roimenu_check again.');
end

ref = struct;
ref.meta = referenceMeta(mfilename, metaArgs);
ref.matlabVersion = version;
ref.date = datestr(now);
ref.sessionDir = sessionDir;
ref.prefs = struct('corticalDepthBins', mrGetPref('corticalDepthBins'), ...
                   'verbose', mrGetPref('verbose'));

% the stand-ins, for the whole script (removed by cleanUp)
standInDir = fullfile(tmpDir, 'standins');
writeStandIns(standInDir);
extractLocalFunctions(which('mrLoadRetGUI'), {'setROIGroupMenuItem_Callback', ...
    'setSpecialGroupAll', 'setSpecialGroupBeginsWith', 'setSpecialGroupContains'}, standInDir);
addpath(standInDir);
clear mrParamsDialog mrParamsSet mrWarnDlg refreshMLRDisplay mrErrorDlg
clear setROIGroupMenuItem_Callback setSpecialGroupAll setSpecialGroupBeginsWith setSpecialGroupContains
fprintf('(roimenu_check) stand-ins and the Set Group functions of mrLoadRetGUI.m in %s\n', ...
        standInDir);
global gRoimenu
gRoimenu = newState;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the view: Averages scan 1, the five bases of mrLastView.mat, the left flat current
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
viewNum = [];
try
  cd(sessionDir);
  v = newView;
  viewNum = viewGet(v, 'viewNum');
  v = viewSet(v, 'curGroup', viewGet(v, 'groupNum', 'Averages'));
  v = viewSet(v, 'curScan', 1);
  l = load(fullfile(sessionDir, 'mrLastView.mat'), 'view');
  for b = 1:length(l.view.baseVolumes)
    v = viewSet(v, 'newBase', l.view.baseVolumes(b));
  end
  % the bases' names, found by the parts that carry no subject ID or date (<subject>_left_WM,
  % x<subject>_left_WM_Flat_77_44_114_Rad45, ..., tseries-<date>-<time>), and the name of a base
  % that is not loaded, x<subject>_notLoaded
  lastNames = {l.view.baseVolumes.name};
  leftWMName = oneName(lastNames, '*_left_WM');
  leftFlatName = oneName(lastNames, '*_left_WM_Flat_77_44_114_Rad45');
  rightFlatName = oneName(lastNames, '*_right_WM_Flat_114_53_118_Rad45');
  tsName = oneName(lastNames, 'tseries-*');
  notLoadedName = ['x' strrep(leftWMName, '_left_WM', '') '_notLoaded'];
  lv1 = l.view.ROIs(1);
  clear l
  v = viewSet(v, 'curBase', 3);
  ref.baseNames = viewGet(v, 'baseNames');
  ref.lv1 = lv1.coords;
  ref.viewError = '';
catch err
  ref.viewError = err.message;
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% A. convertROICorticalDepth with params
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
A = struct('error', '');
try
  if ~isempty(ref.viewError), error('%s', ref.viewError); end
  P = 'Project through depth';
  R = 'Restrict to reference depth';
  p1 = depthParams(P, 0.5, 0, 0.1, 1, 1);
  % the ROIs (each case installs its own with viewSet newROI)
  rLV1 = lv1;
  rNoBase = renamed(lv1, 'lV1_noBase', '');
  rNotLoaded = renamed(lv1, 'lV1_notLoaded', notLoadedName);
  rVolume = renamed(lv1, 'lV1_volume', tsName);
  rOnSurface = renamed(lv1, 'lV1_onSurface', leftWMName);
  rA = renamed(lv1, 'a', leftFlatName);
  % lV1 in the volume's frame (getROICoordinates' voxels of base 5, its xform and voxel size)
  setRois(viewNum, {lv1}, 1, 3);
  w = viewGet(viewNum, 'view');
  c = getROICoordinates(w, 1, 0, [], 'baseNum', 5);
  rFrame = renamed(lv1, 'lV1_frame', '');
  rFrame.coords = [c; ones(1, size(c, 2))];
  rFrame.xform = viewGet(w, 'baseXform', 5);
  rFrame.voxelSize = viewGet(w, 'baseVoxelSize', 5);
  rFrame.sformCode = viewGet(w, 'baseSformCode', 5);
  % right-hemisphere voxels: the right flat's at 0:0.1:1 that the left flat never shows
  depths = 0:0.1:1;
  cmL = viewGet(w, 'baseCoordMap', 3, depths);
  cmR = viewGet(w, 'baseCoordMap', 4, depths);
  off = setdiff(allLinear(cmR), allLinear(cmL));
  [x, y, z] = ind2sub(cmR.dims, off(1:13000));
  offCoords = [x(:)'; y(:)'; z(:)'; ones(1, 13000)];
  rPartly = renamed(lv1, 'lV1_partlyOff', leftFlatName);
  rPartly.coords = [lv1.coords offCoords(:, 1:8000)];
  rMostly = renamed(lv1, 'lV1_mostlyOff', leftFlatName);
  rMostly.coords = [lv1.coords offCoords];
  % surface voxels across y = 176 on the left surface (depth 0.5)
  cmS = viewGet(w, 'baseCoordMap', 1, 0.5);
  s = round(squeeze(cmS.coords));
  sel = s(:,2) >= 170 & s(:,2) <= 182 & s(:,3) >= 128 & s(:,3) <= 140;
  across = unique(s(sel,:), 'rows')';
  rAcross = renamed(lv1, 'across', leftWMName);
  rAcross.coords = [across; ones(1, size(across, 2))];
  % the cases: label, ROIs, current ROI, current base, params
  cases = {
    {'lv1_p1', {rLV1}, 1, 3, p1}
    {'lv1_exclude0', {rLV1}, 1, 3, depthParams(P, 0.5, 0, 0.1, 1, 0)}
    {'lv1_ref03', {rLV1}, 1, 3, depthParams(P, 0.3, 0.2, 0.2, 0.8, 1)}
    {'lv1_third', {rLV1}, 1, 3, depthParams(P, 0.5, 0, 1/3, 1, 1)}
    {'lv1_restrict', {rLV1}, 1, 3, depthParams(R, 0.5, 0, 0.1, 1, 1)}
    {'lv1_restrict07', {rLV1}, 1, 3, depthParams(R, 0.7, 0, 0.1, 1, 0)}
    {'lv1_empty', {rLV1}, 1, 3, depthParams(P, 0.5, 0.8, 0.1, 0.2, 1)}
    {'lv1_offVolume', {rLV1}, 1, 3, depthParams(P, 0.5, 1000, 1, 1000, 1)}
    {'lv1_offVolume_exclude0', {rLV1}, 1, 3, depthParams(P, 0.5, 1000, 1, 1000, 0)}
    {'lv1_rightCurrent', {rLV1}, 1, 4, p1}
    {'noBase_right', {rNoBase}, 1, 4, p1}
    {'noBase_left', {rNoBase}, 1, 3, p1}
    {'notLoaded', {rNotLoaded}, 1, 3, p1}
    {'volume', {rVolume}, 1, 3, p1}
    {'frame_project', {rFrame}, 1, 3, p1}
    {'frame_restrict', {rFrame}, 1, 3, depthParams(R, 0.5, 0, 0.1, 1, 1)}
    {'mostlyOff', {rMostly}, 1, 3, p1}
    {'partlyOff_restrict', {rPartly}, 1, 3, depthParams(R, 0.5, 0, 0.1, 1, 1)}
    {'partlyOff_project', {rPartly}, 1, 3, p1}
    {'partlyOff_exclude0', {rPartly}, 1, 3, depthParams(P, 0.5, 0, 0.1, 1, 0)}
    {'surface_project', {rOnSurface}, 1, 1, p1}
    {'surface_restrict', {rOnSurface}, 1, 1, depthParams(R, 0.5, 0, 0.1, 1, 1)}
    {'across_project', {rAcross}, 1, 1, p1}
    {'across_restrict', {rAcross}, 1, 1, depthParams(R, 0.5, 0, 0.1, 1, 1)}
    {'oneCharacterName', {rA}, 1, 3, p1}
    {'two_rois', {rLV1, rPartly}, 2, 3, p1}};
  A.cases = cell(1, length(cases));
  for k = 1:length(cases)
    A.cases{k} = depthCase(viewNum, cases{k});
  end
catch err
  A.error = err.message;
end
ref.depth = A;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% B. convertROICorticalDepth's dialogs
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
B = struct('error', '');
try
  if ~isempty(ref.viewError), error('%s', ref.viewError); end
  rBad = renamed(lv1, 'lh.V1_x', leftFlatName);
  dcases = {
    {'project_bad_name', [0.5 0.5], struct('conversionType', 'Project through depth'), ...
     struct('lh_period_V1_x', 1)}
    {'cancel_params', [0.7 0.3], 'cancel', struct('all', 1)}
    {'cancel_rois', [0.7 0.3], struct('conversionType', 'Restrict to reference depth'), ...
     'cancel'}};
  B.cases = cell(1, length(dcases));
  for k = 1:length(dcases)
    d = dcases{k};
    % (the answers and a fresh stand-in state before the try: a case that fails before its
    % dialogs records its own answers and no other case's titles)
    r = struct('label', d{1}, 'corticalDepth', d{2}, 'depthAnswer', {d{3}}, ...
               'roiAnswer', {d{4}}, 'error', '', 'titles', {{}}, 'infos', {{}}, ...
               'before', {{}}, 'after', {{}}, 'messages', '');
    gRoimenu = newState;
    gRoimenu.depthAnswer = d{3};
    gRoimenu.roiAnswer = d{4};
    try
      setRois(viewNum, {lv1, rBad}, 1, 3);
      w = viewGet(viewNum, 'view');
      w = viewSet(w, 'corticalDepth', d{2}, 3);
      gRoimenu = newState;
      gRoimenu.depthAnswer = d{3};
      gRoimenu.roiAnswer = d{4};
      r.before = roiCoordsList(viewNum);
      r.messages = evalc('convertROICorticalDepth(viewGet(viewNum, ''view''));');
    catch err
      r.error = err.message;
    end
    r.titles = gRoimenu.titles;
    r.infos = gRoimenu.infos;
    r.after = roiCoordsList(viewNum);
    B.cases{k} = r;
  end
  w = viewGet(viewNum, 'view');
  viewSet(w, 'corticalDepth', [0.5 0.5], 3);
catch err
  B.error = err.message;
end
ref.depthDialogs = B;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% C. convertROI
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
C = struct('error', '');
try
  if ~isempty(ref.viewError), error('%s', ref.viewError); end
  setRois(viewNum, {lv1}, 1, 3);
  w = viewGet(viewNum, 'view');
  c = getROICoordinates(w, 1, [], [], 'baseNum', []);
  rScan = renamed(lv1, 'lV1scan', '');
  rScan.coords = [c; ones(1, size(c, 2))];
  rScan.xform = viewGet(w, 'scanXform');
  rScan.voxelSize = viewGet(w, 'scanVoxelSize');
  rScan.sformCode = viewGet(w, 'scanSformCode');
  rScan.vol2mag = viewGet(w, 'scanVol2mag');
  rScan.vol2tal = viewGet(w, 'scanVol2tal');
  rFrame.name = 'lV1t';
  rOdd = renamed(lv1, 'lV1 odd', '');
  rOdd.xform(2, 4) = rOdd.xform(2, 4) + 7;
  four = {lv1, rScan, rFrame, rOdd};
  rOne = renamed(lv1, 'a', '');
  rOne.coords = [80; 50; 120; 1];
  cc = {
    {'rows', four, struct(), {}}
    {'lv1_to_scan', four, struct('conversionType', 'Convert coordinates', ...
                                 'destinationSpace', 'current scan', 'lV1', 1), {'lV1_c2'}}
    {'lv1_to_volume', four, struct('conversionType', 'Convert coordinates', ...
                                   'destinationSpace', tsName, 'lV1', 1), ...
     {'lV1_c3'}}
    {'lv1_to_other_flat', four, struct('conversionType', 'Convert coordinates', ...
        'destinationSpace', rightFlatName, 'lV1', 1), {'lV1_c4'}}
    {'lv1_adopt_scan', four, struct('conversionType', 'Only adopt xform', ...
                                    'destinationSpace', 'current scan', 'lV1', 1), {'lV1_c5'}}
    {'scan_to_scan', four, struct('conversionType', 'Convert coordinates', ...
                                  'destinationSpace', 'current scan', 'lV1scan', 1), ...
     {'lV1scan_c6'}}
    {'frame_to_surface', four, struct('conversionType', 'Convert coordinates', ...
                                      'destinationSpace', leftWMName, 'lV1t', 1), ...
     {'lV1t_c7'}}
    {'one_character_name', {lv1, rOne}, struct('conversionType', 'Only adopt xform', ...
                                               'destinationSpace', 'current scan', 'a', 1), ...
     {'x_c8'}}};
  C.cases = cell(1, length(cc));
  for k = 1:length(cc)
    C.cases{k} = coordCase(viewNum, cc{k});
  end
  % a view without a base anatomy
  r = struct('label', 'no_base', 'error', '', 'titles', {{}}, 'messages', '');
  gRoimenu = newState;
  try
    w2 = newView;
    viewNum2 = viewGet(w2, 'viewNum');
    w2 = viewSet(w2, 'curGroup', viewGet(w2, 'groupNum', 'Averages'));
    w2 = viewSet(w2, 'newROI', lv1);
    gRoimenu = newState;
    gRoimenu.coordAnswer = struct('conversionType', 'Convert coordinates', ...
                                  'destinationSpace', 'current scan', 'lV1', 1);
    r.messages = evalc('convertROI(viewGet(viewNum2, ''view''));');
  catch err
    r.error = err.message;
  end
  r.titles = gRoimenu.titles;
  try
    deleteView(viewGet(viewNum2, 'view'));
  catch
  end
  C.noBase = r;
catch err
  C.error = err.message;
end
ref.coordinates = C;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% D. ROI > Show > Set Group
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
D = struct('error', '');
try
  w3 = newView;
  viewNum3 = viewGet(w3, 'viewNum');
  three = {'lV1', 'lV2', 'rV1'};
  four = {'lV1', 'lV2', 'rV1', 'lh.V1_exvivo'};
  gc = {
    {'ok', three, {}, 0, 'all perimeter'}
    {'all', three, {{'all', []}}, 0, 'all'}
    {'none', three, {{'none', []}}, 0, 'selected perimeter'}
    {'begins_lV', three, {{'begins', 'lV'}}, 0, 'hide'}
    {'begins_empty', three, {{'begins', 'r'}, {'begins', ''}}, 0, 'group'}
    {'contains_V1', three, {{'contains', 'V1'}}, 0, 'group perimeter'}
    {'contains_empty', three, {{'contains', 'V1'}, {'contains', ''}}, 0, 'all'}
    {'contains_case', three, {{'contains', 'v1'}}, 0, 'selected'}
    {'bad_name', four, {{'all', []}, {'begins', 'l'}, {'contains', 'V'}}, 0, 'all perimeter'}
    {'cancel', three, {{'all', []}}, 1, 'all'}
    {'no_roi', {}, {}, 0, 'all'}};
  D.cases = cell(1, length(gc));
  for k = 1:length(gc)
    D.cases{k} = groupCase(viewNum3, gc{k});
  end
  deleteView(viewGet(viewNum3, 'view'));
catch err
  D.error = err.message;
end
ref.setGroup = D;

if ~isempty(viewNum)
  try
    deleteView(viewGet(viewNum, 'view'));
  catch
  end
end
cd(origDir);
ref.removedFolders = removeNewEmptyDirs(sessionDir, sessionBefore);
clear global MLR
clear global gRoimenu

outName = fullfile(thisDir, 'reference_roimenu.mat');
% plain save (v7): mrpytools cannot read HDF5/-v7.3 files
save(outName, 'ref', '-v7');
disp(sprintf('(roimenu_check) wrote %s', outName));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function s = newState
% the stand-ins' answers and records
s = struct('titles', {{}}, 'infos', {{}}, 'warnings', {{}}, 'names', {{}}, ...
           'depthAnswer', [], 'roiAnswer', [], 'coordAnswer', [], 'actions', {{}}, ...
           'cancel', 0, 'dialog', [], 'group', [], 'setCalls', 0);

function p = depthParams(conversionType, referenceDepth, minDepth, depthStep, maxDepth, exclude)
p = struct('conversionType', conversionType, 'referenceDepth', referenceDepth, ...
           'minDepth', minDepth, 'depthStep', depthStep, 'maxDepth', maxDepth, ...
           'excludeOtherVoxels', exclude);

function roi = renamed(roi, name, createdOnBase)
roi.name = name;
roi.createdOnBase = createdOnBase;

function lin = allLinear(cm)
% the voxels (linear indices, sorted) of a coordMap at all its depths
c = round(cm.coords);
lin = mrSub2ind(cm.dims, c(:,:,:,1,:), c(:,:,:,2,:), c(:,:,:,3,:));
lin = unique(lin(~isnan(lin)));

function setRois(viewNum, rois, current, curBase)
% the view's ROIs replaced by rois (viewSet newROI), the current ROI and base set, no undo state
w = viewGet(viewNum, 'view');
n = viewGet(w, 'nROIs');
if n > 0
  w = viewSet(w, 'deleteROI', 1:n);
end
for i = 1:length(rois)
  w = viewSet(w, 'newROI', rois{i});
end
w = viewSet(w, 'curBase', curBase);
if ~isempty(current)
  w = viewSet(w, 'currentROI', current);
end
viewSet(w, 'prevROIcoords', '');

function list = roiCoordsList(viewNum)
w = viewGet(viewNum, 'view');
list = {};
for i = 1:viewGet(w, 'nROIs')
  list{end+1} = viewGet(w, 'roiCoords', i);
end

function out = roiRecord(roi)
% the fields of an ROI the comparison needs (no date)
out = struct('name', roi.name, 'coords', roi.coords, 'xform', roi.xform, ...
             'voxelSize', roi.voxelSize, 'sformCode', roi.sformCode, 'vol2mag', roi.vol2mag, ...
             'vol2tal', roi.vol2tal, 'createdOnBase', roi.createdOnBase, ...
             'displayOnBase', roi.displayOnBase, 'color', roi.color);

function r = depthCase(viewNum, c)
global gRoimenu
r = struct('label', c{1}, 'current', c{3}, 'curBase', c{4}, 'params', c{5}, 'rois', {{}}, ...
           'error', '', 'messages', '', 'warnings', {{}}, 'after', {{}}, ...
           'prevROIcoords', [], 'currentROI', [], 'curBaseAfter', []);
% (a fresh stand-in state before the try: a case that fails before its conversion records no
% other case's warnings; again after the set-up, so that only the conversion's are recorded)
gRoimenu = newState;
try
  setRois(viewNum, c{2}, c{3}, c{4});
  w = viewGet(viewNum, 'view');
  for i = 1:viewGet(w, 'nROIs')
    r.rois{end+1} = roiRecord(viewGet(w, 'roi', i));
  end
  gRoimenu = newState;
  p = c{5};
  r.messages = evalc('convertROICorticalDepth(viewGet(viewNum, ''view''), p);');
catch err
  r.error = err.message;
end
r.warnings = gRoimenu.warnings;
w = viewGet(viewNum, 'view');
r.after = roiCoordsList(viewNum);
r.prevROIcoords = viewGet(w, 'prevROIcoords');
r.currentROI = viewGet(w, 'currentROI');
r.curBaseAfter = viewGet(w, 'curBase');

function r = coordCase(viewNum, c)
global gRoimenu
r = struct('label', c{1}, 'answer', c{3}, 'names', {c{4}}, 'rois', {{}}, 'error', '', ...
           'messages', '', 'titles', {{}}, 'infos', {{}}, 'warnings', {{}}, 'after', {{}}, ...
           'currentROI', []);
gRoimenu = newState;                     % (as in depthCase)
gRoimenu.coordAnswer = c{3};
gRoimenu.names = c{4};
try
  setRois(viewNum, c{2}, 1, 3);
  w = viewGet(viewNum, 'view');
  for i = 1:viewGet(w, 'nROIs')
    r.rois{end+1} = roiRecord(viewGet(w, 'roi', i));
  end
  gRoimenu = newState;
  gRoimenu.coordAnswer = c{3};
  gRoimenu.names = c{4};
  r.messages = evalc('convertROI(viewGet(viewNum, ''view''));');
catch err
  r.error = err.message;
end
r.titles = gRoimenu.titles;
r.infos = gRoimenu.infos;
r.warnings = gRoimenu.warnings;
w = viewGet(viewNum, 'view');
for i = 1:viewGet(w, 'nROIs')
  r.after{end+1} = roiRecord(viewGet(w, 'roi', i));
end
r.currentROI = viewGet(w, 'currentROI');

function r = groupCase(viewNum, c)
% Set Group on a view of the ROIs c{2} (one voxel each) with the group lV2 and showROIs c{5}
global gRoimenu
r = struct('label', c{1}, 'rois', {c{2}}, 'actions', {c{3}}, 'cancel', c{4}, ...
           'showBefore', c{5}, 'error', '', 'messages', '', 'titles', {{}}, 'group', [], ...
           'roiGroup', {{}}, 'showROIs', '');
gRoimenu = newState;                     % (as in depthCase)
gRoimenu.actions = c{3};
gRoimenu.cancel = c{4};
try
  w = viewGet(viewNum, 'view');
  n = viewGet(w, 'nROIs');
  if n > 0
    w = viewSet(w, 'deleteROI', 1:n);
  end
  for i = 1:length(c{2})
    roi = struct('name', c{2}{i}, 'coords', [1; 1; 1; 1], 'xform', eye(4), ...
                 'voxelSize', [1 1 1], 'color', 'red');
    w = viewSet(w, 'newROI', roi);
  end
  w = viewSet(w, 'roiGroup', {'lV2'});
  w = viewSet(w, 'showROIs', c{5});
  gRoimenu = newState;
  gRoimenu.actions = c{3};
  gRoimenu.cancel = c{4};
  r.messages = evalc('setROIGroupMenuItem_Callback([], [], struct(''viewNum'', viewNum));');
catch err
  r.error = err.message;
end
r.titles = gRoimenu.titles;
r.group = gRoimenu.group;
w = viewGet(viewNum, 'view');
r.roiGroup = viewGet(w, 'roiGroupNames');
r.showROIs = viewGet(w, 'showROIs');

function extractLocalFunctions(srcFile, names, outDir)
% each local function of srcFile named in names, verbatim, into outDir/<name>.m: from its
% function line up to the line before the next function line
if ~exist(outDir, 'dir'), mkdir(outDir); end
lines = regexp(fileread(srcFile), '\r?\n', 'split');
isFunction = ~cellfun(@isempty, regexp(lines, '^\s*function\s', 'once'));
starts = find(isFunction);
for k = 1:length(names)
  pattern = ['^\s*function\s+(\[?[\w\s,]*\]?\s*=\s*)?' names{k} '\s*\('];
  i = find(~cellfun(@isempty, regexp(lines, pattern, 'once')), 1);
  if isempty(i)
    error('(roimenu_check) %s not found in %s', names{k}, srcFile);
  end
  nextStart = starts(starts > i);
  if isempty(nextStart)
    e = length(lines);
  else
    e = nextStart(1) - 1;
  end
  fid = fopen(fullfile(outDir, [names{k} '.m']), 'w');
  fprintf(fid, '%s\n', lines{i:e});
  fclose(fid);
end

function writeStandIns(d)
% the stand-ins: mrParamsDialog answers the dialogs as gRoimenu says (and emulates Set Group's
% dialog), mrParamsSet sets that dialog's fields, mrWarnDlg records, refreshMLRDisplay draws
% nothing (the views have no window), mrErrorDlg raises the error
mkdir(d);
fid = fopen(fullfile(d, 'mrParamsDialog.m'), 'w');
fprintf(fid, 'function params = mrParamsDialog(paramsInfo, titleString, varargin)\n');
fprintf(fid, '%% roimenu_check''s stand-in: the answers in gRoimenu\n');
fprintf(fid, 'global gRoimenu\n');
fprintf(fid, 'if nargin < 2, titleString = ''''; end\n');
fprintf(fid, 'gRoimenu.titles{end+1} = titleString;\n');
fprintf(fid, 'switch titleString\n');
fprintf(fid, '  case ''Non unique ROI name, please change''\n');
fprintf(fid, '    if isempty(gRoimenu.names), params = []; return, end\n');
fprintf(fid, '    params = struct(''roiName'', gRoimenu.names{1}, ''replace'', 0);\n');
fprintf(fid, '    gRoimenu.names(1) = [];\n');
fprintf(fid, '  case ''ROI cortical depth conversion''\n');
fprintf(fid, '    params = answerWith(paramsInfo, gRoimenu.depthAnswer);\n');
fprintf(fid, '  case ''Select ROIs to convert cortical depth''\n');
fprintf(fid, '    params = answerWith(paramsInfo, gRoimenu.roiAnswer);\n');
fprintf(fid, '  case ''Select ROIs to convert''\n');
fprintf(fid, '    params = answerWith(paramsInfo, gRoimenu.coordAnswer);\n');
fprintf(fid, '  case ''Choose ROIs in group''\n');
fprintf(fid, '    params = groupDialog(paramsInfo);\n');
fprintf(fid, '  otherwise\n');
fprintf(fid, '    error(''(roimenu_check) unexpected dialog: %%s'', titleString);\n');
fprintf(fid, 'end\n');
fprintf(fid, '\n');
fprintf(fid, 'function params = answerWith(paramsInfo, answer)\n');
fprintf(fid, '%% the dialog''s rows recorded; its defaults with the answer''s fields, or [] (Cancel)\n');
fprintf(fid, 'global gRoimenu\n');
fprintf(fid, 'gRoimenu.infos{end+1} = plainInfo(paramsInfo);\n');
fprintf(fid, 'if ischar(answer)\n');
fprintf(fid, '  params = [];\n');
fprintf(fid, '  return\n');
fprintf(fid, 'end\n');
fprintf(fid, 'params = mrParamsDefault(paramsInfo);\n');
fprintf(fid, 'if isstruct(answer)\n');
fprintf(fid, '  f = fieldnames(answer);\n');
fprintf(fid, '  for i = 1:length(f)\n');
fprintf(fid, '    params.(f{i}) = answer.(f{i});\n');
fprintf(fid, '  end\n');
fprintf(fid, 'end\n');
fprintf(fid, '\n');
fprintf(fid, 'function out = plainInfo(paramsInfo)\n');
fprintf(fid, '%% each row''s name, default and text options (no function handles)\n');
fprintf(fid, 'out = cell(1, length(paramsInfo));\n');
fprintf(fid, 'for i = 1:length(paramsInfo)\n');
fprintf(fid, '  e = paramsInfo{i};\n');
fprintf(fid, '  options = e(3:end);\n');
fprintf(fid, '  options = options(cellfun(@ischar, options));\n');
fprintf(fid, '  out{i} = struct(''name'', e{1}, ''value'', {e{2}}, ''options'', {options});\n');
fprintf(fid, 'end\n');
fprintf(fid, '\n');
fprintf(fid, 'function params = groupDialog(paramsInfo)\n');
fprintf(fid, '%% Set Group''s dialog: the actions in gRoimenu.actions, each row''s callback called as\n');
fprintf(fid, '%% mrParamsDialog''s buttonHandler calls it; mrParamsSet (stand-in) sets gRoimenu.dialog\n');
fprintf(fid, 'global gRoimenu\n');
fprintf(fid, '[vars, varinfo] = mrParamsParse(paramsInfo);\n');
fprintf(fid, 'names = cellfun(@(x) x.name, varinfo, ''UniformOutput'', false);\n');
fprintf(fid, 'gRoimenu.dialog = mrParamsDefault(paramsInfo);\n');
fprintf(fid, 'g = struct(''names'', {names}, ''start'', stripInfo(gRoimenu.dialog), ''after'', {{}}, ''errors'', {{}});\n');
fprintf(fid, 'for k = 1:length(gRoimenu.actions)\n');
fprintf(fid, '  a = gRoimenu.actions{k};\n');
fprintf(fid, '  vi = varinfo{find(strcmp(a{1}, names), 1)};\n');
fprintf(fid, '  err = '''';\n');
fprintf(fid, '  try\n');
fprintf(fid, '    args = {};\n');
fprintf(fid, '    if isfield(vi, ''callbackArg''), args{end+1} = vi.callbackArg; end\n');
fprintf(fid, '    if strcmp(vi.type, ''pushbutton'')\n');
fprintf(fid, '      if isfield(vi, ''passParams'') && isequal(vi.passParams, 1)\n');
fprintf(fid, '        args{end+1} = gRoimenu.dialog;\n');
fprintf(fid, '      end\n');
fprintf(fid, '      retval = callbackEval(vi.callback, args);\n');
fprintf(fid, '    else\n');
fprintf(fid, '      gRoimenu.dialog.(a{1}) = a{2};\n');
fprintf(fid, '      args{end+1} = gRoimenu.dialog;\n');
fprintf(fid, '      callbackEval(vi.callback, args);\n');
fprintf(fid, '    end\n');
fprintf(fid, '  catch e\n');
fprintf(fid, '    err = e.message;\n');
fprintf(fid, '  end\n');
fprintf(fid, '  g.after{end+1} = stripInfo(gRoimenu.dialog);\n');
fprintf(fid, '  g.errors{end+1} = err;\n');
fprintf(fid, 'end\n');
fprintf(fid, 'gRoimenu.group = g;\n');
fprintf(fid, 'if gRoimenu.cancel\n');
fprintf(fid, '  params = [];\n');
fprintf(fid, 'else\n');
fprintf(fid, '  params = gRoimenu.dialog;\n');
fprintf(fid, 'end\n');
fprintf(fid, '\n');
fprintf(fid, 'function s = stripInfo(s)\n');
fprintf(fid, 'if isfield(s, ''paramInfo''), s = rmfield(s, ''paramInfo''); end\n');
fclose(fid);
fid = fopen(fullfile(d, 'mrParamsSet.m'), 'w');
fprintf(fid, 'function retval = mrParamsSet(params, executeCallback)\n');
fprintf(fid, '%% roimenu_check''s stand-in: sets the fields of the emulated dialog (gRoimenu.dialog)\n');
fprintf(fid, 'global gRoimenu\n');
fprintf(fid, 'retval = [];\n');
fprintf(fid, 'gRoimenu.setCalls = gRoimenu.setCalls + 1;\n');
fprintf(fid, 'f = fieldnames(params);\n');
fprintf(fid, 'for i = 1:length(f)\n');
fprintf(fid, '  if ~strcmp(f{i}, ''paramInfo'') && isfield(gRoimenu.dialog, f{i})\n');
fprintf(fid, '    gRoimenu.dialog.(f{i}) = params.(f{i});\n');
fprintf(fid, '  end\n');
fprintf(fid, 'end\n');
fclose(fid);
fid = fopen(fullfile(d, 'mrWarnDlg.m'), 'w');
fprintf(fid, 'function h = mrWarnDlg(warnstr, verbose)\n');
fprintf(fid, '%% roimenu_check''s stand-in: records the warning, prints it as mrWarnDlg does\n');
fprintf(fid, 'global gRoimenu\n');
fprintf(fid, 'h = [];\n');
fprintf(fid, 'gRoimenu.warnings{end+1} = warnstr;\n');
fprintf(fid, 'disp(sprintf(''Warning: %%s'', warnstr));\n');
fclose(fid);
fid = fopen(fullfile(d, 'refreshMLRDisplay.m'), 'w');
fprintf(fid, 'function [img, base, roi, overlays, altBase] = refreshMLRDisplay(viewNum)\n');
fprintf(fid, '%% roimenu_check''s stand-in: the view has no window to draw in\n');
fprintf(fid, 'img = []; base = []; roi = []; overlays = []; altBase = [];\n');
fclose(fid);
fid = fopen(fullfile(d, 'mrErrorDlg.m'), 'w');
fprintf(fid, 'function mrErrorDlg(errstr)\n');
fprintf(fid, '%% roimenu_check''s stand-in: an error the case''s try/catch records (mrTools''\n');
fprintf(fid, '%% own mrErrorDlg stops in the debugger when the verbose preference is ''No'')\n');
fprintf(fid, 'error(''roimenu_check:mrErrorDlg'', ''%%s'', errstr);\n');
fclose(fid);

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
    disp(sprintf('(roimenu_check) Removed the empty folder %s that mrTools made', p));
  else
    warning('(roimenu_check) %s is new in the session folder', p);
  end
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

function cleanUp(origDir, tmpDir, oldFigs, sessionDir, sessionBefore)
cd(origDir);
standInDir = fullfile(tmpDir, 'standins');
if ~isempty(strfind(path, standInDir))
  rmpath(standInDir);
end
clear mrParamsDialog mrParamsSet mrWarnDlg refreshMLRDisplay mrErrorDlg
clear setROIGroupMenuItem_Callback setSpecialGroupAll setSpecialGroupBeginsWith setSpecialGroupContains
closeNewFigures(oldFigs);
removeNewEmptyDirs(sessionDir, sessionBefore);
clear global gRoimenu
if exist(tmpDir, 'dir')
  rmdir(tmpDir, 's');
end

function p = expandHome(p)
if ~isempty(p) && p(1) == '~'
  p = fullfile(getenv('HOME'), p(2:end));
end

function name = oneName(names, pattern)
% the one entry of the cell array names that matches pattern (a wildcard: '*_left_WM' -- the whole
% name); an error unless exactly one does
expr = ['^' regexptranslate('wildcard', pattern) '$'];
hits = names(~cellfun(@isempty, regexp(names, expr, 'once')));
if numel(hits) ~= 1
  error('(roimenu_check) %d of the names %s match %s: exactly one expected', numel(hits), ...
        strjoin(names, ', '), pattern);
end
name = hits{1};
