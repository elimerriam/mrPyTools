function phase4_check(sessionDir)
% phase4_check.m
%
%   usage: phase4_check(sessionDir)
%  purpose: MATLAB side of the mrpytools Phase 4 validation (ROI creation/drawing/editing).
%           Opens the session with mrOpenWindow, selects the first 3-D volume base in single-axis
%           display, and runs the same ROI operations the Python code runs, with the mouse input
%           replaced by recorded inputs (drawROI blocks on ginput/getpts):
%             new ROI (the struct newROI builds), rectangle add / add / subtract, undo,
%             polygon (roipoly), line (findLinePoints), single voxels, contiguous voxels
%             (with and without Alt), combineROIs (4 actions, with and without a new name),
%             restrictROI, a saved ROI file.
%           For every step it records the ROI coordinates; the primitives (findLinePoints
%           outputs, roipoly masks) are recorded as well. Writes <this folder>/reference_phase4.mat
%           for tests/test_phase4_reference.py, and ROI files in <this folder>/out/phase4/.
%
%           Files named py_*.mat in <this folder>/out/phase4/ (written by the Python test) are
%           loaded as ROIs (loadROI machinery: load, isroi, viewSet newROI) and their coordinates
%           recorded, to prove that MATLAB reads Python-written ROIs.
%
%           The window is closed WITHOUT mrQuit, so mrLastView.mat is not saved and the
%           session is not modified. Do not use the window while this runs.
%           Needs the Image Processing Toolbox (roipoly, bwconncomp).
%           ref.meta (referenceMeta.m) records the MATLAB version, the mrTools commit, the
%           date and the arguments for validation/reference_manifest.json.
%
%   example (the example session's folder):
%     addpath ~/proj/mrPyTools/validation
%     phase4_check('<example session>')

if nargin < 1, help phase4_check; return; end
metaArgs = {sessionDir};                      % the argument as given, for ref.meta
sessionDir = expandHome(sessionDir);
thisDir = fileparts(mfilename('fullpath'));
outDir = fullfile(thisDir, 'out', 'phase4');
if ~isdir(outDir), mkdir(outDir); end
origDir = pwd;
cleanupDir = onCleanup(@() cd(origDir));

ref = struct;
ref.meta = referenceMeta(mfilename, metaArgs);
ref.matlabVersion = version;
ref.mrLoadRetVersion = mrLoadRetVersion;
ref.date = datestr(now);
ref.interpMethod = mrGetPref('interpMethod');

global MLR
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(phase4_check) Please quit mrLoadRet first (mrQuit), then run phase4_check again.');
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
if isempty(v), error('(phase4_check) mrOpenWindow failed'); end
viewNum = v.viewNum;
fig = viewGet(v, 'figNum');
set(fig, 'CloseRequestFcn', 'closereq');
cleanupFig = onCleanup(@() closeWithoutSaving(fig));
ref.homeDir = viewGet(v, 'homeDir');

% a 3-D volume base in single-axis display
baseNum = [];
for b = 1:viewGet(v, 'numBase')
  if viewGet(v, 'baseType', b) == 0, baseNum = b; break; end
end
if isempty(baseNum), error('(phase4_check) no volume base in this session'); end
v = viewSet(v, 'curBase', baseNum);
v = viewSet(v, 'baseMultiAxis', 0);
dims = viewGet(v, 'baseDims', baseNum);
sliceIndex = viewGet(v, 'baseSliceIndex', baseNum);
slice = round(dims(sliceIndex) / 2);
v = viewSet(v, 'curSlice', slice);
refreshMLRDisplay(viewNum);
v = viewGet(viewNum, 'view');
ref.baseNum = baseNum;
ref.baseName = viewGet(v, 'baseName', baseNum);
ref.sliceOrientation = viewGet(v, 'sliceOrientation');
ref.slice = slice;
ref.curScan = viewGet(v, 'curScan');
ref.curOverlay = viewGet(v, 'curOverlay');
ref.curCoords = viewGet(v, 'curCoords');
bc = viewGet(v, 'cursliceBaseCoords');
nr = size(bc, 1); nc = size(bc, 2);
ref.sliceDims = [nr nc];
ref.cursliceBaseCoords = bc;

% remove the ROIs of the saved view so that ROI numbers are predictable
v = viewSet(v, 'deleteROI', 1:viewGet(v, 'numberofROIs'));
cases = {};

%%%%%%%%%%%%%%%%%%%%%%%% new ROI (the struct newROI builds, without its dialog)
v = makeROI(v, 'rA', 'red');
ref.newROI = viewGet(v, 'roi');
ref.prevAfterNew = viewGet(v, 'prevROIcoords');

%%%%%%%%%%%%%%%%%%%%%%%% rectangles: add, add (overlapping), subtract, undo
r1 = round(nr * 0.4); c1 = round(nc * 0.4);
rect1 = [r1, c1; r1 + 9, c1 + 14];                    % [row col; row col]
rect2 = [r1 + 5, c1 + 10; r1 + 14, c1 + 20];
rect3 = [r1 + 2, c1 + 2; r1 + 6, c1 + 8];
v = drawRect(v, rect1, 1);          cases{end+1} = rec('rect_add1', 'rectangle', rect1, 1, v);
v = drawRect(v, rect2, 1);          cases{end+1} = rec('rect_add2', 'rectangle', rect2, 1, v);
v = drawRect(v, rect3, 0);          cases{end+1} = rec('rect_subtract', 'rectangle', rect3, 0, v);
v = undoROI(v);                      cases{end+1} = rec('undo1', 'undo', [], 0, v);
v = undoROI(v);                      cases{end+1} = rec('undo2_redo', 'undo', [], 0, v);

%%%%%%%%%%%%%%%%%%%%%%%% polygons (x = column, y = row)
v = makeROI(v, 'rP', 'green');
polys = {};
polys{1} = [c1 + 0.4, r1 + 0.3; c1 + 20.7, r1 + 2.2; c1 + 12.1, r1 + 15.8];                % generic triangle
polys{2} = [c1, r1; c1 + 10, r1; c1 + 10, r1 + 10; c1, r1 + 10];                            % vertices on pixel centres
polys{3} = [c1 + 5.5, r1; c1 + 15, r1 + 7.5; c1 + 5.5, r1 + 15; c1 - 4, r1 + 7.5];         % diamond
polyMasks = {};
for k = 1:length(polys)
  polyMasks{k} = roipoly(zeros(nr, nc), polys{k}(:, 1), polys{k}(:, 2));
  v = drawPolygon(v, polys{k}, 1);
  cases{end+1} = rec(sprintf('polygon%i', k), 'polygon', polys{k}, 1, v);
end
ref.polyPoints = polys; ref.polyMasks = polyMasks;

%%%%%%%%%%%%%%%%%%%%%%%% lines: primitive outputs + ROI
segs = [1 1 8 1; 8 1 1 1; 3 2 3 9; 3 9 3 2; 1 1 9 5; 9 5 1 1; 1 1 4 9; 4 9 1 1; 2.4 3.6 11.2 6.1; 7 7 2 4];
lineX = {}; lineY = {};
for k = 1:size(segs, 1)
  try
    [lx, ly] = findLinePoints(segs(k, 1:2), segs(k, 3:4));
  catch
    lx = []; ly = [];
  end
  lineX{k} = lx; lineY{k} = ly;
end
ref.lineSegs = segs; ref.lineX = lineX; ref.lineY = lineY;
v = makeROI(v, 'rL', 'blue');
linePts = [c1, r1; c1 + 12, r1 + 3; c1 + 12, r1 + 14; c1 + 2, r1 + 8];
v = drawLine(v, linePts, 1);        cases{end+1} = rec('line', 'line', linePts, 1, v);

%%%%%%%%%%%%%%%%%%%%%%%% single voxels (x = column, y = row)
v = makeROI(v, 'rS', 'cyan');
sel = [c1, r1; c1 + 1, r1; c1 + 4, r1 + 3; c1 + 2, r1 + 7];
v = drawSingle(v, sel, 1);          cases{end+1} = rec('single_add', 'single voxels', sel, 1, v);
v = drawSingle(v, sel(2:3, :), 0);  cases{end+1} = rec('single_subtract', 'single voxels', sel(2:3, :), 0, v);

%%%%%%%%%%%%%%%%%%%%%%%% contiguous
[seedRow, seedCol] = findSeed(v, viewNum);
ref.seed = [seedRow seedCol];
v = makeROI(v, 'rC', 'magenta');
v = drawContiguous(v, seedRow, seedCol, false);   cases{end+1} = rec('contiguous', 'contiguous', [seedRow seedCol 0], 1, v);
v = makeROI(v, 'rCa', 'yellow');
v = drawContiguous(v, seedRow, seedCol, true);    cases{end+1} = rec('contiguous_across', 'contiguous', [seedRow seedCol 1], 1, v);

%%%%%%%%%%%%%%%%%%%%%%% combineROIs (fresh copies of rA/rP for every action)
combos = {};
for action = {'A not B', 'Intersection', 'Union', 'XOR'}
  v = copyRoi(v, 'rA', 'cA'); v = copyRoi(v, 'rP', 'cB');
  v = combineROIs(v, 'cA', 'cB', action{1});
  c = struct('label', ['combine_' action{1}], 'action', action{1}, 'coords', viewGet(v, 'roiCoords', viewGet(v, 'roiNum', 'cA')));
  v = combineROIs(v, 'cA', 'cB', action{1}, 'cNew');
  c.newNameCoords = viewGet(v, 'roiCoords', viewGet(v, 'roiNum', 'cNew'));
  combos{end+1} = c;
  v = viewSet(v, 'deleteROI', [viewGet(v, 'roiNum', 'cA') viewGet(v, 'roiNum', 'cB') viewGet(v, 'roiNum', 'cNew')]);
end
ref.combos = combos;

%%%%%%%%%%%%%%%%%%%%%%% restrictROI with the current overlay(s)
v = copyRoi(v, 'rA', 'cR');
v = restrictROI(v, viewGet(v, 'roiNum', 'cR'), viewGet(v, 'curScan'));
ref.restrictCoords = viewGet(v, 'roiCoords', viewGet(v, 'roiNum', 'cR'));
ref.restrictInputCoords = viewGet(v, 'roiCoords', viewGet(v, 'roiNum', 'rA'));

%%%%%%%%%%%%%%%%%%%%%%% a saved ROI file: what saveROI writes (variable named after the ROI), into
% out/phase4 (saveROI itself ignores its pathStr argument: it resets pathStr = [] at the top)
rA = viewGet(v, 'roi', viewGet(v, 'roiNum', 'rA'));
rA.name = 'rA';
save(fullfile(outDir, 'rA'), 'rA');
ref.savedROIFile = fullfile(outDir, 'rA.mat');

%%%%%%%%%%%%%%%%%%%%%%% ROI files written by Python
ref.pythonROIs = {};
d = dir(fullfile(outDir, 'py_*.mat'));
for k = 1:length(d)
  s = load(fullfile(outDir, d(k).name));
  names = fieldnames(s);
  roi = s.(names{1});
  roi.name = names{1};
  r = struct('file', d(k).name, 'varName', names{1}, 'valid', false, 'coords', [], 'fields', {fieldnames(roi)}, 'error', '');
  try
    [tf, roi2] = isroi(roi);
    r.valid = tf;
    v = viewSet(v, 'newROI', roi2);
    r.coords = viewGet(v, 'roiCoords', viewGet(v, 'numberofROIs'));
    r.xform = roi2.xform; r.voxelSize = roi2.voxelSize; r.color = roi2.color;
  catch err
    r.error = err.message;
  end
  ref.pythonROIs{end+1} = r;
end

ref.cases = cases;
save(fullfile(thisDir, 'reference_phase4.mat'), 'ref', '-v7');
fprintf('(phase4_check) wrote %s (%i steps)\n', fullfile(thisDir, 'reference_phase4.mat'), length(cases));
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% helpers %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function c = rec(label, kind, input, sgn, v)
c = struct('label', label, 'kind', kind, 'input', input, 'sgn', sgn, 'coords', viewGet(v, 'roiCoords'));
end

function v = makeROI(v, name, color)
% what newROI does after its dialog (newROI.m:84-120)
baseNum = viewGet(v, 'currentBase');
sformCode = viewGet(v, 'baseSformCode', baseNum);
if sformCode == 0
  xform = viewGet(v, 'baseQform', baseNum); sformCode = 0;
else
  xform = viewGet(v, 'baseSform', baseNum);
end
ROI.name = name;
ROI.viewType = v.viewType;
ROI.color = color;
ROI.xform = xform;
ROI.sformCode = sformCode;
ROI.voxelSize = viewGet(v, 'baseVoxelSize', baseNum);
ROI.coords = [];
ROI.notes = '';
ROI.vol2mag = viewGet(v, 'baseVol2mag', baseNum);
ROI.vol2tal = viewGet(v, 'baseVol2tal', baseNum);
baseName = viewGet(v, 'basename');
ROI.createdOnBase = baseName;
ROI.displayOnBase = baseName;
ROI.createdFromSession = getLastDir(viewGet(v, 'homeDir'));
v = viewSet(v, 'newROI', ROI);
ROInum = viewGet(v, 'nROIs');
v = viewSet(v, 'currentROI', ROInum);
v = viewSet(v, 'prevROIcoords', []);
end

function v = copyRoi(v, from, to)
roi = viewGet(v, 'ROI', viewGet(v, 'roiNum', from));
roi.name = to;
v = viewSet(v, 'newROI', roi);
end

function v = modify(v, coords, sgn)
baseNum = viewGet(v, 'currentBase');
base2roi = viewGet(v, 'base2roi', [], baseNum);
voxelSize = viewGet(v, 'baseVoxelSize', baseNum);
v = modifyROI(v, coords, base2roi, voxelSize, sgn);
end

function bc = baseCoordsOf(v)
bc = viewGet(v, 'cursliceBaseCoords');
end

function v = drawRect(v, region, sgn)
% drawROI 'rectangle' (region = [row col; row col], after the round/fliplr of ginput)
baseCoords = baseCoordsOf(v);
for i = 1:2
  if region(2, i) < region(1, i), region(:, i) = flipud(region(:, i)); end
end
baseX = baseCoords(region(1,1):region(2,1), region(1,2):region(2,2), 1);
baseY = baseCoords(region(1,1):region(2,1), region(1,2):region(2,2), 2);
baseZ = baseCoords(region(1,1):region(2,1), region(1,2):region(2,2), 3);
coords = [baseX(:)'; baseY(:)'; baseZ(:)'; ones(1, numel(baseX))];
v = modify(v, coords, sgn);
end

function v = drawPolygon(v, pts, sgn)
% drawROI 'polygon' with roipoly(a, xi, yi)
baseCoords = baseCoordsOf(v);
polyIm = roipoly(zeros(size(baseCoords, 1), size(baseCoords, 2)), pts(:, 1), pts(:, 2));
baseX = baseCoords(:,:,1); baseY = baseCoords(:,:,2); baseZ = baseCoords(:,:,3);
ind = find(polyIm);
coords = [baseX(ind)'; baseY(ind)'; baseZ(ind)'; ones(1, length(ind))];
v = modify(v, coords, sgn);
end

function v = drawLine(v, pts, sgn)
% drawROI 'line' (points x = column, y = row)
baseCoords = baseCoordsOf(v);
xi = pts(:, 1); yi = pts(:, 2);
xii = []; yii = [];
for p = 1:length(xi) - 1
  [tmpX, tmpY] = findLinePoints([xi(p) yi(p)], [xi(p+1) yi(p+1)]);
  xii = [xii tmpX]; yii = [yii tmpY];
end
baseX = baseCoords(:,:,1); baseY = baseCoords(:,:,2); baseZ = baseCoords(:,:,3);
lineInd = sub2ind(size(baseX), round(yii), round(xii));
coords = [baseX(lineInd); baseY(lineInd); baseZ(lineInd); ones(1, length(lineInd))];
v = modify(v, coords, sgn);
end

function v = drawSingle(v, sel, sgn)
% drawROI 'single voxels' (sel = [x y] = [column row], already rounded)
baseCoords = baseCoordsOf(v);
baseX = baseCoords(:,:,1); baseY = baseCoords(:,:,2); baseZ = baseCoords(:,:,3);
linearIndex = sub2ind(size(baseX), sel(:, 2), sel(:, 1));
coords = [baseX(linearIndex)'; baseY(linearIndex)'; baseZ(linearIndex)'; ones(1, size(sel, 1))];
v = modify(v, coords, sgn);
end

function v = undoROI(v)
% Undo menu callback
prevCoords = viewGet(v, 'prevROIcoords');
curCoords = viewGet(v, 'roiCoords');
if ischar(prevCoords) || isequal(prevCoords, curCoords)
  return
end
v = viewSet(v, 'prevROIcoords', curCoords);
v = viewSet(v, 'ROIcoords', prevCoords);
end

function mask = overlayMaskOf(v)
% the mask drawROI 'contiguous' builds (in scan space, or in base space if the base is not)
baseNum = viewGet(v, 'currentBase');
scanNum = viewGet(v, 'currentScan');
overlayList = viewGet(v, 'curOverlay');
nOverlays = length(overlayList);
cOverlay = 0;
alphaOverlayList = zeros(size(overlayList));
for iOverlay = overlayList
  cOverlay = cOverlay + 1;
  thisAlphaOverlay = viewGet(v, 'overlayNum', viewGet(v, 'alphaOverlay', iOverlay));
  if ~isempty(thisAlphaOverlay), alphaOverlayList(cOverlay) = thisAlphaOverlay; end
end
mask = maskOverlay(v, [overlayList alphaOverlayList], scanNum);
mask = reshape(mask{1}, [size(mask{1}, 1) size(mask{1}, 2) size(mask{1}, 3) nOverlays, 2]);
cOverlay = 0;
for iOverlay = overlayList
  cOverlay = cOverlay + 1;
  if ~alphaOverlayList(cOverlay), mask(:,:,:,cOverlay,2) = 1; end
end
mask = any(all(mask, 5), 4);
base2scan = viewGet(v, 'base2scan', scanNum, [], baseNum);
if any(any(abs(base2scan - eye(4)) > 1e-6))       % (drawROI forgets abs(); mrpytools uses it)
  [mask, dump, maskBaseCoords] = getBaseSpaceOverlay(v, double(mask), scanNum, baseNum, 'nearest');
  mask(isnan(mask)) = 0;
end
end

function [seedRow, seedCol] = findSeed(v, viewNum)
% a displayed pixel whose voxel is inside the overlay mask, closest to the image centre
bc = baseCoordsOf(v);
mask = overlayMaskOf(v);
bx = round(bc(:,:,1)); by = round(bc(:,:,2)); bs = round(bc(:,:,3));
ok = bx >= 1 & bx <= size(mask, 1) & by >= 1 & by <= size(mask, 2) & bs >= 1 & bs <= size(mask, 3);
inMask = false(size(ok));
idx = sub2ind(size(mask), bx(ok), by(ok), bs(ok));
inMask(ok) = mask(idx) ~= 0;
if ~any(inMask(:)), error('(phase4_check) no voxel passes the current overlay clip on this slice'); end
[rr, cc] = find(inMask);
[~, k] = min((rr - size(bc, 1) / 2).^2 + (cc - size(bc, 2) / 2).^2);
seedRow = rr(k); seedCol = cc(k);
end

function v = drawContiguous(v, mouseX, mouseY, selectAcrossVolume)
% drawROI 'contiguous' (mouseX = row, mouseY = column of the clicked pixel)
baseCoords = baseCoordsOf(v);
baseX = round(baseCoords(mouseX, mouseY, 1));
baseY = round(baseCoords(mouseX, mouseY, 2));
baseS = round(baseCoords(mouseX, mouseY, 3));
mask = overlayMaskOf(v);
cc = bwconncomp(mask, 6);
if selectAcrossVolume
  roiCoordsIndices = find(labelmatrix(cc));
else
  selectedVoxelIndex = sub2ind(size(mask), baseX, baseY, baseS);
  for i_object = 1:cc.NumObjects
    if ismember(selectedVoxelIndex, cc.PixelIdxList{i_object}), break; end
  end
  roiCoordsIndices = cc.PixelIdxList{i_object};
end
coords = ones(length(roiCoordsIndices), 4);
[coords(:,1) coords(:,2) coords(:,3)] = ind2sub(size(mask), roiCoordsIndices);
coords = coords';
v = modify(v, coords, 1);
end

function p = expandHome(p)
if ~isempty(p) && p(1) == '~'
  p = fullfile(getenv('HOME'), p(2:end));
end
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
end
