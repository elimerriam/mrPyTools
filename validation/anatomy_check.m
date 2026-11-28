function anatomy_check(sessionDir, surfRelaxDir)
% anatomy_check.m
%
%   usage: anatomy_check(sessionDir, surfRelaxDir)
%  purpose: MATLAB side of the validation of mrpytools' port of the mlrAnatomy plugin
%           (plugins/mlrAnatomy.py), of the parts of refreshMLRDisplay its panel drives
%           (render/multibase.py, render/surfcontours.py) and of mrUtilities' FreeSurfer label
%           import (mlrImportFreesurferLabel, mlrGetSurfaceNames, mlrMakeROIFromSurfaceVertices),
%           which the port's File > ROI > Import Freesurfer Label runs. On a view of the example
%           session without a window -- the 0.7 mm anatomy anat01_mr_0050, the left and right
%           surfaces of mrLastView.mat and its volume base tseries-180216-092303 -- it records:
%
%           A. ref.plane: Make plane (mlrAnatomyPlugin.m:514-581 mlrAnatomyMakePlaneBase and
%              :586-659 calcPlaneCoords): the plane base made from anat01_mr_0050 (320 x 320 x
%              224) at its default placement and three others, and from the non-square
%              tseries base (168 x 54 x 204) at two: coordinates (coordMap.innerVtcs),
%              triangles, the resliced data (interp3 'linear', 0 outside), and what viewSet
%              newBase installs (isbase). Also the order of the dialog's base list (the volume
%              with the most voxels first).
%           B. ref.contours: the surfaces' intersections with volume slices drawn by
%              refreshMLRDisplay.m:1013-1088 displaySurfaceOnVolume / :1093-1217
%              computeIntersection, for the left and right surfaces on anat01_mr_0050: three
%              slices in each orientation at rotate 0, and five cases at rotate 90/180/270.
%           C. ref.altSurface: a surface drawn on another base (multiDisplay;
%              refreshMLRDisplay.m:598-625 getBaseSurface): the left surface's vertices in
%              anat01_mr_0050's frame (its multi-axis 3-D view) and in the right surface's
%              frame (the same anatomy: base2base is the identity and the vertices are kept).
%           D. ref.label: mlrImportFreesurferLabel of two label files this script writes into
%              a temporary folder -- lh.anatomyCheckA.label / lh.anatomyCheckB.label, the left
%              GM surface's vertices within 10 mm of one vertex -- with the surface names
%              mlrGetSurfaceNames('surfPath', <surfRelaxDir>/0017b_left_GM.off) returns. Region
%              A is centred where the second coordinate of the surface (coordMap.innerCoords/
%              outerCoords) is near 100, region B where it is largest.
%              mlrMakeROIFromSurfaceVertices indexes with dims = coordMap.dims([2 1 3]);
%              importSurfaceOFF stores coordMap.dims = hdr.dim([3 2 4]) ([256 176 256] for
%              this 176 x 256 x 256 anatomy), so that is the anatomy's own size and sub2ind
%              fails only for voxels outside it. An error, if any, is recorded
%              (ref.label.region(k).error), not fatal. Columns 2-4 of a label file
%              hold the .off surface's coordinates (FreeSurfer writes tkr RAS there); only
%              column 1, the 0-based vertex number, is read.
%
%           calcPlaneCoords, getBaseSurface, displaySurfaceOnVolume's coordinate transform and
%           computeIntersection are subfunctions (of mlrAnatomyPlugin.m and refreshMLRDisplay.m)
%           that MATLAB cannot call from outside their files: they are copied at the end of this
%           file verbatim from mrTools commit 987169c094 (the lines are cited). Everything else
%           -- interp3, viewGet, viewSet, isbase, getBaseSlice, loadSurfOFF, importSurfaceOFF,
%           mlrGetSurfaceNames, mlrImportFreesurferLabel, mlrMakeROIFromSurfaceVertices -- is
%           MATLAB's and mrTools' own.
%
%           Read-only: no mrLoadRet window, nothing saved into the session or into the surfRelax
%           folder (the label files go to a folder of tempname, removed at the end; the bases
%           are installed in memory with loadAnat and viewSet newBase). Run it with mrLoadRet
%           not running. ref.meta (referenceMeta.m) records the MATLAB version, the mrTools
%           commit, the date and the arguments. Writes <this folder>/reference_anatomy.mat for
%           tests/test_anatomy_reference.py and tests/test_multibase_reference.py.
%
%   example:
%     addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
%     anatomy_check('~/data/s001720171026', '~/dataLocal/freesurfer/s0017b/surfRelax')

if nargin < 2, help anatomy_check; return; end
metaArgs = {sessionDir, surfRelaxDir};
sessionDir = expandHome(sessionDir);
surfRelaxDir = expandHome(surfRelaxDir);
thisDir = fileparts(mfilename('fullpath'));
origDir = pwd;
tmpDir = tempname;
cleanupObj = onCleanup(@() cleanUp(origDir, tmpDir)); %#ok<NASGU>

global MLR
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(anatomy_check) Please quit mrLoadRet first (mrQuit), then run anatomy_check again.');
end
needed = {'mlrAnatomyPlugin', 'getBaseSlice', 'loadSurfOFF', 'importSurfaceOFF', ...
          'mlrGetSurfaceNames', 'mlrImportFreesurferLabel', 'mlrMakeROIFromSurfaceVertices'};
for i = 1:length(needed)
  if exist(needed{i}, 'file') ~= 2
    error(['(anatomy_check) %s is not on the MATLAB path: addpath(genpath(''~/proj/mrTools'')) ' ...
           'first.'], needed{i});
  end
end
gmFile = fullfile(surfRelaxDir, '0017b_left_GM.off');
if exist(gmFile, 'file') ~= 2
  error('(anatomy_check) %s not found: give the s0017b surfRelax folder.', gmFile);
end

ref = struct;
ref.meta = referenceMeta(mfilename, metaArgs);
ref.matlabVersion = version;
ref.date = datestr(now);
ref.sessionDir = sessionDir;
ref.surfRelaxDir = surfRelaxDir;
ref.prefs = struct;
prefNames = {'corticalDepthBins', 'interpMethod', 'baseNaNsColor'};
for i = 1:length(prefNames)
  ref.prefs.(prefNames{i}) = mrGetPref(prefNames{i});
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the view: anat01_mr_0050, then the left surface, the right surface and the tseries base of
% mrLastView.mat (bases 1-4, in this order)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
v = openSession(sessionDir);
viewNum = viewGet(v, 'viewNum');
v = loadAnat(v, 'anat01_mr_0050.nii', fullfile(sessionDir, 'Anatomy'));
volBase = viewGet(v, 'currentBase');
l = load(fullfile(sessionDir, 'mrLastView.mat'), 'view');
lastNames = {l.view.baseVolumes.name};
v = viewSet(v, 'newBase', l.view.baseVolumes(strcmp(lastNames, '0017b_left_WM')));
leftBase = viewGet(v, 'currentBase');
v = viewSet(v, 'newBase', l.view.baseVolumes(strcmp(lastNames, '0017b_right_WM')));
rightBase = viewGet(v, 'currentBase');
v = viewSet(v, 'newBase', l.view.baseVolumes(strcmp(lastNames, 'tseries-180216-092303')));
tsBase = viewGet(v, 'currentBase');
clear l
ref.baseNames = {viewGet(v, 'baseName', volBase), viewGet(v, 'baseName', leftBase), ...
                 viewGet(v, 'baseName', rightBase), viewGet(v, 'baseName', tsBase)};
ref.baseTypes = [viewGet(v, 'baseType', volBase), viewGet(v, 'baseType', leftBase), ...
                 viewGet(v, 'baseType', rightBase), viewGet(v, 'baseType', tsBase)];
ref.volumeDims = viewGet(v, 'baseDims', volBase);
ref.volumeVoxelSize = viewGet(v, 'baseVoxelSize', volBase);
ref.base2mag = viewGet(v, 'base2mag', volBase);
fprintf('(anatomy_check) bases: %s\n', strjoin(ref.baseNames, ', '));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% A. Make plane
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the dialog's list (mlrAnatomyPlugin.m:519-536): the volume bases, the one with the most
% voxels first
baseNames = {};
baseNumVoxels = [];
for iBase = 1:viewGet(v, 'numBase')
  if viewGet(v, 'baseType', iBase) == 0
    baseNames{end+1} = viewGet(v, 'baseName', iBase); %#ok<AGROW>
    baseNumVoxels(end+1) = prod(viewGet(v, 'baseDims', iBase)); %#ok<AGROW>
  end
end
[~, maxIndex] = max(baseNumVoxels);
ref.planeDialogList = putOnTopOfList(baseNames{maxIndex}, baseNames);

% placements [x y z xRot yRot zRot]
placements = {[0 0 0 0 0 0; 0 0 0 30 0 0; 10 -5 3 15 45 60; -20 0 7.5 0 90 0], ...
              [0 0 0 0 0 0; 5 -3 10 20 0 35]};
canonicals = [volBase tsBase];
ref.plane = struct([]);
for k = 1:2
  P = struct;
  P.canonicalName = viewGet(v, 'baseName', canonicals(k));
  P.canonicalDims = viewGet(v, 'baseDims', canonicals(k));
  P.placements = placements{k};
  v = viewSet(viewGet(viewNum, 'view'), 'curBase', canonicals(k));
  b = makePlaneBase(viewGet(v, 'base', canonicals(k)));
  P.tris = b.coordMap.tris;
  P.width = b.plane.width;
  P.height = b.plane.height;
  P.vtcs = cell(1, size(placements{k}, 1));
  P.data = cell(1, size(placements{k}, 1));
  for p = 1:size(placements{k}, 1)
    q = placements{k}(p, :);
    b2 = b;
    b2.plane.x = q(1); b2.plane.y = q(2); b2.plane.z = q(3);
    b2.plane.xRot = q(4); b2.plane.yRot = q(5); b2.plane.zRot = q(6);
    b2 = calcPlaneCoords(b2);
    P.vtcs{p} = b2.coordMap.innerVtcs;
    P.data{p} = b2.data;
    P.trisSame(p) = isequal(b2.coordMap.tris, b.coordMap.tris);
    P.coordsSame(p) = isequal(squeeze(b2.coordMap.coords), b2.coordMap.innerVtcs) && ...
        isequal(b2.coordMap.outerCoords, b2.coordMap.coords) && ...
        isequal(b2.coordMap.innerCoords, b2.coordMap.coords) && ...
        isequal(b2.coordMap.outerVtcs, b2.coordMap.innerVtcs);
  end
  % what viewSet newBase installs (the default placement)
  v = viewSet(v, 'newBase', b);
  planeNum = viewGet(v, 'currentBase');
  inst = viewGet(v, 'base', planeNum);
  I = struct;
  I.fieldnames = fieldnames(inst);
  I.name = inst.name;
  I.type = inst.type;
  I.coordMapFieldnames = fieldnames(inst.coordMap);
  I.coordMapDims = inst.coordMap.dims;
  I.anatFileName = inst.coordMap.anatFileName;
  I.path = inst.coordMap.path;
  I.fileNames = {inst.coordMap.innerSurfaceFileName, inst.coordMap.innerCoordsFileName, ...
                 inst.coordMap.outerSurfaceFileName, inst.coordMap.outerCoordsFileName, ...
                 inst.coordMap.curvFileName};
  I.planeFieldnames = fieldnames(inst.plane);
  I.planeCanonicalSize = size(inst.plane.canonical);
  I.planeCanonicalClass = class(inst.plane.canonical);
  I.planeCanonicalEqual = isequal(inst.plane.canonical, viewGet(v, 'baseData', canonicals(k)));
  I.dataSize = size(inst.data);
  I.dataClass = class(inst.data);
  I.dataEqual = isequal(inst.data, b.data);
  I.clip = fieldOr(inst, 'clip');
  I.range = fieldOr(inst, 'range');
  I.gamma = fieldOr(inst, 'gamma');
  I.baseDims = viewGet(v, 'baseDims', planeNum);
  I.baseType = viewGet(v, 'baseType', planeNum);
  I.baseNum = planeNum;
  P.installed = I;
  v = viewSet(v, 'deleteBase', planeNum);
  if isempty(ref.plane), ref.plane = P; else, ref.plane(k) = P; end
end
v = viewGet(viewNum, 'view');
fprintf('(anatomy_check) A. Make plane done (%d bases)\n', viewGet(v, 'numBase'));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% B. surface contours on volume slices
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
v = viewSet(v, 'curBase', volBase);
dims = viewGet(v, 'baseDims', volBase);
cases = zeros(0, 3);                         % [sliceIndex slice rotate]
for sliceIndex = 1:3
  for frac = [0.3 0.5 0.7]
    cases(end+1, :) = [sliceIndex round(dims(sliceIndex) * frac) 0]; %#ok<AGROW>
  end
end
cases = [cases; 3 round(dims(3)/2) 90; 3 round(dims(3)/2) 180; 3 round(dims(3)/2) 270; ...
         1 round(dims(1)/2) 90; 2 round(dims(2)/2) 270];
surfBases = [leftBase rightBase];
ref.contours = struct([]);
for c = 1:size(cases, 1)
  sliceIndex = cases(c, 1); slice = cases(c, 2); rotate = cases(c, 3);
  im = getBaseSlice(v, slice, sliceIndex, rotate, volBase, 0);
  sliceDims = size(im);
  for s = 1:length(surfBases)
    iBase = surfBases(s);
    C = struct;
    C.sliceIndex = sliceIndex;
    C.slice = slice;
    C.rotate = rotate;
    C.sliceDims = sliceDims;
    C.surfaceName = viewGet(v, 'baseName', iBase);
    C.surfaceBase = iBase;
    % refreshMLRDisplay.m:1036-1055 (displaySurfaceOnVolume), verbatim but for the cache
    baseCoordMap = viewGet(v, 'baseCoordmap', iBase, 0);
    innerCoords = permute(baseCoordMap.innerCoords, [2 4 1 3]);
    outerCoords = permute(baseCoordMap.outerCoords, [2 4 1 3]);
    base2surf = viewGet(v, 'base2base', iBase);
    innerCoords = (base2surf\[innerCoords ones(size(innerCoords, 1), 1)]')';
    outerCoords = (base2surf\[outerCoords ones(size(outerCoords, 1), 1)]')';
    C.base2surf = base2surf;
    C.contoursWM = computeIntersection(baseCoordMap.tris, innerCoords, slice, sliceIndex, ...
                                       rotate, sliceDims);
    C.contoursGM = computeIntersection(baseCoordMap.tris, outerCoords, slice, sliceIndex, ...
                                       rotate, sliceDims);
    C.nWM = numel(C.contoursWM);
    C.nGM = numel(C.contoursGM);
    if isempty(ref.contours), ref.contours = C; else, ref.contours(end+1) = C; end
  end
end
fprintf('(anatomy_check) B. contours done (%d cases)\n', numel(ref.contours));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% C. a surface drawn on another base (getBaseSurface)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
ref.altSurface = struct([]);
for curBase = [volBase rightBase]
  v = viewSet(v, 'curBase', curBase);
  A = struct;
  A.curBaseName = viewGet(v, 'baseName');
  A.curBase = curBase;
  A.altBaseName = viewGet(v, 'baseName', leftBase);
  A.altBase = leftBase;
  A.altCorticalDepth = viewGet(v, 'corticalDepth', leftBase);
  A.base2base = viewGet(v, 'base2base', leftBase);
  s = getBaseSurface(v, leftBase);
  A.vtcs = s.vtcs;
  leftCoordMap = viewGet(v, 'baseCoordMap', leftBase, 0);
  A.trisEqual = isequal(s.tris, leftCoordMap.tris);
  if isempty(ref.altSurface), ref.altSurface = A; else, ref.altSurface(end+1) = A; end
end
fprintf('(anatomy_check) C. getBaseSurface done\n');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% D. FreeSurfer label import
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
mkdir(tmpDir);
L = struct;
[leftNames, rightNames] = mlrGetSurfaceNames('surfPath', gmFile);
L.leftNames = leftNames;
L.rightNames = rightNames;
gm = loadSurfOFF(gmFile);
L.gmNvtcs = size(gm.vtcs, 1);
surfBase = importSurfaceOFF(leftNames);
L.coordMapDims = surfBase.coordMap.dims;
inner = squeeze(surfBase.coordMap.innerCoords(1, :, 1, :));
outer = squeeze(surfBase.coordMap.outerCoords(1, :, 1, :));
c2 = max(inner(:, 2), outer(:, 2));
[~, iA] = min(abs(c2 - 100));
[~, iB] = max(c2);
L.centreVertex = [iA iB];                     % 1-based
L.region = struct([]);
regionNames = 'AB';
for k = 1:2
  R = struct;
  centre = gm.vtcs(L.centreVertex(k), :);
  d = sqrt(sum((gm.vtcs - repmat(centre, size(gm.vtcs, 1), 1)).^2, 2));
  R.vno = find(d <= 10) - 1;                  % 0-based, as in a label file
  R.fileName = sprintf('lh.anatomyCheck%s.label', regionNames(k));
  labelFile = fullfile(tmpDir, R.fileName);
  writeLabel(labelFile, R.vno, gm.vtcs(R.vno + 1, :));
  R.error = '';
  R.roi = [];
  try
    roi = mlrImportFreesurferLabel(labelFile, 'leftSurfaceNames', leftNames, ...
                                   'rightSurfaceNames', rightNames);
    R.roi = roiSummary(roi);
  catch e
    R.error = e.message;
  end
  if isempty(L.region), L.region = R; else, L.region(k) = R; end
  fprintf('(anatomy_check) D. label %s: %d vertices%s\n', regionNames(k), numel(R.vno), ...
          errorNote(R.error));
end
ref.label = L;

deleteView(viewGet(viewNum, 'view'));
clear global MLR

outFile = fullfile(thisDir, 'reference_anatomy.mat');
save(outFile, 'ref', '-v7');
fprintf(['(anatomy_check) wrote %s. Now run pytest tests/test_anatomy_reference.py ' ...
         'tests/test_multibase_reference.py -s in ~/proj/mrPyTools.\n'], outFile);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% helpers
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function v = openSession(sessionDir)
% a view on the session, without a window (as scripts use mrTools)
cd(sessionDir);
clear global MLR
global MLR %#ok<NUSED>
v = newView;
if isempty(v), error('(anatomy_check) could not open a view on %s', sessionDir); end

function b = makePlaneBase(canonical)
% mlrAnatomyPlugin.m:553-577 (mlrAnatomyMakePlaneBase after its dialog), verbatim
% copy info into to create this new base
b = canonical;
b.plane.canonical = canonical.data;
canonicalDims = size(b.plane.canonical);
b.coordMap.dims = canonicalDims;
b.coordMap.innerSurfaceFileName = '';
b.coordMap.innerCoordsFileName = '';
b.coordMap.outerSurfaceFileName = '';
b.coordMap.outerCoordsFileName = '';
b.coordMap.curvFileName = '';
b.coordMap.anatFileName = canonical.name;
b.coordMap.path = '';
b.type = 2;

% set default position and rotation
b.plane.x = 0;b.plane.y = 0;b.plane.z = 0;
b.plane.zRot = 0;b.plane.yRot = 0;b.plane.xRot = 0;
b.plane.width = canonicalDims(2);
b.plane.height = canonicalDims(1);

% calculate the coordinates and get resliced data
b = calcPlaneCoords(b);

% set name
b.name = sprintf('%sPlane',canonical.name);

function writeLabel(filename, vno, xyz)
% a FreeSurfer ASCII label: a comment line, the number of vertices, then per vertex
% "vno x y z value" (mlrImportFreesurferLabel reads the lines with str2num, column 1 only)
f = fopen(filename, 'w');
if f < 0, error('(anatomy_check) could not write %s', filename); end
fprintf(f, '#!ascii label  , from subject s0017b vox2ras=TkReg\n');
fprintf(f, '%d\n', numel(vno));
for i = 1:numel(vno)
  fprintf(f, '%d  %.3f  %.3f  %.3f %.10f\n', vno(i), xyz(i, 1), xyz(i, 2), xyz(i, 3), 0);
end
fclose(f);

function s = roiSummary(roi)
% the ROI without roi.surface.base (the whole imported surface base)
s = struct;
s.fieldnames = fieldnames(roi);
s.name = roi.name;
s.voxelSize = roi.voxelSize;
s.xform = roi.xform;
s.coords = roi.coords;
s.createdBy = fieldOr(roi, 'createdBy');
s.color = fieldOr(roi, 'color');
s.vertexNums = [];
if isfield(roi, 'surface') && isfield(roi.surface, 'vertexNums')
  s.vertexNums = find(roi.surface.vertexNums);          % 1-based
end

function x = fieldOr(s, name)
if isfield(s, name), x = s.(name); else, x = []; end

function cleanUp(origDir, tmpDir)
cd(origDir);
if exist(tmpDir, 'dir'), rmdir(tmpDir, 's'); end

function s = errorNote(err)
if isempty(err), s = ''; else, s = sprintf(' (error: %s)', err); end

function p = expandHome(p)
if ~isempty(p) && p(1) == '~'
  p = fullfile(getenv('HOME'), p(2:end));
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% mrTools subfunctions, copied verbatim from mrTools commit 987169c094
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%%%%
%    calcPlaneCoords    %   mlrAnatomyPlugin.m:586-659
%%%%%%%%%%%%%%%%%%%%%%%%%
function b = calcPlaneCoords(b)

% get dimensions of canonical
canonicalDims = size(b.plane.canonical);

% make rotation matrix
c = cos(pi*b.plane.zRot/180);
s = sin(pi*b.plane.zRot/180);
rotxy = [c -s 0 0;s  c 0 0;0  0 1 0;0  0 0 1];
c = cos(pi*b.plane.xRot/180);
s = sin(pi*b.plane.xRot/180);
rotyz = [1  0  0 0;0  c -s 0;0  s  c 0;0  0  0 1];
c = cos(pi*b.plane.yRot/180);
s = sin(pi*b.plane.yRot/180);
rotxz = [c  0 -s 0;0  1  0 0;s  0  c 0;0  0  0  1];
r = rotxy*rotyz*rotxz;

% now we make the surface positions
x = 1:b.plane.width;
y = 1:b.plane.height;
[x y] = meshgrid(x,y);
z = ones(size(x))*round(canonicalDims(3)/2);
x = x';y = y';z = z';

% now get coordinates (xy swaping because of image coordinates)
coords = [y(:) x(:) z(:)];
% make homogenous and rotate according to rotation matrix
coords(:,1) = coords(:,1) - canonicalDims(1)/2;
coords(:,2) = coords(:,2) - canonicalDims(2)/2;
coords(:,3) = coords(:,3) - canonicalDims(3)/2;
coords(:,4) = 1;
coords = r * coords';
coords = coords(1:3,:)';
coords(:,1) = coords(:,1) + canonicalDims(1)/2;
coords(:,2) = coords(:,2) + canonicalDims(2)/2;
coords(:,3) = coords(:,3) + canonicalDims(3)/2;

% also move center to user specified center
coords(:,1) = coords(:,1) + b.plane.x;
coords(:,2) = coords(:,2) + b.plane.y;
coords(:,3) = coords(:,3) + b.plane.z;

% and put them into the coordMap strucutre
b.coordMap.coords(1,:,1,1) = coords(:,1);
b.coordMap.coords(1,:,1,2) = coords(:,2);
b.coordMap.coords(1,:,1,3) = coords(:,3);
b.coordMap.outerCoords = b.coordMap.coords;
b.coordMap.innerCoords = b.coordMap.coords;
b.coordMap.innerVtcs = coords;
b.coordMap.outerVtcs = coords;

% now connect all these vertices with appropriate triangles
width = canonicalDims(1);
height = canonicalDims(2);

% from all the triangles that are the upper/left corners
triCoords1a = repmat(1:height-1,width-1,1)+repmat((0:width-2)*height,height-1,1)';
triCoords2a = repmat(2:height,width-1,1)+repmat((0:width-2)*height,height-1,1)';
triCoords3a = repmat(1:height-1,width-1,1)+repmat((1:width-1)*height,height-1,1)';

% from all the triangles that are the bottom/right corners
triCoords1b = repmat(2:height,width-1,1)+repmat((0:width-2)*height,height-1,1)';
triCoords2b = repmat(1:height-1,width-1,1)+repmat((1:width-1)*height,height-1,1)';
triCoords3b = repmat(2:height,width-1,1)+repmat((1:width-1)*height,height-1,1)';

% now put those into the coordmap
b.coordMap.tris = [];
b.coordMap.tris(:,1) = [triCoords1a(:);triCoords1b(:)];
b.coordMap.tris(:,2) = [triCoords2a(:);triCoords2b(:)];
b.coordMap.tris(:,3) = [triCoords3a(:);triCoords3b(:)];

% now get the data for the points
b.data = interp3(b.plane.canonical,coords(:,2),coords(:,1),coords(:,3),'linear',0);
b.data = b.data(:)';

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% getBaseSurface   refreshMLRDisplay.m:598-625
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function baseSurface = getBaseSurface(v,baseNum)

if baseNum == viewGet(v,'currentBase')
  baseSurface = viewGet(v,'baseSurface',baseNum);
else
  % if this is not the current base, this means we're using mutlibase
  % we need to get the actual surface coordinates
  % and xform them so that it will display in the same space
  % as the current one
  baseSurface = viewGet(v,'baseSurfaceCoords',baseNum);
  % get xform that xforms coordinates from this base to
  % the current base
  base2base = inv(viewGet(v,'base2base',baseNum));
  if isempty(base2base)
    disp(sprintf('(refreshMLRDisplay:getBaseSurface) Could not compute base2base xform'));
    return
  end
  % remove some sigfigs so that the isequal check works
  if ~isequal(round(base2base*100000)/100000,eye(4))
    % homogenous coordinates
    baseSurface.vtcs(:,4) = 1;
    swapXY = [0 1 0 0;1 0 0 0;0 0 1 0;0 0 0 1];
    % xform to current base coordinates
    baseSurface.vtcs = (swapXY * base2base * swapXY * baseSurface.vtcs')';
    % and remove the homogenous 1
    baseSurface.vtcs = baseSurface.vtcs(:,1:3);
  end
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%     computeIntersection     %   refreshMLRDisplay.m:1093-1217
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function contours=computeIntersection(triangles,vertices,currentSlice,sliceIndex,rotate, sliceDims)
axes2D=fliplr(setdiff([1 2 3],sliceIndex)); %axes of the display depending on the base slice index (slice orientation)
                                             %(this is set in getBaseSlice and axes are switched for unknown reasons)
switch(mod(rotate,360))   % the order of the slice dimensions depends on the set rotation
  case {-180,0,180}       % (not sure why, but didn't look into it too much)
    sliceDims = fliplr(sliceDims);
  case {-270,-90,90,270}
end

%look at x and y coordinates of each triangles vertices and keep those
%that have at least one vertex within sliceDims (irrespective of the z coordinates)
isWithinSlice = reshape(vertices(triangles,axes2D),[size(triangles) 2]);
isWithinSlice = any(isWithinSlice(:,:,1)>0.5 & isWithinSlice(:,:,1)<sliceDims(1)+0.5 & ...
                isWithinSlice(:,:,2)>0.5 & isWithinSlice(:,:,2)<sliceDims(2)+0.5,2);
triangles = triangles(isWithinSlice,:);
% axes2D=fliplr(setdiff([1 2 3],sliceIndex));
%look at the z coordinates of each triangle's vertices and see if it is above (1) or below (-1) the centre of the current slice
isAboveCurrentSlice = reshape(vertices(triangles,sliceIndex),size(triangles))>currentSlice;
% we can use this to find
%1) which triangles to keep (those whose vertices are both above and below the current slice)
trianglesToKeep = find(any(isAboveCurrentSlice,2) & ~all(isAboveCurrentSlice,2));
triangles = triangles(trianglesToKeep,:);
isAboveCurrentSlice = isAboveCurrentSlice(trianglesToKeep,:);
%2) which sides of the triangles intersect with the current slice (those between vertices that are on both sides of the current slice)
%find the vertices that are alone on one side of the slice
loneVertices = [isAboveCurrentSlice(:,1)~=isAboveCurrentSlice(:,2) & isAboveCurrentSlice(:,1)~=isAboveCurrentSlice(:,3) ...
                isAboveCurrentSlice(:,2)~=isAboveCurrentSlice(:,1) & isAboveCurrentSlice(:,2)~=isAboveCurrentSlice(:,3) ...
                isAboveCurrentSlice(:,3)~=isAboveCurrentSlice(:,1) & isAboveCurrentSlice(:,3)~=isAboveCurrentSlice(:,2)]';
triangles = triangles'; %transpose so that we can index more easily
pairVertices = reshape(triangles(~loneVertices),2,size(triangles,2))';
loneVertices = triangles(loneVertices);
%find the intersection between each of these segments and the centre of the current slice
% firstIntersection = currentSlice*ones(size(triangles,2),3);
a = (currentSlice-vertices(loneVertices,sliceIndex))./(vertices(pairVertices(:,1),sliceIndex) - vertices(loneVertices,sliceIndex));
firstIntersection(:,1) = vertices(loneVertices,axes2D(1)) + a .* (vertices(pairVertices(:,1),axes2D(1)) - vertices(loneVertices,axes2D(1)));
firstIntersection(:,2) = vertices(loneVertices,axes2D(2)) + a .* (vertices(pairVertices(:,1),axes2D(2)) - vertices(loneVertices,axes2D(2)));
% secondIntersection = currentSlice*ones(size(triangles,2),3);
b = (currentSlice-vertices(loneVertices,sliceIndex))./(vertices(pairVertices(:,2),sliceIndex) - vertices(loneVertices,sliceIndex));
secondIntersection(:,1) = vertices(loneVertices,axes2D(1)) + b .* (vertices(pairVertices(:,2),axes2D(1)) - vertices(loneVertices,axes2D(1)));
secondIntersection(:,2) = vertices(loneVertices,axes2D(2)) + b .* (vertices(pairVertices(:,2),axes2D(2)) - vertices(loneVertices,axes2D(2)));

%apply rotation to 2D coordinates (only working for rotations that are multiples of 90 deg)
switch mod(rotate,360)
  case 0
    %do nothing
  case {90,-270}
    %flip x coordinates
    firstIntersection(:,1) = sliceDims(1)+1 - firstIntersection(:,1);
    secondIntersection(:,1) = sliceDims(1)+1 - secondIntersection(:,1);
    %swap x and y
    firstIntersection = firstIntersection * [0 1 ;1 0];
    secondIntersection = secondIntersection * [0 1 ;1 0];
  case {180,-180}
    %flip x and y coordinates
    firstIntersection(:,1) = sliceDims(1)+1 - firstIntersection(:,1);
    firstIntersection(:,2) = sliceDims(2)+1 - firstIntersection(:,2);
    secondIntersection(:,1) = sliceDims(1)+1 - secondIntersection(:,1);
    secondIntersection(:,2) = sliceDims(2)+1 - secondIntersection(:,2);
  case {270,-90}
    %flip y coordinates
    firstIntersection(:,2) = sliceDims(2)+1 - firstIntersection(:,2);
    secondIntersection(:,2) = sliceDims(2)+1 - secondIntersection(:,2);
    %swap x and y
    firstIntersection = firstIntersection * [0 1 ;1 0];
    secondIntersection = secondIntersection * [0 1 ;1 0];
  otherwise
    %the more general case would require to figure out how exactly imrotate pads the rotated image
    %(see getBaseSlice.m). No time to do that + not very useful
    %However, this is a start, but has not been tested
    %first need to center the coordinates at the centre of the original (non-rotated) slice
    %(not available in this function at the moment)

    %then rotate the coordinates
    rotateRad = rotate/180*pi;
    xform = eye(3);
    xform(1:2,1:2) = [cos(rotateRad) -sin(rotateRad); sin(rotateRad) cos(rotateRad)];
    firstIntersection = (xform * [firstIntersection ones(size(firstIntersection,1),1)]')';
    secondIntersection = (xform * [secondIntersection ones(size(secondIntersection,1),1)]')';

    %then would need to de-center the coordinates using the dimensions of the rotated image output by imrotate
    %this depends on how exactly imrotate pads the rotated image and is probably wrong
    firstIntersection(:,1) = sliceDims(1)/2 + firstIntersection(:,1);
    firstIntersection(:,2) = sliceDims(2)/2 + firstIntersection(:,2);
    secondIntersection(:,1) = sliceDims(1)/2 + secondIntersection(:,1);
    secondIntersection(:,2) = sliceDims(2)/2 + secondIntersection(:,2);

    % update 22/07/2016: now that imrotate has been replaced by mrImRotate, should be easy to
    % look inside mrImrotate and take the padding code (probably not worth bothering though)
end

%now connect contiguous segments to speed-up plotting
c=0;
contours = [];
while ~isempty(firstIntersection)
  c=c+1;
  contours{c} = [firstIntersection(1,:);secondIntersection(1,:)]; % start from first segment coords
  firstIntersection(1,:)=[];  %remove this segment from  both the first and second intersection segment coords
  secondIntersection(1,:)=[];
  % find segment sharing one intersection with first segment
  % this intersection could be found either in the remaing first or second intersections
  [~,nextSegment] =  ismember(contours{c}(end,:),firstIntersection,'rows');
  if ~nextSegment
    [~,nextSegment] =  ismember(contours{c}(end,:),secondIntersection,'rows');
    foundInFirst = false;
  else
    foundInFirst = true;
  end
  while nextSegment %repeat while a shared intersection is found
    if foundInFirst %if the shared intersection is in the first intersections,
      %then the next intersection in the contour is in the second
      contours{c}(end+1,:) = secondIntersection(nextSegment,:); %add it to the list of contour coordinates
    else %and vice versa
      contours{c}(end+1,:) = firstIntersection(nextSegment,:);
    end
    firstIntersection(nextSegment,:)=[]; %remove current segment from both
    secondIntersection(nextSegment,:)=[];  %the first and second intersection coords
    [~,nextSegment] =  ismember(contours{c}(end,:),firstIntersection,'rows');  % ..etc..
    if ~nextSegment
      [~,nextSegment] =  ismember(contours{c}(end,:),secondIntersection,'rows');
      foundInFirst = false;
    else
      foundInFirst = true;
    end
  end
end
