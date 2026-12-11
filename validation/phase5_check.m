function phase5_check(sessionDir)
% phase5_check.m
%
%   usage: phase5_check(sessionDir)
%  purpose: MATLAB side of the mrpytools Phase 5 validation (flat maps and surfaces).
%           Records MATLAB's results for
%             * edge() on binary test patterns and on the restored flat map's curvature image
%               (edge(im>0.5)&edge(im<0.5), the gyrus/sulcus boundary of refreshMLRDisplay),
%           and writes <this folder>/reference_phase5.mat for tests/test_phase5_reference.py.
%           The session is opened with mrOpenWindow and the window is closed WITHOUT mrQuit;
%           the session is not modified. Needs the Image Processing Toolbox.
%           ref.meta (referenceMeta.m) records the MATLAB version, the mrTools commit, the
%           date and the arguments for validation/reference_manifest.json.
%
%   example (the example session's folder):
%     addpath ~/proj/mrPyTools/validation
%     phase5_check('<example session>')

if nargin < 1, help phase5_check; return; end
metaArgs = {sessionDir};                      % the argument as given, for ref.meta
sessionDir = expandHome(sessionDir);
thisDir = fileparts(mfilename('fullpath'));
origDir = pwd;
cleanupDir = onCleanup(@() cd(origDir));

ref = struct;
ref.meta = referenceMeta(mfilename, metaArgs);
ref.matlabVersion = version;
ref.date = datestr(now);

%%%%%%%%%%%%%%%%%%%%%%% edge() on binary patterns
pat = {};
a = false(20, 20); a(7:14, 7:14) = true; pat{end+1} = a;                             % square
[x, y] = meshgrid(1:30, 1:30); pat{end+1} = (x - 15).^2 + (y - 14).^2 < 49;          % disk
rng(1); pat{end+1} = conv2(rand(40, 50), ones(5) / 25, 'same') > 0.5;                % blobs
a = false(15, 15); a(1:5, :) = true; pat{end+1} = a;                                 % touches the border
a = false(15, 15); a(5:6, 3:12) = true; pat{end+1} = a;                              % 2-pixel wide bar
ref.patterns = pat;
ref.edgeOfPattern = cellfun(@(p) edge(p), pat, 'UniformOutput', false);
ref.edgeOfComplement = cellfun(@(p) edge(~p), pat, 'UniformOutput', false);

%%%%%%%%%%%%%%%%%%%%%%% the restored flat map
global MLR
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(phase5_check) Please quit mrLoadRet first (mrQuit), then run phase5_check again.');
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
if isempty(v), error('(phase5_check) mrOpenWindow failed'); end
fig = viewGet(v, 'figNum');
set(fig, 'CloseRequestFcn', 'closereq');
cleanupFig = onCleanup(@() closeWithoutSaving(fig));

flatBase = [];
for b = 1:viewGet(v, 'numBase')
  if viewGet(v, 'baseType', b) == 1, flatBase = b; break; end
end
if ~isempty(flatBase)
  v = viewSet(v, 'curBase', flatBase);
  ref.flatBase = flatBase;
  ref.flatRotate = viewGet(v, 'rotate');
  [im, coords, coordsH] = getBaseSlice(v, viewGet(v, 'curSlice'), viewGet(v, 'baseSliceIndex', flatBase), ...
                                       viewGet(v, 'rotate'), flatBase, 1);
  ref.flatIm = single(im);
  ref.flatEdgeGt = edge(im > 0.5 + 0);
  ref.flatEdgeLt = edge(im < 0.5 + 0);
  ref.flatBoundary = ref.flatEdgeGt & ref.flatEdgeLt;
end

%%%%%%%%%%%%%%%%%%%%%%% polygon ROI on a surface (drawSurfaceROI's algorithm for given vertices)
surfBase = [];
for b = 1:viewGet(v, 'numBase')
  if viewGet(v, 'baseType', b) == 2, surfBase = b; break; end
end
if ~isempty(surfBase)
  v = viewSet(v, 'curBase', surfBase);
  ref.surfBase = surfBase;
  baseSurface = viewGet(v, 'baseSurface');
  ref.surfCorticalDepth = viewGet(v, 'corticalDepth');
  [~, v0] = min(sum((baseSurface.vtcs - repmat(mean(baseSurface.vtcs), size(baseSurface.vtcs, 1), 1)).^2, 2));
  offs = [8 0 0; 0 8 0; -8 0 0; 0 -8 0];
  key = zeros(1, 5);
  for k = 1:4
    target = baseSurface.vtcs(v0, :) + offs(k, :);
    [~, key(k)] = min(sum((baseSurface.vtcs - repmat(target, size(baseSurface.vtcs, 1), 1)).^2, 2));
  end
  key(5) = v0;
  ref.surfKey = key;
  try
    % mlrGetPathBetween needs the compiled dijkstrap mex: use the same mesh graph with MATLAB's shortestpath
    mesh.uniqueVertices = baseSurface.vtcs;
    mesh.uniqueFaceIndexList = baseSurface.tris;
    mesh.connectionMatrix = findConnectionMatrix(mesh);
    D = find3DNeighbourDists(mesh);
    G = graph(max(D, D'));
    ref.surfPath = shortestpath(G, key(1), key(2));
    ref.surfCoords = surfaceRoiCoords(v, key, G);
  catch err
    ref.surfError = err.message;
  end
end

save(fullfile(thisDir, 'reference_phase5.mat'), 'ref', '-v7');
fprintf('(phase5_check) wrote %s\n', fullfile(thisDir, 'reference_phase5.mat'));
end

function coords = surfaceRoiCoords(v, roiKeyVertices, G)
% drawSurfaceROI.m lines 52-110 (without the plotting), for given key vertices
cmap = viewGet(v, 'baseCoordMap');
baseSurface = viewGet(v, 'baseSurface');
drawVertices = [roiKeyVertices(1:end-1) roiKeyVertices(1)];
edgeVertices = [];
for vertexIndex = 2:length(drawVertices)
  pathVertices = shortestpath(G, drawVertices(vertexIndex-1), drawVertices(vertexIndex));
  edgeVertices = [edgeVertices pathVertices];
end
vList = roiKeyVertices(end);
tris = baseSurface.tris(:);
trisSize = size(baseSurface.tris);
lastLen = -inf;
while(length(vList) > lastLen)
  lastLen = length(vList);
  intersectTris = find(ismember(tris, vList));
  [intersectTris, dummy] = ind2sub(trisSize, intersectTris);
  intersectTris = unique(intersectTris);
  vList = unique(tris(sub2ind(trisSize, repmat(intersectTris, 1, 3), repmat([1 2 3], length(intersectTris), 1))));
  vList = setdiff(vList, edgeVertices);
end
vList = union(vList, edgeVertices);
coords = [];
corticalDepths = viewGet(v, 'corticalDepth');
for corticalDepth = cmap.corticalDepths(cmap.corticalDepths >= corticalDepths(1) & cmap.corticalDepths <= corticalDepths(end))
  coords = [coords; squeeze(cmap.coords(1, vList, 1, :, cmap.corticalDepths == corticalDepth))];
end
coords = unique(coords, 'rows');
coords = [coords ones(size(coords, 1), 1)]';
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
