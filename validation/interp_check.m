function interp_check
% interp_check.m
%
%   usage: interp_check
%  purpose: MATLAB side of the validation of mrpytools' 'cubic' and 'spline' interpolation
%           (src/mrpytools/render/interpn.py, render/imgproc.py interp3 / interp2,
%           analysis/registration.py warp_affine3 / warp_affine_interp3). Writes
%           <this folder>/reference_interp.mat for tests/test_interp_reference.py. Records what
%           MATLAB itself computes -- nothing is assumed:
%           A. interp3(V,x,y,z,method,extrap) and interpn(V,y,x,z,method,extrap) with method
%              'cubic' and 'spline', on small random volumes (non-square: 6x7x5, 5x4x6, 4x4x4,
%              and sizes with a dimension of 2 or 3), at interior points, grid nodes, points on
%              the boundary, just inside it, outside it (in one and in several dimensions) and a
%              NaN query; with extrap NaN, -77 and not given (where a spline extrapolates);
%           B. NaN in the data: a query on the NaN's node, on grid nodes beside it and on its
%              lines, between nodes near it and far away (does a zero weight skip a NaN?);
%           C. interp2 and 4-D interpn ('cubic', 'spline'; 'nearest' and 'linear' too, with
%              deliberate .5 coordinates, where ties are decided; and a sliceTimeCorrect-style
%              query of every grid point of the volume at a fractional time);
%           D. warpAffine3 with 'nearest', 'linear', 'cubic', 'spline', badVal NaN and -5,
%              border B = 0 and 2, outSize;
%           E. warpAffineInterp3 with the four methods on a time series with slice times, for a
%              middle frame and for the first and last frame (replicated frames).
%           Every call is in try/catch: an error is recorded as its message (the Python tests
%           then expect an error too). Read-only: no session, no file but the reference is
%           written, no figure. Needs mrTools on the path (warpAffine3.m, warpAffineInterp3.m,
%           addBorder.m, ieNotDefined.m), no toolbox. mrLoadRet need not be closed.
%           ref.meta (referenceMeta.m) records the MATLAB version, the mrTools commit, the date
%           for validation/reference_manifest.json.
%
%   example:
%     addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
%     interp_check

thisDir = fileparts(mfilename('fullpath'));
ref = struct;
if exist('referenceMeta', 'file') == 2
  ref.meta = referenceMeta(mfilename, {});
end
ref.matlabVersion = version;
ref.date = datestr(now);

% (No mrErrorDlg stand-in: warpAffine3, warpAffineInterp3 and addBorder call neither mrErrorDlg nor
% anything that opens a dialog; a failure is MATLAB's own error, caught below.)
rng(20261130, 'twister');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% A. interp3 / interpn on random volumes
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
sizes = {[6 7 5], [5 4 6], [4 4 4], [3 5 4], [2 4 4], [4 3 5], [7 6 2], [5 1 4]};
methods = {'cubic', 'spline'};
extrapModes = {NaN, -77, 'none'};
k = 0;
cases = struct('sz', {}, 'V', {}, 'xq', {}, 'yq', {}, 'zq', {}, 'method', {}, 'hasExtrap', {}, ...
               'extrap', {}, 'out3', {}, 'err3', {}, 'outN', {}, 'errN', {});
for iSz = 1:numel(sizes)
  sz = sizes{iSz};
  V = rand(sz) * 100 - 20;
  [xq, yq, zq] = makeQueries(sz);
  for iM = 1:numel(methods)
    for iE = 1:numel(extrapModes)
      k = k + 1;
      cases(k).sz = sz;
      cases(k).V = V;
      cases(k).xq = xq; cases(k).yq = yq; cases(k).zq = zq;
      cases(k).method = methods{iM};
      ex = extrapModes{iE};
      cases(k).hasExtrap = ~ischar(ex);
      if ischar(ex), cases(k).extrap = 0; else, cases(k).extrap = ex; end
      try
        if ischar(ex)
          o = interp3(V, xq, yq, zq, methods{iM});
        else
          o = interp3(V, xq, yq, zq, methods{iM}, ex);
        end
        cases(k).out3 = o(:)'; cases(k).err3 = '';
      catch e
        cases(k).out3 = []; cases(k).err3 = e.message;
      end
      try
        if ischar(ex)
          o = interpn(V, yq, xq, zq, methods{iM});
        else
          o = interpn(V, yq, xq, zq, methods{iM}, ex);
        end
        cases(k).outN = o(:)'; cases(k).errN = '';
      catch e
        cases(k).outN = []; cases(k).errN = e.message;
      end
    end
  end
end
ref.cases = cases;
ref.nCases = k;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% B. NaN in the data
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
sz = [7 8 6];
Vn = rand(sz) * 10;
Vn(4, 5, 3) = NaN;                   % (y, x, z)
% queries: [y x z]
nanQ = [4 5 3;        % on the NaN's node
        4 5 4;        % beside it along z (a zero weight on the NaN for a node query)
        4 6 3;        % beside it along x
        5 5 3;        % beside it along y
        4 5 3.5;      % between nodes on the NaN's line
        4.5 5 3;      % ditto along y
        4 5.5 3;      % ditto along x
        3.5 4.5 2.5;  % in a cell next to it (spline: any NaN slope on a shared line?)
        3 5 3;        % two nodes away along y
        4 7 3;        % two nodes away along x
        4 5 5;        % three nodes away along z
        2 2 2;        % far away, a node
        2.5 2.5 2.5;  % far away, between nodes
        6.5 7.5 5.5;  % far corner cell
        1 1 1; 7 8 6]; % the corners
nanCases = struct('method', {}, 'extrap', {}, 'out3', {}, 'err3', {});
j = 0;
for iM = 1:numel(methods)
  for ex = [NaN, -77]
    j = j + 1;
    nanCases(j).method = methods{iM};
    nanCases(j).extrap = ex;
    try
      o = interp3(Vn, nanQ(:,2), nanQ(:,1), nanQ(:,3), methods{iM}, ex);
      nanCases(j).out3 = o(:)'; nanCases(j).err3 = '';
    catch e
      nanCases(j).out3 = []; nanCases(j).err3 = e.message;
    end
  end
end
ref.nanV = Vn;
ref.nanQ = nanQ;
ref.nanCases = nanCases;
% a NaN query with extrap -77 and the default, and a query at +-Inf
infQ = [2.5 3.5 2.5; NaN 3 3; 3 NaN 3; 3 3 NaN; Inf 3 3; 3 -Inf 3];
infCases = struct('method', {}, 'extrap', {}, 'hasExtrap', {}, 'out3', {}, 'err3', {});
j = 0;
for iM = 1:numel(methods)
  for hasEx = [1 0]
    j = j + 1;
    infCases(j).method = methods{iM};
    infCases(j).hasExtrap = hasEx;
    infCases(j).extrap = -77;
    try
      if hasEx
        o = interp3(Vn, infQ(:,2), infQ(:,1), infQ(:,3), methods{iM}, -77);
      else
        o = interp3(Vn, infQ(:,2), infQ(:,1), infQ(:,3), methods{iM});
      end
      infCases(j).out3 = o(:)'; infCases(j).err3 = '';
    catch e
      infCases(j).out3 = []; infCases(j).err3 = e.message;
    end
  end
end
ref.infQ = infQ;
ref.infCases = infCases;
% NaN-free V for the Inf/NaN queries too
Vc = rand(sz) * 10;
ref.infV = Vc;
infCases2 = infCases;
for j = 1:numel(infCases2)
  try
    if infCases2(j).hasExtrap
      o = interp3(Vc, infQ(:,2), infQ(:,1), infQ(:,3), infCases2(j).method, -77);
    else
      o = interp3(Vc, infQ(:,2), infQ(:,1), infQ(:,3), infCases2(j).method);
    end
    infCases2(j).out3 = o(:)'; infCases2(j).err3 = '';
  catch e
    infCases2(j).out3 = []; infCases2(j).err3 = e.message;
  end
end
ref.infCases2 = infCases2;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% C. interp2 and 4-D interpn
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
A2 = rand(6, 7) * 50;
x2 = [1 7 3.3 4.5 6.99 1.001 0.5 7.5 2 NaN 5.5 3 6.5 1.5]';
y2 = [1 6 2.2 5.5 1.001 5.999 3 3 0.2 2 6.5 NaN 1 4.4]';
ref.A2 = A2; ref.x2 = x2; ref.y2 = y2;
i2 = struct('method', {}, 'extrap', {}, 'hasExtrap', {}, 'out', {}, 'err', {});
j = 0;
for iM = 1:numel(methods)
  for hasEx = [1 0]
    j = j + 1;
    i2(j).method = methods{iM}; i2(j).hasExtrap = hasEx; i2(j).extrap = -77;
    try
      if hasEx
        o = interp2(A2, x2, y2, methods{iM}, -77);
      else
        o = interp2(A2, x2, y2, methods{iM});
      end
      i2(j).out = o(:)'; i2(j).err = '';
    catch e
      i2(j).out = []; i2(j).err = e.message;
    end
  end
end
ref.interp2 = i2;

V4 = rand(5, 6, 4, 7) * 30;
m = 40;
q4 = [1 + 4*rand(m,1), 1 + 5*rand(m,1), 1 + 3*rand(m,1), 1 + 6*rand(m,1)];
q4(1,:) = [1 1 1 1]; q4(2,:) = [5 6 4 7]; q4(3,:) = [3 3 2 4];          % corners, a node
q4(4,:) = [2.5 3.5 2.5 1.2]; q4(5,:) = [2.5 3.5 2.5 6.8];               % the time ends
q4(6,:) = [0.5 3 2 4]; q4(7,:) = [3 3 2 7.5]; q4(8,:) = [3 3 2 0.9];    % outside
q4(9,:) = [3 NaN 2 4];
ref.V4 = V4; ref.q4 = q4;
i4 = struct('method', {}, 'extrap', {}, 'hasExtrap', {}, 'out', {}, 'err', {});
j = 0;
for iM = 1:numel(methods)
  for hasEx = [1 0]
    j = j + 1;
    i4(j).method = methods{iM}; i4(j).hasExtrap = hasEx; i4(j).extrap = -77;
    try
      if hasEx
        o = interpn(V4, q4(:,1), q4(:,2), q4(:,3), q4(:,4), methods{iM}, -77);
      else
        o = interpn(V4, q4(:,1), q4(:,2), q4(:,3), q4(:,4), methods{iM});
      end
      i4(j).out = o(:)'; i4(j).err = '';
    catch e
      i4(j).out = []; i4(j).err = e.message;
    end
  end
end
ref.interpn4 = i4;

% 'nearest' and 'linear' in 4-D, with deliberate .5 coordinates (where nearest decides its ties:
% up, down or to even) in each dimension and in several at once, nodes, outside points
q4h = [1.5 2 2 3; 2 2.5 2 3; 2 2 1.5 3; 2 2 2 3.5; 2.5 3.5 2.5 4.5; 4.5 5.5 3.5 6.5;   % ties
       0.5 2 2 3; 5.5 2 2 3; 2 6.5 2 3; 2 2 4.5 3; 2 2 2 0.5; 2 2 2 7.5;              % outside by .5
       1 1 1 1; 5 6 4 7; 3 3 2 4; 4.5 5.5 3.5 7; 1.5 1.5 1.5 1.5; 2.25 2.75 2.5 3.5; ...
       1.4999999 2 2 3; 1.5000001 2 2 3; NaN 2 2 3; 2 2 2 NaN];
ref.q4h = q4h;
i4h = struct('method', {}, 'extrap', {}, 'hasExtrap', {}, 'out', {}, 'err', {});
j = 0;
for method = {'nearest', 'linear'}
  for hasEx = [1 0]
    j = j + 1;
    i4h(j).method = method{1}; i4h(j).hasExtrap = hasEx; i4h(j).extrap = -77;
    try
      if hasEx
        o = interpn(V4, q4h(:,1), q4h(:,2), q4h(:,3), q4h(:,4), method{1}, -77);
      else
        o = interpn(V4, q4h(:,1), q4h(:,2), q4h(:,3), q4h(:,4), method{1});
      end
      i4h(j).out = o(:)'; i4h(j).err = '';
    catch e
      i4h(j).out = []; i4h(j).err = e.message;
    end
  end
end
ref.interpn4h = i4h;

% a sliceTimeCorrect-style query: every grid point of the volume, in time at frame - sliceTime(z)
% (the query arrays are the size of the volume, as motioncomp's sliceTimeCorrect passes them)
[Yg, Xg, Zg] = ndgrid(1:5, 1:6, 1:4);
stFull = [-0.4 -0.15 0.1 0.35];
Tg = 3.4 - stFull(Zg);
ref.stY = Yg; ref.stX = Xg; ref.stZ = Zg; ref.stT = Tg;
iF = struct('method', {}, 'out', {}, 'err', {});
j = 0;
for iM = {'nearest', 'linear', 'cubic', 'spline'}
  j = j + 1;
  iF(j).method = iM{1};
  try
    o = interpn(V4, Yg, Xg, Zg, Tg, iM{1}, NaN);
    iF(j).out = o; iF(j).err = '';
  catch e
    iF(j).out = []; iF(j).err = e.message;
  end
end
ref.interpnFull = iF;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% D. warpAffine3
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
[Y, X, Z] = ndgrid(1:10, 1:12, 1:8);
vol = 100 + 30*sin(X/3) .* cos(Y/4) + 20*sin(Z/2 + X/5) + 10*rand(size(X));
A = [cos(0.1) -sin(0.1) 0 0.8; sin(0.1) cos(0.1) 0 -0.5; 0 0 1 0.3; 0 0 0 1];
Ashift = [1 0 0 0.5; 0 1 0 -0.25; 0 0 1 0.75; 0 0 0 1];     % a shift: edge voxels leave the volume
Abig = [1.1 0.05 0 -1; -0.05 0.95 0.1 2; 0 -0.1 1.05 0.5; 0 0 0 1];
transforms = {A, Ashift, Abig, eye(4)};
wmethods = {'nearest', 'linear', 'cubic', 'spline'};
warps = struct('method', {}, 'A', {}, 'badVal', {}, 'B', {}, 'outSize', {}, 'out', {}, 'err', {});
j = 0;
for iA = 1:numel(transforms)
  for iM = 1:numel(wmethods)
    for badVal = [NaN -5]
      for B = [0 2]
        if badVal == -5 && iA > 2, continue, end
        j = j + 1;
        warps(j).method = wmethods{iM}; warps(j).A = transforms{iA}; warps(j).badVal = badVal;
        warps(j).B = B; warps(j).outSize = size(vol);
        try
          o = warpAffine3(vol, transforms{iA}, badVal, B, wmethods{iM});
          warps(j).out = o; warps(j).err = '';
        catch e
          warps(j).out = []; warps(j).err = e.message;
        end
      end
    end
  end
end
% a different output size, and a 3x4 transform
for iM = 1:numel(wmethods)
  j = j + 1;
  warps(j).method = wmethods{iM}; warps(j).A = A(1:3,:); warps(j).badVal = NaN;
  warps(j).B = 0; warps(j).outSize = [8 9 6];
  try
    o = warpAffine3(vol, A(1:3,:), NaN, 0, wmethods{iM}, [8 9 6]);
    warps(j).out = o; warps(j).err = '';
  catch e
    warps(j).out = []; warps(j).err = e.message;
  end
end
ref.vol = vol;
ref.warps = warps;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% E. warpAffineInterp3
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
[Y, X, Z] = ndgrid(1:8, 1:9, 1:6);
nt = 6;
ts = zeros(8, 9, 6, nt);
for t = 1:nt
  ts(:,:,:,t) = 100 + 25*sin((X+0.3*t)/3) .* cos((Y-0.2*t)/4) + 15*sin(Z/2 + t/2) + 5*rand(size(X));
end
sliceTimes = (0:5)/6 - 0.5;
sliceTimesPos = (0:5)/6 + 0.1;
Aw = [cos(0.05) -sin(0.05) 0 0.6; sin(0.05) cos(0.05) 0 -0.4; 0 0 1 0.2; 0 0 0 1];
wi = struct('method', {}, 'frame', {}, 'A', {}, 'sliceTimes', {}, 'badVal', {}, 'out', {}, 'err', {});
j = 0;
sts = {sliceTimes, sliceTimesPos, zeros(1, 6)};
for iM = 1:numel(wmethods)
  for frame = [3 1 6]
    for iS = 1:numel(sts)
      for badVal = [NaN -3]
        j = j + 1;
        wi(j).method = wmethods{iM}; wi(j).frame = frame; wi(j).A = Aw;
        wi(j).sliceTimes = sts{iS}; wi(j).badVal = badVal;
        try
          o = warpAffineInterp3(ts, frame, Aw, sts{iS}, badVal, wmethods{iM});
          wi(j).out = o; wi(j).err = '';
        catch e
          wi(j).out = []; wi(j).err = e.message;
        end
      end
    end
  end
end
ref.ts = ts;
ref.warpInterp = wi;

save(fullfile(thisDir, 'reference_interp.mat'), 'ref', '-v7');
disp(['wrote ' fullfile(thisDir, 'reference_interp.mat')]);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [xq, yq, zq] = makeQueries(sz)
% query points of a volume V(y, x, z) of size sz: xq runs along dimension 2, yq along 1, zq along 3
n1 = sz(1); n2 = sz(2); n3 = sz(3);
m = 30;
y = 1 + (n1-1)*rand(m, 1); x = 1 + (n2-1)*rand(m, 1); z = 1 + (n3-1)*rand(m, 1);   % interior
% grid nodes
y = [y; randi(n1, 8, 1)]; x = [x; randi(n2, 8, 1)]; z = [z; randi(n3, 8, 1)];
% on the boundary (one coordinate on an edge, the others fractional), and the corners
y = [y; 1; n1; 1.5; n1-0.5; 1; n1];
x = [x; 1.5; n2-0.5; 1; n2; n2; 1];
z = [z; 1 + (n3-1)*0.3; 1 + (n3-1)*0.7; n3; 1; 1; n3];
% just inside the boundary
y = [y; 1+1e-9; n1-1e-9; 1.001; n1-0.001];
x = [x; 1.001; n2-0.001; 1+1e-9; n2-1e-9];
z = [z; n3-0.001; 1.001; n3-1e-9; 1+1e-9];
% outside: in one dimension, in several, far away
y = [y; 0.5; 1+(n1-1)*0.5; 1+(n1-1)*0.5; n1+0.5; 0; n1+3; -2];
x = [x; 1+(n2-1)*0.5; 0.99; 1+(n2-1)*0.5; n2+0.01; 0; n2+3; -2];
z = [z; 1+(n3-1)*0.5; 1+(n3-1)*0.5; n3+0.5; 1+(n3-1)*0.5; 0; n3+3; -2];
% a NaN query (in x), and one in z
y = [y; 1.5; 1.5];
x = [x; NaN; 1.5];
z = [z; 1.5; NaN];
xq = x; yq = y; zq = z;
