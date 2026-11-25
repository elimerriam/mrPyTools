function motion_check
% motion_check.m
%
%   usage: motion_check
%  purpose: MATLAB side of the mrpytools motion-compensation validation. Builds deterministic synthetic
%           volumes from closed-form functions (so Python can rebuild identical inputs), runs mrTools'
%           warpAffine3, computeDerivatives3, estMotion3, estMotionIter3, estMotionInterp3,
%           warpAffineInterp3, motionCompPreprocessing and robustMest on them and writes
%           <this folder>/reference_motion.mat for tests/test_motion_reference.py.
%           Needs mrTools on the path (mlrPath / addpath(genpath('~/proj/mrTools'))).
%           ref.meta (referenceMeta.m) records the MATLAB version, the mrTools commit and the
%           date for validation/reference_manifest.json.
%
%   example:
%     addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
%     motion_check

thisDir = fileparts(mfilename('fullpath'));
ref = struct;
ref.meta = referenceMeta(mfilename, {});
ref.matlabVersion = version;
ref.date = datestr(now);

[Y, X, Z] = ndgrid(1:30, 1:32, 1:12);
vol = @(dx, dy, dz) 1000 + 200*sin((X+dx)/5) .* cos((Y+dy)/6) + 150*sin((Z+dz)/3 + (X+dx)/9) + 100*cos((Y+dy)/4 - (Z+dz)/5);
v1 = vol(0, 0, 0);
v2 = vol(1.2, -0.7, 0.4);          % shifted copy
ref.shift = [1.2 -0.7 0.4];

A = [cos(0.03) -sin(0.03) 0 0.8; sin(0.03) cos(0.03) 0 -0.5; 0 0 1 0.3; 0 0 0 1];
ref.A = A;
ref.warp = warpAffine3(v1, A, NaN, 0, 'linear');
ref.warpNearest = warpAffine3(v1, A, NaN, 0, 'nearest');

[fx, fy, fz, ft] = computeDerivatives3(v1, v2, 'valid');
ref.fx = fx; ref.fy = fy; ref.fz = fz; ref.ft = ft;

ref.M3 = estMotion3(v1, v2, 1, 0, 0, [2 2 2; 28 30 10]);
ref.M3robust = estMotion3(v1, v2, 1, 1, 0, [2 2 2; 28 30 10]);
ref.Miter = estMotionIter3(v1, v2, 5, eye(4), 1, 0, 0, [2 2 2; 28 30 10]);
ref.MiterRobust = estMotionIter3(v1, v2, 5, eye(4), 1, 1, 0, [2 2 2; 28 30 10]);
ref.MiterInitial = estMotionIter3(v1, v2, 3, [1 0 0 0.5; 0 1 0 0; 0 0 1 0; 0 0 0 1], 1, 0, 0, [2 2 2; 28 30 10]);

% 4-D series with slice times
nt = 5;
ts = zeros(30, 32, 12, nt);
for t = 1:nt
  ts(:,:,:,t) = vol(0.3*t, -0.2*t, 0.1*t) + 20*t;
end
sliceTimes = ((0:11)/12 - 0.5);
ref.sliceTimes = sliceTimes;
ref.warpInterp = warpAffineInterp3(ts, 3, A, sliceTimes, NaN, 'linear');
ref.warpInterpFirst = warpAffineInterp3(ts, 1, A, 0*sliceTimes + 0.25, NaN, 'linear');
ref.MinterpA = estMotionInterp3(ts, ts, 2, 4, 4, eye(4), sliceTimes, 1, 0, 0, [2 2 2; 28 30 10]);
ref.MinterpB = estMotionInterp3(v1, ts, 1, 4, 4, eye(4), sliceTimes, 1, 0, 0, [2 2 2; 28 30 10]);

% motionCompPreprocessing (estFilIntGrad is a local function of it): gradient-intensity correction
pp = struct('baseFrame','first','driftCorrection',0,'gradIntensityCorrection',1,'tSmooth',0,'crop',[], ...
            'sliceTimeCorrection',0,'sliceTimeString','middle of TR');
ts2 = ts + 30*sin(X.*Y/50);
[c1, crop1, st1, bv1, bf1] = motionCompPreprocessing(ts2, pp, 1, 4, 5, [], []);
ref.pre1 = c1; ref.preCrop1 = crop1; ref.preBase1 = bv1; ref.preF1 = bf1;
% drift correction + temporal smoothing + mean base + slice times + explicit crop
pp2 = struct('baseFrame','mean','driftCorrection',1,'gradIntensityCorrection',0,'tSmooth',1,'crop',[3 3 3; 40 40 11], ...
            'sliceTimeCorrection',1,'sliceTimeString','middle of TR');
[c2, crop2, st2, bv2, bf2] = motionCompPreprocessing(ts2, pp2, 1, 4, 5, sliceTimes + 0.5, []);
ref.pre2 = c2; ref.preCrop2 = crop2; ref.preBase2 = bv2; ref.preF2 = bf2; ref.preSt2 = st2;
% 'first' base frame with slice time correction, and 'last'
pp3 = pp2; pp3.baseFrame = 'first'; pp3.crop = []; pp3.tSmooth = 0;
[~, ~, ~, bv3, bf3] = motionCompPreprocessing(ts2, pp3, 1, 4, 5, sliceTimes + 0.5, []);
ref.preBase3 = bv3; ref.preF3 = bf3;
pp3.baseFrame = 'last';
[~, ~, ~, bv4, bf4] = motionCompPreprocessing(ts2, pp3, 1, 4, 5, sliceTimes + 0.5, []);
ref.preBase4 = bv4; ref.preF4 = bf4;

% robustMest
[a, b] = meshgrid(1:20, 1:3);
AA = [a(:).^0, sin(a(:).*b(:)), cos(a(:)+b(:))];
bb = AA * [1; -2; 0.5] + 0.01*cos(7*(1:60)'); bb(1:5) = bb(1:5) + 40;
ref.robustA = AA; ref.robustB = bb;
[p, w] = robustMest(AA, bb);
ref.robustP = p; ref.robustW = w;

save(fullfile(thisDir, 'reference_motion.mat'), 'ref', '-v7');
disp(['wrote ' fullfile(thisDir, 'reference_motion.mat')]);
