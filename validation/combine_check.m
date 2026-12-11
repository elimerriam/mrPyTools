function combine_check(sessionDir)
% combine_check.m
%
%   usage: combine_check([sessionDir])
%  purpose: MATLAB side of the validation of mrpytools' Overlays > Combine/Transform Overlays
%           (src/mrpytools/edit/combine.py and src/mrpytools/combine/). Writes
%           <this folder>/reference_combine.mat for tests/test_combine_reference.py:
%           - the 14 functions of Plugin/GLM_v2/combineTransformOverlayFunctions called directly
%             on fixed synthetic overlays (made here with rng and stored in the file);
%           - MATLAB expressions (built-ins with NaNs, dimensions and options) evaluated on the
%             same arrays: mrpytools' MATLAB-expression evaluator must reproduce them;
%           - norminv, normcdf, tcdf, fcdf, chi2cdf, betainc and gammainc on fixed grids;
%           - with sessionDir: combineTransformOverlays(v,[],'justGetParams=1','defaultParams=1')
%             and full runs of combineTransformOverlays on a view of the session, with the
%             Averages group's corAnal.mat loaded (read only) and installed in memory only,
%             for a set of parameter settings stored in the file; per new overlay its name,
%             clip, range, type, slice 27 of its data, the sum of its non-NaN values and its
%             number of NaNs.
%           Read-only: nothing is saved (no saveSession, no analysis file) and no figure is
%           opened; run it with mrLoadRet not running. Needs the Statistics Toolbox (norminv,
%           tcdf, nanmean, ...) and, for clusterComMax, the Image Processing Toolbox
%           (bwconncomp): a part that cannot run is recorded with its error message and the
%           Python tests skip it. ref.meta (referenceMeta.m) records the MATLAB version, the
%           mrTools commit, the date and the arguments for validation/reference_manifest.json.
%
%   example (the example session's folder):
%     addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
%     combine_check('<example session>')

if nargin < 1, sessionDir = ''; end
metaArgs = {sessionDir};
sessionDir = expandHome(sessionDir);
thisDir = fileparts(mfilename('fullpath'));
origDir = pwd;
cleanupDir = onCleanup(@() cd(origDir));

global MLR
if ~isempty(sessionDir) && ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(combine_check) Please quit mrLoadRet first (mrQuit), then run combine_check again.');
end

ref = struct;
if exist('referenceMeta', 'file') == 2
  ref.meta = referenceMeta(mfilename, metaArgs);
end
ref.matlabVersion = version;
ref.date = datestr(now);
ref.sessionDir = sessionDir;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% A. the 14 functions on synthetic overlays
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
rng(20261125, 'twister');
sz = [7 6 5];
in = struct;
in.A = rand(sz); in.A(1,1,1) = NaN; in.A(3,4,2) = NaN;
in.B = rand(sz); in.B(2,3,4) = NaN;
in.C = rand(sz); in.D = rand(sz) - 0.2;          % D has negative values (weightedMeanStd)
in.P = rand(sz).^3;
in.P(1:3,1,1) = NaN; in.P(4,1,1) = 0; in.P(5,1,1) = 1; in.P(7,1,1) = in.P(6,1,1);  % NaN, 0, 1, a tie
in.P(1,2,1) = 1e-20; in.P(2,2,1) = 1e-15; in.P(3,2,1) = 2e-16;                   % tiny p values
in.Psmall = in.P(:,:,1:2);                         % few enough tests for Hommel's O(n^2)
in.Coh = 0.95*rand(sz); in.Coh(1,1,1) = 0; in.Coh(2,1,1) = NaN; in.Coh(3,1,1) = 1;
in.Z = 1.5*randn(sz); in.Z(4,4,4) = NaN;
in.Znan = in.Z; in.Znan(1:2,1:2,1) = NaN;
% rmHotellingT2: 5 subjects x 2 variables, NaNs in one variable only at some voxels
for i = 1:5
  in.hx{i} = 0.3 + randn(sz); in.hy{i} = -0.2 + randn(sz);
end
in.hx{1}(1,1,1) = NaN; in.hy{2}(1,1,1) = NaN;     % the two variables' NaN masks differ
in.hx{3}(2,1,1) = NaN; in.hy{3}(2,1,1) = NaN;     % a complete pair missing
in.hx{4}(3,1,1) = NaN; in.hx{5}(3,1,1) = NaN; in.hy{1}(3,1,1) = NaN;   % N = 2 <= p: NaN
% 50 subjects (the chi-square branch) on a small volume
szs = [3 2 2];
for i = 1:50
  in.h50x{i} = 0.2 + randn(szs); in.h50y{i} = 0.1 + randn(szs);
end
in.h50x{7}(1,1,1) = NaN; in.h50y{9}(1,1,1) = NaN;
ref.inputs = in;

f = struct;
f.PtoZ = tryCall(@() PtoZ(in.P));
f.coherenceToP = tryCall(@() coherenceToP(in.Coh, 160));
f.coherenceToP_n10 = tryCall(@() coherenceToP(in.Coh, 10));
f.fdrAdjustment = tryCall(@() fdrAdjustment(in.P));
f.multipleTestsAdjustment = tryCall2(@() multipleTestsAdjustment(in.Psmall), 2);
f.hardThreshold = tryCall(@() hardThreshold(in.A, @(x)x>0.5));
f.hardThreshold0 = tryCall(@() hardThreshold(in.A, @(x)x>0.5, 0));
f.maskAwithB = tryCall(@() maskAwithB(in.A, in.B, @(x)x<=0.3));
f.maskBwithA = tryCall(@() maskBwithA(in.A, in.B, @(x)x<=0.3, -1));
f.maskWithLast = tryCall2(@() maskWithLast(in.A, in.B, in.C, @(x)x>0.5), 2);
f.maskWithLast0 = tryCall2(@() maskWithLast(in.A, in.B, in.C, @(x)x>0.5, 0), 2);
f.indexMax = tryCall2(@() indexMax(in.A, in.B, in.C), 2);
f.indexMin = tryCall2(@() indexMin(in.A, in.B, in.C), 2);
f.weightedMeanStd = tryCall2(@() weightedMeanStd(in.A, in.B, in.C, in.D), 2);
f.spatialSmooth15 = tryCall(@() spatialSmooth(in.Znan, 1.5));
f.spatialSmooth2 = tryCall(@() spatialSmooth(in.Znan, 2));
f.spatialSmooth123 = tryCall(@() spatialSmooth(in.Znan, [1 2 3]));
f.clusterComMax = tryCall2(@() clusterComMax(in.Z, @(x)x>1.65), 3);
f.clusterComMax2 = tryCall2(@() clusterComMax(in.Z, @(x)x>1, 2), 3);
args = {};
for i = 1:5, args{end+1} = in.hx{i}; args{end+1} = in.hy{i}; end
f.rmHotellingT2 = tryCall2(@() rmHotellingT2(args{:}), 3);
args = {};
for i = 1:50, args{end+1} = in.h50x{i}; args{end+1} = in.h50y{i}; end
f.rmHotellingT2_50 = tryCall2(@() rmHotellingT2(args{:}), 3);
ref.functions = f;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% B. MATLAB expressions on x (NaNs), y, p
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
x = in.A; y = in.B; p = in.P; %#ok<NASGU>
exprs = {'max(x,[],3)', 'min(x,[],2)', 'max(x,y)', 'min(x,0.5)', 'max(x,[],''all'')', ...
         'mean(x,3)', 'mean(x,3,''omitnan'')', 'mean(x)', 'median(x,1)', ...
         'median(x,3,''omitnan'')', 'std(x,0,3)', 'std(x,1,2)', 'std(x,[],3,''omitnan'')', ...
         'var(x,0,3)', 'sum(x,3)', 'sum(x,3,''omitnan'')', 'sum(y,''all'')', 'prod(y,1)', ...
         'any(x>0.9,3)', 'all(x>0.1,3)', 'nanmean(x,3)', 'nansum(x,3)', 'nanstd(x,0,3)', ...
         'nanmedian(x,3)', 'nanmax(x,[],3)', 'nanvar(x,1,3)', ...
         'mod(10*y-5,3)', 'rem(10*y-5,3)', 'mod(10*y-5,-3)', 'mod(y,0)', 'rem(y,0)', ...
         'round(10*y-5)', 'round([-2.5 -1.5 -0.5 0.5 1.5 2.5])', 'fix(10*y-5)', ...
         'floor(10*y-5)', 'ceil(10*y-5)', 'abs(x-0.5)', 'sign(x-0.5)', 'sqrt(x)', 'log10(x)', ...
         'log(x)', 'log2(y)', 'exp(-x)', 'x.^2', '2.^x', '(x+y)/2', '2*x-1', 'x./y', 'y.\x', ...
         '-x.^2', '2^-2', '-2^2', 'x>0.5 & y<0.5', 'x>0.5 | y<0.5', '~isnan(x)', 'xor(y>0.5,y<0.7)', ...
         'isinf(1./(y-y))', 'isfinite(1./(x-x))', 'atan2(x-0.5,y-0.5)', 'hypot(x,y)', ...
         'nthroot(10*y-5,3)', 'norminv(p)', 'normcdf(10*y-5)', 'normpdf(x)', 'tcdf(4*y-2,5)', ...
         'fcdf(3*y,2,10)', 'chi2cdf(4*y,3)', '-log10(p)', 'max(0,-norminv(p))', '1-p', ...
         'x.*(y>0.3)', 'size(x)', 'numel(x)', '[1 -2]', '[1 - 2]', ...
         '1:0.5:3', '0:0.1:0.3', '[1 2; 3 4]''', 'max([1 NaN 3])', 'min([NaN NaN])', ...
         'mean([])', 'squeeze(sum(x,1))', 'gamma(y*5)', 'gammaln(y*5+1)', 'erf(y)', ...
         'erfc(3*y)', 'betainc(y,2,3)', 'gammainc(5*y,2)', ...
         'sum([])', 'prod([])', 'median([])', 'std([])', 'var([])', 'any([])', 'all([])', ...
         'max([])', 'nanmean([])', '1./(x+1)', '10.^(-x)', '2.\x', '1.e1*y', ...
         '[1 2; 3 4].^[1 2]''', '[1 2; 3 4]''.^[1 2]', 'x.^2''', '2^-1^-2', '2^+3^2', '2^3^2'};
e = struct;
e.exprs = exprs;
e.results = cell(size(exprs));
e.errors = cell(size(exprs));
for k = 1:length(exprs)
  try
    e.results{k} = eval(exprs{k});
    e.errors{k} = '';
  catch err
    e.results{k} = [];
    e.errors{k} = err.message;
  end
end
% two outputs
exprs2 = {'max(x,[],3)', 'min(x,[],1)', 'max(x,[],''all'')', 'max([NaN NaN; 1 NaN])'};
e.exprs2 = exprs2;
e.results2 = cell(2, length(exprs2));
for k = 1:length(exprs2)
  try
    [o1, o2] = eval(exprs2{k});
    e.results2{1,k} = o1; e.results2{2,k} = o2;
  catch err
    e.results2{1,k} = err.message;
  end
end
ref.expressions = e;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% C. special functions on grids
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
s = struct;
s.p = [0 1e-300 1e-100 1e-20 1e-16 1e-10 1e-5 0.001 0.025 0.2 0.5 0.7 0.975 0.999 1-1e-10 1];
s.norminv = tryCall(@() norminv(s.p));
s.t = [-50 -5 -1.5 0 0.3 2 7 40]';
s.nu = [1 2 3 5.5 10 158 1e8];
s.tcdf = tryCall(@() tcdf(repmat(s.t, 1, length(s.nu)), repmat(s.nu, length(s.t), 1)));
s.fx = [0 0.1 1 2.5 10 100]';
s.fv1 = [1 2 5 2];
s.fv2 = [3 10 100 158];
s.fcdf = tryCall(@() fcdf(repmat(s.fx, 1, 4), repmat(s.fv1, 6, 1), repmat(s.fv2, 6, 1)));
s.cx = [0 0.01 0.5 2 5 20 80]';
s.cnu = [1 2 3 10 50];
s.chi2cdf = tryCall(@() chi2cdf(repmat(s.cx, 1, 5), repmat(s.cnu, 7, 1)));
s.zx = [-40 -8 -3 -1 0 0.5 2 6]';
s.normcdf = tryCall(@() normcdf(s.zx));
s.bx = [0 1e-6 0.1 0.5 0.9 0.999 1]';
s.ba = [0.5 1 2 10 80];
s.bb = [0.5 3 1 7 0.5];
s.betainc = tryCall(@() betainc(repmat(s.bx, 1, 5), repmat(s.ba, 7, 1), repmat(s.bb, 7, 1)));
s.gx = [0 0.01 1 3 10 50]';
s.ga = [0.5 1 2.5 10 30];
s.gammainc = tryCall(@() gammainc(repmat(s.gx, 1, 5), repmat(s.ga, 6, 1)));
ref.special = s;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% D. combineTransformOverlays on the session's corAnal (in memory only)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
if ~isempty(sessionDir)
  SLICE = 27;
  d = struct;
  d.group = 'Averages';
  d.slice = SLICE;
  d.defaultPrecision = mrGetPref('defaultPrecision');
  d.overlayCombineTransformPaths = mrGetPref('overlayCombineTransformPaths');
  % the analysis as installed for every run: the stored corAnal, with amp's clip narrowed and
  % amp and ph given co as alpha overlay (so that clip, clipAcrossOverlays and alphaClip matter)
  d.setup.ampClip = [5 200];
  d.setup.alphaOverlay = {'', 'co', 'co'};
  cd(sessionDir);
  v = newView;
  v = viewSet(v, 'curGroup', viewGet(v, 'groupNum', d.group));
  s = load(fullfile(sessionDir, d.group, 'corAnal', 'corAnal.mat'));
  base = s.corAnal;
  base.overlays(2).clip = d.setup.ampClip;
  for o = 1:3, base.overlays(o).alphaOverlay = d.setup.alphaOverlay{o}; end
  v = viewSet(v, 'newAnalysis', base);
  [v, defParams] = combineTransformOverlays(v, [], 'justGetParams=1', 'defaultParams=1');
  d.paramInfoNames = cellfun(@(c) c{1}, defParams.paramInfo, 'UniformOutput', false);
  d.defaultParams = rmfield(defParams, 'paramInfo');
  p0 = d.defaultParams;
  cfgs = {};
  cfgs{end+1} = cfg(p0, 1, 'combineFunction', 'coherenceToP', 'additionalArgs', '160', 'overlayList', 1);
  cfgs{end+1} = cfg(p0, 1, 'combineFunction', 'maskAwithB', 'additionalArgs', '@(x)x>0.3,0', 'overlayList', [3 1]);
  cfgs{end+1} = cfg(p0, 1, 'combineFunction', '@(x,y)x.*(y>0.3)', 'overlayList', [2 1]);
  cfgs{end+1} = cfg(p0, 1, 'combineFunction', 'max', 'combinationMode', 'Recursively apply to overlay pairs', 'overlayList', [1 2 3]);
  cfgs{end+1} = cfg(p0, 1, 'combineFunction', 'indexMax', 'nOutputOverlays', 2, 'overlayList', [1 3]);
  cfgs{end+1} = cfg(p0, 1, 'combineFunction', 'mean', 'inputOutputType', '4D Array', 'additionalArgs', '4', 'overlayList', [1 2]);
  cfgs{end+1} = cfg(p0, 1, 'combineFunction', 'PtoZ', 'combinationMode', 'Apply function to each overlay', 'clip', 1, 'overlayList', [1 3]);
  cfgs{end+1} = cfg(p0, 0, 'combineFunction', 'PtoZ', 'clip', 1, 'overlayList', 1);
  cfgs{end+1} = cfg(p0, 1, 'combineFunction', '@(x)x*2', 'inputOutputType', 'Scalar', 'overlayList', 1);
  cfgs{end+1} = cfg(p0, 0, 'combineFunction', 'hardThreshold', 'combinationMode', 'Apply function to each overlay', 'alphaClip', 1, 'additionalArgs', '@(x)x>pi', 'overlayList', [3 2]);
  cfgs{end+1} = cfg(p0, 1, 'combineFunction', 'weightedMeanStd', 'nOutputOverlays', 2, 'outputName', 'tuning', 'overlayList', [1 2 3]);
  cfgs{end+1} = cfg(p0, 1, 'combineFunction', 'fdrAdjustment', 'overlayList', 1);
  cfgs{end+1} = cfg(p0, 1, 'combineFunction', 'spatialSmooth', 'additionalArgs', '2', 'overlayList', 1);
  cfgs{end+1} = cfg(p0, 1, 'combineFunction', '@(x,y)x+y', 'additionalArrayArgs', '0.5', 'overlayList', 1);
  cfgs{end+1} = cfg(p0, 1, 'combineFunction', 'max', 'nOutputOverlays', 0, 'overlayList', 1);
  cfgs{end+1} = cfg(p0, 1, 'combineFunction', 'clusterComMax', 'nOutputOverlays', 3, 'additionalArgs', '@(x)x>0.5,10', 'overlayList', 1);
  cfgs{end+1} = cfg(p0, 1, 'combineFunction', 'plus', 'combinationMode', 'Recursively apply to overlay pairs', 'additionalArrayArgs', '1', 'overlayList', [1 2]);
  cfgs{end+1} = cfg(p0, 1, 'combineFunction', 'coherenceToP', 'additionalArgs', '160', 'clip', 1, 'overlayList', 1);
  d.runs = cell(size(cfgs));
  for k = 1:length(cfgs)
    disp(sprintf('(combine_check) run %i of %i: %s', k, length(cfgs), cfgs{k}.params.combineFunction));
    a = base;
    a.clipAcrossOverlays = cfgs{k}.clipAcrossOverlays;
    v = viewSet(v, 'newAnalysis', a);
    n0 = viewGet(v, 'numberofOverlays');
    r = cfgs{k};
    r.error = '';
    try
      v = combineTransformOverlays(v, cfgs{k}.params);
    catch err
      r.error = err.message;
    end
    n1 = viewGet(v, 'numberofOverlays');
    r.names = {}; r.clip = {}; r.range = {}; r.type = {}; r.function = {}; r.interrogator = {};
    r.slices = {}; r.nansum = []; r.nnan = []; r.inputOutputType = {};
    for o = n0+1:n1
      ov = viewGet(v, 'overlay', o);
      r.names{end+1} = ov.name;
      r.clip{end+1} = ov.clip;
      r.range{end+1} = ov.range;
      r.type{end+1} = ov.type;
      r.function{end+1} = ov.function;
      r.interrogator{end+1} = ov.interrogator;
      r.inputOutputType{end+1} = ov.params.inputOutputType;
      data = double(ov.data{1});
      r.slices{end+1} = data(:,:,SLICE);
      r.nansum(end+1) = sum(data(~isnan(data)));
      r.nnan(end+1) = nnz(isnan(data));
    end
    d.runs{k} = r;
  end
  deleteView(v);
  ref.driver = d;
end

cd(origDir);
outName = fullfile(thisDir, 'reference_combine.mat');
% plain save (v7): mrpytools cannot read HDF5/-v7.3 files
save(outName, 'ref', '-v7');
disp(sprintf('(combine_check) wrote %s', outName));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function c = cfg(p0, clipAcrossOverlays, varargin)
% a run: the default params with some fields changed, and the analysis' clipAcrossOverlays
c.params = p0;
for i = 1:2:length(varargin)
  c.params.(varargin{i}) = varargin{i+1};
end
c.clipAcrossOverlays = clipAcrossOverlays;

function r = tryCall(fn)
% one output, or the error message
r = struct('value', [], 'error', '');
try
  r.value = fn();
catch err
  r.error = err.message;
end

function r = tryCall2(fn, n)
% n outputs, or the error message
r = struct('error', '');
r.value = cell(1, n);
try
  [r.value{1:n}] = fn();
catch err
  r.error = err.message;
end

function p = expandHome(p)
if ~isempty(p) && p(1) == '~'
  p = fullfile(getenv('HOME'), p(2:end));
end
