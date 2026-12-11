function prffit_check(sessionDir, nTop, nLow)
% prffit_check.m
%
%   usage: prffit_check(sessionDir, [nTop], [nLow])
%  purpose: MATLAB side of the validation of mrpytools' port of pRFv2's fitting core
%           (src/mrpytools/analysis/prf/fit.py, models.py, hrf.py, optim.py). Writes
%           <this folder>/reference_prffit.mat for tests/test_prf_fit_reference.py.
%
%           pRFFit calls only, READ ONLY on the session: never pRF.m (it saves an analysis),
%           never 'saveStimImage' (it writes into the stimfile); nothing is written but the
%           reference. pRFv2 (gru/plugins/pRFv2) is put first on the path -- mrTools'
%           Plugin/pRF has a pRFFit.m of its own -- and which('pRFFit') is recorded.
%
%           pRFFit's subfunctions are reached through a probe: a copy of pRFFit.m in a
%           temporary folder (pRFFitProbe.m) with a dispatcher in front of it (its main function
%           renamed pRFFitMain) and recorder lines that note what the fit computes on the way --
%           fitParams after setFitParams with the normalised time series, the prefit's
%           correlations and best model, the optimizer's outputs (fminsearch's and
%           fminsearchbnd's fourth output added). The copy changes nothing else (the script
%           checks each edit); one voxel is also fitted with the original pRFFit and compared.
%
%           A. synthetic (deterministic; every input kept in the reference): getCanonicalHRF,
%              getGammaHRF, thisGamma and rmHrfTwogammas for several parameter sets; each model
%              file's setParams, getFitParams and getModelResponse (runs 1 and 2 of a two-run
%              concatInfo, a single and a double stimulus); scaleAndOffset; applyConcatFiltering
%              (detrend, highpass, projection, a length mismatch); getModelResidual end to end
%              on the synthetic stimulus; fminsearchbnd on test functions (every bound class);
%              lsqnonlin with pRFFit's options (no 'Algorithm': its default) on test problems,
%              recording output.algorithm, iterations, funcCount, exitflag, resnorm, and once in
%              pRFFit's own seven-argument form (the objective's extra arguments after the
%              options: R2023a+ also reads arguments 5 on as linear constraints); resample of
%              a timeseries object (pRFFit's resampling); corr and median. Every
%              fitTypeParams built here has saveStimImage = 0 and recomputeStimImage = 0.
%           B. the real voxels (READ ONLY): newView, groups Raw (scan 1) and Concatenation
%              (scan 1). Voxels: the nTop with the highest r2 of the pRFNext analysis
%              (Concatenation/pRFNextAnal/pRFNext.mat, another plugin's fit, used only to find
%              voxels with signal) and nLow with low r2 (closest to 0.1, 0.05, 0.02); fallback:
%              the first voxels of the brainRestrict ROI. Per scan, as pRF.m calls pRFFit: the
%              first call ('returnPrefit') -- the prefit grid, its model responses (size,
%              checksums, a few rows), the stimulus' checksums, concatInfo, paramsInfo -- then
%              each voxel: its raw time series (loadTSeries in double, as loadROITSeries gives
%              it), 'gaussian' fits with 'nelder-mead', 'nelder-mead-bnd' and
%              'levenberg-marquardt' (the last only with the Optimization Toolbox), the model
%              response for the fitted parameters ('getModelResponse'), the residual at the
%              prefit's start; tic/toc per fit. Raw scan 1 also: the seven rfTypes with
%              'nelder-mead' and a quick prefit on the first five voxels; models/pRF_DoG_CSS.m
%              called directly on its stimulus (MATLAB's pRFFit never runs that file: its
%              'gaussian-DoG-CSS' fits divNorm) for six parameter vectors, a complex output
%              kept as real and imaginary parts; the Concatenation:
%              'gaussian-hdr' (MATLAB is expected to stop: recorded) and 'gaussian-css' on two.
%           Estimated time: 12-15 minutes on one core (the two full prefits: ~0.5 and ~4 min;
%           the rfTypes ~4 min). mlrNumWorkers is kept from starting a pool (the global
%           mlrNoParallel, set back afterwards): the prefit's for loop computes what its parfor
%           would.
%
%           mrErrorDlg raises; questdlg, askuser and mrParamsDialog answer their defaults and are
%           noted; mrWarnDlg is noted: stand-ins in a temporary folder. Each case is in
%           try/catch with err.message and the stack. Part B starts (and ends) one disppercent
%           first, as mrLoadRet's calls would have: pRFFit.m's prefit loop calls disppercent(i/n)
%           without starting one (line 177), which stops in a fresh MATLAB session. The path,
%           ~/.mrDefaults.mat (put back as it was; deleted if the check made it), the figures,
%           the globals are restored at the end. Run it with mrLoadRet not running. ref.meta
%           (referenceMeta.m) records the MATLAB version, the mrTools commit, the date and the
%           arguments.
%
%   example (the 7T retinotopy session's folder):
%     addpath(genpath('~/proj/mrTools')); addpath(genpath('~/proj/mgl')); addpath ~/proj/mrPyTools/validation
%     prffit_check('<7T retinotopy session>')

if nargin < 1 || isempty(sessionDir)
  error(['(prffit_check) usage: prffit_check(sessionDir, [nTop], [nLow]), sessionDir the 7T ' ...
         'retinotopy session''s folder']);
end
if nargin < 2 || isempty(nTop), nTop = 10; end
if nargin < 3 || isempty(nLow), nLow = 3; end
tTotal = tic;
metaArgs = {sessionDir, nTop, nLow};
if isstring(sessionDir), sessionDir = char(sessionDir); end
sessionDir = expandHome(sessionDir);

thisDir = fileparts(mfilename('fullpath'));
origDir = pwd;
tmpDir = tempname;
mkdir(tmpDir);
oldFigs = findall(0, 'Type', 'figure');
prefsFile = mrDefaultsFilename;
prefsExisted = isfile(prefsFile);
prefsBytes = readBytesIfFile(prefsFile);
pathBefore = path;
global mlrNoParallel
noParallelBefore = mlrNoParallel;
cleanupObj = onCleanup(@() cleanUp(origDir, tmpDir, oldFigs, prefsFile, prefsExisted, ...
                                   prefsBytes, pathBefore, noParallelBefore)); %#ok<NASGU>

global MLR
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(prffit_check) Please quit mrLoadRet first (mrQuit), then run prffit_check again.');
end

% pRFv2 first on the path (mrTools' Plugin/pRF has its own pRFFit.m)
pRFv2Dir = locatePRFv2();
addpath(genpath(pRFv2Dir), '-begin');
rehash path
if ~strcmp(fileparts(which('pRFFit')), pRFv2Dir)
  error('(prffit_check) which(''pRFFit'') is %s, not pRFv2''s (%s)', which('pRFFit'), pRFv2Dir);
end

global gPrffitCheck
gPrffitCheck = struct('cur', struct, 'log', {{}}, 'warnings', {{}}, 'questions', {{}});

ref = struct;
ref.meta = referenceMeta(mfilename, metaArgs);
ref.matlabVersion = version;
ref.date = datestr(now);
ref.sessionDir = sessionDir;
ref.pRFv2Dir = pRFv2Dir;
ref.which = struct('pRFFit', which('pRFFit'), 'fminsearchbnd', which('fminsearchbnd'), ...
                   'pRF_gaussian', which('pRF_gaussian'), 'lsqnonlin', which('lsqnonlin'), ...
                   'fminsearch', which('fminsearch'), 'corr', which('corr'));
ref.optimToolbox = double(license('test', 'Optimization_Toolbox') && exist('lsqnonlin', 'file') == 2);
ref.statsToolbox = double(exist('corr', 'file') == 2);
ref.prefs = struct('verbose', mrGetPref('verbose'), 'defaultPrecision', mrGetPref('defaultPrecision'));

standInDir = fullfile(tmpDir, 'standins');
writeStandIns(standInDir);
probeInfo = writeProbe(tmpDir, pRFv2Dir);
ref.probe = probeInfo;
addpath(standInDir, '-begin');
addpath(tmpDir, '-begin');
rehash path
clear mrErrorDlg mrWarnDlg questdlg askuser mrParamsDialog pRFFitProbe prffitCheckRecord
fprintf('(prffit_check) stand-ins and the pRFFit probe in %s\n', tmpDir);
mlrNoParallel = 1;

rng(20261201, 'twister');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% A. synthetic
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
synth = synthStim();
ref.synth = synth;
ref.hrf = runPart(@() partHRF());
ref.models = runPart(@() partModels(synth));
ref.scaleAndOffset = runPart(@() partScaleAndOffset());
ref.filtering = runPart(@() partFiltering());
ref.residual = runPart(@() partResidual(synth));
ref.fminsearchbnd = runPart(@() partFminsearchbnd());
if ref.optimToolbox
  ref.lsqnonlin = runPart(@() partLsqnonlin(synth));
else
  ref.lsqnonlin = struct('error', 'Optimization Toolbox absent (license or lsqnonlin missing)');
  fprintf('(prffit_check) no Optimization Toolbox: the lsqnonlin parts are skipped\n');
end
ref.misc = runPart(@() partMisc());
fprintf('(prffit_check) part A done (%.1f s)\n', toc(tTotal));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% B. the real voxels (read only)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
ref.b = struct('error', '');
if ~isfile(fullfile(sessionDir, 'mrSession.mat'))
  ref.b.error = sprintf('no mrSession.mat in %s', sessionDir);
  fprintf('(prffit_check) part B skipped: %s\n', ref.b.error);
else
  try
    v = openSession(sessionDir);
    % newView's mlrPath may have re-ordered the path: pRFv2, the probe and the stand-ins first
    addpath(genpath(pRFv2Dir), '-begin');
    addpath(tmpDir, '-begin');
    addpath(standInDir, '-begin');
    rehash path
    if ~strcmp(fileparts(which('pRFFit')), pRFv2Dir) || ~strcmp(fileparts(which('mrErrorDlg')), standInDir)
      error('(prffit_check) the path changed under newView: which(''pRFFit'') = %s', which('pRFFit'));
    end
    % pRFFit's serial prefit loop calls disppercent(i/n) with no disppercent(-inf) before it
    % unless fitParams.verbose is 1 (pRFFit.m line 177): in a MATLAB session in which nothing
    % has started a disppercent yet, the global gDisppercent has no field verbose and that call
    % stops ('Unrecognized field name "verbose"': every case of part B in the run of
    % 2026-12-02). mrLoadRet's own calls start one long before pRF.m calls pRFFit; the check
    % starts one here, as they would.
    ref.b.disppercent = startDisppercent();
    [vox, how, r2sel] = chooseVoxels(v, sessionDir, nTop, nLow);
    ref.b.voxels = vox;
    ref.b.voxelChoice = how;
    ref.b.voxelPRFNextR2 = r2sel;
    algorithms = {'nelder-mead', 'nelder-mead-bnd'};
    if ref.optimToolbox, algorithms{end+1} = 'levenberg-marquardt'; end
    ref.b.algorithms = algorithms;
    ref.b.raw = runPart(@() partScan(v, 'Raw', 1, vox, algorithms, true));
    fprintf('(prffit_check) Raw scan 1 done (%.1f s)\n', toc(tTotal));
    nTypes = min(5, size(vox, 1));
    ref.b.rfTypes = runPart(@() partRfTypes(v, 'Raw', 1, vox(1:nTypes,:), ...
        {'gaussian', 'gaussian-hdr', 'gaussian-css', 'gaussian-diffs', 'gaussian-divs', ...
         'gaussian-DoG-CSS', 'divNorm'}));
    fprintf('(prffit_check) the rfTypes done (%.1f s)\n', toc(tTotal));
    ref.b.dogCss = runPart(@() partDoGCSS(v, 'Raw', 1));
    fprintf('(prffit_check) pRF_DoG_CSS.m on Raw scan 1 done (%.1f s)\n', toc(tTotal));
    ref.b.concat = runPart(@() partScan(v, 'Concatenation', 1, vox, algorithms, false));
    fprintf('(prffit_check) Concatenation scan 1 done (%.1f s)\n', toc(tTotal));
    ref.b.concatTypes = runPart(@() partRfTypes(v, 'Concatenation', 1, vox(1:min(2, size(vox,1)),:), ...
        {'gaussian-hdr', 'gaussian-css'}));
    ref.b.original = runPart(@() partOriginal(v, vox(1,:)));
    deleteView(v);
  catch err
    ref.b.error = err.message;
    ref.b.stack = stackText(err);
    fprintf('(prffit_check) part B failed: %s\n', err.message);
  end
end

ref.log = gPrffitCheck.log;
ref.warnings = gPrffitCheck.warnings;
ref.questions = gPrffitCheck.questions;
ref.totalTime = toc(tTotal);
saveFile = fullfile(thisDir, 'reference_prffit.mat');
save(saveFile, 'ref', '-v7');
fprintf('(prffit_check) wrote %s (%.1f min)\n', saveFile, ref.totalTime/60);


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% part A
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function s = startDisppercent
% one disppercent started and ended, as any mrLoadRet call before pRF.m would have done: the
% global gDisppercent then has the fields pRFFit.m's bare disppercent(i/n) reads (mrTools' and
% mgl's disppercent share that global; which one runs is recorded)
s = struct('which', which('disppercent'), 'error', '');
try
  disppercent(-inf, '(prffit_check) disppercent started');
  disppercent(inf);
catch err
  s.error = err.message;
end

function s = runPart(fn)
% one part in try/catch: what it recorded before an error is lost, the error is kept
try
  s = fn();
  if ~isfield(s, 'error'), s.error = ''; end
catch err
  s = struct('error', err.message, 'stack', stackText(err));
  fprintf('(prffit_check) %s failed: %s\n', func2str(fn), err.message);
end

function st = synthStim()
% a small two-run stimulus: a bar sweeping right, then up (and a blank), 21 x 13 pixels
[x, y] = ndgrid(-10:1:10, -6:1:6);
nFrames = 30;
t = (0:nFrames-1)*1.5 + 1/60;
im = zeros(21, 13, nFrames);
for k = 1:nFrames
  if k <= 14
    c = -10 + (k-1)*1.5;
    im(:,:,k) = abs(x - c) <= 1.5;
  elseif k <= 24
    c = -6 + (k-15)*1.3;
    im(:,:,k) = abs(y - c) <= 1.2;
  end
end
im2 = circshift(im, [0 0 3]);
st = struct;
st.x = x;
st.y = y;
st.t = t;
st.imDouble = im;
st.im2Double = im2;
st.imSingle = single(im);
st.im2Single = single(im2);

function s = partHRF()
s = struct;
base = struct('type', 'gamma', 'lengthInSeconds', 25, 'timelag', 1, 'tau', 0.6, 'exponent', 6, ...
              'offset', 0, 'diffOfGamma', 0, 'amplitudeRatio', 0.3, 'timelag2', 2, 'tau2', 1.2, ...
              'exponent2', 6, 'offset2', 0);
cases = {};
cases{end+1} = {base, 1.5};
cases{end+1} = {base, 1.4999695400001656};
cases{end+1} = {base, 0.1};
p = base; p.diffOfGamma = 1;
cases{end+1} = {p, 1.5};
p = base; p.exponent = 5.6;
cases{end+1} = {p, 1.5};
p = base; p.exponent = 4.4; p.timelag = 0.5; p.tau = 1.3;
cases{end+1} = {p, 1.5};
p = base; p.function = 'rmHrfTwoGammas'; p.params = [];
cases{end+1} = {p, 1.5};
p = base; p.function = 'rmHrfTwoGammas'; p.params = [5 5 10 7 0.3];
cases{end+1} = {p, 1.5};
p = base; p.function = 'rmHrfTwoGammas'; p.params = [5 5 0 0 0.3];
cases{end+1} = {p, 0.5};
s.cases = cell(1, numel(cases));
for i = 1:numel(cases)
  c = struct('params', cases{i}{1}, 'sampleRate', cases{i}{2}, 'time', [], 'hrf', [], 'error', '');
  try
    h = pRFFitProbe('getCanonicalHRF', cases{i}{1}, cases{i}{2});
    c.time = h.time;
    c.hrf = h.hrf;
  catch err
    c.error = err.message;
  end
  s.cases{i} = c;
end
s.gammaTime = 0:0.1:25;
s.gammaArgs = [0.5 2 0.1 1.2 4; 1 1 0 0.6 6; 2 0 0.5 1 1; 1 30 0 1 3];
s.gamma = zeros(size(s.gammaArgs, 1), numel(s.gammaTime));
for i = 1:size(s.gammaArgs, 1)
  a = num2cell(s.gammaArgs(i,:));
  s.gamma(i,:) = pRFFitProbe('thisGamma', s.gammaTime, a{:});
end
s.gammaHRF = pRFFitProbe('getGammaHRF', 0:1.5:25, setfield(base, 'diffOfGamma', 1)); %#ok<SFLD>

function fp = synthFitParams(synth, single_, rfType)
% fitParams as setFitParams leaves it for the synthetic two-run stimulus
if single_
  ims = {synth.imSingle, synth.im2Single};
else
  ims = {synth.imDouble, synth.im2Double};
end
fp = struct;
fp.stim = {struct('x', synth.x, 'y', synth.y, 't', synth.t, 'im', ims{1}), ...
           struct('x', synth.x, 'y', synth.y, 't', synth.t, 'im', ims{2})};
fp.rfType = rfType;
fp.stimX = synth.x;
fp.stimY = synth.y;
fp.stimT = synth.t;
fp.stimExtents = [min(synth.x(:)) min(synth.y(:)) max(synth.x(:)) max(synth.y(:))];
fp.stimWidth = fp.stimExtents(3) - fp.stimExtents(1);
fp.stimHeight = fp.stimExtents(4) - fp.stimExtents(2);
fp.timelag = 1; fp.tau = 0.6; fp.exponent = 6; fp.diffOfGamma = 0; fp.amplitudeRatio = 0.3;
fp.timelag2 = 2; fp.tau2 = 1.2; fp.exponent2 = 6;
fp.concatInfo = struct('n', 2, 'runTransition', [1 30; 31 60], 'isConcat', true, ...
                       'junkFrames', [1 2], 'totalJunkedFrames', [2 1]);
fp.framePeriod = 1.5;

function s = partModels(synth)
s = struct;
models = {'pRF_gaussian', 'gaussian', [1.5 -2 2.5]; ...
          'pRF_gaussianhdr', 'gaussian-hdr', [1.5 -2 2.5 1.2 0.8]; ...
          'pRF_css', 'gaussian-css', [1.5 -2 2.5 0.7]; ...
          'pRF_diffGaussian', 'gaussian-diffs', [1.5 -2 2.5 2 1 0.4]; ...
          'pRF_divGaussian', 'gaussian-divs', [1.5 -2 2.5 2 0.6]; ...
          'pRF_DoG_CSS', 'gaussian-DoG-CSS', [1.5 -2 2.5 4 1 -0.3 0.8]; ...
          'pRF_divNorm', 'divNorm', [1.5 -2 2.5 5 1 0.5 10 100]};
s.cases = cell(1, size(models, 1));
for m = 1:size(models, 1)
  c = struct('model', models{m,1}, 'rfType', models{m,2}, 'params', models{m,3}, 'error', '');
  try
    fp = synthFitParams(synth, false, models{m,2});
    sp = feval(models{m,1}, 'setParams', fp);
    c.setParams = keepFields(sp, {'paramNames', 'paramDescriptions', 'paramIncDec', 'paramMin', ...
                                  'paramMax', 'minParams', 'maxParams', 'initParams'});
    if strcmp(models{m,1}, 'pRF_gaussianhdr')
      fp2 = fp; fp2.diffOfGamma = 1;
      sp2 = feval(models{m,1}, 'setParams', fp2);
      c.setParamsDiffOfGamma = keepFields(sp2, {'paramNames', 'paramDescriptions', ...
          'paramIncDec', 'paramMin', 'paramMax', 'minParams', 'maxParams', 'initParams'});
    end
    p = feval(models{m,1}, 'getFitParams', fp, models{m,3});
    c.p = p;
    rfModel = pRFFitProbe('getRFModel', p, fp);
    c.rfModel = rfModel;
    hrf = pRFFitProbe('getCanonicalHRF', p.canonical, 1.5);
    c.hrf = hrf.hrf;
    variants = {'double', false, true; 'single', true, true; 'doubleNotConcat', false, false};
    for k = 1:size(variants, 1)
      fpk = synthFitParams(synth, variants{k,2}, models{m,2});
      fpk.concatInfo.isConcat = variants{k,3};
      out = struct;
      for i = 1:2
        r = feval(models{m,1}, 'getModelResponse', fpk, rfModel, hrf, p, i);
        out.(sprintf('run%i', i)) = double(r);
        out.(sprintf('class%i', i)) = class(r);
      end
      c.(variants{k,1}) = out;
    end
  catch err
    c.error = err.message;
    c.stack = stackText(err);
  end
  s.cases{m} = c;
end

function t = keepFields(s, names)
t = struct;
for i = 1:numel(names)
  if isfield(s, names{i})
    t.(names{i}) = s.(names{i});
  end
end

function s = partScaleAndOffset()
s = struct;
n = 50;
t = randn(n, 1);
m1 = 0.7*t + 0.3*randn(n, 1) + 2;
m2 = -0.5*t + 0.2*randn(n, 1);
m3 = m1; m3(5) = NaN;
m4 = m1; m4(7) = Inf;
m5 = 3*ones(n, 1);
s.tSeries = t;
s.models = [m1 m2 m3 m4 m5];
s.out = zeros(n, 5);
s.residual = zeros(n, 5);
for k = 1:5
  [mo, res] = pRFFitProbe('scaleAndOffset', s.models(:,k), t);
  s.out(:,k) = mo;
  s.residual(:,k) = res;
end

function s = partFiltering()
s = struct;
n1 = 40; n2 = 33;
s.tSeries1 = randn(1, n1) + linspace(0, 2, n1);
s.tSeries2 = randn(1, n2);
f1 = synthFilter(n1);
f2 = synthFilter(n2);
u = randn(1, n1); u = u/norm(u);
cis = {struct('n', 2, 'runTransition', [1 n1; n1+1 n1+n2]), ...
       struct('n', 2, 'filterType', 'Detrend and highpass', 'hipassfilter', {{f1, f2}}), ...
       struct('n', 2, 'filterType', 'highpass', 'hipassfilter', {{f1, f2}}), ...
       struct('n', 2, 'filterType', 'Detrend and highpass', 'hipassfilter', {{f2, f1}}), ...
       struct('n', 2, 'filterType', 'Detrend and highpass', 'hipassfilter', {{f1, f2}}, ...
              'projection', {{struct('sourceMeanVector', u), []}})};
s.filters = {f1, f2};
s.sourceMeanVector = u;
s.cases = cell(1, numel(cis));
for k = 1:numel(cis)
  c = struct('concatInfo', cis{k}, 'error', '');
  try
    c.out1 = pRFFitProbe('applyConcatFiltering', s.tSeries1, cis{k}, 1);
    c.out2 = pRFFitProbe('applyConcatFiltering', s.tSeries2, cis{k}, 2);
  catch err
    c.error = err.message;
  end
  s.cases{k} = c;
end

function f = synthFilter(n)
% a highpass-like filter, symmetric as eventRelatedHighpass makes them
freqs = (0:n-1)/n;
f = 1 - exp(-((freqs*10).^2));
f(n:-1:floor(n/2)+2) = f(2:ceil(n/2));
f(1) = 1;

function s = partResidual(synth)
s = struct;
fp0 = synthFitParams(synth, false, 'gaussian');
fp0 = rmfield(fp0, {'stimX', 'stimY', 'stimT', 'stimExtents', 'stimWidth', 'stimHeight'});
fp0.concatInfo = struct('n', 2, 'runTransition', [1 30; 31 60], 'isConcat', true, ...
                        'junkFrames', [0 0], 'totalJunkedFrames', [0 0]);
fp0.applyFiltering = 1;
fp0.optimDisplay = 'off';
fp0.dispFit = 0;
fp0.verbose = 0;
% a time series made from known parameters plus noise
truth = [2 -1.5 2];
fpT = fp0; fpT.algorithm = 'nelder-mead'; fpT.betaEachScan = 0;
fpT = pRFFitProbe('setFitParams', fpT);
[~, m] = pRFFitProbe('getModelResidual', truth, [], fpT, 1);
s.truth = truth;
s.tSeries = 3*m(:) + 0.1*randn(60, 1);
cases = {'nelder-mead', 0; 'nelder-mead', 1; 'levenberg-marquardt', 0; 'levenberg-marquardt', 1};
s.params = [truth; 0 0 4; -3 2 1.2];
s.cases = cell(1, size(cases, 1));
for k = 1:size(cases, 1)
  c = struct('algorithm', cases{k,1}, 'betaEachScan', cases{k,2}, 'error', '');
  try
    fp = fp0; fp.algorithm = cases{k,1}; fp.betaEachScan = cases{k,2};
    fp = pRFFitProbe('setFitParams', fp);
    c.minParams = fp.minParams; c.maxParams = fp.maxParams; c.initParams = fp.initParams;
    c.residual = cell(1, size(s.params, 1));
    c.modelResponse = cell(1, size(s.params, 1));
    c.r = cell(1, size(s.params, 1));
    for j = 1:size(s.params, 1)
      [res, mr, rfm, r] = pRFFitProbe('getModelResidual', s.params(j,:), s.tSeries, fp);
      c.residual{j} = res;
      c.modelResponse{j} = mr;
      c.r{j} = r;
      if j == 1, c.rfModel = rfm; end
    end
  catch err
    c.error = err.message;
    c.stack = stackText(err);
  end
  s.cases{k} = c;
end

function s = partFminsearchbnd()
s = struct;
rosen = @(x) 100*(x(2)-x(1)^2)^2 + (1-x(1))^2;
quad3 = @(x) sum((x - [3 -2 0.5]).^2);
defs = {'rosenLower', rosen, [3 3], [2 2], []; ...
        'rosenBoth', rosen, [-1.2 1], [-2 -2], [0.5 2]; ...
        'rosenUpper', rosen, [-1.2 1], [], [0.5 0.5]; ...
        'rosenFree', rosen, [-1.2 1], [], []; ...
        'quadMixed', quad3, [0 0 0], [-inf 1 -1], [inf inf 0]; ...
        'quadFixed', quad3, [0 1 0], [-1 1 -1], [1 1 1]; ...
        'quadAllFixed', quad3, [0 1 0], [0 1 0], [0 1 0]; ...
        'quadInfeasible', quad3, [5 -5 5], [-1 -1 -1], [1 1 1]};
s.cases = cell(1, size(defs, 1));
for k = 1:size(defs, 1)
  c = struct('kind', defs{k,1}, 'x0', defs{k,3}, 'LB', defs{k,4}, 'UB', defs{k,5}, 'error', '');
  try
    [x, fval, exitflag, output] = fminsearchbnd(defs{k,2}, defs{k,3}, defs{k,4}, defs{k,5}, ...
                                                optimset('MaxIter', inf, 'Display', 'off'));
    c.x = x; c.fval = fval; c.exitflag = exitflag;
    c.iterations = output.iterations; c.funcCount = output.funcCount;
    c.message = output.message;
  catch err
    c.error = err.message;
  end
  s.cases{k} = c;
end

function s = partLsqnonlin(synth)
s = struct;
opts = optimset('MaxIter', inf, 'Display', 'off');
t = linspace(0, 5, 40)';
yexp = 3*exp(-0.7*t) + 0.5 + 0.01*sin(7*t);
defs = {'expFree', @(p) p(1)*exp(-p(2)*t) + p(3) - yexp, [1 1 0], [], []; ...
        'expBounded', @(p) p(1)*exp(-p(2)*t) + p(3) - yexp, [1 0.2 0], [0 0 0], [10 0.5 1]; ...
        'rosenFree', @(p) [10*(p(2)-p(1)^2); 1-p(1)], [-1.2 1], [], []; ...
        'rosenBounded', @(p) [10*(p(2)-p(1)^2); 1-p(1)], [-1.2 1], [-2 -2], [0.5 2]};
s.cases = cell(1, size(defs, 1) + 2);
for k = 1:size(defs, 1)
  c = struct('kind', defs{k,1}, 'x0', defs{k,3}, 'lb', defs{k,4}, 'ub', defs{k,5}, 'error', '');
  try
    [x, resnorm, residual, exitflag, output] = lsqnonlin(defs{k,2}, defs{k,3}, defs{k,4}, ...
                                                         defs{k,5}, opts);
    c = lsqFields(c, x, resnorm, residual, exitflag, output);
  catch err
    c.error = err.message;
  end
  s.cases{k} = c;
end
% pRFFit's own calling form: seven arguments, the extra ones after the options passed on to the
% objective (lsqnonlin(@getModelResidual,init,min,max,optimParams,tSeries,fitParams)) -- since
% R2023a lsqnonlin also takes linear constraints in arguments 5 and on, so this records how
% this MATLAB reads the form (and the algorithm it runs then)
c = struct('kind', 'sevenArgs', 'x0', [1 0.2 0], 'lb', [0 0 0], 'ub', [10 5 5], 'error', '');
try
  [x, resnorm, residual, exitflag, output] = lsqnonlin(@prffitCheckExpResidual, c.x0, c.lb, ...
                                                       c.ub, opts, t, yexp);
  c = lsqFields(c, x, resnorm, residual, exitflag, output);
catch err
  c.error = err.message;
  c.stack = stackText(err);
end
s.cases{end-1} = c;
% a pRF fit of the synthetic double stimulus with pRFFit's objective (residual vector)
c = struct('kind', 'prfSynthetic', 'error', '');
try
  fp = synthFitParams(synth, false, 'gaussian');
  fp = rmfield(fp, {'stimX', 'stimY', 'stimT', 'stimExtents', 'stimWidth', 'stimHeight'});
  fp.concatInfo = struct('n', 2, 'runTransition', [1 30; 31 60], 'isConcat', true, ...
                         'junkFrames', [0 0], 'totalJunkedFrames', [0 0]);
  fp.applyFiltering = 1; fp.optimDisplay = 'off'; fp.dispFit = 0; fp.verbose = 0;
  fp.algorithm = 'levenberg-marquardt'; fp.betaEachScan = 0;
  fp = pRFFitProbe('setFitParams', fp);
  [~, m] = pRFFitProbe('getModelResidual', [2 -1.5 2], [], fp, 1);
  ts = 3*m(:) + 0.05*cos((1:60)'*0.37);
  c.tSeries = ts;
  c.x0 = [0 0 4];
  c.lb = fp.minParams;
  c.ub = fp.maxParams;
  [x, resnorm, residual, exitflag, output] = lsqnonlin(@(p) pRFFitProbe('getModelResidual', p, ts, fp), ...
                                                       c.x0, c.lb, c.ub, opts);
  c = lsqFields(c, x, resnorm, residual, exitflag, output);
catch err
  c.error = err.message;
  c.stack = stackText(err);
end
s.cases{end} = c;

function c = lsqFields(c, x, resnorm, residual, exitflag, output)
c.x = x;
c.resnorm = resnorm;
c.residual = residual;
c.exitflag = exitflag;
c.output = output;
c.algorithm = output.algorithm;
c.iterations = output.iterations;
c.funcCount = output.funcCount;
if isfield(output, 'firstorderopt'), c.firstorderopt = output.firstorderopt; end
c.message = output.message;

function r = prffitCheckExpResidual(p, t, y)
% the 'sevenArgs' case's objective: the extra arguments come after lsqnonlin's options
r = p(1)*exp(-p(2)*t) + p(3) - y;

function s = partMisc()
s = struct;
% pRFFit's resampling: resample(timeseries(data, time), newTime), linear interpolation
try
  ts = timeseries([1; 2; 4; 8; 16], [0.5; 1.5; 2.5; 3.5; 4.5]);
  r = resample(ts, 0:5);
  s.resampleData = squeeze(r.Data);
  s.resampleTime = r.Time;
  ts2 = timeseries([1 2 4 8 16], [0.5 1.5 2.5 3.5 4.5]);
  r2 = resample(ts2, (0:3)*1.5);
  s.resampleRowData = squeeze(r2.Data);
catch err
  s.resampleError = err.message;
end
% corr (Statistics Toolbox) as pRFFit uses it
try
  a = randn(30, 1); b = 0.4*a + randn(30, 1);
  s.corrA = a; s.corrB = b;
  s.corr = corr(a, b);
  s.corrConstant = corr(a, 3*ones(30, 1));
catch err
  s.corrError = err.message;
end
% median of an even count: MATLAB's meanof formula
s.medianInput = [0.1 0.3 0.7 0.2] * (1 + eps);
s.median = median(s.medianInput);
s.r2d = pRFFitProbe('r2d', [-7 -0.5 0 3 7 400*pi/180]);


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% part B
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function v = openSession(sessionDir)
% a view on the session, without a window (as scripts use mrTools)
cd(sessionDir);
clear global MLR
global MLR %#ok<NUSED>
v = newView;
if isempty(v), error('(prffit_check) could not open a view on %s', sessionDir); end

function [vox, how, r2sel] = chooseVoxels(v, sessionDir, nTop, nLow)
% the nTop voxels with the highest pRFNext r2 and nLow with low r2 (read only)
vox = []; how = ''; r2sel = [];
f = fullfile(sessionDir, 'Concatenation', 'pRFNextAnal', 'pRFNext.mat');
if isfile(f)
  S = load(f);
  names = fieldnames(S);
  a = S.(names{1});
  k = find(strcmp({a.overlays.name}, 'r2'), 1);
  r2 = a.overlays(k).data{1};
  r2v = r2(:);
  ok = find(isfinite(r2v));
  [~, order] = sort(r2v(ok), 'descend');
  top = ok(order(1:nTop));
  low = [];
  targets = [0.1 0.05 0.02 0.01 0.005];
  for i = 1:min(nLow, numel(targets))
    cand = setdiff(ok, [top; low]);
    [~, j] = min(abs(r2v(cand) - targets(i)));
    low(end+1, 1) = cand(j); %#ok<AGROW>
  end
  idx = [top; low];
  [x, y, z] = ind2sub(size(r2), idx);
  vox = [x y z];
  r2sel = r2v(idx);
  how = sprintf('pRFNext r2: top %i, low %i (%s)', nTop, numel(low), f);
else
  v = loadROI(v, 'brainRestrict');
  coords = getROICoordinates(v, 'brainRestrict', 1, viewGet(v, 'groupNum', 'Concatenation'));
  n = min(nTop + nLow, size(coords, 2));
  vox = coords(1:3, 1:n)';
  how = 'brainRestrict ROI (no pRFNext.mat)';
end

function s = scanInfo(v, scanNum)
s = struct;
s.nFrames = viewGet(v, 'nFrames', scanNum);
s.framePeriod = viewGet(v, 'framePeriod');
s.junkFrames = viewGet(v, 'junkFrames', scanNum);
s.totalJunkedFrames = viewGet(v, 'totalJunkedFrames', scanNum);
s.scanDims = viewGet(v, 'scanDims', scanNum);
s.concatInfoEmpty = isempty(viewGet(v, 'concatInfo', scanNum));

function params = defaultParams(v)
% pRFGUI's defaults (the dialog not shown: defaultParams=1), as pRF.m would get them
params = pRFGUI('v', v, 'groupNum', viewGet(v, 'curGroup'), 'defaultParams', 1, ...
                'scanList', viewGet(v, 'curScan'));
if ~isfield(params.pRFFit, 'stimImageDiffTolerance')
  params.pRFFit.stimImageDiffTolerance = 5;
end

function c = stimChecks(stim)
% the stimulus as checksums (the images are 14 MB a run: not kept)
c = struct;
c.n = numel(stim);
c.sz = zeros(numel(stim), 3);
c.sum = zeros(1, numel(stim));
c.weighted = zeros(1, numel(stim));
c.class = cell(1, numel(stim));
c.t = cell(1, numel(stim));
for i = 1:numel(stim)
  im = stim{i}.im;
  c.sz(i,:) = size(im);
  c.sum(i) = sum(double(im(:)));
  w = reshape(1:numel(im), size(im));
  c.weighted(i) = sum(double(im(:)) .* mod(w(:), 9973));
  c.class{i} = class(im);
  c.t{i} = stim{i}.t;
end

function s = partScan(v, groupName, scanNum, vox, algorithms, rawExtras)
global gPrffitCheck
s = struct('groupName', groupName, 'scanNum', scanNum, 'error', '');
v = viewSet(v, 'curGroup', viewGet(v, 'groupNum', groupName));
v = viewSet(v, 'curScan', scanNum);
s.info = scanInfo(v, scanNum);
params = defaultParams(v);
ftp = params.pRFFit;
ftp.verbose = 0;
ftp.algorithm = 'nelder-mead';
ftp.rfType = 'gaussian';
ftp.quickPrefit = 0;
ftp.saveStimImage = 0;            % (read only: never write the stim image into a stimfile)
ftp.recomputeStimImage = 0;
s.fitTypeParams = ftp;
% the first call, as pRF.m makes it
gPrffitCheck.cur = struct;
t0 = tic;
fit0 = pRFFitProbe('pRFFitMain', v, scanNum, [], [], [], 'fitTypeParams', ftp, 'returnPrefit', true);
s.prefitTime = toc(t0);
s.first = firstFields(fit0, gPrffitCheck.cur);
fprintf('(prffit_check) %s scan %i: prefit of %i models in %.1f s\n', groupName, scanNum, ...
        fit0.prefit.n, s.prefitTime);
framePeriod = viewGet(v, 'framePeriod');
junkFrames = viewGet(v, 'junkFrames', scanNum);
n = size(vox, 1);
s.voxels = cell(1, n);
for k = 1:n
  x = vox(k,1); y = vox(k,2); z = vox(k,3);
  c = struct('x', x, 'y', y, 'z', z, 'error', '');
  try
    t0 = tic;
    tSeries = squeeze(loadTSeries(v, scanNum, z, [], x, y, 'double'));
    c.loadTime = toc(t0);
    c.tSeriesRaw = tSeries(:);
    for a = 1:numel(algorithms)
      ftpa = ftp;
      ftpa.algorithm = algorithms{a};
      c.(fieldName(algorithms{a})) = fitCase(v, scanNum, x, y, z, k, n, tSeries, fit0, ftpa, ...
                                             framePeriod, junkFrames);
    end
    % the model response for the parameters nelder-mead found (as pRFPlot asks for it)
    nm = c.(fieldName('nelder-mead'));
    if isempty(nm.error) && isfield(nm, 'params') && ~isempty(nm.params)
      m = pRFFitProbe('pRFFitMain', v, scanNum, x, y, z, 'stim', fit0.stim, 'getModelResponse=1', ...
                      'params', nm.params, 'concatInfo', fit0.concatInfo, 'fitTypeParams', ftp, ...
                      'paramsInfo', fit0.paramsInfo, 'tSeries', tSeries, ...
                      'framePeriod', framePeriod, 'junkFrames', junkFrames);
      mr = struct;
      mr.params = nm.params;
      mr.modelResponse = m.modelResponse;
      mr.rfModelSize = size(m.rfModel);
      mr.rfModelSum = sum(m.rfModel(:));
      mr.rfModelMax = max(m.rfModel(:));
      mr.rfModelColumn = m.rfModel(:, round(size(m.rfModel, 2)/2));
      mr.canonicalTime = m.canonical.time;
      mr.canonicalHrf = m.canonical.hrf;
      mr.p = m.p;
      mr.tSeries = m.tSeries;
      c.modelResponse = mr;
    end
    % the residual at the prefit's start (nelder-mead: -corr with the scaled series; LM: the vector)
    if isfield(nm, 'fitParams') && isfield(nm, 'initAfterPrefit')
      fp = nm.fitParams;
      fp.stim = fit0.stim; fp.stimX = fit0.stimX; fp.stimY = fit0.stimY;
      fp.dispFit = 0;
      ts = nm.tSeries;
      scaled = (ts-mean(ts))/var(ts.^2);
      [res, mres, ~, r] = pRFFitProbe('getModelResidual', nm.initAfterPrefit, scaled, fp);
      c.initResidual = struct('params', nm.initAfterPrefit, 'residual', res, 'r', r, ...
                              'modelResponse', mres, 'scaledTSeries', scaled);
      fp.algorithm = 'levenberg-marquardt';
      [res, mres] = pRFFitProbe('getModelResidual', nm.initAfterPrefit, ts, fp);
      c.initResidualLM = struct('residual', res, 'modelResponse', mres);
    end
  catch err
    c.error = err.message;
    c.stack = stackText(err);
  end
  s.voxels{k} = c;
  fprintf('(prffit_check) %s scan %i voxel %i/%i [%i %i %i]\n', groupName, scanNum, k, n, x, y, z);
end
% the voxel display line (verbose) for the first voxel
if rawExtras && n > 0
  try
    x = vox(1,1); y = vox(1,2); z = vox(1,3);
    tSeries = squeeze(loadTSeries(v, scanNum, z, [], x, y, 'double'));
    ftpv = ftp; ftpv.verbose = 1;
    s.dispText = evalc(['pRFFitProbe(''pRFFitMain'', v, scanNum, x, y, z, ''stim'', fit0.stim, ' ...
        '''concatInfo'', fit0.concatInfo, ''prefit'', fit0.prefit, ''fitTypeParams'', ftpv, ' ...
        '''dispIndex'', 1, ''dispN'', n, ''tSeries'', tSeries, ''framePeriod'', framePeriod, ' ...
        '''junkFrames'', junkFrames, ''paramsInfo'', fit0.paramsInfo);']);
  catch err
    s.dispTextError = err.message;
  end
end

function name = fieldName(algorithm)
name = strrep(algorithm, '-', '_');

function f = firstFields(fit0, cur)
% what the first call (returnPrefit) gives: the prefit and the scan's context
f = struct;
f.stimChecks = stimChecks(fit0.stim);
f.stimX = fit0.stimX;
f.stimY = fit0.stimY;
f.stimT = fit0.stimT;
f.concatInfo = fit0.concatInfo;
f.nParams = fit0.nParams;
f.paramsInfo = fit0.paramsInfo;
pre = fit0.prefit;
f.prefit = struct('quickPrefit', pre.quickPrefit, 'n', pre.n, 'x', pre.x, 'y', pre.y, ...
                  'rfHalfWidth', pre.rfHalfWidth);
M = pre.modelResponse;
f.prefit.modelResponseSize = size(M);
f.prefit.modelResponseSum = sum(M(:));
f.prefit.modelResponseAbsSum = sum(abs(M(:)));
f.prefit.modelResponseRowSums = sum(M, 2);
f.prefit.modelResponseRowNorms = sqrt(sum(M.^2, 2));
f.prefit.modelResponseNaN = nnz(isnan(M));
rows = unique([1 2 1000 round(pre.n/2) pre.n]);
rows = rows(rows <= pre.n);
f.prefit.rows = rows;
f.prefit.modelResponseRows = M(rows, :);
if isfield(cur, 'fitParams')
  f.fitParams = cur.fitParams;
end
f.stimDeltaT = median(diff(fit0.stimT));

function c = fitCase(v, scanNum, x, y, z, k, n, tSeries, fit0, ftp, framePeriod, junkFrames)
% one voxel, one algorithm: pRF.m's per-voxel call (through the probe, which notes the steps)
global gPrffitCheck
c = struct('algorithm', ftp.algorithm, 'rfType', ftp.rfType, 'error', '');
gPrffitCheck.cur = struct;
try
  t0 = tic;
  fit = pRFFitProbe('pRFFitMain', v, scanNum, x, y, z, 'stim', fit0.stim, 'concatInfo', ...
                    fit0.concatInfo, 'prefit', fit0.prefit, 'fitTypeParams', ftp, 'dispIndex', k, ...
                    'dispN', n, 'tSeries', tSeries, 'framePeriod', framePeriod, 'junkFrames', ...
                    junkFrames, 'paramsInfo', fit0.paramsInfo);
  c.time = toc(t0);
  if isempty(fit)
    c.empty = 1;
  else
    c.empty = 0;
    names = {'params', 'r2', 'r', 'polarAngle', 'eccentricity', 'std', 'x', 'y', 'rfType'};
    for i = 1:numel(names)
      if isfield(fit, names{i}), c.(names{i}) = fit.(names{i}); end
    end
    c.fitFields = fieldnames(fit);
    if isfield(fit, 'canonicalModel')
      c.canonicalModel = fit.canonicalModel;
    end
  end
catch err
  c.error = err.message;
  c.stack = stackText(err);
end
cur = gPrffitCheck.cur;
if isfield(cur, 'fitParams'), c.fitParams = cur.fitParams; end
if isfield(cur, 'tSeries'), c.tSeries = cur.tSeries; end
if isfield(cur, 'prefitR')
  c.prefitR = cur.prefitR;
  c.maxr = cur.maxr;
  c.bestModel = cur.bestModel;
  rs = sort(cur.prefitR(~isnan(cur.prefitR)), 'descend');
  if numel(rs) > 1, c.secondR = rs(2); end
  if isfield(cur, 'fitParams')
    init = cur.fitParams.initParams;
    init(1) = fit0.prefit.x(cur.bestModel);
    init(2) = fit0.prefit.y(cur.bestModel);
    init(3) = fit0.prefit.rfHalfWidth(cur.bestModel);
    c.initAfterPrefit = init;
  end
end
if isfield(cur, 'optimParams')
  c.optim = struct('params', cur.optimParams, 'fval', cur.fval, 'exitflag', cur.exitflag, ...
                   'output', cur.output);
end

function s = partRfTypes(v, groupName, scanNum, vox, rfTypes)
% each rfType: its own first call (the prefit is the model's: quick, 196 points), then
% nelder-mead on the voxels
global gPrffitCheck
s = struct('groupName', groupName, 'scanNum', scanNum, 'rfTypes', {rfTypes}, 'error', '');
v = viewSet(v, 'curGroup', viewGet(v, 'groupNum', groupName));
v = viewSet(v, 'curScan', scanNum);
params = defaultParams(v);
framePeriod = viewGet(v, 'framePeriod');
junkFrames = viewGet(v, 'junkFrames', scanNum);
s.cases = cell(1, numel(rfTypes));
for t = 1:numel(rfTypes)
  c = struct('rfType', rfTypes{t}, 'error', '');
  try
    ftp = params.pRFFit;
    ftp.verbose = 0;
    ftp.algorithm = 'nelder-mead';
    ftp.rfType = rfTypes{t};
    ftp.quickPrefit = 1;
    ftp.saveStimImage = 0;        % (read only)
    ftp.recomputeStimImage = 0;
    c.fitTypeParams = ftp;
    gPrffitCheck.cur = struct;
    t0 = tic;
    fit0 = pRFFitProbe('pRFFitMain', v, scanNum, [], [], [], 'fitTypeParams', ftp, 'returnPrefit', true);
    c.prefitTime = toc(t0);
    c.first = firstFields(fit0, gPrffitCheck.cur);
    c.voxels = cell(1, size(vox, 1));
    for k = 1:size(vox, 1)
      x = vox(k,1); y = vox(k,2); z = vox(k,3);
      tSeries = squeeze(loadTSeries(v, scanNum, z, [], x, y, 'double'));
      ck = fitCase(v, scanNum, x, y, z, k, size(vox, 1), tSeries, fit0, ftp, framePeriod, junkFrames);
      ck.x = x; ck.y = y; ck.z = z;
      ck.tSeriesRaw = tSeries(:);
      c.voxels{k} = ck;
      fprintf('(prffit_check) %s scan %i %s voxel %i: %s (%.1f s)\n', groupName, scanNum, ...
              rfTypes{t}, k, ck.error, getfieldDefault(ck, 'time', NaN));
    end
  catch err
    c.error = err.message;
    c.stack = stackText(err);
    fprintf('(prffit_check) %s scan %i %s: %s\n', groupName, scanNum, rfTypes{t}, err.message);
  end
  s.cases{t} = c;
end

function x = getfieldDefault(s, name, default)
if isfield(s, name), x = s.(name); else, x = default; end

function s = partDoGCSS(v, groupName, scanNum)
% models/pRF_DoG_CSS.m called directly: MATLAB's pRFFit never runs it -- 'gaussian-DoG-CSS'
% dispatches to pRF_divNorm (prfModel's catch-all) -- so this records what the file itself
% computes (setParams, getFitParams, getModelResponse) on the session's stimulus of one Raw scan
% (one run: the file's runTransition(i,2) frame count is right there) for several parameter
% vectors. Where a drive is negative and the exponent no integer, power is complex: kept as real
% and imaginary parts. fitParams are setFitParams' of the scan's first call with rfType
% 'gaussian-DoG-CSS' and a quick prefit (pRFFit runs divNorm there: only its stimulus, concatInfo,
% stimulus extents and HRF fields are used here).
global gPrffitCheck
s = struct('groupName', groupName, 'scanNum', scanNum, 'error', '');
v = viewSet(v, 'curGroup', viewGet(v, 'groupNum', groupName));
v = viewSet(v, 'curScan', scanNum);
params = defaultParams(v);
ftp = params.pRFFit;
ftp.verbose = 0;
ftp.algorithm = 'nelder-mead';
ftp.rfType = 'gaussian-DoG-CSS';
ftp.quickPrefit = 1;
ftp.saveStimImage = 0;            % (read only)
ftp.recomputeStimImage = 0;
s.fitTypeParams = ftp;
s.which = which('pRF_DoG_CSS');
gPrffitCheck.cur = struct;
fit0 = pRFFitProbe('pRFFitMain', v, scanNum, [], [], [], 'fitTypeParams', ftp, 'returnPrefit', true);
s.dispatchedParamNames = fit0.paramsInfo.paramNames;     % (divNorm's: what pRFFit ran)
fp = gPrffitCheck.cur.fitParams;
fp.stim = fit0.stim;
fp.stimX = fit0.stimX;
fp.stimY = fit0.stimY;
s.stimChecks = stimChecks(fit0.stim);
s.concatInfo = fp.concatInfo;
s.stimExtents = fp.stimExtents;
s.stimDeltaT = median(diff(fp.stimT));
sp = pRF_DoG_CSS('setParams', fp);
s.setParams = keepFields(sp, {'paramNames', 'paramDescriptions', 'paramIncDec', 'paramMin', ...
                              'paramMax', 'minParams', 'maxParams', 'initParams'});
% MATLAB's power with mixed signs: complex (principal value) for a negative base and a
% non-integer exponent, real for an integer one
s.powerBase = [-2 -0.5 0 0.5 2];
z = power(s.powerBase, 0.7);
s.powerReal = real(z);
s.powerImag = imag(z);
z = power(s.powerBase, 3);
s.power3Real = real(z);
s.power3IsReal = double(isreal(z));
% x, y, centre width, surround width, centre amplitude, surround amplitude, exponent
s.params = [2 -1 1.5 4 1 0 0.7; ...       % no surround: the drive is never negative
            0 0 4 4 1 0 1; ...            % the prefit's form (initParams, x = y = 0)
            -3 2 2.5 6 1.2 -0.3 1; ...    % an integer exponent: real, also where the drive < 0
            -3 2 2.5 6 1.2 -0.3 2; ...
            2 -1 1.5 4 1 -0.1 0.8; ...    % a weak surround, a non-integer exponent: about
            5 3 1 3 1 -0.6 0.5];          % 40 % of the frames complex; a strong one: all
s.cases = cell(1, size(s.params, 1));
for k = 1:size(s.params, 1)
  c = struct('params', s.params(k,:), 'error', '');
  try
    p = pRF_DoG_CSS('getFitParams', fp, s.params(k,:));
    c.p = p;
    rfModel = pRFFitProbe('getRFModel', p, fp);
    c.rfModelSum = sum(rfModel(:));
    hrf = pRFFitProbe('getCanonicalHRF', p.canonical, s.stimDeltaT);
    c.hrf = hrf.hrf;
    r = pRF_DoG_CSS('getModelResponse', fp, rfModel, hrf, p, 1);
    c.real = real(double(r));
    c.imag = imag(double(r));
    c.isreal = double(isreal(r));
    c.nComplex = nnz(imag(r) ~= 0);
    c.class = class(r);
  catch err
    c.error = err.message;
    c.stack = stackText(err);
  end
  s.cases{k} = c;
  fprintf('(prffit_check) pRF_DoG_CSS case %i: %s\n', k, c.error);
end

function s = partOriginal(v, vox)
% the probe against the original pRFFit: one voxel of Raw scan 1, nelder-mead
s = struct('error', '');
v = viewSet(v, 'curGroup', viewGet(v, 'groupNum', 'Raw'));
v = viewSet(v, 'curScan', 1);
params = defaultParams(v);
ftp = params.pRFFit;
ftp.verbose = 0; ftp.algorithm = 'nelder-mead'; ftp.rfType = 'gaussian'; ftp.quickPrefit = 1;
ftp.saveStimImage = 0; ftp.recomputeStimImage = 0;   % (read only)
x = vox(1); y = vox(2); z = vox(3);
fa = pRFFit(v, 1, [], [], [], 'fitTypeParams', ftp, 'returnPrefit', true);
fb = pRFFitProbe('pRFFitMain', v, 1, [], [], [], 'fitTypeParams', ftp, 'returnPrefit', true);
s.prefitEqual = double(isequaln(fa.prefit.modelResponse, fb.prefit.modelResponse));
tSeries = squeeze(loadTSeries(v, 1, z, [], x, y, 'double'));
args = {'stim', fa.stim, 'concatInfo', fa.concatInfo, 'prefit', fa.prefit, 'fitTypeParams', ftp, ...
        'tSeries', tSeries, 'framePeriod', viewGet(v, 'framePeriod'), 'junkFrames', ...
        viewGet(v, 'junkFrames', 1), 'paramsInfo', fa.paramsInfo};
ga = pRFFit(v, 1, x, y, z, args{:});
gb = pRFFitProbe('pRFFitMain', v, 1, x, y, z, args{:});
s.fitEqual = double(isequaln(ga.params, gb.params) && isequaln(ga.r2, gb.r2));
s.params = ga.params;
s.r2 = ga.r2;


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the probe and the stand-ins
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function d = locatePRFv2()
d = '';
w = which('pRFv2Plugin');
if ~isempty(w), d = fileparts(w); end
if isempty(d)
  cand = fullfile(getenv('HOME'), 'proj', 'gru', 'plugins', 'pRFv2');
  if isfolder(cand), d = cand; end
end
if isempty(d)
  error('(prffit_check) pRFv2 not found: addpath ~/proj/gru/plugins/pRFv2 (or genpath of gru)');
end

function info = writeProbe(tmpDir, pRFv2Dir)
% pRFFitProbe.m: pRFFit.m with a dispatcher in front and recorder lines (each edit checked)
src = fileread(fullfile(pRFv2Dir, 'pRFFit.m'));
info = struct('source', fullfile(pRFv2Dir, 'pRFFit.m'), 'sourceLength', numel(src));
edits = {
  'function fit = pRFFit(varargin)', 'function fit = pRFFitMain(varargin)'
  ['% set up the fit routine params' newline 'fitParams = setFitParams(fitParams);' newline], ...
     ['% set up the fit routine params' newline 'fitParams = setFitParams(fitParams);' newline ...
      'prffitCheckRecord(''setFitParams'', fitParams, tSeries);' newline]
  ['[maxr bestModel] = max(r);' newline], ...
     ['[maxr bestModel] = max(r);' newline 'prffitCheckRecord(''prefit'', r, maxr, bestModel);' newline]
  '[params fval exitflag] = fminsearch(@getModelResidual,fitParams.initParams,fitParams.optimParams,(tSeries-mean(tSeries))/var(tSeries.^2),fitParams);', ...
     ['[params fval exitflag output] = fminsearch(@getModelResidual,fitParams.initParams,fitParams.optimParams,(tSeries-mean(tSeries))/var(tSeries.^2),fitParams);' newline ...
      'prffitCheckRecord(''optim'', params, fval, exitflag, output);']
  '[params fval exitflag] = fminsearchbnd(@getModelResidual, fitParams.initParams, fitParams.minParams, fitParams.maxParams, fitParams.optimParams, (tSeries-mean(tSeries))/var(tSeries.^2), fitParams);', ...
     ['[params fval exitflag output] = fminsearchbnd(@getModelResidual, fitParams.initParams, fitParams.minParams, fitParams.maxParams, fitParams.optimParams, (tSeries-mean(tSeries))/var(tSeries.^2), fitParams);' newline ...
      'prffitCheckRecord(''optim'', params, fval, exitflag, output);']
  '[params resnorm residual exitflag output lambda jacobian] = lsqnonlin(@getModelResidual,fitParams.initParams,fitParams.minParams,fitParams.maxParams,fitParams.optimParams,tSeries,fitParams);', ...
     ['[params resnorm residual exitflag output lambda jacobian] = lsqnonlin(@getModelResidual,fitParams.initParams,fitParams.minParams,fitParams.maxParams,fitParams.optimParams,tSeries,fitParams);' newline ...
      'prffitCheckRecord(''optim'', params, resnorm, exitflag, output);']
  };
for i = 1:size(edits, 1)
  nFound = numel(strfind(src, edits{i,1}));
  if nFound ~= 1
    error('(prffit_check) pRFFit.m is not the version this script was written for: "%s" found %i times', ...
          edits{i,1}, nFound);
  end
  src = strrep(src, edits{i,1}, edits{i,2});
end
dispatcher = {
  'function varargout = pRFFitProbe(cmd, varargin)'
  '% prffit_check''s probe: pRFv2''s pRFFit.m with this dispatcher in front (its main function'
  '% renamed pRFFitMain) and recorder lines (prffitCheckRecord)'
  'switch cmd'
  '  case ''pRFFitMain'', [varargout{1:nargout}] = pRFFitMain(varargin{:});'
  '  case ''getModelResidual'', [varargout{1:nargout}] = getModelResidual(varargin{:});'
  '  case ''setFitParams'', varargout{1} = setFitParams(varargin{:});'
  '  case ''scaleAndOffset'', [varargout{1:nargout}] = scaleAndOffset(varargin{:});'
  '  case ''getFitParams'', varargout{1} = getFitParams(varargin{:});'
  '  case ''getCanonicalHRF'', varargout{1} = getCanonicalHRF(varargin{:});'
  '  case ''getGammaHRF'', varargout{1} = getGammaHRF(varargin{:});'
  '  case ''thisGamma'', varargout{1} = thisGamma(varargin{:});'
  '  case ''rmHrfTwogammas'', varargout{1} = rmHrfTwogammas(varargin{:});'
  '  case ''applyConcatFiltering'', varargout{1} = applyConcatFiltering(varargin{:});'
  '  case ''getRFModel'', varargout{1} = getRFModel(varargin{:});'
  '  case ''r2d'', varargout{1} = r2d(varargin{:});'
  '  otherwise, error(''prffit_check:probe'', ''unknown probe command %s'', cmd);'
  'end'
  ''};
writeText(fullfile(tmpDir, 'pRFFitProbe.m'), [strjoin(dispatcher', newline) newline src]);
writeLines(fullfile(tmpDir, 'prffitCheckRecord.m'), {
  'function prffitCheckRecord(what, varargin)'
  '% prffit_check''s recorder (called from the pRFFit probe)'
  'global gPrffitCheck'
  'switch what'
  '  case ''setFitParams'''
  '    fp = varargin{1};'
  '    drop = intersect(fieldnames(fp), {''stim'', ''prefit'', ''stimX'', ''stimY''});'
  '    fp = rmfield(fp, drop);'
  '    gPrffitCheck.cur.fitParams = fp;'
  '    gPrffitCheck.cur.tSeries = varargin{2};'
  '  case ''prefit'''
  '    gPrffitCheck.cur.prefitR = varargin{1};'
  '    gPrffitCheck.cur.maxr = varargin{2};'
  '    gPrffitCheck.cur.bestModel = varargin{3};'
  '  case ''optim'''
  '    gPrffitCheck.cur.optimParams = varargin{1};'
  '    gPrffitCheck.cur.fval = varargin{2};'
  '    gPrffitCheck.cur.exitflag = varargin{3};'
  '    gPrffitCheck.cur.output = varargin{4};'
  'end'});
info.edits = size(edits, 1);

function writeStandIns(d)
mkdir(d);
writeLines(fullfile(d, 'mrErrorDlg.m'), {
  'function mrErrorDlg(errstr, varargin)'
  '% prffit_check''s stand-in: an error the case''s try/catch records (mrTools'' own stops'
  '% in the debugger when the verbose preference is ''No'')'
  'error(''prffit_check:mrErrorDlg'', ''%s'', errstr);'});
writeLines(fullfile(d, 'mrWarnDlg.m'), {
  'function mrWarnDlg(warnstr, varargin)'
  '% prffit_check''s stand-in: notes the warning'
  'global gPrffitCheck'
  'gPrffitCheck.warnings{end+1} = warnstr;'
  'gPrffitCheck.log{end+1} = [''warn: '' warnstr];'
  'fprintf(''(prffit_check) mrWarnDlg: %s\n'', warnstr);'});
writeLines(fullfile(d, 'questdlg.m'), {
  'function answer = questdlg(question, title, varargin)'
  '% prffit_check''s stand-in: notes the question, answers the default button'
  'global gPrffitCheck'
  'if nargin < 2, title = ''''; end'
  'if iscell(question), text = strjoin(question, char(10)); else, text = question; end'
  'default = ''Yes'';'
  'if numel(varargin) >= 1, default = varargin{end}; end'
  'gPrffitCheck.questions{end+1} = struct(''text'', text, ''title'', title, ''default'', default);'
  'answer = default;'});
writeLines(fullfile(d, 'askuser.m'), {
  'function r = askuser(question, toall, useDialog)'
  '% prffit_check''s stand-in: notes the question, answers yes (askuser''s default is to ask)'
  'global gPrffitCheck'
  'gPrffitCheck.questions{end+1} = struct(''text'', question, ''title'', ''askuser'', ''default'', ''y'');'
  'r = 1;'});
writeLines(fullfile(d, 'mrParamsDialog.m'), {
  'function [params, paramsInfo] = mrParamsDialog(paramsInfo, titleString, varargin)'
  '% prffit_check''s stand-in: the defaults, as OK pressed at once; noted'
  'global gPrffitCheck'
  'if nargin < 2, titleString = ''''; end'
  'gPrffitCheck.questions{end+1} = struct(''text'', titleString, ''title'', ''mrParamsDialog'', ''default'', ''OK'');'
  'params = mrParamsDefault(paramsInfo);'});

function writeLines(f, lines)
fid = fopen(f, 'w');
if fid == -1
  error('(prffit_check) could not write %s', f);
end
for i = 1:numel(lines)
  fprintf(fid, '%s\n', lines{i});
end
fclose(fid);

function writeText(f, text)
fid = fopen(f, 'w');
if fid == -1
  error('(prffit_check) could not write %s', f);
end
fwrite(fid, text, 'char');
fclose(fid);

function t = stackText(err)
t = '';
for i = 1:numel(err.stack)
  t = sprintf('%s%s:%d (%s)\n', t, err.stack(i).file, err.stack(i).line, err.stack(i).name);
end


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% clean-up
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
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
% ~/.mrDefaults.mat as it was before the script: the bytes it had, or no file when there was
% none before (one the check made is deleted)
if ~prefsExisted
  if isfile(prefsFile)
    delete(prefsFile);
    disp(sprintf('(prffit_check) Deleted %s, which mrTools made during the check', prefsFile));
  end
  return
end
if ~isequal(readBytesIfFile(prefsFile), prefsBytes)
  fid = fopen(prefsFile, 'w');
  if fid == -1
    warning('(prffit_check) Could not restore %s', prefsFile);
    return
  end
  fwrite(fid, prefsBytes, 'uint8');
  fclose(fid);
  disp(sprintf('(prffit_check) Restored %s as it was before', prefsFile));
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

function cleanUp(origDir, tmpDir, oldFigs, prefsFile, prefsExisted, prefsBytes, pathBefore, ...
                 noParallelBefore)
global mlrNoParallel
try
  cd(origDir);
catch
end
closeNewFigures(oldFigs);
path(pathBefore);
clear mrErrorDlg mrWarnDlg questdlg askuser mrParamsDialog pRFFitProbe prffitCheckRecord
restorePrefs(prefsFile, prefsExisted, prefsBytes);
mlrNoParallel = noParallelBefore;
clear global mrDEFAULTS
clear global gPrffitCheck
clear global gpRFFitStimImage gpRFFitTypeParams
clear global MLR
if exist(tmpDir, 'dir')
  rmdir(tmpDir, 's');
end

function p = expandHome(p)
if ~isempty(p) && p(1) == '~'
  p = fullfile(getenv('HOME'), p(2:end));
end
