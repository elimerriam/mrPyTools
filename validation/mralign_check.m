function mralign_check(surfRelaxVolume, sourceFile, fineNIter, outFile)
% mralign_check.m
%
%   usage: mralign_check(surfRelaxVolume, sourceFile, [fineNIter], [outFile])
%  purpose: MATLAB side of the validation of mrpytools' port of mrAlign's computations
%           (src/mrpytools/align/numerics.py, align/compute.py, mlab.fminsearch,
%           analysis/registration.py est_motion3's mask). Writes
%           <this folder>/reference_mralign.mat for tests/test_align_reference.py
%           (<this folder>/<outFile> when a fourth argument names another file: below):
%           A. synthetic and deterministic (rng(20261130,'twister'); every input is kept in the
%              reference, so that Python reads the very same arrays):
%              A1 fminsearch -- Rosenbrock from [-1.2 1] (and with MaxIter 10, MaxFunEvals 20, as
%                 a column), a quadratic from zeros, a matrix x0, ties, and the convergence
%                 test's 10*eps terms (all values tied near 1e6 with TolX = TolFun = 0; a bowl
%                 with TolX 1, TolFun 0); x, fval, exitflag, iterations, funcCount, message;
%                 the 'iter' display (evalc);
%              A2 errGaussRob at four parameter sets (one with a negative variance: complex);
%              A3 intensityContrastCorrection of a synthetic head (no crop, a crop, a crop to
%                 clamp, 4-D), with each step recomputed as the function does (a literal copy
%                 of it and of its subfunction estFilIntGrad, below): Int, Noise, sigma2, the
%                 histogram, pinit, fminsearch's fit, mu, sigma2;
%              A4 mrReduceVolume (a column voxel size; a row one, which fails), convXYZsep
%                 'repeat' 'same' and 'valid';
%              A5 interpVolume (identity, a shift, a rotation with scaling, badval);
%              A6 estMotion3 with and without its mask argument, robust and least squares,
%                 rigid and affine, a crop, the phase flag (M and the weights);
%              A7 imageMosaic, hist2, mutualInformation, clipRange (a literal copy of
%                 mrAlignGUI.m's subfunction, below), getGuiXform for six field strings -- each
%                 group in a try/catch of its own.
%           B. the real pair, READ ONLY: the destination is the FreeSurfer surfRelax canonical
%              of the example session's subject, the source the session's 0.7 mm anatomy.
%              mrAlignGUI is opened (made invisible; it shows up at the first load all the same,
%              refreshAlignDisplay calls figure() -- harmless) for computeAlignment's handles; the
%              volumes are loaded in double (the defaultPrecision preference pinned to 'double'
%              for part B and set back after it) by the GUI's own callbacks
%              (loadVolMenuItem_Callback and loadInplaneMenuItem_Callback, the file dialog
%              answered by a stand-in), the alignment initialised from the qforms
%              (initializeFromQformMenuItem_Callback), displayAlignmentSteps 0. Then
%              computeAlignment('coarse'), computeAlignment('fine') with NIter = fineNIter
%              (default 20: MATLAB's 200 would take hours; the question 'Maximum number of
%              iterations' is answered with its default, No, which keeps the alignment), and
%              checkAlignment(1). estMotion3 is shadowed by a recorder (it calls a renamed copy of
%              the original; which('estMotion3') is recorded, so that the tests can tell whether
%              the shadowing worked) noting every call's M and inputs -- the coarse run's first
%              inputs whole, the fine run's first as three slices --, and a copy of
%              intensityContrastCorrection notes every call's histogram, start and fit (one line
%              added after its fminsearch; the tests rerun the port with these fits). Nothing is
%              saved but the reference.
%           mrErrorDlg raises (mrTools' own stops in the debugger when the verbose preference is
%           'No'); questdlg answers its default button and mrWarnDlg, mrMsgBox, mrWaitBar,
%           mrCloseDlg note their texts: stand-ins in a temporary folder, on the path for the
%           whole script. Each case is in try/catch and records err.message and the stack: one
%           failure does not lose a part. The path, ~/.mrDefaults.mat (put back as it was;
%           deleted if the check made it) and the figures are restored at the end; the
%           preferences in memory (global mrDEFAULTS) cleared. Run it with mrLoadRet and mrAlign
%           not running. ref.meta (referenceMeta.m) records the MATLAB version, the mrTools
%           commit, the date and the arguments for validation/reference_manifest.json.
%
%   example (the example subject's surfRelax volume <subject>_mprage_pp.img, and the example
%   session's 0.7 mm anatomy; '' and '' run part A alone):
%     addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
%     mralign_check('<example subject's surfRelax>/<subject>_mprage_pp.img', ...
%                   '<example session>/Anatomy/anat01_mr_0050.nii')
%
%   A second reference, with the same parts on another pair (suite 'mralignvoxels',
%   tests/test_align_voxels_reference.py): a synthetic pair whose SOURCE VOXELS ARE NOT CUBES and
%   whose true alignment is known, written by `python tools/mralign_voxels_pair.py
%   /tmp/mrpy_align_voxels` (in the venv, a new folder). It shows what MATLAB's computeAlignment
%   makes of such a source: estMotion3 gets no voxel size, so its rigid-body motion is a rotation
%   of voxel coordinates. The fourth argument names the file, so that reference_mralign.mat (the
%   real pair's) is not replaced; NIter 200 as in mrAlign (the pair is small: a minute):
%     mralign_check('/tmp/mrpy_align_voxels/destination.nii', ...
%                   '/tmp/mrpy_align_voxels/source.nii', 200, 'reference_mralignvoxels.mat')

if nargin < 2
  error(['(mralign_check) usage: mralign_check(surfRelaxVolume, sourceFile, [fineNIter], ' ...
         '[outFile]) -- the example subject''s surfRelax volume (<subject>_mprage_pp.img) and ' ...
         'the example session''s Anatomy/anat01_mr_0050.nii; '''' and '''' run part A alone']);
end
if nargin < 3 || isempty(fineNIter)
  fineNIter = 20;
end
metaArgs = {surfRelaxVolume, sourceFile, fineNIter};
if nargin < 4 || isempty(outFile)
  outFile = 'reference_mralign.mat';
else
  metaArgs{end+1} = outFile;
end
if isempty(regexp(outFile, '^reference_\w+\.mat$', 'once'))
  error('(mralign_check) outFile must be a file name like reference_<suite>.mat, not %s', outFile);
end
surfRelaxVolume = expandHome(surfRelaxVolume);
sourceFile = expandHome(sourceFile);

thisDir = fileparts(mfilename('fullpath'));
origDir = pwd;
tmpDir = tempname;
mkdir(tmpDir);
oldFigs = findall(0, 'Type', 'figure');
prefsFile = mrDefaultsFilename;
prefsExisted = isfile(prefsFile);
prefsBytes = readBytesIfFile(prefsFile);
pathBefore = path;
cleanupObj = onCleanup(@() cleanUp(origDir, tmpDir, oldFigs, prefsFile, prefsExisted, ...
                                   prefsBytes, pathBefore));

global ALIGN
if ~isempty(findall(0, 'Type', 'figure', '-regexp', 'Name', '^mrAlign'))
  error('(mralign_check) Please close mrAlign first, then run mralign_check again.');
end

global gMrAlignCheck
gMrAlignCheck = newRecorder();

ref = struct;
ref.meta = referenceMeta(mfilename, metaArgs);
ref.matlabVersion = version;
ref.date = datestr(now);
ref.prefs = struct('verbose', mrGetPref('verbose'), 'defaultPrecision', mrGetPref('defaultPrecision'));

standInDir = fullfile(tmpDir, 'standins');
writeStandIns(standInDir);
addpath(standInDir);
rehash path
clear mrErrorDlg mrWarnDlg mrMsgBox mrWaitBar mrCloseDlg questdlg mlrGetPathStrDialog
fprintf('(mralign_check) dialogs, message boxes and mrErrorDlg are stand-ins during this script (%s)\n', ...
        standInDir);

rng(20261130, 'twister');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% A. synthetic
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
ref.fminsearch = runPart(@partFminsearch);
ref.errGaussRob = runPart(@partErrGaussRob);
ref.icc = runPart(@partICC);
ref.reduce = runPart(@partReduce);
ref.interp = runPart(@partInterp);
ref.estMotion = runPart(@partEstMotion);
ref.misc = runPart(@partMisc);
fprintf('(mralign_check) part A done\n');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% B. the real pair (read only)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
ref.b = partReal(surfRelaxVolume, sourceFile, fineNIter, tmpDir);

ref.recorderLog = gMrAlignCheck.log;
saveFile = fullfile(thisDir, outFile);
save(saveFile, 'ref', '-v7');
fprintf('(mralign_check) wrote %s\n', saveFile);


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% part A
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function s = runPart(fn)
% one part in try/catch: what it recorded before an error is lost, the error is kept
try
  s = fn();
  if ~isfield(s, 'error'), s.error = ''; end
catch err
  s = struct('error', err.message, 'stack', stackText(err));
  fprintf('(mralign_check) %s failed: %s\n', func2str(fn), err.message);
end

function s = partFminsearch
s = struct;
rosen = @(x) 100*(x(2)-x(1)^2)^2 + (1-x(1))^2;
quad3 = @(x) sum((x - [3 -2 0.5]).^2);
mat2 = @(x) sum(sum((x - [1 2; 3 4]).^2)) + x(1,2)*x(2,1);
ties = @(x) double(x(1) > 1.02) + 1;
% the convergence test's 10*eps terms (tests/test_align_numerics.py derives both runs): all
% values tie at 1 near 1e6 with TolX = TolFun = 0 (the width decides: 10*eps(max(v(:,1)))),
% and a bowl with TolX 1, TolFun 0 (the values' spread decides: 10*eps(fv(1))); the squares as
% products, so that MATLAB's power and numpy's cannot differ
ties1e6 = @(x) 1 + 1e-20*((x(1)-1e6)*(x(1)-1e6));
tolfun = @(x) 1 + (x(1)-1)*(x(1)-1);
s.cases = {fmCase('rosenbrock', rosen, [-1.2 1], [], []), ...
           fmCase('rosenbrock', rosen, [-1.2 1], 10, []), ...
           fmCase('rosenbrock', rosen, [-1.2 1], [], 20), ...
           fmCase('rosenbrock', rosen, [-1.2; 1], [], []), ...
           fmCase('quad3', quad3, [0 0 0], [], []), ...
           fmCase('mat2', mat2, [0.5 0; -1 2], [], []), ...
           fmCase('ties', ties, [1 1], 3, []), ...
           fmCase('ties1e6', ties1e6, 1e6+3, [], [], 0, 0), ...
           fmCase('tolfun', tolfun, 3, [], [], 1, 0)};
try
  s.iterText = evalc('fminsearch(rosen, [-1.2 1], optimset(''Display'', ''iter''));');
catch err
  s.iterText = '';
  s.iterError = err.message;
end

function c = fmCase(kind, fun, x0, maxIter, maxFunEvals, tolX, tolFun)
if nargin < 6, tolX = []; end
if nargin < 7, tolFun = []; end
c = struct('kind', kind, 'x0', x0, 'maxIter', maxIter, 'maxFunEvals', maxFunEvals, ...
           'tolX', tolX, 'tolFun', tolFun, 'x', [], 'fval', [], 'exitflag', [], ...
           'iterations', [], 'funcCount', [], 'message', '', 'error', '');
args = {};
if ~isempty(maxIter), args = [args {'MaxIter', maxIter}]; end
if ~isempty(maxFunEvals), args = [args {'MaxFunEvals', maxFunEvals}]; end
if ~isempty(tolX), args = [args {'TolX', tolX}]; end
if ~isempty(tolFun), args = [args {'TolFun', tolFun}]; end
if isempty(args)
  opts = [];
else
  opts = optimset(args{:});
end
try
  [x, fval, exitflag, output] = fminsearch(fun, x0, opts);
  c.x = x;
  c.fval = fval;
  c.exitflag = exitflag;
  c.iterations = output.iterations;
  c.funcCount = output.funcCount;
  c.message = output.message;
catch err
  c.error = err.message;
end

function s = partErrGaussRob
s = struct;
s.x = linspace(-2, 3, 256);
s.hx = exp(-s.x.^2)/2;
s.P = [0.3 0.8 1.1 0.05 0.7 0.4; 1 1 1 1 1 1; -0.5 0.2 2 0.3 0.1 0.9; 0 -1 1 1 0.5 0.5];
s.e = zeros(1, 4);
s.eImag = zeros(1, 4);
for k = 1:4
  e = errGaussRob(s.P(k,:), s.x, s.hx);
  s.e(k) = real(e);
  s.eImag(k) = imag(e);
end

function s = partICC
s = struct;
vol = synthBrain([40 44 30]);
s.vol = vol;
crops = {[], [3 4 2; 35 40 27], [0 5 1; 50 40 40]};
s.cases = cell(1, numel(crops) + 1);
for k = 1:numel(crops)
  s.cases{k} = iccCase(vol, crops{k});
end
s.vol4 = cat(4, vol*0.9, vol, vol*1.1);
s.cases{end} = iccCase(s.vol4, []);

function c = iccCase(v, crop)
c = struct('crop', crop, 'out', [], 'error', '', 'steps', [], 'stepsError', '');
try
  c.out = intensityContrastCorrection(v, crop);
catch err
  c.error = err.message;
end
try
  c.steps = iccSteps(v, crop);
catch err
  c.stepsError = err.message;
end

function s = iccSteps(vol, crop)
% intensityContrastCorrection.m, line for line, with what it computes on the way kept
s = struct;
volIC = vol;
nFrames = size(vol,4);
if nFrames > 1
  vol = mean(vol,4);
end
if ieNotDefined('crop')
  crop = [];
end
if ~isempty(crop)
  crop(1,:) = max(crop(1,:),[2 2 2]);
  crop(2,:) = min(crop(2,:),(size(vol) - [2 2 2]));
end
s.crop = crop;
[int, noise] = estFilIntGradLocal(vol,0);
if ~isempty(crop)
  noiseCrop = noise([crop(1,1):crop(2,1)],[crop(1,2):crop(2,2)],[crop(1,3):crop(2,3)]);
else
  noiseCrop = noise;
end
sigma2 = mean(noiseCrop(~isnan(noiseCrop)));
s.int = int;
s.noise = noise;
s.sigma2noise = sigma2;
denominator = (int.^2 + sigma2);
volI = vol.*int ./ denominator;
for f=1:nFrames
  volIC(:,:,:,f) = (volIC(:,:,:,f) .* int) ./ denominator;
end
if ~isempty(crop)
  volCrop = volI([crop(1,1):crop(2,1)],[crop(1,2):crop(2,2)],[crop(1,3):crop(2,3)]);
else
  volCrop = volI;
end
II = find(~isnan(volCrop));
[h x] = hist(volCrop(II), 256);
s.counts = h;
h = h/(sum(h)*mean(diff(x)));
s.h = h;
s.x = x;
pinit = [mean(volCrop(II)) var(volCrop(II)) 1 var(volCrop(II))/10 0.5 0.5];
s.pinit = pinit;
options = optimset('MaxFunEvals',10000,'MaxIter',10000);
[p, fval, exitflag, output] = fminsearch('errGaussRob', double(pinit) , options, double(x), double(h));
s.p = p;
s.fval = fval;
s.exitflag = exitflag;
s.iterations = output.iterations;
s.funcCount = output.funcCount;
if abs(p(1)-1)>abs(p(3)-1)
  mu = p(3); sigma2 = p(4);
else
  mu = p(1); sigma2 = p(2);
end
s.mu = mu;
s.sigma2 = sigma2;
limit = 4;
for f=1:nFrames
  frame = volIC(:,:,:,f);
  frame = (frame - mu)/sqrt(sigma2);
  frame = clip(frame,-limit,limit);
  volIC(:,:,:,f) = frame;
end
s.out = volIC;

function [Int, Noise] = estFilIntGradLocal(vol, PbyPflag, lpf)
% intensityContrastCorrection.m's subfunction estFilIntGrad, line for line
if ~exist('lpf', 'var')
  lpf = conv([1 4 6 4 1]/16, [1 4 6 4 1]/16);
end
lpfZ = lpf;
if exist('PbyPflag', 'var')
   if PbyPflag
      lpfZ = 1;
   end
end
B = (length(lpf)-1)/2;
volB = zeros(size(vol,1)+2*B,size(vol,2)+2*B,size(vol,3));
for k=1:size(vol,3)
  volB(:,:,k) = addBorder(vol(:,:,k), B, B, 2);
end
Int = convXYZsep(volB, lpf, lpf, lpfZ, 'repeat', 'valid');
IntB = zeros(size(Int,1)+2*B,size(Int,2)+2*B,size(Int,3));
for k=1:size(Int,3)
   IntB(:,:,k) = addBorder(Int(:,:,k), B, B, 2);
end
Noise = convXYZsep((volB-IntB).^2, lpf, lpf, lpfZ, 'repeat', 'valid');

function s = partReduce
global gMrAlignCheck
s = struct;
rv = rand(31, 26, 17);
s.vol = rv;
gMrAlignCheck.msgs = {};
s.voxelSize = [0.699999988079071; 0.699999988079071; 1];
[s.reduced, s.reductionMatrix] = mrReduceVolume(rv, s.voxelSize, 3, 'Inplanes');
[same, s.rmSame] = mrReduceVolume(rv, [1; 1; 1], 1, 'Volume');
s.sameIsInput = isequal(same, rv);
s.msgs = gMrAlignCheck.msgs;
lpf = [.0625 .25 .375 .25 .0625]';
s.convSame = convXYZsep(rv, lpf, lpf, lpf, 'repeat', 'same');
lpf9 = conv([1 4 6 4 1]/16, [1 4 6 4 1]/16);
s.convValid = convXYZsep(rv, lpf9, lpf9, lpf9, 'repeat', 'valid');
s.rowError = '';
try
  mrReduceVolume(rv, [0.7 0.7 1], 3, 'Row');
catch err
  s.rowError = err.message;
end

function s = partInterp
s = struct;
iv = rand(12, 15, 9);
s.vol = iv;
th = 0.1;
R = [cos(th) -sin(th) 0 1.3; sin(th) cos(th) 0 -0.4; 0 0 1.2 0.6; 0 0 0 1];
T = [1 0 0 2; 0 1 0 -1; 0 0 1 1; 0 0 0 1];
s.xforms = {eye(4), T, R, T};
s.sizes = {size(iv), size(iv), [10 14 11], size(iv)};
s.badvals = {[], [], [], -7};
s.out = cell(1, 4);
for k = 1:4
  if isempty(s.badvals{k})
    s.out{k} = interpVolume(iv, s.xforms{k}, s.sizes{k});
  else
    s.out{k} = interpVolume(iv, s.xforms{k}, s.sizes{k}, s.badvals{k});
  end
end

function s = partEstMotion
s = struct;
e1 = synthBrain([22 24 18]);
A = [cos(0.035) -sin(0.035) 0 0.5; sin(0.035) cos(0.035) 0 0.2; 0 0 1 -0.3; 0 0 0 1];
e2 = warpAffine3(e1, A, NaN);
mask = rand(size(e1)) > 0.3;
s.vol1 = e1;
s.vol2 = e2;
s.mask = mask;
s.phaseScale = pi/70;
specs = {{1, 1, 0, [], 1}, {1, 0, 0, [], 1}, {1, 1, 0, [], 0}, {0, 1, 0, [3 4 2; 20 21 16], 1}, ...
         {1, 0, 1, [4 4 4; 19 21 15], 0}, {1, 1, 1, [], 1}};
s.cases = cell(1, numel(specs));
for k = 1:numel(specs)
  sp = specs{k};
  c = struct('rot', sp{1}, 'robust', sp{2}, 'phase', sp{3}, 'crop', sp{4}, 'useMask', sp{5}, ...
             'M', [], 'w', [], 'wImag', [], 'error', '');
  v1 = e1;
  v2 = e2;
  if sp{3}
    v1 = e1*s.phaseScale;
    v2 = e2*s.phaseScale;
  end
  if sp{5}
    m = mask;
  else
    m = [];
  end
  try
    [M, w] = estMotion3(v1, v2, sp{1}, sp{2}, sp{3}, sp{4}, 2.5, 2, m);
    c.M = M;
    c.w = real(w);
    c.wImag = imag(w);
  catch err
    c.error = err.message;
  end
  s.cases{k} = c;
end

function s = partMisc
% each group in a try/catch of its own (one error does not lose the others; its message goes to
% <group>Error, the Python tests fail with it); every random input is drawn outside the tries, in
% the same order whatever fails, so the later groups' inputs never shift
global ALIGN
s = struct('mosaicError', '', 'hist2Error', '', 'miError', '', 'miDefaultError', '', ...
           'clipErrors', {{}}, 'guiError', '');
m1 = rand(37, 50, 3);
m2 = rand(37, 50, 3);
m1(2,3,1) = NaN;
s.m1 = m1;
s.m2 = m2;
try
  s.mosaic = imageMosaic(m1, m2);
  s.mosaic4 = imageMosaic(m1, m2, 4);
catch err
  s.mosaicError = err.message;
end
h1 = randn(30, 40, 5);
h2 = 100*randn(30, 40, 5) + 10 + 20*h1;
h1(1) = NaN;
s.h1 = h1;
s.h2 = h2;
try
  [s.hist2, s.hist2Widths, s.hist2Bins] = hist2(h1, h2);
  [s.hist2b, s.hist2bWidths, s.hist2bBins] = hist2(h1, h2, 17);
catch err
  s.hist2Error = err.message;
end
a1 = randn(20000, 1);
b1 = randn(20000, 1);
s.a1 = a1;
s.b1 = b1;
try
  [s.mi, s.miPab, s.miPa, s.miPb] = mutualInformation(a1, b1, 0, 30);
  s.miNorm = mutualInformation(a1, b1, 1, 30);
catch err
  s.miError = err.message;
end
mm = randn(200, 30);
s.mm = mm;
try
  [s.miDefault, s.miDefaultPab] = mutualInformation(mm, mm);
catch err
  s.miDefaultError = err.message;
end
s.clipImages = {randn(40,30,20)*50 + 300, -log(rand(64,64,3)), round(randn(20,20,10)*3), ...
                NaN(4,4,4), 7*ones(4,4,4), zeros(0,3)};
s.clip = cell(1, numel(s.clipImages));
s.clipErrors = repmat({''}, 1, numel(s.clipImages));
for k = 1:numel(s.clipImages)
  try
    s.clip{k} = clipRangeLocal(s.clipImages{k});
  catch err
    s.clipErrors{k} = err.message;
  end
end
% getGuiXform, with the six text fields of a figure of our own
alignBefore = ALIGN;
f = [];
try
  ALIGN = struct('inplaneSize', [40 50 30], ...
                 'xform', [cos(0.17) -sin(0.17) 0 3; sin(0.17) cos(0.17) 0 4; 0 0 1 5; 0 0 0 1]);
  f = figure('Visible', 'off');
  handles = struct('figure1', f);
  names = {'transX', 'transY', 'transZ', 'rotX', 'rotY', 'rotZ'};
  for i = 1:6
    handles.(names{i}) = uicontrol(f, 'Style', 'edit', 'String', '0');
  end
  s.guiValues = {{'1', '2', '3', '4', '5', '6'}, {'abc', '', '2.5', '-7', '1e1', 'NaN'}, ...
                 {'0', '0', '0', '0', '0', '0'}, {'-12.5', '0.001', '100', '90', '-45', '30'}};
  s.inplaneSize = ALIGN.inplaneSize;
  s.alignXform = ALIGN.xform;
  s.guiXforms = cell(1, numel(s.guiValues));
  for k = 1:numel(s.guiValues)
    for i = 1:6
      set(handles.(names{i}), 'String', s.guiValues{k}{i});
    end
    s.guiXforms{k} = getGuiXform(handles);
  end
catch err
  s.guiError = err.message;
end
if ~isempty(f) && ishandle(f)
  delete(f);
end
ALIGN = alignBefore;

function cRange = clipRangeLocal(image)
% mrAlignGUI.m's subfunction clipRange, line for line
histThresh = length(image(:))/1000;
[cnt, val] = hist(image(:),100);
goodVals = find(cnt>histThresh);
clipMin = val(min(goodVals));
clipMax = val(max(goodVals));
if isempty(clipMin)
    clipMin = 0;
    clipMax = 1;
end
if (clipMax == clipMin)
    clipMax = clipMax+1;
end
cRange = [clipMin,clipMax];

function v = synthBrain(sz)
% two tissue classes in a head-shaped region, a dark background, noise everywhere
p = rand(sz);
k = [1 4 6 4 1]/16;
for i = 1:3
  p = convn(convn(convn(p, k(:), 'same'), k(:)', 'same'), reshape(k, 1, 1, 5), 'same');
end
[X, Y, Z] = ndgrid(linspace(-1, 1, sz(1)), linspace(-1, 1, sz(2)), linspace(-1, 1, sz(3)));
head = (X.^2 + Y.^2/1.1 + Z.^2/0.9) < 0.8;
m = median(p(head));
v = 15*ones(sz);
v(head & p > m) = 140;
v(head & p <= m) = 100;
v = abs(v + 4*randn(sz));


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% part B
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function b = partReal(surfRelaxVolume, sourceFile, fineNIter, tmpDir)
global gMrAlignCheck
global ALIGN
b = struct('error', '', 'surfRelaxVolume', surfRelaxVolume, 'sourceFile', sourceFile, ...
           'fineNIter', fineNIter);
if ~isfile(surfRelaxVolume) || ~isfile(sourceFile)
  b.error = sprintf('data missing: %s or %s', surfRelaxVolume, sourceFile);
  fprintf('(mralign_check) part B skipped: %s\n', b.error);
  return
end
recDir = fullfile(tmpDir, 'recorders');
try
  b.recorders = writeRecorders(recDir);
catch err
  b.error = ['recorders: ' err.message];
  b.stack = stackText(err);
  return
end
addpath(recDir);
rehash path
clear estMotion3 estMotion3_orig intensityContrastCorrection mralign_check_record_icc
b.whichEstMotion3 = which('estMotion3');
b.whichICC = which('intensityContrastCorrection');
% the volumes in double, as the port computes: mrAlign loads them with mlrImageReadNifti ->
% cbiReadNifti(fname), whose precision is mrGetPref('defaultPrecision') ('single' would make
% MATLAB compute parts of the correction in single). Pinned for part B; mrSetPref saves
% ~/.mrDefaults.mat, finishReal sets the value back and cleanUp puts the file's bytes back.
% (partReal runs outside runPart: a failure here is recorded, the loads then say the class.)
try
  b.defaultPrecisionBefore = mrGetPref('defaultPrecision');
  if ~isequal(b.defaultPrecisionBefore, 'double')
    mrSetPref('defaultPrecision', 'double', false);
  end
  b.defaultPrecision = mrGetPref('defaultPrecision');
catch err
  b.precisionError = err.message;
end
fig = [];
% load as the GUI does (the figure shows up at the first load although it was made invisible:
% refreshAlignDisplay calls figure(handles.figure1) -- harmless, it is closed at the end)
try
  ALIGN = [];
  initAlign();
  fig = mrAlignGUI;
  set(fig, 'Visible', 'off');
  resetRecorder();
  gMrAlignCheck.nextPath = surfRelaxVolume;
  mrAlignGUI('loadVolMenuItem_Callback', fig, [], guidata(fig));
  gMrAlignCheck.nextPath = sourceFile;
  mrAlignGUI('loadInplaneMenuItem_Callback', fig, [], guidata(fig));
  L = struct;
  L.xformFromLoad = ALIGN.xform;
  mrAlignGUI('initializeFromQformMenuItem_Callback', fig, [], guidata(fig));
  ALIGN.displayAlignmentSteps = 0;
  L.xform = ALIGN.xform;
  L.guiXform = ALIGN.guiXform;
  L.volSize = ALIGN.volSize;
  L.inplaneSize = ALIGN.inplaneSize;
  L.volumeVoxelSize = ALIGN.volumeVoxelSize;
  L.inplaneVoxelSize = ALIGN.inplaneVoxelSize;
  L.volumeClip = ALIGN.volumeClip;
  L.inplanesClip = ALIGN.inplanesClip;
  L.volumeClass = class(ALIGN.volume);
  L.inplanesClass = class(ALIGN.inplanes);
  L.volumeSum = sum(ALIGN.volume(:));
  L.inplanesSum = sum(ALIGN.inplanes(:));
  L.xformIsRigidBody = ALIGN.xformIsRigidBody;
  L.minVoxelSizes = [ALIGN.minCoarseVoxelSize ALIGN.minFineVoxelSize ...
                     ALIGN.minEPICoarseVoxelSize ALIGN.minEPIFineVoxelSize];
  L.options = [ALIGN.robustAlignment ALIGN.rigidBodyAlignment ALIGN.reverseContrastAlignment ...
               ALIGN.ignoreZeroVoxels ALIGN.displayAlignmentSteps];
  L = addLog(L);
  b.load = L;
catch err
  b.error = ['load: ' err.message];
  b.stack = stackText(err);
  b = finishReal(b, fig, recDir);
  return
end
% computeAlignment('coarse')
try
  resetRecorder();
  gMrAlignCheck.saveWhole = 1;
  t0 = tic;
  out = computeAlignment('coarse', guidata(fig));
  c = struct('time', toc(t0), 'output', out);
  c = alignFields(c);
  b.coarse = c;
  fprintf('(mralign_check) coarse alignment: %d iterations, %.1f s\n', numel(c.em), c.time);
catch err
  b.coarse = struct('error', err.message, 'stack', stackText(err));
end
% computeAlignment('fine'), from the coarse result
try
  resetRecorder();
  gMrAlignCheck.saveSlices = 1;
  ALIGN.NIter = fineNIter;
  t0 = tic;
  out = computeAlignment('fine', guidata(fig));
  c = struct('time', toc(t0), 'output', out);
  ALIGN.NIter = 200;
  c = alignFields(c);
  b.fine = c;
  fprintf('(mralign_check) fine alignment: %d iterations, %.1f s\n', numel(c.em), c.time);
catch err
  ALIGN.NIter = 200;
  b.fine = struct('error', err.message, 'stack', stackText(err));
end
% checkAlignment(1)
try
  resetRecorder();
  t0 = tic;
  [inp, vol, mos] = checkAlignment(1);
  k = struct('time', toc(t0));
  z = round(size(mos, 3)/2);
  k.slice = z;
  k.dims = size(mos);
  k.mosaicMid = mos(:,:,z);
  k.inplanesMid = inp(:,:,z);
  k.volumeMid = vol(:,:,z);
  k.inplanesSum = sum(inp(~isnan(inp)));
  k.volumeSum = sum(vol(~isnan(vol)));
  k.volumeNaN = nnz(isnan(vol));
  k.xform = ALIGN.xform;
  k.guiXform = ALIGN.guiXform;
  k.xformICCorrection = ALIGN.xformICCorrection;
  k.reversedContrast = ALIGN.reversedContrast;
  k = addLog(k);
  b.check = k;
catch err
  b.check = struct('error', err.message, 'stack', stackText(err));
end
b = finishReal(b, fig, recDir);

function b = finishReal(b, fig, recDir)
global ALIGN
if ~isempty(fig) && ishandle(fig)
  try
    set(fig, 'CloseRequestFcn', 'closereq');
    delete(fig);
  catch
  end
end
if ~isempty(strfind(path, recDir))
  rmpath(recDir);
end
if isfield(b, 'defaultPrecisionBefore') && ~isequal(b.defaultPrecisionBefore, 'double')
  try
    mrSetPref('defaultPrecision', b.defaultPrecisionBefore, false);
  catch
  end
end
clear estMotion3 estMotion3_orig intensityContrastCorrection mralign_check_record_icc
clear global ALIGN

function c = alignFields(c)
% what computeAlignment left in ALIGN and what the recorders noted
global ALIGN
c.xform = ALIGN.xform;
c.oldXform = ALIGN.oldXform;
c.guiXform = ALIGN.guiXform;
c.xformICCorrection = ALIGN.xformICCorrection;
c.reversedContrast = ALIGN.reversedContrast;
c.xformIsRigidBody = ALIGN.xformIsRigidBody;
c.correctedVolumeSize = size(ALIGN.correctedVolume);
c.correctedInplanesSize = size(ALIGN.correctedInplanes);
if ~isempty(ALIGN.correctedVolume)
  z = round(size(ALIGN.correctedVolume, 3)/2);
  c.correctedSlice = z;
  c.correctedVolumeMid = ALIGN.correctedVolume(:,:,z);
  c.correctedInplanesMid = ALIGN.correctedInplanes(:,:,z);
  v = ALIGN.correctedVolume;
  c.correctedVolumeSum = sum(v(~isnan(v)));
  v = ALIGN.correctedInplanes;
  c.correctedInplanesSum = sum(v(~isnan(v)));
end
c = addLog(c);

function c = addLog(c)
global gMrAlignCheck
c.em = gMrAlignCheck.em;
c.icc = gMrAlignCheck.icc;
c.questions = gMrAlignCheck.questions;
c.warnings = gMrAlignCheck.warnings;
c.msgs = gMrAlignCheck.msgs;

function initAlign
% ALIGN as mrAlign.m sets it before it opens mrAlignGUI
global ALIGN
ALIGN = struct;
ALIGN.version = mrLoadRetVersion;
ALIGN.volumePath = [];
ALIGN.volume = [];
ALIGN.volumeHdr = [];
ALIGN.volSize = [];
ALIGN.volumeVoxelSize = [];
ALIGN.volumePermutation = eye(3);
ALIGN.volumeClip = [];
ALIGN.inplanePath = [];
ALIGN.inplanes = [];
ALIGN.inplaneHdr = [];
ALIGN.inplaneSize = [];
ALIGN.inplaneVoxelSize = [];
ALIGN.inplanesClip = [];
ALIGN.crop = [];
ALIGN.guiXform = [];
ALIGN.xform = [];
ALIGN.xformICCorrection = [];
ALIGN.oldXform = [];
ALIGN.oldGuiRotation = [];
ALIGN.oldGuiTranlastion = [];
ALIGN.NIter = 200;
ALIGN.sliceOrientation = 1;
ALIGN.coords = [1,1,1];
ALIGN.currentlyComputingAlignment = 0;
ALIGN.stopComputingAlignment = 0;
ALIGN.robustAlignment = 1;
ALIGN.rigidBodyAlignment = 1;
ALIGN.reverseContrastAlignment = 0;
ALIGN.ignoreZeroVoxels = 1;
ALIGN.displayAlignmentSteps = 1;
ALIGN.minCoarseVoxelSize = 3;
ALIGN.minFineVoxelSize = 0.5;
ALIGN.minEPICoarseVoxelSize = 2;
ALIGN.minEPIFineVoxelSize = .5;
ALIGN.correctedInplanes = [];
ALIGN.correctedVolume = [];
ALIGN.reversedContrast = 0;
ALIGN.xformIsRigidBody = 1;
ALIGN.baseCmap = gray(256);
ALIGN.overlayCmap = hot(272);
ALIGN.overlayCmap = ALIGN.overlayCmap(17:end,:);

function names = writeRecorders(d)
% estMotion3 -> a recorder that calls estMotion3_orig (the original, renamed); a copy of
% intensityContrastCorrection with one line after its fminsearch that notes the fit
mkdir(d);
names = {};
src = fileread(which('estMotion3'));
renamed = regexprep(src, 'function\s*\[M,\s*w3d\]\s*=\s*estMotion3\s*\(', ...
                    'function [M,w3d] = estMotion3_orig(', 'once');
if isempty(strfind(renamed, 'estMotion3_orig('))
  error('could not rename estMotion3 (its first line changed?)');
end
writeText(fullfile(d, 'estMotion3_orig.m'), renamed);
names{end+1} = 'estMotion3_orig';
writeLines(fullfile(d, 'estMotion3.m'), {
  'function varargout = estMotion3(varargin)'
  '% mralign_check''s recorder: the original estMotion3 (as estMotion3_orig), its call noted'
  'global gMrAlignCheck'
  '[varargout{1:max(1,nargout)}] = estMotion3_orig(varargin{:});'
  'r = struct;'
  'r.M = varargout{1};'
  'v1 = varargin{1};'
  'v2 = varargin{2};'
  'r.dims = size(v1);'
  'r.sum1 = sum(v1(~isnan(v1)));'
  'r.sum2 = sum(v2(~isnan(v2)));'
  'r.nan1 = nnz(isnan(v1));'
  'r.nan2 = nnz(isnan(v2));'
  'argNames = {''rotFlag'', ''robustFlag'', ''phaseFlag'', ''crop'', ''CB'', ''SC''};'
  'for i = 3:min(nargin, 8)'
  '  r.(argNames{i-2}) = varargin{i};'
  'end'
  'mask = [];'
  'if nargin >= 9, mask = varargin{9}; end'
  'r.hasMask = ~isempty(mask);'
  'r.maskCount = nnz(mask);'
  'first = isempty(gMrAlignCheck.em);'
  'if first && gMrAlignCheck.saveWhole'
  '  r.vol1 = v1;'
  '  r.vol2 = v2;'
  '  r.mask = mask;'
  'elseif first && gMrAlignCheck.saveSlices'
  '  nz = size(v1, 3);'
  '  zs = unique(max(1, round([nz/4 nz/2 3*nz/4])));'
  '  r.slices = zs;'
  '  r.vol1Slices = v1(:,:,zs);'
  '  r.vol2Slices = v2(:,:,zs);'
  '  if ~isempty(mask), r.maskSlices = mask(:,:,zs); end'
  'end'
  'gMrAlignCheck.em{end+1} = r;'});
names{end+1} = 'estMotion3';
src = fileread(which('intensityContrastCorrection'));
key = 'p = fminsearch(''errGaussRob'', double(pinit) , options, double(x), double(h));';
if isempty(strfind(src, key))
  error('could not find intensityContrastCorrection''s fminsearch line (the file changed?)');
end
src = strrep(src, key, [key char(10) ...
             'mralign_check_record_icc(size(volIC), h, x, pinit, p, sigma2, crop);']);
writeText(fullfile(d, 'intensityContrastCorrection.m'), src);
names{end+1} = 'intensityContrastCorrection';
writeLines(fullfile(d, 'mralign_check_record_icc.m'), {
  'function mralign_check_record_icc(sz, h, x, pinit, p, sigma2noise, crop)'
  '% mralign_check''s recorder: one intensityContrastCorrection call''s histogram, start and fit'
  'global gMrAlignCheck'
  'gMrAlignCheck.icc{end+1} = struct(''dims'', sz, ''h'', h, ''x'', x, ''pinit'', pinit, ...'
  '  ''p'', p, ''sigma2noise'', sigma2noise, ''crop'', crop);'});
names{end+1} = 'mralign_check_record_icc';


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% stand-ins and the recorder
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function r = newRecorder
r = struct('em', {{}}, 'icc', {{}}, 'questions', {{}}, 'warnings', {{}}, 'msgs', {{}}, ...
           'saveWhole', 0, 'saveSlices', 0, 'nextPath', '', 'log', {{}});

function resetRecorder
global gMrAlignCheck
gMrAlignCheck.em = {};
gMrAlignCheck.icc = {};
gMrAlignCheck.questions = {};
gMrAlignCheck.warnings = {};
gMrAlignCheck.msgs = {};
gMrAlignCheck.saveWhole = 0;
gMrAlignCheck.saveSlices = 0;

function writeStandIns(d)
mkdir(d);
writeLines(fullfile(d, 'mrErrorDlg.m'), {
  'function mrErrorDlg(errstr, varargin)'
  '% mralign_check''s stand-in: an error the case''s try/catch records (mrTools'' own stops'
  '% in the debugger when the verbose preference is ''No'')'
  'error(''mralign_check:mrErrorDlg'', ''%s'', errstr);'});
writeLines(fullfile(d, 'mrWarnDlg.m'), {
  'function mrWarnDlg(warnstr, varargin)'
  '% mralign_check''s stand-in: notes the warning'
  'global gMrAlignCheck'
  'gMrAlignCheck.warnings{end+1} = warnstr;'
  'gMrAlignCheck.log{end+1} = [''warn: '' warnstr];'
  'fprintf(''(mralign_check) mrWarnDlg: %s\n'', warnstr);'});
writeLines(fullfile(d, 'mrMsgBox.m'), {
  'function h = mrMsgBox(msgstr, varargin)'
  '% mralign_check''s stand-in: notes the message, opens nothing'
  'global gMrAlignCheck'
  'gMrAlignCheck.msgs{end+1} = msgstr;'
  'gMrAlignCheck.log{end+1} = [''msg: '' msgstr];'
  'h = [];'});
writeLines(fullfile(d, 'mrWaitBar.m'), {
  'function h = mrWaitBar(varargin)'
  '% mralign_check''s stand-in: no wait bar'
  'h = [];'});
writeLines(fullfile(d, 'mrCloseDlg.m'), {
  'function mrCloseDlg(varargin)'
  '% mralign_check''s stand-in'});
writeLines(fullfile(d, 'questdlg.m'), {
  'function answer = questdlg(question, title, varargin)'
  '% mralign_check''s stand-in: notes the question, answers the default button'
  'global gMrAlignCheck'
  'if nargin < 2, title = ''''; end'
  'if iscell(question), text = strjoin(question, char(10)); else, text = question; end'
  'buttons = {''Yes'', ''No'', ''Cancel''};'
  'default = ''Yes'';'
  'if numel(varargin) >= 1'
  '  if numel(varargin) >= 2 && any(strcmp(varargin{end}, varargin(1:end-1)))'
  '    buttons = varargin(1:end-1);'
  '  else'
  '    buttons = varargin;'
  '  end'
  '  default = varargin{end};'
  'end'
  'gMrAlignCheck.questions{end+1} = struct(''text'', text, ''title'', title, ...'
  '  ''buttons'', {buttons}, ''default'', default);'
  'gMrAlignCheck.log{end+1} = [''question: '' text];'
  'answer = default;'});
writeLines(fullfile(d, 'mlrGetPathStrDialog.m'), {
  'function pathStr = mlrGetPathStrDialog(varargin)'
  '% mralign_check''s stand-in: the file the script asks for'
  'global gMrAlignCheck'
  'pathStr = gMrAlignCheck.nextPath;'});

function writeLines(f, lines)
fid = fopen(f, 'w');
if fid == -1
  error('(mralign_check) could not write %s', f);
end
for i = 1:numel(lines)
  fprintf(fid, '%s\n', lines{i});
end
fclose(fid);

function writeText(f, text)
fid = fopen(f, 'w');
if fid == -1
  error('(mralign_check) could not write %s', f);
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
    disp(sprintf('(mralign_check) Deleted %s, which mrTools made during the check', prefsFile));
  end
  return
end
if ~isequal(readBytesIfFile(prefsFile), prefsBytes)
  fid = fopen(prefsFile, 'w');
  if fid == -1
    warning('(mralign_check) Could not restore %s', prefsFile);
    return
  end
  fwrite(fid, prefsBytes, 'uint8');
  fclose(fid);
  disp(sprintf('(mralign_check) Restored %s as it was before', prefsFile));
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

function cleanUp(origDir, tmpDir, oldFigs, prefsFile, prefsExisted, prefsBytes, pathBefore)
cd(origDir);
closeNewFigures(oldFigs);
path(pathBefore);
clear mrErrorDlg mrWarnDlg mrMsgBox mrWaitBar mrCloseDlg questdlg mlrGetPathStrDialog
clear estMotion3 estMotion3_orig intensityContrastCorrection mralign_check_record_icc
restorePrefs(prefsFile, prefsExisted, prefsBytes);
clear global mrDEFAULTS
clear global gMrAlignCheck
clear global ALIGN
if exist(tmpDir, 'dir')
  rmdir(tmpDir, 's');
end

function p = expandHome(p)
if ~isempty(p) && p(1) == '~'
  p = fullfile(getenv('HOME'), p(2:end));
end
