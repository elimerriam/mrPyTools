function prf_check(sessionDir, pRFv2Dir, nVox)
% prf_check.m
%
%   usage: prf_check(sessionDir, [pRFv2Dir], [nVox])
%  purpose: MATLAB side of the validation of mrpytools' port of pRFv2's application side:
%           the stimulus images (src/mrpytools/analysis/prf/stimulus.py), the pRF driver
%           (driver.py, merge.py), pRFGUI (gui.py) and pRFPlot (plot/prfplot.py). Writes
%           <this folder>/reference_prf.mat for tests/test_prf_reference.py.
%
%           READ ONLY on the session: nothing is written but the reference. Never
%           'saveStimImage' (it would write into the stimfiles); pRF.m runs only with
%           saveAnalysis SHADOWED by a recorder stand-in on the path, which writes nothing (the
%           script checks which('saveAnalysis') before it runs pRF); no mergeAnalysis, so pRF
%           leaves the overwritePolicy preference alone. pRFv2 is put first on the path (mrTools'
%           Plugin/pRF has its own pRF.m, pRFFit.m, pRFGUI.m, pRFPlot.m): which() of each is
%           recorded.
%
%           A. Stimulus images, for the eight runs of Raw scans 1-8 (the stimfiles of their
%              auxParams): the pRFStimImage MATLAB saved in the stimfile (size, class,
%              checksums; the images themselves are in the session) and the image MATLAB draws
%              again now -- pRFGetStimImageFromStimfile(stimfile,'recomputeStimImage=1',
%              'saveStimImage=0','yFlip=1') -- which OPENS AN MGL WINDOW (mgl must be on the
%              path; the window closes after each run), recorded whole (logical, compressed) with
%              its t, x, y, the mgl parameters it drew with (visualAngleCalibProportion,
%              visualAngleSquarePixels, deviceWidth / deviceHeight after the draw) or its error;
%              a first redraw of scan 1's stimfile, thrown away, starts mgl before them (the
%              first window of a MATLAB session grabbed frames of another size, 2026-12-02), and
%              a redraw that stops for another reason than the bar stimfiles' missing
%              backgroundType is tried once more (redrawFirstError keeps the first error);
%              then the stim cell of Raw scan 1 and of Concatenation scan 1 as pRFFit returns it
%              with 'returnPrefit',true (a quick prefit: the stimulus does not depend on it):
%              per run the image's size, class, checksums, t, x, y; concatInfo and paramsInfo.
%              (One disppercent is started first, as mrLoadRet's calls would have: pRFFit.m's
%              prefit loop calls disppercent(i/n) without starting one, line 177, which stops
%              in a fresh MATLAB session.)
%           B. pRFGUI's dialogs through a recording mrParamsDialog stand-in (it answers the
%              defaults; buttondlg -- selectScans -- answers scan 1): the rows (name, value as
%              text, options) of 'Set pRF parameters', the params it returns; the same with
%              pRFNext's analysis loaded in the Concatenation group (another plugin's analysis,
%              read only: MATLAB's list of analyses to continue then names it, and the
%              'Continue existing analysis?' dialog comes first); 'pRFFitParamsOnly=1'; the
%              read-only display of a params struct (pRFGUI('params',...)).
%           C. pRF.m on a ROI made in memory of the nVox voxels (default 6) with the highest r2
%              of pRFNext's analysis (Concatenation/pRFNextAnal/pRFNext.mat, read only: used only
%              to find voxels with signal), on Raw scan 1 and on Concatenation scan 1, with the
%              defaults but a quick prefit and verbose off: the installed analysis (the four
%              overlays' values at the voxels, params, the overlays' fields), d (linearCoords,
%              params, r, stimX/Y/T sizes, concatInfo, paramsInfo, canonicalModel), the returned
%              d, the view's ROI names afterwards (MATLAB leaves its block ROI in the view), what
%              saveAnalysis was asked to save, the printed text.
%           D. pRFPlot's figure for the first voxel of C's Raw analysis: every axes' title,
%              labels, limits, lines and images (size, x/y data, checksums), harvested.
%           E. getVoxelRestriction's 'Base: ...' restrictions (cortical depths 0:0.1:1): a
%              literal transcription of pRF.m's local function (getVoxelRestrictionCopy) on Raw
%              scan 1 with the session's surface base (Anatomy/*_right_WM, found by that part of
%              its name; loaded read only), a flat made in memory from every flatStep-th of its
%              vertices, both ('Base: ALL'), a base that is not loaded, and the flat with
%              computedVoxels.
%
%           mrErrorDlg raises, askuser / questdlg answer their defaults and are noted, mrParamsDialog
%           and buttondlg record and answer as above, saveAnalysis records: stand-ins in a
%           temporary folder. mlrNumWorkers is kept from starting a pool (the global
%           mlrNoParallel; set back afterwards), and so is parfor (the Parallel Computing
%           Toolbox's Pool.AutoCreate off for the run, put back afterwards; a pool already open
%           is used). Each part is in try/catch (err.message and the
%           stack recorded). The path, ~/.mrDefaults.mat (put back as it was; deleted if the
%           check made it), the figures and the globals are restored at the end. Run it with
%           mrLoadRet not running. Takes about 10 minutes (part A's eight redraws ~2-3 min,
%           part C's Concatenation ~3 min). ref.meta (referenceMeta.m) records the MATLAB
%           version, the mrTools commit, the date and the arguments.
%
%   example (the 7T retinotopy session's folder):
%     addpath(genpath('~/proj/mrTools')); addpath(genpath('~/proj/mgl')); addpath ~/proj/mrPyTools/validation
%     prf_check('<7T retinotopy session>')

if nargin < 1 || isempty(sessionDir)
  error(['(prf_check) usage: prf_check(sessionDir, [pRFv2Dir], [nVox]), sessionDir the 7T ' ...
         'retinotopy session''s folder']);
end
if nargin < 2 || isempty(pRFv2Dir)
  pRFv2Dir = fullfile(getenv('HOME'), 'proj', 'gru', 'plugins', 'pRFv2');
end
if nargin < 3 || isempty(nVox), nVox = 6; end
sessionDir = absPath(sessionDir);
pRFv2Dir = absPath(pRFv2Dir);
tTotal = tic;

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
% the Parallel Computing Toolbox (if installed) would start a pool at pRF.m's / pRFFit's first
% parfor (Pool.AutoCreate): off for the run, put back afterwards (an open pool is used as it is;
% the numbers do not depend on it)
autoCreateBefore = setPoolAutoCreate(false);
cleanupObj = onCleanup(@() cleanUp(origDir, tmpDir, oldFigs, prefsFile, prefsExisted, ...
                                   prefsBytes, pathBefore, noParallelBefore, ...
                                   autoCreateBefore)); %#ok<NASGU>

global MLR
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(prf_check) Please quit mrLoadRet first (mrQuit), then run prf_check again.');
end
clear global MLR gpRFFitStimImage gpRFFitTypeParams gpRFPlot gpRFPlotROI canonIdx

global gPrfCheck
gPrfCheck = struct('dialogs', {{}}, 'buttons', {{}}, 'questions', {{}}, 'saves', {{}}, ...
                   'warnings', {{}});

standInDir = fullfile(tmpDir, 'standins');
writeStandIns(standInDir);
usePaths(pRFv2Dir, standInDir);
mlrNoParallel = 1;

ref = struct;
ref.meta = referenceMeta(mfilename, {sessionDir, pRFv2Dir, nVox});
ref.matlabVersion = version;
ref.date = datestr(now);
ref.sessionDir = sessionDir;
ref.which = whichAll();
ref.prefs = struct('verbose', mrGetPref('verbose'), 'overwritePolicy', ...
                   mrGetPref('overwritePolicy'), 'defaultPrecision', mrGetPref('defaultPrecision'));
ref.poolAutoCreateBefore = autoCreateBefore;
try
  ref.poolOpen = ~isempty(gcp('nocreate'));
catch
  ref.poolOpen = false;
end

cd(sessionDir);
v = newView;
usePaths(pRFv2Dir, standInDir);           % (newView may put mrTools' folders first again)
viewNum = viewGet(v, 'viewNum');
% pRFFit's serial prefit loop calls disppercent(i/n) with no disppercent(-inf) before it unless
% fitParams.verbose is 1 (pRFFit.m line 177): in a MATLAB session in which nothing has started
% a disppercent yet, the global gDisppercent has no field verbose and that call stops (the stim
% cells of part A in the run of 2026-12-02). mrLoadRet's own calls start one long before pRF.m
% calls pRFFit; the check starts one here, as they would.
ref.disppercent = startDisppercent();

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% A. stimulus images
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
A = struct('error', '', 'runs', {{}});
try
  v = viewSet(v, 'curGroup', 'Raw');
  % The first mgl window of a MATLAB session gave a frame of another size than the window's in
  % the run of 2026-12-02 (scan 1's redraw stopped at pRFGetStimImageFromStimfile's
  % stim.im(1:screenWidth,1:screenHeight,iImage) = im'); every later window drew right. So a
  % first redraw of scan 1's stimfile, thrown away, starts mgl (A.warmUp), and a redraw that
  % stops for another reason than the bar stimfiles' missing stimulus.backgroundType is tried
  % once more after the loop (its first error kept as redrawFirstError).
  A.warmUp = struct('error', '');
  try
    names = viewGet(v, 'stimFileName', 1);
    A.warmUp.stimfile = names{1};
    A.warmUp = redrawRun(A.warmUp, false);
  catch err
    A.warmUp.error = err.message;
  end
  for scanNum = 1:8
    r = struct('scan', scanNum, 'error', '', 'redrawError', '');
    try
      names = viewGet(v, 'stimFileName', scanNum);
      r.stimfile = names{1};
      s = load(r.stimfile);
      if isfield(s, 'pRFStimImage')
        r.saved = imageInfo(s.pRFStimImage, false);
      end
      r = redrawRun(r, true);
    catch err
      r.error = err.message;
      r.stack = err.stack;
    end
    A.runs{end+1} = r;
    fprintf('(prf_check) A: Raw scan %i done (%.1f s)\n', scanNum, toc(tTotal));
  end
  for k = 1:numel(A.runs)
    r = A.runs{k};
    if ~isempty(r.redrawError) && isfield(r, 'stimfile') && ...
        isempty(strfind(r.redrawError, 'backgroundType')) && ...
        isempty(strfind(r.redrawError, 'backgroundColor'))
      r.redrawFirstError = r.redrawError;
      r.redrawFirstPrinted = r.redrawPrinted;
      if isfield(r, 'redrawStack')
        r.redrawFirstStack = r.redrawStack;
        r = rmfield(r, 'redrawStack');
      end
      r.redrawError = '';
      r = redrawRun(r, true);
      A.runs{k} = r;
      if isempty(r.redrawError)
        fprintf('(prf_check) A: Raw scan %i drawn again: done\n', r.scan);
      else
        fprintf('(prf_check) A: Raw scan %i drawn again: %s\n', r.scan, r.redrawError);
      end
    end
  end
  A.stimCell = struct;
  A.stimCell.raw = stimCellCase(v, 'Raw', 1);
  A.stimCell.concat = stimCellCase(v, 'Concatenation', 1);
catch err
  A.error = err.message;
  A.stack = err.stack;
end
ref.stim = A;
fprintf('(prf_check) part A done (%.1f s)\n', toc(tTotal));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% B. pRFGUI's dialogs
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
B = struct('error', '');
try
  v = viewGet(viewNum, 'view');
  v = viewSet(v, 'curGroup', 'Raw');
  B.plain = guiCase(@() pRFGUI('v', v, 'groupNum', 1));
  v = viewGet(viewNum, 'view');
  B.fitOnly = guiCase(@() pRFGUI('pRFFitParamsOnly=1', 'v', v));
  B.defaults = guiCase(@() pRFGUI('v', v, 'groupNum', 1, 'defaultParams', 1, 'scanList', 1));
  if isfield(B.plain, 'params') && isstruct(B.plain.params)
    B.display = guiCase(@() pRFGUI('params', B.plain.params));
  end
  % pRFNext's analysis loaded (read only): the current analysis, listed to continue
  v = viewGet(viewNum, 'view');
  v = viewSet(v, 'curGroup', 'Concatenation');
  v = loadAnalysis(v, fullfile('pRFNextAnal', 'pRFNext.mat'));
  B.withAnalysis = guiCase(@() pRFGUI('v', v, 'groupNum', 2));
  B.withAnalysis.analysisNames = viewGet(v, 'analysisNames');
  v = viewSet(v, 'deleteAnalysis', viewGet(v, 'analysisNum', 'pRFNext'));
catch err
  B.error = err.message;
  B.stack = err.stack;
end
ref.gui = B;
fprintf('(prf_check) part B done (%.1f s)\n', toc(tTotal));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% C. pRF on a ROI made in memory
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
C = struct('error', '');
try
  if ~strcmp(fileparts(which('saveAnalysis')), standInDir)
    error('(prf_check) saveAnalysis is not the recorder stand-in (%s): pRF not run', ...
          which('saveAnalysis'));
  end
  [vox, r2sel] = chooseVoxels(sessionDir, nVox);
  C.voxels = vox;
  C.voxelPRFNextR2 = r2sel;
  C.raw = driverCase(viewNum, 'Raw', 1, vox);
  fprintf('(prf_check) C: Raw done (%.1f s)\n', toc(tTotal));
  C.concat = driverCase(viewNum, 'Concatenation', 1, vox);
catch err
  C.error = err.message;
  C.stack = err.stack;
end
ref.driver = C;
fprintf('(prf_check) part C done (%.1f s)\n', toc(tTotal));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% D. pRFPlot's figure
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
D = struct('error', '');
try
  v = viewGet(viewNum, 'view');
  v = viewSet(v, 'curGroup', 'Raw');
  num = viewGet(v, 'analysisNum', 'prfcheck_Raw');
  if isempty(num), error('(prf_check) part C''s Raw analysis is not installed'); end
  v = viewSet(v, 'curAnalysis', num);
  v = viewSet(v, 'curScan', 1);
  d = viewGet(v, 'd', 1);
  [x, y, z] = ind2sub(viewGet(v, 'scanDims', 1), d.linearCoords(1));
  D.voxel = [x y z];
  D.overlayNum = 1;
  D.printed = evalc('pRFPlot(v, 1, 1, x, y, z, [])');
  D.figure = harvestFigure(gcf);
catch err
  D.error = err.message;
  D.stack = err.stack;
end
ref.plot = D;
fprintf('(prf_check) part D done (%.1f s)\n', toc(tTotal));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% E. getVoxelRestriction's 'Base: ...' restrictions (a literal transcription of pRF.m's local
%    function, getVoxelRestrictionCopy below) on Raw scan 1: the session's surface base
%    (Anatomy/<surfaceName>.img and its .mat, read only), a flat made in memory from every
%    flatStep-th of its vertices (flatDims), both ('Base: ALL'), a base that is not loaded, and
%    the flat with computedVoxels
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
E = struct('error', '', 'flatError', '', 'cases', {{}});
try
  v = viewGet(viewNum, 'view');
  v = viewSet(v, 'curGroup', 'Raw');
  [~, surfaceName] = fileparts(findOne(fullfile(sessionDir, 'Anatomy'), '*_right_WM.img'));
  E.surfaceName = surfaceName;
  E.printedLoad = evalc('v = loadAnat(v, [surfaceName ''.img''], fullfile(sessionDir, ''Anatomy''));');
  surfNum = viewGet(v, 'baseNum', surfaceName);
  if isempty(surfNum)
    error('(prf_check) could not load the surface base %s', surfaceName);
  end
  b = viewGet(v, 'base', surfNum);
  E.surfaceType = b.type;
  E.nVtcs = size(b.coordMap.innerVtcs, 1);
  E.scanDims = viewGet(v, 'scanDims', 1);
  E.base2scanSurface = viewGet(v, 'base2scan', 1, 'Raw', surfNum);
  E.cases{end+1} = restrictionCase(v, ['Base: ' surfaceName], []);
  E.cases{end+1} = restrictionCase(v, 'Base: nosuchbase', []);
  try
    E.flatDims = [100 60];
    nFlat = prod(E.flatDims);
    E.flatStep = floor(E.nVtcs / nFlat);
    idx = 1:E.flatStep:(E.flatStep * nFlat);
    f = b;
    f.name = 'prfcheckFlat';
    f.type = 1;
    f.data = zeros(E.flatDims);
    f.range = [0 1];
    f.clip = [0 1];
    % (isbase's validateCoordMap wants a flat's file-name fields: the surface's, and a name)
    cm = struct;
    cm.path = b.coordMap.path;
    cm.dims = b.coordMap.dims;
    cm.flatFileName = 'prfcheckFlat.off';
    cm.innerCoordsFileName = b.coordMap.innerCoordsFileName;
    cm.outerCoordsFileName = b.coordMap.outerCoordsFileName;
    cm.curvFileName = b.coordMap.curvFileName;
    cm.anatFileName = b.coordMap.anatFileName;
    cm.innerCoords = reshape(b.coordMap.innerVtcs(idx, :), [E.flatDims 1 3]);
    cm.outerCoords = reshape(b.coordMap.outerVtcs(idx, :), [E.flatDims 1 3]);
    f.coordMap = cm;
    v = viewSet(v, 'newBase', f);
    flatNum = viewGet(v, 'baseNum', 'prfcheckFlat');
    E.flatType = viewGet(v, 'baseType', flatNum);
    E.base2scanFlat = viewGet(v, 'base2scan', 1, 'Raw', flatNum);
    E.baseNames = viewGet(v, 'baseNames');
    E.cases{end+1} = restrictionCase(v, 'Base: prfcheckFlat', []);
    E.cases{end+1} = restrictionCase(v, 'Base: ALL', []);
    flatCase = E.cases{end-1};
    if isempty(flatCase.error)
      lin = sub2ind(E.scanDims, flatCase.x, flatCase.y, flatCase.z);
      E.cases{end+1} = restrictionCase(v, 'Base: prfcheckFlat', lin(1:min(25, numel(lin))));
    end
    v = viewSet(v, 'deleteBase', flatNum);
  catch err
    E.flatError = err.message;
    E.flatStack = err.stack;
  end
  v = viewSet(v, 'deleteBase', viewGet(v, 'baseNum', surfaceName));
catch err
  E.error = err.message;
  E.stack = err.stack;
end
ref.restriction = E;
fprintf('(prf_check) part E done (%.1f s)\n', toc(tTotal));

ref.questions = gPrfCheck.questions;
ref.warnings = gPrfCheck.warnings;
ref.elapsedSeconds = toc(tTotal);
cd(origDir);
try
  deleteView(viewGet(viewNum, 'view'));
catch
end
clear global MLR
outName = fullfile(thisDir, 'reference_prf.mat');
% plain save (v7, compressed): mrpytools cannot read HDF5/-v7.3 files
save(outName, 'ref', '-v7');
fprintf('(prf_check) wrote %s (%.1f min)\n', outName, toc(tTotal) / 60);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function r = imageInfo(st, keepImage)
% a stim struct: sizes, class and checksums of im (the image itself when keepImage, as logical)
r = struct;
r.imSize = size(st.im);
r.imClass = class(st.im);
im = double(st.im);
r.imSum = sum(im(:));
w = reshape(1:numel(im), size(im));
r.imWeighted = sum(im(:) .* mod(w(:), 9973));
r.frameSums = squeeze(sum(sum(im, 1), 2))';
r.t = st.t;
r.x = st.x;
r.y = st.y;
if keepImage
  r.im = logical(st.im);
  r.imValues = unique(st.im(:))';
end

function p = mglParams()
names = {'visualAngleCalibProportion', 'visualAngleSquarePixels', 'visualAngleScale', ...
         'deviceWidth', 'deviceHeight', 'screenWidth', 'screenHeight', 'xDeviceToPixels', ...
         'yDeviceToPixels'};
p = struct;
for i = 1:numel(names)
  try
    p.(names{i}) = mglGetParam(names{i});
  catch
    p.(names{i}) = [];
  end
end

function r = redrawRun(r, keepImage)
% MATLAB's redraw of r.stimfile (pRFGetStimImageFromStimfile with recomputeStimImage, which
% opens an mgl window and closes it when done): the mgl parameters before and after, the image
% (imageInfo; the image itself when keepImage) or the error with its stack -- after which the
% frame grab is ended and mgl closed, so that the next redraw starts clean -- and the distinct
% lines it printed (mglFrameGrab prints the size of each frame it grabs)
r.redrawError = '';
r.redrawPrinted = '';
txt = '';
try
  r.mglBefore = mglParams();
  % (redrawCall returns pRFGetStimImageFromStimfile's error instead of throwing it: evalc loses
  % everything it captured when the expression throws)
  [txt, st, e] = evalc('redrawCall(r.stimfile)');
  if ~isempty(e), rethrow(e); end
  r.mglAfter = mglParams();
  if isempty(st)
    r.redrawError = 'empty result';
  else
    r.redraw = imageInfo(st, keepImage);
  end
catch err
  r.redrawError = err.message;
  r.redrawStack = err.stack;
  try, evalc('mglFrameGrab(''end'')'); catch, end
  try, mglClose; catch, end
end
r.redrawPrinted = distinctLines(txt);

function [st, err] = redrawCall(stimfile)
% part A's redraw, its error returned (not thrown)
st = [];
err = [];
try
  st = pRFGetStimImageFromStimfile(stimfile, 'recomputeStimImage=1', 'saveStimImage=0', ...
                                   'yFlip=1', 'verbose=0');
catch err
end

function txt = distinctLines(txt)
% the distinct lines of a printed text, in order (at most 4000 characters)
if isempty(txt), txt = ''; return, end
parts = strsplit(txt, newline);
parts = parts(~cellfun(@isempty, strtrim(parts)));
[~, first] = unique(parts, 'stable');
txt = strjoin(reshape(parts(first), 1, []), newline);
if numel(txt) > 4000, txt = txt(1:4000); end

function s = startDisppercent
% one disppercent started and ended, as any mrLoadRet call before pRF.m would have done: the
% global gDisppercent then has the fields pRFFit.m's bare disppercent(i/n) reads (mrTools' and
% mgl's disppercent share that global; which one runs is recorded)
s = struct('which', which('disppercent'), 'error', '');
try
  disppercent(-inf, '(prf_check) disppercent started');
  disppercent(inf);
catch err
  s.error = err.message;
end

function c = stimCellCase(v, groupName, scanNum)
% pRFFit's first call as pRF.m makes it (quick prefit): the stim cell, concatInfo, paramsInfo
c = struct('group', groupName, 'scan', scanNum, 'error', '');
try
  clear global gpRFFitStimImage
  v = viewSet(v, 'curGroup', groupName);
  % ([v d] = pRF(...): with justGetParams the params are its SECOND output)
  [~, params] = pRF(v, [], 'justGetParams=1', 'defaultParams=1', sprintf('scanList=%i', scanNum));
  params.pRFFit.quickPrefit = 1;
  params.pRFFit.verbose = 0;
  params = defaultReconcileParams([], params);
  c.printed = evalc('fit = pRFFit(v, scanNum, [], [], [], ''fitTypeParams'', params.pRFFit, ''returnPrefit'', true)');
  c.runs = cell(1, numel(fit.stim));
  for i = 1:numel(fit.stim)
    c.runs{i} = imageInfo(fit.stim{i}, false);
  end
  c.concatInfo = fit.concatInfo;
  c.paramsInfo = fit.paramsInfo;
  c.stimXSize = size(fit.stimX);
  c.stimT = fit.stimT;
  c.prefitN = fit.prefit.n;
  c.prefitResponseSize = size(fit.prefit.modelResponse);
catch err
  c.error = err.message;
  c.stack = err.stack;
end

function c = guiCase(fun)
% a pRFGUI call: the dialogs the stand-ins saw, the scans asked, what it returned
global gPrfCheck
gPrfCheck.dialogs = {};
gPrfCheck.buttons = {};
c = struct('error', '');
try
  c.printed = evalc('p = fun();');
  c.params = p;
catch err
  c.error = err.message;
  c.stack = err.stack;
end
c.dialogs = gPrfCheck.dialogs;
c.buttons = gPrfCheck.buttons;

function [vox, r2sel] = chooseVoxels(sessionDir, n)
% the n voxels with the highest r2 of pRFNext's analysis (read only)
a = load(fullfile(sessionDir, 'Concatenation', 'pRFNextAnal', 'pRFNext.mat'));
fn = fieldnames(a);
an = a.(fn{1});
r2 = an.overlays(1).data{1};
r2(isnan(r2)) = -inf;
[vals, idx] = sort(r2(:), 'descend');
idx = idx(1:n);
[x, y, z] = ind2sub(size(r2), idx);
vox = [x y z];
r2sel = vals(1:n);

function c = driverCase(viewNum, groupName, scanNum, vox)
% pRF.m on a ROI of the voxels (saveAnalysis is the recorder stand-in)
global gPrfCheck
c = struct('group', groupName, 'scan', scanNum, 'error', '');
try
  clear global gpRFFitStimImage gpRFFitTypeParams canonIdx
  gPrfCheck.saves = {};
  v = viewGet(viewNum, 'view');
  v = viewSet(v, 'curGroup', groupName);
  roi = makeEmptyROI(v, 'scanNum', scanNum, 'groupNum', groupName);
  roi.name = 'prfcheck';
  roi.coords = [vox'; ones(1, size(vox, 1))];
  v = viewSet(v, 'newROI', roi, 1);
  c.roiNamesBefore = viewGet(v, 'roiNames');
  % ([v d] = pRF(...): with justGetParams the params are its SECOND output)
  [~, params] = pRF(v, [], 'justGetParams=1', 'defaultParams=1', sprintf('scanList=%i', scanNum));
  params.restrict = 'ROI: prfcheck';
  params.saveName = ['prfcheck_' groupName];
  params.pRFFit.quickPrefit = 1;
  params.pRFFit.verbose = 0;
  c.params = params;
  c.printed = evalc('[v, d] = pRF(v, params);');
  c.d = dRecord(d);
  a = viewGet(v, 'analysis');
  c.analysis = analysisRecord(a, viewGet(v, 'scanDims', scanNum), scanNum);
  c.roiNamesAfter = viewGet(v, 'roiNames');
  c.saves = gPrfCheck.saves;
catch err
  c.error = err.message;
  c.stack = err.stack;
end

function c = restrictionCase(v, restrict, computed)
% getVoxelRestrictionCopy(v, params, 1) for params.restrict = restrict (group Raw), with
% params.computedVoxels{1} = computed when not empty
c = struct('restrict', restrict, 'error', '', 'computed', computed);
try
  p = struct('groupName', 'Raw', 'restrict', restrict);
  if ~isempty(computed)
    p.computedVoxels = {computed};
  end
  c.printed = evalc('[x, y, z] = getVoxelRestrictionCopy(v, p, 1);');
  c.x = x;
  c.y = y;
  c.z = z;
catch err
  c.error = err.message;
  c.stack = err.stack;
end

function [x y z] = getVoxelRestrictionCopy(v,params,scanNum)
% pRF.m's getVoxelRestriction (gru/plugins/pRFv2/pRF.m:350-439), copied as it is (a local
% function of pRF.m cannot be called from outside); only its 'keyboard' for an unknown
% restriction is an error here
x = [];y = [];z = [];

if strncmp(params.restrict,'Base: ',6)
  % get the base name
  baseName = params.restrict(7:end);
  baseNums = [];
  if strcmp(baseName,'ALL')
    for iBase = 1:viewGet(v,'numBase')
      % if the base is a surface or flat then add to the list
      if any(viewGet(v,'baseType',iBase) == [1 2])
	baseNums(end+1) = iBase;
      end
    end
  else
    baseNums = viewGet(v,'baseNum',baseName);
  end
  % cycle through all bases that we are going to run on
  scanCoords = [];
  for iBase = 1:length(baseNums)
    % get the baseNum
    baseNum = baseNums(iBase);
    if isempty(baseNum)
      disp(sprintf('(pRF) Could not find base to restrict to: %s',params.restrict));
      continue
    end
    % get the base
    base = viewGet(v,'base',baseNum);
    if isempty(base)
      disp(sprintf('(pRF) Could not find base to restrict to: %s',params.restrict));
      return;
    end
    % if flat or surface
    if any(base.type == [1 2])
      % get base coordinates from the coordMap
      for corticalDepth = 0:0.1:1
	if base.type == 1
	  % flat map
	  baseCoords = (base.coordMap.innerCoords + corticalDepth * (base.coordMap.outerCoords-base.coordMap.innerCoords));
	  baseCoords = reshape(baseCoords,prod(size(base.data)),3)';
	else
	  % surface
	  baseCoords = (base.coordMap.innerVtcs + corticalDepth * (base.coordMap.outerVtcs-base.coordMap.innerVtcs))';
	end
	% convert to 4xn array
	baseCoords(4,:) = 1;
	% and convert to scan coordinates
	base2scan = viewGet(v,'base2scan',scanNum,params.groupName,baseNum);
	scanCoords = [scanCoords round(base2scan*baseCoords)];
      end
    end
  end
  % check against scandims
  scanDims = viewGet(v,'scanDims',scanNum,params.groupName);
  scanCoords = mrSub2ind(scanDims,scanCoords(1,:),scanCoords(2,:),scanCoords(3,:));
  % remove duplicates and nans
  scanCoords = scanCoords(~isnan(scanCoords));
  scanCoords = unique(scanCoords);
  % convert back to x,y,z coordinates
  [x y z] = ind2sub(scanDims,scanCoords);
elseif strncmp(params.restrict,'ROI: ',5)
  % get the roi name
  roiName = params.restrict(6:end);
  scanCoords = getROICoordinates(v,roiName,scanNum,params.groupName,'straightXform=1');
  if isempty(scanCoords),return,end
  x = scanCoords(1,:);y = scanCoords(2,:);z = scanCoords(3,:);
elseif strncmp(params.restrict,'None',4)
  scanDims = viewGet(v,'scanDims',scanNum,params.groupName);
  [x y z]  = ndgrid(1:scanDims(1),1:scanDims(2),1:scanDims(3));
  x = x(:);y = y(:);z = z(:);
else
  error('(prf_check) getVoxelRestriction: unknown restriction %s (pRF.m stops in keyboard)', params.restrict);
end

%check if we have already computed Voxels
if isfield(params,'computedVoxels') && (length(params.computedVoxels)>=scanNum) && ~isempty(params.computedVoxels{scanNum})
  % get scan dims
  scanDims = viewGet(v,'scanDims',scanNum,params.groupName);
  % convert x, y, z to linear coords
  linearCoords = sub2ind(scanDims,x,y,z);
  % get new ones
  newLinearCoords = setdiff(linearCoords,params.computedVoxels{scanNum});
  if length(newLinearCoords) ~= length(linearCoords)
    % show what we are doing
    disp(sprintf('(pRF) Dropping %i voxels that have been already computed',length(linearCoords)-length(newLinearCoords)));
    % convert back to x, y, z
    [x y z] = ind2sub(scanDims,newLinearCoords);
  end
end

function r = dRecord(d)
r = struct;
if isempty(d), return, end
if iscell(d), d = d{end}; end
names = fieldnames(d);
r.fieldNames = names';
for i = 1:numel(names)
  if strcmp(names{i}, 'stim')
    r.stimRuns = numel(d.stim);
    r.stimSizes = cellfun(@(s) size(s.im), d.stim, 'UniformOutput', false);
  else
    r.(names{i}) = d.(names{i});
  end
end

function r = analysisRecord(a, scanDims, scanNum)
r = struct;
names = fieldnames(a);
r.fieldNames = names';
for i = 1:numel(names)
  if ~any(strcmp(names{i}, {'overlays', 'd'}))
    r.(names{i}) = a.(names{i});
  end
end
dd = a.d{scanNum};
lin = dd.linearCoords;
r.linearCoords = lin;
r.overlays = cell(1, numel(a.overlays));
for k = 1:numel(a.overlays)
  o = a.overlays(k);
  q = struct;
  of = fieldnames(o);
  q.fieldNames = of';
  for j = 1:numel(of)
    if ~strcmp(of{j}, 'data') && ~strcmp(of{j}, 'params')
      q.(of{j}) = o.(of{j});
    end
  end
  data = o.data{scanNum};
  q.dataSize = size(data);
  q.valuesAtVoxels = data(lin);
  q.nNonNaN = sum(~isnan(data(:)));
  q.params = o.params{scanNum};
  r.overlays{k} = q;
end
r.d = dRecord(dd);

function f = harvestFigure(fig)
% the figure's axes, top to bottom then left to right: title, labels, limits, lines, images,
% rectangles
axs = findobj(fig, 'Type', 'axes');
pos = zeros(numel(axs), 4);
for i = 1:numel(axs)
  pos(i, :) = get(axs(i), 'Position');
end
[~, order] = sortrows([-pos(:, 2) pos(:, 1)]);
axs = axs(order);
f = struct('axes', {cell(1, numel(axs))}, 'name', get(fig, 'Name'), ...
           'motionFcn', func2str2(get(fig, 'WindowButtonMotionFcn')));
for i = 1:numel(axs)
  ax = axs(i);
  A = struct;
  A.position = get(ax, 'Position');
  A.title = get(get(ax, 'Title'), 'String');
  A.xlabel = get(get(ax, 'XLabel'), 'String');
  A.ylabel = get(get(ax, 'YLabel'), 'String');
  A.xlim = get(ax, 'XLim');
  A.ylim = get(ax, 'YLim');
  A.ydir = char(get(ax, 'YDir'));
  lines = flipud(findobj(ax, 'Type', 'line'));
  A.lines = cell(1, numel(lines));
  for k = 1:numel(lines)
    L = lines(k);
    A.lines{k} = struct('x', get(L, 'XData'), 'y', get(L, 'YData'), 'color', get(L, 'Color'), ...
                        'lineStyle', char(get(L, 'LineStyle')), 'marker', char(get(L, 'Marker')));
  end
  ims = flipud(findobj(ax, 'Type', 'image'));
  A.images = cell(1, numel(ims));
  for k = 1:numel(ims)
    cd = double(get(ims(k), 'CData'));
    A.images{k} = struct('size', size(cd), 'xdata', get(ims(k), 'XData'), ...
                         'ydata', get(ims(k), 'YData'), 'sum', sum(cd(:)), ...
                         'cdata', cd);
  end
  rects = findobj(ax, 'Type', 'rectangle');
  A.rectangles = cell(1, numel(rects));
  for k = 1:numel(rects)
    A.rectangles{k} = struct('position', get(rects(k), 'Position'), ...
                             'faceColor', get(rects(k), 'FaceColor'));
  end
  f.axes{i} = A;
end

function s = func2str2(f)
if isa(f, 'function_handle')
  s = func2str(f);
elseif ischar(f)
  s = f;
else
  s = '';
end

function w = whichAll()
names = {'pRF', 'pRFFit', 'pRFGUI', 'pRFPlot', 'pRFGetStimImageFromStimfile', ...
         'pRFMergeParams', 'saveAnalysis', 'mrParamsDialog', 'mglOpen', 'mglFrameGrab', ...
         'mglPolygon', 'mglFillOval', 'mglVisualAngleCoordinates'};
w = struct;
for i = 1:numel(names)
  w.(names{i}) = which(names{i});
end

function usePaths(pRFv2Dir, standInDir)
addpath(genpath(pRFv2Dir), '-begin');
addpath(standInDir, '-begin');
rehash path
if ~strcmp(fileparts(which('pRF')), pRFv2Dir)
  error('(prf_check) which(''pRF'') is %s, not pRFv2''s (%s)', which('pRF'), pRFv2Dir);
end

function p = absPath(p)
if strncmp(p, '~', 1)
  p = fullfile(getenv('HOME'), p(2:end));
end
if exist(p, 'dir')
  old = pwd;
  cd(p);
  p = pwd;
  cd(old);
end

function writeLines(f, lines)
fid = fopen(f, 'w');
fprintf(fid, '%s\n', lines{:});
fclose(fid);

function writeStandIns(d)
mkdir(d);
writeLines(fullfile(d, 'mrParamsDialog.m'), {
  'function [params, params2] = mrParamsDialog(paramsInfo, titleString, varargin)'
  '% prf_check''s stand-in: records the dialog (callbacks as text), answers its defaults'
  'global gPrfCheck'
  'params2 = [];'
  'if nargin < 2, titleString = ''''; end'
  'rows = cell(1, numel(paramsInfo));'
  'for i = 1:numel(paramsInfo)'
  '  row = paramsInfo{i};'
  '  for j = 1:numel(row)'
  '    if isa(row{j}, ''function_handle''), row{j} = [''@'' func2str(row{j})]; end'
  '    if isstruct(row{j}) || isobject(row{j}), row{j} = class(row{j}); end'
  '  end'
  '  rows{i} = row;'
  'end'
  'gPrfCheck.dialogs{end+1} = struct(''title'', titleString, ''rows'', {rows});'
  'params = mrParamsDefault(paramsInfo);'});
writeLines(fullfile(d, 'buttondlg.m'), {
  'function reply = buttondlg(headerStr, optionStr, defaultValue)'
  '% prf_check''s stand-in: selectScans'' list; answers the first entry'
  'global gPrfCheck'
  'gPrfCheck.buttons{end+1} = struct(''headerStr'', headerStr, ''optionStr'', {optionStr});'
  'reply = zeros(1, numel(optionStr));'
  'reply(1) = 1;'});
writeLines(fullfile(d, 'saveAnalysis.m'), {
  'function saveAnalysis(view, analysisName, confirm)'
  '% prf_check''s stand-in: records what pRF.m asks to save and writes nothing'
  'global gPrfCheck'
  'gPrfCheck.saves{end+1} = struct(''name'', analysisName, ''policy'', mrGetPref(''overwritePolicy''));'});
writeLines(fullfile(d, 'mrErrorDlg.m'), {
  'function mrErrorDlg(errstr, varargin)'
  '% prf_check''s stand-in: an error the case''s try/catch records'
  'error(''prf_check:mrErrorDlg'', ''%s'', errstr);'});
writeLines(fullfile(d, 'mrWarnDlg.m'), {
  'function mrWarnDlg(warnstr, varargin)'
  '% prf_check''s stand-in: noted'
  'global gPrfCheck'
  'gPrfCheck.warnings{end+1} = warnstr;'
  'disp(warnstr);'});
writeLines(fullfile(d, 'askuser.m'), {
  'function r = askuser(question, toAll, useDialog)'
  '% prf_check''s stand-in: noted, answers yes'
  'global gPrfCheck'
  'gPrfCheck.questions{end+1} = question;'
  'r = 1;'});
writeLines(fullfile(d, 'questdlg.m'), {
  'function r = questdlg(question, title, varargin)'
  '% prf_check''s stand-in: noted, answers the default (the last argument)'
  'global gPrfCheck'
  'gPrfCheck.questions{end+1} = question;'
  'r = varargin{end};'});
writeLines(fullfile(d, 'refreshMLRDisplay.m'), {
  'function [img, base, roi, overlays, altBase] = refreshMLRDisplay(viewNum)'
  '% prf_check''s stand-in: the view has no window to draw in'
  'img = []; base = []; roi = []; overlays = []; altBase = [];'});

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
if ~prefsExisted
  if isfile(prefsFile)
    delete(prefsFile);
    disp(sprintf('(prf_check) Deleted %s, which mrTools made during the check', prefsFile));
  end
  return
end
if ~isequal(readBytesIfFile(prefsFile), prefsBytes)
  fid = fopen(prefsFile, 'w');
  if fid == -1
    warning('(prf_check) Could not restore %s', prefsFile);
    return
  end
  fwrite(fid, prefsBytes, 'uint8');
  fclose(fid);
  disp(sprintf('(prf_check) Restored %s as it was before', prefsFile));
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

function before = setPoolAutoCreate(value)
% the Parallel Computing Toolbox's Pool.AutoCreate setting set to value; returns the setting
% before ([] when the toolbox is not installed: nothing to put back)
before = [];
try
  ps = parallel.Settings;
  before = logical(ps.Pool.AutoCreate);
  ps.Pool.AutoCreate = logical(value);
catch
end

function cleanUp(origDir, tmpDir, oldFigs, prefsFile, prefsExisted, prefsBytes, pathBefore, ...
                 noParallelBefore, autoCreateBefore)
global mlrNoParallel
cd(origDir);
try, mglClose; catch, end
closeNewFigures(oldFigs);
path(pathBefore);
clear mrParamsDialog buttondlg saveAnalysis mrErrorDlg mrWarnDlg askuser questdlg refreshMLRDisplay
restorePrefs(prefsFile, prefsExisted, prefsBytes);
mlrNoParallel = noParallelBefore;
if ~isempty(autoCreateBefore)
  setPoolAutoCreate(autoCreateBefore);
end
clear global mrDEFAULTS gPrfCheck gpRFFitStimImage gpRFFitTypeParams gpRFPlot gpRFPlotROI canonIdx
clear global MLR
if exist(tmpDir, 'dir')
  rmdir(tmpDir, 's');
end

function name = findOne(folder, pattern)
% the name of the one file in folder that matches pattern (a wildcard: '*_right_WM.img'); an error
% unless exactly one does
d = dir(fullfile(folder, pattern));
d = d(~[d.isdir]);
if numel(d) ~= 1
  error('(prf_check) %d files match %s in %s: exactly one expected', numel(d), pattern, folder);
end
name = d(1).name;
