function phase0_check(sessionDir, pyCopyDir)
% phase0_check.m
%
%   usage: phase0_check(sessionDir, [pyCopyDir])
%  purpose: MATLAB side of the mrpytools Phase 0 validation.
%
%   1) Dumps transforms and a few derived values computed by mrTools for the session in
%      sessionDir into  <this folder>/reference_phase0.mat . The Python test-suite compares
%      its own results against this file (tests/test_session_reference.py).
%
%   2) If pyCopyDir is given (a directory written by "mrpytools roundtrip sessionDir pyCopyDir"),
%      loads every .mat file from both directories and reports whether MATLAB sees identical
%      variables (isequaln), runs loadSession on the copy, and reads the re-written anatomy
%      images with cbiReadNifti and compares them with the originals.
%
%   Nothing in sessionDir is modified. ref.meta (referenceMeta.m) records the MATLAB version, the
%   mrTools commit, the date and the arguments for validation/reference_manifest.json.
%
%   example (the example session's folder, and a new folder for the copy; first, in the venv,
%   mrpytools roundtrip <example session> /tmp/mrpy_phase0_copy):
%     phase0_check('<example session>', '/tmp/mrpy_phase0_copy')

if nargin < 1, help phase0_check; return; end
metaArgs = {sessionDir};                      % the arguments as given, for ref.meta
if nargin >= 2, metaArgs{end+1} = pyCopyDir; end
sessionDir = expandHome(sessionDir);
thisDir = fileparts(mfilename('fullpath'));
origDir = pwd;
cleanup = onCleanup(@() cd(origDir));

%% ---------------------------------------------------------------- 1) reference values
cd(sessionDir);
clear global MLR
mrGlobals
v = newView;
[lv, viewSettings] = mlrLoadLastView(fullfile(sessionDir, 'mrLastView.mat'));
if isempty(lv)
  error('(phase0_check) could not load mrLastView.mat');
end
% install bases and ROIs from mrLastView (as mrOpenWindow does)
for b = 1:length(lv.baseVolumes)
  v = viewSet(v, 'newBase', lv.baseVolumes(b));
end
for r = 1:length(lv.ROIs)
  v = viewSet(v, 'newROI', lv.ROIs(r));
end
nGroups = viewGet(v, 'numberOfGroups');
nBases = viewGet(v, 'numBase');
nROIs = viewGet(v, 'numberOfROIs');

ref = struct;
ref.meta = referenceMeta(mfilename, metaArgs);
ref.groupNames = viewGet(v, 'groupNames');
ref.baseNames = viewGet(v, 'baseNames');
ref.roiNames = viewGet(v, 'roiNames');
ref.scan2mag = {}; ref.scan2tal = {}; ref.scanXform = {}; ref.scanSform = {};
ref.base2scan = {}; ref.scan2roi = {};
for g = 1:nGroups
  nScans = viewGet(v, 'nScans', g);
  for s = 1:nScans
    ref.scan2mag{g}{s} = viewGet(v, 'scan2mag', s, g);
    ref.scan2tal{g}{s} = viewGet(v, 'scan2tal', s, g);
    ref.scanXform{g}{s} = viewGet(v, 'scanXform', s, g);
    ref.scanSform{g}{s} = viewGet(v, 'scanSform', s, g);
    for b = 1:nBases
      v = viewSet(v, 'curBase', b);
      ref.base2scan{g}{s}{b} = viewGet(v, 'base2scan', s, g, b);
    end
    for r = 1:nROIs
      ref.scan2roi{g}{s}{r} = viewGet(v, 'scan2roi', r, s, g);
    end
  end
end
ref.base2mag = {}; ref.base2tal = {}; ref.baseXform = {}; ref.base2roi = {};
ref.defaultClip = {}; ref.permutationMatrix = {};
for b = 1:nBases
  v = viewSet(v, 'curBase', b);
  ref.base2mag{b} = viewGet(v, 'base2mag', b);
  ref.base2tal{b} = viewGet(v, 'base2tal', b);
  ref.baseXform{b} = viewGet(v, 'baseXform', b);
  for r = 1:nROIs
    ref.base2roi{b}{r} = viewGet(v, 'base2roi', r, b);
  end
  base = viewGet(v, 'base', b);
  ref.permutationMatrix{b} = getPermutationMatrix(base.hdr);
  % the clip isbase would assign by default
  [tf, b2] = isbase(rmfield(base, 'clip'));
  ref.defaultClip{b} = b2.clip;
end
ref.roi2mag = {}; ref.roi2tal = {};
for r = 1:nROIs
  ref.roi2mag{r} = viewGet(v, 'roi2mag', r);
  ref.roi2tal{r} = viewGet(v, 'roi2tal', r);
end
% header reads
ref.anatHeaders = {};
d = dir(fullfile(sessionDir, 'Anatomy', '*.hdr'));
d = [d; dir(fullfile(sessionDir, 'Anatomy', '*.nii'))];
for i = 1:length(d)
  h = cbiReadNiftiHeader(fullfile(sessionDir, 'Anatomy', d(i).name));
  ref.anatHeaders{i} = struct('name', d(i).name, 'qform44', h.qform44, 'sform44', h.sform44, ...
    'dim', h.dim, 'pixdim', h.pixdim);
end
% fixBadChars examples
ref.fixBadCharsIn = {'my roi-1.5', '1abc', 'a b(c)[d]', 'x/y=z^2', 'ok_name', 'a.b:c&d!e#f$g', ...
  'tilde~back`tick', 'q?r,s<t>u|v\w;x', 'A+B*C%D'};
ref.fixBadCharsOut = cellfun(@fixBadChars, ref.fixBadCharsIn, 'UniformOutput', false);
% colormaps
ref.jet256 = jet(256); ref.hot256 = hot(256); ref.hsv256 = hsv(256); ref.gray256 = gray(256);
ref.jet10 = jet(10); ref.hot10 = hot(10); ref.jet5 = jet(5);
ref.matlabVersion = version;
ref.mrLoadRetVersion = mrLoadRetVersion;

outFile = fullfile(thisDir, 'reference_phase0.mat');
save(outFile, 'ref', '-v7');
fprintf('(phase0_check) wrote %s\n', outFile);
deleteView(v);

%% ---------------------------------------------------------------- 2) python-written copy
if nargin < 2 || isempty(pyCopyDir), return; end
pyCopyDir = expandHome(pyCopyDir);
nFail = 0; nPass = 0;
files = findMatFiles(pyCopyDir, '');
for i = 1:length(files)
  rel = files{i};
  a = load(fullfile(sessionDir, rel));
  p = load(fullfile(pyCopyDir, rel));
  fa = fieldnames(a); fp = fieldnames(p);
  if ~isequal(sort(fa), sort(fp))
    fprintf('FAIL %s: variables differ\n', rel); nFail = nFail + 1; continue
  end
  ok = true;
  for k = 1:length(fa)
    va = stripHandles(a.(fa{k}));
    vp = stripHandles(p.(fa{k}));
    if ~isequaln(va, vp)
      ok = false;
      fprintf('FAIL %s: variable %s differs (%s)\n', rel, fa{k}, firstDifference(va, vp, fa{k}));
    end
  end
  if ok, nPass = nPass + 1; fprintf('ok   %s\n', rel); else nFail = nFail + 1; end
end
% loadSession on the copy
try
  [session, groups] = loadSession(pyCopyDir);
  fprintf('ok   loadSession on copy: %i groups\n', length(groups)); nPass = nPass + 1;
catch err
  fprintf('FAIL loadSession on copy: %s\n', err.message); nFail = nFail + 1;
end
% anatomy images
d = [dir(fullfile(pyCopyDir, 'Anatomy', '*.img')); dir(fullfile(pyCopyDir, 'Anatomy', '*.nii'))];
for i = 1:length(d)
  [da, ha] = cbiReadNifti(fullfile(sessionDir, 'Anatomy', d(i).name));
  [dp, hp] = cbiReadNifti(fullfile(pyCopyDir, 'Anatomy', d(i).name));
  same = isequaln(double(da), double(dp)) && isequal(ha.qform44, hp.qform44) && isequal(ha.sform44, hp.sform44);
  if same
    fprintf('ok   Anatomy/%s (data, qform, sform)\n', d(i).name); nPass = nPass + 1;
  else
    fprintf('FAIL Anatomy/%s: data equal %i, qform equal %i (max diff %g), sform equal %i\n', d(i).name, ...
      isequaln(double(da), double(dp)), isequal(ha.qform44, hp.qform44), ...
      max(abs(ha.qform44(:) - hp.qform44(:))), isequal(ha.sform44, hp.sform44));
    nFail = nFail + 1;
  end
end
fprintf('\n(phase0_check) %i passed, %i failed\n', nPass, nFail);

%% ---------------------------------------------------------------- helpers
function p = expandHome(p)
if ~isempty(p) && p(1) == '~'
  p = fullfile(getenv('HOME'), p(2:end));
end

function files = findMatFiles(root, rel)
files = {};
d = dir(fullfile(root, rel));
for i = 1:length(d)
  if any(strcmp(d(i).name, {'.', '..'})), continue, end
  r = fullfile(rel, d(i).name);
  if d(i).isdir
    files = [files findMatFiles(root, r)];
  elseif length(d(i).name) > 4 && strcmp(d(i).name(end-3:end), '.mat') && d(i).name(1) ~= '.'
    files{end+1} = r;
  end
end

function x = stripHandles(x)
% graphics handles (h, hROI) are written as [] by Python; blank them on both sides,
% and drop the figure number from views
if isstruct(x)
  for f = {'h', 'hROI'}
    if isfield(x, f{1})
      for j = 1:numel(x), x(j).(f{1}) = []; end
    end
  end
  fn = fieldnames(x);
  for j = 1:numel(x)
    for k = 1:length(fn)
      x(j).(fn{k}) = stripHandles(x(j).(fn{k}));
    end
  end
elseif iscell(x)
  for j = 1:numel(x), x{j} = stripHandles(x{j}); end
elseif isa(x, 'matlab.graphics.Graphics') || isa(x, 'handle')
  x = [];
end

function s = firstDifference(a, b, name)
s = '';
if ~strcmp(class(a), class(b))
  s = sprintf('%s: class %s vs %s', name, class(a), class(b)); return
end
if ~isequal(size(a), size(b))
  s = sprintf('%s: size %s vs %s', name, mat2str(size(a)), mat2str(size(b))); return
end
if isstruct(a)
  fa = fieldnames(a); fb = fieldnames(b);
  if ~isequal(sort(fa), sort(fb))
    s = sprintf('%s: fields differ', name); return
  end
  for j = 1:numel(a)
    for k = 1:length(fa)
      if ~isequaln(a(j).(fa{k}), b(j).(fa{k}))
        s = firstDifference(a(j).(fa{k}), b(j).(fa{k}), sprintf('%s(%i).%s', name, j, fa{k}));
        return
      end
    end
  end
elseif iscell(a)
  for j = 1:numel(a)
    if ~isequaln(a{j}, b{j})
      s = firstDifference(a{j}, b{j}, sprintf('%s{%i}', name, j)); return
    end
  end
else
  s = sprintf('%s: values differ', name);
end
