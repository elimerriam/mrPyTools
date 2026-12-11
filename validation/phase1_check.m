function phase1_check(sessionDir)
% phase1_check.m
%
%   usage: phase1_check(sessionDir)
%  purpose: MATLAB side of the mrpytools Phase 1 validation (view model, viewGet/viewSet,
%           loadAnat, mrLastView restore, mrInit). Writes <this folder>/reference_phase1.mat,
%           which tests/test_phase1_reference.py compares against.
%
%   1) Opens the session with mrOpenWindow (restoring mrLastView.mat, exactly as mrLoadRet
%      does), then runs the steps in phase1_steps.txt (viewSet calls, loadAnat) and at every
%      "dump" step records the viewGet calls listed in phase1_probes.txt. The window is then
%      deleted WITHOUT mrQuit, so mrLastView.mat is not saved and the session is not modified.
%      (Like every mrLoadRet start, mrOpenWindow resets the importROIPath preference with
%      mrSetPref, which saves your mrDefaults file.)
%
%   2) Creates a small synthetic session in <this folder>/out/mrinit (Raw/TSeries with three
%      images, Etc with two mgl stimfiles), gets mrInit's default parameters, sets a few, and
%      runs mrInit. mrReadme asks "Readme.txt already exists. Do you want to create a new
%      file called Readme.txt?" -- answer y (MATLAB's exist() finds mrTools/readme.txt on the
%      path; there is no Readme in the new folder), then "Do you want to append any notes?"
%      -- answer n.
%      (mrInit saves mrSession.mat with your default MAT-file version; if that is set to v7.3
%      in Preferences > General > MAT-Files, set it to v7 for this run.)
%      The Python test re-runs mrInit on a copy of the same files and compares mrSession.mat
%      and Readme.txt.
%
%   ref.meta (referenceMeta.m) records the MATLAB version, the mrTools commit, the date and the
%   arguments for validation/reference_manifest.json.
%
%   example (the example session's folder):
%     addpath ~/proj/mrPyTools/validation
%     phase1_check('<example session>')

if nargin < 1, help phase1_check; return; end
metaArgs = {sessionDir};                      % the argument as given, for ref.meta
sessionDir = expandHome(sessionDir);
thisDir = fileparts(mfilename('fullpath'));
origDir = pwd;
cleanupDir = onCleanup(@() cd(origDir));

probes = readSpec(fullfile(thisDir, 'phase1_probes.txt'));
steps = readSpec(fullfile(thisDir, 'phase1_steps.txt'));

ref = struct;
ref.meta = referenceMeta(mfilename, metaArgs);
ref.matlabVersion = version;
ref.mrLoadRetVersion = mrLoadRetVersion;
ref.date = datestr(now);
ref.probeLabels = cellfun(@(p) tokensToLabel(p), probes, 'UniformOutput', false);

ref.selectedPlugins = mrGetPref('selectedPlugins');
% preferences that set mrInit's defaults (the Python test applies the same values)
ref.prefs.magnet = mrGetPref('magnet');
ref.prefs.coil = mrGetPref('coil');
ref.prefs.pulseSequence = mrGetPref('pulseSequence');
ref.verbose = mrGetPref('verbose');

%% ---------------------------------------------------------------- 1) view sequence
global MLR
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(phase1_check) Please quit mrLoadRet first (mrQuit), then run phase1_check again.');
end
cd(sessionDir);
clear global MLR
oldFigs = findall(0, 'Type', 'figure');
try
  v = mrOpenWindow('Volume', 'mrLastView.mat');
catch err
  % never leave a window whose close button would run mrQuit (which saves mrLastView.mat)
  newFigs = setdiff(findall(0, 'Type', 'figure'), oldFigs);
  for f = newFigs(:)', closeWithoutSaving(f); end
  rethrow(err);
end
if isempty(v), error('(phase1_check) mrOpenWindow failed'); end
fig = viewGet(v, 'figNum');
% disconnect mrQuit from the close button right away: closing the window during the run must
% not save mrLastView.mat. (Do not use the window's menus while this runs.)
set(fig, 'CloseRequestFcn', 'closereq');
cleanupFig = onCleanup(@() closeWithoutSaving(fig));
ref.homeDir = viewGet(v, 'homeDir');

ref.dumpLabels = {}; ref.dumps = {};
ref.getLabels = {}; ref.gets = {};
ref.stepErrors = cell(0, 2);  % {stepNumber, message} for set/loadAnat steps that errored
for n = 1:length(steps)
  s = steps{n};
  kind = s{1};
  switch kind
    case 'dump'
      vals = cell(1, length(probes));
      for i = 1:length(probes)
        p = probes{i};
        vals{i} = safeGet(v, p{1}, p(2:end));
      end
      ref.dumpLabels{end+1} = s{2};
      ref.dumps{end+1} = vals;
      fprintf('(phase1_check) dump %s\n', s{2});
    case 'get'
      ref.getLabels{end+1} = s{2};
      ref.gets{end+1} = safeGet(v, s{3}, s(4:end));
    case 'set'
      try
        args = s(3:end);
        v = viewSet(v, s{2}, args{:});
      catch err
        ref.stepErrors(end+1, :) = {n, err.message};
        fprintf('(phase1_check) step %i (set %s) errored: %s\n', n, s{2}, err.message);
      end
    case 'loadAnat'
      try
        if length(s) > 2
          v = loadAnat(v, s{2}, s{3});
        else
          v = loadAnat(v, s{2});
        end
      catch err
        ref.stepErrors(end+1, :) = {n, err.message};
        fprintf('(phase1_check) step %i (loadAnat %s) errored: %s\n', n, s{2}, err.message);
      end
    otherwise
      error('(phase1_check) unknown step %s', kind);
  end
end
clear cleanupFig          % closes the window (without mrQuit) and clears MLR
outFile = fullfile(thisDir, 'reference_phase1.mat');
save(outFile, 'ref', '-v7');  % part 1 is kept even if part 2 fails

%% ---------------------------------------------------------------- 2) mrInit
initDir = fullfile(thisDir, 'out', 'mrinit');
if isdir(initDir), rmdir(initDir, 's'); end
mkdir(fullfile(initDir, 'Raw', 'TSeries'));
mkdir(fullfile(initDir, 'Etc'));
tsDir = fullfile(initDir, 'Raw', 'TSeries');
writeSynthetic(fullfile(tsDir, 'run01.nii'), [8 8 4 10], 1.5, 10);    % mm + s
writeSynthetic(fullfile(tsDir, 'run02.hdr'), [8 8 4 12], 2000, 18);   % mm + ms
writeSynthetic(fullfile(tsDir, 'anat.nii'), [8 8 4], 0, 10);          % 3-D
% two synthetic mgl stimfiles (yymmdd_stimNN.mat, the names mrInit looks for; invented dates)
myscreen = struct('volnum', 10, 'starttime', '04-Dec-2026 10:00:00', 'endtime', '04-Dec-2026 10:01:39');
save(fullfile(initDir, 'Etc', '261204_stim01.mat'), 'myscreen', '-v7');
myscreen = struct('volnum', 12, 'starttime', '04-Dec-2026 10:03:39');
save(fullfile(initDir, 'Etc', '261204_stim02.mat'), 'myscreen', '-v7');

cd(initDir);
[sp, gp] = mrInit([], [], 'justGetParams=1', 'defaultParams=1');
ref.mrInit.defaultSessionParams = stripParamInfo(sp);
ref.mrInit.defaultGroupParams = stripParamInfo(gp);
sp.description = 'phase1 check';
sp.subject = 's01';
sp.operator = 'mrpytools';
sp.pulseSequenceText = 'synthetic';
gp.description = {'anatomy', 'cw', 'ccw'};
gp.junkFrames = [0 2 1];
gp.nFrames = gp.totalFrames - gp.junkFrames;
ref.mrInit.usedSessionParams = stripParamInfo(sp);
ref.mrInit.usedGroupParams = stripParamInfo(gp);
fprintf(['\n(phase1_check) running mrInit. Answer y to "Readme.txt already exists. Do you want to ' ...
  'create a new file called Readme.txt?" and n to "Do you want to append any notes?"\n\n']);
mrInit(sp, gp, 'makeReadme=1');
l = load(fullfile(initDir, 'mrSession.mat'));
ref.mrInit.session = l.session;
ref.mrInit.groups = l.groups;
ref.mrInit.readme = fileread(fullfile(initDir, 'Readme.txt'));
cd(origDir);

save(outFile, 'ref', '-v7');
fprintf('(phase1_check) wrote %s\n', outFile);
fprintf('(phase1_check) %i dumps x %i probes, %i step errors. Now run pytest in ~/proj/mrPyTools.\n', ...
  length(ref.dumps), length(probes), size(ref.stepErrors, 1));

%% ---------------------------------------------------------------- helpers
function p = expandHome(p)
if ~isempty(p) && p(1) == '~'
  p = fullfile(getenv('HOME'), p(2:end));
end

function specs = readSpec(filename)
% one cell of parsed tokens per non-comment line (same grammar as tests/_phase1.py)
txt = fileread(filename);
lines = regexp(txt, '\r?\n', 'split');
specs = {};
for i = 1:length(lines)
  l = lines{i};
  k = strfind(l, '#');
  if ~isempty(k), l = l(1:k(1)-1); end
  l = strtrim(l);
  if isempty(l), continue, end
  toks = regexp(l, '"[^"]*"|\S+', 'match');
  specs{end+1} = cellfun(@parseToken, toks, 'UniformOutput', false);
end

function val = parseToken(t)
if t(1) == '"'
  val = t(2:end-1);
elseif strcmp(t, '[]')
  val = [];
elseif t(1) == '['
  val = str2num(t);
else
  val = str2double(t);
  if isnan(val), val = t; end
end

function label = tokensToLabel(p)
parts = cell(1, length(p));
for i = 1:length(p)
  if ischar(p{i}), parts{i} = p{i}; else, parts{i} = mat2str(p{i}); end
end
label = strjoin(parts, ' ');

function val = safeGet(v, param, args)
try
  val = sanitize(viewGet(v, param, args{:}));
catch err
  val = ['__ERROR__: ' err.message];
end

function x = sanitize(x)
% graphics handles -> [], function handles -> their names (both sides compare those)
if isa(x, 'function_handle')
  x = func2str(x);
elseif isa(x, 'matlab.graphics.Graphics')
  x = [];
elseif isstruct(x)
  fn = fieldnames(x);
  for j = 1:numel(x)
    for k = 1:length(fn)
      x(j).(fn{k}) = sanitize(x(j).(fn{k}));
    end
  end
elseif iscell(x)
  for j = 1:numel(x), x{j} = sanitize(x{j}); end
end

function closeWithoutSaving(fig)
% delete the mrLoadRet window without its CloseRequestFcn (mrQuit, which saves mrLastView)
try
  if ~isempty(fig) && ishandle(fig)
    set(fig, 'CloseRequestFcn', 'closereq');
    delete(fig);
  end
catch
end
clear global MLR

function s = stripParamInfo(s)
if isfield(s, 'paramInfo'), s = rmfield(s, 'paramInfo'); end
s = sanitize(s);

function writeSynthetic(filename, dims, tr, xyztUnits)
% small float32 image with qform = sform = diag([2 2 3]) + offset; pixdim(5) = tr
data = reshape(0:prod(dims)-1, dims);
hdr = cbiCreateNiftiHeader(single(data));
xform = [2 0 0 -7; 0 2 0 -7; 0 0 3 -4.5; 0 0 0 1];
hdr = cbiSetNiftiQform(hdr, xform);
hdr = cbiSetNiftiSform(hdr, xform);
if length(dims) > 3, hdr.pixdim(5) = tr; end
hdr.xyzt_units = xyztUnits;
cbiWriteNifti(filename, single(data), hdr, 'float32');
