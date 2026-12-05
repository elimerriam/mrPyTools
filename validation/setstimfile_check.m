function setstimfile_check
% setstimfile_check.m
%
%   usage: setstimfile_check
%  purpose: MATLAB side of the validation of setStimfile (the lab's gru/mrTools/setStimfile.m),
%           of groupInfo's printout (mrLoadRet/File/groupInfo.m) and of scanInfo's dialog rows
%           (mrLoadRet/File/scanInfo.m, Edit > Scan > Info), ported on 2026-12-05
%           (src/mrpytools/edit/setstimfile.py, edit/info.py group_info_lines and
%           scan_info_fields; docs/differences.md, "setStimfile: linking stimfiles to scans").
%           Writes <this folder>/reference_setstimfile.mat for
%           tests/test_setstimfile_reference.py, and the synthetic sessions it ran on into <this
%           folder>/out/setstimfile/ (made new at each run), which the Python test copies:
%           session/ -- four tiny runs (10, 12, 8 and 6 frames, written with cbiWriteNifti) made a
%           session by mrInit with its default parameters, the descriptions and scan 2's 2 junk
%           frames set as phase1_check sets them; its mrSession.mat as mrInit made it, saved
%           again with -v7; Etc left empty --, stimfiles/ (every file a case puts into Etc:
%           mgl-like stimfiles holding myscreen with volnum, starttime and endtime, one named
%           with a 1-character and one with a 7-character prefix, two without myscreen, one that
%           is no MAT-file, an event-times file (mylog), two that are no stimfiles) and
%           scaninfo/ (part C's session).
%           A. groupInfo('Raw'), groupInfo('Raw',1), groupInfo(1), groupInfo('NoSuchGroup') and
%              groupInfo(5) with no stimfile linked, groupInfo('Raw') and groupInfo('Raw',1) with
%              three linked (viewSet stimFileName), each printout captured by evalc;
%           B. setStimfile driven by scripted answers, one case at a time, each from the session
%              as mrInit made it with the case's files in Etc and its links set first (viewSet
%              stimFileName): MATLAB's input is shadowed by an input.m that the script writes into
%              the folder setStimfile runs in (the current folder comes first on MATLAB's search
%              path; rehash after writing it; deleted after the case) -- it returns the case's
%              answers in turn, prints each prompt with its answer as the terminal shows them, and
%              raises an error when the answers run out, so that no case waits for the keyboard;
%              recorded: the whole printout (evalc), the error with its stack, the prompts asked,
%              and the stimFileName of each scan in mrSession.mat afterwards. The cases: the start
%              accepted, a new association, the start from existing links (with and without an
%              extension, one not in Etc), links that are no listed stimfile (a stimfile in a
%              folder of Etc, a full path, an event-times file), Enter, a typo, a number no
%              stimfile has, arrays too short and too long, MATLAB's forms of an array, 'Y' then
%              'yes', q, a stimfile without myscreen after and before the others, one that is no
%              MAT-file, names with a prefix of 1 and of 7 characters, two stimfiles with one
%              number (the start accepted; a scan linked to another file typed the shared
%              number), no stimfile, no mrSession.mat.
%           C. scanInfo(scanNum, groupNum) with one output (mrParamsDefault of its dialog rows,
%              whose paramInfo field holds the rows themselves) for every scan of scaninfo/: a
%              copy of session/ with Raw scan 1 linked to one stimfile, scan 3 to five (a cell, as
%              a copied scan keeps them) and scan 4 to one, and a group MotionComp made with
%              saveNewTSeries -- a scan of Raw scan 1 (its stimfile through its original) whose
%              mat file holds params with numeric, text, logical, cell, struct and ignored fields,
%              and a concatenation-like scan of Raw scans 1 and 4 --; its mrSession.mat saved
%              again with -v7.
%           Never touches your data: it writes only into <this folder>/out/setstimfile/, the
%           reference and a temporary folder of its own (tempname: the stand-ins for input and
%           mrErrorDlg), which it deletes at the end; ~/.mrDefaults.mat is put back as it was
%           (deleted if the run made it) and the preferences in memory cleared, the MATLAB path
%           too. mrErrorDlg raises during the run (a stand-in in that temporary folder: mrTools'
%           own stops in the debugger when the verbose preference is 'No').
%           setStimfile is in the lab's gru repository, not in mrTools: when it is not on the
%           path the script adds <proj>/gru/mrTools for the run (beside mrTools: <proj>/mrTools).
%           Every case is in try/catch: one that fails records its error and the rest run, and
%           the reference is saved after each case. Should the run ever stop at the prompt 'Enter
%           association array or (y to accept current, q to quit): ' (MATLAB's own input called:
%           the stand-in not found, which the script checks before each case), type q.
%           ref.meta (referenceMeta.m) records the MATLAB version, the mrTools commit and the date
%           for validation/reference_manifest.json. Run it with mrLoadRet not running.
%
%   example:
%     addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
%     setstimfile_check

thisDir = fileparts(mfilename('fullpath'));
outDir = fullfile(thisDir, 'out', 'setstimfile');
sessionDir = fullfile(outDir, 'session');
stimDir = fullfile(outDir, 'stimfiles');
scanInfoDir = fullfile(outDir, 'scaninfo');
pristine = fullfile(outDir, 'mrSession_mrinit.mat');
origDir = pwd;
origPath = path;

global MLR
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(setstimfile_check) Please quit mrLoadRet first (mrQuit), then run setstimfile_check again.');
end
clear global MLR

ref = struct;
ref.meta = referenceMeta(mfilename, {});
ref.matlabVersion = version;
ref.date = datestr(now);
ref.verbose = mrGetPref('verbose');

% setStimfile: the lab's gru repository, beside mrTools, when it is not on the path
if exist('setStimfile', 'file') ~= 2
  projDir = fileparts(fileparts(fileparts(which('mrLoadRet'))));
  gruDir = fullfile(projDir, 'gru', 'mrTools');
  if ~isfile(fullfile(gruDir, 'setStimfile.m'))
    error(['(setstimfile_check) setStimfile is not on the path and not in %s: addpath the ' ...
           'folder of the lab''s gru/mrTools/setStimfile.m first'], gruDir);
  end
  addpath(gruDir, '-end');
end
ref.setStimfileFile = which('setStimfile');
ref.groupInfoFile = which('groupInfo');

% the stand-in for mrErrorDlg (raises), the one for input (put on the path for each case only),
% ~/.mrDefaults.mat as it is, the cleanup
tmpDir = tempname;
mkdir(tmpDir);
standInDir = fullfile(tmpDir, 'standins');
writeStandIns(standInDir);
addpath(standInDir);
clear mrErrorDlg
inputDir = fullfile(tmpDir, 'inputstandin');
mkdir(inputDir);
writeInputStandIn(fullfile(inputDir, 'input.m'));
prefsFile = mrDefaultsFilename;
prefsExisted = isfile(prefsFile);
prefsBytes = readBytesIfFile(prefsFile);
global gSetStimfileCheck
gSetStimfileCheck = struct('answers', {{}}, 'next', 1, 'prompts', {{}});
cleanupObj = onCleanup(@() cleanUp(origDir, origPath, tmpDir, sessionDir, stimDir, pristine, ...
                                   prefsFile, prefsExisted, prefsBytes));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the synthetic session: four runs, mrInit with its default parameters (no stimfile in Etc then)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
if isfolder(outDir), rmdir(outDir, 's'); end
mkdir(fullfile(sessionDir, 'Raw', 'TSeries'));
mkdir(fullfile(sessionDir, 'Etc'));
mkdir(stimDir);
frames = [10 12 8 6];
for k = 1:4
  writeRun(fullfile(sessionDir, 'Raw', 'TSeries', sprintf('run%02i.nii', k)), [4 4 2 frames(k)]);
end
writeStimfiles(stimDir);
cd(sessionDir);
[sp, gp] = mrInit([], [], 'justGetParams=1', 'defaultParams=1');
gp.description = {'wedges cw', 'wedges ccw', 'rings', 'localizer'};
gp.junkFrames = [0 2 0 0];
gp.nFrames = gp.totalFrames - gp.junkFrames;
ref.mrInitPrinted = evalc('mrInit(sp, gp, ''makeReadme=0'');');
l = load(fullfile(sessionDir, 'mrSession.mat'));
session = l.session;
groups = l.groups;
% (-v7: mrpytools cannot read the v7.3 files MATLAB's MAT-file preference may choose)
save(fullfile(sessionDir, 'mrSession.mat'), 'session', 'groups', '-v7');
copyfile(fullfile(sessionDir, 'mrSession.mat'), pristine);
ref.homeDir = pwd;
% mrGlobals' first-time messages, outside the printouts recorded
v = newView;
deleteView(v);
clear global MLR
saveRef(thisDir, ref);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% A. groupInfo
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
base = {'261204_stim01.mat', '261204_stim02.mat', '261204_stim03.mat', 'not_a_stimfile.mat', ...
        'readme.txt'};
A = struct('error', '', 'stackText', '', 'homeDir', '');
try
  resetSession(sessionDir, stimDir, pristine, base, {'', '', '', ''});
  A.homeDir = pwd;
  A.raw = captured('groupInfo', {'Raw'});
  A.rawVerbose = captured('groupInfo', {'Raw', 1});
  A.byNumber = captured('groupInfo', {1});
  A.noGroup = captured('groupInfo', {'NoSuchGroup'});
  A.badNumber = captured('groupInfo', {5});
  resetSession(sessionDir, stimDir, pristine, base, ...
               {'261204_stim01.mat', '261204_stim02.mat', '', '261204_stim03.mat'});
  A.linkedRaw = captured('groupInfo', {'Raw'});
  A.linkedVerbose = captured('groupInfo', {'Raw', 1});
catch err
  A.error = err.message;
  A.stackText = stackText(err);
end
clear global MLR
ref.groupInfo = A;
saveRef(thisDir, ref);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% B. setStimfile, driven by scripted answers
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
cases = caseList(base);
ref.cases = {};
for k = 1:numel(cases)
  ref.cases{end+1} = runCase(cases(k), sessionDir, stimDir, pristine, inputDir);
  saveRef(thisDir, ref);
end
nErrors = sum(cellfun(@(c) ~isempty(c.error), ref.cases));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% C. scanInfo's dialog rows (Edit > Scan > Info) with stimfiles and a mat file's params
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
C = struct('error', '', 'stackText', '', 'homeDir', '', 'scans', {{}});
try
  makeScanInfoSession(scanInfoDir, sessionDir, stimDir, pristine);
  cd(scanInfoDir);
  clear global MLR
  C.homeDir = pwd;
  nScans = [4 2];                               % (Raw, MotionComp)
  for g = 1:2
    for s = 1:nScans(g)
      C.scans{end+1} = scanInfoCase(s, g);
    end
  end
catch err
  C.error = err.message;
  C.stackText = stackText(err);
end
clear global MLR
cd(sessionDir);
ref.scanInfo = C;
saveRef(thisDir, ref);
fprintf(['(setstimfile_check) %i setStimfile cases, %i ended with an error (several do so on ' ...
         'purpose: MATLAB''s traps); scanInfo on %i scans%s. Now run pytest ' ...
         'tests/test_setstimfile_reference.py in ~/proj/mrPyTools.\n'], numel(ref.cases), ...
        nErrors, numel(C.scans), errorNote(C.error));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% C: the session and its calls
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function makeScanInfoSession(scanInfoDir, sessionDir, stimDir, pristine)
% scaninfo/: the runs of session/, mrInit's mrSession.mat, the three mgl stimfiles in Etc; Raw
% scan 1 linked to 261204_stim01.mat, scan 3 to five files (a cell: a scan copied from
% elsewhere keeps its originals' links so), scan 4 to 261204_stim03.mat; a group MotionComp made
% with saveNewTSeries: mc01.nii from Raw scan 1 (originalFileName/GroupName: its stimfile through
% its original) with a mat file holding params, and concat.nii from Raw scans 1 and 4 (no mat
% file); its mrSession.mat saved again with -v7 (mrpytools cannot read v7.3)
mkdir(scanInfoDir);
copyfile(fullfile(sessionDir, 'Raw'), fullfile(scanInfoDir, 'Raw'));
mkdir(fullfile(scanInfoDir, 'Etc'));
for f = {'261204_stim01.mat', '261204_stim02.mat', '261204_stim03.mat'}
  copyfile(fullfile(stimDir, f{1}), fullfile(scanInfoDir, 'Etc', f{1}));
end
copyfile(pristine, fullfile(scanInfoDir, 'mrSession.mat'));
cd(scanInfoDir);
clear global MLR
v = newView;
v = viewSet(v, 'stimFileName', '261204_stim01.mat', 1, 1);
v = viewSet(v, 'stimFileName', {'f1.mat', 'f2.mat', 'f3.mat', 'f4.mat', 'f5.mat'}, 3, 1);
v = viewSet(v, 'stimFileName', '261204_stim03.mat', 4, 1);
v = viewSet(v, 'newGroup', 'MotionComp');
v = viewSet(v, 'curGroup', 2);
raw1 = fullfile(scanInfoDir, 'Raw', 'TSeries', 'run01.nii');
sp = struct('fileName', 'mc01.nii', 'description', 'Full motion comp of run01', 'junkFrames', 0);
sp.originalFileName = {'run01.nii'};
sp.originalGroupName = {'Raw'};
v = saveNewTSeries(v, raw1, sp);
sp = struct('fileName', 'concat.nii', 'description', 'Concatenation of 1 and 4', 'junkFrames', 0);
sp.originalFileName = {'run01.nii', 'run04.nii'};
sp.originalGroupName = {'Raw', 'Raw'};
v = saveNewTSeries(v, raw1, sp);
% the mat file beside mc01.nii (viewGet 'params'): what scanInfo shows of its params and what not
params = struct;
params.baseScan = 1;
params.crop = [1 2 3 4];
params.robust = true;                         % logical: not numeric, not shown
params.interpMethod = 'linear';
params.emptyText = '';
params.emptyNumber = [];
params.tseriesfiles = {'run01.nii'};          % (ignored: its name)
params.tSeriesFiles = 'run01.nii';            % (ignored: its name in lower case)
params.groupName = 'Raw';                     % (ignored)
params.targetGroupName = 'MotionComp';        % (ignored: holds 'groupname')
params.description = 'Full motion comp';      % (ignored)
params.Description = 'x';                     % (ignored: in lower case)
params.fileName = 'mc01.nii';                 % (ignored)
params.nested = struct('a', 1);               % struct: not shown
params.cells = {1, 2};                        % cell: not shown
params.niters = int32(10);
params.scale = 0.5;
params.matrix = [1 2; 3 4];
transforms = {eye(4)};
save(fullfile(scanInfoDir, 'MotionComp', 'TSeries', 'mc01.mat'), 'params', 'transforms', '-v7');
deleteView(v);
clear global MLR
l = load(fullfile(scanInfoDir, 'mrSession.mat'));
session = l.session;
groups = l.groups;
save(fullfile(scanInfoDir, 'mrSession.mat'), 'session', 'groups', '-v7');

function r = scanInfoCase(s, g)
% retval = scanInfo(s, g) (one output: mrParamsDefault of the rows) and its printout, its error
r = struct('group', g, 'scan', s, 'retval', [], 'printed', '', 'error', '', 'stackText', '');
try
  r.printed = evalc('r.retval = scanInfo(s, g);');
catch err
  r.error = err.message;
  r.stackText = stackText(err);
end

function t = errorNote(message)
t = '';
if ~isempty(message)
  t = sprintf(' (part C stopped: %s)', message);
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the cases
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function cases = caseList(base)
% each: label, the files of stimfiles/ in Etc, the links set before (one per scan; '' none), the
% answers, and whether setStimfile runs in the session (else in a folder without mrSession.mat)
none = {'', '', '', ''};
s1 = '261204_stim01.mat';
s2 = '261204_stim02.mat';
s3 = '261204_stim03.mat';
cases = struct('label', {}, 'etc', {}, 'start', {}, 'answers', {}, 'withSession', {});
cases(end+1) = oneCase('accept', base, none, {'y'});
cases(end+1) = oneCase('change', base, none, {'[2 1 0 3]', 'y'});
cases(end+1) = oneCase('existing', base, {s2, s1, '', s3}, {'[3 3 3 3]', 'q'});
cases(end+1) = oneCase('existingNoExt', base, {'261204_stim02', 'other_file.mat', '', ''}, {'y'});
cases(end+1) = oneCase('otherLinks', [base {'events_run04.mat'}], ...
                       {'sub/261204_stim01.mat', '', '/elsewhere/Etc/261204_stim03.mat', ...
                        'events_run04.mat'}, {'y'});
cases(end+1) = oneCase('enter', base, none, {''});
cases(end+1) = oneCase('typo', base, none, {'2 1 0 3x', 'y'});
cases(end+1) = oneCase('unknown', base, none, {'[7 1 2 3]', 'y'});
cases(end+1) = oneCase('short', base, none, {'[1 2]', 'y'});
cases(end+1) = oneCase('long', base, none, {'[1 2 3 1 2]', 'y'});
cases(end+1) = oneCase('forms', base, none, {'[0 1:3]', '3,2,1,0', '1 2 0 3', 'y'});
cases(end+1) = oneCase('yes', base, none, {'Y', 'yes'});
cases(end+1) = oneCase('quit', base, none, {'[2 1 0 3]', 'q'});
cases(end+1) = oneCase('nomyscreenAfter', [base {'261204_stim08.mat'}], none, {'y'});
cases(end+1) = oneCase('nomyscreenFirst', [base {'261203_stim09.mat'}], none, {'y'});
cases(end+1) = oneCase('unreadable', [base {'261204_stim07.mat'}], none, {'y'});
cases(end+1) = oneCase('prefix1', [base {'x261204_stim05.mat'}], none, {'y'});
cases(end+1) = oneCase('prefix7', {s1, s2, 'subj01_261204_stim03.mat'}, none, {'[3 1 2 0]', 'y'});
cases(end+1) = oneCase('duplicate', {s1, s2, '261205_stim01.mat'}, none, {'y'});
cases(end+1) = oneCase('duplicateKeeps', {s1, s2, '261205_stim01.mat'}, {s2, '', '', ''}, ...
                       {'[1 2 0 0]', 'y'});
cases(end+1) = oneCase('noStimfiles', {'not_a_stimfile.mat', 'readme.txt'}, none, {});
cases(end+1) = oneCase('noSession', {}, {}, {}, false);

function c = oneCase(label, etc, start, answers, withSession)
if nargin < 5, withSession = true; end
c = struct('label', label, 'etc', {etc}, 'start', {start}, 'answers', {answers}, ...
           'withSession', withSession);

function c = runCase(spec, sessionDir, stimDir, pristine, inputDir)
% one setStimfile case (see the help): the printout, the error, the prompts, the links saved.
% The stand-in for input is in the folder setStimfile runs in (the current folder, first on the
% search path) and in inputDir, put first on the path for the case (addpath refreshes MATLAB's
% caches, should rehash miss the current folder's new file); which('input') must then name a
% file holding the stand-in, or the case is skipped (recorded as its error) -- MATLAB's own input
% would wait for the keyboard.
global gSetStimfileCheck
c = spec;
c.printed = '';
c.error = '';
c.identifier = '';
c.stack = struct('file', {}, 'name', {}, 'line', {});
c.stackText = '';
c.prompts = {};
c.asked = 0;
c.links = {};
c.nAuxParams = [];
c.homeDir = '';
c.inputShadow = '';
inputFile = '';
nameConflict = warning('off', 'MATLAB:dispatcher:nameConflict');
try
  if spec.withSession
    resetSession(sessionDir, stimDir, pristine, spec.etc, spec.start);
  else
    cd(stimDir);                                 % (a folder without mrSession.mat)
    clear global MLR
  end
  c.homeDir = pwd;
  inputFile = fullfile(pwd, 'input.m');
  writeInputStandIn(inputFile);
  addpath(inputDir);
  rehash;
  clear input setStimfile
  c.inputShadow = which('input');
  if ~isfile(c.inputShadow) || ~isequal(fileread(c.inputShadow), fileread(inputFile))
    error('setstimfile_check:noStandIn', ['(setstimfile_check) MATLAB would call %s, not the ' ...
          'stand-in %s: case skipped'], c.inputShadow, inputFile);
  end
  gSetStimfileCheck = struct('answers', {spec.answers}, 'next', 1, 'prompts', {{}});
  % (callAndCatch returns setStimfile's error instead of throwing it: evalc loses everything it
  % captured when its expression throws)
  [txt, err] = evalc('callAndCatch(''setStimfile'', {})');
  c.printed = txt;
  if ~isempty(err), c = recordError(c, err); end
catch err
  if isempty(c.error), c = recordError(c, err); end
end
if isstruct(gSetStimfileCheck) && isfield(gSetStimfileCheck, 'next')
  c.asked = gSetStimfileCheck.next - 1;
  c.prompts = gSetStimfileCheck.prompts;
end
if ~isempty(inputFile) && isfile(inputFile), delete(inputFile); end
if ~isempty(strfind(path, inputDir)), rmpath(inputDir); end
rehash;
clear input setStimfile
warning(nameConflict);
if spec.withSession
  try
    [c.links, c.nAuxParams] = savedLinks(fullfile(sessionDir, 'mrSession.mat'));
  catch err
    c.links = {};
    if isempty(c.error), c = recordError(c, err); end
  end
end
clear global MLR
cd(sessionDir);

function resetSession(sessionDir, stimDir, pristine, etcFiles, startLinks)
% the session as mrInit made it, the case's files in Etc, its links set (viewSet stimFileName)
cd(sessionDir);
clear global MLR
copyfile(pristine, fullfile(sessionDir, 'mrSession.mat'), 'f');
emptyEtc(sessionDir);
for i = 1:numel(etcFiles)
  copyfile(fullfile(stimDir, etcFiles{i}), fullfile(sessionDir, 'Etc', etcFiles{i}));
end
if any(~cellfun(@isempty, startLinks))
  v = newView;
  for s = 1:numel(startLinks)
    v = viewSet(v, 'stimFileName', startLinks{s}, s, 1);
  end
  deleteView(v);
end
clear global MLR

function emptyEtc(sessionDir)
% the files of the session's Etc deleted (only that folder of the synthetic session)
etcDir = fullfile(sessionDir, 'Etc');
d = dir(etcDir);
for i = 1:numel(d)
  if ~d(i).isdir
    delete(fullfile(etcDir, d(i).name));
  end
end

function [links, nAux] = savedLinks(sessionFile)
% the stimFileName of each scan of group 1 in mrSession.mat ('' for none), and how many
% auxParams entries the group has
l = load(sessionFile);
g = l.groups(1);
n = numel(g.scanParams);
links = repmat({''}, 1, n);
nAux = 0;
if isfield(g, 'auxParams')
  nAux = numel(g.auxParams);
  for s = 1:min(n, nAux)
    if isfield(g.auxParams(s), 'stimFileName') && ischar(g.auxParams(s).stimFileName)
      links{s} = g.auxParams(s).stimFileName;
    end
  end
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% calls, errors, the reference
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function r = captured(fname, args)
% the printout of fname(args{:}) (evalc) and its error, returned rather than thrown
r = struct('printed', '', 'error', '', 'identifier', '', 'stackText', '');
[txt, err] = evalc('callAndCatch(fname, args)');
r.printed = txt;
if ~isempty(err)
  r.error = err.message;
  r.identifier = err.identifier;
  r.stackText = stackText(err);
end

function err = callAndCatch(fname, args)
% fname(args{:}), its error returned (not thrown)
err = [];
try
  feval(fname, args{:});
catch e
  err = e;
end

function c = recordError(c, err)
c.error = err.message;
c.identifier = err.identifier;
c.stack = err.stack;
c.stackText = stackText(err);

function t = stackText(err)
t = '';
for i = 1:numel(err.stack)
  t = sprintf('%s%s:%d\n', t, err.stack(i).name, err.stack(i).line);
end

function saveRef(thisDir, ref)
outName = fullfile(thisDir, 'reference_setstimfile.mat');
% plain save (v7): mrpytools cannot read HDF5/-v7.3 files
save(outName, 'ref', '-v7');
disp(sprintf('(setstimfile_check) wrote %s', outName));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the files
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function writeRun(filename, dims)
% a tiny float32 run: qform = sform = [2 0 0 -7; 0 2 0 -7; 0 0 3 -4.5; 0 0 0 1], frame period
% 1.5 s (xyzt_units: mm and s)
data = reshape(single(0:prod(dims)-1), dims);
hdr = cbiCreateNiftiHeader(data);
xform = [2 0 0 -7; 0 2 0 -7; 0 0 3 -4.5; 0 0 0 1];
hdr = cbiSetNiftiQform(hdr, xform);
hdr = cbiSetNiftiSform(hdr, xform);
hdr.pixdim(5) = 1.5;
hdr.xyzt_units = 10;
cbiWriteNifti(filename, data, hdr, 'float32');

function writeStimfiles(d)
% every file a case puts into Etc
writeMgl(d, '261204_stim01.mat', 10, '04-Dec-2026 10:00:00', '04-Dec-2026 10:00:16');
writeMgl(d, '261204_stim02.mat', 12, '04-Dec-2026 10:01:00', '04-Dec-2026 10:01:19');
writeMgl(d, '261204_stim03.mat', 8, '04-Dec-2026 10:02:00', '');        % (no endtime)
writeMgl(d, 'subj01_261204_stim03.mat', 8, '04-Dec-2026 10:02:00', '');
writeMgl(d, 'x261204_stim05.mat', 6, '04-Dec-2026 10:03:00', '04-Dec-2026 10:03:09');
writeMgl(d, '261205_stim01.mat', 6, '05-Dec-2026 00:05:00', '05-Dec-2026 00:05:09');
writeMgl(d, 'not_a_stimfile.mat', 10, '04-Dec-2026 09:00:00', '04-Dec-2026 09:00:15');
notes = 'not an mgl stimfile: no myscreen';
save(fullfile(d, '261204_stim08.mat'), 'notes', '-v7');
save(fullfile(d, '261203_stim09.mat'), 'notes', '-v7');
writeLines(fullfile(d, '261204_stim07.mat'), {'this is not a MAT-file'});
writeLines(fullfile(d, 'readme.txt'), {'not a stimfile'});
% an event-times stimfile (viewGetLoadStimFile's 'eventtimes': mylog with stimtimes_s), which
% getStimFiles' pattern does not match
mylog = struct;
mylog.stimtimes_s = {[0 12], 6};
mylog.stimdurations_s = {[3 3], 3};
save(fullfile(d, 'events_run04.mat'), 'mylog', '-v7');

function writeMgl(d, name, volnum, starttime, endtime)
% an mgl-like stimfile: myscreen with volnum, starttime and (unless '') endtime
myscreen = struct('volnum', volnum, 'starttime', starttime);
if ~isempty(endtime), myscreen.endtime = endtime; end
save(fullfile(d, name), 'myscreen', '-v7');

function writeInputStandIn(f)
% the stand-in for MATLAB's input (see the help); disp, not fprintf, so that an empty answer
% still ends its line
writeLines(f, {
  'function r = input(prompt, varargin)'
  '% setstimfile_check''s stand-in for MATLAB''s input, written into the folder setStimfile'
  '% runs in (the current folder comes first on the search path) and deleted after the case:'
  '% the case''s next answer, printed after the prompt as the terminal shows it; an error when'
  '% no answer is left, so that no case waits for the keyboard'
  'global gSetStimfileCheck'
  'gSetStimfileCheck.prompts{end+1} = prompt;'
  'if gSetStimfileCheck.next > numel(gSetStimfileCheck.answers)'
  '  error(''setstimfile_check:noAnswer'', ''(setstimfile_check) no scripted answer left for: %s'', prompt);'
  'end'
  'r = gSetStimfileCheck.answers{gSetStimfileCheck.next};'
  'gSetStimfileCheck.next = gSetStimfileCheck.next + 1;'
  'disp([prompt r]);'});

function writeStandIns(d)
% mrErrorDlg's stand-in, in a folder of its own (on the path for the run)
mkdir(d);
writeLines(fullfile(d, 'mrErrorDlg.m'), {
  'function mrErrorDlg(errstr, varargin)'
  '% setstimfile_check''s stand-in: an error the case records (mrTools'' own stops in the'
  '% debugger when the verbose preference is ''No'')'
  'error(''setstimfile_check:mrErrorDlg'', ''%s'', errstr);'});

function writeLines(f, lines)
fid = fopen(f, 'w');
if fid == -1
  error('(setstimfile_check) Could not write %s', f);
end
fprintf(fid, '%s\n', lines{:});
fclose(fid);

function b = readBytesIfFile(f)
b = [];
if isfile(f)
  fid = fopen(f, 'r');
  b = fread(fid, inf, 'uint8=>uint8');
  fclose(fid);
end

function restorePrefs(prefsFile, prefsExisted, prefsBytes)
% ~/.mrDefaults.mat as it was before the script
if ~prefsExisted
  if isfile(prefsFile)
    delete(prefsFile);
    disp(sprintf('(setstimfile_check) Deleted %s, which mrTools made during the check', prefsFile));
  end
  return
end
if ~isequal(readBytesIfFile(prefsFile), prefsBytes)
  fid = fopen(prefsFile, 'w');
  if fid == -1
    warning('(setstimfile_check) Could not restore %s', prefsFile);
    return
  end
  fwrite(fid, prefsBytes, 'uint8');
  fclose(fid);
  disp(sprintf('(setstimfile_check) Restored %s as it was before', prefsFile));
end

function cleanUp(origDir, origPath, tmpDir, sessionDir, stimDir, pristine, prefsFile, ...
                 prefsExisted, prefsBytes)
% back as it was: the current folder, the path, no stand-in left anywhere, the session folder
% with mrInit's mrSession.mat and an empty Etc (what the Python test copies), the preferences
cd(origDir);
for d = {sessionDir, stimDir}
  f = fullfile(d{1}, 'input.m');
  if isfile(f), delete(f); end
end
path(origPath);
rehash;
clear input setStimfile mrErrorDlg
if isfile(pristine) && isfolder(sessionDir)
  copyfile(pristine, fullfile(sessionDir, 'mrSession.mat'), 'f');
end
if isfolder(fullfile(sessionDir, 'Etc')), emptyEtc(sessionDir); end
restorePrefs(prefsFile, prefsExisted, prefsBytes);
% mrSetPref writes the whole global mrDEFAULTS back: cleared, the next mrGetPref reads the
% restored file
clear global mrDEFAULTS
clear global MLR
clear global gSetStimfileCheck
if exist(tmpDir, 'dir')
  rmdir(tmpDir, 's');
end
