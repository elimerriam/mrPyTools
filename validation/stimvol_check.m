function stimvol_check
% stimvol_check.m
%
%   usage: stimvol_check
%  purpose: MATLAB side of the validation of getStimvol (mrLoadRet/Analysis/EventRelated/
%           getStimvol.m) on the stimfile types ported on 2026-12-06 -- event times (a mylog
%           struct: getStimvolFromEventTimes) and AFNI time series (stimts: getStimvolFromStimTS)
%           -- and of the cases the port refuses or handles otherwise (src/mrpytools/analysis/
%           stimvol.py; docs/differences.md, "Fixed on purpose" and "Stimfiles of every kind").
%           Writes <this folder>/reference_stimvol.mat for tests/test_stimvol_reference.py, and
%           the synthetic session it ran on into <this folder>/out/stimvol/session/ (made new at
%           each run), which the Python test copies: six float32 runs of 4x3x2 voxels, 20 frames
%           of 1.5 s, written with cbiWriteNifti, made a session by mrInit (junk frames 2 2 2 2 0
%           0), a Concatenation of Raw 1-4 (concatTSeries' default params), three Averages
%           (averageTSeries' default params): of Raw 5-6 (no junk frames), of Raw 1-2 (2 junk
%           frames) and of Raw 3 alone (a scan made from one scan), and a second Concatenation,
%           of Averages 1 and 2; stimfiles in Etc: event times ev1-ev4 (sub-frame onsets and
%           durations, names), evCols (column vectors), evNoNames (no names, no durations),
%           evNumeric (stimtimes_s not a cell), evNeg (a negative time), evUnsorted (a condition
%           not in time order), evFewer / evMore (fewer / more durations than times), AFNI files
%           afni1-afni4 (afni1 with a 2 and a NaN) and afniNames, stimvol files sv1-sv4, svCol (a
%           column), svMatrix (a matrix), svEmpty (stimvol = {}), and unknown.mat (none of the
%           stimfile variables); all saved -v7.
%           Each case starts from a new view with every scan of every group unlinked (viewSet
%           stimFileName []), links the case's stimfiles to Raw scans (a name, or a cell of two
%           names) and to scans of other groups themselves (the case's 'own' links), sets the
%           case's auxParams in memory (volTrigRatio: viewSet auxParam, not saved), then calls
%           loadScan(v,scan,group,0) and getStimvol(d,var) -- or getStimvol(v,var), the view form
%           -- its printout captured by evalc through a helper that returns the error instead of
%           throwing it. Recorded per case: the printout, loadScan's printout, the stimvols,
%           names, durations and supersampling factors returned (and the class of what was
%           returned), the error with its stack, the last warning (lastwarn: MATLAB's warning()
%           of 'Set value' without designSupersampling, whatever evalc captured of it),
%           viewGet(v,'stimfile',scan,group,0) -- the stimfile names per original scan, the
%           positions the port's messages name -- and the names and types of d.stimfile. The
%           cases: every option of event times (impulses, durations given, from the file,
%           'Automatic' and 'Set value' supersampling, 'Set value' without designSupersampling, a
%           designSupersampling 'Automatic' changes, 'Block' -- also with a negative time and a
%           condition not in time order --, fewer and more durations than times), AFNI and
%           stimvol files on a single scan and the concatenation, volTrigRatio (an AFNI file
%           scaled, an event-times file not; a concatenation's own volTrigRatio -- its 'missing
%           entry' message --, a run's that is a cell -- 'not a scalar'), a concatenation with a
%           run without a stimfile (in the middle, last; MATLAB's misalignment recorded), a run
%           linked to two stimfiles (MATLAB's error), a concatenation linked itself to one
%           stimfile, a run linked to a stimvol file without events, mixed types, averages with
%           several stimfiles (identical, different, with junk frames, a scan linked to two, the
%           view form, a stimfile linked to the average itself), the concatenation of two
%           averages, and the average of one scan whose Raw scan is linked to two.
%           Several cases end with an error on purpose (MATLAB's crashes the port fixes): the
%           script's last line says how many.
%           Never touches your data: it writes only into <this folder>/out/stimvol/, the reference
%           and a temporary folder of its own (tempname: a stand-in for mrErrorDlg, which raises
%           -- mrTools' own stops in the debugger when the verbose preference is 'No'), which it
%           deletes at the end. Each case puts the stand-in back on top of the path after its
%           newView (whose mlrPath can put mrTools above it) and records which mrErrorDlg it
%           used. The preference verbose ('No': no warning dialogs) is set for the run, and the
%           warning backtrace turned off (warning('off','backtrace'): a warning prints its line
%           only); ~/.mrDefaults.mat is put back as it was (deleted if the run made it), the
%           preferences in memory cleared, the path and the backtrace setting put back. Every
%           case is in try/catch, the deletion of its views too: one that fails records its
%           error and the rest run; the reference is saved after each case.
%           ref.meta (referenceMeta.m) records the MATLAB version, the mrTools commit and the date
%           for validation/reference_manifest.json. Run it with mrLoadRet not running.
%
%   example:
%     addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
%     stimvol_check

thisDir = fileparts(mfilename('fullpath'));
outDir = fullfile(thisDir, 'out', 'stimvol');
sessionDir = fullfile(outDir, 'session');
origDir = pwd;
origPath = path;

global MLR
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(stimvol_check) Please quit mrLoadRet first (mrQuit), then run stimvol_check again.');
end
clear global MLR

ref = struct;
ref.meta = referenceMeta(mfilename, {});
ref.matlabVersion = version;
ref.date = datestr(now);
ref.getStimvolFile = which('getStimvol');
ref.viewGetFile = which('viewGet');
ref.loadScanFile = which('loadScan');

% the stand-in (mrErrorDlg raises), the preferences as they are, the warning backtrace, the
% cleanup
tmpDir = tempname;
mkdir(tmpDir);
standInDir = fullfile(tmpDir, 'standins');
writeStandIns(standInDir);
prefsFile = mrDefaultsFilename;
prefsExisted = isfile(prefsFile);
prefsBytes = readBytesIfFile(prefsFile);
backtrace = warning('query', 'backtrace');
cleanupObj = onCleanup(@() cleanUp(origDir, origPath, tmpDir, prefsFile, prefsExisted, ...
                                   prefsBytes, backtrace.state));
addpath(standInDir);
clear mrErrorDlg
ref.mrErrorDlgFile = which('mrErrorDlg');
% a warning() prints its line only (no '> In ...' lines), as the port prints it
ref.backtraceBefore = backtrace.state;
warning('off', 'backtrace');

% verbose 'No' (mrWarnDlg prints only) for the run (mrSetPref saves ~/.mrDefaults.mat: put back
% at the end)
ref.prefsBefore = struct('verbose', mrGetPref('verbose'));
mrSetPref('verbose', 'No', false);
ref.prefs = struct('verbose', mrGetPref('verbose'));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the synthetic session
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
if isfolder(outDir), rmdir(outDir, 's'); end
mkdir(fullfile(sessionDir, 'Raw', 'TSeries'));
S = [3 0 0 -6; 0 3 0 -4.5; 0 0 3 -3; 0 0 0 1];
nRaw = 6;
for k = 1:nRaw
  writeRun(fullfile(sessionDir, 'Raw', 'TSeries', sprintf('run%02d.nii', k)), k, [4 3 2], 20, S);
end
cd(sessionDir);
[sp, gp] = mrInit([], [], 'justGetParams=1', 'defaultParams=1');
gp.description = {'r1', 'r2', 'r3', 'r4', 'r5', 'r6'};
gp.junkFrames = [2 2 2 2 0 0];
gp.nFrames = gp.totalFrames - gp.junkFrames;
ref.mrInitPrinted = evalc('mrInit(sp, gp, ''makeReadme=0'');');
clear global MLR

% the concatenation of Raw 1-4 and the two averages, each made from a view on group Raw
v = newView;
viewNum = viewGet(v, 'viewNum');
v = viewSet(v, 'curGroup', 1);
[~, cp] = concatTSeries(v, [], 'justGetParams=1', 'defaultParams=1', 'scanList=[1 2 3 4]');
cp.warp = 0;
ref.concatPrinted = evalc('concatTSeries(v, cp);');
v = viewGet(viewNum, 'view');
v = viewSet(v, 'curGroup', 1);
[~, ap] = averageTSeries(v, [], 'justGetParams=1', 'defaultParams=1', 'scanList=[5 6]');
ref.average1Printed = evalc('averageTSeries(v, ap);');
v = viewGet(viewNum, 'view');
v = viewSet(v, 'curGroup', 1);
[~, ap] = averageTSeries(v, [], 'justGetParams=1', 'defaultParams=1', 'scanList=[1 2]');
ref.average2Printed = evalc('averageTSeries(v, ap);');
% the average of one scan (a scan made from one scan, as a motion-compensated one) and the
% concatenation of the first two averages (Concatenation scan 2) -- each in try/catch: a failure
% here costs only the cases that use them (recorded)
try
  v = viewGet(viewNum, 'view');
  v = viewSet(v, 'curGroup', 1);
  [~, ap] = averageTSeries(v, [], 'justGetParams=1', 'defaultParams=1', 'scanList=[3]');
  ref.average3Printed = evalc('averageTSeries(v, ap);');
catch err
  ref.average3Error = err.message;
end
try
  v = viewGet(viewNum, 'view');
  v = viewSet(v, 'curGroup', viewGet(v, 'groupNum', 'Averages'));
  [~, cp2] = concatTSeries(v, [], 'justGetParams=1', 'defaultParams=1', 'scanList=[1 2]');
  cp2.warp = 0;
  ref.concat2Printed = evalc('concatTSeries(v, cp2);');
catch err
  ref.concat2Error = err.message;
end
v = viewGet(viewNum, 'view');
ref.groupNames = viewGet(v, 'groupNames');
ref.concatGroup = viewGet(v, 'groupNum', 'Concatenation');
ref.averagesGroup = viewGet(v, 'groupNum', 'Averages');
ref.concatInfo = viewGet(v, 'concatInfo', 1, ref.concatGroup);
ref.nScans = [viewGet(v, 'nScans', 1), viewGet(v, 'nScans', ref.concatGroup), ...
              viewGet(v, 'nScans', ref.averagesGroup)];
ref.averageJunk = {viewGet(v, 'totalJunkedFrames', 1, ref.averagesGroup), ...
                   viewGet(v, 'totalJunkedFrames', 2, ref.averagesGroup)};
try
  ref.averageJunk{3} = viewGet(v, 'totalJunkedFrames', 3, ref.averagesGroup);
  [ref.average3Originals, ref.average3OriginalGroups] = ...
      viewGet(v, 'originalScanNum', 3, ref.averagesGroup);
  ref.concat2Info = viewGet(v, 'concatInfo', 2, ref.concatGroup);
  [ref.concat2Originals, ref.concat2OriginalGroups] = ...
      viewGet(v, 'originalScanNum', 2, ref.concatGroup);
catch err
  ref.newScansError = err.message;
end
deleteView(v);
clear global MLR
cd(sessionDir);

% the stimfiles
etc = fullfile(sessionDir, 'Etc');
if ~isfolder(etc), mkdir(etc); end
writeEventTimes(fullfile(etc, 'ev1.mat'), {[0.75 4.5 9.75 16.5 31.0], [6.0 12.25 21.0]}, ...
                {[1.5 3 1 2.25 1.5], [0.25 4.5 3]}, {'left', 'right'});
writeEventTimes(fullfile(etc, 'ev2.mat'), {[4.5 7.5 15.0 22.5], [3.75 10.5 18.0]}, ...
                {[1.5 1.5 1.5 1.5], [3 3 3]}, {'left', 'right'});
writeEventTimes(fullfile(etc, 'ev3.mat'), {[3.0 9.0 13.5], [6.75 19.5 29.0]}, ...
                {[1.5 1.5 1.5], [2.25 2.25 1.5]}, {'left', 'right'});
writeEventTimes(fullfile(etc, 'ev4.mat'), {[5.25 12.0 24.0], [8.25 16.5 27.0]}, ...
                {[1 1 1], [1.5 1.5 1.5]}, {'left', 'right'});
writeEventTimes(fullfile(etc, 'evCols.mat'), {[0.75; 4.5; 9.75; 16.5; 31.0], [6.0; 12.25; 21.0]}, ...
                {[1.5; 3; 1; 2.25; 1.5], [0.25; 4.5; 3]}, {'left', 'right'});
writeEventTimes(fullfile(etc, 'evNoNames.mat'), {[3.0 7.5 12.75], 9.0}, [], []);
mylog = struct;
mylog.stimtimes_s = [3 6 9];
save(fullfile(etc, 'evNumeric.mat'), 'mylog', '-v7');
% for 'Block' (a negative time; a condition not in time order) and for durations that do not
% pair with the times (fewer, more)
writeEventTimes(fullfile(etc, 'evNeg.mat'), {[-3 6 15], 10.5}, [], []);
writeEventTimes(fullfile(etc, 'evUnsorted.mat'), {[9 3 15], 10.5}, [], []);
writeEventTimes(fullfile(etc, 'evFewer.mat'), {[4.5 9 13.5]}, {[1.5 3]}, []);
writeEventTimes(fullfile(etc, 'evMore.mat'), {[4.5 9]}, {[1.5 3 6]}, []);
stimts = zeros(20, 2);
stimts([4 9 15], 1) = 1;
stimts(12, 1) = 2;
stimts(6, 2) = nan;
stimts([10 17], 2) = 1;
save(fullfile(etc, 'afni1.mat'), 'stimts', '-v7');
for k = 2:4
  stimts = zeros(20, 2);
  stimts([3 8 13] + k, 1) = 1;
  stimts([6 16] + k, 2) = 1;
  save(fullfile(etc, sprintf('afni%i.mat', k)), 'stimts', '-v7');
end
stimts = zeros(20, 2);
stimts([5 11], 1) = 1;
stimts(14, 2) = 1;
stimNames = {'up', 'down'};
save(fullfile(etc, 'afniNames.mat'), 'stimts', 'stimNames', '-v7');
for k = 1:4
  stimvol = {[4 9 15] + k, [6 12] + k};
  stimNames = {'a', 'b'};
  save(fullfile(etc, sprintf('sv%i.mat', k)), 'stimvol', 'stimNames', '-v7');
end
stimvol = {[4; 9; 15], [6 12]};
save(fullfile(etc, 'svCol.mat'), 'stimvol', '-v7');
stimvol = {[4 9; 15 16]};
save(fullfile(etc, 'svMatrix.mat'), 'stimvol', '-v7');
stimvol = {};
save(fullfile(etc, 'svEmpty.mat'), 'stimvol', '-v7');
params = struct('a', 1);
save(fullfile(etc, 'unknown.mat'), 'params', '-v7');

% mrGlobals' and mlrPath's first-time messages, outside the printouts recorded
v = newView;
deleteView(v);
clear global MLR
saveRef(thisDir, ref);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the cases
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
cases = caseList;
ref.cases = {};
for k = 1:numel(cases)
  ref.cases{end+1} = runCase(cases(k), sessionDir, standInDir);
  saveRef(thisDir, ref);
end

% the session as the Python test reads it: every link taken out, every MAT-file -v7
try
  cd(sessionDir);
  v = newView;
  evalc('v = setLinks(v, {}, {});');
  deleteView(v);
catch err
  ref.unlinkError = err.message;
end
clear global MLR
resaveV7(sessionDir);
saveRef(thisDir, ref);
nErrors = sum(cellfun(@(c) ~isempty(c.error), ref.cases));
fprintf(['(stimvol_check) %i cases, %i ended with an error (several do so on purpose: ' ...
         'MATLAB''s crashes the port fixes). Now run pytest ' ...
         'tests/test_stimvol_reference.py in ~/proj/mrPyTools.\n'], numel(ref.cases), nErrors);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the case list
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function cases = caseList
% each: label, the links ({scan, name-or-cell, ...} on group Raw), the scan, its group's name,
% the stimVariable, how ('d': loadScan then getStimvol(d,var); 'view': getStimvol(v,var)), the
% auxParams set in memory ({scan, group name, paramName, value, ...}) and the links of scans of
% other groups themselves ({group name, scan, name, ...})
cases = struct('label', {}, 'links', {}, 'scan', {}, 'group', {}, 'var', {}, 'how', {}, ...
               'aux', {}, 'own', {});
autoFile = struct('varname', 'x', 'supersamplingMode', 'Automatic', 'stimDurationMode', 'From file');
evAll = {1, 'ev1.mat', 2, 'ev2.mat', 3, 'ev3.mat', 4, 'ev4.mat'};
afniAll = {1, 'afni1.mat', 2, 'afni2.mat', 3, 'afni3.mat', 4, 'afni4.mat'};
% event times on Raw scan 1 (2 junk frames, 18 frames left)
cases(end+1) = oneCase('evSingle', {1, 'ev1.mat'}, 1, 'Raw', 'x');
cases(end+1) = oneCase('evDuration', {1, 'ev1.mat'}, 1, 'Raw', ...
                       struct('varname', 'x', 'stimDuration', 3));
cases(end+1) = oneCase('evFromFile', {1, 'ev1.mat'}, 1, 'Raw', ...
                       struct('varname', 'x', 'stimDurationMode', 'From file', 'stimDuration', 3));
cases(end+1) = oneCase('evAutoFromFile', {1, 'ev1.mat'}, 1, 'Raw', autoFile);
cases(end+1) = oneCase('evAutoSetValue', {1, 'ev1.mat'}, 1, 'Raw', ...
                       struct('varname', 'x', 'supersamplingMode', 'Automatic', ...
                              'stimDurationMode', 'Set value', 'stimDuration', 2.25));
cases(end+1) = oneCase('evAutoNoDurations', {1, 'evNoNames.mat'}, 1, 'Raw', autoFile);
cases(end+1) = oneCase('evSetValue3', {1, 'ev1.mat'}, 1, 'Raw', ...
                       struct('varname', 'x', 'supersamplingMode', 'Set value', ...
                              'designSupersampling', 3, 'estimationSupersampling', 1, ...
                              'stimDuration', 1.5));
cases(end+1) = oneCase('evBlock', {1, 'ev1.mat'}, 1, 'Raw', ...
                       struct('varname', 'x', 'stimDurationMode', 'Block'));
cases(end+1) = oneCase('evColumns', {1, 'evCols.mat'}, 1, 'Raw', 'x');
cases(end+1) = oneCase('evNoNames', {1, 'evNoNames.mat'}, 1, 'Raw', 'x');
cases(end+1) = oneCase('evNumeric', {1, 'evNumeric.mat'}, 1, 'Raw', 'x');
cases(end+1) = oneCase('evView', {1, 'ev1.mat'}, 1, 'Raw', 'x', 'view');
% AFNI and stimvol files on Raw scan 1
cases(end+1) = oneCase('afniSingle', {1, 'afni1.mat'}, 1, 'Raw', 'x');
cases(end+1) = oneCase('afniNames', {1, 'afniNames.mat'}, 1, 'Raw', ...
                       struct('varname', 'x', 'stimDuration', 4.5));
cases(end+1) = oneCase('afniAuto', {1, 'afni1.mat'}, 1, 'Raw', autoFile);
cases(end+1) = oneCase('afniSetValue2', {1, 'afni1.mat'}, 1, 'Raw', ...
                       struct('varname', 'x', 'supersamplingMode', 'Set value', ...
                              'designSupersampling', 2, 'estimationSupersampling', 1));
cases(end+1) = oneCase('svColumn', {1, 'svCol.mat'}, 1, 'Raw', 'x');
cases(end+1) = oneCase('svMatrix', {1, 'svMatrix.mat'}, 1, 'Raw', 'x');
cases(end+1) = oneCase('svEmpty', {1, 'svEmpty.mat'}, 1, 'Raw', 'x');
cases(end+1) = oneCase('unknownType', {1, 'unknown.mat'}, 1, 'Raw', 'x');
% the concatenation of Raw 1-4
cases(end+1) = oneCase('concatEv', evAll, 1, 'Concatenation', 'x');
cases(end+1) = oneCase('concatEvAuto', evAll, 1, 'Concatenation', autoFile);
cases(end+1) = oneCase('concatEvBlock', evAll, 1, 'Concatenation', ...
                       struct('varname', 'x', 'supersamplingMode', 'Automatic', ...
                              'stimDurationMode', 'Block'));
cases(end+1) = oneCase('concatAfni', {1, 'afni1.mat', 2, 'afni2.mat', 3, 'afni3.mat', ...
                                      4, 'afni4.mat'}, 1, 'Concatenation', 'x');
cases(end+1) = oneCase('concatMixed', {1, 'ev1.mat', 2, 'afni2.mat', 3, 'ev3.mat', ...
                                       4, 'sv4.mat'}, 1, 'Concatenation', autoFile);
cases(end+1) = oneCase('concatMissing2', {1, 'ev1.mat', 3, 'ev3.mat', 4, 'ev4.mat'}, 1, ...
                       'Concatenation', 'x');
cases(end+1) = oneCase('concatMissing4', {1, 'ev1.mat', 2, 'ev2.mat', 3, 'ev3.mat'}, 1, ...
                       'Concatenation', 'x');
cases(end+1) = oneCase('concatMissing2View', {1, 'ev1.mat', 3, 'ev3.mat', 4, 'ev4.mat'}, 1, ...
                       'Concatenation', 'x', 'view');
cases(end+1) = oneCase('concatTwo', {1, 'ev1.mat', 2, {'ev2.mat', 'ev3.mat'}, 3, 'ev3.mat', ...
                                     4, 'ev4.mat'}, 1, 'Concatenation', 'x');
cases(end+1) = oneCase('concatEmptyRun', {1, 'sv1.mat', 2, 'svEmpty.mat', 3, 'sv3.mat', ...
                                          4, 'sv4.mat'}, 1, 'Concatenation', 'x');
cases(end+1) = oneCase('concatEmptyRunEv', {1, 'ev1.mat', 2, 'svEmpty.mat', 3, 'ev3.mat', ...
                                            4, 'ev4.mat'}, 1, 'Concatenation', 'x');
% the averages: scan 1 of Raw 5-6 (no junk frames), scan 2 of Raw 1-2 (2 junk frames)
cases(end+1) = oneCase('averageSame', {5, 'afni1.mat', 6, 'afni1.mat'}, 1, 'Averages', 'x');
cases(end+1) = oneCase('averageDiffer', {5, 'afni1.mat', 6, 'afni2.mat'}, 1, 'Averages', 'x');
cases(end+1) = oneCase('averageView', {5, 'afni1.mat', 6, 'afni1.mat'}, 1, 'Averages', 'x', ...
                       'view');
cases(end+1) = oneCase('averageJunk', {1, 'afni1.mat', 2, 'afni1.mat'}, 2, 'Averages', 'x');
cases(end+1) = oneCase('averageTwo', {5, {'afni1.mat', 'afni2.mat'}, 6, 'afni1.mat'}, 1, ...
                       'Averages', 'x');
cases(end+1) = oneCase('averageOneLinked', {5, 'afni1.mat'}, 1, 'Averages', 'x');
% (added after the review of 2026-12-06) volTrigRatio, set on a scan in memory: an AFNI file's
% volumes scaled (stimvol*r-(r-1)), an event-times file's not; a concatenation's own
% volTrigRatio, one value for its four runs ('missing entry' for runs 2-4); a run's that is a
% cell of two ('not a scalar')
cases(end+1) = oneCase('afniVolTrig', {1, 'afni1.mat'}, 1, 'Raw', 'x', 'd', ...
                       {1, 'Raw', 'volTrigRatio', 2});
cases(end+1) = oneCase('evVolTrig', {1, 'ev1.mat'}, 1, 'Raw', 'x', 'd', ...
                       {1, 'Raw', 'volTrigRatio', 2});
cases(end+1) = oneCase('concatVolTrigMissing', afniAll, 1, 'Concatenation', 'x', 'd', ...
                       {1, 'Concatenation', 'volTrigRatio', 2});
cases(end+1) = oneCase('concatVolTrigCell', afniAll, 1, 'Concatenation', 'x', 'd', ...
                       {1, 'Raw', 'volTrigRatio', {2, 2}});
% 'Block' with a negative time (stimMatrix cannot index it) and with a condition not in time
% order (durations in sample order)
cases(end+1) = oneCase('evBlockNegative', {1, 'evNeg.mat'}, 1, 'Raw', ...
                       struct('varname', 'x', 'stimDurationMode', 'Block'));
cases(end+1) = oneCase('evBlockUnsorted', {1, 'evUnsorted.mat'}, 1, 'Raw', ...
                       struct('varname', 'x', 'stimDurationMode', 'Block'));
% fewer and more durations than times in a condition
cases(end+1) = oneCase('evFewerDurations', {1, 'evFewer.mat'}, 1, 'Raw', 'x');
cases(end+1) = oneCase('evMoreDurations', {1, 'evMore.mat'}, 1, 'Raw', 'x');
% an AFNI file with 'Automatic' and a 'Set value' duration that is no multiple of the frame
% period (getStimvol.m:181: tr*rem(duration,tr)); 'Set value' without designSupersampling
% (MATLAB's warning()); a designSupersampling that 'Automatic' changes (mrWarnDlg)
cases(end+1) = oneCase('afniAutoSetValue', {1, 'afni1.mat'}, 1, 'Raw', ...
                       struct('varname', 'x', 'supersamplingMode', 'Automatic', ...
                              'stimDurationMode', 'Set value', 'stimDuration', 2.25));
cases(end+1) = oneCase('evSetValueNoDesign', {1, 'ev1.mat'}, 1, 'Raw', ...
                       struct('varname', 'x', 'supersamplingMode', 'Set value', ...
                              'estimationSupersampling', 1));
cases(end+1) = oneCase('evAutoDesignChanged', {1, 'ev1.mat'}, 1, 'Raw', ...
                       struct('varname', 'x', 'supersamplingMode', 'Automatic', ...
                              'stimDurationMode', 'From file', 'designSupersampling', 1));
% the concatenation of Averages 1 and 2 (each run an average: nested in its entry); the average
% of Raw 3 alone with Raw 3 linked to two stimfiles (one entry, nested)
cases(end+1) = oneCase('concatAverages', {1, 'afni1.mat', 2, 'afni1.mat', 5, 'afni1.mat', ...
                                          6, 'afni1.mat'}, 2, 'Concatenation', 'x');
cases(end+1) = oneCase('oneOriginalTwo', {3, {'ev2.mat', 'ev3.mat'}}, 3, 'Averages', 'x');
% a stimfile linked to the average itself (viewGet reads it before its scans' stimfiles), whose
% scans' stimfiles differ; a concatenation linked itself to one stimfile (taken as run 1's)
cases(end+1) = oneCase('averageOwnLink', {5, 'afni1.mat', 6, 'afni2.mat'}, 1, 'Averages', ...
                       'x', 'd', {}, {'Averages', 1, 'afni1.mat'});
cases(end+1) = oneCase('concatOwnLink', {}, 1, 'Concatenation', 'x', 'd', {}, ...
                       {'Concatenation', 1, 'ev1.mat'});

function c = oneCase(label, links, scan, group, stimVar, how, aux, own)
if nargin < 6 || isempty(how), how = 'd'; end
if nargin < 7, aux = {}; end
if nargin < 8, own = {}; end
c = struct('label', label, 'links', {links}, 'scan', scan, 'group', group, 'var', {stimVar}, ...
           'how', how, 'aux', {aux}, 'own', {own});

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% one case
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function c = runCase(spec, sessionDir, standInDir)
% a new view, every scan unlinked then the case's links and auxParams, the group and scan, then
% loadScan + getStimvol (or getStimvol of the view) in evalc; every view deleted
c = spec;
c.printed = '';
c.loadPrinted = '';
c.linkPrinted = '';
c.ok = false;
c.outClass = '';
c.out = struct;
c.error = '';
c.identifier = '';
c.stack = struct('file', {}, 'name', {}, 'line', {});
c.stackText = '';
c.positions = {};
c.dStimfile = {};
c.mrErrorDlgFile = '';
c.lastWarning = '';
c.lastWarningId = '';
c.deleteError = '';
try
  cd(sessionDir);
  v = newView;
  % newView runs mlrPath mrTools, which can put mrTools back above the stand-in (mlrPath.m:
  % 222-243): the stand-in on top again, and which one the case uses recorded
  addpath(standInDir);
  clear mrErrorDlg
  if ~contains(which('mrErrorDlg'), standInDir)
    rmpath(standInDir);
    addpath(standInDir);
    clear mrErrorDlg
  end
  c.mrErrorDlgFile = which('mrErrorDlg');
  links = spec.links;
  own = spec.own;
  c.linkPrinted = evalc('v = setLinks(v, links, own);');
  v = setAux(v, spec.aux);
  g = viewGet(v, 'groupNum', spec.group);
  v = viewSet(v, 'curGroup', g);
  v = viewSet(v, 'curScan', spec.scan);
  c.positions = positions(v, spec.scan, g);
  stimVar = spec.var;
  if strcmp(spec.how, 'view')
    lastwarn('');
    [c.printed, out, err] = callCaptured(@() getStimvol(v, stimVar));
    [c.lastWarning, c.lastWarningId] = lastwarn;
  else
    [c.loadPrinted, d, err] = callCaptured(@() loadScan(v, spec.scan, g, 0));
    if ~isempty(err), rethrow(err); end
    c.dStimfile = stimfileNames(d.stimfile);
    lastwarn('');
    [c.printed, out, err] = callCaptured(@() getStimvol(d, stimVar));
    [c.lastWarning, c.lastWarningId] = lastwarn;
  end
  if isempty(err)
    c.ok = true;
    c.outClass = class(out);
    c.out = recordOut(out);
  else
    c = recordError(c, err);
  end
catch err
  if isempty(c.error), c = recordError(c, err); end
end
% (an error here must not stop the remaining cases or the final unlink and re-save)
try
  deleteAllViews;
catch err
  c.deleteError = err.message;
  clear global MLR
end
cd(sessionDir);

function v = setLinks(v, links, own)
% every scan of every group unlinked (viewSet stimFileName [], which saves mrSession.mat each
% time), then the case's links: on group Raw ({scan, name or cell of names, ...}) and on scans of
% other groups themselves ({group name, scan, name, ...})
for g = 1:viewGet(v, 'numberOfGroups')
  for s = 1:viewGet(v, 'nScans', g)
    v = viewSet(v, 'stimFileName', [], s, g);
  end
end
for k = 1:2:numel(links)
  v = viewSet(v, 'stimFileName', links{k+1}, links{k}, 1);
end
for k = 1:3:numel(own)
  v = viewSet(v, 'stimFileName', own{k+2}, own{k+1}, viewGet(v, 'groupNum', own{k}));
end

function v = setAux(v, aux)
% the case's auxParams ({scan, group name, paramName, value, ...}) in memory: viewSet auxParam
% does not save, and the links were saved before -- the next case's newView reads mrSession.mat
% without them
for k = 1:4:numel(aux)
  v = viewSet(v, 'auxParam', aux{k+2}, aux{k+3}, aux{k}, viewGet(v, 'groupNum', aux{k+1}));
end

function p = positions(v, s, g)
% viewGet stimfile with removeEmpties 0 (viewGet.m:332-345): per entry its file name(s), '' for
% none (an error's text when viewGet fails)
p = {};
try
  sf = viewGet(v, 'stimfile', s, g, 0);
catch err
  p = {['error: ' err.message]};
  return
end
for i = 1:numel(sf)
  p{end+1} = stimfileNames(sf{i}); %#ok<AGROW>
end

function n = stimfileNames(x)
% a loaded stimfile's file name and type ({name, filetype}); a cell of them for a cell; '' for
% nothing
if isempty(x)
  n = '';
elseif iscell(x)
  n = cell(1, numel(x));
  for i = 1:numel(x)
    n{i} = stimfileNames(x{i});
  end
elseif isstruct(x)
  name = '';
  ftype = '';
  if isfield(x, 'filename'), [~, f, e] = fileparts(x.filename); name = [f e]; end
  if isfield(x, 'filetype'), ftype = x.filetype; end
  n = {name, ftype};
else
  n = class(x);
end

function o = recordOut(out)
% what getStimvol returned: d's fields, or the stimvol cell of the view form
o = struct;
if isstruct(out)
  fields = {'stimvol', 'stimNames', 'stimDurations', 'designSupersampling', ...
            'estimationSupersampling', 'trialNum', 'junkFrames'};
  for i = 1:numel(fields)
    if isfield(out, fields{i})
      o.(fields{i}) = out.(fields{i});
    end
  end
else
  o.stimvol = out;
end

function [txt, out, err] = callCaptured(fn)
% fn() in evalc: its printout, what it returned, its error (returned)
out = [];
err = [];
txt = evalc('[out, err] = callAndCatch(fn);');

function [out, err] = callAndCatch(fn)
out = [];
err = [];
try
  out = fn();
catch e
  err = e;
end

function deleteAllViews
% every view deleted (deleting the last one clears MLR; the view numbers are read first, MLR is
% not touched after a deleteView)
nums = [];
try
  nums = viewGet([], 'viewnums');
catch
end
for vn = nums
  deleteView(vn);
end
clear global MLR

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
outName = fullfile(thisDir, 'reference_stimvol.mat');
% plain save (v7): mrpytools cannot read HDF5/-v7.3 files
save(outName, 'ref', '-v7');
disp(sprintf('(stimvol_check) wrote %s', outName));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the files
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function writeRun(filename, scan, dims, frames, sform)
% a float32 run: 1000*scan + 100*x + 10*y + z + frame/100; qform = sform; frame period 1.5 s
% (xyzt_units: mm and s)
[X, Y, Z, T] = ndgrid(1:dims(1), 1:dims(2), 1:dims(3), 1:frames);
data = single(1000*scan + 100*X + 10*Y + Z + T/100);
hdr = cbiCreateNiftiHeader(data);
hdr = cbiSetNiftiQform(hdr, sform);
hdr = cbiSetNiftiSform(hdr, sform);
hdr.pixdim(5) = 1.5;
hdr.xyzt_units = 10;
cbiWriteNifti(filename, data, hdr, 'float32');

function writeEventTimes(filename, times, durations, names)
% an event-times stimfile (viewGetLoadStimFile's 'eventtimes'): mylog.stimtimes_s, and
% mylog.stimdurations_s and mylog.stimNames when given
mylog = struct;
mylog.stimtimes_s = times;
if ~isempty(durations), mylog.stimdurations_s = durations; end
if ~isempty(names), mylog.stimNames = names; end
save(filename, 'mylog', '-v7');

function resaveV7(sessionDir)
% every MAT-file of the session saved again with -v7 (mrpytools cannot read the v7.3 files
% MATLAB's MAT-file preference may choose): mrSession.mat and the groups' TSeries sidecars
files = [dir(fullfile(sessionDir, '*.mat')); dir(fullfile(sessionDir, '*', 'TSeries', '*.mat'))];
for i = 1:numel(files)
  f = fullfile(files(i).folder, files(i).name);
  s = load(f);
  save(f, '-struct', 's', '-v7');
end

function writeStandIns(d)
% mrErrorDlg's stand-in, in a folder of its own (on the path for the run)
mkdir(d);
writeLines(fullfile(d, 'mrErrorDlg.m'), {
  'function mrErrorDlg(errstr, varargin)'
  '% stimvol_check''s stand-in: an error the case records (mrTools'' own stops in the debugger'
  '% when the verbose preference is ''No'')'
  'error(''stimvol_check:mrErrorDlg'', ''%s'', errstr);'});

function writeLines(f, lines)
fid = fopen(f, 'w');
if fid == -1
  error('(stimvol_check) Could not write %s', f);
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
    disp(sprintf('(stimvol_check) Deleted %s, which mrTools made during the check', prefsFile));
  end
  return
end
if ~isequal(readBytesIfFile(prefsFile), prefsBytes)
  fid = fopen(prefsFile, 'w');
  if fid == -1
    warning('(stimvol_check) Could not restore %s', prefsFile);
    return
  end
  fwrite(fid, prefsBytes, 'uint8');
  fclose(fid);
  disp(sprintf('(stimvol_check) Restored %s as it was before', prefsFile));
end

function cleanUp(origDir, origPath, tmpDir, prefsFile, prefsExisted, prefsBytes, backtraceState)
% back as it was: the current folder, the path (no stand-in left), the preferences, the warning
% backtrace, no MLR
cd(origDir);
path(origPath);
rehash;
clear mrErrorDlg
warning(backtraceState, 'backtrace');
restorePrefs(prefsFile, prefsExisted, prefsBytes);
% mrSetPref writes the whole global mrDEFAULTS back: cleared, the next mrGetPref reads the
% restored file
clear global mrDEFAULTS
clear global MLR
if exist(tmpDir, 'dir')
  rmdir(tmpDir, 's');
end
