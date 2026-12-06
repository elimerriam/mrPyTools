function loadroitseries_check
% loadroitseries_check.m
%
%   usage: loadroitseries_check
%  purpose: MATLAB side of the validation of loadROITSeries (mrLoadRet/File/loadROITSeries.m) with
%           getROICoordinates' struct form and getROICoordinatesMatching, ported on 2026-12-05
%           (src/mrpytools/io/roitseries.py, core/roi_coords.py, core/getargs.py;
%           docs/differences.md, "loadROITSeries"). Writes <this folder>/reference_loadroitseries.mat
%           for tests/test_loadroitseries_reference.py, and the synthetic session it ran on into
%           <this folder>/out/loadroitseries/session/ (made new at each run), which the Python test
%           copies: three float32 runs written with cbiWriteNifti -- run01 10x8x6 voxels of 2x2x3
%           mm, 12 frames, voxel (7,4,2) NaN in frame 5; run02 8x7x5 voxels of 2.5x2.5x3.5 mm with
%           a shifted sform, 10 frames, voxel (5,4,2) NaN in every frame; run03 as run01 shifted
%           2 mm in x -- (each value 1000*scan + 100*x + 10*y + z + frame/100), made a session by
%           mrInit (descriptions one, two, three; run01 with one junk frame), a group MotionComp
%           holding a copy of run01 (saveNewTSeries), ROI files in ROIs/ (onlyfile, two -- two
%           ROI variables roiA and roiB named alpha and beta --, lV1 with other voxels than the
%           loaded lV1, cwdroi, notroi -- a struct that is no ROI --, mixed -- an ROI and a
%           number) and cwdroi.mat in the session folder (another cwdroi: the current folder's
%           wins); its mrSession.mat saved again with -v7.
%           Each case starts from a new view with the ROIs lV1, rV1, edge, far and empty
%           installed (viewSet newROI; all in run01's voxels), the current group and scan set,
%           and calls loadROITSeries once, its printout captured by evalc through a helper that
%           returns the error instead of throwing it (evalc drops its capture when its expression
%           throws). Recorded per case: the printout, what loadROITSeries returned (a struct, a
%           cell of them or {}), the error with its stack, and the view as MLR holds it afterwards
%           -- its ROI names, their coordinates, roiGroup, the current group and scan, the views
%           open --, which shows MATLAB's side effect: getROICoordinates installs each ROI struct
%           in the view (viewSet newROI) and writes MLR.views from loadROITSeries' stale copy.
%           The cases: every form of roiname (loaded names, numbers, files, structs, a struct array,
%           cells mixing them, a path whose last part names a loaded ROI, a file not found, a file
%           with a variable that is no struct, numbers out of range, a fraction, a vector, a name
%           with another extension, an ROI named with one character -- without and with a current
%           ROI), scan lists, groups by number and name, the default scan, scans and groups that do
%           not exist, every loadType, keepNAN, straightXform, matchScanNum / matchGroupNum (voxels
%           inside and outside the target scan, duplicates, a box of matched voxels of the target
%           scan's size, a match group that does not exist, a matchGroupNum without matchScanNum),
%           getArgs' forms and messages, the
%           traps ('keepNAN','false', 'straightXform','0', 'loadType=Block', a text matchScanNum,
%           'scanList=[1 2]' and 'groupNum=2' as options), a previous result passed back in, the ROI
%           dialog (mlrGetPathStrDialog answered by a stand-in: two files, and Cancel), no
%           arguments, a view that is not valid, an empty view; and three probes (disppercent's
%           printout, dir's listing, fileparts([])).
%           Several cases end with an error on purpose (MATLAB's crashes the port fixes): the
%           script's last line says how many.
%           Never touches your data: it writes only into <this folder>/out/loadroitseries/, the
%           reference and a temporary folder of its own (tempname: the stand-ins for mrErrorDlg,
%           which raises -- mrTools' own stops in the debugger when the verbose preference is
%           'No' -- and for mlrGetPathStrDialog), which it deletes at the end. Each case puts the
%           stand-ins back on top of the path after its newView (whose mlrPath can put mrTools
%           above them) and records which mrErrorDlg and mlrGetPathStrDialog it used. The
%           preferences verbose ('No': no warning dialogs) and defaultPrecision ('double') are set
%           for the run; ~/.mrDefaults.mat is put back as it was (deleted if the run made it), the
%           preferences in memory cleared, the path put back. Every case is in try/catch: one that
%           fails records its error and the rest run; the reference is saved after each case.
%           ref.meta (referenceMeta.m) records the MATLAB version, the mrTools commit and the date
%           for validation/reference_manifest.json. Run it with mrLoadRet not running.
%
%   example:
%     addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
%     loadroitseries_check

thisDir = fileparts(mfilename('fullpath'));
outDir = fullfile(thisDir, 'out', 'loadroitseries');
sessionDir = fullfile(outDir, 'session');
origDir = pwd;
origPath = path;

global MLR
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(loadroitseries_check) Please quit mrLoadRet first (mrQuit), then run loadroitseries_check again.');
end
clear global MLR

ref = struct;
ref.meta = referenceMeta(mfilename, {});
ref.matlabVersion = version;
ref.date = datestr(now);
ref.loadROITSeriesFile = which('loadROITSeries');
ref.getROICoordinatesFile = which('getROICoordinates');

% the stand-ins (mrErrorDlg raises; mlrGetPathStrDialog answers from the global), the
% preferences as they are, the cleanup
tmpDir = tempname;
mkdir(tmpDir);
standInDir = fullfile(tmpDir, 'standins');
writeStandIns(standInDir);
prefsFile = mrDefaultsFilename;
prefsExisted = isfile(prefsFile);
prefsBytes = readBytesIfFile(prefsFile);
global gLoadROICheck
gLoadROICheck = struct('dialog', {[]}, 'dialogCalls', {{}});
cleanupObj = onCleanup(@() cleanUp(origDir, origPath, tmpDir, prefsFile, prefsExisted, prefsBytes));
addpath(standInDir);
clear mrErrorDlg mlrGetPathStrDialog
ref.mrErrorDlgFile = which('mrErrorDlg');
ref.dialogFile = which('mlrGetPathStrDialog');

% verbose 'No' (mrWarnDlg prints only) and defaultPrecision 'double' for the run (mrSetPref saves
% ~/.mrDefaults.mat: put back at the end)
ref.prefsBefore = struct('verbose', mrGetPref('verbose'), ...
                         'defaultPrecision', mrGetPref('defaultPrecision'));
mrSetPref('verbose', 'No', false);
mrSetPref('defaultPrecision', 'double', false);
ref.prefs = struct('verbose', mrGetPref('verbose'), ...
                   'defaultPrecision', mrGetPref('defaultPrecision'));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the synthetic session
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
if isfolder(outDir), rmdir(outDir, 's'); end
mkdir(fullfile(sessionDir, 'Raw', 'TSeries'));
S1 = [2 0 0 -10; 0 2 0 -8; 0 0 3 -9; 0 0 0 1];
S2 = [2.5 0 0 -7; 0 2.5 0 -10; 0 0 3.5 -7.5; 0 0 0 1];
S3 = S1;
S3(1, 4) = -8;
ref.sforms = {S1, S2, S3};
writeRun(fullfile(sessionDir, 'Raw', 'TSeries', 'run01.nii'), 1, [10 8 6], 12, S1, [7 4 2 5]);
writeRun(fullfile(sessionDir, 'Raw', 'TSeries', 'run02.nii'), 2, [8 7 5], 10, S2, [5 4 2 0]);
writeRun(fullfile(sessionDir, 'Raw', 'TSeries', 'run03.nii'), 3, [10 8 6], 12, S3, zeros(0, 4));
cd(sessionDir);
[sp, gp] = mrInit([], [], 'justGetParams=1', 'defaultParams=1');
gp.description = {'one', 'two', 'three'};
gp.junkFrames = [1 0 0];
gp.nFrames = gp.totalFrames - gp.junkFrames;
ref.mrInitPrinted = evalc('mrInit(sp, gp, ''makeReadme=0'');');
clear global MLR
v = newView;
v = viewSet(v, 'newGroup', 'MotionComp');
v = viewSet(v, 'curGroup', 2);
sp2 = struct('fileName', 'mc01.nii', 'description', 'mc', 'junkFrames', 0);
sp2.originalFileName = {'run01.nii'};
sp2.originalGroupName = {'Raw'};
v = saveNewTSeries(v, fullfile(sessionDir, 'Raw', 'TSeries', 'run01.nii'), sp2);
roiDir = viewGet(v, 'roiDir');
deleteView(v);
clear global MLR
% (-v7: mrpytools cannot read the v7.3 files MATLAB's MAT-file preference may choose)
l = load(fullfile(sessionDir, 'mrSession.mat'));
session = l.session;
groups = l.groups;
save(fullfile(sessionDir, 'mrSession.mat'), 'session', 'groups', '-v7');
cd(sessionDir);
ref.homeDir = pwd;
if ~isfolder(roiDir), mkdir(roiDir); end
ref.roiDir = roiDir;

% the ROIs: installed in each case's view, in the files, passed as structs
viewROIs = {makeROI('lV1', 6:8, 3:5, 2:3, S1), makeROI('rV1', 1:3, 6:8, 4:6, S1), ...
            makeROI('edge', 9:11, 1:2, 1, S1), makeROI('far', 50, 50, 50, S1), ...
            makeROI('empty', [], [], [], S1)};
ref.viewROIs = viewROIs;
lV1 = makeROI('lV1', 2:3, 2:3, 2, S1);
save(fullfile(roiDir, 'lV1.mat'), 'lV1', '-v7');
onlyfile = makeROI('onlyfile', 4:5, 4:5, 3, S1);
save(fullfile(roiDir, 'onlyfile.mat'), 'onlyfile', '-v7');
roiA = makeROI('alpha', 2:3, 2, 2, S1);
roiB = makeROI('beta', 8, 7:8, 5, S1);
save(fullfile(roiDir, 'two.mat'), 'roiA', 'roiB', '-v7');
cwdroi = makeROI('cwdroi', 1, 1, 1, S1);
save(fullfile(roiDir, 'cwdroi.mat'), 'cwdroi', '-v7');
cwdroi = makeROI('cwdroi', 2, 2, 2, S1);
save(fullfile(sessionDir, 'cwdroi.mat'), 'cwdroi', '-v7');
params = struct('a', 1);
save(fullfile(roiDir, 'notroi.mat'), 'params', '-v7');
good = makeROI('good', 3, 3, 3, S1);
junk = 5;
save(fullfile(roiDir, 'mixed.mat'), 'good', 'junk', '-v7');
st = struct;
st.s1 = makeROI('s1', 4, 4, 2, S1);
st.s2 = makeROI('s2', 5, 5, 3, S1);
st.structroi = makeROI('structroi', 4, 4:5, 2, S1);
st.lV1other = makeROI('lV1', 2, 2, 2, S1);
st.bad = struct('name', 'bad', 'foo', 1);
st.noName = struct('foo', 1);
st.array = [viewROIs{:}];
st.a = makeROI('a', 4, 4, 2, S1);
st.whole = makeROI('whole', 1:10, 1:8, 1:6, S1);
ref.structs = st;

% mrGlobals' and mlrPath's first-time messages, outside the printouts recorded
v = newView;
deleteView(v);
clear global MLR
saveRef(thisDir, ref);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% probes
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
ref.disppercentProbe = evalc('disppercent(-inf,''(probe) Message''); disppercent(inf);');
ref.disppercentProbe2 = evalc(['disppercent(-inf,''(probe) Two''); disppercent(0.5); ' ...
                               'disppercent(1); disppercent(inf);']);
ref.dirProbe = evalc('dir(fullfile(roiDir,''*.mat''))');
try
  [a, b, c] = fileparts([]);
  ref.filepartsEmpty = sprintf('ok [%s] [%s] [%s]', a, b, c);
catch err
  ref.filepartsEmpty = ['error: ' err.message];
end
saveRef(thisDir, ref);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the cases
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
cases = caseList(st, roiDir);
ref.cases = {};
for k = 1:numel(cases)
  ref.cases{end+1} = runCase(cases(k), viewROIs, sessionDir, standInDir);
  saveRef(thisDir, ref);
end
nErrors = sum(cellfun(@(c) ~isempty(c.error), ref.cases));
fprintf(['(loadroitseries_check) %i cases, %i ended with an error (several do so on purpose: ' ...
         'MATLAB''s crashes the port fixes). Now run pytest ' ...
         'tests/test_loadroitseries_reference.py in ~/proj/mrPyTools.\n'], numel(ref.cases), nErrors);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the case list
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function cases = caseList(st, roiDir)
% each: label, the arguments ('$view': the case's view, '$result': the result of the arguments
% in pre), the current [group scan] -- or [group scan roi] -- set first, pre, what the dialog
% stand-in returns
V = '$view';
R = '$result';
cases = struct('label', {}, 'args', {}, 'start', {}, 'pre', {}, 'dialog', {});
% the forms of roiname
cases(end+1) = oneCase('name', {V, 'lV1', 1, 1});
cases(end+1) = oneCase('nameKeepNAN', {V, 'lV1', 1, 1, 'keepNAN', true});
cases(end+1) = oneCase('nameVox', {V, 'lV1', 1, 1, 'loadType=vox'});
cases(end+1) = oneCase('nameVoxKeepNAN', {V, 'lV1', 1, 1, 'loadType=vox', 'keepNAN=1'});
cases(end+1) = oneCase('nameNone', {V, 'lV1', 1, 1, 'loadType=none'});
cases(end+1) = oneCase('number', {V, 2, 1, 1});
cases(end+1) = oneCase('numbers', {V, {1, 2}, 1, 1});
cases(end+1) = oneCase('numberOut', {V, 9, 1, 1});
cases(end+1) = oneCase('numberZero', {V, 0, 1, 1});
cases(end+1) = oneCase('numberFrac', {V, 1.5, 1, 1});
cases(end+1) = oneCase('numberVector', {V, [1 2], 1, 1});
cases(end+1) = oneCase('file', {V, 'onlyfile', 1, 1});
cases(end+1) = oneCase('fileExt', {V, 'onlyfile.mat', 1, 1});
cases(end+1) = oneCase('fileFullPath', {V, fullfile(roiDir, 'onlyfile'), 1, 1});
cases(end+1) = oneCase('fileTwoVars', {V, 'two', [1 3], 1});
cases(end+1) = oneCase('cwdWins', {V, 'cwdroi', 1, 1});
cases(end+1) = oneCase('missing', {V, 'nosuch', 1, 1});
cases(end+1) = oneCase('pathOfLoaded', {V, fullfile(roiDir, 'lV1'), 1, 1});
cases(end+1) = oneCase('pathOfLoadedExt', {V, fullfile(roiDir, 'lV1.mat'), 1, 1});
cases(end+1) = oneCase('struct', {V, st.structroi, 1, 1});
cases(end+1) = oneCase('structSameName', {V, st.lV1other, 1, 1});
cases(end+1) = oneCase('structArray', {V, st.array, 1, 1, 'loadType=none'});
cases(end+1) = oneCase('twoStructs', {V, {st.s1, st.s2}, 1, 1});
cases(end+1) = oneCase('nameThenStruct', {V, {'lV1', st.s2}, 1, 1});
cases(end+1) = oneCase('fileThenStruct', {V, {'two', st.s1}, 1, 1});
cases(end+1) = oneCase('numberThenStruct', {V, {st.s1, 2, st.s2}, 1, 1});
cases(end+1) = oneCase('invalidStruct', {V, st.bad, 1, 1});
cases(end+1) = oneCase('structNoName', {V, st.noName, 1, 1});
cases(end+1) = oneCase('notRoiFile', {V, 'notroi', 1, 1});
cases(end+1) = oneCase('mixedFile', {V, 'mixed', 1, 1});
cases(end+1) = oneCase('emptyRoi', {V, 'empty', 1, 1});
cases(end+1) = oneCase('farRoi', {V, 'far', 1, 1});
cases(end+1) = oneCase('edgeRoi', {V, 'edge', 1, 1});
cases(end+1) = oneCase('entriesNothing', {V, {'lV1', [], true}, 1, 1, 'loadType=none'});
% scans and groups
cases(end+1) = oneCase('scans', {V, 'lV1', [1 2 3], 1, 'keepNAN', true});
cases(end+1) = oneCase('groupByName', {V, 'lV1', 1, 'MotionComp', 'keepNAN', true});
cases(end+1) = oneCase('groupByNumber', {V, 'lV1', 1, 2, 'keepNAN', true});
cases(end+1) = oneCase('scanDefault', {V, 'lV1'}, [1 2]);
cases(end+1) = oneCase('scanDefaultOtherGroup', {V, 'lV1', [], 'MotionComp'}, [1 3]);
cases(end+1) = oneCase('scanBeyond', {V, 'lV1', 9, 1});
cases(end+1) = oneCase('scanZero', {V, 'lV1', 0, 1});
cases(end+1) = oneCase('groupUnknown', {V, 'lV1', 1, 'NoGroup'});
cases(end+1) = oneCase('groupOut', {V, 'lV1', 1, 3});
cases(end+1) = oneCase('straight', {V, 'rV1', 2, 1, 'straightXform=1', 'keepNAN', true});
cases(end+1) = oneCase('straightLV1', {V, 'lV1', 2, 1, 'straightXform=1', 'keepNAN', true});
cases(end+1) = oneCase('defaultScan2', {V, 'lV1', 2, 1, 'keepNAN', true});
% matching
cases(end+1) = oneCase('matchInside', {V, 'lV1', 2, 1, 'keepNAN', true, 'matchScanNum=1'});
cases(end+1) = oneCase('matchInsideDrop', {V, 'lV1', 2, 1, 'matchScanNum=1'});
cases(end+1) = oneCase('matchVox', {V, 'lV1', 2, 1, 'matchScanNum=1', 'loadType=vox', ...
                                    'keepNAN', true});
cases(end+1) = oneCase('matchGroup', {V, 'lV1', 2, 1, 'matchScanNum=1', 'matchGroupNum=2', ...
                                      'keepNAN', true});
cases(end+1) = oneCase('matchGroupName', {V, 'lV1', 2, 1, 'matchScanNum=1', ...
                                          'matchGroupNum=MotionComp', 'keepNAN', true});
cases(end+1) = oneCase('matchStraight', {V, 'lV1', 2, 1, 'matchScanNum=1', 'straightXform=1', ...
                                         'keepNAN', true});
cases(end+1) = oneCase('matchOutside', {V, 'rV1', 2, 1, 'matchScanNum=1', 'keepNAN', true});
cases(end+1) = oneCase('matchOutsideVox', {V, 'rV1', 2, 1, 'matchScanNum=1', 'loadType=vox'});
cases(end+1) = oneCase('matchOutsideNone', {V, 'rV1', 2, 1, 'matchScanNum=1', 'loadType=none'});
cases(end+1) = oneCase('matchBadScan', {V, 'lV1', 2, 1, 'matchScanNum=7'});
cases(end+1) = oneCase('matchGroupUnknown', {V, 'lV1', 2, 1, 'matchScanNum=1', ...
                                             'matchGroupNum=Nope'});
cases(end+1) = oneCase('matchGroupOut', {V, 'lV1', 2, 1, 'matchScanNum=1', 'matchGroupNum=5'});
% getArgs' forms and messages
cases(end+1) = oneCase('argsMiscap', {V, 'lV1', 1, 1, 'keepnan=1'});
cases(end+1) = oneCase('argsUnknown', {V, 'lV1', 1, 1, 'foo=3'});
cases(end+1) = oneCase('argsTwice', {V, 'lV1', 1, 1, 'loadType=vox', 'loadType=none'});
cases(end+1) = oneCase('argsTwiceEmptyFirst', {V, 'lV1', 1, 1, 'loadType=[]', 'loadType=none'});
cases(end+1) = oneCase('argsNotName', {V, 'lV1', 1, 1, 5});
cases(end+1) = oneCase('argsBareLast', {V, 'lV1', 1, 1, 'loadType=none', 'keepNAN'});
cases(end+1) = oneCase('argsBareBeforeEq', {V, 'lV1', 1, 1, 'keepNAN', 'loadType=vox'});
cases(end+1) = oneCase('argsQuoted', {V, 'lV1', 1, 1, 'loadType=''vox'''});
cases(end+1) = oneCase('argsUnknownLocal', {V, 'lV1', 1, 1, 'scanList=[1 2]'});
% the traps
cases(end+1) = oneCase('trapKeepNANfalse', {V, 'lV1', 1, 1, 'keepNAN', 'false'});
cases(end+1) = oneCase('trapKeepNANeqFalse', {V, 'lV1', 1, 1, 'keepNAN=false'});
cases(end+1) = oneCase('trapStraight0', {V, 'lV1', 2, 1, 'straightXform', '0', 'keepNAN', true});
cases(end+1) = oneCase('trapLoadTypeCaps', {V, 'lV1', 1, 1, 'loadType=Block'});
cases(end+1) = oneCase('trapMatchScanText', {V, 'lV1', 2, 1, 'matchScanNum', '1'});
% a previous result passed back in
cases(end+1) = oneCase('backVox', {V, R, 3, 1, 'loadType=vox'}, [1 1], ...
                       {V, 'rV1', 1, 1, 'keepNAN', true});
cases(end+1) = oneCase('backNone', {V, R, 3, 1, 'loadType=none'}, [1 1], ...
                       {V, 'rV1', 1, 1, 'keepNAN', true});
cases(end+1) = oneCase('backMatch', {V, R, 2, 1, 'matchScanNum=1', 'keepNAN', true}, [1 1], ...
                       {V, 'lV1', 1, 1, 'keepNAN', true});
cases(end+1) = oneCase('backVoxFrames', {V, R, 2, 1, 'loadType=vox'}, [1 1], ...
                       {V, 'rV1', 1, 1, 'keepNAN', true});
% the dialog (the stand-in for mlrGetPathStrDialog), the view
cases(end+1) = oneCase('dialogPick', {V, [], 1, 2, 'foo=1'}, [1 1], {}, ...
                       {fullfile(roiDir, 'onlyfile.mat'), fullfile(roiDir, 'two.mat')});
cases(end+1) = oneCase('dialogCancel', {V, [], 1, 2, 'bar=1'}, [1 1], {}, []);
cases(end+1) = oneCase('noArgs', {});
cases(end+1) = oneCase('invalidView', {struct('a', 1), 'lV1'});
cases(end+1) = oneCase('emptyView', {[], 'onlyfile', 1, 1});
% added after the review of 2026-12-05: an option MATLAB does not use, a name with another
% extension (stripext: ROIs/onlyfile.mat), an ROI named with one character (viewGet roiNum's
% isscalar branch: the current ROI's voxels -- none in a view without one; start(3) sets the
% current ROI), an ROI on every voxel of run01 matched into run03 (a box of run03's size shifted
% in x: cbiReadNifti reads the whole file), groupNum as an unknown option (getArgs assigns it)
cases(end+1) = oneCase('matchGroupUnused', {V, 'lV1', 1, 1, 'matchGroupNum=Nope'});
cases(end+1) = oneCase('fileDotted', {V, 'onlyfile.5', 1, 1});
cases(end+1) = oneCase('oneChar', {V, st.a, 1, 1});
cases(end+1) = oneCase('oneCharCurROI', {V, st.a, 1, 1}, [1 1 2]);
cases(end+1) = oneCase('matchShiftedBox', {V, st.whole, 3, 1, 'matchScanNum=1', 'keepNAN', true});
cases(end+1) = oneCase('argsUnknownGroup', {V, 'lV1', 1, 1, 'groupNum=2'});

function c = oneCase(label, args, start, pre, dialog)
if nargin < 3, start = [1 1]; end
if nargin < 4, pre = {}; end
if nargin < 5, dialog = []; end
c = struct('label', label, 'args', {args}, 'start', start, 'pre', {pre}, 'dialog', {dialog});

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% one case
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function c = runCase(spec, viewROIs, sessionDir, standInDir)
% a new view with the ROIs, the start group, scan (and current ROI), the pre call, then
% loadROITSeries in evalc; the view as MLR holds it afterwards; every view deleted
global gLoadROICheck
c = spec;
c.printed = '';
c.ok = false;
c.out = {};
c.preOut = [];
c.prePrinted = '';
c.error = '';
c.identifier = '';
c.stack = struct('file', {}, 'name', {}, 'line', {});
c.stackText = '';
c.viewNums = [];
c.roiNames = {};
c.roiCoords = {};
c.roiGroup = {};
c.curGroup = [];
c.curScan = [];
c.otherViewROINames = {};
c.dialogCalls = {};
c.mrErrorDlgFile = '';
c.dialogFile = '';
viewNum = [];
try
  cd(sessionDir);
  v = newView;
  % newView runs mlrPath mrTools, which can put mrTools back above the stand-ins (mlrPath.m:
  % 222-243): the stand-ins on top again, and which ones the case uses recorded
  addpath(standInDir);
  clear mrErrorDlg mlrGetPathStrDialog
  if ~contains(which('mrErrorDlg'), standInDir) || ~contains(which('mlrGetPathStrDialog'), standInDir)
    rmpath(standInDir);
    addpath(standInDir);
    clear mrErrorDlg mlrGetPathStrDialog
  end
  c.mrErrorDlgFile = which('mrErrorDlg');
  c.dialogFile = which('mlrGetPathStrDialog');
  viewNum = viewGet(v, 'viewNum');
  for k = 1:numel(viewROIs)
    v = viewSet(v, 'newROI', viewROIs{k});
  end
  v = viewSet(v, 'curGroup', spec.start(1));
  v = viewSet(v, 'curScan', spec.start(2));
  if numel(spec.start) >= 3
    v = viewSet(v, 'curROI', spec.start(3));
  end
  pre = [];
  if ~isempty(spec.pre)
    preArgs = substitute(spec.pre, v, []);
    [c.prePrinted, pre, preErr] = callCaptured(preArgs);
    if ~isempty(preErr), rethrow(preErr); end
    c.preOut = pre;
    v = viewGet([], 'view', viewNum);       % (the view as the pre call left it in MLR)
  end
  args = substitute(spec.args, v, pre);
  gLoadROICheck.dialog = spec.dialog;
  gLoadROICheck.dialogCalls = {};
  [c.printed, out, err] = callCaptured(args);
  c.out = out;
  c.dialogCalls = gLoadROICheck.dialogCalls;
  if isempty(err)
    c.ok = true;
  else
    c = recordError(c, err);
  end
catch err
  if isempty(c.error), c = recordError(c, err); end
end
% the view as MLR holds it now (getROICoordinates' side effect)
try
  c.viewNums = viewGet([], 'viewnums');
  if ~isempty(viewNum) && any(c.viewNums == viewNum)
    vg = viewGet([], 'view', viewNum);
    n = numel(vg.ROIs);
    c.roiNames = cell(1, n);
    c.roiCoords = cell(1, n);
    for k = 1:n
      c.roiNames{k} = vg.ROIs(k).name;
      c.roiCoords{k} = vg.ROIs(k).coords;
    end
    c.roiGroup = vg.roiGroup;
    c.curGroup = vg.curGroup;
    c.curScan = vg.curScan;
  end
  for vn = c.viewNums
    if isempty(viewNum) || vn ~= viewNum
      vo = viewGet([], 'view', vn);
      names = {};
      for k = 1:numel(vo.ROIs)
        names{end+1} = vo.ROIs(k).name; %#ok<AGROW>
      end
      c.otherViewROINames{end+1} = names;
    end
  end
catch err
  if isempty(c.error), c = recordError(c, err); end
end
deleteAllViews;
cd(sessionDir);

function args = substitute(args, v, result)
% '$view' -> the view, '$result' -> the pre call's result
for i = 1:numel(args)
  if ischar(args{i}) && strcmp(args{i}, '$view')
    args{i} = v;
  elseif ischar(args{i}) && strcmp(args{i}, '$result')
    args{i} = result;
  end
end

function [txt, out, err] = callCaptured(args)
% loadROITSeries(args{:}) in evalc: its printout, what it returned, its error (returned)
out = {};
err = [];
txt = evalc('[out, err] = callAndCatch(args);');

function [out, err] = callAndCatch(args)
out = {};
err = [];
try
  if isempty(args)
    out = loadROITSeries;
  else
    out = loadROITSeries(args{:});
  end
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
outName = fullfile(thisDir, 'reference_loadroitseries.mat');
% plain save (v7): mrpytools cannot read HDF5/-v7.3 files
save(outName, 'ref', '-v7');
disp(sprintf('(loadroitseries_check) wrote %s', outName));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the files
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function writeRun(filename, scan, dims, frames, sform, nanVoxels)
% a float32 run: 1000*scan + 100*x + 10*y + z + frame/100; nanVoxels rows [x y z frame] (frame
% 0: every frame) NaN; qform = sform; frame period 1.5 s (xyzt_units: mm and s)
[X, Y, Z, T] = ndgrid(1:dims(1), 1:dims(2), 1:dims(3), 1:frames);
data = single(1000*scan + 100*X + 10*Y + Z + T/100);
for i = 1:size(nanVoxels, 1)
  p = nanVoxels(i, :);
  if p(4) == 0
    data(p(1), p(2), p(3), :) = nan;
  else
    data(p(1), p(2), p(3), p(4)) = nan;
  end
end
hdr = cbiCreateNiftiHeader(data);
hdr = cbiSetNiftiQform(hdr, sform);
hdr = cbiSetNiftiSform(hdr, sform);
hdr.pixdim(5) = 1.5;
hdr.xyzt_units = 10;
cbiWriteNifti(filename, data, hdr, 'float32');

function roi = makeROI(name, xs, ys, zs, xform)
% an ROI in run01's voxels (xform, voxel size 2x2x3), its coordinates x by y by z (z fastest),
% normalized by isroi as viewSet newROI and saveROI keep them
c = zeros(4, 0);
for x = xs
  for y = ys
    for z = zs
      c(:, end+1) = [x; y; z; 1]; %#ok<AGROW>
    end
  end
end
roi = struct('name', name, 'viewType', 'Volume', 'color', 'blue', 'coords', c, 'xform', xform, ...
             'voxelSize', [2 2 3], 'sformCode', 1, 'date', '05-Dec-2026 12:00:00');
[~, roi] = isroi(roi);

function writeStandIns(d)
% mrErrorDlg's and mlrGetPathStrDialog's stand-ins, in a folder of their own (on the path for
% the run)
mkdir(d);
writeLines(fullfile(d, 'mrErrorDlg.m'), {
  'function mrErrorDlg(errstr, varargin)'
  '% loadroitseries_check''s stand-in: an error the case records (mrTools'' own stops in the'
  '% debugger when the verbose preference is ''No'')'
  'error(''loadroitseries_check:mrErrorDlg'', ''%s'', errstr);'});
writeLines(fullfile(d, 'mlrGetPathStrDialog.m'), {
  'function pathstr = mlrGetPathStrDialog(varargin)'
  '% loadroitseries_check''s stand-in for the ROI dialog: records the call, returns what the'
  '% case set (a cell of paths, or [] for Cancel)'
  'global gLoadROICheck'
  'gLoadROICheck.dialogCalls{end+1} = varargin;'
  'pathstr = gLoadROICheck.dialog;'});

function writeLines(f, lines)
fid = fopen(f, 'w');
if fid == -1
  error('(loadroitseries_check) Could not write %s', f);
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
    disp(sprintf('(loadroitseries_check) Deleted %s, which mrTools made during the check', prefsFile));
  end
  return
end
if ~isequal(readBytesIfFile(prefsFile), prefsBytes)
  fid = fopen(prefsFile, 'w');
  if fid == -1
    warning('(loadroitseries_check) Could not restore %s', prefsFile);
    return
  end
  fwrite(fid, prefsBytes, 'uint8');
  fclose(fid);
  disp(sprintf('(loadroitseries_check) Restored %s as it was before', prefsFile));
end

function cleanUp(origDir, origPath, tmpDir, prefsFile, prefsExisted, prefsBytes)
% back as it was: the current folder, the path (no stand-in left), the preferences, no MLR
cd(origDir);
path(origPath);
rehash;
clear mrErrorDlg mlrGetPathStrDialog
restorePrefs(prefsFile, prefsExisted, prefsBytes);
% mrSetPref writes the whole global mrDEFAULTS back: cleared, the next mrGetPref reads the
% restored file
clear global mrDEFAULTS
clear global MLR
clear global gLoadROICheck
if exist(tmpDir, 'dir')
  rmdir(tmpDir, 's');
end
