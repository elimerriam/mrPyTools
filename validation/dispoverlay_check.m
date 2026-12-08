function dispoverlay_check
% dispoverlay_check.m
%
%   usage: dispoverlay_check
%  purpose: MATLAB side of the validation of mrDispOverlay (mrLoadRet/Analysis/QuickAnalysis/
%           mrDispOverlay.m) and getMLRView (mrLoadRet/View/getMLRView.m) as mrpytools ports them
%           (src/mrpytools/analysis/dispoverlay.py, 2026-12-07; docs/differences.md, "mrDispOverlay
%           in the window (2026-12-07)"). Writes <this folder>/reference_dispoverlay.mat for
%           tests/test_dispoverlay_reference.py, and the synthetic session it ran on into
%           <this folder>/out/dispoverlay/session/ (made new at each run), which the Python test
%           copies: three float32 runs written with cbiWriteNifti -- run01 and run02 of 4x3x2
%           voxels, run03 of 3x3x2, 10 frames each (each value 1000*scan + 100*x + 10*y + z +
%           frame/100) --, made a session by mrInit (descriptions one, two, three), and a group
%           Second holding a copy of run01 (saveNewTSeries); its MAT-files saved again with -v7
%           right after this setup (so that a run stopped half-way leaves a session mrpytools
%           reads) and again at the end.
%           mrDispOverlay runs here only where it starts no mrLoadRet: with two outputs and no
%           view (MATLAB's nargout >= 2: a new view, deleted at the end), with saveName, or with
%           a view from newView (no figure) -- the window itself is the Python side's GUI tests.
%           Two analyses are made first, by mrDispOverlay itself with two outputs: erAnal (maps
%           A and B for scans 1 and 2 of Raw, overlay r2 with interrogator eventRelatedPlot,
%           function and guiFunction then set to eventRelated's), and existing (map A for scan 1,
%           overlay first); erAnal without its overlays field too.
%           Each case starts with no MLR (clear global MLR; mrGlobals in the session folder),
%           makes the case's view (none; a newView; a newView on group 1 with the analysis
%           existing installed by viewSet newAnalysis -- a newView that returns [] stops the case
%           with an error), puts the stand-in mrErrorDlg back on top of the path, and calls
%           mrDispOverlay once -- [v analysis] = mrDispOverlay(...), or v = mrDispOverlay(...)
%           where the case asks for one output, and only with a view: one output and no view
%           would start mrLoadRet, which the script refuses to call -- its printout captured
%           by evalc through a helper that returns the error instead of throwing it (evalc drops
%           its capture when its expression throws). Recorded per case: the printout, the error
%           with its stack, whether the returned v is empty, the returned analysis (whole: every
%           overlay field, the data per scan, the params with scanNum and tseriesFile, range,
%           clip, colormap, alpha, colormapType, interrogator, the analysis' own fields), the
%           saved file (found by its name under the session, loaded, then deleted), its place and
%           the name of its variable, whether MLR was cleared (deleteView of the last view clears
%           it) and which views live, the case's view afterwards (current group, scan, analyses,
%           overlays), and which mrErrorDlg was on top before and after the call.
%           The cases: one map; several maps for one scan with and without overlayNames (fewer
%           names than maps, names with a space, overlayName and overlayNames both, overlayNames
%           as one text); several scans with a map each and one map for all; too few maps (one
%           output and a view; two outputs and none); a cell of one map; a map with NaN; cmap,
%           colormapType, range and clip as one value, as cells and as strings ('range=[-1 2]');
%           a range that does not hold the clip (the preference overlayRangeBehaviour, recorded,
%           decides it); an empty option value; interrogator in both forms; analName (also one
%           with a space); params as a struct, as 'params.x' pairs and both; d (one scan, two
%           scans, with no maps with and without overlayNames); saveName (no view, a view, group
%           2, a name with a space, into the current analysis, into an analysis passed in, a
%           group given by name); a repeated option; unknown options; a quoted value; an argument
%           that is no text; a map of the wrong size; scan 3's own size; a scan and a group out
%           of range; a group by name; a view (both groups); the view's current analysis (an
%           overlay added, one of the same name, d without maps with and without overlayNames, a
%           save, another group, d with two scans); an analysis passed in (an overlay added, one
%           of the same name with and without an interrogator, no view, without an overlays
%           field, a save); and the probes: mrDispOverlay with no arguments (its help) and with
%           two, getMLRView with no view and with a view that has no figure, disppercent's
%           printout (also with a warning printed while its line is open).
%           Several cases end with an error on purpose (MATLAB's crashes the port fixes): the
%           script's last line says how many.
%           Never touches your data: it writes only into <this folder>/out/dispoverlay/, the
%           reference and a temporary folder of its own (tempname: the stand-in for mrErrorDlg,
%           which raises -- mrTools' own stops in the debugger when the verbose preference is
%           'No'), which it deletes at the end. The preferences verbose ('No': no warning
%           dialogs), defaultPrecision ('double') and overwritePolicy ('Overwrite': saveAnalysis
%           never asks) are set for the run, your values recorded first; ~/.mrDefaults.mat is put
%           back as it was (deleted if the run made it), the preferences in memory cleared, the
%           path put back. Every case is in try/catch, the deletion of its views too: one that
%           fails records its error and the rest run; the reference is saved after each case.
%           ref.meta (referenceMeta.m) records the MATLAB version, the mrTools commit and the date
%           for validation/reference_manifest.json. Run it with mrLoadRet not running.
%
%   example:
%     addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
%     dispoverlay_check

thisDir = fileparts(mfilename('fullpath'));
outDir = fullfile(thisDir, 'out', 'dispoverlay');
sessionDir = fullfile(outDir, 'session');
origDir = pwd;
origPath = path;

global MLR
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(dispoverlay_check) Please quit mrLoadRet first (mrQuit), then run dispoverlay_check again.');
end
clear global MLR

ref = struct;
ref.meta = referenceMeta(mfilename, {});
ref.matlabVersion = version;
ref.date = datestr(now);
ref.mrDispOverlayFile = which('mrDispOverlay');
ref.getMLRViewFile = which('getMLRView');
ref.evalargsFile = which('evalargs');
ref.disppercentFile = which('disppercent');

% the stand-in (mrErrorDlg raises), the preferences as they are, the cleanup
tmpDir = tempname;
mkdir(tmpDir);
standInDir = fullfile(tmpDir, 'standins');
writeStandIns(standInDir);
prefsFile = mrDefaultsFilename;
prefsExisted = isfile(prefsFile);
prefsBytes = readBytesIfFile(prefsFile);
cleanupObj = onCleanup(@() cleanUp(origDir, origPath, tmpDir, prefsFile, prefsExisted, prefsBytes));
addpath(standInDir);
clear mrErrorDlg
ref.mrErrorDlgFile = which('mrErrorDlg');

% verbose 'No' (mrWarnDlg prints only), defaultPrecision 'double' and overwritePolicy 'Overwrite'
% (saveAnalysis never puts up its question: a dialog would stop the run) for the run, your values
% recorded first (mrSetPref saves ~/.mrDefaults.mat: put back at the end); overlayRangeBehaviour
% recorded (isoverlay widens an overlay's range to its clip under 'New': the Python test runs
% the port with the same)
ref.prefsBefore = struct('verbose', mrGetPref('verbose'), ...
                         'defaultPrecision', mrGetPref('defaultPrecision'), ...
                         'overwritePolicy', mrGetPref('overwritePolicy'), ...
                         'overlayRangeBehaviour', mrGetPref('overlayRangeBehaviour'));
mrSetPref('verbose', 'No', false);
mrSetPref('defaultPrecision', 'double', false);
mrSetPref('overwritePolicy', 'Overwrite', false);
ref.prefs = struct('verbose', mrGetPref('verbose'), ...
                   'defaultPrecision', mrGetPref('defaultPrecision'), ...
                   'overwritePolicy', mrGetPref('overwritePolicy'), ...
                   'overlayRangeBehaviour', mrGetPref('overlayRangeBehaviour'));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the synthetic session
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
if isfolder(outDir), rmdir(outDir, 's'); end
mkdir(fullfile(sessionDir, 'Raw', 'TSeries'));
S = [3 0 0 -6; 0 3 0 -4.5; 0 0 3 -3; 0 0 0 1];
writeRun(fullfile(sessionDir, 'Raw', 'TSeries', 'run01.nii'), 1, [4 3 2], 10, S);
writeRun(fullfile(sessionDir, 'Raw', 'TSeries', 'run02.nii'), 2, [4 3 2], 10, S);
writeRun(fullfile(sessionDir, 'Raw', 'TSeries', 'run03.nii'), 3, [3 3 2], 10, S);
cd(sessionDir);
[sp, gp] = mrInit([], [], 'justGetParams=1', 'defaultParams=1');
gp.description = {'one', 'two', 'three'};
gp.junkFrames = [0 0 0];
gp.nFrames = gp.totalFrames - gp.junkFrames;
ref.mrInitPrinted = evalc('mrInit(sp, gp, ''makeReadme=0'');');
clear global MLR
v = newView;
v = viewSet(v, 'newGroup', 'Second');
v = viewSet(v, 'curGroup', 2);
sp2 = struct('fileName', 'second01.nii', 'description', 'second', 'junkFrames', 0);
sp2.originalFileName = {'run01.nii'};
sp2.originalGroupName = {'Raw'};
v = saveNewTSeries(v, fullfile(sessionDir, 'Raw', 'TSeries', 'run01.nii'), sp2);
ref.groupNames = viewGet(v, 'groupNames');
ref.nScans = [viewGet(v, 'nScans', 1), viewGet(v, 'nScans', 2)];
deleteView(v);
clear global MLR
% (-v7 now, not only at the end: mrpytools cannot read the v7.3 files MATLAB's MAT-file
% preference may choose, and a run stopped half-way leaves this session for the Python test)
resaveV7(sessionDir);
cd(sessionDir);
ref.homeDir = pwd;

% the maps
m = struct;
m.A = reshape(1:24, [4 3 2]) / 4;
m.B = 1 - reshape(1:24, [4 3 2]) / 8;
m.N = m.A;
m.N(1, 1, 1) = nan;
m.N(4, 3, 2) = nan;
m.three = reshape(1:18, [3 3 2]) * 2;
ref.maps = m;

% mrGlobals' and mlrPath's first-time messages, outside the printouts recorded
v = newView;
deleteView(v);
clear global MLR
saveRef(thisDir, ref);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the analyses the cases pass in (made by mrDispOverlay itself, two outputs: nothing shown)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
startMLR(sessionDir, standInDir);
[ref.erAnalPrinted, ~, erAnal, err] = callDisp({{m.A, m.B}, [1 2], 1, [], 'analName=erAnal', ...
                                                'overlayName=r2', 'interrogator=eventRelatedPlot'}, 2);
if ~isempty(err), ref.erAnalError = err.message; end
if ~isstruct(erAnal)              % (recorded above; the cases that pass it in then fail)
  erAnal = struct('name', 'erAnal', 'groupName', 'Raw', 'overlays', []);
end
erAnal.function = 'eventRelated';
erAnal.guiFunction = 'eventRelatedGUI';
ref.erAnal = erAnal;
ref.erAnalNoOverlays = rmfield(erAnal, 'overlays');
startMLR(sessionDir, standInDir);
[ref.existingPrinted, ~, existing, err] = callDisp({m.A, 1, 1, [], 'analName=existing', ...
                                                    'overlayName=first'}, 2);
if ~isempty(err), ref.existingError = err.message; end
if ~isstruct(existing)
  existing = struct('name', 'existing', 'groupName', 'Raw');
end
ref.existing = existing;
clear global MLR
saveRef(thisDir, ref);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% probes
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
ref.disppercentProbe = evalc('disppercent(-inf,''(probe) Message''); disppercent(inf);');
% (a line printed while disppercent's line is open, as mrWarnDlg's 'Warning: ...' inside viewSet
% newOverlay: the percentage and the timing come after it)
ref.disppercentWarnProbe = evalc(['disppercent(-inf,''(probe) W''); ' ...
                                  'disp(''Warning: (probe) w''); ' ...
                                  'disppercent(1); disppercent(inf);']);
ref.noArgsPrinted = evalc('mrDispOverlay');
startMLR(sessionDir, standInDir);
[ref.twoArgsPrinted, ~, ~, err] = callDisp({1, 2}, 2);
ref.twoArgsError = '';
if ~isempty(err), ref.twoArgsError = err.message; end
try
  startMLR(sessionDir, standInDir);
  [ref.getMLRViewNonePrinted, out] = callOne(@() getMLRView);
  ref.getMLRViewNoneEmpty = isempty(out);
  v = newView;
  [ref.getMLRViewHiddenPrinted, out] = callOne(@() getMLRView);
  ref.getMLRViewHiddenEmpty = isempty(out);
  deleteView(v);
catch err
  ref.getMLRViewError = err.message;
end
clear global MLR
saveRef(thisDir, ref);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the cases
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
cases = caseList(m);
ref.cases = {};
for k = 1:numel(cases)
  ref.cases{end+1} = runCase(cases(k), sessionDir, standInDir, ref);
  saveRef(thisDir, ref);
end

% the session as the Python test reads it: every MAT-file -v7
clear global MLR
resaveV7(sessionDir);
saveRef(thisDir, ref);
nErrors = sum(cellfun(@(c) ~isempty(c.error), ref.cases));
fprintf(['(dispoverlay_check) %i cases, %i ended with an error (several do so on purpose: ' ...
         'MATLAB''s crashes the port fixes). Now run pytest ' ...
         'tests/test_dispoverlay_reference.py in ~/proj/mrPyTools.\n'], numel(ref.cases), nErrors);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the case list
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function cases = caseList(m)
% each: label, the maps (an array, or a cell of them), the scan(s), the group (a number, a name,
% or '$erAnal' / '$noOverlays': the analysis made above), the view ('none': [] with two outputs
% -- MATLAB's mrDispOverlay makes a view and deletes it --; 'new': a newView; 'withAnal': a
% newView on group 1 with the analysis existing installed), the options, the outputs asked for
% (2 unless given), the saveName the case gives ('' none)
cases = struct('label', {}, 'maps', {}, 'scan', {}, 'group', {}, 'viewMode', {}, ...
               'options', {}, 'nout', {}, 'saveName', {});
AB = {m.A, m.B};
ABN = {m.A, m.B, m.N};
% one map, a new analysis (a view made and deleted)
cases(end+1) = oneCase('one', m.A, 1, 1, 'none', {});
cases(end+1) = oneCase('oneGroup2', m.A, 1, 2, 'none', {});
cases(end+1) = oneCase('mapsCell', {m.A}, 1, 1, 'none', {});
cases(end+1) = oneCase('nanMap', m.N, 1, 1, 'none', {});
cases(end+1) = oneCase('scan3OwnSize', m.three, 3, 1, 'none', {});
cases(end+1) = oneCase('wrongSize', m.three, 1, 1, 'none', {});
% several maps for one scan, names
cases(end+1) = oneCase('twoMaps', AB, 1, 1, 'none', {});
cases(end+1) = oneCase('twoMapsNames', AB, 1, 1, 'none', {'overlayNames', {'alpha', 'beta'}});
cases(end+1) = oneCase('threeMapsFewerNames', ABN, 1, 1, 'none', {'overlayNames', {'first'}});
cases(end+1) = oneCase('namesAndName', ABN, 1, 1, 'none', {'overlayName=x', 'overlayNames', {'a'}});
cases(end+1) = oneCase('nameWithSpace', m.A, 1, 1, 'none', {'overlayName=my map'});
cases(end+1) = oneCase('namesWithSpace', AB, 1, 1, 'none', {'overlayNames', {'my map', 'b'}});
cases(end+1) = oneCase('overlayNamesText', AB, 1, 1, 'none', {'overlayNames=abc'});
cases(end+1) = oneCase('quotedValue', m.A, 1, 1, 'none', {'overlayName=''q map'''});
% several scans
cases(end+1) = oneCase('twoScansTwoMaps', AB, [1 2], 1, 'none', {});
cases(end+1) = oneCase('twoScansOneMap', m.A, [1 2], 1, 'none', {});
cases(end+1) = oneCase('threeScansTwoMaps', AB, [1 2 3], 1, 'new', {}, 1);
cases(end+1) = oneCase('threeScansTwoMapsTemp', AB, [1 2 3], 1, 'none', {});
% colormaps, ranges, clips, interrogators, names
cases(end+1) = oneCase('cmapGray', AB, 1, 1, 'none', {'cmap', gray(256)});
cases(end+1) = oneCase('cmapCell', AB, 1, 1, 'none', {'cmap', {jet(256), gray(256)}});
cases(end+1) = oneCase('colormapType', m.A, 1, 1, 'none', {'colormapType=normal'});
cases(end+1) = oneCase('colormapTypeCell', AB, 1, 1, 'none', ...
                       {'colormapType', {'normal', 'setRangeToMaxAroundZero'}});
cases(end+1) = oneCase('rangeClip', m.A, 1, 1, 'none', {'range', [0 1], 'clip', [0.5 1]});
cases(end+1) = oneCase('rangeClipStrings', m.A, 1, 1, 'none', {'range=[-1 2]', 'clip=[0.1 -0.1]'});
cases(end+1) = oneCase('rangeClipCells', AB, 1, 1, 'none', ...
                       {'range', {[0 1], [-1 1]}, 'clip', {[0 1]}});
% (a range that does not hold the clip: isoverlay widens it under overlayRangeBehaviour 'New')
cases(end+1) = oneCase('rangeOutsideClip', m.A, 1, 1, 'none', {'range', [0 1], 'clip', [-1 2]});
cases(end+1) = oneCase('rangeEmpty', m.A, 1, 1, 'none', {'range', []});
cases(end+1) = oneCase('interrogator', m.A, 1, 1, 'none', {'interrogator=myInterrogator'});
cases(end+1) = oneCase('interrogatorNext', m.A, 1, 1, 'none', {'interrogator', 'glmPlot'});
cases(end+1) = oneCase('analName', m.A, 1, 1, 'none', {'analName=myAnal'});
cases(end+1) = oneCase('analNameSpace', m.A, 1, 1, 'none', {'analName=my anal'});
cases(end+1) = oneCase('repeatedOption', m.A, 1, 1, 'none', ...
                       {'colormapType', 'normal', 'colormapType=setRangeToMaxAroundZero'});
cases(end+1) = oneCase('unknownOption', m.A, 1, 1, 'none', {'foo=3', 'bar', 4});
cases(end+1) = oneCase('notText', m.A, 1, 1, 'none', {5, 'overlayName=s'});
% params and d
cases(end+1) = oneCase('params', AB, 1, 1, 'none', {'params', struct('a', 1, 'b', 'text')});
cases(end+1) = oneCase('paramsDotted', AB, 1, 1, 'none', {'params.x', 5, 'params.y=2'});
cases(end+1) = oneCase('paramsBoth', m.A, [1 2], 1, 'none', {'params', struct('a', 1), 'params.x', 5});
cases(end+1) = oneCase('d', m.A, 2, 1, 'none', {'d', struct('x', 1, 'y', [1 2 3])});
cases(end+1) = oneCase('dTwoScans', m.A, [1 2], 1, 'none', {'d', struct('x', 1)});
% (no maps: without overlayNames MATLAB fails at length(overlayNames), mrDispOverlay.m:197 -- the
% loop that would name them never runs --; with them, a new analysis fails at dateString, :294,
% set only in the overlay loop)
cases(end+1) = oneCase('noMapsNew', {}, 1, 1, 'none', {'d', struct('x', 1)});
cases(end+1) = oneCase('noMapsNewNamed', {}, 1, 1, 'none', ...
                       {'d', struct('x', 1), 'overlayNames', {'n'}});
% saveName
cases(end+1) = oneCase('saveName', m.A, 1, 1, 'none', {'saveName=saved1'}, 2, 'saved1');
cases(end+1) = oneCase('saveNameView', m.A, 1, 1, 'new', {'saveName=saved2', 'overlayName=kept'}, ...
                       2, 'saved2');
cases(end+1) = oneCase('saveNameGroup2', AB, 1, 2, 'none', {'saveName', 'saved3', 'analName=other'}, ...
                       2, 'saved3');
% (the file 'my saved.mat', its variable fixBadChars('my saved'): my_saved)
cases(end+1) = oneCase('saveNameSpace', m.A, 1, 1, 'none', {'saveName=my saved'}, 2, 'my saved');
cases(end+1) = oneCase('saveNameEmpty', m.A, 1, 1, 'none', {'saveName', ''});
cases(end+1) = oneCase('groupNameSave', m.A, 1, 'Second', 'none', {'saveName=byName'}, 2, 'byName');
% groups and scans
cases(end+1) = oneCase('groupName', m.A, 1, 'Second', 'none', {});
cases(end+1) = oneCase('groupNameView', m.A, 1, 'Second', 'new', {});
cases(end+1) = oneCase('scanOutOfRange', m.A, 5, 1, 'new', {}, 1);
cases(end+1) = oneCase('groupOutOfRange', m.A, 1, 7, 'new', {}, 1);
% a view (no figure)
cases(end+1) = oneCase('viewOne', m.A, 2, 1, 'new', {});
cases(end+1) = oneCase('viewGroup2', AB, 1, 2, 'new', {'overlayNames', {'g1', 'g2'}});
% the view's current analysis
cases(end+1) = oneCase('curAnal', m.B, 1, 1, 'withAnal', {'overlayName=added'});
cases(end+1) = oneCase('curAnalSameName', m.B, 1, 1, 'withAnal', {'overlayName=first'});
% (no maps into the current analysis: without overlayNames MATLAB fails at :197 before viewSet
% newd; with them it installs d -- MATLAB's working form of the no-map call)
cases(end+1) = oneCase('curAnalD', {}, 1, 1, 'withAnal', {'d', struct('x', 2)});
cases(end+1) = oneCase('curAnalDNamed', {}, 1, 1, 'withAnal', ...
                       {'d', struct('x', 2), 'overlayNames', {'n'}});
cases(end+1) = oneCase('curAnalSave', m.B, 1, 1, 'withAnal', ...
                       {'overlayName=added', 'saveName=renamedExisting'}, 2, 'renamedExisting');
cases(end+1) = oneCase('curAnalOtherGroup', m.A, 1, 2, 'withAnal', {});
cases(end+1) = oneCase('curAnalDTwoScans', m.A, [1 2], 1, 'withAnal', {'d', struct('x', 1)});
% an analysis passed in
cases(end+1) = oneCase('intoErAnal', m.B, 1, '$erAnal', 'new', {'overlayName=added'});
cases(end+1) = oneCase('intoErAnalSameName', m.B, 1, '$erAnal', 'new', {'overlayName=r2'});
cases(end+1) = oneCase('intoErAnalInterrogator', m.B, 1, '$erAnal', 'new', ...
                       {'overlayName=r2', 'interrogator=eventRelatedPlot'});
cases(end+1) = oneCase('intoErAnalNone', m.B, 1, '$erAnal', 'none', {'overlayName=added'});
cases(end+1) = oneCase('intoNoOverlays', m.B, 1, '$noOverlays', 'new', {});
cases(end+1) = oneCase('intoErAnalSave', m.B, 1, '$erAnal', 'none', ...
                       {'overlayName=added', 'saveName=erSaved'}, 2, 'erSaved');

function c = oneCase(label, maps, scan, group, viewMode, options, nout, saveName)
if nargin < 7 || isempty(nout), nout = 2; end
if nargin < 8, saveName = ''; end
if strcmp(viewMode, 'none'), nout = 2; end     % (one output and no view would start mrLoadRet)
c = struct('label', label, 'maps', {maps}, 'scan', scan, 'group', {group}, 'viewMode', viewMode, ...
           'options', {options}, 'nout', nout, 'saveName', saveName);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% one case
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function c = runCase(spec, sessionDir, standInDir, ref)
% no MLR, then mrGlobals in the session folder, the case's view, the stand-in on top of the path,
% then mrDispOverlay in evalc; recorded: below; every view deleted
c = spec;
c.printed = '';
c.setupPrinted = '';
c.ok = false;
c.error = '';
c.identifier = '';
c.stack = struct('file', {}, 'name', {}, 'line', {});
c.stackText = '';
c.vEmpty = [];
c.hasAnalysis = false;
c.analysisClass = '';
c.analysis = struct;
c.viewState = struct;
c.hasViewState = false;
c.mlrCleared = [];
c.liveViews = [];
c.hasSaved = false;
c.savedFile = '';
c.savedVariable = '';
c.saved = struct;
c.mrErrorDlgFile = '';
c.mrErrorDlgAfter = '';
c.deleteError = '';
try
  startMLR(sessionDir, standInDir);
  vArg = [];
  viewNum = [];
  if ~strcmp(spec.viewMode, 'none')
    v = newView;
    if isempty(v)
      % (passed on as [], with one output mrDispOverlay would start mrLoadRet)
      error('(dispoverlay_check) newView returned no view in %s: case %s not run', pwd, spec.label);
    end
    viewNum = viewGet(v, 'viewNum');
    if strcmp(spec.viewMode, 'withAnal')
      existing = ref.existing;
      c.setupPrinted = evalc(['v = viewSet(v, ''curGroup'', 1); ' ...
                              'v = viewSet(v, ''newAnalysis'', existing);']);
    end
    vArg = v;
  end
  % newView (mlrPath) can put mrTools above the stand-in: on top again, which one recorded
  standInOnTop(standInDir);
  c.mrErrorDlgFile = which('mrErrorDlg');
  group = spec.group;
  if ischar(group) && strcmp(group, '$erAnal')
    group = ref.erAnal;
  elseif ischar(group) && strcmp(group, '$noOverlays')
    group = ref.erAnalNoOverlays;
  end
  args = [{spec.maps, spec.scan, group, vArg}, spec.options];
  [c.printed, vOut, aOut, err] = callDisp(args, spec.nout);
  c.mrErrorDlgAfter = which('mrErrorDlg');
  c.vEmpty = isempty(vOut);
  if isstruct(aOut)
    c.hasAnalysis = true;
    c.analysis = aOut;
  end
  c.analysisClass = class(aOut);
  if isempty(err)
    c.ok = true;
  else
    c = recordError(c, err);
  end
  % MLR afterwards: cleared (deleteView of the last view), the views that live, the case's view
  global MLR
  c.mlrCleared = isempty(MLR) || ~isfield(MLR, 'views') || all(cellfun(@isempty, MLR.views));
  if ~c.mlrCleared
    c.liveViews = find(~cellfun(@isempty, MLR.views));
    if ~isempty(viewNum) && numel(MLR.views) >= viewNum && ~isempty(MLR.views{viewNum})
      c.viewState = viewState(MLR.views{viewNum});
      c.hasViewState = true;
    end
  end
  % the saved file, found by its name under the session, loaded, then deleted
  if ~isempty(spec.saveName)
    f = dir(fullfile(sessionDir, '**', [spec.saveName '.mat']));
    if ~isempty(f)
      p = fullfile(f(1).folder, f(1).name);
      c.savedFile = strrep(p, [sessionDir filesep], '');
      l = load(p);
      fn = fieldnames(l);
      c.savedVariable = fn{1};
      c.saved = l.(fn{1});
      c.hasSaved = true;
      delete(p);
    end
  end
catch err
  if isempty(c.error), c = recordError(c, err); end
end
% (an error here must not stop the remaining cases)
try
  deleteAllViews;
catch err
  c.deleteError = err.message;
  clear global MLR
end
cd(sessionDir);

function s = viewState(v)
% the view as MLR holds it: current group and scan, the analyses, the overlays
s = struct;
try
  s.curGroup = viewGet(v, 'curGroup');
  s.curScan = viewGet(v, 'curScan');
  s.analysisNames = viewGet(v, 'analysisNames');
  s.curAnalysis = viewGet(v, 'curAnalysis');
  s.overlayNames = viewGet(v, 'overlayNames');
  s.curOverlay = viewGet(v, 'curOverlay');
catch err
  s.error = err.message;
end

function startMLR(sessionDir, standInDir)
% no MLR, then MLR made from the session folder (mrGlobals: its mlrPath runs now, not inside
% the case), the stand-in on top of the path again
clear global MLR
cd(sessionDir);
mrGlobals
standInOnTop(standInDir);

function standInOnTop(standInDir)
addpath(standInDir);
clear mrErrorDlg
if ~contains(which('mrErrorDlg'), standInDir)
  rmpath(standInDir);
  addpath(standInDir);
  clear mrErrorDlg
end

function [txt, vOut, aOut, err] = callDisp(args, nout)
% mrDispOverlay(args{:}) with nout outputs in evalc: its printout, what it returned, its error
% (returned). One output and no view starts mrLoadRet (mrDispOverlay.m:90-93) unless a non-empty
% saveName is given; no case needs that form: refused here, before mrDispOverlay is called.
if nout < 2 && (numel(args) < 4 || isempty(args{4}))
  error(['(dispoverlay_check) mrDispOverlay with one output and no view would start ' ...
         'mrLoadRet: not called']);
end
vOut = [];
aOut = [];
err = [];
txt = evalc('[vOut, aOut, err] = callAndCatch(args, nout);');

function [vOut, aOut, err] = callAndCatch(args, nout)
vOut = [];
aOut = [];
err = [];
try
  if nout >= 2
    [vOut, aOut] = mrDispOverlay(args{:});
  else
    vOut = mrDispOverlay(args{:});
  end
catch e
  err = e;
end

function [txt, out] = callOne(fn)
out = [];
txt = evalc('out = fn();');

function deleteAllViews
% every view deleted (deleting the last one clears MLR; the view numbers are read first, MLR is
% not touched after a deleteView)
global MLR
nums = [];
if ~isempty(MLR) && isfield(MLR, 'views')
  nums = find(~cellfun(@isempty, MLR.views));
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
outName = fullfile(thisDir, 'reference_dispoverlay.mat');
% plain save (v7): mrpytools cannot read HDF5/-v7.3 files
save(outName, 'ref', '-v7');
disp(sprintf('(dispoverlay_check) wrote %s', outName));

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
  '% dispoverlay_check''s stand-in: an error the case records (mrTools'' own stops in the'
  '% debugger when the verbose preference is ''No'')'
  'error(''dispoverlay_check:mrErrorDlg'', ''%s'', errstr);'});

function writeLines(f, lines)
fid = fopen(f, 'w');
if fid == -1
  error('(dispoverlay_check) Could not write %s', f);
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
    disp(sprintf('(dispoverlay_check) Deleted %s, which mrTools made during the check', prefsFile));
  end
  return
end
if ~isequal(readBytesIfFile(prefsFile), prefsBytes)
  fid = fopen(prefsFile, 'w');
  if fid == -1
    warning('(dispoverlay_check) Could not restore %s', prefsFile);
    return
  end
  fwrite(fid, prefsBytes, 'uint8');
  fclose(fid);
  disp(sprintf('(dispoverlay_check) Restored %s as it was before', prefsFile));
end

function cleanUp(origDir, origPath, tmpDir, prefsFile, prefsExisted, prefsBytes)
% back as it was: the current folder, the path (no stand-in left), the preferences, no MLR
cd(origDir);
path(origPath);
rehash;
clear mrErrorDlg
restorePrefs(prefsFile, prefsExisted, prefsBytes);
% mrSetPref writes the whole global mrDEFAULTS back: cleared, the next mrGetPref reads the
% restored file
clear global mrDEFAULTS
clear global MLR
if exist(tmpDir, 'dir')
  rmdir(tmpDir, 's');
end
