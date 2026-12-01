function mralignfile_check
% mralignfile_check.m
%
%   usage: mralignfile_check
%  purpose: MATLAB side of the validation of mrAlign's File, Manual Alignment and Compute
%           Alignment menu commands, Export to mrLoadRet-4.5 (saveSform) and Export Talairach
%           (exportTal2mrLR), as mrpytools ported them on 2026-11-30
%           (src/mrpytools/align/fileops.py, manual.py, session_export.py;
%           docs/differences.md, "mrAlign: File, Manual Alignment and Compute Alignment menus,
%           ..."). Writes <this folder>/reference_mralignfile.mat
%           for tests/test_align_file_reference.py:
%           A. getGuiXform for several rotation / translation / xform / inplaneSize states,
%              setAlignGUI's num2str texts, getAlignGUI's str2double of odd texts (and
%              str2double's own values of them, NaN kept: oddRaw), three arrow buttons;
%           B. on synthetic NIfTI files written into a temporary folder -- their bytes are kept
%              in the reference (ref.inputs), so that the Python test reads exactly the same
%              files -- the mrAlign figure's callbacks, called through
%              mrAlignGUI('<callback>', hObject, [], handles), each case starting from the
%              files as written: loads (canonical, Talairach, a .mat with and without base,
%              4-D, single slice, singular sform, codes 0), Save Alignment (the bytes written,
%              the base .mat; a .hdr/.img pair; a folder with a blank), Save Alignment to
%              File(s), Save Resampled Source / Destination, the imports (version warnings,
%              compose, mrAlign-4.2, FLIRT), the exports, identity (with the handedness
%              question), flips, swaps, Set sform, Set src to dest, initialize from the
%              headers (the sform one pressed as the Advanced Alignment Menu's button, the only
%              way to it: mrAlignGUI.fig has no menu item for it), Set Base Coordinate Frame,
%              Write Tif, undo, stop, the orientation
%              buttons and the slider, crop, the Advanced Alignment Menu's rows -- each with
%              the dialogs it asked, its warnings, what it printed, its error, ALIGN and the
%              window's controls afterwards, and the files it wrote;
%           C. on a session it makes in the temporary folder (mrInit: two scans; two anatomies
%              and an mrLastView.mat with both loaded; its files' bytes kept in the reference):
%              Export to mrLoadRet-4.5 from pwd's session and through the file dialog (Yes /
%              No to MATLAB's homeDir question), another file than mrSession.mat, and Export
%              Talairach (scans, the 'different volume' question answered Skip / Continue /
%              Abort, a scan with sform_code 3, ROIs, bases), each from the session as made.
%           The dialogs are answered by stand-ins put on the path for the run (mlrGetPathStrDialog,
%           putPathStrDialog, uigetfile, questdlg, mrParamsDialog, selectInList,
%           selectCropRegion, mrMsgBox, mrCloseDlg, mrEditPrefs, refreshMLRDisplay) which record
%           what was asked; mrWarnDlg records its text; mrErrorDlg raises the error, which the
%           case records (mrTools' own stops in the debugger when the verbose preference is
%           'No'). mrGlobals' mlrPath can put mrTools above the stand-ins (with vistasoft on the
%           path): it is run once at the start and the stand-ins are put first again before
%           every case; the MATLAB path is put back as it was at the end. The script's own MAT
%           files are saved with -v7 (mrpytools cannot read v7.3, which MATLAB's MAT-file
%           preference may choose). Writes only into the temporary folder, deleted at the end;
%           ~/.mrDefaults.mat is
%           put back as it was (deleted if the check made it); the mrAlign figure and any other
%           figure it opened are closed. Run it with mrLoadRet and mrAlign not running. Every
%           case is in try/catch: one that fails is recorded with its error message and stack.
%           ref.meta (referenceMeta.m) records the MATLAB version, the mrTools commit and the date
%           for validation/reference_manifest.json.
%
%   example:
%     addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
%     mralignfile_check

thisDir = fileparts(mfilename('fullpath'));
origDir = pwd;
origPath = path;
tmpDir = tempname;
mkdir(tmpDir);
standInDir = fullfile(tmpDir, 'standins');
oldFigs = findall(0, 'Type', 'figure');
prefsFile = mrDefaultsFilename;
prefsExisted = isfile(prefsFile);
prefsBytes = readBytesIfFile(prefsFile);
openFiles = openFileIds;
cleanupObj = onCleanup(@() cleanUp(origDir, origPath, tmpDir, standInDir, oldFigs, prefsFile, ...
                                   prefsExisted, prefsBytes, openFiles));

global MLR ALIGN gMAF
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(mralignfile_check) Please quit mrLoadRet first (mrQuit), then run mralignfile_check again.');
end
if ~isempty(mrAlignFigure)
  error('(mralignfile_check) Please quit mrAlign first (File > Quit), then run mralignfile_check again.');
end
clear global MLR
clear global ALIGN
global MLR ALIGN

ref = struct;
ref.meta = referenceMeta(mfilename, {});
ref.matlabVersion = version;
ref.date = datestr(now);
ref.prefs = struct('verbose', mrGetPref('verbose'), ...
                   'niftiFileExtension', mrGetPref('niftiFileExtension'), ...
                   'overwritePolicy', mrGetPref('overwritePolicy'));

gMAF = struct('paths', {{}}, 'putPaths', {{}}, 'getfiles', {{}}, 'answers', {{}}, ...
              'params', {{}}, 'lists', {{}}, 'log', {{}}, 'warnings', {{}}, ...
              'warningSizes', {{}}, 'handles', [], 'inDir', '', 'inputs', [], ...
              'sessDir', '', 'sessionInputs', [], 'tmpDir', tmpDir, 'standInDir', standInDir);
writeStandIns(standInDir);
% mrGlobals runs mlrPath when MLR is empty (newView, mrInit, and saveSform / exportTal2mrLR inside
% their callbacks): with vistasoft also on the path it takes mrTools off and puts it back first,
% above the stand-ins -- the real questdlg / mrParamsDialog would then wait for a click. Run it
% once now (the path is put back as it was at the end), then put the stand-ins first; later
% mlrPath calls find nothing to switch. ensureStandIns checks again before every case.
if exist('mlrPath', 'file')
  mlrPath('mrTools');
end
addpath(standInDir);
clearStandIns;
ensureStandIns;

inDir = fullfile(tmpDir, 'in');
mkdir(inDir);
gMAF.inDir = inDir;
ref.inDir = inDir;
ref.sessDir = fullfile(tmpDir, 'session');
ref.tmpDir = tmpDir;
try
  ref.inputs = makeInputs(inDir);
  gMAF.inputs = ref.inputs;
catch err
  ref.inputsError = err.message;
  ref.inputsStack = stackText(err);
  saveRef(thisDir, ref);
  return
end

% the mrAlign window (mrAlign.m in a function of its own: it is a script)
try
  gMAF.handles = startMrAlign;
catch err
  ref.startError = err.message;
  ref.startStack = stackText(err);
  saveRef(thisDir, ref);
  return
end
h = gMAF.handles;
ref.start = alignRecord;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% A. getGuiXform, setAlignGUI, getAlignGUI, the arrows
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
a = struct('error', '');
try
  states = {{[0 0 0], [0 0 0], [64 64 64], eye(4)}, ...
            {[0 0 0], [10 0 0], [64 64 64], eye(4)}, ...
            {[1 -2 3.5], [0 0 0], [40 36 12], diag([2 2 3 1])}, ...
            {[1.5 2 -3], [12.5 -33 47], [64 50 20], ...
             [0.9 0.1 0 3; -0.1 0.95 0.05 -2; 0 0.02 1.1 7; 0 0 0 1]}, ...
            {[0 0 0], [0 90 0], [20 20 10], [1.5 0 0 3.5; 0 1.5 0 2.5; 0 0 2 5; 0 0 0 1]}};
  a.gui = cell(1, numel(states));
  for k = 1:numel(states)
    s = states{k};
    ALIGN.inplaneSize = s{3};
    ALIGN.xform = s{4};
    setAlignGUI(h, 'trans', s{1});
    setAlignGUI(h, 'rot', s{2});
    a.gui{k} = struct('trans', s{1}, 'rot', s{2}, 'inplaneSize', s{3}, 'xform', s{4}, ...
                      'guiXform', getGuiXform(h), 'transText', {fieldTexts(h, 'trans')}, ...
                      'rotText', {fieldTexts(h, 'rot')});
  end
  setAlignGUI(h, 'trans', [0.1+0.2 1/3 -12345.6789]);
  a.num2strValues = [0.1+0.2 1/3 -12345.6789];
  a.num2strTexts = fieldTexts(h, 'trans');
  odd = {'abc', ' 2.5 ', '1,000', '1e1', 'Inf', 'NaN', '+5', '.5', '1_0', '-0', '5.', ...
         '0x10', '1d3', '', '1,5', '4,01', '1e', '-inf', 'nan', '1-2', '5 6', ',', ...
         '0X1f', '-0x10', ' 0x10 ', '0x0E', '0x123e', '0xE1', '0x1e2', '0x', '0x1.8', ...
         '0x1p3', '0b101', '0B11', '0x10u8', '0x2As32', '00x10'};
  a.oddTexts = odd;
  a.oddValues = zeros(1, numel(odd));
  for k = 1:numel(odd)
    set(h.transX, 'String', odd{k});
    [trans, rot] = getAlignGUI(h); %#ok<ASGLU>
    a.oddValues(k) = trans(1);
  end
  % str2double's own values (NaN kept; getAlignGUI makes NaN 0)
  a.oddRaw = zeros(1, numel(odd));
  for k = 1:numel(odd)
    a.oddRaw(k) = str2double(odd{k});
  end
  ALIGN.inplaneSize = [64 64 64];
  ALIGN.xform = eye(4);
  setAlignGUI(h, 'trans', [0 0 0]);
  setAlignGUI(h, 'rot', [0 0 0]);
  % a complex number in a field (the others 0, mrAlign's start state): str2double's value and
  % getGuiXform's (complex) matrix
  a.complexText = '1+2i';
  a.complexValue = str2double(a.complexText);
  set(h.transX, 'String', a.complexText);
  try
    a.complexGuiXform = getGuiXform(h);
  catch err2
    a.complexError = err2.message;
  end
  set(h.transX, 'String', '0');
  cb('Trans3L_Callback');
  cb('pushbutton5_Callback');
  cb('Rot1R_Callback');
  a.arrowTrans = fieldTexts(h, 'trans');
  a.arrowRot = fieldTexts(h, 'rot');
  a.arrowGuiXform = ALIGN.guiXform;
catch err
  a.error = err.message;
  a.stack = stackText(err);
end
ref.A = a;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% B. the callbacks on synthetic files
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
B = struct;
try
B.loadVol = runCase('loadVol', @() loadVol('vol.nii'));
B.loadInplane = runCase('loadInplane', @() setupPair('inp.nii'));
B.fields = runCase('fields', @() fieldsCase());
B.fieldsComplex = runCase('fieldsComplex', @() fieldsComplexCase());
B.saveAlign = runCase('saveAlign', @() saveAlignCase());
B.saveAlign.files = outFiles({'inp.nii', 'inp.mat'});
B.saveAlignPair = runCase('saveAlignPair', @() saveAlignPairCase());
B.saveAlignPair.files = outFiles({'inpPair.hdr', 'inpPair.img', 'inpPair.mat'});
B.saveAlignBlank = runCase('saveAlignBlank', @() saveAlignBlankCase());
B.saveAlignBlank.files = outFiles({fullfile('my dir', 'inp.nii'), fullfile('my dir', 'inp.mat')});
B.saveAlignToFiles = runCase('saveAlignToFiles', @() saveAlignToFilesCase());
B.saveAlignToFiles.files = outFiles({'copyA.nii', 'copyB.hdr'});
B.saveAlignToFilesCancel = runCase('saveAlignToFilesCancel', @() saveAlignToFilesCancelCase());
B.saveResampledSource = runCase('saveResampledSource', @() resampledCase('saveAlignedSourceMenuItem_Callback', 'rs.nii', 'pwdSource'));
B.saveResampledSource.files = outFiles({'rs.nii', fullfile('pwdSource', 'inp.mat')});
B.saveResampledDestination = runCase('saveResampledDestination', @() resampledCase('saveResampledDestination_Callback', 'rd.nii', 'pwdDestination'));
B.saveResampledDestination.files = outFiles({'rd.nii', fullfile('pwdDestination', 'inp.mat')});
B.saveResampledCancel = runCase('saveResampledCancel', @() resampledCase('saveAlignedSourceMenuItem_Callback', '', 'pwdCancel'));
for f = {'a', 'aOld', 'aStr', 'aNone', 'noX'}
  B.(['import_' f{1}]) = runCase(['import_' f{1}], @() importCase('importAlignMenuItem_Callback', {[f{1} '.mat']}));
end
B.importCancel = runCase('importCancel', @() importCase('importAlignMenuItem_Callback', {[]}));
B.compose_ab = runCase('compose_ab', @() importCase('composeAlignmentMenuItem_Callback', {'a.mat', 'b.mat'}));
B.compose_aNoX = runCase('compose_aNoX', @() importCase('composeAlignmentMenuItem_Callback', {'a.mat', 'noX.mat'}));
B.compose_cancel2 = runCase('compose_cancel2', @() importCase('composeAlignmentMenuItem_Callback', {'a.mat', []}));
B.importOld = runCase('importOld', @() importCase('importOldAlignMenuItem_Callback', {'old42.mat'}));
B.importOldBad = runCase('importOldBad', @() importCase('importOldAlignMenuItem_Callback', {'bad42.mat'}));
for f = {'flirt1', 'flirt2', 'flirt3'}
  B.(f{1}) = runCase(f{1}, @() importCase('importAlignFromFlirtMenuItem_Callback', {[f{1} '.txt']}));
end
B.flirtNoVolume = runCase('flirtNoVolume', @() flirtNoVolumeCase());
B.exportAlign = runCase('exportAlign', @() exportCase('exportAlignMenuItem_Callback', 'exp.mat'));
B.exportAlign.files = outFiles({'exp.mat'});
B.exportAlign.mat = loadIf(fullfile(inDir, 'exp.mat'));
B.exportOld = runCase('exportOld', @() exportCase('exportOldAlignMenuItem_Callback', 'old.mat'));
B.exportOld.mat = loadIf(fullfile(inDir, 'old.mat'));
B.exportOldRoundTrip = runCase('exportOldRoundTrip', @() exportOldRoundTripCase());
B.identity = runCase('identity', @() identityCase('inp.nii', {}));
B.identityFlip = runCase('identityFlip', @() identityCase('inpDet.nii', {'Flip X'}));
B.identityNothing = runCase('identityNothing', @() identityCase('inpDet.nii', {'Do nothing'}));
for op = {'flipXMenuItem', 'flipYMenuItem', 'flipZMenuItem', 'swapXYmenuItem', ...
          'swapYZmenuItem', 'swapXZmenuItem'}
  B.(['flip_' op{1}]) = runCase(['flip_' op{1}], @() flipCase([op{1} '_Callback']));
end
B.setSform = runCase('setSform', @() setSformCase(struct('srcSform', ...
  [3 0 0 -20; 0 3 0 -24; 0 0 4 -18; 0 0 0 1])));
B.setSformDefault = runCase('setSformDefault', @() setSformCase([]));
B.setSrcToDest = runCase('setSrcToDest', @() setSrcToDestCase());
B.initQform = runCase('initQform', @() initCase('initializeFromQformMenuItem_Callback'));
B.initSform = runCase('initSform', @() initCase('initializeFromSformMenuItem_Callback'));
B.initCodes0 = runCase('initCodes0', @() initCodes0Case());
B.setBaseFrame0 = runCase('setBaseFrame0', @() setBaseFrameCase('volCode0.nii'));
B.setBaseFrame0.files = outFiles({'volCode0.nii', 'volCode0.mat'});
B.setBaseFrame3 = runCase('setBaseFrame3', @() setBaseFrameCase('volTal.nii'));
B.setBaseFrame3.files = outFiles({'volTal.nii', 'volTal.mat'});
B.writeTif = runCase('writeTif', @() writeTifCase());
B.writeTif.tif = readTif(fullfile(inDir, 'a.tif'));
B.writeTifNoVolume = runCase('writeTifNoVolume', @() writeTifNoVolumeCase());
B.undoNone = runCase('undoNone', @() undoNoneCase());
B.undo = runCase('undo', @() undoCase());
B.stop0 = runCase('stop0', @() stopCase(0));
B.stop1 = runCase('stop1', @() stopCase(1));
B.orientation = runCase('orientation', @() orientationCase());
B.advanced = runCase('advanced', @() cb('advancedAlignmentMenuItem_Callback'));
B.crop = runCase('crop', @() cropCase());
B.vol4dMean = runCase('vol4dMean', @() vol4dCase(struct('frameNum', 0)));
B.vol4dFrame = runCase('vol4dFrame', @() vol4dCase(struct('frameNum', 3)));
B.vol4dCancel = runCase('vol4dCancel', @() vol4dCase('cancel'));
B.volTal = runCase('volTal', @() loadVol('volTal.nii'));
B.volMat = runCase('volMat', @() loadVol('volMat.nii'));
B.volNoBase = runCase('volNoBase', @() loadVol('volNoBase.nii'));
B.volSingle = runCase('volSingle', @() loadVol('volSingle.nii'));
B.volSing = runCase('volSing', @() loadVol('volSing.nii'));
B.volCode0 = runCase('volCode0', @() loadVol('volCode0.nii'));
B.inpNoS = runCase('inpNoS', @() setupPair('inpNoS.nii'));
B.inpNoQ = runCase('inpNoQ', @() setupPair('inpNoQ.nii'));
B.inp4d = runCase('inp4d', @() setupPair('inp4d.nii'));
B.inpSingle = runCase('inpSingle', @() setupPair('volSingle.nii'));
B.inpOnly = runCase('inpOnly', @() inplaneOnlyCase());
B.reloadSource = runCase('reloadSource', @() reloadSourceCase());
catch err
  % (a line outside a case failed: the cases so far are kept)
  B.sectionError = err.message;
  B.sectionStack = stackText(err);
end
ref.B = B;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% C. Export to mrLoadRet-4.5 and Export Talairach on a session in the temporary folder
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
C = struct('error', '');
try
  sessDir = fullfile(tmpDir, 'session');
  gMAF.sessDir = sessDir;
  gMAF.sessionInputs = makeSession(sessDir);
  ref.sessionInputs = gMAF.sessionInputs;
  ref.lastViewHandleClasses = gMAF.lastViewHandleClasses;
  C.saveSformPwd = runCase('saveSformPwd', @() saveSformCase('pwd', {'Yes'}, {[1]}));
  C.saveSformPwd = addSession(C.saveSformPwd);
  C.saveSformDialogYes = runCase('saveSformDialogYes', @() saveSformCase('dialog', {'Yes'}, {[]}));
  C.saveSformDialogYes = addSession(C.saveSformDialogYes);
  C.saveSformDialogNo = runCase('saveSformDialogNo', @() saveSformCase('dialog', {'No'}, {[]}));
  C.saveSformDialogNo = addSession(C.saveSformDialogNo);
  C.saveSformOther = runCase('saveSformOther', @() saveSformCase('other', {}, {}));
  C.exportTal = runCase('exportTal', @() exportTalCase('', {}));
  C.exportTal = addSession(C.exportTal);
  for answer = {'Skip', 'Continue', 'Abort'}
    C.(['exportTalDiff_' answer{1}]) = runCase(['exportTalDiff_' answer{1}], ...
                                               @() exportTalCase('diff', answer));
    C.(['exportTalDiff_' answer{1}]) = addSession(C.(['exportTalDiff_' answer{1}]));
  end
  C.exportTalCode3 = runCase('exportTalCode3', @() exportTalCase('code3', {}));
  C.exportTalCode3 = addSession(C.exportTalCode3);
  C.exportTalRois = runCase('exportTalRois', @() exportTalRoisCase());
  C.exportTalRois.roi = loadIf(fullfile(sessDir, 'ROIs', 'r1.mat'));
  C.exportTalBases = runCase('exportTalBases', @() exportTalBasesCase());
  C.exportTalBases.base = loadIf(fullfile(sessDir, 'Anatomy', 'a_anat.mat'));
catch err
  C.error = err.message;
  C.stack = stackText(err);
end
ref.C = C;
freshMLR;

% the window goes (its axes' DeleteFcn clears ALIGN)
try
  fig = mrAlignFigure;
  if ~isempty(fig), delete(fig); end
catch
end
saveRef(thisDir, ref);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% inputs
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function inputs = makeInputs(d)
% (every save here is -v7: MATLAB's default follows the MAT-file preference, and mrpytools
% cannot read a v7.3 file)
rs = RandStream('mt19937ar', 'Seed', 7);
q = [2 0 0 -30; 0 2 0 -32; 0 0 2 -28; 0 0 0 1];
writeNii(fullfile(d, 'vol.nii'), 100*rand(rs, [30 32 28]) + 1, q, q, 'float32', 1, 1);
qt = [2 0 0 -12; 0 2 0 -12; 0 0 2 -10; 0 0 0 1];
st = qt; st(1, 4) = -9;
writeNii(fullfile(d, 'volTal.nii'), 100*rand(rs, [12 12 10]) + 1, qt, st, 'float32', 1, 3);
sm = qt; sm(2, 4) = -11;
writeNii(fullfile(d, 'volMat.nii'), 100*rand(rs, [12 12 10]) + 1, qt, sm, 'float32', 1, 1);
base = struct('name', 'volMatBase.nii', 'data', [], 'hdr', [], 'permutationMatrix', eye(3), ...
              'vol2tal', diag([1.1 1.05 0.95 1]), 'vol2mag', qt, 'talInfo', []);
save(fullfile(d, 'volMat.mat'), 'base', '-v7');
writeNii(fullfile(d, 'volNoBase.nii'), 100*rand(rs, [12 12 10]) + 1, qt, qt, 'float32', 1, 1);
params = struct('x', 1); %#ok<NASGU>
save(fullfile(d, 'volNoBase.mat'), 'params', '-v7');
v4 = 100*rand(rs, [8 9 7 5]) + 1;
v4(2, 2, 2, 3) = nan;
writeNii(fullfile(d, 'vol4d.nii'), v4, qt, qt, 'float32', 1, 1);
writeNii(fullfile(d, 'volSingle.nii'), 100*rand(rs, [10 12]) + 1, qt, qt, 'float32', 1, 1);
ss = qt; ss(3, 1:3) = 0;
writeNii(fullfile(d, 'volSing.nii'), 100*rand(rs, [10 12 8]) + 1, qt, ss, 'float32', 1, 1);
writeNii(fullfile(d, 'volCode0.nii'), round(100*rand(rs, [12 12 10])), qt, sm, 'int16', 0, 0);
qp = [0 0 2 -10; 2 0 0 -12; 0 2 0 -14; 0 0 0 1];        % a volume stored y z x
writeNii(fullfile(d, 'volPerm.nii'), 100*rand(rs, [10 12 14]) + 1, qp, qp, 'float32', 1, 1);
qi = [3 0 0 -25; 0 3 0 -25; 0 0 4 -20; 0 0 0 1];
si = qi; si(1, 4) = -23;
writeNii(fullfile(d, 'inp.nii'), round(1000*rand(rs, [20 20 10])), qi, si, 'int16', 1, 1);
patchBytes(fullfile(d, 'inp.nii'), 148, [uint8('my scan') zeros(1, 73, 'uint8')]);
patchFloat(fullfile(d, 'inp.nii'), 124, 9.5);
writeNii(fullfile(d, 'inpNoS.nii'), 100*rand(rs, [10 10 6]) + 1, qi, si, 'float32', 1, 0);
writeNii(fullfile(d, 'inpNoQ.nii'), 100*rand(rs, [10 10 6]) + 1, qi, si, 'float32', 0, 0);
writeNii(fullfile(d, 'inp4d.nii'), 100*rand(rs, [8 8 6 3]) + 1, qi, si, 'float32', 1, 1);
writeNii(fullfile(d, 'inpPair.img'), 100*rand(rs, [10 10 6]) + 1, qi, si, 'float32', 1, 1);
fid = fopen(fullfile(d, 'inpPair.hdr'), 'a');
fwrite(fid, uint8('EXTN'), 'uint8');
fclose(fid);
sd = si; sd(1, 1:3) = -sd(1, 1:3);                        % the other handedness
writeNii(fullfile(d, 'inpDet.nii'), 100*rand(rs, [20 20 10]) + 1, qi, sd, 'float32', 1, 1);
writeNii(fullfile(d, 'copyA.nii'), 100*rand(rs, [6 6 4]) + 1, eye(4), eye(4), 'float32', 1, 1);
writeNii(fullfile(d, 'copyB.img'), 100*rand(rs, [6 6 4]) + 1, eye(4), eye(4), 'float32', 1, 0);
xform = [1.1 0 0 1; 0 0.9 0 2; 0 0 1 3; 0 0 0 1]; mrAlignVersion = 4.7; %#ok<NASGU>
save(fullfile(d, 'a.mat'), 'xform', 'mrAlignVersion', '-v7');
mrAlignVersion = 4.5; %#ok<NASGU>
save(fullfile(d, 'aOld.mat'), 'xform', 'mrAlignVersion', '-v7');
mrAlignVersion = '4.7'; %#ok<NASGU>
save(fullfile(d, 'aStr.mat'), 'xform', 'mrAlignVersion', '-v7');
save(fullfile(d, 'aNone.mat'), 'xform', '-v7');
xform = [2 0 0 0; 0 1 0 -1; 0 0 0.5 4; 0 0 0 1]; mrAlignVersion = 4.7; %#ok<NASGU>
save(fullfile(d, 'b.mat'), 'xform', 'mrAlignVersion', '-v7');
save(fullfile(d, 'noX.mat'), 'mrAlignVersion', '-v7');
rot = [0.9 0.1 0; -0.1 0.95 0.05; 0.02 0 1]; trans = [3 -2 1]; %#ok<NASGU>
scaleFac = [1/3 1/3 1/4; 0.5 0.5 0.5]; %#ok<NASGU>
save(fullfile(d, 'old42.mat'), 'rot', 'trans', 'scaleFac', '-v7');
save(fullfile(d, 'bad42.mat'), 'rot', '-v7');
writeText(fullfile(d, 'flirt1.txt'), sprintf('1  0  0  4  \n0  1  0  -6  \n0  0  1  2  \n0  0  0  1  \n'));
writeText(fullfile(d, 'flirt2.txt'), sprintf('1,0,0,4\n0,1,0,-6\n0,0,1,2\n'));
writeText(fullfile(d, 'flirt3.txt'), sprintf('hello world\n'));
names = {'vol.nii', 'volTal.nii', 'volMat.nii', 'volMat.mat', 'volNoBase.nii', ...
         'volNoBase.mat', 'vol4d.nii', 'volSingle.nii', 'volSing.nii', 'volCode0.nii', ...
         'volPerm.nii', 'inp.nii', 'inpNoS.nii', 'inpNoQ.nii', 'inp4d.nii', 'inpPair.img', ...
         'inpPair.hdr', 'inpDet.nii', 'copyA.nii', 'copyB.img', 'copyB.hdr', 'a.mat', ...
         'aOld.mat', 'aStr.mat', 'aNone.mat', 'b.mat', 'noX.mat', 'old42.mat', 'bad42.mat', ...
         'flirt1.txt', 'flirt2.txt', 'flirt3.txt'};
inputs = struct('name', names, 'bytes', []);
for i = 1:numel(names)
  inputs(i).bytes = readBytes(fullfile(d, names{i}));
end

function writeNii(f, data, q, s, prec, qcode, scode)
hdr = cbiCreateNiftiHeader(data);
hdr = cbiSetNiftiQform(hdr, q);
hdr = cbiSetNiftiSform(hdr, s);
hdr.xyzt_units = 10;
cbiWriteNifti(f, data, hdr, prec);
[p, n] = fileparts(f);
if strcmp(f(end-3:end), '.img'), f = fullfile(p, [n '.hdr']); end
fid = fopen(f, 'r+');
fseek(fid, 252, 'bof');
fwrite(fid, [qcode scode], 'int16');
fclose(fid);

function patchBytes(f, offset, bytes)
fid = fopen(f, 'r+');
fseek(fid, offset, 'bof');
fwrite(fid, bytes, 'uint8');
fclose(fid);

function patchFloat(f, offset, value)
fid = fopen(f, 'r+');
fseek(fid, offset, 'bof');
fwrite(fid, value, 'float32');
fclose(fid);

function writeText(f, text)
fid = fopen(f, 'w');
fwrite(fid, text, 'char');
fclose(fid);

function restoreInputs
% every input file as written (a case may have changed some), nothing else in the folder
global gMAF
d = gMAF.inDir;
if exist(d, 'dir'), rmdir(d, 's'); end
mkdir(d);
for i = 1:numel(gMAF.inputs)
  fid = fopen(fullfile(d, gMAF.inputs(i).name), 'w');
  fwrite(fid, gMAF.inputs(i).bytes, 'uint8');
  fclose(fid);
end

function out = outFiles(names)
% the bytes of files a case wrote (relative to the input folder; [] for a missing one)
global gMAF
out = struct('name', names, 'bytes', []);
for i = 1:numel(names)
  f = fullfile(gMAF.inDir, names{i});
  out(i).exists = double(isfile(f));
  if isfile(f), out(i).bytes = readBytes(f); end
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% B's cases
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function loadVol(name)
global gMAF
restoreInputs;
queue('paths', {fullfile(gMAF.inDir, name)});
cb('loadVolMenuItem_Callback');

function setupPair(inpName)
global gMAF
loadVol('vol.nii');
queue('paths', {fullfile(gMAF.inDir, inpName)});
cb('loadInplaneMenuItem_Callback');

function setFields(trans, rot)
global gMAF
h = gMAF.handles;
set(h.transX, 'String', trans{1}); set(h.transY, 'String', trans{2});
set(h.transZ, 'String', trans{3});
set(h.rotX, 'String', rot{1}); set(h.rotY, 'String', rot{2}); set(h.rotZ, 'String', rot{3});
cb('transX_Callback');

function fieldsCase
setupPair('inp.nii');
setFields({'1.5', '0', '0'}, {'0', '0', '4'});

function fieldsComplexCase
% a complex number typed into a field: getGuiXform's complex guiXform, then the redraw
setupPair('inp.nii');
setFields({'1+2i', '0', '0'}, {'0', '0', '0'});

function saveAlignCase
fieldsCase;
cb('saveAlignMenuItem_Callback');

function saveAlignPairCase
global gMAF
loadVol('vol.nii');
queue('paths', {fullfile(gMAF.inDir, 'inpPair.img')});
cb('loadInplaneMenuItem_Callback');
cb('saveAlignMenuItem_Callback');

function saveAlignBlankCase
global gMAF
loadVol('vol.nii');
d = fullfile(gMAF.inDir, 'my dir');
mkdir(d);
copyfile(fullfile(gMAF.inDir, 'inp.nii'), fullfile(d, 'inp.nii'));
queue('paths', {fullfile(d, 'inp.nii')});
cb('loadInplaneMenuItem_Callback');
cb('saveAlignMenuItem_Callback');

function saveAlignToFilesCase
global gMAF
fieldsCase;
d = gMAF.inDir;
queue('paths', {{fullfile(d, 'copyA.nii'), fullfile(d, 'copyB.img'), fullfile(d, 'missing.nii')}});
cb('saveAlignToFileMenuItem_Callback');

function saveAlignToFilesCancelCase
fieldsCase;
queue('paths', {[]});
cb('saveAlignToFileMenuItem_Callback');

function resampledCase(callback, outName, pwdName)
global gMAF
setupPair('inp.nii');
setFields({'0', '1', '0'}, {'0', '0', '0'});
d = gMAF.inDir;
mkdir(fullfile(d, pwdName));
if isempty(outName)
  queue('putPaths', {[]});
else
  queue('putPaths', {fullfile(d, outName)});
end
here = pwd;
cd(fullfile(d, pwdName));
try
  cb(callback);
catch err
  cd(here);
  rethrow(err);
end
cd(here);

function importCase(callback, files)
global gMAF
setupPair('inp.nii');
setFields({'0', '0', '0'}, {'5', '0', '0'});
paths = cell(1, numel(files));
for i = 1:numel(files)
  if isempty(files{i}), paths{i} = []; else, paths{i} = fullfile(gMAF.inDir, files{i}); end
end
queue('paths', paths);
cb(callback);

function flirtNoVolumeCase
global ALIGN gMAF
setupPair('inp.nii');
ALIGN.volumeVoxelSize = [];
queue('paths', {fullfile(gMAF.inDir, 'flirt1.txt')});
cb('importAlignFromFlirtMenuItem_Callback');

function exportCase(callback, outName)
global gMAF
setupPair('inp.nii');
setFields({'0', '0', '2'}, {'0', '7', '0'});
queue('putPaths', {fullfile(gMAF.inDir, outName)});
cb(callback);

function exportOldRoundTripCase
global gMAF
exportCase('exportOldAlignMenuItem_Callback', 'old.mat');
queue('paths', {fullfile(gMAF.inDir, 'old.mat')});
cb('importOldAlignMenuItem_Callback');

function identityCase(inpName, answers)
setupPair(inpName);
setFields({'0', '3', '0'}, {'30', '0', '20'});
queue('answers', answers);
cb('initializeIdentityMenuItem_Callback');

function flipCase(callback)
global ALIGN
setupPair('inp.nii');
ALIGN.xform = [2 0 0 1; 0 2 0 2; 0 0 3 3; 0 0 0 1];
setFields({'2', '0', '0'}, {'0', '5', '0'});
cb(callback);

function setSformCase(answer)
global ALIGN
setupPair('inp.nii');
ALIGN.xform = diag([1.5 1.5 2 1]);
setFields({'0', '0', '0'}, {'10', '0', '0'});
queue('params', {answer});
cb('setSform_Callback');

function setSrcToDestCase
setupPair('inp.nii');
setFields({'0', '0', '4'}, {'0', '0', '0'});
queue('params', {struct('srcToDestXform', [2 0 0 1; 0 2 0 0; 0 0 2 -1; 0 0 0 1])});
cb('setSourceToDestination_Callback');

function initCase(callback)
global ALIGN
setupPair('inp.nii');
ALIGN.inplaneHdr.sform44(1, 4) = ALIGN.inplaneHdr.sform44(1, 4) + 5;
setFields({'0', '0', '0'}, {'3', '0', '0'});
pressInit(callback);

function initCodes0Case
global gMAF
loadVol('volCode0.nii');
queue('paths', {fullfile(gMAF.inDir, 'inpNoQ.nii')});
cb('loadInplaneMenuItem_Callback');
pressInit('initializeFromQformMenuItem_Callback');
pressInit('initializeFromSformMenuItem_Callback');

function pressInit(callback)
% Initialize Alignment from Header (qform) is a menu item (Compute Alignment); the sform one has
% no menu item in mrAlignGUI.fig -- only the Advanced Alignment Menu's button 'Initialize
% Alignment from Header Sform' calls it (through cb, gui_mainfcn would get hObject [] and fail
% in its ishghandle([]) test before the callback runs)
if strcmp(callback, 'initializeFromSformMenuItem_Callback')
  advancedButton('sform');
else
  cb(callback);
end

function advancedButton(name)
% the Advanced Alignment Menu's button <name> pressed: the menu opened (the mrParamsDialog
% stand-in records its rows and keeps their callbacks), then the row's callback run as
% mrParamsDialog runs a pushbutton's without passCallbackOutput -- callbackEval(callback, {}):
% e.g. {@initializeFromSformMenuItem_Callback,[],[],handles} is called directly
global gMAF
gMAF.paramsCallbacks = struct;
cb('advancedAlignmentMenuItem_Callback');
if ~isfield(gMAF.paramsCallbacks, name)
  error('(mralignfile_check) the Advanced Alignment Menu has no button %s', name);
end
callbackEval(gMAF.paramsCallbacks.(name), {});

function setBaseFrameCase(name)
loadVol(name);
cb('setBaseCoordinateFrameMenuItem_Callback');

function writeTifCase
global gMAF
setupPair('inp.nii');
h = gMAF.handles;
set(h.transposeButton, 'Value', 1);
queue('putPaths', {fullfile(gMAF.inDir, 'a.tif')});
cb('writeTifMenuItem_Callback');
gMAF.lastImg = refreshAlignDisplay(h);
set(h.transposeButton, 'Value', 0);

function writeTifNoVolumeCase
global ALIGN gMAF
restoreInputs;
ALIGN.volume = [];
queue('putPaths', {fullfile(gMAF.inDir, 'b.tif')});
cb('writeTifMenuItem_Callback');

function undoNoneCase
global ALIGN
setupPair('inp.nii');
ALIGN.oldXform = [];
cb('undoLastAlignmentMenuItem_Callback');

function undoCase
global ALIGN
setupPair('inp.nii');
ALIGN.xform = [3 0 0 0; 0 3 0 0; 0 0 3 0; 0 0 0 1];
ALIGN.oldXform = [2 0 0 1; 0 2 0 2; 0 0 3 3; 0 0 0 1];
ALIGN.oldGuiRotation = [1.23456 0 -2];
ALIGN.oldGuiTranslation = [0.5 0 1];
cb('undoLastAlignmentMenuItem_Callback');

function stopCase(computing)
global ALIGN
ALIGN.currentlyComputingAlignment = computing;
ALIGN.stopComputingAlignment = 0;
cb('stopComputingMenuItem_Callback');
gMAFrecordStop(ALIGN.stopComputingAlignment);
ALIGN.currentlyComputingAlignment = 0;
ALIGN.stopComputingAlignment = 0;

function gMAFrecordStop(flag)
global gMAF
gMAF.stopFlag = flag;      % (runCase keeps it as c.stopFlag)

function orientationCase
global ALIGN gMAF
loadVol('volPerm.nii');
h = gMAF.handles;
ALIGN.coords = [5 6 7];
out = struct;
for b = {'sagittalRadioButton', 'coronalRadioButton', 'axialRadioButton'}
  cb([b{1} '_Callback']);
  out.(b{1}) = struct('sliceOrientation', ALIGN.sliceOrientation, ...
                      'slider', sliderRecord(h));
end
set(h.sliceSlider, 'Value', 2.5);
cb('sliceSlider_Callback');
out.coordsAfterSlider = ALIGN.coords;
gMAF.orientation = out;

function cropCase
global ALIGN gMAF
setupPair('inp.nii');
cb('cropInplanesMenuItem_Callback');
gMAF.crop = ALIGN.crop;
cb('resetCropInplanesMenuItem_Callback');

function vol4dCase(answer)
global gMAF
loadVol('vol.nii');
queue('paths', {fullfile(gMAF.inDir, 'vol4d.nii')}, 'params', {answer});
cb('loadVolMenuItem_Callback');

function inplaneOnlyCase
% a source without a destination: identity, then Set sform (MATLAB: volumeHdr is [])
global ALIGN gMAF
restoreInputs;
ALIGN.volumeHdr = [];
ALIGN.volume = [];
queue('paths', {fullfile(gMAF.inDir, 'inp.nii')});
cb('loadInplaneMenuItem_Callback');
queue('params', {[]});
cb('setSform_Callback');

function reloadSourceCase
setupPair('inp.nii');
cb('loadSourceAsDestination_Callback');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% C: the session and its cases
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function inputs = makeSession(d)
% mrInit on two float32 scans of 5 x 4 x 3 voxels (2 x 2 x 3 mm), 6 frames, TR 1.5 s; two
% anatomies; mrLastView.mat with both loaded as bases. Returns every file's bytes.
global MLR gMAF
mkdir(fullfile(d, 'Raw', 'TSeries'));
mkdir(fullfile(d, 'Anatomy'));
rs = RandStream('mt19937ar', 'Seed', 11);
xform = diag([2 2 3 1]);
for s = 1:2
  data = single(100*rand(rs, [5 4 3 6]));
  hdr = cbiCreateNiftiHeader(data);
  hdr = cbiSetNiftiQform(hdr, xform);
  hdr = cbiSetNiftiSform(hdr, xform);
  hdr.pixdim(5) = 1.5;
  hdr.xyzt_units = 10;
  cbiWriteNifti(fullfile(d, 'Raw', 'TSeries', sprintf('run%02d.nii', s)), data, hdr, 'float32');
end
for a = {'a_anat', 'b_anat'}
  data = single(reshape(1:(6*7*5), [6 7 5]));
  hdr = cbiCreateNiftiHeader(data);
  hdr = cbiSetNiftiQform(hdr, eye(4));
  hdr = cbiSetNiftiSform(hdr, eye(4));
  cbiWriteNifti(fullfile(d, 'Anatomy', [a{1} '.nii']), data, hdr, 'float32');
end
here = pwd;
cd(d);
clear global MLR
global MLR
[sp, gp] = mrInit([], [], 'justGetParams=1', 'defaultParams=1');
mrInit(sp, gp, 'makeReadme=0');
clear global MLR
global MLR
v = newView;
v = loadAnat(v, 'a_anat.nii');
v = loadAnat(v, 'b_anat.nii');
% the graphics handles a window's refreshMLRDisplay leaves in each base's h, which mrSaveView
% saves as MCOS objects (with the subsystem data) -- as in every mrLastView.mat saved from a
% window, e.g. the example session's: Export to mrLoadRet-4.5 then removes bases from such a file
hFig = figure('Visible', 'off');
hAx = axes('Parent', hFig);
v = viewSet(v, 'baseHandle', image(hAx, 'CData', zeros(2)), 1);
v = viewSet(v, 'baseHandle', patch(hAx, [0 1 1], [0 0 1], 'r'), 2);
gMAF.lastViewHandleClasses = {class(v.baseVolumes(1).h), class(v.baseVolumes(2).h)};
mrSaveView(v);
delete(hFig);
deleteView(v);
clear global MLR
cd(here);
ensureStandIns;
files = listFiles(d, '');
inputs = struct('name', files, 'bytes', []);
for i = 1:numel(files)
  inputs(i).bytes = readBytes(fullfile(d, files{i}));
end
gMAF.sessDir = d;

function files = listFiles(root, rel)
files = {};
l = dir(fullfile(root, rel));
for i = 1:numel(l)
  if any(strcmp(l(i).name, {'.', '..'})), continue, end
  r = fullfile(rel, l(i).name);
  if l(i).isdir
    files = [files listFiles(root, r)]; %#ok<AGROW>
  else
    files{end+1} = r; %#ok<AGROW>
  end
end

function restoreSession
global gMAF
freshMLR;
d = gMAF.sessDir;
if exist(d, 'dir'), rmdir(d, 's'); end
for i = 1:numel(gMAF.sessionInputs)
  f = fullfile(d, gMAF.sessionInputs(i).name);
  p = fileparts(f);
  if ~exist(p, 'dir'), mkdir(p); end
  fid = fopen(f, 'w');
  fwrite(fid, gMAF.sessionInputs(i).bytes, 'uint8');
  fclose(fid);
end

function freshMLR
global MLR
if ~isempty(MLR) && isfield(MLR, 'views')
  for i = 1:numel(MLR.views)
    if ~isempty(MLR.views{i})
      try, deleteView(i); catch, end
    end
  end
end
clear global MLR

function c = addSession(c)
% what the session holds after the case: each scan's header bytes and params, mrLastView.mat's
% bases
global gMAF
d = gMAF.sessDir;
c.scanHeaders = {};
for s = 1:2
  f = fullfile(d, 'Raw', 'TSeries', sprintf('run%02d.nii', s));
  b = readBytes(f);
  c.scanHeaders{s} = b(1:352);
end
l = load(fullfile(d, 'mrSession.mat'));
c.scanParams = l.groups(1).scanParams;
c.lastViewBases = {};
if isfile(fullfile(d, 'mrLastView.mat'))
  lv = load(fullfile(d, 'mrLastView.mat'), 'view');
  if ~isempty(lv.view.baseVolumes)
    c.lastViewBases = {lv.view.baseVolumes(:).name};
  end
end
freshMLR;

function setupAlignForExport
setupPair('inp.nii');
setFields({'1.5', '0', '0'}, {'0', '0', '4'});

function saveSformCase(how, answers, lists)
global ALIGN gMAF
restoreSession;
setupAlignForExport;
gMAF.exportSform = ALIGN.volumeHdr.sform44 * ALIGN.guiXform * ALIGN.xform;
gMAF.exportSformCode = ALIGN.volumeHdr.sform_code;
here = pwd;
switch how
  case 'pwd'
    cd(gMAF.sessDir);
  case 'dialog'
    cd(gMAF.tmpDir);
    queue('getfiles', {{'mrSession.mat', [gMAF.sessDir filesep]}});
  case 'other'
    cd(gMAF.tmpDir);
    queue('getfiles', {{'other.mat', [gMAF.tmpDir filesep]}});
end
queue('answers', answers, 'params', {[]}, 'lists', lists);
try
  cb('exportMrLoadRet4_Callback');
catch err
  cd(here);
  rethrow(err);
end
cd(here);

function setScan(field, value, scan)
global gMAF
here = pwd;
cd(gMAF.sessDir);
freshMLR;
v = newView;
v = viewSet(v, field, value, scan, 1);
saveSession;
deleteView(v);
freshMLR;
cd(here);
ensureStandIns;

function exportTalCase(how, answers)
global ALIGN gMAF
restoreSession;
switch how
  case 'diff'
    setScan('scanvol2mag', [2 0 0 0; 0 2 0 0; 0 0 2 0; 0 0 0 1], 2);
  case 'code3'
    setScan('scansformcode', 3, 1);
end
setupAlignForExport;
ALIGN.volBase.vol2tal = diag([1.1 1.05 0.95 1]);
gMAF.exportVol2tal = ALIGN.volBase.vol2tal;
gMAF.exportVol2mag = ALIGN.volBase.vol2mag;
here = pwd;
cd(gMAF.sessDir);
queue('answers', [{'Yes'} answers], 'params', {struct('Bases_', 0, 'ROIs_', 0), []});
try
  cb('exportTal2Session_Callback');
catch err
  cd(here);
  rethrow(err);
end
cd(here);

function exportTalRoisCase
global ALIGN gMAF
restoreSession;
d = gMAF.sessDir;
mkdir(fullfile(d, 'ROIs'));
r1 = struct('name', 'r1', 'voxelSize', [1 1 1], 'xform', eye(4), ...
            'coords', [1; 2; 3; 1], 'color', 'blue', 'sformCode', 1); %#ok<NASGU>
save(fullfile(d, 'ROIs', 'r1.mat'), 'r1', '-v7');
setupAlignForExport;
ALIGN.volBase.vol2tal = diag([1.1 1.05 0.95 1]);
here = pwd;
cd(d);
queue('answers', {'Yes'}, 'params', {struct('Bases_', 0, 'EPIs_', 0)}, ...
      'paths', {{fullfile(d, 'ROIs', 'r1.mat')}});
try
  cb('exportTal2Session_Callback');
catch err
  cd(here);
  rethrow(err);
end
cd(here);

function exportTalBasesCase
global ALIGN gMAF
restoreSession;
d = gMAF.sessDir;
setupAlignForExport;
ALIGN.volBase.vol2tal = diag([1.1 1.05 0.95 1]);
here = pwd;
cd(d);
queue('answers', {'Yes', 'Yes', 'No'}, 'params', {struct('ROIs_', 0, 'EPIs_', 0)}, ...
      'paths', {{fullfile(d, 'Anatomy', 'a_anat.nii')}, []});
try
  cb('exportTal2Session_Callback');
catch err
  cd(here);
  rethrow(err);
end
cd(here);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% the case runner, the window, the records
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function c = runCase(label, f)
% one case, from a new mrAlign (its window made again: ALIGN as mrAlign.m and the opening
% function leave it, as the Python test's new_state)
global gMAF
c = struct('label', label, 'error', '', 'stack', '', 'printed', '');
try
  ensureStandIns;
  freshAlign;
catch err
  c.error = ['(mralignfile_check) could not restart mrAlign: ' err.message];
  c.stack = stackText(err);
  return
end
gMAF.log = {};
gMAF.warnings = {};
gMAF.warningSizes = {};
gMAF.lastImg = [];
gMAF.orientation = [];
gMAF.crop = [];
gMAF.exportSform = [];
gMAF.exportSformCode = [];
gMAF.exportVol2tal = [];
gMAF.exportVol2mag = [];
gMAF.stopFlag = [];
try
  c.printed = evalc('f();');
catch err
  c.error = err.message;
  c.stack = stackText(err);
end
c.log = gMAF.log;
c.warnings = gMAF.warnings;
c.warningSizes = gMAF.warningSizes;
c.leftover = struct('paths', numel(gMAF.paths), 'putPaths', numel(gMAF.putPaths), ...
                    'answers', numel(gMAF.answers), 'params', numel(gMAF.params), ...
                    'getfiles', numel(gMAF.getfiles), 'lists', numel(gMAF.lists));
gMAF.paths = {}; gMAF.putPaths = {}; gMAF.getfiles = {}; gMAF.answers = {};
gMAF.params = {}; gMAF.lists = {};
c.state = alignRecord;
c.img = gMAF.lastImg;
c.orientation = gMAF.orientation;
c.crop = gMAF.crop;
c.exportSform = gMAF.exportSform;
c.exportSformCode = gMAF.exportSformCode;
c.exportVol2tal = gMAF.exportVol2tal;
c.exportVol2mag = gMAF.exportVol2mag;
c.stopFlag = gMAF.stopFlag;

function queue(varargin)
global gMAF
for i = 1:2:numel(varargin)
  gMAF.(varargin{i}) = varargin{i+1};
end

function cb(name, varargin)
% mrAlignGUI('<callback>', hObject, [], handles)
global gMAF
h = gMAF.handles;
tag = regexprep(name, '_Callback$', '');
obj = [];
if isfield(h, tag), obj = h.(tag); end
mrAlignGUI(name, obj, [], h, varargin{:});

function h = startMrAlign
mrAlign;
fig = mrAlignFigure;
if isempty(fig), error('(mralignfile_check) mrAlign did not open its window'); end
h = guidata(fig);

function freshAlign
% the mrAlign window deleted (its axes' DeleteFcn clears ALIGN) and opened again
global gMAF
fig = mrAlignFigure;
if ~isempty(fig)
  set(fig, 'CloseRequestFcn', 'closereq');
  delete(fig);
end
clear global ALIGN
gMAF.handles = startMrAlign;

function fig = mrAlignFigure
fig = [];
figs = findall(0, 'Type', 'figure', 'Tag', 'figure1');
for i = 1:numel(figs)
  if strncmp(get(figs(i), 'Name'), 'mrAlign', 7), fig = figs(i); end
end

function t = fieldTexts(h, which)
if strcmp(which, 'trans')
  t = {get(h.transX, 'String'), get(h.transY, 'String'), get(h.transZ, 'String')};
else
  t = {get(h.rotX, 'String'), get(h.rotY, 'String'), get(h.rotZ, 'String')};
end

function s = sliderRecord(h)
s = struct('min', get(h.sliceSlider, 'Min'), 'max', get(h.sliceSlider, 'Max'), ...
           'step', get(h.sliceSlider, 'SliderStep'), 'value', get(h.sliceSlider, 'Value'));

function s = alignRecord
global ALIGN gMAF
s = struct('empty', double(isempty(ALIGN)));
if isempty(ALIGN), return, end
f = {'volumePath', 'inplanePath', 'xform', 'guiXform', 'volSize', 'inplaneSize', ...
     'volumeVoxelSize', 'inplaneVoxelSize', 'crop', 'sliceOrientation', 'coords', ...
     'xformICCorrection', 'volumePermutation', 'volumeClip', 'inplanesClip', ...
     'xformIsRigidBody', 'oldXform', 'oldGuiRotation', 'oldGuiTranslation', ...
     'robustAlignment', 'rigidBodyAlignment', 'reverseContrastAlignment', ...
     'ignoreZeroVoxels', 'displayAlignmentSteps', 'currentlyComputingAlignment', ...
     'stopComputingAlignment'};
for i = 1:numel(f)
  if isfield(ALIGN, f{i}), s.(f{i}) = ALIGN.(f{i}); end
end
s.hasCorrectedVolume = double(isfield(ALIGN, 'correctedVolume') && ~isempty(ALIGN.correctedVolume));
s.hasMisspelledField = double(isfield(ALIGN, 'oldGuiTranlastion'));
if isfield(ALIGN, 'volumeHdr'), s.volumeHdr = hdrRecord(ALIGN.volumeHdr); end
if isfield(ALIGN, 'inplaneHdr'), s.inplaneHdr = hdrRecord(ALIGN.inplaneHdr); end
if isfield(ALIGN, 'volBase'), s.volBase = baseRecord(ALIGN.volBase); end
if isfield(ALIGN, 'inplaneBase'), s.inplaneBase = baseRecord(ALIGN.inplaneBase); end
if isfield(ALIGN, 'volume') && ~isempty(ALIGN.volume) && numel(ALIGN.volume) <= 1000
  s.volume = ALIGN.volume;                 % (the 4-D cases' 8 x 9 x 7 volume)
end
h = gMAF.handles;
if isstruct(h) && isfield(h, 'figure1') && ishandle(h.figure1)
  s.gui = struct('trans', {fieldTexts(h, 'trans')}, 'rot', {fieldTexts(h, 'rot')}, ...
                 'slider', sliderRecord(h), ...
                 'radio', [get(h.sagittalRadioButton, 'Value') ...
                           get(h.coronalRadioButton, 'Value') get(h.axialRadioButton, 'Value')], ...
                 'name', get(h.figure1, 'Name'));
  for tag = {'setTalXform', 'exportTal2Session', 'setBaseCoordinateFrameMenuItem', ...
             'loadSourceAsDestination'}
    s.gui.enable.(tag{1}) = char(get(h.(tag{1}), 'Enable'));
  end
end

function r = hdrRecord(hdr)
r = [];
if isempty(hdr) || ~isstruct(hdr), return, end
r = struct;
for f = {'sform44', 'qform44', 'sform_code', 'qform_code', 'pixdim', 'dim', 'srow_x', ...
         'srow_y', 'srow_z', 'scl_slope', 'scl_inter', 'datatype', 'vox_offset', 'descrip'}
  if isfield(hdr, f{1}), r.(f{1}) = hdr.(f{1}); end
end

function r = baseRecord(b)
r = [];
if isempty(b) || ~isstruct(b), return, end
r = struct;
for f = {'name', 'vol2mag', 'vol2tal', 'permutationMatrix', 'range', 'clip', 'type'}
  if isfield(b, f{1}), r.(f{1}) = b.(f{1}); end
end
r.fieldNames = fieldnames(b)';
if isfield(b, 'data'), r.dataSize = size(b.data); end

function x = loadIf(f)
x = [];
if isfile(f)
  try
    x = load(f);
  catch err
    x = struct('loadError', err.message);
  end
end

function t = readTif(f)
t = [];
if isfile(f), t = imread(f); end

function t = stackText(err)
t = '';
for i = 1:numel(err.stack)
  t = sprintf('%s%s:%d\n', t, err.stack(i).name, err.stack(i).line);
end

function saveRef(thisDir, ref)
outName = fullfile(thisDir, 'reference_mralignfile.mat');
% plain save (v7): mrpytools cannot read HDF5/-v7.3 files
save(outName, 'ref', '-v7');
disp(sprintf('(mralignfile_check) wrote %s', outName));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% stand-ins
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function writeLines(f, lines)
fid = fopen(f, 'w');
fprintf(fid, '%s\n', lines{:});
fclose(fid);

function writeStandIns(d)
mkdir(d);
writeLines(fullfile(d, 'mlrGetPathStrDialog.m'), {
  'function pathstr = mlrGetPathStrDialog(startPathStr, title, filterspec, multiselect)'
  '% mralignfile_check''s stand-in: records the dialog, answers the next of gMAF.paths'
  'global gMAF'
  'if nargin < 1, startPathStr = ''''; end'
  'if nargin < 2, title = ''''; end'
  'if nargin < 3, filterspec = ''''; end'
  'if nargin < 4, multiselect = ''off''; end'
  'gMAF.log{end+1} = struct(''kind'', ''getPath'', ''title'', title, ''start'', startPathStr, ...'
  '                         ''filterspec'', {filterspec}, ''multiselect'', multiselect);'
  'if isempty(gMAF.paths), pathstr = []; return, end'
  'pathstr = gMAF.paths{1};'
  'gMAF.paths(1) = [];'});
writeLines(fullfile(d, 'putPathStrDialog.m'), {
  'function pathstr = putPathStrDialog(startPathStr, title, filterspec)'
  '% mralignfile_check''s stand-in: records the dialog, answers the next of gMAF.putPaths'
  'global gMAF'
  'if nargin < 1, startPathStr = ''''; end'
  'if nargin < 2, title = ''''; end'
  'if nargin < 3, filterspec = ''''; end'
  'gMAF.log{end+1} = struct(''kind'', ''putPath'', ''title'', title, ''start'', startPathStr, ...'
  '                         ''filterspec'', {filterspec});'
  'if isempty(gMAF.putPaths), pathstr = []; return, end'
  'pathstr = gMAF.putPaths{1};'
  'gMAF.putPaths(1) = [];'});
writeLines(fullfile(d, 'uigetfile.m'), {
  'function [filename, pathname, filterindex] = uigetfile(varargin)'
  '% mralignfile_check''s stand-in: records the dialog, answers the next of gMAF.getfiles'
  '% ({filename, path ending with a file separator, as uigetfile''s}); none left: Cancel'
  'global gMAF'
  'gMAF.log{end+1} = struct(''kind'', ''uigetfile'', ''args'', {varargin});'
  'filterindex = 1;'
  'if isempty(gMAF.getfiles), filename = 0; pathname = 0; return, end'
  'a = gMAF.getfiles{1};'
  'gMAF.getfiles(1) = [];'
  'filename = a{1};'
  'pathname = a{2};'});
writeLines(fullfile(d, 'questdlg.m'), {
  'function answer = questdlg(question, varargin)'
  '% mralignfile_check''s stand-in: records the question, answers the next of gMAF.answers'
  '% (none left: the default button -- the last argument with buttons, else Yes)'
  'global gMAF'
  'gMAF.log{end+1} = struct(''kind'', ''questdlg'', ''question'', {question}, ''args'', {varargin});'
  'if isempty(gMAF.answers)'
  '  if numel(varargin) >= 3, answer = varargin{end}; else, answer = ''Yes''; end'
  '  return'
  'end'
  'answer = gMAF.answers{1};'
  'gMAF.answers(1) = [];'});
writeLines(fullfile(d, 'mrParamsDialog.m'), {
  'function [params, params2] = mrParamsDialog(paramsInfo, titleString, varargin)'
  '% mralignfile_check''s stand-in: records the dialog''s rows (names, defaults, text options)'
  '% and keeps the rows'' callbacks (gMAF.paramsCallbacks.<name>: a button is pressed with'
  '% callbackEval); a modeless dialog answers []; a modal one its defaults with the next of'
  '% gMAF.params (a struct of values, [] for the defaults, ''cancel'' for Cancel); an empty'
  '% paramsInfo []'
  'global gMAF'
  'params2 = [];'
  'if nargin < 2, titleString = ''''; end'
  'rows = cell(1, numel(paramsInfo));'
  'cbks = struct;'
  'for i = 1:numel(paramsInfo)'
  '  row = paramsInfo{i};'
  '  r = struct(''name'', row{1}, ''default'', [], ''options'', {{}});'
  '  if numel(row) > 1 && (isnumeric(row{2}) || ischar(row{2}) || islogical(row{2}) || iscellstr(row{2})), r.default = row{2}; end'
  '  for j = 3:numel(row), if ischar(row{j}), r.options{end+1} = row{j}; end, end'
  '  rows{i} = r;'
  '  for j = 3:numel(row) - 1'
  '    if ischar(row{j}) && strcmp(row{j}, ''callback'')'
  '      try, cbks.(row{1}) = row{j + 1}; catch, end'
  '      break'
  '    end'
  '  end'
  'end'
  'gMAF.paramsCallbacks = cbks;'
  'modal = 1;'
  'for i = 1:numel(varargin), if ischar(varargin{i}) && strcmp(varargin{i}, ''modal=0''), modal = 0; end, end'
  'gMAF.log{end+1} = struct(''kind'', ''params'', ''title'', titleString, ''rows'', {rows}, ''modal'', modal);'
  'params = [];'
  'if isempty(paramsInfo) || ~modal, return, end'
  'params = mrParamsDefault(paramsInfo);'
  'if isempty(gMAF.params), return, end'
  'a = gMAF.params{1};'
  'gMAF.params(1) = [];'
  'if ischar(a) && strcmp(a, ''cancel''), params = []; return, end'
  'if isstruct(a)'
  '  f = fieldnames(a);'
  '  for i = 1:numel(f), params.(f{i}) = a.(f{i}); end'
  'end'});
writeLines(fullfile(d, 'selectInList.m'), {
  'function [numberList, names] = selectInList(thisView, type, title, preselected, groupNum)'
  '% mralignfile_check''s stand-in: records the list (the bases'' names), answers the next of'
  '% gMAF.lists (none left: Cancel)'
  'global gMAF'
  'names = {};'
  'try, names = viewGet(thisView, ''baseNames''); catch, end'
  'if nargin < 3, title = ''''; end'
  'if nargin < 4, preselected = ''unset''; end'
  'gMAF.log{end+1} = struct(''kind'', ''selectInList'', ''type'', type, ''title'', title, ...'
  '                         ''names'', {names}, ''preselected'', {preselected});'
  'if isempty(gMAF.lists), numberList = []; return, end'
  'numberList = gMAF.lists{1};'
  'gMAF.lists(1) = [];'});
writeLines(fullfile(d, 'selectCropRegion.m'), {
  'function cropRegion = selectCropRegion(volume)'
  '% mralignfile_check''s stand-in: records the size; answers [2 3 1; 10 12 4]'
  'global gMAF'
  'answer = [2 3 1; 10 12 4];'
  'gMAF.log{end+1} = struct(''kind'', ''selectCropRegion'', ''size'', size(volume), ''answer'', answer);'
  'cropRegion = [];'
  'if isempty(volume), mrWarnDlg(''(selectCropRegion) The source volume is empty''); return, end'
  'cropRegion = answer;'});
writeLines(fullfile(d, 'mrWarnDlg.m'), {
  'function h = mrWarnDlg(warnstr, verbose)'
  '% mralignfile_check''s stand-in: records the text (a column of characters read in order) and'
  '% its size, prints it as mrWarnDlg does'
  'global gMAF'
  'h = [];'
  'gMAF.warningSizes{end+1} = size(warnstr);'
  'if ischar(warnstr), warnstr = warnstr(:)''; end'
  'gMAF.warnings{end+1} = warnstr;'
  'disp(sprintf(''Warning: %s'', warnstr));'});
writeLines(fullfile(d, 'mrErrorDlg.m'), {
  'function mrErrorDlg(errstr, varargin)'
  '% mralignfile_check''s stand-in: an error the case''s try/catch records (mrTools'' own stops'
  '% in the debugger when the verbose preference is ''No'')'
  'error(''mralignfile_check:mrErrorDlg'', ''%s'', errstr);'});
writeLines(fullfile(d, 'mrMsgBox.m'), {
  'function h = mrMsgBox(msgstr, modal)'
  '% mralignfile_check''s stand-in'
  'global gMAF'
  'gMAF.log{end+1} = struct(''kind'', ''msgBox'', ''text'', msgstr);'
  'h = [];'});
writeLines(fullfile(d, 'mrCloseDlg.m'), {
  'function mrCloseDlg(h)'
  '% mralignfile_check''s stand-in'});
writeLines(fullfile(d, 'mrEditPrefs.m'), {
  'function mrEditPrefs'
  '% mralignfile_check''s stand-in'
  'global gMAF'
  'gMAF.log{end+1} = struct(''kind'', ''mrEditPrefs'');'});
writeLines(fullfile(d, 'refreshMLRDisplay.m'), {
  'function [img, base, roi, overlays, altBase] = refreshMLRDisplay(viewNum)'
  '% mralignfile_check''s stand-in: the views have no window to draw in'
  'img = []; base = []; roi = []; overlays = []; altBase = [];'});

function clearStandIns
clear mlrGetPathStrDialog putPathStrDialog uigetfile questdlg mrParamsDialog selectInList
clear selectCropRegion mrWarnDlg mrErrorDlg mrMsgBox mrCloseDlg mrEditPrefs refreshMLRDisplay

function ensureStandIns
% the stand-ins first on the path (mlrPath, run by mrGlobals, may have put mrTools above them)
global gMAF
d = gMAF.standInDir;
names = {'mlrGetPathStrDialog', 'putPathStrDialog', 'uigetfile', 'questdlg', 'mrParamsDialog', ...
         'selectInList', 'selectCropRegion', 'mrWarnDlg', 'mrErrorDlg', 'mrMsgBox', 'mrCloseDlg', ...
         'mrEditPrefs', 'refreshMLRDisplay'};
for i = 1:numel(names)
  if ~standInFirst(names{i}, d)
    addpath(d);
    clearStandIns;
    break
  end
end
for i = 1:numel(names)
  if ~standInFirst(names{i}, d)
    error('(mralignfile_check) the stand-in %s is not first on the path (%s)', names{i}, ...
          which(names{i}));
  end
end

function tf = standInFirst(name, d)
% whether MATLAB finds the stand-in name.m in d first (also when which names d another way,
% e.g. /private/var for macOS's /var)
w = which(name);
[parent, leaf] = fileparts(d);
[~, parentLeaf] = fileparts(parent);
tail = [filesep parentLeaf filesep leaf filesep name '.m'];
tf = ~isempty(w) && (strcmp(w, fullfile(d, [name '.m'])) || ...
                     (numel(w) >= numel(tail) && strcmp(w(end-numel(tail)+1:end), tail)));

function removeStandIns(d)
if ~isempty(strfind(path, d))
  rmpath(d);
end
clearStandIns;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% clean-up
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function closeNewFiles(before)
leaked = setdiff(openFileIds, before);
for i = 1:numel(leaked)
  fclose(leaked(i));
end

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
    disp(sprintf('(mralignfile_check) Deleted %s, which mrTools made during the check', prefsFile));
  end
  return
end
if ~isequal(readBytesIfFile(prefsFile), prefsBytes)
  fid = fopen(prefsFile, 'w');
  if fid == -1
    warning('(mralignfile_check) Could not restore %s', prefsFile);
    return
  end
  fwrite(fid, prefsBytes, 'uint8');
  fclose(fid);
  disp(sprintf('(mralignfile_check) Restored %s as it was before', prefsFile));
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

function cleanUp(origDir, origPath, tmpDir, standInDir, oldFigs, prefsFile, prefsExisted, ...
                 prefsBytes, openFiles)
cd(origDir);
removeStandIns(standInDir);
path(origPath);                            % (as it was: mlrPath may have changed it)
closeNewFiles(openFiles);
closeNewFigures(oldFigs);
restorePrefs(prefsFile, prefsExisted, prefsBytes);
clear global mrDEFAULTS
clear global gMAF
clear global MLR
clear global ALIGN
if exist(tmpDir, 'dir')
  rmdir(tmpDir, 's');
end

function ids = openFileIds
% the identifiers of the files open now: openedFiles (since R2024a; R2025a removed fopen('all'))
if exist('openedFiles') > 0 %#ok<EXIST>
  ids = openedFiles;
else
  ids = fopen('all');
end
