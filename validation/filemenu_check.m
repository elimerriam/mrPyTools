function filemenu_check
% filemenu_check.m
%
%   usage: filemenu_check
%  purpose: MATLAB side of the validation of the File and Edit menu items mrpytools ported on
%           2026-11-29 (docs/differences.md, "File and Edit menu items: Use current scan, Export
%           surface, Load from volume directory, Import ROI, Dicom Info, Copy/Paste sform").
%           Writes <this folder>/reference_filemenu.mat for tests/test_filemenu_reference.py:
%           A. readdicomheader (mrUtilities/File/Dicom) on a header dump the script writes -- whole
%              numbers, numbers with one decimal and with more, text, a backslash list, an empty
%              value, a value str2num evaluates ('1-2', 'pi'), skipped lines (a hex element, a hex
%              group), '//' overlapping, a name with trailing blanks, a last line without a
%              newline, 'ACQ MR Acquisition Type' with and without the blank before '//' that
%              AFNI's dicom_hdr writes (viewGet '3d' asks for MR_Acquisition_Type_) --, on each
%              of its lines alone, and on three dumps MATLAB's eval fails on (a '-' in a name, a
%              quote in a value, a CRLF line's '\r' in a text value);
%           B. on a session the script makes in a temporary folder (two float32 scans of 4 x 5 x 3
%              x 6 voxels, 2 x 2 x 3 mm, TR 1.5 s; mrInit):
%              1. File > Base anatomy > Use current scan: loadAnat as useCurrentScanMenuItem_Callback
%                 calls it, for scan 1 (the frame dialog answered 0: the mean) and scan 2 (frame 3):
%                 the base it makes and the dialog's paramsInfo;
%              2. Edit > Scan > Dicom Info: dicomInfo with a stand-in mrParamsDialog that records
%                 its rows, in seven cases: a scan with a dicomInfo auxParam (Stanford's layout), a
%                 scan with a header dump beside its time series (NYU's), an average of the two
%                 scans before their auxParams are set (its originals' dicomInfo), the average
%                 whose originals' auxParams are header structs (two headers), the same with
%                 headers that differ in their fields (MATLAB fails), a dicomInfo struct with none
%                 of the fields shown, a scan without dicom information; viewGet dicom,
%                 dicomName, tr and 3d -- and viewGet 3d of a header dump whose MR Acquisition
%                 Type line has the blank before '//';
%              3. File > ROI > Import: importROI of old mrLoadRet ROI files the script writes (an
%                 Inplane ROI, a Gray one, one without viewType, one whose viewType is [], a file
%                 without an ROI) onto a base anatomy the script installs (an oblique sform); an
%                 ROI whose name is taken; and a view without a base;
%              4. Edit > Base Anatomy > Transforms > Copy sform / Paste sform: the lines of
%                 GLM_v2Plugin.m's callbacks (579-600: subfunctions a script cannot call) on bases
%                 the script installs -- a flipped sform, an oblique one, a base whose sform_code
%                 is 0 -- and on clipboards without a matrix (a base, [], none);
%              5. Edit > Scan > Transforms > sform / scan2base and Edit > Base Anatomy >
%                 Transforms > sform / base2scan: the viewSet lines each dialog runs when its
%                 question is answered Yes (mrLoadRetGUI.m:1189-1190, 1215, 1652-1653, 1682; the
%                 saveSession and cache lines left out: the session is the script's, the views
%                 have no window) in six cases -- a scan sform with sform code 1 and with 0, a
%                 scan2base, a base sform left unchanged on a base whose code is 0, a base sform
%                 with code 1, a base2scan --: the scan's and the base's headers before and after;
%           C. mlrExportOFF of a small surface (with a degenerate triangle) as .obj without colours,
%              with grey, RGB and n x 1 x 3 colours, with a .vff file of colours, without an
%              extension, as .stl and .STL, with an unknown extension, with colours of a wrong
%              size and of two columns (MATLAB fails), with a missing .vff file, and a triangle
%              whose normal has a negative zero: every file's text; and viewGet baseSurface of a
%              surface base the script installs, exported with given colours.
%           The dialogs are answered by stand-ins put on the path for section B only: mrParamsDialog
%           records what it is given and answers (the frame number, a new name for viewSet
%           newROI's 'Non unique ROI name' dialog, nothing for 'Dicom parameters'), mrMsgBox
%           records, refreshMLRDisplay draws nothing (the views have no window); and from section B
%           to the end mrErrorDlg raises the error, which the case records (mrTools' own stops in
%           the debugger when the verbose preference is 'No'). Writes only into a temporary
%           folder, deleted at the end; importROI's mrSetPref('importROIPath') writes
%           ~/.mrDefaults.mat, which is put back as it was -- deleted if the check made it -- and
%           the preferences in memory are cleared so that MATLAB reads the file again.
%           Run it with mrLoadRet not running. Every case is in try/catch: one that fails is
%           recorded with its error message. ref.meta (referenceMeta.m) records the MATLAB version,
%           the mrTools commit and the date for validation/reference_manifest.json.
%
%   example:
%     addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
%     filemenu_check

thisDir = fileparts(mfilename('fullpath'));
origDir = pwd;
tmpDir = tempname;
mkdir(tmpDir);
oldFigs = findall(0, 'Type', 'figure');
prefsFile = mrDefaultsFilename;
prefsExisted = isfile(prefsFile);
prefsBytes = readBytesIfFile(prefsFile);
openFiles = openFileIds;
cleanupObj = onCleanup(@() cleanUp(origDir, tmpDir, oldFigs, prefsFile, prefsExisted, ...
                                   prefsBytes, openFiles));

global MLR
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(filemenu_check) Please quit mrLoadRet first (mrQuit), then run filemenu_check again.');
end
clear global MLR
global MLR

ref = struct;
ref.meta = referenceMeta(mfilename, {});
ref.matlabVersion = version;
ref.date = datestr(now);
ref.prefs = struct('verbose', mrGetPref('verbose'), ...
                   'niftiFileExtension', mrGetPref('niftiFileExtension'), ...
                   'corticalDepthBins', mrGetPref('corticalDepthBins'));
nl = char(10);
cr = char(13);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% A. readdicomheader
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
a = struct('error', '');
try
  text = ['0002 0000        4 [128     ] //    META Group Length//196' nl ...
          '0002 0001        2 [144     ] //    META File Meta Information Version//' nl ...
          '0008 0008       22 [354     ] //                  ID Image Type//ORIGINAL\PRIMARY\M\ND' nl ...
          '0008 0020        8 [672     ] //              ID Study Date//20050208' nl ...
          '0008 0030       14 [688     ] //              ID Study Time//093012.500000' nl ...
          '0010 0010        8 [800     ] //        PAT Patient''s Name//Doe^J' nl ...
          '0018 0050        2 [900     ] //    ACQ Slice Thickness//3' nl ...
          '0018 0080        4 [1014    ] //            ACQ Repetition Time//1500' nl ...
          '0018 0081        2 [1026    ] //                  ACQ Echo Time//30' nl ...
          '0018 0084       10 [1040    ] //       ACQ Imaging Frequency//63.6767339' nl ...
          '0018 1314        2 [1100    ] //            ACQ Flip Angle//90' nl ...
          '0018 1316        8 [1110    ] //                    ACQ SAR//0.0123456789' nl ...
          '0018 1318        8 [1120    ] //                  ACQ dB/dt//1-2' nl ...
          '0018 1319        2 [1125    ] //                  ACQ Value Pi//pi' nl ...
          '0019 100a        2 [1200    ] //       Unimplemented//xx' nl ...
          '7fe0 0010        2 [1300    ] //       PXL Pixel Data//1' nl ...
          '0018 00e1        2 [1350    ] //       ACQ Hex Element//7' nl ...
          '0018 1020       12 [1400    ] //       ACQ Software Version//syngo MR B17' nl ...
          '0018 0082        4 [1500    ] //       ACQ Inversion Time//12345678.9' nl ...
          '0018 1030        4 [1550    ] //       ACQ Protocol Name///ep2d' nl ...
          '0018 1031        4 [1560    ] //       ACQ Trailing Name //5' nl ...
          '0018 1032        4 [1570    ] //       ACQ Sequence Name//epfid2d1' nl ...
          '0018 1033        4 [1580    ] //       ACQ Two Values//64 64' nl ...
          '0018 0023        2 [1590    ] //       ACQ MR Acquisition Type //3D' nl ...
          '0018 0024        2 [1595    ] //       ACQ MR Acquisition Type//2D' nl ...
          '0018 0095        4 [1600    ] //       ACQ Pixel Bandwidth//1500'];
  a.text = text;
  f = fullfile(tmpDir, 'scan-header.txt');
  writeText(f, text);
  % (until 2026-11-30 the dump held a CRLF line, on whose '\r' readdicomheader's eval failed --
  % 'Character vector is not terminated properly' -- so nothing of part A was recorded: that
  % line is crash case 3 now, every line is also read on its own, and an error of the whole
  % dump no longer stops the part)
  a.headerError = '';
  a.header = [];
  try
    a.header = readdicomheader(f);
  catch err
    a.headerError = err.message;
  end
  ends = [strfind(text, nl), length(text)];
  starts = [1, ends(1:end-1) + 1];
  a.lines = {};
  for k = 1:numel(starts)
    if starts(k) > ends(k), continue; end
    c = struct('text', text(starts(k):ends(k)), 'error', '', 'header', []);
    try
      f = fullfile(tmpDir, sprintf('line%i-header.txt', k));
      writeText(f, c.text);
      c.header = readdicomheader(f);
    catch err
      c.error = err.message;
    end
    a.lines{end+1} = c;
  end
  crashTexts = {['0018 1110        4 [1130    ] //   ACQ Distance Source-Detector//2.5' nl], ...
                ['0010 0010        8 [800     ] //        PAT Patient Name//O''Brien' nl], ...
                ['0018 1032        4 [1570    ] //       ACQ Sequence Name//epfid2d1' cr nl]};
  a.crash = cell(1, numel(crashTexts));
  for k = 1:numel(crashTexts)
    c = struct('text', crashTexts{k}, 'error', '', 'header', []);
    try
      f = fullfile(tmpDir, sprintf('crash%i-header.txt', k));
      writeText(f, crashTexts{k});
      c.header = readdicomheader(f);
    catch err
      c.error = err.message;
    end
    a.crash{k} = c;
  end
catch err
  a.error = err.message;
end
closeNewFiles(openFiles);
ref.dicomHeader = a;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% B. a session in the temporary folder
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
standInDir = fullfile(tmpDir, 'standins');
writeStandIns(standInDir);
% mrErrorDlg's stand-in in a folder of its own, on the path from here to the end of section C
% (mrTools' own stops in the debugger when the verbose preference is 'No')
errorStandInDir = fullfile(tmpDir, 'errorstandin');
writeErrorStandIn(errorStandInDir);
addpath(errorStandInDir);
clear mrErrorDlg
global gFilemenu
gFilemenu = struct('dialogs', {{}}, 'messages', {{}}, 'answers', struct, 'names', {{}});
b = struct('error', '');
try
  sess = fullfile(tmpDir, 'session');
  mkdir(fullfile(sess, 'Raw', 'TSeries'));
  dims = [4 5 3];
  nFrames = 6;
  [X, Y, Z, T] = ndgrid(1:dims(1), 1:dims(2), 1:dims(3), 1:nFrames);
  data4 = 100 + X + 10*Y + 100*Z + 1000*T;
  xform = diag([2 2 3 1]);
  for s = 1:2
    data = single(s * data4);
    hdr = cbiCreateNiftiHeader(data);
    hdr = cbiSetNiftiQform(hdr, xform);
    hdr = cbiSetNiftiSform(hdr, xform);
    hdr.pixdim(5) = 1.5;
    hdr.xyzt_units = 10;
    cbiWriteNifti(fullfile(sess, 'Raw', 'TSeries', sprintf('run%02d.nii', s)), data, hdr, ...
                  'float32');
  end
  b.dims = dims;
  b.nFrames = nFrames;
  b.xform = xform;
  b.formula = '(scan s) s*(100 + x + 10*y + 100*z + 1000*t), x,y,z,t from 1; single';
  cd(sess);
  [sp, gp] = mrInit([], [], 'justGetParams=1', 'defaultParams=1');
  gp.junkFrames = [0 0];
  gp.nFrames = gp.totalFrames - gp.junkFrames;
  mrInit(sp, gp, 'makeReadme=0');
  clear global MLR
  global MLR
  addpath(standInDir);
  clear mrParamsDialog mrMsgBox refreshMLRDisplay
  v = newView;
  viewNum = viewGet(v, 'viewNum');
  raw = viewGet(v, 'groupNum', 'Raw');
  v = viewSet(v, 'curGroup', raw);
  b.raw = raw;

  % 1. Use current scan ---------------------------------------------------------------------
  u = struct('error', '');
  try
    frames = [0 3];
    u.cases = cell(1, 2);
    for k = 1:2
      w = viewGet(viewNum, 'view');
      w = viewSet(w, 'curScan', k);
      gFilemenu.answers = struct('frameNum', frames(k));
      gFilemenu.dialogs = {};
      gFilemenu.messages = {};
      % mrLoadRetGUI.m:739-752 useCurrentScanMenuItem_Callback
      tSeriesPathStr = viewGet(w, 'tSeriesPathStr', viewGet(w, 'curScan'));
      if mlrIsFile(tSeriesPathStr)
        w = loadAnat(viewGet(viewNum, 'view'), getLastDir(tSeriesPathStr), fileparts(tSeriesPathStr));
      end
      w = viewGet(viewNum, 'view');
      bn = viewGet(w, 'curBase');
      bb = viewGet(w, 'base', bn);
      c = struct('scan', k, 'frameNum', frames(k), 'fileName', getLastDir(tSeriesPathStr));
      c.dialogs = gFilemenu.dialogs;
      c.name = bb.name;
      c.dataClass = class(bb.data);
      c.data = double(bb.data);
      c.hdr = struct('dim', bb.hdr.dim, 'pixdim', bb.hdr.pixdim, 'qform44', bb.hdr.qform44, ...
                     'sform44', bb.hdr.sform44, 'qform_code', bb.hdr.qform_code, ...
                     'sform_code', bb.hdr.sform_code);
      c.fieldnames = fieldnames(bb);
      c.originalOrient = fieldOr(bb, 'originalOrient');
      c.xformFromOriginal = fieldOr(bb, 'xformFromOriginal');
      c.curCoords = fieldOr(bb, 'curCoords');
      c.rotate = fieldOr(bb, 'rotate');
      c.permutationMatrix = bb.permutationMatrix;
      c.type = fieldOr(bb, 'type');
      c.clip = fieldOr(bb, 'clip');
      c.range = fieldOr(bb, 'range');
      c.baseXform = viewGet(w, 'baseXform', bn);
      c.baseVoxelSize = viewGet(w, 'baseVoxelSize', bn);
      c.baseDims = viewGet(w, 'baseDims', bn);
      c.numBase = viewGet(w, 'numBase');
      u.cases{k} = c;
    end
  catch err
    u.error = err.message;
  end
  b.useCurrentScan = u;

  % 2. Dicom Info --------------------------------------------------------------------------------
  d = struct('error', '');
  try
    stanford = struct('RepetitionTime', 2000, 'EchoTime', 30, 'FlipAngle', 90, ...
                      'MRAcquisitionType', '2D', 'SliceThickness', 3, 'Width', uint16(64), ...
                      'AcquisitionTime', '120533.687500', ...
                      'PercentPhaseFieldOfView', 82.352941145833, 'Manufacturer', 'GE');
    d.stanford = stanford;
    nyu1 = ['0018 0050 2 [900] //    ACQ Slice Thickness//3' nl ...
            '0018 0080 4 [1014] //            ACQ Repetition Time//1500' nl ...
            '0018 0084 10 [1040] //       ACQ Imaging Frequency//63.6767339' nl ...
            '0018 1000 8 [1100] //       ACQ Device Serial Number//1234567' nl ...
            '0018 0023 2 [1200] //       ACQ MR Acquisition Type//2D' nl];
    nyu2 = strrep(nyu1, 'Time//1500', 'Time//1600');
    nyu3 = [nyu1 '0018 1314 2 [1300] //       ACQ Flip Angle//90' nl];
    d.nyuTexts = {nyu1, nyu2, nyu3};
    h = cell(1, 3);
    for k = 1:3
      f = fullfile(tmpDir, sprintf('nyu%i-header.txt', k));
      writeText(f, d.nyuTexts{k});
      h{k} = readdicomheader(f);
    end
    d.headers = h;
    w = viewGet(viewNum, 'view');
    tsDir = viewGet(w, 'tseriesDir', raw);
    d.cases = {};
    % a dicomInfo auxParam on scan 1 (Stanford's layout)
    viewSet(w, 'auxParam', 'dicomInfo', stanford, 1, raw);
    d.cases{end+1} = dicomCase('stanford', 1, raw, viewNum);
    % a header dump beside scan 2's time series (NYU's layout, one header)
    writeText(fullfile(tsDir, 'run02-header.txt'), nyu1);
    d.cases{end+1} = dicomCase('nyuOne', 2, raw, viewNum);
    % an average of the two scans whose auxParams hold header structs: two headers
    [~, ap] = averageTSeries(viewGet(viewNum, 'view'), [], 'justGetParams=1', 'defaultParams=1');
    averageTSeries(viewGet(viewNum, 'view'), ap);
    w = viewGet(viewNum, 'view');
    ave = viewGet(w, 'groupNum', 'Averages');
    d.averages = ave;
    d.averageOriginalFileName = viewGet(w, 'originalFileName', 1, ave);
    d.averageOriginalGroupName = viewGet(w, 'originalGroupName', 1, ave);
    % (before the auxParams: the originals' -- scan 1's Stanford struct, nothing for scan 2)
    d.cases{end+1} = dicomCase('averageBefore', 1, ave, viewNum);
    viewSet(viewGet(viewNum, 'view'), 'auxParam', 'dicomInfo', h{1}, 1, raw);
    viewSet(viewGet(viewNum, 'view'), 'auxParam', 'dicomInfo', h{2}, 2, raw);
    d.cases{end+1} = dicomCase('nyuAverage', 1, ave, viewNum);
    % headers that differ in their fields (the second lacks the first's Flip_Angle)
    viewSet(viewGet(viewNum, 'view'), 'auxParam', 'dicomInfo', h{3}, 1, raw);
    d.cases{end+1} = dicomCase('nyuMissingField', 1, ave, viewNum);
    % a dicomInfo struct with none of the fields shown
    viewSet(viewGet(viewNum, 'view'), 'auxParam', 'dicomInfo', struct('Manufacturer', 'GE'), 1, raw);
    d.cases{end+1} = dicomCase('stanfordEmpty', 1, raw, viewNum);
    % no dicom information: scan 2 without its header dump -- and without the dicomInfo auxParam
    % the nyuAverage case gave it, which viewGet dicom takes before any dump (viewGet.m:897-911;
    % until 2026-11-30 this script left it, and 'none' and 'nyuBlank3D' both got that header)
    viewSet(viewGet(viewNum, 'view'), 'auxParam', 'dicomInfo', [], 2, raw);
    d.clearedScan2 = 1;
    delete(fullfile(tsDir, 'run02-header.txt'));
    d.cases{end+1} = dicomCase('none', 2, raw, viewNum);
    % a header dump whose MR Acquisition Type line has the blank before '//' that AFNI's
    % dicom_hdr writes: readdicomheader names it MR_Acquisition_Type_, which viewGet 3d asks for
    d.blankText = strrep(nyu1, 'ACQ MR Acquisition Type//2D', 'ACQ MR Acquisition Type //3D');
    writeText(fullfile(tsDir, 'run02-header.txt'), d.blankText);
    d.cases{end+1} = dicomCase('nyuBlank3D', 2, raw, viewNum);
    delete(fullfile(tsDir, 'run02-header.txt'));
  catch err
    d.error = err.message;
  end
  b.dicomInfo = d;

  % 3. Import ROI --------------------------------------------------------------------------------
  r = struct('error', '');
  try
    w = viewGet(viewNum, 'view');
    S = [0 -2 0 30; 2 0 0 -20; 0 0 3 5; 0 0 0 1];
    base = struct('name', 'impBase', 'data', zeros(10, 12, 8), 'permutationMatrix', eye(3));
    base.hdr = cbiCreateNiftiHeader(base.data);
    base.hdr = cbiSetNiftiSform(base.hdr, S);
    base.hdr.sform_code = 1;
    base.hdr.pixdim(2:4) = [2 2 3];
    w = viewSet(w, 'newBase', base);
    r.sform = S;
    r.baseXform = viewGet(w, 'baseXform');
    r.baseVoxelSize = viewGet(w, 'baseVoxelSize');
    r.baseDims = viewGet(w, 'baseDims');
    roiDir = fullfile(tmpDir, 'oldROIs');
    mkdir(roiDir);
    old = [3 4 5; 7 8 9; 1 2 2];
    r.oldCoords = old;
    files = {};
    ROI = struct('name', 'ipROI', 'viewType', 'Inplane', 'color', 'b', 'coords', old);
    files{end+1} = fullfile(roiDir, 'inplane.mat');
    save(files{end}, 'ROI');
    ROI = struct('name', 'grayROI', 'viewType', 'Gray', 'color', [1 0 0], 'coords', old);
    files{end+1} = fullfile(roiDir, 'gray.mat');
    save(files{end}, 'ROI');
    ROI = struct('name', 'nvROI', 'color', 'g', 'coords', old);
    files{end+1} = fullfile(roiDir, 'noview.mat');
    save(files{end}, 'ROI');
    x = 1;
    files{end+1} = fullfile(roiDir, 'other.mat');
    save(files{end}, 'x');
    r.fileNames = cellfun(@getLastDir, files, 'UniformOutput', false);
    w = viewSet(w, 'prevROIcoords', ones(4, 1));
    gFilemenu.messages = {};
    r.printed = evalc('importROI(w, files)');
    w = viewGet(viewNum, 'view');
    r.messages = gFilemenu.messages;
    r.roiNames = viewGet(w, 'roiNames');
    r.currentROI = viewGet(w, 'currentROI');
    r.prevROIcoordsEmpty = isempty(viewGet(w, 'prevROIcoords'));
    r.importROIPathIsFolder = strcmp(mrGetPref('importROIPath'), roiDir);
    r.rois = {};
    for n = 1:viewGet(w, 'numberofROIs')
      x = viewGet(w, 'roi', n);
      x.date = '';
      r.rois{end+1} = x;
    end
    % an ROI whose name is taken: newROI's dialog gives it another, importROI selects by the old
    dup = struct('name', 'dup', 'coords', [1; 1; 1; 1], 'xform', eye(4), 'voxelSize', [1 1 1], ...
                 'color', 'r');
    w = viewSet(viewGet(viewNum, 'view'), 'newROI', dup);
    dup.name = 'other';
    w = viewSet(w, 'newROI', dup);
    ROI = struct('name', 'dup', 'viewType', 'Inplane', 'color', 'y', 'coords', [1; 2; 3]);
    dupFile = fullfile(roiDir, 'dup.mat');
    save(dupFile, 'ROI');
    gFilemenu.names = {'dup2'};
    importROI(viewGet(viewNum, 'view'), {dupFile});
    w = viewGet(viewNum, 'view');
    r.dupRoiNames = viewGet(w, 'roiNames');
    r.dupCurrentROI = viewGet(w, 'currentROI');
    % an ROI whose viewType is []: isfield is true and ~strcmp([],'Inplane') too -- the Gray
    % conversion (importROI.m:51)
    ROI = struct('name', 'evROI', 'viewType', [], 'color', 'c', 'coords', old);
    evFile = fullfile(roiDir, 'emptyview.mat');
    save(evFile, 'ROI');
    importROI(viewGet(viewNum, 'view'), {evFile});
    w = viewGet(viewNum, 'view');
    x = viewGet(w, 'roi', viewGet(w, 'roiNum', 'evROI'));
    r.emptyViewCoords = x.coords;
    % a view without a base: an Inplane ROI gets an empty xform, a Gray one fails
    nb = struct('inplaneError', '', 'grayError', '');
    w2 = newView;
    viewNum2 = viewGet(w2, 'viewNum');
    try
      importROI(w2, {files{1}});
      w2 = viewGet(viewNum2, 'view');
      x = viewGet(w2, 'roi', viewGet(w2, 'numberofROIs'));
      nb.inplaneXform = x.xform;
      nb.inplaneVoxelSize = x.voxelSize;
      nb.inplaneCoords = x.coords;
    catch err
      nb.inplaneError = err.message;
    end
    try
      importROI(viewGet(viewNum2, 'view'), {files{2}});
    catch err
      nb.grayError = err.message;
    end
    deleteView(viewGet(viewNum2, 'view'));
    r.noBase = nb;
  catch err
    r.error = err.message;
  end
  b.importROI = r;

  % 4. Copy sform / Paste sform -------------------------------------------------------------
  p = struct('error', '');
  try
    A = [-0.9 0 0 90; 0 0.9 0 -120; 0 0 0.9 -60; 0 0 0 1];
    th = 20 * pi / 180;
    O = [cos(th) -sin(th) 0 0; sin(th) cos(th) 0 0; 0 0 1 0; 0 0 0 1] * diag([2 2 3 1]);
    O(1:3, 4) = [10; -5; 7];
    B = eye(4);
    B(1:3, 4) = [1; 2; 3];
    p.A = A;
    p.O = O;
    p.B = B;
    w = viewGet(viewNum, 'view');
    w = viewSet(w, 'newBase', sformBase('sfA', A, 1));
    w = viewSet(w, 'newBase', sformBase('sfO', O, 1));
    w = viewSet(w, 'newBase', sformBase('sfB', B, 1));
    w = viewSet(w, 'newBase', sformBase('sfC', zeros(4), 0));
    nA = viewGet(w, 'baseNum', 'sfA');
    nO = viewGet(w, 'baseNum', 'sfO');
    nB = viewGet(w, 'baseNum', 'sfB');
    nC = viewGet(w, 'baseNum', 'sfC');
    p.baseNums = [nA nO nB nC];
    p.cases = {};
    p.cases{end+1} = pasteCase('flip', nA, nB, viewNum);
    p.cases{end+1} = pasteCase('oblique', nO, nB, viewNum);
    p.cases{end+1} = pasteCase('codeZero', nA, nC, viewNum);
    p.bad = {};
    MLR.clipboard = viewGet(viewGet(viewNum, 'view'), 'baseAnatomy');   % Copy Base Anatomy's
    p.bad{end+1} = pasteOnly('base', nB, viewNum);
    MLR.clipboard = [];
    p.bad{end+1} = pasteOnly('empty', nB, viewNum);
    MLR = rmfield(MLR, 'clipboard');
    p.bad{end+1} = pasteOnly('never set', nB, viewNum);
  catch err
    p.error = err.message;
  end
  b.sform = p;

  % 5. the Transforms dialogs' viewSet lines -------------------------------------------------
  t = struct('error', '');
  try
    th = 20 * pi / 180;
    T = [cos(th) -sin(th) 0 0; sin(th) cos(th) 0 0; 0 0 1 0; 0 0 0 1] * diag([1.5 1.5 1.5 1]);
    T(1:3, 4) = [-3; 4; -5];
    S1 = [0 -2 0 30; 2 0 0 -20; 0 0 -3 5; 0 0 0 1];     % (QR's diagonal: [-2 2 -3])
    M = [0.5 0 0 1; 0 0.5 0 2; 0 0 0.5 3; 0 0 0 1];
    T2 = [-1 0 0 40; 0 1 0 -10; 0 0 1 3; 0 0 0 1];
    N = [0.25 0 0 2; 0 0.5 0 1; 0 0 1 0; 0 0 0 1];
    t.T = T;
    t.S1 = S1;
    t.M = M;
    t.T2 = T2;
    t.N = N;
    w = viewGet(viewNum, 'view');
    w = viewSet(w, 'newBase', transformBase('tfBase', T, 1, T, [1.5 1.5 1.5]));
    w = viewSet(w, 'newBase', sformBase('tfZero', eye(4), 0));
    nT = viewGet(w, 'baseNum', 'tfBase');
    nZ = viewGet(w, 'baseNum', 'tfZero');
    t.baseNums = [nT nZ];
    t.cases = {};
    t.cases{end+1} = transformCase('scanSform', 'scanSform', viewNum, 1, raw, nT, S1, 1);
    t.cases{end+1} = transformCase('scanSformZero', 'scanSform', viewNum, 2, raw, nT, S1, 0);
    t.cases{end+1} = transformCase('scan2base', 'scan2base', viewNum, 1, raw, nT, M, []);
    t.cases{end+1} = transformCase('baseSformZero', 'baseSform', viewNum, 1, raw, nZ, eye(4), 0);
    t.cases{end+1} = transformCase('baseSformOne', 'baseSform', viewNum, 1, raw, nZ, T2, 1);
    t.cases{end+1} = transformCase('base2scan', 'base2scan', viewNum, 1, raw, nT, N, []);
  catch err
    t.error = err.message;
  end
  b.transforms = t;
  deleteView(viewGet(viewNum, 'view'));
catch err
  b.error = err.message;
end
removeStandIns(standInDir);
cd(origDir);
closeNewFiles(openFiles);
ref.session = b;
clear global MLR
global MLR

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% C. mlrExportOFF
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
x = struct('error', '');
try
  VTCS = [1 2 3; 256 0.5 -1; 10.25 20 30; 1 2 3];
  TRIS = [1 2 3; 1 3 4];
  off = struct('vtcs', VTCS, 'tris', TRIS);
  grey = [0; 0.5; 1; 0.25];
  rgb = [0 0.5 1; 1 0 0; 0.1 0.2 0.3; 1/3 2/3 1];
  x.vtcs = VTCS;
  x.tris = TRIS;
  x.grey = grey;
  x.rgb = rgb;
  outDir = fullfile(tmpDir, 'export');
  mkdir(outDir);
  x.vffValues = [0.5 -0.5 0.25 1];
  saveVFF(fullfile(outDir, 'curv.vff'), x.vffValues);
  specs = {{'none.obj', []}, {'grey.obj', grey}, {'rgb.obj', rgb}, ...
           {'image.obj', reshape(rgb, 4, 1, 3)}, {'vff.obj', fullfile(outDir, 'curv.vff')}, ...
           {'noext', rgb}, {'tri.stl', rgb}, {'upper.STL', []}, {'unknown.ply', rgb}, ...
           {'wrongsize.obj', ones(3, 3)}, {'twocols.obj', ones(4, 2)}, ...
           {'missingvff.obj', fullfile(outDir, 'none.vff')}};
  x.files = cell(1, numel(specs));
  for k = 1:numel(specs)
    x.files{k} = exportCase(outDir, specs{k}{1}, off, specs{k}{2});
  end
  % a normal with a negative zero: cross([1 0 0],[-1 1 0]) is [0 -0 1]
  off2 = struct('vtcs', [0 0 0; 1 0 0; 0 1 0], 'tris', [1 2 3]);
  x.off2 = off2;
  x.negzero = exportCase(outDir, 'negzero.stl', off2, []);
  x.negzeroSprintf = sprintf('%f', -0);
  % viewGet baseSurface of a surface base, exported with given colours
  s = struct('error', '');
  try
    cd(tmpDir);
    [wm, tris] = octahedron(2);
    gm = octahedron(3);
    nv = size(wm, 1);
    cm = struct('path', '/nonexistent', 'innerSurfaceFileName', 'in.off', ...
                'innerCoordsFileName', 'in.off', 'outerSurfaceFileName', 'out.off', ...
                'outerCoordsFileName', 'out.off', 'curvFileName', 'c.vff', 'anatFileName', 'a.hdr', ...
                'innerCoords', reshape(wm, 1, nv, 1, 3), 'outerCoords', reshape(gm, 1, nv, 1, 3), ...
                'innerVtcs', wm, 'outerVtcs', gm, 'tris', tris, ...
                'coords', reshape(wm, 1, nv, 1, 3), 'dims', [10 12 8]);
    sb = struct('name', 'surf', 'data', linspace(-1, 1, nv), 'permutationMatrix', eye(3), ...
                'coordMap', cm, 'type', 2);
    sb.hdr = cbiCreateNiftiHeader(zeros(10, 12, 8));
    s.wm = wm;
    s.gm = gm;
    s.tris = tris;
    if isempty(MLR) || ~isfield(MLR, 'session')
      % a view needs a session: the export section's own, made in the temporary folder
      mkdir(fullfile(tmpDir, 'surfsession', 'Raw', 'TSeries'));
      data = single(reshape(1:4*5*3*6, 4, 5, 3, 6));
      hdr = cbiCreateNiftiHeader(data);
      cbiWriteNifti(fullfile(tmpDir, 'surfsession', 'Raw', 'TSeries', 'run01.nii'), data, hdr, ...
                    'float32');
      cd(fullfile(tmpDir, 'surfsession'));
      [sp, gp] = mrInit([], [], 'justGetParams=1', 'defaultParams=1');
      mrInit(sp, gp, 'makeReadme=0');
      clear global MLR
      global MLR
    end
    w = newView;
    w = viewSet(w, 'newBase', sb);
    nS = viewGet(w, 'baseNum', 'surf');
    s.corticalDepth = viewGet(w, 'corticalDepth', nS);
    surf = viewGet(w, 'baseSurface', nS);
    s.vtcs = surf.vtcs;
    s.surfTris = surf.tris;
    surf25 = viewGet(w, 'baseSurface', nS, 0.25);
    s.vtcs25 = surf25.vtcs;
    colors = [linspace(0, 1, nv)' linspace(1, 0, nv)' 0.5 * ones(nv, 1)];
    s.colors = colors;
    s.export = exportCase(outDir, 'surfbase.obj', surf, colors);
    deleteView(w);
  catch err
    s.error = err.message;
  end
  cd(origDir);
  x.baseSurface = s;
catch err
  x.error = err.message;
end
closeNewFiles(openFiles);
ref.export = x;
removeStandIns(errorStandInDir);
clear global MLR
clear global gFilemenu

outName = fullfile(thisDir, 'reference_filemenu.mat');
% plain save (v7): mrpytools cannot read HDF5/-v7.3 files
save(outName, 'ref', '-v7');
disp(sprintf('(filemenu_check) wrote %s', outName));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function c = dicomCase(label, scan, group, viewNum)
% viewGet's dicom getters, then dicomInfo with the stand-in recording its dialog
global gFilemenu
c = struct('label', label, 'scan', scan, 'group', group, 'error', '', 'printed', '', ...
           'called', 0, 'title', '', 'paramsInfo', {{}}, 'dicomNameFiles', {{}});
try
  w = viewGet(viewNum, 'view');
  c.dicom = viewGet(w, 'dicom', scan, group);
  c.dicomNameFiles = cellfun(@getLastDir, viewGet(w, 'dicomName', scan, group), ...
                             'UniformOutput', false);
  c.tr = viewGet(w, 'tr', scan, group);
  c.is3d = viewGet(w, '3d', scan, group);
  gFilemenu.dialogs = {};
  c.printed = evalc('dicomInfo(scan, group)');
  if ~isempty(gFilemenu.dialogs)
    c.called = 1;
    c.title = gFilemenu.dialogs{end}.title;
    c.paramsInfo = gFilemenu.dialogs{end}.paramsInfo;
  end
catch err
  c.error = err.message;
end

function c = pasteCase(label, from, to, viewNum)
% Copy sform on base 'from', Paste sform on base 'to'
global MLR
c = struct('label', label, 'from', from, 'to', to, 'error', '', 'printed', '');
try
  % GLM_v2Plugin.m:579-585 copyBaseSformCallBack
  thisView = viewSet(viewGet(viewNum, 'view'), 'curBase', from);
  MLR.clipboard = viewGet(thisView, 'baseSform');
  c.clipboard = MLR.clipboard;
  viewSet(viewGet(viewNum, 'view'), 'curBase', to);
  c.before = baseRecord(viewNum, to);
  c.printed = evalc('pasteSform(viewNum)');
  c.after = baseRecord(viewNum, to);
catch err
  c.error = err.message;
end

function c = pasteOnly(label, to, viewNum)
% Paste sform with the clipboard as it is
c = struct('label', label, 'to', to, 'error', '');
try
  viewSet(viewGet(viewNum, 'view'), 'curBase', to);
  pasteSform(viewNum);
  c.after = baseRecord(viewNum, to);
catch err
  c.error = err.message;
end

function pasteSform(viewNum)
% the lines of GLM_v2Plugin.m:589-600 pasteBaseSformCallBack
global MLR
thisView = viewGet(viewNum, 'view');
if all(size(MLR.clipboard) == 4)
  viewSet(thisView, 'baseSform', MLR.clipboard);
else
  mrErrorDlg('(paste base sform) Cannot paste. Clipboard does not contain a valid transformation matrix. Use Edit -> Base Anatomy -> Transforms -> Copy sform.')
end
refreshMLRDisplay(viewNum);

function r = baseRecord(viewNum, n)
% what Paste sform may change
w = viewGet(viewNum, 'view');
hdr = w.baseVolumes(n).hdr;
r = struct('sform44', hdr.sform44, 'srow_x', hdr.srow_x, 'srow_y', hdr.srow_y, ...
           'srow_z', hdr.srow_z, 'sform_code', hdr.sform_code, 'qform44', hdr.qform44, ...
           'qform_code', hdr.qform_code, 'pixdim', hdr.pixdim);
r.baseXform = viewGet(w, 'baseXform', n);
r.baseVoxelSize = viewGet(w, 'baseVoxelSize', n);
r.baseSform = viewGet(w, 'baseSform', n);
r.baseSformCode = viewGet(w, 'baseSformCode', n);

function base = sformBase(name, S, code)
% a 3 x 4 x 5 base whose qform is diag([2 2 2 1]) and sform S with sform_code code
base = struct('name', name, 'data', reshape(1:60, 3, 4, 5), 'permutationMatrix', eye(3));
base.hdr = cbiCreateNiftiHeader(base.data);
base.hdr = cbiSetNiftiQform(base.hdr, diag([2 2 2 1]));
base.hdr = cbiSetNiftiSform(base.hdr, S);
base.hdr.sform_code = code;
base.hdr.pixdim(2:4) = [2 2 2];

function base = transformBase(name, S, code, Q, pix)
% a 3 x 4 x 5 base with qform Q, sform S, sform_code code and voxel size pix
base = struct('name', name, 'data', reshape(1:60, 3, 4, 5), 'permutationMatrix', eye(3));
base.hdr = cbiCreateNiftiHeader(base.data);
base.hdr = cbiSetNiftiQform(base.hdr, Q);
base.hdr = cbiSetNiftiSform(base.hdr, S);
base.hdr.sform_code = code;
base.hdr.pixdim(2:4) = pix;

function c = transformCase(label, kind, viewNum, scan, group, base, M, code)
% one Transforms dialog answered Yes: the scan's and the base's headers before and after its lines
c = struct('label', label, 'kind', kind, 'scan', scan, 'group', group, 'base', base, 'M', M, ...
           'code', code, 'error', '', 'printed', '');
try
  w = viewGet(viewNum, 'view');
  w = viewSet(w, 'curGroup', group);
  w = viewSet(w, 'curScan', scan);
  w = viewSet(w, 'curBase', base);
  c.scanBefore = scanRecord(viewNum, scan, group);
  c.baseBefore = baseRecord(viewNum, base);
  c.base2scanBefore = viewGet(w, 'base2scan');
  c.printed = evalc('transformLines(kind, viewNum, M, code)');
  c.scanAfter = scanRecord(viewNum, scan, group);
  c.baseAfter = baseRecord(viewNum, base);
  c.base2scan = viewGet(viewGet(viewNum, 'view'), 'base2scan');
catch err
  c.error = err.message;
end

function transformLines(kind, viewNum, M, code)
% what mrLoadRetGUI.m's Transforms dialogs run when their question is answered Yes, without
% saveSession (the session is the script's) and the cache and refresh lines (no window)
v = viewGet(viewNum, 'view');
switch kind
  case 'scanSform'                       % sformScanMenuItem_Callback, :1189-1190
    v = viewSet(v, 'scanSform', M);
    v = viewSet(v, 'sformCode', code);
  case 'scan2base'                       % scan2BaseMenuItem_Callback, :1215
    v = viewSet(v, 'scan2base', M);
  case 'baseSform'                       % baseSformMenuItem_Callback, :1652-1653
    v = viewSet(v, 'baseSform', M);
    v = viewSet(v, 'baseSformCode', code);
  case 'base2scan'                       % base2scanMenuItem_Callback, :1682
    v = viewSet(v, 'base2scan', M);
end

function r = scanRecord(viewNum, s, g)
% what the scan Transforms dialogs may change
global MLR
w = viewGet(viewNum, 'view');
hdr = MLR.groups(g).scanParams(s).niftiHdr;
r = struct('sform44', hdr.sform44, 'sform_code', hdr.sform_code, 'qform44', hdr.qform44, ...
           'pixdim', hdr.pixdim);
r.voxelSize = MLR.groups(g).scanParams(s).voxelSize;
r.scanSform = viewGet(w, 'scanSform', s, g);
r.sformCode = viewGet(w, 'sformCode', s, g);
r.scanVoxelSize = viewGet(w, 'scanVoxelSize', s, g);
r.scan2mag = viewGet(w, 'scan2mag', s, g);

function c = exportCase(outDir, name, off, colors)
% mlrExportOFF, then what it wrote
c = struct('name', name, 'colorsIsFile', ischar(colors), 'error', '', 'printed', '', ...
           'exists', 0, 'bytes', -1, 'text', '', 'written', '', 'leaked', 0);
before = openFileIds;
try
  f = fullfile(outDir, name);
  c.printed = evalc('mlrExportOFF(f, off, colors)');
catch err
  c.error = err.message;
end
leaked = setdiff(openFileIds, before);
for i = 1:numel(leaked)
  fclose(leaked(i));
end
c.leaked = numel(leaked);
written = fullfile(outDir, name);
if isempty(getext(name))
  written = setext(written, 'obj');
end
c.written = getLastDir(written);
if isfile(written)
  c.exists = 1;
  info = dir(written);
  c.bytes = info.bytes;
  c.text = fileread(written);
end

function [vtcs, tris] = octahedron(radius)
% the vertices of an octahedron about (5, 6, 4) -- +x, -x, +y, -y, +z, -z -- and its triangles
centre = [5 6 4];
e = eye(3);
vtcs = [centre + radius*e(1, :); centre - radius*e(1, :); centre + radius*e(2, :); ...
        centre - radius*e(2, :); centre + radius*e(3, :); centre - radius*e(3, :)];
tris = zeros(8, 3);
k = 0;
for ix = 1:2
  for iy = 3:4
    for iz = 5:6
      k = k + 1;
      tris(k, :) = [ix iy iz];
    end
  end
end

function v = fieldOr(s, name)
v = [];
if isfield(s, name)
  v = s.(name);
end

function writeText(f, text)
fid = fopen(f, 'w');
fwrite(fid, uint8(text), 'uint8');
fclose(fid);

function writeLines(f, lines)
fid = fopen(f, 'w');
fprintf(fid, '%s\n', lines{:});
fclose(fid);

function writeStandIns(d)
% stand-ins for section B's dialogs and for refreshMLRDisplay and mrErrorDlg
mkdir(d);
writeLines(fullfile(d, 'mrParamsDialog.m'), {
  'function [params, params2] = mrParamsDialog(paramsInfo, titleString, varargin)'
  '% filemenu_check''s stand-in: records the dialog; newROI''s name dialog gets the next name of'
  '% gFilemenu.names, Dicom parameters nothing, any other dialog its defaults with'
  '% gFilemenu.answers'
  'global gFilemenu'
  'params2 = [];'
  'if nargin < 2, titleString = ''''; end'
  'gFilemenu.dialogs{end+1} = struct(''title'', titleString, ''paramsInfo'', {paramsInfo});'
  'if strcmp(titleString, ''Non unique ROI name, please change'')'
  '  if isempty(gFilemenu.names), params = []; return, end'
  '  params = struct(''roiName'', gFilemenu.names{1}, ''replace'', 0);'
  '  gFilemenu.names(1) = [];'
  '  return'
  'end'
  'if strcmp(titleString, ''Dicom parameters'') || isempty(paramsInfo)'
  '  params = [];'
  '  return'
  'end'
  'params = mrParamsDefault(paramsInfo);'
  'f = fieldnames(gFilemenu.answers);'
  'for i = 1:length(f)'
  '  params.(f{i}) = gFilemenu.answers.(f{i});'
  'end'});
writeLines(fullfile(d, 'mrMsgBox.m'), {
  'function h = mrMsgBox(msgstr, modal)'
  '% filemenu_check''s stand-in: records the message'
  'global gFilemenu'
  'gFilemenu.messages{end+1} = msgstr;'
  'h = [];'});
writeLines(fullfile(d, 'refreshMLRDisplay.m'), {
  'function [img, base, roi, overlays, altBase] = refreshMLRDisplay(viewNum)'
  '% filemenu_check''s stand-in: the views have no window to draw in'
  'img = []; base = []; roi = []; overlays = []; altBase = [];'});

function writeErrorStandIn(d)
% mrErrorDlg's stand-in, in a folder of its own (on the path from section B to the end of C)
mkdir(d);
writeLines(fullfile(d, 'mrErrorDlg.m'), {
  'function mrErrorDlg(errstr)'
  '% filemenu_check''s stand-in: an error the case''s try/catch records (mrTools'' own stops in'
  '% the debugger when the verbose preference is ''No'')'
  'error(''filemenu_check:mrErrorDlg'', ''%s'', errstr);'});

function removeStandIns(d)
if ~isempty(strfind(path, d))
  rmpath(d);
end
clear mrParamsDialog mrMsgBox refreshMLRDisplay mrErrorDlg

function closeNewFiles(before)
% files MATLAB functions left open (readdicomheader and mlrExportOFF when they fail)
leaked = setdiff(openFileIds, before);
for i = 1:numel(leaked)
  fclose(leaked(i));
end

function b = readBytes(f)
fid = fopen(f, 'r');
b = fread(fid, inf, 'uint8=>uint8');
fclose(fid);

function b = readBytesIfFile(f)
% the bytes of a file, or [] if there is none
b = [];
if isfile(f)
  b = readBytes(f);
end

function restorePrefs(prefsFile, prefsExisted, prefsBytes)
% ~/.mrDefaults.mat as it was before the script (importROI saves importROIPath): the bytes it had,
% or no file when there was none before -- one the check made is deleted
if ~prefsExisted
  if isfile(prefsFile)
    delete(prefsFile);
    disp(sprintf('(filemenu_check) Deleted %s, which mrTools made during the check', prefsFile));
  end
  return
end
if ~isequal(readBytesIfFile(prefsFile), prefsBytes)
  fid = fopen(prefsFile, 'w');
  if fid == -1
    warning('(filemenu_check) Could not restore %s', prefsFile);
    return
  end
  fwrite(fid, prefsBytes, 'uint8');
  fclose(fid);
  disp(sprintf('(filemenu_check) Restored %s as it was before', prefsFile));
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

function cleanUp(origDir, tmpDir, oldFigs, prefsFile, prefsExisted, prefsBytes, openFiles)
cd(origDir);
removeStandIns(fullfile(tmpDir, 'standins'));
removeStandIns(fullfile(tmpDir, 'errorstandin'));
closeNewFiles(openFiles);
closeNewFigures(oldFigs);
restorePrefs(prefsFile, prefsExisted, prefsBytes);
% the preferences in memory (the global mrDEFAULTS, which the next mrSetPref writes back whole)
% hold importROIPath: cleared, the next mrGetPref reads the restored file
clear global mrDEFAULTS
clear global gFilemenu
clear global MLR
if exist(tmpDir, 'dir')
  rmdir(tmpDir, 's');
end

function ids = openFileIds
% the identifiers of the files open now: openedFiles (since R2024a; R2025a removed fopen('all'),
% which errors there -- his run of 2026-11-30), fopen('all') before it
if exist('openedFiles') > 0 %#ok<EXIST>
  ids = openedFiles;
else
  ids = fopen('all');
end
