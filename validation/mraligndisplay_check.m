function mraligndisplay_check
% mraligndisplay_check.m
%
%   usage: mraligndisplay_check
%  purpose: MATLAB side of the validation of mrAlign's image, its Talairach tool and its Check
%           Alignment windows (mrTools/mrAlign: refreshAlignDisplay.m, talairach.m,
%           checkAlignmentGUI.m/.fig, mrAlignGUI.m's setTalXform_Callback), ported on 2026-11-30
%           (align/display.py, align/talairach.py, align/checkfig.py; docs/differences.md,
%           'mrAlign: the image, the Talairach tool, Check Alignment'). Writes
%           <this folder>/reference_mraligndisplay.mat for tests/test_align_display_reference.py:
%           A. refreshAlignDisplay(handles) on mrAlign's own window (mrAlign) with ALIGN and the
%              controls set for 17 cases on volumes the script makes: the three orientations,
%              alpha 1 / 0.7 / 0.5 / 0.3, Overlay off, Transpose, Flip, rotated and scaled
%              xforms, an xform that puts the inplanes outside the slice (NaN), no inplanes, a
%              constant clip, the xform of two equal oblique sforms (the 1e-7 rounding), single
%              precision, the first and last slices with the volume as inplanes, a NaN inplane
%              voxel (on and between the grid) -- the image it returns;
%           B. talairach(filename) on a volume written into a temporary folder, driven by a
%              timer, one step per tick, through the dialog's own callbacks (mrParamsDialog(k,1,1)
%              after setting a field, mrParamsDialog(k,1,1,incdec) for an arrow) and clicks (the
%              axes' CurrentPoint set -- or the figure's -- then talairach('mouseDown',1)): after
%              each step gTalairach's state, the three views' CData, titles, labels, ticks,
%              aspect ratios and pointers, the dialog's values, the current figure and the figures
%              a uiwait waits on (their WaitStatus); the talinfo returned. Runs: a long one ended
%              with OK, Cancel, a view's window closed then the dialog, a talinfo with points and
%              a turned vol2view, a click outside the image then an edit (an error in MATLAB), the
%              dialog's close button (its CloseRequestFcn, the dialog made the current figure as
%              a click on it makes it) then Cancel, a 4-D volume (frame 2 chosen in its first
%              dialog);
%           C. setTalXform_Callback on mrAlign's window: from scratch, from a base's talInfo,
%              from its vol2tal (expected to fail: the points are columns), on a path with a
%              blank (expected to fail: eval('save ...')), and Cancel -- the base .mat it saves
%              (into the temporary folder) and exportTal2Session's Enable;
%           D. checkAlignmentGUI(vol1, vol2, vol3, correction) for corrections 0, 1, 2 on 5
%              slices (SliderStep [1/4 10/4]: whether R2025b takes a step above 1 is recorded),
%              on 12 slices (a step below 1: the images are compared whatever the 5-slice cases
%              do), and on 12 slices whose first slice is constant in each volume (imagesc's
%              automatic colour limits for constant data): the figure's name, size, colour,
%              controls (tag, style, string, position, callback), axes, images, colour limits,
%              colormap and slider, then the images after the slider moved to 3.4 (OK pressed
%              through uiresume, which is all okButton_Callback does);
%           E. setTalXform_Callback's vol2tal <-> points arithmetic on fixed numbers;
%           F. MATLAB's default ticks of image(...) with 'axis square' in a 560 x 420 figure.
%           mrErrorDlg is replaced by a stand-in that raises (in a temporary folder on the path).
%           Every part and case is in try/catch (getReport: message and stack); nothing is
%           written outside the temporary folder; ~/.mrDefaults.mat (figure positions) is put
%           back as it was (deleted if the check made it), the path restored, the figures
%           closed, the globals cleared. Run it with mrLoadRet and mrAlign not running; it takes
%           about a minute -- do not touch the windows it opens.
%
%   example:
%     addpath(genpath('~/proj/mrTools')); addpath ~/proj/mrPyTools/validation
%     mraligndisplay_check

global MLR
global ALIGN
global gTalairach
global gParams
global gTalCheck
global gCheckFig

thisDir = fileparts(mfilename('fullpath'));
outName = fullfile(thisDir, 'reference_mraligndisplay.mat');
ref = struct;
ref.meta = referenceMeta(mfilename, {});
if ~isempty(MLR) && isfield(MLR, 'views') && any(~cellfun(@isempty, MLR.views))
  error('(mraligndisplay_check) Please quit mrLoadRet first (mrQuit), then run it again.');
end
if ~isempty(findMrAlign) || ~isempty(findall(0, 'Type', 'figure', 'Tag', 'checkAlignmentFigure'))
  error('(mraligndisplay_check) Please close mrAlign (and its Check Alignment window) first.');
end
origDir = pwd;
origPath = path;
oldFigs = findall(0, 'Type', 'figure');
prefsFile = mrDefaultsFilename;
prefsExisted = isfile(prefsFile);
prefsBytes = readBytesIfFile(prefsFile);
tmpDir = tempname;
mkdir(tmpDir);
standIns = fullfile(tmpDir, 'standins');
writeStandIns(standIns);
addpath(standIns);
cleanupObj = onCleanup(@() cleanUp(origDir, origPath, tmpDir, oldFigs, prefsFile, ...
                                   prefsExisted, prefsBytes));
ref.matlabVersion = version;
ref.date = datestr(now);

% the volumes (integers: written as float32 exactly)
rng(7, 'twister');
vol = round(500 + 150 * randn(20, 24, 16));
vol(5, 6, 7) = nan;
inp = round(300 + 80 * randn(18, 22, 8));
inpNan = inp;
inpNan(9, 11, 4) = nan;
rng(11, 'twister');
tv = round(100 * rand(24, 28, 20));
talQform = [1 0 0 -12; 0 1 0 -14; 0 0 1 -10; 0 0 0 1];
vol2talCase = [1.1 0 0 -13; 0 1.05 0.02 -15; 0 -0.03 0.98 -9.5; 0 0 0 1];

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% A. refreshAlignDisplay
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
a = struct('error', '');
a.volume = vol;
a.volumeSingle = single(vol) + 0.37;
a.inplanes = inp;
a.inplanesNan = inpNan;
a.volumeClip = [250 800];
a.inplanesClip = [150 450];
a.cases = {};
try
  [fig, handles] = mrAlignHandles;
  a.baseCmap = ALIGN.baseCmap;
  a.overlayCmap = ALIGN.overlayCmap;
  a.figureName = get(fig, 'Name');
  cases = displayCases;
  for k = 1:length(cases)
    c = cases{k};
    c.error = '';
    try
      setAlignCase(handles, a, c);
      c.img = refreshAlignDisplay(handles);
    catch err
      c.error = getReport(err, 'extended', 'hyperlinks', 'off');
    end
    a.cases{end+1} = c;
  end
catch err
  a.error = getReport(err, 'extended', 'hyperlinks', 'off');
end
ref.display = a;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% B. talairach
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
b = struct('error', '');
b.volume = tv;
b.qform = talQform;
b.runs = {};
try
  talDir = fullfile(tmpDir, 'tal');
  mkdir(talDir);
  b.filename = fullfile(talDir, 'talvol.nii');
  writeVolume(b.filename, tv, talQform);
  steps = {
    {'click', 1, 10.3, 6.6}
    {'edit', 'setPoint', 'AC'}
    {'step', 'currentY', -1}
    {'step', 'currentY', -1}
    {'step', 'currentY', -1}
    {'edit', 'setPoint', 'PC'}
    {'edit', 'currentZ', 17}
    {'edit', 'setPoint', 'SAC'}
    {'click', 3, 4.6, 20.2}
    {'edit', 'setPoint', 'LAC'}
    {'edit', 'displayPlane', 'AC-PC-SAC axial plane'}
    {'edit', 'displayPlane', 'AC-PC-SAC coronal plane'}
    {'edit', 'displayPlane', 'AC-PC-SAC sagittal plane'}
    {'edit', 'displayPlane', 'AC-PC-SAC axis'}
    {'edit', 'displayPlane', 'None'}
    {'edit', 'showPoint', 'PC'}
    {'edit', 'straighten', 'AC-PC'}
    {'click', 2, 12.4, 9.5}
    {'edit', 'straighten', 'AC-PC-SAC'}
    {'edit', 'straighten', 'AC-SAC'}
    {'edit', 'displayPoints', 0}
    {'edit', 'displayPoints', 1}
    {'edit', 'RAC', [20 14 10]}
    {'edit', 'straighten', 'Revert to original'}
    {'click', 1, 40, 40}
    {'ok'}};
  b.runs{end+1} = runTalairach('full', @() talairach(b.filename), steps, []);
  b.runs{end+1} = runTalairach('cancel', @() talairach(b.filename), ...
                               {{'edit', 'setPoint', 'AC'}, {'cancel'}}, []);
  b.runs{end+1} = runTalairach('closefig', @() talairach(b.filename), ...
                               {{'edit', 'setPoint', 'AC'}, {'closefig', 2}, ...
                                {'edit', 'setPoint', 'PC'}, {'ok'}}, []);
  ti = struct('filename', b.filename, 'subject', 's01', 'AC', [12 15 10], 'PC', [11 9 12], ...
              'SAC', [13 15 18], 'IAC', [0 0 0], 'PPC', [0 0 0], 'AAC', [0 0 0], 'LAC', ...
              [0 0 0], 'RAC', [0 0 0]);
  ang = 0.2;
  rot = [1 0 0 0; 0 cos(ang) -sin(ang) 0; 0 sin(ang) cos(ang) 0; 0 0 0 1];
  centerOffset = [1 0 0 -12; 0 1 0 -14; 0 0 1 -10; 0 0 0 1];
  ti.vol2view = inv(centerOffset) * inv(rot) * centerOffset;
  b.talinfoIn = ti;
  b.runs{end+1} = runTalairach('talinfo', @() talairach(ti), ...
                               {{'edit', 'showPoint', 'AC'}, {'click', 1, 14.2, 8.8}, {'ok'}}, []);
  b.runs{end+1} = runTalairach('outside', @() talairach(b.filename), ...
                               {{'click', 1, 40, 40}, {'edit', 'displayPoints', 0}, {'ok'}}, []);
  % the dialog's close button, then Cancel (if the close button ended talairach, the run stops
  % there: r.error, r.stepsRun)
  b.runs{end+1} = runTalairach('closebutton', @() talairach(b.filename), ...
                               {{'edit', 'setPoint', 'AC'}, {'closereq'}, {'cancel'}}, []);
  tv4 = cat(4, tv, round(100 * rand(24, 28, 20)), round(100 * rand(24, 28, 20)));
  b.volume4 = tv4;
  b.filename4 = fullfile(talDir, 'talvol4.nii');
  writeVolume(b.filename4, tv4, talQform);
  b.runs{end+1} = runTalairach('fourD', @() talairach(b.filename4), {{'ok'}}, 2);
catch err
  b.error = getReport(err, 'extended', 'hyperlinks', 'off');
end
ref.talairach = b;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% C. setTalXform_Callback
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
c = struct('error', '');
c.cases = {};
try
  [fig, handles] = mrAlignHandles;
  tal = struct('filename', '/old/place/old.img', 'AC', [12 15 10], 'PC', [11 9 12], ...
               'SAC', [13 15 18], 'IAC', [12 15 2], 'PPC', [12 2 10], 'AAC', [12 26 10], ...
               'LAC', [2 15 10], 'RAC', [22 15 10], 'vol2view', eye(4));
  scratchSteps = {{'edit', 'AC', [12 14 10]}, {'edit', 'PC', [12 6 10]}, ...
                  {'edit', 'SAC', [12 14 18]}, {'edit', 'IAC', [12 14 3]}, ...
                  {'edit', 'PPC', [12 2 10]}, {'edit', 'AAC', [12 26 10]}, ...
                  {'edit', 'LAC', [2 14 10]}, {'edit', 'RAC', [22 14 10]}, {'ok'}};
  defs = {
    {'scratch', 'c1', [], [], scratchSteps}
    {'talInfo', 'c2', tal, [], {{'edit', 'setPoint', 'PPC'}, {'ok'}}}
    {'vol2tal', 'c3', [], vol2talCase, {{'ok'}}}
    {'blank', 'my vols', [], [], {{'edit', 'setPoint', 'AC'}, {'ok'}}}
    {'cancel', 'c5', tal, [], {{'edit', 'setPoint', 'PPC'}, {'cancel'}}}};
  for k = 1:length(defs)
    d = defs{k};
    cc = struct('name', d{1}, 'folder', d{2}, 'error', '');
    try
      dd = fullfile(tmpDir, d{2});
      mkdir(dd);
      fname = fullfile(dd, 'talvol.nii');
      writeVolume(fname, tv, talQform);
      base = struct('name', fname, 'data', tv, 'hdr', [], 'permutationMatrix', eye(3));
      if ~isempty(d{3}), base.talInfo = d{3}; end
      if ~isempty(d{4}), base.vol2tal = d{4}; end
      [tf base] = isbase(base);
      ALIGN.volumePath = fname;
      ALIGN.volBase = base;
      set(handles.exportTal2Session, 'Enable', 'off');
      cc.filename = fname;
      cc.volBase = withoutData(base);
      cc.run = runTalairach(d{1}, @() callSetTal(handles), d{5}, []);
      matFile = fullfile(dd, 'talvol.mat');
      cc.matExists = double(isfile(matFile));
      if cc.matExists
        s = load(matFile);
        cc.saved = s.base;
      end
      cc.files = dirNames(dd);
      cc.parentFiles = dirNames(tmpDir);
      cc.exportEnable = char(get(handles.exportTal2Session, 'Enable'));
      cc.volBaseAfter = withoutData(ALIGN.volBase);
    catch err
      cc.error = getReport(err, 'extended', 'hyperlinks', 'off');
    end
    c.cases{end+1} = cc;
  end
catch err
  c.error = getReport(err, 'extended', 'hyperlinks', 'off');
end
ref.settal = c;
% mrAlign's window goes (its axes' DeleteFcn clears ALIGN)
f = findMrAlign;
for i = 1:length(f)
  try, set(f(i), 'CloseRequestFcn', 'closereq'); delete(f(i)); catch, end
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% D. checkAlignmentGUI
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
d = struct('error', '');
d.cases = {};
try
  rng(13, 'twister');
  v1 = 100 + 20 * randn(12, 10, 5);
  v2 = 50 + 5 * randn(12, 10, 5);
  v3 = 300 + 40 * randn(12, 10, 5);
  rng(17, 'twister');
  w1 = 100 + 20 * randn(12, 10, 12);
  w2 = 50 + 5 * randn(12, 10, 12);
  w3 = 300 + 40 * randn(12, 10, 12);
  % slice 1 constant in each volume, three constants (imagesc's automatic CLim for constant data)
  k1 = w1; k1(:, :, 1) = 7;
  k2 = w2; k2(:, :, 1) = 0;
  k3 = w3; k3(:, :, 1) = -2.5;
  defs = {
    {'corr0', 0, v1, v2, v3}
    {'corr1', 1, v1, v2, v3}
    {'corr2', 2, v1, v2, v3}
    {'slices12', 1, w1, w2, w3}
    {'constant', 0, k1, k2, k3}};
  for k = 1:length(defs)
    dc = defs{k};
    cc = struct('name', dc{1}, 'correction', dc{2}, 'error', '', 'timerError', '', ...
                'lastWarning', '');
    cc.vol1 = dc{3};
    cc.vol2 = dc{4};
    cc.vol3 = dc{5};
    gCheckFig = struct('out', [], 'afterSlider', [], 'okCallback', '', 'error', '');
    t = timer('StartDelay', 1, 'Period', 0.3, 'ExecutionMode', 'fixedSpacing', ...
              'TasksToExecute', 100, 'TimerFcn', @checkFigTimer);
    start(t);
    lastwarn('');
    % (the call in a try of its own: whatever it does, the timer is stopped before the next case)
    try
      checkAlignmentGUI(cc.vol1, cc.vol2, cc.vol3, cc.correction);
    catch err
      cc.error = getReport(err, 'extended', 'hyperlinks', 'off');
    end
    try, stop(t); delete(t); catch, end
    cc.lastWarning = lastwarn;
    cc.out = gCheckFig.out;
    cc.afterSlider = gCheckFig.afterSlider;
    cc.okCallback = gCheckFig.okCallback;
    cc.timerError = gCheckFig.error;
    cc.stillOpen = double(~isempty(findall(0, 'Type', 'figure', 'Tag', 'checkAlignmentFigure')));
    f = findall(0, 'Type', 'figure', 'Tag', 'checkAlignmentFigure');
    for i = 1:length(f)
      try, uiresume(f(i)); delete(f(i)); catch, end
    end
    d.cases{end+1} = cc;
  end
catch err
  d.error = getReport(err, 'extended', 'hyperlinks', 'off');
end
ref.checkfig = d;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% E. setTalXform_Callback's arithmetic (its own lines, on fixed numbers)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
e = struct('error', '');
try
  tAC = [0 0 0]';
  tPC = [0 -24 0]';
  tSAC = [0 0 72]';
  tIAC = [0 0 -42]';
  tPPC = [0 -102 0]';
  tAAC = [0 68 0]';
  tLAC = [-62 0 0]';
  tRAC = [62 0 0]';
  talPoints = [tAC tPC tSAC tIAC tPPC tAAC tLAC tRAC];
  talPoints(4, :) = ones(1, size(talPoints, 2));
  e.talPoints = talPoints;
  e.vol2tal = vol2talCase;
  points = pinv(e.vol2tal) * talPoints;
  e.points = points;
  e.columnShape = size(points(1:3, 1));
  pts = [12 14 10; 12 6 10; 12 14 18; 12 14 3; 12 2 10; 12 26 10; 2 14 10; 22 14 10];
  e.pointsIn = pts;
  p = [pts(1, :); pts(2, :); pts(3, :); pts(4, :); pts(5, :); pts(6, :); pts(7, :); pts(8, :)]';
  p(4, :) = ones(1, size(p, 2));
  e.talTransform = talPoints * pinv(p);
  % what [talInfo.AC;talInfo.PC;...]' gives with the columns of the vol2tal initialisation
  colp = [points(1:3, 1); points(1:3, 2); points(1:3, 3); points(1:3, 4); points(1:3, 5); ...
          points(1:3, 6); points(1:3, 7); points(1:3, 8)]';
  colp(4, :) = ones(1, size(colp, 2));
  e.columnPointsSize = size(colp);
  e.columnError = '';
  try
    e.columnTransform = talPoints * pinv(colp);
  catch err
    e.columnError = err.message;
  end
catch err
  e.error = getReport(err, 'extended', 'hyperlinks', 'off');
end
ref.pure = e;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% F. default ticks of an image with axis square
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
ft = struct('error', '');
ft.cases = {};
sizes = {[12 12], [20 28], [20 24], [28 24], [64 64], [128 128], [256 256], [256 176], ...
         [176 256]};
for k = 1:length(sizes)
  fc = struct('imageSize', sizes{k}, 'error', '');
  try
    h = figure('Visible', 'on', 'WindowStyle', 'normal', 'Units', 'pixels', ...
               'Position', [100 100 560 420]);
    image(ones(sizes{k}));
    axis off
    axis square
    axis on
    drawnow
    ax = gca;
    fc.xtick = get(ax, 'XTick');
    fc.ytick = get(ax, 'YTick');
    fc.xlim = get(ax, 'XLim');
    fc.ylim = get(ax, 'YLim');
    set(ax, 'Units', 'pixels');
    fc.axesPixels = get(ax, 'Position');
    fc.figurePixels = get(h, 'Position');
    delete(h);
  catch err
    fc.error = getReport(err, 'extended', 'hyperlinks', 'off');
  end
  ft.cases{end+1} = fc;
end
ref.ticks = ft;

save(outName, 'ref', '-v7');
disp(sprintf('(mraligndisplay_check) Saved %s', outName));

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% helpers: mrAlign
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function f = findMrAlign
% mrAlignGUI's figure (Tag figure1, its handles have the transparency slider)
f = [];
figs = findall(0, 'Type', 'figure', 'Tag', 'figure1');
for i = 1:length(figs)
  h = guidata(figs(i));
  if isstruct(h) && isfield(h, 'transparencySlider')
    f = [f figs(i)];
  end
end

function runMrAlign
% mrAlign.m (a script: ALIGN's fields, then mrAlignGUI) in a workspace of its own
mrAlign;

function [fig, handles] = mrAlignHandles
fig = findMrAlign;
if isempty(fig)
  runMrAlign;
  fig = findMrAlign;
end
if isempty(fig)
  error('(mraligndisplay_check) mrAlign''s window did not open');
end
fig = fig(1);
handles = guidata(fig);

function c = mk(name, so, coords, alpha, ov, tr, fl, gui, xform, volumeKind, inplanesKind, clip)
c = struct('name', name, 'sliceOrientation', so, 'coords', coords, 'alpha', alpha, ...
           'overlay', ov, 'transpose', tr, 'flip', fl, 'guiXform', gui, 'xform', xform, ...
           'volumeKind', volumeKind, 'inplanesKind', inplanesKind, 'volumeClip', clip);

function m = rot4(axis, deg)
a = deg * pi / 180;
c = cos(a);
s = sin(a);
switch axis
  case 1
    m = [1 0 0 0; 0 c -s 0; 0 s c 0; 0 0 0 1];
  case 2
    m = [c 0 -s 0; 0 1 0 0; s 0 c 0; 0 0 0 1];
  case 3
    m = [c -s 0 0; s c 0 0; 0 0 1 0; 0 0 0 1];
end

function cases = displayCases
I = eye(4);
sc = [1.25 0 0 0.5; 0 1.25 0 -1; 0 0 1.5 1; 0 0 0 1];
obl = [0.9 0.1 0 2; -0.1 0.9 0 1; 0 0 1.6 0.3; 0 0 0 1];
out40 = [1 0 0 40; 0 1 0 0; 0 0 1 0; 0 0 0 1];
A = [-0.93 0.27 0.12 91.3; 0.25 0.95 -0.31 -127.7; -0.17 0.29 1.21 -71.9; 0 0 0 1];
half = [1 0 0 0.5; 0 1 0 0.25; 0 0 1 0; 0 0 0 1];
cases = {
  mk('so1', 1, [5 7 4], 1, 1, 0, 0, I, I, 'volume', 'inplanes', [])
  mk('so2_alpha', 2, [5 7 4], 0.5, 1, 0, 0, I, I, 'volume', 'inplanes', [])
  mk('so3_transpose', 3, [5 7 4], 0.5, 1, 1, 0, I, I, 'volume', 'inplanes', [])
  mk('so3_flip', 3, [5 7 4], 1, 1, 0, 1, I, I, 'volume', 'inplanes', [])
  mk('so1_both', 1, [5 7 4], 0.3, 1, 1, 1, I, I, 'volume', 'inplanes', [])
  mk('overlay_off', 2, [5 7 4], 0.7, 0, 0, 0, I, I, 'volume', 'inplanes', [])
  mk('rot_scale', 3, [5 7 4], 0.6, 1, 0, 0, rot4(3, 10), sc, 'volume', 'inplanes', [])
  mk('oblique', 1, [5 7 4], 0.8, 1, 0, 0, rot4(1, -17) * rot4(2, 8), obl, 'volume', ...
     'inplanes', [])
  mk('outside', 2, [5 7 4], 1, 1, 0, 0, I, out40, 'volume', 'inplanes', [])
  mk('no_inplanes', 3, [5 7 4], 1, 1, 0, 0, I, I, 'volume', 'none', [])
  mk('const_clip', 1, [5 7 4], 1, 1, 0, 0, I, I, 'volume', 'inplanes', [600 600])
  mk('sforms', 2, [1 1 1], 1, 1, 0, 0, I, A \ A, 'volume', 'inplanes', [])
  mk('single', 1, [5 7 4], 0.5, 1, 0, 0, I, I, 'single', 'single', [])
  mk('edge_last', 3, [1 1 16], 1, 1, 0, 0, I, I, 'volume', 'same', [])
  mk('edge_first', 1, [1 1 1], 0.5, 1, 0, 0, I, I, 'volume', 'same', [])
  mk('nan_inplane', 3, [9 11 4], 1, 1, 0, 0, I, I, 'volume', 'nan', [])
  mk('nan_inplane_shift', 3, [9 11 4], 1, 1, 0, 0, I, half, 'volume', 'nan', [])};

function setAlignCase(handles, a, c)
global ALIGN
switch c.volumeKind
  case 'single'
    V = a.volumeSingle;
  otherwise
    V = a.volume;
end
switch c.inplanesKind
  case 'none'
    P = [];
  case 'single'
    P = single(a.inplanes);
  case 'same'
    P = V;
  case 'nan'
    P = a.inplanesNan;
  otherwise
    P = a.inplanes;
end
ALIGN.volume = V;
ALIGN.volSize = size(V);
if isempty(c.volumeClip)
  ALIGN.volumeClip = a.volumeClip;
else
  ALIGN.volumeClip = c.volumeClip;
end
ALIGN.inplanes = P;
if strcmp(c.inplanesKind, 'same')
  ALIGN.inplanesClip = ALIGN.volumeClip;
else
  ALIGN.inplanesClip = a.inplanesClip;
end
ALIGN.xform = c.xform;
ALIGN.guiXform = c.guiXform;
ALIGN.sliceOrientation = c.sliceOrientation;
ALIGN.coords = c.coords;
set(handles.transparencySlider, 'Value', c.alpha);
set(handles.overlayButton, 'Value', c.overlay);
set(handles.transposeButton, 'Value', c.transpose);
set(handles.flipButton, 'Value', c.flip);

function out = callSetTal(handles)
mrAlignGUI('setTalXform_Callback', handles.setTalXform, [], handles);
out = [];

function b = withoutData(b)
% a base for the record, without its volume
if isstruct(b)
  if isfield(b, 'data'), b.data = []; end
  if isfield(b, 'hdr'), b.hdr = []; end
end

function names = dirNames(d)
l = dir(d);
names = {l.name};
names = names(~ismember(names, {'.', '..'}));

function writeVolume(fname, data, qform)
hdr = cbiCreateNiftiHeader(data);
hdr = cbiSetNiftiQform(hdr, qform);
cbiWriteNifti(fname, data, hdr, 'float32');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% helpers: driving talairach
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function r = runTalairach(name, startFcn, steps, volNum)
% startFcn() runs talairach (or setTalXform_Callback), which waits in uiwait while a timer --
% every 0.3 s, one step a tick once the dialog is up -- runs ``steps`` and harvests after each;
% a run left without OK / Cancel is cancelled. A 4-D volume's first (modal) dialog gets volNum.
global gTalCheck
gTalCheck = struct('name', name, 'k', 0, 'ready', false, 'error', '', 'volDialog', '', ...
                   'volAnswers', 0);
gTalCheck.steps = steps;
gTalCheck.out = {};
gTalCheck.volNum = volNum;
t = timer('StartDelay', 1, 'Period', 0.3, 'ExecutionMode', 'fixedSpacing', ...
          'TasksToExecute', 400, 'TimerFcn', @talTimer);
start(t);
r = struct('name', name, 'error', '');
r.talinfo = [];
try
  r.talinfo = startFcn();
catch err
  r.error = getReport(err, 'extended', 'hyperlinks', 'off');
end
try, stop(t); delete(t); catch, end
r.steps = gTalCheck.out;
r.stepsRun = gTalCheck.k;
r.ready = double(gTalCheck.ready);
r.timerError = gTalCheck.error;
r.volDialog = gTalCheck.volDialog;
closeOrphans;
clear global gTalCheck

function talTimer(t, varargin)
global gTalCheck
global gTalairach
global gParams
try
  if ~gTalCheck.ready
    if modalVolDialogUp
      gTalCheck.volAnswers = gTalCheck.volAnswers + 1;
      if gTalCheck.volAnswers > 3
        % (OK did not end it: its figures deleted, which ends its uiwait -- the run then
        % records what talairach does without an answer)
        gTalCheck.volDialog = 'still up after OK: deleted';
        mrParamsClose;
        return
      end
      if ~isempty(gTalCheck.volNum)
        editField('volNum', gTalCheck.volNum);
      end
      gTalCheck.volDialog = 'answered';
      % (okHandler's uiresume goes to the current figure; the dialog waits on one of its own
      % two figures -- the dialog or its hidden help figure --: both resumed to be sure)
      figs = gParams.fignum;
      mrParamsClose(1);
      for i = 1:length(figs)
        if ishandle(figs(i)), uiresume(figs(i)); end
      end
      return
    end
    if ~talReady
      if get(t, 'TasksExecuted') >= get(t, 'TasksToExecute') - 1
        gTalCheck.error = '(mraligndisplay_check) the talairach dialog did not come up';
        if dialogUp, try, mrParamsClose(0); catch, end, end
        if dialogUp, try, mrParamsClose; catch, end, end
      end
      return
    end
    gTalCheck.ready = true;
    st = struct('action', 'init', 'error', '');
    st = harvestTal(st, true);
    gTalCheck.out{end+1} = st;
    return
  end
  gTalCheck.k = gTalCheck.k + 1;
  k = gTalCheck.k;
  if k > length(gTalCheck.steps)
    step = {'cancel'};
  else
    step = gTalCheck.steps{k};
  end
  st = struct('action', step{1}, 'error', '');
  try
    switch step{1}
      case 'click'
        st.view = step{2};
        st.target = [step{3} step{4}];
        st.click = clickView(step{2}, step{3}, step{4});
      case 'edit'
        st.name = step{2};
        st.value = step{3};
        editField(step{2}, step{3});
      case 'step'
        st.name = step{2};
        st.value = step{3};
        mrParamsDialog(fieldIndex(step{2}), 1, 1, step{3});
      case 'closefig'
        st.view = step{2};
        delete(gTalairach.fig(step{2}));
      case 'closereq'
        % the dialog's close button: its CloseRequestFcn (mrParamsDialog's altCloseHandler:
        % gParams.ok = -1, uiresume of the current figure), with the dialog the current figure
        % first, as a click on it makes it; whether talairach then returns is in r.error /
        % r.stepsRun, which figure it waits on in st.waiting
        dlg = gParams.fignum(1);
        st.gcfBefore = figureLabel(get(0, 'CurrentFigure'));
        st.waitingBefore = waitingFigures;
        set(0, 'CurrentFigure', dlg);
        cb = get(dlg, 'CloseRequestFcn');
        st.closeRequestFcn = callbackText(cb);
        if isa(cb, 'function_handle')
          feval(cb, dlg, []);
        elseif iscell(cb)
          feval(cb{1}, dlg, [], cb{2:end});
        else
          eval(cb);
        end
        st.gParamsOk = [];
        if isstruct(gParams) && isfield(gParams, 'ok'), st.gParamsOk = gParams.ok; end
      case 'ok'
        mrParamsClose(1);
      case 'cancel'
        mrParamsClose(0);
    end
  catch err
    st.error = getReport(err, 'extended', 'hyperlinks', 'off');
  end
  st = harvestTal(st, false);
  gTalCheck.out{end+1} = st;
  if any(strcmp(step{1}, {'ok', 'cancel'}))
    stop(t);
    % (an OK or Cancel that failed leaves the dialog: closed here, so that uiwait returns)
    if dialogUp, try, mrParamsClose; catch, end, end
  end
catch err
  gTalCheck.error = getReport(err, 'extended', 'hyperlinks', 'off');
  try, stop(t); catch, end
  if dialogUp, try, mrParamsClose(0); catch, end, end
  if dialogUp, try, mrParamsClose; catch, end, end
end

function tf = dialogUp
global gParams
tf = ~isempty(gParams) && isstruct(gParams) && isfield(gParams, 'fignum') && ...
     ~isempty(gParams.fignum) && ishandle(gParams.fignum(1));

function tf = talReady
% talairach's dialog is up (and talairach waits in uiwait: nothing else lets a timer in)
global gTalairach
global gParams
tf = false;
if isempty(gTalairach) || ~isstruct(gTalairach) || ~isfield(gTalairach, 'init') || ...
    ~isequal(gTalairach.init, 1)
  return
end
if ~dialogUp || ~isfield(gParams, 'okButton') || ~ishandle(gParams.okButton)
  return
end
tf = strcmp(get(gParams.fignum(1), 'Name'), 'Set Talairach Points');

function tf = modalVolDialogUp
% initHandler's 'Choose volume to use (0 for mean)' (modal: waits once its KeyPressFcn is set)
global gParams
tf = dialogUp && isfield(gParams, 'okButton') && ishandle(gParams.okButton) && ...
     strcmp(get(gParams.fignum(1), 'Name'), 'Choose volume to use (0 for mean)') && ...
     ~isempty(get(gParams.fignum(1), 'KeyPressFcn'));

function k = fieldIndex(name)
global gParams
names = cellfun(@(x) x.name, gParams.varinfo, 'UniformOutput', false);
k = find(strcmp(names, name));
if isempty(k)
  error('(mraligndisplay_check) no field %s in the dialog', name);
end

function editField(name, value)
% ``value`` set in the dialog's field ``name`` (a popup's entry, a checkbox, each element of an
% array, a number), then the field's callback -- what a user's edit runs
global gParams
k = fieldIndex(name);
v = gParams.varinfo{k};
h = gParams.ui.varentry{k};
switch v.type
  case 'popupmenu'
    entries = get(h(1), 'String');
    idx = find(strcmp(entries, value));
    if isempty(idx)
      error('(mraligndisplay_check) %s is not an entry of %s', value, name);
    end
    set(h(1), 'Value', idx);
    mrParamsDialog(k, 1, 1);
  case 'checkbox'
    set(h(1), 'Value', value);
    mrParamsDialog(k, 1, 1);
  case 'array'
    for j = 1:numel(value)
      set(h(1, j), 'String', num2str(value(j)));
      mrParamsDialog(k, 1, j);
    end
  otherwise
    set(h(1), 'String', num2str(value));
    mrParamsDialog(k, 1, 1);
end

function r = clickView(view, x, y)
% a click at (x, y) of view ``view``: the axes' CurrentPoint set (or the figure's, from the
% axes' place), then talairach's WindowButtonDownFcn; r.point is the CurrentPoint it read
global gTalairach
f = gTalairach.fig(view);
ax = findall(f, 'Type', 'axes');
ax = ax(1);
set(0, 'CurrentFigure', f);
set(f, 'CurrentAxes', ax);
r = struct('method', 'none', 'setError', '');
try
  set(ax, 'CurrentPoint', [x y 1; x y -1]);
  r.method = 'axes';
catch err
  r.setError = err.message;
  try
    figurePoint(f, ax, x, y);
    r.method = 'figure';
  catch err2
    r.setError = [r.setError ' / ' err2.message];
  end
end
cp = get(ax, 'CurrentPoint');
r.raw = cp;
r.point = cp(1, 1:2);
talairach('mouseDown', 1);

function figurePoint(f, ax, x, y)
% the figure's CurrentPoint (pixels) at the data point (x, y) of an 'axis square' image axes
oldUnits = get(ax, 'Units');
set(ax, 'Units', 'pixels');
p = get(ax, 'Position');
set(ax, 'Units', oldUnits);
xl = get(ax, 'XLim');
yl = get(ax, 'YLim');
side = min(p(3), p(4));
left = p(1) + (p(3) - side) / 2;
bottom = p(2) + (p(4) - side) / 2;
px = left + (x - xl(1)) / diff(xl) * side;
py = bottom + (yl(2) - y) / diff(yl) * side;
oldFig = get(f, 'Units');
set(f, 'Units', 'pixels');
set(f, 'CurrentPoint', [px py]);
set(f, 'Units', oldFig);

function st = harvestTal(st, withColormap)
% gTalairach's state, the three views, the dialog's values, the current figure and the figures
% a uiwait waits on
global gTalairach
names = {'AC', 'PC', 'SAC', 'IAC', 'PPC', 'AAC', 'LAC', 'RAC'};
st.state = struct;
st.views = {};
st.fields = [];
st.currentFigure = figureLabel(get(0, 'CurrentFigure'));
st.waiting = waitingFigures;
st.dialogOpen = double(dialogUp);
if isempty(gTalairach) || ~isstruct(gTalairach)
  return
end
fns = [{'pos', 'vol2view', 'displayPoints', 'ACPCSliceCoords', 'ok', 'init', 'shutdown', ...
        'dim', 'sliceNum'} names];
for i = 1:length(fns)
  if isfield(gTalairach, fns{i})
    st.state.(fns{i}) = gTalairach.(fns{i});
  end
end
if isfield(gTalairach, 'fig')
  for i = 1:3
    w = struct('open', 0);
    if i <= length(gTalairach.fig) && ishandle(gTalairach.fig(i))
      f = gTalairach.fig(i);
      w.open = 1;
      w.name = get(f, 'Name');
      w.pointer = char(get(f, 'Pointer'));
      w.colormapSize = size(get(f, 'Colormap'));
      if withColormap
        w.colormap = get(f, 'Colormap');
      end
      ax = findall(f, 'Type', 'axes');
      if ~isempty(ax)
        ax = ax(1);
        im = findall(ax, 'Type', 'image');
        if ~isempty(im)
          w.cdata = get(im(1), 'CData');
        end
        w.title = get(get(ax, 'Title'), 'String');
        w.xlabel = get(get(ax, 'XLabel'), 'String');
        w.ylabel = get(get(ax, 'YLabel'), 'String');
        w.xtick = get(ax, 'XTick');
        w.xticklabel = get(ax, 'XTickLabel');
        w.ytick = get(ax, 'YTick');
        w.yticklabel = get(ax, 'YTickLabel');
        w.xlim = get(ax, 'XLim');
        w.ylim = get(ax, 'YLim');
        w.ydir = char(get(ax, 'YDir'));
        w.dataAspectRatio = get(ax, 'DataAspectRatio');
        w.plotBoxAspectRatio = get(ax, 'PlotBoxAspectRatio');
        w.axesVisible = char(get(ax, 'Visible'));
        oldUnits = get(ax, 'Units');
        set(ax, 'Units', 'pixels');
        w.axesPixels = get(ax, 'Position');
        set(ax, 'Units', oldUnits);
      end
    end
    st.views{end+1} = w;
  end
end
if dialogUp
  try
    p = mrParamsGet;
    if isfield(p, 'paramInfo'), p = rmfield(p, 'paramInfo'); end
    st.fields = p;
  catch
  end
end

function closeOrphans
% a dialog or views left open (a view closed and talairach returned): closed without callbacks
global gTalairach
if dialogUp, try, mrParamsClose; catch, end, end
if ~isempty(gTalairach) && isstruct(gTalairach) && isfield(gTalairach, 'fig')
  for i = 1:length(gTalairach.fig)
    if ishandle(gTalairach.fig(i))
      try
        set(gTalairach.fig(i), 'DeleteFcn', '', 'CloseRequestFcn', 'closereq');
        delete(gTalairach.fig(i));
      catch
      end
    end
  end
end

function s = figureLabel(f)
% which figure f is: 'view1' ... 'view3' (talairach's), 'dialog' or 'help' (mrParamsDialog's
% dialog and its hidden help figure), 'other', or '' (none)
global gTalairach
global gParams
s = '';
if isempty(f)
  return
end
try
  if ~ishandle(f), return, end
catch
  return
end
s = 'other';
if ~isempty(gTalairach) && isstruct(gTalairach) && isfield(gTalairach, 'fig')
  for i = 1:length(gTalairach.fig)
    if ishandle(gTalairach.fig(i)) && isequal(f, gTalairach.fig(i))
      s = sprintf('view%i', i);
      return
    end
  end
end
if ~isempty(gParams) && isstruct(gParams) && isfield(gParams, 'fignum')
  labels = {'dialog', 'help'};
  for i = 1:min(2, numel(gParams.fignum))
    if ishandle(gParams.fignum(i)) && isequal(f, gParams.fignum(i))
      s = labels{i};
      return
    end
  end
end

function s = waitingFigures
% the figures a uiwait waits on (uiwait sets their WaitStatus to 'waiting', uiresume back to
% 'inactive') by figureLabel, blank-separated; '?' before a label: its WaitStatus unreadable
s = '';
figs = findall(0, 'Type', 'figure');
for i = 1:length(figs)
  try
    w = char(get(figs(i), 'WaitStatus'));
  catch
    w = '?';
  end
  if strcmp(w, 'waiting')
    s = [s ' ' figureLabel(figs(i))];
  elseif strcmp(w, '?')
    s = [s ' ?' figureLabel(figs(i))];
  end
end
s = strtrim(s);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% helpers: checkAlignmentGUI
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function checkFigTimer(t, varargin)
% once checkAlignmentGUI shows its three images (it then waits in uiwait): harvest, move the
% slider to 3.4 through its callback, harvest the images, and let it go on (uiresume: what
% okButton_Callback does -- its own call would resume the current figure, which a timer does
% not have: the figure's HandleVisibility is 'callback')
global gCheckFig
fig = findall(0, 'Type', 'figure', 'Tag', 'checkAlignmentFigure');
if isempty(fig) || numel(findall(fig(1), 'Type', 'image')) < 3
  if get(t, 'TasksExecuted') >= get(t, 'TasksToExecute') - 1
    gCheckFig.error = '(mraligndisplay_check) checkAlignmentGUI did not come up';
    if ~isempty(fig), try, uiresume(fig(1)); catch, end, end
  end
  return
end
stop(t);
fig = fig(1);
try
  gCheckFig.out = harvestCheckFig(fig);
  slider = findall(fig, 'Tag', 'sliceSlider');
  set(slider, 'Value', 3.4);
  cb = get(slider, 'Callback');
  feval(cb, slider, []);
  gCheckFig.afterSlider = harvestCheckImages(fig);
  ok = findall(fig, 'Tag', 'okButton');
  gCheckFig.okCallback = callbackText(get(ok, 'Callback'));
catch err
  gCheckFig.error = getReport(err, 'extended', 'hyperlinks', 'off');
end
uiresume(fig);

function s = callbackText(cb)
if isa(cb, 'function_handle')
  s = func2str(cb);
elseif ischar(cb)
  s = cb;
else
  s = '';
end

function r = harvestCheckFig(fig)
r = struct;
r.name = get(fig, 'Name');
oldUnits = get(fig, 'Units');
set(fig, 'Units', 'characters');
r.positionCharacters = get(fig, 'Position');
set(fig, 'Units', 'pixels');
r.positionPixels = get(fig, 'Position');
set(fig, 'Units', oldUnits);
r.color = get(fig, 'Color');
r.menuBar = char(get(fig, 'MenuBar'));
r.numberTitle = char(get(fig, 'NumberTitle'));
r.windowStyle = char(get(fig, 'WindowStyle'));
r.colormap = get(fig, 'Colormap');
kids = allchild(fig);
r.controls = {};
r.axes = {};
for i = length(kids):-1:1
  h = kids(i);
  switch get(h, 'Type')
    case 'uicontrol'
      c = struct;
      c.tag = get(h, 'Tag');
      c.style = char(get(h, 'Style'));
      c.string = get(h, 'String');
      c.units = char(get(h, 'Units'));
      c.position = get(h, 'Position');
      c.fontSize = get(h, 'FontSize');
      c.callback = callbackText(get(h, 'Callback'));
      c.min = get(h, 'Min');
      c.max = get(h, 'Max');
      c.value = get(h, 'Value');
      c.sliderStep = get(h, 'SliderStep');
      c.backgroundColor = get(h, 'BackgroundColor');
      c.visible = char(get(h, 'Visible'));
      r.controls{end+1} = c;
    case 'axes'
      r.axes{end+1} = harvestAxes(h);
  end
end

function r = harvestCheckImages(fig)
r = {};
kids = allchild(fig);
for i = length(kids):-1:1
  if strcmp(get(kids(i), 'Type'), 'axes')
    r{end+1} = harvestAxes(kids(i));
  end
end

function a = harvestAxes(h)
a = struct;
a.tag = get(h, 'Tag');
oldUnits = get(h, 'Units');
set(h, 'Units', 'normalized');
a.position = get(h, 'Position');
set(h, 'Units', oldUnits);
a.visible = char(get(h, 'Visible'));
a.clim = get(h, 'CLim');
a.climMode = char(get(h, 'CLimMode'));
a.dataAspectRatio = get(h, 'DataAspectRatio');
a.xlim = get(h, 'XLim');
a.ylim = get(h, 'YLim');
im = findall(h, 'Type', 'image');
a.cdata = [];
if ~isempty(im)
  a.cdata = get(im(1), 'CData');
  a.cdataMapping = char(get(im(1), 'CDataMapping'));
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% helpers: the run itself
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function writeStandIns(d)
% mrErrorDlg's stand-in: an error the case's try/catch records (mrTools' own stops in the
% debugger when the verbose preference is 'No')
mkdir(d);
fid = fopen(fullfile(d, 'mrErrorDlg.m'), 'w');
fprintf(fid, '%s\n', 'function mrErrorDlg(errstr)', ...
        '% mraligndisplay_check''s stand-in: an error the case records', ...
        'error(''mraligndisplay_check:mrErrorDlg'', ''%s'', errstr);');
fclose(fid);
clear mrErrorDlg

function b = readBytesIfFile(f)
b = [];
if isfile(f)
  fid = fopen(f, 'r');
  b = fread(fid, inf, 'uint8=>uint8');
  fclose(fid);
end

function restorePrefs(prefsFile, prefsExisted, prefsBytes)
if ~prefsExisted
  if isfile(prefsFile)
    delete(prefsFile);
    disp(sprintf('(mraligndisplay_check) Deleted %s, which mrTools made during the check', ...
                 prefsFile));
  end
  return
end
if ~isequal(readBytesIfFile(prefsFile), prefsBytes)
  fid = fopen(prefsFile, 'w');
  if fid == -1
    warning('(mraligndisplay_check) Could not restore %s', prefsFile);
    return
  end
  fwrite(fid, prefsBytes, 'uint8');
  fclose(fid);
  disp(sprintf('(mraligndisplay_check) Restored %s as it was before', prefsFile));
end

function cleanUp(origDir, origPath, tmpDir, oldFigs, prefsFile, prefsExisted, prefsBytes)
cd(origDir);
global gParams
timers = timerfindall;
for i = 1:numel(timers)
  try
    fn = timers(i).TimerFcn;
    if isa(fn, 'function_handle') && any(strcmp(func2str(fn), {'talTimer', 'checkFigTimer'}))
      stop(timers(i));
      delete(timers(i));
    end
  catch
  end
end
if ~isempty(gParams) && isstruct(gParams) && isfield(gParams, 'fignum')
  try, mrParamsClose; catch, end
end
newFigs = setdiff(findall(0, 'Type', 'figure'), oldFigs);
for i = 1:length(newFigs)
  try
    set(newFigs(i), 'CloseRequestFcn', 'closereq', 'DeleteFcn', '');
    delete(newFigs(i));
  catch
  end
end
clear mrErrorDlg
path(origPath);
restorePrefs(prefsFile, prefsExisted, prefsBytes);
clear global mrDEFAULTS
clear global gTalCheck
clear global gCheckFig
clear global gTalairach
clear global gMLRSmartfig
clear global gParams
clear global ALIGN
if isfolder(tmpDir), rmdir(tmpDir, 's'); end
